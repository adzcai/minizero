# utilities for PPO training and evaluation
import inspect
import time
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import ClassVar, Protocol

import jax
import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState
from jaxtyping import Array, Bool, Float, Shaped
from xminigrid.environment import Environment, EnvParams

import wandb
from nn import from_timestep


class Config(Protocol):
    __dataclass_fields__: ClassVar[dict]
    project: str
    group: str
    name: str
    env_id: str
    num_envs: int
    num_steps: int
    total_timesteps: int
    eval_episodes: int

    def __post_init__(self) -> None:
        if self.num_preplay > 0 and self.goal_emb_dim == 0:
            msg = "`goal_emb_dim` must be nonzero if `num_preplay` is nonzero"
            raise ValueError(msg)
        self.algorithm = Path(inspect.getfile(self.__class__)).stem
        if self.name is None:
            self.name = f"{self.algorithm} {self.env_id} {self.total_timesteps:g}"
        num_devices = jax.local_device_count()
        # splitting computation across all available devices
        self.num_envs_per_device = self.num_envs // num_devices
        self.total_timesteps_per_device = self.total_timesteps // num_devices
        self.eval_episodes_per_device = self.eval_episodes // num_devices
        assert self.num_envs % num_devices == 0
        self.num_updates = (
            self.total_timesteps_per_device // self.num_steps // self.num_envs_per_device
        )
        print(f"Num devices: {num_devices}, Num updates: {self.num_updates}")


# for evaluation (evaluate for N consecutive episodes, sum rewards)
# N=1 single task, N>1 for meta-RL
class RolloutStats(struct.PyTreeNode):
    reward: Array
    length: Array
    episodes: Array


def rollout(
    rng: Array,
    env: Environment,
    env_params: EnvParams,
    train_state: TrainState,
    init_hstate: Shaped[Array, " 1 num_layers hidden_dim"],
    num_consecutive_episodes: int = 1,
) -> RolloutStats:
    def _cond_fn(carry: tuple):
        _rng, stats, _timestep, _prev_action, _hstate = carry
        return jnp.less(stats.episodes, num_consecutive_episodes)

    def _body_fn(carry: tuple):
        rng, stats, timestep, prev_action, hstate = carry

        rng, _rng = jax.random.split(rng)
        input = from_timestep(timestep, prev_action)
        input = jax.tree.map(lambda x: x[None, None], input)  # (batch, seq_len)
        dist, _, hstate = train_state.apply_fn(train_state.params, hstate, input)
        action = dist.sample(seed=_rng).squeeze()
        hstate = hstate.squeeze(1)  # squeeze seq_len
        timestep = env.step(env_params, timestep, action)

        stats = stats.replace(
            reward=stats.reward + timestep.reward,
            length=stats.length + 1,
            episodes=stats.episodes + timestep.last(),
        )
        return rng, stats, timestep, action, hstate

    stats = RolloutStats(
        reward=jnp.asarray(0),
        length=jnp.asarray(0),
        episodes=jnp.asarray(0),
    )
    timestep = env.reset(env_params, rng)
    prev_action = jnp.asarray(0)
    init_carry = (rng, stats, timestep, prev_action, init_hstate)
    final_carry = jax.lax.while_loop(_cond_fn, _body_fn, init_carry)
    return final_carry[1]


class Transition(struct.PyTreeNode):
    reward: Float[Array, ""]
    """The reward for taking this action."""
    done: Bool[Array, ""]
    """Whether these are the last action / reward."""
    value: Float[Array, ""]
    """The predicted value of the current timestep."""


def calculate_gae(
    transitions: Shaped[Transition, " num_steps num_envs_per_device"],
    last_val: Float[Array, " num_envs_per_device"],
    gamma: float,
    gae_lambda: float,
) -> tuple[Array, Array]:
    # single iteration for the loop
    def _get_advantages(gae_and_next_value: tuple, transition: Transition):
        gae, next_value = gae_and_next_value
        delta = transition.reward + gamma * next_value * (1 - transition.done) - transition.value
        gae = delta + gamma * gae_lambda * (1 - transition.done) * gae
        return (gae, transition.value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        transitions,
        reverse=True,
        unroll=True,
    )
    # advantages and values (Q)
    return advantages, advantages + transitions.value


def transform_to_2hot(
    scalar: Array,
    min_value: float,
    max_value: float,
    num_bins: int,
) -> Array:
    """Transforms a scalar tensor to a 2 hot representation."""
    scalar = jnp.clip(scalar, min_value, max_value)
    scalar_bin = (scalar - min_value) / (max_value - min_value) * (num_bins - 1)
    lower, upper = jnp.floor(scalar_bin), jnp.ceil(scalar_bin)
    lower_value = (lower / (num_bins - 1.0)) * (max_value - min_value) + min_value
    upper_value = (upper / (num_bins - 1.0)) * (max_value - min_value) + min_value
    # we use 1e8 instead of 1e5 as in rlax to allow more bins
    p_lower = (upper_value - scalar) / (upper_value - lower_value + 1e-8)
    p_upper = 1 - p_lower
    iota = jnp.arange(num_bins, dtype=scalar.dtype)
    lower_one_hot = (lower[..., None] == iota) * p_lower[..., None]
    upper_one_hot = (upper[..., None] == iota) * p_upper[..., None]
    return lower_one_hot + upper_one_hot


def run(config: Config, make_states: Callable, train: Callable) -> None:
    # logging to wandb
    run = wandb.init(
        project=config.project,
        group=config.group,
        name=config.name,
        config=asdict(config),
        save_code=True,
    )

    rng, kwargs, *states = make_states(config)
    # replicating args across devices
    num_devices = jax.local_device_count()
    rng = jax.random.split(rng, num_devices)
    states = jax.tree.map(
        lambda x: jnp.broadcast_to(jnp.asarray(x, copy=False), (num_devices, *jnp.shape(x))),
        states,
    )

    print("Compiling...")
    t = time.time()
    train_fn = jax.pmap(
        partial(train, **kwargs),
        axis_name="devices",
        donate_argnums=(1, 2),  # skip "rng is not usable" warning
    )
    train_fn = train_fn.lower(rng, *states).compile()
    elapsed_time = time.time() - t
    print(f"Done in {elapsed_time:.2f}s.")

    print("Training...")
    t = time.time()
    train_info = jax.block_until_ready(train_fn(rng, *states))
    elapsed_time = time.time() - t
    print(f"Done in {elapsed_time:.2f}s")

    print("Logging...")
    loss_info = jax.device_get(jax.tree.map(lambda x: x[0], train_info["loss_info"]))

    total_timesteps = config.total_timesteps_per_device * num_devices
    num_timesteps = 0
    for i in range(config.num_updates):
        # summing total transitions per update from all devices
        num_timesteps += total_timesteps // config.num_updates
        info = jax.tree.map(lambda x, i=i: x[i].item(), loss_info)
        info["transitions"] = num_timesteps
        wandb.log(info)

    run.summary["training_time"] = elapsed_time
    run.summary["steps_per_second"] = total_timesteps / elapsed_time

    print("Final return: ", float(loss_info["eval/returns"][-1]))
    run.finish()
