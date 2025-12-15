# utilities for PPO training and evaluation
import time
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from typing import ClassVar, Protocol

import jax
import jax.numpy as jnp
from flax import struct
from flax.jax_utils import replicate, unreplicate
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
    num_updates: int
    total_timesteps_per_device: int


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
    init_hstate: Array,
    num_consecutive_episodes: int = 1,
) -> RolloutStats:
    def _cond_fn(carry):
        rng, stats, timestep, prev_action, hstate = carry
        return jnp.less(stats.episodes, num_consecutive_episodes)

    def _body_fn(carry):
        rng, stats, timestep, prev_action, hstate = carry

        rng, _rng = jax.random.split(rng)
        input = from_timestep(timestep, prev_action)
        input = jax.tree.map(lambda x: x[None, None], input)
        dist, _, hstate = train_state.apply_fn(train_state.params, input, hstate)
        action = dist.sample(seed=_rng).squeeze()
        hstate = hstate.squeeze(1)  # squeeze seq_len
        timestep = env.step(env_params, timestep, action)

        stats = stats.replace(
            reward=stats.reward + timestep.reward,
            length=stats.length + 1,
            episodes=stats.episodes + timestep.last(),
        )
        carry = (rng, stats, timestep, action, hstate)
        return carry

    stats = RolloutStats(
        reward=jnp.asarray(0),
        length=jnp.asarray(0),
        episodes=jnp.asarray(0),
    )
    timestep = env.reset(env_params, rng)
    prev_action = jnp.asarray(0)
    init_carry = (rng, stats, timestep, prev_action, init_hstate)

    final_carry = jax.lax.while_loop(_cond_fn, _body_fn, init_val=init_carry)
    return final_carry[1]


class Transition(struct.PyTreeNode):
    reward: Float[Array, ""]
    """The reward for taking this action."""
    done: Bool[Array, ""]
    """Whether these are the last action / reward."""
    value: Float[Array, ""]
    """The predicted value of the current timestep."""


def calculate_gae(
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    last_val: Float[Array, " num_envs_per_device"],
    gamma: float,
    gae_lambda: float,
) -> tuple[Array, Array]:
    # single iteration for the loop
    def _get_advantages(gae_and_next_value, transition):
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


def transform_to_2hot(scalar: Array, min_value: float, max_value: float, num_bins: int) -> Array:
    """Transforms a scalar tensor to a 2 hot representation."""
    scalar = jnp.clip(scalar, min_value, max_value)
    scalar_bin = (scalar - min_value) / (max_value - min_value) * (num_bins - 1)
    lower, upper = jnp.floor(scalar_bin), jnp.ceil(scalar_bin)
    lower_value = (lower / (num_bins - 1.0)) * (max_value - min_value) + min_value
    upper_value = (upper / (num_bins - 1.0)) * (max_value - min_value) + min_value
    p_lower = (upper_value - scalar) / (upper_value - lower_value + 1e-5)
    p_upper = 1 - p_lower
    iota = jnp.arange(num_bins, dtype=scalar.dtype)
    lower_one_hot = (lower[..., None] == iota) * p_lower[..., None]
    upper_one_hot = (upper[..., None] == iota) * p_upper[..., None]
    return lower_one_hot + upper_one_hot


def run(config: Config, make_states: Callable, train: Callable):
    # logging to wandb
    run = wandb.init(
        project=config.project,
        group=config.group,
        name=config.name,
        config=asdict(config),
        save_code=True,
    )

    rng, kwargs, init_hstate, train_state = make_states(config)
    # replicating args across devices
    num_devices = jax.local_device_count()
    rng = jax.random.split(rng, num_devices)
    train_state = replicate(train_state, jax.local_devices())
    init_hstate = replicate(init_hstate, jax.local_devices())

    train_fn = jax.pmap(partial(train, **kwargs), axis_name="devices")

    print("Training...")
    t = time.time()
    train_info = jax.block_until_ready(train_fn(rng, train_state, init_hstate))
    elapsed_time = time.time() - t
    print(f"Done in {elapsed_time:.2f}s")

    print("Logging...")
    loss_info = unreplicate(train_info["loss_info"])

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
