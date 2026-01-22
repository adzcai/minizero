# utilities for PPO training and evaluation
import inspect
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, TypeVar, cast

import jax
import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState
from jaxtyping import Array, Bool, Float, Inexact, Integer, PRNGKeyArray, PyTree
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep

import wandb
from minizero.networks import ActorCriticInput

_field = cast("Any", None)


@dataclass
class Config:
    """Base configuration class that adds useful properties."""

    # default experiment
    project: str = "minizero"
    group: str = "vloop"
    name: str | None = None
    env_id: str = "MiniGrid-Empty-6x6"
    max_value: float = 1.0
    benchmark_id: str | None = None
    ruleset_id: int | None = None
    seed: int = 42
    eval_episodes: int = 64

    # for post_init
    num_envs: int = _field
    num_steps: int = _field
    total_timesteps: int = _field

    def __post_init__(self) -> None:
        if (
            hasattr(self, "num_preplay")
            and hasattr(self, "goal_emb_dim")
            and self.num_preplay > 0
            and self.goal_emb_dim == 0
        ):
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
    rng: PRNGKeyArray,
    env: Environment,
    env_params: EnvParams,
    train_state: TrainState,
    init_hstate: Inexact[Array, " num_layers hidden_dim"],
    num_consecutive_episodes: int = 1,
) -> RolloutStats:
    def _cond_fn(_rng, stats, _hstate, _prev_action, _timestep):
        return jnp.less(stats.episodes, num_consecutive_episodes)

    def _body_fn(
        rng: PRNGKeyArray,
        stats: RolloutStats,
        prev_hstate: Inexact[Array, " num_layers hidden_dim"],
        prev_action: Integer[Array, ""],
        timestep: TimeStep,
    ):
        rng, _rng = jax.random.split(rng)
        input = ActorCriticInput.from_timestep(timestep, prev_action)
        prev_hstate, input = jax.tree.map(lambda x: x[jnp.newaxis], (prev_hstate, input))
        dist, _, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
        # squeeze batch
        action = dist.sample(seed=_rng).squeeze(0)
        hstate = hstate.squeeze(0)
        next_timestep = env.step(env_params, timestep, action)

        next_stats = stats.replace(
            reward=stats.reward + next_timestep.reward,
            length=stats.length + 1,
            episodes=stats.episodes + next_timestep.last(),
        )
        return rng, next_stats, hstate, action, next_timestep

    stats = RolloutStats(
        reward=jnp.asarray(0),
        length=jnp.asarray(0),
        episodes=jnp.asarray(0),
    )
    timestep = env.reset(env_params, rng)
    prev_action = jnp.asarray(0)
    return jax.lax.while_loop(
        lambda carry: _cond_fn(*carry),
        lambda carry: _body_fn(*carry),
        (rng, stats, init_hstate, prev_action, timestep),
    )[1]


class Transition(struct.PyTreeNode):
    reward: Float[Array, " *batch"]
    """The reward for taking this action."""
    done: Bool[Array, " *batch"]
    """Whether these are the last action / reward."""
    value: Float[Array, " *batch"]
    """The predicted value of the current timestep."""


def calculate_gae(
    transitions: Annotated[Transition, " seq_len"],
    last_val: Float[Array, ""],
    gamma: float,
    gae_lambda: float,
) -> tuple[Float[Array, " seq_len"], Float[Array, " seq_len"]]:
    # single iteration for the loop
    def _get_advantages(gae_and_next_value: tuple, transition: Transition):
        gae, next_value = gae_and_next_value
        delta = transition.reward + gamma * next_value * (1 - transition.done) - transition.value
        gae = delta + gamma * gae_lambda * (1 - transition.done) * gae
        return (gae, transition.value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (0, last_val),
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


Carry = TypeVar("Carry")
Y = TypeVar("Y")


def loop(fn: Callable[..., tuple[Carry, Y]]) -> tuple[Carry, Annotated[Y, " seq_len"]]:
    init: tuple[PyTree[Array], ...] = ()
    xs: list[PyTree[Array]] = []
    kwargs: dict[str, Any] = {}
    for param in inspect.signature(fn).parameters.values():
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            init += (param.default,)
        elif param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            xs.append(param.default)
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            kwargs[param.name] = param.default
        else:
            msg = f"Variable params {param.name} not allowed"
            raise ValueError(msg)
    if len(init) == 1:
        return jax.lax.scan(lambda carry, x: fn(carry, *x, **kwargs), init[0], xs)
    return jax.lax.scan(lambda carry, x: fn(*carry, *x, **kwargs), cast("Carry", init), xs)  # pyright: ignore[reportGeneralTypeIssues]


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
