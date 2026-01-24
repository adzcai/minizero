"""A Jax implementation of PPO with a recurrent policy:

```python
while True:
    trajectories = rollout(actor_critic(params), env)
    advantages = gae(trajectories)
    for _ in range(num_epochs):
        for batch, advantages in shuffle_minibatches(trajectories, advantages):
            loss = lambda params: ppo_loss(batch, advantages, actor_critic(params)(batch))
            params -= grad(loss)(params)
```

Adapted from xland-minigrid baselines:
https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/training/train_single_task.py
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, TypeVar, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import xminigrid
from distrax import Categorical
from einops import rearrange
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, Inexact, Integer, PRNGKeyArray
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

from minizero import utils
from minizero.fetch import GoalObservationWrapper
from minizero.networks import ActorCriticInput, NetworkConfig, transform_to_2hot


@dataclass
class TrainConfig(utils.Config):
    network: NetworkConfig = field(default_factory=NetworkConfig)

    # training
    num_envs: int = 8192
    num_steps: int = 16
    num_preplay: int = 0
    update_epochs: int = 1
    num_minibatches: int = 16
    total_timesteps: int = 1_000_000

    # optimization
    lr: float = 0.001
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5


class Transition(utils.Transition):
    action: Integer[Array, " *batch"]
    """The action taken from `timestep`."""
    log_prob: Float[Array, " *batch"]
    """The original log probability of taking this action."""
    timestep: Annotated[TimeStep, " *batch"]
    """The timestep."""
    prev_action: Integer[Array, " *batch"]
    """The previous action (before observing `timestep`)."""


def make_states(config: TrainConfig) -> tuple:
    # for learning rate scheduling
    def linear_schedule(count: Integer[Array, ""]):
        frac = 1.0 - (count // (config.num_minibatches * config.update_epochs)) / config.num_updates
        return config.lr * frac

    # setup environment
    env, env_params = xminigrid.registration.make(config.env_id)
    test_env_params = getattr(env, "test_params", lambda x: x)(env_params)
    env = GymAutoResetWrapper(env)
    env = DirectionObservationWrapper(env)
    env = GoalObservationWrapper(env)

    # for single-task XLand environments
    if config.benchmark_id is not None:
        assert "XLand-MiniGrid" in config.env_id, (
            "Benchmarks should be used only with XLand environments."
        )
        assert config.ruleset_id is not None, "Ruleset ID should be specified for benchmarks usage."
        benchmark = xminigrid.benchmarks.load_benchmark(config.benchmark_id)
        env_params = env_params.replace(ruleset=benchmark.get_ruleset(config.ruleset_id))

    # enabling image observations if needed
    if config.network.encoder.img_obs:
        from xminigrid.experimental.img_obs import RGBImgObservationWrapper

        env = RGBImgObservationWrapper(env)

    # setup training state
    rng = jr.key(config.seed)
    rng, rng_network = jr.split(rng)

    num_actions = env.num_actions(env_params)
    network = config.network.create(
        num_actions=num_actions,
        max_value=config.max_value,
    )
    init_hstate = network.rnn.init_hstate(config.num_envs_per_device)

    obs_shapes = cast("dict[str, tuple[int, ...]]", env.observation_shape(env_params))
    init_obs = ActorCriticInput(
        obs_img=jnp.zeros(obs_shapes["img"], dtype=jnp.uint8),
        obs_dir=jnp.zeros(obs_shapes["direction"]),
        obs_goal=jnp.zeros(obs_shapes["goal_encoding"], dtype=jnp.uint8),
        reset=jnp.asarray(False),
        prev_action=jnp.asarray(0),
        prev_reward=jnp.asarray(0.0),
    )
    init_obs = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (config.num_envs_per_device, *x.shape)), init_obs
    )

    network_params = network.init(rng_network, init_hstate, init_obs)
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=linear_schedule, eps=1e-8),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)

    kwargs = {
        "env": env,
        "env_params": env_params,
        "test_env_params": test_env_params,
        "config": config,
    }
    return rng, kwargs, train_state, init_hstate


def train(
    rng: PRNGKeyArray,
    train_state: TrainState,
    init_hstate: Inexact[Array, " batch rnn_num_layers rnn_hidden_dim"],
    *,
    env: Environment,
    env_params: EnvParams,
    test_env_params: EnvParams,
    config: TrainConfig,
) -> dict:
    rng_reset, rng_train = jr.split(rng)
    rng_reset = jr.split(rng_reset, config.num_envs_per_device)

    # TRAIN LOOP
    @utils.loop
    def _update_step(
        train_state=train_state,
        prev_hstate=init_hstate,
        prev_action=jnp.zeros(config.num_envs_per_device, dtype=jnp.int32),
        timestep=jax.vmap(env.reset, in_axes=(None, 0))(env_params, rng_reset),
        /,
        rngs=jr.split(rng_train, (config.num_updates, 3)),
    ):
        rng_step, rng_update, rng_eval = rngs

        # COLLECT TRAJECTORIES
        @utils.loop
        def _env_step(
            prev_hstate=prev_hstate,
            prev_action=prev_action,
            timestep=timestep,
            /,
            rng=jr.split(rng_step, config.num_steps),
        ):
            # SELECT ACTION
            input = ActorCriticInput.from_timestep(timestep, prev_action)
            pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
            action, log_prob = pi.sample_and_log_prob(seed=rng)

            # STEP ENV
            next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, timestep, action)
            transition = Transition(
                done=next_timestep.last(),
                action=action,
                value=value,
                reward=next_timestep.reward,
                log_prob=log_prob,
                timestep=timestep,
                prev_action=prev_action,
            )
            return (hstate, action, next_timestep), (transition, prev_hstate)

        # transitions: [seq_len, batch_size, ...]
        actor_state, (transitions, prev_hstate) = _env_step

        # PREPLAY SIMULATION
        if config.num_preplay > 0 and False:
            rng_update, rng_preplay = jr.split(rng_update)
            (timestep, prev_action, prev_hstate), (transitions, _) = preplay_transitions(
                rng_preplay,
                transitions.timestep,
                transitions.prev_action,
                prev_hstate,
                _env_step,
                config.num_preplay,
            )
        else:
            prev_hstate, prev_action, timestep = actor_state

        # CALCULATE ADVANTAGE
        # calculate value of the last step for bootstrapping
        input = ActorCriticInput.from_timestep(timestep, prev_action)
        _, last_val, _ = train_state.apply_fn(train_state.params, prev_hstate, input)
        advantages, targets = jax.vmap(utils.calculate_gae, (1, 0, None, None), 1)(
            transitions, last_val, config.gamma, config.gae_lambda
        )

        # UPDATE NETWORK
        @utils.loop
        def _update_epoch(
            train_state=train_state, /, rng=jr.split(rng_update, config.update_epochs)
        ):
            permutation = jr.permutation(rng, config.num_envs_per_device)
            prev_hstate_, *batch = jax.tree.map(
                lambda x: rearrange(
                    x[:, permutation],
                    "seq (num_minibatches batch_size) ... -> num_minibatches batch_size seq ...",
                    num_minibatches=config.num_minibatches,
                ),
                (prev_hstate[jnp.newaxis], transitions, advantages, targets),
            )
            prev_hstate_ = prev_hstate_.squeeze(2)

            return jax.lax.scan(
                lambda train_state, minibatch: update_networks(
                    train_state,
                    *minibatch,
                    clip_eps=config.clip_eps,
                    vf_coef=config.vf_coef,
                    ent_coef=config.ent_coef,
                    num_value_bins=config.network.heads.num_bins,
                    max_value=config.max_value,
                ),
                train_state,
                (prev_hstate_, *batch),
            )

        train_state, loss_info = _update_epoch
        # averaging over minibatches and epochs
        loss_info = jax.tree.map(lambda x: x.mean((-2, -1)), loss_info)

        # EVALUATE AGENT
        rng_eval = jr.split(rng_eval, config.eval_episodes_per_device)
        # vmap only on rngs
        eval_stats = jax.vmap(utils.rollout, in_axes=(0, None, None, None, None))(
            rng_eval, env, test_env_params, train_state, init_hstate[0]
        )
        eval_stats = jax.lax.pmean(eval_stats, axis_name="devices")
        loss_info.update(
            {
                "eval/returns": eval_stats.reward.mean(0),
                "eval/lengths": eval_stats.length.mean(0),
                "lr": train_state.opt_state[-1].hyperparams["learning_rate"],
                "train_step": train_state.step,
            },
        )
        jax.debug.print("{:.2f} ± {:.2f}", eval_stats.reward.mean(0), eval_stats.reward.std(0))
        return (train_state, *actor_state), loss_info

    runner_state, loss_info = _update_step
    return {"runner_state": runner_state, "loss_info": loss_info}


Y = TypeVar("Y")


def preplay_transitions(
    prev_hstate: Inexact[Array, " seq_len batch num_layers hidden_dim"],
    prev_action: Integer[Array, " seq_len batch"],
    timestep: Annotated[TimeStep, " seq_len batch"],
    rng: PRNGKeyArray,
    *,
    env_step: Callable[
        [
            tuple[Float[Array, " batch num_layers hidden_dim"], Integer[Array, " batch"], TimeStep],
            PRNGKeyArray,
        ],
        tuple[
            tuple[Float[Array, " batch num_layers hidden_dim"], Integer[Array, " batch"], TimeStep],
            Y,
        ],
    ],
    num_preplay: int,
) -> tuple[tuple[TimeStep, Array, Array], Y]:
    rng_goal_S, rng_goal_B, rng_simulate = jr.split(rng, 3)

    # shuffle goal encodings
    goal_encoding = jr.permutation(rng_goal_S, timestep.state.goal_encoding, axis=0)
    goal_encoding = jr.permutation(rng_goal_B, goal_encoding, axis=1)
    timestep = timestep.replace(
        state=timestep.state.replace(goal_encoding=goal_encoding),
        observation={**timestep.observation, "goal_encoding": goal_encoding},
    )

    # COLLECT TRAJECTORIES
    actor_state = (timestep, prev_action, prev_hstate)
    # map along axis zero (num_steps)
    # carry has shape (num_steps, num_envs_per_device) to reuse _env_step across envs
    rng_simulate = jr.split(rng_simulate, (num_preplay, prev_action.shape[0]))
    actor_state, transitions = jax.lax.scan(jax.vmap(env_step), actor_state, rng_simulate)
    # flatten num_steps and batch_size axes
    timestep, prev_action, prev_hstate = jax.tree.map(
        lambda x: x.reshape(-1, *x.shape[2:]),
        actor_state,
    )
    transitions = jax.tree.map(lambda x: x.reshape(num_preplay, -1, *x.shape[3:]), transitions)
    return (timestep, prev_action, prev_hstate), transitions


def update_networks(
    train_state: TrainState,
    init_hstate: Inexact[Array, " batch rnn_num_layers rnn_hidden_dim"],
    transitions: Annotated[Transition, " batch seq_len"],
    advantages: Float[Array, " batch seq_len"],
    targets: Float[Array, " batch seq_len"],
    *,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    num_value_bins: int,
    max_value: float,
) -> tuple[TrainState, dict]:
    # NORMALIZE ADVANTAGES
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    def _loss_fn(params):
        # RERUN NETWORK
        input = ActorCriticInput.from_timestep(transitions.timestep, transitions.prev_action)
        pis, values, _ = train_state.apply_fn(
            params, init_hstate, input, single=False, scalar_value=False
        )
        log_probs = pis.log_prob(transitions.action)

        # CALCULATE VALUE LOSS
        if num_value_bins != 1:
            value_probs = transform_to_2hot(targets, max_value, num_value_bins)
            # careful for numerical instability issues
            value_loss = Categorical(probs=value_probs).kl_divergence(values).mean()
        else:
            value_pred_clipped = transitions.value + (values - transitions.value).clip(
                -clip_eps,
                clip_eps,
            )
            value_loss = jnp.square(values - targets)
            value_loss_clipped = jnp.square(value_pred_clipped - targets)
            value_loss = 0.5 * jnp.maximum(value_loss, value_loss_clipped).mean()

        # CALCULATE ACTOR LOSS
        ratio = jnp.exp(log_probs - transitions.log_prob)
        actor_loss1 = advantages * ratio
        actor_loss2 = advantages * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        actor_loss = -jnp.minimum(actor_loss1, actor_loss2).mean()
        entropy = pis.entropy().mean()

        total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
        loss_info = {"value_loss": value_loss, "actor_loss": actor_loss, "entropy": entropy}
        return total_loss, loss_info

    outs = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    (loss, loss_info), grads = jax.lax.pmean(outs, axis_name="devices")
    train_state = train_state.apply_gradients(grads=grads)
    return train_state, loss_info | {"total_loss": loss}


if __name__ == "__main__":
    import tyro

    config = tyro.cli(TrainConfig)
    utils.run(config, make_states, train)
