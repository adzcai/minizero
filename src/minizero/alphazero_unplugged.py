"""A Jax implementation of the AlphaZero Unplugged algorithm with a recurrent policy:

```python
while True:
    trajectories = rollout(actor_critic(params), env)
    buffer.add(trajectories)
    for _ in range(num_epochs):
        batch = buffer.sample()
        targets = mcts(actor_critic(target_params), env)(batch)
        loss_fn = lambda params: kl(targets, actor_critic(params)(batch))
        params -= grad(loss_fn)(params)
        target_params = (1 - tau) * target_params + tau * params
```
"""

from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Annotated, Any, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import mctx
import optax
from distrax import Categorical
from flashbax import prioritised_trajectory_buffer as replay
from flax import struct
from flax.core import FrozenDict
from flax.training import train_state
from jaxtyping import Array, Float, Inexact, PRNGKeyArray, Shaped
from xminigrid.environment import Environment, EnvParams

from minizero import alphazero_online, utils
from minizero.networks import (
    ActorCriticInput,
    NetworkConfig,
    transform_from_2hot,
    transform_to_2hot,
)
from minizero.ppo import TrainConfig as PPOTrainConfig
from minizero.ppo import make_states as make_states_ppo
from minizero.ppo import preplay_transitions


@dataclass
class TrainConfig(PPOTrainConfig):
    network: NetworkConfig = field(default_factory=NetworkConfig)

    # training
    num_envs: int = 512  # smaller than PPO due to buffer memory
    num_steps: int = 16
    num_preplay: int = 0
    update_epochs: int = 32  # more than online due to offline data
    num_minibatches: int = 1  # placeholder
    mcts_simulations: int = 4
    total_timesteps: int = 100_000

    # optimization
    lr: float = 0.001
    tau: float = 0.05
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5

    # prioritised buffer
    buffer_factor: int = 4
    """Number of trajectories (`num_steps` transitions) in buffer"""
    sampling_exponent: float = 0.0  # uniform by default
    priority_ord: float = 1.0
    """Norm ord to use for aggregating TD errors across trajectory"""
    importance_exponent: float = 0.6


class TrainState(train_state.TrainState):
    target_params: FrozenDict[str, Any] = struct.field(pytree_node=True)


class Transition(alphazero_online.Transition):
    """Goes into the buffer."""

    prev_hstate: Inexact[Array, " *batch rnn_num_layers rnn_hidden_dim"]
    """The previous hidden state (before observing `timestep`)."""


def make_states(config: TrainConfig) -> tuple:
    rng, kwargs, train_state, init_hstate = make_states_ppo(config)
    train_state = TrainState(**asdict(train_state), target_params=train_state.params)
    buffer = replay.make_prioritised_trajectory_buffer(
        add_batch_size=config.num_envs_per_device,
        sample_batch_size=config.num_envs_per_device,
        sample_sequence_length=config.num_steps,
        period=config.num_steps,
        min_length_time_axis=config.num_steps,
        max_length_time_axis=config.num_steps * config.buffer_factor,
        priority_exponent=config.sampling_exponent,
    )
    buf_state = buffer.init(
        Transition(
            done=jnp.zeros((), dtype=bool),
            action=jnp.asarray(0),
            value=jnp.asarray(0.0),
            reward=jnp.asarray(0.0),
            timestep=jax.eval_shape(kwargs["env"].reset, kwargs["env_params"], jr.key(0)),
            prev_action=jnp.asarray(0),
            prev_hstate=init_hstate[0],
        ),
    )
    return rng, {**kwargs, "buffer": buffer}, train_state, init_hstate, buf_state


def train(
    rng: PRNGKeyArray,
    train_state: TrainState,
    init_hstate: Inexact[Array, " batch rnn_num_layers rnn_hidden_dim"],
    buf_state: replay.PrioritisedTrajectoryBufferState,
    *,
    env: Environment,
    env_params: EnvParams,
    test_env_params: EnvParams,
    buffer: replay.PrioritisedTrajectoryBuffer,
    config: TrainConfig,
) -> dict:
    rng_reset, rng_train = jr.split(rng)
    rng_reset = jr.split(rng_reset, config.num_envs_per_device)

    # TRAIN LOOP
    @utils.loop
    def _update_step(
        train_state=train_state,
        buf_state=buf_state,
        prev_hstate=init_hstate,
        prev_action=jnp.zeros(config.num_envs_per_device, dtype=jnp.int32),
        timestep=jax.vmap(env.reset, in_axes=(None, 0))(env_params, rng_reset),
        /,
        rngs=jr.split(rng_train, (config.num_updates, 3)),
    ):
        rng_step, rng_update, rng_eval = rngs

        # COLLECT TRAJECTORIES
        def _env_step(
            prev_hstate=prev_hstate,
            prev_action=prev_action,
            timestep=timestep,
            /,
            rng=jr.split(rng_step, config.num_steps),
            *,
            target: bool = False,
        ):
            # SELECT ACTION (NO SEARCH)
            input = ActorCriticInput.from_timestep(timestep, prev_action)
            params = train_state.target_params if target else train_state.params
            pi, value, hstate = train_state.apply_fn(params, prev_hstate, input)
            action = pi.sample(seed=rng)

            # STEP ENV
            next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, timestep, action)
            transition = Transition(
                done=next_timestep.last(),
                action=action,
                value=value,
                reward=next_timestep.reward,
                timestep=timestep,
                prev_action=prev_action,
                prev_hstate=prev_hstate,
            )
            return (hstate, action, next_timestep), transition

        # transitions: [seq_len, batch_size, ...]
        actor_state, transitions = utils.loop(_env_step)
        buf_state = buffer.add(buf_state, jax.tree.map(lambda x: x.swapaxes(0, 1), transitions))

        # UPDATE NETWORK
        @utils.loop
        def _update_epoch(
            train_state=train_state,
            buf_state=buf_state,
            /,
            rngs=jr.split(rng_update, (config.update_epochs, 2)),
        ):
            rng_sample, rng_targets = rngs

            # sample batch from buffer
            batch: replay.PrioritisedTrajectoryBufferSample = buffer.sample(buf_state, rng_sample)
            transitions: Transition = batch.experience
            importance_weights = jnp.reciprocal(batch.probabilities) ** config.importance_exponent
            importance_weights /= jnp.max(importance_weights)

            # PREPLAY SIMULATION
            if config.num_preplay > 0:
                rng_targets, rng_preplay = jr.split(rng_targets)
                _, transitions = preplay_transitions(
                    transitions.prev_hstate,
                    transitions.prev_action,
                    transitions.timestep,
                    rng_preplay,
                    # preplay simulations using target network
                    env_step=partial(_env_step, target=True),
                    num_preplay=config.num_preplay,
                )

            targets, action_probs = calculate_targets(
                train_state,
                transitions,
                rng_targets,
                env=env,
                env_params=env_params,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                mcts_simulations=config.mcts_simulations,
            )

            train_state, loss_info, priorities = update_networks(
                train_state,
                transitions.prev_hstate[:, 0],
                transitions,
                importance_weights,
                targets,
                action_probs,
                vf_coef=config.vf_coef,
                ent_coef=config.ent_coef,
                num_value_bins=config.network.heads.num_bins,
                max_value=config.max_value,
                tau=config.tau,
                priority_ord=config.priority_ord,
            )

            # update priorities
            buf_state = buffer.set_priorities(buf_state, batch.indices, priorities)
            return (train_state, buf_state), loss_info

        (train_state, buf_state), loss_info = _update_epoch
        # averaging over minibatches
        loss_info = jax.tree.map(lambda x: x.mean(-1), loss_info)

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
        return (train_state, buf_state, *actor_state), loss_info

    runner_state, loss_info = _update_step
    return {"runner_state": runner_state, "loss_info": loss_info}


def calculate_targets(
    train_state: TrainState,
    transitions: Shaped[Transition, " batch seq_len"],
    rng: PRNGKeyArray,
    *,
    env: Environment,
    env_params: EnvParams,
    gamma: float,
    gae_lambda: float,
    mcts_simulations: int,
) -> tuple[Float[Array, " batch seq_len"], Float[Array, " batch seq_len num_actions"]]:
    # use target network throughout
    # INITIAL PREDICTIONS
    prev_hstate = transitions.prev_hstate[:, 0]
    inputs = ActorCriticInput.from_timestep(transitions.timestep, transitions.prev_action)
    pis, values, hstates = train_state.apply_fn(
        train_state.target_params, prev_hstate, inputs, single=False
    )
    roots = {
        "prior_logits": pis.logits,
        "value": values,
        "embedding": (transitions.timestep, hstates),
    }

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_embedding) -> tuple[mctx.RecurrentFnOutput, Any]:
        prev_timestep, prev_hstate = prev_embedding
        timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, prev_timestep, prev_action)
        input = ActorCriticInput.from_timestep(timestep, prev_action)
        pi, value, hstate = train_state.apply_fn(train_state.target_params, prev_hstate, input)
        out = {
            "reward": timestep.reward,
            "discount": timestep.discount,
            "prior_logits": pi.logits,
            "value": value,
        }
        return mctx.RecurrentFnOutput(**out), (timestep, hstate)

    # SELECT ACTION
    # vmap across time axis (mcts batch across env axis)
    outputs = jax.vmap(
        lambda rng, root: mctx.gumbel_muzero_policy(
            params=cast("Array", None),
            rng_key=rng,
            root=mctx.RootFnOutput(**root),
            recurrent_fn=_recurrent_fn,
            num_simulations=mcts_simulations,
        ),
        in_axes=(0, 1),
        out_axes=1,
    )(jr.split(rng, values.shape[1]), roots)
    values = cast("Array", outputs.search_tree.node_values)[:, :, mctx.Tree.ROOT_INDEX]
    action_probs = cast("Array", outputs.action_weights)

    # CALCULATE ADVANTAGES
    # add final transition
    timestep, action = jax.tree.map(lambda x: x[:, -1], (transitions.timestep, transitions.action))
    next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, timestep, action)
    inputs = ActorCriticInput.from_timestep(next_timestep, action)
    _, last_val, _ = train_state.apply_fn(train_state.target_params, hstates[:, -1], inputs)
    _, returns = jax.vmap(utils.calculate_gae, (0, 0, None, None))(
        transitions.replace(value=values), last_val, gamma, gae_lambda
    )

    return returns, action_probs


def update_networks(
    train_state: TrainState,
    init_hstate: Inexact[Array, " batch rnn_num_layers rnn_hidden_dim"],
    transitions: Annotated[Transition, " batch seq_len"],
    importance_weights: Float[Array, " batch"],
    targets: Float[Array, " batch seq_len"],
    action_probs: Float[Array, " batch seq_len num_actions"],
    *,
    vf_coef: float,
    ent_coef: float,
    num_value_bins: int,
    max_value: float,
    tau: float,
    priority_ord: float,
) -> tuple[TrainState, dict, Float[Array, " batch"]]:
    def _loss_fn(params):
        # RERUN NETWORK
        input = ActorCriticInput.from_timestep(transitions.timestep, transitions.prev_action)
        pis, values, _ = train_state.apply_fn(
            params, init_hstate, input, single=False, scalar_value=False
        )

        # CALCULATE VALUE LOSS
        value_probs = transform_to_2hot(targets, max_value, num_value_bins)
        # careful for numerical instability issues
        value_loss = Categorical(probs=value_probs).kl_divergence(values)

        # CALCULATE ACTOR LOSS
        actor_loss = Categorical(probs=action_probs).kl_divergence(pis)
        entropy = pis.entropy()

        total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
        loss_info = {"value_loss": value_loss, "actor_loss": actor_loss, "entropy": entropy}
        total_loss = jnp.mean(importance_weights[:, jnp.newaxis] * total_loss)
        loss_info = jax.tree.map(jnp.mean, loss_info)

        # calculate new priorities
        values = transform_from_2hot(values.logits, max_value, num_value_bins)
        priority = jnp.linalg.norm(values - targets, ord=priority_ord, axis=1) / (
            targets.shape[1] ** (1 / priority_ord)
        )
        return total_loss, (loss_info, priority)

    outs = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    (loss, (loss_info, priority)), grads = jax.lax.pmean(outs, axis_name="devices")
    train_state = train_state.apply_gradients(grads=grads)

    # update target
    target_params = optax.incremental_update(
        new_tensors=train_state.params,
        old_tensors=train_state.target_params,
        step_size=tau,
    )
    train_state = train_state.replace(target_params=target_params)
    return train_state, loss_info | {"total_loss": loss}, priority


if __name__ == "__main__":
    import tyro

    config = tyro.cli(TrainConfig)
    utils.run(config, make_states, train)
