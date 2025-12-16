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
from typing import Any, cast

import flashbax
import jax
import jax.numpy as jnp
import mctx
import optax
import pyrallis
from distrax import Categorical
from flax.core import FrozenDict
from flax.training import train_state
from jaxtyping import Array, Float, Integer, Key, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep

import utils
from nn import from_timestep
from nn_s5 import S5Config
from ppo_rnn import make_states as make_states_ppo
from ppo_rnn import preplay_transitions


@dataclass
class TrainConfig(utils.Config):
    project: str = "minizero"
    group: str = "v0"
    name: str = None
    env_id: str = "MiniGrid-Empty-6x6"
    max_value: float = 1.0
    benchmark_id: str = None
    ruleset_id: int = None
    img_obs: bool = False
    # agent
    obs_emb_dim: int = 16
    goal_emb_dim: int = 0
    action_emb_dim: int = 16
    network: Any = field(default_factory=S5Config)
    head_hidden_dim: int = 256
    head_num_layers: int = 1
    head_activation: str = "leaky_relu"
    head_num_value_bins: int = 21
    # training
    enable_bf16: bool = False
    num_envs: int = 512  # smaller than PPO due to buffer memory
    num_steps: int = 16
    num_preplay: int = 0
    buffer_factor: int = 4
    update_epochs: int = 32  # more than online due to offline data
    mcts_simulations: int = 4
    total_timesteps: int = 1_000_000
    # optimization
    lr: float = 0.001
    tau: float = 0.05
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    eval_episodes: int = 80
    seed: int = 42

    @property
    def num_minibatches(self) -> int:
        # support reusing ppo_rnn.make_states
        return 1


class TrainState(train_state.TrainState):
    target_params: FrozenDict[str, Any]


class Transition(utils.Transition):
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    timestep: TimeStep
    """The timestep."""
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""
    prev_hstate: Float[Array, " rnn_num_layers rnn_hidden_dim"]
    """The previous hidden state (before observing `timestep`)."""


def make_states(config: TrainConfig) -> tuple:
    rng, kwargs, train_state, init_hstate = make_states_ppo(config)
    train_state = TrainState(**asdict(train_state), target_params=train_state.params)
    buffer = flashbax.make_trajectory_buffer(
        add_batch_size=config.num_envs_per_device,
        sample_batch_size=config.num_envs_per_device,
        sample_sequence_length=config.num_steps,
        period=1,
        min_length_time_axis=config.num_steps,
        max_length_time_axis=config.num_steps * config.buffer_factor,
    )
    buf_state = buffer.init(
        Transition(
            done=jnp.zeros((), dtype=bool),
            action=jnp.asarray(0),
            value=jnp.asarray(0.0),
            reward=jnp.asarray(0.0),
            timestep=jax.eval_shape(kwargs["env"].reset, kwargs["env_params"], jax.random.key(0)),
            prev_action=jnp.asarray(0),
            prev_hstate=init_hstate[0],
        ),
    )
    return rng, {**kwargs, "buffer": buffer}, train_state, init_hstate, buf_state


def train(
    rng: Key[Array, ""],
    train_state: TrainState,
    init_hstate: Float[Array, " num_envs_per_device rnn_num_layers rnn_hidden_size"],
    buf_state: flashbax.trajectory_buffer.TrajectoryBufferState,
    *,
    env: Environment,
    env_params: EnvParams,
    test_env_params: EnvParams,
    buffer: flashbax.trajectory_buffer.TrajectoryBuffer,
    config: TrainConfig,
) -> dict:
    rng_reset, rng_train = jax.random.split(rng)

    # INIT ENV
    rng_reset = jax.random.split(rng_reset, config.num_envs_per_device)
    timestep = jax.vmap(env.reset, in_axes=(None, 0))(env_params, rng_reset)
    prev_action = jnp.zeros(config.num_envs_per_device, dtype=jnp.int32)

    # TRAIN LOOP
    def _update_step(runner_state: tuple, rngs: Key[Array, " 3"]):
        rng_step, rng_update, rng_eval = rngs

        # COLLECT TRAJECTORIES
        def _env_step(actor_state: tuple, rng: Key[Array, ""], *, target: bool = False):
            timestep, prev_action, prev_hstate = actor_state

            # SELECT ACTION
            input = from_timestep(timestep, prev_action, add_axis=True)
            params = train_state.target_params if target else train_state.params
            pi, value, hstate = train_state.apply_fn(params, prev_hstate, input)
            action = pi.sample(seed=rng)
            # squeeze seq_len where possible
            action, value, hstate = (x.squeeze(1) for x in (action, value, hstate))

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
            actor_state = (next_timestep, action, hstate)
            return actor_state, transition

        # transitions: [seq_len, batch_size, ...]
        rng_step = jax.random.split(rng_step, config.num_steps)
        train_state, buf_state, *actor_state = runner_state
        actor_state, transitions = jax.lax.scan(_env_step, tuple(actor_state), rng_step)
        buf_state = buffer.add(buf_state, jax.tree.map(lambda x: x.swapaxes(0, 1), transitions))

        # UPDATE NETWORK
        def _update_epoch(train_state: TrainState, rngs: Key[Array, " 2"]):
            rng_sample, rng_targets = rngs
            transitions: Transition = buffer.sample(buf_state, rng_sample).experience
            # PREPLAY SIMULATION
            if config.num_preplay > 0:
                rng_targets, rng_preplay = jax.random.split(rng_targets)
                _, transitions = preplay_transitions(
                    rng_preplay,
                    transitions.timestep,
                    transitions.prev_action,
                    transitions.prev_hstate,
                    # preplay simulations using target network
                    partial(_env_step, target=True),
                    config.num_preplay,
                )
            targets, action_probs = calculate_targets(
                train_state,
                transitions,
                env,
                env_params,
                config.gamma,
                config.gae_lambda,
                config.mcts_simulations,
                rng_targets,
            )
            train_state, loss_info = update_networks(
                train_state=train_state,
                transitions=transitions,
                targets=targets,
                target_probs=action_probs,
                clip_eps=config.clip_eps,
                vf_coef=config.vf_coef,
                ent_coef=config.ent_coef,
                num_value_bins=config.head_num_value_bins,
                max_value=config.max_value,
                tau=config.tau,
            )
            return train_state, loss_info

        # [seq_len, batch_size, num_layers, hidden_dim]
        rng_update = jax.random.split(rng_update, (config.update_epochs, 2))
        train_state, loss_info = jax.lax.scan(_update_epoch, train_state, rng_update)

        # averaging over minibatches then over epochs
        loss_info = jax.tree.map(lambda x: x.mean(-1), loss_info)

        # EVALUATE AGENT
        rng_eval = jax.random.split(rng_eval, config.eval_episodes_per_device)
        # vmap only on rngs
        eval_stats = jax.vmap(utils.rollout, in_axes=(0, None, None, None, None, None))(
            rng_eval,
            env,
            test_env_params,
            train_state,
            jnp.zeros_like(init_hstate[:1]),
            1,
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
        runner_state = (train_state, buf_state, *actor_state)
        return runner_state, loss_info

    runner_state = (train_state, buf_state, timestep, prev_action, init_hstate)
    rng_train = jax.random.split(rng_train, (config.num_updates, 3))
    runner_state, loss_info = jax.lax.scan(_update_step, runner_state, rng_train)
    return {"runner_state": runner_state, "loss_info": loss_info}


def calculate_targets(
    train_state: TrainState,
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    env: Environment,
    env_params: EnvParams,
    gamma: float,
    gae_lambda: float,
    mcts_simulations: int,
    rng: Array,
) -> tuple[Array, Array]:
    # use target network throughout
    # INITIAL PREDICTIONS
    prev_hstate = transitions.prev_hstate[:, 0]
    inputs = from_timestep(transitions.timestep, transitions.prev_action)
    pis, values, hstates = train_state.apply_fn(train_state.target_params, prev_hstate, inputs)
    roots = {
        "prior_logits": pis.logits,
        "value": values,
        "embedding": (transitions.timestep, hstates),
    }

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_embedding) -> tuple[mctx.RecurrentFnOutput, Any]:
        prev_timestep, prev_hstate = prev_embedding
        timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, prev_timestep, prev_action)
        input = from_timestep(timestep, prev_action, add_axis=True)
        pi, value, hstate = train_state.apply_fn(train_state.target_params, prev_hstate, input)
        prior_logits, value, hstate = (x.squeeze(1) for x in (pi.logits, value, hstate))
        out = {
            "reward": timestep.reward,
            "discount": timestep.discount,
            "prior_logits": prior_logits,
            "value": value,
        }
        return mctx.RecurrentFnOutput(**out), (timestep, hstate)

    # SELECT ACTION
    # vmap across time axis (batch across env axis)
    rng = jax.random.split(rng, values.shape[1])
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
    )(rng, roots)
    values = cast("Array", outputs.search_tree.node_values)[:, :, mctx.Tree.ROOT_INDEX]
    probs = cast("Array", outputs.action_weights)

    # CALCULATE ADVANTAGES
    # add final transition
    timestep, action = jax.tree.map(lambda x: x[:, -1], (transitions.timestep, transitions.action))
    next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, timestep, action)
    inputs = from_timestep(next_timestep, action, add_axis=True)
    _, last_val, _ = train_state.apply_fn(train_state.target_params, hstates[:, -1], inputs)
    last_val = last_val.squeeze(1)
    transitions = jax.tree.map(lambda x: x.swapaxes(0, 1), transitions.replace(value=values))
    _, returns = utils.calculate_gae(transitions, last_val, gamma, gae_lambda)
    returns = returns.swapaxes(0, 1)

    return returns, probs


def update_networks(
    train_state: TrainState,
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    targets: Float[Array, " num_envs_per_device num_steps"],
    target_probs: Float[Array, " num_envs_per_device num_steps"],
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    num_value_bins: int,
    max_value: float,
    tau: float,
) -> tuple[TrainState, dict]:
    def _loss_fn(params: FrozenDict):
        # RERUN NETWORK
        init_hstate = transitions.prev_hstate[:, 0]
        input = from_timestep(transitions.timestep, transitions.prev_action)
        pis, values, _ = train_state.apply_fn(params, init_hstate, input, scalar_value=False)

        # CALCULATE VALUE LOSS
        if num_value_bins != 1:
            value_probs = utils.transform_to_2hot(targets, -max_value, max_value, num_value_bins)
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
        actor_loss = Categorical(probs=target_probs).kl_divergence(pis).mean()
        entropy = pis.entropy().mean()

        total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
        loss_info = {"value_loss": value_loss, "actor_loss": actor_loss, "entropy": entropy}
        return total_loss, loss_info

    outs = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    (loss, loss_info), grads = jax.lax.pmean(outs, axis_name="devices")
    train_state = train_state.apply_gradients(grads=grads)
    # update target
    target_params = optax.incremental_update(
        new_tensors=train_state.params,
        old_tensors=train_state.target_params,
        step_size=tau,
    )
    train_state = train_state.replace(target_params=target_params)
    return train_state, loss_info | {"total_loss": loss}


@pyrallis.wrap()
def main(config: TrainConfig) -> None:
    utils.run(config, make_states, train)


if __name__ == "__main__":
    main()
