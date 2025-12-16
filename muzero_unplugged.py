"""A Jax implementation of the MuZero Unplugged algorithm with a recurrent policy:

```python
while True:
    trajectories = rollout(actor_critic(params), env)
    buffer.add(trajectories)
    for _ in range(num_epochs):
        batch = buffer.sample()
        targets = mcts(actor_critic(target_params), model(params))(batch)
        loss_fn = lambda params: kl(targets, rollout(actor_critic, model)(params)(batch))
        params -= grad(loss_fn)(params)
        target_params = (1 - tau) * target_params + tau * params
```
"""

from collections.abc import Callable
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
from flax import struct
from flax.core import FrozenDict
from flax.training import train_state
from jaxtyping import Array, Float, Key, Shaped
from xminigrid.environment import Environment, EnvParams

import utils
from alphazero_unplugged import Transition
from muzero_online import make_states as make_states_muzero
from nn import RNNConfig, from_timestep
from nn_muzero import ActorCriticOutput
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
    network: Any = field(default_factory=RNNConfig)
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
    # remove clip_eps to make tuning coefficients easier
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.1
    actor_coef: float = 0.1
    value_model_coef: float = 1.0
    reward_model_coef: float = 1.0
    consistency_coef: float = 0.01
    max_grad_norm: float = 0.5
    eval_episodes: int = 80
    seed: int = 42

    @property
    def num_minibatches(self) -> int:
        # support reusing muzero_online.make_states
        return 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.head_num_value_bins == 1:
            msg = "`head_num_value_bins` must be greater than one"
            raise ValueError(msg)
        self.loss_coefs = ActorCriticOutput(
            value=self.value_coef,
            actor=self.actor_coef,
            value_model=self.value_model_coef,
            actor_model=1.0,
            reward_model=self.reward_model_coef,
        ) | {
            # flip sign for maximize
            "entropy": -self.entropy_coef,
            "consistency": -self.consistency_coef,
        }


class TrainState(train_state.TrainState):
    target_params: FrozenDict[str, Any]
    apply_all: Callable = struct.field(pytree_node=False)
    apply_model: Callable = struct.field(pytree_node=False)


def make_states(config: TrainConfig) -> tuple:
    rng, kwargs, train_state, init_hstate = make_states_muzero(config)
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
                loss_coefs=config.loss_coefs,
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
        "embedding": hstates,
    }

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_hstate) -> tuple[mctx.RecurrentFnOutput, Any]:
        out = train_state.apply_model(train_state.target_params, prev_hstate, prev_action[:, None])
        pi, value, reward, hstate = jax.tree.map(lambda x: x.squeeze(1), out)
        out = {
            "reward": reward,
            "discount": jnp.ones_like(reward),
            "prior_logits": pi.logits,
            "value": value,
        }
        return mctx.RecurrentFnOutput(**out), hstate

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
    loss_coefs: ActorCriticOutput,
    num_value_bins: int,
    max_value: float,
    tau: float,
) -> tuple:
    def _loss_fn(params: FrozenDict):
        # RERUN NETWORK
        init_hstate = transitions.prev_hstate[:, 0]
        inputs = from_timestep(transitions.timestep, transitions.prev_action)
        dists, embs, emb_models, model_mask = train_state.apply_all(params, init_hstate, inputs)

        # CALCULATE SIMILARITY LOSS
        embs /= jnp.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8
        emb_models /= jnp.linalg.norm(emb_models, axis=-1, keepdims=True) + 1e-8
        cosines = jnp.sum(emb_models * jax.lax.stop_gradient(embs[:, None]), axis=-1)
        cosines = cosines.mean(where=model_mask, axis=-1).mean()

        # CALCULATE CLASSIFICATION LOSSES
        rewards, value_probs = (
            utils.transform_to_2hot(x, -max_value, max_value, num_value_bins)
            for x in (transitions.reward, targets)
        )
        probs = ActorCriticOutput(
            value=value_probs,
            actor=target_probs,
            # model rollout axis
            value_model=value_probs[:, None],
            actor_model=target_probs[:, None],
            reward_model=rewards[:, None],
        )
        masks = ActorCriticOutput(
            value=None,
            actor=None,
            value_model=model_mask,
            actor_model=model_mask,
            reward_model=model_mask,
        )
        loss_info = jax.tree.map(
            lambda probs, dist, where: Categorical(probs=probs)
            .kl_divergence(dist)
            .mean(where=where, axis=-1)
            .mean(),
            probs,
            dists,
            masks,
            is_leaf=lambda x: isinstance(x, Categorical),
        ) | {
            "entropy": dists["actor"].entropy().mean(),
            "consistency": cosines,
        }
        scaled_loss = jax.tree.map(lambda coef, loss: coef * loss, loss_coefs, loss_info)
        scaled_info = {f"scaled_{key}": loss for key, loss in scaled_loss.items()}
        return sum(scaled_loss.values()), loss_info | scaled_info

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
