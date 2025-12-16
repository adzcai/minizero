"""A Jax implementation of AlphaZero with a recurrent policy:

```python
while True:
    trajectories = rollout(mcts(actor_critic(params), env), env)
    targets = (trajectories.action_weights, lambda_returns(trajectories))
    for _ in range(num_epochs):
        for batch, targets in shuffle_minibatches(trajectories, targets):
            loss = lambda params: kl(targets, actor_critic(params)(batch))
            params -= grad(loss)(params)
```
"""
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import mctx
import pyrallis
from distrax import Categorical
from flax.training.train_state import TrainState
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
    num_envs: int = 8192
    num_steps: int = 16
    num_preplay: int = 0
    update_epochs: int = 16  # more than ppo for stronger update
    num_minibatches: int = 16
    mcts_simulations: int = 4
    total_timesteps: int = 1_000_000
    # optimization
    lr: float = 0.001
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    eval_episodes: int = 80
    seed: int = 42


class Transition(utils.Transition):
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    probs: Float[Array, " num_actions"]
    """The mcts probability distribution that `action` was sampled from."""
    timestep: TimeStep
    """The timestep."""
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""


def train(  # noqa: PLR0915
    rng: Key[Array, ""],
    train_state: TrainState,
    init_hstate: Float[Array, " num_envs_per_device rnn_num_layers rnn_hidden_dim"],
    *,
    env: Environment,
    env_params: EnvParams,
    test_env_params: EnvParams,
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
        def _env_step(actor_state: tuple, rng: Key[Array, ""], *, search: bool):
            timestep, prev_action, prev_hstate = actor_state

            # SELECT ACTION
            if search:
                hstate, probs, action, value = select_action_search(
                    rng,
                    train_state,
                    timestep,
                    prev_action,
                    prev_hstate,
                    env,
                    env_params,
                    config.mcts_simulations,
                )
            else:
                input = from_timestep(timestep, prev_action, add_axis=True)
                pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
                action = pi.sample(seed=rng)
                probs = None
                # squeeze seq_len where possible
                action, value, hstate = (x.squeeze(1) for x in (action, value, hstate))

            # STEP ENV
            next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, timestep, action)
            transition = Transition(
                done=next_timestep.last(),
                action=action,
                value=value,
                reward=next_timestep.reward,
                probs=probs,
                timestep=timestep,
                prev_action=prev_action,
            )
            actor_state = (next_timestep, action, hstate)
            return actor_state, (transition, prev_hstate)

        initial_hstate = runner_state[-1]
        # transitions: [seq_len, batch_size, ...]
        rng_step = jax.random.split(rng_step, config.num_steps)
        train_state, *actor_state = runner_state
        actor_state, (transitions, prev_hstate) = jax.lax.scan(
            # if preplay is enabled, only search during preplay
            partial(_env_step, search=config.num_preplay == 0),
            tuple(actor_state),
            rng_step,
        )

        # PREPLAY SIMULATION
        if config.num_preplay > 0:
            rng_update, rng_preplay = jax.random.split(rng_update)
            (timestep, prev_action, prev_hstate), (transitions, _) = preplay_transitions(
                rng_preplay,
                transitions.timestep,
                transitions.prev_action,
                prev_hstate,
                partial(_env_step, search=True),
                config.num_preplay,
            )
        else:
            timestep, prev_action, prev_hstate = actor_state

        # CALCULATE ADVANTAGE
        # calculate value of the last step for bootstrapping
        input = from_timestep(timestep, prev_action, add_axis=True)
        _, last_val, _ = train_state.apply_fn(train_state.params, prev_hstate, input)
        _, targets = utils.calculate_gae(
            transitions,
            last_val.squeeze(1),
            config.gamma,
            config.gae_lambda,
        )

        # UPDATE NETWORK
        def _update_epoch(update_state: tuple, rng: Key[Array, ""]):
            def _update_minbatch(train_state: TrainState, batch_info: tuple):
                init_hstate, transitions, targets = batch_info
                new_train_state, loss_info = update_networks(
                    train_state=train_state,
                    transitions=transitions,
                    init_hstate=init_hstate.squeeze(1),
                    targets=targets,
                    clip_eps=config.clip_eps,
                    vf_coef=config.vf_coef,
                    ent_coef=config.ent_coef,
                    num_value_bins=config.head_num_value_bins,
                    max_value=config.max_value,
                )
                return new_train_state, loss_info

            train_state, init_hstate, transitions, targets = update_state

            # MINIBATCHES PREPARATION
            permutation = jax.random.permutation(rng, config.num_envs_per_device)
            # [seq_len, batch_size, ...]
            batch = (init_hstate, transitions, targets)
            # [batch_size, seq_len, ...], as our model assumes
            batch = jax.tree.map(lambda x: x.swapaxes(0, 1), batch)

            shuffled_batch = jax.tree.map(lambda x: x[permutation], batch)
            # [num_minibatches, minibatch_size, ...]
            minibatches = jax.tree.map(
                lambda x: jnp.reshape(x, (config.num_minibatches, -1, *x.shape[1:])),
                shuffled_batch,
            )
            train_state, loss_info = jax.lax.scan(_update_minbatch, train_state, minibatches)

            update_state = (train_state, init_hstate, transitions, targets)
            return update_state, loss_info

        # [seq_len, batch_size, num_layers, hidden_dim]
        init_hstate = initial_hstate[None, :]
        update_state = (train_state, init_hstate, transitions, targets)
        rng_update = jax.random.split(rng_update, config.update_epochs)
        update_state, loss_info = jax.lax.scan(_update_epoch, update_state, rng_update)

        # averaging over minibatches then over epochs
        loss_info = jax.tree.map(lambda x: x.mean(-1).mean(-1), loss_info)

        train_state = update_state[0]
        # EVALUATE AGENT
        rng_eval = jax.random.split(rng_eval, config.eval_episodes_per_device)
        # vmap only on rngs
        eval_stats = jax.vmap(utils.rollout, in_axes=(0, None, None, None, None, None))(
            rng_eval,
            env,
            test_env_params,
            train_state,
            jnp.zeros_like(init_hstate[:, 0]),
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
        runner_state = (train_state, *actor_state)
        return runner_state, loss_info

    runner_state = (train_state, timestep, prev_action, init_hstate)
    rng_train = jax.random.split(rng_train, (config.num_updates, 3))
    runner_state, loss_info = jax.lax.scan(_update_step, runner_state, rng_train)
    return {"runner_state": runner_state, "loss_info": loss_info}


def select_action_search(
    rng: Key[Array, ""],
    train_state: TrainState,
    timestep: TimeStep,
    prev_action: Integer[Array, " batch seq_len"],
    prev_hstate: Float[Array, " batch seq_len num_layers hidden_dim"],
    env: Environment,
    env_params: EnvParams,
    mcts_simulations: int,
) -> tuple[
    Float[Array, " batch seq_len num_layers hidden_dim"],
    Float[Array, " batch seq_len num_actions"],
    Integer[Array, " batch seq_len"],
    Float[Array, " batch seq_len"],
]:
    # INITIAL PREDICTIONS
    input = from_timestep(timestep, prev_action, add_axis=True)
    pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
    prior_logits, value, hstate = (x.squeeze(1) for x in (pi.logits, value, hstate))
    root = {"prior_logits": prior_logits, "value": value, "embedding": (timestep, hstate)}

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_embedding) -> tuple:
        prev_timestep, prev_hstate = prev_embedding
        timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, prev_timestep, prev_action)
        input = from_timestep(timestep, prev_action, add_axis=True)
        pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
        prior_logits, value, hstate = (x.squeeze(1) for x in (pi.logits, value, hstate))
        out = {
            "reward": timestep.reward,
            "discount": timestep.discount,
            "prior_logits": prior_logits,
            "value": value,
        }
        return mctx.RecurrentFnOutput(**out), (timestep, hstate)

    # SELECT ACTION
    output = mctx.gumbel_muzero_policy(
        params=cast("Array", None),
        rng_key=rng,
        root=mctx.RootFnOutput(**root),
        recurrent_fn=_recurrent_fn,
        num_simulations=mcts_simulations,
    )
    value = cast("Array", output.search_tree.node_values)[:, mctx.Tree.ROOT_INDEX]
    probs, action = cast("Array", output.action_weights), cast("Array", output.action)
    return hstate, probs, action, value


def update_networks(
    train_state: TrainState,
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    init_hstate: Float[Array, " num_envs_per_device seq_len rnn_num_layers rnn_hidden_dim"],
    targets: Float[Array, " num_envs_per_device num_steps"],
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    num_value_bins: int,
    max_value: float,
) -> tuple[TrainState, dict]:
    def _loss_fn(params):
        # RERUN NETWORK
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
        actor_loss = Categorical(probs=transitions.probs).kl_divergence(pis).mean()
        entropy = pis.entropy().mean()

        total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
        loss_info = {"value_loss": value_loss, "actor_loss": actor_loss, "entropy": entropy}
        return total_loss, loss_info

    outs = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    (loss, loss_info), grads = jax.lax.pmean(outs, axis_name="devices")
    train_state = train_state.apply_gradients(grads=grads)
    return train_state, loss_info | {"total_loss": loss}


@pyrallis.wrap()
def main(config: TrainConfig) -> None:
    utils.run(config, make_states_ppo, train)


if __name__ == "__main__":
    main()
