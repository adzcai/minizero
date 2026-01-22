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
from typing import Annotated, Any, TypeVar, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import mctx
from distrax import Categorical
from einops import rearrange
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, Inexact, Integer, PRNGKeyArray
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep

from minizero import utils
from minizero.networks import ActorCriticInput, NetworkConfig
from minizero.ppo import TrainConfig as PPOTrainConfig
from minizero.ppo import make_states, preplay_transitions


@dataclass
class TrainConfig(PPOTrainConfig):
    network: NetworkConfig = field(default_factory=NetworkConfig)

    # training
    num_envs: int = 8192
    num_steps: int = 16
    num_preplay: int = 0
    update_epochs: int = 16  # more than ppo for stronger update
    num_minibatches: int = 16
    mcts_simulations: int = 4
    total_timesteps: int = 1_000_000

    # optimization
    lr: float = 0.001
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5


class Transition(utils.Transition):
    action: Integer[Array, " *batch"]
    """The action taken from `timestep`."""
    timestep: Annotated[TimeStep, " *batch"]
    """The timestep."""
    prev_action: Integer[Array, " *batch"]
    """The previous action (before observing `timestep`)."""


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
            *,
            search=config.num_preplay == 0,
        ):
            # SELECT ACTION
            if search:
                hstate, probs, action, value = select_action_search(
                    train_state,
                    prev_hstate,
                    prev_action,
                    timestep,
                    rng,
                    env=env,
                    env_params=env_params,
                    mcts_simulations=config.mcts_simulations,
                )
            else:
                input = ActorCriticInput.from_timestep(timestep, prev_action)
                pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
                action = pi.sample(seed=rng)
                probs = None

            # STEP ENV
            next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, timestep, action)
            transition = Transition(
                done=next_timestep.last(),
                action=action,
                value=value,
                reward=next_timestep.reward,
                timestep=timestep,
                prev_action=prev_action,
            )
            return (hstate, action, next_timestep), (transition, probs, prev_hstate)

        # transitions: [seq_len, batch_size, ...]
        actor_state, (transitions, action_probs, prev_hstate) = _env_step

        # PREPLAY SIMULATION
        if config.num_preplay > 0 and False:
            rng_update, rng_preplay = jr.split(rng_update)
            (timestep, prev_action, prev_hstate), (transitions, _) = preplay_transitions(
                rng_preplay,
                transitions.timestep,
                transitions.prev_action,
                prev_hstate,
                partial(_env_step, search=True),
                config.num_preplay,
            )
        else:
            prev_hstate, prev_action, timestep = actor_state

        # CALCULATE ADVANTAGE
        # calculate value of the last step for bootstrapping
        input = ActorCriticInput.from_timestep(timestep, prev_action)
        _, last_val, _ = train_state.apply_fn(train_state.params, prev_hstate, input)
        _, targets = jax.vmap(utils.calculate_gae, (1, 0, None, None), 1)(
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
                (prev_hstate[jnp.newaxis], transitions, targets, action_probs),
            )
            prev_hstate_ = prev_hstate_.squeeze(2)

            return jax.lax.scan(
                lambda train_state, minibatch: update_networks(
                    train_state,
                    *minibatch,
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


def select_action_search(
    train_state: TrainState,
    prev_hstate: Inexact[Array, " batch num_layers hidden_dim"],
    prev_action: Integer[Array, " batch"],
    timestep: TimeStep,
    rng: PRNGKeyArray,
    *,
    env: Environment,
    env_params: EnvParams,
    mcts_simulations: int,
) -> tuple[
    Inexact[Array, " batch num_layers hidden_dim"],
    Float[Array, " batch num_actions"],
    Integer[Array, " batch"],
    Float[Array, " batch"],
]:
    # INITIAL PREDICTIONS
    input = ActorCriticInput.from_timestep(timestep, prev_action)
    pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
    root = {
        "prior_logits": pi.logits,
        "value": value,
        "embedding": (timestep, hstate),
    }

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_embedding) -> tuple[mctx.RecurrentFnOutput, Any]:
        prev_timestep, prev_hstate = prev_embedding
        timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(env_params, prev_timestep, prev_action)
        input = ActorCriticInput.from_timestep(timestep, prev_action)
        pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
        out = {
            "reward": timestep.reward,
            "discount": timestep.discount,
            "prior_logits": pi.logits,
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
    probs = cast("Array", output.action_weights)
    action = cast("Array", output.action)
    return hstate, probs, action, value


T = TypeVar("T", bound=TrainState)


def update_networks(
    train_state: T,
    init_hstate: Inexact[Array, " batch rnn_num_layers rnn_hidden_dim"],
    transitions: Annotated[Transition, " batch seq_len"],
    targets: Float[Array, " batch seq_len"],
    action_probs: Float[Array, " batch seq_len num_actions"],
    *,
    vf_coef: float,
    ent_coef: float,
    num_value_bins: int,
    max_value: float,
) -> tuple[T, dict]:
    def _loss_fn(params):
        # RERUN NETWORK
        input = ActorCriticInput.from_timestep(transitions.timestep, transitions.prev_action)
        pis, values, _ = train_state.apply_fn(
            params, init_hstate, input, single=False, scalar_value=False
        )

        # CALCULATE VALUE LOSS
        value_probs = utils.transform_to_2hot(targets, -max_value, max_value, num_value_bins)
        # careful for numerical instability issues
        value_loss = Categorical(probs=value_probs).kl_divergence(values).mean()

        # CALCULATE ACTOR LOSS
        actor_loss = Categorical(probs=action_probs).kl_divergence(pis).mean()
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
