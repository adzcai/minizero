"""A Jax implementation of MuZero with a recurrent policy:

```python
while True:
    trajectories = rollout(mcts(actor_critic(params), model(params)), env)
    targets = (trajectories.action_weights, lambda_returns(trajectories))
    for _ in range(num_epochs):
        for batch, targets in shuffle_minibatches(trajectories, targets):
            loss = lambda params: kl(targets, rollout(actor_critic, model)(params)(batch))
            params -= grad(loss)(params)
```
"""

from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Annotated, Generic, TypeVar, cast

import chex
import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.random as jr
import mctx
import optax
import xminigrid
from distrax import Categorical, MultivariateNormalDiag
from einops import einsum, rearrange
from flax.training.train_state import TrainState
from jaxtyping import Array, Bool, Float, Inexact, Integer, PRNGKeyArray, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

from minizero import utils
from minizero.alphazero_online import Transition
from minizero.fetch import GoalObservationWrapper
from minizero.networks import (
    ActorCriticInput,
    Network,
    NetworkConfig,
    PredictionHead,
)
from minizero.ppo import preplay_transitions
from minizero.utils import transform_to_2hot

F = TypeVar("F", float, Array)


@chex.dataclass
class ModelLosses(Generic[F]):
    actor_model: F = 1.0
    value_model: F = 1.0
    reward_model: F = 1.0
    entropy: F = 0.01
    consistency: F = 0.01


@chex.dataclass
class ModelLossCoefs(ModelLosses[F]):
    actor: F = 0.1
    value: F = 0.1


@dataclass
class TrainConfig(utils.Config):
    network: NetworkConfig = field(default_factory=NetworkConfig)

    # training
    num_envs: int = 8192
    num_steps: int = 16
    num_preplay: int = 0
    update_epochs: int = 1
    num_minibatches: int = 16
    mcts_simulations: int = 8
    total_timesteps: int = 1_000_000

    # optimization
    lr: float = 0.005
    gamma: float = 0.99
    gae_lambda: float = 0.95
    loss_coefs: ModelLossCoefs[float] = field(default_factory=ModelLossCoefs)
    max_grad_norm: float = 0.5


class ValueBasedModelRNN(nn.Module):
    root: Network

    def setup(self) -> None:
        config = self.root.actor_critic
        activation = getattr(nn, config.activation)

        dense = partial(
            nn.Dense,
            features=config.mlp_width,
            kernel_init=jax.nn.initializers.orthogonal(jnp.sqrt(2.0)),
        )

        self.action_encoding = nn.Sequential(
            [
                activation,
                dense(),
                nn.LayerNorm(),
                activation,
                dense(features=self.root.rnn.layer.input_dim),
            ],
        )

        self.reward_model = PredictionHead(
            mlp_width=config.mlp_width,
            num_layers=config.num_layers,
            activation=config.activation,
            num_bins=config.num_bins,
            max_value=config.max_value,
        )

        # consistency loss
        self.projector = nn.Sequential([dense(), nn.LayerNorm(), activation, dense()])
        self.projector_head = nn.Sequential([dense(), nn.LayerNorm(), activation, dense()])

    def __call__(
        self,
        prev_hstate: Inexact[Array, " batch rnn_num_layers hidden_dim"],
        inputs: Annotated[ActorCriticInput, " batch *seq_len"],
        *,
        single: bool = True,
        scalar_value: bool = True,
    ) -> tuple[
        Annotated[MultivariateNormalDiag | Categorical, " batch *seq_len"],
        Annotated[Array | Categorical, " batch *seq_len"],
        Float[Array, " batch *seq_len rnn_num_layers hidden_dim"],
    ]:
        return self.root(prev_hstate, inputs, single=single, scalar_value=scalar_value)

    def rollout(
        self,
        prev_hstate: Inexact[Array, " batch num_layers hidden_dim"],
        prev_actions: Integer[Array, " batch *seq_len"],
        resets: Bool[Array, " batch *seq_len"],
        *,
        single: bool = True,
        scalar_value: bool = True,
    ) -> tuple[
        Annotated[Categorical, " batch *seq_len"],
        Annotated[Categorical, " batch *seq_len"],
        Annotated[Categorical, " batch *seq_len"],
        Inexact[Array, " batch *seq_len rnn_num_layers hidden_dim"],
    ]:
        if single:
            prev_actions, resets = jax.tree.map(lambda x: x[:, jnp.newaxis], (prev_actions, resets))
        prev_actions = self.root.encoder.action_encoder(prev_actions)
        prev_actions = self.action_encoding(prev_actions)
        stacked_hstates, embs = self.root.rnn(prev_hstate, prev_actions, resets)
        pis, values = self.root.actor_critic(embs, scalar_value=scalar_value)
        rewards = self.reward_model(embs, scalar_value=scalar_value)
        return jax.tree.map(
            lambda x: x.squeeze(1) if single else x, (pis, values, rewards, stacked_hstates)
        )

    def compute_loss(
        self,
        prev_hstate: Inexact[Array, " batch num_layers hidden_dim"],
        inputs: Annotated[ActorCriticInput, " batch seq_len"],
        policy_probs: Float[Array, " batch seq_len num_actions"],
        value_probs: Float[Array, " batch seq_len num_bins"],
        reward_probs: Float[Array, " batch seq_len num_bins"],
    ) -> ModelLossCoefs:
        # put in muzero class for convenience
        batch_size, seq_len = inputs.reset.shape

        # ROOT PREDICTIONS
        pis, values, hstates = self.root(prev_hstate, inputs, single=False, scalar_value=False)

        embs = einsum(hstates, "batch seq_len num_layers hidden_dim -> batch seq_len hidden_dim")
        embs = self.projector(embs)
        embs /= jnp.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8

        # MODEL PREDICTIONS
        seq_weights = jnp.reciprocal(1 + jnp.arange(seq_len, dtype=float))

        @partial(nn.scan, variable_broadcast="params", split_rngs={"params": False})
        def _step(self, losses: ModelLosses[Float[Array, ""]], i):
            # rollout from the ith prev_hstate
            outputs = self.rollout(
                jnp.where(i == 0, prev_hstate, hstates[:, i - 1]),
                jnp.roll(inputs.prev_action, -i, axis=1),
                jnp.roll(inputs.reset, -i, axis=1),
                single=False,
                scalar_value=False,
            )
            # align outputs with targets (original sequence axis)
            pis, values, rewards, hstates_model = jax.tree.map(
                lambda x: jnp.roll(x, i, axis=1), outputs
            )

            # compute kl divergence from targets to outputs
            actor_loss, value_loss, reward_loss = jax.tree.map(
                lambda targets, outputs: Categorical(probs=targets).kl_divergence(outputs),
                (policy_probs, value_probs, reward_probs),
                (pis, values, rewards),
                is_leaf=lambda x: isinstance(x, Categorical),
            )

            # CALCULATE CONSISTENCY LOSS
            embs_model = einsum(
                hstates_model, "batch seq_len num_layers hidden_dim -> batch seq_len hidden_dim"
            )
            embs_model = self.projector(embs_model)
            embs_model = self.projector_head(embs_model)
            embs_model /= jnp.linalg.norm(embs_model, axis=-1, keepdims=True) + 1e-8
            # handle complex embs (for S5)
            consistency = jnp.abs(jnp.vecdot(jax.lax.stop_gradient(embs), embs_model))

            losses = jax.tree.map(
                lambda total, x: total
                + einsum(
                    x, jnp.arange(seq_len) >= i, seq_weights, "batch seq_len, seq_len, seq_len ->"
                ),
                losses,
                ModelLosses(
                    actor_model=actor_loss,
                    value_model=value_loss,
                    reward_model=reward_loss,
                    # entropy and consistency go up
                    entropy=-pis.entropy(),
                    consistency=-consistency,
                ),
            )
            return losses, None

        total_losses = ModelLosses(
            actor_model=jnp.zeros(()),
            value_model=jnp.zeros(()),
            reward_model=jnp.zeros(()),
            entropy=jnp.zeros(()),
            consistency=jnp.zeros(()),
        )
        total_losses, _ = _step(self, total_losses, jnp.arange(seq_len))
        losses = jax.tree.map(lambda x: x / (batch_size * seq_len), total_losses)
        return ModelLossCoefs(
            actor=Categorical(probs=policy_probs).kl_divergence(pis).mean(),
            value=Categorical(probs=value_probs).kl_divergence(values).mean(),
            **asdict(losses),
        )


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
    network = ValueBasedModelRNN(network)

    obs_shapes = cast("dict[str, tuple[int, ...]]", env.observation_shape(env_params))
    init_obs = ActorCriticInput(
        obs_img=jnp.zeros(obs_shapes["img"], dtype=jnp.uint8),
        obs_dir=jnp.zeros(obs_shapes["direction"]),
        obs_goal=jnp.zeros(obs_shapes["goal_encoding"], dtype=jnp.uint8),
        reset=jnp.asarray(False),
        prev_action=jnp.asarray(0),
        prev_reward=jnp.asarray(0.0),
    )
    targets = (
        jnp.zeros(num_actions),
        jnp.zeros(config.network.heads.num_bins),
        jnp.zeros(config.network.heads.num_bins),
    )
    init_args = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (config.num_envs_per_device, 1, *x.shape)),
        (init_obs, *targets),
    )

    network_params = network.init(
        rng_network, init_hstate, *init_args, method=ValueBasedModelRNN.compute_loss
    )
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
        _, targets = jax.vmap(utils.calculate_gae, in_axes=(1, 0, None, None), out_axes=1)(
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
                    loss_coefs=config.loss_coefs,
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
        "embedding": hstate,
    }

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_hstate):
        pi, value, reward, hstate = train_state.apply_fn(
            train_state.params,
            prev_hstate,
            prev_action,
            jnp.zeros(prev_hstate.shape[0], dtype=jnp.bool_),
            single=True,
            method=ValueBasedModelRNN.rollout,
        )
        out = {
            "reward": reward,
            "discount": jnp.ones_like(reward),  # assume no terminations
            "prior_logits": pi.logits,
            "value": value,
        }
        return mctx.RecurrentFnOutput(**out), hstate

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
    init_hstate: Float[Array, " batch rnn_num_layers rnn_hidden_dim"],
    transitions: Shaped[Transition, " batch seq_len"],
    targets: Float[Array, " batch seq_len"],
    action_probs: Float[Array, " batch seq_len num_actions"],
    *,
    loss_coefs: ModelLossCoefs,
    num_value_bins: int,
    max_value: float,
) -> tuple[T, dict]:
    # regression to classification
    inputs = ActorCriticInput.from_timestep(transitions.timestep, transitions.prev_action)
    value_probs, reward_probs = (
        transform_to_2hot(x, -max_value, max_value, num_value_bins)
        for x in (targets, transitions.reward)
    )

    def _loss_fn(params):
        loss_info = train_state.apply_fn(
            params,
            init_hstate,
            inputs,
            action_probs,
            value_probs,
            reward_probs,
            method=ValueBasedModelRNN.compute_loss,
        )
        scaled_loss = jax.tree.map(lambda coef, loss: coef * loss, loss_coefs, loss_info)
        loss_info = {f"loss/{key}": loss for key, loss in loss_info.items()}
        return sum(scaled_loss.values()), loss_info

    outs = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    (loss, loss_info), grads = jax.lax.pmean(outs, axis_name="devices")
    train_state = train_state.apply_gradients(grads=grads)
    return train_state, loss_info | {"total_loss": loss}


if __name__ == "__main__":
    import tyro

    config = tyro.cli(TrainConfig)
    utils.run(config, make_states, train)
