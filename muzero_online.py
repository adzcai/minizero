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

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import mctx
import optax
import pyrallis
import xminigrid
from distrax import Categorical
from flax import struct
from flax.training import train_state
from jaxtyping import Array, Float, Integer, Key, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

import utils
from fetch import GoalObservationWrapper
from nn import (
    GRU,
    ActorCritic,
    ActorCriticInput,
    ActorCriticRNN,
    Encoder,
    RNNConfig,
    from_timestep,
)
from nn_muzero import ActorCriticOutput, ValueBasedModelRNN
from nn_s5 import S5SSM, S5Config, SequenceLayer, make_DPLR_HiPPO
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
    num_envs: int = 8192
    num_steps: int = 16
    num_preplay: int = 0
    update_epochs: int = 32  # more than ppo for stronger update
    num_minibatches: int = 16
    mcts_simulations: int = 4
    total_timesteps: int = 1_000_000
    # optimization
    lr: float = 0.001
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
    apply_all: Callable = struct.field(pytree_node=False)
    apply_model: Callable = struct.field(pytree_node=False)


class Transition(utils.Transition):
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    probs: Float[Array, " num_actions"]
    """The mcts probability distribution that `action` was sampled from."""
    timestep: TimeStep
    """The timestep."""
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""


def make_states(config: TrainConfig) -> tuple[Key[Array, ""], dict, TrainState, Array]:
    # for learning rate scheduling
    def linear_schedule(count: int):
        frac = 1.0 - (count // (config.num_minibatches * config.update_epochs)) / config.num_updates
        return config.lr * frac

    # setup environment
    env, env_params = xminigrid.make(config.env_id)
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
        benchmark = xminigrid.load_benchmark(config.benchmark_id)
        env_params = env_params.replace(ruleset=benchmark.get_ruleset(config.ruleset_id))

    # enabling image observations if needed
    if config.img_obs:
        from xminigrid.experimental.img_obs import RGBImgObservationWrapper

        env = RGBImgObservationWrapper(env)

    # setup training state
    rng = jax.random.key(config.seed)
    rng, _rng = jax.random.split(rng)

    num_actions = env.num_actions(env_params)
    dtype = jnp.bfloat16 if config.enable_bf16 else None
    encoder = Encoder(
        num_actions=num_actions,
        obs_emb_dim=config.obs_emb_dim,
        goal_emb_dim=config.goal_emb_dim,
        action_emb_dim=config.action_emb_dim,
        img_obs=config.img_obs,
        dtype=dtype,
    )
    actor_critic = ActorCritic(
        head_hidden_dim=config.head_hidden_dim,
        num_layers=config.head_num_layers,
        activation=config.head_activation,
        action_dim=num_actions,
        continuous=False,
        num_value_bins=config.head_num_value_bins,
        max_value=config.max_value,
        dtype=dtype,
    )
    if isinstance(cfg := config.network, S5Config):
        Lambda, _, _, V, _ = make_DPLR_HiPPO(cfg.rnn_hidden_dim * 2)
        block_size = cfg.rnn_hidden_dim // cfg.s5_blocks
        Lambda, V = Lambda[:block_size], V[:, :block_size]
        root_ssm = S5SSM(
            Lambda_re_init=Lambda.real,
            Lambda_im_init=Lambda.imag,
            V=V,
            Vinv=V.conj().T,
            input_dim=cfg.s5_input_dim,
            hidden_dim=cfg.rnn_hidden_dim,
        )
        make_layer = partial(
            SequenceLayer,
            ssm=root_ssm,
            activation=cfg.s5_activation,
            do_norm=cfg.s5_do_norm,
            prenorm=cfg.s5_prenorm,
            do_gtrxl_norm=cfg.s5_do_gtrxl_norm,
        )
        input_dim = cfg.s5_input_dim
        hstate_dtype = jnp.complex64
    elif isinstance(cfg := config.network, RNNConfig):
        make_layer = GRU
        input_dim = cfg.rnn_hidden_dim
        hstate_dtype = jnp.float32
    else:
        msg = "Unknown network configuration"
        raise TypeError(msg)
    network = ActorCriticRNN(
        make_layer=make_layer,
        encoder=encoder,
        actor_critic=actor_critic,
        input_dim=input_dim,
        hidden_dim=cfg.rnn_hidden_dim,
        num_layers=cfg.rnn_num_layers,
        dtype=dtype,
    )
    network = ValueBasedModelRNN(network, GRU, dtype)
    init_hstate = jnp.zeros(
        (config.num_envs_per_device, cfg.rnn_num_layers, cfg.rnn_hidden_dim), hstate_dtype
    )

    # [batch_size, seq_len, ...]
    shapes = env.observation_shape(env_params)

    init_obs = ActorCriticInput(
        obs_img=jnp.zeros((config.num_envs_per_device, 1, *shapes["img"])),
        obs_dir=jnp.zeros((config.num_envs_per_device, 1, shapes["direction"])),
        obs_goal=jnp.zeros((config.num_envs_per_device, 1, shapes["goal_encoding"])),
        done=jnp.zeros((config.num_envs_per_device, 1), dtype=bool),
        prev_action=jnp.zeros((config.num_envs_per_device, 1), dtype=jnp.int32),
        prev_reward=jnp.zeros((config.num_envs_per_device, 1)),
    )

    network_params = network.init(
        _rng,
        init_hstate,
        init_obs,
        method=ValueBasedModelRNN.forward,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=linear_schedule, eps=1e-8),  # eps=1e-5
    )
    train_state = TrainState.create(
        apply_fn=network.apply,
        apply_all=partial(network.apply, method=ValueBasedModelRNN.forward),
        apply_model=partial(network.apply, method=ValueBasedModelRNN.rollout),
        params=network_params,
        tx=tx,
    )

    kwargs = {
        "env": env,
        "env_params": env_params,
        "test_env_params": test_env_params,
        "config": config,
    }
    return rng, kwargs, train_state, init_hstate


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
                    loss_coefs=config.loss_coefs,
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
    root = {"prior_logits": prior_logits, "value": value, "embedding": hstate}

    # TREE SEARCH
    def _recurrent_fn(_, _rng, prev_action, prev_hstate):
        pi, *outs = train_state.apply_model(train_state.params, prev_hstate, prev_action[:, None])
        prior_logits, value, reward, hstate = (x.squeeze(1) for x in (pi.logits, *outs))
        out = {
            "reward": reward,
            "discount": jnp.ones_like(reward),  # assume no terminations
            "prior_logits": prior_logits,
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
    probs, action = cast("Array", output.action_weights), cast("Array", output.action)
    return hstate, probs, action, value


def update_networks(
    train_state: TrainState,
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    init_hstate: Float[Array, " num_envs_per_device seq_len rnn_num_layers rnn_hidden_dim"],
    targets: Float[Array, " num_envs_per_device num_steps"],
    loss_coefs: dict[str, float],
    num_value_bins: int,
    max_value: float,
) -> tuple:
    # regression to classification
    rewards, targets = (
        utils.transform_to_2hot(x, -max_value, max_value, num_value_bins)
        for x in (transitions.reward, targets)
    )
    probs = ActorCriticOutput(
        value=targets,
        actor=transitions.probs,
        # model rollout axis
        value_model=targets[:, None],
        actor_model=transitions.probs[:, None],
        reward_model=rewards[:, None],
    )
    probs = jax.tree.map(lambda x: Categorical(probs=x), probs)

    def _loss_fn(params):
        # RERUN NETWORK
        inputs = from_timestep(transitions.timestep, transitions.prev_action)
        dists, embs, emb_models, model_mask = train_state.apply_all(params, init_hstate, inputs)

        masks = ActorCriticOutput(
            value=None,
            actor=None,
            value_model=model_mask,
            actor_model=model_mask,
            reward_model=model_mask,
        )

        # CALCULATE SIMILARITY LOSS
        embs /= jnp.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8
        emb_models /= jnp.linalg.norm(emb_models, axis=-1, keepdims=True) + 1e-8
        cosines = jnp.sum(emb_models * jax.lax.stop_gradient(embs[:, None]), axis=-1)
        cosines = cosines.mean(where=model_mask, axis=-1).mean()

        loss_info = jax.tree.map(
            lambda probs, dist, where: probs.kl_divergence(dist).mean(where=where, axis=-1).mean(),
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
    return train_state, loss_info | {"total_loss": loss}


@pyrallis.wrap()
def main(config: TrainConfig) -> None:
    utils.run(config, make_states, train)


if __name__ == "__main__":
    main()
