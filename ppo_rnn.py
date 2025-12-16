# Adapted from PureJaxRL implementation and minigrid baselines, source:
# https://github.com/lupuandr/explainable-policies/blob/50acbd777dc7c6d6b8b7255cd1249e81715bcb54/purejaxrl/ppo_rnn.py#L4
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import optax
import pyrallis
import xminigrid
from distrax import Categorical
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, Integer, Key, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

import utils
from fetch import GoalObservationWrapper
from nn import GRU, ActorCritic, ActorCriticInput, ActorCriticRNN, Encoder, RNNConfig, from_timestep
from nn_s5 import S5SSM, S5Config, SequenceLayer, make_DPLR_HiPPO


@dataclass
class TrainConfig(utils.Config):
    project: str = "minizero"
    group: str = "default"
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
    head_hidden_dim: int = 128
    head_num_layers: int = 2
    head_activation: str = "leaky_relu"
    head_num_value_bins: int = 21
    # training
    enable_bf16: bool = False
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
    eval_episodes: int = 80
    seed: int = 42

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_preplay > 0 and self.goal_emb_dim == 0:
            msg = "`goal_emb_dim` must be nonzero if `num_preplay` is nonzero"
            raise ValueError(msg)


class Transition(utils.Transition):
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    log_prob: Float[Array, " "]
    """The original log probability of taking this action."""
    timestep: TimeStep
    """The timestep."""
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""


def make_states(config: TrainConfig) -> tuple:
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
        Lambda, _, _, V, _ = make_DPLR_HiPPO(cfg.s5_ssm_size)
        block_size = cfg.s5_ssm_size // cfg.s5_blocks // 2
        Lambda, V = Lambda[:block_size], V[:, :block_size]
        ssm = S5SSM(
            Lambda_re_init=Lambda.real,
            Lambda_im_init=Lambda.imag,
            V=V,
            Vinv=V.conj().T,
            input_dim=cfg.s5_hidden_dim,
            ssm_size=cfg.s5_ssm_size // 2,
        )
        network = ActorCriticRNN(
            make_layer=partial(
                SequenceLayer,
                ssm=ssm,
                activation=cfg.s5_activation,
                do_norm=cfg.s5_do_norm,
                prenorm=cfg.s5_prenorm,
                do_gtrxl_norm=cfg.s5_do_gtrxl_norm,
            ),
            encoder=encoder,
            actor_critic=actor_critic,
            input_dim=cfg.s5_hidden_dim,
            hidden_dim=cfg.s5_ssm_size // 2,
            num_layers=cfg.s5_num_layers,
            dtype=dtype,
        )
        init_hstate = network.initialize_carry(config.num_envs_per_device, jnp.complex64)
    elif isinstance(cfg := config.network, RNNConfig):
        network = ActorCriticRNN(
            make_layer=GRU,
            encoder=encoder,
            actor_critic=actor_critic,
            input_dim=cfg.rnn_hidden_dim,
            hidden_dim=cfg.rnn_hidden_dim,
            num_layers=cfg.rnn_num_layers,
            dtype=dtype,
        )
        init_hstate = network.initialize_carry(config.num_envs_per_device, dtype)
    else:
        msg = "Unknown network configuration"
        raise TypeError(msg)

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

    network_params = network.init(_rng, init_hstate, init_obs)
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=linear_schedule, eps=1e-8),  # eps=1e-5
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
        def _env_step(actor_state: tuple, rng: Key[Array, ""]):
            timestep, prev_action, prev_hstate = actor_state

            # SELECT ACTION
            input = from_timestep(timestep, prev_action, add_axis=True)
            pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
            action, log_prob = pi.sample_and_log_prob(seed=rng)
            # squeeze seq_len where possible
            action, value, log_prob, hstate = (
                x.squeeze(1) for x in (action, value, log_prob, hstate)
            )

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
            actor_state = (next_timestep, action, hstate)
            return actor_state, (transition, prev_hstate)

        initial_hstate = runner_state[-1]
        # transitions: [seq_len, batch_size, ...]
        rng_step = jax.random.split(rng_step, config.num_steps)
        train_state, *actor_state = runner_state
        actor_state, (transitions, prev_hstate) = jax.lax.scan(
            _env_step,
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
                _env_step,
                config.num_preplay,
            )
        else:
            timestep, prev_action, prev_hstate = actor_state

        # CALCULATE ADVANTAGE
        # calculate value of the last step for bootstrapping
        input = from_timestep(timestep, prev_action, add_axis=True)
        _, last_val, _ = train_state.apply_fn(train_state.params, prev_hstate, input)
        advantages, targets = utils.calculate_gae(
            transitions,
            last_val.squeeze(1),
            config.gamma,
            config.gae_lambda,
        )

        # UPDATE NETWORK
        def _update_epoch(update_state: tuple, rng: Key[Array, ""]):
            def _update_minbatch(train_state: TrainState, batch_info: tuple):
                init_hstate, transitions, advantages, targets = batch_info
                new_train_state, loss_info = update_networks(
                    train_state=train_state,
                    transitions=transitions,
                    init_hstate=init_hstate.squeeze(1),
                    advantages=advantages,
                    targets=targets,
                    clip_eps=config.clip_eps,
                    vf_coef=config.vf_coef,
                    ent_coef=config.ent_coef,
                    num_value_bins=config.head_num_value_bins,
                    max_value=config.max_value,
                )
                return new_train_state, loss_info

            train_state, init_hstate, transitions, advantages, targets = update_state

            # MINIBATCHES PREPARATION
            permutation = jax.random.permutation(rng, config.num_envs_per_device)
            # [seq_len, batch_size, ...]
            batch = (init_hstate, transitions, advantages, targets)
            # [batch_size, seq_len, ...], as our model assumes
            batch = jax.tree.map(lambda x: x.swapaxes(0, 1), batch)

            shuffled_batch = jax.tree.map(lambda x: x[permutation], batch)
            # [num_minibatches, minibatch_size, ...]
            minibatches = jax.tree.map(
                lambda x: jnp.reshape(x, (config.num_minibatches, -1, *x.shape[1:])),
                shuffled_batch,
            )
            train_state, loss_info = jax.lax.scan(_update_minbatch, train_state, minibatches)

            update_state = (train_state, init_hstate, transitions, advantages, targets)
            return update_state, loss_info

        # [seq_len, batch_size, num_layers, hidden_dim]
        init_hstate = initial_hstate[None, :]
        update_state = (train_state, init_hstate, transitions, advantages, targets)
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


Y = TypeVar("Y")


def preplay_transitions(
    rng: Key[Array, ""],
    timestep: Shaped[TimeStep, " num_steps batch"],
    prev_action: Integer[Array, " num_steps batch"],
    prev_hstate: Float[Array, " num_steps batch num_layers hidden_dim"],
    env_step: Callable[
        [
            tuple[TimeStep, Integer[Array, " batch"], Float[Array, " batch num_layers hidden_dim"]],
            Key[Array, ""],
        ],
        tuple[
            tuple[TimeStep, Integer[Array, " batch"], Float[Array, " batch num_layers hidden_dim"]],
            Y,
        ],
    ],
    num_preplay: int,
) -> tuple[tuple[TimeStep, Array, Array], Y]:
    rng_goal_S, rng_goal_B, rng_simulate = jax.random.split(rng, 3)

    # SIMULATE TRAJECTORIES
    # shuffle goal encodings
    goal_encoding = jax.random.permutation(rng_goal_S, timestep.state.goal_encoding, axis=0)
    goal_encoding = jax.random.permutation(rng_goal_B, goal_encoding, axis=1)
    timestep = timestep.replace(
        state=timestep.state.replace(goal_encoding=goal_encoding),
        observation={**timestep.observation, "goal_encoding": goal_encoding},
    )

    # collect trajectories
    actor_state = (timestep, prev_action, prev_hstate)
    # map along axis zero (num_steps)
    # carry has shape (num_steps, num_envs_per_device) to reuse _env_step across envs
    rng_simulate = jax.random.split(rng_simulate, (num_preplay, prev_action.shape[0]))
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
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    init_hstate: Float[Array, " num_envs_per_device rnn_num_layers rnn_hidden_dim"],
    advantages: Float[Array, " num_envs_per_device num_steps"],
    targets: Float[Array, " num_envs_per_device num_steps"],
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
        input = from_timestep(transitions.timestep, transitions.prev_action)
        pis, values, _ = train_state.apply_fn(params, init_hstate, input, scalar_value=False)
        log_probs = pis.log_prob(transitions.action)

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


@pyrallis.wrap()
def main(config: TrainConfig) -> None:
    utils.run(config, make_states, train)


if __name__ == "__main__":
    main()
