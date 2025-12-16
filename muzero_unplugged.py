# Adapted from PureJaxRL implementation and minigrid baselines, source:
# https://github.com/lupuandr/explainable-policies/blob/50acbd777dc7c6d6b8b7255cd1249e81715bcb54/purejaxrl/ppo_rnn.py#L4
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import flashbax
import jax
import jax.numpy as jnp
import mctx
import optax
import pyrallis
import xminigrid
from distrax import Categorical
from flax import struct
from flax.core import FrozenDict
from flax.training import train_state
from jaxtyping import Array, Float, Key, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

import utils
from alphazero_unplugged import Transition
from fetch import GoalObservationWrapper
from nn import ActorCritic, Encoder, RNNModel, from_timestep
from nn_muzero import ActorCriticInput, ActorCriticOutput, ValueBasedModelRNN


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
    rnn_hidden_dim: int = 1024
    rnn_num_layers: int = 1
    head_hidden_dim: int = 128
    head_num_layers: int = 2
    head_activation: str = "leaky_relu"
    head_num_value_bins: int = 21
    # training
    enable_bf16: bool = False
    num_envs: int = 512  # smaller than PPO due to buffer memory
    num_steps: int = 16
    buffer_factor: int = 4
    update_epochs: int = 32
    mcts_simulations: int = 4
    total_timesteps: int = 500_000
    # optimization
    lr: float = 0.001
    tau: float = 0.05
    # remove clip_eps to make tuning coefficients easier
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.05
    actor_coef: float = 0.1
    value_model_coef: float = 0.5
    reward_model_coef: float = 0.5
    consistency_coef: float = 0.01
    max_grad_norm: float = 0.5
    eval_episodes: int = 80
    seed: int = 42

    def __post_init__(self):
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
    def _recurrent_fn(_, rng, prev_action, prev_hstate) -> tuple[mctx.RecurrentFnOutput, Any]:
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


def make_states(config: TrainConfig):
    # for learning rate scheduling
    def linear_schedule(count: int):
        frac = 1.0 - (count // config.update_epochs) / config.num_updates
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
    network = ValueBasedModelRNN(
        encoder=encoder,
        rnn_core=RNNModel(config.rnn_num_layers, dtype=dtype),
        dynamics=RNNModel(config.rnn_num_layers, scale_gradient=0.5, dtype=dtype),
        actor_critic=actor_critic,
        rnn_hidden_dim=config.rnn_hidden_dim,
        dtype=dtype,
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
    init_hstate = network.initialize_carry(config.num_envs_per_device)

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
        target_params=network_params,
        tx=tx,
    )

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
            done=jnp.asarray(False),
            action=jnp.asarray(0),
            value=jnp.asarray(0.0),
            reward=jnp.asarray(0.0),
            timestep=jax.eval_shape(env.reset, env_params, jax.random.key(0)),
            prev_action=jnp.asarray(0),
            prev_hstate=init_hstate[0],
        ),
    )

    kwargs = {
        "env": env,
        "env_params": env_params,
        "test_env_params": test_env_params,
        "buffer": buffer,
        "config": config,
    }
    return rng, kwargs, train_state, init_hstate, buf_state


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
):
    rng_reset, rng_train = jax.random.split(rng)

    # INIT ENV
    rng_reset = jax.random.split(rng_reset, config.num_envs_per_device)
    timestep = jax.vmap(env.reset, in_axes=(None, 0))(env_params, rng_reset)
    prev_action = jnp.zeros(config.num_envs_per_device, dtype=jnp.int32)

    # TRAIN LOOP
    def _update_step(runner_state: tuple, rngs: Key[Array, " 3"]):
        rng_step, rng_update, rng_eval = rngs

        # COLLECT TRAJECTORIES
        def _env_step(runner_state: tuple, rng: Key[Array, ""]):
            train_state, buf_state, timestep, prev_action, prev_hstate = runner_state

            # SELECT ACTION
            input = from_timestep(timestep, prev_action, add_axis=True)
            pi, value, hstate = train_state.apply_fn(train_state.params, prev_hstate, input)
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
            runner_state = (train_state, buf_state, next_timestep, action, hstate)
            return runner_state, transition

        # transitions: [seq_len, batch_size, ...]
        rng_step = jax.random.split(rng_step, config.num_steps)
        runner_state, transitions = jax.lax.scan(_env_step, runner_state, rng_step)

        train_state, buf_state, timestep, prev_action, prev_hstate = runner_state
        buf_state = buffer.add(buf_state, jax.tree.map(lambda x: x.swapaxes(0, 1), transitions))

        # UPDATE NETWORK
        def _update_epoch(train_state: TrainState, rngs: Key[Array, " 2"]):
            rng_sample, rng_targets = rngs
            transitions: Transition = buffer.sample(buf_state, rng_sample).experience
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
        runner_state = (train_state, buf_state, timestep, prev_action, prev_hstate)
        return runner_state, loss_info

    runner_state = (train_state, buf_state, timestep, prev_action, init_hstate)
    rng_train = jax.random.split(rng_train, (config.num_updates, 3))
    runner_state, loss_info = jax.lax.scan(_update_step, runner_state, rng_train)
    return {"runner_state": runner_state, "loss_info": loss_info}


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
    # regression to classification
    rewards, targets = (
        utils.transform_to_2hot(x, -max_value, max_value, num_value_bins)
        for x in (transitions.reward, targets)
    )
    probs = ActorCriticOutput(
        value=targets,
        actor=target_probs,
        # model rollout axis
        value_model=targets[:, None],
        actor_model=target_probs[:, None],
        reward_model=rewards[:, None],
    )
    probs = jax.tree.map(lambda x: Categorical(probs=x), probs)

    def _loss_fn(params: FrozenDict):
        # RERUN NETWORK
        init_hstate = transitions.prev_hstate[:, 0]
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
