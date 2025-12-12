# Adapted from PureJaxRL implementation and minigrid baselines, source:
# https://github.com/lupuandr/explainable-policies/blob/50acbd777dc7c6d6b8b7255cd1249e81715bcb54/purejaxrl/ppo_rnn.py#L4
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import flashbax
import jax
import jax.numpy as jnp
import mctx
import numpy as onp
import optax
import pyrallis
import xminigrid
from flax import struct
from flax.core import FrozenDict
from flax.jax_utils import replicate, unreplicate
from flax.training import train_state
from jaxtyping import Array, Bool, Float, Integer, Key, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

import wandb
from fetch import GoalObservationWrapper
from muzero_nn import ActorCriticInput, ActorCriticRNN
from utils import rollout

# this will be default in new jax versions anyway
jax.config.update("jax_threefry_partitionable", True)


@dataclass
class TrainConfig:
    project: str = "minizero"
    group: str = "default"
    name: str = None
    env_id: str = "MiniGrid-Empty-6x6"
    benchmark_id: str = None
    ruleset_id: int = None
    img_obs: bool = False
    # agent
    obs_emb_dim: int = 16
    action_emb_dim: int = 16
    rnn_hidden_dim: int = 1024
    rnn_num_layers: int = 1
    head_hidden_dim: int = 256
    # training
    enable_bf16: bool = False
    num_envs: int = 2048  # smaller than PPO due to buffer memory
    num_steps: int = 16
    buffer_factor: int = 2
    update_epochs: int = 64
    mcts_simulations: int = 8
    total_timesteps: int = 1_000_000
    lr: float = 0.001
    tau: float = 0.05
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    rm_coef: float = 0.1
    root_coef: float = 0.1
    max_grad_norm: float = 0.5
    eval_episodes: int = 80
    seed: int = 42

    def __post_init__(self):
        if self.name is None:
            self.name = f"{Path(__file__).stem} {self.env_id} {self.total_timesteps:g}"
        num_devices = jax.local_device_count()
        # splitting computation across all available devices
        self.num_envs_per_device = self.num_envs // num_devices
        self.total_timesteps_per_device = self.total_timesteps // num_devices
        self.eval_episodes_per_device = self.eval_episodes // num_devices
        assert self.num_envs % num_devices == 0
        self.num_updates = (
            self.total_timesteps_per_device // self.num_steps // self.num_envs_per_device
        )
        print(f"Num devices: {num_devices}, Num updates: {self.num_updates}")


# Training stuff
class TrainState(train_state.TrainState):
    target_params: FrozenDict[str, Any]
    apply_all: Callable = struct.field(pytree_node=False)
    apply_model: Callable = struct.field(pytree_node=False)


class Transition(struct.PyTreeNode):
    done: Bool[Array, ""]
    """Whether these are the last action / reward."""
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    value: Float[Array, ""]
    """The predicted value of `timestep`."""
    reward: Float[Array, ""]
    """The reward for taking this action."""
    # for obs and search
    timestep: TimeStep
    """The timestep."""
    # for rnn policy
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""
    prev_hstate: Float[Array, " rnn_num_layers rnn_hidden_dim"]
    """The previous hidden state (before observing `timestep`)."""

    def to_input(self) -> ActorCriticInput:
        return {
            "obs_img": self.timestep.observation["img"],
            "obs_dir": self.timestep.observation["direction"],
            "obs_goal": self.timestep.observation["goal_encoding"],
            "prev_action": self.prev_action,
            "prev_reward": self.timestep.reward,
        }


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
    # CALCULATE ADVANTAGES
    dist, value, hstate = train_state.apply_fn(
        train_state.target_params,
        transitions.to_input(),
        transitions.prev_hstate[:, 0],
        return_all=True,
    )
    # add final transition
    last_transition = jax.tree.map(lambda x: x[:, -1], transitions)
    next_timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(
        env_params,
        last_transition.timestep,
        last_transition.action,
    )
    _, last_val, _ = train_state.apply_fn(
        train_state.target_params,
        {
            # [batch_size, seq_len=1, ...]
            "obs_img": next_timestep.observation["img"][:, None],
            "obs_dir": next_timestep.observation["direction"][:, None],
            "obs_goal": next_timestep.observation["goal_encoding"][:, None],
            "prev_action": last_transition.action[:, None],
            "prev_reward": next_timestep.reward[:, None],
        },
        hstate[:, -1],
    )
    last_val = last_val.squeeze(1)

    def _get_advantages(gae_and_next_value, transition):
        gae, next_value = gae_and_next_value
        delta = transition.reward + gamma * next_value * (1 - transition.done) - transition.value
        gae = delta + gamma * gae_lambda * (1 - transition.done) * gae
        return (gae, transition.value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        jax.tree.map(lambda x: x.swapaxes(0, 1), transitions),
        reverse=True,
    )
    returns = advantages.swapaxes(0, 1) + transitions.value

    # CALCULATE ACTOR LOSS
    def _recurrent_fn(_, key, prev_action, prev_hstate):
        outputs = train_state.apply_model(
            train_state.target_params,
            prev_action[:, None],
            prev_hstate,
        )
        dist, value, reward, hstate = jax.tree.map(lambda x: x.squeeze(1), outputs)
        return cast("type[dict]", mctx.RecurrentFnOutput)(
            reward=reward,
            discount=jnp.ones_like(reward),
            prior_logits=dist.logits,
            value=value,
        ), hstate

    rng = jax.random.split(rng, value.shape[1])
    root = cast("type[dict]", mctx.RootFnOutput)(
        prior_logits=dist.logits,
        value=value,
        embedding=hstate,
    )
    outputs = jax.vmap(
        lambda key, root: mctx.gumbel_muzero_policy(
            params=None,
            rng_key=key,
            root=root,
            recurrent_fn=_recurrent_fn,
            num_simulations=mcts_simulations,
        ),
        in_axes=(0, 1),
        out_axes=1,
    )(rng, root)
    return returns, cast("Array", outputs.action_weights)


def make_states(config: TrainConfig):
    # for learning rate scheduling
    def linear_schedule(count: int):
        frac = 1.0 - (count // config.update_epochs) / config.num_updates
        return config.lr * frac

    # setup environment
    env, env_params = xminigrid.make(config.env_id)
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

    network = ActorCriticRNN(
        num_actions=env.num_actions(env_params),
        obs_emb_dim=config.obs_emb_dim,
        action_emb_dim=config.action_emb_dim,
        rnn_hidden_dim=config.rnn_hidden_dim,
        rnn_num_layers=config.rnn_num_layers,
        head_hidden_dim=config.head_hidden_dim,
        img_obs=config.img_obs,
        dtype=jnp.bfloat16 if config.enable_bf16 else None,
    )

    # [batch_size, seq_len, ...]
    shapes = env.observation_shape(env_params)

    init_obs: ActorCriticInput = {
        "obs_img": jnp.zeros((config.num_envs_per_device, 1, *shapes["img"])),
        "obs_dir": jnp.zeros((config.num_envs_per_device, 1, shapes["direction"])),
        "obs_goal": jnp.zeros((config.num_envs_per_device, 1, shapes["goal_encoding"])),
        "prev_action": jnp.zeros((config.num_envs_per_device, 1), dtype=jnp.int32),
        "prev_reward": jnp.zeros((config.num_envs_per_device, 1)),
    }
    init_hstate = network.initialize_carry(batch_size=config.num_envs_per_device)

    network_params = network.init(
        _rng,
        init_obs,
        init_obs["prev_action"],
        init_hstate,
        method=ActorCriticRNN.forward,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=linear_schedule, eps=1e-8),  # eps=1e-5
    )
    train_state = TrainState.create(
        apply_fn=network.apply,
        apply_all=partial(network.apply, method=ActorCriticRNN.forward),
        apply_model=partial(network.apply, method=ActorCriticRNN.step_model),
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

    return rng, env, env_params, init_hstate, train_state, buffer, buf_state


def make_train(
    env: Environment,
    env_params: EnvParams,
    buffer: flashbax.trajectory_buffer.TrajectoryBuffer,
    config: TrainConfig,
):
    test_env_params = getattr(env, "test_params", lambda x: x)(env_params)
    train_fn = partial(
        train,
        env=env,
        env_params=env_params,
        test_env_params=test_env_params,
        buffer=buffer,
        config=config,
    )
    return jax.pmap(train_fn, axis_name="devices")


def train(
    rng: Key[Array, ""],
    train_state: TrainState,
    init_hstate: Float[Array, " num_envs_per_device rnn_num_layers rnn_hidden_size"],
    buf_state: flashbax.trajectory_buffer.TrajectoryBufferState,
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
    def _update_step(runner_state, rngs):
        rng_step, rng_update, rng_eval = rngs

        # COLLECT TRAJECTORIES
        def _env_step(runner_state, rng):
            train_state, buf_state, timestep, prev_action, prev_hstate = runner_state

            # SELECT ACTION
            dist, value, hstate = train_state.apply_fn(
                train_state.params,
                {
                    # [batch_size, seq_len=1, ...]
                    "obs_img": timestep.observation["img"][:, None],
                    "obs_dir": timestep.observation["direction"][:, None],
                    "obs_goal": timestep.observation["goal_encoding"][:, None],
                    "prev_action": prev_action[:, None],
                    "prev_reward": timestep.reward[:, None],
                },
                prev_hstate,
            )
            action = dist.sample(seed=rng)
            # squeeze seq_len where possible
            action, value = action.squeeze(1), value.squeeze(1)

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
        def _update_epoch(train_state, rngs):
            rng_sample, rng_targets = rngs

            # sample batch
            transitions: Transition = buffer.sample(buf_state, rng_sample).experience

            # CALCULATE ADVANTAGE
            # calculate value of the last step for bootstrapping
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
            train_state, update_info = muzero_update_networks(
                train_state=train_state,
                transitions=transitions,
                targets=targets,
                target_probs=action_probs,
                clip_eps=config.clip_eps,
                vf_coef=config.vf_coef,
                ent_coef=config.ent_coef,
                rm_coef=config.rm_coef,
                root_coef=config.root_coef,
                tau=config.tau,
            )
            return train_state, update_info

        # [seq_len, batch_size, num_layers, hidden_dim]
        rng_update = jax.random.split(rng_update, (config.update_epochs, 2))
        train_state, loss_info = jax.lax.scan(_update_epoch, train_state, rng_update)

        # averaging over minibatches then over epochs
        loss_info = jax.tree.map(lambda x: x.mean(-1), loss_info)

        # EVALUATE AGENT
        rng_eval = jax.random.split(rng_eval, config.eval_episodes_per_device)
        # vmap only on rngs
        eval_stats = jax.vmap(rollout, in_axes=(0, None, None, None, None, None))(
            rng_eval,
            env,
            test_env_params,
            train_state,
            jnp.zeros(
                (1, config.rnn_num_layers, config.rnn_hidden_dim),
                dtype=jnp.bfloat16 if config.enable_bf16 else None,
            ),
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
    buf_state: flashbax.trajectory_buffer.TrajectoryBufferState = runner_state[1]
    max_time_axis = config.num_steps * config.buffer_factor
    idx = (buf_state.current_index - jnp.arange(max_time_axis, 0, -1)) % max_time_axis
    timesteps = jax.tree.map(lambda x: x[0, idx], buf_state.experience.timestep)
    return {"runner_state": runner_state, "loss_info": loss_info, "video": timesteps}


def muzero_update_networks(
    train_state: TrainState,
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    targets: Float[Array, " num_envs_per_device num_steps"],
    target_probs: Float[Array, " num_envs_per_device num_steps"],
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    rm_coef: float,
    root_coef: float,
    tau: float,
):
    def _loss_fn(params):
        # RERUN NETWORK
        dist, value, hstate, dist_model, value_model, reward_model, hstate_model = (
            train_state.apply_all(
                params,
                transitions.to_input(),
                transitions.prev_action,
                transitions.prev_hstate[:, 0],
            )
        )

        # CALCULATE VALUE LOSS
        value_pred_clipped = transitions.value + (value - transitions.value).clip(
            -clip_eps,
            clip_eps,
        )
        value_loss = jnp.square(value - targets)
        value_loss_clipped = jnp.square(value_pred_clipped - targets)
        value_loss = 0.5 * jnp.maximum(value_loss, value_loss_clipped).mean()
        value_model_loss = 0.5 * jnp.square(value_model[:, :-1] - targets[:, 1:]).mean()

        # CALCULATE ACTOR LOSS
        actor_loss = jnp.sum(-target_probs * dist.logits, axis=-1).mean()
        entropy = dist.entropy().mean()
        actor_model_loss = jnp.sum(-target_probs[:, 1:] * dist_model.logits[:, :-1], axis=-1).mean()

        # CALCULATE REWARD LOSS
        reward_loss = 0.5 * jnp.square(reward_model - transitions.reward).mean()

        root_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
        model_loss = actor_model_loss + vf_coef * value_model_loss + rm_coef * reward_loss
        total_loss = root_coef * root_loss + model_loss
        return total_loss, (value_loss, actor_loss, entropy)

    (loss, (vloss, aloss, entropy)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
        train_state.params,
    )
    loss, vloss, aloss, entropy, grads = jax.lax.pmean(
        (loss, vloss, aloss, entropy, grads),
        axis_name="devices",
    )
    train_state = train_state.apply_gradients(grads=grads)
    # update target
    target_params = optax.incremental_update(
        new_tensors=train_state.params,
        old_tensors=train_state.target_params,
        step_size=tau,
    )
    train_state = train_state.replace(target_params=target_params)
    update_info = {"total_loss": loss, "value_loss": vloss, "actor_loss": aloss, "entropy": entropy}
    return train_state, update_info


@pyrallis.wrap()
def main(config: TrainConfig):
    # logging to wandb
    run = wandb.init(
        project=config.project,
        group=config.group,
        name=config.name,
        config=asdict(config),
        save_code=True,
    )

    rng, env, env_params, init_hstate, train_state, buffer, buf_state = make_states(
        config,
    )
    # replicating args across devices
    rng = jax.random.split(rng, jax.local_device_count())
    train_state = replicate(train_state, jax.local_devices())
    init_hstate = replicate(init_hstate, jax.local_devices())
    buf_state = replicate(buf_state, jax.local_devices())

    print("Training...")
    t = time.time()
    train_fn = make_train(env, env_params, buffer, config)
    train_info = jax.block_until_ready(train_fn(rng, train_state, init_hstate, buf_state))
    elapsed_time = time.time() - t
    print(f"Done in {elapsed_time:.2f}s")

    print("Logging...")
    loss_info = unreplicate(train_info["loss_info"])

    total_transitions = 0
    for i in range(config.num_updates):
        # summing total transitions per update from all devices
        total_transitions += (
            config.num_steps * config.num_envs_per_device * jax.local_device_count()
        )
        info = jax.tree.map(lambda x: x[i].item(), loss_info)
        info["transitions"] = total_transitions
        wandb.log(info)

    video = [
        env.render(
            env_params,
            jax.tree.map(lambda x, frame=frame: x[0, frame], train_info["video"]),
        ).transpose(2, 0, 1)
        for frame in range(config.num_steps)
    ]
    run.summary["video"] = wandb.Video(onp.stack(video))
    run.summary["training_time"] = elapsed_time
    run.summary["steps_per_second"] = (
        config.total_timesteps_per_device * jax.local_device_count()
    ) / elapsed_time

    print("Final return: ", float(loss_info["eval/returns"][-1]))
    run.finish()


if __name__ == "__main__":
    main()
