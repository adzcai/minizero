# Adapted from PureJaxRL implementation and minigrid baselines, source:
# https://github.com/lupuandr/explainable-policies/blob/50acbd777dc7c6d6b8b7255cd1249e81715bcb54/purejaxrl/ppo_rnn.py#L4
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import mctx
import optax
import pyrallis
import xminigrid
from distrax import Categorical
from flax import struct
from flax.jax_utils import replicate, unreplicate
from flax.training.train_state import TrainState
from jaxtyping import Array, Bool, Float, Integer, Key, Shaped
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

import wandb
from fetch import GoalObservationWrapper
from nn import ActorCriticInput, ActorCriticRNN, transform_to_2hot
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
    max_value: float = 1.0
    # agent
    obs_emb_dim: int = 16
    goal_emb_dim: int = 16
    action_emb_dim: int = 16
    rnn_hidden_dim: int = 1024
    rnn_num_layers: int = 1
    head_hidden_dim: int = 256
    num_value_bins: int = 21
    # training
    enable_bf16: bool = False
    num_envs: int = 8192
    num_steps: int = 16
    update_epochs: int = 8
    num_minibatches: int = 16
    mcts_simulations: int = 4
    total_timesteps: int = 1_000_000
    lr: float = 0.0001
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 5.0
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
class Transition(struct.PyTreeNode):
    done: Bool[Array, ""]
    """Whether these are the last action / reward."""
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    value: Float[Array, ""]
    """The predicted value of `timestep`."""
    reward: Float[Array, ""]
    """The reward for taking this action."""
    probs: Float[Array, " num_actions"]
    """The mcts probability distribution that `action` was sampled from."""
    # for obs
    timestep: TimeStep
    """The timestep."""
    # for rnn policy
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""

    def to_input(self) -> ActorCriticInput:
        return {
            "obs_img": self.timestep.observation["img"],
            "obs_dir": self.timestep.observation["direction"],
            "obs_goal": self.timestep.observation["goal_encoding"],
            "prev_action": self.prev_action,
            "prev_reward": self.timestep.reward,
        }


def calculate_gae(
    transitions: Shaped[Transition, " num_envs_per_device num_steps"],
    last_val: Float[Array, " num_envs_per_device"],
    gamma: float,
    gae_lambda: float,
) -> tuple[Array, Array]:
    # single iteration for the loop
    def _get_advantages(gae_and_next_value, transition):
        gae, next_value = gae_and_next_value
        delta = transition.reward + gamma * next_value * (1 - transition.done) - transition.value
        gae = delta + gamma * gae_lambda * (1 - transition.done) * gae
        return (gae, transition.value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        transitions,
        reverse=True,
    )
    return advantages + transitions.value


def make_states(config: TrainConfig):
    # for learning rate scheduling
    def linear_schedule(count: int):
        frac = 1.0 - (count // (config.num_minibatches * config.update_epochs)) / config.num_updates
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
        goal_emb_dim=config.goal_emb_dim,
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

    network_params = network.init(_rng, init_obs, init_hstate)
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=linear_schedule, eps=1e-8),  # eps=1e-5
    )
    train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)

    return rng, env, env_params, init_hstate, train_state


def make_train(
    env: Environment,
    env_params: EnvParams,
    config: TrainConfig,
):
    test_env_params = getattr(env, "test_params", lambda x: x)(env_params)
    train_fn = partial(
        train,
        env=env,
        env_params=env_params,
        test_env_params=test_env_params,
        config=config,
    )
    return jax.pmap(train_fn, axis_name="devices")


def train(
    rng: Key[Array, ""],
    train_state: TrainState,
    init_hstate: Float[Array, " num_envs_per_device rnn_num_layers rnn_hidden_dim"],
    env: Environment,
    env_params: EnvParams,
    test_env_params: EnvParams,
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
            train_state, timestep, prev_action, prev_hstate = runner_state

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
            prior_logits, value, hstate = (x.squeeze(1) for x in (dist.logits, value, hstate))

            # SELECT ACTION
            def _recurrent_fn(_, rng, prev_action, prev_embedding) -> tuple:
                prev_timestep, prev_hstate = prev_embedding
                timestep = jax.vmap(env.step, in_axes=(None, 0, 0))(
                    env_params,
                    prev_timestep,
                    prev_action,
                )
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
                prior_logits, value, hstate = (x.squeeze(1) for x in (dist.logits, value, hstate))
                out = {
                    "reward": timestep.reward,
                    "discount": timestep.discount,
                    "prior_logits": prior_logits,
                    "value": value,
                }
                return mctx.RecurrentFnOutput(**out), (timestep, hstate)

            root = {
                "prior_logits": prior_logits,
                "value": value,
                "embedding": (timestep, hstate),
            }
            outputs = mctx.gumbel_muzero_policy(
                params=cast("Array", None),
                rng_key=rng,
                root=mctx.RootFnOutput(**root),
                recurrent_fn=_recurrent_fn,
                num_simulations=config.mcts_simulations,
            )
            probs, action = cast("Array", outputs.action_weights), cast("Array", outputs.action)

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
            runner_state = (train_state, next_timestep, action, hstate)
            return runner_state, transition

        initial_hstate = runner_state[-1]
        # transitions: [seq_len, batch_size, ...]
        rng_step = jax.random.split(rng_step, config.num_steps)
        runner_state, transitions = jax.lax.scan(_env_step, runner_state, rng_step)

        # CALCULATE ADVANTAGE
        train_state, timestep, prev_action, prev_hstate = runner_state
        # calculate value of the last step for bootstrapping
        _, last_val, _ = train_state.apply_fn(
            train_state.params,
            {
                "obs_img": timestep.observation["img"][:, None],
                "obs_dir": timestep.observation["direction"][:, None],
                "obs_goal": timestep.observation["goal_encoding"][:, None],
                "prev_action": prev_action[:, None],
                "prev_reward": timestep.reward[:, None],
            },
            prev_hstate,
        )
        targets = calculate_gae(
            transitions,
            last_val.squeeze(1),
            config.gamma,
            config.gae_lambda,
        )

        # UPDATE NETWORK
        def _update_epoch(update_state, rng):
            def _update_minbatch(train_state, batch_info):
                init_hstate, transitions, targets = batch_info
                new_train_state, loss_info = update_networks(
                    train_state=train_state,
                    transitions=transitions,
                    init_hstate=init_hstate.squeeze(1),
                    targets=targets,
                    clip_eps=config.clip_eps,
                    vf_coef=config.vf_coef,
                    ent_coef=config.ent_coef,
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
                lambda x: jnp.reshape(x, (config.num_minibatches, -1) + x.shape[1:]),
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
        runner_state = (train_state, timestep, prev_action, prev_hstate)
        return runner_state, loss_info

    runner_state = (train_state, timestep, prev_action, init_hstate)
    rng_train = jax.random.split(rng_train, (config.num_updates, 3))
    runner_state, loss_info = jax.lax.scan(_update_step, runner_state, rng_train)
    return {"runner_state": runner_state, "loss_info": loss_info}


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
):
    def _loss_fn(params):
        # RERUN NETWORK
        dist, value, _ = train_state.apply_fn(params, transitions.to_input(), init_hstate)

        # CALCULATE VALUE LOSS
        if isinstance(value, Categorical):
            value_probs = transform_to_2hot(targets, -max_value, max_value, num_value_bins)
            value_loss = Categorical(probs=value_probs).kl_divergence(value).mean()
        else:
            value_pred_clipped = transitions.value + (value - transitions.value).clip(
                -clip_eps,
                clip_eps,
            )
            value_loss = jnp.square(value - targets)
            value_loss_clipped = jnp.square(value_pred_clipped - targets)
            value_loss = 0.5 * jnp.maximum(value_loss, value_loss_clipped).mean()

        # CALCULATE ACTOR LOSS
        actor_loss = Categorical(probs=transitions.probs).kl_divergence(dist).mean()
        entropy = dist.entropy().mean()

        total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
        loss_info = {"value_loss": value_loss, "actor_loss": actor_loss, "entropy": entropy}
        return total_loss, loss_info

    outs = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    (loss, loss_info), grads = jax.lax.pmean(outs, axis_name="devices")
    train_state = train_state.apply_gradients(grads=grads)
    return train_state, loss_info | {"total_loss": loss}


@pyrallis.wrap()
def main(config: TrainConfig) -> None:
    # logging to wandb
    run = wandb.init(
        project=config.project,
        group=config.group,
        name=config.name,
        config=asdict(config),
        save_code=True,
    )

    rng, env, env_params, init_hstate, train_state = make_states(config)
    # replicating args across devices
    rng = jax.random.split(rng, jax.local_device_count())
    train_state = replicate(train_state, jax.local_devices())
    init_hstate = replicate(init_hstate, jax.local_devices())

    print("Training...")
    t = time.time()
    train_fn = make_train(env, env_params, config)
    train_info = jax.block_until_ready(train_fn(rng, train_state, init_hstate))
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
        info = jax.tree.map(lambda x, i=i: x[i].item(), loss_info)
        info["transitions"] = total_transitions
        wandb.log(info)

    run.summary["training_time"] = elapsed_time
    run.summary["steps_per_second"] = (
        config.total_timesteps_per_device * jax.local_device_count()
    ) / elapsed_time

    print("Final return: ", float(loss_info["eval/returns"][-1]))
    run.finish()


if __name__ == "__main__":
    main()
