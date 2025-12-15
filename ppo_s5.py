# Adapted from PureJaxRL implementation and minigrid baselines, source:
# https://github.com/lupuandr/explainable-policies/blob/50acbd777dc7c6d6b8b7255cd1249e81715bcb54/purejaxrl/ppo_rnn.py#L4
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import pyrallis
import xminigrid
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, Integer
from xminigrid.types import TimeStep
from xminigrid.wrappers import DirectionObservationWrapper, GymAutoResetWrapper

import utils
from fetch import GoalObservationWrapper
from nn import ActorCritic, Encoder
from ppo_rnn import train as train_ppo
from s5 import S5SSM, ActorCriticInput, ActorCriticS5, make_DPLR_HiPPO


@dataclass
class TrainConfig:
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
    s5_hidden_dim: int = 1024
    s5_ssm_size: int = 256
    s5_num_layers: int = 1
    s5_blocks: int = 1
    s5_activation: str = "full_glu"
    s5_do_norm: bool = True
    s5_prenorm: bool = True
    s5_do_gtrxl_norm: bool = True
    head_hidden_dim: int = 256
    head_num_layers: int = 1
    head_activation: str = "leaky_relu"
    head_num_value_bins: int = 1
    # training
    enable_bf16: bool = False
    num_envs: int = 8192
    num_steps: int = 16
    update_epochs: int = 1
    num_minibatches: int = 16
    total_timesteps: int = 1_000_000
    lr: float = 0.001
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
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
class Transition(utils.Transition):
    action: Integer[Array, ""]
    """The action taken from `timestep`."""
    log_prob: Float[Array, " "]
    """The original log probability of taking this action."""
    timestep: TimeStep
    """The timestep."""
    prev_action: Integer[Array, ""]
    """The previous action (before observing `timestep`)."""


def make_states(config: TrainConfig):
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

    Lambda, _, _, V, _ = make_DPLR_HiPPO(config.s5_ssm_size)
    block_size = config.s5_ssm_size // config.s5_blocks // 2
    Lambda, V = Lambda[:block_size], V[:, :block_size]

    ssm = S5SSM(
        Lambda_re_init=Lambda.real,
        Lambda_im_init=Lambda.imag,
        V=V,
        Vinv=V.conj().T,
        hidden_dim=config.s5_hidden_dim,
        ssm_size=config.s5_ssm_size // 2,
    )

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
    network = ActorCriticS5(
        encoder=encoder,
        ssm=ssm,
        actor_critic=actor_critic,
        num_layers=config.s5_num_layers,
        activation=config.s5_activation,
        do_norm=config.s5_do_norm,
        prenorm=config.s5_prenorm,
        do_gtrxl_norm=config.s5_do_gtrxl_norm,
        no_reset=False,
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
    init_hstate = network.initialize_carry(batch_size=config.num_envs_per_device)

    network_params = network.init(_rng, init_obs, init_hstate)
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
    return rng, kwargs, init_hstate, train_state


@pyrallis.wrap()
def main(config: TrainConfig) -> None:
    utils.run(config, make_states, train_ppo)


if __name__ == "__main__":
    main()
