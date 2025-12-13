# Model adapted from minigrid baselines:
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import math
from typing import TypedDict

import flax.linen as nn
import jax
import jax.numpy as jnp
from distrax import Categorical
from flax.linen.initializers import orthogonal
from flax.typing import Dtype
from jaxtyping import Array, Float, Integer, Shaped

from nn import ActorCriticInput, BatchedRNNModel, EmbeddingEncoder


class ActorCriticOutput(TypedDict):
    actor: float | Array | Categorical
    value: float | Array | Categorical
    actor_model: float | Array | Categorical
    value_model: float | Array | Categorical
    reward_model: float | Array | Categorical


class ActorCriticRNN(nn.Module):
    num_actions: int
    obs_emb_dim: int
    goal_emb_dim: int
    action_emb_dim: int
    rnn_hidden_dim: int
    rnn_num_layers: int
    head_hidden_dim: int
    num_value_bins: int
    max_value: float
    img_obs: bool
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def setup(self) -> None:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}

        # encoder from https://github.com/lcswillems/rl-starter-files/blob/master/model.py
        if self.img_obs:

            def _conv(features: int):
                return nn.Conv(
                    features,
                    (3, 3),
                    strides=2,
                    padding="VALID",
                    kernel_init=orthogonal(math.sqrt(2)),
                    **dtype,
                )

            self.img_encoder = nn.Sequential(
                [
                    _conv(16),
                    nn.relu,
                    _conv(32),
                    nn.relu,
                    _conv(32),
                    nn.relu,
                    _conv(32),
                ],
            )
        else:

            def _conv(features: int):
                return nn.Conv(
                    features,
                    (2, 2),
                    padding="VALID",
                    kernel_init=orthogonal(math.sqrt(2)),
                    **dtype,
                )

            self.img_encoder = nn.Sequential(
                [
                    # For small dims nn.Embed is extremely slow in bf16, so we leave everything in default dtypes
                    EmbeddingEncoder(emb_dim=self.obs_emb_dim),
                    _conv(16),
                    nn.relu,
                    _conv(32),
                    nn.relu,
                    _conv(64),
                    nn.relu,
                ],
            )
        self.action_encoder = nn.Embed(self.num_actions, self.action_emb_dim, **dtype)
        self.direction_encoder = nn.Dense(self.action_emb_dim, **dtype)
        self.goal_encoder = nn.Dense(self.goal_emb_dim, **dtype) if self.goal_emb_dim != 0 else None

        self.rnn_core = BatchedRNNModel(
            self.rnn_hidden_dim,
            self.rnn_num_layers,
            **dtype,
        )
        self.dynamics = BatchedRNNModel(
            self.rnn_hidden_dim,
            self.rnn_num_layers,
            scale_gradient=0.5,
            **dtype,
        )

        def _head(out_size):
            return nn.Sequential(
                [
                    nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2), **dtype),
                    nn.LayerNorm(**dtype),
                    nn.tanh,
                    nn.Dense(out_size, kernel_init=orthogonal(0.01), **dtype),
                ],
            )

        self.actor = _head(self.num_actions)
        self.critic = _head(self.num_value_bins)
        self.reward_model = _head(self.num_value_bins)
        self.projector = _head(self.head_hidden_dim)

    def forward(
        self,
        inputs: Shaped[ActorCriticInput, " batch_size seq_len"],
        prev_actions: Integer[Array, " batch_size seq_len"],
        prev_hstate: Float[Array, " batch_size num_layers hidden_dim"],
    ):
        dist, values, hstate = self(inputs, prev_hstate, scalar_value=False)
        dist_model, value_model, reward_model, hstate_model = self.step_model(
            prev_actions,
            prev_hstate,
            scalar_value=False,
        )
        emb, emb_model = (self.projector(x.sum(axis=2)) for x in (hstate, hstate_model))
        return (
            ActorCriticOutput(
                actor=dist,
                value=values,
                actor_model=dist_model,
                value_model=value_model,
                reward_model=reward_model,
            ),
            emb,
            emb_model,
        )

    def __call__(
        self,
        inputs: Shaped[ActorCriticInput, " batch_size seq_len"],
        prev_hstate: Float[Array, " batch_size num_layers hidden_dim"],
        scalar_value=True,
    ) -> tuple[Categorical, Array | Categorical, Array]:
        B, S = inputs["obs_img"].shape[:2]

        # [batch_size, seq_len, ...]
        obs_emb = self.img_encoder(inputs["obs_img"].astype(jnp.int32)).reshape(B, S, -1)
        dir_emb = self.direction_encoder(inputs["obs_dir"])
        act_emb = self.action_encoder(inputs["prev_action"])

        # [batch_size, seq_len, hidden_dim + 2 * act_emb_dim + 1]
        embs = [obs_emb, dir_emb, act_emb, inputs["prev_reward"][..., None]]
        if self.goal_encoder is not None:
            goal_emb = self.goal_encoder(inputs["obs_goal"])
            embs.append(goal_emb)
        out = jnp.concatenate(embs, axis=-1)

        # core networks
        all_layers = self.rnn_core(out, prev_hstate)
        # sum outputs from all layers, kinda like in ResNet
        out = all_layers.sum(axis=2)

        # casting to full precision for the loss, as softmax/log_softmax
        # (inside Categorical) is not stable in bf16
        logits = self.actor(out).astype(jnp.float32)
        dist = Categorical(logits=logits)
        value_logits = self.critic(out)

        if scalar_value:
            value = self.transform_from_2hot(value_logits)
        else:
            value = Categorical(logits=value_logits)

        return dist, value, all_layers

    def step_model(
        self,
        prev_actions: Integer[Array, " batch_size seq_len"],
        prev_hstate: Float[Array, " batch_size num_layers hidden_dim"],
        scalar_value=True,
    ):
        act_emb = self.action_encoder(prev_actions)

        # core networks
        all_layers = self.dynamics(act_emb, prev_hstate)
        # sum outputs from all layers, kinda like in ResNet
        out = all_layers.sum(axis=2)

        # casting to full precision for the loss, as softmax/log_softmax
        # (inside Categorical) is not stable in bf16
        logits = self.actor(out).astype(jnp.float32)
        dist = Categorical(logits=logits)
        value_logits = self.critic(out)
        reward_logits = self.reward_model(out)

        if scalar_value:
            values = self.transform_from_2hot(value_logits)
            rewards = self.transform_from_2hot(reward_logits)
        else:
            values = Categorical(logits=value_logits)
            rewards = Categorical(logits=reward_logits)

        return dist, values, rewards, all_layers

    def transform_from_2hot(self, logits: Array):
        """Transforms from a categorical distribution to a scalar."""
        logits = jax.nn.softmax(logits, axis=-1)
        support_space = jnp.linspace(-self.max_value, self.max_value, self.num_value_bins)
        scalar = jnp.sum(logits * support_space[None].astype(logits.dtype), -1)
        return scalar

    def initialize_carry(self, batch_size):
        return jnp.zeros((batch_size, self.rnn_num_layers, self.rnn_hidden_dim), dtype=self.dtype)


def transform_to_2hot(scalar: Array, min_value: float, max_value: float, num_bins: int) -> Array:
    """Transforms a scalar tensor to a 2 hot representation."""
    scalar = jnp.clip(scalar, min_value, max_value)
    scalar_bin = (scalar - min_value) / (max_value - min_value) * (num_bins - 1)
    lower, upper = jnp.floor(scalar_bin), jnp.ceil(scalar_bin)
    lower_value = (lower / (num_bins - 1.0)) * (max_value - min_value) + min_value
    upper_value = (upper / (num_bins - 1.0)) * (max_value - min_value) + min_value
    p_lower = (upper_value - scalar) / (upper_value - lower_value + 1e-5)
    p_upper = 1 - p_lower
    range = jnp.arange(num_bins, dtype=scalar.dtype)
    lower_one_hot = (lower[..., None] == range) * p_lower[..., None]
    upper_one_hot = (upper[..., None] == range) * p_upper[..., None]
    return lower_one_hot + upper_one_hot
