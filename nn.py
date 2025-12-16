# Model adapted from minigrid baselines:
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TypedDict, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from distrax import Categorical, MultivariateNormalDiag
from flax.linen.initializers import orthogonal
from flax.typing import Dtype
from jaxtyping import Array, Bool, Float, Inexact, Integer, Shaped
from xminigrid.core.constants import NUM_COLORS, NUM_TILES
from xminigrid.types import TimeStep


class GRU(nn.Module):
    """GRU with resets.

    Returns the whole sequence of hidden states.
    """

    scale_gradient: float | None = None
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " batch hidden_dim"],
        input: Float[Array, " batch seq input_dim"],
        reset: Bool[Array, " batch seq"] | None = None,
        reset_hstate: Float[Array, " batch seq hidden_dim"] | None = None,
    ) -> tuple[Float[Array, " batch seq hidden_dim"], Float[Array, " batch seq input_dim"]]:
        """On steps where reset is `True`, pass the respective `reset_hstate` as the input."""
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}

        @partial(
            nn.scan,
            variable_broadcast="params",
            in_axes=1,
            out_axes=1,
            split_rngs={"params": False},
        )
        def _step(cell, prev_hstate, input, reset, reset_hstate):
            if self.scale_gradient:
                prev_hstate = cast("Array", optax.scale_gradient(prev_hstate, self.scale_gradient))
            # reset gymnasium style so `reset = True` implies `input` is an initial observation
            if reset is not None:
                prev_hstate = jnp.where(
                    reset[:, jnp.newaxis],
                    reset_hstate if reset_hstate is not None else 0.0,
                    prev_hstate,
                )
            hstate, output = cell(prev_hstate, input)
            return hstate, (hstate, output)

        hstates, outputs = _step(nn.GRUCell(0, **dtype), prev_hstate, input, reset, reset_hstate)[1]
        outputs += input  # residual connection
        return hstates, outputs


class RNNModel(nn.Module):
    """Multi-layer RNN."""

    make_layer: Callable
    num_layers: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        prev_hstate: Inexact[Array, " batch num_layers hidden_dim"],
        inputs: Float[Array, " batch seq_len input_dim"],
        resets: Bool[Array, " batch seq_len"] | None = None,
        original_hs: Inexact[Array, " batch seq_len num_layers hidden_dim"] | None = None,
    ) -> tuple[
        Float[Array, " batch seq_len num_layers hidden_dim"],
        Float[Array, " batch seq_len input_dim"],
    ]:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        all_hstates = []
        for layer in range(self.num_layers):
            hstates, inputs = self.make_layer(**dtype)(
                prev_hstate[:, layer],
                inputs,
                resets,
                None if original_hs is None else original_hs[:, :, layer],
            )
            all_hstates.append(hstates)
        return jnp.stack(all_hstates, axis=2), inputs


class EmbeddingEncoder(nn.Module):
    emb_dim: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, img: Integer[Array, " batch 2"]) -> Float[Array, " batch 2*emb_dim"]:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        entity_emb = nn.Embed(NUM_TILES, self.emb_dim, **dtype)(img[..., 0])
        color_emb = nn.Embed(NUM_COLORS, self.emb_dim, **dtype)(img[..., 1])
        return jnp.concatenate([entity_emb, color_emb], axis=-1)


class ActorCriticInput(TypedDict):
    obs_img: Float[Array, " ..."]
    obs_dir: Integer[Array, ""]
    obs_goal: Integer[Array, ""]
    done: Bool[Array, ""]
    prev_action: Integer[Array, ""]
    prev_reward: Float[Array, ""]


def from_timestep(
    timestep: TimeStep,
    prev_action: Integer[Array, ""],
    *,
    add_axis: bool = False,
) -> ActorCriticInput:
    reset = timestep.last()  # gym style
    input = ActorCriticInput(
        obs_img=timestep.observation["img"],
        obs_dir=timestep.observation["direction"],
        obs_goal=timestep.observation["goal_encoding"],
        done=reset,
        prev_action=jnp.where(reset, 0, prev_action),
        prev_reward=jnp.where(reset, 0.0, timestep.reward),
    )
    if add_axis:
        input = jax.tree.map(lambda x: x[:, None], input)
    return input


class Encoder(nn.Module):
    num_actions: int
    obs_emb_dim: int
    goal_emb_dim: int
    action_emb_dim: int
    img_obs: bool
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def setup(self) -> None:
        """Use setup to allow reusing `action_encoder` for dynamics model."""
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
                    nn.relu,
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
                    # For small dims nn.Embed is extremely slow in bf16,
                    # so we leave everything in default dtypes
                    EmbeddingEncoder(self.obs_emb_dim),
                    _conv(16),
                    nn.relu,
                    _conv(32),
                    nn.relu,
                    _conv(64),
                    nn.relu,
                ],
            )

        self.dir_encoder = nn.Dense(self.action_emb_dim, **dtype)
        self.action_encoder = nn.Embed(self.num_actions, self.action_emb_dim)
        if self.goal_emb_dim != 0:
            self.goal_encoder = nn.Dense(self.goal_emb_dim, **dtype)

    def __call__(
        self,
        inputs: Shaped[ActorCriticInput, " batch"],
    ) -> Float[Array, " batch embedding_dim"]:
        obs_emb = self.img_encoder(inputs["obs_img"].astype(jnp.int32))
        # squeeze spatial dims
        obs_emb = obs_emb.reshape(*inputs["done"].shape, -1)
        dir_emb = self.dir_encoder(inputs["obs_dir"])
        act_emb = self.action_encoder(inputs["prev_action"])
        embs = [obs_emb, dir_emb, act_emb, inputs["prev_reward"][..., None]]
        if self.goal_emb_dim != 0:
            goal_emb = self.goal_encoder(inputs["obs_goal"])
            embs.append(goal_emb)
        return jnp.concatenate(embs, axis=-1)


class PredictionHead(nn.Module):
    """MLP for reward or value functions that supports binning."""

    hidden_dim: int
    num_layers: int
    activation: str
    num_bins: int
    max_value: float
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        embs: Float[Array, " batch input_dim"],
        *,
        scalar_value: bool = True,
    ) -> Shaped[Array | Categorical, " batch"]:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        activation = getattr(nn, self.activation)

        for _ in range(self.num_layers):
            embs = nn.Dense(self.hidden_dim, kernel_init=orthogonal(2), **dtype)(embs)
            embs = nn.LayerNorm(**dtype)(embs)
            embs = activation(embs)

        out_scale = 1.0 if self.num_bins == 1 else 0.01
        logits = nn.Dense(self.num_bins, kernel_init=orthogonal(out_scale), **dtype)(embs)

        if self.num_bins == 1:
            out = jnp.squeeze(logits, axis=-1)
        elif scalar_value:
            out = self.transform_from_2hot(logits)
        else:
            out = Categorical(logits=logits.astype(jnp.float32))

        return out

    def transform_from_2hot(
        self,
        logits: Float[Array, " batch num_bins"],
    ) -> Float[Array, " batch"]:
        """Transforms from a categorical distribution to a scalar."""
        logits = jax.nn.softmax(logits, axis=-1)
        support_space = jnp.linspace(-self.max_value, self.max_value, self.num_bins)
        return jnp.sum(logits * support_space[jnp.newaxis].astype(logits.dtype), -1)


class ActorCritic(nn.Module):
    head_hidden_dim: int
    num_layers: int
    activation: str
    # actor
    action_dim: int
    continuous: bool
    # critic
    num_value_bins: int
    max_value: float
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        embs: Float[Array, " batch hidden_dim"],
        *,
        scalar_value: bool = True,
    ) -> tuple[
        Shaped[Categorical | MultivariateNormalDiag, " batch"],
        Shaped[Array | Categorical, " batch"],
    ]:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        activation = getattr(nn, self.activation)

        # ACTOR PREDICTIONS
        actor_mean = embs
        for _ in range(self.num_layers):
            actor_mean = nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2), **dtype)(
                actor_mean,
            )
            actor_mean = nn.LayerNorm(**dtype)(actor_mean)
            actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), **dtype)(actor_mean)

        if self.continuous:
            self.log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            pis = MultivariateNormalDiag(actor_mean, jnp.exp(self.log_std))
        else:
            # casting to full precision for the loss, as softmax/log_softmax
            # (inside Categorical) is not stable in bf16
            pis = Categorical(logits=actor_mean.astype(jnp.float32))

        values = PredictionHead(
            self.head_hidden_dim,
            self.num_layers,
            self.activation,
            self.num_value_bins,
            self.max_value,
            **dtype,
        )(embs, scalar_value=scalar_value)

        return pis, values


class ActorCriticRNN(nn.Module):
    make_layer: Callable
    encoder: Encoder
    actor_critic: ActorCritic
    input_dim: int
    hidden_dim: int
    num_layers: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def setup(self) -> None:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        self.encoder_projection = nn.Dense(
            self.input_dim,
            kernel_init=orthogonal(math.sqrt(2)),
            **dtype,
        )
        self.rnn = RNNModel(self.make_layer, self.num_layers, **dtype)

    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " batch rnn_num_layers hidden_dim"],
        inputs: Shaped[ActorCriticInput, " batch seq_len"],
        *,
        scalar_value: bool = True,
    ) -> tuple[
        Shaped[MultivariateNormalDiag | Categorical, " batch seq_len"],
        Shaped[Array | Categorical, " batch seq_len"],
        Float[Array, " batch seq_len rnn_num_layers hidden_dim"],
    ]:
        activation_fn = getattr(nn, self.actor_critic.activation)
        embs = self.encoder(inputs)
        embs = self.encoder_projection(embs)
        embs = activation_fn(embs)
        all_hstates, embs = self.rnn(prev_hstate, embs, inputs["done"])
        pis, values = self.actor_critic(embs, scalar_value=scalar_value)
        return pis, values, all_hstates

    def initialize_carry(self, batch_size: int, dtype: Dtype) -> Array:
        return jnp.zeros((batch_size, self.num_layers, self.hidden_dim), dtype=dtype)


@dataclass
class RNNConfig:
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 4
