# Model adapted from minigrid baselines:
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import math
from typing import TypedDict, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from distrax import Categorical
from flax.linen.dtypes import promote_dtype
from flax.linen.initializers import glorot_normal, orthogonal, zeros_init
from flax.typing import Dtype
from jaxtyping import Array, Bool, Float
from xminigrid.core.constants import NUM_COLORS, NUM_TILES


class GRU(nn.Module):
    hidden_dim: int
    scale_gradient: float | None = None
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        xs: Float[Array, " seq_len input_dim"],
        prev_hstate: Float[Array, " hidden_dim"],
        original_hs: Float[Array, " seq_len hidden_dim"] | None = None,
        dones: Bool[Array, "  seq_len"] | None = None,
    ) -> Float[Array, " seq_len hidden_dim"]:
        seq_len, input_dim = xs.shape
        # this init might not be optimal, for example bias for reset gate should be -1 (for now ok)
        Wi = self.param(
            "Wi",
            glorot_normal(in_axis=1, out_axis=0),
            (self.hidden_dim * 3, input_dim),
            self.param_dtype,
        )
        Wh = self.param(
            "Wh",
            orthogonal(column_axis=0),
            (self.hidden_dim * 3, self.hidden_dim),
            self.param_dtype,
        )
        bi = self.param("bi", zeros_init(), (self.hidden_dim * 3,), self.param_dtype)
        bn = self.param("bn", zeros_init(), (self.hidden_dim,), self.param_dtype)

        def _step_fn(prev_h: Float[Array, " hidden_dim"], z):
            x, original_h, done = z
            igates = jnp.split(Wi @ x + bi, 3)
            hgates = jnp.split(Wh @ prev_h, 3)

            reset = nn.sigmoid(igates[0] + hgates[0])
            update = nn.sigmoid(igates[1] + hgates[1])
            new = nn.tanh(igates[2] + reset * (hgates[2] + bn))
            out = (1 - update) * new + update * prev_h
            h = (
                cast("Array", optax.scale_gradient(out, self.scale_gradient))
                if self.scale_gradient is not None
                else out
            )
            h = jnp.where(done, original_h, h)

            return cast("Array", h), out

        # cast to the computation dtype
        xs, original_hs, dones, prev_hstate, Wi, Wh, bi, bn = promote_dtype(
            xs,
            original_hs if original_hs is not None else jnp.zeros(seq_len),
            dones if dones is not None else jnp.zeros(seq_len, dtype=bool),
            prev_hstate,
            Wi,
            Wh,
            bi,
            bn,
            dtype=self.dtype,
        )

        return jax.lax.scan(_step_fn, prev_hstate, (xs, original_hs, dones))[1]


class RNNModel(nn.Module):
    hidden_dim: int
    num_layers: int
    scale_gradient: float | None = None
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        inputs: Float[Array, " seq_len input_dim"],
        prev_hstate: Float[Array, " num_layers hidden_dim"],
        original_hs: Float[Array, " seq_len num_layers hidden_dim"] | None = None,
        dones: Bool[Array, " seq_len"] | None = None,
    ) -> Float[Array, " seq_len num_layers hidden_dim"]:
        all_layers = []
        hstates = inputs
        for layer in range(self.num_layers):
            hstates = GRU(
                self.hidden_dim,
                self.scale_gradient,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(
                hstates,
                prev_hstate[layer],
                original_hs[:, layer] if original_hs is not None else None,
                dones,
            )
            all_layers.append(hstates)
        return jnp.stack(all_layers, axis=1)


BatchedRNNModel = nn.vmap(
    RNNModel,
    variable_axes={"params": None},
    split_rngs={"params": False},
    axis_name="batch",
)


class EmbeddingEncoder(nn.Module):
    emb_dim: int = 16
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, img):
        entity_emb = nn.Embed(NUM_TILES, self.emb_dim, self.dtype, self.param_dtype)
        color_emb = nn.Embed(NUM_COLORS, self.emb_dim, self.dtype, self.param_dtype)

        # [..., channels]
        img_emb = jnp.concatenate(
            [
                entity_emb(img[..., 0]),
                color_emb(img[..., 1]),
            ],
            axis=-1,
        )
        return img_emb


class ActorCriticInput(TypedDict):
    obs_img: Array
    obs_dir: Array
    obs_goal: Array
    prev_action: Array
    prev_reward: Array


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
    img_obs: bool = False
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        inputs: ActorCriticInput,
        hidden: Array,
        scalar_value: bool = True,
    ) -> tuple[Categorical, Array | Categorical, Array]:
        B, S = inputs["obs_img"].shape[:2]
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

            img_encoder = nn.Sequential(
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

            img_encoder = nn.Sequential(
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
        action_encoder = nn.Embed(self.num_actions, self.action_emb_dim)
        direction_encoder = nn.Dense(self.action_emb_dim, **dtype)
        goal_encoder = nn.Dense(self.goal_emb_dim, **dtype) if self.goal_emb_dim != 0 else None

        rnn_core = BatchedRNNModel(self.rnn_hidden_dim, self.rnn_num_layers, **dtype)
        actor = nn.Sequential(
            [
                nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2), **dtype),
                nn.tanh,
                nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), **dtype),
            ],
        )
        critic = nn.Sequential(
            [
                nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2), **dtype),
                nn.tanh,
                nn.Dense(
                    self.num_value_bins,
                    kernel_init=orthogonal(1.0 if self.num_value_bins == 1 else 0.01),
                    **dtype,
                ),
            ],
        )

        # [batch_size, seq_len, ...]
        obs_emb = img_encoder(inputs["obs_img"].astype(jnp.int32)).reshape(B, S, -1)
        dir_emb = direction_encoder(inputs["obs_dir"])
        act_emb = action_encoder(inputs["prev_action"])

        # [batch_size, seq_len, hidden_dim + 2 * act_emb_dim + 1]
        embs = [obs_emb, dir_emb, act_emb, inputs["prev_reward"][..., None]]
        if goal_encoder is not None:
            goal_emb = goal_encoder(inputs["obs_goal"])
            embs.append(goal_emb)
        out = jnp.concatenate(embs, axis=-1)

        # core networks
        all_layers = rnn_core(out, hidden)
        # sum outputs from all layers, kinda like in ResNet
        out = all_layers.sum(axis=2)

        # casting to full precision for the loss, as softmax/log_softmax
        # (inside Categorical) is not stable in bf16
        logits = actor(out).astype(jnp.float32)
        dist = Categorical(logits=logits)
        values = critic(out)

        if self.num_value_bins == 1:
            values = jnp.squeeze(values, axis=-1)
        elif scalar_value:
            values = self.transform_from_2hot(values)
        else:
            values = Categorical(logits=values)

        return dist, values, all_layers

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
    iota = jnp.arange(num_bins, dtype=scalar.dtype)
    lower_one_hot = (lower[..., None] == iota) * p_lower[..., None]
    upper_one_hot = (upper[..., None] == iota) * p_upper[..., None]
    return lower_one_hot + upper_one_hot
