# Model adapted from minigrid baselines:
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import math
from functools import partial
from typing import TypedDict, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from distrax import Categorical, MultivariateNormalDiag
from flax.linen.initializers import orthogonal
from flax.typing import Dtype
from jaxtyping import Array, Bool, Float, Integer, Shaped
from xminigrid.core.constants import NUM_COLORS, NUM_TILES
from xminigrid.types import TimeStep


class GRU(nn.Module):
    """GRU with resets."""

    scale_gradient: float | None = None
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=1,
        out_axes=1,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " batch hidden_dim"],
        input: Float[Array, " batch hidden_dim"],
        done: Bool[Array, " batch"],
        reset_hstate: Float[Array, " batch hidden_dim"] | None = None,
    ) -> tuple[Float[Array, " batch hidden_dim"], Float[Array, " batch hidden_dim"]]:
        """If done is `True`, set the carry to the reset hstate."""
        hstate, _ = nn.GRUCell(0, dtype=self.dtype, param_dtype=self.param_dtype)(
            prev_hstate,
            input,
        )
        hstate = output = jnp.where(
            done[:, jnp.newaxis],
            reset_hstate if reset_hstate is not None else 0.0,
            cast("Array", hstate),
        )
        if self.scale_gradient:
            hstate = cast("Array", optax.scale_gradient(hstate, self.scale_gradient))
        return hstate, output


class RNNModel(nn.Module):
    num_layers: int
    scale_gradient: float | None = None
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " batch num_layers hidden_dim"],
        inputs: Float[Array, " batch seq_len hidden_dim"],
        dones: Bool[Array, " batch seq_len"],
        original_hs: Float[Array, " batch seq_len num_layers hidden_dim"] | None = None,
    ) -> Float[Array, " batch seq_len num_layers hidden_dim"]:
        all_hstate = []
        for layer in range(self.num_layers):
            _, inputs = GRU(
                self.scale_gradient,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(
                prev_hstate[:, layer],
                inputs,
                dones,
                original_hs[:, :, layer] if original_hs is not None else None,
            )
            all_hstate.append(inputs)
        return jnp.stack(all_hstate, axis=2)


class EmbeddingEncoder(nn.Module):
    emb_dim: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, img: Integer[Array, " batch 2"]):
        entity_emb = nn.Embed(NUM_TILES, self.emb_dim, self.dtype, self.param_dtype)(img[..., 0])
        color_emb = nn.Embed(NUM_COLORS, self.emb_dim, self.dtype, self.param_dtype)(img[..., 1])
        return jnp.concatenate([entity_emb, color_emb], axis=-1)


class ActorCriticInput(TypedDict):
    obs_img: Float[Array, " ..."]
    obs_dir: Integer[Array, ""]
    obs_goal: Integer[Array, ""]
    done: Bool[Array, ""]
    prev_action: Integer[Array, ""]
    prev_reward: Float[Array, ""]


def from_timestep(timestep: TimeStep, prev_action: Integer[Array, ""], *, add_axis: bool = False):
    input = ActorCriticInput(
        obs_img=timestep.observation["img"],
        obs_dir=timestep.observation["direction"],
        obs_goal=timestep.observation["goal_encoding"],
        done=timestep.last(),
        prev_action=prev_action,
        prev_reward=timestep.reward,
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

    @nn.compact
    def __call__(self, inputs: Shaped[ActorCriticInput, " batch"]):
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

            img_encoder = nn.Sequential(
                [
                    # For small dims nn.Embed is extremely slow in bf16, so we leave everything in default dtypes
                    EmbeddingEncoder(self.obs_emb_dim),
                    _conv(16),
                    nn.relu,
                    _conv(32),
                    nn.relu,
                    _conv(64),
                    nn.relu,
                ],
            )

        obs_emb = img_encoder(inputs["obs_img"].astype(jnp.int32))
        # squeeze spatial dims
        obs_emb = obs_emb.reshape(*inputs["done"].shape, -1)
        dir_emb = nn.Dense(self.action_emb_dim, **dtype)(inputs["obs_dir"])
        act_emb = nn.Embed(self.num_actions, self.action_emb_dim)(inputs["prev_action"])

        embs = [obs_emb, dir_emb, act_emb, inputs["prev_reward"][..., None]]
        if self.goal_emb_dim != 0:
            goal_emb = nn.Dense(self.goal_emb_dim, **dtype)(inputs["obs_goal"])
            embs.append(goal_emb)
        return jnp.concatenate(embs, axis=-1)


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
    def __call__(self, embs: Float[Array, " batch input_dim"], *, scalar_value: bool = True):
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        activation = getattr(nn, self.activation)

        # ACTOR PREDICTIONS
        actor_mean = embs
        for _ in range(self.num_layers):
            actor_mean = nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2), **dtype)(
                actor_mean,
            )
            actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), **dtype)(actor_mean)

        if self.continuous:
            self.log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            pi = MultivariateNormalDiag(actor_mean, jnp.exp(self.log_std))
        else:
            # casting to full precision for the loss, as softmax/log_softmax
            # (inside Categorical) is not stable in bf16
            pi = Categorical(logits=actor_mean.astype(jnp.float32))

        # CRITIC PREDICTIONS
        values = embs
        for _ in range(self.num_layers):
            values = nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2), **dtype)(values)
            values = activation(values)
        values = nn.Dense(
            self.num_value_bins,
            kernel_init=orthogonal(1.0 if self.num_value_bins == 1 else 0.01),
            **dtype,
        )(values)

        if self.num_value_bins == 1:
            values = jnp.squeeze(values, axis=-1)
        elif scalar_value:
            values = self.transform_from_2hot(values)
        else:
            values = Categorical(logits=values.astype(jnp.float32))

        return pi, values

    def transform_from_2hot(
        self,
        logits: Float[Array, " batch num_bins"],
    ) -> Float[Array, " batch"]:
        """Transforms from a categorical distribution to a scalar."""
        logits = jax.nn.softmax(logits, axis=-1)
        support_space = jnp.linspace(-self.max_value, self.max_value, self.num_value_bins)
        return jnp.sum(logits * support_space[None].astype(logits.dtype), -1)


class ActorCriticRNN(nn.Module):
    encoder: Encoder
    actor_critic: ActorCritic
    rnn_hidden_dim: int
    rnn_num_layers: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        inputs: Shaped[ActorCriticInput, " batch seq_len"],
        prev_hstate: Float[Array, " batch rnn_num_layers hidden_dim"],
        *,
        scalar_value: bool = True,
    ) -> tuple[
        Shaped[MultivariateNormalDiag | Categorical, " batch seq_len"],
        Shaped[Array | Categorical, " batch seq_len"],
        Float[Array, " batch seq_len rnn_num_layers hidden_dim"],
    ]:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}

        # core networks
        embs = nn.Sequential(
            [
                self.encoder,
                nn.Dense(self.rnn_hidden_dim, kernel_init=orthogonal(math.sqrt(2)), **dtype),
                getattr(nn, self.actor_critic.activation),
            ],
        )(inputs)
        all_hstates = RNNModel(self.rnn_num_layers, **dtype)(
            prev_hstate,
            embs,
            inputs["done"],
        )
        # sum outputs from all layers, kinda like in ResNet
        embs = all_hstates.sum(axis=2)
        pi, values = self.actor_critic(embs, scalar_value=scalar_value)
        return pi, values, all_hstates

    def initialize_carry(self, batch_size: int):
        return jnp.zeros((batch_size, self.rnn_num_layers, self.rnn_hidden_dim), dtype=self.dtype)
