"""Network architecture for MuZero."""

import math
from collections.abc import Callable
from functools import partial
from typing import TypedDict

import flax.linen as nn
import jax
import jax.numpy as jnp
from distrax import Categorical, MultivariateNormalDiag
from flax.linen.initializers import orthogonal
from flax.typing import Dtype
from jaxtyping import Array, Bool, Float, Integer, Shaped

from nn import ActorCriticInput, ActorCriticRNN, PredictionHead


class ActorCriticOutput(TypedDict):
    actor: float | Array | Categorical | MultivariateNormalDiag
    value: float | Array | Categorical
    actor_model: float | Array | Categorical | MultivariateNormalDiag
    value_model: float | Array | Categorical
    reward_model: float | Array | Categorical


class ValueBasedModelRNN(nn.Module):
    root: ActorCriticRNN
    make_dynamics_layer: Callable

    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def setup(self) -> None:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        activation = getattr(nn, self.root.actor_critic.activation)

        dense = partial(
            nn.Dense,
            features=self.root.actor_critic.head_hidden_dim,
            kernel_init=orthogonal(math.sqrt(2.0)),
            **dtype,
        )

        self.action_encoding = nn.Sequential(
            [
                self.root.encoder.action_encoder,
                nn.LayerNorm(**dtype),
                activation,
                dense(),
                nn.LayerNorm(**dtype),
                activation,
                dense(features=self.root.input_dim),
            ],
        )

        self.reward_model = PredictionHead(
            self.root.actor_critic.head_hidden_dim,
            self.root.actor_critic.num_layers,
            self.root.actor_critic.activation,
            self.root.actor_critic.num_value_bins,
            self.root.actor_critic.max_value,
            **dtype,
        )

        # consistency loss
        self.projector = nn.Sequential([dense(), nn.LayerNorm(**dtype), activation, dense()])
        self.projector_head = nn.Sequential([dense(), nn.LayerNorm(**dtype), activation, dense()])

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
        return self.root(prev_hstate, inputs, scalar_value=scalar_value)

    def forward(
        self,
        prev_hstate: Float[Array, " batch num_layers hidden_dim"],
        inputs: Shaped[ActorCriticInput, " batch seq"],
    ) -> tuple:
        B, S = inputs["done"].shape

        # ROOT PREDICTIONS
        pis, values, hstates = self.root(prev_hstate, inputs, scalar_value=False)
        embs = hstates.sum(axis=2)
        embs = self.projector(embs)

        # MODEL PREDICTIONS
        # rollout from each input
        resets = jnp.eye(S, dtype=bool)
        resets = jnp.broadcast_to(resets[:, None], (S, B, S))
        resets = jnp.logical_or(resets, inputs["done"])
        # states to start rollouts from
        reset_hstates = jnp.concatenate([prev_hstate[:, jnp.newaxis], hstates[:, :-1]], axis=1)
        reset_hstates = jnp.where(
            inputs["done"][:, :, jnp.newaxis, jnp.newaxis],
            0.0,
            reset_hstates,
        )

        outputs: Shaped[tuple, " batch rollout seq"] = jax.vmap(
            partial(
                self.rollout,
                prev_hstate,
                inputs["prev_action"],
                reset_hstates=reset_hstates,
                scalar_value=False,
            ),
            out_axes=1,
        )(resets)
        pis_model, values_model, rewards_model, hstates_model = outputs
        embs_model = hstates_model.sum(axis=3)
        embs_model = self.projector(embs_model)
        embs_model = self.projector_head(embs_model)

        model_mask = jnp.triu(jnp.ones((S, S), dtype=bool))

        return (
            ActorCriticOutput(
                actor=pis,
                value=values,
                actor_model=pis_model,
                value_model=values_model,
                reward_model=rewards_model,
            ),
            embs,
            embs_model,
            model_mask,
        )

    def rollout(
        self,
        prev_hstate: Float[Array, " batch num_layers hidden_dim"],
        prev_actions: Integer[Array, " batch seq"],
        resets: Bool[Array, " batch seq"] | None = None,
        reset_hstates: Float[Array, " batch seq num_layers hidden_dim"] | None = None,
        *,
        scalar_value: bool = True,
    ) -> tuple:
        act_emb = self.action_encoding(prev_actions)
        all_hstates, embs = self.root.rnn(prev_hstate, act_emb, resets, reset_hstates)
        pis, values = self.root.actor_critic(embs, scalar_value=scalar_value)
        rewards = self.reward_model(embs, scalar_value=scalar_value)
        return pis, values, rewards, all_hstates
