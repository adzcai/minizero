"""Network architecture for MuZero."""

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

        self.action_encoding = nn.Sequential(
            [
                self.root.encoder.action_encoder,
                nn.LayerNorm(**dtype),
                activation,
                nn.Dense(
                    self.root.actor_critic.head_hidden_dim,
                    kernel_init=orthogonal(1.0),
                    **dtype,
                ),
                nn.LayerNorm(**dtype),
                activation,
                nn.Dense(self.root.input_dim, kernel_init=orthogonal(1.0), **dtype),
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
        # tanh activation prevents nans
        self.projector = nn.Sequential(
            [
                nn.Dense(
                    self.root.actor_critic.head_hidden_dim,
                    kernel_init=orthogonal(1.0),
                    **dtype,
                ),
                nn.LayerNorm(**dtype),
                activation,
                nn.Dense(
                    self.root.actor_critic.head_hidden_dim,
                    kernel_init=orthogonal(1.0),
                    **dtype,
                ),
            ],
        )
        self.projector_head = nn.Sequential(
            [
                nn.Dense(
                    self.root.actor_critic.head_hidden_dim,
                    kernel_init=orthogonal(1.0),
                    **dtype,
                ),
                nn.LayerNorm(**dtype),
                activation,
                nn.Dense(
                    self.root.actor_critic.head_hidden_dim,
                    kernel_init=orthogonal(1.0),
                    **dtype,
                ),
            ],
        )

    def __call__(self, *args, **kwargs):
        return self.root(*args, **kwargs)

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
        resets = jnp.eye(S, k=-1, dtype=bool)
        resets = jnp.broadcast_to(resets[:, None], (S, B, S))
        resets = jnp.logical_or(resets, inputs["done"])
        outputs: Shaped[tuple, " batch rollout seq"] = jax.vmap(
            partial(
                self.rollout,
                prev_hstate,
                inputs["prev_action"],
                original_hs=hstates,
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
        original_hs: Float[Array, " batch seq num_layers hidden_dim"] | None = None,
        *,
        scalar_value: bool = True,
    ) -> tuple:
        act_emb = self.action_encoding(prev_actions)
        all_hstates, embs = self.dynamics(prev_hstate, act_emb, resets, original_hs)
        pis, values = self.root.actor_critic(embs, scalar_value=scalar_value)
        rewards = self.reward_model(embs, scalar_value=scalar_value)
        return pis, values, rewards, all_hstates
