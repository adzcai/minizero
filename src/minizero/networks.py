# Model adapted from minigrid baselines:
# https://github.com/lcswillems/rl-starter-files/blob/master/model.py
import math
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Annotated, Literal, cast

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from distrax import Categorical, MultivariateNormalDiag
from einops import einsum
from flax import linen as nn
from jax.nn.initializers import lecun_normal, orthogonal
from jaxtyping import Array, Bool, Complex, Float, Inexact, Integer, PRNGKeyArray
from xminigrid.core.constants import NUM_COLORS, NUM_TILES
from xminigrid.types import TimeStep


@dataclass(kw_only=True)
class GRUConfig:
    scale_gradient: float | None = None
    hidden_dim: int = 256  # for config

    def __post_init__(self) -> None:
        if type(self) is not GRUConfig:
            return

        self.make_layer = partial(GRULayer, **asdict(self))
        self.input_dim = self.hidden_dim
        self.hstate_dtype = jnp.float32


class GRULayer(nn.Module, GRUConfig):
    """GRU with resets. Returns the whole sequence of hidden states."""

    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " hidden_dim"],
        inputs: Float[Array, " seq_len input_dim"],
        resets: Bool[Array, " seq_len"],  # resets[i] == True if inputs[i] is initial observation
    ) -> tuple[Float[Array, " seq_len hidden_dim"], Float[Array, " seq_len input_dim"]]:
        @partial(nn.scan, variable_broadcast="params", split_rngs={"params": False})
        def _step(
            cell: nn.GRUCell,
            prev_hstate: Float[Array, " hidden_dim"],
            input: Float[Array, " input_dim"],
            reset: Bool[Array, ""],
        ):
            if self.scale_gradient is not None:
                prev_hstate = cast("Array", optax.scale_gradient(prev_hstate, self.scale_gradient))
            prev_hstate = jnp.where(reset, 0, prev_hstate)
            hstate, output = cell(prev_hstate, input)
            return hstate, (hstate, output)

        hstates, outputs = _step(nn.GRUCell(0), prev_hstate, inputs, resets)[1]
        outputs += inputs  # residual connection
        return hstates, outputs


@dataclass(kw_only=True)
class S5Config:
    input_dim: int = 256  # "H"
    """Number of input features"""
    hidden_dim: int = 128  # "P"
    """Hidden dimension (complex)"""
    C_init: Literal["trunc_standard_normal", "lecun_normal", "complex_normal"] = "lecun_normal"
    """Initialization of C matrix. Options:
    - trunc_standard_normal: sample from truncated standard normal and then multiply by V,
      i.e. C_tilde=CV.
    - lecun_normal: sample from Lecun_normal and then multiply by V.
    - complex_normal: directly sample a complex valued output matrix from standard normal,
      does not multiply by V
    """
    discretization: Literal["zoh", "bilinear"] = "zoh"
    """Specifies discretization method. Options:
    - zoh: zero-order hold method
    - bilinear: bilinear transform
    """
    dt_min: float = 0.001
    """Minimum value to draw timescale values from when initializing log_step."""
    dt_max: float = 0.1
    """Maximum value to draw timescale values from when initializing log_step."""
    clip_eigs: bool = False
    """Whether to enforce left-half plane condition,
    i.e. constrain real part of eigenvalues to be negative.
    `True` recommended for autoregressive task/unbounded sequence lengths.
    Discussed in https://arxiv.org/pdf/2206.11893.pdf."""
    bidirectional: bool = False
    """Whether model is bidirectional, if `True`, uses two C matrices."""
    step_rescale: float = 1.0
    """Allows for uniformly changing the timescale parameter,
    e.g. after training on a different resolution for the speech commands benchmark."""
    gate: Literal["gelu", "glu", "gru"] = "gelu"

    def __post_init__(self) -> None:
        """
        Makes components needed for DPLR representation of HiPPO-LegS
        From https://github.com/srush/annotated-s4/blob/main/s4/s4.py
        Note, we will only use the diagonal part
        """
        if type(self) is not S5Config:
            return

        hidden_dim_re = 2 * self.hidden_dim

        # Make -HiPPO
        B = jnp.sqrt(1 + 2 * jnp.arange(hidden_dim_re))
        A = B[:, jnp.newaxis] * B[jnp.newaxis, :]
        A = jnp.diag(jnp.arange(hidden_dim_re)) - jnp.tril(A)

        # Add in a rank 1 term. Makes it Normal.
        P = jnp.sqrt(0.5 + jnp.arange(hidden_dim_re))
        S = A + P[:, jnp.newaxis] * P[jnp.newaxis, :]
        S_diag = jnp.diagonal(S)
        Λ_re = jnp.mean(S_diag, keepdims=True)

        # Diagonalize S to V \Lambda V^*
        Λ_im, V = jnp.linalg.eigh(S * -1j)
        Λ = Λ_re + 1j * Λ_im

        Λ = Λ[: self.hidden_dim]
        V = V[:, : self.hidden_dim]

        self.make_layer = partial(S5Layer, Λ, V, **asdict(self))
        self.hstate_dtype = jnp.complex64


class S5Layer(nn.Module, S5Config):
    Λ_init: Complex[Array, " hidden_dim"]
    V_init: Complex[Array, " 2*hidden_dim hidden_dim"]

    def setup(self) -> None:
        """Compute S5 layer using parallel scan."""
        # Initialize diagonal state to state matrix Lambda (eigenvalues)
        Λ_re = self.param("Lambda_re", lambda _rng: self.Λ_init.real)
        Λ_im = self.param("Lambda_im", lambda _rng: self.Λ_init.imag)
        if self.clip_eigs:
            Λ_re = jnp.clip(Λ_re, None, -1e-4)
        Λ: Complex[Array, " hidden_dim"] = Λ_re + 1j * Λ_im

        # Initialize input to state (B) matrix
        def _init_B(rng: PRNGKeyArray) -> Float[Array, " hidden_dim input_dim 2"]:
            B_ = lecun_normal()(rng, (2 * self.hidden_dim, self.input_dim))
            B = self.V_init.conj().T @ B_
            return jnp.stack([B.real, B.imag], axis=-1)

        B = self.param("B", _init_B)
        B_tilde: Complex[Array, " hidden_dim input_dim"] = B[..., 0] + 1j * B[..., 1]

        # Initialize state to output (C) matrix
        if self.C_init == "complex_normal":
            C = self.param(
                "C",
                jax.nn.initializers.normal(stddev=0.5**0.5),
                (self.input_dim, (1 + self.bidirectional) * self.hidden_dim, 2),
            )
        else:

            def _init_CV(rng: PRNGKeyArray) -> Float[Array, " input_dim hidden_dim 2"]:
                if self.C_init == "trunc_standard_normal":
                    C_init = lecun_normal(batch_axis=0)
                elif self.C_init == "lecun_normal":
                    C_init = lecun_normal()
                else:
                    msg = f"Unknown initialization {self.C_init}"
                    raise ValueError(msg)
                C = C_init(rng, (self.input_dim, 2 * self.hidden_dim, 2))
                C = C[..., 0] + 1j * C[..., 1]
                C = C @ self.V_init
                return jnp.stack([C.real, C.imag], axis=-1)

            if self.bidirectional:
                C1 = self.param("C1", _init_CV)
                C2 = self.param("C2", _init_CV)
                C = jnp.concatenate([C1, C2], axis=-2)
            else:
                C = self.param("C", _init_CV)

        self.C_tilde = C[..., 0] + 1j * C[..., 1]

        # Initialize feedthrough (D) matrix
        self.D = self.param("D", jax.nn.initializers.normal(stddev=1.0), (self.input_dim,))

        # Initialize learnable discretization timescale value
        log_step = self.param(
            "log_step",
            partial(
                jr.uniform,
                shape=(self.hidden_dim,),
                minval=jnp.log(self.dt_min),
                maxval=jnp.log(self.dt_max),
            ),
        )

        # Discretize
        Identity = jnp.ones(self.hidden_dim)
        Delta = self.step_rescale * jnp.exp(log_step)
        if self.discretization == "zoh":
            self.Λ_bar = jnp.exp(Λ * Delta)
            B_bar = 1 / Λ * (self.Λ_bar - Identity)
        elif self.discretization == "bilinear":
            BL = 1 / (Identity - (Delta / 2.0) * Λ)
            self.Λ_bar = BL * (Identity + (Delta / 2.0) * Λ)
            B_bar = BL * Delta
        else:
            msg = f"Unknown discretization method {self.discretization}"
            raise ValueError(msg)

        self.B_bar: Complex[Array, " hidden_dim input_dim"] = B_bar[..., jnp.newaxis] * B_tilde

        # layer normalization
        self.pre_norm = nn.LayerNorm()
        self.post_norm = nn.LayerNorm()

        # residual stream gate
        if self.gate == "gelu":
            self.gate_fn = lambda x, y: (x + nn.gelu(y), None)
        elif self.gate == "glu":
            content = nn.Dense(self.input_dim)
            gate = nn.Dense(self.input_dim)
            self.gate_fn = lambda x, y: (x + content(y) * jax.nn.sigmoid(gate(y)), None)
        elif self.gate == "gru":
            # see Gated Transformer-XL
            # https://proceedings.mlr.press/v119/parisotto20a/parisotto20a.pdf
            self.gate_fn = nn.GRUCell(0)
        else:
            msg = f"Unknown gate {self.gate}"
            raise ValueError(msg)

    def __call__(
        self,
        prev_hstate: Complex[Array, " hidden_dim"],
        inputs: Float[Array, " seq_len input_dim"],
        resets: Bool[Array, " seq_len"],  # resets[i] == True if inputs[i] is initial observation
    ) -> tuple[
        Complex[Array, " seq_len hidden_dim"],
        Float[Array, " seq_len input_dim"],
    ]:
        skip = inputs
        inputs = self.pre_norm(inputs)
        hstates, inputs = self.ssm(prev_hstate, inputs, resets)
        inputs = self.post_norm(inputs)
        outputs, _ = self.gate_fn(skip, inputs)
        return hstates, outputs

    def ssm(
        self,
        prev_hstate: Complex[Array, " hidden_dim"],
        inputs: Float[Array, " seq_len input_dim"],
        resets: Bool[Array, " seq_len"],  # resets[i] == True if inputs[i] is initial observation
    ) -> tuple[
        Complex[Array, " seq_len hidden_dim"],
        Float[Array, " seq_len input_dim"],
    ]:
        Λ_seq = jnp.broadcast_to(self.Λ_bar, (inputs.shape[0], self.hidden_dim))
        Bu_seq = einsum(
            self.B_bar, inputs, "hidden_dim input_dim, seq_len input_dim -> seq_len hidden_dim"
        )
        seq = jax.tree.map(
            lambda x, arr: jnp.insert(arr, 0, x, axis=0),
            (1, prev_hstate, False),
            (Λ_seq, Bu_seq, resets[:, jnp.newaxis]),
        )

        def _bin_op(
            q0: tuple[
                Complex[Array, " partial_seq hidden_dim"],
                Complex[Array, " partial_seq hidden_dim"],
                Bool[Array, " partial_seq 1"],
            ],
            q1: tuple[
                Complex[Array, " partial_seq hidden_dim"],
                Complex[Array, " partial_seq hidden_dim"],
                Bool[Array, " partial_seq 1"],
            ],
        ):
            A0, b0, reset0 = q0
            A1, b1, reset1 = q1
            # diagonal A matrices
            q = (A1 * A0, A1 * b0 + b1, reset0)
            return jax.tree.map(partial(jnp.where, reset1), q1, q)

        _, hstates, _ = jax.lax.associative_scan(_bin_op, seq)
        hstates = hstates[1:]

        ys = einsum(
            self.C_tilde, hstates, "input_dim hidden_dim, seq_len hidden_dim -> seq_len input_dim"
        )
        ys = 2 * ys.real

        # Add feedthrough matrix output Du
        Du = self.D * inputs
        inputs = ys + Du
        return hstates, inputs


class StackedRNN(nn.Module):
    """Multi-layer RNN."""

    layer: GRUConfig | S5Config = field(default_factory=S5Config)
    num_layers: int = 4

    @partial(nn.vmap, variable_axes={"params": None}, split_rngs={"params": False})
    @nn.compact
    def __call__(
        self,
        stacked_prev_hstate: Inexact[Array, " num_layers hidden_dim"],
        inputs: Float[Array, " seq_len input_dim"],
        resets: Bool[Array, " seq_len"],
    ) -> tuple[
        Inexact[Array, " seq_len num_layers hidden_dim"], Float[Array, " seq_len input_dim"]
    ]:
        stacked_hstates = []
        for prev_hstate in stacked_prev_hstate:
            hstates, inputs = self.layer.make_layer()(prev_hstate, inputs, resets)
            stacked_hstates.append(hstates)
        return jnp.stack(stacked_hstates, axis=1), inputs

    def init_hstate(self, batch: int) -> Inexact[Array, " batch num_layers hidden_dim"]:
        return jnp.zeros(
            (batch, self.num_layers, self.layer.hidden_dim), dtype=self.layer.hstate_dtype
        )


# ========================================
# PREDICTION NETWORKS
# ========================================


@chex.dataclass
class ActorCriticInput:
    obs_img: Integer[Array, " *batch height width channel"]
    obs_dir: Float[Array, " *batch 4"]
    obs_goal: Integer[Array, " *batch goal_encoding"]
    reset: Bool[Array, " *batch"]
    prev_action: Integer[Array, " *batch"]
    prev_reward: Float[Array, " *batch"]

    @classmethod
    def from_timestep(
        cls, timestep: Annotated[TimeStep, " *batch"], prev_action: Integer[Array, " *batch"]
    ) -> Annotated["ActorCriticInput", " *batch"]:
        reset = timestep.last()  # gym auto reset style
        return ActorCriticInput(
            obs_img=timestep.observation["img"],
            obs_dir=timestep.observation["direction"],
            obs_goal=timestep.observation["goal_encoding"],
            reset=reset,
            prev_action=jnp.where(reset, 0, prev_action),
            prev_reward=jnp.where(reset, 0, timestep.reward),
        )


@dataclass(kw_only=True)
class EncoderConfig:
    obs_emb_dim: int = 16
    goal_emb_dim: int = 0
    action_emb_dim: int = 16
    img_obs: bool = False


class Encoder(nn.Module, EncoderConfig):
    num_actions: int

    def setup(self) -> None:
        """Use setup to allow reusing `action_encoder` for dynamics model."""

        # encoder from https://github.com/lcswillems/rl-starter-files/blob/master/model.py
        if self.img_obs:

            def _conv(features: int):
                return nn.Conv(
                    features,
                    (3, 3),
                    strides=2,
                    padding="VALID",
                    kernel_init=orthogonal(math.sqrt(2)),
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
                    features, (2, 2), padding="VALID", kernel_init=orthogonal(math.sqrt(2))
                )

            def embed_img(
                img: Integer[Array, " *batch 2"],
            ) -> Float[Array, " *batch double_obs_emb_dim"]:
                entity_emb = nn.Embed(NUM_TILES, self.obs_emb_dim)(img[..., 0])
                color_emb = nn.Embed(NUM_COLORS, self.obs_emb_dim)(img[..., 1])
                return jnp.concatenate([entity_emb, color_emb], axis=-1)

            self.img_encoder = nn.Sequential(
                [
                    embed_img,
                    _conv(16),
                    nn.relu,
                    _conv(32),
                    nn.relu,
                    _conv(64),
                    nn.relu,
                ],
            )

        self.dir_encoder = nn.Dense(self.action_emb_dim)
        self.action_encoder = nn.Embed(self.num_actions, self.action_emb_dim)
        if self.goal_emb_dim != 0:
            self.goal_encoder = nn.Dense(self.goal_emb_dim)

    def __call__(
        self,
        inputs: Annotated[ActorCriticInput, " *batch"],
    ) -> Float[Array, " *batch concat_dim"]:
        obs_emb = self.img_encoder(inputs.obs_img.astype(jnp.int32))
        # squeeze spatial dims
        obs_emb = obs_emb.reshape(*inputs.reset.shape, -1)
        dir_emb = self.dir_encoder(inputs.obs_dir)
        act_emb = self.action_encoder(inputs.prev_action)
        embs = [obs_emb, dir_emb, act_emb, inputs.prev_reward[..., None]]
        if self.goal_emb_dim != 0:
            goal_emb = self.goal_encoder(inputs.obs_goal)
            embs.append(goal_emb)
        return jnp.concatenate(embs, axis=-1)


@dataclass(kw_only=True)
class PredictionHeadConfig:
    mlp_width: int = 256
    num_layers: int = 1
    activation: str = "leaky_relu"
    num_bins: int = 21


class PredictionHead(nn.Module, PredictionHeadConfig):
    """MLP for reward or value functions that supports binning."""

    max_value: float

    @nn.compact
    def __call__(
        self,
        embs: Float[Array, " *batch input_dim"],
        *,
        scalar_value: bool = True,
    ) -> Annotated[Array | Categorical, " *batch"]:
        activation = getattr(nn, self.activation)

        for _ in range(self.num_layers):
            embs = nn.Dense(self.mlp_width, kernel_init=orthogonal(2))(embs)
            embs = nn.LayerNorm()(embs)
            embs = activation(embs)

        out_scale = 1.0 if self.num_bins == 1 else 0.01
        logits = nn.Dense(self.num_bins, kernel_init=orthogonal(out_scale))(embs)

        if self.num_bins == 1:
            out = jnp.squeeze(logits, axis=-1)
        elif scalar_value:
            out = transform_from_2hot(logits, self.max_value, self.num_bins)
        else:
            out = Categorical(logits=logits)
        return out


def transform_from_2hot(
    logits: Float[Array, " *batch num_bins"], max_value: float, num_bins: int
) -> Float[Array, " *batch"]:
    """Transforms from a categorical distribution to a scalar."""
    logits = jax.nn.softmax(logits, axis=-1)
    support_space = jnp.linspace(-max_value, max_value, num_bins)
    return jnp.sum(logits * support_space[jnp.newaxis].astype(logits.dtype), -1)


def transform_to_2hot(
    scalar: Array,
    max_value: float,
    num_bins: int,
) -> Array:
    """Transforms a scalar tensor to a 2 hot representation."""
    scalar = jnp.clip(scalar, -max_value, max_value)
    scalar_bin = (scalar + max_value) / (2 * max_value) * (num_bins - 1)
    lower, upper = jnp.floor(scalar_bin), jnp.ceil(scalar_bin)
    lower_value = (lower / (num_bins - 1.0)) * (2 * max_value) - max_value
    upper_value = (upper / (num_bins - 1.0)) * (2 * max_value) - max_value
    # we use 1e8 instead of 1e5 as in rlax to allow more bins
    p_lower = (upper_value - scalar) / (upper_value - lower_value + 1e-8)
    p_upper = 1 - p_lower
    iota = jnp.arange(num_bins, dtype=scalar.dtype)
    lower_one_hot = (lower[..., None] == iota) * p_lower[..., None]
    upper_one_hot = (upper[..., None] == iota) * p_upper[..., None]
    return lower_one_hot + upper_one_hot


class ActorCriticHead(nn.Module, PredictionHeadConfig):
    max_value: float
    num_actions: int
    continuous: bool = False

    @nn.compact
    def __call__(
        self,
        embs: Float[Array, " *batch hidden_dim"],
        *,
        scalar_value: bool = True,
    ) -> tuple[
        Annotated[Categorical | MultivariateNormalDiag, " *batch"],
        Annotated[Array | Categorical, " *batch"],
    ]:
        activation = getattr(nn, self.activation)

        # ACTOR PREDICTIONS
        actor_mean = embs
        for _ in range(self.num_layers):
            actor_mean = nn.Dense(self.mlp_width, kernel_init=orthogonal(2))(
                actor_mean,
            )
            actor_mean = nn.LayerNorm()(actor_mean)
            actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01))(actor_mean)

        if self.continuous:
            self.log_std = self.param("log_std", nn.initializers.zeros, (self.num_actions,))
            pis = MultivariateNormalDiag(actor_mean, jnp.exp(self.log_std))
        else:
            # casting to full precision for the loss, as softmax/log_softmax
            # (inside Categorical) is not stable in bf16
            pis = Categorical(logits=actor_mean.astype(jnp.float32))

        values = PredictionHead(
            self.max_value,
            mlp_width=self.mlp_width,
            num_layers=self.num_layers,
            activation=self.activation,
            num_bins=self.num_bins,
        )(embs, scalar_value=scalar_value)

        return pis, values


class Network(nn.Module):
    encoder: Encoder
    rnn: StackedRNN
    actor_critic: ActorCriticHead

    @nn.compact
    def __call__(
        self,
        # manual batch dimension to allow keyword arguments
        prev_hstate: Inexact[Array, "batch rnn_num_layers hidden_dim"],
        inputs: Annotated[ActorCriticInput, " batch *seq_len"],
        *,
        single: bool = True,
        scalar_value: bool = True,
    ) -> tuple[
        Annotated[MultivariateNormalDiag | Categorical, " batch *seq_len"],
        Annotated[Array | Categorical, " batch *seq_len"],
        Inexact[Array, " batch *seq_len rnn_num_layers hidden_dim"],
    ]:
        if single:
            inputs = jax.tree.map(lambda x: x[:, jnp.newaxis], inputs)
        activation_fn = getattr(nn, self.actor_critic.activation)
        embs = self.encoder(inputs)
        embs = nn.Dense(self.rnn.layer.input_dim)(embs)
        embs = activation_fn(embs)
        all_hstates, embs = self.rnn(prev_hstate, embs, inputs.reset)
        pis, values = self.actor_critic(embs, scalar_value=scalar_value)
        return jax.tree.map(lambda x: x.squeeze(1) if single else x, (pis, values, all_hstates))


@dataclass(kw_only=True)
class NetworkConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    rnn: StackedRNN = field(default_factory=StackedRNN)
    heads: PredictionHeadConfig = field(default_factory=PredictionHeadConfig)

    def create(self, num_actions, max_value) -> Network:
        return Network(
            encoder=Encoder(num_actions=num_actions, **asdict(self.encoder)),
            rnn=self.rnn,
            actor_critic=ActorCriticHead(
                max_value=max_value, num_actions=num_actions, **asdict(self.heads)
            ),
        )
