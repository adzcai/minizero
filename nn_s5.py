from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
from flax import linen as nn
from flax.typing import Dtype
from jax.nn.initializers import lecun_normal, normal
from jaxtyping import Array, Bool, Complex, Float, Key

from nn import RNNConfig


def make_DPLR_HiPPO(
    hidden_dim: int,
) -> tuple[
    Complex[Array, " hidden_dim"],
    Complex[Array, " hidden_dim"],
    Complex[Array, " hidden_dim"],
    Complex[Array, " hidden_dim hidden_dim"],
    Float[Array, " hidden_dim"],
]:
    """
    Makes components needed for DPLR representation of HiPPO-LegS
    From https://github.com/srush/annotated-s4/blob/main/s4/s4.py
    Note, we will only use the diagonal part
    Returns:
        - eigenvalues Lambda (N)
        - low-rank term P (N)
        - conjugated HiPPO input matrix B (N)
        - eigenvectors V (N x N)
        - HiPPO B pre-conjugation (N)
    """
    # Make -HiPPO
    P = jnp.sqrt(1 + 2 * jnp.arange(hidden_dim))
    A = P[:, jnp.newaxis] * P[jnp.newaxis, :]
    A = jnp.tril(A) - jnp.diag(jnp.arange(hidden_dim))
    A = -A

    # Add in a rank 1 term. Makes it Normal.
    P = jnp.sqrt(jnp.arange(hidden_dim) + 0.5)

    # HiPPO also specifies the B matrix
    B = jnp.sqrt(2 * jnp.arange(hidden_dim) + 1.0)

    S = A + P[:, jnp.newaxis] * P[jnp.newaxis, :]

    S_diag: Float[Array, " hidden_dim"] = jnp.diagonal(S)
    Lambda_real = jnp.mean(S_diag, keepdims=True)

    # Diagonalize S to V \Lambda V^*
    Lambda_imag, V = jnp.linalg.eigh(S * -1j)

    P = V.conj().T @ P
    B_orig = B
    B = V.conj().T @ B
    return Lambda_real + 1j * Lambda_imag, P, B, V, B_orig


class S5SSM(nn.Module):
    Lambda_re_init: Complex[Array, " hidden_dim"]
    """Real part of init diag state matrix."""
    Lambda_im_init: Complex[Array, " hidden_dim"]
    """Imaginary part of init diag state matrix."""
    V: Complex[Array, " hidden_dim hidden_dim"]
    """Eigenvectors for init."""
    Vinv: Complex[Array, " hidden_dim hidden_dim"]
    """Inverse eigenvectors for init."""

    input_dim: int  # "H"
    """Number of input features"""
    hidden_dim: int  # "P"
    """State size (complex)"""
    C_init: str = "lecun_normal"
    """Initialization of C matrix. Options:
    - trunc_standard_normal: sample from truncated standard normal and then multiply by V,
      i.e. C_tilde=CV.
    - lecun_normal: sample from Lecun_normal and then multiply by V.
    - complex_normal: directly sample a complex valued output matrix from standard normal,
      does not multiply by V
    """
    discretization: str = "zoh"
    """Specifies discretization method. Options:
    - zoh: zero-order hold method
    - bilinear: bilinear transform
    """
    dt_min: float = 0.001
    """Minimum value to draw timescale values from when initializing log_step."""
    dt_max: float = 0.1
    """Maximum value to draw timescale values from when initializing log_step."""
    conj_sym: bool = True
    """Whether conjugate symmetry is enforced"""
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

    @partial(
        nn.vmap,
        variable_axes={"params": None},
        split_rngs={"params": False},
        axis_name="batch",
    )
    @nn.compact
    def __call__(  # noqa: C901, PLR0915
        self,
        prev_hstate: Complex[Array, " hidden_dim"],
        inputs: Float[Array, " seq_len input_dim"],
        resets: Bool[Array, " seq_len"] | None = None,
        reset_hstate: Complex[Array, " seq_len hidden_dim"] | None = None,
    ) -> tuple[
        Complex[Array, " seq_len hidden_dim"],
        Float[Array, " seq_len input_dim"],
    ]:
        """Compute S5 layer using parallel scan."""
        # Need to account for case where we actually sample real B and C, and then multiply
        # by the half sized Vinv and possibly V
        full_ssm_size = 2 * self.hidden_dim if self.conj_sym else self.hidden_dim

        # Initialize diagonal state to state matrix Lambda (eigenvalues)
        Lambda_re = self.param("Lambda_re", lambda _rng: self.Lambda_re_init)
        Lambda_im = self.param("Lambda_im", lambda _rng: self.Lambda_im_init)
        if self.clip_eigs:
            Lambda_re = jnp.clip(Lambda_re, None, -1e-4)
        Lambda = Lambda_re + 1j * Lambda_im

        # Initialize input to state (B) matrix
        def _init_VinvB(rng: Key[Array, ""]):
            B = lecun_normal()(rng, (full_ssm_size, self.input_dim))
            VinvB = self.Vinv @ B
            return jnp.stack([VinvB.real, VinvB.imag], axis=-1)

        B = self.param("B", _init_VinvB)
        B_tilde = B[..., 0] + 1j * B[..., 1]

        # Initialize state to output (C) matrix
        if self.C_init == "complex_normal":
            C = self.param(
                "C",
                normal(stddev=0.5**0.5),
                (self.input_dim, 2 * self.hidden_dim if self.bidirectional else self.hidden_dim, 2),
            )
        else:

            def _init_CV(rng: Key[Array, ""]):
                if self.C_init == "trunc_standard_normal":
                    C_init = lecun_normal(batch_axis=0)
                elif self.C_init == "lecun_normal":
                    C_init = lecun_normal()
                else:
                    msg = f"Unknown initialization {self.C_init}"
                    raise ValueError(msg)
                C_ = C_init(rng, (self.input_dim, full_ssm_size, 2))
                C = C_[..., 0] + 1j * C_[..., 1]
                CV = C @ self.V
                return jnp.stack((CV.real, CV.imag), axis=-1)

            if self.bidirectional:
                C1 = self.param("C1", _init_CV)
                C2 = self.param("C2", _init_CV)
                C = jnp.concatenate([C1, C2], axis=-2)
            else:
                C = self.param("C", _init_CV)

        C_tilde = C[..., 0] + 1j * C[..., 1]

        # Initialize feedthrough (D) matrix
        D = self.param("D", normal(stddev=1.0), (self.input_dim,))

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
        Identity = jnp.ones(Lambda.shape[0])
        Delta = self.step_rescale * jnp.exp(log_step)
        if self.discretization == "zoh":
            Lambda_bar = jnp.exp(Lambda * Delta)
            B_bar = (1 / Lambda * (Lambda_bar - Identity))[..., None] * B_tilde
        elif self.discretization == "bilinear":
            BL = 1 / (Identity - (Delta / 2.0) * Lambda)
            Lambda_bar = BL * (Identity + (Delta / 2.0) * Lambda)
            B_bar = (BL * Delta)[..., None] * B_tilde
        else:
            msg = f"Unknown discretization method {self.discretization}"
            raise ValueError(msg)

        if resets is None:
            resets = jnp.zeros(inputs.shape[0], dtype=bool)
        if reset_hstate is None:
            reset_hstate = jnp.zeros_like(prev_hstate)
            reset_hstate = jnp.broadcast_to(reset_hstate, (inputs.shape[0], *prev_hstate.shape))

        Lambda_elements = jnp.broadcast_to(Lambda_bar, (inputs.shape[0], self.hidden_dim))
        Lambda_elements = jnp.concatenate([jnp.ones((1, self.hidden_dim)), Lambda_elements])
        Bu_elements = jnp.einsum("ph,lh->lp", B_bar, inputs)
        Bu_elements = jnp.concatenate([prev_hstate[jnp.newaxis], Bu_elements])
        resets = jnp.concatenate([jnp.zeros(1), resets])

        @jax.vmap
        def _bin_op(q_i: tuple, q_j: tuple):
            A_i, b_i, reset_i = q_i
            A_j, b_j, reset_j = q_j
            return jax.tree.map(
                partial(jnp.where, reset_j),
                q_j,
                (A_j * A_i, A_j * b_i + b_j, reset_i),
            )

        _, hstates, _ = jax.lax.associative_scan(_bin_op, (Lambda_elements, Bu_elements, resets))
        hstates = hstates[1:]

        ys = jnp.einsum("hp,lp->lh", C_tilde, hstates).real
        if self.conj_sym:
            ys *= 2

        # Add feedthrough matrix output Du;
        Du = D * inputs
        return hstates, ys + Du


class SequenceLayer(nn.Module):
    """Nonlinearity and residual around S5 SSM."""

    ssm: S5SSM
    activation: str = "gelu"
    do_norm: bool = True
    prenorm: bool = True
    """Apply prenorm if `True` or postnorm if `False`."""
    do_gtrxl_norm: bool = True
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        prev_hstate: Complex[Array, " batch hidden_dim"],
        xs: Float[Array, " batch seq_len input_dim"],
        dones: Bool[Array, " batch seq_len"] | None = None,
        reset_hstate: Complex[Array, " batch seq_len hidden_dim"] | None = None,
    ) -> tuple[
        Complex[Array, " batch seq_len hidden_dim"],
        Float[Array, " batch seq_len input_dim"],
    ]:
        dtype = {"dtype": self.dtype, "param_dtype": self.param_dtype}
        norm = nn.LayerNorm(**dtype)

        skip = xs
        if self.prenorm and self.do_norm:
            xs = norm(xs)

        hstates, xs = self.ssm(prev_hstate, xs, dones, reset_hstate)

        if self.do_gtrxl_norm:
            xs = norm(xs)  # share statistics

        if self.activation == "full_glu":
            xs = nn.gelu(xs)
            xs = nn.Dense(self.ssm.input_dim, **dtype)(xs) * jax.nn.sigmoid(
                nn.Dense(self.ssm.input_dim, **dtype)(xs),
            )
        elif self.activation == "half_glu1":
            xs = nn.gelu(xs)
            xs = xs * jax.nn.sigmoid(nn.Dense(self.ssm.input_dim, **dtype)(xs))
        elif self.activation == "half_glu2":
            # Only apply GELU to the gate input
            x1 = nn.gelu(xs)
            xs = xs * jax.nn.sigmoid(nn.Dense(self.ssm.input_dim, **dtype)(x1))
        elif self.activation == "gelu":
            xs = nn.gelu(xs)
        else:
            msg = f"Activation: {self.activation} not implemented"
            raise NotImplementedError(msg)

        xs = skip + xs
        if not self.prenorm and self.do_norm:
            xs = norm(xs)
        return hstates, xs


@dataclass
class S5Config(RNNConfig):
    s5_input_dim: int = 256
    s5_blocks: int = 1
    s5_activation: str = "full_glu"
    s5_do_norm: bool = True
    s5_prenorm: bool = True
    s5_do_gtrxl_norm: bool = True

    def __post_init__(self) -> None:
        """Align with GRU since S5 hstate is complex which doubles the effective dimension."""
        self.rnn_hidden_dim //= 2
