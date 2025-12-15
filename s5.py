from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
from distrax import Categorical, MultivariateNormalDiag
from flax import linen as nn
from flax.typing import Dtype
from jax.nn.initializers import lecun_normal, normal, orthogonal
from jaxtyping import Array, Bool, Complex, Float, Shaped

from nn import ActorCritic, ActorCriticInput, Encoder


def log_step_initializer(dt_min=0.001, dt_max=0.1):
    """Initialize the learnable timescale Delta by sampling
    uniformly between dt_min and dt_max.
    Args:
        dt_min (float32): minimum value
        dt_max (float32): maximum value
    Returns:
        init function
    """

    def init(key, shape):
        """Init function
        Args:
            key: jax random key
            shape tuple: desired shape
        Returns:
            sampled log_step (float32)
        """
        return jr.uniform(key, shape) * (jnp.log(dt_max) - jnp.log(dt_min)) + jnp.log(dt_min)

    return init


def init_log_steps(key, input):
    """Initialize an array of learnable timescale parameters
    Args:
        key: jax random key
        input: tuple containing the array shape H and
               dt_min and dt_max
    Returns:
        initialized array of timescales (float32): (H,)
    """
    H, dt_min, dt_max = input
    log_steps = []
    for i in range(H):
        key, skey = jr.split(key)
        log_step = log_step_initializer(dt_min=dt_min, dt_max=dt_max)(skey, shape=(1,))
        log_steps.append(log_step)

    return jnp.stack(log_steps)


def init_VinvB(init_fun, rng, shape, Vinv):
    """Initialize B_tilde=V^{-1}B. First samples B. Then compute V^{-1}B.
    Note we will parameterize this with two different matrices for complex
    numbers.
     Args:
         init_fun:  the initialization function to use, e.g. lecun_normal()
         rng:       jax random key to be used with init function.
         shape (tuple): desired shape  (P,H)
         Vinv: (complex64)     the inverse eigenvectors used for initialization
     Returns:
         B_tilde (complex64) of shape (P,H,2)
    """
    B = init_fun(rng, shape)
    VinvB = Vinv @ B
    VinvB_real = VinvB.real
    VinvB_imag = VinvB.imag
    return jnp.concatenate((VinvB_real[..., None], VinvB_imag[..., None]), axis=-1)


def trunc_standard_normal(key, shape):
    """Sample C with a truncated normal distribution with standard deviation 1.
    Args:
        key: jax random key
        shape (tuple): desired shape, of length 3, (H,P,_)
    Returns:
        sampled C matrix (float32) of shape (H,P,2) (for complex parameterization)
    """
    H, P, _ = shape
    Cs = []
    for i in range(H):
        key, skey = jr.split(key)
        C = lecun_normal()(skey, shape=(1, P, 2))
        Cs.append(C)
    return jnp.array(Cs)[:, 0]


def init_CV(init_fun, rng, shape, V):
    """Initialize C_tilde=CV. First sample C. Then compute CV.
    Note we will parameterize this with two different matrices for complex
    numbers.
     Args:
         init_fun:  the initialization function to use, e.g. lecun_normal()
         rng:       jax random key to be used with init function.
         shape (tuple): desired shape  (H,P)
         V: (complex64)     the eigenvectors used for initialization
     Returns:
         C_tilde (complex64) of shape (H,P,2)
    """
    C_ = init_fun(rng, shape)
    C = C_[..., 0] + 1j * C_[..., 1]
    CV = C @ V
    CV_real = CV.real
    CV_imag = CV.imag
    return jnp.concatenate((CV_real[..., None], CV_imag[..., None]), axis=-1)


# Discretization functions
def discretize_bilinear(Lambda, B_tilde, Delta):
    """Discretize a diagonalized, continuous-time linear SSM
    using bilinear transform method.
    Args:
        Lambda (complex64): diagonal state matrix              (P,)
        B_tilde (complex64): input matrix                      (P, H)
        Delta (float32): discretization step sizes             (P,)
    Returns:
        discretized Lambda_bar (complex64), B_bar (complex64)  (P,), (P,H)
    """
    Identity = jnp.ones(Lambda.shape[0])

    BL = 1 / (Identity - (Delta / 2.0) * Lambda)
    Lambda_bar = BL * (Identity + (Delta / 2.0) * Lambda)
    B_bar = (BL * Delta)[..., None] * B_tilde
    return Lambda_bar, B_bar


def discretize_zoh(Lambda, B_tilde, Delta):
    """Discretize a diagonalized, continuous-time linear SSM
    using zero-order hold method.
    Args:
        Lambda (complex64): diagonal state matrix              (P,)
        B_tilde (complex64): input matrix                      (P, H)
        Delta (float32): discretization step sizes             (P,)
    Returns:
        discretized Lambda_bar (complex64), B_bar (complex64)  (P,), (P,H)
    """
    Identity = jnp.ones(Lambda.shape[0])
    Lambda_bar = jnp.exp(Lambda * Delta)
    B_bar = (1 / Lambda * (Lambda_bar - Identity))[..., None] * B_tilde
    return Lambda_bar, B_bar


# Parallel scan operations
@jax.vmap
def binary_operator(q_i, q_j):
    """Binary operator for parallel scan of linear recurrence. Assumes a diagonal matrix A.
    Args:
        q_i: tuple containing A_i and Bu_i at position i       (P,), (P,)
        q_j: tuple containing A_j and Bu_j at position j       (P,), (P,)
    Returns:
        new element ( A_out, Bu_out )
    """
    A_i, b_i = q_i
    A_j, b_j = q_j
    return A_j * A_i, A_j * b_i + b_j


# Parallel scan operations
@jax.vmap
def binary_operator_reset(q_i, q_j):
    """Binary operator for parallel scan of linear recurrence. Assumes a diagonal matrix A.
    Args:
        q_i: tuple containing A_i and Bu_i at position i       (P,), (P,)
        q_j: tuple containing A_j and Bu_j at position j       (P,), (P,)
    Returns:
        new element ( A_out, Bu_out )
    """
    A_i, b_i, c_i = q_i
    A_j, b_j, c_j = q_j
    return (
        (A_j * A_i) * (1 - c_j) + A_j * c_j,
        (A_j * b_i + b_j) * (1 - c_j) + b_j * c_j,
        c_i * (1 - c_j) + c_j,
    )


def make_HiPPO(ssm_size: int) -> Float[Array, " ssm_full_size"]:
    """Create a HiPPO-LegS matrix.
    From https://github.com/srush/annotated-s4/blob/main/s4/s4.py
    Args:
        N (int32): state size
    Returns:
        N x N HiPPO LegS matrix
    """
    P = jnp.sqrt(1 + 2 * jnp.arange(ssm_size))
    A = P[:, jnp.newaxis] * P[jnp.newaxis, :]
    A = jnp.tril(A) - jnp.diag(jnp.arange(ssm_size))
    return -A


def make_NPLR_HiPPO(
    ssm_size: int,
) -> tuple[
    Float[Array, " ssm_size ssm_size"],
    Float[Array, " ssm_size"],
    Float[Array, " ssm_size"],
]:
    """
    Makes components needed for NPLR representation of HiPPO-LegS
     From https://github.com/srush/annotated-s4/blob/main/s4/s4.py
    Args:
        N (int32): state size
    Returns:
        N x N HiPPO LegS matrix, low-rank factor P, HiPPO input matrix B
    """
    # Make -HiPPO
    hippo = make_HiPPO(ssm_size)

    # Add in a rank 1 term. Makes it Normal.
    P = jnp.sqrt(jnp.arange(ssm_size) + 0.5)

    # HiPPO also specifies the B matrix
    B = jnp.sqrt(2 * jnp.arange(ssm_size) + 1.0)
    return hippo, P, B


def make_DPLR_HiPPO(
    ssm_size: int,
) -> tuple[
    Complex[Array, " ssm_size"],
    Complex[Array, " ssm_size"],
    Complex[Array, " ssm_size"],
    Complex[Array, " ssm_size ssm_size"],
    Float[Array, " ssm_size"],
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
    A, P, B = make_NPLR_HiPPO(ssm_size)

    S = A + P[:, jnp.newaxis] * P[jnp.newaxis, :]

    S_diag: Float[Array, " ssm_size"] = jnp.diagonal(S)
    Lambda_real = jnp.mean(S_diag, keepdims=True)

    # Diagonalize S to V \Lambda V^*
    Lambda_imag, V = jnp.linalg.eigh(S * -1j)

    P = V.conj().T @ P
    B_orig = B
    B = V.conj().T @ B
    return Lambda_real + 1j * Lambda_imag, P, B, V, B_orig


class S5SSM(nn.Module):
    Lambda_re_init: Complex[Array, " ssm_size"]
    """Real part of init diag state matrix."""
    Lambda_im_init: Complex[Array, " ssm_size"]
    """Imaginary part of init diag state matrix."""
    V: Complex[Array, " ssm_size ssm_size"]
    """Eigenvectors for init."""
    Vinv: Complex[Array, " ssm_size ssm_size"]
    """Inverse eigenvectors for init."""

    hidden_dim: int  # "H"
    """Number of input features"""
    ssm_size: int  # "P"
    """State size"""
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
    def __call__(
        self,
        prev_hstate: Float[Array, " ssm_size"],
        inputs: Float[Array, " seq_len hidden_dim"],
        resets: Bool[Array, " seq_len"],
    ) -> tuple[
        Float[Array, " seq_len ssm_size"],
        Float[Array, " seq_len hidden_dim"],
    ]:
        """Compute the LxH output of the S5 SSM given an LxH input sequence using a parallel scan."""

        # Need to account for case where we actually sample real B and C, and then multiply
        # by the half sized Vinv and possibly V
        full_ssm_size = 2 * self.ssm_size if self.conj_sym else self.ssm_size

        # Initialize diagonal state to state matrix Lambda (eigenvalues)
        Lambda_re = self.param("Lambda_re", lambda rng, shape: self.Lambda_re_init, (None,))
        Lambda_im = self.param("Lambda_im", lambda rng, shape: self.Lambda_im_init, (None,))
        if self.clip_eigs:
            Lambda = jnp.clip(Lambda_re, None, -1e-4) + 1j * Lambda_im
        else:
            Lambda = Lambda_re + 1j * Lambda_im

        # Initialize input to state (B) matrix
        B_init = lecun_normal()
        B_shape = (full_ssm_size, self.hidden_dim)
        B = self.param(
            "B",
            lambda rng, shape: init_VinvB(B_init, rng, shape, self.Vinv),
            B_shape,
        )
        B_tilde = B[..., 0] + 1j * B[..., 1]

        # Initialize state to output (C) matrix
        if self.C_init in ["trunc_standard_normal"]:
            C_init = trunc_standard_normal
            C_shape = (self.hidden_dim, full_ssm_size, 2)
        elif self.C_init in ["lecun_normal"]:
            C_init = lecun_normal()
            C_shape = (self.hidden_dim, full_ssm_size, 2)
        elif self.C_init in ["complex_normal"]:
            C_init = normal(stddev=0.5**0.5)
            C_shape = ()  # type checking
        else:
            msg = f"C_init method {self.C_init} not implemented"
            raise NotImplementedError(msg)

        if self.C_init in ["complex_normal"]:
            if self.bidirectional:
                C = self.param("C", C_init, (self.hidden_dim, 2 * self.ssm_size, 2))
                C_tilde = C[..., 0] + 1j * C[..., 1]

            else:
                C = self.param("C", C_init, (self.hidden_dim, self.ssm_size, 2))
                C_tilde = C[..., 0] + 1j * C[..., 1]

        elif self.bidirectional:
            C1 = self.param(
                "C1",
                lambda rng, shape: init_CV(C_init, rng, shape, self.V),
                C_shape,
            )
            C2 = self.param(
                "C2",
                lambda rng, shape: init_CV(C_init, rng, shape, self.V),
                C_shape,
            )

            C1 = C1[..., 0] + 1j * C1[..., 1]
            C2 = C2[..., 0] + 1j * C2[..., 1]
            C_tilde = jnp.concatenate((C1, C2), axis=-1)

        else:
            C = self.param(
                "C",
                lambda rng, shape: init_CV(C_init, rng, shape, self.V),
                C_shape,
            )

            C_tilde = C[..., 0] + 1j * C[..., 1]

        # Initialize feedthrough (D) matrix
        D = self.param("D", normal(stddev=1.0), (self.hidden_dim,))

        # Initialize learnable discretization timescale value
        log_step = self.param(
            "log_step",
            init_log_steps,
            (self.ssm_size, self.dt_min, self.dt_max),
        )
        step = self.step_rescale * jnp.exp(log_step[:, 0])

        # Discretize
        if self.discretization in ["zoh"]:
            Lambda_bar, B_bar = discretize_zoh(Lambda, B_tilde, step)
        elif self.discretization in ["bilinear"]:
            Lambda_bar, B_bar = discretize_bilinear(Lambda, B_tilde, step)
        else:
            msg = f"Discretization method {self.discretization} not implemented"
            raise NotImplementedError(msg)

        Lambda_elements = jnp.broadcast_to(Lambda_bar, (inputs.shape[0], Lambda_bar.shape[0]))
        Lambda_elements = jnp.concatenate([jnp.ones((1, Lambda_bar.shape[0])), Lambda_elements])
        Bu_elements = jnp.einsum("ph,lh->lp", B_bar, inputs)
        Bu_elements = jnp.concatenate([prev_hstate[jnp.newaxis], Bu_elements])

        if resets is None:
            _, xs = jax.lax.associative_scan(binary_operator, (Lambda_elements, Bu_elements))
        else:
            resets = jnp.concatenate([jnp.zeros(1), resets])
            _, xs, _ = jax.lax.associative_scan(
                binary_operator_reset,
                (Lambda_elements, Bu_elements, resets),
            )
        xs = xs[1:]

        ys = jnp.einsum("hp,lp->lh", C_tilde, xs).real
        if self.conj_sym:
            ys *= 2

        # Add feedthrough matrix output Du;
        Du = D * inputs
        return xs, ys + Du


class SequenceLayer(nn.Module):
    ssm: S5SSM
    activation: str = "gelu"
    do_norm: bool = True
    prenorm: bool = True
    """Apply prenorm if `True` or postnorm if `False`."""
    do_gtrxl_norm: bool = True

    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " batch ssm_size"],
        xs: Float[Array, " batch seq_len hidden_dim"],
        dones: Bool[Array, " batch seq_len"],
    ) -> tuple[
        Float[Array, " batch seq_len hidden_dim"],
        Float[Array, " batch"],
    ]:
        skip = xs
        if self.prenorm and self.do_norm:
            xs = nn.LayerNorm()(xs)

        hstates, xs = self.ssm(prev_hstate, xs, dones)

        if self.do_gtrxl_norm:
            xs = nn.LayerNorm()(xs)

        if self.activation == "full_glu":
            xs = nn.gelu(xs)
            xs = nn.Dense(self.ssm.hidden_dim)(xs) * jax.nn.sigmoid(
                nn.Dense(self.ssm.hidden_dim)(xs),
            )
        elif self.activation == "half_glu1":
            xs = nn.gelu(xs)
            xs = xs * jax.nn.sigmoid(nn.Dense(self.ssm.hidden_dim)(xs))
        elif self.activation == "half_glu2":
            # Only apply GELU to the gate input
            x1 = nn.gelu(xs)
            xs = xs * jax.nn.sigmoid(nn.Dense(self.ssm.hidden_dim)(x1))
        elif self.activation == "gelu":
            xs = nn.gelu(xs)
        else:
            msg = f"Activation: {self.activation} not implemented"
            raise NotImplementedError(msg)

        xs = skip + xs
        if not self.prenorm and self.do_norm:
            xs = nn.LayerNorm()(xs)
        return hstates, xs


class StackedEncoderModel(nn.Module):
    ssm: S5SSM
    num_layers: int
    activation: str = "gelu"
    do_norm: bool = True
    prenorm: bool = True
    do_gtrxl_norm: bool = True

    @nn.compact
    def __call__(
        self,
        prev_hstate: Float[Array, " batch num_layers ssm_size"],
        inputs: Float[Array, " batch seq_len hidden_dim"],
        dones: Bool[Array, " batch seq_len"],
    ) -> tuple[
        Float[Array, " batch seq_len num_layers ssm_size"],
        Float[Array, " batch seq_len hidden_dim"],
    ]:
        all_hstates = []
        for layer in range(self.num_layers):
            hstates, inputs = SequenceLayer(
                ssm=self.ssm,
                activation=self.activation,
                do_norm=self.do_norm,
                prenorm=self.prenorm,
                do_gtrxl_norm=self.do_gtrxl_norm,
            )(
                prev_hstate[:, layer],
                inputs,
                dones,
            )
            all_hstates.append(hstates)
        return jnp.stack(all_hstates, axis=2), inputs


class ActorCriticS5(nn.Module):
    encoder: Encoder
    ssm: Shaped[S5SSM, " batch"]
    actor_critic: ActorCritic
    num_layers: int
    activation: str
    do_norm: bool
    prenorm: bool
    do_gtrxl_norm: bool
    no_reset: bool
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        inputs: Shaped[ActorCriticInput, " batch seq_len"],
        prev_hstate: Float[Array, " batch num_layers ssm_size"],
        *,
        scalar_value: bool = True,
    ) -> tuple[
        Shaped[MultivariateNormalDiag | Categorical, " batch seq_len"],
        Shaped[Array | Categorical, " batch seq_len"],
        Float[Array, " batch num_layers ssm_size"],
    ]:
        dones = jnp.zeros_like(inputs["done"]) if self.no_reset else inputs["done"]
        activation_fn = getattr(nn, self.actor_critic.activation)

        # core networks
        embs = nn.Sequential(
            [
                self.encoder,
                nn.Dense(self.ssm.hidden_dim, kernel_init=orthogonal(jnp.sqrt(2))),
                activation_fn,
            ],
        )(inputs)
        all_hstates, embs = StackedEncoderModel(
            ssm=self.ssm,
            num_layers=self.num_layers,
            activation=self.activation,
            do_norm=self.do_norm,
            prenorm=self.prenorm,
            do_gtrxl_norm=self.do_gtrxl_norm,
        )(
            prev_hstate,
            embs,
            dones,
        )
        pi, values = self.actor_critic(embs, scalar_value=scalar_value)
        return pi, values, all_hstates

    def initialize_carry(self, batch_size: int) -> Float[Array, " batch num_layers ssm_size"]:
        return jnp.zeros((batch_size, self.num_layers, self.ssm.ssm_size), dtype=jnp.complex64)
