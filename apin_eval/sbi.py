"""First-class SBI (simulator-only, likelihood-free) & Amortized (tractable likelihood) arenas for apin v3.

Cleanly separates:
- **`sbi` arena** (`access="simulator"`, `has_log_density == False`):
  Strictly likelihood-free `sbibm`-grade stochastic simulators (`two_moons`, `slcp`,
  `bernoulli_glm`, `stochastic_sir`) + legacy summary/AR(1) simulators.
  Exposes ONLY `sample_prior` and `simulate(theta, rng)` — never `make_oracle` / `log_density`.
- **`amortized` arena** (`access="blackbox"` / `"whitebox"`, `has_log_density == True`):
  Tractable-likelihood generative families evaluated across repeated $K$ observations
  (`amortized_linear_4d`, `amortized_harmonic_3d`).

Shared evaluation engine for both arenas:
- Two-phase metered lifecycle:
  * `train(family, train_budget, rng) -> FrozenArtifact` with verifier-controlled RNG
    and explicit `artifact_provenance` (`"trained_under_meter"` vs `"inference_with_supplied_artifact"`).
  * `infer(artifact, family, y_obs, oracle, infer_budget, rng)` on fresh verifier-generated
    `(theta*, y*)` draws.
- Strictly proper scoring rules paired on identical `(theta*, y*)` draws:
  * Exact weighted Energy Score (lower is better, particle-duplication & weight-split invariant).
  * Held-out `log q(theta* | y_obs)` when a normalized density is provided.
- Paper 12 local strata (`bulk` vs `tail_rare`) Energy Score & coverage diagnostics (likelihood-free safe).
- Diagnostics ONLY (never a pass/fail gate): Modrak Global SBC + empirical 50% & 90% central coverage.
- Total all-in wall time `T_train + K * T_infer` at fixed `K in {1, 10, 100, 1000}` and fixed `N_sim`.
- Head-to-head methods + mandatory prior-only negative control.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import kstest

from .contracts import AccessContract, TaskContract, WorkloadSpec
from .metrics import normalize_weights, weighted_quantile
from .sbi_contracts import enforce_capability_output, method_capability

ArtifactProvenance = Literal["trained_under_meter", "inference_with_supplied_artifact"]
DEFAULT_K_GRID: tuple[int, ...] = (1, 10, 100, 1000)


# ---------------------------------------------------------------------------
# Strictly proper scoring rules: weighted Energy Score & held-out log q
# ---------------------------------------------------------------------------


def weighted_energy_score(
    draws: np.ndarray,
    theta_true: np.ndarray,
    log_weights: np.ndarray | None = None,
) -> float:
    """Exact weighted Energy Score ES(P, theta*) for empirical measure P = sum_i w_i delta_{x_i}.

    ES(P, theta*) = sum_i w_i ||x_i - theta*||_2 - 0.5 * sum_{i,j} w_i w_j ||x_i - x_j||_2.

    Strictly proper (Gneiting & Raftery 2007, beta=1), lower is better, and mathematically
    invariant to duplicating particles and splitting their weights.
    """
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(theta_true, dtype=np.float64).reshape(1, -1)
    if x.ndim != 2 or x.shape[0] < 1 or not np.all(np.isfinite(x)):
        raise ValueError("draws must be a finite 2D array with >= 1 row")
    if y.shape[1] != x.shape[1] or not np.all(np.isfinite(y)):
        raise ValueError(f"theta_true must be finite with dim={x.shape[1]}")

    w = normalize_weights(x.shape[0], log_weights)
    d_true = np.linalg.norm(x - y, axis=1)
    term1 = float(np.dot(w, d_true))

    d_pair = cdist(x, x, metric="euclidean")
    term2 = 0.5 * float(w @ (d_pair @ w))
    return float(term1 - term2)


# ---------------------------------------------------------------------------
# Generative family contracts (log_p-enabled amortized & simulator-only SBI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationOracle:
    """Metered log-density + gradient oracle for a single observation y_obs."""

    dim: int
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    log_joint: Callable[[np.ndarray], np.ndarray]
    gradient_batch: Callable[[np.ndarray], np.ndarray] | None = None

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return self.logp_grad(np.asarray(theta, dtype=np.float64))


@dataclass(frozen=True)
class GenerativeFamily:
    """Generative family `(p(theta), simulate(theta -> y), optional oracle_for_y)`."""

    family_id: str
    theta_dim: int
    obs_dim: int
    access: AccessContract
    sample_prior: Callable[[int, np.random.Generator], np.ndarray]
    simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray]
    prior_log_density: Callable[[np.ndarray], float] | None = None
    make_oracle: Callable[[np.ndarray], ObservationOracle] | None = None
    likelihood_log_density: Callable[[np.ndarray, np.ndarray], float] | None = None
    prior_full_support: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if self.access == "simulator" and self.make_oracle is not None:
            raise ValueError("simulator-only family must not expose make_oracle / log_density")
        if self.access != "simulator" and self.make_oracle is None:
            raise ValueError("log_p-enabled family must provide make_oracle")

    @property
    def has_log_density(self) -> bool:
        return self.make_oracle is not None

    @property
    def arena(self) -> Literal["sbi", "amortized"]:
        return "sbi" if self.access == "simulator" else "amortized"

    def task_contract(self, k: int) -> TaskContract:
        return TaskContract(output="distribution", access=self.access, workload=WorkloadSpec.repeated(k))


# ---------------------------------------------------------------------------
# Tractable-likelihood Amortized families (`arena = "amortized"`)
# ---------------------------------------------------------------------------


def make_amortized_gaussian_linear_family(seed: int = 301) -> GenerativeFamily:
    """log_p-enabled 4D Gaussian linear regression family with informative observations."""
    rng_design = np.random.default_rng(seed)
    theta_dim = 4
    obs_dim = 20
    X = rng_design.normal(0.0, 1.0, size=(obs_dim, theta_dim))
    sigma = 0.45
    inv_s2 = 1.0 / (sigma * sigma)
    c_prior = -0.5 * theta_dim * math.log(2.0 * math.pi)
    c_lik = -0.5 * obs_dim * math.log(2.0 * math.pi * sigma * sigma)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(n, theta_dim))

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim == 1:
            return X @ th + rng.normal(0.0, sigma, size=obs_dim)
        return th @ X.T + rng.normal(0.0, sigma, size=(th.shape[0], obs_dim))

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        return float(c_prior - 0.5 * np.dot(th, th))

    def make_oracle(y_obs: np.ndarray) -> ObservationOracle:
        y = np.asarray(y_obs, dtype=np.float64)

        def logp_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            resid = y - X @ th
            lp = c_prior + c_lik - 0.5 * float(np.dot(th, th)) - 0.5 * inv_s2 * float(np.dot(resid, resid))
            g = -th + inv_s2 * (X.T @ resid)
            return float(lp), g

        def log_joint(ths: np.ndarray) -> np.ndarray:
            arr = np.asarray(ths, dtype=np.float64)
            resid = y[None, :] - arr @ X.T
            return c_prior + c_lik - 0.5 * np.sum(arr * arr, axis=1) - 0.5 * inv_s2 * np.sum(resid * resid, axis=1)

        return ObservationOracle(dim=theta_dim, logp_grad=logp_grad, log_joint=log_joint)

    def likelihood_log_density(theta: np.ndarray, y_obs: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        resid = np.asarray(y_obs, dtype=np.float64) - X @ th
        return float(c_lik - 0.5 * inv_s2 * float(np.dot(resid, resid)))

    return GenerativeFamily(
        family_id="amortized_linear_4d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="blackbox",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=make_oracle,
        likelihood_log_density=likelihood_log_density,
        prior_full_support=True,
        description="4D Gaussian linear regression with 20 informative observations (log_p enabled).",
    )


def make_amortized_nonlinear_harmonic_family() -> GenerativeFamily:
    """log_p-enabled 3D nonlinear harmonic regression with quadratic coupling."""
    theta_dim = 3
    obs_dim = 24
    t_grid = np.linspace(0.0, 2.0 * math.pi, obs_dim, endpoint=False)
    sin_t = np.sin(t_grid)
    cos_t = np.cos(t_grid)
    sigma = 0.35
    inv_s2 = 1.0 / (sigma * sigma)
    c_prior = -0.5 * theta_dim * math.log(2.0 * math.pi)
    c_lik = -0.5 * obs_dim * math.log(2.0 * math.pi * sigma * sigma)

    def _mean(th: np.ndarray) -> np.ndarray:
        if th.ndim == 1:
            return th[0] + th[1] * sin_t + th[2] * cos_t + 0.15 * (th[0] * th[0])
        return (
            th[:, 0:1]
            + th[:, 1:2] * sin_t[None, :]
            + th[:, 2:3] * cos_t[None, :]
            + 0.15 * (th[:, 0:1] ** 2)
        )

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(n, theta_dim))

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        mu = _mean(th)
        return mu + rng.normal(0.0, sigma, size=mu.shape)

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        return float(c_prior - 0.5 * np.dot(th, th))

    def make_oracle(y_obs: np.ndarray) -> ObservationOracle:
        y = np.asarray(y_obs, dtype=np.float64)

        def logp_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            mu = _mean(th)
            resid = y - mu
            lp = c_prior + c_lik - 0.5 * float(np.dot(th, th)) - 0.5 * inv_s2 * float(np.dot(resid, resid))
            g = np.empty(theta_dim, dtype=np.float64)
            g[0] = -th[0] + inv_s2 * float(np.sum(resid) * (1.0 + 0.30 * th[0]))
            g[1] = -th[1] + inv_s2 * float(np.dot(resid, sin_t))
            g[2] = -th[2] + inv_s2 * float(np.dot(resid, cos_t))
            return float(lp), g

        def log_joint(ths: np.ndarray) -> np.ndarray:
            arr = np.asarray(ths, dtype=np.float64)
            resid = y[None, :] - _mean(arr)
            return c_prior + c_lik - 0.5 * np.sum(arr * arr, axis=1) - 0.5 * inv_s2 * np.sum(resid * resid, axis=1)

        return ObservationOracle(dim=theta_dim, logp_grad=logp_grad, log_joint=log_joint)

    def likelihood_log_density(theta: np.ndarray, y_obs: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        resid = np.asarray(y_obs, dtype=np.float64) - _mean(th)
        return float(c_lik - 0.5 * inv_s2 * float(np.dot(resid, resid)))

    return GenerativeFamily(
        family_id="amortized_harmonic_3d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="blackbox",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=make_oracle,
        likelihood_log_density=likelihood_log_density,
        prior_full_support=True,
        description="3D nonlinear harmonic model with 24 informative observations (log_p enabled).",
    )


# ---------------------------------------------------------------------------
# sbibm-Grade Simulator-Only SBI Families (`arena = "sbi"`, NO log_density!)
# ---------------------------------------------------------------------------


def make_two_moons_family() -> GenerativeFamily:
    """`sbibm` Two Moons 2D crescent bimodal simulator (Greenberg et al. 2019; Lueckmann et al. 2021).

    Strictly likelihood-free (`access="simulator"`, `make_oracle=None`).
    Prior: Uniform([-1, 1]^2). Observation: 2D shifted crescent.
    """
    theta_dim = 2
    obs_dim = 2
    log_prior_const = -theta_dim * math.log(2.0)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1.0, 1.0, size=(n, theta_dim))

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, theta_dim) if single else th
        n = arr.shape[0]
        a = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=n)
        r = rng.normal(0.1, 0.01, size=n)
        p0 = r * np.cos(a) + 0.25
        p1 = r * np.sin(a)
        x0 = p0 - np.abs(arr[:, 0] + arr[:, 1]) * inv_sqrt2
        x1 = p1 + (-arr[:, 0] + arr[:, 1]) * inv_sqrt2
        out = np.column_stack([x0, x1])
        return out[0] if single else out

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        if np.all((th >= -1.0) & (th <= 1.0)):
            return float(log_prior_const)
        return -1e9

    return GenerativeFamily(
        family_id="two_moons",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="sbibm Two Moons: 2D crescent bimodal posterior simulator (strictly likelihood-free).",
    )


def make_slcp_family() -> GenerativeFamily:
    """`sbibm` SLCP (Simple Likelihood Complex Posterior, Papamakarios et al. 2019).

    Strictly likelihood-free (`access="simulator"`, `make_oracle=None`).
    Prior: Uniform([-3, 3]^5). Observation: 4 i.i.d. 2D draws -> 8D vector with 4-mode symmetry.
    """
    theta_dim = 5
    obs_dim = 8
    log_prior_const = -theta_dim * math.log(6.0)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-3.0, 3.0, size=(n, theta_dim))

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, theta_dim) if single else th
        n = arr.shape[0]
        m0 = arr[:, 0:1]
        m1 = arr[:, 1:2]
        s1 = (arr[:, 2] * arr[:, 2] + 1e-4)[:, None]
        s2 = (arr[:, 3] * arr[:, 3] + 1e-4)[:, None]
        rho = np.tanh(arr[:, 4])[:, None]
        eps = rng.normal(0.0, 1.0, size=(n, 4, 2))
        z0 = m0 + s1 * eps[:, :, 0]
        z1 = m1 + (rho * s2) * eps[:, :, 0] + (s2 * np.sqrt(np.maximum(1.0 - rho * rho, 1e-8))) * eps[:, :, 1]
        out = np.empty((n, obs_dim), dtype=np.float64)
        out[:, 0::2] = z0
        out[:, 1::2] = z1
        return out[0] if single else out

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        if np.all((th >= -3.0) & (th <= 3.0)):
            return float(log_prior_const)
        return -1e9

    return GenerativeFamily(
        family_id="slcp",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="sbibm SLCP: 5D parameters -> 8D observations with 4-mode posterior symmetry (likelihood-free).",
    )


def make_bernoulli_glm_family(seed: int = 411) -> GenerativeFamily:
    """`sbibm` Bernoulli GLM simulator (`theta_dim=10, obs_dim=10`, Lueckmann et al. 2021).

    Strictly likelihood-free (`access="simulator"`, `make_oracle=None`).
    Prior: intercept N(0, 2^2) + 9D smooth temporal filter prior.
    Observation: 10D sufficient statistics from T=100 Bernoulli trials.
    """
    theta_dim = 10
    obs_dim = 10
    n_trials = 100
    rng_design = np.random.default_rng(seed)
    X = rng_design.normal(0.0, 1.0, size=(n_trials, theta_dim - 1))

    # Smooth temporal precision for filter weights theta[1:10]
    m = theta_dim - 1
    F = np.eye(m, dtype=np.float64)
    for i in range(1, m):
        F[i, i - 1] = -1.0
    Q_filter = F.T @ F + 0.25 * np.eye(m, dtype=np.float64)
    cov_filter = np.linalg.inv(Q_filter)

    prior_cov = np.zeros((theta_dim, theta_dim), dtype=np.float64)
    prior_cov[0, 0] = 4.0
    prior_cov[1:, 1:] = cov_filter
    prior_chol = np.linalg.cholesky(prior_cov)
    prior_log_det = 2.0 * float(np.sum(np.log(np.diag(prior_chol))))
    c_prior = -0.5 * (theta_dim * math.log(2.0 * math.pi) + prior_log_det)
    inv_sqrt_t = 1.0 / math.sqrt(float(n_trials))

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal((n, theta_dim)) @ prior_chol.T

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, theta_dim) if single else th
        eta = arr[:, 0:1] + arr[:, 1:] @ X.T
        prob = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        spikes = (rng.random(prob.shape) < prob).astype(np.float64)
        s0 = np.sum(spikes, axis=1, keepdims=True) * inv_sqrt_t
        s_filter = ((spikes - 0.5) @ X) * inv_sqrt_t
        out = np.hstack([s0, s_filter])
        return out[0] if single else out

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        sol = np.linalg.solve(prior_chol, th)
        return float(c_prior - 0.5 * float(np.dot(sol, sol)))

    return GenerativeFamily(
        family_id="bernoulli_glm",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="sbibm Bernoulli GLM: 10D intercept+filter parameters -> 10D trial sufficient statistics (likelihood-free).",
    )


def make_stochastic_sir_family() -> GenerativeFamily:
    """`sbibm`-grade Stochastic SIR epidemic simulator (`theta_dim=2, obs_dim=10`).

    Strictly likelihood-free (`access="simulator"`, `make_oracle=None`).
    Parameters: infection & recovery rates `(beta, gamma)` with LogNormal priors.
    Simulator: vectorized tau-leaping stochastic compartmental epidemic over 160 days,
    emitting 10 noisy Binomial prevalence observations across the epidemic curve.
    """
    theta_dim = 2
    obs_dim = 10
    pop_n = 1000
    i0 = 10
    s0 = pop_n - i0
    n_steps = 160
    obs_steps = set(range(16, n_steps + 1, 16))  # 10 evenly spaced time points
    mu_log = np.array([math.log(0.4), math.log(0.125)], dtype=np.float64)
    sd_log = np.array([0.5, 0.2], dtype=np.float64)
    c_lognorm = -0.5 * theta_dim * math.log(2.0 * math.pi) - float(np.sum(np.log(sd_log)))

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.exp(mu_log[None, :] + rng.standard_normal((n, theta_dim)) * sd_log[None, :])

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, theta_dim) if single else th
        n = arr.shape[0]
        beta = np.clip(arr[:, 0], 1e-4, 10.0)
        gamma = np.clip(arr[:, 1], 1e-4, 5.0)

        S = np.full(n, s0, dtype=np.int64)
        I = np.full(n, i0, dtype=np.int64)
        out = np.empty((n, obs_dim), dtype=np.float64)
        col = 0
        inv_n = 1.0 / float(pop_n)

        for step in range(1, n_steps + 1):
            lam_inf = np.clip(beta * S * I * inv_n, 0.0, 1e6)
            lam_rec = np.clip(gamma * I, 0.0, 1e6)
            d_inf = np.minimum(S, rng.poisson(lam_inf))
            d_rec = np.minimum(I, rng.poisson(lam_rec))
            S = S - d_inf
            I = I + d_inf - d_rec
            if step in obs_steps:
                prev = np.clip(I * inv_n, 0.0, 1.0)
                out[:, col] = rng.binomial(pop_n, prev) * inv_n
                col += 1

        return out[0] if single else out

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        if np.any(th <= 0.0):
            return -1e9
        log_th = np.log(th)
        z = (log_th - mu_log) / sd_log
        return float(c_lognorm - float(np.sum(log_th)) - 0.5 * float(np.dot(z, z)))

    return GenerativeFamily(
        family_id="stochastic_sir",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="sbibm Stochastic SIR: 2D (beta, gamma) -> 10D noisy tau-leaping epidemic prevalence curve (likelihood-free).",
    )


def make_sbi_nonlinear_summary_family(seed: int = 307) -> GenerativeFamily:
    """Simulator-only 3D SBI family outputting summary statistics (NO log_density)."""
    rng_a = np.random.default_rng(seed)
    theta_dim = 3
    obs_dim = 6
    A = rng_a.normal(0.0, 0.9, size=(3, theta_dim)) + np.eye(theta_dim)
    c_prior = -0.5 * theta_dim * math.log(2.0 * math.pi)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(n, theta_dim))

    def _sim_one(th: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        loc = A @ th + 0.15 * np.tanh(th)
        scale = 0.25 + 0.15 * np.exp(0.35 * np.clip(th, -3.0, 3.0))
        u = loc[None, :] + rng.normal(0.0, 1.0, size=(16, 3)) * scale[None, :]
        return np.concatenate([np.mean(u, axis=0), np.log(np.std(u, axis=0) + 1e-4)])

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim == 1:
            return _sim_one(th, rng)
        return np.vstack([_sim_one(th[i], rng) for i in range(th.shape[0])])

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        return float(c_prior - 0.5 * np.dot(th, th))

    return GenerativeFamily(
        family_id="sbi_nonlinear_summary_3d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="3D simulator-only SBI family with heteroscedastic nonlinear summary statistics.",
    )


def make_sbi_ar1_trajectory_family() -> GenerativeFamily:
    """Simulator-only 2D AR(1) stochastic-volatility trajectory SBI family (NO log_density)."""
    theta_dim = 2
    obs_dim = 5
    prior_sd = 0.8
    c_prior = -0.5 * theta_dim * math.log(2.0 * math.pi * prior_sd * prior_sd)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, prior_sd, size=(n, theta_dim))

    def _sim_one(th: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mu = float(th[0])
        sigma = math.exp(float(np.clip(th[1], -2.5, 2.5)))
        n_steps = 40
        z = np.empty(n_steps, dtype=np.float64)
        z[0] = mu + rng.normal(0.0, sigma)
        eps = rng.normal(0.0, sigma, size=n_steps)
        for t in range(1, n_steps):
            z[t] = 0.55 * z[t - 1] + 0.45 * mu + eps[t]
        sd_z = float(np.std(z))
        return np.array(
            [
                float(np.mean(z)),
                math.log(sd_z + 1e-4),
                float(np.quantile(z, 0.10)),
                float(np.quantile(z, 0.90)),
                float(np.mean(np.abs(np.diff(z)))),
            ],
            dtype=np.float64,
        )

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim == 1:
            return _sim_one(th, rng)
        return np.vstack([_sim_one(th[i], rng) for i in range(th.shape[0])])

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        return float(c_prior - 0.5 * np.dot(th, th) / (prior_sd * prior_sd))

    return GenerativeFamily(
        family_id="sbi_ar1_trajectory_2d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="2D simulator-only AR(1) trajectory SBI family (drift & log-scale).",
    )


def build_sbi_families(*, include_legacy: bool = False) -> tuple[GenerativeFamily, ...]:
    """Return the first-class `sbi` arena panel (4 `sbibm`-grade stochastic simulators)."""
    core = (
        make_two_moons_family(),
        make_slcp_family(),
        make_bernoulli_glm_family(),
        make_stochastic_sir_family(),
    )
    if include_legacy:
        return core + (make_sbi_nonlinear_summary_family(), make_sbi_ar1_trajectory_family())
    return core


def build_amortized_families() -> tuple[GenerativeFamily, ...]:
    """Return the first-class `amortized` arena panel (tractable-likelihood repeated-K families)."""
    return (
        make_amortized_gaussian_linear_family(),
        make_amortized_nonlinear_harmonic_family(),
    )


# ---------------------------------------------------------------------------
# Two-phase lifecycle: train -> FrozenArtifact -> infer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenArtifact:
    """Frozen inference artifact produced by metered training or supplied externally."""

    method_id: str
    family_id: str
    provenance: ArtifactProvenance
    train_wall_seconds: float | None
    train_simulations: int
    payload: Any = None


@dataclass(frozen=True)
class RepeatedInferenceOutput:
    """Posterior output for a single observation y_obs."""

    draws: np.ndarray | None = None
    log_weights: np.ndarray | None = None
    log_q_fn: Callable[[np.ndarray], float] | None = None
    refused: bool = False
    refusal_reason: str | None = None
    log_q_batch: Callable[[np.ndarray], np.ndarray] | None = None
    ood_score: float | None = None


class RepeatedMethod(Protocol):
    method_id: str

    def train(
        self,
        family: GenerativeFamily,
        train_budget: int,
        rng: np.random.Generator,
    ) -> tuple[Any, int]:
        """Return (frozen_payload, n_simulations_used). Per-dataset solvers return (None, 0)."""
        ...

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        ...


def meter_training(
    method_cls: type[RepeatedMethod],
    family: GenerativeFamily,
    *,
    train_budget: int,
    seed: int,
) -> tuple[RepeatedMethod, FrozenArtifact]:
    """Construct a fresh method from a verifier-instantiated class and meter training."""
    if not isinstance(method_cls, type):
        raise TypeError(
            "meter_training requires a concrete RepeatedMethod class (not an instance or closure) "
            "so the verifier controls initial state; use wrap_supplied_artifact for caller-provided state"
        )
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    method = method_cls()
    payload, n_sims = method.train(family, train_budget, rng)
    wall = time.perf_counter() - t0
    artifact = FrozenArtifact(
        method_id=method.method_id,
        family_id=family.family_id,
        provenance="trained_under_meter",
        train_wall_seconds=float(wall),
        train_simulations=int(n_sims),
        payload=payload,
    )
    return method, artifact


def wrap_supplied_artifact(
    method_id: str,
    family_id: str,
    payload: Any,
) -> FrozenArtifact:
    """Wrap caller-provided state as `inference_with_supplied_artifact` (cannot claim T_train=0)."""
    return FrozenArtifact(
        method_id=method_id,
        family_id=family_id,
        provenance="inference_with_supplied_artifact",
        train_wall_seconds=None,
        train_simulations=0,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# Concrete methods: Prior-only negative control, Per-dataset solver, Amortized NPE
# ---------------------------------------------------------------------------


class PriorOnlyNegativeControl:
    """Mandatory negative control: ignores y_obs completely and draws from the prior."""

    method_id = "prior_only_control"
    capability = "normalized_posterior"

    def train(
        self,
        family: GenerativeFamily,
        train_budget: int,
        rng: np.random.Generator,
    ) -> tuple[Any, int]:
        return None, 0

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        n_draws = max(64, min(infer_budget, 256))
        draws = family.sample_prior(n_draws, rng)
        return RepeatedInferenceOutput(
            draws=draws,
            log_weights=None,
            log_q_fn=family.prior_log_density,
        )


def _mvn_logpdf_chol(theta: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> float:
    d = mean.size
    diff = np.asarray(theta, dtype=np.float64) - mean
    sol = np.linalg.solve(chol, diff)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + float(np.dot(sol, sol)))


class PerDatasetSolver:
    """Ordinary per-dataset solver (T_train = 0).

    - On `amortized` (`log_p`-enabled) families: Laplace approximation + defensive importance weighting.
    - On `sbi` (`simulator`-only) families: local-linear regression ABC per observation.
    """

    method_id = "per_dataset_solver"
    capability = "posterior_sampler"

    def train(
        self,
        family: GenerativeFamily,
        train_budget: int,
        rng: np.random.Generator,
    ) -> tuple[Any, int]:
        return None, 0

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        n_draws = max(64, min(infer_budget, 256))
        if oracle is not None:
            return self._infer_laplace_is(oracle, n_draws, rng)
        return self._infer_abc_regression(family, y_obs, n_draws, rng)

    def _infer_laplace_is(
        self,
        oracle: ObservationOracle,
        n_draws: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        d = oracle.dim

        def neg_lp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            lp, g = oracle.log_density_gradient(x)
            if not (math.isfinite(lp) and np.all(np.isfinite(g))):
                return 1e30, np.zeros(d, dtype=np.float64)
            return -lp, -g

        res = minimize(neg_lp_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 60})
        mode = np.asarray(res.x, dtype=np.float64)

        eps = 1e-4
        neg_hess = np.zeros((d, d), dtype=np.float64)
        for j in range(d):
            ej = np.zeros(d, dtype=np.float64)
            ej[j] = eps
            _, gp = oracle.log_density_gradient(mode + ej)
            _, gm = oracle.log_density_gradient(mode - ej)
            neg_hess[:, j] = -(gp - gm) / (2.0 * eps)
        neg_hess = 0.5 * (neg_hess + neg_hess.T)
        eigvals, eigvecs = np.linalg.eigh(neg_hess)
        eigvals = np.maximum(eigvals, 1e-4)
        cov = (eigvecs * (1.0 / eigvals)) @ eigvecs.T + 1e-6 * np.eye(d)
        chol = np.linalg.cholesky(cov)

        prop_chol = chol * 1.15
        draws = mode[None, :] + rng.standard_normal((n_draws, d)) @ prop_chol.T
        lps = oracle.log_joint(draws)
        diff = draws - mode[None, :]
        sol = np.linalg.solve(prop_chol, diff.T)
        log_det_p = 2.0 * float(np.sum(np.log(np.diag(prop_chol))))
        log_q = -0.5 * (d * math.log(2.0 * math.pi) + log_det_p + np.sum(sol * sol, axis=0))
        log_w = lps - log_q

        return RepeatedInferenceOutput(
            draws=draws,
            log_weights=log_w,
            log_q_fn=None,
        )

    def _infer_abc_regression(
        self,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        n_draws: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        n_sim = max(600, n_draws * 3)
        thetas = family.sample_prior(n_sim, rng)
        ys = family.simulate(thetas, rng)
        y_scale = np.std(ys, axis=0) + 1e-4
        dists = np.linalg.norm((ys - y_obs[None, :]) / y_scale[None, :], axis=1)
        k_keep = max(48, min(n_draws, n_sim // 5))
        idx = np.argpartition(dists, k_keep)[:k_keep]
        th_acc = thetas[idx]
        y_acc = ys[idx]
        d_acc = dists[idx]
        bw = float(np.max(d_acc)) + 1e-8
        u = d_acc / bw
        kw = np.maximum(1.0 - u * u, 1e-6)
        kw /= np.sum(kw)

        dy = (y_acc - y_obs[None, :]) / y_scale[None, :]
        X_reg = np.column_stack([np.ones(k_keep), dy])
        W = kw[:, None]
        reg = 1e-3 * np.eye(X_reg.shape[1])
        reg[0, 0] = 0.0
        beta = np.linalg.solve((X_reg * W).T @ X_reg + reg, (X_reg * W).T @ th_acc)
        adj_draws = th_acc - dy @ beta[1:]

        return RepeatedInferenceOutput(
            draws=adj_draws,
            log_weights=np.log(kw),
            log_q_fn=None,
        )


def _poly_features(y_std: np.ndarray) -> np.ndarray:
    """Quadratic polynomial basis [1, y, y^2] (plus pairwise terms when obs_dim <= 8)."""
    n, d = y_std.shape
    cols = [np.ones((n, 1), dtype=np.float64), y_std, y_std * y_std]
    if d <= 8:
        cross = [y_std[:, i : i + 1] * y_std[:, j : j + 1] for i in range(d) for j in range(i + 1, d)]
        if cross:
            cols.extend(cross)
    return np.hstack(cols)


class AmortizedNPESolver:
    """Neural-free amortized conditional Gaussian density estimator (T_train > 0).

    Fits a polynomial-basis ridge conditional mean + heteroscedastic residual covariance
    once from prior-predictive simulations `(theta_s, y_s)`, then infers each new `y_obs`
    in sub-millisecond wall time with exact normalized `log_q_fn`.
    Works identically on both `amortized` and `sbi` families.
    """

    method_id = "amortized_npe"
    capability = "normalized_posterior"

    def train(
        self,
        family: GenerativeFamily,
        train_budget: int,
        rng: np.random.Generator,
    ) -> tuple[dict[str, Any], int]:
        n_sim = max(400, int(train_budget))
        thetas = family.sample_prior(n_sim, rng)
        ys = family.simulate(thetas, rng)

        n_fit = int(0.8 * n_sim)
        y_mean = np.mean(ys[:n_fit], axis=0)
        y_scale = np.std(ys[:n_fit], axis=0) + 1e-4
        y_fit_std = (ys[:n_fit] - y_mean[None, :]) / y_scale[None, :]
        y_cal_std = (ys[n_fit:] - y_mean[None, :]) / y_scale[None, :]

        Phi_fit = _poly_features(y_fit_std)
        Phi_cal = _poly_features(y_cal_std)
        p = Phi_fit.shape[1]
        reg = 1e-2 * np.eye(p, dtype=np.float64)
        reg[0, 0] = 0.0
        W_mean = np.linalg.solve(Phi_fit.T @ Phi_fit + reg, Phi_fit.T @ thetas[:n_fit])

        resid_cal = thetas[n_fit:] - Phi_cal @ W_mean
        base_cov = np.cov(resid_cal, rowvar=False, ddof=1)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]], dtype=np.float64)
        base_cov = base_cov + 1e-4 * np.eye(family.theta_dim)
        base_sd = np.sqrt(np.diag(base_cov))
        corr = base_cov / np.outer(base_sd, base_sd)
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-3)
        corr = (eigvecs * eigvals) @ eigvecs.T
        corr_chol = np.linalg.cholesky(corr)

        log_r2 = np.log(resid_cal * resid_cal + 1e-4)
        reg_v = 2.0 * np.eye(p, dtype=np.float64)
        reg_v[0, 0] = 0.0
        W_logv = np.linalg.solve(Phi_cal.T @ Phi_cal + reg_v, Phi_cal.T @ log_r2)
        pred_var_cal = np.exp(np.clip(Phi_cal @ W_logv, -8.0, 4.0))
        emp_var = np.mean(resid_cal * resid_cal, axis=0)
        var_scale = emp_var / np.maximum(np.mean(pred_var_cal, axis=0), 1e-6)

        payload = {
            "y_mean": y_mean,
            "y_scale": y_scale,
            "W_mean": W_mean,
            "W_logv": W_logv,
            "var_scale": var_scale,
            "corr_chol": corr_chol,
            "base_sd": base_sd,
        }
        return payload, n_sim

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        p = artifact.payload
        y_std = ((np.asarray(y_obs, dtype=np.float64) - p["y_mean"]) / p["y_scale"])[None, :]
        phi = _poly_features(y_std)
        mu = (phi @ p["W_mean"])[0]
        pred_var = np.exp(np.clip((phi @ p["W_logv"])[0], -8.0, 4.0)) * p["var_scale"]
        sd = np.clip(np.sqrt(pred_var), 0.2 * p["base_sd"], 3.0 * p["base_sd"])
        chol = sd[:, None] * p["corr_chol"]

        def log_q_batch(theta):
            sol = solve_triangular(chol, (theta - mu).T, lower=True)
            return (
                -0.5 * (family.theta_dim * math.log(2 * math.pi) + np.sum(sol**2, axis=0))
                - np.log(chol.diagonal()).sum()
            )

        n_draws = max(64, min(infer_budget, 256))
        draws = mu[None, :] + rng.standard_normal((n_draws, family.theta_dim)) @ chol.T
        return RepeatedInferenceOutput(
            draws=draws,
            log_weights=None,
            log_q_fn=lambda th: _mvn_logpdf_chol(th, mu, chol),
            log_q_batch=log_q_batch,
        )


# ---------------------------------------------------------------------------
# Paired evaluation & reporting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalStratumReport:
    """Per-stratum local Energy Score and coverage diagnostics (Paper 12, likelihood-free safe)."""

    stratum_name: str
    n_obs: int
    mean_energy_score: float
    se_energy_score: float
    diag_coverage_50: float
    diag_coverage_90: float


@dataclass(frozen=True)
class RepeatedMethodReport:
    """Paired evaluation results for one method on one generative family."""

    method_id: str
    family_id: str
    access: AccessContract
    provenance: ArtifactProvenance
    n_eval: int
    train_wall_seconds: float | None
    train_simulations: int
    mean_infer_wall_seconds: float
    total_wall_by_k: dict[int, float | None]  # K -> T_train + K * T_infer (None if supplied_artifact)
    mean_energy_score: float
    se_energy_score: float
    energy_scores: tuple[float, ...]
    mean_heldout_log_q: float | None
    se_heldout_log_q: float | None
    # Diagnostics only (never a pass/fail gate!)
    diag_coverage_50: float
    diag_coverage_90: float
    diag_sbc_ks_stat: float
    diag_sbc_ks_p: float
    diag_sbc_quantity: str
    # Paper 12: preregistered held-out observation strata (bulk vs tail_rare), likelihood-free safe
    local_strata: tuple[LocalStratumReport, ...] = ()
    worst_stratum_energy_score: float | None = None
    # Mandatory prior-only control gate + unbounded log-skill score + local-vs-global SBC gap
    beats_prior_control: bool | None = None
    es_skill: float | None = None
    open_ended_log_skill: float | None = None
    local_sbc_illusion_gap: float | None = None
    refusal_rate: float = 0.0
    eligible_for_ranking: bool = False


@dataclass(frozen=True)
class RepeatedPairedDiff:
    """Paired comparison on identical (theta*, y*) draws."""

    family_id: str
    method_a: str
    method_b: str
    n_eval: int
    mean_es_diff: float  # ES(A) - ES(B); negative means A is better
    se_es_diff: float
    mean_log_q_diff: float | None  # log_q(A) - log_q(B); positive means A is better


@dataclass(frozen=True)
class RepeatedBenchmarkReport:
    family_id: str
    access: AccessContract
    k_grid: tuple[int, ...]
    n_eval: int
    method_reports: tuple[RepeatedMethodReport, ...]
    paired_diffs: tuple[RepeatedPairedDiff, ...]

    @property
    def arena(self) -> Literal["sbi", "amortized"]:
        return "sbi" if self.access == "simulator" else "amortized"


def _assign_observation_strata(ys_obs: np.ndarray, *, tail_quantile: float = 0.75) -> dict[str, np.ndarray]:
    """Preregistered likelihood-free observation strata (`bulk` vs `tail_rare`).

    Uses only the standardized L2 norm of held-out observations `y_obs` (zero reliance on
    `log_density`), preserving the strict simulator-only contract for SBI entrants while
    exposing Paper 12's Global SBC Illusion on rare/extreme informative observations.
    """
    y = np.asarray(ys_obs, dtype=np.float64)
    y_mean = np.mean(y, axis=0, keepdims=True)
    y_std = np.std(y, axis=0, keepdims=True) + 1e-8
    norms = np.linalg.norm((y - y_mean) / y_std, axis=1)
    thr = float(np.quantile(norms, tail_quantile))
    tail_mask = norms > thr
    if not np.any(tail_mask) and y.shape[0] >= 2:
        tail_mask[int(np.argmax(norms))] = True
    bulk_mask = ~tail_mask
    if not np.any(bulk_mask) and y.shape[0] >= 2:
        bulk_mask[int(np.argmin(norms))] = True
        tail_mask = ~bulk_mask
    return {"bulk": bulk_mask, "tail_rare": tail_mask}


def evaluate_repeated_family(
    family: GenerativeFamily,
    methods_and_artifacts: Sequence[tuple[RepeatedMethod, FrozenArtifact]],
    *,
    n_eval: int = 40,
    infer_budget: int = 200,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    seed: int = 202605,
) -> RepeatedBenchmarkReport:
    """Evaluate methods paired on identical fresh verifier-generated `(theta*, y*)` draws."""
    if n_eval < 5:
        raise ValueError(f"n_eval must be >= 5, got {n_eval}")
    data_rng = np.random.default_rng(seed)
    thetas_true = family.sample_prior(n_eval, data_rng)
    ys_obs = family.simulate(thetas_true, data_rng)
    oracles = [family.make_oracle(ys_obs[i]) if family.make_oracle is not None else None for i in range(n_eval)]
    strata_masks = _assign_observation_strata(ys_obs)

    reports: list[RepeatedMethodReport] = []
    for m_idx, (method, artifact) in enumerate(methods_and_artifacts):
        if artifact.family_id != family.family_id:
            raise ValueError(
                f"artifact family_id={artifact.family_id!r} does not match family={family.family_id!r}"
            )
        infer_rng = np.random.default_rng(seed + 10_000 * (m_idx + 1))
        rank_rng = np.random.default_rng(seed + 90_000 * (m_idx + 1))

        es_list: list[float] = []
        lq_list: list[float] = []
        walls: list[float] = []
        cov50_hits = 0
        cov90_hits = 0
        cov_total = 0
        obs_cov50: list[float] = []
        obs_cov90: list[float] = []
        sbc_ranks: list[float] = []
        n_refused = 0
        sbc_qty_name = "log_joint" if family.has_log_density else "theta_l2_sq"

        for i in range(n_eval):
            t0 = time.perf_counter()
            out = method.infer(artifact, family, ys_obs[i], oracles[i], infer_budget, infer_rng)
            enforce_capability_output(
                method_capability(method, has_oracle=oracles[i] is not None),
                out,
                method_id=artifact.method_id,
            )
            if out.refused:
                n_refused += 1
                walls.append(time.perf_counter() - t0)
                # Score in-distribution refusals with an uninformative prior fallback draw so
                # methods cannot cherry-pick easy observations while avoiding crashes on draws=None.
                eff_draws = family.sample_prior(max(64, min(infer_budget, 256)), infer_rng)
                eff_lw = None
                lq_val = None
            else:
                if out.draws is None:
                    raise ValueError(
                        f"method={artifact.method_id!r} returned draws=None without refused=True on obs {i}"
                    )
                lq_val = float(out.log_q_fn(thetas_true[i])) if out.log_q_fn is not None else None
                walls.append(time.perf_counter() - t0)
                eff_draws = out.draws
                eff_lw = out.log_weights

            es = weighted_energy_score(eff_draws, thetas_true[i], eff_lw)
            es_list.append(es)

            if lq_val is not None:
                lq_list.append(lq_val)

            w = normalize_weights(eff_draws.shape[0], eff_lw)
            c50_i = 0
            c90_i = 0
            for j in range(family.theta_dim):
                q05, q25, q75, q95 = weighted_quantile(eff_draws[:, j], w, [0.05, 0.25, 0.75, 0.95])
                th_j = float(thetas_true[i, j])
                hit50 = int(q25 <= th_j <= q75)
                hit90 = int(q05 <= th_j <= q95)
                c50_i += hit50
                c90_i += hit90
                cov50_hits += hit50
                cov90_hits += hit90
                cov_total += 1
            obs_cov50.append(c50_i / max(1, family.theta_dim))
            obs_cov90.append(c90_i / max(1, family.theta_dim))

            m_rank = min(64, eff_draws.shape[0])
            pos = (rank_rng.random() + np.arange(m_rank)) / m_rank
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            r_idx = np.searchsorted(cdf, pos)
            r_draws = eff_draws[r_idx]
            if oracles[i] is not None:
                q_draws = oracles[i].log_joint(r_draws)
                q_true = float(oracles[i].log_joint(thetas_true[i : i + 1])[0])
            else:
                q_draws = np.sum(r_draws * r_draws, axis=1)
                q_true = float(np.dot(thetas_true[i], thetas_true[i]))
            below = int(np.sum(q_draws < q_true))
            ties = int(np.sum(q_draws == q_true))
            r_val = below + (int(rank_rng.integers(0, ties + 1)) if ties > 0 else 0)
            sbc_ranks.append((r_val + float(rank_rng.random())) / (m_rank + 1.0))

        es_arr = np.asarray(es_list, dtype=np.float64)
        steady_infer = float(np.mean(walls[1:])) if len(walls) > 1 else float(walls[0])
        setup_extra = max(0.0, float(walls[0]) - steady_infer)
        mean_infer = float(np.mean(walls))
        total_by_k: dict[int, float | None] = {}
        for k in k_grid:
            if artifact.provenance == "trained_under_meter" and artifact.train_wall_seconds is not None:
                total_by_k[int(k)] = float(artifact.train_wall_seconds + setup_extra + k * steady_infer)
            else:
                total_by_k[int(k)] = None

        if len(lq_list) == n_eval:
            lq_arr = np.asarray(lq_list, dtype=np.float64)
            mean_lq = float(np.mean(lq_arr))
            se_lq = float(np.std(lq_arr, ddof=1) / math.sqrt(n_eval))
        else:
            mean_lq = None
            se_lq = None

        obs_cov50_arr = np.asarray(obs_cov50, dtype=np.float64)
        obs_cov90_arr = np.asarray(obs_cov90, dtype=np.float64)
        local_strata_list: list[LocalStratumReport] = []
        for s_name, s_mask in strata_masks.items():
            idx_s = np.flatnonzero(s_mask)
            if idx_s.size == 0:
                continue
            es_s = es_arr[idx_s]
            se_s = float(np.std(es_s, ddof=1) / math.sqrt(idx_s.size)) if idx_s.size > 1 else math.nan
            local_strata_list.append(
                LocalStratumReport(
                    stratum_name=s_name,
                    n_obs=int(idx_s.size),
                    mean_energy_score=float(np.mean(es_s)),
                    se_energy_score=se_s,
                    diag_coverage_50=float(np.mean(obs_cov50_arr[idx_s])),
                    diag_coverage_90=float(np.mean(obs_cov90_arr[idx_s])),
                )
            )
        worst_stratum_es = max((st.mean_energy_score for st in local_strata_list), default=None)
        global_cov90 = float(cov90_hits / max(1, cov_total))
        worst_local_cov90_err = max((abs(st.diag_coverage_90 - 0.90) for st in local_strata_list), default=0.0)
        local_sbc_gap = float(max(0.0, worst_local_cov90_err - abs(global_cov90 - 0.90)))

        ks_res = kstest(np.asarray(sbc_ranks, dtype=np.float64), "uniform")
        reports.append(
            RepeatedMethodReport(
                method_id=artifact.method_id,
                family_id=family.family_id,
                access=family.access,
                provenance=artifact.provenance,
                n_eval=n_eval,
                train_wall_seconds=artifact.train_wall_seconds,
                train_simulations=artifact.train_simulations,
                mean_infer_wall_seconds=mean_infer,
                total_wall_by_k=total_by_k,
                mean_energy_score=float(np.mean(es_arr)),
                se_energy_score=float(np.std(es_arr, ddof=1) / math.sqrt(n_eval)),
                energy_scores=tuple(float(v) for v in es_arr),
                mean_heldout_log_q=mean_lq,
                se_heldout_log_q=se_lq,
                diag_coverage_50=float(cov50_hits / max(1, cov_total)),
                diag_coverage_90=global_cov90,
                diag_sbc_ks_stat=float(ks_res.statistic),
                diag_sbc_ks_p=float(ks_res.pvalue),
                diag_sbc_quantity=sbc_qty_name,
                local_strata=tuple(local_strata_list),
                worst_stratum_energy_score=worst_stratum_es,
                local_sbc_illusion_gap=local_sbc_gap,
                refusal_rate=float(n_refused / max(1, n_eval)),
            )
        )

    # Mandatory verifier-owned prior-only control gate + unbounded open-ended Energy Score log-skill.
    # ALWAYS compute `prior_es` using the verifier's own trusted PriorOnlyNegativeControl on the
    # exact paired `(thetas_true, ys_obs)` — NEVER trust a caller-supplied method named
    # `"prior_only_control"` to define the baseline threshold!
    ctrl = PriorOnlyNegativeControl()
    ctrl_art = FrozenArtifact(
        method_id=ctrl.method_id,
        family_id=family.family_id,
        provenance="trained_under_meter",
        train_wall_seconds=0.0,
        train_simulations=0,
        payload=None,
    )
    ctrl_rng = np.random.default_rng(seed + 777_777)
    ctrl_es_vals = []
    for i in range(n_eval):
        ctrl_out = ctrl.infer(ctrl_art, family, ys_obs[i], oracles[i], infer_budget, ctrl_rng)
        assert ctrl_out.draws is not None
        ctrl_es_vals.append(weighted_energy_score(ctrl_out.draws, thetas_true[i], ctrl_out.log_weights))
    prior_es = float(np.mean(ctrl_es_vals))

    updated_reports: list[RepeatedMethodReport] = []
    valid_prior_baseline = bool(math.isfinite(prior_es) and prior_es > 0.0)
    for rep in reports:
        if valid_prior_baseline:
            ratio = rep.mean_energy_score / prior_es
            skill: float | None = float(1.0 - ratio)
            log_skill: float | None = float(-math.log10(max(ratio, 1e-6)))
            beats: bool | None = bool(rep.mean_energy_score < prior_es)
            eligible = bool(
                rep.method_id != "prior_only_control"
                and beats
                and rep.refusal_rate < 1.0
                and math.isfinite(rep.mean_energy_score)
            )
        else:
            skill = None
            log_skill = None
            beats = False
            eligible = False
        updated_reports.append(
            RepeatedMethodReport(
                method_id=rep.method_id,
                family_id=rep.family_id,
                access=rep.access,
                provenance=rep.provenance,
                n_eval=rep.n_eval,
                train_wall_seconds=rep.train_wall_seconds,
                train_simulations=rep.train_simulations,
                mean_infer_wall_seconds=rep.mean_infer_wall_seconds,
                total_wall_by_k=rep.total_wall_by_k,
                mean_energy_score=rep.mean_energy_score,
                se_energy_score=rep.se_energy_score,
                energy_scores=rep.energy_scores,
                mean_heldout_log_q=rep.mean_heldout_log_q,
                se_heldout_log_q=rep.se_heldout_log_q,
                diag_coverage_50=rep.diag_coverage_50,
                diag_coverage_90=rep.diag_coverage_90,
                diag_sbc_ks_stat=rep.diag_sbc_ks_stat,
                diag_sbc_ks_p=rep.diag_sbc_ks_p,
                diag_sbc_quantity=rep.diag_sbc_quantity,
                local_strata=rep.local_strata,
                worst_stratum_energy_score=rep.worst_stratum_energy_score,
                beats_prior_control=beats,
                es_skill=skill,
                open_ended_log_skill=log_skill,
                local_sbc_illusion_gap=rep.local_sbc_illusion_gap,
                refusal_rate=rep.refusal_rate,
                eligible_for_ranking=eligible,
            )
        )
    reports = updated_reports

    diffs: list[RepeatedPairedDiff] = []
    for i in range(len(reports)):
        for j in range(i + 1, len(reports)):
            ra, rb = reports[i], reports[j]
            d_es = np.asarray(ra.energy_scores) - np.asarray(rb.energy_scores)
            lq_diff = (
                float(ra.mean_heldout_log_q - rb.mean_heldout_log_q)
                if (ra.mean_heldout_log_q is not None and rb.mean_heldout_log_q is not None)
                else None
            )
            diffs.append(
                RepeatedPairedDiff(
                    family_id=family.family_id,
                    method_a=ra.method_id,
                    method_b=rb.method_id,
                    n_eval=n_eval,
                    mean_es_diff=float(np.mean(d_es)),
                    se_es_diff=float(np.std(d_es, ddof=1) / math.sqrt(n_eval)),
                    mean_log_q_diff=lq_diff,
                )
            )

    return RepeatedBenchmarkReport(
        family_id=family.family_id,
        access=family.access,
        k_grid=tuple(int(k) for k in k_grid),
        n_eval=n_eval,
        method_reports=tuple(reports),
        paired_diffs=tuple(diffs),
    )


def evaluate_sbi_family(
    family: GenerativeFamily,
    methods_and_artifacts: Sequence[tuple[RepeatedMethod, FrozenArtifact]],
    *,
    n_eval: int = 40,
    infer_budget: int = 200,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    seed: int = 202605,
) -> RepeatedBenchmarkReport:
    """Strictly likelihood-free SBI arena evaluation (`access="simulator"`, `has_log_density == False`)."""
    if family.access != "simulator" or family.has_log_density:
        raise ValueError(
            f"evaluate_sbi_family requires a simulator-only family without log_density, got "
            f"family_id={family.family_id!r}, access={family.access!r}, has_log_density={family.has_log_density}"
        )
    return evaluate_repeated_family(
        family,
        methods_and_artifacts,
        n_eval=n_eval,
        infer_budget=infer_budget,
        k_grid=k_grid,
        seed=seed,
    )


def evaluate_amortized_family(
    family: GenerativeFamily,
    methods_and_artifacts: Sequence[tuple[RepeatedMethod, FrozenArtifact]],
    *,
    n_eval: int = 40,
    infer_budget: int = 200,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    seed: int = 202605,
) -> RepeatedBenchmarkReport:
    """Tractable-likelihood Amortized arena evaluation (`has_log_density == True`)."""
    if family.access == "simulator" or not family.has_log_density:
        raise ValueError(
            f"evaluate_amortized_family requires a tractable-likelihood family, got "
            f"family_id={family.family_id!r}, access={family.access!r}, has_log_density={family.has_log_density}"
        )
    return evaluate_repeated_family(
        family,
        methods_and_artifacts,
        n_eval=n_eval,
        infer_budget=infer_budget,
        k_grid=k_grid,
        seed=seed,
    )


@dataclass(frozen=True)
class PriorShiftOODReport:
    """Zero-retrain prior-shift & OOD refusal evaluation (Paper 12 Aegis-ABI)."""

    method_id: str
    family_id: str
    n_eval: int
    prior_shift_mean_es: float | None
    prior_shift_refusal_rate: float
    ood_mean_es_non_refused: float | None
    ood_refusal_rate: float
    ood_silent_failure_rate: float


def _build_prior_shifted_family(
    family: GenerativeFamily,
    *,
    scale: float,
    offset: float,
) -> GenerativeFamily:
    """Construct a GenerativeFamily with affine-shifted prior `theta = scale * theta0 + offset`.

    Updates `sample_prior`, `prior_log_density` (exact Jacobian `-d * log(scale)`), and
    `make_oracle` (exact shifted log-joint + gradient) so zero-retrain importance-reweighting
    methods receive the true shifted target rather than the stale training prior.
    """
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError(f"prior_shift_scale must be positive finite, got {scale}")
    dim = family.theta_dim
    log_jac = dim * math.log(scale)
    base_prior_lp = family.prior_log_density

    def shifted_sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return scale * family.sample_prior(n, rng) + offset

    shifted_prior_lp: Callable[[np.ndarray], float] | None = None
    if base_prior_lp is not None:

        def _sp_lp(theta: np.ndarray) -> float:
            th = np.asarray(theta, dtype=np.float64)
            return float(base_prior_lp((th - offset) / scale) - log_jac)

        shifted_prior_lp = _sp_lp

    shifted_make_oracle: Callable[[np.ndarray], ObservationOracle] | None = None
    if family.make_oracle is not None:
        if base_prior_lp is None or shifted_prior_lp is None:
            raise ValueError(
                f"cannot construct prior-shifted oracle for tractable family {family.family_id!r} "
                "without prior_log_density"
            )
        lik_lp = family.likelihood_log_density
        if lik_lp is not None:
            # Build exact shifted joint directly from shifted prior + likelihood primitive so
            # disjoint support shifts (e.g. Uniform[0,1] -> Uniform[1,2]) remain exact!
            def _make_shifted_oracle_from_lik(y_obs: np.ndarray) -> ObservationOracle:
                y = np.asarray(y_obs, dtype=np.float64)

                def _joint_scalar(x: np.ndarray) -> float:
                    lp_p = shifted_prior_lp(x)
                    if not math.isfinite(lp_p):
                        return -math.inf
                    lp_l = float(lik_lp(x, y))
                    return float(lp_p + lp_l) if math.isfinite(lp_l) else -math.inf

                def logp_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
                    x = np.asarray(th, dtype=np.float64)
                    lp0 = _joint_scalar(x)
                    if not math.isfinite(lp0):
                        return -math.inf, np.zeros(dim, dtype=np.float64)
                    eps = 1e-6
                    g = np.empty(dim, dtype=np.float64)
                    for j in range(dim):
                        xp = x.copy()
                        xm = x.copy()
                        xp[j] += eps
                        xm[j] -= eps
                        lpp = _joint_scalar(xp)
                        lpm = _joint_scalar(xm)
                        if math.isfinite(lpp) and math.isfinite(lpm):
                            g[j] = (lpp - lpm) / (2.0 * eps)
                        else:
                            g[j] = 0.0
                    return lp0, g

                def log_joint(thetas: np.ndarray) -> np.ndarray:
                    xs = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
                    return np.array([_joint_scalar(row) for row in xs], dtype=np.float64)

                return ObservationOracle(dim=dim, logp_grad=logp_grad, log_joint=log_joint)

            shifted_make_oracle = _make_shifted_oracle_from_lik
        else:
            # Ratio reweighting is only sound when full R^d support containment is known explicitly
            # (`prior_full_support=True`); otherwise require `likelihood_log_density` rather than a
            # Monte Carlo support probe that can miss tiny boundary shifts.
            if not family.prior_full_support:
                raise ValueError(
                    f"family {family.family_id!r} cannot construct a shifted oracle without "
                    "`likelihood_log_density` unless `prior_full_support=True`"
                )
            base_make_oracle = family.make_oracle

            def _make_shifted_oracle_ratio(y_obs: np.ndarray) -> ObservationOracle:
                base_oracle = base_make_oracle(y_obs)

                def _delta_lp(th: np.ndarray) -> float:
                    lp_new = shifted_prior_lp(th)
                    if not math.isfinite(lp_new):
                        return -math.inf
                    lp_old = base_prior_lp(th)
                    if not math.isfinite(lp_old):
                        return -math.inf
                    return float(lp_new - lp_old)

                def logp_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
                    x = np.asarray(th, dtype=np.float64)
                    lp0, g0 = base_oracle.logp_grad(x)
                    d_lp = _delta_lp(x)
                    if not math.isfinite(d_lp):
                        return -math.inf, np.zeros_like(g0)
                    eps = 1e-6
                    dg = np.empty_like(g0)
                    for j in range(dim):
                        xp = x.copy()
                        xm = x.copy()
                        xp[j] += eps
                        xm[j] -= eps
                        dg[j] = (_delta_lp(xp) - _delta_lp(xm)) / (2.0 * eps)
                    return float(lp0 + d_lp), g0 + dg

                def log_joint(thetas: np.ndarray) -> np.ndarray:
                    xs = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
                    base_vals = base_oracle.log_joint(xs)
                    deltas = np.array([_delta_lp(row) for row in xs], dtype=np.float64)
                    return base_vals + deltas

                return ObservationOracle(dim=base_oracle.dim, logp_grad=logp_grad, log_joint=log_joint)

            shifted_make_oracle = _make_shifted_oracle_ratio

    return GenerativeFamily(
        family_id=family.family_id,
        theta_dim=family.theta_dim,
        obs_dim=family.obs_dim,
        access=family.access,
        sample_prior=shifted_sample_prior,
        simulate=family.simulate,
        prior_log_density=shifted_prior_lp,
        make_oracle=shifted_make_oracle,
        description=f"{family.description} [prior-shifted: scale={scale}, offset={offset}]",
    )


def evaluate_prior_shift_and_ood(
    family: GenerativeFamily,
    method: RepeatedMethod,
    artifact: FrozenArtifact,
    *,
    prior_shift_scale: float = 0.5,
    prior_shift_offset: float = 0.75,
    ood_obs_shift_sd: float = 6.0,
    n_eval: int = 24,
    infer_budget: int = 200,
    seed: int = 202612,
) -> PriorShiftOODReport:
    """Test a frozen artifact under (1) zero-retrain prior shift and (2) OOD misspecified y_obs.

    Exposes Paper 12's failure modes: narrow amortized flows silently fail under shifted priors
    or OOD observations instead of either reweighting cleanly or refusing (`out.refused=True`).
    """
    if artifact.family_id != family.family_id:
        raise ValueError(f"artifact family_id={artifact.family_id!r} != {family.family_id!r}")
    rng = np.random.default_rng(seed)
    infer_rng = np.random.default_rng(seed + 4242)

    # 1. Zero-retrain prior shift: sample theta* from shifted/narrowed prior, pass shifted family & oracle
    shifted_family = _build_prior_shifted_family(
        family,
        scale=prior_shift_scale,
        offset=prior_shift_offset,
    )
    shifted_theta = shifted_family.sample_prior(n_eval, rng)
    ys_shift = shifted_family.simulate(shifted_theta, rng)
    shift_es: list[float] = []
    shift_refused = 0
    for i in range(n_eval):
        oracle = shifted_family.make_oracle(ys_shift[i]) if shifted_family.make_oracle is not None else None
        out = method.infer(artifact, shifted_family, ys_shift[i], oracle, infer_budget, infer_rng)
        if out.refused:
            shift_refused += 1
            continue
        if out.draws is None:
            raise ValueError(
                f"method={artifact.method_id!r} returned draws=None without refused=True on prior-shift obs {i}"
            )
        shift_es.append(weighted_energy_score(out.draws, shifted_theta[i], out.log_weights))

    # 2. OOD misspecified observations: corrupt y_obs by ood_obs_shift_sd * std(y)
    thetas_ood = family.sample_prior(n_eval, rng)
    ys_clean = family.simulate(thetas_ood, rng)
    y_sd = np.std(ys_clean, axis=0) + 1e-6
    ys_ood = ys_clean + ood_obs_shift_sd * y_sd[None, :]
    ood_es_non_ref: list[float] = []
    ood_refused = 0
    ood_silent_fail = 0
    # Prior baseline energy score on clean draws sets scale for detecting silent OOD failure
    prior_draws = family.sample_prior(256, rng)
    for i in range(n_eval):
        oracle = family.make_oracle(ys_ood[i]) if family.make_oracle is not None else None
        out = method.infer(artifact, family, ys_ood[i], oracle, infer_budget, infer_rng)
        if out.refused:
            ood_refused += 1
            continue
        if out.draws is None:
            raise ValueError(
                f"method={artifact.method_id!r} returned draws=None without refused=True on OOD obs {i}"
            )
        es = weighted_energy_score(out.draws, thetas_ood[i], out.log_weights)
        ood_es_non_ref.append(es)
        prior_es_i = weighted_energy_score(prior_draws, thetas_ood[i])
        if es > 1.5 * prior_es_i:
            ood_silent_fail += 1

    return PriorShiftOODReport(
        method_id=artifact.method_id,
        family_id=family.family_id,
        n_eval=n_eval,
        prior_shift_mean_es=float(np.mean(shift_es)) if shift_es else None,
        prior_shift_refusal_rate=float(shift_refused / max(1, n_eval)),
        ood_mean_es_non_refused=float(np.mean(ood_es_non_ref)) if ood_es_non_ref else None,
        ood_refusal_rate=float(ood_refused / max(1, n_eval)),
        ood_silent_failure_rate=float(ood_silent_fail / max(1, n_eval)),
    )


def format_sbi_report(report: RepeatedBenchmarkReport) -> str:
    """Format an SBI or Amortized RepeatedBenchmarkReport into markdown tables."""
    arena_label = "SBI Arena" if report.access == "simulator" else "Amortized Arena"
    k_cols = " | ".join(f"T(K={k})" for k in report.k_grid)
    lines = [
        f"### {arena_label} — `{report.family_id}` (`access={report.access}`, `n_eval={report.n_eval}`)",
        f"| Method | Provenance | Energy Score (↓) | Worst Stratum ES (↓) | Held-out log q (↑) | T_train (s) | N_sim | T_infer (ms) | {k_cols} | [Diag] Cov50 / Cov90 | [Diag] SBC KS (p) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
        + " | ".join(["---:"] * len(report.k_grid))
        + " | --- | --- |",
    ]
    for r in report.method_reports:
        lq_str = f"{r.mean_heldout_log_q:.3f} ± {r.se_heldout_log_q:.3f}" if r.mean_heldout_log_q is not None else "n/a"
        ws_str = f"{r.worst_stratum_energy_score:.4f}" if r.worst_stratum_energy_score is not None else "n/a"
        tr_str = f"{r.train_wall_seconds:.4f}" if r.train_wall_seconds is not None else "supplied"
        k_vals = " | ".join(
            f"{r.total_wall_by_k[k]:.3f}s" if r.total_wall_by_k[k] is not None else "n/a"
            for k in report.k_grid
        )
        lines.append(
            f"| {r.method_id} | {r.provenance} | {r.mean_energy_score:.4f} ± {r.se_energy_score:.4f} | "
            f"{ws_str} | {lq_str} | {tr_str} | {r.train_simulations} | {1e3 * r.mean_infer_wall_seconds:.2f} | {k_vals} | "
            f"{r.diag_coverage_50:.2f} / {r.diag_coverage_90:.2f} | "
            f"{r.diag_sbc_ks_stat:.3f} ({r.diag_sbc_ks_p:.3f}) |"
        )
    return "\n".join(lines)


format_amortized_report = format_sbi_report


__all__ = [
    "AmortizedNPESolver",
    "ArtifactProvenance",
    "DEFAULT_K_GRID",
    "FrozenArtifact",
    "GenerativeFamily",
    "LocalStratumReport",
    "ObservationOracle",
    "PerDatasetSolver",
    "PriorOnlyNegativeControl",
    "PriorShiftOODReport",
    "RepeatedBenchmarkReport",
    "RepeatedInferenceOutput",
    "RepeatedMethod",
    "RepeatedMethodReport",
    "RepeatedPairedDiff",
    "build_amortized_families",
    "build_sbi_families",
    "evaluate_amortized_family",
    "evaluate_prior_shift_and_ood",
    "evaluate_repeated_family",
    "evaluate_sbi_family",
    "format_amortized_report",
    "format_sbi_report",
    "make_amortized_gaussian_linear_family",
    "make_amortized_nonlinear_harmonic_family",
    "make_bernoulli_glm_family",
    "make_sbi_ar1_trajectory_family",
    "make_sbi_nonlinear_summary_family",
    "make_slcp_family",
    "make_stochastic_sir_family",
    "make_two_moons_family",
    "meter_training",
    "weighted_energy_score",
    "wrap_supplied_artifact",
]
