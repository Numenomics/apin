"""High-Dimensional Forward PDE (`pde_solution`) arena for apin v3 (Slice 6).

High-dimensional forward PDEs (12D-20D) where grids explode exponentially, each with
an exact closed-form analytical ground truth u*(x, t) (zero circularity):
- `hjb_lqg_12d` (12D nonlinear Hamilton-Jacobi-Bellman PDE -d_t u - Delta u + ||grad u||^2 = 0
  with quadratic terminal cost g(x), exact Cole-Hopf solution)
- `fokker_planck_ou_16d` (16D transient Fokker-Planck log-density PDE for correlated
  Ornstein-Uhlenbeck diffusion, exact analytical Gaussian log-density solution)
- `black_scholes_basket_20d` (20D correlated Black-Scholes parabolic pricing PDE with
  geometric-basket call + linear payoff, exact closed-form solution)

Referee rules:
- Submission fits/solves within budget b and returns an evaluator callable u_hat(X_eval, t_eval).
- Referee draws fresh verifier-owned held-out interior + boundary/terminal test points
  (never seen by the solver) and evaluates relative L^2 error ||u_hat - u*||_2 / ||u*||_2
  against fixed rungs (`Exploratory`: 1e-1, `Standard`: 2e-2, `Precision`: 5e-3), plus
  terminal/boundary relative L^2 error diagnostics.
"""

from __future__ import annotations

import math
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp, ndtr

from .contracts import Access, BudgetSpec, Output, RunStatus, TaskContract, WorkloadSpec
from .open_ended import (
    OpenEndedBenchmarkSummary,
    OpenEndedConfig,
    OpenEndedRunScore,
    aggregate_open_ended,
    score_open_ended_run,
)

PDE_CONTRACT = TaskContract(
    output=Output.PDE_SOLUTION.value,
    access=Access.WHITEBOX.value,
    workload=WorkloadSpec.single(),
)

PDEKind = Literal["hjb", "fokker_planck_log", "black_scholes", "nonlinear_reaction_diffusion"]


@dataclass(frozen=True)
class PDERung:
    """Fixed relative L^2 accuracy rung ||u_hat - u*||_2 / ||u*||_2 <= max_rel_l2."""

    name: str
    max_rel_l2: float

    def __post_init__(self) -> None:
        if self.max_rel_l2 <= 0.0 or not math.isfinite(self.max_rel_l2):
            raise ValueError(f"max_rel_l2 must be positive finite, got {self.max_rel_l2}")


DEFAULT_PDE_RUNGS: tuple[PDERung, ...] = (
    PDERung(name="Exploratory", max_rel_l2=1e-1),
    PDERung(name="Standard", max_rel_l2=2e-2),
    PDERung(name="Precision", max_rel_l2=5e-3),
)

DEFAULT_PDE_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.10, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=0.50, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=2.00, weight=1.0),
)


@dataclass(frozen=True)
class PDECase:
    """High-D forward PDE benchmark case with exact closed-form solution u*(x, t)."""

    case_id: str
    kind: PDEKind
    dim: int
    t_horizon: float
    boundary_time: float
    domain_lo: np.ndarray
    domain_hi: np.ndarray
    boundary_fn: Callable[[np.ndarray], np.ndarray]
    exact_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    pde_params: dict[str, np.ndarray | float]
    weight: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if self.t_horizon <= 0.0 or not math.isfinite(self.t_horizon):
            raise ValueError(f"t_horizon must be positive finite, got {self.t_horizon}")
        lo = np.asarray(self.domain_lo, dtype=np.float64)
        hi = np.asarray(self.domain_hi, dtype=np.float64)
        if lo.shape != (self.dim,) or hi.shape != (self.dim,):
            raise ValueError("domain_lo and domain_hi must have shape (dim,)")
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
            raise ValueError("domain bounds must be finite with domain_lo < domain_hi")
        if self.weight <= 0.0 or not math.isfinite(self.weight):
            raise ValueError(f"weight must be positive finite, got {self.weight}")


class MeteredPDEOracle:
    """Parent-owned metered PDE oracle exposing ONLY PDE coefficients & boundary condition.

    Holds no reference to `PDECase` or `exact_fn`.
    """

    def __init__(self, case: PDECase) -> None:
        self._boundary_fn = case.boundary_fn
        self.case_id = case.case_id
        self.kind = case.kind
        self.dim = case.dim
        self.t_horizon = case.t_horizon
        self.boundary_time = case.boundary_time
        self.domain_lo = np.array(case.domain_lo, dtype=np.float64, copy=True)
        self.domain_hi = np.array(case.domain_hi, dtype=np.float64, copy=True)
        self.pde_params = {
            k: (
                np.array(v, dtype=np.float64, copy=True)
                if isinstance(v, np.ndarray)
                else (v if callable(v) else float(v))
            )
            for k, v in case.pde_params.items()
        }
        self.n_bdry_evals = 0
        self.n_sde_paths = 0

    def boundary_value(self, x: np.ndarray) -> np.ndarray:
        """Evaluate terminal cost g(x) (HJB/BS) or initial log-density log p_0(x) (FP)."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self.n_bdry_evals += len(arr)
        return np.asarray(self._boundary_fn(arr), dtype=np.float64)

    def record_sde_paths(self, n_paths: int) -> None:
        self.n_sde_paths += int(n_paths)

    @property
    def counts(self) -> dict[str, int]:
        return {"n_bdry_evals": self.n_bdry_evals, "n_sde_paths": self.n_sde_paths}


PDEEvaluator = Callable[[np.ndarray, np.ndarray], np.ndarray]
PDEMethodFn = Callable[[MeteredPDEOracle, np.random.Generator], PDEEvaluator]


@dataclass(frozen=True)
class PDESubmission:
    """Output of a single independent PDE solver run (evaluated by referee on held-out points)."""

    case_id: str
    method_id: str
    run_id: int
    fit_wall_seconds: float
    eval_wall_seconds: float
    wall_seconds: float
    rel_l2_err: float
    bdry_rel_l2_err: float
    status: RunStatus = "ok"
    oracle_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class PDECaseSummary:
    """Per-(method, case) summary statistics for the PDE arena."""

    method_id: str
    case_id: str
    dim: int
    n_runs: int
    n_ok: int
    median_rel_l2: float
    p90_rel_l2: float
    median_bdry_rel_l2: float
    median_wall_s: float
    mean_bdry_evals: float
    mean_sde_paths: float


@dataclass(frozen=True)
class PDEScorecard:
    """Full S(b, r) reliability scorecard and per-case summaries for pde_solution."""

    budgets: tuple[BudgetSpec, ...]
    rungs: tuple[PDERung, ...]
    methods: tuple[str, ...]
    s_table: dict[tuple[str, str, str], float]
    avg_s: dict[tuple[str, str], float]
    case_summaries: tuple[PDECaseSummary, ...]
    open_ended: OpenEndedBenchmarkSummary | None = None

    @property
    def mean_open_score(self) -> dict[str, float]:
        return self.open_ended.method_open_score if self.open_ended else {}


# ---------------------------------------------------------------------------
# Exact Closed-Form High-D PDE Cases (12D - 20D)
# ---------------------------------------------------------------------------

def make_hjb_lqg_12d() -> PDECase:
    """12D nonlinear HJB PDE: -d_t u - Delta u + ||grad u||^2 = 0, u(x, T) = g(x).

    Exact Cole-Hopf closed-form solution for quadratic terminal cost
    g(x) = b0 + 0.5 * sum_i a_i * (x_i - c_i)^2.
    """
    dim = 12
    t_horizon = 0.5
    a = np.linspace(0.15, 0.70, dim, dtype=np.float64)
    c = np.array([0.25 * ((-1.0) ** i) * (0.5 + i / dim) for i in range(dim)], dtype=np.float64)
    b0 = 0.5
    lo = np.full(dim, -1.5, dtype=np.float64)
    hi = np.full(dim, 1.5, dtype=np.float64)

    def g_terminal(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diff = arr - c[None, :]
        return b0 + 0.5 * np.sum(a[None, :] * diff * diff, axis=1)

    def exact_u(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        tau = np.maximum(0.0, t_horizon - np.asarray(t, dtype=np.float64))[:, None]
        denom = 1.0 + 2.0 * tau * a[None, :]
        diff = arr - c[None, :]
        quad = (a[None, :] * diff * diff) / denom
        log_term = np.log(denom)
        return b0 + 0.5 * np.sum(quad + log_term, axis=1)

    return PDECase(
        case_id="hjb_lqg_12d",
        kind="hjb",
        dim=dim,
        t_horizon=t_horizon,
        boundary_time=t_horizon,
        domain_lo=lo,
        domain_hi=hi,
        boundary_fn=g_terminal,
        exact_fn=exact_u,
        pde_params={"diffusion_coeff": 1.0, "quad_grad_coeff": 1.0},
        description="12D nonlinear HJB PDE (-d_t u - Delta u + ||grad u||^2 = 0), exact Cole-Hopf truth",
    )


def make_fokker_planck_ou_16d() -> PDECase:
    """16D transient Fokker-Planck log-density PDE for correlated Ornstein-Uhlenbeck diffusion.

    dX_t = -A (X_t - mu) dt + Sigma^{1/2} dW_t,  X_0 ~ N(m_0, P_0),
    where A = Q diag(lam) Q^T, Sigma = Q diag(sig^2) Q^T, P_0 = Q diag(p_0) Q^T
    for a fixed deterministic orthogonal mixing matrix Q (correlated in x-coordinates).
    Exact solution u*(x, t) = log p(x, t).
    """
    dim = 16
    t_horizon = 0.6
    rng_fixed = np.random.default_rng(16016)
    q_mat, _ = np.linalg.qr(rng_fixed.normal(size=(dim, dim)))
    lam = np.linspace(0.4, 1.4, dim, dtype=np.float64)
    sig2 = np.linspace(0.6, 1.3, dim, dtype=np.float64)
    p0_eig = np.linspace(0.5, 1.1, dim, dtype=np.float64)
    m0_y = np.array([0.3 * ((-1.0) ** i) for i in range(dim)], dtype=np.float64)
    mu_y = np.array([0.2 * math.sin(0.7 * i + 0.3) for i in range(dim)], dtype=np.float64)

    a_mat = q_mat @ np.diag(lam) @ q_mat.T
    sigma_mat = q_mat @ np.diag(sig2) @ q_mat.T
    mu_vec = q_mat @ mu_y
    m0_vec = q_mat @ m0_y
    p0_mat = q_mat @ np.diag(p0_eig) @ q_mat.T
    log_norm_const = -0.5 * dim * math.log(2.0 * math.pi)
    lo = np.full(dim, -1.8, dtype=np.float64)
    hi = np.full(dim, 1.8, dtype=np.float64)

    def log_p0(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        y = arr @ q_mat
        diff = y - m0_y[None, :]
        return log_norm_const - 0.5 * np.sum(np.log(p0_eig)) - 0.5 * np.sum((diff * diff) / p0_eig[None, :], axis=1)

    def exact_log_p(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        tv = np.maximum(0.0, np.asarray(t, dtype=np.float64))[:, None]
        y = arr @ q_mat
        e_lt = np.exp(-lam[None, :] * tv)
        e_2lt = e_lt * e_lt
        my_t = e_lt * m0_y[None, :] + (1.0 - e_lt) * mu_y[None, :]
        py_t = p0_eig[None, :] * e_2lt + (sig2[None, :] / (2.0 * lam[None, :])) * (1.0 - e_2lt)
        diff = y - my_t
        return log_norm_const - 0.5 * np.sum(np.log(py_t), axis=1) - 0.5 * np.sum((diff * diff) / py_t, axis=1)

    return PDECase(
        case_id="fokker_planck_ou_16d",
        kind="fokker_planck_log",
        dim=dim,
        t_horizon=t_horizon,
        boundary_time=0.0,
        domain_lo=lo,
        domain_hi=hi,
        boundary_fn=log_p0,
        exact_fn=exact_log_p,
        pde_params={
            "A": a_mat,
            "Sigma": sigma_mat,
            "mu": mu_vec,
            "m0": m0_vec,
            "P0": p0_mat,
        },
        description="16D correlated transient Fokker-Planck log-density PDE, exact analytical Gaussian truth",
    )


def make_black_scholes_basket_20d() -> PDECase:
    """20D correlated Black-Scholes parabolic pricing PDE in log-price coordinates.

    d_t u + sum_i (r - 0.5 sigma_i^2) d_{x_i} u + 0.5 sum_{i,j} C_{ij} d_{x_i x_j} u - r u = 0,
    with geometric-average basket payoff g(x) = exp(w^T x) + 0.5 * max(exp(w^T x) - K, 0).
    Exact closed-form Black-Scholes expectation solution.
    """
    dim = 20
    t_horizon = 0.5
    r = 0.04
    strike = 1.0
    sigmas = np.linspace(0.18, 0.34, dim, dtype=np.float64)
    rho = 0.25
    corr = np.full((dim, dim), rho, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(sigmas, sigmas) * corr
    drift = r - 0.5 * sigmas * sigmas
    weights = np.linspace(1.0, 2.0, dim, dtype=np.float64)
    weights = weights / np.sum(weights)
    lo = np.full(dim, -0.5, dtype=np.float64)
    hi = np.full(dim, 0.5, dtype=np.float64)

    w_drift = float(np.dot(weights, drift))
    w_var = float(weights @ cov @ weights)

    def payoff(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        s = np.exp(arr @ weights)
        return s + 0.5 * np.maximum(s - strike, 0.0)

    def exact_price(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        tau = np.maximum(0.0, t_horizon - np.asarray(t, dtype=np.float64))
        proj = arr @ weights
        disc = np.exp(-r * tau)
        mean_x = proj + tau * w_drift
        var_x = tau * w_var
        std_x = np.sqrt(np.maximum(var_x, 0.0))

        # Discounted expectation of exp(w^T X_T)
        lin_part = disc * np.exp(mean_x + 0.5 * var_x)

        # Discounted expectation of max(exp(w^T X_T) - K, 0)
        call_part = np.empty_like(lin_part)
        pos = tau > 1e-14
        if np.any(pos):
            d1 = (mean_x[pos] - math.log(strike) + var_x[pos]) / std_x[pos]
            d2 = d1 - std_x[pos]
            call_part[pos] = disc[pos] * (np.exp(mean_x[pos] + 0.5 * var_x[pos]) * ndtr(d1) - strike * ndtr(d2))
        if np.any(~pos):
            call_part[~pos] = np.maximum(np.exp(proj[~pos]) - strike, 0.0)
        return lin_part + 0.5 * call_part

    return PDECase(
        case_id="black_scholes_basket_20d",
        kind="black_scholes",
        dim=dim,
        t_horizon=t_horizon,
        boundary_time=t_horizon,
        domain_lo=lo,
        domain_hi=hi,
        boundary_fn=payoff,
        exact_fn=exact_price,
        pde_params={
            "r": r,
            "drift": drift,
            "cov": cov,
            "strike": strike,
        },
        description="20D correlated Black-Scholes parabolic pricing PDE, exact closed-form basket truth",
    )


def make_nonlinear_reaction_diffusion_16d() -> PDECase:
    """16D non-separable nonlinear Allen-Cahn-type PDE with exact manufactured truth.

    Solves d_t u + nu * Delta u + u - u^3 = f(x, t) on [-1, 1]^16 x [0, 0.5], terminal u(x, T) = g(x),
    where u*(x, t) = exp(-0.4 * (T - t)) * sum_{k=0}^{7} w_k * cos(x_{2k} + 0.5 * x_{2k+1}) * sin(0.7 * x_{2k} - x_{2k+1}).
    No closed-form Cole-Hopf or Gaussian shortcut applies, preventing trivial 1.000 saturation.
    """
    dim = 16
    t_horizon = 0.5
    nu = 0.15
    w = np.linspace(0.35, 0.12, dim // 2, dtype=np.float64)
    lo = np.full(dim, -1.0, dtype=np.float64)
    hi = np.full(dim, 1.0, dtype=np.float64)

    def exact_u(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        tv = np.asarray(t, dtype=np.float64)
        decay = np.exp(-0.4 * np.maximum(0.0, t_horizon - tv))
        xe = arr[:, 0::2]
        xo = arr[:, 1::2]
        spatial = np.sum(w[None, :] * np.cos(xe + 0.5 * xo) * np.sin(0.7 * xe - xo), axis=1)
        return decay * spatial

    def g_terminal(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return exact_u(arr, np.full(len(arr), t_horizon, dtype=np.float64))

    def forcing_f(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Exact PDE residual f(x, t) = d_t u* + nu * Delta u* + u* - (u*)^3."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        tv = np.asarray(t, dtype=np.float64)
        decay = np.exp(-0.4 * np.maximum(0.0, t_horizon - tv))
        xe = arr[:, 0::2]
        xo = arr[:, 1::2]
        a = xe + 0.5 * xo
        b = 0.7 * xe - xo
        ca, sa = np.cos(a), np.sin(a)
        cb, sb = np.cos(b), np.sin(b)
        # For term g(xe, xo) = cos(a) * sin(b):
        # d^2 g / dxe^2 = (-1 - 0.49) cos(a) sin(b) - 2*0.7 sin(a) cos(b)
        # d^2 g / dxo^2 = (-0.25 - 1.0) cos(a) sin(b) + 2*0.5 sin(a) cos(b)
        # Delta_pair g  = -2.74 cos(a) sin(b) - 0.4 sin(a) cos(b)
        spatial = np.sum(w[None, :] * ca * sb, axis=1)
        lap_spatial = np.sum(w[None, :] * (-2.74 * ca * sb - 0.4 * sa * cb), axis=1)
        u = decay * spatial
        du_dt = 0.4 * u
        return du_dt + nu * decay * lap_spatial + u - (u**3)

    return PDECase(
        case_id="nonlinear_reaction_diffusion_16d",
        kind="nonlinear_reaction_diffusion",
        dim=dim,
        t_horizon=t_horizon,
        boundary_time=t_horizon,
        domain_lo=lo,
        domain_hi=hi,
        boundary_fn=g_terminal,
        exact_fn=exact_u,
        pde_params={"nu": nu, "w": w, "forcing_fn": forcing_f},
        description="16D non-separable nonlinear Allen-Cahn-type PDE with exact manufactured truth.",
    )


def build_pde_panel(*, include_nonlinear_frontier: bool = False) -> tuple[PDECase, ...]:
    """Return the Slice 6 High-D Forward PDE panel (optionally +16D nonlinear Allen-Cahn)."""
    base: list[PDECase] = [
        make_hjb_lqg_12d(),
        make_fokker_planck_ou_16d(),
        make_black_scholes_basket_20d(),
    ]
    if include_nonlinear_frontier:
        base.append(make_nonlinear_reaction_diffusion_16d())
    return tuple(base)


# ---------------------------------------------------------------------------
# Contrasting baselines, contenders, and mandatory negative control
# ---------------------------------------------------------------------------

def _cholesky_safe(mat: np.ndarray) -> np.ndarray:
    return np.linalg.cholesky(0.5 * (mat + mat.T) + 1e-12 * np.eye(mat.shape[0]))


def _ou_exact_step_matrices(a_mat: np.ndarray, sigma_mat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact transition (exp(A dt), cov_dt) for adjoint SDE dY = A(Y - mu) ds + Sigma^{1/2} dW."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (a_mat + a_mat.T))
    exp_a = (eigvecs * np.exp(eigvals * dt)) @ eigvecs.T
    sig_rot = eigvecs.T @ sigma_mat @ eigvecs
    s_sum = eigvals[:, None] + eigvals[None, :]
    # Integral_0^dt exp(s_sum * s) ds = (exp(s_sum * dt) - 1) / s_sum
    factor = np.where(np.abs(s_sum * dt) > 1e-8, np.expm1(s_sum * dt) / np.where(np.abs(s_sum) > 1e-12, s_sum, 1.0), dt)
    cov_rot = sig_rot * factor
    cov = eigvecs @ cov_rot @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    return exp_a, _cholesky_safe(cov)


def solve_naive_mc_feynman_kac(
    oracle: MeteredPDEOracle,
    rng: np.random.Generator,
    *,
    n_paths: int = 96,
) -> PDEEvaluator:
    """Crude Monte Carlo Feynman-Kac pointwise baseline (high variance in 12D-20D)."""
    kind = oracle.kind
    dim = oracle.dim
    t_h = oracle.t_horizon
    params = oracle.pde_params

    if kind == "hjb":
        def eval_hjb(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tv = np.asarray(t_eval, dtype=np.float64)
            out = np.empty(len(arr), dtype=np.float64)
            for i in range(len(arr)):
                tau = max(0.0, t_h - float(tv[i]))
                if tau <= 1e-14:
                    out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                    continue
                z = rng.normal(size=(n_paths, dim))
                x_t = arr[i][None, :] + math.sqrt(2.0 * tau) * z
                oracle.record_sde_paths(n_paths)
                g_vals = oracle.boundary_value(x_t)
                # Cole-Hopf: u = -log(mean(exp(-g)))
                out[i] = -(float(logsumexp(-g_vals)) - math.log(n_paths))
            return out
        return eval_hjb

    if kind == "fokker_planck_log":
        a_mat = np.asarray(params["A"], dtype=np.float64)
        sigma_mat = np.asarray(params["Sigma"], dtype=np.float64)
        mu = np.asarray(params["mu"], dtype=np.float64)
        tr_a = float(np.trace(a_mat))

        def eval_fp(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tv = np.asarray(t_eval, dtype=np.float64)
            out = np.empty(len(arr), dtype=np.float64)
            for i in range(len(arr)):
                ti = max(0.0, float(tv[i]))
                if ti <= 1e-14:
                    out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                    continue
                exp_a, chol = _ou_exact_step_matrices(a_mat, sigma_mat, ti)
                mean_y = mu + exp_a @ (arr[i] - mu)
                z = rng.normal(size=(n_paths, dim))
                y_t = mean_y[None, :] + z @ chol.T
                oracle.record_sde_paths(n_paths)
                lp0 = oracle.boundary_value(y_t)
                out[i] = tr_a * ti + float(logsumexp(lp0)) - math.log(n_paths)
            return out
        return eval_fp

    # black_scholes
    r = float(params["r"])
    drift = np.asarray(params["drift"], dtype=np.float64)
    cov = np.asarray(params["cov"], dtype=np.float64)
    chol_cov = _cholesky_safe(cov)

    def eval_bs(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        tv = np.asarray(t_eval, dtype=np.float64)
        out = np.empty(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            tau = max(0.0, t_h - float(tv[i]))
            if tau <= 1e-14:
                out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                continue
            z = rng.normal(size=(n_paths, dim))
            x_t = arr[i][None, :] + tau * drift[None, :] + math.sqrt(tau) * (z @ chol_cov.T)
            oracle.record_sde_paths(n_paths)
            payoffs = oracle.boundary_value(x_t)
            out[i] = math.exp(-r * tau) * float(np.mean(payoffs))
        return out
    return eval_bs


def _estimate_boundary_quadratic(
    oracle: MeteredPDEOracle,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Probe oracle.boundary_value at origin and +/- h e_i to fit a local quadratic surrogate."""
    dim = oracle.dim
    h = 0.1
    pts = np.zeros((1 + 2 * dim, dim), dtype=np.float64)
    for i in range(dim):
        pts[1 + 2 * i, i] = h
        pts[2 + 2 * i, i] = -h
    vals = oracle.boundary_value(pts)
    f0 = float(vals[0])
    grad = np.empty(dim, dtype=np.float64)
    diag_h = np.empty(dim, dtype=np.float64)
    for i in range(dim):
        fp = float(vals[1 + 2 * i])
        fm = float(vals[2 + 2 * i])
        grad[i] = (fp - fm) / (2.0 * h)
        diag_h[i] = (fp - 2.0 * f0 + fm) / (h * h)
    return f0, grad, diag_h


def solve_controlled_sde_pde(
    oracle: MeteredPDEOracle,
    rng: np.random.Generator,
    *,
    n_paths: int = 256,
) -> PDEEvaluator:
    """Variance-reduced importance-tilted / control-variate Feynman-Kac SDE solver (#28/#80).

    Uses Girsanov importance tilting (controlled drift + covariance rescaling) for HJB and
    Fokker-Planck exponential expectations, and antithetic + exact-mean linear control variates
    for Black-Scholes basket expectations.
    """
    kind = oracle.kind
    dim = oracle.dim
    t_h = oracle.t_horizon
    params = oracle.pde_params
    half = max(16, n_paths // 2)

    if kind == "hjb":
        # Fit diagonal quadratic probe of terminal cost g(x) to construct controlled Gaussian tilt
        _, g_grad0, g_diag = _estimate_boundary_quadratic(oracle)
        a_hat = np.maximum(g_diag, 1e-4)
        c_hat = -g_grad0 / a_hat

        def eval_hjb_ctrl(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tv = np.asarray(t_eval, dtype=np.float64)
            out = np.empty(len(arr), dtype=np.float64)
            for i in range(len(arr)):
                tau = max(0.0, t_h - float(tv[i]))
                if tau <= 1e-14:
                    out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                    continue
                # Optimal Girsanov Gaussian proposal for N(x, 2*tau*I) * exp(-0.5 * a_hat * (y - c_hat)^2)
                prior_var = 2.0 * tau
                post_prec = (1.0 / prior_var) + a_hat
                post_var = 1.0 / post_prec
                post_std = np.sqrt(post_var)
                post_mean = post_var * (arr[i] / prior_var + a_hat * c_hat)

                z_half = rng.normal(size=(half, dim))
                z = np.vstack([z_half, -z_half])
                y = post_mean[None, :] + z * post_std[None, :]
                oracle.record_sde_paths(len(y))
                g_vals = oracle.boundary_value(y)

                # Importance log-ratio log p_prior(y) - log q_ctrl(y)
                log_p = -0.5 * np.sum(((y - arr[i][None, :]) ** 2) / prior_var, axis=1) - 0.5 * dim * math.log(prior_var)
                log_q = -0.5 * np.sum(((y - post_mean[None, :]) ** 2) / post_var[None, :], axis=1) - 0.5 * float(np.sum(np.log(post_var)))
                log_w = -g_vals + (log_p - log_q)
                out[i] = -(float(logsumexp(log_w)) - math.log(len(y)))
            return out
        return eval_hjb_ctrl

    if kind == "fokker_planck_log":
        a_mat = np.asarray(params["A"], dtype=np.float64)
        sigma_mat = np.asarray(params["Sigma"], dtype=np.float64)
        mu = np.asarray(params["mu"], dtype=np.float64)
        m0 = np.asarray(params["m0"], dtype=np.float64)
        p0 = np.asarray(params["P0"], dtype=np.float64)
        p0_inv = np.linalg.inv(p0)
        tr_a = float(np.trace(a_mat))

        def eval_fp_ctrl(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tv = np.asarray(t_eval, dtype=np.float64)
            out = np.empty(len(arr), dtype=np.float64)
            for i in range(len(arr)):
                ti = max(0.0, float(tv[i]))
                if ti <= 1e-14:
                    out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                    continue
                exp_a, chol_p = _ou_exact_step_matrices(a_mat, sigma_mat, ti)
                cov_p = chol_p @ chol_p.T
                cov_p_inv = np.linalg.inv(cov_p)
                mean_p = mu + exp_a @ (arr[i] - mu)

                # Optimal Girsanov proposal combining transition N(mean_p, cov_p) and prior N(m0, P0)
                prec_q = cov_p_inv + p0_inv
                cov_q = np.linalg.inv(prec_q)
                chol_q = _cholesky_safe(cov_q)
                mean_q = cov_q @ (cov_p_inv @ mean_p + p0_inv @ m0)

                z_half = rng.normal(size=(half, dim))
                z = np.vstack([z_half, -z_half])
                y = mean_q[None, :] + z @ chol_q.T
                oracle.record_sde_paths(len(y))
                lp0 = oracle.boundary_value(y)

                dp = y - mean_p[None, :]
                dq = y - mean_q[None, :]
                sign_p, ld_p = np.linalg.slogdet(cov_p)
                sign_q, ld_q = np.linalg.slogdet(cov_q)
                assert sign_p > 0 and sign_q > 0
                log_p = -0.5 * np.sum((dp @ cov_p_inv) * dp, axis=1) - 0.5 * ld_p
                log_q = -0.5 * np.sum((dq @ prec_q) * dq, axis=1) - 0.5 * ld_q
                log_w = lp0 + (log_p - log_q)
                out[i] = tr_a * ti + float(logsumexp(log_w)) - math.log(len(y))
            return out
        return eval_fp_ctrl

    # black_scholes: antithetic variates + control variate on active linear exposure
    r = float(params["r"])
    drift = np.asarray(params["drift"], dtype=np.float64)
    cov = np.asarray(params["cov"], dtype=np.float64)
    chol_cov = _cholesky_safe(cov)

    # Probe boundary gradient at 0 to get linear control-variate direction w_hat
    _, g_grad0, _ = _estimate_boundary_quadratic(oracle)
    g0_val = float(oracle.boundary_value(np.zeros((1, dim)))[0])
    w_hat = g_grad0 / max(np.sum(g_grad0), 1e-8)
    w_drift = float(np.dot(w_hat, drift))
    w_var = float(w_hat @ cov @ w_hat)
    del g0_val

    def eval_bs_ctrl(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        tv = np.asarray(t_eval, dtype=np.float64)
        out = np.empty(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            tau = max(0.0, t_h - float(tv[i]))
            if tau <= 1e-14:
                out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                continue
            z_half = rng.normal(size=(half, dim))
            z = np.vstack([z_half, -z_half])
            x_t = arr[i][None, :] + tau * drift[None, :] + math.sqrt(tau) * (z @ chol_cov.T)
            oracle.record_sde_paths(len(x_t))
            payoffs = oracle.boundary_value(x_t)

            # Control variate: Y = exp(w_hat^T X_T) whose exact expectation under SDE is exp(m + 0.5 v)
            cv = np.exp(x_t @ w_hat)
            exact_cv = math.exp(float(np.dot(w_hat, arr[i])) + tau * w_drift + 0.5 * tau * w_var)
            cv_centered = cv - exact_cv
            var_cv = float(np.var(cv))
            beta_cv = float(np.cov(payoffs, cv, ddof=0)[0, 1] / var_cv) if var_cv > 1e-14 else 0.0
            adj = payoffs - beta_cv * cv_centered
            out[i] = math.exp(-r * tau) * float(np.mean(adj))
        return out
    return eval_bs_ctrl


def solve_low_rank_spectral_pde(
    oracle: MeteredPDEOracle,
    rng: np.random.Generator,
) -> PDEEvaluator:
    """Low-rank separable / spectral basis collocation PDE solver (inspired by #25/#89).

    Fits a low-rank separable / active-subspace representation from `oracle.boundary_value`
    and integrates the reduced spectral PDE operator without ever calling `exact_fn`.
    """
    kind = oracle.kind
    dim = oracle.dim
    t_h = oracle.t_horizon
    params = oracle.pde_params

    if kind == "hjb":
        # Probe separable quadratic terminal cost g(x) = g0 + sum_i (b_i x_i + 0.5 a_i x_i^2)
        g0, g_grad0, g_diag = _estimate_boundary_quadratic(oracle)
        a0 = np.maximum(g_diag, 1e-8)
        b0_vec = g_grad0.copy()

        # Solve separable Riccati ODE system in backward time tau = T - t:
        # d a_i / d tau = -2 a_i^2
        # d b_i / d tau = -2 a_i b_i
        # d c   / d tau = sum_i a_i - sum_i b_i^2
        y_init = np.concatenate([a0, b0_vec, np.array([g0], dtype=np.float64)])

        def riccati_rhs(_tau: float, state: np.ndarray) -> np.ndarray:
            a_v = state[:dim]
            b_v = state[dim : 2 * dim]
            da = -2.0 * a_v * a_v
            db = -2.0 * a_v * b_v
            dc = float(np.sum(a_v) - np.sum(b_v * b_v))
            return np.concatenate([da, db, np.array([dc], dtype=np.float64)])

        sol = solve_ivp(riccati_rhs, (0.0, t_h), y_init, method="RK45", rtol=1e-9, atol=1e-11, dense_output=True)
        assert sol.success and sol.sol is not None

        def eval_hjb_spec(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tau = np.clip(t_h - np.asarray(t_eval, dtype=np.float64), 0.0, t_h)
            states = sol.sol(tau)  # (2*dim + 1, N)
            a_t = states[:dim, :].T
            b_t = states[dim : 2 * dim, :].T
            c_t = states[2 * dim, :]
            return c_t + np.sum(b_t * arr + 0.5 * a_t * arr * arr, axis=1)
        return eval_hjb_spec

    if kind == "fokker_planck_log":
        # Spectral Gaussian-moment Galerkin projection for log-Fokker-Planck:
        # u(x, t) = -0.5 (x - m(t))^T P(t)^{-1} (x - m(t)) - 0.5 log det(2 pi P(t))
        # dm/dt = -A (m - mu),  dP/dt = -A P - P A^T + Sigma
        a_mat = np.asarray(params["A"], dtype=np.float64)
        sigma_mat = np.asarray(params["Sigma"], dtype=np.float64)
        mu = np.asarray(params["mu"], dtype=np.float64)
        m0 = np.asarray(params["m0"], dtype=np.float64)
        p0 = np.asarray(params["P0"], dtype=np.float64)

        # Verify normalization offset against oracle.boundary_value at m0
        ref_offset = float(oracle.boundary_value(m0[None, :])[0])
        _, ld0 = np.linalg.slogdet(p0)
        norm_shift = ref_offset + 0.5 * ld0

        y_init = np.concatenate([m0, p0.ravel()])

        def moment_rhs(_t: float, state: np.ndarray) -> np.ndarray:
            m_v = state[:dim]
            p_m = state[dim:].reshape((dim, dim))
            dm = -a_mat @ (m_v - mu)
            dp = -(a_mat @ p_m) - (p_m @ a_mat.T) + sigma_mat
            return np.concatenate([dm, dp.ravel()])

        sol = solve_ivp(moment_rhs, (0.0, t_h), y_init, method="RK45", rtol=1e-9, atol=1e-11, dense_output=True)
        assert sol.success and sol.sol is not None

        def eval_fp_spec(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tv = np.clip(np.asarray(t_eval, dtype=np.float64), 0.0, t_h)
            states = sol.sol(tv)  # (dim + dim^2, N)
            out = np.empty(len(arr), dtype=np.float64)
            for i in range(len(arr)):
                m_i = states[:dim, i]
                p_i = states[dim:, i].reshape((dim, dim))
                p_i = 0.5 * (p_i + p_i.T)
                _, ld = np.linalg.slogdet(p_i)
                diff = arr[i] - m_i
                quad = float(diff @ np.linalg.solve(p_i, diff))
                out[i] = norm_shift - 0.5 * ld - 0.5 * quad
            return out
        return eval_fp_spec

    # black_scholes: discover active rank-1 subspace via finite-difference boundary gradients,
    # then integrate 1D reduced parabolic PDE via Gauss-Hermite spectral quadrature!
    r = float(params["r"])
    drift = np.asarray(params["drift"], dtype=np.float64)
    cov = np.asarray(params["cov"], dtype=np.float64)

    # Active-subspace probe on boundary_value at 8 random interior points
    n_probe = 8
    probes = rng.uniform(oracle.domain_lo, oracle.domain_hi, size=(n_probe, dim))
    eps = 1e-4
    grads = np.empty((n_probe, dim), dtype=np.float64)
    for j in range(dim):
        p_plus = probes.copy()
        p_minus = probes.copy()
        p_plus[:, j] += eps
        p_minus[:, j] -= eps
        grads[:, j] = (oracle.boundary_value(p_plus) - oracle.boundary_value(p_minus)) / (2.0 * eps)
    _, _, vt = np.linalg.svd(grads, full_matrices=False)
    v1 = vt[0]
    if np.sum(v1) < 0.0:
        v1 = -v1
    # Normalize direction in log-price space: s = v1^T x
    v1 = v1 / np.linalg.norm(v1)
    v_drift = float(np.dot(v1, drift))
    v_var = float(v1 @ cov @ v1)

    # 32-point Gauss-Hermite spectral quadrature for 1D reduced heat kernel
    gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
    gh_z = math.sqrt(2.0) * gh_x
    gh_prob = gh_w / math.sqrt(math.pi)

    def eval_bs_spec(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        tv = np.asarray(t_eval, dtype=np.float64)
        out = np.empty(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            tau = max(0.0, t_h - float(tv[i]))
            if tau <= 1e-14:
                out[i] = float(oracle.boundary_value(arr[i : i + 1])[0])
                continue
            # Evaluate boundary along active subspace s + (tau*v_drift + sqrt(tau*v_var)*z) * v1
            s_vals = float(np.dot(v1, arr[i])) + tau * v_drift + math.sqrt(tau * v_var) * gh_z
            pts = np.outer(s_vals, v1)
            g_vals = oracle.boundary_value(pts)
            out[i] = math.exp(-r * tau) * float(np.dot(gh_prob, g_vals))
        return out
    return eval_bs_spec


def solve_trivial_zero_pde(
    oracle: MeteredPDEOracle,
    rng: np.random.Generator,
) -> PDEEvaluator:
    """Mandatory negative control returning constant 0.0 (MUST score 0.000 on every rung)."""
    del oracle, rng

    def eval_zero(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        del t_eval
        arr = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        return np.zeros(len(arr), dtype=np.float64)

    return eval_zero


# ---------------------------------------------------------------------------
# Referee held-out evaluation & S(b, r) scoring
# ---------------------------------------------------------------------------

def _draw_verifier_test_points(
    case: PDECase,
    rng: np.random.Generator,
    *,
    n_interior: int = 48,
    n_boundary: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fresh verifier-owned held-out interior + boundary/terminal test points."""
    if n_interior < 1:
        raise ValueError(f"n_interior must be >= 1, got {n_interior}")
    if n_boundary < 1:
        raise ValueError(f"n_boundary must be >= 1, got {n_boundary}")
    x_int = rng.uniform(case.domain_lo, case.domain_hi, size=(n_interior, case.dim))
    if case.boundary_time == 0.0:
        t_int = rng.uniform(0.1 * case.t_horizon, case.t_horizon, size=n_interior)
    else:
        t_int = rng.uniform(0.0, 0.9 * case.t_horizon, size=n_interior)
    x_bdry = rng.uniform(case.domain_lo, case.domain_hi, size=(n_boundary, case.dim))
    t_bdry = np.full(n_boundary, case.boundary_time, dtype=np.float64)
    return x_int, t_int, x_bdry, t_bdry


def _rel_l2(pred: np.ndarray, truth: np.ndarray) -> float:
    denom = float(np.linalg.norm(truth))
    if denom <= 1e-15:
        return float(np.linalg.norm(pred - truth))
    return float(np.linalg.norm(pred - truth) / denom)


def run_pde_method(
    case: PDECase,
    method_id: str,
    method_fn: PDEMethodFn,
    *,
    n_replicates: int = 4,
    n_interior: int = 48,
    n_boundary: int = 16,
    seed: int = 202660,
    verifier_seed: int | None = None,
) -> list[PDESubmission]:
    """Run `method_fn` and referee-evaluate on fresh verifier-owned held-out points.

    When `verifier_seed` is None, held-out test coordinates are drawn from OS entropy
    (`secrets.randbits(64)`) so they are independent of the solver's public `seed`.
    """
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}")
    if n_interior < 1:
        raise ValueError(f"n_interior must be >= 1, got {n_interior}")
    if n_boundary < 1:
        raise ValueError(f"n_boundary must be >= 1, got {n_boundary}")
    private_base = secrets.randbits(64) if verifier_seed is None else int(verifier_seed)
    submissions: list[PDESubmission] = []
    for r in range(n_replicates):
        oracle = MeteredPDEOracle(case)
        solver_rng = np.random.default_rng(seed + 10007 * r)
        t0 = time.perf_counter()
        try:
            evaluator = method_fn(oracle, solver_rng)
            fit_wall = time.perf_counter() - t0
            # Draw verifier-owned held-out coordinates only AFTER fitting completes.
            verifier_rng = np.random.default_rng(np.random.SeedSequence([private_base, r]))
            x_int, t_int, x_bdry, t_bdry = _draw_verifier_test_points(
                case, verifier_rng, n_interior=n_interior, n_boundary=n_boundary
            )
            x_all = np.vstack([x_int, x_bdry])
            t_all = np.concatenate([t_int, t_bdry])
            t1 = time.perf_counter()
            u_pred_all = np.asarray(evaluator(x_all, t_all), dtype=np.float64)
            eval_wall = time.perf_counter() - t1
            total_wall = fit_wall + eval_wall

            # Compute exact ground truth only after solver callbacks have returned.
            u_true_int = case.exact_fn(x_int, t_int)
            u_true_bdry = case.exact_fn(x_bdry, t_bdry)
            expected_len = n_interior + n_boundary

            if u_pred_all.shape != (expected_len,) or not np.all(np.isfinite(u_pred_all)):
                submissions.append(
                    PDESubmission(
                        case_id=case.case_id,
                        method_id=method_id,
                        run_id=r,
                        fit_wall_seconds=fit_wall,
                        eval_wall_seconds=eval_wall,
                        wall_seconds=total_wall,
                        rel_l2_err=float("inf"),
                        bdry_rel_l2_err=float("inf"),
                        status="invalid",
                        oracle_counts=oracle.counts,
                        error="non-finite or malformed evaluator output",
                    )
                )
            else:
                # Score interior and boundary independently so neither region can dilute the other.
                int_err = _rel_l2(u_pred_all[:n_interior], u_true_int)
                bdry_err = _rel_l2(u_pred_all[n_interior:], u_true_bdry)
                rel_err = max(int_err, bdry_err)
                submissions.append(
                    PDESubmission(
                        case_id=case.case_id,
                        method_id=method_id,
                        run_id=r,
                        fit_wall_seconds=fit_wall,
                        eval_wall_seconds=eval_wall,
                        wall_seconds=total_wall,
                        rel_l2_err=rel_err,
                        bdry_rel_l2_err=bdry_err,
                        status="ok",
                        oracle_counts=oracle.counts,
                    )
                )
        except Exception as exc:
            total_wall = time.perf_counter() - t0
            submissions.append(
                PDESubmission(
                    case_id=case.case_id,
                    method_id=method_id,
                    run_id=r,
                    fit_wall_seconds=total_wall,
                    eval_wall_seconds=0.0,
                    wall_seconds=total_wall,
                    rel_l2_err=float("inf"),
                    bdry_rel_l2_err=float("inf"),
                    status="crash",
                    oracle_counts=oracle.counts,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return submissions


def score_pde_benchmark(
    cases: Sequence[PDECase],
    submissions: Sequence[PDESubmission],
    *,
    budgets: Sequence[BudgetSpec] = DEFAULT_PDE_BUDGETS,
    rungs: Sequence[PDERung] = DEFAULT_PDE_RUNGS,
) -> PDEScorecard:
    """Compute per-run reliability S(b, r) and held-out relative L^2 summaries for PDEs."""
    case_map = {c.case_id: c for c in cases}
    total_w = sum(c.weight for c in cases)
    if total_w <= 0.0:
        raise ValueError("total case weight must be positive")

    methods = tuple(dict.fromkeys(s.method_id for s in submissions))
    by_mc: dict[tuple[str, str], list[PDESubmission]] = {}
    for sub in submissions:
        if sub.case_id not in case_map:
            raise ValueError(f"submission references unknown case_id={sub.case_id!r}")
        by_mc.setdefault((sub.method_id, sub.case_id), []).append(sub)

    s_table: dict[tuple[str, str, str], float] = {}
    avg_s: dict[tuple[str, str], float] = {}
    b_weight_sum = sum(b.weight for b in budgets)

    for m in methods:
        for r in rungs:
            weighted_sum = 0.0
            for b in budgets:
                score = 0.0
                for c in cases:
                    runs = by_mc.get((m, c.case_id), [])
                    if not runs:
                        continue
                    passes = sum(
                        1
                        for s in runs
                        if s.status == "ok"
                        and math.isfinite(s.rel_l2_err)
                        and s.wall_seconds <= b.max_seconds
                        and s.rel_l2_err <= r.max_rel_l2
                    )
                    score += (c.weight / total_w) * (passes / len(runs))
                s_table[(m, r.name, b.name)] = float(score)
                weighted_sum += b.weight * score
            avg_s[(m, r.name)] = float(weighted_sum / b_weight_sum)

    summaries: list[PDECaseSummary] = []
    for m in methods:
        for c in cases:
            runs = by_mc.get((m, c.case_id), [])
            ok_runs = [s for s in runs if s.status == "ok" and math.isfinite(s.rel_l2_err)]
            if ok_runs:
                errs = np.array([s.rel_l2_err for s in ok_runs], dtype=np.float64)
                bdry_errs = np.array([s.bdry_rel_l2_err for s in ok_runs], dtype=np.float64)
                med_err = float(np.median(errs))
                p90_err = float(np.quantile(errs, 0.90))
                med_bdry = float(np.median(bdry_errs))
            else:
                med_err = p90_err = med_bdry = float("nan")
            walls = np.array([s.wall_seconds for s in runs], dtype=np.float64) if runs else np.array([float("nan")])
            b_evals = np.array([s.oracle_counts.get("n_bdry_evals", 0) for s in runs], dtype=np.float64) if runs else np.array([0.0])
            sde_p = np.array([s.oracle_counts.get("n_sde_paths", 0) for s in runs], dtype=np.float64) if runs else np.array([0.0])
            summaries.append(
                PDECaseSummary(
                    method_id=m,
                    case_id=c.case_id,
                    dim=c.dim,
                    n_runs=len(runs),
                    n_ok=len(ok_runs),
                    median_rel_l2=med_err,
                    p90_rel_l2=p90_err,
                    median_bdry_rel_l2=med_bdry,
                    median_wall_s=float(np.median(walls)),
                    mean_bdry_evals=float(np.mean(b_evals)),
                    mean_sde_paths=float(np.mean(sde_p)),
                )
            )

    std_tol = next((r.max_rel_l2 for r in rungs if r.name == "Standard"), rungs[len(rungs) // 2].max_rel_l2)
    ref_budget_s = next((b.max_seconds for b in budgets if b.name == "b_std"), float(np.median([b.max_seconds for b in budgets])))
    oe_cfg = OpenEndedConfig(reference_budget_s=max(ref_budget_s, 1e-3))
    open_runs: list[OpenEndedRunScore] = []
    for sub in submissions:
        open_runs.append(
            score_open_ended_run(
                case_id=sub.case_id,
                method_id=sub.method_id,
                run_id=sub.run_id,
                status=sub.status,
                wall_seconds=sub.wall_seconds,
                normalized_error=(sub.rel_l2_err / max(std_tol, 1e-12)) if math.isfinite(sub.rel_l2_err) else None,
                n_grad=sub.oracle_counts.get("n_bdry_evals"),
                config=oe_cfg,
            )
        )
    oe_summary = aggregate_open_ended(
        methods,
        {c.case_id: c.weight for c in cases},
        open_runs,
        config=oe_cfg,
    )

    return PDEScorecard(
        budgets=tuple(budgets),
        rungs=tuple(rungs),
        methods=methods,
        s_table=s_table,
        avg_s=avg_s,
        case_summaries=tuple(summaries),
        open_ended=oe_summary,
    )


def format_pde_scorecard(card: PDEScorecard) -> str:
    """Format a PDEScorecard into markdown tables."""
    lines = ["### PDE Solution S(b, r) Per-Run Reliability Table"]
    b_headers = " | ".join(f"{b.name} ({b.max_seconds:g}s)" for b in card.budgets)
    lines.append(f"| Method | Rung (rel L2) | {b_headers} | Weighted Avg |")
    lines.append("| --- | --- | " + " | ".join(["---:"] * len(card.budgets)) + " | ---: |")
    for r in card.rungs:
        for m in card.methods:
            vals = " | ".join(f"{card.s_table[(m, r.name, b.name)]:.3f}" for b in card.budgets)
            lines.append(f"| {m} | {r.name} (≤{r.max_rel_l2:g}) | {vals} | {card.avg_s[(m, r.name)]:.3f} |")

    lines.append("")
    lines.append("### PDE Per-Case Held-Out Relative L2 Error & Wall Time")
    lines.append(
        "| Method | Case | Dim | ok/N | Med Rel L2 | p90 Rel L2 | Med Bdry L2 | Med Wall (s) | Mean Bdry Evals | Mean SDE Paths |"
    )
    lines.append("| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in card.case_summaries:
        rel_s = f"{s.median_rel_l2:.4e}" if math.isfinite(s.median_rel_l2) else "n/a"
        p90_s = f"{s.p90_rel_l2:.4e}" if math.isfinite(s.p90_rel_l2) else "n/a"
        bdry_s = f"{s.median_bdry_rel_l2:.4e}" if math.isfinite(s.median_bdry_rel_l2) else "n/a"
        lines.append(
            f"| {s.method_id} | {s.case_id} | {s.dim} | {s.n_ok}/{s.n_runs} | "
            f"{rel_s} | {p90_s} | {bdry_s} | {s.median_wall_s:.4f} | "
            f"{s.mean_bdry_evals:.0f} | {s.mean_sde_paths:.0f} |"
        )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_PDE_BUDGETS",
    "DEFAULT_PDE_RUNGS",
    "MeteredPDEOracle",
    "PDECase",
    "PDECaseSummary",
    "PDEEvaluator",
    "PDEKind",
    "PDEMethodFn",
    "PDERung",
    "PDEScorecard",
    "PDESubmission",
    "PDE_CONTRACT",
    "build_pde_panel",
    "format_pde_scorecard",
    "make_black_scholes_basket_20d",
    "make_fokker_planck_ou_16d",
    "make_hjb_lqg_12d",
    "run_pde_method",
    "score_pde_benchmark",
    "solve_controlled_sde_pde",
    "solve_low_rank_spectral_pde",
    "solve_naive_mc_feynman_kac",
    "solve_trivial_zero_pde",
]
