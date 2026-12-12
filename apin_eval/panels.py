"""Core and Frontier CPU benchmark panels for apin v3 (Slice 1).

Implements V3_SPEC Section 3.2:
- **Core Suite:** Common applied posteriors (real shipped Stan posteriors from `models/`:
  `blr`, `eight_schools_noncentered`, `gp_regr`, `garch11`, `low_dim_gauss_mix`) plus fast
  exact-truth applied variants (`exact_corr_gauss_8d`, `exact_blr_5d`) so unit tests run
  without CmdStan compilation.
- **Frontier Suite:** Declared structural difficulties—separated multimodality
  (`exact_multimodal_4d`, `exact_bimodal_2d`), heavy tails with infinite variance
  (`exact_student_t_4d`, nu=1.5, `finite_variance=False`), extreme funnel curvature
  (`exact_funnel_10d`, `eight_schools_centered`), and stiff ODEs (`lotka_volterra`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, ndtr
from scipy.stats import t as student_t_dist

from .contracts import TaskContract, WorkloadSpec
from .metrics import (
    CoordinateRef,
    funnel_deep_neck_joint_query,
    funnel_neck_mass_query,
    funnel_neck_query,
    funnel_neck_spread_query,
    mode_occupancy_query,
    tail_exceedance_query,
    weighted_spearman_corr,
)
from .mmd import calibrate_mmd
from .scorer import CaseSpec
from .slice0 import (
    ExactBimodalTarget,
    build_exact_bimodal_case,
    build_stan_case,
)

PanelSuite = Literal["core", "frontier"]

CORE_STAN_MODELS: tuple[str, ...] = (
    "blr",
    "eight_schools_noncentered",
    "gp_regr",
    "garch11",
    "low_dim_gauss_mix",
)

FRONTIER_STAN_MODELS: tuple[str, ...] = (
    "eight_schools_centered",
    "lotka_volterra",
)


@dataclass(frozen=True)
class PanelCase:
    """One registered benchmark case in the Core or Frontier panel."""

    suite: PanelSuite
    case_id: str
    difficulty: str
    target: Any
    case_spec: CaseSpec
    is_stan: bool = False
    postprocess: Callable[[np.ndarray, np.ndarray | None, dict[str, int]], tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]] | None = None

    def eval_unconstrained(
        self,
        u_draws: np.ndarray,
        log_weights: np.ndarray | None,
        counts: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]:
        if self.postprocess is not None:
            return self.postprocess(u_draws, log_weights, counts)
        return u_draws, log_weights, None, counts


# ---------------------------------------------------------------------------
# Core exact-truth targets (fast unit-testable, zero Stan compilation)
# ---------------------------------------------------------------------------


def _gaussian_spearman_corr(cov: np.ndarray) -> np.ndarray:
    """Exact Spearman rank correlation matrix for a multivariate Gaussian (Kruskal's identity)."""
    c = np.asarray(cov, dtype=np.float64)
    sd = np.sqrt(np.maximum(np.diag(c), 0.0))
    denom = np.outer(sd, sd)
    r_p = np.where(denom > 0.0, c / np.where(denom > 0.0, denom, 1.0), 0.0)
    r_s = (6.0 / math.pi) * np.arcsin(np.clip(0.5 * r_p, -1.0, 1.0))
    r_s = 0.5 * (r_s + r_s.T)
    np.fill_diagonal(r_s, 1.0)
    return r_s


_MULTIMODAL_4D_SPEARMAN: np.ndarray = np.array(
    [
        [1.0, 0.85370, 0.05770, -0.05770],
        [0.85370, 1.0, 0.05770, -0.05770],
        [0.05770, 0.05770, 1.0, -0.47751],
        [-0.05770, -0.05770, -0.47751, 1.0],
    ],
    dtype=np.float64,
)

_STUDENT_T_4D_NU15_SPEARMAN: np.ndarray = np.array(
    [
        [1.0, 0.44818, 0.22157, 0.11015],
        [0.44818, 1.0, 0.44818, 0.22157],
        [0.22157, 0.44818, 1.0, 0.44818],
        [0.11015, 0.22157, 0.44818, 1.0],
    ],
    dtype=np.float64,
)


class ExactCorrelatedGaussianTarget:
    """8D correlated Gaussian with AR(1) rho=0.85 and heterogeneous scales."""

    def __init__(self, dim: int = 8, rho: float = 0.85) -> None:
        self.dim = int(dim)
        self.rho = float(rho)
        idx = np.arange(self.dim)
        corr = self.rho ** np.abs(idx[:, None] - idx[None, :])
        scales = np.geomspace(0.4, 2.5, self.dim)
        self.mean = np.linspace(-1.0, 1.0, self.dim)
        self.cov = (scales[:, None] * corr) * scales[None, :]
        self.sd = np.sqrt(np.diag(self.cov))
        self.chol = np.linalg.cholesky(self.cov)
        self.prec = np.linalg.inv(self.cov)
        sign, logdet = np.linalg.slogdet(self.cov)
        assert sign > 0
        self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(logdet))

    def log_density(self, theta: np.ndarray) -> float:
        d = np.asarray(theta, dtype=np.float64) - self.mean
        return float(self.log_norm - 0.5 * float(d @ self.prec @ d))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        d = np.asarray(theta, dtype=np.float64) - self.mean
        pd = self.prec @ d
        return float(self.log_norm - 0.5 * float(d @ pd)), -pd

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        d = np.asarray(thetas, dtype=np.float64) - self.mean[None, :]
        pd = d @ self.prec.T
        return self.log_norm - 0.5 * np.sum(d * pd, axis=1)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(thetas, dtype=np.float64) - self.mean[None, :]
        pd = d @ self.prec.T
        return self.log_norm - 0.5 * np.sum(d * pd, axis=1), -pd

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.mean[None, :] + rng.standard_normal((n, self.dim)) @ self.chol.T


def build_exact_corr_gauss_case(
    *,
    dim: int = 8,
    weight: float = 1.0,
    eval_n_draws: int = 600,
    n_calib_runs: int = 16,
    seed: int = 3001,
) -> PanelCase:
    target = ExactCorrelatedGaussianTarget(dim=dim)
    coord_refs = tuple(
        CoordinateRef(
            name=f"x.{j}",
            finite_variance=True,
            mean=float(target.mean[j]),
            sd=float(target.sd[j]),
            cdf_fn=lambda v, m=float(target.mean[j]), s=float(target.sd[j]): float(ndtr((v - m) / s)),
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
        for j in range(dim)
    )
    rng = np.random.default_rng(seed)
    ref_calib = target.sample_exact(rng, 800)
    ref_eval = target.sample_exact(rng, 800)
    shift = np.zeros(dim, dtype=np.float64)
    shift[0] = 0.5 * float(target.sd[0])
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n),
        defect_sampler=lambda r, n: target.sample_exact(r, n) + shift[None, :],
        defect_description="0.5-SD shift on x.0",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.05,
        min_power=0.80,
        seed=seed + 1,
    )
    case = CaseSpec(
        case_id=f"exact_corr_gauss_{dim}d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=(),
        mmd_calibration=mmd_cal,
        ref_corr=_gaussian_spearman_corr(target.cov),
        corr_mcse=0.0,
    )
    return PanelCase(
        suite="core",
        case_id=case.case_id,
        difficulty="correlated_gaussian",
        target=target,
        case_spec=case,
        is_stan=False,
    )


class ExactConjugateBLRTarget:
    """5D conjugate Bayesian linear regression with closed-form Gaussian posterior."""

    def __init__(self, dim: int = 5, n_obs: int = 80, seed: int = 17) -> None:
        self.dim = int(dim)
        rng = np.random.default_rng(seed)
        idx = np.arange(self.dim)
        chol_x = np.linalg.cholesky(0.6 ** np.abs(idx[:, None] - idx[None, :]))
        self.X = rng.standard_normal((n_obs, self.dim)) @ chol_x.T
        beta_true = np.linspace(-1.2, 1.2, self.dim)
        self.sigma = 1.0
        self.y = self.X @ beta_true + rng.normal(0.0, self.sigma, size=n_obs)
        prior_prec = np.eye(self.dim) / 4.0
        self.prec = prior_prec + (self.X.T @ self.X) / (self.sigma ** 2)
        self.cov = np.linalg.inv(self.prec)
        self.mean = self.cov @ ((self.X.T @ self.y) / (self.sigma ** 2))
        self.sd = np.sqrt(np.diag(self.cov))
        self.chol = np.linalg.cholesky(self.cov)
        sign, logdet = np.linalg.slogdet(self.cov)
        assert sign > 0
        self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(logdet))

    def log_density(self, theta: np.ndarray) -> float:
        d = np.asarray(theta, dtype=np.float64) - self.mean
        return float(self.log_norm - 0.5 * float(d @ self.prec @ d))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        d = np.asarray(theta, dtype=np.float64) - self.mean
        pd = self.prec @ d
        return float(self.log_norm - 0.5 * float(d @ pd)), -pd

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        d = np.asarray(thetas, dtype=np.float64) - self.mean[None, :]
        pd = d @ self.prec.T
        return self.log_norm - 0.5 * np.sum(d * pd, axis=1)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(thetas, dtype=np.float64) - self.mean[None, :]
        pd = d @ self.prec.T
        return self.log_norm - 0.5 * np.sum(d * pd, axis=1), -pd

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.mean[None, :] + rng.standard_normal((n, self.dim)) @ self.chol.T


def build_exact_blr_case(
    *,
    weight: float = 1.0,
    eval_n_draws: int = 600,
    n_calib_runs: int = 16,
    seed: int = 3002,
) -> PanelCase:
    target = ExactConjugateBLRTarget(dim=5, n_obs=80, seed=17)
    coord_refs = tuple(
        CoordinateRef(
            name=f"beta.{j + 1}",
            finite_variance=True,
            mean=float(target.mean[j]),
            sd=float(target.sd[j]),
            cdf_fn=lambda v, m=float(target.mean[j]), s=float(target.sd[j]): float(ndtr((v - m) / s)),
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
        for j in range(target.dim)
    )
    rng = np.random.default_rng(seed)
    ref_calib = target.sample_exact(rng, 800)
    ref_eval = target.sample_exact(rng, 800)
    shift = np.zeros(target.dim, dtype=np.float64)
    shift[0] = 0.5 * float(target.sd[0])
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n),
        defect_sampler=lambda r, n: target.sample_exact(r, n) + shift[None, :],
        defect_description="0.5-SD shift on beta.1",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.05,
        min_power=0.80,
        seed=seed + 1,
    )
    case = CaseSpec(
        case_id="exact_blr_5d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=(),
        mmd_calibration=mmd_cal,
        ref_corr=_gaussian_spearman_corr(target.cov),
        corr_mcse=0.0,
    )
    return PanelCase(
        suite="core",
        case_id=case.case_id,
        difficulty="regression",
        target=target,
        case_spec=case,
        is_stan=False,
    )


# ---------------------------------------------------------------------------
# Frontier exact-truth targets (multimodal, heavy-tailed nu=1.5, 10D funnel)
# ---------------------------------------------------------------------------


class ExactMultimodal4DTarget:
    """3-mode separated 4D Gaussian mixture with asymmetric weights (0.45, 0.35, 0.20)."""

    dim: int = 4
    weights: np.ndarray = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    log_weights: np.ndarray = np.log(np.array([0.45, 0.35, 0.20], dtype=np.float64))
    centers: np.ndarray = np.array(
        [
            [-3.5, -3.5, 0.0, 0.0],
            [3.5, 3.5, 0.0, 0.0],
            [0.0, 0.0, 4.0, -4.0],
        ],
        dtype=np.float64,
    )
    scale: float = 0.9

    def __init__(self) -> None:
        self.var = self.scale ** 2
        self.inv_var = 1.0 / self.var
        self.log_norm = -0.5 * self.dim * math.log(2.0 * math.pi * self.var)
        self.mean = np.sum(self.weights[:, None] * self.centers, axis=0)
        second = np.sum(self.weights[:, None] * (self.var + self.centers ** 2), axis=0)
        self.sd = np.sqrt(second - self.mean ** 2)

    def log_density(self, theta: np.ndarray) -> float:
        x = np.asarray(theta, dtype=np.float64)
        diff = x[None, :] - self.centers
        lps = self.log_weights + self.log_norm - 0.5 * self.inv_var * np.sum(diff * diff, axis=1)
        return float(logsumexp(lps))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        diff = x[None, :] - self.centers
        lps = self.log_weights + self.log_norm - 0.5 * self.inv_var * np.sum(diff * diff, axis=1)
        lse = float(logsumexp(lps))
        resp = np.exp(lps - lse)
        grad = -self.inv_var * np.sum(resp[:, None] * diff, axis=0)
        return lse, grad

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        x = np.asarray(thetas, dtype=np.float64)
        diff = x[:, None, :] - self.centers[None, :, :]
        lps = self.log_weights[None, :] + self.log_norm - 0.5 * self.inv_var * np.sum(diff * diff, axis=2)
        return logsumexp(lps, axis=1)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(thetas, dtype=np.float64)
        diff = x[:, None, :] - self.centers[None, :, :]
        lps = self.log_weights[None, :] + self.log_norm - 0.5 * self.inv_var * np.sum(diff * diff, axis=2)
        lse = logsumexp(lps, axis=1)
        resp = np.exp(lps - lse[:, None])
        grads = -self.inv_var * np.sum(resp[:, :, None] * diff, axis=1)
        return lse, grads

    def sample_exact(self, rng: np.random.Generator, n: int, weights: np.ndarray | None = None) -> np.ndarray:
        w = self.weights if weights is None else np.asarray(weights, dtype=np.float64)
        comp = rng.choice(len(w), size=n, p=w)
        return self.centers[comp] + rng.normal(0.0, self.scale, size=(n, self.dim))


def build_exact_multimodal_4d_case(
    *,
    weight: float = 1.0,
    eval_n_draws: int = 600,
    n_calib_runs: int = 64,
    seed: int = 3010,
) -> PanelCase:
    target = ExactMultimodal4DTarget()
    coord_refs = tuple(
        CoordinateRef(
            name=f"x.{j}",
            finite_variance=True,
            mean=float(target.mean[j]),
            sd=float(target.sd[j]),
            cdf_fn=lambda v, jj=j: float(
                np.sum(target.weights * ndtr((v - target.centers[:, jj]) / target.scale))
            ),
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
        for j in range(target.dim)
    )
    queries = tuple(
        mode_occupancy_query(f"mode_{k}_mass", target.centers, mode_index=k, target_mass=float(target.weights[k]))
        for k in range(len(target.weights))
    )
    rng = np.random.default_rng(seed)
    ref_calib = target.sample_exact(rng, 1200)
    ref_eval = target.sample_exact(rng, 1200)
    shifted_w = np.array([0.55, 0.30, 0.15], dtype=np.float64)
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n),
        defect_sampler=lambda r, n: target.sample_exact(r, n, weights=shifted_w),
        defect_description="10pp mode-mass shift (0.55/0.30/0.15 instead of 0.45/0.35/0.20)",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.01,
        min_power=0.80,
        seed=seed + 1,
    )
    case = CaseSpec(
        case_id="exact_multimodal_4d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=queries,
        mmd_calibration=mmd_cal,
        ref_corr=_MULTIMODAL_4D_SPEARMAN.copy(),
        corr_mcse=0.002,
    )
    return PanelCase(
        suite="frontier",
        case_id=case.case_id,
        difficulty="separated_multimodal",
        target=target,
        case_spec=case,
        is_stan=False,
    )


class ExactHeavyTailStudentT:
    """4D multivariate Student-t with nu=1.5 (infinite variance, finite_variance=False).

    Tests V3_SPEC Section 3.3 moment-safe scoring: median/IQR/quantile-probability
    error + tail exceedance + bounded-kernel asinh-MMD.
    """

    def __init__(self, dim: int = 4, nu: float = 1.5, rho: float = 0.5) -> None:
        self.dim = int(dim)
        self.nu = float(nu)
        idx = np.arange(self.dim)
        self.scale_mat = rho ** np.abs(idx[:, None] - idx[None, :])
        self.chol = np.linalg.cholesky(self.scale_mat)
        self.prec = np.linalg.inv(self.scale_mat)
        sign, logdet = np.linalg.slogdet(self.scale_mat)
        assert sign > 0
        self.log_norm = (
            float(gammaln(0.5 * (self.nu + self.dim)))
            - float(gammaln(0.5 * self.nu))
            - 0.5 * self.dim * math.log(self.nu * math.pi)
            - 0.5 * float(logdet)
        )
        # Marginal of multivariate t(nu, 0, Sigma) with unit diagonal is univariate t(nu)
        self.marginal_iqr = float(student_t_dist.ppf(0.75, df=self.nu) - student_t_dist.ppf(0.25, df=self.nu))

    def log_density(self, theta: np.ndarray) -> float:
        x = np.asarray(theta, dtype=np.float64)
        q = float(x @ self.prec @ x)
        return float(self.log_norm - 0.5 * (self.nu + self.dim) * math.log1p(q / self.nu))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        px = self.prec @ x
        q = float(x @ px)
        lp = float(self.log_norm - 0.5 * (self.nu + self.dim) * math.log1p(q / self.nu))
        grad = -((self.nu + self.dim) / (self.nu + q)) * px
        return lp, grad

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        x = np.asarray(thetas, dtype=np.float64)
        px = x @ self.prec.T
        q = np.sum(x * px, axis=1)
        return self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(thetas, dtype=np.float64)
        px = x @ self.prec.T
        q = np.sum(x * px, axis=1)
        lps = self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)
        grads = -((self.nu + self.dim) / (self.nu + q))[:, None] * px
        return lps, grads

    def sample_exact(self, rng: np.random.Generator, n: int, scale_mult: float = 1.0) -> np.ndarray:
        z = rng.standard_normal((n, self.dim)) @ self.chol.T
        g = rng.chisquare(self.nu, size=n) / self.nu
        return (z / np.sqrt(g)[:, None]) * scale_mult


def build_exact_student_t_case(
    *,
    dim: int = 4,
    nu: float = 1.5,
    weight: float = 1.0,
    eval_n_draws: int = 600,
    n_calib_runs: int = 64,
    seed: int = 3020,
) -> PanelCase:
    target = ExactHeavyTailStudentT(dim=dim, nu=nu)
    coord_refs = tuple(
        CoordinateRef(
            name=f"t.{j}",
            finite_variance=False,
            median=0.0,
            iqr=target.marginal_iqr,
            cdf_fn=lambda v, df=nu: float(student_t_dist.cdf(v, df=df)),
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
        for j in range(dim)
    )
    tail_thr = float(student_t_dist.ppf(0.95, df=nu))
    queries = (
        tail_exceedance_query("upper_tail_p95", coord_idx=0, threshold=tail_thr, target_prob=0.05, upper=True),
        tail_exceedance_query("lower_tail_p05", coord_idx=0, threshold=-tail_thr, target_prob=0.05, upper=False),
    )
    rng = np.random.default_rng(seed)
    ref_calib = target.sample_exact(rng, 1200)
    ref_eval = target.sample_exact(rng, 1200)
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n, scale_mult=1.0),
        defect_sampler=lambda r, n: target.sample_exact(r, n, scale_mult=0.55),
        defect_description="tail under-dispersion (0.55x scale collapse on heavy-tailed t_1.5)",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.01,
        min_power=0.80,
        seed=seed + 1,
    )
    if dim == 4 and math.isclose(nu, 1.5):
        ref_corr = _STUDENT_T_4D_NU15_SPEARMAN.copy()
        corr_mcse = 0.002
    else:
        rng_corr = np.random.default_rng(seed + 777)
        ref_corr = weighted_spearman_corr(target.sample_exact(rng_corr, 50_000))
        corr_mcse = 0.0045
    case = CaseSpec(
        case_id=f"exact_student_t_{dim}d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=queries,
        mmd_calibration=mmd_cal,
        ref_corr=ref_corr,
        corr_mcse=corr_mcse,
    )
    return PanelCase(
        suite="frontier",
        case_id=case.case_id,
        difficulty="heavy_tail_infinite_variance",
        target=target,
        case_spec=case,
        is_stan=False,
    )


class ExactFunnel10DTarget:
    """Neal's 10D centered funnel: v ~ N(0, 3^2), x_1..9 | v ~ N(0, exp(v)).

    Coordinate 0 is `v` (log-variance); coordinates 1..9 are `x_1..9`.
    """

    def __init__(self, dim: int = 10, v_sd: float = 3.0) -> None:
        if dim < 2:
            raise ValueError("funnel dim must be >= 2")
        self.dim = int(dim)
        self.v_sd = float(v_sd)
        self.v_var = self.v_sd ** 2
        self.n_children = self.dim - 1
        self._log_norm_v = -0.5 * math.log(2.0 * math.pi * self.v_var)
        self._half_log_2pi = 0.5 * math.log(2.0 * math.pi)
        # Exact marginal SD of x_i: E[x_i^2] = E[exp(v)] = exp(0.5 * v_var)
        self.x_marginal_sd = math.exp(0.25 * self.v_var)

    def log_density(self, theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        v = float(th[0])
        if abs(v) > 60.0:
            return -math.inf
        xs = th[1:]
        inv_ev = math.exp(-v)
        lp_v = self._log_norm_v - 0.5 * (v * v) / self.v_var
        lp_x = -self.n_children * (self._half_log_2pi + 0.5 * v) - 0.5 * inv_ev * float(np.sum(xs * xs))
        return float(lp_v + lp_x)

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64)
        v = float(th[0])
        if abs(v) > 60.0:
            return -math.inf, np.full(self.dim, math.nan, dtype=np.float64)
        xs = th[1:]
        inv_ev = math.exp(-v)
        sq = float(np.sum(xs * xs))
        lp_v = self._log_norm_v - 0.5 * (v * v) / self.v_var
        lp_x = -self.n_children * (self._half_log_2pi + 0.5 * v) - 0.5 * inv_ev * sq
        grad = np.empty(self.dim, dtype=np.float64)
        grad[0] = -v / self.v_var - 0.5 * self.n_children + 0.5 * inv_ev * sq
        grad[1:] = -inv_ev * xs
        return float(lp_v + lp_x), grad

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        th = np.asarray(thetas, dtype=np.float64)
        v = th[:, 0]
        xs = th[:, 1:]
        safe_v = np.clip(v, -60.0, 60.0)
        inv_ev = np.exp(-safe_v)
        sq = np.sum(xs * xs, axis=1)
        lp = (
            self._log_norm_v
            - 0.5 * (safe_v * safe_v) / self.v_var
            - self.n_children * (self._half_log_2pi + 0.5 * safe_v)
            - 0.5 * inv_ev * sq
        )
        return np.where(np.abs(v) <= 60.0, lp, -math.inf)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.asarray(thetas, dtype=np.float64)
        v = th[:, 0]
        xs = th[:, 1:]
        safe_v = np.clip(v, -60.0, 60.0)
        inv_ev = np.exp(-safe_v)
        sq = np.sum(xs * xs, axis=1)
        lp = (
            self._log_norm_v
            - 0.5 * (safe_v * safe_v) / self.v_var
            - self.n_children * (self._half_log_2pi + 0.5 * safe_v)
            - 0.5 * inv_ev * sq
        )
        grads = np.empty_like(th)
        grads[:, 0] = -safe_v / self.v_var - 0.5 * self.n_children + 0.5 * inv_ev * sq
        grads[:, 1:] = -inv_ev[:, None] * xs
        bad = np.abs(v) > 60.0
        if np.any(bad):
            lp = np.where(bad, -math.inf, lp)
            grads[bad] = math.nan
        return lp, grads

    def sample_exact(self, rng: np.random.Generator, n: int, *, neck_truncate: float | None = None) -> np.ndarray:
        v = rng.normal(0.0, self.v_sd, size=n)
        if neck_truncate is not None:
            v = np.maximum(v, neck_truncate)
        xs = rng.standard_normal((n, self.n_children)) * np.exp(0.5 * v)[:, None]
        return np.column_stack([v, xs])


def build_exact_funnel_10d_case(
    *,
    dim: int = 10,
    weight: float = 1.0,
    eval_n_draws: int = 600,
    n_calib_runs: int = 64,
    seed: int = 3030,
) -> PanelCase:
    target = ExactFunnel10DTarget(dim=dim, v_sd=3.0)
    v_sd = target.v_sd

    # Exact 1D quadrature for marginal CDF F_x(u) = E_v[Phi(u * exp(-v/2))] to < 1e-14 accuracy:
    # 256-node Gauss-Legendre on z = v / v_sd in [-10, 10] (excluded tail mass < 1.5e-23).
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(256)
    z_nodes = 10.0 * gl_nodes
    phi_weights = 10.0 * gl_weights * (np.exp(-0.5 * z_nodes * z_nodes) / math.sqrt(2.0 * math.pi))
    exp_neg_half_v = np.exp(-0.5 * v_sd * z_nodes)

    def x_cdf_fn(val: float) -> float:
        return float(np.dot(phi_weights, ndtr(float(val) * exp_neg_half_v)))

    x_q75 = float(brentq(lambda u: x_cdf_fn(u) - 0.75, 0.0, 20.0, xtol=1e-14))
    x_q95 = float(brentq(lambda u: x_cdf_fn(u) - 0.95, 0.0, 200.0, xtol=1e-14))
    x_iqr = 2.0 * x_q75

    # Coordinate 0 (v): exact N(0, 3^2). Coordinates 1..9: scale-mixture kurtosis 3*exp(9) ~ 24,309,
    # so mark finite_variance=False for robust median/IQR/tail scoring using exact 1D-quadrature CDF.
    coord_refs: list[CoordinateRef] = [
        CoordinateRef(
            name="v",
            finite_variance=True,
            mean=0.0,
            sd=v_sd,
            cdf_fn=lambda val, s=v_sd: float(ndtr(val / s)),
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
    ]
    for j in range(1, dim):
        coord_refs.append(
            CoordinateRef(
                name=f"x.{j}",
                finite_variance=False,
                median=0.0,
                iqr=x_iqr,
                q05=-x_q95,
                q95=x_q95,
                cdf_fn=x_cdf_fn,
                mean_mcse=0.0,
                spread_mcse=0.0,
                tail_mcse=0.0,
            )
        )

    # Statistically well-powered, exact analytical neck queries (computed to < 1e-14 via 1D quadrature):
    # - funnel_neck_mass:       P(v < -3) = Phi(-3 / v_sd)
    # - funnel_neck_joint_prob: P(v < -3, |x.1| < 0.25)
    # - funnel_deep_neck_joint: P(v < -2, ||x||_inf < 1.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    neck_mass_prob = float(ndtr(-3.0 / v_sd))
    neck_joint_prob, _ = quad(
        lambda z: inv_sqrt_2pi * math.exp(-0.5 * z * z) * (2.0 * float(ndtr(0.25 * math.exp(-0.5 * v_sd * z))) - 1.0),
        -12.0,
        -3.0 / v_sd,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    deep_neck_prob, _ = quad(
        lambda z: inv_sqrt_2pi
        * math.exp(-0.5 * z * z)
        * ((2.0 * float(ndtr(1.0 * math.exp(-0.5 * v_sd * z))) - 1.0) ** target.n_children),
        -12.0,
        -2.0 / v_sd,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    queries = (
        funnel_neck_mass_query(
            "funnel_neck_mass",
            scale_idx=0,
            scale_threshold=-3.0,
            target_prob=neck_mass_prob,
            mcse=0.0,
        ),
        funnel_neck_query(
            "funnel_neck_joint_prob",
            scale_idx=0,
            child_idx=1,
            scale_threshold=-3.0,
            child_abs_threshold=0.25,
            target_prob=float(neck_joint_prob),
            mcse=0.0,
        ),
        funnel_deep_neck_joint_query(
            "funnel_deep_neck_joint",
            scale_idx=0,
            child_indices=tuple(range(1, dim)),
            scale_threshold=-2.0,
            child_abs_threshold=1.0,
            target_prob=float(deep_neck_prob),
            mcse=0.0,
        ),
    )

    rng = np.random.default_rng(seed)
    ref_calib = target.sample_exact(rng, 1200)
    ref_eval = target.sample_exact(rng, 1200)
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n),
        defect_sampler=lambda r, n: target.sample_exact(r, n, neck_truncate=-1.5),
        defect_description="funnel neck truncation at v >= -1.5 (classic centered-NUTS bias)",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.01,
        min_power=0.80,
        seed=seed + 1,
    )
    case = CaseSpec(
        case_id=f"exact_funnel_{dim}d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=tuple(coord_refs),
        queries=queries,
        mmd_calibration=mmd_cal,
        ref_corr=np.eye(dim, dtype=np.float64),
        corr_mcse=0.0,
    )
    return PanelCase(
        suite="frontier",
        case_id=case.case_id,
        difficulty="centered_funnel",
        target=target,
        case_spec=case,
        is_stan=False,
    )


# ---------------------------------------------------------------------------
# Stan Panel Wrapper & Combined Core + Frontier Builders
# ---------------------------------------------------------------------------


def _wrap_stan_panel_case(
    model_name: str,
    *,
    suite: PanelSuite,
    difficulty: str,
    weight: float = 1.0,
    eval_n_draws: int = 800,
    seed: int = 2027,
) -> PanelCase:
    from harness import reference

    stan_target, case = build_stan_case(
        model_name,
        weight=weight,
        eval_n_draws=eval_n_draws,
        seed=seed,
    )
    # Verify reference halves agreement on certified quantities (V3_SPEC Section 3.2):
    # `load_stan_target` validates reference halves; check that split-half disagreement
    # does not dispute any certified coordinate mean/sd/quantile used by this case.
    disputed_mask = reference.disputed(stan_target.ref)
    if np.any(disputed_mask):
        bad_idx = np.flatnonzero(np.any(disputed_mask, axis=1))
        bad_names = [stan_target.ref.series[int(i)] for i in bad_idx[:5]]
        raise ValueError(
            f"{model_name}: shipped reference has split-half disputes on {bad_names}; "
            "cannot certify gold reference for v3 scoring"
        )

    def _postprocess(
        u_draws: np.ndarray,
        lw: np.ndarray | None,
        counts: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]:
        c_map = stan_target.constrain_draws(u_draws, names=stan_target.ref.names)
        c_mat = np.column_stack([c_map[n] for n in stan_target.ref.names])
        lp_vals = stan_target.scoring_lp(u_draws)
        return c_mat, lw, lp_vals, counts

    return PanelCase(
        suite=suite,
        case_id=case.case_id,
        difficulty=difficulty,
        target=stan_target,
        case_spec=case,
        is_stan=True,
        postprocess=_postprocess,
    )


_STAN_DIFFICULTY: dict[str, str] = {
    "blr": "regression",
    "eight_schools_noncentered": "hierarchical_noncentered",
    "gp_regr": "gaussian_process",
    "garch11": "time_series_garch",
    "low_dim_gauss_mix": "mild_mixture",
    "eight_schools_centered": "centered_funnel_stan",
    "lotka_volterra": "stiff_ode",
}


def build_core_panel(
    *,
    include_stan: bool = True,
    stan_models: Sequence[str] = CORE_STAN_MODELS,
    include_exact: bool = True,
    seed: int = 3100,
) -> list[PanelCase]:
    """Build the Core CPU panel (applied posteriors + fast exact-truth variants)."""
    cases: list[PanelCase] = []
    if include_exact:
        cases.append(build_exact_corr_gauss_case(seed=seed))
        cases.append(build_exact_blr_case(seed=seed + 10))
    if include_stan:
        for i, name in enumerate(stan_models):
            cases.append(
                _wrap_stan_panel_case(
                    name,
                    suite="core",
                    difficulty=_STAN_DIFFICULTY.get(name, "applied_stan"),
                    seed=seed + 100 + i * 10,
                )
            )
    return _normalize_panel_weights(cases)


def build_frontier_panel(
    *,
    include_stan: bool = True,
    stan_models: Sequence[str] = FRONTIER_STAN_MODELS,
    include_exact: bool = True,
    seed: int = 3200,
) -> list[PanelCase]:
    """Build the Frontier CPU panel (multimodal, heavy-tail nu=1.5, funnel, stiff ODE)."""
    cases: list[PanelCase] = []
    if include_exact:
        cases.append(_build_frontier_bimodal_case(seed=seed))
        cases.append(build_exact_multimodal_4d_case(seed=seed + 10))
        cases.append(build_exact_student_t_case(seed=seed + 20))
        cases.append(build_exact_funnel_10d_case(seed=seed + 30))
    if include_stan:
        for i, name in enumerate(stan_models):
            cases.append(
                _wrap_stan_panel_case(
                    name,
                    suite="frontier",
                    difficulty=_STAN_DIFFICULTY.get(name, "frontier_stan"),
                    seed=seed + 100 + i * 10,
                )
            )
    return _normalize_panel_weights(cases)


def _build_frontier_bimodal_case(*, seed: int) -> PanelCase:
    bimodal_target, bimodal_spec = build_exact_bimodal_case(
        weight=1.0,
        eval_n_draws=600,
        n_calib_runs=64,
        seed=seed,
    )
    return PanelCase(
        suite="frontier",
        case_id=bimodal_spec.case_id,
        difficulty="separated_bimodal",
        target=bimodal_target,
        case_spec=bimodal_spec,
        is_stan=False,
    )


def _build_ill_cond_100d(*, seed: int) -> PanelCase:
    from .manifests import (
        build_ill_cond_gaussian_100d_case,  # manifests imports this module
    )

    return build_ill_cond_gaussian_100d_case(seed=seed)


def _build_student_t_mix_10d(*, seed: int) -> PanelCase:
    from .manifests import build_student_t_mix_10d_case  # manifests imports this module

    return build_student_t_mix_10d_case(seed=seed)


@dataclass(frozen=True)
class FrontierBoardSpec:
    """One launch Frontier board: a public suite name, its display label, and its exact-truth cases."""

    suite: str
    label: str
    case_ids: tuple[str, ...]


# Canonical 6-geometry Frontier: case_id -> (builder, seed offset from the panel seed).
_FRONTIER_CASE_BUILDERS: dict[str, tuple[Callable[..., PanelCase], int]] = {
    "exact_bimodal_2d": (_build_frontier_bimodal_case, 0),
    "exact_multimodal_4d": (build_exact_multimodal_4d_case, 10),
    "exact_student_t_4d": (build_exact_student_t_case, 20),
    "exact_funnel_10d": (build_exact_funnel_10d_case, 30),
    "ill_cond_gaussian_100d": (_build_ill_cond_100d, 40),
    "student_t_mix_10d": (_build_student_t_mix_10d, 50),
}
FRONTIER_CASE_IDS: tuple[str, ...] = tuple(_FRONTIER_CASE_BUILDERS)

FRONTIER_BOARD_SPECS: dict[str, FrontierBoardSpec] = {
    spec.suite: spec
    for spec in (
        FrontierBoardSpec("frontier_bimodal_2d", "Two modes, 2D", ("exact_bimodal_2d",)),
        FrontierBoardSpec("frontier_multimodal_4d", "Three modes, 4D", ("exact_multimodal_4d",)),
        FrontierBoardSpec("frontier_student_t_4d", "Student-t, 4D", ("exact_student_t_4d",)),
        FrontierBoardSpec("frontier_funnel_10d", "Funnel, 10D", ("exact_funnel_10d",)),
        FrontierBoardSpec("frontier_ill_cond_100d", "Ill-cond, 100D", ("ill_cond_gaussian_100d",)),
        FrontierBoardSpec("frontier_student_t_mix_10d", "Student-t mix, 10D", ("student_t_mix_10d",)),
        FrontierBoardSpec("frontier", "All six (Generalist)", FRONTIER_CASE_IDS),
    )
}
OPEN_ENDED_FRONTIER_SUITES: frozenset[str] = frozenset(FRONTIER_BOARD_SPECS)


def build_frontier_board_panel(suite: str, seed: int = 3200) -> list[PanelCase]:
    """Build the exact-truth cases of one Frontier board (1 case, or all 6 for `frontier`)."""
    spec = FRONTIER_BOARD_SPECS.get(suite)
    if spec is None:
        raise ValueError(f"unknown Frontier board {suite!r}; expected one of {sorted(OPEN_ENDED_FRONTIER_SUITES)}")
    return _normalize_panel_weights([_build_frontier_case(case_id, seed) for case_id in spec.case_ids])


@functools.lru_cache(maxsize=32)
def _build_frontier_case(case_id: str, panel_seed: int) -> PanelCase:
    """Build (once per process) one canonical case; MMD calibration makes this take seconds."""
    builder, offset = _FRONTIER_CASE_BUILDERS[case_id]
    case = builder(seed=panel_seed + offset)
    if case.case_id != case_id:
        raise AssertionError(f"Frontier builder for {case_id!r} returned {case.case_id!r}")
    return case


def build_canonical_frontier_panel(seed: int = 3200) -> list[PanelCase]:
    """All six canonical Frontier geometries with equal normalized weights (the Generalist Crown)."""
    return build_frontier_board_panel("frontier", seed=seed)


def _normalize_panel_weights(cases: list[PanelCase]) -> list[PanelCase]:
    if not cases:
        return cases
    w = 1.0 / len(cases)
    out: list[PanelCase] = []
    for c in cases:
        spec = replace(c.case_spec, weight=w)
        out.append(
            PanelCase(
                suite=c.suite,
                case_id=c.case_id,
                difficulty=c.difficulty,
                target=c.target,
                case_spec=spec,
                is_stan=c.is_stan,
                postprocess=c.postprocess,
            )
        )
    return out


__all__ = [
    "CORE_STAN_MODELS",
    "FRONTIER_BOARD_SPECS",
    "FRONTIER_CASE_IDS",
    "FRONTIER_STAN_MODELS",
    "OPEN_ENDED_FRONTIER_SUITES",
    "ExactBimodalTarget",
    "ExactConjugateBLRTarget",
    "ExactCorrelatedGaussianTarget",
    "ExactFunnel10DTarget",
    "ExactHeavyTailStudentT",
    "ExactMultimodal4DTarget",
    "FrontierBoardSpec",
    "PanelCase",
    "PanelSuite",
    "build_canonical_frontier_panel",
    "build_core_panel",
    "build_exact_blr_case",
    "build_exact_corr_gauss_case",
    "build_exact_funnel_10d_case",
    "build_exact_multimodal_4d_case",
    "build_exact_student_t_case",
    "build_frontier_board_panel",
    "build_frontier_panel",
]
