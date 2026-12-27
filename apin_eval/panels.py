"""Core and Frontier CPU benchmark panels for apin v3 (Slice 1).

Implements V3_SPEC Section 3.2:
- **Core Suite:** Common applied posteriors (real shipped Stan posteriors from `models/`:
  `blr`, `eight_schools_noncentered`, `gp_regr`, `garch11`, `low_dim_gauss_mix`) plus fast
  exact-truth applied variants (`exact_corr_gauss_8d`, `exact_blr_5d`) so unit tests run
  without CmdStan compilation.
- **Frontier boards:** Six structural, seven Friends and six posteriordb targets are public.
  Official verification adds eight sealed generalization cases.
- **Legacy Frontier Suite:** Declared structural difficulties—separated multimodality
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
from scipy.special import gammaln, log_ndtr, logsumexp, ndtr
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
from .posteriordb_targets import ALL_PDB_CASE_IDS, PDB_CASE_IDS, PDB_SPLITS, get_posteriordb_target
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
# Stage B (`val`) and Stage C (`holdout`) Grade-A analytic targets
#
# Zero `.npy`: every target is a closed-form density with an exact `sample_exact` and a
# deterministic seeded rotation. `export_data()` is the single source of truth for the
# Stan `data.json`, the JAX lane and the NumPy mirror (`frontier_stan`), so all three read the
# same constants instead of recomputing them by different routes.
# ---------------------------------------------------------------------------

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _haar_q(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Haar-random orthogonal matrix (QR with sign fix), `|det Q| = 1`."""
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q * np.sign(np.diag(r))[None, :]


def _softplus_np(t: np.ndarray) -> np.ndarray:
    """`log(1 + e^t)`, stably. Stan twin: `log1p_exp`."""
    return np.maximum(t, 0.0) + np.log1p(np.exp(-np.abs(t)))


class _RotatedLatentTarget:
    """`theta = Q w` with orthogonal `Q` (no Jacobian); subclasses define the latent law of `w`."""

    dim: int
    Q: np.ndarray

    def _lp_grad_w(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _sample_w(self, rng: np.random.Generator, n: int) -> np.ndarray:
        raise NotImplementedError

    def _w(self, thetas: np.ndarray) -> np.ndarray:
        return np.atleast_2d(np.asarray(thetas, dtype=np.float64)) @ self.Q

    def log_density(self, theta: np.ndarray) -> float:
        return float(self._lp_grad_w(self._w(theta))[0][0])

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, gw = self._lp_grad_w(self._w(theta))
        return float(lp[0]), (gw @ self.Q.T)[0]

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        return self._lp_grad_w(self._w(thetas))[0]

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp, gw = self._lp_grad_w(self._w(thetas))
        return lp, gw @ self.Q.T

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self._sample_w(rng, int(n)) @ self.Q.T

    def latent(self, thetas: np.ndarray) -> np.ndarray:
        """`w = Q^T theta` (row form), the coordinates the referee indicators are defined on."""
        return self._w(thetas)


class RotatedMultiDriverFunnel16DTarget(_RotatedLatentTarget):
    """val: two funnels sharing nothing but a rotation.

    `t_k ~ N(0, sigma_t^2)`, `x_k | t_k ~ N(0, exp(t_k) I_7)` for `k = 1, 2`;
    `w = (t_1, t_2, x_1, x_2)`, `theta = Q w`. The rotation mixes both necks into every coordinate.
    """

    dim = 16
    BLOCKS: tuple[tuple[int, int], ...] = ((2, 9), (9, 16))

    def __init__(self, sigma_t: float = 2.0, seed: int = 4101) -> None:
        self.sigma_t = float(sigma_t)
        self.Q = _haar_q(np.random.default_rng(np.random.SeedSequence([seed, 0x16])), self.dim)

    def _lp_grad_w(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = w[:, :2]
        var_t = self.sigma_t**2
        lp = np.full(w.shape[0], 2.0 * (-math.log(self.sigma_t) - _HALF_LOG_2PI))
        gw = np.empty_like(w)
        for k, (lo, hi) in enumerate(self.BLOCKS):
            m = hi - lo
            inv = np.exp(-t[:, k])
            sq = np.sum(w[:, lo:hi] ** 2, axis=1)
            lp += -0.5 * t[:, k] ** 2 / var_t - m * (_HALF_LOG_2PI + 0.5 * t[:, k]) - 0.5 * inv * sq
            gw[:, k] = -t[:, k] / var_t - 0.5 * m + 0.5 * inv * sq
            gw[:, lo:hi] = -inv[:, None] * w[:, lo:hi]
        return lp, gw

    def _sample_w(self, rng: np.random.Generator, n: int) -> np.ndarray:
        t = rng.normal(0.0, self.sigma_t, size=(n, 2))
        fibers = rng.standard_normal((n, 14)) * np.repeat(np.exp(0.5 * t), 7, axis=1)
        return np.hstack([t, fibers])

    def export_data(self) -> dict[str, Any]:
        return {"sigma_t": float(self.sigma_t), "Qval": self.Q.tolist()}


class RotatedBanana12DTarget(_RotatedLatentTarget):
    """val: Haario/Rosenbrock banana `w2 | w1 ~ N(b (w1^2 - s1^2), s2^2)`, anisotropic rest, rotated."""

    dim = 12

    def __init__(self, s1: float = 2.0, s2: float = 0.5, banana_b: float = 0.3, seed: int = 4202) -> None:
        self.s1, self.s2, self.banana_b = float(s1), float(s2), float(banana_b)
        self.s_rest = np.geomspace(0.6, 1.8, self.dim - 2)
        self.Q = _haar_q(np.random.default_rng(np.random.SeedSequence([seed, 0x12])), self.dim)
        self._const = -math.log(self.s1) - math.log(self.s2) - float(np.sum(np.log(self.s_rest))) - self.dim * _HALF_LOG_2PI

    def ridge_residual(self, w: np.ndarray) -> np.ndarray:
        return w[:, 1] - self.banana_b * (w[:, 0] ** 2 - self.s1**2)

    def _lp_grad_w(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = self.ridge_residual(w)
        lp = self._const - 0.5 * (w[:, 0] / self.s1) ** 2 - 0.5 * (r / self.s2) ** 2 - 0.5 * np.sum((w[:, 2:] / self.s_rest) ** 2, axis=1)
        gw = np.empty_like(w)
        gw[:, 0] = -w[:, 0] / self.s1**2 + (r / self.s2**2) * (2.0 * self.banana_b * w[:, 0])
        gw[:, 1] = -r / self.s2**2
        gw[:, 2:] = -w[:, 2:] / self.s_rest**2
        return lp, gw

    def _sample_w(self, rng: np.random.Generator, n: int) -> np.ndarray:
        w0 = rng.normal(0.0, self.s1, size=n)
        w1 = rng.normal(self.banana_b * (w0**2 - self.s1**2), self.s2)
        rest = rng.standard_normal((n, self.dim - 2)) * self.s_rest
        return np.column_stack([w0, w1, rest])

    def export_data(self) -> dict[str, Any]:
        return {
            "s1": self.s1,
            "s2": self.s2,
            "banana_b": self.banana_b,
            "s_rest": self.s_rest.tolist(),
            "Qval": self.Q.tolist(),
        }


class _ProductMixtureTarget(_RotatedLatentTarget):
    """Mixture of axis-aligned product components in `w`; subclasses give the 1D log factor."""

    centers: np.ndarray
    log_weights: np.ndarray
    scales: np.ndarray

    def _factor(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(log f(t), d log f / dt)` elementwise, `t = (w - mu) / s`; normalization in `_const_j`."""
        raise NotImplementedError

    _const_j: np.ndarray

    def component_log_joint(self, w: np.ndarray) -> np.ndarray:
        t = (w[:, None, :] - self.centers[None, :, :]) / self.scales[None, None, :]
        return self.log_weights[None, :] + np.sum(self._const_j[None, None, :] + self._factor(t)[0], axis=2)

    def _lp_grad_w(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = (w[:, None, :] - self.centers[None, :, :]) / self.scales[None, None, :]
        lf, dlf = self._factor(t)
        lps = self.log_weights[None, :] + np.sum(self._const_j[None, None, :] + lf, axis=2)
        lp = logsumexp(lps, axis=1)
        resp = np.exp(lps - lp[:, None])
        return lp, np.sum(resp[:, :, None] * dlf, axis=1) / self.scales[None, :]


class LogisticBimodal8DTarget(_ProductMixtureTarget):
    """val: 2-mode product-logistic mixture (exponential tails), rotated; exact logit-uniform sampler."""

    dim = 8

    def __init__(self, seed: int = 4303) -> None:
        off = np.array([2.4, 2.4, 2.4, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.centers = np.vstack([off, -off])
        self.weights = np.array([0.6, 0.4])
        self.log_weights = np.log(self.weights)
        self.scales = np.geomspace(0.7, 1.3, self.dim)
        self.log_s = np.log(self.scales)
        self._const_j = -self.log_s
        self.Q = _haar_q(np.random.default_rng(np.random.SeedSequence([seed, 0x18])), self.dim)

    def _factor(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return -t - 2.0 * _softplus_np(-t), -np.tanh(0.5 * t)

    def _sample_w(self, rng: np.random.Generator, n: int) -> np.ndarray:
        comp = rng.choice(2, size=n, p=self.weights)
        u = np.clip(rng.random((n, self.dim)), 1e-300, 1.0 - 1e-16)
        return self.centers[comp] + self.scales * (np.log(u) - np.log1p(-u))

    def export_data(self) -> dict[str, Any]:
        return {
            "K": 2,
            "mu": self.centers.tolist(),
            "log_w": self.log_weights.tolist(),
            "s": self.scales.tolist(),
            "log_s": self.log_s.tolist(),
            "Qval": self.Q.tolist(),
        }


class CrossedHierarchy20DTarget(_RotatedLatentTarget):
    """holdout: 3 crossed scale drivers `v_r ~ N(0, sigma_r^2)`; 17 effects `e_k ~ N(0, exp(Lambda_k . v))`.

    Each effect's log-variance loads on all three drivers, so the necks are not axis-aligned even
    in `w`; `theta = Q w` rotates them into every coordinate.
    """

    dim, n_drivers, n_effects = 20, 3, 17

    def __init__(self, seed: int = 4404) -> None:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x20]))
        self.sigma_v = np.array([1.0, 1.25, 1.5])
        self.loadings = rng.normal(0.0, 0.55, size=(self.n_effects, self.n_drivers))
        self.Q = _haar_q(rng, self.dim)
        self._const = -float(np.sum(np.log(self.sigma_v))) - self.dim * _HALF_LOG_2PI

    def _lp_grad_w(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v, eff = w[:, : self.n_drivers], w[:, self.n_drivers :]
        eta = v @ self.loadings.T
        inv = np.exp(-eta)
        lp = self._const - 0.5 * np.sum((v / self.sigma_v) ** 2, axis=1) - 0.5 * np.sum(eta, axis=1) - 0.5 * np.sum(inv * eff**2, axis=1)
        gw = np.empty_like(w)
        gw[:, : self.n_drivers] = -v / self.sigma_v**2 + (-0.5 + 0.5 * inv * eff**2) @ self.loadings
        gw[:, self.n_drivers :] = -inv * eff
        return lp, gw

    def _sample_w(self, rng: np.random.Generator, n: int) -> np.ndarray:
        v = rng.standard_normal((n, self.n_drivers)) * self.sigma_v
        eff = rng.standard_normal((n, self.n_effects)) * np.exp(0.5 * (v @ self.loadings.T))
        return np.hstack([v, eff])

    def export_data(self) -> dict[str, Any]:
        return {
            "NV": self.n_drivers,
            "NE": self.n_effects,
            "sigma_v": self.sigma_v.tolist(),
            "Lambda": self.loadings.tolist(),
            "Qval": self.Q.tolist(),
        }


class SkewNormal64DTarget:
    """holdout: Azzalini skew-normal `2 phi_64(y) Phi(alpha . y)` in `y = L^{-1} theta`.

    `Sigma = L L^T` has eigenvalues `geomspace(1e2, 1e-2)` (condition number 1e4) and `||alpha|| = 2`.
    Exact sampler (Henze): `y = delta |U0| + S g` with `S S^T = I - delta delta^T`.
    """

    dim = 64

    def __init__(self, seed: int = 4505) -> None:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x64]))
        qs = _haar_q(rng, self.dim)
        self.eigs = np.geomspace(1e2, 1e-2, self.dim)
        sigma = (qs * self.eigs[None, :]) @ qs.T
        self.Sigma = 0.5 * (sigma + sigma.T)
        self.L = np.linalg.cholesky(self.Sigma)
        self.Linv = np.linalg.inv(self.L)
        self.logdet_L = float(np.sum(np.log(np.diag(self.L))))
        a = rng.standard_normal(self.dim)
        self.alpha = 2.0 * a / np.linalg.norm(a)
        self.delta = self.alpha / math.sqrt(1.0 + float(self.alpha @ self.alpha))
        r2 = float(self.delta @ self.delta)
        self.S = np.eye(self.dim) - ((1.0 - math.sqrt(1.0 - r2)) / r2) * np.outer(self.delta, self.delta)
        self._const = math.log(2.0) - self.dim * _HALF_LOG_2PI - self.logdet_L

    def whiten(self, thetas: np.ndarray) -> np.ndarray:
        return np.atleast_2d(np.asarray(thetas, dtype=np.float64)) @ self.Linv.T

    def _lp_grad(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = self.whiten(thetas)
        ap = y @ self.alpha
        log_cdf = log_ndtr(ap)
        lp = self._const - 0.5 * np.sum(y**2, axis=1) + log_cdf
        mills = np.exp(-0.5 * ap**2 - _HALF_LOG_2PI - log_cdf)
        gy = -y + mills[:, None] * self.alpha[None, :]
        return lp, gy @ self.Linv

    def log_density(self, theta: np.ndarray) -> float:
        return float(self._lp_grad(theta)[0][0])

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = self._lp_grad(theta)
        return float(lp[0]), g[0]

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        return self._lp_grad(thetas)[0]

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._lp_grad(thetas)

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        n = int(n)
        g = rng.standard_normal((n, self.dim))
        y = self.delta[None, :] * np.abs(rng.standard_normal(n))[:, None] + g @ self.S.T
        return y @ self.L.T

    def export_data(self) -> dict[str, Any]:
        return {"alpha": self.alpha.tolist(), "Linv": self.Linv.tolist(), "logdet_L": self.logdet_L}


class BetaLogitMultimodal10DTarget(_ProductMixtureTarget):
    """holdout: 3-mode logit-Beta (generalized-logistic) product mixture, rotated.

    `w_j = mu_kj + s_j logit(B)`, `B ~ Beta(p_j, q_j)`: Laplace-like exponential tails of unequal
    rates on each side, but `C^inf` (no cusp), so gradient samplers see no kink. The case id keeps
    the `laplace` name for the registry.
    """

    dim = 10

    def __init__(self, seed: int = 4606) -> None:
        self.centers = np.zeros((3, self.dim))
        self.centers[0, :3] = (3.0, 0.0, -3.0)
        self.centers[1, :3] = (0.0, 3.0, 3.0)
        self.centers[2, :3] = (-3.0, -3.0, 0.0)
        self.weights = np.array([0.45, 0.35, 0.20])
        self.log_weights = np.log(self.weights)
        self.scales = np.geomspace(0.8, 1.6, self.dim)
        self.p_shape = np.linspace(1.9, 2.7, self.dim)
        self.q_shape = np.linspace(2.9, 2.2, self.dim)
        log_beta = gammaln(self.p_shape) + gammaln(self.q_shape) - gammaln(self.p_shape + self.q_shape)
        self._const_j = -np.log(self.scales) - log_beta
        self.Q = _haar_q(np.random.default_rng(np.random.SeedSequence([seed, 0x10])), self.dim)

    def _factor(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lf = -self.p_shape * _softplus_np(-t) - self.q_shape * _softplus_np(t)
        th = np.tanh(0.5 * t)
        return lf, 0.5 * (self.p_shape * (1.0 - th) - self.q_shape * (1.0 + th))

    def _sample_w(self, rng: np.random.Generator, n: int) -> np.ndarray:
        comp = rng.choice(3, size=n, p=self.weights)
        b = rng.beta(np.broadcast_to(self.p_shape, (n, self.dim)), np.broadcast_to(self.q_shape, (n, self.dim)))
        b = np.clip(b, 1e-300, 1.0 - 1e-16)
        return self.centers[comp] + self.scales * (np.log(b) - np.log1p(-b))

    def export_data(self) -> dict[str, Any]:
        return {
            "K": 3,
            "mu": self.centers.tolist(),
            "log_w": self.log_weights.tolist(),
            "s": self.scales.tolist(),
            "p_shape": self.p_shape.tolist(),
            "q_shape": self.q_shape.tolist(),
            "const_j": self._const_j.tolist(),
            "Qval": self.Q.tolist(),
        }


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


_SEALED_TARGETS = {
    "val_rotated_multidriver_funnel_16d": RotatedMultiDriverFunnel16DTarget,
    "val_twisted_banana_12d": RotatedBanana12DTarget,
    "val_logistic_tail_bimodal_8d": LogisticBimodal8DTarget,
    "holdout_crossed_hierarchy_20d": CrossedHierarchy20DTarget,
    "holdout_skew_anisotropic_64d": SkewNormal64DTarget,
    "holdout_laplace_multimodal_10d": BetaLogitMultimodal10DTarget,
}
FRONTIER_SEALED_HOLDOUT_CASE_IDS = tuple(_SEALED_TARGETS) + PDB_SPLITS["posteriordb_holdout"]


def _reference_seed(case_id: str, panel_seed: int) -> int:
    """Reserve separate seed ranges for public, sealed, and v0.8 headline references."""
    if case_id in FRONTIER_SEALED_HOLDOUT_CASE_IDS:
        return panel_seed + 1000 + 10 * FRONTIER_SEALED_HOLDOUT_CASE_IDS.index(case_id)
    if case_id in FRONTIER_CASE_IDS:
        return panel_seed + 10 * FRONTIER_CASE_IDS.index(case_id)
    from .v08_suite import V08_ALL_ACTIVE_CASE_IDS, V08_SEALED_HOLDOUT_CASE_IDS

    if case_id in V08_SEALED_HOLDOUT_CASE_IDS:
        return panel_seed + 2000 + 10 * V08_SEALED_HOLDOUT_CASE_IDS.index(case_id)
    if case_id in V08_ALL_ACTIVE_CASE_IDS:
        return panel_seed + 3000 + 10 * V08_ALL_ACTIVE_CASE_IDS.index(case_id)
    import hashlib

    digest = int.from_bytes(hashlib.sha256(case_id.encode("utf-8")).digest()[:2], "big")
    return panel_seed + 4000 + 10 * (digest % 1000)


_EXACT_REF_BLOCKS_PER_HALF = 100
_EXACT_REF_BLOCK_SIZE = 100


def _sample_exact_reference(target: Any, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw two independent 10,000-draw halves in 100-draw chunks so block proposals stay independent."""
    n_half = _EXACT_REF_BLOCKS_PER_HALF
    bs = _EXACT_REF_BLOCK_SIZE
    chunks = [target.sample_exact(rng, bs) for _ in range(2 * n_half)]
    return np.concatenate(chunks[:n_half], axis=0), np.concatenate(chunks[n_half:], axis=0)


def _reference_mcse(
    chains_a: np.ndarray,
    *,
    robust: bool,
    block_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Batch-means SE across contiguous within-chain blocks (max taken after per-functional SEs)."""
    ch = np.asarray(chains_a, dtype=np.float64)
    if ch.ndim != 3:
        raise ValueError(f"chains_a must be 3D (C, N, D), got {ch.shape}")
    c_chains, n_per_chain, dim = ch.shape
    bs = max(2, min(int(block_size), n_per_chain))
    n_per = n_per_chain // bs
    n_blocks = c_chains * n_per
    if n_blocks < 2:
        raise ValueError(f"need at least 2 reference blocks for MCSE, got {n_blocks} from shape {ch.shape}")
    blocks = ch[:, : n_per * bs, :].reshape(n_blocks, bs, dim)
    a = ch.reshape(-1, dim)
    inv_sqrt_b = 1.0 / math.sqrt(n_blocks)

    if robust:
        median = np.quantile(a, 0.5, axis=0)
        mean_se = (blocks <= median).mean(axis=1).std(axis=0, ddof=1) * inv_sqrt_b
        q_blk = np.quantile(blocks, [0.25, 0.75], axis=1)
        iqr_blk = np.maximum(q_blk[1] - q_blk[0], 1e-30)
        spread_se = np.log(iqr_blk).std(axis=0, ddof=1) * inv_sqrt_b
    else:
        mean = a.mean(axis=0)
        sd = np.maximum(a.std(axis=0), 1e-15)
        mean_se = (blocks.mean(axis=1) / sd).std(axis=0, ddof=1) * inv_sqrt_b
        # Influence function of log(sd) is ((x - mean)^2 / var - 1) / 2.
        spread_blk = ((blocks - mean) ** 2).mean(axis=1) / (2.0 * sd * sd)
        spread_se = spread_blk.std(axis=0, ddof=1) * inv_sqrt_b

    tails = np.quantile(a, [0.05, 0.95], axis=0)
    tail_se = np.maximum.reduce([(blocks <= q).mean(axis=1).std(axis=0, ddof=1) * inv_sqrt_b for q in tails])

    if dim > 1:
        corrs = np.stack([weighted_spearman_corr(blk) for blk in blocks], axis=0)
        corr_se_mat = corrs.std(axis=0, ddof=1) * inv_sqrt_b
        np.fill_diagonal(corr_se_mat, 0.0)
        corr_se = float(np.max(corr_se_mat))
    else:
        corr_se = 0.0

    if not (
        np.all(np.isfinite(mean_se))
        and np.all(np.isfinite(spread_se))
        and np.all(np.isfinite(tail_se))
        and math.isfinite(corr_se)
    ):
        raise ValueError("non-finite reference MCSE encountered")
    return mean_se, spread_se, tail_se, corr_se


def _reference_panel_case(case_id: str, seed: int, block: int = 0) -> PanelCase:
    """Use independent halves for reference functionals, batch-means MCSE, and MMD calibration."""
    from .friends_targets import get_friends_target, is_friends_bnn, load_friends_reference_pool

    pdb = case_id in ALL_PDB_CASE_IDS
    if pdb:
        target = get_posteriordb_target(case_id)
    else:
        target = _SEALED_TARGETS[case_id]() if case_id in _SEALED_TARGETS else get_friends_target(case_id)
    rng = np.random.default_rng(seed)
    summary: dict[str, Any] | None = None
    if pdb:
        chains_a, chains_b = target.halves(block)
        a, b = np.vstack(chains_a), np.vstack(chains_b)
        block_size = min(100, max(10, chains_a.shape[1] // 4))
    elif hasattr(target, "sample_exact"):
        a, b = _sample_exact_reference(target, rng)
        chains_a = a[None, :, :]
        block_size = _EXACT_REF_BLOCK_SIZE
    else:
        pool = load_friends_reference_pool(case_id)
        if pool is None:
            raise FileNotFoundError(f"missing shipped reference for {case_id}")
        a, b = pool["pool_a"], pool["pool_b"]
        summary = pool.get("summary")
        ch = pool["chains"]
        chains_a = ch[: max(1, ch.shape[0] // 2)]
        n_c = chains_a.shape[1]
        block_size = 128 if n_c >= 512 else max(8, n_c // 4)

    # Keep the original rung calibration. Both halves supply independent risk estimates.
    # As in Neal's funnel, log-normal scale mixing makes sample SD
    # unstable. Measure these coordinates by median mass and log IQR.
    robust = isinstance(target, (RotatedMultiDriverFunnel16DTarget, CrossedHierarchy20DTarget))
    predictive_space = is_friends_bnn(case_id)
    if summary is not None and not robust:
        mean = summary["mean"]
        sd = summary["sd"]
        q05, q95 = summary["q05"], summary["q95"]
        mean_se = summary["mean_mcse"]
        spread_se = summary["spread_mcse"]
        tail_se = summary["tail_mcse"]
        corr_se = float(summary["corr_mcse"])
        ref_corr = summary["ref_corr"]
        refs = tuple(
            CoordinateRef(
                name=f"x.{j + 1}", finite_variance=True, mean=float(mean[j]), sd=float(sd[j]),
                q05=float(q05[j]), q95=float(q95[j]),
                mean_mcse=float(mean_se[j]), spread_mcse=float(spread_se[j]), tail_mcse=float(tail_se[j]),
            )
            for j in range(len(mean))
        )
    else:
        mean, sd = a.mean(axis=0), a.std(axis=0)
        if robust:
            q25, median, q75 = np.quantile(a, [0.25, 0.5, 0.75], axis=0)
        mean_se, spread_se, tail_se, corr_se = _reference_mcse(chains_a, robust=robust, block_size=block_size)
        refs = tuple(
            CoordinateRef(
                name=target.param_names[j] if pdb else f"x.{j + 1}",
                finite_variance=not robust, mean=float(mean[j]), sd=float(sd[j]),
                median=float(median[j]) if robust else None, iqr=float(q75[j] - q25[j]) if robust else None,
                cdf_fn=lambda v, col=col: float(np.searchsorted(col, v, side="right") / len(col)),
                cdf_left_fn=(lambda v, col=col: float(np.searchsorted(col, v, side="left") / len(col)))
                if predictive_space else None,
                mean_mcse=float(mean_se[j]), spread_mcse=float(spread_se[j]), tail_mcse=float(tail_se[j]),
            )
            for j, col in enumerate(np.sort(a, axis=0).T)
        )
        ref_corr = weighted_spearman_corr(a)

    # Freeze CDF cutoffs across both halves and all submissions. Center all
    # estimates on the scoring reference and use its common units for both halves.
    q05, q95 = np.quantile(a, [.05, .95], axis=0)
    refs = tuple(replace(cr, q05=cr.q05 if cr.q05 is not None else float(q05[j]),
                         q95=cr.q95 if cr.q95 is not None else float(q95[j])) for j, cr in enumerate(refs))

    def offsets(pool: np.ndarray) -> dict[str, float]:
        out = {}
        for j, cr in enumerate(refs):
            col = pool[:, j]
            if robust:
                location = np.mean(col <= cr.median) - .5
                spread = np.diff(np.quantile(col, [.25, .75]))[0] / cr.iqr
            else:
                location = (col.mean() - cr.mean) / cr.sd
                spread = col.std() / cr.sd
            out[f"mean:{cr.name}"] = float(location)
            if spread > 0:
                out[f"spread:{cr.name}"] = math.log(spread)
            out[f"tail_q05:{cr.name}"] = float(np.mean(col <= cr.q05) - .05)
            out[f"tail_q95:{cr.name}"] = float(np.mean(col <= cr.q95) - .95)
        corr = weighted_spearman_corr(pool) - ref_corr
        out.update({f"cov:pair_{i}": float(d) for i, d in enumerate(corr[np.triu_indices(len(refs), 1)])})
        return out

    left, right = offsets(a), offsets(b)
    common = left.keys() & right.keys()
    halves = ({k: left[k] for k in left if k in common}, {k: right[k] for k in right if k in common})

    # Keep quadratic kernel work bounded independently of reference pool size.
    def resample(r: np.random.Generator, n: int) -> np.ndarray:
        return a[r.integers(len(a), size=n)]

    shift = np.zeros_like(sd)
    shift[0] = 0.5 * sd[0]
    cal = calibrate_mmd(
        a[rng.choice(len(a), 192, replace=False)], b[rng.choice(len(b), 192, replace=False)],
        clean_sampler=resample, defect_sampler=lambda r, n: resample(r, n) + shift,
        defect_description="0.5-SD shift on first coordinate",
        eval_n_draws=128, n_calib_runs=16, seed=seed + 1,
    )
    spec = CaseSpec(
        case_id=case_id, weight=1.0, coord_refs=refs, mmd_calibration=cal,
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        ref_corr=ref_corr, corr_mcse=corr_se, ref_halves=halves,
    )

    if pdb:
        if block == 0:
            @functools.lru_cache(maxsize=32)
            def block_spec(rep: int) -> CaseSpec:
                return _reference_panel_case(case_id, seed, rep).case_spec

            spec = replace(spec, block_spec=block_spec)

        def constrain(draws, log_weights, counts):
            return target.constrain(draws), log_weights, None, counts

        from .v08_suite import V08_SEALED_HOLDOUT_CASE_IDS

        is_sealed = case_id in FRONTIER_SEALED_HOLDOUT_CASE_IDS or case_id in V08_SEALED_HOLDOUT_CASE_IDS
        difficulty = "sealed" if is_sealed else "posteriordb"
        return PanelCase("frontier", case_id, difficulty, target, spec, is_stan=True, postprocess=constrain)

    def predictive(
        draws: np.ndarray, log_weights: np.ndarray | None, counts: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray | None, None, dict[str, int]]:
        return target.forward_predictive(draws), log_weights, None, counts

    return PanelCase(
        "frontier", case_id, "sealed" if case_id in _SEALED_TARGETS else "applied", target, spec,
        postprocess=predictive if predictive_space else None,
    )


@dataclass(frozen=True)
class FrontierBoardSpec:
    """A public Frontier board and the cases available for local benchmarking."""

    suite: str
    label: str
    case_ids: tuple[str, ...]
    glyph: str
    is_generalist: bool = False


_SINGLE_BOARDS = (
    FrontierBoardSpec("frontier_bimodal_2d", "Bimodal mixture, 2D", ("exact_bimodal_2d",), "bimodal"),
    FrontierBoardSpec("frontier_multimodal_4d", "Asymmetric 3-mode mixture, 4D", ("exact_multimodal_4d",), "multimodal"),
    FrontierBoardSpec("frontier_student_t_4d", "Student-t (ν=1.5), 4D", ("exact_student_t_4d",), "student_t"),
    FrontierBoardSpec("frontier_funnel_10d", "Neal's funnel, 10D", ("exact_funnel_10d",), "funnel"),
    FrontierBoardSpec("frontier_student_t_mix_10d", "Student-t mixture, 10D", ("student_t_mix_10d",), "student_t_mix"),
    FrontierBoardSpec("frontier_ill_cond_100d", "Ill-conditioned Gaussian, 100D", ("ill_cond_gaussian_100d",), "ill_cond"),
    FrontierBoardSpec("frontier_few_group_6d", "Few-group multilevel normal, 6D", ("friends_few_group_j4",), "hierarchical"),
    FrontierBoardSpec("frontier_ordinal_17d", "Crossed multilevel ordinal GLMM, 17D", ("friends_ordinal_j5_k4",), "ordinal"),
    FrontierBoardSpec("frontier_hmetad_22d", "Hierarchical signal-detection (meta-d'), 22D", ("friends_hmetad_sdt",), "sdt"),
    FrontierBoardSpec("frontier_gp_funnel_27d", "GP regression with lengthscale funnel, 27D", ("friends_gp_lengthscale_funnel",), "gp"),
    FrontierBoardSpec("frontier_bnn_moons_28d", "2-layer Bayesian neural network, 28D", ("friends_bnn_xor_moons",), "bnn"),
    FrontierBoardSpec("frontier_bnn_breast_cancer", "Breast cancer BNN, 259D", ("friends_breast_cancer_bnn",), "bnn"),
    FrontierBoardSpec("frontier_bnn_digits", "Digits BNN, 612D", ("friends_digits_bnn",), "bnn"),
    FrontierBoardSpec("frontier_pdb_eight_schools_centered", "Eight schools (centered), 10D", ("pdb_eight_schools_centered",), "funnel"),
    FrontierBoardSpec("frontier_pdb_eight_schools_noncentered", "Eight schools (noncentered), 10D", ("pdb_eight_schools_noncentered",), "hierarchical"),
    FrontierBoardSpec("frontier_pdb_gp_regr", "GP regression, 3D", ("pdb_gp_regr",), "gp"),
    FrontierBoardSpec("frontier_pdb_garch11", "GARCH(1,1) volatility, 4D", ("pdb_garch11",), "student_t"),
    FrontierBoardSpec("frontier_pdb_low_dim_gauss_mix", "Ordered Gaussian mixture, 5D", ("pdb_low_dim_gauss_mix",), "bimodal"),
    FrontierBoardSpec("frontier_pdb_blr", "Bayesian linear regression, 6D", ("pdb_blr",), "ill_cond"),
)
FRONTIER_CASE_NICHES: dict[str, tuple[str, ...]] = {
    "exact_bimodal_2d": ("multimodal",),
    "exact_multimodal_4d": ("multimodal",),
    "exact_student_t_4d": ("heavy_tail",),
    "exact_funnel_10d": ("funnel",),
    "student_t_mix_10d": ("multimodal", "heavy_tail"),
    "ill_cond_gaussian_100d": ("stiff_high_d",),
    "friends_few_group_j4": ("glmm_non_gaussian",),
    "friends_ordinal_j5_k4": ("glmm_non_gaussian",),
    "friends_hmetad_sdt": ("glmm_non_gaussian",),
    "friends_gp_lengthscale_funnel": ("funnel",),
    "friends_bnn_xor_moons": ("glmm_non_gaussian",),
    "friends_breast_cancer_bnn": ("glmm_non_gaussian", "stiff_high_d"),
    "friends_digits_bnn": ("glmm_non_gaussian", "stiff_high_d"),
    "pdb_eight_schools_centered": ("funnel",),
    "pdb_eight_schools_noncentered": ("funnel",),
    "pdb_gp_regr": ("stiff_high_d",),
    "pdb_garch11": ("heavy_tail",),
    "pdb_low_dim_gauss_mix": ("multimodal",),
    "pdb_blr": ("stiff_high_d",),
}
FRONTIER_CASE_IDS = tuple(board.case_ids[0] for board in _SINGLE_BOARDS)
FRONTIER_BOARD_SPECS = {
    board.suite: board for board in (
        *_SINGLE_BOARDS,
        FrontierBoardSpec("frontier", "General Posterior Approximation", FRONTIER_CASE_IDS, "generalist", True),
    )
}
OPEN_ENDED_FRONTIER_SUITES = frozenset(FRONTIER_BOARD_SPECS)

from .v08_suite import V08_HEADLINE_BOARDS, V08_SEALED_HOLDOUT_CASE_IDS  # noqa: E402

V08_BOARD_SPECS: dict[str, FrontierBoardSpec] = {
    b.suite: FrontierBoardSpec(b.suite, b.label, b.case_ids, b.glyph, b.is_generalist)
    for b in V08_HEADLINE_BOARDS
}
V08_FRONTIER_SUITES: frozenset[str] = frozenset(V08_BOARD_SPECS)
ALL_BOARD_SPECS: dict[str, FrontierBoardSpec] = {**FRONTIER_BOARD_SPECS, **V08_BOARD_SPECS}


def build_frontier_board_panel(
    suite: str,
    seed: int = 3200,
    *,
    salted: bool = False,
    include_holdout: bool | None = None,
) -> list[PanelCase]:
    """Only sealed verification of a generalist board adds its holdout cases."""
    spec = ALL_BOARD_SPECS.get(suite)
    if spec is None:
        raise ValueError(f"unknown Frontier board {suite!r}; expected one of {sorted(ALL_BOARD_SPECS)}")
    ids = spec.case_ids
    add_holdout = bool(salted) if include_holdout is None else bool(include_holdout)
    if add_holdout and spec.is_generalist:
        holdout = V08_SEALED_HOLDOUT_CASE_IDS if suite in V08_BOARD_SPECS else FRONTIER_SEALED_HOLDOUT_CASE_IDS
        ids += holdout
    return _normalize_panel_weights([_build_frontier_case(case_id, seed) for case_id in ids])


# Preserve the original calibration seeds when boards are reordered.
_ANALYTIC_BUILDERS: dict[str, tuple[Callable[..., PanelCase], int]] = {
    "exact_bimodal_2d": (_build_frontier_bimodal_case, 0),
    "exact_multimodal_4d": (build_exact_multimodal_4d_case, 10),
    "exact_student_t_4d": (build_exact_student_t_case, 20),
    "exact_funnel_10d": (build_exact_funnel_10d_case, 30),
    "ill_cond_gaussian_100d": (_build_ill_cond_100d, 40),
    "student_t_mix_10d": (_build_student_t_mix_10d, 50),
}


@functools.lru_cache(maxsize=36)
def _build_frontier_case(case_id: str, panel_seed: int) -> PanelCase:
    """Cache reference construction and MMD calibration across boards."""
    if case_id not in _ANALYTIC_BUILDERS:
        return _reference_panel_case(case_id, _reference_seed(case_id, panel_seed))
    builder, offset = _ANALYTIC_BUILDERS[case_id]
    case = builder(seed=panel_seed + offset)
    if case.case_id != case_id:
        raise AssertionError(f"Frontier builder for {case_id!r} returned {case.case_id!r}")
    return replace(case, suite="frontier")


def build_canonical_frontier_panel(seed: int = 3200) -> list[PanelCase]:
    """All public posterior targets with equal weights."""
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
    "ALL_BOARD_SPECS",
    "CORE_STAN_MODELS",
    "FRONTIER_BOARD_SPECS",
    "FRONTIER_CASE_IDS",
    "FRONTIER_CASE_NICHES",
    "FRONTIER_SEALED_HOLDOUT_CASE_IDS",
    "FRONTIER_STAN_MODELS",
    "OPEN_ENDED_FRONTIER_SUITES",
    "V08_BOARD_SPECS",
    "V08_FRONTIER_SUITES",
    "BetaLogitMultimodal10DTarget",
    "CrossedHierarchy20DTarget",
    "ExactBimodalTarget",
    "ExactConjugateBLRTarget",
    "ExactCorrelatedGaussianTarget",
    "ExactFunnel10DTarget",
    "ExactHeavyTailStudentT",
    "ExactMultimodal4DTarget",
    "FrontierBoardSpec",
    "LogisticBimodal8DTarget",
    "PanelCase",
    "PanelSuite",
    "RotatedBanana12DTarget",
    "RotatedMultiDriverFunnel16DTarget",
    "SkewNormal64DTarget",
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
