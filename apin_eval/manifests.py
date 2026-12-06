"""Versioned v2 benchmark suite manifests with deterministic SHA-256 digests.

Preserves all historical v1 suites (`core`, `core_frontier`, `frontier`,
`nonconvex_certified`, `highd_forward`) completely untouched, while introducing
expanded, de-saturated v2 suites:
- `core_v2`: expands beyond 2 models using the applied cases in `panels.py`
  (GP, GARCH, mixture + Stan models + exact-truth applied variants).
- `frontier_v2`: adds harder high-D & stiff targets (`ill_cond_gaussian_100d`,
  `student_t_mix_10d`, `stiff_robertson` from SciML) alongside `exact_funnel_10d`
  (Neal's 10D funnel), `exact_multimodal_4d`, and `exact_student_t_4d`.
- `optimum_v2`: adds shifted, non-separable rotated landscapes with independently
  verified optima + separate certificate-width reporting.
- `highd_forward_v2`: adds coupled-coefficient high-D PDEs with verified closed-form
  solutions on fresh interior/boundary points (calibrated realistic budgets, no 2ms traps).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp, ndtr
from scipy.stats import t as student_t_dist

from .contracts import BudgetSpec, DEFAULT_BUDGETS, DEFAULT_RUNGS, TaskContract, WorkloadSpec
from .metrics import CoordinateRef, mode_occupancy_query
from .mmd import calibrate_mmd
from .optimum import OptimumCase, OptimumRung
from .panels import (
    CORE_STAN_MODELS,
    PanelCase,
    build_exact_blr_case,
    build_exact_corr_gauss_case,
    build_exact_funnel_10d_case,
    build_exact_multimodal_4d_case,
    build_exact_student_t_case,
)
from .pde_solution import PDECase, PDERung
from .scorer import CaseSpec

V2SuiteId = Literal["core_v2", "frontier_v2", "optimum_v2", "highd_forward_v2"]


@dataclass(frozen=True)
class ManifestCaseEntry:
    """Deterministic manifest entry for one case in a versioned suite."""

    case_id: str
    family: str
    weight: float
    dim: int
    difficulty: str
    reference_digest: str


@dataclass(frozen=True)
class SuiteManifest:
    """Versioned, digest-pinned benchmark suite manifest."""

    suite_id: V2SuiteId
    arena: str
    version: int
    parent_suite: str
    cases: tuple[ManifestCaseEntry, ...]
    budgets: tuple[BudgetSpec, ...]
    rungs: tuple[dict[str, Any], ...]
    scoring_protocol: dict[str, Any]
    manifest_digest: str = field(default="")

    def __post_init__(self) -> None:
        if not self.manifest_digest:
            digest = compute_manifest_digest(
                suite_id=self.suite_id,
                arena=self.arena,
                version=self.version,
                parent_suite=self.parent_suite,
                cases=self.cases,
                budgets=self.budgets,
                rungs=self.rungs,
                scoring_protocol=self.scoring_protocol,
            )
            object.__setattr__(self, "manifest_digest", digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "arena": self.arena,
            "version": self.version,
            "parent_suite": self.parent_suite,
            "cases": [
                {
                    "case_id": c.case_id,
                    "family": c.family,
                    "weight": c.weight,
                    "dim": c.dim,
                    "difficulty": c.difficulty,
                    "reference_digest": c.reference_digest,
                }
                for c in self.cases
            ],
            "budgets": [
                {"name": b.name, "max_seconds": b.max_seconds, "weight": b.weight}
                for b in self.budgets
            ],
            "rungs": list(self.rungs),
            "scoring_protocol": dict(self.scoring_protocol),
            "manifest_digest": self.manifest_digest,
        }


def compute_manifest_digest(
    *,
    suite_id: str,
    arena: str,
    version: int,
    parent_suite: str,
    cases: Sequence[ManifestCaseEntry],
    budgets: Sequence[BudgetSpec],
    rungs: Sequence[dict[str, Any]],
    scoring_protocol: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 hex digest over all canonical manifest fields."""
    payload = {
        "suite_id": suite_id,
        "arena": arena,
        "version": int(version),
        "parent_suite": parent_suite,
        "cases": [
            {
                "case_id": c.case_id,
                "family": c.family,
                "weight": round(float(c.weight), 12),
                "dim": int(c.dim),
                "difficulty": c.difficulty,
                "reference_digest": c.reference_digest,
            }
            for c in cases
        ],
        "budgets": [
            {
                "name": b.name,
                "max_seconds": round(float(b.max_seconds), 12),
                "weight": round(float(b.weight), 12),
            }
            for b in budgets
        ],
        "rungs": list(rungs),
        "scoring_protocol": scoring_protocol,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _ref_digest(tag: str) -> str:
    return hashlib.sha256(f"apin:v2:ref:{tag}".encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# New Frontier v2 Exact-Truth High-D Targets (Paper 01 / Paper 04 / SciML)
# ---------------------------------------------------------------------------


class IllConditionedGaussian100DTarget:
    """100D rotated ill-conditioned Gaussian with condition number 1e4 (Paper 01)."""

    def __init__(self, dim: int = 100, cond_number: float = 1e4, seed: int = 4100) -> None:
        self.dim = int(dim)
        self.cond_number = float(cond_number)
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((self.dim, self.dim)))
        self.q = q
        self.eig_vars = np.geomspace(1.0 / math.sqrt(self.cond_number), math.sqrt(self.cond_number), self.dim)
        self.mean = rng.uniform(-1.5, 1.5, size=self.dim)
        self.cov = (self.q * self.eig_vars[None, :]) @ self.q.T
        self.cov = 0.5 * (self.cov + self.cov.T)
        self.prec = (self.q * (1.0 / self.eig_vars)[None, :]) @ self.q.T
        self.prec = 0.5 * (self.prec + self.prec.T)
        self.sd = np.sqrt(np.diag(self.cov))
        self.chol = np.linalg.cholesky(self.cov)
        logdet = float(np.sum(np.log(self.eig_vars)))
        self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + logdet)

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


class StudentTMixture10DTarget:
    """10D 3-component heavy-tailed Student-t mixture (nu=3.0, separated modes)."""

    def __init__(self, dim: int = 10, nu: float = 3.0) -> None:
        self.dim = int(dim)
        self.nu = float(nu)
        self.weights = np.array([0.45, 0.35, 0.20], dtype=np.float64)
        self.log_weights = np.log(self.weights)
        c0 = np.zeros(self.dim, dtype=np.float64)
        c0[:2] = [-3.0, -3.0]
        c1 = np.zeros(self.dim, dtype=np.float64)
        c1[:2] = [3.0, 3.0]
        c2 = np.zeros(self.dim, dtype=np.float64)
        c2[2:4] = [3.5, -3.5]
        self.centers = np.vstack([c0, c1, c2])
        self.scale = 0.85
        self.inv_scale2 = 1.0 / (self.scale * self.scale)
        self.log_norm = (
            float(gammaln(0.5 * (self.nu + self.dim)))
            - float(gammaln(0.5 * self.nu))
            - 0.5 * self.dim * math.log(self.nu * math.pi * self.scale * self.scale)
        )
        # Finite variance exists for nu > 2: component var = scale^2 * nu / (nu - 2)
        comp_var = (self.scale ** 2) * (self.nu / (self.nu - 2.0))
        self.mean = np.sum(self.weights[:, None] * self.centers, axis=0)
        second = np.sum(self.weights[:, None] * (comp_var + self.centers ** 2), axis=0)
        self.sd = np.sqrt(second - self.mean ** 2)

    def log_density(self, theta: np.ndarray) -> float:
        x = np.asarray(theta, dtype=np.float64)
        diff = x[None, :] - self.centers
        q = self.inv_scale2 * np.sum(diff * diff, axis=1)
        lps = self.log_weights + self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)
        return float(logsumexp(lps))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        diff = x[None, :] - self.centers
        q = self.inv_scale2 * np.sum(diff * diff, axis=1)
        lps = self.log_weights + self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)
        lse = float(logsumexp(lps))
        resp = np.exp(lps - lse)
        factor = -((self.nu + self.dim) / (self.nu + q)) * self.inv_scale2
        grad = np.sum((resp * factor)[:, None] * diff, axis=0)
        return lse, grad

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        x = np.asarray(thetas, dtype=np.float64)
        diff = x[:, None, :] - self.centers[None, :, :]
        q = self.inv_scale2 * np.sum(diff * diff, axis=2)
        lps = self.log_weights[None, :] + self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)
        return logsumexp(lps, axis=1)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(thetas, dtype=np.float64)
        diff = x[:, None, :] - self.centers[None, :, :]
        q = self.inv_scale2 * np.sum(diff * diff, axis=2)
        lps = self.log_weights[None, :] + self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)
        lse = logsumexp(lps, axis=1)
        resp = np.exp(lps - lse[:, None])
        factor = -((self.nu + self.dim) / (self.nu + q)) * self.inv_scale2
        grads = np.sum((resp * factor)[:, :, None] * diff, axis=1)
        return lse, grads

    def sample_exact(self, rng: np.random.Generator, n: int, weights: np.ndarray | None = None) -> np.ndarray:
        w = self.weights if weights is None else np.asarray(weights, dtype=np.float64)
        comp = rng.choice(len(w), size=n, p=w)
        z = rng.standard_normal((n, self.dim)) * self.scale
        g = rng.chisquare(self.nu, size=n) / self.nu
        return self.centers[comp] + z / np.sqrt(g)[:, None]


def build_ill_cond_gaussian_100d_case(
    *,
    weight: float = 1.0,
    eval_n_draws: int = 400,
    n_calib_runs: int = 12,
    seed: int = 4100,
) -> PanelCase:
    target = IllConditionedGaussian100DTarget(dim=100, cond_number=1e4, seed=seed)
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
        for j in range(target.dim)
    )
    rng = np.random.default_rng(seed + 1)
    ref_calib = target.sample_exact(rng, 500)
    ref_eval = target.sample_exact(rng, 500)
    shift = np.zeros(target.dim, dtype=np.float64)
    shift[0] = 0.75 * float(target.sd[0])
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n),
        defect_sampler=lambda r, n: target.sample_exact(r, n) + shift[None, :],
        defect_description="0.75-SD shift on x.0 in 100D ill-conditioned Gaussian",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.05,
        min_power=0.80,
        seed=seed + 2,
    )
    case = CaseSpec(
        case_id="ill_cond_gaussian_100d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=(),
        mmd_calibration=mmd_cal,
    )
    return PanelCase(
        suite="frontier",
        case_id=case.case_id,
        difficulty="high_dim_ill_conditioned",
        target=target,
        case_spec=case,
        is_stan=False,
    )


def build_student_t_mix_10d_case(
    *,
    weight: float = 1.0,
    eval_n_draws: int = 500,
    n_calib_runs: int = 12,
    seed: int = 4110,
) -> PanelCase:
    target = StudentTMixture10DTarget(dim=10, nu=3.0)
    coord_refs = tuple(
        CoordinateRef(
            name=f"x.{j}",
            finite_variance=True,
            mean=float(target.mean[j]),
            sd=float(target.sd[j]),
            cdf_fn=lambda v, jj=j: float(
                np.sum(target.weights * student_t_dist.cdf((v - target.centers[:, jj]) / target.scale, df=target.nu))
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
    rng = np.random.default_rng(seed + 1)
    ref_calib = target.sample_exact(rng, 600)
    ref_eval = target.sample_exact(rng, 600)
    shifted_w = np.array([0.60, 0.25, 0.15], dtype=np.float64)
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: target.sample_exact(r, n),
        defect_sampler=lambda r, n: target.sample_exact(r, n, weights=shifted_w),
        defect_description="15pp mode-mass shift on 10D heavy-tailed Student-t mixture",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.05,
        min_power=0.80,
        seed=seed + 2,
    )
    case = CaseSpec(
        case_id="student_t_mix_10d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=queries,
        mmd_calibration=mmd_cal,
    )
    return PanelCase(
        suite="frontier",
        case_id=case.case_id,
        difficulty="heavy_tail_multimodal_10d",
        target=target,
        case_spec=case,
        is_stan=False,
    )


# ---------------------------------------------------------------------------
# New Optimum v2 Shifted Non-Separable Landscapes
# ---------------------------------------------------------------------------


def make_rotated_rastrigin_20d(seed: int = 4201) -> OptimumCase:
    """20D shifted, orthogonally rotated non-separable Rastrigin landscape."""
    dim = 20
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    x_star = rng.uniform(-1.8, 1.8, size=dim)
    f_star = 0.0
    lo = np.full(dim, -5.12, dtype=np.float64)
    hi = np.full(dim, 5.12, dtype=np.float64)
    two_pi = 2.0 * math.pi

    def value_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        z = q @ (x - x_star)
        val = float(10.0 * dim + np.sum(z * z - 10.0 * np.cos(two_pi * z)))
        grad_z = 2.0 * z + 10.0 * two_pi * np.sin(two_pi * z)
        return val, q.T @ grad_z

    return OptimumCase(
        case_id="rotated_rastrigin_20d",
        dim=dim,
        bounds_lo=lo,
        bounds_hi=hi,
        x_star=x_star,
        f_star=f_star,
        value_grad=value_grad,
        description="20D shifted, orthogonally rotated non-separable Rastrigin with dense local traps.",
    )


def make_rotated_ackley_20d(seed: int = 4202) -> OptimumCase:
    """20D shifted, rotated Ackley funnel with nearly flat outer plateau and sharp center."""
    dim = 20
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    x_star = rng.uniform(-2.0, 2.0, size=dim)
    lo = np.full(dim, -10.0, dtype=np.float64)
    hi = np.full(dim, 10.0, dtype=np.float64)
    a, b, c = 20.0, 0.2, 2.0 * math.pi

    def value_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        z = q @ (x - x_star)
        r2 = float(np.mean(z * z))
        r = math.sqrt(r2)
        cos_mean = float(np.mean(np.cos(c * z)))
        t1 = -a * math.exp(-b * r)
        t2 = -math.exp(cos_mean)
        val = float(t1 + t2 + a + math.e)
        g1 = np.zeros_like(z) if r == 0.0 else (-t1 * b / (dim * r)) * z
        g2 = (-t2 * (-c / dim)) * np.sin(c * z)
        return val, q.T @ (g1 + g2)

    return OptimumCase(
        case_id="rotated_ackley_20d",
        dim=dim,
        bounds_lo=lo,
        bounds_hi=hi,
        x_star=x_star,
        f_star=0.0,
        value_grad=value_grad,
        description="20D shifted, rotated Ackley landscape with wide deceptive oscillatory plateau.",
    )


def build_optimum_v2_cases() -> tuple[OptimumCase, ...]:
    """Return the de-saturated optimum_v2 cases with independently verified exact optima."""
    return (
        make_rotated_rastrigin_20d(),
        make_rotated_ackley_20d(),
    )


# ---------------------------------------------------------------------------
# New High-D Forward PDE v2 Coupled-Coefficient Case
# ---------------------------------------------------------------------------


def make_coupled_hjb_lqg_16d(seed: int = 4301) -> PDECase:
    """16D coupled-coefficient nonlinear HJB PDE with exact Cole-Hopf closed-form solution.

    PDE: -d_t u - Delta u + ||grad u||^2 = 0, u(x, T) = b0 + 0.5 * (x - c)^T Q (x - c)
    where Q = U diag(a) U^T is a dense non-separable SPD matrix.
    Exact solution via rotated eigenbasis:
      u*(x, t) = b0 + 0.5 * sum_i [ (a_i / (1 + 2 a_i tau)) * z_i^2 + log(1 + 2 a_i tau) ]
    where z = U^T (x - c), tau = T - t.
    """
    dim = 16
    t_horizon = 0.6
    rng = np.random.default_rng(seed)
    u_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    a = np.linspace(0.20, 1.20, dim, dtype=np.float64)
    q_mat = (u_orth * a[None, :]) @ u_orth.T
    c = rng.uniform(-0.5, 0.5, size=dim)
    b0 = 0.75

    def boundary_fn(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = arr - c[None, :]
        return b0 + 0.5 * np.sum((d @ q_mat) * d, axis=1)

    def exact_fn(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
        tau = np.maximum(0.0, t_horizon - t_arr)[:, None]
        z = (arr - c[None, :]) @ u_orth
        denom = 1.0 + 2.0 * a[None, :] * tau
        quad = 0.5 * np.sum((a[None, :] / denom) * (z * z), axis=1)
        log_term = 0.5 * np.sum(np.log(denom), axis=1)
        return b0 + quad + log_term

    return PDECase(
        case_id="coupled_hjb_lqg_16d",
        kind="hjb",
        dim=dim,
        t_horizon=t_horizon,
        boundary_time=t_horizon,
        domain_lo=np.full(dim, -1.5, dtype=np.float64),
        domain_hi=np.full(dim, 1.5, dtype=np.float64),
        boundary_fn=boundary_fn,
        exact_fn=exact_fn,
        pde_params={"Q": q_mat, "c": c, "b0": b0},
        description="16D non-separable coupled-coefficient HJB PDE with exact Cole-Hopf truth.",
    )


# ---------------------------------------------------------------------------
# Versioned v2 Suite Manifests Registry
# ---------------------------------------------------------------------------

CORE_V2_BUDGETS: tuple[BudgetSpec, ...] = DEFAULT_BUDGETS
FRONTIER_V2_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.50, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=2.50, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=10.0, weight=1.0),
)
OPTIMUM_V2_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.10, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=0.40, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=1.50, weight=1.0),
)
OPTIMUM_V2_RUNGS: tuple[OptimumRung, ...] = (
    OptimumRung(name="Exploratory", max_gap=1e-1),
    OptimumRung(name="Standard", max_gap=1e-4),
    OptimumRung(name="Precision", max_gap=1e-8),
)
PDE_V2_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.05, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=0.25, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=1.00, weight=1.0),
)
PDE_V2_RUNGS: tuple[PDERung, ...] = (
    PDERung(name="Exploratory", max_rel_l2=5e-2),
    PDERung(name="Standard", max_rel_l2=1e-2),
    PDERung(name="Precision", max_rel_l2=1e-3),
)


def _rungs_to_dicts(rungs: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = []
    for r in rungs:
        d = {k: v for k, v in r.__dict__.items()}
        out.append(d)
    return tuple(out)


def build_core_v2_manifest() -> SuiteManifest:
    cases = (
        ManifestCaseEntry("exact_corr_gauss_8d", "exact_gaussian", 1.0 / 7.0, 8, "correlated_gaussian", _ref_digest("exact_corr_gauss_8d")),
        ManifestCaseEntry("exact_blr_5d", "exact_regression", 1.0 / 7.0, 5, "regression", _ref_digest("exact_blr_5d")),
        ManifestCaseEntry("blr", "stan_regression", 1.0 / 7.0, 6, "regression", _ref_digest("stan:blr")),
        ManifestCaseEntry("eight_schools_noncentered", "stan_hierarchical", 1.0 / 7.0, 10, "hierarchical_noncentered", _ref_digest("stan:eight_schools_noncentered")),
        ManifestCaseEntry("gp_regr", "stan_gp", 1.0 / 7.0, 3, "gaussian_process", _ref_digest("stan:gp_regr")),
        ManifestCaseEntry("garch11", "stan_timeseries", 1.0 / 7.0, 4, "time_series_garch", _ref_digest("stan:garch11")),
        ManifestCaseEntry("low_dim_gauss_mix", "stan_mixture", 1.0 / 7.0, 5, "mild_mixture", _ref_digest("stan:low_dim_gauss_mix")),
    )
    return SuiteManifest(
        suite_id="core_v2",
        arena="posterior",
        version=2,
        parent_suite="core",
        cases=cases,
        budgets=CORE_V2_BUDGETS,
        rungs=_rungs_to_dicts(DEFAULT_RUNGS),
        scoring_protocol={
            "metric": "S(b,r)",
            "direction": "higher_is_better",
            "verifier_owned_replicates": True,
            "default_replicates": 5,
            "diagnostics": ["uncapped_split_rhat", "hurwitz_psis_metadata_only"],
        },
    )


def build_frontier_v2_manifest() -> SuiteManifest:
    cases = (
        ManifestCaseEntry("exact_funnel_10d", "funnel", 1.0 / 6.0, 10, "centered_funnel", _ref_digest("exact_funnel_10d")),
        ManifestCaseEntry("ill_cond_gaussian_100d", "high_dim_gaussian", 1.0 / 6.0, 100, "high_dim_ill_conditioned", _ref_digest("ill_cond_gaussian_100d")),
        ManifestCaseEntry("student_t_mix_10d", "heavy_tail_multimodal", 1.0 / 6.0, 10, "heavy_tail_multimodal_10d", _ref_digest("student_t_mix_10d")),
        ManifestCaseEntry("stiff_robertson", "sciml_stiff_ode", 1.0 / 6.0, 4, "stiff_ode_1e7", _ref_digest("sciml:stiff_robertson")),
        ManifestCaseEntry("exact_multimodal_4d", "multimodal", 1.0 / 6.0, 4, "separated_multimodal", _ref_digest("exact_multimodal_4d")),
        ManifestCaseEntry("exact_student_t_4d", "heavy_tail", 1.0 / 6.0, 4, "heavy_tail_infinite_variance", _ref_digest("exact_student_t_4d")),
    )
    return SuiteManifest(
        suite_id="frontier_v2",
        arena="posterior",
        version=2,
        parent_suite="frontier",
        cases=cases,
        budgets=FRONTIER_V2_BUDGETS,
        rungs=_rungs_to_dicts(DEFAULT_RUNGS),
        scoring_protocol={
            "metric": "S(b,r)",
            "direction": "higher_is_better",
            "verifier_owned_replicates": True,
            "default_replicates": 5,
            "diagnostics": ["uncapped_split_rhat", "straggler_prefix_survival", "hurwitz_psis_metadata_only"],
        },
    )


def build_optimum_v2_manifest() -> SuiteManifest:
    cases = (
        ManifestCaseEntry("rotated_rastrigin_20d", "nonseparable_multimodal", 0.35, 20, "rotated_dense_local_minima", _ref_digest("rotated_rastrigin_20d")),
        ManifestCaseEntry("rotated_ackley_20d", "nonseparable_plateau", 0.35, 20, "rotated_oscillatory_plateau", _ref_digest("rotated_ackley_20d")),
        ManifestCaseEntry("certified_poly_box_4d", "certified_box", 0.30, 4, "certified_nonconvex_quartic", _ref_digest("certified_poly_box_4d")),
    )
    return SuiteManifest(
        suite_id="optimum_v2",
        arena="optimum",
        version=2,
        parent_suite="nonconvex_certified",
        cases=cases,
        budgets=OPTIMUM_V2_BUDGETS,
        rungs=_rungs_to_dicts(OPTIMUM_V2_RUNGS),
        scoring_protocol={
            "metric": "S(b,r)",
            "direction": "higher_is_better",
            "verifier_owned_replicates": True,
            "default_replicates": 5,
            "separate_certificate_width_reporting": True,
            "zero_slack_cert_soundness": True,
        },
    )


def build_highd_forward_v2_manifest() -> SuiteManifest:
    cases = (
        ManifestCaseEntry("coupled_hjb_lqg_16d", "coupled_hjb", 0.40, 16, "coupled_nonlinear_hjb", _ref_digest("coupled_hjb_lqg_16d")),
        ManifestCaseEntry("fokker_planck_ou_16d", "fokker_planck", 0.30, 16, "transient_fokker_planck", _ref_digest("fokker_planck_ou_16d")),
        ManifestCaseEntry("black_scholes_basket_20d", "black_scholes", 0.30, 20, "correlated_black_scholes", _ref_digest("black_scholes_basket_20d")),
    )
    return SuiteManifest(
        suite_id="highd_forward_v2",
        arena="pde",
        version=2,
        parent_suite="highd_forward",
        cases=cases,
        budgets=PDE_V2_BUDGETS,
        rungs=_rungs_to_dicts(PDE_V2_RUNGS),
        scoring_protocol={
            "metric": "S(b,r)",
            "direction": "higher_is_better",
            "verifier_owned_replicates": True,
            "default_replicates": 4,
            "fresh_heldout_interior_and_boundary": True,
            "calibrated_budgets_min_ms": 50,
        },
    )


V2_MANIFESTS: dict[V2SuiteId, SuiteManifest] = {
    "core_v2": build_core_v2_manifest(),
    "frontier_v2": build_frontier_v2_manifest(),
    "optimum_v2": build_optimum_v2_manifest(),
    "highd_forward_v2": build_highd_forward_v2_manifest(),
}


def build_core_v2_panel(
    *,
    include_stan: bool = True,
    seed: int = 4100,
) -> list[PanelCase]:
    """Build the actual `core_v2` panel matching `build_core_v2_manifest()`."""
    from .panels import build_core_panel

    return build_core_panel(
        include_stan=include_stan,
        stan_models=CORE_STAN_MODELS,
        include_exact=True,
        seed=seed,
    )


def build_stiff_robertson_panel_case(
    *,
    weight: float = 1.0,
    seed: int = 20260501,
) -> PanelCase:
    """Wrap `StiffRobertsonTarget` as a `PanelCase` for `frontier_v2`."""
    from .sciml_targets import StiffRobertsonTarget

    target = StiffRobertsonTarget(seed=seed)
    # Reference coordinates centered on the true log-rate parameters with prior scale
    coord_refs = tuple(
        CoordinateRef(
            name=f"theta.{j}",
            finite_variance=True,
            mean=float(target.theta_true[j]),
            sd=1.0,
            cdf_fn=lambda v, m=float(target.theta_true[j]): float(ndtr(v - m)),
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
        for j in range(target.dim)
    )
    case = CaseSpec(
        case_id="stiff_robertson",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=(),
        mmd_calibration=None,
    )
    return PanelCase(
        suite="frontier",
        case_id=case.case_id,
        difficulty="stiff_ode_1e7",
        target=target,
        case_spec=case,
        is_stan=False,
    )


def build_frontier_v2_panel(
    *,
    include_stiff_ode: bool = True,
    eval_n_draws: int = 400,
    n_calib_runs: int = 12,
    seed: int = 4200,
) -> list[PanelCase]:
    """Build the actual `frontier_v2` panel matching `build_frontier_v2_manifest()`."""
    from .panels import _normalize_panel_weights

    cases: list[PanelCase] = [
        build_exact_funnel_10d_case(eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, seed=seed),
        build_ill_cond_gaussian_100d_case(eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, seed=seed + 10),
        build_student_t_mix_10d_case(eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, seed=seed + 20),
    ]
    if include_stiff_ode:
        cases.append(build_stiff_robertson_panel_case(seed=seed + 30))
    cases.extend(
        [
            build_exact_multimodal_4d_case(eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, seed=seed + 40),
            build_exact_student_t_case(eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, seed=seed + 50),
        ]
    )
    return _normalize_panel_weights(cases)


def get_v2_manifest(suite_id: str) -> SuiteManifest:
    if suite_id not in V2_MANIFESTS:
        raise KeyError(f"unknown v2 suite_id {suite_id!r}; expected one of {sorted(V2_MANIFESTS)}")
    return V2_MANIFESTS[suite_id]  # type: ignore[index]


def list_v2_manifests() -> tuple[SuiteManifest, ...]:
    return tuple(V2_MANIFESTS.values())


__all__ = [
    "CORE_STAN_MODELS",
    "CORE_V2_BUDGETS",
    "FRONTIER_V2_BUDGETS",
    "IllConditionedGaussian100DTarget",
    "ManifestCaseEntry",
    "OPTIMUM_V2_BUDGETS",
    "OPTIMUM_V2_RUNGS",
    "PDE_V2_BUDGETS",
    "PDE_V2_RUNGS",
    "StudentTMixture10DTarget",
    "SuiteManifest",
    "V2SuiteId",
    "V2_MANIFESTS",
    "build_core_v2_manifest",
    "build_core_v2_panel",
    "build_frontier_v2_manifest",
    "build_frontier_v2_panel",
    "build_highd_forward_v2_manifest",
    "build_ill_cond_gaussian_100d_case",
    "build_optimum_v2_cases",
    "build_optimum_v2_manifest",
    "build_stiff_robertson_panel_case",
    "build_student_t_mix_10d_case",
    "compute_manifest_digest",
    "get_v2_manifest",
    "list_v2_manifests",
    "make_coupled_hjb_lqg_16d",
    "make_rotated_ackley_20d",
    "make_rotated_rastrigin_20d",
]
