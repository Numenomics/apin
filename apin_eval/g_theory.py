"""Generalizability Theory (G-theory) reliability and replication-budget diagnostics.

Implements crossed mixed-effects REML variance decomposition and Decision-study
(D-study) diagnostics by ``(arena, hardware_profile, split)`` profile, motivated by
Hardy et al. (*Benchmarks as Measurement Instruments*, arXiv:2612.12308v2).

Core statistical model:
    Without shared RNG seeds (``seed_structure="none"``):
        Y_{mts} = mu + M_m + T_t + (MT)_{mt} + e_{mts}
    With target-specific shared RNG seeds (``seed_structure="target_seed"``):
        Y_{mts} = mu + M_m + T_t + (MT)_{mt} + (TS)_{ts} + e_{mts}
    With globally crossed RNG seeds (``seed_structure="crossed"``):
        Y_{mts} = mu + M_m + T_t + (MT)_{mt} + S_s + (TS)_{ts} + e_{mts}

Statistical guardrails:
  1. Never drop failures, timeouts, or zero-ESS runs before fitting (avoids selection
     bias from conditioning on successful runs).
  2. Analyze positive speedups and ESS/s on the log10 scale while keeping Open Score
     on its existing scale.
  3. Compute exact contrast variances from the fitted REML covariance structure
     ``Omega = W^T Sigma_err W`` for unbalanced target/replicate coverage rather than
     plugging mean ``(n, r)`` into balanced formulas.
  4. Avoid post-selection bias in top-k variance-collapse diagnostics by using an
     independently selected cohort or split-sample selection, paired differences, and
     target-cluster bootstrap CIs; treat boundary ``sigma_M^2 = 0`` as low power, not
     proof of equality.
  5. Report D-study target/replicate budgets ``(n*, r*)`` and marginal SNR gains for
     adding targets vs adding replicates.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import t as student_t

from .open_ended import DEFAULT_OPEN_ENDED_CONFIG, OpenEndedBenchmarkSummary, compute_open_score

SeedStructure = Literal["none", "target_seed", "crossed"]
MetricKind = Literal["open_score", "log10_ess_per_s", "log10_speedup", "raw"]
DStudyRecommendation = Literal[
    "already_met",
    "add_targets",
    "add_replicates",
    "unidentifiable_residual",
    "zero_method_variance",
]
TopKSelectionMode = Literal["external_cohort", "split_targets", "split_seeds"]

DEFAULT_RELIABILITY_THRESHOLDS: tuple[float, ...] = (0.80, 0.90, 0.95)
_CELL_ID_RE = re.compile(r"b(\d+)-m(\d+)")
_EPS_ZERO = 1e-12


@dataclass(frozen=True)
class ProfileKey:
    """Stratification key separating arenas, hardware profiles, and splits."""

    arena: str
    hardware_profile: str
    split: str

    @property
    def label(self) -> str:
        return f"{self.arena}/{self.hardware_profile}/{self.split}"

    def to_dict(self) -> dict[str, str]:
        return {
            "arena": self.arena,
            "hardware_profile": self.hardware_profile,
            "split": self.split,
        }


@dataclass(frozen=True)
class GTheoryObservation:
    """One run-level observation in a crossed (method, target, seed) design."""

    method_id: str
    target_id: str
    seed_id: int | str
    value: float | None
    status: str = "ok"
    arena: str = "posterior"
    hardware_profile: str = "unknown"
    split: str = "unknown"
    baseline_value: float | None = None
    baseline_status: str = "ok"

    @property
    def profile(self) -> ProfileKey:
        return ProfileKey(
            arena=self.arena,
            hardware_profile=self.hardware_profile,
            split=self.split,
        )


@dataclass(frozen=True)
class VarianceComponents:
    """Fitted REML variance components for a crossed random-effects model."""

    grand_mean: float
    sigma_m_sq: float
    sigma_t_sq: float
    sigma_mt_sq: float
    sigma_s_sq: float
    sigma_ts_sq: float
    sigma_e_sq: float
    total_variance: float
    reml_log_likelihood: float
    converged: bool
    seed_structure: SeedStructure
    residual_confounded: bool
    boundary_sigma_m_zero: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "grand_mean": self.grand_mean,
            "sigma_m_sq": self.sigma_m_sq,
            "sigma_t_sq": self.sigma_t_sq,
            "sigma_mt_sq": self.sigma_mt_sq,
            "sigma_s_sq": self.sigma_s_sq,
            "sigma_ts_sq": self.sigma_ts_sq,
            "sigma_e_sq": self.sigma_e_sq,
            "total_variance": self.total_variance,
            "reml_log_likelihood": self.reml_log_likelihood,
            "converged": self.converged,
            "seed_structure": self.seed_structure,
            "residual_confounded": self.residual_confounded,
            "boundary_sigma_m_zero": self.boundary_sigma_m_zero,
        }


@dataclass(frozen=True)
class ContrastSummary:
    """Pairwise method contrast with exact REML covariance SE and paired target CI."""

    method_a: str
    method_b: str
    mean_a: float
    mean_b: float
    diff: float
    reml_se: float
    paired_se: float | None
    paired_ci_low: float | None
    paired_ci_high: float | None
    n_shared_targets: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_a": self.method_a,
            "method_b": self.method_b,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "diff": self.diff,
            "reml_se": self.reml_se,
            "paired_se": self.paired_se,
            "paired_ci_low": self.paired_ci_low,
            "paired_ci_high": self.paired_ci_high,
            "n_shared_targets": self.n_shared_targets,
        }


@dataclass(frozen=True)
class DStudyThreshold:
    """Target/replicate budget estimates to hit a specified reliability threshold."""

    target_g: float
    target_snr: float
    n_star_at_current_r: int | None
    r_star_at_current_n: int | None
    achievable_by_replicates_only: bool
    asymptotic_g_at_current_n: float
    phi_n_star_at_current_r: int | None
    optimal_n: int | None
    optimal_r: int | None
    optimal_cost: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_g": self.target_g,
            "target_snr": self.target_snr,
            "n_star_at_current_r": self.n_star_at_current_r,
            "r_star_at_current_n": self.r_star_at_current_n,
            "achievable_by_replicates_only": self.achievable_by_replicates_only,
            "asymptotic_g_at_current_n": self.asymptotic_g_at_current_n,
            "phi_n_star_at_current_r": self.phi_n_star_at_current_r,
            "optimal_n": self.optimal_n,
            "optimal_r": self.optimal_r,
            "optimal_cost": self.optimal_cost,
        }


@dataclass(frozen=True)
class DStudyReport:
    """Decision-study (D-study) replication-budget diagnostics."""

    current_n: float
    current_r: float
    target_cost_ratio: float
    marginal_snr_per_target: float
    marginal_snr_per_replicate: float | None
    recommendation: DStudyRecommendation
    thresholds: tuple[DStudyThreshold, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_n": self.current_n,
            "current_r": self.current_r,
            "target_cost_ratio": self.target_cost_ratio,
            "marginal_snr_per_target": self.marginal_snr_per_target,
            "marginal_snr_per_replicate": self.marginal_snr_per_replicate,
            "recommendation": self.recommendation,
            "thresholds": [t.to_dict() for t in self.thresholds],
        }


@dataclass(frozen=True)
class FailureSummary:
    """Explicit accounting of failed/timed-out/zero-ESS runs retained in the fit."""

    n_total: int
    n_ok: int
    n_failed: int
    failure_rate: float
    failure_encoding: str
    per_method_failure_rate: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_ok": self.n_ok,
            "n_failed": self.n_failed,
            "failure_rate": self.failure_rate,
            "failure_encoding": self.failure_encoding,
            "per_method_failure_rate": dict(self.per_method_failure_rate),
        }


@dataclass(frozen=True)
class TopKDiagnostic:
    """Top-k variance-collapse diagnostic using independent or split-sample selection."""

    k: int
    cohort_methods: tuple[str, ...]
    selection_mode: TopKSelectionMode
    n_selection_units: int
    n_eval_units: int
    variance_components: VarianceComponents
    g_coeff: float
    phi_coeff: float
    snr: float
    bootstrap_g_ci: tuple[float, float] | None
    bootstrap_snr_ci: tuple[float, float] | None
    bootstrap_sigma_m_sq_ci: tuple[float, float] | None
    boundary_sigma_m_zero: bool
    low_power_note: str | None
    paired_contrasts: tuple[ContrastSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "cohort_methods": list(self.cohort_methods),
            "selection_mode": self.selection_mode,
            "n_selection_units": self.n_selection_units,
            "n_eval_units": self.n_eval_units,
            "variance_components": self.variance_components.to_dict(),
            "g_coeff": self.g_coeff,
            "phi_coeff": self.phi_coeff,
            "snr": _json_float(self.snr),
            "bootstrap_g_ci": list(self.bootstrap_g_ci) if self.bootstrap_g_ci is not None else None,
            "bootstrap_snr_ci": (
                [_json_float(self.bootstrap_snr_ci[0]), _json_float(self.bootstrap_snr_ci[1])]
                if self.bootstrap_snr_ci is not None
                else None
            ),
            "bootstrap_sigma_m_sq_ci": (
                list(self.bootstrap_sigma_m_sq_ci) if self.bootstrap_sigma_m_sq_ci is not None else None
            ),
            "boundary_sigma_m_zero": self.boundary_sigma_m_zero,
            "low_power_note": self.low_power_note,
            "paired_contrasts": [c.to_dict() for c in self.paired_contrasts],
        }


@dataclass(frozen=True)
class GTheoryReport:
    """Complete G-theory reliability and D-study report for one profile."""

    profile: ProfileKey
    metric: MetricKind
    n_observations: int
    n_methods: int
    n_targets: int
    n_seeds_max: int
    is_balanced: bool
    effective_n: float
    effective_r: float
    variance_components: VarianceComponents
    sigma_delta_sq: float
    sigma_delta_abs_sq: float
    g_coeff: float
    phi_coeff: float
    snr: float
    snr_phi: float
    balanced_g_coeff: float
    balanced_phi_coeff: float
    method_means: dict[str, float]
    pairwise_contrasts: tuple[ContrastSummary, ...]
    failures: FailureSummary
    d_study: DStudyReport
    top_k: tuple[TopKDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "metric": self.metric,
            "n_observations": self.n_observations,
            "n_methods": self.n_methods,
            "n_targets": self.n_targets,
            "n_seeds_max": self.n_seeds_max,
            "is_balanced": self.is_balanced,
            "effective_n": self.effective_n,
            "effective_r": self.effective_r,
            "variance_components": self.variance_components.to_dict(),
            "sigma_delta_sq": self.sigma_delta_sq,
            "sigma_delta_abs_sq": self.sigma_delta_abs_sq,
            "g_coeff": self.g_coeff,
            "phi_coeff": self.phi_coeff,
            "snr": _json_float(self.snr),
            "snr_phi": _json_float(self.snr_phi),
            "balanced_g_coeff": self.balanced_g_coeff,
            "balanced_phi_coeff": self.balanced_phi_coeff,
            "method_means": dict(self.method_means),
            "pairwise_contrasts": [c.to_dict() for c in self.pairwise_contrasts],
            "failures": self.failures.to_dict(),
            "d_study": self.d_study.to_dict(),
            "top_k": [tk.to_dict() for tk in self.top_k],
        }


def _json_float(val: float) -> float | str:
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if math.isnan(val):
        return "nan"
    return float(val)


def _ratio_reliability(signal: float, noise: float) -> tuple[float, float]:
    """Return ``(coeff, snr)`` satisfying ``coeff = snr / (1 + snr)`` exactly."""
    s = max(0.0, float(signal))
    e = max(0.0, float(noise))
    if s <= 0.0:
        return 0.0, 0.0
    if e <= 0.0:
        return 1.0, math.inf
    return s / (s + e), s / e


def _balanced_error_variances(
    vc: VarianceComponents,
    n: float,
    r: float,
) -> tuple[float, float]:
    """Balanced relative (sigma_delta_sq) and absolute (sigma_Delta_sq) error variances."""
    if n <= 0.0 or r <= 0.0:
        raise ValueError(f"n and r must be positive, got n={n}, r={r}")
    sigma_delta_sq = vc.sigma_mt_sq / n + vc.sigma_e_sq / (n * r)
    sigma_delta_abs_sq = (
        vc.sigma_t_sq / n
        + vc.sigma_mt_sq / n
        + vc.sigma_s_sq / r
        + vc.sigma_ts_sq / (n * r)
        + vc.sigma_e_sq / (n * r)
    )
    return sigma_delta_sq, sigma_delta_abs_sq


# ---------------------------------------------------------------------------
# Design indexing and exact REML solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DesignEncoding:
    y: np.ndarray
    methods: tuple[str, ...]
    targets: tuple[str, ...]
    seeds: tuple[str, ...]
    m_idx: np.ndarray
    t_idx: np.ndarray
    s_idx: np.ndarray
    mt_idx: np.ndarray
    ts_idx: np.ndarray
    n_mt: int
    n_ts: int
    cell_counts: dict[tuple[int, int], int]
    is_balanced: bool
    max_reps: int


def _encode_design(
    method_ids: Sequence[str],
    target_ids: Sequence[str],
    seed_ids: Sequence[int | str],
    values: Sequence[float],
) -> _DesignEncoding:
    n = len(values)
    if not (len(method_ids) == len(target_ids) == len(seed_ids) == n):
        raise ValueError("method_ids, target_ids, seed_ids, and values must have equal length")
    if n == 0:
        raise ValueError("observations must be non-empty")
    y = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("all encoded observation values must be finite")

    methods = tuple(dict.fromkeys(str(m) for m in method_ids))
    targets = tuple(dict.fromkeys(str(t) for t in target_ids))
    seeds = tuple(dict.fromkeys(str(s) for s in seed_ids))
    m_map = {m: i for i, m in enumerate(methods)}
    t_map = {t: i for i, t in enumerate(targets)}
    s_map = {s: i for i, s in enumerate(seeds)}

    m_idx = np.array([m_map[str(m)] for m in method_ids], dtype=np.int64)
    t_idx = np.array([t_map[str(t)] for t in target_ids], dtype=np.int64)
    s_idx = np.array([s_map[str(s)] for s in seed_ids], dtype=np.int64)

    mt_map: dict[tuple[int, int], int] = {}
    ts_map: dict[tuple[int, int], int] = {}
    mt_idx = np.empty(n, dtype=np.int64)
    ts_idx = np.empty(n, dtype=np.int64)
    cell_counts: dict[tuple[int, int], int] = {}

    for i in range(n):
        mt_key = (int(m_idx[i]), int(t_idx[i]))
        if mt_key not in mt_map:
            mt_map[mt_key] = len(mt_map)
        mt_idx[i] = mt_map[mt_key]
        cell_counts[mt_key] = cell_counts.get(mt_key, 0) + 1

        ts_key = (int(t_idx[i]), int(s_idx[i]))
        if ts_key not in ts_map:
            ts_map[ts_key] = len(ts_map)
        ts_idx[i] = ts_map[ts_key]

    n_m = len(methods)
    n_t = len(targets)
    counts = list(cell_counts.values())
    max_reps = max(counts)
    is_balanced = len(cell_counts) == n_m * n_t and len(set(counts)) == 1

    return _DesignEncoding(
        y=y,
        methods=methods,
        targets=targets,
        seeds=seeds,
        m_idx=m_idx,
        t_idx=t_idx,
        s_idx=s_idx,
        mt_idx=mt_idx,
        ts_idx=ts_idx,
        n_mt=len(mt_map),
        n_ts=len(ts_map),
        cell_counts=cell_counts,
        is_balanced=is_balanced,
        max_reps=max_reps,
    )


def _indicator_matrix(idx: np.ndarray, n_levels: int) -> np.ndarray:
    z = np.zeros((len(idx), n_levels), dtype=np.float64)
    z[np.arange(len(idx)), idx] = 1.0
    return z


def _anova_warm_start(
    enc: _DesignEncoding,
    names: tuple[str, ...],
) -> tuple[dict[str, float], float]:
    """Compute non-negative ANOVA / method-of-moments warm-start for variance components."""
    y = enc.y
    n_m = len(enc.methods)
    n_t = len(enc.targets)
    total_var = float(np.var(y, ddof=1)) if len(y) > 1 else 0.0
    if total_var <= 0.0:
        return {name: 0.0 for name in names}, 0.0

    # Within-(m,t) cell variance estimate for residual.
    cell_sums = np.zeros(enc.n_mt, dtype=np.float64)
    cell_cnts = np.zeros(enc.n_mt, dtype=np.float64)
    np.add.at(cell_sums, enc.mt_idx, y)
    np.add.at(cell_cnts, enc.mt_idx, 1.0)
    cell_means = cell_sums / cell_cnts
    ss_w = float(np.sum((y - cell_means[enc.mt_idx]) ** 2))
    df_w = len(y) - enc.n_mt

    if enc.is_balanced and names == ("m", "t", "mt"):
        r = enc.max_reps
        grand = float(np.mean(y))
        m_means = np.array([float(np.mean(y[enc.m_idx == m])) for m in range(n_m)])
        t_means = np.array([float(np.mean(y[enc.t_idx == t])) for t in range(n_t)])
        ss_m = n_t * r * float(np.sum((m_means - grand) ** 2))
        ss_t = n_m * r * float(np.sum((t_means - grand) ** 2))
        ss_mt = r * float(
            np.sum(
                [
                    (cell_means[enc.mt_idx[i]] - m_means[enc.m_idx[i]] - t_means[enc.t_idx[i]] + grand) ** 2
                    for i in range(len(y))
                ]
            )
            / r
        )
        ms_m = ss_m / max(1, n_m - 1) if n_m > 1 else 0.0
        ms_t = ss_t / max(1, n_t - 1) if n_t > 1 else 0.0
        ms_mt = ss_mt / max(1, (n_m - 1) * (n_t - 1)) if (n_m > 1 and n_t > 1) else 0.0
        ms_e = ss_w / df_w if df_w > 0 else 0.0

        s_e = max(0.0, ms_e)
        s_mt = max(0.0, (ms_mt - ms_e) / r)
        s_t = max(0.0, (ms_t - ms_mt) / (n_m * r)) if n_t > 1 else 0.0
        s_m = max(0.0, (ms_m - ms_mt) / (n_t * r)) if n_m > 1 else 0.0
        return {"m": s_m, "t": s_t, "mt": s_mt}, s_e

    # General fallback warm-start for unbalanced or shared-seed designs.
    s_e = ss_w / df_w if df_w > 0 else total_var * 0.25
    share = max(total_var - s_e, total_var * 0.1) / max(1, len(names))
    return {name: max(0.0, share) for name in names}, max(s_e, 1e-12 * total_var)


def _fit_profiled_reml_core(
    y: np.ndarray,
    z_blocks: list[np.ndarray],
    names: tuple[str, ...],
    init_sigmas: dict[str, float],
    init_sigma_e: float,
    *,
    n_starts: int = 3,
) -> tuple[float, dict[str, float], float, float, bool]:
    """Minimize profiled REML deviance via q x q Woodbury/Cholesky with analytical gradient.

    Returns ``(grand_mean, {name: sigma_k_sq}, sigma_e_sq, reml_log_likelihood, converged)``.
    """
    n = len(y)
    if n <= 1:
        return float(y[0]) if n == 1 else 0.0, {name: 0.0 for name in names}, 0.0, 0.0, True

    # Center y for numerical stability (REML is shift-invariant for fixed intercept).
    y_shift = float(np.mean(y))
    yc = y - y_shift
    y_norm2 = float(np.dot(yc, yc))
    if y_norm2 <= 0.0:
        return y_shift, {name: 0.0 for name in names}, 0.0, 0.0, True

    # Standardize scale so optimizer tolerances are scale-invariant.
    y_scale = math.sqrt(y_norm2 / (n - 1))
    ys = yc / y_scale
    k_blocks = len(z_blocks)
    if k_blocks == 0:
        s_e = float(np.dot(ys, ys) / (n - 1)) * (y_scale**2)
        ll = -0.5 * (n - 1) * (math.log(2.0 * math.pi * s_e) + 1.0) - 0.5 * math.log(n)
        return y_shift, {}, s_e, ll, True

    z = np.hstack(z_blocks)
    q = z.shape[1]
    slices: list[slice] = []
    offset = 0
    for blk in z_blocks:
        w = blk.shape[1]
        slices.append(slice(offset, offset + w))
        offset += w

    # Precompute sufficient cross-products once (all operations stay in q x q).
    g_zz = z.T @ z
    z_t_1 = np.sum(z, axis=0)
    z_t_y = z.T @ ys
    y_t_y = float(np.dot(ys, ys))
    df = float(n - 1)

    def _eval(lam: np.ndarray) -> tuple[float, np.ndarray, float, float]:
        lam_pos = np.maximum(lam, 0.0)
        d_sqrt = np.empty(q, dtype=np.float64)
        for idx_k, sl in enumerate(slices):
            d_sqrt[sl] = math.sqrt(float(lam_pos[idx_k]))

        # B = I_q + D^{1/2} (Z^T Z) D^{1/2}
        b_mat = (d_sqrt[:, None] * g_zz) * d_sqrt[None, :]
        b_mat[np.diag_indices(q)] += 1.0

        try:
            cf = cho_factor(b_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros(k_blocks, dtype=np.float64), 0.0, 1.0

        l_diag = np.diag(cf[0])
        logdet_h = 2.0 * float(np.sum(np.log(l_diag)))

        u_1 = d_sqrt * z_t_1
        u_y = d_sqrt * z_t_y
        b_inv_u1 = cho_solve(cf, u_1, check_finite=False)
        b_inv_uy = cho_solve(cf, u_y, check_finite=False)

        x_hinv_x = float(n) - float(np.dot(u_1, b_inv_u1))
        if x_hinv_x <= 1e-15:
            return 1e30, np.zeros(k_blocks, dtype=np.float64), 0.0, 1.0

        x_hinv_y = float(np.sum(ys)) - float(np.dot(u_1, b_inv_uy))
        beta = x_hinv_y / x_hinv_x
        y_hinv_y = y_t_y - float(np.dot(u_y, b_inv_uy))
        q_val = max(1e-30, y_hinv_y - x_hinv_y * beta)
        sigma_e_hat = q_val / df

        dev = df * (1.0 + math.log(sigma_e_hat)) + logdet_h + math.log(x_hinv_x)

        # Analytical gradient: d(dev)/d(lam_k) = tr(Z_k^T P Z_k) - ||Z_k^T P y||^2 / sigma_e_hat
        # where P = H^{-1} - H^{-1} 1 (1^T H^{-1} 1)^{-1} 1^T H^{-1}.
        # Using Z^T H^{-1} v = Z^T v - G_{ZZ} D^{1/2} B^{-1} D^{1/2} Z^T v:
        z_hinv_1 = z_t_1 - g_zz @ (d_sqrt * b_inv_u1)
        z_hinv_y = z_t_y - g_zz @ (d_sqrt * b_inv_uy)
        z_p_y = z_hinv_y - z_hinv_1 * beta

        # Compute diag(Z^T H^{-1} Z) efficiently with a single triangular solve:
        # Z^T H^{-1} Z = G_{ZZ} - (G_{ZZ} D^{1/2}) (L L^T)^{-1} (D^{1/2} G_{ZZ})
        # so diag(...) = diag(G_{ZZ}) - colsum((L^{-1} (D^{1/2} G_{ZZ}))^2).
        l_inv_mt = solve_triangular(cf[0], d_sqrt[:, None] * g_zz, lower=True, check_finite=False)
        diag_z_hinv_z = np.diag(g_zz) - np.sum(l_inv_mt * l_inv_mt, axis=0)
        diag_z_p_z = diag_z_hinv_z - (z_hinv_1 * z_hinv_1) / x_hinv_x

        grad = np.empty(k_blocks, dtype=np.float64)
        for idx_k, sl in enumerate(slices):
            tr_term = float(np.sum(diag_z_p_z[sl]))
            quad_term = float(np.dot(z_p_y[sl], z_p_y[sl])) / sigma_e_hat
            grad[idx_k] = tr_term - quad_term

        return dev, grad, beta, sigma_e_hat

    def _obj_and_grad(lam: np.ndarray) -> tuple[float, np.ndarray]:
        dev, grad, _, _ = _eval(lam)
        return dev, grad

    # Build multi-start initializations in lambda = sigma_k^2 / sigma_e^2 space.
    denom = max(init_sigma_e, 1e-6 * (y_scale**2))
    lam_warm = np.array([max(0.0, init_sigmas.get(name, 0.0) / denom) for name in names], dtype=np.float64)
    lam_warm = np.clip(lam_warm, 0.0, 1e6)

    all_starts = [
        lam_warm,
        np.ones(k_blocks, dtype=np.float64),
        np.full(k_blocks, 0.1, dtype=np.float64),
    ]
    starts = all_starts[: max(1, int(n_starts))]
    bounds = [(0.0, 1e8)] * k_blocks

    best_dev = math.inf
    best_lam = lam_warm
    best_converged = False

    for x0 in starts:
        res = minimize(
            _obj_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300},
        )
        if math.isfinite(res.fun) and res.fun < best_dev:
            best_dev = float(res.fun)
            best_lam = np.maximum(res.x, 0.0)
            best_converged = bool(res.success)

    dev, _, beta_s, sigma_e_s = _eval(best_lam)
    var_scale = y_scale**2
    sigma_e_sq = float(sigma_e_s * var_scale)
    sigmas = {name: float(best_lam[idx] * sigma_e_sq) for idx, name in enumerate(names)}
    grand_mean = float(y_shift + beta_s * y_scale)
    # Full REML log-likelihood (including constant term -0.5 * (N - 1) * log(2*pi) and scale shift)
    reml_ll = -0.5 * (dev + df * math.log(var_scale) + df * math.log(2.0 * math.pi))
    return grand_mean, sigmas, sigma_e_sq, reml_ll, best_converged


def fit_crossed_reml(
    method_ids: Sequence[str],
    target_ids: Sequence[str],
    seed_ids: Sequence[int | str],
    values: Sequence[float],
    *,
    seed_structure: SeedStructure = "none",
    _n_starts: int = 3,
) -> VarianceComponents:
    """Fit exact REML variance components for a crossed (method, target, seed) design.

    Handles:
      - Balanced and unbalanced designs (unequal target coverage or replicate counts)
      - Single-replicate designs (``max_reps == 1``), flagging ``residual_confounded=True``
        and assigning the confounded ``(MT, e)`` variance to ``sigma_mt_sq`` (conservative:
        does not claim adding replicates reduces confounded variance)
      - Zero-variance / noiseless regimes (exact collapse when within-cell variance is 0)
      - Shared RNG seeds (``seed_structure="target_seed"`` adds ``sigma_ts_sq``;
        ``seed_structure="crossed"`` adds both ``sigma_s_sq`` and ``sigma_ts_sq``)
    """
    if seed_structure not in ("none", "target_seed", "crossed"):
        raise ValueError(f"invalid seed_structure: {seed_structure!r}")

    enc = _encode_design(method_ids, target_ids, seed_ids, values)
    y = enc.y
    n = len(y)
    n_m = len(enc.methods)
    n_t = len(enc.targets)
    n_s = len(enc.seeds)
    y_var = float(np.var(y, ddof=1)) if n > 1 else 0.0

    # Degenerate zero-variance case: all observations identical.
    if y_var <= 0.0:
        return VarianceComponents(
            grand_mean=float(np.mean(y)),
            sigma_m_sq=0.0,
            sigma_t_sq=0.0,
            sigma_mt_sq=0.0,
            sigma_s_sq=0.0,
            sigma_ts_sq=0.0,
            sigma_e_sq=0.0,
            total_variance=0.0,
            reml_log_likelihood=0.0,
            converged=True,
            seed_structure=seed_structure,
            residual_confounded=(enc.max_reps <= 1),
            boundary_sigma_m_zero=True,
        )

    residual_confounded = enc.max_reps <= 1

    # Check if within-cell variance is identically zero (noiseless replicates) when not using shared seeds.
    cell_sums = np.zeros(enc.n_mt, dtype=np.float64)
    cell_cnts = np.zeros(enc.n_mt, dtype=np.float64)
    np.add.at(cell_sums, enc.mt_idx, y)
    np.add.at(cell_cnts, enc.mt_idx, 1.0)
    cell_means = cell_sums / cell_cnts
    ss_within = float(np.sum((y - cell_means[enc.mt_idx]) ** 2))
    noiseless_within = (not residual_confounded) and (ss_within <= 1e-24 * n * y_var) and (seed_structure == "none")

    if residual_confounded or noiseless_within:
        # Collapse to unique (method, target) cells and treat MT as the cell-level residual.
        # In both cases sigma_e_sq = 0.0 (either confounded with MT or identically zero).
        cell_m: list[str] = []
        cell_t: list[str] = []
        cell_y: list[float] = []
        seen_mt: set[int] = set()
        for i in range(n):
            mt_i = int(enc.mt_idx[i])
            if mt_i not in seen_mt:
                seen_mt.add(mt_i)
                cell_m.append(enc.methods[int(enc.m_idx[i])])
                cell_t.append(enc.targets[int(enc.t_idx[i])])
                cell_y.append(float(cell_means[mt_i]))

        c_enc = _encode_design(cell_m, cell_t, ["0"] * len(cell_y), cell_y)
        blocks: list[np.ndarray] = []
        names_list: list[str] = []
        if len(c_enc.methods) > 1:
            blocks.append(_indicator_matrix(c_enc.m_idx, len(c_enc.methods)))
            names_list.append("m")
        if len(c_enc.targets) > 1:
            blocks.append(_indicator_matrix(c_enc.t_idx, len(c_enc.targets)))
            names_list.append("t")
        names = tuple(names_list)

        # Check if cell means are purely additive (M_m + T_t with zero interaction MT):
        # Project c_enc.y onto span([1, Z_M, Z_T]) to check exact zero interaction.
        design_mt = np.hstack([np.ones((len(c_enc.y), 1), dtype=np.float64), *blocks]) if blocks else np.ones((len(c_enc.y), 1))
        coef, *_ = np.linalg.lstsq(design_mt, c_enc.y, rcond=None)
        resid_mt = c_enc.y - design_mt @ coef
        ss_mt = float(np.dot(resid_mt, resid_mt))
        df_mt = len(c_enc.y) - int(np.linalg.matrix_rank(design_mt))

        if df_mt > 0 and ss_mt <= 1e-24 * len(c_enc.y) * y_var:
            # Purely additive noiseless model: sigma_mt_sq = 0, sigma_e_sq = 0.
            grand = float(np.mean(c_enc.y))
            m_eff = np.array([float(np.mean(c_enc.y[c_enc.m_idx == m])) for m in range(len(c_enc.methods))])
            t_eff = np.array([float(np.mean(c_enc.y[c_enc.t_idx == t])) for t in range(len(c_enc.targets))])
            s_m = float(np.var(m_eff, ddof=1)) if len(m_eff) > 1 else 0.0
            s_t = float(np.var(t_eff, ddof=1)) if len(t_eff) > 1 else 0.0
            tot = s_m + s_t
            return VarianceComponents(
                grand_mean=grand,
                sigma_m_sq=s_m,
                sigma_t_sq=s_t,
                sigma_mt_sq=0.0,
                sigma_s_sq=0.0,
                sigma_ts_sq=0.0,
                sigma_e_sq=0.0,
                total_variance=tot,
                reml_log_likelihood=math.inf,
                converged=True,
                seed_structure=seed_structure,
                residual_confounded=residual_confounded,
                boundary_sigma_m_zero=(s_m <= _EPS_ZERO * max(tot, 1.0)),
            )

        init_s = {name: float(np.var(c_enc.y, ddof=1)) * 0.25 for name in names}
        init_e = max(1e-6, float(np.var(c_enc.y, ddof=1)) * 0.5)
        grand, sigmas, s_mt, ll, conv = _fit_profiled_reml_core(
            c_enc.y, blocks, names, init_s, init_e, n_starts=_n_starts
        )
        s_m = sigmas.get("m", 0.0)
        s_t = sigmas.get("t", 0.0)
        tot = s_m + s_t + s_mt
        return VarianceComponents(
            grand_mean=grand,
            sigma_m_sq=s_m,
            sigma_t_sq=s_t,
            sigma_mt_sq=s_mt,
            sigma_s_sq=0.0,
            sigma_ts_sq=0.0,
            sigma_e_sq=0.0,
            total_variance=tot,
            reml_log_likelihood=ll,
            converged=conv,
            seed_structure=seed_structure,
            residual_confounded=residual_confounded,
            boundary_sigma_m_zero=(s_m <= _EPS_ZERO * max(tot, 1.0)),
        )

    # Full multi-replicate model.
    z_blocks: list[np.ndarray] = []
    names_list = []
    if n_m > 1:
        z_blocks.append(_indicator_matrix(enc.m_idx, n_m))
        names_list.append("m")
    if n_t > 1:
        z_blocks.append(_indicator_matrix(enc.t_idx, n_t))
        names_list.append("t")
    if enc.n_mt > 1 and enc.n_mt < n:
        z_blocks.append(_indicator_matrix(enc.mt_idx, enc.n_mt))
        names_list.append("mt")
    if seed_structure == "crossed" and n_s > 1:
        z_blocks.append(_indicator_matrix(enc.s_idx, n_s))
        names_list.append("s")
    if seed_structure in ("target_seed", "crossed") and enc.n_ts > 1 and enc.n_ts < n:
        z_blocks.append(_indicator_matrix(enc.ts_idx, enc.n_ts))
        names_list.append("ts")

    names = tuple(names_list)
    init_sigmas, init_sigma_e = _anova_warm_start(enc, names)
    grand, sigmas, s_e, ll, conv = _fit_profiled_reml_core(
        y, z_blocks, names, init_sigmas, init_sigma_e, n_starts=_n_starts
    )

    s_m = sigmas.get("m", 0.0)
    s_t = sigmas.get("t", 0.0)
    s_mt = sigmas.get("mt", 0.0)
    s_s = sigmas.get("s", 0.0)
    s_ts = sigmas.get("ts", 0.0)
    tot = s_m + s_t + s_mt + s_s + s_ts + s_e

    return VarianceComponents(
        grand_mean=grand,
        sigma_m_sq=s_m,
        sigma_t_sq=s_t,
        sigma_mt_sq=s_mt,
        sigma_s_sq=s_s,
        sigma_ts_sq=s_ts,
        sigma_e_sq=s_e,
        total_variance=tot,
        reml_log_likelihood=ll,
        converged=conv,
        seed_structure=seed_structure,
        residual_confounded=False,
        boundary_sigma_m_zero=(s_m <= _EPS_ZERO * max(tot, 1.0)),
    )


# ---------------------------------------------------------------------------
# Exact unbalanced REML contrast covariance & reliability
# ---------------------------------------------------------------------------


def _method_weight_matrix(
    enc: _DesignEncoding,
    target_weights: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float], float, float]:
    """Build N x n_M weight matrix W for method scores (averaging replicates then targets).

    Each method m's score is ``hat_mu_m = sum_{t in T_m} w_{mt} * bar_Y_{mt}`` where
    ``w_{mt}`` are normalized target weights over the targets ``T_m`` covered by method m.
    Returns ``(W, method_means, effective_n, effective_r)``.
    """
    n = len(enc.y)
    n_m = len(enc.methods)
    w_mat = np.zeros((n, n_m), dtype=np.float64)

    # Group observation indices by (m, t).
    mt_obs: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        mt_obs.setdefault((int(enc.m_idx[i]), int(enc.t_idx[i])), []).append(i)

    eff_ns: list[float] = []
    eff_rs: list[float] = []
    for m_i in range(n_m):
        covered_t = [t_i for t_i in range(len(enc.targets)) if (m_i, t_i) in mt_obs]
        if not covered_t:
            continue
        raw_tw = np.array(
            [
                float(target_weights[enc.targets[t_i]]) if (target_weights and enc.targets[t_i] in target_weights) else 1.0
                for t_i in covered_t
            ],
            dtype=np.float64,
        )
        tw_sum = float(np.sum(raw_tw))
        if tw_sum <= 0.0:
            raise ValueError("target_weights must have positive sum for each covered method")
        tw = raw_tw / tw_sum
        eff_ns.append(1.0 / float(np.sum(tw * tw)))
        reps_m = [len(mt_obs[(m_i, t_i)]) for t_i in covered_t]
        # Harmonic mean replicate count for method m.
        eff_rs.append(len(reps_m) / sum(1.0 / r for r in reps_m))
        for t_i, wt in zip(covered_t, tw):
            idxs = mt_obs[(m_i, t_i)]
            w_mat[idxs, m_i] = wt / float(len(idxs))

    means_vec = w_mat.T @ enc.y
    method_means = {enc.methods[i]: float(means_vec[i]) for i in range(n_m)}
    effective_n = float(np.mean(eff_ns)) if eff_ns else 0.0
    effective_r = float(np.mean(eff_rs)) if eff_rs else 0.0
    return w_mat, method_means, effective_n, effective_r


def _error_covariance_matrix(enc: _DesignEncoding, vc: VarianceComponents, w_mat: np.ndarray) -> np.ndarray:
    """Compute exact n_M x n_M error covariance ``Omega = W^T Sigma_err W`` without forming N x N."""
    n_m = w_mat.shape[1]
    omega = vc.sigma_e_sq * (w_mat.T @ w_mat)

    def _add_term(sigma_sq: float, idx: np.ndarray, n_levels: int) -> None:
        nonlocal omega
        if sigma_sq <= 0.0:
            return
        # Z_k^T W has shape (n_levels, n_m)
        zt_w = np.zeros((n_levels, n_m), dtype=np.float64)
        np.add.at(zt_w, idx, w_mat)
        omega = omega + sigma_sq * (zt_w.T @ zt_w)

    _add_term(vc.sigma_t_sq, enc.t_idx, len(enc.targets))
    _add_term(vc.sigma_mt_sq, enc.mt_idx, enc.n_mt)
    _add_term(vc.sigma_s_sq, enc.s_idx, len(enc.seeds))
    _add_term(vc.sigma_ts_sq, enc.ts_idx, enc.n_ts)
    return 0.5 * (omega + omega.T)


def _compute_paired_contrasts(
    enc: _DesignEncoding,
    method_means: Mapping[str, float],
    omega: np.ndarray,
) -> tuple[ContrastSummary, ...]:
    """Compute pairwise REML contrast SEs and paired target-level 95% CIs."""
    n_m = len(enc.methods)
    # Build per-(method, target) cell mean lookup.
    cell_vals: dict[tuple[int, int], list[float]] = {}
    for i in range(len(enc.y)):
        cell_vals.setdefault((int(enc.m_idx[i]), int(enc.t_idx[i])), []).append(float(enc.y[i]))
    cell_mean = {k: float(np.mean(v)) for k, v in cell_vals.items()}

    out: list[ContrastSummary] = []
    for i in range(n_m):
        for j in range(i + 1, n_m):
            ma, mb = enc.methods[i], enc.methods[j]
            var_diff = max(0.0, float(omega[i, i] + omega[j, j] - 2.0 * omega[i, j]))
            reml_se = math.sqrt(var_diff)

            shared_diffs = [
                cell_mean[(i, t_i)] - cell_mean[(j, t_i)]
                for t_i in range(len(enc.targets))
                if (i, t_i) in cell_mean and (j, t_i) in cell_mean
            ]
            n_shared = len(shared_diffs)
            if n_shared >= 2:
                arr = np.asarray(shared_diffs, dtype=np.float64)
                p_mean = float(np.mean(arr))
                p_se = float(np.std(arr, ddof=1) / math.sqrt(n_shared))
                t_crit = float(student_t.ppf(0.975, df=n_shared - 1))
                ci_lo = p_mean - t_crit * p_se
                ci_hi = p_mean + t_crit * p_se
            else:
                p_se = None
                ci_lo = None
                ci_hi = None

            out.append(
                ContrastSummary(
                    method_a=ma,
                    method_b=mb,
                    mean_a=method_means[ma],
                    mean_b=method_means[mb],
                    diff=method_means[ma] - method_means[mb],
                    reml_se=reml_se,
                    paired_se=p_se,
                    paired_ci_low=ci_lo,
                    paired_ci_high=ci_hi,
                    n_shared_targets=n_shared,
                )
            )
    return tuple(out)


def compute_unbalanced_reliability(
    enc: _DesignEncoding,
    vc: VarianceComponents,
    *,
    target_weights: Mapping[str, float] | None = None,
) -> tuple[float, float, float, float, float, float, dict[str, float], float, float, tuple[ContrastSummary, ...]]:
    """Compute exact unbalanced ``(sigma_delta_sq, sigma_delta_abs_sq, G, Phi, SNR, SNR_phi, ...)``.

    Uses the exact REML error covariance ``Omega = W^T Sigma_err W``:
      - ``sigma_delta_sq = mean_{m < m'} 0.5 * (Omega_{mm} + Omega_{m'm'} - 2 Omega_{mm'})``
      - ``sigma_delta_abs_sq = mean_m Omega_{mm}``
    Reduces identically to the closed-form balanced formulas when coverage is balanced.
    """
    w_mat, method_means, eff_n, eff_r = _method_weight_matrix(enc, target_weights=target_weights)
    omega = _error_covariance_matrix(enc, vc, w_mat)
    n_m = len(enc.methods)

    sigma_delta_abs_sq = float(np.mean(np.diag(omega))) if n_m > 0 else 0.0
    if n_m >= 2:
        pair_vars: list[float] = []
        for i in range(n_m):
            for j in range(i + 1, n_m):
                pair_vars.append(max(0.0, float(omega[i, i] + omega[j, j] - 2.0 * omega[i, j])))
        sigma_delta_sq = 0.5 * float(np.mean(pair_vars))
    else:
        sigma_delta_sq = 0.0

    g_coeff, snr = _ratio_reliability(vc.sigma_m_sq, sigma_delta_sq)
    phi_coeff, snr_phi = _ratio_reliability(vc.sigma_m_sq, sigma_delta_abs_sq)
    contrasts = _compute_paired_contrasts(enc, method_means, omega)
    return (
        sigma_delta_sq,
        sigma_delta_abs_sq,
        g_coeff,
        phi_coeff,
        snr,
        snr_phi,
        method_means,
        eff_n,
        eff_r,
        contrasts,
    )


# ---------------------------------------------------------------------------
# Decision-study (D-study) replication-budget diagnostics
# ---------------------------------------------------------------------------


def compute_d_study(
    vc: VarianceComponents,
    *,
    current_n: float,
    current_r: float,
    thresholds: Sequence[float] = DEFAULT_RELIABILITY_THRESHOLDS,
    target_cost_ratio: float = 1.0,
) -> DStudyReport:
    """Compute D-study target/replicate budgets ``(n*, r*)`` and marginal SNR gains.

    ``target_cost_ratio = c_T / c_R`` specifies the cost of authoring/maintaining a new
    target relative to running one additional seed evaluation on an existing target
    (total cost modeled as ``c_T * n + c_R * n * r``, with ``c_R = 1``).
    """
    if current_n <= 0.0 or current_r <= 0.0:
        raise ValueError(f"current_n and current_r must be positive, got ({current_n}, {current_r})")
    if target_cost_ratio < 0.0 or not math.isfinite(target_cost_ratio):
        raise ValueError(f"target_cost_ratio must be finite >= 0, got {target_cost_ratio}")

    cur_delta, _ = _balanced_error_variances(vc, current_n, current_r)
    cur_g, cur_snr = _ratio_reliability(vc.sigma_m_sq, cur_delta)

    # Marginal SNR gain of +1 target vs +1 replicate at current (n, r).
    next_t_delta, _ = _balanced_error_variances(vc, current_n + 1.0, current_r)
    _, snr_plus_t = _ratio_reliability(vc.sigma_m_sq, next_t_delta)
    if math.isfinite(cur_snr) and math.isfinite(snr_plus_t):
        marg_t = max(0.0, snr_plus_t - cur_snr)
    else:
        marg_t = 0.0

    if vc.residual_confounded:
        marg_r: float | None = None
    else:
        next_r_delta, _ = _balanced_error_variances(vc, current_n, current_r + 1.0)
        _, snr_plus_r = _ratio_reliability(vc.sigma_m_sq, next_r_delta)
        if math.isfinite(cur_snr) and math.isfinite(snr_plus_r):
            marg_r = max(0.0, snr_plus_r - cur_snr)
        else:
            marg_r = 0.0

    asymp_g, _ = _ratio_reliability(vc.sigma_m_sq, vc.sigma_mt_sq / current_n)

    rows: list[DStudyThreshold] = []
    for raw_g in thresholds:
        g_star = float(raw_g)
        if not (0.0 < g_star < 1.0):
            raise ValueError(f"reliability threshold must lie in (0, 1), got {g_star}")
        snr_star = g_star / (1.0 - g_star)

        if vc.sigma_m_sq <= 0.0:
            rows.append(
                DStudyThreshold(
                    target_g=g_star,
                    target_snr=snr_star,
                    n_star_at_current_r=None,
                    r_star_at_current_n=None,
                    achievable_by_replicates_only=False,
                    asymptotic_g_at_current_n=0.0,
                    phi_n_star_at_current_r=None,
                    optimal_n=None,
                    optimal_r=None,
                    optimal_cost=None,
                )
            )
            continue

        # 1. Targets needed at current r:
        req_n = snr_star * (vc.sigma_mt_sq + vc.sigma_e_sq / current_r) / vc.sigma_m_sq
        n_star = max(1, int(math.ceil(req_n - 1e-12))) if req_n > 0.0 else 1

        # 2. Replicates needed at current n:
        if vc.residual_confounded:
            r_star: int | None = None
            achievable_r = False
        else:
            slack = vc.sigma_m_sq / snr_star - vc.sigma_mt_sq / current_n
            if slack <= 0.0:
                r_star = None
                achievable_r = False
            elif vc.sigma_e_sq <= 0.0:
                r_star = 1
                achievable_r = True
            else:
                r_star = max(1, int(math.ceil((vc.sigma_e_sq / (current_n * slack)) - 1e-12)))
                achievable_r = True

        # 3. Targets needed for absolute dependability Phi >= g_star at current r:
        # sigma_Delta^2(n, r) = (sigma_T^2 + sigma_MT^2 + (sigma_TS^2 + sigma_e^2)/r) / n + sigma_S^2 / r
        phi_slack = vc.sigma_m_sq / snr_star - vc.sigma_s_sq / current_r
        if phi_slack <= 0.0:
            phi_n_star: int | None = None
        else:
            phi_num = vc.sigma_t_sq + vc.sigma_mt_sq + (vc.sigma_ts_sq + vc.sigma_e_sq) / current_r
            phi_n_star = max(1, int(math.ceil((phi_num / phi_slack) - 1e-12))) if phi_num > 0.0 else 1

        # 4. Cost-aware optimal (n*, r*) minimizing cost(n, r) = n * (target_cost_ratio + r):
        if vc.residual_confounded:
            opt_n: int | None = n_star
            opt_r: int | None = 1
            opt_cost: float | None = float(n_star * (target_cost_ratio + 1.0))
        elif vc.sigma_e_sq <= 0.0:
            opt_n = max(1, int(math.ceil((snr_star * vc.sigma_mt_sq / vc.sigma_m_sq) - 1e-12)))
            opt_r = 1
            opt_cost = float(opt_n * (target_cost_ratio + 1.0))
        elif vc.sigma_mt_sq <= 0.0:
            # Pure residual error: n * r >= snr_star * sigma_e_sq / sigma_m_sq.
            # Cost = n * target_cost_ratio + n * r is minimized at n = 1!
            opt_n = 1
            opt_r = max(1, int(math.ceil((snr_star * vc.sigma_e_sq / vc.sigma_m_sq) - 1e-12)))
            opt_cost = float(opt_n * (target_cost_ratio + opt_r))
        else:
            # Continuous optimum of f(r) = (target_cost_ratio + r) * (sigma_mt_sq + sigma_e_sq / r)
            # is r_cont = sqrt(target_cost_ratio * sigma_e_sq / sigma_mt_sq).
            r_cont = math.sqrt(max(0.0, target_cost_ratio * vc.sigma_e_sq / vc.sigma_mt_sq))
            candidates_r = {1, max(1, int(math.floor(r_cont))), max(1, int(math.ceil(r_cont)))}
            # Also check neighbors around r_cont for integer ceiling effects.
            for delta_r in (-2, -1, 1, 2):
                cand = int(round(r_cont)) + delta_r
                if cand >= 1:
                    candidates_r.add(cand)
            best_cost = math.inf
            best_pair = (n_star, max(1, int(round(current_r))))
            for r_cand in sorted(candidates_r):
                req_nc = snr_star * (vc.sigma_mt_sq + vc.sigma_e_sq / r_cand) / vc.sigma_m_sq
                n_cand = max(1, int(math.ceil(req_nc - 1e-12)))
                c_val = float(n_cand * (target_cost_ratio + r_cand))
                if c_val < best_cost - 1e-12:
                    best_cost = c_val
                    best_pair = (n_cand, r_cand)
            opt_n, opt_r = best_pair
            opt_cost = best_cost

        rows.append(
            DStudyThreshold(
                target_g=g_star,
                target_snr=snr_star,
                n_star_at_current_r=n_star,
                r_star_at_current_n=r_star,
                achievable_by_replicates_only=achievable_r,
                asymptotic_g_at_current_n=asymp_g,
                phi_n_star_at_current_r=phi_n_star,
                optimal_n=opt_n,
                optimal_r=opt_r,
                optimal_cost=opt_cost,
            )
        )

    # Actionable recommendation based on primary threshold (0.90 if present, else max threshold).
    primary_g = 0.90 if 0.90 in thresholds else max(thresholds) if thresholds else 0.90
    if vc.sigma_m_sq <= 0.0:
        rec: DStudyRecommendation = "zero_method_variance"
    elif cur_g >= primary_g:
        rec = "already_met"
    elif vc.residual_confounded:
        rec = "unidentifiable_residual"
    elif marg_r is not None and marg_r > marg_t:
        rec = "add_replicates"
    else:
        rec = "add_targets"

    return DStudyReport(
        current_n=float(current_n),
        current_r=float(current_r),
        target_cost_ratio=float(target_cost_ratio),
        marginal_snr_per_target=marg_t,
        marginal_snr_per_replicate=marg_r,
        recommendation=rec,
        thresholds=tuple(rows),
    )


# ---------------------------------------------------------------------------
# Scale & explicit failure encoding (never drop failures/timeouts/zero-ESS)
# ---------------------------------------------------------------------------


def _is_failed_observation(obs: GTheoryObservation, metric: MetricKind) -> bool:
    if obs.status != "ok" or obs.value is None or not math.isfinite(obs.value):
        return True
    if metric in ("log10_ess_per_s", "log10_speedup"):
        if obs.value <= 0.0:
            return True
    if metric == "log10_speedup":
        if obs.baseline_status != "ok" or obs.baseline_value is None or not math.isfinite(obs.baseline_value):
            return True
        if obs.baseline_value <= 0.0:
            return True
    return False


def _encode_values_with_failures(
    observations: Sequence[GTheoryObservation],
    *,
    metric: MetricKind,
    failure_score: float = DEFAULT_OPEN_ENDED_CONFIG.failure_score,
    log_failure_penalty: float = 1.0,
) -> tuple[list[float], FailureSummary]:
    """Transform observations onto the target analysis scale while retaining every failure.

    - ``open_score`` / ``raw``: keeps existing scale; failures map to ``failure_score``.
    - ``log10_ess_per_s``: positive ok values map to ``log10(value)``; failures/timeouts/zero-ESS
      map to ``min_observed_log10 - log_failure_penalty`` (or ``-log_failure_penalty`` if no ok runs).
    - ``log10_speedup``: positive ok pairs map to ``log10(value / baseline_value)``; failures
      map to ``min_observed_log10 - log_failure_penalty``.
    """
    if log_failure_penalty <= 0.0 or not math.isfinite(log_failure_penalty):
        raise ValueError(f"log_failure_penalty must be positive finite, got {log_failure_penalty}")

    raw_ok_transformed: list[float | None] = []
    ok_vals: list[float] = []
    method_tot: dict[str, int] = {}
    method_fail: dict[str, int] = {}

    for obs in observations:
        method_tot[obs.method_id] = method_tot.get(obs.method_id, 0) + 1
        if _is_failed_observation(obs, metric):
            raw_ok_transformed.append(None)
            method_fail[obs.method_id] = method_fail.get(obs.method_id, 0) + 1
            continue
        assert obs.value is not None
        if metric in ("open_score", "raw"):
            t_val = float(obs.value)
        elif metric == "log10_ess_per_s":
            t_val = math.log10(float(obs.value))
        elif metric == "log10_speedup":
            assert obs.baseline_value is not None
            t_val = math.log10(float(obs.value) / float(obs.baseline_value))
        else:
            raise ValueError(f"unknown metric: {metric!r}")
        raw_ok_transformed.append(t_val)
        ok_vals.append(t_val)

    if metric in ("open_score", "raw"):
        fail_fill = float(failure_score)
        encoding_desc = f"{metric}_failure_score={fail_fill:.4g}"
    else:
        floor_base = min(ok_vals) if ok_vals else 0.0
        fail_fill = float(floor_base - log_failure_penalty)
        encoding_desc = f"{metric}_failure_floor={fail_fill:.4g}"

    encoded = [fail_fill if v is None else v for v in raw_ok_transformed]
    n_total = len(observations)
    n_ok = len(ok_vals)
    n_failed = n_total - n_ok
    per_method_rate = {
        m: float(method_fail.get(m, 0) / cnt) for m, cnt in method_tot.items()
    }
    summary = FailureSummary(
        n_total=n_total,
        n_ok=n_ok,
        n_failed=n_failed,
        failure_rate=(float(n_failed / n_total) if n_total > 0 else 0.0),
        failure_encoding=encoding_desc,
        per_method_failure_rate=per_method_rate,
    )
    return encoded, summary


# ---------------------------------------------------------------------------
# Top-k variance-collapse diagnostic (independent / split-sample + bootstrap)
# ---------------------------------------------------------------------------


def _subset_observations(
    method_ids: Sequence[str],
    target_ids: Sequence[str],
    seed_ids: Sequence[int | str],
    values: Sequence[float],
    *,
    keep_methods: set[str],
    keep_targets: set[str] | None = None,
    keep_seeds: set[str] | None = None,
) -> tuple[list[str], list[str], list[str], list[float]]:
    out_m: list[str] = []
    out_t: list[str] = []
    out_s: list[str] = []
    out_v: list[float] = []
    for m, t, s, v in zip(method_ids, target_ids, seed_ids, values):
        sm, st, ss = str(m), str(t), str(s)
        if sm not in keep_methods:
            continue
        if keep_targets is not None and st not in keep_targets:
            continue
        if keep_seeds is not None and ss not in keep_seeds:
            continue
        out_m.append(sm)
        out_t.append(st)
        out_s.append(ss)
        out_v.append(float(v))
    return out_m, out_t, out_s, out_v


def compute_top_k_diagnostic(
    method_ids: Sequence[str],
    target_ids: Sequence[str],
    seed_ids: Sequence[int | str],
    values: Sequence[float],
    *,
    k: int,
    seed_structure: SeedStructure = "none",
    cohort_methods: Sequence[str] | None = None,
    n_bootstrap: int = 100,
    bootstrap_seed: int = 0,
    target_weights: Mapping[str, float] | None = None,
) -> TopKDiagnostic | None:
    """Compute top-k variance-collapse diagnostic avoiding post-selection bias.

    Selection strategy:
      - If ``cohort_methods`` is explicitly supplied (e.g. selected on an independent
        split), evaluates those methods on all provided targets.
      - Otherwise, splits targets into a selection half and a disjoint evaluation half
        (or splits seeds when ``n_targets < 4`` and ``n_seeds >= 2``) so top-k selection
        never uses the same noisy scores used to estimate ``sigma_M^2``, ``G``, and ``SNR``.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    enc = _encode_design(method_ids, target_ids, seed_ids, values)
    if len(enc.methods) < k:
        return None

    rng = np.random.default_rng(bootstrap_seed)
    selection_mode: TopKSelectionMode
    eval_targets: set[str] | None = None
    eval_seeds: set[str] | None = None
    n_sel_units = 0

    if cohort_methods is not None:
        cohort = tuple(m for m in cohort_methods if m in set(enc.methods))
        if len(cohort) < 2:
            return None
        selection_mode = "external_cohort"
        n_eval_units = len(enc.targets)
    elif len(enc.targets) >= 4:
        # Split targets into disjoint selection and evaluation halves.
        perm_t = list(enc.targets)
        rng.shuffle(perm_t)
        n_sel = len(perm_t) // 2
        sel_t = set(perm_t[:n_sel])
        eval_targets = set(perm_t[n_sel:])
        n_sel_units = len(sel_t)
        n_eval_units = len(eval_targets)
        selection_mode = "split_targets"

        # Rank methods on selection targets only.
        sel_m, sel_t_list, sel_s, sel_v = _subset_observations(
            method_ids, target_ids, seed_ids, values, keep_methods=set(enc.methods), keep_targets=sel_t
        )
        sel_enc = _encode_design(sel_m, sel_t_list, sel_s, sel_v)
        _, sel_means, _, _ = _method_weight_matrix(sel_enc, target_weights=target_weights)
        ranked = sorted(sel_means.items(), key=lambda kv: (-kv[1], kv[0]))
        cohort = tuple(m for m, _ in ranked[:k])
    elif len(enc.seeds) >= 2:
        # Fallback when target count is small (<4): split seeds into selection/eval halves.
        perm_s = list(enc.seeds)
        rng.shuffle(perm_s)
        n_sel = len(perm_s) // 2
        sel_s_set = set(perm_s[:n_sel])
        eval_seeds = set(perm_s[n_sel:])
        n_sel_units = len(sel_s_set)
        n_eval_units = len(eval_seeds)
        selection_mode = "split_seeds"

        sel_m, sel_t_list, sel_s, sel_v = _subset_observations(
            method_ids, target_ids, seed_ids, values, keep_methods=set(enc.methods), keep_seeds=sel_s_set
        )
        sel_enc = _encode_design(sel_m, sel_t_list, sel_s, sel_v)
        _, sel_means, _, _ = _method_weight_matrix(sel_enc, target_weights=target_weights)
        ranked = sorted(sel_means.items(), key=lambda kv: (-kv[1], kv[0]))
        cohort = tuple(m for m, _ in ranked[:k])
    else:
        return None

    em, et, es, ev = _subset_observations(
        method_ids,
        target_ids,
        seed_ids,
        values,
        keep_methods=set(cohort),
        keep_targets=eval_targets,
        keep_seeds=eval_seeds,
    )
    if not ev:
        return None

    eval_enc = _encode_design(em, et, es, ev)
    vc = fit_crossed_reml(em, et, es, ev, seed_structure=seed_structure)
    _, _, g_val, phi_val, snr_val, _, _, _, _, contrasts = compute_unbalanced_reliability(
        eval_enc, vc, target_weights=target_weights
    )

    # Target-cluster bootstrap for uncertainty on (G, SNR, sigma_M^2).
    boot_g_ci: tuple[float, float] | None = None
    boot_snr_ci: tuple[float, float] | None = None
    boot_sm_ci: tuple[float, float] | None = None

    if n_bootstrap >= 10 and len(eval_enc.targets) >= 2:
        by_target: dict[str, list[tuple[str, str, float]]] = {}
        for m_v, t_v, s_v, y_v in zip(em, et, es, ev):
            by_target.setdefault(t_v, []).append((m_v, s_v, y_v))
        target_list = list(eval_enc.targets)
        n_t_eval = len(target_list)

        bg_vals: list[float] = []
        bsnr_vals: list[float] = []
        bsm_vals: list[float] = []
        for b_idx in range(n_bootstrap):
            sampled_idx = rng.integers(0, n_t_eval, size=n_t_eval)
            bm: list[str] = []
            bt: list[str] = []
            bs: list[str] = []
            by: list[float] = []
            for draw_pos, t_i in enumerate(sampled_idx):
                t_name = target_list[int(t_i)]
                # Give each resampled target cluster a distinct synthetic ID so targets stay distinct.
                synth_t = f"{t_name}__b{draw_pos}"
                for m_v, s_v, y_v in by_target[t_name]:
                    bm.append(m_v)
                    bt.append(synth_t)
                    bs.append(s_v)
                    by.append(y_v)
            b_enc = _encode_design(bm, bt, bs, by)
            b_vc = fit_crossed_reml(bm, bt, bs, by, seed_structure=seed_structure, _n_starts=1)
            _, _, bg, _, bsnr, _, _, _, _, _ = compute_unbalanced_reliability(b_enc, b_vc)
            bg_vals.append(bg)
            bsnr_vals.append(bsnr)
            bsm_vals.append(b_vc.sigma_m_sq)

        boot_g_ci = (float(np.quantile(bg_vals, 0.025)), float(np.quantile(bg_vals, 0.975)))
        boot_sm_ci = (float(np.quantile(bsm_vals, 0.025)), float(np.quantile(bsm_vals, 0.975)))
        finite_snr = [x for x in bsnr_vals if math.isfinite(x)]
        if len(finite_snr) == len(bsnr_vals):
            boot_snr_ci = (float(np.quantile(bsnr_vals, 0.025)), float(np.quantile(bsnr_vals, 0.975)))
        else:
            sorted_snr = sorted(bsnr_vals)
            lo_idx = max(0, int(math.floor(0.025 * (len(sorted_snr) - 1))))
            hi_idx = min(len(sorted_snr) - 1, int(math.ceil(0.975 * (len(sorted_snr) - 1))))
            boot_snr_ci = (float(sorted_snr[lo_idx]), float(sorted_snr[hi_idx]))

    low_power_note: str | None = None
    if vc.boundary_sigma_m_zero:
        upper_sm = f" (bootstrap 97.5% upper bound sigma_M^2 <= {boot_sm_ci[1]:.4g})" if boot_sm_ci else ""
        low_power_note = (
            "Boundary REML estimate sigma_M^2 = 0 indicates low discriminative power among "
            f"top-{len(cohort)} contenders{upper_sm}, not proof of equality."
        )

    return TopKDiagnostic(
        k=len(cohort),
        cohort_methods=cohort,
        selection_mode=selection_mode,
        n_selection_units=n_sel_units,
        n_eval_units=n_eval_units,
        variance_components=vc,
        g_coeff=g_val,
        phi_coeff=phi_val,
        snr=snr_val,
        bootstrap_g_ci=boot_g_ci,
        bootstrap_snr_ci=boot_snr_ci,
        bootstrap_sigma_m_sq_ci=boot_sm_ci,
        boundary_sigma_m_zero=vc.boundary_sigma_m_zero,
        low_power_note=low_power_note,
        paired_contrasts=contrasts,
    )


# ---------------------------------------------------------------------------
# High-level analysis API (single profile & multi-profile)
# ---------------------------------------------------------------------------


def analyze_g_theory(
    observations: Sequence[GTheoryObservation],
    *,
    metric: MetricKind = "open_score",
    seed_structure: SeedStructure = "none",
    failure_score: float = DEFAULT_OPEN_ENDED_CONFIG.failure_score,
    log_failure_penalty: float = 1.0,
    thresholds: Sequence[float] = DEFAULT_RELIABILITY_THRESHOLDS,
    target_cost_ratio: float = 1.0,
    target_weights: Mapping[str, float] | None = None,
    top_k_values: Sequence[int] = (),
    top_k_cohorts: Mapping[int, Sequence[str]] | None = None,
    n_bootstrap: int = 100,
    bootstrap_seed: int = 0,
) -> GTheoryReport:
    """Run full G-theory reliability, unbalanced contrast, D-study, and top-k analysis."""
    if not observations:
        raise ValueError("observations must be non-empty")

    profiles = {obs.profile for obs in observations}
    if len(profiles) > 1:
        labels = ", ".join(sorted(p.label for p in profiles))
        raise ValueError(
            f"observations span multiple (arena, hardware_profile, split) profiles ({labels}); "
            "use analyze_by_profile() so profiles are never pooled"
        )
    profile = next(iter(profiles))

    encoded_vals, fail_summary = _encode_values_with_failures(
        observations,
        metric=metric,
        failure_score=failure_score,
        log_failure_penalty=log_failure_penalty,
    )
    m_ids = [obs.method_id for obs in observations]
    t_ids = [obs.target_id for obs in observations]
    s_ids = [obs.seed_id for obs in observations]

    enc = _encode_design(m_ids, t_ids, s_ids, encoded_vals)
    vc = fit_crossed_reml(m_ids, t_ids, s_ids, encoded_vals, seed_structure=seed_structure)
    (
        sigma_delta_sq,
        sigma_delta_abs_sq,
        g_coeff,
        phi_coeff,
        snr,
        snr_phi,
        method_means,
        eff_n,
        eff_r,
        contrasts,
    ) = compute_unbalanced_reliability(enc, vc, target_weights=target_weights)

    bal_delta, bal_delta_abs = _balanced_error_variances(vc, max(eff_n, 1e-12), max(eff_r, 1e-12))
    bal_g, _ = _ratio_reliability(vc.sigma_m_sq, bal_delta)
    bal_phi, _ = _ratio_reliability(vc.sigma_m_sq, bal_delta_abs)

    d_study = compute_d_study(
        vc,
        current_n=max(eff_n, 1.0),
        current_r=max(eff_r, 1.0),
        thresholds=thresholds,
        target_cost_ratio=target_cost_ratio,
    )

    top_k_reports: list[TopKDiagnostic] = []
    for k_val in top_k_values:
        ext_cohort = top_k_cohorts.get(k_val) if top_k_cohorts else None
        tk = compute_top_k_diagnostic(
            m_ids,
            t_ids,
            s_ids,
            encoded_vals,
            k=int(k_val),
            seed_structure=seed_structure,
            cohort_methods=ext_cohort,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed + int(k_val),
            target_weights=target_weights,
        )
        if tk is not None:
            top_k_reports.append(tk)

    return GTheoryReport(
        profile=profile,
        metric=metric,
        n_observations=len(observations),
        n_methods=len(enc.methods),
        n_targets=len(enc.targets),
        n_seeds_max=enc.max_reps,
        is_balanced=enc.is_balanced,
        effective_n=eff_n,
        effective_r=eff_r,
        variance_components=vc,
        sigma_delta_sq=sigma_delta_sq,
        sigma_delta_abs_sq=sigma_delta_abs_sq,
        g_coeff=g_coeff,
        phi_coeff=phi_coeff,
        snr=snr,
        snr_phi=snr_phi,
        balanced_g_coeff=bal_g,
        balanced_phi_coeff=bal_phi,
        method_means=method_means,
        pairwise_contrasts=contrasts,
        failures=fail_summary,
        d_study=d_study,
        top_k=tuple(top_k_reports),
    )


def analyze_by_profile(
    observations: Sequence[GTheoryObservation],
    *,
    metric: MetricKind = "open_score",
    seed_structure: SeedStructure = "none",
    failure_score: float = DEFAULT_OPEN_ENDED_CONFIG.failure_score,
    log_failure_penalty: float = 1.0,
    thresholds: Sequence[float] = DEFAULT_RELIABILITY_THRESHOLDS,
    target_cost_ratio: float = 1.0,
    top_k_values: Sequence[int] = (),
    n_bootstrap: int = 100,
    bootstrap_seed: int = 0,
) -> dict[ProfileKey, GTheoryReport]:
    """Stratify observations by ``(arena, hardware_profile, split)`` and fit each profile."""
    grouped: dict[ProfileKey, list[GTheoryObservation]] = {}
    for obs in observations:
        grouped.setdefault(obs.profile, []).append(obs)

    reports: dict[ProfileKey, GTheoryReport] = {}
    for key in sorted(grouped, key=lambda p: (p.arena, p.hardware_profile, p.split)):
        reports[key] = analyze_g_theory(
            grouped[key],
            metric=metric,
            seed_structure=seed_structure,
            failure_score=failure_score,
            log_failure_penalty=log_failure_penalty,
            thresholds=thresholds,
            target_cost_ratio=target_cost_ratio,
            top_k_values=top_k_values,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
        )
    return reports


# ---------------------------------------------------------------------------
# Adapters for APIN data formats (OpenEndedBenchmarkSummary & apin.run.v1)
# ---------------------------------------------------------------------------


def _canonical_method_name(raw: str) -> str:
    if raw.startswith("numenomics_whitebox:"):
        return "numenomics_whitebox"
    if raw.startswith("numenomics_blackbox:"):
        return "numenomics_blackbox"
    if raw.startswith("numenomics:"):
        return "numenomics"
    return raw


def observations_from_open_ended(
    summary: OpenEndedBenchmarkSummary,
    *,
    arena: str = "posterior",
    hardware_profile: str = "cpu-1",
    split: str = "frontier",
    use_warm: bool = False,
) -> list[GTheoryObservation]:
    """Convert an ``OpenEndedBenchmarkSummary`` into ``GTheoryObservation`` rows."""
    obs: list[GTheoryObservation] = []
    for rs in summary.run_scores:
        val = rs.warm_open_score if (use_warm and rs.warm_open_score is not None) else rs.open_score
        obs.append(
            GTheoryObservation(
                method_id=rs.method_id,
                target_id=rs.case_id,
                seed_id=rs.run_id,
                value=val,
                status=rs.status if rs.cert_valid is not False else "invalid",
                arena=arena,
                hardware_profile=hardware_profile,
                split=split,
            )
        )
    return obs


def observations_from_apin_run_v1(
    doc: Mapping[str, Any],
    *,
    metric: MetricKind = "open_score",
    arena: str | None = None,
    baseline_method: str | None = None,
    canonicalize_methods: bool = True,
) -> list[GTheoryObservation]:
    """Extract run-level observations from a v0.8.0+ ``apin.run.v1`` JSON document.

    Retains every scheduled cell including crashes, timeouts, and zero-ESS runs.
    """
    schema = doc.get("schema")
    if schema != "apin.run.v1":
        raise ValueError(f"expected schema='apin.run.v1', got {schema!r}")

    case_ids = list(doc.get("case_ids") or ())
    raw_methods = list(doc.get("methods") or ())
    if not case_ids or not raw_methods:
        return []

    hw = str(doc.get("hardware_profile") or "unknown")
    split = str(doc.get("split") or "unknown")
    arena_name = str(arena or doc.get("arena") or "posterior")
    per_case = doc.get("per_case") or {}
    cols = list(doc.get("cells_columns") or ())
    rows = list(doc.get("cells") or ())
    if not cols or not rows:
        return []

    col_idx = {name: i for i, name in enumerate(cols)}
    n_cases = len(case_ids)
    n_methods = len(raw_methods)

    # Decode cells into (case_id, raw_method, seed) -> cell dict.
    decoded: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        if len(row) != len(cols):
            continue
        if "quarantined" in col_idx and row[col_idx["quarantined"]]:
            continue
        cid_str = str(row[col_idx["cell_id"]])
        match = _CELL_ID_RE.fullmatch(cid_str)
        if not match:
            raise ValueError(f"malformed cell_id {cid_str!r}")
        block, mi = int(match.group(1)), int(match.group(2))
        seed = block // n_cases
        ci = block % n_cases
        if ci >= n_cases or mi >= n_methods:
            raise ValueError(f"cell_id {cid_str!r} outside plan bounds")
        decoded[(case_ids[ci], raw_methods[mi], seed)] = {
            "status": str(row[col_idx["status"]]),
            "wall_s": row[col_idx["wall_s"]],
            "n_rel": row[col_idx["n_rel"]],
            "evals": row[col_idx["evals"]],
        }

    # Resolve baseline method for log10_speedup.
    resolved_names = [_canonical_method_name(m) if canonicalize_methods else m for m in raw_methods]
    base_raw: str | None = None
    if metric == "log10_speedup":
        if baseline_method is None:
            raise ValueError("baseline_method is required when metric='log10_speedup'")
        for rm, cm in zip(raw_methods, resolved_names):
            if rm == baseline_method or cm == baseline_method:
                base_raw = rm
                break
        if base_raw is None:
            raise ValueError(f"baseline_method {baseline_method!r} not found in document methods")

    def _seed_metric_value(case_id: str, raw_m: str, seed: int) -> tuple[float | None, str]:
        cell = decoded[(case_id, raw_m, seed)]
        status = cell["status"]
        agg = (per_case.get(case_id) or {}).get(raw_m) or {}
        if metric == "open_score":
            seed_bess_list = agg.get("seed_bias_ess")
            seed_bess = (
                seed_bess_list[seed]
                if isinstance(seed_bess_list, list) and seed < len(seed_bess_list)
                else None
            )
            if status != "ok" or seed_bess is None:
                return None, status
            wall_s = cell["wall_s"]
            if wall_s is None or not math.isfinite(float(wall_s)):
                return None, status
            sc = compute_open_score(
                wall_seconds=float(wall_s),
                bias_ess=float(seed_bess),
                status="ok",
            )
            return sc, "ok"
        if metric in ("log10_ess_per_s", "log10_speedup"):
            seed_ess_list = agg.get("seed_ess_bulk_per_s")
            val = (
                seed_ess_list[seed]
                if isinstance(seed_ess_list, list) and seed < len(seed_ess_list)
                else None
            )
            if status != "ok" or val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
                return None, status
            return float(val), "ok"
        # raw: default to per-seed wall_s
        wall_s = cell["wall_s"]
        if status != "ok" or wall_s is None or not math.isfinite(float(wall_s)):
            return None, status
        return float(wall_s), "ok"

    observations: list[GTheoryObservation] = []
    for (case_id, raw_m, seed) in sorted(decoded):
        method_label = _canonical_method_name(raw_m) if canonicalize_methods else raw_m
        val, st = _seed_metric_value(case_id, raw_m, seed)
        base_val: float | None = None
        base_st = "ok"
        if metric == "log10_speedup" and base_raw is not None:
            if (case_id, base_raw, seed) in decoded:
                base_val, base_st = _seed_metric_value(case_id, base_raw, seed)
            else:
                base_val, base_st = None, "missing"
        observations.append(
            GTheoryObservation(
                method_id=method_label,
                target_id=case_id,
                seed_id=seed,
                value=val,
                status=st,
                arena=arena_name,
                hardware_profile=hw,
                split=split,
                baseline_value=base_val,
                baseline_status=base_st,
            )
        )
    return observations


def load_apin_run_v1_files(
    paths: Sequence[Path],
    *,
    metric: MetricKind = "open_score",
    arena: str | None = None,
    baseline_method: str | None = None,
    canonicalize_methods: bool = True,
) -> list[GTheoryObservation]:
    """Load one or more ``apin.run.v1`` JSON files (or directories of them)."""
    resolved_files: list[Path] = []
    for p in paths:
        if p.is_dir():
            resolved_files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            resolved_files.append(p)
        else:
            raise FileNotFoundError(f"path not found: {p}")

    out: list[GTheoryObservation] = []
    for fp in resolved_files:
        doc = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != "apin.run.v1":
            continue
        out.extend(
            observations_from_apin_run_v1(
                doc,
                metric=metric,
                arena=arena,
                baseline_method=baseline_method,
                canonicalize_methods=canonicalize_methods,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Human-readable formatting
# ---------------------------------------------------------------------------


def format_g_theory_report(reports: Sequence[GTheoryReport]) -> str:
    """Format one or more ``GTheoryReport`` objects into a concise diagnostic table."""
    lines: list[str] = []
    for rep in reports:
        vc = rep.variance_components
        snr_s = "inf" if math.isinf(rep.snr) else f"{rep.snr:.2f}"
        t90 = next((t for t in rep.d_study.thresholds if abs(t.target_g - 0.90) < 1e-6), None)
        if t90 is None and rep.d_study.thresholds:
            t90 = rep.d_study.thresholds[-1]
        n90_s = str(t90.n_star_at_current_r) if (t90 and t90.n_star_at_current_r is not None) else "n/a"
        r90_s = str(t90.r_star_at_current_n) if (t90 and t90.r_star_at_current_n is not None) else "unachievable"
        lines.append(
            f"[{rep.profile.label}] metric={rep.metric}  "
            f"M={rep.n_methods} T={rep.n_targets} (eff_n={rep.effective_n:.1f}, eff_r={rep.effective_r:.1f}, "
            f"{'balanced' if rep.is_balanced else 'unbalanced'})"
        )
        lines.append(
            f"  G={rep.g_coeff:.4f}  Phi={rep.phi_coeff:.4f}  SNR={snr_s}  "
            f"sigma_M^2={vc.sigma_m_sq:.4g}  sigma_T^2={vc.sigma_t_sq:.4g}  "
            f"sigma_MT^2={vc.sigma_mt_sq:.4g}  sigma_TS^2={vc.sigma_ts_sq:.4g}  sigma_e^2={vc.sigma_e_sq:.4g}"
        )
        lines.append(
            f"  Failures: {rep.failures.n_failed}/{rep.failures.n_total} ({100.0 * rep.failures.failure_rate:.1f}%, "
            f"{rep.failures.failure_encoding})"
        )
        mr_s = "n/a" if rep.d_study.marginal_snr_per_replicate is None else f"{rep.d_study.marginal_snr_per_replicate:.3f}"
        lines.append(
            f"  D-study (G>=0.90): n*(r={rep.effective_r:.0f})={n90_s}  r*(n={rep.effective_n:.0f})={r90_s}  "
            f"dSNR/dT={rep.d_study.marginal_snr_per_target:.3f}  dSNR/dR={mr_s}  "
            f"rec={rep.d_study.recommendation}"
        )
        for tk in rep.top_k:
            tk_snr = "inf" if math.isinf(tk.snr) else f"{tk.snr:.2f}"
            ci_s = (
                f" 95%CI=[{tk.bootstrap_g_ci[0]:.3f}, {tk.bootstrap_g_ci[1]:.3f}]"
                if tk.bootstrap_g_ci is not None
                else ""
            )
            lines.append(
                f"  Top-{tk.k} ({tk.selection_mode}, {', '.join(tk.cohort_methods)}): "
                f"G={tk.g_coeff:.4f}{ci_s}  SNR={tk_snr}  sigma_M^2={tk.variance_components.sigma_m_sq:.4g}"
            )
            if tk.low_power_note:
                lines.append(f"    note: {tk.low_power_note}")
    return "\n".join(lines)


__all__ = [
    "ContrastSummary",
    "DEFAULT_RELIABILITY_THRESHOLDS",
    "DStudyRecommendation",
    "DStudyReport",
    "DStudyThreshold",
    "FailureSummary",
    "GTheoryObservation",
    "GTheoryReport",
    "MetricKind",
    "ProfileKey",
    "SeedStructure",
    "TopKDiagnostic",
    "TopKSelectionMode",
    "VarianceComponents",
    "analyze_by_profile",
    "analyze_g_theory",
    "compute_d_study",
    "compute_top_k_diagnostic",
    "compute_unbalanced_reliability",
    "fit_crossed_reml",
    "format_g_theory_report",
    "load_apin_run_v1_files",
    "observations_from_apin_run_v1",
    "observations_from_open_ended",
]
