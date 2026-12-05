"""Generative-family Simulation-Based Calibration (SBC) validation for apin v3.

Per V3_SPEC Section 3.3.3:
- SBC runs as **generative-family validation** on fresh draws (theta*, y*) from actual
  generative models—explicitly separated from single-dataset pass gates, and never
  using invalid row-bootstraps on time-series or hierarchical models.
- Reuses the 5 generative families and Modrak data-dependent test quantities (`log_lik`,
  `log_joint`, plus parameter summaries) from `harness.v2_sbc`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.stats import kstest, norm

from harness.v2_sbc import (
    DATA_DEPENDENT,
    FAMILIES,
    MAX_RANK_DRAWS,
    MIN_KISH_ESS,
    QUANTITIES,
    SBC_ALPHA,
    SBCTargetInstance,
)

from .metrics import normalize_weights

SolverFn = Callable[
    [SBCTargetInstance, np.random.Generator],
    tuple[np.ndarray, np.ndarray | None],
]


@dataclass(frozen=True)
class SBCQuantityResult:
    family: str
    quantity: str
    is_data_dependent: bool
    n_datasets: int
    ks_stat: float
    ks_p: float
    z_stat: float
    z_p: float
    ks_p_holm: float
    z_p_holm: float
    passed: bool


@dataclass(frozen=True)
class SBCValidationReport:
    """Generative-family SBC validation report (separate from single-dataset S(b, r))."""

    method_id: str
    alpha: float
    families: tuple[str, ...]
    datasets_per_family: int
    n_failed_datasets: int
    results: tuple[SBCQuantityResult, ...]
    passed: bool
    is_generative_validation: bool = True
    notes: str = "Fresh (theta*, y*) generative draws; Modrak log_lik/log_joint + parameter summaries; Holm-adjusted."
    failures: tuple[str, ...] = field(default_factory=tuple)


def _rank_draws(
    draws: np.ndarray,
    log_weights: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Thin unweighted draws or SIR-resample weighted draws to <= MAX_RANK_DRAWS."""
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not np.all(np.isfinite(x)):
        raise ValueError("draws must be a finite 2D array with >= 2 rows")
    n = x.shape[0]
    if log_weights is None:
        if n <= MAX_RANK_DRAWS:
            return x
        idx = np.linspace(0, n - 1, MAX_RANK_DRAWS, dtype=int)
        return x[idx]

    w = normalize_weights(n, log_weights)
    # Merge identical rows before computing Kish ESS (invariant to particle splitting).
    _, inv = np.unique(x, axis=0, return_inverse=True)
    merged_w = np.bincount(inv, weights=w)
    kish_ess = 1.0 / float(np.sum(merged_w * merged_w))
    if kish_ess < MIN_KISH_ESS:
        raise ValueError(f"collapsed importance weights: Kish ESS={kish_ess:.2f} < {MIN_KISH_ESS}")
    m = min(MAX_RANK_DRAWS, max(int(MIN_KISH_ESS), int(math.floor(kish_ess))))
    perm = rng.permutation(n)
    x_perm = x[perm]
    w_perm = w[perm]
    u = (rng.random() + np.arange(m)) / m
    cdf = np.cumsum(w_perm)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u)
    return x_perm[idx]


def _randomized_uniform_rank(q_draws: np.ndarray, q_true: float, rng: np.random.Generator) -> float:
    m = len(q_draws)
    below = int(np.sum(q_draws < q_true))
    ties = int(np.sum(q_draws == q_true))
    r = below + (int(rng.integers(0, ties + 1)) if ties > 0 else 0)
    return (r + float(rng.random())) / (m + 1.0)


def _holm_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(v) for v in adj]


def run_generative_sbc(
    method_id: str,
    solver: SolverFn,
    *,
    families: Sequence[str] | None = None,
    datasets_per_family: int = 12,
    alpha: float = SBC_ALPHA,
    seed: int = 202604,
) -> SBCValidationReport:
    """Run fresh-data generative SBC validation across selected generative families."""
    family_map = dict(FAMILIES)
    chosen = tuple(families) if families is not None else tuple(family_map.keys())
    unknown = [f for f in chosen if f not in family_map]
    if unknown:
        raise ValueError(f"unknown SBC families: {unknown}; valid: {sorted(family_map)}")
    if datasets_per_family < 4:
        raise ValueError("datasets_per_family must be >= 4")

    data_rng = np.random.default_rng(seed)
    rank_rng = np.random.default_rng(seed + 1_000_003)

    ranks: dict[tuple[str, str], list[float]] = {
        (fam, q): [] for fam in chosen for q in QUANTITIES
    }
    failures: list[str] = []

    for fam in chosen:
        cls = family_map[fam]
        for k in range(datasets_per_family):
            target = cls(data_rng, f"{fam}_{k}")
            solver_rng = np.random.default_rng(int(data_rng.integers(0, 2**32 - 1)))
            try:
                draws, lw = solver(target, solver_rng)
                thinned = _rank_draws(draws, lw, rank_rng)
                q_draws = target.quantities(thinned)
                q_true = target.quantities(target.theta_true[None, :])
                for qname in QUANTITIES:
                    u = _randomized_uniform_rank(q_draws[qname], float(q_true[qname][0]), rank_rng)
                    ranks[(fam, qname)].append(u)
            except Exception as exc:
                failures.append(f"{fam}[{k}]: {type(exc).__name__}: {exc}")

    # Compute KS + rank-mean z-test per (family, quantity), then Holm-adjust all p-values together
    raw_entries: list[tuple[str, str, int, float, float, float, float]] = []
    all_pvals: list[float] = []
    for fam in chosen:
        for qname in QUANTITIES:
            us = np.asarray(ranks[(fam, qname)], dtype=np.float64)
            n = len(us)
            if n < 2:
                ks_stat, ks_p, z_stat, z_p = 1.0, 0.0, math.inf, 0.0
            else:
                ks_res = kstest(us, "uniform")
                ks_stat = float(ks_res.statistic)
                ks_p = float(ks_res.pvalue)
                # Under Uniform(0,1), mean=0.5, var=1/12
                z_stat = float((np.mean(us) - 0.5) / math.sqrt((1.0 / 12.0) / n))
                z_p = float(2.0 * norm.sf(abs(z_stat)))
            raw_entries.append((fam, qname, n, ks_stat, ks_p, z_stat, z_p))
            all_pvals.extend([ks_p, z_p])

    holm_pvals = _holm_adjust(all_pvals)
    results: list[SBCQuantityResult] = []
    for i, (fam, qname, n, ks_stat, ks_p, z_stat, z_p) in enumerate(raw_entries):
        ks_h = holm_pvals[2 * i]
        z_h = holm_pvals[2 * i + 1]
        passed_q = (ks_h >= alpha) and (z_h >= alpha) and (n == datasets_per_family)
        results.append(
            SBCQuantityResult(
                family=fam,
                quantity=qname,
                is_data_dependent=(qname in DATA_DEPENDENT),
                n_datasets=n,
                ks_stat=ks_stat,
                ks_p=ks_p,
                z_stat=z_stat,
                z_p=z_p,
                ks_p_holm=ks_h,
                z_p_holm=z_h,
                passed=passed_q,
            )
        )

    all_passed = (len(failures) == 0) and all(r.passed for r in results)
    return SBCValidationReport(
        method_id=method_id,
        alpha=alpha,
        families=chosen,
        datasets_per_family=datasets_per_family,
        n_failed_datasets=len(failures),
        results=tuple(results),
        passed=all_passed,
        failures=tuple(failures),
    )


__all__ = [
    "DATA_DEPENDENT",
    "QUANTITIES",
    "SBCQuantityResult",
    "SBCValidationReport",
    "run_generative_sbc",
]
