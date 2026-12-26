"""Per-run reliability scorer S(b, r) with reference-resolution exclusions and paired uncertainty.

Implements V3_SPEC Section 3.1:
  S(b, r) = sum_m w_m * P(one independent run on case m completes within budget b and meets rung r)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contracts import (
    DEFAULT_BUDGETS,
    DEFAULT_RUNGS,
    BudgetSpec,
    CaseRungExclusion,
    RungSpec,
    RunSubmission,
    TaskContract,
)
from .diagnostics import (
    compute_bulk_tail_ess,
    compute_hurwitz_psis_diagnostics,
    rank_normalized_split_rhat,
)
from .metrics import CoordinateRef, FunctionalErrors, GeometryQuery, evaluate_functionals, normalize_weights, weighted_cdf
from .mmd import MMDCalibration
from .stationarity import StationarityReport
from .open_ended import (
    DEFAULT_OPEN_ENDED_CONFIG,
    OpenEndedBenchmarkSummary,
    OpenEndedConfig,
    OpenEndedRunScore,
    aggregate_open_ended,
    score_open_ended_run,
    wilson_ci,
)


# Signed offsets from the scoring reference, in the same units as FunctionalErrors.
ReferenceHalves = tuple[Mapping[str, float], Mapping[str, float]]


@dataclass(frozen=True)
class CaseSpec:
    """Benchmark case definition for the v3 referee."""

    case_id: str
    contract: TaskContract
    weight: float
    coord_refs: tuple[CoordinateRef, ...]
    queries: tuple[GeometryQuery, ...] = ()
    mmd_calibration: MMDCalibration | None = None
    require_stationarity: bool = False
    require_reversibility: bool = False
    ref_corr: np.ndarray | None = None
    corr_mcse: float = 0.0
    ref_halves: ReferenceHalves | None = None
    block_spec: Callable[[int], CaseSpec] | None = None

    def for_run(self, run_id: int) -> CaseSpec:
        return self.block_spec(run_id) if self.block_spec and run_id else self

    def __post_init__(self) -> None:
        if self.weight <= 0 or not math.isfinite(self.weight):
            raise ValueError(f"case weight must be positive finite, got {self.weight}")


@dataclass(frozen=True)
class EvaluatedRun:
    """Per-run evaluation record for one independent RunSubmission."""

    case_id: str
    method_id: str
    run_id: int
    status: str
    wall_seconds: float
    functionals: FunctionalErrors | None
    mmd: float | None
    mmd_gated: bool
    mmd_threshold: float | None
    passes: dict[tuple[str, str], bool]
    mmd_replicates: tuple[float, ...] = ()
    error: str | None = None
    warm_wall_seconds: float | None = None
    n_grad: int | None = None
    psis_k_hat: float | None = None
    psis_exceeds_k_star: bool | None = None
    min_ess_bulk: float | None = None
    min_ess_tail: float | None = None
    max_split_rhat: float | None = None
    split_rhat_status: str | None = None
    split_cdf_errors: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ContinuousErrorSummary:
    """Continuous per-run error distribution summary for one (method, case)."""

    n_runs: int
    n_ok: int
    median_wall_s: float
    p90_wall_s: float
    median_mean_err: float
    p90_mean_err: float
    median_spread_err: float
    p90_spread_err: float
    median_tail_err: float
    p90_tail_err: float
    median_query_err: float
    p90_query_err: float
    median_mmd: float | None
    p90_mmd: float | None
    median_cov_err: float = 0.0
    p90_cov_err: float = 0.0
    bias_ess: float | None = None
    worst_mse_functional: str | None = None
    debiased_bias_ess: float | None = None
    debiased_worst_risk: float | None = None
    functional_risk: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PairedCell:
    """Paired difference S_A(b, r) - S_B(b, r) with run-level and shared-reference uncertainty."""

    budget: str
    rung: str
    score_a: float
    score_b: float
    delta: float
    run_se: float
    ref_se: float
    total_se: float
    open_score_diff: dict[str, Any] | None = None
    log10_bias_ess_diff: dict[str, Any] | None = None
    risk_diff: dict[str, Any] | None = None
    mcnemar_p: float | None = None


@dataclass(frozen=True)
class ScorecardReport:
    """Complete budget x rung scorecard, exclusions, continuous summaries, and rankings."""

    methods: tuple[str, ...]
    cases: tuple[CaseSpec, ...]
    budgets: tuple[BudgetSpec, ...]
    rungs: tuple[RungSpec, ...]
    eligible_cases_by_rung: dict[str, tuple[str, ...]]
    exclusions: tuple[CaseRungExclusion, ...]
    evaluated_runs: tuple[EvaluatedRun, ...]
    # (method_id, budget_name, rung_name) -> S(b, r) or None if no eligible cases
    scores: dict[tuple[str, str, str], float | None]
    # (method_id, case_id, budget_name, rung_name) -> pass rate in [0, 1]
    case_pass_rates: dict[tuple[str, str, str, str], float]
    # (method_id, rung_name) -> budget-weighted average S(b, r) or None
    weighted_avg_by_rung: dict[tuple[str, str], float | None]
    # rung_name -> ordered list of (method_id, weighted_avg)
    rankings_by_rung: dict[str, tuple[tuple[str, float], ...]]
    # (method_id, case_id) -> continuous error summary
    error_summaries: dict[tuple[str, str], ContinuousErrorSummary]
    # case_id -> verifier-owned replicate denominator when enforced
    expected_replicates_by_case: dict[str, int] = field(default_factory=dict)
    # Non-saturating unbounded open-ended scoring summary (accuracy + speed bits)
    open_ended: OpenEndedBenchmarkSummary | None = None
    # (method_id, case_id, budget_name, rung_name) -> (wilson_low, wilson_high) 95% CI
    case_pass_ci: dict[tuple[str, str, str, str], tuple[float, float]] = field(default_factory=dict)
    # Cross-replicate effective accuracy `bias_ess = 1 / max_f mse_f` per (method, case) & per method
    case_bias_ess: dict[tuple[str, str], float] = field(default_factory=dict)
    method_bias_ess: dict[str, float] = field(default_factory=dict)

    @property
    def geomean_debiased_bias_ess(self) -> dict[str, float]:
        result = {}
        for m in self.methods:
            values = [self.error_summaries[m, c.case_id].debiased_bias_ess for c in self.cases]
            if values and all(v is not None and v > 0 for v in values):
                result[m] = math.exp(sum(math.log(v) for v in values) / len(values))
        return result

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe continuous scores. Never serialize reference samples or callables."""
        return {
            "open_score": self.open_ended.method_open_score if self.open_ended else {},
            "geomean_debiased_bias_ess": self.geomean_debiased_bias_ess,
            "cases": [
                {"case_id": cid, "method": m,
                 "bias_ess": x.bias_ess if x.bias_ess is not None and math.isfinite(x.bias_ess) else None,
                 "debiased_bias_ess": x.debiased_bias_ess, "debiased_worst_risk": x.debiased_worst_risk,
                 "functional_risk": x.functional_risk}
                for (m, cid), x in self.error_summaries.items()
            ],
        }


def check_case_rung_eligibility(case: CaseSpec, rung: RungSpec) -> CaseRungExclusion | None:
    """Return a CaseRungExclusion if the case's reference cannot resolve `rung`, else None."""
    ratio = rung.min_ref_resolution_ratio
    max_mean_mcse = max((c.mean_mcse for c in case.coord_refs), default=0.0)
    max_spread_mcse = max((c.spread_mcse for c in case.coord_refs), default=0.0)
    max_tail_mcse = max((c.tail_mcse for c in case.coord_refs), default=0.0)
    max_query_mcse = max((q.mcse for q in case.queries), default=0.0)

    checks = [
        ("mean_mcse", max_mean_mcse, rung.max_mean_err),
        ("spread_mcse", max_spread_mcse, rung.max_spread_err),
        ("tail_mcse", max_tail_mcse, rung.max_tail_err),
        ("query_mcse", max_query_mcse, rung.max_query_err),
    ]
    if case.contract.earns_joint_score and case.ref_corr is not None and rung.max_cov_err is not None:
        checks.append(("corr_mcse", case.corr_mcse, rung.max_cov_err))
    mmd_cal = case.mmd_calibration
    if case.contract.earns_joint_score and rung.use_mmd_gate and mmd_cal is not None and mmd_cal.status == "active":
        mmd_limit = rung.max_mmd if rung.max_mmd is not None else mmd_cal.threshold
        checks.append(("mmd_mcse", mmd_cal.mmd_mcse, mmd_limit))
    failed: dict[str, float] = {}
    reasons: list[str] = []
    for label, mcse, tol in checks:
        if mcse * ratio > tol:
            failed[label] = mcse
            failed[f"{label}_limit"] = tol / ratio
            reasons.append(f"{label}={mcse:.4g} > tol/{ratio:g}={tol / ratio:.4g}")

    if reasons:
        return CaseRungExclusion(
            case_id=case.case_id,
            rung=rung.name,
            reason="reference MCSE cannot resolve rung: " + "; ".join(reasons),
            details=failed,
        )
    return None


def _run_meets_rung(
    functionals: FunctionalErrors,
    mmd: float | None,
    mmd_cal: MMDCalibration | None,
    earns_joint: bool,
    rung: RungSpec,
) -> bool:
    if functionals.max_mean_err > rung.max_mean_err:
        return False
    if functionals.max_spread_err > rung.max_spread_err:
        return False
    if functionals.max_tail_err > rung.max_tail_err:
        return False
    if functionals.max_query_err > rung.max_query_err:
        return False
    if earns_joint and rung.max_cov_err is not None and functionals.max_cov_err > rung.max_cov_err:
        return False
    if earns_joint and rung.use_mmd_gate and mmd_cal is not None and mmd_cal.status == "active":
        mmd_limit = rung.max_mmd if rung.max_mmd is not None else mmd_cal.threshold
        if mmd is None or not math.isfinite(mmd) or mmd > mmd_limit:
            return False
    return True


def evaluate_run(
    case: CaseSpec,
    submission: RunSubmission,
    budgets: Sequence[BudgetSpec],
    rungs: Sequence[RungSpec],
    *,
    verifier_stationarity_report: StationarityReport | None = None,
) -> EvaluatedRun:
    """Evaluate a single independent run on its own against all (budget, rung) pairs."""
    case = case.for_run(submission.run_id)
    all_fail = {(b.name, r.name): False for b in budgets for r in rungs}
    mmd_cal = case.mmd_calibration
    mmd_gated = bool(case.contract.earns_joint_score and mmd_cal is not None and mmd_cal.status == "active")
    mmd_threshold = mmd_cal.threshold if mmd_cal is not None else None

    if submission.status != "ok" or not math.isfinite(submission.wall_seconds) or submission.wall_seconds < 0.0:
        return EvaluatedRun(
            case_id=case.case_id,
            method_id=submission.method_id,
            run_id=submission.run_id,
            status=submission.status,
            wall_seconds=submission.wall_seconds,
            functionals=None,
            mmd=None,
            mmd_gated=mmd_gated,
            mmd_threshold=mmd_threshold,
            passes=all_fail,
            error=submission.error or f"run status={submission.status}",
        )

    # Exact-start stationarity & reversibility gate enforcement (Paper 02):
    # - When a case requires stationarity/reversibility, ONLY accept a verifier-owned
    #   `verifier_stationarity_report` (never trust caller-supplied submission attributes).
    # - Any stationarity report must be a genuine verifier-generated `StationarityReport`
    #   bound to `case.case_id`.
    if case.require_stationarity or case.require_reversibility:
        st_rep: object = verifier_stationarity_report
        if st_rep is None:
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=mmd_gated,
                mmd_threshold=mmd_threshold,
                passes=all_fail,
                warm_wall_seconds=submission.warm_wall_seconds,
                error="missing required verifier stationarity/reversibility report",
            )
    else:
        st_rep = verifier_stationarity_report if verifier_stationarity_report is not None else submission.stationarity_report

    if st_rep is not None:
        if not isinstance(st_rep, StationarityReport) or not st_rep.verifier_generated:
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=mmd_gated,
                mmd_threshold=mmd_threshold,
                passes=all_fail,
                warm_wall_seconds=submission.warm_wall_seconds,
                error="untrusted or malformed stationarity report (must be verifier-generated StationarityReport)",
            )
        if st_rep.case_id != case.case_id:
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=mmd_gated,
                mmd_threshold=mmd_threshold,
                passes=all_fail,
                warm_wall_seconds=submission.warm_wall_seconds,
                error=f"stationarity report case_id mismatch: {st_rep.case_id!r} != {case.case_id!r}",
            )
        if not st_rep.passed or (case.require_reversibility and st_rep.reversibility_passed is not True):
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=mmd_gated,
                mmd_threshold=mmd_threshold,
                passes=all_fail,
                warm_wall_seconds=submission.warm_wall_seconds,
                error=(
                    f"failed exact-start stationarity/reversibility gate "
                    f"(p={st_rep.p_value:.4g}, rev_passed={st_rep.reversibility_passed})"
                ),
            )

    if case.contract.output == "queries":
        # Direct query output: competes on declared queries only, never earns a joint score.
        if not submission.queries:
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=False,
                mmd_threshold=None,
                passes=all_fail,
                error="missing queries dict",
            )
        q_signed: dict[str, float] = {}
        q_err: dict[str, float] = {}
        for q in case.queries:
            if q.name not in submission.queries:
                q_signed[q.name] = math.inf
                q_err[q.name] = math.inf
            else:
                val = float(submission.queries[q.name])
                s_err = math.inf if not math.isfinite(val) else (val - q.target) / q.scale
                q_signed[q.name] = s_err
                q_err[q.name] = abs(s_err)
        funcs = FunctionalErrors(
            max_mean_err=0.0,
            max_spread_err=0.0,
            max_tail_err=0.0,
            max_query_err=max(q_err.values(), default=0.0),
            query_err=q_err,
            query_signed=q_signed,
        )
        mmd_val = None
        mmd_reps: tuple[float, ...] = ()
    else:
        if submission.draws is None:
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=mmd_gated,
                mmd_threshold=mmd_threshold,
                passes=all_fail,
                error="missing draws array",
            )
        try:
            funcs = evaluate_functionals(
                submission.draws,
                submission.log_weights,
                case.coord_refs,
                queries=case.queries,
                lp=submission.lp,
                ref_corr=case.ref_corr if case.contract.earns_joint_score else None,
            )
            if case.contract.earns_joint_score and mmd_cal is not None:
                mmd_val, mmd_reps = mmd_cal.score_with_replicates(submission.draws, submission.log_weights)
            else:
                mmd_val, mmd_reps = None, ()
        except (ValueError, FloatingPointError) as exc:
            return EvaluatedRun(
                case_id=case.case_id,
                method_id=submission.method_id,
                run_id=submission.run_id,
                status="invalid",
                wall_seconds=submission.wall_seconds,
                functionals=None,
                mmd=None,
                mmd_gated=mmd_gated,
                mmd_threshold=mmd_threshold,
                passes=all_fail,
                error=str(exc),
            )

    # Split CDF estimates must use the same fixed threshold for Q, A and B.
    split_cdf = {}
    if case.ref_halves and submission.draws is not None:
        w = normalize_weights(len(submission.draws), submission.log_weights)
        for j, cr in enumerate(case.coord_refs):
            for key, threshold, prob in (("tail_q05", cr.q05, .05), ("tail_q95", cr.q95, .95),
                                         ("mean", cr.median if not cr.finite_variance else None, .5)):
                name = f"{key}:{cr.name}"
                if threshold is not None and name in case.ref_halves[0]:
                    split_cdf[name] = weighted_cdf(submission.draws[:, j], w, threshold) - prob

    # Wire live run-level diagnostics (PSIS tail index + bulk/tail ESS + uncapped split-Rhat)
    psis_k_hat: float | None = None
    psis_exceeds: bool | None = None
    if submission.log_weights is not None:
        lw_arr = np.asarray(submission.log_weights, dtype=np.float64).ravel()
        if lw_arr.size >= 10 and np.any(np.isfinite(lw_arr)) and not np.any(np.isnan(lw_arr)) and not np.any(np.isposinf(lw_arr)):
            try:
                pdiag = compute_hurwitz_psis_diagnostics(lw_arr)
                psis_k_hat = float(pdiag.k_hat)
                psis_exceeds = bool(pdiag.exceeds_k_star)
            except ValueError:
                pass

    min_ess_bulk: float | None = None
    min_ess_tail: float | None = None
    max_split_rhat: float | None = None
    split_rhat_status: str | None = None
    chain_src = submission.chains if submission.chains is not None else None
    if chain_src is not None:
        ch_arr = np.asarray(chain_src, dtype=np.float64)
        if ch_arr.ndim == 3 and ch_arr.shape[0] >= 1:
            if ch_arr.shape[1] >= 4:
                ess_res = compute_bulk_tail_ess(ch_arr)
                min_ess_bulk = ess_res.min_ess_bulk
                min_ess_tail = ess_res.min_ess_tail
            if ch_arr.shape[0] >= 2 and ch_arr.shape[1] >= 4:
                rh_res = rank_normalized_split_rhat(ch_arr)
                max_split_rhat = rh_res.max_rhat
                split_rhat_status = rh_res.status
            elif not np.all(np.isfinite(ch_arr)):
                max_split_rhat = None
                split_rhat_status = "non_finite"
            else:
                max_split_rhat = None
                split_rhat_status = "insufficient_draws"

    passes: dict[tuple[str, str], bool] = {}
    for rung in rungs:
        acc_ok = _run_meets_rung(funcs, mmd_val, mmd_cal, case.contract.earns_joint_score, rung)
        for budget in budgets:
            passes[(budget.name, rung.name)] = bool(acc_ok and submission.wall_seconds <= budget.max_seconds)

    n_grad = submission.oracle_counts.get("n_grad")
    if n_grad is None:
        n_grad = submission.oracle_counts.get("grad_calls")

    return EvaluatedRun(
        case_id=case.case_id,
        method_id=submission.method_id,
        run_id=submission.run_id,
        status="ok",
        wall_seconds=submission.wall_seconds,
        functionals=funcs,
        mmd=mmd_val,
        mmd_gated=mmd_gated,
        mmd_threshold=mmd_threshold,
        passes=passes,
        mmd_replicates=mmd_reps,
        warm_wall_seconds=submission.warm_wall_seconds,
        n_grad=int(n_grad) if n_grad is not None else None,
        psis_k_hat=psis_k_hat,
        psis_exceeds_k_star=psis_exceeds,
        min_ess_bulk=min_ess_bulk,
        min_ess_tail=min_ess_tail,
        max_split_rhat=max_split_rhat,
        split_rhat_status=split_rhat_status,
        split_cdf_errors=split_cdf,
    )


def _signed_errors(f: FunctionalErrors) -> dict[str, float]:
    errors = {f"mean:{k}": v for k, v in f.coord_mean_signed.items()}
    errors.update({f"spread:{k}": v for k, v in f.coord_spread_signed.items()})
    for k, (lo, hi) in f.coord_tail_signed.items():
        errors[f"tail_q05:{k}"], errors[f"tail_q95:{k}"] = lo, hi
    errors.update({f"query:{k}": v for k, v in f.query_signed.items()})
    if f.cov_diff is not None:
        errors.update({f"cov:pair_{i}": v for i, v in enumerate(f.cov_diff)})
    return errors


def _replicate_risk(runs, expected_replicates, case, ref_halves):
    """Return legacy worst MSE, signed functional risks and held-out worst risk."""
    from .referee_v2 import _held_out_worst

    if not runs or len(runs) < expected_replicates:
        return (0., math.inf, "missing_replicate"), {}, None
    rows = []
    for ev in runs:
        if ev.status != "ok" or ev.functionals is None:
            return (0., math.inf, f"failed_run:{ev.status}"), {}, None
        row = _signed_errors(ev.functionals)
        if rows and row.keys() != rows[0].keys():
            raise ValueError("replicates must share a functional basis")
        rows.append(row)
    keys = list(rows[0])
    if not keys:
        return (math.inf, 0., None), {}, None
    q = np.array([[row[k] for k in keys] for row in rows], dtype=float)
    with np.errstate(over="ignore"):
        sq = q ** 2
    if not np.isfinite(sq).all():
        return (0., math.inf, keys[np.where(~np.isfinite(sq))[1][0]]), {}, None
    mse = sq.mean(axis=0)
    idx = int(np.argmax(mse))
    worst = float(mse[idx])
    legacy = (1 / worst, worst, keys[idx]) if worst else (math.inf, 0., None)

    # Coordinate, query and correlation MCSEs are already standardized by the panel.
    se = {}
    if case is not None:
        for cr in case.coord_refs:
            se[f"mean:{cr.name}"] = cr.mean_mcse
            se[f"spread:{cr.name}"] = cr.spread_mcse
            se[f"tail_q05:{cr.name}"] = se[f"tail_q95:{cr.name}"] = cr.tail_mcse
        se.update({f"query:{x.name}": x.mcse for x in case.queries})
        se.update({k: case.corr_mcse for k in keys if k.startswith("cov:")})
    loss = sq - np.square([se.get(k, 0.) for k in keys])
    if ref_halves is not None:
        for r, ev in enumerate(runs):
            pair = case.for_run(ev.run_id).ref_halves if case and case.block_spec else ref_halves
            a, b = pair
            if a.keys() != b.keys():
                raise ValueError("reference halves must share a functional basis")
            for i, k in enumerate(keys):
                if k in a:
                    estimate = ev.split_cdf_errors.get(k, q[r, i])
                    loss[r, i] = (estimate - a[k]) * (estimate - b[k])
    if not np.isfinite(loss).all():
        raise ValueError("nonfinite reference risk")
    held = float(_held_out_worst(loss).mean()) if len(runs) >= 2 else None
    return legacy, dict(zip(keys, loss.mean(axis=0).tolist())), held


def compute_replicate_bias_ess(
    runs: Sequence[EvaluatedRun], *, expected_replicates: int = 0, case: CaseSpec | None = None,
    ref_halves: ReferenceHalves | None = None, debiased: bool = False,
) -> tuple[float, float, str | None]:
    """Legacy Bias-ESS, MSE and functional, or Paper 18 held-out risk with no single winner.

    Half values are standardized offsets from the scoring reference. A single replicate
    cannot support held-out selection, so only its legacy estimate is available.
    """
    legacy, _, held = _replicate_risk(runs, expected_replicates, case, ref_halves or (case and case.ref_halves))
    if (debiased or ref_halves is not None) and held is not None:
        return 1. / max(held, 1e-12), held, None
    return legacy


def _summarize_runs(runs: Sequence[EvaluatedRun], *, case: CaseSpec, expected_replicates: int = 0) -> ContinuousErrorSummary:
    ok_runs = [r for r in runs if r.functionals is not None]
    walls = np.array([r.wall_seconds for r in runs], dtype=np.float64) if runs else np.array([math.nan])

    def _med_p90(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return math.inf, math.inf
        arr = np.asarray(vals, dtype=np.float64)
        method = "higher" if np.any(np.isinf(arr)) else "linear"
        return float(np.quantile(arr, 0.50, method=method)), float(np.quantile(arr, 0.90, method=method))

    mean_m, mean_90 = _med_p90([r.functionals.max_mean_err for r in ok_runs if r.functionals is not None])
    sp_m, sp_90 = _med_p90([r.functionals.max_spread_err for r in ok_runs if r.functionals is not None])
    tail_m, tail_90 = _med_p90([r.functionals.max_tail_err for r in ok_runs if r.functionals is not None])
    q_m, q_90 = _med_p90([r.functionals.max_query_err for r in ok_runs if r.functionals is not None])
    cov_m, cov_90 = _med_p90([r.functionals.max_cov_err for r in ok_runs if r.functionals is not None])
    mmds = [r.mmd for r in ok_runs if r.mmd is not None]
    mmd_m, mmd_90 = (_med_p90(mmds) if mmds else (None, None))
    (bias_ess, _, worst_f), risks, held = _replicate_risk(runs, expected_replicates, case, case.ref_halves)

    wall_method = "higher" if np.any(np.isinf(walls)) else "linear"
    return ContinuousErrorSummary(
        n_runs=len(runs),
        n_ok=len(ok_runs),
        median_wall_s=float(np.quantile(walls, 0.50, method=wall_method)),
        p90_wall_s=float(np.quantile(walls, 0.90, method=wall_method)),
        median_mean_err=mean_m,
        p90_mean_err=mean_90,
        median_spread_err=sp_m,
        p90_spread_err=sp_90,
        median_tail_err=tail_m,
        p90_tail_err=tail_90,
        median_query_err=q_m,
        p90_query_err=q_90,
        median_mmd=mmd_m,
        p90_mmd=mmd_90,
        median_cov_err=cov_m,
        p90_cov_err=cov_90,
        bias_ess=bias_ess,
        worst_mse_functional=worst_f,
        functional_risk=risks,
        debiased_worst_risk=held,
        debiased_bias_ess=1 / max(held, 1e-12) if held is not None else None,
    )


def score_benchmark(
    cases: Sequence[CaseSpec],
    submissions: Sequence[RunSubmission],
    *,
    budgets: Sequence[BudgetSpec] = DEFAULT_BUDGETS,
    rungs: Sequence[RungSpec] = DEFAULT_RUNGS,
    expected_replicates: int | Mapping[str, int] | None = None,
    fixed_standard_panel: bool = False,
    ref_halves: Mapping[str, ReferenceHalves] | None = None,
    verifier_stationarity_reports: Mapping[tuple[str, str] | tuple[str, str, int], StationarityReport] | None = None,
) -> ScorecardReport:
    """Score independent runs across all cases, budgets, and rungs.

    When `expected_replicates` is provided (either an `int` applied to every case or a
    `Mapping[case_id, int]`), enforces verifier-owned replicate denominators: any missing
    scheduled replicate (e.g. from timeout/OOM/crash that dropped a row) is recorded as an
    explicit failure verdict (`0.0`) rather than silently averaging only returned rows.
    `fixed_standard_panel` includes every declared target in Standard and open_score.
    Reference uncertainty still limits the accuracy credit of every run.
    """
    if not cases:
        raise ValueError("at least one CaseSpec is required")
    if ref_halves:
        cases = [replace(c, ref_halves=ref_halves.get(c.case_id, c.ref_halves)) for c in cases]
    case_map = {c.case_id: c for c in cases}
    if len(case_map) != len(cases):
        raise ValueError("duplicate case_id in cases")

    expected_by_case: dict[str, int] = {}
    if expected_replicates is not None:
        if isinstance(expected_replicates, int):
            if expected_replicates < 1:
                raise ValueError(f"expected_replicates must be >= 1, got {expected_replicates}")
            expected_by_case = {c.case_id: int(expected_replicates) for c in cases}
        else:
            for c in cases:
                n_exp = int(expected_replicates.get(c.case_id, 0))
                if n_exp < 0:
                    raise ValueError(f"expected_replicates[{c.case_id!r}] must be >= 0, got {n_exp}")
                if n_exp > 0:
                    expected_by_case[c.case_id] = n_exp

    # 1. Reference-resolution eligibility check (uniformly applied across all methods)
    exclusions: list[CaseRungExclusion] = []
    eligible_by_rung: dict[str, tuple[str, ...]] = {}
    for rung in rungs:
        elig: list[str] = []
        for case in cases:
            # Frontier promises a fixed denominator. Its Standard pass rate uses
            # the same tolerances, and open_score retains the full MCSE floor.
            if fixed_standard_panel and rung.name == "Standard":
                elig.append(case.case_id)
                continue
            excl = check_case_rung_eligibility(case, rung)
            if excl is not None:
                exclusions.append(excl)
            else:
                elig.append(case.case_id)
        eligible_by_rung[rung.name] = tuple(elig)

    # 2. Evaluate each independent run on its own (reject duplicate run_ids per method & case)
    methods = tuple(dict.fromkeys(s.method_id for s in submissions))
    eval_runs: list[EvaluatedRun] = []
    grouped: dict[tuple[str, str], list[EvaluatedRun]] = {}
    seen_run_keys: set[tuple[str, str, int]] = set()
    work_items: list[tuple[CaseSpec, RunSubmission, StationarityReport | None]] = []
    for sub in submissions:
        if sub.case_id not in case_map:
            raise KeyError(f"submission references unknown case_id {sub.case_id!r}")
        run_key = (sub.method_id, sub.case_id, int(sub.run_id))
        if run_key in seen_run_keys:
            raise ValueError(
                f"duplicate run_id {sub.run_id} for method={sub.method_id!r}, case={sub.case_id!r}; "
                "each independent replicate must have a unique run_id"
            )
        seen_run_keys.add(run_key)
        v_st: StationarityReport | None = None
        if verifier_stationarity_reports is not None:
            v_st = verifier_stationarity_reports.get((sub.method_id, sub.case_id, int(sub.run_id)))
            if v_st is None:
                v_st = verifier_stationarity_reports.get((sub.method_id, sub.case_id))
        work_items.append((case_map[sub.case_id], sub, v_st))

    def _eval_one(item: tuple[CaseSpec, RunSubmission, StationarityReport | None]) -> EvaluatedRun:
        case_spec, sub, v_st = item
        return evaluate_run(
            case_spec,
            sub,
            budgets,
            rungs,
            verifier_stationarity_report=v_st,
        )

    n_workers = min(max(1, os.cpu_count() or 1), 8, max(1, len(work_items)))
    if n_workers > 1 and len(work_items) >= 4:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            eval_runs = list(pool.map(_eval_one, work_items))
    else:
        eval_runs = [_eval_one(item) for item in work_items]

    for (_, sub, _), ev in zip(work_items, eval_runs, strict=True):
        grouped.setdefault((sub.method_id, sub.case_id), []).append(ev)

    # 2b. Enforce verifier-owned replicate denominators by recording explicit failure
    #     verdicts (0.0 on all budgets & rungs) for any missing scheduled replicates.
    all_fail = {(b.name, r.name): False for b in budgets for r in rungs}
    if expected_by_case:
        for m in methods:
            for c in cases:
                n_exp = expected_by_case.get(c.case_id, 0)
                if n_exp <= 0:
                    continue
                runs = grouped.setdefault((m, c.case_id), [])
                missing = n_exp - len(runs)
                if missing > 0:
                    seen_ids = {ev.run_id for ev in runs}
                    next_id = 0
                    mmd_cal = c.mmd_calibration
                    mmd_gated = bool(c.contract.earns_joint_score and mmd_cal is not None and mmd_cal.status == "active")
                    mmd_threshold = mmd_cal.threshold if mmd_cal is not None else None
                    for _ in range(missing):
                        while next_id in seen_ids:
                            next_id += 1
                        seen_ids.add(next_id)
                        miss_ev = EvaluatedRun(
                            case_id=c.case_id,
                            method_id=m,
                            run_id=next_id,
                            status="missing",
                            wall_seconds=math.inf,
                            functionals=None,
                            mmd=None,
                            mmd_gated=mmd_gated,
                            mmd_threshold=mmd_threshold,
                            passes=dict(all_fail),
                            error="missing scheduled replicate (verifier-owned denominator penalty)",
                        )
                        eval_runs.append(miss_ev)
                        runs.append(miss_ev)

    # 3. Per-case pass rates, Wilson 95% CIs, & cross-replicate Bias-ESS
    case_pass_rates: dict[tuple[str, str, str, str], float] = {}
    case_pass_ci: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    error_summaries: dict[tuple[str, str], ContinuousErrorSummary] = {}
    case_bias_ess: dict[tuple[str, str], float] = {}
    for m in methods:
        for c in cases:
            runs = grouped.get((m, c.case_id), [])
            n_exp = expected_by_case.get(c.case_id, 0)
            summary = _summarize_runs(runs, case=c, expected_replicates=n_exp)
            error_summaries[(m, c.case_id)] = summary
            case_bias_ess[(m, c.case_id)] = float(summary.bias_ess) if summary.bias_ess is not None else 0.0
            denom = max(len(runs), n_exp)
            for b in budgets:
                for r in rungs:
                    if denom > 0 and runs:
                        n_pass = sum(1 for ev in runs if ev.passes[(b.name, r.name)])
                        rate = float(n_pass / denom)
                        ci = wilson_ci(n_pass, denom)
                    else:
                        rate = 0.0
                        ci = (0.0, 1.0)
                    case_pass_rates[(m, c.case_id, b.name, r.name)] = rate
                    case_pass_ci[(m, c.case_id, b.name, r.name)] = ci

    all_w_total = sum(c.weight for c in cases)
    method_bias_ess: dict[str, float] = {}
    for m in methods:
        b_vals = [(c.weight / all_w_total, case_bias_ess[(m, c.case_id)]) for c in cases]
        if any(math.isnan(bv) or bv <= 0.0 for _, bv in b_vals):
            method_bias_ess[m] = 0.0
        else:
            inv_sum = sum(w / bv for w, bv in b_vals)
            method_bias_ess[m] = (1.0 / inv_sum) if inv_sum > 0.0 else math.inf

    # 4. Aggregate S(b, r) over eligible cases for each rung
    scores: dict[tuple[str, str, str], float | None] = {}
    for r in rungs:
        elig_ids = eligible_by_rung[r.name]
        if not elig_ids:
            for m in methods:
                for b in budgets:
                    scores[(m, b.name, r.name)] = None
            continue
        w_total = sum(case_map[cid].weight for cid in elig_ids)
        norm_w = {cid: case_map[cid].weight / w_total for cid in elig_ids}
        for m in methods:
            for b in budgets:
                scores[(m, b.name, r.name)] = sum(
                    norm_w[cid] * case_pass_rates[(m, cid, b.name, r.name)] for cid in elig_ids
                )

    # 5. Weighted average across fixed budgets within each rung + ranking
    b_total = sum(b.weight for b in budgets)
    weighted_avg: dict[tuple[str, str], float | None] = {}
    rankings: dict[str, tuple[tuple[str, float], ...]] = {}
    for r in rungs:
        ranked: list[tuple[str, float]] = []
        for m in methods:
            vals = [scores[(m, b.name, r.name)] for b in budgets]
            if any(v is None for v in vals):
                weighted_avg[(m, r.name)] = None
            else:
                avg = sum(b.weight * float(v) for b, v in zip(budgets, vals)) / b_total
                weighted_avg[(m, r.name)] = avg
                ranked.append((m, avg))
        ranked.sort(key=lambda kv: (-kv[1], kv[0]))
        rankings[r.name] = tuple(ranked)

    # 6. Non-saturating unbounded open-ended summary (reuses exact Standard rung accuracy & eligibility policy;
    #    never falls back to Standard-excluded cases when the Standard eligibility set is empty).
    std_rung = next((r for r in rungs if r.name == "Standard"), rungs[len(rungs) // 2])
    ref_budget_s = next((b.max_seconds for b in budgets if b.name == "b_std"), float(np.median([b.max_seconds for b in budgets])))
    oe_cfg = OpenEndedConfig(reference_budget_s=max(ref_budget_s, 1e-3))
    std_elig_ids = eligible_by_rung[std_rung.name]
    if not std_elig_ids:
        oe_summary: OpenEndedBenchmarkSummary | None = None
    else:
        oe_case_id_set = set(std_elig_ids)
        open_runs: list[OpenEndedRunScore] = []
        for ev in eval_runs:
            if ev.case_id not in oe_case_id_set:
                continue
            case = case_map[ev.case_id].for_run(ev.run_id)
            mmd_cal = case.mmd_calibration
            std_mmd_active = bool(
                case.contract.earns_joint_score
                and std_rung.use_mmd_gate
                and mmd_cal is not None
                and mmd_cal.status == "active"
            )
            std_mmd_limit = (
                (std_rung.max_mmd if std_rung.max_mmd is not None else mmd_cal.threshold)
                if (std_mmd_active and mmd_cal is not None)
                else None
            )
            if ev.status == "ok" and ev.functionals is not None:
                f = ev.functionals
                ratios = [
                    f.max_mean_err / max(std_rung.max_mean_err, 1e-12),
                    f.max_spread_err / max(std_rung.max_spread_err, 1e-12),
                    f.max_tail_err / max(std_rung.max_tail_err, 1e-12),
                    f.max_query_err / max(std_rung.max_query_err, 1e-12),
                ]
                if case.contract.earns_joint_score and case.ref_corr is not None and std_rung.max_cov_err is not None:
                    ratios.append(f.max_cov_err / max(std_rung.max_cov_err, 1e-12))
                if std_mmd_active and std_mmd_limit is not None and std_mmd_limit > 0.0:
                    ratios.append((ev.mmd / std_mmd_limit) if (ev.mmd is not None and math.isfinite(ev.mmd)) else math.inf)
                norm_err: float | None = max(ratios)
                cleared_std = _run_meets_rung(f, ev.mmd, mmd_cal, case.contract.earns_joint_score, std_rung)
            else:
                norm_err = None
                cleared_std = False

            mcse_ratios = [
                max((cr.mean_mcse for cr in case.coord_refs), default=0.0) / max(std_rung.max_mean_err, 1e-12),
                max((cr.spread_mcse for cr in case.coord_refs), default=0.0) / max(std_rung.max_spread_err, 1e-12),
                max((cr.tail_mcse for cr in case.coord_refs), default=0.0) / max(std_rung.max_tail_err, 1e-12),
                max((q.mcse for q in case.queries), default=0.0) / max(std_rung.max_query_err, 1e-12),
            ]
            if case.contract.earns_joint_score and case.ref_corr is not None and std_rung.max_cov_err is not None:
                mcse_ratios.append(case.corr_mcse / max(std_rung.max_cov_err, 1e-12))
            max_mcse_ratio = max(mcse_ratios)
            open_runs.append(
                score_open_ended_run(
                    case_id=ev.case_id,
                    method_id=ev.method_id,
                    run_id=ev.run_id,
                    status=ev.status,
                    wall_seconds=ev.wall_seconds,
                    normalized_error=norm_err,
                    ref_mcse_ratio=max_mcse_ratio,
                    warm_wall_seconds=ev.warm_wall_seconds,
                    n_grad=ev.n_grad,
                    cleared_standard_override=cleared_std,
                    config=oe_cfg,
                )
            )
        oe_summary = aggregate_open_ended(
            methods,
            {cid: case_map[cid].weight for cid in std_elig_ids},
            open_runs,
            expected_replicates={cid: expected_by_case[cid] for cid in std_elig_ids if cid in expected_by_case} or None,
            case_bias_ess=case_bias_ess,
            config=oe_cfg,
        )

    return ScorecardReport(
        methods=methods,
        cases=tuple(cases),
        budgets=tuple(budgets),
        rungs=tuple(rungs),
        eligible_cases_by_rung=eligible_by_rung,
        exclusions=tuple(exclusions),
        evaluated_runs=tuple(eval_runs),
        scores=scores,
        case_pass_rates=case_pass_rates,
        weighted_avg_by_rung=weighted_avg,
        rankings_by_rung=rankings,
        error_summaries=error_summaries,
        expected_replicates_by_case=expected_by_case,
        open_ended=oe_summary,
        case_pass_ci=case_pass_ci,
        case_bias_ess=case_bias_ess,
        method_bias_ess=method_bias_ess,
    )


def _perturbed_pass(
    ev: EvaluatedRun,
    case: CaseSpec,
    budget: BudgetSpec,
    rung: RungSpec,
    eps_mean: dict[str, float],
    eps_spread: dict[str, float],
    eps_tail: dict[str, tuple[float, float]],
    eps_query: dict[str, float],
    mmd_rep_idx: int | None,
    eps_cov: float = 0.0,
) -> bool:
    """Re-evaluate pass/fail for one run under a shared reference replicate."""
    if ev.functionals is None or ev.wall_seconds > budget.max_seconds:
        return False
    f = ev.functionals
    for c in case.coord_refs:
        if c.name in f.coord_mean_signed:
            if abs(f.coord_mean_signed[c.name] - eps_mean[c.name]) > rung.max_mean_err:
                return False
        if c.name in f.coord_spread_signed:
            if abs(f.coord_spread_signed[c.name] - eps_spread[c.name]) > rung.max_spread_err:
                return False
        if c.name in f.coord_tail_signed:
            t05, t95 = f.coord_tail_signed[c.name]
            e05, e95 = eps_tail[c.name]
            if max(abs(t05 - e05), abs(t95 - e95)) > rung.max_tail_err:
                return False
    for q in case.queries:
        if q.name in f.query_signed:
            if abs(f.query_signed[q.name] - eps_query[q.name]) > rung.max_query_err:
                return False
    if case.contract.earns_joint_score and case.ref_corr is not None and rung.max_cov_err is not None:
        if f.cov_diff is not None and f.cov_diff.size > 0:
            if float(np.max(np.abs(f.cov_diff - eps_cov))) > rung.max_cov_err:
                return False
        elif abs(f.max_cov_err - eps_cov) > rung.max_cov_err:
            return False
    if case.contract.earns_joint_score and rung.use_mmd_gate and case.mmd_calibration is not None:
        if case.mmd_calibration.status == "active":
            limit = rung.max_mmd if rung.max_mmd is not None else case.mmd_calibration.threshold
            mmd_val = (
                ev.mmd_replicates[mmd_rep_idx]
                if (mmd_rep_idx is not None and mmd_rep_idx < len(ev.mmd_replicates))
                else ev.mmd
            )
            if mmd_val is None or not math.isfinite(mmd_val) or mmd_val > limit:
                return False
    return True


def compare_methods_paired(
    report: ScorecardReport,
    method_a: str,
    method_b: str,
    *,
    n_ref_draws: int = 200,
    paired_runs: bool = False,
    seed: int = 0,
) -> list[PairedCell]:
    """Compare two methods jointly propagating shared reference uncertainty across cases.

    Defaults to `paired_runs=False` (independent run-level Bernoulli variance across runs);
    set `paired_runs=True` only when run IDs represent genuinely matched pairs.
    Active MMD gates are evaluated on shared reference bootstrap replicates so candidate
    MMDs can move independently or in opposite directions on each reference replicate.
    """
    case_map = {c.case_id: c for c in report.cases}
    by_mc: dict[tuple[str, str], list[EvaluatedRun]] = {}
    for ev in report.evaluated_runs:
        by_mc.setdefault((ev.method_id, ev.case_id), []).append(ev)

    from .referee_v2 import _contrast_interval
    from scipy.stats import binomtest

    def contrast(diffs):
        return _contrast_interval(np.array(diffs)) if diffs else None

    # Match targets for cross-replicate estimates. Only match individual seeds by opt-in.
    open_diffs, ess_diffs, risk_diffs = [], [], []
    oe = report.open_ended
    if oe:
        values = {(x.method_id, x.case_id, x.run_id): x.open_score for x in oe.run_scores}
        if paired_runs:
            open_diffs = [v - values[method_b, cid, rid] for (m, cid, rid), v in values.items()
                          if m == method_a and (method_b, cid, rid) in values]
        else:
            open_diffs = [oe.case_summaries[method_a, cid].mean_open_score - oe.case_summaries[method_b, cid].mean_open_score
                          for cid in case_map if all((m, cid) in oe.case_summaries for m in (method_a, method_b))]
    for cid in case_map:
        a, b = (report.error_summaries[m, cid] for m in (method_a, method_b))
        x, y = a.debiased_bias_ess or a.bias_ess, b.debiased_bias_ess or b.bias_ess
        if x and y and math.isfinite(x) and math.isfinite(y):
            ess_diffs.append(math.log10(x) - math.log10(y))
        if a.functional_risk and a.functional_risk.keys() == b.functional_risk.keys():
            risk_diffs.append(float(np.mean([v - b.functional_risk[k] for k, v in a.functional_risk.items()])))
    intervals = dict(open_score_diff=contrast(open_diffs), log10_bias_ess_diff=contrast(ess_diffs),
                     risk_diff=contrast(risk_diffs))

    rng = np.random.default_rng(seed)
    # Pre-draw shared reference perturbations/replicates per case so both methods see identical references.
    ref_shifts: dict[
        str,
        list[tuple[dict[str, float], dict[str, float], dict[str, tuple[float, float]], dict[str, float], int | None, float]],
    ] = {}
    for c in report.cases:
        n_mmd_reps = (
            len(c.mmd_calibration.ref_rep_self_terms)
            if (
                c.contract.earns_joint_score
                and c.mmd_calibration is not None
                and c.mmd_calibration.status == "active"
                and c.mmd_calibration.ref_rep_self_terms is not None
            )
            else 0
        )
        has_mcse = (
            any(cr.mean_mcse > 0 or cr.spread_mcse > 0 or cr.tail_mcse > 0 for cr in c.coord_refs)
            or any(q.mcse > 0 for q in c.queries)
            or (c.contract.earns_joint_score and c.ref_corr is not None and c.corr_mcse > 0)
            or n_mmd_reps > 0
        )
        if not has_mcse:
            ref_shifts[c.case_id] = []
            continue
        draws_c = []
        for t in range(n_ref_draws):
            em = {cr.name: float(rng.normal(0.0, cr.mean_mcse)) if cr.mean_mcse > 0 else 0.0 for cr in c.coord_refs}
            es = {cr.name: float(rng.normal(0.0, cr.spread_mcse)) if cr.spread_mcse > 0 else 0.0 for cr in c.coord_refs}
            et = {
                cr.name: (
                    float(rng.normal(0.0, cr.tail_mcse)) if cr.tail_mcse > 0 else 0.0,
                    float(rng.normal(0.0, cr.tail_mcse)) if cr.tail_mcse > 0 else 0.0,
                )
                for cr in c.coord_refs
            }
            eq = {q.name: float(rng.normal(0.0, q.mcse)) if q.mcse > 0 else 0.0 for q in c.queries}
            rep_idx = int(rng.integers(0, n_mmd_reps)) if n_mmd_reps > 0 else None
            ecov = float(rng.normal(0.0, c.corr_mcse)) if (c.ref_corr is not None and c.corr_mcse > 0) else 0.0
            draws_c.append((em, es, et, eq, rep_idx, ecov))
        ref_shifts[c.case_id] = draws_c

    cells: list[PairedCell] = []
    for r in report.rungs:
        elig = report.eligible_cases_by_rung[r.name]
        if not elig:
            continue
        w_total = sum(case_map[cid].weight for cid in elig)
        norm_w = {cid: case_map[cid].weight / w_total for cid in elig}
        for b in report.budgets:
            sa = float(report.scores[(method_a, b.name, r.name)] or 0.0)
            sb = float(report.scores[(method_b, b.name, r.name)] or 0.0)
            delta = sa - sb

            # Run-level variance across cases (matched by run_id when paired_runs=True)
            wins = losses = 0
            var_run = 0.0
            for cid in elig:
                w = norm_w[cid]
                ra = by_mc.get((method_a, cid), [])
                rb = by_mc.get((method_b, cid), [])
                map_a = {ev.run_id: ev for ev in ra}
                map_b = {ev.run_id: ev for ev in rb}
                if (
                    paired_runs
                    and ra
                    and rb
                    and len(map_a) == len(ra)
                    and len(map_b) == len(rb)
                    and map_a.keys() == map_b.keys()
                ):
                    diffs = np.array(
                        [
                            float(map_a[rid].passes[(b.name, r.name)]) - float(map_b[rid].passes[(b.name, r.name)])
                            for rid in sorted(map_a)
                        ],
                        dtype=np.float64,
                    )
                    wins += int(np.sum(diffs > 0))
                    losses += int(np.sum(diffs < 0))
                    v_case = float(np.var(diffs, ddof=1) / len(diffs)) if len(diffs) > 1 else 0.0
                else:
                    pa = report.case_pass_rates[(method_a, cid, b.name, r.name)]
                    pb = report.case_pass_rates[(method_b, cid, b.name, r.name)]
                    va = pa * (1.0 - pa) / len(ra) if ra else 0.0
                    vb = pb * (1.0 - pb) / len(rb) if rb else 0.0
                    v_case = va + vb
                var_run += (w * w) * v_case
            run_se = math.sqrt(max(0.0, var_run))

            # Shared reference uncertainty propagated jointly to A and B
            any_noisy = any(ref_shifts[cid] for cid in elig)
            if not any_noisy:
                ref_se = 0.0
            else:
                deltas = np.empty(n_ref_draws, dtype=np.float64)
                for t in range(n_ref_draws):
                    da_t = 0.0
                    db_t = 0.0
                    for cid in elig:
                        w = norm_w[cid]
                        if not ref_shifts[cid]:
                            da_t += w * report.case_pass_rates[(method_a, cid, b.name, r.name)]
                            db_t += w * report.case_pass_rates[(method_b, cid, b.name, r.name)]
                            continue
                        em, es, et, eq, emmd, ecov = ref_shifts[cid][t]
                        case = case_map[cid]
                        ra = by_mc.get((method_a, cid), [])
                        rb = by_mc.get((method_b, cid), [])
                        pa_t = (
                            float(np.mean([_perturbed_pass(ev, case, b, r, em, es, et, eq, emmd, ecov) for ev in ra]))
                            if ra
                            else 0.0
                        )
                        pb_t = (
                            float(np.mean([_perturbed_pass(ev, case, b, r, em, es, et, eq, emmd, ecov) for ev in rb]))
                            if rb
                            else 0.0
                        )
                        da_t += w * pa_t
                        db_t += w * pb_t
                    deltas[t] = da_t - db_t
                ref_se = float(np.std(deltas, ddof=1)) if n_ref_draws > 1 else 0.0

            cells.append(
                PairedCell(
                    budget=b.name,
                    rung=r.name,
                    score_a=sa,
                    score_b=sb,
                    delta=delta,
                    run_se=run_se,
                    ref_se=ref_se,
                    total_se=math.hypot(run_se, ref_se),
                    mcnemar_p=binomtest(wins, wins + losses).pvalue if wins + losses else (1. if paired_runs else None),
                    **intervals,
                )
            )
    return cells


def format_scorecard(report: ScorecardReport) -> str:
    """Render a clean Markdown budget x rung scorecard table, exclusions, and error summaries."""
    lines: list[str] = []
    lines.append("### S(b, r) Per-Run Reliability Table")
    header = ["Method", "Rung"] + [f"{b.name} ({b.max_seconds:g}s)" for b in report.budgets] + ["Weighted Avg"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for r in report.rungs:
        ranked = [m for m, _ in report.rankings_by_rung[r.name]] or list(report.methods)
        for m in ranked:
            cells = []
            for b in report.budgets:
                val = report.scores[(m, b.name, r.name)]
                cells.append("n/a" if val is None else f"{val:.3f}")
            avg = report.weighted_avg_by_rung[(m, r.name)]
            avg_s = "n/a" if avg is None else f"{avg:.3f}"
            lines.append("| " + " | ".join([m, r.name, *cells, avg_s]) + " |")

    if report.exclusions:
        lines.append("")
        lines.append("### Reference-Resolution Exclusions")
        for ex in report.exclusions:
            lines.append(f"- `{ex.case_id}` excluded from **{ex.rung}**: {ex.reason}")

    mmd_cases = [c for c in report.cases if c.mmd_calibration is not None]
    if mmd_cases:
        lines.append("")
        lines.append("### asinh-MMD Calibration & Gate Status")
        for c in mmd_cases:
            cal = c.mmd_calibration
            assert cal is not None
            note = f" ({cal.calibration_note})" if cal.calibration_note else ""
            lines.append(
                f"- `{c.case_id}`: status=**{cal.status}**, defect=\"{cal.defect_description}\", "
                f"threshold={cal.threshold:.4f}, power={cal.power:.2f}, mmd_mcse={cal.mmd_mcse:.4f}{note}"
            )

    if report.open_ended is not None and report.open_ended.rankings:
        lines.append("")
        lines.append("### Open-Ended Continuous Ranking (Non-Saturating)")
        lines.append("| Method | Open Score | p10 Open | Accuracy Bits | Speed Bits | Warm Open | Bias-ESS |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        oe = report.open_ended
        for m, sc in oe.rankings:
            p10 = oe.method_p10_open_score.get(m, float("nan"))
            ab = oe.method_accuracy_bits.get(m, float("nan"))
            sb = oe.method_speed_bits.get(m, float("nan"))
            ws = oe.method_warm_open_score.get(m)
            ws_str = f"{ws:.3f}" if (ws is not None and math.isfinite(ws)) else "n/a"
            be = report.method_bias_ess.get(m)
            be_str = f"{be:.1f}" if (be is not None and math.isfinite(be)) else ("inf" if be == math.inf else "n/a")
            lines.append(f"| {m} | {sc:.3f} | {p10:.3f} | {ab:.3f} | {sb:.3f} | {ws_str} | {be_str} |")

    lines.append("")
    lines.append("### Continuous Per-Run Error Summaries (median / p90)")
    lines.append("| Method | Case | OK/N | Wall (s) | Mean err | Spread err | Tail err | Query err | Cov err | asinh-MMD | Bias-ESS |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for m in report.methods:
        for c in report.cases:
            s = report.error_summaries[(m, c.case_id)]
            mmd_s = "n/a" if s.median_mmd is None else f"{s.median_mmd:.4f} / {s.p90_mmd:.4f}"
            b_s = f"{s.bias_ess:.1f}" if (s.bias_ess is not None and math.isfinite(s.bias_ess)) else ("inf" if s.bias_ess == math.inf else "n/a")
            lines.append(
                f"| {m} | {c.case_id} | {s.n_ok}/{s.n_runs} | "
                f"{s.median_wall_s:.3f} / {s.p90_wall_s:.3f} | "
                f"{s.median_mean_err:.3f} / {s.p90_mean_err:.3f} | "
                f"{s.median_spread_err:.3f} / {s.p90_spread_err:.3f} | "
                f"{s.median_tail_err:.3f} / {s.p90_tail_err:.3f} | "
                f"{s.median_query_err:.3f} / {s.p90_query_err:.3f} | "
                f"{s.median_cov_err:.3f} / {s.p90_cov_err:.3f} | {mmd_s} | {b_s} |"
            )
    return "\n".join(lines)
