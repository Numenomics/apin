"""Open-ended, non-saturating per-run scoring and uncertainty utilities for apin v3+.

Fixes both failure modes of purely discrete S(b, r) step scoring:
  1. Ceiling saturation (1.000): once a method clears Standard within b_fast, faster or
     100x more accurate methods previously tied at 1.000.
  2. Floor dead-zone (0.000): an 8x error reduction on a hard target stayed flat at 0.000.

Every independent run is still scored on its own (preserving mode-hopping resistance):
  - Accuracy bits:  A(e) = -log10(max(e, eff_floor))            [unbounded above]
  - Speed bits:     V(e, t) = I[e <= 1] * max(0, log10(b_ref / max(t, t_floor)))
                    (strictly accuracy-gated so fast wrong/biased methods earn 0 speed credit)
  - Cert bits:      C(w) = I[cert_valid] * max(0, -log10(max(w, error_floor)))
                    (strictly soundness-gated; unsound certificates receive hard failure_score)
  - Open score:     A(e) + speed_weight * V(e, t) + cert_weight * C(w)

Also provides exact Wilson confidence intervals for pass rates and cold-vs-warm +
gradient-efficiency telemetry so compiled JAX/Stan/Rust methods are not conflated with
XLA/compiler startup latency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


DEFAULT_REFERENCE_BUDGET_S: float = 5.0


@dataclass(frozen=True)
class OpenEndedConfig:
    """Configuration for unbounded per-run accuracy-speed-certificate scoring.

    Uses float64 machine precision (`error_floor=1e-15`) and nanosecond timer resolution
    (`wall_floor_s=1e-9`) so realistic high-precision solvers never artificially tie at a
    coarse clamp, while `check_floor_saturation()` detects whenever any method approaches
    either a measurement floor or the reference MCSE floor so the verifier can escalate
    reference resolution or repeat workload.
    """

    reference_budget_s: float = DEFAULT_REFERENCE_BUDGET_S
    error_floor: float = 1e-15
    max_error_cap: float = 1e6
    wall_floor_s: float = 1e-9
    failure_score: float = -8.0
    speed_weight: float = 0.5
    cert_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.reference_budget_s <= 0.0 or not math.isfinite(self.reference_budget_s):
            raise ValueError(f"reference_budget_s must be positive finite, got {self.reference_budget_s}")
        if self.error_floor <= 0.0 or not math.isfinite(self.error_floor):
            raise ValueError(f"error_floor must be positive finite, got {self.error_floor}")
        if self.max_error_cap <= 1.0 or not math.isfinite(self.max_error_cap):
            raise ValueError(f"max_error_cap must be > 1.0 and finite, got {self.max_error_cap}")
        min_valid_acc = -math.log10(self.max_error_cap)
        if not (self.failure_score < min_valid_acc):
            raise ValueError(
                f"failure_score ({self.failure_score}) must be strictly below minimum finite valid "
                f"accuracy_bits ({min_valid_acc})"
            )
        if self.wall_floor_s <= 0.0 or not math.isfinite(self.wall_floor_s):
            raise ValueError(f"wall_floor_s must be positive finite, got {self.wall_floor_s}")


DEFAULT_OPEN_ENDED_CONFIG = OpenEndedConfig()


@dataclass(frozen=True)
class OpenEndedRunScore:
    """Open-ended continuous score for one independent solver run."""

    case_id: str
    method_id: str
    run_id: int
    status: str
    normalized_error: float
    wall_seconds: float
    warm_wall_seconds: float | None
    accuracy_bits: float
    speed_bits: float
    warm_speed_bits: float | None
    cert_bits: float
    open_score: float
    warm_open_score: float | None
    cleared_standard: bool
    cert_valid: bool | None = None
    n_grad: int | None = None
    ref_mcse_ratio: float = 0.0
    eff_error_floor: float = 0.0


@dataclass(frozen=True)
class OpenEndedCaseSummary:
    """Per-(method, case) continuous open-ended summary with Wilson CI on pass rate."""

    method_id: str
    case_id: str
    n_runs: int
    n_ok: int
    mean_open_score: float
    p10_open_score: float
    mean_warm_open_score: float | None
    median_accuracy_bits: float
    median_speed_bits: float
    median_cert_bits: float
    standard_pass_rate: float
    standard_pass_ci_low: float
    standard_pass_ci_high: float
    median_n_grad_at_standard: float | None = None
    bias_ess: float | None = None


@dataclass(frozen=True)
class OpenEndedBenchmarkSummary:
    """Aggregated non-saturating benchmark scores across all cases and methods."""

    config: OpenEndedConfig
    run_scores: tuple[OpenEndedRunScore, ...]
    case_summaries: dict[tuple[str, str], OpenEndedCaseSummary]
    method_open_score: dict[str, float]
    method_p10_open_score: dict[str, float]
    method_warm_open_score: dict[str, float | None]
    method_accuracy_bits: dict[str, float]
    method_speed_bits: dict[str, float]
    method_cert_bits: dict[str, float]
    rankings: tuple[tuple[str, float], ...]
    warm_rankings: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    method_bias_ess: dict[str, float | None] = field(default_factory=dict)


@dataclass(frozen=True)
class EscalationRecommendation:
    """Verifier-controlled workload/reference escalation signal when a measurement floor is approached."""

    case_id: str
    method_id: str
    accuracy_floor_hit: bool
    mcse_floor_hit: bool
    wall_floor_hit: bool
    cert_floor_hit: bool
    recommended_repeat_factor: int
    recommended_ref_resolution_factor: int
    reason: str


def check_floor_saturation(
    summary: OpenEndedBenchmarkSummary,
    *,
    margin: float = 10.0,
) -> tuple[EscalationRecommendation, ...]:
    """Detect runs approaching measurement/timer/precision/MCSE floors across all replicates.

    Combines hits across every replicate of `(method_id, case_id)` so a later accuracy or
    reference-MCSE hit is never shadowed by an earlier timer hit, and checks both cold and
    warm timers.
    """
    cfg = summary.config
    grouped: dict[tuple[str, str], list[OpenEndedRunScore]] = {}
    for rs in summary.run_scores:
        if rs.status == "ok" and math.isfinite(rs.normalized_error):
            grouped.setdefault((rs.method_id, rs.case_id), []).append(rs)

    recs: list[EscalationRecommendation] = []
    for (m_id, cid), runs in grouped.items():
        acc_hit = False
        mcse_hit = False
        wall_hit = False
        cert_hit = False
        reasons: list[str] = []
        for rs in runs:
            eff_floor = rs.eff_error_floor if rs.eff_error_floor > 0.0 else max(cfg.error_floor, 2.0 * max(0.0, rs.ref_mcse_ratio))
            if rs.normalized_error <= margin * eff_floor:
                acc_hit = True
            if rs.ref_mcse_ratio > 0.0 and rs.normalized_error <= margin * (2.0 * rs.ref_mcse_ratio):
                mcse_hit = True
            if rs.cleared_standard and (
                rs.wall_seconds <= margin * cfg.wall_floor_s
                or (rs.warm_wall_seconds is not None and rs.warm_wall_seconds <= margin * cfg.wall_floor_s)
            ):
                wall_hit = True
            if rs.cert_valid is True and rs.cert_bits >= max(0.0, -math.log10(margin * cfg.error_floor)):
                cert_hit = True
        if not (acc_hit or mcse_hit or wall_hit or cert_hit):
            continue
        if mcse_hit:
            reasons.append("normalized_error reached reference MCSE resolution floor")
        elif acc_hit:
            reasons.append(f"normalized_error near error_floor={cfg.error_floor:.3g}")
        if wall_hit:
            reasons.append(f"cold or warm wall_seconds near wall_floor_s={cfg.wall_floor_s:.3g}s")
        if cert_hit:
            reasons.append("cert_bits near certificate precision floor")
        recs.append(
            EscalationRecommendation(
                case_id=cid,
                method_id=m_id,
                accuracy_floor_hit=acc_hit,
                mcse_floor_hit=mcse_hit,
                wall_floor_hit=wall_hit,
                cert_floor_hit=cert_hit,
                recommended_repeat_factor=100 if wall_hit else 1,
                recommended_ref_resolution_factor=10 if (acc_hit or mcse_hit or cert_hit) else 1,
                reason="; ".join(reasons),
            )
        )
    return tuple(recs)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score confidence interval for a binomial proportion k / n."""
    if total <= 0:
        return 0.0, 1.0
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def score_open_ended_run(
    *,
    case_id: str,
    method_id: str,
    run_id: int,
    status: str,
    wall_seconds: float,
    normalized_error: float | None,
    ref_mcse_ratio: float = 0.0,
    warm_wall_seconds: float | None = None,
    n_grad: int | None = None,
    cert_valid: bool | None = None,
    cert_width_ratio: float | None = None,
    cleared_standard_override: bool | None = None,
    diag_clean: bool | None = None,
    config: OpenEndedConfig = DEFAULT_OPEN_ENDED_CONFIG,
) -> OpenEndedRunScore:
    """Compute unbounded, accuracy-gated open-ended score for a single independent run."""
    has_warm = warm_wall_seconds is not None and math.isfinite(warm_wall_seconds) and warm_wall_seconds >= 0.0
    invalid = (
        status != "ok"
        or normalized_error is None
        or not math.isfinite(normalized_error)
        or normalized_error < 0.0
        or not math.isfinite(wall_seconds)
        or wall_seconds < 0.0
        or cert_valid is False
    )
    r_mcse = max(0.0, float(ref_mcse_ratio)) if math.isfinite(float(ref_mcse_ratio)) else 0.0
    eff_floor = max(config.error_floor, 2.0 * r_mcse)
    if invalid:
        return OpenEndedRunScore(
            case_id=case_id,
            method_id=method_id,
            run_id=run_id,
            status=status if cert_valid is not False else "invalid",
            normalized_error=math.inf,
            wall_seconds=wall_seconds,
            warm_wall_seconds=warm_wall_seconds if has_warm else None,
            accuracy_bits=config.failure_score,
            speed_bits=0.0,
            warm_speed_bits=0.0 if has_warm else None,
            cert_bits=0.0,
            open_score=config.failure_score,
            warm_open_score=config.failure_score if has_warm else None,
            cleared_standard=False,
            cert_valid=cert_valid,
            n_grad=n_grad,
            ref_mcse_ratio=r_mcse,
            eff_error_floor=float(eff_floor),
        )

    assert normalized_error is not None
    # Never reward beating the reference's own Monte Carlo resolution floor, and cap extreme
    # finite errors so crashes/missing replicates (failure_score) ALWAYS rank strictly lower.
    clamped_err = min(max(float(normalized_error), eff_floor), config.max_error_cap)
    acc_bits = -math.log10(clamped_err)
    cleared = bool(normalized_error <= 1.0) if cleared_standard_override is None else bool(cleared_standard_override)
    # Award zero speed credit when self-diagnostics explicitly fail (`diag_clean is False`)
    # to close the unconverged I[e <= 1] speed-cliff exploit.
    speed_eligible = cleared and (diag_clean is not False)

    def _speed_bits(t_s: float) -> float:
        if not speed_eligible or not math.isfinite(t_s) or t_s < 0.0:
            return 0.0
        return max(0.0, math.log10(config.reference_budget_s / max(t_s, config.wall_floor_s)))

    s_bits = _speed_bits(float(wall_seconds))
    ws_bits: float | None = _speed_bits(float(warm_wall_seconds)) if has_warm and warm_wall_seconds is not None else None

    c_bits = 0.0
    if cert_valid is True and cert_width_ratio is not None and math.isfinite(cert_width_ratio) and cert_width_ratio >= 0.0:
        c_bits = max(0.0, -math.log10(max(float(cert_width_ratio), config.error_floor)))

    open_sc = acc_bits + config.speed_weight * s_bits + config.cert_weight * c_bits
    warm_sc: float | None = (
        float(acc_bits + config.speed_weight * ws_bits + config.cert_weight * c_bits)
        if ws_bits is not None
        else None
    )

    return OpenEndedRunScore(
        case_id=case_id,
        method_id=method_id,
        run_id=run_id,
        status=status,
        normalized_error=float(normalized_error),
        wall_seconds=float(wall_seconds),
        warm_wall_seconds=float(warm_wall_seconds) if has_warm and warm_wall_seconds is not None else None,
        accuracy_bits=float(acc_bits),
        speed_bits=float(s_bits),
        warm_speed_bits=float(ws_bits) if ws_bits is not None else None,
        cert_bits=float(c_bits),
        open_score=float(open_sc),
        warm_open_score=warm_sc,
        cleared_standard=cleared,
        cert_valid=cert_valid,
        n_grad=n_grad,
        ref_mcse_ratio=max(0.0, float(ref_mcse_ratio)),
        eff_error_floor=float(eff_floor),
    )


def compute_open_score(
    *, wall_seconds: float | None, normalized_error: float | None = None,
    debiased_bias_ess: float | None = None, bias_ess: float | None = None,
    status: str = "ok", ref_mcse_ratio: float = 0.0,
) -> float:
    """Project a suite cell onto the same accuracy and speed scale as Frontier.

    With only aggregate Bias-ESS available, use worst standardized RMSE
    (1/sqrt(ESS)) in Standard location units. This is a projection, not a
    reconstruction of unavailable individual functional errors or runtimes.
    """
    from .contracts import DEFAULT_RUNGS

    ess = debiased_bias_ess if debiased_bias_ess is not None else bias_ess
    if normalized_error is None and ess is not None and math.isfinite(ess) and ess >= 0:
        tolerance = next(r.max_mean_err for r in DEFAULT_RUNGS if r.name == "Standard")
        normalized_error = 1 / (tolerance * math.sqrt(ess)) if ess else DEFAULT_OPEN_ENDED_CONFIG.max_error_cap
    return score_open_ended_run(
        case_id="", method_id="", run_id=0, status=status,
        wall_seconds=wall_seconds if wall_seconds is not None else math.inf,
        normalized_error=normalized_error, ref_mcse_ratio=ref_mcse_ratio,
        config=DEFAULT_OPEN_ENDED_CONFIG,
    ).open_score


def suite_cell_open_score(cell: Mapping) -> float:
    """Score both new collections and historical apin.run.v1 cells."""
    bias = cell.get("bias_ess")
    stats = bias if isinstance(bias, Mapping) else {"bias_ess": bias}
    return compute_open_score(
        wall_seconds=cell.get("median_wall_s"), normalized_error=cell.get("normalized_error"),
        debiased_bias_ess=stats.get("debiased_bias_ess", cell.get("debiased_bias_ess")),
        bias_ess=stats.get("bias_ess"), ref_mcse_ratio=cell.get("ref_mcse_ratio", 0.0),
        status="ok" if cell.get("status", {}).get("ok") == cell.get("n", 1) else "missing",
    )


def aggregate_open_ended(
    methods: Sequence[str],
    case_weights: Mapping[str, float],
    run_scores: Sequence[OpenEndedRunScore],
    *,
    expected_replicates: Mapping[str, int] | None = None,
    case_bias_ess: Mapping[tuple[str, str], float] | None = None,
    config: OpenEndedConfig = DEFAULT_OPEN_ENDED_CONFIG,
) -> OpenEndedBenchmarkSummary:
    """Aggregate per-run open-ended scores into per-case and per-method summaries."""
    if not case_weights:
        raise ValueError("case_weights must be non-empty")
    total_w = float(sum(case_weights.values()))
    if total_w <= 0.0 or not math.isfinite(total_w):
        raise ValueError(f"total case weight must be positive finite, got {total_w}")
    norm_w = {cid: float(w) / total_w for cid, w in case_weights.items()}

    grouped: dict[tuple[str, str], list[OpenEndedRunScore]] = {}
    for rs in run_scores:
        grouped.setdefault((rs.method_id, rs.case_id), []).append(rs)

    case_summaries: dict[tuple[str, str], OpenEndedCaseSummary] = {}
    for m in methods:
        for cid in case_weights:
            runs = list(grouped.get((m, cid), ()))
            n_exp = int(expected_replicates.get(cid, 0)) if expected_replicates else 0
            denom = max(len(runs), n_exp)
            if denom == 0:
                case_summaries[(m, cid)] = OpenEndedCaseSummary(
                    method_id=m,
                    case_id=cid,
                    n_runs=0,
                    n_ok=0,
                    mean_open_score=config.failure_score,
                    p10_open_score=config.failure_score,
                    mean_warm_open_score=None,
                    median_accuracy_bits=config.failure_score,
                    median_speed_bits=0.0,
                    median_cert_bits=0.0,
                    standard_pass_rate=0.0,
                    standard_pass_ci_low=0.0,
                    standard_pass_ci_high=1.0,
                    median_n_grad_at_standard=None,
                    bias_ess=(float(case_bias_ess[(m, cid)]) if (case_bias_ess and (m, cid) in case_bias_ess) else None),
                )
                continue

            # Pad missing verifier-scheduled replicates with explicit failure_score.
            n_missing = max(0, denom - len(runs))
            open_vals = [r.open_score for r in runs] + [config.failure_score] * n_missing
            has_all_warm = bool(runs) and all(r.warm_open_score is not None for r in runs)
            mean_warm: float | None = (
                float(np.mean([float(r.warm_open_score) for r in runs if r.warm_open_score is not None] + [config.failure_score] * n_missing))
                if has_all_warm
                else None
            )
            acc_vals = [r.accuracy_bits for r in runs] + [config.failure_score] * n_missing
            spd_vals = [r.speed_bits for r in runs] + [0.0] * n_missing
            crt_vals = [r.cert_bits for r in runs] + [0.0] * n_missing

            n_ok = sum(1 for r in runs if r.status == "ok" and r.cert_valid is not False)
            n_cleared = sum(1 for r in runs if r.cleared_standard)
            ci_lo, ci_hi = wilson_ci(n_cleared, denom)
            std_grads = [
                float(r.n_grad)
                for r in runs
                if r.cleared_standard and r.n_grad is not None and r.n_grad >= 0
            ]

            case_summaries[(m, cid)] = OpenEndedCaseSummary(
                method_id=m,
                case_id=cid,
                n_runs=denom,
                n_ok=n_ok,
                mean_open_score=float(np.mean(open_vals)),
                p10_open_score=float(np.quantile(open_vals, 0.10)),
                mean_warm_open_score=mean_warm,
                median_accuracy_bits=float(np.median(acc_vals)),
                median_speed_bits=float(np.median(spd_vals)),
                median_cert_bits=float(np.median(crt_vals)),
                standard_pass_rate=float(n_cleared / denom),
                standard_pass_ci_low=ci_lo,
                standard_pass_ci_high=ci_hi,
                median_n_grad_at_standard=float(np.median(std_grads)) if std_grads else None,
                bias_ess=(float(case_bias_ess[(m, cid)]) if (case_bias_ess and (m, cid) in case_bias_ess) else None),
            )

    m_open: dict[str, float] = {}
    m_p10: dict[str, float] = {}
    m_warm: dict[str, float | None] = {}
    m_acc: dict[str, float] = {}
    m_spd: dict[str, float] = {}
    m_crt: dict[str, float] = {}
    m_bess: dict[str, float | None] = {}

    for m in methods:
        m_open[m] = float(sum(norm_w[cid] * case_summaries[(m, cid)].mean_open_score for cid in case_weights))
        m_p10[m] = float(sum(norm_w[cid] * case_summaries[(m, cid)].p10_open_score for cid in case_weights))
        if all(case_summaries[(m, cid)].mean_warm_open_score is not None for cid in case_weights):
            m_warm[m] = float(
                sum(norm_w[cid] * float(case_summaries[(m, cid)].mean_warm_open_score) for cid in case_weights)
            )
        else:
            m_warm[m] = None
        m_acc[m] = float(sum(norm_w[cid] * case_summaries[(m, cid)].median_accuracy_bits for cid in case_weights))
        m_spd[m] = float(sum(norm_w[cid] * case_summaries[(m, cid)].median_speed_bits for cid in case_weights))
        m_crt[m] = float(sum(norm_w[cid] * case_summaries[(m, cid)].median_cert_bits for cid in case_weights))
        if all(case_summaries[(m, cid)].bias_ess is not None for cid in case_weights):
            b_vals = [(norm_w[cid], float(case_summaries[(m, cid)].bias_ess)) for cid in case_weights]  # type: ignore[arg-type]
            if any(math.isnan(bv) or bv <= 0.0 for _, bv in b_vals):
                m_bess[m] = 0.0
            else:
                inv_sum = sum(w / bv for w, bv in b_vals)
                m_bess[m] = (1.0 / inv_sum) if inv_sum > 0.0 else math.inf
        else:
            m_bess[m] = None

    rankings = tuple(sorted(((m, m_open[m]) for m in methods), key=lambda kv: (-kv[1], kv[0])))
    warm_rankings = tuple(
        sorted(((m, float(v)) for m, v in m_warm.items() if v is not None), key=lambda kv: (-kv[1], kv[0]))
    )

    return OpenEndedBenchmarkSummary(
        config=config,
        run_scores=tuple(run_scores),
        case_summaries=case_summaries,
        method_open_score=m_open,
        method_p10_open_score=m_p10,
        method_warm_open_score=m_warm,
        method_accuracy_bits=m_acc,
        method_speed_bits=m_spd,
        method_cert_bits=m_crt,
        rankings=rankings,
        warm_rankings=warm_rankings,
        method_bias_ess=m_bess,
    )
