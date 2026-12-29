"""Certified global posterior query / moment-interval arena (Paper 09 Stein-SOS).

Populates the `queries` output contract from V3_SPEC: methods submit point estimates and
optional certified intervals `[lb, ub]` for posterior expectations E_p[f(x)] without being
forced to emit MCMC draws. Unsound enclosures (`lb > truth` or `ub < truth`, zero slack)
are immediately disqualified (`status="invalid"`, score `0.0`), while valid enclosures earn
unbounded open-ended tightness bits `-log10(width / scale)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.special import logsumexp

from .contracts import BudgetSpec, RunStatus
from .open_ended import (
    DEFAULT_OPEN_ENDED_CONFIG,
    OpenEndedBenchmarkSummary,
    OpenEndedConfig,
    OpenEndedRunScore,
    aggregate_open_ended,
    score_open_ended_run,
)


QueryReferenceSource = Literal["analytical", "validated_enclosure", "numerical_quadrature", "monte_carlo"]


@dataclass(frozen=True)
class CertifiedQuerySpec:
    """One scalar posterior expectation E_p[f(x)] with reference truth, uncertainty, and scale.

    Certificate soundness & tightness credit (`cert_bits`) is ONLY awarded when `reference_source`
    is `"analytical"` (with `mcse == 0.0`) or `"validated_enclosure"` (with explicit finite
    `ref_lb <= true_value <= ref_ub`, flooring certified width at `ref_ub - ref_lb`).
    """

    name: str
    true_value: float
    scale: float = 1.0
    mcse: float = 0.0
    reference_source: QueryReferenceSource = "analytical"
    ref_lb: float | None = None
    ref_ub: float | None = None
    description: str = ""


@dataclass(frozen=True)
class QueryCase:
    """Benchmark case for direct / certified posterior query estimation."""

    case_id: str
    dim: int
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    queries: tuple[CertifiedQuerySpec, ...]
    weight: float = 1.0
    description: str = ""


@dataclass(frozen=True)
class QueryRung:
    name: str
    max_norm_err: float


DEFAULT_QUERY_RUNGS: tuple[QueryRung, ...] = (
    QueryRung(name="Exploratory", max_norm_err=0.20),
    QueryRung(name="Standard", max_norm_err=0.05),
    QueryRung(name="Precision", max_norm_err=0.01),
)

DEFAULT_QUERY_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.25, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=1.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=5.0, weight=1.0),
)


@dataclass
class QuerySubmission:
    """One independent submission for a QueryCase."""

    case_id: str
    method_id: str
    run_id: int
    wall_seconds: float
    estimates: dict[str, float]
    bounds: dict[str, tuple[float, float]] | None = None
    status: RunStatus = "ok"
    oracle_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class EvaluatedQueryRun:
    case_id: str
    method_id: str
    run_id: int
    wall_seconds: float
    status: str
    max_norm_err: float
    has_cert: bool
    cert_valid: bool | None
    max_cert_width_ratio: float | None
    error: str | None = None


@dataclass(frozen=True)
class QueryScorecard:
    budgets: tuple[BudgetSpec, ...]
    rungs: tuple[QueryRung, ...]
    methods: tuple[str, ...]
    s_table: dict[tuple[str, str, str], float]
    avg_s: dict[tuple[str, str], float]
    evaluated_runs: tuple[EvaluatedQueryRun, ...]
    cert_violations_by_method: dict[str, int]
    open_ended: OpenEndedBenchmarkSummary


def _quadrature_1d_moments(
    log_unnorm: Callable[[np.ndarray], np.ndarray],
    lo: float,
    hi: float,
    n_grid: int = 8001,
) -> tuple[float, float, float, float, float]:
    """Composite trapezoidal 1D reference moments E[x], E[x^2], sd + grid-refinement error bounds."""

    def _eval(n: int) -> tuple[float, float, float]:
        xs = np.linspace(lo, hi, n, dtype=np.float64)
        lps = log_unnorm(xs)
        lps = lps - float(np.max(lps))
        w = np.exp(lps)
        dx = (hi - lo) / (n - 1)
        w[0] *= 0.5
        w[-1] *= 0.5
        z = float(np.sum(w) * dx)
        ex = float(np.sum(w * xs) * dx / z)
        ex2 = float(np.sum(w * (xs * xs)) * dx / z)
        sd = math.sqrt(max(ex2 - ex * ex, 1e-12))
        return ex, ex2, sd

    ex_f, ex2_f, sd_f = _eval(n_grid)
    ex_c, ex2_c, _ = _eval((n_grid + 1) // 2)
    # Conservative Richardson/grid-refinement + tail-truncation numerical error floor
    err_ex = max(10.0 * abs(ex_f - ex_c), 1e-10)
    err_ex2 = max(10.0 * abs(ex2_f - ex2_c), 1e-10)
    return ex_f, ex2_f, sd_f, err_ex, err_ex2


def make_deep_bimodal_query_case() -> QueryCase:
    """1D asymmetric deep-barrier bimodal double-well (validated numerical quadrature enclosure)."""

    def _lp_vec(x: np.ndarray) -> np.ndarray:
        return -4.0 * (x * x - 1.0) ** 2 + 0.35 * x

    def logp_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(np.asarray(theta, dtype=np.float64).ravel()[0])
        lp = -4.0 * (x * x - 1.0) ** 2 + 0.35 * x
        g = -16.0 * x * (x * x - 1.0) + 0.35
        return float(lp), np.array([g], dtype=np.float64)

    ex, ex2, sd, err_ex, err_ex2 = _quadrature_1d_moments(_lp_vec, -3.5, 3.5)
    return QueryCase(
        case_id="deep_bimodal_quartic_1d",
        dim=1,
        logp_grad=logp_grad,
        queries=(
            CertifiedQuerySpec(
                "E_x",
                ex,
                scale=sd,
                mcse=err_ex,
                reference_source="numerical_quadrature",
                description="Posterior mean across deep barrier (1D quadrature reference)",
            ),
            CertifiedQuerySpec(
                "E_x2",
                ex2,
                scale=max(sd * sd, 1e-6),
                mcse=err_ex2,
                reference_source="numerical_quadrature",
                description="Second moment (1D quadrature reference)",
            ),
        ),
        description="Asymmetric deep double-well quartic where local MCMC traps in one mode.",
    )


def make_skewed_quartic_query_case() -> QueryCase:
    """2D coupled non-Gaussian skewed quartic with validated quadrature reference enclosures."""
    # Factorized in (x0, x1 | x0) via exact Gaussian conditional x1 | x0 ~ N(0.5 * x0^2, 0.5^2)
    s1 = 0.5

    def _lp_x0(x0: np.ndarray) -> np.ndarray:
        return -0.6 * (x0**4) + 0.8 * (x0**2) + 0.4 * x0

    ex0, ex02, sd0, err_x0, err_x02 = _quadrature_1d_moments(_lp_x0, -4.5, 4.5)
    ex1 = 0.5 * ex02
    err_x1 = 0.5 * err_x02
    # Var(x1) = E[Var(x1|x0)] + Var(E[x1|x0]) = s1^2 + 0.25 * (E[x0^4] - E[x0^2]^2)
    xs = np.linspace(-4.5, 4.5, 8001, dtype=np.float64)
    lps = _lp_x0(xs)
    w = np.exp(lps - float(np.max(lps)))
    w[0] *= 0.5
    w[-1] *= 0.5
    z = float(np.sum(w))
    ex04 = float(np.sum(w * (xs**4)) / z)
    sd1 = math.sqrt(max(s1 * s1 + 0.25 * (ex04 - ex02 * ex02), 1e-12))

    def logp_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        t = np.asarray(theta, dtype=np.float64)
        x0, x1 = float(t[0]), float(t[1])
        r1 = x1 - 0.5 * x0 * x0
        lp = -0.6 * (x0**4) + 0.8 * (x0**2) + 0.4 * x0 - 0.5 * (r1 / s1) ** 2
        g0 = -2.4 * (x0**3) + 1.6 * x0 + 0.4 + (r1 / (s1 * s1)) * x0
        g1 = -r1 / (s1 * s1)
        return float(lp), np.array([g0, g1], dtype=np.float64)

    return QueryCase(
        case_id="coupled_skewed_quartic_2d",
        dim=2,
        logp_grad=logp_grad,
        queries=(
            CertifiedQuerySpec(
                "E_x0",
                ex0,
                scale=sd0,
                mcse=err_x0,
                reference_source="numerical_quadrature",
            ),
            CertifiedQuerySpec(
                "E_x1",
                ex1,
                scale=sd1,
                mcse=err_x1,
                reference_source="numerical_quadrature",
            ),
        ),
        description="2D non-Gaussian skewed quartic with quadratic ridge conditional.",
    )


def make_heavy_tail_query_case() -> QueryCase:
    """2D heavy-tailed asymmetric Student-t mixture (nu=3.0) with exact analytical mean."""
    w = np.array([0.6, 0.4], dtype=np.float64)
    mus = np.array([[-1.5, 0.5], [2.0, -1.0]], dtype=np.float64)
    nu = 3.0
    ex = w[0] * mus[0] + w[1] * mus[1]
    # Component variance is nu/(nu-2) = 3.0
    var = 3.0 + w[0] * (mus[0] - ex) ** 2 + w[1] * (mus[1] - ex) ** 2
    sd = np.sqrt(var)

    def logp_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        t = np.asarray(theta, dtype=np.float64)
        d0 = t - mus[0]
        d1 = t - mus[1]
        q0 = float(np.dot(d0, d0))
        q1 = float(np.dot(d1, d1))
        lp0 = math.log(w[0]) - 0.5 * (nu + 2.0) * math.log1p(q0 / nu)
        lp1 = math.log(w[1]) - 0.5 * (nu + 2.0) * math.log1p(q1 / nu)
        lse = float(logsumexp([lp0, lp1]))
        r0 = math.exp(lp0 - lse)
        r1 = math.exp(lp1 - lse)
        g0 = -((nu + 2.0) / (nu + q0)) * d0
        g1 = -((nu + 2.0) / (nu + q1)) * d1
        return lse, r0 * g0 + r1 * g1

    return QueryCase(
        case_id="asymmetric_student_t_mix_2d",
        dim=2,
        logp_grad=logp_grad,
        queries=(
            CertifiedQuerySpec("E_x0", float(ex[0]), scale=float(sd[0])),
            CertifiedQuerySpec("E_x1", float(ex[1]), scale=float(sd[1])),
        ),
        description="Unbounded heavy-tailed Student-t(nu=3) mixture testing finite-moment query certification.",
    )


def build_queries_panel() -> tuple[QueryCase, ...]:
    """Return the certified posterior queries benchmark panel."""
    return (
        make_deep_bimodal_query_case(),
        make_skewed_quartic_query_case(),
        make_heavy_tail_query_case(),
    )


def evaluate_query_submission(case: QueryCase, sub: QuerySubmission) -> EvaluatedQueryRun:
    """Verify point estimates and zero-slack soundness of optional certified bounds."""
    if sub.status != "ok" or not math.isfinite(sub.wall_seconds) or sub.wall_seconds < 0.0:
        return EvaluatedQueryRun(
            case_id=sub.case_id,
            method_id=sub.method_id,
            run_id=sub.run_id,
            wall_seconds=sub.wall_seconds,
            status=sub.status,
            max_norm_err=math.inf,
            has_cert=bool(sub.bounds),
            cert_valid=None,
            max_cert_width_ratio=None,
            error=sub.error,
        )

    errs: list[float] = []
    for q in case.queries:
        if q.name not in sub.estimates:
            return EvaluatedQueryRun(
                case_id=sub.case_id,
                method_id=sub.method_id,
                run_id=sub.run_id,
                wall_seconds=sub.wall_seconds,
                status="invalid",
                max_norm_err=math.inf,
                has_cert=bool(sub.bounds),
                cert_valid=False if sub.bounds else None,
                max_cert_width_ratio=None,
                error=f"missing query estimate {q.name!r}",
            )
        val = float(sub.estimates[q.name])
        if not math.isfinite(val):
            return EvaluatedQueryRun(
                case_id=sub.case_id,
                method_id=sub.method_id,
                run_id=sub.run_id,
                wall_seconds=sub.wall_seconds,
                status="invalid",
                max_norm_err=math.inf,
                has_cert=bool(sub.bounds),
                cert_valid=False if sub.bounds else None,
                max_cert_width_ratio=None,
                error=f"non-finite estimate for {q.name!r}",
            )
        errs.append(abs(val - q.true_value) / max(q.scale, 1e-12))

    has_cert = sub.bounds is not None and len(sub.bounds) > 0
    cert_valid: bool | None = None
    max_width_ratio: float | None = None
    if has_cert:
        assert sub.bounds is not None
        widths: list[float] = []
        all_certifiable = True
        for q in case.queries:
            is_analytical = q.reference_source == "analytical" and q.mcse == 0.0
            is_validated_enc = (
                q.reference_source == "validated_enclosure"
                and q.ref_lb is not None
                and q.ref_ub is not None
                and math.isfinite(q.ref_lb)
                and math.isfinite(q.ref_ub)
                and q.ref_lb <= q.ref_ub
            )
            if not (is_analytical or is_validated_enc):
                all_certifiable = False
                continue
            if q.name not in sub.bounds:
                return EvaluatedQueryRun(
                    case_id=sub.case_id,
                    method_id=sub.method_id,
                    run_id=sub.run_id,
                    wall_seconds=sub.wall_seconds,
                    status="invalid",
                    max_norm_err=max(errs, default=0.0),
                    has_cert=True,
                    cert_valid=False,
                    max_cert_width_ratio=None,
                    error=f"incomplete certified bounds: missing {q.name!r}",
                )
            lb, ub = sub.bounds[q.name]
            lb_f, ub_f = float(lb), float(ub)
            if not (math.isfinite(lb_f) and math.isfinite(ub_f) and lb_f <= ub_f):
                return EvaluatedQueryRun(
                    case_id=sub.case_id,
                    method_id=sub.method_id,
                    run_id=sub.run_id,
                    wall_seconds=sub.wall_seconds,
                    status="invalid",
                    max_norm_err=max(errs, default=0.0),
                    has_cert=True,
                    cert_valid=False,
                    max_cert_width_ratio=None,
                    error=f"malformed query bound for {q.name!r}: [{lb_f:.12g}, {ub_f:.12g}]",
                )
            if is_analytical:
                # Zero-slack soundness check against exact analytical truth
                if not (lb_f <= q.true_value <= ub_f):
                    return EvaluatedQueryRun(
                        case_id=sub.case_id,
                        method_id=sub.method_id,
                        run_id=sub.run_id,
                        wall_seconds=sub.wall_seconds,
                        status="invalid",
                        max_norm_err=max(errs, default=0.0),
                        has_cert=True,
                        cert_valid=False,
                        max_cert_width_ratio=None,
                        error=f"unsound query bound for {q.name!r}: [{lb_f:.12g}, {ub_f:.12g}] misses {q.true_value:.12g}",
                    )
                widths.append((ub_f - lb_f) / max(q.scale, 1e-12))
            else:
                assert q.ref_lb is not None and q.ref_ub is not None
                # Provably unsound if [lb, ub] is disjoint from the validated reference enclosure
                if ub_f < q.ref_lb or lb_f > q.ref_ub:
                    return EvaluatedQueryRun(
                        case_id=sub.case_id,
                        method_id=sub.method_id,
                        run_id=sub.run_id,
                        wall_seconds=sub.wall_seconds,
                        status="invalid",
                        max_norm_err=max(errs, default=0.0),
                        has_cert=True,
                        cert_valid=False,
                        max_cert_width_ratio=None,
                        error=(
                            f"unsound query bound for {q.name!r}: [{lb_f:.12g}, {ub_f:.12g}] "
                            f"disjoint from validated enclosure [{q.ref_lb:.12g}, {q.ref_ub:.12g}]"
                        ),
                    )
                # Cannot award tightness tighter than the reference enclosure itself, and require enclosure
                if lb_f <= q.ref_lb and ub_f >= q.ref_ub:
                    eff_width = max(ub_f - lb_f, q.ref_ub - q.ref_lb)
                    widths.append(eff_width / max(q.scale, 1e-12))
                else:
                    all_certifiable = False
        if all_certifiable and len(widths) == len(case.queries):
            cert_valid = True
            max_width_ratio = max(widths, default=0.0)
        else:
            cert_valid = None
            max_width_ratio = None

    return EvaluatedQueryRun(
        case_id=sub.case_id,
        method_id=sub.method_id,
        run_id=sub.run_id,
        wall_seconds=sub.wall_seconds,
        status="ok",
        max_norm_err=max(errs, default=0.0),
        has_cert=has_cert,
        cert_valid=cert_valid,
        max_cert_width_ratio=max_width_ratio,
    )


DEFAULT_QUERY_OPEN_ENDED_CONFIG = OpenEndedConfig(reference_budget_s=1.0)


def score_queries_benchmark(
    cases: Sequence[QueryCase],
    submissions: Sequence[QuerySubmission],
    *,
    budgets: Sequence[BudgetSpec] = DEFAULT_QUERY_BUDGETS,
    rungs: Sequence[QueryRung] = DEFAULT_QUERY_RUNGS,
    open_ended_config: OpenEndedConfig = DEFAULT_QUERY_OPEN_ENDED_CONFIG,
) -> QueryScorecard:
    """Score direct & certified posterior query submissions with S(b, r) + OpenEndedScore."""
    case_map = {c.case_id: c for c in cases}
    total_w = sum(c.weight for c in cases)
    if total_w <= 0.0:
        raise ValueError("total case weight must be positive")
    methods = tuple(dict.fromkeys(s.method_id for s in submissions))

    eval_by_mc: dict[tuple[str, str], list[EvaluatedQueryRun]] = {}
    eval_all: list[EvaluatedQueryRun] = []
    open_runs: list[OpenEndedRunScore] = []
    std_tol = next((r.max_norm_err for r in rungs if r.name == "Standard"), rungs[len(rungs) // 2].max_norm_err)

    for sub in submissions:
        if sub.case_id not in case_map:
            raise ValueError(f"unknown query case_id={sub.case_id!r}")
        c_spec = case_map[sub.case_id]
        ev = evaluate_query_submission(c_spec, sub)
        eval_all.append(ev)
        eval_by_mc.setdefault((sub.method_id, sub.case_id), []).append(ev)
        ref_mcse_ratio = (
            max((q.mcse / max(q.scale, 1e-12) for q in c_spec.queries), default=0.0)
            / max(std_tol, 1e-12)
        )
        open_runs.append(
            score_open_ended_run(
                case_id=ev.case_id,
                method_id=ev.method_id,
                run_id=ev.run_id,
                status=ev.status,
                wall_seconds=ev.wall_seconds,
                normalized_error=(ev.max_norm_err / std_tol) if math.isfinite(ev.max_norm_err) else None,
                ref_mcse_ratio=ref_mcse_ratio,
                n_grad=sub.oracle_counts.get("n_grad"),
                cert_valid=ev.cert_valid,
                cert_width_ratio=(ev.max_cert_width_ratio / std_tol) if ev.max_cert_width_ratio is not None else None,
                config=open_ended_config,
            )
        )

    s_table: dict[tuple[str, str, str], float] = {}
    avg_s: dict[tuple[str, str], float] = {}
    b_w_sum = sum(b.weight for b in budgets)
    for m in methods:
        for r in rungs:
            wsum = 0.0
            for b in budgets:
                sc = 0.0
                for c in cases:
                    runs = eval_by_mc.get((m, c.case_id), [])
                    if not runs:
                        continue
                    n_pass = sum(
                        1
                        for ev in runs
                        if ev.status == "ok"
                        and ev.cert_valid is not False
                        and ev.wall_seconds <= b.max_seconds
                        and ev.max_norm_err <= r.max_norm_err
                    )
                    sc += (c.weight / total_w) * (n_pass / len(runs))
                s_table[(m, r.name, b.name)] = float(sc)
                wsum += b.weight * sc
            avg_s[(m, r.name)] = float(wsum / b_w_sum)

    violations = {
        m: sum(1 for ev in eval_all if ev.method_id == m and ev.has_cert and ev.cert_valid is False)
        for m in methods
    }
    oe = aggregate_open_ended(
        methods,
        {c.case_id: c.weight for c in cases},
        open_runs,
        config=open_ended_config,
    )
    return QueryScorecard(
        budgets=tuple(budgets),
        rungs=tuple(rungs),
        methods=methods,
        s_table=s_table,
        avg_s=avg_s,
        evaluated_runs=tuple(eval_all),
        cert_violations_by_method=violations,
        open_ended=oe,
    )
