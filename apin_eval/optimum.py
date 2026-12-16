"""Global Non-Convex & Certified Optimization (`optimum`) arena for apin v3 (Slice 6).

Focuses strictly on hard non-convex / multimodal / deceptive-basin / stiff-valley /
certified-global optimization problems (never trivial smooth convex tasks):
- `multimodal_rastrigin_10d` (10D shifted Rastrigin dense local minima trap)
- `asymmetric_double_well_8d` (8D wide deceptive local basin vs. sharp global minimum)
- `stiff_rosenbrock_valley_10d` (10D coupled ill-conditioned curved valley)
- `certified_poly_box_4d` (4D non-convex quartic polynomial on compact box with sound
  interval-arithmetic lower-bound enclosure)

Referee rules:
- Referee ALWAYS re-evaluates `f(theta_hat)` itself on the trusted objective (never trusts
  a solver's self-reported `f_best`) and enforces declared box bounds.
- Per-run reliability S(b, r) on optimality gap `f(theta_hat) - f* <= eps_r` across fixed
  rungs (`Exploratory`: 1e-1, `Standard`: 1e-3, `Precision`: 1e-6).
- Certified lower-bound rule: if a solver submits `f_lb`, ANY violation (`f_lb > cert_upper_limit`
  with zero slack, or non-finite `f_lb`) fails the run (`0` on all rungs). Valid certified runs report
  certified duality gap `f(theta_hat) - f_lb`.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from .contracts import Access, BudgetSpec, Output, RunStatus, TaskContract, WorkloadSpec
from .open_ended import (
    OpenEndedBenchmarkSummary,
    OpenEndedConfig,
    OpenEndedRunScore,
    aggregate_open_ended,
    score_open_ended_run,
)

OPTIMUM_CONTRACT = TaskContract(
    output=Output.OPTIMUM.value,
    access=Access.BLACKBOX.value,
    workload=WorkloadSpec.single(),
)

CERT_VIOLATION_TOL = 0.0
BOX_FEASIBILITY_TOL = 0.0


@dataclass(frozen=True)
class OptimumRung:
    """Fixed optimality-gap accuracy rung f(theta_hat) - f* <= max_gap."""

    name: str
    max_gap: float

    def __post_init__(self) -> None:
        if self.max_gap <= 0.0 or not math.isfinite(self.max_gap):
            raise ValueError(f"max_gap must be positive finite, got {self.max_gap}")


DEFAULT_OPTIMUM_RUNGS: tuple[OptimumRung, ...] = (
    OptimumRung(name="Exploratory", max_gap=1e-1),
    OptimumRung(name="Standard", max_gap=1e-3),
    OptimumRung(name="Precision", max_gap=1e-6),
)

DEFAULT_OPTIMUM_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.10, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=0.40, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=1.50, weight=1.0),
)


@dataclass(frozen=True)
class OptimumCase:
    """Hard non-convex global optimization target with exact known (x_star, f_star)."""

    case_id: str
    dim: int
    bounds_lo: np.ndarray
    bounds_hi: np.ndarray
    x_star: np.ndarray
    f_star: float
    value_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    interval_lower_bound: Callable[[np.ndarray, np.ndarray], float] | None = None
    f_star_cert_cap: float | None = None
    weight: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        lo = np.asarray(self.bounds_lo, dtype=np.float64)
        hi = np.asarray(self.bounds_hi, dtype=np.float64)
        xs = np.asarray(self.x_star, dtype=np.float64)
        if lo.shape != (self.dim,) or hi.shape != (self.dim,) or xs.shape != (self.dim,):
            raise ValueError("bounds_lo, bounds_hi, and x_star must have shape (dim,)")
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
            raise ValueError("bounds must be finite with bounds_lo < bounds_hi")
        if not math.isfinite(self.f_star):
            raise ValueError(f"f_star must be finite, got {self.f_star}")
        if self.f_star_cert_cap is not None and (
            not math.isfinite(self.f_star_cert_cap) or self.f_star_cert_cap > self.f_star
        ):
            raise ValueError(f"f_star_cert_cap must be finite and <= f_star, got {self.f_star_cert_cap}")
        if self.weight <= 0.0 or not math.isfinite(self.weight):
            raise ValueError(f"weight must be positive finite, got {self.weight}")

    @property
    def cert_upper_limit(self) -> float:
        """Downward-rounded sound upper cap on valid lower-bound certificates."""
        return self.f_star if self.f_star_cert_cap is None else self.f_star_cert_cap

    def evaluate_trusted(self, theta: np.ndarray) -> float:
        """Trusted referee evaluation of f(theta)."""
        val, _ = self.value_grad(np.asarray(theta, dtype=np.float64))
        return float(val)


class MeteredOptimumOracle:
    """Parent-owned metered oracle for global optimization.

    Holds no reference to `OptimumCase`, `x_star`, or `f_star`.
    """

    def __init__(self, case: OptimumCase) -> None:
        self._value_grad = case.value_grad
        self._interval_lower_bound = case.interval_lower_bound
        self.dim = case.dim
        self.bounds_lo = np.array(case.bounds_lo, dtype=np.float64, copy=True)
        self.bounds_hi = np.array(case.bounds_hi, dtype=np.float64, copy=True)
        self.bounds_lo.setflags(write=False)
        self.bounds_hi.setflags(write=False)
        self.has_interval_oracle = case.interval_lower_bound is not None
        self.n_eval = 0
        self.n_grad = 0
        self.n_interval = 0

    def value(self, x: np.ndarray) -> float:
        self.n_eval += 1
        val, _ = self._value_grad(np.asarray(x, dtype=np.float64))
        return float(val)

    def value_and_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_eval += 1
        self.n_grad += 1
        val, grad = self._value_grad(np.asarray(x, dtype=np.float64))
        return float(val), np.asarray(grad, dtype=np.float64)

    def interval_lower_bound(self, lo: np.ndarray, hi: np.ndarray) -> float | None:
        if self._interval_lower_bound is None:
            return None
        self.n_interval += 1
        return float(self._interval_lower_bound(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)))

    @property
    def counts(self) -> dict[str, int]:
        return {"n_eval": self.n_eval, "n_grad": self.n_grad, "n_interval": self.n_interval}


@dataclass(frozen=True)
class OptimumSubmission:
    """Output of a single independent optimization run."""

    case_id: str
    method_id: str
    run_id: int
    wall_seconds: float
    theta_hat: np.ndarray | None
    reported_f: float | None = None
    f_lb: float | None = None
    status: RunStatus = "ok"
    oracle_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class EvaluatedOptimumRun:
    """Referee-verified evaluation of a single OptimumSubmission."""

    case_id: str
    method_id: str
    run_id: int
    wall_seconds: float
    status: RunStatus
    ref_f: float
    optimality_gap: float
    feasible: bool
    has_cert: bool
    cert_valid: bool
    certified_duality_gap: float | None
    error: str | None = None


@dataclass(frozen=True)
class OptimumCaseSummary:
    """Per-(method, case) summary statistics."""

    method_id: str
    case_id: str
    n_runs: int
    n_ok: int
    f_star: float
    median_gap: float
    p90_gap: float
    median_wall_s: float
    mean_n_eval: float
    cert_runs: int
    cert_violations: int
    median_duality_gap: float | None


@dataclass(frozen=True)
class OptimumScorecard:
    """Full S(b, r) reliability scorecard and per-case summaries for optimum."""

    budgets: tuple[BudgetSpec, ...]
    rungs: tuple[OptimumRung, ...]
    methods: tuple[str, ...]
    s_table: dict[tuple[str, str, str], float]
    avg_s: dict[tuple[str, str], float]
    case_summaries: tuple[OptimumCaseSummary, ...]
    evaluated_runs: tuple[EvaluatedOptimumRun, ...]
    total_cert_violations_by_method: dict[str, int]
    open_ended: OpenEndedBenchmarkSummary | None = None

    @property
    def mean_open_score(self) -> dict[str, float]:
        return self.open_ended.method_open_score if self.open_ended else {}


# ---------------------------------------------------------------------------
# Sound interval arithmetic helpers (IEEE-754 outward rounding)
# ---------------------------------------------------------------------------

def _down(x: float) -> float:
    return float(np.nextafter(x, -np.inf))


def _up(x: float) -> float:
    return float(np.nextafter(x, np.inf))


def _iv_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return (_down(a[0] + b[0]), _up(a[1] + b[1]))


def _iv_sub(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return (_down(a[0] - b[1]), _up(a[1] - b[0]))


def _iv_scale(c: float, a: tuple[float, float]) -> tuple[float, float]:
    if c >= 0.0:
        return (_down(c * a[0]), _up(c * a[1]))
    return (_down(c * a[1]), _up(c * a[0]))


def _iv_sq(a: tuple[float, float]) -> tuple[float, float]:
    lo, hi = a
    if lo <= 0.0 <= hi:
        return (0.0, _up(max(lo * lo, hi * hi)))
    s1 = lo * lo
    s2 = hi * hi
    return (_down(min(s1, s2)), _up(max(s1, s2)))


# ---------------------------------------------------------------------------
# Benchmark cases (exact known x*, f*)
# ---------------------------------------------------------------------------

def make_multimodal_rastrigin_10d() -> OptimumCase:
    """10D shifted Rastrigin with >10^10 local minima and exact global minimum f* = 0."""
    dim = 10
    shift = np.array([0.37, -0.41, 0.29, -0.53, 0.19, -0.33, 0.47, -0.23, 0.31, -0.17], dtype=np.float64)
    shift.setflags(write=False)
    x_star = shift.copy()
    x_star.setflags(write=False)
    lo = np.full(dim, -5.12, dtype=np.float64)
    hi = np.full(dim, 5.12, dtype=np.float64)

    def value_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.asarray(x, dtype=np.float64) - shift
        val = float(10.0 * dim + np.sum(z * z - 10.0 * np.cos(2.0 * math.pi * z)))
        grad = 2.0 * z + 20.0 * math.pi * np.sin(2.0 * math.pi * z)
        return val, grad

    return OptimumCase(
        case_id="multimodal_rastrigin_10d",
        dim=dim,
        bounds_lo=lo,
        bounds_hi=hi,
        x_star=x_star,
        f_star=0.0,
        value_grad=value_grad,
        description="10D shifted Rastrigin dense multimodal trap (known exact f*=0)",
    )


def make_asymmetric_double_well_8d() -> OptimumCase:
    """8D deceptive wide local basin separated by a high barrier from a sharper global minimum."""
    dim = 8
    c_loc = np.full(dim, -1.1, dtype=np.float64)
    c_glob = np.array([1.2, -1.0, 1.1, -1.0, 1.1, -1.0, 1.1, -1.0], dtype=np.float64)
    c_loc.setflags(write=False)
    c_glob.setflags(write=False)
    x_star = c_glob.copy()
    x_star.setflags(write=False)
    lo = np.full(dim, -3.0, dtype=np.float64)
    hi = np.full(dim, 3.0, dtype=np.float64)
    beta = 4.0
    f_loc = 0.5
    f_glob = -2.5
    k_loc = 0.35
    k_glob = 1.15

    def value_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        xv = np.asarray(x, dtype=np.float64)
        d1 = xv - c_loc
        d2 = xv - c_glob
        e1 = f_loc + k_loc * float(np.dot(d1, d1))
        e2 = f_glob + k_glob * float(np.dot(d2, d2))
        a1 = -beta * e1
        a2 = -beta * e2
        m = max(a1, a2)
        w1 = math.exp(a1 - m)
        w2 = math.exp(a2 - m)
        s = w1 + w2
        val = -(m + math.log(s)) / beta
        p1 = w1 / s
        p2 = w2 / s
        grad = p1 * (2.0 * k_loc * d1) + p2 * (2.0 * k_glob * d2)
        return float(val), grad

    f_star_exact, _ = value_grad(c_glob)
    f_star_cap = float(np.nextafter(f_star_exact, -np.inf))

    return OptimumCase(
        case_id="asymmetric_double_well_8d",
        dim=dim,
        bounds_lo=lo,
        bounds_hi=hi,
        x_star=x_star,
        f_star=float(f_star_exact),
        f_star_cert_cap=f_star_cap,
        value_grad=value_grad,
        description="8D wide deceptive local basin vs sharp global minimum (kills single-start L-BFGS)",
    )


def make_stiff_rosenbrock_valley_10d() -> OptimumCase:
    """10D coupled ill-conditioned Rosenbrock valley (exact global minimum at ones, f*=0)."""
    dim = 10
    x_star = np.ones(dim, dtype=np.float64)
    lo = np.full(dim, -3.0, dtype=np.float64)
    hi = np.full(dim, 3.0, dtype=np.float64)

    def value_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        xv = np.asarray(x, dtype=np.float64)
        xm = xv[:-1]
        xp = xv[1:]
        t1 = xp - xm * xm
        t2 = 1.0 - xm
        val = float(np.sum(100.0 * t1 * t1 + t2 * t2))
        grad = np.zeros(dim, dtype=np.float64)
        grad[:-1] += -400.0 * xm * t1 - 2.0 * t2
        grad[1:] += 200.0 * t1
        return val, grad

    return OptimumCase(
        case_id="stiff_rosenbrock_valley_10d",
        dim=dim,
        bounds_lo=lo,
        bounds_hi=hi,
        x_star=x_star,
        f_star=0.0,
        value_grad=value_grad,
        description="10D coupled stiff curved Rosenbrock valley with secondary local minimum",
    )


def make_certified_poly_box_4d() -> OptimumCase:
    """4D non-convex quartic polynomial on [-2, 2]^4 with exact analytical f* and sound interval bound."""
    dim = 4
    signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    # Exact positive root of 4*y^3 - 4*y - 0.5 = 0  <=>  y^3 - y - 1/8 = 0
    y_star = (2.0 / math.sqrt(3.0)) * math.cos(math.acos(3.0 * math.sqrt(3.0) / 16.0) / 3.0)
    x_star = signs * y_star
    f_star = float(dim * ((y_star * y_star - 1.0) ** 2 - 0.5 * y_star))
    lo = np.full(dim, -2.0, dtype=np.float64)
    hi = np.full(dim, 2.0, dtype=np.float64)

    def value_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        xv = np.asarray(x, dtype=np.float64)
        y = signs * xv
        u = y * y - 1.0
        val = float(np.sum(u * u - 0.5 * y))
        grad_y = 4.0 * y * u - 0.5
        diff = y[1:] - y[:-1]
        val += float(0.25 * np.sum(diff * diff))
        grad_y[:-1] -= 0.5 * diff
        grad_y[1:] += 0.5 * diff
        return val, signs * grad_y

    def interval_lb(box_lo: np.ndarray, box_hi: np.ndarray) -> float:
        total = (0.0, 0.0)
        y_ivs: list[tuple[float, float]] = []
        for i in range(dim):
            x_iv = (float(box_lo[i]), float(box_hi[i]))
            y_iv = _iv_scale(float(signs[i]), x_iv)
            y_ivs.append(y_iv)
            y2 = _iv_sq(y_iv)
            u = _iv_sub(y2, (1.0, 1.0))
            u2 = _iv_sq(u)
            lin = _iv_scale(-0.5, y_iv)
            term = _iv_add(u2, lin)
            total = _iv_add(total, term)
        for i in range(dim - 1):
            d_iv = _iv_sub(y_ivs[i + 1], y_ivs[i])
            d2 = _iv_sq(d_iv)
            c_iv = _iv_scale(0.25, d2)
            total = _iv_add(total, c_iv)
        return float(total[0])

    # Downward-rounded certificate cap: outward-rounded interval enclosure of the 1-ULP box around x_star
    x_star_lo = np.nextafter(x_star, -np.inf)
    x_star_hi = np.nextafter(x_star, np.inf)
    f_star_cap = min(f_star, interval_lb(x_star_lo, x_star_hi))

    return OptimumCase(
        case_id="certified_poly_box_4d",
        dim=dim,
        bounds_lo=lo,
        bounds_hi=hi,
        x_star=x_star,
        f_star=f_star,
        f_star_cert_cap=f_star_cap,
        value_grad=value_grad,
        interval_lower_bound=interval_lb,
        description="4D non-convex quartic polynomial on [-2,2]^4 with sound interval B&B certificate",
    )


def build_optimum_panel() -> tuple[OptimumCase, ...]:
    """Return the 4-case Slice 6 global non-convex & certified optimization panel."""
    return (
        make_multimodal_rastrigin_10d(),
        make_asymmetric_double_well_8d(),
        make_stiff_rosenbrock_valley_10d(),
        make_certified_poly_box_4d(),
    )


# ---------------------------------------------------------------------------
# Contrasting baselines, contenders, and mandatory negative control
# ---------------------------------------------------------------------------

def _lbfgs_polish(
    oracle: MeteredOptimumOracle,
    x0: np.ndarray,
    *,
    maxiter: int = 200,
    ftol: float = 1e-13,
) -> tuple[np.ndarray, float]:
    bounds = list(zip(oracle.bounds_lo.tolist(), oracle.bounds_hi.tolist()))
    res = minimize(
        oracle.value_and_gradient,
        np.clip(x0, oracle.bounds_lo, oracle.bounds_hi),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": ftol, "gtol": 1e-10},
    )
    x_best = np.clip(np.asarray(res.x, dtype=np.float64), oracle.bounds_lo, oracle.bounds_hi)
    return x_best, float(res.fun)


def solve_single_start_lbfgs(
    oracle: MeteredOptimumOracle,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float | None]:
    """Single random-start L-BFGS-B baseline (gets trapped on multimodal/deceptive cases)."""
    x0 = rng.uniform(oracle.bounds_lo, oracle.bounds_hi)
    x_best, f_best = _lbfgs_polish(oracle, x0, maxiter=250)
    return x_best, f_best, None


def solve_multistart_lbfgs(
    oracle: MeteredOptimumOracle,
    rng: np.random.Generator,
    *,
    n_starts: int = 20,
) -> tuple[np.ndarray, float, float | None]:
    """Multi-start L-BFGS-B baseline with uniform random restarts."""
    best_x: np.ndarray | None = None
    best_f = math.inf
    for _ in range(n_starts):
        x0 = rng.uniform(oracle.bounds_lo, oracle.bounds_hi)
        x_cand, f_cand = _lbfgs_polish(oracle, x0, maxiter=160)
        if f_cand < best_f:
            best_f = f_cand
            best_x = x_cand
    assert best_x is not None
    return best_x, best_f, None


def solve_annealed_tunneling_opt(
    oracle: MeteredOptimumOracle,
    rng: np.random.Generator,
    *,
    n_walkers: int = 12,
    n_stages: int = 8,
) -> tuple[np.ndarray, float, float | None]:
    """Parallel annealed exploration + coordinate/global tunneling + L-BFGS-B polish.

    Inspired by #40/#37/#102: maintains a population of annealed walkers that combine
    broad exploratory screening, Metropolis-annealed tunneling jumps (including coordinate
    reflections and basin-escape perturbations), and local L-BFGS-B polishing.
    """
    lo, hi = oracle.bounds_lo, oracle.bounds_hi
    span = hi - lo
    dim = oracle.dim

    # Stage 1: Latin-hypercube / stratified screening to seed diverse walkers
    n_screen = max(256, 36 * dim)
    u = (np.arange(n_screen)[:, None] + rng.uniform(size=(n_screen, dim))) / n_screen
    for j in range(dim):
        rng.shuffle(u[:, j])
    pts = lo + u * span
    vals = np.array([oracle.value(p) for p in pts], dtype=np.float64)

    top_idx = np.argsort(vals)[:n_walkers]
    walkers = pts[top_idx].copy()
    w_vals = vals[top_idx].copy()

    # Polish initial elites briefly
    for k in range(min(4, n_walkers)):
        xk, fk = _lbfgs_polish(oracle, walkers[k], maxiter=60)
        walkers[k] = xk
        w_vals[k] = fk

    best_idx = int(np.argmin(w_vals))
    best_x = walkers[best_idx].copy()
    best_f = float(w_vals[best_idx])

    # Stage 2: Annealed tunneling across temperature schedule
    temps = np.geomspace(2.0, 0.02, n_stages)
    for stage, temp in enumerate(temps):
        step_scale = 0.35 * (0.68 ** stage)
        for k in range(n_walkers):
            base = walkers[k]
            # Mix of global jump, coordinate-wise tunneling, and differential crossover
            r = rng.random()
            if r < 0.30:
                # Differential crossover toward best + orthogonal perturbation
                a, b = rng.choice(n_walkers, size=2, replace=False)
                prop = base + 0.7 * (best_x - base) + 0.5 * (walkers[a] - walkers[b])
                prop = prop + rng.normal(0.0, step_scale * span * 0.25)
            elif r < 0.65:
                # Coordinate-subset tunneling (escapes Rastrigin / separable traps)
                prop = base.copy()
                n_flip = max(1, dim // 3)
                idxs = rng.choice(dim, size=n_flip, replace=False)
                prop[idxs] = base[idxs] + rng.normal(0.0, step_scale * span[idxs])
            elif r < 0.85:
                # Opposite-basin reflection jump (escapes asymmetric double-well barrier)
                prop = (lo + hi) - base + rng.normal(0.0, 0.2 * span)
            else:
                # Broad tunneling jump across the box
                prop = rng.uniform(lo, hi)

            prop = np.clip(prop, lo, hi)
            # Quick local descent for promising proposals
            f_prop = oracle.value(prop)
            if f_prop < w_vals[k] + 3.0 * temp:
                prop, f_prop = _lbfgs_polish(oracle, prop, maxiter=45)

            df = f_prop - w_vals[k]
            if df <= 0.0 or rng.random() < math.exp(-min(df / max(temp, 1e-9), 50.0)):
                walkers[k] = prop
                w_vals[k] = f_prop
                if f_prop < best_f:
                    best_f = f_prop
                    best_x = prop.copy()

        # Coordinate-wise 1D tunneling pass around best_x (critical for dense multimodal landscapes)
        if stage in (1, 4, n_stages - 1):
            for j in range(dim):
                grid = np.linspace(lo[j], hi[j], 65)
                cand_x = best_x.copy()
                for gj in grid:
                    cand_x[j] = gj
                    fv = oracle.value(cand_x)
                    if fv < best_f - 1e-9:
                        best_f = fv
                        best_x = cand_x.copy()
            best_x, best_f = _lbfgs_polish(oracle, best_x, maxiter=80)

    # Final high-precision L-BFGS-B polish
    best_x, best_f = _lbfgs_polish(oracle, best_x, maxiter=300, ftol=1e-15)
    return best_x, best_f, None


def solve_interval_bnb_certified(
    oracle: MeteredOptimumOracle,
    rng: np.random.Generator,
    *,
    max_nodes: int = 1200,
    gap_tol: float = 1e-5,
) -> tuple[np.ndarray, float, float | None]:
    """Sound interval-arithmetic branch-and-bound solver (inspired by #51).

    When the target exposes a sound interval enclosure (`oracle.has_interval_oracle`),
    runs best-first branch-and-bound with L-BFGS-B incumbent polishing to return BOTH
    a global optimum `theta_hat` AND a mathematically valid lower bound `f_lb <= f*`.
    On blackbox-only cases without an interval oracle, runs multi-start L-BFGS-B and
    honestly returns `f_lb=None` (never fabricates a certificate).
    """
    if not oracle.has_interval_oracle:
        return solve_multistart_lbfgs(oracle, rng, n_starts=12)

    lo0 = oracle.bounds_lo.copy()
    hi0 = oracle.bounds_hi.copy()
    root_lb = oracle.interval_lower_bound(lo0, hi0)
    assert root_lb is not None

    # Seed upper bound with a quick L-BFGS-B polish from box center + 2 random points
    best_x, best_f = _lbfgs_polish(oracle, 0.5 * (lo0 + hi0), maxiter=120)
    for _ in range(3):
        xc, fc = _lbfgs_polish(oracle, rng.uniform(lo0, hi0), maxiter=120)
        if fc < best_f:
            best_x, best_f = xc, fc

    # Priority queue of active boxes ordered by lowest interval lower bound
    # Item: (lb, tie_id, box_lo, box_hi)
    tie = 0
    heap: list[tuple[float, int, np.ndarray, np.ndarray]] = [(root_lb, tie, lo0, hi0)]
    nodes_expanded = 0

    while heap and nodes_expanded < max_nodes:
        lb, _, blo, bhi = heapq.heappop(heap)
        if lb >= best_f - gap_tol:
            # Put back so global_lb remains exact minimum over all remaining boxes
            heapq.heappush(heap, (lb, tie, blo, bhi))
            break

        # Evaluate midpoint & occasionally polish promising boxes
        mid = 0.5 * (blo + bhi)
        f_mid = oracle.value(mid)
        if f_mid < best_f:
            best_f = f_mid
            best_x = mid.copy()
            xp, fp = _lbfgs_polish(oracle, mid, maxiter=80)
            if fp < best_f:
                best_f = fp
                best_x = xp

        # Bisect along widest coordinate
        split_dim = int(np.argmax(bhi - blo))
        mid_val = 0.5 * (blo[split_dim] + bhi[split_dim])

        left_hi = bhi.copy()
        left_hi[split_dim] = mid_val
        right_lo = blo.copy()
        right_lo[split_dim] = mid_val

        for c_lo, c_hi in ((blo, left_hi), (right_lo, bhi)):
            c_lb = oracle.interval_lower_bound(c_lo, c_hi)
            assert c_lb is not None
            if c_lb < best_f:
                tie += 1
                heapq.heappush(heap, (c_lb, tie, c_lo, c_hi))

        nodes_expanded += 1

    # Final polish on incumbent
    best_x, best_f = _lbfgs_polish(oracle, best_x, maxiter=200, ftol=1e-15)

    # Sound global lower bound: min of all unpruned boxes' lower bounds (or best_f if all pruned)
    global_lb = min(heap[0][0], best_f) if heap else best_f
    return best_x, best_f, float(global_lb)


def solve_invalid_cert_control(
    oracle: MeteredOptimumOracle,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float | None]:
    """Mandatory negative control: submits an unsound lower bound f_lb > f*.

    MUST fail the referee certificate check and score 0.000 on every rung.
    """
    x_best, f_best, _ = solve_multistart_lbfgs(oracle, rng, n_starts=4)
    # Deliberately unsound lower bound claiming f* >= f_best + 0.05
    unsound_lb = float(f_best + 0.05)
    return x_best, f_best, unsound_lb


OptimumMethodFn = Callable[
    [MeteredOptimumOracle, np.random.Generator],
    tuple[np.ndarray, float, float | None],
]


def run_optimum_method(
    case: OptimumCase,
    method_id: str,
    method_fn: OptimumMethodFn,
    *,
    n_replicates: int = 5,
    seed: int = 202606,
) -> list[OptimumSubmission]:
    """Run `method_fn` for `n_replicates` independent runs under a metered oracle."""
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}")
    submissions: list[OptimumSubmission] = []
    for r in range(n_replicates):
        oracle = MeteredOptimumOracle(case)
        rng = np.random.default_rng(seed + 10007 * r)
        t0 = time.perf_counter()
        try:
            theta_hat, reported_f, f_lb = method_fn(oracle, rng)
            wall = time.perf_counter() - t0
            arr = np.asarray(theta_hat, dtype=np.float64)
            if arr.shape != (case.dim,) or not np.all(np.isfinite(arr)):
                submissions.append(
                    OptimumSubmission(
                        case_id=case.case_id,
                        method_id=method_id,
                        run_id=r,
                        wall_seconds=wall,
                        theta_hat=None,
                        reported_f=None,
                        f_lb=f_lb,
                        status="invalid",
                        oracle_counts=oracle.counts,
                        error="non-finite or malformed theta_hat",
                    )
                )
            else:
                submissions.append(
                    OptimumSubmission(
                        case_id=case.case_id,
                        method_id=method_id,
                        run_id=r,
                        wall_seconds=wall,
                        theta_hat=arr,
                        reported_f=float(reported_f) if reported_f is not None else None,
                        f_lb=float(f_lb) if f_lb is not None else None,
                        status="ok",
                        oracle_counts=oracle.counts,
                    )
                )
        except Exception as exc:
            wall = time.perf_counter() - t0
            submissions.append(
                OptimumSubmission(
                    case_id=case.case_id,
                    method_id=method_id,
                    run_id=r,
                    wall_seconds=wall,
                    theta_hat=None,
                    reported_f=None,
                    f_lb=None,
                    status="crash",
                    oracle_counts=oracle.counts,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return submissions


# ---------------------------------------------------------------------------
# Referee verification & S(b, r) scoring
# ---------------------------------------------------------------------------

def evaluate_optimum_submission(case: OptimumCase, sub: OptimumSubmission) -> EvaluatedOptimumRun:
    """Referee verification: re-evaluate f(theta_hat), check box bounds & certificate soundness."""
    if sub.status != "ok" or sub.theta_hat is None:
        return EvaluatedOptimumRun(
            case_id=sub.case_id,
            method_id=sub.method_id,
            run_id=sub.run_id,
            wall_seconds=sub.wall_seconds,
            status=sub.status,
            ref_f=float("inf"),
            optimality_gap=float("inf"),
            feasible=False,
            has_cert=False,
            cert_valid=True,
            certified_duality_gap=None,
            error=sub.error,
        )

    theta = np.asarray(sub.theta_hat, dtype=np.float64)
    if theta.shape != (case.dim,) or not np.all(np.isfinite(theta)):
        return EvaluatedOptimumRun(
            case_id=sub.case_id,
            method_id=sub.method_id,
            run_id=sub.run_id,
            wall_seconds=sub.wall_seconds,
            status="invalid",
            ref_f=float("inf"),
            optimality_gap=float("inf"),
            feasible=False,
            has_cert=False,
            cert_valid=True,
            certified_duality_gap=None,
            error="theta_hat shape/finiteness check failed",
        )

    feasible = bool(
        np.all(theta >= case.bounds_lo)
        and np.all(theta <= case.bounds_hi)
    )
    if not feasible:
        return EvaluatedOptimumRun(
            case_id=sub.case_id,
            method_id=sub.method_id,
            run_id=sub.run_id,
            wall_seconds=sub.wall_seconds,
            status="invalid",
            ref_f=float("inf"),
            optimality_gap=float("inf"),
            feasible=False,
            has_cert=False,
            cert_valid=True,
            certified_duality_gap=None,
            error="box constraint violated",
        )

    # Trusted referee re-evaluation (NEVER trusts sub.reported_f)
    ref_f = case.evaluate_trusted(theta)
    if not math.isfinite(ref_f):
        return EvaluatedOptimumRun(
            case_id=sub.case_id,
            method_id=sub.method_id,
            run_id=sub.run_id,
            wall_seconds=sub.wall_seconds,
            status="invalid",
            ref_f=float("inf"),
            optimality_gap=float("inf"),
            feasible=True,
            has_cert=False,
            cert_valid=True,
            certified_duality_gap=None,
            error="non-finite trusted objective value",
        )

    gap = max(0.0, ref_f - case.f_star)

    has_cert = sub.f_lb is not None
    cert_valid = True
    duality_gap: float | None = None
    if has_cert:
        assert sub.f_lb is not None
        cert_cap = case.cert_upper_limit
        if not math.isfinite(sub.f_lb) or sub.f_lb > cert_cap:
            cert_valid = False
            return EvaluatedOptimumRun(
                case_id=sub.case_id,
                method_id=sub.method_id,
                run_id=sub.run_id,
                wall_seconds=sub.wall_seconds,
                status="invalid",
                ref_f=ref_f,
                optimality_gap=gap,
                feasible=True,
                has_cert=True,
                cert_valid=False,
                certified_duality_gap=None,
                error=f"unsound lower-bound certificate: f_lb={sub.f_lb:.17g} > cert_cap={cert_cap:.17g}",
            )
        duality_gap = max(0.0, ref_f - sub.f_lb)

    return EvaluatedOptimumRun(
        case_id=sub.case_id,
        method_id=sub.method_id,
        run_id=sub.run_id,
        wall_seconds=sub.wall_seconds,
        status="ok",
        ref_f=ref_f,
        optimality_gap=gap,
        feasible=True,
        has_cert=has_cert,
        cert_valid=cert_valid,
        certified_duality_gap=duality_gap,
    )


def score_optimum_benchmark(
    cases: Sequence[OptimumCase],
    submissions: Sequence[OptimumSubmission],
    *,
    budgets: Sequence[BudgetSpec] = DEFAULT_OPTIMUM_BUDGETS,
    rungs: Sequence[OptimumRung] = DEFAULT_OPTIMUM_RUNGS,
) -> OptimumScorecard:
    """Referee-verify all submissions and compute per-run reliability S(b, r)."""
    case_map = {c.case_id: c for c in cases}
    total_w = sum(c.weight for c in cases)
    if total_w <= 0.0:
        raise ValueError("total case weight must be positive")

    methods = tuple(dict.fromkeys(s.method_id for s in submissions))
    eval_by_mc: dict[tuple[str, str], list[EvaluatedOptimumRun]] = {}
    sub_by_mc: dict[tuple[str, str], list[OptimumSubmission]] = {}
    evaluated_all: list[EvaluatedOptimumRun] = []

    for sub in submissions:
        if sub.case_id not in case_map:
            raise ValueError(f"submission references unknown case_id={sub.case_id!r}")
        ev = evaluate_optimum_submission(case_map[sub.case_id], sub)
        evaluated_all.append(ev)
        eval_by_mc.setdefault((sub.method_id, sub.case_id), []).append(ev)
        sub_by_mc.setdefault((sub.method_id, sub.case_id), []).append(sub)

    s_table: dict[tuple[str, str, str], float] = {}
    avg_s: dict[tuple[str, str], float] = {}
    b_weight_sum = sum(b.weight for b in budgets)

    for m in methods:
        for r in rungs:
            weighted_sum = 0.0
            for b in budgets:
                score = 0.0
                for c in cases:
                    runs = eval_by_mc.get((m, c.case_id), [])
                    if not runs:
                        continue
                    passes = sum(
                        1
                        for ev in runs
                        if ev.status == "ok"
                        and ev.feasible
                        and ev.cert_valid
                        and ev.wall_seconds <= b.max_seconds
                        and ev.optimality_gap <= r.max_gap
                    )
                    score += (c.weight / total_w) * (passes / len(runs))
                s_table[(m, r.name, b.name)] = float(score)
                weighted_sum += b.weight * score
            avg_s[(m, r.name)] = float(weighted_sum / b_weight_sum)

    summaries: list[OptimumCaseSummary] = []
    total_violations: dict[str, int] = {m: 0 for m in methods}
    for m in methods:
        for c in cases:
            runs = eval_by_mc.get((m, c.case_id), [])
            subs = sub_by_mc.get((m, c.case_id), [])
            ok_runs = [ev for ev in runs if ev.status == "ok"]
            cert_runs = sum(1 for ev in runs if ev.has_cert)
            cert_viol = sum(1 for ev in runs if ev.has_cert and not ev.cert_valid)
            total_violations[m] += cert_viol

            if ok_runs:
                gaps = np.array([ev.optimality_gap for ev in ok_runs], dtype=np.float64)
                med_gap = float(np.median(gaps))
                p90_gap = float(np.quantile(gaps, 0.90))
            else:
                med_gap = p90_gap = float("nan")

            valid_duals = [ev.certified_duality_gap for ev in ok_runs if ev.certified_duality_gap is not None]
            med_dual = float(np.median(valid_duals)) if valid_duals else None

            walls = np.array([ev.wall_seconds for ev in runs], dtype=np.float64) if runs else np.array([float("nan")])
            evals = np.array([s.oracle_counts.get("n_eval", 0) for s in subs], dtype=np.float64) if subs else np.array([0.0])

            summaries.append(
                OptimumCaseSummary(
                    method_id=m,
                    case_id=c.case_id,
                    n_runs=len(runs),
                    n_ok=len(ok_runs),
                    f_star=c.f_star,
                    median_gap=med_gap,
                    p90_gap=p90_gap,
                    median_wall_s=float(np.median(walls)),
                    mean_n_eval=float(np.mean(evals)),
                    cert_runs=cert_runs,
                    cert_violations=cert_viol,
                    median_duality_gap=med_dual,
                )
            )

    std_tol = next((r.max_gap for r in rungs if r.name == "Standard"), rungs[len(rungs) // 2].max_gap)
    ref_budget_s = next((b.max_seconds for b in budgets if b.name == "b_std"), float(np.median([b.max_seconds for b in budgets])))
    oe_cfg = OpenEndedConfig(reference_budget_s=max(ref_budget_s, 1e-3))
    open_runs: list[OpenEndedRunScore] = []
    for ev, sub in zip(evaluated_all, submissions):
        cert_valid_arg: bool | None = (ev.cert_valid if ev.has_cert else None)
        dual_ratio = (
            (ev.certified_duality_gap / max(std_tol, 1e-12))
            if (ev.has_cert and ev.cert_valid and ev.certified_duality_gap is not None)
            else None
        )
        open_runs.append(
            score_open_ended_run(
                case_id=ev.case_id,
                method_id=ev.method_id,
                run_id=ev.run_id,
                status=ev.status,
                wall_seconds=ev.wall_seconds,
                normalized_error=(ev.optimality_gap / max(std_tol, 1e-12)) if math.isfinite(ev.optimality_gap) else None,
                n_grad=sub.oracle_counts.get("n_eval"),
                cert_valid=cert_valid_arg,
                cert_width_ratio=dual_ratio,
                config=oe_cfg,
            )
        )
    oe_summary = aggregate_open_ended(
        methods,
        {c.case_id: c.weight for c in cases},
        open_runs,
        config=oe_cfg,
    )

    # A single false certificate invalidates the method's suite claim.
    for m, violations in total_violations.items():
        if violations:
            avg_s[m, "Standard"] = 0.0
            oe_summary.method_open_score[m] = oe_cfg.failure_score
    if any(total_violations.values()):
        from dataclasses import replace
        oe_summary = replace(oe_summary, rankings=tuple(sorted(
            oe_summary.method_open_score.items(), key=lambda item: (-item[1], item[0]))))

    return OptimumScorecard(
        budgets=tuple(budgets),
        rungs=tuple(rungs),
        methods=methods,
        s_table=s_table,
        avg_s=avg_s,
        case_summaries=tuple(summaries),
        evaluated_runs=tuple(evaluated_all),
        total_cert_violations_by_method=total_violations,
        open_ended=oe_summary,
    )


def format_optimum_scorecard(card: OptimumScorecard) -> str:
    """Format an OptimumScorecard into markdown tables."""
    lines = ["### Optimum S(b, r) Per-Run Reliability Table"]
    b_headers = " | ".join(f"{b.name} ({b.max_seconds:g}s)" for b in card.budgets)
    lines.append(f"| Method | Rung (gap) | {b_headers} | Weighted Avg | Cert Violations |")
    lines.append("| --- | --- | " + " | ".join(["---:"] * len(card.budgets)) + " | ---: | ---: |")
    for r in card.rungs:
        for m in card.methods:
            vals = " | ".join(f"{card.s_table[(m, r.name, b.name)]:.3f}" for b in card.budgets)
            viol = card.total_cert_violations_by_method.get(m, 0)
            lines.append(f"| {m} | {r.name} (≤{r.max_gap:g}) | {vals} | {card.avg_s[(m, r.name)]:.3f} | {viol} |")

    lines.append("")
    lines.append("### Optimum Per-Case Gap, Wall Time & Certified Duality Gap")
    lines.append(
        "| Method | Case | ok/N | f* | Med Gap | p90 Gap | Med Wall (s) | Mean Evals | Cert (Viol) | Med Duality Gap |"
    )
    lines.append("| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |")
    for s in card.case_summaries:
        gap_s = f"{s.median_gap:.3e}" if math.isfinite(s.median_gap) else "n/a"
        p90_s = f"{s.p90_gap:.3e}" if math.isfinite(s.p90_gap) else "n/a"
        dual_s = f"{s.median_duality_gap:.3e}" if s.median_duality_gap is not None else "—"
        cert_s = f"{s.cert_runs} ({s.cert_violations})"
        lines.append(
            f"| {s.method_id} | {s.case_id} | {s.n_ok}/{s.n_runs} | {s.f_star:.4f} | "
            f"{gap_s} | {p90_s} | {s.median_wall_s:.4f} | {s.mean_n_eval:.0f} | {cert_s} | {dual_s} |"
        )
    return "\n".join(lines)


__all__ = [
    "BOX_FEASIBILITY_TOL",
    "CERT_VIOLATION_TOL",
    "DEFAULT_OPTIMUM_BUDGETS",
    "DEFAULT_OPTIMUM_RUNGS",
    "EvaluatedOptimumRun",
    "MeteredOptimumOracle",
    "OPTIMUM_CONTRACT",
    "OptimumCase",
    "OptimumCaseSummary",
    "OptimumMethodFn",
    "OptimumRung",
    "OptimumScorecard",
    "OptimumSubmission",
    "build_optimum_panel",
    "evaluate_optimum_submission",
    "format_optimum_scorecard",
    "make_asymmetric_double_well_8d",
    "make_certified_poly_box_4d",
    "make_multimodal_rastrigin_10d",
    "make_stiff_rosenbrock_valley_10d",
    "run_optimum_method",
    "score_optimum_benchmark",
    "solve_annealed_tunneling_opt",
    "solve_interval_bnb_certified",
    "solve_invalid_cert_control",
    "solve_multistart_lbfgs",
    "solve_single_start_lbfgs",
]
