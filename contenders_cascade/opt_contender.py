"""Cascade `optimum` contender: big-valley basin surrogate + IPOP-CMA-ES + sound interval B&B.

Entry point: `solve_cascade_opt(oracle, rng) -> (theta_hat, f_best, f_lb | None)`, the exact
`OptimumMethodFn` signature consumed by `apin_eval.optimum.run_optimum_method`.

The solver reads only what `MeteredOptimumOracle` publishes (`dim`, box bounds,
`value`, `value_and_gradient`, `has_interval_oracle`, `interval_lower_bound`, and the
optional `max_seconds` / `max_evaluations` budget attributes). It never reads a case id.

Pipeline (each stage stops as soon as its own evidence says the search is done):

1. **Multistart basin census.** Scrambled-Sobol starts over the box, each descended by a
   pure-NumPy projected L-BFGS (no SciPy L-BFGS-B: its Fortran driver pays a BLAS
   threading toll per iteration that dominates sub-0.1 s budgets on many-core hosts).
   The Boender-Rinnooy Kan Bayesian stopping rule (expected number of unseen basins
   < 0.5) ends the search on landscapes with few basins.
2. **Big-valley basin surrogate.** On landscapes with many basins, local-minimum values
   follow a smooth global trend far more closely than raw function values do (the
   oscillating part is cancelled at every local minimum). A rotation-invariant
   isotropic quadratic `f_loc ~ c + a ||x - m||^2` is refit on the nearest local minima;
   its centre `m` seeds the next descent. Trust-region rounds resample around the
   incumbent until two consecutive rounds fail to improve it.
3. **IPOP-CMA-ES fallback** (full covariance, bound repair, staged elite polish) for
   whatever time remains when the surrogate cannot certify convergence.
4. **Kink polish.** Exact ray line searches along the steepest-descent direction finish
   cone-shaped minima (Ackley-type tips) where quasi-Newton steps stall.
5. **Certified path** (`has_interval_oracle`): best-first interval branch-and-bound with
   a 1e-12 box-width floor, parents retained until both children carry valid bounds,
   pruning only when `lb > f_best`, and the reported bound
   `nextafter^2(min(f_best, min_active_lb, min_frozen_lb, min_pruned_lb), -inf)`.
   The leaves always partition the box, so the minimum over every leaf bound is a
   sound lower bound on `f*` whatever was pruned.
"""

from __future__ import annotations

import ctypes
import heapq
import json
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc

from contenders_cascade import _native

__all__ = ["solve_cascade_opt"]

# Default wall checkpoints when the oracle does not publish a budget.
_DEFAULT_CHECKPOINTS = (0.06, 0.28, 1.1)
_DEFAULT_HARD_STOP = 1.30


class _Clock:
    """Wall/evaluation budget derived only from what the oracle publishes."""

    def __init__(self, oracle: Any) -> None:
        self.t0 = time.perf_counter()
        self.oracle = oracle
        max_s = getattr(oracle, "max_seconds", None)
        max_e = getattr(oracle, "max_evaluations", None)
        if max_s is not None and math.isfinite(float(max_s)) and float(max_s) > 0.0:
            self.published_max_s = True
            self.hard = 0.92 * float(max_s)
            self.checkpoints = tuple(c * float(max_s) for c in (0.05, 0.2, 0.75))
        else:
            self.published_max_s = False
            self.hard = _DEFAULT_HARD_STOP
            self.checkpoints = _DEFAULT_CHECKPOINTS
        self.max_evals = int(max_e) if max_e is not None else None

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def out(self) -> bool:
        if self.elapsed() >= self.hard:
            return True
        if self.max_evals is not None and getattr(self.oracle, "n_eval", 0) >= self.max_evals:
            return True
        return False


class _BudgetExhausted(Exception):
    """Raised by `_Objective` instead of making an oracle call the published budget forbids."""


_BUDGET_WORDS = ("budget", "exhaust", "max_evaluations", "evaluation limit", "eval limit", "limit reached")


def _is_budget_error(exc: BaseException) -> bool:
    if isinstance(exc, _BudgetExhausted):
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return any(w in text for w in _BUDGET_WORDS)


class _Objective:
    """The single gateway to the oracle: budget-checked BEFORE every call, incumbent tracked.

    Every `value` / `value_and_gradient` / `interval_lower_bound` call in this module goes
    through `_call`, which refuses (raises `_BudgetExhausted`) whenever the published
    `max_evaluations` is already spent, and converts an oracle-side budget error into the
    same exception. `solve_cascade_opt` catches it and returns the best incumbent so far.
    Non-finite values become +inf.
    """

    def __init__(self, oracle: Any, lo: np.ndarray, hi: np.ndarray) -> None:
        self.oracle = oracle
        self.lo = lo
        self.hi = hi
        self.best_x = 0.5 * (lo + hi)
        self.best_f = math.inf
        # Set to False when the published gradient disagrees with central differences;
        # `vg` then returns a central-difference gradient built from `value` calls only.
        self.trust_gradient = True
        # ~eps^(1/3) of the box span: balances truncation against float64 cancellation in
        # central differences (1e-9 lost ~7 significant digits to cancellation)
        self.fd_h = 6e-6 * float(np.max(hi - lo))
        max_e = getattr(oracle, "max_evaluations", None)
        self.max_evals: int | None = None
        if max_e is not None:
            try:
                fe = float(max_e)
            except (TypeError, ValueError):
                fe = math.inf
            if math.isfinite(fe):
                self.max_evals = max(0, int(fe))
        self.n_calls = 0
        self.exhausted = False
        self.interval_exhausted = False

    # -- budget ---------------------------------------------------------------------------

    def used(self) -> int:
        published = getattr(self.oracle, "n_eval", 0)
        try:
            published = int(published)
        except (TypeError, ValueError):
            published = 0
        return max(self.n_calls, published)

    def remaining(self) -> float:
        if self.exhausted:
            return 0.0
        if self.max_evals is None:
            return math.inf
        return float(max(0, self.max_evals - self.used()))

    def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self.max_evals is None and not self.exhausted:
            # no published cap: skip the budget bookkeeping on the hot path
            self.n_calls += 1
            try:
                return fn(*args)
            except Exception as exc:
                if _is_budget_error(exc):
                    self.exhausted = True
                    raise _BudgetExhausted(str(exc)) from exc
                raise
        if self.remaining() < 1:
            self.exhausted = True
            raise _BudgetExhausted("published max_evaluations reached")
        self.n_calls += 1
        try:
            return fn(*args)
        except Exception as exc:
            if _is_budget_error(exc):
                self.exhausted = True
                raise _BudgetExhausted(str(exc)) from exc
            raise

    def interval_lb(self, lo: np.ndarray, hi: np.ndarray) -> float | None:
        """Interval bound (not an evaluation); a budget refusal yields `None` (no bound)."""
        if self.interval_exhausted:
            return None
        try:
            return _valid_lb(self.oracle.interval_lower_bound(lo, hi))
        except Exception as exc:
            if _is_budget_error(exc):
                self.interval_exhausted = True
                return None
            raise

    # -- evaluations ----------------------------------------------------------------------

    def _track(self, x: np.ndarray, f: float) -> None:
        if f < self.best_f and bool(np.all(x >= self.lo) and np.all(x <= self.hi)):
            self.best_f = f
            self.best_x = x.copy()

    def _raw_vg(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        f, g = self._call(self.oracle.value_and_gradient, x)
        f = float(f)
        g = np.asarray(g, dtype=np.float64)
        if math.isfinite(f):
            self._track(x, f)
        return f, g

    def vg(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if not self.trust_gradient:
            return self._vg_fd(x)
        f, g = self._raw_vg(x)
        if not math.isfinite(f) or not np.isfinite(g).all():
            return math.inf, np.zeros_like(x)
        return f, g

    def v(self, x: np.ndarray) -> float:
        f = float(self._call(self.oracle.value, x))
        if not math.isfinite(f):
            return math.inf
        self._track(x, f)
        return f

    def _vg_fd(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.remaining() < 1 + 2 * x.size:
            # a partial finite-difference gradient is useless: refuse up-front
            self.exhausted = True
            raise _BudgetExhausted("finite-difference gradient exceeds remaining budget")
        f = self.v(x)
        g = np.empty_like(x)
        h = self.fd_h
        for i in range(x.size):
            xp = x.copy()
            xm = x.copy()
            xp[i] = min(x[i] + h, self.hi[i])
            xm[i] = max(x[i] - h, self.lo[i])
            g[i] = (self.v(xp) - self.v(xm)) / (xp[i] - xm[i])
        if not math.isfinite(f) or not np.all(np.isfinite(g)):
            return math.inf, np.zeros_like(x)
        return f, g

    def check_gradient(self, rng: np.random.Generator, n_checks: int = 3) -> bool:
        """Central-difference directional-derivative check of the published gradient.

        Each check costs 3 evaluations; only as many checks as the budget can afford while
        leaving room for a search are run (none when it cannot afford one: trust gradient).
        """
        span = self.hi - self.lo
        h = min(1e-6 * float(np.max(span)), 0.05 * float(np.min(span)))
        if not (h > 0.0 and math.isfinite(h)):
            return True
        affordable = n_checks if self.max_evals is None else int(min(n_checks, (self.remaining() // 2) // 3))
        for _ in range(affordable):
            x = self.lo + (0.1 + 0.8 * rng.random(self.lo.size)) * span
            v = rng.standard_normal(self.lo.size)
            v /= np.linalg.norm(v)
            f0, g = self._raw_vg(x)
            fp = self.v(x + h * v)
            fm = self.v(x - h * v)
            fd = (fp - fm) / (2.0 * h)
            an = float(np.asarray(g, dtype=np.float64) @ v)
            if not (math.isfinite(fd) and math.isfinite(an)):
                continue
            tol = 1e-4 * (abs(fd) + abs(an)) + 1e-7 * max(1.0, abs(float(f0))) / h * 1e-6
            if abs(fd - an) > tol + 1e-6:
                self.trust_gradient = False
                return False
        return True


# ---------------------------------------------------------------------------
# Local solvers
# ---------------------------------------------------------------------------


def _first_step(obj: _Objective, x: np.ndarray, g: np.ndarray, d: np.ndarray, max_span: float) -> float:
    """Newton step length along d from one secant curvature probe (stays inside narrow basins)."""
    dn = float(np.linalg.norm(d))
    if dn == 0.0:
        return 0.0
    cap = 0.1 * max_span / dn
    eps = min(1e-4 * max_span, 0.5 * cap * dn) / dn
    xp = np.clip(x + eps * d, obj.lo, obj.hi)
    _, gp = obj.vg(xp)
    curv = float((gp - g) @ (xp - x)) / max(float((xp - x) @ (xp - x)), 1e-300)
    if math.isfinite(curv) and curv != 0.0:
        # |curv| also on concave stretches: step to the curvature length scale, not across it
        return min(cap, -float(g @ d) / (abs(curv) * dn * dn))
    return cap


def _proj_lbfgs(
    obj: _Objective,
    x0: np.ndarray,
    *,
    maxiter: int = 200,
    gtol: float = 1e-10,
    clock: _Clock | None = None,
    f0: float | None = None,
    g0: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """Projected quasi-Newton descent on the box (dense BFGS inverse Hessian, Armijo backtracking).

    Dense BFGS keeps the per-iteration interpreter overhead to a handful of vectorized
    calls for the box dimensions this arena uses. Returns (x, f, g, converged) where
    `converged` means the projected gradient met `gtol`.
    """
    lo, hi = obj.lo, obj.hi
    n = lo.size
    x = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
    if f0 is None or g0 is None:
        f, g = obj.vg(x)
    else:
        f, g = f0, g0
    if not math.isfinite(f):
        return x, f, g, False
    h_inv: np.ndarray | None = None
    stall = 0
    max_span = float(np.max(hi - lo))
    vg = obj.vg
    clip = np.clip
    for _ in range(maxiter):
        on_box = bool(((x <= lo) | (x >= hi)).any())
        if on_box:
            pg = x - clip(x - g, lo, hi)
            bound = ((x <= lo) & (g > 0.0)) | ((x >= hi) & (g < 0.0))
            has_bound = bool(bound.any())
        else:
            pg = g
            has_bound = False
        if abs(pg).max() <= gtol:
            return x, f, g, True
        if clock is not None and clock.out():
            break
        if h_inv is None:
            d = -g
            if has_bound:
                d[bound] = 0.0
            alpha = _first_step(obj, x, g, d, max_span)
        else:
            if has_bound:
                gq = g.copy()
                gq[bound] = 0.0
                d = -(h_inv @ gq)
                d[bound] = 0.0
            else:
                d = -(h_inv @ g)
            alpha = 1.0
        gd = float(g @ d)
        if not (gd < 0.0):
            d = -g
            if has_bound:
                d[bound] = 0.0
            gd = float(g @ d)
            h_inv = None
            alpha = _first_step(obj, x, g, d, max_span)
            if not (gd < 0.0):
                break
        accepted = False
        for _ls in range(40):
            xn = x + alpha * d
            if has_bound or (xn < lo).any() or (xn > hi).any():
                xn = clip(xn, lo, hi)
            step = xn - x
            dphi = float(g @ step)
            if dphi == 0.0:
                break
            fn, gn = vg(xn)
            if fn <= f + 1e-4 * dphi:
                accepted = True
                break
            denom = 2.0 * (fn - f - dphi)
            if fn < math.inf and denom > 0.0:
                alpha = alpha * min(0.5, max(0.1, -dphi / denom))
            else:
                alpha *= 0.25
        if not accepted:
            if h_inv is not None:
                h_inv = None
                continue
            break
        y = gn - g
        sy = float(step @ y)
        yy = float(y @ y)
        if sy > 1e-12 * math.sqrt(float(step @ step) * yy):
            if h_inv is None:
                h_inv = np.eye(n) * (sy / yy)
            hy = h_inv @ y
            coef = (sy + float(y @ hy)) / (sy * sy)
            hy_s = hy / sy
            u = coef * step - hy_s
            # rank-2 BFGS update: H += coef s s^T - (Hy s^T + s Hy^T) / sy
            # (broadcast outer products: np.outer's argument handling dominates at this size)
            h_inv += u[:, None] * step
            h_inv -= step[:, None] * hy_s
        if f - fn <= 1e-16 * max(1.0, abs(f)):
            stall += 1
            if stall >= 4:
                x, f, g = xn, fn, gn
                break
        else:
            stall = 0
        x, f, g = xn, fn, gn
    pg = x - clip(x - g, lo, hi)
    return x, f, g, bool(abs(pg).max() <= gtol)


def _ray_min(obj: _Objective, x: np.ndarray, f: float, d: np.ndarray, t_hi: float, n_iter: int = 70) -> tuple[np.ndarray, float]:
    """Golden-section minimization of f(clip(x + t d)) over t in [0, t_hi] (handles kinks)."""
    lo, hi = obj.lo, obj.hi
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = 0.0, t_hi
    c = b - gr * (b - a)
    e = a + gr * (b - a)
    fc = obj.v(np.clip(x + c * d, lo, hi))
    fe = obj.v(np.clip(x + e * d, lo, hi))
    for _ in range(n_iter):
        if b - a <= 1e-15 * max(1.0, b):
            break
        if fc <= fe:
            b, e, fe = e, c, fc
            c = b - gr * (b - a)
            fc = obj.v(np.clip(x + c * d, lo, hi))
        else:
            a, c, fc = c, e, fe
            e = a + gr * (b - a)
            fe = obj.v(np.clip(x + e * d, lo, hi))
    t = c if fc <= fe else e
    ft = min(fc, fe)
    if ft < f:
        return np.clip(x + t * d, lo, hi), ft
    return x, f


def _kink_polish(
    obj: _Objective,
    x: np.ndarray,
    f: float,
    g: np.ndarray,
    clock: _Clock,
    rounds: int = 8,
    *,
    inner_qn: bool = True,
) -> tuple[np.ndarray, float]:
    """Exact steepest-descent ray searches for minima where the gradient does not vanish."""
    base_h = obj.fd_h
    span_max = float(np.max(obj.hi - obj.lo))
    t_last: float | None = None
    try:
        for _ in range(rounds):
            if clock.out():
                break
            pg = x - np.clip(x - g, obj.lo, obj.hi)
            gn = float(np.linalg.norm(pg))
            if gn <= 1e-300:
                break
            d = -pg / gn
            if t_last is None:
                # a cone f ~ k * dist puts the tip within |f - floor| / |g|; the floor is
                # unknown, so start from a few times |f| / |g| (golden search is bracket-robust)
                t_hi = min(span_max, max(4.0 * abs(f) / gn, 1e-6))
            else:
                t_hi = min(span_max, max(4.0 * t_last, 1e-15 * span_max))
            xn, fn = _ray_min(obj, x, f, d, t_hi)
            if fn >= f - 1e-15 * max(1.0, abs(f)):
                break
            t_last = float(np.linalg.norm(xn - x))
            x, f = xn, fn
            if not obj.trust_gradient:
                # finite-difference step well below the distance still to travel
                obj.fd_h = min(base_h, max(1e-4 * t_last, 1e-15 * span_max))
            f, g = obj.vg(x)
            if inner_qn:
                x, f, g, _ = _proj_lbfgs(obj, x, maxiter=30, gtol=1e-12, clock=clock, f0=f, g0=g)
    finally:
        obj.fd_h = base_h
    return x, f


def _polish(obj: _Objective, x: np.ndarray, clock: _Clock) -> tuple[np.ndarray, float]:
    if not obj.trust_gradient:
        f, g = obj.vg(x)
        return _kink_polish(obj, x, f, g, clock, rounds=60, inner_qn=False)
    x, f, g, conv = _proj_lbfgs(obj, x, maxiter=400, gtol=1e-11, clock=clock)
    if not conv:
        x, f = _kink_polish(obj, x, f, g, clock)
    return x, f


# ---------------------------------------------------------------------------
# Stage 1+2: basin census, Boender-Rinnooy Kan stopping, big-valley surrogate
# ---------------------------------------------------------------------------


class _Pool:
    """Distinct local minima found so far."""

    def __init__(self, span: np.ndarray) -> None:
        self.span = span
        self.xs: list[np.ndarray] = []
        self.fs: list[float] = []
        self.hits: list[int] = []
        self.n_starts = 0
        self.travel: list[float] = []
        self._arr = np.empty((64, span.size))
        # basins merge when every coordinate agrees to 1e-4 of the smallest box side
        self._scaled_tol = 1e-4 * float(np.min(span))

    def add(self, x: np.ndarray, f: float) -> bool:
        """Record a descent endpoint; returns True if it is a new basin."""
        self.n_starts += 1
        if not math.isfinite(f):
            return False
        if self.xs:
            arr = self._arr[: len(self.xs)]
            dev = np.abs(arr - x).max(axis=1) if self._scaled_tol is not None else None
            hit = np.flatnonzero(dev < self._scaled_tol)
            if hit.size:
                i = int(hit[0])
                self.hits[i] += 1
                if f < self.fs[i]:
                    self.xs[i] = x.copy()
                    self._arr[i] = x
                    self.fs[i] = f
                return False
        if len(self.xs) >= self._arr.shape[0]:
            self._arr = np.vstack([self._arr, np.empty_like(self._arr)])
        self._arr[len(self.xs)] = x
        self.xs.append(x.copy())
        self.fs.append(f)
        self.hits.append(1)
        return True

    def boender_done(self) -> bool:
        """Expected number of basins w = k (N - 1) / (N - k - 2) below k + 0.5."""
        n, k = self.n_starts, len(self.xs)
        if n - k - 2 <= 0:
            return False
        w = k * (n - 1) / (n - k - 2)
        return w < k + 0.5

    def best(self) -> tuple[np.ndarray, float]:
        i = int(np.argmin(self.fs))
        return self.xs[i], self.fs[i]


def _isotropic_centre(xs: np.ndarray, fs: np.ndarray) -> np.ndarray | None:
    """Least-squares fit f ~ c + a ||x||^2 + b.x, centre m = -b / (2a) (requires a > 0)."""
    n, d = xs.shape
    if n < d + 3:
        return None
    feats = np.column_stack([np.ones(n), np.sum(xs * xs, axis=1), xs])
    scale = np.maximum(np.std(feats, axis=0), 1e-12)
    scale[0] = 1.0
    coef, *_ = np.linalg.lstsq(feats / scale, fs, rcond=None)
    coef = coef / scale
    a = float(coef[1])
    if not (a > 0.0 and math.isfinite(a)):
        return None
    m = -coef[2:] / (2.0 * a)
    return m if np.all(np.isfinite(m)) else None


def _descend(obj: _Objective, pool: _Pool, x0: np.ndarray, clock: _Clock, *, maxiter: int = 150) -> tuple[np.ndarray, float]:
    x, f, _, _ = _proj_lbfgs(obj, x0, maxiter=maxiter, gtol=1e-7, clock=clock)
    pool.add(x, f)
    pool.travel.append(float(np.linalg.norm(x - np.clip(x0, obj.lo, obj.hi))))
    return x, f


def _basin_search(obj: _Objective, rng: np.random.Generator, clock: _Clock) -> tuple[np.ndarray, float, bool]:
    """Returns (x_best, f_best, settled) where settled means the stopping evidence was met."""
    lo, hi = obj.lo, obj.hi
    d = lo.size
    span = hi - lo
    pool = _Pool(span)
    n0 = max(12, (3 * d) // 2)
    sob = qmc.Sobol(d, scramble=True, seed=rng)
    starts = lo + sob.random(1 << int(math.ceil(math.log2(n0)))) [:n0] * span
    for x0 in starts:
        if clock.out():
            return (*pool.best(), False) if pool.xs else (obj.best_x, obj.best_f, False)
        _descend(obj, pool, x0, clock)
    # Few basins so far: keep sampling (continuing the Sobol sequence; cheap descents only)
    # until the Bayesian estimate of unobserved basin volume k(k+1)/(n(n-1)) drops below
    # 1e-4, so that narrow deceptive basins get a fair chance to be hit.
    ext_deadline = 0.5 * clock.checkpoints[0] if clock.checkpoints else 0.03
    while pool.boender_done() and clock.elapsed() < ext_deadline and not clock.out():
        n, k = pool.n_starts, len(pool.xs)
        if k * (k + 1) / (n * (n - 1)) < 1e-4:
            break
        for x0 in lo + sob.random(16) * span:
            if clock.elapsed() >= ext_deadline or clock.out():
                break
            _descend(obj, pool, x0, clock)
    # Few basins (Bayesian stopping rule met): one escape round along the smoothed
    # gradient decides whether a deeper basin hides behind the ones already seen.
    escape_only = pool.boender_done() or (len(pool.xs) < d + 3 and 2 * len(pool.xs) <= pool.n_starts)

    # Big-valley surrogate rounds inside a ball trust region around the incumbent.
    # Basin scale = median distance a census descent travelled from its random start.
    spacing = max(float(np.median(pool.travel)), 1e-9 * float(np.linalg.norm(span)))
    x_best, f_best = pool.best()
    xs = np.asarray(pool.xs)
    rho = min(0.5 * float(np.median(np.linalg.norm(xs - x_best, axis=1))), 2.0 * spacing)
    rho_floor = 1e-6 * float(np.linalg.norm(span))
    no_improve = 0
    n_round = 0 if escape_only else max(4, d // 4)
    for _round in range(400):
        if clock.out():
            return x_best, f_best, False
        xs = np.asarray(pool.xs)
        fs = np.asarray(pool.fs)
        dist = np.linalg.norm(xs - x_best, axis=1)
        n_min = d + 6
        inside = np.flatnonzero(dist <= 2.0 * rho)
        near = inside if inside.size >= n_min else np.argsort(dist)[:n_min]
        cands: list[np.ndarray] = []
        m = None if escape_only else _isotropic_centre(xs[near], fs[near])
        if m is not None:
            cands.append(np.clip(m, lo, hi))
        # Smoothed-gradient probe at the basin scale.
        g_dir, significant = _smoothed_gradient(obj, x_best, spacing / math.sqrt(d), rng, clock)
        if significant:
            for t in (0.5, 1.0, 2.0, 4.0):
                cands.append(np.clip(x_best - t * spacing * g_dir, lo, hi))
        n_guided = len(cands)
        u = rng.standard_normal((n_round, d))
        u *= (rng.random((n_round, 1)) ** (1.0 / d)) / np.linalg.norm(u, axis=1, keepdims=True)
        # a confirmation round (the previous round already failed to improve) only re-probes
        # the guided candidates plus half the random restarts at the halved radius
        n_rand = n_round if no_improve == 0 else n_round // 2
        for k in range(n_rand):
            cands.append(np.clip(x_best + rho * u[k], lo, hi))
        improved = False
        for i_c, x0 in enumerate(cands):
            if clock.out():
                break
            if improved and i_c >= n_guided:
                break  # a guided candidate already moved the incumbent: refit first
            xc, fc = _descend(obj, pool, x0, clock)
            if fc < f_best - 1e-12 * max(1.0, abs(f_best)):
                step = float(np.linalg.norm(xc - x_best))
                x_best, f_best = xc, fc
                improved = True
                rho = max(rho, step)
        if improved:
            no_improve = 0
            if escape_only:
                escape_only = False
                n_round = max(4, d // 4)
        elif escape_only:
            return x_best, f_best, True
        else:
            no_improve += 1
            rho *= 0.5
            if no_improve >= 2 or rho < rho_floor:
                return x_best, f_best, True
    return x_best, f_best, False


def _smoothed_gradient(
    obj: _Objective, x: np.ndarray, sigma: float, rng: np.random.Generator, clock: _Clock
) -> tuple[np.ndarray, bool]:
    """Antithetic Gaussian-smoothed gradient at scale `sigma` (per coordinate).

    Returns the unit descent direction of the smoothed objective and whether its mean is
    significantly non-zero (Hotelling-style trace test on the antithetic pair means). At
    the centre of a point-symmetric trend the antithetic pairs cancel exactly.
    """
    lo, hi = obj.lo, obj.hi
    d = x.size
    n_pairs = max(8, d)
    u = rng.standard_normal((n_pairs, d)) * sigma
    gs = np.empty((n_pairs, d))
    for k in range(n_pairs):
        if clock.out():
            return np.zeros(d), False
        _, g1 = obj.vg(np.clip(x + u[k], lo, hi))
        _, g2 = obj.vg(np.clip(x - u[k], lo, hi))
        gs[k] = 0.5 * (g1 + g2)
    gbar = gs.mean(axis=0)
    nrm = float(np.linalg.norm(gbar))
    if nrm == 0.0 or not math.isfinite(nrm):
        return np.zeros(d), False
    gc = gs - gbar
    cov = gc.T @ gc / (n_pairs - 1)
    tr = float(np.trace(cov))
    if tr <= 0.0:
        return gbar / nrm, True
    # Under a zero-mean null, n ||gbar||^2 / tr(S) ~ chi2_k / k with k = tr(S)^2 / ||S||_F^2.
    k_eff = max(1.0, tr * tr / max(float(np.sum(cov * cov)), 1e-300))
    t_stat = n_pairs * nrm * nrm / tr
    return gbar / nrm, bool(t_stat > 1.0 + 4.0 * math.sqrt(2.0 / k_eff))


# ---------------------------------------------------------------------------
# Stage 3: IPOP-CMA-ES fallback
# ---------------------------------------------------------------------------


def _cmaes_ipop(
    obj: _Objective,
    rng: np.random.Generator,
    clock: _Clock,
    x_start: np.ndarray,
    *,
    handoff_sigma: float = 1e-3,
) -> None:
    """IPOP-CMA-ES (full covariance) on the box-normalized problem.

    Each run hands off to the local polish once the search distribution is narrower than
    `handoff_sigma` (box-normalized units). A restart with a doubled population only
    follows a run that stagnated (best-so-far flat while the distribution was still
    wide); a run whose best kept improving until hand-off ends the search.
    """
    lo, hi = obj.lo, obj.hi
    n = lo.size
    span = hi - lo
    lam0 = 4 + int(3 * math.log(n))
    restart = 0
    # Checkpoints already behind us (spent by the basin search) are not CMA-ES progress
    # checks: start at the first future one, or a polished incumbent would end the run on
    # generation 1.
    checkpoint_idx = 0
    while checkpoint_idx < len(clock.checkpoints) and clock.elapsed() >= clock.checkpoints[checkpoint_idx]:
        checkpoint_idx += 1
    last_cp_best = obj.best_f
    while not clock.out():
        lam = lam0 * (2**restart)
        mu = lam // 2
        w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w = w / np.sum(w)
        mueff = 1.0 / float(np.sum(w * w))
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        cs = (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        mean = (x_start - lo) / span if restart == 0 else rng.uniform(0.0, 1.0, n)
        sigma = 0.3
        pc = np.zeros(n)
        ps = np.zeros(n)
        cov = np.eye(n)
        b_mat = np.eye(n)
        d_vec = np.ones(n)
        c_inv_sqrt = np.eye(n)
        eigen_gen = 0
        gen = 0
        hist: list[float] = []
        stagnated = False
        run_best = math.inf
        while not clock.out():
            gen += 1
            z = rng.standard_normal((lam, n))
            y = (z * d_vec) @ b_mat.T
            xu = mean + sigma * y
            xr = np.clip(xu, 0.0, 1.0)
            fit = np.empty(lam)
            for k in range(lam):
                fv = obj.v(lo + xr[k] * span)
                pen = float(np.sum((xu[k] - xr[k]) ** 2))
                fit[k] = fv + 1e3 * pen * (1.0 + abs(fv)) if math.isfinite(fv) else math.inf
                if clock.out():
                    fit[k + 1 :] = math.inf
                    break
            order = np.argsort(fit)
            run_best = min(run_best, float(fit[order[0]]))
            y_sel = y[order[:mu]]
            old_mean = mean
            mean = mean + sigma * (w @ y_sel)
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (c_inv_sqrt @ ((mean - old_mean) / sigma))
            hsig = float(np.linalg.norm(ps)) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chi_n < 1.4 + 2 / (n + 1)
            pc = (1 - cc) * pc + (math.sqrt(cc * (2 - cc) * mueff) * (mean - old_mean) / sigma if hsig else 0.0)
            cov = (
                (1 - c1 - cmu) * cov
                + c1 * (np.outer(pc, pc) + (0.0 if hsig else cc * (2 - cc)) * cov)
                + cmu * (y_sel.T * w) @ y_sel
            )
            sigma *= math.exp((cs / damps) * (float(np.linalg.norm(ps)) / chi_n - 1))
            if gen - eigen_gen > lam / (c1 + cmu) / n / 10:
                eigen_gen = gen
                cov = np.triu(cov) + np.triu(cov, 1).T
                ev, b_mat = np.linalg.eigh(cov)
                d_vec = np.sqrt(np.maximum(ev, 1e-30))
                c_inv_sqrt = (b_mat / d_vec) @ b_mat.T
            hist.append(run_best)
            # Wall checkpoints: stop when nothing improved since the previous checkpoint.
            while checkpoint_idx < len(clock.checkpoints) and clock.elapsed() >= clock.checkpoints[checkpoint_idx]:
                checkpoint_idx += 1
                if obj.best_f >= last_cp_best - 1e-12 * max(1.0, abs(last_cp_best)):
                    return
                last_cp_best = obj.best_f
            width = sigma * float(np.max(d_vec))
            window = 10 + int(30 * n / lam)
            if len(hist) > window and hist[-window] - hist[-1] <= 1e-9 * max(1.0, abs(hist[-1])) and width > handoff_sigma:
                stagnated = True
                break
            if width < handoff_sigma or float(np.max(d_vec)) > 1e7 * float(np.min(d_vec)):
                break
        x_p, f_p = _polish(obj, obj.best_x, clock)
        if not stagnated:
            return
        restart += 1


# ---------------------------------------------------------------------------
# Stage 5: certified interval branch-and-bound
# ---------------------------------------------------------------------------


def _valid_lb(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if (not math.isnan(fv) and fv < math.inf) else None


def _interval_bnb(obj: _Objective, clock: _Clock, time_cap: float) -> float | None:
    lo0, hi0 = obj.lo.copy(), obj.hi.copy()
    root = obj.interval_lb(lo0, hi0)
    if root is None:
        return None
    root_span = hi0 - lo0
    t_end = clock.elapsed() + time_cap
    tie = 0
    heap: list[tuple[float, int, np.ndarray, np.ndarray]] = [(root, 0, lo0, hi0)]
    frozen_lb = math.inf
    pruned_lb = math.inf
    while heap:
        lb, _, blo, bhi = heap[0]
        if lb > obj.best_f:
            heapq.heappop(heap)
            pruned_lb = min(pruned_lb, lb)
            continue
        if (
            lb >= obj.best_f - 1e-9 * max(1.0, abs(obj.best_f))
            or clock.elapsed() >= t_end
            or clock.elapsed() >= clock.hard
            or obj.interval_exhausted
        ):
            break
        heapq.heappop(heap)
        width = bhi - blo
        if float(np.max(width)) <= 1e-12:
            frozen_lb = min(frozen_lb, lb)
            continue
        k = int(np.argmax(width / root_span))
        mid = 0.5 * (blo[k] + bhi[k])
        if not (blo[k] < mid < bhi[k]):
            frozen_lb = min(frozen_lb, lb)
            continue
        l_hi = bhi.copy()
        l_hi[k] = mid
        r_lo = blo.copy()
        r_lo[k] = mid
        children = ((blo, l_hi), (r_lo, bhi))
        lbs = [obj.interval_lb(c_lo, c_hi) for c_lo, c_hi in children]
        if any(v is None for v in lbs):
            # keep the parent: its bound stays valid until both children have one
            frozen_lb = min(frozen_lb, lb)
            continue
        for (c_lo, c_hi), c_lb in zip(children, lbs):
            assert c_lb is not None
            c_lb = max(c_lb, lb)  # child is a subset of the parent
            if c_lb > obj.best_f:
                pruned_lb = min(pruned_lb, c_lb)
                continue
            # occasional incumbent probe at the child's centre (skipped once the budget is spent;
            # the bound stays sound because it never depends on the probes)
            if obj.remaining() >= 1 and (not math.isfinite(obj.best_f) or tie % 16 == 0):
                try:
                    obj.v(0.5 * (c_lo + c_hi))  # incumbent tracked inside obj
                except _BudgetExhausted:
                    pass
            tie += 1
            heapq.heappush(heap, (c_lb, tie, c_lo, c_hi))
    active_lb = min((h[0] for h in heap), default=math.inf)
    leaf_lb = min(active_lb, frozen_lb, pruned_lb)
    if not math.isfinite(leaf_lb):
        return None
    lb_all = min(obj.best_f, leaf_lb)
    if not math.isfinite(lb_all):
        return None
    return float(np.nextafter(np.nextafter(lb_all, -np.inf), -np.inf))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Native Rust path (`numenomics_opt_minimize`)
# ---------------------------------------------------------------------------

_RUST_MAX_RUNS = 48
_RUST_SETTLED_PATIENCE = 6  # fresh-seed settled runs in a row without improvement before stopping
# wall allowance for those retries: max(floor, fraction of the time to the last improvement)
_RUST_RETRY_FLOOR_S = 0.015
_RUST_RETRY_FRACTION = 0.25
_RUST_CALLBACK_S = 2e-6  # ctypes trampoline + Rust bookkeeping per evaluation (sizing only)
_RUST_PROBE_EVALS = 8
_RUST_FIRST_EVALS_PER_DIM = 300  # first run's cap floor: 300 (d + 2) evaluations, x4 per further run
_RUST_FIRST_EVALS_MAX_PER_DIM = 500  # ... and ceiling, so settled easy targets stay cheap
_RUST_FIRST_FRACTION = 0.50  # share of the evaluations the clock affords that run 0 may take
_RUST_INTERVAL_EVALS = 200_000  # hard cap for the single post-search B&B pass (wall deadline governs)
_DEFAULT_BNB_TARGET_WALL_S = 0.072  # keeps default certified runs comfortably inside b_fast = 0.10s


def _nextdown2(v: float) -> float:
    return float(np.nextafter(np.nextafter(v, -np.inf), -np.inf))


class _OptCallbacks:
    """`NumenomicsOptEvalFn` / `GradFn` / `IntervalFn` routed through the `_Objective` gateway.

    The gateway checks the published evaluation budget before every oracle call and tracks
    the best feasible ``(x, f)``. Past ``eval_deadline`` (objective) or ``interval_deadline``
    (interval bounds), after budget exhaustion, or after a stored exception, every call
    returns non-zero at once: Rust reads +inf / "no bound", which never loosens soundness
    (B&B keeps the parent box). Non-budget exceptions and `BaseException` are re-raised by
    `reraise` once the native call returns."""

    def __init__(self, obj: _Objective, eval_deadline: float, interval_deadline: float) -> None:
        self.obj = obj
        self.eval_deadline = eval_deadline
        self.interval_deadline = interval_deadline
        self.error: BaseException | None = None
        self.eval_fn = _native.OPT_EVAL_FN(self._eval)
        self.grad_fn = _native.OPT_GRAD_FN(self._grad)
        self.interval_fn = _native.OPT_INTERVAL_FN(self._interval)

    def _closed(self, deadline: float) -> bool:
        return self.error is not None or time.perf_counter() >= deadline

    def _guard(self, exc: BaseException) -> int:
        if not isinstance(exc, _BudgetExhausted):
            self.error = exc
        return 1

    def _eval(self, x: Any, dim: int, out_f: Any, _ctx: Any) -> int:
        if self.obj.exhausted or self._closed(self.eval_deadline):
            return 1
        try:
            f = self.obj.v(np.ctypeslib.as_array(x, shape=(dim,)).copy())
        except BaseException as exc:  # noqa: BLE001 - see `_guard`
            return self._guard(exc)
        if not math.isfinite(f):
            return 1
        out_f[0] = f
        return 0

    def _grad(self, x: Any, dim: int, out_f: Any, out_grad: Any, _ctx: Any) -> int:
        if self.obj.exhausted or self._closed(self.eval_deadline):
            return 1
        try:
            f, g = self.obj._raw_vg(np.ctypeslib.as_array(x, shape=(dim,)).copy())
            g = np.ascontiguousarray(g, dtype=np.float64).reshape(-1)
        except BaseException as exc:  # noqa: BLE001 - see `_guard`
            return self._guard(exc)
        if not math.isfinite(f) or g.size != dim or not np.isfinite(g).all():
            return 1
        out_f[0] = f
        ctypes.memmove(out_grad, g.ctypes.data, dim * 8)
        return 0

    def _interval(self, lo: Any, hi: Any, dim: int, out_lo: Any, out_hi: Any, _ctx: Any) -> int:
        if self.obj.interval_exhausted or self._closed(self.interval_deadline):
            return 1
        try:
            lb = self.obj.interval_lb(
                np.ctypeslib.as_array(lo, shape=(dim,)), np.ctypeslib.as_array(hi, shape=(dim,))
            )
        except BaseException as exc:  # noqa: BLE001 - see `_guard`
            return self._guard(exc)
        if lb is None or math.isnan(lb):
            return 1
        out_lo[0] = lb
        out_hi[0] = math.inf  # the oracle publishes no upper enclosure
        return 0

    def reraise(self) -> None:
        if self.error is not None:
            err, self.error = self.error, None
            raise err


def _solve_rust(
    lib: ctypes.CDLL, oracle: Any, obj: _Objective, clock: _Clock, rng: np.random.Generator, has_interval: bool
) -> tuple[np.ndarray, float, float | None]:
    """Repeated `numenomics_opt_minimize` runs sized to the wall clock and the evaluation budget.

    Rust has no wall clock and spends whatever cap it gets, while the referee scores wall
    time. Runs therefore follow a geometric cap schedule (first cap ``0.35`` of the affordable
    evaluations, clamped to ``[100, 400] (d + 2)``; x4 per run), clipped to what the measured
    per-evaluation cost fits in the remaining time. A run that spends its cap grows the next
    cap while budget and time remain; runs that settle under their cap are repeated with
    fresh seeds until several in a row fail to improve or the retries outgrow a wall
    allowance proportional to the time to the incumbent. Every run keeps the interval
    callback so branch-and-bound can tighten the bound, and the gradient check runs only
    until a run has trusted the exact gradient. The callbacks enforce the deadline exactly. Every run's lower bound is sound for the global minimum, so the reported bound
    is the best of them, clipped to ``nextafter^2(f_best)``."""
    lo, hi = obj.lo, obj.hi
    d = lo.size
    t_end = clock.t0 + clock.hard
    # the certificate keeps a reserve the objective calls may not spend
    eval_end = t_end - (min(0.03, 0.25 * clock.hard) if has_interval else 0.0)
    lb_best = -math.inf
    sec_per_eval: float | None = None
    eval_reserve = 1 if has_interval else 0
    try:
        # cost probe: a few scrambled-Sobol points (tracked incumbents, never wasted)
        n_probe = int(min(_RUST_PROBE_EVALS, max(0.0, obj.remaining() - eval_reserve)))
        t_probe = time.perf_counter()
        for u in qmc.Sobol(d, scramble=True, seed=rng).random(max(n_probe, 1))[:n_probe]:
            obj.v(lo + u * (hi - lo))
        if n_probe:
            sec_per_eval = (time.perf_counter() - t_probe) / n_probe + _RUST_CALLBACK_S
    except _BudgetExhausted:
        pass
    if sec_per_eval is None:
        sec_per_eval = 1e-4

    left0 = min(max(0.0, obj.remaining() - eval_reserve), max(0.0, eval_end - time.perf_counter()) / sec_per_eval)
    cap = float(
        max(
            _RUST_FIRST_EVALS_PER_DIM * (d + 2),
            min(_RUST_FIRST_FRACTION * left0, _RUST_FIRST_EVALS_MAX_PER_DIM * (d + 2)),
        )
    )
    grad_trusted = False  # a run reported `used_exact_gradient`: later runs skip the check
    stale = 0  # consecutive runs without improvement
    stale_wall = 0.0  # wall spent on them
    t_improved = 0.0  # elapsed at the last improvement
    for k in range(_RUST_MAX_RUNS):
        now = time.perf_counter()
        left = min(max(0.0, obj.remaining() - eval_reserve), max(0.0, eval_end - now) / sec_per_eval)
        if left < 4 * (d + 2):
            break
        max_evals = int(max(1, min(cap, left)))
        cb = _OptCallbacks(obj, eval_end, eval_end)
        config = {
            "dim": d,
            "lower": lo.tolist(),
            "upper": hi.tolist(),
            "max_evals": max_evals,
            "max_interval_evals": 0,
            "seed": int(rng.integers(0, 2**63 - 1)),
            "check_gradient": not grad_trusted,
        }
        f_before = obj.best_f
        out_x = np.empty(d, dtype=np.float64)
        out_json = ctypes.c_void_p()
        n_before = obj.n_calls
        t_run = time.perf_counter()
        try:
            _native.call(
                lib,
                "numenomics_opt_minimize",
                json.dumps(config).encode(),
                cb.eval_fn,
                cb.grad_fn,
                # Run B&B once after primal search settles (avoids restarting the tree per retry).
                _native.OPT_INTERVAL_FN(),
                None,
                out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_json),
            )
            res = json.loads(_native.take_string(lib, out_json) or "{}")
        finally:
            cb.reraise()
        grad_trusted = grad_trusted or bool(res.get("used_exact_gradient"))
        spent = obj.n_calls - n_before
        if spent > 0:
            sec_per_eval = max((time.perf_counter() - t_run) / spent, 1e-7)
        if obj.exhausted or time.perf_counter() >= eval_end:
            break
        settled = res.get("n_evals", max_evals) < 0.9 * max_evals
        improved = math.isfinite(obj.best_f) and f_before - obj.best_f > 1e-12 * max(1.0, abs(obj.best_f))
        run_wall = time.perf_counter() - t_run
        if improved:
            stale, stale_wall, t_improved = 0, 0.0, clock.elapsed()
        else:
            stale, stale_wall = stale + 1, stale_wall + run_wall
        if settled:
            # Rust's basin census stopped under its cap. Retry with fresh seeds while retries
            # stay cheap next to the time to the incumbent.
            allowance = max(_RUST_RETRY_FLOOR_S, _RUST_RETRY_FRACTION * t_improved)
            patience = _RUST_SETTLED_PATIENCE
            if has_interval:
                allowance = min(allowance, 0.008)
                patience = min(patience, 2)
            if stale >= patience or stale_wall + run_wall > allowance:
                break
        else:
            # the run spent its whole cap: grow it while budget and time remain
            cap *= 4.0

    # Single certified B&B pass seeded with the settled incumbent (zero restarted trees).
    if has_interval:
        now = time.perf_counter()
        if clock.published_max_s:
            bnb_deadline = t_end
        else:
            bnb_deadline = min(t_end, max(clock.t0 + _DEFAULT_BNB_TARGET_WALL_S, now + 0.025))
        if bnb_deadline > now + 1e-4:
            if obj.remaining() >= 1:
                seed_x = np.clip(obj.best_x, lo, hi)
                cb = _OptCallbacks(obj, bnb_deadline, bnb_deadline)
                bnb_cfg = {
                    "dim": d,
                    "lower": lo.tolist(),
                    "upper": hi.tolist(),
                    "max_evals": 1,
                    "max_interval_evals": _RUST_INTERVAL_EVALS,
                    "seed": int(rng.integers(0, 2**63 - 1)),
                    "check_gradient": False,
                    "use_gradient": False,
                    "initial_x": seed_x.tolist(),
                }
                out_x = np.empty(d, dtype=np.float64)
                out_json = ctypes.c_void_p()
                try:
                    _native.call(
                        lib,
                        "numenomics_opt_minimize",
                        json.dumps(bnb_cfg).encode(),
                        cb.eval_fn,
                        _native.OPT_GRAD_FN(),
                        cb.interval_fn,
                        None,
                        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.byref(out_json),
                    )
                    res = json.loads(_native.take_string(lib, out_json) or "{}")
                finally:
                    cb.reraise()
                lb = res.get("lower_bound")
                if lb is not None and math.isfinite(float(lb)):
                    lb_best = max(lb_best, float(lb))
            else:
                py_lb = _interval_bnb(obj, clock, time_cap=max(0.0, bnb_deadline - now))
                if py_lb is not None and math.isfinite(py_lb):
                    lb_best = max(lb_best, py_lb)

    x_best = np.clip(obj.best_x, lo, hi)
    f_best = float(obj.best_f)
    f_lb = min(lb_best, _nextdown2(f_best)) if math.isfinite(lb_best) and math.isfinite(f_best) else None
    return x_best, f_best, f_lb


def solve_cascade_opt(oracle: Any, rng: np.random.Generator) -> tuple[np.ndarray, float, float | None]:
    """Cascade global optimizer with optional sound interval certificate.

    Runs Rust `cascade_minimize` through `libnumenomics_ffi.so` when it exports
    `numenomics_opt_minimize` (``NUMENOMICS_NATIVE_OPT=auto|rust``), else the NumPy pipeline."""
    clock = _Clock(oracle)
    lo = np.asarray(oracle.bounds_lo, dtype=np.float64)
    hi = np.asarray(oracle.bounds_hi, dtype=np.float64)
    obj = _Objective(oracle, lo, hi)
    has_interval = bool(getattr(oracle, "has_interval_oracle", False))
    lib = _native.native_lib("opt")
    if lib is not None:
        return _solve_rust(lib, oracle, obj, clock, rng, has_interval)
    # Reserve wall time for the certificate: the primal search otherwise runs to the hard
    # stop and leaves the branch-and-bound only the root box on tight budgets.
    bnb_reserve = min(0.03, 0.25 * clock.hard) if has_interval else 0.0
    clock.hard -= bnb_reserve

    try:
        if obj.check_gradient(rng):
            x_b, f_b, settled = _basin_search(obj, rng, clock)
            if not settled and not clock.out():
                _cmaes_ipop(obj, rng, clock, obj.best_x)
        else:
            # Value-only mode: the published gradient is not the derivative of `value`.
            _cmaes_ipop(obj, rng, clock, 0.5 * (lo + hi))
        if not clock.out():
            _polish(obj, obj.best_x, clock)
    except _BudgetExhausted:
        pass  # the published evaluation limit is reached: keep the incumbent
    x_best = np.clip(obj.best_x, lo, hi)
    f_best = obj.best_f
    clock.hard += bnb_reserve

    f_lb: float | None = None
    if has_interval:
        # The bound only uses interval calls (never value calls), so it runs even after the
        # evaluation budget is spent; it stops on the wall clock or an interval refusal.
        remaining = max(0.0, clock.hard - clock.elapsed())
        if clock.published_max_s:
            bnb_cap = remaining
        else:
            bnb_cap = min(remaining, max(0.025, _DEFAULT_BNB_TARGET_WALL_S - clock.elapsed()))
        f_lb = _interval_bnb(obj, clock, time_cap=bnb_cap)
        if obj.best_f < f_best and not clock.out():
            try:
                _polish(obj, obj.best_x, clock)
            except _BudgetExhausted:
                pass
        x_best = np.clip(obj.best_x, lo, hi)
        f_best = obj.best_f
        if f_lb is not None:
            f_lb = min(f_lb, float(np.nextafter(np.nextafter(f_best, -np.inf), -np.inf)))
    return x_best, float(f_best), f_lb
