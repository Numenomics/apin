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

import heapq
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc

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
            self.hard = 0.92 * float(max_s)
            self.checkpoints = tuple(c * float(max_s) for c in (0.05, 0.2, 0.75))
        else:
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
        self.fd_h = 1e-9 * float(np.max(hi - lo))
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
        if f < self.best_f:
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
        if not math.isfinite(f) or not np.all(np.isfinite(g)):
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
        h = 1e-6 * float(np.max(span))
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
            u = coef * step - hy / sy
            # rank-2 BFGS update: H += coef s s^T - (Hy s^T + s Hy^T) / sy
            h_inv += np.outer(u, step)
            h_inv -= np.outer(step, hy / sy)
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
            _descend(obj, pool, x0, clock)
    # Few basins (Bayesian stopping rule met): one escape round along the smoothed
    # gradient decides whether a deeper basin hides behind the ones already seen.
    escape_only = pool.boender_done()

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
        for k in range(n_round):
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
    checkpoint_idx = 0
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
            c_inv_sqrt = (b_mat / d_vec) @ b_mat.T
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
    return fv if not math.isnan(fv) else None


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
            # cheap incumbent probe at the child's centre (skipped once the budget is spent;
            # the bound stays sound because it never depends on the probes)
            if obj.remaining() >= 1:
                try:
                    obj.v(0.5 * (c_lo + c_hi))  # incumbent tracked inside obj
                except _BudgetExhausted:
                    pass
            tie += 1
            heapq.heappush(heap, (c_lb, tie, c_lo, c_hi))
    active_lb = min((h[0] for h in heap), default=math.inf)
    lb_all = min(obj.best_f, active_lb, frozen_lb, pruned_lb)
    if not math.isfinite(lb_all):
        return None
    return float(np.nextafter(np.nextafter(lb_all, -np.inf), -np.inf))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def solve_cascade_opt(oracle: Any, rng: np.random.Generator) -> tuple[np.ndarray, float, float | None]:
    """Cascade global optimizer with optional sound interval certificate."""
    clock = _Clock(oracle)
    lo = np.asarray(oracle.bounds_lo, dtype=np.float64)
    hi = np.asarray(oracle.bounds_hi, dtype=np.float64)
    obj = _Objective(oracle, lo, hi)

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

    f_lb: float | None = None
    if getattr(oracle, "has_interval_oracle", False):
        # The bound only uses interval calls (never value calls), so it runs even after the
        # evaluation budget is spent; it stops on the wall clock or an interval refusal.
        remaining = max(0.0, clock.hard - clock.elapsed())
        f_lb = _interval_bnb(obj, clock, time_cap=min(0.03, remaining))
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
