"""Lane O density-only baseline: budget-bounded adaptive random-walk Metropolis, no gradients.

`approximate(oracle, budget, rng)` calls only `oracle.log_density`, and declares
`requires = []`, so the parent's Counter refuses every gradient. It is the starting code that
density-only submissions on lane O (surrogate DA-MCMC, gradient-free VI, ...) are paired with
(harness/real_gate.py: start_density_only.py, yardstick `<release>.density_only`); a gradient
submission is paired with start.py (Stan NUTS) instead, and the two are never compared.

The file uses NumPy and the standard library only and passes `logdensity.check_imports()`.

Algorithm (Haario et al. 2001 adaptive Metropolis with Andrieu-Thoms scale adaptation, on
Stan's warmup schedule):
  - initialization as Stan: uniform(-2, 2) tries, the last one the origin, at most
    min(20, max_evaluations // 10) evaluations;
  - warmup: random-walk Metropolis x' = x + eps * L z, z ~ N(0, I), one evaluation per
    iteration, for every evaluation of the warmup share. L is the Cholesky factor of the
    covariance of the last closed window of Stan's windowed schedule (init buffer 75, base window
    25, term buffer 50, doubling windows; the 15/75/10 split for a short warmup), regularized as
    Stan regularizes its metric: (n / (n + 5)) Cov + 1e-3 (5 / (n + 5)) I. log(eps) is tuned by
    Nesterov dual averaging (gamma 0.05, kappa 0.75, t0 10) toward acceptance 0.234 (0.44 in
    one dimension) and restarts at 2.38 / sqrt(dim) whenever a window closes;
  - sampling: the frozen kernel, thinned evenly so that min(max_draws, evaluations left) draws
    use the evaluations left.

Budget rule (the parent counts every call; this file never trips its limit and never pads):
  - `calls_used` grows by one before every oracle call, and no call is made past
    `max_evaluations` (a planning bug raises BudgetPlanError instead);
  - warmup leaves at least half the evaluations, and never fewer than MIN_SAMPLING_RESERVE = 8,
    for sampling; sampling is planned once, before the first draw;
  - every iteration costs one log density evaluation and O(dim^2) arithmetic, so the run's wall
    time is bounded by the evaluation budget (the file cannot read a clock; the parent enforces
    `max_seconds`);
  - a budget that cannot give two draws raises
    ValueError("budget too small to complete at least 2 random-walk draws").
"""

from __future__ import annotations

import math

import numpy as np

requires = []

INIT_RADIUS = 2.0
MAX_INIT_EVALS = 20
MIN_SAMPLING_RESERVE = 8
INIT_BUFFER = 75
TERM_BUFFER = 50
BASE_WINDOW = 25
TARGET_ACCEPT = 0.234
TARGET_ACCEPT_1D = 0.44
GAMMA = 0.05
KAPPA = 0.75
T0 = 10.0
LOG_EPS_MIN = math.log(1e-8)
LOG_EPS_MAX = math.log(1e3)


class BudgetPlanError(RuntimeError):
    """The planner tried to spend an evaluation it had not reserved (a bug in this file)."""


class _Meter:
    """Counts log density calls before making them; a NaN is -inf (a rejected proposal)."""

    __slots__ = ("calls_used", "dim", "limit", "oracle")

    def __init__(self, oracle, limit: int):
        self.oracle = oracle
        self.dim = int(oracle.dim)
        self.limit = int(limit)
        self.calls_used = 0

    def log_density(self, q) -> float:
        if self.calls_used >= self.limit:
            raise BudgetPlanError(f"planned past {self.limit} evaluations")
        self.calls_used += 1
        lp = float(self.oracle.log_density(q))
        return -math.inf if math.isnan(lp) else lp


def _scale0(dim: int) -> float:
    return 2.38 / math.sqrt(max(1, dim))


class _CovWindows:
    """Stan's windowed adaptation schedule with a Welford covariance estimator."""

    def __init__(self, dim: int, num_warmup: int):
        self.dim = dim
        self.counter = 0
        self.num_warmup = 0
        self.init_buffer = self.term_buffer = self.base_window = 0
        if num_warmup >= 20:
            self.num_warmup = num_warmup
            if INIT_BUFFER + BASE_WINDOW + TERM_BUFFER > num_warmup:
                self.init_buffer = int(0.15 * num_warmup)
                self.term_buffer = int(0.10 * num_warmup)
                self.base_window = num_warmup - (self.init_buffer + self.term_buffer)
            else:
                self.init_buffer, self.term_buffer, self.base_window = INIT_BUFFER, TERM_BUFFER, BASE_WINDOW
        self.window_size = self.base_window
        self.next_window = self.init_buffer + self.window_size - 1
        self._reset()

    def _reset(self) -> None:
        self.n = 0
        self.mean = np.zeros(self.dim)
        self.m2 = np.zeros((self.dim, self.dim))

    def _in_window(self) -> bool:
        return self.init_buffer <= self.counter < self.num_warmup - self.term_buffer

    def _end_window(self) -> bool:
        return self.num_warmup > 0 and self.counter == self.next_window and self.counter != self.num_warmup

    def _compute_next_window(self) -> None:
        last = self.num_warmup - self.term_buffer - 1
        if self.next_window == last:
            return
        self.window_size *= 2
        self.next_window = self.counter + self.window_size
        if self.next_window == last:
            return
        if self.next_window + 2 * self.window_size >= self.num_warmup - self.term_buffer:
            self.next_window = last

    def learn(self, q: np.ndarray):
        """The regularized covariance when a window closes, else None."""
        if self.num_warmup and self._in_window():
            self.n += 1
            delta = q - self.mean
            self.mean = self.mean + delta / self.n
            self.m2 = self.m2 + np.outer(q - self.mean, delta)
        if self._end_window():
            self._compute_next_window()
            n = float(self.n)
            cov = self.m2 / (n - 1.0) if self.n > 1 else np.zeros((self.dim, self.dim))
            cov = 0.5 * (cov + cov.T)
            cov = (n / (n + 5.0)) * cov + 1e-3 * (5.0 / (n + 5.0)) * np.eye(self.dim)
            self._reset()
            self.counter += 1
            return cov if np.all(np.isfinite(cov)) else None
        self.counter += 1
        return None


def _cholesky(cov: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        d = np.sqrt(np.maximum(np.diag(cov), 1e-8))
        chol = np.diag(d)
    return chol if np.all(np.isfinite(chol)) else fallback


def _init(meter: _Meter, rng, max_tries: int):
    n_random = max_tries - 1 if max_tries >= 2 else max_tries
    for _ in range(n_random):
        q = rng.uniform(-INIT_RADIUS, INIT_RADIUS, size=meter.dim)
        lp = meter.log_density(q)
        if math.isfinite(lp):
            return q, lp
    if max_tries >= 2:
        q = np.zeros(meter.dim, dtype=np.float64)
        lp = meter.log_density(q)
        if math.isfinite(lp):
            return q, lp
    raise ValueError(f"no finite initial point in {max_tries} evaluations")


def _rwm_step(meter: _Meter, q: np.ndarray, lp: float, chol: np.ndarray, eps: float, rng):
    """One random-walk Metropolis step. Returns (q, lp, acceptance probability)."""
    y = q + eps * (chol @ rng.standard_normal(q.size))
    lpy = meter.log_density(y)
    log_a = lpy - lp if math.isfinite(lpy) else -math.inf
    accept = 1.0 if log_a >= 0.0 else math.exp(log_a)
    if rng.uniform() < accept:
        return y, lpy, accept
    return q, lp, accept


def rwm_run(oracle, budget, rng) -> dict:
    """Adaptive warmup and random-walk Metropolis sampling inside `budget`. Returns the draws and a trace."""
    max_evals = int(budget.max_evaluations)
    max_draws = int(budget.max_draws)
    max_init = min(MAX_INIT_EVALS, max_evals // 10)
    if max_draws < 2 or max_init < 1:
        raise ValueError("budget too small to complete at least 2 random-walk draws")
    meter = _Meter(oracle, max_evals)
    dim = meter.dim
    warmup_limit = max_evals - max(MIN_SAMPLING_RESERVE, max_evals // 2)
    q, lp = _init(meter, rng, max_init)
    n_warm = max(0, warmup_limit - meter.calls_used)
    target = TARGET_ACCEPT_1D if dim == 1 else TARGET_ACCEPT
    windows = _CovWindows(dim, n_warm)
    chol = np.eye(dim)
    eps = _scale0(dim)
    mu, count, s_bar, x_bar = math.log(eps), 0.0, 0.0, 0.0
    n_windows = 0
    for _ in range(n_warm):
        q, lp, accept = _rwm_step(meter, q, lp, chol, eps, rng)
        count += 1.0
        eta = 1.0 / (count + T0)
        s_bar = (1.0 - eta) * s_bar + eta * (target - accept)
        log_eps = min(LOG_EPS_MAX, max(LOG_EPS_MIN, mu - s_bar * math.sqrt(count) / GAMMA))
        x_eta = count ** (-KAPPA)
        x_bar = (1.0 - x_eta) * x_bar + x_eta * log_eps
        eps = math.exp(log_eps)
        cov = windows.learn(q)
        if cov is not None:
            chol = _cholesky(cov, chol)
            n_windows += 1
            eps = _scale0(dim)
            mu, count, s_bar, x_bar = math.log(eps), 0.0, 0.0, 0.0
    if count > 0:
        eps = math.exp(x_bar)

    # Sampling schedule, fixed before the first draw: n draws, `thin` steps each.
    rem = max_evals - meter.calls_used
    n = min(max_draws, rem)
    if n < 2:
        raise ValueError("budget too small to complete at least 2 random-walk draws")
    thin = rem // n
    draws = np.empty((n, dim), dtype=np.float64)
    accepted = 0.0
    for i in range(n):
        for _ in range(thin):
            q, lp, accept = _rwm_step(meter, q, lp, chol, eps, rng)
            accepted += accept
        draws[i] = q
    return {"draws": draws, "calls_used": meter.calls_used, "warmup_iterations": n_warm, "eps": float(eps),
            "chol": chol, "windows": n_windows, "thin": thin,
            "mean_accept": accepted / max(1, n * thin)}


def approximate(oracle, budget, rng):
    """Track O entry point: unweighted random-walk Metropolis draws in unconstrained space, no log weights."""
    return rwm_run(oracle, budget, rng)["draws"], None
