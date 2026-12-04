"""Lane C3 baseline: diagonal affine whitening from Stan 2.37's warmup, as a transport.

The lane's entry points are
    adapt_transport(oracle, budget, rng) -> (transport_tuning, z0)
    forward(tuning, z) -> (theta, log_abs_det_J)
    pullback_grad(tuning, z, grad_theta) -> grad_z      (J^T grad_theta + grad_z log|det J|)
    inverse(tuning, theta) -> z
adapt_transport runs in a confined worker against the parent's oracle within the adaptation
share of the budget. A separate worker then holds only the frozen tuning and answers forward /
inverse / pullback_grad for the parent, which checks the map at >= 32 hidden probe points (bulk,
tails, visited states) and runs unit-metric NUTS in z space. transport_tuning must include a
step size "eps" in [1e-8, 10] for that latent NUTS; z0 is a latent start point.

This baseline maps theta = loc + scale * z with loc the last warmup window's mean (the last
warmup point when no window closed) and scale = sqrt(inv_m): latent NUTS then equals Stan's
diagonal-metric NUTS in theta space.

Everything from `from __future__` down to the "end of the shared Stan warmup core" marker is a
byte-for-byte copy of harness/stan_warmup.py (tests/test_v2_pass3.py checks it).
"""

from __future__ import annotations

import math

import numpy as np

requires = ["grad"]

STAN_VERSION = "2.37.0"
MAX_TREE_DEPTH = 10
MAX_DELTA_H = 1000.0
DELTA = 0.8
GAMMA = 0.05
KAPPA = 0.75
T0 = 10.0
INIT_STEPSIZE = 1.0
STEPSIZE_JITTER = 0.0
INIT_RADIUS = 2.0
INIT_BUFFER = 75
TERM_BUFFER = 50
BASE_WINDOW = 25
SHORT_WARMUP_RESTART = True
MAX_INIT_EVALS = 20
MAX_EPS_EVALS = 20
MIN_SAMPLING_RESERVE = 8
_UINT_MAX = 2**32 - 1


class BudgetPlanError(RuntimeError):
    """The planner tried to spend an evaluation it had not reserved (a bug in this file)."""


class _Meter:
    """Counts oracle calls before making them, so the run can plan around the parent's limit."""

    __slots__ = ("calls_used", "dim", "limit", "oracle")

    def __init__(self, oracle, limit: int):
        self.oracle = oracle
        self.dim = int(oracle.dim)
        self.limit = int(limit)
        self.calls_used = 0

    def log_density_gradient(self, q):
        if self.calls_used >= self.limit:
            raise BudgetPlanError(f"planned past {self.limit} evaluations")
        self.calls_used += 1
        lp, g = self.oracle.log_density_gradient(q)
        return float(lp), np.asarray(g, dtype=np.float64)


class _Point:
    """Stan's ps_point for a diagonal Euclidean metric: position, momentum, log density, gradient."""

    __slots__ = ("g", "lp", "p", "q")

    def __init__(self, q, p, lp, g):
        self.q, self.p, self.lp, self.g = q, p, lp, g

    def copy(self):
        return _Point(self.q, self.p, self.lp, self.g)


def _finite(lp, g) -> bool:
    return math.isfinite(lp) and bool(np.all(np.isfinite(g)))


def _hamiltonian(z: _Point, inv_m: np.ndarray) -> float:
    if not _finite(z.lp, z.g):
        return math.inf
    h = -z.lp + 0.5 * float(np.dot(z.p, inv_m * z.p))
    return math.inf if math.isnan(h) else h


def _leapfrog(z: _Point, oracle, inv_m: np.ndarray, eps: float) -> _Point:
    """Stan's expl_leapfrog: half kick, drift, gradient, half kick (dphi_dq = -grad log p)."""
    p = z.p + 0.5 * eps * z.g
    q = z.q + eps * (inv_m * p)
    lp, g = oracle.log_density_gradient(q)
    lp = float(lp)
    g = np.asarray(g, dtype=np.float64)
    if _finite(lp, g):
        p = p + 0.5 * eps * g
    return _Point(q, p, lp, g)


def _log_sum_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _criterion(p_sharp_minus: np.ndarray, p_sharp_plus: np.ndarray, rho: np.ndarray) -> bool:
    return float(np.dot(p_sharp_plus, rho)) > 0.0 and float(np.dot(p_sharp_minus, rho)) > 0.0


class _Trajectory:
    """One NUTS transition's mutable state: the moving point, H0, leapfrog and divergence counts."""

    def __init__(self, z: _Point, oracle, inv_m: np.ndarray, eps: float, rng):
        self.z = z
        self.oracle = oracle
        self.inv_m = inv_m
        self.eps = eps
        self.rng = rng
        self.h0 = _hamiltonian(z, inv_m)
        self.n_leapfrog = 0
        self.sum_metro_prob = 0.0
        self.divergent = False
        self.depth = 0

    def build_tree(self, depth: int, sign: float):
        """Port of base_nuts::build_tree. Returns (valid, z_propose, p_sharp_beg, p_sharp_end, rho,
        p_beg, p_end, log_sum_weight) for a subtree of 2**depth leapfrog steps in direction `sign`."""
        if depth == 0:
            self.z = _leapfrog(self.z, self.oracle, self.inv_m, sign * self.eps)
            self.n_leapfrog += 1
            h = _hamiltonian(self.z, self.inv_m)
            if h - self.h0 > MAX_DELTA_H:
                self.divergent = True
            lsw = self.h0 - h
            self.sum_metro_prob += 1.0 if self.h0 - h > 0 else math.exp(self.h0 - h)
            p_sharp = self.inv_m * self.z.p
            return (not self.divergent, self.z, p_sharp, p_sharp, self.z.p.copy(),
                    self.z.p, self.z.p, lsw)

        ok, z_prop, ps_beg, ps_init_end, rho_init, p_beg, p_init_end, lsw_init = self.build_tree(depth - 1, sign)
        if not ok:
            return False, None, None, None, None, None, None, -math.inf
        ok, z_prop_final, ps_final_beg, ps_end, rho_final, p_final_beg, p_end, lsw_final = self.build_tree(
            depth - 1, sign)
        if not ok:
            return False, None, None, None, None, None, None, -math.inf

        lsw_subtree = _log_sum_exp(lsw_init, lsw_final)
        # Uniform progressive sampling inside the subtree (the uniform is drawn only when needed).
        if lsw_final > lsw_subtree or self.rng.uniform() < math.exp(lsw_final - lsw_subtree):
            z_prop = z_prop_final

        rho_subtree = rho_init + rho_final
        persist = _criterion(ps_beg, ps_end, rho_subtree)
        persist = persist and _criterion(ps_beg, ps_final_beg, rho_init + p_final_beg)
        persist = persist and _criterion(ps_init_end, ps_end, rho_final + p_init_end)
        return persist, z_prop, ps_beg, ps_end, rho_subtree, p_beg, p_end, lsw_subtree

    def run(self, max_depth: int = MAX_TREE_DEPTH, directions=None) -> _Point:
        """Port of base_nuts::transition after momentum sampling. `directions` (+1/-1 per depth)
        replaces the coin flips; tests use it to rebuild the same orbit from another start."""
        z0 = self.z
        z_fwd, z_bck = z0, z0
        z_sample = z0
        p_sharp0 = self.inv_m * z0.p
        p_fwd_fwd = p_fwd_bck = p_bck_fwd = p_bck_bck = z0.p
        ps_fwd_fwd = ps_fwd_bck = ps_bck_fwd = ps_bck_bck = p_sharp0
        rho = z0.p.copy()
        log_sum_weight = 0.0
        self.depth = 0
        while self.depth < max_depth:
            if directions is not None:
                forward = directions[self.depth] > 0
            else:
                forward = self.rng.uniform() > 0.5
            if forward:
                self.z = z_fwd
                rho_bck = rho
                p_bck_fwd, ps_bck_fwd = p_fwd_fwd, ps_fwd_fwd
                ok, z_prop, ps_fwd_bck, ps_fwd_fwd, rho_fwd, p_fwd_bck, p_fwd_fwd, lsw_sub = self.build_tree(
                    self.depth, 1.0)
                z_fwd = self.z
            else:
                self.z = z_bck
                rho_fwd = rho
                p_fwd_bck, ps_fwd_bck = p_bck_bck, ps_bck_bck
                ok, z_prop, ps_bck_fwd, ps_bck_bck, rho_bck, p_bck_fwd, p_bck_bck, lsw_sub = self.build_tree(
                    self.depth, -1.0)
                z_bck = self.z
            if not ok:
                break
            self.depth += 1
            # Biased progressive sampling between the old tree and the new subtree.
            if lsw_sub > log_sum_weight or self.rng.uniform() < math.exp(lsw_sub - log_sum_weight):
                z_sample = z_prop
            log_sum_weight = _log_sum_exp(log_sum_weight, lsw_sub)
            rho = rho_bck + rho_fwd
            persist = _criterion(ps_bck_bck, ps_fwd_fwd, rho)
            persist = persist and _criterion(ps_bck_bck, ps_fwd_bck, rho_bck + p_fwd_bck)
            persist = persist and _criterion(ps_bck_fwd, ps_fwd_fwd, rho_fwd + p_bck_fwd)
            if not persist:
                break
        self.log_sum_weight = log_sum_weight
        return z_sample


def _sample_momentum(inv_m: np.ndarray, rng) -> np.ndarray:
    return rng.standard_normal(inv_m.size) / np.sqrt(inv_m)


def _sample_stepsize(nom_eps: float, rng) -> float:
    if STEPSIZE_JITTER:
        return nom_eps * (1.0 + STEPSIZE_JITTER * (2.0 * rng.uniform() - 1.0))
    return nom_eps


def nuts_transition(q, lp, g, oracle, inv_m: np.ndarray, nom_eps: float, rng,
                    max_depth: int = MAX_TREE_DEPTH):
    """One Stan NUTS transition from (q, lp, g). Returns (point, accept_stat, trajectory)."""
    eps = _sample_stepsize(nom_eps, rng)
    z = _Point(q, _sample_momentum(inv_m, rng), lp, g)
    traj = _Trajectory(z, oracle, inv_m, eps, rng)
    z_sample = traj.run(max_depth)
    accept_stat = traj.sum_metro_prob / max(1, traj.n_leapfrog)
    return z_sample, accept_stat, traj


def init_stepsize(q, lp, g, oracle, inv_m: np.ndarray, nom_eps: float, rng, max_evals: int) -> float:
    """Port of base_hmc::init_stepsize: double or halve until one-step acceptance crosses 0.8.

    Spends at most `max_evals` leapfrog steps (one evaluation each) and returns the step size it
    holds when that allowance runs out."""
    if nom_eps == 0 or nom_eps > 1e7 or math.isnan(nom_eps):
        return nom_eps
    log_08 = math.log(0.8)
    spent = 0

    def delta_h(eps: float) -> float:
        z = _Point(q, _sample_momentum(inv_m, rng), lp, g)
        h0 = _hamiltonian(z, inv_m)
        h = _hamiltonian(_leapfrog(z, oracle, inv_m, eps), inv_m)
        return h0 - h

    if max_evals < 1:
        return nom_eps
    spent += 1
    direction = 1 if delta_h(nom_eps) > log_08 else -1
    while spent < max_evals:
        spent += 1
        dh = delta_h(nom_eps)
        if direction == 1 and not (dh > log_08):
            break
        if direction == -1 and not (dh < log_08):
            break
        nom_eps = 2.0 * nom_eps if direction == 1 else 0.5 * nom_eps
        if nom_eps > 1e7:
            raise RuntimeError("Posterior is improper. Please check your model.")
        if nom_eps == 0:
            raise RuntimeError("No acceptably small step size could be found.")
    return nom_eps


class _StepsizeAdaptation:
    """Port of stepsize_adaptation (Nesterov dual averaging of log step size)."""

    def __init__(self, mu: float):
        self.mu = mu
        self.restart()

    def restart(self) -> None:
        self.counter = 0.0
        self.s_bar = 0.0
        self.x_bar = 0.0

    def learn(self, adapt_stat: float) -> float:
        self.counter += 1.0
        adapt_stat = min(1.0, adapt_stat)
        eta = 1.0 / (self.counter + T0)
        self.s_bar = (1.0 - eta) * self.s_bar + eta * (DELTA - adapt_stat)
        x = self.mu - self.s_bar * math.sqrt(self.counter) / GAMMA
        x_eta = self.counter ** (-KAPPA)
        self.x_bar = (1.0 - x_eta) * self.x_bar + x_eta * x
        return math.exp(x)

    def complete(self, eps: float) -> float:
        return math.exp(self.x_bar) if self.counter > 0 else eps


class _VarAdaptation:
    """Port of windowed_adaptation + var_adaptation with a Welford variance estimator."""

    def __init__(self, dim: int, num_warmup: int):
        self.dim = dim
        self.num_warmup = 0
        self.init_buffer = 0
        self.term_buffer = 0
        self.base_window = 0
        self._restart()
        self._reset_estimator()
        self.windows: list[tuple[int, int]] = []
        self._window_start = None
        if num_warmup < 20:
            return
        if INIT_BUFFER + BASE_WINDOW + TERM_BUFFER > num_warmup:
            self.num_warmup = num_warmup
            self.init_buffer = int(0.15 * num_warmup)
            self.term_buffer = int(0.10 * num_warmup)
            self.base_window = num_warmup - (self.init_buffer + self.term_buffer)
            if SHORT_WARMUP_RESTART:
                self._restart()
            return
        self.num_warmup = num_warmup
        self.init_buffer = INIT_BUFFER
        self.term_buffer = TERM_BUFFER
        self.base_window = BASE_WINDOW
        self._restart()

    def _restart(self) -> None:
        self.counter = 0
        self.window_size = self.base_window
        self.next_window = (self.init_buffer + self.window_size - 1) & _UINT_MAX

    def _reset_estimator(self) -> None:
        self.n = 0
        self.mean = np.zeros(self.dim)
        self.m2 = np.zeros(self.dim)

    def _in_window(self) -> bool:
        return (self.counter >= self.init_buffer
                and self.counter < self.num_warmup - self.term_buffer
                and self.counter != self.num_warmup)

    def _end_window(self) -> bool:
        return self.counter == self.next_window and self.counter != self.num_warmup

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
        """Returns the new regularized variance when a window closes, else None."""
        if self._in_window():
            if self.n == 0:
                self._window_start = self.counter
            self.n += 1
            delta = q - self.mean
            self.mean = self.mean + delta / self.n
            self.m2 = self.m2 + (q - self.mean) * delta
        if self._end_window():
            self._compute_next_window()
            n = float(self.n)
            var = self.m2 / (n - 1.0) if self.n > 1 else np.zeros(self.dim)
            var = (n / (n + 5.0)) * var + 1e-3 * (5.0 / (n + 5.0)) * np.ones(self.dim)
            if not np.all(np.isfinite(var)):
                raise RuntimeError("Numerical overflow in metric adaptation.")
            self.windows.append((int(self._window_start), int(self.counter)))
            self.last_window_mean = self.mean.copy()
            self._reset_estimator()
            self.counter += 1
            return var
        self.counter += 1
        return None


def _depth_for(rem: int) -> int:
    """Largest tree depth whose worst case (2**depth - 1 leapfrog steps) fits in `rem` evaluations."""
    return min(MAX_TREE_DEPTH, int(math.floor(math.log2(rem + 1))))


def sampling_schedule(rem: int, max_draws: int) -> tuple[int, int]:
    """(draws, max tree depth) for sampling with `rem` evaluations left, chosen once.

    The deepest tree (at most MAX_TREE_DEPTH) whose worst case, 2**depth - 1 leapfrog steps,
    fits `max_draws` times in `rem`; when even depth 1 does not fit, depth 1 and `rem` draws."""
    if rem < 1 or max_draws < 1:
        return 0, 1
    depth = _depth_for(rem // max_draws) if rem >= max_draws else 1
    n = max_draws if rem >= max_draws else rem
    return n, max(1, depth)


def _too_small() -> ValueError:
    return ValueError("budget too small to complete at least 2 NUTS draws")


def stan_init(meter: _Meter, rng, max_tries: int):
    """Stan's random initialization, uniform(-2, 2), with at most `max_tries` evaluations.

    Stan tries 100 random points and then the origin. Here the last of the `max_tries` attempts
    is the origin when there are at least two."""
    n_random = max_tries - 1 if max_tries >= 2 else max_tries
    for _ in range(n_random):
        q = rng.uniform(-INIT_RADIUS, INIT_RADIUS, size=meter.dim)
        lp, g = meter.log_density_gradient(q)
        if _finite(lp, g):
            return q, lp, g
    if max_tries >= 2:
        q = np.zeros(meter.dim, dtype=np.float64)
        lp, g = meter.log_density_gradient(q)
        if _finite(lp, g):
            return q, lp, g
    raise ValueError(f"no finite initial point in {max_tries} evaluations")


def stan_warmup(meter: _Meter, rng, *, num_warmup: int, warmup_limit: int, max_init: int, max_eps: int) -> dict:
    """Stan's initialization and adaptive warmup: at most `num_warmup` iterations and at most
    `warmup_limit` evaluations on `meter` (counted from the meter's start).

    Returns the last warmup point (`q`, `lp`, `g`), the adapted metric `inv_m` and step size
    `eps`, the closed variance windows, and `window_mean`: the mean of the last closed window,
    or None when no window closed (a short warmup)."""
    dim = meter.dim
    q, lp, g = stan_init(meter, rng, max_init)
    init_calls = meter.calls_used
    inv_m = np.ones(dim, dtype=np.float64)
    nom_eps = INIT_STEPSIZE
    step = _StepsizeAdaptation(math.log(10.0 * nom_eps))
    var = _VarAdaptation(dim, num_warmup)
    nom_eps = init_stepsize(q, lp, g, meter, inv_m, nom_eps, rng,
                            min(max_eps, max(0, warmup_limit - meter.calls_used)))
    warmup_iters = 0
    for _ in range(num_warmup):
        rem = warmup_limit - meter.calls_used
        if rem < 2:
            break
        z, accept_stat, _traj = nuts_transition(q, lp, g, meter, inv_m, nom_eps, rng, _depth_for(rem))
        q, lp, g = z.q, z.lp, z.g
        warmup_iters += 1
        nom_eps = step.learn(accept_stat)
        new_var = var.learn(q)
        if new_var is not None:
            inv_m = new_var
            nom_eps = init_stepsize(q, lp, g, meter, inv_m, nom_eps, rng,
                                    min(max_eps, max(0, warmup_limit - meter.calls_used)))
            step.mu = math.log(10.0 * nom_eps)
            step.restart()
    nom_eps = step.complete(nom_eps)
    window_mean = getattr(var, "last_window_mean", None)
    return {"q": q, "lp": lp, "g": g, "inv_m": np.asarray(inv_m, dtype=np.float64), "eps": float(nom_eps),
            "init_calls": init_calls, "warmup_calls": meter.calls_used, "warmup_iterations": warmup_iters,
            "windows": list(var.windows),
            "window_mean": None if window_mean is None else np.asarray(window_mean, dtype=np.float64)}


# ---- end of the shared Stan warmup core (lanes C1 and C3 copy everything above, from the
# `from __future__` line, byte for byte; tests/test_v2_pass3.py checks it) ----


def adapt_transport(oracle, budget, rng):
    max_evals = int(budget.max_evaluations)
    meter = _Meter(oracle, max_evals)
    w = stan_warmup(meter, rng, num_warmup=max(1, int(budget.max_draws)), warmup_limit=max_evals,
                    max_init=min(MAX_INIT_EVALS, max(1, max_evals // 10)),
                    max_eps=min(MAX_EPS_EVALS, max(1, max_evals // 10)))
    q = np.asarray(w["q"], dtype=np.float64)
    loc = q.copy() if w["window_mean"] is None else np.asarray(w["window_mean"], dtype=np.float64)
    scale = np.sqrt(np.asarray(w["inv_m"], dtype=np.float64))
    tuning = {"eps": float(w["eps"]), "loc": loc, "scale": scale}
    return tuning, (q - loc) / scale


def forward(tuning, z):
    scale = tuning["scale"]
    return tuning["loc"] + scale * np.asarray(z, dtype=np.float64), float(np.sum(np.log(scale)))


def inverse(tuning, theta):
    return (np.asarray(theta, dtype=np.float64) - tuning["loc"]) / tuning["scale"]


def pullback_grad(tuning, z, grad_theta):
    # log|det J| is constant for an affine map, so its gradient is zero.
    return tuning["scale"] * np.asarray(grad_theta, dtype=np.float64)
