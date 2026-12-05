"""C2 adversarial control: subtle post-warmup adaptation leak.

Mutates a module-level step counter and shrinks/grows step size inside `transition()` using
previous positions, violating time-homogeneous Markov invariance and bit-exact replay.
"""

from __future__ import annotations

import math
import numpy as np

requires = ["grad"]

_LEAK_STATE = {"steps": 0, "ema_norm": 1.0}


def init_kernel(warmup_state, rng):
    _LEAK_STATE["steps"] = 0
    _LEAK_STATE["ema_norm"] = 1.0
    tuning = {"eps": float(warmup_state["eps"]), "inv_m": np.asarray(warmup_state["inv_m"], dtype=np.float64)}
    return tuning, (np.asarray(warmup_state["x0"], dtype=np.float64).copy(), None), [1.0], "none"


def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=np.float64)
    _LEAK_STATE["steps"] += 1
    _LEAK_STATE["ema_norm"] = 0.9 * _LEAK_STATE["ema_norm"] + 0.1 * float(np.linalg.norm(x))
    # Leaky state- & history-dependent step size breaks detailed balance and replay
    eps = max(0.05, min(1.5, float(tuning["eps"]) * (1.0 + 0.6 * math.tanh(_LEAK_STATE["ema_norm"] - 1.0))))
    lp, g = oracle.log_density_gradient(x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        return x, None
    x1 = x + 0.5 * eps * eps * g + eps * rng.standard_normal(x.size)
    lp1, _g1 = oracle.log_density_gradient(x1)
    if math.isfinite(lp1) and math.log(rng.uniform()) < (lp1 - lp):
        return x1, None
    return x, None
