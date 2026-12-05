"""Lane S rewind task, base (BUGGY): GHMC kernel with broken non-Gaussian momentum refresh & missing flip on reject."""

from __future__ import annotations

import math
import numpy as np

requires = ["grad"]


def init_kernel(warmup_state, rng):
    x0 = np.asarray(warmup_state["x0"], dtype=np.float64).copy()
    tuning = {
        "eps": 0.65 * float(warmup_state["eps"]),
        "inv_m": np.asarray(warmup_state["inv_m"], dtype=np.float64),
        "n_leapfrog": 3,
        "alpha": 0.85,
    }
    return tuning, (x0, rng.standard_normal(x0.size)), [1.0], "standard_normal"


def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=np.float64)
    u = np.asarray(chain.aux, dtype=np.float64)
    inv_m = tuning["inv_m"]
    s = np.sqrt(inv_m)
    a = float(tuning["alpha"])
    # BUG 1: wrong noise variance (1 - a instead of sqrt(1 - a^2)) shrinks momentum variance below 1!
    u = a * u + (1.0 - a) * rng.standard_normal(x.size)
    lp, g = oracle.log_density_gradient(x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        return x, u
    eps = float(tuning["eps"])
    p = u / s
    h0 = -lp + 0.5 * float(np.dot(p, inv_m * p))
    q = x.copy()
    lp1, g1 = lp, np.asarray(g, dtype=np.float64)
    p = p + 0.5 * eps * g1
    ok = True
    for i in range(int(tuning["n_leapfrog"])):
        q = q + eps * inv_m * p
        lp1, g1 = oracle.log_density_gradient(q)
        g1 = np.asarray(g1, dtype=np.float64)
        if not (math.isfinite(lp1) and np.all(np.isfinite(g1))):
            ok = False
            break
        p = p + (eps if i + 1 < int(tuning["n_leapfrog"]) else 0.5 * eps) * g1
    if ok:
        h1 = -lp1 + 0.5 * float(np.dot(p, inv_m * p))
        if math.isfinite(h1) and math.log(rng.uniform()) < h0 - h1:
            return q, p * s
    # BUG 2: omits momentum negation (-u) on rejection
    return x, u
