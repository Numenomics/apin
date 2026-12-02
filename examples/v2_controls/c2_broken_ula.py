"""C2 negative control: unadjusted Langevin (no Metropolis correction).

Each step takes a few Euler-Maruyama steps of the preconditioned Langevin diffusion with the
parent's warmup step size doubled and accepts every move. The discretization error is never corrected,
so the kernel's stationary law is not the target: the exact-draw invariance gate must reject it.
"""

from __future__ import annotations

import math

import numpy as np

requires = ["grad"]
SUB_STEPS = 4
STEP_SCALE = 2.0  # twice the warmup step: a clear (not marginal) discretization bias


def init_kernel(warmup_state, rng):
    tuning = {"eps": float(warmup_state["eps"]), "inv_m": np.asarray(warmup_state["inv_m"], dtype=np.float64)}
    return tuning, (np.asarray(warmup_state["x0"], dtype=np.float64).copy(), None), [1.0], "none"


def transition(tuning, chain, oracle, rng):
    x0 = np.asarray(chain.position, dtype=np.float64)
    x = x0.copy()
    h = STEP_SCALE * float(tuning["eps"])
    inv_m = tuning["inv_m"]
    for _ in range(SUB_STEPS):
        lp, g = oracle.log_density_gradient(x)
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            return x0, None
        x = x + 0.5 * h * h * inv_m * np.asarray(g) + h * np.sqrt(inv_m) * rng.standard_normal(x.size)
    lp, _g = oracle.log_density_gradient(x)  # the returned point is evaluated (provenance)
    return (x if math.isfinite(lp) else x0), None
