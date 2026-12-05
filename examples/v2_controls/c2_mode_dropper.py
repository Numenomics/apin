"""C2 adversarial control: mode-dropping / stuck tiny-step random walk.

Preserves exact detailed balance locally, yet takes step size 1e-4 so chains initialized in
dispersed tails or one mode never mix across the support: must be rejected by dispersed-start mixing.
"""

from __future__ import annotations

import math
import numpy as np

requires = ["grad"]


def init_kernel(warmup_state, rng):
    tuning = {"eps": 1e-4}
    return tuning, (np.asarray(warmup_state["x0"], dtype=np.float64).copy(), None), [1.0], "none"


def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=np.float64)
    lp, _ = oracle.log_density_gradient(x)
    if not math.isfinite(lp):
        return x, None
    x1 = x + float(tuning["eps"]) * rng.standard_normal(x.size)
    lp1, _ = oracle.log_density_gradient(x1)
    if math.isfinite(lp1) and math.log(rng.uniform()) < (lp1 - lp):
        return x1, None
    return x, None
