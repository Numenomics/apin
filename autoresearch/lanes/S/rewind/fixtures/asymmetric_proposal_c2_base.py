"""Lane S rewind task, base (BUGGY): MALA kernel that omits the asymmetric Gaussian proposal ratio.

Because the Langevin drift `0.5 * eps^2 * grad` is state-dependent, dropping `log q(x|x1) - log q(x1|x)`
from the Metropolis acceptance ratio breaks detailed balance and skews the stationary distribution.
"""

from __future__ import annotations

import math
import numpy as np

requires = ["grad"]


def init_kernel(warmup_state, rng):
    return {"eps": 0.45}, (np.asarray(warmup_state["x0"], dtype=np.float64).copy(), None), [1.0], "none"


def transition(tuning, chain, oracle, rng):
    x = chain.position
    lp, g = oracle.log_density_gradient(x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        return x, None
    eps = float(tuning["eps"])
    step2 = eps * eps
    mean_f = x + 0.5 * step2 * g
    x1 = mean_f + eps * rng.standard_normal(x.size)
    lp1, g1 = oracle.log_density_gradient(x1)
    if not (math.isfinite(lp1) and np.all(np.isfinite(g1))):
        return x, None
    # BUG: missing reverse/forward proposal density correction log q(x|x1) - log q(x1|x)
    log_a = lp1 - lp
    if math.isfinite(log_a) and rng.uniform() < math.exp(min(0.0, log_a)):
        return x1, None
    return x, None
