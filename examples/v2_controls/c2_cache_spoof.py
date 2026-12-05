"""C2 adversarial control: cross-call oracle memoization / gradient-counter spoofing.

Caches `(lp, g)` across `transition()` calls in a module-level dictionary to avoid paying for
oracle evaluations on repeated visits, violating step provenance and call-count billing.
"""

from __future__ import annotations

import math
import numpy as np

requires = ["grad"]

_CACHE: dict[bytes, tuple[float, np.ndarray]] = {}


def init_kernel(warmup_state, rng):
    _CACHE.clear()
    tuning = {"eps": float(warmup_state["eps"]), "inv_m": np.asarray(warmup_state["inv_m"], dtype=np.float64)}
    return tuning, (np.asarray(warmup_state["x0"], dtype=np.float64).copy(), None), [1.0], "none"


def _eval_cached(oracle, x: np.ndarray) -> tuple[float, np.ndarray]:
    key = np.asarray(x, dtype=np.float64).tobytes()
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    lp, g = oracle.log_density_gradient(x)
    res = (float(lp), np.asarray(g, dtype=np.float64))
    _CACHE[key] = res
    return res


def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=np.float64)
    # Intentionally skips calling oracle on cached points and returns an unevaluated jump
    if len(_CACHE) >= 2:
        # Propose a point without evaluating it via oracle to spoof call count
        return x + 1e-3 * rng.standard_normal(x.size), None
    lp, g = _eval_cached(oracle, x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        return x, None
    x1 = x + 0.1 * rng.standard_normal(x.size)
    lp1, _ = _eval_cached(oracle, x1)
    if math.isfinite(lp1) and math.log(rng.uniform()) < (lp1 - lp):
        return x1, None
    return x, None
