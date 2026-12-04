"""C2 positive control: a lifted (guided-walk) Metropolis kernel with Rademacher velocities.

aux = (s, u) with aux_spec {"kind": "product", "parts": [{"kind": "rademacher"}, "standard_normal"]}:
s in {-1, +1}^d is a per-coordinate direction, u ~ N(0, I) sets the step lengths. Each step:
  1. refresh each s_i to a fresh +-1 with probability REFRESH, and u <- a u + sqrt(1 - a^2) xi
     (each keeps its own marginal and leaves x alone);
  2. propose x' = x + h * s * |u| (h from the warmup's eps and inv_m). The map
     (x, s, u) -> (x + h s |u|, -s, u) is a volume-preserving involution, so accepting it with
     probability min(1, pi(x') / pi(x)) and then flipping s keeps pi(x) U(s) N(u) invariant:
     accept -> (x', s, u), reject -> (x, -s, u).
The kernel is non-reversible: s keeps the walk going one way until a rejection turns it round.
"""

from __future__ import annotations

import math

import numpy as np

requires = []
REFRESH = 0.1
ALPHA = 0.9
STEP_SCALE = 1.0
AUX_SPEC = {"kind": "product", "parts": [{"kind": "rademacher"}, "standard_normal"]}


def init_kernel(warmup_state, rng):
    x0 = np.asarray(warmup_state["x0"], dtype=np.float64)
    h = STEP_SCALE * float(warmup_state["eps"]) * np.sqrt(np.asarray(warmup_state["inv_m"], dtype=np.float64))
    aux0 = (np.ones(x0.size), np.zeros(x0.size))
    return {"h": h}, (x0.copy(), aux0), [1.0], AUX_SPEC


def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=np.float64)
    s = np.asarray(chain.aux[0], dtype=np.float64).copy()
    u = np.asarray(chain.aux[1], dtype=np.float64)
    flip = rng.uniform(size=x.size) < REFRESH
    s[flip] = rng.choice([-1.0, 1.0], size=int(flip.sum()))
    u = ALPHA * u + math.sqrt(1.0 - ALPHA * ALPHA) * rng.standard_normal(x.size)
    prop = x + tuning["h"] * s * np.abs(u)
    lp0, lp1 = oracle.log_density(x), oracle.log_density(prop)
    if math.isfinite(lp1) and math.log(rng.uniform()) < lp1 - lp0:
        return prop, (s, u)
    return x, (-s, u)
