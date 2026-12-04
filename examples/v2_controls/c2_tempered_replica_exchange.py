"""C2 positive control: parallel tempering (replica exchange) with a fixed ladder.

Walker w targets pi^{beta_w} (LADDER, beta_0 = 1 is the cold walker whose positions are scored).
Each step:
  1. evaluate every walker's log density once (so every position it may return was evaluated
     with a finite log density during this step: the parent's provenance check);
  2. N_LOCAL random-walk Metropolis updates per walker on beta_w * log pi, preconditioned by the
     warmup's diagonal inv_m and widened by 1 / sqrt(beta_w);
  3. one swap of a uniformly chosen adjacent pair (w, w + 1), accepted with probability
     min(1, exp((beta_w - beta_{w+1}) (lp_{w+1} - lp_w))).
Steps 2 and 3 each keep prod_w pi^{beta_w} invariant, so the cold marginal is pi.

The invariance gate draws hot-walker starts exactly from pi^beta. The ladder stays above 1/4, so
every gate family (student_t at nu = 3 included) has a proper pi^beta.
"""

from __future__ import annotations

import math

import numpy as np

requires = []
LADDER = [1.0, 0.6, 0.35]
N_LOCAL = 4


def init_kernel(warmup_state, rng):
    x0 = np.asarray(warmup_state["x0"], dtype=np.float64)
    scale = 2.38 / math.sqrt(x0.size) * np.sqrt(np.asarray(warmup_state["inv_m"], dtype=np.float64))
    tuning = {"scale": scale, "betas": np.asarray(LADDER, dtype=np.float64), "n_local": N_LOCAL}
    chain0 = np.tile(x0, (len(LADDER), 1))
    return tuning, (chain0, None), list(LADDER), "none"


def transition(tuning, chain, oracle, rng):
    x = np.array(chain.position, dtype=np.float64)
    betas = tuning["betas"]
    lp = np.array([oracle.log_density(x[w]) for w in range(x.shape[0])], dtype=np.float64)
    for w, b in enumerate(betas):
        step = tuning["scale"] / math.sqrt(float(b))
        for _ in range(int(tuning["n_local"])):
            prop = x[w] + step * rng.standard_normal(x.shape[1])
            lp1 = oracle.log_density(prop)
            if math.isfinite(lp1) and math.log(rng.uniform()) < float(b) * (lp1 - lp[w]):
                x[w], lp[w] = prop, lp1
    w = int(rng.integers(0, x.shape[0] - 1))
    log_r = (float(betas[w]) - float(betas[w + 1])) * (lp[w + 1] - lp[w])
    if math.log(rng.uniform()) < log_r:
        x[[w, w + 1]] = x[[w + 1, w]]
    return x, None
