"""Biased negative control for Track O (Pass 2): fixed-step unadjusted Langevin (ULA).

    x' = x + (h / 2) grad log p(x) + sqrt(h) xi,   xi ~ N(0, I),   no Metropolis correction

The step is fixed for the whole run at h = STEP_FACTOR / L, where L is a power-iteration estimate
of the largest Hessian eigenvalue at the start point. For a Gaussian with precision L in some
direction the stationary variance there is 1 / (L (1 - h L / 4)): with h L = 1.5 it is 60% too
large. That bias does not shrink with more evaluations, so the method must fail the gate, SBC or
the 4B/B audit. A step to a non-finite density is skipped (the chain stays put). Self-contained:
NumPy and the standard library only.
"""

from __future__ import annotations

import math

import numpy as np

requires = ["grad"]

STEP_FACTOR = 1.5
POWER_ITERS = 8


def approximate(oracle, budget, rng):
    d = oracle.dim
    limit = int(budget.max_evaluations)
    used = 0

    def grad(x):
        nonlocal used
        used += 1
        return oracle.log_density_gradient(x)

    x = np.zeros(d)
    lp, g = grad(x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        raise ValueError("log density is not finite at the origin")
    # Power iteration on the Hessian by forward differences of the gradient.
    v = rng.standard_normal(d)
    v /= np.linalg.norm(v)
    lam = 1.0
    eps = 1e-5
    for _ in range(min(POWER_ITERS, max(0, (limit - 4) // 4))):
        _, g2 = grad(x + eps * v)
        hv = -(np.asarray(g2) - g) / eps
        nrm = float(np.linalg.norm(hv))
        if not (math.isfinite(nrm) and nrm > 0):
            break
        lam = nrm
        v = hv / nrm
    h = STEP_FACTOR / max(lam, 1e-8)
    steps = limit - used
    n_out = int(min(budget.max_draws, max(2, steps * 3 // 4)))
    if steps < n_out + 1:
        raise ValueError("budget too small for ULA")
    burn = steps - n_out
    out = np.empty((n_out, d))
    k = 0
    sq = math.sqrt(h)
    thin = max(1, (steps - burn) // n_out)
    burn = steps - thin * n_out
    for i in range(steps):
        prop = x + 0.5 * h * g + sq * rng.standard_normal(d)
        lp2, g2 = grad(prop)
        if math.isfinite(lp2) and np.all(np.isfinite(g2)):
            x, g = prop, np.asarray(g2)
        if i >= burn and (i - burn) % thin == thin - 1 and k < n_out:
            out[k] = x
            k += 1
    return out[:k], None
