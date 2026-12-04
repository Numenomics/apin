"""Weighted non-MCMC positive control for Track O (Pass 2): Laplace + Student-t importance sampling.

1. Mode: saddle-free Newton from the origin (finite-difference Hessian, |eigenvalues| floored,
   backtracking), using at most half the evaluations and at most MAX_OPT_EVALS.
2. Laplace covariance: the inverse of the negative Hessian at the mode, from central differences
   of the gradient (2 d gradient calls), symmetrized, eigenvalues floored.
3. Proposal: multivariate Student-t (df = NU) at the mode with scale SCALE^2 * covariance.
4. Self-normalized importance sampling: every remaining evaluation is one proposal draw and one
   density call; returns (draws, log_weights) with log_weights = log p - log q (a draw outside the
   support has log p = -inf, an exact zero weight).

No Markov chain anywhere: this checks that the weighted output path (Kish ESS, SIR ranks,
weighted functionals) treats a valid non-MCMC method fairly. Self-contained: NumPy, SciPy and the
standard library only.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

requires = ["grad"]

NU = 5.0
SCALE = 1.3
MAX_OPT_EVALS = 400
EIG_FLOOR = 1e-6


def approximate(oracle, budget, rng):
    d = oracle.dim
    limit = int(budget.max_evaluations)
    used = 0

    def lpg(x):
        nonlocal used
        used += 1
        lp, g = oracle.log_density_gradient(x)
        return float(lp), np.asarray(g, dtype=np.float64)

    def lpd(x):
        nonlocal used
        used += 1
        return float(oracle.log_density(x))

    reserve_is = max(2, limit // 2)
    if limit < 2 * d + 8:
        raise ValueError("budget too small for Laplace + IS")

    def neg_hessian(x):
        hess = np.zeros((d, d))
        eps = 1e-4 * max(1.0, float(np.max(np.abs(x))))
        for j in range(d):
            e = np.zeros(d)
            e[j] = eps
            _, gp = lpg(x + e)
            _, gm = lpg(x - e)
            col = (gp - gm) / (2.0 * eps)
            hess[:, j] = np.where(np.isfinite(col), col, 0.0)
        return -0.5 * (hess + hess.T)

    def floored_eig(prec):
        w, v = np.linalg.eigh(prec)
        top = float(np.max(np.abs(w))) if w.size else 1.0
        # saddle-free: |eigenvalue|, floored, so the Newton step always ascends
        return np.maximum(np.abs(w), max(EIG_FLOOR * top, 1e-8)), v

    # 1. Mode: saddle-free Newton with finite-difference Hessians and backtracking.
    x = np.zeros(d)
    lp, g = lpg(x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        raise ValueError("log density is not finite at the origin")
    opt_cap = min(MAX_OPT_EVALS, max(2 * d + 4, limit - reserve_is - 2 * d))
    while used + 2 * d + 2 <= opt_cap:
        w, v = floored_eig(neg_hessian(x))
        dx = v @ ((v.T @ g) / w)
        nrm = float(np.linalg.norm(dx))
        if nrm > 10.0:
            dx *= 10.0 / nrm
        moved = False
        t = 1.0
        while used < opt_cap:
            lp2, g2 = lpg(x + t * dx)
            if math.isfinite(lp2) and np.all(np.isfinite(g2)) and lp2 >= lp:
                x, lp, g, moved = x + t * dx, lp2, g2, True
                break
            t *= 0.3
            if t < 1e-6:
                break
        if not moved or float(np.linalg.norm(t * dx)) < 1e-8:
            break

    # 2. Laplace covariance at the mode.
    w, v = floored_eig(neg_hessian(x))
    cov = (v / w) @ v.T * SCALE ** 2
    chol = np.linalg.cholesky(cov + 1e-12 * np.eye(d))
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))

    # 3-4. Student-t proposal and importance weights.
    n = int(min(budget.max_draws, limit - used))
    if n < 2:
        raise ValueError("budget too small for Laplace + IS")
    z = rng.standard_normal((n, d))
    u = rng.chisquare(NU, size=n)
    draws = x[None, :] + (z @ chol.T) * np.sqrt(NU / u)[:, None]
    sol = np.linalg.solve(chol, (draws - x[None, :]).T).T
    maha = np.sum(sol * sol, axis=1)
    log_q = (gammaln(0.5 * (NU + d)) - gammaln(0.5 * NU) - 0.5 * d * math.log(NU * math.pi)
             - 0.5 * logdet - 0.5 * (NU + d) * np.log1p(maha / NU))
    log_p = np.array([lpd(row) for row in draws])
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -np.inf)
    return draws, log_w
