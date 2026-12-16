"""Hybrid affine-covariant importance sampler: Newton-Laplace + robust MALA covariance.

Phase A: short batched diagonally-preconditioned MALA collects states; a robust
winsorized, shrunk dense covariance and a robust center are learned from them.
Phase B: batched damped Newton finds modes; finite-difference dense Hessians at
those modes give a second (sharp) local covariance.
Proposal: mixture of Gaussian / multiscale Student-t components centered at both
the robust sample estimate and the Laplace modes, with exact self-normalized
importance log_weights. All geometry is affine-covariant; no indices used.
"""

import math
import time

import numpy as np
from scipy.linalg import solve_triangular

LOG2PI = math.log(2.0 * math.pi)


def _lse(a):
    m = float(np.max(a))
    m = m if np.isfinite(m) else 0.0
    return m + math.log(float(np.sum(np.exp(a - m))))


def _chol_reg(H):
    scale = max(1.0, float(np.max(np.abs(H))))
    ridge = 1e-8 * scale
    for _ in range(8):
        try:
            return np.linalg.cholesky(H + ridge * np.eye(H.shape[0]))
        except np.linalg.LinAlgError:
            ridge *= 100.0
    return np.linalg.cholesky(H + scale * np.eye(H.shape[0]))


def _solve_chol(L, B):
    y = solve_triangular(L, B, lower=True, check_finite=False)
    return solve_triangular(L.T, y, lower=False, check_finite=False)


def _add_component(state, mu, S, cm, log_base):
    d = len(mu)
    L = np.linalg.cholesky(S + 1e-10 * np.eye(d))
    Li = solve_triangular(L, np.eye(d), lower=True, check_finite=False)
    ld = 2.0 * float(np.sum(np.log(np.diag(L))))
    const = -0.5 * d * LOG2PI - 0.5 * ld
    state['mu'].append(mu); state['L'].append(L); state['Li'].append(Li)
    state['const'].append(const); state['nu'].append(None)
    state['lw'].append(log_base + math.log(cm))


def _add_t_component(state, mu, S, cm, nu, log_base):
    d = len(mu)
    L = np.linalg.cholesky(S + 1e-10 * np.eye(d))
    Li = solve_triangular(L, np.eye(d), lower=True, check_finite=False)
    ld = 2.0 * float(np.sum(np.log(np.diag(L))))
    const = (math.lgamma((nu + d) / 2.0) - math.lgamma(nu / 2.0)
             - 0.5 * d * math.log(nu * math.pi) - 0.5 * ld)
    state['mu'].append(mu); state['L'].append(L); state['Li'].append(Li)
    state['const'].append(const); state['nu'].append(nu)
    state['lw'].append(log_base + math.log(cm))


def approximate(oracle, budget, rng):
    d = int(oracle.dim)
    max_evals = (int(getattr(budget, "max_evaluations", 0)) or 100_000)
    n_out_max = int(getattr(budget, "max_draws", 8_000))
    max_seconds = float(getattr(budget, "max_seconds", 15.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    t_end = time.monotonic() + 0.80 * max_seconds
    evals = 0
    M = min(n_out_max, max(256, int(900_000.0 / (8.0 * (d + 1)))))

    # ---------------- Phase A: short parallel MALA for robust global geometry ----------------
    S = 16
    x = 3.0 * rng.standard_normal((S, d))
    lp, g = oracle.log_density_gradient_batch(x)
    evals += S
    step = np.full(S, 0.6 / math.sqrt(max(1, d)))
    center = np.zeros(d)
    scale = np.ones(d)
    collected = []
    t_warm = time.monotonic() + 0.25 * (t_end - time.monotonic())
    for it in range(110):
        if time.monotonic() > t_end or evals + S > max_evals:
            break
        h = step[:, None] * scale
        mf = x + 0.5 * h * h * g
        y = mf + h * rng.standard_normal((S, d))
        lp_y, g_y = oracle.log_density_gradient_batch(y)
        evals += S
        mb = y + 0.5 * h * h * g_y
        qf = -0.5 * np.sum(((y - mf) / h) ** 2, axis=1)
        qb = -0.5 * np.sum(((x - mb) / h) ** 2, axis=1)
        la = np.where(np.isfinite(lp_y), lp_y - lp + qb - qf, -np.inf)
        acc = np.log(rng.uniform(size=S)) < la
        x = np.where(acc[:, None], y, x)
        lp = np.where(acc, lp_y, lp)
        g = np.where(acc[:, None], g_y, g)
        if it < 50:
            step *= np.exp((acc - 0.57) / math.sqrt(it + 1))
            if it % 20 == 0:
                center = np.median(x, axis=0)
                scale = np.sqrt(np.clip(np.var(x, axis=0), 1e-4, 1e4))
        elif it >= 55:
            collected.append(x.copy())
        if it == 50 and time.monotonic() > t_warm:
            pass

    robust_mu, robust_C = center.copy(), np.diag(scale ** 2)
    if len(collected) >= 8:
        A = np.concatenate(collected, axis=0)
        A = A[np.all(np.isfinite(A), axis=1)]
        if len(A) >= 8:
            med = np.median(A, axis=0)
            mad = np.median(np.abs(A - med), axis=0) * 1.4826 + 1e-6
            W = np.clip(A, med - 8 * mad, med + 8 * mad)
            robust_mu = np.median(W, axis=0)
            C = np.cov(W, rowvar=False)
            C = np.atleast_2d(C)
            C = 0.9 * C + 0.1 * np.diag(np.diag(C)) + 1e-8 * np.eye(d)
            mad_cov = np.maximum(scale, mad)
            C = np.clip(C, -np.outer(mad_cov, mad_cov) * 100, np.outer(mad_cov, mad_cov) * 100)
            C = 0.5 * (C + C.T)
            try:
                np.linalg.cholesky(C)
                robust_C = C
            except np.linalg.LinAlgError:
                pass

    # ---------------- Phase B: damped Newton modes + dense Hessians ----------------
    n_starts = 12 if d <= 40 else 8
    X = 3.0 * rng.standard_normal((n_starts, d))
    lp2, g2 = oracle.log_density_gradient_batch(X)
    evals += n_starts

    def hessians(Xg, gg):
        nonlocal evals
        h = 1e-3 * np.maximum(1.0, np.maximum(np.abs(Xg).max(axis=0),
                                              float(np.median(np.std(Xg, axis=0))) + 1e-3))
        pert = np.repeat(Xg, d, axis=0) + np.tile(np.diag(h), (len(Xg), 1))
        if evals + len(pert) > max_evals:
            return None
        _, gp = oracle.log_density_gradient_batch(pert)
        evals += len(pert)
        Hs = np.empty((len(Xg), d, d), dtype=np.float64)
        for k in range(len(Xg)):
            H = -((gp[k * d:(k + 1) * d] - gg[k]) / h[:, None])
            Hs[k] = 0.5 * (H + H.T)
        return Hs

    for _ in range(10):
        if time.monotonic() > t_end or evals + 3 * n_starts + d * n_starts > max_evals:
            break
        Hs = hessians(X, g2)
        if Hs is None:
            break
        dirs = np.empty_like(X)
        for k in range(n_starts):
            dirs[k] = _solve_chol(_chol_reg(Hs[k]), g2[k])
        dirs = np.clip(dirs, -100.0, 100.0)
        bx, blp, bg = X.copy(), lp2.copy(), g2.copy()
        for f in (1.0, 0.5, 0.25):
            Xt = X + f * dirs
            ok = np.all(np.isfinite(Xt), axis=1)
            Xt = np.where(ok[:, None], Xt, X)
            lpt, gt = oracle.log_density_gradient_batch(Xt)
            evals += n_starts
            take = np.isfinite(lpt) & (lpt > blp)
            bx = np.where(take[:, None], Xt, bx)
            blp = np.where(take, lpt, blp)
            bg = np.where(take[:, None], gt, bg)
        X, lp2, g2 = bx, blp, bg
        if float(np.max(np.linalg.norm(dirs, axis=1))) < 1e-5:
            break

    finite = np.isfinite(lp2)
    mode_mus, mode_Cs = [], []
    if np.any(finite):
        X, lp2 = X[finite], lp2[finite]
        Hs = hessians(X, g2[finite])
        if Hs is not None:
            order = np.argsort(-lp2)
            for i in order:
                C = _solve_chol(_chol_reg(Hs[i]), np.eye(d))
                C = 0.5 * (C + C.T)
                redundant = False
                for j in range(len(mode_mus)):
                    z = solve_triangular(np.linalg.cholesky(mode_Cs[j] + 1e-10 * np.eye(d)),
                                         X[i] - mode_mus[j], lower=True, check_finite=False)
                    if float(z @ z) < 16.0:
                        redundant = True
                        break
                if not redundant:
                    mode_mus.append(X[i]); mode_Cs.append(C)
                if len(mode_mus) >= 4:
                    break

    # ---------------- proposal mixture ----------------
    st = {'mu': [], 'L': [], 'Li': [], 'const': [], 'nu': [], 'lw': []}
    # robust sample-based components (weight 0.5 total)
    _add_component(st, robust_mu, robust_C, 0.28, 0.0)
    _add_t_component(st, robust_mu, 2.5 * robust_C, 0.14, 4.0, 0.0)
    _add_t_component(st, robust_mu, 10.0 * robust_C, 0.08, 1.5, 0.0)
    # Laplace components (weight 0.5 total, split across modes)
    if mode_mus:
        for k in range(len(mode_mus)):
            cw = math.log(0.5 / len(mode_mus))
            _add_component(st, mode_mus[k], mode_Cs[k], 1.0, cw)
            _add_t_component(st, mode_mus[k], 8.0 * mode_Cs[k], 0.5, 1.5, cw)
    lw_c = np.array(st['lw'])
    lw_c -= _lse(lw_c)
    ncomp = len(lw_c)

    idx = rng.choice(ncomp, size=M, p=np.exp(lw_c))
    z = rng.standard_normal((M, d))
    draws = np.empty((M, d), dtype=np.float64)
    for c in range(ncomp):
        sel = idx == c
        nsel = int(np.sum(sel))
        if nsel == 0:
            continue
        base = z[sel] @ st['L'][c].T
        if st['nu'][c] is None:
            draws[sel] = st['mu'][c] + base
        else:
            chi = np.maximum(rng.chisquare(st['nu'][c], size=nsel), 1e-6) / st['nu'][c]
            draws[sel] = st['mu'][c] + base / np.sqrt(chi)[:, None]
    draws = np.ascontiguousarray(draws, dtype=np.float64)

    lpq, _ = oracle.log_density_gradient_batch(draws)
    evals += M
    logq = np.full(M, -np.inf)
    for c in range(ncomp):
        y = solve_triangular(st['L'][c], (draws - st['mu'][c]).T, lower=True, check_finite=False)
        q = np.einsum('ij,ij->j', y, y)
        nu = st['nu'][c]
        lc = (st['const'][c] - 0.5 * q) if nu is None else (
            st['const'][c] - 0.5 * (nu + d) * np.log1p(q / nu))
        logq = np.logaddexp(logq, lw_c[c] + lc)

    lw = np.where(np.isfinite(lpq), lpq - logq, -np.inf)
    if not np.any(np.isfinite(lw)):
        return (draws, None)
    return (draws, np.ascontiguousarray(lw, dtype=np.float64))
