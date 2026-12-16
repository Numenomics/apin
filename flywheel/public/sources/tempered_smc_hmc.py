"""ESS-adaptive Tempered Sequential Monte Carlo (beta 0 -> 1) with batched preconditioned HMC rejuvenation."""
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def _base_logp_grad(X, mu0, s0, nu=3.0):
    z = (X - mu0[None, :]) / s0[None, :]
    z2 = z * z
    lp = np.sum(-0.5 * (nu + 1.0) * np.log1p(z2 / nu) - np.log(s0)[None, :], axis=1)
    grad = -(nu + 1.0) * z / ((nu + z2) * s0[None, :])
    return lp, grad


def approximate(oracle, budget, rng):
    max_seconds = float(getattr(budget, "max_seconds", 15.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    t_end = time.monotonic() + 0.78 * max_seconds
    max_evals = int(0.85 * (int(getattr(budget, "max_evaluations", 0)) or 100_000))
    d = int(oracle.dim)

    n_part = 256 if d <= 12 else (192 if d <= 30 else 128)
    nu0 = 3.0
    mu0 = np.zeros(d, dtype=np.float64)
    s0 = np.full(d, 3.0, dtype=np.float64)

    chi = rng.chisquare(nu0, size=(n_part, d))
    x = mu0[None, :] + s0[None, :] * rng.standard_normal((n_part, d)) * np.sqrt(nu0 / chi)

    lp_tgt, g_tgt = oracle.log_density_gradient_batch(x)
    evals = n_part
    bad = ~np.isfinite(lp_tgt) | ~np.all(np.isfinite(g_tgt), axis=1)
    if np.any(bad):
        lp_tgt = np.where(bad, -1e80, lp_tgt)
        g_tgt = np.where(bad[:, None], 0.0, g_tgt)

    lp_ref, g_ref = _base_logp_grad(x, mu0, s0, nu0)
    beta = 0.0
    lw = np.zeros(n_part, dtype=np.float64)
    step = np.full(n_part, 0.45 / (d ** 0.25), dtype=np.float64)
    n_leap = 3
    n_moves = 3

    stage = 0
    while beta < 1.0 - 1e-12 and time.monotonic() < t_end and evals + n_part * n_leap * 2 <= max_evals:
        stage += 1
        delta_score = np.clip(lp_tgt - lp_ref, -1e12, 1e12)

        def ess_at(db):
            w = lw + db * delta_score
            w -= np.max(w)
            ew = np.exp(w)
            s = np.sum(ew)
            return float((s * s) / np.sum(ew * ew)) if s > 0 else 0.0

        rem = 1.0 - beta
        target_ess = 0.62 * n_part
        if ess_at(rem) >= target_ess or stage >= 22:
            db = rem
        else:
            lo_db = min(rem, 1e-7)
            if ess_at(lo_db) <= target_ess:
                db = lo_db
            else:
                db = float(brentq(lambda u: ess_at(u) - target_ess, lo_db, rem, xtol=1e-6, maxiter=40))

        beta = min(1.0, beta + db)
        lw = lw + db * delta_score
        lw -= logsumexp(lw)
        w_norm = np.exp(lw)
        ess = 1.0 / float(np.sum(w_norm * w_norm))

        mean_w = np.sum(w_norm[:, None] * x, axis=0)
        var_w = np.sum(w_norm[:, None] * (x - mean_w[None, :]) ** 2, axis=0)
        scale = np.clip(np.sqrt(var_w), 1e-3, 1e3)

        if ess < 0.72 * n_part:
            cdf = np.cumsum(w_norm)
            cdf[-1] = 1.0
            u = (rng.uniform() + np.arange(n_part)) / n_part
            idx = np.searchsorted(cdf, u)
            x = x[idx].copy()
            lp_tgt = lp_tgt[idx].copy()
            g_tgt = g_tgt[idx].copy()
            lp_ref = lp_ref[idx].copy()
            g_ref = g_ref[idx].copy()
            step = step[idx].copy()
            lw = np.full(n_part, -np.log(n_part), dtype=np.float64)

        moves_here = (n_moves + 3) if beta >= 1.0 - 1e-12 else n_moves
        for _ in range(moves_here):
            if time.monotonic() >= t_end or evals + n_part * n_leap > max_evals:
                break
            lp_cur = (1.0 - beta) * lp_ref + beta * lp_tgt
            g_cur = (1.0 - beta) * g_ref + beta * g_tgt

            p0 = rng.standard_normal((n_part, d))
            q = x.copy()
            p = p0 + 0.5 * step[:, None] * (g_cur * scale[None, :])
            ok = np.ones(n_part, dtype=bool)
            lp_qt = lp_tgt
            g_qt = g_tgt
            lp_qr = lp_ref
            g_qr = g_ref

            for lf in range(n_leap):
                q = q + step[:, None] * scale[None, :] * p
                lp_qt, g_qt = oracle.log_density_gradient_batch(q)
                evals += n_part
                finite = np.isfinite(lp_qt) & np.all(np.isfinite(g_qt), axis=1)
                ok &= finite
                lp_qr, g_qr = _base_logp_grad(q, mu0, s0, nu0)
                g_temp = np.where(finite[:, None], (1.0 - beta) * g_qr + beta * g_qt, 0.0)
                if lf < n_leap - 1:
                    p = p + step[:, None] * (g_temp * scale[None, :])
                else:
                    p = p + 0.5 * step[:, None] * (g_temp * scale[None, :])

            lp_prop = (1.0 - beta) * lp_qr + beta * lp_qt
            kin0 = 0.5 * np.sum(p0 * p0, axis=1)
            kin1 = 0.5 * np.sum(p * p, axis=1)
            log_a = np.where(ok, (lp_prop - kin1) - (lp_cur - kin0), -np.inf)
            accept = np.log(rng.uniform(size=n_part)) < log_a
            x[accept] = q[accept]
            lp_tgt[accept] = lp_qt[accept]
            g_tgt[accept] = g_qt[accept]
            lp_ref[accept] = lp_qr[accept]
            g_ref[accept] = g_qr[accept]

            acc_prob = np.minimum(1.0, np.exp(np.clip(log_a, -30.0, 0.0)))
            step = np.clip(step * np.exp(0.35 * (acc_prob - 0.65)), 1e-4, 2.5)

    if beta < 1.0 - 1e-12:
        lw = lw + (1.0 - beta) * np.clip(lp_tgt - lp_ref, -1e12, 1e12)
    lw -= np.max(lw)
    return x, lw
