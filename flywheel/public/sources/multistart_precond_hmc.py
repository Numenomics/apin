"""Multi-start L-BFGS mode search + curvature-preconditioned batched multi-leapfrog HMC."""
import time
import numpy as np
from scipy.optimize import minimize


def approximate(oracle, budget, rng):
    max_seconds = float(getattr(budget, "max_seconds", 15.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    t_end = time.monotonic() + 0.78 * max_seconds
    max_evals = int(0.85 * (int(getattr(budget, "max_evaluations", 0)) or 100_000))
    n_out = min(2000, int(getattr(budget, "max_draws", 8000)))
    d = int(oracle.dim)
    evals = 0

    starts = [np.zeros(d)] + [rng.normal(0.0, 2.5, size=d) for _ in range(3)]
    found = []
    for x0 in starts:
        if evals + 40 >= max_evals or time.monotonic() >= t_end:
            break

        def obj(x):
            nonlocal evals
            if evals >= max_evals or time.monotonic() >= t_end:
                return 1e100, np.zeros(d)
            lp, g = oracle.log_density_gradient(np.asarray(x, dtype=np.float64))
            evals += 1
            if not np.isfinite(lp) or not np.all(np.isfinite(g)):
                return 1e100, np.zeros(d)
            return -float(lp), -np.asarray(g, dtype=np.float64)

        res = minimize(obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": 35})
        xh = np.asarray(res.x, dtype=np.float64)
        if np.all(np.isfinite(xh)) and np.isfinite(res.fun) and res.fun < 1e90:
            found.append((xh, -float(res.fun)))

    n_chains = 16
    if found:
        found.sort(key=lambda item: item[1], reverse=True)
        top_lps = np.array([f[1] for f in found])
        probs = np.exp(np.clip(top_lps - top_lps[0], -20.0, 0.0))
        probs /= probs.sum()
        picks = rng.choice(len(found), size=n_chains, p=probs)
        x = np.vstack([found[i][0] + rng.normal(0.0, 0.35, size=d) for i in picks])
    else:
        x = rng.normal(0.0, 1.5, size=(n_chains, d))

    lp, g = oracle.log_density_gradient_batch(x)
    evals += n_chains
    scale = np.ones(d, dtype=np.float64)
    n_leap = 4
    step = np.full(n_chains, 0.35 / (d ** 0.25), dtype=np.float64)

    t_rem = max(0.2, t_end - time.monotonic())
    t_warm = time.monotonic() + 0.40 * t_rem
    warm_evals = evals + int(0.40 * max(0, max_evals - evals))
    warmup = True
    samples = []
    it = 0

    while time.monotonic() < t_end and evals + n_chains * (n_leap + 1) <= max_evals:
        it += 1
        p0 = rng.standard_normal((n_chains, d))
        q = x.copy()
        p = p0 + 0.5 * step[:, None] * (g * scale[None, :])
        ok = np.ones(n_chains, dtype=bool)
        g_q = g
        lp_q = lp
        for lf in range(n_leap):
            q = q + step[:, None] * scale[None, :] * p
            lp_q, g_q = oracle.log_density_gradient_batch(q)
            evals += n_chains
            finite = np.isfinite(lp_q) & np.all(np.isfinite(g_q), axis=1)
            ok &= finite
            g_safe = np.where(finite[:, None], g_q, 0.0)
            if lf < n_leap - 1:
                p = p + step[:, None] * (g_safe * scale[None, :])
            else:
                p = p + 0.5 * step[:, None] * (g_safe * scale[None, :])

        kin0 = 0.5 * np.sum(p0 * p0, axis=1)
        kin1 = 0.5 * np.sum(p * p, axis=1)
        log_a = np.where(ok, (lp_q - kin1) - (lp - kin0), -np.inf)
        accept = np.log(rng.uniform(size=n_chains)) < log_a
        x[accept], lp[accept], g[accept] = q[accept], lp_q[accept], g_q[accept]

        if warmup:
            acc_prob = np.minimum(1.0, np.exp(np.clip(log_a, -30.0, 0.0)))
            step *= np.exp(0.6 * (acc_prob - 0.68) / np.sqrt(it + 2.0))
            step = np.clip(step, 1e-4, 2.5)
            if it % 12 == 0:
                q75, q25 = np.percentile(x, [75, 25], axis=0)
                iqr_sd = (q75 - q25) / 1.349
                scale = np.clip(iqr_sd, 1e-3, 1e3)
            if time.monotonic() >= t_warm or evals >= warm_evals:
                warmup = False
        else:
            samples.append(x.copy())

    if not samples:
        samples.append(x.copy())
    draws = np.concatenate(samples, axis=0)
    if len(draws) > n_out:
        idx = np.linspace(0, len(draws) - 1, n_out).astype(int)
        draws = draws[idx]
    return draws, None
