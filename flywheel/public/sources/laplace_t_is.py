"""Multi-start L-BFGS Laplace + defensive Student-t importance sampling baseline."""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


def _mvt_logpdf(X, mu, L, nu=4.0):
    d = X.shape[1]
    diff = X - mu[None, :]
    y = np.linalg.solve(L, diff.T).T
    q = np.sum(y * y, axis=1)
    logdet = 2.0 * np.sum(np.log(np.abs(np.diag(L))))
    c = gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu) - 0.5 * d * np.log(nu * np.pi) - 0.5 * logdet
    return c - 0.5 * (nu + d) * np.log1p(q / nu)


def approximate(oracle, budget, rng):
    max_seconds = float(getattr(budget, "max_seconds", 15.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    t_deadline = time.monotonic() + 0.78 * max_seconds
    max_evals = int(0.85 * (int(getattr(budget, "max_evaluations", 0)) or 100_000))
    max_draws = min(2000, int(getattr(budget, "max_draws", 8000)))
    d = int(oracle.dim)
    used = 0

    n_starts = 6 if d <= 20 else 3
    maxiter = 55 if d <= 30 else 40
    modes = []

    for s in range(n_starts):
        if time.monotonic() >= t_deadline or used + 20 >= max_evals:
            break
        x0 = np.zeros(d) if s == 0 else rng.normal(0.0, 2.2, size=d)

        def obj(x):
            nonlocal used
            if used >= max_evals or time.monotonic() >= t_deadline:
                return 1e100, np.zeros(d)
            lp, g = oracle.log_density_gradient(np.asarray(x, dtype=np.float64))
            used += 1
            if not np.isfinite(lp) or not np.all(np.isfinite(g)):
                return 1e100, np.zeros(d)
            return -float(lp), -np.asarray(g, dtype=np.float64)

        res = minimize(obj, x0, method="BFGS" if d <= 32 else "L-BFGS-B", jac=True, options={"maxiter": maxiter})
        x_hat = np.asarray(res.x, dtype=np.float64)
        if not np.all(np.isfinite(x_hat)) or used >= max_evals:
            continue
        lp_hat, g_hat = oracle.log_density_gradient(x_hat)
        used += 1
        if not np.isfinite(lp_hat):
            continue
        cov = None
        if hasattr(res, "hess_inv") and isinstance(res.hess_inv, np.ndarray):
            H = 0.5 * (res.hess_inv + res.hess_inv.T)
            eigvals, eigvecs = np.linalg.eigh(H)
            eigvals = np.clip(eigvals, 1e-5, 1e4)
            cov = (eigvecs * eigvals) @ eigvecs.T
        if cov is None:
            eps = 1e-3
            probe = x_hat[None, :] + eps * np.eye(min(d, 16), d)
            if used + len(probe) < max_evals:
                _, gp = oracle.log_density_gradient_batch(probe)
                used += len(probe)
                curv = np.maximum(1e-3, -np.diag((gp - g_hat[None, :])[:, :len(probe)]) / eps)
                diag_var = np.ones(d)
                diag_var[:len(probe)] = np.clip(1.0 / curv, 1e-4, 25.0)
                cov = np.diag(diag_var)
            else:
                cov = np.eye(d)
        L = np.linalg.cholesky(cov + 1e-6 * np.eye(d))
        if any(np.linalg.norm(x_hat - m[0]) < 0.35 * np.sqrt(d) for m in modes):
            continue
        modes.append((x_hat, L, float(lp_hat)))

    if not modes:
        modes.append((np.zeros(d), np.eye(d), 0.0))

    k = len(modes)
    n_prop = min(max_draws, max(256, max_evals - used - 16))
    nu = 4.0
    comp_idx = rng.integers(0, k, size=n_prop)
    draws = np.empty((n_prop, d), dtype=np.float64)
    for idx, (mu, L, _) in enumerate(modes):
        mask = comp_idx == idx
        m_cnt = int(np.sum(mask))
        if m_cnt == 0:
            continue
        chi = rng.chisquare(nu, size=m_cnt)
        z = rng.standard_normal((m_cnt, d)) @ L.T
        draws[mask] = mu[None, :] + z * np.sqrt(nu / chi)[:, None]

    lp_draws = np.empty(n_prop, dtype=np.float64)
    bs = 128
    for i in range(0, n_prop, bs):
        lp_draws[i:i + bs] = oracle.log_density_batch(draws[i:i + bs])

    log_q_comps = np.column_stack([_mvt_logpdf(draws, mu, L, nu=nu) for mu, L, _ in modes])
    log_q = logsumexp(log_q_comps, axis=1) - np.log(k)
    lw = np.where(np.isfinite(lp_draws), lp_draws - log_q, -1e100)
    lw -= np.max(lw)
    return draws, lw
