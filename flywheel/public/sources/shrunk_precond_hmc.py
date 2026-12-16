import math
import time

import numpy as np


def _safe_logsumexp(x):
    m = np.max(x)
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(x - m))))


def _chol_from_cov(cov, jitter=1e-6):
    d = cov.shape[0]
    eye = np.eye(d)
    for k in range(6):
        try:
            return np.linalg.cholesky(cov + (jitter * (10**k)) * eye)
        except np.linalg.LinAlgError:
            continue
    # fallback diagonal
    diag = np.clip(np.diag(cov), 1e-6, 1e6)
    return np.diag(np.sqrt(diag))


def _weighted_cov(x, w):
    # x: (n,d), w: (n,) normalized
    mu = np.sum(w[:, None] * x, axis=0)
    xc = x - mu
    cov = (xc * w[:, None]).T @ xc
    return mu, cov


def approximate(oracle, budget, rng):
    t0 = time.monotonic()
    max_seconds = float(getattr(budget, "max_seconds", 15.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    t_end = t0 + 0.88 * max_seconds
    max_draws = int(getattr(budget, "max_draws", 8000))
    max_evals = (int(getattr(budget, "max_evaluations", 0)) or 100_000)
    d = int(oracle.dim)

    evals = 0

    def logp_grad(x):
        nonlocal evals
        lp, g = oracle.log_density_gradient_batch(x)
        evals += len(x)
        lp = np.asarray(lp, dtype=np.float64)
        g = np.asarray(g, dtype=np.float64)
        bad = ~np.isfinite(lp) | ~np.all(np.isfinite(g), axis=1)
        if np.any(bad):
            lp = lp.copy()
            g = g.copy()
            lp[bad] = -1e300
            g[bad] = 0.0
        return lp, g

    def logp_only(x):
        nonlocal evals
        lp = np.asarray(oracle.log_density_batch(x), dtype=np.float64)
        evals += len(x)
        lp = np.where(np.isfinite(lp), lp, -1e300)
        return lp

    # --- initialization: overdispersed candidates ---
    n_candidates = min(128, max(32, 8 * d))
    # keep within eval budget
    n_candidates = min(n_candidates, max(16, max_evals // 20))
    X0 = rng.normal(0.0, 3.0, size=(n_candidates, d))
    # also include near-origin and axis-scaled starts
    X0[0] = 0.0
    if n_candidates > 1:
        X0[1] = rng.normal(0.0, 0.1, size=d)
    if n_candidates > 2:
        X0[2] = rng.normal(0.0, 10.0, size=d)
    lp0, g0 = logp_grad(X0)

    # select diverse promising seeds by logp + distance
    order = np.argsort(-lp0)
    chosen = []
    for idx in order:
        if len(chosen) >= min(32, n_candidates):
            break
        if not chosen:
            chosen.append(idx)
            continue
        # accept if far enough or very good
        dists = np.min([np.linalg.norm(X0[idx] - X0[j]) / (math.sqrt(d) + 1e-9) for j in chosen])
        if dists > 0.5 or lp0[idx] > np.max(lp0[chosen]) - 5.0:
            chosen.append(idx)
    if len(chosen) < 8:
        chosen = list(order[: min(16, len(order))])
    X = X0[chosen].copy()
    lp = lp0[chosen].copy()
    g = g0[chosen].copy()
    m = len(X)

    # Skip aggressive MAP optimization (hurts multimodal diversity). Use selected seeds directly.
    best_x = X.copy()
    best_lp = lp.copy()
    modes = np.array([X[np.argmax(lp)]])
    mode_lps = np.array([float(np.max(lp))])

    # --- local covariance estimation around each mode ---
    # use random perturbations + gradient info / finite-diff Hessian approx
    n_chains = min(32, max(8, 256 // max(1, d)))
    n_chains = max(n_chains, len(modes))
    # assign chains to modes round-robin
    chain_mode = np.arange(n_chains) % len(modes)
    Xc = modes[chain_mode].copy() + rng.normal(0.0, 0.05, size=(n_chains, d))
    lpc, gc = logp_grad(Xc)

    # estimate global covariance from exploratory samples
    # do a few cheap MALA steps to spread around modes
    scale_diag = np.ones(d)
    step_mala = np.full(n_chains, 0.3 / math.sqrt(max(1, d)))
    for it in range(60):
        if time.monotonic() > t_end or evals + n_chains > max_evals - 4000:
            break
        h = step_mala[:, None] * scale_diag
        noise = rng.standard_normal(Xc.shape)
        mean_fwd = Xc + 0.5 * (h * h) * gc
        Y = mean_fwd + h * noise
        lpy, gy = logp_grad(Y)
        mean_bwd = Y + 0.5 * (h * h) * gy
        log_q_fwd = -0.5 * np.sum(((Y - mean_fwd) / h) ** 2, axis=1)
        log_q_bwd = -0.5 * np.sum(((Xc - mean_bwd) / h) ** 2, axis=1)
        log_a = np.where(np.isfinite(lpy), lpy - lpc + log_q_bwd - log_q_fwd, -np.inf)
        accept = np.log(rng.uniform(size=n_chains)) < log_a
        Xc[accept] = Y[accept]
        lpc[accept] = lpy[accept]
        gc[accept] = gy[accept]
        step_mala *= np.exp((accept.astype(float) - 0.57) / math.sqrt(it + 1))
        step_mala = np.clip(step_mala, 1e-4, 2.0)
        if it % 10 == 0:
            # robust scale
            med = np.median(Xc, axis=0)
            mad = np.median(np.abs(Xc - med), axis=0)
            sd = np.std(Xc, axis=0)
            scale_diag = np.sqrt(np.clip(0.5 * sd * sd + 0.5 * (1.4826 * mad) ** 2, 1e-6, 1e6))

    # compute covariance for preconditioning
    lw = lpc - np.max(lpc)
    w = np.exp(lw - _safe_logsumexp(lw))
    w = np.where(np.isfinite(w), w, 0.0)
    ss = w.sum()
    if ss <= 0:
        w = np.ones(n_chains) / n_chains
    else:
        w = w / ss
    mu, cov = _weighted_cov(Xc, w)
    cov = 0.5 * (cov + cov.T)
    # robust diagonal
    med = np.median(Xc, axis=0)
    mad = 1.4826 * np.median(np.abs(Xc - med), axis=0)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-8, 1e8))
    diag_sd = np.sqrt(np.clip(0.5 * sd * sd + 0.5 * np.clip(mad, 1e-4, 1e4) ** 2, 1e-6, 1e8))
    diag_cov = np.diag(diag_sd ** 2)
    if d <= 60:
        alpha = 0.15 if d <= 10 else 0.35
    else:
        alpha = 0.75
    cov = (1 - alpha) * cov + alpha * diag_cov
    cov.flat[:: d + 1] = np.clip(np.diag(cov), 1e-6, 1e8)
    L = _chol_from_cov(cov, jitter=1e-5)

    # Mode weights not used (rough Laplace hurt multimodal stability); keep diverse warmup starts.
    mode_weights = np.array([1.0])
    chain_mode = np.zeros(n_chains, dtype=int)

    # --- main HMC sampling ---
    # preconditioner: sample z ~ N(0,I), propose x + L z style in momentum space
    # HMC with mass M = (cov)^{-1}, so momentum p ~ N(0, M), kinetic 0.5*p^T cov * p
    # Use L such that cov = L L^T. Then p = L^{-T} z, z~N(0,I)
    Linv = None
    try:
        Linv = np.linalg.solve(L, np.eye(d))
    except Exception:
        Linv = np.diag(1.0 / np.clip(np.diag(L), 1e-6, 1e6))

    def kinetic(p):
        # p: (n,d), M^{-1}=cov => K = 0.5 * p^T cov p
        v = p @ L  # (n,d) since cov = L L^T? wait
        # if p ~ N(0, M) with M^{-1}=cov, then K = 0.5 p^T M^{-1} p = 0.5 p^T cov p
        # and p = L^{-T} z gives cov = L L^T? No: p^T L L^T p = ||L^T p||^2
        # We want M^{-1}=cov=L L^T. Yes.
        return 0.5 * np.sum((p @ L) ** 2, axis=1)

    def sample_momentum(n):
        z = rng.standard_normal((n, d))
        # Want p ~ N(0, M), M = cov^{-1}, cov = L L^T.
        # p = z @ Linv gives Cov(p) = Linv^T Linv = (L^{-1})^T L^{-1} = (L L^T)^{-1} = cov^{-1}. Yes.
        return z @ Linv

    def grad_kinetic(p):
        # d/dp 0.5 p^T cov p = cov p = L L^T p
        return (p @ L) @ L.T

    # HMC params
    base_eps = 0.12 / (d ** 0.25)
    if d >= 80:
        base_eps = 0.04
    elif d >= 20:
        base_eps = 0.07
    eps = np.full(n_chains, base_eps)
    max_leapfrog = 25 if d <= 30 else (15 if d <= 60 else 10)
    min_leapfrog = 5

    samples = []
    logw_samples = []
    n_collect = 0
    it = 0
    warm_hmc = True
    t_warm_end = t0 + 0.45 * (t_end - t0)
    warm_evals_end = min(max_evals * 0.55, evals + max_evals * 0.35)

    # ensure current lp,gc
    # lpc,gc already set

    while time.monotonic() < t_end and evals + n_chains * (max_leapfrog + 1) < max_evals - 200:
        it += 1
        n_leap = int(rng.integers(min_leapfrog, max_leapfrog + 1))
        # jitter eps per chain
        eps_j = eps * np.exp(rng.normal(0.0, 0.1, size=n_chains))
        eps_j = np.clip(eps_j, 1e-4, 1.0)

        p0 = sample_momentum(n_chains)
        x = Xc.copy()
        p = p0.copy()
        lp_x = lpc.copy()
        g_x = gc.copy()

        # leapfrog
        diverged = np.zeros(n_chains, dtype=bool)
        # half step momentum
        p = p + 0.5 * eps_j[:, None] * g_x
        for lf in range(n_leap):
            if time.monotonic() > t_end or evals + n_chains > max_evals - 100:
                diverged |= True
                break
            # position step
            x = x + eps_j[:, None] * grad_kinetic(p)
            lp_x, g_x = logp_grad(x)
            bad = ~np.isfinite(lp_x) | ~np.all(np.isfinite(g_x), axis=1)
            diverged |= bad
            if lf != n_leap - 1:
                p = p + eps_j[:, None] * g_x
        # half step momentum
        p = p + 0.5 * eps_j[:, None] * g_x
        p = -p  # reversible

        # accept/reject
        H0 = -lpc + kinetic(p0)
        H1 = -lp_x + kinetic(p)
        dH = H1 - H0
        accept = (np.log(rng.uniform(size=n_chains)) < -dH) & (~diverged) & np.isfinite(dH)
        Xc[accept] = x[accept]
        lpc[accept] = lp_x[accept]
        gc[accept] = g_x[accept]

        # adapt step size during warmup
        if warm_hmc:
            acc = accept.astype(float)
            # target accept 0.7 for HMC
            eps *= np.exp((acc - 0.7) * 0.05)
            eps = np.clip(eps, 1e-4, 1.5)
            # occasionally refresh covariance
            if it % 20 == 0:
                # use recent chain states
                med = np.median(Xc, axis=0)
                mad = np.median(np.abs(Xc - med), axis=0)
                sd = np.std(Xc, axis=0)
                scale_new = np.sqrt(np.clip(0.5 * sd * sd + 0.5 * (1.4826 * mad) ** 2, 1e-6, 1e8))
                # blend covariance
                cov_new = np.cov(Xc.T)
                if np.ndim(cov_new) == 0:
                    cov_new = np.array([[float(cov_new)]])
                cov_new = 0.5 * (cov_new + cov_new.T)
                cov_new.flat[:: d + 1] = np.clip(np.diag(cov_new), 1e-6, 1e8)
                alpha2 = 0.3 if d <= 20 else (0.5 if d <= 60 else 0.8)
                cov2 = (1 - alpha2) * cov_new + alpha2 * np.diag(np.clip(np.diag(cov_new), 1e-6, 1e8))
                cov2.flat[:: d + 1] = np.clip(np.diag(cov2), 1e-6, 1e8)
                try:
                    L2 = _chol_from_cov(cov2, jitter=1e-5)
                    Linv2 = np.linalg.solve(L2, np.eye(d))
                    L, Linv = L2, Linv2
                except Exception:
                    pass
            if time.monotonic() > t_warm_end or evals >= warm_evals_end or it >= 40:
                warm_hmc = False
        else:
            # collect samples
            samples.append(Xc.copy())
            # per-chain weights from mode assignment
            if len(modes) > 1:
                cw = mode_weights[chain_mode]
                # normalize to mean 1 for stability
                cw = cw / np.mean(cw)
                logw_samples.append(np.log(np.clip(cw, 1e-12, 1e12)))
            else:
                logw_samples.append(np.zeros(n_chains))
            n_collect += n_chains
            # if we have enough, can thin by skipping occasional collection
            if n_collect > max_draws * 4 and (it % 2 == 0):
                pass

    if not samples:
        # fallback: return warmup states
        samples.append(Xc.copy())
        logw_samples.append(np.zeros(n_chains))

    draws = np.concatenate(samples, axis=0)
    logw = np.concatenate(logw_samples, axis=0)
    # remove non-finite
    ok = np.all(np.isfinite(draws), axis=1) & np.isfinite(logw)
    draws = draws[ok]
    logw = logw[ok]
    if len(draws) == 0:
        draws = Xc.copy()
        logw = np.zeros(len(draws))
    # thin to max_draws
    if len(draws) > max_draws:
        idx = np.linspace(0, len(draws) - 1, max_draws).astype(int)
        draws = draws[idx]
        logw = logw[idx]

    # if weights are all equal, return None
    if np.allclose(logw, logw[0]):
        return draws, None
    # normalize logw
    logw = logw - np.max(logw)
    return draws, logw
