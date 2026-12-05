"""Multi-path L-BFGS + defensive Student-t mixture IS (ported from `harlequin/projects/04_beating_pathfinder`).

Fast exploratory contender:
1. Runs 4 bounded L-BFGS-B paths (origin + 3 random starts) to locate candidate modes.
2. Estimates local covariance at each converged mode via central differences of gradients
   with eigenvalue flooring, plus defensive wide Student-t components at best mode & origin.
3. Selects the best Student-t tail index (nu in {2.5, 5, 10, inf}) via Pareto-k + ESS on
   pilot draws, then returns self-normalized importance-weighted draws.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from .bayessort import estimate_pareto_k

requires = ["grad"]


def _chol_safe(cov: np.ndarray) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    floor = max(1e-4, 1e-4 * float(np.max(eigvals)))
    eigvals = np.clip(eigvals, floor, 1e3)
    reg = (eigvecs * eigvals[None, :]) @ eigvecs.T
    return np.linalg.cholesky(reg + 1e-6 * np.eye(cov.shape[0]))


def _mvt_full_logpdf(x: np.ndarray, loc: np.ndarray, chol: np.ndarray, nu: float) -> np.ndarray:
    d = loc.size
    diff = (x - loc[None, :]).T
    z = np.linalg.solve(chol, diff)
    q = np.sum(z * z, axis=0)
    log_det = float(np.sum(np.log(np.diag(chol))))
    if not math.isfinite(nu):
        return -0.5 * d * math.log(2.0 * math.pi) - log_det - 0.5 * q
    c = float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu)) - 0.5 * d * math.log(nu * math.pi) - log_det
    return c - 0.5 * (nu + d) * np.log1p(q / nu)


def _sample_mvt_full(rng: np.random.Generator, n: int, loc: np.ndarray, chol: np.ndarray, nu: float) -> np.ndarray:
    z = rng.standard_normal((n, loc.size)) @ chol.T
    if not math.isfinite(nu):
        return loc[None, :] + z
    g = rng.chisquare(nu, size=n) / nu
    return loc[None, :] + z / np.sqrt(g)[:, None]


def run_pathfinder_warp(
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    n_draws: int = 800,
    n_paths: int = 4,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run multi-path L-BFGS + defensive Student-t mixture IS."""
    n_grad = 0
    batch_calls = 0

    def _eval_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal n_grad, batch_calls
        n_grad += len(xs)
        if logp_grad_batch is not None:
            batch_calls += 1
            lps, gs = logp_grad_batch(xs)
            lps = np.where(np.isfinite(lps), lps, -1e30)
            gs = np.where(np.isfinite(gs), gs, 0.0)
            return lps, gs
        lps = np.empty(len(xs), dtype=np.float64)
        gs = np.empty_like(xs)
        for i in range(len(xs)):
            lp_i, g_i = logp_grad(xs[i])
            if math.isfinite(lp_i) and np.all(np.isfinite(g_i)):
                lps[i] = float(lp_i)
                gs[i] = g_i
            else:
                lps[i] = -1e30
                gs[i] = 0.0
        return lps, gs

    def _neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal n_grad
        n_grad += 1
        lp, g = logp_grad(x)
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            return 1e12, np.zeros(dim, dtype=np.float64)
        return -float(lp), -np.asarray(g, dtype=np.float64)

    # 1. Multi-path L-BFGS-B from origin + random starts
    starts = [np.zeros(dim, dtype=np.float64)] + [
        rng.normal(0.0, 2.0, size=dim) for _ in range(max(0, n_paths - 1))
    ]
    bounds = [(-12.0, 12.0)] * dim
    endpoints: list[tuple[np.ndarray, float]] = []
    for s in starts:
        res = minimize(_neg_obj, s, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 40})
        x_end = np.asarray(res.x, dtype=np.float64)
        lp_end = -float(res.fun)
        if math.isfinite(lp_end) and lp_end > -1e10:
            # Drop endpoints pinned to the box boundary unless we have nothing else
            if float(np.max(np.abs(x_end))) < 11.9:
                # Merge near-duplicates
                if not any(float(np.linalg.norm(x_end - e[0])) < 0.35 * math.sqrt(dim) for e in endpoints):
                    endpoints.append((x_end, lp_end))

    if not endpoints:
        endpoints.append((np.zeros(dim, dtype=np.float64), -1e3))

    endpoints.sort(key=lambda t: -t[1])
    endpoints = endpoints[:3]

    # 2. Estimate local covariance at each endpoint via central differences of gradient
    comp_locs: list[np.ndarray] = []
    comp_chols: list[np.ndarray] = []
    h = 1e-3
    for loc, _ in endpoints:
        probes = np.repeat(loc[None, :], 2 * dim, axis=0)
        for j in range(dim):
            probes[2 * j, j] += h
            probes[2 * j + 1, j] -= h
        _, p_grads = _eval_batch(probes)
        neg_hess = np.empty((dim, dim), dtype=np.float64)
        for j in range(dim):
            neg_hess[:, j] = -(p_grads[2 * j] - p_grads[2 * j + 1]) / (2.0 * h)
        neg_hess = 0.5 * (neg_hess + neg_hess.T)
        eigvals, eigvecs = np.linalg.eigh(neg_hess)
        max_ev = max(float(np.max(eigvals)), 1.0)
        eigvals = np.clip(eigvals, max(1e-2, 1e-3 * max_ev), 1e4)
        cov = (eigvecs * (1.0 / eigvals)[None, :]) @ eigvecs.T
        comp_locs.append(loc)
        comp_chols.append(_chol_safe(cov))

    # Add defensive wide component at origin for funnels / heavy tails
    best_loc = comp_locs[0]
    def_chol_best = comp_chols[0] * 2.0
    def_chol_orig = np.eye(dim, dtype=np.float64) * 3.0

    def _build_mixture(nu: float, inflate: float):
        k_main = len(comp_locs)
        w_def = 0.14
        w_main = (1.0 - w_def) / k_main
        weights = [w_main] * k_main + [0.08, 0.06]
        locs = list(comp_locs) + [best_loc, np.zeros(dim, dtype=np.float64)]
        chols = [c * inflate for c in comp_chols] + [def_chol_best, def_chol_orig]
        nus = [nu] * k_main + [min(nu, 3.0), min(nu, 2.5)]
        return np.asarray(weights, dtype=np.float64), locs, chols, nus

    def _sample_and_score(weights, locs, chols, nus, n_samples: int):
        counts = rng.multinomial(n_samples, weights)
        chunks = [
            _sample_mvt_full(rng, int(c), locs[k], chols[k], nus[k])
            for k, c in enumerate(counts)
            if c > 0
        ]
        xs = np.vstack(chunks)
        lps, _ = _eval_batch(xs)
        log_comp = np.empty((len(weights), n_samples), dtype=np.float64)
        for k in range(len(weights)):
            log_comp[k] = math.log(float(weights[k])) + _mvt_full_logpdf(xs, locs[k], chols[k], nus[k])
        log_q = logsumexp(log_comp, axis=0)
        lw = lps - log_q
        return xs, lw

    # 3. Pilot selection across tail indices (nu in {2.5, 5.0, inf})
    best_cfg = None
    best_score = -1e18
    for nu in (2.5, 5.0, math.inf):
        for inflate in (1.05, 1.35):
            cfg = _build_mixture(nu, inflate)
            _, lw_p = _sample_and_score(*cfg, n_samples=160)
            k_hat = estimate_pareto_k(lw_p)
            w = np.exp(lw_p - float(logsumexp(lw_p)))
            ess_ratio = (1.0 / float(np.sum(w * w))) / 160.0
            score = (1.0 if k_hat < 0.7 else 0.0) + 0.4 * ess_ratio - 0.1 * min(k_hat, 5.0)
            if score > best_score:
                best_score = score
                best_cfg = cfg

    assert best_cfg is not None
    draws, lw = _sample_and_score(*best_cfg, n_samples=max(200, n_draws))
    return draws, lw, {"n_grad": n_grad, "n_density": 0, "batch_calls": batch_calls}


def approximate(oracle: Any, budget: Any, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """apin worker entrypoint for `apin-broker` / `v3_worker`."""
    n_draws = int(min(getattr(budget, "max_draws", 800), 800))
    batch_fn = getattr(oracle, "log_density_gradient_batch", None)
    draws, lw, _ = run_pathfinder_warp(
        oracle.dim,
        oracle.log_density_gradient,
        logp_grad_batch=batch_fn,
        n_draws=n_draws,
        rng=rng,
    )
    return draws, lw
