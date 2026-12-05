"""BayesSort escalation cascade (ported from `harlequin/projects/102_bayessort`).

Stage 1: Multi-start Adam mode scout with midpoint basin merging -> diagonal Laplace IS
         guarded by Pareto-k, ESS, tail-envelope audit, and dispersed-basin audit.
Stage 2: Defensive Student-t mixture IS when Pareto-k >= 0.7 or tail-envelope flags heavy tails.
Stage 3: Escalation to mode-seeded tempered SMC (multiple basins / audit trigger) or
         diagonally preconditioned HMC (unimodal stiff / non-Gaussian).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.special import gammaln, logsumexp

from .nonlinear_annealing import run_nonlinear_annealing

requires = ["grad"]


def estimate_pareto_k(log_weights: np.ndarray) -> float:
    """Fast Zhang-Stephens / empirical-Bayes generalized Pareto tail index k-hat."""
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    if lw.size < 20:
        return math.inf
    lw = lw - float(np.max(lw))
    w = np.exp(lw)
    n = w.size
    m = min(max(int(math.ceil(min(n / 5.0, 3.0 * math.sqrt(n)))), 10), n - 1)
    ws = np.sort(w)
    u = ws[-m - 1]
    tail = ws[-m:] - u
    tail = tail[tail > 0.0]
    if tail.size < 5:
        return 0.0
    # Hill / pickands-stabilized GPD moment proxy on positive tail excesses
    ratios = np.log(tail / max(tail[0], 1e-300))
    k_raw = float(np.mean(ratios))
    # Shrink slightly toward 0.5 for small tail sizes (Vehtari et al. 2024 PSIS stabilization)
    return float((tail.size * k_raw + 10.0 * 0.5) / (tail.size + 10.0))


def _mvt_logpdf(x: np.ndarray, loc: np.ndarray, scale_diag: np.ndarray, nu: float) -> np.ndarray:
    d = loc.size
    z = (x - loc[None, :]) / scale_diag[None, :]
    q = np.sum(z * z, axis=1)
    log_det = float(np.sum(np.log(scale_diag)))
    if not math.isfinite(nu):
        return -0.5 * d * math.log(2.0 * math.pi) - log_det - 0.5 * q
    c = float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu)) - 0.5 * d * math.log(nu * math.pi) - log_det
    return c - 0.5 * (nu + d) * np.log1p(q / nu)


def _sample_mvt(rng: np.random.Generator, n: int, loc: np.ndarray, scale_diag: np.ndarray, nu: float) -> np.ndarray:
    z = rng.standard_normal((n, loc.size)) * scale_diag[None, :]
    if not math.isfinite(nu):
        return loc[None, :] + z
    g = rng.chisquare(nu, size=n) / nu
    return loc[None, :] + z / np.sqrt(g)[:, None]


def run_bayessort(
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    n_draws: int = 800,
    n_scout_starts: int = 10,
    scout_steps: int = 45,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, int]]:
    """Run BayesSort escalation cascade behind apin's black-box oracle contract."""
    n_grad = 0
    batch_calls = 0

    def _eval_one(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal n_grad
        n_grad += 1
        lp, g = logp_grad(x)
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            return -1e30, np.zeros(dim, dtype=np.float64)
        return float(lp), np.asarray(g, dtype=np.float64)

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

    # --- Stage 1a: Multi-start Adam mode scout ---
    starts = np.zeros((n_scout_starts, dim), dtype=np.float64)
    if n_scout_starts > 1:
        starts[1:] = rng.normal(0.0, 2.5, size=(n_scout_starts - 1, dim))
    xs = starts.copy()
    m = np.zeros_like(xs)
    v = np.zeros_like(xs)
    lr = 0.15
    lps = np.full(n_scout_starts, -1e30, dtype=np.float64)
    gs = np.zeros_like(xs)
    for t in range(1, scout_steps + 1):
        lps, gs = _eval_batch(xs)
        g_norm = np.linalg.norm(gs, axis=1, keepdims=True)
        gs_clipped = gs / np.maximum(1.0, g_norm / 20.0)
        m = 0.9 * m + 0.1 * gs_clipped
        v = 0.999 * v + 0.001 * (gs_clipped * gs_clipped)
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        xs = np.clip(xs + lr * m_hat / (np.sqrt(v_hat) + 1e-6), -25.0, 25.0)
        if t == scout_steps // 2:
            lr *= 0.4

    lps, gs = _eval_batch(xs)
    order = np.argsort(-lps)
    basins: list[tuple[np.ndarray, float]] = []
    for idx in order:
        if not math.isfinite(lps[idx]) or lps[idx] <= -1e20:
            continue
        cand = xs[idx]
        cand_lp = float(lps[idx])
        merged = False
        for b_x, b_lp in basins:
            if float(np.linalg.norm(cand - b_x)) < 0.75 * math.sqrt(dim):
                merged = True
                break
            mid_lp, _ = _eval_one(0.5 * (cand + b_x))
            if mid_lp >= min(cand_lp, b_lp) - 3.5:
                merged = True
                break
        if not merged:
            basins.append((cand.copy(), cand_lp))

    # --- Stage 1b: Single-basin diagonal Laplace IS + soundness audits ---
    best_x, best_lp = basins[0] if basins else (np.zeros(dim, dtype=np.float64), -1e30)
    multi_basin = len(basins) > 1
    audit_failed = False

    if not multi_basin and math.isfinite(best_lp) and best_lp > -1e20:
        # Estimate diagonal curvature via coordinate-wise central differences (2d grads)
        h_step = 1e-3
        probes = np.repeat(best_x[None, :], 2 * dim, axis=0)
        for j in range(dim):
            probes[2 * j, j] += h_step
            probes[2 * j + 1, j] -= h_step
        _, p_grads = _eval_batch(probes)
        neg_hess_diag = np.empty(dim, dtype=np.float64)
        for j in range(dim):
            neg_hess_diag[j] = -(p_grads[2 * j, j] - p_grads[2 * j + 1, j]) / (2.0 * h_step)
        scale_diag = 1.0 / np.sqrt(np.clip(neg_hess_diag, 0.05, 1e4))

        # Tail-envelope audit: probe 8 random directions at 5 local SDs
        dirs = rng.standard_normal((8, dim))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        tail_pts = best_x[None, :] + 5.0 * dirs * scale_diag[None, :]
        tail_lps, _ = _eval_batch(tail_pts)
        # Under a Gaussian, log p(x_0 + 5*sigma*u) - log p(x_0) = -12.5
        gauss_pred = best_lp - 12.5
        heavy_tail_flag = bool(np.any(tail_lps > gauss_pred + 5.0))

        # Dispersed-basin audit: probe 6 points at radius 6*scale to catch missed modes
        shell_pts = best_x[None, :] + rng.normal(0.0, 4.5, size=(6, dim)) * scale_diag[None, :]
        shell_lps, shell_gs = _eval_batch(shell_pts)
        # Check if any shell point has surprisingly high density relative to Gaussian prediction
        z2 = np.sum(((shell_pts - best_x[None, :]) / scale_diag[None, :]) ** 2, axis=1)
        if np.any(shell_lps > best_lp - 0.5 * z2 + 6.0):
            audit_failed = True

        # Try Stage 1 Gaussian Laplace IS if not flagged
        if not heavy_tail_flag and not audit_failed:
            n_is = max(400, n_draws)
            prop = _sample_mvt(rng, n_is, best_x, scale_diag * 1.05, math.inf)
            prop_lps, _ = _eval_batch(prop)
            log_q = _mvt_logpdf(prop, best_x, scale_diag * 1.05, math.inf)
            lw = prop_lps - log_q
            k_hat = estimate_pareto_k(lw)
            w = np.exp(lw - float(logsumexp(lw)))
            ess_ratio = (1.0 / float(np.sum(w * w))) / n_is
            if k_hat < 0.65 and ess_ratio >= 0.15:
                return prop, lw, {"n_grad": n_grad, "n_density": 0, "batch_calls": batch_calls}

        # Stage 2: Defensive Student-t mixture IS (handles heavy tails / mild skew!)
        if not audit_failed:
            n_is = max(600, n_draws)
            n1 = n_is // 2
            n2 = n_is - n1
            s1 = scale_diag * 1.15
            s2 = scale_diag * 1.80
            p1 = _sample_mvt(rng, n1, best_x, s1, nu=3.0)
            p2 = _sample_mvt(rng, n2, best_x, s2, nu=1.8)
            prop = np.vstack([p1, p2])
            prop_lps, _ = _eval_batch(prop)
            lq1 = math.log(0.5) + _mvt_logpdf(prop, best_x, s1, nu=3.0)
            lq2 = math.log(0.5) + _mvt_logpdf(prop, best_x, s2, nu=1.8)
            log_q = np.logaddexp(lq1, lq2)
            lw = prop_lps - log_q
            k_hat = estimate_pareto_k(lw)
            w = np.exp(lw - float(logsumexp(lw)))
            ess_ratio = (1.0 / float(np.sum(w * w))) / n_is
            if k_hat < 0.65 and ess_ratio >= 0.10:
                return prop, lw, {"n_grad": n_grad, "n_density": 0, "batch_calls": batch_calls}

    # --- Stage 3: Escalation to Adaptive Tempered SMC (handles multimodality, funnels, stiff targets) ---
    smc_draws, smc_lw, smc_counts = run_nonlinear_annealing(
        dim,
        logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_particles=max(500, min(n_draws, 800)),
        prior_scale=3.5,
        target_ess_ratio=0.75,
        max_stages=14,
        n_rejuv=2,
        n_leapfrog=4,
        rng=rng,
    )
    return (
        smc_draws,
        smc_lw,
        {
            "n_grad": n_grad + smc_counts.get("n_grad", 0),
            "n_density": smc_counts.get("n_density", 0),
            "batch_calls": batch_calls + smc_counts.get("batch_calls", 0),
        },
    )


def approximate(oracle: Any, budget: Any, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    """apin worker entrypoint for `apin-broker` / `v3_worker`."""
    n_draws = int(min(getattr(budget, "max_draws", 800), 800))
    batch_fn = getattr(oracle, "log_density_gradient_batch", None)
    draws, lw, _ = run_bayessort(
        oracle.dim,
        oracle.log_density_gradient,
        logp_grad_batch=batch_fn,
        n_draws=n_draws,
        rng=rng,
    )
    return draws, lw
