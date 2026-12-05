"""Adaptive nonlinear-schedule tempered SMC with HMC rejuvenation (ported from `harlequin/projects/06_nonlinear_annealing`).

Frontier multimodal contender:
- Uses ESS-bisection adaptive temperature stepping from a broad Gaussian reference to the
  target posterior (naturally producing a nonlinear schedule concentrated where geometry
  shifts rapidly).
- Rejuvenates particles via vectorized, diagonally preconditioned tempered HMC moves with
  per-stage step-size adaptation, exploiting `logp_grad_batch` on `cpu-N`.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.special import logsumexp

requires = ["grad"]


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, positions)


def run_nonlinear_annealing(
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    n_particles: int = 800,
    prior_scale: float = 3.5,
    target_ess_ratio: float = 0.75,
    max_stages: int = 18,
    n_rejuv: int = 2,
    n_leapfrog: int = 4,
    step_size: float = 0.35,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run ESS-adaptive tempered SMC with preconditioned HMC rejuvenation."""
    inv_prior_var = 1.0 / (prior_scale * prior_scale)
    log_prior_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_scale * prior_scale)
    particles = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    log_w = np.zeros(n_particles, dtype=np.float64)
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

    def _prior_lp(xs: np.ndarray) -> np.ndarray:
        return log_prior_norm - 0.5 * inv_prior_var * np.sum(xs * xs, axis=1)

    target_lps, target_grads = _eval_batch(particles)
    beta = 0.0
    stage = 0
    eps = step_size

    while beta < 1.0 and stage < max_stages:
        stage += 1
        prior_lps = _prior_lp(particles)
        delta_lp = target_lps - prior_lps

        if stage == max_stages:
            beta_next = 1.0
        else:
            # Bisection for next beta keeping conditional ESS >= target_ess_ratio * N
            lo, hi = beta, 1.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                lw_cand = log_w + (mid - beta) * delta_lp
                lw_norm = lw_cand - float(logsumexp(lw_cand))
                ess_cand = 1.0 / float(np.sum(np.exp(2.0 * lw_norm)))
                if ess_cand >= target_ess_ratio * n_particles:
                    lo = mid
                else:
                    hi = mid
            min_step = (1.0 - beta) / max(1, (max_stages - stage + 1))
            beta_next = 1.0 if (1.0 - lo) < 2e-3 else max(lo, beta + 0.35 * min_step)
            beta_next = min(beta_next, 1.0)

        log_w = log_w + (beta_next - beta) * delta_lp
        log_w -= float(logsumexp(log_w))
        beta = beta_next

        # Systematic resampling when ESS < 0.80 * N (or before final rejuvenation)
        w = np.exp(log_w)
        ess = 1.0 / float(np.sum(w * w))
        if ess < 0.80 * n_particles or beta >= 1.0:
            idx = _systematic_resample(w, rng)
            particles = particles[idx].copy()
            target_lps = target_lps[idx].copy()
            target_grads = target_grads[idx].copy()
            log_w = np.zeros(n_particles, dtype=np.float64)

        # Diagonal empirical preconditioning from current particle cloud
        p_var = np.var(particles, axis=0)
        inv_mass = np.clip(p_var, 0.04, 25.0)
        sqrt_mass = 1.0 / np.sqrt(inv_mass)

        # Vectorized preconditioned tempered HMC rejuvenation
        acc_total = 0
        for _ in range(n_rejuv):
            p0 = rng.standard_normal((n_particles, dim)) * sqrt_mass[None, :]
            k0 = 0.5 * np.sum(inv_mass[None, :] * p0 * p0, axis=1)
            plp0 = _prior_lp(particles)
            lp_cur = beta * target_lps + (1.0 - beta) * plp0
            g_cur = beta * target_grads - (1.0 - beta) * inv_prior_var * particles

            q_new = particles.copy()
            p_new = p0 + 0.5 * eps * g_cur
            t_lps_new = target_lps
            t_gs_new = target_grads
            for step in range(n_leapfrog):
                q_new = q_new + eps * (inv_mass[None, :] * p_new)
                t_lps_new, t_gs_new = _eval_batch(q_new)
                g_new = beta * t_gs_new - (1.0 - beta) * inv_prior_var * q_new
                if step != n_leapfrog - 1:
                    p_new = p_new + eps * g_new
            p_new = p_new + 0.5 * eps * g_new

            plp1 = _prior_lp(q_new)
            lp_new = beta * t_lps_new + (1.0 - beta) * plp1
            k1 = 0.5 * np.sum(inv_mass[None, :] * p_new * p_new, axis=1)
            log_alpha = (lp_new - k1) - (lp_cur - k0)
            accept = np.isfinite(log_alpha) & (np.log(rng.random(n_particles)) < np.minimum(0.0, log_alpha))
            particles[accept] = q_new[accept]
            target_lps[accept] = t_lps_new[accept]
            target_grads[accept] = t_gs_new[accept]
            acc_total += int(np.sum(accept))

        acc_rate = acc_total / max(1, n_particles * n_rejuv)
        eps = float(np.clip(eps * math.exp(0.35 * (acc_rate - 0.65)), 0.02, 1.0))

    return particles, log_w, {"n_grad": n_grad, "n_density": 0, "batch_calls": batch_calls}


def approximate(oracle: Any, budget: Any, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """apin worker entrypoint for `apin-broker` / `v3_worker`."""
    n_particles = int(min(getattr(budget, "max_draws", 800), 800))
    batch_fn = getattr(oracle, "log_density_gradient_batch", None)
    draws, lw, _ = run_nonlinear_annealing(
        oracle.dim,
        oracle.log_density_gradient,
        logp_grad_batch=batch_fn,
        n_particles=n_particles,
        rng=rng,
    )
    return draws, lw
