"""Starter Frontier sampler: batched, diagonally preconditioned MALA over parallel chains, plus
occasional global independence jumps from a broad Gaussian fitted to all chains.

Contract: `approximate(oracle, budget, rng) -> (draws[N, dim], log_weights[N] | None)`.
The oracle exposes `dim`, `log_density(x)`, `log_density_gradient(x)` and batched variants.

Try it:   uv run apin bench examples/starter_sampler.py --board frontier
It scores on the easy boards and leaves clear headroom: the global jumps stop working as
dimension or mode count grows (multimodal_4d), and a fixed diagonal metric cannot follow
the funnel neck (funnel_10d).
"""

import time

import numpy as np

N_CHAINS = 16
JUMP_EVERY = 4  # every 4th step is a global jump


def approximate(oracle, budget, rng):
    max_seconds = float(getattr(budget, "max_seconds", 2.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    t_end = time.monotonic() + 0.6 * max_seconds
    n_out = int(getattr(budget, "max_draws", 500))
    max_evals = int(0.4 * (int(getattr(budget, "max_evaluations", 0)) or 100_000))
    d = oracle.dim

    x = rng.normal(scale=2.0, size=(N_CHAINS, d))  # overdispersed starts
    lp, g = oracle.log_density_gradient_batch(x)
    evals = N_CHAINS
    scale = np.ones(d)  # diagonal metric, learned from the chains during warmup
    step = np.full(N_CHAINS, 0.5 / np.sqrt(d))
    samples, it, warmup = [], 0, True
    t_warm = time.monotonic() + 0.4 * (t_end - time.monotonic())
    warm_evals = int(0.4 * max_evals)

    center = np.zeros(d)
    while time.monotonic() < t_end and evals + N_CHAINS <= max_evals:
        it += 1
        evals += N_CHAINS
        if it % JUMP_EVERY == 0:  # global move: Metropolis-Hastings independence proposal
            y = center + 1.5 * scale * rng.standard_normal(x.shape)
            lp_y, g_y = oracle.log_density_gradient_batch(y)
            log_q_x, log_q_y = (-0.5 * np.sum(((z - center) / (1.5 * scale)) ** 2, axis=1) for z in (x, y))
            log_a = np.where(np.isfinite(lp_y), lp_y - lp + log_q_x - log_q_y, -np.inf)
            accept = np.log(rng.uniform(size=N_CHAINS)) < log_a
            x[accept], lp[accept], g[accept] = y[accept], lp_y[accept], g_y[accept]
            continue
        h = step[:, None] * scale
        mean_fwd = x + 0.5 * h**2 * g
        y = mean_fwd + h * rng.standard_normal(x.shape)
        lp_y, g_y = oracle.log_density_gradient_batch(y)
        mean_bwd = y + 0.5 * h**2 * g_y
        log_q_fwd = -0.5 * np.sum(((y - mean_fwd) / h) ** 2, axis=1)
        log_q_bwd = -0.5 * np.sum(((x - mean_bwd) / h) ** 2, axis=1)
        log_a = np.where(np.isfinite(lp_y), lp_y - lp + log_q_bwd - log_q_fwd, -np.inf)
        accept = np.log(rng.uniform(size=N_CHAINS)) < log_a
        x[accept], lp[accept], g[accept] = y[accept], lp_y[accept], g_y[accept]

        if warmup:  # Robbins-Monro step size toward 57% acceptance, then pooled variance metric
            step *= np.exp((accept - 0.57) / np.sqrt(it))
            if it % 25 == 0:
                center, scale = x.mean(axis=0), np.sqrt(np.clip(np.var(x, axis=0), 1e-6, 1e6))
            if time.monotonic() > t_warm or evals >= warm_evals:
                warmup = False
        else:
            samples.append(x.copy())

    if not samples:  # budget too tight: return the current chain states
        samples.append(x.copy())
    draws = np.concatenate(samples[len(samples) // 10 :] or samples, axis=0)
    keep = np.linspace(0, len(draws) - 1, min(n_out, len(draws))).astype(int)
    return draws[keep], None
