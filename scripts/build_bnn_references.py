#!/usr/bin/env python3
"""Certified references for the small BNN tasks (`bnn_*_tanh3`), independent of every benchmarked method.

    uv run --with jax python scripts/build_bnn_references.py [--cases a,b] [--runs 8] [--particles 1024]

Each run is tempered sequential Monte Carlo from the prior, with HMC moves preconditioned by the
particle covariance after folding away the hidden-unit symmetry (a fold leaves the density unchanged,
so the moves stay valid). Runs are independent. A reference is written only if

1. the log evidence agrees across runs (standard deviation <= `--max-logz-sd`), and
2. both halves of the runs agree on every scored mean and spread (Benjamini-Hochberg at 0.01).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.bnn_suite import (
    BNN_SMALL_CASE_IDS,
    HALF_LOG_2PI,
    MlpRegressionPosterior,
    bnn_jax_lp_u,
    get_bnn_target,
)
from apin_eval.friends_targets import FRIENDS_REF_DIR, verify_split_half_agreement

LEAPFROG_MAX = 16


def fold(t: MlpRegressionPosterior, u: np.ndarray) -> np.ndarray:
    """One representative per equioutput orbit of a one-hidden-layer tanh net: output weights positive and ascending."""
    (ws, bs, m, p), (vs, *_) = t.layers
    n = len(u)
    w, b, v = u[:, ws].reshape(n, m, p), u[:, bs], u[:, vs]
    s = np.where(v < 0.0, -1.0, 1.0)
    order = np.argsort(np.abs(v), axis=1)
    out = u.copy()
    out[:, ws] = np.take_along_axis(w * s[:, :, None], order[:, :, None], axis=1).reshape(n, -1)
    out[:, bs] = np.take_along_axis(b * s, order, axis=1)
    out[:, vs] = np.take_along_axis(v * s, order, axis=1)
    return out


def make_moves(t: MlpRegressionPosterior):
    import jax
    import jax.numpy as jnp

    lp_u = bnn_jax_lp_u(t.case_id, t.export_data(), jnp)

    def parts(u):
        # Prior sampled exactly at beta = 0: standard normal weights, sigma ~ HalfNormal(1).
        ls = u[-1]
        prior = -0.5 * jnp.sum(u[:-1] ** 2) - t.n_weights * HALF_LOG_2PI + math.log(2.0) - HALF_LOG_2PI - 0.5 * jnp.exp(2.0 * ls) + ls
        like = lp_u(u) - prior
        return like, prior

    def tempered(u, beta):
        like, prior = parts(u)
        return beta * like + prior, like

    vg = jax.vmap(jax.value_and_grad(tempered, has_aux=True), in_axes=(0, None))

    @jax.jit
    def loglike(u):
        return jax.vmap(parts)(u)[0]

    @jax.jit
    def moves(key, u, beta, chol, log_eps, n_moves):
        def one(i, st):
            key, u, (lp, like), g, le, acc_sum = st
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            p = jax.random.normal(k1, u.shape)
            eps = jnp.exp(le) * jax.random.uniform(k2, (len(u), 1), minval=0.6, maxval=1.2)
            steps = jax.random.randint(k3, (), 1, LEAPFROG_MAX + 1)

            def leap(_, s):
                q, r, g, _ = s
                r = r + 0.5 * eps * (g @ chol)
                q = q + eps * (r @ chol.T)
                (l2, k2_), g = vg(q, beta)
                return q, r + 0.5 * eps * (g @ chol), g, (l2, k2_)

            q, r, g2, (lp2, like2) = jax.lax.fori_loop(0, steps, leap, (u, p, g, (lp, like)))
            log_a = lp2 - lp + 0.5 * jnp.sum(p * p - r * r, axis=1)
            log_a = jnp.where(jnp.isfinite(log_a), log_a, -jnp.inf)
            a = jnp.minimum(1.0, jnp.exp(log_a))
            ok = jnp.log(jax.random.uniform(k4, log_a.shape)) < log_a
            pick = lambda x, y: jnp.where(ok.reshape(-1, *[1] * (x.ndim - 1)), x, y)
            le = le + 0.1 * (a.mean() - 0.8)
            return key, pick(q, u), (pick(lp2, lp), pick(like2, like)), pick(g2, g), le, acc_sum + a.mean()

        (lp, like), g = vg(u, beta)
        key, u, (lp, like), g, le, acc = jax.lax.fori_loop(0, n_moves, one, (key, u, (lp, like), g, log_eps, 0.0))
        return u, like, le, acc / n_moves

    return loglike, moves


def smc_run(t, kernels, n: int, seed: int, ess_target: float, n_moves: int, n_final: int) -> tuple[np.ndarray, float, dict]:
    import jax

    loglike, moves = kernels
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    u = rng.normal(size=(n, t.dim))
    u[:, -1] = np.log(np.abs(rng.normal(size=n)))
    like = np.asarray(loglike(u))
    beta, log_z, log_eps, stages = 0.0, 0.0, math.log(0.3), 0

    def weights(db: float) -> tuple[np.ndarray, float]:
        lw = db * np.where(np.isfinite(like), like, -np.inf)
        top = lw.max()
        w = np.exp(lw - top)
        return w / w.sum(), top + math.log(w.mean())

    acc = 0.0
    while beta < 1.0:
        lo, hi = 0.0, 1.0 - beta
        w, dz = weights(hi)
        if 1.0 / np.sum(w**2) < ess_target * n:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                w, dz = weights(mid)
                lo, hi = (mid, hi) if 1.0 / np.sum(w**2) >= ess_target * n else (lo, mid)
            hi = lo
            w, dz = weights(hi)
        beta, log_z, stages = min(1.0, beta + hi), log_z + dz, stages + 1
        at = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n).clip(max=n - 1)  # systematic resampling
        u = fold(t, u[at])
        cov = np.cov(u.T) + 1e-8 * np.eye(t.dim)
        chol = np.linalg.cholesky(cov)
        key, sub = jax.random.split(key)
        u, like, log_eps, acc = moves(sub, u, beta, chol, log_eps, n_final if beta >= 1.0 else n_moves)
        u, like, log_eps = np.asarray(u), np.asarray(like), float(log_eps)
    return u[rng.permutation(n)], log_z, {"stages": stages, "final_accept": float(acc), "final_step": math.exp(log_eps)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(BNN_SMALL_CASE_IDS))
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--particles", type=int, default=1024)
    ap.add_argument("--ess", type=float, default=0.9)
    ap.add_argument("--moves", type=int, default=8)
    ap.add_argument("--final-moves", type=int, default=200)
    ap.add_argument("--max-logz-sd", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=FRIENDS_REF_DIR)
    args = ap.parse_args()
    import jax

    jax.config.update("jax_enable_x64", True)
    for case in args.cases.split(","):
        t, t0 = get_bnn_target(case), time.perf_counter()
        kernels = make_moves(t)
        runs = []
        for r in range(args.runs):
            runs.append(smc_run(t, kernels, args.particles, args.seed + 1000 * r, args.ess, args.moves, args.final_moves))
            print(f"  {case} run {r}: logZ {runs[-1][1]:.2f} {runs[-1][2]} {time.perf_counter() - t0:.0f}s", flush=True)
        log_z = np.array([r[1] for r in runs])
        chains = t.forward_functional(np.stack([r[0] for r in runs]))
        half = args.runs // 2
        d = chains.shape[-1]
        check = verify_split_half_agreement(chains[:half].reshape(-1, d), chains[half:].reshape(-1, d), chains=chains)
        ok = bool(check["agreed"] and log_z.std(ddof=1) <= args.max_logz_sd)
        receipt = {
            "case_id": case, "certified": ok, "log_z": float(log_z.mean()), "log_z_sd": float(log_z.std(ddof=1)),
            "split_half": {k: (float(v) if isinstance(v, float) else v) for k, v in check.items()},
            "runs": args.runs, "particles": args.particles, "ess": args.ess, "moves": args.moves, "final_moves": args.final_moves,
            "seed": args.seed, "wall_s": round(time.perf_counter() - t0, 1),
            **{k: v for k, v in t.predictive_summary(np.concatenate([r[0] for r in runs])).items()},
        }
        print(json.dumps(receipt), flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        if ok:
            np.savez_compressed(
                args.out / f"{case}.npz", chains=chains.astype(np.float32),
                split_half_max_z=np.float64(check["max_z"]), split_half_n_disputed=np.int64(check["n_disputed"]), receipt=json.dumps(receipt),
            )


if __name__ == "__main__":
    main()
