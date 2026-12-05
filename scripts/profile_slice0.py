"""Profile the real Slice 0 CPU execution path on a shipped Stan posterior.

Measures and breaks down:
1. Raw BridgeStan C++ calls (log_density, log_density_gradient, log_density_hessian_vector_product)
2. Python adapter + metered Counter overhead (StanSamplingTarget + harness.logdensity.Counter)
3. Real end-to-end framed IPC runs through `harness.v2_ipc.run_isolated_approximate`
   (worker launch -> handshake -> framed oracle calls -> draw receipt) for:
   - Scalar B=1 vs batched B=16, B=64, B=256 gradient microbenchmarks
   - Real `single_chain_hmc` (scalar oracle) and `tempered_smc` (batched oracle) solvers
   compared against identical in-process solver runs.

Usage:
    uv run python scripts/profile_slice0.py
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from apin_eval.slice0 import run_single_chain_hmc, run_tempered_smc
from harness.logdensity import Counter
from harness.v2_eval import ApproxBudget
from harness.v2_ipc import run_isolated_approximate
from harness.v2_targets import load_stan_target

_SUBMISSION_MICROBENCH = '''"""Microbenchmark submission for real v2_ipc framed handler timing."""
import numpy as np

requires = ["grad"]

def approximate(oracle, budget, rng):
    d = oracle.dim
    n_evals = {n_evals}
    batch_size = {batch_size}
    if batch_size <= 1:
        x = rng.standard_normal(d)
        for _ in range(n_evals):
            oracle.log_density_gradient(x)
    else:
        n_rounds = max(1, n_evals // batch_size)
        xs = rng.standard_normal((batch_size, d))
        for _ in range(n_rounds):
            oracle.log_density_gradient_batch(xs)
    return rng.standard_normal((16, d)), None
'''

_SUBMISSION_HMC = '''"""Single-chain HMC submission timed end-to-end through v2_ipc."""
import math
import numpy as np

requires = ["grad"]

def approximate(oracle, budget, rng):
    d = oracle.dim
    q = rng.normal(0.0, 1.0, size=d)
    lp, g = oracle.log_density_gradient(q)
    eps = 0.30
    n_leapfrog = 6
    n_warmup = 300
    n_draws = 800
    inv_mass = None
    w_buf = np.empty((n_warmup, d), dtype=np.float64)
    half_w = n_warmup // 2

    def step(q_cur, lp_cur, g_cur, eps_s):
        p0 = rng.standard_normal(d) if inv_mass is None else rng.standard_normal(d) / np.sqrt(inv_mass)
        k0 = 0.5 * float(p0 @ p0 if inv_mass is None else np.sum(inv_mass * p0 * p0))
        qn = q_cur.copy()
        pn = p0 + 0.5 * eps_s * g_cur
        for s in range(n_leapfrog):
            qn = qn + eps_s * (pn if inv_mass is None else inv_mass * pn)
            lpn, gn = oracle.log_density_gradient(qn)
            if not (math.isfinite(lpn) and np.all(np.isfinite(gn))):
                return q_cur, lp_cur, g_cur, False
            if s != n_leapfrog - 1:
                pn = pn + eps_s * gn
        pn = pn + 0.5 * eps_s * gn
        k1 = 0.5 * float(pn @ pn if inv_mass is None else np.sum(inv_mass * pn * pn))
        la = (lpn - k1) - (lp_cur - k0)
        if math.isfinite(la) and math.log(rng.random()) < min(0.0, la):
            return qn, lpn, gn, True
        return q_cur, lp_cur, g_cur, False

    for t in range(n_warmup):
        q, lp, g, acc = step(q, lp, g, eps * float(rng.uniform(0.8, 1.2)))
        w_buf[t] = q
        eps = float(np.clip(eps * math.exp((0.08 / math.sqrt(t + 4.0)) * ((1.0 if acc else 0.0) - 0.70)), 0.02, 0.8))
        if t == half_w:
            inv_mass = np.clip(np.var(w_buf[half_w // 4 : t + 1], axis=0), 0.05, 20.0)

    draws = np.empty((n_draws, d), dtype=np.float64)
    for i in range(n_draws):
        q, lp, g, _ = step(q, lp, g, eps * float(rng.uniform(0.8, 1.2)))
        draws[i] = q
    return draws, None
'''

_SUBMISSION_SMC = '''"""Tempered SMC submission using batched oracle timed end-to-end through v2_ipc."""
import math
import numpy as np

requires = ["grad"]

def _logsumexp(a):
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))

def approximate(oracle, budget, rng):
    d = oracle.dim
    n_p = 600
    n_temps = 6
    n_rejuv = 2
    prior_sd = 2.0
    inv_pv = 1.0 / (prior_sd * prior_sd)
    particles = rng.normal(0.0, prior_sd, size=(n_p, d))
    log_w = np.zeros(n_p, dtype=np.float64)
    t_lps, t_gs = oracle.log_density_gradient_batch(particles)
    betas = np.linspace(0.0, 1.0, n_temps + 1) ** 1.5
    eps = 0.35

    for t in range(1, len(betas)):
        db = float(betas[t] - betas[t - 1])
        beta = float(betas[t])
        prior_lps = -0.5 * inv_pv * np.sum(particles * particles, axis=1)
        log_w += db * (t_lps - prior_lps)
        log_w -= _logsumexp(log_w)
        w = np.exp(log_w)
        if (1.0 / float(np.sum(w * w))) < 0.65 * n_p:
            u = (rng.random() + np.arange(n_p)) / n_p
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            idx = np.searchsorted(cdf, u)
            particles = particles[idx].copy()
            t_lps = t_lps[idx].copy()
            t_gs = t_gs[idx].copy()
            log_w = np.zeros(n_p, dtype=np.float64)
        acc_count = 0
        for _ in range(n_rejuv):
            p0 = rng.standard_normal((n_p, d))
            k0 = 0.5 * np.sum(p0 * p0, axis=1)
            lp_cur = beta * t_lps + (1.0 - beta) * (-0.5 * inv_pv * np.sum(particles * particles, axis=1))
            g_cur = beta * t_gs - (1.0 - beta) * inv_pv * particles
            qn = particles.copy()
            pn = p0 + 0.5 * eps * g_cur
            for s in range(4):
                qn = qn + eps * pn
                nlps, ngs = oracle.log_density_gradient_batch(qn)
                gn = beta * ngs - (1.0 - beta) * inv_pv * qn
                if s != 3:
                    pn = pn + eps * gn
            pn = pn + 0.5 * eps * gn
            lp_new = beta * nlps + (1.0 - beta) * (-0.5 * inv_pv * np.sum(qn * qn, axis=1))
            k1 = 0.5 * np.sum(pn * pn, axis=1)
            la = (lp_new - k1) - (lp_cur - k0)
            acc = np.isfinite(la) & (np.log(rng.random(n_p)) < np.minimum(0.0, la))
            particles[acc] = qn[acc]
            t_lps[acc] = nlps[acc]
            t_gs[acc] = ngs[acc]
            acc_count += int(np.sum(acc))
        eps = float(np.clip(eps * math.exp(0.3 * (acc_count / (n_p * n_rejuv) - 0.65)), 0.03, 1.2))
    return particles, log_w
'''


def _run_ipc_submission(
    adapter: Any,
    cost_weights: dict[str, float],
    code: str,
    *,
    max_evals: int = 200_000,
    max_seconds: float = 30.0,
    seed: int = 1,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="apin_prof_") as tmp:
        sub = Path(tmp) / "sub.py"
        sub.write_text(code)
        budget = ApproxBudget(max_draws=2000, max_evaluations=max_evals, max_seconds=max_seconds)
        t0 = time.perf_counter()
        res = run_isolated_approximate(
            adapter,
            sub,
            budget,
            seed=seed,
            cost_weights=cost_weights,
            strict_sandbox=False,
        )
        total_wall = time.perf_counter() - t0
    return {
        "total_wall_s": round(total_wall, 4),
        "eval_s": round(float(res.eval_s), 4),
        "candidate_wall_s": round(float(res.candidate_wall_s), 4),
        "n_grad": int(res.gradient_evals),
        "n_density": int(res.density_evals),
        "oracle_roundtrips": int(res.oracle_roundtrips),
        "n_draws": int(res.draws.shape[0]),
    }


def profile_model(model_name: str = "eight_schools_noncentered", n_calls: int = 5000) -> dict[str, Any]:
    target = load_stan_target(model_name)
    bs = target.bs
    dim = target.dim
    adapter = target.sampling_target()
    rng = np.random.default_rng(0)
    thetas = rng.standard_normal((n_calls, dim)).astype(np.float64)
    vs = rng.standard_normal((n_calls, dim)).astype(np.float64)

    for i in range(50):
        bs.log_density_gradient(thetas[i], propto=False, jacobian=True)

    # 1. Raw BridgeStan C++ calls
    t0 = time.perf_counter()
    for i in range(n_calls):
        bs.log_density(thetas[i], propto=False, jacobian=True)
    raw_ld_us = (time.perf_counter() - t0) * 1e6 / n_calls

    t0 = time.perf_counter()
    for i in range(n_calls):
        bs.log_density_gradient(thetas[i], propto=False, jacobian=True)
    raw_lg_us = (time.perf_counter() - t0) * 1e6 / n_calls

    t0 = time.perf_counter()
    for i in range(n_calls):
        bs.log_density_hessian_vector_product(thetas[i], vs[i], propto=False, jacobian=True)
    raw_hvp_us = (time.perf_counter() - t0) * 1e6 / n_calls

    # 2. StanSamplingTarget + metered Counter wrapper overhead
    t0 = time.perf_counter()
    for i in range(n_calls):
        adapter.log_density_gradient(thetas[i], propto=False, jacobian=True)
    adapter_lg_us = (time.perf_counter() - t0) * 1e6 / n_calls

    counter = Counter(adapter, max_evaluations=n_calls + 100, max_seconds=60.0)
    t0 = time.perf_counter()
    for i in range(n_calls):
        counter.log_density_gradient(thetas[i])
    counter_lg_us = (time.perf_counter() - t0) * 1e6 / n_calls

    # 3. Real harness.v2_ipc end-to-end framed IPC microbenchmarks (launch -> receipt)
    # First measure bare worker launch + handshake overhead (n_evals=1)
    launch_base = _run_ipc_submission(
        adapter, target.cost_weights, _SUBMISSION_MICROBENCH.format(n_evals=1, batch_size=1), seed=10
    )
    ipc_micro: dict[str, Any] = {"worker_launch_plus_1_eval_s": launch_base["total_wall_s"]}
    for bsz, n_ev in ((1, 4000), (16, 4000), (64, 4096), (256, 4096)):
        r = _run_ipc_submission(
            adapter, target.cost_weights, _SUBMISSION_MICROBENCH.format(n_evals=n_ev, batch_size=bsz), seed=11
        )
        net_s = max(0.0, r["total_wall_s"] - launch_base["total_wall_s"])
        ipc_micro[f"B={bsz}_total_s"] = r["total_wall_s"]
        ipc_micro[f"B={bsz}_n_grad"] = r["n_grad"]
        ipc_micro[f"B={bsz}_net_us_per_eval"] = round(net_s * 1e6 / max(1, r["n_grad"] - 1), 3)

    # 4. Real end-to-end solver comparison: in-process vs real harness.v2_ipc worker
    def _inproc_profile(name: str, fn) -> dict[str, Any]:
        bs_time = 0.0
        calls = 0

        def _timed_lg(th: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal bs_time, calls
            ta = time.perf_counter()
            res = adapter.log_density_gradient(th, propto=False, jacobian=True)
            bs_time += time.perf_counter() - ta
            calls += 1
            return res

        t_w0 = time.perf_counter()
        fn(_timed_lg)
        wall_s = time.perf_counter() - t_w0
        return {
            "solver": name,
            "inproc_wall_s": round(wall_s, 4),
            "inproc_bridgestan_s": round(bs_time, 4),
            "inproc_python_s": round(max(0.0, wall_s - bs_time), 4),
            "inproc_bridgestan_pct": round(100.0 * bs_time / max(wall_s, 1e-9), 1),
            "inproc_n_grad": calls,
        }

    hmc_inproc = _inproc_profile(
        "single_chain_hmc (300w + 800d, scalar)",
        lambda lg: run_single_chain_hmc(
            dim, lg, n_warmup=300, n_draws=800, step_size=0.30, n_leapfrog=6, init_scale=1.0, rng=np.random.default_rng(1)
        ),
    )
    hmc_ipc = _run_ipc_submission(adapter, target.cost_weights, _SUBMISSION_HMC, seed=1)
    hmc_inproc["v2_ipc_end_to_end_wall_s"] = hmc_ipc["total_wall_s"]
    hmc_inproc["v2_ipc_n_grad"] = hmc_ipc["n_grad"]
    hmc_inproc["ipc_slowdown_x"] = round(hmc_ipc["total_wall_s"] / max(hmc_inproc["inproc_wall_s"], 1e-9), 2)

    def _inproc_smc_batched(lg):
        def _lg_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lps = np.empty(len(xs), dtype=np.float64)
            gs = np.empty_like(xs)
            for idx in range(len(xs)):
                lps[idx], gs[idx] = lg(xs[idx])
            return lps, gs

        return run_tempered_smc(
            dim,
            lg,
            logp_grad_batch=_lg_batch,
            n_particles=600,
            n_temps=6,
            n_rejuv=2,
            prior_sd=2.0,
            step_size=0.35,
            n_leapfrog=4,
            rng=np.random.default_rng(2),
        )

    smc_inproc = _inproc_profile("tempered_smc (600p x 6t x 2r, batched)", _inproc_smc_batched)
    smc_ipc = _run_ipc_submission(adapter, target.cost_weights, _SUBMISSION_SMC, seed=2)
    smc_inproc["v2_ipc_end_to_end_wall_s"] = smc_ipc["total_wall_s"]
    smc_inproc["v2_ipc_n_grad"] = smc_ipc["n_grad"]
    smc_inproc["ipc_slowdown_x"] = round(smc_ipc["total_wall_s"] / max(smc_inproc["inproc_wall_s"], 1e-9), 2)

    return {
        "model": model_name,
        "dim": dim,
        "setup_wall_s": round(target.setup_wall_s, 3),
        "machine": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "microbenchmarks_us_per_eval": {
            "raw_bridgestan_log_density": round(raw_ld_us, 3),
            "raw_bridgestan_log_density_gradient": round(raw_lg_us, 3),
            "raw_bridgestan_hvp": round(raw_hvp_us, 3),
            "stan_sampling_target_gradient": round(adapter_lg_us, 3),
            "metered_counter_gradient": round(counter_lg_us, 3),
            "python_wrapper_overhead_us": round(counter_lg_us - raw_lg_us, 3),
        },
        "v2_ipc_framed_handler_microbench": ipc_micro,
        "solver_profiles": [hmc_inproc, smc_inproc],
    }


def main() -> None:
    result = profile_model("eight_schools_noncentered")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
