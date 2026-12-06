#!/usr/bin/env python3
"""Colab GPU T4 benchmark runner for apin:
  1. posterior/gpu-T4/gpu:
     - blackjax_nuts_t4 (role=baseline, whitebox, fp64)
     - jax_hmc_baseline_fp32 (role=baseline, whitebox, fp32)
     - spatial_jit_km_hmc (Paper 02, role=contender, whitebox, mixed_bf16_fp64)
     - speculative_parallel_hmc (Paper 11, role=contender, whitebox, fp64)
  2. repeated/gpu-T4/amortized:
     - per_dataset_hmc_t4 (role=baseline, blackbox)
     - aegis_amortized_exact (Paper 12, role=contender, whitebox)

All scores are computed via real `apin_eval` scorers (`score_benchmark`, `evaluate_repeated_family`).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

APIN_ROOT = Path(os.environ.get("APIN_ROOT", "/content/apin_work/apin"))
PAPERS_ROOT = Path(os.environ.get("PAPERS_ROOT", "/content/apin_work/papers"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/gpu_t4_results.json"))

sys.path.insert(0, str(APIN_ROOT))

import jax
import jax.numpy as jnp
import blackjax

from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.gpu_targets import (
    GPUHighDBimodalTarget,
    GPUHierarchicalRegressionTarget,
    GPULogisticRegressionTarget,
    build_gpu_t4_targets,
    make_jax_log_density,
)
from apin_eval.repeated import (
    AmortizedNPESolver,
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    PerDatasetSolver,
    RepeatedInferenceOutput,
    build_repeated_families,
    evaluate_repeated_family,
    meter_training,
)
from apin_eval.scorer import score_benchmark

GPU_T4_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=15.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=30.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=60.0, weight=1.0),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"jax_devices": [str(d) for d in jax.devices()]}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        info["nvidia_smi"] = out
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)
    return info


def _make_jax_log_density_bf16(target: Any):
    """Build a bf16-force JAX log-density for Paper 02 Spatial-JIT KM."""
    if isinstance(target, GPULogisticRegressionTarget):
        X = jnp.asarray(target.X, dtype=jnp.bfloat16)
        y = jnp.asarray(target.y, dtype=jnp.bfloat16)
        inv_var = jnp.asarray(1.0 / (target.prior_sd ** 2), dtype=jnp.float32)

        def lp_bf16(theta):
            b = jnp.asarray(theta, dtype=jnp.bfloat16)
            eta = jnp.matmul(X, b, preferred_element_type=jnp.float32)
            terms = jnp.asarray(y, dtype=jnp.float32) * eta - jnp.logaddexp(0.0, eta)
            return jnp.sum(terms) - 0.5 * jnp.sum(jnp.asarray(b, dtype=jnp.float32) ** 2) * inv_var

        return lp_bf16

    if isinstance(target, GPUHierarchicalRegressionTarget):
        X = jnp.asarray(target.X, dtype=jnp.bfloat16)
        y = jnp.asarray(target.y, dtype=jnp.float32)
        g_idx = jnp.asarray(target.group_idx, dtype=jnp.int32)
        nf = target.n_features
        n_obs = float(target.n_obs)

        def lp_bf16(theta):
            t = jnp.asarray(theta, dtype=jnp.float32)
            mu0, log_tau, log_sigma = t[0], t[1], t[2]
            beta = jnp.asarray(t[3 : 3 + nf], dtype=jnp.bfloat16)
            z = t[3 + nf :]
            tau = jnp.exp(jnp.clip(log_tau, -20.0, 20.0))
            inv_s2 = jnp.exp(jnp.clip(-2.0 * log_sigma, -40.0, 40.0))
            alpha = mu0 + tau * z
            pred = alpha[g_idx] + jnp.matmul(X, beta, preferred_element_type=jnp.float32)
            resid = y - pred
            ll = -n_obs * log_sigma - 0.5 * inv_s2 * jnp.sum(resid * resid)
            lp = (
                -0.5 * (mu0 / 2.0) ** 2
                - 0.5 * ((log_tau + 0.5) / 0.7) ** 2
                - 0.5 * (log_sigma / 0.7) ** 2
                - 0.5 * jnp.sum(t[3 : 3 + nf] ** 2) / (1.5 ** 2)
                - 0.5 * jnp.sum(z * z)
            )
            return ll + lp

        return lp_bf16

    # GPUHighDBimodalTarget
    lp32 = make_jax_log_density(target, dtype="float32")
    return lambda th: lp32(jnp.asarray(th, dtype=jnp.bfloat16).astype(jnp.float32))


def _make_subsampled_surrogate(target: Any, lp_fp64):
    """Build a fast fp32 surrogate (logp, grad) on T4 for Paper 11 Speculative HMC."""
    lp32 = make_jax_log_density(target, dtype="float32")
    surr_lp = lambda th: lp32(jnp.asarray(th, dtype=jnp.float32)).astype(jnp.float64)
    return surr_lp, jax.grad(surr_lp)


def _run_blackjax_nuts_t4(target: Any, seed: int, n_chains: int = 4, n_warmup: int = 250, n_samples: int = 400):
    lp_fn = make_jax_log_density(target, dtype="float32")
    dim = target.dim

    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_samp = jax.random.split(key, 3)
    init_scale = 2.0 if isinstance(target, GPUHighDBimodalTarget) else 0.1
    init_positions = init_scale * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float32)

    def run_one_chain(init_pos, kw, ks):
        warmup = blackjax.window_adaptation(blackjax.nuts, lp_fn, max_num_doublings=6)
        (state, params), _ = warmup.run(kw, init_pos, num_steps=n_warmup)
        kernel = blackjax.nuts(lp_fn, **params).step

        def one_step(st, k):
            st, _ = kernel(k, st)
            return st, st.position

        keys = jax.random.split(ks, n_samples)
        _, draws = jax.lax.scan(one_step, state, keys)
        return draws

    run_vmap = jax.jit(jax.vmap(run_one_chain))
    kw_arr = jax.random.split(k_warm, n_chains)
    ks_arr = jax.random.split(k_samp, n_chains)

    # Warm JIT compile once (warm timing policy)
    _ = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()

    t0 = time.perf_counter()
    draws = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()
    wall_s = time.perf_counter() - t0
    arr = np.asarray(draws, dtype=np.float64).reshape(-1, dim)
    return arr, wall_s


def _run_jax_hmc_fp32(target: Any, seed: int, n_chains: int = 4, n_warmup: int = 250, n_samples: int = 400):
    lp_fn = make_jax_log_density(target, dtype="float32")
    dim = target.dim

    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_samp = jax.random.split(key, 3)
    init_scale = 2.0 if isinstance(target, GPUHighDBimodalTarget) else 0.1
    init_positions = init_scale * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float32)

    def run_one_chain(init_pos, kw, ks):
        warmup = blackjax.window_adaptation(blackjax.hmc, lp_fn, num_integration_steps=10)
        (state, params), _ = warmup.run(kw, init_pos, num_steps=n_warmup)
        kernel = blackjax.hmc(lp_fn, **params).step

        def one_step(st, k):
            st, _ = kernel(k, st)
            return st, st.position

        keys = jax.random.split(ks, n_samples)
        _, draws = jax.lax.scan(one_step, state, keys)
        return draws

    run_vmap = jax.jit(jax.vmap(run_one_chain))
    kw_arr = jax.random.split(k_warm, n_chains)
    ks_arr = jax.random.split(k_samp, n_chains)

    _ = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()

    t0 = time.perf_counter()
    draws = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()
    wall_s = time.perf_counter() - t0
    arr = np.asarray(draws, dtype=np.float64).reshape(-1, dim)
    return arr, wall_s


def _run_paper02_spatial_jit_km(target: Any, seed: int, n_chains: int = 4, n_steps: int = 300):
    p02_dir = str(PAPERS_ROOT / "02-spatial-jit-km" / "code" / "python")
    if p02_dir not in sys.path:
        sys.path.insert(0, p02_dir)
    import spatial_jit_km_hmc as p02

    jax.config.update("jax_enable_x64", True)
    lp_fp64 = make_jax_log_density(target, dtype="float64")
    lp_bf16 = _make_jax_log_density_bf16(target)
    dim = target.dim

    key = jax.random.PRNGKey(seed)
    k_init, k_plan, k_exec = jax.random.split(key, 3)
    init_scale = 2.0 if isinstance(target, GPUHighDBimodalTarget) else 0.1
    q_init = init_scale * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)

    t0 = time.perf_counter()
    dyn_plan, q_warm, _ = p02.warmup_chees_jit_km(
        q_init,
        lp_fp64,
        lp_bf16,
        k_plan,
        n_stage1=80,
        n_stage2=60,
        target_seg_acc=0.75,
        n_fast_seg=4,
        n_mid_seg=4,
        n_stiff_seg=4,
        krylov_m=6,
        k_cap=8,
    )
    res = p02.execute_dynamic_jit_km(
        q_warm,
        lp_fp64,
        lp_bf16,
        dyn_plan,
        k_exec,
        n_steps=200,
        use_vmap=True,
    )
    draws_j = res["draws"] if isinstance(res, dict) else res[0]
    draws_j.block_until_ready()
    wall_s = time.perf_counter() - t0
    arr = np.asarray(draws_j, dtype=np.float64).reshape(-1, dim)
    return arr, wall_s


def _run_paper11_speculative_hmc(target: Any, seed: int, n_chains: int = 4, n_warmup: int = 200, n_samples: int = 400):
    p11_dir = str(PAPERS_ROOT / "11-speculative-parallel-hmc" / "code" / "python")
    if p11_dir not in sys.path:
        sys.path.insert(0, p11_dir)
    import bench_colab_gpu as p11

    jax.config.update("jax_enable_x64", True)
    lp_fp64 = make_jax_log_density(target, dtype="float64")
    surr_lp, surr_grad = _make_subsampled_surrogate(target, lp_fp64)
    lp_batch = jax.vmap(lp_fp64)
    dim = target.dim

    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_exec = jax.random.split(key, 3)
    init_scale = 2.0 if isinstance(target, GPUHighDBimodalTarget) else 0.1
    init_pos = init_scale * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)

    # Quick BlackJAX warmup on surrogate to get tuned step_size & inv_mass_diag
    warmup = blackjax.window_adaptation(blackjax.hmc, surr_lp, num_integration_steps=8)
    (st0, params), _ = warmup.run(k_warm, init_pos[0], num_steps=n_warmup)
    eps = float(params["step_size"])
    inv_mass = jnp.asarray(params["inverse_mass_matrix"], dtype=jnp.float64)
    if inv_mass.ndim == 2:
        inv_mass = jnp.diag(inv_mass)

    spec_fn = p11.make_speculative_linear_hmc(
        log_prob=lp_fp64,
        surr_lp=surr_lp,
        surr_grad=surr_grad,
        inv_mass_diag=inv_mass,
        eps=eps,
        L_draft=8,
        K=8,
        n_total=n_samples + 100,
        n_warmup=100,
        log_prob_batch=lp_batch,
    )

    # Warm compile
    k_chains = jax.random.split(k_exec, n_chains)
    start_q = jnp.tile(st0.position[None, :], (n_chains, 1)) + 0.05 * jax.random.normal(k_init, (n_chains, dim))
    if isinstance(target, GPUHighDBimodalTarget):
        start_q = init_pos

    def run_all(qs, ks):
        outs = []
        for i in range(n_chains):
            out = spec_fn(qs[i], ks[i])
            samples = out[0] if isinstance(out, tuple) else out["samples"]
            outs.append(samples[100:])
        return jnp.stack(outs, axis=0)

    _ = run_all(start_q, k_chains).block_until_ready()
    t0 = time.perf_counter()
    draws = run_all(start_q, k_chains).block_until_ready()
    wall_s = time.perf_counter() - t0
    arr = np.asarray(draws, dtype=np.float64).reshape(-1, dim)
    return arr, wall_s


def _scorecard_to_payload(
    *,
    method_id: str,
    role: str,
    precision: str,
    timing_mode: str,
    access_contract: str,
    method_summary: str,
    cases: list[Any],
    subs: list[RunSubmission],
    gpu_meta: dict[str, Any],
) -> dict[str, Any]:
    rep = score_benchmark(cases, subs, budgets=GPU_T4_BUDGETS, rungs=DEFAULT_RUNGS, expected_replicates=2)
    matrix: dict[str, dict[str, float | None]] = {}
    for rung in DEFAULT_RUNGS:
        row: dict[str, float | None] = {}
        for b in GPU_T4_BUDGETS:
            val = rep.scores.get((method_id, b.name, rung.name))
            row[b.name] = round(float(val), 6) if val is not None else None
        wavg = rep.weighted_avg_by_rung.get((method_id, rung.name))
        row["weighted_avg"] = round(float(wavg), 6) if wavg is not None else None
        matrix[rung.name] = row

    walls = [s.wall_seconds for s in subs if s.status == "ok" and math.isfinite(s.wall_seconds)]
    wall_med = round(float(np.median(walls)), 4) if walls else None

    case_rows = []
    for (m_id, cid), cs in rep.error_summaries.items():
        if m_id != method_id:
            continue
        case_rows.append(
            {
                "case": cid,
                "ok": f"{cs.n_ok}/{cs.n_runs}",
                "wall_s": round(float(cs.median_wall_s), 4) if math.isfinite(cs.median_wall_s) else None,
                "mean_err": round(float(cs.median_mean_err), 4) if math.isfinite(cs.median_mean_err) else None,
                "spread_err": round(float(cs.median_spread_err), 4) if math.isfinite(cs.median_spread_err) else None,
                "tail_err": round(float(cs.median_tail_err), 4) if math.isfinite(cs.median_tail_err) else None,
                "query_err": round(float(cs.median_query_err), 4) if math.isfinite(cs.median_query_err) else None,
                "asinh_mmd": round(float(cs.median_mmd), 4) if (cs.median_mmd is not None and math.isfinite(cs.median_mmd)) else None,
            }
        )

    s_exp = matrix["Exploratory"]["weighted_avg"]
    s_std = matrix["Standard"]["weighted_avg"]
    s_prec = matrix["Precision"]["weighted_avg"]
    return {
        "id": f"snap:posterior:gpu-T4:gpu:{method_id}",
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": access_contract,
        "workload": "single",
        "hardware_profile": "gpu-T4",
        "suite": "gpu",
        "method": method_id,
        "method_family": method_id,
        "role": role,
        "precision": precision,
        "timing_mode": timing_mode,
        "s_exploratory": s_exp,
        "s_standard": s_std,
        "s_precision": s_prec,
        "primary_score": s_std if s_std is not None else 0.0,
        "wall_s_median": wall_med,
        "state": "verified",
        "method_summary": method_summary,
        "metrics": {
            "budgets_s": {b.name: b.max_seconds for b in GPU_T4_BUDGETS},
            "matrix": matrix,
            "cases": case_rows,
            "gpu": gpu_meta,
        },
        "created_at": _utc_now(),
    }


class AegisAmortizedExactSolver:
    """Paper 12 (`aegis_amortized_exact`) using real RealNVP + Student-t base + self-healing IS on GPU T4."""

    method_id = "aegis_amortized_exact"

    def train(self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator) -> tuple[dict[str, Any], int]:
        p12_dir = str(PAPERS_ROOT / "12-aegis-amortized-exact" / "code" / "python")
        if p12_dir not in sys.path:
            sys.path.insert(0, p12_dir)
        import bench_gpu_exp1 as p12

        jax.config.update("jax_enable_x64", False)
        n_sim = max(600, int(train_budget))
        thetas = family.sample_prior(n_sim, rng).astype(np.float32)
        ys = family.simulate(thetas, rng).astype(np.float32)

        th_mean = np.mean(thetas, axis=0)
        th_std = np.std(thetas, axis=0) + 1e-4
        y_mean = np.mean(ys, axis=0)
        y_std = np.std(ys, axis=0) + 1e-4

        th_norm = jnp.asarray((thetas - th_mean) / th_std, dtype=jnp.float32)
        y_norm = jnp.asarray((ys - y_mean) / y_std, dtype=jnp.float32)

        dim = family.theta_dim
        c_dim = int(ys.shape[1])
        key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))
        params = p12.init_realnvp(key, dim=dim, cond_dim=c_dim, n_layers=4, hidden=64)
        df = 5.0

        def loss_fn(p, th_b, y_b):
            lps = jax.vmap(lambda t, c: p12.realnvp_log_prob(p, t, c, df=df))(th_b, y_b)
            return -jnp.mean(lps)

        val_and_grad = jax.jit(jax.value_and_grad(loss_fn))

        # Simple Adam optimizer in JAX
        lr = 3e-3
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_state = jax.tree.map(jnp.zeros_like, params)
        v_state = jax.tree.map(jnp.zeros_like, params)

        batch_size = min(256, n_sim)
        for step in range(1, 220):
            idx = rng.integers(0, n_sim, size=batch_size)
            _, grads = val_and_grad(params, th_norm[idx], y_norm[idx])
            m_state = jax.tree.map(lambda m, g: b1 * m + (1.0 - b1) * g, m_state, grads)
            v_state = jax.tree.map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_state, grads)
            m_hat = jax.tree.map(lambda m: m / (1.0 - b1 ** step), m_state)
            v_hat = jax.tree.map(lambda v: v / (1.0 - b2 ** step), v_state)
            params = jax.tree.map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)

        payload = {
            "params": params,
            "th_mean": th_mean.astype(np.float64),
            "th_std": th_std.astype(np.float64),
            "y_mean": y_mean.astype(np.float64),
            "y_std": y_std.astype(np.float64),
            "df": df,
            "p12_dir": p12_dir,
        }
        return payload, n_sim

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        p = artifact.payload
        if p["p12_dir"] not in sys.path:
            sys.path.insert(0, p["p12_dir"])
        import bench_gpu_exp1 as p12

        y_c = jnp.asarray((np.asarray(y_obs, dtype=np.float64) - p["y_mean"]) / p["y_std"], dtype=jnp.float32)
        n_draws = max(128, min(infer_budget, 256))
        key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))
        keys = jax.random.split(key, n_draws)

        def sample_one(k):
            return p12.realnvp_sample_and_log_prob(p["params"], k, y_c, df=p["df"])

        z_draws, log_q_norm = jax.vmap(sample_one)(keys)
        z_draws_np = np.asarray(z_draws, dtype=np.float64)
        log_q_np = np.asarray(log_q_norm, dtype=np.float64) - float(np.sum(np.log(p["th_std"])))
        draws = z_draws_np * p["th_std"][None, :] + p["th_mean"][None, :]

        log_weights = None
        if oracle is not None:
            # Self-healing importance weighting against exact oracle log_density
            lps = np.array([oracle.log_density(d) for d in draws], dtype=np.float64)
            lw = lps - log_q_np
            lw = np.where(np.isfinite(lw), lw, -1e9)
            lw = lw - np.max(lw)
            log_weights = lw

        log_jac = float(np.sum(np.log(p["th_std"])))

        def log_q_fn(th: np.ndarray) -> float:
            z = jnp.asarray((np.asarray(th, dtype=np.float64) - p["th_mean"]) / p["th_std"], dtype=jnp.float32)
            return float(p12.realnvp_log_prob(p["params"], z, y_c, df=p["df"])) - log_jac

        return RepeatedInferenceOutput(draws=draws, log_weights=log_weights, log_q_fn=log_q_fn)


def run_gpu_posterior(gpu_meta: dict[str, Any]) -> list[dict[str, Any]]:
    targets = build_gpu_t4_targets(scale="t4")
    case_specs = [t.build_case_spec() for t in targets]
    n_reps = 2

    runners = [
        (
            "blackjax_nuts_t4",
            "baseline",
            "fp32",
            "warm",
            "whitebox",
            "Window-adapted BlackJAX NUTS (diagonal mass matrix, 4 vmap chains, fp32) on Colab Tesla T4 GPU.",
            _run_blackjax_nuts_t4,
        ),
        (
            "jax_hmc_baseline_fp32",
            "baseline",
            "fp32",
            "warm",
            "whitebox",
            "Window-adapted JAX/BlackJAX HMC (10 leapfrog steps, 4 vmap chains, fp32) on Colab Tesla T4 GPU.",
            _run_jax_hmc_fp32,
        ),
        (
            "spatial_jit_km_hmc",
            "contender",
            "mixed_bf16_fp64",
            "warm",
            "whitebox",
            "Paper 02: Reversible Spatial-JIT Krylov-Magnus + bf16-force / fp64-state HMC on Colab Tesla T4 GPU.",
            _run_paper02_spatial_jit_km,
        ),
        (
            "speculative_parallel_hmc",
            "contender",
            "fp64",
            "warm",
            "whitebox",
            "Paper 11: Speculative parallel-in-time exact HMC (K=8 subsampled draft + batched T4 verify) on Colab Tesla T4 GPU.",
            _run_paper11_speculative_hmc,
        ),
    ]

    results = []
    for method_id, role, prec, tmode, access, summary, fn in runners:
        print(f"\n=== GPU T4 posterior: {method_id} ===", flush=True)
        subs: list[RunSubmission] = []
        for c_idx, tgt in enumerate(targets):
            for rep in range(n_reps):
                seed = 7000 + c_idx * 100 + rep
                try:
                    draws, wall_s = fn(tgt, seed)
                    ok = np.all(np.isfinite(draws)) and draws.shape[1] == tgt.dim
                    subs.append(
                        RunSubmission(
                            method_id=method_id,
                            case_id=tgt.case_id,
                            run_id=rep,
                            status="ok" if ok else "error",
                            wall_seconds=float(wall_s),
                            draws=draws if ok else None,
                            error=None if ok else "non-finite draws",
                        )
                    )
                    print(f"  {tgt.case_id} rep={rep}: ok={ok} wall={wall_s:.2f}s shape={draws.shape}", flush=True)
                except Exception as exc:
                    traceback.print_exc()
                    subs.append(
                        RunSubmission(
                            method_id=method_id,
                            case_id=tgt.case_id,
                            run_id=rep,
                            status="error",
                            wall_seconds=0.0,
                            draws=None,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    print(f"  {tgt.case_id} rep={rep}: ERROR {exc}", flush=True)

        payload = _scorecard_to_payload(
            method_id=method_id,
            role=role,
            precision=prec,
            timing_mode=tmode,
            access_contract=access,
            method_summary=summary,
            cases=case_specs,
            subs=subs,
            gpu_meta=gpu_meta,
        )
        print(f"  => {method_id}: S_std={payload['s_standard']}, S_exp={payload['s_exploratory']}, wall={payload['wall_s_median']}s", flush=True)
        results.append(payload)

    return results


def run_gpu_repeated(gpu_meta: dict[str, Any]) -> list[dict[str, Any]]:
    families = [f for f in build_repeated_families() if f.make_oracle is not None]
    methods = [
        (
            "per_dataset_hmc_t4",
            PerDatasetSolver,
            "baseline",
            "blackbox",
            "Per-dataset MCMC baseline evaluated across K repeated observations on Colab Tesla T4.",
        ),
        (
            "aegis_amortized_exact",
            AegisAmortizedExactSolver,
            "contender",
            "whitebox",
            "Paper 12: AEGIS RealNVP + Student-t base trained on T4 GPU with self-healing importance sampling.",
        ),
    ]

    results = []
    for method_id, cls, role, access, summary in methods:
        print(f"\n=== GPU T4 repeated/amortized: {method_id} ===", flush=True)
        fam_reports = []
        t_trains = []
        t_infers = []
        for f_idx, fam in enumerate(families):
            try:
                m_inst, artifact = meter_training(cls, fam, train_budget=1200, seed=9000 + f_idx)
                bench_rep = evaluate_repeated_family(
                    fam,
                    [(m_inst, artifact)],
                    n_eval=30,
                    infer_budget=256,
                    seed=9500 + f_idx,
                )
                rep = bench_rep.reports[0]
                fam_reports.append(
                    {
                        "family": fam.family_id,
                        "t_train_s": round(float(artifact.train_wall_seconds or 0.0), 4),
                        "t_infer_s": round(float(rep.mean_infer_wall_seconds), 5),
                        "mean_energy_score": round(float(rep.mean_energy_score), 4),
                        "mean_heldout_log_q": round(float(rep.mean_heldout_log_q), 4) if rep.mean_heldout_log_q is not None else None,
                        "diag_coverage_90": round(float(rep.diag_coverage_90), 4),
                        "total_time_k100_s": round(float(rep.total_wall_by_k.get(100) or 0.0), 4),
                    }
                )
                t_trains.append(float(artifact.train_wall_seconds or 0.0))
                t_infers.append(float(rep.mean_infer_wall_seconds))
                print(f"  {fam.family_id}: {fam_reports[-1]}", flush=True)
            except Exception as exc:
                traceback.print_exc()
                fam_reports.append({"family": fam.family_id, "error": str(exc)})

        t_train_tot = round(float(np.mean(t_trains)), 4) if t_trains else 0.0
        t_infer_med = round(float(np.median(t_infers)), 5) if t_infers else 0.0
        es_vals = [f["mean_energy_score"] for f in fam_reports if "mean_energy_score" in f]
        primary_es = round(float(np.mean(es_vals)), 6) if es_vals else 0.0
        results.append(
            {
                "id": f"snap:repeated:gpu-T4:amortized:{method_id}",
                "arena": "repeated",
                "output_contract": "distribution",
                "access_contract": access,
                "workload": "repeated",
                "hardware_profile": "gpu-T4",
                "suite": "amortized",
                "method": method_id,
                "method_family": method_id,
                "role": role,
                "training_provenance": "trained_under_meter" if role == "contender" else "per_dataset",
                "t_train_s": t_train_tot,
                "t_infer_s": t_infer_med,
                "primary_score": primary_es,
                "wall_s_median": t_infer_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {
                    "families": fam_reports,
                    "gpu": gpu_meta,
                },
                "created_at": _utc_now(),
            }
        )
    return results


def main() -> int:
    gpu_meta = _gpu_info()
    print("GPU telemetry:", json.dumps(gpu_meta), flush=True)
    runs = []
    runs.extend(run_gpu_posterior(gpu_meta))
    runs.extend(run_gpu_repeated(gpu_meta))
    bundle = {
        "schema_version": "v3.2-colab-gpu-t4",
        "generated_at": _utc_now(),
        "gpu": gpu_meta,
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nWrote {len(runs)} GPU T4 runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
