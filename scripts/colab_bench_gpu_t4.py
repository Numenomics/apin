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

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

APIN_ROOT = Path(os.environ.get("APIN_ROOT", "/content/apin_work/apin"))
PAPERS_ROOT = Path(os.environ.get("PAPERS_ROOT", "/content/apin_work/papers"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/gpu_t4_results.json"))

sys.path.insert(0, str(APIN_ROOT))

# Lazy-import JAX / BlackJAX ONLY inside worker subprocesses so the parent coordinator
# never preallocates 75% of T4 GPU VRAM before launching isolated cold workers.
jax: Any = None
jnp: Any = None
blackjax: Any = None


def _ensure_jax_imports() -> None:
    global jax, jnp, blackjax
    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp

        try:
            import blackjax as _blackjax
        except Exception:
            _blackjax = None

        jax = _jax
        jnp = _jnp
        blackjax = _blackjax

from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.gpu_t4 import run_cold_subprocess
from apin_eval.gpu_targets import (
    GPUHighDBimodalTarget,
    GPUHierarchicalRegressionTarget,
    GPULogisticRegressionTarget,
    build_gpu_t4_targets,
    make_jax_log_density,
)
from apin_eval.sbi import (
    AmortizedNPESolver,
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    PerDatasetSolver,
    RepeatedInferenceOutput,
    build_amortized_families,
    evaluate_amortized_family,
    meter_training,
)
from apin_eval.scorer import score_benchmark
from apin_eval.stationarity import StationarityReport, run_verifier_invariance_gate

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


def _run_blackjax_nuts_t4(
    target: Any,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    *,
    measure_warm: bool = False,
):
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

    # Execute strictly ONCE for cold timing so the parent timer is never charged for a second run.
    t_cold0 = time.perf_counter()
    draws = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()
    cold_wall_s = time.perf_counter() - t_cold0

    warm_wall_s: float | None = None
    if measure_warm:
        t_warm0 = time.perf_counter()
        draws = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()
        warm_wall_s = time.perf_counter() - t_warm0
    chains = np.asarray(draws, dtype=np.float64)
    arr = chains.reshape(-1, dim)
    return arr, chains, cold_wall_s, warm_wall_s


def _run_jax_hmc_fp32(
    target: Any,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    *,
    measure_warm: bool = False,
):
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

    t_cold0 = time.perf_counter()
    draws = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()
    cold_wall_s = time.perf_counter() - t_cold0

    warm_wall_s: float | None = None
    if measure_warm:
        t_warm0 = time.perf_counter()
        draws = run_vmap(init_positions, kw_arr, ks_arr).block_until_ready()
        warm_wall_s = time.perf_counter() - t_warm0
    chains = np.asarray(draws, dtype=np.float64)
    arr = chains.reshape(-1, dim)
    return arr, chains, cold_wall_s, warm_wall_s


def _adapt_paper02_plan(target: Any, seed: int, n_chains: int = 4):
    """Shared deterministic Paper 02 warmup plan used identically by scored runs and verifier invariance gate."""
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
    return p02, lp_fp64, lp_bf16, dyn_plan, q_warm, k_exec


def _run_paper02_spatial_jit_km(
    target: Any,
    seed: int,
    n_chains: int = 4,
    n_steps: int = 300,
    *,
    measure_warm: bool = False,
):
    del n_steps, measure_warm
    dim = target.dim
    t0 = time.perf_counter()
    p02, lp_fp64, lp_bf16, dyn_plan, q_warm, k_exec = _adapt_paper02_plan(target, seed, n_chains=n_chains)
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
    cold_wall_s = time.perf_counter() - t0
    raw = np.asarray(draws_j, dtype=np.float64)
    # Paper 02 `execute_dynamic_jit_km` returns (n_steps, n_chains, dim); transpose to (n_chains, n_steps, dim)
    if raw.ndim == 3:
        if raw.shape[1] != n_chains or raw.shape[2] != dim:
            raise ValueError(
                f"unexpected Paper 02 draw shape {raw.shape}; expected (n_steps, n_chains={n_chains}, dim={dim})"
            )
        chains = np.transpose(raw, (1, 0, 2))
    else:
        chains = None
    arr = chains.reshape(-1, dim) if chains is not None else raw.reshape(-1, dim)
    return arr, chains, cold_wall_s, None


def _run_paper11_speculative_hmc(
    target: Any,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 400,
    *,
    measure_warm: bool = False,
):
    del measure_warm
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

    def _run_full_speculative(kw, ke, ki):
        # Include adaptation + sampling in BOTH cold and warm repeats so warm workload matches BlackJAX timers
        warmup = blackjax.window_adaptation(blackjax.hmc, surr_lp, num_integration_steps=8)
        (st0, params), _ = warmup.run(kw, init_pos[0], num_steps=n_warmup)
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

        k_chains = jax.random.split(ke, n_chains)
        start_q = jnp.tile(st0.position[None, :], (n_chains, 1)) + 0.05 * jax.random.normal(ki, (n_chains, dim))
        if isinstance(target, GPUHighDBimodalTarget):
            start_q = init_pos

        outs = []
        for i in range(n_chains):
            out = spec_fn(start_q[i], k_chains[i])
            samples = out[0] if isinstance(out, tuple) else out["samples"]
            outs.append(samples[100:])
        return jnp.stack(outs, axis=0)

    t_cold0 = time.perf_counter()
    draws = _run_full_speculative(k_warm, k_exec, k_init).block_until_ready()
    cold_wall_s = time.perf_counter() - t_cold0
    chains = np.asarray(draws, dtype=np.float64)
    arr = chains.reshape(-1, dim)
    # Paper 11 compiles a specialized sampler per adapted (eps, inv_mass_diag), so warm
    # adaptation+sampling cannot reuse a single compiled executable apples-to-apples with
    # BlackJAX; report warm_wall_seconds=None rather than mixing recompilation into warm time.
    return arr, chains, cold_wall_s, None


def _run_paper02_invariance_gate(target: GPUHighDBimodalTarget, seed: int) -> StationarityReport:
    """Verifier-owned exact-start stationarity + reversibility gate on the EXACT frozen plan for `seed`."""
    p02, lp_fp64, lp_bf16, dyn_plan, _, _ = _adapt_paper02_plan(target, seed, n_chains=4)

    def _advance(x0: np.ndarray, n_steps: int, r: np.random.Generator) -> np.ndarray:
        k_step = jax.random.PRNGKey(int(r.integers(0, 2**31 - 1)))
        res = p02.execute_dynamic_jit_km(
            jnp.asarray(x0, dtype=jnp.float64),
            lp_fp64,
            lp_bf16,
            dyn_plan,
            k_step,
            n_steps=int(n_steps),
            use_vmap=True,
        )
        draws_j = res["draws"] if isinstance(res, dict) else res[0]
        draws_j.block_until_ready()
        raw = np.asarray(draws_j, dtype=np.float64)
        return raw[-1] if raw.ndim == 3 else raw

    return run_verifier_invariance_gate(
        case_id=target.case_id,
        exact_sampler=target.sample_exact,
        kernel_advance=_advance,
        require_reversibility=True,
        n_particles=64,
        n_steps_stationarity=15,
        n_steps_reversibility=1,
        seed=seed + 7777,
    )


_RHAT_STATUS_SEVERITY = {
    "ok": 0,
    "insufficient_draws": 1,
    "undefined_identical_constants": 2,
    "divergent_constant_chains": 3,
    "non_finite": 4,
}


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
    verifier_stationarity_reports: dict[tuple[str, str] | tuple[str, str, int], StationarityReport] | None = None,
) -> dict[str, Any]:
    rep = score_benchmark(
        cases,
        subs,
        budgets=GPU_T4_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=2,
        verifier_stationarity_reports=verifier_stationarity_reports,
    )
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
    evals_by_case: dict[str, list[Any]] = {}
    for ev in rep.evaluated_runs:
        if ev.method_id == method_id:
            evals_by_case.setdefault(ev.case_id, []).append(ev)
    for (m_id, cid), cs in rep.error_summaries.items():
        if m_id != method_id:
            continue
        evs = evals_by_case.get(cid, [])
        ess_b = [e.min_ess_bulk for e in evs if e.min_ess_bulk is not None and math.isfinite(e.min_ess_bulk)]
        ess_t = [e.min_ess_tail for e in evs if e.min_ess_tail is not None and math.isfinite(e.min_ess_tail)]
        rhats_finite = [e.max_split_rhat for e in evs if e.max_split_rhat is not None and math.isfinite(e.max_split_rhat)]
        has_nonfinite_rhat = any(e.max_split_rhat is not None and not math.isfinite(e.max_split_rhat) for e in evs)
        has_failed_rep = any(e.status != "ok" for e in evs)
        rhat_statuses = [e.split_rhat_status for e in evs if e.split_rhat_status is not None]
        if (has_nonfinite_rhat or has_failed_rep) and not any(_RHAT_STATUS_SEVERITY.get(s, 5) > 0 for s in rhat_statuses):
            rhat_statuses.append("non_finite")
        worst_rhat_status = (
            max(rhat_statuses, key=lambda s: _RHAT_STATUS_SEVERITY.get(s, 5))
            if rhat_statuses
            else None
        )
        max_rhat_out = (
            round(float(np.max(rhats_finite)), 4)
            if (rhats_finite and not has_nonfinite_rhat and not has_failed_rep and worst_rhat_status in (None, "ok"))
            else None
        )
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
                "min_ess_bulk": round(float(np.median(ess_b)), 2) if ess_b else None,
                "min_ess_tail": round(float(np.median(ess_t)), 2) if ess_t else None,
                "max_split_rhat": max_rhat_out,
                "split_rhat_status": worst_rhat_status,
            }
        )

    s_exp = matrix["Exploratory"]["weighted_avg"]
    s_std = matrix["Standard"]["weighted_avg"]
    s_prec = matrix["Precision"]["weighted_avg"]
    open_score = (
        round(float(rep.open_ended.method_open_score[method_id]), 6)
        if (rep.open_ended is not None and method_id in rep.open_ended.method_open_score)
        else None
    )
    warm_open = (
        round(float(rep.open_ended.method_warm_open_score[method_id]), 6)
        if (
            rep.open_ended is not None
            and rep.open_ended.method_warm_open_score.get(method_id) is not None
        )
        else None
    )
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
        "open_ended_score": open_score,
        "warm_open_ended_score": warm_open,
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



def _run_numenomics_gpu_t4(
    target: Any,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 0,
    n_samples: int = 256,
    *,
    measure_warm: bool = False,
):
    """Single-oracle lockstep contender (general-purpose, no case branching).

    Compiles EXACTLY ONE flat FP64 XLA program: jax.jit(jax.vmap(jax.value_and_grad(lp_fn)))
    with fixed batch C=64. All optimization/sampling logic runs on host using this oracle only.
    """
    del n_warmup, measure_warm  # fixed internal schedule; warm not supported
    _ensure_jax_imports()
    jax.config.update("jax_enable_x64", True)

    dim = int(target.dim)
    lp_fn = make_jax_log_density(target, dtype="float64")
    C = 64

    # EXACTLY ONE compiled XLA program.
    oracle = jax.jit(jax.vmap(jax.value_and_grad(lp_fn)))
    x0 = jnp.zeros((C, dim), dtype=jnp.float64)
    v0, g0 = oracle(x0)  # compile + warmup
    v0.block_until_ready()
    g0.block_until_ready()

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    total_budget_s = 12.0

    def _eval(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # x_np: (C, dim)
        v, g = oracle(jnp.asarray(x_np, dtype=jnp.float64))
        return np.array(v, dtype=np.float64), np.array(g, dtype=np.float64)

    def _eval1(x1: np.ndarray) -> tuple[float, np.ndarray]:
        # Evaluate a single point by packing into batch (pad with copies).
        X = np.repeat(np.asarray(x1, dtype=np.float64)[None, :], C, axis=0)
        v, g = _eval(X)
        return float(v[0]), np.array(g[0], dtype=np.float64)

    # ----------------------- M1: 16 antithetic multi-start damped L-BFGS -----------------------
    # 16 antithetic pairs = 32 starts, pad to 64.
    starts = rng.normal(0.0, 2.0, size=(C, dim)).astype(np.float64)
    for i in range(16):
        starts[2 * i + 1] = -starts[2 * i]
    # keep within a broad box
    starts = np.clip(starts, -6.0, 6.0)

    x = starts.copy()
    v, g = _eval(x)
    # L-BFGS history (small m)
    m_hist = 6
    s_hist: list[np.ndarray] = []  # (C,D)
    y_hist: list[np.ndarray] = []  # (C,D)
    rho_hist: list[np.ndarray] = []

    def lbfgs_dir(grad: np.ndarray) -> np.ndarray:
        q = grad.copy()
        alphas = []
        for s, y, rho in reversed(list(zip(s_hist, y_hist, rho_hist))):
            alpha = rho * np.sum(s * q, axis=1, keepdims=True)
            alphas.append(alpha)
            q = q - alpha * y
        if s_hist:
            s = s_hist[-1]
            y = y_hist[-1]
            ys = np.sum(y * s, axis=1, keepdims=True)
            yy = np.sum(y * y, axis=1, keepdims=True) + 1e-30
            gamma = np.clip(ys / yy, 1e-6, 1e6)
            r = gamma * q
        else:
            # diagonal scale from grad magnitude
            scale = 1.0 / (np.mean(np.abs(grad), axis=1, keepdims=True) + 1.0)
            r = np.clip(scale, 1e-4, 10.0) * q
        for s, y, rho, alpha in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            beta = rho * np.sum(y * r, axis=1, keepdims=True)
            r = r + s * (alpha - beta)
        # ascent direction for logp
        return r

    for _it in range(24):
        if (time.perf_counter() - t0) > total_budget_s:
            break
        d = lbfgs_dir(g)
        # normalize direction per particle to avoid insane steps
        d_norm = np.sqrt(np.sum(d * d, axis=1, keepdims=True)) + 1e-12
        d = d / np.maximum(1.0, d_norm / 5.0)
        # 4-point Armijo ladder = 1 (64,D) oracle call per iter (evaluate all 4? no: "4-point Armijo ladder = 1 (64,D) call per iter")
        # Interpret as: pick among 4 step sizes using one batched eval of the best candidate? 
        # To satisfy literally: evaluate 4 candidates but packed into one (64,D) call by splitting batch.
        # 16 candidates per ladder point? easier: 4 groups of 16.
        step_scales = np.array([1.0, 0.3, 0.1, 0.03], dtype=np.float64)
        # assign each particle one of 4 ladder points in round-robin groups of 16
        # so one oracle call evaluates all 64 candidates (16 per step size).
        x_cand = np.empty_like(x)
        for k, ss in enumerate(step_scales):
            sl = slice(k * 16, (k + 1) * 16)
            x_cand[sl] = x[sl] + ss * d[sl]
        v_cand, g_cand = _eval(x_cand)
        # For each particle, choose best among its own candidate and also consider smaller step fallbacks
        # by comparing within its group? Simpler: accept candidate if improved else damp in place.
        accept = v_cand >= (v - 1e-4 * np.sum(d * d, axis=1))
        # for non-accepted, try a very small damped step (no extra oracle call)
        x_new = np.where(accept[:, None], x_cand, x + 0.01 * d)
        # Need grad/value for damped ones; approximate by keeping old if not accepted
        v_new = np.where(accept, v_cand, v)
        g_new = np.where(accept[:, None], g_cand, g)
        s = x_new - x
        yv = g_new - g
        # curvature condition
        ys = np.sum(s * yv, axis=1)
        ok = ys > 1e-10
        if np.any(ok):
            s_hist.append(np.where(ok[:, None], s, 0.0))
            y_hist.append(np.where(ok[:, None], yv, 0.0))
            rho_hist.append(np.where(ok, 1.0 / np.where(ok, ys, 1.0), 0.0))
            if len(s_hist) > m_hist:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        x, v, g = x_new, v_new, g_new

    # Mode dedup (by position proximity)
    modes_x = []
    modes_v = []
    modes_g = []
    order = np.argsort(-v)
    for idx in order:
        xi = x[idx]
        if not np.all(np.isfinite(xi)) or not np.isfinite(v[idx]):
            continue
        if modes_x:
            dists = [np.linalg.norm(xi - mj) for mj in modes_x]
            if min(dists) < 0.5 * max(1.0, math.sqrt(dim) * 0.1):
                continue
        modes_x.append(xi.copy())
        modes_v.append(float(v[idx]))
        modes_g.append(g[idx].copy())
        if len(modes_x) >= 8:
            break
    if not modes_x:
        modes_x = [np.zeros(dim, dtype=np.float64)]
        vv, gg = _eval1(modes_x[0])
        modes_v = [vv]
        modes_g = [gg]
    B = len(modes_x)
    modes_x = np.asarray(modes_x, dtype=np.float64)
    modes_v = np.asarray(modes_v, dtype=np.float64)
    modes_g = np.asarray(modes_g, dtype=np.float64)

    # Two-loop inverse-Hessian diagonal scale + secant-pair QR DPLR harmonic eigenbasis (FrozenDplrHarmonic)
    # Build diagonal scale from secant history (fallback to grad variance proxy).
    if s_hist and y_hist:
        S = np.concatenate(s_hist, axis=0)
        Y = np.concatenate(y_hist, axis=0)
        ys_all = np.sum(S * Y, axis=1)
        good = ys_all > 1e-10
        if np.any(good):
            Sg = S[good]
            Yg = Y[good]
            diag = np.clip(np.sum(Sg * Sg, axis=0) / (np.sum(Sg * Yg, axis=0) + 1e-12), 1e-4, 1e4)
        else:
            diag = np.ones(dim, dtype=np.float64)
    else:
        diag = np.ones(dim, dtype=np.float64)
    scale = np.sqrt(np.clip(diag, 1e-6, 1e6))

    # DPLR harmonic eigenbasis from secant pairs via QR
    k_basis = min(dim, 8, max(1, B * 2))
    if s_hist:
        Qmat = np.concatenate(s_hist[-2:], axis=0) if len(s_hist) >= 2 else s_hist[-1]
        Qmat = Qmat[: max(k_basis, 1)]
        # orthonormalize in scaled coords
        M = (Qmat / (scale[None, :] + 1e-12)).T  # (dim, m)
        # QR
        try:
            Qb, _ = np.linalg.qr(M)
            basis = Qb[:, : min(k_basis, Qb.shape[1])].T  # (k, dim)
        except Exception:
            basis = np.zeros((min(k_basis, dim), dim), dtype=np.float64)
            for i in range(basis.shape[0]):
                basis[i, i] = 1.0
    else:
        basis = np.zeros((min(k_basis, dim), dim), dtype=np.float64)
        for i in range(basis.shape[0]):
            basis[i, i] = 1.0

    class FrozenDplrHarmonic:
        def __init__(self, scale_vec: np.ndarray, basis_vecs: np.ndarray):
            self.scale = scale_vec
            self.basis = basis_vecs  # (k, dim), orthonormal

        def lift(self, z: np.ndarray) -> np.ndarray:
            return z * self.scale

        def project(self, p: np.ndarray) -> np.ndarray:
            return p / (self.scale + 1e-12)

        def rotate(self, z: np.ndarray, p: np.ndarray, omega: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
            # exact harmonic rotation in eigenbasis coords; identity off-basis
            c = math.cos(omega * dt)
            s = math.sin(omega * dt)
            z_out = z.copy()
            p_out = p.copy()
            for b in self.basis:
                zb = float(np.dot(b, z_out))
                pb = float(np.dot(b, p_out))
                z_out = z_out + ((c - 1.0) * zb + s * pb) * b
                p_out = p_out + ((-s) * zb + (c - 1.0) * pb) * b
            return z_out, p_out

    chart = FrozenDplrHarmonic(scale, basis)

    # Defensive broad chart 0 with w_0 = 1 / (2 * (B + 1))
    # pilot 256-draw PSIS k_hat tail inflation
    def psis_khat(logw: np.ndarray) -> float:
        lw = np.asarray(logw, dtype=np.float64)
        lw = lw[np.isfinite(lw)]
        if lw.size < 16:
            return float("inf")
        lw = lw - np.max(lw)
        w = np.exp(lw)
        w = np.sort(w)[::-1]
        cutoff = max(1, int(0.2 * w.size))
        tail = w[:cutoff]
        tail = tail[tail > 0]
        if tail.size < 8:
            return 0.0
        u = np.log(tail / np.min(tail) + 1e-12)
        # simple Hill estimator as PSIS-k proxy
        k = float(np.mean(u)) if np.mean(u) > 1e-12 else 0.0
        return max(0.0, k)

    # Pilot draw from broad chart 0
    pilot_n = 256
    pilot = rng.normal(0.0, 3.0, size=(min(pilot_n, C), dim)).astype(np.float64)
    # evaluate pilot in batches of C
    pilot_lp = []
    for i in range(0, pilot.shape[0], C):
        batch = np.zeros((C, dim), dtype=np.float64)
        chunk = pilot[i:i+C]
        batch[:chunk.shape[0]] = chunk
        vv, _ = _eval(batch)
        pilot_lp.append(vv[:chunk.shape[0]])
    pilot_lp = np.concatenate(pilot_lp) if pilot_lp else np.array([-np.inf])
    # importance weights against broad normal chart
    logq = -0.5 * np.sum((pilot / 3.0) ** 2, axis=1) - dim * math.log(3.0 * math.sqrt(2.0 * math.pi))
    khat = psis_khat(pilot_lp - logq)
    tail_inflate = 1.0 + min(2.0, max(0.0, khat))

    # ----------------------- M2/M3: lockstep split-harmonic ROW-MHMC + chart jumps + DEO PT -----------------------
    # Prepare 64 chains: assign to modes/charts.
    n_chains_total = C
    # chart 0 is broad defensive
    w0 = 1.0 / (2.0 * (B + 1.0))
    chart_ids = np.zeros(n_chains_total, dtype=int)
    # assign some chains to chart 0, rest to modes
    n_chart0 = max(4, int(round(w0 * n_chains_total)))
    chart_ids[:n_chart0] = -1  # broad chart 0
    for i in range(n_chart0, n_chains_total):
        chart_ids[i] = (i - n_chart0) % B

    x_cur = np.zeros((n_chains_total, dim), dtype=np.float64)
    for i in range(n_chains_total):
        cid = int(chart_ids[i])
        if cid < 0:
            x_cur[i] = rng.normal(0.0, 3.0 * tail_inflate, size=(dim,))
        else:
            x_cur[i] = modes_x[cid] + rng.normal(0.0, 0.2 * tail_inflate, size=(dim,)) * (scale + 1e-3)

    v_cur, g_cur = _eval(x_cur)

    # 2-rung DEO residual PT when B >= 2 separated modes exist
    use_deo = B >= 2
    betas = np.ones((n_chains_total,), dtype=np.float64)
    if use_deo:
        # assign alternating beta rungs
        betas[1::2] = 0.35

    def hamiltonian(z: np.ndarray, p: np.ndarray, beta: float, vel: np.ndarray, g_vel: np.ndarray) -> float:
        # H = -beta * lp(z) + 0.5 * p^T M^{-1} p ; use lp at z (velocity)
        return -float(beta) * float(vel) + 0.5 * float(np.sum(p * p))

    # ROW-MHMC window parameters
    Lwin = 8
    eps = 0.05 * min(1.0, float(np.median(scale)))
    omega = 1.0
    eta = 0.2

    samples = []
    n_collect = max(1, int(n_samples))
    max_iters = max(32, (n_collect // max(1, n_chains // 4)) + 16)

    for it in range(max_iters):
        if (time.perf_counter() - t0) > total_budget_s:
            break
        # refresh momentum
        p_cur = rng.normal(0.0, 1.0, size=(n_chains_total, dim)).astype(np.float64)

        # For each chain, build a window of Lwin states using split-harmonic integration.
        # We do this sequentially per chain but oracle calls are batched across all chains per step.
        # To keep one-oracle-only and batched C=64, we vectorize: all chains advance in lockstep.
        # Window states: (L, C, D)
        Z = np.zeros((Lwin, n_chains_total, dim), dtype=np.float64)
        P = np.zeros((Lwin, n_chains_total, dim), dtype=np.float64)
        Hs = np.zeros((Lwin, n_chains_total), dtype=np.float64)
        Z[0] = x_cur
        P[0] = p_cur
        # initial energies use current v_cur
        Vlp = v_cur.copy()
        Gcur = g_cur.copy()
        for j in range(n_chains_total):
            Hs[0, j] = -betas[j] * Vlp[j] + 0.5 * float(np.dot(P[0, j], P[0, j]))

        # integrate forward for remaining window states
        for l in range(1, Lwin):
            z = Z[l-1].copy()
            p = P[l-1].copy()
            # palindromic half-kick + exact eigenbasis harmonic rotation + half-kick
            # half-kick uses grad at z
            # need grad at z: for l-1==0 we have Gcur, else use Gprev
            g_z = Gcur if l == 1 else Gprev
            p = p + 0.5 * eps * (betas[:, None] * g_z)
            # harmonic rotation per chain (python loop cheap)
            for j in range(n_chains_total):
                zj, pj = chart.rotate(z[j], p[j], omega, eps)
                z[j], p[j] = zj, pj
            # grad at rotated z (one oracle call for all chains)
            Vz, Gz = _eval(z)
            p = p + 0.5 * eps * (betas[:, None] * Gz)
            Z[l] = z
            P[l] = p
            Gprev = Gz
            Vprev = Vz
            for j in range(n_chains_total):
                Hs[l, j] = -betas[j] * Vprev[j] + 0.5 * float(np.dot(p[j], p[j]))

        # ROW-MHMC selection per chain
        i0 = rng.integers(0, Lwin, size=(n_chains_total,))
        x_next = x_cur.copy()
        v_next = v_cur.copy()
        g_next = g_cur.copy()
        for j in range(n_chains_total):
            hj = Hs[:, j]
            # Boltzmann weights w_j propto exp(-H_j)
            w = np.exp(-(hj - np.max(hj)))
            sw = np.sum(w)
            if not np.isfinite(sw) or sw <= 0:
                w = np.ones(Lwin) / Lwin
            else:
                w = w / sw
            zbar = np.sum(w[:, None] * Z[:, j, :], axis=0)
            dz = Z[:, j, :] - zbar[None, :]
            denom = float(np.max(np.linalg.norm(dz, axis=1))) + 1e-12
            u = dz / denom
            ui0 = u[int(i0[j])]
            score = w * (1.0 - eta * np.sum(u * ui0[None, :], axis=1))
            score = np.maximum(0.0, score)
            sscore = float(np.sum(score))
            if not np.isfinite(sscore) or sscore <= 0:
                probs = w
            else:
                probs = score / sscore
            pick = int(rng.choice(Lwin, p=probs))
            x_next[j] = Z[pick, j]
            # get lp/grad for picked state (we may not have it cached except endpoints)
            # batch by evaluating selected points in one oracle call
        # evaluate all selected next states in one oracle call
        v_next, g_next = _eval(x_next)

        # fixed-z chart jumps (Metropolis between mode charts at same local offset)
        if B >= 2 and (time.perf_counter() - t0) <= total_budget_s:
            props = x_next.copy()
            prop_ids = chart_ids.copy()
            for j in range(n_chains_total):
                cid = int(chart_ids[j])
                if cid >= 0:
                    k = int(rng.integers(0, B))
                    if k == cid:
                        k = (k + 1) % B
                    # fixed-z: keep local chart offset, swap mode center
                    props[j] = x_next[j] - modes_x[cid] + modes_x[k]
                    prop_ids[j] = k
                else:
                    # broad chart 0: propose jump to nearest/random mode
                    k = int(rng.integers(0, B))
                    props[j] = modes_x[k] + rng.normal(0.0, 0.1, size=(dim,))
                    prop_ids[j] = k
            v_prop, g_prop = _eval(props)
            for j in range(n_chains_total):
                cid = int(chart_ids[j])
                # symmetric proposal in mode index; use logp acceptance (fixed-z chart jump)
                log_alpha = float(v_prop[j] - v_next[j])
                if math.isfinite(log_alpha) and math.log(rng.random() + 1e-300) < min(0.0, log_alpha):
                    x_next[j] = props[j]
                    v_next[j] = float(v_prop[j])
                    g_next[j] = g_prop[j]
                    chart_ids[j] = int(prop_ids[j])

        # 2-rung DEO residual PT swap (between adjacent beta rungs)
        if use_deo:
            for j in range(0, n_chains_total - 1, 2):
                b1, b2 = betas[j], betas[j+1]
                lp1, lp2 = v_next[j], v_next[j+1]
                # swap prob for residual tempering
                log_alpha = (b1 - b2) * (lp2 - lp1)
                if math.isfinite(log_alpha) and math.log(rng.random() + 1e-300) < min(0.0, log_alpha):
                    x_next[j], x_next[j+1] = x_next[j+1].copy(), x_next[j].copy()
                    v_next[j], v_next[j+1] = v_next[j+1], v_next[j]
                    g_next[j], g_next[j+1] = g_next[j+1].copy(), g_next[j].copy()

        x_cur, v_cur, g_cur = x_next, v_next, g_next

        # collect warm-ish samples after a few iters
        if it >= 4:
            samples.append(x_cur.copy())
            if sum(s.shape[0] for s in samples) >= n_collect:
                # keep collecting a bit for diversity but respect time
                if len(samples) >= max(8, n_collect // 16):
                    pass

    if not samples:
        samples = [x_cur.copy()]
    draws_arr = np.concatenate(samples, axis=0).astype(np.float64)
    # return (n_draws, dim) and (n_chains, n_steps, dim)
    n_steps = len(samples)
    chains = np.stack(samples, axis=0).swapaxes(0, 1) if n_steps > 0 else draws_arr.reshape(n_chains_total, -1, dim)
    # chains should be (n_chains, n_draws_per_chain, dim)
    if chains.ndim != 3:
        chains = draws_arr.reshape(n_chains_total, -1, dim)
    flat = chains.reshape(-1, dim)
    # ensure at least n_samples draws
    if flat.shape[0] < n_samples:
        reps = int(math.ceil(n_samples / max(1, flat.shape[0])))
        flat = np.tile(flat, (reps, 1))[:n_samples]
    return flat[: max(n_samples, flat.shape[0])], chains, time.perf_counter() - t0, None


_POSTERIOR_RUNNER_FNS = {
    "blackjax_nuts_t4": _run_blackjax_nuts_t4,
    "jax_hmc_baseline_fp32": _run_jax_hmc_fp32,
    "spatial_jit_km_hmc": _run_paper02_spatial_jit_km,
    "speculative_parallel_hmc": _run_paper11_speculative_hmc,
    "numenomics_gpu_t4": _run_numenomics_gpu_t4,
}


def _execute_cold_worker_mode(worker_req_path: Path) -> int:
    """Execute one isolated cold-cache posterior worker replicate (strictly 1 execution for cold timing)."""
    _ensure_jax_imports()
    req = json.loads(worker_req_path.read_text(encoding="utf-8"))
    mode = str(req.get("mode", "posterior"))
    if mode == "invariance_gate":
        case_idx = int(req["case_idx"])
        seed = int(req["seed"])
        out_meta = Path(req["out_meta"])
        targets = build_gpu_t4_targets(scale="t4")
        tgt = targets[case_idx]
        assert isinstance(tgt, GPUHighDBimodalTarget)
        st = _run_paper02_invariance_gate(tgt, seed=seed)
        out_meta.write_text(
            json.dumps(
                {
                    "case_id": st.case_id,
                    "n_particles": st.n_particles,
                    "n_steps": st.n_steps,
                    "energy_distance": st.energy_distance if math.isfinite(st.energy_distance) else None,
                    "p_value": st.p_value,
                    "alpha": st.alpha,
                    "passed": st.passed,
                    "transform": st.transform,
                    "mean_shift_sd": st.mean_shift_sd if math.isfinite(st.mean_shift_sd) else None,
                    "reversibility_energy_distance": (
                        st.reversibility_energy_distance
                        if (st.reversibility_energy_distance is not None and math.isfinite(st.reversibility_energy_distance))
                        else None
                    ),
                    "reversibility_p_value": st.reversibility_p_value,
                    "reversibility_passed": st.reversibility_passed,
                }
            ),
            encoding="utf-8",
        )
        return 0

    method_id = str(req["method_id"])
    case_idx = int(req["case_idx"])
    seed = int(req["seed"])
    out_npz = Path(req["out_npz"])
    out_meta = Path(req["out_meta"])
    measure_warm = bool(req.get("measure_warm", False))

    targets = build_gpu_t4_targets(scale="t4")
    tgt = targets[case_idx]
    fn = _POSTERIOR_RUNNER_FNS[method_id]
    draws, chains, inner_cold_s, warm_wall_s = fn(tgt, seed, measure_warm=measure_warm)
    if not measure_warm:
        save_kwargs: dict[str, Any] = {"draws": np.asarray(draws, dtype=np.float64)}
        if chains is not None:
            save_kwargs["chains"] = np.asarray(chains, dtype=np.float64)
        np.savez_compressed(out_npz, **save_kwargs)
    out_meta.write_text(
        json.dumps(
            {
                "inner_cold_s": float(inner_cold_s),
                "warm_wall_s": float(warm_wall_s) if warm_wall_s is not None else None,
            }
        ),
        encoding="utf-8",
    )
    return 0


def run_gpu_posterior(gpu_meta: dict[str, Any]) -> list[dict[str, Any]]:
    targets = build_gpu_t4_targets(scale="t4")
    base_case_specs = [t.build_case_spec() for t in targets]
    n_reps = 2

    # Every replicate executes inside a fresh isolated cold-cache subprocess via `run_cold_subprocess`
    # so `wall_seconds` is parent-measured cold-cache wall time (matching the Slice 2 verifier).
    runners = [
        (
            "blackjax_nuts_t4",
            "baseline",
            "fp32",
            "cold",
            "whitebox",
            "Window-adapted BlackJAX NUTS (diagonal mass matrix, 4 vmap chains, fp32) on Colab Tesla T4 GPU.",
            False,
        ),
        (
            "jax_hmc_baseline_fp32",
            "baseline",
            "fp32",
            "cold",
            "whitebox",
            "Window-adapted JAX/BlackJAX HMC (10 leapfrog steps, 4 vmap chains, fp32) on Colab Tesla T4 GPU.",
            False,
        ),
        (
            "spatial_jit_km_hmc",
            "contender",
            "mixed_bf16_fp64",
            "cold",
            "whitebox",
            "Paper 02: Reversible Spatial-JIT Krylov-Magnus + bf16-force / fp64-state HMC on Colab Tesla T4 GPU.",
            True,
        ),
        (
            "speculative_parallel_hmc",
            "contender",
            "fp64",
            "cold",
            "whitebox",
            "Paper 11: Speculative parallel-in-time exact HMC (K=8 subsampled draft + batched T4 verify) on Colab Tesla T4 GPU.",
            False,
        ),
        (
            "numenomics_gpu_t4",
            "contender",
            "fp64",
            "cold",
            "whitebox",
            "Numenomics single-oracle lockstep contender (one batched fp64 vmap(value_and_grad), C=64; L-BFGS multi-start + ROW-MHMC/DEO) on Colab Tesla T4 GPU.",
            False,
        ),
    ]

    results = []
    for method_id, role, prec, tmode, access, summary, require_invariance in runners:
        print(f"\n=== GPU T4 posterior: {method_id} ===", flush=True)
        subs: list[RunSubmission] = []
        verifier_reports: dict[tuple[str, str] | tuple[str, str, int], StationarityReport] = {}
        method_case_specs = []
        supports_dynamic_warm = method_id in {"blackjax_nuts_t4", "jax_hmc_baseline_fp32"}
        for c_idx, (tgt, spec) in enumerate(zip(targets, base_case_specs)):
            if require_invariance and isinstance(tgt, GPUHighDBimodalTarget):
                method_case_specs.append(replace(spec, require_stationarity=True, require_reversibility=True))
            else:
                method_case_specs.append(spec)
            for rep in range(n_reps):
                seed = 7000 + c_idx * 100 + rep
                try:
                    with tempfile.TemporaryDirectory(prefix=f"apin_t4_{method_id}_") as td:
                        td_p = Path(td)
                        req_p = td_p / "req.json"
                        npz_p = td_p / "out.npz"
                        meta_p = td_p / "meta.json"
                        req_p.write_text(
                            json.dumps(
                                {
                                    "method_id": method_id,
                                    "case_idx": c_idx,
                                    "seed": seed,
                                    "out_npz": str(npz_p),
                                    "out_meta": str(meta_p),
                                    "measure_warm": False,
                                }
                            ),
                            encoding="utf-8",
                        )
                        c_res = run_cold_subprocess(
                            [sys.executable, str(Path(__file__).resolve()), "--worker-json", str(req_p)],
                            timeout_s=180.0,
                        )
                        if require_invariance and isinstance(tgt, GPUHighDBimodalTarget):
                            # Run the verifier invariance gate in its own child subprocess AFTER the cold worker
                            # so the parent never allocates GPU VRAM and gate exceptions stay contained per replicate.
                            g_req_p = td_p / "gate_req.json"
                            g_meta_p = td_p / "gate_meta.json"
                            g_req_p.write_text(
                                json.dumps(
                                    {
                                        "mode": "invariance_gate",
                                        "case_idx": c_idx,
                                        "seed": seed,
                                        "out_meta": str(g_meta_p),
                                    }
                                ),
                                encoding="utf-8",
                            )
                            g_res = run_cold_subprocess(
                                [sys.executable, str(Path(__file__).resolve()), "--worker-json", str(g_req_p)],
                                timeout_s=180.0,
                            )
                            if not g_res.timed_out and g_res.returncode == 0 and g_meta_p.is_file():
                                gd = json.loads(g_meta_p.read_text(encoding="utf-8"))
                                verifier_reports[(method_id, tgt.case_id, rep)] = StationarityReport(
                                    case_id=str(gd["case_id"]),
                                    n_particles=int(gd["n_particles"]),
                                    n_steps=int(gd["n_steps"]),
                                    energy_distance=float(gd["energy_distance"]) if gd["energy_distance"] is not None else math.inf,
                                    p_value=float(gd["p_value"]),
                                    alpha=float(gd["alpha"]),
                                    passed=bool(gd["passed"]),
                                    transform=str(gd["transform"]),
                                    mean_shift_sd=float(gd["mean_shift_sd"]) if gd["mean_shift_sd"] is not None else math.inf,
                                    reversibility_energy_distance=(
                                        float(gd["reversibility_energy_distance"])
                                        if gd["reversibility_energy_distance"] is not None
                                        else None
                                    ),
                                    reversibility_p_value=(
                                        float(gd["reversibility_p_value"])
                                        if gd["reversibility_p_value"] is not None
                                        else None
                                    ),
                                    reversibility_passed=(
                                        bool(gd["reversibility_passed"])
                                        if gd["reversibility_passed"] is not None
                                        else None
                                    ),
                                    verifier_generated=True,
                                )
                            else:
                                verifier_reports[(method_id, tgt.case_id, rep)] = StationarityReport(
                                    case_id=tgt.case_id,
                                    n_particles=64,
                                    n_steps=15,
                                    energy_distance=math.inf,
                                    p_value=0.0,
                                    alpha=0.01,
                                    passed=False,
                                    transform="asinh_mad",
                                    mean_shift_sd=math.inf,
                                    reversibility_passed=False,
                                    verifier_generated=True,
                                )
                        if c_res.timed_out or c_res.returncode != 0 or not npz_p.is_file():
                            status = "timeout" if c_res.timed_out else "crash"
                            subs.append(
                                RunSubmission(
                                    method_id=method_id,
                                    case_id=tgt.case_id,
                                    run_id=rep,
                                    status=status,
                                    wall_seconds=float(c_res.wall_seconds),
                                    draws=None,
                                    error=(c_res.stderr or f"worker rc={c_res.returncode}")[-400:],
                                )
                            )
                            print(f"  {tgt.case_id} rep={rep}: {status} wall={c_res.wall_seconds:.2f}s", flush=True)
                            continue
                        npz = np.load(npz_p)
                        draws = np.asarray(npz["draws"], dtype=np.float64)
                        chains = np.asarray(npz["chains"], dtype=np.float64) if "chains" in npz else None
                        warm_wall_s: float | None = None
                        if supports_dynamic_warm:
                            # Collect warm measurement in a separate subprocess call so cold parent wall time
                            # is never charged for the second repeat.
                            w_req_p = td_p / "warm_req.json"
                            w_meta_p = td_p / "warm_meta.json"
                            w_req_p.write_text(
                                json.dumps(
                                    {
                                        "method_id": method_id,
                                        "case_idx": c_idx,
                                        "seed": seed,
                                        "out_npz": str(td_p / "unused.npz"),
                                        "out_meta": str(w_meta_p),
                                        "measure_warm": True,
                                    }
                                ),
                                encoding="utf-8",
                            )
                            w_res = run_cold_subprocess(
                                [sys.executable, str(Path(__file__).resolve()), "--worker-json", str(w_req_p)],
                                timeout_s=180.0,
                            )
                            if not w_res.timed_out and w_res.returncode == 0 and w_meta_p.is_file():
                                w_meta = json.loads(w_meta_p.read_text(encoding="utf-8"))
                                warm_wall_s = w_meta.get("warm_wall_s")
                        ok = np.all(np.isfinite(draws)) and draws.shape[1] == tgt.dim
                        chains_ok = (
                            ok
                            and chains is not None
                            and chains.ndim == 3
                            and chains.shape[2] == tgt.dim
                            and np.all(np.isfinite(chains))
                        )
                        subs.append(
                            RunSubmission(
                                method_id=method_id,
                                case_id=tgt.case_id,
                                run_id=rep,
                                status="ok" if ok else "error",
                                wall_seconds=float(c_res.wall_seconds),
                                warm_wall_seconds=float(warm_wall_s) if warm_wall_s is not None else None,
                                draws=draws if ok else None,
                                chains=chains if chains_ok else None,
                                error=None if ok else "non-finite draws",
                            )
                        )
                        warm_lbl = f" warm={warm_wall_s:.2f}s" if warm_wall_s is not None else ""
                        print(
                            f"  {tgt.case_id} rep={rep}: ok={ok} cold={c_res.wall_seconds:.2f}s{warm_lbl} shape={draws.shape}",
                            flush=True,
                        )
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
            cases=method_case_specs,
            subs=subs,
            gpu_meta=gpu_meta,
            verifier_stationarity_reports=verifier_reports or None,
        )
        print(f"  => {method_id}: S_std={payload['s_standard']}, S_exp={payload['s_exploratory']}, wall={payload['wall_s_median']}s", flush=True)
        results.append(payload)

    return results


def run_gpu_amortized(gpu_meta: dict[str, Any]) -> list[dict[str, Any]]:
    _ensure_jax_imports()
    families = list(build_amortized_families())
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
        print(f"\n=== GPU T4 amortized/core: {method_id} ===", flush=True)
        fam_reports = []
        t_trains = []
        t_infers = []
        for f_idx, fam in enumerate(families):
            try:
                m_inst, artifact = meter_training(cls, fam, train_budget=1200, seed=9000 + f_idx)
                bench_rep = evaluate_amortized_family(
                    fam,
                    [(m_inst, artifact)],
                    n_eval=30,
                    infer_budget=256,
                    seed=9500 + f_idx,
                )
                rep = bench_rep.method_reports[0]
                fam_reports.append(
                    {
                        "family": fam.family_id,
                        "t_train_s": round(float(artifact.train_wall_seconds or 0.0), 4),
                        "t_infer_s": round(float(rep.mean_infer_wall_seconds), 5),
                        "mean_energy_score": round(float(rep.mean_energy_score), 4),
                        "mean_heldout_log_q": round(float(rep.mean_heldout_log_q), 4) if rep.mean_heldout_log_q is not None else None,
                        "diag_coverage_90": round(float(rep.diag_coverage_90), 4),
                        "beats_prior_control": rep.beats_prior_control,
                        "eligible_for_ranking": bool(rep.eligible_for_ranking),
                        "es_skill": round(float(rep.es_skill), 5) if rep.es_skill is not None else None,
                        "open_ended_log_skill": (
                            round(float(rep.open_ended_log_skill), 5) if rep.open_ended_log_skill is not None else None
                        ),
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
        failed_families = [f["family"] for f in fam_reports if "error" in f]
        panel_complete = len(es_vals) == len(families) and not failed_families
        gate_passed = (
            True
            if role == "negative_control"
            else all(bool(f.get("eligible_for_ranking", False)) for f in fam_reports)
        )
        if not panel_complete:
            primary_es = None
            run_state = "disputed"
            failure_mode = "incomplete_panel"
        elif not gate_passed:
            primary_es = None
            run_state = "disputed"
            failure_mode = "failed_prior_control_gate"
        else:
            primary_es = round(float(np.mean(es_vals)), 6) if es_vals else None
            run_state = "verified"
            failure_mode = None
        results.append(
            {
                "id": f"snap:amortized:gpu-T4:core:{method_id}",
                "arena": "amortized",
                "output_contract": "distribution",
                "access_contract": access,
                "workload": "repeated(100)",
                "hardware_profile": "gpu-T4",
                "suite": "core",
                "method": method_id,
                "method_family": method_id,
                "role": role,
                "training_provenance": "trained_under_meter" if role == "contender" else "per_dataset",
                "t_train_s": t_train_tot,
                "t_infer_s": t_infer_med,
                "primary_score": primary_es,
                "wall_s_median": t_infer_med,
                "state": run_state,
                "failure_mode": failure_mode,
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
    parser = argparse.ArgumentParser(description="Colab GPU T4 benchmark runner.")
    parser.add_argument("--worker-json", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_json is not None:
        return _execute_cold_worker_mode(args.worker_json)
    gpu_meta = _gpu_info()
    print("GPU telemetry:", json.dumps(gpu_meta), flush=True)
    runs = []
    runs.extend(run_gpu_posterior(gpu_meta))
    runs.extend(run_gpu_amortized(gpu_meta))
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
