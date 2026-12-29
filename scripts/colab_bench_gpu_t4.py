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
import hashlib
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

APIN_ROOT = Path(os.environ.get("APIN_ROOT", str(Path(__file__).resolve().parents[1])))
PAPERS_ROOT = Path(os.environ.get("PAPERS_ROOT", "/content/apin_work/papers"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/gpu_t4_results.json"))

sys.path.insert(0, str(APIN_ROOT))

# Lazy-import JAX / BlackJAX ONLY inside worker subprocesses so the parent coordinator
# never preallocates 75% of T4 GPU VRAM before launching isolated cold workers.
jax: Any = None
jnp: Any = None
blackjax: Any = None


def _ensure_jax_imports() -> None:
    global jax, jnp
    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp

        jax = _jax
        jnp = _jnp


def _ensure_blackjax() -> None:
    global blackjax
    if blackjax is None:
        import blackjax as _blackjax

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
    if jax is not None:
        info: dict[str, Any] = {"jax_devices": [str(d) for d in jax.devices()]}
    else:
        try:
            probe = subprocess.check_output(
                [sys.executable, "-c", "import json, jax; print(json.dumps([str(d) for d in jax.devices()]))"],
                text=True,
                timeout=20,
            ).strip()
            lines = [ln.strip() for ln in probe.splitlines() if ln.strip().startswith("[")]
            info = {"jax_devices": json.loads(lines[-1]) if lines else []}
        except Exception:
            info = {"jax_devices": []}
    try:
        env = os.environ.copy()
        env["PATH"] = f"{env.get('PATH', '')}:/usr/lib/wsl/lib"
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
            env=env,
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
    n_warmup: int = 400,
    n_samples: int = 400,
    *,
    measure_warm: bool = False,
):
    lp_fn = make_jax_log_density(target, dtype="float32")
    dim = target.dim

    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_samp = jax.random.split(key, 3)
    init_positions = jax.random.uniform(k_init, (n_chains, dim), minval=-2.0, maxval=2.0, dtype=jnp.float32)

    def adapt_one(init_pos, kw):
        warmup = blackjax.window_adaptation(blackjax.nuts, lp_fn, max_num_doublings=6)
        (state, params), _ = warmup.run(kw, init_pos, num_steps=n_warmup)
        return state, params

    def sample_one(state, params, ks):
        kernel = blackjax.nuts(lp_fn, **params).step

        def one_step(st, k):
            st, _ = kernel(k, st)
            return st, st.position

        keys = jax.random.split(ks, n_samples)
        _, draws = jax.lax.scan(one_step, state, keys)
        return draws

    adapt_vmap = jax.jit(jax.vmap(adapt_one))
    sample_vmap = jax.jit(jax.vmap(sample_one))
    kw_arr = jax.random.split(k_warm, n_chains)
    ks_arr = jax.random.split(k_samp, n_chains)

    def _block(tree: Any) -> Any:
        jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, tree)
        return tree

    # Execute strictly ONCE for cold timing so the parent timer is never charged for a second run.
    t_cold0 = time.perf_counter()
    tc0 = time.perf_counter()
    adapt_exec = adapt_vmap.lower(init_positions, kw_arr).compile()
    compile_s = time.perf_counter() - tc0

    tw0 = time.perf_counter()
    state, params = _block(adapt_exec(init_positions, kw_arr))
    warmup_s = time.perf_counter() - tw0

    tc1 = time.perf_counter()
    sample_exec = sample_vmap.lower(state, params, ks_arr).compile()
    compile_s += time.perf_counter() - tc1

    ts0 = time.perf_counter()
    draws = _block(sample_exec(state, params, ks_arr))
    sample_s = time.perf_counter() - ts0
    cold_wall_s = time.perf_counter() - t_cold0

    warm_wall_s: float | None = None
    if measure_warm:
        t_warm0 = time.perf_counter()
        st_w, par_w = _block(adapt_exec(init_positions, kw_arr))
        draws = _block(sample_exec(st_w, par_w, ks_arr))
        warm_wall_s = time.perf_counter() - t_warm0
    chains = np.asarray(draws, dtype=np.float64)
    arr = chains.reshape(-1, dim)
    timing = {
        "compile_s": float(compile_s),
        "warmup_s": float(warmup_s),
        "sample_s": float(sample_s),
        "total_s": float(cold_wall_s),
    }
    return arr, chains, cold_wall_s, warm_wall_s, timing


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

    def adapt_one(init_pos, kw):
        warmup = blackjax.window_adaptation(blackjax.hmc, lp_fn, num_integration_steps=10)
        (state, params), _ = warmup.run(kw, init_pos, num_steps=n_warmup)
        return state, params

    def sample_one(state, params, ks):
        kernel = blackjax.hmc(lp_fn, **params).step

        def one_step(st, k):
            st, _ = kernel(k, st)
            return st, st.position

        keys = jax.random.split(ks, n_samples)
        _, draws = jax.lax.scan(one_step, state, keys)
        return draws

    adapt_vmap = jax.jit(jax.vmap(adapt_one))
    sample_vmap = jax.jit(jax.vmap(sample_one))
    kw_arr = jax.random.split(k_warm, n_chains)
    ks_arr = jax.random.split(k_samp, n_chains)

    def _block(tree: Any) -> Any:
        jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, tree)
        return tree

    t_cold0 = time.perf_counter()
    tc0 = time.perf_counter()
    adapt_exec = adapt_vmap.lower(init_positions, kw_arr).compile()
    compile_s = time.perf_counter() - tc0

    tw0 = time.perf_counter()
    state, params = _block(adapt_exec(init_positions, kw_arr))
    warmup_s = time.perf_counter() - tw0

    tc1 = time.perf_counter()
    sample_exec = sample_vmap.lower(state, params, ks_arr).compile()
    compile_s += time.perf_counter() - tc1

    ts0 = time.perf_counter()
    draws = _block(sample_exec(state, params, ks_arr))
    sample_s = time.perf_counter() - ts0
    cold_wall_s = time.perf_counter() - t_cold0

    warm_wall_s: float | None = None
    if measure_warm:
        t_warm0 = time.perf_counter()
        st_w, par_w = _block(adapt_exec(init_positions, kw_arr))
        draws = _block(sample_exec(st_w, par_w, ks_arr))
        warm_wall_s = time.perf_counter() - t_warm0
    chains = np.asarray(draws, dtype=np.float64)
    arr = chains.reshape(-1, dim)
    timing = {
        "compile_s": float(compile_s),
        "warmup_s": float(warmup_s),
        "sample_s": float(sample_s),
        "total_s": float(cold_wall_s),
    }
    return arr, chains, cold_wall_s, warm_wall_s, timing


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
    warmup_s = time.perf_counter() - t0
    ts0 = time.perf_counter()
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
    sample_s = time.perf_counter() - ts0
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
    timing = {"compile_s": None, "warmup_s": float(warmup_s), "sample_s": float(sample_s), "total_s": float(cold_wall_s)}
    return arr, chains, cold_wall_s, None, timing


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

    phase_times: dict[str, float | None] = {"compile_s": None, "warmup_s": None, "sample_s": None}

    def _run_full_speculative(kw, ke, ki):
        # Include adaptation + sampling in BOTH cold and warm repeats so warm workload matches BlackJAX timers
        tw0 = time.perf_counter()
        warmup = blackjax.window_adaptation(blackjax.hmc, surr_lp, num_integration_steps=8)
        (st0, params), _ = warmup.run(kw, init_pos[0], num_steps=n_warmup)
        phase_times["warmup_s"] = float(time.perf_counter() - tw0)
        eps = float(params["step_size"])
        inv_mass = jnp.asarray(params["inverse_mass_matrix"], dtype=jnp.float64)
        if inv_mass.ndim == 2:
            inv_mass = jnp.diag(inv_mass)

        ts0 = time.perf_counter()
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
        stacked = jnp.stack(outs, axis=0).block_until_ready()
        phase_times["sample_s"] = float(time.perf_counter() - ts0)
        return stacked

    t_cold0 = time.perf_counter()
    draws = _run_full_speculative(k_warm, k_exec, k_init).block_until_ready()
    cold_wall_s = time.perf_counter() - t_cold0
    chains = np.asarray(draws, dtype=np.float64)
    arr = chains.reshape(-1, dim)
    # Paper 11 compiles a specialized sampler per adapted (eps, inv_mass_diag), so warm
    # adaptation+sampling cannot reuse a single compiled executable apples-to-apples with
    # BlackJAX; report warm_wall_seconds=None rather than mixing recompilation into warm time.
    timing = {**phase_times, "total_s": float(cold_wall_s)}
    return arr, chains, cold_wall_s, None, timing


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


_BIAS_ESS_N_CAP = 1024
_BIAS_ESS_N_NULL = 100


def _gpu_device_label(gpu_meta: dict[str, Any] | None) -> str:
    smi = str((gpu_meta or {}).get("nvidia_smi") or "").split(",")[0].strip()
    if smi:
        return smi if smi.upper().endswith("GPU") else f"{smi} GPU"
    devs = (gpu_meta or {}).get("jax_devices") or []
    if devs:
        return f"{devs[0]} GPU"
    return "GPU"


_GPU_POSTERIOR_PROTOCOLS: dict[str, dict[str, Any]] = {
    "blackjax_nuts_t4": {
        "n_chains": 4,
        "n_warmup": 400,
        "n_samples_per_chain": 400,
        "n_draws_total": 1600,
        "bias_ess_draw_cap": _BIAS_ESS_N_CAP,
    },
    "numenomics_gpu_t4": {
        "schedule": "fixed_lockstep_production",
        "oracle_batch_c": 64,
        "max_kept_draws": 4096,
        "bias_ess_draw_cap": _BIAS_ESS_N_CAP,
    },
}


def _independent_ref_pool(target: Any, n: int, rng: np.random.Generator) -> np.ndarray:
    fn = getattr(target, "_sample_independent_hier_pool", None) or getattr(target, "_sample_independent_is_pool", None)
    if fn is not None:
        return np.asarray(fn(n_out=int(n), rng=rng), dtype=np.float64)
    return np.asarray(target.sample_exact(rng, int(n)), dtype=np.float64)


def _get_case_referee(case_id: str, target: Any, cache: dict[str, Any]) -> Any:
    if case_id in cache:
        return cache[case_id]
    from apin_eval.referee_v2 import RefereeSecret, RefereeV2, block_bootstrap_sampler, build_exact_referee

    secret = RefereeSecret(hashlib.sha256(b"apin-gpu-t4-bias-ess:v1").digest())
    base = int(getattr(target, "seed", 0))
    if hasattr(target, "sample_exact"):
        ref = build_exact_referee(case_id, target, _BIAS_ESS_N_CAP, secret, seed=4242, n_null=_BIAS_ESS_N_NULL, shared_reference=False)
    else:
        d = int(target.dim)
        m = max(2 * d + 64, 1024 if d < 200 else 1536)
        ref_calib = _independent_ref_pool(target, m, np.random.default_rng(base + 9100))
        ref_eval = _independent_ref_pool(target, m, np.random.default_rng(base + 9200))
        ref = RefereeV2.build(
            case_id=case_id, n_draws=_BIAS_ESS_N_CAP, ref_calib=ref_calib, ref_eval=ref_eval,
            null_sampler=block_bootstrap_sampler(ref_eval), secret=secret,
            n_null=_BIAS_ESS_N_NULL, null_seed=base, shared_reference=False,
        )
    cache[case_id] = ref
    return ref


def _gpu_block_scores(ref, target, submissions, cache):
    from apin_eval.referee_v2 import (
        RefereeSecret, block_split_reference_risk, raw_importance_block_summary,
        raw_importance_split_reference_risk, run_diagnostics,
    )

    ss = sorted(submissions, key=lambda s: s.run_id)
    verdicts = [ref.evaluate_run(s.draws, s.log_weights, allow_over_cap=True) for s in ss]
    if any(v.status != "ok" for v in verdicts):
        raise ValueError("invalid GPU posterior draws")
    q = np.stack([v.functional_means for v in verdicts])
    secret = RefereeSecret(hashlib.sha256(b"apin-gpu-t4-bias-ess:v1").digest())
    details = {"n_draws": ref.n_draws}
    if hasattr(target, "sample_exact"):
        a, b = ref.block_references(len(ss), secret=secret, sample_exact=target.sample_exact)
        risk = block_split_reference_risk(q, a, b, ref.calibration_var, ref.n_draws)
    else:
        def batch(index, side):
            key = (ref.case_id, index, side)
            if key not in cache:
                rng = secret.rng(f"raw:{ref.case_id}:{index}:{side}")
                x, lw, shift = target._draw_is_raw(n_draws=4000, rng=rng)
                cache[key] = (ref.functionals.per_draw(ref.transform.transform(x)), lw, shift)
            return cache[key]

        blocks = []
        for s, means in zip(ss, q):
            fa, la, shift = batch(s.run_id, "A")
            fb, lb, other = batch(s.run_id, "B")
            if shift != other:
                raise ValueError("importance shift must be fixed across batches")
            blocks.append(raw_importance_split_reference_risk(means, fa, la, fb, lb, shift))
        risk = raw_importance_block_summary(blocks, ref.n_draws, ref.calibration_var)
        details["reference_audit"] = [[r["audit_a"], r["audit_b"]] for r in blocks]
    diagnostics = [run_diagnostics(s.chains, s.log_weights) for s in ss]
    details["seeds"] = {
        "rung": [v.rung or "none" for v in verdicts],
        **{k: [d.get(k) for d in diagnostics] for k in ("diag_clean", "max_rhat", "pareto_k", "kish_ess")
           if any(k in d for d in diagnostics)},
        "bias_ess": (1 / np.maximum(risk["block_std_risk"].max(axis=1), 1 / ref.n_draws)).tolist(),
    }
    details.update({k: risk[k] for k in ("bias_ess", "debiased_bias_ess", "mean_std_risk", "worst_bias_share") if k in risk})
    return details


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
    targets_by_case: dict[str, Any] | None = None,
    referee_cache: dict[str, Any] | None = None,
    expected_replicates: int = 2,
    timing_by_case: dict[str, list[dict[str, float | None]]] | None = None,
) -> dict[str, Any]:
    rep = score_benchmark(
        cases,
        subs,
        budgets=GPU_T4_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=expected_replicates,
        verifier_stationarity_reports=verifier_stationarity_reports,
    )
    block_scores = {}
    scoring_errors: dict[str, str] = {}
    if targets_by_case is not None and referee_cache is not None:
        for cid, target in targets_by_case.items():
            ss = [s for s in subs if s.method_id == method_id and s.case_id == cid]
            try:
                if (len(ss) != expected_replicates or {s.run_id for s in ss} != set(range(expected_replicates))
                        or any(s.status != "ok" for s in ss)):
                    raise ValueError("incomplete GPU evaluation")
                ref = _get_case_referee(cid, target, referee_cache)
                block_scores[cid] = _gpu_block_scores(ref, target, ss, referee_cache)
            except Exception as exc:
                scoring_errors[cid] = f"{type(exc).__name__}: {exc}"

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
        scoring_err = scoring_errors.get(cid)
        case_row: dict[str, Any] = {
            "case": cid,
            "status": "scoring_error" if scoring_err is not None else "ok",
            "bias_ess": None,
            **block_scores.get(cid, {}),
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
        if timing_by_case and cid in timing_by_case:
            for tk in ("compile_s", "warmup_s", "sample_s", "total_s"):
                vals = [
                    float(rec[tk])
                    for rec in timing_by_case[cid]
                    if isinstance(rec.get(tk), (int, float))
                    and not isinstance(rec.get(tk), bool)
                    and math.isfinite(float(rec[tk]))
                ]
                if vals:
                    case_row[tk] = round(float(np.median(vals)), 4)
        if rep.open_ended and (method_id, cid) in rep.open_ended.case_summaries:
            case_row["open_score"] = rep.open_ended.case_summaries[method_id, cid].mean_open_score
        if scoring_err is not None:
            case_row["scoring_error"] = scoring_err
        case_rows.append(case_row)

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
        "primary_score": open_score if open_score is not None else -8.0,
        "wall_s_median": wall_med,
        "state": "verified",
        "method_summary": method_summary,
        "metrics": {
            "budgets_s": {b.name: b.max_seconds for b in GPU_T4_BUDGETS},
            "matrix": matrix,
            "cases": case_rows,
            "gpu": gpu_meta,
            **(
                {"scoring_errors": dict(scoring_errors)}
                if scoring_errors
                else {}
            ),
            **(
                {"protocol": dict(_GPU_POSTERIOR_PROTOCOLS[method_id])}
                if method_id in _GPU_POSTERIOR_PROTOCOLS
                else {}
            ),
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



# ===========================================================================
# numenomics_gpu_t4: general-purpose white-box GPU-T4 contender (M1-M3).
# Fused XLA FP64 multi-window transition chunk (jax.jit + jax.lax.scan) over
# batch C=64, with batched Rademacher diagonal Hessian probes at modes and
# typical-set warmup metric + score-Fisher DPLR polish frozen before production.
# ===========================================================================

_NUME_C = 64
_NUME_BMAX = 8
_NUME_RMAX = 8
_NUME_K_STARTS = 16
_NUME_LBFGS_ITERS = 36
_NUME_LADDER = (1.0, 0.5, 0.25, 0.0625)
_NUME_LINF_DUP_TOL = 0.05
_NUME_MAX_MODES = 6
_NUME_L = 12
_NUME_ETA = 0.5
_NUME_K_CHUNK = 8
_NUME_W1_CHUNKS = 4
_NUME_W2_CHUNKS = 2
_NUME_MAX_KEPT_DRAWS = 4096


class _FlatOracle:
    """Batched FP64 value-and-grad oracle; host NumPy padding avoids eager JAX micro-kernels."""

    def __init__(self, lp_fn, dim: int) -> None:
        import jax
        import jax.numpy as jnp

        self.dim = int(dim)
        self.C = _NUME_C
        self.raw_vg = jax.vmap(jax.value_and_grad(lp_fn))

        def _sanitized_vg(X_b):
            lp_c, g_c = self.raw_vg(X_b)
            ok = jnp.isfinite(lp_c) & jnp.all(jnp.isfinite(g_c), axis=1)
            return jnp.where(ok, lp_c, -jnp.inf), jnp.where(ok[:, None], g_c, 0.0)

        self.vg = jax.jit(_sanitized_vg)
        self.calls = 0
        self.rows = 0

    def __call__(self, X) -> tuple[np.ndarray, np.ndarray]:
        import jax
        import jax.numpy as jnp

        X_np = np.asarray(X, dtype=np.float64)
        n = int(X_np.shape[0])
        if n == 0:
            raise ValueError("empty oracle batch")
        if n <= self.C:
            X_pad = np.pad(X_np, ((0, self.C - n), (0, 0)), mode="edge") if n < self.C else X_np
            lp_d, g_d = self.vg(jnp.asarray(X_pad, dtype=jnp.float64))
            lp_h, g_h = jax.device_get((lp_d, g_d))
            self.calls += 1
            self.rows += n
            return np.asarray(lp_h, dtype=np.float64)[:n], np.asarray(g_h, dtype=np.float64)[:n]
        lps, gs = [], []
        for s in range(0, n, self.C):
            chunk = X_np[s : s + self.C]
            m = int(chunk.shape[0])
            X_pad = np.pad(chunk, ((0, self.C - m), (0, 0)), mode="edge") if m < self.C else chunk
            lp_d, g_d = self.vg(jnp.asarray(X_pad, dtype=jnp.float64))
            lp_h, g_h = jax.device_get((lp_d, g_d))
            self.calls += 1
            self.rows += m
            lps.append(np.asarray(lp_h, dtype=np.float64)[:m])
            gs.append(np.asarray(g_h, dtype=np.float64)[:m])
        return np.concatenate(lps, axis=0), np.concatenate(gs, axis=0)


def _numenomics_two_loop_dir(gf: np.ndarray, Sh: list, Yh: list) -> np.ndarray:
    q = gf.copy()
    alphas = []
    for s, y in zip(reversed(Sh), reversed(Yh)):
        rho = 1.0 / float(y @ s)
        a = rho * float(s @ q)
        alphas.append((rho, a))
        q = q - a * y
    if Sh:
        s, y = Sh[-1], Yh[-1]
        q = q * (float(s @ y) / float(y @ y))
    else:
        q = q / max(1.0, float(np.linalg.norm(q)))
    for (s, y), (rho, a) in zip(zip(Sh, Yh), reversed(alphas)):
        b = rho * float(y @ q)
        q = q + (a - b) * s
    return -q


def _numenomics_rademacher_scale(
    oracle: _FlatOracle,
    mu: np.ndarray,
    rng: np.random.Generator,
    eps_h: float = 1e-3,
) -> np.ndarray:
    """Estimate diagonal curvature with antithetic probes, up to six oracle batches."""
    D = int(mu.size)
    n_batches = min(6, (D + 63) // 64)
    M = n_batches * (_NUME_C // 2)
    V = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(M, D))
    X_probe = np.concatenate([mu[None, :] + eps_h * V, mu[None, :] - eps_h * V], axis=0)
    _, g_probe = oracle(X_probe)
    G_plus = g_probe[:M]
    G_minus = g_probe[M:]
    h_diag = -np.mean(V * (G_plus - G_minus), axis=0) / (2.0 * eps_h)
    valid = np.isfinite(h_diag) & (h_diag > 1e-6)
    if not np.any(valid):
        return np.ones(D, dtype=np.float64)
    sd = np.empty(D, dtype=np.float64)
    sd[valid] = 1.0 / np.sqrt(h_diag[valid])
    # Cross-coordinate noise can make the estimated curvature non-positive.
    soft_fill = max(float(np.quantile(sd[valid], 0.75)), 0.5)
    sd[~valid] = soft_fill
    med = float(np.median(sd[valid]))
    return np.clip(sd, max(med / 500.0, 1e-4), min(med * 50.0, 30.0))


def _numenomics_dplr_from_pairs(Sh: list, Yh: list, s_scale: np.ndarray):
    """FrozenDplrHarmonic low-rank part from secant pairs (whitened coords)."""
    dim = int(s_scale.size)
    if len(Sh) < 2:
        return np.zeros((dim, 0)), np.zeros(0)
    Ss = np.asarray(Sh) / s_scale[None, :]
    Ys = np.asarray(Yh) * s_scale[None, :]
    Qm, _ = np.linalg.qr(Ss.T)  # (D, m) orthonormal basis of span(s_k)
    A = Qm.T @ Ys.T
    Bmat = Qm.T @ Ss.T
    try:
        M = np.linalg.solve(Bmat.T, A.T).T
    except np.linalg.LinAlgError:
        M = A @ np.linalg.pinv(Bmat)
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    lam = np.clip(vals, 0.05, 500.0)
    order = np.argsort(-np.abs(np.log(lam)))
    sel = [i for i in order if abs(float(lam[i]) - 1.0) > 0.08][:_NUME_RMAX]
    if not sel:
        return np.zeros((dim, 0)), np.zeros(0)
    U = Qm @ vecs[:, sel]
    return np.ascontiguousarray(U), lam[sel].astype(np.float64)


def _numenomics_typical_chart(
    Theta_w: np.ndarray,
    G_w: np.ndarray,
    s_fallback: np.ndarray,
    n_ind_chains: int,
    update_mu: bool = True,
    mu_prev: np.ndarray | None = None,
    allow_soft_cov: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate typical-set (mu, s, U, lam) from warmup draws + scores (0 oracle calls)."""
    D = int(s_fallback.size)
    ok = np.all(np.isfinite(Theta_w), axis=1) & np.all(np.isfinite(G_w), axis=1)
    Theta_w = Theta_w[ok]
    G_w = G_w[ok]
    N_w = int(Theta_w.shape[0])
    if N_w < 32:
        mu_out = mu_prev.copy() if mu_prev is not None else np.zeros(D, dtype=np.float64)
        return mu_out, s_fallback.copy(), np.zeros((D, 0)), np.zeros(0)

    if update_mu or mu_prev is None:
        mu_typ = np.mean(Theta_w, axis=0)
    else:
        # Keep discovered multimodal centers strictly fixed at exact L-BFGS mode mu_k!
        mu_typ = mu_prev.copy()

    # Empirical typical-set marginal SD
    sd_emp = np.std(Theta_w, axis=0, ddof=1)
    sd_emp_ok = np.isfinite(sd_emp) & (sd_emp > 1e-8)
    sd_emp = np.where(sd_emp_ok, sd_emp, s_fallback)

    # Outlier-resistant score-Fisher conditional SD: 10% upper-trimmed E[g_j^2]
    # For g_j ~ N(0, F_jj), E[chi^2_1 | chi^2_1 <= q_0.90] = 0.567774.
    g2_sorted = np.sort(G_w * G_w, axis=0)
    k_trim = max(16, int(0.90 * N_w))
    f_diag = np.mean(g2_sorted[:k_trim], axis=0) / 0.567774
    sd_fish = 1.0 / np.sqrt(np.maximum(f_diag, 1e-12))
    sd_fish = np.where(np.isfinite(sd_fish) & (sd_fish > 1e-8), sd_fish, s_fallback)

    # Blend marginal and conditional scales: geometric mean minimizes residual
    # condition number for correlated coordinates while matching both when independent.
    s_typ = np.sqrt(sd_emp * sd_fish)
    med = float(np.median(s_typ))
    s_typ = np.clip(s_typ, max(med / 1000.0, 1e-5), min(med * 100.0, 50.0))

    # Fit rank-r <= _NUME_RMAX DPLR harmonic factors in s_typ-whitened space.
    G_z = G_w * s_typ[None, :]
    row_norms = np.linalg.norm(G_z, axis=1)
    cap_norm = 3.5 * math.sqrt(float(D))
    scale_rows = np.minimum(1.0, cap_norm / np.maximum(row_norms, 1e-30))
    G_z_clean = G_z * scale_rows[:, None]

    try:
        # In high dimensions count a few draws per chain for the spectral
        # noise threshold, without treating every warmup draw as independent.
        n_eff = max(12.0, 0.65 * float(n_ind_chains))
        if D > 128:
            n_eff = min(float(N_w), max(48.0, 3.5 * n_ind_chains))
        _, s_vals, vt = np.linalg.svd(G_z_clean / math.sqrt(float(N_w)), full_matrices=False)
        f_eigs = s_vals * s_vals
        v0 = float(np.median(np.mean(G_z_clean * G_z_clean, axis=0)))
        edge_mult = 1.20 if allow_soft_cov else 1.50
        mp_edge = max(2.4, edge_mult * max(v0, 0.5) * ((1.0 + math.sqrt(float(D) / n_eff)) ** 2))
        noise_shift = max(v0, 0.5) * (float(D) / max(float(N_w), 32.0))
        stiff_idx = [k for k in range(min(len(f_eigs), _NUME_RMAX)) if float(f_eigs[k]) > mp_edge]
        U_cols: list[np.ndarray] = []
        lam_vals: list[float] = []
        for k in stiff_idx:
            u_k = vt[k].copy()
            u_k /= max(float(np.linalg.norm(u_k)), 1e-30)
            U_cols.append(u_k)
            lam_vals.append(float(np.clip(f_eigs[k] - noise_shift, 1.8, 2000.0)))

        # The spectral edge accounts for dimension. Requiring D/2 independent
        # chains would disable every soft direction above twice the batch size.
        rem_slots = _NUME_RMAX - len(U_cols)
        if allow_soft_cov and rem_slots > 0 and n_ind_chains >= 16 and N_w >= 64:
            Z_w = (Theta_w - mu_typ[None, :]) / s_typ[None, :]
            z_norms = np.linalg.norm(Z_w, axis=1)
            z_scale = np.minimum(1.0, (3.5 * math.sqrt(float(D))) / np.maximum(z_norms, 1e-30))
            Z_clean = Z_w * z_scale[:, None]
            if U_cols:
                U_st = np.column_stack(U_cols)
                Z_clean = Z_clean - (Z_clean @ U_st) @ U_st.T
            _, sz_vals, vzt = np.linalg.svd(Z_clean / math.sqrt(float(N_w)), full_matrices=False)
            c_eigs = sz_vals * sz_vals
            c_edge = max(2.4, 1.25 * ((1.0 + math.sqrt(float(D) / n_eff)) ** 2))
            for k in range(min(len(c_eigs), rem_slots)):
                if float(c_eigs[k]) <= c_edge:
                    break
                v_k = vzt[k].copy()
                for u_prev in U_cols:
                    v_k = v_k - float(u_prev @ v_k) * u_prev
                nv = float(np.linalg.norm(v_k))
                if nv > 1e-6:
                    U_cols.append(v_k / nv)
                    lam_vals.append(float(np.clip(1.0 / float(c_eigs[k]), 0.04, 0.55)))

        if U_cols:
            U_typ = np.ascontiguousarray(np.column_stack(U_cols))
            lam_typ = np.asarray(lam_vals, dtype=np.float64)
        else:
            U_typ = np.zeros((D, 0), dtype=np.float64)
            lam_typ = np.zeros(0, dtype=np.float64)
    except np.linalg.LinAlgError:
        U_typ = np.zeros((D, 0), dtype=np.float64)
        lam_typ = np.zeros(0, dtype=np.float64)

    return mu_typ, s_typ, U_typ, lam_typ


def _numenomics_psis_khat(logw: np.ndarray) -> float:
    lw = np.asarray(logw, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    if lw.size < 40:
        return float("inf")
    w = np.exp(lw - lw.max())
    w = np.sort(w / w.sum())
    s = w.size
    m = min(s // 5, 30 + int(3.0 * math.sqrt(s)))
    if m < 10:
        return 0.0
    thr = w[s - m - 1]
    x = w[s - m :] - thr
    x = x[x > 0]
    if x.size < 10:
        return 0.0
    q25 = float(np.quantile(x, 0.25)) or float(np.mean(x))
    j = np.arange(1, x.size + 1, dtype=np.float64)
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(x.size / (j - 0.5))) / (3.0 * q25)
    theta = theta[theta > 0]
    if theta.size == 0:
        return 0.0
    kk = -np.mean(np.log1p(np.clip(-theta[:, None] * x[None, :], -np.inf, -1e-15)), axis=1)
    ww = np.exp(kk - kk.max())
    theta_hat = float(np.sum(ww * theta) / np.sum(ww))
    if theta_hat <= 0:
        return 0.0
    return float(-np.mean(np.log1p(np.clip(-theta_hat * x, -np.inf, -1e-15))))


def _radial_f2_inflate(Z: np.ndarray) -> np.ndarray:
    a2 = float(Z.shape[-1])
    rho2 = np.sum(Z * Z, axis=-1, keepdims=True)
    return Z * np.sqrt(1.0 + rho2 / (2.0 * a2))


def _pack_chart_tables(
    charts: list[dict[str, Any]],
    r_host: np.ndarray,
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack variable-length chart list into fixed (_NUME_BMAX, ...) host arrays.

    Exact Gaussian log-normalizer in theta-space for precision Lambda:
    hc_j = -sum(log(s_j)) + 0.5 * sum(log(lam_j)).

    For multimodal bridged mixtures (`n_ch >= 3`: bridge chart `0` (`none`) plus
    `B = n_ch - 1 >= 2` mode charts `1..B`), the final returned table stores
    `log(R_mode - r_j)` for mode charts `j = 1..B` (where `R_mode = sum(r[1:n_ch])`)
    and `0.0` for bridge chart `0` (which self-loops with `q(0, 0) = 1`) and
    unused padding slots, matching `FrozenReflection.Charts.bridged_mixture_invariant`.
    """
    n_ch = len(charts)
    ref_ch = charts[min(1, n_ch - 1)]
    mu_all = np.tile(ref_ch["mu"], (_NUME_BMAX, 1)).astype(np.float64)
    s_all = np.tile(ref_ch["s"], (_NUME_BMAX, 1)).astype(np.float64)
    U_all = np.zeros((_NUME_BMAX, dim, _NUME_RMAX), dtype=np.float64)
    lam_all = np.ones((_NUME_BMAX, _NUME_RMAX), dtype=np.float64)
    harm_const = np.zeros(_NUME_BMAX, dtype=np.float64)
    r_all = np.zeros(_NUME_BMAX, dtype=np.float64)
    for j, ch in enumerate(charts):
        mu_all[j] = ch["mu"]
        s_all[j] = np.maximum(ch["s"], 1e-8)
        if ch["U"].shape[1]:
            rr = min(_NUME_RMAX, ch["U"].shape[1])
            U_all[j, :, :rr] = ch["U"][:, :rr]
            lam_all[j, :rr] = np.maximum(ch["lam"][:rr], 1e-4)
        harm_const[j] = -float(np.sum(np.log(s_all[j]))) + 0.5 * float(np.sum(np.log(lam_all[j])))
        r_all[j] = float(r_host[j])
    r_sum = float(np.sum(r_all[:n_ch]))
    if r_sum > 0.0:
        r_all[:n_ch] /= r_sum
    else:
        r_all[0] = 1.0
    r_all[n_ch:] = 0.0
    log_rmode_minus_r_all = np.zeros(_NUME_BMAX, dtype=np.float64)
    if n_ch >= 3:
        r_mode = float(np.sum(r_all[1:n_ch]))
        log_rmode_minus_r_all[1:n_ch] = np.log(np.maximum(r_mode - r_all[1:n_ch], 1e-300))
    return mu_all, s_all, U_all, lam_all, harm_const, r_all, log_rmode_minus_r_all


def _numenomics_chord_valleys(
    oracle: Any, X: np.ndarray, lp: np.ndarray, anchor: int, targets: list[int]
) -> np.ndarray:
    """Evaluate directional valley barrier along connecting rays from `anchor` to `targets`."""
    if not targets:
        return np.zeros(0, dtype=bool)
    tgt_idx = np.asarray(targets, dtype=np.int64)
    anchor_x = X[anchor]
    delta = X[tgt_idx] - anchor_x[None, :]
    t = np.array([0.25, 0.50, 0.75], dtype=np.float64)
    chord = anchor_x[None, None, :] + t[None, :, None] * delta[:, None, :]
    D = int(X.shape[1])
    values, grads = oracle(chord.reshape(-1, D))
    values = np.asarray(values, dtype=np.float64).reshape(len(targets), 3)
    grads = np.asarray(grads, dtype=np.float64).reshape(len(targets), 3, D)
    slopes = np.einsum("ptd,pd->pt", grads, delta)
    min_end_lp = np.minimum(float(lp[anchor]), lp[tgt_idx])
    dips = values.min(axis=1) < (min_end_lp - max(1.5, 0.015 * D))
    return dips & (slopes[:, :2].min(axis=1) < 0.0) & (slopes[:, 1:].max(axis=1) > 0.0)


def _numenomics_separated_modes(
    oracle: Any,
    X: np.ndarray,
    lp: np.ndarray,
    candidates: list[int],
    *,
    max_modes: int = _NUME_MAX_MODES,
) -> list[int]:
    """Greedy round-by-round valley-first separation along connecting rays.

    For each newly accepted anchor mode, tests every remaining candidate against
    it in a single vectorized oracle batch and immediately discards non-valley
    duplicates before promoting the next highest-lp survivor. Equivalent to
    all-pairs greedy filtering while evaluating strictly fewer chords and never
    truncating candidates before valley verification.
    """
    if len(candidates) < 2:
        return list(candidates)
    keep = [int(candidates[0])]
    remaining = [int(c) for c in candidates[1:]]
    while remaining and len(keep) < max_modes:
        valleys = _numenomics_chord_valleys(oracle, X, lp, keep[-1], remaining)
        remaining = [idx for idx, is_val in zip(remaining, valleys) if bool(is_val)]
        if not remaining:
            break
        keep.append(remaining.pop(0))
    return keep


def _numenomics_select_modes(
    oracle: Any,
    Xh: np.ndarray,
    lp_end: np.ndarray,
    s_ref: np.ndarray,
    *,
    GF: np.ndarray | None = None,
    linf_dup_tol: float = _NUME_LINF_DUP_TOL,
    max_modes: int = _NUME_MAX_MODES,
    lp_window: float = 30.0,
) -> list[int]:
    """Valley-first mode deduplication replacing the broken high-D RMS distance filter.

    In high dimensions, modes differing on a low-dimensional subspace have small
    RMS distance (`O(1/sqrt(D))`) and were erroneously merged by `rms <= 1.25`.
    Here we collapse only exact/near-exact numerical duplicates with scaled
    `l_inf <= linf_dup_tol` (default `0.05` local SDs in every coordinate), then
    rely on directional valley barrier verification across all surviving starts.
    """
    Xh = np.asarray(Xh, dtype=np.float64)
    lp_end = np.asarray(lp_end, dtype=np.float64)
    s_safe = np.maximum(np.asarray(s_ref, dtype=np.float64), 1e-12)
    D = int(Xh.shape[1])

    finite_lp = np.where(np.isfinite(lp_end), lp_end, -np.inf)
    has_finite = bool(np.any(np.isfinite(finite_lp)))
    if not has_finite:
        return [0]
    lp_max = float(np.max(finite_lp))
    best_i = int(np.argmax(finite_lp))

    score_rms = None
    score_limit = math.inf
    if GF is not None and D > 64:
        score_rms = np.sqrt(np.mean((np.asarray(GF, dtype=np.float64) * s_safe[None, :]) ** 2, axis=1))
        score_limit = min(max(3.0 * float(score_rms[best_i]), 1e-3), 0.1 / math.sqrt(D))

    unique_cands: list[int] = []
    for i in np.argsort(-finite_lp):
        i_int = int(i)
        if not np.isfinite(lp_end[i_int]) or lp_end[i_int] < lp_max - lp_window:
            continue
        if score_rms is not None and i_int != best_i and float(score_rms[i_int]) > score_limit:
            continue
        dup = any(
            float(np.max(np.abs((Xh[i_int] - Xh[j]) / s_safe))) <= linf_dup_tol
            for j in unique_cands
        )
        if not dup:
            unique_cands.append(i_int)

    if not unique_cands:
        return [best_i]
    return _numenomics_separated_modes(oracle, Xh, lp_end, unique_cands, max_modes=max_modes)


def _frozen_affine_reflection(
    x: np.ndarray,
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    kind: str = "point",
) -> np.ndarray:
    """Exact frozen affine reflection mapping `mu_a <-> mu_b` with `T(T(x)) = x` and `|det J| = 1`.

    - `kind == "point"`: central reflection `T(x) = mu_a + mu_b - x` (`J = -I`, `|det J| = 1`).
      Preserves any shared covariance `Sigma` identically (`(-I) Sigma (-I)^T = Sigma`).
    - `kind == "hyperplane"`: Householder reflection across the perpendicular bisector of
      `(mu_a, mu_b)`, `T(x) = x - 2 ((x - m).v / ||v||^2) v` (`J = I - 2 u u^T`, `|det J| = 1`),
      with exact identity fallback when `||mu_b - mu_a||^2 <= 1e-30`.
    Both maps are symmetric in `(mu_a, mu_b)` (`T_{a,b} = T_{b,a}`) and exact involutions.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    ma = np.asarray(mu_a, dtype=np.float64)
    mb = np.asarray(mu_b, dtype=np.float64)
    if kind == "point":
        return ma + mb - x_arr
    if kind == "hyperplane":
        v = mb - ma
        v_norm2 = np.sum(v * v, axis=-1, keepdims=True)
        m = 0.5 * (ma + mb)
        proj = np.sum((x_arr - m) * v, axis=-1, keepdims=True)
        coeff = np.where(v_norm2 > 1e-30, 2.0 * proj / np.maximum(v_norm2, 1e-30), 0.0)
        return x_arr - coeff * v
    raise ValueError(f"unknown frozen affine reflection kind: {kind!r}")


def _bridged_mixture_proposal_matrix(r: np.ndarray) -> np.ndarray:
    """Exact chart proposal matrix `Q` over `Option (Fin B)` (`0 = none`, `1..B = modes`).

    Matches `FrozenReflection.Charts.bridged_mixture_invariant`:
    - Bridge chart `0` (`none`) has exact self-loop `Q[0, 0] = 1`.
    - Mode charts `a in 1..B` jump to `b in 1..B, b != a` with `Q[a, b] = r_b / (R_mode - r_a)`,
      where `R_mode = sum(r[1:])`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    n_ch = int(r_arr.size)
    Q = np.zeros((n_ch, n_ch), dtype=np.float64)
    if n_ch == 0:
        return Q
    Q[0, 0] = 1.0
    if n_ch < 3:
        for a in range(1, n_ch):
            Q[a, a] = 1.0
        return Q
    r_mode = float(np.sum(r_arr[1:]))
    for a in range(1, n_ch):
        denom = r_mode - float(r_arr[a])
        if denom <= 0.0:
            Q[a, a] = 1.0
            continue
        for b in range(1, n_ch):
            if b != a:
                Q[a, b] = float(r_arr[b]) / denom
    return Q


def _bridged_mixture_log_accept(
    lp_x: np.ndarray | float,
    lp_y: np.ndarray | float,
    harm_x: np.ndarray | float,
    harm_y: np.ndarray | float,
    r_a: np.ndarray | float,
    r_b: np.ndarray | float,
    r_mode: float,
    beta: np.ndarray | float,
) -> np.ndarray | float:
    """Exact tempered MH log-acceptance ratio for `FrozenReflection.Charts.bridged_mixture_invariant`:

    `beta * (lp_y - lp_x) + (1 - beta) * (harm_y - harm_x) + log(R_mode - r_a) - log(R_mode - r_b)`.
    """
    return (
        beta * (lp_y - lp_x)
        + (1.0 - beta) * (harm_y - harm_x)
        + np.log(np.maximum(r_mode - r_a, 1e-300))
        - np.log(np.maximum(r_mode - r_b, 1e-300))
    )


def _bridged_mixture_harm_logpdf(
    theta: np.ndarray,
    chart: np.ndarray | int,
    mu_all: np.ndarray,
    s_all: np.ndarray,
    U_all: np.ndarray,
    lam_all: np.ndarray,
    harm_const: np.ndarray,
) -> np.ndarray | float:
    """Normalized DPLR Gaussian harmonic log-density (up to chart-independent -(D/2)log(2pi))."""
    th = np.asarray(theta, dtype=np.float64)
    single = th.ndim == 1
    if single:
        th = th[None, :]
        ch = np.asarray([int(chart)], dtype=np.int32)
    else:
        ch = np.asarray(chart, dtype=np.int32)
    mu_b = mu_all[ch]
    s_b = s_all[ch]
    U_b = U_all[ch]
    lam_b = lam_all[ch]
    z = (th - mu_b) / s_b
    if U_b.shape[2] > 0:
        az = np.sum(U_b * z[:, :, None], axis=1)
        quad = np.sum(z * z, axis=1) + np.sum((lam_b - 1.0) * az * az, axis=1)
    else:
        quad = np.sum(z * z, axis=1)
    out = -0.5 * quad + harm_const[ch]
    return float(out[0]) if single else out


def _bridged_mixture_reflection_step_np(
    theta: np.ndarray,
    lp: np.ndarray,
    grad: np.ndarray | None,
    chart: np.ndarray,
    beta: np.ndarray | float,
    mu_all: np.ndarray,
    s_all: np.ndarray,
    U_all: np.ndarray,
    lam_all: np.ndarray,
    harm_const: np.ndarray,
    r_all: np.ndarray,
    parity: int,
    oracle: Any,
    rng: np.random.Generator,
    *,
    n_ch: int | None = None,
    reflection_kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Pure-NumPy mirror of the JAX bridged-mixture alternating frozen affine reflection jump.

    Alternates between central point reflection (even parity) and Householder hyperplane
    reflection (odd parity) unless `reflection_kind` is explicitly specified.
    """
    th = np.asarray(theta, dtype=np.float64)
    lp_arr = np.asarray(lp, dtype=np.float64)
    g_arr = None if grad is None else np.asarray(grad, dtype=np.float64)
    ch = np.asarray(chart, dtype=np.int32)
    C = int(th.shape[0])
    beta_arr = np.broadcast_to(np.asarray(beta, dtype=np.float64), (C,))
    if n_ch is None:
        n_ch = int(np.sum(np.asarray(r_all, dtype=np.float64) > 0.0))
    if n_ch < 3:
        return th.copy(), lp_arr.copy(), (None if g_arr is None else g_arr.copy()), ch.copy(), np.zeros(C, dtype=bool)

    r_arr = np.asarray(r_all, dtype=np.float64)
    r_mode = float(np.sum(r_arr[1:n_ch]))
    log_rmode_minus_r = np.zeros(r_arr.size, dtype=np.float64)
    log_rmode_minus_r[1:n_ch] = np.log(np.maximum(r_mode - r_arr[1:n_ch], 1e-300))

    arB = np.arange(r_arr.size, dtype=np.int32)
    is_mode = ch > 0
    probs = np.where((arB[None, :] == 0) | (arB[None, :] == ch[:, None]), 0.0, r_arr[None, :])
    cum_p = np.cumsum(probs, axis=1)
    cum_p = cum_p / np.maximum(cum_p[:, -1:], 1e-300)
    u_b = rng.random((C, 1))
    b_mode = np.clip(np.sum(cum_p <= u_b, axis=1), 1, n_ch - 1).astype(np.int32)
    b = np.where(is_mode, b_mode, ch)

    kind = reflection_kind if reflection_kind is not None else ("hyperplane" if (int(parity) & 1) else "point")
    th_refl = _frozen_affine_reflection(th, mu_all[ch], mu_all[b], kind=kind)
    th_p = np.where(is_mode[:, None], th_refl, th)

    lp_p, g_p = oracle(th_p)
    lp_p = np.asarray(lp_p, dtype=np.float64)
    harm_a = np.asarray(_bridged_mixture_harm_logpdf(th, ch, mu_all, s_all, U_all, lam_all, harm_const), dtype=np.float64)
    harm_b = np.asarray(_bridged_mixture_harm_logpdf(th_p, b, mu_all, s_all, U_all, lam_all, harm_const), dtype=np.float64)
    log_alpha = (
        beta_arr * (lp_p - lp_arr)
        + (1.0 - beta_arr) * (harm_b - harm_a)
        + log_rmode_minus_r[ch]
        - log_rmode_minus_r[b]
    )
    valid_b = is_mode & (b > 0) & (b != ch) & (r_arr[b] > 0.0) & np.isfinite(lp_p)
    acc = valid_b & (np.log(np.maximum(rng.random(C), 1e-300)) < log_alpha)

    th_new = np.where(acc[:, None], th_p, th)
    lp_new = np.where(acc, lp_p, lp_arr)
    g_new = None if g_arr is None else np.where(acc[:, None], np.asarray(g_p, dtype=np.float64), g_arr)
    ch_new = np.where(acc, b, ch)
    return th_new, lp_new, g_new, ch_new, acc


def _numenomics_typical_start(
    oracle: _FlatOracle, mu: np.ndarray, s: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a diagonal Gaussian for W1 only. A narrow joint mode can be far from typical draws."""
    from scipy.optimize import minimize

    D = mu.size
    half = rng.standard_normal((_NUME_C // 2, D))
    half /= np.sqrt(np.mean(half**2, axis=0))
    eps = np.concatenate((half, -half))

    # Fixed antithetic noise makes the reparameterized objective deterministic.
    # Maximize E[lp] + entropy in units of the local curvature scales.
    def objective(p):
        loc = mu + s * p[:D]
        offset = (s * np.exp(p[D:])) * eps
        lp, g = oracle(loc + offset)
        value = lp.mean() + p[D:].sum()
        grad = np.concatenate((g.mean(axis=0) * s, 1.0 + np.mean(g * offset, axis=0)))
        return -value, -grad

    start = np.zeros(2 * D)
    initial, _ = objective(start)
    if not np.isfinite(initial):
        return mu, s
    fit = minimize(
        objective, start, jac=True, method="L-BFGS-B",
        bounds=[(None, None)] * D + [(-4.0, 4.0)] * D,
        options={"maxiter": 80, "maxfun": 100},
    )
    if not np.isfinite(fit.fun) or fit.fun >= initial or not np.all(np.isfinite(fit.x)):
        return mu, s
    return mu + s * fit.x[:D], s * np.exp(fit.x[D:])


def _numenomics_gpu_t4_core(lp_fn, dim: int, seed: int, t_start: float | None = None):
    """General-purpose M1-M3 sampler with fused XLA multi-window scan. Returns (draws, chains, meta)."""
    import jax
    import jax.numpy as jnp
    import time as _time

    jax.config.update("jax_enable_x64", True)
    if t_start is None:
        t_start = _time.perf_counter()
    D = int(dim)
    C = _NUME_C
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    oracle = _FlatOracle(lp_fn, D)

    # ---------------- M1a: batched damped L-BFGS basin discovery ----------------
    K = _NUME_K_STARTS
    half = rng.standard_normal((K // 2, D))
    scales = np.array([0.5, 1.0, 2.0, 4.0, 0.25, 1.5, 3.0, 0.75])[: K // 2]
    n_lbfgs = _NUME_LBFGS_ITERS
    if D > 64:
        # Keep the initial radii comparable to the 64-dimensional search.
        scales *= math.sqrt(64.0 / D)
        n_lbfgs = min(64, n_lbfgs + (D - 64) // 16)
    X = np.concatenate([half * scales[:, None], -half * scales[:, None]], axis=0)
    X[0] = 0.0
    if D > 64:
        X[1] = 0.05 * half[1]
        np.clip(X, -4.0, 4.0, out=X)
    lp0, g0 = oracle(X)
    F = -lp0
    GF = -g0
    Xh = X.copy()
    Sh: list[list[np.ndarray]] = [[] for _ in range(K)]
    Yh: list[list[np.ndarray]] = [[] for _ in range(K)]
    active = np.isfinite(F)
    alphas = np.asarray(_NUME_LADDER)
    for _it in range(n_lbfgs):
        for i_chk in np.flatnonzero(active):
            if float(np.max(np.abs(GF[i_chk]))) < 1e-6:
                active[i_chk] = False
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        P = np.empty((idx.size, D))
        for jj, i in enumerate(idx):
            p = _numenomics_two_loop_dir(GF[i], Sh[i], Yh[i])
            if (not np.all(np.isfinite(p))) or float(p @ GF[i]) >= 0.0:
                Sh[i].clear()
                Yh[i].clear()
                p = -GF[i] / max(1.0, float(np.linalg.norm(GF[i])))
            P[jj] = p
        trials = Xh[idx][:, None, :] + alphas[None, :, None] * P[:, None, :]
        lpt, gt = oracle(trials.reshape(-1, D))
        Ft = -lpt.reshape(idx.size, len(alphas))
        Gt = -gt.reshape(idx.size, len(alphas), D)
        slope = np.einsum("jd,jd->j", P, GF[idx])
        armijo = Ft <= F[idx][:, None] + 1e-4 * alphas[None, :] * slope[:, None]
        cand = np.where(armijo & np.isfinite(Ft), Ft, np.inf)
        best = np.argmin(cand, axis=1)
        for jj, i in enumerate(idx):
            a = int(best[jj])
            if not np.isfinite(cand[jj, a]):
                if Sh[i]:
                    Sh[i].clear()
                    Yh[i].clear()
                else:
                    active[i] = False
                continue
            x_new = trials[jj, a]
            s_vec = x_new - Xh[i]
            y_vec = Gt[jj, a] - GF[i]
            sy = float(s_vec @ y_vec)
            if sy > 1e-10 * (float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec)) + 1e-300):
                Sh[i].append(s_vec)
                Yh[i].append(y_vec)
                if len(Sh[i]) > 10:
                    Sh[i].pop(0)
                    Yh[i].pop(0)
            Xh[i], F[i], GF[i] = x_new, Ft[jj, a], Gt[jj, a]
    lp_end = -F
    _t_m1 = _time.perf_counter() - t_start

    # ---------------- M1b: Rademacher probe + valley-first mode dedup ----------------
    finite_lp = np.where(np.isfinite(lp_end), lp_end, -np.inf)
    best_i = int(np.argmax(finite_lp)) if np.any(np.isfinite(finite_lp)) else 0
    s_ref = _numenomics_rademacher_scale(oracle, Xh[best_i], rng)
    keep = _numenomics_select_modes(oracle, Xh, lp_end, s_ref, GF=GF)
    if not np.all(np.isfinite(lp_end[keep])):
        lp_end = np.where(np.isfinite(lp_end), lp_end, -1e300)

    # Refine the diagonal scales for up to three discovered modes.
    sds: list[np.ndarray] = []
    for rank_k, i in enumerate(keep):
        if i == best_i:
            sd_k = s_ref.copy()
        elif rank_k < 3:
            sd_k = _numenomics_rademacher_scale(oracle, Xh[i], rng)
        else:
            sd_k = s_ref.copy()
        sds.append(sd_k)

    modes: list[dict[str, Any]] = []
    for k, i in enumerate(keep):
        sd = np.clip(sds[k], sds[0] / 5.0, sds[0] * 5.0) if k > 0 else sds[0].copy()
        mu = Xh[i].copy()
        if D > 128 and len(keep) == 1:
            mu, sd = _numenomics_typical_start(oracle, mu, sd, rng)
            # Mode secants are local. Estimate directions at the new center from W1.
            U_i, lam_i = np.zeros((D, 0)), np.zeros(0)
        else:
            U_i, lam_i = _numenomics_dplr_from_pairs(Sh[i], Yh[i], sd)
        modes.append({"mu": mu, "lp": float(lp_end[i]), "s": sd, "U": U_i, "lam": lam_i})
    B = len(modes)

    logmass = np.array([m["lp"] for m in modes], dtype=np.float64)
    logmass = logmass - logmass.max()
    rm_bar = np.exp(logmass)
    rm_bar = np.maximum(rm_bar / rm_bar.sum(), 0.25 / float(B))
    rm_bar = rm_bar / rm_bar.sum()

    if B == 1:
        # Unimodal / hierarchical / regression: single adaptive typical-set chart
        charts = [modes[0]]
        r_host = np.array([1.0], dtype=np.float64)
    else:
        # Multimodal: symmetric mixture-barycenter bridge chart 0 (`none`) + mode charts 1..B.
        # Equal mode chart weights keep the matched reflection orbit unbiased even when true
        # mode masses are asymmetric and local barriers are insurmountable.
        mu_bar = np.sum(rm_bar[:, None] * np.stack([m["mu"] for m in modes], axis=0), axis=0)
        var_bar = np.sum(
            rm_bar[:, None] * np.stack([(m["mu"] - mu_bar) ** 2 + m["s"] ** 2 for m in modes], axis=0),
            axis=0,
        )
        broad = {
            "mu": mu_bar,
            "lp": float(np.max([m["lp"] for m in modes])),
            "s": np.clip(1.35 * np.sqrt(np.maximum(var_bar, 1e-8)), 1e-3, 1e2),
            "U": np.zeros((D, 0), dtype=np.float64),
            "lam": np.zeros(0, dtype=np.float64),
        }
        charts = [broad] + modes
        w0 = 0.04
        rm_r = np.full(B, 1.0 / float(B), dtype=np.float64)
        r_host = np.concatenate([[w0], (1.0 - w0) * rm_r])

    n_ch = len(charts)
    mu_all, s_all, U_all, lam_all, harm_const, r_all, log_rmode_minus_r_all = _pack_chart_tables(charts, r_host, D)

    # ---------------- M1c: pilot PSIS gate (+ gentle inflation if k_hat > 0.3) ----------------
    def _host_harm_logpdf(theta_arr: np.ndarray, j: int) -> np.ndarray:
        z = (theta_arr - mu_all[j]) / s_all[j]
        quad = np.sum(z * z, axis=1)
        if np.any(np.abs(U_all[j]) > 0):
            az = z @ U_all[j]
            quad = quad + np.sum((lam_all[j] - 1.0)[None, :] * az * az, axis=1)
        return -0.5 * quad + harm_const[j] - 0.5 * D * math.log(2.0 * math.pi)

    M_pilot = 256
    ch_pilot = rng.choice(n_ch, size=M_pilot, p=r_all[:n_ch])
    z_pilot = rng.standard_normal((M_pilot, D))
    th_pilot = mu_all[ch_pilot] + s_all[ch_pilot] * z_pilot
    lp_pilot, _ = oracle(th_pilot)
    logq = np.logaddexp.reduce(
        [math.log(max(r_all[j], 1e-300)) + _host_harm_logpdf(th_pilot, j) for j in range(n_ch)],
        axis=0,
    )
    khat = _numenomics_psis_khat(lp_pilot - logq)
    radial_f2 = bool(khat > 0.3)
    if radial_f2:
        for ch_idx in range(n_ch):
            mult = 1.35 if (B >= 2 and ch_idx == 0) else 1.20
            charts[ch_idx]["s"] = np.clip(charts[ch_idx]["s"] * mult, 1e-4, 1e2)
        mu_all, s_all, U_all, lam_all, harm_const, r_all, log_rmode_minus_r_all = _pack_chart_tables(charts, r_host, D)

    _t_pilot = _time.perf_counter() - t_start

    # ---------------- Fused XLA multi-window transition kernel ----------------
    R_rungs = 2 if B >= 2 else 1
    beta_host = np.ones(C, dtype=np.float64) if R_rungs == 1 else np.concatenate(
        [np.ones(C // 2, dtype=np.float64), np.full(C - C // 2, 0.35, dtype=np.float64)]
    )
    beta_j = jnp.asarray(beta_host)
    beta_col_j = jnp.asarray(beta_host[:, None])
    c1mb_half_j = jnp.asarray((1.0 - beta_host) * 0.5)
    n_cold = int(np.sum(beta_host == 1.0))
    cold_idx = jnp.asarray(np.flatnonzero(beta_host == 1.0).astype(np.int32))
    L = _NUME_L
    K_CHUNK = _NUME_K_CHUNK
    arC = jnp.asarray(np.arange(C, dtype=np.int32))
    arB = jnp.asarray(np.arange(_NUME_BMAX, dtype=np.int32))
    s_slots = jnp.asarray(np.arange(L + 1, dtype=np.int32)[:, None])
    k_steps = jnp.asarray(np.arange(L, dtype=np.int32))

    _partner_host = []
    for _parity in (0, 1):
        _half = C // 2
        _off = 0 if _parity == 0 else _half // 2
        _p = np.empty(C, dtype=np.int32)
        _p[:_half] = _half + ((np.arange(_half)) + _off) % _half
        _p[_half:] = (np.arange(_half) - _off) % _half
        _partner_host.append(_p)
    partner_table_j = jnp.asarray(np.stack(_partner_host, axis=0), dtype=jnp.int32)

    lp_and_grad_batch = oracle.vg

    def _u_proj(U_b, v_b):
        return jnp.sum(U_b * v_b[:, :, None], axis=1)

    def _u_lift(U_b, a_b):
        return jnp.sum(U_b * a_b[:, None, :], axis=2)

    def harm_of(theta_b, chart_b, mu_b, s_b, U_b, lam_b, hc_arr):
        z = (theta_b - mu_b) / s_b
        az = _u_proj(U_b, z)
        quad = jnp.sum(z * z, axis=1) + jnp.sum((lam_b - 1.0) * az * az, axis=1)
        return -0.5 * quad + hc_arr[chart_b]

    def step_window(
        th_w,
        lp_w,
        g_w,
        ch_w,
        key_w,
        h_w,
        eta_h,
        parity_w,
        mu_j,
        s_j,
        U_j,
        lam_j,
        hc_j,
        r_j,
        log_rmode_minus_r_j,
    ):
        key_w, k_row, k_jmp, k_deo = jax.random.split(key_w, 4)

        # ---- 1. Fused reversible ROW-MHMC window (single scan of length L) ----
        kp, kj, ku, ka = jax.random.split(k_row, 4)
        pz0 = jax.random.normal(kp, (C, D), dtype=jnp.float64)
        J = jax.random.randint(kj, (C,), 0, L + 1).astype(jnp.int32)
        u_sel = jax.random.uniform(ku, (C,), dtype=jnp.float64)
        u_acc = jax.random.uniform(ka, (C,), dtype=jnp.float64)

        mu = mu_j[ch_w]
        s = s_j[ch_w]
        U = U_j[ch_w]
        lam = lam_j[ch_w]

        lam_m1 = lam - 1.0
        sq = jnp.sqrt(lam)
        hh = h_w * sq
        c_trig = jnp.cos(hh)
        sh = jnp.sin(hh)
        sn_p = sh / sq
        dc_p = -sq * sh
        bs = beta_col_j * s
        cos_h = jnp.cos(h_w)
        sin_h = jnp.sin(h_w)

        z0 = (th_w - mu) / s
        az0 = _u_proj(U, z0)
        zp0 = z0 - _u_lift(U, az0)
        quad0 = jnp.sum(zp0 * zp0, axis=1) + jnp.sum(lam * az0 * az0, axis=1)
        H0 = -(beta_j * lp_w) + c1mb_half_j * quad0 + 0.5 * jnp.sum(pz0 * pz0, axis=1)

        def split_scan_step(st_carry, k_idx):
            z_b, pz_b, g_b, z_f, pz_f, g_f = st_carry
            is_back = k_idx < J
            is_back_col = is_back[:, None]
            sign = jnp.where(is_back, -1.0, 1.0)
            sign_col = sign[:, None]
            z_cur = jnp.where(is_back_col, z_b, z_f)
            pz_cur = jnp.where(is_back_col, pz_b, pz_f)
            g_cur = jnp.where(is_back_col, g_b, g_f)

            sn_s = sign_col * sn_p
            dc_s = sign_col * dc_p
            az = _u_proj(U, z_cur)
            lamz = z_cur + _u_lift(U, lam_m1 * az)
            pz1 = pz_cur + (0.5 * h_w) * sign_col * (bs * g_cur + beta_col_j * lamz)
            ap = _u_proj(U, pz1)
            zp = z_cur - _u_lift(U, az)
            pp = pz1 - _u_lift(U, ap)
            par_z = c_trig * az + sn_s * ap
            par_p = dc_s * az + c_trig * ap
            perp_z_new = cos_h * zp + sin_h * (sign_col * pp)
            perp_p_new = -sin_h * (sign_col * zp) + cos_h * pp
            z1 = perp_z_new + _u_lift(U, par_z)
            pz_mid = perp_p_new + _u_lift(U, par_p)
            th1 = mu + s * z1
            lp1, g1 = lp_and_grad_batch(th1)
            lamz1 = z1 + _u_lift(U, lam_m1 * par_z)
            pz2 = pz_mid + (0.5 * h_w) * sign_col * (bs * g1 + beta_col_j * lamz1)
            quad1 = jnp.sum(perp_z_new * perp_z_new, axis=1) + jnp.sum(lam * par_z * par_z, axis=1)
            H1_raw = -(beta_j * lp1) + c1mb_half_j * quad1 + 0.5 * jnp.sum(pz2 * pz2, axis=1)
            ok1 = (
                jnp.isfinite(H1_raw)
                & jnp.isfinite(lp1)
                & jnp.all(jnp.isfinite(z1), axis=1)
                & jnp.all(jnp.isfinite(pz2), axis=1)
            )
            H1 = jnp.where(ok1, H1_raw, jnp.inf)
            next_carry = (
                jnp.where(is_back_col, z1, z_b),
                jnp.where(is_back_col, pz2, pz_b),
                jnp.where(is_back_col, g1, g_b),
                jnp.where(is_back_col, z_f, z1),
                jnp.where(is_back_col, pz_f, pz2),
                jnp.where(is_back_col, g_f, g1),
            )
            return next_carry, (z1, lp1, g1, H1)

        _, (Z_out, LP_out, G_out, H_out) = jax.lax.scan(
            split_scan_step, (z0, pz0, g_w, z0, pz0, g_w), k_steps
        )
        J_row = J[None, :]
        perm = jnp.where(s_slots <= J_row, J_row - s_slots, s_slots)
        Zst = jnp.take_along_axis(jnp.concatenate([z0[None], Z_out], axis=0), perm[:, :, None], axis=0)
        LPst = jnp.take_along_axis(jnp.concatenate([lp_w[None], LP_out], axis=0), perm, axis=0)
        Gst = jnp.take_along_axis(jnp.concatenate([g_w[None], G_out], axis=0), perm[:, :, None], axis=0)
        Hst = jnp.take_along_axis(jnp.concatenate([H0[None], H_out], axis=0), perm, axis=0)

        H_min = jnp.min(Hst, axis=0, keepdims=True)
        w = jax.nn.softmax(-(Hst - H_min), axis=0)
        Z_clean = jnp.where(jnp.isfinite(Zst), jnp.clip(Zst, -1e6, 1e6), 0.0)
        zbar = jnp.sum(w[:, :, None] * Z_clean, axis=0)
        rms = jnp.sqrt(jnp.sum(w * jnp.sum((Z_clean - zbar[None]) ** 2, axis=2), axis=0) / float(D)) + 1e-12
        Uf = (Z_clean - zbar[None]) / rms[None, :, None]
        Uf_c = jnp.transpose(Uf, (1, 0, 2))
        Gf = jnp.transpose(jnp.matmul(Uf_c, jnp.swapaxes(Uf_c, 1, 2)), (1, 2, 0)) / float(D)
        Pmat = w[None, :, :] * jnp.clip(1.0 - _NUME_ETA * Gf, 0.2, 2.0)
        Zn = jnp.sum(Pmat, axis=1)
        PJ = jnp.take_along_axis(Pmat, J[None, None, :], axis=0)[0]
        cum = jnp.cumsum(PJ, axis=0)
        cum = cum / jnp.maximum(cum[-1:, :], 1e-300)
        l_idx = jnp.clip(jnp.sum(cum < u_sel[None, :], axis=0), 0, L).astype(jnp.int32)
        log_alpha = jnp.log(Zn[J, arC] + 1e-300) - jnp.log(Zn[l_idx, arC] + 1e-300)
        acc = (
            (jnp.log(jnp.maximum(u_acc, 1e-300)) < log_alpha)
            & (w[l_idx, arC] > 0.0)
            & jnp.isfinite(Hst[l_idx, arC])
        )
        moved = acc & (l_idx != J)
        z_sel = Zst[l_idx, arC]
        th_w = jnp.where(acc[:, None], mu + s * z_sel, th_w)
        lp_w = jnp.where(acc, LPst[l_idx, arC], lp_w)
        g_w = jnp.where(acc[:, None], Gst[l_idx, arC], g_w)

        # Monotonic off-origin trajectory energy conservation statistic for h adaptation
        h_stat = jnp.mean(jnp.exp(jnp.clip(H0[None, :] - H_out, -60.0, 0.0)), axis=0)
        h_cold = jnp.mean(h_stat[cold_idx])
        h_cand = jnp.clip(h_w * jnp.exp(eta_h * (h_cold - 0.72)), 5e-3, 1.0)
        h_next = jnp.where(eta_h > 0.0, h_cand, h_w)

        if n_ch >= 3:
            # ---- 2. Bridged-mixture alternating frozen affine reflection jump ----
            # Matches `FrozenReflection.Charts.bridged_mixture_invariant`:
            # - Bridge chart 0 (`none`) has exact self-loop q(0, 0) = 1.
            # - Mode charts 1..B jump to b != a in 1..B with probability r_b / (R_mode - r_a).
            # - Alternating exact involutions with |det J| = 1:
            #   even parity -> central point reflection `mu_a + mu_b - x`,
            #   odd parity  -> Householder bisector reflection `x - 2 ((x - m).v / ||v||^2) v`.
            # - Tempered MH log-acceptance:
            #   beta * Δlog p + (1 - beta) * Δharm + log(R_mode - r_a) - log(R_mode - r_b).
            kb, ka_j = jax.random.split(k_jmp, 2)
            is_mode = ch_w > 0
            probs = jnp.where((arB[None, :] == 0) | (arB[None, :] == ch_w[:, None]), 0.0, r_j[None, :])
            cum_p = jnp.cumsum(probs, axis=1)
            cum_p = cum_p / jnp.maximum(cum_p[:, -1:], 1e-300)
            u_b = jax.random.uniform(kb, (C, 1), dtype=jnp.float64)
            b_mode = jnp.clip(jnp.sum(cum_p <= u_b, axis=1), 1, n_ch - 1).astype(jnp.int32)
            b = jnp.where(is_mode, b_mode, ch_w)

            mu_a, s_a, U_a, lam_a = mu_j[ch_w], s_j[ch_w], U_j[ch_w], lam_j[ch_w]
            mu_b, s_b, U_b, lam_b = mu_j[b], s_j[b], U_j[b], lam_j[b]

            th_point = mu_a + mu_b - th_w
            v_ab = mu_b - mu_a
            v_norm2 = jnp.sum(v_ab * v_ab, axis=1, keepdims=True)
            m_ab = 0.5 * (mu_a + mu_b)
            proj_coeff = jnp.where(
                v_norm2 > 1e-30,
                2.0 * jnp.sum((th_w - m_ab) * v_ab, axis=1, keepdims=True) / jnp.maximum(v_norm2, 1e-30),
                0.0,
            )
            th_hyper = th_w - proj_coeff * v_ab
            use_hyper = (parity_w & 1) == 1
            th_refl = jnp.where(use_hyper, th_hyper, th_point)
            th_p = jnp.where(is_mode[:, None], th_refl, th_w)

            lp_p, g_p = lp_and_grad_batch(th_p)
            harm_a = harm_of(th_w, ch_w, mu_a, s_a, U_a, lam_a, hc_j)
            harm_b = harm_of(th_p, b, mu_b, s_b, U_b, lam_b, hc_j)
            log_alpha_j = (
                beta_j * (lp_p - lp_w)
                + (1.0 - beta_j) * (harm_b - harm_a)
                + log_rmode_minus_r_j[ch_w]
                - log_rmode_minus_r_j[b]
            )
            valid_b = is_mode & (b > 0) & (b != ch_w) & (r_j[b] > 0.0) & jnp.isfinite(lp_p)
            acc_j = valid_b & (
                jnp.log(jnp.maximum(jax.random.uniform(ka_j, (C,), dtype=jnp.float64), 1e-300)) < log_alpha_j
            )
            th_w = jnp.where(acc_j[:, None], th_p, th_w)
            lp_w = jnp.where(acc_j, lp_p, lp_w)
            g_w = jnp.where(acc_j[:, None], g_p, g_w)
            ch_w = jnp.where(acc_j, b, ch_w)

        if R_rungs >= 2:
            # ---- 3. DEO residual-PT swap (0 oracle calls) ----
            partner = partner_table_j[parity_w & 1]
            mu_d, s_d, U_d, lam_d = mu_j[ch_w], s_j[ch_w], U_j[ch_w], lam_j[ch_w]
            harm_d = harm_of(th_w, ch_w, mu_d, s_d, U_d, lam_d, hc_j)
            Rc = lp_w - harm_d
            log_alpha_d = (beta_j - beta_j[partner]) * (Rc[partner] - Rc)
            u_half = jax.random.uniform(k_deo, (C // 2,), dtype=jnp.float64)
            u_ext = jnp.concatenate([u_half, u_half])
            acc_d = jnp.log(jnp.maximum(u_ext[jnp.minimum(arC, partner)], 1e-300)) < log_alpha_d
            th_w = jnp.where(acc_d[:, None], th_w[partner], th_w)
            lp_w = jnp.where(acc_d, lp_w[partner], lp_w)
            g_w = jnp.where(acc_d[:, None], g_w[partner], g_w)
            ch_w = jnp.where(acc_d, ch_w[partner], ch_w)

        acc_cold_n = jnp.sum(acc[cold_idx].astype(jnp.float64))
        mov_cold_n = jnp.sum(moved[cold_idx].astype(jnp.float64))
        return (
            (th_w, lp_w, g_w, ch_w, key_w, h_next),
            (th_w[cold_idx], g_w[cold_idx], ch_w[cold_idx], acc_cold_n, mov_cold_n, h_cold),
        )

    @jax.jit
    def run_chunk(
        theta_in,
        lp_in,
        g_in,
        chart_in,
        key_in,
        h_in,
        eta_h_j,
        parity0_j,
        mu_j,
        s_j,
        U_j,
        lam_j,
        hc_j,
        r_j,
        log_rmode_minus_r_j,
    ):
        init_state = (theta_in, lp_in, g_in, chart_in, key_in, h_in)

        def _chunk_scan_step(state_c, w_off):
            return step_window(
                *state_c,
                eta_h_j,
                (parity0_j + w_off) & 1,
                mu_j,
                s_j,
                U_j,
                lam_j,
                hc_j,
                r_j,
                log_rmode_minus_r_j,
            )

        return jax.lax.scan(_chunk_scan_step, init_state, jnp.arange(K_CHUNK, dtype=jnp.int32))

    # ---------------- Initialization on z0 ~ N(0, I_D) ----------------
    chart_np = rng.choice(n_ch, size=C, p=r_all[:n_ch]).astype(np.int32)
    z_init = rng.standard_normal((C, D))
    if radial_f2 and n_ch >= 2:
        broad_mask = chart_np == 0
        if np.any(broad_mask):
            z_init[broad_mask] = _radial_f2_inflate(z_init[broad_mask])
    theta_np = mu_all[chart_np] + s_all[chart_np] * z_init
    lp_np, g_np = oracle(theta_np)
    chart = jnp.asarray(chart_np, dtype=jnp.int32)
    theta = jnp.asarray(theta_np, dtype=jnp.float64)
    lp = jnp.asarray(lp_np, dtype=jnp.float64)
    g = jnp.asarray(g_np, dtype=jnp.float64)

    mu_j = jnp.asarray(mu_all)
    s_j = jnp.asarray(s_all)
    U_j = jnp.asarray(U_all)
    lam_j = jnp.asarray(lam_all)
    hc_j = jnp.asarray(harm_const)
    r_j = jnp.asarray(r_all)
    log_rmode_minus_r_j = jnp.asarray(log_rmode_minus_r_all)

    key = jax.random.PRNGKey(int(seed) & 0x7FFFFFFF)
    h0 = 0.35 if D <= 128 else max(0.18, 0.35 * (128.0 / D) ** 0.25)
    h_j = jnp.asarray(h0, dtype=jnp.float64)
    calls_per_win = L + (1 if n_ch >= 3 else 0)
    total_chunk_calls = 0

    # ---------------- Warmup Stage W1: enter typical set & collect draws ----------------
    w1_etas = (0.50, 0.35, 0.25, 0.20)[:_NUME_W1_CHUNKS]
    w1_th_list: list[np.ndarray] = []
    w1_g_list: list[np.ndarray] = []
    w1_ch_list: list[np.ndarray] = []
    _chunk_times: list[float] = []
    parity_ctr = 0
    _compile_s = 0.0
    if hasattr(run_chunk, "lower"):
        _tc_jit0 = _time.perf_counter()
        run_chunk_exec = run_chunk.lower(
            theta,
            lp,
            g,
            chart,
            key,
            h_j,
            jnp.asarray(w1_etas[0] if w1_etas else 0.0, dtype=jnp.float64),
            jnp.asarray(0, dtype=jnp.int32),
            mu_j,
            s_j,
            U_j,
            lam_j,
            hc_j,
            r_j,
            log_rmode_minus_r_j,
        ).compile()
        _compile_s = _time.perf_counter() - _tc_jit0
    else:
        run_chunk_exec = run_chunk

    for c_idx, eta_val in enumerate(w1_etas):
        _tc0 = _time.perf_counter()
        (theta, lp, g, chart, key, h_j), (th_c, g_c, ch_c, _, _, _) = run_chunk_exec(
            theta,
            lp,
            g,
            chart,
            key,
            h_j,
            jnp.asarray(eta_val, dtype=jnp.float64),
            jnp.asarray(parity_ctr & 1, dtype=jnp.int32),
            mu_j,
            s_j,
            U_j,
            lam_j,
            hc_j,
            r_j,
            log_rmode_minus_r_j,
        )
        th_c.block_until_ready()
        _chunk_times.append(round(_time.perf_counter() - _tc0, 4))
        total_chunk_calls += 1
        parity_ctr += K_CHUNK
        if c_idx >= _NUME_W1_CHUNKS // 2:
            th_h, g_h, ch_h = jax.device_get((th_c, g_c, ch_c))
            w1_th_list.append(np.asarray(th_h, dtype=np.float64).reshape(-1, D))
            w1_g_list.append(np.asarray(g_h, dtype=np.float64).reshape(-1, D))
            w1_ch_list.append(np.asarray(ch_h, dtype=np.int32).reshape(-1))

    # ---------------- Typical-Set Metric & Score-Fisher DPLR Polish ----------------
    Theta_w = np.concatenate(w1_th_list, axis=0)
    G_w = np.concatenate(w1_g_list, axis=0)
    Chart_w = np.concatenate(w1_ch_list, axis=0)

    if B == 1:
        mu_typ, s_typ, U_typ, lam_typ = _numenomics_typical_chart(
            Theta_w,
            G_w,
            charts[0]["s"],
            n_ind_chains=n_cold,
            update_mu=True,
            mu_prev=charts[0]["mu"],
            allow_soft_cov=True,
        )
        charts[0] = {"mu": mu_typ, "lp": charts[0]["lp"], "s": s_typ, "U": U_typ, "lam": lam_typ}
    else:
        for k_mode in range(1, n_ch):
            mask_k = Chart_w == k_mode
            if int(np.sum(mask_k)) >= 64:
                mu_k, s_k_w1, _, _ = _numenomics_typical_chart(
                    Theta_w[mask_k],
                    G_w[mask_k],
                    charts[k_mode]["s"],
                    n_ind_chains=max(8, n_cold // B),
                    update_mu=False,
                    mu_prev=charts[k_mode]["mu"],
                    allow_soft_cov=False,
                )
                # Gently shrink W1 typical-set scale toward mode Hessian scale and refit
                # deterministic secant DPLR in the updated s_k basis so cross-mode jumps stay aligned.
                s_k = np.exp(0.70 * np.log(charts[k_mode]["s"]) + 0.30 * np.log(s_k_w1))
                orig_idx = keep[k_mode - 1]
                U_use, lam_use = _numenomics_dplr_from_pairs(Sh[orig_idx], Yh[orig_idx], s_k)
                charts[k_mode] = {"mu": mu_k, "lp": charts[k_mode]["lp"], "s": s_k, "U": U_use, "lam": lam_use}
        mu_bar = np.sum(rm_bar[:, None] * np.stack([charts[k + 1]["mu"] for k in range(B)], axis=0), axis=0)
        var_bar = np.sum(
            rm_bar[:, None] * np.stack([(charts[k + 1]["mu"] - mu_bar) ** 2 + charts[k + 1]["s"] ** 2 for k in range(B)], axis=0),
            axis=0,
        )
        charts[0]["mu"] = mu_bar
        charts[0]["s"] = np.clip(1.35 * np.sqrt(np.maximum(var_bar, 1e-8)), 1e-3, 1e2)

    # Freeze chart tables for W2 and Production (same shapes -> ZERO XLA recompilation!)
    mu_all, s_all, U_all, lam_all, harm_const, r_all, log_rmode_minus_r_all = _pack_chart_tables(charts, r_host, D)
    mu_j = jnp.asarray(mu_all)
    s_j = jnp.asarray(s_all)
    U_j = jnp.asarray(U_all)
    lam_j = jnp.asarray(lam_all)
    hc_j = jnp.asarray(harm_const)
    r_j = jnp.asarray(r_all)
    log_rmode_minus_r_j = jnp.asarray(log_rmode_minus_r_all)

    # ---------------- Warmup Stage W2: adapt ONLY h under frozen charts ----------------
    w2_etas = (0.35, 0.18)[:_NUME_W2_CHUNKS]
    _w2_times: list[float] = []
    for eta_val in w2_etas:
        _tc0 = _time.perf_counter()
        (theta, lp, g, chart, key, h_j), (th_c, _, _, _, _, _) = run_chunk_exec(
            theta,
            lp,
            g,
            chart,
            key,
            h_j,
            jnp.asarray(eta_val, dtype=jnp.float64),
            jnp.asarray(parity_ctr & 1, dtype=jnp.int32),
            mu_j,
            s_j,
            U_j,
            lam_j,
            hc_j,
            r_j,
            log_rmode_minus_r_j,
        )
        th_c.block_until_ready()
        dt_c = _time.perf_counter() - _tc0
        _w2_times.append(dt_c)
        _chunk_times.append(round(dt_c, 4))
        total_chunk_calls += 1
        parity_ctr += K_CHUNK

    # Freeze h strictly before stationary production
    h_final = float(jax.device_get(h_j))
    h_frozen_j = jnp.asarray(h_final, dtype=jnp.float64)
    eta_zero_j = jnp.asarray(0.0, dtype=jnp.float64)
    t_chunk = max(float(np.median(_w2_times)) if _w2_times else 0.05, 1e-4)
    t_win = t_chunk / float(K_CHUNK)
    _t_burn = _time.perf_counter() - t_start

    # Fixed production schedule. Slow devices run the same number of transitions.
    _t_prod0 = _time.perf_counter()
    n_prod_chunks = 32 if B >= 2 else 24
    rec_chunks: list[np.ndarray] = []
    acc_total = 0.0
    mov_total = 0.0
    for _ in range(n_prod_chunks):
        (theta, lp, g, chart, key, h_frozen_j), (th_c, _, _, acc_c, mov_c, _) = run_chunk_exec(
            theta,
            lp,
            g,
            chart,
            key,
            h_frozen_j,
            eta_zero_j,
            jnp.asarray(parity_ctr & 1, dtype=jnp.int32),
            mu_j,
            s_j,
            U_j,
            lam_j,
            hc_j,
            r_j,
            log_rmode_minus_r_j,
        )
        th_h, acc_h, mov_h = jax.device_get((th_c, acc_c, mov_c))
        rec_chunks.append(np.asarray(th_h, dtype=np.float64))  # (K_CHUNK, n_cold, D)
        acc_total += float(np.sum(acc_h))
        mov_total += float(np.sum(mov_h))
        total_chunk_calls += 1
        parity_ctr += K_CHUNK

    _sample_s = _time.perf_counter() - _t_prod0
    W_prod = len(rec_chunks) * K_CHUNK
    if rec_chunks:
        # Stack to (W_prod, n_cold, D), thin evenly across windows if total draws > cap
        all_win = np.concatenate(rec_chunks, axis=0)
        stride = max(1, int(math.ceil((W_prod * n_cold) / float(_NUME_MAX_KEPT_DRAWS))))
        kept_win = all_win[::stride] if (W_prod // stride) >= 32 else all_win
        chains = np.ascontiguousarray(np.transpose(kept_win, (1, 0, 2)))  # (n_cold, W_kept, D)
    else:
        chains = np.empty((n_cold, 0, D), dtype=np.float64)
    draws = chains.reshape(-1, D)

    total_windows = total_chunk_calls * K_CHUNK
    total_oracle_calls = oracle.calls + total_windows * calls_per_win
    total_oracle_rows = oracle.rows + total_windows * calls_per_win * C

    meta = {
        "method_id": "numenomics_gpu_t4",
        "dim": D,
        "n_modes_B": B,
        "n_charts": n_ch,
        "chart_weights_r": [float(x) for x in r_all[:n_ch]],
        "mode_lps": [float(m["lp"]) for m in modes],
        "dplr_ranks": [int(ch["lam"].size) for ch in charts],
        "pilot_khat": float(khat),
        "radial_f2": radial_f2,
        "oracle_calls": int(total_oracle_calls),
        "oracle_rows": int(total_oracle_rows),
        "L": L,
        "k_chunk": K_CHUNK,
        "h_final": h_final,
        "rungs": R_rungs,
        "beta_ladder": [float(x) for x in np.unique(beta_host)],
        "n_cold_chains": n_cold,
        "windows_prod": W_prod,
        "windows_kept": int(chains.shape[1]),
        "prod_accept_cold": acc_total / max(n_cold * W_prod, 1),
        "prod_move_cold": mov_total / max(n_cold * W_prod, 1),
        "seconds_per_window_burn": float(t_win),
        "chunk_times_s": _chunk_times,
        "t_m1": float(_t_m1),
        "t_pilot": float(_t_pilot),
        "t_burn": float(_t_burn),
        "compile_s": float(_compile_s),
        "warmup_s": float(max(0.0, _t_burn - _compile_s)),
        "sample_s": float(_sample_s),
        "elapsed_s": float(_time.perf_counter() - t_start),
        "draws_finite": bool(np.all(np.isfinite(draws))) if draws.size else False,
    }
    print("numenomics_gpu_t4 meta:", json.dumps(meta), flush=True)
    return draws, chains, meta


def _run_numenomics_gpu_t4(
    target: Any,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 0,
    n_samples: int = 1024,
    *,
    measure_warm: bool = False,
):
    """Runner matching _POSTERIOR_RUNNER_FNS signatures. t_start BEFORE compile."""
    del n_chains, n_warmup, n_samples, measure_warm
    _ensure_jax_imports()
    jax.config.update("jax_enable_x64", True)
    t_start = time.perf_counter()
    lp_fn = make_jax_log_density(target, dtype="float64")
    draws, chains, _meta = _numenomics_gpu_t4_core(lp_fn, int(target.dim), int(seed), t_start=t_start)
    total_s = float(time.perf_counter() - t_start)
    timing = {
        "compile_s": float(_meta.get("compile_s", 0.0)),
        "warmup_s": float(_meta.get("warmup_s", 0.0)),
        "sample_s": float(_meta.get("sample_s", 0.0)),
        "total_s": total_s,
    }
    return draws, chains, total_s, None, timing



_POSTERIOR_RUNNER_FNS = {
    "blackjax_nuts_t4": _run_blackjax_nuts_t4,
    "jax_hmc_baseline_fp32": _run_jax_hmc_fp32,
    "spatial_jit_km_hmc": _run_paper02_spatial_jit_km,
    "speculative_parallel_hmc": _run_paper11_speculative_hmc,
    "numenomics_gpu_t4": _run_numenomics_gpu_t4,
}


def _select_target(req: dict[str, Any]) -> Any:
    tgts = build_gpu_t4_targets(scale="t4")
    if req.get("case_id"):
        return next(t for t in tgts if t.case_id == req["case_id"])
    return tgts[int(req["case_idx"])]


def _execute_cold_worker_mode(worker_req_path: Path) -> int:
    """Execute one isolated cold-cache posterior worker replicate (strictly 1 execution for cold timing)."""
    _ensure_jax_imports()
    req = json.loads(worker_req_path.read_text(encoding="utf-8"))
    mode = str(req.get("mode", "posterior"))
    if mode == "invariance_gate":
        seed = int(req["seed"])
        out_meta = Path(req["out_meta"])
        tgt = _select_target(req)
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
    seed = int(req["seed"])
    out_npz = Path(req["out_npz"])
    out_meta = Path(req["out_meta"])
    measure_warm = bool(req.get("measure_warm", False))

    tgt = _select_target(req)
    if method_id in {"blackjax_nuts_t4", "jax_hmc_baseline_fp32", "speculative_parallel_hmc"}:
        _ensure_blackjax()
    fn = _POSTERIOR_RUNNER_FNS[method_id]
    run_out = fn(tgt, seed, measure_warm=measure_warm)
    draws, chains, inner_cold_s, warm_wall_s = run_out[:4]
    timing_breakdown = run_out[4] if len(run_out) > 4 and isinstance(run_out[4], dict) else {}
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
                "compile_s": timing_breakdown.get("compile_s"),
                "warmup_s": timing_breakdown.get("warmup_s"),
                "sample_s": timing_breakdown.get("sample_s"),
                "total_s": timing_breakdown.get("total_s", float(inner_cold_s)),
            }
        ),
        encoding="utf-8",
    )
    return 0


def run_gpu_posterior(
    gpu_meta: dict[str, Any],
    *,
    case_ids: list[str] | None = None,
    method_ids: list[str] | None = None,
    n_reps: int = 8,
) -> list[dict[str, Any]]:
    all_targets = build_gpu_t4_targets(scale="t4")
    known = [t.case_id for t in all_targets]
    if case_ids is not None:
        unknown = [c for c in case_ids if c not in known]
        if unknown:
            raise SystemExit(f"unknown --cases {unknown}; valid: {known}")
    sel = [(i, t) for i, t in enumerate(all_targets) if case_ids is None or t.case_id in case_ids]
    targets = [t for _, t in sel]
    full_idx = [i for i, _ in sel]
    # ONLY selected cases are built/scored (stage isolation: no val/holdout leakage in Stage A)
    base_case_specs = [t.build_case_spec() for t in targets]
    referee_cache: dict[str, Any] = {}

    # Every replicate executes inside a fresh isolated cold-cache subprocess via `run_cold_subprocess`
    # so `wall_seconds` is parent-measured cold-cache wall time (matching the Slice 2 verifier).
    gpu_lbl = _gpu_device_label(gpu_meta)
    runners = [
        (
            "blackjax_nuts_t4",
            "baseline",
            "fp32",
            "cold",
            "whitebox",
            f"Window-adapted BlackJAX NUTS (diagonal mass matrix, 4 vmap chains x 400 warmup + 400 samples, fp32) on {gpu_lbl}.",
            False,
        ),
        (
            "jax_hmc_baseline_fp32",
            "baseline",
            "fp32",
            "cold",
            "whitebox",
            f"Window-adapted JAX/BlackJAX HMC (10 leapfrog steps, 4 vmap chains, fp32) on {gpu_lbl}.",
            False,
        ),
        (
            "spatial_jit_km_hmc",
            "contender",
            "mixed_bf16_fp64",
            "cold",
            "whitebox",
            f"Paper 02: Reversible Spatial-JIT Krylov-Magnus + bf16-force / fp64-state HMC on {gpu_lbl}.",
            True,
        ),
        (
            "speculative_parallel_hmc",
            "contender",
            "fp64",
            "cold",
            "whitebox",
            f"Paper 11: Speculative parallel-in-time exact HMC (K=8 subsampled draft + batched GPU verify) on {gpu_lbl}.",
            False,
        ),
        (
            "numenomics_gpu_t4",
            "contender",
            "fp64",
            "cold",
            "whitebox",
            f"Numenomics single-oracle lockstep contender (one batched fp64 vmap(value_and_grad), C=64; L-BFGS multi-start + ROW-MHMC/DEO, <=4096 kept draws) on {gpu_lbl}.",
            False,
        ),
    ]

    if method_ids is not None:
        runners = [r for r in runners if r[0] in method_ids]

    results = []
    for method_id, role, prec, tmode, access, summary, require_invariance in runners:
        print(f"\n=== GPU T4 posterior: {method_id} ===", flush=True)
        subs: list[RunSubmission] = []
        timing_by_case: dict[str, list[dict[str, float | None]]] = {}
        verifier_reports: dict[tuple[str, str] | tuple[str, str, int], StationarityReport] = {}
        method_case_specs = []
        supports_dynamic_warm = method_id in {"blackjax_nuts_t4", "jax_hmc_baseline_fp32"}
        for c_pos, (tgt, spec) in enumerate(zip(targets, base_case_specs)):
            c_idx = full_idx[c_pos]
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
                                    "case_id": tgt.case_id,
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
                            timeout_s=None,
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
                                        "case_id": tgt.case_id,
                                        "seed": seed,
                                        "out_meta": str(g_meta_p),
                                    }
                                ),
                                encoding="utf-8",
                            )
                            g_res = run_cold_subprocess(
                                [sys.executable, str(Path(__file__).resolve()), "--worker-json", str(g_req_p)],
                                timeout_s=None,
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
                        cold_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
                        timing_by_case.setdefault(tgt.case_id, []).append(
                            {
                                "compile_s": cold_meta.get("compile_s"),
                                "warmup_s": cold_meta.get("warmup_s"),
                                "sample_s": cold_meta.get("sample_s"),
                                "total_s": float(c_res.wall_seconds),
                            }
                        )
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
                                        "case_id": tgt.case_id,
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
                                timeout_s=None,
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
            targets_by_case={t.case_id: t for t in targets},
            referee_cache=referee_cache,
            expected_replicates=n_reps,
            timing_by_case=timing_by_case,
        )
        if any(c["ok"] != f"{n_reps}/{n_reps}" for c in payload["metrics"]["cases"]):
            raise ValueError(f"{method_id}: incomplete GPU evaluation")
        if errors := payload["metrics"].get("scoring_errors"):
            raise ValueError(f"{method_id}: fix and rerun incomplete GPU evaluation: {errors}")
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


_POSTERIOR_METHOD_IDS = {
    "blackjax_nuts_t4", "jax_hmc_baseline_fp32", "spatial_jit_km_hmc",
    "speculative_parallel_hmc", "numenomics_gpu_t4",
}
_AMORTIZED_METHOD_IDS = {"per_dataset_hmc_t4", "aegis_amortized_exact"}


def _parse_id_list(text: str | None) -> list[str] | None:
    return [s.strip() for s in text.split(",") if s.strip()] if text else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab GPU T4 benchmark runner.")
    parser.add_argument("--worker-json", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--cases", type=str, default=None, help="comma-separated case_ids (stage isolation)")
    parser.add_argument("--methods", type=str, default=None, help="comma-separated method_ids")
    parser.add_argument("--replicates", type=int, default=8, help="replicates per case (default: 8)")
    parser.add_argument("--skip-amortized", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.worker_json is not None:
        return _execute_cold_worker_mode(args.worker_json)
    case_ids = _parse_id_list(args.cases)
    method_ids = _parse_id_list(args.methods)
    if method_ids is not None:
        unknown = set(method_ids) - _POSTERIOR_METHOD_IDS - _AMORTIZED_METHOD_IDS
        if unknown:
            parser.error(f"unknown --methods {sorted(unknown)}; valid: {sorted(_POSTERIOR_METHOD_IDS | _AMORTIZED_METHOD_IDS)}")
    run_post = method_ids is None or bool(set(method_ids) & _POSTERIOR_METHOD_IDS)
    run_amor = (not args.skip_amortized) and (method_ids is None or bool(set(method_ids) & _AMORTIZED_METHOD_IDS))
    if not run_post and not run_amor:
        parser.error("nothing to run: adjust --methods/--skip-amortized")
    gpu_meta = _gpu_info()
    print("GPU telemetry:", json.dumps(gpu_meta), flush=True)
    runs = []
    if run_post:
        runs.extend(run_gpu_posterior(gpu_meta, case_ids=case_ids, method_ids=method_ids, n_reps=int(args.replicates)))
    if run_amor:
        runs.extend(run_gpu_amortized(gpu_meta))
    bundle = {
        "schema_version": "v3.2-colab-gpu-t4",
        "generated_at": _utc_now(),
        "n_seeds": args.replicates,
        "gpu": gpu_meta,
        "runs": runs,
        "stage_filter": {"cases": case_ids, "methods": method_ids, "skip_amortized": bool(args.skip_amortized)},
    }
    out_path = args.out or OUT_JSON
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nWrote {len(runs)} GPU T4 runs to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
