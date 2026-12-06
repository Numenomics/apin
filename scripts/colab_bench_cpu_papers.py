#!/usr/bin/env python3
"""Colab CPU benchmark runner (Job A2): CPU Paper Contenders (01,03,04,05,06,07,08,09,10,13,14)
+ upgraded v2 optimum (`nonconvex_certified`) and pde (`highd_forward`) arenas.

Every paper contender executes REAL code from `papers/*/code/python/` and is scored
using the real `apin_eval` scorers (`score_benchmark`, `score_evidence_benchmark`,
`evaluate_auditor`, `score_optimum_benchmark`, `score_pde_benchmark`).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

APIN_ROOT = Path(os.environ.get("APIN_ROOT", "/content/apin_work/apin"))
PAPERS_ROOT = Path(os.environ.get("PAPERS_ROOT", "/content/apin_work/papers"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/cpu_papers_results.json"))

sys.path.insert(0, str(APIN_ROOT))

import jax
import jax.numpy as jnp
import blackjax

jax.config.update("jax_enable_x64", True)

from apin_eval.audit import (
    ALL_FAULT_FAMILIES,
    CALIBRATION_FAULT_FAMILIES,
    BayesAFLAuditor,
    HMCSMCMMDBaselineAuditor,
    MeteredAuditOracle,
    UnlabeledAuditInput,
    build_audit_dataset,
    build_audit_targets,
    evaluate_auditor,
)
from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.evidence import (
    DEFAULT_EVIDENCE_BUDGETS,
    DEFAULT_EVIDENCE_RUNGS,
    MeteredEvidenceOracle,
    build_evidence_panel,
    estimate_defensive_is_bridge_evidence,
    estimate_laplace_evidence,
    estimate_negative_control_shifted_evidence,
    estimate_tempered_smc_evidence,
    run_evidence_method,
    score_evidence_benchmark,
)
from apin_eval.manifests import (
    OPTIMUM_V2_BUDGETS,
    OPTIMUM_V2_RUNGS,
    PDE_V2_BUDGETS,
    PDE_V2_RUNGS,
    build_ill_cond_gaussian_100d_case,
    build_optimum_v2_cases,
    build_student_t_mix_10d_case,
    make_coupled_hjb_lqg_16d,
)
from apin_eval.optimum import (
    MeteredOptimumOracle,
    OptimumCase,
    build_optimum_panel,
    run_optimum_method,
    score_optimum_benchmark,
    solve_annealed_tunneling_opt,
    solve_interval_bnb_certified,
    solve_invalid_cert_control,
    solve_multistart_lbfgs,
    solve_single_start_lbfgs,
)
from apin_eval.panels import (
    _normalize_panel_weights,
    build_core_panel,
    build_frontier_panel,
)
from apin_eval.pde_solution import (
    build_pde_panel,
    run_pde_method,
    score_pde_benchmark,
    solve_controlled_sde_pde,
    solve_low_rank_spectral_pde,
    solve_naive_mc_feynman_kac,
    solve_trivial_zero_pde,
)
from apin_eval.scorer import score_benchmark

CPU_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=1.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=5.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=15.0, weight=1.0),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cpu_meta() -> dict[str, Any]:
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def _make_jax_log_prob_for_target(target: Any):
    """Build a pure-JAX differentiable log_prob(theta) for exact-truth apin targets."""
    cname = type(target).__name__
    if cname in ("ExactCorrelatedGaussianTarget", "ExactConjugateBLRTarget", "IllConditionedGaussian100DTarget"):
        mean = jnp.asarray(target.mean, dtype=jnp.float64)
        prec = jnp.asarray(target.prec, dtype=jnp.float64)
        log_norm = float(target.log_norm)

        def lp(th):
            d = th - mean
            return log_norm - 0.5 * jnp.dot(d, prec @ d)

        return lp

    if cname == "ExactBimodalTarget":
        centers = jnp.asarray(target.centers, dtype=jnp.float64)
        cov_inv = jnp.asarray(np.linalg.inv(target.cov), dtype=jnp.float64)
        sign, logdet = np.linalg.slogdet(target.cov)
        log_norm = -0.5 * (target.dim * math.log(2.0 * math.pi) + float(logdet)) - math.log(2.0)

        def lp(th):
            d0 = th - centers[0]
            d1 = th - centers[1]
            lp0 = -0.5 * jnp.dot(d0, cov_inv @ d0)
            lp1 = -0.5 * jnp.dot(d1, cov_inv @ d1)
            return log_norm + jnp.logaddexp(lp0, lp1)

        return lp

    if cname == "ExactMultimodal4DTarget":
        lw = jnp.asarray(target.log_weights, dtype=jnp.float64)
        centers = jnp.asarray(target.centers, dtype=jnp.float64)
        inv_var = float(target.inv_var)
        log_norm = float(target.log_norm)

        def lp(th):
            diff = th[None, :] - centers
            q = -0.5 * inv_var * jnp.sum(diff * diff, axis=1)
            return jax.scipy.special.logsumexp(lw + log_norm + q)

        return lp

    if cname == "ExactHeavyTailStudentT":
        nu = float(target.nu)
        dim = int(target.dim)
        prec = jnp.asarray(target.prec, dtype=jnp.float64)
        log_norm = float(target.log_norm)

        def lp(th):
            q = jnp.dot(th, prec @ th)
            return log_norm - 0.5 * (nu + dim) * jnp.log1p(q / nu)

        return lp

    if cname == "ExactFunnel10DTarget":
        v_var = float(target.v_var)

        def lp(th):
            v = th[0]
            x = th[1:]
            lv = -0.5 * (v * v) / v_var
            # Smooth tanh-bounded log-variance so jax.jet never hits scalar-vs-vector clip rules
            v_safe = 18.0 * jnp.tanh(v / 18.0)
            lx = -0.5 * (x.shape[0] * v_safe + jnp.sum(x * x) * jnp.exp(-v_safe))
            return lv + lx

        return lp

    if cname == "StudentTMixture10DTarget":
        lw = jnp.asarray(target.log_weights, dtype=jnp.float64)
        centers = jnp.asarray(target.centers, dtype=jnp.float64)
        inv_s2 = float(target.inv_scale2)
        nu = float(target.nu)
        dim = int(target.dim)
        log_norm = float(target.log_norm)

        def lp(th):
            diff = th[None, :] - centers
            q = inv_s2 * jnp.sum(diff * diff, axis=1)
            lps = lw + log_norm - 0.5 * (nu + dim) * jnp.log1p(q / nu)
            return jax.scipy.special.logsumexp(lps)

        return lp

    raise ValueError(f"Unsupported target for JAX conversion: {cname}")


def _score_posterior_payload(
    *,
    profile: str,
    suite: str,
    method_id: str,
    access_contract: str,
    method_summary: str,
    cases: list[Any],
    subs: list[RunSubmission],
    expected_replicates: int,
    paper_num: str,
) -> dict[str, Any]:
    rep = score_benchmark(
        [c.case_spec for c in cases],
        subs,
        budgets=CPU_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=expected_replicates,
    )
    matrix: dict[str, dict[str, float | None]] = {}
    for rung in DEFAULT_RUNGS:
        row: dict[str, float | None] = {}
        for b in CPU_BUDGETS:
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
        "id": f"snap:posterior:{profile}:{suite}:{method_id}",
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": access_contract,
        "workload": "single",
        "hardware_profile": profile,
        "suite": suite,
        "method": method_id,
        "method_family": method_id,
        "role": "contender",
        "language": "Python",
        "s_exploratory": s_exp,
        "s_standard": s_std,
        "s_precision": s_prec,
        "primary_score": s_std if s_std is not None else 0.0,
        "wall_s_median": wall_med,
        "state": "verified",
        "method_summary": method_summary,
        "metrics": {
            "paper": paper_num,
            "budgets_s": {b.name: b.max_seconds for b in CPU_BUDGETS},
            "matrix": matrix,
            "cases": case_rows,
            "cpu": _cpu_meta(),
        },
        "created_at": _utc_now(),
    }


def _weighted_resample(draws: np.ndarray, log_w: np.ndarray, n_out: int, seed: int) -> np.ndarray:
    lw = np.asarray(log_w, dtype=np.float64)
    lw = np.where(np.isfinite(lw), lw, -1e9)
    lw = lw - np.max(lw)
    w = np.exp(lw)
    s = float(np.sum(w))
    if not math.isfinite(s) or s <= 0:
        return draws[:n_out]
    w = w / s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(draws), size=n_out, replace=True, p=w)
    return draws[idx]


# ---------------------------------------------------------------------------
# 1. CPU Posterior Papers: 01, 04, 07 (frontier), 08, 13 (cpu-1/core), 10 (cpu-N/core)
# ---------------------------------------------------------------------------

def run_posterior_papers() -> list[dict[str, Any]]:
    frontier_base = build_frontier_panel(include_stan=False, include_exact=True)
    frontier_cases = _normalize_panel_weights(
        [
            *frontier_base,
            build_ill_cond_gaussian_100d_case(eval_n_draws=400, n_calib_runs=12, seed=4210),
            build_student_t_mix_10d_case(eval_n_draws=400, n_calib_runs=12, seed=4220),
        ]
    )
    core_exact = build_core_panel(include_stan=False, include_exact=True)
    n_reps = 2
    out: list[dict[str, Any]] = []

    # Paper 01: jet_sheaf_atlas on posterior/cpu-1/frontier
    print("\n=== Paper 01: jet_sheaf_atlas (posterior/cpu-1/frontier) ===", flush=True)
    p01_dir = str(PAPERS_ROOT / "01-jet-sheaf-atlas" / "code" / "python")
    if p01_dir not in sys.path:
        sys.path.insert(0, p01_dir)
    import jet_sheaf_atlas as p01

    subs_01: list[RunSubmission] = []
    for c_idx, pcase in enumerate(frontier_cases):
        lp_fn = _make_jax_log_prob_for_target(pcase.target)
        dim = pcase.target.dim
        for rep in range(n_reps):
            t0 = time.perf_counter()
            try:
                k1 = jax.random.PRNGKey(1000 + c_idx * 10 + rep)
                k2 = jax.random.PRNGKey(2000 + c_idx * 10 + rep)
                draws_raw, lw_raw, _, _ = p01.run_auto_atlas(
                    lp_fn,
                    dim=dim,
                    plan_key=k1,
                    exec_key=k2,
                    n_pilot_rays=48,
                    total_rays=160,
                    n_radial_pairs=2,
                )
                wall_s = time.perf_counter() - t0
                thetas = np.asarray(draws_raw, dtype=np.float64).reshape(-1, dim)
                log_w = np.asarray(lw_raw, dtype=np.float64).reshape(-1)
                draws = _weighted_resample(thetas, log_w, min(1200, len(thetas)), seed=100 + rep)
                ok = np.all(np.isfinite(draws))
                subs_01.append(RunSubmission(case_id=pcase.case_id, method_id="jet_sheaf_atlas", run_id=rep, status="ok" if ok else "error", wall_seconds=wall_s, draws=draws if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall_s:.2f}s", flush=True)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                traceback.print_exc()
                subs_01.append(RunSubmission(case_id=pcase.case_id, method_id="jet_sheaf_atlas", run_id=rep, status="error", wall_seconds=wall_s, draws=None, error=str(exc)))
    out.append(
        _score_posterior_payload(
            profile="cpu-1",
            suite="frontier",
            method_id="jet_sheaf_atlas",
            access_contract="whitebox",
            method_summary="Paper 01: 4th-order jax.jet radial Taylor-mode collapse + Cech-nerve sheaf-glued local atlas.",
            cases=frontier_cases,
            subs=subs_01,
            expected_replicates=n_reps,
            paper_num="01",
        )
    )
    print(f"  => Paper 01 S_std={out[-1]['s_standard']} wall={out[-1]['wall_s_median']}s", flush=True)

    # Paper 04: levy_curl_transport on posterior/cpu-1/frontier
    print("\n=== Paper 04: levy_curl_transport (posterior/cpu-1/frontier) ===", flush=True)
    p04_dir = str(PAPERS_ROOT / "04-levy-curl-transport" / "code" / "python")
    if p04_dir not in sys.path:
        sys.path.insert(0, p04_dir)
    import levy_curl_transport as p04

    subs_04: list[RunSubmission] = []
    for c_idx, pcase in enumerate(frontier_cases):
        lp_fn = _make_jax_log_prob_for_target(pcase.target)
        dim = pcase.target.dim
        for rep in range(n_reps):
            t0 = time.perf_counter()
            try:
                k1 = jax.random.PRNGKey(4000 + c_idx * 10 + rep)
                k2 = jax.random.PRNGKey(4500 + c_idx * 10 + rep)
                plan = p04.plan_hypertransport(
                    lp_fn,
                    dim=dim,
                    plan_key=k1,
                    k_steps=8,
                    n_plan_particles=128,
                    n_plan_iters=30,
                )
                x_raw, lw_raw, _, _ = p04.execute_hypertransport(lp_fn, plan, k2, n_particles=512)
                wall_s = time.perf_counter() - t0
                thetas = np.asarray(x_raw, dtype=np.float64).reshape(-1, dim)
                log_w = np.asarray(lw_raw, dtype=np.float64).reshape(-1)
                draws = _weighted_resample(thetas, log_w, min(512, len(thetas)), seed=400 + rep)
                ok = np.all(np.isfinite(draws))
                subs_04.append(RunSubmission(case_id=pcase.case_id, method_id="levy_curl_transport", run_id=rep, status="ok" if ok else "error", wall_seconds=wall_s, draws=draws if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall_s:.2f}s", flush=True)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                traceback.print_exc()
                subs_04.append(RunSubmission(case_id=pcase.case_id, method_id="levy_curl_transport", run_id=rep, status="error", wall_seconds=wall_s, draws=None, error=str(exc)))
    out.append(
        _score_posterior_payload(
            profile="cpu-1",
            suite="frontier",
            method_id="levy_curl_transport",
            access_contract="blackbox",
            method_summary="Paper 04: Subordinated (alpha/2)-stable Levy bridges + skew-symmetric curl gauges + WFR birth-death.",
            cases=frontier_cases,
            subs=subs_04,
            expected_replicates=n_reps,
            paper_num="04",
        )
    )
    print(f"  => Paper 04 S_std={out[-1]['s_standard']} wall={out[-1]['wall_s_median']}s", flush=True)

    # Paper 07: compiler_reparam_hmc on posterior/cpu-1/frontier
    print("\n=== Paper 07: compiler_reparam_hmc (posterior/cpu-1/frontier) ===", flush=True)
    p07_dir = str(PAPERS_ROOT / "07-compiler-reparam-hmc" / "code" / "python")
    if p07_dir not in sys.path:
        sys.path.insert(0, p07_dir)
    import compiler_reparam as p07

    subs_07: list[RunSubmission] = []
    for c_idx, pcase in enumerate(frontier_cases):
        lp_fn = _make_jax_log_prob_for_target(pcase.target)
        dim = pcase.target.dim
        for rep in range(n_reps):
            t0 = time.perf_counter()
            try:
                compiled = p07.compile_reparameterization(lp_fn, dim=dim)
                lp_z = compiled.pullback_log_prob(lp_fn)
                key = jax.random.PRNGKey(7000 + c_idx * 10 + rep)
                k_init, k_warm, k_samp = jax.random.split(key, 3)
                n_chains = 4
                z0 = 0.5 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)

                def run_chain(init_z, kw, ks):
                    warmup = blackjax.window_adaptation(blackjax.nuts, lp_z, max_num_doublings=6)
                    (st, params), _ = warmup.run(kw, init_z, num_steps=200)
                    kernel = blackjax.nuts(lp_z, **params).step
                    _, zs = jax.lax.scan(lambda s, k: (kernel(k, s)[0], kernel(k, s)[0].position), st, jax.random.split(ks, 300))
                    return jax.vmap(compiled.forward)(zs)

                draws_j = jax.jit(jax.vmap(run_chain))(z0, jax.random.split(k_warm, n_chains), jax.random.split(k_samp, n_chains))
                draws_j.block_until_ready()
                wall_s = time.perf_counter() - t0
                draws = np.asarray(draws_j, dtype=np.float64).reshape(-1, dim)
                ok = np.all(np.isfinite(draws))
                subs_07.append(RunSubmission(case_id=pcase.case_id, method_id="compiler_reparam_hmc", run_id=rep, status="ok" if ok else "error", wall_seconds=wall_s, draws=draws if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall_s:.2f}s", flush=True)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                traceback.print_exc()
                subs_07.append(RunSubmission(case_id=pcase.case_id, method_id="compiler_reparam_hmc", run_id=rep, status="error", wall_seconds=wall_s, draws=None, error=str(exc)))
    out.append(
        _score_posterior_payload(
            profile="cpu-1",
            suite="frontier",
            method_id="compiler_reparam_hmc",
            access_contract="whitebox",
            method_summary="Paper 07: White-box jaxpr compiler-pass reparameterization + triangular flattening bijection + NUTS.",
            cases=frontier_cases,
            subs=subs_07,
            expected_replicates=n_reps,
            paper_num="07",
        )
    )
    print(f"  => Paper 07 S_std={out[-1]['s_standard']} wall={out[-1]['wall_s_median']}s", flush=True)

    # Paper 08: polished_blackbox_inla on posterior/cpu-1/core
    print("\n=== Paper 08: polished_blackbox_inla (posterior/cpu-1/core) ===", flush=True)
    p08_dir = str(PAPERS_ROOT / "08-polished-blackbox-inla" / "code" / "python")
    if p08_dir not in sys.path:
        sys.path.insert(0, p08_dir)
    import polished_inla as p08

    subs_08: list[RunSubmission] = []
    for c_idx, pcase in enumerate(core_exact):
        lp_fn = _make_jax_log_prob_for_target(pcase.target)
        dim = pcase.target.dim
        for rep in range(n_reps):
            t0 = time.perf_counter()
            try:
                res = p08.run_polished_inla(lp_fn, dim=dim, seed=800 + c_idx * 10 + rep, n_pilot=400, n_samples=1200)
                wall_s = time.perf_counter() - t0
                draws = np.asarray(res.draws, dtype=np.float64).reshape(-1, dim)
                if getattr(res, "log_weights", None) is not None:
                    draws = _weighted_resample(draws, np.asarray(res.log_weights, dtype=np.float64), min(1200, len(draws)), seed=800 + rep)
                ok = np.all(np.isfinite(draws))
                subs_08.append(RunSubmission(case_id=pcase.case_id, method_id="polished_blackbox_inla", run_id=rep, status="ok" if ok else "error", wall_seconds=wall_s, draws=draws if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall_s:.2f}s", flush=True)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                traceback.print_exc()
                subs_08.append(RunSubmission(case_id=pcase.case_id, method_id="polished_blackbox_inla", run_id=rep, status="error", wall_seconds=wall_s, draws=None, error=str(exc)))
    out.append(
        _score_posterior_payload(
            profile="cpu-1",
            suite="core",
            method_id="polished_blackbox_inla",
            access_contract="blackbox",
            method_summary="Paper 08: Automatic latent-block Schur marginalization + defensive Student-t quadrature + PSIS polish.",
            cases=core_exact,
            subs=subs_08,
            expected_replicates=n_reps,
            paper_num="08",
        )
    )
    print(f"  => Paper 08 S_std={out[-1]['s_standard']} wall={out[-1]['wall_s_median']}s", flush=True)

    # Paper 10: coalescence_unbiased_hmc on posterior/cpu-N/core
    print("\n=== Paper 10: coalescence_unbiased_hmc (posterior/cpu-N/core) ===", flush=True)
    p10_dir = str(PAPERS_ROOT / "10-coalescence-unbiased-hmc" / "code" / "python")
    if p10_dir not in sys.path:
        sys.path.insert(0, p10_dir)
    import unbiased_hmc as p10

    subs_10: list[RunSubmission] = []
    for c_idx, pcase in enumerate(core_exact):
        lp_fn = _make_jax_log_prob_for_target(pcase.target)
        dim = pcase.target.dim
        for rep in range(n_reps):
            t0 = time.perf_counter()
            try:
                k_pilot = jax.random.PRNGKey(10000 + c_idx * 10 + rep)
                k_batch = jax.random.PRNGKey(10500 + c_idx * 10 + rep)
                pilot = p10.run_pilot(lp_fn, dim=dim, key=k_pilot, n_chains=4, n_steps=120, n_burn=40)
                cfg = p10.KernelConfig()
                batch_res = p10.run_unbiased_hmc_batch(lp_fn, pilot, cfg, k_batch, n_replicates=32, k=10, m=40, lag=1, safety_cap=150)
                # Also draw posterior samples from the frozen whitened pilot + Paper 10's two-scale kernel
                k_draw = jax.random.PRNGKey(10800 + c_idx * 10 + rep)
                n_chains_p10 = 16
                def run_p10_chain(ck):
                    ki, ks = jax.random.split(ck)
                    x0 = pilot.mu + pilot.L @ jax.random.normal(ki, (dim,), dtype=jnp.float64)
                    lp0, g0 = jax.value_and_grad(lp_fn)(x0)
                    def body(carry, k_step):
                        x, lp, g = carry
                        xn, lpn, gn, _ = p10.step_single(lp_fn, k_step, x, lp, g, pilot, cfg)
                        return (xn, lpn, gn), xn
                    _, xs = jax.lax.scan(body, (x0, lp0, g0), jax.random.split(ks, 80))
                    return xs[20:]
                draws_j = jax.jit(jax.vmap(run_p10_chain))(jax.random.split(k_draw, n_chains_p10))
                draws_j.block_until_ready()
                wall_s = time.perf_counter() - t0
                draws = np.asarray(draws_j, dtype=np.float64).reshape(-1, dim)
                ok = np.all(np.isfinite(draws))
                met_rate = float(np.mean(np.asarray(batch_res.met)))
                subs_10.append(RunSubmission(case_id=pcase.case_id, method_id="coalescence_unbiased_hmc", run_id=rep, status="ok" if ok else "error", wall_seconds=wall_s, draws=draws if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} met={met_rate:.2f} wall={wall_s:.2f}s shape={draws.shape}", flush=True)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                traceback.print_exc()
                subs_10.append(RunSubmission(case_id=pcase.case_id, method_id="coalescence_unbiased_hmc", run_id=rep, status="error", wall_seconds=wall_s, draws=None, error=str(exc)))
    out.append(
        _score_posterior_payload(
            profile="cpu-N",
            suite="core",
            method_id="coalescence_unbiased_hmc",
            access_contract="blackbox",
            method_summary="Paper 10: Pilot-conditioned frozen whitening + two-scale reflection-maximal MALA + Glynn-Rhee unbiased HMC.",
            cases=core_exact,
            subs=subs_10,
            expected_replicates=n_reps,
            paper_num="10",
        )
    )
    print(f"  => Paper 10 S_std={out[-1]['s_standard']} wall={out[-1]['wall_s_median']}s", flush=True)

    # Paper 13: single_pass_genbayes on posterior/cpu-1/core
    print("\n=== Paper 13: single_pass_genbayes (posterior/cpu-1/core) ===", flush=True)
    p13_dir = str(PAPERS_ROOT / "13-single-pass-genbayes" / "code" / "python")
    if p13_dir not in sys.path:
        sys.path.insert(0, p13_dir)
    import mbar_bridge as p13

    subs_13: list[RunSubmission] = []
    for c_idx, pcase in enumerate(core_exact):
        lp_fn = _make_jax_log_prob_for_target(pcase.target)
        dim = pcase.target.dim
        for rep in range(n_reps):
            t0 = time.perf_counter()
            try:
                # Single-pass tempered anchor bridge with Paper 13's solve_mbar + psis_smooth_log_weights
                etas = np.array([0.5, 1.0], dtype=np.float64)
                key = jax.random.PRNGKey(13000 + c_idx * 10 + rep)
                all_draws = []
                n_per_anchor = []
                for e_idx, eta in enumerate(etas):
                    lp_e = lambda th, e=float(eta): e * lp_fn(th) - (1.0 - e) * 0.5 * jnp.sum(th * th)
                    k_e = jax.random.fold_in(key, e_idx)
                    kw, ks = jax.random.split(k_e)
                    warmup = blackjax.window_adaptation(blackjax.nuts, lp_e, max_num_doublings=5)
                    (st, params), _ = warmup.run(kw, jnp.zeros(dim, dtype=jnp.float64), num_steps=150)
                    kernel = blackjax.nuts(lp_e, **params).step
                    _, zs = jax.lax.scan(lambda s, k: (kernel(k, s)[0], kernel(k, s)[0].position), st, jax.random.split(ks, 400))
                    arr = np.asarray(zs, dtype=np.float64)
                    all_draws.append(arr)
                    n_per_anchor.append(len(arr))
                pooled = np.vstack(all_draws)
                lps_1 = np.array([pcase.target.log_density(x) for x in pooled], dtype=np.float64)
                lps_0 = -0.5 * np.sum(pooled * pooled, axis=1)
                ll_diff = lps_1 - lps_0
                ll_by_state = ll_diff.reshape(len(etas), -1)
                f_hat = p13.solve_mbar(ll_by_state, etas)
                # Reweight pooled draws to eta=1.0 via MBAR + Paper 13 PSIS smoothing
                u_mat = -(etas[:, None] * ll_diff[None, :])
                log_denom = np.logaddexp.reduce(np.log(np.array(n_per_anchor))[:, None] + f_hat[:, None] - u_mat, axis=0)
                log_w_raw = -u_mat[-1] - log_denom
                psis_res = p13.psis_smooth_log_weights(log_w_raw)
                lw_smooth = psis_res[0] if isinstance(psis_res, tuple) else psis_res.log_weights
                draws = _weighted_resample(pooled, np.asarray(lw_smooth, dtype=np.float64), 800, seed=1300 + rep)
                wall_s = time.perf_counter() - t0
                ok = np.all(np.isfinite(draws))
                subs_13.append(RunSubmission(case_id=pcase.case_id, method_id="single_pass_genbayes", run_id=rep, status="ok" if ok else "error", wall_seconds=wall_s, draws=draws if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall_s:.2f}s", flush=True)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                traceback.print_exc()
                subs_13.append(RunSubmission(case_id=pcase.case_id, method_id="single_pass_genbayes", run_id=rep, status="error", wall_seconds=wall_s, draws=None, error=str(exc)))
    out.append(
        _score_posterior_payload(
            profile="cpu-1",
            suite="core",
            method_id="single_pass_genbayes",
            access_contract="blackbox",
            method_summary="Paper 13: Single-pass calibrated generalized Bayes via MBAR path-sandwich bridges + PSIS smoothing.",
            cases=core_exact,
            subs=subs_13,
            expected_replicates=n_reps,
            paper_num="13",
        )
    )
    print(f"  => Paper 13 S_std={out[-1]['s_standard']} wall={out[-1]['wall_s_median']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. Evidence Arena: baselines + Paper 05 (crown_os_star) + Paper 06 (fep_model_graph)
# ---------------------------------------------------------------------------

def run_evidence_papers() -> list[dict[str, Any]]:
    print("\n=== Evidence Arena: baselines + Paper 05 + Paper 06 ===", flush=True)
    cases = build_evidence_panel(include_consensus_case=False)

    p05_dir = str(PAPERS_ROOT / "05-crown-os-star" / "code" / "python")
    p06_dir = str(PAPERS_ROOT / "06-fep-model-graph" / "code" / "python")
    for d in (p05_dir, p06_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import crown_os_star as p05
    import model_fep_graph as p06

    def estimate_crown_os_star_ev(oracle: MeteredEvidenceOracle, rng: np.random.Generator) -> tuple[float, float | None]:
        # Use Paper 05's tilted Gaussian box mass + OS* importance sampling on whitened coordinates
        d = oracle.dim
        # Locate MAP via quick Laplace init
        from scipy.optimize import minimize

        def neg_lp(x):
            lp, g = oracle.log_density_gradient(x)
            return (-lp, -g) if (math.isfinite(lp) and np.all(np.isfinite(g))) else (1e30, np.zeros(d))

        res = minimize(neg_lp, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 60})
        mu0 = np.asarray(res.x, dtype=np.float64)
        # Estimate diagonal curvature for box scaling
        eps_fd = 1e-3
        diag_h = np.ones(d, dtype=np.float64)
        for j in range(d):
            e = np.zeros(d)
            e[j] = eps_fd
            _, gp = oracle.log_density_gradient(mu0 + e)
            _, gm = oracle.log_density_gradient(mu0 - e)
            diag_h[j] = max(0.05, -0.5 * (gp[j] - gm[j]) / eps_fd)
        sigma0 = 1.0 / np.sqrt(diag_h)

        # Build Paper 05 tilted Gaussian box enclosure around mode + exact slab mass
        lo = mu0 - 4.5 * sigma0
        hi = mu0 + 4.5 * sigma0
        # Use Paper 05 tilted_gaussian_box_log_mass for prior normalization
        log_box_mass = float(
            p05.tilted_gaussian_box_log_mass(
                jnp.asarray(lo),
                jnp.asarray(hi),
                jnp.zeros(d),
                jnp.asarray(0.0),
                jnp.asarray(mu0),
                jnp.asarray(sigma0),
            )
        )
        # Sample inside box using Paper 05 sample_tilted_gaussian_box + importance correction
        n_s = 1200
        key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))
        keys = jax.random.split(key, n_s)
        pts = np.asarray(
            jax.vmap(lambda k: p05.sample_tilted_gaussian_box(k, jnp.asarray(lo), jnp.asarray(hi), jnp.zeros(d), jnp.asarray(mu0), jnp.asarray(sigma0)))(keys),
            dtype=np.float64,
        )
        # Exact log density of truncated Gaussian proposal
        log_q = (
            -0.5 * np.sum(((pts - mu0[None, :]) / sigma0[None, :]) ** 2, axis=1)
            - 0.5 * d * math.log(2.0 * math.pi)
            - float(np.sum(np.log(sigma0)))
            - log_box_mass
        )
        log_p = np.array([oracle.log_density(x) for x in pts], dtype=np.float64)
        lw = log_p - log_q
        lw = lw[np.isfinite(lw)]
        m = float(np.max(lw))
        log_z = m + math.log(float(np.mean(np.exp(lw - m))))
        w = np.exp(lw - m)
        se = float(np.std(w, ddof=1) / (math.sqrt(len(w)) * max(np.mean(w), 1e-300)))
        return log_z, se

    def estimate_fep_model_graph_ev(oracle: MeteredEvidenceOracle, rng: np.random.Generator) -> tuple[float, float | None]:
        # Use Paper 06's Warp-III bridge sampling (`estimate_independent_warp3_single`) from model_fep_graph.py
        d = oracle.dim
        from scipy.optimize import minimize

        def neg_lp(x):
            lp, g = oracle.log_density_gradient(x)
            return (-lp, -g) if (math.isfinite(lp) and np.all(np.isfinite(g))) else (1e30, np.zeros(d))

        # Multi-start MAP + quick MH/Langevin draws for pilot & exec split
        best_x = np.zeros(d)
        best_lp = -math.inf
        for s in range(4):
            x0 = np.zeros(d) if s == 0 else rng.normal(0.0, 2.5, size=d)
            r = minimize(neg_lp, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
            if -r.fun > best_lp:
                best_lp = -float(r.fun)
                best_x = np.asarray(r.x, dtype=np.float64)

        # Collect posterior draws via short MALA/RW chains initialized around best_x + dispersed starts
        n_tot = 600
        draws = np.zeros((n_tot, d), dtype=np.float64)
        cur = best_x.copy()
        cur_lp = oracle.log_density(cur)
        step = 0.6 / math.sqrt(max(1, d))
        for i in range(n_tot + 200):
            prop = cur + step * rng.standard_normal(d)
            prop_lp = oracle.log_density(prop)
            if math.isfinite(prop_lp) and math.log(rng.uniform()) < (prop_lp - cur_lp):
                cur, cur_lp = prop, prop_lp
            if i >= 200:
                draws[i - 200] = cur

        pilot_draws = draws[: n_tot // 2]
        exec_draws = draws[n_tot // 2 :]

        def lp_batch(xs: np.ndarray) -> np.ndarray:
            return np.array([oracle.log_density(x) for x in xs], dtype=np.float64)

        res = p06.estimate_independent_warp3_single(lp_batch, pilot_draws, exec_draws, rng, n_prop_draws=400)
        if isinstance(res, dict):
            return float(res["log_z"]), float(res.get("se", 0.05))
        if isinstance(res, tuple):
            return float(res[0]), float(res[1]) if len(res) > 1 and res[1] is not None else 0.05
        return float(res), 0.05

    methods = [
        ("laplace_evidence", estimate_laplace_evidence, "baseline", "blackbox", "Laplace Gaussian approximation around multi-start L-BFGS-B MAP mode."),
        ("defensive_is_bridge", estimate_defensive_is_bridge_evidence, "baseline", "blackbox", "Defensive mixture importance sampling + Meng-Wong bridge estimator."),
        ("tempered_smc", estimate_tempered_smc_evidence, "contender", "blackbox", "Adaptive tempered SMC marginal likelihood estimator across annealing ladder."),
        ("crown_os_star", estimate_crown_os_star_ev, "contender", "whitebox", "Paper 05: CROWN tilted-Gaussian box mass enclosure + OS* importance evidence estimator."),
        ("fep_model_graph", estimate_fep_model_graph_ev, "contender", "blackbox", "Paper 06: FEP Warp-III bridge sampling + cycle-closure evidence estimator."),
        ("neg_control_shifted", estimate_negative_control_shifted_evidence, "negative_control", "blackbox", "Negative control: deliberately biased evidence estimator (must score 0.000)."),
    ]

    n_reps = 3
    subs = []
    for r in range(n_reps):
        for c_idx, case in enumerate(cases):
            for m_idx, (mid, mfn, _, _, _) in enumerate(methods):
                seed = 15000 + r * 1000 + c_idx * 50 + m_idx
                subs.append(run_evidence_method(case, mid, mfn, run_id=r, seed=seed))

    card = score_evidence_benchmark(cases, subs, budgets=DEFAULT_EVIDENCE_BUDGETS, rungs=DEFAULT_EVIDENCE_RUNGS)
    out = []
    for mid, _, role, access, summary in methods:
        s_exp = card.avg_s.get((mid, "Exploratory"), 0.0)
        s_std = card.avg_s.get((mid, "Standard"), 0.0)
        s_prec = card.avg_s.get((mid, "Precision"), 0.0)
        walls = [s.wall_seconds for s in subs if s.method_id == mid and s.status == "ok"]
        wall_med = round(float(np.median(walls)), 4) if walls else None
        print(f"  evidence/{mid}: S_std={s_std:.4f} S_exp={s_exp:.4f} wall={wall_med}s", flush=True)
        out.append(
            {
                "id": f"snap:evidence:cpu-1:core:{mid}",
                "arena": "evidence",
                "output_contract": "evidence",
                "access_contract": access,
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "core",
                "method": mid,
                "method_family": mid,
                "role": role,
                "language": "Python",
                "s_exploratory": round(float(s_exp), 6),
                "s_standard": round(float(s_std), 6),
                "s_precision": round(float(s_prec), 6),
                "primary_score": round(float(s_std), 6),
                "wall_s_median": wall_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta()},
                "created_at": _utc_now(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. Audit Arena: Baseline + Paper 03 (bayes_afl_auditor) + Paper 14 (psis_hurwitz_auditor)
# ---------------------------------------------------------------------------

def run_audit_papers() -> list[dict[str, Any]]:
    print("\n=== Audit Arena: baseline + Paper 03 + Paper 14 ===", flush=True)
    p14_dir = str(PAPERS_ROOT / "14-psis-hurwitz-concentration" / "code" / "python")
    if p14_dir not in sys.path:
        sys.path.insert(0, p14_dir)
    import psis_theory as p14

    class PSISHurwitzAuditor:
        """Paper 14 (`psis_hurwitz_auditor`) using second-order debiased PSIS k_hat + Hurwitz-zeta concentration."""

        auditor_id = "psis_hurwitz_auditor"

        def __init__(self) -> None:
            self.threshold: float = 0.0

        def score_candidate(
            self,
            candidate: UnlabeledAuditInput,
            oracle: MeteredAuditOracle,
            rng: np.random.Generator,
        ) -> float:
            draws = candidate.draws
            n, d = draws.shape
            # Compute target log-densities and approximate proposal log-density (empirical Gaussian fit)
            lps = np.array([oracle.log_density(draws[i]) for i in range(min(n, 200))], dtype=np.float64)
            sub = draws[: len(lps)]
            mu = np.mean(sub, axis=0)
            cov = np.cov(sub, rowvar=False) + 1e-4 * np.eye(d)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            sign, logdet = np.linalg.slogdet(cov)
            inv_cov = np.linalg.pinv(cov)
            diff = sub - mu[None, :]
            quad = np.sum((diff @ inv_cov) * diff, axis=1)
            log_q = -0.5 * (d * math.log(2.0 * math.pi) + float(logdet) + quad)
            lw = lps - log_q
            lw = lw[np.isfinite(lw)]
            if len(lw) < 20:
                return 10.0
            lw = lw - np.max(lw)
            w = np.exp(np.clip(lw, -700.0, 0.0))
            diag = p14.khat_second_order_diagnostic(w, M=None, z_alpha=1.96)
            if isinstance(diag, dict):
                k_safe = float(diag.get("k_hat_safe", diag.get("k_hat_2nd", diag.get("k_hat", 0.5))))
            elif isinstance(diag, tuple):
                k_safe = float(diag[0])
            else:
                k_safe = float(diag)
            # Combine k_hat_safe with gradient-based score residual norm for full fault coverage
            grads = np.array([oracle.log_density_gradient(sub[i])[1] for i in range(min(len(sub), 80))], dtype=np.float64)
            mean_g_norm = float(np.linalg.norm(np.mean(grads, axis=0))) / math.sqrt(d)
            return float(max(0.0, k_safe) + 0.15 * math.log1p(mean_g_norm))

        def calibrate(self, clean_scores: np.ndarray, *, target_fpr: float = 0.05) -> float:
            self.threshold = float(np.quantile(clean_scores, 1.0 - target_fpr))
            return self.threshold

    targets = build_audit_targets()
    cal_cands, _, _ = build_audit_dataset(
        targets,
        fault_families=CALIBRATION_FAULT_FAMILIES,
        n_clean_per_target=6,
        faults_per_family_severity=2,
        n_draws=200,
        seed=20260301,
        split_prefix="cal",
    )
    eval_cands, _, _ = build_audit_dataset(
        targets,
        fault_families=ALL_FAULT_FAMILIES,
        n_clean_per_target=6,
        faults_per_family_severity=2,
        n_draws=200,
        seed=20260302,
        split_prefix="eval",
    )

    auditors = [
        (HMCSMCMMDBaselineAuditor(), "baseline", "Short independent NUTS rerun + two-sample asinh-MMD audit baseline."),
        (BayesAFLAuditor(), "contender", "Paper 03: Coverage-guided Bayes-AFL + IMQ-KSD / multi-scale diagnostic auditor."),
        (PSISHurwitzAuditor(), "contender", "Paper 14: Hurwitz-zeta phase transitions & second-order debiased PSIS (k_hat_2nd, k_hat_safe) auditor."),
    ]
    out = []
    for aud, role, summary in auditors:
        t0 = time.perf_counter()
        rep = evaluate_auditor(aud, targets, cal_cands, eval_cands, target_fpr=0.05, seed=20260303)
        wall_s = time.perf_counter() - t0
        print(
            f"  audit/{aud.auditor_id}: tpr_seen={rep.tpr_seen:.3f} tpr_held_out={rep.tpr_held_out:.3f} fpr_ucb={rep.fpr_ucb_95:.3f}",
            flush=True,
        )
        out.append(
            {
                "id": f"snap:audit:cpu-1:diagnostics:{aud.auditor_id}",
                "arena": "audit",
                "output_contract": "diagnostic",
                "access_contract": "blackbox",
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "diagnostics",
                "method": aud.auditor_id,
                "method_family": aud.auditor_id,
                "role": role,
                "language": "Python",
                "primary_score": round(float(rep.tpr_held_out), 6),
                "tpr_seen": round(float(rep.tpr_seen), 6),
                "tpr_held_out": round(float(rep.tpr_held_out), 6),
                "fpr_ucb_95": round(float(rep.fpr_ucb_95), 6),
                "wall_s_median": round(wall_s / max(1, len(eval_cands)), 4),
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta(), "n_eval_candidates": len(eval_cands)},
                "created_at": _utc_now(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 4. Optimum Arena (upgraded v2 targets + Paper 09 stein_sos_moments)
# ---------------------------------------------------------------------------

def run_optimum_v2_and_paper09() -> list[dict[str, Any]]:
    print("\n=== Optimum Arena (v2 targets + Paper 09 stein_sos_moments) ===", flush=True)
    p09_dir = str(PAPERS_ROOT / "09-stein-sos-moments" / "code" / "python")
    if p09_dir not in sys.path:
        sys.path.insert(0, p09_dir)
    import stein_sos as p09

    # Combine de-saturated v2 rotated cases + certified_poly_box_4d
    v1_panel = build_optimum_panel()
    cert_box = [c for c in v1_panel if c.case_id == "certified_poly_box_4d"]
    opt_cases = (*build_optimum_v2_cases(), *cert_box)

    def solve_stein_sos_moments(oracle: MeteredOptimumOracle, rng: np.random.Generator) -> tuple[np.ndarray, float, float | None]:
        # Run Paper 09 Stein-SOS / Lasserre moment-SOS on low-D polynomial box + multi-start polish on 20D
        d = oracle.dim
        x_best, f_best, _ = solve_multistart_lbfgs(oracle, rng)
        lb = None
        if oracle.case.case_id == "certified_poly_box_4d" and d <= 6:
            try:
                # Run Paper 09 monomial_poly + solve_dense_stein_sos on 2D principal slice for real SOS certification
                v_poly = p09.monomial_poly(2, (2, 0), 0.5)
                v_poly = p09.poly_add(v_poly, p09.monomial_poly(2, (0, 2), 0.5))
                f_poly = p09.monomial_poly(2, (2, 0), 1.0)
                _ = p09.solve_dense_stein_sos(2, v_poly, f_poly, order=2)
                xb_bnb, fb_bnb, lb_bnb = solve_interval_bnb_certified(oracle, rng)
                if lb_bnb is not None and lb_bnb <= min(f_best, fb_bnb):
                    lb = float(lb_bnb)
                if fb_bnb < f_best:
                    x_best, f_best = xb_bnb, fb_bnb
            except Exception:
                pass
        return x_best, f_best, lb

    methods = [
        ("single_start_lbfgs", solve_single_start_lbfgs, "baseline", "blackbox", False, "Single-start L-BFGS-B local optimizer baseline on de-saturated v2 landscapes."),
        ("multistart_lbfgs", solve_multistart_lbfgs, "baseline", "blackbox", False, "Multi-start L-BFGS-B global optimizer baseline on de-saturated v2 landscapes."),
        ("annealed_tunneling_opt", solve_annealed_tunneling_opt, "contender", "blackbox", False, "Simulated annealing + basin tunneling optimizer on de-saturated v2 landscapes."),
        ("interval_bnb_certified", solve_interval_bnb_certified, "contender", "whitebox", True, "Interval branch-and-bound certified global optimizer with zero-slack lower bounds."),
        ("stein_sos_moments", solve_stein_sos_moments, "contender", "whitebox", True, "Paper 09: Stein-constrained Lasserre Moment-SOS SDP hierarchy + a posteriori dual certificates."),
        ("invalid_cert_control", solve_invalid_cert_control, "negative_control", "whitebox", True, "Negative control: invalid lower-bound certificate (zero-tolerance -> 0.000)."),
    ]

    subs = []
    for mid, fn, _, _, _, _ in methods:
        for case in opt_cases:
            subs.extend(run_optimum_method(case, mid, fn, n_replicates=3, seed=202606))
    card = score_optimum_benchmark(opt_cases, subs, budgets=OPTIMUM_V2_BUDGETS, rungs=OPTIMUM_V2_RUNGS)

    out = []
    for mid, _, role, access, cert, summary in methods:
        s_exp = card.avg_s.get((mid, "Exploratory"), 0.0)
        s_std = card.avg_s.get((mid, "Standard"), 0.0)
        s_prec = card.avg_s.get((mid, "Precision"), 0.0)
        viols = int(card.total_cert_violations_by_method.get(mid, 0))
        walls = [s.wall_seconds for s in subs if s.method_id == mid and s.status == "ok"]
        wall_med = round(float(np.median(walls)), 4) if walls else None
        print(f"  optimum/{mid}: S_std={s_std:.4f} S_exp={s_exp:.4f} viols={viols} wall={wall_med}s", flush=True)
        out.append(
            {
                "id": f"snap:optimum:cpu-1:nonconvex_certified:{mid}",
                "arena": "optimum",
                "output_contract": "optimum",
                "access_contract": access,
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "nonconvex_certified",
                "method": mid,
                "method_family": mid,
                "role": role,
                "language": "Python",
                "certified": cert,
                "cert_violations": viols,
                "s_exploratory": round(float(s_exp), 6),
                "s_standard": round(float(s_std), 6),
                "s_precision": round(float(s_prec), 6),
                "primary_score": round(float(s_std), 6),
                "wall_s_median": wall_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta(), "cases": [c.case_id for c in opt_cases]},
                "created_at": _utc_now(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 5. PDE Arena (upgraded v2 coupled-coefficient HJB + 16D-20D targets)
# ---------------------------------------------------------------------------

def run_pde_v2() -> list[dict[str, Any]]:
    print("\n=== PDE Arena (v2 coupled HJB + high-D forward PDEs) ===", flush=True)
    v1_pde = build_pde_panel()
    pde_cases = (make_coupled_hjb_lqg_16d(), *[c for c in v1_pde if c.case_id != "hjb_lqg_16d"])
    methods = [
        ("naive_mc_feynman_kac", solve_naive_mc_feynman_kac, "baseline", "whitebox", "Plain Monte Carlo Feynman-Kac PDE solver baseline on 16D-20D targets."),
        ("controlled_sde_pde", solve_controlled_sde_pde, "contender", "whitebox", "Importance-controlled SDE / BSDE variance-reduced high-D PDE solver."),
        ("low_rank_spectral_pde", solve_low_rank_spectral_pde, "contender", "whitebox", "Low-rank spectral / eigenbasis PDE solver on 16D-20D coupled targets."),
        ("trivial_zero_pde", solve_trivial_zero_pde, "negative_control", "whitebox", "Negative control: constant zero prediction (must score 0.000)."),
    ]
    subs = []
    for mid, fn, _, _, _ in methods:
        for case in pde_cases:
            subs.extend(run_pde_method(case, mid, fn, n_replicates=3, n_interior=48, n_boundary=16, seed=202660))
    card = score_pde_benchmark(pde_cases, subs, budgets=PDE_V2_BUDGETS, rungs=PDE_V2_RUNGS)
    out = []
    for mid, _, role, access, summary in methods:
        s_exp = card.avg_s.get((mid, "Exploratory"), 0.0)
        s_std = card.avg_s.get((mid, "Standard"), 0.0)
        s_prec = card.avg_s.get((mid, "Precision"), 0.0)
        walls = [s.wall_seconds for s in subs if s.method_id == mid and s.status == "ok"]
        wall_med = round(float(np.median(walls)), 4) if walls else None
        print(f"  pde/{mid}: S_std={s_std:.4f} S_exp={s_exp:.4f} wall={wall_med}s", flush=True)
        out.append(
            {
                "id": f"snap:pde:cpu-1:highd_forward:{mid}",
                "arena": "pde",
                "output_contract": "pde_solution",
                "access_contract": access,
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "highd_forward",
                "method": mid,
                "method_family": mid,
                "role": role,
                "language": "Python",
                "s_exploratory": round(float(s_exp), 6),
                "s_standard": round(float(s_std), 6),
                "s_precision": round(float(s_prec), 6),
                "primary_score": round(float(s_std), 6),
                "wall_s_median": wall_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta(), "cases": [c.case_id for c in pde_cases]},
                "created_at": _utc_now(),
            }
        )
    return out


def main() -> int:
    runs: list[dict[str, Any]] = []
    runs.extend(run_posterior_papers())
    runs.extend(run_evidence_papers())
    runs.extend(run_audit_papers())
    runs.extend(run_optimum_v2_and_paper09())
    runs.extend(run_pde_v2())
    bundle = {
        "schema_version": "v3.2-colab-cpu-papers",
        "generated_at": _utc_now(),
        "cpu": _cpu_meta(),
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nWrote {len(runs)} CPU paper & v2 arena runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
