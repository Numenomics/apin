#!/usr/bin/env python3
"""Fast patch run on Colab CPU VM for stanli_nuts_cold, nutpie_nuts, single_chain_hmc,
bayessort, pathfinder_warp, and nonlinear_annealing (fixing PYTHONPATH + kwargs).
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

APIN_ROOT = Path(os.environ.get("APIN_ROOT", "/content/apin_work/apin"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/cpu_baselines_patch.json"))

os.environ["PYTHONPATH"] = str(APIN_ROOT) + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
sys.path.insert(0, str(APIN_ROOT))

from apin_eval.baselines.nutpie_adapter import run_nutpie_blackbox
from apin_eval.baselines.stanli import run_stanli_baseline
from apin_eval.contenders.bayessort import run_bayessort
from apin_eval.contenders.nonlinear_annealing import run_nonlinear_annealing
from apin_eval.contenders.pathfinder_warp import run_pathfinder_warp
from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.manifests import build_ill_cond_gaussian_100d_case, build_student_t_mix_10d_case
from apin_eval.panels import CORE_STAN_MODELS, _normalize_panel_weights, build_core_panel, build_frontier_panel
from apin_eval.scorer import score_benchmark
from apin_eval.slice0 import run_single_chain_hmc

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


def _pack(profile, suite, method_id, method_family, role, access, timing_mode, lang, summary, cases, subs, reps, extra=None):
    rep = score_benchmark([c.case_spec for c in cases], subs, budgets=CPU_BUDGETS, rungs=DEFAULT_RUNGS, expected_replicates=reps)
    matrix = {}
    for rung in DEFAULT_RUNGS:
        row = {}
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
    mobj = {"budgets_s": {b.name: b.max_seconds for b in CPU_BUDGETS}, "matrix": matrix, "cases": case_rows, "cpu": _cpu_meta()}
    if extra:
        mobj.update(extra)
    return {
        "id": f"snap:posterior:{profile}:{suite}:{method_id}",
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": access,
        "workload": "single",
        "hardware_profile": profile,
        "suite": suite,
        "method": method_id,
        "method_family": method_family,
        "role": role,
        "language": lang,
        "timing_mode": timing_mode,
        "s_exploratory": s_exp,
        "s_standard": s_std,
        "s_precision": s_prec,
        "primary_score": s_std if s_std is not None else 0.0,
        "wall_s_median": wall_med,
        "state": "verified",
        "method_summary": summary,
        "metrics": mobj,
        "created_at": _utc_now(),
    }


def _run_py_sampler(method_id, role, fn, profile, suite, cases, summary, reps=3):
    print(f"\n=== {profile}/{suite}: {method_id} ===", flush=True)
    subs = []
    for c_idx, pcase in enumerate(cases):
        tgt = pcase.target
        lgb = getattr(tgt, "log_density_gradient_batch", None)
        for rep in range(reps):
            rng = np.random.default_rng(500 + c_idx * 31 + rep)
            t0 = time.perf_counter()
            try:
                if method_id == "single_chain_hmc":
                    draws, lw, _ = fn(tgt.dim, tgt.log_density_gradient, rng=rng)
                else:
                    draws, lw, _ = fn(tgt.dim, tgt.log_density_gradient, logp_grad_batch=lgb, rng=rng)
                wall = time.perf_counter() - t0
                ok = draws is not None and np.all(np.isfinite(draws))
                subs.append(RunSubmission(case_id=pcase.case_id, method_id=method_id, run_id=rep, status="ok" if ok else "error", wall_seconds=wall, draws=draws if ok else None, log_weights=lw if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall:.3f}s", flush=True)
            except Exception as exc:
                wall = time.perf_counter() - t0
                traceback.print_exc()
                subs.append(RunSubmission(case_id=pcase.case_id, method_id=method_id, run_id=rep, status="error", wall_seconds=wall, draws=None, error=str(exc)))
    p = _pack(profile, suite, method_id, method_id, role, "blackbox", None, "Python", summary, cases, subs, reps)
    print(f"  => {method_id}: S_std={p['s_standard']} S_exp={p['s_exploratory']} wall={p['wall_s_median']}s", flush=True)
    return p


def _run_nutpie(profile, suite, cores, cases, reps=3):
    print(f"\n=== {profile}/{suite}: nutpie_nuts (cores={cores}) ===", flush=True)
    subs = []
    protos = []
    for pcase in cases:
        for rep in range(reps):
            try:
                sub, met = run_nutpie_blackbox(
                    case_id=pcase.case_id,
                    dim=pcase.target.dim,
                    logp_grad=pcase.target.log_density_gradient,
                    run_id=rep,
                    method_id="nutpie_nuts",
                    chains=4,
                    tune=400,
                    draws=400,
                    seed=300 + rep,
                    timing_policy="warm",
                    cpu_cores_pinned=cores,
                )
                subs.append(sub)
                protos.append(met.protocol.to_dict())
                print(f"  {pcase.case_id} rep={rep}: status={sub.status} wall={sub.wall_seconds:.3f}s", flush=True)
            except Exception as exc:
                traceback.print_exc()
                subs.append(RunSubmission(case_id=pcase.case_id, method_id="nutpie_nuts", run_id=rep, status="error", wall_seconds=0.0, draws=None, error=str(exc)))
    p = _pack(
        profile,
        suite,
        "nutpie_nuts",
        "nutpie_nuts",
        "baseline",
        "blackbox",
        "warm",
        "Rust",
        f"Nutpie 0.16.11 Rust NUTS sampler (4 chains x 400+400, cores={cores}) via blackbox logp_grad callback on Colab CPU.",
        cases,
        subs,
        reps,
        {"protocol": protos[0] if protos else {}},
    )
    print(f"  => nutpie_nuts: S_std={p['s_standard']} S_exp={p['s_exploratory']} wall={p['wall_s_median']}s", flush=True)
    return p


def main() -> int:
    manifest = {e["model"]: e for e in json.loads((APIN_ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))}
    core_stan = build_core_panel(include_stan=True, include_exact=False, stan_models=CORE_STAN_MODELS)
    core_exact = build_core_panel(include_stan=False, include_exact=True)
    frontier_cases = _normalize_panel_weights(
        [
            *build_frontier_panel(include_stan=False, include_exact=True),
            build_ill_cond_gaussian_100d_case(eval_n_draws=400, n_calib_runs=12, seed=4210),
            build_student_t_mix_10d_case(eval_n_draws=400, n_calib_runs=12, seed=4220),
        ]
    )

    runs = []

    # 1. stanli_nuts_cold on cpu-1/core
    print("\n=== cpu-1/core: stanli_nuts_cold (cores=1) ===", flush=True)
    subs_sc = []
    protos_sc = []
    for pcase in core_stan:
        entry = manifest[pcase.case_id]
        stan_file = APIN_ROOT / "models" / f"{pcase.case_id}.stan"
        data_file = APIN_ROOT / "data" / f"{entry['data']}.json"
        param_names = [cr.name for cr in pcase.case_spec.coord_refs]
        for rep in range(3):
            sub, met = run_stanli_baseline(
                case_id=pcase.case_id,
                stan_file=stan_file,
                data_file=data_file if data_file.is_file() else None,
                param_names=param_names,
                run_id=rep,
                method_id="stanli_nuts_cold",
                chains=4,
                warmup=400,
                samples=400,
                seed=200 + rep,
                timing_policy="cold",
                cpu_cores_pinned=1,
                cold_subprocess=True,
            )
            subs_sc.append(sub)
            if met.protocol is not None:
                protos_sc.append(met.protocol.to_dict())
            print(f"  {pcase.case_id} rep={rep}: status={sub.status} wall={sub.wall_seconds:.3f}s", flush=True)
    p_sc = _pack(
        "cpu-1",
        "core",
        "stanli_nuts_cold",
        "stanli_nuts",
        "baseline",
        "whitebox",
        "cold",
        "Rust",
        "Stanli 0.34.0 zero-C++ Rust Stan compiler + multinomial NUTS measured cold (subprocess compile + 4 chains x 400+400) on Colab CPU.",
        core_stan,
        subs_sc,
        3,
        {"protocol": protos_sc[0] if protos_sc else {}},
    )
    print(f"  => stanli_nuts_cold: S_std={p_sc['s_standard']} S_exp={p_sc['s_exploratory']} wall={p_sc['wall_s_median']}s", flush=True)
    runs.append(p_sc)

    # 2. nutpie_nuts on cpu-1/core, cpu-1/frontier, cpu-N/core
    runs.append(_run_nutpie("cpu-1", "core", 1, core_exact))
    runs.append(_run_nutpie("cpu-1", "frontier", 1, frontier_cases))
    runs.append(_run_nutpie("cpu-N", "core", max(2, os.cpu_count() or 2), core_exact))

    # 3. single_chain_hmc, bayessort, pathfinder_warp, nonlinear_annealing
    runs.append(_run_py_sampler("single_chain_hmc", "baseline", run_single_chain_hmc, "cpu-1", "core", core_exact, "Single-chain adaptive HMC baseline on exact-truth core posteriors on Colab CPU."))
    runs.append(_run_py_sampler("single_chain_hmc", "baseline", run_single_chain_hmc, "cpu-1", "frontier", frontier_cases, "Single-chain adaptive HMC baseline on exact-truth frontier posteriors on Colab CPU."))
    runs.append(_run_py_sampler("bayessort", "contender", run_bayessort, "cpu-1", "frontier", frontier_cases, "Parallel tempered particle ensemble with rank-ordered resampling and local HMC rejuvenation across modes."))
    runs.append(_run_py_sampler("pathfinder_warp", "contender", run_pathfinder_warp, "cpu-1", "frontier", frontier_cases, "Multi-path L-BFGS variational Pathfinder initialization paired with importance-resampled local warping."))
    runs.append(_run_py_sampler("nonlinear_annealing", "contender", run_nonlinear_annealing, "cpu-1", "frontier", frontier_cases, "Tempered SMC with nonlinear inverse-temperature path and adaptive ESS-triggered resampling."))

    OUT_JSON.write_text(json.dumps({"schema_version": "v3.2-colab-cpu-patch", "generated_at": _utc_now(), "cpu": _cpu_meta(), "runs": runs}, indent=2), encoding="utf-8")
    print(f"\nWrote {len(runs)} patched CPU runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
