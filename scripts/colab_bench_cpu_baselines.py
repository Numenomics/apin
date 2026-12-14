#!/usr/bin/env python3
"""Colab CPU benchmark runner (Job A1): SOTA peer baselines + apin_eval contenders.

Evaluates:
  - posterior/cpu-1/core:
      cmdstan_nuts_cold, cmdstan_nuts_warm, stanli_nuts_cold, stanli_nuts_warm,
      nutpie_nuts, walnutpie_walnuts, single_chain_hmc
  - posterior/cpu-1/frontier:
      nutpie_nuts, walnutpie_walnuts, single_chain_hmc,
      bayessort, pathfinder_warp, nonlinear_annealing
  - posterior/cpu-N/core (cores=os.cpu_count()):
      cmdstan_nuts_warm, stanli_nuts_warm, nutpie_nuts, walnutpie_walnuts

Every score is produced by the real `apin_eval.scorer.score_benchmark` scorer.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

APIN_ROOT = Path(os.environ.get("APIN_ROOT", "/content/apin_work/apin"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/cpu_baselines_results.json"))

sys.path.insert(0, str(APIN_ROOT))

from apin_eval.baselines.cmdstan import run_cmdstan_baseline
from apin_eval.baselines.nutpie_adapter import run_nutpie_blackbox
from apin_eval.baselines.stanli import run_stanli_baseline
from apin_eval.baselines.walnutpie_adapter import run_walnutpie_baseline
from apin_eval.contenders.bayessort import run_bayessort
from apin_eval.contenders.nonlinear_annealing import run_nonlinear_annealing
from apin_eval.contenders.pathfinder_warp import run_pathfinder_warp
from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.manifests import (
    build_ill_cond_gaussian_100d_case,
    build_student_t_mix_10d_case,
)
from apin_eval.panels import (
    CORE_STAN_MODELS,
    _normalize_panel_weights,
    build_core_panel,
    build_frontier_panel,
)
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


def _load_stan_manifest() -> dict[str, dict[str, Any]]:
    raw = json.loads((APIN_ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    return {entry["model"]: entry for entry in raw}


def _score_and_pack(
    *,
    profile: str,
    suite: str,
    method_id: str,
    method_family: str,
    role: str,
    access_contract: str,
    timing_mode: str | None,
    language: str,
    method_summary: str,
    cases: list[Any],
    subs: list[RunSubmission],
    expected_replicates: int,
    extra_meta: dict[str, Any] | None = None,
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
    metrics_obj: dict[str, Any] = {
        "budgets_s": {b.name: b.max_seconds for b in CPU_BUDGETS},
        "matrix": matrix,
        "cases": case_rows,
        "cpu": _cpu_meta(),
    }
    if extra_meta:
        metrics_obj.update(extra_meta)

    return {
        "id": f"snap:posterior:{profile}:{suite}:{method_id}",
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": access_contract,
        "workload": "single",
        "hardware_profile": profile,
        "suite": suite,
        "method": method_id,
        "method_family": method_family,
        "role": role,
        "language": language,
        "timing_mode": timing_mode,
        "s_exploratory": s_exp,
        "s_standard": s_std,
        "s_precision": s_prec,
        "primary_score": s_std if s_std is not None else 0.0,
        "wall_s_median": wall_med,
        "state": "verified",
        "method_summary": method_summary,
        "metrics": metrics_obj,
        "created_at": _utc_now(),
    }


def _run_stan_peer(
    *,
    bname: str,
    timing_policy: str,
    profile: str,
    suite: str,
    cores: int,
    stan_cases: list[Any],
    manifest: dict[str, dict[str, Any]],
    replicates: int = 3,
) -> dict[str, Any]:
    method_id = f"{bname}_nuts_{timing_policy}"
    print(f"\n=== {profile}/{suite}: {method_id} (cores={cores}) ===", flush=True)
    subs: list[RunSubmission] = []
    protocols = []

    for pcase in stan_cases:
        entry = manifest[pcase.case_id]
        stan_file = APIN_ROOT / "models" / f"{pcase.case_id}.stan"
        data_file = APIN_ROOT / "models" / "data" / f"{entry['data']}.json"
        param_names = [cr.name for cr in pcase.case_spec.coord_refs]
        for rep in range(replicates):
            try:
                if bname == "cmdstan":
                    sub, met = run_cmdstan_baseline(
                        case_id=pcase.case_id,
                        stan_file=stan_file,
                        data_file=data_file if data_file.is_file() else None,
                        param_names=param_names,
                        run_id=rep,
                        method_id=method_id,
                        chains=4,
                        warmup=400,
                        samples=400,
                        seed=200 + rep,
                        timing_policy=timing_policy,  # type: ignore[arg-type]
                        cpu_cores_pinned=cores,
                    )
                    protocols.append(met.protocol.to_dict())
                else:
                    sub, met = run_stanli_baseline(
                        case_id=pcase.case_id,
                        stan_file=stan_file,
                        data_file=data_file if data_file.is_file() else None,
                        param_names=param_names,
                        run_id=rep,
                        method_id=method_id,
                        chains=4,
                        warmup=400,
                        samples=400,
                        seed=200 + rep,
                        timing_policy=timing_policy,  # type: ignore[arg-type]
                        cpu_cores_pinned=cores,
                        cold_subprocess=(timing_policy == "cold"),
                    )
                    if met.protocol is not None:
                        protocols.append(met.protocol.to_dict())
                subs.append(sub)
                print(f"  {pcase.case_id} rep={rep}: status={sub.status} wall={sub.wall_seconds:.3f}s", flush=True)
            except Exception as exc:
                traceback.print_exc()
                subs.append(
                    RunSubmission(
                        method_id=method_id,
                        case_id=pcase.case_id,
                        run_id=rep,
                        status="error",
                        wall_seconds=0.0,
                        draws=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

    lang = "C++" if bname == "cmdstan" else "Rust"
    summary = (
        f"CmdStan 2.40.0 NUTS ({timing_policy}, {cores} vCPU, 4 chains x 400+400) on shipped Stan core models on Colab CPU."
        if bname == "cmdstan"
        else f"Stanli 0.34.0 Rust Stan compiler + multinomial NUTS ({timing_policy}, {cores} vCPU, 4 chains x 400+400) on Colab CPU."
    )
    payload = _score_and_pack(
        profile=profile,
        suite=suite,
        method_id=method_id,
        method_family=f"{bname}_nuts",
        role="baseline",
        access_contract="whitebox",
        timing_mode=timing_policy,
        language=lang,
        method_summary=summary,
        cases=stan_cases,
        subs=subs,
        expected_replicates=replicates,
        extra_meta={"protocol": protocols[0] if protocols else {}},
    )
    print(f"  => {method_id}: S_std={payload['s_standard']} S_exp={payload['s_exploratory']} wall={payload['wall_s_median']}s", flush=True)
    return payload


def _run_blackbox_peer(
    *,
    bname: str,
    profile: str,
    suite: str,
    cores: int,
    exact_cases: list[Any],
    replicates: int = 3,
) -> dict[str, Any]:
    method_id = "nutpie_nuts" if bname == "nutpie" else "walnutpie_walnuts"
    print(f"\n=== {profile}/{suite}: {method_id} (cores={cores}) ===", flush=True)
    subs: list[RunSubmission] = []
    protocols = []

    for pcase in exact_cases:
        for rep in range(replicates):
            try:
                if bname == "nutpie":
                    sub, met = run_nutpie_blackbox(
                        case_id=pcase.case_id,
                        dim=pcase.target.dim,
                        logp_grad=pcase.target.log_density_gradient,
                        run_id=rep,
                        method_id=method_id,
                        chains=4,
                        warmup=400,
                        samples=400,
                        seed=300 + rep,
                        timing_policy="warm",
                        cpu_cores_pinned=cores,
                    )
                else:
                    sub, met = run_walnutpie_baseline(
                        case_id=pcase.case_id,
                        dim=pcase.target.dim,
                        access_contract="blackbox",
                        logp_grad=pcase.target.log_density_gradient,
                        run_id=rep,
                        method_id=method_id,
                        chains=4,
                        warmup=300,
                        samples=300,
                        seed=300 + rep,
                        timing_policy="warm",
                        cpu_cores_pinned=cores,
                    )
                subs.append(sub)
                protocols.append(met.protocol.to_dict())
                print(f"  {pcase.case_id} rep={rep}: status={sub.status} wall={sub.wall_seconds:.3f}s", flush=True)
            except Exception as exc:
                traceback.print_exc()
                subs.append(
                    RunSubmission(
                        method_id=method_id,
                        case_id=pcase.case_id,
                        run_id=rep,
                        status="error",
                        wall_seconds=0.0,
                        draws=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

    lang = "Rust" if bname == "nutpie" else "C++"
    summary = (
        f"Nutpie 0.16.11 Rust NUTS sampler (4 chains x 400+400, cores={cores}) via blackbox logp_grad callback on Colab CPU."
        if bname == "nutpie"
        else f"Walnutpie 0.0.3 adaptive-micro-step WALNUTS sampler (4 chains x 300+300, cores={cores}) via blackbox callback on Colab CPU."
    )
    payload = _score_and_pack(
        profile=profile,
        suite=suite,
        method_id=method_id,
        method_family=method_id,
        role="baseline",
        access_contract="blackbox",
        timing_mode="warm",
        language=lang,
        method_summary=summary,
        cases=exact_cases,
        subs=subs,
        expected_replicates=replicates,
        extra_meta={"protocol": protocols[0] if protocols else {}},
    )
    print(f"  => {method_id}: S_std={payload['s_standard']} S_exp={payload['s_exploratory']} wall={payload['wall_s_median']}s", flush=True)
    return payload


def _run_python_sampler(
    *,
    method_id: str,
    role: str,
    fn: Any,
    profile: str,
    suite: str,
    cases: list[Any],
    summary: str,
    replicates: int = 3,
) -> dict[str, Any]:
    print(f"\n=== {profile}/{suite}: {method_id} ===", flush=True)
    subs: list[RunSubmission] = []
    for pcase in cases:
        for rep in range(replicates):
            try:
                sub = fn(pcase.target, pcase.case_id, run_id=rep, seed=500 + rep)
                if sub.method_id != method_id:
                    sub = RunSubmission(
                        method_id=method_id,
                        case_id=sub.case_id,
                        run_id=sub.run_id,
                        status=sub.status,
                        wall_seconds=sub.wall_seconds,
                        draws=sub.draws,
                        log_weights=sub.log_weights,
                        error=sub.error,
                    )
                subs.append(sub)
                print(f"  {pcase.case_id} rep={rep}: status={sub.status} wall={sub.wall_seconds:.3f}s", flush=True)
            except Exception as exc:
                traceback.print_exc()
                subs.append(
                    RunSubmission(
                        method_id=method_id,
                        case_id=pcase.case_id,
                        run_id=rep,
                        status="error",
                        wall_seconds=0.0,
                        draws=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

    payload = _score_and_pack(
        profile=profile,
        suite=suite,
        method_id=method_id,
        method_family=method_id,
        role=role,
        access_contract="blackbox",
        timing_mode=None,
        language="Python",
        method_summary=summary,
        cases=cases,
        subs=subs,
        expected_replicates=replicates,
    )
    print(f"  => {method_id}: S_std={payload['s_standard']} S_exp={payload['s_exploratory']} wall={payload['wall_s_median']}s", flush=True)
    return payload


def main() -> int:
    manifest = _load_stan_manifest()
    runs: list[dict[str, Any]] = []

    # 1. Core panels (Stan whitebox + exact-truth blackbox)
    core_stan = build_core_panel(include_stan=True, include_exact=False, stan_models=CORE_STAN_MODELS)
    core_exact = build_core_panel(include_stan=False, include_exact=True)

    # posterior/cpu-1/core
    runs.append(_run_stan_peer(bname="cmdstan", timing_policy="cold", profile="cpu-1", suite="core", cores=1, stan_cases=core_stan, manifest=manifest))
    runs.append(_run_stan_peer(bname="cmdstan", timing_policy="warm", profile="cpu-1", suite="core", cores=1, stan_cases=core_stan, manifest=manifest))
    runs.append(_run_stan_peer(bname="stanli", timing_policy="cold", profile="cpu-1", suite="core", cores=1, stan_cases=core_stan, manifest=manifest))
    runs.append(_run_stan_peer(bname="stanli", timing_policy="warm", profile="cpu-1", suite="core", cores=1, stan_cases=core_stan, manifest=manifest))
    runs.append(_run_blackbox_peer(bname="nutpie", profile="cpu-1", suite="core", cores=1, exact_cases=core_exact))
    runs.append(_run_blackbox_peer(bname="walnutpie", profile="cpu-1", suite="core", cores=1, exact_cases=core_exact))
    runs.append(
        _run_python_sampler(
            method_id="single_chain_hmc",
            role="baseline",
            fn=lambda tgt, cid, run_id, seed: run_single_chain_hmc(tgt, case_id=cid, run_id=run_id, seed=seed),
            profile="cpu-1",
            suite="core",
            cases=core_exact,
            summary="Single-chain adaptive HMC baseline on exact-truth core posteriors on Colab CPU.",
        )
    )

    # 2. Frontier panel (exact-truth multimodal, heavy-tail, funnel, 100D ill-cond, 10D Student-t mix)
    frontier_base = build_frontier_panel(include_stan=False, include_exact=True)
    frontier_cases = _normalize_panel_weights(
        [
            *frontier_base,
            build_ill_cond_gaussian_100d_case(eval_n_draws=400, n_calib_runs=12, seed=4210),
            build_student_t_mix_10d_case(eval_n_draws=400, n_calib_runs=12, seed=4220),
        ]
    )

    runs.append(_run_blackbox_peer(bname="nutpie", profile="cpu-1", suite="frontier", cores=1, exact_cases=frontier_cases))
    runs.append(_run_blackbox_peer(bname="walnutpie", profile="cpu-1", suite="frontier", cores=1, exact_cases=frontier_cases))
    runs.append(
        _run_python_sampler(
            method_id="single_chain_hmc",
            role="baseline",
            fn=lambda tgt, cid, run_id, seed: run_single_chain_hmc(tgt, case_id=cid, run_id=run_id, seed=seed),
            profile="cpu-1",
            suite="frontier",
            cases=frontier_cases,
            summary="Single-chain adaptive HMC baseline on exact-truth frontier posteriors on Colab CPU.",
        )
    )
    runs.append(
        _run_python_sampler(
            method_id="bayessort",
            role="contender",
            fn=lambda tgt, cid, run_id, seed: run_bayessort(tgt, case_id=cid, run_id=run_id, seed=seed),
            profile="cpu-1",
            suite="frontier",
            cases=frontier_cases,
            summary="Parallel tempered particle ensemble with rank-ordered resampling and local HMC rejuvenation across modes.",
        )
    )
    runs.append(
        _run_python_sampler(
            method_id="pathfinder_warp",
            role="contender",
            fn=lambda tgt, cid, run_id, seed: run_pathfinder_warp(tgt, case_id=cid, run_id=run_id, seed=seed),
            profile="cpu-1",
            suite="frontier",
            cases=frontier_cases,
            summary="Multi-path L-BFGS variational Pathfinder initialization paired with importance-resampled local warping.",
        )
    )
    runs.append(
        _run_python_sampler(
            method_id="nonlinear_annealing",
            role="contender",
            fn=lambda tgt, cid, run_id, seed: run_nonlinear_annealing(tgt, case_id=cid, run_id=run_id, seed=seed),
            profile="cpu-1",
            suite="frontier",
            cases=frontier_cases,
            summary="Tempered SMC with nonlinear inverse-temperature path and adaptive ESS-triggered resampling.",
        )
    )

    # 3. posterior/cpu-N/core (multi-core parallel chains)
    n_cores = max(2, os.cpu_count() or 2)
    runs.append(_run_stan_peer(bname="cmdstan", timing_policy="warm", profile="cpu-N", suite="core", cores=n_cores, stan_cases=core_stan, manifest=manifest))
    runs.append(_run_stan_peer(bname="stanli", timing_policy="warm", profile="cpu-N", suite="core", cores=n_cores, stan_cases=core_stan, manifest=manifest))
    runs.append(_run_blackbox_peer(bname="nutpie", profile="cpu-N", suite="core", cores=n_cores, exact_cases=core_exact))
    runs.append(_run_blackbox_peer(bname="walnutpie", profile="cpu-N", suite="core", cores=n_cores, exact_cases=core_exact))

    bundle = {
        "schema_version": "v3.2-colab-cpu-baselines",
        "generated_at": _utc_now(),
        "cpu": _cpu_meta(),
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nWrote {len(runs)} CPU baseline runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
