#!/usr/bin/env python3
"""Run nutpie 0.16.11 blackbox NUTS cleanly on Colab CPU VM across cpu-1/core, cpu-1/frontier, cpu-N/core."""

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
import nutpie
import nutpie.compiled_pyfunc as cp

APIN_ROOT = Path("/content/apin_work/apin")
OUT_JSON = Path("/content/cpu_nutpie_results.json")
sys.path.insert(0, str(APIN_ROOT))

from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.manifests import build_ill_cond_gaussian_100d_case, build_student_t_mix_10d_case
from apin_eval.panels import _normalize_panel_weights, build_core_panel, build_frontier_panel
from apin_eval.scorer import score_benchmark

CPU_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=1.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=5.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=15.0, weight=1.0),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cpu_meta() -> dict[str, Any]:
    return {"machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version()}


def _run_nutpie_suite(profile: str, suite: str, cores: int, cases: list[Any], reps: int = 3) -> dict[str, Any]:
    print(f"\n=== {profile}/{suite}: nutpie_nuts (cores={cores}) ===", flush=True)
    subs: list[RunSubmission] = []
    for pcase in cases:
        dim = pcase.target.dim
        logp_grad = pcase.target.log_density_gradient

        def make_logp_fn():
            def _lp(x: np.ndarray, **kw: Any) -> tuple[float, np.ndarray]:
                lp, g = logp_grad(np.asarray(x, dtype=np.float64))
                return float(lp), np.asarray(g, dtype=np.float64)
            return _lp

        def make_expand_fn(*args: Any):
            def _exp(x: np.ndarray, **kw: Any) -> dict[str, np.ndarray]:
                return {"x": np.asarray(x, dtype=np.float64).copy()}
            return _exp

        compiled = cp.from_pyfunc(
            dim,
            make_logp_fn,
            make_expand_fn,
            [np.dtype("float64")],
            [(dim,)],
            ["x"],
        )
        for rep in range(reps):
            t0 = time.perf_counter()
            try:
                trace = nutpie.sample(
                    compiled,
                    chains=4,
                    tune=400,
                    draws=400,
                    cores=cores,
                    seed=300 + rep,
                    progress_bar=False,
                )
                wall = time.perf_counter() - t0
                arr = np.asarray(trace.posterior["x"].values, dtype=np.float64).reshape(-1, dim)
                ok = np.all(np.isfinite(arr))
                subs.append(RunSubmission(case_id=pcase.case_id, method_id="nutpie_nuts", run_id=rep, status="ok" if ok else "error", wall_seconds=wall, draws=arr if ok else None))
                print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall:.3f}s shape={arr.shape}", flush=True)
            except Exception as exc:
                wall = time.perf_counter() - t0
                traceback.print_exc()
                subs.append(RunSubmission(case_id=pcase.case_id, method_id="nutpie_nuts", run_id=rep, status="error", wall_seconds=wall, draws=None, error=str(exc)))

    rep = score_benchmark([c.case_spec for c in cases], subs, budgets=CPU_BUDGETS, rungs=DEFAULT_RUNGS, expected_replicates=reps)
    matrix = {}
    for rung in DEFAULT_RUNGS:
        row = {}
        for b in CPU_BUDGETS:
            val = rep.scores.get(("nutpie_nuts", b.name, rung.name))
            row[b.name] = round(float(val), 6) if val is not None else None
        wavg = rep.weighted_avg_by_rung.get(("nutpie_nuts", rung.name))
        row["weighted_avg"] = round(float(wavg), 6) if wavg is not None else None
        matrix[rung.name] = row
    walls = [s.wall_seconds for s in subs if s.status == "ok" and math.isfinite(s.wall_seconds)]
    wall_med = round(float(np.median(walls)), 4) if walls else None
    case_rows = []
    for (m_id, cid), cs in rep.error_summaries.items():
        if m_id != "nutpie_nuts":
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
    print(f"  => nutpie_nuts ({profile}/{suite}): S_std={s_std} S_exp={s_exp} wall={wall_med}s", flush=True)
    return {
        "id": f"snap:posterior:{profile}:{suite}:nutpie_nuts",
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": "blackbox",
        "workload": "single",
        "hardware_profile": profile,
        "suite": suite,
        "method": "nutpie_nuts",
        "method_family": "nutpie_nuts",
        "role": "baseline",
        "language": "Rust",
        "timing_mode": "warm",
        "s_exploratory": s_exp,
        "s_standard": s_std,
        "s_precision": s_prec,
        "primary_score": s_std if s_std is not None else 0.0,
        "wall_s_median": wall_med,
        "state": "verified",
        "method_summary": f"Nutpie 0.16.11 Rust NUTS sampler (4 chains x 400+400, cores={cores}) via blackbox logp_grad callback on Colab CPU.",
        "metrics": {"budgets_s": {b.name: b.max_seconds for b in CPU_BUDGETS}, "matrix": matrix, "cases": case_rows, "cpu": _cpu_meta()},
        "created_at": _utc_now(),
    }


def main() -> int:
    core_exact = build_core_panel(include_stan=False, include_exact=True)
    frontier_cases = _normalize_panel_weights(
        [
            *build_frontier_panel(include_stan=False, include_exact=True),
            build_ill_cond_gaussian_100d_case(eval_n_draws=400, n_calib_runs=12, seed=4210),
            build_student_t_mix_10d_case(eval_n_draws=400, n_calib_runs=12, seed=4220),
        ]
    )
    runs = [
        _run_nutpie_suite("cpu-1", "core", 1, core_exact),
        _run_nutpie_suite("cpu-1", "frontier", 1, frontier_cases),
        _run_nutpie_suite("cpu-N", "core", max(2, os.cpu_count() or 2), core_exact),
    ]
    OUT_JSON.write_text(json.dumps({"schema_version": "v3.2-colab-cpu-nutpie", "generated_at": _utc_now(), "cpu": _cpu_meta(), "runs": runs}, indent=2), encoding="utf-8")
    print(f"Wrote {len(runs)} nutpie runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
