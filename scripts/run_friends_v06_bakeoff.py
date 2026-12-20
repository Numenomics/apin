#!/usr/bin/env python3
"""Run the metered Cascade v0.5.3 vs SOTA baseline bake-off on the expanded Friends v0.6 suite.

Uses `apin_eval.colab_orchestrator` with `libapin_meter.so` (including `apin#79` HVP/Hessian
gradient-equivalent metering) and `sota_bakeoff_budget(threads=4)` (`4` chains, `4` threads,
`1000` warmup, `1000` draws/chain = `4000` draws, `block_split_ref=True`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import colab_orchestrator as co
from apin_eval.friends_v06 import FRIENDS_V06_CASE_IDS


def _run_one_shard(args: tuple[dict[str, Any], str, str, list[tuple[int, int | None]], str | None]) -> str:
    shard_doc, work_dir, out_path, pairs, arm = args
    os.environ.setdefault("APIN_METER_SO", str((ROOT / "target" / "release" / "libapin_meter.so").resolve()))
    if arm:
        os.environ["NUMENOMICS_CASCADE_ARM"] = arm
    res = co.run_worker(shard_doc, Path(work_dir), pairs=pairs)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, default=co._json_default), encoding="utf-8")
    return out_path


def format_gap_table(doc: dict[str, Any], *, cascade_label: str = "cascade_v053") -> tuple[str, list[dict[str, Any]]]:
    """Render per-target gap table and detect any verified silent failures."""
    lines: list[str] = []
    silent_flags: list[dict[str, Any]] = []
    lines.append(
        "| Target | Method | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean | R-hat | Divs | Wall (s) | Evals |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")

    for cid in doc["case_ids"]:
        ms = doc.get("per_case", {}).get(cid, {})
        for m in doc["methods"]:
            v = ms.get(m)
            if not v:
                continue
            short = cascade_label if m.startswith("numenomics") else m
            bess = (v.get("bias_ess") or {}).get("bias_ess")
            wall = v.get("median_wall_s")
            ev = v.get("median_evals")
            rhat = v.get("median_max_rhat")
            divs = v.get("median_divs")
            n_seeds = int(v.get("n", 0) or 0)
            clean_list = v.get("seed_diag_clean") or []
            n_clean = sum(1 for x in clean_list if x is True)
            bess_s = (bess / wall) if (bess is not None and wall and wall > 0) else None
            bess_1k = (1000.0 * bess / ev) if (bess is not None and ev and ev > 0) else None

            fmt = lambda x, p=1: f"{x:.{p}f}" if isinstance(x, (int, float)) and math.isfinite(x) else "—"
            lines.append(
                f"| `{cid}` | `{short}` | {fmt(bess, 1)} | {fmt(bess_s, 2)} | {fmt(bess_1k, 3)} | "
                f"{n_clean}/{n_seeds} | {fmt(rhat, 3)} | {fmt(divs, 0)} | {fmt(wall, 2)} | {fmt(ev, 0)} |"
            )

            # Silent failure detector: max_rhat <= 1.01, 0 divs, materially biased (bias_ess <= 15 or silent_fail)
            if (
                rhat is not None
                and rhat <= 1.01
                and (divs is None or divs == 0)
                and bess is not None
                and (bess <= 15.0 or v.get("reliability") == "silent_fail")
            ):
                silent_flags.append(
                    {
                        "case_id": cid,
                        "method": short,
                        "bias_ess": round(float(bess), 2),
                        "max_rhat": round(float(rhat), 4),
                        "divs": 0 if divs is None else int(divs),
                        "reliability": v.get("reliability"),
                    }
                )
    return "\n".join(lines), silent_flags


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="applied_v06")
    p.add_argument("--cases", nargs="*", default=None)
    p.add_argument("--worker", required=True, help="Path to release numenomics-worker binary")
    p.add_argument("--arm", default=None, help="Optional Cascade arm (e.g., v06)")
    p.add_argument("--methods", nargs="*", default=None, help="Optional subset of methods (use 'numenomics' for worker)")
    p.add_argument("--n-seeds", type=int, default=4)
    p.add_argument("--n-draws", type=int, default=4000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--parallel-shards", type=int, default=3)
    p.add_argument("--timeout", type=float, default=240.0, help="Per-cell peer timeout seconds")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/apin-friends-v06-bakeoff"))
    p.add_argument("--out-json", type=Path, default=ROOT / "flywheel" / "baselines" / "sota_bakeoff_friends_v06.json")
    p.add_argument("--out-md", type=Path, default=ROOT / "flywheel" / "baselines" / "sota_bakeoff_friends_v06_table.md")
    args = p.parse_args()

    worker_path = str(Path(args.worker).expanduser().resolve())
    default_methods = [
        f"numenomics:{worker_path}",
        "nutpie",
        "cmdstan_diag_e",
        "numpyro",
        "blackjax_nuts",
        "walnutpie",
    ]
    if args.methods:
        methods = [f"numenomics:{worker_path}" if m == "numenomics" else m for m in args.methods]
    else:
        methods = default_methods
    cascade_label = "cascade_v06" if args.arm in ("v06", "cascade_v06", "v0.6") else "cascade_v053"
    bud = co.sota_bakeoff_budget(args.threads)
    bud["max_seconds"] = float(args.timeout)
    bud["peer_timeout_seconds"] = float(args.timeout)

    cases = tuple(args.cases) if args.cases else ()
    # One shard per target model (block_idx % n_cases == case_idx) so each model compiles ONCE across all seeds!
    n_cases = len(cases) if cases else len(FRIENDS_V06_CASE_IDS)
    n_shards = n_cases

    plan = co.make_plan(
        cases,
        methods,
        split=args.split if not cases else None,
        n_seeds=args.n_seeds,
        n_draws=args.n_draws,
        n_shards=n_shards,
        budget=bud,
        n_null=200,
    )
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")

    # Assign disjoint CPU ranges for parallel shards
    n_cpus = os.cpu_count() or 8
    step = max(args.threads, n_cpus // max(1, args.parallel_shards))
    shard_jobs = []
    shard_paths = []
    for s in range(n_shards):
        out_p = args.work_dir / f"shard_{s:03d}.json"
        shard_paths.append(out_p)
        if out_p.is_file():
            continue
        shard_doc = {
            **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
            "shard": s,
            "cells": [c.to_json() for c in co.shard_cells(plan, s)],
        }
        base_cpu = (s % max(1, args.parallel_shards)) * step
        pairs = [(base_cpu % n_cpus, None)]
        shard_jobs.append((shard_doc, str(args.work_dir / f"w_{s:03d}"), str(out_p), pairs, args.arm))

    t0 = time.perf_counter()
    print(f"Running {len(shard_jobs)}/{n_shards} shards (parallel={args.parallel_shards}, methods={len(methods)})...", flush=True)
    if args.parallel_shards <= 1:
        for job in shard_jobs:
            p_done = _run_one_shard(job)
            print(f"  done {Path(p_done).name} ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.parallel_shards) as ex:
            futs = {ex.submit(_run_one_shard, job): job[2] for job in shard_jobs}
            for fut in as_completed(futs):
                p_done = fut.result()
                print(f"  done {Path(p_done).name} ({time.perf_counter()-t0:.1f}s)", flush=True)

    shard_results = [json.loads(p.read_text(encoding="utf-8")) for p in shard_paths]
    doc = co.collect(plan, shard_results, include_quarantined=True, require_complete=False, max_bytes=None)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(co.dump_run(doc))
    table_md, silent = format_gap_table(doc, cascade_label=cascade_label)
    md_content = "# Friends v0.6 Metered Baseline Bake-Off\n\n" + table_md + "\n"
    if silent:
        md_content += "\n## Potential Verified Silent Failures\n\n```json\n" + json.dumps(silent, indent=2) + "\n```\n"
    args.out_md.write_text(md_content, encoding="utf-8")
    print("\n" + table_md, flush=True)
    if silent:
        print("\nSILENT FAILURE CANDIDATES:", json.dumps(silent, indent=2), flush=True)


if __name__ == "__main__":
    main()
