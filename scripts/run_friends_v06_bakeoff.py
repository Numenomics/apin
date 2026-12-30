#!/usr/bin/env python3
"""Run the metered Cascade v0.5.3 vs SOTA baseline bake-off on the expanded Friends v0.6 suite.

Uses `apin_eval.eval_orchestrator` with `libapin_meter.so` (including `apin#79` HVP/Hessian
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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import eval_orchestrator as co


CPU_DEFAULT_PEERS: tuple[str, ...] = (
    "nutpie",
    "nutpie_low_rank",
    "walnutpie",
    "cmdstan_diag_e",
    "cmdstan_dense_e",
    "stanli",
    "numpyro",
    "blackjax_nuts",
    "blackjax_smc",
)


def _physical_core_pools(threads: int, parallel_shards: int) -> list[list[int]]:
    """Strictly disjoint physical core CPU pools (no overlapping CPU 0 or SMT siblings)."""
    pairs = co.cpu_pairs()
    if not pairs:
        return [[0]]
    need = max(1, int(threads))
    n_par = max(1, int(parallel_shards))
    if n_par <= 1:
        # Uncontended sequential run: expose the first `need` physical cores (primary thread each).
        chosen = [p[0] for p in pairs[:need]]
        return [chosen]
    # Assign strictly disjoint chunks of physical cores to each concurrent worker slot.
    pools: list[list[int]] = []
    usable = len(pairs)
    chunk = max(1, min(need, usable // n_par))
    for slot in range(n_par):
        lo = slot * chunk
        hi = lo + chunk
        if hi > usable:
            break
        pools.append([p[0] for p in pairs[lo:hi]])
    return pools or [[pairs[0][0]]]


def _run_shards_with_disjoint_pools(
    shard_specs: list[tuple[dict[str, Any], str, str, str | None]],
    core_pools: list[list[int]],
    parallel: int,
    *,
    runner: Any = None,
    on_done: Any = None,
) -> list[str]:
    """Run shard specs while guaranteeing no two concurrent workers share a core pool.

    Assigning pools statically via ``core_pools[s % len(core_pools)]`` lets a faster
    shard finish and launch ``s + len(core_pools)`` onto the same physical cores as a
    still-running earlier shard, triggering CPU contention and >5% drift quarantine.
    Leasing an idle pool per in-flight future prevents self-inflicted core overlap.
    """
    if runner is None:
        runner = _run_one_shard
    effective_parallel = min(max(1, int(parallel)), max(1, len(core_pools)))
    completed: list[str] = []
    if effective_parallel <= 1:
        pool = core_pools[0]
        pairs = [(pool[0], None)]
        for shard_doc, work_dir, out_p, arm in shard_specs:
            p_done = runner((shard_doc, work_dir, out_p, pairs, pool, arm))
            completed.append(p_done)
            if on_done is not None:
                on_done(p_done)
        return completed

    free_pools: list[list[int]] = [list(p) for p in core_pools[:effective_parallel]]
    pending = list(shard_specs)
    in_flight: dict[Any, list[int]] = {}
    with ProcessPoolExecutor(max_workers=effective_parallel) as ex:
        while pending or in_flight:
            while pending and free_pools:
                pool = free_pools.pop(0)
                shard_doc, work_dir, out_p, arm = pending.pop(0)
                pairs = [(pool[0], None)]
                fut = ex.submit(runner, (shard_doc, work_dir, out_p, pairs, pool, arm))
                in_flight[fut] = pool
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                pool = in_flight.pop(fut)
                free_pools.append(pool)
                p_done = fut.result()
                completed.append(p_done)
                if on_done is not None:
                    on_done(p_done)
    return completed


def _run_one_shard(args: tuple[dict[str, Any], str, str, list[tuple[int, int | None]], list[int], str | None]) -> str:
    shard_doc, work_dir, out_path, pairs, pin_cpus, arm = args
    os.environ.setdefault("APIN_METER_SO", str((ROOT / "target" / "release" / "libapin_meter.so").resolve()))
    if arm:
        os.environ["NUMENOMICS_CASCADE_ARM"] = arm
    if pin_cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(pin_cpus))
    res = co.run_worker(
        shard_doc,
        Path(work_dir),
        pairs=pairs,
        prewarm_seconds=float(shard_doc.get("prewarm_seconds") or 0.0),
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, default=co._json_default), encoding="utf-8")
    return out_path


def _short_method_label(method: str, cascade_label: str) -> str:
    base = method.split(":", 1)[0]
    if base == "numenomics_whitebox":
        return f"{cascade_label}_whitebox"
    if base == "numenomics_blackbox":
        return f"{cascade_label}_blackbox"
    if base in ("numenomics", "bridgestan"):
        return cascade_label
    return method


def _seed_diag_clean_for_silent_fail(
    s_clean: Any,
    s_rhat: Any,
    s_divs: Any,
    *,
    divs_unreported: bool = False,
) -> bool:
    """Return True iff an individual seed has affirmative clean diagnostics for silent_fail.

    Requires `not divs_unreported`, `s_clean is True`, finite `s_rhat <= 1.01`, AND a real
    non-None divergence count `s_divs == 0`. Missing divergence evidence or `s_clean is None`
    never qualifies as a verified silent failure.
    """
    if divs_unreported or s_clean is not True:
        return False
    has_rhat = isinstance(s_rhat, (int, float)) and not isinstance(s_rhat, bool) and math.isfinite(s_rhat)
    if not has_rhat or s_rhat > 1.01:
        return False
    if (
        s_divs is None
        or isinstance(s_divs, bool)
        or not isinstance(s_divs, (int, float))
        or not math.isfinite(s_divs)
        or s_divs != 0
    ):
        return False
    return True


def _seed_failed_accuracy(
    s_rung: Any,
    s_rel: Any,
    s_bess: Any,
    *,
    has_rung: bool,
) -> bool:
    """Return True iff an individual seed failed accuracy (rung=='none', silent_fail, or seed bias_ess <= 15).

    Explicit runtime errors/timeouts (`s_rel in ("error", "timeout")`) are never silent failures.
    """
    if s_rel in ("error", "timeout"):
        return False
    if has_rung and (s_rung is None or str(s_rung).strip().lower() in ("none", "")):
        return True
    if s_rel == "silent_fail":
        return True
    if (
        isinstance(s_bess, (int, float))
        and not isinstance(s_bess, bool)
        and math.isfinite(s_bess)
        and s_bess <= 15.0
    ):
        return True
    return False


def format_gap_table(doc: dict[str, Any], *, cascade_label: str = "cascade_v06") -> tuple[str, list[dict[str, Any]]]:
    """Render per-target gap table and detect any verified silent failures."""
    lines: list[str] = []
    silent_flags: list[dict[str, Any]] = []
    lines.append(
        "| Target | Method | Contract | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean (R̂≤1.05) | R̂≤1.01 | R-hat | Divs | MaxTD | Compile (s) | Warmup (s) | Sample (s) | Total (s) | Wall (s) | Evals |"
    )
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for cid in doc["case_ids"]:
        ms = doc.get("per_case", {}).get(cid, {})
        for m in doc["methods"]:
            v = ms.get(m)
            if not v:
                continue
            short = _short_method_label(m, cascade_label)
            diag_meta = v.get("diagnostics") or {}
            contract = v.get("access_contract") or diag_meta.get("access_contract") or "—"
            status_map = v.get("status") or {}
            n_seeds = int(v.get("n", 0) or 0)
            if n_seeds > 0 and status_map.get("unavailable", 0) == n_seeds:
                lines.append(
                    f"| `{cid}` | `{short}` | `{contract}` | — | — | — | N/A (unavail) | N/A (unavail) | — | — | — | — | — | — | — | — | — |"
                )
                continue

            bess = (v.get("bias_ess") or {}).get("bias_ess")
            wall = v.get("median_wall_s")
            compile_s = v.get("median_compile_s")
            warmup_s = v.get("median_warmup_s")
            sample_s = v.get("median_sample_s") if v.get("median_sample_s") is not None else v.get("median_sampling_s")
            total_s = v.get("median_total_s")
            ev = v.get("median_evals")
            rhat = v.get("median_max_rhat")
            divs = v.get("median_divs")
            td_hits = v.get("median_max_treedepth_hits")
            td_pct = v.get("median_max_treedepth_pct")
            divs_unreported = bool(v.get("divs_unreported") or diag_meta.get("divs_unreported"))
            clean_list = v.get("seed_diag_clean") or []
            n_clean = sum(1 for x in clean_list if x is True)
            if divs_unreported:
                all_failed_conv = bool(clean_list) and all(x is False for x in clean_list)
                diag_clean_cell = f"0/{n_seeds} (no divs)" if all_failed_conv else "N/A (no divs)"
            else:
                diag_clean_cell = f"{n_clean}/{n_seeds}"
            rhat_list = v.get("seed_max_rhat") or []
            n_rhat_101 = sum(1 for x in rhat_list if isinstance(x, (int, float)) and math.isfinite(x) and x <= 1.01)
            rhat_101_cell = f"{n_rhat_101}/{len(rhat_list)}" if rhat_list else "—"
            bess_s = (bess / wall) if (bess is not None and wall and wall > 0) else None
            bess_1k = (1000.0 * bess / ev) if (bess is not None and ev and ev > 0) else None

            has_td_hits = isinstance(td_hits, (int, float)) and not isinstance(td_hits, bool) and math.isfinite(td_hits)
            has_td_pct = isinstance(td_pct, (int, float)) and not isinstance(td_pct, bool) and math.isfinite(td_pct)
            if has_td_hits and has_td_pct:
                max_td_cell = f"{td_hits:.0f} ({td_pct:.1f}%)"
            elif has_td_hits:
                max_td_cell = f"{td_hits:.0f}"
            elif has_td_pct:
                max_td_cell = f"{td_pct:.1f}%"
            else:
                max_td_cell = "—"

            fmt = lambda x, p=1: f"{x:.{p}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else "—"
            lines.append(
                f"| `{cid}` | `{short}` | `{contract}` | {fmt(bess, 1)} | {fmt(bess_s, 2)} | {fmt(bess_1k, 3)} | "
                f"{diag_clean_cell} | {rhat_101_cell} | {fmt(rhat, 3)} | {fmt(divs, 0)} | {max_td_cell} | "
                f"{fmt(compile_s, 2)} | {fmt(warmup_s, 2)} | {fmt(sample_s, 2)} | {fmt(total_s, 2)} | {fmt(wall, 2)} | {fmt(ev, 0)} |"
            )

            # Silent failure detector: require the SAME individual seed to both fail accuracy
            # and report clean diagnostics (diag_clean / max_rhat <= 1.01 / divs == 0), falling
            # back to the aggregate check only when per-seed records are absent.
            rung_list = v.get("seed_rung") or []
            rel_list = v.get("seed_reliability") or []
            seed_bess_list = v.get("seed_bias_ess") or []
            divs_list = v.get("seed_divs") or []
            has_seed_acc = bool(rung_list or rel_list or seed_bess_list)
            has_seed_diag = bool(clean_list or rhat_list or divs_list)

            if has_seed_acc and has_seed_diag:
                n_seed_rec = max(len(rung_list), len(rel_list), len(seed_bess_list))
                silent_seed_indices: list[int] = []
                for idx in range(n_seed_rec):
                    s_rung = rung_list[idx] if idx < len(rung_list) else None
                    s_rel = rel_list[idx] if idx < len(rel_list) else None
                    s_bess = seed_bess_list[idx] if idx < len(seed_bess_list) else None
                    s_clean = clean_list[idx] if idx < len(clean_list) else None
                    s_rhat = rhat_list[idx] if idx < len(rhat_list) else None
                    s_divs = divs_list[idx] if idx < len(divs_list) else None
                    if _seed_failed_accuracy(
                        s_rung, s_rel, s_bess, has_rung=(idx < len(rung_list))
                    ) and _seed_diag_clean_for_silent_fail(
                        s_clean, s_rhat, s_divs, divs_unreported=divs_unreported
                    ):
                        silent_seed_indices.append(idx)
                if silent_seed_indices:
                    first = silent_seed_indices[0]
                    flag_rhat = (
                        rhat_list[first]
                        if first < len(rhat_list) and rhat_list[first] is not None
                        else rhat
                    )
                    flag_divs = (
                        divs_list[first]
                        if first < len(divs_list) and divs_list[first] is not None
                        else divs
                    )
                    silent_flags.append(
                        {
                            "case_id": cid,
                            "method": short,
                            "access_contract": contract,
                            "bias_ess": (
                                round(float(bess), 2)
                                if isinstance(bess, (int, float)) and math.isfinite(bess)
                                else None
                            ),
                            "max_rhat": (
                                round(float(flag_rhat), 4)
                                if isinstance(flag_rhat, (int, float)) and math.isfinite(flag_rhat)
                                else None
                            ),
                            "divs": None if flag_divs is None else int(flag_divs),
                            "reliability": v.get("reliability"),
                            "silent_fail_seeds": silent_seed_indices,
                        }
                    )
            elif (
                not divs_unreported
                and (v.get("diag_clean") is True or (bool(clean_list) and any(x is True for x in clean_list)))
                and rhat is not None
                and math.isfinite(rhat)
                and rhat <= 1.01
                and divs is not None
                and not isinstance(divs, bool)
                and math.isfinite(divs)
                and divs == 0
                and bess is not None
                and (bess <= 15.0 or v.get("reliability") == "silent_fail")
            ):
                silent_flags.append(
                    {
                        "case_id": cid,
                        "method": short,
                        "access_contract": contract,
                        "bias_ess": round(float(bess), 2),
                        "max_rhat": round(float(rhat), 4),
                        "divs": int(divs),
                        "reliability": v.get("reliability"),
                    }
                )
    return "\n".join(lines), silent_flags


def _expand_method_spec(spec: str, worker_path: str) -> str:
    if spec == "numenomics":
        return f"numenomics:{worker_path}"
    if spec == "numenomics_whitebox":
        return f"numenomics_whitebox:{worker_path}"
    if spec == "numenomics_blackbox":
        return f"numenomics_blackbox:{worker_path}"
    return spec


def _format_provenance_header(doc: dict[str, Any], *, cascade_label: str) -> str:
    contracts = sorted(
        {
            str(v.get("access_contract") or (v.get("diagnostics") or {}).get("access_contract"))
            for ms in (doc.get("per_case") or {}).values()
            for v in ms.values()
            if (v.get("access_contract") or (v.get("diagnostics") or {}).get("access_contract"))
        }
    )
    lines = [
        f"# {cascade_label} Metered Baseline Bake-Off (`{doc.get('split')}`)",
        "",
        f"- **plan_id:** `{doc.get('plan_id')}`",
        f"- **split:** `{doc.get('split')}`",
        f"- **hardware_profile:** `{doc.get('hardware_profile')}`",
        f"- **numenomics_git_sha:** `{doc.get('numenomics_git_sha')}`",
        f"- **worker_sha256:** `{doc.get('worker_sha256')}`",
        f"- **quarantined_shards:** `{doc.get('quarantined_shards')}` (`{doc.get('quarantine_policy')}`)",
        f"- **access_contract:** `{', '.join(contracts) if contracts else '—'}`",
    ]
    ta = doc.get("thermal_audit")
    if isinstance(ta, dict):
        status_str = "PASS" if ta.get("passed") else "FAIL"
        lines.append(
            f"- **thermal_audit:** `{status_str}` "
            f"(freq_spread=`{ta.get('max_freq_spread_pct')}%`, "
            f"temp_spread=`{ta.get('max_temp_spread_c')}C`, "
            f"throttle_events=`{ta.get('throttle_events')}`, "
            f"reason=`{ta.get('reason')}`)"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="applied_v06")
    p.add_argument("--cases", nargs="*", default=None)
    p.add_argument("--worker", required=True, help="Path to release numenomics-worker binary")
    p.add_argument("--arm", default=None, help="Optional Cascade arm (e.g., v06)")
    p.add_argument("--dual-mode", action="store_true", help="Run both numenomics_whitebox and numenomics_blackbox on the same plan_id")
    p.add_argument("--methods", nargs="*", default=None, help="Optional subset of methods ('numenomics', 'numenomics_whitebox', 'numenomics_blackbox')")
    p.add_argument("--n-seeds", type=int, default=4)
    p.add_argument("--n-draws", type=int, default=4000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n-shards", type=int, default=None, help="Override shard count (default: number of cases)")
    p.add_argument("--parallel-shards", type=int, default=1, help="Number of concurrent shards (default 1 = uncontended sequential)")
    p.add_argument("--include-quarantined", action="store_true", help="Include drift-quarantined shards in aggregates (default False)")
    p.add_argument("--prewarm-seconds", type=float, default=0.0, help="Steady-state FP64 pre-warm duration in seconds before timing (default 0.0; sweep CLI uses 60)")
    p.add_argument("--balanced-peer-order", action=argparse.BooleanOptionalAction, default=True, help="Use Williams balanced cyclic contender ordering across seeds (default True)")
    p.add_argument("--jax-cache-dir", type=Path, default=None, help="Opt-in JAX_COMPILATION_CACHE_DIR for JAX peers (unset by default)")
    p.add_argument("--allow-thermal-audit-fail", action="store_true", help="Allow exiting 0 even when thermal_audit fails (default False)")
    p.add_argument("--allow-dirty", action="store_true", help="Allow running with a dirty numenomics git working tree")
    p.add_argument("--timeout", type=float, default=240.0, help="Per-cell peer timeout seconds")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/apin-friends-v06-bakeoff"))
    p.add_argument("--out-json", type=Path, default=ROOT / "flywheel" / "baselines" / "sota_bakeoff_friends_v06.json")
    p.add_argument("--out-md", type=Path, default=ROOT / "flywheel" / "baselines" / "sota_bakeoff_friends_v06_table.md")
    args = p.parse_args()

    if args.jax_cache_dir is not None:
        jax_dir = args.jax_cache_dir.expanduser().resolve()
        jax_dir.mkdir(parents=True, exist_ok=True)
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(jax_dir)

    worker_path = str(Path(args.worker).expanduser().resolve())
    git_sha = co._resolve_numenomics_git_sha(Path(worker_path))
    if git_sha and git_sha.endswith("-dirty") and not args.allow_dirty:
        raise SystemExit(
            f"Refusing official bake-off on dirty numenomics tree ({git_sha}). "
            "Commit changes or pass --allow-dirty for exploratory runs."
        )

    hero_specs = (
        [f"numenomics_whitebox:{worker_path}", f"numenomics_blackbox:{worker_path}"]
        if args.dual_mode
        else [f"numenomics:{worker_path}"]
    )
    default_methods = [
        *hero_specs,
        *CPU_DEFAULT_PEERS,
    ]
    if args.methods:
        methods = [_expand_method_spec(m, worker_path) for m in args.methods]
        if args.dual_mode:
            for hs in reversed(hero_specs):
                if hs not in methods:
                    methods.insert(0, hs)
    else:
        methods = default_methods
    if args.arm in ("v08", "cascade_v08", "v0.8"):
        cascade_label = "cascade_v08"
    elif args.arm in ("v06", "cascade_v06", "v0.6"):
        cascade_label = "cascade_v06"
    elif args.arm in ("v05", "cascade_v05", "v0.5"):
        cascade_label = "cascade_v053"
    else:
        cascade_label = "cascade_v07"
    bud = co.sota_bakeoff_budget(args.threads)
    bud["max_seconds"] = float(args.timeout)
    bud["peer_timeout_seconds"] = float(args.timeout)

    cases = tuple(args.cases) if args.cases else ()
    n_cases = len(co.resolve_split_cases(cases, None if cases else args.split)[0])
    n_shards = max(1, int(args.n_shards)) if args.n_shards is not None else n_cases

    plan = co.make_plan(
        cases,
        methods,
        split=args.split if not cases else None,
        n_seeds=args.n_seeds,
        n_draws=args.n_draws,
        n_shards=n_shards,
        budget=bud,
        n_null=200,
        balanced_peer_order=bool(args.balanced_peer_order),
    )
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")

    # Assign strictly disjoint physical core pools across parallel shards (no SMT overlap).
    core_pools = _physical_core_pools(args.threads, args.parallel_shards)
    effective_parallel = min(max(1, int(args.parallel_shards)), len(core_pools))
    shard_specs: list[tuple[dict[str, Any], str, str, str | None]] = []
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
            **({"prewarm_seconds": 10.0} if float(args.prewarm_seconds) > 0.0 else {}),
        }
        shard_specs.append((shard_doc, str(args.work_dir / f"w_{s:03d}"), str(out_p), args.arm))

    if shard_specs and float(args.prewarm_seconds) > 0.0:
        from apin_eval.thermal_telemetry import run_steady_state_prewarm

        prewarm_cpus = sorted({c for pool in core_pools[:effective_parallel] for c in pool})
        print(f"Pre-warming CPUs {prewarm_cpus} for {args.prewarm_seconds:g}s...", flush=True)
        pw = run_steady_state_prewarm(prewarm_cpus, seconds=float(args.prewarm_seconds))
        print(
            f"  pre-warm done ({pw['elapsed_s']}s): Tctl {pw['pkg_temp_c_start']} -> {pw['pkg_temp_c_end']} C, "
            f"freq {pw['freq_mhz_start']} -> {pw['freq_mhz_end']} MHz",
            flush=True,
        )

    t0 = time.perf_counter()
    print(f"Running {len(shard_specs)}/{n_shards} shards (parallel={effective_parallel}, methods={len(methods)})...", flush=True)
    _run_shards_with_disjoint_pools(
        shard_specs,
        core_pools,
        effective_parallel,
        on_done=lambda p_done: print(f"  done {Path(p_done).name} ({time.perf_counter()-t0:.1f}s)", flush=True),
    )

    shard_results = [json.loads(p.read_text(encoding="utf-8")) for p in shard_paths]
    thermal_audit_out = args.out_json.parent / "thermal_audit.json"
    doc = co.collect(
        plan,
        shard_results,
        include_quarantined=bool(args.include_quarantined),
        require_complete=False,
        max_bytes=None,
        thermal_audit_path=thermal_audit_out,
    )
    if "thermal_audit" in doc:
        ta = doc["thermal_audit"]
        print(
            f"Thermal audit ({'PASS' if ta['passed'] else 'FAIL'}): "
            f"freq_spread={ta['max_freq_spread_pct']}%, temp_spread={ta['max_temp_spread_c']}C, "
            f"p={ta['freq_p_value']} -> {thermal_audit_out}",
            flush=True,
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(co.dump_run(doc))
    table_md, silent = format_gap_table(doc, cascade_label=cascade_label)
    md_content = _format_provenance_header(doc, cascade_label=cascade_label) + table_md + "\n"
    if silent:
        md_content += "\n## Potential Verified Silent Failures\n\n```json\n" + json.dumps(silent, indent=2) + "\n```\n"
    args.out_md.write_text(md_content, encoding="utf-8")
    print("\n" + table_md, flush=True)
    if silent:
        print("\nSILENT FAILURE CANDIDATES:", json.dumps(silent, indent=2), flush=True)
    if isinstance(doc.get("thermal_audit"), dict) and not doc["thermal_audit"].get("passed", True):
        if not args.allow_thermal_audit_fail:
            raise SystemExit(
                f"Thermal audit FAILED: {doc['thermal_audit'].get('reason')} "
                f"(see {thermal_audit_out}; pass --allow-thermal-audit-fail to override)"
            )


if __name__ == "__main__":
    main()
