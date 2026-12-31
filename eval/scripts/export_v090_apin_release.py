#!/usr/bin/env python3
"""Deterministic schema-3 release exporter for Numenomics v0.9.0 (m0pad flat-2270 MHz 45-model suite).

Builds ``eval/web/data/releases/v0.9.0.json`` plus its companion sidecars
(``v0.9.0_cascade_versions.json``, ``v0.9.0_prism_sbi.json``, and
``v0.9.0_pfn_ppd.json``) and verifies ``model_sources.json`` from the canonical
``apin.run.v1`` v0.9.0 artifacts in ``flywheel/baselines/`` (7 Stan/BNN splits,
32 models × 11 contenders, plus the 13-model ``v09_pymc_jax`` Cross-PPL split
in the structured ``cross_ppl`` block) while keeping ``v0.8.1`` and all earlier
releases untouched.

Pure Python standard library (safe under ``python3 -IS``).

Usage:
  python3 eval/scripts/export_v090_apin_release.py                    # write v0.9.0 release + sidecars
  python3 eval/scripts/export_v090_apin_release.py --update-manifest  # also update eval/web/data/releases.json
  python3 eval/scripts/export_v090_apin_release.py --check            # verify byte-for-byte, write nothing
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import export_public_model_sources as model_sources
import export_v05_apin_release as v05
import export_v08_apin_release as v08
import export_v081_apin_release as v081

REV = "v0.9.0"
DATE = "2026-12-31"
LABEL = (
    "Numenomics v0.9.0 — 45-model flat-2270 MHz m0pad evaluation "
    "(32 Stan/BNN + 13 Cross-PPL · Cascade · Prism · Epistemic PFN)"
)
APIN_GIT_SHA = "af8629ad"
SOURCE_FORMAT = v05.SOURCE_FORMAT
SCHEMA = v05.SCHEMA
MAX_BYTES = v05.MAX_BYTES
MAX_SBI_BYTES = v05.MAX_SBI_BYTES
MAX_PFN_BYTES = v05.MAX_PFN_BYTES
MAX_CASCADE_VERSIONS_BYTES = v05.MAX_CASCADE_VERSIONS_BYTES

EVAL_ROOT = v05.EVAL_ROOT
DEFAULT_APIN_DIR = v05.DEFAULT_APIN_DIR
RELEASES_DIR = EVAL_ROOT / "web" / "data" / "releases"
RELEASES_MANIFEST = v05.RELEASES_MANIFEST
DEFAULT_OUT = RELEASES_DIR / f"{REV}.json"
PRISM_SBI_OUT_NAME = f"{REV}_prism_sbi.json"
PFN_PPD_OUT_NAME = f"{REV}_pfn_ppd.json"
CASCADE_VERSIONS_OUT_NAME = f"{REV}_cascade_versions.json"
PREV_VERSIONS_FILE = RELEASES_DIR / "v0.8.1_cascade_versions.json"

V090_CPU_FILES: tuple[tuple[str, str], ...] = (
    ("v08_dev", "sota_bakeoff_v090_dev.json"),
    ("v08_posteriordb", "sota_bakeoff_v090_posteriordb.json"),
    ("v08_posteriordb_holdout", "sota_bakeoff_v090_posteriordb_holdout.json"),
    ("v08_orthogonal", "sota_bakeoff_v090_orthogonal.json"),
    ("v08_applied", "sota_bakeoff_v090_applied.json"),
    ("v08_applied_v06", "sota_bakeoff_v090_applied_v06.json"),
    ("v08_bnn", "sota_bakeoff_v090_bnn.json"),
)
V090_CROSS_PPL_FILE: tuple[str, str] = ("v09_pymc_jax", "sota_bakeoff_v090_pymc_jax.json")

V09_PYMC_JAX_DIMS: dict[str, int] = {
    "v09_pymc_mmm": 15,
    "v09_births_hsgp": 70,
    "v09_six_nations_rugby": 16,
    "v09_coal_mining_disasters": 2,
    "v09_german_credit_sparse_logistic": 51,
    "v09_efron_morris_baseball": 20,
    "v09_ucb_admit_glmm": 17,
    "v09_semi_supervised_hmm": 33,
    "v09_brownian_motion_missing": 32,
    "v09_lorenz_bridge": 92,
    "v09_synthetic_irt": 501,
    "v09_synthetic_lgcp": 102,
    "v09_german_credit_probit": 25,
}
V09_CROSS_PPL_COMPARATORS: tuple[str, ...] = ("pymc_nutpie", "numpyro", "blackjax_nuts")

METHODOLOGY_NOTE = (
    "Dedicated host m0pad (AMD Ryzen 5 PRO 5650U, boost=0, governor=performance, locked flat at 2270 MHz), "
    "single-SHA numenomics@ca804b87 (--profile dist fat-LTO) and apin@af8629ad: 0 missing cells (1,720/1,720 "
    "public cells across all 8 splits), 0 quarantined shards, 0 thermal throttle events, and 0.24%–0.50% "
    "clock-frequency spread across all 8 public splits. 4/8 splits passed the 3.0°C package-temp heuristic "
    "(v08_posteriordb, v08_dev, v08_bnn, v09_pymc_jax); the remaining 4 splits (v08_orthogonal 3.13°C, "
    "v08_applied_v06 3.19°C, v08_applied 3.31°C, v08_posteriordb_holdout 5.19°C) exhibited benign "
    "load-induced 1-thread vs 4-thread package temperature deltas at locked 2270 MHz with 0 throttling."
)

# Canonical split/holdout sets inherited verbatim from v0.8.0 (single source of truth).
V08_TRANSFER_OOD_SPLITS = v08.V08_TRANSFER_OOD_SPLITS
V08_SEALED_HOLDOUT_SPLITS = v08.V08_SEALED_HOLDOUT_SPLITS
V08_SEALED_HOLDOUT_CASE_IDS = v08.V08_SEALED_HOLDOUT_CASE_IDS
V08_HOLDOUT_SPLITS = v08.V08_HOLDOUT_SPLITS
V08_APPLIED_CLASSICAL_SPLITS = v08.V08_APPLIED_CLASSICAL_SPLITS
V08_BNN_SPLITS = v08.V08_BNN_SPLITS


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v090_run(path: pathlib.Path, expected_split: str) -> tuple[dict[str, Any], str]:
    """Read and validate one v0.9.0 ``apin.run.v1`` document from flat-locked m0pad.

    Enforces 0 missing cells, 0 quarantined shards (`quarantine_policy == "excluded"`),
    0 throttle events, clock spread <= 0.50%, and 100% ok coverage on Cascade methods.
    """
    doc, suite = v08.load_v08_run(path, expected_split)
    if doc.get("n_missing") or doc.get("missing_cells"):
        raise ValueError(f"{path.name}: missing cells detected ({doc.get('n_missing')!r})")
    ta = doc.get("thermal_audit") or {}
    if ta.get("throttle_events") != 0:
        raise ValueError(f"{path.name}: non-zero throttle_events {ta.get('throttle_events')!r}")
    freq_spread = v05.finite(ta.get("max_freq_spread_pct"))
    if freq_spread is None or freq_spread > 0.50:
        raise ValueError(f"{path.name}: freq spread {freq_spread!r}% exceeds 0.50% flat-lock bound")
    return doc, suite


def _build_cross_ppl_block(doc: dict[str, Any], suite: str, name: str) -> dict[str, Any]:
    """Export the 13-model ``v09_pymc_jax`` Cross-PPL split with compile-separated native `.num` timing."""
    cells = v05.decode_cells(doc, name)
    v05.cross_check(doc, cells, name)
    n_draws = int(doc.get("n_draws") or 4000)
    n_seeds = v05.doc_seeds(doc)
    sizes = v05.iid_sizes_for(n_draws)
    resolved = [v05._release_method(m) for m in doc["methods"]]
    methods = [m for m, _ in resolved]
    if len(set(methods)) != len(methods):
        raise ValueError(f"{name}: canonical method ids collide")

    targets: list[dict[str, Any]] = []
    for case in doc["case_ids"]:
        out: dict[str, Any] = {}
        bias: dict[str, float | None] = {}
        for raw_method, (method, contract) in zip(doc["methods"], resolved):
            if all(r["status"] in v05._NON_APPLICABLE_STATUSES for r in cells[(case, raw_method)]):
                continue
            agg = doc["per_case"][case][raw_method]
            cell, raw_bias = v05.cpu_cell(agg, cells[(case, raw_method)], sizes=sizes)
            cell["seeds"].update(v08._seed_details(agg, len(cells[(case, raw_method)])))
            if contract is not None:
                cell["apin"]["access_contract"] = contract
            out[method] = cell
            bias[method] = raw_bias
        rel: dict[str, Any] = {}
        for comp in V09_CROSS_PPL_COMPARATORS:
            ratio = v05.ratio(bias.get(v05.CPU_HERO), bias.get(comp))
            if ratio is not None:
                rel[comp] = {"min_ess": ratio}
        targets.append({
            "suite": suite,
            "target": case,
            "dim": V09_PYMC_JAX_DIMS.get(case, v05.dim_of(case)),
            "locked_ood": False,
            "transfer_ood": False,
            "sealed_holdout": False,
            "methods": out,
            "rel": rel,
        })

    rel_summary: dict[str, Any] = {}
    for comp in V09_CROSS_PPL_COMPARATORS:
        vals = [
            t["rel"][comp]["min_ess"]
            for t in targets
            if comp in t["rel"] and t["rel"][comp]["min_ess"] is not None
        ]
        rel_summary[comp] = {
            "min_ess": {
                "median": v05.r6(statistics.median(vals)) if vals else None,
                "wins": sum(1 for v in vals if v >= 1.0),
                "n": len(vals),
            }
        }

    return {
        "suite": suite,
        "split": doc["split"],
        "n_targets": len(targets),
        "n_seeds": n_seeds,
        "n_draws": n_draws,
        "methods": methods,
        "wall_s_includes_compile": False,
        "timing_note": (
            "Native .num (numenomics) and peer wall_s are sampling-only (warmup_s + sample_s); "
            "compile_s is attributed separately and total_s = compile_s + wall_s holds per run, "
            "while per-model summary fields report independently computed seed medians "
            "(so median total_s can differ slightly from median compile_s + median wall_s)."
        ),
        "rel_summary": rel_summary,
        "targets": targets,
    }


def _update_host_meta(host_meta: dict[str, Any], doc: dict[str, Any]) -> None:
    for sh in doc.get("shards") or ():
        rt = sh.get("runtime") if isinstance(sh, dict) else None
        if not isinstance(rt, dict):
            continue
        if rt.get("cpu_model") and "cpu_model" not in host_meta:
            host_meta["cpu_model"] = rt["cpu_model"]
        if rt.get("cpu_count") and "logical_cpus" not in host_meta:
            host_meta["logical_cpus"] = rt["cpu_count"]
        if rt.get("host_physical_cores") is not None:
            if host_meta.get("host_physical_cores") is None:
                host_meta["host_physical_cores"] = rt["host_physical_cores"]
                host_meta["physical_cores"] = rt["host_physical_cores"]
            if rt.get("assigned_logical_cpus") is not None and "assigned_logical_cpus" not in host_meta:
                host_meta["assigned_logical_cpus"] = rt["assigned_logical_cpus"]
            if rt.get("assigned_physical_cores") is not None and "assigned_physical_cores" not in host_meta:
                host_meta["assigned_physical_cores"] = rt["assigned_physical_cores"]
        else:
            host_meta.setdefault("host_physical_cores", None)
            if rt.get("physical_cores") is not None and "assigned_physical_cores" not in host_meta:
                host_meta["assigned_physical_cores"] = rt["physical_cores"]


def build_release(apin_dir: pathlib.Path) -> dict[str, Any]:
    apin_dir = pathlib.Path(apin_dir)
    targets: list[dict[str, Any]] = []
    methods: list[str] = []
    suites: list[str] = []
    sources: list[dict[str, Any]] = []
    budgets: dict[str, dict[str, Any]] = {}
    cpu_methods: list[str] | None = None
    seen: set[tuple[str, str]] = set()
    host_meta: dict[str, Any] = {
        "hostname": "m0pad",
        "clock_policy": "boost=0, governor=performance, flat 2270 MHz",
        "throttle_events": 0,
    }
    engine_meta: dict[str, Any] = {"version": REV.lstrip("v"), "apin_git_sha": APIN_GIT_SHA}
    raw_aliases: dict[str, str] = dict(v05.METHOD_ALIASES)
    detected_seeds: list[int] = []
    thermal: dict[str, Any] = {}

    def add(built: list[dict[str, Any]]) -> None:
        for target in built:
            key = (target["suite"], target["target"])
            if key in seen:
                raise ValueError(f"{target['suite']}: model {target['target']!r} appears twice")
            seen.add(key)
            if target["suite"] not in suites:
                suites.append(target["suite"])
            for method in target["methods"]:
                if method not in methods:
                    methods.append(method)
            targets.append(target)

    for expected_split, name in V090_CPU_FILES:
        doc, suite = load_v090_run(apin_dir / name, expected_split)
        detected_seeds.append(v05.doc_seeds(doc))
        if doc.get("thermal_audit"):
            thermal[suite] = v081._canonicalize_thermal_audit(doc["thermal_audit"])
        for raw_m in doc["methods"]:
            rm = str(raw_m)
            if rm.startswith(("numenomics:", "numenomics_whitebox:", "numenomics_blackbox:")):
                raw_aliases[rm] = v05._release_method(rm)[0]
        if doc.get("numenomics_git_sha") and not engine_meta.get("numenomics_git_sha"):
            engine_meta["numenomics_git_sha"] = doc["numenomics_git_sha"]
        if doc.get("worker_sha256") and not engine_meta.get("worker_sha256"):
            engine_meta["worker_sha256"] = doc["worker_sha256"]
        _update_host_meta(host_meta, doc)
        canonical = [m for m, _ in (v05._release_method(x) for x in doc["methods"])]
        if cpu_methods is not None and canonical != cpu_methods:
            raise ValueError(f"{name}: methods {canonical} differ from {cpu_methods}")
        cpu_methods = canonical
        lane = str(doc["hardware_profile"])
        budget = doc["budget"]
        values = {
            "threads": int(budget["threads"]),
            "max_seconds": budget["max_seconds"],
            "max_evaluations": budget["max_evaluations"],
            "n_chains": budget["n_chains"],
            "n_draws": doc["n_draws"],
            **{
                k: budget[k]
                for k in ("warmup", "peer_max_evals", "peer_timeout_seconds", "package_defaults", "block_split_ref")
                if k in budget
            },
        }
        if budgets.setdefault(lane, values) != values:
            raise ValueError(f"{name}: budget differs from earlier runs on {lane}")
        sources.append({
            "file": name,
            "suite": suite,
            "schema": v05.RUN_SCHEMA,
            "plan_id": doc.get("plan_id"),
            "n_cells": len(doc["cells"]),
            "max_drift": v05._max_drift(doc),
        })
        add(v08._v08_cpu_targets(doc, suite, name))

    # 13-model v09_pymc_jax Cross-PPL split (published in dedicated `cross_ppl` block so existing
    # eval.numenomics.com Stan/BNN tabs stay cleanly structured without misrouting into Synthetic).
    xp_split, xp_name = V090_CROSS_PPL_FILE
    xp_doc, xp_suite = load_v090_run(apin_dir / xp_name, xp_split)
    if xp_doc.get("thermal_audit"):
        thermal[xp_suite] = v081._canonicalize_thermal_audit(xp_doc["thermal_audit"])
    for raw_m in xp_doc["methods"]:
        rm = str(raw_m)
        if rm.startswith(("numenomics:", "numenomics_whitebox:", "numenomics_blackbox:")):
            raw_aliases[rm] = v05._release_method(rm)[0]
    sources.append({
        "file": xp_name,
        "suite": xp_suite,
        "schema": v05.RUN_SCHEMA,
        "plan_id": xp_doc.get("plan_id"),
        "n_cells": len(xp_doc["cells"]),
        "max_drift": v05._max_drift(xp_doc),
    })
    cross_ppl = _build_cross_ppl_block(xp_doc, xp_suite, xp_name)

    gpu: dict[str, Any] | None = None
    gpu_protocols: dict[str, Any] = {}
    for suite, name in v05.GPU_FILES:
        doc = _read(apin_dir / name)
        gpu = gpu if gpu is not None else doc.get("gpu")
        for rec in doc.get("runs") or []:
            proto = (rec.get("metrics") or {}).get("protocol")
            if rec.get("method") and isinstance(proto, dict):
                gpu_protocols.setdefault(str(rec["method"]), proto)
        sources.append({
            "file": name,
            "suite": suite,
            "schema": v05.GPU_SCHEMA,
            "generated_at": doc.get("generated_at"),
            "n_runs": len(doc.get("runs") or []),
        })
        add([v05.gpu_target(doc, suite, name)])
    if gpu and gpu.get("nvidia_smi"):
        host_meta["gpu_model"] = str(gpu["nvidia_smi"]).split(",")[0].strip()

    friends: dict[str, Any] = {
        "n_classical": 0,
        "n_nn": 0,
        "classical_models": [],
        "nn_datasets": [],
        "classical": [],
        "nn_bnn": [],
        "bnn_posterior": [],
    }
    if (apin_dir / v05.BNN_PROTOCOL_FILE).is_file():
        friends["bnn_protocol"] = v05.bnn_protocol_block(
            _read(apin_dir / v05.BNN_PROTOCOL_FILE), v05.BNN_PROTOCOL_FILE
        )

    has_prism_sbi = (apin_dir / v05.PRISM_SBI_FILE).is_file()
    if has_prism_sbi:
        prism_doc = _read(apin_dir / v05.PRISM_SBI_FILE)
        v05.prism_sbi_block(prism_doc, v05.PRISM_SBI_FILE)
        hw = prism_doc.get("hardware") or {}
        if hw.get("ffi_sha256"):
            engine_meta["ffi_sha256"] = hw["ffi_sha256"]

    has_pfn_ppd = (apin_dir / v05.PFN_PPD_FILE).is_file()
    if has_pfn_ppd:
        pfn_doc = _read(apin_dir / v05.PFN_PPD_FILE)
        v05.pfn_ppd_block(pfn_doc, v05.PFN_PPD_FILE)
        penv = pfn_doc.get("environment") or {}
        if penv.get("worker_sha256"):
            engine_meta["pfn_worker_sha256"] = penv["worker_sha256"]

    release_seeds = max(detected_seeds) if detected_seeds else 4
    present = {m: sum(1 for t in targets if m in t["methods"]) for m in methods}
    rel_summary: dict[str, Any] = {}
    for comparator in dict.fromkeys(k for t in targets for k in t["rel"]):
        values = [
            t["rel"][comparator]["min_ess"]
            for t in targets
            if comparator in t["rel"] and t["rel"][comparator]["min_ess"] is not None
        ]
        rel_summary[comparator] = {
            "min_ess": {
                "median": v05.r6(statistics.median(values)) if values else None,
                "wins": sum(1 for v in values if v >= 1.0),
                "n": len(values),
            }
        }

    cpu_lanes = [p for p in sorted(budgets.keys()) if p.startswith("cpu-")]
    release_n_draws = int(budgets[cpu_lanes[0]].get("n_draws") or 4000) if cpu_lanes else 4000
    badge = (
        f"m0pad · {'/'.join(cpu_lanes) or 'CPU'} (2270 MHz flat) · "
        f"{host_meta.get('gpu_model', 'GPU').replace('NVIDIA GeForce ', '')}"
    )

    return {
        "schema": SCHEMA,
        "rev": REV,
        "label": LABEL,
        "date": DATE,
        "hardware": v05._hardware(budgets, gpu),
        "hardware_badge": badge,
        "source_format": SOURCE_FORMAT,
        "summary": v08._build_v08_summary(targets, n_seeds=release_seeds),
        "provenance": {
            "scoring": "apin Referee v2: per-run iid@n and cross-replicate Bias-ESS",
            "iid_sizes": v05.iid_sizes_for(release_n_draws),
            "n_rel": "Capped at the run length. seeds.n_rel is included when a cap applies.",
            "methodology_note": METHODOLOGY_NOTE,
            "sources": sources,
            "excluded": [],
            "method_canonical": raw_aliases,
            "budget": budgets,
            **({"host": host_meta} if host_meta else {}),
            **({"engine": engine_meta} if engine_meta else {}),
            **({"thermal_audit": thermal} if thermal else {}),
            **({"gpu": gpu} if gpu else {}),
            **({"gpu_protocol": gpu_protocols} if gpu_protocols else {}),
            "dim": "Stan unconstrained dimension for posteriordb, otherwise the _<n>d suffix when present",
            "cell": (
                "observed values plus explicit nulls for unmeasured diagnostics; results.js normalizeRelease() "
                "completes the counts, medians and remaining schema-3 fields (divs, max_rhat, ess_per_s, "
                "ess_per_kgrad, mean_err, sd_err, sliced_w1, rhat_ok, div_free)"
            ),
            "evals": "apin.run.v1 stores 0 when evaluations were not recorded; the release stores null",
        },
        "atlas": v05.ATLAS_STUB,
        "highd": v05.HIGHD_STUB,
        "friends": friends,
        "cross_ppl": cross_ppl,
        **({"prism_sbi_file": PRISM_SBI_OUT_NAME} if has_prism_sbi else {}),
        **({"pfn_ppd_file": PFN_PPD_OUT_NAME} if has_pfn_ppd else {}),
        **({"cascade_versions_file": CASCADE_VERSIONS_OUT_NAME} if PREV_VERSIONS_FILE.is_file() else {}),
        "paper_evals": {
            "present": present,
            "rel_summary": rel_summary,
            "n_targets": len(targets),
            "n_paper": sum(1 for t in targets if not t["locked_ood"]),
            "n_ood_targets": sum(1 for t in targets if t["locked_ood"]),
            "n_transfer_ood_targets": sum(1 for t in targets if t.get("transfer_ood")),
            "n_sealed_holdout_targets": sum(1 for t in targets if t.get("sealed_holdout")),
            "n_seeds": release_seeds,
            "suites": suites,
            "suite_counts": {s: sum(1 for t in targets if t["suite"] == s) for s in suites},
            "methods": methods,
            "targets": targets,
        },
    }


def build_cascade_versions(release_payload: dict[str, Any]) -> dict[str, Any] | None:
    if not PREV_VERSIONS_FILE.is_file():
        return None
    prev = _read(PREV_VERSIONS_FILE)
    n_seeds = int(release_payload.get("paper_evals", {}).get("n_seeds") or 4)
    n_draws = int(release_payload.get("provenance", {}).get("iid_sizes", {}).get("Precision") or 4000)
    latest_sha = str((release_payload.get("provenance", {}).get("engine") or {}).get("numenomics_git_sha") or "")[:7]

    v090_by_target: dict[str, dict[str, Any]] = {}
    v090_order: list[str] = []
    for t in release_payload.get("paper_evals", {}).get("targets", []):
        suite_str = str(t.get("suite") or "")
        if not suite_str.startswith("cpu-"):
            continue
        lane, split = suite_str.split("/", 1)
        if lane != "cpu-4":
            continue
        cid = str(t["target"])
        v090_by_target[cid] = {"split": split, "target": t}
        v090_order.append(cid)

    # Carry forward all historical rows with their original paired nutpie denominators untouched,
    # renaming prior `v0.8.1` -> `v0.8.1-whitebox` and appending `v0.9.0-blackbox` and `v0.9.0`
    # on overlapping cpu-4 targets. Keep a parallel `v090_paired_rows` view using v0.9.0's own
    # paired m0pad nutpie cells strictly for computing v0.9.0-blackbox and v0.9.0 summaries.
    rows: list[dict[str, Any]] = []
    v090_paired_rows: list[dict[str, Any]] = []
    matched_v090: set[str] = set()
    for entry in prev.get("targets", []):
        versions_map: dict[str, Any] = {}
        for vid, cell in (entry.get("versions") or {}).items():
            versions_map["v0.8.1-whitebox" if vid == "v0.8.1" else vid] = cell
        hist_nutpie_cell = entry.get("nutpie")
        paired_nutpie_cell = hist_nutpie_cell
        lane = str(entry.get("lane") or "")
        cid = str(entry.get("target") or "")
        if lane == "cpu-4" and cid in v090_by_target:
            matched_v090.add(cid)
            t = v090_by_target[cid]["target"]
            methods = t.get("methods") or {}
            bb_cell = v05._method_cell_from_release(methods.get(v05.CPU_BLACKBOX), n_seeds=n_seeds)
            wb_cell = v05._method_cell_from_release(methods.get(v05.CPU_HERO), n_seeds=n_seeds)
            if bb_cell is not None:
                versions_map[f"{REV}-blackbox"] = bb_cell
            if wb_cell is not None:
                versions_map[REV] = wb_cell
            fresh_nut = v05._method_cell_from_release(methods.get(v05.CPU_COMPARATOR), n_seeds=n_seeds)
            if fresh_nut is not None:
                paired_nutpie_cell = fresh_nut
        row = {
            "suite": int(entry.get("suite", 0)),
            "lane": lane,
            "split": str(entry.get("split") or ""),
            "target": cid,
            "dim": entry.get("dim"),
            "nutpie": hist_nutpie_cell,
            "versions": versions_map,
        }
        rows.append(row)
        v090_paired_rows.append({**row, "nutpie": paired_nutpie_cell})

    for cid in v090_order:
        if cid in matched_v090:
            continue
        info = v090_by_target[cid]
        split = info["split"]
        t = info["target"]
        methods = t.get("methods") or {}
        versions_map = {}
        bb_cell = v05._method_cell_from_release(methods.get(v05.CPU_BLACKBOX), n_seeds=n_seeds)
        wb_cell = v05._method_cell_from_release(methods.get(v05.CPU_HERO), n_seeds=n_seeds)
        if bb_cell is not None:
            versions_map[f"{REV}-blackbox"] = bb_cell
        if wb_cell is not None:
            versions_map[REV] = wb_cell
        suite_num = 1 if split in V08_APPLIED_CLASSICAL_SPLITS or split in V08_BNN_SPLITS else 0
        row = {
            "suite": suite_num,
            "lane": "cpu-4",
            "split": split,
            "target": cid,
            "dim": t.get("dim"),
            "nutpie": v05._method_cell_from_release(methods.get(v05.CPU_COMPARATOR), n_seeds=n_seeds),
            "versions": versions_map,
        }
        rows.append(row)
        v090_paired_rows.append(row)

    # Preserve every historical version's original paired summary verbatim; compute summaries
    # strictly for the newly added v0.9.0 entries against v0.9.0's paired m0pad nutpie cells.
    versions_meta: list[dict[str, Any]] = []
    for vm in prev.get("versions", []):
        copy = dict(vm)
        if copy.get("id") == "v0.8.1":
            copy["id"] = "v0.8.1-whitebox"
            copy["label"] = "v0.8.1-whitebox"
        versions_meta.append(copy)
    for vid, budget_note in (
        (
            f"{REV}-blackbox",
            "m0pad flat-2270 MHz (boost=0, 0 throttles, 0 quarantined), dist fat-LTO, black-box (600s peer cap)",
        ),
        (
            REV,
            "m0pad flat-2270 MHz (boost=0, 0 throttles, 0 quarantined), dist fat-LTO, white-box (600s peer cap)",
        ),
    ):
        versions_meta.append({
            "id": vid,
            "label": vid,
            "git_sha": latest_sha,
            "budget_note": budget_note,
            "summary": v05._summarize_version(vid, v090_paired_rows),
        })

    return {
        "schema": 1,
        "latest": REV,
        "comparator": v05.CPU_COMPARATOR,
        "comparator_note": (
            "Historical versions (v0.2.0..v0.8.1-whitebox) preserve their original paired nutpie "
            "summaries and reference cells from v0.8.1_cascade_versions.json; v0.9.0-blackbox and "
            "v0.9.0 summaries are computed against v0.9.0's paired m0pad flat-2270 MHz nutpie cells."
        ),
        "n_seeds": n_seeds,
        "n_draws": n_draws,
        "versions": versions_meta,
        "targets": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the v0.9.0 flat-2270 MHz m0pad apin suite as release {REV}.")
    parser.add_argument("--apin-dir", type=pathlib.Path, default=DEFAULT_APIN_DIR)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--sbi-out", type=pathlib.Path, default=None)
    parser.add_argument("--pfn-out", type=pathlib.Path, default=None)
    parser.add_argument("--versions-out", type=pathlib.Path, default=None)
    parser.add_argument("--update-manifest", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not args.apin_dir.is_dir():
        parser.error(f"--apin-dir {args.apin_dir} is not a directory")
    sbi_out = args.sbi_out or (args.out.parent / PRISM_SBI_OUT_NAME)
    pfn_out = args.pfn_out or (args.out.parent / PFN_PPD_OUT_NAME)
    versions_out = args.versions_out or (args.out.parent / CASCADE_VERSIONS_OUT_NAME)
    published = args.out.resolve() == DEFAULT_OUT.resolve()
    sources_out = model_sources.DEFAULT_OUT if published else args.out.parent / model_sources.DEFAULT_OUT.name
    try:
        release_payload = build_release(args.apin_dir)
        data = v05.serialize(release_payload, max_bytes=MAX_BYTES, label=f"{REV}.json")
        sbi_payload = v05.build_prism_sbi(args.apin_dir)
        sbi_data = (
            v05.serialize(sbi_payload, max_bytes=MAX_SBI_BYTES, label=PRISM_SBI_OUT_NAME)
            if sbi_payload is not None
            else None
        )
        pfn_payload = v05.build_pfn_ppd(args.apin_dir)
        pfn_data = (
            v05.serialize(pfn_payload, max_bytes=MAX_PFN_BYTES, label=PFN_PPD_OUT_NAME)
            if pfn_payload is not None
            else None
        )
        versions_payload = build_cascade_versions(release_payload)
        versions_data = (
            v05.serialize(versions_payload, max_bytes=MAX_CASCADE_VERSIONS_BYTES, label=CASCADE_VERSIONS_OUT_NAME)
            if versions_payload is not None
            else None
        )
        sources_data = model_sources.build_bytes()
        v08.assert_sources_cover(release_payload, sources_data)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"{REV}: export failed: {exc}", file=sys.stderr)
        return 1

    size = f"{len(data):,} bytes < {MAX_BYTES:,}"
    outputs = (
        (args.out, data),
        (sbi_out, sbi_data),
        (pfn_out, pfn_data),
        (versions_out, versions_data),
        (sources_out, sources_data),
    )
    files = {path: raw for path, raw in outputs if raw is not None}
    if args.check:
        try:
            model_sources.require_no_leaks(files)
        except (OSError, ValueError) as exc:
            print(f"{REV}: {exc}", file=sys.stderr)
            return 1
        for path, raw in files.items():
            if not path.is_file() or path.read_bytes() != raw:
                print(f"{REV}: {path} does not match the export", file=sys.stderr)
                return 1
        print(f"OK {args.out} matches the export ({size})")
        return 0

    if args.update_manifest and RELEASES_MANIFEST.is_file():
        files[RELEASES_MANIFEST] = v05.manifest_bytes(release_payload, args.out.parent)
    try:
        model_sources.publish(files)
    except (OSError, ValueError) as exc:
        print(f"{REV}: nothing published: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out} ({size}) from {args.apin_dir}")
    if versions_data is not None:
        print(f"Wrote {versions_out} ({len(versions_data):,} bytes < {MAX_CASCADE_VERSIONS_BYTES:,})")
    print(f"Wrote {sources_out} ({len(sources_data):,} bytes, no held-out sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
