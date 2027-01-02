#!/usr/bin/env python3
"""Deterministic schema-3 release exporter for Numenomics v0.9.0 (m0pad flat-2270 MHz 45-model suite).

Builds ``eval/web/data/releases/v0.9.0.json`` plus its companion sidecars
(``v0.9.0_cascade_versions.json``, ``v0.9.0_prism_sbi.json``,
``v0.9.0_pfn_ppd.json``, and ``v0.9.0_reactive_retry.json``) and verifies
``model_sources.json`` from the canonical ``apin.run.v1`` v0.9.0 artifacts in
``flywheel/baselines/`` (7 Stan/BNN splits, 32 models × 11 contenders, the
13-model ``v09_pymc_jax`` Cross-PPL split in the structured ``cross_ppl`` block,
and the 36-case / 141-pair / 564-cell Stage 4 ``reactive_retry`` companion
bundle) while keeping ``v0.8.1`` and all earlier releases untouched.

Pure Python standard library (safe under ``python3 -IS``).

Usage:
  python3 eval/scripts/export_v090_apin_release.py                    # write v0.9.0 release + sidecars
  python3 eval/scripts/export_v090_apin_release.py --update-manifest  # also update eval/web/data/releases.json
  python3 eval/scripts/export_v090_apin_release.py --check            # verify byte-for-byte, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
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
MAX_REACTIVE_RETRY_BYTES = 750_000

EVAL_ROOT = v05.EVAL_ROOT
DEFAULT_APIN_DIR = v05.DEFAULT_APIN_DIR
RELEASES_DIR = EVAL_ROOT / "web" / "data" / "releases"
RELEASES_MANIFEST = v05.RELEASES_MANIFEST
DEFAULT_OUT = RELEASES_DIR / f"{REV}.json"
PRISM_SBI_OUT_NAME = f"{REV}_prism_sbi.json"
PFN_PPD_OUT_NAME = f"{REV}_pfn_ppd.json"
CASCADE_VERSIONS_OUT_NAME = f"{REV}_cascade_versions.json"
REACTIVE_RETRY_OUT_NAME = f"{REV}_reactive_retry.json"
PREV_VERSIONS_FILE = RELEASES_DIR / "v0.8.1_cascade_versions.json"
REACTIVE_RETRY_FILE = "sota_bakeoff_v090_reactive_retry.json"
REACTIVE_RETRY_SCHEMA = "apin.reactive_retry_bundle.v1"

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
REACTIVE_RETRY_METHODOLOGY_NOTE = (
    "Stage 4 reactive practitioner retry companion (36/36 cases, 141 case-method pairs, 564/564 cells, "
    "0 missing cells, 0 quarantined shards, 0 thermal throttle events) executed on m0pad under boost=0, "
    "governor=performance, and flat 2270 MHz active sampling, published as a separate companion layer so "
    "primary default-method v0.9.0 standings and historical paired denominators remain untouched. "
    "14/36 cases passed the strict thermal/clock heuristic directly; 6 pre-reboot cases exhibited benign "
    "cross-backend thermal dissipation deltas of 3.18–4.50°C at locked 2270 MHz (0.02%–0.57% clock spread, "
    "0 throttling: pdb_diamonds 3.19°C, friends_hmm_regime 3.25°C, friends_ordinal_j5_k4 3.38°C, "
    "pdb_lotka_volterra 3.88°C, exact_funnel_10d 4.06°C, pdb_stochastic_volatility 4.50°C); "
    "post-reboot cases 19..36 ran with scaling_min_freq=1111720 causing idle compile-gap frequency dips "
    "across 15 cases while active sampling remained locked at 2270 MHz with 0 throttling; and "
    "pdb_bym2_offset_only (cmdstan_dense_e_retry) timed out at 600s on all 4 seeds without emitting a "
    "standalone thermal audit file (0 throttling)."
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

    has_reactive_retry = (apin_dir / REACTIVE_RETRY_FILE).is_file()
    if has_reactive_retry:
        load_v090_reactive_retry(apin_dir / REACTIVE_RETRY_FILE)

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
            **({"reactive_retry_note": REACTIVE_RETRY_METHODOLOGY_NOTE} if has_reactive_retry else {}),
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
        **({"reactive_retry_file": REACTIVE_RETRY_OUT_NAME} if has_reactive_retry else {}),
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


def load_v090_reactive_retry(path: pathlib.Path) -> dict[str, Any]:
    """Read and validate the consolidated Stage 4 reactive-retry companion bundle."""
    bundle = _read(path)
    if bundle.get("schema") != REACTIVE_RETRY_SCHEMA:
        raise ValueError(f"{path.name}: schema {bundle.get('schema')!r}, expected {REACTIVE_RETRY_SCHEMA!r}")
    if bundle.get("release") != REV:
        raise ValueError(f"{path.name}: release {bundle.get('release')!r}, expected {REV!r}")
    if bundle.get("n_missing"):
        raise ValueError(f"{path.name}: non-zero n_missing {bundle.get('n_missing')!r}")
    if bundle.get("throttle_events") != 0:
        raise ValueError(f"{path.name}: non-zero throttle_events {bundle.get('throttle_events')!r}")
    cases = bundle.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise ValueError(f"{path.name}: missing cases map")
    total_pairs = 0
    total_cells = 0
    for cid, entry in cases.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("run"), dict):
            raise ValueError(f"{path.name}: {cid}: missing run payload")
        doc = entry["run"]
        if doc.get("schema") != v05.RUN_SCHEMA:
            raise ValueError(f"{path.name}: {cid}: schema {doc.get('schema')!r}, expected {v05.RUN_SCHEMA!r}")
        if doc.get("hardware_profile") != "cpu-4":
            raise ValueError(f"{path.name}: {cid}: hardware_profile {doc.get('hardware_profile')!r}, expected 'cpu-4'")
        if doc.get("case_ids") != [cid]:
            raise ValueError(f"{path.name}: {cid}: case_ids {doc.get('case_ids')!r} != [{cid!r}]")
        if doc.get("n_missing") or doc.get("missing_cells"):
            raise ValueError(f"{path.name}: {cid}: missing cells {doc.get('n_missing')!r}")
        if doc.get("quarantined_shards") or doc.get("quarantine_policy") != "excluded":
            raise ValueError(f"{path.name}: {cid}: quarantined shards {doc.get('quarantined_shards')!r}")
        for raw_m in doc.get("methods") or ():
            if not str(raw_m).endswith("_retry"):
                raise ValueError(f"{path.name}: {cid}: non-retry method {raw_m!r} in Stage 4 bundle")
        ta = entry.get("thermal_audit")
        if ta is not None and ta.get("throttle_events") != 0:
            raise ValueError(f"{path.name}: {cid}: non-zero throttle_events {ta.get('throttle_events')!r}")
        cells = v05.decode_cells(doc, f"{path.name}:{cid}")
        v05.cross_check(doc, cells, f"{path.name}:{cid}")
        total_pairs += len(doc["methods"])
        total_cells += len(doc["cells"])
    if bundle.get("n_cases") != len(cases):
        raise ValueError(f"{path.name}: n_cases {bundle.get('n_cases')!r} != {len(cases)}")
    if bundle.get("n_case_method_pairs") != total_pairs:
        raise ValueError(f"{path.name}: n_case_method_pairs {bundle.get('n_case_method_pairs')!r} != {total_pairs}")
    if bundle.get("n_cells") != total_cells:
        raise ValueError(f"{path.name}: n_cells {bundle.get('n_cells')!r} != {total_cells}")
    return bundle


def _cell_is_clean(cell: dict[str, Any] | None) -> bool:
    if not isinstance(cell, dict):
        return False
    seeds = cell.get("seeds") or {}
    statuses = seeds.get("status") or []
    clean = seeds.get("diag_clean") or []
    return bool(statuses) and all(st == "ok" for st in statuses) and len(clean) == len(statuses) and all(x is True for x in clean)


def _cell_clean_seeds(cell: dict[str, Any] | None) -> int:
    if not isinstance(cell, dict):
        return 0
    return sum(1 for x in ((cell.get("seeds") or {}).get("diag_clean") or ()) if x is True)


def _cell_is_accurate(cell: dict[str, Any] | None) -> bool:
    if not isinstance(cell, dict):
        return False
    seeds = cell.get("seeds") or {}
    statuses = seeds.get("status") or []
    rungs = seeds.get("rung") or []
    return bool(statuses) and all(st == "ok" for st in statuses) and len(rungs) == len(statuses) and all(r in ("Standard", "Precision") for r in rungs)


def _cell_is_reliable_ok(cell: dict[str, Any] | None) -> bool:
    if not isinstance(cell, dict):
        return False
    statuses = (cell.get("seeds") or {}).get("status") or []
    return bool(statuses) and all(st == "ok" for st in statuses) and (cell.get("apin") or {}).get("reliability") == "ok"


def _cell_bias_ess(cell: dict[str, Any] | None) -> float | None:
    if not isinstance(cell, dict):
        return None
    return v05.finite((cell.get("apin") or {}).get("bias_ess"))


def _cell_bias_ess_per_s(cell: dict[str, Any] | None) -> float | None:
    if not isinstance(cell, dict):
        return None
    apin = cell.get("apin") or {}
    rate = v05.finite(apin.get("bias_ess_per_s"))
    if rate is not None:
        return rate
    bess = v05.finite(apin.get("bias_ess"))
    wall = v05.finite(apin.get("wall_s"))
    return (bess / wall) if (bess is not None and wall and wall > 0) else None


def build_reactive_retry(apin_dir: pathlib.Path, release_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Build the ``v0.9.0_reactive_retry.json`` companion sidecar preserving default denominators."""
    path = pathlib.Path(apin_dir) / REACTIVE_RETRY_FILE
    if not path.is_file():
        return None
    bundle = load_v090_reactive_retry(path)

    # Index primary v0.9.0 targets (32 Stan/BNN CPU + 13 Cross-PPL) by target id.
    stan_targets: dict[str, dict[str, Any]] = {}
    for t in release_payload.get("paper_evals", {}).get("targets", []):
        if str(t.get("suite") or "").startswith("cpu-"):
            stan_targets[str(t["target"])] = t
    cross_ppl_targets: dict[str, dict[str, Any]] = {
        str(t["target"]): t
        for t in (release_payload.get("cross_ppl") or {}).get("targets", [])
    }
    all_base_targets = {**stan_targets, **cross_ppl_targets}

    targets: list[dict[str, Any]] = []
    methods_seen: list[str] = []
    per_method_records: dict[str, list[tuple[dict[str, Any] | None, dict[str, Any]]]] = {}
    retry_overlay: dict[tuple[str, str], dict[str, Any]] = {}
    passed_count = 0
    pre_temp_vals: list[float] = []
    pre_freq_vals: list[float] = []
    post_freq_vals: list[float] = []
    no_sensor_count = 0
    split_rollup: dict[str, dict[str, Any]] = {}
    n_seeds_max = 4
    n_draws_val = 4000
    stan_case_count = 0
    stan_pair_count = 0
    xp_case_count = 0
    xp_pair_count = 0

    for cid, entry in bundle["cases"].items():
        if cid not in all_base_targets:
            raise ValueError(f"{REACTIVE_RETRY_FILE}: case {cid!r} not found in v0.9.0 primary targets")
        canonical_split = str(entry["canonical_split"])
        doc = entry["run"]
        n_draws_val = int(doc.get("n_draws") or 4000)
        n_seeds = v05.doc_seeds(doc)
        n_seeds_max = max(n_seeds_max, n_seeds)
        sizes = v05.iid_sizes_for(n_draws_val)
        cells = v05.decode_cells(doc, f"{REACTIVE_RETRY_FILE}:{cid}")
        suite = f"{doc['hardware_profile']}/{canonical_split}"

        out_methods: dict[str, Any] = {}
        base_methods_map = all_base_targets[cid].get("methods") or {}
        for raw_m in doc["methods"]:
            method = str(raw_m)
            base_m = method.removesuffix("_retry")
            if method not in methods_seen:
                methods_seen.append(method)
            agg = doc["per_case"][cid][raw_m]
            cell, _ = v05.cpu_cell(agg, cells[(cid, raw_m)], sizes=sizes)
            cell["seeds"].update(v08._seed_details(agg, len(cells[(cid, raw_m)])))
            pred = agg.get("predictive_summary")
            if isinstance(pred, dict) and pred:
                cell["apin"]["predictive"] = {
                    k: v05.r6(pred[k])
                    for k in ("elpd", "mean_nll", "accuracy", "ece", "brier", "rmse", "coverage90")
                    if k in pred and v05.finite(pred[k]) is not None
                }
            out_methods[method] = cell
            per_method_records.setdefault(method, []).append((base_methods_map.get(base_m), cell))
            retry_overlay[(cid, base_m)] = cell

        if canonical_split == "v09_pymc_jax":
            xp_case_count += 1
            xp_pair_count += len(out_methods)
        else:
            stan_case_count += 1
            stan_pair_count += len(out_methods)

        raw_ta = entry.get("thermal_audit")
        ta = v081._canonicalize_thermal_audit(raw_ta) if isinstance(raw_ta, dict) else None
        fs = v05.finite(ta.get("max_freq_spread_pct")) if ta is not None else None
        ts = v05.finite(ta.get("max_temp_spread_c")) if ta is not None else None
        if ta is None:
            no_sensor_count += 1
        elif ta.get("passed") is True:
            passed_count += 1
        elif (fs or 0.0) > 1.0:
            if fs is not None:
                post_freq_vals.append(fs)
        else:
            if ts is not None:
                pre_temp_vals.append(ts)
            if fs is not None:
                pre_freq_vals.append(fs)

        sr = split_rollup.setdefault(suite, {
            "n_cases": 0,
            "n_pairs": 0,
            "n_cells": 0,
            "n_missing": 0,
            "throttle_events": 0,
            "n_thermal_passed": 0,
            "max_freq_spread_pct": None,
            "max_temp_spread_c": None,
        })
        sr["n_cases"] += 1
        sr["n_pairs"] += len(out_methods)
        sr["n_cells"] += len(doc["cells"])
        if ta is not None and ta.get("passed") is True:
            sr["n_thermal_passed"] += 1
        if fs is not None:
            sr["max_freq_spread_pct"] = v05.r6(max(sr["max_freq_spread_pct"] or 0.0, fs))
        if ts is not None:
            sr["max_temp_spread_c"] = v05.r6(max(sr["max_temp_spread_c"] or 0.0, ts))

        targets.append({
            "suite": suite,
            "split": canonical_split,
            "target": cid,
            "dim": V09_PYMC_JAX_DIMS.get(cid, v05.dim_of(cid)),
            "locked_ood": canonical_split in V08_TRANSFER_OOD_SPLITS,
            "transfer_ood": canonical_split in V08_TRANSFER_OOD_SPLITS,
            "sealed_holdout": cid in V08_SEALED_HOLDOUT_CASE_IDS,
            "methods": out_methods,
        })

    methods_sorted = sorted(methods_seen)
    method_base = {m: m.removesuffix("_retry") for m in methods_sorted}

    per_method_summary: dict[str, Any] = {}
    tot_base_rel = tot_retry_rel = tot_rescued_rel = tot_still_fail_rel = 0
    tot_base_clean = tot_retry_clean = tot_rescued_clean = 0
    tot_base_acc = tot_retry_acc = tot_rescued_acc = 0
    for m in methods_sorted:
        recs = per_method_records.get(m, [])
        b_rel = sum(1 for b, _ in recs if _cell_is_reliable_ok(b))
        r_rel = sum(1 for _, r in recs if _cell_is_reliable_ok(r))
        res_rel = sum(1 for b, r in recs if not _cell_is_reliable_ok(b) and _cell_is_reliable_ok(r))
        sf_rel = sum(1 for b, r in recs if not _cell_is_reliable_ok(b) and not _cell_is_reliable_ok(r))
        b_cln = sum(1 for b, _ in recs if _cell_is_clean(b))
        r_cln = sum(1 for _, r in recs if _cell_is_clean(r))
        res_cln = sum(1 for b, r in recs if not _cell_is_clean(b) and _cell_is_clean(r))
        b_acc = sum(1 for b, _ in recs if _cell_is_accurate(b))
        r_acc = sum(1 for _, r in recs if _cell_is_accurate(r))
        res_acc = sum(1 for b, r in recs if not _cell_is_accurate(b) and _cell_is_accurate(r))
        wall_ratios = [
            v05.finite((r.get("apin") or {}).get("wall_s")) / v05.finite((b.get("apin") or {}).get("wall_s"))
            for b, r in recs
            if b is not None
            and (v05.finite((b.get("apin") or {}).get("wall_s")) or 0.0) > 0
            and v05.finite((r.get("apin") or {}).get("wall_s")) is not None
        ]
        per_method_summary[m] = {
            "base_method": method_base[m],
            "n_pairs": len(recs),
            "base_reliable_ok": b_rel,
            "retry_reliable_ok": r_rel,
            "rescued_reliable": res_rel,
            "still_failing_reliable": sf_rel,
            "base_clean_4of4": b_cln,
            "retry_clean_4of4": r_cln,
            "rescued_clean": res_cln,
            "base_accurate_4of4": b_acc,
            "retry_accurate_4of4": r_acc,
            "rescued_accurate": res_acc,
            "median_wall_ratio_vs_base": v05.r6(statistics.median(wall_ratios)) if wall_ratios else None,
        }
        tot_base_rel += b_rel
        tot_retry_rel += r_rel
        tot_rescued_rel += res_rel
        tot_still_fail_rel += sf_rel
        tot_base_clean += b_cln
        tot_retry_clean += r_cln
        tot_rescued_clean += res_cln
        tot_base_acc += b_acc
        tot_retry_acc += r_acc
        tot_rescued_acc += res_acc

    def _cascade_suite_comparison(
        suite_targets: dict[str, dict[str, Any]], peer_list: tuple[str, ...]
    ) -> dict[str, Any]:
        cids = list(suite_targets.keys())
        wb_cells = [suite_targets[c]["methods"].get(v05.CPU_HERO) for c in cids]
        peers_out: dict[str, Any] = {}
        for pm in peer_list:
            def_bess: list[float] = []
            ret_bess: list[float] = []
            def_rate: list[float] = []
            ret_rate: list[float] = []
            def_rel = ret_rel = def_clean = ret_clean = def_seeds = ret_seeds = n_retried = 0
            for c in cids:
                methods_map = suite_targets[c]["methods"]
                wb = methods_map.get(v05.CPU_HERO)
                base_c = methods_map.get(pm)
                if base_c is None:
                    continue
                if (c, pm) in retry_overlay:
                    n_retried += 1
                    ret_c = retry_overlay[(c, pm)]
                else:
                    ret_c = base_c
                if _cell_is_reliable_ok(base_c):
                    def_rel += 1
                if _cell_is_reliable_ok(ret_c):
                    ret_rel += 1
                if _cell_is_clean(base_c):
                    def_clean += 1
                if _cell_is_clean(ret_c):
                    ret_clean += 1
                def_seeds += _cell_clean_seeds(base_c)
                ret_seeds += _cell_clean_seeds(ret_c)
                wb_b, b_b, r_b = _cell_bias_ess(wb), _cell_bias_ess(base_c), _cell_bias_ess(ret_c)
                wb_r, b_r, r_r = _cell_bias_ess_per_s(wb), _cell_bias_ess_per_s(base_c), _cell_bias_ess_per_s(ret_c)
                if wb_b is not None and b_b and b_b > 0:
                    def_bess.append(wb_b / b_b)
                if wb_b is not None and r_b and r_b > 0:
                    ret_bess.append(wb_b / r_b)
                if wb_r is not None and b_r and b_r > 0:
                    def_rate.append(wb_r / b_r)
                if wb_r is not None and r_r and r_r > 0:
                    ret_rate.append(wb_r / r_r)
            peers_out[pm] = {
                "n_retried": n_retried,
                "default_reliable_ok": def_rel,
                "retry_overlay_reliable_ok": ret_rel,
                "default_clean_4of4": def_clean,
                "retry_overlay_clean_4of4": ret_clean,
                "default_clean_seeds": def_seeds,
                "retry_overlay_clean_seeds": ret_seeds,
                "total_seeds": len(cids) * n_seeds_max,
                "cascade_vs_default": {
                    "bias_ess_median_ratio": v05.r6(statistics.median(def_bess)) if def_bess else None,
                    "bias_ess_wins": sum(1 for v in def_bess if v >= 1.0),
                    "bias_ess_n": len(def_bess),
                    "bias_ess_per_s_median_ratio": v05.r6(statistics.median(def_rate)) if def_rate else None,
                    "bias_ess_per_s_wins": sum(1 for v in def_rate if v >= 1.0),
                    "bias_ess_per_s_n": len(def_rate),
                },
                "cascade_vs_retry_overlay": {
                    "bias_ess_median_ratio": v05.r6(statistics.median(ret_bess)) if ret_bess else None,
                    "bias_ess_wins": sum(1 for v in ret_bess if v >= 1.0),
                    "bias_ess_n": len(ret_bess),
                    "bias_ess_per_s_median_ratio": v05.r6(statistics.median(ret_rate)) if ret_rate else None,
                    "bias_ess_per_s_wins": sum(1 for v in ret_rate if v >= 1.0),
                    "bias_ess_per_s_n": len(ret_rate),
                },
            }
        return {
            "n_models": len(cids),
            "cascade_default": {
                "reliable_ok": sum(1 for c in wb_cells if _cell_is_reliable_ok(c)),
                "clean_4of4": sum(1 for c in wb_cells if _cell_is_clean(c)),
                "clean_seeds": sum(_cell_clean_seeds(c) for c in wb_cells),
                "total_seeds": len(cids) * n_seeds_max,
            },
            "peers": peers_out,
        }

    bundle_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "schema": 1,
        "rev": REV,
        "source": REACTIVE_RETRY_FILE,
        "source_format": "apin_reactive_retry_companion",
        "n_cases": len(targets),
        "n_case_method_pairs": int(bundle["n_case_method_pairs"]),
        "n_cells": int(bundle["n_cells"]),
        "n_missing": 0,
        "n_seeds": n_seeds_max,
        "n_draws": n_draws_val,
        "throttle_events": 0,
        "methods": methods_sorted,
        "method_base": method_base,
        "provenance": {
            "host": bundle["host"],
            "batch_id": bundle["batch_id"],
            "apin_sha": bundle["apin_sha"],
            "numenomics_sha": bundle["numenomics_sha"],
            "bundle_sha256": bundle_sha256,
            "clock_policy": "boost=0, governor=performance, flat 2270 MHz active sampling",
            "clock_lock": bundle["clock_lock"],
            "throttle_events": 0,
            "quarantined_shards": [],
            "methodology_note": REACTIVE_RETRY_METHODOLOGY_NOTE,
            "archive_note": bundle["archive_note"],
            "thermal_audit_summary": {
                "n_cases": len(targets),
                "n_passed": passed_count,
                "n_pre_reboot_temp_delta": len(pre_temp_vals),
                "pre_reboot_temp_delta_range_c": (
                    [v05.r6(min(pre_temp_vals)), v05.r6(max(pre_temp_vals))] if pre_temp_vals else None
                ),
                "pre_reboot_freq_spread_max_pct": v05.r6(max(pre_freq_vals)) if pre_freq_vals else None,
                "n_post_reboot_idle_freq_dip": len(post_freq_vals),
                "post_reboot_freq_spread_range_pct": (
                    [v05.r6(min(post_freq_vals)), v05.r6(max(post_freq_vals))] if post_freq_vals else None
                ),
                "n_no_sensor_file": no_sensor_count,
                "throttle_events": 0,
            },
            "by_split": split_rollup,
        },
        "summary": {
            "n_cases": len(targets),
            "n_case_method_pairs": int(bundle["n_case_method_pairs"]),
            "n_cells": int(bundle["n_cells"]),
            "stan_bnn": {"n_cases": stan_case_count, "n_pairs": stan_pair_count, "n_cells": stan_pair_count * n_seeds_max},
            "cross_ppl": {"n_cases": xp_case_count, "n_pairs": xp_pair_count, "n_cells": xp_pair_count * n_seeds_max},
            "retried_pairs": {
                "n_pairs": int(bundle["n_case_method_pairs"]),
                "base_reliable_ok": tot_base_rel,
                "retry_reliable_ok": tot_retry_rel,
                "rescued_reliable": tot_rescued_rel,
                "still_failing_reliable": tot_still_fail_rel,
                "base_clean_4of4": tot_base_clean,
                "retry_clean_4of4": tot_retry_clean,
                "rescued_clean": tot_rescued_clean,
                "base_accurate_4of4": tot_base_acc,
                "retry_accurate_4of4": tot_retry_acc,
                "rescued_accurate": tot_rescued_acc,
            },
            "per_method": per_method_summary,
            "cascade_comparison": {
                "stan_bnn": _cascade_suite_comparison(
                    stan_targets,
                    ("nutpie", "nutpie_low_rank", "cmdstan_diag_e", "cmdstan_dense_e", "numpyro", "blackjax_nuts"),
                ),
                "cross_ppl": _cascade_suite_comparison(
                    cross_ppl_targets,
                    ("pymc_nutpie", "pymc_nutpie_low_rank", "numpyro", "blackjax_nuts"),
                ),
            },
        },
        "targets": targets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the v0.9.0 flat-2270 MHz m0pad apin suite as release {REV}.")
    parser.add_argument("--apin-dir", type=pathlib.Path, default=DEFAULT_APIN_DIR)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--sbi-out", type=pathlib.Path, default=None)
    parser.add_argument("--pfn-out", type=pathlib.Path, default=None)
    parser.add_argument("--versions-out", type=pathlib.Path, default=None)
    parser.add_argument("--retry-out", type=pathlib.Path, default=None)
    parser.add_argument("--update-manifest", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not args.apin_dir.is_dir():
        parser.error(f"--apin-dir {args.apin_dir} is not a directory")
    sbi_out = args.sbi_out or (args.out.parent / PRISM_SBI_OUT_NAME)
    pfn_out = args.pfn_out or (args.out.parent / PFN_PPD_OUT_NAME)
    versions_out = args.versions_out or (args.out.parent / CASCADE_VERSIONS_OUT_NAME)
    retry_out = args.retry_out or (args.out.parent / REACTIVE_RETRY_OUT_NAME)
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
        retry_payload = build_reactive_retry(args.apin_dir, release_payload)
        retry_data = (
            v05.serialize(retry_payload, max_bytes=MAX_REACTIVE_RETRY_BYTES, label=REACTIVE_RETRY_OUT_NAME)
            if retry_payload is not None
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
        (retry_out, retry_data),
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
    if retry_data is not None:
        print(f"Wrote {retry_out} ({len(retry_data):,} bytes < {MAX_REACTIVE_RETRY_BYTES:,})")
    print(f"Wrote {sources_out} ({len(sources_data):,} bytes, no held-out sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
