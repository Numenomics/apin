#!/usr/bin/env python3
"""Deterministic schema-3 release exporter for Numenomics v0.8.1 (m0pad flat-2270 MHz 32-model suite).

Builds ``eval/web/data/releases/v0.8.1.json`` plus its companion sidecars
(``v0.8.1_cascade_versions.json``, ``v0.8.1_prism_sbi.json``, and
``v0.8.1_pfn_ppd.json``) and verifies ``model_sources.json`` from the canonical
``apin.run.v1`` v0.8.1 artifacts in ``flywheel/baselines/`` while keeping
``v0.8.0`` and all earlier releases untouched.

Pure Python standard library (safe under ``python3 -IS``).

Usage:
  python3 eval/scripts/export_v081_apin_release.py                    # write v0.8.1 release + sidecars
  python3 eval/scripts/export_v081_apin_release.py --update-manifest  # also update eval/web/data/releases.json
  python3 eval/scripts/export_v081_apin_release.py --check            # verify byte-for-byte, write nothing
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

REV = "v0.8.1"
DATE = "2026-12-30"
LABEL = "Numenomics v0.8.1 — 32-model flat-2270 MHz m0pad evaluation (Cascade · Prism · Epistemic PFN)"
APIN_GIT_SHA = "6f2eac68"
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
PREV_VERSIONS_FILE = RELEASES_DIR / "v0.8.0_cascade_versions.json"

V081_CPU_FILES: tuple[tuple[str, str], ...] = (
    ("v08_dev", "sota_bakeoff_v081_dev.json"),
    ("v08_posteriordb", "sota_bakeoff_v081_posteriordb.json"),
    ("v08_posteriordb_holdout", "sota_bakeoff_v081_posteriordb_holdout.json"),
    ("v08_orthogonal", "sota_bakeoff_v081_orthogonal.json"),
    ("v08_applied", "sota_bakeoff_v081_applied.json"),
    ("v08_applied_v06", "sota_bakeoff_v081_applied_v06.json"),
    ("v08_bnn", "sota_bakeoff_v081_bnn.json"),
)

METHODOLOGY_NOTE = (
    "Dedicated host m0pad (AMD Ryzen 5 PRO 5650U, boost=0, governor=performance, locked flat at 2270 MHz), "
    "0 thermal throttle events across all 7 splits (0.35%–0.67% frequency spread; 6/7 splits thermal_audit=PASS; "
    "2-model v08_posteriordb_holdout had 0.67% frequency spread, 0 throttles, and a 4.25°C workload power delta)."
)
FORENSIC_NOTE = (
    "shard_000 on all 7 splits tripped apin@6f2eac68's 5% calibration probe solely due to RefereeCache.get() "
    "loading SciPy's libscipy_openblas mid-shard_000 (0.0490s -> 0.0460s, -6.1%, reproduced live on idle "
    "flat-locked m0pad; fixed in apin#150); all 25/25 shard_001..006 had 0.01%–1.94% drift (0 quarantined). "
    "Raw shard_*.json untouched."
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


def _canonicalize_thermal_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``thermal_audit`` with canonical method ids (no local worker paths)."""
    out = dict(audit)
    pm = audit.get("per_method")
    if isinstance(pm, dict):
        canon_pm: dict[str, Any] = {}
        for raw_m, stats in pm.items():
            method, _ = v05._release_method(str(raw_m))
            if method in canon_pm:
                raise ValueError(f"thermal_audit per_method key collision on {method!r}")
            canon_pm[method] = stats
        out["per_method"] = canon_pm
    return out


def load_v081_run(path: pathlib.Path, expected_split: str) -> tuple[dict[str, Any], str]:
    """Read and validate one v0.8.1 ``apin.run.v1`` document from flat-locked m0pad.

    Validates the documented ``shard_000`` openblas-load forensic receipt:
    ``quarantine_policy == "included"``, ``quarantined_shards == [0]``,
    ``shards[0]`` sped up (``after_s < before_s``), every ``shards[1:]`` is
    unquarantined with calibration drift strictly below its limit, and
    ``thermal_audit.throttle_events == 0``.
    """
    doc = _read(path)
    if doc.get("schema") != v05.RUN_SCHEMA:
        raise ValueError(f"{path.name}: schema {doc.get('schema')!r}, expected {v05.RUN_SCHEMA!r}")
    prof = str(doc.get("hardware_profile") or "")
    split = str(doc.get("split") or "")
    if split != expected_split or not prof.startswith("cpu-"):
        raise ValueError(f"{path.name}: hardware_profile/split is {prof!r}/{split!r}, expected cpu-*/{expected_split!r}")

    q_shards = doc.get("quarantined_shards")
    q_policy = doc.get("quarantine_policy")
    if q_shards != [0] or q_policy != "included":
        raise ValueError(
            f"{path.name}: expected shard_000 forensic receipt (quarantined_shards=[0], "
            f"quarantine_policy='included'), got {q_shards!r}/{q_policy!r}"
        )
    if not isinstance(doc.get("forensic_note"), str) or not doc["forensic_note"].strip():
        raise ValueError(f"{path.name}: missing forensic_note for included shard_000")

    shards = doc.get("shards") or []
    if not shards:
        raise ValueError(f"{path.name}: missing shards metadata")
    s0 = shards[0]
    s0_cal = s0.get("calibration") or {}
    if not s0.get("quarantined") or not (float(s0_cal["after_s"]) < float(s0_cal["before_s"])):
        raise ValueError(f"{path.name}: shard_000 calibration does not match openblas-load speedup receipt")
    for s in shards[1:]:
        cal = s.get("calibration") or {}
        if s.get("quarantined") or float(cal["drift"]) >= float(cal["limit"]):
            raise ValueError(f"{path.name}: unexpected drift/quarantine on shard {s.get('shard')!r}: {cal!r}")

    ta = doc.get("thermal_audit") or {}
    if ta.get("throttle_events") != 0:
        raise ValueError(f"{path.name}: non-zero throttle_events {ta.get('throttle_events')!r}")

    n_seeds = v05.doc_seeds(doc)
    for case in doc["case_ids"]:
        for raw_m in doc["methods"]:
            base_m = v05.canonical_method(raw_m)
            if base_m in ("numenomics_whitebox", "numenomics_blackbox", "numenomics"):
                agg = doc["per_case"][case][raw_m]
                if agg.get("status") != {"ok": n_seeds}:
                    raise ValueError(f"{path.name}: {case}/{base_m} incomplete status {agg.get('status')!r}")
    return doc, f"{prof}/{split}"


def decode_v081_cells(doc: dict[str, Any], name: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Decode columnar ``cells`` rows, allowing ``quarantined == 1`` solely on ``shard_000`` (case index 0)."""
    case_ids, methods = doc["case_ids"], doc["methods"]
    n_seeds = v05.doc_seeds(doc)
    if tuple(doc.get("cells_columns") or ()) != v05.CELLS_COLUMNS:
        raise ValueError(f"{name}: unexpected cells_columns {doc.get('cells_columns')!r}")
    rows = doc.get("cells") or []
    expected = len(case_ids) * len(methods) * n_seeds
    if len(rows) != expected:
        raise ValueError(
            f"{name}: {len(rows)} cells, expected {len(case_ids)} cases × "
            f"{len(methods)} methods × {n_seeds} seeds = {expected}"
        )
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if len(row) != len(v05.CELLS_COLUMNS):
            raise ValueError(f"{name}: cell row {row!r} does not match cells_columns")
        cell = dict(zip(v05.CELLS_COLUMNS, row))
        seed, ci, mi = v05.decode_cell_id(cell["cell_id"], len(case_ids), len(methods), name, n_seeds=n_seeds)
        if cell["quarantined"] != 0 and ci != 0:
            raise ValueError(f"{name}: non-shard_000 cell {cell['cell_id']} is marked quarantined")
        out.setdefault((case_ids[ci], methods[mi]), []).append({
            "seed": seed,
            "status": str(cell["status"]),
            "rung": cell["rung"],
            "n_rel": v05.finite(cell["n_rel"]),
            "wall_s": v05.finite(cell["wall_s"]),
            "evals": v05.finite(cell["evals"]),
        })
    for (case, method), seeds in out.items():
        got = sorted(s["seed"] for s in seeds)
        if got != list(range(n_seeds)):
            raise ValueError(f"{name}: {case}/{method} has seeds {got}, expected 0..{n_seeds - 1}")
    return out


def _v081_cpu_targets(doc: dict[str, Any], suite: str, name: str) -> list[dict[str, Any]]:
    cells = decode_v081_cells(doc, name)
    v05.cross_check(doc, cells, name)
    sizes = v05.iid_sizes_for(int(doc.get("n_draws") or 1000))
    resolved = [v05._release_method(m) for m in doc["methods"]]
    methods = [m for m, _ in resolved]
    if len(set(methods)) != len(methods):
        raise ValueError(f"{name}: canonical method ids collide")
    split = suite.split("/", 1)[1]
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
            if agg.get("divs_unreported") is True or (
                method == "walnutpie"
                and all(v is None for v in (cell["seeds"].get("divs") or ()))
            ):
                cell["divs_unreported"] = True
                cell["apin"]["divs_unreported"] = True
            pred = agg.get("predictive_summary")
            if isinstance(pred, dict) and pred:
                cell["apin"]["predictive"] = {
                    k: v05.r6(pred[k])
                    for k in ("elpd", "mean_nll", "accuracy", "ece", "brier", "rmse", "coverage90")
                    if k in pred and v05.finite(pred[k]) is not None
                }
            out[method] = cell
            bias[method] = raw_bias
        targets.append({
            "suite": suite,
            "target": case,
            "dim": v05.dim_of(case),
            "locked_ood": split in V08_TRANSFER_OOD_SPLITS,
            "transfer_ood": split in V08_TRANSFER_OOD_SPLITS,
            "sealed_holdout": case in V08_SEALED_HOLDOUT_CASE_IDS,
            "methods": out,
            "rel": v05.rel_block(bias, v05.CPU_HERO, v05.CPU_COMPARATOR),
        })
    return targets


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

    for expected_split, name in V081_CPU_FILES:
        doc, suite = load_v081_run(apin_dir / name, expected_split)
        detected_seeds.append(v05.doc_seeds(doc))
        if doc.get("thermal_audit"):
            thermal[suite] = _canonicalize_thermal_audit(doc["thermal_audit"])
        for raw_m in doc["methods"]:
            rm = str(raw_m)
            if rm.startswith(("numenomics:", "numenomics_whitebox:", "numenomics_blackbox:")):
                raw_aliases[rm] = v05._release_method(rm)[0]
        if doc.get("numenomics_git_sha") and not engine_meta.get("numenomics_git_sha"):
            engine_meta["numenomics_git_sha"] = doc["numenomics_git_sha"]
        if doc.get("worker_sha256") and not engine_meta.get("worker_sha256"):
            engine_meta["worker_sha256"] = doc["worker_sha256"]
        for sh in doc.get("shards") or ():
            rt = sh.get("runtime") if isinstance(sh, dict) else None
            if isinstance(rt, dict):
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
        add(_v081_cpu_targets(doc, suite, name))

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
    badge = f"m0pad · {'/'.join(cpu_lanes) or 'CPU'} (2270 MHz flat) · {host_meta.get('gpu_model', 'GPU').replace('NVIDIA GeForce ', '')}"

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
            "forensic_note": FORENSIC_NOTE,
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

    v081_by_target: dict[str, dict[str, Any]] = {}
    v081_order: list[str] = []
    for t in release_payload.get("paper_evals", {}).get("targets", []):
        suite_str = str(t.get("suite") or "")
        if not suite_str.startswith("cpu-"):
            continue
        lane, split = suite_str.split("/", 1)
        if lane != "cpu-4":
            continue
        cid = str(t["target"])
        v081_by_target[cid] = {"split": split, "target": t}
        v081_order.append(cid)

    # Carry forward all historical rows, renaming prior `v0.8.0` -> `v0.8.0-whitebox`
    # and appending `v0.8.1-blackbox` and `v0.8.1` on overlapping cpu-4 targets.
    rows: list[dict[str, Any]] = []
    matched_v081: set[str] = set()
    for entry in prev.get("targets", []):
        versions_map: dict[str, Any] = {}
        for vid, cell in (entry.get("versions") or {}).items():
            versions_map["v0.8.0-whitebox" if vid == "v0.8.0" else vid] = cell
        nutpie_cell = entry.get("nutpie")
        lane = str(entry.get("lane") or "")
        cid = str(entry.get("target") or "")
        if lane == "cpu-4" and cid in v081_by_target:
            matched_v081.add(cid)
            t = v081_by_target[cid]["target"]
            methods = t.get("methods") or {}
            bb_cell = v05._method_cell_from_release(methods.get(v05.CPU_BLACKBOX), n_seeds=n_seeds)
            wb_cell = v05._method_cell_from_release(methods.get(v05.CPU_HERO), n_seeds=n_seeds)
            if bb_cell is not None:
                versions_map[f"{REV}-blackbox"] = bb_cell
            if wb_cell is not None:
                versions_map[REV] = wb_cell
            fresh_nut = v05._method_cell_from_release(methods.get(v05.CPU_COMPARATOR), n_seeds=n_seeds)
            if fresh_nut is not None:
                nutpie_cell = fresh_nut
        rows.append({
            "suite": int(entry.get("suite", 0)),
            "lane": lane,
            "split": str(entry.get("split") or ""),
            "target": cid,
            "dim": entry.get("dim"),
            "nutpie": nutpie_cell,
            "versions": versions_map,
        })

    for cid in v081_order:
        if cid in matched_v081:
            continue
        info = v081_by_target[cid]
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
        rows.append({
            "suite": suite_num,
            "lane": "cpu-4",
            "split": split,
            "target": cid,
            "dim": t.get("dim"),
            "nutpie": v05._method_cell_from_release(methods.get(v05.CPU_COMPARATOR), n_seeds=n_seeds),
            "versions": versions_map,
        })

    versions_meta: list[dict[str, Any]] = []
    for vm in prev.get("versions", []):
        copy = {k: v for k, v in vm.items() if k != "summary"}
        if copy.get("id") == "v0.8.0":
            copy["id"] = "v0.8.0-whitebox"
            copy["label"] = "v0.8.0-whitebox"
        versions_meta.append(copy)
    versions_meta.append({
        "id": f"{REV}-blackbox",
        "label": f"{REV}-blackbox",
        "git_sha": latest_sha,
        "budget_note": "m0pad flat-2270 MHz (boost=0, 0 throttles), uncapped defaults, black-box (max_evals = 0, 600s peer cap)",
    })
    versions_meta.append({
        "id": REV,
        "label": REV,
        "git_sha": latest_sha,
        "budget_note": "m0pad flat-2270 MHz (boost=0, 0 throttles), uncapped defaults, white-box (max_evals = 0, 600s peer cap)",
    })
    for vm in versions_meta:
        vm["summary"] = v05._summarize_version(vm["id"], rows)

    return {
        "schema": 1,
        "latest": REV,
        "comparator": v05.CPU_COMPARATOR,
        "n_seeds": n_seeds,
        "n_draws": n_draws,
        "versions": versions_meta,
        "targets": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the v0.8.1 flat-2270 MHz m0pad apin suite as release {REV}.")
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
