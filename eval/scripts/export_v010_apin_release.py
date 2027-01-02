#!/usr/bin/env python3
"""Deterministic schema-3 release exporter for Numenomics v0.10.0 (m0pad flat-2270 MHz 45-model suite).

Builds ``eval/web/data/releases/v0.10.0.json`` plus its companion sidecars
(``v0.10.0_cascade_versions.json``, ``v0.10.0_prism_sbi.json``,
``v0.10.0_pfn_ppd.json``, and ``v0.10.0_reactive_retry.json``) and verifies
``model_sources.json`` by deterministically merging the canonical ``apin.run.v1``
v0.10.0 Numenomics delta-sweep runs (``sota_bakeoff_v010_*.json``,
``numenomics@84a2f833``) with the locked canonical v0.9.0 flat-2270 MHz
competitor archive (``sota_bakeoff_v090_*.json``, ``ca804b87`` archive) across
all 7 Stan/BNN splits (32 models × 11 contenders) and the 13-model
``v09_pymc_jax`` Cross-PPL split, while keeping ``v0.9.0`` and all earlier
releases byte-for-byte untouched.

Pure Python standard library (safe under ``python3 -IS``).

Usage:
  python3 eval/scripts/export_v010_apin_release.py                    # write v0.10.0 release + sidecars
  python3 eval/scripts/export_v010_apin_release.py --update-manifest  # also update eval/web/data/releases.json
  python3 eval/scripts/export_v010_apin_release.py --check            # verify byte-for-byte, write nothing
"""

from __future__ import annotations

import argparse
import copy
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
import export_v090_apin_release as v090

REV = "v0.10.0"
DATE = "2027-01-02"
LABEL = (
    "Numenomics v0.10.0 — 45-model flat-2270 MHz m0pad evaluation "
    "(32 Stan/BNN + 13 Cross-PPL · Cascade · Prism · Epistemic PFN)"
)
APIN_GIT_SHA = "af8629ad"
EXPECTED_NUMENOMICS_GIT_SHA = "84a2f833a6b73b6f2cff53282ca3377a635b1a3c"
EXPECTED_WORKER_SHA256 = "cc713056f362bd6868ef2b6721d7796f9fa25c985638fbfb881ac887eb27ea18"
COMPETITOR_ARCHIVE_REV = "v0.9.0"
COMPETITOR_ARCHIVE_NUMENOMICS_SHA = "ca804b871679f018e234b1ff95971fa4ddea9764"
CARRIED_OVER_BASELINE_SHA = "9b07f01d8681979262bc6e2a34755d9411e8df62"
CARRIED_OVER_NOTE = (
    "Carried over unchanged from locked baseline "
    f"(numenomics_git_sha {CARRIED_OVER_BASELINE_SHA}); "
    "not re-run in the v0.10.0 m0pad CPU delta sweep."
)

SOURCE_FORMAT = v05.SOURCE_FORMAT
SCHEMA = v05.SCHEMA
MAX_BYTES = v05.MAX_BYTES
MAX_SBI_BYTES = v05.MAX_SBI_BYTES
MAX_PFN_BYTES = v05.MAX_PFN_BYTES
MAX_CASCADE_VERSIONS_BYTES = v05.MAX_CASCADE_VERSIONS_BYTES
MAX_REACTIVE_RETRY_BYTES = v090.MAX_REACTIVE_RETRY_BYTES

EVAL_ROOT = v05.EVAL_ROOT
DEFAULT_APIN_DIR = v05.DEFAULT_APIN_DIR
RELEASES_DIR = EVAL_ROOT / "web" / "data" / "releases"
RELEASES_MANIFEST = v05.RELEASES_MANIFEST
DEFAULT_OUT = RELEASES_DIR / f"{REV}.json"
PRISM_SBI_OUT_NAME = f"{REV}_prism_sbi.json"
PFN_PPD_OUT_NAME = f"{REV}_pfn_ppd.json"
CASCADE_VERSIONS_OUT_NAME = f"{REV}_cascade_versions.json"
REACTIVE_RETRY_OUT_NAME = f"{REV}_reactive_retry.json"
PREV_VERSIONS_FILE = RELEASES_DIR / "v0.9.0_cascade_versions.json"
V090_RELEASE_FILE = RELEASES_DIR / "v0.9.0.json"

V010_CPU_FILES: tuple[tuple[str, str, str], ...] = (
    ("v08_dev", "sota_bakeoff_v010_dev.json", "sota_bakeoff_v090_dev.json"),
    ("v08_posteriordb", "sota_bakeoff_v010_posteriordb.json", "sota_bakeoff_v090_posteriordb.json"),
    (
        "v08_posteriordb_holdout",
        "sota_bakeoff_v010_posteriordb_holdout.json",
        "sota_bakeoff_v090_posteriordb_holdout.json",
    ),
    ("v08_orthogonal", "sota_bakeoff_v010_orthogonal.json", "sota_bakeoff_v090_orthogonal.json"),
    ("v08_applied", "sota_bakeoff_v010_applied.json", "sota_bakeoff_v090_applied.json"),
    ("v08_applied_v06", "sota_bakeoff_v010_applied_v06.json", "sota_bakeoff_v090_applied_v06.json"),
    ("v08_bnn", "sota_bakeoff_v010_bnn.json", "sota_bakeoff_v090_bnn.json"),
)
V010_CROSS_PPL_FILE: tuple[str, str, str] = (
    "v09_pymc_jax",
    "sota_bakeoff_v010_pymc_jax.json",
    "sota_bakeoff_v090_pymc_jax.json",
)
NUMENOMICS_CANONICAL_METHODS = frozenset({v05.CPU_HERO, v05.CPU_BLACKBOX})
_PRIVATE_ID_RE = model_sources._PRIVATE


def _format_methodology_note(
    v010_drifts: list[float],
    v010_befores: list[float],
    v090_befores: list[float],
) -> str:
    v10_d_lo = f"{min(v010_drifts) * 100:.4f}%"
    v10_d_hi = f"{max(v010_drifts) * 100:.3f}%"
    v10_b_lo = f"{min(v010_befores):.5f}"
    v10_b_hi = f"{max(v010_befores):.5f}"
    v09_b_lo = f"{min(v090_befores):.5f}"
    v09_b_hi = f"{max(v090_befores):.5f}"
    return (
        "Same-host m0pad (AMD Ryzen 5 PRO 5650U, boost=0, governor=performance, cpus=0,2,4,6, 0 thermal throttle "
        "events) delta sweep at single-SHA numenomics@84a2f833 (--profile dist fat-LTO, worker SHA-256 cc713056) "
        "and apin@af8629ad, reusing the locked canonical v0.9.0 flat-2270 MHz competitor baselines (ca804b87 "
        "archive) for zero-drift apples-to-apples comparison: 0 missing cells (308/308 v0.10.0 Numenomics delta "
        "cells + 1,412/1,412 locked v0.9.0 competitor cells = 1,720/1,720 public cells across all 8 splits), "
        f"0 quarantined shards, 0 thermal throttle events, and {v10_d_lo}–{v10_d_hi} shard calibration probe drift "
        f"across all {len(v010_drifts)} v0.10.0 shards (before_s {v10_b_lo}–{v10_b_hi}s matching v0.9.0's "
        f"{v09_b_lo}–{v09_b_hi}s active sampling speed). As on post-reboot m0pad (scaling_min_freq=1111720), idle "
        "compile-gap frequency dips widened reported max_freq_spread_pct on 6/8 splits (2.52%–20.81%; "
        "max_temp_spread_c 0.06–1.63°C, 0 throttling) while v08_dev (0.04%) and v09_pymc_jax (0.00%) passed "
        "thermal_audit directly and active sampling stayed locked at 2270 MHz. Stale v0.9.0-paired risk contrasts "
        "are stripped from carried-over competitor cells. The 3 GPU T4 targets "
        "(sota_bakeoff_gput4_{dev,val,holdout}.json, 2026-12-15), Prism SBI (9b07f01d), Epistemic PFN (9b07f01d), "
        "and Stage 4 reactive-retry competitor cells (ca804b87) are carried over unchanged from the locked v0.9.0 "
        "baseline and were not re-run in this m0pad CPU delta sweep."
    )
REACTIVE_RETRY_METHODOLOGY_NOTE = (
    "Locked v0.9.0 Stage 4 reactive practitioner retry competitor archive (36/36 cases, 141 case-method pairs, "
    "564/564 cells, 0 missing cells, 0 quarantined shards, 0 thermal throttle events on m0pad under boost=0, "
    "governor=performance, flat 2270 MHz active sampling) evaluated alongside v0.10.0 Cascade defaults "
    "(numenomics@84a2f833) as a separate companion layer so primary default-method v0.10.0 standings and "
    "historical paired denominators remain untouched."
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


def load_v010_delta_run(
    path: pathlib.Path,
    expected_split: str,
    expected_canonical_methods: list[str],
) -> tuple[dict[str, Any], str]:
    """Read and validate one v0.10.0 Numenomics delta-sweep ``apin.run.v1`` document.

    Fails closed on missing cells, quarantined shards, wrong Numenomics git SHA or
    worker SHA-256, non-zero throttle events, host-path method strings, private IDs,
    non-ok Numenomics cells, or shard calibration drift exceeding the 5% bound.
    """
    doc, suite = v08.load_v08_run(path, expected_split)
    if doc.get("n_missing") or doc.get("missing_cells"):
        raise ValueError(f"{path.name}: missing cells detected ({doc.get('n_missing')!r})")
    if doc.get("quarantined_shards") or doc.get("quarantine_policy") != "excluded":
        raise ValueError(
            f"{path.name}: quarantined shards={doc.get('quarantined_shards')!r}, "
            f"policy={doc.get('quarantine_policy')!r}"
        )
    if doc.get("numenomics_git_sha") != EXPECTED_NUMENOMICS_GIT_SHA:
        raise ValueError(
            f"{path.name}: numenomics_git_sha {doc.get('numenomics_git_sha')!r} "
            f"!= {EXPECTED_NUMENOMICS_GIT_SHA!r}"
        )
    if doc.get("worker_sha256") != EXPECTED_WORKER_SHA256:
        raise ValueError(
            f"{path.name}: worker_sha256 {doc.get('worker_sha256')!r} != {EXPECTED_WORKER_SHA256!r}"
        )
    raw_text = path.read_text(encoding="utf-8")
    if _PRIVATE_ID_RE.search(raw_text):
        raise ValueError(f"{path.name}: private holdout marker leaked into public split")
    for cid in doc.get("case_ids") or ():
        if _PRIVATE_ID_RE.search(str(cid)):
            raise ValueError(f"{path.name}: private target id {cid!r} leaked into public split")
    raw_methods = [str(m) for m in (doc.get("methods") or ())]
    for rm in raw_methods:
        if ":" in rm or "/" in rm:
            raise ValueError(f"{path.name}: host path leaked in method spec {rm!r}")
    canonical = [v05._release_method(rm)[0] for rm in raw_methods]
    if canonical != expected_canonical_methods:
        raise ValueError(f"{path.name}: canonical methods {canonical} != expected {expected_canonical_methods}")

    # Verify per-cell provenance carries exact v0.10.0 SHA and 100% ok completion.
    cells = doc.get("cells") or []
    prov = doc.get("cell_provenance")
    if not isinstance(prov, dict) or len(prov) != len(cells):
        raise ValueError(f"{path.name}: cell_provenance count does not match {len(cells)} cells")
    for row in cells:
        cell_id = str(row[0])
        if str(row[1]) != "ok":
            raise ValueError(f"{path.name}: Numenomics cell {cell_id} has non-ok status {row[1]!r}")
        pentry = prov.get(cell_id)
        if not isinstance(pentry, dict) or pentry.get("engine_sha") != EXPECTED_NUMENOMICS_GIT_SHA:
            raise ValueError(
                f"{path.name}: cell {cell_id} engine_sha "
                f"{(pentry or {}).get('engine_sha')!r} != {EXPECTED_NUMENOMICS_GIT_SHA!r}"
            )

    for sh in doc.get("shards") or ():
        if not isinstance(sh, dict) or sh.get("quarantined") is not False:
            raise ValueError(f"{path.name}: shard {sh!r} is quarantined")
        cal = sh.get("calibration") or {}
        drift = v05.finite(cal.get("drift"))
        limit = v05.finite(cal.get("limit")) or 0.05
        if drift is None or drift > limit:
            raise ValueError(f"{path.name}: shard {sh.get('shard')} calibration drift {drift!r} > {limit!r}")

    ta = doc.get("thermal_audit") or {}
    if ta.get("throttle_events") != 0:
        raise ValueError(f"{path.name}: non-zero throttle_events {ta.get('throttle_events')!r}")
    return doc, suite


def load_v090_competitor_archive(path: pathlib.Path, expected_split: str) -> tuple[dict[str, Any], str]:
    """Read and validate one locked canonical v0.9.0 flat-2270 MHz competitor archive split."""
    doc, suite = v090.load_v090_run(path, expected_split)
    if doc.get("numenomics_git_sha") != COMPETITOR_ARCHIVE_NUMENOMICS_SHA:
        raise ValueError(
            f"{path.name}: competitor archive numenomics_git_sha "
            f"{doc.get('numenomics_git_sha')!r} != {COMPETITOR_ARCHIVE_NUMENOMICS_SHA!r}"
        )
    return doc, suite


def merge_v010_with_v090_archive(
    delta_doc: dict[str, Any],
    archive_doc: dict[str, Any],
    expected_split: str,
    delta_name: str,
    archive_name: str,
) -> dict[str, Any]:
    """Deterministically merge v0.10.0 Numenomics cells with locked v0.9.0 competitor cells."""
    if delta_doc.get("split") != expected_split or archive_doc.get("split") != expected_split:
        raise ValueError(f"{delta_name}/{archive_name}: split mismatch for {expected_split!r}")
    if delta_doc.get("hardware_profile") != archive_doc.get("hardware_profile"):
        raise ValueError(
            f"{delta_name}/{archive_name}: hardware_profile mismatch "
            f"{delta_doc.get('hardware_profile')!r} != {archive_doc.get('hardware_profile')!r}"
        )
    case_ids = list(delta_doc["case_ids"])
    if case_ids != list(archive_doc["case_ids"]):
        raise ValueError(f"{delta_name}/{archive_name}: case_ids mismatch")
    n_draws = int(delta_doc["n_draws"])
    if n_draws != int(archive_doc["n_draws"]):
        raise ValueError(f"{delta_name}/{archive_name}: n_draws mismatch")
    n_seeds = v05.doc_seeds(delta_doc)
    if n_seeds != v05.doc_seeds(archive_doc):
        raise ValueError(f"{delta_name}/{archive_name}: n_seeds mismatch")
    if delta_doc.get("budget") != archive_doc.get("budget"):
        raise ValueError(f"{delta_name}/{archive_name}: budget mismatch between v0.10.0 delta and v0.9.0 archive")
    if tuple(delta_doc.get("cells_columns") or ()) != v05.CELLS_COLUMNS:
        raise ValueError(f"{delta_name}: unexpected cells_columns {delta_doc.get('cells_columns')!r}")
    if tuple(archive_doc.get("cells_columns") or ()) != v05.CELLS_COLUMNS:
        raise ValueError(f"{archive_name}: unexpected cells_columns {archive_doc.get('cells_columns')!r}")

    delta_by_canon = {v05._release_method(str(m))[0]: str(m) for m in delta_doc["methods"]}
    archive_raw_methods = [str(m) for m in archive_doc["methods"]]
    merged_methods: list[str] = []
    source_for_method: list[tuple[str, str]] = []  # (origin: "delta"|"archive", raw_method_key)
    for arm in archive_raw_methods:
        canon = v05._release_method(arm)[0]
        if canon in NUMENOMICS_CANONICAL_METHODS:
            if canon not in delta_by_canon:
                raise ValueError(f"{delta_name}: missing Numenomics method {canon!r} required by {archive_name}")
            dm = delta_by_canon[canon]
            merged_methods.append(dm)
            source_for_method.append(("delta", dm))
        else:
            merged_methods.append(arm)
            source_for_method.append(("archive", arm))

    if len(set(merged_methods)) != len(merged_methods):
        raise ValueError(f"{delta_name}/{archive_name}: duplicate method in merged method list")
    if set(delta_by_canon) - {v05._release_method(m)[0] for m in merged_methods}:
        raise ValueError(f"{delta_name}: unused Numenomics methods not matched in {archive_name}")

    def _index_cells(doc: dict[str, Any], label: str) -> dict[tuple[int, str, str], tuple[list[Any], dict[str, Any]]]:
        n_c = len(doc["case_ids"])
        n_m = len(doc["methods"])
        prov = doc.get("cell_provenance") or {}
        idx: dict[tuple[int, str, str], tuple[list[Any], dict[str, Any]]] = {}
        for row in doc["cells"]:
            seed, ci, mi = v05.decode_cell_id(row[0], n_c, n_m, label, n_seeds=n_seeds)
            key = (seed, doc["case_ids"][ci], str(doc["methods"][mi]))
            if key in idx:
                raise ValueError(f"{label}: duplicate cell for {key}")
            idx[key] = (list(row), copy.deepcopy(prov.get(str(row[0])) or {}))
        return idx

    delta_idx = _index_cells(delta_doc, delta_name)
    archive_idx = _index_cells(archive_doc, archive_name)

    merged_cells: list[list[Any]] = []
    merged_prov: dict[str, dict[str, Any]] = {}
    n_cases = len(case_ids)
    for seed in range(n_seeds):
        for ci, cid in enumerate(case_ids):
            block = seed * n_cases + ci
            for mi, (origin, raw_m) in enumerate(source_for_method):
                src_idx = delta_idx if origin == "delta" else archive_idx
                key = (seed, cid, raw_m)
                if key not in src_idx:
                    raise ValueError(f"{delta_name}/{archive_name}: missing {origin} cell for {key}")
                src_row, src_p = src_idx[key]
                new_cell_id = f"b{block:04d}-m{mi}"
                merged_cells.append([new_cell_id, *src_row[1:]])
                if src_p:
                    merged_prov[new_cell_id] = src_p

    merged_per_case: dict[str, dict[str, Any]] = {}
    for cid in case_ids:
        case_map: dict[str, Any] = {}
        for (origin, raw_m), out_m in zip(source_for_method, merged_methods):
            if origin == "delta":
                agg = copy.deepcopy(delta_doc["per_case"][cid][raw_m])
            else:
                agg = copy.deepcopy(archive_doc["per_case"][cid][raw_m])
                # Strip stale v0.9.0-paired contrast against ca804b87 Numenomics.
                agg.pop("paired_risk_vs_numenomics", None)
                agg.pop("paired_risk", None)
            case_map[out_m] = agg
        merged_per_case[cid] = case_map

    merged: dict[str, Any] = {
        "schema": v05.RUN_SCHEMA,
        "plan_id": delta_doc["plan_id"],
        "session_id": delta_doc.get("session_id"),
        "split": expected_split,
        "hardware_profile": delta_doc["hardware_profile"],
        "numenomics_git_sha": EXPECTED_NUMENOMICS_GIT_SHA,
        "worker_sha256": EXPECTED_WORKER_SHA256,
        "budget": copy.deepcopy(delta_doc["budget"]),
        "n_draws": n_draws,
        "n_seeds": n_seeds,
        "methods": merged_methods,
        "case_ids": case_ids,
        "n_cells_planned": len(merged_cells),
        "n_cells_collected": len(merged_cells),
        "missing_cells": [],
        "n_missing": 0,
        "quarantined_shards": [],
        "quarantine_policy": "excluded",
        "drift_limit": delta_doc.get("drift_limit", 0.05),
        "shards": copy.deepcopy(delta_doc.get("shards") or []),
        "per_case": merged_per_case,
        "cells": merged_cells,
        "cells_columns": list(v05.CELLS_COLUMNS),
        "cell_provenance": merged_prov,
        "thermal_audit": copy.deepcopy(delta_doc.get("thermal_audit") or {}),
    }

    # Fail-closed structural verification of the merged document.
    decoded = v05.decode_cells(merged, f"{delta_name}+{archive_name}")
    v05.cross_check(merged, decoded, f"{delta_name}+{archive_name}")
    return merged


def _strip_paired_risk(cell: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cell)
    if isinstance(out.get("apin"), dict):
        out["apin"].pop("paired_risk", None)
    return out


def verify_v090_competitor_parity(
    release_payload: dict[str, Any],
    v090_release_path: pathlib.Path = V090_RELEASE_FILE,
) -> None:
    """Assert exact competitor cell parity against published ``v0.9.0.json`` (modulo stripped stale paired_risk)."""
    if not v090_release_path.is_file():
        raise ValueError(f"locked v0.9.0 reference release missing: {v090_release_path}")
    v090_doc = _read(v090_release_path)

    def _check_block(
        new_targets: list[dict[str, Any]],
        ref_targets: list[dict[str, Any]],
        label: str,
    ) -> None:
        ref_by_key = {(t["suite"], t["target"]): t for t in ref_targets}
        new_by_key = {(t["suite"], t["target"]): t for t in new_targets}
        if set(new_by_key) != set(ref_by_key):
            raise ValueError(f"{label}: target set drifted from v0.9.0")
        for key, new_t in new_by_key.items():
            suite, cid = key
            if not str(suite).startswith("cpu-"):
                continue
            ref_t = ref_by_key[key]
            new_peers = {m: c for m, c in new_t["methods"].items() if m not in NUMENOMICS_CANONICAL_METHODS}
            ref_peers = {m: c for m, c in ref_t["methods"].items() if m not in NUMENOMICS_CANONICAL_METHODS}
            if set(new_peers) != set(ref_peers):
                raise ValueError(f"{label} {cid}: competitor methods {sorted(new_peers)} != {sorted(ref_peers)}")
            for peer in sorted(new_peers):
                got = _strip_paired_risk(new_peers[peer])
                want = _strip_paired_risk(ref_peers[peer])
                if got != want:
                    raise ValueError(f"{label} {cid}/{peer}: competitor cell drifted from locked v0.9.0 release")

    _check_block(
        release_payload["paper_evals"]["targets"],
        v090_doc["paper_evals"]["targets"],
        "paper_evals",
    )
    _check_block(
        release_payload["cross_ppl"]["targets"],
        v090_doc["cross_ppl"]["targets"],
        "cross_ppl",
    )


def build_release(
    apin_dir: pathlib.Path,
    *,
    v090_release_path: pathlib.Path | None = V090_RELEASE_FILE,
) -> dict[str, Any]:
    apin_dir = pathlib.Path(apin_dir)
    targets: list[dict[str, Any]] = []
    methods: list[str] = []
    suites: list[str] = []
    sources: list[dict[str, Any]] = []
    competitor_archive_sources: list[dict[str, Any]] = []
    budgets: dict[str, dict[str, Any]] = {}
    cpu_methods: list[str] | None = None
    seen: set[tuple[str, str]] = set()
    host_meta: dict[str, Any] = {
        "hostname": "m0pad",
        "clock_policy": "boost=0, governor=performance, cpus=0,2,4,6, active sampling 2270 MHz",
        "throttle_events": 0,
    }
    engine_meta: dict[str, Any] = {"version": REV.lstrip("v"), "apin_git_sha": APIN_GIT_SHA}
    raw_aliases: dict[str, str] = {
        "numenomics_whitebox": v05.CPU_HERO,
        "numenomics_blackbox": v05.CPU_BLACKBOX,
        "numenomics": v05.CPU_HERO,
    }
    detected_seeds: list[int] = []
    thermal: dict[str, Any] = {}
    v010_shard_drifts: list[float] = []
    v010_shard_befores: list[float] = []
    v090_shard_befores: list[float] = []

    def _record_shard_cal(delta_doc: dict[str, Any], archive_doc: dict[str, Any]) -> None:
        for sh in delta_doc.get("shards") or ():
            cal = sh.get("calibration") or {}
            drift = v05.finite(cal.get("drift"))
            before_s = v05.finite(cal.get("before_s"))
            if drift is not None:
                v010_shard_drifts.append(drift)
            if before_s is not None:
                v010_shard_befores.append(before_s)
        for sh in archive_doc.get("shards") or ():
            cal = sh.get("calibration") or {}
            before_s = v05.finite(cal.get("before_s"))
            if before_s is not None:
                v090_shard_befores.append(before_s)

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

    for expected_split, delta_name, archive_name in V010_CPU_FILES:
        delta_doc, suite = load_v010_delta_run(
            apin_dir / delta_name,
            expected_split,
            [v05.CPU_HERO, v05.CPU_BLACKBOX],
        )
        archive_doc, archive_suite = load_v090_competitor_archive(apin_dir / archive_name, expected_split)
        if archive_suite != suite:
            raise ValueError(f"{delta_name}/{archive_name}: suite mismatch {suite!r} != {archive_suite!r}")
        merged_doc = merge_v010_with_v090_archive(delta_doc, archive_doc, expected_split, delta_name, archive_name)
        _record_shard_cal(delta_doc, archive_doc)
        detected_seeds.append(v05.doc_seeds(merged_doc))
        if delta_doc.get("thermal_audit"):
            thermal[suite] = v081._canonicalize_thermal_audit(delta_doc["thermal_audit"])
        engine_meta["numenomics_git_sha"] = delta_doc["numenomics_git_sha"]
        engine_meta["worker_sha256"] = delta_doc["worker_sha256"]
        v090._update_host_meta(host_meta, delta_doc)
        canonical = [m for m, _ in (v05._release_method(x) for x in merged_doc["methods"])]
        if cpu_methods is not None and canonical != cpu_methods:
            raise ValueError(f"{delta_name}+{archive_name}: methods {canonical} differ from {cpu_methods}")
        cpu_methods = canonical
        lane = str(merged_doc["hardware_profile"])
        budget = merged_doc["budget"]
        values = {
            "threads": int(budget["threads"]),
            "max_seconds": budget["max_seconds"],
            "max_evaluations": budget["max_evaluations"],
            "n_chains": budget["n_chains"],
            "n_draws": merged_doc["n_draws"],
            **{
                k: budget[k]
                for k in ("warmup", "peer_max_evals", "peer_timeout_seconds", "package_defaults", "block_split_ref")
                if k in budget
            },
        }
        if budgets.setdefault(lane, values) != values:
            raise ValueError(f"{delta_name}: budget differs from earlier runs on {lane}")
        sources.append({
            "file": delta_name,
            "suite": suite,
            "schema": v05.RUN_SCHEMA,
            "plan_id": delta_doc.get("plan_id"),
            "n_cells": len(delta_doc["cells"]),
            "max_drift": v05._max_drift(delta_doc),
            "competitor_archive_file": archive_name,
            "competitor_archive_plan_id": archive_doc.get("plan_id"),
        })
        competitor_archive_sources.append({
            "file": archive_name,
            "suite": suite,
            "plan_id": archive_doc.get("plan_id"),
            "n_competitor_cells": len(merged_doc["cells"]) - len(delta_doc["cells"]),
            "max_drift": v05._max_drift(archive_doc),
            "throttle_events": (archive_doc.get("thermal_audit") or {}).get("throttle_events"),
            "max_freq_spread_pct": (archive_doc.get("thermal_audit") or {}).get("max_freq_spread_pct"),
        })
        add(v08._v08_cpu_targets(merged_doc, suite, f"{delta_name}+{archive_name}"))

    # 13-model v09_pymc_jax Cross-PPL split merged with locked v0.9.0 competitor archive.
    xp_split, xp_delta_name, xp_archive_name = V010_CROSS_PPL_FILE
    xp_delta_doc, xp_suite = load_v010_delta_run(
        apin_dir / xp_delta_name,
        xp_split,
        [v05.CPU_HERO],
    )
    xp_archive_doc, xp_archive_suite = load_v090_competitor_archive(apin_dir / xp_archive_name, xp_split)
    if xp_archive_suite != xp_suite:
        raise ValueError(f"{xp_delta_name}/{xp_archive_name}: suite mismatch")
    xp_merged = merge_v010_with_v090_archive(
        xp_delta_doc,
        xp_archive_doc,
        xp_split,
        xp_delta_name,
        xp_archive_name,
    )
    _record_shard_cal(xp_delta_doc, xp_archive_doc)
    if xp_delta_doc.get("thermal_audit"):
        thermal[xp_suite] = v081._canonicalize_thermal_audit(xp_delta_doc["thermal_audit"])
    sources.append({
        "file": xp_delta_name,
        "suite": xp_suite,
        "schema": v05.RUN_SCHEMA,
        "plan_id": xp_delta_doc.get("plan_id"),
        "n_cells": len(xp_delta_doc["cells"]),
        "max_drift": v05._max_drift(xp_delta_doc),
        "competitor_archive_file": xp_archive_name,
        "competitor_archive_plan_id": xp_archive_doc.get("plan_id"),
    })
    competitor_archive_sources.append({
        "file": xp_archive_name,
        "suite": xp_suite,
        "plan_id": xp_archive_doc.get("plan_id"),
        "n_competitor_cells": len(xp_merged["cells"]) - len(xp_delta_doc["cells"]),
        "max_drift": v05._max_drift(xp_archive_doc),
        "throttle_events": (xp_archive_doc.get("thermal_audit") or {}).get("throttle_events"),
        "max_freq_spread_pct": (xp_archive_doc.get("thermal_audit") or {}).get("max_freq_spread_pct"),
    })
    cross_ppl = v090._build_cross_ppl_block(xp_merged, xp_suite, f"{xp_delta_name}+{xp_archive_name}")

    gpu: dict[str, Any] | None = None
    gpu_protocols: dict[str, Any] = {}
    gpu_carried_sources: list[dict[str, Any]] = []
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
            "carried_over_from_rev": COMPETITOR_ARCHIVE_REV,
        })
        gpu_carried_sources.append({
            "file": name,
            "suite": suite,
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

    has_reactive_retry = (apin_dir / v090.REACTIVE_RETRY_FILE).is_file()
    if has_reactive_retry:
        v090.load_v090_reactive_retry(apin_dir / v090.REACTIVE_RETRY_FILE)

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

    methodology_note = _format_methodology_note(
        v010_shard_drifts,
        v010_shard_befores,
        v090_shard_befores,
    )
    carried_over: dict[str, Any] = {
        "competitor_baselines": {
            "carried_over_from_rev": COMPETITOR_ARCHIVE_REV,
            "numenomics_git_sha": COMPETITOR_ARCHIVE_NUMENOMICS_SHA,
            "n_splits": len(competitor_archive_sources),
            "n_competitor_cells": sum(int(s["n_competitor_cells"]) for s in competitor_archive_sources),
            "note": (
                "Locked canonical v0.9.0 flat-2270 MHz m0pad competitor cells reused unchanged across all "
                "7 Stan/BNN splits and v09_pymc_jax; stale v0.9.0-paired risk contrasts stripped."
            ),
        },
        "gpu_t4": {
            "carried_over_from_rev": COMPETITOR_ARCHIVE_REV,
            "n_targets": len(gpu_carried_sources),
            "files": [s["file"] for s in gpu_carried_sources],
            "generated_at": [s["generated_at"] for s in gpu_carried_sources],
            "note": (
                "3 GPU T4 targets (sota_bakeoff_gput4_{dev,val,holdout}.json, 2026-12-15) carried over "
                "unchanged from locked v0.9.0 baseline; not re-run in the v0.10.0 m0pad CPU delta sweep."
            ),
        },
        **(
            {
                "prism_sbi": {
                    "carried_over_from_rev": COMPETITOR_ARCHIVE_REV,
                    "file": PRISM_SBI_OUT_NAME,
                    "source": v05.PRISM_SBI_FILE,
                    "numenomics_git_sha": CARRIED_OVER_BASELINE_SHA,
                    "carried_over_note": CARRIED_OVER_NOTE,
                }
            }
            if has_prism_sbi
            else {}
        ),
        **(
            {
                "pfn_ppd": {
                    "carried_over_from_rev": COMPETITOR_ARCHIVE_REV,
                    "file": PFN_PPD_OUT_NAME,
                    "source": v05.PFN_PPD_FILE,
                    "numenomics_git_sha": CARRIED_OVER_BASELINE_SHA,
                    "carried_over_note": CARRIED_OVER_NOTE,
                }
            }
            if has_pfn_ppd
            else {}
        ),
        **(
            {
                "reactive_retry": {
                    "carried_over_from_rev": COMPETITOR_ARCHIVE_REV,
                    "file": REACTIVE_RETRY_OUT_NAME,
                    "source": v090.REACTIVE_RETRY_FILE,
                    "competitor_archive_numenomics_sha": COMPETITOR_ARCHIVE_NUMENOMICS_SHA,
                    "note": (
                        "Stage 4 reactive practitioner retry competitor cells carried over unchanged from "
                        "locked v0.9.0 archive and compared against v0.10.0 Cascade defaults."
                    ),
                }
            }
            if has_reactive_retry
            else {}
        ),
    }

    payload: dict[str, Any] = {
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
            "methodology_note": methodology_note,
            **({"reactive_retry_note": REACTIVE_RETRY_METHODOLOGY_NOTE} if has_reactive_retry else {}),
            "delta_sweep": {
                "mode": "same_host_delta_sweep_reusing_locked_competitor_archive",
                "host": "m0pad",
                "cpu_model": host_meta.get("cpu_model"),
                "clock_lock": "boost=0, governor=performance, cpus=0,2,4,6, active sampling 2270 MHz",
                "throttle_events": 0,
                "numenomics_git_sha": EXPECTED_NUMENOMICS_GIT_SHA,
                "worker_sha256": EXPECTED_WORKER_SHA256,
                "apin_git_sha": APIN_GIT_SHA,
                "calibration_probe": {
                    "v010_n_shards": len(v010_shard_drifts),
                    "v010_drift_pct_range": [
                        round(min(v010_shard_drifts) * 100, 6),
                        round(max(v010_shard_drifts) * 100, 6),
                    ],
                    "v010_before_s_range": [
                        round(min(v010_shard_befores), 6),
                        round(max(v010_shard_befores), 6),
                    ],
                    "v090_before_s_range": [
                        round(min(v090_shard_befores), 6),
                        round(max(v090_shard_befores), 6),
                    ],
                },
                "competitor_archive_rev": COMPETITOR_ARCHIVE_REV,
                "competitor_archive_numenomics_sha": COMPETITOR_ARCHIVE_NUMENOMICS_SHA,
                "competitor_archive_splits": competitor_archive_sources,
                "carried_over_companions": sorted(carried_over.keys()),
            },
            "carried_over": carried_over,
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

    if v090_release_path is not None:
        verify_v090_competitor_parity(payload, v090_release_path)
    return payload


def build_cascade_versions(release_payload: dict[str, Any]) -> dict[str, Any] | None:
    if not PREV_VERSIONS_FILE.is_file():
        return None
    prev = _read(PREV_VERSIONS_FILE)
    n_seeds = int(release_payload.get("paper_evals", {}).get("n_seeds") or 4)
    n_draws = int(release_payload.get("provenance", {}).get("iid_sizes", {}).get("Precision") or 4000)
    latest_sha = str((release_payload.get("provenance", {}).get("engine") or {}).get("numenomics_git_sha") or "")[:7]

    v010_by_target: dict[str, dict[str, Any]] = {}
    v010_order: list[str] = []
    for t in release_payload.get("paper_evals", {}).get("targets", []):
        suite_str = str(t.get("suite") or "")
        if not suite_str.startswith("cpu-"):
            continue
        lane, split = suite_str.split("/", 1)
        if lane != "cpu-4":
            continue
        cid = str(t["target"])
        v010_by_target[cid] = {"split": split, "target": t}
        v010_order.append(cid)

    # Preserve every historical row with its original paired nutpie denominator untouched,
    # renaming prior `v0.9.0` -> `v0.9.0-whitebox` and appending `v0.10.0-blackbox` and `v0.10.0`
    # on overlapping cpu-4 targets. Compute `v0.10.0-blackbox` and `v0.10.0` summaries strictly
    # against the locked v0.9.0 flat-2270 MHz m0pad nutpie cells.
    rows: list[dict[str, Any]] = []
    v010_paired_rows: list[dict[str, Any]] = []
    matched_v010: set[str] = set()
    for entry in prev.get("targets", []):
        versions_map: dict[str, Any] = {}
        for vid, cell in (entry.get("versions") or {}).items():
            versions_map["v0.9.0-whitebox" if vid == "v0.9.0" else vid] = cell
        hist_nutpie_cell = entry.get("nutpie")
        paired_nutpie_cell = hist_nutpie_cell
        lane = str(entry.get("lane") or "")
        cid = str(entry.get("target") or "")
        if lane == "cpu-4" and cid in v010_by_target:
            matched_v010.add(cid)
            t = v010_by_target[cid]["target"]
            methods = t.get("methods") or {}
            bb_cell = v05._method_cell_from_release(methods.get(v05.CPU_BLACKBOX), n_seeds=n_seeds)
            wb_cell = v05._method_cell_from_release(methods.get(v05.CPU_HERO), n_seeds=n_seeds)
            if bb_cell is not None:
                versions_map[f"{REV}-blackbox"] = bb_cell
            if wb_cell is not None:
                versions_map[REV] = wb_cell
            locked_nut = v05._method_cell_from_release(methods.get(v05.CPU_COMPARATOR), n_seeds=n_seeds)
            if locked_nut is not None:
                paired_nutpie_cell = locked_nut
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
        v010_paired_rows.append({**row, "nutpie": paired_nutpie_cell})

    for cid in v010_order:
        if cid in matched_v010:
            continue
        info = v010_by_target[cid]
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
        v010_paired_rows.append(row)

    versions_meta: list[dict[str, Any]] = []
    for vm in prev.get("versions", []):
        copy_vm = dict(vm)
        if copy_vm.get("id") == "v0.9.0":
            copy_vm["id"] = "v0.9.0-whitebox"
            copy_vm["label"] = "v0.9.0-whitebox"
        versions_meta.append(copy_vm)
    for vid, budget_note in (
        (
            f"{REV}-blackbox",
            "m0pad flat-2270 MHz delta sweep (boost=0, 0 throttles, 0 quarantined; locked v0.9.0 competitor archive), dist fat-LTO, black-box (600s peer cap)",
        ),
        (
            REV,
            "m0pad flat-2270 MHz delta sweep (boost=0, 0 throttles, 0 quarantined; locked v0.9.0 competitor archive), dist fat-LTO, white-box (600s peer cap)",
        ),
    ):
        versions_meta.append({
            "id": vid,
            "label": vid,
            "git_sha": latest_sha,
            "budget_note": budget_note,
            "summary": v05._summarize_version(vid, v010_paired_rows),
        })

    return {
        "schema": 1,
        "latest": REV,
        "comparator": v05.CPU_COMPARATOR,
        "comparator_note": (
            "Historical versions (v0.2.0..v0.9.0-whitebox) preserve their original paired nutpie "
            "summaries and reference cells from v0.9.0_cascade_versions.json; v0.10.0-blackbox and "
            "v0.10.0 summaries are computed against the locked v0.9.0 flat-2270 MHz m0pad nutpie cells."
        ),
        "n_seeds": n_seeds,
        "n_draws": n_draws,
        "versions": versions_meta,
        "targets": rows,
    }


def build_prism_sbi(apin_dir: pathlib.Path) -> dict[str, Any] | None:
    """Build ``v0.10.0_prism_sbi.json`` with explicit carry-over provenance."""
    payload = v05.build_prism_sbi(apin_dir)
    if payload is None:
        return None
    prov = dict(payload.get("provenance") or {})
    prov["carried_over_from_rev"] = COMPETITOR_ARCHIVE_REV
    prov["carried_over_note"] = CARRIED_OVER_NOTE
    return {**payload, "provenance": prov}


def build_pfn_ppd(apin_dir: pathlib.Path) -> dict[str, Any] | None:
    """Build ``v0.10.0_pfn_ppd.json`` with explicit carry-over provenance."""
    payload = v05.build_pfn_ppd(apin_dir)
    if payload is None:
        return None
    prov = dict(payload.get("provenance") or {})
    prov["carried_over_from_rev"] = COMPETITOR_ARCHIVE_REV
    prov["carried_over_note"] = CARRIED_OVER_NOTE
    return {**payload, "provenance": prov}


def build_reactive_retry(apin_dir: pathlib.Path, release_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Build ``v0.10.0_reactive_retry.json`` comparing v0.10.0 Cascade against locked v0.9.0 Stage 4 retries."""
    retry_payload = v090.build_reactive_retry(apin_dir, release_payload)
    if retry_payload is None:
        return None
    retry_payload["rev"] = REV
    prov = retry_payload["provenance"]
    prov["cascade_numenomics_sha"] = EXPECTED_NUMENOMICS_GIT_SHA
    prov["competitor_archive_rev"] = COMPETITOR_ARCHIVE_REV
    prov["methodology_note"] = REACTIVE_RETRY_METHODOLOGY_NOTE
    return retry_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the v0.10.0 flat-2270 MHz m0pad apin suite as release {REV}.")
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
        if b"/home/" in data:
            raise ValueError(f"{REV}.json contains a local host path")
        if _PRIVATE_ID_RE.search(data.decode("utf-8")):
            raise ValueError(f"{REV}.json contains a private holdout identifier")
        sbi_payload = build_prism_sbi(args.apin_dir)
        sbi_data = (
            v05.serialize(sbi_payload, max_bytes=MAX_SBI_BYTES, label=PRISM_SBI_OUT_NAME)
            if sbi_payload is not None
            else None
        )
        pfn_payload = build_pfn_ppd(args.apin_dir)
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
