#!/usr/bin/env python3
"""Deterministic dual-mode Cascade v0.6.0 release exporter (white-box + black-box).

Reuses the schema-3 verification and serialization helpers from
``export_v05_apin_release.py`` while keeping archived ``v0.5.3`` and ``v0.5.2``
releases untouched. Both ``cascade_v06_whitebox`` and ``cascade_v06_blackbox``
appear side-by-side alongside peer samplers with explicit ``access_contract``
and ground-truth ``apin_meter`` accounting metadata.

Usage:
  python3 eval/scripts/export_v06_apin_release.py --friends-json <path> --out <out.json>
  python3 eval/scripts/export_v06_apin_release.py --friends-json <path> --out <out.json> --check
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import export_v05_apin_release as v05

REV = "v0.6.0"
LABEL = "Numenomics v0.6.0 — Dual-mode Cascade (white-box IR + black-box Adaptive-WALNUTS)"
SOURCE_FORMAT = "apin_v06_dual_mode"
DEFAULT_OUT = v05.EVAL_ROOT / "web" / "data" / "releases" / f"{REV}.json"

HERO_MAP = {
    "numenomics_whitebox": ("cascade_v06_whitebox", "whitebox"),
    "numenomics_blackbox": ("cascade_v06_blackbox", "blackbox"),
    "numenomics": ("cascade_v06", None),
}


def canonical_v06_method(raw: str, agg: dict[str, Any] | None = None) -> tuple[str, str | None]:
    """Map raw orchestrator method spec to `(display_method_id, access_contract)`."""
    base = v05.canonical_method(raw)
    if base in HERO_MAP:
        name, contract = HERO_MAP[base]
        if contract is None and isinstance(agg, dict):
            diag = agg.get("diagnostics") or {}
            cand = agg.get("access_contract") or (diag.get("access_contract") if isinstance(diag, dict) else None)
            if cand in ("whitebox", "blackbox"):
                contract = str(cand)
                name = f"cascade_v06_{contract}"
        return name, contract
    return base, (agg.get("access_contract") if isinstance(agg, dict) else None)


def build_v06_dual_mode_release(doc: dict[str, Any], *, source_name: str = "sota_bakeoff_friends_v06.json") -> dict[str, Any]:
    """Build a schema-3 dual-mode v0.6.0 release payload from an `apin.run.v1` document."""
    if doc.get("schema") != v05.RUN_SCHEMA:
        raise ValueError(f"{source_name}: schema {doc.get('schema')!r}, expected {v05.RUN_SCHEMA!r}")
    if doc.get("quarantined_shards") or doc.get("quarantine_policy") != "excluded":
        raise ValueError(
            f"{source_name}: quarantined shards {doc.get('quarantined_shards')!r} "
            f"(policy={doc.get('quarantine_policy')!r}); refusing to export"
        )
    cells = v05.decode_cells(doc, source_name)
    v05.cross_check(doc, cells, source_name)
    sizes = v05.iid_sizes_for(int(doc.get("n_draws") or 1000))
    prof = str(doc.get("hardware_profile") or "cpu-1")
    split = str(doc.get("split") or "applied_v06")
    suite = f"{prof}/{split}"

    targets: list[dict[str, Any]] = []
    methods_seen: list[str] = []
    contracts_seen: dict[str, str | None] = {}
    for case in doc["case_ids"]:
        out_methods: dict[str, Any] = {}
        bias: dict[str, float | None] = {}
        for raw_method in doc["methods"]:
            if all(r["status"] in v05._NON_APPLICABLE_STATUSES for r in cells[(case, raw_method)]):
                continue
            agg = doc["per_case"][case][raw_method]
            method_id, contract = canonical_v06_method(raw_method, agg)
            if method_id in out_methods:
                raise ValueError(f"{source_name}: duplicate canonical method {method_id!r} on {case!r}")
            cell, raw_bias = v05.cpu_cell(agg, cells[(case, raw_method)], sizes=sizes)
            if contract is not None:
                cell["apin"]["access_contract"] = contract
            out_methods[method_id] = cell
            bias[method_id] = raw_bias
            if method_id not in methods_seen:
                methods_seen.append(method_id)
            if method_id not in contracts_seen and contract is not None:
                contracts_seen[method_id] = contract
        rel: dict[str, Any] = {}
        for hero in ("cascade_v06_whitebox", "cascade_v06_blackbox", "cascade_v06"):
            if hero in bias and v05.CPU_COMPARATOR in bias:
                r = v05.rel_block(bias, hero, v05.CPU_COMPARATOR)
                if r:
                    rel[hero] = r[v05.CPU_COMPARATOR]
        targets.append({
            "suite": suite,
            "target": case,
            "dim": v05.dim_of(case),
            "locked_ood": False,
            "methods": out_methods,
            "rel": rel,
        })

    n_seeds = v05.doc_seeds(doc)
    present = {m: sum(1 for t in targets if m in t["methods"]) for m in methods_seen}
    return {
        "schema": v05.SCHEMA,
        "rev": REV,
        "label": LABEL,
        "source_format": SOURCE_FORMAT,
        "hardware_badge": f"PC · {prof}",
        "provenance": {
            "plan_id": doc.get("plan_id"),
            "split": split,
            "hardware_profile": prof,
            "numenomics_git_sha": doc.get("numenomics_git_sha"),
            "worker_sha256": doc.get("worker_sha256"),
            "quarantined_shards": doc.get("quarantined_shards", []),
            "quarantine_policy": doc.get("quarantine_policy"),
            "method_contracts": contracts_seen,
            "sources": [{"file": source_name, "suite": suite, "schema": v05.RUN_SCHEMA}],
            "iid_sizes": sizes,
        },
        "atlas": v05.ATLAS_STUB,
        "highd": v05.HIGHD_STUB,
        "paper_evals": {
            "present": present,
            "n_targets": len(targets),
            "n_paper": len(targets),
            "n_ood_targets": 0,
            "n_seeds": n_seeds,
            "suites": [suite],
            "suite_counts": {suite: len(targets)},
            "methods": methods_seen,
            "targets": targets,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export a dual-mode {REV} release from an apin.run.v1 bake-off JSON.")
    parser.add_argument("--friends-json", type=pathlib.Path, required=True, help="Path to apin.run.v1 JSON document")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="Output release JSON path")
    parser.add_argument("--check", action="store_true", help="Verify --out matches byte-for-byte without writing")
    args = parser.parse_args(argv)
    try:
        doc = json.loads(args.friends_json.read_text(encoding="utf-8"))
        payload = build_v06_dual_mode_release(doc, source_name=args.friends_json.name)
        data = v05.serialize(payload, max_bytes=v05.MAX_BYTES, label=args.out.name)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"{REV}: export failed: {exc}", file=sys.stderr)
        return 1
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != data:
            print(f"{REV}: {args.out} does not match the export", file=sys.stderr)
            return 1
        print(f"OK {args.out} matches the export ({len(data):,} bytes)")
        return 0
    try:
        v05.model_sources.publish({args.out: data})
    except (OSError, ValueError) as exc:
        print(f"{REV}: nothing published: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out} ({len(data):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
