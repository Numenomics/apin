#!/usr/bin/env python3
"""Deterministic schema-3 release exporter for Numenomics v0.8.0 (32-model suite).

Builds ``eval/web/data/releases/v0.8.0.json`` plus its companion sidecars
(``v0.8.0_cascade_versions.json``, ``v0.8.0_prism_sbi.json``, and
``v0.8.0_pfn_ppd.json``) and the public model sources (``model_sources.json``)
from the canonical ``apin.run.v1`` v0.8.0 artifacts
in ``flywheel/baselines/`` while keeping ``v0.7.2`` and all earlier releases
untouched.

Pure Python standard library (safe under ``python3 -IS``).

Usage:
  python3 eval/scripts/export_v08_apin_release.py                    # write v0.8.0 release + sidecars
  python3 eval/scripts/export_v08_apin_release.py --update-manifest  # also update eval/web/data/releases.json
  python3 eval/scripts/export_v08_apin_release.py --check            # verify byte-for-byte, write nothing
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

REV = "v0.8.0"
DATE = "2026-12-29"
LABEL = "Numenomics v0.8.0 — 32-model evaluation suite (Cascade · Prism · Epistemic PFN)"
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
PREV_VERSIONS_FILE = RELEASES_DIR / "v0.7.2_cascade_versions.json"

V08_CPU_FILES: tuple[tuple[str, str], ...] = (
    ("v08_dev", "sota_bakeoff_v08_dev.json"),
    ("v08_posteriordb", "sota_bakeoff_v08_posteriordb.json"),
    ("v08_posteriordb_holdout", "sota_bakeoff_v08_posteriordb_holdout.json"),
    ("v08_orthogonal", "sota_bakeoff_v08_orthogonal.json"),
    ("v08_applied", "sota_bakeoff_v08_applied.json"),
    ("v08_applied_v06", "sota_bakeoff_v08_applied_v06.json"),
    ("v08_bnn", "sota_bakeoff_v08_bnn.json"),
)
V08_NATIVE_FILES: tuple[tuple[str, str], ...] = (
    ("v08_dev", "sota_bakeoff_v08_full_native_dev.json"),
    ("v08_posteriordb", "sota_bakeoff_v08_full_native_posteriordb.json"),
    ("v08_posteriordb_holdout", "sota_bakeoff_v08_full_native_posteriordb_holdout.json"),
    ("v08_orthogonal", "sota_bakeoff_v08_full_native_orthogonal.json"),
    ("v08_applied_v06", "sota_bakeoff_v08_full_native_applied_v06.json"),
)
V08_SHOWCASE_FILE = "sota_bakeoff_v08_radon_varying_slopes_showcase.json"

# Honest historical transfer-OOD splits (9 targets: 2 posteriordb_holdout + 7 orthogonal)
# vs. canonical sealed holdouts (8 targets total in apin_eval/v08_suite.py; 2 present in the
# 32-target CPU release: pdb_lotka_volterra + pdb_radon_variable_intercept_slope_noncentered).
# `v08_orthogonal` is PUBLIC on the `frontier_v08` autoresearch board (`transfer_ood: true`,
# `sealed_holdout: false`).
V08_TRANSFER_OOD_SPLITS = frozenset(("v08_posteriordb_holdout", "v08_orthogonal"))
V08_SEALED_HOLDOUT_SPLITS = frozenset(("v08_val", "v08_holdout", "v08_posteriordb_holdout"))
V08_SEALED_HOLDOUT_CASE_IDS = frozenset((
    "val_rotated_multidriver_funnel_16d",
    "val_twisted_banana_12d",
    "val_logistic_tail_bimodal_8d",
    "holdout_crossed_hierarchy_20d",
    "holdout_skew_anisotropic_64d",
    "holdout_laplace_multimodal_10d",
    "pdb_lotka_volterra",
    "pdb_radon_variable_intercept_slope_noncentered",
))
# Canonical sealed-holdout splits used by site/board exports (`v08_orthogonal` is public).
V08_HOLDOUT_SPLITS = V08_SEALED_HOLDOUT_SPLITS
V08_APPLIED_CLASSICAL_SPLITS = frozenset(("v08_applied", "v08_applied_v06"))
V08_BNN_SPLITS = frozenset(("v08_bnn",))


# Per-run diagnostics that the viewer shows for each seed. A run document without one of them
# exports nothing for it, and the viewer prints a dash. `ebfmi` and `referee` (the five
# discrepancies and the sizes they passed at) are not in the v0.8.0 documents. The times to
# 400 ESS, the peak memory and `converged` (the verdict of the harness on each seed) are recorded
# from v0.10.0 on.
SEED_NUMBERS = ("min_ess_bulk", "min_ess_tail", "compile_s", "ebfmi",
                "time_to_400_min_ess_warm_s", "time_to_400_min_ess_cold_s", "max_rss_mb")
SEED_VALUES = ("reliability", "referee", "converged")


def _seed_details(agg: dict[str, Any], n: int) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for key in (*SEED_NUMBERS, *SEED_VALUES):
        values = agg.get(f"seed_{key}")
        if not isinstance(values, list) or all(v is None for v in values):
            continue
        if len(values) != n:
            raise ValueError(f"misaligned seed_{key} evidence")
        out[key] = [v05.r6(v) for v in values] if key in SEED_NUMBERS else values
    return out


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v08_run(path: pathlib.Path, expected_split: str) -> tuple[dict[str, Any], str]:
    """Read and validate one v0.8.0 ``apin.run.v1`` document.

    Enforces complete ok coverage on Cascade methods while allowing genuine upstream
    competitor crashes or timeouts (e.g. 1,800s wall timeout on 3,845D BYM2).
    """
    doc = _read(path)
    if doc.get("schema") != v05.RUN_SCHEMA:
        raise ValueError(f"{path.name}: schema {doc.get('schema')!r}, expected {v05.RUN_SCHEMA!r}")
    prof = str(doc.get("hardware_profile") or "")
    split = str(doc.get("split") or "")
    if split != expected_split or not prof.startswith("cpu-"):
        raise ValueError(f"{path.name}: hardware_profile/split is {prof!r}/{split!r}, expected cpu-*/{expected_split!r}")
    if doc.get("quarantined_shards") or doc.get("quarantine_policy") != "excluded":
        raise ValueError(f"{path.name}: quarantined shards {doc.get('quarantined_shards')!r}")
    n_seeds = v05.doc_seeds(doc)
    for case in doc["case_ids"]:
        for raw_m in doc["methods"]:
            base_m = v05.canonical_method(raw_m)
            if base_m in ("numenomics_whitebox", "numenomics_blackbox", "numenomics"):
                agg = doc["per_case"][case][raw_m]
                if agg.get("status") != {"ok": n_seeds}:
                    raise ValueError(f"{path.name}: {case}/{base_m} incomplete status {agg.get('status')!r}")
    return doc, f"{prof}/{split}"


def _v08_cpu_targets(doc: dict[str, Any], suite: str, name: str) -> list[dict[str, Any]]:
    cells = v05.decode_cells(doc, name)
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
            cell["seeds"].update(_seed_details(agg, len(cells[(case, raw_method)])))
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


def _native_case_excludes_compile(
    agg: dict[str, Any],
    comp: float | None,
    wall: float | None,
    total: float | None,
) -> bool | None:
    """Return True if a native `.num` case already separates `compile_s` from `wall_s`.

    Post-apin#153 `run_numenomics_native` records `compile_seconds_scope="setup_and_compile"`
    and sets `wall_s = total_s - compile_s` (sampling-only, matching peers), whereas legacy
    v0.8.0 `full_native` artifacts recorded compile-inclusive `wall_s == total_s`.
    """
    scope = agg.get("compile_seconds_scope") or (agg.get("diagnostics") or {}).get("compile_seconds_scope")
    if scope == "setup_and_compile":
        return True
    if comp is not None and comp > 1e-4 and wall is not None and total is not None:
        return abs(total - (wall + comp)) < abs(total - wall)
    return None


def _build_full_native_block(apin_dir: pathlib.Path) -> dict[str, Any] | None:
    cases: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    walls: list[float] = []
    compiles: list[float] = []
    bess_rates: list[float] = []
    ess_bulk_rates: list[float] = []
    ess_tail_rates: list[float] = []
    case_exclude_flags: list[bool] = []
    total_ok = 0
    total_cells = 0
    total_std_plus = 0
    total_prec = 0
    total_diag_clean = 0
    n_draws: int | None = None

    for expected_split, name in V08_NATIVE_FILES:
        path = apin_dir / name
        if not path.is_file():
            continue
        doc, suite = load_v08_run(path, expected_split)
        cells = v05.decode_cells(doc, name)
        v05.cross_check(doc, cells, name)
        raw_m = doc["methods"][0]
        n_draws = int(doc.get("n_draws") or 1000)
        sources.append({
            "file": name,
            "suite": suite,
            "schema": v05.RUN_SCHEMA,
            "plan_id": doc.get("plan_id"),
            "n_cells": len(doc["cells"]),
            "max_drift": v05._max_drift(doc),
        })
        for cid in doc["case_ids"]:
            agg = doc["per_case"][cid][raw_m]
            srows = cells[(cid, raw_m)]
            bess = v05.finite((agg.get("bias_ess") or {}).get("bias_ess"))
            wall = v05.finite(agg.get("median_wall_s"))
            comp = v05.finite(agg.get("median_compile_s"))
            warmup_s = v05.finite(agg.get("median_warmup_s"))
            sampling_s = v05.finite(agg.get("median_sampling_s"))
            if sampling_s is None:
                sampling_s = v05.finite(agg.get("median_sample_s"))
            total_s = v05.finite(agg.get("median_total_s"))
            excl = _native_case_excludes_compile(agg, comp, wall, total_s)
            if excl is not None:
                case_exclude_flags.append(excl)
            if total_s is None and wall is not None:
                total_s = (wall + comp) if (excl is True and comp is not None) else wall
            ess_bulk = v05.finite(agg.get("median_min_ess_bulk"))
            ess_tail = v05.finite(agg.get("median_min_ess_tail"))
            max_rhat = v05.finite(agg.get("median_max_rhat"))
            raw_divs = v05.finite(agg.get("median_divs"))
            divs: int | float | None = (
                int(raw_divs)
                if raw_divs is not None and float(raw_divs).is_integer()
                else v05.r6(raw_divs)
            )
            rungs = agg.get("rungs") or {}
            std_n = int(rungs.get("Standard", 0)) + int(rungs.get("Precision", 0))
            prec_n = int(rungs.get("Precision", 0))
            n_ok = int((agg.get("status") or {}).get("ok", 0))
            n_seed = len(srows)
            clean_n = sum(1 for x in (agg.get("seed_diag_clean") or []) if x is True)
            total_ok += n_ok
            total_cells += n_seed
            total_std_plus += std_n
            total_prec += prec_n
            total_diag_clean += clean_n
            if wall is not None and wall > 0:
                walls.append(wall)
            if comp is not None:
                compiles.append(comp)
            rate = (bess / wall) if (bess is not None and wall and wall > 0) else None
            if rate is not None:
                bess_rates.append(rate)
            ess_bulk_rate = v05.finite(agg.get("median_ess_bulk_per_s"))
            if ess_bulk_rate is None and ess_bulk is not None and wall and wall > 0:
                ess_bulk_rate = ess_bulk / wall
            if ess_bulk_rate is not None:
                ess_bulk_rates.append(ess_bulk_rate)
            ess_tail_rate = v05.finite(agg.get("median_ess_tail_per_s"))
            if ess_tail_rate is None and ess_tail is not None and wall and wall > 0:
                ess_tail_rate = ess_tail / wall
            if ess_tail_rate is not None:
                ess_tail_rates.append(ess_tail_rate)
            cases.append({
                "split": expected_split,
                "target": cid,
                "dim": v05.dim_of(cid),
                "n_ok": n_ok,
                "n_seeds": n_seed,
                "rungs": v05.compact_counts(rungs),
                "reliability": agg.get("reliability"),
                "diag_clean": clean_n,
                "bias_ess": v05.r6(bess),
                "bias_ess_per_s": v05.r6(rate),
                "min_ess_bulk": v05.r6(ess_bulk),
                "min_ess_tail": v05.r6(ess_tail),
                "min_ess_bulk_per_s": v05.r6(ess_bulk_rate),
                "min_ess_tail_per_s": v05.r6(ess_tail_rate),
                "max_rhat": v05.r6(max_rhat),
                "divs": divs,
                "compile_s": v05.r6(comp),
                **({"warmup_s": v05.r6(warmup_s)} if warmup_s is not None else {}),
                **({"sampling_s": v05.r6(sampling_s)} if sampling_s is not None else {}),
                "wall_s": v05.r6(wall),
                "total_s": v05.r6(total_s),
                "evals": v05.r6(v05.pos_finite(agg.get("median_evals"))),
                **v05.cost_context(agg),
                "seeds": {**v05.cpu_cell(agg, srows, sizes=v05.iid_sizes_for(int(doc.get("n_draws") or 1000)))[0]["seeds"],
                          **_seed_details(agg, n_seed)},
            })

    if not cases:
        return None
    if case_exclude_flags and len(set(case_exclude_flags)) > 1:
        raise ValueError(
            "mixed full_native compile-time attribution: cannot combine compile-inclusive "
            "and compile-separated cases in one full_native block"
        )
    wall_includes_compile = not (bool(case_exclude_flags) and all(case_exclude_flags))
    if not wall_includes_compile:
        for c in cases:
            if "sampling_s" in c and "sample_s" not in c:
                c["sample_s"] = c["sampling_s"]
    timing_note = (
        "full_native wall_s equals compile-inclusive end-to-end total_s "
        "(compile_s + warmup_s + sampling_s + process overhead); "
        "compile_s, warmup_s, and sampling_s are reported separately for transparency."
        if wall_includes_compile
        else "full_native wall_s is sampling-only (warmup_s + sampling_s, matching peers); "
        "compile_s is attributed separately and total_s = compile_s + wall_s holds per run "
        "(per-model summary fields report independent seed medians)."
    )
    showcase_path = apin_dir / V08_SHOWCASE_FILE
    showcase = _read(showcase_path) if showcase_path.is_file() else None
    return {
        "n_models": len(cases),
        "n_cells": total_cells,
        "n_ok": total_ok,
        "std_plus": total_std_plus,
        "precision": total_prec,
        "diag_clean": total_diag_clean,
        "median_compile_s": v05.r6(statistics.median(compiles)) if compiles else None,
        "median_wall_s": v05.r6(statistics.median(walls)) if walls else None,
        "median_bias_ess_per_s": v05.r6(statistics.median(bess_rates)) if bess_rates else None,
        "median_min_ess_bulk_per_s": v05.r6(statistics.median(ess_bulk_rates)) if ess_bulk_rates else None,
        "median_min_ess_tail_per_s": v05.r6(statistics.median(ess_tail_rates)) if ess_tail_rates else None,
        "wall_s_includes_compile": wall_includes_compile,
        "n_draws": n_draws,
        "timing_note": timing_note,
        "sources": sources,
        "cases": cases,
        **({"radon_varying_slopes_showcase": showcase} if showcase is not None else {}),
    }


def _build_v08_summary(targets: list[dict[str, Any]], *, n_seeds: int) -> list[dict[str, Any]]:
    base = v05.build_summary(targets, friends=None, n_seeds=n_seeds)

    # Insert Applied & BNN summary card computed from v08_applied, v08_applied_v06, and v08_bnn targets.
    cl_targets = [t for t in targets if t["suite"].split("/", 1)[1] in V08_APPLIED_CLASSICAL_SPLITS]
    bnn_targets = [t for t in targets if t["suite"].split("/", 1)[1] in V08_BNN_SPLITS]
    app_targets = cl_targets + bnn_targets
    if app_targets:
        def _is_rel_ok(t: dict[str, Any]) -> bool:
            c = t["methods"].get(v05.CPU_HERO)
            return bool(
                c
                and all(st == "ok" for st in c.get("seeds", {}).get("status", ()))
                and (c.get("apin") or {}).get("reliability") == "ok"
            )

        app_ok = sum(1 for t in app_targets if _is_rel_ok(t))
        bnn_ok = sum(1 for t in bnn_targets if _is_rel_ok(t))
        cl_ratios = [
            t["rel"][v05.CPU_COMPARATOR]["min_ess"]
            for t in cl_targets
            if isinstance((t.get("rel") or {}).get(v05.CPU_COMPARATOR), dict)
            and t["rel"][v05.CPU_COMPARATOR].get("min_ess") is not None
        ]
        cl_med = v05._xfmt(v05.r6(statistics.median(cl_ratios))) if cl_ratios else "—"
        applied_card = {
            "key": "applied",
            "tab": "paper",
            "label": "Applied & BNN",
            "shape": f"{len(app_targets)} applied posterior & BNN models",
            "headline": f"{app_ok}/{len(app_targets)}",
            "wins": app_ok,
            "total": len(app_targets),
            "sub": f"Classical ÷nutpie {cl_med} · BNN reliable {bnn_ok}/{len(bnn_targets)}",
            "criterion": (
                f"Referee v2 reliable models on {len(cl_targets)} applied & textbook models "
                f"and {len(bnn_targets)} BNN predictive tasks"
            ),
        }
        insert_at = next((i for i, e in enumerate(base) if e.get("key") == "highd"), len(base))
        base.insert(insert_at, applied_card)
    return base


def build_release(apin_dir: pathlib.Path) -> dict[str, Any]:
    apin_dir = pathlib.Path(apin_dir)
    targets: list[dict[str, Any]] = []
    methods: list[str] = []
    suites: list[str] = []
    sources: list[dict[str, Any]] = []
    budgets: dict[str, dict[str, Any]] = {}
    cpu_methods: list[str] | None = None
    seen: set[tuple[str, str]] = set()
    host_meta: dict[str, Any] = {}
    engine_meta: dict[str, Any] = {"version": REV.lstrip("v"), "apin_git_sha": "3277c35"}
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

    for expected_split, name in V08_CPU_FILES:
        doc, suite = load_v08_run(apin_dir / name, expected_split)
        detected_seeds.append(v05.doc_seeds(doc))
        if doc.get("thermal_audit"):
            thermal[suite] = doc["thermal_audit"]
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
                    # Legacy shard runtime recorded pinned-shard core count in `physical_cores`;
                    # export it strictly as `assigned_physical_cores` and never misreport it as host cores.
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
        add(_v08_cpu_targets(doc, suite, name))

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

    full_native = _build_full_native_block(apin_dir)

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
    badge = f"PC · {'/'.join(cpu_lanes) or 'CPU'} · {host_meta.get('gpu_model', 'GPU').replace('NVIDIA GeForce ', '')}"

    return {
        "schema": SCHEMA,
        "rev": REV,
        "label": LABEL,
        "date": DATE,
        "hardware": v05._hardware(budgets, gpu),
        "hardware_badge": badge,
        "source_format": SOURCE_FORMAT,
        "summary": _build_v08_summary(targets, n_seeds=release_seeds),
        "provenance": {
            "scoring": "apin Referee v2: per-run iid@n and cross-replicate Bias-ESS",
            "iid_sizes": v05.iid_sizes_for(release_n_draws),
            "n_rel": "Capped at the run length. seeds.n_rel is included when a cap applies.",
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
        **({"full_native": full_native} if full_native is not None else {}),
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

    # Index v0.8.0 cpu-4 targets by target id so overlapping models share one row with v0.2.0..v0.7.2.
    v08_by_target: dict[str, dict[str, Any]] = {}
    v08_order: list[str] = []
    for t in release_payload.get("paper_evals", {}).get("targets", []):
        suite_str = str(t.get("suite") or "")
        if not suite_str.startswith("cpu-"):
            continue
        lane, split = suite_str.split("/", 1)
        if lane != "cpu-4":
            continue
        cid = str(t["target"])
        v08_by_target[cid] = {"split": split, "target": t}
        v08_order.append(cid)

    # Carry forward all historical rows, renaming prior `v0.7.2` key -> `v0.7.2-whitebox`
    # and appending `v0.8.0-blackbox` and `v0.8.0` on overlapping cpu-4 targets.
    rows: list[dict[str, Any]] = []
    matched_v08: set[str] = set()
    for entry in prev.get("targets", []):
        versions_map: dict[str, Any] = {}
        for vid, cell in (entry.get("versions") or {}).items():
            versions_map["v0.7.2-whitebox" if vid == "v0.7.2" else vid] = cell
        nutpie_cell = entry.get("nutpie")
        lane = str(entry.get("lane") or "")
        cid = str(entry.get("target") or "")
        if lane == "cpu-4" and cid in v08_by_target:
            matched_v08.add(cid)
            t = v08_by_target[cid]["target"]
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

    # Append the new v0.8.0 cpu-4 targets (e.g. v08_orthogonal + promoted PosteriorDB models).
    for cid in v08_order:
        if cid in matched_v08:
            continue
        info = v08_by_target[cid]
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
        if copy.get("id") == "v0.7.2":
            copy["id"] = "v0.7.2-whitebox"
            copy["label"] = "v0.7.2-whitebox"
        versions_meta.append(copy)
    versions_meta.append({
        "id": f"{REV}-blackbox",
        "label": f"{REV}-blackbox",
        "git_sha": latest_sha,
        "budget_note": "Uncapped defaults, black-box (max_evals = 0, 1800s peer cap)",
    })
    versions_meta.append({
        "id": REV,
        "label": REV,
        "git_sha": latest_sha,
        "budget_note": "Uncapped defaults, white-box (max_evals = 0, 1800s peer cap)",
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


def assert_sources_cover(release: dict[str, Any], sources: bytes) -> None:
    """Every public CPU model of the release has an entry, so a new one cannot be forgotten."""
    models = json.loads(sources)["models"]
    missing = [t["target"] for t in release["paper_evals"]["targets"]
               if t["suite"].startswith("cpu-") and not t["sealed_holdout"] and t["target"] not in models]
    if missing:
        raise ValueError(f"add {missing} to export_public_model_sources.PUBLIC_MODELS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the v0.8.0 32-model apin suite as release {REV}.")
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
        assert_sources_cover(release_payload, sources_data)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"{REV}: export failed: {exc}", file=sys.stderr)
        return 1

    size = f"{len(data):,} bytes < {MAX_BYTES:,}"
    outputs = (
        (args.out, data), (sbi_out, sbi_data), (pfn_out, pfn_data), (versions_out, versions_data), (sources_out, sources_data),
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
