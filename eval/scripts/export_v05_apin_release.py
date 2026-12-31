#!/usr/bin/env python3
"""Deterministic export of the apin v0.5 SOTA bake-off as release ``v05_sota``.

The dashboard reads schema-3 releases. This script builds one from the
``apin.run.v1`` bake-off documents (CPU lanes and the applied Friends split)
and the ``v3.2-colab-gpu-t4`` GPU lane documents in ``flywheel/baselines``.

The input list fixes release membership and order. The exporter checks per-case
aggregates against the seed records.
Preserve per-seed diagnostics where available and leave unmeasured diagnostics
null. A zero evaluation count means the runner did not report one.

The apin block preserves unrounded case medians. Compute rates from those
values because the seed table rounds elapsed seconds. results.js completes
schema-3 counts and diagnostics in the browser.

Usage:
  python3 eval/scripts/export_v05_apin_release.py            # write the release
  python3 eval/scripts/export_v05_apin_release.py --check    # verify, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys
from collections import Counter
from typing import Any

# Also works under the isolated system Python used by the release check.
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2]), str(pathlib.Path(__file__).resolve().parent)]
import export_public_model_sources as model_sources
from harness.models import ALL_PDB_DIMENSIONS, posteriordb_splits

PDB_SPLITS = posteriordb_splits()
REV = "v0.7.2"
DATE = "2026-12-23"
LABEL = "Numenomics v0.7.2 — PC evaluation suite (Cascade · Prism · Epistemic PFN)"
HARDWARE_BADGE = "PC · Ryzen 9 5900X (cpu-1/cpu-4) · RTX 5090"
SOURCE_FORMAT = "apin_sota_bakeoff"
SCHEMA = 3
MAX_BYTES = 1_500_000  # paired blocks with dual-mode white-box/black-box and per-seed diagnostic evidence
MAX_SBI_BYTES = 180_000
MAX_PFN_BYTES = 150_000
MAX_CASCADE_VERSIONS_BYTES = 750_000

EVAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_APIN_DIR = EVAL_ROOT.parent / "flywheel" / "baselines"
RELEASES_MANIFEST = EVAL_ROOT / "web" / "data" / "releases.json"
DEFAULT_OUT = EVAL_ROOT / "web" / "data" / "releases" / f"{REV}.json"
PRISM_SBI_OUT_NAME = f"{REV}_prism_sbi.json"
DEFAULT_SBI_OUT = EVAL_ROOT / "web" / "data" / "releases" / PRISM_SBI_OUT_NAME
PFN_PPD_OUT_NAME = f"{REV}_pfn_ppd.json"
DEFAULT_PFN_OUT = EVAL_ROOT / "web" / "data" / "releases" / PFN_PPD_OUT_NAME
CASCADE_VERSIONS_OUT_NAME = f"{REV}_cascade_versions.json"
DEFAULT_VERSIONS_OUT = EVAL_ROOT / "web" / "data" / "releases" / CASCADE_VERSIONS_OUT_NAME

RUN_SCHEMA = "apin.run.v1"
GPU_SCHEMA = "v3.2-colab-gpu-t4"
PRISM_SBI_SCHEMA = "prism.lighthouse.v1"
PRISM_SBI_FILE = "prism_lighthouse_sbi_results.json"
PFN_PPD_SCHEMA = "pfn_ppd.sota.v1"
PFN_PPD_FILE = "pfn_ppd_sota_results.json"
CASCADE_VERSIONS_FILE = "cascade_versions.json"
CELLS_COLUMNS = ("cell_id", "status", "rung", "n_rel", "wall_s", "evals", "quarantined")
SEEDS = 2  # replicates per (case, method) in every bake-off document

# (suite, file). The suite is "<hardware_profile>/<split>" and is checked
# against the document's own fields. Never glob: order and membership are the
# release's provenance.
CPU_FILE_SPECS = (
    ("dev", "sota_bakeoff_cpu1_dev.json", "cpu-1"),
    ("val", "sota_bakeoff_cpu1_val.json", "cpu-1"),
    ("holdout", "sota_bakeoff_cpu1_holdout.json", "cpu-1"),
    ("dev", "sota_bakeoff_cpun_dev.json", None),
    ("val", "sota_bakeoff_cpun_val.json", None),
    ("holdout", "sota_bakeoff_cpun_holdout.json", None),
    *((split, f"sota_bakeoff_{lane}_{split}.json", profile)
      for lane, profile in (("cpu1", "cpu-1"), ("cpun", None)) for split in PDB_SPLITS),
)


def cpu_file_specs(directory: pathlib.Path, *, require_complete=False):
    """Legacy snapshots predate the posteriordb studies. Require all four on publication."""
    for split, name, profile in CPU_FILE_SPECS:
        if split in PDB_SPLITS and not (directory / name).is_file():
            if require_complete:
                raise ValueError(f"{name}: missing posteriordb study")
            continue
        yield split, name, profile


CPU_FILES = (
    ("cpu-1/dev", "sota_bakeoff_cpu1_dev.json"),
    ("cpu-1/val", "sota_bakeoff_cpu1_val.json"),
    ("cpu-1/holdout", "sota_bakeoff_cpu1_holdout.json"),
    ("cpu-8/dev", "sota_bakeoff_cpun_dev.json"),
    ("cpu-8/val", "sota_bakeoff_cpun_val.json"),
    ("cpu-8/holdout", "sota_bakeoff_cpun_holdout.json"),
)
GPU_FILES = (
    ("gpu-T4/dev", "sota_bakeoff_gput4_dev.json"),
    ("gpu-T4/val", "sota_bakeoff_gput4_val.json"),
    ("gpu-T4/holdout", "sota_bakeoff_gput4_holdout.json"),
)
FRIENDS = ("applied", "sota_bakeoff_friends_applied.json")
TEXTBOOK_FRIENDS = ("applied_v06", "sota_bakeoff_friends_v06_v072.json")
# Regression networks of Wiese et al. (2023) and Izmailov et al. (2021). The ranked study covers those with a certified
# reference, the protocol document all of them, by the scores that the papers report.
BNN_STUDY = ("applied_bnn", "sota_bakeoff_bnn.json")
BNN_PROTOCOL_FILE = "bnn_protocol.json"
BNN_PROTOCOL_SCHEMA = "apin.bnn_protocol.v1"

NUMENOMICS_WORKER = "numenomics:/content/numenomics/target/release/numenomics-worker"
METHOD_ALIASES = {NUMENOMICS_WORKER: "numenomics"}
CPU_HERO, CPU_COMPARATOR = "numenomics", "nutpie"
CPU_BLACKBOX = "cascade_v06_blackbox"
RELEASE_METHOD_MAP = {
    "numenomics_whitebox": (CPU_HERO, "whitebox"),
    "numenomics_blackbox": (CPU_BLACKBOX, "blackbox"),
}
GPU_HERO, GPU_COMPARATOR = "numenomics_gpu_t4", "blackjax_nuts_t4"
GPU_METHODS = (GPU_COMPARATOR, GPU_HERO)

CLASSICAL_FRIENDS = (
    "friends_few_group_j4", "friends_ordinal_j5_k4",
    "friends_hmetad_sdt", "friends_gp_lengthscale_funnel",
)
TEXTBOOK_MODELS = (
    "friends_horseshoe_sparse", "friends_pk_ode_hier",
    "friends_meas_error_missing", "friends_dyadic_network",
    "friends_weibull_survival", "friends_mrp_crossed_logistic",
    "friends_hmm_regime",
)
BNN_FRIENDS = ("friends_bnn_xor_moons", "friends_breast_cancer_bnn", "friends_digits_bnn")
BNN_DIMS = {"bnn_sinusoidal_tanh3": 11, "bnn_forest_fire_tanh3": 44, "bnn_diabetes_tanh3": 38}
FRIENDS_DIMS = {
    "friends_few_group_j4": 6,
    "friends_ordinal_j5_k4": 17,
    "friends_hmetad_sdt": 22,
    "friends_gp_lengthscale_funnel": 27,
    "friends_horseshoe_sparse": 244,
    "friends_pk_ode_hier": 49,
    "friends_meas_error_missing": 199,
    "friends_dyadic_network": 188,
    "friends_weibull_survival": 57,
    "friends_mrp_crossed_logistic": 95,
    "friends_hmm_regime": 42,
    "friends_bnn_xor_moons": 28,
    "friends_breast_cancer_bnn": 259,
    "friends_digits_bnn": 612,
    **BNN_DIMS,
}
KNOWN_CASE_DIMS = {**ALL_PDB_DIMENSIONS, **FRIENDS_DIMS}
_NON_APPLICABLE_STATUSES = frozenset(("unavailable", "unsupported"))

def iid_sizes_for(n_draws: int = 1000) -> dict[str, int]:
    n = max(32, int(n_draws))
    return {
        "none": 0,
        "Exploratory": max(8, n // 64),
        "Intermediate": max(16, n // 16),
        "Standard": max(32, n // 4),
        "Precision": n,
    }


IID_SIZES = iid_sizes_for(1000)
RUNG_LADDER = tuple(IID_SIZES)
WALL_TOL = 5e-4
EVALS_TOL = 1.0
N_REL_TOL = 1.0

ATLAS_STUB: dict[str, Any] = {
    "n_targets": 0, "n_seeds": 0, "n_baseline_methods": 0, "oracle_methods": [],
    "methods": [], "baseline_methods": [], "targets": [], "per_target": {},
    "cells": {}, "wins": {},
}
HIGHD_STUB: dict[str, Any] = {
    "n_targets": 0, "n_seeds": 0, "vnext_converged": 0,
    "gate": {"vnext": 0, "v02": 0}, "targets": [],
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def finite(val: Any) -> float | None:
    """A finite float, or None. Booleans and non-numeric values are None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pos_finite(val: Any) -> float | None:
    """A strictly positive finite float, or None (0 and negative sentinels mean unrecorded)."""
    f = finite(val)
    return f if f is not None and f > 0 else None


def r6(val: Any) -> float | None:
    """Round to six significant digits. None stays None and never becomes 0."""
    if val is None:
        return None
    f = finite(val)
    if f is None:
        return None
    out = float(f"{f:.6g}")
    return 0.0 if out == 0 else out  # never "-0.0"


def ratio(num: float | None, den: float | None) -> float | None:
    """num ÷ den, or None unless both are finite and the denominator is positive."""
    if num is None or den is None or den <= 0:
        return None
    return r6(num / den)


def compact_counts(counts: dict[str, Any], ladder: tuple[str, ...] = RUNG_LADDER) -> str:
    """``{"Exploratory": 1, "Precision": 1}`` -> ``"Exploratory×1+Precision×1"``.

    Rung names follow the ladder from ``none`` to ``Precision``; anything else
    (routing kernels) follows alphabetically.
    """
    def order(name: str) -> tuple[int, str]:
        return (ladder.index(name), "") if name in ladder else (len(ladder), name)

    return "+".join(f"{name}×{int(counts[name])}" for name in sorted(counts, key=order))


def dim_of(case_id: str) -> int | None:
    """Dimension for a known model registry id or ``_<D>d`` suffix; None when absent."""
    if case_id in KNOWN_CASE_DIMS:
        return KNOWN_CASE_DIMS[case_id]
    match = re.search(r"_(\d+)d$", case_id)
    return int(match.group(1)) if match else None


def canonical_method(raw: str) -> str:
    if raw.startswith("numenomics_whitebox:"):
        return "numenomics_whitebox"
    if raw.startswith("numenomics_blackbox:"):
        return "numenomics_blackbox"
    if raw.startswith("numenomics:"):
        return "numenomics"
    method = METHOD_ALIASES.get(raw, raw)
    if not method or ":" in method or "/" in method:
        raise ValueError(f"method id {raw!r} has no canonical form")
    return method


def _release_method(raw: str) -> tuple[str, str | None]:
    """Map dual-mode worker specs to unified release ids and access contracts."""
    base = canonical_method(raw)
    if base in RELEASE_METHOD_MAP:
        return RELEASE_METHOD_MAP[base]
    return base, None


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# apin.run.v1: load, decode and verify
# ---------------------------------------------------------------------------

def doc_seeds(doc: dict[str, Any]) -> int:
    if isinstance(doc.get("n_seeds"), int) and int(doc["n_seeds"]) > 0:
        return int(doc["n_seeds"])
    n_cases = len(doc.get("case_ids") or ())
    n_methods = len(doc.get("methods") or ())
    n_cells = len(doc.get("cells") or ())
    if n_cases > 0 and n_methods > 0 and n_cells % (n_cases * n_methods) == 0 and n_cells > 0:
        return n_cells // (n_cases * n_methods)
    return SEEDS


def assert_no_runtime_failures(doc: dict[str, Any], label: str = "release") -> None:
    """Mirror the orchestrator's publication check without importing the scientific stack."""
    n = int(doc.get("n_seeds", doc_seeds(doc)))
    for run in doc.get("runs", []):
        if run.get("status", "ok") != "ok":
            raise ValueError(f"{label}: runtime failure {run.get('status')}")
    if "cases" in doc:
        for case in doc["cases"].values():
            for method, cell in case["methods"].items():
                counts = cell.get("status", cell.get("counts"))
                if (counts not in ({"ok": n}, {"unavailable": n}, {"unsupported": n}) or cell.get("n", n) != n
                        or cell.get("missing_seeds")):
                    raise ValueError(f"{label}: {method}: incomplete or failed seeds {counts}")
        if "cells" not in doc and doc["cases"] and n > 0:
            return
    cases, methods = doc["case_ids"], doc["methods"]
    expected = {f"b{b:04d}-m{m}" for b in range(n * len(cases)) for m in range(len(methods))}
    cells = doc.get("cells") or []
    if (n < 1 or not expected or doc.get("n_missing") or doc.get("missing_cells")
            or doc.get("n_cells_planned", len(expected)) != len(expected)
            or doc.get("n_cells_collected", len(cells)) != len(cells)
            or len(cells) != len(expected) or {r[0] for r in cells} != expected):
        raise ValueError(f"{label}: incomplete evaluation: missing or duplicate seed cells")
    statuses = {row[0]: row[1] for row in cells}
    for row in cells:
        if row[1] not in ("ok", *_NON_APPLICABLE_STATUSES):
            raise ValueError(f"{label}: {row[0]}: runtime failure {row[1]}, fix and rerun")
    for ci, cid in enumerate(cases):
        for mi, method in enumerate(methods):
            agg = doc.get("per_case", {}).get(cid, {}).get(method, {})
            counts = agg.get("status")
            actual = Counter(statuses[f"b{b * len(cases) + ci:04d}-m{mi}"] for b in range(n))
            if counts != actual or len(actual) != 1 or agg.get("n", n) != n:
                raise ValueError(f"{label}: {cid}/{method}: incomplete or failed seeds {counts}")


def load_run_dynamic(path: pathlib.Path, expected_split: str, expected_profile: str | None = None, *, require_complete=False) -> tuple[dict[str, Any], str]:
    """Read one ``apin.run.v1`` document and resolve its ``<hardware_profile>/<split>`` suite."""
    doc = _read(path)
    if doc.get("schema") != RUN_SCHEMA:
        raise ValueError(f"{path.name}: schema {doc.get('schema')!r}, expected {RUN_SCHEMA!r}")
    prof = str(doc.get("hardware_profile") or "")
    split = str(doc.get("split") or "")
    if split != expected_split or (expected_profile is not None and prof != expected_profile) or not prof.startswith("cpu-"):
        raise ValueError(
            f"{path.name}: hardware_profile/split is {prof!r}/{split!r}, "
            f"expected {expected_profile or 'cpu-*'!r}/{expected_split!r}"
        )
    if doc.get("quarantined_shards") or doc.get("quarantine_policy") != "excluded":
        raise ValueError(
            f"{path.name}: quarantined shards {doc.get('quarantined_shards')!r}; "
            "a drift-quarantined document cannot be exported"
        )
    if split in PDB_SPLITS:
        expected = set(PDB_SPLITS[split])
        cases = doc.get("case_ids", [])
        if set(cases) != expected or len(cases) != len(expected) or set(doc.get("per_case", {})) != expected:
            raise ValueError(f"{path.name}: target set differs from the {split} split")
        if "_cpun_" in path.name and prof == "cpu-1":
            raise ValueError(f"{path.name}: expected a multicore hardware profile")
    if require_complete or doc.get("budget", {}).get("package_defaults"):
        assert_no_runtime_failures(doc, label=path.name)
    return doc, f"{prof}/{split}"


def load_run(path: pathlib.Path, suite: str) -> dict[str, Any]:
    """Read one ``apin.run.v1`` document and check it is the suite it is listed as."""
    profile, split = suite.split("/", 1)
    doc, _ = load_run_dynamic(path, split, profile)
    return doc


def decode_cell_id(cell_id: Any, n_cases: int, n_methods: int, name: str, n_seeds: int = SEEDS) -> tuple[int, int, int]:
    """``b%04d-m%d`` -> (seed, case index, method index).

    ``b`` counts (seed, case) blocks and ``m`` is the method slot, so
    ``seed = b // len(case_ids)`` and ``case = case_ids[b % len(case_ids)]``.
    """
    cid = str(cell_id)
    match = re.fullmatch(r"b(\d+)-m(\d+)", cid)
    if not match:
        raise ValueError(f"{name}: malformed cell_id {cid!r}")
    block, method = int(match.group(1)), int(match.group(2))
    if cid != "b%04d-m%d" % (block, method):
        raise ValueError(f"{name}: cell_id {cid!r} is not in canonical b%04d-m%d form")
    if block >= n_cases * n_seeds or method >= n_methods:
        raise ValueError(f"{name}: cell_id {cid!r} lies outside the plan")
    return block // n_cases, block % n_cases, method


def decode_cells(doc: dict[str, Any], name: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Decode the columnar ``cells`` rows into seed rows keyed by (case, method)."""
    case_ids, methods = doc["case_ids"], doc["methods"]
    n_seeds = doc_seeds(doc)
    if tuple(doc.get("cells_columns") or ()) != CELLS_COLUMNS:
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
        if len(row) != len(CELLS_COLUMNS):
            raise ValueError(f"{name}: cell row {row!r} does not match cells_columns")
        cell = dict(zip(CELLS_COLUMNS, row))
        seed, ci, mi = decode_cell_id(cell["cell_id"], len(case_ids), len(methods), name, n_seeds=n_seeds)
        if cell["quarantined"] != 0:
            raise ValueError(f"{name}: cell {cell['cell_id']} is marked quarantined")
        out.setdefault((case_ids[ci], methods[mi]), []).append({
            "seed": seed, "status": str(cell["status"]), "rung": cell["rung"],
            "n_rel": finite(cell["n_rel"]), "wall_s": finite(cell["wall_s"]),
            "evals": finite(cell["evals"]),
        })
    for (case, method), seeds in out.items():
        got = sorted(s["seed"] for s in seeds)
        if got != list(range(n_seeds)):
            raise ValueError(f"{name}: {case}/{method} has seeds {got}, expected 0..{n_seeds - 1}")
    return out


def cross_check(doc: dict[str, Any], cells: dict[tuple[str, str], list[dict[str, Any]]], name: str) -> None:
    """Every ``per_case`` aggregate must summarise exactly the decoded ``cells`` rows."""
    per_case = doc.get("per_case") or {}
    sizes = iid_sizes_for(int(doc.get("n_draws") or 1000))
    for case in doc["case_ids"]:
        for method in doc["methods"]:
            where = f"{name}: {case}/{method}"
            agg = per_case.get(case)
            agg = agg.get(method) if isinstance(agg, dict) else None
            if not isinstance(agg, dict):
                raise ValueError(f"{where}: per_case has no entry for these cells")
            rows = cells[(case, method)]
            decoded = sorted(str(r["status"]) for r in rows)
            recorded = sorted(str(k) for k, n in (agg.get("status") or {}).items() for _ in range(int(n)))
            if decoded != recorded:
                raise ValueError(f"{where}: seed statuses {decoded} disagree with per_case {agg.get('status')}")
            usable = [r for r in rows if r["status"] not in _NON_APPLICABLE_STATUSES]
            if not usable:
                continue
            rungs: dict[str, int] = {}
            for r in usable:
                rung = str(r["rung"] or "none")
                if rung not in sizes or r["n_rel"] is None or not 0 <= r["n_rel"] <= sizes[rung]:
                    raise ValueError(f"{where}: invalid n_rel for {rung}")
                rungs[rung] = rungs.get(rung, 0) + 1
            if rungs != agg.get("rungs"):
                raise ValueError(f"{where}: rung counts {rungs} disagree with per_case {agg.get('rungs')}")
            for field, key, tol in (
                ("wall_s", "median_wall_s", WALL_TOL),
                ("evals", "median_evals", EVALS_TOL),
                ("n_rel", "median_n_rel", N_REL_TOL),
            ):
                if field == "evals":
                    vals = [r[field] for r in usable if r[field] is not None and r[field] > 0]
                    got = statistics.median(vals) if vals else 0.0
                    raw_med = finite(agg.get(key))
                    expected_val = float(raw_med) if (raw_med is not None and raw_med > 0) else 0.0
                else:
                    if any(r[field] is None for r in usable) or finite(agg.get(key)) is None:
                        raise ValueError(f"{where}: the cells or per_case lack {field}")
                    got = statistics.median(r[field] for r in usable)
                    expected_val = float(agg[key])
                if abs(got - expected_val) > tol:
                    raise ValueError(
                        f"{where}: median {field} over the cells is {got:.6g}, "
                        f"per_case reports {float(agg[key]):.6g} (tolerance {tol})"
                    )


# ---------------------------------------------------------------------------
# apin.run.v1: cells and targets
# ---------------------------------------------------------------------------

def cost_context(agg: dict[str, Any]) -> dict[str, Any]:
    """Times to 400 ESS and median peak memory (MiB), recorded from v0.10.0 on.

    A recorded null stays null (no time exists, because some seed did not converge), and an
    unrecorded field stays absent. The viewer explains the two differently.
    """
    out = {key: agg[key] for key in ("time_to_400_min_ess_warm_s", "time_to_400_min_ess_cold_s", "time_to_400_bias_ess_s") if key in agg}
    if "median_max_rss_mb" in agg:
        out["max_rss_mb"] = agg["median_max_rss_mb"]
    return out


def apin_context(agg: dict[str, Any]) -> dict[str, Any]:
    """Referee v2 context of one (case, method): everything ``apin.run.v1`` measured."""
    bias = agg.get("bias_ess") or {}
    raw = finite(bias.get("bias_ess"))
    wall = finite(agg.get("median_wall_s"))
    evals = pos_finite(agg.get("median_evals"))
    grad_evals = pos_finite(agg.get("median_grad_evals"))
    density_evals = pos_finite(agg.get("median_density_evals"))
    kernel = (agg.get("routing") or {}).get("kernel")
    out: dict[str, Any] = {
        "bias_ess": raw,
        "bias_ess_median": bias.get("bias_ess_median"),
        "wall_s": wall,
        "evals": evals,
        "bias_ess_per_s": raw / wall if raw is not None and wall else None,
        "bias_ess_per_1k_evals": raw * 1000 / evals if raw is not None and evals else None,
        "rungs": compact_counts(agg.get("rungs", {})),
        "median_n_rel": agg.get("median_n_rel"),
        "worst_group": bias.get("worst_group"),
        "reliability": agg.get("reliability"),
        "compile_s": agg.get("median_compile_s"),
        "rmst_s": agg.get("rmst_s"),
    }
    for key in ("open_score", "debiased_bias_ess", "mean_std_risk", "worst_bias_share", "debiased_worst_risk", "debiased_worst_risk_se"):
        if key in bias or key in agg:
            out[key] = bias.get(key, agg.get(key))
    for key in ("jit_s", "warmup_s", "sampling_s", "sample_s", "total_s", "warmup_evals", "sampling_evals", "min_ess_bulk", "min_ess_tail"):
        if "median_" + key in agg:
            out[key] = agg["median_" + key]
    out.update(cost_context(agg))
    if "paired_risk_vs_numenomics" in agg or "paired_risk" in agg:
        out["paired_risk"] = agg.get("paired_risk_vs_numenomics", agg.get("paired_risk"))
    if agg.get("evals_source"):
        out["evals_source"] = str(agg["evals_source"])
    if agg.get("evals_scope"):
        out["evals_scope"] = str(agg["evals_scope"])
    if agg.get("divs_unreported") is True:
        out["divs_unreported"] = True
    if agg.get("access_contract"):
        out["access_contract"] = str(agg["access_contract"])
    for key in ("median_worker_reported_evals", "median_meter_evals_diff"):
        if key in agg and agg[key] is not None:
            out[key] = agg[key]
    diag = agg.get("diagnostics")
    if isinstance(diag, dict):
        for key in (
            "cascade_version",
            "output_contract",
            "access_contract",
            "whitebox_active",
            "whitebox_lift_level",
            "whitebox_affine_peeled",
            "whitebox_funnel_edges",
            "whitebox_schur_eliminated",
        ):
            if key in diag and diag[key] is not None:
                out.setdefault(key, diag[key])
    if grad_evals is not None:
        out["median_grad_evals"] = grad_evals
    if density_evals is not None:
        out["median_density_evals"] = density_evals
    if kernel:
        out["routing_kernel"] = compact_counts(kernel)
    return out


def unmeasured(n: int) -> dict[str, list[None]]:
    """Per-seed R-hat and divergences that ``apin.run.v1`` does not record.

    They are written out as null rather than left absent so that a reader of the
    raw file sees "unmeasured" where a schema-3 viewer expects a diagnostic.
    """
    return {"divs": [None] * n, "max_rhat": [None] * n}


def cpu_cell(
    agg: dict[str, Any], rows: list[dict[str, Any]], *, sizes: dict[str, int] = IID_SIZES
) -> tuple[dict[str, Any], float | None]:
    """Lean cell for one (case, method), plus the raw headline Bias-ESS it came from."""
    rows = sorted(rows, key=lambda r: r["seed"])
    seeds: dict[str, Any] = {
        "status": [str(r["status"]) for r in rows],
        "time_s": [r6(r["wall_s"]) for r in rows],
    }
    evals = [r6(v) for r in rows for v in (pos_finite(r["evals"]),)]  # <=0 = not recorded
    if any(v is not None for v in evals):
        seeds["evals"] = evals
    # A shorter run can pass iid@n while recording n_rel < n.
    if any(r["n_rel"] != sizes.get(r["rung"] or "none") for r in rows):
        seeds["n_rel"] = [r["n_rel"] for r in rows]
    seeds.update(unmeasured(len(rows)))
    raw_divs = agg.get("seed_divs")
    if isinstance(raw_divs, list) and len(raw_divs) == len(rows) and any(v is not None for v in raw_divs):
        seeds["divs"] = [int(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None for v in raw_divs]
    raw_rhat = agg.get("seed_max_rhat")
    if isinstance(raw_rhat, list) and len(raw_rhat) == len(rows) and any(v is not None for v in raw_rhat):
        seeds["max_rhat"] = [r6(v) for v in raw_rhat]
    for key in ("rung", "bias_ess", "diag_clean", "pareto_k", "kish_ess"):
        if "seed_" + key in agg:
            values = agg["seed_" + key]
            if len(values) != len(rows):
                raise ValueError(f"misaligned seed_{key} evidence")
            seeds[key] = values
    fin_divs = [v for v in seeds["divs"] if v is not None]
    fin_rhat = [v for v in seeds["max_rhat"] if v is not None]
    gate: bool | None = None
    if fin_divs and fin_rhat:
        gate = bool(statistics.median(fin_rhat) <= 1.01 and statistics.median(fin_divs) == 0)
    if "diag_clean" in seeds:
        measured = [x for x in seeds["diag_clean"] if x is not None]
        gate = all(measured) if measured else None
    cell: dict[str, Any] = {"seeds": seeds}
    context = apin_context(agg)
    if agg.get("rmst_precision_s") is not None:
        context["rmst_precision_s"] = r6(agg["rmst_precision_s"])
    raw = context["bias_ess"]
    cell.update(gate=gate, apin=context, min_ess=raw)
    return cell, raw


def rel_block(bias: dict[str, float | None], hero: str, comparator: str) -> dict[str, Any]:
    """Hero ÷ comparator on the one metric both lanes share: headline Bias-ESS."""
    value = ratio(bias.get(hero), bias.get(comparator))
    return {comparator: {"min_ess": value}} if value is not None else {}


def cpu_targets(doc: dict[str, Any], suite: str, name: str) -> list[dict[str, Any]]:
    cells = decode_cells(doc, name)
    cross_check(doc, cells, name)
    sizes = iid_sizes_for(int(doc.get("n_draws") or 1000))
    resolved = [_release_method(m) for m in doc["methods"]]
    methods = [m for m, _ in resolved]
    if len(set(methods)) != len(methods):
        raise ValueError(f"{name}: canonical method ids collide")
    targets = []
    for case in doc["case_ids"]:
        out: dict[str, Any] = {}
        bias: dict[str, float | None] = {}
        for raw_method, (method, contract) in zip(doc["methods"], resolved):
            if all(r["status"] in _NON_APPLICABLE_STATUSES for r in cells[case, raw_method]):
                continue
            out[method], bias[method] = cpu_cell(
                doc["per_case"][case][raw_method], cells[(case, raw_method)], sizes=sizes
            )
            if contract is not None:
                out[method]["apin"]["access_contract"] = contract
        targets.append({
            "suite": suite, "target": case, "dim": dim_of(case), "locked_ood": suite.endswith("/posteriordb_holdout"),
            "methods": out, "rel": rel_block(bias, CPU_HERO, CPU_COMPARATOR),
        })
    return targets


# ---------------------------------------------------------------------------
# v3.2-colab-gpu-t4
# ---------------------------------------------------------------------------

def gpu_cell(rec: dict[str, Any], case: str) -> tuple[dict[str, Any], float | None]:
    """Lean cell for one GPU run record. Only case-level medians are on record."""
    scored = [c for c in rec["metrics"]["cases"] if c.get("case") == case]
    if len(scored) != 1:
        raise ValueError(f"{rec.get('method')!r}: expected one scored row for {case!r}")
    row = scored[0]
    parts = str(row.get("ok", "")).split("/")
    if len(parts) != 2 or int(parts[1]) < 1 or not 0 <= int(parts[0]) <= int(parts[1]):
        raise ValueError(f"{rec['method']!r}: cannot read replicate runs from ok={row.get('ok')!r}")
    n_ok, n_gpu_seeds = int(parts[0]), int(parts[1])
    wall = finite(row.get("wall_s"))
    if wall is None or abs(wall - float(rec["wall_s_median"])) > WALL_TOL:
        raise ValueError(f"{rec['method']!r}: case wall_s disagrees with wall_s_median {rec.get('wall_s_median')!r}")
    cell: dict[str, Any] = {
        "seeds": {"status": ["ok"] * n_ok + ["incomplete"] * (n_gpu_seeds - n_ok), "time_s": [None] * n_gpu_seeds},
        "time_s": wall,
    }
    cell["seeds"].update(unmeasured(n_gpu_seeds))
    rhat = finite(row.get("max_split_rhat"))
    if rhat is not None:
        cell["max_rhat"] = rhat
    raw = finite(row.get("bias_ess"))
    cell["min_ess"] = raw
    cell["gate"] = None  # divergences are not on record, so the gate cannot be evaluated
    cell["apin"] = {
        "arena": rec.get("arena"),
        "output_contract": rec.get("output_contract"),
        "access_contract": rec.get("access_contract"),
        "workload": rec.get("workload"),
        "primary_score": r6(rec.get("primary_score")),
        "s_exploratory": rec.get("s_exploratory"),
        "s_standard": rec.get("s_standard"),
        "s_precision": rec.get("s_precision"),
        "method_summary": rec.get("method_summary"),
        "precision": rec.get("precision"),
        "bias_ess_per_s": raw / wall if raw is not None and wall else None,
        **{key: row.get(key) for key in (
            "bias_ess", "wall_s", "mean_err", "spread_err", "tail_err", "query_err",
            "asinh_mmd", "min_ess_bulk", "min_ess_tail", "max_split_rhat", "ok",
        )},
    }
    for key in ("compile_s", "warmup_s", "sample_s", "sampling_s", "total_s", "n_draws", "debiased_bias_ess", "mean_std_risk", "worst_bias_share", "reference_audit", "paired_risk"):
        if key in row:
            cell["apin"][key] = row[key]
    if "seeds" in row:
        cell["seeds"].update(row["seeds"])
    flags = [x for x in cell["seeds"].get("diag_clean", []) if isinstance(x, bool)]
    clean = all(flags) if flags else row.get("diag_clean", rec.get("diag_clean"))
    if isinstance(clean, bool):
        cell["diag_clean"] = clean
        cell["gate"] = clean
    if rec["metrics"].get("protocol"):
        cell["apin"]["protocol"] = rec["metrics"]["protocol"]
    return cell, raw


def gpu_target(doc: dict[str, Any], suite: str, name: str) -> dict[str, Any]:
    profile = suite.split("/", 1)[0]
    if doc.get("schema_version") != GPU_SCHEMA:
        raise ValueError(f"{name}: schema_version {doc.get('schema_version')!r}, expected {GPU_SCHEMA!r}")
    records: dict[str, dict[str, Any]] = {}
    for rec in doc.get("runs") or []:
        if rec.get("hardware_profile") != profile:
            raise ValueError(f"{name}: hardware_profile {rec.get('hardware_profile')!r}, expected {profile!r}")
        if rec.get("method") in records:
            raise ValueError(f"{name}: duplicate run record for {rec.get('method')!r}")
        records[rec["method"]] = rec
    if sorted(records) != sorted(GPU_METHODS):
        raise ValueError(f"{name}: methods {sorted(records)}, expected {sorted(GPU_METHODS)}")
    cases = {str(c.get("case")) for rec in records.values() for c in rec["metrics"]["cases"]}
    if len(cases) != 1:
        raise ValueError(f"{name}: covers cases {sorted(cases)}; one case per GPU lane document is expected")
    case = cases.pop()
    methods: dict[str, Any] = {}
    bias: dict[str, float | None] = {}
    for method in GPU_METHODS:
        methods[method], bias[method] = gpu_cell(records[method], case)
    return {
        "suite": suite, "target": case, "dim": dim_of(case), "locked_ood": False,
        "methods": methods, "rel": rel_block(bias, GPU_HERO, GPU_COMPARATOR),
    }


# ---------------------------------------------------------------------------
# Friends
# ---------------------------------------------------------------------------

def nn_row(case: str, method: str, cell: dict[str, Any], agg: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    accuracy = finite(summary.get("accuracy"))
    evals = pos_finite(agg.get("median_evals"))
    row: dict[str, Any] = {
        "dataset": case, "dim": None, "model": case, "method": method,
        "time_s": agg.get("median_wall_s"),
        "acc_pct": r6(accuracy * 100) if accuracy is not None else None,
        "nll": summary.get("mean_nll"),
        **{key: summary.get(key) for key in ("elpd", "mean_nll", "accuracy", "ece", "brier")},
        # A partial prediction may have come from just one successful seed.
        "timeout": "timeout" in cell["seeds"]["status"],
        "status": list(cell["seeds"]["status"]),
        **{key: summary[key] for key in ("rmse", "coverage90") if key in summary},
    }
    if evals is not None:  # <=0 = not recorded
        row["evals"] = r6(evals)
    return row


def friends_block(doc: dict[str, Any], name: str) -> dict[str, Any]:
    """Split the applied Friends document into classical rows and BNN predictions."""
    cells = decode_cells(doc, name)
    cross_check(doc, cells, name)
    sizes = iid_sizes_for(int(doc.get("n_draws") or 1000))
    case_ids = doc["case_ids"]
    if sorted(case_ids) != sorted(CLASSICAL_FRIENDS + BNN_FRIENDS):
        raise ValueError(f"{name}: cases {case_ids} are not the seven Friends models")
    resolved = [_release_method(m) for m in doc["methods"]]
    classical: list[dict[str, Any]] = []
    nn: list[dict[str, Any]] = []
    posterior: list[dict[str, Any]] = []
    for case in case_ids:  # file order
        built: dict[str, tuple[dict[str, Any], dict[str, Any], float | None]] = {}
        for raw_method, (method, contract) in zip(doc["methods"], resolved):
            agg = doc["per_case"][case][raw_method]
            if all(r["status"] in _NON_APPLICABLE_STATUSES for r in cells[case, raw_method]):
                continue
            cell, bias = cpu_cell(agg, cells[(case, raw_method)], sizes=sizes)
            if contract is not None:
                cell["apin"]["access_contract"] = contract
            built[method] = (cell, agg, bias)
        if case in BNN_FRIENDS:
            for method, (cell, agg, _) in built.items():
                posterior.append({"model": case, "method": method, **cell})
                if agg.get("predictive_summary"):
                    nn.append(nn_row(case, method, cell, agg, agg["predictive_summary"]))
            continue
        bias = {method: raw for method, (_, _, raw) in built.items()}
        for method, (cell, _, _) in built.items():
            row: dict[str, Any] = {"model": case, "method": method, **cell}
            if method == CPU_HERO:
                rel = rel_block(bias, CPU_HERO, CPU_COMPARATOR)
                if rel:  # no ratio against a comparator that produced no usable draws
                    row["rel"] = rel
            classical.append(row)
    return {
        "n_classical": sum(1 for c in case_ids if c in CLASSICAL_FRIENDS),
        "n_nn": sum(1 for c in case_ids if c in BNN_FRIENDS),
        "classical_models": [c for c in case_ids if c in CLASSICAL_FRIENDS],
        "nn_datasets": [c for c in case_ids if c in BNN_FRIENDS],
        "classical": classical,
        "nn_bnn": nn,
        "bnn_posterior": posterior,
    }


def bnn_study_rows(doc: dict[str, Any], name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Posterior and predictive rows of the ranked study on the networks of the two BNN papers."""
    if sorted(doc["case_ids"]) != sorted(BNN_DIMS):
        raise ValueError(f"{name}: cases {doc['case_ids']} are not {sorted(BNN_DIMS)}")
    cells = decode_cells(doc, name)
    cross_check(doc, cells, name)
    sizes = iid_sizes_for(int(doc.get("n_draws") or 1000))
    posterior, nn = [], []
    for case in doc["case_ids"]:
        for raw_method in doc["methods"]:
            rows = cells[case, raw_method]
            if all(r["status"] in _NON_APPLICABLE_STATUSES for r in rows):
                continue
            method, contract = _release_method(raw_method)
            agg = doc["per_case"][case][raw_method]
            cell, _ = cpu_cell(agg, rows, sizes=sizes)
            if contract is not None:
                cell["apin"]["access_contract"] = contract
            posterior.append({"model": case, "method": method, **cell})
            if agg.get("predictive_summary"):
                nn.append(nn_row(case, method, cell, agg, agg["predictive_summary"]))
    return posterior, nn


def bnn_protocol_block(doc: dict[str, Any], name: str) -> dict[str, Any]:
    """Median scores over seeds, per task and method. A failed seed leaves the score out: a survivor cannot stand in."""
    if doc.get("schema") != BNN_PROTOCOL_SCHEMA:
        raise ValueError(f"{name}: schema {doc.get('schema')!r}, expected {BNN_PROTOCOL_SCHEMA!r}")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in doc["rows"]:
        groups.setdefault((row["case_id"], row["method"]), []).append(row)
    out = []
    for (case, raw_method), rows in groups.items():
        # A suffix marks a size other than the paper's, which is another method.
        base, _, suffix = raw_method.partition(":")
        method, contract = _release_method(raw_method) if base.startswith("numenomics") else (base, None)
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError(f"{name}: {case}/{raw_method}: duplicate seeds")
        entry: dict[str, Any] = {"target": case, "method": method, "status": [str(r["status"]) for r in rows]}
        if contract is not None:
            entry["access_contract"] = contract
        if suffix and method == base:
            entry["size"] = int(suffix)
        if all(r["status"] == "ok" for r in rows):
            for key, dst in (("lppd", "lppd"), ("rmse", "rmse"), ("ece", "ece"), ("coverage90", "coverage90"),
                             ("tv_to_reference", "tv"), ("function_rhat_max", "function_rhat"),
                             ("weight_rhat_max", "weight_rhat"), ("wall_seconds", "wall_s"), ("evals", "evals")):
                values = [finite(r.get(key)) for r in rows]
                if all(v is not None for v in values):
                    entry[dst] = r6(statistics.median(values))
        out.append(entry)
    return {"file": name, "hardware_profile": doc.get("hardware_profile"), "n_draws": doc.get("n_draws"), "rows": out}


# ---------------------------------------------------------------------------
# Prism Lighthouse SBI & Amortized
# ---------------------------------------------------------------------------

def _sbi_cell(raw: dict[str, Any], name: str) -> dict[str, Any]:
    valid = {"ok", "timeout", "skipped", "error", "unavailable"}
    status = raw.get("status")
    kind = str(raw.get("status_kind") or (status if status in valid else "error"))
    if kind not in valid:
        raise ValueError(f"{name}: invalid status_kind {kind!r}")
    es = finite(raw.get("mean_energy_score"))
    if kind == "ok" and es is None:
        raise ValueError(f"{name}: ok cell {raw.get('family_id')}/{raw.get('method_id')} lacks mean_energy_score")
    out: dict[str, Any] = {"status": kind}
    for src, dst in (
        ("mean_energy_score", "energy_score"),
        ("es_skill", "es_skill"),
        ("mean_heldout_log_q", "heldout_log_q"),
        ("coverage_90", "coverage_90"),
        ("sbc_ks_stat", "sbc_ks_stat"),
        ("ref_c2st_mean", "ref_c2st"),
        ("ref_sw1_mean", "ref_sw1"),
        ("train_wall_s", "train_s"),
        ("batch_infer_ms_per_obs", "infer_ms"),
        ("worst_stratum_es", "worst_es"),
        ("total_wall_k1000_s", "k1000_s"),
    ):
        val = r6(raw.get(src))
        if val is not None:
            out[dst] = val
    if raw.get("backend"):
        out["backend"] = str(raw["backend"])
    if raw.get("hardware_used"):
        out["hardware_used"] = str(raw["hardware_used"])
    return out


def prism_sbi_block(doc: dict[str, Any], name: str) -> dict[str, Any]:
    """Export paired Lighthouse matrices, keeping declared order followed by new families."""
    if doc.get("schema_version") != PRISM_SBI_SCHEMA:
        raise ValueError(f"{name}: schema_version {doc.get('schema_version')!r}, expected {PRISM_SBI_SCHEMA!r}")
    lh = doc.get("lighthouse") or {}
    protocol = {**(lh.get("protocol") or {}), **(doc.get("protocol") or {})}
    provenance = {"file": name, "schema_version": PRISM_SBI_SCHEMA}
    for key in ("seed", "n_sim", "n_eval", "n_draws", "n_ref_cases", "hardware"):
        provenance[key] = doc.get(key, lh.get(key, protocol.get(key)))
    for key in ("timeout_policy", "oracle_polisher", "tiers"):
        value = doc.get(key, lh.get(key, protocol.get(key)))
        if value is not None:
            provenance[key] = value

    targets: list[dict[str, Any]] = []
    block = {"provenance": provenance}
    for track, kind in (("track_a_sbi", "sbi"), ("track_c_amortized", "amortized")):
        records = lh.get(track) or []
        families = dict.fromkeys(lh.get(f"{kind}_families") or [])
        methods = dict.fromkeys(lh.get(f"{kind}_methods") or [])
        cells = {}
        for record in records:
            family, method = record["family_id"], record["method_id"]
            if (family, method) in cells:
                raise ValueError(f"{name}: duplicate {track} cell {family}/{method}")
            families[family] = methods[method] = None
            cells[family, method] = record
        if (families and not methods) or len(cells) != len(families) * len(methods):
            raise ValueError(f"{name}: incomplete {track} matrix ({len(cells)} cells)")
        block[f"{kind}_methods"] = list(methods)
        for family in families:
            first = cells[family, next(iter(methods))]
            meta = (lh.get("family_meta") or {}).get(family, {})
            split = meta.get("split") or first.get("split") or "dev"
            if kind == "amortized" and split != "frontier":
                split = "amortized"
            n_sim = meta.get("n_sim", first.get("n_sim"))
            targets.append({
                "target": family,
                "split": split,
                **({"track": kind} if kind == "amortized" and split == "frontier" else {}),
                **({"n_sim": n_sim} if n_sim is not None and n_sim != provenance["n_sim"] else {}),
                "dim": meta.get("theta_dim", first.get("theta_dim")),
                "obs_dim": meta.get("obs_dim", first.get("obs_dim")),
                "obs_kind": meta.get("obs_kind", first.get("obs_kind", "dense")),
                "bounded": bool(meta.get("has_bounded_support", first.get("has_bounded_support"))),
                "methods": {m: _sbi_cell(cells[family, m], name) for m in methods},
            })
    if not targets:
        raise ValueError(f"{name}: missing Lighthouse targets")
    block["targets"] = targets
    return block


# ---------------------------------------------------------------------------
# Epistemic PFN & Joint PPD
# ---------------------------------------------------------------------------

PFN_DECLARED_METHODS = (
    "NumenomicsPFN",
    "NumenomicsPFNDyadic",
    "PriorLabsTabPFNV2",
    "PriorLabsTabPFNBalanced",
    "EpICL",
    "NGBoost",
    "NumPyHMC",
    "ConjugateRidge",
    "ExactBayesOracle",
)
PFN_BLIND_METHODS = (
    "NumenomicsPFNAuto",
    "EpICL",
    "EpiCopula",
    "PriorLabsTabPFNV2",
    "PriorLabsTabPFNBalanced",
    "NGBoost",
    "ConjugateRidge",
)


def _pfn_cell(raw: dict[str, Any], name: str) -> dict[str, Any]:
    failures = int(raw.get("failures") or 0)
    kind = "ok" if failures == 0 else "error"
    es = finite(raw.get("energy"))
    if kind == "ok" and es is None:
        raise ValueError(f"{name}: ok cell {raw.get('family')}/{raw.get('method')} lacks energy")
    out: dict[str, Any] = {
        "status": kind,
        "k": int(raw["k"]),
        "provenance": str(raw.get("provenance") or "stateless"),
    }
    inf_fields = raw.get("infinite_fields") or {}
    if raw.get("joint_nll_infinite") or inf_fields.get("joint_nll"):
        out["joint_nll_infinite"] = True
    if raw.get("excess_nll_infinite") or inf_fields.get("excess_nll"):
        out["excess_nll_infinite"] = True
    for src, dst in (
        ("energy", "energy_score"),
        ("joint_nll", "joint_nll"),
        ("marginal_crps", "marginal_crps"),
        ("marginal_nll", "marginal_nll"),
        ("decision_crps", "decision_crps"),
        ("excess_nll", "excess_nll"),
        ("cov90", "coverage_90"),
        ("warm_ms", "infer_ms"),
        ("train_seconds", "train_s"),
    ):
        val = r6(raw.get(src))
        if val is not None and (dst != "train_s" or val > 0):
            out[dst] = val
    if raw.get("contrast_mode"):
        out["contrast_mode"] = str(raw["contrast_mode"])
    return out


def pfn_ppd_block(doc: dict[str, Any], name: str) -> dict[str, Any]:
    """Export the paired Track 1 (10 declared) and Track 2 (4 blind) PFN & PPD matrices."""
    if doc.get("schema_version") != PFN_PPD_SCHEMA:
        raise ValueError(f"{name}: schema_version {doc.get('schema_version')!r}, expected {PFN_PPD_SCHEMA!r}")
    fmeta = doc.get("family_meta") or {}
    declared_fams = [f for f, m in fmeta.items() if m.get("track") == "declared"]
    blind_fams = [f for f, m in fmeta.items() if m.get("track") == "blind"]
    if len(declared_fams) != 10 or len(blind_fams) != 4:
        raise ValueError(
            f"{name}: expected 10 declared and 4 blind families, got {len(declared_fams)} and {len(blind_fams)}"
        )
    sota_rows = {(r["family"], r["method"]): r for r in doc.get("sota_k10_rows") or []}
    blind_rows = {(r["family"], r["method"]): r for r in doc.get("blind_rows") or []}

    targets: list[dict[str, Any]] = []
    for fam in declared_fams:
        meta = fmeta[fam]
        digests_ref: list[str] | None = None
        k_ref: int | None = None
        methods_out: dict[str, Any] = {}
        for m in PFN_DECLARED_METHODS:
            row = sota_rows.get((fam, m))
            if row is None:
                if m == "ExactBayesOracle" and meta["grade"] != "A":
                    methods_out[m] = {"status": "skipped", "skip_reason": "grade_a_only"}
                    continue
                if m == "EpICL" and meta["binary"]:
                    methods_out[m] = {"status": "skipped", "skip_reason": "continuous_only"}
                    continue
                raise ValueError(f"{name}: missing declared row {fam}/{m}")
            digests = list(row.get("task_digests") or [])
            if not digests:
                raise ValueError(f"{name}: {fam}/{m} lacks task_digests")
            if digests_ref is None:
                digests_ref = digests
                k_ref = int(row["k"])
            elif digests != digests_ref or int(row["k"]) != k_ref:
                raise ValueError(f"{name}: task pairing mismatch on {fam}/{m}")
            methods_out[m] = _pfn_cell(row, name)
        targets.append({
            "target": fam,
            "track": "declared",
            "split": str(meta["split"]),
            "grade": str(meta["grade"]),
            "dim": int(meta["n_queries"]),
            "n_context": int(meta["n_context"]),
            "feature_dim": int(meta["feature_dim"]),
            "binary": bool(meta["binary"]),
            "latent": bool(meta["latent"]),
            "has_decision": bool(meta.get("has_decision"))
            or any(c.get("decision_crps") is not None for c in methods_out.values()),
            "k": int(k_ref or 10),
            "methods": methods_out,
        })

    for fam in blind_fams:
        meta = fmeta[fam]
        digests_ref = None
        k_ref = None
        methods_out = {}
        for m in PFN_BLIND_METHODS:
            row = blind_rows.get((fam, m))
            if row is None:
                raise ValueError(f"{name}: missing blind row {fam}/{m}")
            digests = list(row.get("task_digests") or [])
            if not digests:
                raise ValueError(f"{name}: {fam}/{m} lacks task_digests")
            if digests_ref is None:
                digests_ref = digests
                k_ref = int(row["k"])
            elif digests != digests_ref or int(row["k"]) != k_ref:
                raise ValueError(f"{name}: blind task pairing mismatch on {fam}/{m}")
            methods_out[m] = _pfn_cell(row, name)
        targets.append({
            "target": fam,
            "track": "blind",
            "split": "blind",
            "grade": "blind",
            "dim": int(meta["n_queries"]),
            "n_context": int(meta["n_context"]),
            "feature_dim": int(meta["feature_dim"]),
            "binary": bool(meta["binary"]),
            "latent": bool(meta["latent"]),
            "has_decision": bool(meta.get("has_decision"))
            or any(c.get("decision_crps") is not None for c in methods_out.values()),
            "k": int(k_ref or 15),
            "methods": methods_out,
        })

    env = doc.get("environment") or {}
    out_block: dict[str, Any] = {
        "provenance": {
            "file": name,
            "schema_version": PFN_PPD_SCHEMA,
            "suite_id": doc.get("suite_id"),
            "paired_seed": doc.get("paired_seed"),
            "blind_seed": doc.get("blind_seed"),
            "k_paired": doc.get("k_paired"),
            "k_blind": doc.get("k_blind"),
            "train_tasks": doc.get("train_tasks"),
            "blind_train_tasks": doc.get("blind_train_tasks"),
            "draws": doc.get("draws"),
            "worker_sha256": env.get("worker_sha256"),
            "worker_protocol": env.get("worker_protocol"),
            **({"numenomics_git_sha": env["numenomics_git_sha"]} if env.get("numenomics_git_sha") else {}),
            **({"torch_device": env["torch_device"]} if env.get("torch_device") else {}),
            **({"cuda_device": env["cuda_device"]} if env.get("cuda_device") else {}),
            "packages": env.get("packages"),
        },
        "declared_methods": list(PFN_DECLARED_METHODS),
        "blind_methods": list(PFN_BLIND_METHODS),
        "targets": targets,
    }
    raw_pi = doc.get("paired_intervals")
    if isinstance(raw_pi, dict):
        cleaned_pi: dict[str, list[dict[str, Any]]] = {}
        for track_key in ("declared_k10_vs_numenomics_pfn", "blind_vs_numenomics_pfn_auto"):
            items = raw_pi.get(track_key)
            if not isinstance(items, list):
                continue
            track_out = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                entry: dict[str, Any] = {
                    "family": it.get("family"),
                    "hero": it.get("hero"),
                    "comparator": it.get("comparator"),
                }
                for mkey in ("energy", "joint_nll", "marginal_crps"):
                    mv = it.get(mkey)
                    if isinstance(mv, dict):
                        entry[mkey] = {k: (r6(v) if isinstance(v, (int, float)) else v) for k, v in mv.items()}
                track_out.append(entry)
            cleaned_pi[track_key] = track_out
        if cleaned_pi:
            out_block["paired_intervals"] = cleaned_pi
    return out_block


# ---------------------------------------------------------------------------
# release assembly
# ---------------------------------------------------------------------------

def _xfmt(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}×" if value < 10 else f"{value:.0f}×"


def build_summary(targets: list[dict[str, Any]], friends: dict[str, Any] | None = None, n_seeds: int = SEEDS) -> list[dict[str, Any]]:
    """Scoreboard across diagnostic CPU/GPU targets and applied classical/BNN models."""
    lanes = []
    for lane, hero in (("CPU", CPU_HERO), ("GPU", GPU_HERO)):
        cells = [t["methods"][hero] for t in targets if hero in t["methods"]]
        if cells:
            lanes.append((
                lane,
                sum(status == "ok" for c in cells for status in c["seeds"]["status"]),
                sum(len(c["seeds"]["status"]) for c in cells),
            ))
    ok = sum(o for _, o, _ in lanes)
    total = sum(n for _, _, n in lanes)

    hero_gates: list[tuple[str, bool]] = []
    block_diagnostics = False
    for lane, hero in (("CPU", CPU_HERO), ("GPU", GPU_HERO)):
        for t in targets:
            c = t["methods"].get(hero)
            if not c:
                continue
            if "diag_clean" in c["seeds"]:
                block_diagnostics = True
                hero_gates.extend((lane, flag) for flag in c["seeds"]["diag_clean"] if isinstance(flag, bool))
            elif isinstance(c.get("diag_clean"), bool):
                hero_gates.append((lane, c["diag_clean"]))
            elif isinstance(c.get("gate"), bool):
                hero_gates.append((lane, bool(c["gate"])))
            elif isinstance(c.get("max_rhat"), (int, float)) and c["seeds"].get("divs") and any(v is not None for v in c["seeds"]["divs"]):
                divs_fin = [v for v in c["seeds"]["divs"] if v is not None]
                hero_gates.append((lane, bool(float(c["max_rhat"]) <= 1.01 and statistics.median(divs_fin) == 0)))
    if hero_gates:
        conv_wins = sum(1 for _, g in hero_gates if g)
        conv_total = len(hero_gates)
        conv_by_lane = []
        for lane in ("CPU", "GPU"):
            lg = [g for ln, g in hero_gates if ln == lane]
            if lg:
                conv_by_lane.append(f"{lane} {sum(1 for g in lg if g)}/{len(lg)}")
        conv_entry = {
            "key": "conv", "tab": "paper", "label": "Convergence", "shape": "R̂ ≤ 1.01 · 0 div",
            "headline": f"{conv_wins}/{conv_total}", "wins": conv_wins, "total": conv_total,
            "sub": " · ".join(conv_by_lane) if conv_by_lane else f"{conv_wins}/{conv_total} diagnostic models",
            "criterion": f"median rank-normalised split R̂ ≤ 1.01 ∧ median divs = 0 · {n_seeds} seeds per model",
        }
    else:
        conv_entry = {
            "key": "conv", "tab": "paper", "label": "Convergence", "shape": "R̂ ≤ 1.01 · 0 div",
            "headline": "—", "wins": 0, "total": 0, "sub": "R̂ and divergences not recorded",
            "criterion": "median rank-normalised R̂ ≤ 1.01 ∧ divs = 0 · unmeasured in apin.run.v1",
        }

    if block_diagnostics:
        conv_entry.update(label="Diagnostic health", shape="Clean runs with measured diagnostics",
                          criterion="R̂ ≤ 1.05 and no reported divergences, or Pareto k̂ ≤ 0.5")
        if not hero_gates:
            conv_entry["sub"] = "No self-diagnostics measured"

    entries: list[dict[str, Any]] = [{
        "key": "complete", "tab": "paper", "label": "Completion",
        "shape": "runs that finished with status ok",
        "headline": f"{ok}/{total}", "wins": ok, "total": total,
        "sub": " · ".join(f"{lane} {o}/{n}" for lane, o, n in lanes),
        "criterion": f"numenomics cells with status ok ÷ cells collected · {n_seeds} seeds per model",
    }, conv_entry]

    by_comparator: dict[str, list[tuple[str, float | None]]] = {}
    for target in targets:
        lane_prof = str(target["suite"]).split("/", 1)[0]
        for comparator, metrics in target["rel"].items():
            by_comparator.setdefault(comparator, []).append((lane_prof, metrics["min_ess"]))
    for comparator, pairs in by_comparator.items():
        clean = [v for _, v in pairs if v is not None]
        median = r6(statistics.median(clean)) if clean else None
        wins = sum(1 for v in clean if v >= 1.0)
        by_lane: dict[str, list[float]] = {}
        for lp, v in pairs:
            if v is not None:
                by_lane.setdefault(lp, []).append(v)
        lane_subs = [f"{lp} {_xfmt(r6(statistics.median(vs)))}" for lp, vs in by_lane.items() if len(by_lane) > 1 and vs]
        sub_tail = " · ".join(lane_subs) if lane_subs else "worst functional group"
        entries.append({
            "key": f"rel_{comparator}", "tab": "paper", "label": f"Bias-ESS ÷ {comparator}",
            "shape": f"Numenomics ÷ {comparator}", "headline": _xfmt(median), "value": median,
            "wins": wins, "total": len(clean),
            "sub": f"≥1× on {wins}/{len(clean)} · {sub_tail}",
            "criterion": "median Referee v2 Bias-ESS ratio · " + ", ".join(
                dict.fromkeys(t["suite"] for t in targets if comparator in t["rel"])
            ),
        })

    if friends:
        hero_cl = [r for r in friends.get("classical", []) if r.get("method") == CPU_HERO]
        hero_bnn = [r for r in friends.get("bnn_posterior", []) if r.get("method") == CPU_HERO]
        app_cells = hero_cl + hero_bnn
        if app_cells:
            app_ok = sum(
                1
                for c in app_cells
                if all(st == "ok" for st in c.get("seeds", {}).get("status", ()))
                and (c.get("apin") or {}).get("reliability") == "ok"
            )
            app_tot = len(app_cells)
            cl_ratios = [
                r["rel"][CPU_COMPARATOR]["min_ess"]
                for r in hero_cl
                if isinstance((r.get("rel") or {}).get(CPU_COMPARATOR), dict)
                and r["rel"][CPU_COMPARATOR].get("min_ess") is not None
            ]
            cl_med = _xfmt(r6(statistics.median(cl_ratios))) if cl_ratios else "—"
            bnn_ok = sum(
                1
                for c in hero_bnn
                if all(st == "ok" for st in c.get("seeds", {}).get("status", ()))
                and (c.get("apin") or {}).get("reliability") == "ok"
            )
            entries.append({
                "key": "applied", "tab": "paper", "label": "Applied & BNN",
                "shape": f"{app_tot} applied posterior & BNN models",
                "headline": f"{app_ok}/{app_tot}",
                "wins": app_ok, "total": app_tot,
                "sub": f"Classical ÷nutpie {cl_med} · BNN reliable {bnn_ok}/{len(hero_bnn)}",
                "criterion": f"Referee v2 reliable models on {len(hero_cl)} applied & textbook models and {len(hero_bnn)} BNN predictive tasks",
            })

    entries += [{
        "key": "highd", "tab": "highd", "label": "High-D", "shape": "0 targets",
        "headline": "—", "wins": 0, "total": 0, "sub": "not run in this bake-off",
        "criterion": "CONVERGED (ε ≤ tol, R̂ gate) · Bulk/Tail ESS/s",
    }, {
        "key": "atlas", "tab": "atlas", "label": "2D ground truth", "shape": "0 targets",
        "headline": "—", "wins": 0, "total": 0, "sub": "no 2D grid targets in this bake-off",
        "criterion": "median TV ≤ best non-oracle sampler",
    }]
    return entries


def _max_drift(doc: dict[str, Any]) -> float | None:
    return r6(max((float(s["calibration"]["drift"]) for s in doc.get("shards") or []), default=None))


def _hardware(budgets: dict[str, dict[str, Any]], gpu: dict[str, Any] | None) -> str:
    parts = [f"{profile} ({b['threads']} thread{'s' if b['threads'] != 1 else ''} per cell)"
             for profile, b in sorted(budgets.items())]
    smi = [p.strip() for p in str((gpu or {}).get("nvidia_smi") or "").split(",")]
    if len(smi) >= 2 and smi[1].split()[0].isdigit():
        parts.append(f"{smi[0]} ({int(smi[1].split()[0]):,} {smi[1].split()[1]})")
    elif smi[0]:
        parts.append(smi[0])
    return "apin bake-off · " + " · ".join(parts)


def build_release(apin_dir: pathlib.Path, *, require_complete=False) -> dict[str, Any]:
    apin_dir = pathlib.Path(apin_dir)
    targets: list[dict[str, Any]] = []
    methods: list[str] = []
    suites: list[str] = []
    sources: list[dict[str, Any]] = []
    budgets: dict[str, dict[str, Any]] = {}
    cpu_methods: list[str] | None = None
    seen: set[tuple[str, str]] = set()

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

    host_meta: dict[str, Any] = {}
    engine_meta: dict[str, Any] = {"version": REV.lstrip("v")}
    detected_seeds: list[int] = []
    raw_aliases: dict[str, str] = dict(METHOD_ALIASES)

    def record_budget(doc: dict[str, Any], name: str) -> None:
        # The release has one budget per lane, including its applied cases.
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

    for expected_split, name, expected_prof in cpu_file_specs(apin_dir, require_complete=require_complete):
        doc, suite = load_run_dynamic(apin_dir / name, expected_split, expected_prof, require_complete=require_complete)
        detected_seeds.append(doc_seeds(doc))
        for raw_m in doc["methods"]:
            rm = str(raw_m)
            if rm.startswith(("numenomics:", "numenomics_whitebox:", "numenomics_blackbox:")):
                raw_aliases[rm] = _release_method(rm)[0]
        if doc.get("numenomics_git_sha") and not engine_meta.get("numenomics_git_sha"):
            engine_meta["numenomics_git_sha"] = doc["numenomics_git_sha"]
        if doc.get("worker_sha256") and not engine_meta.get("worker_sha256"):
            engine_meta["worker_sha256"] = doc["worker_sha256"]
        for sh in doc.get("shards") or ():
            rt = sh.get("runtime") if isinstance(sh, dict) else None
            if isinstance(rt, dict):
                for rk, hk in (("cpu_model", "cpu_model"), ("physical_cores", "physical_cores"), ("cpu_count", "logical_cpus")):
                    if rt.get(rk) and hk not in host_meta:
                        host_meta[hk] = rt[rk]
        canonical = [m for m, _ in (_release_method(x) for x in doc["methods"])]
        if cpu_methods is not None and canonical != cpu_methods:
            raise ValueError(f"{name}: methods {canonical} differ from the earlier documents {cpu_methods}")
        cpu_methods = canonical
        record_budget(doc, name)
        sources.append({
            "file": name, "suite": suite, "schema": RUN_SCHEMA, "plan_id": doc.get("plan_id"),
            "n_cells": len(doc["cells"]), "max_drift": _max_drift(doc),
        })
        add(cpu_targets(doc, suite, name))

    gpu: dict[str, Any] | None = None
    gpu_protocols: dict[str, Any] = {}
    for suite, name in GPU_FILES:
        doc = _read(apin_dir / name)
        gpu = gpu if gpu is not None else doc.get("gpu")
        for rec in doc.get("runs") or []:
            proto = (rec.get("metrics") or {}).get("protocol")
            if rec.get("method") and isinstance(proto, dict):
                gpu_protocols.setdefault(str(rec["method"]), proto)
        sources.append({
            "file": name, "suite": suite, "schema": GPU_SCHEMA,
            "generated_at": doc.get("generated_at"), "n_runs": len(doc.get("runs") or []),
        })
        target = gpu_target(doc, suite, name)
        if require_complete or any(b.get("package_defaults") for b in budgets.values()):
            for rec in doc["runs"]:
                for case in rec["metrics"]["cases"]:
                    ok, total = map(int, case["ok"].split("/"))
                    if (ok != total or rec.get("status", "ok") != "ok" or case.get("status", "ok") != "ok"
                            or total != doc.get("n_seeds", total)
                            or any(s != "ok" for s in case.get("seeds", {}).get("status", []))):
                        raise ValueError(f"{name}: incomplete GPU evaluation")
        add([target])
    if gpu and gpu.get("nvidia_smi"):
        host_meta["gpu_model"] = str(gpu["nvidia_smi"]).split(",")[0].strip()

    expected_f_split, name = FRIENDS
    friends_doc, friends_suite = load_run_dynamic(apin_dir / name, expected_f_split, require_complete=require_complete)
    record_budget(friends_doc, name)
    friends = friends_block(friends_doc, name)
    sources.append({
        "file": name, "suite": friends_suite, "schema": RUN_SCHEMA, "plan_id": friends_doc.get("plan_id"),
        "n_cells": len(friends_doc["cells"]), "max_drift": _max_drift(friends_doc),
    })

    expected_tb_split, tb_name = TEXTBOOK_FRIENDS
    if (apin_dir / tb_name).is_file():
        tb_doc, tb_suite = load_run_dynamic(apin_dir / tb_name, expected_tb_split, require_complete=require_complete)
        record_budget(tb_doc, tb_name)
        tb_cells = decode_cells(tb_doc, tb_name)
        cross_check(tb_doc, tb_cells, tb_name)
        tb_sizes = iid_sizes_for(int(tb_doc.get("n_draws") or 1000))
        if sorted(tb_doc["case_ids"]) != sorted(TEXTBOOK_MODELS):
            raise ValueError(f"{tb_name}: cases {tb_doc['case_ids']} are not the seven textbook models")
        tb_resolved = [_release_method(m) for m in tb_doc["methods"]]
        for case in tb_doc["case_ids"]:
            built: dict[str, tuple[dict[str, Any], dict[str, Any], float | None]] = {}
            for raw_method, (method, contract) in zip(tb_doc["methods"], tb_resolved):
                agg = tb_doc["per_case"][case][raw_method]
                if all(r["status"] in _NON_APPLICABLE_STATUSES for r in tb_cells[case, raw_method]):
                    continue
                cell, bias = cpu_cell(agg, tb_cells[(case, raw_method)], sizes=tb_sizes)
                if contract is not None:
                    cell["apin"]["access_contract"] = contract
                built[method] = (cell, agg, bias)
            bias_map = {method: raw for method, (_, _, raw) in built.items()}
            for method, (cell, _, _) in built.items():
                row: dict[str, Any] = {"model": case, "method": method, **cell}
                if method == CPU_HERO:
                    rel = rel_block(bias_map, CPU_HERO, CPU_COMPARATOR)
                    if rel:
                        row["rel"] = rel
                friends["classical"].append(row)
            friends["classical_models"].append(case)
        friends["n_classical"] = len(friends["classical_models"])
        sources.append({
            "file": tb_name, "suite": tb_suite, "schema": RUN_SCHEMA, "plan_id": tb_doc.get("plan_id"),
            "n_cells": len(tb_doc["cells"]), "max_drift": _max_drift(tb_doc),
        })

    bnn_split, bnn_name = BNN_STUDY
    if (apin_dir / bnn_name).is_file():
        bnn_doc, bnn_suite = load_run_dynamic(apin_dir / bnn_name, bnn_split, require_complete=require_complete)
        record_budget(bnn_doc, bnn_name)
        posterior, nn = bnn_study_rows(bnn_doc, bnn_name)
        friends["bnn_posterior"] += posterior
        friends["nn_bnn"] += nn
        friends["nn_datasets"] += bnn_doc["case_ids"]
        friends["n_nn"] = len(friends["nn_datasets"])
        sources.append({
            "file": bnn_name, "suite": bnn_suite, "schema": RUN_SCHEMA, "plan_id": bnn_doc.get("plan_id"),
            "n_cells": len(bnn_doc["cells"]), "max_drift": _max_drift(bnn_doc),
        })
    elif require_complete:
        raise ValueError(f"{bnn_name}: missing BNN study")
    if (apin_dir / BNN_PROTOCOL_FILE).is_file():
        friends["bnn_protocol"] = bnn_protocol_block(_read(apin_dir / BNN_PROTOCOL_FILE), BNN_PROTOCOL_FILE)
    elif require_complete:
        raise ValueError(f"{BNN_PROTOCOL_FILE}: missing BNN protocol")

    has_prism_sbi = (apin_dir / PRISM_SBI_FILE).is_file()
    if has_prism_sbi:
        prism_doc = _read(apin_dir / PRISM_SBI_FILE)
        prism_sbi_block(prism_doc, PRISM_SBI_FILE)
        hw = prism_doc.get("hardware") or {}
        if hw.get("ffi_sha256"):
            engine_meta["ffi_sha256"] = hw["ffi_sha256"]

    has_pfn_ppd = (apin_dir / PFN_PPD_FILE).is_file()
    if has_pfn_ppd:
        pfn_doc = _read(apin_dir / PFN_PPD_FILE)
        pfn_ppd_block(pfn_doc, PFN_PPD_FILE)
        penv = pfn_doc.get("environment") or {}
        if penv.get("worker_sha256"):
            engine_meta["pfn_worker_sha256"] = penv["worker_sha256"]
        if penv.get("numenomics_git_sha") and not engine_meta.get("numenomics_git_sha"):
            engine_meta["numenomics_git_sha"] = penv["numenomics_git_sha"]

    release_seeds = max(detected_seeds) if detected_seeds else SEEDS
    present = {m: sum(1 for t in targets if m in t["methods"]) for m in methods}
    rel_summary: dict[str, Any] = {}
    for comparator in dict.fromkeys(k for t in targets for k in t["rel"]):
        values = [t["rel"][comparator]["min_ess"] for t in targets
                  if comparator in t["rel"] and t["rel"][comparator]["min_ess"] is not None]
        rel_summary[comparator] = {"min_ess": {
            "median": r6(statistics.median(values)) if values else None,
            "wins": sum(1 for v in values if v >= 1.0), "n": len(values),
        }}

    cpu_lanes = [p for p in sorted(budgets.keys()) if p.startswith("cpu-")]
    release_n_draws = int(budgets[cpu_lanes[0]].get("n_draws") or 1000) if cpu_lanes else 1000
    badge = f"PC · {'/'.join(cpu_lanes) or 'CPU'} · {host_meta.get('gpu_model', 'GPU').replace('NVIDIA GeForce ', '')}"

    return {
        "schema": SCHEMA,
        "rev": REV,
        "label": LABEL,
        "date": DATE,
        "hardware": _hardware(budgets, gpu),
        "hardware_badge": badge,
        "source_format": SOURCE_FORMAT,
        "summary": build_summary(targets, friends=friends, n_seeds=release_seeds),
        "provenance": {
            "scoring": "apin Referee v2: per-run iid@n and cross-replicate Bias-ESS",
            "iid_sizes": iid_sizes_for(release_n_draws),
            "n_rel": "Capped at the run length. seeds.n_rel is included when a cap applies.",
            "sources": sources,
            "excluded": [],
            "method_canonical": raw_aliases,
            "budget": budgets,
            **({"host": host_meta} if host_meta else {}),
            **({"engine": engine_meta} if engine_meta else {}),
            **({"gpu": gpu} if gpu else {}),
            **({"gpu_protocol": gpu_protocols} if gpu_protocols else {}),
            "dim": "Stan unconstrained dimension for posteriordb, otherwise the _<n>d suffix when present",
            "cell": "observed values plus explicit nulls for unmeasured diagnostics; results.js normalizeRelease() completes "
                    "the counts, medians and remaining schema-3 fields (divs, max_rhat, ess_per_s, "
                    "ess_per_kgrad, mean_err, sd_err, sliced_w1, rhat_ok, div_free)",
            "evals": "apin.run.v1 stores 0 when evaluations were not recorded; the release stores null",
        },
        "atlas": ATLAS_STUB,
        "highd": HIGHD_STUB,
        "friends": friends,
        **({"prism_sbi_file": PRISM_SBI_OUT_NAME} if has_prism_sbi else {}),
        **({"pfn_ppd_file": PFN_PPD_OUT_NAME} if has_pfn_ppd else {}),
        **({"cascade_versions_file": CASCADE_VERSIONS_OUT_NAME} if (apin_dir / CASCADE_VERSIONS_FILE).is_file() else {}),
        "paper_evals": {
            "present": present,
            "rel_summary": rel_summary,
            "n_targets": len(targets),
            "n_paper": sum(1 for t in targets if not t["locked_ood"]),
            "n_ood_targets": sum(1 for t in targets if t["locked_ood"]),
            "n_seeds": release_seeds,
            "suites": suites,
            "suite_counts": {s: sum(1 for t in targets if t["suite"] == s) for s in suites},
            "methods": methods,
            "targets": targets,
        },
    }


def build_prism_sbi(apin_dir: pathlib.Path) -> dict[str, Any] | None:
    prism_path = pathlib.Path(apin_dir) / PRISM_SBI_FILE
    if not prism_path.is_file():
        return None
    return prism_sbi_block(_read(prism_path), PRISM_SBI_FILE)


def build_pfn_ppd(apin_dir: pathlib.Path) -> dict[str, Any] | None:
    pfn_path = pathlib.Path(apin_dir) / PFN_PPD_FILE
    if not pfn_path.is_file():
        return None
    return pfn_ppd_block(_read(pfn_path), PFN_PPD_FILE)


def _method_cell_from_release(m: dict[str, Any] | None, *, n_seeds: int) -> dict[str, Any] | None:
    if not isinstance(m, dict):
        return None
    apin = m.get("apin") or {}
    seeds = m.get("seeds") or {}
    statuses = list(seeds.get("status") or [])
    ok_seeds = sum(1 for st in statuses if st == "ok")
    total_seeds = len(statuses) or n_seeds
    rhats = [float(v) for v in (seeds.get("max_rhat") or []) if isinstance(v, (int, float)) and math.isfinite(float(v))]
    divs_list = [float(v) for v in (seeds.get("divs") or []) if isinstance(v, (int, float)) and math.isfinite(float(v))]
    seed_clean = seeds.get("diag_clean")
    if isinstance(seed_clean, list) and seed_clean:
        diag_clean = sum(1 for x in seed_clean if x is True)
    else:
        raw_rhats = list(seeds.get("max_rhat") or [])
        raw_divs = list(seeds.get("divs") or [])
        diag_clean = 0
        for i, st in enumerate(statuses):
            if st != "ok":
                continue
            rh = raw_rhats[i] if i < len(raw_rhats) else None
            dv = raw_divs[i] if i < len(raw_divs) else None
            if (rh is None or rh <= 1.05) and (dv is None or dv == 0):
                diag_clean += 1
    bess = apin.get("bias_ess") if apin.get("bias_ess") is not None else m.get("min_ess")
    dbess = apin.get("debiased_bias_ess")
    wall = m.get("time_s") if isinstance(m.get("time_s"), (int, float)) else apin.get("wall_s")
    evals = m.get("evals") if isinstance(m.get("evals"), (int, float)) else apin.get("evals")
    bess_per_s = r6(bess / wall) if (isinstance(bess, (int, float)) and isinstance(wall, (int, float)) and wall > 0) else None
    bess_per_1k = r6(bess * 1000.0 / evals) if (isinstance(bess, (int, float)) and isinstance(evals, (int, float)) and evals > 0) else None
    rel = apin.get("reliability")
    if ok_seeds == 0:
        status = next((st for st in statuses if st != "ok"), "crash")
    elif rel == "flagged":
        status = "flagged"
    elif rel == "silent_fail" or (isinstance(bess, (int, float)) and bess <= 2.0):
        status = "silent_fail"
    else:
        status = "ok"
    max_rhat = m.get("max_rhat") if isinstance(m.get("max_rhat"), (int, float)) else (statistics.median(rhats) if rhats else None)
    divs = m.get("divs") if isinstance(m.get("divs"), (int, float)) else (statistics.median(divs_list) if divs_list else None)
    return {
        "status": status,
        "reliability": rel,
        "ok_seeds": ok_seeds,
        "n_seeds": total_seeds,
        "diag_clean": diag_clean,
        "bias_ess": r6(bess) if isinstance(bess, (int, float)) else None,
        "debiased_bias_ess": r6(dbess) if isinstance(dbess, (int, float)) else None,
        "bias_ess_per_s": bess_per_s,
        "bias_ess_per_1k_evals": bess_per_1k,
        "wall_s": r6(wall) if isinstance(wall, (int, float)) else None,
        "evals": int(round(evals)) if isinstance(evals, (int, float)) and evals > 0 else None,
        "max_rhat": r6(max_rhat) if isinstance(max_rhat, (int, float)) else None,
        "divs": int(round(divs)) if isinstance(divs, (int, float)) else None,
        "kernel": apin.get("routing_kernel"),
        "seed_bias_ess": [r6(v) if isinstance(v, (int, float)) else None for v in (seeds.get("bias_ess") or [])],
        "seed_status": statuses,
    }


def _summarize_version(version_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    complete_ok = 0
    complete_total = 0
    diag_clean_ok = 0
    diag_clean_total = 0
    bess_vals: list[float] = []
    wall_vals: list[float] = []
    eval_vals: list[float] = []
    ratios_all: list[float] = []
    ratios_cpu1: list[float] = []
    ratios_cpu4: list[float] = []
    applied_reliable = 0
    applied_total = 0

    for r in rows:
        cell = r["versions"].get(version_id)
        if not cell:
            continue
        complete_ok += int(cell.get("ok_seeds") or 0)
        complete_total += int(cell.get("n_seeds") or 0)
        diag_clean_ok += int(cell.get("diag_clean") or 0)
        diag_clean_total += int(cell.get("n_seeds") or 0)
        bess = cell.get("bias_ess")
        has_bess = int(cell.get("ok_seeds") or 0) > 0 and isinstance(bess, (int, float)) and bess > 0
        if has_bess:
            bess_vals.append(float(bess))
        if isinstance(cell.get("wall_s"), (int, float)) and cell["wall_s"] > 0:
            wall_vals.append(float(cell["wall_s"]))
        if isinstance(cell.get("evals"), (int, float)) and cell["evals"] > 0:
            eval_vals.append(float(cell["evals"]))
        if r["suite"] == 1:
            applied_total += 1
            if cell.get("status") == "ok" and cell.get("ok_seeds") == cell.get("n_seeds") and cell.get("reliability") not in ("flagged", "silent_fail", "abstain", "timeout", "crash"):
                applied_reliable += 1
        elif r["suite"] == 0:
            nut = r.get("nutpie") or {}
            nb = nut.get("bias_ess")
            if isinstance(nb, (int, float)) and nb > 0:
                ratio = (float(bess) / float(nb)) if has_bess else 0.0
                ratios_all.append(ratio)
                if r["lane"] == "cpu-1":
                    ratios_cpu1.append(ratio)
                else:
                    ratios_cpu4.append(ratio)

    return {
        "complete_ok": complete_ok,
        "complete_total": complete_total,
        "diag_clean_ok": diag_clean_ok,
        "diag_clean_total": diag_clean_total,
        "median_bias_ess": r6(statistics.median(bess_vals)) if bess_vals else None,
        "rel_nutpie": r6(statistics.median(ratios_all)) if ratios_all else None,
        "rel_nutpie_wins": sum(1 for v in ratios_all if v >= 1.0),
        "rel_nutpie_total": len(ratios_all),
        "cpu1_rel_nutpie": r6(statistics.median(ratios_cpu1)) if ratios_cpu1 else None,
        "cpu4_rel_nutpie": r6(statistics.median(ratios_cpu4)) if ratios_cpu4 else None,
        "applied_reliable": applied_reliable,
        "applied_total": applied_total,
        "median_wall_s": r6(statistics.median(wall_vals)) if wall_vals else None,
        "median_evals": int(round(statistics.median(eval_vals))) if eval_vals else None,
    }


def build_cascade_versions(apin_dir: pathlib.Path, release_payload: dict[str, Any]) -> dict[str, Any] | None:
    hist_path = pathlib.Path(apin_dir) / CASCADE_VERSIONS_FILE
    if not hist_path.is_file():
        return None
    hist = _read(hist_path)
    n_seeds = int(release_payload.get("paper_evals", {}).get("n_seeds") or 8)
    n_draws = int(release_payload.get("provenance", {}).get("iid_sizes", {}).get("Precision") or 1000)
    latest_sha = str((release_payload.get("provenance", {}).get("engine") or {}).get("numenomics_git_sha") or "")[:7]

    # Index historical cells by (lane, split, target).
    hist_cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in hist.get("targets", []):
        hist_cells[(entry["lane"], entry["split"], entry["target"])] = entry.get("versions") or {}

    rows: list[dict[str, Any]] = []
    # 1. Diagnostic spine + posteriordb (cpu-1 and cpu-4)
    for t in release_payload.get("paper_evals", {}).get("targets", []):
        suite_str = str(t.get("suite") or "")
        if not suite_str.startswith("cpu-"):
            continue
        lane, split = suite_str.split("/", 1)
        target = t["target"]
        methods = t.get("methods") or {}
        versions_map = dict(hist_cells.get((lane, split, target), {}))
        latest_cell = _method_cell_from_release(methods.get(CPU_HERO), n_seeds=n_seeds)
        if latest_cell is not None:
            versions_map[REV] = latest_cell
        rows.append({
            "suite": 0,
            "lane": lane,
            "split": split,
            "target": target,
            "dim": t.get("dim"),
            "nutpie": _method_cell_from_release(methods.get(CPU_COMPARATOR), n_seeds=n_seeds),
            "versions": versions_map,
        })

    # 2. Applied & BNN (friends: classical + bnn_posterior flat rows)
    friends = release_payload.get("friends") or {}
    f_src = next((s for s in (release_payload.get("provenance") or {}).get("sources", []) if s.get("file") == FRIENDS[1]), None)
    f_lane = str(f_src["suite"]).split("/", 1)[0] if (f_src and "/" in str(f_src.get("suite", ""))) else "cpu-4"
    friends_by_model: dict[str, dict[str, Any]] = {}
    for section_key in ("classical", "bnn_posterior"):
        for rec in friends.get(section_key) or []:
            friends_by_model.setdefault(rec["model"], {})[rec["method"]] = rec
    friends_dims = FRIENDS_DIMS
    ordered_friends = list(friends.get("classical_models") or CLASSICAL_FRIENDS) + list(friends.get("nn_datasets") or BNN_FRIENDS)
    for target in ordered_friends:
        split = "bnn" if target in BNN_FRIENDS or target in BNN_DIMS else "classical"
        methods = friends_by_model.get(target) or {}
        versions_map = dict(
            hist_cells.get((f_lane, "applied", target))
            or hist_cells.get((f_lane, "applied_v06", target))
            or {}
        )
        latest_cell = _method_cell_from_release(methods.get(CPU_HERO), n_seeds=n_seeds)
        if latest_cell is not None:
            versions_map[REV] = latest_cell
        rows.append({
            "suite": 1,
            "lane": f_lane,
            "split": split,
            "target": target,
            "dim": friends_dims.get(target),
            "nutpie": _method_cell_from_release(methods.get(CPU_COMPARATOR), n_seeds=n_seeds),
            "versions": versions_map,
        })

    versions_meta = list(hist.get("versions", []))
    versions_meta.append({
        "id": REV,
        "label": REV,
        "git_sha": latest_sha,
        "budget_note": "Uncapped defaults (max_evals = 0)",
    })
    for vm in versions_meta:
        vm["summary"] = _summarize_version(vm["id"], rows)

    return {
        "schema": 1,
        "latest": REV,
        "comparator": CPU_COMPARATOR,
        "n_seeds": n_seeds,
        "n_draws": n_draws,
        "versions": versions_meta,
        "targets": rows,
    }


def serialize(payload: dict[str, Any], max_bytes: int = MAX_BYTES, label: str = f"{REV}.json") -> bytes:
    """Canonical bytes of a release: compact, UTF-8, no NaN or Infinity, under budget."""
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    data = (text + "\n").encode("utf-8")
    if len(data) >= max_bytes:
        raise ValueError(f"{label} is {len(data):,} bytes; it must stay below {max_bytes:,}")
    return data


def manifest_bytes(release_payload: dict[str, Any], releases_dir: pathlib.Path) -> bytes:
    """releases.json with this release as the default and every other one archived."""
    manifest = _read(RELEASES_MANIFEST)
    manifest["default_rev"] = release_payload["rev"]
    manifest.pop("baseline_rev", None)
    entry = {key: release_payload[key] for key in ("rev", "label", "date")}
    entry |= {"archived": False} | {key: release_payload[key] for key in ("hardware_badge", "summary")}
    existing = [
        r for r in manifest.get("releases", [])
        if r.get("rev") != release_payload["rev"] and (releases_dir / f"{r.get('rev')}.json").is_file()
    ]
    for r in existing:
        r["archived"] = True
    manifest["releases"] = [entry, *existing]
    return (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the apin evaluation suite as release {REV}.")
    parser.add_argument("--apin-dir", type=pathlib.Path, default=DEFAULT_APIN_DIR,
                        help=f"directory holding the evaluation documents (default: {DEFAULT_APIN_DIR})")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                        help=f"release file to write (default: {DEFAULT_OUT})")
    parser.add_argument("--sbi-out", type=pathlib.Path, default=None,
                        help=f"companion Prism SBI file (default: <out.parent>/{PRISM_SBI_OUT_NAME})")
    parser.add_argument("--pfn-out", type=pathlib.Path, default=None,
                        help=f"companion PFN PPD file (default: <out.parent>/{PFN_PPD_OUT_NAME})")
    parser.add_argument("--versions-out", type=pathlib.Path, default=None,
                        help=f"companion Cascade versions file (default: <out.parent>/{CASCADE_VERSIONS_OUT_NAME})")
    parser.add_argument("--update-manifest", action="store_true",
                        help="update eval/web/data/releases.json with this release as default_rev")
    parser.add_argument("--require-complete", action="store_true", help="reject runtime failures and missing seeds")
    parser.add_argument("--check", action="store_true",
                        help="build in memory and require --out to match byte for byte; write nothing")
    args = parser.parse_args(argv)
    if not args.apin_dir.is_dir():
        parser.error(f"--apin-dir {args.apin_dir} is not a directory")
    sbi_out = args.sbi_out or (args.out.parent / PRISM_SBI_OUT_NAME)
    pfn_out = args.pfn_out or (args.out.parent / PFN_PPD_OUT_NAME)
    versions_out = args.versions_out or (args.out.parent / CASCADE_VERSIONS_OUT_NAME)
    try:
        release_payload = build_release(args.apin_dir, require_complete=args.require_complete)
        data = serialize(release_payload)
        sbi_payload = build_prism_sbi(args.apin_dir)
        sbi_data = (
            serialize(sbi_payload, max_bytes=MAX_SBI_BYTES, label=PRISM_SBI_OUT_NAME)
            if sbi_payload is not None
            else None
        )
        pfn_payload = build_pfn_ppd(args.apin_dir)
        pfn_data = (
            serialize(pfn_payload, max_bytes=MAX_PFN_BYTES, label=PFN_PPD_OUT_NAME)
            if pfn_payload is not None
            else None
        )
        versions_payload = build_cascade_versions(args.apin_dir, release_payload)
        versions_data = (
            serialize(versions_payload, max_bytes=MAX_CASCADE_VERSIONS_BYTES, label=CASCADE_VERSIONS_OUT_NAME)
            if versions_payload is not None
            else None
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"{REV}: export failed: {exc}", file=sys.stderr)
        return 1
    size = f"{len(data):,} bytes < {MAX_BYTES:,}"
    files = {path: raw for path, raw in ((args.out, data), (sbi_out, sbi_data), (pfn_out, pfn_data), (versions_out, versions_data))
             if raw is not None}
    if args.check:
        try:
            model_sources.require_no_leaks(files)
        except (OSError, ValueError) as exc:
            print(f"{REV}: {exc}", file=sys.stderr)
            return 1
        if not args.out.is_file():
            print(f"{REV}: {args.out} is missing; run without --check to write it", file=sys.stderr)
            return 1
        current = args.out.read_bytes()
        if current != data:
            print(f"{REV}: {args.out} does not match the export "
                  f"(on disk {len(current):,} bytes, rebuilt {len(data):,} bytes)", file=sys.stderr)
            return 1
        if sbi_data is not None:
            if not sbi_out.is_file() or sbi_out.read_bytes() != sbi_data:
                print(f"{REV}: {sbi_out} does not match the companion SBI export", file=sys.stderr)
                return 1
        if pfn_data is not None:
            if not pfn_out.is_file() or pfn_out.read_bytes() != pfn_data:
                print(f"{REV}: {pfn_out} does not match the companion PFN export", file=sys.stderr)
                return 1
        if versions_data is not None:
            if not versions_out.is_file() or versions_out.read_bytes() != versions_data:
                print(f"{REV}: {versions_out} does not match the companion Cascade versions export", file=sys.stderr)
                return 1
        print(f"OK {args.out} matches the export ({size})")
        return 0
    if args.update_manifest and RELEASES_MANIFEST.is_file():
        files[RELEASES_MANIFEST] = manifest_bytes(release_payload, args.out.parent)
    try:
        model_sources.publish(files)
    except (OSError, ValueError) as exc:
        print(f"{REV}: nothing published: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out} ({size}) from {args.apin_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
