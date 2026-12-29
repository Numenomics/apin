#!/usr/bin/env python3
"""Project the canonical Evaluation Suite artifacts onto the three APIN challenge arenas."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import shutil
import statistics
from typing import Any

import numpy as np

from apin_eval.eval_orchestrator import resolve_split_cases
from apin_eval.open_ended import suite_cell_open_score, wilson_ci
from apin_eval.panels import FRONTIER_BOARD_SPECS, FRONTIER_CASE_NICHES
from apin_eval.referee_v2 import _contrast_interval
from eval.scripts.export_v05_apin_release import FRIENDS, GPU_FILES, PFN_PPD_FILE, PRISM_SBI_FILE, cpu_file_specs, load_run_dynamic
from eval.scripts.export_v08_apin_release import V08_CPU_FILES, V08_HOLDOUT_SPLITS, load_v08_run

ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = ROOT / "flywheel" / "baselines"
DEFAULT_OUT = ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"
RELEASE_ID = "v3-arena-v1"
# Cascade engine commit -> (release, date its cells were published). Artifacts carry the
# commit; their `cascade_version` diagnostic lags patch releases (v0.6.2 workers report 0.6.0).
CASCADE_RELEASES = {
    "bcc1771": ("v0.8.0", "2026-12-29T00:00:00Z"),
    "58d46c2": ("v0.7.2", "2026-12-23T20:00:00Z"),
    "7180f2f": ("v0.7.1", "2026-12-23T10:00:00Z"),
    "94a5807": ("v0.7.0", "2026-12-22T13:00:00Z"),
    "4dfd93a": ("v0.6.2", "2026-12-21T21:55:19Z"),
    "65c0e91": ("v0.6.0", "2026-12-21T21:55:19Z"),
    "9b07f01": ("v0.5.2", "2026-12-15T11:51:31Z"),
}
SNAPSHOT_DATE = CASCADE_RELEASES["bcc1771"][1]
# External CPU packages were not re-run for v0.6.2; the PFN report has no date of its own.
CPU_BASELINE_DATE = "2026-12-17T09:37:05Z"
PFN_REPORT_DATE = "2026-12-15T04:50:20Z"
MAX_BASELINE_BYTES = 900_000
PUBLIC_SOURCES_DIR = ROOT / "flywheel" / "public" / "sources"
METHOD_SOURCE_FILES: dict[str, tuple[str, str]] = {
    "cascade_sota_rs": ("examples/frontier_seeds/cascade_sota.rs", "cascade_sota.rs"),
    "hessian_cascade_rs": ("examples/frontier_seeds/hessian_cascade.rs", "hessian_cascade.rs"),
    "whitened_mala_hmc_slice": ("examples/frontier_seeds/whitened_mala_hmc_slice.py", "whitened_mala_hmc_slice.py"),
    "shrunk_precond_hmc": ("examples/frontier_seeds/shrunk_precond_hmc.py", "shrunk_precond_hmc.py"),
    "hybrid_laplace_hmc_is": ("examples/frontier_seeds/hybrid_laplace_hmc_is.py", "hybrid_laplace_hmc_is.py"),
    "single_chain_hmc_rs": ("examples/starter_sampler.rs", "single_chain_hmc.rs"),
    "starter_mala_jumps": ("examples/starter_sampler.py", "starter_mala_jumps.py"),
    "multistart_precond_hmc": ("examples/frontier_seeds/multistart_precond_hmc.py", "multistart_precond_hmc.py"),
    "tempered_smc_hmc": ("examples/frontier_seeds/tempered_smc_hmc.py", "tempered_smc_hmc.py"),
    "laplace_t_is": ("examples/frontier_seeds/laplace_t_is.py", "laplace_t_is.py"),
    "nutpie_nuts": ("examples/frontier_seeds/nutpie_nuts.py", "nutpie_nuts.py"),
}

CASE_TO_SUITE = {b.case_ids[0]: b.suite for b in FRONTIER_BOARD_SPECS.values() if not b.is_generalist}
ARENAS = ["posterior", "sbi", "amortized"]
OTHER_REPORTS = [FRIENDS[1], *(name for _, name in GPU_FILES), PRISM_SBI_FILE, PFN_PPD_FILE]
RUNG_ORDER = ("none", "Exploratory", "Intermediate", "Standard", "Precision")
PHASES = ("compile_s", "jit_s", "warmup_s", "sampling_s", "sample_s", "total_s")
EVALUATION_URL = "https://eval.numenomics.com/"


def _detect_access_contract(
    raw_m: str,
    cell: dict[str, Any] | None = None,
    *,
    profile: str = "cpu-1",
) -> str:
    """Resolve `whitebox` vs `blackbox` without mislabeling white-box CPU runs."""
    if profile == "gpu-T4":
        return "whitebox"
    base = raw_m.split(":", 1)[0]
    if base == "numenomics_whitebox":
        return "whitebox"
    if base == "numenomics_blackbox":
        return "blackbox"
    if isinstance(cell, dict):
        direct = cell.get("access_contract")
        if direct in ("whitebox", "blackbox"):
            return str(direct)
        diag = cell.get("diagnostics") or {}
        if isinstance(diag, dict):
            d_ac = diag.get("access_contract")
            if d_ac in ("whitebox", "blackbox"):
                return str(d_ac)
            if isinstance(diag.get("whitebox_active"), bool):
                return "whitebox" if diag["whitebox_active"] else "blackbox"
    return "blackbox"


def cascade_release(git_sha: str | None) -> tuple[str, str] | None:
    """Return `(version, date)` for a known Cascade engine commit."""
    return CASCADE_RELEASES.get((git_sha or "")[:7])


def _cascade_version_line(
    doc: dict | None = None,
    cell: dict[str, Any] | None = None,
) -> str | None:
    """Detect the declared Cascade minor line (`v0.8`, `v0.7`, `v0.6`) from diagnostics/arm/split."""
    diag = (cell or {}).get("diagnostics") if isinstance(cell, dict) else None
    cv = str((diag or {}).get("cascade_version") or (doc or {}).get("cascade_version") or "").lower()
    arm = str((doc or {}).get("cascade_arm") or "").lower()
    split = str((doc or {}).get("split") or "")
    if cv.startswith(("0.8", "v0.8", "cascade_v08")) or arm in ("v08", "v0.8", "cascade_v08"):
        return "v0.8"
    if cv.startswith(("0.7", "v0.7", "cascade_v07")) or arm in ("v07", "v0.7", "cascade_v07"):
        return "v0.7"
    if cv.startswith(("0.6", "v0.6", "cascade_v06")) or arm in ("v06", "v0.6", "cascade_v06") or split == "applied_v06":
        return "v0.6"
    return None


def _cascade_slug(line: str, git_sha: str | None, contract: str) -> str:
    """`numenomics_cascade_v062_whitebox`, or the bare minor line (e.g. `v0.7`) for an unknown commit."""
    release = cascade_release(git_sha)
    version = release[0] if release and release[0].startswith(f"{line}.") else line
    return f"numenomics_cascade_{version.replace('.', '')}_{contract}"


def _cascade_v06_slug(git_sha: str | None, contract: str) -> str:
    """`numenomics_cascade_v062_whitebox`, or the bare v0.6 line for an unknown commit."""
    return _cascade_slug("v0.6", git_sha, contract)


def method_label(method: str, git_sha: str | None = None) -> str:
    """Human-readable Cascade name. Mirrors `methodLabel` in public/assets/site.js."""
    match = re.fullmatch(r"numenomics_cascade_v(\d)(\d)(\d?)_(white|black)box", method)
    if match:
        version = ".".join(part for part in match.group(1, 2, 3) if part)
        return f"Cascade v{version} ({match[4]}-box)"
    release = cascade_release(git_sha)
    if method == "numenomics_gpu_t4" and release:
        return f"Cascade {release[0]} (GPU)"
    return method


def canonical_method(
    raw_m: str,
    git_sha: str | None = None,
    doc: dict | None = None,
    *,
    cell: dict[str, Any] | None = None,
) -> str:
    base = raw_m.split(":", 1)[0]
    sha = git_sha or (doc or {}).get("numenomics_git_sha") or ""
    line = _cascade_version_line(doc, cell)
    if base in ("numenomics_whitebox", "numenomics_blackbox"):
        return _cascade_slug(line or "v0.6", sha, base.removeprefix("numenomics_"))
    if base == "numenomics":
        if line is not None:
            contract = _detect_access_contract(raw_m, cell)
            return _cascade_slug(line, sha, contract)
        return "numenomics_sota_v050" if sha.startswith("cc4df62") else "numenomics_cascade_v052"
    return raw_m


def _normalize_run(raw: dict[str, Any]) -> dict[str, Any]:
    arena, profile, suite, method = (raw[k] for k in ("arena", "hardware_profile", "suite", "method"))
    state = raw.get("state", "verified")
    default_contract = "whitebox" if str(method).endswith("_whitebox") else "blackbox"
    return {
        "output_contract": "distribution", "access_contract": default_contract, "workload": "single",
        "role": "baseline", "author": "apin-colab-suite", "state": state, "provenance": state,
        "source": "baseline_snapshot", "created_at": SNAPSHOT_DATE, **raw,
        "id": f"snap:{arena}:{profile}:{suite}:{method}",
    }


def _values(rows, key):
    return [v for r in rows if isinstance(v := r.get(key), (int, float)) and math.isfinite(v)]


def _summary(rows, key, fn=statistics.median):
    values = _values(rows, key)
    return fn(values) if values else None


def _cpu_case(cid, cell, split, source):
    bias = cell.get("bias_ess") or {}
    if not isinstance(bias, dict):
        bias = {"bias_ess": bias}
    counts = cell.get("rungs", {})
    n = sum(counts.values())
    result = {
        "case_id": cid, "source_file": source, "split": split, "status": cell["status"],
        "open_score": cell["open_score"] if cell.get("open_score") is not None else suite_cell_open_score(cell),
        "score_basis": "measured" if cell.get("open_score") is not None else "aggregate RMSE projection",
        "bias_ess": bias.get("bias_ess"),
        "debiased_bias_ess": bias.get("debiased_bias_ess", cell.get("debiased_bias_ess")),
        "wall_s": cell.get("median_wall_s"), "evals": cell.get("median_evals"),
        "rhat": cell.get("median_max_rhat"), "divergences": cell.get("median_divs"),
        "paired_risk_vs_numenomics": cell.get("paired_risk_vs_numenomics"),
        "predictive_summary": cell.get("predictive_summary"),
        **{key: bias.get(key) for key in ("mean_std_risk", "worst_bias_share", "debiased_worst_risk",
                                         "debiased_worst_risk_se")},
        **{key: cell.get("median_" + key) for key in PHASES},
    }
    for rung in ("Standard", "Precision"):
        passed = sum(counts.get(k, 0) for k in RUNG_ORDER[RUNG_ORDER.index(rung):])
        key = "s_" + rung.lower()
        result[key] = passed / n if n else None
        if n:
            result[key + "_wilson95"] = wilson_ci(passed, n)
    flags = [x for x in cell.get("seed_diag_clean", []) if isinstance(x, bool)]
    if not flags and isinstance(cell.get("diag_clean"), bool):
        result["diag_clean"] = cell["diag_clean"]
    if flags:
        result.update(diag_clean=statistics.mean(flags), diag_clean_wilson95=wilson_ci(sum(flags), len(flags)))
    return {k: v for k, v in result.items() if v is not None}


def _gpu_case(row, run, split, source):
    # GPU cases have their own identities. Never substitute a similar CPU target.
    case = dict(row, case_id=row["case"], source_file=source, split=split,
                rhat=row.get("max_split_rhat"), s_standard=run.get("s_standard"),
                s_precision=run.get("s_precision"))
    case.pop("case")
    seeds = row.get("seeds", {})
    flags = [x for x in seeds.get("diag_clean", []) if isinstance(x, bool)]
    if flags:
        case.update(diag_clean=statistics.mean(flags), diag_clean_wilson95=wilson_ci(sum(flags), len(flags)))
    rungs = seeds.get("rung", [])
    if rungs:
        for rung in ("Standard", "Precision"):
            passed = sum(r in RUNG_ORDER[RUNG_ORDER.index(rung):] for r in rungs)
            key = "s_" + rung.lower()
            case[key] = passed / len(rungs)
            case[key + "_wilson95"] = wilson_ci(passed, len(rungs))
    score = row.get("open_score")
    if score is None and len(run["metrics"]["cases"]) == 1:
        score = run.get("open_ended_score")
    if score is None:
        st = row.get("status", "ok")
        score = suite_cell_open_score({**row, "median_wall_s": row.get("wall_s"),
                                       "status": {"ok": int(st == "ok")}})
    case["open_score"] = score if row.get("status", "ok") == "ok" else -8.0
    return case


def _posterior():
    groups = defaultdict(dict)
    dates = {}
    shas = {}
    devices = {}

    def add(profile, method, case, doc, *, suites=None):
        cid = case["case_id"]
        source = case["source_file"]
        cascade = method.startswith("numenomics")
        sha = doc.get("numenomics_git_sha") if cascade else None
        release = cascade_release(sha)
        dates[source, method] = doc.get("generated_at") or (release[1] if release else CPU_BASELINE_DATE)
        if cascade and shas.setdefault((profile, method), sha) != sha:
            raise ValueError(f"{profile}/{method} mixes engine commits")
        if profile == "gpu-T4":
            devices[source] = doc["gpu"]["nvidia_smi"].split(",")[0]
        if suites is None:
            suites = ["frontier", "frontier_" + case["split"]]
            if cid in CASE_TO_SUITE:
                suites.append(CASE_TO_SUITE[cid])
        for suite in suites:
            rows = groups[profile, suite, method]
            if cid in rows:
                raise ValueError(f"duplicate {profile}/{suite}/{method}/{cid}")
            rows[cid] = case

    for split, source, lane in (*cpu_file_specs(COLAB_DIR), (*FRIENDS, None)):
        doc, _ = load_run_dynamic(COLAB_DIR / source, split, lane)
        profile = "cpu-1" if doc["hardware_profile"] == "cpu-1" else "cpu-N"
        expected, _ = resolve_split_cases((), split)
        if set(doc["per_case"]) != set(expected):
            raise ValueError(f"{source}: target set differs from the {split} split")
        for cid, methods in doc["per_case"].items():
            for raw, cell in methods.items():
                if cell["status"].get("unavailable") == cell["n"]:
                    continue
                method = canonical_method(raw, doc.get("numenomics_git_sha"), doc, cell=cell)
                case_doc = _cpu_case(cid, cell, split, source)
                if raw.startswith(("numenomics_whitebox", "numenomics_blackbox")) or cell.get("access_contract"):
                    case_doc["access_contract"] = _detect_access_contract(raw, cell, profile=profile)
                add(profile, method, case_doc, doc)
    for split, source in V08_CPU_FILES:
        doc, _ = load_v08_run(COLAB_DIR / source, split)
        profile = "cpu-1" if doc["hardware_profile"] == "cpu-1" else "cpu-N"
        expected, _ = resolve_split_cases((), split)
        if set(doc["per_case"]) != set(expected):
            raise ValueError(f"{source}: target set differs from the {split} split")
        for cid, methods in doc["per_case"].items():
            for raw, cell in methods.items():
                status_counts = cell["status"]
                if status_counts.get("unavailable") == cell["n"] or status_counts.get("unsupported") == cell["n"]:
                    continue
                method = canonical_method(raw, doc.get("numenomics_git_sha"), doc, cell=cell)
                case_doc = _cpu_case(cid, cell, split, source)
                if raw.startswith(("numenomics_whitebox", "numenomics_blackbox")) or cell.get("access_contract"):
                    case_doc["access_contract"] = _detect_access_contract(raw, cell, profile=profile)
                v08_suites = ["frontier_v08", "frontier_" + split]
                if method.startswith("numenomics_cascade_v080_") and cid in CASE_TO_SUITE:
                    v08_suites.append(CASE_TO_SUITE[cid])
                add(profile, method, case_doc, doc, suites=v08_suites)
    for view, source in GPU_FILES:
        doc = json.loads((COLAB_DIR / source).read_text())
        for run in doc["runs"]:
            if run["arena"] != "posterior":
                continue
            for row in run["metrics"]["cases"]:
                add("gpu-T4", run["method"], _gpu_case(row, run, view.split("/")[1], source), doc)

    expected_cases = defaultdict(int)
    for (profile, suite, _), cells in groups.items():
        expected_cases[profile, suite] = max(expected_cases[profile, suite], len(cells))

    for (profile, suite, method), cells in groups.items():
        if len(cells) < expected_cases[profile, suite]:
            # Require complete target denominators on multi-target boards so methods
            # unavailable on a subset (e.g. JAX on posteriordb or CmdStan on BNNs)
            # are never ranked on a smaller subset against full-panel methods.
            continue
        rows = list(cells.values())
        score = statistics.mean(c["open_score"] for c in rows)
        niches = defaultdict(list)
        for cid, case in cells.items():
            categories = ("gpu_cold_lockstep",) if profile == "gpu-T4" else FRONTIER_CASE_NICHES.get(cid, ())
            for niche in categories:
                niches[niche].append(case["open_score"])
        comparator = "blackjax_nuts_t4" if profile == "gpu-T4" else "nutpie"
        base = groups.get((profile, suite, comparator), {})
        paired = {}
        if method != comparator and base:
            diffs = [c["open_score"] - base[cid]["open_score"] for cid, c in cells.items() if cid in base]
            if diffs:
                paired[comparator] = _contrast_interval(np.array(diffs))
        debiased = _values(rows, "debiased_bias_ess")
        geo = statistics.geometric_mean(debiased) if debiased and min(debiased) > 0 else None
        metrics = {
            "n_cases": len(rows), "open_score": score, "mean_open_score": score,
            "debiased_bias_ess": geo, "debiased_bias_ess_median": _summary(rows, "debiased_bias_ess"),
            "bias_ess": _summary(rows, "bias_ess"), "paired_contrasts": paired,
            "discrepancy_summary": {
                "worst_open_score": min(c["open_score"] for c in rows),
                "median_open_score": statistics.median(c["open_score"] for c in rows),
                "n_debiased": len(debiased),
            },
            **{k: _summary(rows, k) for k in ("rhat", "divergences", "diag_clean", *PHASES)},
            "cases": rows,
        }
        if suite == "frontier" and profile != "gpu-T4":
            metrics["open_ended"] = {}
            for label, splits in (("public", ("dev", "applied", "posteriordb")), ("holdout", ("val", "holdout", "posteriordb_holdout"))):
                metrics["open_ended"][label + "_open_score"] = _summary(
                    [c for c in rows if c["split"] in splits], "open_score", statistics.mean
                )
        elif suite == "frontier_v08" and profile != "gpu-T4":
            metrics["open_ended"] = {
                "public_open_score": _summary(
                    [c for c in rows if c["split"] not in V08_HOLDOUT_SPLITS], "open_score", statistics.mean
                ),
                "holdout_open_score": _summary(
                    [c for c in rows if c["split"] in V08_HOLDOUT_SPLITS], "open_score", statistics.mean
                ),
            }
        if profile == "gpu-T4":
            metrics["hardware_device"] = ", ".join(sorted({devices[c["source_file"]] for c in rows}))
        case_contracts = {c["access_contract"] for c in rows if c.get("access_contract") in ("whitebox", "blackbox")}
        if profile == "gpu-T4" or method.endswith("_whitebox"):
            resolved_contract = "whitebox"
        elif method.endswith("_blackbox"):
            resolved_contract = "blackbox"
        elif case_contracts == {"whitebox"}:
            resolved_contract = "whitebox"
        else:
            resolved_contract = "blackbox"
        sha = shas.get((profile, method))
        label = method_label(method, sha)
        built = f", engine commit {sha[:7]}" if sha else ""
        yield _normalize_run({
            "arena": "posterior", "hardware_profile": profile, "suite": suite, "method": method,
            "role": "contender" if method.startswith("numenomics") else "baseline",
            "method_summary": f"{label} on {len(rows)} Evaluation Suite target(s) in {profile}/{suite}{built}.",
            **({"code_sha": sha} if sha else {}),
            "language": "Rust" if method.startswith("numenomics") else "Python",
            "created_at": max(dates[c["source_file"], method] for c in rows),
            "primary_score": score, "n_cases": len(rows), "metrics": metrics,
            "niche_scores": {k: statistics.mean(v) for k, v in niches.items()},
            "s_standard": _summary(rows, "s_standard", statistics.mean),
            "s_precision": _summary(rows, "s_precision", statistics.mean),
            "wall_s_median": _summary(rows, "wall_s"), "evals_median": _summary(rows, "evals"),
            "eval_digest": "v3-suite-open", "access_contract": resolved_contract,
        })


def _pfn():
    doc = json.loads((COLAB_DIR / PFN_PPD_FILE).read_text())
    # The paired declared and blind panels have different tasks and training protocols.
    for suite, key, intervals in (
        ("pfn_ppd", "sota_k10_rows", "declared_k10_vs_numenomics_pfn"),
        ("pfn_ppd_blind", "blind_rows", "blind_vs_numenomics_pfn_auto"),
    ):
        groups = defaultdict(list)
        for row in doc[key]:
            groups[row["method"]].append(row)
        for method, rows in groups.items():
            if any(r["failures"] or r["energy"] is None for r in rows):
                raise ValueError(f"incomplete {suite}/{method}")
            paired = [dict(family=r["family"], hero=r["hero"], comparator=r["comparator"], **r["energy"])
                      for r in doc["paired_intervals"][intervals] if method in (r["hero"], r["comparator"])]
            score = statistics.mean(r["energy"] for r in rows)
            infer = statistics.median(r["warm_ms"] for r in rows) / 1000
            yield _normalize_run({
                "arena": "amortized", "suite": suite, "method": method, "hardware_profile": "gpu-T4",
                "created_at": PFN_REPORT_DATE,
                "role": "contender" if method.startswith("Numenomics") else "baseline",
                "method_summary": f"{method} on {len(rows)} paired predictive families ({suite}).",
                "workload": f"repeated({rows[0]['k']})", "primary_score": score,
                "wall_s_median": infer, "t_infer_s": infer, "t_train_s": _summary(rows, "train_seconds"),
                "metrics": {
                    "source_file": PFN_PPD_FILE, "hardware_device": doc["environment"]["cuda_device"],
                    "energy_score": score, "n_families": len(rows), "coverage_90": _summary(rows, "cov90", statistics.mean),
                    "ece": _summary(rows, "ece", statistics.mean), "paired_contrasts": paired,
                    "families": [{k: r[k] for k in ("family", "split", "energy", "k", "cov90", "ece", "calibration") if k in r}
                                 for r in rows],
                },
            })


def _sbi():
    doc = json.loads((COLAB_DIR / PRISM_SBI_FILE).read_text())
    for run in doc["runs"]:
        if run["arena"] == "sbi":
            yield _normalize_run({**run, "created_at": doc["generated_at"],
                                  "metrics": {**run["metrics"], "source_file": PRISM_SBI_FILE,
                                              "energy_score": run["primary_score"]}})


_EXACT_FLOAT_KEYS = frozenset({"primary_score", "open_score", "mean_open_score", "energy_score", "energy"})


def _compact_floats(obj: Any, digits: int = 5) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if v is None:
                continue
            out[k] = v if k in _EXACT_FLOAT_KEYS else _compact_floats(v, digits)
        return out
    if isinstance(obj, list):
        return [_compact_floats(v, digits) for v in obj]
    return obj


def build_v3_baseline_payload(*, keep_full_metrics: bool = False) -> dict[str, Any]:
    reports = (
        [name for _, name, _ in cpu_file_specs(COLAB_DIR)]
        + [name for _, name in V08_CPU_FILES]
        + OTHER_REPORTS
    )
    runs = [*_posterior(), *_sbi(), *_pfn()]
    runs.sort(key=lambda r: (ARENAS.index(r["arena"]), r["hardware_profile"], r["suite"],
                             (-1 if r["arena"] == "posterior" else 1) * r["primary_score"], r["method"]))
    for r in runs:
        metrics = r["metrics"]
        if not keep_full_metrics:
            metrics.pop("families", None)
            if r["arena"] == "posterior":
                if r["suite"] in ("frontier", "frontier_v08"):
                    metrics["cases"] = [{k: c.get(k) for k in ("case_id", "split", "open_score", "wall_s")}
                                        for c in metrics["cases"]]
                else:
                    metrics.pop("cases")
        r["metrics"] = {k: v for k, v in metrics.items() if v is not None}
    payload = {
        "schema_version": 1, "release_id": RELEASE_ID, "source": "baseline_snapshot",
        "generated_at": max(r["created_at"] for r in runs), "evaluation_suite": EVALUATION_URL,
        "reports": ["flywheel/baselines/" + name for name in reports], "arenas": ARENAS,
        "hardware_profiles": ["cpu-1", "cpu-N", "gpu-T4"], "runs": runs,
    }
    return _compact_floats(payload)


def registry_projections():
    """Generate the Worker and browser constants from the panel definition.

    Keep them inline so both the Worker and the offline site can start without
    fetching a registry. Integrity checks also use this renderer without writing.
    """
    boards = []
    for board in FRONTIER_BOARD_SPECS.values():
        fields = dict(suite=board.suite, case_id="all_public" if board.is_generalist else board.case_ids[0],
                      label=board.label, glyph=board.glyph)
        if board.is_generalist:
            fields["is_generalist"] = True
        boards.append("{ " + ", ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in fields.items()) + " },")
    niches = [f"{cid}: {json.dumps(values)}," for cid, values in FRONTIER_CASE_NICHES.items()]
    for path, start, end, indent, lines in (
        ("src/config.ts", "export const FRONTIER_BOARDS: readonly FrontierBoard[] = [", "] as const;", 2, boards),
        ("public/assets/site.js", "  const BOARDS = [", "  ];", 4, boards),
        ("src/db.ts", "export const FRONTIER_CASE_NICHES: Record<string, ReadonlyArray<string>> = {", "};", 2, niches),
    ):
        file = ROOT / "flywheel" / path
        before, body = file.read_text().split(start + "\n", 1)
        _, after = body.split("\n" + end, 1)
        generated = "\n".join(" " * indent + line for line in lines)
        yield file, before + start + "\n" + generated + "\n" + end + after


def sync_public_sources() -> None:
    PUBLIC_SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    for src_rel, pub_name in METHOD_SOURCE_FILES.values():
        src_file = ROOT / src_rel
        if src_file.is_file():
            shutil.copyfile(src_file, PUBLIC_SOURCES_DIR / pub_name)


def _write_per_board_artifacts(out_file: Path, full_runs: list[dict[str, Any]]) -> dict[str, str]:
    boards_dir = out_file.parent / "boards"
    boards_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in full_runs:
        grouped.setdefault((r["arena"], r["hardware_profile"], r["suite"]), []).append(r)
    index: dict[str, str] = {}
    for (arena, prof, suite), bruns in sorted(grouped.items()):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{arena}__{prof}__{suite}") + ".json"
        (boards_dir / safe).write_text(
            json.dumps(
                {"schema_version": 1, "arena": arena, "hardware_profile": prof, "suite": suite, "runs": bruns},
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        index[f"{arena}/{prof}/{suite}"] = f"boards/{safe}"
    return index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if args.out == DEFAULT_OUT:
        sync_public_sources()
        for file, text in registry_projections():
            if file.read_text() != text:
                file.write_text(text)
    payload = build_v3_baseline_payload()
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    if len(text.encode()) >= MAX_BASELINE_BYTES:
        raise ValueError(f"snapshot exceeds {MAX_BASELINE_BYTES} bytes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    index = _write_per_board_artifacts(args.out, build_v3_baseline_payload(keep_full_metrics=True)["runs"])
    for path in (args.out.parent / "boards").glob("*.json"):
        if f"boards/{path.name}" not in index.values():
            path.unlink()
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {len(payload['runs'])} runs across {len(index)} views ({len(text.encode())} bytes) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
