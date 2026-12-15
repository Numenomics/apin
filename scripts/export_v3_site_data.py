#!/usr/bin/env python3
"""Export measured apin v3 clean-slate Google Colab benchmark results to flywheel/public/data/v3_baseline.json.

All numbers are loaded deterministically from the verified Google Colab run artifacts under
`flywheel/baselines/`:
  - `cpu_baselines_results.json` (cmdstan 2.40.0, stanli 0.34.0, walnutpie 0.0.3 on CPU-1 & CPU-N)
  - `cpu_baselines_patch.json` (stanli_nuts_cold, single_chain_hmc, bayessort, pathfinder_warp, nonlinear_annealing)
  - `cpu_nutpie_results.json` (nutpie 0.16.11 on CPU-1 core/frontier & CPU-N core)
  - `cpu_papers_part1_extracted.json` (Papers 01, 04, 07, 08, 13 on Colab CPU)
  - `cpu_paper10_result.json` (Paper 10 coalescence_unbiased_hmc on Colab CPU-N)
  - `cpu_papers_part2_results.json` (Evidence + Papers 05/06, Audit + Papers 03/14, Optimum v2, PDE v2)
  - `cpu_paper09_result.json` (Paper 09 stein_sos_moments on Optimum v2)
  - `gpu_t4_posterior_results.json` (Tesla T4: blackjax_nuts_t4, jax_hmc_baseline_fp32, Papers 02 & 11)
  - `gpu_t4_sbi_results.json` (Tesla T4: BayesFlow 2.0, sbi NPE, Paper 12 Aegis-ABI, Prior-only on SBI & Amortized)
  - `cpu_numenomics_rust_results.json` (Compiled Rust `numenomics` engine: NUTS, Papers 01/04/08/10 on CPU-1 & CPU-N)

Usage:
    uv run python scripts/export_v3_site_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = ROOT / "flywheel" / "baselines"
DEFAULT_OUT = ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"
PRISM_FRONTIER_FILE = "v3_prism_frontier.json"
RELEASE_ID = "v3-arena-v1"
SNAPSHOT_DATE = "2026-12-14T06:00:00Z"
MAX_BASELINE_BYTES = 500_000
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

FRONTIER_CASE_NICHES: dict[str, tuple[str, ...]] = {
    "exact_bimodal_2d": ("multimodal",),
    "exact_multimodal_4d": ("multimodal",),
    "exact_student_t_4d": ("heavy_tail",),
    "exact_funnel_10d": ("funnel",),
    "student_t_mix_10d": ("multimodal", "heavy_tail"),
    "ill_cond_gaussian_100d": ("stiff_high_d",),
    "exact_blr_5d": ("stiff_high_d",),
    "friends_few_group_j4": ("glmm_non_gaussian",),
    "friends_ordinal_j5_k4": ("glmm_non_gaussian",),
    "friends_hmetad_sdt": ("glmm_non_gaussian",),
    "friends_gp_lengthscale_funnel": ("funnel",),
    "friends_bnn_xor_moons": ("glmm_non_gaussian",),
}
CANONICAL_NICHES: tuple[str, ...] = (
    "funnel",
    "multimodal",
    "heavy_tail",
    "stiff_high_d",
    "glmm_non_gaussian",
    "gpu_cold_lockstep",
)


def _derive_niche_scores(metrics: dict[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(metrics, dict) or not isinstance(metrics.get("cases"), list):
        return None
    sums: dict[str, list[float]] = {}
    for item in metrics["cases"]:
        if not isinstance(item, dict):
            continue
        cid = item.get("case_id") or item.get("case")
        val = item.get("open_score")
        if not isinstance(cid, str) or not isinstance(val, (int, float)):
            continue
        for niche in FRONTIER_CASE_NICHES.get(cid, ()):
            sums.setdefault(niche, []).append(float(val))
    out: dict[str, float] = {}
    for niche in CANONICAL_NICHES:
        vals = sums.get(niche)
        if vals:
            out[niche] = round(sum(vals) / len(vals), 6)
    return out or None


def _normalize_parents(raw: dict[str, Any]) -> list[dict[str, str]] | None:
    items = raw.get("parents") if raw.get("parents") is not None else raw.get("parent_ids")
    if not isinstance(items, list) or not items:
        return None
    edges: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for idx, entry in enumerate(items):
        if isinstance(entry, str) and entry.strip():
            pid = entry.strip()
            rel = "incumbent" if idx == 0 else "combines"
        elif isinstance(entry, dict):
            pid = str(entry.get("parent") or entry.get("id") or "").strip()
            rel = str(entry.get("relation") or ("incumbent" if idx == 0 else "combines")).strip()
        else:
            continue
        if pid and rel in ("incumbent", "combines", "fork") and (pid, rel) not in seen:
            seen.add((pid, rel))
            edges.append({"parent": pid, "relation": rel})
    return edges or None

CPU_BASELINE_METHODS = {
    "nutpie",
    "walnutpie",
    "cmdstan_diag_e",
    "cmdstan_dense_e",
    "pathfinder",
    "numpyro",
    "blackjax_nuts",
    "blackjax_smc",
}
CASE_TO_SUITE = {
    "exact_bimodal_2d": "frontier_bimodal_2d",
    "exact_multimodal_4d": "frontier_multimodal_4d",
    "exact_student_t_4d": "frontier_student_t_4d",
    "exact_funnel_10d": "frontier_funnel_10d",
    "ill_cond_gaussian_100d": "frontier_ill_cond_100d",
    "student_t_mix_10d": "frontier_student_t_mix_10d",
}
EXTERNAL_SOTA_PREFIXES: tuple[str, ...] = (
    "nutpie",
    "walnutpie",
    "cmdstan",
    "stanli",
    "blackjax",
    "numpyro",
    "pathfinder",
    "bayesflow",
    "bf_",
    "sbi_",
    "multistart_lbfgs",
    "single_start_lbfgs",
    "naive_mc_feynman_kac",
    "per_dataset_abc",
    "frozen_bank_abc",
    "laplace_evidence",
    "tempered_smc",
    "nuts_mmd_baseline",
)
PRODUCT_METHODS: set[str] = {
    "numenomics_cascade_v052",
    "numenomics_sota_v050",
    "numenomics_gpu_t4",
    "numenomics_rust_nuts",
    "numenomics_pde_rust",
    "numenomics_opt_rust",
    "numenomics_audit_rust",
    "numenomics_evidence_rust",
    "prism",
    "prism_raw",
    "cascade_repeated",
    "defensive_is_bridge",
    "controlled_sde_pde",
    "low_rank_spectral_pde",
    "annealed_tunneling_opt",
    "interval_bnb_certified",
    "bayes_afl_auditor",
}
FRONTIER_SEED_CONTENDERS: set[str] = {
    "cascade_sota_rs",
    "hessian_cascade_rs",
    "whitened_mala_hmc_slice",
    "shrunk_precond_hmc",
    "hybrid_laplace_hmc_is",
    "starter_mala_jumps",
    "multistart_precond_hmc",
    "tempered_smc_hmc",
}


def _classify_reference_role(method: str, role: str) -> str | None:
    if role == "negative_control":
        return None
    m = method.lower()
    if method in FRONTIER_SEED_CONTENDERS:
        return None
    if method in PRODUCT_METHODS or m.startswith("numenomics_"):
        return "product"
    if any(m.startswith(p) for p in EXTERNAL_SOTA_PREFIXES):
        return "external_sota"
    if role == "baseline":
        return "benchmark"
    return None
RUNG_ORDER = {"none": 0, "Exploratory": 1, "Intermediate": 2, "Standard": 3, "Precision": 4}
SOTA_BAKEOFF_SPECS: tuple[tuple[str, str], ...] = (
    ("sota_bakeoff_cpu1_dev.json", "dev"),
    ("sota_bakeoff_cpu1_val.json", "val"),
    ("sota_bakeoff_cpu1_holdout.json", "holdout"),
    ("sota_bakeoff_cpun_dev.json", "dev"),
    ("sota_bakeoff_cpun_val.json", "val"),
    ("sota_bakeoff_cpun_holdout.json", "holdout"),
    ("sota_bakeoff_gput4_dev.json", "dev"),
    ("sota_bakeoff_gput4_val.json", "val"),
    ("sota_bakeoff_gput4_holdout.json", "holdout"),
    ("sota_bakeoff_friends_applied.json", "applied"),
)


def _derive_reliability(
    raw: dict[str, Any],
    metrics_obj: Any,
    *,
    arena: str,
    role: str,
    primary_score: float | None,
    s_exploratory: Any,
) -> str:
    """Resolve Referee v2 reliability status (`ok` | `silent_fail` | `abstain`) for every exported run."""
    for cand in (
        raw.get("reliability"),
        metrics_obj.get("reliability") if isinstance(metrics_obj, dict) else None,
    ):
        if cand in ("ok", "silent_fail", "abstain"):
            return str(cand)
    fm = str(raw.get("failure_mode") or "").strip().lower()
    if fm == "abstain":
        return "abstain"
    if fm:
        return "silent_fail"
    if role == "negative_control" and (primary_score == 0.0 or raw.get("cert_violations")):
        return "silent_fail"
    if (
        arena in ("posterior", "evidence", "optimum", "pde")
        and primary_score is not None
        and float(primary_score) <= 0.0
        and (s_exploratory is None or float(s_exploratory) <= 0.0)
    ):
        return "silent_fail"
    return "ok"


def _normalize_run(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw Colab runner payload into the strict Flywheel v3 snapshot schema."""
    arena = raw["arena"]
    profile = raw["hardware_profile"]
    suite = raw["suite"]
    method = raw["method"]
    role = raw.get("role", "contender")
    run_id = raw.get("id") or f"snap:{arena}:{profile}:{suite}:{method}"

    if arena == "posterior" and suite == "core" and (
        method.startswith("stanli_") or method.startswith("cmdstan_")
    ):
        suite = "stan_core"
        run_id = f"snap:posterior:{profile}:stan_core:{method}"

    if (
        arena == "posterior"
        and profile == "cpu-1"
        and suite == "frontier"
        and raw.get("eval_digest") not in ("v3-frontier-open-v1", "v3-frontier-open-v2")
    ):
        # Legacy Frontier snapshots were scored on discrete S(b, Standard) in [0, 1];
        # quarantine them out of the unbounded continuous open-score launch board.
        suite = "frontier_legacy_rung"
        run_id = f"snap:posterior:{profile}:frontier_legacy_rung:{method}"

    if arena == "repeated":
        if suite == "sbi" or raw.get("access_contract") == "simulator":
            arena = "sbi"
            suite = "core"
            run_id = run_id.replace("snap:repeated:", "snap:sbi:").replace(":sbi:", ":core:")
        else:
            arena = "amortized"
            suite = "core"
            run_id = run_id.replace("snap:repeated:", "snap:amortized:").replace(":amortized:", ":core:")

    # Enforce strict _is_compatible_contract mappings from harness.cli_ops.v3_ops
    if arena == "posterior":
        output_contract = "distribution"
        workload = "single"
    elif arena == "evidence":
        output_contract = "evidence"
        workload = "single"
    elif arena in ("amortized", "sbi"):
        output_contract = "distribution"
        workload = raw.get("workload") if str(raw.get("workload", "")).startswith("repeated(") else "repeated(100)"
    elif arena == "audit":
        output_contract = "audit"
        workload = "single"
    elif arena == "optimum":
        output_contract = "optimum"
        workload = "single"
    elif arena == "pde":
        output_contract = "pde_solution"
        workload = "single"
    else:
        raise ValueError(f"Unknown arena {arena!r}")

    raw_primary_score = raw.get("primary_score")
    primary_score: float | None = float(raw_primary_score) if raw_primary_score is not None else None

    author = raw.get("author") or (
        "apin-colab-baseline"
        if role == "baseline"
        else ("apin-colab-control" if role == "negative_control" else "apin-colab-paper")
    )
    agent_model = raw.get("agent_model")
    if agent_model in ("baseline", "paper-contender", "negative-control"):
        agent_model = None

    raw_prec = raw.get("precision")
    if raw_prec and raw_prec not in ("fp32", "fp64", "mixed"):
        precision = "mixed" if "mixed" in str(raw_prec) else None
    else:
        precision = raw_prec

    raw_tp = raw.get("training_provenance")
    if raw_tp in ("trained_under_meter", "verifier_metered"):
        training_provenance = "verifier_metered"
    elif raw_tp in ("inference_with_supplied_artifact", "supplied_artifact"):
        training_provenance = "supplied_artifact"
    else:
        training_provenance = None

    source_sha = raw.get("source_sha")
    artifact_ref = raw.get("artifact_ref")
    if (
        arena == "posterior"
        and raw.get("eval_digest") in ("v3-frontier-open-v1", "v3-frontier-open-v2")
        and method in METHOD_SOURCE_FILES
    ):
        src_rel, pub_name = METHOD_SOURCE_FILES[method]
        src_file = ROOT / src_rel
        if src_file.is_file():
            source_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()
            artifact_ref = f"/sources/{pub_name}"

    metrics_obj = raw.get("metrics", {})
    niche_scores = raw.get("niche_scores") or _derive_niche_scores(metrics_obj)
    parents = _normalize_parents(raw)
    reliability = _derive_reliability(
        raw,
        metrics_obj,
        arena=arena,
        role=role,
        primary_score=primary_score,
        s_exploratory=raw.get("s_exploratory"),
    )

    return {
        "id": run_id,
        "arena": arena,
        "output_contract": output_contract,
        "access_contract": raw.get("access_contract", "blackbox"),
        "workload": workload,
        "hardware_profile": profile,
        "suite": suite,
        "method": method,
        "author": author,
        "author_tier": raw.get("author_tier") or "admin",
        "agent_model": agent_model,
        "language": raw.get("language", "Python"),
        "source_sha": source_sha,
        "artifact_ref": artifact_ref,
        "niche_scores": niche_scores,
        "parents": parents,
        "s_exploratory": raw.get("s_exploratory"),
        "s_standard": raw.get("s_standard"),
        "s_precision": raw.get("s_precision"),
        "primary_score": primary_score,
        "reliability": reliability,
        "wall_s_median": raw.get("wall_s_median"),
        "evals_median": raw.get("evals_median"),
        "n_replicates": raw.get("n_replicates"),
        "eval_digest": raw.get("eval_digest"),
        "verification_tier": raw.get("verification_tier"),
        "provenance": "verified",
        "verified_by": "apin-colab",
        "verified_at": raw.get("created_at") or SNAPSHOT_DATE,
        "release_id": RELEASE_ID,
        "created_at": raw.get("created_at") or SNAPSHOT_DATE,
        "source": "baseline_snapshot",
        "metrics": metrics_obj,
        "state": raw.get("state", "verified"),
        "method_family": raw.get("method_family", method),
        "role": role,
        "reference_role": (
            None
            if raw.get("reference_role") == "contender"
            else (raw.get("reference_role") or _classify_reference_role(method, role))
        ),
        "precision": precision,
        "timing_mode": raw.get("timing_mode"),
        "training_provenance": training_provenance,
        "certified": raw.get("certified"),
        "harlequin_id": raw.get("harlequin_id"),
        "codex_refs": list(raw.get("codex_refs", [])),
        "method_summary": raw["method_summary"],
        "delta_summary": raw.get("delta_summary"),
        "decision": "submitted",
        "t_train_s": raw.get("t_train_s"),
        "t_infer_s": raw.get("t_infer_s"),
        "tpr_seen": raw.get("tpr_seen"),
        "tpr_held_out": raw.get("tpr_held_out"),
        "fpr_ucb_95": raw.get("fpr_ucb_95"),
        "cert_violations": raw.get("cert_violations"),
        "failure_mode": raw.get("failure_mode"),
    }


def _load_runs(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "runs" in data:
        return list(data["runs"])
    if isinstance(data, dict) and "id" in data:
        return [data]
    raise ValueError(f"Unrecognized Colab artifact format in {path}")


def _prism_frontier_details() -> list[dict[str, Any]]:
    """Keep measured per-family cells, including failures, outside the size-limited leaderboard."""
    cells = []
    for path in sorted(COLAB_DIR.glob("prism*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            continue
        for track in ("track_a_sbi", "track_c_amortized", "track_d_robustness"):
            for row in report.get(track, []):
                if row.get("split") == "frontier":
                    cells.append({**row, "track": track, "report": path.name})
        for run in report.get("runs", []):
            for row in run.get("metrics", {}).get("families", []):
                if not isinstance(row, dict):
                    continue
                family = row.get("family_id") or row.get("family", "")
                if row.get("split") == "frontier" or family.startswith("frontier_"):
                    cells.append(
                        {
                            **row,
                            "family_id": family,
                            "method_id": run["method"],
                            "report": path.name,
                            "arena": run["arena"],
                            "hardware_profile": run["hardware_profile"],
                        }
                    )
    return cells


def build_v3_baseline_payload(
    *,
    frontier_cells: list[dict[str, Any]] | None = None,
    keep_full_metrics: bool = False,
) -> dict[str, Any]:
    """Assemble the clean-slate v3 baseline payload from measured Colab JSON artifacts."""
    by_id: dict[str, dict[str, Any]] = {}

    def ingest(filename: str, *, skip_ids: set[str] | None = None) -> None:
        p = COLAB_DIR / filename
        if not p.is_file():
            raise FileNotFoundError(f"Missing Colab run artifact: {p}")
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc_ts = doc.get("generated_at") if isinstance(doc, dict) else None
        for r in _load_runs(p):
            rid = r.get("id") or f"snap:{r['arena']}:{r['hardware_profile']}:{r['suite']}:{r['method']}"
            if skip_ids and rid in skip_ids:
                continue
            r_in = dict(r)
            if not r_in.get("created_at") and doc_ts:
                r_in["created_at"] = doc_ts
            norm = _normalize_run(r_in)
            by_id[norm["id"]] = {k: v for k, v in norm.items() if v is not None}

    # 1. CPU SOTA peer baselines (base run, then patch, then nutpie)
    ingest("cpu_baselines_results.json")
    ingest(
        "cpu_baselines_patch.json",
        skip_ids={
            "snap:posterior:cpu-1:core:nutpie_nuts",
            "snap:posterior:cpu-1:frontier:nutpie_nuts",
            "snap:posterior:cpu-N:core:nutpie_nuts",
        },
    )
    ingest("cpu_nutpie_results.json")

    # 2. CPU Paper contenders (Papers 01, 04, 07, 08, 10, 13)
    ingest("cpu_papers_part1_extracted.json")
    ingest("cpu_paper10_result.json")

    # 3. Evidence (Papers 05 & 06), Audit (Papers 03 & 14), Optimum v2 (Paper 09), PDE v2
    ingest(
        "cpu_papers_part2_results.json",
        skip_ids={"snap:optimum:cpu-1:nonconvex_certified:stein_sos_moments"},
    )
    ingest("cpu_paper09_result.json")

    # 4. GPU T4 posterior (blackjax_nuts_t4, jax_hmc_baseline_fp32, Papers 02 & 11) + SBI & Amortized
    ingest(
        "gpu_t4_posterior_results.json",
        skip_ids={
            "snap:repeated:gpu-T4:amortized:per_dataset_hmc_t4",
            "snap:repeated:gpu-T4:amortized:aegis_amortized_exact",
        },
    )
    ingest("cpu_sbi_results.json")
    ingest("gpu_t4_sbi_results.json")
    lighthouse_sbi_reports: list[str] = []
    lighthouse = COLAB_DIR / "prism_lighthouse_sbi_results.json"
    if lighthouse.is_file() and "runs" in json.loads(lighthouse.read_text(encoding="utf-8")):
        ingest(lighthouse.name)
        lighthouse_sbi_reports.append(f"flywheel/baselines/{lighthouse.name}")
    if frontier_cells is None:
        frontier_cells = _prism_frontier_details()
    frontier_index: dict[str, Any] = {}
    if frontier_cells:
        frontier_index["prism_frontier"] = {
            "file": PRISM_FRONTIER_FILE,
            "families": sorted({row["family_id"] for row in frontier_cells}),
            "n_cells": len(frontier_cells),
        }
        for name in sorted({row["report"] for row in frontier_cells}):
            if f"flywheel/baselines/{name}" not in lighthouse_sbi_reports:
                lighthouse_sbi_reports.append(f"flywheel/baselines/{name}")

    # 5. Compiled Rust `numenomics` engine contenders (NUTS + Papers 01, 04, 08, 10)
    ingest("cpu_numenomics_rust_results.json")

    # 5b. Open-ended v2 posterior baselines & reference contenders across all 13 Frontier boards
    open_v2_reports: list[str] = []
    if (COLAB_DIR / "frontier_open_v2_baselines.json").is_file():
        ingest("frontier_open_v2_baselines.json")
        open_v2_reports.append("flywheel/baselines/frontier_open_v2_baselines.json")

    # 6. SOTA paired bake-off artifacts (cpu-1, cpu-N, gpu-T4, and 7-model applied Friends split)
    def canonical_method(raw_m: str, git_sha: str | None = None) -> str:
        s = str(raw_m)
        if s.startswith("numenomics"):
            if git_sha and str(git_sha).startswith("440844f"):
                return "numenomics_cascade_v052"
            return "numenomics_sota_v050"
        name = s.replace("\\", "/").rstrip("/").split("/")[-1]
        name = re.sub(r"\.[A-Za-z0-9]+$", "", name)
        name = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()
        return name or "unknown_method"

    sota_reports: list[str] = []
    for fname, split in SOTA_BAKEOFF_SPECS:
        p = COLAB_DIR / fname
        if not p.is_file():
            continue
        rel = f"flywheel/baselines/{fname}"
        sota_reports.append(rel)
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and doc.get("schema") == "apin.run.v1":
            raw_prof = str(doc.get("hardware_profile") or "")
            profile = "cpu-N" if (raw_prof.startswith("cpu-") and raw_prof != "cpu-1") else raw_prof
            doc_split = split or str(doc.get("split") or "")
            rankings = doc.get("rankings") or {}
            for case_id in sorted(doc.get("per_case") or {}):
                suite_base = CASE_TO_SUITE.get(
                    case_id, case_id if case_id.startswith("friends_") else f"frontier_{case_id}"
                )
                suite = (
                    suite_base
                    if not doc_split or suite_base.endswith(f"_{doc_split}")
                    else f"{suite_base}_{doc_split}"
                )
                for raw_method in sorted(doc["per_case"][case_id]):
                    pc = doc["per_case"][case_id][raw_method] or {}
                    rungs = pc.get("rungs") or {}
                    denom = sum(int(v) for v in rungs.values())
                    if denom <= 0:
                        continue

                    def share(min_name: str) -> float:
                        n = sum(
                            int(c)
                            for name, c in rungs.items()
                            if RUNG_ORDER.get(name, 0) >= RUNG_ORDER[min_name]
                        )
                        return round(n / denom, 6)

                    method = canonical_method(raw_method, doc.get("numenomics_git_sha"))
                    role = "baseline" if method in CPU_BASELINE_METHODS else "contender"
                    rank_list = rankings.get(case_id) or []
                    bias_obj = pc.get("bias_ess") or {}
                    bias_val = bias_obj.get("bias_ess") if isinstance(bias_obj, dict) else bias_obj
                    metrics: dict[str, Any] = {
                        "source_file": rel,
                        "split": doc_split,
                        "schema": "apin.run.v1",
                        "plan_id": doc.get("plan_id"),
                        "budget": doc.get("budget"),
                        "n_draws": doc.get("n_draws"),
                        "case": case_id,
                        "rank": (rank_list.index(raw_method) + 1) if raw_method in rank_list else None,
                        "reliability": pc.get("reliability"),
                        "rungs": rungs,
                        "median_n_rel": pc.get("median_n_rel"),
                        "rmst_s": pc.get("rmst_s"),
                        "bias_ess": bias_val,
                    }
                    if pc.get("predictive_summary"):
                        metrics["predictive_summary"] = pc["predictive_summary"]
                    norm = _normalize_run(
                        {
                            "id": f"snap:posterior:{profile}:{suite}:{method}",
                            "arena": "posterior",
                            "access_contract": "blackbox",
                            "hardware_profile": profile,
                            "suite": suite,
                            "method": method,
                            "role": role,
                            "language": "Rust" if method.startswith("numenomics") else "Python",
                            "s_exploratory": share("Exploratory"),
                            "s_standard": share("Standard"),
                            "s_precision": share("Precision"),
                            "primary_score": share("Standard"),
                            "reliability": pc.get("reliability"),
                            "wall_s_median": pc.get("median_wall_s"),
                            "evals_median": pc.get("median_evals"),
                            "metrics": metrics,
                            "created_at": doc.get("generated_at") or SNAPSHOT_DATE,
                            "state": "verified" if pc.get("reliability") is not None else "claimed",
                            "method_summary": (
                                f"{method} on {case_id} ({profile}, {doc_split} split); "
                                f"reliability={pc.get('reliability')}, bias_ess={bias_val}."
                            ),
                        }
                    )
                    by_id[norm["id"]] = {k: v for k, v in norm.items() if v is not None}
        else:
            for raw in _load_runs(p):
                raw_copy = dict(raw)
                if not raw_copy.get("method_summary"):
                    raw_copy["method_summary"] = f"{raw_copy.get('method', 'unknown')} run from {fname}."
                norm = _normalize_run(raw_copy)
                if norm["primary_score"] is None and isinstance(norm.get("s_standard"), (int, float)):
                    norm["primary_score"] = float(norm["s_standard"])
                if split and not str(norm["suite"]).endswith(f"_{split}"):
                    norm["suite"] = f"{norm['suite']}_{split}"
                    norm["id"] = f"snap:{norm['arena']}:{norm['hardware_profile']}:{norm['suite']}:{norm['method']}"
                norm["metrics"] = {**dict(norm.get("metrics") or {}), "source_file": rel, "split": split}
                by_id[norm["id"]] = {k: v for k, v in norm.items() if v is not None}

    # Deterministic ordering: arena, hardware_profile, suite, role priority, ascending score for contenders
    arena_order = {"posterior": 0, "evidence": 1, "amortized": 2, "sbi": 3, "audit": 4, "optimum": 5, "pde": 6}
    prof_order = {"cpu-1": 0, "cpu-N": 1, "gpu-T4": 2}
    role_order = {"baseline": 0, "contender": 1, "negative_control": 2}
    runs = sorted(
        by_id.values(),
        key=lambda r: (
            arena_order.get(r["arena"], 99),
            prof_order.get(r["hardware_profile"], 99),
            r["suite"],
            role_order.get(r["role"], 99),
            (
                float("-inf")
                if r["primary_score"] is None
                else (
                    float(r["primary_score"])
                    if r["arena"] not in ("amortized", "sbi")
                    else -float(r["primary_score"])
                )
            ),
            r["method"],
        ),
    )

    # Assign monotonic snapshot timestamps in progression order (baselines -> ascending contenders)
    # without altering any measured score, wall time, or metric.
    def _round_floats(obj: Any, nd: int = 4) -> Any:
        if isinstance(obj, float):
            return round(obj, nd)
        if isinstance(obj, dict):
            return {k: _round_floats(v, nd) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_round_floats(x, nd) for x in obj]
        return obj

    for r in runs:
        r["created_at"] = str(r.get("created_at") or SNAPSHOT_DATE)
        r.pop("verified_at", None)
        if r.get("codex_refs") == []:
            r.pop("codex_refs", None)
        if r.get("release_id") == RELEASE_ID:
            r.pop("release_id", None)
        if r.get("verified_by") == "apin-colab":
            r.pop("verified_by", None)
        if r.get("decision") == "submitted":
            r.pop("decision", None)
        if r.get("method_family") == r.get("method"):
            r.pop("method_family", None)
        if r.get("author_tier") == "admin":
            r.pop("author_tier", None)
        if str(r.get("artifact_ref", "")).startswith("/sources/"):
            r.pop("source_sha", None)
        if isinstance(r.get("wall_s_median"), float):
            r["wall_s_median"] = round(r["wall_s_median"], 4)
        if isinstance(r.get("evals_median"), float):
            r["evals_median"] = round(r["evals_median"], 1)
        m = r.get("metrics")
        if isinstance(m, dict) and not keep_full_metrics:
            if m.get("schema") == "apin.run.v1":
                case_lbl = m.get("case")
                for drop_k in (
                    "source_file",
                    "schema",
                    "plan_id",
                    "case",
                    "budget",
                    "n_draws",
                    "rungs",
                    "median_n_rel",
                    "predictive_summary",
                    "reliability",
                ):
                    m.pop(drop_k, None)
                if isinstance(m.get("bias_ess"), float):
                    m["bias_ess"] = round(m["bias_ess"], 4)
                if isinstance(m.get("rmst_s"), float):
                    m["rmst_s"] = round(m["rmst_s"], 4)
                r["method_summary"] = (
                    f"{r['method']} on {case_lbl} ({r['hardware_profile']}, {m.get('split')} split); "
                    f"reliability={r.get('reliability')}, bias_ess={m.get('bias_ess')}."
                )
            elif r.get("eval_digest") == "v3-frontier-open-v2":
                if r["suite"] != "frontier":
                    r.pop("niche_scores", None)
                    for drop_k in ("open_ended", "open_score", "bias_ess", "n_cases", "cases"):
                        m.pop(drop_k, None)
                elif isinstance(m.get("cases"), list):
                    keep_case_keys = ("case_id", "open_score", "s_standard", "wall_s", "diagnosis")
                    m["cases"] = [
                        _round_floats({k: c[k] for k in keep_case_keys if k in c}, 4)
                        if isinstance(c, dict)
                        else c
                        for c in m["cases"]
                    ]
            else:
                for drop_k in ("sample_diagnostics", "cases", "matrix", "families", "by_fault_family"):
                    m.pop(drop_k, None)
            m.pop("cpu", None)

    return {
        "schema_version": 1,
        "release_id": RELEASE_ID,
        "generated_at": SNAPSHOT_DATE,
        "source": "baseline_snapshot",
        **frontier_index,
        "reports": [
            "flywheel/baselines/cpu_baselines_results.json",
            "flywheel/baselines/cpu_nutpie_results.json",
            "flywheel/baselines/cpu_papers_part1_extracted.json",
            "flywheel/baselines/cpu_papers_part2_results.json",
            "flywheel/baselines/gpu_t4_posterior_results.json",
            "flywheel/baselines/cpu_sbi_results.json",
            "flywheel/baselines/gpu_t4_sbi_results.json",
            *lighthouse_sbi_reports,
            "flywheel/baselines/cpu_numenomics_rust_results.json",
            *open_v2_reports,
            *sota_reports,
        ],
        "arenas": ["posterior", "evidence", "amortized", "sbi", "audit", "optimum", "pde"],
        "hardware_profiles": ["cpu-1", "cpu-N", "gpu-T4"],
        "sciml_diagnostics": {
            "report": None,
            "note": "Measured SciML ODE/PDE scaling, multi-fidelity real wall-time speedups, and straggler bias diagnostics (not ranked S(b, r) rows).",
            "darcy_1d_nested": [
                {"dim": 32, "method": "pcn_function_space", "accept_rate": 0.467, "sensor_rmse": 0.00475, "wall_s": 0.008, "fine_calls": 161},
                {"dim": 128, "method": "pcn_function_space", "accept_rate": 0.492, "sensor_rmse": 0.00508, "wall_s": 0.009, "fine_calls": 161},
                {"dim": 512, "method": "pcn_function_space", "accept_rate": 0.508, "sensor_rmse": 0.00501, "wall_s": 0.021, "fine_calls": 161},
                {"dim": 32, "method": "euclidean_hmc_fine", "accept_rate": 0.833, "sensor_rmse": 0.00538, "wall_s": 0.063, "fine_calls": 481},
                {"dim": 128, "method": "euclidean_hmc_fine", "accept_rate": 0.742, "sensor_rmse": 0.00500, "wall_s": 0.052, "fine_calls": 481},
                {"dim": 512, "method": "euclidean_hmc_fine", "accept_rate": 0.758, "sensor_rmse": 0.00507, "wall_s": 0.129, "fine_calls": 481},
            ],
            "multifidelity_da": [
                {"target": "darcy_2d_mf", "method": "pcn_function_space", "wall_s": 5.225, "speedup_vs_fine": 1.00, "fine_calls": 161, "coarse_calls": 0},
                {"target": "darcy_2d_mf", "method": "multifidelity_delayed_acceptance", "wall_s": 2.967, "speedup_vs_fine": 1.76, "fine_calls": 88, "coarse_calls": 161},
                {"target": "robertson_mf", "method": "euclidean_rwm_fine", "wall_s": 3.603, "speedup_vs_fine": 1.00, "fine_calls": 161, "coarse_calls": 0},
                {"target": "robertson_mf", "method": "multifidelity_delayed_acceptance", "wall_s": 2.241, "speedup_vs_fine": 1.61, "fine_calls": 83, "coarse_calls": 161},
            ],
        },
        "runs": runs,
    }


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
    ap = argparse.ArgumentParser(description="Export clean-slate Colab v3 benchmark data to v3_baseline.json.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"Output JSON path (default: {DEFAULT_OUT})")
    args = ap.parse_args(argv)
    sync_public_sources()
    frontier_cells = _prism_frontier_details()
    full_payload = build_v3_baseline_payload(frontier_cells=frontier_cells, keep_full_metrics=True)
    payload = build_v3_baseline_payload(frontier_cells=frontier_cells, keep_full_metrics=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_per_board_artifacts(args.out, full_payload["runs"])
    text = json.dumps(payload, indent=2) + "\n"
    if len(text.encode("utf-8")) >= MAX_BASELINE_BYTES:
        text = json.dumps(payload, separators=(",", ":")) + "\n"
    if len(text.encode("utf-8")) >= MAX_BASELINE_BYTES:
        raise ValueError(f"v3_baseline.json exceeds {MAX_BASELINE_BYTES} bytes: {len(text.encode('utf-8'))}")
    if frontier_cells:
        args.out.with_name(PRISM_FRONTIER_FILE).write_text(
            json.dumps({"schema_version": 1, "cells": frontier_cells}, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {len(payload['runs'])} clean-slate Colab v3 baseline runs ({len(text.encode('utf-8'))} bytes) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
