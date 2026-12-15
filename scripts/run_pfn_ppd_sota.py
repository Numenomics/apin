#!/usr/bin/env python3
"""Reproducible strict-JSON paired benchmark runner for `apin_eval.pfn_ppd`.

Evaluates Track 1 (10 declared structural PPD families, both full `K=25` / `10`
workloads and a strictly paired `K=10` SOTA panel) and Track 2 (4 prospective
raw-tabular blind discovery stress families on an independent paired seed).

Runs fast analytical, PFN, and HMC methods sequentially (`workers=1`) for
uncontended sub-millisecond timing, then fans heavy external foundation-model
adapters (`TabPFN v2`, `EpICL`, `EpiCopula`, `NGBoost`) across `--workers`
isolated subprocesses (`OMP_NUM_THREADS=4` each) while writing atomic
strict-JSON checkpoints (`allow_nan=False`) after every cell.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

APIN_ROOT = Path(__file__).resolve().parents[1]
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

try:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
except ImportError:
    torch = None  # type: ignore[assignment]

from apin_eval import pfn_ppd as p
from apin_eval.split_registry import load_split_registry

SCHEMA_VERSION = "pfn_ppd.sota.v1"

TRACK1_FULL_METHODS = (
    p.ExactBayesOracle,
    p.ConjugateRidge,
    p.EmpiricalBayes,
    p.Laplace,
    p.DiagonalPFN,
    p.BalancedCoupling,
    p.NumenomicsPFNDyadic,
    p.NumenomicsPFN,
    p.PriorLabsTabPFNV2Native,
    p.PriorLabsTabPFNBalanced,
    p.EpICLRegressorAdapter,
    p.NGBoostNormal,
    p.NumPyHMC,
)

TRACK1_PAIRED_K10_METHODS = (
    p.ExactBayesOracle,
    p.ConjugateRidge,
    p.NumenomicsPFNDyadic,
    p.NumenomicsPFN,
    p.PriorLabsTabPFNV2Native,
    p.PriorLabsTabPFNBalanced,
    p.EpICLRegressorAdapter,
    p.NGBoostNormal,
    p.NumPyHMC,
)

TRACK2_BLIND_METHODS = (
    p.ConjugateRidge,
    p.NumenomicsPFNAuto,
    p.PriorLabsTabPFNV2Native,
    p.PriorLabsTabPFNBalanced,
    p.EpICLRegressorAdapter,
    p.EpICLCopulaAdapter,
    p.NGBoostNormal,
)

METHOD_BY_ID = {
    cls.method_id: cls
    for cls in (*TRACK1_FULL_METHODS, *TRACK2_BLIND_METHODS)
}

EXTERNAL_IDS = {
    p.PriorLabsTabPFNV2Native.method_id,
    p.PriorLabsTabPFNBalanced.method_id,
    p.EpICLRegressorAdapter.method_id,
    p.EpICLCopulaAdapter.method_id,
    p.NGBoostNormal.method_id,
}

CALIBRATED_IDS = {
    p.DiagonalPFN.method_id,
    p.NumenomicsPFNDyadic.method_id,
    p.NumenomicsPFN.method_id,
}

SLOW_MEDIA_FAMILIES = {"pfn_mmm_grid_v1", "pfn_mmm_v1"}
SLOW_MEDIA_IDS = {
    p.NumPyHMC.method_id,
    p.PriorLabsTabPFNV2Native.method_id,
    p.PriorLabsTabPFNBalanced.method_id,
    p.NGBoostNormal.method_id,
}


def _clean_float(x: float | None, digits: int = 4) -> tuple[float | None, str | None]:
    if x is None:
        return None, None
    val = float(x)
    if math.isnan(val):
        raise ValueError("unexpected NaN metric in benchmark summary")
    if math.isinf(val):
        return None, ("positive_infinity" if val > 0 else "negative_infinity")
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    return round(val, digits), None


def _clean_vector(values: list[float | None], digits: int = 5) -> tuple[list[float | None], list[bool]]:
    cleaned: list[float | None] = []
    inf_flags: list[bool] = []
    for v in values:
        c, inf_kind = _clean_float(v, digits=digits)
        cleaned.append(c)
        inf_flags.append(inf_kind is not None)
    return cleaned, inf_flags


def _task_digests(family: str, k: int, seed: int, *, blind: bool) -> list[str]:
    gen = p.generate_blind_task if blind else p.generate_task
    evaluation = np.random.default_rng(seed).spawn(4)[3]
    out = []
    for s in evaluation.spawn(k):
        data = s.spawn(5)[0]
        req, _ = gen(family, data)
        out.append(p.request_digest(req)[:16])
    return out


def _environment_provenance() -> dict[str, Any]:
    pkgs: dict[str, str | None] = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "tabpfn", "epicl", "ngboost"):
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None

    worker_bin = p.worker_path()
    worker_sha = None
    worker_proto = None
    if worker_bin.is_file() and os.access(worker_bin, os.X_OK):
        with worker_bin.open("rb") as f:
            worker_sha = hashlib.file_digest(f, "sha256").hexdigest()
        with p.NumenomicsPFN(worker_bin) as w:
            worker_proto = w.protocol

    hf_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    checkpoints: dict[str, str] = {}
    if hf_root.is_dir():
        for ckpt in sorted(hf_root.glob("models--*/snapshots/*/*")):
            if ckpt.is_file() and ckpt.suffix in {".ckpt", ".safetensors", ".pt"}:
                rel = str(ckpt.relative_to(hf_root))
                with ckpt.open("rb") as f:
                    checkpoints[rel] = hashlib.file_digest(f, "sha256").hexdigest()

    cuda_dev = None
    torch_dev = "cpu"
    if torch is not None and bool(torch.cuda.is_available()):
        cuda_dev = str(torch.cuda.get_device_name(0))
        torch_dev = "cuda" if (os.environ.get("APIN_PFN_DEVICE") or "auto").strip().lower() != "cpu" else "cpu"

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_device": torch_dev,
        "cuda_device": cuda_dev,
        "numenomics_git_sha": os.environ.get("NUMENOMICS_GIT_SHA"),
        "worker_path": str(worker_bin.name),
        "worker_sha256": worker_sha,
        "worker_protocol": worker_proto,
        "packages": pkgs,
        "checkpoints": checkpoints,
    }


def _family_metadata(reg) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for fam in p.TARGETS:
        entry = reg.get(fam)
        req, truth = p.generate_task(fam, 0)
        meta[fam] = {
            "track": "declared",
            "split": entry.split,
            "grade": entry.reference_grade,
            "binary": bool(req.binary),
            "latent": bool(req.latent),
            "has_decision": truth.decision is not None or req.spend is not None,
            "n_context": int(req.n),
            "n_queries": int(req.m),
            "feature_dim": int(req.bank[0].x.shape[1]),
        }
    for fam in p.BLIND_TARGETS:
        req, truth = p.generate_blind_task(fam, 0)
        meta[fam] = {
            "track": "blind",
            "split": "blind",
            "grade": "blind",
            "binary": bool(req.binary),
            "latent": bool(req.latent),
            "has_decision": truth.decision is not None or req.spend is not None,
            "n_context": int(req.n),
            "n_queries": int(req.m),
            "feature_dim": int(req.bank[0].x.shape[1]),
        }
    return meta


def summarize_report(
    report: p.PpdReport,
    family: str,
    split: str,
    grade: str,
    *,
    task_digests: list[str],
    include_tasks: bool = True,
) -> dict[str, Any]:
    s = report.summary()
    attempts = report.attempts
    warm_attempts = attempts[1:] if len(attempts) > 1 else attempts
    warm_ms = 1000.0 * float(np.mean([a.seconds for a in warm_attempts]))
    train_seconds = (
        float(report.artifact.train_wall_seconds or 0.0)
        if report.artifact is not None
        else 0.0
    )
    cal = report.calibration or {}
    cov = cal.get("coverage", {})
    cov90 = cov.get(0.9, cov.get("0.9"))
    if cov90 is None:
        vals = [
            a.scores.coverage.get(0.9)
            for a in attempts
            if a.scores is not None and a.scores.coverage.get(0.9) is not None
        ]
        cov90 = float(np.mean(vals)) if vals else None

    open_agg = report.open_scores()
    open_score = (
        open_agg.method_open_score.get(report.method_id)
        if open_agg is not None
        else None
    )

    cal_summary: dict[str, float | bool | None] = {}
    for key in (
        "ks",
        "w1",
        "raw_trajectory_coverage",
        "calibrated_trajectory_coverage",
        "transfer_trajectory_coverage",
    ):
        if key in cal:
            v, _ = _clean_float(cal[key], 4)
            cal_summary[key] = v
    if "conformal_guarantee" in cal:
        cal_summary["conformal_guarantee"] = bool(cal["conformal_guarantee"])

    infinite_fields: dict[str, str] = {}
    metrics: dict[str, float | None] = {}
    for out_key, src_val, digits in (
        ("train_seconds", train_seconds, 4),
        ("warm_ms", warm_ms, 3),
        ("marginal_nll", s["marginal_nll"], 4),
        ("joint_nll", s["joint_nll_per_response"], 4),
        ("excess_nll", s["excess_nll"], 4),
        ("dependence_gain", s["dependence_gain"], 4),
        ("marginal_crps", s["marginal_crps"], 4),
        ("energy", s["energy"], 4),
        ("shuffle_energy", s["shuffle_energy"], 4),
        ("prior_energy", s["prior_energy"], 4),
        ("decision_crps", s["decision_crps"], 4),
        ("decision_energy", s["decision_energy"], 4),
        ("cov90", cov90, 4),
        ("open_score", open_score, 4),
    ):
        val, inf_kind = _clean_float(src_val, digits)
        metrics[out_key] = val
        if inf_kind is not None:
            infinite_fields[out_key] = inf_kind

    divergences = [a.divergences for a in attempts if a.divergences is not None]
    contrast_details = sorted({a.detail for a in attempts if a.status == "ok" and a.detail})
    row: dict[str, Any] = {
        "family": family,
        "split": split,
        "grade": grade,
        "method": report.method_id,
        "provenance": report.artifact.provenance if report.artifact else "stateless",
        "artifact_sha256": (
            p.artifact_digest(report.artifact) if report.artifact is not None else None
        ),
        "k": len(attempts),
        "failures": report.failures,
        **metrics,
        "joint_nll_infinite": "joint_nll" in infinite_fields,
        "infinite_fields": infinite_fields,
        "calibration": cal_summary,
        "task_digests": task_digests,
    }
    if contrast_details:
        row["contrast_mode"] = contrast_details[0]
    if divergences:
        row["hmc_divergences_total"] = int(sum(divergences))
    if include_tasks:
        t_energy, _ = _clean_vector(
            [None if a.scores is None else a.scores.energy for a in attempts]
        )
        t_jnll, t_jnll_inf = _clean_vector(
            [None if a.scores is None else a.scores.joint_nll_per_response for a in attempts]
        )
        t_crps, _ = _clean_vector(
            [None if a.scores is None else a.scores.marginal_crps for a in attempts]
        )
        row["task_energy"] = t_energy
        row["task_joint_nll"] = t_jnll
        if any(t_jnll_inf):
            row["task_joint_nll_infinite"] = t_jnll_inf
        row["task_marginal_crps"] = t_crps
        if any(a.scores is not None and a.scores.decision_crps is not None for a in attempts):
            t_dcrps, _ = _clean_vector(
                [None if a.scores is None else a.scores.decision_crps for a in attempts]
            )
            row["task_decision_crps"] = t_dcrps
    return row


def _strip_tasks(row: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in row.items()
        if not k.startswith("task_") or k == "task_digests"
    }


def _run_job(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], float]:
    if torch is not None:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    method_cls = METHOD_BY_ID[job["method_id"]]
    budgets = p.Budgets(
        draws=job["draws"],
        train_tasks=job["train_tasks"],
        batch_size=16,
        train_families=tuple(job["train_families"]),
        timeout=180.0,
    )
    t0 = time.perf_counter()
    report = p.run_repeated(
        method_cls,
        (job["family"],),
        p.WorkloadSpec.repeated(job["k"]),
        budgets,
        seed=job["seed"],
        calibration_tasks=job["cal_tasks"],
    )
    row = summarize_report(
        report,
        job["family"],
        job["split"],
        job["grade"],
        task_digests=job["task_digests"],
        include_tasks=True,
    )
    return job, row, time.perf_counter() - t0


def _paired_bootstrap(
    hero_vals: list[float | None],
    peer_vals: list[float | None],
    rng: np.random.Generator,
    replicates: int = 2000,
) -> dict[str, float] | None:
    if len(hero_vals) != len(peer_vals) or not hero_vals:
        return None
    if any(v is None for v in hero_vals) or any(v is None for v in peer_vals):
        return None
    diff = np.asarray(hero_vals, dtype=float) - np.asarray(peer_vals, dtype=float)
    idx = rng.integers(0, len(diff), size=(replicates, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean_diff": round(float(diff.mean()), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
    }


def _compute_paired_intervals(
    section_rows: list[dict[str, Any]], hero: str, seed: int
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    by_fam: dict[str, dict[str, dict[str, Any]]] = {}
    for row in section_rows:
        by_fam.setdefault(row["family"], {})[row["method"]] = row
    out: list[dict[str, Any]] = []
    for fam, methods in by_fam.items():
        h = methods.get(hero)
        if h is None:
            continue
        for peer_id, peer in methods.items():
            if peer_id == hero or peer["task_digests"] != h["task_digests"]:
                continue
            entry: dict[str, Any] = {
                "family": fam,
                "hero": hero,
                "comparator": peer_id,
                "k": h["k"],
            }
            for metric, field in (
                ("energy", "task_energy"),
                ("joint_nll", "task_joint_nll"),
                ("marginal_crps", "task_marginal_crps"),
                ("decision_crps", "task_decision_crps"),
            ):
                if field in h and field in peer:
                    ci = _paired_bootstrap(h[field], peer[field], rng)
                    if ci is not None:
                        entry[metric] = ci
            out.append(entry)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=APIN_ROOT / "flywheel" / "baselines" / "pfn_ppd_sota_results.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-seed", type=int, default=42)
    parser.add_argument("--blind-seed", type=int, default=2026)
    parser.add_argument("--train-tasks", type=int, default=256)
    parser.add_argument("--blind-train-tasks", type=int, default=64)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--k-paired", type=int, default=10)
    parser.add_argument("--k-epicl", type=int, default=10)
    parser.add_argument("--k-slow-media", type=int, default=10)
    parser.add_argument("--k-blind", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    reg = load_split_registry()
    env_prov = _environment_provenance()
    if env_prov["worker_sha256"] is None:
        raise RuntimeError(
            f"Numenomics PFN worker binary not found at {p.worker_path()}; "
            "build with `cargo build --release -p numenomics-sbi --example pfn_worker`."
        )

    blind_train_fams = (
        ("pfn_nig_v1", "pfn_gp_v1")
        if "pfn_gp_v1" in p.DEV
        else ("pfn_nig_v1", "pfn_robust_v1")
    )

    # Deduplicate unique (track, family, method_id, k, seed, cal_tasks) executions
    # so shared K=10 runs on seed=42 run once and populate both `rows` and `sota_k10_rows`.
    unique_jobs: dict[tuple[str, str, int, int, int], dict[str, Any]] = {}
    full_plan: list[tuple[str, str, int, int, int]] = []
    k10_plan: list[tuple[str, str, int, int, int]] = []
    blind_plan: list[tuple[str, str, int, int, int]] = []

    digests_memo: dict[tuple[str, int, int, bool], list[str]] = {}

    def get_digests(fam: str, k: int, seed: int, blind: bool) -> list[str]:
        key = (fam, k, seed, blind)
        if key not in digests_memo:
            digests_memo[key] = _task_digests(fam, k, seed, blind=blind)
        return digests_memo[key]

    for family in p.TARGETS:
        entry = reg.get(family)
        split, grade = entry.split, entry.reference_grade
        for method in TRACK1_FULL_METHODS:
            mid = method.method_id
            if method is p.ExactBayesOracle and grade != "A":
                continue
            if method is p.EpICLRegressorAdapter and family == "pfn_glmm_v1":
                continue
            if method is p.EpICLRegressorAdapter:
                k = args.k_epicl
            elif family in SLOW_MEDIA_FAMILIES and mid in SLOW_MEDIA_IDS:
                k = args.k_slow_media
            else:
                k = args.k
            cal = 25 if mid in CALIBRATED_IDS else 0
            jkey = ("declared", family, mid, k, args.seed, cal, args.draws, args.train_tasks)
            full_plan.append(jkey)
            unique_jobs.setdefault(
                jkey,
                {
                    "jkey": jkey,
                    "blind": False,
                    "family": family,
                    "split": split,
                    "grade": grade,
                    "method_id": mid,
                    "k": k,
                    "seed": args.seed,
                    "cal_tasks": cal,
                    "draws": args.draws,
                    "train_tasks": args.train_tasks,
                    "train_families": list(p.DEV),
                    "task_digests": get_digests(family, k, args.seed, False),
                },
            )

        for method in TRACK1_PAIRED_K10_METHODS:
            mid = method.method_id
            if method is p.ExactBayesOracle and grade != "A":
                continue
            if method is p.EpICLRegressorAdapter and family == "pfn_glmm_v1":
                continue
            cal = 25 if mid in CALIBRATED_IDS else 0
            jkey = (
                "declared",
                family,
                mid,
                args.k_paired,
                args.paired_seed,
                cal,
                args.draws,
                args.train_tasks,
            )
            k10_plan.append(jkey)
            unique_jobs.setdefault(
                jkey,
                {
                    "jkey": jkey,
                    "blind": False,
                    "family": family,
                    "split": split,
                    "grade": grade,
                    "method_id": mid,
                    "k": args.k_paired,
                    "seed": args.paired_seed,
                    "cal_tasks": cal,
                    "draws": args.draws,
                    "train_tasks": args.train_tasks,
                    "train_families": list(p.DEV),
                    "task_digests": get_digests(family, args.k_paired, args.paired_seed, False),
                },
            )

    for family in p.BLIND_TARGETS:
        for method in TRACK2_BLIND_METHODS:
            mid = method.method_id
            jkey = (
                "blind",
                family,
                mid,
                args.k_blind,
                args.blind_seed,
                0,
                args.draws,
                args.blind_train_tasks,
            )
            blind_plan.append(jkey)
            unique_jobs.setdefault(
                jkey,
                {
                    "jkey": jkey,
                    "blind": True,
                    "family": family,
                    "split": "blind",
                    "grade": "blind",
                    "method_id": mid,
                    "k": args.k_blind,
                    "seed": args.blind_seed,
                    "cal_tasks": 0,
                    "draws": args.draws,
                    "train_tasks": args.blind_train_tasks,
                    "train_families": list(blind_train_fams),
                    "task_digests": get_digests(family, args.k_blind, args.blind_seed, True),
                },
            )

    ckpt_path = args.out.with_name(args.out.name + ".ckpt.json")
    completed: dict[tuple[Any, ...], dict[str, Any]] = {}
    if ckpt_path.is_file():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (
            saved.get("worker_sha256") == env_prov["worker_sha256"]
            and saved.get("worker_protocol") == env_prov["worker_protocol"]
        ):
            for entry in saved.get("entries", []):
                ekey = tuple(entry["jkey"])
                if ekey in unique_jobs:
                    completed[ekey] = entry["row"]
            print(f"Resumed {len(completed)}/{len(unique_jobs)} completed cells from {ckpt_path}", flush=True)

    def save_ckpt() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "worker_sha256": env_prov["worker_sha256"],
                    "worker_protocol": env_prov["worker_protocol"],
                    "entries": [
                        {"jkey": list(k), "row": v} for k, v in completed.items()
                    ],
                },
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(ckpt_path)

    t_all = time.perf_counter()
    pending = [j for k, j in unique_jobs.items() if k not in completed]
    seq_jobs = [j for j in pending if j["method_id"] not in EXTERNAL_IDS]
    ext_jobs = [j for j in pending if j["method_id"] in EXTERNAL_IDS]
    # Schedule longest external jobs (EpICL MMM) first to eliminate tail stragglers.
    ext_jobs.sort(
        key=lambda j: (
            0 if j["method_id"] in {"EpICL", "EpiCopula"} and j["family"] in SLOW_MEDIA_FAMILIES else 1,
            0 if j["method_id"] in {"EpICL", "EpiCopula"} else 1,
            -j["k"],
        )
    )

    print(
        f"Running {len(seq_jobs)} sequential analytical/PFN/HMC cells + "
        f"{len(ext_jobs)} external SOTA cells across {args.workers} workers...",
        flush=True,
    )

    for job in seq_jobs:
        _, row, elapsed = _run_job(job)
        completed[job["jkey"]] = row
        save_ckpt()
        j_disp = "inf" if row["joint_nll_infinite"] else str(row["joint_nll"])
        print(
            f"[Seq {len(completed):3d}/{len(unique_jobs)}] {job['family']:22s} | "
            f"{row['method']:24s} | k={row['k']:2d} fail={row['failures']} "
            f"E={row['energy']!s:>7s} jNLL={j_disp:>7s} ms={row['warm_ms']:7.2f} ({elapsed:.1f}s)",
            flush=True,
        )

    if ext_jobs:
        if args.workers <= 1:
            for job in ext_jobs:
                _, row, elapsed = _run_job(job)
                completed[job["jkey"]] = row
                save_ckpt()
                j_disp = "inf" if row["joint_nll_infinite"] else str(row["joint_nll"])
                print(
                    f"[Ext {len(completed):3d}/{len(unique_jobs)}] {job['family']:22s} | "
                    f"{row['method']:24s} | k={row['k']:2d} fail={row['failures']} "
                    f"E={row['energy']!s:>7s} jNLL={j_disp:>7s} ms={row['warm_ms']:7.2f} ({elapsed:.1f}s)",
                    flush=True,
                )
        else:
            ctx = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                futs = [pool.submit(_run_job, job) for job in ext_jobs]
                for fut in cf.as_completed(futs):
                    job, row, elapsed = fut.result()
                    completed[job["jkey"]] = row
                    save_ckpt()
                    j_disp = "inf" if row["joint_nll_infinite"] else str(row["joint_nll"])
                    print(
                        f"[Ext {len(completed):3d}/{len(unique_jobs)}] {job['family']:22s} | "
                        f"{row['method']:24s} | k={row['k']:2d} fail={row['failures']} "
                        f"E={row['energy']!s:>7s} jNLL={j_disp:>7s} ms={row['warm_ms']:7.2f} ({elapsed:.1f}s)",
                        flush=True,
                    )

    rows = [_strip_tasks(completed[k]) for k in full_plan]
    sota_k10_rows = [completed[k] for k in k10_plan]
    blind_rows = [completed[k] for k in blind_plan]

    payload = {
        "schema_version": SCHEMA_VERSION,
        "suite_id": p.SUITE_ID,
        "seed": args.seed,
        "paired_seed": args.paired_seed,
        "blind_seed": args.blind_seed,
        "train_tasks": args.train_tasks,
        "blind_train_tasks": args.blind_train_tasks,
        "draws": args.draws,
        "k_full": args.k,
        "k_paired": args.k_paired,
        "k_blind": args.k_blind,
        "declared_train_families": list(p.DEV),
        "blind_train_families": list(blind_train_fams),
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "environment": env_prov,
        "family_meta": _family_metadata(reg),
        "rows": rows,
        "sota_k10_rows": sota_k10_rows,
        "blind_rows": blind_rows,
        "paired_intervals": {
            "declared_k10_vs_numenomics_pfn": _compute_paired_intervals(
                sota_k10_rows, "NumenomicsPFN", seed=args.paired_seed
            ),
            "blind_vs_numenomics_pfn_auto": _compute_paired_intervals(
                blind_rows, "NumenomicsPFNAuto", seed=args.blind_seed
            ),
        },
    }
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_name(args.out.name + ".tmp")
    tmp_out.write_text(text, encoding="utf-8")
    tmp_out.replace(args.out)
    ckpt_path.unlink(missing_ok=True)
    print(f"Saved strict-JSON archive ({args.out.stat().st_size} bytes) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
