"""Unified paired benchmark runner (`smoke`, `fast-gate`, `full-bench`) for `apin.pfn_suite.v2`.

Handles:
- Two strictly separated tracks: Track A (`PFN-Param`) and Track B (`PFN-Raw`)
- Cold vs warm latency metering (`cold_ms`, `warm_ms_median`, `warm_ms_p95`), peak RSS, peak VRAM (0.0 CPU)
- Honest hardware profile reporting via `apin_eval.sbi_contracts`
- Per-family TARP (with y-dependent refs!), Modrak SBC, MLP-C2ST, Energy Skill, Variogram, SW1, Bures W2
- Pillar 2 BvM scaling slopes (`bvm_rmse_slope`, `bvm_std_slope`, `saturation_n_star`, `latency_exp`)
- Pillar 3 OOD degradation curves (`audc_energy`, `ood_auroc`, `shift_cov90`)
- Strict-JSON output (`allow_nan=False`) + clean ASCII leaderboard
"""

from __future__ import annotations

import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from apin_eval import sbi_diagnostics as diag
from apin_eval.sbi_contracts import infer_effective_cpu_cores

from .cascade_ref import has_numenomics_bin
from .contracts import (
    PFNSolver,
    PosteriorTask,
    PredictiveTask,
    SUITE_SCHEMA_VERSION,
)
from .metrics import (
    TaskScore,
    compute_audc,
    compute_bvm_scaling_summary,
    compute_family_calibration,
    compute_ood_metrics,
    sanitize_json,
    score_posterior_task,
    score_predictive_task,
)
from .tasks import (
    _derive_seed,
    generate_training_tasks,
    make_banana_d8_task,
    make_blind_hetero_heavy_ppd,
    make_bvm_linear_ladder,
    make_bvm_logistic_ladder,
    make_corr_gauss_task,
    make_funnel_hier_d10_task,
    make_heavy_t_corr_d8_task,
    make_horseshoe_d16_task,
    make_lotka_volterra_task,
    make_missing_mar_d8_task,
    make_multimodal_d8_task,
    make_r3_covariate_and_confounder_ppd,
    make_r3_ood_track_a_suite,
    make_real_efron_morris_task,
    make_real_tabular_ppd_tasks,
)


@dataclass(frozen=True)
class SuitePreset:
    name: str
    k_param: int
    k_bvm: int
    k_ood: int
    n_grid_bvm: tuple[int, ...]
    train_tasks: int
    n_draws: int
    n_ref_draws: int
    compute_c2st: bool
    c2st_max_tasks: int
    include_heavy_cascade: bool
    real_datasets: tuple[str, ...]
    real_folds: int


PRESETS: dict[str, SuitePreset] = {
    "smoke": SuitePreset(
        name="smoke",
        k_param=4,
        k_bvm=3,
        k_ood=3,
        n_grid_bvm=(20, 100, 500),
        train_tasks=64,
        n_draws=128,
        n_ref_draws=256,
        compute_c2st=True,
        c2st_max_tasks=2,
        include_heavy_cascade=False,
        real_datasets=("diabetes", "yacht"),
        real_folds=2,
    ),
    "fast-gate": SuitePreset(
        name="fast-gate",
        k_param=32,
        k_bvm=8,
        k_ood=8,
        n_grid_bvm=(50, 500, 2000),
        train_tasks=256,
        n_draws=256,
        n_ref_draws=512,
        compute_c2st=True,
        c2st_max_tasks=6,
        include_heavy_cascade=True,
        real_datasets=("concrete", "diabetes", "yacht"),
        real_folds=5,
    ),
    "full-bench": SuitePreset(
        name="full-bench",
        k_param=64,
        k_bvm=16,
        k_ood=16,
        n_grid_bvm=(10, 50, 200, 1000, 5000, 10000),
        train_tasks=512,
        n_draws=512,
        n_ref_draws=1024,
        compute_c2st=True,
        c2st_max_tasks=16,
        include_heavy_cascade=True,
        real_datasets=("airfoil", "concrete", "diabetes", "energy", "yacht"),
        real_folds=5,
    ),
}


def build_benchmark_tasks(
    preset_name: str = "fast-gate",
    *,
    seed: int = 2027,
    include_cascade_tasks: bool | None = None,
) -> dict[str, Any]:
    """Deterministically materialize all Track-A & Track-B benchmark tasks for a preset.

    When `include_cascade_tasks` is `None`, defaults to `has_numenomics_bin()` so pure-Python
    CI runs cleanly while recording `cascade_tasks_included` transparently in the report.
    """
    if preset_name not in PRESETS:
        raise KeyError(f"unknown preset {preset_name!r}; choose from {list(PRESETS)}")
    use_cascade = has_numenomics_bin() if include_cascade_tasks is None else bool(include_cascade_tasks)
    p = PRESETS[preset_name]
    base_seeds = [seed + i for i in range(p.k_param)]
    bvm_seeds = [seed + 1000 + i for i in range(p.k_bvm)]
    ood_seeds = [seed + 2000 + i for i in range(p.k_ood)]

    track_a: dict[str, list[PosteriorTask]] = {
        "r1_corr_gauss_d8": [
            make_corr_gauss_task(s, d=8, cond_number=100.0, n_ref_draws=p.n_ref_draws) for s in base_seeds
        ],
        "r1_corr_gauss_d32": [
            make_corr_gauss_task(s + 50, d=32, cond_number=1e4, n_ref_draws=p.n_ref_draws)
            for s in base_seeds[: max(4, p.k_param // 2)]
        ],
        "r1_banana_d8": [
            make_banana_d8_task(s + 100, d=8, n_ref_draws=p.n_ref_draws) for s in base_seeds
        ],
        "r1_multimodal_d8": [
            make_multimodal_d8_task(s + 200, d=8, n_ref_draws=p.n_ref_draws) for s in base_seeds
        ],
    }
    if use_cascade:
        track_a["r1_funnel_hier_d10"] = [
            make_funnel_hier_d10_task(s + 300, n_ref_draws=p.n_ref_draws)
            for s in base_seeds[: max(4, min(8, p.k_param))]
        ]
        track_a["r1_heavy_t_corr_d8"] = [
            make_heavy_t_corr_d8_task(s + 400, d=8, n_ref_draws=p.n_ref_draws)
            for s in base_seeds[: max(4, min(8, p.k_param))]
        ]
    if p.include_heavy_cascade:
        if use_cascade:
            track_a["r1_horseshoe_d16"] = [
                make_horseshoe_d16_task(s + 500, d=16, n_ref_draws=p.n_ref_draws)
                for s in base_seeds[: max(4, min(6, p.k_param))]
            ]
            track_a["r1_missing_mar_d8"] = [
                make_missing_mar_d8_task(s + 600, d=8, n_ref_draws=p.n_ref_draws)
                for s in base_seeds[: max(4, min(6, p.k_param))]
            ]
            track_a["r4_real_efron_morris"] = [
                make_real_efron_morris_task(seed=seed, n_ref_draws=p.n_ref_draws)
            ]
        track_a["r4_lotka_volterra"] = [
            make_lotka_volterra_task(s + 700, n_ref_draws=p.n_ref_draws)
            for s in base_seeds[: max(2, min(4, p.k_param))]
        ]

    # Pillar 2: BvM Context-Size Scaling ladders
    bvm_linear: list[PosteriorTask] = []
    bvm_logistic: list[PosteriorTask] = []
    for s in bvm_seeds:
        bvm_linear.extend(make_bvm_linear_ladder(s, p.n_grid_bvm, d=8, n_ref_draws=p.n_ref_draws))
        bvm_logistic.extend(
            make_bvm_logistic_ladder(
                _derive_seed(s, "bvm_logistic"),
                p.n_grid_bvm,
                d=8,
                n_ref_draws=p.n_ref_draws,
                use_cascade=use_cascade,
            )
        )
    track_a["r2_bvm_linear_d8"] = bvm_linear
    track_a["r2_bvm_logistic_d8"] = bvm_logistic

    # Pillar 3b: OOD & Misspecification Track A
    track_a.update(make_r3_ood_track_a_suite(ood_seeds, n_ref_draws=p.n_ref_draws))

    # Track B: Raw-Tabular Joint PPD (Real + Missing + Heavy-Tail Hetero + OOD Shift)
    track_b: dict[str, list[PredictiveTask]] = {}
    for ds in p.real_datasets:
        track_b[f"r4_real_{ds}"] = make_real_tabular_ppd_tasks(
            ds, n_folds=p.real_folds, m_queries=16, seed=seed
        )
    track_b["r4_real_concrete_miss30"] = make_real_tabular_ppd_tasks(
        "concrete", n_folds=p.real_folds, m_queries=16, miss_rate=0.30, seed=seed + 13
    )
    track_b["r4_hetero_heavy_interact"] = [
        make_blind_hetero_heavy_ppd(_derive_seed(seed, "hetero_heavy", i))
        for i in range(max(6, p.k_param // 2))
    ]
    track_b["r3_covariate_shift"] = [
        make_r3_covariate_and_confounder_ppd(
            _derive_seed(s, "cov_shift", lvl),
            base_seed=_derive_seed(s, "cov_shift", "base"),
            kind="covariate_shift",
            shift_level=lvl,
        )
        for s in ood_seeds
        for lvl in (0.0, 1.5, 3.0)
    ]
    track_b["r3_unmodeled_confounder"] = [
        make_r3_covariate_and_confounder_ppd(
            _derive_seed(s, "confounder", lvl),
            base_seed=_derive_seed(s, "confounder", "base"),
            kind="unmodeled_confounder",
            shift_level=lvl,
        )
        for s in ood_seeds
        for lvl in (0.0, 0.5, 1.5)
    ]

    return {
        "preset": p,
        "cascade_tasks_included": use_cascade,
        "track_a": track_a,
        "track_b": track_b,
    }


def _agg_mean(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _task_view_for_solver(solver: PFNSolver, task: PosteriorTask) -> PosteriorTask:
    """Enforce strict structural zero-leakage boundary before invoking any Track-A solver."""
    if solver.access_contract in ("analytic_oracle", "likelihood_oracle"):
        return task.stripped_for_oracle()
    if solver.access_contract == "negative_control":
        return task.stripped_for_solver(keep_prior_draws=True)
    return task.stripped_for_solver(keep_prior_draws=False)


def _spot_check_density_norm(
    draws: np.ndarray,
    log_q_fn: Any,
    rng: np.random.Generator,
    *,
    n_mc: int = 2048,
) -> dict[str, Any]:
    """Verify `integral q(x) dx == 1` using an overdispersed Student-t(df=12) IS proposal."""
    try:
        mu = np.mean(draws, axis=0)
        cov = np.cov(draws, rowvar=False) if draws.shape[1] > 1 else np.array([[np.var(draws, ddof=1)]])
        d = mu.shape[0]
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        max_eig = float(np.max(eigvals)) if eigvals.size else 1.0
        eig_floor = max(1e-10, 1e-5 * max(max_eig, 1e-10))
        cov_psd = (eigvecs * np.maximum(eigvals, eig_floor)) @ eigvecs.T
        L = 1.05 * np.linalg.cholesky(cov_psd)
        df = 12.0
        L_inv = np.linalg.inv(L)
        logdet_L = float(np.sum(np.log(np.diag(L))))
        c_const = (
            math.lgamma(0.5 * (df + d))
            - math.lgamma(0.5 * df)
            - 0.5 * d * math.log(df * math.pi)
            - logdet_L
        )

        def _sample_ref_and_logp(n: int, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            z = r.normal(size=(n, d))
            chi = r.chisquare(df, size=n)
            pts = mu[None, :] + (z @ L.T) * np.sqrt(df / chi)[:, None]
            diff = (pts - mu[None, :]) @ L_inv.T
            quad = np.sum(diff * diff, axis=1)
            log_p = c_const - 0.5 * (df + d) * np.log1p(quad / df)
            return pts, log_p

        res = diag.check_density_normalization(
            log_q_fn,
            _sample_ref_and_logp,
            rng,
            n_mc=n_mc,
        )
        return {
            "integral_est": float(res.integral_est),
            "integral_se": float(res.integral_se),
            "z_score": float(res.z_score),
            "passed": bool(res.passed),
            "n_mc": int(res.n_mc),
        }
    except Exception as exc:
        return {"passed": False, "error": str(exc)}


def _summarize_task_scores(
    scores: Sequence[TaskScore],
    *,
    cal: dict[str, Any] | None = None,
    bvm: dict[str, Any] | None = None,
    ood_audc: float | None = None,
    ood_det: dict[str, Any] | None = None,
    density_norm: dict[str, Any] | None = None,
    failures: int = 0,
    total_tasks: int = 0,
    train_wall_s: float = 0.0,
) -> dict[str, Any]:
    latencies = [s.wall_ms for s in scores]
    cold_ms = latencies[0] if latencies else None
    warm = latencies[1:] if len(latencies) > 1 else latencies
    norm_failed = density_norm is not None and not bool(density_norm.get("passed", False))
    return {
        "n_ok": len(scores),
        "n_fail": failures,
        "n_total": total_tasks or (len(scores) + failures),
        "train_wall_s": train_wall_s,
        "cold_ms": cold_ms,
        "warm_ms_median": float(np.median(warm)) if warm else None,
        "warm_ms_p95": float(np.percentile(warm, 95)) if warm else None,
        "energy_score": _agg_mean([s.energy_score for s in scores]),
        "energy_skill": _agg_mean([s.energy_skill for s in scores]),
        "shuffle_energy_score": _agg_mean([s.shuffle_energy_score for s in scores]),
        "variogram_05": _agg_mean([s.variogram_05 for s in scores]),
        "shuffle_variogram_05": _agg_mean([s.shuffle_variogram_05 for s in scores]),
        # Fail-closed: unnormalized log_q_fn cannot earn joint_log_q or dependence_gain credit!
        "joint_log_q": None if norm_failed else _agg_mean([s.joint_log_q for s in scores]),
        "joint_log_q_inf_count": sum(1 for s in scores if s.joint_log_q_inf),
        "dependence_gain": None if norm_failed else _agg_mean([s.dependence_gain for s in scores]),
        "cov90_marginal": _agg_mean([s.cov90_marginal for s in scores]),
        "cov90_joint_box": _agg_mean([s.cov90_joint_box for s in scores]),
        "mean_rmse": _agg_mean([s.mean_rmse for s in scores]),
        "truth_rmse": _agg_mean([s.truth_rmse for s in scores]),
        "cov_frob_rel": _agg_mean([s.cov_frob_rel for s in scores]),
        "sliced_w1": _agg_mean([s.sliced_w1 for s in scores]),
        "bures_w2": _agg_mean([s.bures_w2 for s in scores]),
        "mlp_c2st": _agg_mean([s.mlp_c2st for s in scores]),
        "mode_recovery_tv": _agg_mean([s.mode_recovery_tv for s in scores]),
        "ref_es_mcse": _agg_mean([s.ref_es_mcse for s in scores]),
        "calibration": cal,
        "bvm_scaling": bvm,
        "ood_audc_energy": ood_audc,
        "ood_detection": ood_det,
        "density_normalization": density_norm,
    }


def evaluate_track_a(
    solvers: Sequence[PFNSolver],
    track_a_tasks: dict[str, list[PosteriorTask]],
    preset: SuitePreset,
    *,
    seed: int = 2027,
    loop_budget: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all Track-A (`PFN-Param`) solvers over identical paired tasks."""
    results: dict[str, dict[str, Any]] = {}
    train_cache: dict[str, list[PosteriorTask]] = {}

    for solver in solvers:
        if not solver.supports_param:
            continue
        mid = solver.method_id
        results[mid] = {}
        prepared: dict[str, float] = {}
        prepare_errors: dict[str, str] = {}
        id_ood_scores: dict[str, list[float | None]] = {}

        for fam_id, tasks in track_a_tasks.items():
            if not tasks:
                continue
            nom_fam = tasks[0].nominal_family_id or fam_id
            if nom_fam not in prepared and nom_fam not in prepare_errors and solver.access_contract == "amortized_in_context":
                if nom_fam not in train_cache:
                    train_cache[nom_fam] = generate_training_tasks(
                        nom_fam, preset.train_tasks, seed=seed + 100_000
                    )
                try:
                    t_info = solver.prepare(nom_fam, train_cache[nom_fam], seed=seed)
                    prepared[nom_fam] = float(t_info.get("train_wall_s", 0.0))
                except Exception as exc:
                    prepare_errors[nom_fam] = f"prepare_error: {exc}"

            if nom_fam in prepare_errors:
                summary = _summarize_task_scores([], failures=len(tasks), total_tasks=len(tasks))
                summary["status"] = prepare_errors[nom_fam]
                results[mid][fam_id] = summary
                continue

            scores: list[TaskScore] = []
            draws_for_cal: list[np.ndarray] = []
            truths_for_cal: list[np.ndarray] = []
            y_ref_for_cal: list[np.ndarray] = []
            density_norm: dict[str, Any] | None = None
            failures = 0
            fail_reason = ""

            for idx, task in enumerate(tasks):
                task_rng = np.random.default_rng(seed * 997 + idx * 17)
                solver_task = _task_view_for_solver(solver, task)
                t0 = time.perf_counter()
                try:
                    est = solver.infer_posterior(
                        solver_task, n_draws=preset.n_draws, rng=task_rng, loop_budget=loop_budget
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if est.capability != solver.capability:
                        raise ValueError(
                            f"capability mismatch: estimate={est.capability!r} != solver={solver.capability!r}"
                        )
                    if est.draws.shape[1] != task.theta_dim:
                        raise ValueError(
                            f"draws dim {est.draws.shape[1]} != theta_dim {task.theta_dim}"
                        )
                    sc = score_posterior_task(
                        task_id=task.task_id,
                        family_id=fam_id,
                        n_context=task.n_context,
                        shift_level=task.shift_level,
                        draws=est.draws,
                        theta_true=task.theta_true,
                        reference_draws=task.reference_draws,
                        reference_mean=task.reference_mean,
                        reference_cov=task.reference_cov,
                        prior_draws=task.prior_draws,
                        mode_centers=task.mode_centers,
                        log_q_fn=est.log_q_fn,
                        ood_score=est.ood_score,
                        wall_ms=wall_ms,
                        rng=np.random.default_rng(seed * 131 + idx),
                        compute_c2st=preset.compute_c2st and (idx < preset.c2st_max_tasks),
                    )
                    if (
                        density_norm is None
                        and est.capability == "normalized_posterior"
                        and est.log_q_fn is not None
                    ):
                        density_norm = _spot_check_density_norm(
                            est.draws, est.log_q_fn, np.random.default_rng(seed * 257 + idx)
                        )
                except NotImplementedError as exc:
                    failures += 1
                    fail_reason = f"unsupported: {exc}"
                    continue
                except Exception as exc:
                    failures += 1
                    fail_reason = f"error: {exc}"
                    continue
                scores.append(sc)
                # Only pool nominal shift_level == 0.0 tasks into SBC/TARP calibration
                if task.theta_true is not None and (not fam_id.startswith("r3_") or task.shift_level == 0.0):
                    draws_for_cal.append(est.draws)
                    truths_for_cal.append(task.theta_true)
                    if task.reference_mean is not None:
                        y_ref_for_cal.append(task.reference_mean)

            cal = None
            if len(draws_for_cal) >= 8 and not fam_id.startswith("r2_"):
                y_sum = np.stack(y_ref_for_cal) if len(y_ref_for_cal) == len(truths_for_cal) else None
                cal = compute_family_calibration(
                    draws_for_cal,
                    np.stack(truths_for_cal),
                    y_summaries=y_sum,
                    rng=np.random.default_rng(seed + 55),
                )

            bvm = None
            if fam_id.startswith("r2_") and scores:
                by_n: dict[int, list[TaskScore]] = {}
                for s in scores:
                    by_n.setdefault(s.n_context, []).append(s)
                ns = sorted(by_n)
                truth_rmses = [_agg_mean([x.truth_rmse for x in by_n[n]]) or float("nan") for n in ns]
                ref_rmses = [_agg_mean([x.mean_rmse for x in by_n[n]]) or float("nan") for n in ns]
                stds = [_agg_mean([x.post_mean_std for x in by_n[n]]) or float("nan") for n in ns]
                ms = [float(np.median([x.wall_ms for x in by_n[n]])) for n in ns]
                bvm = compute_bvm_scaling_summary(ns, truth_rmses, stds, ms)
                bvm_ref = compute_bvm_scaling_summary(ns, ref_rmses, stds, ms)
                bvm["bvm_ref_rmse_slope"] = bvm_ref.get("bvm_rmse_slope")

            ood_audc = None
            ood_det = None
            if fam_id.startswith("r3_") and scores:
                by_lvl: dict[float, list[TaskScore]] = {}
                for s in scores:
                    by_lvl.setdefault(s.shift_level, []).append(s)
                lvls = sorted(by_lvl)
                losses = [float(np.mean([x.energy_score for x in by_lvl[lv]])) for lv in lvls]
                ood_audc = compute_audc(lvls, losses)
                id_sc = [s.ood_score for s in scores if s.shift_level == 0.0]
                ood_sc = [s.ood_score for s in scores if s.shift_level > 0.0]
                if not id_sc and nom_fam in id_ood_scores:
                    id_sc = id_ood_scores[nom_fam]
                ood_det = compute_ood_metrics(id_sc, ood_sc)
            elif scores:
                id_ood_scores[fam_id] = [s.ood_score for s in scores]

            summary = _summarize_task_scores(
                scores,
                cal=cal,
                bvm=bvm,
                ood_audc=ood_audc,
                ood_det=ood_det,
                density_norm=density_norm,
                failures=failures,
                total_tasks=len(tasks),
                train_wall_s=prepared.get(nom_fam, 0.0),
            )
            if failures == len(tasks) and fail_reason:
                summary["status"] = fail_reason
            results[mid][fam_id] = summary
    return results


def evaluate_track_b(
    solvers: Sequence[PFNSolver],
    track_b_tasks: dict[str, list[PredictiveTask]],
    preset: SuitePreset,
    *,
    seed: int = 2027,
    loop_budget: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all Track-B (`PFN-Raw`) solvers over strictly stripped raw tabular tasks."""
    results: dict[str, dict[str, Any]] = {}
    for solver in solvers:
        if not solver.supports_raw_ppd:
            continue
        mid = solver.method_id
        results[mid] = {}
        for fam_id, tasks in track_b_tasks.items():
            scores: list[TaskScore] = []
            density_norm: dict[str, Any] | None = None
            failures = 0
            fail_reason = ""
            for idx, task in enumerate(tasks):
                task_rng = np.random.default_rng(seed * 991 + idx * 23)
                solver_task = task.stripped_for_solver()
                t0 = time.perf_counter()
                try:
                    est = solver.infer_predictive(
                        solver_task, n_draws=preset.n_draws, rng=task_rng, loop_budget=loop_budget
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if est.capability != solver.capability:
                        raise ValueError(
                            f"capability mismatch: estimate={est.capability!r} != solver={solver.capability!r}"
                        )
                    if est.draws.shape[1] != task.n_queries:
                        raise ValueError(
                            f"draws dim {est.draws.shape[1]} != n_queries {task.n_queries}"
                        )
                    assert task.y_query_true is not None
                    sc = score_predictive_task(
                        task_id=task.task_id,
                        family_id=fam_id,
                        n_context=task.n_context,
                        shift_level=task.shift_level,
                        draws=est.draws,
                        y_query_true=task.y_query_true,
                        reference_pred_draws=task.reference_pred_draws,
                        prior_pred_draws=task.prior_pred_draws,
                        joint_log_prob_fn=est.joint_log_prob_fn,
                        marginal_log_prob_fn=est.marginal_log_prob_fn,
                        ood_score=est.ood_score,
                        wall_ms=wall_ms,
                        rng=np.random.default_rng(seed * 137 + idx),
                    )
                    if (
                        density_norm is None
                        and est.capability == "normalized_posterior"
                        and est.joint_log_prob_fn is not None
                    ):
                        if est.joint_log_prob_batch_fn is not None:
                            batch_fn = est.joint_log_prob_batch_fn
                        else:
                            jfn = est.joint_log_prob_fn
                            batch_fn = lambda pts, fn=jfn: np.array(
                                [float(fn(p)) for p in pts], dtype=np.float64
                            )
                        density_norm = _spot_check_density_norm(
                            est.draws,
                            batch_fn,
                            np.random.default_rng(seed * 263 + idx),
                            n_mc=1024,
                        )
                except NotImplementedError as exc:
                    failures += 1
                    fail_reason = f"unsupported: {exc}"
                    continue
                except Exception as exc:
                    failures += 1
                    fail_reason = f"error: {exc}"
                    continue
                scores.append(sc)

            ood_audc = None
            ood_det = None
            if fam_id.startswith("r3_") and scores:
                by_lvl: dict[float, list[TaskScore]] = {}
                for s in scores:
                    by_lvl.setdefault(s.shift_level, []).append(s)
                lvls = sorted(by_lvl)
                losses = [float(np.mean([x.energy_score for x in by_lvl[lv]])) for lv in lvls]
                ood_audc = compute_audc(lvls, losses)
                id_sc = [s.ood_score for s in scores if s.shift_level == 0.0]
                ood_sc = [s.ood_score for s in scores if s.shift_level > 0.0]
                ood_det = compute_ood_metrics(id_sc, ood_sc)

            summary = _summarize_task_scores(
                scores,
                ood_audc=ood_audc,
                ood_det=ood_det,
                density_norm=density_norm,
                failures=failures,
                total_tasks=len(tasks),
            )
            if failures == len(tasks) and fail_reason:
                summary["status"] = fail_reason
            results[mid][fam_id] = summary
    return results


def evaluate_loop_scaling(
    solver: PFNSolver,
    tasks: Sequence[PosteriorTask] | Sequence[PredictiveTask],
    *,
    k_grid: Sequence[int] = (1, 2, 4, 8, 16),
    n_draws: int = 256,
    seed: int = 2027,
) -> dict[str, Any]:
    """Automated H2 test-time loop-scaling & fixed-point stability harness.

    Sweeps `loop_budget=K` across `k_grid`, recording Energy Score, Sliced W1 (Track A),
    median latency, and final fixed-point residual (`loop_residuals[-1]`), then evaluates:
    - `improves_with_depth`: ES strictly improves from `k_grid[0]` to `k_mid` (largest K <= 8)
    - `stable_at_max_k`: ES at `max(k_grid)` does not degrade by > 2% vs best seen ES
    - `residual_contracts`: final loop residual decays from `k_grid[0]` to `max(k_grid)`
    """
    if not tasks:
        raise ValueError("evaluate_loop_scaling requires at least one task")
    ks = sorted({int(k) for k in k_grid})
    if not ks or ks[0] < 1:
        raise ValueError(f"k_grid must contain positive integers, got {k_grid!r}")
    is_track_a = isinstance(tasks[0], PosteriorTask)
    per_k: list[dict[str, Any]] = []

    for k in ks:
        es_vals: list[float] = []
        sw1_vals: list[float | None] = []
        ms_vals: list[float] = []
        last_resids: list[float] = []
        n_fail = 0
        for idx, task in enumerate(tasks):
            rng = np.random.default_rng(seed * 997 + idx * 17)
            t0 = time.perf_counter()
            try:
                if is_track_a:
                    assert isinstance(task, PosteriorTask)
                    est = solver.infer_posterior(
                        _task_view_for_solver(solver, task),
                        n_draws=n_draws,
                        rng=rng,
                        loop_budget=k,
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if est.capability != solver.capability:
                        raise ValueError(f"capability mismatch: {est.capability!r} != {solver.capability!r}")
                    if est.draws.shape[1] != task.theta_dim:
                        raise ValueError(f"draws dim {est.draws.shape[1]} != theta_dim {task.theta_dim}")
                    sc = score_posterior_task(
                        task_id=task.task_id,
                        family_id=task.family_id,
                        n_context=task.n_context,
                        shift_level=task.shift_level,
                        draws=est.draws,
                        theta_true=task.theta_true,
                        reference_draws=task.reference_draws,
                        reference_mean=task.reference_mean,
                        reference_cov=task.reference_cov,
                        prior_draws=task.prior_draws,
                        mode_centers=task.mode_centers,
                        log_q_fn=est.log_q_fn,
                        ood_score=est.ood_score,
                        wall_ms=wall_ms,
                        rng=np.random.default_rng(seed * 131 + idx),
                        compute_c2st=False,
                    )
                    sw1_vals.append(sc.sliced_w1)
                else:
                    assert isinstance(task, PredictiveTask)
                    est = solver.infer_predictive(
                        task.stripped_for_solver(), n_draws=n_draws, rng=rng, loop_budget=k
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if est.capability != solver.capability:
                        raise ValueError(f"capability mismatch: {est.capability!r} != {solver.capability!r}")
                    if est.draws.shape[1] != task.n_queries:
                        raise ValueError(f"draws dim {est.draws.shape[1]} != n_queries {task.n_queries}")
                    assert task.y_query_true is not None
                    sc = score_predictive_task(
                        task_id=task.task_id,
                        family_id=task.family_id,
                        n_context=task.n_context,
                        shift_level=task.shift_level,
                        draws=est.draws,
                        y_query_true=task.y_query_true,
                        reference_pred_draws=task.reference_pred_draws,
                        prior_pred_draws=task.prior_pred_draws,
                        joint_log_prob_fn=est.joint_log_prob_fn,
                        marginal_log_prob_fn=est.marginal_log_prob_fn,
                        ood_score=est.ood_score,
                        wall_ms=wall_ms,
                        rng=np.random.default_rng(seed * 137 + idx),
                    )
                    sw1_vals.append(None)
            except Exception:
                n_fail += 1
                continue
            es_vals.append(sc.energy_score)
            ms_vals.append(wall_ms)
            if est.loop_residuals:
                last_resids.append(float(est.loop_residuals[-1]))

        per_k.append(
            {
                "k": k,
                "n_ok": len(es_vals),
                "n_fail": n_fail,
                "energy_score": float(np.mean(es_vals)) if es_vals else None,
                "sliced_w1": _agg_mean(sw1_vals),
                "warm_ms_median": float(np.median(ms_vals[1:] if len(ms_vals) > 1 else ms_vals)) if ms_vals else None,
                "last_loop_residual": float(np.mean(last_resids)) if last_resids else None,
            }
        )

    valid_rows = [row for row in per_k if row["energy_score"] is not None]
    es_seq = [float(row["energy_score"]) for row in valid_rows]
    if len(valid_rows) >= 2:
        best_es = min(es_seq)
        k_mid_idx = max((i for i, row in enumerate(valid_rows) if row["k"] <= 8), default=len(valid_rows) - 1)
        if k_mid_idx == 0:
            k_mid_idx = len(valid_rows) - 1
        improves = es_seq[k_mid_idx] < es_seq[0] - 1e-4
        stable = es_seq[-1] <= best_es * 1.02 + 1e-4
    else:
        improves = False
        stable = False
    r0 = per_k[0]["last_loop_residual"]
    r_last = per_k[-1]["last_loop_residual"]
    resid_ratio = (r_last / max(r0, 1e-12)) if (r0 is not None and r_last is not None) else None

    return sanitize_json(
        {
            "method_id": solver.method_id,
            "family_id": tasks[0].family_id,
            "n_tasks": len(tasks),
            "per_k": per_k,
            "improves_with_depth": bool(improves),
            "stable_at_max_k": bool(stable),
            "residual_ratio": resid_ratio,
            "residual_contracts": bool(resid_ratio is not None and resid_ratio < 0.1),
        }
    )


def run_suite(
    solvers: Sequence[PFNSolver],
    *,
    preset_name: str = "fast-gate",
    seed: int = 2027,
    out_json: Path | str | None = None,
    include_cascade_tasks: bool | None = None,
) -> dict[str, Any]:
    """Execute full Track-A + Track-B benchmark and emit strict-JSON report."""
    t0 = time.perf_counter()
    built = build_benchmark_tasks(
        preset_name, seed=seed, include_cascade_tasks=include_cascade_tasks
    )
    preset: SuitePreset = built["preset"]
    res_a = evaluate_track_a(solvers, built["track_a"], preset, seed=seed)
    res_b = evaluate_track_b(solvers, built["track_b"], preset, seed=seed)
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = (rss_raw / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rss_raw / 1024.0)
    payload = sanitize_json(
        {
            "schema_version": SUITE_SCHEMA_VERSION,
            "preset": preset_name,
            "seed": seed,
            "cascade_tasks_included": bool(built["cascade_tasks_included"]),
            "hardware_profile": f"cpu-{infer_effective_cpu_cores()}",
            "peak_rss_mb": peak_rss_mb,
            "peak_vram_mb": 0.0,
            "elapsed_seconds": time.perf_counter() - t0,
            "solvers": [
                {
                    "method_id": s.method_id,
                    "capability": s.capability,
                    "access_contract": s.access_contract,
                    "supports_param": s.supports_param,
                    "supports_raw_ppd": s.supports_raw_ppd,
                    "supports_log_prob": s.supports_log_prob,
                    "supports_loop_budget": s.supports_loop_budget,
                    "supports_missing_mask": s.supports_missing_mask,
                }
                for s in solvers
            ],
            "track_a": res_a,
            "track_b": res_b,
        }
    )
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def format_leaderboard(report: dict[str, Any]) -> str:
    """Compact human-readable summary of Track-A and Track-B results."""
    lines = [
        f"=== {report['schema_version']} ({report['preset']}) | {report['hardware_profile']} "
        f"| wall={report['elapsed_seconds']:.1f}s | peak_rss={report['peak_rss_mb']:.0f}MB ===",
        "",
        "--- TRACK A (PFN-Param: Multivariate Joint Posteriors, BvM Scaling, OOD) ---",
        f"{'Method':24s} {'Family':22s} {'ES':>7s} {'Skill':>6s} {'Var05':>7s} {'SW1':>6s} {'C2ST':>6s} {'Cov90':>6s} {'BvM_b':>6s} {'ms':>7s}",
    ]
    for mid, fams in report.get("track_a", {}).items():
        for fid, row in fams.items():
            if row["n_ok"] == 0:
                continue
            bvm_b = (row.get("bvm_scaling") or {}).get("bvm_rmse_slope")
            fmt = lambda v, w=6, d=3: f"{v:{w}.{d}f}" if v is not None else f"{'--':>{w}s}"
            lines.append(
                f"{mid:24s} {fid:22s} {fmt(row['energy_score'], 7)} {fmt(row['energy_skill'], 6, 2)} "
                f"{fmt(row['variogram_05'], 7)} {fmt(row['sliced_w1'], 6)} {fmt(row['mlp_c2st'], 6, 2)} "
                f"{fmt(row['cov90_marginal'], 6, 2)} {fmt(bvm_b, 6, 2)} {fmt(row['warm_ms_median'], 7, 1)}"
            )
    lines += [
        "",
        "--- TRACK B (PFN-Raw: Zero-Asymmetry Raw Tabular Joint PPD & OOD) ---",
        f"{'Method':24s} {'Family':24s} {'ES':>7s} {'Skill':>6s} {'Var05':>7s} {'jLogQ':>7s} {'DepGn':>7s} {'Cov90':>6s} {'AUDC':>7s} {'ms':>7s}",
    ]
    for mid, fams in report.get("track_b", {}).items():
        for fid, row in fams.items():
            if row["n_ok"] == 0:
                continue
            fmt = lambda v, w=7, d=3: f"{v:{w}.{d}f}" if v is not None else f"{'--':>{w}s}"
            lines.append(
                f"{mid:24s} {fid:24s} {fmt(row['energy_score'], 7)} {fmt(row['energy_skill'], 6, 2)} "
                f"{fmt(row['variogram_05'], 7)} {fmt(row['joint_log_q'], 7)} {fmt(row['dependence_gain'], 7)} "
                f"{fmt(row['cov90_marginal'], 6, 2)} {fmt(row['ood_audc_energy'], 7)} {fmt(row['warm_ms_median'], 7, 1)}"
            )
    return "\n".join(lines)
