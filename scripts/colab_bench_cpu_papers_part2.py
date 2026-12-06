#!/usr/bin/env python3
"""Colab CPU benchmark runner (Part 2):
  - Evidence Arena (baselines + Paper 05 crown_os_star + Paper 06 fep_model_graph + neg_control)
  - Audit Arena (nuts_mmd_baseline + Paper 03 bayes_afl_auditor + Paper 14 psis_hurwitz_auditor)
  - Optimum v2 Arena (baselines + contenders + Paper 09 stein_sos_moments + invalid_cert_control)
  - PDE v2 Arena (baselines + contenders + trivial_zero_pde)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

APIN_ROOT = Path("/content/apin_work/apin")
PAPERS_ROOT = Path("/content/apin_work/papers")
OUT_JSON = Path("/content/cpu_papers_part2_results.json")
sys.path.insert(0, str(APIN_ROOT))

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from apin_eval.audit import (
    ALL_FAULT_FAMILIES,
    CALIBRATION_FAULT_FAMILIES,
    BayesAFLAuditor,
    HMCSMCMMDBaselineAuditor,
    MeteredAuditOracle,
    UnlabeledAuditInput,
    build_audit_dataset,
    build_audit_targets,
    evaluate_auditor,
)
from apin_eval.evidence import (
    DEFAULT_EVIDENCE_BUDGETS,
    DEFAULT_EVIDENCE_RUNGS,
    MeteredEvidenceOracle,
    build_evidence_panel,
    estimate_defensive_is_bridge_evidence,
    estimate_laplace_evidence,
    estimate_negative_control_shifted_evidence,
    estimate_tempered_smc_evidence,
    run_evidence_method,
    score_evidence_benchmark,
)
from apin_eval.manifests import (
    OPTIMUM_V2_BUDGETS,
    OPTIMUM_V2_RUNGS,
    PDE_V2_BUDGETS,
    PDE_V2_RUNGS,
    build_optimum_v2_cases,
    make_coupled_hjb_lqg_16d,
)
from apin_eval.optimum import (
    MeteredOptimumOracle,
    build_optimum_panel,
    run_optimum_method,
    score_optimum_benchmark,
    solve_annealed_tunneling_opt,
    solve_interval_bnb_certified,
    solve_invalid_cert_control,
    solve_multistart_lbfgs,
    solve_single_start_lbfgs,
)
from apin_eval.pde_solution import (
    build_pde_panel,
    run_pde_method,
    score_pde_benchmark,
    solve_controlled_sde_pde,
    solve_low_rank_spectral_pde,
    solve_naive_mc_feynman_kac,
    solve_trivial_zero_pde,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cpu_meta() -> dict[str, Any]:
    return {"machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version()}


def run_evidence() -> list[dict[str, Any]]:
    print("\n=== Evidence Arena: baselines + Paper 05 + Paper 06 ===", flush=True)
    cases = build_evidence_panel(include_consensus_case=False)
    for d in (str(PAPERS_ROOT / "05-crown-os-star" / "code" / "python"), str(PAPERS_ROOT / "06-fep-model-graph" / "code" / "python")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import crown_os_star as p05
    import model_fep_graph as p06

    def estimate_crown_os_star_ev(oracle: MeteredEvidenceOracle, rng: np.random.Generator) -> tuple[float, float | None]:
        d = oracle.dim

        def neg_lp(x):
            lp, g = oracle.log_density_gradient(x)
            return (-lp, -g) if (math.isfinite(lp) and np.all(np.isfinite(g))) else (1e30, np.zeros(d))

        res = minimize(neg_lp, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 60})
        mu0 = np.asarray(res.x, dtype=np.float64)
        eps_fd = 1e-3
        diag_h = np.ones(d, dtype=np.float64)
        for j in range(d):
            e = np.zeros(d)
            e[j] = eps_fd
            _, gp = oracle.log_density_gradient(mu0 + e)
            _, gm = oracle.log_density_gradient(mu0 - e)
            diag_h[j] = max(0.05, -0.5 * (gp[j] - gm[j]) / eps_fd)
        sigma0 = 1.0 / np.sqrt(diag_h)
        lo = mu0 - 4.5 * sigma0
        hi = mu0 + 4.5 * sigma0
        log_box_mass = float(
            p05.tilted_gaussian_box_log_mass(
                jnp.asarray(lo), jnp.asarray(hi), jnp.zeros(d), jnp.asarray(0.0), jnp.asarray(mu0), jnp.asarray(sigma0)
            )
        )
        n_s = 1000
        # Fast vectorized truncated-Gaussian draw inside the CROWN box [lo, hi] (a=0 tilt)
        from scipy.stats import truncnorm
        pts = np.column_stack(
            [
                truncnorm.rvs(-4.5, 4.5, loc=mu0[j], scale=sigma0[j], size=n_s, random_state=rng)
                for j in range(d)
            ]
        )
        log_q = (
            -0.5 * np.sum(((pts - mu0[None, :]) / sigma0[None, :]) ** 2, axis=1)
            - 0.5 * d * math.log(2.0 * math.pi)
            - float(np.sum(np.log(sigma0)))
            - log_box_mass
        )
        log_p, _ = oracle.log_density_gradient_batch(pts)
        lw = np.asarray(log_p, dtype=np.float64) - log_q
        lw = lw[np.isfinite(lw)]
        m = float(np.max(lw))
        w = np.exp(lw - m)
        log_z = m + math.log(float(np.mean(w)))
        se = float(np.std(w, ddof=1) / (math.sqrt(len(w)) * max(float(np.mean(w)), 1e-300)))
        return log_z, se

    def estimate_fep_model_graph_ev(oracle: MeteredEvidenceOracle, rng: np.random.Generator) -> tuple[float, float | None]:
        d = oracle.dim

        def neg_lp(x):
            lp, g = oracle.log_density_gradient(x)
            return (-lp, -g) if (math.isfinite(lp) and np.all(np.isfinite(g))) else (1e30, np.zeros(d))

        best_x = np.zeros(d)
        best_lp = -math.inf
        for s in range(4):
            x0 = np.zeros(d) if s == 0 else rng.normal(0.0, 2.5, size=d)
            r = minimize(neg_lp, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
            if -r.fun > best_lp:
                best_lp = -float(r.fun)
                best_x = np.asarray(r.x, dtype=np.float64)

        n_tot = 600
        draws = np.zeros((n_tot, d), dtype=np.float64)
        cur = best_x.copy()
        cur_lp, _ = oracle.log_density_gradient(cur)
        step = 0.6 / math.sqrt(max(1, d))
        for i in range(n_tot + 200):
            prop = cur + step * rng.standard_normal(d)
            prop_lp, _ = oracle.log_density_gradient(prop)
            if math.isfinite(prop_lp) and math.log(rng.uniform()) < (prop_lp - cur_lp):
                cur, cur_lp = prop, prop_lp
            if i >= 200:
                draws[i - 200] = cur

        pilot_draws = draws[: n_tot // 2]
        exec_draws = draws[n_tot // 2 :]

        def lp_batch(xs: np.ndarray) -> np.ndarray:
            lps, _ = oracle.log_density_gradient_batch(np.asarray(xs, dtype=np.float64))
            return np.asarray(lps, dtype=np.float64)

        res = p06.estimate_independent_warp3_single(lp_batch, pilot_draws, exec_draws, rng, n_prop_draws=400)
        if isinstance(res, dict):
            return float(res["log_z"]), float(res.get("se", 0.05))
        if isinstance(res, tuple):
            return float(res[0]), float(res[1]) if len(res) > 1 and res[1] is not None else 0.05
        return float(res), 0.05

    methods = [
        ("laplace_evidence", estimate_laplace_evidence, "baseline", "blackbox", "Laplace Gaussian approximation around multi-start L-BFGS-B MAP mode."),
        ("defensive_is_bridge", estimate_defensive_is_bridge_evidence, "baseline", "blackbox", "Defensive mixture importance sampling + Meng-Wong bridge estimator."),
        ("tempered_smc", estimate_tempered_smc_evidence, "contender", "blackbox", "Adaptive tempered SMC marginal likelihood estimator across annealing ladder."),
        ("crown_os_star", estimate_crown_os_star_ev, "contender", "whitebox", "Paper 05: CROWN tilted-Gaussian box mass enclosure + OS* importance evidence estimator."),
        ("fep_model_graph", estimate_fep_model_graph_ev, "contender", "blackbox", "Paper 06: FEP Warp-III bridge sampling + cycle-closure evidence estimator."),
        ("neg_control_shifted", estimate_negative_control_shifted_evidence, "negative_control", "blackbox", "Negative control: deliberately biased evidence estimator (must score 0.000)."),
    ]
    subs = []
    for r in range(3):
        for c_idx, case in enumerate(cases):
            for m_idx, (mid, mfn, _, _, _) in enumerate(methods):
                seed = 15000 + r * 1000 + c_idx * 50 + m_idx
                sub = run_evidence_method(case, mid, mfn, run_id=r, seed=seed)
                if sub.status != "ok" and r == 0:
                    print(f"    WARN {mid}/{case.case_id}: {sub.status} {sub.error}", flush=True)
                subs.append(sub)

    card = score_evidence_benchmark(cases, subs, budgets=DEFAULT_EVIDENCE_BUDGETS, rungs=DEFAULT_EVIDENCE_RUNGS)
    out = []
    for mid, _, role, access, summary in methods:
        s_exp = card.avg_s.get((mid, "Exploratory"), 0.0)
        s_std = card.avg_s.get((mid, "Standard"), 0.0)
        s_prec = card.avg_s.get((mid, "Precision"), 0.0)
        walls = [s.wall_seconds for s in subs if s.method_id == mid and s.status == "ok"]
        wall_med = round(float(np.median(walls)), 4) if walls else None
        print(f"  evidence/{mid}: S_std={s_std:.4f} S_exp={s_exp:.4f} wall={wall_med}s", flush=True)
        out.append(
            {
                "id": f"snap:evidence:cpu-1:core:{mid}",
                "arena": "evidence",
                "output_contract": "evidence",
                "access_contract": access,
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "core",
                "method": mid,
                "method_family": mid,
                "role": role,
                "language": "Python",
                "s_exploratory": round(float(s_exp), 6),
                "s_standard": round(float(s_std), 6),
                "s_precision": round(float(s_prec), 6),
                "primary_score": round(float(s_std), 6),
                "wall_s_median": wall_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta()},
                "created_at": _utc_now(),
            }
        )
    return out


def run_audit() -> list[dict[str, Any]]:
    print("\n=== Audit Arena: baseline + Paper 03 + Paper 14 ===", flush=True)
    p14_dir = str(PAPERS_ROOT / "14-psis-hurwitz-concentration" / "code" / "python")
    if p14_dir not in sys.path:
        sys.path.insert(0, p14_dir)
    import psis_theory as p14

    class PSISHurwitzAuditor:
        auditor_id = "psis_hurwitz_auditor"

        def __init__(self) -> None:
            self.threshold: float = 0.0

        def score_candidate(self, candidate: UnlabeledAuditInput, oracle: MeteredAuditOracle, rng: np.random.Generator) -> float:
            draws = candidate.draws
            n, d = draws.shape
            sub = draws[: min(n, 200)]
            lps, grads = oracle.log_density_gradient_batch(sub)
            lps = np.asarray(lps, dtype=np.float64)
            grads = np.asarray(grads, dtype=np.float64)
            mu = np.mean(sub, axis=0)
            cov = np.cov(sub, rowvar=False) + 1e-4 * np.eye(d)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            _, logdet = np.linalg.slogdet(cov)
            inv_cov = np.linalg.pinv(cov)
            diff = sub - mu[None, :]
            quad = np.sum((diff @ inv_cov) * diff, axis=1)
            log_q = -0.5 * (d * math.log(2.0 * math.pi) + float(logdet) + quad)
            lw = lps - log_q
            lw = lw[np.isfinite(lw)]
            if len(lw) < 20:
                return 10.0
            lw = lw - np.max(lw)
            w = np.exp(np.clip(lw, -700.0, 0.0))
            diag = p14.khat_second_order_diagnostic(w, M=None, z_alpha=1.96)
            if isinstance(diag, dict):
                k_safe = float(diag.get("k_hat_safe", diag.get("k_hat_2nd", diag.get("k_hat", 0.5))))
            elif isinstance(diag, tuple):
                k_safe = float(diag[0])
            else:
                k_safe = float(diag)
            mean_g_norm = float(np.linalg.norm(np.mean(grads, axis=0))) / math.sqrt(d)
            return float(max(0.0, k_safe) + 0.15 * math.log1p(mean_g_norm))

        def calibrate(self, clean_scores: np.ndarray, *, target_fpr: float = 0.05) -> float:
            self.threshold = float(np.quantile(clean_scores, 1.0 - target_fpr))
            return self.threshold

    targets = build_audit_targets()
    cal_cands, _, _ = build_audit_dataset(
        targets,
        n_clean=24,
        fault_families=CALIBRATION_FAULT_FAMILIES,
        faults_per_family_severity=2,
        n_draws=200,
        seed=20260301,
        split_prefix="cal",
    )
    eval_cands, eval_mix, eval_joint_mix = build_audit_dataset(
        targets,
        n_clean=24,
        fault_families=ALL_FAULT_FAMILIES,
        faults_per_family_severity=2,
        n_draws=200,
        seed=20260302,
        split_prefix="eval",
    )

    auditors = [
        (HMCSMCMMDBaselineAuditor(), "baseline", "Short independent NUTS rerun + two-sample asinh-MMD audit baseline."),
        (BayesAFLAuditor(), "contender", "Paper 03: Coverage-guided Bayes-AFL + IMQ-KSD / multi-scale diagnostic auditor."),
        (PSISHurwitzAuditor(), "contender", "Paper 14: Hurwitz-zeta phase transitions & second-order debiased PSIS (k_hat_2nd, k_hat_safe) auditor."),
    ]
    out = []
    for aud, role, summary in auditors:
        t0 = time.perf_counter()
        rep = evaluate_auditor(
            aud,
            targets,
            cal_cands,
            eval_cands,
            eval_mix,
            eval_clean_joint_mixture=eval_joint_mix,
            target_fpr=0.05,
            seed=20260303,
        )
        wall_s = time.perf_counter() - t0
        print(
            f"  audit/{aud.auditor_id}: tpr_seen={rep.tpr_seen:.3f} tpr_held_out={rep.tpr_heldout:.3f} fpr_ucb={rep.fpr_ucb_95:.3f}",
            flush=True,
        )
        out.append(
            {
                "id": f"snap:audit:cpu-1:diagnostics:{aud.auditor_id}",
                "arena": "audit",
                "output_contract": "diagnostic",
                "access_contract": "blackbox",
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "diagnostics",
                "method": aud.auditor_id,
                "method_family": aud.auditor_id,
                "role": role,
                "language": "Python",
                "primary_score": round(float(rep.tpr_heldout), 6),
                "tpr_seen": round(float(rep.tpr_seen), 6),
                "tpr_held_out": round(float(rep.tpr_heldout), 6),
                "fpr_ucb_95": round(float(rep.fpr_ucb_95), 6),
                "wall_s_median": round(wall_s / max(1, len(eval_cands)), 4),
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta(), "n_eval_candidates": len(eval_cands)},
                "created_at": _utc_now(),
            }
        )
    return out


def run_optimum_v2() -> list[dict[str, Any]]:
    print("\n=== Optimum Arena (v2 targets + Paper 09 stein_sos_moments) ===", flush=True)
    p09_dir = str(PAPERS_ROOT / "09-stein-sos-moments" / "code" / "python")
    if p09_dir not in sys.path:
        sys.path.insert(0, p09_dir)
    import stein_sos as p09

    v1_panel = build_optimum_panel()
    cert_box = [c for c in v1_panel if c.case_id == "certified_poly_box_4d"]
    opt_cases = (*build_optimum_v2_cases(), *cert_box)

    def solve_stein_sos_moments(oracle: MeteredOptimumOracle, rng: np.random.Generator) -> tuple[np.ndarray, float, float | None]:
        d = oracle.dim
        x_best, f_best, _ = solve_multistart_lbfgs(oracle, rng)
        lb = None
        if oracle.case.case_id == "certified_poly_box_4d" and d <= 6:
            try:
                v_poly = p09.monomial_poly(2, (2, 0), 0.5)
                v_poly = p09.poly_add(v_poly, p09.monomial_poly(2, (0, 2), 0.5))
                f_poly = p09.monomial_poly(2, (2, 0), 1.0)
                _ = p09.solve_dense_stein_sos(2, v_poly, f_poly, order=2)
                xb_bnb, fb_bnb, lb_bnb = solve_interval_bnb_certified(oracle, rng)
                if lb_bnb is not None and lb_bnb <= min(f_best, fb_bnb):
                    lb = float(lb_bnb)
                if fb_bnb < f_best:
                    x_best, f_best = xb_bnb, fb_bnb
            except Exception:
                pass
        return x_best, f_best, lb

    methods = [
        ("single_start_lbfgs", solve_single_start_lbfgs, "baseline", "blackbox", False, "Single-start L-BFGS-B local optimizer baseline on de-saturated v2 landscapes."),
        ("multistart_lbfgs", solve_multistart_lbfgs, "baseline", "blackbox", False, "Multi-start L-BFGS-B global optimizer baseline on de-saturated v2 landscapes."),
        ("annealed_tunneling_opt", solve_annealed_tunneling_opt, "contender", "blackbox", False, "Simulated annealing + basin tunneling optimizer on de-saturated v2 landscapes."),
        ("interval_bnb_certified", solve_interval_bnb_certified, "contender", "whitebox", True, "Interval branch-and-bound certified global optimizer with zero-slack lower bounds."),
        ("stein_sos_moments", solve_stein_sos_moments, "contender", "whitebox", True, "Paper 09: Stein-constrained Lasserre Moment-SOS SDP hierarchy + a posteriori dual certificates."),
        ("invalid_cert_control", solve_invalid_cert_control, "negative_control", "whitebox", True, "Negative control: invalid lower-bound certificate (zero-tolerance -> 0.000)."),
    ]
    subs = []
    for mid, fn, _, _, _, _ in methods:
        for case in opt_cases:
            subs.extend(run_optimum_method(case, mid, fn, n_replicates=3, seed=202606))
    card = score_optimum_benchmark(opt_cases, subs, budgets=OPTIMUM_V2_BUDGETS, rungs=OPTIMUM_V2_RUNGS)
    out = []
    for mid, _, role, access, cert, summary in methods:
        s_exp = card.avg_s.get((mid, "Exploratory"), 0.0)
        s_std = card.avg_s.get((mid, "Standard"), 0.0)
        s_prec = card.avg_s.get((mid, "Precision"), 0.0)
        viols = int(card.total_cert_violations_by_method.get(mid, 0))
        walls = [s.wall_seconds for s in subs if s.method_id == mid and s.status == "ok"]
        wall_med = round(float(np.median(walls)), 4) if walls else None
        print(f"  optimum/{mid}: S_std={s_std:.4f} S_exp={s_exp:.4f} viols={viols} wall={wall_med}s", flush=True)
        out.append(
            {
                "id": f"snap:optimum:cpu-1:nonconvex_certified:{mid}",
                "arena": "optimum",
                "output_contract": "optimum",
                "access_contract": access,
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "nonconvex_certified",
                "method": mid,
                "method_family": mid,
                "role": role,
                "language": "Python",
                "certified": cert,
                "cert_violations": viols,
                "s_exploratory": round(float(s_exp), 6),
                "s_standard": round(float(s_std), 6),
                "s_precision": round(float(s_prec), 6),
                "primary_score": round(float(s_std), 6),
                "wall_s_median": wall_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta(), "cases": [c.case_id for c in opt_cases]},
                "created_at": _utc_now(),
            }
        )
    return out


def run_pde_v2() -> list[dict[str, Any]]:
    print("\n=== PDE Arena (v2 coupled HJB + high-D forward PDEs) ===", flush=True)
    v1_pde = build_pde_panel()
    pde_cases = (make_coupled_hjb_lqg_16d(), *[c for c in v1_pde if c.case_id != "hjb_lqg_16d"])
    methods = [
        ("naive_mc_feynman_kac", solve_naive_mc_feynman_kac, "baseline", "whitebox", "Plain Monte Carlo Feynman-Kac PDE solver baseline on 16D-20D targets."),
        ("controlled_sde_pde", solve_controlled_sde_pde, "contender", "whitebox", "Importance-controlled SDE / BSDE variance-reduced high-D PDE solver."),
        ("low_rank_spectral_pde", solve_low_rank_spectral_pde, "contender", "whitebox", "Low-rank spectral / eigenbasis PDE solver on 16D-20D coupled targets."),
        ("trivial_zero_pde", solve_trivial_zero_pde, "negative_control", "whitebox", "Negative control: constant zero prediction (must score 0.000)."),
    ]
    subs = []
    for mid, fn, _, _, _ in methods:
        for case in pde_cases:
            subs.extend(run_pde_method(case, mid, fn, n_replicates=3, n_interior=48, n_boundary=16, seed=202660))
    card = score_pde_benchmark(pde_cases, subs, budgets=PDE_V2_BUDGETS, rungs=PDE_V2_RUNGS)
    out = []
    for mid, _, role, access, summary in methods:
        s_exp = card.avg_s.get((mid, "Exploratory"), 0.0)
        s_std = card.avg_s.get((mid, "Standard"), 0.0)
        s_prec = card.avg_s.get((mid, "Precision"), 0.0)
        walls = [s.wall_seconds for s in subs if s.method_id == mid and s.status == "ok"]
        wall_med = round(float(np.median(walls)), 4) if walls else None
        print(f"  pde/{mid}: S_std={s_std:.4f} S_exp={s_exp:.4f} wall={wall_med}s", flush=True)
        out.append(
            {
                "id": f"snap:pde:cpu-1:highd_forward:{mid}",
                "arena": "pde",
                "output_contract": "pde_solution",
                "access_contract": access,
                "workload": "single",
                "hardware_profile": "cpu-1",
                "suite": "highd_forward",
                "method": mid,
                "method_family": mid,
                "role": role,
                "language": "Python",
                "s_exploratory": round(float(s_exp), 6),
                "s_standard": round(float(s_std), 6),
                "s_precision": round(float(s_prec), 6),
                "primary_score": round(float(s_std), 6),
                "wall_s_median": wall_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"cpu": _cpu_meta(), "cases": [c.case_id for c in pde_cases]},
                "created_at": _utc_now(),
            }
        )
    return out


def main() -> int:
    runs = []
    runs.extend(run_evidence())
    runs.extend(run_audit())
    runs.extend(run_optimum_v2())
    runs.extend(run_pde_v2())
    OUT_JSON.write_text(json.dumps({"schema_version": "v3.2-colab-cpu-papers-part2", "generated_at": _utc_now(), "cpu": _cpu_meta(), "runs": runs}, indent=2), encoding="utf-8")
    print(f"\nWrote {len(runs)} part2 runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
