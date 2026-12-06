#!/usr/bin/env python3
"""End-to-end runner for apin v3 Slice 3 arenas: evidence, repeated(K), and audit.

Runs all three Slice 3 arenas with real measurements and optionally writes a markdown
report to `docs/SLICE3_REPORT.md`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.audit import (
    ALL_FAULT_FAMILIES,
    CALIBRATION_FAULT_FAMILIES,
    BayesAFLAuditor,
    HMCSMCMMDBaselineAuditor,
    build_audit_dataset,
    build_audit_targets,
    evaluate_auditor,
    format_audit_reports,
)
from apin_eval.evidence import (
    DEFAULT_EVIDENCE_BUDGETS,
    DEFAULT_EVIDENCE_RUNGS,
    build_evidence_panel,
    check_evidence_consensus,
    estimate_defensive_is_bridge_evidence,
    estimate_laplace_evidence,
    estimate_negative_control_shifted_evidence,
    estimate_tempered_smc_evidence,
    format_evidence_scorecard,
    make_logistic_regression_consensus_case,
    run_evidence_method,
    score_evidence_benchmark,
)
from apin_eval.sbi import (
    AmortizedNPESolver,
    PerDatasetSolver,
    PriorOnlyNegativeControl,
    build_amortized_families,
    build_sbi_families,
    evaluate_amortized_family,
    evaluate_sbi_family,
    format_amortized_report,
    format_sbi_report,
    meter_training,
)


def run_evidence_arena(n_replicates: int = 5) -> str:
    cert_case, cert_cons = make_logistic_regression_consensus_case()
    cases = (*build_evidence_panel(include_consensus_case=False), cert_case)
    methods = [
        ("laplace_evidence", estimate_laplace_evidence),
        ("defensive_is_bridge", estimate_defensive_is_bridge_evidence),
        ("tempered_smc", estimate_tempered_smc_evidence),
        ("neg_control_shifted", estimate_negative_control_shifted_evidence),
    ]
    subs = []
    smc_by_case: dict[str, list[float]] = {c.case_id: [] for c in cases}
    is_by_case: dict[str, list[float]] = {c.case_id: [] for c in cases}

    for r in range(n_replicates):
        for c_idx, case in enumerate(cases):
            for m_idx, (mid, mfn) in enumerate(methods):
                seed = 10_000 + r * 1000 + c_idx * 50 + m_idx
                sub = run_evidence_method(case, mid, mfn, run_id=r, seed=seed)
                subs.append(sub)
                if mid == "tempered_smc" and sub.status == "ok":
                    smc_by_case[case.case_id].append(sub.log_z_hat)
                if mid == "defensive_is_bridge" and sub.status == "ok":
                    is_by_case[case.case_id].append(sub.log_z_hat)

    card = score_evidence_benchmark(
        cases, subs, budgets=DEFAULT_EVIDENCE_BUDGETS, rungs=DEFAULT_EVIDENCE_RUNGS
    )
    out = [
        format_evidence_scorecard(card),
        "",
        "### Reference-Certifying Cross-Algorithm Consensus (`logistic_consensus_3d`)",
        f"- Qualifying runs (`{cert_cons.method_a}` vs. `{cert_cons.method_b}`): "
        f"`{cert_cons.log_z_a:.3f} ± {cert_cons.mcse_a:.3f}` vs. `{cert_cons.log_z_b:.3f} ± {cert_cons.mcse_b:.3f}` "
        f"(Abs Diff `{cert_cons.abs_diff:.4f}`, z-score `{cert_cons.z_score:.2f}`, pooled ref `{cert_cons.pooled_log_z:.3f} ± {cert_cons.pooled_mcse:.4f}`, "
        f"status `{'PASS' if cert_cons.agreed else 'FAIL'}`).",
        "",
        "### Independent Cross-Algorithm Consensus Check on Benchmark Runs (`tempered_smc` vs. `defensive_is_bridge`)",
    ]
    out.append("| Case | Ref Source | Ref log Z | SMC Mean ± SE | Bridge Mean ± SE | Abs Diff | z-score | Agreed |")
    out.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    import math
    import numpy as np

    for case in cases:
        a = np.asarray(smc_by_case[case.case_id], dtype=np.float64)
        b = np.asarray(is_by_case[case.case_id], dtype=np.float64)
        se_a = max(1e-3, float(np.std(a, ddof=1) / math.sqrt(len(a))))
        se_b = max(1e-3, float(np.std(b, ddof=1) / math.sqrt(len(b))))
        cons = check_evidence_consensus(
            case.case_id,
            "tempered_smc",
            float(np.mean(a)),
            se_a,
            "defensive_is_bridge",
            float(np.mean(b)),
            se_b,
        )
        out.append(
            f"| `{case.case_id}` | {case.reference_source} | {case.true_log_z:.3f} | {cons.log_z_a:.3f} ± {cons.mcse_a:.3f} | "
            f"{cons.log_z_b:.3f} ± {cons.mcse_b:.3f} | {cons.abs_diff:.4f} | {cons.z_score:.2f} | "
            f"{'PASS' if cons.agreed else 'FAIL'} |"
        )
    return "\n".join(out)


def run_amortized_arena(train_budget: int = 1200, n_eval: int = 40) -> str:
    families = build_amortized_families()
    sections: list[str] = []
    for f_idx, fam in enumerate(families):
        prior_ctrl, art_prior = meter_training(PriorOnlyNegativeControl, fam, train_budget=0, seed=100 + f_idx)
        per_ds, art_per = meter_training(PerDatasetSolver, fam, train_budget=0, seed=200 + f_idx)
        amort, art_amort = meter_training(AmortizedNPESolver, fam, train_budget=train_budget, seed=300 + f_idx)

        rep = evaluate_amortized_family(
            fam,
            [
                (prior_ctrl, art_prior),
                (per_ds, art_per),
                (amort, art_amort),
            ],
            n_eval=n_eval,
            infer_budget=180,
            seed=5000 + f_idx * 100,
        )
        sections.append(format_amortized_report(rep))
    return "\n\n".join(sections)


def run_sbi_arena(train_budget: int = 1200, n_eval: int = 40) -> str:
    families = build_sbi_families()
    sections: list[str] = []
    for f_idx, fam in enumerate(families):
        prior_ctrl, art_prior = meter_training(PriorOnlyNegativeControl, fam, train_budget=0, seed=1100 + f_idx)
        per_ds, art_per = meter_training(PerDatasetSolver, fam, train_budget=0, seed=1200 + f_idx)
        amort, art_amort = meter_training(AmortizedNPESolver, fam, train_budget=train_budget, seed=1300 + f_idx)

        rep = evaluate_sbi_family(
            fam,
            [
                (prior_ctrl, art_prior),
                (per_ds, art_per),
                (amort, art_amort),
            ],
            n_eval=n_eval,
            infer_budget=180,
            seed=6000 + f_idx * 100,
        )
        sections.append(format_sbi_report(rep))
    return "\n\n".join(sections)


def run_audit_arena(n_cal_clean: int = 48, n_eval_clean: int = 150, faults_per_cell: int = 3) -> str:
    targets = build_audit_targets()
    cal_cands, _, _ = build_audit_dataset(
        targets,
        n_clean=n_cal_clean,
        fault_families=CALIBRATION_FAULT_FAMILIES,
        faults_per_family_severity=2,
        n_draws=200,
        seed=8001,
        split_prefix="cal",
    )
    eval_cands, eval_mix, eval_joint_mix = build_audit_dataset(
        targets,
        n_clean=n_eval_clean,
        fault_families=ALL_FAULT_FAMILIES,
        faults_per_family_severity=faults_per_cell,
        n_draws=200,
        seed=8002,
        split_prefix="eval",
    )
    rep_mmd = evaluate_auditor(
        HMCSMCMMDBaselineAuditor(),
        targets,
        cal_cands,
        eval_cands,
        eval_mix,
        eval_clean_joint_mixture=eval_joint_mix,
        target_fpr=0.01,
        seed=9001,
    )
    rep_afl = evaluate_auditor(
        BayesAFLAuditor(),
        targets,
        cal_cands,
        eval_cands,
        eval_mix,
        eval_clean_joint_mixture=eval_joint_mix,
        target_fpr=0.01,
        seed=9002,
    )
    return format_audit_reports([rep_mmd, rep_afl])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run apin v3 Slice 3 arenas end-to-end.")
    parser.add_argument("--write-report", type=Path, default=None, help="Optional markdown report path.")
    parser.add_argument("--evidence-reps", type=int, default=5)
    parser.add_argument("--sbi-eval", type=int, default=40)
    parser.add_argument("--audit-clean", type=int, default=150)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ev_md = run_evidence_arena(n_replicates=args.evidence_reps)
    t1 = time.perf_counter()
    amort_md = run_amortized_arena(n_eval=args.sbi_eval)
    t2 = time.perf_counter()
    sbi_md = run_sbi_arena(n_eval=args.sbi_eval)
    t3 = time.perf_counter()
    aud_md = run_audit_arena(n_eval_clean=args.audit_clean)
    t4 = time.perf_counter()

    full_md = "\n".join(
        [
            "# Slice 3 Report — `evidence`, `amortized`, `sbi`, and `audit` Arenas",
            "",
            f"Executed end-to-end via `uv run python scripts/run_slice3_arenas.py` "
            f"(evidence: `{t1 - t0:.2f}s`, amortized: `{t2 - t1:.2f}s`, sbi: `{t3 - t2:.2f}s`, audit: `{t4 - t3:.2f}s`, total: `{t4 - t0:.2f}s`).",
            "",
            "---",
            "",
            "## 1. `evidence` Arena (`log Z` on Fully Normalized Targets)",
            "",
            ev_md,
            "",
            "---",
            "",
            "## 2. `amortized` Arena (Tractable-Likelihood Repeated-K Posterior Inference)",
            "",
            amort_md,
            "",
            "---",
            "",
            "## 3. `sbi` Arena (Simulator-Only Likelihood-Free Inference)",
            "",
            sbi_md,
            "",
            "---",
            "",
            "## 4. `audit` Arena (Posterior Diagnostics & Failure Detection)",
            "",
            aud_md,
            "",
        ]
    )

    print(full_md)
    if args.write_report is not None:
        args.write_report.write_text(full_md, encoding="utf-8")
        print(f"\nWrote Slice 3 report to {args.write_report}")


if __name__ == "__main__":
    main()
