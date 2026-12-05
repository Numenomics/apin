"""Unit & integration tests for apin v3 Slice 3: evidence, repeated(K), and audit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apin_eval.audit import (
    CALIBRATION_FAULT_FAMILIES,
    CLEAN_SAMPLERS,
    HELDOUT_FAULT_FAMILIES,
    BayesAFLAuditor,
    HMCSMCMMDBaselineAuditor,
    UnlabeledAuditInput,
    build_audit_dataset,
    build_audit_targets,
    clopper_pearson_upper,
    evaluate_auditor,
    format_audit_reports,
    generate_fault_candidate,
    make_audit_correlated_student_t_target,
    make_audit_skewed_gamma_target,
)
from apin_eval.evidence import (
    DEFAULT_EVIDENCE_BUDGETS,
    DEFAULT_EVIDENCE_RUNGS,
    EvidenceCase,
    MeteredEvidenceOracle,
    build_consensus_evidence_case,
    build_evidence_panel,
    check_evidence_consensus,
    estimate_defensive_is_bridge_evidence,
    estimate_laplace_evidence,
    estimate_negative_control_shifted_evidence,
    estimate_tempered_smc_evidence,
    format_evidence_scorecard,
    make_conjugate_blr_case,
    make_log_gamma_jacobian_case,
    make_logistic_regression_consensus_case,
    make_separated_gmm_case,
    run_evidence_method,
    score_evidence_benchmark,
)
from apin_eval.repeated import (
    AmortizedNPESolver,
    GenerativeFamily,
    PerDatasetSolver,
    PriorOnlyNegativeControl,
    evaluate_repeated_family,
    format_repeated_report,
    make_amortized_gaussian_linear_family,
    make_sbi_ar1_trajectory_family,
    make_sbi_nonlinear_summary_family,
    meter_training,
    weighted_energy_score,
    wrap_supplied_artifact,
)


# ---------------------------------------------------------------------------
# 1. Evidence arena tests
# ---------------------------------------------------------------------------


def test_evidence_case_enforces_normalized_jacobian_contract() -> None:
    def dummy(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.0, np.zeros_like(x)

    with pytest.raises(ValueError, match="propto=False"):
        EvidenceCase(case_id="bad_propto", dim=2, true_log_z=0.0, logp_grad=dummy, propto=True, jacobian=True)

    with pytest.raises(ValueError, match="jacobian=True"):
        EvidenceCase(case_id="bad_jac", dim=2, true_log_z=0.0, logp_grad=dummy, propto=False, jacobian=False)


def test_evidence_consensus_rejects_same_algorithm_and_checks_mcse() -> None:
    with pytest.raises(ValueError, match="two distinct independent algorithms"):
        check_evidence_consensus("c1", "smc", 1.0, 0.02, "smc", 1.01, 0.02)

    ok = check_evidence_consensus("c1", "defensive_is_bridge", 1.74, 0.03, "tempered_smc", 1.76, 0.04)
    assert ok.agreed is True
    assert ok.z_score < 1.0
    assert math.isclose(ok.combined_mcse, 0.05, rel_tol=1e-9)

    bad = check_evidence_consensus("c1", "laplace", 1.10, 0.02, "tempered_smc", 1.75, 0.02)
    assert bad.agreed is False
    assert bad.z_score > 10.0


def test_evidence_estimators_and_negative_control() -> None:
    cases = build_evidence_panel()
    assert len(cases) == 5

    # Exact Laplace on conjugate BLR should be machine-accurate
    blr = make_conjugate_blr_case()
    sub_lap = run_evidence_method(blr, "laplace", estimate_laplace_evidence, run_id=0, seed=11)
    assert sub_lap.status == "ok"
    assert abs(sub_lap.log_z_hat - blr.true_log_z) < 1e-4

    # Laplace on separated GMM misses one mode -> fails Standard (0.2 nats)
    gmm = make_separated_gmm_case()
    sub_lap_gmm = run_evidence_method(gmm, "laplace", estimate_laplace_evidence, run_id=0, seed=12)
    assert abs(sub_lap_gmm.log_z_hat - gmm.true_log_z) > 0.3

    # Tempered SMC and defensive IS+bridge both accurately solve the full 5-case panel
    # and agree with each other via independent cross-algorithm consensus
    subs = []
    for idx, case in enumerate(cases):
        s_smc = run_evidence_method(case, "tempered_smc", estimate_tempered_smc_evidence, run_id=0, seed=100 + idx)
        s_is = run_evidence_method(
            case, "defensive_is_bridge", estimate_defensive_is_bridge_evidence, run_id=0, seed=200 + idx
        )
        s_neg = run_evidence_method(
            case, "neg_shifted", estimate_negative_control_shifted_evidence, run_id=0, seed=300 + idx
        )
        subs.extend([s_smc, s_is, s_neg])

        assert s_smc.status == "ok" and abs(s_smc.log_z_hat - case.true_log_z) < 0.25
        assert s_is.status == "ok" and abs(s_is.log_z_hat - case.true_log_z) < 0.25
        assert s_smc.mcse is not None and s_is.mcse is not None
        cons = check_evidence_consensus(
            case.case_id,
            "tempered_smc",
            s_smc.log_z_hat,
            max(s_smc.mcse, 0.05),
            "defensive_is_bridge",
            s_is.log_z_hat,
            max(s_is.mcse, 0.05),
        )
        assert cons.agreed is True

    card = score_evidence_benchmark(cases, subs, budgets=DEFAULT_EVIDENCE_BUDGETS, rungs=DEFAULT_EVIDENCE_RUNGS)
    # Negative control (+2.5 nats shift) MUST fail every accuracy rung (1.0, 0.2, 0.05 nats)
    for rung in DEFAULT_EVIDENCE_RUNGS:
        assert card.avg_s[("neg_shifted", rung.name)] == 0.0
    assert card.avg_s[("tempered_smc", "Exploratory")] == 1.0
    assert card.avg_s[("defensive_is_bridge", "Exploratory")] == 1.0
    # Per-budget RMSE and per-run errors are retained (S4)
    for cs in card.case_summaries:
        assert len(cs.per_run_abs_errors) == cs.n_runs
        assert set(cs.rmse_by_budget.keys()) == {b.name for b in DEFAULT_EVIDENCE_BUDGETS}
        assert set(cs.completed_by_budget.keys()) == {b.name for b in DEFAULT_EVIDENCE_BUDGETS}
    md = format_evidence_scorecard(card)
    assert "Evidence S(b, r)" in md
    assert "RMSE @ b_fast" in md


def test_evidence_log_gamma_tail_and_consensus_qualified_case() -> None:
    # S1: log-Gamma tail must decay to -inf for large positive x (never infinite mass)
    lg = make_log_gamma_jacobian_case()
    lp_far, g_far = lg.logp_grad(np.array([1000.0, 0.0, 0.0]))
    assert lp_far == -math.inf and g_far[0] == -math.inf
    lp_mid, _ = lg.logp_grad(np.array([50.0, 0.0, 0.0]))
    assert lp_mid < -1e10

    ag = make_audit_skewed_gamma_target()
    lp_ag, g_ag = ag.logp_grad(np.array([1000.0, 0.0, 0.0]))
    assert lp_ag == -math.inf and g_ag[0] == -math.inf

    # S5: Non-analytical case qualified by independent cross-algorithm consensus
    cert_case, cons = make_logistic_regression_consensus_case(n_cert_runs=3)
    assert cons.agreed is True
    assert cert_case.reference_source == "cross_algorithm_consensus"
    assert cert_case.reference_mcse > 0.0
    # Mismatched case_id consensus report must be rejected
    with pytest.raises(ValueError, match="does not match target case_id"):
        build_consensus_evidence_case("wrong_case_id", cert_case.dim, cert_case.logp_grad, cons)


# ---------------------------------------------------------------------------
# 2. Repeated(K) amortized & SBI arena tests
# ---------------------------------------------------------------------------


def test_weighted_energy_score_particle_duplication_invariance() -> None:
    rng = np.random.default_rng(42)
    draws = rng.normal(0.0, 1.0, size=(30, 3))
    lw = rng.normal(0.0, 0.7, size=30)
    theta_true = np.array([0.4, -0.2, 0.8], dtype=np.float64)

    es_orig = weighted_energy_score(draws, theta_true, lw)

    # Duplicate every particle and split its weight in half (lw - log(2))
    draws_dup = np.vstack([draws, draws])
    lw_dup = np.concatenate([lw - math.log(2.0), lw - math.log(2.0)])
    es_dup = weighted_energy_score(draws_dup, theta_true, lw_dup)
    assert math.isclose(es_orig, es_dup, rel_tol=1e-12, abs_tol=1e-12)

    # Duplicate only particle 0 into 3 copies with 1/3 weight each
    draws_tri = np.vstack([draws[0:1], draws[0:1], draws])
    lw_tri = np.concatenate([[lw[0] - math.log(3.0), lw[0] - math.log(3.0), lw[0] - math.log(3.0)], lw[1:]])
    es_tri = weighted_energy_score(draws_tri, theta_true, lw_tri)
    assert math.isclose(es_orig, es_tri, rel_tol=1e-12, abs_tol=1e-12)


def test_simulator_family_enforces_no_log_density() -> None:
    sbi_fam = make_sbi_nonlinear_summary_family()
    assert sbi_fam.access == "simulator"
    assert sbi_fam.has_log_density is False
    assert sbi_fam.make_oracle is None

    with pytest.raises(ValueError, match="simulator-only"):
        GenerativeFamily(
            family_id="bad_sbi",
            theta_dim=2,
            obs_dim=2,
            access="simulator",
            sample_prior=sbi_fam.sample_prior,
            simulate=sbi_fam.simulate,
            make_oracle=lambda y: None,  # type: ignore[arg-type]
        )


def test_repeated_amortized_and_sbi_beats_prior_only_and_tracks_provenance() -> None:
    for fam in (make_amortized_gaussian_linear_family(), make_sbi_ar1_trajectory_family()):
        # S6: meter_training requires a concrete class (rejects pre-instantiated object AND closures)
        prefit = AmortizedNPESolver()
        with pytest.raises(TypeError, match="concrete RepeatedMethod class"):
            meter_training(prefit, fam, train_budget=100, seed=0)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="concrete RepeatedMethod class"):
            meter_training(lambda: prefit, fam, train_budget=100, seed=0)  # type: ignore[arg-type]

        prior_ctrl, art_prior = meter_training(PriorOnlyNegativeControl, fam, train_budget=0, seed=1)
        per_ds, art_per = meter_training(PerDatasetSolver, fam, train_budget=0, seed=2)
        amort, art_amort = meter_training(AmortizedNPESolver, fam, train_budget=800, seed=3)
        art_supplied = wrap_supplied_artifact("amortized_supplied", fam.family_id, art_amort.payload)

        assert art_amort.provenance == "trained_under_meter"
        assert art_amort.train_wall_seconds is not None and art_amort.train_wall_seconds > 0.0
        assert art_supplied.provenance == "inference_with_supplied_artifact"
        assert art_supplied.train_wall_seconds is None

        report = evaluate_repeated_family(
            fam,
            [
                (prior_ctrl, art_prior),
                (per_ds, art_per),
                (amort, art_amort),
                (amort, art_supplied),
            ],
            n_eval=24,
            infer_budget=128,
            seed=777,
        )
        by_id = {r.method_id: r for r in report.method_reports}

        # Mandatory prior-only negative control MUST lose decisively on Energy Score
        assert by_id["amortized_npe"].mean_energy_score < by_id["prior_only_control"].mean_energy_score - 0.20
        assert by_id["per_dataset_solver"].mean_energy_score < by_id["prior_only_control"].mean_energy_score - 0.20

        # S9: per-dataset particle solver omits mismatched log_q_fn; amortized & prior report it
        assert by_id["per_dataset_solver"].mean_heldout_log_q is None
        assert by_id["amortized_npe"].mean_heldout_log_q is not None
        assert by_id["prior_only_control"].mean_heldout_log_q is not None
        assert by_id["amortized_npe"].mean_heldout_log_q > by_id["prior_only_control"].mean_heldout_log_q + 0.5

        # Supplied artifact does NOT claim T_train=0
        assert by_id["amortized_supplied"].total_wall_by_k[1000] is None
        # Metered amortized beats per-dataset solver in total wall time at K=1000
        assert by_id["amortized_npe"].total_wall_by_k[1000] is not None
        assert by_id["per_dataset_solver"].total_wall_by_k[1000] is not None
        assert by_id["amortized_npe"].total_wall_by_k[1000] < by_id["per_dataset_solver"].total_wall_by_k[1000]

        md = format_repeated_report(report)
        assert "Energy Score" in md
        assert "[Diag] Cov50 / Cov90" in md


# ---------------------------------------------------------------------------
# 3. Audit arena tests
# ---------------------------------------------------------------------------


def test_clopper_pearson_upper_exact_bounds() -> None:
    # V3_SPEC Section 3.4: 0/150 gives ~1.98% 95% UCB; 1/150 exceeds 2%!
    u0 = clopper_pearson_upper(0, 150, confidence=0.95)
    u1 = clopper_pearson_upper(1, 150, confidence=0.95)
    assert abs(u0 - 0.019773) < 1e-4
    assert u0 < 0.02
    assert u1 > 0.02
    assert clopper_pearson_upper(10, 10, confidence=0.95) == 1.0


def test_correlated_marginal_shuffle_preserves_1d_marginals() -> None:
    target = make_audit_correlated_student_t_target()
    rng = np.random.default_rng(123)
    cand = generate_fault_candidate(
        target, "correlated_marginal_shuffle", "severe", candidate_id="shuf", n_draws=300, rng=rng
    )
    corr = np.corrcoef(cand.draws, rowvar=False)
    off_diag = np.abs(corr - np.eye(target.dim))
    # Joint correlation destroyed (was 0.78), while marginal scales stay near 1
    assert float(np.max(off_diag)) < 0.25
    assert np.all(np.std(cand.draws, axis=0) > 0.8)


def test_audit_enforces_heldout_fault_split_and_multi_sampler_nulls() -> None:
    targets = build_audit_targets()
    # S10: wrong_jacobian rejects targets without a defined unconstrained transform (e.g. Student-t)
    with pytest.raises(ValueError, match="defined unconstrained transform"):
        generate_fault_candidate(
            make_audit_correlated_student_t_target(),
            "wrong_jacobian",
            "moderate",
            candidate_id="bad_jac",
            n_draws=64,
            rng=np.random.default_rng(1),
        )

    # Leaking a held-out fault family into calibration MUST raise ValueError
    cal_bad, _, _ = build_audit_dataset(
        targets,
        n_clean=8,
        fault_families=("wrong_jacobian",),
        faults_per_family_severity=1,
        n_draws=120,
        seed=1,
        split_prefix="cal",
    )
    eval_cands, eval_mix, eval_jmix = build_audit_dataset(
        targets,
        n_clean=8,
        fault_families=HELDOUT_FAULT_FAMILIES,
        faults_per_family_severity=1,
        n_draws=120,
        seed=2,
        split_prefix="eval",
    )
    with pytest.raises(ValueError, match="leaked into calibration split"):
        evaluate_auditor(
            BayesAFLAuditor(), targets, cal_bad, eval_cands, eval_mix, eval_clean_joint_mixture=eval_jmix, seed=3
        )

    # Proper split: calibration uses ONLY CALIBRATION_FAULT_FAMILIES; evaluation uses both
    cal_cands, cal_mix, cal_jmix = build_audit_dataset(
        targets,
        n_clean=24,
        fault_families=CALIBRATION_FAULT_FAMILIES,
        faults_per_family_severity=1,
        n_draws=160,
        seed=10,
        split_prefix="cal",
    )
    # S2 & S7: includes NUTS + 3 other valid samplers, drawn across joint (sampler x target) mixture
    assert "nuts" in CLEAN_SAMPLERS
    assert set(cal_mix.keys()) == set(CLEAN_SAMPLERS)
    assert sum(cal_jmix.values()) == 24
    assert len([k for k, v in cal_jmix.items() if v > 0]) > len(targets)

    eval_cands2, eval_mix2, eval_jmix2 = build_audit_dataset(
        targets,
        n_clean=24,
        fault_families=CALIBRATION_FAULT_FAMILIES + HELDOUT_FAULT_FAMILIES,
        faults_per_family_severity=1,
        n_draws=160,
        seed=20,
        split_prefix="eval",
    )

    # S3: verify auditor receives strictly UnlabeledAuditInput (zero label leakage)
    seen_types: list[type] = []
    afl = BayesAFLAuditor()
    orig_score = afl.score_candidate

    def spy_score(cand: UnlabeledAuditInput, oracle, rng) -> float:
        seen_types.append(type(cand))
        assert not hasattr(cand, "is_fault")
        assert not hasattr(cand, "fault_family")
        return orig_score(cand, oracle, rng)

    afl.score_candidate = spy_score  # type: ignore[method-assign]

    rep_afl = evaluate_auditor(
        afl, targets, cal_cands, eval_cands2, eval_mix2, eval_clean_joint_mixture=eval_jmix2, target_fpr=0.02, seed=30
    )
    assert seen_types and all(t is UnlabeledAuditInput for t in seen_types)

    rep_mmd = evaluate_auditor(
        HMCSMCMMDBaselineAuditor(rerun_chains=3, rerun_warmup=8, rerun_draws=20),
        targets,
        cal_cands,
        eval_cands2,
        eval_mix2,
        eval_clean_joint_mixture=eval_jmix2,
        target_fpr=0.02,
        seed=31,
    )

    # Clean mixture & joint mixture explicitly stated
    assert rep_afl.clean_mixture == eval_mix2
    assert rep_afl.clean_joint_mixture == eval_jmix2
    assert rep_mmd.clean_mixture == eval_mix2
    assert rep_afl.fpr <= 0.15
    assert rep_mmd.fpr <= 0.15
    assert rep_afl.tpr_seen >= 0.65
    assert rep_afl.tpr_heldout >= 0.50
    assert rep_mmd.tpr_overall >= 0.45
    # Multi-probe Bayes-AFL auditor uses far fewer oracle grad evals than a full NUTS rerun
    assert rep_afl.mean_n_grad < rep_mmd.mean_n_grad

    md = format_audit_reports([rep_mmd, rep_afl])
    assert "95% CP UCB" in md
    assert "held-out" in md
    assert "joint `(sampler @ target)` mixture" in md
