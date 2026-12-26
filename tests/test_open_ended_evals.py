"""Regression tests for open-ended non-saturating scoring, GPU-T4 eligibility,
reversibility/stationarity gates, certified evidence/queries, SBI prior-shift/OOD,
generalized Bayes calibration, and hardened model_bench.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from apin_eval.contracts import BudgetSpec, DEFAULT_BUDGETS, DEFAULT_RUNGS, RunSubmission
from apin_eval.diagnostics import (
    compute_bulk_tail_ess,
    compute_hurwitz_psis_diagnostics,
    hurwitz_k_star_threshold,
    rank_normalized_split_rhat,
)
from apin_eval.evidence import (
    EvidenceCase,
    EvidenceGraphEdgeSubmission,
    EvidenceSubmission,
    make_highd_multimodal_t_evidence_case,
    make_model_family_graph_evidence_cases,
    run_evidence_method,
    score_evidence_benchmark,
    score_evidence_graph_edges,
)
from apin_eval.genbayes import GenBayesFit, GenBayesInput, build_genbayes_panel, evaluate_genbayes_methods
from apin_eval.gpu_t4 import GPUTelemetry, GPUWorkerResult, worker_result_to_submission
from apin_eval.gpu_targets import build_gpu_t4_targets
from apin_eval.manifests import (
    CoupledRosenbrock10DTarget,
    StiffOscillator16DTarget,
    build_coupled_rosenbrock_10d_case,
    build_stiff_oscillator_16d_case,
)
from apin_eval.open_ended import (
    OpenEndedConfig,
    aggregate_open_ended,
    check_floor_saturation,
    score_open_ended_run,
    wilson_ci,
)
from apin_eval.optimum import OptimumSubmission, make_certified_poly_box_4d, score_optimum_benchmark
from apin_eval.pde_solution import make_nonlinear_reaction_diffusion_16d, run_pde_method, score_pde_benchmark
from apin_eval.queries_arena import (
    CertifiedQuerySpec,
    QueryCase,
    QuerySubmission,
    build_queries_panel,
    score_queries_benchmark,
)
from apin_eval.sbi import (
    AmortizedNPESolver,
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    PriorOnlyNegativeControl,
    RepeatedInferenceOutput,
    evaluate_prior_shift_and_ood,
    evaluate_repeated_family,
    make_amortized_gaussian_linear_family,
    make_two_moons_family,
    meter_training,
)
from apin_eval.scorer import CaseSpec, check_case_rung_eligibility, evaluate_run, format_scorecard, score_benchmark
from apin_eval.slice0 import build_exact_bimodal_case
from apin_eval.stationarity import (
    check_exact_start_reversibility,
    check_exact_start_stationarity,
    run_verifier_invariance_gate,
)
from harness.model_bench import (
    _build_heldout_panel_cases,
    _derive_keyed_u32,
    _is_better_incumbent,
    _resolve_holdout_salt,
    compute_auarc,
)


def test_gpu_t4_all_targets_eligible_for_exploratory_and_standard_with_mmd() -> None:
    """Guard against silent GPU-T4 board collapse (previously 2/3 targets excluded at all rungs)."""
    t4_targets = build_gpu_t4_targets(scale="t4")
    exp_rung = next(r for r in DEFAULT_RUNGS if r.name == "Exploratory")
    std_rung = next(r for r in DEFAULT_RUNGS if r.name == "Standard")

    for tgt in t4_targets:
        spec = tgt.build_case_spec()
        assert spec.mmd_calibration is not None, f"{tgt.case_id} missing calibrated MMD"
        assert spec.mmd_calibration.status == "active", f"{tgt.case_id} MMD not active"
        assert check_case_rung_eligibility(spec, exp_rung) is None, f"{tgt.case_id} excluded at Exploratory"
        assert check_case_rung_eligibility(spec, std_rung) is None, f"{tgt.case_id} excluded at Standard"


def test_open_ended_breaks_ceiling_and_floor_while_gating_speed() -> None:
    cfg = OpenEndedConfig(reference_budget_s=1.0)
    # 1. Ceiling saturation broken: both clear Standard (e <= 1) fast, yet tighter & faster strictly wins
    s_base = score_open_ended_run(case_id="c1", method_id="base", run_id=0, status="ok", wall_seconds=0.20, normalized_error=0.80, config=cfg)
    s_better_acc = score_open_ended_run(case_id="c1", method_id="better_acc", run_id=0, status="ok", wall_seconds=0.20, normalized_error=0.05, config=cfg)
    s_better_spd = score_open_ended_run(case_id="c1", method_id="better_spd", run_id=0, status="ok", wall_seconds=0.01, normalized_error=0.05, config=cfg)
    assert s_better_spd.open_score > s_better_acc.open_score > s_base.open_score

    # 2. Floor dead-zone broken: both fail Standard (e > 1), yet 8x error reduction strictly improves score
    s_bad = score_open_ended_run(case_id="c1", method_id="bad", run_id=0, status="ok", wall_seconds=0.01, normalized_error=8.0, config=cfg)
    s_less_bad = score_open_ended_run(case_id="c1", method_id="less_bad", run_id=0, status="ok", wall_seconds=0.50, normalized_error=1.2, config=cfg)
    assert s_bad.speed_bits == 0.0  # fast wrong solver earns ZERO speed credit
    assert s_less_bad.speed_bits == 0.0
    assert s_less_bad.open_score > s_bad.open_score
    assert s_base.open_score > s_bad.open_score  # accurate slower beats fast wrong

    # 3. Cold vs warm tracking preserves compile-amortized signal; None stays None (S8)
    assert s_base.warm_speed_bits is None
    assert s_base.warm_open_score is None
    s_jax = score_open_ended_run(
        case_id="c1", method_id="jax", run_id=0, status="ok",
        wall_seconds=25.0, warm_wall_seconds=0.05, normalized_error=0.10, config=cfg,
    )
    assert s_jax.warm_open_score is not None and s_jax.warm_open_score > s_jax.open_score
    agg = aggregate_open_ended(("base", "jax"), {"c1": 1.0}, [s_base, s_jax], config=cfg)
    assert agg.method_warm_open_score["base"] is None
    assert agg.method_warm_open_score["jax"] is not None

    # 4. Huge finite error strictly beats crash/timeout failure_score (S17)
    s_huge = score_open_ended_run(
        case_id="c1", method_id="huge", run_id=0, status="ok", wall_seconds=0.1, normalized_error=1e20, config=cfg
    )
    s_crash = score_open_ended_run(
        case_id="c1", method_id="crash", run_id=0, status="crash", wall_seconds=0.1, normalized_error=None, config=cfg
    )
    assert s_huge.open_score > s_crash.open_score

    # 5. Wilson CI bounds valid
    lo, hi = wilson_ci(3, 4)
    assert 0.0 < lo < 0.75 < hi < 1.0

    # R2-1 & R3-1: default config separates 1e-7@1e-6s vs 1e-14@1e-9s + escalation combines MCSE & warm-only hits across replicates
    r_lo = score_open_ended_run(
        case_id="c1", method_id="m_lo", run_id=0, status="ok",
        wall_seconds=1e-6, normalized_error=1e-7, cert_valid=True, cert_width_ratio=1e-7, config=cfg,
    )
    r_hi = score_open_ended_run(
        case_id="c1", method_id="m_hi", run_id=0, status="ok",
        wall_seconds=0.5, warm_wall_seconds=1e-9, normalized_error=0.5, config=cfg,
    )
    r_hi_rep1 = score_open_ended_run(
        case_id="c1", method_id="m_hi", run_id=1, status="ok",
        wall_seconds=0.5, normalized_error=0.05, ref_mcse_ratio=0.02, config=cfg,
    )
    r_hi_exact = score_open_ended_run(
        case_id="c1", method_id="m_hi_exact", run_id=0, status="ok",
        wall_seconds=1e-9, normalized_error=1e-14, cert_valid=True, cert_width_ratio=1e-14, config=cfg,
    )
    assert r_hi_exact.open_score > r_lo.open_score
    agg_hi = aggregate_open_ended(("m_lo", "m_hi", "m_hi_exact"), {"c1": 1.0}, [r_lo, r_hi, r_hi_rep1, r_hi_exact], config=cfg)
    recs = {rec.method_id: rec for rec in check_floor_saturation(agg_hi)}
    assert "m_hi" in recs
    assert recs["m_hi"].wall_floor_hit is True  # caught warm-only timer hit in rep 0
    assert recs["m_hi"].mcse_floor_hit is True  # combined MCSE hit from rep 1 (not dropped!)
    assert recs["m_hi"].recommended_repeat_factor > 1 and recs["m_hi"].recommended_ref_resolution_factor > 1


def test_exact_start_stationarity_passes_exact_and_catches_nonreversible_drift() -> None:
    def exact_sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.standard_normal((n, 4))

    def exact_ou_kernel(x: np.ndarray, n_steps: int, rng: np.random.Generator) -> np.ndarray:
        rho = 0.85
        scale = math.sqrt(1.0 - rho * rho)
        cur = x.copy()
        for _ in range(n_steps):
            cur = rho * cur + scale * rng.standard_normal(cur.shape)
        return cur

    def broken_drift_kernel(x: np.ndarray, n_steps: int, rng: np.random.Generator) -> np.ndarray:
        # Subtle non-reversible drift + variance shrinkage
        rho = 0.85
        scale = math.sqrt(1.0 - rho * rho) * 0.85
        cur = x.copy()
        for _ in range(n_steps):
            cur = rho * cur + 0.08 + scale * rng.standard_normal(cur.shape)
        return cur

    rep_ok = check_exact_start_stationarity(
        case_id="std_normal_4d",
        exact_sampler=exact_sampler,
        kernel_advance=exact_ou_kernel,
        n_particles=128,
        n_steps=25,
        seed=42,
    )
    rep_bad = check_exact_start_stationarity(
        case_id="std_normal_4d",
        exact_sampler=exact_sampler,
        kernel_advance=broken_drift_kernel,
        n_particles=128,
        n_steps=25,
        seed=42,
    )
    assert rep_ok.passed is True
    assert rep_bad.passed is False
    assert rep_bad.p_value < 0.01

    # S4: failed stationarity_report invalidates a RunSubmission in evaluate_run
    rng = np.random.default_rng(19)
    tgt, case = build_exact_bimodal_case(weight=1.0, eval_n_draws=400, n_calib_runs=10, seed=2026)
    sub_fail = RunSubmission(
        case_id=case.case_id,
        method_id="drifted",
        run_id=0,
        wall_seconds=0.05,
        draws=tgt.sample_exact(rng, 500),
        stationarity_report=rep_bad,
    )
    ev_fail = evaluate_run(case, sub_fail, budgets=DEFAULT_BUDGETS, rungs=DEFAULT_RUNGS)
    assert ev_fail.status == "invalid"
    assert not any(ev_fail.passes.values())

    # R2-2: 90-degree Gaussian rotation passes marginal stationarity but FAILS exact-start reversibility;
    # required case-bound gate rejects missing report or wrong case_id
    def exact_2d(r: np.random.Generator, n: int) -> np.ndarray:
        return r.standard_normal((n, 2))

    def rot90_kernel(x: np.ndarray, n_steps: int, r: np.random.Generator) -> np.ndarray:
        cur = x.copy()
        for _ in range(n_steps):
            cur = np.column_stack([-cur[:, 1], cur[:, 0]])
        return cur

    rev_rot = check_exact_start_reversibility(
        case_id="std_2d", exact_sampler=exact_2d, kernel_advance=rot90_kernel, n_particles=128, n_steps=1, seed=7
    )
    assert rev_rot.passed is False and rev_rot.p_value < 0.01

    rev_ou = check_exact_start_reversibility(
        case_id="std_normal_4d", exact_sampler=exact_sampler, kernel_advance=exact_ou_kernel, n_particles=128, n_steps=1, seed=7
    )
    assert rev_ou.passed is True

    strict_case = CaseSpec(
        case_id=case.case_id,
        contract=case.contract,
        weight=case.weight,
        coord_refs=case.coord_refs,
        queries=case.queries,
        mmd_calibration=case.mmd_calibration,
        require_stationarity=True,
        require_reversibility=True,
    )
    ev_missing = evaluate_run(
        strict_case,
        RunSubmission(case_id=case.case_id, method_id="m", run_id=0, wall_seconds=0.05, draws=tgt.sample_exact(rng, 400)),
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
    )
    assert ev_missing.status == "invalid" and "missing required" in (ev_missing.error or "")

    # R3-2: required gate rejects caller-attached spoofed duck-typed object; only accepts verifier_stationarity_report
    class _SpoofedGate:
        case_id = case.case_id
        passed = True
        reversibility_passed = True
        verifier_generated = True

    ev_spoof = evaluate_run(
        strict_case,
        RunSubmission(
            case_id=case.case_id,
            method_id="m",
            run_id=0,
            wall_seconds=0.05,
            draws=tgt.sample_exact(rng, 400),
            stationarity_report=_SpoofedGate(),
        ),
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
    )
    assert ev_spoof.status == "invalid" and "missing required" in (ev_spoof.error or "")

    wrong_id_rep = run_verifier_invariance_gate(
        case_id="wrong_case_id",
        exact_sampler=exact_sampler,
        kernel_advance=exact_ou_kernel,
        require_reversibility=True,
        n_particles=64,
        n_steps_stationarity=10,
        seed=9,
    )
    ev_wrong_id = evaluate_run(
        strict_case,
        RunSubmission(
            case_id=case.case_id,
            method_id="m",
            run_id=0,
            wall_seconds=0.05,
            draws=tgt.sample_exact(rng, 400),
        ),
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
        verifier_stationarity_report=wrong_id_rep,
    )
    assert ev_wrong_id.status == "invalid" and "mismatch" in (ev_wrong_id.error or "")


def test_gpu_t4_independent_mmd_calibration_and_worker_forwarding() -> None:
    """S8 & S14: independent IS MMD pools reject shifted defects & worker forwards chains/warm time."""
    smoke_targets = build_gpu_t4_targets(scale="smoke")
    rng = np.random.default_rng(123)
    for tgt in smoke_targets[:2]:
        spec = tgt.build_case_spec()
        assert spec.mmd_calibration is not None and spec.mmd_calibration.status == "active"
        # Independent clean draws should pass Standard; shifted draws should fail MMD gate
        if hasattr(tgt, "_sample_independent_is_pool"):
            clean_draws = tgt._sample_independent_is_pool(n_out=256, rng=rng)
            sd = np.array([c.sd for c in spec.coord_refs], dtype=np.float64)
        else:
            clean_draws = tgt._sample_independent_hier_pool(n_out=256, rng=rng)
            sd = np.array([c.sd for c in spec.coord_refs], dtype=np.float64)
        shifted_draws = clean_draws + 0.8 * sd[None, :]
        ev_clean = evaluate_run(
            spec,
            RunSubmission(case_id=spec.case_id, method_id="clean", run_id=0, wall_seconds=0.1, draws=clean_draws),
            budgets=DEFAULT_BUDGETS,
            rungs=DEFAULT_RUNGS,
        )
        ev_bad = evaluate_run(
            spec,
            RunSubmission(case_id=spec.case_id, method_id="bad", run_id=0, wall_seconds=0.1, draws=shifted_draws),
            budgets=DEFAULT_BUDGETS,
            rungs=DEFAULT_RUNGS,
        )
        assert ev_clean.mmd is not None and ev_bad.mmd is not None
        assert ev_bad.mmd > ev_clean.mmd
        assert ev_bad.mmd > spec.mmd_calibration.threshold

    # S8: GPUWorkerResult forwards chains and warm_wall_seconds
    chains = np.zeros((2, 10, 4), dtype=np.float64)
    dummy_tel = GPUTelemetry(
        gpu_present=False,
        gpu_name=None,
        vram_total_mb=None,
        vram_used_mb=None,
        sm_clock_mhz=None,
        throttle_reasons=None,
        driver_version=None,
        python_version="3.13",
        platform_str="linux",
        jax_version=None,
        blackjax_version=None,
        is_t4=False,
    )
    wres = GPUWorkerResult(
        case_id="c",
        method_id="m",
        run_id=0,
        pair_index=0,
        pair_order_label="AB",
        precision_mode="fp32",
        effective_dtype="float32",
        accumulation_dtype="float32",
        parent_wall_seconds=5.0,
        worker_compile_and_run_seconds=4.5,
        outcome="ok",
        telemetry=dummy_tel,
        draws=chains.reshape(-1, 4),
        chains=chains,
        warm_wall_seconds=0.25,
    )
    sub = worker_result_to_submission(wres)
    assert sub is not None
    assert sub.warm_wall_seconds == 0.25
    assert sub.chains is not None and sub.chains.shape == (2, 10, 4)


@pytest.mark.parametrize(
    ("rho", "n", "step", "bulk", "tail", "rhat"),
    [
        (0.0, 1000, 0.0, 3926.11690436, 4027.69394735, 1.00033784264),
        (0.99, 1000, 0.0, 12.2429533183, 40.8955771662, 1.2395919828),
        (-0.5, 1000, 0.0, 12846.5690214, 3383.59284928, 1.00099488526),
        (0.9, 501, 0.0, 86.1097147797, 243.720804069, 1.03604694433),
        (0.6, 1000, 0.5, 1030.31345078, 2022.60047919, 1.00454549526),
    ],
)
def test_diagnostics_match_the_posterior_r_package(
    rho: float, n: int, step: float, bulk: float, tail: float, rhat: float
) -> None:
    """Reference values: `ess_bulk`, `ess_tail` and `rhat` of stan-dev/posterior 1.8.1."""
    x = np.random.default_rng(0).normal(size=(4, n))
    for t in range(1, n):
        x[:, t] += rho * x[:, t - 1]
    if step:
        x = np.floor(x / step) * step  # ties at the tail quantiles
    ess = compute_bulk_tail_ess(x[..., None])
    got = (ess.min_ess_bulk, ess.min_ess_tail, rank_normalized_split_rhat(x[..., None]).max_rhat)
    assert got == pytest.approx((bulk, tail, rhat), rel=1e-9)


def test_live_diagnostics_wired_into_scorer_and_sample_size_k_star() -> None:
    # Paper 14 sample-size-dependent frontier k*(S) is strictly monotone in S
    k_small = hurwitz_k_star_threshold(108)
    k_med = hurwitz_k_star_threshold(384)
    k_large = hurwitz_k_star_threshold(10_000)
    assert k_small < 0.65 < k_med < k_large < 0.85

    # Stuck chains return 0.0 bulk and tail ESS (never NaN); tied chains use average ranks (S15)
    stuck = np.ones((4, 100, 3), dtype=np.float64)
    ess_stuck = compute_bulk_tail_ess(stuck)
    assert ess_stuck.min_ess_bulk == 0.0
    assert ess_stuck.min_ess_tail == 0.0

    # Extreme dominant importance weight must not overflow exp() in Hurwitz PSIS (S16 & R2-13)
    dom_lw = np.zeros(200, dtype=np.float64)
    dom_lw[0] = 1000.0
    psis_dom = compute_hurwitz_psis_diagnostics(dom_lw)
    assert psis_dom.reliability_tier == "fail"
    assert psis_dom.exceeds_k_star is True
    assert not math.isfinite(psis_dom.k_hat)

    # R2-13: finite dominant collapse (98 zeros, 1e-10, 699) must emit ZERO warnings and report fail/exceeds_k_star
    import warnings

    fin_dom_lw = np.zeros(100, dtype=np.float64)
    fin_dom_lw[0] = 1e-10
    fin_dom_lw[1] = 699.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        psis_fin = compute_hurwitz_psis_diagnostics(fin_dom_lw)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert psis_fin.reliability_tier == "fail"
    assert psis_fin.exceeds_k_star is True

    # R3-11: single finite log weight with remaining -inf weights MUST report fail/exceeds_k_star (not raise)
    one_finite_lw = np.full(100, -np.inf, dtype=np.float64)
    one_finite_lw[0] = 0.0
    psis_one = compute_hurwitz_psis_diagnostics(one_finite_lw)
    assert psis_one.reliability_tier == "fail"
    assert psis_one.exceeds_k_star is True
    assert not math.isfinite(psis_one.k_hat)

    # R2-14: rank ESS is strictly scale-invariant (scaling by 1e-16 preserves exact bulk/tail ESS)
    rng = np.random.default_rng(7)
    iid = rng.standard_normal((4, 200, 3))
    ess_iid = compute_bulk_tail_ess(iid)
    ess_tiny = compute_bulk_tail_ess(iid * 1e-16)
    assert ess_iid.min_ess_bulk > 400.0
    assert ess_iid.min_ess_tail > 300.0
    assert ess_tiny.min_ess_bulk == pytest.approx(ess_iid.min_ess_bulk, rel=1e-9)
    assert ess_tiny.min_ess_tail == pytest.approx(ess_iid.min_ess_tail, rel=1e-9)

    # Score benchmark wires PSIS, ESS, Rhat, Wilson CIs, and OpenEndedSummary live
    tgt, case = build_exact_bimodal_case(weight=1.0, eval_n_draws=600, n_calib_runs=12, seed=2026)
    draws = tgt.sample_exact(rng, 800)
    chains = np.stack([tgt.sample_exact(rng, 200) for _ in range(4)], axis=0)
    lw = rng.normal(0.0, 0.2, size=800)
    sub = RunSubmission(
        case_id=case.case_id,
        method_id="exact_ref",
        run_id=0,
        wall_seconds=0.05,
        warm_wall_seconds=0.01,
        draws=draws,
        log_weights=lw,
        chains=chains,
        oracle_counts={"n_grad": 500},
    )
    report = score_benchmark([case], [sub], budgets=DEFAULT_BUDGETS, rungs=DEFAULT_RUNGS)
    ev = report.evaluated_runs[0]
    assert ev.psis_k_hat is not None and math.isfinite(ev.psis_k_hat)
    assert ev.min_ess_bulk is not None and ev.min_ess_bulk > 100.0
    assert ev.min_ess_tail is not None and ev.min_ess_tail > 100.0
    assert ev.max_split_rhat is not None and ev.max_split_rhat < 1.1
    assert report.open_ended is not None
    assert report.open_ended.method_open_score["exact_ref"] > 0.5
    assert ("exact_ref", case.case_id, "b_std", "Standard") in report.case_pass_ci
    # R2-1: format_scorecard exposes the continuous open-ended ranking table
    md_card = format_scorecard(report)
    assert "Open-Ended Continuous Ranking" in md_card

    # R2-9: when ALL cases are Standard-excluded, open_ended is None (never awards speed credit)
    from apin_eval.metrics import CoordinateRef

    noisy_spec = CaseSpec(
        case_id="too_noisy_for_std",
        contract=case.contract,
        weight=1.0,
        coord_refs=(
            CoordinateRef(name="x.0", mean=0.0, sd=1.0, mean_mcse=0.5, spread_mcse=0.5, tail_mcse=0.5),
        ),
    )
    noisy_rep = score_benchmark(
        [noisy_spec],
        [RunSubmission(case_id="too_noisy_for_std", method_id="m", run_id=0, wall_seconds=0.001, draws=rng.standard_normal((200, 1)))],
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
    )
    assert noisy_rep.open_ended is None

    # S7: failing MMD gate withholds open_ended speed credit even when 1D marginals match
    stiff_pcase = build_stiff_oscillator_16d_case(eval_n_draws=400, n_calib_runs=10, seed=3350)
    diag_draws = stiff_pcase.target.sample_exact(rng, 600, diagonal_only=True)
    sub_diag = RunSubmission(
        case_id=stiff_pcase.case_id,
        method_id="diag_only",
        run_id=0,
        wall_seconds=0.001,
        draws=diag_draws,
    )
    rep_diag = score_benchmark([stiff_pcase.case_spec], [sub_diag], budgets=DEFAULT_BUDGETS, rungs=DEFAULT_RUNGS)
    assert rep_diag.open_ended is not None
    assert rep_diag.open_ended.run_scores[0].speed_bits == 0.0


def test_stiff_oscillator_rejects_stiff_eigenmode_collapse() -> None:
    """S9: collapsing the lambda=1e6 stiff eigendirection MUST fail Exploratory and Standard."""
    pcase = build_stiff_oscillator_16d_case(eval_n_draws=400, n_calib_runs=10, seed=3350)
    rng = np.random.default_rng(77)
    exact_draws = pcase.target.sample_exact(rng, 600)
    collapsed_draws = pcase.target.sample_exact(rng, 600, collapse_stiff_k=1)

    ev_ok = evaluate_run(
        pcase.case_spec,
        RunSubmission(case_id=pcase.case_id, method_id="exact", run_id=0, wall_seconds=0.05, draws=exact_draws),
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
    )
    ev_collapsed = evaluate_run(
        pcase.case_spec,
        RunSubmission(case_id=pcase.case_id, method_id="collapsed", run_id=0, wall_seconds=0.05, draws=collapsed_draws),
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
    )
    assert ev_ok.passes[("b_std", "Standard")] is True
    assert ev_collapsed.passes[("b_std", "Standard")] is False
    assert ev_collapsed.passes[("b_std", "Exploratory")] is False


def test_certified_evidence_optimum_and_queries_reward_tightness_and_fail_unsound() -> None:
    # 1. Evidence certified bounds + 4-tuple/dict return (S10) + consensus skip (S11) + graph cycle closure (S12)
    graph_cases = make_model_family_graph_evidence_cases()
    c0 = graph_cases[0]

    # S10 & R2-15: run_evidence_method accepts 2-tuple, 4-tuple, and dict returns,
    # ignores self-reported warm_wall_seconds, and only sets warm_wall_seconds via trusted repeat
    sub_2 = run_evidence_method(c0, "m2", lambda o, r: (c0.true_log_z, 0.01), run_id=0, seed=1)
    sub_4 = run_evidence_method(
        c0, "m4", lambda o, r: (c0.true_log_z, 0.01, c0.true_log_z - 0.02, c0.true_log_z + 0.02), run_id=0, seed=1
    )
    sub_d = run_evidence_method(
        c0,
        "md",
        lambda o, r: {
            "log_z_hat": c0.true_log_z,
            "mcse": 0.01,
            "log_z_lb": c0.true_log_z - 0.05,
            "log_z_ub": c0.true_log_z + 0.05,
            "warm_wall_seconds": 0.0,
        },
        run_id=0,
        seed=1,
    )
    sub_warm = run_evidence_method(
        c0, "mw", lambda o, r: (c0.true_log_z, 0.01), run_id=0, seed=1, measure_warm_repeat=True
    )
    # R3-12: warm repeat raising or returning NaN preserves valid cold run with warm_wall_seconds=None
    warm_calls = {"n": 0}

    def _flaky_warm(o, r):
        warm_calls["n"] += 1
        if warm_calls["n"] == 1:
            return c0.true_log_z, 0.01
        raise RuntimeError("warm failed")

    sub_warm_err = run_evidence_method(c0, "mwe", _flaky_warm, run_id=0, seed=1, measure_warm_repeat=True)
    nan_calls = {"n": 0}

    def _nan_warm(o, r):
        nan_calls["n"] += 1
        return (c0.true_log_z if nan_calls["n"] == 1 else float("nan")), 0.01

    sub_warm_nan = run_evidence_method(c0, "mwn", _nan_warm, run_id=0, seed=1, measure_warm_repeat=True)
    assert sub_2.log_z_lb is None and sub_2.status == "ok"
    assert sub_4.log_z_lb == pytest.approx(c0.true_log_z - 0.02)
    assert sub_d.warm_wall_seconds is None  # self-reported 0.0 ignored
    assert sub_warm.warm_wall_seconds is not None and sub_warm.warm_wall_seconds >= 0.0
    assert sub_warm_err.status == "ok" and sub_warm_err.warm_wall_seconds is None
    assert sub_warm_nan.status == "ok" and sub_warm_nan.warm_wall_seconds is None

    subs = [
        EvidenceSubmission(case_id=c0.case_id, method_id="tight_cert", run_id=0, wall_seconds=0.1, log_z_hat=c0.true_log_z, log_z_lb=c0.true_log_z - 0.01, log_z_ub=c0.true_log_z + 0.01),
        EvidenceSubmission(case_id=c0.case_id, method_id="loose_cert", run_id=0, wall_seconds=0.1, log_z_hat=c0.true_log_z, log_z_lb=c0.true_log_z - 2.0, log_z_ub=c0.true_log_z + 2.0),
        EvidenceSubmission(case_id=c0.case_id, method_id="unsound_cert", run_id=0, wall_seconds=0.1, log_z_hat=c0.true_log_z, log_z_lb=c0.true_log_z + 0.01, log_z_ub=c0.true_log_z + 0.05),
    ]
    ev_card = score_evidence_benchmark([c0], subs)
    assert ev_card.cert_violations_by_method["unsound_cert"] == 1
    assert ev_card.avg_s[("unsound_cert", "Exploratory")] == 0.0
    assert ev_card.open_ended is not None
    assert ev_card.open_ended.method_open_score["tight_cert"] > ev_card.open_ended.method_open_score["loose_cert"]
    assert ev_card.open_ended.method_open_score["unsound_cert"] < -5.0

    # S11 & R2-9: noisy consensus target skips zero-slack cert violation & Standard-excluded evidence returns open_ended=None
    noisy_case = EvidenceCase(
        case_id="noisy_consensus",
        dim=c0.dim,
        true_log_z=c0.true_log_z,
        logp_grad=c0.logp_grad,
        reference_source="cross_algorithm_consensus",
        reference_mcse=0.10,  # 4*0.10 = 0.40 > Standard(0.20) => excluded from Standard
    )
    noisy_sub = EvidenceSubmission(
        case_id=noisy_case.case_id,
        method_id="cert_on_noisy",
        run_id=0,
        wall_seconds=0.1,
        log_z_hat=c0.true_log_z,
        log_z_lb=c0.true_log_z + 0.01,
        log_z_ub=c0.true_log_z + 0.02,
    )
    noisy_card = score_evidence_benchmark([noisy_case], [noisy_sub])
    assert noisy_card.cert_violations_by_method["cert_on_noisy"] == 0
    assert noisy_card.open_ended is None  # R2-9: no Standard-eligible cases => no ranked open_ended

    # Consensus target still Standard-eligible (mcse=0.02) skips cert_bits
    mild_noisy = EvidenceCase(
        case_id="mild_consensus",
        dim=c0.dim,
        true_log_z=c0.true_log_z,
        logp_grad=c0.logp_grad,
        reference_source="cross_algorithm_consensus",
        reference_mcse=0.02,
    )
    mild_card = score_evidence_benchmark(
        [mild_noisy],
        [
            EvidenceSubmission(
                case_id="mild_consensus",
                method_id="cert_on_mild",
                run_id=0,
                wall_seconds=0.1,
                log_z_hat=c0.true_log_z,
                log_z_lb=c0.true_log_z - 0.001,
                log_z_ub=c0.true_log_z + 0.001,
            )
        ],
    )
    assert mild_card.open_ended is not None
    assert mild_card.open_ended.run_scores[0].cert_bits == 0.0

    # S12 & R2-6: graph scoring enumerates all 7 distinct cycles (4 triangles + 3 4-cycles including 0->1->3->2),
    # breaks identical-edge-error ties via cycle closure, and penalizes incomplete single-edge submissions!
    consistent_edges: list[EvidenceGraphEdgeSubmission] = []
    inconsistent_edges: list[EvidenceGraphEdgeSubmission] = []
    for i in range(len(graph_cases)):
        for j in range(i + 1, len(graph_cases)):
            ci, cj = graph_cases[i], graph_cases[j]
            true_d = cj.true_log_z - ci.true_log_z
            # Both have identical edge abs error 0.1 on every edge, but consistent shifts potentials
            # coherently (holonomy 0) while inconsistent uses non-conservative signs (holonomy > 0)!
            pot = (0.0, 0.0, 0.1, 0.1)
            c_val = true_d + (pot[j] - pot[i])
            consistent_edges.append(
                EvidenceGraphEdgeSubmission(
                    method_id="consistent", src_case_id=ci.case_id, dst_case_id=cj.case_id, delta_log_z_hat=c_val, wall_seconds=0.1
                )
            )
            inc_bias = 0.1 if (i, j) in {(0, 2), (1, 3)} else (-0.1 if (i, j) in {(0, 3), (1, 2)} else 0.0)
            inconsistent_edges.append(
                EvidenceGraphEdgeSubmission(
                    method_id="inconsistent", src_case_id=ci.case_id, dst_case_id=cj.case_id, delta_log_z_hat=true_d + inc_bias, wall_seconds=0.1
                )
            )
    single_edge = [
        EvidenceGraphEdgeSubmission(
            method_id="incomplete_one_edge",
            src_case_id=graph_cases[0].case_id,
            dst_case_id=graph_cases[1].case_id,
            delta_log_z_hat=graph_cases[1].true_log_z - graph_cases[0].true_log_z,
            wall_seconds=0.01,
        )
    ]
    gcard = score_evidence_graph_edges(graph_cases, [*consistent_edges, *inconsistent_edges, *single_edge])
    # All 7 distinct simple cycles on K_4 (4 triangles + 3 four-cycles including 0->1->3->2)
    cons_cycles = [r.cycle for r in gcard.cycle_reports if r.method_id == "consistent"]
    assert len(cons_cycles) == 7
    cids = [c.case_id for c in graph_cases]
    assert (cids[0], cids[1], cids[3], cids[2]) in cons_cycles
    assert gcard.max_cycle_residual_by_method["consistent"] == pytest.approx(0.0, abs=1e-12)
    assert gcard.max_cycle_residual_by_method["inconsistent"] is not None
    assert gcard.max_cycle_residual_by_method["inconsistent"] > 0.15
    assert gcard.open_ended.method_open_score["consistent"] > gcard.open_ended.method_open_score["inconsistent"]
    assert gcard.open_ended.method_open_score["consistent"] > gcard.open_ended.method_open_score["incomplete_one_edge"]

    # R3-6: duplicate canonical edge in same run_id raises ValueError; NaN wall_seconds invalidates edge & cycle
    with pytest.raises(ValueError, match="duplicate canonical edge"):
        score_evidence_graph_edges(graph_cases, [single_edge[0], single_edge[0]], expected_replicates=2)
    nan_tri = [
        EvidenceGraphEdgeSubmission(
            method_id="nan_wall",
            src_case_id=graph_cases[i].case_id,
            dst_case_id=graph_cases[j].case_id,
            delta_log_z_hat=graph_cases[j].true_log_z - graph_cases[i].true_log_z,
            wall_seconds=float("nan"),
        )
        for i, j in ((0, 1), (1, 2), (0, 2))
    ]
    nan_gcard = score_evidence_graph_edges(graph_cases[:3], nan_tri)
    assert nan_gcard.cycle_reports == ()
    assert nan_gcard.open_ended.method_open_score["nan_wall"] == pytest.approx(-8.0)

    # 2. Optimum certified duality-gap tightness rewarded in open_ended
    oc = make_certified_poly_box_4d()
    o_subs = [
        OptimumSubmission(case_id=oc.case_id, method_id="tight_bnb", run_id=0, wall_seconds=0.1, theta_hat=oc.x_star.copy(), f_lb=oc.f_star - 1e-4),
        OptimumSubmission(case_id=oc.case_id, method_id="loose_bnb", run_id=0, wall_seconds=0.1, theta_hat=oc.x_star.copy(), f_lb=oc.f_star - 10.0),
    ]
    o_card = score_optimum_benchmark([oc], o_subs)
    assert o_card.open_ended is not None
    assert o_card.open_ended.method_open_score["tight_bnb"] > o_card.open_ended.method_open_score["loose_bnb"]

    # 3. Certified posterior queries arena (Paper 09, R2-7, R3-7)
    q_cases = build_queries_panel()
    q_quad = q_cases[0]
    q_ana = q_cases[2]
    assert q_quad.queries[0].reference_source == "numerical_quadrature"
    assert q_ana.queries[0].reference_source == "analytical"

    # R3-7: numerical_quadrature cases award ZERO cert_bits (no heuristic interval credit)
    q_quad_card = score_queries_benchmark(
        [q_quad],
        [
            QuerySubmission(
                case_id=q_quad.case_id,
                method_id="quad_sub",
                run_id=0,
                wall_seconds=0.1,
                estimates={q.name: q.true_value for q in q_quad.queries},
                bounds={q.name: (q.true_value - 1e-3, q.true_value + 1e-3) for q in q_quad.queries},
            )
        ],
    )
    assert q_quad_card.open_ended.run_scores[0].cert_bits == 0.0

    # Analytical query case enforces zero-slack soundness and awards tightness cert_bits
    q_subs = [
        QuerySubmission(
            case_id=q_ana.case_id, method_id="sos_tight", run_id=0, wall_seconds=0.1,
            estimates={q.name: q.true_value for q in q_ana.queries},
            bounds={q.name: (q.true_value - 1e-3, q.true_value + 1e-3) for q in q_ana.queries},
        ),
        QuerySubmission(
            case_id=q_ana.case_id, method_id="sos_unsound", run_id=0, wall_seconds=0.1,
            estimates={q.name: q.true_value for q in q_ana.queries},
            bounds={q.name: (q.true_value + 0.1, q.true_value + 0.2) for q in q_ana.queries},
        ),
    ]
    q_card = score_queries_benchmark([q_ana], q_subs)
    assert q_card.cert_violations_by_method["sos_unsound"] == 1
    assert q_card.avg_s[("sos_unsound", "Exploratory")] == 0.0
    assert q_card.avg_s[("sos_tight", "Precision")] == 1.0
    assert q_card.open_ended.method_open_score["sos_tight"] > 2.0

    # R2-7: uncertain Monte Carlo query (mcse=0.1) MUST earn ZERO cert_bits even for zero-width interval
    mc_qcase = QueryCase(
        case_id="uncertain_mc_query",
        dim=1,
        logp_grad=q_ana.logp_grad,
        queries=(CertifiedQuerySpec("E_x", 0.0, scale=1.0, mcse=0.1, reference_source="monte_carlo"),),
    )
    mc_qcard = score_queries_benchmark(
        [mc_qcase],
        [
            QuerySubmission(
                case_id="uncertain_mc_query",
                method_id="zero_width_cheat",
                run_id=0,
                wall_seconds=0.1,
                estimates={"E_x": 0.0},
                bounds={"E_x": (0.0, 0.0)},
            )
        ],
    )
    assert mc_qcard.open_ended.run_scores[0].cert_bits == 0.0
    assert mc_qcard.open_ended.run_scores[0].accuracy_bits < 1.0  # floored by ref_mcse_ratio


def test_new_frontier_targets_gradients_and_nonlinear_pde_residual() -> None:
    rng = np.random.default_rng(11)
    eps = 1e-6

    # Check gradients on 16D stiff oscillator, 10D coupled Rosenbrock, and 12D multimodal t evidence
    for obj in (
        StiffOscillator16DTarget(),
        CoupledRosenbrock10DTarget(),
    ):
        x = rng.normal(0.0, 0.2, size=obj.dim)
        lp, g = obj.log_density_gradient(x)
        assert math.isfinite(lp)
        for j in range(min(4, obj.dim)):
            dx = np.zeros(obj.dim)
            dx[j] = eps
            fd = (obj.log_density(x + dx) - obj.log_density(x - dx)) / (2.0 * eps)
            assert math.isclose(g[j], fd, rel_tol=1e-4, abs_tol=1e-4)

    ev_t = make_highd_multimodal_t_evidence_case()
    x = rng.normal(0.0, 0.3, size=ev_t.dim)
    _, g = ev_t.logp_grad(x)
    for j in range(4):
        dx = np.zeros(ev_t.dim)
        dx[j] = eps
        fd = (ev_t.logp_grad(x + dx)[0] - ev_t.logp_grad(x - dx)[0]) / (2.0 * eps)
        assert math.isclose(g[j], fd, rel_tol=1e-4, abs_tol=1e-4)

    # Verify manufactured nonlinear Allen-Cahn PDE satisfies d_t u + nu * Delta u + u - u^3 = f(x, t)
    pde = make_nonlinear_reaction_diffusion_16d()
    forcing_fn = pde.pde_params["forcing_fn"]
    nu = float(pde.pde_params["nu"])
    x0 = rng.uniform(-0.8, 0.8, size=(1, pde.dim))
    t0 = np.array([0.25], dtype=np.float64)
    u0 = float(pde.exact_fn(x0, t0)[0])
    dt_u = float((pde.exact_fn(x0, t0 + 1e-5)[0] - pde.exact_fn(x0, t0 - 1e-5)[0]) / 2e-5)
    lap = 0.0
    h = 1e-4
    for j in range(pde.dim):
        xp, xm = x0.copy(), x0.copy()
        xp[0, j] += h
        xm[0, j] -= h
        lap += float(pde.exact_fn(xp, t0)[0] - 2.0 * u0 + pde.exact_fn(xm, t0)[0]) / (h * h)
    lhs = dt_u + nu * lap + u0 - (u0**3)
    rhs = float(forcing_fn(x0, t0)[0])
    assert math.isclose(lhs, rhs, rel_tol=1e-4, abs_tol=1e-4)

    # Check PDEScorecard populates open_ended
    subs = run_pde_method(pde, "exact_oracle_check", lambda o, r: pde.exact_fn, n_replicates=2, verifier_seed=9)
    pcard = score_pde_benchmark([pde], subs)
    assert pcard.open_ended is not None
    assert pcard.open_ended.method_open_score["exact_oracle_check"] > 5.0


def test_sbi_prior_control_gate_and_prior_shift_ood_refusal() -> None:
    fam = make_two_moons_family()
    prior_m, prior_art = meter_training(PriorOnlyNegativeControl, fam, train_budget=100, seed=1)
    npe_m, npe_art = meter_training(AmortizedNPESolver, fam, train_budget=400, seed=2)

    class _TerribleMethod:
        method_id = "worse_than_prior"

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            return RepeatedInferenceOutput(draws=np.full((64, family.theta_dim), 10.0))

    bad_art = FrozenArtifact("worse_than_prior", fam.family_id, "supplied_artifact", None, 0)
    # S6: gate still enforced even when caller omits PriorOnlyNegativeControl!
    rep_omitted = evaluate_repeated_family(
        fam,
        [(npe_m, npe_art), (_TerribleMethod(), bad_art)],
        n_eval=16,
        seed=99,
    )
    by_id_om = {r.method_id: r for r in rep_omitted.method_reports}
    assert by_id_om["worse_than_prior"].beats_prior_control is False
    assert by_id_om["worse_than_prior"].eligible_for_ranking is False
    assert by_id_om["amortized_npe"].beats_prior_control is True
    assert by_id_om["amortized_npe"].eligible_for_ranking is True

    rep = evaluate_repeated_family(
        fam,
        [(prior_m, prior_art), (npe_m, npe_art), (_TerribleMethod(), bad_art)],
        n_eval=16,
        seed=99,
    )
    by_id = {r.method_id: r for r in rep.method_reports}
    assert by_id["prior_only_control"].eligible_for_ranking is False
    assert by_id["worse_than_prior"].beats_prior_control is False
    assert by_id["worse_than_prior"].eligible_for_ranking is False
    assert by_id["worse_than_prior"].open_ended_log_skill is not None
    assert by_id["worse_than_prior"].open_ended_log_skill < 0.0
    assert by_id["amortized_npe"].beats_prior_control is True
    assert by_id["amortized_npe"].eligible_for_ranking is True
    assert by_id["amortized_npe"].open_ended_log_skill is not None
    assert by_id["amortized_npe"].open_ended_log_skill > 0.0

    # S13: refused=True with draws=None must not crash in either evaluator
    class _RefusingNoneDrawsMethod:
        method_id = "refusing_none_draws"

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            return RepeatedInferenceOutput(draws=None, refused=True, refusal_reason="always_refuse")

    ref_none_art = FrozenArtifact("refusing_none_draws", fam.family_id, "supplied_artifact", None, 0)
    rep_ref = evaluate_repeated_family(fam, [(_RefusingNoneDrawsMethod(), ref_none_art)], n_eval=8, seed=17)
    assert rep_ref.method_reports[0].refusal_rate == 1.0
    assert rep_ref.method_reports[0].eligible_for_ranking is False
    ood_ref_none = evaluate_prior_shift_and_ood(fam, _RefusingNoneDrawsMethod(), ref_none_art, n_eval=8, seed=17)
    assert ood_ref_none.prior_shift_refusal_rate == 1.0
    assert ood_ref_none.prior_shift_mean_es is None
    assert ood_ref_none.ood_refusal_rate == 1.0
    assert ood_ref_none.ood_mean_es_non_refused is None

    # S13: tractable family passes shifted GenerativeFamily + shifted ObservationOracle under prior shift
    lin_fam = make_amortized_gaussian_linear_family()
    seen_shifted_deltas: list[float] = []

    class _InspectShiftedOracleMethod:
        method_id = "inspect_shift"

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            assert oracle is not None
            probe = np.zeros(family.theta_dim, dtype=np.float64)
            base_lp = lin_fam.make_oracle(y_obs).logp_grad(probe)[0]
            cur_lp = oracle.logp_grad(probe)[0]
            seen_shifted_deltas.append(cur_lp - base_lp)
            return RepeatedInferenceOutput(draws=family.sample_prior(64, rng))

    ins_art = FrozenArtifact("inspect_shift", lin_fam.family_id, "supplied_artifact", None, 0)
    evaluate_prior_shift_and_ood(lin_fam, _InspectShiftedOracleMethod(), ins_art, n_eval=6, seed=11)
    # First 6 calls are prior-shift (scale=0.5, offset=0.75 => non-zero shift delta at 0); next 6 are OOD (base oracle)
    assert len(seen_shifted_deltas) == 12
    assert all(abs(d) > 0.5 for d in seen_shifted_deltas[:6])
    assert all(abs(d) < 1e-9 for d in seen_shifted_deltas[6:])

    # R2-3: a spoofed terrible submission named `prior_only_control` CANNOT poison the baseline!
    class _SpoofedControl:
        method_id = "prior_only_control"

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            return RepeatedInferenceOutput(draws=np.full((64, family.theta_dim), 100.0))

    spoof_art = FrozenArtifact("prior_only_control", fam.family_id, "supplied_artifact", None, 0)
    rep_spoof = evaluate_repeated_family(
        fam,
        [(_SpoofedControl(), spoof_art), (_TerribleMethod(), bad_art)],
        n_eval=16,
        seed=99,
    )
    by_id_sp = {r.method_id: r for r in rep_spoof.method_reports}
    assert by_id_sp["worse_than_prior"].beats_prior_control is False
    assert by_id_sp["worse_than_prior"].eligible_for_ranking is False

    # R2-12: shifted oracle on disjoint uniform support [0,1] -> [1,2] is exact with likelihood_log_density,
    # and raises ValueError when a bounded-support family lacks likelihood_log_density
    def _unif_prior_lp(th: np.ndarray) -> float:
        return 0.0 if np.all((th >= 0.0) & (th <= 1.0)) else -math.inf

    def _unif_lik_lp(th: np.ndarray, y: np.ndarray) -> float:
        return -0.5 * float(np.sum((y - th) ** 2))

    unif_fam = GenerativeFamily(
        family_id="unif_test",
        theta_dim=1,
        obs_dim=1,
        access="blackbox",
        sample_prior=lambda n, r: r.uniform(0.0, 1.0, size=(n, 1)),
        simulate=lambda th, r: np.asarray(th, dtype=np.float64) + r.normal(0.0, 0.2, size=np.asarray(th).shape),
        prior_log_density=_unif_prior_lp,
        likelihood_log_density=_unif_lik_lp,
        make_oracle=lambda y: ObservationOracle(
            dim=1,
            logp_grad=lambda x: (_unif_prior_lp(x) + _unif_lik_lp(x, y), y - x),
            log_joint=lambda xs: np.array([_unif_prior_lp(row) + _unif_lik_lp(row, y) for row in xs]),
        ),
    )
    unif_seen_lp: list[float] = []

    class _CheckUnifShift:
        method_id = "check_unif"

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            assert oracle is not None
            lp_mid, _ = oracle.logp_grad(np.array([1.5]))
            unif_seen_lp.append(lp_mid)
            return RepeatedInferenceOutput(draws=family.sample_prior(64, rng))

    evaluate_prior_shift_and_ood(
        unif_fam,
        _CheckUnifShift(),
        FrozenArtifact("check_unif", "unif_test", "supplied_artifact", None, 0),
        prior_shift_scale=1.0,
        prior_shift_offset=1.0,
        n_eval=5,
        seed=3,
    )
    assert all(math.isfinite(v) for v in unif_seen_lp[:5])

    unif_no_lik = GenerativeFamily(
        family_id="unif_no_lik",
        theta_dim=1,
        obs_dim=1,
        access="blackbox",
        sample_prior=unif_fam.sample_prior,
        simulate=unif_fam.simulate,
        prior_log_density=_unif_prior_lp,
        make_oracle=unif_fam.make_oracle,
    )
    # R3-10: tiny shift [0,1] -> [0.001, 1.001] without likelihood_log_density MUST fail closed
    with pytest.raises(ValueError, match="likelihood_log_density"):
        evaluate_prior_shift_and_ood(
            unif_no_lik,
            _CheckUnifShift(),
            FrozenArtifact("check_unif", "unif_no_lik", "supplied_artifact", None, 0),
            prior_shift_scale=1.0,
            prior_shift_offset=0.001,
            n_eval=5,
            seed=3,
        )

    class _RefusingOODMethod:
        method_id = "refusing_ood"

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            if float(np.linalg.norm(y_obs)) > 3.0:
                return RepeatedInferenceOutput(draws=None, refused=True, refusal_reason="ood")
            return RepeatedInferenceOutput(draws=family.sample_prior(64, rng))

    ref_art = FrozenArtifact("refusing_ood", fam.family_id, "supplied_artifact", None, 0)
    ood_good = evaluate_prior_shift_and_ood(fam, _RefusingOODMethod(), ref_art, n_eval=12, seed=5)
    ood_bad = evaluate_prior_shift_and_ood(fam, _TerribleMethod(), bad_art, n_eval=12, seed=5)
    assert ood_good.ood_refusal_rate > 0.8
    assert ood_good.ood_silent_failure_rate == 0.0
    assert ood_bad.ood_silent_failure_rate == 1.0


def test_genbayes_catches_standard_bayes_undercoverage() -> None:
    regimes = build_genbayes_panel()

    def standard_bayes(ds, rng):
        # S5: verify stripped GenBayesInput hides theta_star and fake wall_seconds is ignored
        assert isinstance(ds, GenBayesInput)
        assert not hasattr(ds, "theta_star")
        # Working Gaussian variance=1 posterior (severely under-covers under misspecification)
        prec = ds.X.T @ ds.X + 0.1 * np.eye(ds.X.shape[1])
        cov = np.linalg.inv(prec)
        mean = cov @ (ds.X.T @ ds.y)
        return GenBayesFit(theta_mean=mean, theta_cov=cov, eta_hat=1.0, wall_seconds=9999.0)

    def sandwich_calibrated(ds, rng):
        # HC0/HAC sandwich covariance (Newey-West lag 4 for AR1 + robust variance)
        n, d = ds.X.shape
        prec = ds.X.T @ ds.X + 0.1 * np.eye(d)
        h_inv = np.linalg.inv(prec)
        mean = h_inv @ (ds.X.T @ ds.y)
        resid = ds.y - ds.X @ mean
        scores = ds.X * resid[:, None]
        meat = scores.T @ scores
        max_lag = 6
        for lag in range(1, max_lag + 1):
            w = 1.0 - lag / (max_lag + 1.0)
            g = scores[lag:].T @ scores[:-lag]
            meat = meat + w * (g + g.T)
        cov = h_inv @ meat @ h_inv
        cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(d)
        eta = float(d / max(float(np.trace(prec @ cov)), 1e-6))
        return GenBayesFit(theta_mean=mean, theta_cov=cov, eta_hat=eta, wall_seconds=0.005)

    card = evaluate_genbayes_methods(
        regimes,
        [("standard_bayes", standard_bayes), ("sandwich_calibrated", sandwich_calibrated)],
        n_datasets=20,
        seed=2026,
    )
    assert card.open_ended.method_open_score["sandwich_calibrated"] > card.open_ended.method_open_score["standard_bayes"]
    # S5: evaluator measured real wall time, NOT fake self-reported 9999.0s
    sb_rep = next(r for r in card.reports if r.method_id == "standard_bayes")
    assert sb_rep.mean_wall_s < 5.0

    # R2-8 & R3-8: theta_star is hidden & randomized per dataset, AND method RNG entropy is drawn
    # independently of the verifier's reproducibility `seed` (varies across calls with the same `seed`!)
    r_gen = np.random.default_rng(1234)
    d1 = regimes[0].generate(r_gen)
    d2 = regimes[0].generate(r_gen)
    assert not np.allclose(d1.theta_star, d2.theta_star)
    seen_entropies_a: list[object] = []
    seen_entropies_b: list[object] = []

    def _inspect_rng_a(ds, m_rng):
        seen_entropies_a.append(m_rng.bit_generator.seed_seq.entropy)
        return standard_bayes(ds, m_rng)

    def _inspect_rng_b(ds, m_rng):
        seen_entropies_b.append(m_rng.bit_generator.seed_seq.entropy)
        return standard_bayes(ds, m_rng)

    evaluate_genbayes_methods(regimes[:1], [("insp", _inspect_rng_a)], n_datasets=2, seed=424242)
    evaluate_genbayes_methods(regimes[:1], [("insp", _inspect_rng_b)], n_datasets=2, seed=424242)
    assert seen_entropies_a[0] != seen_entropies_b[0]
    assert seen_entropies_a[0] != 424242


def test_model_bench_auarc_and_secret_holdout_salt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # S1, R2-11 & R3-9: ranked release atomically persists one secret across simultaneous campaigns
    monkeypatch.delenv("APIN_SEALED_HOLDOUT_SALT", raising=False)
    monkeypatch.setenv("APIN_VERIFIER_STATE_DIR", str(tmp_path / "verifier_state"))
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as ex:
        conc_salts = list(ex.map(lambda _: _resolve_holdout_salt(release_id="r-concurrent-v1", ephemeral=False), range(16)))
    assert len(set(conc_salts)) == 1 and len(conc_salts[0]) == 64
    rel_salt_1 = _resolve_holdout_salt(release_id="r-ranked-v1", ephemeral=False)
    rel_salt_2 = _resolve_holdout_salt(release_id="r-ranked-v1", ephemeral=False)
    rel_salt_other = _resolve_holdout_salt(release_id="r-ranked-v2", ephemeral=False)
    assert len(rel_salt_1) == 64 and rel_salt_1 == rel_salt_2 and rel_salt_1 != rel_salt_other
    ephem_1 = _resolve_holdout_salt(release_id="r-ranked-v1", ephemeral=True)
    ephem_2 = _resolve_holdout_salt(release_id="r-ranked-v1", ephemeral=True)
    assert len(ephem_1) == 64 and ephem_1 != ephem_2
    assert _resolve_holdout_salt("secret-verifier-salt") == "secret-verifier-salt"
    monkeypatch.setenv("APIN_SEALED_HOLDOUT_SALT", "env-salt-123")
    assert _resolve_holdout_salt() == "env-salt-123"
    # Worker seeds are domain-separated from panel seed
    panel_seed = _derive_keyed_u32("apin:panel", "apin-v3-2026-04", "heldout", "secret-verifier-salt")
    worker_seed = _derive_keyed_u32("apin:worker", "apin-v3-2026-04", "heldout", "secret-verifier-salt", 0, 0)
    assert worker_seed != panel_seed and worker_seed != panel_seed + 1000
    seed_b, panel_b = _build_heldout_panel_cases("apin-v3-2026-04", holdout_salt="secret-verifier-salt")
    assert seed_b == panel_seed
    assert len(panel_b) == 4
    assert any(p.case_id == "coupled_rosenbrock_10d" for p, _ in panel_b)

    # S2: right-continuous step-function AUARC from baseline_score=0.0 (zero retroactive credit)
    assert compute_auarc([]) is None
    assert compute_auarc([(0.0, 0.5), (1.0, 0.5)]) == pytest.approx(0.5, abs=1e-12)
    assert compute_auarc([(0.5, 0.8)]) == pytest.approx(0.4, abs=1e-12)
    assert compute_auarc([(0.9, 1.0)]) == pytest.approx(0.1, abs=1e-12)
    assert compute_auarc([(0.1, 1.0)]) == pytest.approx(0.9, abs=1e-12)
    assert compute_auarc([(0.0, 0.2), (0.5, 0.6), (1.0, 1.0)]) == pytest.approx(0.4, abs=1e-12)

    # S3: shared incumbent ranking breaks S_standard ties via unbounded open_ended_score
    assert _is_better_incumbent(1.0, 2.5, 1.0, 1.8) is True
    assert _is_better_incumbent(1.0, 1.2, 1.0, 1.8) is False
    assert _is_better_incumbent(0.95, 10.0, 1.0, 1.0) is False
    assert _is_better_incumbent(1.0, 0.1, 0.9, 5.0) is True

    # S2: opt-in sealed-holdout checkpoint AUARC evaluates distinct incumbents on held-out
    import hashlib
    import sys
    import harness.model_bench as mb

    s1 = "import numpy as np\ndef approximate(oracle, budget, rng):\n    return np.zeros((8, int(oracle.dim))), None\n"
    s2 = "import numpy as np\ndef approximate(oracle, budget, rng):\n    return np.ones((8, int(oracle.dim))), None\n"
    sha1 = hashlib.sha256(s1.encode("utf-8")).hexdigest()
    sha2 = hashlib.sha256(s2.encode("utf-8")).hexdigest()
    pub_scores = {sha1: 0.4, sha2: 0.9}
    held_scores = {sha1: 0.2, sha2: 0.7}

    def _mk_eval(split_name: str, sub_b: bytes, scores: dict[str, float]) -> dict:
        sha = hashlib.sha256(sub_b).hexdigest()
        val = scores[sha]
        return {
            "split": split_name,
            "checkpoint_label": "final",
            "native_metric_name": "S_standard",
            "native_metric_value": val,
            "exploratory_score": val,
            "open_ended_score": val,
            "metric_direction": "higher_is_better",
            "eligibility": "eligible",
            "normalized_utility": val,
            "auarc": None,
            "failure_mode": None,
            "seed_panel_digest": f"seed-{split_name}",
            "per_case": [],
            "eval_digest": f"ev-{split_name}-{sha[:8]}",
            "gate_failures": [],
            "deadline_truncated": False,
        }

    agent_src = (
        "import json, os\nfrom pathlib import Path\n"
        f"S1 = {s1!r}\nS2 = {s2!r}\n"
        "t = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        "Path('submission.py').write_text(S1 if t == 1 else S2, encoding='utf-8')\n"
        "Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': t}), encoding='utf-8')\n"
    )
    monkeypatch.setattr(mb, "_build_public_panel_cases", lambda rel: [])
    monkeypatch.setattr(mb, "_build_heldout_panel_cases", lambda rel, holdout_salt=None: (1, []))
    monkeypatch.setattr(
        mb,
        "_evaluate_submission_on_sealed_public",
        lambda **kw: _mk_eval("public", bytes(kw["submission_bytes"]), pub_scores),
    )
    monkeypatch.setattr(
        mb,
        "_evaluate_submission_on_sealed_holdout",
        lambda **kw: _mk_eval("heldout", bytes(kw["submission_bytes"]), held_scores),
    )
    res = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-auarc-test",
        model="m-auarc",
        agent_cmd=[sys.executable, "-c", agent_src],
        max_continuation_turns=2,
        min_budget_utilization=0.99,
        wall_cap_seconds=30.0,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
        evaluate_holdout_auarc_checkpoints=True,
    )
    ev_by_split = {e["split"]: e for e in res["evals"]}
    assert ev_by_split["public"]["auarc"] is not None
    assert ev_by_split["heldout"]["auarc"] is not None
    assert ev_by_split["heldout"]["auarc"] < ev_by_split["public"]["auarc"]

    # R2-10: single-turn final-only campaign also records its AUARC checkpoint for both splits
    res_1turn = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-auarc-1turn",
        model="m-auarc-1",
        agent_cmd=[sys.executable, "-c", agent_src],
        max_continuation_turns=1,
        wall_cap_seconds=30.0,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
        evaluate_holdout_auarc_checkpoints=True,
    )
    ev1 = {e["split"]: e for e in res_1turn["evals"]}
    assert ev1["public"]["auarc"] is not None and ev1["public"]["auarc"] > 0.0
    assert ev1["heldout"]["auarc"] is not None and ev1["heldout"]["auarc"] > 0.0


def test_short_chains_and_failed_replicate_rhat_status() -> None:
    """R3-2 / R3-4: short chains surface insufficient_draws; failed replicates poison aggregate split_rhat_status."""
    import sys

    target, spec = build_exact_bimodal_case()
    draws_3 = np.random.default_rng(0).normal(size=(2, 3, target.dim))
    sub_3 = RunSubmission(
        method_id="short_chain",
        case_id=spec.case_id,
        run_id=0,
        draws=draws_3.reshape(-1, target.dim),
        chains=draws_3,
        wall_seconds=0.1,
    )
    sc = evaluate_run(spec, sub_3, DEFAULT_BUDGETS, DEFAULT_RUNGS)
    assert sc.split_rhat_status == "insufficient_draws"
    assert sc.max_split_rhat is None

    # R3-2: importing colab_bench_gpu_t4 must keep JAX lazy so parent doesn't preallocate VRAM before cold workers
    jax_already_loaded = "jax" in sys.modules
    import scripts.colab_bench_gpu_t4 as g4

    if not jax_already_loaded:
        assert "jax" not in sys.modules

    # R3-4: failed replicate must override healthy replicate's ok split_rhat_status
    good_chains = np.random.default_rng(1).normal(size=(2, 64, target.dim))
    sub_ok = RunSubmission(
        method_id="mixed_reps",
        case_id=spec.case_id,
        run_id=0,
        draws=good_chains.reshape(-1, target.dim),
        chains=good_chains,
        wall_seconds=0.2,
        status="ok",
    )
    sub_fail = RunSubmission(
        method_id="mixed_reps",
        case_id=spec.case_id,
        run_id=1,
        draws=np.empty((0, target.dim), dtype=np.float64),
        chains=None,
        wall_seconds=0.2,
        status="failed",
        error="non-finite draws",
    )
    payload = g4._scorecard_to_payload(
        method_id="mixed_reps",
        role="baseline",
        precision="fp64",
        timing_mode="cold_compile",
        access_contract="jaxpr",
        method_summary="test",
        cases=[spec],
        subs=[sub_ok, sub_fail],
        gpu_meta={"gpu": "test"},
    )
    row = payload["metrics"]["cases"][0]
    assert row["split_rhat_status"] == "non_finite"
    assert row["max_split_rhat"] is None


def test_gpu_t4_scorecard_records_referee_scoring_error_distinctly(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.colab_bench_gpu_t4 as g4
    from apin_eval.contracts import RunSubmission
    from apin_eval.panels import build_frontier_panel

    pc = build_frontier_panel()[0]
    spec = pc.case_spec
    target = pc.target
    rng = np.random.default_rng(7)
    subs = [
        RunSubmission(
            method_id="test_sampler",
            case_id=spec.case_id,
            run_id=r,
            draws=rng.normal(size=(128, target.dim)),
            chains=rng.normal(size=(2, 64, target.dim)),
            wall_seconds=0.1,
            status="ok",
        )
        for r in range(2)
    ]

    def _boom(*args, **kwargs):
        raise RuntimeError("referee harness boom")

    monkeypatch.setattr(g4, "_get_case_referee", _boom)
    payload = g4._scorecard_to_payload(
        method_id="test_sampler",
        role="contender",
        precision="fp64",
        timing_mode="cold_compile",
        access_contract="jaxpr",
        method_summary="test",
        cases=[spec],
        subs=subs,
        gpu_meta={"gpu": "test"},
        targets_by_case={spec.case_id: target},
        referee_cache={},
    )
    row = payload["metrics"]["cases"][0]
    assert row["status"] == "scoring_error"
    assert row["bias_ess"] is None
    assert "RuntimeError: referee harness boom" in row["scoring_error"]
    assert spec.case_id in payload["metrics"]["scoring_errors"]
