"""Unit and acceptance tests for apin v3 Slice 0 (apin_eval referee package)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import cauchy, norm

from apin_eval import (
    AsinhTransform,
    BudgetSpec,
    CaseSpec,
    CoordinateRef,
    DEFAULT_BUDGETS,
    DEFAULT_RUNGS,
    RungSpec,
    RunSubmission,
    TaskContract,
    WorkloadSpec,
    calibrate_mmd,
    check_case_rung_eligibility,
    compare_methods_paired,
    evaluate_functionals,
    format_scorecard,
    funnel_neck_query,
    funnel_neck_spread_query,
    lp_mean_query,
    mode_occupancy_query,
    score_benchmark,
    tail_exceedance_query,
    weighted_quantile,
)
from apin_eval.slice0 import (
    ExactBimodalTarget,
    build_exact_bimodal_case,
    demonstrate_pooled_vs_per_run,
    run_invocation_safe,
    run_single_chain_hmc,
    run_slice0,
    run_tempered_smc,
)


def test_task_contracts_and_views():
    c_post = TaskContract("distribution", "blackbox", WorkloadSpec.single())
    assert c_post.leaderboard_view == "posterior"
    assert c_post.earns_joint_score is True

    c_q = TaskContract("queries", "whitebox", WorkloadSpec.single())
    assert c_q.leaderboard_view == "posterior"
    assert c_q.earns_joint_score is False

    c_ev = TaskContract("evidence", "blackbox", WorkloadSpec.single())
    assert c_ev.leaderboard_view == "evidence"

    c_sbi = TaskContract("distribution", "simulator", WorkloadSpec.repeated(100))
    assert c_sbi.leaderboard_view == "sbi"
    assert c_sbi.workload.label == "repeated(100)"

    c_amort = TaskContract("distribution", "blackbox", WorkloadSpec.repeated(100))
    assert c_amort.leaderboard_view == "amortized"
    assert c_amort.workload.label == "repeated(100)"

    c_aud = TaskContract("audit", "blackbox", WorkloadSpec.single())
    assert c_aud.leaderboard_view == "audit"

    with pytest.raises(ValueError):
        WorkloadSpec(kind="single", k=2)
    with pytest.raises(ValueError):
        WorkloadSpec(kind="repeated", k=0)


def test_functionals_scale_invariance_and_heavy_tails():
    rng = np.random.default_rng(11)
    # Finite-variance Gaussian: rescaling x by 100x must leave mean, log-SD, and tail errors identical
    x = rng.normal(3.0, 2.0, size=(2000, 1))
    ref1 = [CoordinateRef("x", finite_variance=True, mean=3.0, sd=2.0, cdf_fn=lambda v: float(norm.cdf(v, 3.0, 2.0)))]
    ref100 = [
        CoordinateRef("x", finite_variance=True, mean=300.0, sd=200.0, cdf_fn=lambda v: float(norm.cdf(v, 300.0, 200.0)))
    ]
    e1 = evaluate_functionals(x, None, ref1)
    e100 = evaluate_functionals(x * 100.0, None, ref100)
    assert e1.max_mean_err == pytest.approx(e100.max_mean_err, rel=1e-12, abs=1e-12)
    assert e1.max_spread_err == pytest.approx(e100.max_spread_err, rel=1e-12, abs=1e-12)
    assert e1.max_tail_err == pytest.approx(e100.max_tail_err, rel=1e-12, abs=1e-12)

    # Heavy-tailed Cauchy (finite_variance=False): uses median CDF error + log-IQR + tail CDF error
    c_draws = cauchy.rvs(size=(4000, 1), random_state=rng)
    c_ref = [
        CoordinateRef(
            "c",
            finite_variance=False,
            median=0.0,
            iqr=2.0,  # standard Cauchy IQR = Q(0.75) - Q(0.25) = 1 - (-1) = 2
            cdf_fn=lambda v: float(cauchy.cdf(v)),
        )
    ]
    ec = evaluate_functionals(c_draws, None, c_ref)
    assert math.isfinite(ec.max_mean_err) and ec.max_mean_err < 0.05
    assert math.isfinite(ec.max_spread_err) and ec.max_spread_err < 0.15
    assert math.isfinite(ec.max_tail_err) and ec.max_tail_err < 0.05


def test_weighted_quantile_and_mmd_duplication_invariance():
    rng = np.random.default_rng(77)
    n, d = 150, 3
    draws = rng.normal(0.0, 1.0, size=(n, d))
    log_w = rng.normal(0.0, 0.7, size=n)

    # Duplicate every particle with asymmetric weight splits (0.3w, 0.7w) -> exact same distribution
    draws_dup = np.vstack([draws, draws])
    log_w_dup = np.concatenate([log_w + math.log(0.3), log_w + math.log(0.7)])

    w = np.exp(log_w - np.max(log_w))
    w /= w.sum()
    w_dup = np.exp(log_w_dup - np.max(log_w_dup))
    w_dup /= w_dup.sum()

    for j in range(d):
        q1 = weighted_quantile(draws[:, j], w, (0.05, 0.25, 0.5, 0.75, 0.95))
        q2 = weighted_quantile(draws_dup[:, j], w_dup, (0.05, 0.25, 0.5, 0.75, 0.95))
        assert np.allclose(q1, q2, atol=1e-12)

    refs = [
        CoordinateRef(f"x.{j}", finite_variance=True, mean=0.0, sd=1.0, cdf_fn=lambda v: float(norm.cdf(v)))
        for j in range(d)
    ]
    f1 = evaluate_functionals(draws, log_w, refs)
    f2 = evaluate_functionals(draws_dup, log_w_dup, refs)
    assert f1.max_mean_err == pytest.approx(f2.max_mean_err, abs=1e-12)
    assert f1.max_spread_err == pytest.approx(f2.max_spread_err, abs=1e-12)
    assert f1.max_tail_err == pytest.approx(f2.max_tail_err, abs=1e-12)

    # Now test asinh-MMD invariance to duplicating particles and splitting weights
    ref_calib = rng.normal(0.0, 1.0, size=(300, d))
    ref_eval = rng.normal(0.0, 1.0, size=(300, d))
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, m: r.normal(0.0, 1.0, size=(m, d)),
        defect_sampler=lambda r, m: r.normal(1.0, 1.0, size=(m, d)),
        defect_description="1-SD shift",
        eval_n_draws=n,
        n_calib_runs=12,
        seed=5,
    )
    mmd_orig = mmd_cal.score(draws, log_w)
    mmd_dup = mmd_cal.score(draws_dup, log_w_dup)
    assert mmd_orig == pytest.approx(mmd_dup, abs=1e-12)


def test_asinh_mmd_constant_coords_and_underpowered_diagnostic_only():
    rng = np.random.default_rng(19)
    # Coordinate 1 is strictly constant (= 5.0)
    ref_calib = np.column_stack([rng.normal(0.0, 1.0, 200), np.full(200, 5.0)])
    tf = AsinhTransform.fit(ref_calib)
    assert bool(tf.is_constant[0]) is False
    assert bool(tf.is_constant[1]) is True
    z = tf.transform(ref_calib)
    assert np.all(np.isfinite(z))
    assert np.all(z[:, 1] == 0.0)
    # A candidate violating the constant coordinate produces non-zero transformed value
    bad = np.array([[0.0, 6.0], [0.0, 6.0]])
    assert np.all(tf.transform(bad)[:, 1] != 0.0)

    # Underpowered defect (tiny 0.02-SD shift at N=40) must automatically become diagnostic_only
    ref_eval = rng.normal(0.0, 1.0, size=(200, 2))
    cal_weak = calibrate_mmd(
        rng.normal(0.0, 1.0, size=(200, 2)),
        ref_eval,
        clean_sampler=lambda r, m: r.normal(0.0, 1.0, size=(m, 2)),
        defect_sampler=lambda r, m: r.normal(0.02, 1.0, size=(m, 2)),
        defect_description="tiny 0.02-SD shift",
        eval_n_draws=40,
        n_calib_runs=20,
        min_power=0.80,
        seed=9,
    )
    assert cal_weak.status == "diagnostic_only"
    assert cal_weak.power < 0.80


def test_geometry_queries_funnel_tail_lp():
    rng = np.random.default_rng(31)
    n = 4000
    v = rng.normal(0.0, 1.5, size=n)
    x = rng.normal(0.0, np.exp(0.5 * v))
    draws = np.column_stack([v, x])
    lp = -0.5 * (v**2) - 0.5 * (x**2)
    w = np.full(n, 1.0 / n)

    q_neck = funnel_neck_query("neck_joint", 0, 1, scale_threshold=-1.0, child_abs_threshold=0.5, target_prob=0.16)
    q_spread = funnel_neck_spread_query("neck_sd", 0, 1, scale_threshold=-1.0, target_conditional_sd=0.45)
    q_tail = tail_exceedance_query("v_gt_2", 0, threshold=2.0, target_prob=float(1.0 - norm.cdf(2.0 / 1.5)))
    q_lp = lp_mean_query(target_mean=float(np.mean(lp)), target_sd=float(np.std(lp)))

    assert math.isfinite(q_neck.error(draws, w, lp))
    assert math.isfinite(q_spread.error(draws, w, lp))
    assert q_tail.error(draws, w, lp) < 0.03
    assert q_lp.error(draws, w, lp) == pytest.approx(0.0, abs=1e-12)


def test_scorer_failures_exclusions_and_shared_ref_uncertainty():
    # Case with high ref MCSE cannot resolve Precision rung
    noisy_case = CaseSpec(
        case_id="noisy_ref_case",
        contract=TaskContract("distribution", "blackbox", WorkloadSpec.single()),
        weight=1.0,
        coord_refs=(
            CoordinateRef(
                name="x",
                finite_variance=True,
                mean=0.0,
                sd=1.0,
                cdf_fn=lambda v: float(norm.cdf(v)),
                mean_mcse=0.02,  # 4 * 0.02 = 0.08 > Precision tol 0.03, but <= Standard tol 0.10
                spread_mcse=0.005,
                tail_mcse=0.002,
            ),
        ),
    )
    std_rung = next(r for r in DEFAULT_RUNGS if r.name == "Standard")
    prec_rung = next(r for r in DEFAULT_RUNGS if r.name == "Precision")
    assert check_case_rung_eligibility(noisy_case, std_rung) is None
    excl = check_case_rung_eligibility(noisy_case, prec_rung)
    assert excl is not None and excl.case_id == "noisy_ref_case" and excl.rung == "Precision"

    rng = np.random.default_rng(101)
    good_draws = rng.normal(0.0, 1.0, size=(2000, 1))
    subs = [
        RunSubmission("noisy_ref_case", "good_method", 0, wall_seconds=0.1, status="ok", draws=good_draws),
        RunSubmission("noisy_ref_case", "good_method", 1, wall_seconds=0.1, status="timeout", draws=None),
        RunSubmission("noisy_ref_case", "good_method", 2, wall_seconds=0.1, status="crash", draws=None),
        RunSubmission("noisy_ref_case", "good_method", 3, wall_seconds=0.1, status="oom", draws=None),
        # Identical method to verify shared reference uncertainty cancels when comparing A vs A
        RunSubmission("noisy_ref_case", "clone_method", 0, wall_seconds=0.1, status="ok", draws=good_draws),
        RunSubmission("noisy_ref_case", "clone_method", 1, wall_seconds=0.1, status="timeout", draws=None),
        RunSubmission("noisy_ref_case", "clone_method", 2, wall_seconds=0.1, status="crash", draws=None),
        RunSubmission("noisy_ref_case", "clone_method", 3, wall_seconds=0.1, status="oom", draws=None),
    ]
    report = score_benchmark([noisy_case], subs, budgets=DEFAULT_BUDGETS, rungs=DEFAULT_RUNGS)
    # 1 ok out of 4 runs -> S(b_fast, Standard) == 0.25
    assert report.scores[("good_method", "b_fast", "Standard")] == pytest.approx(0.25)
    # Precision had no eligible cases -> None
    assert report.scores[("good_method", "b_fast", "Precision")] is None
    assert len(report.exclusions) == 1

    # Default paired_runs=False uses independent Bernoulli variance (run_se > 0 for mixed pass/fail),
    # while opt-in paired_runs=True uses matched run_id differences (run_se == 0 for identical runs).
    paired_indep = compare_methods_paired(report, "good_method", "clone_method", n_ref_draws=50, seed=0)
    paired_matched = compare_methods_paired(
        report, "good_method", "clone_method", n_ref_draws=50, paired_runs=True, seed=0
    )
    for cell_i, cell_m in zip(paired_indep, paired_matched):
        assert cell_i.delta == pytest.approx(0.0)
        assert cell_i.run_se > 0.0
        assert cell_i.ref_se == pytest.approx(0.0)
        assert cell_m.run_se == pytest.approx(0.0)
        assert cell_m.ref_se == pytest.approx(0.0)

    # Zero-spread run produces inf (never nan) for p90_spread_err in continuous summaries
    zero_sp = RunSubmission("noisy_ref_case", "zero_spread", 0, wall_seconds=0.1, status="ok", draws=np.zeros((50, 1)))
    rep_z = score_benchmark([noisy_case], [zero_sp, subs[0]], budgets=DEFAULT_BUDGETS, rungs=DEFAULT_RUNGS)
    z_sum = rep_z.error_summaries[("zero_spread", "noisy_ref_case")]
    assert math.isinf(z_sum.p90_spread_err) and not math.isnan(z_sum.p90_spread_err)


def test_asinh_mmd_extreme_finite_draws_and_zero_mass_log_weights():
    rng = np.random.default_rng(17)
    ref_calib = rng.normal(0.0, 0.1, size=(200, 2))
    ref_eval = rng.normal(0.0, 0.1, size=(200, 2))
    cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: r.normal(0.0, 0.1, size=(n, 2)),
        defect_sampler=lambda r, n: r.normal(1.0, 0.1, size=(n, 2)),
        defect_description="10-SD shift",
        eval_n_draws=100,
        n_calib_runs=10,
        seed=3,
    )
    # S1: finite extreme draw near float64 max must NOT overflow asinh or collapse MMD to 0.0
    defective = rng.normal(1.0, 0.1, size=(100, 2))
    defective[0, 0] = 1e308
    z_ext = cal.transform.transform(defective)
    assert np.all(np.isfinite(z_ext))
    mmd_val = cal.score(defective)
    assert math.isfinite(mmd_val) and mmd_val > cal.threshold

    # S1 extreme reference fit: even-length constant 1e308 ref AND [-1e308, -9e307, -8e307] -> 1e308
    tf_even = AsinhTransform.fit(np.array([[1e308, -1e308], [1e308, -1e308]]))
    assert np.all(np.isfinite(tf_even.transform(np.array([[1e308, -1e308], [0.0, 0.0]]))))
    tf_ext = AsinhTransform.fit(np.array([[-1e308, 1e308], [-9e307, 1e308], [-8e307, 1e308]]))
    z_probe = tf_ext.transform(np.array([[1e308, 1e308], [-1e308, 0.0]]))
    assert np.all(np.isfinite(z_probe))
    assert z_probe[0, 1] == 0.0 and z_probe[1, 1] < 0.0

    # S8: -inf log weight is valid zero mass and omitted from functionals & MMD
    base_draws = rng.normal(0.0, 0.1, size=(80, 2))
    base_lw = np.zeros(80, dtype=np.float64)
    aug_draws = np.vstack([base_draws, np.array([[1e308, -1e308]])])
    aug_lw = np.concatenate([base_lw, np.array([-np.inf])])
    refs = [
        CoordinateRef(f"x.{j}", finite_variance=True, mean=0.0, sd=0.1, cdf_fn=lambda v: float(norm.cdf(v, 0.0, 0.1)))
        for j in range(2)
    ]
    f_base = evaluate_functionals(base_draws, base_lw, refs)
    f_aug = evaluate_functionals(aug_draws, aug_lw, refs)
    assert f_base.max_mean_err == pytest.approx(f_aug.max_mean_err, abs=1e-12)
    assert f_base.max_spread_err == pytest.approx(f_aug.max_spread_err, abs=1e-12)
    assert cal.score(base_draws, base_lw) == pytest.approx(cal.score(aug_draws, aug_lw), abs=1e-12)


def test_mmd_rung_resolution_and_safe_invocation():
    rng = np.random.default_rng(23)
    # S4: Active MMD gate whose mmd_mcse cannot resolve a tight max_mmd must exclude (case, rung)
    cal = calibrate_mmd(
        rng.normal(0.0, 1.0, size=(150, 2)),
        rng.normal(0.0, 1.0, size=(150, 2)),
        clean_sampler=lambda r, n: r.normal(0.0, 1.0, size=(n, 2)),
        defect_sampler=lambda r, n: r.normal(2.0, 1.0, size=(n, 2)),
        defect_description="2-SD shift",
        eval_n_draws=80,
        n_calib_runs=10,
        seed=5,
    )
    assert cal.status == "active" and cal.mmd_mcse > 0.0
    case = CaseSpec(
        case_id="mmd_res_case",
        contract=TaskContract("distribution", "blackbox", WorkloadSpec.single()),
        weight=1.0,
        coord_refs=(
            CoordinateRef("x.0", True, 0.0, 1.0, cdf_fn=lambda v: float(norm.cdf(v))),
            CoordinateRef("x.1", True, 0.0, 1.0, cdf_fn=lambda v: float(norm.cdf(v))),
        ),
        mmd_calibration=cal,
    )
    tight_rung = RungSpec("Tight", 0.5, 0.5, 0.2, 0.2, max_mmd=cal.mmd_mcse * 2.0, min_ref_resolution_ratio=4.0)
    excl = check_case_rung_eligibility(case, tight_rung)
    assert excl is not None and "mmd_mcse" in excl.details

    # S5: run_invocation_safe converts exceptions into failed RunSubmissions without aborting,
    # and permanent oracle RuntimeError in HMC propagates to status="crash"
    assert run_invocation_safe("c", "m", 0, lambda: (_ for _ in ()).throw(TimeoutError("t"))).status == "timeout"
    assert run_invocation_safe("c", "m", 1, lambda: (_ for _ in ()).throw(MemoryError("oom"))).status == "oom"
    assert run_invocation_safe("c", "m", 2, lambda: (_ for _ in ()).throw(ValueError("bad"))).status == "invalid"
    assert run_invocation_safe("c", "m", 3, lambda: (_ for _ in ()).throw(RuntimeError("boom"))).status == "crash"

    call_n = {"k": 0}

    def _failing_oracle(th):
        call_n["k"] += 1
        if call_n["k"] == 1:
            return 0.0, np.zeros_like(th)
        raise RuntimeError("broken oracle")

    crash_sub = run_invocation_safe(
        "c",
        "hmc",
        0,
        lambda: (lambda d, lw, c: (d, lw, None, c))(
            *run_single_chain_hmc(2, _failing_oracle, n_warmup=5, n_draws=5, rng=np.random.default_rng(0))
        ),
    )
    assert crash_sub.status == "crash"

    # Always-nonfinite oracle must terminate as invalid (not hang in init)
    nan_sub = run_invocation_safe(
        "c",
        "hmc",
        1,
        lambda: (lambda d, lw, c: (d, lw, None, c))(
            *run_single_chain_hmc(2, lambda th: (math.nan, np.zeros_like(th)), n_warmup=5, n_draws=5, rng=np.random.default_rng(0))
        ),
    )
    assert nan_sub.status == "invalid"

    # Scalar SMC with failing oracle must report crash (not ok)
    smc_crash = run_invocation_safe(
        "c",
        "smc",
        2,
        lambda: (lambda d, lw, c: (d, lw, None, c))(
            *run_tempered_smc(2, lambda th: (_ for _ in ()).throw(RuntimeError("boom")), n_particles=10, n_temps=2, n_rejuv=1, rng=np.random.default_rng(0))
        ),
    )
    assert smc_crash.status == "crash"


def test_mandatory_killer_acceptance_pooled_vs_per_run_and_partial_ranking():
    """V3_SPEC Section 5 mandatory acceptance test:
    1. A pathological solver returning a different single mode on each run of exact_bimodal_2d
       looks accurate when pooled across runs, yet fails per-run S(b, r) == 0.0 reliably.
    2. Partial solves across 2 cases (bimodal + unimodal) rank cleanly on [0, 1]:
       tempered_smc > single_chain_hmc > mode_hopping_pathological.
    """
    target, bimodal_case = build_exact_bimodal_case(weight=0.5, eval_n_draws=600, n_calib_runs=20, seed=7)
    assert bimodal_case.mmd_calibration is not None
    assert bimodal_case.mmd_calibration.status == "active"
    assert bimodal_case.mmd_calibration.power >= 0.80

    # 1. Killer acceptance test
    path_subs, proof = demonstrate_pooled_vs_per_run(bimodal_case, n_runs=6, n_draws_per_run=600, seed=99)
    assert proof.pooled_passes_standard is True
    assert proof.pooled_functionals.max_query_err < 0.02
    assert all(v == 0.0 for v in proof.per_run_scores.values())

    # 2. Add a unimodal 2D Gaussian Case 2 so single_chain_hmc gets a partial solve (1 of 2 cases)
    unimodal_case = CaseSpec(
        case_id="unimodal_2d",
        contract=TaskContract("distribution", "blackbox", WorkloadSpec.single()),
        weight=0.5,
        coord_refs=tuple(
            CoordinateRef(f"u.{j}", finite_variance=True, mean=0.0, sd=1.0, cdf_fn=lambda v: float(norm.cdf(v)))
            for j in range(2)
        ),
    )

    def _uni_lg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return -0.5 * float(x @ x), -x

    def _uni_lg_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return -0.5 * np.sum(xs * xs, axis=1), -xs

    subs: list[RunSubmission] = list(path_subs)
    for r in range(4):
        rng_s = np.random.default_rng(500 + r)
        d_s, lw_s, _ = run_tempered_smc(
            2, target.log_density_gradient, logp_grad_batch=target.log_density_gradient_batch,
            n_particles=600, n_temps=8, n_rejuv=3, prior_sd=4.0, step_size=0.45, n_leapfrog=4, rng=rng_s,
        )
        subs.append(RunSubmission(bimodal_case.case_id, "tempered_smc", r, wall_seconds=0.2, draws=d_s, log_weights=lw_s))

        d_su, lw_su, _ = run_tempered_smc(
            2, _uni_lg, logp_grad_batch=_uni_lg_batch,
            n_particles=600, n_temps=6, n_rejuv=2, prior_sd=2.0, step_size=0.4, n_leapfrog=4, rng=rng_s,
        )
        subs.append(RunSubmission(unimodal_case.case_id, "tempered_smc", r, wall_seconds=0.2, draws=d_su, log_weights=lw_su))

        rng_h = np.random.default_rng(600 + r)
        d_h, _, _ = run_single_chain_hmc(
            2, target.log_density_gradient, n_warmup=150, n_draws=600, step_size=0.3, n_leapfrog=5, init_scale=4.0, rng=rng_h,
        )
        subs.append(RunSubmission(bimodal_case.case_id, "single_chain_hmc", r, wall_seconds=0.1, draws=d_h))

        d_hu, _, _ = run_single_chain_hmc(
            2, _uni_lg, n_warmup=200, n_draws=1500, step_size=0.35, n_leapfrog=5, init_scale=1.0, rng=rng_h,
        )
        subs.append(RunSubmission(unimodal_case.case_id, "single_chain_hmc", r, wall_seconds=0.1, draws=d_hu))

    budgets = (BudgetSpec("b_std", 1.0, 1.0),)
    report = score_benchmark([bimodal_case, unimodal_case], subs, budgets=budgets, rungs=DEFAULT_RUNGS)
    s_smc = report.scores[("tempered_smc", "b_std", "Standard")]
    s_hmc = report.scores[("single_chain_hmc", "b_std", "Standard")]
    s_path = report.scores[("mode_hopping_pathological", "b_std", "Standard")]

    assert s_smc is not None and s_hmc is not None and s_path is not None
    assert s_smc > s_hmc > s_path
    assert s_path == 0.0
    assert s_hmc == pytest.approx(0.5, abs=0.15)
    assert s_smc >= 0.85
    assert "S(b, r)" in format_scorecard(report)


@pytest.mark.slow
def test_slice0_end_to_end_with_real_bridgestan():
    report, proof = run_slice0(include_stan=True, n_runs=4, seed=42)
    assert proof.pooled_passes_standard is True
    assert all(v == 0.0 for v in proof.per_run_scores.values())
    # Verify exact_bimodal_2d exercises an active MMD gate while eight_schools_noncentered is diagnostic_only
    by_id = {c.case_id: c for c in report.cases}
    assert by_id["exact_bimodal_2d"].mmd_calibration is not None
    assert by_id["exact_bimodal_2d"].mmd_calibration.status == "active"
    assert by_id["eight_schools_noncentered"].mmd_calibration is not None
    assert by_id["eight_schools_noncentered"].mmd_calibration.status == "diagnostic_only"
    # eight_schools_noncentered reference cannot resolve Precision -> excluded uniformly
    assert any(ex.case_id == "eight_schools_noncentered" and ex.rung == "Precision" for ex in report.exclusions)
    s_smc = report.scores[("tempered_smc", "b_high", "Standard")]
    s_hmc = report.scores[("single_chain_hmc", "b_high", "Standard")]
    s_path = report.scores[("mode_hopping_pathological", "b_high", "Standard")]
    assert s_smc is not None and s_hmc is not None and s_path is not None
    assert s_smc > s_hmc > s_path
