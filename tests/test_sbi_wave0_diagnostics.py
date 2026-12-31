"""Unit tests for Wave 0 PR W0-2: E5 negative-control corrupted-estimator audit,
fixed TARP (bayesflow#859 regression guard), blinded 2-layer MLP C2ST, L-C2ST,
full multi-quantity Modrák SBC, mode-mass recovery, conformal triple, and OOD AUROC/AUPRC."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apin_eval.prism_eval import build_prism_sbi_panel, evaluate_structured_panel_family
from apin_eval.sbi import PriorOnlyNegativeControl
from apin_eval.sbi_diagnostics import (
    compute_conformal_triple,
    compute_modrak_sbc,
    compute_ood_detection_metrics,
    compute_tarp,
    lc2st_test,
    mlp_c2st_accuracy,
    mode_mass_recovery,
    run_negative_control_diagnostic_audit,
)


def test_e5_negative_control_audit_catches_all_7_corruptors_and_keeps_oracle_clean():
    outcomes = run_negative_control_diagnostic_audit(seed=20261231)
    assert set(outcomes.keys()) == {
        "exact_oracle",
        "prior_only",
        "right_marginals_wrong_copula",
        "missing_low_mass_mode",
        "wrong_fixed_mask_jacobian",
        "overdispersed_2x",
        "underdispersed_0.5x",
        "split_leakage",
        "wrong_prior_shift_weights",
    }
    # Clean analytical oracle MUST NOT trigger false-positive rejection
    assert outcomes["exact_oracle"].detected is False, outcomes["exact_oracle"]
    # Every single corruptor MUST be caught
    for name, res in outcomes.items():
        if name == "exact_oracle":
            continue
        assert res.detected is True, f"E5 corruptor {name!r} escaped detection: {res.summary}"


def test_tarp_catches_symmetric_2x_overdispersion_unlike_bayesflow_859():
    rng = np.random.default_rng(77)
    n_eval, m, d = 120, 256, 3
    th_true = rng.standard_normal((n_eval, d))
    y = th_true + rng.normal(0.0, 0.5, size=(n_eval, d))
    # Exact conjugate posterior: N(0.8 y, 0.2 I)
    mu = 0.8 * y
    sd_exact = math.sqrt(0.2)

    exact = [mu[i][None, :] + sd_exact * rng.standard_normal((m, d)) for i in range(n_eval)]
    over2 = [mu[i][None, :] + (2.0 * sd_exact) * rng.standard_normal((m, d)) for i in range(n_eval)]
    under = [mu[i][None, :] + (0.5 * sd_exact) * rng.standard_normal((m, d)) for i in range(n_eval)]

    r_exact = compute_tarp(exact, th_true, rng, bootstrap_refs=4)
    r_over = compute_tarp(over2, th_true, rng, bootstrap_refs=4)
    r_under = compute_tarp(under, th_true, rng, bootstrap_refs=4)

    assert r_exact.ia_error < 0.06 and r_exact.ks_p > 0.05
    assert r_over.ia_error > 0.10 and r_over.ks_p < 0.01
    assert r_under.ia_error > 0.10 and r_under.ks_p < 0.01


def test_mlp_c2st_and_lc2st_calibrated_vs_miscalibrated():
    rng = np.random.default_rng(2026)
    a = rng.standard_normal((300, 3))
    b_same = rng.standard_normal((300, 3))
    # Shift by 1.5 per dim -> Mahalanobis 1.5*sqrt(3)=2.60 -> Bayes optimal acc ~= 0.903
    b_shift = rng.standard_normal((300, 3)) + 1.5

    r_same = mlp_c2st_accuracy(a, b_same, rng, epochs=50)
    r_diff = mlp_c2st_accuracy(a, b_shift, rng, epochs=50)
    assert 0.40 <= r_same.accuracy <= 0.60
    assert r_diff.accuracy > 0.80 and r_diff.p_value_vs_chance < 1e-6

    # L-C2ST: exact posterior passes; mean-shifted posterior fails locally
    n_cal = 140
    th_cal = rng.standard_normal((n_cal, 2))
    y_cal = th_cal + 0.4 * rng.standard_normal((n_cal, 2))
    sd_p = math.sqrt(1.0 / (1.0 + 1.0 / 0.16))
    gain = (1.0 / 0.16) / (1.0 + 1.0 / 0.16)
    approx_good = gain * y_cal + sd_p * rng.standard_normal((n_cal, 2))
    approx_bad = gain * y_cal + 1.2 + sd_p * rng.standard_normal((n_cal, 2))
    y_obs = np.array([0.5, -0.5])
    draws_good = gain * y_obs[None, :] + sd_p * rng.standard_normal((128, 2))
    draws_bad = gain * y_obs[None, :] + 1.2 + sd_p * rng.standard_normal((128, 2))

    res_good = lc2st_test(th_cal, y_cal, approx_good, y_obs, draws_good, rng, n_null=50)
    res_bad = lc2st_test(th_cal, y_cal, approx_bad, y_obs, draws_bad, rng, n_null=50)
    assert res_good.p_value > 0.05
    assert res_bad.p_value < 0.05 and res_bad.stat > res_good.stat


def test_modrak_sbc_catches_sign_flip_blind_to_l2_radius():
    rng = np.random.default_rng(555)
    n_eval, m = 120, 64
    th_true = rng.standard_normal((n_eval, 2))
    # Sign-flipped draws: identical ||theta||^2 radius, completely wrong coordinates!
    flipped = [-th_true[i][None, :] + 0.15 * rng.standard_normal((m, 2)) for i in range(n_eval)]
    sbc = compute_modrak_sbc(flipped, th_true, rng)
    assert sbc.bh_min_p < 1e-4
    assert sbc.max_ks_stat > 0.30
    assert "coord_" in sbc.worst_quantity or "proj_" in sbc.worst_quantity


def test_mode_mass_recovery_conformal_triple_and_ood_auroc():
    rng = np.random.default_rng(321)
    centers = np.array([[-3.0, 0.0], [3.0, 0.0]])
    ref = np.vstack([centers[0] + 0.2 * rng.standard_normal((300, 2)), centers[1] + 0.2 * rng.standard_normal((300, 2))])
    good = np.vstack([centers[0] + 0.2 * rng.standard_normal((300, 2)), centers[1] + 0.2 * rng.standard_normal((300, 2))])
    collapsed = centers[0] + 0.2 * rng.standard_normal((600, 2))

    mm_good = mode_mass_recovery(ref, good)
    mm_bad = mode_mass_recovery(ref, collapsed)
    assert mm_good.n_modes == 2 and mm_good.missing_modes == 0 and mm_good.mode_mass_tv < 0.08
    assert mm_bad.n_modes == 2 and mm_bad.missing_modes == 1 and mm_bad.mode_mass_tv > 0.40

    # Conformal triple reports original AND conformalized separately, and flags infinite widths!
    eval_th = rng.standard_normal((60, 2))
    cal_th = rng.standard_normal((60, 2))
    # Narrow biased intervals -> low original coverage, conformalization restores ~90% with wider finite width
    eval_draws = [0.2 * rng.standard_normal((64, 2)) for _ in range(60)]
    cal_draws = [0.2 * rng.standard_normal((64, 2)) for _ in range(60)]
    trip = compute_conformal_triple(
        eval_draws, eval_th, alpha=0.10, cal_draws_list=cal_draws, cal_thetas=cal_th
    )
    assert trip.original.coverage < 0.50 and trip.original.frac_infinite == 0.0
    assert trip.conformalized is not None
    assert trip.conformalized.coverage >= 0.80
    assert trip.conformalized.mean_finite_width > trip.original.mean_finite_width
    assert trip.conformalized.frac_infinite == 0.0

    # Tiny n_cal = 5 at alpha = 0.10 forces ceil(6 * 0.9) = 6 > 5 -> q_hat = inf -> frac_infinite == 1.0!
    trip_inf = compute_conformal_triple(
        eval_draws[:10], eval_th[:10], alpha=0.10, cal_draws_list=cal_draws[:5], cal_thetas=cal_th[:5]
    )
    assert trip_inf.conformalized is not None
    assert trip_inf.conformalized.frac_infinite == 1.0

    # OOD detection AUROC & AUPRC (exact perfect, random, and tied cases)
    ood_perf = compute_ood_detection_metrics([0.1, 0.2, 0.3], [1.5, 2.0, 2.5])
    assert ood_perf.auroc == pytest.approx(1.0) and ood_perf.auprc == pytest.approx(1.0)
    ood_tied = compute_ood_detection_metrics([1.0, 1.0], [1.0, 1.0])
    assert ood_tied.auroc == pytest.approx(0.5)


def test_prism_eval_populates_w02_diagnostics_end_to_end():
    sf = build_prism_sbi_panel()[0]  # two_moons (has reference_posterior)
    _, rows = evaluate_structured_panel_family(
        sf, [PriorOnlyNegativeControl()], n_sim=64, n_eval=12, n_draws=64, n_ref_cases=2, seed=42
    )
    r = rows[0]
    assert r.tarp_ia_error is not None and 0.0 <= r.tarp_ia_error <= 1.0
    assert r.tarp_ks_p is not None and 0.0 <= r.tarp_ks_p <= 1.0
    assert r.sbc_max_ks_stat is not None and r.sbc_bh_min_p is not None and r.sbc_worst_quantity is not None
    assert r.ref_mlp_c2st_mean is not None and r.ref_mlp_c2st_mean > 0.65
    assert r.ref_mode_mass_tv_mean is not None and r.ref_missing_modes_total is not None
    assert r.conformal_orig_cov90 is not None and r.conformal_orig_width is not None
    assert r.conformal_orig_frac_inf == 0.0
