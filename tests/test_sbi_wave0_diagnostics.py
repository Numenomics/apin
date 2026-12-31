"""Unit tests for Wave 0 PR W0-2: E5 negative-control corrupted-estimator audit,
fixed TARP (independent/LOO box + y-dependent refs + bayesflow#859 guard), blinded 2-layer
MLP C2ST (group-safe), L-C2ST, scale-free Modrák SBC, density-valley mode-mass recovery,
dimension-invariant joint credible/conformal triple, normalization check, and ±inf OOD AUROC."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apin_eval.prism_eval import build_prism_sbi_panel, evaluate_structured_panel_family
from apin_eval.sbi import PriorOnlyNegativeControl
from apin_eval.sbi_diagnostics import (
    _discover_reference_modes,
    check_density_normalization,
    compute_conformal_triple,
    compute_modrak_sbc,
    compute_ood_detection_metrics,
    compute_tarp,
    lc2st_test,
    mlp_c2st_accuracy,
    mode_mass_recovery,
    run_negative_control_diagnostic_audit,
)


def test_e5_negative_control_audit_catches_all_7_corruptors_across_seeds():
    # Multi-seed stability check (3 seeds): oracle clean and every corruptor caught reliably
    for seed in (20261231, 20261232, 20261233):
        outcomes = run_negative_control_diagnostic_audit(seed=seed, alpha=0.01)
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
        assert outcomes["exact_oracle"].detected is False, (seed, outcomes["exact_oracle"])
        for name, res in outcomes.items():
            if name == "exact_oracle":
                continue
            assert res.detected is True, f"seed={seed} corruptor {name!r} escaped: {res.summary}"


def test_tarp_small_n_high_d_unbiased_and_catches_2x_overdispersion_and_prior_only():
    rng = np.random.default_rng(77)
    # P1-3 regression guard: d=10, n=8 with independent ref_bounds has near-nominal FPR & ~0 ATC bias!
    d = 10
    sd_post = math.sqrt(0.2)
    ref_b = (np.full(d, -3.0), np.full(d, 3.0))
    n_rep = 80
    fp_count = 0
    atcs = []
    for _ in range(n_rep):
        th = rng.standard_normal((8, d))
        y = th + rng.normal(0.0, 0.5, size=(8, d))
        mu = 0.8 * y
        ex = [mu[i][None, :] + sd_post * rng.standard_normal((128, d)) for i in range(8)]
        r = compute_tarp(ex, th, rng, ref_bounds=ref_b)
        atcs.append(r.atc)
        if r.ks_p < 0.05:
            fp_count += 1
    assert fp_count / n_rep <= 0.14  # nominal 0.05 (previously 0.12-0.91!)
    assert abs(float(np.mean(atcs))) < 0.06  # unbiased ATC (previously +0.34!)

    # 2x overdispersion & 0.5x underdispersion caught cleanly (bayesflow#859 guard)
    th96 = rng.standard_normal((96, 3))
    y96 = th96 + rng.normal(0.0, 0.5, size=(96, 3))
    mu96 = 0.8 * y96
    rb3 = (np.full(3, -3.0), np.full(3, 3.0))
    over2 = [mu96[i][None, :] + (2.0 * sd_post) * rng.standard_normal((256, 3)) for i in range(96)]
    under = [mu96[i][None, :] + (0.5 * sd_post) * rng.standard_normal((256, 3)) for i in range(96)]
    r_over = compute_tarp(over2, th96, rng, ref_bounds=rb3, bootstrap_refs=4)
    r_under = compute_tarp(under, th96, rng, ref_bounds=rb3, bootstrap_refs=4)
    assert r_over.ia_error > 0.10 and r_over.ks_p < 0.01
    assert r_under.ia_error > 0.10 and r_under.ks_p < 0.01

    # P1-4: y-dependent reference points catch prior-only while keeping exact posterior clean!
    prior_only = [rng.standard_normal((256, 3)) for _ in range(96)]
    exact96 = [mu96[i][None, :] + sd_post * rng.standard_normal((256, 3)) for i in range(96)]
    y_refs = 0.8 * y96 + 0.3 * rng.standard_normal((96, 3))
    r_ex_y = compute_tarp(exact96, th96, rng, ref_bounds=rb3, ref_points=y_refs)
    r_pr_y = compute_tarp(prior_only, th96, rng, ref_bounds=rb3, ref_points=y_refs)
    assert r_ex_y.ks_p > 0.05
    assert r_pr_y.ks_p < 1e-4


def test_mode_discovery_valley_guard_rejects_unimodal_uniform_semicircle_and_correlated_gaussian():
    # P1-1 regression guard: unimodal/curved shapes MUST NOT be split into fake modes!
    rng = np.random.default_rng(404)
    long_unif = np.column_stack([rng.uniform(-5.0, 5.0, 500), rng.uniform(-0.2, 0.2, 500)])
    angles = rng.uniform(0.0, math.pi, 500)
    semicircle = np.column_stack([np.cos(angles), np.sin(angles)]) + rng.normal(0.0, 0.04, (500, 2))
    z = rng.standard_normal((500, 2))
    corr99 = np.column_stack([z[:, 0], 0.99 * z[:, 0] + math.sqrt(1.0 - 0.99**2) * z[:, 1]])

    assert _discover_reference_modes(long_unif).shape[0] == 1
    assert _discover_reference_modes(semicircle).shape[0] == 1
    assert _discover_reference_modes(corr99).shape[0] == 1

    # Genuine separated bimodal mixture IS discovered as 2 modes
    bimodal = np.vstack([
        np.array([-3.0, 0.0]) + 0.25 * rng.standard_normal((250, 2)),
        np.array([3.0, 0.0]) + 0.25 * rng.standard_normal((250, 2)),
    ])
    assert _discover_reference_modes(bimodal).shape[0] == 2


def test_joint_credible_box_is_dimension_invariant_and_conformal_triple_exposes_inf():
    # P1-2 regression guard: exact posterior MUST achieve ~0.90 joint coverage even at d=10!
    rng = np.random.default_rng(999)
    n_eval, d = 120, 10
    th_true = rng.standard_normal((n_eval, d))
    exact_draws = [rng.standard_normal((512, d)) for _ in range(n_eval)]
    trip = compute_conformal_triple(exact_draws, th_true, alpha=0.10)
    assert 0.82 <= trip.original.coverage <= 0.97, trip.original
    assert trip.original.frac_infinite == 0.0 and trip.original.mean_finite_width > 0.0

    # Split-conformalization restores narrow biased intervals to >= 0.80 and flags tiny n_cal inf!
    narrow = [0.2 * rng.standard_normal((64, 2)) for _ in range(60)]
    th2 = rng.standard_normal((60, 2))
    trip_c = compute_conformal_triple(narrow, th2, alpha=0.10, cal_draws_list=narrow, cal_thetas=th2)
    assert trip_c.original.coverage < 0.30
    assert trip_c.conformalized is not None and trip_c.conformalized.coverage >= 0.80
    trip_inf = compute_conformal_triple(narrow[:10], th2[:10], alpha=0.10, cal_draws_list=narrow[:5], cal_thetas=th2[:5])
    assert trip_inf.conformalized is not None and trip_inf.conformalized.frac_infinite == 1.0


def test_scale_free_modrak_sbc_group_safe_mlp_c2st_lc2st_and_inf_ood():
    rng = np.random.default_rng(2026)
    # P2 scale-free SBC: 10x coordinate scaling MUST NOT blind flipped-copula detection!
    n_eval = 120
    scale = np.array([10.0, 1.0])
    z = rng.standard_normal((n_eval, 2))
    th = np.column_stack([z[:, 0], 0.85 * z[:, 0] + math.sqrt(1 - 0.85**2) * z[:, 1]]) * scale
    flip = []
    for i in range(n_eval):
        u = rng.standard_normal((64, 2))
        d_i = np.column_stack([u[:, 0], -0.85 * u[:, 0] + math.sqrt(1 - 0.85**2) * u[:, 1]]) * scale
        flip.append(d_i)
    sbc = compute_modrak_sbc(flip, th, rng, prior_scale=scale)
    assert sbc.bh_min_p < 0.01

    # P2 group-safe MLP C2ST: upsampling 64 identical-distribution draws to 256 must NOT inflate accuracy,
    # and duplicate groups suppress the non-independent binomial p-value (NaN instead of anti-conservative)!
    base64 = rng.standard_normal((64, 2))
    idx = rng.integers(0, 64, size=256)
    ref256 = rng.standard_normal((256, 2))
    r_grp = mlp_c2st_accuracy(ref256, base64[idx], rng, cand_groups=idx, epochs=40)
    assert r_grp.accuracy <= 0.62
    assert math.isnan(r_grp.p_value_vs_chance)

    # P1-3 normalization fail-closed guard: NaN, +inf, and extreme ratio overflow MUST fail!
    def _ref_1d(n_mc: int, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pts = r.standard_normal((n_mc, 1))
        log_r = -0.5 * (math.log(2.0 * math.pi) + np.sum(pts * pts, axis=1))
        return pts, log_r

    res_nan = check_density_normalization(lambda p: np.full(p.shape[0], math.nan), _ref_1d, rng, n_mc=512)
    res_posinf = check_density_normalization(lambda p: np.full(p.shape[0], math.inf), _ref_1d, rng, n_mc=512)
    res_overflow = check_density_normalization(lambda p: np.full(p.shape[0], 500.0), _ref_1d, rng, n_mc=512)
    res_neginf = check_density_normalization(lambda p: np.full(p.shape[0], -math.inf), _ref_1d, rng, n_mc=512)
    assert not res_nan.passed and not res_posinf.passed and not res_overflow.passed and not res_neginf.passed

    # P2 OOD AUROC preserves +inf scores (not dropped!) and counts NaNs
    ood_inf = compute_ood_detection_metrics([0.1, 0.2, 0.3, 0.4], [math.inf, math.inf, math.inf, 0.15])
    assert ood_inf.auroc == pytest.approx(0.8125)
    ood_nan = compute_ood_detection_metrics([0.1, math.nan, 0.2], [1.0, 2.0])
    assert ood_nan.n_nan_dropped == 1 and ood_nan.auroc == pytest.approx(1.0)


def test_prism_eval_populates_w02_diagnostics_end_to_end():
    sf_tm = build_prism_sbi_panel()[0]  # two_moons (has mode_labeller -> 2 exact modes!)
    sf_gl = build_prism_sbi_panel()[3]  # gaussian_linear_10d (unimodal -> mode_labeller is None!)
    _, rows_tm = evaluate_structured_panel_family(
        sf_tm, [PriorOnlyNegativeControl()], n_sim=64, n_eval=12, n_draws=64, n_ref_cases=2, seed=42
    )
    r = rows_tm[0]
    assert r.tarp_ia_error is not None and 0.0 <= r.tarp_ia_error <= 1.0
    assert r.tarp_y_dep_ks_p is not None and 0.0 <= r.tarp_y_dep_ks_p <= 1.0
    assert r.sbc_max_ks_stat is not None and r.sbc_bh_min_p is not None
    assert r.ref_mlp_c2st_mean is not None and r.ref_mlp_c2st_mean > 0.65
    assert r.ref_mode_mass_tv_mean is not None and r.ref_missing_modes_total is not None
    assert r.joint_cred90_cov is not None and r.joint_cred90_width is not None and r.joint_cred90_frac_inf == 0.0

    # Unimodal family without mode_labeller MUST leave ref_mode_mass_tv_mean=None (zero fake modes!)
    _, rows_gl = evaluate_structured_panel_family(
        sf_gl, [PriorOnlyNegativeControl()], n_sim=64, n_eval=12, n_draws=64, n_ref_cases=2, seed=42
    )
    assert rows_gl[0].ref_mode_mass_tv_mean is None
    assert rows_gl[0].ref_missing_modes_total is None
