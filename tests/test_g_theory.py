"""Unit and integration tests for G-theory reliability (G, Phi, SNR) and D-study diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from apin_eval.g_theory import (
    GTheoryObservation,
    ProfileKey,
    VarianceComponents,
    _encode_design,
    _method_weight_matrix,
    analyze_by_profile,
    analyze_g_theory,
    compute_d_study,
    compute_top_k_diagnostic,
    compute_unbalanced_reliability,
    fit_crossed_reml,
    format_g_theory_report,
    load_apin_run_v1_files,
    observations_from_open_ended,
)
from apin_eval.open_ended import aggregate_open_ended, score_open_ended_run

ROOT = Path(__file__).resolve().parents[1]


def _make_balanced_observations(
    y_3d: np.ndarray,
    *,
    arena: str = "posterior",
    hardware_profile: str = "cpu-1",
    split: str = "dev",
) -> list[GTheoryObservation]:
    n_m, n_t, n_r = y_3d.shape
    obs: list[GTheoryObservation] = []
    for m in range(n_m):
        for t in range(n_t):
            for r in range(n_r):
                obs.append(
                    GTheoryObservation(
                        method_id=f"m{m}",
                        target_id=f"t{t}",
                        seed_id=r,
                        value=float(y_3d[m, t, r]),
                        status="ok",
                        arena=arena,
                        hardware_profile=hardware_profile,
                        split=split,
                    )
                )
    return obs


# ---------------------------------------------------------------------------
# 1. Exact closed-form balanced ANOVA = REML and G/Phi/SNR identities
# ---------------------------------------------------------------------------


def test_balanced_reml_matches_closed_form_anova_and_identities() -> None:
    rng = np.random.default_rng(123)
    n_m, n_t, r = 5, 8, 4
    m_eff = rng.normal(0.0, 2.2, size=n_m)
    t_eff = rng.normal(0.0, 1.4, size=n_t)
    mt_eff = rng.normal(0.0, 0.9, size=(n_m, n_t))
    e_eff = rng.normal(0.0, 0.6, size=(n_m, n_t, r))
    y = 3.5 + m_eff[:, None, None] + t_eff[None, :, None] + mt_eff[:, :, None] + e_eff

    # Closed-form balanced ANOVA mean squares.
    grand = float(np.mean(y))
    m_means = np.mean(y, axis=(1, 2))
    t_means = np.mean(y, axis=(0, 2))
    mt_means = np.mean(y, axis=2)

    ms_m = float(n_t * r * np.sum((m_means - grand) ** 2) / (n_m - 1))
    ms_t = float(n_m * r * np.sum((t_means - grand) ** 2) / (n_t - 1))
    ms_mt = float(r * np.sum((mt_means - m_means[:, None] - t_means[None, :] + grand) ** 2) / ((n_m - 1) * (n_t - 1)))
    ms_e = float(np.sum((y - mt_means[:, :, None]) ** 2) / (n_m * n_t * (r - 1)))

    s_e_exact = ms_e
    s_mt_exact = (ms_mt - ms_e) / r
    s_t_exact = (ms_t - ms_mt) / (n_m * r)
    s_m_exact = (ms_m - ms_mt) / (n_t * r)
    assert min(s_e_exact, s_mt_exact, s_t_exact, s_m_exact) > 0.0

    obs = _make_balanced_observations(y)
    rep = analyze_g_theory(obs, metric="raw", seed_structure="none")
    vc = rep.variance_components

    assert vc.converged
    assert rep.is_balanced
    assert math.isclose(vc.grand_mean, grand, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(vc.sigma_m_sq, s_m_exact, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(vc.sigma_t_sq, s_t_exact, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(vc.sigma_mt_sq, s_mt_exact, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(vc.sigma_e_sq, s_e_exact, rel_tol=1e-4, abs_tol=1e-5)

    # Exact G-theory identities.
    expected_delta = vc.sigma_mt_sq / n_t + vc.sigma_e_sq / (n_t * r)
    expected_delta_abs = (vc.sigma_t_sq + vc.sigma_mt_sq) / n_t + vc.sigma_e_sq / (n_t * r)
    assert math.isclose(rep.sigma_delta_sq, expected_delta, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rep.sigma_delta_abs_sq, expected_delta_abs, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rep.g_coeff, rep.balanced_g_coeff, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rep.phi_coeff, rep.balanced_phi_coeff, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rep.snr, rep.g_coeff / (1.0 - rep.g_coeff), rel_tol=1e-12)
    assert math.isclose(rep.g_coeff, rep.snr / (1.0 + rep.snr), rel_tol=1e-12)
    assert math.isclose(rep.snr_phi, rep.phi_coeff / (1.0 - rep.phi_coeff), rel_tol=1e-12)
    assert rep.g_coeff >= rep.phi_coeff


# ---------------------------------------------------------------------------
# 2. Zero variance component edge cases
# ---------------------------------------------------------------------------


def test_zero_variance_all_constant() -> None:
    y = np.full((3, 4, 2), 7.25)
    rep = analyze_g_theory(_make_balanced_observations(y), metric="raw")
    vc = rep.variance_components
    assert vc.grand_mean == pytest.approx(7.25)
    assert vc.sigma_m_sq == 0.0
    assert vc.sigma_t_sq == 0.0
    assert vc.sigma_mt_sq == 0.0
    assert vc.sigma_e_sq == 0.0
    assert vc.boundary_sigma_m_zero is True
    assert rep.g_coeff == 0.0
    assert rep.phi_coeff == 0.0
    assert rep.snr == 0.0
    assert rep.d_study.recommendation == "zero_method_variance"
    assert all(t.n_star_at_current_r is None for t in rep.d_study.thresholds)


def test_zero_noise_additive_signal_gives_g_one_and_infinite_snr() -> None:
    m_eff = np.array([-2.0, 0.0, 2.0, 4.0])
    t_eff = np.array([-1.5, -0.5, 0.5, 1.5, 3.0])
    y = 1.0 + m_eff[:, None, None] + t_eff[None, :, None] + np.zeros((4, 5, 3))
    rep = analyze_g_theory(_make_balanced_observations(y), metric="raw")
    vc = rep.variance_components
    assert vc.sigma_m_sq == pytest.approx(float(np.var(m_eff, ddof=1)), rel=1e-6)
    assert vc.sigma_t_sq == pytest.approx(float(np.var(t_eff, ddof=1)), rel=1e-6)
    assert vc.sigma_mt_sq == 0.0
    assert vc.sigma_e_sq == 0.0
    assert rep.g_coeff == 1.0
    assert math.isinf(rep.snr) and rep.snr > 0.0
    # Absolute reliability Phi is still < 1.0 because sigma_T^2 > 0.
    expected_phi = vc.sigma_m_sq / (vc.sigma_m_sq + vc.sigma_t_sq / 5.0)
    assert rep.phi_coeff == pytest.approx(expected_phi, rel=1e-12)
    assert rep.d_study.recommendation == "already_met"


def test_zero_method_variance_boundary_reml() -> None:
    rng = np.random.default_rng(7)
    n_m, n_t, r = 4, 6, 3
    # Identical methods (sigma_M^2 = 0) with target and residual variance.
    t_eff = rng.normal(0.0, 2.0, size=n_t)
    y = t_eff[None, :, None] + rng.normal(0.0, 1.0, size=(n_m, n_t, r))
    # Force exact equal method means so REML hits the sigma_M^2 = 0 boundary deterministically.
    y = y - np.mean(y, axis=(1, 2), keepdims=True)
    rep = analyze_g_theory(_make_balanced_observations(y), metric="raw")
    assert rep.variance_components.sigma_m_sq <= 1e-12
    assert rep.variance_components.boundary_sigma_m_zero is True
    assert rep.g_coeff <= 1e-10
    assert rep.snr <= 1e-10


def test_zero_residual_variance_with_interaction() -> None:
    rng = np.random.default_rng(11)
    n_m, n_t, r = 4, 6, 3
    m_eff = rng.normal(0.0, 2.0, size=n_m)
    t_eff = rng.normal(0.0, 1.0, size=n_t)
    mt_eff = rng.normal(0.0, 0.8, size=(n_m, n_t))
    # Identical replicates within each (m, t) cell -> sigma_e^2 = 0 exactly.
    y = np.repeat((m_eff[:, None] + t_eff[None, :] + mt_eff)[:, :, None], r, axis=2)
    rep = analyze_g_theory(_make_balanced_observations(y), metric="raw")
    vc = rep.variance_components
    assert vc.sigma_e_sq == 0.0
    assert vc.sigma_mt_sq > 0.0
    assert vc.residual_confounded is False
    # With sigma_e^2 = 0, adding replicates cannot improve SNR.
    assert rep.d_study.marginal_snr_per_replicate == 0.0


# ---------------------------------------------------------------------------
# 3. Single replicate (r = 1) confounded residual
# ---------------------------------------------------------------------------


def test_single_replicate_flags_confounded_residual_and_exact_g_phi() -> None:
    rng = np.random.default_rng(29)
    n_m, n_t = 5, 10
    m_eff = rng.normal(0.0, 2.5, size=n_m)
    t_eff = rng.normal(0.0, 1.5, size=n_t)
    err = rng.normal(0.0, 1.0, size=(n_m, n_t, 1))
    y = m_eff[:, None, None] + t_eff[None, :, None] + err

    rep = analyze_g_theory(_make_balanced_observations(y), metric="raw")
    vc = rep.variance_components
    assert vc.residual_confounded is True
    assert vc.sigma_e_sq == 0.0
    assert vc.sigma_mt_sq > 0.0

    # Exact closed-form G(n) and Phi(n) for single replicate.
    assert rep.g_coeff == pytest.approx(vc.sigma_m_sq / (vc.sigma_m_sq + vc.sigma_mt_sq / n_t), rel=1e-12)
    assert rep.phi_coeff == pytest.approx(
        vc.sigma_m_sq / (vc.sigma_m_sq + (vc.sigma_t_sq + vc.sigma_mt_sq) / n_t), rel=1e-12
    )
    assert rep.d_study.marginal_snr_per_replicate is None
    for th in rep.d_study.thresholds:
        assert th.r_star_at_current_n is None
        assert th.achievable_by_replicates_only is False
        assert th.n_star_at_current_r is not None and th.n_star_at_current_r >= 1


# ---------------------------------------------------------------------------
# 4. Shared-seed covariance (target_seed and crossed)
# ---------------------------------------------------------------------------


def test_shared_seed_model_recovers_ts_variance_and_boosts_g_snr() -> None:
    rng = np.random.default_rng(99)
    n_m, n_t, r = 5, 8, 5
    m_eff = rng.normal(0.0, 1.5, size=n_m)
    t_eff = rng.normal(0.0, 1.0, size=n_t)
    mt_eff = rng.normal(0.0, 0.3, size=(n_m, n_t))
    ts_eff = rng.normal(0.0, 2.5, size=(n_t, r))  # strong shared-seed effect per target
    e_eff = rng.normal(0.0, 0.25, size=(n_m, n_t, r))
    y = m_eff[:, None, None] + t_eff[None, :, None] + mt_eff[:, :, None] + ts_eff[None, :, :] + e_eff

    obs = _make_balanced_observations(y)
    rep_indep = analyze_g_theory(obs, metric="raw", seed_structure="none")
    rep_shared = analyze_g_theory(obs, metric="raw", seed_structure="target_seed")

    assert rep_shared.variance_components.sigma_ts_sq > 2.0
    assert rep_shared.variance_components.sigma_e_sq < 0.2 * rep_indep.variance_components.sigma_e_sq
    # Modeling shared-seed covariance shrinks residual error and strictly increases relative G and SNR.
    assert rep_shared.g_coeff > rep_indep.g_coeff
    assert rep_shared.snr > rep_indep.snr


def test_crossed_seed_structure_captures_global_seed_effect_in_phi_only() -> None:
    rng = np.random.default_rng(101)
    n_m, n_t, r = 4, 6, 5
    m_eff = rng.normal(0.0, 1.8, size=n_m)
    t_eff = rng.normal(0.0, 0.5, size=n_t)
    s_eff = rng.normal(0.0, 3.0, size=r)  # large global seed shift
    e_eff = rng.normal(0.0, 0.3, size=(n_m, n_t, r))
    y = m_eff[:, None, None] + t_eff[None, :, None] + s_eff[None, None, :] + e_eff

    obs = _make_balanced_observations(y)
    rep = analyze_g_theory(obs, metric="raw", seed_structure="crossed")
    vc = rep.variance_components
    assert vc.sigma_s_sq > 1.0
    # Global seed cancels in relative G but enters absolute Phi via sigma_S^2 / r.
    assert rep.g_coeff > 0.90
    assert rep.phi_coeff < rep.g_coeff - 0.15


# ---------------------------------------------------------------------------
# 5. Unbalanced coverage: exact REML contrast covariance vs naive balanced
# ---------------------------------------------------------------------------


def test_unbalanced_disjoint_targets_penalizes_g_relative_to_balanced_plugin() -> None:
    # Two methods evaluated on DISJOINT target sets with strong target variance sigma_T^2.
    # Naive balanced plugin ignores sigma_T^2 in relative error, whereas exact contrast
    # variance Omega_{aa} + Omega_{bb} - 2 Omega_{ab} includes 2 * sigma_T^2 / n!
    obs: list[GTheoryObservation] = []
    # Method A on targets t0..t3, Method B on targets t4..t7, Method C on all t0..t7
    rng = np.random.default_rng(55)
    t_eff = {f"t{i}": float(rng.normal(0.0, 4.0)) for i in range(8)}
    m_eff = {"A": 2.0, "B": 0.0, "C": -2.0}
    coverage = {
        "A": [f"t{i}" for i in range(4)],
        "B": [f"t{i}" for i in range(4, 8)],
        "C": [f"t{i}" for i in range(8)],
    }
    for m, t_list in coverage.items():
        for t in t_list:
            for s in range(3):
                val = m_eff[m] + t_eff[t] + float(rng.normal(0.0, 0.3))
                obs.append(GTheoryObservation(method_id=m, target_id=t, seed_id=s, value=val))

    rep = analyze_g_theory(obs, metric="raw", seed_structure="none")
    assert not rep.is_balanced
    assert rep.variance_components.sigma_t_sq > 2.0
    # Exact unbalanced G must be strictly lower than naive balanced plugin G.
    assert rep.g_coeff < rep.balanced_g_coeff - 0.05

    # Check exact analytical contrast variance for (A, B) which share 0 targets.
    vc = rep.variance_components
    ab = next(c for c in rep.pairwise_contrasts if {c.method_a, c.method_b} == {"A", "B"})
    assert ab.n_shared_targets == 0
    expected_var_ab = 2.0 * (vc.sigma_t_sq / 4.0 + vc.sigma_mt_sq / 4.0 + vc.sigma_e_sq / 12.0)
    assert ab.reml_se == pytest.approx(math.sqrt(expected_var_ab), rel=1e-12)


def test_unbalanced_replicate_counts_match_exact_quadratic_form() -> None:
    # Unequal replicate counts across (m, t) cells.
    obs = [
        GTheoryObservation("m0", "t0", 0, 1.0),
        GTheoryObservation("m0", "t0", 1, 1.4),
        GTheoryObservation("m0", "t0", 2, 0.8),
        GTheoryObservation("m0", "t1", 0, 2.2),
        GTheoryObservation("m1", "t0", 0, 0.2),
        GTheoryObservation("m1", "t1", 0, 1.1),
        GTheoryObservation("m1", "t1", 1, 1.5),
    ]
    vc = VarianceComponents(
        grand_mean=1.0,
        sigma_m_sq=2.0,
        sigma_t_sq=1.5,
        sigma_mt_sq=0.6,
        sigma_s_sq=0.0,
        sigma_ts_sq=0.0,
        sigma_e_sq=0.9,
        total_variance=5.0,
        reml_log_likelihood=0.0,
        converged=True,
        seed_structure="none",
        residual_confounded=False,
        boundary_sigma_m_zero=False,
    )
    enc = _encode_design(
        [o.method_id for o in obs],
        [o.target_id for o in obs],
        [o.seed_id for o in obs],
        [float(o.value or 0.0) for o in obs],
    )
    s_delta, s_delta_abs, g, phi, snr, _, _, _, _, contrasts = compute_unbalanced_reliability(enc, vc)

    # Analytical calculation for m0 (r=[3, 1]) and m1 (r=[1, 2]) on shared targets t0, t1 (weights 1/2 each):
    # Target effect cancels completely because both methods weight t0 and t1 by 1/2!
    # Var(mu_0 - mu_1 | M) = 2 * (sigma_mt^2 / 2) + sigma_e^2 * (1/4 * (1/3 + 1/1) + 1/4 * (1/1 + 1/2))
    expected_pair_var = 2.0 * (vc.sigma_mt_sq / 2.0) + vc.sigma_e_sq * (
        0.25 * (1.0 / 3.0 + 1.0) + 0.25 * (1.0 + 0.5)
    )
    assert contrasts[0].reml_se == pytest.approx(math.sqrt(expected_pair_var), rel=1e-12)
    assert s_delta == pytest.approx(0.5 * expected_pair_var, rel=1e-12)
    assert g == pytest.approx(vc.sigma_m_sq / (vc.sigma_m_sq + s_delta), rel=1e-12)
    assert snr == pytest.approx(g / (1.0 - g), rel=1e-12)
    # Absolute error averages Omega_00 and Omega_11.
    omega_00 = vc.sigma_t_sq / 2.0 + vc.sigma_mt_sq / 2.0 + vc.sigma_e_sq * 0.25 * (1.0 / 3.0 + 1.0)
    omega_11 = vc.sigma_t_sq / 2.0 + vc.sigma_mt_sq / 2.0 + vc.sigma_e_sq * 0.25 * (1.0 + 0.5)
    assert s_delta_abs == pytest.approx(0.5 * (omega_00 + omega_11), rel=1e-12)
    assert phi == pytest.approx(vc.sigma_m_sq / (vc.sigma_m_sq + s_delta_abs), rel=1e-12)


# ---------------------------------------------------------------------------
# 6. Scales & explicit failure/timeout/zero-ESS handling
# ---------------------------------------------------------------------------


def test_failures_timeouts_and_zero_ess_are_retained_across_scales() -> None:
    obs = [
        GTheoryObservation("fast_good", "t0", 0, 1000.0, status="ok", baseline_value=100.0),
        GTheoryObservation("fast_good", "t0", 1, 1200.0, status="ok", baseline_value=110.0),
        GTheoryObservation("fast_good", "t1", 0, 800.0, status="ok", baseline_value=100.0),
        GTheoryObservation("fast_good", "t1", 1, 900.0, status="ok", baseline_value=95.0),
        GTheoryObservation("flaky", "t0", 0, 0.0, status="ok", baseline_value=100.0),  # zero-ESS!
        GTheoryObservation("flaky", "t0", 1, None, status="timeout", baseline_value=110.0),
        GTheoryObservation("flaky", "t1", 0, 500.0, status="ok", baseline_value=100.0),
        GTheoryObservation("flaky", "t1", 1, None, status="crash", baseline_value=95.0),
    ]
    # log10_ess_per_s retains all 8 observations (3 failed/zero-ESS).
    rep_ess = analyze_g_theory(obs, metric="log10_ess_per_s")
    assert rep_ess.n_observations == 8
    assert rep_ess.failures.n_total == 8
    assert rep_ess.failures.n_ok == 5
    assert rep_ess.failures.n_failed == 3
    assert rep_ess.failures.per_method_failure_rate["fast_good"] == 0.0
    assert rep_ess.failures.per_method_failure_rate["flaky"] == 0.75
    assert rep_ess.method_means["fast_good"] > rep_ess.method_means["flaky"]

    # log10_speedup retains all 8 observations and computes log10(val / baseline).
    rep_spd = analyze_g_theory(obs, metric="log10_speedup")
    assert rep_spd.n_observations == 8
    assert rep_spd.failures.n_failed == 3
    assert rep_spd.method_means["fast_good"] > 0.9  # ~10x speedup -> log10 ~ 1.0
    assert rep_spd.method_means["fast_good"] > rep_spd.method_means["flaky"]


def test_analyze_g_theory_refuses_pooling_across_profiles() -> None:
    obs = [
        GTheoryObservation("m0", "t0", 0, 1.0, arena="posterior", hardware_profile="cpu-1", split="dev"),
        GTheoryObservation("m1", "t0", 0, 2.0, arena="posterior", hardware_profile="gpu-T4", split="dev"),
    ]
    with pytest.raises(ValueError, match="multiple.*profiles"):
        analyze_g_theory(obs, metric="raw")

    by_prof = analyze_by_profile(obs, metric="raw")
    assert set(by_prof.keys()) == {
        ProfileKey("posterior", "cpu-1", "dev"),
        ProfileKey("posterior", "gpu-T4", "dev"),
    }


# ---------------------------------------------------------------------------
# 7. D-study closed-form budgets & bottleneck recommendations
# ---------------------------------------------------------------------------


def test_d_study_closed_form_budgets_and_asymptotic_ceiling() -> None:
    # sigma_M^2 = 1.0, sigma_MT^2 = 0.5, sigma_e^2 = 0.2, n0 = 4, r0 = 2.
    # For G* = 0.90 (SNR* = 9):
    #   n*(r=2) = ceil(9 * (0.5 + 0.2/2) / 1.0) = ceil(5.4) = 6
    #   Asymptotic G(n=4, inf) = 1.0 / (1.0 + 0.5/4) = 1 / 1.125 = 0.8889 < 0.90 -> r* unachievable!
    vc = VarianceComponents(
        grand_mean=0.0,
        sigma_m_sq=1.0,
        sigma_t_sq=0.5,
        sigma_mt_sq=0.5,
        sigma_s_sq=0.0,
        sigma_ts_sq=0.0,
        sigma_e_sq=0.2,
        total_variance=2.2,
        reml_log_likelihood=0.0,
        converged=True,
        seed_structure="none",
        residual_confounded=False,
        boundary_sigma_m_zero=False,
    )
    ds = compute_d_study(vc, current_n=4, current_r=2, thresholds=(0.80, 0.90))
    t80, t90 = ds.thresholds

    # G* = 0.80 (SNR* = 4): slack = 1/4 - 0.5/4 = 0.125 > 0 -> r* = ceil(0.2 / (4 * 0.125)) = ceil(0.4) = 1
    assert t80.target_snr == pytest.approx(4.0)
    assert t80.n_star_at_current_r == 3  # ceil(4 * 0.6) = 3
    assert t80.achievable_by_replicates_only is True
    assert t80.r_star_at_current_n == 1

    # G* = 0.90 (SNR* = 9):
    assert t90.target_snr == pytest.approx(9.0)
    assert t90.n_star_at_current_r == 6
    assert t90.asymptotic_g_at_current_n == pytest.approx(1.0 / 1.125)
    assert t90.achievable_by_replicates_only is False
    assert t90.r_star_at_current_n is None
    assert ds.recommendation == "add_targets"

    # Now test replicate-bottlenecked regime: sigma_MT^2 = 0.01, sigma_e^2 = 4.0, n0 = 10, r0 = 1.
    vc_rep = VarianceComponents(
        grand_mean=0.0,
        sigma_m_sq=1.0,
        sigma_t_sq=0.1,
        sigma_mt_sq=0.01,
        sigma_s_sq=0.0,
        sigma_ts_sq=0.0,
        sigma_e_sq=4.0,
        total_variance=5.11,
        reml_log_likelihood=0.0,
        converged=True,
        seed_structure="none",
        residual_confounded=False,
        boundary_sigma_m_zero=False,
    )
    ds_rep = compute_d_study(vc_rep, current_n=10, current_r=1, thresholds=(0.90,))
    assert ds_rep.marginal_snr_per_replicate is not None
    assert ds_rep.marginal_snr_per_replicate > ds_rep.marginal_snr_per_target
    assert ds_rep.recommendation == "add_replicates"
    assert ds_rep.thresholds[0].achievable_by_replicates_only is True
    # slack = 1/9 - 0.01/10 = 0.110111... -> r* = ceil(4.0 / (10 * 0.110111...)) = ceil(3.6327) = 4
    assert ds_rep.thresholds[0].r_star_at_current_n == 4


# ---------------------------------------------------------------------------
# 8. Top-k variance-collapse diagnostic
# ---------------------------------------------------------------------------


def test_top_k_diagnostic_detects_collapse_without_post_selection_bias() -> None:
    rng = np.random.default_rng(2026)
    n_t, r = 8, 3
    # 3 tied top contenders (true mean = 5.0) + 3 clearly weaker contenders (mean = 0.0, -2.0, -4.0).
    true_means = {"top1": 5.0, "top2": 5.0, "top3": 5.0, "weak1": 0.0, "weak2": -2.0, "weak3": -4.0}
    t_eff = rng.normal(0.0, 1.0, size=n_t)

    obs: list[GTheoryObservation] = []
    for m, mu in true_means.items():
        for t in range(n_t):
            for s in range(r):
                val = mu + t_eff[t] + float(rng.normal(0.0, 0.5))
                obs.append(GTheoryObservation(m, f"t{t}", s, val))

    rep = analyze_g_theory(
        obs,
        metric="raw",
        top_k_values=(3,),
        top_k_cohorts={3: ("top1", "top2", "top3")},
        n_bootstrap=30,
        bootstrap_seed=42,
    )
    # Overall reliability is very high (strong gap between top and weak methods).
    assert rep.g_coeff > 0.95
    assert len(rep.top_k) == 1
    tk = rep.top_k[0]
    assert tk.selection_mode == "external_cohort"
    assert tk.cohort_methods == ("top1", "top2", "top3")
    # Among the 3 tied top contenders, sigma_M^2 collapses dramatically and bootstrap CI reaches 0.
    assert tk.variance_components.sigma_m_sq < 0.05 * rep.variance_components.sigma_m_sq
    assert tk.g_coeff < rep.g_coeff - 0.20
    assert tk.bootstrap_g_ci is not None
    assert tk.bootstrap_g_ci[0] == pytest.approx(0.0, abs=1e-9)
    assert tk.bootstrap_g_ci[0] <= tk.bootstrap_g_ci[1]
    assert len(tk.paired_contrasts) == 3

    # Exact boundary sigma_M^2 = 0 among tied top contenders triggers low_power_note.
    centered_obs: list[GTheoryObservation] = []
    top_arr = rng.normal(0.0, 0.8, size=(3, n_t, r))
    top_arr = top_arr - np.mean(top_arr, axis=(1, 2), keepdims=True) + 5.0
    for idx, m in enumerate(("top1", "top2", "top3")):
        for t in range(n_t):
            for s in range(r):
                centered_obs.append(GTheoryObservation(m, f"t{t}", s, float(top_arr[idx, t, s] + t_eff[t])))
    tk_zero = compute_top_k_diagnostic(
        [o.method_id for o in centered_obs],
        [o.target_id for o in centered_obs],
        [o.seed_id for o in centered_obs],
        [float(o.value or 0.0) for o in centered_obs],
        k=3,
        cohort_methods=("top1", "top2", "top3"),
        n_bootstrap=20,
        bootstrap_seed=11,
    )
    assert tk_zero is not None
    assert tk_zero.boundary_sigma_m_zero is True
    assert tk_zero.low_power_note is not None
    assert "low discriminative power" in tk_zero.low_power_note

    # Also test automatic split-target selection when no external cohort is passed.
    tk_split = compute_top_k_diagnostic(
        [o.method_id for o in obs],
        [o.target_id for o in obs],
        [o.seed_id for o in obs],
        [float(o.value or 0.0) for o in obs],
        k=3,
        n_bootstrap=20,
        bootstrap_seed=7,
    )
    assert tk_split is not None
    assert tk_split.selection_mode == "split_targets"
    assert tk_split.n_selection_units == 4
    assert tk_split.n_eval_units == 4
    assert set(tk_split.cohort_methods) == {"top1", "top2", "top3"}


# ---------------------------------------------------------------------------
# 9. Integration with OpenEndedBenchmarkSummary, v0.8.0 JSONs, and CLI
# ---------------------------------------------------------------------------


def test_observations_from_open_ended_summary() -> None:
    runs = []
    for m, err_scale in (("fast_acc", 0.05), ("slow_ok", 0.25), ("broken", None)):
        for cid in ("c0", "c1", "c2", "c3"):
            for rid in range(3):
                runs.append(
                    score_open_ended_run(
                        case_id=cid,
                        method_id=m,
                        run_id=rid,
                        status="ok" if err_scale is not None else "crash",
                        wall_seconds=0.1 if m == "fast_acc" else 0.8,
                        normalized_error=(err_scale * (1.0 + 0.1 * rid)) if err_scale is not None else None,
                    )
                )
    summary = aggregate_open_ended(
        ["fast_acc", "slow_ok", "broken"],
        {f"c{i}": 1.0 for i in range(4)},
        runs,
    )
    obs = observations_from_open_ended(summary, arena="posterior", hardware_profile="cpu-1", split="dev")
    rep = analyze_g_theory(obs, metric="open_score")
    assert rep.n_observations == 36
    assert rep.failures.n_failed == 12
    assert rep.g_coeff > 0.99
    assert rep.method_means["fast_acc"] > rep.method_means["slow_ok"] > rep.method_means["broken"]


def test_v08_baseline_json_integration_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    dev_file = ROOT / "flywheel" / "baselines" / "sota_bakeoff_v08_dev.json"
    pdb_file = ROOT / "flywheel" / "baselines" / "sota_bakeoff_v08_posteriordb.json"
    if not (dev_file.is_file() and pdb_file.is_file()):
        pytest.skip("v0.8.0 baseline JSONs not present")

    obs = load_apin_run_v1_files([dev_file, pdb_file], metric="open_score")
    reports = analyze_by_profile(obs, metric="open_score", seed_structure="target_seed")
    assert len(reports) == 2

    pdb_rep = reports[ProfileKey("posterior", "cpu-4", "v08_posteriordb")]
    assert pdb_rep.n_methods == 9
    assert pdb_rep.n_targets == 6
    # BYM2 timeouts (2 methods x 4 seeds = 8 cells) must be retained, never dropped!
    assert pdb_rep.failures.n_failed == 8
    assert pdb_rep.n_observations == 9 * 6 * 4
    assert 0.0 <= pdb_rep.phi_coeff <= pdb_rep.g_coeff <= 1.0

    # Verify log10_speedup against cmdstan_diag_e works cleanly on v08_dev.
    obs_spd = load_apin_run_v1_files([dev_file], metric="log10_speedup", baseline_method="cmdstan_diag_e")
    rep_spd = analyze_g_theory(obs_spd, metric="log10_speedup", seed_structure="target_seed")
    assert rep_spd.method_means["cmdstan_diag_e"] == pytest.approx(0.0, abs=1e-12)
    assert "v08_dev" in format_g_theory_report([rep_spd])

    # Verify CLI `apin reliability --json`.
    from harness.cli import main as cli_main

    rc = cli_main(["reliability", str(dev_file), "--metric", "open_score", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["profiles"]) == 1
    prof_out = payload["profiles"][0]
    assert prof_out["profile"]["split"] == "v08_dev"
    assert 0.0 <= prof_out["g_coeff"] <= 1.0
    assert prof_out["d_study"]["thresholds"][1]["target_g"] == pytest.approx(0.90)
