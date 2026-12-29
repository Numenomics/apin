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


# ---------------------------------------------------------------------------
# 10. Regression tests for cross-model review findings
# ---------------------------------------------------------------------------


def _synthetic_apin_run_v1(
    *,
    quarantine_policy: str = "excluded",
    include_ess: bool = True,
    cells: list[list[object]] | None = None,
    per_case: dict[str, object] | None = None,
    split: str = "v08_dev",
) -> dict[str, object]:
    case_ids = ["c0", "c1"]
    methods = ["m0", "m1"]
    default_cells = [
        ["b0000-m0", "ok", "Standard", 1000, 0.2, 500, 0],
        ["b0000-m1", "ok", "Standard", 1000, 0.5, 800, 0],
        ["b0001-m0", "ok", "Standard", 1000, 0.3, 600, 0],
        ["b0001-m1", "ok", "Standard", 1000, 0.6, 900, 0],
        ["b0002-m0", "ok", "Standard", 1000, 0.25, 550, 0],
        ["b0002-m1", "ok", "Standard", 1000, 0.55, 850, 0],
        ["b0003-m0", "ok", "Standard", 1000, 0.35, 650, 0],
        ["b0003-m1", "ok", "Standard", 1000, 0.65, 950, 0],
    ]
    default_per_case: dict[str, dict[str, dict[str, object]]] = {}
    for ci, cid in enumerate(case_ids):
        default_per_case[cid] = {}
        for mi, m in enumerate(methods):
            entry: dict[str, object] = {
                "seed_bias_ess": [400.0 + 50.0 * ci + 100.0 * mi, 420.0 + 50.0 * ci + 100.0 * mi],
            }
            if include_ess:
                entry["seed_ess_bulk_per_s"] = [
                    1000.0 + 200.0 * ci + 500.0 * mi,
                    1100.0 + 200.0 * ci + 500.0 * mi,
                ]
            default_per_case[cid][m] = entry
    return {
        "schema": "apin.run.v1",
        "hardware_profile": "cpu-4",
        "split": split,
        "arena": "posterior",
        "quarantine_policy": quarantine_policy,
        "case_ids": case_ids,
        "methods": methods,
        "cells_columns": ["cell_id", "status", "rung", "n_rel", "wall_s", "evals", "quarantined"],
        "cells": default_cells if cells is None else cells,
        "per_case": default_per_case if per_case is None else per_case,
    }


def test_apin_run_v1_quarantine_unavailable_and_seed_alignment() -> None:
    from apin_eval.g_theory import observations_from_apin_run_v1

    # Seed 0 for (c0, m0) is 'unavailable' -> seed_bias_ess has length 1 (for seed 1 only!).
    # Seed 0 for (c1, m1) is quarantined -> excluded when quarantine_policy='excluded',
    # retained when quarantine_policy='included'.
    cells = [
        ["b0000-m0", "unavailable", None, 0, 0.0, 0, 0],  # seed=0, c0, m0 -> non-applicable
        ["b0000-m1", "ok", "Standard", 1000, 0.5, 800, 0],
        ["b0001-m0", "ok", "Standard", 1000, 0.3, 600, 0],
        ["b0001-m1", "ok", "Standard", 1000, 0.6, 900, 1],  # seed=0, c1, m1 -> quarantined
        ["b0002-m0", "ok", "Standard", 1000, 0.25, 550, 0],  # seed=1, c0, m0 -> pos 0 in avail_sorted!
        ["b0002-m1", "ok", "Standard", 1000, 0.55, 850, 0],
        ["b0003-m0", "ok", "Standard", 1000, 0.35, 650, 0],
        ["b0003-m1", "ok", "Standard", 1000, 0.65, 950, 0],
    ]
    per_case_excl = {
        "c0": {
            "m0": {"seed_bias_ess": [600.0]},  # aligned to seed 1 (pos 0), NOT seed 0!
            "m1": {"seed_bias_ess": [500.0, 520.0]},
        },
        "c1": {
            "m0": {"seed_bias_ess": [450.0, 460.0]},
            "m1": {"seed_bias_ess": [700.0]},  # seed 0 quarantined -> aligned to seed 1!
        },
    }
    doc_excl = _synthetic_apin_run_v1(quarantine_policy="excluded", cells=cells, per_case=per_case_excl)
    obs_excl = observations_from_apin_run_v1(doc_excl, metric="open_score")
    # 8 total - 1 unavailable - 1 quarantined = 6 retained observations, ALL ok (none scored as -8!).
    assert len(obs_excl) == 6
    assert all(o.status == "ok" and o.value is not None and o.value > 0.0 for o in obs_excl)
    assert not any(o.method_id == "m0" and o.target_id == "c0" and o.seed_id == 0 for o in obs_excl)
    assert not any(o.method_id == "m1" and o.target_id == "c1" and o.seed_id == 0 for o in obs_excl)

    # With quarantine_policy='included', quarantined row is retained (7 observations).
    per_case_incl = {
        "c0": {
            "m0": {"seed_bias_ess": [600.0]},
            "m1": {"seed_bias_ess": [500.0, 520.0]},
        },
        "c1": {
            "m0": {"seed_bias_ess": [450.0, 460.0]},
            "m1": {"seed_bias_ess": [680.0, 700.0]},
        },
    }
    doc_incl = _synthetic_apin_run_v1(quarantine_policy="included", cells=cells, per_case=per_case_incl)
    obs_incl = observations_from_apin_run_v1(doc_incl, metric="open_score")
    assert len(obs_incl) == 7
    assert any(o.method_id == "m1" and o.target_id == "c1" and o.seed_id == 0 for o in obs_incl)


def test_duplicate_keys_across_files_raise_clear_error(tmp_path: Path) -> None:
    doc = _synthetic_apin_run_v1()
    f1 = tmp_path / "snap_v1.json"
    f2 = tmp_path / "snap_v2.json"
    f1.write_text(json.dumps(doc), encoding="utf-8")
    f2.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate observation key"):
        load_apin_run_v1_files([f1, f2], metric="open_score")


def test_missing_seed_ess_raises_clear_error() -> None:
    from apin_eval.g_theory import observations_from_apin_run_v1

    doc = _synthetic_apin_run_v1(include_ess=False)
    with pytest.raises(ValueError, match="seed_ess_bulk_per_s"):
        observations_from_apin_run_v1(doc, metric="log10_ess_per_s")


def test_failed_baseline_in_log10_speedup_does_not_penalize_ok_contenders() -> None:
    obs = [
        GTheoryObservation("fast", "t0", 0, 1000.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("fast", "t0", 1, 1000.0, status="ok", baseline_value=None, baseline_status="timeout"),
        GTheoryObservation("fast", "t1", 0, 1000.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("fast", "t1", 1, 1000.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("slow", "t0", 0, 50.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("slow", "t0", 1, None, status="timeout", baseline_value=None, baseline_status="timeout"),
        GTheoryObservation("slow", "t1", 0, 50.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("slow", "t1", 1, 50.0, status="ok", baseline_value=100.0, baseline_status="ok"),
    ]
    # Default 'censor' policy: 'fast' has 0 failures and gets censored positive speedup when baseline times out.
    rep_censor = analyze_g_theory(obs, metric="log10_speedup", baseline_failure_policy="censor")
    assert rep_censor.failures.per_method_failure_rate["fast"] == 0.0
    assert rep_censor.failures.per_method_failure_rate["slow"] == 0.25
    assert rep_censor.failures.n_baseline_censored == 1
    assert rep_censor.method_means["fast"] > 1.0  # > 1.0 because censored baseline gives > 10x speedup

    # 'exclude' policy drops the 2 observations where baseline timed out.
    rep_excl = analyze_g_theory(obs, metric="log10_speedup", baseline_failure_policy="exclude")
    assert rep_excl.n_observations == 6
    assert rep_excl.failures.n_baseline_excluded == 2
    assert rep_excl.failures.n_failed == 0

    # 'error' policy raises clearly.
    with pytest.raises(ValueError, match="baseline failed"):
        analyze_g_theory(obs, metric="log10_speedup", baseline_failure_policy="error")


def test_near_noiseless_target_seed_and_unbalanced_additive_shortcut() -> None:
    rng = np.random.default_rng(77)
    n_m, n_t, r = 4, 6, 3
    m_eff = np.array([-2.0, -0.5, 0.5, 2.0])
    t_eff = np.array([-3.0, -1.5, -0.5, 0.5, 1.5, 3.0])
    obs: list[GTheoryObservation] = []
    for m in range(n_m):
        for t in range(n_t):
            # Make coverage unbalanced by omitting (m=0, t=5) and (m=3, t=0).
            if (m == 0 and t == 5) or (m == 3 and t == 0):
                continue
            for s in range(r):
                val = 5.0 + m_eff[m] + t_eff[t] + float(rng.normal(0.0, 1e-5))
                obs.append(GTheoryObservation(f"m{m}", f"t{t}", s, val))

    rep = analyze_g_theory(obs, metric="raw", seed_structure="target_seed")
    vc = rep.variance_components
    assert vc.identifiable is True
    assert vc.converged is True
    assert vc.bound_hit is False
    assert vc.sigma_m_sq is not None and vc.sigma_m_sq > 2.0
    assert vc.sigma_e_sq is not None and vc.sigma_e_sq < 1e-8

    # Exact noiseless additive on unbalanced coverage under target_seed must recover target-adjusted
    # main effects (NOT biased unadjusted group means!).
    obs_exact = [
        GTheoryObservation(
            f"m{m}", f"t{t}", s, float(5.0 + m_eff[m] + t_eff[t])
        )
        for m in range(n_m)
        for t in range(n_t)
        if not ((m == 0 and t == 5) or (m == 3 and t == 0))
        for s in range(r)
    ]
    rep_exact = analyze_g_theory(obs_exact, metric="raw", seed_structure="target_seed")
    vc_ex = rep_exact.variance_components
    assert vc_ex.converged is True
    assert vc_ex.sigma_m_sq == pytest.approx(float(np.var(m_eff, ddof=1)), rel=1e-6)
    assert vc_ex.sigma_t_sq == pytest.approx(float(np.var(t_eff, ddof=1)), rel=1e-6)
    assert vc_ex.sigma_mt_sq == 0.0
    assert vc_ex.sigma_e_sq == 0.0
    # Valid RFC 8259 JSON even though reml_log_likelihood is +inf.
    json_text = json.dumps(rep_exact.to_dict(), allow_nan=False)
    assert '"inf"' in json_text


def test_single_target_unidentifiable_design_returns_none_and_reason() -> None:
    obs = [
        GTheoryObservation("m0", "t0", 0, 1.0),
        GTheoryObservation("m0", "t0", 1, 1.2),
        GTheoryObservation("m1", "t0", 0, 2.0),
        GTheoryObservation("m1", "t0", 1, 2.3),
    ]
    vc = fit_crossed_reml(
        [o.method_id for o in obs],
        [o.target_id for o in obs],
        [o.seed_id for o in obs],
        [float(o.value or 0.0) for o in obs],
    )
    assert vc.identifiable is False
    assert vc.converged is False
    assert vc.sigma_m_sq is None
    assert vc.unidentifiable_reason is not None and "single-target" in vc.unidentifiable_reason

    rep = analyze_g_theory(obs, metric="raw")
    assert rep.g_coeff is None
    assert rep.phi_coeff is None
    assert rep.snr is None
    assert rep.d_study is None
    assert rep.unidentifiable_reason is not None and "single-target" in rep.unidentifiable_reason
    assert "UNIDENTIFIABLE" in format_g_theory_report([rep])


def test_d_study_unbalanced_exact_g_and_disjoint_seed_balance_check() -> None:
    # Disjoint seed sets across methods must NOT be marked balanced!
    obs_disjoint_seeds = [
        GTheoryObservation("m0", "t0", 0, 1.0),
        GTheoryObservation("m0", "t0", 1, 1.2),
        GTheoryObservation("m0", "t1", 0, 2.0),
        GTheoryObservation("m0", "t1", 1, 2.2),
        GTheoryObservation("m1", "t0", 2, 0.5),
        GTheoryObservation("m1", "t0", 3, 0.7),
        GTheoryObservation("m1", "t1", 2, 1.5),
        GTheoryObservation("m1", "t1", 3, 1.7),
    ]
    rep_ds = analyze_g_theory(obs_disjoint_seeds, metric="raw", seed_structure="target_seed")
    assert rep_ds.is_balanced is False

    # Unbalanced target coverage where naive balanced G >= 0.90 but exact unbalanced G < 0.90:
    # D-study must NOT report 'already_met'!
    vc = VarianceComponents(
        grand_mean=0.0,
        sigma_m_sq=1.0,
        sigma_t_sq=5.0,
        sigma_mt_sq=0.05,
        sigma_s_sq=0.0,
        sigma_ts_sq=0.0,
        sigma_e_sq=0.05,
        total_variance=6.1,
        reml_log_likelihood=0.0,
        converged=True,
        seed_structure="none",
        residual_confounded=False,
        boundary_sigma_m_zero=False,
    )
    ds_unbal = compute_d_study(vc, current_n=4.0, current_r=2.0, thresholds=(0.90,), current_g=0.60)
    assert ds_unbal.recommendation != "already_met"

    # Never recommend add_replicates when G(n0, inf) < 0.90 even if marginal SNR per replicate is high.
    vc_ceil = VarianceComponents(
        grand_mean=0.0,
        sigma_m_sq=1.0,
        sigma_t_sq=0.1,
        sigma_mt_sq=0.6,  # at n0=4, G(4, inf) = 1/(1 + 0.15) = 0.8696 < 0.90!
        sigma_s_sq=0.0,
        sigma_ts_sq=0.0,
        sigma_e_sq=10.0,
        total_variance=11.7,
        reml_log_likelihood=0.0,
        converged=True,
        seed_structure="none",
        residual_confounded=False,
        boundary_sigma_m_zero=False,
    )
    ds_ceil = compute_d_study(vc_ceil, current_n=4.0, current_r=1.0, thresholds=(0.90,), target_cost_ratio=100.0)
    assert ds_ceil.thresholds[0].achievable_by_replicates_only is False
    assert ds_ceil.recommendation == "add_targets"


def test_cost_optimal_nr_matches_brute_force_enumeration() -> None:
    from apin_eval.g_theory import _exact_optimal_nr

    rng = np.random.default_rng(31415)
    for _ in range(200):
        s_m = float(10.0 ** rng.uniform(-1.0, 1.0))
        s_mt = float(10.0 ** rng.uniform(-2.0, 0.5))
        s_e = float(10.0 ** rng.uniform(-2.0, 1.0))
        g_star = float(rng.choice([0.70, 0.80, 0.90, 0.95]))
        snr_star = g_star / (1.0 - g_star)
        c_ratio = float(10.0 ** rng.uniform(-1.0, 2.0))

        opt_n, opt_r, opt_cost = _exact_optimal_nr(
            s_m, s_mt, s_e, snr_star, c_ratio, residual_confounded=False
        )
        # Verify feasibility of returned (opt_n, opt_r).
        tau = s_m / snr_star
        assert s_mt / opt_n + s_e / (opt_n * opt_r) <= tau * (1.0 + 1e-11)

        # Brute-force check over all feasible n up to n_max (skip huge spans > 5000).
        n_min = max(1, int(math.floor(s_mt / tau + 1e-12)) + 1)
        n_max = max(n_min, int(math.ceil((s_mt + s_e) / tau - 1e-12)))
        if n_max - n_min > 5000:
            continue
        bf_best = math.inf
        for n in range(n_min, n_max + 1):
            r = max(1, int(math.ceil((s_e / (n * tau - s_mt)) - 1e-12)))
            bf_best = min(bf_best, n * (c_ratio + r))
        assert opt_cost <= bf_best + 1e-9


def test_reml_analytical_gradient_matches_finite_differences() -> None:
    from apin_eval.g_theory import _indicator_matrix

    rng = np.random.default_rng(2718)
    n_m, n_t, r = 4, 5, 3
    m_ids, t_ids, s_ids, vals = [], [], [], []
    for m in range(n_m):
        for t in range(n_t):
            if m == 0 and t == 4:
                continue  # unbalanced
            for s in range(r):
                m_ids.append(f"m{m}")
                t_ids.append(f"t{t}")
                s_ids.append(s)
                vals.append(float(rng.normal(0.0, 1.0)))

    enc = _encode_design(m_ids, t_ids, s_ids, vals)
    z_blocks = [
        _indicator_matrix(enc.m_idx, len(enc.methods)),
        _indicator_matrix(enc.t_idx, len(enc.targets)),
        _indicator_matrix(enc.mt_idx, enc.n_mt),
        _indicator_matrix(enc.ts_idx, enc.n_ts),
    ]
    y = enc.y - float(np.mean(enc.y))
    n = len(y)
    z = np.hstack(z_blocks)
    q = z.shape[1]
    slices = []
    off = 0
    for blk in z_blocks:
        slices.append(slice(off, off + blk.shape[1]))
        off += blk.shape[1]
    g_zz = z.T @ z
    z_t_1 = np.sum(z, axis=0)
    z_t_y = z.T @ y
    y_t_y = float(np.dot(y, y))
    df = float(n - 1)

    from scipy.linalg import cho_factor, cho_solve, solve_triangular

    def eval_dev_and_grad(lam: np.ndarray) -> tuple[float, np.ndarray]:
        d_sqrt = np.empty(q, dtype=np.float64)
        for k, sl in enumerate(slices):
            d_sqrt[sl] = math.sqrt(float(lam[k]))
        b_mat = (d_sqrt[:, None] * g_zz) * d_sqrt[None, :]
        b_mat[np.diag_indices(q)] += 1.0
        cf = cho_factor(b_mat, lower=True)
        logdet_h = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        u_1 = d_sqrt * z_t_1
        u_y = d_sqrt * z_t_y
        b_inv_u1 = cho_solve(cf, u_1)
        b_inv_uy = cho_solve(cf, u_y)
        x_hinv_x = float(n) - float(np.dot(u_1, b_inv_u1))
        x_hinv_y = float(np.sum(y)) - float(np.dot(u_1, b_inv_uy))
        beta = x_hinv_y / x_hinv_x
        q_val = (y_t_y - float(np.dot(u_y, b_inv_uy))) - x_hinv_y * beta
        se = q_val / df
        dev = df * (1.0 + math.log(se)) + logdet_h + math.log(x_hinv_x)
        z_hinv_1 = z_t_1 - g_zz @ (d_sqrt * b_inv_u1)
        z_hinv_y = z_t_y - g_zz @ (d_sqrt * b_inv_uy)
        z_p_y = z_hinv_y - z_hinv_1 * beta
        l_inv_mt = solve_triangular(cf[0], d_sqrt[:, None] * g_zz, lower=True)
        diag_z_p_z = (np.diag(g_zz) - np.sum(l_inv_mt * l_inv_mt, axis=0)) - (z_hinv_1 * z_hinv_1) / x_hinv_x
        grad = np.array(
            [float(np.sum(diag_z_p_z[sl])) - float(np.dot(z_p_y[sl], z_p_y[sl])) / se for sl in slices],
            dtype=np.float64,
        )
        return dev, grad

    lam0 = np.array([1.7, 0.8, 0.4, 0.25], dtype=np.float64)
    _, grad_exact = eval_dev_and_grad(lam0)
    eps = 1e-6
    grad_fd = np.empty_like(lam0)
    for k in range(len(lam0)):
        lp = lam0.copy()
        lm = lam0.copy()
        lp[k] += eps
        lm[k] -= eps
        grad_fd[k] = (eval_dev_and_grad(lp)[0] - eval_dev_and_grad(lm)[0]) / (2.0 * eps)
    assert np.allclose(grad_exact, grad_fd, rtol=1e-6, atol=1e-6)


def test_raw_metric_lower_is_better_orientation_and_cli_error_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Lower is better (wall seconds): failures map to > max(ok), NOT -8.0, and top-k picks fastest!
    obs = []
    for t in range(4):
        for s in range(2):
            obs.append(GTheoryObservation("fast", f"t{t}", s, 0.1 + 0.01 * t, status="ok"))
            obs.append(GTheoryObservation("med", f"t{t}", s, 0.5 + 0.01 * t, status="ok"))
            obs.append(GTheoryObservation("slow", f"t{t}", s, 2.0 + 0.01 * t, status="ok"))
            obs.append(GTheoryObservation("timeout_m", f"t{t}", s, None, status="timeout"))

    rep = analyze_g_theory(obs, metric="raw", higher_is_better=False, top_k_values=(2,), n_bootstrap=15)
    assert rep.method_means["timeout_m"] > rep.method_means["slow"] > rep.method_means["med"] > rep.method_means["fast"]
    assert rep.top_k and set(rep.top_k[0].cohort_methods) == {"fast", "med"}
    # paired_diff matches paired_ci midpoint.
    c0 = rep.pairwise_contrasts[0]
    assert c0.paired_diff is not None and c0.paired_ci_low is not None and c0.paired_ci_high is not None
    assert c0.paired_diff == pytest.approx(0.5 * (c0.paired_ci_low + c0.paired_ci_high), abs=1e-12)

    # CLI invalid-arg error handling (clean exit code 2, no unhandled traceback).
    from harness.cli import main as cli_main

    doc_file = tmp_path / "run.json"
    doc_file.write_text(json.dumps(_synthetic_apin_run_v1()), encoding="utf-8")
    for bad_args in (
        ["reliability", str(doc_file), "--thresholds", "1.5"],
        ["reliability", str(doc_file), "--top-k", "1"],
        ["reliability", str(doc_file), "--target-cost-ratio", "-1.0"],
    ):
        rc = cli_main(bad_args)
        assert rc == 2
        assert "error:" in capsys.readouterr().err


def test_partial_missing_telemetry_for_one_method_raises_error() -> None:
    from apin_eval.g_theory import observations_from_apin_run_v1

    # Remove seed_ess_bulk_per_s from ONLY m1 while m0 still has it.
    doc_ess = _synthetic_apin_run_v1(include_ess=True)
    per_case_ess = doc_ess["per_case"]
    assert isinstance(per_case_ess, dict)
    for cid in ("c0", "c1"):
        per_case_ess[cid]["m1"].pop("seed_ess_bulk_per_s")
    with pytest.raises(ValueError, match="seed_ess_bulk_per_s.*m1"):
        observations_from_apin_run_v1(doc_ess, metric="log10_ess_per_s")

    # Same for open_score: removing seed_bias_ess from ONLY m1 must raise.
    doc_open = _synthetic_apin_run_v1(include_ess=True)
    per_case_open = doc_open["per_case"]
    assert isinstance(per_case_open, dict)
    for cid in ("c0", "c1"):
        per_case_open[cid]["m1"].pop("seed_bias_ess")
    with pytest.raises(ValueError, match="seed_bias_ess.*m1"):
        observations_from_apin_run_v1(doc_open, metric="open_score")


def test_disjoint_target_unbalanced_d_study_never_recommends_replicates_or_already_met() -> None:
    # Disjoint target sets across methods A and B with large sigma_T^2, tiny sigma_MT^2, and small sigma_e^2:
    # Balanced plug-in G > 0.90, but exact unbalanced G ~ 0.72 < 0.90 because non-overlapping
    # targets leak sigma_T^2 into pairwise contrast variance (irreducible by adding replicates r!).
    rng = np.random.default_rng(55)
    t_eff = {f"t{i}": float(rng.normal(0.0, 4.0)) for i in range(8)}
    m_eff = {"A": 2.0, "B": 0.0, "C": -2.0}
    coverage = {
        "A": [f"t{i}" for i in range(4)],
        "B": [f"t{i}" for i in range(4, 8)],
        "C": [f"t{i}" for i in range(8)],
    }
    obs = [
        GTheoryObservation(m, t, s, m_eff[m] + t_eff[t] + float(rng.normal(0.0, 0.3)))
        for m, t_list in coverage.items()
        for t in t_list
        for s in range(3)
    ]
    rep = analyze_g_theory(obs, metric="raw", seed_structure="none", thresholds=(0.80, 0.90))
    assert not rep.is_balanced
    assert rep.g_coeff is not None and rep.balanced_g_coeff is not None
    assert rep.g_coeff < 0.90 < rep.balanced_g_coeff
    assert rep.d_study is not None

    t90 = next(t for t in rep.d_study.thresholds if abs(t.target_g - 0.90) < 1e-6)
    assert t90.asymptotic_g_at_current_n < 0.90
    assert t90.achievable_by_replicates_only is False
    assert t90.r_star_at_current_n is None
    assert t90.n_star_at_current_r is not None and t90.n_star_at_current_r > rep.effective_n
    assert rep.d_study.recommendation == "add_targets"


def test_unavailable_baseline_excluded_as_non_applicable_in_log10_speedup() -> None:
    from apin_eval.g_theory import observations_from_apin_run_v1

    # Baseline m0 is 'unavailable' on target c0 (both seeds), ok on c1.
    cells = [
        ["b0000-m0", "unavailable", None, 0, 0.0, 0, 0],
        ["b0000-m1", "ok", "Standard", 1000, 0.5, 800, 0],
        ["b0001-m0", "ok", "Standard", 1000, 0.3, 600, 0],
        ["b0001-m1", "ok", "Standard", 1000, 0.6, 900, 0],
        ["b0002-m0", "unavailable", None, 0, 0.0, 0, 0],
        ["b0002-m1", "ok", "Standard", 1000, 0.55, 850, 0],
        ["b0003-m0", "ok", "Standard", 1000, 0.35, 650, 0],
        ["b0003-m1", "ok", "Standard", 1000, 0.65, 950, 0],
    ]
    doc = _synthetic_apin_run_v1(include_ess=True, cells=cells)
    obs = observations_from_apin_run_v1(doc, metric="log10_speedup", baseline_method="m0")
    # Only c1 rows (2 methods x 2 seeds = 4 observations) should remain; c0 is excluded as non-applicable!
    assert len(obs) == 4
    assert all(o.target_id == "c1" for o in obs)
    assert all(o.baseline_status == "ok" for o in obs)

    # Also verify _encode_values_with_failures excludes direct GTheoryObservation with baseline_status='unavailable'.
    direct_obs = [
        GTheoryObservation("m0", "t0", 0, 100.0, status="ok", baseline_value=None, baseline_status="unavailable"),
        GTheoryObservation("m0", "t1", 0, 200.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("m0", "t2", 0, 220.0, status="ok", baseline_value=110.0, baseline_status="ok"),
        GTheoryObservation("m1", "t0", 0, 400.0, status="ok", baseline_value=None, baseline_status="unavailable"),
        GTheoryObservation("m1", "t1", 0, 400.0, status="ok", baseline_value=100.0, baseline_status="ok"),
        GTheoryObservation("m1", "t2", 0, 440.0, status="ok", baseline_value=110.0, baseline_status="ok"),
    ]
    rep = analyze_g_theory(direct_obs, metric="log10_speedup", baseline_failure_policy="censor")
    assert rep.n_observations == 4
    assert rep.failures.n_failed == 0
    assert rep.failures.n_baseline_censored == 0
    assert rep.failures.n_baseline_excluded == 2
