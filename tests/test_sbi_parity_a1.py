"""Tests for PR A1 SBI benchmark parity: gaussian_linear_uniform, Navarro-Fuss DDM ref,
ref_tier honesty metadata, and compositional N_obs / exact-J scaling suite."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import truncnorm

from apin_eval.prism_eval import (
    _ddm_log_posterior_batch,
    build_prism_sbi_panel,
    build_sbibm_parity_panel,
    make_ddm_varn_structured,
    make_exchangeable_normal_varn_structured,
    make_gaussian_linear_uniform_structured,
    wfpt_log_survival,
    wfpt_logpdf,
)
from apin_eval.sbi_gpu_lane import build_gpu_sbi_preset
from apin_eval.sbi_tracks import (
    build_compositional_scaling_suite,
    make_nested_hierarchical_normal_structured,
)


@pytest.mark.parametrize(
    ("v", "a", "w"),
    [
        (0.0, 1.0, 0.5),
        (1.2, 1.4, 0.35),
        (-2.0, 0.8, 0.7),
        (0.6, 2.2, 0.25),
        (-0.4, 1.8, 0.65),
        (2.5, 2.4, 0.5),
    ],
)
def test_wfpt_logpdf_and_survival_integrate_to_one(v: float, a: float, w: float) -> None:
    def total_pdf(t: float) -> float:
        lp_lo = float(wfpt_logpdf(t, -1.0, v, a, w))
        lp_hi = float(wfpt_logpdf(t, 1.0, v, a, w))
        return math.exp(lp_lo) + math.exp(lp_hi)

    t_split = min(0.25 * a * a, 4.9)
    mass_below, _ = quad(total_pdf, 1e-6, 5.0, points=[t_split], limit=100, epsabs=1e-9, epsrel=1e-9)
    surv_5 = math.exp(float(wfpt_log_survival(5.0, v, a, w)))
    assert abs((mass_below + surv_5) - 1.0) < 1e-6, (
        f"WFPT mass mismatch for (v={v}, a={a}, w={w}): below5={mass_below}, surv5={surv_5}"
    )

    # Short-time survival check (t_s < 0.25) matches 1 - integral and never exceeds 1.0
    t_short = 0.1 * a * a
    mass_short, _ = quad(total_pdf, 1e-7, t_short, limit=100, epsabs=1e-9, epsrel=1e-9)
    surv_short = math.exp(float(wfpt_log_survival(t_short, v, a, w)))
    assert surv_short <= 1.0 + 1e-12
    assert abs((mass_short + surv_short) - 1.0) < 1e-6

    # Symmetry check across boundary flip: f_+(t | v, a, w) == f_-(t | -v, a, 1-w)
    ts = np.array([0.05, 0.25 * a * a, 1.2])
    np.testing.assert_allclose(
        wfpt_logpdf(ts, 1.0, v, a, w),
        wfpt_logpdf(ts, -1.0, -v, a, 1.0 - w),
        atol=1e-12,
    )


def test_wfpt_short_time_and_nonpositive_survival_never_exceed_one() -> None:
    # Regression for short-time Fourier oscillation: (t=0.0001, v=0, a=1, w=0.25)
    ls = float(wfpt_log_survival(0.0001, 0.0, 1.0, 0.25))
    assert ls <= 0.0 and math.isclose(math.exp(ls), 1.0, abs_tol=1e-12)
    assert float(wfpt_log_survival(0.0, 0.5, 1.2, 0.4)) == 0.0
    assert float(wfpt_log_survival(-1.0, 0.5, 1.2, 0.4)) == 0.0


def test_ddm_varn_navarro_fuss_reference_recovers_parameters_and_respects_support() -> None:
    sf = make_ddm_varn_structured(default_n=48)
    assert sf.resolved_ref_tier == "approximate"
    assert sf.reference_posterior is not None

    rng = np.random.default_rng(2027)
    true_theta = np.array([0.9, 1.5, 0.55, 0.28], dtype=np.float64)
    y_obs = sf.simulate_set(true_theta, 64, rng)
    min_rt = float(np.min(y_obs[:, 1]))

    draws = sf.reference_posterior(y_obs, 256, rng)
    assert draws.shape == (256, 4)
    assert np.all(np.isfinite(draws))
    assert np.all(sf.in_support_mask(draws))
    assert np.all(draws[:, 3] < min_rt)

    post_mean = draws.mean(axis=0)
    assert abs(post_mean[0] - true_theta[0]) < 0.7
    assert abs(post_mean[1] - true_theta[1]) < 0.4
    assert abs(post_mean[2] - true_theta[2]) < 0.15
    assert abs(post_mean[3] - true_theta[3]) < 0.08

    # Impossible t0 yielding elapsed tau = rt - t0 > 5.0 must get -inf log posterior
    cens_choices = np.array([1.0, -1.0])
    cens_rts = np.array([5.3, 0.8])
    lp_bad = _ddm_log_posterior_batch(np.array([[0.5, 1.2, 0.5, 0.2]]), cens_choices, cens_rts)
    assert lp_bad[0] == -math.inf

    # Narrow feasible t0 interval (0.4999, 0.5) must use interval-relative init margins (never high < low)
    narrow_y = np.array([[1.0, 5.4999], [-1.0, 0.85], [1.0, 1.15]], dtype=np.float64)
    narrow_draws = sf.reference_posterior(narrow_y, 32, np.random.default_rng(19))
    assert narrow_draws.shape == (32, 4)
    assert np.all(np.isfinite(narrow_draws))
    assert np.all((narrow_draws[:, 3] > 0.4999) & (narrow_draws[:, 3] < 0.5))


def test_gaussian_linear_uniform_exact_truncated_normal_reference() -> None:
    sf = make_gaussian_linear_uniform_structured()
    assert sf.family_id == "gaussian_linear_uniform"
    assert sf.theta_dim == 10
    assert sf.obs_dim == 10
    assert sf.resolved_ref_tier == "analytical"
    assert sf.reference_posterior is not None

    rng = np.random.default_rng(42)
    thetas = sf.base.sample_prior(64, rng)
    assert np.all(sf.in_support_mask(thetas))
    assert math.isclose(sf.base.prior_log_density(thetas[0]), -10.0 * math.log(2.0), rel_tol=1e-12)
    assert sf.base.prior_log_density(np.full(10, 1.2)) == -math.inf

    y_obs = np.array([-3.0, -1.5, -0.8, -0.2, 0.0, 0.3, 0.7, 1.1, 2.0, 3.0], dtype=np.float64)
    draws = sf.reference_posterior(y_obs, 4000, rng)
    assert draws.shape == (4000, 10)
    assert np.all(np.isfinite(draws))
    assert np.all((draws > -1.0) & (draws < 1.0))

    sd = math.sqrt(0.1)
    exact_means = truncnorm.mean((-1.0 - y_obs) / sd, (1.0 - y_obs) / sd, loc=y_obs, scale=sd)
    np.testing.assert_allclose(draws.mean(axis=0), exact_means, atol=0.025)


def test_sbibm_parity_panel_ref_tiers_and_compositional_scaling_suite() -> None:
    parity = build_sbibm_parity_panel()
    ids = {sf.family_id for sf in parity}
    assert {
        "gaussian_linear_uniform",
        "gaussian_linear_10d",
        "two_moons",
        "slcp",
        "slcp_distractors",
        "bernoulli_glm_raw",
    }.issubset(ids)

    # Dev panel ordering remains intact (index 6 == ddm_varn) with honest ref tiers
    dev = build_prism_sbi_panel(split="dev")
    assert dev[6].family_id == "ddm_varn"
    assert dev[6].resolved_ref_tier == "approximate"
    assert dev[0].resolved_ref_tier == "analytical"
    assert dev[7].resolved_ref_tier == "none"
    assert make_exchangeable_normal_varn_structured().resolved_ref_tier == "numerical"
    assert make_nested_hierarchical_normal_structured().resolved_ref_tier == "numerical"

    # Compositional scaling suite actually achieves exact J in {10, 25, 100, 500}
    suite = build_compositional_scaling_suite()
    suite_by_id = {spec.family.family_id: spec for spec in suite}
    assert set(suite_by_id) == {
        "exchangeable_normal_varn",
        "ddm_varn",
        "nested_hierarchical_normal_varn",
    }
    assert suite_by_id["exchangeable_normal_varn"].n_obs_grid == (1, 5, 10, 25, 50, 100)
    assert suite_by_id["exchangeable_normal_varn"].family.shifted_prior_sample is not None

    nested_spec = suite_by_id["nested_hierarchical_normal_varn"]
    rng = np.random.default_rng(7)
    th = np.array([0.4, -0.2, -0.4], dtype=np.float64)
    for target_j in nested_spec.n_obs_grid:
        y_j = nested_spec.simulate_at_scale(th, target_j, rng)
        g_ids = np.round(y_j[:, 0] * 499.0).astype(np.int64)
        assert len(np.unique(g_ids)) == target_j
    ref500 = nested_spec.family.reference_posterior(y_j, 512, rng)
    assert ref500.shape == (512, 3) and np.all(np.isfinite(ref500))
    # Two-stage zoom grid recovers tight J=500 log-SDs accurately
    assert abs(float(ref500[:, 0].mean()) - th[0]) < 0.15
    assert abs(float(ref500[:, 1].mean()) - th[1]) < 0.15
    assert abs(float(ref500[:, 2].mean()) - th[2]) < 0.10

    # Verify origin/main's canonical GPU presets remain intact
    assert build_gpu_sbi_preset("gpu_core").name == "gpu_core"
    assert build_gpu_sbi_preset("gpu_sealed").name == "gpu_sealed"
