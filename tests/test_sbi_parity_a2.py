"""Regression tests for PR A2: Hodgkin-Huxley 7D, 16D linear-Gaussian HMM, and arbitrary conditioning."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from apin_eval.prism_eval import (
    build_sbi_field_parity_panel,
    hmm_chain_16d_joint_cov,
    make_hmm_chain_16d_structured,
    make_hodgkin_huxley_7d_structured,
)
from apin_eval.sbi_tracks import (
    ArbitraryConditioningMask,
    PriorJointMarginalControl,
    build_arbitrary_conditioning_suite,
    evaluate_arbitrary_conditioning_task,
    exact_gaussian_conditional,
    generate_canonical_masks,
    simformer_tree_arbitrary_reference_with_diagnostics,
)


def test_hodgkin_huxley_7d_stability_prior_and_spiking_regime():
    fam = make_hodgkin_huxley_7d_structured()
    assert fam.family_id == "hodgkin_huxley_7d"
    assert fam.base.theta_dim == 7
    assert fam.base.obs_dim == 7
    assert fam.ref_tier == "none"
    assert fam.reference_posterior is None

    rng = np.random.default_rng(123)
    thetas = fam.base.sample_prior(16, rng)
    assert thetas.shape == (16, 7)
    ys = fam.base.simulate(thetas, rng)
    assert ys.shape == (16, 7)
    assert np.all(np.isfinite(ys))
    assert np.all(ys[:, 0] >= 0.0)  # spike count >= 0
    assert np.all(ys[:, 2] >= 0.0)  # rest std >= 0
    assert np.all(ys[:, 4] >= 0.0)  # stim std >= 0

    # Extreme box corners + subthreshold vs excitable regimes must stay finite
    lo = np.array([b.lo for b in fam.param_bounds], dtype=np.float64)
    hi = np.array([b.hi for b in fam.param_bounds], dtype=np.float64)
    subthresh = np.array([0.5, 5.0, 0.05, 0.5, -70.0, -60.0, 500.0])
    excitable = np.array([60.0, 5.0, 0.05, 0.05, -70.0, -60.0, 500.0])
    corners = np.vstack([lo, hi, subthresh, excitable])
    y_corners = fam.base.simulate(corners, rng)
    assert np.all(np.isfinite(y_corners))
    # Healthy excitable neuron fires spikes; leaky low-g_Na neuron stays subthreshold
    assert y_corners[3, 0] >= 2.0
    assert y_corners[2, 0] == 0.0

    # Prior density in-box vs out-of-box
    mid = 0.5 * (lo + hi)
    assert math.isfinite(fam.base.prior_log_density(mid))
    out = mid.copy()
    out[0] = 0.49
    assert fam.base.prior_log_density(out) == -math.inf


def test_hmm_chain_16d_exact_cov_prior_and_kalman_smoother_reference():
    fam = make_hmm_chain_16d_structured()
    assert fam.family_id == "hmm_chain_16d"
    assert fam.base.theta_dim == 8
    assert fam.base.obs_dim == 8
    assert fam.ref_tier == "analytical"

    cov = hmm_chain_16d_joint_cov()
    assert cov.shape == (16, 16)
    assert np.allclose(cov, cov.T)
    assert np.min(np.linalg.eigvalsh(cov)) > 1e-3

    # Exact AR(1) log-prior matches multivariate Normal with cov[:8, :8]
    rng = np.random.default_rng(7)
    th = fam.base.sample_prior(1, rng)[0]
    lp_ar1 = fam.base.prior_log_density(th)
    lp_mvn = float(multivariate_normal.logpdf(th, mean=np.zeros(8), cov=cov[:8, :8]))
    assert abs(lp_ar1 - lp_mvn) < 1e-10

    # Empirical covariance of simulated joints matches Sigma_16
    thetas = fam.base.sample_prior(12_000, rng)
    ys = fam.base.simulate(thetas, rng)
    emp_cov = np.cov(np.hstack([thetas, ys]), rowvar=False)
    assert np.max(np.abs(emp_cov - cov)) < 0.05

    # Reference posterior draws match exact analytical Schur-complement mean & cov
    y_obs = ys[0]
    z_obs = np.concatenate([np.zeros(8), y_obs])
    mu_exact, cov_exact = exact_gaussian_conditional(
        np.zeros(16), cov, z_obs, list(range(8, 16)), list(range(8))
    )
    draws = fam.reference_posterior(y_obs, 8_000, rng)
    assert draws.shape == (8_000, 8)
    assert np.max(np.abs(np.mean(draws, axis=0) - mu_exact)) < 0.03
    assert np.max(np.abs(np.cov(draws, rowvar=False) - cov_exact)) < 0.03


def test_arbitrary_conditioning_suite_exactness_and_validation():
    suite = build_arbitrary_conditioning_suite()
    assert [t.task_id for t in suite] == [
        "hmm_chain_16d",
        "gaussian_linear_10d",
        "holdout_simformer_tree_7d",
    ]
    hmm_task, gl_task, tree_task = suite

    # Verify simformer_tree arbitrary reference matches exact forward likelihood when C = {0..6}
    rng = np.random.default_rng(42)
    z_tree = tree_task.sample_joint(1, rng)[0]
    lik_draws = tree_task.reference_conditional(
        z_tree, list(range(7)), list(range(7, 11)), 2000, rng
    )
    assert lik_draws.shape == (2000, 4)
    assert np.max(np.abs(np.mean(lik_draws, axis=0) - z_tree[3:7])) < 0.025
    assert np.max(np.abs(np.std(lik_draws, axis=0) - 0.15)) < 0.02

    # Verify Rao-Blackwellized simformer_tree reference maintains high ESS on BOTH posterior_full and mixed_joint
    post_draws, post_diag = simformer_tree_arbitrary_reference_with_diagnostics(
        z_tree, [7, 8, 9, 10], list(range(7)), 256, rng
    )
    assert post_draws.shape == (256, 7)
    assert np.all(np.isfinite(post_draws))
    assert post_diag["ess"] >= 512.0
    assert post_diag["unique_frac"] > 0.5

    mixed_draws, mixed_diag = simformer_tree_arbitrary_reference_with_diagnostics(
        z_tree, [1, 7, 9], [0, 2, 3, 4, 5, 6, 8, 10], 256, rng
    )
    assert mixed_draws.shape == (256, 8)
    assert np.all(np.isfinite(mixed_draws))
    assert mixed_diag["ess"] >= 512.0
    assert mixed_diag["unique_frac"] > 0.5

    # Verify ESS fail-closed guard triggers cleanly when max_proposals is artificially starved
    with pytest.raises(ValueError, match="collapsed"):
        simformer_tree_arbitrary_reference_with_diagnostics(
            z_tree, [7, 8, 9, 10], list(range(7)), 256, rng, init_proposals=64, max_proposals=64
        )

    # Verify exact_gaussian_conditional rejects mismatched z_obs length and indefinite Schur complements
    with pytest.raises(ValueError, match="z_obs length"):
        exact_gaussian_conditional(np.zeros(4), np.eye(4), np.zeros(3), [0], [1])
    bad_cov = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="indefinite Schur complement"):
        exact_gaussian_conditional(np.zeros(2), bad_cov, np.zeros(2), [0], [1])

    # Exact oracle method vs prior null control on hmm_chain_16d
    class _ExactOracleMethod:
        method_id = "exact_oracle"

        def fit_joint(self, z_train: np.ndarray, *, theta_dim: int, seed: int) -> None:
            del z_train, theta_dim, seed

        def sample_conditional(self, z_obs, cond_indices, target_indices, n_draws, rng):
            return hmm_task.reference_conditional(z_obs, cond_indices, target_indices, n_draws, rng)

    rep_oracle = evaluate_arbitrary_conditioning_task(
        hmm_task,
        _ExactOracleMethod(),
        n_train=500,
        n_eval_cases=4,
        n_draws=128,
        n_random_per_family=1,
        seed=11,
    )
    rep_prior = evaluate_arbitrary_conditioning_task(
        hmm_task,
        PriorJointMarginalControl(),
        n_train=500,
        n_eval_cases=4,
        n_draws=128,
        n_random_per_family=1,
        seed=11,
    )
    assert len(rep_oracle.per_mask_family) == 4
    assert rep_oracle.overall_energy_score_skill > 0.25
    assert rep_oracle.overall_energy_score_skill > rep_prior.overall_energy_score_skill + 0.20
    assert rep_oracle.overall_mean_abs_err < rep_prior.overall_mean_abs_err

    # Also verify gaussian_linear_10d works cleanly with canonical masks
    masks_gl = generate_canonical_masks(10, 10, np.random.default_rng(3), n_random_per_family=1)
    assert len(masks_gl) == 4
    rep_gl = evaluate_arbitrary_conditioning_task(
        gl_task,
        PriorJointMarginalControl(),
        n_train=200,
        n_eval_cases=2,
        n_draws=64,
        masks=masks_gl,
        seed=5,
    )
    assert rep_gl.task_id == "gaussian_linear_10d"

    # Malformed overlapping / out-of-range masks fail closed
    with pytest.raises(ValueError, match="overlapping"):
        ArbitraryConditioningMask("bad_overlap", "mixed_joint", (0, 1), (1, 2)).validate(16)
    with pytest.raises(ValueError, match="outside"):
        ArbitraryConditioningMask("bad_range", "mixed_joint", (0,), (16,)).validate(16)

    # Field parity panel exposes all new tasks cleanly
    panel_ids = [sf.family_id for sf in build_sbi_field_parity_panel()]
    assert "gaussian_linear_uniform" in panel_ids
    assert "hodgkin_huxley_7d" in panel_ids
    assert "hmm_chain_16d" in panel_ids
