"""Regression tests for PR A3: bernoulli_glm, sbibm_sir_ode, gw_chirp_lowsnr, missing_obs scenarios, and mc_sir_vs_seir."""

from __future__ import annotations

import math

import numpy as np

from apin_eval.prism_eval import (
    build_robustness_test_banks,
    build_sbi_field_parity_panel,
    build_shared_test_bank,
    make_bernoulli_glm_raw_structured,
    make_bernoulli_glm_structured,
    make_gw_chirp_lowsnr_structured,
    make_sbibm_sir_ode_structured,
)
from apin_eval.sbi_tracks import (
    PriorModelControl,
    SummaryLogisticModelClassifier,
    evaluate_model_comparison_task,
    make_mc_sir_vs_seir,
    make_nested_hierarchical_normal_structured,
)


def test_bernoulli_glm_sufficient_stat_parity_with_raw():
    glm = make_bernoulli_glm_structured()
    raw = make_bernoulli_glm_raw_structured()
    assert glm.family_id == "bernoulli_glm"
    assert glm.base.theta_dim == 10
    assert glm.base.obs_dim == 10
    assert glm.ref_tier == "numerical"

    # Prior draws and log-prior match bernoulli_glm_raw identically on same seed
    th_glm = glm.base.sample_prior(4, np.random.default_rng(17))
    th_raw = raw.base.sample_prior(4, np.random.default_rng(17))
    assert np.allclose(th_glm, th_raw)
    assert abs(glm.base.prior_log_density(th_glm[0]) - raw.base.prior_log_density(th_raw[0])) < 1e-12

    # Reference posterior on s = X^T y agrees closely with bernoulli_glm_raw reference posterior on y
    y_raw = raw.base.simulate(th_raw[0], np.random.default_rng(23))
    y_suff = glm.base.simulate(th_glm[0], np.random.default_rng(23))
    assert y_suff.shape == (10,)
    assert abs(y_suff[0] - float(np.sum(y_raw))) < 1e-12

    draws_raw = raw.reference_posterior(y_raw, 1024, np.random.default_rng(99))
    draws_glm = glm.reference_posterior(y_suff, 1024, np.random.default_rng(99))
    assert draws_glm.shape == (1024, 10)
    assert np.max(np.abs(np.mean(draws_glm, axis=0) - np.mean(draws_raw, axis=0))) < 0.05


def test_sbibm_sir_ode_and_gw_chirp_lowsnr_properties():
    sir = make_sbibm_sir_ode_structured()
    assert sir.family_id == "sbibm_sir_ode"
    assert sir.base.theta_dim == 2
    assert sir.base.obs_dim == 10
    assert sir.ref_tier == "numerical"

    rng = np.random.default_rng(31)
    th_sir = sir.base.sample_prior(16, rng)
    assert np.all(th_sir > 0.0)
    y_sir = sir.base.simulate(th_sir, rng)
    assert y_sir.shape == (16, 10)
    assert np.all((y_sir >= 0.0) & (y_sir <= 1000.0))
    assert sir.base.prior_log_density(np.array([-0.1, 0.2])) == -math.inf
    assert math.isfinite(sir.base.prior_log_density(th_sir[0]))

    ref_draws = sir.reference_posterior(y_sir[0], 512, rng)
    assert ref_draws.shape == (512, 2)
    assert np.all(np.isfinite(ref_draws)) and np.all(ref_draws > 0.0)

    gw = make_gw_chirp_lowsnr_structured()
    assert gw.family_id == "gw_chirp_lowsnr"
    assert gw.base.theta_dim == 4
    assert gw.base.obs_dim == 64
    assert gw.obs_kind == "sequence_1d"
    assert gw.ref_tier == "none"

    th_gw = gw.base.sample_prior(12, rng)
    y_gw = gw.base.simulate(th_gw, rng)
    assert y_gw.shape == (12, 64)
    assert np.all(np.isfinite(y_gw))
    assert math.isfinite(gw.base.prior_log_density(th_gw[0]))
    assert gw.base.prior_log_density(np.array([5.0, 0.75, 1.0, 0.0])) == -math.inf

    panel_ids = [sf.family_id for sf in build_sbi_field_parity_panel()]
    for expected in ("bernoulli_glm", "sbibm_sir_ode", "gw_chirp_lowsnr", "hodgkin_huxley_7d", "hmm_chain_16d"):
        assert expected in panel_ids


def test_missing_obs_mcar_and_block_robustness_banks():
    glm = make_bernoulli_glm_structured()
    banks_default = build_robustness_test_banks(glm, n_eval=8, n_draws=32, n_ref_cases=0, seed=5)
    assert [b.scenario for b in banks_default] == ["contamination"]

    banks_all = build_robustness_test_banks(
        glm, n_eval=16, n_draws=32, n_ref_cases=0, seed=5, include_missing=True
    )
    assert [b.scenario for b in banks_all] == [
        "contamination",
        "missing_obs_mcar",
        "missing_obs_block",
    ]
    mcar_y = banks_all[1].test_ys
    block_y = banks_all[2].test_ys
    assert np.isnan(mcar_y).any() and not np.isnan(mcar_y).all()
    # Every row in missing_obs_block has a contiguous block of length max(1, 10 // 4) == 2 NaNs
    for row in block_y:
        nan_idx = np.flatnonzero(np.isnan(row))
        assert nan_idx.size == 2
        assert nan_idx[1] - nan_idx[0] == 1

    # Nested set preserves discrete group IDs in column 0 under both MCAR and block masking
    nested = make_nested_hierarchical_normal_structured()
    b_mcar = build_shared_test_bank(nested, 6, 32, 0, seed=7, scenario="missing_obs_mcar")
    b_block = build_shared_test_bank(nested, 6, 32, 0, seed=7, scenario="missing_obs_block")
    assert not np.isnan(b_mcar.test_ys[..., 0]).any()
    assert np.isnan(b_mcar.test_ys[..., 1:]).any()
    assert not np.isnan(b_block.test_ys[..., 0]).any()
    assert np.isnan(b_block.test_ys[..., 1:]).any()


def test_mc_sir_vs_seir_mechanistic_track_e():
    task = make_mc_sir_vs_seir()
    assert task.task_id == "mc_sir_vs_seir"
    assert task.model_names == ("sir", "seir")
    assert task.obs_dim == 10

    rng = np.random.default_rng(42)
    y_sir = task.simulate_model(0, 12, rng)
    y_seir = task.simulate_model(1, 12, rng)
    p1_sir, bf_sir = task.exact_posterior_m1_and_log_bf10(y_sir)
    p1_seir, bf_seir = task.exact_posterior_m1_and_log_bf10(y_seir)
    assert np.all(np.isfinite(bf_sir)) and np.all(np.isfinite(bf_seir))
    # Bayes factor discriminates SIR vs SEIR cleanly on average
    assert float(np.mean(p1_seir)) > float(np.mean(p1_sir)) + 0.15

    rep_clf, rep_prior = evaluate_model_comparison_task(
        task, [SummaryLogisticModelClassifier(), PriorModelControl()], n_train=400, n_eval=60, seed=9
    )
    assert rep_clf.brier_score < rep_prior.brier_score
    assert rep_clf.accuracy > rep_prior.accuracy
