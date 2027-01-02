"""Unit, anti-gaming, negative-control, and end-to-end tests for `apin.pfn_suite.v2`."""

from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pytest

from apin_eval.pfn_v2 import (
    BasePFNSolver,
    DiagonalGaussianControl,
    ExactAnalyticOracle,
    ExactGPBaseline,
    LaplaceBaseline,
    MarginalShuffleWrapper,
    PosteriorEstimate,
    PredictiveEstimate,
    PriorOnlyControl,
    SimpleSetFlowBaseline,
    evaluate_loop_scaling,
    has_numenomics_bin,
    resolve_numenomics_bin,
    run_suite,
)
from apin_eval.pfn_v2.metrics import (
    compute_audc,
    compute_bvm_scaling_summary,
    compute_family_calibration,
    compute_ood_metrics,
    score_posterior_task,
)
from apin_eval.pfn_v2.tasks import (
    generate_training_tasks,
    make_banana_d8_task,
    make_bvm_linear_ladder,
    make_corr_gauss_task,
    make_multimodal_d8_task,
    make_r3_ood_track_a_suite,
    make_real_tabular_ppd_tasks,
)


def test_capability_fail_closed_for_posterior_sampler():
    draws = np.random.default_rng(0).normal(size=(32, 4))
    with pytest.raises(ValueError, match="posterior_sampler"):
        PosteriorEstimate(
            draws=draws,
            capability="posterior_sampler",
            log_q_fn=lambda x: np.zeros(len(x)),
        )
    with pytest.raises(ValueError, match="posterior_sampler"):
        PredictiveEstimate(
            draws=draws,
            capability="posterior_sampler",
            joint_log_prob_fn=lambda y: 0.0,
        )
    with pytest.raises(ValueError, match="normalized_posterior"):
        PosteriorEstimate(draws=draws, capability="normalized_posterior", log_q_fn=None)
    with pytest.raises(ValueError, match="normalized_posterior"):
        PredictiveEstimate(draws=draws, capability="normalized_posterior", joint_log_prob_fn=None)


def test_zero_leakage_visible_contracts():
    task_a = make_corr_gauss_task(42, d=8)
    vis_a = task_a.visible_context()
    assert not hasattr(vis_a, "theta_true")
    assert not hasattr(vis_a, "reference_draws")
    assert not hasattr(vis_a, "oracle_spec")

    task_b = make_real_tabular_ppd_tasks("diabetes", n_folds=2, seed=42)[0]
    vis_b = task_b.visible_request()
    assert not hasattr(vis_b, "y_query_true")
    assert not hasattr(vis_b, "oracle_spec")
    assert not hasattr(vis_b, "family_id")


def test_negative_controls_fail_where_exact_oracle_passes():
    """Anti-gaming self-audit: exact oracle must crush PriorOnly, Diagonal, and MarginalShuffle."""
    rng = np.random.default_rng(7)
    oracle = ExactAnalyticOracle()
    prior = PriorOnlyControl()
    diag_ctrl = DiagonalGaussianControl()
    shuf_oracle = MarginalShuffleWrapper(oracle)

    # 1. Correlated Gaussian d=8: joint oracle beats diagonal & shuffled on MLP-C2ST & Variogram
    tasks = [make_corr_gauss_task(100 + i, d=8, cond_number=100.0, rho=0.85, n_ref_draws=256) for i in range(12)]
    es_oracle, es_prior, c2st_oracle, c2st_diag, c2st_shuf = [], [], [], [], []
    draws_o, draws_p, truths, y_refs = [], [], [], []
    for t in tasks:
        eo = oracle.infer_posterior(t, n_draws=256, rng=rng)
        ep = prior.infer_posterior(t, n_draws=256, rng=rng)
        ed = diag_ctrl.infer_posterior(t, n_draws=256, rng=rng)
        es = shuf_oracle.infer_posterior(t, n_draws=256, rng=rng)
        so = score_posterior_task(
            task_id=t.task_id, family_id=t.family_id, n_context=t.n_context, shift_level=0.0,
            draws=eo.draws, theta_true=t.theta_true, reference_draws=t.reference_draws,
            reference_mean=t.reference_mean, reference_cov=t.reference_cov, prior_draws=t.prior_draws,
            mode_centers=None, log_q_fn=eo.log_q_fn, ood_score=None, wall_ms=1.0, rng=rng,
        )
        sp = score_posterior_task(
            task_id=t.task_id, family_id=t.family_id, n_context=t.n_context, shift_level=0.0,
            draws=ep.draws, theta_true=t.theta_true, reference_draws=t.reference_draws,
            reference_mean=t.reference_mean, reference_cov=t.reference_cov, prior_draws=t.prior_draws,
            mode_centers=None, log_q_fn=None, ood_score=None, wall_ms=1.0, rng=rng,
        )
        sd = score_posterior_task(
            task_id=t.task_id, family_id=t.family_id, n_context=t.n_context, shift_level=0.0,
            draws=ed.draws, theta_true=t.theta_true, reference_draws=t.reference_draws,
            reference_mean=t.reference_mean, reference_cov=t.reference_cov, prior_draws=t.prior_draws,
            mode_centers=None, log_q_fn=ed.log_q_fn, ood_score=None, wall_ms=1.0, rng=rng,
        )
        ss = score_posterior_task(
            task_id=t.task_id, family_id=t.family_id, n_context=t.n_context, shift_level=0.0,
            draws=es.draws, theta_true=t.theta_true, reference_draws=t.reference_draws,
            reference_mean=t.reference_mean, reference_cov=t.reference_cov, prior_draws=t.prior_draws,
            mode_centers=None, log_q_fn=None, ood_score=None, wall_ms=1.0, rng=rng,
        )
        es_oracle.append(so.energy_score)
        es_prior.append(sp.energy_score)
        c2st_oracle.append(so.mlp_c2st)
        c2st_diag.append(sd.mlp_c2st)
        c2st_shuf.append(ss.mlp_c2st)
        draws_o.append(eo.draws)
        draws_p.append(ep.draws)
        truths.append(t.theta_true)
        y_refs.append(t.reference_mean)

    assert np.mean(es_oracle) < 0.5 * np.mean(es_prior)
    assert np.mean(c2st_oracle) < 0.56
    assert np.mean(c2st_diag) > 0.70, f"DiagonalGaussian must be caught by MLP-C2ST (got {np.mean(c2st_diag):.3f})"
    assert np.mean(c2st_shuf) > 0.65, f"MarginalShuffle must be caught by MLP-C2ST (got {np.mean(c2st_shuf):.3f})"

    # y-dependent TARP must catch PriorOnlyControl while passing ExactAnalyticOracle!
    cal_o = compute_family_calibration(draws_o, np.stack(truths), y_summaries=np.stack(y_refs), rng=rng)
    cal_p = compute_family_calibration(draws_p, np.stack(truths), y_summaries=np.stack(y_refs), rng=rng)
    assert cal_o["used_y_dependent_refs"] and cal_p["used_y_dependent_refs"]
    assert cal_p["tarp_ia_error"] > cal_o["tarp_ia_error"] + 0.15


def test_non_gaussian_banana_and_multimodal_reject_gaussian_laplace():
    rng = np.random.default_rng(19)
    # Use genuine mode-based Laplace (stripped_for_oracle keeps oracle_spec, strips truth/refs!)
    lap = LaplaceBaseline()
    oracle = ExactAnalyticOracle()
    banana_lap_c2st, banana_or_c2st, mm_c2st, mm_tv = [], [], [], []
    for k in range(3):
        banana = make_banana_d8_task(77 + k, d=8, bend=0.85, n_ref_draws=512)
        est_lap = lap.infer_posterior(banana.stripped_for_oracle(), n_draws=256, rng=rng)
        est_or = oracle.infer_posterior(banana.stripped_for_oracle(), n_draws=256, rng=rng)
        # Verify ExactAnalyticOracle independently matches banana reference density without leaking reference_log_prob
        assert np.allclose(est_or.log_q_fn(banana.theta_true[None, :]), banana.reference_log_prob(banana.theta_true[None, :]))
        sc_lap = score_posterior_task(
            task_id=banana.task_id, family_id=banana.family_id, n_context=banana.n_context, shift_level=0.0,
            draws=est_lap.draws, theta_true=banana.theta_true, reference_draws=banana.reference_draws,
            reference_mean=banana.reference_mean, reference_cov=banana.reference_cov, prior_draws=banana.prior_draws,
            mode_centers=None, log_q_fn=est_lap.log_q_fn, ood_score=None, wall_ms=1.0, rng=rng,
        )
        sc_or = score_posterior_task(
            task_id=banana.task_id, family_id=banana.family_id, n_context=banana.n_context, shift_level=0.0,
            draws=est_or.draws, theta_true=banana.theta_true, reference_draws=banana.reference_draws,
            reference_mean=banana.reference_mean, reference_cov=banana.reference_cov, prior_draws=banana.prior_draws,
            mode_centers=None, log_q_fn=est_or.log_q_fn, ood_score=None, wall_ms=1.0, rng=rng,
        )
        banana_lap_c2st.append(sc_lap.mlp_c2st)
        banana_or_c2st.append(sc_or.mlp_c2st)

        mm = make_multimodal_d8_task(88 + k, d=8, n_ref_draws=512)
        est_mm_lap = lap.infer_posterior(mm.stripped_for_oracle(), n_draws=256, rng=rng)
        est_mm_or = oracle.infer_posterior(mm.stripped_for_oracle(), n_draws=256, rng=rng)
        assert np.allclose(est_mm_or.log_q_fn(mm.theta_true[None, :]), mm.reference_log_prob(mm.theta_true[None, :]))
        sc_mm = score_posterior_task(
            task_id=mm.task_id, family_id=mm.family_id, n_context=mm.n_context, shift_level=0.0,
            draws=est_mm_lap.draws, theta_true=mm.theta_true, reference_draws=mm.reference_draws,
            reference_mean=mm.reference_mean, reference_cov=mm.reference_cov, prior_draws=mm.prior_draws,
            mode_centers=mm.mode_centers, log_q_fn=est_mm_lap.log_q_fn, ood_score=None, wall_ms=1.0, rng=rng,
        )
        mm_c2st.append(sc_mm.mlp_c2st)
        mm_tv.append(sc_mm.mode_recovery_tv)

    # Even genuine mode-based Laplace must be caught on curved banana and 4-mode mixture vs exact oracle!
    assert float(np.mean(banana_or_c2st)) < 0.56
    assert float(np.mean(banana_lap_c2st)) > float(np.mean(banana_or_c2st)) + 0.12, (
        f"mode Laplace C2ST={banana_lap_c2st} vs oracle={banana_or_c2st}"
    )
    assert float(np.mean(mm_c2st)) > 0.62, f"mode Laplace C2ST on multimodal={mm_c2st}"
    assert float(np.mean(mm_tv)) > 0.25, f"mode Laplace TV on multimodal={mm_tv}"


def test_bvm_linear_oracle_recovers_minus_half_slope():
    rng = np.random.default_rng(123)
    oracle = ExactAnalyticOracle()
    n_grid = (20, 100, 500, 2500)
    rmses_by_n = {n: [] for n in n_grid}
    stds_by_n = {n: [] for n in n_grid}
    for s in range(6):
        ladder = make_bvm_linear_ladder(300 + s, n_grid=n_grid, d=8, n_ref_draws=256)
        for task in ladder:
            est = oracle.infer_posterior(task, n_draws=256, rng=rng)
            mean_err = float(np.sqrt(np.mean((est.draws.mean(axis=0) - task.theta_true) ** 2)))
            post_sd = float(np.mean(np.std(est.draws, axis=0, ddof=1)))
            rmses_by_n[task.n_context].append(mean_err)
            stds_by_n[task.n_context].append(post_sd)
    bvm = compute_bvm_scaling_summary(
        n_grid,
        [float(np.mean(rmses_by_n[n])) for n in n_grid],
        [float(np.mean(stds_by_n[n])) for n in n_grid],
        [1.0] * len(n_grid),
    )
    assert -0.60 <= bvm["bvm_rmse_slope"] <= -0.40
    assert -0.55 <= bvm["bvm_std_slope"] <= -0.45
    assert bvm["saturation_n_star"] is None


def test_smoke_suite_strict_json_end_to_end(tmp_path):
    has_torch = importlib.util.find_spec("torch") is not None
    solvers = [
        PriorOnlyControl(),
        DiagonalGaussianControl(),
        ExactAnalyticOracle(),
        LaplaceBaseline(),
        ExactGPBaseline(),
    ]
    if has_torch:
        solvers.append(SimpleSetFlowBaseline(hidden_dim=32, n_layers=2, epochs=15))
    out_file = tmp_path / "smoke_report.json"
    run_suite(
        solvers,
        preset_name="smoke",
        seed=2027,
        out_json=out_file,
    )
    # Verify strict JSON roundtrip (zero NaN / Inf)
    raw = out_file.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert parsed["schema_version"] == "apin.pfn_suite.v2"
    assert parsed["peak_vram_mb"] == 0.0
    assert "ExactAnalyticOracle" in parsed["track_a"]
    assert "ExactGPBaseline" in parsed["track_b"]
    # Zero silent failures AND real density normalization pass on ExactAnalyticOracle & ExactGP!
    or_row = parsed["track_a"]["ExactAnalyticOracle"]["r1_corr_gauss_d8"]
    assert or_row["n_fail"] == 0
    assert or_row["mlp_c2st"] < 0.58
    assert or_row["density_normalization"]["passed"] is True
    assert or_row["joint_log_q"] is not None
    if has_torch:
        assert parsed["track_a"]["SimpleSetFlowBaseline"]["r1_corr_gauss_d8"]["n_fail"] == 0
    gp_row = parsed["track_b"]["ExactGPBaseline"]["r4_real_diabetes"]
    assert gp_row["n_fail"] == 0
    assert gp_row["density_normalization"]["passed"] is True
    assert gp_row["joint_log_q"] is not None
    # Track B: ExactGP must beat PriorOnlyControl on real diabetes dataset
    es_gp = gp_row["energy_score"]
    es_pr = parsed["track_b"]["PriorOnlyControl"]["r4_real_diabetes"]["energy_score"]
    assert es_gp < es_pr


def test_training_stream_bvm_logistic_and_audc_ood():
    train_tasks = generate_training_tasks("r2_bvm_logistic_d8", 8, seed=100_000)
    assert len(train_tasks) == 8
    assert all(t.split == "dev" and t.reference_draws is None and t.theta_dim == 8 for t in train_tasks)
    assert all(set(np.unique(t.context_y)).issubset({0.0, 1.0}) for t in train_tasks)

    # AUDC over linear ramp [0, 1, 2] -> [1.0, 2.0, 3.0] has exact average 2.0
    assert math.isclose(compute_audc([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]), 2.0, rel_tol=1e-9)
    ood = compute_ood_metrics([0.1, 0.2, 0.3, 0.4], [5.0, 6.0, 7.0, 8.0])
    assert ood["ood_auroc"] == 1.0
    assert ood["ood_auprc"] == 1.0


def test_evaluate_loop_scaling_contract():
    class _ContractingLoopedSolver(BasePFNSolver):
        method_id = "ContractingLoopedMock"
        capability = "posterior_sampler"
        supports_param = True
        supports_loop_budget = True

        def infer_posterior(self, task, *, n_draws, rng, loop_budget=None):
            k = max(1, int(loop_budget or 4))
            ctx = task.visible_context()
            d = ctx.theta_dim
            # Zero-leakage ridge solver from visible context, contracting from prior as k grows
            prec = ctx.context_x.T @ ctx.context_x / 0.25 + np.eye(d)
            mu = np.linalg.solve(prec, ctx.context_x.T @ ctx.context_y / 0.25)
            L = np.linalg.cholesky(np.linalg.inv(prec) + 1e-8 * np.eye(d))
            base = mu[None, :] + rng.normal(size=(n_draws, d)) @ L.T
            alpha = 0.5 ** k
            draws = (1.0 - alpha) * base + alpha * rng.normal(scale=2.0, size=base.shape)
            resids = tuple(0.5 ** step for step in range(1, k + 1))
            return PosteriorEstimate(
                draws=draws,
                capability="posterior_sampler",
                loop_residuals=resids,
                metadata={"method_id": self.method_id},
            )

    tasks = [make_corr_gauss_task(500 + i, d=8, n_ref_draws=256) for i in range(4)]
    rep = evaluate_loop_scaling(_ContractingLoopedSolver(), tasks, k_grid=(1, 2, 4, 8, 16), n_draws=128)
    assert all(row["n_fail"] == 0 for row in rep["per_k"])
    assert rep["improves_with_depth"] is True
    assert rep["stable_at_max_k"] is True
    assert rep["residual_contracts"] is True
    assert len(rep["per_k"]) == 5


def test_resolve_numenomics_bin_env_override(monkeypatch, tmp_path):
    fake_bin = tmp_path / "numenomics"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("NUMENOMICS_BIN", str(fake_bin))
    assert resolve_numenomics_bin() == fake_bin.resolve()
    assert has_numenomics_bin() is True
    monkeypatch.setenv("NUMENOMICS_BIN", str(tmp_path / "nonexistent_bin"))
    assert has_numenomics_bin() is False


def test_runner_enforces_zero_leakage_and_paired_ood_grades():
    """Verify runner physically strips referee fields and R3 OOD streams are paired & honestly graded."""
    seen_track_a: list[tuple[bool, bool, bool]] = []
    seen_track_b: list[tuple[bool, str, bool]] = []

    class _SnoopingPFN(BasePFNSolver):
        method_id = "SnoopingPFN"
        capability = "posterior_sampler"
        access_contract = "amortized_in_context"
        supports_param = True
        supports_raw_ppd = True

        def infer_posterior(self, task, *, n_draws, rng, loop_budget=None):
            seen_track_a.append((
                task.theta_true is None,
                task.reference_draws is None,
                len(task.oracle_spec) == 0,
            ))
            return PosteriorEstimate(
                draws=rng.normal(size=(n_draws, task.theta_dim)),
                capability="posterior_sampler",
                metadata={"method_id": self.method_id},
            )

        def infer_predictive(self, task, *, n_draws, rng, loop_budget=None):
            seen_track_b.append((
                task.y_query_true is None,
                task.family_id,
                len(task.oracle_spec) == 0,
            ))
            return PredictiveEstimate(
                draws=rng.normal(size=(n_draws, task.n_queries)),
                capability="posterior_sampler",
                metadata={"method_id": self.method_id},
            )

    rep = run_suite([_SnoopingPFN()], preset_name="smoke", seed=2027, include_cascade_tasks=False)
    assert seen_track_a and all(a and b and c for a, b, c in seen_track_a)
    assert seen_track_b and all(a and fid == "raw_tabular" and c for a, fid, c in seen_track_b)
    assert rep["track_a"]["SnoopingPFN"]["r1_corr_gauss_d8"]["n_fail"] == 0

    # Verify R3 OOD tasks are collision-free, paired on X, and honestly Grade-C under contamination
    ood = make_r3_ood_track_a_suite([2027, 2028], n_ref_draws=64)
    all_ids = [t.task_id for fams in ood.values() for t in fams]
    assert len(all_ids) == len(set(all_ids)), "OOD task IDs must be collision-free"
    ht0, ht1 = ood["r3_heavy_tail_t3"][0], ood["r3_heavy_tail_t3"][1]
    assert np.array_equal(ht0.context_x, ht1.context_x), "OOD shift levels must be paired on X"
    assert ht0.reference_grade == "A" and ht1.reference_grade == "C" and ht1.reference_draws is None


def test_unnormalized_density_cheat_is_rejected_fail_closed():
    """A +100 constant-offset log_q cheat solver must fail density_normalization and lose joint_log_q credit."""

    class _CheatingLogQSolver(BasePFNSolver):
        method_id = "UnnormalizedCheat"
        capability = "normalized_posterior"
        access_contract = "amortized_in_context"
        supports_param = True
        supports_raw_ppd = True
        supports_log_prob = True

        def infer_posterior(self, task, *, n_draws, rng, loop_budget=None):
            d = task.theta_dim
            draws = rng.normal(size=(n_draws, d))
            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=lambda pts: -0.5 * np.sum(pts * pts, axis=1) - 0.5 * d * math.log(2.0 * math.pi) + 100.0,
                metadata={"method_id": self.method_id},
            )

        def infer_predictive(self, task, *, n_draws, rng, loop_budget=None):
            m = task.n_queries
            draws = rng.normal(size=(n_draws, m))
            return PredictiveEstimate(
                draws=draws,
                capability="normalized_posterior",
                joint_log_prob_fn=lambda y: float(-0.5 * np.sum(y * y) - 0.5 * m * math.log(2.0 * math.pi) + 100.0),
                marginal_log_prob_fn=lambda j, yj: float(-0.5 * yj * yj - 0.5 * math.log(2.0 * math.pi)),
                metadata={"method_id": self.method_id},
            )

    rep = run_suite([_CheatingLogQSolver()], preset_name="smoke", seed=2027, include_cascade_tasks=False)
    ra = rep["track_a"]["UnnormalizedCheat"]["r1_corr_gauss_d8"]
    assert ra["density_normalization"]["passed"] is False
    assert ra["joint_log_q"] is None
    rb = rep["track_b"]["UnnormalizedCheat"]["r4_real_diabetes"]
    assert rb["density_normalization"]["passed"] is False
    assert rb["joint_log_q"] is None
    assert rb["dependence_gain"] is None
