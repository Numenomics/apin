"""Unit and integration tests for Wave 0 PR W0-3:
- Upgraded Rao-Blackwellized 3D SMC SLCP reference stability (Opus review fix)
- Exact reference posteriors for `amortized_linear_4d` & `amortized_harmonic_3d`
- Stage 1 `#72` discrete-XOR task (`obs_dim=24`, zero linear signal, exact reference)
- Multilevel variable-(J, N_j) `nested_set` hierarchical Normal task + exact reference
- Track E Amortized Model Comparison (exact marginal likelihoods + Bayes-Factor SBC)
- All 7 independent tracks (Tracks 1..7), Track 4 fail-closed ledger, Track 5 E6 conditional
  escalation + non-neural white-box controls, Track 6 isolated subprocess peak RSS, and
  5-stage compute funnel (`--stage 1..5`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from apin_eval.contenders.prism_contender import PrismContender
from apin_eval.prism_eval import (
    _amortized_harmonic_3d_reference,
    _amortized_linear_4d_reference,
    _slcp_log_box_prob_and_mu_weights,
    _slcp_mode_labeller,
    _slcp_reference_posterior,
    build_prism_amortized_panel,
    build_prism_sbi_panel,
    build_shared_simulation_bank,
    build_shared_test_bank,
    evaluate_frozen_banks,
)
from apin_eval.sbi import (
    AmortizedNPESolver,
    PriorOnlyNegativeControl,
    RepeatedInferenceOutput,
    make_slcp_family,
)
from apin_eval.sbi_contracts import SimulationBudgetLedger
from apin_eval.sbi_diagnostics import (
    compute_modrak_sbc,
    compute_tarp,
    mlp_c2st_accuracy,
    mode_mass_recovery,
)
from apin_eval.sbi_tracks import (
    LaplaceProposalControl,
    PriorModelControl,
    PriorSmcControl,
    SimulatorBackendSpec,
    SummaryLogisticModelClassifier,
    build_funnel_stage,
    evaluate_model_comparison_task,
    make_discrete_xor_interaction_structured,
    make_mc_ar1_vs_ar2,
    make_mc_gauss_vs_student_t,
    make_nested_hierarchical_normal_structured,
    measure_track6_deployment_telemetry,
    run_track2_online_sim,
    run_track3_breakeven,
    run_track4_focused_sequential,
    run_track5_hybrid_evaluable,
    run_track7_calibration_shift_ood_mc,
)


def test_slcp_reference_posterior_independent_runs_agree_including_tight_funnel():
    fam = make_slcp_family()
    rng = np.random.default_rng(123)
    ths = np.vstack([fam.sample_prior(2, rng), np.array([[0.5, -0.5, 0.15, 0.18, 1.3], [-1.6, 1.5, 0.05, 0.45, -1.7]])])
    ys = fam.simulate(ths, rng)
    for i in range(ys.shape[0]):
        r1 = _slcp_reference_posterior(ys[i], 384, np.random.default_rng(1000 + i))
        r2 = _slcp_reference_posterior(ys[i], 384, np.random.default_rng(2000 + i))
        mm = mode_mass_recovery(r1, r2, mode_labeller=_slcp_mode_labeller)
        c2 = mlp_c2st_accuracy(r1, r2, np.random.default_rng(3000 + i), epochs=35)
        assert mm.missing_modes == 0
        assert mm.mode_mass_tv < 0.10, (i, mm)
        assert c2.accuracy < 0.59, (i, c2)

    # High-correlation boundary box-quadrature regression cases (s1 = s2 = 0.2, rho = tanh(3))
    from scipy.integrate import quad
    from scipy.stats import norm as _norm

    rho_hi = math.tanh(3.0)
    for y_b, s1, s2 in (
        (np.array([0.0, 3.0]), 0.2, 0.2),
        (np.array([0.0, 2.9]), 0.2, 0.2),
        (np.array([2.9, -2.9]), 0.2, 0.2),
    ):
        lp_est, _, _ = _slcp_log_box_prob_and_mu_weights(
            y_b, np.array([s1]), np.array([s2]), np.array([rho_hi])
        )
        p_est = math.exp(float(lp_est[0]))
        sd0, sd1 = 0.5 * s1, 0.5 * s2
        sd1c = sd1 * math.sqrt(1.0 - rho_hi * rho_hi)
        p_ref, _ = quad(
            lambda m0: _norm.pdf(m0, y_b[0], sd0)
            * (
                _norm.cdf((3.0 - (y_b[1] + rho_hi * sd1 / sd0 * (m0 - y_b[0]))) / sd1c)
                - _norm.cdf((-3.0 - (y_b[1] + rho_hi * sd1 / sd0 * (m0 - y_b[0]))) / sd1c)
            ),
            -3.0,
            3.0,
            epsabs=1e-12,
            epsrel=1e-12,
            limit=200,
        )
        assert abs(p_est - p_ref) / max(p_ref, 1e-12) < 1e-6, (y_b, p_est, p_ref)


def test_exact_references_for_amortized_linear_and_harmonic_pass_sbc_and_tarp():
    rng = np.random.default_rng(2026)
    am_panel = {sf.family_id: sf for sf in build_prism_amortized_panel()}
    for fid in ("amortized_linear_4d", "amortized_harmonic_3d"):
        sf = am_panel[fid]
        assert sf.reference_posterior is not None
        th = sf.base.sample_prior(80, rng)
        ys = sf.base.simulate(th, rng)
        draws = [sf.reference_posterior(ys[i], 192, rng) for i in range(80)]
        rb = (np.full(sf.theta_dim, -3.0), np.full(sf.theta_dim, 3.0))
        tarp = compute_tarp(draws, th, rng, ref_bounds=rb)
        sbc = compute_modrak_sbc(draws, th, rng, prior_scale=np.ones(sf.theta_dim))
        assert tarp.ks_p > 0.01, (fid, tarp)
        assert sbc.bh_min_p > 0.01, (fid, sbc)


def test_discrete_xor_24d_has_zero_linear_signal_and_exact_reference_calibration():
    sf = make_discrete_xor_interaction_structured()
    assert sf.family_id == "discrete_xor_24d"
    assert sf.obs_dim == 24 and sf.theta_dim == 4 and sf.obs_kind == "dense"
    assert not sf.base.has_log_density

    rng = np.random.default_rng(72)
    th_big = sf.base.sample_prior(4000, rng)
    y_big = sf.base.simulate(th_big, rng)
    # Every coordinate y_j has zero linear correlation with every theta_g!
    corr = np.corrcoef(y_big.T, th_big.T)[:24, 24:]
    assert float(np.max(np.abs(corr))) < 0.07
    # Whereas pairwise XOR products z_k = y[2k]*y[2k+1] have strong correlation (> 0.55) with theta_{k%4}!
    z_big = y_big[:, 0::2] * y_big[:, 1::2]
    corr_xor = [abs(float(np.corrcoef(z_big[:, k], th_big[:, k % 4])[0, 1])) for k in range(12)]
    assert min(corr_xor) > 0.50

    # Exact reference posterior passes TARP & Modrák SBC
    assert sf.reference_posterior is not None
    th_ev = sf.base.sample_prior(80, rng)
    y_ev = sf.base.simulate(th_ev, rng)
    draws = [sf.reference_posterior(y_ev[i], 192, rng) for i in range(80)]
    tarp = compute_tarp(draws, th_ev, rng, ref_bounds=(np.full(4, -3.0), np.full(4, 3.0)))
    sbc = compute_modrak_sbc(draws, th_ev, rng, prior_scale=np.ones(4))
    assert tarp.ks_p > 0.01 and sbc.bh_min_p > 0.01


def test_nested_hierarchical_normal_varn_exact_reference_and_prism_compat():
    sf = make_nested_hierarchical_normal_structured()
    assert sf.obs_kind == "nested_set" and sf.variable_n_range == (24, 96)
    assert sf.reference_posterior is not None and sf.simulate_set is not None

    rng = np.random.default_rng(314)
    bank = build_shared_simulation_bank(sf, 96, 314)
    assert bank.variable_n and bank.ys_sets is not None
    lens = {len(s) for s in bank.ys_sets}
    assert len(lens) > 1 and min(lens) >= 24 and max(lens) <= 96

    # Verify analytical marginalized 2D-grid + conditional-Gaussian reference passes TARP & SBC!
    tb = build_shared_test_bank(sf, 64, 192, 0, 315)
    ref_draws = [sf.reference_posterior(tb.test_ys[i], 192, rng) for i in range(64)]
    rb = (np.array([-4.5, -2.0, -2.0]), np.array([4.5, 1.5, 1.5]))
    tarp = compute_tarp(ref_draws, tb.test_thetas, rng, ref_bounds=rb)
    sbc = compute_modrak_sbc(ref_draws, tb.test_thetas, rng, prior_scale=np.array([1.5, 0.5, 0.5]))
    assert tarp.ks_p > 0.01, tarp
    assert sbc.bh_min_p > 0.01, sbc

    # PrismContender fits and infers cleanly on nested_set variable-(J, N_j) banks!
    tb_small = build_shared_test_bank(sf, 12, 64, 2, 316)
    _, rows = evaluate_frozen_banks(
        sf, [PriorOnlyNegativeControl(), PrismContender(polish_with_oracle=False)], bank, [tb_small], 64, 7
    )
    assert len(rows) == 2
    assert rows[1].mean_energy_score < rows[0].mean_energy_score


def test_track_e_model_comparison_exact_bf_and_bf_sbc():
    methods = [PriorModelControl(), SummaryLogisticModelClassifier()]
    for task in (make_mc_gauss_vs_student_t(), make_mc_ar1_vs_ar2()):
        reps = evaluate_model_comparison_task(task, methods, n_train=800, n_eval=240, seed=2026)
        r_prior, r_clf = reps[0], reps[1]
        assert r_clf.log_loss < r_prior.log_loss - 0.05, (task.task_id, r_prior, r_clf)
        assert r_clf.brier_score < r_prior.brier_score - 0.02
        assert r_clf.log_bf10_rmse < r_prior.log_bf10_rmse
        assert r_clf.oracle_log_loss <= r_clf.log_loss + 0.08
        assert r_clf.bf_sbc_marginal_p_value > 0.005, (task.task_id, r_clf)
        assert r_clf.bf_sbc_cond_chisq_p is None or 0.0 <= r_clf.bf_sbc_cond_chisq_p <= 1.0

    # P1-7 grid-refinement verification for mc_gauss_vs_student_t: data-centered quadrature matches 2x-fine grid!
    mc_gt = make_mc_gauss_vs_student_t()
    rng_g = np.random.default_rng(88)
    ys_check = np.vstack([mc_gt.simulate_model(0, 12, rng_g), mc_gt.simulate_model(1, 12, rng_g)])
    _, log_bf_shipped = mc_gt.exact_posterior_m1_and_log_bf10(ys_check)
    # Independent 2x-refined Gauss-Legendre / midpoint verification on same 24 datasets
    from scipy.special import gammaln as _gln, logsumexp as _lse
    from scipy.stats import norm as _norm

    nu, mu_sd, ls_loc, ls_sd, n_obs = 3.0, 1.5, 0.0, 0.5, 24
    c_t = float(_gln(0.5 * (nu + 1.0)) - _gln(0.5 * nu) - 0.5 * math.log(nu * math.pi))
    ls_lo, ls_hi = ls_loc - 5.0 * ls_sd, ls_loc + 5.0 * ls_sd
    n_ls, n_u = 200, 200
    d_ls, d_u = (ls_hi - ls_lo) / n_ls, 24.0 / n_u
    ls_g = ls_lo + (np.arange(n_ls) + 0.5) * d_ls
    u_g = -12.0 + (np.arange(n_u) + 0.5) * d_u
    sig_g = np.exp(ls_g)
    lw_ls = _norm.logpdf(ls_g, ls_loc, ls_sd) + math.log(d_ls)
    lw_ls -= float(_lse(lw_ls))
    log_bf_fine = np.empty(ys_check.shape[0])
    for i, yi in enumerate(ys_check):
        yb = float(np.mean(yi))
        ss = float(np.sum((yi - yb) ** 2))
        vb = mu_sd * mu_sd + (sig_g ** 2) / n_obs
        lm0 = float(_lse(lw_ls - 0.5 * (n_obs - 1) * (math.log(2 * math.pi) + 2 * ls_g) - 0.5 * ss / (sig_g ** 2) - 0.5 * math.log(n_obs) - 0.5 * (math.log(2 * math.pi) + np.log(vb) + yb * yb / vb)))
        ym = float(np.median(yi))
        mu_m = ym + (sig_g[:, None] / math.sqrt(n_obs)) * u_g[None, :]
        lp_mu = _norm.logpdf(mu_m, 0.0, mu_sd) + ls_g[:, None] - 0.5 * math.log(n_obs) + math.log(d_u)
        z = (yi[None, None, :] - mu_m[:, :, None]) / sig_g[:, None, None]
        ll1 = np.sum(c_t - ls_g[:, None, None] - 0.5 * (nu + 1) * np.log1p((z * z) / nu), axis=-1)
        lm1 = float(_lse(lw_ls + _lse(lp_mu + ll1, axis=1)))
        log_bf_fine[i] = lm1 - lm0
    assert float(np.max(np.abs(log_bf_shipped - log_bf_fine))) < 0.005


def test_tracks_2_3_4_5_6_7_and_5stage_funnel_end_to_end(tmp_path: Path):
    sf_xor = make_discrete_xor_interaction_structured()
    am_lin = build_prism_amortized_panel()[0]  # amortized_linear_4d (has_log_density=True)

    # Track 2: online sim-to-posterior (default python_numpy + custom batch fn + fail-closed mislabelled backend!)
    t2 = run_track2_online_sim(
        sf_xor,
        [PriorOnlyNegativeControl(), AmortizedNPESolver()],
        SimulatorBackendSpec("python_numpy", "numpy_xor_24d"),
        n_sim=128,
        n_eval=8,
        n_draws=64,
        seed=11,
    )
    assert len(t2) == 2 and all(r.track_id == "track2_online_sim" and r.t_sim_s > 0.0 for r in t2)
    t2_custom = run_track2_online_sim(
        sf_xor,
        [AmortizedNPESolver()],
        SimulatorBackendSpec("jax_vmap", "custom_vec_xor", simulate_batch_fn=sf_xor.base.simulate),
        n_sim=128,
        n_eval=8,
        n_draws=64,
        seed=11,
    )
    assert len(t2_custom) == 1 and t2_custom[0].sim_backend == "jax_vmap"
    with pytest.raises(ValueError, match="requires an explicit simulate_batch_fn"):
        run_track2_online_sim(sf_xor, [PriorOnlyNegativeControl()], SimulatorBackendSpec("jax_vmap", "fake"), n_sim=32)

    # Track 3: amortization break-even vs LaplaceProposalControl on amortized_linear_4d
    t3 = run_track3_breakeven(
        am_lin,
        [AmortizedNPESolver()],
        LaplaceProposalControl(),
        n_sim=128,
        n_eval=8,
        n_draws=64,
        seed=12,
    )
    assert len(t3) == 1 and t3[0].track_id == "track3_amortization_breakeven"
    assert t3[0].breakeven_regime in {
        "amortized_faster_above_k_star",
        "amortized_always_faster",
        "amortized_faster_below_k_star",
        "per_dataset_always_faster",
    }
    assert "1000" in t3[0].wall_by_k

    # Track 4: focused sequential (K=1) passes within metered proxy & FAILS CLOSED on overrun, under-reporting, NaN ratio!
    class _SeqOk:
        method_id = "seq_ok"

        def infer_sequential(self, proxy, y_obs, total_sim_budget, n_draws, rng):
            assert not hasattr(proxy, "reference_posterior") and not hasattr(proxy, "base")
            th = proxy.sample_prior(100, rng)
            _ = proxy.simulate(th, rng)
            return RepeatedInferenceOutput(draws=th[:n_draws]), SimulationBudgetLedger(
                sequential=100, low_fidelity=100, low_fidelity_cost_ratio=0.5
            )

    class _SeqUnderReport:
        method_id = "seq_under_report"

        def infer_sequential(self, proxy, y_obs, total_sim_budget, n_draws, rng):
            th = proxy.sample_prior(80, rng)
            _ = proxy.simulate(th, rng)
            return RepeatedInferenceOutput(draws=th[:n_draws]), SimulationBudgetLedger(sequential=0)

    class _SeqCheater:
        method_id = "seq_cheater"

        def infer_sequential(self, proxy, y_obs, total_sim_budget, n_draws, rng):
            th = proxy.sample_prior(n_draws, rng)
            return RepeatedInferenceOutput(draws=th), SimulationBudgetLedger(
                sequential=total_sim_budget, low_fidelity=10, low_fidelity_cost_ratio=0.5
            )

    t4 = run_track4_focused_sequential(sf_xor, _SeqOk(), total_sim_budget=200, n_obs=3, n_draws=64, seed=13)
    assert t4.total_sims_used == 100 and t4.metered_sim_calls == 100 and t4.low_fidelity_sims_used == 100
    with pytest.raises(ValueError, match="under-reporting"):
        run_track4_focused_sequential(sf_xor, _SeqUnderReport(), total_sim_budget=200, n_obs=2, n_draws=64, seed=13)
    with pytest.raises(ValueError, match="budget violation"):
        run_track4_focused_sequential(sf_xor, _SeqCheater(), total_sim_budget=200, n_obs=2, n_draws=64, seed=13)
    with pytest.raises(ValueError, match="finite"):
        SimulationBudgetLedger(low_fidelity=100, low_fidelity_cost_ratio=math.nan)

    # Track 5: hybrid evaluable-target FAILS CLOSED on likelihood-free SBI + NaN log_q MUST escalate (never fail open!)
    with pytest.raises(ValueError, match="likelihood-free"):
        run_track5_hybrid_evaluable(sf_xor, AmortizedNPESolver(), n_sim=64, n_eval=4, n_draws=32)

    class _NanLogQMethod:
        method_id = "nan_logq_bad"
        capability = "normalized_posterior"

        def fit_from_bank(self, bank, rng):
            return {"d": bank.thetas.shape[1]}, 0

        def infer(self, art, fam, y_obs, oracle, infer_budget, rng):
            return RepeatedInferenceOutput(
                draws=rng.standard_normal((infer_budget, art.payload["d"])),
                log_q_fn=lambda th: math.nan,
            )

    t5_nan = run_track5_hybrid_evaluable(
        am_lin, _NanLogQMethod(), n_sim=64, n_eval=4, n_draws=32, seed=14, include_non_neural_controls=False
    )
    assert t5_nan["escalation"].escalated_rate == 1.0 and t5_nan["escalation"].accepted_rate == 0.0

    # Astra P1-1 regression guard: even a SINGLE `-inf` proposal log_q on a drawn sample MUST escalate!
    class _NegInfLogQMethod:
        method_id = "neginf_logq_bad"
        capability = "normalized_posterior"

        def fit_from_bank(self, bank, rng):
            return {"d": bank.thetas.shape[1]}, 0

        def infer(self, art, fam, y_obs, oracle, infer_budget, rng):
            draws = rng.standard_normal((infer_budget, art.payload["d"]))
            first = draws[0].copy()

            def _lq(th):
                if np.allclose(th, first):
                    return -math.inf
                return -0.5 * float(np.dot(th, th))

            return RepeatedInferenceOutput(draws=draws, log_q_fn=_lq)

    t5_neginf = run_track5_hybrid_evaluable(
        am_lin, _NegInfLogQMethod(), n_sim=64, n_eval=4, n_draws=32, seed=14, include_non_neural_controls=False
    )
    assert t5_neginf["escalation"].escalated_rate == 1.0 and t5_neginf["escalation"].accepted_rate == 0.0

    t5 = run_track5_hybrid_evaluable(
        am_lin, AmortizedNPESolver(), n_sim=128, n_eval=8, n_draws=64, seed=14, include_non_neural_controls=True
    )
    esc = t5["escalation"]
    assert esc.track_id == "track5_hybrid_evaluable"
    assert abs(esc.accepted_rate + esc.escalated_rate - 1.0) < 1e-6
    assert 0.0 <= esc.incorrectly_accepted_rate <= 1.0
    assert 0.0 <= esc.unnecessary_escalation_rate <= 1.0
    assert esc.oracle_evals_mean > 0.0
    ctrl_ids = {r.method_id for r in t5["non_neural_controls"]}
    assert ctrl_ids == {"laplace_proposal_control", "prior_smc_control"}
    lap_row = next(r for r in t5["non_neural_controls"] if r.method_id == "laplace_proposal_control")
    assert lap_row.mean_energy_score < 0.45

    # Track 6: two-process isolated subprocess telemetry (true cold load + fresh method instance roundtrip parity!)
    t6 = measure_track6_deployment_telemetry("discrete_xor_24d", "amortized_npe", n_sim=128, n_draws=64, seed=15)
    assert t6.track_id == "track6_deployment_telemetry"
    assert t6.method_peak_rss_mb is not None and t6.method_peak_rss_mb > 0.0
    assert t6.artifact_bytes > 0 and t6.roundtrip_verified is True
    assert t6.hardware_profile == "cpu-1"

    # Track 7: zero OOD label leakage (hook gets frozen ndarray only, missing method gets None, baseline separate)
    # AND variable-N nested_set runs without crashing & preserves discrete group_id under contamination!
    class _SafeOodMethod(AmortizedNPESolver):
        method_id = "safe_ood_hook"

        def ood_scores(self, art, ys_readonly):
            assert isinstance(ys_readonly, np.ndarray) and not ys_readonly.flags.writeable
            assert not hasattr(ys_readonly, "scenario")
            return np.linalg.norm(ys_readonly.reshape(ys_readonly.shape[0], -1), axis=1)

    t7 = run_track7_calibration_shift_ood_mc(
        sf_xor, [PriorOnlyNegativeControl(), _SafeOodMethod()], n_sim=128, n_eval=12, n_draws=64, seed=16, include_model_comparison=True
    )
    assert t7["track_id"] == "track7_calibration_shift_ood_mc"
    assert t7["ood_summary"]["prior_only_control"]["ood_auroc"] is None
    assert t7["ood_summary"]["prior_only_control"]["ood_score_source"] == "none"
    assert t7["ood_summary"]["safe_ood_hook"]["ood_score_source"] == "method_ood_scores_hook"
    assert t7["ood_summary"]["safe_ood_hook"]["ood_auroc"] is not None
    assert t7["bank_znorm_ood_baseline"] is not None and 0.0 <= t7["bank_znorm_ood_baseline"]["ood_auroc"] <= 1.0
    assert len(t7["model_comparison"]) == 4

    sf_nested = make_nested_hierarchical_normal_structured()
    t7_nested = run_track7_calibration_shift_ood_mc(
        sf_nested, [PriorOnlyNegativeControl()], n_sim=64, n_eval=8, n_draws=32, seed=17, include_model_comparison=False
    )
    assert t7_nested["bank_znorm_ood_baseline"] is not None
    # Verify contamination preserved exact integer group IDs in column 0 for nested_set!
    tb_contam = build_shared_test_bank(sf_nested, 12, 32, 0, 99, scenario="contamination")
    g_raw = tb_contam.test_ys[..., 0] * 9.0
    assert np.allclose(g_raw, np.round(g_raw), atol=1e-9) and np.all((g_raw >= -1e-9) & (g_raw <= 9.0 + 1e-9))

    # 5-stage compute funnel contract
    for s_idx in range(1, 6):
        spec = build_funnel_stage(s_idx)
        assert spec.stage == s_idx and len(spec.families) >= 4
    s1 = build_funnel_stage(1)
    assert [f.family_id for f in s1.families] == [
        "ddm_varn",
        "slcp",
        "slcp_distractors",
        "bernoulli_glm_raw",
        "discrete_xor_24d",
    ]
    assert s1.budgets == (1000, 5000, 20000)

    # CLI `--stage` smoke tests: override downgrades evidence_tier, and stage 4 runs Track E model comparison!
    from scripts.colab_bench_prism_sbi import main as bench_main

    out_path = tmp_path / "stage1_smoke.json"
    bench_main(
        [
            "--stage", "1",
            "--families", "discrete_xor_24d",
            "--methods", "prior_only_control",
            "--budgets", "64",
            "--n-eval", "6",
            "--n-draws", "32",
            "--n-ref-cases", "2",
            "--cpu-threads", "1",
            "--output", str(out_path),
        ]
    )
    payload = json.loads(out_path.read_text())
    assert payload["stage"] == 1 and payload["evidence_tier"] == "custom_override" and payload["stage_overridden"] is True
    assert len(payload["track_a_sbi"]) == 1 and payload["track_a_sbi"][0]["family_id"] == "discrete_xor_24d"

    out_s4 = tmp_path / "stage4_mc_smoke.json"
    bench_main(
        [
            "--stage", "4",
            "--families", "nested_hierarchical_normal_varn",
            "--methods", "prior_only_control",
            "--budgets", "64",
            "--seeds", "1",
            "--n-eval", "6",
            "--n-draws", "32",
            "--n-ref-cases", "0",
            "--cpu-threads", "1",
            "--output", str(out_s4),
        ]
    )
    payload4 = json.loads(out_s4.read_text())
    assert payload4["stage"] == 4 and payload4["evidence_tier"] == "custom_override"
    assert len(payload4["track_e_model_comparison"]) == 4
