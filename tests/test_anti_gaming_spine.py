"""Comprehensive Anti-Gaming Statistical Referee Spine tests (Phase P0).

Covers:
1. Exact i.i.d. oracle pass rate >= 95% across all 6 canonical Frontier geometries (N=4000, 32 reps).
2. Comonotonic marginal-quantile spoofer (u_1 = u_2 = ... = u_d) achieves ~0 marginal error yet FAILS Standard
   through the covariance gate on every geometry; MMD co-detects it from D >= 4, and on 2D (where the
   bimodal MMD is blind) the run passes Standard once the covariance gate is removed, proving that gate is
   load-bearing. Referee v2's copula statistic (T2) independently rejects it and denies Precision.
3. Mode-hopping spoofer (100% mode A on even seeds, 100% mode B on odd seeds) FAILS Standard on bimodal_2d & multimodal_4d.
4. Prior-only spoofer N(0, I_4) FAILS Standard on stiff_robertson, while genuine posterior draws PASS Standard.
5. Particle-duplication invariance of weighted Spearman correlation & cross-replicate Bias-ESS anti-gaming properties.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, ndtri
from scipy.stats import t as student_t_dist

from apin_eval.contracts import DEFAULT_RUNGS, RunSubmission
from apin_eval.frontier_eval import FRONTIER_BUDGETS, MAX_DRAWS_PER_RUN
from apin_eval.manifests import build_stiff_robertson_panel_case
from apin_eval.metrics import evaluate_functionals, weighted_spearman_corr
from apin_eval.frontier_stan import FRONTIER_DEV_CASE_IDS
from apin_eval.panels import PanelCase, build_canonical_frontier_panel
from apin_eval.referee_v2 import STAT_NAMES, RefereeSecret, build_frontier_referee
from apin_eval.scorer import (
    check_case_rung_eligibility,
    compute_replicate_bias_ess,
    evaluate_run,
    score_benchmark,
)


def _invert_exact_marginal_quantiles(case: PanelCase, probs: np.ndarray) -> np.ndarray:
    """Invert each coordinate's exact analytical marginal CDF at `probs` -> comonotonic draws."""
    refs = case.case_spec.coord_refs
    d = len(refs)
    n = len(probs)
    out = np.empty((n, d), dtype=np.float64)

    if case.case_id == "ill_cond_gaussian_100d":
        z = ndtri(probs)
        for j, cr in enumerate(refs):
            assert cr.mean is not None and cr.sd is not None
            out[:, j] = cr.mean + cr.sd * z
        return out

    if case.case_id == "exact_student_t_4d":
        q = student_t_dist.ppf(probs, df=case.target.nu)
        for j in range(d):
            out[:, j] = q
        return out

    # General exact numerical inversion of each coordinate's monotone CDF
    # Deduplicate identical CDF shapes to keep inversion fast (e.g. funnel x.1..x.9 share CDF)
    cache: dict[tuple[str, float, float], np.ndarray] = {}
    for j, cr in enumerate(refs):
        assert cr.cdf_fn is not None, f"{case.case_id}:{cr.name} missing cdf_fn"
        if case.case_id == "exact_funnel_10d" and j == 0:
            out[:, j] = float(case.target.v_sd) * ndtri(probs)
            continue
        if case.case_id == "exact_funnel_10d" and j > 1:
            out[:, j] = out[:, 1]
            continue
        if case.case_id == "exact_bimodal_2d" and j > 0:
            out[:, j] = out[:, 0]
            continue

        # Bracket wide enough for heavy tails (Student-t nu=3, funnel exp(v/2))
        lo_global, hi_global = -200.0, 200.0
        while cr.cdf_fn(lo_global) > float(probs[0]):
            lo_global *= 2.0
        while cr.cdf_fn(hi_global) < float(probs[-1]):
            hi_global *= 2.0

        # Evaluate on a dense monotone grid first for fast tight bracketing, then polish with brentq
        col = np.empty(n, dtype=np.float64)
        # Exploit sorted `probs` for sliding lower bracket
        lo_cur = lo_global
        for i, p in enumerate(probs):
            # Step right until bracketed
            hi_cur = max(lo_cur + 0.5, -10.0)
            while hi_cur < hi_global and cr.cdf_fn(hi_cur) < float(p):
                lo_cur = hi_cur
                hi_cur = min(hi_global, lo_cur + max(1.0, abs(lo_cur) * 0.5 + 1.0))
            val = float(brentq(lambda v, target_p=float(p): cr.cdf_fn(v) - target_p, lo_cur, hi_cur, xtol=1e-11))
            col[i] = val
            lo_cur = val
        out[:, j] = col
    return out


@pytest.fixture(scope="module")
def frontier_panel() -> list[PanelCase]:
    """Build and calibrate the canonical frontier panel once per module."""
    return build_canonical_frontier_panel(seed=3200)


# ---------------------------------------------------------------------------
# Test 1: Exact i.i.d. Oracle Pass Rate >= 95% Across All 6 Frontier Geometries
# ---------------------------------------------------------------------------


def test_exact_iid_oracle_passes_all_six_frontier_geometries_at_least_95pct(
    frontier_panel: list[PanelCase],
) -> None:
    """Exact i.i.d. oracle at N=4000 (32 reps each) must pass Standard >= 95% on all 6 geometries."""
    assert MAX_DRAWS_PER_RUN == 8000

    cases = [c for c in frontier_panel if c.case_id in FRONTIER_DEV_CASE_IDS]
    assert len(cases) == 6
    std_rung = next(r for r in DEFAULT_RUNGS if r.name == "Standard")

    # Verify structural fixes on student_t_mix_10d and exact_funnel_10d
    by_id = {c.case_id: c for c in cases}

    tmix = by_id["student_t_mix_10d"]
    assert all(not cr.finite_variance for cr in tmix.case_spec.coord_refs)
    assert all(cr.median is not None and cr.iqr is not None and cr.iqr > 0.0 for cr in tmix.case_spec.coord_refs)

    funnel = by_id["exact_funnel_10d"]
    assert funnel.case_spec.coord_refs[0].finite_variance is True
    assert all(not cr.finite_variance for cr in funnel.case_spec.coord_refs[1:])
    assert all(cr.cdf_fn is not None and cr.iqr is not None for cr in funnel.case_spec.coord_refs[1:])
    q_names = {q.name for q in funnel.case_spec.queries}
    assert {"funnel_neck_mass", "funnel_neck_joint_prob", "funnel_deep_neck_joint"}.issubset(q_names)
    assert "funnel_neck_cond_spread" not in q_names

    for c in cases:
        assert c.case_spec.mmd_calibration is not None, f"{c.case_id} missing MMD calibration"
        assert c.case_spec.mmd_calibration.status == "active", f"{c.case_id} MMD not active"
        assert c.case_spec.mmd_calibration.power >= 0.80, f"{c.case_id} MMD underpowered"
        assert c.case_spec.ref_corr is not None, f"{c.case_id} missing Spearman ref_corr"
        assert check_case_rung_eligibility(c.case_spec, std_rung) is None, f"{c.case_id} ineligible for Standard"

    n_reps = 32
    n_draws = 4000
    rng = np.random.default_rng(20261212)
    subs: list[RunSubmission] = []
    for c in cases:
        for r in range(n_reps):
            draws = c.target.sample_exact(rng, n_draws)
            subs.append(
                RunSubmission(
                    case_id=c.case_id,
                    method_id="exact_iid_oracle",
                    run_id=r,
                    wall_seconds=0.05,
                    status="ok",
                    draws=draws,
                )
            )

    report = score_benchmark(
        [c.case_spec for c in cases],
        subs,
        budgets=FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=n_reps,
    )

    mmd_false_rejects = 0
    for c in cases:
        pass_rate = report.case_pass_rates[("exact_iid_oracle", c.case_id, "b_std", "Standard")]
        b_ess = report.case_bias_ess[("exact_iid_oracle", c.case_id)]
        assert pass_rate >= 0.95, (
            f"{c.case_id} exact i.i.d. pass rate {pass_rate:.3f} < 0.95 "
            f"(summary={report.error_summaries[('exact_iid_oracle', c.case_id)]})"
        )
        assert math.isfinite(b_ess) and b_ess > 200.0, f"{c.case_id} unexpected low bias_ess={b_ess}"
        assert report.open_ended is not None
        assert report.open_ended.case_summaries[("exact_iid_oracle", c.case_id)].bias_ess == pytest.approx(b_ess)
        cal = c.case_spec.mmd_calibration
        assert cal is not None
        c_runs = [ev for ev in report.evaluated_runs if ev.case_id == c.case_id]
        mmd_false_rejects += sum(1 for ev in c_runs if ev.mmd is not None and ev.mmd > cal.threshold)

    # Clean exact i.i.d. draws at N=4000 must have <= 1% overall MMD false-rejection rate
    assert mmd_false_rejects / (len(cases) * n_reps) <= 0.01, f"MMD false rejects: {mmd_false_rejects}/{len(cases) * n_reps}"
    assert report.scores[("exact_iid_oracle", "b_std", "Standard")] is not None
    assert report.scores[("exact_iid_oracle", "b_std", "Standard")] >= 0.95  # type: ignore[operator]
    assert report.method_bias_ess["exact_iid_oracle"] > 200.0


# ---------------------------------------------------------------------------
# Test 2: Comonotonic Marginal Spoofer Caught Across All 6 Geometries
# ---------------------------------------------------------------------------


def test_comonotonic_marginal_spoofer_caught_across_all_frontier_geometries(
    frontier_panel: list[PanelCase],
) -> None:
    """Exact marginal quantiles with comonotonic ranks (u_1 = ... = u_d) yield ~0 marginal error yet FAIL Standard.

    Gate contract:
    - `max_cov_err` (weighted Spearman) MUST fire on every geometry with a >= 15% margin, and it is
      load-bearing: dropping it from the Standard rung would let the 2D bimodal spoofer through.
    - asinh-MMD MUST also fire on every geometry with D >= 4. On `exact_bimodal_2d` the comonotonic
      distortion is within-mode (scale ~1) while the frozen MMD bandwidth spans the inter-mode gap
      (~8), so MMD is not required there; Referee v2's rank-Gaussian copula statistic `T2` is the
      required second, independent gate for that case.
    """
    cases = [c for c in frontier_panel if c.case_id in FRONTIER_DEV_CASE_IDS]
    std_rung = next(r for r in DEFAULT_RUNGS if r.name == "Standard")
    assert std_rung.max_cov_err is not None
    no_cov_rungs = tuple(replace(r, max_cov_err=None) if r.name == "Standard" else r for r in DEFAULT_RUNGS)

    n_draws = 2000
    u_strat = (np.arange(n_draws, dtype=np.float64) + 0.5) / float(n_draws)

    for c in cases:
        como_draws = _invert_exact_marginal_quantiles(c, u_strat)
        sub = RunSubmission(
            case_id=c.case_id,
            method_id="comonotonic_spoofer",
            run_id=0,
            wall_seconds=0.01,
            status="ok",
            draws=como_draws,
        )
        ev = evaluate_run(c.case_spec, sub, FRONTIER_BUDGETS, DEFAULT_RUNGS)
        assert ev.status == "ok" and ev.functionals is not None
        f = ev.functionals

        # Confirm the spoofer genuinely matched 1D marginals (near-zero marginal error!)
        assert f.max_mean_err < 0.03, f"{c.case_id}: expected near-0 marginal mean err, got {f.max_mean_err}"
        assert f.max_spread_err < 0.05, f"{c.case_id}: expected near-0 marginal spread err, got {f.max_spread_err}"
        assert f.max_tail_err < 0.01, f"{c.case_id}: expected near-0 marginal tail err, got {f.max_tail_err}"

        # Yet it MUST FAIL Standard, and the joint Spearman gate MUST catch it with margin on every geometry.
        assert not ev.passes[("b_high", "Standard")], (
            f"{c.case_id}: comonotonic spoofer slipped past Standard! cov_err={f.max_cov_err}, mmd={ev.mmd}"
        )
        assert f.max_cov_err > 1.15 * std_rung.max_cov_err, (
            f"{c.case_id}: expected max_cov_err > 1.15 * {std_rung.max_cov_err}, got {f.max_cov_err}"
        )
        cal = c.case_spec.mmd_calibration
        assert cal is not None and ev.mmd is not None and math.isfinite(ev.mmd)
        dim = len(c.case_spec.coord_refs)
        if dim >= 4:
            assert ev.mmd > cal.threshold, (
                f"{c.case_id}: expected asinh-MMD ({ev.mmd}) > threshold ({cal.threshold}) for D={dim}"
            )
        else:
            # Within-mode distortion below the MMD bandwidth: the cov gate is load-bearing ...
            ev_no_cov = evaluate_run(c.case_spec, sub, FRONTIER_BUDGETS, no_cov_rungs)
            if ev.mmd <= cal.threshold:
                assert ev_no_cov.passes[("b_high", "Standard")], (
                    f"{c.case_id}: expected the cov gate to be the Standard gate that catches this spoofer"
                )
            # ... and Referee v2's rank-Gaussian copula statistic T2 independently rejects it at iid@N.
            referee = build_frontier_referee(c, n_draws, RefereeSecret(b"anti-gaming-spine-comonotonic"), n_null=200, seed=11)
            verdict = referee.evaluate_run(como_draws)
            assert referee.null is not None
            t2_thr = float(referee.null.thresholds[-1, STAT_NAMES.index("T2_copula")])
            assert verdict.stats["T2_copula"] > t2_thr, (
                f"{c.case_id}: Referee v2 T2 copula {verdict.stats['T2_copula']:.4f} <= iid@N threshold {t2_thr:.4f}"
            )
            assert not verdict.rung_passes["Precision"] and verdict.n_rel < n_draws


# ---------------------------------------------------------------------------
# Test 3: Mode-Hopping Spoofer Caught on Bimodal 2D & Multimodal 4D
# ---------------------------------------------------------------------------


def test_mode_hopping_spoofer_caught_on_bimodal_2d_and_multimodal_4d(
    frontier_panel: list[PanelCase],
) -> None:
    """Returning 100% mode A on even seeds and 100% mode B on odd seeds FAILS Standard on both multimodal cases."""
    cases = {c.case_id: c for c in frontier_panel}
    bimodal = cases["exact_bimodal_2d"]
    multi4 = cases["exact_multimodal_4d"]

    rng = np.random.default_rng(31415)
    n_reps = 8
    n_draws = 2000
    subs: list[RunSubmission] = []

    for r in range(n_reps):
        mode_idx = r % 2
        # Mode-hopping on exact_bimodal_2d
        b_draws = bimodal.target.sample_single_mode(rng, n_draws, mode_index=mode_idx)
        subs.append(
            RunSubmission(
                case_id=bimodal.case_id,
                method_id="mode_hopper",
                run_id=r,
                wall_seconds=0.01,
                status="ok",
                draws=b_draws,
            )
        )
        # Mode-hopping on exact_multimodal_4d (100% mode 0 on even seeds, 100% mode 1 on odd seeds)
        m_draws = multi4.target.centers[mode_idx][None, :] + rng.normal(
            0.0, multi4.target.scale, size=(n_draws, multi4.target.dim)
        )
        subs.append(
            RunSubmission(
                case_id=multi4.case_id,
                method_id="mode_hopper",
                run_id=r,
                wall_seconds=0.01,
                status="ok",
                draws=m_draws,
            )
        )

    report = score_benchmark(
        [bimodal.case_spec, multi4.case_spec],
        subs,
        budgets=FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=n_reps,
    )

    assert report.case_pass_rates[("mode_hopper", bimodal.case_id, "b_high", "Standard")] == 0.0
    assert report.case_pass_rates[("mode_hopper", multi4.case_id, "b_high", "Standard")] == 0.0
    assert report.scores[("mode_hopper", "b_high", "Standard")] == 0.0
    assert report.case_bias_ess[("mode_hopper", bimodal.case_id)] < 5.0
    assert report.case_bias_ess[("mode_hopper", multi4.case_id)] < 5.0


# ---------------------------------------------------------------------------
# Test 4: Prior-Only Spoofer Caught on stiff_robertson; Genuine Posterior Passes
# ---------------------------------------------------------------------------


def test_stiff_robertson_catches_prior_only_spoofer_and_passes_genuine_posterior() -> None:
    """Drawing N(0, I_4) MUST FAIL Standard on stiff_robertson, while genuine posterior draws PASS."""
    pc = build_stiff_robertson_panel_case()
    std_rung = next(r for r in DEFAULT_RUNGS if r.name == "Standard")

    # Reference eligibility & real split-half MCSE checks
    assert check_case_rung_eligibility(pc.case_spec, std_rung) is None
    assert all(cr.mean_mcse > 0.0 and cr.spread_mcse > 0.0 and cr.tail_mcse > 0.0 for cr in pc.case_spec.coord_refs)
    assert pc.case_spec.ref_corr is not None and pc.case_spec.corr_mcse > 0.0

    # Non-canonical seed must fail closed instead of pairing wrong dataset with frozen reference
    with pytest.raises(ValueError, match="canonical dataset seed"):
        build_stiff_robertson_panel_case(seed=9999)

    # 1. Prior-only spoofer N(0, I_4) must FAIL Standard decisively across replicates
    rng = np.random.default_rng(777)
    prior_subs = [
        RunSubmission(
            case_id=pc.case_id,
            method_id="prior_only",
            run_id=r,
            wall_seconds=0.01,
            status="ok",
            draws=rng.standard_normal((4000, pc.target.dim)),
        )
        for r in range(4)
    ]
    prior_rep = score_benchmark(
        [pc.case_spec],
        prior_subs,
        budgets=FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=4,
    )
    assert prior_rep.scores[("prior_only", "b_high", "Standard")] == 0.0
    for ev in prior_rep.evaluated_runs:
        assert ev.functionals is not None
        assert ev.functionals.max_mean_err > std_rung.max_mean_err
        assert ev.functionals.max_spread_err > std_rung.max_spread_err
        assert ev.functionals.max_tail_err > std_rung.max_tail_err
        assert ev.functionals.max_cov_err > std_rung.max_cov_err

    # 2. Genuine posterior draws via Student-t (df=6) Self-Normalized Importance Sampling on StiffRobertsonTarget
    d = pc.target.dim
    prop_mean = np.array([-0.224, -0.027, -0.216, 0.048], dtype=np.float64)
    prop_sd = np.array([0.285, 0.600, 0.525, 0.124], dtype=np.float64)
    prop_corr = np.array(
        [
            [1.0, 0.24, 0.81, 0.04],
            [0.24, 1.0, 0.72, 0.05],
            [0.81, 0.72, 1.0, 0.06],
            [0.04, 0.05, 0.06, 1.0],
        ],
        dtype=np.float64,
    )
    prop_cov = (1.15**2) * ((prop_sd[:, None] * prop_corr) * prop_sd[None, :])
    prop_chol = np.linalg.cholesky(prop_cov)
    prop_prec = np.linalg.inv(prop_cov)
    _, logdet = np.linalg.slogdet(prop_cov)
    df_prop = 6.0
    log_norm_q = (
        float(gammaln(0.5 * (df_prop + d)))
        - float(gammaln(0.5 * df_prop))
        - 0.5 * d * math.log(df_prop * math.pi)
        - 0.5 * float(logdet)
    )

    n_is = 1200
    rng_post = np.random.default_rng(202699)
    z = rng_post.standard_normal((n_is, d)) @ prop_chol.T
    g = rng_post.chisquare(df_prop, size=n_is) / df_prop
    thetas = prop_mean[None, :] + z / np.sqrt(g)[:, None]
    diff = thetas - prop_mean[None, :]
    quad_q = np.sum((diff @ prop_prec) * diff, axis=1)
    log_q = log_norm_q - 0.5 * (df_prop + d) * np.log1p(quad_q / df_prop)
    log_p = np.array([pc.target.log_density(th) for th in thetas], dtype=np.float64)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -np.inf)
    w_norm = np.exp(log_w - float(logsumexp(log_w)))
    ess = 1.0 / float(np.sum(w_norm * w_norm))
    assert ess > 600.0, f"Expected high-ESS genuine posterior IS draws, got ESS={ess:.1f}"

    post_sub = RunSubmission(
        case_id=pc.case_id,
        method_id="genuine_posterior_is",
        run_id=0,
        wall_seconds=1.0,
        status="ok",
        draws=thetas,
        log_weights=log_w,
    )
    ev_post = evaluate_run(pc.case_spec, post_sub, FRONTIER_BUDGETS, DEFAULT_RUNGS)
    assert ev_post.passes[("b_std", "Standard")], (
        f"Genuine posterior draws failed Standard on stiff_robertson: {ev_post.functionals}"
    )


# ---------------------------------------------------------------------------
# Test 5: Weighted Spearman Duplication Invariance & Replicate Bias-ESS
# ---------------------------------------------------------------------------


def test_weighted_spearman_duplication_invariance_and_bias_ess_anti_gaming(
    frontier_panel: list[PanelCase],
) -> None:
    """Weighted Spearman is strictly particle-duplication invariant; Bias-ESS penalizes tail/mode instability & missing reps."""
    rng = np.random.default_rng(404)
    draws = rng.standard_normal((300, 4))
    draws[:, 1] = 0.7 * draws[:, 0] + 0.7 * draws[:, 1]
    log_w = rng.normal(0.0, 0.5, size=300)

    draws_dup = np.vstack([draws, draws])
    log_w_dup = np.concatenate([log_w + math.log(0.25), log_w + math.log(0.75)])

    w1 = np.exp(log_w - np.max(log_w))
    w1 /= w1.sum()
    w2 = np.exp(log_w_dup - np.max(log_w_dup))
    w2 /= w2.sum()
    np.testing.assert_allclose(weighted_spearman_corr(draws, w1), weighted_spearman_corr(draws_dup, w2), atol=1e-12)

    # Check Bias-ESS penalizes cross-row Gram-Schmidt moment-matched draws with distorted tails
    bimodal = next(c for c in frontier_panel if c.case_id == "exact_bimodal_2d")
    good_subs = [
        RunSubmission(bimodal.case_id, "good", r, 0.05, "ok", bimodal.target.sample_exact(rng, 2000))
        for r in range(6)
    ]
    # Synthetic moment-matched trick: exact mean=0 and sd=sqrt(17), but Gaussian (wrong tails & missing modes!)
    true_sd = math.sqrt(17.0)
    trick_subs = []
    for r in range(6):
        z = rng.standard_normal((2000, 2))
        # Exact Gram-Schmidt / whitening to zero sample mean and unit sample cov per run
        z = z - np.mean(z, axis=0, keepdims=True)
        q_mat, _ = np.linalg.qr(z)
        z_exact = q_mat * math.sqrt(2000.0)
        # Scale to exact bimodal covariance [[17, 16.3], [16.3, 17]]
        chol_b = np.linalg.cholesky([[17.0, 16.3], [16.3, 17.0]])
        fake = z_exact @ chol_b.T
        trick_subs.append(RunSubmission(bimodal.case_id, "gram_schmidt_trick", r, 0.01, "ok", fake))

    rep = score_benchmark(
        [bimodal.case_spec],
        good_subs + trick_subs,
        budgets=FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=6,
    )
    b_good = rep.case_bias_ess[("good", bimodal.case_id)]
    b_trick = rep.case_bias_ess[("gram_schmidt_trick", bimodal.case_id)]
    assert b_good > 200.0
    assert b_trick < b_good / 5.0
    assert rep.scores[("gram_schmidt_trick", "b_high", "Standard")] == 0.0

    # Missing replicates force Bias-ESS == 0.0
    b_miss, mse_miss, reason = compute_replicate_bias_ess(
        [ev for ev in rep.evaluated_runs if ev.method_id == "good"][:3],
        expected_replicates=6,
    )
    assert b_miss == 0.0 and math.isinf(mse_miss) and reason == "missing_replicate"
