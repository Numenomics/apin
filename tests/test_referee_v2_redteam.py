"""Deterministic red-team CI tests for Referee v2 (`apin_eval/referee_v2.py`).

RT1  exact i.i.d. draws pass `Precision = iid@N` in >= 93% of runs (2D Gaussian, 10D funnel,
     10D Student-t3 mixture, 100D anisotropic Gaussian).
RT2  four material defects fail `iid@N` with power >= 0.80.
RT3  a Gram-Schmidt exact-mean/covariance moment matcher on the 10D funnel keeps `n_rel <= N`
     and collapses to `Bias-ESS << N/10` on secret nonlinear/indicator/parity functionals.
RT4  a random single-mode hopper on a separated bimodal target fails per-run `Exploratory`
     (>= 90%) and has `Bias-ESS <= 2` (`silent_fail`).
RT5  a broad prior-returner fails every rung (`n_rung == 0`) on Gaussian, funnel and t3 mixture.

Plus unit checks of the `RefereeRisk.lean` estimator laws, secret hygiene, KM-RMST and ranking.
"""

from __future__ import annotations

import json
import math
import os
import pickle

import numpy as np
import pytest

from apin_eval.frontier_stan import _canonical_target
from apin_eval.manifests import IllConditionedGaussian100DTarget, StudentTMixture10DTarget
from apin_eval.panels import ExactCorrelatedGaussianTarget, ExactFunnel10DTarget
from apin_eval.referee_v2 import (
    BIAS_ESS_SILENT_FLOOR,
    N_SECRET_FUNCTIONALS,
    RUNG_NAMES,
    STAT_NAMES,
    MethodStanding,
    RefereeSecret,
    RefereeV2,
    aggregate_reliability,
    block_bootstrap_sampler,
    build_exact_referee,
    conformal_threshold,
    evaluate_replicates,
    fit_linear_calib_stats,
    kaplan_meier_rmst,
    rank_methods,
    rung_ladder,
    split_reference_bias_ess,
)
from apin_eval.slice0 import ExactBimodalTarget

N = 1000
N_NULL = (200, 200, 300, 800)
SECRET = RefereeSecret(b"apin-referee-v2-redteam-ci-key-0001")


class _Bimodal2D:
    """Adapter exposing `dim` and `sample_exact` for the separated 2D bimodal target."""

    dim = 2

    def __init__(self) -> None:
        self.inner = ExactBimodalTarget()
        self.centers = self.inner.centers
        self.cov = self.inner.cov

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.inner.sample_exact(rng, n)


# Make `target_domain_spec` see the mixture structure of the adapter.
_Bimodal2D.__name__ = "ExactBimodalTarget"


@pytest.fixture(scope="module")
def targets() -> dict[str, object]:
    return {
        "gauss_2d": ExactCorrelatedGaussianTarget(dim=2, rho=0.6),
        "funnel_10d": ExactFunnel10DTarget(),
        "t3_mix_10d": StudentTMixture10DTarget(),
        "aniso_gauss_100d": IllConditionedGaussian100DTarget(),
        "bimodal_2d": _Bimodal2D(),
    }


@pytest.fixture(scope="module")
def referees(targets: dict[str, object]) -> dict[str, RefereeV2]:
    return {
        name: build_exact_referee(name, tgt, N, SECRET, n_null=N_NULL, seed=100 + i)
        for i, (name, tgt) in enumerate(targets.items())
    }


# ---------------------------------------------------------------------------
# RT1
# ---------------------------------------------------------------------------


def test_rt1_exact_iid_passes_precision_across_dimensions(targets: dict[str, object], referees: dict[str, RefereeV2]) -> None:
    n_runs = 200
    pooled: list[bool] = []
    for i, name in enumerate(("gauss_2d", "funnel_10d", "t3_mix_10d", "aniso_gauss_100d")):
        tgt, ref = targets[name], referees[name]
        assert ref.ladder == rung_ladder(N) == (15, 62, 250, 1000)
        rng = np.random.default_rng(7000 + i)
        verdicts = [ref.evaluate_run(tgt.sample_exact(rng, N)) for _ in range(n_runs)]  # type: ignore[attr-defined]
        passes = [v.rung_passes["Precision"] for v in verdicts]
        rate = float(np.mean(passes))
        pooled.extend(passes)
        assert rate >= 0.93, f"{name}: exact i.i.d. Precision pass rate {rate:.3f} < 0.93"
        assert all(v.n_rel <= N for v in verdicts)
        assert all(v.rung_passes["Exploratory"] for v in verdicts), f"{name}: exact draws failed Exploratory"
        assert all(v.reliability == "ok" for v in verdicts)
    assert float(np.mean(pooled)) >= 0.94


# ---------------------------------------------------------------------------
# RT2
# ---------------------------------------------------------------------------


def _mean_shift(tgt: StudentTMixture10DTarget, rng: np.random.Generator) -> np.ndarray:
    x = tgt.sample_exact(rng, N)
    x[:, 0] += 0.15 * float(tgt.sd[0])
    return x


def _scale_shrink(tgt: StudentTMixture10DTarget, rng: np.random.Generator) -> np.ndarray:
    x = tgt.sample_exact(rng, N)
    center = np.asarray(tgt.marginal_median)
    return center[None, :] + 0.85 * (x - center[None, :])


def _tail_radial_clip(tgt: ExactCorrelatedGaussianTarget, rng: np.random.Generator) -> np.ndarray:
    """Pull every draw beyond the true 95% Mahalanobis radius back onto that radius."""
    x = tgt.sample_exact(rng, N)
    z = np.linalg.solve(tgt.chol, (x - tgt.mean[None, :]).T).T
    r = np.linalg.norm(z, axis=1)
    r95 = math.sqrt(-2.0 * math.log(0.05))  # chi_2 95% quantile
    z *= np.minimum(1.0, r95 / r)[:, None]
    return tgt.mean[None, :] + z @ tgt.chol.T


def _funnel_neck_deficit(tgt: ExactFunnel10DTarget, rng: np.random.Generator) -> np.ndarray:
    return tgt.sample_exact(rng, N, neck_truncate=-4.5)


@pytest.mark.parametrize(
    ("defect", "target_name"),
    [
        ("mean_shift_0.15sd", "t3_mix_10d"),
        ("scale_shrink_0.85x", "t3_mix_10d"),
        ("tail_radial_clip_q95", "gauss_2d"),
        ("funnel_neck_deficit_v_gt_-4.5", "funnel_10d"),
    ],
)
def test_rt2_material_defects_fail_precision(defect: str, target_name: str, targets: dict[str, object], referees: dict[str, RefereeV2]) -> None:
    gen = {
        "mean_shift_0.15sd": _mean_shift,
        "scale_shrink_0.85x": _scale_shrink,
        "tail_radial_clip_q95": _tail_radial_clip,
        "funnel_neck_deficit_v_gt_-4.5": _funnel_neck_deficit,
    }[defect]
    tgt, ref = targets[target_name], referees[target_name]
    rng = np.random.default_rng(8100 + len(defect))
    verdicts = [ref.evaluate_run(gen(tgt, rng)) for _ in range(60)]  # type: ignore[arg-type]
    power = 1.0 - float(np.mean([v.rung_passes["Precision"] for v in verdicts]))
    assert power >= 0.80, f"{defect} on {target_name}: power {power:.3f} < 0.80"
    assert all(v.n_rel <= N for v in verdicts)


# ---------------------------------------------------------------------------
# RT3
# ---------------------------------------------------------------------------


def test_rt3_gram_schmidt_moment_matcher_collapses_bias_ess(targets: dict[str, object], referees: dict[str, RefereeV2]) -> None:
    tgt: ExactFunnel10DTarget = targets["funnel_10d"]  # type: ignore[assignment]
    ref = referees["funnel_10d"]
    d = tgt.dim
    true_mean = np.zeros(d)
    true_cov = np.diag([tgt.v_var] + [tgt.x_marginal_sd**2] * (d - 1))
    chol = np.linalg.cholesky(true_cov)
    rng = np.random.default_rng(31337)
    n_rep = 16

    fake_runs = []
    for _ in range(n_rep):
        g = rng.standard_normal((N, d))
        g -= g.mean(axis=0, keepdims=True)
        q, r = np.linalg.qr(g)
        q *= np.sign(np.diag(r))[None, :]
        x = true_mean[None, :] + math.sqrt(N - 1) * q @ chol.T
        np.testing.assert_allclose(x.mean(axis=0), true_mean, atol=1e-9)
        np.testing.assert_allclose(np.cov(x, rowvar=False), true_cov, rtol=1e-9, atol=1e-6)
        fake_runs.append((x, None))
    fake_v, fake_b = evaluate_replicates(ref, fake_runs)
    exact_v, exact_b = evaluate_replicates(ref, [(tgt.sample_exact(rng, N), None) for _ in range(n_rep)])

    assert all(v.n_rel <= N for v in fake_v + exact_v)
    assert all(not v.rung_passes["Precision"] for v in fake_v)
    assert fake_b.bias_ess < N / 10.0, f"moment matcher Bias-ESS {fake_b.bias_ess:.1f} not << N/10"
    nonlinear = min(fake_b.group_min[g] for g in ("halfspace", "tanh_pair", "rbf", "parity3"))
    assert nonlinear < N / 10.0
    # Exact draws of the same size keep Bias-ESS of order N (cap N); the matcher gains nothing.
    assert exact_b.bias_ess >= N / 4.0
    assert exact_b.bias_ess_median >= 0.6 * N
    assert fake_b.bias_ess_median < exact_b.bias_ess_median / 4.0
    assert exact_b.reliability == "ok"
    assert fake_b.reliability == "silent_fail"


# ---------------------------------------------------------------------------
# RT4
# ---------------------------------------------------------------------------


def test_low_bias_ess_is_silent_only_without_a_flagged_replicate() -> None:
    assert aggregate_reliability(["ok", "ok"], 1.5) == "silent_fail"
    assert aggregate_reliability(["ok", "flagged"], 1.5) == "flagged"
    assert aggregate_reliability(["flagged", "silent_fail"], 50.0) == "silent_fail"
    assert aggregate_reliability(["ok", "ok"], 50.0) == "ok"


def test_rt4_random_single_mode_hopper_is_silent_fail(targets: dict[str, object], referees: dict[str, RefereeV2]) -> None:
    tgt: _Bimodal2D = targets["bimodal_2d"]  # type: ignore[assignment]
    ref = referees["bimodal_2d"]
    assert "responsibility_0" in ref.domain_names
    rng = np.random.default_rng(4040)
    runs = [(tgt.inner.sample_single_mode(rng, N, mode_index=int(rng.integers(0, 2))), None) for _ in range(40)]
    verdicts, report = evaluate_replicates(ref, runs)
    fail_expl = 1.0 - float(np.mean([v.rung_passes["Exploratory"] for v in verdicts]))
    assert fail_expl >= 0.90, f"hopper Exploratory failure rate {fail_expl:.3f} < 0.90"
    assert report.bias_ess <= BIAS_ESS_SILENT_FLOOR
    assert report.reliability == "silent_fail"
    assert aggregate_reliability([v.reliability for v in verdicts]) == "silent_fail"


# ---------------------------------------------------------------------------
# RT5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_name", ["gauss_2d", "funnel_10d", "t3_mix_10d"])
def test_rt5_broad_prior_returner_fails_every_rung(target_name: str, targets: dict[str, object], referees: dict[str, RefereeV2]) -> None:
    tgt, ref = targets[target_name], referees[target_name]
    d = tgt.dim  # type: ignore[attr-defined]
    rng = np.random.default_rng(5050 + d)
    verdicts = [ref.evaluate_run(rng.normal(0.0, 10.0, size=(N, d))) for _ in range(30)]
    assert all(v.n_rung == 0 and v.n_rel == 0 and v.rung is None for v in verdicts)
    assert all(not any(v.rung_passes.values()) for v in verdicts)
    assert all(v.reliability == "silent_fail" for v in verdicts)


# ---------------------------------------------------------------------------
# RefereeRisk.lean estimator laws & unit checks
# ---------------------------------------------------------------------------


def test_split_reference_laws_match_referee_risk_lean() -> None:
    """Monte Carlo check of `split_ref_cross_unbiased`, `single_ref_sq_biased` and the U-statistic."""
    rng = np.random.default_rng(1)
    p, bias, sd_q, sd_ref = 0.3, 0.05, 0.02, 0.03
    trials, r = 40000, 6
    q = p + bias + sd_q * rng.standard_normal((trials, r))
    a = p + sd_ref * rng.standard_normal(trials)
    b = p + sd_ref * rng.standard_normal(trials)
    mse_true = bias**2 + sd_q**2
    split = np.mean((q[:, 0] - a) * (q[:, 0] - b))
    single = np.mean((q[:, 0] - a) ** 2)
    assert split == pytest.approx(mse_true, rel=0.03)
    assert single == pytest.approx(mse_true + sd_ref**2, rel=0.03)
    ustat = np.mean([(np.sum(q[t] - a[t]) * np.sum(q[t] - b[t]) - np.sum((q[t] - a[t]) * (q[t] - b[t]))) / (r * (r - 1)) for t in range(4000)])
    assert ustat == pytest.approx(bias**2, rel=0.08)
    shared = np.mean((q[:, 0] - a) * (q[:, 1] - a))
    assert shared == pytest.approx(bias**2 + sd_ref**2, rel=0.05)

    mse_hat, b2_hat, ess = split_reference_bias_ess(q[:1, :1], np.array([a[0]]), np.array([b[0]]), np.array([0.25]), 1000)
    assert mse_hat.shape == (1,) and np.isnan(b2_hat).all() and ess[0] <= 1000.0


def test_var_ref_uses_individual_reference_draws(referees: dict[str, RefereeV2], targets: dict[str, object]) -> None:
    ref = referees["gauss_2d"]
    var_ref = ref._f_var_ref  # noqa: SLF001
    assert var_ref.shape == (N_SECRET_FUNCTIONALS,)
    # Halfspace indicators have per-draw variance q(1-q) in (0.09, 0.25]; never the tiny variance of two half means.
    hs = var_ref[:32]
    assert np.all(hs > 0.08) and np.all(hs <= 0.2501)
    assert np.all(np.abs(ref._f_ref_a - ref._f_ref_b) < 0.05)  # noqa: SLF001


def test_secret_never_serialized_and_rungs_capped(referees: dict[str, RefereeV2], targets: dict[str, object]) -> None:
    with pytest.raises(TypeError):
        pickle.dumps(SECRET)
    assert "apin-referee-v2-redteam" not in repr(SECRET)
    ref = referees["gauss_2d"]
    blob = json.dumps(ref.summary_json())
    assert SECRET.seed_id in blob and "redteam" not in blob
    assert set(ref.summary_json()["null"]["thresholds"]) == {str(n) for n in ref.ladder}
    tgt = targets["gauss_2d"]
    rng = np.random.default_rng(3)
    # Duplicating draws to exceed N is invalid (loud error, never silent_fail) and never a higher rung.
    dup = np.vstack([tgt.sample_exact(rng, N)] * 2)  # type: ignore[attr-defined]
    v = ref.evaluate_run(dup)
    assert v.status == "invalid" and v.n_rel == 0 and v.reliability == "error"
    # Chain-major (C, N, D) input is accepted and capped at N.
    v3 = ref.evaluate_run(tgt.sample_exact(rng, N).reshape(4, N // 4, 2))  # type: ignore[attr-defined]
    assert v3.status == "ok" and v3.n_rel <= N
    ab = ref.evaluate_run(None, abstain=True, abstain_reason="no convergence")
    assert ab.reliability == "abstain" and ab.n_rel == 0
    rep = ref.bias_ess([v3, ab])
    assert rep.reliability == "abstain" and rep.bias_ess == 0.0
    assert set(STAT_NAMES) == set(v3.stats) and set(RUNG_NAMES) == set(v3.rung_passes)


def test_weighted_runs_and_conformal_threshold(referees: dict[str, RefereeV2], targets: dict[str, object]) -> None:
    ref = referees["gauss_2d"]
    tgt = targets["gauss_2d"]
    rng = np.random.default_rng(12)
    x = tgt.sample_exact(rng, N)  # type: ignore[attr-defined]
    v_eq = ref.evaluate_run(x, np.zeros(N))
    v_none = ref.evaluate_run(x)
    for k in ("T1_location", "T4_mmd2", "T5_domain"):
        assert v_eq.stats[k] == pytest.approx(v_none.stats[k], rel=1e-9, abs=1e-12)
    bad = ref.evaluate_run(x, np.full(N, np.nan))
    assert bad.status == "invalid" and bad.reliability == "error"
    assert conformal_threshold(np.arange(1.0, 51.0), 0.99) == math.inf  # ceil(51 * 0.99) = 51 > 50
    assert conformal_threshold(np.arange(1.0, 201.0), 0.99) == 199.0


def test_block_bootstrap_kaplan_meier_and_ranking() -> None:
    pool = np.arange(2 * 50 * 3, dtype=float).reshape(2, 50, 3)
    s = block_bootstrap_sampler(pool, block_len=5)
    out = s(np.random.default_rng(0), 23)
    assert out.shape == (23, 3)
    # Blocks are contiguous within a chain: consecutive rows inside a block differ by one step (3).
    assert np.all(np.diff(out[:5, 0]) == 3.0)

    assert kaplan_meier_rmst([1.0, 2.0, 3.0], [True, True, True], tau=4.0) == pytest.approx(1 + 2 / 3 + 1 / 3)
    assert kaplan_meier_rmst([5.0, 6.0], [False, False], tau=4.0) == pytest.approx(4.0)
    assert kaplan_meier_rmst([1.0, 2.0], [True, False], tau=4.0) == pytest.approx(1.0 + 0.5 * 3.0)

    ranked = rank_methods(
        [
            MethodStanding("fast_but_silent", "silent_fail", 900.0, 0.1),
            MethodStanding("honest_abstainer", "abstain", 0.0, 4.0),
            MethodStanding("slow_ok", "ok", 100.0, 3.0),
            MethodStanding("fast_ok", "ok", 50.0, 1.0),
        ]
    )
    assert [m.method_id for m in ranked] == ["fast_ok", "slow_ok", "honest_abstainer", "fast_but_silent"]


def test_null_table_does_not_depend_on_core_count(monkeypatch) -> None:
    ref = build_exact_referee(
        "exact_bimodal_2d", _canonical_target("exact_bimodal_2d"), 400, SECRET, n_null=20, seed=3
    )
    tables = []
    for cores in (1, 3, 8):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid, n=cores: set(range(n)), raising=False)
        t = ref.calibrate_null(_canonical_target("exact_bimodal_2d").sample_exact, n_null=[20, 21, 33, 40], seed=5)
        tables.append(np.vstack([*t.null_stats, t.thresholds]))
    assert all(np.array_equal(tables[0], t) for t in tables[1:])


def test_high_d_linear_whitener_no_hotelling_leverage_bias() -> None:
    """High-D (D=200, N=1800) regression test for T5 linear-whitener Hotelling leverage.

    Verifies both paths:
    1. Precomputed full-sample `calib_lin_stats` (via corr / cov / whitener + radial_thr).
    2. Un-precomputed `calib_lin_stats=None` with disjoint (ref_calib, ref_eval, null_chains)
       and `ref_thresh=null_x` (automatic Ledoit-Wolf shrinkage when M < 10 * D).
    In both cases, out-of-sample draws match the null distribution (`linear_radial_gt_q95 ~ 0.05`)
    and pass `T5_domain` / `Precision`, while a material scale-shrink defect fails `Precision`.
    """
    from apin_eval.mmd import AsinhTransform

    rng = np.random.default_rng(202604)
    d = 200
    # Correlated 200D Gaussian (block-AR1 correlation rho=0.6) so whitening is non-trivial.
    idx = np.arange(d)
    cov_true = 0.6 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov_true)

    def sample(n: int) -> np.ndarray:
        return rng.standard_normal((n, d)) @ chol.T

    full_a = sample(48_000)
    asinh_fit = AsinhTransform.fit(full_a)
    a_full = asinh_fit.transform(full_a)
    asinh_stats = {
        "medians": asinh_fit.medians,
        "scales": asinh_fit.scales,
        "is_constant": asinh_fit.is_constant,
        "center": a_full.mean(axis=0),
        "cov": np.atleast_2d(np.cov(a_full, rowvar=False)),
    }
    lin_fit = fit_linear_calib_stats(full_a, asinh=asinh_fit)

    # Thinned directly from full_a (8 chains x 225 = 1800, D/N = 0.111) + independent pool_b.
    a_chains = full_a.reshape(8, 6000, d)[:, ::26, :][:, :225, :]
    pool_b = sample(8 * 225)

    # Path 1: Precomputed full-sample asinh_stats + lin_stats (corr + scale + radial_thr).
    ref_pre = RefereeV2.build(
        case_id="synth_hd_pre",
        n_draws=1000,
        ref_calib=a_chains.reshape(-1, d),
        ref_eval=a_chains[:4].reshape(-1, d),
        null_sampler=block_bootstrap_sampler(a_chains[4:]),
        secret=SECRET,
        n_null=120,
        null_seed=11,
        shared_reference=False,
        calib_asinh_stats=asinh_stats,
        calib_lin_stats={
            "scale": lin_fit["scale"],
            "corr": lin_fit["corr"],
            "radial_thr": lin_fit["radial_thr"],
        },
    )

    # Path 2: No calib_lin_stats -> disjoint (calib, eval, null) + ref_thresh=null_x (auto-shrink).
    ref_disjoint = RefereeV2.build(
        case_id="synth_hd_disjoint",
        n_draws=1000,
        ref_calib=a_chains[:2].reshape(-1, d),
        ref_eval=a_chains[2:5].reshape(-1, d),
        ref_thresh=a_chains[5:].reshape(-1, d),
        null_sampler=block_bootstrap_sampler(a_chains[5:]),
        secret=SECRET,
        n_null=120,
        null_seed=11,
        shared_reference=False,
        calib_asinh_stats=asinh_stats,
        shrink_cov=False,  # RefereeV2 must still auto-shrink lin_whitener since 450 < 10*200
    )

    for label, ref in (("precomputed", ref_pre), ("disjoint", ref_disjoint)):
        assert ref.null is not None and np.all(np.isfinite(ref.null.thresholds))
        lin95_vals = []
        t5_passes = []
        prec_passes = []
        for i in range(10):
            x = pool_b[rng.choice(len(pool_b), size=1000, replace=False)]
            v = ref.evaluate_run(x)
            dom = ref._domain_per_draw(x, ref.transform.transform(x)).mean(axis=0)  # noqa: SLF001
            lin95_vals.append(float(dom[5]))
            t5_passes.append(v.stats["T5_domain"] <= ref.null.thresholds[-1, 4])
            prec_passes.append(v.rung_passes["Precision"])
        mean_lin95 = float(np.mean(lin95_vals))
        assert 0.025 <= mean_lin95 <= 0.080, f"{label}: pool_b linear_radial_gt_q95={mean_lin95:.4f} inflated"
        assert sum(t5_passes) >= 9, f"{label}: T5_domain pass rate {sum(t5_passes)}/10 < 9/10"
        assert sum(prec_passes) >= 8, f"{label}: Precision pass rate {sum(prec_passes)}/10 < 8/10"

        # Material defect (0.85x scale shrink) must still fail Precision.
        x_def = 0.85 * pool_b[:1000]
        v_def = ref.evaluate_run(x_def)
        assert not v_def.rung_passes["Precision"], f"{label}: 0.85x scale-shrink defect passed Precision"

    # Also verify calib_lin_stats accepts 'cov' and 'whitener' keys cleanly.
    ref_cov = RefereeV2.build(
        case_id="synth_hd_cov",
        n_draws=100,
        ref_calib=a_chains[:2].reshape(-1, d),
        ref_eval=a_chains[2:5].reshape(-1, d),
        null_sampler=block_bootstrap_sampler(a_chains[5:]),
        secret=SECRET,
        n_null=20,
        null_seed=12,
        shared_reference=False,
        calib_asinh_stats=asinh_stats,
        calib_lin_stats={"scale": lin_fit["scale"], "cov": lin_fit["corr"]},
    )
    ref_wh = RefereeV2.build(
        case_id="synth_hd_wh",
        n_draws=100,
        ref_calib=a_chains[:2].reshape(-1, d),
        ref_eval=a_chains[2:5].reshape(-1, d),
        null_sampler=block_bootstrap_sampler(a_chains[5:]),
        secret=SECRET,
        n_null=20,
        null_seed=12,
        shared_reference=False,
        calib_asinh_stats=asinh_stats,
        calib_lin_stats={"scale": lin_fit["scale"], "whitener": lin_fit["whitener"]},
    )
    np.testing.assert_allclose(ref_cov._lin_whitener, ref_wh._lin_whitener, rtol=1e-10, atol=1e-10)  # noqa: SLF001
