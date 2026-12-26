"""BNN tasks from Wiese et al. (2023) and Izmailov et al. (2021): density, symmetry, scores and split."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apin_eval import bnn_metrics as m
from apin_eval import colab_orchestrator as co
from apin_eval.bnn_paper_methods import is_paper_method, run_paper_method
from apin_eval.bnn_suite import (
    BNN_CASE_IDS,
    BNN_REFERENCED_CASE_IDS,
    bnn_bundle_log_density,
    get_bnn_target,
    materialize_salted_bnn_bundle,
)
from apin_eval.friends_targets import (
    has_reference_pool,
    is_friends_bnn,
    load_friends_reference_pool,
    verify_split_half_agreement,
)
from apin_eval.split_registry import load_split_registry

SALT = "bnn-suite-test-salt"


def _point(case_id: str, seed: int = 0) -> np.ndarray:
    t = get_bnn_target(case_id)
    return np.random.default_rng(seed).normal(size=t.dim) * 0.5 * math.sqrt(t.arch.prior_var)


@pytest.mark.parametrize("case_id", BNN_CASE_IDS)
def test_gradient_and_symmetry(case_id: str) -> None:
    t = get_bnn_target(case_id)
    rng = np.random.default_rng(1)
    u, v = _point(case_id), rng.normal(size=t.dim)
    v /= np.linalg.norm(v)
    lp, grad = t.log_density_gradient(u)
    h = 1e-6
    slope = (t.log_density(u + h * v) - t.log_density(u - h * v)) / (2.0 * h)
    assert slope == pytest.approx(float(grad @ v), rel=1e-4, abs=1e-3)
    # Other weights, same density and same predictions.
    w = t.random_symmetry(u, rng)
    assert not np.allclose(w, u)
    assert t.log_density(w) == pytest.approx(lp, rel=1e-12)
    np.testing.assert_allclose(t.forward_functional(w[None]), t.forward_functional(u[None]), atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("case_id", ["bnn_diabetes_tanh3", "bnn_yacht_tanh16x3", "bnn_energy_relu50"])
def test_stan_and_jax_match_numpy(case_id: str, tmp_path) -> None:
    bridgestan = pytest.importorskip("bridgestan")
    import json

    receipt = materialize_salted_bnn_bundle(case_id, SALT, 3, tmp_path)
    data = json.loads((tmp_path / "data.json").read_text())
    library, _ = co._precompiled_real_so(tmp_path / "model.stan")
    model = bridgestan.StanModel(str(library), str(tmp_path / "data.json"), warn=False)
    t = get_bnn_target(case_id)
    z = np.linalg.solve(receipt.A, _point(case_id) - receipt.b)
    expected = float(bnn_bundle_log_density(case_id, data, z)[0])
    lp, grad = model.log_density_gradient(z, propto=False)
    assert lp == pytest.approx(expected, rel=1e-10)
    np.testing.assert_allclose(grad, receipt.A.T @ t.log_density_gradient(receipt.A @ z + receipt.b)[1], rtol=1e-7, atol=1e-6)
    pytest.importorskip("jax")
    from apin_eval.baselines._jax_lane import jax_bundle_logp

    assert float(jax_bundle_logp(case_id, data)(z)) == pytest.approx(expected, rel=1e-10)


def test_referenced_cases_form_their_own_split() -> None:
    assert load_split_registry().targets("applied_bnn") == BNN_REFERENCED_CASE_IDS
    plan = co.make_plan((), ["nutpie"], split="applied_bnn", n_draws=400)
    assert tuple(plan["case_ids"]) == BNN_REFERENCED_CASE_IDS
    with pytest.raises(ValueError, match="mixed-split"):
        co.make_plan((BNN_REFERENCED_CASE_IDS[0], "friends_bnn_xor_moons"), ["nutpie"])


@pytest.mark.parametrize("case_id", BNN_REFERENCED_CASE_IDS)
def test_references_agree_with_themselves(case_id: str) -> None:
    assert is_friends_bnn(case_id) and has_reference_pool(case_id)
    pool = load_friends_reference_pool(case_id)
    assert pool is not None
    n_test = get_bnn_target(case_id).forward_functional(_point(case_id)[None]).shape[-1]
    assert pool["chains"].shape[-1] == n_test
    assert verify_split_half_agreement(pool["pool_a"], pool["pool_b"], chains=pool["chains"])["agreed"]


def test_referee_accepts_its_own_reference_and_rejects_a_shifted_one() -> None:
    case_id = "bnn_diabetes_tanh3"
    plan = {"plan_id": "bnn-test", "n_draws": 1000, "n_null": 200, "n_seeds": 1, "budget": {}}
    referee = co.RefereeCache(plan).get(case_id)
    # Too few null draws make a threshold infinite, and everything passes.
    assert np.isfinite(referee.null.thresholds).all()
    draws = load_friends_reference_pool(case_id)["pool_a"]
    draws = draws[np.random.default_rng(0).choice(len(draws), 1000, replace=False)].reshape(4, 250, -1)
    good, bad = referee.evaluate_run(draws, None), referee.evaluate_run(draws + 0.5 * draws.std(axis=(0, 1)), None)
    assert good.status == bad.status == "ok"
    assert good.n_rung == 1000 and bad.n_rung == 0


def test_metrics_on_known_cases() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=4000)
    s = m.gaussian_scores(y, np.zeros((3, 4000)), np.ones((3, 4000)))
    assert s["lppd"] == pytest.approx(-0.5 * math.log(2 * math.pi) - 0.5, abs=0.05)
    assert s["ece"] < 0.02 and s["coverage90"] == pytest.approx(0.9, abs=0.02)
    # A density that underflows is a large finite loss.
    assert -1e4 < m.lppd(np.array([100.0]), np.zeros((2, 1)), np.ones((2, 1)))[0] < -4e3

    one = np.ones((1, 1))
    p, q = (0 * one, one), (2 * one, one)
    # TV of N(0,1) and N(2,1) is 2 Phi(1) - 1, their KL divergence is 2.
    assert m.regression_total_variation(p, q) == pytest.approx(0.6826895, abs=1e-4)
    assert m.regression_kl_by_chains(p, (2 * np.ones((1, 1, 1)), np.ones((1, 1, 1))), [1])[1] == pytest.approx(2.0, abs=1e-3)

    a, b = np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([[0.6, 0.4], [0.7, 0.3]])
    assert m.agreement(a, b) == 0.5 and m.total_variation(a, b) == pytest.approx(0.4)
    assert m.ood_auroc(a, np.full((5, 2), 0.5)) == 1.0

    assert m.mode_coverage([0.5, 0.5], 2) == pytest.approx(0.5)
    assert m.chains_to_visit_modes([0.57, 0.35, 0.08]) == 56


def test_deep_ensemble_finds_modes() -> None:
    t = get_bnn_target("bnn_diabetes_tanh3")
    out = run_paper_method(t, "map_ensemble:2", seed=0)
    assert out["draws"].shape == (2, 1, t.dim) and out["evals"] > 0 and not out["paper_setting"]
    for (u,) in out["draws"]:
        assert np.abs(t.log_density_gradient(u)[1]).max() < 0.1
    assert is_paper_method("wiese_nuts") and not is_paper_method("nutpie")


def test_nuts_of_wiese_keeps_the_draws_after_warmup() -> None:
    pytest.importorskip("numpyro")
    t = get_bnn_target("bnn_diabetes_tanh3")
    out = run_paper_method(t, "wiese_nuts:3", seed=0, threads=3)
    assert out["draws"].shape == (3, 1, t.dim) and out["evals"] > 3 * 1024 and not out["paper_setting"]
    out = run_paper_method(t, "wiese_single_chain:50", seed=0)
    assert out["draws"].shape == (1, 50, t.dim) and len(np.unique(out["draws"][0, :, 0])) > 40
    # Starts lie near -1200.
    assert min(t.log_density(u) for u in out["draws"][0]) > -420


def test_hmc_of_izmailov_accepts_and_follows_the_paper(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    from apin_eval import bnn_paper_methods as paper

    # A coarser step, which this smooth posterior allows. At that of the paper a run takes minutes.
    monkeypatch.setattr(paper, "HMC_STEP", 1e-2)
    t = get_bnn_target("bnn_diabetes_tanh3")
    out = run_paper_method(t, "izmailov_hmc:20", seed=0)
    assert out["draws"].shape == (1, 20, t.dim)
    # A trajectory of length pi / 2 for a prior of unit variance, in each of 10 + 20 iterations.
    assert out["evals"] == 30 * (157 + 2)
    assert len(np.unique(out["draws"][0, :, 0])) > 10
    # Starts lie near -1200.
    assert np.mean([t.log_density(u) for u in out["draws"][0, 10:]]) > -420


def test_paper_samplers_stop_at_the_time_limit() -> None:
    from scripts.run_bnn_protocol import run_paper_cell

    budget = {"threads": 1, "max_seconds": 60.0}
    out = run_paper_cell("bnn_diabetes_tanh3", "map_ensemble:1", 0, budget)
    assert out["draws"].shape == (1, 1, 38)
    out = run_paper_cell("bnn_diabetes_tanh3", "map_ensemble:100000", 0, budget | {"max_seconds": 3.0})
    assert out["status"] == "timeout" and "draws" not in out
