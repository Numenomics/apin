"""Public numerical, protocol and split fixtures for the experimental PPD referee."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp, ndtri
from scipy.stats import (
    chi2,
    halfnorm,
    multivariate_normal,
    multivariate_t,
    qmc,
    t,
)
from scipy.stats import (
    norm as normal,
)

from apin_eval import pfn_ppd as p
from apin_eval.sbi import weighted_energy_score
from apin_eval.split_registry import assert_zero_leakage, load_split_registry

M = p.M
rng = np.random.default_rng


def test_integer_refinement_and_tv():
    assert p.context_key(2, 0, 1, 3) and not p.context_key(1, 1, 1, 3)
    assert p.positive_endpoint(1, 1, M) == M
    assert p.positive_endpoint(123, M, M) == 123
    assert p.positive_endpoint(0, 0, 1) == M + 1
    assert p.mass_delta(1, 2) == 1 and p.mass_delta(1, 1) == p.mass_delta(0, M + 1) == 0
    assert not p.prefix_step(0, 1, 0, M - 1)
    raw = [0, 0, M, M]
    assert all(p.prefix_step(i, 3, lo, hi) for i, (lo, hi) in enumerate(itertools.pairwise(raw)))
    np.testing.assert_array_equal(p.anchor(raw), [1, M - 2, 1])
    np.testing.assert_array_equal(p.quantize([0.0, 1.0, 0.0]), p.anchor(raw))
    edges = [p.positive_endpoint(i, 3, v) for i, v in enumerate(raw)]
    for ticket in (0, 1, M - 2, M - 1, M):
        assert sum(p.owns_ticket(l, h, ticket) for l, h in itertools.pairwise(edges)) == (
            ticket < M
        )
    for bad in ([0], [1, M], [0, M - 1], [0, 2, 1, M], [0.0, M]):
        with pytest.raises(ValueError):
            p.anchor(bad)
    assert p.tv_term(3, 7, 8, 16) + p.tv_term(5, 9, 8, 16) == 16
    assert p.verify_tv([3, 5], [7, 9], 1, 16)
    assert not p.verify_tv([3, 5], [7, 9], 1, 17)
    assert p.verify_tv([30, 50], [14, 18], 1, 16)
    assert not p.verify_tv([3, 5], [7], 1, 1)
    assert p.tv_term(M + 1, 0, M, 1) == p.TV_INVALID
    assert p.tv_accept(2 * M * M, M, M, 32767, 32767)
    assert not p.tv_accept(p.TV_INVALID, M, M, 32767, 32767)
    assert not p.tv_accept(2**64, 8, 16, 1, 1)
    assert not p.tv_accept(16, 8, 16, 1, 32768)
    assert p.conformal_rank(2**32 - 1, M - 1) == 256
    assert p.conformal_rank(0, 1) == p.conformal_rank(2**32, 1) == p.conformal_rank(2, M) == 0


def _continuous(nu=(3.0, 4.0)):
    grid = p.Grid([-2.5, -1.0, -0.1, 0.5, 3.0], (0.7, 2.4), nu)
    d = np.array([2, 1, 2, 4, 4, 3]) * M // 16
    return p.JointPredictiveLaw([M], [[d]], grid)


@pytest.mark.parametrize("nu", [(2.0, 2.0), (3.0, 4.0), (1.5, 3.0)])
def test_inverses_shape_knots_and_closed_form_quadrature(nu):
    law = _continuous(nu)
    cdf = lambda x: law.cdf(0, x)
    edges = law.grid.edges
    for v in np.r_[np.geomspace(1e-14, 0.1, 9), law.prefixes[0, :-1], 0.75, 0.91, 1 - 1e-15]:
        assert abs(cdf(law.quantile(0, v)) - v) < 1e-12
    assert law.quantile(0, 0) == -np.inf and law.quantile(0, 1) == np.inf
    for x in edges:
        assert cdf(np.nextafter(x, -np.inf)) == pytest.approx(
            cdf(np.nextafter(x, np.inf)), abs=1e-14
        )
        assert law.marginal_log_prob(0, x) == pytest.approx(
            law.marginal_log_prob(0, np.nextafter(x, np.inf))
        )
    for y in np.r_[-9.0, edges, -0.35, 7.0]:
        knots = np.unique(np.r_[-np.inf, edges, y, np.inf])
        numeric = sum(
            quad(lambda x, y=y: (cdf(x) - float(x >= y)) ** 2, a, b, epsabs=2e-14, epsrel=2e-14)[0]
            for a, b in itertools.pairwise(knots)
        )
        assert abs(law.crps(0, y) - numeric) < 1e-12
    assert (law.linear_moments([1]) is None) == (min(nu) <= 2)
    affine = replace(law, affine_shift=10.0, affine_scale=3.0)
    assert affine.marginal_log_prob(0, 11.0) == pytest.approx(
        law.marginal_log_prob(0, 1 / 3) - math.log(3)
    )
    assert affine.crps(0, 11.0) == pytest.approx(3 * law.crps(0, 1 / 3))


def test_nonreducible_mass_and_independent_moments():
    law = p.JointPredictiveLaw([1, M - 1], [[[1, M - 1]], [[2, M - 2]]], p.BERNOULLI)
    assert law.marginal_counts[0, 0] == 2 * M - 1
    assert law.weights[0, 0] == (2 * M - 1) / M**2
    assert not law.marginal_counts.flags.writeable
    for gates in ([0, M], [1.0, M - 1], [-1, M + 1], [M]):
        with pytest.raises(ValueError):
            replace(law, gate_counts=gates)
    d = p.quantize([[0.9, 0.1], [0.1, 0.9]])
    joint = p.JointPredictiveLaw([M // 2] * 2, np.repeat(d[:, None], 10, axis=1), p.BERNOULLI)
    assert joint.linear_moments(np.ones(10)) == pytest.approx((5, 16.9), abs=1e-5)
    assert joint.product().linear_moments(np.ones(10)) == pytest.approx((5, 2.5), abs=1e-5)
    a = np.array([1.0, -1.0] + [0.0] * 8)
    assert joint.linear_moments(a)[1] == pytest.approx(0.18, abs=1e-6)
    assert np.var(joint.sample_joint(30000, rng(1)).sum(axis=1)) == pytest.approx(16.9, abs=0.3)


def test_two_coin_transport_population_regrets():
    # Rescale the M=16 fixture exactly, including its one-ticket positivity floor.
    d = np.array([M // 2, M // 2])
    rho = (7 * M // 16) / (M // 2 - 1)
    table = p.balanced_transport(d, [-1.0, 1.0], rho)
    np.testing.assert_array_equal(table, np.array([[15, 1], [1, 15]]) * M // 16)
    law = p.JointPredictiveLaw([M // 2] * 2, np.stack((table, table), axis=1), p.BERNOULLI)
    y = np.array(list(itertools.product([0.0, 1.0], repeat=2)))
    prob = np.exp([law.joint_log_prob(row) for row in y])
    np.testing.assert_allclose(prob, np.array([113, 15, 15, 113]) / 256)
    independent = law.product()
    q = np.exp([independent.joint_log_prob(row) for row in y])
    assert prob @ np.log(prob / q) == pytest.approx(0.3318636083, abs=1e-10)
    e = 49 / 256
    for outcomes, regret in [
        (y, 2 * (2 - math.sqrt(2)) * e**2),
        (y.sum(axis=1, keepdims=True), 2 * e**2),
    ]:

        def score(weights, outcomes=outcomes):
            return prob @ [weighted_energy_score(outcomes, v, np.log(weights)) for v in outcomes]

        assert score(q) - score(prob) == pytest.approx(regret)
    reverse = replace(law, state_cell_counts=np.stack((table, table[::-1]), axis=1))
    assert reverse.linear_moments([1, 1])[1] < 0.5 < law.linear_moments([1, 1])[1]


@pytest.mark.parametrize("name", ["pfn_nig_v1", "pfn_its_v1", "pfn_mmm_grid_v1"])
def test_continuous_transport_on_correlated_pairs(name):
    """Fixed two-request designs. Integrate over the two gate indices exactly.

    Use common sampled conditional emissions for both couplings, and independent
    replicates for the pair term of the population energy and sum CRPS scores.
    """
    r, _ = p.generate_task(name, 0)
    r = r.take([0, 2] if name == "pfn_nig_v1" else [0, 1])
    law = p.BalancedCoupling(2, rho=0.25).predict(r)
    diag = p.BalancedCoupling(2, rho=0.0).predict(r)
    np.testing.assert_array_equal(law.marginal_counts, diag.marginal_counts)
    for j in range(2):
        for v in (-1.0, 0.0, 1.0):
            assert law.marginal_log_prob(j, v) == diag.marginal_log_prob(j, v)
            assert law.crps(j, v) == diag.crps(j, v)
    # A common low-discrepancy quadrature keeps the difference of the
    # two nearby energy scores well above integration noise.
    u = qmc.Sobol(8, seed=42).random_base2(15)
    target = p.oracle(name, r)
    h = target.weights.cumsum().searchsorted(u[:, 0])
    errors = ndtri(u[:, 1:3])
    if math.isfinite(target.df):
        errors *= np.sqrt(target.df / chi2.ppf(u[:, 3:4], target.df))
    y = target.means[h] + np.einsum("sij,sj->si", target.factors[h], errors)
    idx = np.array(
        [
            law.grid.edges.searchsorted((y[:, j] - law.affine_shift[j]) / law.affine_scale[j])
            for j in range(2)
        ]
    ).T
    conditional = law.state_cell_counts[:, np.arange(2), idx] / M
    ratio = conditional.prod(axis=2).mean(axis=0) / conditional.mean(axis=0).prod(axis=1)
    assert np.log(ratio).mean() > 0

    def strata(uniforms):
        def inverse(row, j):
            c = row.cumsum() / M
            b = law.grid.edges
            p = uniforms[:, j]
            z = np.interp(p, c[:-1], b)
            for sign, k, prob in [(-1, 0, p), (1, -1, 1 - p)]:
                hit = prob < row[k] / M
                z[hit] = b[k] + sign * ((row[k] / M / prob[hit]) ** (1 / 3) - 1)
            return law.affine_shift[j] + law.affine_scale[j] * z

        x = [
            np.column_stack([inverse(row, j) for j, row in enumerate(state)])
            for state in law.state_cell_counts
        ]
        return np.array([np.column_stack((a[:, 0], b[:, 1])) for a in x for b in x])

    x, z = strata(u[:, 4:6]), strata(u[:, 6:])
    for norm in (lambda v: np.linalg.norm(v, axis=-1), lambda v: abs(v.sum(axis=-1))):
        term = norm(x - y).mean(axis=1)
        pair = np.array([norm(z - v).mean(axis=1) for v in x])

        def score(w, term=term, pair=pair):
            return w @ term - 0.5 * w @ pair @ w

        assert score(np.full(4, 0.25)) > score(np.array([0.5, 0.0, 0.0, 0.5]))


@pytest.mark.parametrize("name", p.TARGETS)
def test_reference_and_solvers(name):
    request, truth = p.generate_task(name, 71)
    oracle = p.oracle(name, request)
    assert (oracle is None) == load_split_registry().get(name).quarantined
    if oracle is not None:
        alt = p.ExactBayesOracle().predict(request)
        assert alt.joint_log_prob(truth.outcomes) == pytest.approx(
            oracle.joint_log_prob(truth.outcomes), abs=1e-9
        )
        np.testing.assert_allclose(alt.weights, oracle.weights, atol=1e-11)
        a = rng(1).normal(size=request.m)
        np.testing.assert_allclose(alt.linear_moments(a), oracle.linear_moments(a), atol=1e-10)
        assert p.score_run(oracle, truth, oracle, rng(0), p.Budgets(draws=16)).excess_nll == 0.0
    else:
        with pytest.raises(NotImplementedError):
            p.ExactBayesOracle().predict(request)
    for solver in (
        p.ConjugateRidge(),
        p.EmpiricalBayes(),
        p.Laplace(),
        p.PfnReference(),
        p.DiagonalPFN(),
    ):
        law = solver.predict(request, rng(21), 16)
        assert np.isfinite(law.sample_joint(6, rng(5))).all()


@pytest.mark.parametrize("name", ["pfn_nig_v1", "pfn_mmm_grid_v1", "pfn_pool_v1", "pfn_its_v1"])
def test_projectivity_context_and_query_order(name):
    r, truth = p.generate_task(name, 333)
    model = p.PfnReference()
    train, labels = p.generate_task("pfn_nig_v1", 321)
    model.train_batch([(train, labels.outcomes)])
    law = model.predict(r)
    for perm in ([1, 0], [1], [0], list(reversed(range(r.m)))):
        small = model.predict(r.take(perm, rng(2).permutation(r.n)))
        np.testing.assert_array_equal(law.gate_counts, small.gate_counts)
        np.testing.assert_array_equal(law.state_cell_counts[:, perm], small.state_cell_counts)
        np.testing.assert_array_equal(law.affine_shift[perm], small.affine_shift)
        np.testing.assert_array_equal(law.affine_scale[perm], small.affine_scale)
    with pytest.raises(ValueError, match="duplicate"):
        r.take([1, 1])
    visible = p.visible_request(r)
    assert set(visible) == {"spec", "context", "queries"}
    assert "outcomes" not in visible["queries"][0]
    assert name not in str(visible)
    assert truth.outcomes is not r.y
    changed = []
    for d in r.bank:
        q = d.q.copy()
        q[1] *= -2
        changed.append(replace(d, q=q))
    other = model.predict(replace(r, bank=tuple(changed)))
    np.testing.assert_array_equal(law.marginal_counts[0], other.marginal_counts[0])


def test_weighted_nig_empty_context_exact_noise_and_mode_drop():
    r, t = p.generate_task("pfn_nig_v1", 1, {"n": 0, "weighted": True, "collinear": True})
    ref = p.oracle(t.family, r)
    f = r.bank[0].q
    expected = multivariate_t.logpdf(
        t.outcomes, np.zeros(r.m), (f @ f.T + np.diag(1 / r.wq)) / 2, df=4
    )
    assert ref.joint_log_prob(t.outcomes) == pytest.approx(expected)
    assert np.isfinite(p.PfnReference().predict(r).weights).all()
    r, t = p.generate_task("pfn_nig_v1", 1, {"weighted": True, "known_noise_sd": 0.5})
    ref = p.oracle(t.family, r)
    assert ref.linear_moments([1, 0, -1, 0])[1] == pytest.approx(0.25 * (1 / r.wq[0] + 1 / r.wq[2]))
    r, t = p.generate_task("pfn_bma_v1", 0, {"n": 0})
    ref = p.oracle(t.family, r)
    np.testing.assert_array_equal(ref.weights, [0.5, 0.5])
    assert ref.means[0, 0] == -ref.means[1, 0] == -4.0
    assert (
        p.CollapsedMode().predict(r).linear_moments(np.ones(4))[1]
        < ref.linear_moments(np.ones(4))[1]
    )
    gp, t = p.generate_task("pfn_gp_v1", 1, {"kernel": "matern32", "length_scale": 1.2})
    assert p.oracle(t.family, gp).linear_moments([1, -1, 0, 0])[1] == pytest.approx(0.02)


def test_group_reuse_and_infinite_variance():
    r, t = p.generate_task("pfn_pool_v1", 45)
    law = p.oracle(t.family, r)
    assert not set(r.query_groups[-4:]) & set(r.groups)
    assert r.query_groups[-1] == r.query_groups[-2] != r.query_groups[-3]
    assert (law.factors[0] @ law.factors[0].T)[-1, -2] > 0.1
    r, t = p.generate_task("pfn_robust_v1", 9, {"nu": 1.5})
    assert r.nu == 1.5 and p.oracle(t.family, r) is None
    assert np.isfinite(p.Laplace().predict(r, rng(1), 16).draws).all()


def test_roas_and_lift_are_paired_projections():
    r, t = p.generate_task("pfn_mmm_grid_v1", 1)
    assert len(r.bank) == 16 and r.spend > 0
    assert np.all(r.query_lags[:, 1] == r.policy_lags[:, 1])
    assert np.isclose(r.policy_lags[0, 0, 0], 1.2 * r.query_lags[0, 0, 0])
    assert np.allclose(r.query_lags[0, 0, 1:], r.policy_lags[0, 0, 1:])
    assert not np.allclose(r.bank[0].delta[:4, 4], 0.0)
    assert r.bank[-1].delta[6, 4] > 0  # lagged exposure after the spend shift
    with pytest.raises(ValueError, match="ROAS"):
        replace(r, spend=0.0)
    ref = p.oracle(t.family, r.contrast())
    alt = p.ExactBayesOracle().predict(r.contrast())
    a, _ = t.contrast().decision
    np.testing.assert_allclose(ref.linear_moments(a), alt.linear_moments(a), atol=1e-12)
    out = p.score_run(ref, t.contrast(), ref, rng(4), p.Budgets(draws=16))
    assert out.block_nll is None and out.decision_crps >= 0
    eb = p.EmpiricalBayes().predict(r.contrast())
    high_df = replace(eb, df=1e8)
    assert eb.crps(0, t.difference[0]) == pytest.approx(high_df.crps(0, t.difference[0]), rel=1e-6)
    with pytest.raises(ValueError, match="ambient"):
        ref.joint_log_prob(t.difference)
    r, t = p.generate_task("pfn_its_v1", 20)
    a, offset = t.decision
    law = p.oracle(t.family, r)
    assert offset + a @ t.outcomes == pytest.approx(sum(0.5 + 0.02 * np.arange(1, 13)))
    assert law.project(a, offset).crps(0, offset + a @ t.outcomes) == pytest.approx(
        law.project(-a).crps(0, -a @ t.outcomes)
    )
    assert r.n == 64 and r.query_times.min() > r.times.max()


@pytest.mark.parametrize("diagonal", [False, True])
def test_logit_gradients_and_frozen_round_trip(diagonal):
    stream = rng(5)
    gate, cells = stream.normal(size=4), stream.normal(size=(4, 3, 5))
    observed = [1, 0, 4]

    def objective(g, h):
        return p.logit_loss(g, h, observed, diagonal)

    _, dg, dw = objective(gate, cells)
    x, y = stream.normal(size=gate.shape), stream.normal(size=cells.shape)

    def f(eps):
        return objective(gate + eps * x, cells + eps * y)[0]

    assert (f(1e-5) - f(-1e-5)) / 2e-5 == pytest.approx(x @ dg + np.sum(y * dw), abs=1e-9)
    cls = p.DiagonalPFN if diagonal else p.PfnReference
    model = cls()
    request, truth = p.generate_task("pfn_nig_v1", stream)
    before = model.predict(request)
    loss = model.train_batch([(request, truth.outcomes)])
    assert np.isfinite(loss)
    saved = model.freeze()
    after = model.predict(request)
    assert not np.array_equal(before.state_cell_counts, after.state_cell_counts)
    model.train_batch([(request, truth.outcomes)])
    restored = cls()
    restored.load(saved)
    np.testing.assert_array_equal(
        after.state_cell_counts, restored.predict(request).state_cell_counts
    )
    assert saved.steps == saved.tasks == 1
    if diagonal:
        assert after.joint_log_prob(truth.outcomes) == after.product().joint_log_prob(
            truth.outcomes
        )


def test_controls_particles_pit_and_calibration():
    r, t = p.generate_task("pfn_nig_v1", 0)
    prior = p.PriorOnlyNegativeControl()
    a = prior.predict(r, rng(0), 64)
    b = prior.predict(replace(r, y=r.y + 100), rng(0), 64)
    np.testing.assert_array_equal(a.draws, b.draws)
    c = p.MarginalShuffleControl.predict(a, rng(0))
    np.testing.assert_array_equal(np.sort(a.draws, axis=0), np.sort(c.draws, axis=0))
    assert not np.array_equal(a.draws, c.draws)
    for j in range(a.m):
        assert a.crps(j, 2.0) == c.crps(j, 2.0)
    weights = np.log([0.2, 0.8])
    x = p.ParticleLaw([[1], [4]], weights)
    split = p.ParticleLaw([[1], [1], [4]], np.log([0.1, 0.1, 0.8]))
    assert x.crps(0, 2.0) == pytest.approx(split.crps(0, 2.0))
    assert x.crps(0, 2.0) == pytest.approx(weighted_energy_score(x.draws, [2.0], weights))
    assert p.score_run(a, t, p.oracle(t.family, r), rng(3)).block_nll is None
    law = p.JointPredictiveLaw([M], [[[M // 2] * 2]], p.BERNOULLI)
    t = p.HiddenTruth("pfn_glmm_v1", np.array([0]))

    def random_pit(seed):
        return p.score_run(law, t, None, rng(seed), p.Budgets(draws=4)).pits[0]

    assert 0 < random_pit(1) < 0.5 and random_pit(1) != random_pit(2)
    assert p.score_run(law, t, None, rng(2), p.Budgets(draws=4)).brier == 0.25
    with pytest.raises(ValueError, match="Bernoulli"):
        p.score_run(_continuous(), t, None, rng(1), p.Budgets(draws=4))
    assert p.trajectory_score(_continuous(), [1.0], alpha=0) == 0
    summary = p.calibration_summary([0.25, 0.75])
    assert summary["ks"] == 0.25 and summary["w1"] == 0.125
    assert p.conformal_threshold([1.0, 1.0, 2.0], 0.5) == 1.0
    assert (
        p.conformal_threshold([1.0, 1.0, 2.0], 0.1) == p.conformal_threshold([1.0], 0.0) == math.inf
    )
    with pytest.raises(ValueError):
        p.conformal_threshold([np.nan], 0.1)


def test_negative_excess_distinct_from_open_score():
    r, t = p.generate_task("pfn_nig_v1", 0)
    ref = p.oracle(t.family, r)
    sharper = replace(ref, means=t.outcomes[None], factors=ref.factors * 0.1)
    out = p.score_run(sharper, t, ref, rng(1), p.Budgets(draws=16))
    assert out.excess_nll < 0 and out.normalized_error > 0
    assert set(out.coverage) == set(out.width) == {0.5, 0.8, 0.9, 0.95}
    one_d = p.AnalyticLaw([0.0], [[0.0]], [[[1.0]]])
    truth_1d = p.HiddenTruth("pfn_its_v1", np.array([0.5]), observed=np.array([1.0]))
    sample = p.ParticleLaw([[-1.0], [1.0]])
    decoded_run = p.score_run(one_d, truth_1d, None, rng(2), p.Budgets(draws=2), table=sample)
    particle_run = p.score_run(sample, truth_1d, None, rng(2), p.Budgets(draws=2))
    assert decoded_run.energy == pytest.approx(0.0) and particle_run.energy == pytest.approx(0.5)
    assert decoded_run.decision_energy == pytest.approx(0.0)
    assert particle_run.decision_energy == pytest.approx(0.5)
    table_2 = p.balanced_transport(
        np.array([M // 2, M // 2]), [-1.0, 1.0], (7 * M // 16) / (M // 2 - 1)
    )
    coins = p.JointPredictiveLaw([M // 2] * 2, np.stack((table_2, table_2), axis=1), p.BERNOULLI)
    coin_truth = p.HiddenTruth("pfn_glmm_v1", np.array([0.0, 1.0]))
    stream = rng(11)
    est = np.mean(
        [
            p.score_run(coins, coin_truth, None, stream, p.Budgets(draws=2)).shuffle_energy
            for _ in range(4000)
        ]
    )
    assert est == pytest.approx((2 + math.sqrt(2)) / 8, abs=0.01)


def test_meter_and_splits():
    reg = load_split_registry()
    assert_zero_leakage(reg)
    reg.check_no_leakage(reg.targets("dev") + reg.targets("val"), reg.targets("holdout"))
    from apin_eval.friends_targets import FRIENDS_CASE_IDS

    assert set(reg.targets("applied")) == set(FRIENDS_CASE_IDS)
    assert len(p.TARGETS) == 10 and len(p.DEV) == 7
    assert all(reg.get(t).bench == ("public" if t in p.DEV else "held-out") for t in p.TARGETS)
    assert {t for t in p.TARGETS if reg.get(t).quarantined} == {
        "pfn_mmm_v1",
        "pfn_robust_v1",
        "pfn_synth_v1",
        "pfn_glmm_v1",
    }
    with pytest.raises(ValueError, match="dev"):
        p.Budgets(train_families=("pfn_its_v1",))
    with pytest.raises(ValueError, match="verifier-owned"):
        p.run_repeated(p.PriorOnlyNegativeControl, p.DEV)
    budget = p.Budgets(train_tasks=3, draws=16, batch_size=2)
    report = p.run_repeated(
        p.PfnReference,
        "pfn_nig_v1",
        p.WorkloadSpec.repeated(10),
        budget,
        seed=8,
        calibration_tasks=3,
    )
    assert not report.failures and report.artifact.train_simulations == 3
    assert report.artifact.provenance == "trained_under_meter"
    assert report.artifact.train_wall_seconds > 0
    assert report.calibration["calibrated_trajectory_coverage"] == 1.0
    assert report.calibration["conformal_guarantee"] is True
    transfer = p.run_repeated(
        p.PfnReference, "pfn_gp_v1", p.WorkloadSpec.repeated(4), budget, seed=8, calibration_tasks=3
    )
    assert "calibrated_trajectory_coverage" not in transfer.calibration
    assert transfer.calibration["conformal_guarantee"] is False
    assert 0.0 <= transfer.calibration["transfer_trajectory_coverage"] <= 1.0
    assert set(report.workloads()) == {1, 10}
    assert report.cost(10)[0] == pytest.approx(report.cost(10)[1] * 10)
    assert all(s.cert_valid is None for s in report.open_scores().run_scores)
    report.floor_saturation()
    other = p.run_repeated(
        p.PfnReference,
        "pfn_nig_v1",
        p.WorkloadSpec.repeated(10),
        budget,
        seed=8,
        supplied=report.artifact,
    )
    assert other.artifact.train_wall_seconds is None
    assert other.artifact.provenance == "inference_with_supplied_artifact"
    assert p.artifact_digest(report.artifact) == p.artifact_digest(other.artifact)
    assert p.paired_interval(report, other, rng=rng(5))[0] == 0
    assert len(p.pareto_frontier([report, other], 10)) == 2


def test_worker_absent_timeout_and_invalid_packets(monkeypatch, tmp_path):
    monkeypatch.setenv("NUMENOMICS_PFN_WORKER", str(tmp_path / "absent"))
    assert p.NumenomicsPFN().status == "unavailable"
    report = p.run_repeated(p.NumenomicsPFN, "pfn_nig_v1", p.WorkloadSpec.repeated(1))
    assert report.attempts[0].status == "unavailable" and not report.eligible
    assert report.open_scores().run_scores[0].open_score == -8
    worker = tmp_path / "worker"
    worker.write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\n")
    worker.chmod(0o700)
    with pytest.raises(TimeoutError), p.NumenomicsPFN(worker, timeout=0.05):
        pytest.fail("worker never replies")
    r, _ = p.generate_task("pfn_nig_v1", 0)
    packet = {
        "n_states": 1,
        "n_queries": r.m,
        "n_cells": 3,
        "dyadic_m": M,
        "response_kind": "continuous",
        "gate_counts": [M],
        "state_cell_counts": [1, M - 2, 1] * r.m,
        "affine_shift": [0] * r.m,
        "affine_scale": [1] * r.m,
        "grid_edges": [-1, 1],
        "tail_lambda_left": 1.0,
        "tail_lambda_right": 1.0,
        "tail_nu_left": 3,
        "tail_nu_right": 3,
    }
    assert p.decode_prediction(packet, r).m == r.m
    for change in (
        {"gate_counts": [M - 1]},
        {"unit_fallback": 1},
        {"n_cells": 2, "grid_edges": [], "state_cell_counts": [M - 1, 1] * r.m},
        {"n_cells": 2},
        {"affine_shift": [np.nan] * r.m},
        {"gate_counts": [float(M)]},
        {"affine_scale": [0] * r.m},
        {"n_queries": r.m + 1},
    ):
        with pytest.raises(ValueError):
            p.decode_prediction(packet | change, r)


@pytest.mark.slow
def test_worker_parity_and_training():
    worker = p.NumenomicsPFNDyadic()
    if worker.status == "unavailable":
        pytest.skip("pfn_worker is not built")
    request, truth = p.generate_task("pfn_nig_v1", 41)
    with worker:
        loss = worker.train_batch([(request, truth.outcomes)])
        assert np.isfinite(loss)
        frozen = worker.freeze()
        before = worker.predict(request)
        worker.load(frozen)
        np.testing.assert_array_equal(
            worker.predict(request).state_cell_counts, before.state_cell_counts
        )
        knots = before.affine_shift[0] + before.affine_scale[0] * before.grid.edges
        for knot in knots:
            for v in (np.nextafter(knot, -np.inf), knot, np.nextafter(knot, np.inf)):
                probe = truth.outcomes.copy()
                probe[0] = v
                z = worker.eval_probes(request, probe, [0.5], np.ones(request.m))
                assert z["joint_log_prob"] == pytest.approx(
                    before.joint_log_prob(probe), rel=1e-9, abs=1e-10
                )
                assert z["marginal_cdfs"][0] == pytest.approx(before.cdf(0, v), rel=1e-9, abs=1e-10)
                assert z["marginal_crps"][0] == pytest.approx(
                    before.crps(0, v), rel=1e-9, abs=1e-10
                )
        for family in p.TARGETS:
            r, t = p.generate_task(family, 11)
            law = worker.predict(r)
            probs = [0.001, 0.1, 0.5, 0.9, 0.999]
            a = np.linspace(-1.0, 1.0, r.m)
            y = t.outcomes.copy()
            if not r.binary:
                y[:2] = law.affine_shift[:2] + law.affine_scale[:2] * np.array([-10.0, 9.0])
            probes = worker.eval_probes(r, y, probs, a)

            def same(key, expected, probes=probes):
                np.testing.assert_allclose(probes[key], expected, atol=1e-10, rtol=1e-9)

            same("joint_log_prob", law.joint_log_prob(y))
            same("marginal_log_probs", [law.marginal_log_prob(j, v) for j, v in enumerate(y)])
            same("marginal_cdfs", [law.cdf(j, v) for j, v in enumerate(y)])
            same("marginal_crps", [law.crps(j, v) for j, v in enumerate(y)])
            same("marginal_quantiles", [[law.quantile(j, q) for q in probs] for j in range(r.m)])
            mean, var = law.linear_moments(a)
            same("linear_mean", mean)
            same("linear_var", var)
            assert np.shape(probes["draws"]) == (8, r.m)
            assert probes["draws"] == worker.eval_probes(r, y, probs, a)["draws"]

    # Also verify live v2 continuous head, policy contrast, and blind discovery.
    with p.NumenomicsPFN() as cont_worker:
        assert cont_worker.protocol == "numenomics.pfn_worker.v2"
        mmm_r, mmm_t = p.generate_task("pfn_mmm_v1", 11)
        cont_law = cont_worker.predict(mmm_r)
        assert type(cont_law) is p.AnalyticLaw
        assert np.isfinite(cont_law.joint_log_prob(mmm_t.outcomes))
        contrast_law = cont_worker.predict(mmm_r.contrast())
        assert type(contrast_law) is p.AnalyticLaw and contrast_law.latent
    with p.NumenomicsPFNAuto() as auto_worker:
        for blind_fam in p.BLIND_TARGETS:
            br, bt = p.generate_blind_task(blind_fam, 3)
            blaw = auto_worker.predict(br)
            assert type(blaw) is p.AnalyticLaw and blaw.latent == bt.latent
            if not bt.latent:
                assert np.isfinite(blaw.joint_log_prob(bt.outcomes))


@pytest.mark.slow
def test_standalone_hmc_path_draws():
    for name in p.TARGETS:
        r, _ = p.generate_task(name, 19)
        model = p.NumPyHMC(warmup=4, leapfrog=2)
        law = model.predict(r, rng(15), size=12)
        assert np.isfinite(law.draws).all() and model.accepted > 0


def test_finite_certificate_scope_binding_and_evidence():
    r, _ = p.generate_task("pfn_nig_v1", 1)
    binding = p.request_digest(r)

    def check(request, cells):
        return p.verify_finite_certificate(request, binding, [3, 5], cells, 1, 16)

    cells = [(0, 7), (1, 9)]
    assert check(r, cells)
    assert not check(r.take([1, 0, 2, 3]), cells)
    assert not check(replace(r, y=r.y + 1), cells)
    assert not check(r, cells[::-1]) and not check(r, cells[:1])
    assert not check(r, [(0, 7), (0, 9)]) and not check(r, [(0, 8), (1, 8)])
    assert p.retained_tv_bound(1, 0, 0.1) == 0.1
    assert p.retained_tv_bound(1, 1, 0.1) == pytest.approx(0.55)
    with pytest.raises(ValueError):
        p.retained_tv_bound(0, 1, 0.1)

    # Reducible marginal counts summing to M^2 reduce cleanly via GCD (matching Rust).
    reducible = [M**2 // 2, M**2 // 2]
    assert p.verify_tv([1, 1], reducible, 0, 1)
    # Retained TV is 1/16; full-law TV <= 1/8 iff L >= 14 * U.
    assert (
        p.verify_tv_status([3, 5], [7, 9], 1, 8, evidence_bounds=(14, 1))
        == "verified_finite_events"
    )
    assert (
        p.verify_tv_status([3, 5], [7, 9], 1, 8, evidence_bounds=(13, 1))
        == "insufficient_bound"
    )
    assert p.verify_tv_status([3, 5], [7, 9], 1, 40000) == "unsupported_scale"

    # Table-bound verification recomputes released counts from the decoded dyadic law.
    binary_r, _ = p.generate_task("pfn_glmm_v1", 3)
    law = p.BalancedCoupling(2, rho=0.0).predict(binary_r)
    artifact = p.FrozenArtifact("NumenomicsPFNDyadic", p.SUITE_ID, "trained_under_meter", 0.1, 4, b"v2")
    bound_digest = p.certificate_binding(binary_r, law, query_index=1, artifact=artifact)
    true_counts = law.marginal_counts[1].tolist()
    valid_cells = list(enumerate(true_counts))
    assert p.verify_finite_certificate(
        binary_r,
        bound_digest,
        true_counts,
        valid_cells,
        0,
        1,
        released_law=law,
        query_index=1,
        artifact=artifact,
    )
    # Forged cells matching an unrelated target must fail when bound to `released_law`.
    forged_target = [M // 2, M // 2]
    assert (
        p.verify_finite_certificate(
            binary_r,
            bound_digest,
            forged_target,
            list(enumerate(forged_target)),
            0,
            1,
            released_law=law,
            query_index=1,
            artifact=artifact,
            return_status=True,
        )
        == "invalid_witness"
    )
    assert not p.verify_finite_certificate(
        binary_r,
        bound_digest,
        true_counts,
        valid_cells,
        0,
        1,
        released_law=law,
        query_index=0,
        artifact=artifact,
    )


def test_paired_workloads_and_diagnostic_arms():
    methods = (p.ConjugateRidge, p.BalancedCoupling)
    reports, frontiers = p.benchmark(methods, "pfn_its_v1", p.Budgets(draws=16), workloads=(1, 2))
    assert all(frontiers.values())
    assert reports[0].summary()["prior_energy"] == reports[1].summary()["prior_energy"]
    assert reports[0].summary()["decision_crps"] >= 0
    assert reports[1].summary()["failures"] == 0
    assert p.DEFAULT_K_GRID == (1, 10, 100, 1000)
    report = p.run_repeated(
        p.ConjugateRidge, "pfn_mmm_v1", p.WorkloadSpec.repeated(1), p.Budgets(draws=16)
    )
    assert not report.eligible and report.open_scores() is None
    assert report.attempts[0].scores.decision_energy >= 0
    assert report.attempts[0].scores.support_error >= 0


def test_half_normal_bars_native_margins_and_rank_transport():
    b = np.array([-3.0, -1.5, 0.0, 0.5, 3.0, 4.0])
    w = np.array([0.1, 0.25, 0.125, 0.325, 0.2])
    law = p.NativeHalfNormalBarLaw(b, [w, w], [[-1, 1], [1, -1]], lam=[0.5, 0.75])
    native = p.NativeHalfNormalBarLaw(b, [w, w])
    assert np.all(native.lam == 0)
    for y in [-9.0, -1.5, -0.75, 0.25, 1.0, 3.0, 8.0]:
        knots = np.unique(np.r_[-np.inf, b[1:-1], y, np.inf])
        numeric = sum(
            quad(lambda x, y=y: (law.cdf(0, x) - (x >= y)) ** 2, left, right, epsabs=1e-13)[0]
            for left, right in itertools.pairwise(knots)
        )
        assert law.crps(0, y) == pytest.approx(numeric, abs=1e-12)
        assert law.crps(0, y) == native.crps(0, y)
        assert law.marginal_log_prob(1, y) == native.marginal_log_prob(1, y)
    for j in range(2):
        for u in np.r_[1e-12, 0.001, 0.1, 0.2, 0.47, 0.65, 0.85, 0.999999]:
            assert law.cdf(j, law.quantile(j, u)) == pytest.approx(u, abs=1e-14)
        for side, sign, edge in [(0, -1, b[1]), (-1, 1, b[-2])]:
            sigma = np.diff(b)[side] / normal.ppf(0.75)
            y = edge + sign * 2.5
            pdf = w[side] * halfnorm.pdf(2.5, scale=sigma)
            tail = w[side] * halfnorm.sf(2.5, scale=sigma)
            assert law.marginal_log_prob(j, y) == pytest.approx(math.log(pdf), abs=1e-14)
            assert law.cdf(j, y) == pytest.approx(tail if sign < 0 else 1 - tail, abs=1e-14)
    assert math.exp(law.marginal_log_prob(0, 0.2)) == pytest.approx(w[2] / 0.5)
    ratio = np.empty((2, 2))
    for i, j in itertools.product(range(2), repeat=2):
        y = [law.quantile(0, 0.25 + 0.5 * i), law.quantile(1, 0.25 + 0.5 * j)]
        ratio[i, j] = math.exp(law.joint_log_prob(y) - native.joint_log_prob(y))
    np.testing.assert_allclose(ratio, [[0.625, 1.375], [1.375, 0.625]], atol=1e-14)
    np.testing.assert_allclose(ratio.mean(axis=0), [1, 1], atol=1e-14)
    np.testing.assert_allclose(ratio.mean(axis=1), [1, 1], atol=1e-14)
    draws = law.sample_joint(50000, rng(22))
    assert np.corrcoef(draws.T)[0, 1] < -0.1
    assert abs(np.corrcoef(law.sample_product(50000, rng(22)).T)[0, 1]) < 0.02
    assert np.var(draws.sum(axis=1)) == pytest.approx(law.linear_moments([1, 1])[1], rel=0.03)
    for bad in ([1.5, 0.0], [-0.1, 0.9], [np.nan, 0.0]):
        with pytest.raises(ValueError):
            replace(law, lam=bad)


def test_native_bars_agree_with_prior_labs_distribution():
    if find_spec("tabpfn") is None:
        pytest.skip("optional TabPFN package absent")
    import torch
    from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution

    b = torch.tensor([-4.0, -2.0, -0.5, 1.6, 2.5], dtype=torch.float64)
    logits = torch.tensor([[-2.0, -0.3, -1.2, -1.5]], dtype=torch.float64)
    prior = FullSupportBarDistribution(b)
    law = p.NativeHalfNormalBarLaw(b.numpy(), logits.softmax(-1).numpy())
    for y in [-6.0, -1.75, -0.1, 2.2, 4.0]:
        v = torch.tensor([y], dtype=torch.float64)
        assert law.marginal_log_prob(0, y) == pytest.approx(-prior(logits, v).item(), abs=2e-14)
        assert law.cdf(0, y) == pytest.approx(prior.cdf(logits, v).item(), abs=2e-14)
    for prob in [0.02, 0.31, 0.66, 0.93]:
        assert law.quantile(0, prob) == pytest.approx(prior.icdf(logits, prob).item(), abs=2e-14)


@pytest.mark.parametrize(
    "cls",
    [
        p.EpICLRegressorAdapter,
        p.EpICLCopulaAdapter,
        p.PriorLabsTabPFNV2Native,
        p.PriorLabsTabPFNBalanced,
        p.NGBoostNormal,
    ],
)
def test_external_contenders_and_inference_provenance(cls):
    r, _ = p.generate_task("pfn_nig_v1", 71)
    report = p.run_repeated(
        cls,
        "pfn_nig_v1",
        p.WorkloadSpec.repeated(1),
        p.Budgets(draws=16, train_tasks=1, timeout=180),
        seed=12,
    )
    attempt = report.attempts[0]
    if any(find_spec(name) is None for name in cls.packages):
        with pytest.raises(p.WorkerUnavailable):
            cls().predict(r)
        assert attempt.status == "unavailable"
        return
    assert attempt.status == "ok", attempt.detail
    assert np.isfinite(
        [
            attempt.scores.energy,
            attempt.scores.block_nll,
            attempt.scores.marginal_crps,
            attempt.scores.marginal_nll,
        ]
    ).all()
    assert report.artifact.provenance == "inference_with_supplied_artifact"
    assert report.artifact.train_wall_seconds is None and not report.artifact.train_simulations
    assert set(json.loads(report.artifact.payload)["packages"]) == set(cls.packages)
    assert p.artifact_digest(report.artifact)


@pytest.mark.parametrize("cls", [p.EpICLRegressorAdapter, p.EpICLCopulaAdapter])
def test_epicl_native_function_and_binary_unavailable(cls):
    binary, _ = p.generate_task("pfn_glmm_v1", 12)
    with pytest.raises(NotImplementedError, match="continuous regression only"):
        cls().predict(binary)
    if any(find_spec(name) is None for name in cls.packages):
        return
    r, _ = p.generate_task("pfn_mmm_v1", 8)
    r = r.contrast().take([0, 1, 2], np.arange(16))
    policy = r.policy_lags.copy()
    policy[1] = r.query_lags[1]
    law = cls().predict(replace(r, policy_lags=policy), rng(8), 32)
    assert type(law) is p.ParticleLaw and law.draws.shape == (32, 3)
    np.testing.assert_array_equal(law.draws[:, 1], np.zeros(32))
    assert np.std(law.draws[:, 0]) > 0


def test_native_tabpfn_and_balanced_share_all_5000_margins():
    if find_spec("tabpfn") is None:
        pytest.skip("optional TabPFN package absent")
    r, _ = p.generate_task("pfn_nig_v1", 9)
    native = p.PriorLabsTabPFNV2Native().predict(r)
    balanced = p.PriorLabsTabPFNBalanced().predict(r)
    assert type(native) is type(balanced) is p.NativeHalfNormalBarLaw
    assert native.weights.shape == (r.m, 5000) and np.all(native.lam == 0)
    np.testing.assert_allclose(native.weights, balanced.weights, atol=1e-15)
    assert np.isin(balanced.lam, np.arange(9) / 8).all() and np.any(balanced.lam > 0)
    assert np.all(np.sort(balanced.ranks, axis=0) == np.arange(8)[:, None])
    r, _ = p.generate_task("pfn_mmm_v1", 10)
    r = r.contrast().take([0, 1], np.arange(16))
    alt = p.PriorLabsTabPFNV2Native().predict(replace(r, policy_lags=r.query_lags), rng(2), 8)
    assert type(alt) is p.ParticleLaw
    np.testing.assert_allclose(alt.draws, 0, atol=1e-5)


def test_binary_external_class_alignment():
    r, _ = p.generate_task("pfn_glmm_v1", 2)
    for cls in (p.NGBoostNormal, p.PriorLabsTabPFNV2Native):
        if find_spec(cls.packages[0]) is None:
            continue
        model = cls()
        law = model.predict(r)
        assert law.grid.binary and law.weights.shape == (r.m, 2)
        assert np.all(model.predict(replace(r, y=np.ones(r.n))).weights[:, 1] > 0.999)


def test_mixed_df_rectangular_scatter_density_projection_and_sampling():
    mu = np.array([[-0.1, 0.2], [0.9, 2.0], [-1.0, -0.5]])
    f = [np.array([[1.0], [1.5]]), np.empty((2, 0)), np.array([[0, 1, 0.5], [1, 1, 0]])]
    diag = np.array([[0.7, 0.9], [0.5, 0.2], [0.2, 0.1]])
    dfs = [7.0, None, 12.0]
    w = np.array([0.25, 0.3, 0.45])
    law = p.AnalyticLaw(np.log(w), mu, f, dfs=dfs, diag_var=diag)
    cov = [a @ a.T + np.diag(v) for a, v in zip(f, diag, strict=True)]
    y = np.array([0.25, 0.1])
    ll = [
        multivariate_t.logpdf(y, mu[0], cov[0], df=7),
        multivariate_normal.logpdf(y, mu[1], cov[1]),
        multivariate_t.logpdf(y, mu[2], cov[2], df=12),
    ]
    assert law.joint_log_prob(y) == pytest.approx(logsumexp(ll, b=w), abs=1e-13)
    for j in range(2):
        laws = [
            dist(loc=loc[j], scale=math.sqrt(v[j, j]))
            for dist, loc, v in zip(
                (lambda **kw: t(7, **kw), normal, lambda **kw: t(12, **kw)), mu, cov, strict=True
            )
        ]

        def cdf(x, laws=laws):
            return sum(weight * d.cdf(x) for weight, d in zip(w, laws, strict=True))

        assert law.cdf(j, y[j]) == pytest.approx(cdf(y[j]), abs=1e-14)
        assert law.marginal_log_prob(j, y[j]) == pytest.approx(
            logsumexp([d.logpdf(y[j]) for d in laws], b=w), abs=1e-13
        )
        for u in [0.0001, 0.1, 0.5, 0.9, 0.999]:
            assert cdf(law.quantile(j, u)) == pytest.approx(u, abs=1e-11)
        numeric = (
            quad(lambda x: cdf(x) ** 2, -np.inf, y[j])[0]
            + quad(lambda x: (1 - cdf(x)) ** 2, y[j], np.inf)[0]
        )
        assert law.crps(j, y[j]) == pytest.approx(numeric, abs=1e-10)
    a = np.array([1.0, -2.0])
    projected = law.project(a, offset=0.25)
    assert projected.dfs == (7.0, math.inf, 12.0)
    np.testing.assert_allclose(projected.scales[:, 0] ** 2, [a @ v @ a for v in cov])
    expected = sum(
        weight * (k * (a @ v @ a) + (a @ loc - w @ mu @ a) ** 2)
        for k, weight, v, loc in zip([7 / 5, 1, 12 / 10], w, cov, mu, strict=True)
    )
    assert law.linear_moments(a) == pytest.approx((w @ mu @ a, expected), abs=1e-12)
    sample = law.sample_joint(60000, rng(18))
    assert np.var(sample @ a) == pytest.approx(expected, rel=0.025)
    product = law.sample_product(60000, rng(20))
    assert abs(np.corrcoef(product.T)[0, 1]) < 0.015
    for draws in (sample, product):
        for j in range(2):
            assert np.mean(draws[:, j] <= 0.2) == pytest.approx(law.cdf(j, 0.2), abs=0.008)


def test_atomic_marginals_singular_duplicates_and_df_limits():
    law = p.AnalyticLaw([0], [[3.0, 3.0, 0.0]], [[[2.0], [2.0], [0.0]]], 4, True)
    assert law.linear_moments([1, -1, 0]) == (0, 0)
    assert replace(law, df=8).linear_moments([1, 0, 0])[1] == pytest.approx(16 / 3)
    draws = law.sample_joint(128, rng(2))
    np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
    assert np.all(draws[:, 2] == 0)
    with pytest.raises(ValueError, match="ambient"):
        law.joint_log_prob([2, 2, 0])
    atom = p.AnalyticLaw([0], [[1.5]], np.empty((1, 1, 0)), dfs=[1.0], latent=True)
    for prob in [0, 0.01, 0.5, 0.9, 1]:
        assert atom.quantile(0, prob) == 1.5
    assert atom.cdf(0, 1.5) == 1 and atom.cdf(0, 1.49) == 0
    assert atom.marginal_log_prob(0, 1.5) == 0
    assert atom.marginal_log_prob(0, 2) == -math.inf
    assert atom.crps(0, 4.0) == 2.5
    mixed = p.AnalyticLaw([0, 0], [[2], [2]], [[[]], [[1.0]]], dfs=[None, 3.0])
    assert mixed.quantile(0, 0.4) == mixed.quantile(0, 0.7) == 2
    assert mixed.cdf(0, 2.0) == pytest.approx(0.75)
    assert np.isfinite(mixed.crps(0, 1.5))
    assert replace(mixed, dfs=[1, 2]).linear_moments([1]) is None
    for change in (
        {"dfs": [-1]},
        {"dfs": [np.nan]},
        {"dfs": [2, 3]},
        {"diag_var": [[-1.0]]},
        {"factors": [np.empty((2, 0))]},
    ):
        with pytest.raises(ValueError):
            replace(atom, **change)


def _worker_packet(r):
    return {
        "n_states": 1,
        "n_queries": r.m,
        "n_cells": 3,
        "dyadic_m": M,
        "response_kind": "continuous",
        "gate_counts": [M],
        "state_cell_counts": [1, M - 2, 1] * r.m,
        "affine_shift": [0] * r.m,
        "affine_scale": [1] * r.m,
        "grid_edges": [-1, 1],
        "tail_lambda_left": 1.0,
        "tail_lambda_right": 1.0,
        "tail_nu_left": 3,
        "tail_nu_right": 3,
        "continuous_law": {
            "kind": "elliptical_mixture",
            "log_weights": [0.0, 0.0],
            "dfs": [None, 7.0],
            "means": [[0.0] * r.m, [1.0] * r.m],
            "factors": [[[]] * r.m, [[0.5]] * r.m],
            "diag_var": [[1.0] * r.m] * 2,
        },
    }


def test_worker_extended_fields_and_digest_order():
    for name in p.TARGETS:
        r, _ = p.generate_task(name, 5)
        spec = p.visible_request(r)["spec"]
        assert spec["student_nu"] == r.nu
        assert spec["residual_ar1"] == (r.model == "simplex_ar")
        assert spec["pooling_group_dim"] == (2 if np.any(r.groups) else None)
        assert spec["effect_constraint"] == {
            "simplex_ar": "simplex_donors",
            "positive_media": "positive_media",
        }.get(r.model)
        assert spec["gp_kernel"] == (
            {"kind": r.kernel, "length_scale": r.length_scale, "amplitude": 1.0, "noise_sd": 0.1}
            if r.model == "gp"
            else None
        )
        assert "model" not in spec and name not in str(spec)
        assert p.request_digest(r) == p.request_digest(r.take(context=rng(5).permutation(r.n)))
        assert p.request_digest(r) != p.request_digest(replace(r, auto_discover=True))
    r, _ = p.generate_task("pfn_mmm_v1", 10)
    packet = p.visible_request(r)
    assert packet["spec"]["warp_params"] == list(r.bank[0].warp)
    assert packet["context"]["lag_windows"] == r.lags.tolist()
    assert packet["queries"][2]["lag_windows"] == r.query_lags[2].tolist()
    assert packet["queries"][2]["policy_lag_windows"] == r.policy_lags[2].tolist()
    for key in ["lags", "query_lags", "policy_lags"]:
        assert p.request_digest(r) != p.request_digest(replace(r, **{key: getattr(r, key) + 1}))
    tied = r.take(context=[1, 1])
    tied = replace(tied, lags=r.lags[:2])
    assert p.request_digest(tied) == p.request_digest(tied.take(context=[1, 0]))


def test_continuous_worker_validates_both_heads():
    r, _ = p.generate_task("pfn_nig_v1", 8)
    packet = _worker_packet(r)
    law = p.decode_prediction(packet, r)
    assert type(law) is p.AnalyticLaw and law.dfs == (math.inf, 7)
    assert np.isfinite(law.joint_log_prob(np.ones(r.m)))
    assert type(p.decode_prediction(packet, r, prefer_continuous=False)) is p.JointPredictiveLaw
    for bad in [
        {"kind": "callback"},
        {"dfs": [0, 1]},
        {"dfs": [None, np.inf]},
        {"dfs": [True, 1]},
        {"log_weights": [0, np.nan]},
        {"means": [[0], [1]]},
        {"means": [[np.inf] * r.m] * 2},
        {"diag_var": [[-0.1] * r.m] * 2},
        {"diag_var": [0.1] * r.m},
        {"factors": [[[]], [[]]]},
        {"factors": [[[np.nan]] * r.m] * 2},
        {"dfs": []},
    ]:
        with pytest.raises(ValueError):
            p.decode_prediction(packet | {"continuous_law": packet["continuous_law"] | bad}, r)
    with pytest.raises(ValueError):
        p.decode_prediction(packet | {"gate_counts": [0]}, r)
    binary, _ = p.generate_task("pfn_glmm_v1", 10)
    packet = _worker_packet(binary) | {
        "grid_edges": [],
        "response_kind": "bernoulli",
        "n_cells": 2,
        "state_cell_counts": [1, M - 1] * binary.m,
    }
    assert p.decode_prediction(packet, binary).grid.binary


def test_v1_worker_schema_fallback_and_auto(monkeypatch):
    r, _ = p.generate_task("pfn_nig_v1", 5)
    calls = []

    def call(cmd, **kwargs):
        calls.append(kwargs)
        if "auto_discover" in kwargs["spec"]:
            raise RuntimeError("unknown field student_nu")
        return _worker_packet(r)

    worker = p.NumenomicsPFNDyadic()
    worker.protocol = "numenomics.pfn_worker.v1"
    monkeypatch.setattr(worker, "call", call)
    assert type(worker.predict(r)) is p.JointPredictiveLaw
    assert len(calls) == 2 and calls[-1] == p.visible_request(r, extra_spec=False)
    auto = p.NumenomicsPFNAuto()
    auto.protocol = worker.protocol
    monkeypatch.setattr(auto, "call", call)
    with pytest.raises(p.WorkerUnavailable):
        auto.predict(r)
    assert calls[-1]["spec"]["auto_discover"]


def test_prospective_blind_track_is_raw_and_separate():
    assert len(p.BLIND_TARGETS) == 4 and not set(p.BLIND_TARGETS) & set(p.TARGETS)
    with pytest.raises(ValueError):
        p.run_repeated(p.ConjugateRidge, [p.BLIND_TARGETS[0], p.TARGETS[0]])
    with pytest.raises(ValueError):
        p.Budgets(train_families=p.BLIND_TARGETS)
    for name in p.BLIND_TARGETS:
        r, truth = p.generate_blind_task(name, 14)
        assert p.request_digest(r) == p.request_digest(p.as_blind_tabular(r))
        if truth.latent:
            assert truth.decision is None
            np.testing.assert_array_equal(r.bank[0].q[::2], r.bank[0].q[1::2])
            np.testing.assert_array_equal(truth.outcomes[::2], truth.outcomes[1::2])
    for name in [
        "pfn_gp_v1",
        "pfn_robust_v1",
        "pfn_mmm_grid_v1",
        "pfn_mmm_v1",
        "pfn_pool_v1",
        "pfn_bma_v1",
    ]:
        r, _ = p.generate_task(name, 2)
        clean = p.as_blind_tabular(r)
        visible = p.visible_request(clean)
        spec = visible["spec"]
        assert spec["auto_discover"] and not spec["bank_candidates"]
        assert not any(
            spec[k]
            for k in (
                "gp_kernel",
                "known_noise_sd",
                "pooling_group_dim",
                "effect_constraint",
                "residual_ar1",
                "student_nu",
            )
        )
        assert "warp_params" not in spec and "lag_windows" not in str(visible)
        assert clean.kernel == "" and clean.spend is None and np.all(clean.w == 1)
        if r.model == "gp":
            np.testing.assert_array_equal(clean.bank[0].x, r.times[:, None])
    report = p.run_repeated(
        p.ConjugateRidge, p.BLIND_TARGETS, p.WorkloadSpec.repeated(4), p.Budgets(draws=16)
    )
    assert not report.failures and not report.eligible and report.open_scores() is None
    assert report.attempts[1].scores.block_nll is None
    assert report.summary()["excess_nll"] is None


def test_legacy_structured_worker_retains_statistical_declarations(monkeypatch):
    r, _ = p.generate_task("pfn_mmm_v1", 40)
    packet = _worker_packet(r)
    head = packet["continuous_law"]
    head.pop("kind")
    head["latent"] = False
    with pytest.raises(ValueError, match="unknown continuous law"):
        p.decode_prediction(packet, r)

    def call(cmd, **kwargs):
        if "warp_params" in kwargs["spec"]:
            raise RuntimeError("unknown field `warp_params`")
        assert kwargs["spec"]["effect_constraint"] == "positive_media"
        assert kwargs["context"]["lag_windows"] == r.lags.swapaxes(1, 2).tolist()
        assert kwargs["queries"][0]["policy_lag_windows"] == r.policy_lags[0].T.tolist()
        return packet

    worker = p.NumenomicsPFN()
    worker.protocol = "numenomics.pfn_worker.v1"
    monkeypatch.setattr(worker, "call", call)
    assert type(worker.predict(r)) is p.AnalyticLaw
    worker.protocol = "numenomics.pfn_worker.v2"
    with pytest.raises(ValueError, match="unknown continuous law"):
        worker.predict(r)

    # Native v2 workers send [row, lag, channel] without retries and require continuous_law.
    v2_calls = []
    v2_packet = _worker_packet(r)
    v2_packet["continuous_law"]["latent"] = False

    def call_v2(cmd, **kwargs):
        v2_calls.append(kwargs)
        assert "warp_params" not in kwargs["spec"]
        assert kwargs["context"]["lag_windows"] == r.lags.swapaxes(1, 2).tolist()
        assert kwargs["queries"][0]["policy_lag_windows"] == r.policy_lags[0].T.tolist()
        return v2_packet

    v2_worker = p.NumenomicsPFN()
    v2_worker.protocol = "numenomics.pfn_worker.v2"
    monkeypatch.setattr(v2_worker, "call", call_v2)
    assert type(v2_worker.predict(r)) is p.AnalyticLaw
    assert len(v2_calls) == 1

    monkeypatch.setattr(
        v2_worker, "call", lambda cmd, **kw: {k: v for k, v in v2_packet.items() if k != "continuous_law"}
    )
    with pytest.raises(ValueError, match="omitted continuous law"):
        v2_worker.predict(r)

    # Lazy startup without entering context manager must detect v2 before building fields.
    lazy_worker = p.NumenomicsPFN()
    if lazy_worker.status == "available":
        try:
            assert type(lazy_worker.predict(r)) is p.AnalyticLaw
            assert lazy_worker.protocol in ("numenomics.pfn_worker.v1", "numenomics.pfn_worker.v2")
        finally:
            lazy_worker.close()


def test_referee_rejects_participant_subclasses():
    class Participant(p.NativeHalfNormalBarLaw):
        def joint_log_prob(self, y):
            pytest.fail("untrusted method invoked")

    _, truth = p.generate_task("pfn_nig_v1", 1)
    with pytest.raises(TypeError, match="referee-decoded"):
        p.score_run(Participant([-1, 0, 1], [[0.5, 0.5]] * 4), truth, None, rng(0))
    with pytest.raises(ValueError, match="registered contender"):
        p.run_repeated(Participant, "pfn_nig_v1")


def test_binary_columns_reversed():
    from apin_eval._pfn_external import _bernoulli

    class ReversedClasses:
        classes_ = np.array([1, 0])

        def fit(self, x, y):
            return self

        def predict_proba(self, q):
            return np.array([[0.8, 0.2], [0.1, 0.9]])

    x = np.arange(2)[:, None]
    law = _bernoulli(ReversedClasses(), x, np.array([0, 1]), x)
    np.testing.assert_allclose(law.weights[:, 1], [0.8, 0.1], atol=2 / M)


def test_analytic_qr_scatter_and_tiny_df_zero_scatter_draws():
    conditioned = p.AnalyticLaw([0.0], [[0.0, 0.0]], [[[1e8], [1e8]]], diag_var=[[1.0, 1.0]])
    expected_ll = -math.log(2 * math.pi) - 0.5 * math.log(2e16 + 1.0)
    assert conditioned.joint_log_prob([0.0, 0.0]) == pytest.approx(expected_ll, abs=1e-9)

    asymmetric = p.AnalyticLaw([0.0], [[0.0, 0.0]], [[[1e8], [1e8]]], diag_var=[[1e-10, 0.0]])
    swapped = p.AnalyticLaw([0.0], [[0.0, 0.0]], [[[1e8], [1e8]]], diag_var=[[0.0, 1e-10]])
    expected_asym = -math.log(2 * math.pi) - math.log(1e3)
    assert asymmetric.joint_log_prob([0.0, 0.0]) == pytest.approx(expected_asym, abs=1e-12)
    assert swapped.joint_log_prob([0.0, 0.0]) == pytest.approx(expected_asym, abs=1e-12)
    assert asymmetric.joint_log_prob([1.25, -0.75]) == pytest.approx(
        swapped.joint_log_prob([-0.75, 1.25]), rel=1e-14, abs=1e-12
    )

    coord_scaled = p.AnalyticLaw([0.0], [[0.0, 0.0]], [[[1.0, 1.0], [1e-16, 0.0]]])
    expected_coord = -math.log(2 * math.pi) - math.log(1e-16)
    assert coord_scaled.joint_log_prob([0.0, 0.0]) == pytest.approx(expected_coord, abs=1e-12)

    singular = p.AnalyticLaw([0.0], [[0.0, 0.0]], [[[1e8], [1e8]]], diag_var=[[0.0, 0.0]])
    with pytest.raises(ValueError, match="singular scatter"):
        singular.joint_log_prob([0.0, 0.0])
    collinear = p.AnalyticLaw(
        [0.0], [[0.0, 0.0]], [[[1e8, 2e8], [1e8, 2e8]]], diag_var=[[0.0, 0.0]]
    )
    with pytest.raises(ValueError, match="singular scatter"):
        collinear.joint_log_prob([0.0, 0.0])

    point = p.AnalyticLaw(
        [0.0],
        [[3.5, -2.0]],
        [np.zeros((2, 0))],
        dfs=(0.01,),
        diag_var=[[0.0, 0.0]],
    )
    joint = point.sample_joint(1000, np.random.default_rng(42))
    prod = point.sample_product(1000, np.random.default_rng(42))
    assert not np.isnan(joint).any() and not np.isnan(prod).any()
    np.testing.assert_array_equal(joint, np.broadcast_to([3.5, -2.0], (1000, 2)))
    np.testing.assert_array_equal(prod, np.broadcast_to([3.5, -2.0], (1000, 2)))

    mixed = p.AnalyticLaw(
        [0.0],
        [[3.5, 0.0]],
        [[[0.0], [1.0]]],
        dfs=(0.01,),
        diag_var=[[0.0, 0.0]],
    )
    mixed_joint = mixed.sample_joint(1000, np.random.default_rng(42))
    mixed_prod = mixed.sample_product(1000, np.random.default_rng(42))
    assert not np.isnan(mixed_joint).any() and not np.isnan(mixed_prod).any()
    np.testing.assert_array_equal(mixed_joint[:, 0], 3.5)
    np.testing.assert_array_equal(mixed_prod[:, 0], 3.5)
