"""Slice 4 tests: analytic shapes (finite-diff gradients, exact draws, tempered mixtures,
Student-t nu=1.5 defined functionals) and exact-draw invariance (good HMC passes, ULA /
identity / biased MALA fail, lifted aux kernels work, soft-min LCB)."""

import math
from pathlib import Path

import numpy as np
import pytest

from harness import invariance, shapes
from harness.logdensity import Chain

EXAMPLES = Path(__file__).parent.parent / "examples" / "samplers"


def _load_kernel(path: Path):
    """(adapt, transition) of an in-process example kernel file."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"apin_example_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.adapt, mod.transition


@pytest.mark.parametrize("factory", [
    lambda: shapes.IllCondGaussian(5, seed=1, rotated=True, scale_stress=2.0, kappa=50.0),
    lambda: shapes.NealsFunnel(5, seed=2, rotated=True, scale_stress=0.5),
    lambda: shapes.Banana(5, seed=3, rotated=True, scale_stress=1.5),
    lambda: shapes.HybridRosenbrock(4, seed=4, rotated=True),
    lambda: shapes.StudentT(4, seed=5, rotated=True, nu=1.5),
    lambda: shapes.StudentT(4, seed=6, rotated=False, nu=5.0),
    lambda: shapes.GaussianMixture(4, seed=7, rotated=True, separation=3.0),
    lambda: shapes.GaussianMixture(4, seed=8, rotated=False, separation=7.0, weights=(0.3, 0.7), multimodal=True),
])
def test_analytic_shapes_gradient_and_exact_moments(factory):
    tgt = factory()
    rng = np.random.default_rng(123)
    draws = tgt.exact_draws(4000, rng)
    # 1. Finite-difference gradient check at an exact draw
    x0 = draws[0]
    lp0, g0 = tgt.log_density_gradient(x0)
    assert math.isfinite(lp0) and np.all(np.isfinite(g0))
    eps = 1e-6
    fd = np.empty_like(g0)
    for j in range(tgt.dim):
        e = np.zeros(tgt.dim)
        e[j] = eps
        fd[j] = (tgt.log_density(x0 + e) - tgt.log_density(x0 - e)) / (2.0 * eps)
    assert np.allclose(g0, fd, atol=1e-4, rtol=1e-4)

    # 2. Exact draws match exact_truth() within Monte Carlo error
    z = tgt.to_latent(draws)
    funcs = tgt.latent_functionals(z)
    truth = tgt.exact_truth()
    for name, (mu, sd) in truth.items():
        err = abs(float(np.mean(funcs[name])) - mu)
        assert err < 5.0 * sd / math.sqrt(len(draws)), (tgt.family, name, err, sd)


def test_student_t_nu_1_5_excludes_undefined_moments():
    t15 = shapes.StudentT(3, seed=1, nu=1.5)
    truth15 = t15.exact_truth()
    assert "z0_mean" not in truth15 and "z0_sq" not in truth15
    assert {"z0_lt_q05", "z0_lt_q95", "z0_in_iqr", "z0_pos"} == set(truth15)

    t5 = shapes.StudentT(3, seed=1, nu=5.0)
    assert {"z0_mean", "z0_sq"} <= set(t5.exact_truth())


def test_tempered_gaussian_mixture_exact_rejection_sampler():
    """Council B2: exact rejection draws from pi^beta match numerical importance weights."""
    mix = shapes.GaussianMixture(2, seed=42, rotated=False, separation=4.0, weights=(0.25, 0.75), multimodal=True)
    rng = np.random.default_rng(9)
    beta = 0.4
    draws = mix.exact_tempered_draws(8000, beta, rng)
    z = mix.to_latent(draws)
    # Importance-reweight draws from pi^beta back to pi (w_i propto exp((1 - beta) log pi(x)))
    lps = np.array([mix.log_density(x) for x in draws])
    log_w = (1.0 - beta) * lps
    w = np.exp(log_w - np.max(log_w))
    w /= w.sum()
    est_mode1 = float(np.sum(w * (z[:, 0] > 0.0)))
    true_mode1 = mix.exact_truth()["mode1_weight"][0]
    assert abs(est_mode1 - true_mode1) < 0.03


def test_invariance_passes_good_hmc_and_catches_ula_and_identity():
    tgt = shapes.IllCondGaussian(4, seed=11, rotated=True, kappa=10.0)

    # 1. Good HMC passes both invariance and mixing
    good = invariance.check_target_invariance(
        tgt, _load_kernel(EXAMPLES / "hmc.py"), seed=7, n_chains=96, k_steps=15, adapt_draws=120
    )
    assert good.passed and good.invariance_ok and good.mixing_ok, good

    # 2. Identity kernel passes stationarity but FAILS mixing (Council B3)
    def id_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {}, (x, None), [1.0], "none"

    def id_trans(tuning, chain, oracle, rng):
        return chain.position, None

    stuck = invariance.check_target_invariance(tgt, (id_adapt, id_trans), seed=7, n_chains=48, k_steps=10)
    assert not stuck.passed and stuck.invariance_ok and not stuck.mixing_ok

    # 3. Deliberately biased ULA (large step) FAILS invariance
    def big_ula_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density_gradient(x)
        return {"h": 0.9}, (x, None), [1.0], "none"

    def big_ula_trans(tuning, chain, oracle, rng):
        x = chain.position
        _, g = oracle.log_density_gradient(x)
        y = x + 0.5 * tuning["h"] * g + math.sqrt(tuning["h"]) * rng.standard_normal(x.size)
        if math.isfinite(oracle.log_density(y)):
            return y, None
        return x, None

    bad = invariance.check_target_invariance(tgt, (big_ula_adapt, big_ula_trans), seed=7, n_chains=1024, k_steps=20)
    assert not bad.passed and not bad.invariance_ok, bad


def test_lifted_nonreversible_nrpt_parity_kernel_passes_tempered_mixture_invariance():
    """Exact-draw joint stationarity on pi^beta0 x pi^1 x Unif({0,1}) for a lifted parity kernel."""
    mix = shapes.GaussianMixture(2, seed=5, rotated=False, separation=3.0)

    def adapt(oracle, budget, rng):
        pos = rng.standard_normal((2, oracle.dim))
        for w in range(2):
            oracle.log_density(pos[w])
        return {"step": 0.5, "betas": [0.5, 1.0]}, Chain(pos, 0), [0.5, 1.0], {"kind": "uniform_discrete", "k": 2}

    def transition(tuning, chain, oracle, rng):
        pos = chain.position.copy()
        parity = int(chain.aux)
        betas = tuning["betas"]
        lps = [oracle.log_density(pos[w]) for w in range(2)]
        # Exact RWM step per walker at its inverse temperature beta
        for w, b in enumerate(betas):
            cand = pos[w] + tuning["step"] * rng.standard_normal(oracle.dim)
            lpc = oracle.log_density(cand)
            if math.isfinite(lpc) and math.log(rng.uniform()) < b * (lpc - lps[w]):
                pos[w], lps[w] = cand, lpc
        # DEO swap when parity == 0
        if parity == 0:
            log_a = (betas[1] - betas[0]) * (lps[0] - lps[1])
            if math.log(rng.uniform()) < log_a:
                pos[0], pos[1] = pos[1].copy(), pos[0].copy()
        return Chain(pos, 1 - parity)

    res = invariance.check_target_invariance(mix, (adapt, transition), seed=19, n_chains=128, k_steps=15)
    assert res.passed, res


def test_shapes_handle_extreme_overflow_inputs_cleanly():
    """Review 3 #4: extreme proposals during unstable leapfrog must return (-inf, nan), never OverflowError."""
    suite = shapes.make_suite(seed=7, dim=4, include_multimodal=True)
    for tgt in suite:
        for bad in (np.full(tgt.dim, 1e200), np.full(tgt.dim, -1e200), np.full(tgt.dim, math.nan)):
            lp, g = tgt.log_density_gradient(bad)
            assert lp == -math.inf and np.all(np.isnan(g)), (tgt.family, lp, g)


def test_invariance_catches_aux_law_violation_and_walker_copying():
    """Review 1 #1: resetting a declared uniform_discrete aux bit to 0 or copying walkers MUST fail."""
    tgt = shapes.IllCondGaussian(3, seed=5, rotated=False, kappa=4.0)

    # 1. Exact position draws (RWM on Gaussian) that reset uniform_discrete(2) aux bit to 0
    def bad_aux_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {}, Chain(x, 0), [1.0], {"kind": "uniform_discrete", "k": 2}

    def bad_aux_trans(tuning, chain, oracle, rng):
        x = chain.position
        lpx = oracle.log_density(x)
        cand = x + 0.8 * rng.standard_normal(x.size)
        lpc = oracle.log_density(cand)
        if math.isfinite(lpc) and math.log(rng.uniform()) < (lpc - lpx):
            x = cand
        return Chain(x, 0)  # violates Unif({0, 1})!

    res_aux = invariance.check_target_invariance(
        tgt, (bad_aux_adapt, bad_aux_trans), seed=3, n_chains=64, k_steps=10,
    )
    assert not res_aux.passed and not res_aux.invariance_ok and not res_aux.aux_ok, res_aux

    # 2. 2-walker kernel that copies walker 0 into walker 1 (destroys independence)
    def copy_adapt(oracle, budget, rng):
        pos = np.zeros((2, oracle.dim))
        oracle.log_density(pos[0])
        return {}, Chain(pos, None), [1.0, 1.0], "none"

    def copy_trans(tuning, chain, oracle, rng):
        x = chain.position[0]
        lpx = oracle.log_density(x)
        cand = x + 0.8 * rng.standard_normal(x.size)
        lpc = oracle.log_density(cand)
        if math.isfinite(lpc) and math.log(rng.uniform()) < (lpc - lpx):
            x = cand
        return Chain(np.vstack([x, x]), None)

    res_copy = invariance.check_target_invariance(
        tgt, (copy_adapt, copy_trans), seed=3, n_chains=64, k_steps=10,
    )
    assert not res_copy.passed and not res_copy.invariance_ok, res_copy


def test_calibrated_funnel_threshold_controls_false_rejections():
    """Review 1 #2: calibrated cutoff avoids 5x over-rejection on rare funnel neck indicator."""
    funnel = shapes.NealsFunnel(dim=4, seed=11, rotated=False, v_sd=3.0)
    n_chains = 64
    alpha = 0.001
    cal_thresh = invariance.calibrated_omnibus_threshold(
        funnel, {"kind": "none"}, 1, True, [0], n_chains, alpha, n_null=4000,
    )
    naive_sidak = invariance._omnibus_threshold(len(funnel.exact_truth()), alpha)
    assert cal_thresh > naive_sidak

    # Evaluate false rejection rate on 2,000 fresh exact-draw batches
    rng = np.random.default_rng(98765)
    n_batches = 2000
    z_all = funnel._latent_exact_draws(n_batches * n_chains, rng).reshape(n_batches, n_chains, funnel.dim)
    funcs = funnel.latent_functionals(z_all)
    truth = funnel.exact_truth()
    max_z = np.zeros(n_batches, dtype=float)
    for name, (mu, sd) in truth.items():
        z_vec = np.abs(funcs[name].mean(axis=1) - mu) / (sd / math.sqrt(n_chains))
        max_z = np.maximum(max_z, z_vec)
    rej_rate = float(np.mean(max_z > cal_thresh))
    assert rej_rate <= 0.003, f"expected calibrated rate ~0.001, got {rej_rate:.4f}"


def test_adapt_cost_is_billed_and_step0_nudge_kernel_fails_mixing():
    """Review 2 P0#1 & P0#3: expensive adapt() lowers empirical efficiency; step-0-only movement fails mixing."""
    tgt = shapes.IllCondGaussian(3, seed=17, rotated=False, kappa=4.0)

    def cheap_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {"step": 0.9}, (x, None), [1.0], "none"

    def bloated_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        for _ in range(2000):
            oracle.log_density_gradient(x)
        return {"step": 0.9}, (x, None), [1.0], "none"

    def rwm_trans(tuning, chain, oracle, rng):
        x = chain.position
        lpx = oracle.log_density(x)
        cand = x + tuning["step"] * rng.standard_normal(x.size)
        lpc = oracle.log_density(cand)
        if math.isfinite(lpc) and math.log(rng.uniform()) < (lpc - lpx):
            return cand, None
        return x, None

    r_cheap = invariance.check_target_invariance(tgt, (cheap_adapt, rwm_trans), seed=5, n_chains=48, k_steps=14)
    r_bloat = invariance.check_target_invariance(tgt, (bloated_adapt, rwm_trans), seed=5, n_chains=48, k_steps=14)
    assert r_cheap.passed and r_bloat.passed
    assert r_bloat.adapt_cost > r_cheap.adapt_cost + 3000.0
    assert r_bloat.adapt_cost_amortized > r_cheap.adapt_cost_amortized + 80.0
    assert r_bloat.empirical_efficiency < 0.25 * r_cheap.empirical_efficiency

    # Step-0 nudge then freeze: moves slightly only if aux==0, then freezes (aux stays 1) -> fails late-step mixing
    def nudge_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {}, Chain(x, None), [1.0], "none"

    def stuck_trans(tuning, chain, oracle, rng):
        return chain.position, None

    r_stuck = invariance.check_target_invariance(tgt, (nudge_adapt, stuck_trans), seed=5, n_chains=32, k_steps=12)
    assert not r_stuck.passed and not r_stuck.mixing_ok


def test_calibrate_mdb_detects_known_bad_kernels():
    """Review 2 P0#3: graded MDB calibration detects ULA, (1-eps)-MALA, and uncorrected HMC."""
    tgt = shapes.IllCondGaussian(3, seed=9, rotated=False, kappa=9.0)
    rows = invariance.calibrate_mdb(
        tgt, n_chains=1024, k_steps=20, alpha=0.001, seed=3, ula_steps=(0.9,), mala_discounts=(0.5,),
    )  # 1,024 chains: at 220 the ULA and the missing Jacobian are found on some seeds only
    by = {r["kernel"]: r for r in rows}
    assert by["ula_h=0.9"]["detected"], by["ula_h=0.9"]
    assert by["mala_discount=0.5"]["detected"], by["mala_discount=0.5"]
    assert by["hmc_missing_jacobian"]["detected"], by["hmc_missing_jacobian"]


def test_ess_gain_counts_only_what_the_chains_added():
    rng = np.random.default_rng(3)
    starts = rng.standard_normal((2000, 1))
    assert invariance.ess_gain(np.repeat(starts, 16, axis=1)) == 0.0     # frozen: nothing gained
    assert 14.0 < invariance.ess_gain(rng.standard_normal((2000, 16))) < 16.0   # independent: k - 1

    def ar1(rho: float) -> np.ndarray:
        x, out = starts[:, 0].copy(), []
        for _ in range(16):
            x = rho * x + math.sqrt(1.0 - rho * rho) * rng.standard_normal(x.size)
            out.append(x)
        return np.stack(out, axis=1)

    slow, fast = invariance.ess_gain(ar1(0.99)), invariance.ess_gain(ar1(0.5))
    assert 0.0 < slow < 0.1 < 4.0 < fast < 6.0
    assert invariance.ess_gain(np.full((8, 16), math.nan)) == 0.0
    # Errors that cancel exactly are credited as k independent draws, not without bound.
    assert invariance.ess_gain(np.tile([-0.5, 0.5], (48, 8))) == 16.0


def test_a_cheap_kernel_that_barely_moves_does_not_outscore_one_that_mixes():
    """The efficiency used to be Var / MSE of chains from fixed dispersed starts. A chain that
    stayed at its start kept an ESS near 0.14 on the banana, so the cheapest kernel won."""
    tgt = shapes.Banana(4, seed=3, rotated=True)

    def adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {}, (x, None), [1.0], "none"

    def crawl(tuning, chain, oracle, rng):   # random walk with a tiny step: 2 density calls
        x = chain.position
        y = x + 0.02 * rng.standard_normal(x.size)
        if math.log(rng.uniform()) < oracle.log_density(y) - oracle.log_density(x):
            return y, None
        return x, None

    def hmc(tuning, chain, oracle, rng):     # 12 leapfrog steps: 13 gradient calls
        x = chain.position
        lp, g = oracle.log_density_gradient(x)
        p = rng.standard_normal(x.size)
        h0, y, eps = lp - 0.5 * float(p @ p), x.copy(), 0.25
        for _ in range(12):
            p = p + 0.5 * eps * g
            y = y + eps * p
            lpy, g = oracle.log_density_gradient(y)
            if not math.isfinite(lpy):
                return x, None
            p = p + 0.5 * eps * g
        if math.log(rng.uniform()) < lpy - 0.5 * float(p @ p) - h0:
            return y, None
        return x, None

    kw = dict(seed=5, n_chains=48, k_steps=16)
    slow = invariance.check_target_invariance(tgt, (adapt, crawl), **kw)
    good = invariance.check_target_invariance(tgt, (adapt, hmc), **kw)
    assert slow.passed and good.passed, (slow.reason, good.reason)
    assert slow.cost_per_chain < 0.1 * good.cost_per_chain
    assert slow.ess_gain < 0.01 < 1.0 < good.ess_gain
    assert good.empirical_efficiency > 10.0 * slow.empirical_efficiency


@pytest.mark.parametrize("hot", [1.0, math.nextafter(1.0, 0.0)])
def test_reordering_frozen_walkers_gains_nothing(hot):
    """Shuffling an ensemble moves every walker and calls the oracle only once, but adds no draw.
    The same holds when the other walkers are declared a hair hotter than the cold one."""
    tgt = shapes.IllCondGaussian(3, seed=5, rotated=False, kappa=4.0)

    def adapt(oracle, budget, rng):
        pos = np.zeros((4, oracle.dim))
        oracle.log_density(pos[0])
        return {}, Chain(pos, None), [1.0, hot, hot, hot], "none"

    def shuffle(tuning, chain, oracle, rng):
        return Chain(chain.position[rng.permutation(4)], None)

    res = invariance.check_target_invariance(tgt, (adapt, shuffle), seed=3, n_chains=48, k_steps=12)
    assert res.invariance_ok and res.mean_movement_sd > 0.1, res
    assert res.ess_gain == 0.0 and res.empirical_efficiency == 0.0
    assert not res.mixing_ok and not res.passed and "never changed" in res.reason


def test_a_kernel_that_is_stationary_only_every_second_step_fails_invariance():
    """x -> 4 - x -> x returns to its exact start after every even number of steps. Efficiency
    scores every step, so the stationarity tests also read each chain after an odd earlier step."""
    def adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {}, (x, None), [1.0], "none"

    def two_cycle(tuning, chain, oracle, rng):
        y = 4.0 - chain.position
        oracle.log_density(y)
        return y, None

    for tgt in (shapes.IllCondGaussian(4, seed=11, rotated=True, kappa=10.0), shapes.Banana(4, seed=3, rotated=True)):
        res = invariance.check_target_invariance(tgt, (adapt, two_cycle), seed=7, n_chains=48, k_steps=16)
        assert not res.invariance_ok and "after an odd earlier step" in res.reason, res

    # A slow cycle: a sixteenth of a turn per step about a point one SD from the mean. It is two
    # SDs off target at step 8, nearly home at step 15 and home at step 16.
    disc = shapes.IllCondGaussian(2, seed=11, rotated=True, kappa=1.0)
    centre = disc.from_latent(np.array([1.0, 0.0]))
    cos, sin = math.cos(math.pi / 8.0), math.sin(math.pi / 8.0)

    def slow_cycle(tuning, chain, oracle, rng):
        d = chain.position - centre
        y = centre + np.array([cos * d[0] - sin * d[1], sin * d[0] + cos * d[1]])
        oracle.log_density(y)
        return y, None

    res = invariance.check_target_invariance(disc, (adapt, slow_cycle), seed=7, n_chains=48, k_steps=16)
    assert not res.invariance_ok and not res.passed, res


def test_a_slow_random_walk_on_student_t_scores_low_but_is_not_called_stuck():
    tgt = shapes.StudentT(6, seed=5, rotated=False, nu=1.5)

    def adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim)
        oracle.log_density(x)
        return {}, (x, None), [1.0], "none"

    def crawl(tuning, chain, oracle, rng):
        x = chain.position
        y = x + 0.002 * rng.standard_normal(x.size)
        if math.log(rng.uniform()) < oracle.log_density(y) - oracle.log_density(x):
            return y, None
        return x, None

    res = invariance.check_target_invariance(tgt, (adapt, crawl), seed=3, n_chains=48, k_steps=16)
    assert res.passed and 0.0 < res.ess_gain < 1e-3, res


def _rwm_adapt(oracle, budget, rng):
    x = np.zeros(oracle.dim)
    oracle.log_density(x)
    return {"step": 0.9}, (x, None), [1.0], "none"


def _rwm(tuning, chain, oracle, rng):
    x = chain.position
    cand = x + tuning["step"] * rng.standard_normal(x.size)
    if math.log(rng.uniform()) < oracle.log_density(cand) - oracle.log_density(x):
        return cand, None
    return x, None


def test_the_dispersed_phase_has_its_own_length_and_does_not_touch_the_efficiency():
    """Phase B runs `dispersed_steps` transitions per chain (default: `k_steps`). Efficiency and
    its cost come from the exact-start chains alone, so they do not depend on that length."""
    tgt = shapes.IllCondGaussian(3, seed=17, rotated=False, kappa=4.0)
    calls = []

    def counted(tuning, chain, oracle, rng):
        calls.append(1)
        return _rwm(tuning, chain, oracle, rng)

    kw = {"seed": 5, "n_chains": 48, "k_steps": 20, "n_dispersed": 24}
    same = invariance.check_target_invariance(tgt, (_rwm_adapt, counted), **kw)
    assert len(calls) == 48 * 20 + 24 * 20
    calls.clear()
    short = invariance.check_target_invariance(tgt, (_rwm_adapt, counted), dispersed_steps=6, **kw)
    assert len(calls) == 48 * 20 + 24 * 6
    assert same.passed and short.passed, (same.reason, short.reason)
    assert (short.ess_gain, short.cost_per_chain, short.short_horizon_eff, short.long_horizon_eff, short.max_z) == (
        same.ess_gain, same.cost_per_chain, same.short_horizon_eff, same.long_horizon_eff, same.max_z)
    assert short.transition_cost < same.transition_cost and short.mean_movement_sd > 0.0


def test_the_earlier_read_is_spread_over_all_odd_steps():
    """Chain c is read after the odd step at position floor((c + u_c) * m / n_chains) of the m
    odd steps, u_c random. Reading the odd steps in turn (c mod m) never got past step
    2 * n_chains - 1, and reading the middle of each stratum saw only 3 of the 8 odd phases of a
    16-step cycle, so a kernel off target at the other phases passed."""
    for seed in range(20):
        steps = invariance.early_read_steps(48, 256, np.random.default_rng([seed, 997]))
        assert len(steps) == 48 and steps == sorted(steps)
        assert all(s % 2 == 0 and 0 <= s < 255 for s in steps)  # 0-based: an odd number of steps done
        # Each chain stays in its own stratum of the 128 odd steps, so the cover is even.
        assert all(int(c * 128 / 48) <= s // 2 <= int((c + 1) * 128 / 48) for c, s in enumerate(steps))
        assert steps[0] <= 4 and steps[-1] >= 250
        # Every phase of a 16-step cycle is read, and of a 32-step cycle nearly all.
        assert {s % 16 for s in steps} == set(range(0, 16, 2)), seed
        assert len({s % 32 for s in steps}) >= 12, seed
    assert invariance.early_read_steps(48, 256, np.random.default_rng(1)) != invariance.early_read_steps(
        48, 256, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    # A short chain: every odd step is read by the same number of chains.
    short = invariance.early_read_steps(48, 16, rng)
    assert sorted(set(short)) == list(range(0, 15, 2)) and all(short.count(s) == 6 for s in set(short))
    # More chains than odd steps, and chains too short to have an earlier odd step.
    assert sorted(set(invariance.early_read_steps(192, 16, rng))) == list(range(0, 15, 2))
    assert invariance.early_read_steps(48, 2, rng) == [0] * 48 and invariance.early_read_steps(48, 1, rng) == []


def test_a_kernel_that_is_off_target_only_late_in_a_long_chain_fails_invariance():
    """A valid random walk whose output is shifted off the target from step 129 to step 255 of a
    256-step chain and is home again at step 256. The read after the last step sees nothing, so
    the earlier read must reach the late steps."""
    tgt = shapes.IllCondGaussian(3, seed=17, rotated=False, kappa=4.0)
    n_chains, k_steps = 48, 256
    shift, n = 5.0, [0]

    def away(s: int) -> bool:  # the output of 0-based step s is shifted
        return 128 <= s <= 254

    def late_shift(tuning, chain, oracle, rng):
        s = n[0] % k_steps if n[0] < n_chains * k_steps else -1  # -1: a dispersed-start chain
        n[0] += 1
        x = chain.position - (shift if s > 0 and away(s - 1) else 0.0)
        y, _ = _rwm(tuning, Chain(x, None), oracle, rng)
        y = y + (shift if away(s) else 0.0)
        oracle.log_density(y)
        return y, None

    res = invariance.check_target_invariance(tgt, (_rwm_adapt, late_shift), seed=5, n_chains=n_chains,
                                             k_steps=k_steps, dispersed_steps=16)
    assert not res.invariance_ok and "after an odd earlier step" in res.reason, res


def test_each_phase_has_a_wall_limit_that_grows_with_its_transitions(monkeypatch):
    """The limits keep the allowance per transition of 300 s for 48 x 16 exact-start and 24 x 16
    dispersed transitions. The dispersed phase is timed from its own start, not from the start
    of the exact-start phase before it."""
    from harness import logdensity

    tgt = shapes.IllCondGaussian(3, seed=17, rotated=False, kappa=4.0)
    clock = {"t": 0.0, "dt": 0.0}
    monkeypatch.setattr(logdensity, "_now", lambda: clock["t"])

    def timed(tuning, chain, oracle, rng):
        clock["t"] += clock["dt"]
        return _rwm(tuning, chain, oracle, rng)

    def run(dt, **kw):
        clock.update(t=0.0, dt=dt)
        return invariance.check_target_invariance(tgt, (_rwm_adapt, timed), seed=5, n_chains=48, n_dispersed=24, **kw)

    # 48 x 64 transitions of 0.3 s take 922 s: over 300 s, inside the 1,200 s of four times the
    # transitions. The 24 x 16 dispersed transitions that follow take 115 s of their own 300 s.
    ok = run(0.3, k_steps=64, dispersed_steps=16)
    assert ok.passed, ok.reason
    # The same allowance per transition still binds: 0.5 s each is 1,536 s.
    slow = run(0.5, k_steps=64, dispersed_steps=16)
    assert not slow.passed and "more than 1200.0 s" in slow.reason, slow.reason
    # A dispersed phase past its own limit fails: 24 x 16 transitions of 0.9 s are 346 s, while
    # the 48 x 4 exact-start transitions before it are inside theirs.
    slow_b = run(0.9, k_steps=4, dispersed_steps=16)
    assert not slow_b.passed and "more than 300.0 s" in slow_b.reason, slow_b.reason
    # Short runs keep the 300 s they always had.
    assert not run(0.5, k_steps=16, dispersed_steps=16).passed
    assert run(0.3, k_steps=16, dispersed_steps=16).passed


def test_adaptation_draws_from_a_stream_of_its_own():
    """adapt() used to get a generator seeded like the one that draws the exact starts, so its
    first normals were the numbers the starts are made of. `adapt_seed` picks the stream, and a
    second call with the same `adapt_seed` on another `seed` repeats the adaptation."""
    tgt = shapes.IllCondGaussian(3, seed=17, rotated=False, kappa=4.0)
    seen = []

    def adapt(oracle, budget, rng):
        seen.append(rng.standard_normal(4))
        return _rwm_adapt(oracle, budget, rng)

    kw = {"n_chains": 24, "k_steps": 6, "n_dispersed": 24}
    first = invariance.check_target_invariance(tgt, (adapt, _rwm), seed=5, **kw)
    assert not np.array_equal(seen[0], np.random.default_rng(5).standard_normal(4))
    assert np.array_equal(seen[0], np.random.default_rng(invariance.stream_key(5, 101)).standard_normal(4))
    again = invariance.check_target_invariance(tgt, (adapt, _rwm), seed=9, adapt_seed=5, **kw)
    assert np.array_equal(seen[1], seen[0])
    assert again.max_z != first.max_z  # the same adaptation, new chains
    invariance.check_target_invariance(tgt, (adapt, _rwm), seed=9, **kw)
    assert np.array_equal(seen[2], np.random.default_rng(invariance.stream_key(9, 101)).standard_normal(4))


def test_null_replicates_are_drawn_in_chunks_of_bounded_size(monkeypatch):
    """The threshold calibration draws 4,000 null replicates. In one piece, 192 chains of a
    20-walker sampler in 20 dimensions need 2.3 GiB per array, more than a benchmark verifier
    has. The draws come in chunks, and the threshold is still a calibrated one."""
    tgt = shapes.IllCondGaussian(6, seed=3, rotated=True, kappa=10.0)
    spec = {"kind": "normal"}
    asked = []
    real = invariance._sample_aux_batch

    def spy(aux_spec, n_batches, n_chains, walkers, dim, is_1d, rng):
        asked.append(n_batches * n_chains * walkers * dim)
        return real(aux_spec, n_batches, n_chains, walkers, dim, is_1d, rng)

    monkeypatch.setattr(invariance, "_sample_aux_batch", spy)
    monkeypatch.setattr(invariance, "NULL_CHUNK_ELEMENTS", 50_000)
    invariance._CALIBRATION_CACHE.clear()
    chunked = invariance.calibrated_omnibus_threshold(tgt, spec, 4, False, [0], 192, 0.005, n_null=400)
    assert len(asked) > 1 and max(asked) <= 50_000 and sum(asked) == 400 * 192 * 4 * 6
    monkeypatch.setattr(invariance, "NULL_CHUNK_ELEMENTS", 10**9)
    invariance._CALIBRATION_CACHE.clear()
    whole = invariance.calibrated_omnibus_threshold(tgt, spec, 4, False, [0], 192, 0.005, n_null=400)
    invariance._CALIBRATION_CACHE.clear()
    # Other random numbers, the same law: both are thresholds of the same test.
    assert 2.5 < chunked < 5.0 and abs(chunked - whole) < 0.5


def test_a_phase_past_its_wall_limit_fails_even_without_an_oracle_call(monkeypatch):
    """A Counter looks at the clock only when the sampler calls the oracle. A transition that
    ends past the limit, or that never calls the oracle, is caught after the transition."""
    from harness import logdensity

    tgt = shapes.IllCondGaussian(3, seed=1, rotated=False, kappa=2.0)
    clock = [0.0]
    monkeypatch.setattr(logdensity, "_now", lambda: clock[0])
    counter = logdensity.Counter(tgt, max_evaluations=10, max_seconds=300.0)
    clock[0] = 300.0
    invariance._within_limits(counter)  # at the limit: fine
    clock[0] = 300.1
    with pytest.raises(logdensity.BudgetExceeded, match="more than 300.0 s"):
        invariance._within_limits(counter)
    assert counter.exceeded  # and the sampler cannot go on with this counter


def test_submission_code_gets_streams_that_do_not_name_the_seed_chain_or_step():
    """A numpy Generator shows the entropy it was seeded with. Seeded with [seed, phase, chain,
    step], it told a submission the evaluation seed and where it was in which chain, and with
    those the step at which each chain is read. The streams are keyed by a hash instead."""
    seen = []

    def adapt(oracle, budget, rng):
        seen.append(rng.bit_generator.seed_seq.entropy)
        return {}, (np.zeros(oracle.dim), None), [1.0], "none"

    def transition(tuning, chain, oracle, rng):
        seen.append(rng.bit_generator.seed_seq.entropy)
        x = chain.position
        y = x + 0.5 * rng.standard_normal(x.size)
        return (y if math.log(rng.uniform()) < oracle.log_density(y) - oracle.log_density(x) else x), None

    tgt = shapes.IllCondGaussian(3, seed=2, rotated=False, kappa=2.0)
    invariance.check_target_invariance(tgt, (adapt, transition), seed=4321, n_chains=4, k_steps=4,
                                       adapt_draws=5, check_ranks=False)
    assert len(seen) == 1 + 4 * 4 + 24 * 4 and len({tuple(e) for e in seen}) == len(seen)
    for entropy in seen:
        assert len(entropy) == 4 and all(0 <= w < 2**32 for w in entropy)
        assert 4321 not in entropy and set(entropy).isdisjoint({10, 20, 101})
    # The same parts give the same stream, and both execution paths build it from `stream_key`.
    assert invariance.stream_key(4321, 10, 0, 0) == invariance.stream_key(4321, 10, 0, 0) == list(seen[1])
    assert invariance.stream_key(4321, 10, 0, 1) != invariance.stream_key(4321, 10, 1, 0)


def test_null_chunks_are_sized_from_the_aux_state_as_declared(monkeypatch):
    """A unit-sphere aux state may be wider than the target, and a product has several parts."""
    assert invariance._aux_width({"kind": "none"}, 20, 6, False) == 0
    assert invariance._aux_width({"kind": "normal"}, 20, 6, False) == 120
    assert invariance._aux_width({"kind": "normal"}, 20, 6, True) == 6
    assert invariance._aux_width({"kind": "unit_sphere", "dim": 4096}, 20, 6, False) == 20 * 4096
    assert invariance._aux_width({"kind": "product", "parts": [{"kind": "normal"}, {"kind": "uniform_discrete", "k": 5}]},
                                 2, 6, False) == 12 + 5
    tgt = shapes.IllCondGaussian(6, seed=3, rotated=True, kappa=10.0)
    sizes = []
    real = invariance._sample_aux_batch

    def spy(aux_spec, n_batches, n_chains, walkers, dim, is_1d, rng):
        out = real(aux_spec, n_batches, n_chains, walkers, dim, is_1d, rng)
        sizes.append(out.size)
        return out

    monkeypatch.setattr(invariance, "_sample_aux_batch", spy)
    monkeypatch.setattr(invariance, "NULL_CHUNK_ELEMENTS", 200_000)
    invariance._CALIBRATION_CACHE.clear()
    invariance.calibrated_omnibus_threshold(tgt, {"kind": "unit_sphere", "dim": 512}, 2, False, [0], 48, 0.005, n_null=40)
    invariance._CALIBRATION_CACHE.clear()
    assert max(sizes) <= 200_000 and len(sizes) > 1


# ---------------------------------------------------------------------------
# Exact tempered draws: pi^beta for every family the C2 gate uses
# ---------------------------------------------------------------------------

def _stein_check(tgt, beta, n=100_000, seed=0):
    """Stein's identity for p proportional to pi^beta, with h(x) = x - c:
    E_p[beta * grad log pi(x) . (x - c)] = -dim. It uses only the target's own log_density_gradient,
    in observed coordinates, so it checks the draws against beta * log_density directly."""
    x = tgt.exact_tempered_draws(n, beta, np.random.default_rng(seed))
    c = x.mean(axis=0)
    g = np.array([tgt.log_density_gradient(xi)[1] for xi in x])
    stat = beta * np.sum(g * (x - c), axis=1)
    se = stat.std() / np.sqrt(n)
    assert abs(stat.mean() + tgt.dim) < 5.0 * se + 1e-3 * tgt.dim, (tgt.family, beta, stat.mean(), se)


@pytest.mark.parametrize("tgt,beta", [
    (shapes.Banana(4, seed=3, rotated=True), 0.3),
    (shapes.Banana(2, seed=4), 0.7),
    (shapes.NealsFunnel(4, seed=5), 0.7),
    (shapes.NealsFunnel(6, seed=6), 0.9),
    (shapes.StudentT(4, seed=7, rotated=True, nu=3.0), 0.5),
    (shapes.StudentT(3, seed=8, nu=1.5), 0.6),
    (shapes.GaussianMixture(3, seed=9, rotated=True, separation=3.0), 0.4),
    (shapes.IllCondGaussian(4, seed=10, rotated=True, kappa=100.0), 0.3),
])
def test_tempered_draws_satisfy_steins_identity_for_beta_log_density(tgt, beta):
    _stein_check(tgt, beta, n=4_000)


def test_tempered_banana_and_funnel_moments_match_their_closed_forms():
    b = shapes.Banana(3, seed=1)
    beta = 0.4
    z = b.to_latent(b.exact_tempered_draws(200_000, beta, np.random.default_rng(1)))
    assert abs(np.mean(z[:, 0] ** 2) / (b.s0 ** 2 / beta) - 1.0) < 0.02
    assert abs(np.mean(z[:, 1]) - b.b * (b.s0 ** 2 / beta - b.s0 ** 2)) < 0.05
    r1 = (z[:, 1] - b.b * (z[:, 0] ** 2 - b.s0 ** 2)) / b.s1
    assert abs(np.var(r1) * beta - 1.0) < 0.02 and abs(np.var(z[:, 2]) * beta - 1.0) < 0.02

    f = shapes.NealsFunnel(6, seed=2)
    mu, sd = f.tempered_v_law(0.8)
    assert mu == pytest.approx(0.2 * 5 * 9.0 / 1.6) and sd == pytest.approx(3.0 / np.sqrt(0.8))
    z = f.to_latent(f.exact_tempered_draws(200_000, 0.8, np.random.default_rng(2)))
    assert abs(z[:, 0].mean() - mu) < 0.05 and abs(z[:, 0].std() / sd - 1.0) < 0.02
    u = z[:, 1:] * np.exp(-0.5 * z[:, :1])
    assert abs(np.mean(u ** 2) * 0.8 - 1.0) < 0.02


def test_tempered_funnel_v_marginal_matches_quadrature_of_beta_log_density():
    """d = 2: integrate exp(beta * log pi(v, x)) over x numerically, against the sampler."""
    from scipy.integrate import quad

    f = shapes.NealsFunnel(2, seed=1)
    beta = 0.5

    def pv(v):
        w = 12.0 * np.exp(0.5 * v) / np.sqrt(beta)  # x | v has sd exp(v/2) / sqrt(beta)
        return quad(lambda x: np.exp(beta * f._latent_log_density_grad(np.array([v, x]))[0]), -w, w)[0]

    grid = np.linspace(-15.0, 25.0, 161)
    dens = np.array([pv(v) for v in grid])
    dens /= np.trapezoid(dens, grid)
    mean_q = np.trapezoid(grid * dens, grid)
    z = f.to_latent(f.exact_tempered_draws(100_000, beta, np.random.default_rng(3)))
    assert abs(z[:, 0].mean() - mean_q) < 0.06 and mean_q == pytest.approx(f.tempered_v_law(beta)[0], abs=0.02)


def test_tempered_funnel_respects_the_density_cutoff():
    """|v| > 40 has log density -inf, so pi^beta is truncated there; small beta piles mass at v = 40."""
    f = shapes.NealsFunnel(6, seed=3)
    x = f.exact_tempered_draws(500, 0.05, np.random.default_rng(4))
    z = f.to_latent(x)
    assert np.all(np.abs(z[:, 0]) <= 40.0 + 1e-6) and z[:, 0].min() > 30.0
    assert all(np.isfinite(f.log_density(xi)) for xi in x[:50])


def test_tempered_student_t_is_exact_where_proper_and_refused_where_improper():
    from scipy.integrate import quad

    t = shapes.StudentT(2, seed=1, nu=3.0)
    for beta in (0.5, 0.8):
        pdf = lambda u: np.exp(beta * t._latent_log_density_grad(np.array([u, 0.0]))[0])  # noqa: E731
        p = quad(pdf, -np.inf, -1.0)[0] / quad(pdf, -np.inf, np.inf)[0]
        z = t.to_latent(t.exact_tempered_draws(200_000, beta, np.random.default_rng(5)))
        assert abs(np.mean(z[:, 0] < -1.0) - p) < 0.004
    # pi^beta of t_3 coordinates is integrable iff beta (nu + 1) > 1, i.e. beta > 1/4
    assert not t.tempered_proper(0.25) and t.tempered_proper(0.2501)
    assert shapes.student_t_tempered_proper(0.5, 1.5) and not shapes.student_t_tempered_proper(0.4, 1.5)
    for beta in (0.25, 0.1):
        with pytest.raises(shapes.ImproperTemperedTarget):
            t.exact_tempered_draws(10, beta, np.random.default_rng(0))
    # light-tailed families are proper at every beta
    for tgt in (shapes.Banana(3, 1), shapes.NealsFunnel(3, 1), shapes.IllCondGaussian(3, 1),
                shapes.GaussianMixture(3, 1)):
        assert tgt.tempered_proper(1e-3)
        assert np.all(np.isfinite(tgt.exact_tempered_draws(20, 0.05, np.random.default_rng(1))))


def test_gate_refuses_an_improper_ladder_instead_of_running_it():
    t = shapes.StudentT(3, seed=1, nu=3.0)

    def adapt(oracle, budget, rng):
        x0 = np.zeros(3)
        return {}, (np.stack([x0, x0]), None), [1.0, 0.2], "none"

    def trans(tuning, chain, oracle, rng):
        return chain.position, None

    with pytest.raises(shapes.ImproperTemperedTarget):
        invariance.check_target_invariance(t, (adapt, trans), n_chains=8, k_steps=2)
