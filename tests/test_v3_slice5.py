"""Tests for apin v3 Slice 5: SciML ODE/PDE Frontier Suite & Access.MULTIFIDELITY.

Fast default tests run on pure NumPy/SciPy FP64 (zero JAX/diffrax requirement).
Optional JAX+Diffrax FP64 tests skip cleanly when `jax`/`diffrax` are absent and run
live under `uv run --with jax --with diffrax pytest tests/test_v3_slice5.py -v`.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from apin_eval import (
    Access,
    Darcy1DNestedTarget,
    Darcy2DMultiFidelityTarget,
    MeteredMultiFidelityOracle,
    RobertsonMultiFidelityTarget,
    StiffFHNNeuronTarget,
    StiffRobertsonTarget,
    TaskContract,
    build_sciml_frontier_suite,
    check_sciml_jax_scipy_parity,
    demonstrate_straggler_survivorship_bias,
    make_jax_sciml_target,
    run_euclidean_hmc_fine,
    run_multifidelity_delayed_acceptance,
    run_pcn_function_space,
)
from harness.cli_ops.v3_ops import validate_v3_run_payload

HAS_JAX_DIFFRAX = (
    importlib.util.find_spec("jax") is not None
    and importlib.util.find_spec("diffrax") is not None
)


# ---------------------------------------------------------------------------
# 1. Access.MULTIFIDELITY Contract & MeteredMultiFidelityOracle
# ---------------------------------------------------------------------------


def test_access_multifidelity_contract_and_payload_validation() -> None:
    assert Access.MULTIFIDELITY == "multifidelity"
    contract = TaskContract(output="distribution", access=Access.MULTIFIDELITY)
    assert contract.access == "multifidelity"
    assert contract.leaderboard_view == "posterior"
    assert contract.earns_joint_score is True

    payload = {
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": Access.MULTIFIDELITY.value,
        "workload": "single",
        "hardware_profile": "cpu-1",
        "suite": "sciml_frontier",
        "method": "multifidelity_delayed_acceptance",
        "method_summary": "Two-stage delayed-acceptance MCMC using a coarse-mesh PDE surrogate to screen fine-mesh proposals.",
        "s_standard": 0.85,
        "primary_score": 0.85,
    }
    assert validate_v3_run_payload(payload) == []


def test_metered_multifidelity_oracle_tracks_real_wall_time_and_counts() -> None:
    target = RobertsonMultiFidelityTarget()
    oracle = target.make_oracle()
    assert isinstance(oracle, MeteredMultiFidelityOracle)
    assert oracle.n_levels == 3

    th = np.zeros(4, dtype=np.float64)
    lp0 = oracle.log_density(th, level=0)
    lp2 = oracle.log_density(th, level=-1)
    assert np.isfinite(lp0) and np.isfinite(lp2)

    lp2_g, grad2 = oracle.log_density_gradient(th, level=2)
    assert np.isfinite(lp2_g)
    assert grad2.shape == (4,) and np.all(np.isfinite(grad2))

    counts = oracle.oracle_counts()
    assert counts["l0_density"] == 1
    assert counts["l1_density"] == 0
    assert counts["l2_density"] == 1
    assert counts["l2_grad"] == 1
    assert oracle.fine_calls == 2

    wall_by_level = oracle.wall_seconds_by_level()
    assert wall_by_level[0] > 0.0
    assert wall_by_level[2] > 0.0
    assert oracle.total_wall_seconds == pytest.approx(sum(wall_by_level.values()))


# ---------------------------------------------------------------------------
# 2. All 5 SciML Targets (Pure NumPy/SciPy FP64)
# ---------------------------------------------------------------------------


def test_build_sciml_frontier_suite_and_stiff_odes() -> None:
    suite = build_sciml_frontier_suite()
    expected_keys = {
        "stiff_robertson",
        "stiff_fhn_neuron",
        "darcy_1d_nested_32",
        "darcy_1d_nested_128",
        "darcy_1d_nested_512",
        "darcy_2d_mf",
        "robertson_mf",
    }
    assert expected_keys.issubset(suite.keys())

    rob: StiffRobertsonTarget = suite["stiff_robertson"]
    lp_r, steps_r = rob.log_prob_and_steps(np.zeros(4))
    assert np.isfinite(lp_r) and steps_r > 20
    # Extreme out-of-bounds fails cleanly with -inf and zero finite grad
    lp_oob, g_oob = rob.log_density_gradient(np.full(4, 100.0))
    assert lp_oob == float("-inf")
    assert np.all(g_oob == 0.0)

    fhn: StiffFHNNeuronTarget = suite["stiff_fhn_neuron"]
    lp_f, steps_f = fhn.log_prob_and_steps(np.zeros(5))
    assert np.isfinite(lp_f) and steps_f > 50

    # Step caps must terminate SciPy integration at the configured limit (S6)
    lp_cap_r, st_cap_r = rob.log_prob_and_steps(np.zeros(4), max_steps=2)
    assert lp_cap_r == float("-inf") and st_cap_r <= 2
    lp_cap_f, st_cap_f = fhn.log_prob_and_steps(np.zeros(5), max_steps=2)
    assert lp_cap_f == float("-inf") and st_cap_f <= 2
    d2_cap = Darcy2DMultiFidelityTarget(max_steps=2)
    lp_cap_d2, st_cap_d2 = d2_cap.log_prob_and_steps(d2_cap.theta_true, level=2)
    assert lp_cap_d2 == float("-inf") and st_cap_d2 <= 2


def test_darcy_1d_nested_cross_resolution_consistency_and_adjoint_grad() -> None:
    d32 = Darcy1DNestedTarget(dim=32)
    d128 = Darcy1DNestedTarget(dim=128)
    d512 = Darcy1DNestedTarget(dim=512)

    # Identical shared observations and continuous truth across resolutions
    np.testing.assert_allclose(d32.y_obs, d128.y_obs)
    np.testing.assert_allclose(d128.y_obs, d512.y_obs)

    modes = d32.theta_true_modes
    u32 = d32.sensor_predictions(d32.embed_modes(modes))
    u128 = d128.sensor_predictions(d128.embed_modes(modes))
    u512 = d512.sensor_predictions(d512.embed_modes(modes))
    err_32 = float(np.linalg.norm(u32 - u512))
    err_128 = float(np.linalg.norm(u128 - u512))
    assert err_128 < err_32, f"Expected mesh convergence: {err_128} vs {err_32}"

    # Verify exact O(d) adjoint gradient against finite differences on d=32 and zero NaNs on d=512
    th32 = d32.probe_points()[1]
    lp32, g32 = d32.log_density_gradient(th32)
    assert np.isfinite(lp32) and np.all(np.isfinite(g32))
    eps = 1e-6
    for j in (0, 3, 10):
        dx = np.zeros(32)
        dx[j] = eps
        fd = (d32.log_density(th32 + dx) - d32.log_density(th32 - dx)) / (2.0 * eps)
        assert abs(g32[j] - fd) < 1e-5

    lp512, g512 = d512.log_density_gradient(d512.probe_points()[1])
    assert np.isfinite(lp512) and np.all(np.isfinite(g512))


def test_darcy_2d_mf_hierarchy_and_wall_time_ordering() -> None:
    target = Darcy2DMultiFidelityTarget()
    assert target.dim == 25
    assert target.level_labels == ("8x8", "16x16", "32x32")
    oracle = target.make_oracle()

    th = target.theta_true
    lps = [oracle.log_density(th, level=lvl) for lvl in range(3)]
    assert all(np.isfinite(v) for v in lps)
    # 32x32 fine level is genuinely slower than 8x8 coarse level
    walls = oracle.wall_seconds_by_level()
    assert walls[2] > walls[0]


# ---------------------------------------------------------------------------
# 3. Contrasting SciML Contenders & Straggler Survivorship Proof
# ---------------------------------------------------------------------------


def test_pcn_resolution_invariant_vs_euclidean_collapse_on_darcy_1d() -> None:
    d32 = Darcy1DNestedTarget(dim=32)
    d512 = Darcy1DNestedTarget(dim=512)

    euc_32 = run_euclidean_hmc_fine(
        d32, n_draws=60, n_warmup=20, step_size=0.35, n_leapfrog=0, init=d32.embed_modes(d32.theta_true_modes), seed=11
    )
    euc_512 = run_euclidean_hmc_fine(
        d512, n_draws=60, n_warmup=20, step_size=0.35, n_leapfrog=0, init=d512.embed_modes(d512.theta_true_modes), seed=12
    )
    pcn_32 = run_pcn_function_space(
        d32, n_draws=60, n_warmup=20, beta=0.18, init=d32.embed_modes(d32.theta_true_modes), seed=13
    )
    pcn_512 = run_pcn_function_space(
        d512, n_draws=60, n_warmup=20, beta=0.18, init=d512.embed_modes(d512.theta_true_modes), seed=14
    )

    # Euclidean RWM acceptance collapses dramatically from d=32 to d=512
    assert euc_32.method_id == "euclidean_rwm_fine"
    assert euc_512.accept_rate < euc_32.accept_rate
    assert euc_512.accept_rate < 0.05
    # Gradient-based Euclidean HMC (positive n_leapfrog) runs cleanly with exact adjoint grads
    hmc_32 = run_euclidean_hmc_fine(
        d32, n_draws=30, n_warmup=10, step_size=0.16, n_leapfrog=3, init=d32.embed_modes(d32.theta_true_modes), seed=15
    )
    assert hmc_32.method_id == "euclidean_hmc_fine"
    assert hmc_32.accept_rate > 0.30
    assert hmc_32.fine_calls >= 3 * (30 + 10)
    # pCN maintains healthy, resolution-invariant acceptance at d=512
    assert pcn_32.accept_rate > 0.20
    assert pcn_512.accept_rate > 0.20
    assert abs(pcn_512.accept_rate - pcn_32.accept_rate) < 0.25


def test_multifidelity_delayed_acceptance_cuts_fine_calls_and_wall_time() -> None:
    target = Darcy2DMultiFidelityTarget()
    oracle_fine = target.make_oracle()
    oracle_da = target.make_oracle()

    # Match proposal family (pCN) so delayed acceptance speedup is isolated (S11)
    res_fine = run_pcn_function_space(
        oracle_fine,
        n_draws=25,
        n_warmup=10,
        beta=0.22,
        fine_level=-1,
        init=target.theta_true,
        seed=21,
    )
    res_da = run_multifidelity_delayed_acceptance(
        oracle_da,
        n_draws=25,
        n_warmup=10,
        step_size=0.22,
        coarse_level=0,
        fine_level=-1,
        use_pcn_proposal=True,
        init=target.theta_true,
        seed=22,
    )

    assert res_da.fine_calls < res_fine.fine_calls
    assert res_da.coarse_calls > 0
    assert res_da.wall_seconds < res_fine.wall_seconds
    # Metered pCN attributes wall time to the actual fine level (2), not level 0 (S12)
    assert res_fine.wall_seconds_by_level[2] > 0.0
    assert res_fine.wall_seconds_by_level[0] == 0.0


def test_delayed_acceptance_preserves_reachability_and_telemetry_and_init_validation() -> None:
    """Coarse solver failure (-inf) must remain reachable from a coarse-valid start (S4, S12, S14)."""

    class _CoarseFailTarget:
        case_id = "synthetic_coarse_fail"
        dim = 1
        n_levels = 3
        level_labels = ("coarse", "mid", "fine")

        def log_density(self, theta: np.ndarray, level: int = -1) -> float:
            x = float(theta[0])
            if level == 0:
                if x > 0.5:
                    return float("-inf")
                return 100.0 - 0.5 * x * x
            return -0.5 * x * x

        def log_density_gradient(self, theta: np.ndarray, level: int = -1) -> tuple[float, np.ndarray]:
            x = float(theta[0])
            return self.log_density(theta, level=level), np.array([-x], dtype=np.float64)

    oracle = MeteredMultiFidelityOracle(_CoarseFailTarget())
    # Start in coarse-valid region (x=0.0, coarse lp=+100) and verify chain enters x > 0.5 (S4)
    res = run_multifidelity_delayed_acceptance(
        oracle,
        n_draws=120,
        n_warmup=20,
        step_size=0.8,
        coarse_level=0,
        fine_level=1,
        init=np.array([0.0], dtype=np.float64),
        seed=42,
    )
    assert np.all(np.isfinite(res.draws))
    assert float(np.max(res.draws[:, 0])) > 0.5
    # Telemetry reflects actual fine_level=1 (S12)
    assert res.fine_calls == res.oracle_counts["l1_density"]
    assert res.fine_calls > 0

    # Non-finite initial state rejected cleanly on both HMC and pCN (S14)
    rob = StiffRobertsonTarget()
    with pytest.raises(ValueError, match="non-finite|finite"):
        run_euclidean_hmc_fine(rob, n_draws=5, n_warmup=2, n_leapfrog=2, init=np.full(4, 100.0))
    d32 = Darcy1DNestedTarget(dim=32)
    with pytest.raises(ValueError, match="non-finite|finite"):
        run_pcn_function_space(d32, n_draws=5, n_warmup=2, init=np.full(32, np.inf))


def test_straggler_survivorship_bias_on_stiff_robertson() -> None:
    rob = StiffRobertsonTarget()
    report = demonstrate_straggler_survivorship_bias(
        rob, n_proposals=80, proposal_scale=0.20, drop_quantile=0.65, seed=31
    )
    assert report.n_finite >= 60
    assert report.n_dropped > 0
    assert report.max_steps > report.median_steps
    assert report.complete_ess > 3.0
    assert report.dropped_posterior_mass > 0.05
    assert report.l2_bias > 1e-3
    assert report.max_abs_bias > 1e-3

    # Fallback cutoff never drops samples tied at step_cutoff (S5)
    class _TieTarget:
        case_id = "tie_steps"
        dim = 1

    seq = iter([(0.0, 1), (0.0, 2), (0.0, 2), (0.0, 2), (0.0, 4)])
    tie_rep = demonstrate_straggler_survivorship_bias(
        _TieTarget(),
        n_proposals=5,
        proposal_scale=1.0,
        drop_quantile=0.05,
        eval_fn=lambda _th: next(seq),
        seed=1,
    )
    assert tie_rep.step_cutoff == 2
    assert tie_rep.n_dropped == 1


# ---------------------------------------------------------------------------
# 4. Optional Live JAX + Diffrax FP64 Tests (skipped if jax/diffrax absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_JAX_DIFFRAX, reason="optional jax/diffrax not installed")
def test_jax_diffrax_fp64_parity_and_safe_failure_gradients() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    assert jax.config.jax_enable_x64

    # Full parity across all 5 target families including all 3 darcy_1d_nested resolutions (S2)
    parity_points = check_sciml_jax_scipy_parity()
    assert len(parity_points) >= 11
    case_ids = {pt.case_id for pt in parity_points}
    assert {"darcy_1d_nested_32", "darcy_1d_nested_128", "darcy_1d_nested_512"}.issubset(case_ids)
    for pt in parity_points:
        assert pt.passed, f"Parity failed for {pt}"

    # Double-where + custom_vjp safe failure under jit & vmap -> -inf value, exact 0.0 grads, no NaNs
    rob = StiffRobertsonTarget()
    fail_bundle = make_jax_sciml_target(rob, max_steps_override=2)
    vg_vmap = jax.jit(jax.vmap(fail_bundle.value_and_grad))
    batch = jnp.stack(
        [
            jnp.zeros(4, dtype=jnp.float64),
            jnp.array([0.3, -0.2, 0.1, 0.0], dtype=jnp.float64),
            jnp.array([40.0, 40.0, 40.0, 0.0], dtype=jnp.float64),
        ]
    )
    vals, grads = vg_vmap(batch)
    assert bool(jnp.all(jnp.isneginf(vals)))
    assert bool(jnp.all(grads == 0.0))
    assert not bool(jnp.any(jnp.isnan(grads)))

    # Shared -inf probe must fail parity rather than ignoring NaN in max() (S13)
    bad_rob = StiffRobertsonTarget()
    bad_rob.probe_points = lambda: [np.zeros(4), np.array([0.1, 0.0, 0.0, 0.0]), np.full(4, 50.0)]  # type: ignore[method-assign]
    bad_parity = check_sciml_jax_scipy_parity((bad_rob,))
    assert len(bad_parity) == 1 and not bad_parity[0].passed

    # Darcy 1D exact adjoint vs JAX grad
    d1 = Darcy1DNestedTarget(dim=32)
    d1_bundle = make_jax_sciml_target(d1)
    th = d1.probe_points()[1]
    _, s_g = d1.log_density_gradient(th)
    _, j_g = jax.jit(d1_bundle.value_and_grad)(jnp.asarray(th, dtype=jnp.float64))
    assert float(np.max(np.abs(s_g - np.asarray(j_g)))) < 1e-10
