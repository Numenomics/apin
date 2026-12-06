"""Tests for apin v3 Slice 6: `optimum` and `pde_solution` arenas, contracts, CLI, and snapshot."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from apin_eval.contracts import Access, Output, TaskContract, WorkloadSpec
from apin_eval.optimum import (
    DEFAULT_OPTIMUM_RUNGS,
    OPTIMUM_CONTRACT,
    OptimumSubmission,
    build_optimum_panel,
    evaluate_optimum_submission,
    format_optimum_scorecard,
    make_certified_poly_box_4d,
    run_optimum_method,
    score_optimum_benchmark,
    solve_annealed_tunneling_opt,
    solve_interval_bnb_certified,
    solve_invalid_cert_control,
    solve_multistart_lbfgs,
    solve_single_start_lbfgs,
)
from apin_eval.pde_solution import (
    DEFAULT_PDE_RUNGS,
    PDE_CONTRACT,
    build_pde_panel,
    format_pde_scorecard,
    make_black_scholes_basket_20d,
    make_fokker_planck_ou_16d,
    make_hjb_lqg_12d,
    run_pde_method,
    score_pde_benchmark,
    solve_controlled_sde_pde,
    solve_low_rank_spectral_pde,
    solve_naive_mc_feynman_kac,
    solve_trivial_zero_pde,
)
from harness.cli_ops.v3_ops import validate_v3_run_payload

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Contracts & Flywheel payload validation
# ---------------------------------------------------------------------------

def test_slice6_contracts_and_views():
    assert Output.OPTIMUM == "optimum"
    assert Output.PDE_SOLUTION == "pde_solution"
    assert OPTIMUM_CONTRACT.leaderboard_view == "optimum"
    assert PDE_CONTRACT.leaderboard_view == "pde"
    assert TaskContract(output="optimum", access=Access.BLACKBOX, workload=WorkloadSpec.single()).leaderboard_view == "optimum"
    assert TaskContract(output="pde_solution", access=Access.WHITEBOX, workload=WorkloadSpec.single()).leaderboard_view == "pde"
    assert not OPTIMUM_CONTRACT.earns_joint_score
    assert not PDE_CONTRACT.earns_joint_score


def test_v3_publish_payload_validation_optimum_and_pde():
    opt_payload = {
        "arena": "optimum",
        "output_contract": "optimum",
        "access_contract": "blackbox",
        "workload": "single",
        "hardware_profile": "cpu-1",
        "suite": "nonconvex_certified",
        "method": "annealed_tunneling_opt",
        "method_summary": "Simulated annealing with mode-tunneling jumps and local L-BFGS polish.",
        "primary_score": 1.0,
        "s_exploratory": 1.0,
        "s_standard": 1.0,
        "s_precision": 1.0,
    }
    assert validate_v3_run_payload(opt_payload) == []

    pde_payload = {
        "arena": "pde",
        "output_contract": "pde_solution",
        "access_contract": "whitebox",
        "workload": "single",
        "hardware_profile": "cpu-1",
        "suite": "highd_forward",
        "method": "low_rank_spectral_pde",
        "method_summary": "Low-rank spectral collocation solver for separable high-D elliptic/parabolic PDEs.",
        "primary_score": 1.0,
        "s_standard": 1.0,
    }
    assert validate_v3_run_payload(pde_payload) == []

    # S6 regression: primary_score must match s_standard in [0, 1] for optimum and pde
    assert validate_v3_run_payload(dict(opt_payload, primary_score=1.5))
    assert validate_v3_run_payload(dict(pde_payload, s_standard=None))
    assert validate_v3_run_payload(dict(pde_payload, primary_score=0.5, s_standard=1.0))

    bad = dict(opt_payload, output_contract="pde_solution")
    errs = validate_v3_run_payload(bad)
    assert any("incompatible" in e for e in errs)


# ---------------------------------------------------------------------------
# 2. Optimum arena: analytical truth, gradients, referee rules, solvers
# ---------------------------------------------------------------------------

def test_optimum_cases_exact_truth_and_gradients():
    rng = np.random.default_rng(1234)
    eps = 1e-6
    for case in build_optimum_panel():
        assert np.all(case.x_star >= case.bounds_lo)
        assert np.all(case.x_star <= case.bounds_hi)
        f_at_star, g_at_star = case.value_grad(case.x_star)
        assert math.isclose(f_at_star, case.f_star, abs_tol=1e-11, rel_tol=1e-11)
        assert np.linalg.norm(g_at_star) < 1e-8

        # Finite-difference gradient verification at a random interior point
        x = rng.uniform(0.5 * case.bounds_lo, 0.5 * case.bounds_hi)
        _, g_analytic = case.value_grad(x)
        g_fd = np.zeros_like(x)
        for j in range(case.dim):
            xp = x.copy()
            xm = x.copy()
            xp[j] += eps
            xm[j] -= eps
            g_fd[j] = (case.evaluate_trusted(xp) - case.evaluate_trusted(xm)) / (2.0 * eps)
        np.testing.assert_allclose(g_analytic, g_fd, rtol=1e-5, atol=1e-5)


def test_certified_poly_box_interval_soundness():
    case = make_certified_poly_box_4d()
    assert case.interval_lower_bound is not None
    rng = np.random.default_rng(5151)
    # Full box must lower-bound f*
    root_lb = case.interval_lower_bound(case.bounds_lo, case.bounds_hi)
    assert root_lb <= case.f_star + 1e-12

    # Random sub-boxes must lower-bound every interior sample
    for _ in range(25):
        a = rng.uniform(case.bounds_lo, case.bounds_hi - 0.2)
        b = rng.uniform(a + 0.05, case.bounds_hi)
        lb = case.interval_lower_bound(a, b)
        pts = rng.uniform(a, b, size=(20, case.dim))
        vals = [case.evaluate_trusted(p) for p in pts]
        assert lb <= min(vals) + 1e-12


def test_optimum_referee_never_trusts_reported_f_and_enforces_bounds_and_cert():
    case = make_certified_poly_box_4d()
    bad_theta = np.zeros(case.dim)  # f(0) = 4.0 >> f* = -2.059

    # Forged reported_f == f_star must be ignored by referee
    forged = OptimumSubmission(
        case_id=case.case_id,
        method_id="forger",
        run_id=0,
        wall_seconds=0.001,
        theta_hat=bad_theta,
        reported_f=case.f_star,
    )
    ev = evaluate_optimum_submission(case, forged)
    assert ev.status == "ok"
    assert ev.optimality_gap > 5.0

    # Out-of-box theta_hat rejected — even 1 ULP outside declared endpoint (S4)
    oob_ulp = case.x_star.copy()
    oob_ulp[0] = float(np.nextafter(case.bounds_hi[0], np.inf))
    oob = OptimumSubmission(
        case_id=case.case_id,
        method_id="oob_solver",
        run_id=0,
        wall_seconds=0.001,
        theta_hat=oob_ulp,
    )
    ev_oob = evaluate_optimum_submission(case, oob)
    assert ev_oob.status == "invalid"
    assert not ev_oob.feasible

    # Unsound certificate rejected with ZERO slack — even 1 ULP above exact f* (S1)
    rastrigin = build_optimum_panel()[0]
    assert rastrigin.f_star == 0.0
    unsound_ulp = OptimumSubmission(
        case_id=rastrigin.case_id,
        method_id="bad_cert_ulp",
        run_id=0,
        wall_seconds=0.001,
        theta_hat=rastrigin.x_star.copy(),
        f_lb=float(np.nextafter(rastrigin.f_star, np.inf)),
    )
    ev_cert_ulp = evaluate_optimum_submission(rastrigin, unsound_ulp)
    assert ev_cert_ulp.status == "invalid"
    assert ev_cert_ulp.has_cert and not ev_cert_ulp.cert_valid

    # Quartic case cert cap also rejects 1 ULP above stored f*
    unsound_poly = OptimumSubmission(
        case_id=case.case_id,
        method_id="bad_cert_poly",
        run_id=0,
        wall_seconds=0.001,
        theta_hat=case.x_star.copy(),
        f_lb=float(np.nextafter(case.f_star, np.inf)),
    )
    ev_cert_poly = evaluate_optimum_submission(case, unsound_poly)
    assert ev_cert_poly.status == "invalid"
    assert ev_cert_poly.has_cert and not ev_cert_poly.cert_valid


def test_optimum_arena_end_to_end_separation_and_negative_control():
    cases = build_optimum_panel()
    methods = [
        ("single_start_lbfgs", solve_single_start_lbfgs),
        ("multistart_lbfgs", solve_multistart_lbfgs),
        ("annealed_tunneling_opt", solve_annealed_tunneling_opt),
        ("interval_bnb_certified", solve_interval_bnb_certified),
        ("invalid_cert_control", solve_invalid_cert_control),
    ]
    subs = []
    for m, fn in methods:
        for c in cases:
            subs.extend(run_optimum_method(c, m, fn, n_replicates=3, seed=202606))

    card = score_optimum_benchmark(cases, subs)
    md = format_optimum_scorecard(card)
    assert "Optimum S(b, r)" in md

    # Mandatory negative control MUST score 0.000 on every rung
    for r in DEFAULT_OPTIMUM_RUNGS:
        assert card.avg_s[("invalid_cert_control", r.name)] == 0.0
    assert card.total_cert_violations_by_method["invalid_cert_control"] == 3 * len(cases)

    # interval_bnb_certified MUST have zero violations and produce a valid duality gap on certified_poly_box_4d
    assert card.total_cert_violations_by_method["interval_bnb_certified"] == 0
    bnb_poly = next(
        s for s in card.case_summaries
        if s.method_id == "interval_bnb_certified" and s.case_id == "certified_poly_box_4d"
    )
    assert bnb_poly.cert_runs == 3
    assert bnb_poly.cert_violations == 0
    assert bnb_poly.median_duality_gap is not None and bnb_poly.median_duality_gap >= 0.0

    # annealed_tunneling_opt must strictly outperform single_start_lbfgs on Standard & Precision
    assert card.avg_s[("annealed_tunneling_opt", "Standard")] > card.avg_s[("single_start_lbfgs", "Standard")]
    assert card.avg_s[("annealed_tunneling_opt", "Precision")] > card.avg_s[("single_start_lbfgs", "Precision")]


# ---------------------------------------------------------------------------
# 3. PDE Solution arena: direct PDE residual verification & solver separation
# ---------------------------------------------------------------------------

def test_pde_exact_solutions_satisfy_pdes_and_boundaries():
    rng = np.random.default_rng(6060)
    h = 1e-4
    ht = 1e-5

    # 3a. 12D HJB: -d_t u - Delta u + ||grad u||^2 = 0
    hjb = make_hjb_lqg_12d()
    x = rng.uniform(hjb.domain_lo * 0.5, hjb.domain_hi * 0.5, size=(1, hjb.dim))
    t = np.array([0.22])
    u0 = float(hjb.exact_fn(x, t)[0])
    dt_u = float((hjb.exact_fn(x, t + ht)[0] - hjb.exact_fn(x, t - ht)[0]) / (2.0 * ht))
    grad_u = np.zeros(hjb.dim)
    lap_u = 0.0
    for i in range(hjb.dim):
        xp, xm = x.copy(), x.copy()
        xp[0, i] += h
        xm[0, i] -= h
        up = float(hjb.exact_fn(xp, t)[0])
        um = float(hjb.exact_fn(xm, t)[0])
        grad_u[i] = (up - um) / (2.0 * h)
        lap_u += (up - 2.0 * u0 + um) / (h * h)
    hjb_res = -dt_u - lap_u + float(np.dot(grad_u, grad_u))
    assert abs(hjb_res) < 1e-4
    np.testing.assert_allclose(hjb.exact_fn(x, np.array([hjb.t_horizon])), hjb.boundary_fn(x), atol=1e-12)

    # 3b. 16D Fokker-Planck log-density PDE
    fp = make_fokker_planck_ou_16d()
    x = rng.uniform(fp.domain_lo * 0.4, fp.domain_hi * 0.4, size=(1, fp.dim))
    t = np.array([0.3])
    u0 = float(fp.exact_fn(x, t)[0])
    dt_u = float((fp.exact_fn(x, t + ht)[0] - fp.exact_fn(x, t - ht)[0]) / (2.0 * ht))
    grad_u = np.zeros(fp.dim)
    hess_u = np.zeros((fp.dim, fp.dim))
    for i in range(fp.dim):
        xp, xm = x.copy(), x.copy()
        xp[0, i] += h
        xm[0, i] -= h
        up = float(fp.exact_fn(xp, t)[0])
        um = float(fp.exact_fn(xm, t)[0])
        grad_u[i] = (up - um) / (2.0 * h)
        hess_u[i, i] = (up - 2.0 * u0 + um) / (h * h)
        for j in range(i + 1, fp.dim):
            xpp, xpm, xmp, xmm = x.copy(), x.copy(), x.copy(), x.copy()
            xpp[0, i] += h; xpp[0, j] += h
            xpm[0, i] += h; xpm[0, j] -= h
            xmp[0, i] -= h; xmp[0, j] += h
            xmm[0, i] -= h; xmm[0, j] -= h
            hij = (
                float(fp.exact_fn(xpp, t)[0])
                - float(fp.exact_fn(xpm, t)[0])
                - float(fp.exact_fn(xmp, t)[0])
                + float(fp.exact_fn(xmm, t)[0])
            ) / (4.0 * h * h)
            hess_u[i, j] = hess_u[j, i] = hij
    a_mat = np.asarray(fp.pde_params["A"])
    sigma_mat = np.asarray(fp.pde_params["Sigma"])
    mu = np.asarray(fp.pde_params["mu"])
    rhs = (
        0.5 * float(np.trace(sigma_mat @ hess_u))
        + 0.5 * float(grad_u @ sigma_mat @ grad_u)
        + float(np.trace(a_mat))
        + float((a_mat @ (x[0] - mu)) @ grad_u)
    )
    assert abs(dt_u - rhs) < 1e-3
    np.testing.assert_allclose(fp.exact_fn(x, np.array([0.0])), fp.boundary_fn(x), atol=1e-12)

    # 3c. 20D Black-Scholes parabolic pricing PDE
    bs = make_black_scholes_basket_20d()
    x = rng.uniform(bs.domain_lo * 0.4, bs.domain_hi * 0.4, size=(1, bs.dim))
    t = np.array([0.2])
    u0 = float(bs.exact_fn(x, t)[0])
    dt_u = float((bs.exact_fn(x, t + ht)[0] - bs.exact_fn(x, t - ht)[0]) / (2.0 * ht))
    grad_u = np.zeros(bs.dim)
    hess_u = np.zeros((bs.dim, bs.dim))
    for i in range(bs.dim):
        xp, xm = x.copy(), x.copy()
        xp[0, i] += h
        xm[0, i] -= h
        up = float(bs.exact_fn(xp, t)[0])
        um = float(bs.exact_fn(xm, t)[0])
        grad_u[i] = (up - um) / (2.0 * h)
        hess_u[i, i] = (up - 2.0 * u0 + um) / (h * h)
        for j in range(i + 1, bs.dim):
            xpp, xpm, xmp, xmm = x.copy(), x.copy(), x.copy(), x.copy()
            xpp[0, i] += h; xpp[0, j] += h
            xpm[0, i] += h; xpm[0, j] -= h
            xmp[0, i] -= h; xmp[0, j] += h
            xmm[0, i] -= h; xmm[0, j] -= h
            hij = (
                float(bs.exact_fn(xpp, t)[0])
                - float(bs.exact_fn(xpm, t)[0])
                - float(bs.exact_fn(xmp, t)[0])
                + float(bs.exact_fn(xmm, t)[0])
            ) / (4.0 * h * h)
            hess_u[i, j] = hess_u[j, i] = hij
    r = float(bs.pde_params["r"])
    drift = np.asarray(bs.pde_params["drift"])
    cov = np.asarray(bs.pde_params["cov"])
    bs_res = dt_u + float(np.dot(drift, grad_u)) + 0.5 * float(np.trace(cov @ hess_u)) - r * u0
    assert abs(bs_res) < 1e-3
    np.testing.assert_allclose(bs.exact_fn(x, np.array([bs.t_horizon])), bs.boundary_fn(x), atol=1e-12)


def test_pde_arena_end_to_end_separation_and_negative_control():
    cases = build_pde_panel()
    methods = [
        ("naive_mc_feynman_kac", solve_naive_mc_feynman_kac),
        ("controlled_sde_pde", solve_controlled_sde_pde),
        ("low_rank_spectral_pde", solve_low_rank_spectral_pde),
        ("trivial_zero_pde", solve_trivial_zero_pde),
    ]
    subs = []
    for m, fn in methods:
        for c in cases:
            subs.extend(run_pde_method(c, m, fn, n_replicates=3, n_interior=32, n_boundary=12, seed=202660))

    card = score_pde_benchmark(cases, subs)
    md = format_pde_scorecard(card)
    assert "PDE Solution S(b, r)" in md

    # Mandatory negative control MUST score 0.000 on every rung
    for r in DEFAULT_PDE_RUNGS:
        assert card.avg_s[("trivial_zero_pde", r.name)] == 0.0

    # Variance-reduced controlled SDE & low-rank spectral solvers must beat naive MC on Standard & Precision
    assert card.avg_s[("controlled_sde_pde", "Standard")] > card.avg_s[("naive_mc_feynman_kac", "Standard")]
    assert card.avg_s[("low_rank_spectral_pde", "Precision")] > card.avg_s[("naive_mc_feynman_kac", "Precision")]


def test_pde_oracle_hides_exact_fn_and_rejects_empty_heldout_counts():
    from apin_eval.optimum import MeteredOptimumOracle
    from apin_eval.pde_solution import MeteredPDEOracle
    from harness import cli

    # S7: MeteredOptimumOracle holds no reference to OptimumCase / x_star / f_star
    opt_case = make_certified_poly_box_4d()
    opt_oracle = MeteredOptimumOracle(opt_case)
    assert not hasattr(opt_oracle, "_case")
    assert not hasattr(opt_oracle, "x_star")
    assert not hasattr(opt_oracle, "f_star")
    assert not opt_oracle.bounds_lo.flags.writeable
    assert not opt_oracle.bounds_hi.flags.writeable

    case = make_hjb_lqg_12d()
    oracle = MeteredPDEOracle(case)
    # S2: oracle holds no reference to PDECase or exact_fn
    assert not hasattr(oracle, "_case")
    assert not hasattr(oracle, "exact_fn")

    # S8: interior and boundary errors are scored independently (cannot dilute interior error with huge n_boundary)
    def bdry_only_cheater(o, _rng):
        def _eval(x_eval, t_eval):
            out = np.zeros(len(x_eval), dtype=np.float64)
            on_bdry = np.isclose(t_eval, o.boundary_time)
            if np.any(on_bdry):
                out[on_bdry] = o.boundary_value(x_eval[on_bdry])
            return out
        return _eval

    diluted_subs = run_pde_method(case, "bdry_only", bdry_only_cheater, n_replicates=1, n_interior=4, n_boundary=200)
    assert diluted_subs[0].bdry_rel_l2_err < 1e-12
    assert diluted_subs[0].rel_l2_err == pytest.approx(1.0, abs=1e-6)

    # S2: default verifier_seed=None draws independent held-out points across calls
    seen_coords: list[np.ndarray] = []

    def spy_solver(o, _rng):
        assert not hasattr(o, "_case")
        def _eval(x_eval, _t_eval):
            seen_coords.append(x_eval.copy())
            return np.zeros(len(x_eval), dtype=np.float64)
        return _eval

    run_pde_method(case, "spy", spy_solver, n_replicates=1, n_interior=8, n_boundary=4, seed=42)
    run_pde_method(case, "spy", spy_solver, n_replicates=1, n_interior=8, n_boundary=4, seed=42)
    assert len(seen_coords) == 2
    assert not np.allclose(seen_coords[0], seen_coords[1])

    # S3: empty held-out sets or non-positive replicates must raise ValueError
    with pytest.raises(ValueError):
        run_pde_method(case, "z", solve_trivial_zero_pde, n_replicates=1, n_interior=0, n_boundary=4)
    with pytest.raises(ValueError):
        run_pde_method(case, "z", solve_trivial_zero_pde, n_replicates=1, n_interior=4, n_boundary=0)
    with pytest.raises(ValueError):
        run_pde_method(case, "z", solve_trivial_zero_pde, n_replicates=0, n_interior=4, n_boundary=4)
    with pytest.raises(ValueError):
        run_optimum_method(make_certified_poly_box_4d(), "s", solve_single_start_lbfgs, n_replicates=0)

    # S3: CLI rejects invalid counts cleanly with exit code 2
    assert cli.main(["v3", "optimum", "--reps", "0"]) == 2
    assert cli.main(["v3", "pde", "--interior", "0"]) == 2
    assert cli.main(["v3", "pde", "--boundary", "0"]) == 2


# ---------------------------------------------------------------------------
# 4. Snapshot & CLI integration
# ---------------------------------------------------------------------------

def test_v3_baseline_snapshot_includes_slices_1_through_6():
    snap_path = ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"
    data = json.loads(snap_path.read_text(encoding="utf-8"))
    arenas = {r["arena"] for r in data["runs"]}
    suites = {r["suite"] for r in data["runs"]}
    assert set(data["arenas"]) == {"posterior", "evidence", "amortized", "sbi", "audit", "optimum", "pde"}
    assert {"posterior", "evidence", "amortized", "audit", "optimum", "pde"}.issubset(arenas)
    assert "nonconvex_certified" in suites
    assert "highd_forward" in suites
    assert "sciml_diagnostics" in data
    assert len(data["sciml_diagnostics"]["darcy_1d_nested"]) >= 4
    assert len(data["sciml_diagnostics"]["multifidelity_da"]) >= 4
