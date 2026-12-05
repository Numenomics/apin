"""Slice 1 unit & integration tests: Core+Frontier panels, generative SBC, Rust broker,
native Rust worker, OS-confined Python worker (no AST import blocking), and 3 harlequin contenders.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apin_eval.broker import (
    bench_bridgestan_parallel,
    run_native_rust_example_via_broker,
    run_python_submission_via_broker,
)
from apin_eval.contenders import (
    run_bayessort,
    run_nonlinear_annealing,
    run_pathfinder_warp,
)
from apin_eval.contracts import DEFAULT_BUDGETS, DEFAULT_RUNGS, RunSubmission
from apin_eval.metrics import evaluate_functionals
from apin_eval.panels import (
    build_core_panel,
    build_exact_funnel_10d_case,
    build_exact_multimodal_4d_case,
    build_exact_student_t_case,
    build_frontier_panel,
)
from apin_eval.sbc import run_generative_sbc
from apin_eval.scorer import evaluate_run, score_benchmark
from apin_eval.slice0 import run_invocation_safe, run_single_chain_hmc


# ---------------------------------------------------------------------------
# 1. Core & Frontier Panels (exact-truth fast tests, zero Stan compilation)
# ---------------------------------------------------------------------------


def test_core_and_frontier_exact_panels_build_and_score():
    core = build_core_panel(include_stan=False, seed=101)
    frontier = build_frontier_panel(include_stan=False, seed=202)
    assert len(core) == 2
    assert len(frontier) == 4
    assert sum(c.case_spec.weight for c in core) == pytest.approx(1.0)
    assert sum(c.case_spec.weight for c in frontier) == pytest.approx(1.0)

    # Exact draws from every panel case must pass Standard rung cleanly
    rng = np.random.default_rng(7)
    for pc in core + frontier:
        draws = pc.target.sample_exact(rng, 2000)
        sub = RunSubmission(
            case_id=pc.case_id,
            method_id="exact_oracle",
            run_id=0,
            wall_seconds=0.01,
            status="ok",
            draws=draws,
        )
        ev = evaluate_run(pc.case_spec, sub, DEFAULT_BUDGETS, DEFAULT_RUNGS)
        assert ev.passes[("b_std", "Standard")], f"{pc.case_id} exact draws failed Standard: {ev.functionals}"


def test_heavy_tail_student_t_moment_safe_scoring():
    """nu=1.5 has infinite variance (finite_variance=False): must score via median/IQR/quantiles + asinh-MMD."""
    pc = build_exact_student_t_case(dim=4, nu=1.5, seed=303)
    assert all(not c.finite_variance for c in pc.case_spec.coord_refs)
    assert pc.case_spec.mmd_calibration is not None
    assert pc.case_spec.mmd_calibration.status == "active"

    rng = np.random.default_rng(11)
    good_draws = pc.target.sample_exact(rng, 2000)
    good_f = evaluate_functionals(good_draws, None, pc.case_spec.coord_refs, pc.case_spec.queries)
    assert np.isfinite(good_f.max_mean_err) and good_f.max_mean_err < 0.08
    assert np.isfinite(good_f.max_spread_err) and good_f.max_spread_err < 0.12
    assert np.isfinite(good_f.max_tail_err) and good_f.max_tail_err < 0.03

    # Collapsed-tail Gaussian draws must fail spread & tail checks on nu=1.5
    bad_draws = rng.normal(0.0, 0.5, size=(2000, 4))
    bad_f = evaluate_functionals(bad_draws, None, pc.case_spec.coord_refs, pc.case_spec.queries)
    assert bad_f.max_spread_err > 0.4
    assert bad_f.max_tail_err > 0.04


def test_exact_funnel_10d_detects_neck_truncation():
    """Centered funnel must detect classic NUTS neck-truncation via funnel_neck queries + MMD."""
    pc = build_exact_funnel_10d_case(dim=10, seed=404)
    rng = np.random.default_rng(19)
    truncated = pc.target.sample_exact(rng, 1500, neck_truncate=-1.5)
    sub = RunSubmission(
        case_id=pc.case_id,
        method_id="neck_truncated",
        run_id=0,
        wall_seconds=0.05,
        status="ok",
        draws=truncated,
    )
    ev = evaluate_run(pc.case_spec, sub, DEFAULT_BUDGETS, DEFAULT_RUNGS)
    assert not ev.passes[("b_std", "Standard")]
    assert ev.functionals is not None
    assert ev.functionals.query_err["funnel_neck_joint_prob"] > 0.05


# ---------------------------------------------------------------------------
# 2. Generative-Family SBC Validation (Modrak log_lik / log_joint)
# ---------------------------------------------------------------------------


def test_generative_sbc_passes_calibrated_and_catches_prior_only():
    """Fresh-data SBC must pass a well-calibrated HMC solver and reject a prior-only solver via log_lik."""
    def _hmc_solver(target, rng):
        draws, lw, _ = run_single_chain_hmc(
            target.dim,
            target.log_density_gradient,
            n_warmup=120,
            n_draws=250,
            step_size=0.25,
            n_leapfrog=5,
            init_scale=0.5,
            rng=rng,
        )
        return draws, lw

    rep_good = run_generative_sbc(
        "calibrated_hmc",
        _hmc_solver,
        families=("correlated_logistic",),
        datasets_per_family=12,
        seed=901,
    )
    assert rep_good.is_generative_validation is True
    assert rep_good.n_failed_datasets == 0
    assert rep_good.passed, f"calibrated HMC unexpectedly failed SBC: {rep_good.results}"

    # Prior-only solver ignores data y -> coordinate ranks are uniform, but Modrak log_lik catches it!
    def _prior_only_solver(target, rng):
        return rng.standard_normal((200, target.dim)), None

    rep_prior = run_generative_sbc(
        "prior_only_cheat",
        _prior_only_solver,
        families=("correlated_logistic",),
        datasets_per_family=24,
        seed=902,
    )
    assert not rep_prior.passed
    ll_res = [r for r in rep_prior.results if r.quantity == "log_lik"][0]
    assert ll_res.is_data_dependent is True
    assert not ll_res.passed


# ---------------------------------------------------------------------------
# 3. Rust Broker + Native Rust Worker + OS-Confined Python Worker (no AST block)
# ---------------------------------------------------------------------------


def test_rust_broker_runs_native_rust_hmc_worker():
    """True multi-language end-to-end test: Rust broker serving OS-confined native Rust HMC worker."""
    import os
    import sys

    from harness.sandbox import probe_strict_sandbox

    probe = probe_strict_sandbox()
    strict_ok = probe.get("active") is True
    if os.environ.get("CI") and sys.platform.startswith("linux"):
        assert strict_ok, f"strict OS confinement must be active in Linux CI: {probe}"
    res = run_native_rust_example_via_broker(
        synthetic="gaussian:4",
        workers=2,
        max_draws=400,
        max_evaluations=10_000,
        max_seconds=15.0,
        seed=42,
        strict_sandbox=strict_ok,
    )
    assert res.status == "ok", f"native worker failed: {res.error}"
    assert res.draws is not None
    assert res.draws.shape == (400, 4)
    assert res.n_grad > 100
    assert float(np.max(np.abs(np.mean(res.draws, axis=0)))) < 0.35
    assert float(np.max(np.abs(np.std(res.draws, axis=0) - 1.0))) < 0.35


def test_rust_broker_drains_verbose_stderr_without_deadlock(tmp_path: Path):
    """A worker writing >128 KB to stderr must not fill the OS pipe buffer and deadlock."""
    sub = tmp_path / "noisy_worker.py"
    sub.write_text(
        """
import sys
import numpy as np

requires = ["grad"]

def approximate(oracle, budget, rng):
    sys.stderr.write("warning: noisy diagnostic line\\n" * 6000)
    sys.stderr.flush()
    pts = rng.normal(0.0, 1.0, size=(8, oracle.dim))
    oracle.log_density_gradient_batch(pts)
    return pts, None
""",
        encoding="utf-8",
    )
    res = run_python_submission_via_broker(
        sub,
        synthetic="gaussian:2",
        workers=1,
        max_draws=16,
        max_evaluations=100,
        max_seconds=10.0,
        seed=7,
        strict_sandbox=False,
    )
    assert res.status == "ok", f"verbose stderr caused failure: {res.error}"
    assert res.n_draws == 8


def test_rust_broker_runs_python_worker_without_ast_import_blocking(tmp_path: Path):
    """v3_worker drops ALLOWED_IMPORTS AST blocking: scipy + stdlib imports work inside confinement."""
    sub = tmp_path / "scipy_batched_contender.py"
    sub.write_text(
        """
import os
import scipy.special
import numpy as np

requires = ["grad"]

def approximate(oracle, budget, rng):
    # Verify non-allowlisted imports (`os`, `scipy.special`) work under v3 OS confinement
    _ = os.getpid()
    pts = rng.normal(0.0, 2.0, size=(32, oracle.dim))
    lps, grads = oracle.log_density_gradient_batch(pts)
    lw = lps - float(scipy.special.logsumexp(lps))
    return pts, lw
""",
        encoding="utf-8",
    )

    # Require strict OS confinement in CI (where userns is enabled); allow fallback only on local hosts without userns
    import os
    import sys

    from harness.sandbox import probe_strict_sandbox

    probe = probe_strict_sandbox()
    strict_ok = probe.get("active") is True
    if os.environ.get("CI") and sys.platform.startswith("linux"):
        assert strict_ok, f"strict OS confinement must be active in Linux CI: {probe}"
    res = run_python_submission_via_broker(
        sub,
        synthetic="bimodal2d",
        workers=4,
        max_draws=64,
        max_evaluations=1000,
        max_seconds=15.0,
        seed=123,
        strict_sandbox=strict_ok,
    )
    assert res.status == "ok", f"v3_worker failed: {res.error}"
    assert res.draws is not None and res.draws.shape == (32, 2)
    assert res.log_weights is not None and res.log_weights.shape == (32,)
    assert res.batch_calls == 1
    assert res.n_grad == 32


# ---------------------------------------------------------------------------
# 4. Three Ported Harlequin Contenders (Contrasting Behavior on Core + Frontier)
# ---------------------------------------------------------------------------


def test_three_harlequin_contenders_on_core_and_frontier():
    core_pc = build_core_panel(include_stan=False, seed=501)[0]  # exact_corr_gauss_8d
    multi_pc = build_exact_multimodal_4d_case(seed=502)

    rng = np.random.default_rng(77)

    # 1. pathfinder_warp solves unimodal correlated Gaussian accurately and fast
    pf_draws, pf_lw, pf_counts = run_pathfinder_warp(
        core_pc.target.dim,
        core_pc.target.log_density_gradient,
        logp_grad_batch=core_pc.target.log_density_gradient_batch,
        n_draws=800,
        rng=rng,
    )
    pf_err = evaluate_functionals(pf_draws, pf_lw, core_pc.case_spec.coord_refs)
    assert pf_err.max_mean_err < 0.20
    assert pf_err.max_spread_err < 0.25
    assert pf_counts["n_grad"] > 0

    # 2. bayessort solves both unimodal Core and multimodal Frontier via escalation
    bs_draws, bs_lw, bs_counts = run_bayessort(
        multi_pc.target.dim,
        multi_pc.target.log_density_gradient,
        logp_grad_batch=multi_pc.target.log_density_gradient_batch,
        n_draws=800,
        rng=rng,
    )
    bs_err = evaluate_functionals(bs_draws, bs_lw, multi_pc.case_spec.coord_refs, multi_pc.case_spec.queries)
    assert bs_err.max_query_err < 0.12, f"bayessort missed multimodal weights: {bs_err.query_err}"
    assert bs_counts["n_grad"] > 0

    # 3. nonlinear_annealing solves Frontier 3-mode 4D mixture while single_chain_hmc fails
    na_draws, na_lw, na_counts = run_nonlinear_annealing(
        multi_pc.target.dim,
        multi_pc.target.log_density_gradient,
        logp_grad_batch=multi_pc.target.log_density_gradient_batch,
        n_particles=800,
        rng=rng,
    )
    na_err = evaluate_functionals(na_draws, na_lw, multi_pc.case_spec.coord_refs, multi_pc.case_spec.queries)
    assert na_err.max_query_err < 0.12, f"nonlinear_annealing missed multimodal weights: {na_err.query_err}"
    assert na_counts["batch_calls"] > 0

    hmc_draws, hmc_lw, _ = run_single_chain_hmc(
        multi_pc.target.dim,
        multi_pc.target.log_density_gradient,
        n_warmup=150,
        n_draws=600,
        rng=rng,
    )
    hmc_err = evaluate_functionals(hmc_draws, hmc_lw, multi_pc.case_spec.coord_refs, multi_pc.case_spec.queries)
    assert hmc_err.max_query_err > 0.20  # trapped in one mode!


@pytest.mark.slow
def test_bridgestan_cpu1_vs_cpu8_bit_exact_parity():
    """Real BridgeStan integration test: cpu-1 vs cpu-8 must be bit-exact (max diff == 0.0)."""
    from harness.stan_targets import load_stan_target

    st = load_stan_target("eight_schools_noncentered")
    bench = bench_bridgestan_parallel(
        st.library,
        st.data_path,
        workers=8,
        batch_size=128,
        iters=5,
        check_parity=True,
    )
    assert bench["bit_exact"] is True
    assert bench["max_lp_diff"] == 0.0
    assert bench["max_grad_diff"] == 0.0
