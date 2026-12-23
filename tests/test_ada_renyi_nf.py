"""Unit tests for the arXiv:2612.19714 Annealed Adaptive Rényi NF contender."""

from __future__ import annotations

from dataclasses import dataclass
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from apin_eval.contenders.ada_renyi_nf import (
    PRESETS,
    approximate,
    bisect_alpha,
    bisect_beta0,
    run_ada_renyi_nf,
)


@pytest.fixture
def torch_mod():
    return pytest.importorskip("torch")


def _shifted_gaussian_oracle(mean: np.ndarray):
    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = xs - mean[None, :]
        lp = -0.5 * np.sum(diff * diff, axis=1)
        g = -diff
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        diff = x - mean
        return float(-0.5 * np.dot(diff, diff)), -diff

    return logp_grad, logp_grad_batch


def test_lazy_torch_import() -> None:
    """Importing contenders or ada_renyi_nf must NOT eagerly import torch."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    code = (
        "import sys; "
        "import apin_eval.contenders; "
        "import apin_eval.contenders.ada_renyi_nf as m; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert hasattr(m, 'run_ada_renyi_nf') and hasattr(m, 'PRESETS')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Lazy import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_path_gradient_zero_variance_at_optimum(torch_mod) -> None:
    """When q_eta == p_*, PathG_alpha must be identically zero for all alpha in [0, 1]."""
    torch = torch_mod
    from apin_eval.contenders.ada_renyi_nf import RealNVPFlow

    for base_dist in ("gaussian", "student_t"):
        gen = torch.Generator().manual_seed(0)
        dim = 4
        base_var = 10.0
        flow = RealNVPFlow(
            dim=dim,
            n_layers=4,
            hidden_dim=16,
            base_var=base_var,
            base_dist=base_dist,
            base_df=3.0,
            generator=gen,
        )
        rng = np.random.default_rng(0)
        z = torch.from_numpy(rng.normal(0.0, np.sqrt(base_var), size=(32, dim)))

        for alpha in (0.0, 0.5, 1.0):
            flow.zero_grad()
            theta, _ = flow(z)
            log_p = flow.log_q0(theta)  # exact match: p_* == q_0 == q_eta
            log_q_path = flow.log_prob_detached_params(theta)
            log_w = log_p - log_q_path
            r_w = (
                torch.softmax(alpha * log_w.detach(), dim=0)
                if alpha > 0
                else torch.full((32,), 1.0 / 32.0, dtype=torch.float64)
            )
            loss = -torch.sum(r_w * log_w)
            loss.backward()
            max_grad = max(float(p.grad.abs().max().item()) for p in flow.parameters() if p.grad is not None)
            assert max_grad < 1e-12, (
                f"Expected zero path gradient at optimum for base_dist={base_dist}, alpha={alpha}, got {max_grad}"
            )


@pytest.mark.parametrize("dim", [1, 4])
@pytest.mark.parametrize("base_dist", ["gaussian", "student_t"])
def test_non_identity_forward_inverse_log_det_roundtrip(torch_mod, dim: int, base_dist: str) -> None:
    """For non-identity flow weights, forward log_q0(z)-log_det must match inverse log_prob_detached_params(x)."""
    torch = torch_mod
    from apin_eval.contenders.ada_renyi_nf import RealNVPFlow

    gen = torch.Generator().manual_seed(123)
    flow = RealNVPFlow(
        dim=dim,
        n_layers=6,
        hidden_dim=20,
        base_var=4.0,
        base_dist=base_dist,
        base_df=3.5,
        generator=gen,
    )
    # Perturb zero-initialized output heads so every layer is genuinely non-identity.
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(torch.empty_like(p).normal_(0.0, 0.35, generator=gen))

    rng = np.random.default_rng(321)
    z = torch.from_numpy(rng.normal(0.0, 2.0, size=(64, dim)))
    x, log_det = flow(z)
    assert not torch.allclose(x, z), "Flow should be non-identity after parameter perturbation"

    log_q_fwd = flow.log_q0(z) - log_det
    log_q_inv = flow.log_prob_detached_params(x)
    max_err = float((log_q_fwd - log_q_inv).abs().max().item())
    assert max_err < 1e-10, f"Forward/inverse log-density mismatch for dim={dim}, base={base_dist}: {max_err}"


def test_bisection_helpers_monotone_and_bounded() -> None:
    rng = np.random.default_rng(7)
    delta = rng.normal(0.0, 5.0, size=128)
    beta0 = bisect_beta0(delta, np.zeros_like(delta), tau=0.1)
    assert 0.0 < beta0 <= 1.0

    # Verify beta0 can bisect cleanly below the old 1e-6 floor down to 1e-12.
    huge_delta = rng.normal(0.0, 1e8, size=128)
    tiny_beta0 = bisect_beta0(huge_delta, np.zeros_like(huge_delta), tau=0.1)
    assert 1e-12 <= tiny_beta0 < 1e-6

    alpha_hi = bisect_alpha(delta, tau=0.1)
    alpha_lo = bisect_alpha(delta, tau=0.5)
    assert 0.0 <= alpha_lo <= alpha_hi <= 1.0


@pytest.mark.parametrize(
    ("max_evals", "batch_size", "t_int"),
    [
        (32 * 101, 32, 10),   # t_max = 100, divisible by t_int
        (32 * 96, 32, 10),    # t_max = 95, non-divisible
        (32 * 92, 32, 10),    # t_max = 91 (previously gave 0 steps at beta=1!)
        (32 * 50, 32, None),  # auto compressed t_int
    ],
)
def test_stage_boundary_full_final_interval_at_beta_one(
    torch_mod,
    max_evals: int,
    batch_size: int,
    t_int: int | None,
) -> None:
    """Guarantee a full final interval of >= t_int optimizer steps executed at beta = 1.0."""
    # Far-shifted target so beta0 < 1.0 and annealing is genuinely exercised.
    mean = np.array([15.0, -15.0], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    _, _, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=64,
        max_evals=max_evals,
        max_seconds=15.0,
        batch_size=batch_size,
        n_layers=2,
        hidden_dim=12,
        t_int=t_int,
        rng=np.random.default_rng(11),
    )
    assert diag["beta_0"] < 1.0
    assert diag["reached_beta_one"] is True
    assert diag["status"] == "ok"
    assert diag["last_beta_used"] == 1.0
    assert diag["terminal_beta_steps"] >= diag["t_int"]
    assert diag["n_grad"] <= max_evals


def test_wallclock_timeout_marks_incomplete_anneal(torch_mod) -> None:
    """If wallclock timeout stops training at beta < 1, status must be 'incomplete_anneal'."""
    mean = np.array([25.0, -25.0], dtype=np.float64)

    def slow_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        time.sleep(0.015)
        diff = xs - mean[None, :]
        return -0.5 * np.sum(diff * diff, axis=1), -diff

    def slow_scalar(x: np.ndarray) -> tuple[float, np.ndarray]:
        diff = x - mean
        return float(-0.5 * np.dot(diff, diff)), -diff

    draws, lw, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=slow_scalar,
        logp_grad_batch=slow_batch,
        n_draws=50,
        max_evals=32 * 50,
        max_seconds=0.05,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        t_int=5,
        rng=np.random.default_rng(19),
    )
    assert draws.shape == (50, 2)
    assert lw is None
    assert np.all(np.isfinite(draws))
    assert diag["reached_beta_one"] is False
    assert diag["terminal_beta_steps"] == 0
    assert diag["status"] == "incomplete_anneal"


def test_all_invalid_oracle_batch_safety(torch_mod) -> None:
    """All-invalid oracle evaluations must not crash, fake high ESS, or produce NaN params/draws."""

    def invalid_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, d = xs.shape
        return np.full(n, -np.inf, dtype=np.float64), np.full((n, d), np.nan, dtype=np.float64)

    def invalid_scalar(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float("-inf"), np.full_like(x, np.nan)

    max_evals = 320
    draws, lw, diag = run_ada_renyi_nf(
        dim=3,
        logp_grad=invalid_scalar,
        logp_grad_batch=invalid_batch,
        n_draws=64,
        max_evals=max_evals,
        max_seconds=10.0,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        rng=np.random.default_rng(5),
    )
    assert draws.shape == (64, 3)
    assert lw is None
    assert np.all(np.isfinite(draws))
    assert diag["n_grad"] <= max_evals
    assert diag["beta0_ess_met"] is False
    assert diag["n_invalid_evals"] == diag["n_grad"]
    assert diag["n_skipped_batches"] == diag["batches_attempted"]
    assert diag["n_skipped_batches"] == diag["steps_done"]
    assert diag["optimizer_steps_done"] == 0
    assert diag["final_ess_ratio"] is None
    assert diag["status"] == "failed_training"
    assert diag["n_skipped_batches"] > 0


@pytest.mark.parametrize("max_evals", [0, 1, 3, 10, 32])
def test_tiny_and_zero_budgets(torch_mod, max_evals: int) -> None:
    """Tiny or zero evaluation budgets must never exceed max_evals or crash."""
    mean = np.array([1.0, -0.5], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    draws, lw, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=30,
        max_evals=max_evals,
        max_seconds=10.0,
        batch_size=64,
        n_layers=2,
        hidden_dim=12,
        rng=np.random.default_rng(77),
    )
    assert draws.shape == (30, 2)
    assert lw is None
    assert np.all(np.isfinite(draws))
    assert diag["n_grad"] <= max_evals


def test_isolated_rng_does_not_mutate_global_torch_state(torch_mod) -> None:
    """Running ada_renyi_nf must not leak or mutate global torch RNG state."""
    torch = torch_mod
    mean = np.array([0.5, -0.5], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    torch.manual_seed(2026)
    state_before = torch.random.get_rng_state().clone()

    run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=50,
        max_evals=320,
        max_seconds=10.0,
        batch_size=32,
        n_layers=4,
        hidden_dim=16,
        rng=np.random.default_rng(12),
    )
    state_after = torch.random.get_rng_state()
    assert torch.equal(state_before, state_after), "Global torch RNG state was mutated!"


def test_scalar_vs_batch_parity(torch_mod) -> None:
    """Scalar and batch oracle paths must produce identical draws and diagnostics given the same RNG."""
    mean = np.array([1.2, -0.8], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    common = dict(
        dim=2,
        logp_grad=logp_grad,
        n_draws=80,
        max_evals=640,
        max_seconds=10.0,
        batch_size=32,
        n_layers=4,
        hidden_dim=16,
        lr=2e-3,
    )
    draws_s, lw_s, diag_s = run_ada_renyi_nf(
        **common,
        logp_grad_batch=None,
        rng=np.random.default_rng(42),
    )
    draws_b, lw_b, diag_b = run_ada_renyi_nf(
        **common,
        logp_grad_batch=logp_grad_batch,
        rng=np.random.default_rng(42),
    )
    assert lw_s is None and lw_b is None
    assert np.allclose(draws_s, draws_b, atol=1e-12)
    for key in ("n_grad", "beta_0", "final_beta", "last_beta_used", "steps_done", "terminal_beta_steps"):
        assert diag_s[key] == diag_b[key], f"Mismatch in {key}: {diag_s[key]} vs {diag_b[key]}"


def test_snis_imh_student_t_and_presets_smoke(torch_mod) -> None:
    """Smoke tests for correction='snis', correction='imh', base_dist='student_t', and preset='paper'."""
    mean = np.array([1.5, -1.0], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    # 1. Frozen-flow SNIS
    max_evals = 4000
    draws_snis, lw_snis, diag_snis = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=400,
        max_evals=max_evals,
        max_seconds=15.0,
        batch_size=64,
        n_layers=4,
        hidden_dim=20,
        lr=3e-3,
        correction="snis",
        rng=np.random.default_rng(101),
    )
    assert draws_snis.shape == (400, 2)
    assert lw_snis is not None and lw_snis.shape == (400,)
    assert np.all(np.isfinite(draws_snis))
    assert np.any(np.isfinite(lw_snis))
    assert diag_snis["n_grad"] <= max_evals
    assert diag_snis["correction"] == "snis"
    w = np.exp(lw_snis - np.max(lw_snis))
    w /= np.sum(w)
    snis_mean = np.sum(w[:, None] * draws_snis, axis=0)
    assert np.linalg.norm(snis_mean - mean) < 0.35

    # 2. Frozen-flow IMH
    draws_imh, lw_imh, diag_imh = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=400,
        max_evals=max_evals,
        max_seconds=15.0,
        batch_size=64,
        n_layers=4,
        hidden_dim=20,
        lr=3e-3,
        correction="imh",
        rng=np.random.default_rng(102),
    )
    assert draws_imh.shape == (400, 2)
    assert lw_imh is None
    assert np.all(np.isfinite(draws_imh))
    assert diag_imh["n_grad"] <= max_evals
    assert diag_imh["correction"] == "imh"
    assert diag_imh["imh_accept_rate"] is not None
    assert 0.0 < diag_imh["imh_accept_rate"] <= 1.0
    assert np.linalg.norm(draws_imh.mean(axis=0) - mean) < 0.40

    # 3. Heavy-tailed Student-t base
    draws_t, lw_t, diag_t = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=400,
        max_evals=6400,
        max_seconds=15.0,
        batch_size=64,
        n_layers=4,
        hidden_dim=24,
        lr=3e-3,
        base_dist="student_t",
        base_df=3.0,
        rng=np.random.default_rng(103),
    )
    assert draws_t.shape == (400, 2)
    assert lw_t is None
    assert np.all(np.isfinite(draws_t))
    assert diag_t["base_dist"] == "student_t"
    assert diag_t["base_df"] == 3.0
    assert diag_t["n_grad"] <= 6400
    assert np.linalg.norm(draws_t.mean(axis=0) - mean) < 0.45

    # 4. Paper preset resolution
    assert set(PRESETS) == {"budget_matched", "paper"}
    draws_p, _, diag_p = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=32,
        max_evals=1024,
        max_seconds=10.0,
        preset="paper",
        rng=np.random.default_rng(104),
    )
    assert draws_p.shape == (32, 2)
    assert diag_p["preset"] == "paper"
    assert diag_p["t_int"] == 1000
    assert diag_p["n_grad"] <= 1024


def test_ada_renyi_nf_converges_and_respects_budget(torch_mod) -> None:
    """Smoke test on a shifted 2D Gaussian + worker approximate() contract."""
    mean = np.array([1.5, -1.0], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    rng = np.random.default_rng(42)
    max_evals = 6_400
    draws, lw, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=400,
        max_evals=max_evals,
        max_seconds=15.0,
        batch_size=64,
        n_layers=4,
        hidden_dim=24,
        lr=3e-3,
        rng=rng,
    )
    assert draws.shape == (400, 2)
    assert lw is None
    assert np.all(np.isfinite(draws))
    assert diag["n_grad"] <= max_evals
    assert diag["final_beta"] == 1.0
    assert diag["reached_beta_one"] is True
    assert diag["terminal_beta_steps"] >= diag["t_int"]
    assert diag["status"] == "ok"
    assert np.linalg.norm(draws.mean(axis=0) - mean) < 0.35

    @dataclass
    class _DummyOracle:
        dim: int = 2

        def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
            return logp_grad(x)

        def log_density_gradient_batch(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return logp_grad_batch(xs)

    @dataclass
    class _DummyBudget:
        max_draws: int = 200
        max_evaluations: int = 1600
        max_seconds: float = 10.0

    out_draws, out_lw = approximate(_DummyOracle(), _DummyBudget(), np.random.default_rng(99))
    assert out_draws.shape == (200, 2)
    assert out_lw is None
    assert np.all(np.isfinite(out_draws))


@pytest.mark.parametrize("correction", ["imh", "snis"])
def test_all_invalid_oracle_with_correction_fails_cleanly(torch_mod, correction: str) -> None:
    """All-invalid oracle with IMH or SNIS must report failed_correction (not 'ok')."""

    def invalid_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, d = xs.shape
        return np.full(n, -np.inf, dtype=np.float64), np.full((n, d), np.nan, dtype=np.float64)

    def invalid_scalar(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float("-inf"), np.full_like(x, np.nan)

    max_evals = 320
    _, _, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=invalid_scalar,
        logp_grad_batch=invalid_batch,
        n_draws=64,
        max_evals=max_evals,
        max_seconds=10.0,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        correction=correction,
        rng=np.random.default_rng(17),
    )
    assert diag["status"] == "failed_correction"
    assert diag["status"] != "ok"
    assert diag["optimizer_steps_done"] == 0
    assert diag["final_ess_ratio"] is None
    assert diag["n_grad"] + diag["n_density"] <= max_evals

    @dataclass
    class _InvalidOracle:
        dim: int = 2

        def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
            return invalid_scalar(x)

        def log_density_gradient_batch(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return invalid_batch(xs)

    @dataclass
    class _SmallBudget:
        max_draws: int = 64
        max_evaluations: int = 320
        max_seconds: float = 10.0

    with pytest.raises(RuntimeError, match="failed_correction"):
        approximate(_InvalidOracle(), _SmallBudget(), np.random.default_rng(17), correction=correction)


def test_tiny_budget_snis_fails_correction(torch_mod) -> None:
    """Tiny budget where n_snis == 0 must mark failed_correction, not silently return unweighted VI."""
    mean = np.array([1.0, -0.5], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    draws, lw, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=30,
        max_evals=3,
        max_seconds=10.0,
        batch_size=64,
        n_layers=2,
        hidden_dim=12,
        correction="snis",
        rng=np.random.default_rng(23),
    )
    assert draws.shape == (30, 2)
    assert lw is None
    assert np.all(np.isfinite(draws))
    assert diag["n_grad"] + diag["n_density"] <= 3
    assert diag["status"] == "failed_correction"
    assert diag["snis_ess_ratio"] == 0.0


def test_paper_preset_60k_trains_at_beta_one(torch_mod) -> None:
    """Paper preset at 60k evals has t_max < 2*t_int, so n_stages==0 and it trains directly at beta=1.0."""
    mean = np.array([15.0, -15.0], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    _, _, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        n_draws=64,
        max_evals=60_000,
        max_seconds=1.5,
        preset="paper",
        rng=np.random.default_rng(31),
    )
    assert diag["preset"] == "paper"
    assert diag["t_int"] == 1000
    assert diag["n_stages"] == 0
    assert diag["final_beta"] == 1.0
    assert diag["last_beta_used"] == 1.0
    assert diag["terminal_beta_steps"] > 0
    assert diag["reached_beta_one"] is True
    assert diag["status"] == "ok"


def test_imh_init_starts_strictly_after_first_valid_and_uses_logp_batch(torch_mod) -> None:
    """IMH must not replay earlier invalid draws or compare start_idx against itself, and prefers logp_batch."""
    mean = np.array([0.0, 0.0], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    # First 5 density proposals return -inf; proposals 5..end are valid.
    # Also test that logp_batch is used (n_density > 0) instead of paying gradient evals.
    seen_corr = 0

    def logp_batch_prefix_invalid(xs: np.ndarray) -> np.ndarray:
        nonlocal seen_corr
        n = len(xs)
        diff = xs - mean[None, :]
        lp = -0.5 * np.sum(diff * diff, axis=1)
        for i in range(n):
            if seen_corr < 5:
                lp[i] = -np.inf
            seen_corr += 1
        return lp

    draws, lw, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        logp_batch=logp_batch_prefix_invalid,
        n_draws=20,
        max_evals=400,
        max_seconds=10.0,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        correction="imh",
        rng=np.random.default_rng(41),
    )
    assert lw is None
    assert diag["status"] == "ok"
    assert diag["n_density"] == 20
    assert diag["n_grad"] + diag["n_density"] <= 400
    # 5 invalid prefix proposals skipped -> chain has exactly 20 - 5 = 15 states (no replay of 0..4 or 5 vs 5).
    assert draws.shape == (15, 2)
    assert np.all(np.isfinite(draws))

    # Also verify density validity is separated from gradient validity when logp_batch is absent:
    # if gradients are NaN during correction but logp is finite, IMH still succeeds.
    call_count = 0

    def grad_nan_in_corr_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal call_count
        call_count += 1
        lp, g = logp_grad_batch(xs)
        # After training finishes (last call is correction), corrupt gradients only.
        if call_count > 10:
            g = np.full_like(g, np.nan)
        return lp, g

    draws2, _, diag2 = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=grad_nan_in_corr_batch,
        n_draws=20,
        max_evals=400,
        max_seconds=10.0,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        correction="imh",
        rng=np.random.default_rng(42),
    )
    assert diag2["status"] == "ok"
    assert draws2.shape == (20, 2)
    assert np.all(np.isfinite(draws2))


@pytest.mark.parametrize("correction", ["snis", "imh"])
def test_correction_enforces_wallclock_deadline(torch_mod, correction: str) -> None:
    """Slow density evaluation during correction must stop early when max_seconds is reached."""
    mean = np.array([0.5, -0.5], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    def slow_logp_batch(xs: np.ndarray) -> np.ndarray:
        time.sleep(0.04)
        diff = xs - mean[None, :]
        return -0.5 * np.sum(diff * diff, axis=1)

    t0 = time.perf_counter()
    draws, _, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        logp_batch=slow_logp_batch,
        n_draws=2000,
        max_evals=10_000,
        max_seconds=0.15,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        correction=correction,
        rng=np.random.default_rng(53),
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.6, f"Correction overran wallclock deadline: {elapsed:.3f}s"
    assert diag["n_density"] < 2000, "Correction should have stopped before evaluating all 2000 proposals"
    assert np.all(np.isfinite(draws))


def test_imh_zero_transitions_marks_failed_correction(torch_mod) -> None:
    """19 invalid proposals followed by 1 valid proposal yields 0 MH transitions -> failed_correction."""
    mean = np.array([0.0, 0.0], dtype=np.float64)
    logp_grad, logp_grad_batch = _shifted_gaussian_oracle(mean)

    seen_corr = 0

    def logp_batch_last_only_valid(xs: np.ndarray) -> np.ndarray:
        nonlocal seen_corr
        n = len(xs)
        diff = xs - mean[None, :]
        lp = -0.5 * np.sum(diff * diff, axis=1)
        for i in range(n):
            if seen_corr < 19:
                lp[i] = -np.inf
            seen_corr += 1
        return lp

    draws, lw, diag = run_ada_renyi_nf(
        dim=2,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        logp_batch=logp_batch_last_only_valid,
        n_draws=20,
        max_evals=400,
        max_seconds=10.0,
        batch_size=32,
        n_layers=2,
        hidden_dim=12,
        correction="imh",
        rng=np.random.default_rng(61),
    )
    assert lw is None
    assert draws.shape == (1, 2)
    assert np.all(np.isfinite(draws))
    assert diag["n_density"] == 20
    assert diag["imh_accept_rate"] == 0.0
    assert diag["status"] == "failed_correction"

    seen_corr_approx = 0

    @dataclass
    class _LastValidOracle:
        dim: int = 2

        def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
            return logp_grad(x)

        def log_density_gradient_batch(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return logp_grad_batch(xs)

        def log_density_batch(self, xs: np.ndarray) -> np.ndarray:
            nonlocal seen_corr_approx
            n = len(xs)
            diff = xs - mean[None, :]
            lp = -0.5 * np.sum(diff * diff, axis=1)
            for i in range(n):
                if seen_corr_approx < 19:
                    lp[i] = -np.inf
                seen_corr_approx += 1
            return lp

    @dataclass
    class _SmallBudget:
        max_draws: int = 20
        max_evaluations: int = 400
        max_seconds: float = 10.0

    with pytest.raises(RuntimeError, match="failed_correction"):
        approximate(_LastValidOracle(), _SmallBudget(), np.random.default_rng(61), correction="imh")
