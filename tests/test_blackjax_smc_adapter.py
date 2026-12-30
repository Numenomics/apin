"""Tests for multi-cloud BlackJAX SMC adapter and incremental-weight diagnostic guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from apin_eval.baselines import blackjax_smc_adapter as mod
from apin_eval.referee_v2 import run_diagnostics


@dataclass
class _FakeSmcState:
    particles: np.ndarray
    weights: np.ndarray | None
    tempering_param: float


def _install_fake_jax_blackjax(monkeypatch, *, mode: str = "converged"):
    """Stub jax/jnp/blackjax so multi-cloud SMC logic runs without optional JAX deps."""
    calls: dict[str, list] = {"init_keys": [], "resample_calls": [], "step_counts": []}

    class _FakeRandom:
        @staticmethod
        def PRNGKey(seed: int) -> np.ndarray:
            return np.array([0, int(seed)], dtype=np.uint64)

        @staticmethod
        def split(key: np.ndarray, num: int = 2) -> np.ndarray:
            base = int(key[1]) * 1009 + int(key[0]) * 31 + 7
            return np.array([[i + 1, base + i * 17] for i in range(int(num))], dtype=np.uint64)

        @staticmethod
        def normal(key: np.ndarray, shape: tuple[int, ...], dtype=np.float64) -> np.ndarray:
            rng = np.random.default_rng(int(key[1]) + int(key[0]) * 13)
            calls["init_keys"].append(tuple(int(v) for v in key))
            return rng.normal(size=shape).astype(dtype)

    fake_jax = SimpleNamespace(
        __version__="0.0.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        random=_FakeRandom,
        jit=lambda fn: fn,
    )

    def _systematic(key, weights, num_samples):
        calls["resample_calls"].append((tuple(int(v) for v in key), float(np.sum(weights)), int(num_samples)))
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
        rng = np.random.default_rng(int(key[1]))
        u0 = rng.uniform(0.0, 1.0 / num_samples)
        positions = u0 + np.arange(num_samples, dtype=np.float64) / num_samples
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        return np.searchsorted(cdf, positions)

    chain_counter = {"idx": -1}

    def _adaptive_tempered_smc(
        logprior, loglik, mcmc_kernel, mcmc_init, mcmc_params, resampling_fn, target_ess, num_mcmc_steps=10
    ):
        def _init(particles):
            chain_counter["idx"] += 1
            calls["step_counts"].append(0)
            n = particles.shape[0]
            return _FakeSmcState(
                particles=np.asarray(particles, dtype=np.float64),
                weights=np.full(n, 1.0 / n, dtype=np.float64),
                tempering_param=0.0,
            )

        def _step(key, st):
            cid = chain_counter["idx"]
            calls["step_counts"][cid] += 1
            step_no = calls["step_counts"][cid]
            # Vary tempering length across clouds to verify exact per-cloud eval summation.
            needed = 2 + (cid % 2)
            lam = 1.0 if step_no >= needed else float(step_no) / float(needed)
            n, d = st.particles.shape
            rng = np.random.default_rng(int(key[1]) + cid * 97 + step_no)
            if mode == "converged":
                pts = rng.normal(loc=0.0, scale=1.0, size=(n, d))
                # Non-uniform final incremental weights mimicking BlackJAX's target_ess=0.5 step.
                lw = rng.normal(0.0, 0.25, size=n)
                w = np.exp(lw - np.max(lw))
                w = w / np.sum(w)
            elif mode == "collapsed_apart":
                # Each cloud collapses to a distinct bad mode (simulating digits BNN collapse),
                # yet still has mild final-step incremental weights with kish_ess ~ 0.9*N.
                pts = rng.normal(loc=float(cid * 8.0), scale=0.25, size=(n, d))
                lw = rng.normal(0.0, 0.2, size=n)
                w = np.exp(lw - np.max(lw))
                w = w / np.sum(w)
            elif mode == "uniform_weights":
                pts = rng.normal(loc=0.0, scale=1.0, size=(n, d))
                w = np.full(n, 1.0 / n, dtype=np.float64)
            elif mode == "skewed_final_weights":
                # Particles split between -10 (weight ~0) and +5 (weight ~1); resampling must pick +5.
                pts = np.empty((n, d), dtype=np.float64)
                pts[: n // 2] = -10.0
                pts[n // 2 :] = 5.0
                w = np.zeros(n, dtype=np.float64)
                w[n // 2 :] = 1.0 / (n - n // 2)
            elif mode == "nan_weights":
                pts = rng.normal(size=(n, d))
                w = np.full(n, np.nan, dtype=np.float64)
            else:
                raise ValueError(mode)
            info = SimpleNamespace(update_info=SimpleNamespace(acceptance_rate=np.full(n, 0.65)))
            return _FakeSmcState(particles=pts, weights=w, tempering_param=lam), info

        return SimpleNamespace(init=_init, step=_step)

    fake_blackjax = SimpleNamespace(
        __version__="1.2.fake",
        hmc=SimpleNamespace(build_kernel=lambda: None, init=lambda *a, **kw: None),
        smc=SimpleNamespace(
            extend_params=lambda p: p,
            resampling=SimpleNamespace(systematic=_systematic),
        ),
        adaptive_tempered_smc=_adaptive_tempered_smc,
    )

    def _import_optional(name: str):
        if name == "jax":
            return fake_jax
        if name == "jax.numpy":
            return np
        if name == "blackjax":
            return fake_blackjax
        raise AssertionError(f"unexpected import_optional({name!r})")

    monkeypatch.setattr(mod, "import_optional", _import_optional)
    monkeypatch.setattr(mod, "case_parity_spec", lambda case_id, dim, seed: (np.zeros((1, dim)), 1e-6, 1e-6))
    monkeypatch.setattr(mod, "require_parity", lambda *a, **kw: SimpleNamespace(ok=True))
    monkeypatch.setattr(mod, "jax_lp_grad", lambda logp, jax: (lambda x: (0.0, np.zeros_like(x))))
    monkeypatch.setattr(mod, "compile_seconds", lambda *a, **kw: 0.01)
    return calls


def _dummy_logp(z):
    return -0.5 * float(np.sum(np.asarray(z) ** 2))


def test_multicloud_default_4x1000_and_converged_rhat(monkeypatch):
    calls = _install_fake_jax_blackjax(monkeypatch, mode="converged")
    res = mod.run_blackjax_smc(
        case_id="fake_case",
        logp=_dummy_logp,
        dim=3,
        reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
        seed=7,
    )
    assert res.submission.status == "ok"
    assert res.draws_chains is not None
    assert res.draws_chains.shape == (4, 1000, 3)
    assert res.submission.draws.shape == (4000, 3)
    assert res.submission.log_weights is None
    assert len(set(calls["init_keys"])) == 4
    assert len(calls["resample_calls"]) == 4
    # Clouds ran 2, 3, 2, 3 tempering steps = 10 total steps.
    assert calls["step_counts"] == [2, 3, 2, 3]
    assert res.submission.oracle_counts == {
        "log_density_gradient": 10 * 1000 * (1 + 10 * 8),
        "log_density": 2 * 10 * 1000,
    }
    extra = dict(res.protocol.extra)
    assert extra["num_chains"] == "4"
    assert extra["n_particles_per_chain"] == "1000"
    assert extra["n_particles"] == "4000"
    diag = run_diagnostics(res.draws_chains, res.submission.log_weights, incremental_weights=True)
    assert diag["diag_clean"] is True
    assert diag["max_rhat"] is not None and diag["max_rhat"] <= 1.05


def test_multicloud_catches_cloud_collapse_with_rhat(monkeypatch):
    _install_fake_jax_blackjax(monkeypatch, mode="collapsed_apart")
    res = mod.run_blackjax_smc(
        case_id="friends_digits_bnn",
        logp=_dummy_logp,
        dim=4,
        reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
        n_particles=200,
        num_chains=4,
        seed=3,
    )
    assert res.submission.status == "ok"
    assert res.draws_chains.shape == (4, 200, 4)
    assert res.submission.log_weights is None
    diag = run_diagnostics(res.draws_chains, res.submission.log_weights, incremental_weights=True)
    assert diag["diag_clean"] is False
    assert diag["max_rhat"] is not None and diag["max_rhat"] > 2.0


def test_final_systematic_resampling_applies_final_incremental_weights(monkeypatch):
    calls = _install_fake_jax_blackjax(monkeypatch, mode="skewed_final_weights")
    res = mod.run_blackjax_smc(
        case_id="skewed",
        logp=_dummy_logp,
        dim=2,
        reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
        n_particles=100,
        num_chains=2,
        seed=1,
    )
    assert res.submission.status == "ok"
    assert len(calls["resample_calls"]) == 2
    assert np.allclose(res.draws_chains, 5.0)


def test_uniform_final_weights_skip_unnecessary_resample_and_single_cloud_is_none(monkeypatch):
    calls = _install_fake_jax_blackjax(monkeypatch, mode="uniform_weights")
    res = mod.run_blackjax_smc(
        case_id="single_cloud",
        logp=_dummy_logp,
        dim=2,
        reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
        n_particles=100,
        num_chains=1,
        seed=5,
    )
    assert res.submission.status == "ok"
    assert res.draws_chains.shape == (1, 100, 2)
    assert calls["resample_calls"] == []
    diag = run_diagnostics(res.draws_chains, res.submission.log_weights, incremental_weights=True)
    assert diag == {"converged": None, "diag_clean": None}


def test_nonfinite_weights_crash_instead_of_silent_uniform_fallback(monkeypatch):
    _install_fake_jax_blackjax(monkeypatch, mode="nan_weights")
    res = mod.run_blackjax_smc(
        case_id="bad_weights",
        logp=_dummy_logp,
        dim=2,
        reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
        n_particles=50,
        num_chains=2,
        seed=1,
    )
    assert res.submission.status == "crash"
    assert "non-finite" in (res.submission.error or "")


def test_invalid_chain_or_particle_counts_rejected():
    with pytest.raises(ValueError, match="num_chains"):
        mod.run_blackjax_smc(
            case_id="x",
            logp=_dummy_logp,
            dim=2,
            reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
            num_chains=0,
        )
    with pytest.raises(ValueError, match="n_particles"):
        mod.run_blackjax_smc(
            case_id="x",
            logp=_dummy_logp,
            dim=2,
            reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
            n_particles=0,
        )


def test_score_cell_blocks_psis_certification_for_incremental_weights():
    from apin_eval.eval_orchestrator import score_cell
    from apin_eval.referee_v2 import RunVerdict

    rng = np.random.default_rng(19)
    receipt = SimpleNamespace(case_id="exact_gauss_2d", z_to_u=lambda x: x)
    seen_weights = []

    class _FakeReferee:
        def evaluate_run(self, u, lw, allow_over_cap=False):
            seen_weights.append(lw)
            return RunVerdict("ok", 200, {}, {}, 0, 0, None, "silent_fail", functional_means=np.zeros(1))

    # Single cloud with mild incremental weights: must still pass lw to referee.evaluate_run,
    # yet NEVER rubber-stamp diag_clean=True via Pareto k-hat.
    raw_inc = {
        "status": "ok",
        "draws": rng.normal(size=(1, 200, 2)),
        "log_weights": rng.normal(0.0, 0.2, size=200),
        "incremental_weights": True,
        "wall_seconds": 0.1,
        "evals": 1000,
    }
    row_inc = score_cell(raw_inc, receipt, _FakeReferee())
    assert seen_weights[-1] is raw_inc["log_weights"]
    assert row_inc["diag_clean"] is None
    assert "pareto_k" not in row_inc

    # 4 collapsed resampled clouds (log_weights=None): must flag diag_clean=False via R-hat.
    collapsed_clouds = np.stack([rng.normal(loc=float(c * 10.0), scale=0.2, size=(100, 2)) for c in range(4)])
    raw_multi = {
        "status": "ok",
        "draws": collapsed_clouds,
        "log_weights": None,
        "incremental_weights": True,
        "wall_seconds": 0.1,
        "evals": 4000,
    }
    row_multi = score_cell(raw_multi, receipt, _FakeReferee())
    assert row_multi["diag_clean"] is False
    # Missing diagnostics (diag_clean=None) never produces silent_fail; requires affirmative clean diagnostics.
    assert row_inc["verdict"]["reliability"] == "flagged"
    assert row_multi["verdict"]["reliability"] == "flagged"
    assert row_multi["max_rhat"] is not None and row_multi["max_rhat"] > 2.0

