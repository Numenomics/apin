"""Unit tests for the first-class `sbi` & `amortized` arenas, `sbibm` simulators, and peer adapters."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from apin_eval.baselines import (
    BaselineProtocolMetadata,
    BayesFlowBaselineAdapter,
    SBINPEBaselineAdapter,
    is_bayesflow_available,
    is_sbi_available,
)
from apin_eval.contracts import TaskContract, WorkloadSpec
from apin_eval.sbi import (
    AmortizedNPESolver,
    GenerativeFamily,
    PerDatasetSolver,
    PriorOnlyNegativeControl,
    build_amortized_families,
    build_sbi_families,
    evaluate_amortized_family,
    evaluate_sbi_family,
    format_sbi_report,
    make_bernoulli_glm_family,
    make_slcp_family,
    make_stochastic_sir_family,
    make_two_moons_family,
    meter_training,
)


# ---------------------------------------------------------------------------
# 1. sbibm-grade stochastic simulators: shapes, finiteness, determinism, speed
# ---------------------------------------------------------------------------


EXPECTED_SBIBM_SPECS = [
    ("two_moons", 2, 2),
    ("slcp", 5, 8),
    ("bernoulli_glm", 10, 10),
    ("stochastic_sir", 2, 10),
]


def test_build_sbi_families_exposes_all_four_sbibm_simulators() -> None:
    fams = build_sbi_families()
    specs = [(f.family_id, f.theta_dim, f.obs_dim) for f in fams]
    assert specs == EXPECTED_SBIBM_SPECS
    for fam in fams:
        assert fam.access == "simulator"
        assert fam.has_log_density is False
        assert fam.make_oracle is None
        assert fam.arena == "sbi"
        assert fam.task_contract(1000).leaderboard_view == "sbi"


@pytest.mark.parametrize(
    "factory,expected_id,theta_dim,obs_dim",
    [
        (make_two_moons_family, "two_moons", 2, 2),
        (make_slcp_family, "slcp", 5, 8),
        (make_bernoulli_glm_family, "bernoulli_glm", 10, 10),
        (make_stochastic_sir_family, "stochastic_sir", 2, 10),
    ],
)
def test_sbibm_simulator_shapes_finiteness_determinism_and_speed(
    factory: Any,
    expected_id: str,
    theta_dim: int,
    obs_dim: int,
) -> None:
    fam = factory()
    assert fam.family_id == expected_id
    assert fam.theta_dim == theta_dim
    assert fam.obs_dim == obs_dim
    assert fam.access == "simulator"
    assert fam.has_log_density is False

    # Determinism under np.random.Generator (batch and single)
    rng_a = np.random.default_rng(12345)
    rng_b = np.random.default_rng(12345)
    th_a = fam.sample_prior(64, rng_a)
    th_b = fam.sample_prior(64, rng_b)
    assert th_a.shape == (64, theta_dim)
    assert np.all(np.isfinite(th_a))
    np.testing.assert_array_equal(th_a, th_b)

    y_a = fam.simulate(th_a, rng_a)
    y_b = fam.simulate(th_b, rng_b)
    assert y_a.shape == (64, obs_dim)
    assert np.all(np.isfinite(y_a))
    np.testing.assert_array_equal(y_a, y_b)

    # Single-vector simulate path
    y_single = fam.simulate(th_a[0], np.random.default_rng(999))
    assert y_single.shape == (obs_dim,)
    assert np.all(np.isfinite(y_single))

    # Prior log density is finite on prior draws
    assert fam.prior_log_density is not None
    lp = fam.prior_log_density(th_a[0])
    assert np.isfinite(lp)

    # Fast simulation of N_sim = 10,000 pairs
    t0 = time.perf_counter()
    rng_fast = np.random.default_rng(2026)
    th_10k = fam.sample_prior(10_000, rng_fast)
    y_10k = fam.simulate(th_10k, rng_fast)
    dt = time.perf_counter() - t0
    assert th_10k.shape == (10_000, theta_dim)
    assert y_10k.shape == (10_000, obs_dim)
    assert np.all(np.isfinite(y_10k))
    assert dt < 5.0, f"{expected_id} took {dt:.2f}s to simulate 10,000 pairs"


@pytest.mark.parametrize("fam", build_sbi_families(), ids=lambda f: f.family_id)
def test_sbibm_simulators_are_informative_vs_prior_only_control(fam: GenerativeFamily) -> None:
    """Every `sbibm` simulator must be informative: posterior inference beats prior-only control."""
    prior_ctrl, art_prior = meter_training(PriorOnlyNegativeControl, fam, train_budget=0, seed=101)
    # Use PerDatasetSolver (local-linear ABC) on non-Gaussian multimodal tasks (two_moons, slcp)
    # and AmortizedNPESolver on smooth tasks — both must strictly beat prior-only control.
    solver_cls = PerDatasetSolver if fam.family_id in ("two_moons", "slcp") else AmortizedNPESolver
    budget = 0 if solver_cls is PerDatasetSolver else 1200
    solver, art_solver = meter_training(solver_cls, fam, train_budget=budget, seed=202)

    report = evaluate_sbi_family(
        fam,
        [(prior_ctrl, art_prior), (solver, art_solver)],
        n_eval=24,
        infer_budget=128,
        seed=303,
    )
    assert report.arena == "sbi"
    by_id = {r.method_id: r for r in report.method_reports}
    es_prior = by_id["prior_only_control"].mean_energy_score
    es_solver = by_id[solver.method_id].mean_energy_score
    assert es_solver < es_prior * 0.92, (
        f"{fam.family_id}: {solver.method_id} ES={es_solver:.4f} did not beat prior control ES={es_prior:.4f}"
    )

    # Local strata (Paper 12) + Modrak SBC diagnostics are populated
    rep_s = by_id[solver.method_id]
    strata_names = {st.stratum_name for st in rep_s.local_strata}
    assert strata_names == {"bulk", "tail_rare"}
    assert rep_s.worst_stratum_energy_score is not None
    assert rep_s.diag_sbc_quantity == "theta_l2_sq"
    assert 0.0 <= rep_s.diag_sbc_ks_stat <= 1.0

    md = format_sbi_report(report)
    assert "SBI Arena" in md
    assert "Worst Stratum ES" in md


# ---------------------------------------------------------------------------
# 2. Strict arena separation: sbi vs amortized
# ---------------------------------------------------------------------------


def test_sbi_and_amortized_contracts_are_strictly_separated() -> None:
    assert TaskContract("distribution", "simulator", WorkloadSpec.repeated(100)).leaderboard_view == "sbi"
    assert TaskContract("distribution", "blackbox", WorkloadSpec.repeated(100)).leaderboard_view == "amortized"
    assert TaskContract("distribution", "whitebox", WorkloadSpec.repeated(100)).leaderboard_view == "amortized"

    sbi_fam = make_two_moons_family()
    amort_fam = build_amortized_families()[0]

    m_prior, a_prior_sbi = meter_training(PriorOnlyNegativeControl, sbi_fam, train_budget=0, seed=1)
    _, a_prior_amort = meter_training(PriorOnlyNegativeControl, amort_fam, train_budget=0, seed=2)

    with pytest.raises(ValueError, match="simulator-only"):
        evaluate_sbi_family(amort_fam, [(m_prior, a_prior_amort)], n_eval=8, infer_budget=64, seed=3)

    with pytest.raises(ValueError, match="tractable-likelihood"):
        evaluate_amortized_family(sbi_fam, [(m_prior, a_prior_sbi)], n_eval=8, infer_budget=64, seed=4)


# ---------------------------------------------------------------------------
# 3. BayesFlow 2.0 & sbi NPE peer baseline adapters (availability + contract)
# ---------------------------------------------------------------------------


def _make_fake_bayesflow_module() -> Any:
    """Lightweight in-process mock matching BayesFlow 2.0 BasicWorkflow API."""

    class _FakeWorkflow:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.mean_ = None
            self.std_ = None

        def fit_offline(self, *, data: dict[str, np.ndarray], epochs: int, batch_size: int, verbose: int = 0, **kw: Any) -> None:
            th = np.asarray(data["theta"], dtype=np.float64)
            self.mean_ = np.mean(th, axis=0)
            self.std_ = np.std(th, axis=0) + 1e-3

        def sample(self, *, conditions: dict[str, np.ndarray], num_samples: int) -> dict[str, np.ndarray]:
            rng = np.random.default_rng(42)
            assert self.mean_ is not None and self.std_ is not None
            draws = self.mean_[None, :] + rng.normal(0.0, 0.25, size=(num_samples, self.mean_.size)) * self.std_[None, :]
            return {"theta": draws[None, :, :].astype(np.float32)}

    return SimpleNamespace(
        __version__="2.0.0-mock",
        networks=SimpleNamespace(
            CouplingFlow=lambda: ("coupling_flow",),
            FlowMatching=lambda: ("flow_matching",),
            DeepSet=lambda summary_dim=8: ("deepset", summary_dim),
        ),
        workflows=SimpleNamespace(BasicWorkflow=_FakeWorkflow),
    )


def _make_fake_sbi_and_torch_modules() -> tuple[Any, Any]:
    """Lightweight in-process mock matching `sbi.inference.NPE` + `torch` API."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakePosterior:
        def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
            self._mean = mean
            self._std = std

        def sample(self, sample_shape: tuple[int, ...], x: Any, show_progress_bars: bool = False) -> _FakeTensor:
            n = int(sample_shape[0])
            rng = np.random.default_rng(77)
            draws = self._mean[None, :] + rng.normal(0.0, 0.25, size=(n, self._mean.size)) * self._std[None, :]
            return _FakeTensor(draws)

    class _FakeNPE:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self._thetas: np.ndarray | None = None

        def append_simulations(self, theta: _FakeTensor, x: _FakeTensor) -> "_FakeNPE":
            self._thetas = theta.numpy().astype(np.float64)
            return self

        def train(self, **kwargs: Any) -> dict[str, np.ndarray]:
            assert self._thetas is not None
            return {
                "mean": np.mean(self._thetas, axis=0),
                "std": np.std(self._thetas, axis=0) + 1e-3,
            }

        def build_posterior(self, density_estimator: dict[str, np.ndarray]) -> _FakePosterior:
            return _FakePosterior(density_estimator["mean"], density_estimator["std"])

    fake_torch = SimpleNamespace(
        float32=np.float32,
        cuda=SimpleNamespace(is_available=lambda: False),
        as_tensor=lambda arr, dtype=None: _FakeTensor(np.asarray(arr, dtype=np.float32)),
    )
    fake_sbi = SimpleNamespace(
        __version__="0.23.0-mock",
        inference=SimpleNamespace(NPE=_FakeNPE, FMPE=_FakeNPE),
    )
    return fake_sbi, fake_torch


def test_adapter_availability_checks_return_bool() -> None:
    assert isinstance(is_bayesflow_available(), bool)
    assert isinstance(is_sbi_available(), bool)


def test_bayesflow_adapter_metered_lifecycle_and_metadata() -> None:
    fam = make_two_moons_family()
    adapter = BayesFlowBaselineAdapter(
        architecture="coupling_flow",
        epochs=2,
        batch_size=32,
        hardware_profile="gpu-T4",
        bayesflow_module=_make_fake_bayesflow_module(),
    )
    rng = np.random.default_rng(11)
    artifact = adapter.train(fam, train_budget_s=10.0, n_sim=128, rng=rng)
    assert artifact.provenance == "trained_under_meter"
    assert artifact.train_simulations == 128
    assert artifact.train_wall_seconds is not None and artifact.train_wall_seconds > 0.0
    assert artifact.family_id == "two_moons"

    y_obs = fam.simulate(fam.sample_prior(1, rng)[0], rng)
    res = adapter.infer(artifact, y_obs, n_draws=64, rng=rng)
    assert res.draws.shape == (64, fam.theta_dim)
    assert np.all(np.isfinite(res.draws))
    assert res.infer_wall_s >= 0.0
    assert isinstance(res.protocol, BaselineProtocolMetadata)
    meta = res.protocol.to_dict()
    assert meta["adapter"] == "bayesflow"
    assert meta["access_contract"] == "simulator"
    assert meta["package_version"] == "2.0.0-mock"
    extra = meta["extra"]
    assert isinstance(extra, dict)
    assert extra["n_sim"] == "128"
    assert "train_wall_s" in extra
    assert "infer_wall_s" in extra
    assert "backend" in extra

    # Integration with evaluate_sbi_family via as_repeated_method()
    wrapped = adapter.as_repeated_method(train_budget_s=10.0)
    rep = evaluate_sbi_family(fam, [(wrapped, artifact)], n_eval=6, infer_budget=64, seed=55)
    assert rep.arena == "sbi"
    assert rep.method_reports[0].method_id == "bayesflow2_coupling_flow"


def test_sbi_npe_adapter_metered_lifecycle_and_metadata() -> None:
    fam = make_slcp_family()
    fake_sbi, fake_torch = _make_fake_sbi_and_torch_modules()
    adapter = SBINPEBaselineAdapter(
        method_kind="npe",
        density_estimator="nsf",
        max_num_epochs=2,
        training_batch_size=32,
        hardware_profile="gpu-T4",
        sbi_module=fake_sbi,
        torch_module=fake_torch,
    )
    rng = np.random.default_rng(22)
    artifact = adapter.train(fam, train_budget_s=10.0, n_sim=128, rng=rng)
    assert artifact.provenance == "trained_under_meter"
    assert artifact.train_simulations == 128
    assert artifact.train_wall_seconds is not None and artifact.train_wall_seconds > 0.0
    assert artifact.family_id == "slcp"

    y_obs = fam.simulate(fam.sample_prior(1, rng)[0], rng)
    res = adapter.infer(artifact, y_obs, n_draws=64, rng=rng)
    assert res.draws.shape == (64, fam.theta_dim)
    assert np.all(np.isfinite(res.draws))
    assert res.infer_wall_s >= 0.0
    assert isinstance(res.protocol, BaselineProtocolMetadata)
    meta = res.protocol.to_dict()
    assert meta["adapter"] == "sbi"
    assert meta["access_contract"] == "simulator"
    assert meta["package_version"] == "0.23.0-mock"
    extra = meta["extra"]
    assert isinstance(extra, dict)
    assert extra["n_sim"] == "128"
    assert extra["backend"] == "torch:cpu"
    assert "train_wall_s" in extra
    assert "infer_wall_s" in extra

    # Integration with evaluate_sbi_family via as_repeated_method()
    wrapped = adapter.as_repeated_method(train_budget_s=10.0)
    rep = evaluate_sbi_family(fam, [(wrapped, artifact)], n_eval=6, infer_budget=64, seed=66)
    assert rep.arena == "sbi"
    assert rep.method_reports[0].method_id == "sbi_npe_nsf"
