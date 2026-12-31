"""Unit tests for Wave 0 PR W0-1: Bucket A fairness, JIT isolation, capability separation,
hardware profile hygiene, SimulationBudgetLedger, SbijaxPeerMethod, and unified adapters."""

from __future__ import annotations

import math
import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from apin_eval.baselines import BayesFlowBaselineAdapter, SBINPEBaselineAdapter
from apin_eval.contenders.prism_contender import PrismContender
from apin_eval.prism_eval import (
    BayesFlowPeerMethod,
    FrozenBankAbcBaseline,
    OraclePolishedMethodWrapper,
    SbijaxPeerMethod,
    SbiPeerMethod,
    build_prism_sbi_panel,
    evaluate_structured_panel_family,
    is_sbijax_available,
    make_bernoulli_glm_raw_structured,
    make_exchangeable_normal_varn_structured,
)
from apin_eval.sbi import RepeatedInferenceOutput, make_two_moons_family
from apin_eval.sbi_contracts import (
    SimulationBudgetLedger,
    assert_normalized_posterior_eligible,
    enforce_capability_output,
    pin_sbi_threads,
    resolve_hardware_profile,
)


def test_capability_separation_fail_closed_blocks_sample_only_models():
    sample_only = [
        BayesFlowPeerMethod(architecture="meanflow"),
        BayesFlowPeerMethod(architecture="flow_matching"),
        BayesFlowPeerMethod(architecture="diffusion"),
        BayesFlowPeerMethod(architecture="consistency"),
        SbiPeerMethod(method_kind="fmpe"),
        SbiPeerMethod(method_kind="npse"),
        SbiPeerMethod(method_kind="simformer"),
        SbijaxPeerMethod(method_kind="fmpe"),
        SbijaxPeerMethod(method_kind="npse"),
        FrozenBankAbcBaseline(),
    ]
    for m in sample_only:
        assert m.capability == "posterior_sampler"
        with pytest.raises(TypeError, match="posterior_sampler"):
            OraclePolishedMethodWrapper(m)
        with pytest.raises(TypeError, match="posterior_sampler"):
            assert_normalized_posterior_eligible(m)

    # Bijective / normalized estimators remain eligible
    for m in (
        BayesFlowPeerMethod(architecture="coupling_affine"),
        BayesFlowPeerMethod(architecture="coupling_spline"),
        SbiPeerMethod(method_kind="npe"),
        SbijaxPeerMethod(method_kind="npe"),
    ):
        assert m.capability == "normalized_posterior"
        wrapped = OraclePolishedMethodWrapper(m)
        assert wrapped.capability == "posterior_sampler"

    # A sample-only method emitting log_q_fn or log_q_batch must fail closed in _score
    class _RogueSampler:
        method_id = "rogue_sampler"
        capability = "posterior_sampler"

        def fit_from_bank(self, bank, rng):
            return {"d": bank.theta_dim}, bank.n_sim

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            return RepeatedInferenceOutput(
                draws=rng.uniform(-0.5, 0.5, size=(infer_budget, artifact.payload["d"])),
                log_q_fn=lambda th: 0.0,
            )

    with pytest.raises(ValueError, match="posterior_sampler"):
        evaluate_structured_panel_family(
            build_prism_sbi_panel()[0], [_RogueSampler()], n_sim=32, n_eval=4, n_draws=16, n_ref_cases=0
        )

    out_ok = RepeatedInferenceOutput(draws=np.zeros((4, 2)), log_q_fn=None)
    assert enforce_capability_output("posterior_sampler", out_ok, method_id="ok") is out_ok


def test_hardware_profile_hygiene_and_thread_pinning(monkeypatch):
    assert resolve_hardware_profile("cpu", cpu_cores_pinned=1) == "cpu-1"
    assert resolve_hardware_profile("cpu", cpu_cores_pinned=6) == "cpu-6"
    assert resolve_hardware_profile("cuda", gpu_name="NVIDIA GeForce RTX 5090") == "gpu-5090"
    assert resolve_hardware_profile("cuda", gpu_name="Tesla T4") == "gpu-T4"
    assert resolve_hardware_profile("cuda", gpu_name="NVIDIA L4") == "gpu-L4"

    # Never allow mislabeling CPU as GPU or GPU as CPU
    with pytest.raises(ValueError, match="cannot label a CPU run"):
        resolve_hardware_profile("cpu", override="gpu-T4")
    with pytest.raises(ValueError, match="cannot label a GPU run"):
        resolve_hardware_profile("cuda", override="cpu-1")

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    applied = pin_sbi_threads(1, set_xla=True, set_torch=False)
    assert applied["OMP_NUM_THREADS"] == "1"
    assert applied["RAYON_NUM_THREADS"] == "1"
    assert "--xla_cpu_multi_thread_eigen=false" in os.environ["XLA_FLAGS"]
    assert "intra_op_parallelism_threads=1" in os.environ["XLA_FLAGS"]


def test_simulation_budget_ledger_accounting():
    ledger = SimulationBudgetLedger(
        train=1500,
        val=200,
        selection=150,
        calibration=100,
        ood=50,
        low_fidelity=400,
        low_fidelity_cost_ratio=0.1,
    )
    assert ledger.total_simulations == 2000
    assert ledger.effective_simulations == pytest.approx(2040.0)
    ledger.validate_fixed_bank(2000)
    with pytest.raises(ValueError, match="!= bank n_sim"):
        ledger.validate_fixed_bank(1000)
    with pytest.raises(ValueError, match="non-negative int"):
        SimulationBudgetLedger(train=-1)


def test_a1_jit_isolation_and_a3_bayesflow_meanflow_fair_early_stopping(monkeypatch):
    seen_shapes: set[tuple[int, int]] = set()
    fit_records: dict[str, dict] = {}

    class Workflow:
        def __init__(self, **kwargs):
            self.opts = kwargs
            self.arch = kwargs["inference_network"]

        def fit_offline(self, *, data, validation_data, batch_size, epochs, verbose, callbacks):
            fit_records[self.arch] = {
                "batch_size": batch_size,
                "epochs": epochs,
                "early": callbacks[0],
            }
            self.dim = data["theta"].shape[1]

        def sample(self, *, conditions, num_samples):
            b = len(conditions["y"])
            key = (b, num_samples)
            if key not in seen_shapes:
                seen_shapes.add(key)
                time.sleep(0.035)  # Simulate one-time XLA JIT compile
            return {"theta": np.zeros((b, num_samples, self.dim))}

        def log_prob(self, *, data):
            return np.zeros(len(data["theta"]))

    nets = NS(
        CouplingFlow=lambda transform="affine": f"coupling_{transform}",
        FlowMatching=lambda: "flow_matching",
        DiffusionModel=lambda: "diffusion",
        StableConsistencyModel=lambda: "consistency",
        MeanFlow=lambda: "meanflow",
        SetTransformer=lambda: "set",
        TimeSeriesNetwork=lambda: "sequence",
    )
    monkeypatch.setitem(sys.modules, "bayesflow", NS(networks=nets, workflows=NS(BasicWorkflow=Workflow)))
    monkeypatch.setitem(
        sys.modules,
        "keras",
        NS(utils=NS(set_random_seed=lambda seed: None), callbacks=NS(Callback=object, EarlyStopping=dict)),
    )
    monkeypatch.setitem(sys.modules, "jax", NS(default_backend=lambda: "cpu"))
    monkeypatch.setenv("KERAS_BACKEND", "jax")

    methods = [
        BayesFlowPeerMethod(architecture="coupling_affine", cpu_cores_pinned=2),
        BayesFlowPeerMethod(architecture="flow_matching", cpu_cores_pinned=2),
        BayesFlowPeerMethod(architecture="consistency", cpu_cores_pinned=2),
        BayesFlowPeerMethod(architecture="meanflow", cpu_cores_pinned=2),
    ]
    _, rows = evaluate_structured_panel_family(
        build_prism_sbi_panel()[0], methods, n_sim=64, n_eval=5, n_draws=16, n_ref_cases=0
    )
    by_id = {r.method_id: r for r in rows}

    # A3: architecture-fair batch size, epochs, and early stopping
    assert fit_records["coupling_affine"]["batch_size"] == 32
    assert fit_records["coupling_affine"]["early"]["patience"] == 15
    assert fit_records["flow_matching"]["batch_size"] == 57 or fit_records["flow_matching"]["batch_size"] == 64
    assert fit_records["flow_matching"]["early"]["patience"] == 40
    assert fit_records["flow_matching"]["early"]["start_from_epoch"] == 25
    assert fit_records["consistency"]["epochs"] == 200
    assert fit_records["consistency"]["early"]["patience"] == 50
    assert fit_records["consistency"]["early"]["start_from_epoch"] == 40
    assert fit_records["meanflow"]["epochs"] == 200
    assert fit_records["meanflow"]["early"]["patience"] == 50

    # A1: JIT compile timed ONCE under t_jit_infer_s and NOT multiplied by K/n_eval!
    r_aff = by_id["bf_coupling_affine"]
    assert r_aff.t_jit_infer_s >= 0.05  # both (5, 16) and (1, 16) warmed
    assert r_aff.batch_infer_ms_per_obs < 10.0  # steady-state fast
    assert r_aff.single_obs_b1_ms < 15.0  # B=1 already warmed
    expected_k1000 = r_aff.train_wall_s + r_aff.t_jit_infer_s + 1000.0 * (r_aff.batch_infer_ms_per_obs / 1000.0)
    assert r_aff.total_wall_k1000_s == pytest.approx(expected_k1000, rel=1e-6)

    # Capability & hardware profile & ledger checks
    assert r_aff.capability == "normalized_posterior"
    assert r_aff.mean_heldout_log_q is not None
    assert r_aff.hardware_profile == "cpu-2"
    assert r_aff.max_rss_mb is not None and r_aff.max_rss_mb > 0.0
    assert r_aff.budget_ledger["total_simulations"] == 64
    assert by_id["bf_meanflow"].capability == "posterior_sampler"
    assert by_id["bf_meanflow"].mean_heldout_log_q is None


def test_a5_bernoulli_glm_raw_sequence_and_sbi_cnn_embedding(monkeypatch):
    sf = make_bernoulli_glm_raw_structured()
    assert sf.obs_kind == "sequence_1d"
    assert sf.item_dim == 1

    cnn_calls = []
    threads_set = []

    class Tensor(np.ndarray):
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    class Trainer:
        def __init__(self, **kwargs):
            self.opts = kwargs

        def append_simulations(self, theta, x=None, **kwargs):
            # Sequence CNN expects (batch, in_channels=1, seq_len=100)
            assert x.shape == (40, 1, 100)
            return self

        def train(self):
            return self

        def build_posterior(self, estimator):
            return estimator

        def sample_batched(self, shape, *, x, show_progress_bars, reject_outside_prior):
            assert x.shape[1:] == (1, 100)
            return np.zeros((*shape, len(x), 10)).view(Tensor)

        def log_prob_batched(self, theta, *, x, norm_posterior):
            return np.zeros(len(x)).view(Tensor)

    def cnn_embedding(input_shape, in_channels=1, num_layers=3, kernel_size=3, pool_kernel_size=2, output_dim=None):
        cnn_calls.append((input_shape, in_channels, num_layers, output_dim))
        return "cnn1d"

    def config(embedding_net=None, z_score_condition="independent"):
        assert embedding_net == "cnn1d"
        assert z_score_condition == "none"
        return embedding_net

    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(
            Tensor=Tensor,
            cuda=NS(is_available=lambda: False),
            manual_seed=lambda seed: None,
            set_num_threads=lambda n: threads_set.append(n),
            float32=np.float32,
            as_tensor=lambda a, dtype, device: a.view(Tensor),
        ),
    )
    monkeypatch.setitem(sys.modules, "sbi.inference", NS(NPE=Trainer, FMPE=Trainer))
    monkeypatch.setitem(sys.modules, "sbi.neural_nets", NS(ZukoNSFConfig=config, FlowMatchingConfig=config))
    monkeypatch.setitem(sys.modules, "sbi.neural_nets.embedding_nets", NS(CNNEmbedding=cnn_embedding))

    _, rows = evaluate_structured_panel_family(
        sf,
        [SbiPeerMethod(method_kind="npe", cpu_cores_pinned=2), SbiPeerMethod(method_kind="fmpe", cpu_cores_pinned=2)],
        n_sim=40,
        n_eval=4,
        n_draws=16,
        n_ref_cases=0,
    )
    assert len(cnn_calls) == 2
    assert cnn_calls[0][:2] == ((100,), 1)
    assert threads_set == [2, 2]
    assert rows[0].capability == "normalized_posterior" and rows[0].mean_heldout_log_q is not None
    assert rows[1].capability == "posterior_sampler" and rows[1].mean_heldout_log_q is None
    assert rows[0].hardware_profile == "cpu-2"


def test_sbijax_peer_method_mock_lifecycle(monkeypatch):
    assert isinstance(is_sbijax_available(), bool)
    warmed = []

    class FakeEstim:
        def __init__(self, model_fns, net):
            self.net = net

        def fit(self, key, *, data, n_iter=100, batch_size=32):
            self.dim = data["theta"].shape[1]
            return {"fitted": True}, {}

        def sample_posterior(self, key, params, y_obs, n_samples=16):
            warmed.append(n_samples)
            return {"theta": np.zeros((1, n_samples, self.dim))}, {}

        def log_prob(self, params, w, x):
            return np.zeros(len(w))

    fake_jax = NS(
        default_backend=lambda: "cpu",
        random=NS(PRNGKey=lambda s: s),
    )
    fake_jnp = NS(float32=np.float32, asarray=lambda a, dtype=None: np.asarray(a, dtype=np.float32))
    fake_sbijax = NS(
        NPE=FakeEstim,
        FMPE=FakeEstim,
        NPSE=FakeEstim,
        nn=NS(make_maf=lambda d: ("maf", d), make_cnf=lambda d: ("cnf", d), make_score_model=lambda d: ("score", d)),
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "sbijax", fake_sbijax)

    methods = [SbijaxPeerMethod(method_kind=k, cpu_cores_pinned=1) for k in ("npe", "fmpe", "npse")]
    _, rows = evaluate_structured_panel_family(
        make_exchangeable_normal_varn_structured(), methods, n_sim=40, n_eval=4, n_draws=16, n_ref_cases=0
    )
    assert [r.capability for r in rows] == ["normalized_posterior", "posterior_sampler", "posterior_sampler"]
    assert rows[0].mean_heldout_log_q is not None and math.isfinite(rows[0].mean_heldout_log_q)
    assert rows[1].mean_heldout_log_q is None and rows[2].mean_heldout_log_q is None
    assert all(r.out_of_support_rate == 0.0 and r.hardware_profile == "cpu-1" for r in rows)
    assert len(warmed) >= 3  # warmup + steady-state queries ran


def test_unified_legacy_adapters_meanflow_simformer_and_jit_isolation():
    fam = make_two_moons_family()
    rng = np.random.default_rng(123)
    sample_calls = 0

    class _FakeBFWorkflow:
        def __init__(self, **kw):
            self.kw = kw

        def fit_offline(self, *, data, epochs, batch_size, verbose=0, **kw):
            self.dim = data["theta"].shape[1]

        def sample(self, *, conditions, num_samples):
            nonlocal sample_calls
            sample_calls += 1
            return {"theta": np.zeros((1, num_samples, self.dim), dtype=np.float32)}

    fake_bf = NS(
        __version__="2.1.1-mock",
        networks=NS(MeanFlow=lambda: "meanflow"),
        workflows=NS(BasicWorkflow=_FakeBFWorkflow),
    )
    bf_ad = BayesFlowBaselineAdapter(architecture="meanflow", epochs=2, batch_size=32, bayesflow_module=fake_bf)
    assert bf_ad.capability == "posterior_sampler"
    art = bf_ad.train(fam, train_budget_s=5.0, n_sim=64, rng=rng)
    y_obs = fam.simulate(fam.sample_prior(1, rng)[0], rng)
    res = bf_ad.infer(art, y_obs, n_draws=32, rng=rng, isolate_jit=True)
    assert sample_calls == 2  # 1 JIT warmup + 1 timed steady-state call
    assert res.protocol.to_dict()["extra"]["capability"] == "posterior_sampler"
    assert res.protocol.hardware_profile == "cpu-1"

    # SBINPEBaselineAdapter: simformer + thread pinning + budget tracking
    pinned = []

    class _FakeT:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeSimformer:
        def __init__(self, **kw):
            self.kw = kw

        def append_simulations(self, joint):
            self.dim = len(self.kw["posterior_latent_idx"])
            return self

        def train(self, **kw):
            return self

        def build_posterior(self, est):
            return self

        def sample(self, shape, x, show_progress_bars=False):
            return _FakeT(np.zeros((int(shape[0]), self.dim), dtype=np.float32))

    fake_torch = NS(
        float32=np.float32,
        cuda=NS(is_available=lambda: False),
        set_num_threads=lambda n: pinned.append(n),
        as_tensor=lambda arr, dtype=None: _FakeT(arr),
    )
    fake_sbi = NS(__version__="0.28.1-mock", inference=NS(FlowMatchingSimformer=_FakeSimformer))
    sbi_ad = SBINPEBaselineAdapter(
        method_kind="simformer", cpu_cores_pinned=2, sbi_module=fake_sbi, torch_module=fake_torch
    )
    assert sbi_ad.capability == "posterior_sampler"
    s_art = sbi_ad.train(fam, train_budget_s=5.0, n_sim=64, rng=rng)
    s_res = sbi_ad.infer(s_art, y_obs, n_draws=32, rng=rng)
    assert pinned == [2]
    assert s_res.protocol.hardware_profile == "cpu-2"
    assert s_res.protocol.to_dict()["extra"]["within_train_budget"] == "true"


def test_prism_contender_reports_capability_ledger_and_profile(monkeypatch):
    monkeypatch.setenv("NUMENOMICS_PRISM_BACKEND", "python")
    p = PrismContender(polish_with_oracle=False, cpu_cores_pinned=2)
    assert p.effective_capability(has_oracle=False) == "normalized_posterior"
    p_or = PrismContender(polish_with_oracle=True, cpu_cores_pinned=2)
    assert p_or.effective_capability(has_oracle=False) == "normalized_posterior"
    assert p_or.effective_capability(has_oracle=True) == "posterior_sampler"
    _, rows = evaluate_structured_panel_family(
        build_prism_sbi_panel()[0], [p], n_sim=128, n_eval=4, n_draws=32, n_ref_cases=0
    )
    row = rows[0]
    assert row.capability == "normalized_posterior"
    assert row.hardware_profile == "cpu-2"
    assert row.max_rss_mb is not None and row.max_rss_mb > 0.0
    assert row.budget_ledger["total_simulations"] == 128
    assert row.budget_ledger["selection"] > 0 and row.budget_ledger["calibration"] > 0
