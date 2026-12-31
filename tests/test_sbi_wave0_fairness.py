"""Unit tests for Wave 0 PR W0-1: Bucket A fairness, JIT/compile isolation, capability separation,
hardware profile hygiene, thread pinning, RSS attribution, SimulationBudgetLedger, and unified adapters."""

from __future__ import annotations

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
    SbiPeerMethod,
    build_prism_amortized_panel,
    build_prism_sbi_panel,
    evaluate_structured_panel_family,
    make_bernoulli_glm_raw_structured,
    make_ricker_structured,
)
from apin_eval.sbi import AmortizedNPESolver, RepeatedInferenceOutput, make_two_moons_family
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
        FrozenBankAbcBaseline(),
    ]
    for m in sample_only:
        assert m.capability == "posterior_sampler"
        with pytest.raises(TypeError, match="posterior_sampler"):
            OraclePolishedMethodWrapper(m)
        with pytest.raises(TypeError, match="posterior_sampler"):
            assert_normalized_posterior_eligible(m)

    for m in (
        BayesFlowPeerMethod(architecture="coupling_affine"),
        BayesFlowPeerMethod(architecture="coupling_spline"),
        SbiPeerMethod(method_kind="npe"),
    ):
        assert m.capability == "normalized_posterior"
        wrapped = OraclePolishedMethodWrapper(m)
        assert wrapped.capability == "posterior_sampler"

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


def test_hardware_profile_hygiene_whole_tokens_and_thread_pinning(monkeypatch):
    assert resolve_hardware_profile("cpu", cpu_cores_pinned=1) == "cpu-1"
    assert resolve_hardware_profile("cpu", cpu_cores_pinned=6) == "cpu-6"
    assert resolve_hardware_profile("cuda", gpu_name="NVIDIA GeForce RTX 5090") == "gpu-5090"
    assert resolve_hardware_profile("cuda", gpu_name="Tesla T4") == "gpu-T4"
    assert resolve_hardware_profile("cuda", gpu_name="NVIDIA L4") == "gpu-L4"
    # Whole-token matching: L40S != L4, T400 != T4
    assert resolve_hardware_profile("cuda", gpu_name="NVIDIA L40S") == "gpu-L40S"
    assert resolve_hardware_profile("cuda", gpu_name="NVIDIA T400") == "gpu-unknown"

    # Reject overrides contradicting detected hardware
    with pytest.raises(ValueError, match="cannot label a CPU run"):
        resolve_hardware_profile("cpu", override="gpu-T4")
    with pytest.raises(ValueError, match="cannot label a GPU run"):
        resolve_hardware_profile("cuda", override="cpu-1")
    with pytest.raises(ValueError, match="contradicts detected GPU"):
        resolve_hardware_profile("cuda", gpu_name="NVIDIA GeForce RTX 5090", override="gpu-T4")
    with pytest.raises(ValueError, match="contradicts detected CPU cores"):
        resolve_hardware_profile("cpu", cpu_cores_pinned=8, override="cpu-1")

    # Switching pin_sbi_threads from 1 -> 6 replaces XLA_FLAGS cleanly (no stale single-thread flag)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    applied_1 = pin_sbi_threads(1, set_xla=True, set_torch=False)
    assert applied_1["OMP_NUM_THREADS"] == "1"
    assert "--xla_cpu_multi_thread_eigen=false" in os.environ["XLA_FLAGS"]
    assert "intra_op_parallelism_threads=1" in os.environ["XLA_FLAGS"]

    applied_6 = pin_sbi_threads(6, set_xla=True, set_torch=False)
    assert applied_6["OMP_NUM_THREADS"] == "6"
    assert "--xla_cpu_multi_thread_eigen=false" not in os.environ["XLA_FLAGS"]
    assert "--xla_cpu_multi_thread_eigen=true" in os.environ["XLA_FLAGS"]
    assert "intra_op_parallelism_threads=6" in os.environ["XLA_FLAGS"]


def test_simulation_budget_ledger_accounting_and_npe_split():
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

    _, rows = evaluate_structured_panel_family(
        build_prism_sbi_panel()[0], [AmortizedNPESolver()], n_sim=100, n_eval=4, n_draws=16, n_ref_cases=0
    )
    assert rows[0].budget_ledger["train"] == 80
    assert rows[0].budget_ledger["calibration"] == 20
    assert rows[0].budget_ledger["total_simulations"] == 100


def test_a1_jit_cold_minus_warm_and_jax_monitoring_compile_subtraction(monkeypatch):
    seen_shapes: set[tuple[int, int]] = set()
    fit_records: dict[str, dict] = {}
    listeners: list = []

    def reg(fn):
        listeners.append(fn)

    def unreg(fn):
        if fn in listeners:
            listeners.remove(fn)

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
            key = (self.arch, b, num_samples)
            if self.arch == "flow_matching":
                # Simulate BayesFlow 2.1.1 per-call XLA recompile reported via jax.monitoring
                time.sleep(0.03)
                for fn in listeners:
                    fn("/jax/core/compile/backend_compile_duration_usec", 0.028)
            elif key not in seen_shapes:
                seen_shapes.add(key)
                time.sleep(0.04)  # One-time cold compile
            else:
                time.sleep(0.005)  # Steady-state warm execution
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
    fake_jax = NS(
        default_backend=lambda: "cpu",
        monitoring=NS(
            register_event_duration_secs_listener=reg,
            unregister_event_duration_secs_listener=unreg,
        ),
    )
    monkeypatch.setitem(sys.modules, "bayesflow", NS(networks=nets, workflows=NS(BasicWorkflow=Workflow)))
    monkeypatch.setitem(
        sys.modules,
        "keras",
        NS(utils=NS(set_random_seed=lambda seed: None), callbacks=NS(Callback=object, EarlyStopping=dict)),
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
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
    assert fit_records["flow_matching"]["early"]["patience"] == 40
    assert fit_records["flow_matching"]["early"]["start_from_epoch"] == 25
    assert fit_records["consistency"]["epochs"] == 200
    assert fit_records["consistency"]["early"]["patience"] == 50
    assert fit_records["consistency"]["early"]["start_from_epoch"] == 40
    assert fit_records["meanflow"]["epochs"] == 200

    # P1-3: t_jit_infer_s is cold-minus-warm (does NOT include warm execution or B=1 compile)
    r_aff = by_id["bf_coupling_affine"]
    assert 0.02 <= r_aff.t_jit_infer_s < 0.06
    assert r_aff.batch_infer_ms_per_obs < 5.0
    assert r_aff.single_obs_b1_ms < 15.0
    expected_k1000 = r_aff.train_wall_s + r_aff.t_jit_infer_s + 1000.0 * (r_aff.batch_infer_ms_per_obs / 1000.0)
    assert r_aff.total_wall_k1000_s == pytest.approx(expected_k1000, rel=1e-6)

    # P1-1: per-call XLA recompile on flow_matching is subtracted from steady-state ms/obs and charged ONCE
    r_fm = by_id["bf_flow_matching"]
    assert r_fm.t_jit_infer_s >= 0.025
    assert r_fm.batch_infer_ms_per_obs < 4.0  # (0.03 - 0.028)/5 * 1000 ~ 0.4ms, NOT 6ms!
    assert r_fm.capability == "posterior_sampler"
    assert r_fm.mean_heldout_log_q is None

    # Honest process_peak_rss_mb vs method_peak_rss_mb
    assert r_aff.process_peak_rss_mb is not None and r_aff.process_peak_rss_mb > 0.0
    assert r_aff.method_peak_rss_mb is None
    assert r_aff.hardware_profile == "cpu-2"
    assert by_id["bf_meanflow"].capability == "posterior_sampler"
    assert by_id["bf_meanflow"].mean_heldout_log_q is None


def test_p1_2_oracle_polisher_warmup_warms_density_kernels():
    log_prob_calls = []

    class _TrackedNormalizedMethod:
        method_id = "tracked_norm"
        capability = "normalized_posterior"

        def fit_from_bank(self, bank, rng):
            return {"d": bank.theta_dim}, bank.n_sim

        def infer_batch(self, artifact, family, ys, oracles, infer_budget, rng):
            d = artifact.payload["d"]
            return [
                RepeatedInferenceOutput(
                    draws=rng.normal(size=(infer_budget, d)),
                    log_q_fn=lambda x: float(-0.5 * (x @ x)),
                )
                for _ in ys
            ]

        def log_prob_batch(self, artifact, ys, theta):
            log_prob_calls.append(len(theta))
            return -0.5 * np.sum(theta * theta, axis=1)

        def warmup_infer(self, artifact, family, ys, oracles, infer_budget, rng):
            _ = self.infer_batch(artifact, family, ys, oracles, infer_budget, rng)

    wrapper = OraclePolishedMethodWrapper(_TrackedNormalizedMethod())
    sf = build_prism_amortized_panel()[0]
    rng = np.random.default_rng(7)
    ys = sf.base.simulate(sf.base.sample_prior(2, rng), rng)
    oracles = [sf.base.make_oracle(y) for y in ys]
    from apin_eval.prism_eval import build_shared_simulation_bank
    from apin_eval.sbi import FrozenArtifact

    bank = build_shared_simulation_bank(sf, 32, 7)
    payload, used = wrapper.fit_from_bank(bank, rng)
    art = FrozenArtifact(wrapper.method_id, sf.family_id, "trained_under_meter", 0.01, used, payload)
    wrapper.warmup_infer(art, sf.base, ys, oracles, 32, rng)
    # Warmup MUST invoke log_prob_batch inside the polisher before timed scoring begins
    assert len(log_prob_calls) >= 1 and log_prob_calls[0] >= 128


def test_a5_bernoulli_glm_stays_dense_and_sbi_cnn_preserves_zscore(monkeypatch):
    # Stimulus matrix X is fixed & unobserved, so bernoulli_glm_raw stays obs_kind="dense".
    glm = make_bernoulli_glm_raw_structured()
    assert glm.obs_kind == "dense"

    # True sequence_1d family (Ricker chaotic counts) gets CNNEmbedding with num_conv_layers
    # and MUST NOT disable z_score_condition!
    ricker = make_ricker_structured()
    assert ricker.obs_kind == "sequence_1d"

    cnn_calls = []
    threads_set = []
    zscore_seen = []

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
            assert x.shape == (40, 1, 50)
            return self

        def train(self):
            return self

        def build_posterior(self, estimator):
            return estimator

        def sample_batched(self, shape, *, x, show_progress_bars, reject_outside_prior):
            assert x.shape[1:] == (1, 50)
            return np.zeros((*shape, len(x), 3)).view(Tensor)

        def log_prob_batched(self, theta, *, x, norm_posterior):
            return np.zeros(len(x)).view(Tensor)

    def cnn_embedding(
        input_shape,
        in_channels=1,
        num_conv_layers=3,
        kernel_size=3,
        pool_kernel_size=2,
        output_dim=None,
    ):
        cnn_calls.append((input_shape, in_channels, num_conv_layers, output_dim))
        return "cnn1d"

    def config(embedding_net=None, z_score_condition="independent"):
        zscore_seen.append(z_score_condition)
        assert embedding_net == "cnn1d"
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
        ricker,
        [SbiPeerMethod(method_kind="npe", cpu_cores_pinned=2), SbiPeerMethod(method_kind="fmpe", cpu_cores_pinned=2)],
        n_sim=40,
        n_eval=4,
        n_draws=16,
        n_ref_cases=0,
    )
    assert len(cnn_calls) == 2
    assert cnn_calls[0][:3] == ((50,), 1, 3)  # num_conv_layers actually passed!
    assert zscore_seen == ["independent", "independent"]  # NOT disabled!
    assert threads_set == [2, 2]
    assert rows[0].capability == "normalized_posterior" and rows[0].mean_heldout_log_q is not None
    assert rows[1].capability == "posterior_sampler" and rows[1].mean_heldout_log_q is None
    assert rows[0].hardware_profile == "cpu-2"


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
    assert sample_calls == 2
    assert res.protocol.to_dict()["extra"]["capability"] == "posterior_sampler"
    assert res.protocol.hardware_profile == "cpu-1"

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
    assert row.process_peak_rss_mb is not None and row.process_peak_rss_mb > 0.0
    assert row.method_peak_rss_mb is None
    assert row.budget_ledger["total_simulations"] == 128
    assert row.budget_ledger["selection"] > 0 and row.budget_ledger["calibration"] > 0


def test_prism_ffi_nested_set_schema_kind_3_and_graceful_fallback(monkeypatch):
    import ctypes
    import apin_eval.contenders.prism_contender as pc
    from apin_eval.contenders.prism_contender import ParamBound, _PrismFFI, _RustPrismHandle

    seen_codes: list[int] = []
    freed_models: list[int] = []
    mode = {"behavior": "accept_3"}

    class _FakeLib:
        numenomics_prism_fit_dense = staticmethod(lambda *a: 0)
        numenomics_prism_sample_dense = staticmethod(lambda *a: 0)
        numenomics_prism_log_prob_dense = staticmethod(lambda *a: 0)
        numenomics_prism_free = staticmethod(lambda ptr: freed_models.append(int(ptr.value or 0)))
        numenomics_prism_sample_sets = staticmethod(lambda *a: 0)
        numenomics_prism_log_prob_sets = staticmethod(lambda *a: 0)

        def numenomics_prism_fit_sets(
            self,
            schema_code,
            flat,
            offsets,
            n_train,
            item_dim,
            th,
            d_theta,
            kinds,
            lo,
            hi,
            cfg_bytes,
            seed,
            out_model,
            out_summ,
            out_err,
        ):
            code = int(schema_code.value)
            seen_codes.append(code)
            if code == 3 and mode["behavior"] == "reject_3_legacy":
                return -9
            if code == 3 and mode["behavior"] == "reject_3_near_miss_30":
                out_model._obj.value = 0x5678  # verify partial output is freed before raising
                return -9
            if code == 3 and mode["behavior"] == "reject_3_rc0_null":
                out_model._obj.value = 0
                return 0
            if code == 3 and mode["behavior"] == "reject_3_runtime":
                return -6
            out_model._obj.value = 0x1234
            return 0

    fake_lib = _FakeLib()
    # Stub attribute assignment for ctypes argtypes/restype on fake methods
    for name in (
        "numenomics_prism_fit_dense",
        "numenomics_prism_sample_dense",
        "numenomics_prism_log_prob_dense",
        "numenomics_prism_free",
        "numenomics_prism_fit_sets",
        "numenomics_prism_sample_sets",
        "numenomics_prism_log_prob_sets",
    ):
        fn = getattr(fake_lib, name)
        wrapper = type("_Fn", (), {"__call__": staticmethod(fn)})()
        setattr(fake_lib, name, wrapper)

    def _fake_consume_error(lib, err):
        b = mode["behavior"]
        if b == "reject_3_legacy":
            return "invalid schema_kind 3 in numenomics_prism_fit_sets"
        if b == "reject_3_near_miss_30":
            return "invalid schema_kind 30 in numenomics_prism_fit_sets"
        if b == "reject_3_rc0_null":
            return "null handle returned"
        return "numerical failure inside nested fit"

    monkeypatch.setattr(pc._native, "consume_error", _fake_consume_error)
    monkeypatch.setattr(pc._native, "take_string", lambda lib, ptr: '{"ok": true}')

    ffi = _PrismFFI(fake_lib)
    ys = [np.array([[0.0, 1.0], [1.0, -0.5]], dtype=np.float64) for _ in range(4)]
    th = np.zeros((4, 2), dtype=np.float64)
    bounds = (ParamBound(), ParamBound())

    # 1. Native schema_kind=3 succeeds on first call.
    h1 = _RustPrismHandle(ffi, obs_kind="nested_set", item_dim=2, ys_list=ys, thetas=th, bounds=bounds, config_json=None, seed=1)
    assert seen_codes == [3]
    assert h1.summary == {"ok": True}

    # 2. Legacy library rejecting schema_kind=3 gracefully falls back to schema_kind=1.
    seen_codes.clear()
    mode["behavior"] = "reject_3_legacy"
    _RustPrismHandle(ffi, obs_kind="nested_set", item_dim=2, ys_list=ys, thetas=th, bounds=bounds, config_json=None, seed=1)
    assert seen_codes == [3, 1]

    # 3. Near-miss "invalid schema_kind 30" MUST NOT fallback and MUST free partial model output.
    seen_codes.clear()
    freed_models.clear()
    mode["behavior"] = "reject_3_near_miss_30"
    with pytest.raises(RuntimeError, match="invalid schema_kind 30"):
        _RustPrismHandle(ffi, obs_kind="nested_set", item_dim=2, ys_list=ys, thetas=th, bounds=bounds, config_json=None, seed=1)
    assert seen_codes == [3]
    assert 0x5678 in freed_models

    # 4. rc == 0 with null model MUST NOT fallback.
    seen_codes.clear()
    mode["behavior"] = "reject_3_rc0_null"
    with pytest.raises(RuntimeError, match="null handle returned"):
        _RustPrismHandle(ffi, obs_kind="nested_set", item_dim=2, ys_list=ys, thetas=th, bounds=bounds, config_json=None, seed=1)
    assert seen_codes == [3]

    # 5. Real runtime failure on schema_kind=3 MUST fail closed (no silent fallback!).
    seen_codes.clear()
    mode["behavior"] = "reject_3_runtime"
    with pytest.raises(RuntimeError, match="numerical failure inside nested fit"):
        _RustPrismHandle(ffi, obs_kind="nested_set", item_dim=2, ys_list=ys, thetas=th, bounds=bounds, config_json=None, seed=1)
    assert seen_codes == [3]


def test_prism_ffi_prior_shift_resample_validation_and_dispatch():
    import ctypes
    from apin_eval.contenders.prism_contender import _PrismFFI

    calls = []

    def _prior_shift(cand, lr, n_cand, d_th, n_out, seed, out_draws, out_ess, out_k, out_err):
        calls.append((int(n_cand), int(d_th), int(n_out), int(seed.value)))
        assert ctypes.addressof(cand.contents) % 8 == 0
        assert ctypes.addressof(lr.contents) % 8 == 0
        for i in range(int(n_out) * int(d_th)):
            out_draws[i] = float(i)
        out_ess[0] = 42.5
        out_k[0] = 0.25
        return 0

    class _FakeLib:
        pass

    fake_lib = _FakeLib()
    for name in (
        "numenomics_prism_fit_dense",
        "numenomics_prism_sample_dense",
        "numenomics_prism_log_prob_dense",
        "numenomics_prism_free",
    ):
        setattr(fake_lib, name, type("_Fn", (), {"__call__": staticmethod(lambda *a: 0)})())
    setattr(fake_lib, "numenomics_prism_prior_shift_resample", type("_Fn", (), {"__call__": staticmethod(_prior_shift)})())

    ffi = _PrismFFI(fake_lib)
    assert ffi.has_prior_shift is True
    # Construct deliberately unaligned float64 buffers to verify ALIGNED requirement copies safely.
    raw_c = np.zeros(16 * 3 * 8 + 1, dtype=np.uint8)
    unaligned_cand = np.ndarray((16, 3), dtype=np.float64, buffer=raw_c[1:])
    raw_lr = np.zeros(16 * 8 + 1, dtype=np.uint8)
    unaligned_lr = np.ndarray((16,), dtype=np.float64, buffer=raw_lr[1:])
    assert not unaligned_cand.flags.aligned and not unaligned_lr.flags.aligned

    draws, ess, k_hat = ffi.prior_shift_resample(unaligned_cand, unaligned_lr, n_out=8, seed=77)
    assert calls == [(16, 3, 8, 77)]
    assert draws.shape == (8, 3) and ess == 42.5 and k_hat == 0.25
    with pytest.raises(ValueError, match="mismatches"):
        ffi.prior_shift_resample(np.zeros((16, 3)), np.zeros(10), n_out=8, seed=77)
