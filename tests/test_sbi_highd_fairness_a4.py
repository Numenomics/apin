from __future__ import annotations

import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

from apin_eval.prism_eval import (
    BayesFlowPeerMethod,
    ParamBound,
    ScalingSkipError,
    SbiPeerMethod,
    SharedSimulationBank,
    StructuredFamily,
    _reference_scores,
    build_robustness_test_banks,
    build_shared_test_bank,
)
from apin_eval.sbi import GenerativeFamily


def _make_dummy_bank(
    theta_dim: int,
    obs_dim: int,
    *,
    obs_kind: str = "dense",
    item_dim: int = 1,
    n_sim: int = 64,
    variable_n: bool = False,
) -> SharedSimulationBank:
    rng = np.random.default_rng(7)
    thetas = rng.normal(size=(n_sim, theta_dim))
    if variable_n:
        ys_sets = tuple(rng.normal(size=(20, item_dim)) for _ in range(n_sim))
        ys_dense = np.stack(ys_sets, axis=0)
        ys_fixed = rng.normal(size=(n_sim, item_dim * 2))
    else:
        ys_sets = None
        ys_dense = rng.normal(size=(n_sim, obs_dim))
        ys_fixed = ys_dense
    return SharedSimulationBank(
        family_id=f"dummy_{theta_dim}d",
        param_bounds=(ParamBound(),) * theta_dim,
        obs_kind=obs_kind,  # type: ignore[arg-type]
        item_dim=item_dim,
        thetas=thetas,
        ys_dense=ys_dense,
        ys_fixed=ys_fixed,
        _sets=ys_sets,
    )


def test_reference_scores_scales_sw1_projections_at_high_d() -> None:
    seen: list[int] = []
    from apin_eval import prism_eval

    orig_sw1 = prism_eval.sliced_wasserstein_w1

    def spy_sw1(ref_draws, cand_draws, rng, n_projections=64):
        seen.append(n_projections)
        return orig_sw1(ref_draws, cand_draws, rng, n_projections=n_projections)

    rng = np.random.default_rng(123)
    with patch.object(prism_eval, "sliced_wasserstein_w1", side_effect=spy_sw1):
        ref_lo = rng.normal(size=(40, 16))
        _reference_scores(ref_lo, ref_lo.copy(), np.full(40, 1.0 / 40.0), rng)
        ref_hi = rng.normal(size=(40, 128))
        _reference_scores(ref_hi, ref_hi.copy(), np.full(40, 1.0 / 40.0), rng)
    assert seen == [64, 256]


def test_structural_misspec_scenario_uses_misspecified_simulator_and_attaches_working_refs() -> None:
    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(size=(n, 2))

    def sim_clean(th: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return th + 0.1 * rng.normal(size=th.shape)

    def sim_misspec(th: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return 1.2 * th + 5.0 + 0.1 * rng.normal(size=th.shape)

    def ref_post(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.broadcast_to(y, (n, 2)) + 0.05 * rng.normal(size=(n, 2))

    gf = GenerativeFamily(
        family_id="demo_misspec",
        access="simulator",
        theta_dim=2,
        obs_dim=2,
        sample_prior=sample_prior,
        simulate=sim_clean,
    )
    sf = StructuredFamily(
        base=gf,
        param_bounds=(ParamBound(), ParamBound()),
        reference_posterior=ref_post,
        ref_tier="analytical",
        misspecified_simulate=sim_misspec,
    )
    tb = build_shared_test_bank(sf, n_eval=6, n_draws=12, n_ref_cases=3, seed=42, scenario="structural_misspec")
    assert tb.scenario == "structural_misspec"
    assert tb.test_ys.shape == (6, 2)
    assert float(np.mean(tb.test_ys)) > 2.5
    assert len(tb.ref_posteriors) == 3
    assert tb.ref_posteriors[0].shape == (12, 2)

    banks = build_robustness_test_banks(sf, n_eval=4, n_draws=8, n_ref_cases=2, seed=42)
    assert "structural_misspec" in [b.scenario for b in banks]

    sf_no_misspec = StructuredFamily(base=gf, param_bounds=(ParamBound(), ParamBound()))
    with pytest.raises(ValueError, match="misspecified_simulate"):
        build_shared_test_bank(sf_no_misspec, 4, 8, 2, 42, scenario="structural_misspec")

    # Shape mismatch from misspecified_simulate must fail closed instead of silently reshaping
    sf_bad_shape = StructuredFamily(
        base=gf,
        param_bounds=(ParamBound(), ParamBound()),
        misspecified_simulate=lambda th, rng: np.zeros((len(th), 5)),
    )
    with pytest.raises(ValueError, match="expected"):
        build_shared_test_bank(sf_bad_shape, 4, 8, 0, 42, scenario="structural_misspec")


def test_sbi_peer_high_d_trial_net_npe_cap_and_simformer_scaling_guards() -> None:
    recorded: dict[str, object] = {}

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.manual_seed = lambda seed: None
    fake_torch.as_tensor = lambda arr, dtype=None, device=None: FakeTensor(arr)

    class FakeZukoNSFConfig:
        def __init__(
            self,
            *,
            embedding_net=None,
            z_score_condition="independent",
            hidden_features=50,
            num_transforms=5,
            num_bins=8,
            **kwargs,
        ):
            if "bins" in kwargs:
                raise TypeError("got multiple values for keyword argument 'bins'")
            recorded["zuko_cfg"] = {
                "embedding_net": embedding_net,
                "z_score_condition": z_score_condition,
                "hidden_features": hidden_features,
                "num_transforms": num_transforms,
                "num_bins": num_bins,
                "extra_kwargs": dict(kwargs),
            }

    class FakePermInv:
        def __init__(self, *, trial_net, trial_net_output_dim=20):
            recorded["trial_net_output_dim"] = trial_net_output_dim

    class FakeFC:
        def __init__(self, *, input_dim):
            self.input_dim = input_dim

    class FakeEstimator:
        pass

    class FakePosterior:
        def sample_batched(self, shape, x, show_progress_bars=False, reject_outside_prior=False):
            return FakeTensor(np.zeros((shape[0], len(x._arr), 2), dtype=np.float32))

    class FakeInference:
        def __init__(self, **kwargs):
            recorded["inf_kwargs"] = kwargs

        def append_simulations(self, *args, **kwargs):
            pass

        def train(self, **kwargs):
            recorded["train_kwargs"] = kwargs
            return FakeEstimator()

        def build_posterior(self, est):
            return FakePosterior()

    fake_sbi = types.ModuleType("sbi")
    fake_inf = types.ModuleType("sbi.inference")
    fake_inf.NPE = FakeInference
    fake_inf.FlowMatchingSimformer = FakeInference
    fake_nets = types.ModuleType("sbi.neural_nets")
    fake_nets.ZukoNSFConfig = FakeZukoNSFConfig
    fake_emb = types.ModuleType("sbi.neural_nets.embedding_nets")
    fake_emb.PermutationInvariantEmbedding = FakePermInv
    fake_emb.FCEmbedding = FakeFC

    fake_mods = {
        "torch": fake_torch,
        "sbi": fake_sbi,
        "sbi.inference": fake_inf,
        "sbi.neural_nets": fake_nets,
        "sbi.neural_nets.net_builders": fake_nets,
        "sbi.neural_nets.embedding_nets": fake_emb,
    }
    with patch.dict(sys.modules, fake_mods):
        # 1. Nested set 128D lifts trial_net_output_dim from 20 -> 128
        bank_128 = _make_dummy_bank(128, 80, obs_kind="nested_set", item_dim=4, variable_n=True)
        w128 = np.zeros((bank_128.n_sim, 128), dtype=np.float32)
        SbiPeerMethod(method_kind="npe")._fit(bank_128, w128, np.random.default_rng(1))
        assert recorded["trial_net_output_dim"] == 128

        # 2. Dense 256D caps NPE spline num_bins=6 (never passes duplicate bins) and hidden_features=256
        bank_256 = _make_dummy_bank(256, 128, obs_kind="dense")
        w256 = np.zeros((bank_256.n_sim, 256), dtype=np.float32)
        SbiPeerMethod(method_kind="npe")._fit(bank_256, w256, np.random.default_rng(2))
        assert recorded["zuko_cfg"]["num_bins"] == 6  # type: ignore[index]
        assert recorded["zuko_cfg"]["extra_kwargs"] == {}  # type: ignore[index]
        assert recorded["zuko_cfg"]["hidden_features"] == 256  # type: ignore[index]

        # 3. Simformer at T=512 uses batch floor 16 and observation_chunk=1
        bank_sf = _make_dummy_bank(256, 256, obs_kind="dense", n_sim=100)
        w_sf = np.zeros((bank_sf.n_sim, 256), dtype=np.float32)
        payload = SbiPeerMethod(method_kind="simformer", max_simformer_tokens=768)._fit(
            bank_sf, w_sf, np.random.default_rng(3)
        )
        assert recorded["train_kwargs"]["training_batch_size"] == 16  # type: ignore[index]
        assert payload["observation_chunk"] == 1

        # 4. Simformer at T=1024 raises ScalingSkipError with status="skipped_oom_scaling"
        bank_1024 = _make_dummy_bank(512, 512, obs_kind="dense", n_sim=32)
        w_1024 = np.zeros((bank_1024.n_sim, 512), dtype=np.float32)
        with pytest.raises(ScalingSkipError) as exc_info:
            SbiPeerMethod(method_kind="simformer", max_simformer_tokens=768)._fit(
                bank_1024, w_1024, np.random.default_rng(4)
            )
        assert exc_info.value.status == "skipped_oom_scaling"


def test_bayesflow_peer_high_d_summary_dim_caps_and_chunked_sampling() -> None:
    recorded: dict[str, object] = {"sample_chunks": []}

    class FakeCouplingFlow:
        def __init__(
            self,
            *,
            transform="affine",
            depth=6,
            subnet_kwargs=None,
            transform_kwargs=None,
            **kwargs,
        ):
            if "bins" in kwargs:
                raise ValueError("Unrecognized keyword argument: 'bins'")
            recorded["net"] = {
                "transform": transform,
                "depth": depth,
                "transform_kwargs": transform_kwargs,
                "subnet_kwargs": subnet_kwargs,
                "extra_kwargs": dict(kwargs),
            }

    class FakeSetTransformer:
        def __init__(self, *, summary_dim=32):
            recorded["set_summary_dim"] = summary_dim

    class FakeTimeSeriesNetwork:
        def __init__(self, *, summary_dim=32):
            recorded["seq_summary_dim"] = summary_dim

    class FakeWorkflow:
        def __init__(self, **kwargs):
            recorded["workflow_kwargs"] = kwargs

        def fit_offline(self, **kwargs):
            pass

        def sample(self, *, conditions, num_samples):
            n_obs = len(conditions["y"])
            recorded["sample_chunks"].append(n_obs)  # type: ignore[union-attr]
            return {"theta": np.zeros((n_obs, num_samples, 256), dtype=np.float32)}

    class FakeCallback:
        pass

    fake_bf = types.ModuleType("bayesflow")
    fake_bf.networks = types.SimpleNamespace(
        CouplingFlow=FakeCouplingFlow,
        SetTransformer=FakeSetTransformer,
        TimeSeriesNetwork=FakeTimeSeriesNetwork,
        DeepSet=FakeSetTransformer,
    )
    fake_bf.workflows = types.SimpleNamespace(BasicWorkflow=FakeWorkflow)
    fake_keras = types.ModuleType("keras")
    fake_keras.backend = types.SimpleNamespace(backend=lambda: "jax")
    fake_keras.utils = types.SimpleNamespace(set_random_seed=lambda s: None)
    fake_keras.callbacks = types.SimpleNamespace(
        Callback=FakeCallback,
        EarlyStopping=lambda **kw: kw,
    )
    fake_jax = types.ModuleType("jax")
    fake_jax.default_backend = lambda: "cpu"

    with patch.dict(sys.modules, {"bayesflow": fake_bf, "keras": fake_keras, "jax": fake_jax}):
        # 1. Nested set 128D sets summary_dim=128
        bank_128 = _make_dummy_bank(128, 80, obs_kind="nested_set", item_dim=4, variable_n=True)
        w128 = np.zeros((bank_128.n_sim, 128), dtype=np.float32)
        BayesFlowPeerMethod(architecture="coupling_affine")._fit(bank_128, w128, np.random.default_rng(1))
        assert recorded["set_summary_dim"] == 128

        # 2. Sequence 15D sets summary_dim=64
        bank_seq = _make_dummy_bank(15, 512, obs_kind="sequence_1d", item_dim=4)
        w15 = np.zeros((bank_seq.n_sim, 15), dtype=np.float32)
        BayesFlowPeerMethod(architecture="coupling_affine")._fit(bank_seq, w15, np.random.default_rng(2))
        assert recorded["seq_summary_dim"] == 64

        # 3. Spline 256D caps depth=4, transform_kwargs={"bins": 6} (not top-level bins) and chunks sample() <= 8
        bank_256 = _make_dummy_bank(256, 128, obs_kind="dense")
        w256 = np.zeros((bank_256.n_sim, 256), dtype=np.float32)
        method = BayesFlowPeerMethod(architecture="coupling_spline")
        payload = method._fit(bank_256, w256, np.random.default_rng(3))
        assert recorded["net"]["depth"] == 4  # type: ignore[index]
        assert recorded["net"]["transform_kwargs"] == {"bins": 6}  # type: ignore[index]
        assert recorded["net"]["extra_kwargs"] == {}  # type: ignore[index]
        payload["item_dim"] = 1
        draws = method._sample(payload, np.zeros((20, 128), dtype=np.float64), 4, np.random.default_rng(4))
        assert draws.shape == (20, 4, 256)
        assert recorded["sample_chunks"] == [8, 8, 4]


def test_evaluate_frozen_banks_propagates_skipped_oom_scaling_status() -> None:
    from apin_eval.prism_eval import evaluate_frozen_banks

    gf = GenerativeFamily(
        family_id="skip_demo",
        access="simulator",
        theta_dim=2,
        obs_dim=2,
        sample_prior=lambda n, rng: rng.normal(size=(n, 2)),
        simulate=lambda th, rng: th + 0.1 * rng.normal(size=th.shape),
    )
    sf = StructuredFamily(base=gf, param_bounds=(ParamBound(), ParamBound()))
    bank = _make_dummy_bank(2, 2, n_sim=16)
    bank = SharedSimulationBank(
        family_id="skip_demo",
        param_bounds=sf.param_bounds,
        obs_kind="dense",
        item_dim=1,
        thetas=bank.thetas,
        ys_dense=bank.ys_dense,
        ys_fixed=bank.ys_fixed,
    )
    test = build_shared_test_bank(sf, n_eval=2, n_draws=4, n_ref_cases=0, seed=1)

    class AlwaysSkipPeer:
        method_id = "sbi_simformer"
        capability = "posterior_sampler"

        def fit_from_bank(self, b, rng):
            raise ScalingSkipError("tokens=1024 > 768")

    captured: list[dict[str, object]] = []

    def on_err(mid, scen, exc, **details):
        captured.append({"method_id": mid, "scenario": scen, "exc": exc, **details})

    reports, rows = evaluate_frozen_banks(sf, [AlwaysSkipPeer()], bank, [test], n_draws=4, seed=1, on_error=on_err)
    assert reports == () and rows == ()
    assert len(captured) == 1
    assert captured[0]["status"] == "skipped_oom_scaling"
    assert captured[0]["phase"] == "fit"

    # Legacy callbacks accepting phase/elapsed_s/hardware_used without `status` or `**kwargs` still work
    legacy_captured: list[tuple[str, str, str]] = []

    def legacy_on_err(mid, scen, exc, *, phase, elapsed_s, hardware_used):
        legacy_captured.append((mid, scen, phase))

    evaluate_frozen_banks(sf, [AlwaysSkipPeer()], bank, [test], n_draws=4, seed=1, on_error=legacy_on_err)
    assert legacy_captured == [("sbi_simformer", "in_distribution", "fit")]
