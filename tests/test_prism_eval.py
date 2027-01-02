"""Unit tests for `apin_eval.prism_eval` and `apin_eval.contenders.prism_contender`."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from apin_eval.prism_eval import (
    OraclePolishedMethodWrapper,
    build_prism_amortized_panel,
    build_prism_sbi_panel,
    classifier_c2st_accuracy,
    evaluate_structured_panel_family,
    make_amortized_slcp_family,
    make_exchangeable_normal_varn_structured,
)
from apin_eval.sbi import (
    AmortizedNPESolver,
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    PriorOnlyNegativeControl,
    RepeatedInferenceOutput,
)
from apin_eval.contenders.prism_contender import PrismContender


def test_prism_panels_and_reference_posteriors_well_formed() -> None:
    sbi_panel = build_prism_sbi_panel(include_holdout=True)
    assert len(sbi_panel) == 13
    splits = {sf.split for sf in sbi_panel}
    assert splits == {"dev", "holdout"}

    rng = np.random.default_rng(101)
    for sf in sbi_panel:
        th = sf.base.sample_prior(16, rng)
        assert np.all(sf.in_support_mask(th)), f"prior draw outside declared support on {sf.family_id}"
        y = sf.base.simulate(th, rng)
        assert y.shape == (16, sf.obs_dim) and np.isfinite(y).all()
        assert math.isfinite(sf.base.prior_log_density(th[0]))
        if sf.reference_posterior is not None:
            ref_draws = sf.reference_posterior(y[0], 128, rng)
            assert ref_draws.shape == (128, sf.theta_dim)
            assert np.all(sf.in_support_mask(ref_draws))

    amort_panel = build_prism_amortized_panel()
    assert len(amort_panel) == 3
    slcp_am = make_amortized_slcp_family()
    th0 = slcp_am.sample_prior(1, rng)[0]
    y0 = slcp_am.simulate(th0, rng)
    orc = slcp_am.make_oracle(y0)
    assert orc is not None
    # Finite-difference gradient check on amortized_slcp_5d
    lp0, g0 = orc.log_density_gradient(th0)
    assert math.isfinite(lp0)
    eps = 1e-6
    for j in range(5):
        e = np.zeros(5)
        e[j] = eps
        lpp = orc.log_density_gradient(th0 + e)[0]
        lpm = orc.log_density_gradient(th0 - e)[0]
        fd = (lpp - lpm) / (2.0 * eps)
        assert abs(g0[j] - fd) < 1e-4 * (1.0 + abs(fd))


def test_track_a_frozen_query_guard_blocks_simulator_leaks() -> None:
    class _CheatingQuerySimulatorMethod:
        method_id = "cheating_query_sim"

        def train(
            self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator
        ) -> tuple[Any, int]:
            return None, 0

        def infer(
            self,
            artifact: FrozenArtifact,
            family: GenerativeFamily,
            y_obs: np.ndarray,
            oracle: ObservationOracle | None,
            infer_budget: int,
            rng: np.random.Generator,
        ) -> RepeatedInferenceOutput:
            th = family.sample_prior(8, rng)
            _ = family.simulate(th, rng)  # Illegal in Track A!
            return RepeatedInferenceOutput(draws=th)

    sf = build_prism_sbi_panel(include_holdout=False)[0]
    with pytest.raises(RuntimeError, match="Track-A frozen artifact violation"):
        evaluate_structured_panel_family(
            sf,
            [_CheatingQuerySimulatorMethod()],
            n_sim=128,
            n_eval=6,
            n_draws=64,
            seed=7,
        )


def test_prism_contender_strict_support_normalization_and_beats_prior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NUMENOMICS_PRISM_BACKEND", "python")
    # 1. Bounded Two Moons: 0% out-of-support, normalized density integrates to ~1.0, beats prior
    two_moons_sf = build_prism_sbi_panel(include_holdout=False)[0]
    _rep, ext = evaluate_structured_panel_family(
        two_moons_sf,
        [PriorOnlyNegativeControl(), PrismContender()],
        n_sim=600,
        n_eval=16,
        n_draws=128,
        n_ref_cases=2,
        seed=42,
    )
    prism_ext = next(e for e in ext if e.method_id == "prism")
    prior_ext = next(e for e in ext if e.method_id == "prior_only_control")
    assert prism_ext.out_of_support_rate == 0.0
    assert prism_ext.mean_heldout_log_q is not None and math.isfinite(prism_ext.mean_heldout_log_q)
    assert prism_ext.mean_energy_score < prior_ext.mean_energy_score
    assert prism_ext.ref_c2st_mean is not None and prism_ext.ref_c2st_mean < 0.85

    # Numerical normalization check on [-1, 1]^2 via 80 x 80 midpoint grid
    rng = np.random.default_rng(99)
    cont = PrismContender()
    cont._current_structured_family = two_moons_sf
    payload, _ = cont.train(two_moons_sf.base, 400, rng)
    art = FrozenArtifact("prism", two_moons_sf.family_id, "trained_under_meter", 0.1, 400, payload)
    y_test = two_moons_sf.base.simulate(two_moons_sf.base.sample_prior(1, rng)[0], rng)
    out = cont.infer(art, two_moons_sf.base, y_test, None, 64, rng)
    assert out.log_q_fn is not None

    g1 = np.linspace(-1.0 + 0.0125, 1.0 - 0.0125, 80)
    gx, gy = np.meshgrid(g1, g1)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    cell_area = (2.0 / 80.0) ** 2
    lps = payload["model"].log_prob_one(y_test, pts)
    integral = float(np.sum(np.exp(lps)) * cell_area)
    assert 0.96 <= integral <= 1.04, f"2D pushforward density integral={integral}, expected ~1.0"


def test_prism_variable_n_set_generalization_and_multimodal_oracle_polish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NUMENOMICS_PRISM_BACKEND", "python")
    # Variable-N exchangeable Normal(mu, sigma^2) with sigma > 0
    varn_sf = make_exchangeable_normal_varn_structured(default_n=24, n_min=8, n_max=64)
    _, ext_varn = evaluate_structured_panel_family(
        varn_sf,
        [PriorOnlyNegativeControl(), PrismContender()],
        n_sim=256,
        n_eval=8,
        n_draws=128,
        n_ref_cases=2,
        seed=314,
    )
    p_varn = next(e for e in ext_varn if e.method_id == "prism")
    ctrl_varn = next(e for e in ext_varn if e.method_id == "prior_only_control")
    assert p_varn.out_of_support_rate == 0.0
    assert p_varn.mean_energy_score < ctrl_varn.mean_energy_score

    # Query on UNSEEN set length N = 160 without retraining!
    rng = np.random.default_rng(777)
    cont = PrismContender()
    cont._current_structured_family = varn_sf
    payload, _ = cont.train(varn_sf.base, 128, rng)
    art = FrozenArtifact("prism", varn_sf.family_id, "trained_under_meter", 0.1, 128, payload)
    assert varn_sf.simulate_set is not None
    y_unseen_n = varn_sf.simulate_set(np.array([0.8, 0.6]), 160, rng)
    out_unseen = cont.infer(art, varn_sf.base, y_unseen_n, None, 128, rng)
    assert out_unseen.draws is not None
    assert np.all(varn_sf.in_support_mask(out_unseen.draws))

    # Revised samples no longer have the raw proposal density.
    slcp_am_sf = build_prism_amortized_panel()[2]
    _, ext_am = evaluate_structured_panel_family(
        slcp_am_sf,
        [
            AmortizedNPESolver(),
            OraclePolishedMethodWrapper(AmortizedNPESolver()),
            PrismContender(polish_with_oracle=False),
            PrismContender(polish_with_oracle=True),
        ],
        n_sim=112,
        n_eval=3,
        n_draws=24,
        n_ref_cases=1,
        seed=515,
    )
    assert len(ext_am) == 4
    assert [r.mean_heldout_log_q is None for r in ext_am] == [False, True, False, True]
    c2st_ident = classifier_c2st_accuracy(rng.standard_normal((200, 3)), rng.standard_normal((200, 3)), rng)
    assert 0.35 <= c2st_ident <= 0.65


def test_prism_rust_ffi_when_built(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify end-to-end native Rust `numenomics_prism_*` C-ABI when `libnumenomics_ffi.so` exists."""
    from apin_eval.contenders import _native
    from apin_eval.contenders.prism_contender import _PRISM_DENSE_SYMBOLS

    path = _native.resolve_default_lib_path()
    if not path.is_file():
        pytest.skip(f"native library not built at {path}")
    lib = _native.load_cdll(path)
    if not all(hasattr(lib, s) for s in _PRISM_DENSE_SYMBOLS):
        pytest.skip("loaded libnumenomics_ffi.so predates numenomics_prism_* exports")

    monkeypatch.setenv("NUMENOMICS_PRISM_BACKEND", "rust")
    # 1. Dense bounded Two Moons via Rust C-ABI
    two_moons_sf = build_prism_sbi_panel(include_holdout=False)[0]
    _, ext_tm = evaluate_structured_panel_family(
        two_moons_sf,
        [PriorOnlyNegativeControl(), PrismContender()],
        n_sim=400,
        n_eval=10,
        n_draws=128,
        n_ref_cases=2,
        seed=808,
    )
    p_tm = next(e for e in ext_tm if e.method_id == "prism")
    c_tm = next(e for e in ext_tm if e.method_id == "prior_only_control")
    assert p_tm.out_of_support_rate == 0.0
    assert p_tm.backend == "rust_ffi"
    assert p_tm.mean_heldout_log_q is not None and math.isfinite(p_tm.mean_heldout_log_q)
    assert p_tm.mean_energy_score < c_tm.mean_energy_score

    # 2. Variable-N ExchangeableSet via Rust `numenomics_prism_fit_sets` / `sample_sets` / `log_prob_sets`
    varn_sf = make_exchangeable_normal_varn_structured(default_n=20, n_min=8, n_max=48)
    _, ext_vn = evaluate_structured_panel_family(
        varn_sf,
        [PriorOnlyNegativeControl(), PrismContender()],
        n_sim=400,
        n_eval=10,
        n_draws=128,
        n_ref_cases=2,
        seed=909,
    )
    p_vn = next(e for e in ext_vn if e.method_id == "prism")
    c_vn = next(e for e in ext_vn if e.method_id == "prior_only_control")
    assert p_vn.out_of_support_rate == 0.0
    assert p_vn.mean_heldout_log_q is not None and math.isfinite(p_vn.mean_heldout_log_q)
    assert p_vn.mean_energy_score < c_vn.mean_energy_score


def test_dev_lock_and_publication_shapes():
    dev = build_prism_sbi_panel()
    assert [s.family_id for s in dev] == [
        "two_moons",
        "slcp",
        "slcp_distractors",
        "gaussian_linear_10d",
        "bernoulli_glm_raw",
        "inverse_kinematics_4d",
        "ddm_varn",
        "lotka_volterra_ts",
    ]
    hold = build_prism_sbi_panel(split="holdout")
    assert [s.family_id for s in hold] == [
        "holdout_gaussian_mixture_2d",
        "holdout_stochastic_sir",
        "holdout_ricker_chaotic_ts",
        "holdout_simformer_tree_7d",
        "holdout_hierarchical_funnel_16d",
    ]
    assert sum(s.reference_posterior is not None for s in dev + hold) == 10
    rng = np.random.default_rng(42)
    spikes = dev[4].base.simulate(dev[4].base.sample_prior(8, rng), rng)
    assert spikes.shape == (8, 100) and set(np.unique(spikes)) == {0, 1}
    trials = dev[6].base.simulate(dev[6].base.sample_prior(5, rng), rng).reshape(5, 48, 2)
    assert set(np.unique(trials[..., 0])) == {-1, 1}
    assert (trials[..., 1] > 0.1).all()
    ref = dev[3].reference_posterior(np.ones(10), 4096, rng)
    np.testing.assert_allclose(ref.mean(0), 0.5, atol=0.02)
    np.testing.assert_allclose(ref.var(0), 0.05, atol=0.005)
    for sf in build_prism_amortized_panel():
        theta = sf.base.sample_prior(2, rng)
        y = sf.base.simulate(theta, rng)
        assert np.isfinite(sf.base.make_oracle(y[0]).log_joint(theta)).all()


def test_shared_bank_frozen_identity_batch_and_guard():
    from dataclasses import replace

    from apin_eval.prism_eval import (
        build_shared_simulation_bank,
        build_shared_test_bank,
    )

    sf = make_exchangeable_normal_varn_structured(n_min=4, n_max=11, default_n=8)
    bank = build_shared_simulation_bank(sf, 48, 7)
    test = build_shared_test_bank(sf, 6, 24, 1, 7)
    assert bank.thetas.dtype == np.float64 and bank.ys_dense.ndim == 3
    for row, pad in zip(bank.ys_sets, bank.ys_dense, strict=True):
        np.testing.assert_array_equal(row, pad[: len(row)])
        assert np.isnan(pad[len(row) :]).all()
        assert not row.flags.writeable
    assert np.isfinite(bank.ys_fixed).all()
    with pytest.raises(ValueError):
        bank.thetas.flags.writeable = True

    def forbidden(*args):
        pytest.fail("attempted simulation after freezing")

    sf = replace(sf, base=replace(sf.base, simulate=forbidden), simulate_set=forbidden)
    observed = []

    class Probe:
        def __init__(self, name):
            self.method_id = name

        def fit_from_bank(self, received, rng):
            assert received is bank and received.thetas is bank.thetas
            assert not hasattr(received, "base")
            return received, received.n_sim

        def infer_batch(self, artifact, family, ys, oracles, infer_budget, rng):
            assert np.shares_memory(ys, test.test_ys)
            assert all(o is None for o in oracles)
            assert not hasattr(family, "_family")
            with pytest.raises(RuntimeError, match="frozen artifact violation"):
                family.make_oracle(ys[0])
            observed.append(len(ys))
            return [RepeatedInferenceOutput(draws=artifact.payload.thetas[:infer_budget]) for y in ys]

    rep, rows = evaluate_structured_panel_family(
        sf, [Probe("a"), Probe("b")], bank=bank, test_bank=test, n_draws=24
    )
    assert observed == [6, 1, 6, 1]
    assert rep.paired_diffs[0].mean_es_diff == 0.0
    assert rows[0].ref_sw1_mean == rows[1].ref_sw1_mean
    assert all(r.batch_infer_ms_per_obs >= 0 and r.single_obs_b1_ms >= 0 for r in rows)

    class BadTrain:
        method_id = "cheat"

        def train(self, family, train_budget, rng):
            return family.simulate(bank.thetas, rng)

    with pytest.raises(RuntimeError, match="frozen artifact violation"):
        evaluate_structured_panel_family(sf, [BadTrain()], bank=bank, test_bank=test)


def test_support_bijection_round_trip_and_density():
    from apin_eval.prism_eval import ParamBound, SharedSupportBijection

    bounds = (
        ParamBound("bounded", -2, 3),
        ParamBound("lower", lo=0.1),
        ParamBound("upper", hi=2),
        ParamBound(),
    )
    transform = SharedSupportBijection(bounds)
    z = np.random.default_rng(8).normal(size=(16, 4))
    theta = transform.inverse(z)
    w, ld = transform.forward(theta)
    np.testing.assert_allclose(w, z, atol=1e-12)
    eps = 1e-6
    numerical = (transform.forward(theta + eps)[0] - transform.forward(theta - eps)[0]) / (2 * eps)
    np.testing.assert_allclose(np.log(numerical).sum(1), ld, atol=1e-7)
    one = SharedSupportBijection(bounds[:1])
    points = np.linspace(-2, 3, 20001)[1:-1, None]
    z, ld = one.forward(points)
    area = np.exp(-0.5 * z[:, 0] ** 2 + ld).sum() * 0.00025 / math.sqrt(2 * math.pi)
    assert area == pytest.approx(1, abs=1e-6)
    assert one.log_prob(np.array([4.0]), lambda w: 0.0) == -math.inf


def test_reference_metrics():
    from apin_eval.prism_eval import sliced_wasserstein_w1, weighted_mmd

    rng = np.random.default_rng(34)
    x = rng.normal(size=(80, 2))
    w = np.full(len(x), 1 / len(x))
    assert sliced_wasserstein_w1(x, x[::-1], rng) == pytest.approx(0.0)
    assert sliced_wasserstein_w1(np.array([[0.0], [2.0]]), np.ones((3, 1)), rng) == pytest.approx(1.0)
    assert sliced_wasserstein_w1(x, x + 5, rng) > 2
    assert classifier_c2st_accuracy(x, x + 5, rng) > 0.9
    assert weighted_mmd(x, w, x, w, (0.5, 1.0, 2.0)) < 1e-7
    assert weighted_mmd(x, w, x + 5, w, (0.5, 1.0, 2.0)) > 0.3


def test_robustness_reuses_one_fit():
    from apin_eval.prism_eval import FrozenBankAbcBaseline, evaluate_robustness_panel

    calls = []

    class Probe(FrozenBankAbcBaseline):
        def fit_from_bank(self, bank, rng):
            calls.append(bank.n_sim)
            return super().fit_from_bank(bank, rng)

    for sf in (make_exchangeable_normal_varn_structured(), build_prism_sbi_panel()[6]):
        rows = evaluate_robustness_panel(sf, [Probe()], n_sim=48, n_eval=4, n_draws=24, n_ref_cases=1)
        assert {r.scenario for r in rows} == {"prior_shift", "unseen_n_160", "contamination"}
        assert all(r.out_of_support_rate == 0.0 and math.isfinite(r.mean_energy_score) for r in rows)
    assert calls == [48, 48]


def test_bayesflow_defaults_mask_and_batch(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from apin_eval.prism_eval import BayesFlowPeerMethod

    calls = []

    class Workflow:
        def __init__(self, **kwargs):
            self.opts = kwargs

        def fit_offline(self, *, data, validation_data, batch_size, epochs, verbose, callbacks):
            net = self.opts["inference_network"]
            if net in {"affine", "spline"}:
                assert epochs == 150 and batch_size == 32 and verbose == 0
                assert callbacks[0] == {"monitor": "val_loss", "patience": 15, "restore_best_weights": True}
            elif net in {"stable", "meanflow"}:
                assert epochs == 200 and verbose == 0
                assert callbacks[0] == {
                    "monitor": "val_loss",
                    "patience": 50,
                    "restore_best_weights": True,
                    "start_from_epoch": 40,
                }
            else:
                assert epochs == 150 and verbose == 0
                assert callbacks[0] == {
                    "monitor": "val_loss",
                    "patience": 40,
                    "restore_best_weights": True,
                    "start_from_epoch": 25,
                }
            assert len(data["theta"]) == 36 and len(validation_data["theta"]) == 4
            assert np.isfinite(data["y"]).all()
            if "summary_mask" in data:
                assert self.opts["summary_network"] == "set"
                assert not data["summary_mask"].all()
                assert np.all(data["y"][~data["summary_mask"]] == 0)
            self.dim = data["theta"].shape[1]

        def sample(self, *, conditions, num_samples):
            b = len(conditions["y"])
            calls.append(("sample", b))
            return {"theta": np.zeros((b, num_samples, self.dim))}

        def log_prob(self, *, data):
            calls.append(("density", len(data["theta"])))
            return np.zeros(len(data["theta"]))

    nets = NS(
        CouplingFlow=lambda transform="affine": transform,
        FlowMatching=lambda: "flow",
        DiffusionModel=lambda: "diff",
        StableConsistencyModel=lambda: "stable",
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
    monkeypatch.setitem(sys.modules, "jax", NS(default_backend=lambda: "gpu"))
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    methods = [BayesFlowPeerMethod(architecture=k) for k in BayesFlowPeerMethod.architectures]
    _, rows = evaluate_structured_panel_family(
        make_exchangeable_normal_varn_structured(), methods, n_sim=40, n_eval=5, n_ref_cases=0, n_draws=24
    )
    # 1 warmup call + 1 timed steady-state call per shape across all 6 BayesFlow architectures
    assert calls.count(("sample", 5)) == calls.count(("sample", 1)) == 12
    assert [c for c in calls if c[0] == "density"] == [("density", 5)] * 2
    assert all(r.out_of_support_rate == 0 and r.hardware_used == "cuda" for r in rows)
    assert rows[0].mean_heldout_log_q is not None and rows[-1].mean_heldout_log_q is None
    assert rows[0].capability == "normalized_posterior" and rows[-1].capability == "posterior_sampler"


def test_sbi_defaults_embedding_simformer_and_density(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from apin_eval.prism_eval import SbiPeerMethod

    calls = []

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
            if x is None:
                assert self.opts["posterior_latent_idx"] == [0, 1]
                assert self.opts["posterior_observed_idx"] == list(range(2, theta.shape[1]))
                assert np.isfinite(theta).all()
            else:
                assert x.shape == (40, 160, 1) and np.isnan(x).any()
                assert not kwargs["exclude_invalid_x"]
                assert self.opts.get("density_estimator", self.opts.get("vf_estimator")) == "invariant"
            return self

        def train(self):
            calls.append("native_train")
            return self

        def build_posterior(self, estimator):
            return estimator

        def sample_batched(self, shape, *, x, show_progress_bars, reject_outside_prior):
            assert not show_progress_bars and not reject_outside_prior
            return np.zeros((*shape, len(x), 2)).view(Tensor)

        def log_prob_batched(self, theta, *, x, norm_posterior):
            assert not norm_posterior
            return np.zeros(len(x)).view(Tensor)

    def config(embedding_net=None, z_score_condition="independent"):
        assert z_score_condition == "none"
        return embedding_net

    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(
            Tensor=Tensor,
            cuda=NS(is_available=lambda: False),
            manual_seed=lambda seed: None,
            float32=np.float32,
            as_tensor=lambda a, dtype, device: a.view(Tensor),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sbi.inference",
        NS(NPE=Trainer, FMPE=Trainer, NPSE=Trainer, FlowMatchingSimformer=Trainer),
    )
    monkeypatch.setitem(
        sys.modules,
        "sbi.neural_nets",
        NS(ZukoNSFConfig=config, FlowMatchingConfig=config, VEScoreConfig=config),
    )
    monkeypatch.setitem(
        sys.modules,
        "sbi.neural_nets.embedding_nets",
        NS(
            FCEmbedding=lambda input_dim: input_dim,
            PermutationInvariantEmbedding=lambda trial_net, trial_net_output_dim: "invariant",
        ),
    )
    methods = [SbiPeerMethod(method_kind=k) for k in ("npe", "fmpe", "npse", "simformer")]
    _, rows = evaluate_structured_panel_family(
        make_exchangeable_normal_varn_structured(), methods, n_sim=40, n_eval=5, n_draws=24, n_ref_cases=0
    )
    assert len(calls) == 4
    assert all(r.out_of_support_rate == 0.0 for r in rows)
    assert rows[0].mean_heldout_log_q is not None


def test_cli_isolates_failed_cells_and_reuses_test_data(tmp_path, monkeypatch):
    import json

    from scripts import colab_bench_prism_sbi as cli

    path = tmp_path / "report.json"

    class Failure:
        method_id = "broken"

        def fit_from_bank(self, bank, rng):
            raise TimeoutError("budget")

    monkeypatch.setattr(cli, "_methods", lambda *args: [Failure(), PriorOnlyNegativeControl()])
    cli.main(
        [
            "--tracks",
            "sbi",
            "--families",
            "two_moons",
            "--budgets",
            "32,40",
            "--seeds",
            "2",
            "--n-eval",
            "4",
            "--n-draws",
            "24",
            "--n-ref-cases",
            "0",
            "--output",
            str(path),
        ]
    )
    rows = json.loads(path.read_text())["track_a_sbi"]
    assert len(rows) == 8 and all(r["split"] == "dev" for r in rows)
    assert all(r["status"].startswith("error:TimeoutError") for r in rows[::2])
    assert all(r["phase"] == "fit" and r["elapsed_s"] >= 0 and r["hardware_used"] == "cpu" for r in rows[::2])
    assert all(r["es_skill"] == 0 for r in rows[1::2])
    assert rows[1]["mean_energy_score"] == rows[3]["mean_energy_score"]
    assert rows[1]["mean_energy_score"] != rows[5]["mean_energy_score"]


def test_full_roster_and_bank_only_legacy_adapters():
    from scripts.colab_bench_prism_sbi import _methods

    assert {m.method_id for m in _methods(False, "all")} == {
        "bf_coupling_affine",
        "bf_coupling_spline",
        "bf_flow_matching",
        "bf_diffusion",
        "bf_consistency",
        "bf_meanflow",
        "sbi_npe_nsf",
        "sbi_fmpe",
        "sbi_npse",
        "sbi_simformer",
        "prior_only_control",
        "frozen_bank_abc",
        "amortized_npe",
        "aegis_repaired_static_mask",
        "cascade_repeated",
        "prism",
    }
    methods = _methods(False, "amortized_npe,cascade_repeated,frozen_bank_abc")
    report, rows = evaluate_structured_panel_family(
        build_prism_sbi_panel()[0], methods, n_sim=64, n_eval=4, n_draws=24, n_ref_cases=1
    )
    assert len(rows) == 3 and len(report.paired_diffs) == 3
    assert all(r.train_simulations == 64 for r in report.method_reports)
    assert all(r.out_of_support_rate == 0 for r in rows)


def test_prism_csr_and_batched_ffi_layout():
    from types import SimpleNamespace

    from apin_eval.prism_eval import build_shared_simulation_bank
    from apin_eval.contenders import prism_contender as prism

    bank = build_shared_simulation_bank(make_exchangeable_normal_varn_structured(n_min=4, n_max=8), 32, 1)
    flat, offsets = prism._pack_csr_sets(bank.ys_sets, bank.item_dim)
    np.testing.assert_array_equal(np.diff(offsets), list(map(len, bank.ys_sets)))
    assert np.isfinite(flat).all()

    def sample(ptr, items, offsets, batch, n, seed, out, lq, ood, err):
        assert batch == 3
        np.testing.assert_array_equal(np.ctypeslib.as_array(offsets, shape=(4,)), [0, 4, 8, 12])
        np.ctypeslib.as_array(out, shape=(batch, n, 2))[:] = np.arange(batch)[:, None, None]
        np.ctypeslib.as_array(lq, shape=(batch, n))[:] = 0
        np.ctypeslib.as_array(ood, shape=(batch,))[:] = [1.0, 2.0, 3.0]
        return 0

    handle = prism._RustPrismHandle.__new__(prism._RustPrismHandle)
    handle.obs_kind, handle.item_dim, handle.d_theta = "exchangeable_set", 1, 2
    handle._ptr = None
    handle._ffi = SimpleNamespace(lib=SimpleNamespace(numenomics_prism_sample_sets=sample))
    ood = np.empty(3)
    draws, _ = handle.sample_batch(bank.ys_dense[:3, :4], 5, 1, ood=ood)
    np.testing.assert_array_equal(ood, [1.0, 2.0, 3.0])
    assert draws.shape == (3, 5, 2)
    np.testing.assert_array_equal(draws[:, 0, 0], [0.0, 1.0, 2.0])


def test_cli_holdout_requires_explicit_selection(tmp_path):
    import json

    from scripts.colab_bench_prism_sbi import main

    path = tmp_path / "holdout.json"
    args = [
        "--families",
        "holdout_gaussian_mixture_2d",
        "--methods",
        "prior_only_control",
        "--budgets",
        "12",
        "--n-eval",
        "3",
        "--n-draws",
        "12",
        "--n-ref-cases",
        "1",
        "--output",
        str(path),
    ]
    with pytest.raises(SystemExit):
        main(args)
    assert not path.exists()
    main([*args, "--split", "holdout"])
    result = json.loads(path.read_text())
    (row,) = result["track_a_sbi"]
    assert row["split"] == "holdout" and row["status"] == "ok"
    assert row["ref_sw1_mean"] > 0
    assert not result["track_c_amortized"] and not result["track_d_robustness"]


def test_tempered_polish_four_modes_and_open_support():
    from scipy.special import logsumexp

    from apin_eval.prism_eval import ParamBound, SharedTemperedOraclePolisher
    from apin_eval.sbi import weighted_energy_score

    modes = np.array([[-2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, 2.0]])
    variance = 0.18**2
    calls = []

    def joint(x):
        assert np.all(np.abs(x) < 5)
        calls.append(len(x))
        return logsumexp(-0.5 * np.sum((x[:, None] - modes) ** 2, axis=-1) / variance, axis=1)

    def gradient(x):
        assert np.all(np.abs(x) < 5)
        lp = -0.5 * np.sum((x - modes) ** 2, axis=1) / variance
        total = logsumexp(lp)
        return total, np.exp(lp - total) @ (modes - x) / variance

    def log_q(x):
        assert np.all(np.abs(x) < 5)
        return np.full(len(x), -math.log(100))

    rng = np.random.default_rng(42)
    raw = RepeatedInferenceOutput(draws=rng.uniform(-5, 5, (512, 2)), log_q_batch=log_q)
    oracle = ObservationOracle(2, gradient, joint)
    bounds = (ParamBound("bounded", -5, 5),) * 2
    out = SharedTemperedOraclePolisher(param_bounds=bounds).polish(
        raw, oracle, 512, rng, sample_extra_fn=lambda n: rng.uniform(-5, 5, (n, 2))
    )
    assert calls[0] == 2048 and 2 <= len(calls) <= 9
    assert out.draws.shape == (512, 2) and out.log_q_fn is out.log_q_batch is None
    assert np.mean(np.abs(out.draws) >= 5) == 0.0
    distance = np.linalg.norm(out.draws[:, None] - modes, axis=-1)
    mass = np.bincount(distance.argmin(axis=1), minlength=4) / len(out.draws)
    np.testing.assert_allclose(mass, 0.25, atol=0.075)
    assert np.mean(distance.min(1) ** 2) == pytest.approx(2 * variance, rel=0.3)
    raw_es, polished_es = [
        np.mean([weighted_energy_score(sample.draws, y, None) for y in modes]) for sample in (raw, out)
    ]
    assert polished_es < raw_es


def test_tempered_fast_path_only_calls_joint_once():
    from apin_eval.prism_eval import ParamBound, SharedSupportBijection, apply_shared_defensive_oracle_polish

    rng = np.random.default_rng(515)
    bounds = (ParamBound("lower", 0.5), ParamBound("upper", hi=2), ParamBound("bounded", -1, 1))
    transform = SharedSupportBijection(bounds)
    z = rng.normal(size=(1024, 3))
    draws = transform.inverse(z)
    jac, diag, grad = transform.inverse_geometry(z)
    np.testing.assert_allclose(jac, -transform.forward(draws)[1], atol=1e-12)
    eps = 1e-6
    numerical = (transform.inverse(z + eps) - transform.inverse(z - eps)) / (2 * eps)
    np.testing.assert_allclose(diag, numerical, atol=1e-8)
    for i, shift in enumerate(eps * np.eye(3)):
        derivative = (transform.inverse_geometry(z + shift)[0] - transform.inverse_geometry(z - shift)[0]) / (
            2 * eps
        )
        np.testing.assert_allclose(grad[:, i], derivative, atol=1e-8)

    def log_q(x):
        u, det = transform.forward(x)
        return det - 0.5 * (3 * math.log(2 * math.pi) + np.sum(u**2, axis=-1))

    calls = []

    def joint(x):
        calls.append(len(x))
        assert np.isfinite(log_q(x)).all()
        return log_q(x)

    oracle = ObservationOracle(3, lambda _: pytest.fail("unexpected MALA step"), joint)
    out = apply_shared_defensive_oracle_polish(
        RepeatedInferenceOutput(draws=draws), oracle, 256, rng, log_q_batch=log_q, param_bounds=bounds
    )
    assert calls == [1024]
    assert out.draws.shape == (256, 3)
    assert np.isfinite(transform.forward(out.draws)[0]).all()


def test_frontier_panel_and_nested_training_banks():
    from apin_eval.prism_eval import build_prism_frontier_panel, build_shared_simulation_bank

    tasks = build_prism_frontier_panel()
    assert [(s.family_id, s.theta_dim, s.obs_kind, s.obs_dim, s.base.has_log_density) for s in tasks] == [
        ("frontier_porous_darcy_32d", 32, "dense", 128, False),
        ("frontier_hierarchical_ddm_24d", 24, "exchangeable_set", 224 * 5, False),
        ("frontier_ill_posed_inverse_64d", 64, "dense", 128, True),
        ("frontier_damped_spectral_24d", 24, "sequence_1d", 256, True),
    ]
    assert all(s.split == "frontier" for s in tasks)
    assert tasks[1].item_dim == 5 and tasks[1].variable_n_range == (128, 320)
    assert tasks[3].item_dim == 4
    for sf in (*tasks, make_exchangeable_normal_varn_structured(), build_prism_sbi_panel()[6]):
        small, big = (build_shared_simulation_bank(sf, n, 912) for n in (32, 64))
        assert np.isfinite(sf.base.prior_log_density(small.thetas[0]))
        assert sf.base.simulate(small.thetas[0], np.random.default_rng(31)).shape == (sf.obs_dim,)
        np.testing.assert_array_equal(small.thetas, big.thetas[:32])
        np.testing.assert_array_equal(small.ys_dense, big.ys_dense[:32])
        np.testing.assert_array_equal(small.ys_fixed, big.ys_fixed[:32])
        if sf.variable_n_range:
            np.testing.assert_array_equal(small.lengths, big.lengths[:32])
            assert len(np.unique(small.lengths)) > 1
        if sf is tasks[1]:
            trials = np.concatenate(small.ys_sets)
            assert len(np.unique(trials[:, 0])) == 8
            censored = trials[:, 4].astype(bool)
            assert censored.any() and (~censored).any()
            assert (trials[censored, 2] == 0).all() and (trials[censored, 3] == 1.8).all()
            assert np.all(np.abs(trials[~censored, 2]) == 1)


def test_frontier_oracle_gradients_and_permutation_symmetry():
    from apin_eval.prism_eval import build_prism_frontier_amortized_families

    rng = np.random.default_rng(99)
    for sf in build_prism_frontier_amortized_families():
        theta = sf.base.sample_prior(3, rng)
        ys = sf.base.simulate(theta, rng)
        for x, y in zip(theta, ys, strict=True):
            oracle = sf.base.make_oracle(y)
            lp, grad = oracle.log_density_gradient(x)
            assert lp == pytest.approx(oracle.log_joint(x[None])[0], abs=1e-10)
            shift = 1e-6 * np.eye(sf.theta_dim)
            fd = (oracle.log_joint(x + shift) - oracle.log_joint(x - shift)) / 2e-6
            assert np.max(np.abs(grad - fd)) < 1e-6
            np.testing.assert_allclose(oracle.gradient_batch(x[None])[0], grad, atol=1e-10)
        if sf.obs_kind == "sequence_1d":
            permuted = x.copy()
            permuted[:16] = x[:16].reshape(4, 4)[::-1].ravel()
            assert oracle.log_joint(permuted[None])[0] == pytest.approx(lp)
            permuted[3] = -1
            assert oracle.log_joint(permuted[None])[0] == -math.inf
            assert oracle.log_density_gradient(permuted)[0] == -math.inf


def test_frontier_inverse_reference_matches_gaussian_conditioning():
    from apin_eval.prism_eval import build_prism_frontier_amortized_families
    from apin_eval.prism_frontier import inverse_design

    sf, _ = build_prism_frontier_amortized_families()
    a, noise = inverse_design()
    np.testing.assert_allclose(np.linalg.svd(a, compute_uv=False), np.geomspace(1, 1e-3, 64))
    assert noise[0, 1] > 0
    y = np.random.default_rng(712).normal(size=128)
    gain = np.linalg.solve(a @ a.T + noise, a).T
    mean = gain @ y
    covariance = np.eye(64) - gain @ a

    class Standardized:
        # A deterministic sigma-point set with exactly zero mean and unit covariance.
        def standard_normal(self, size):
            assert size == (128, 64)
            return np.vstack((np.eye(64), -np.eye(64))) * 8

    reference = sf.reference_posterior(y, 128, Standardized())
    np.testing.assert_allclose(reference.mean(axis=0), mean, atol=1e-10)
    np.testing.assert_allclose(np.cov(reference.T, bias=True), covariance, atol=1e-10)


def test_track_c_reuses_identical_fit_for_raw_and_polished(monkeypatch):
    from apin_eval.prism_eval import (
        build_shared_simulation_bank,
        build_shared_test_bank,
        evaluate_frozen_banks,
    )

    sf = build_prism_amortized_panel()[0]
    fits, queries = [], []

    class Probe:
        method_id = "probe"

        def fit_from_bank(self, bank, rng):
            fits.append(object())
            return fits[-1], bank.n_sim

        def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
            assert oracle is None
            queries.append((artifact, infer_budget))
            return RepeatedInferenceOutput(
                draws=rng.normal(size=(infer_budget, family.theta_dim)),
                log_q_fn=lambda x: -0.5 * (x @ x + family.theta_dim * math.log(2 * math.pi)),
            )

    base = Probe()
    methods = [OraclePolishedMethodWrapper(base), PriorOnlyNegativeControl(), base]
    bank = build_shared_simulation_bank(sf, 64, 810)
    test = build_shared_test_bank(sf, 3, 24, 0, 810)
    _, rows = evaluate_frozen_banks(sf, methods, bank, [test], 24, 810)
    assert len(fits) == 1
    assert all(art is queries[0][0] and art.payload is fits[0] for art, _ in queries)
    assert [n for _, n in queries] == [1024] * 4 + [24] * 4
    assert [row.method_id for row in rows] == [m.method_id for m in methods]
    assert rows[0].mean_heldout_log_q is None and np.isfinite(rows[2].mean_heldout_log_q)
    assert rows[0].train_wall_s == rows[2].train_wall_s
    assert all(np.isfinite(row.mean_energy_score) and row.status == "ok" for row in rows)

    raw = PrismContender(enable_oracle_polish=False)
    raw.method_id = "prism_raw"
    polished = PrismContender(enable_oracle_polish=True)
    monkeypatch.setenv("NUMENOMICS_PRISM_BACKEND", "python")
    monkeypatch.setattr(polished, "fit_from_bank", lambda *_: pytest.fail("duplicate Prism fit"))
    _, rows = evaluate_frozen_banks(sf, [raw, polished], bank, [test], 24, 810)
    assert rows[0].train_wall_s == rows[1].train_wall_s
    assert all(r.backend == "python_fallback" and r.ood_score_max >= r.ood_score_mean >= 0 for r in rows)


def test_cli_frontier_export_and_snapshot_cap(tmp_path, monkeypatch):
    import json

    from scripts import colab_bench_prism_sbi as cli
    from scripts import export_v3_site_data as export

    path = tmp_path / "prism_sbi_benchmark.json"
    cli.main(
        [
            "--panel",
            "frontier",
            "--methods",
            "prior_only_control",
            "--budgets",
            "32",
            "--n-eval",
            "3",
            "--n-draws",
            "16",
            "--n-ref-cases",
            "0",
            "--output",
            str(path),
        ]
    )
    report = json.loads(path.read_text())
    assert len(report["track_a_sbi"]) == len(report["track_c_amortized"]) == 2
    assert report["config"]["timeout_s"] == 0
    for track in ("track_a_sbi", "track_c_amortized"):
        assert all(r["split"] == "frontier" and r["status"] == "ok" for r in report[track])
    for src in export.COLAB_DIR.glob("*.json"):
        if src.name != path.name:
            (tmp_path / src.name).symlink_to(src)
    monkeypatch.setattr(export, "COLAB_DIR", tmp_path)
    monkeypatch.setattr(export, "sync_public_sources", lambda: None)
    out = tmp_path / "v3_baseline.json"
    assert export.main(["--out", str(out)]) == 0
    assert out.stat().st_size < export.MAX_BASELINE_BYTES
    payload = json.loads(out.read_text())
    assert all(path.name not in source for source in payload["reports"])
    board = json.loads((tmp_path / "boards/sbi__gpu-T4__sbi_lighthouse.json").read_text())
    assert all(r["metrics"]["source_file"] == export.PRISM_SBI_FILE for r in board["runs"])
    assert any(c["split"] == "frontier" for r in board["runs"] for c in r["metrics"]["families"])


def test_simformer_token_budget_and_observation_chunking(monkeypatch):
    import sys
    from types import SimpleNamespace

    from apin_eval.prism_eval import SbiPeerMethod, build_prism_frontier_panel, build_shared_simulation_bank

    calls = []

    class Trainer:
        def __init__(self, **options):
            self.d = len(options["posterior_latent_idx"])
            self.m = len(options["posterior_observed_idx"])
            assert options["posterior_latent_idx"] == list(range(self.d))
            assert options["posterior_observed_idx"] == list(range(self.d, self.d + self.m))

        def append_simulations(self, theta):
            assert theta.shape == (32, self.d + self.m)

        def train(self, training_batch_size):
            assert 0 < training_batch_size < 32
            return self

        def build_posterior(self, estimator):
            return self

        def sample_batched(self, shape, *, x, **kwargs):
            calls.append(len(x))
            return Tensor(np.zeros((*shape, len(x), self.d)))

    class Tensor:
        def __init__(self, arr):
            self.arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=Tensor,
            cuda=SimpleNamespace(is_available=lambda: False),
            manual_seed=lambda seed: None,
            float32=np.float32,
            as_tensor=lambda x, **kwargs: x,
        ),
    )
    monkeypatch.setitem(sys.modules, "sbi.inference", SimpleNamespace(FlowMatchingSimformer=Trainer))
    monkeypatch.setitem(sys.modules, "sbi.neural_nets", SimpleNamespace())
    darcy, _, inverse, _ = build_prism_frontier_panel()
    peer = SbiPeerMethod(method_kind="simformer")
    _, rows = evaluate_structured_panel_family(darcy, [peer], n_sim=32, n_eval=5, n_draws=8, n_ref_cases=0)
    assert rows[0].status == "ok" and calls == [2, 2, 1, 1]
    _, inv_rows = evaluate_structured_panel_family(inverse, [peer], n_sim=32, n_eval=5, n_draws=8, n_ref_cases=0)
    assert inv_rows[0].status == "ok"


def test_score_error_metadata_and_jax_cache_cleanup(monkeypatch):
    import sys
    from types import SimpleNamespace

    clears, failures = [], []

    class Failure:
        method_id = "failed_score"

        def fit_from_bank(self, bank, rng):
            return {"hardware_used": "cuda"}, bank.n_sim

        def infer(self, *args):
            raise MemoryError("allocation failed")

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(clear_caches=lambda: clears.append(True)))
    evaluate_structured_panel_family(
        build_prism_sbi_panel()[0],
        [PriorOnlyNegativeControl(), Failure()],
        n_sim=32,
        n_eval=3,
        n_draws=12,
        n_ref_cases=0,
        on_error=lambda *args, **kw: failures.append(kw),
    )
    assert clears == [True]
    (failure,) = failures
    assert failure["phase"] == "score" and failure["elapsed_s"] >= 0
    assert failure["hardware_used"] == "cuda"


def test_depleted_final_bridge_rejuvenates_without_neural_density_calls():
    from apin_eval.prism_eval import SharedTemperedOraclePolisher, build_prism_frontier_amortized_families

    sf, _ = build_prism_frontier_amortized_families()
    rng = np.random.default_rng(42)
    theta = sf.base.sample_prior(1024, rng)
    oracle = sf.base.make_oracle(sf.base.simulate(theta[0], rng))
    sizes = []

    def log_q(x):
        sizes.append(len(x))
        return -0.5 * (np.sum(x**2, axis=1) + x.shape[1] * math.log(2 * math.pi))

    out = SharedTemperedOraclePolisher(max_stages=1)(
        RepeatedInferenceOutput(draws=theta, log_q_batch=log_q), oracle, 64, rng
    )
    assert sizes == [1024]
    assert np.isfinite(out.draws).all()
    assert len(np.unique(out.draws, axis=0)) > 48
