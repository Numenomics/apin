"""Unit tests for the v0.8 Eval Suite Refresh (Phase 1):
1. Experienced-Practitioner Competitor Fairness Protocol & adapter audit fixes.
2. Pruning of 9 redundant/saturated targets from active v0.8 headline boards while keeping legacy splits intact.
3. Promoted shipped models (diamonds, radon_variable_intercept_slope_noncentered, bym2_offset_only):
   Grade B references, chain pools, JAX/NumPy mirrors, and .num twins.
4. Native .num twins & verified BridgeStan FP64 parity receipts for promoted + friends_v06 models.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import eval_orchestrator as co, panels
from apin_eval.baselines import _jax_lane, _meter, blackjax_nuts_adapter, cmdstan, numpyro_adapter, stanli, walnutpie_adapter
from apin_eval.posteriordb_targets import ALL_PDB_CASE_IDS, PDB_V08_PROMOTED_CASE_IDS, get_posteriordb_target
from apin_eval.referee_v2 import RefereeSecret
from apin_eval.split_registry import load_split_registry
from apin_eval.v08_suite import (
    V08_ALL_ACTIVE_CASE_IDS,
    V08_BNN_CASE_IDS,
    V08_HEADLINE_SPLITS,
    V08_PROMOTED_PDB_CASE_IDS,
    V08_RETIRED_CASE_IDS,
    is_retired_in_v08,
)
from harness import models, reference


# ---------------------------------------------------------------------------
# 1. Competitor Fairness Protocol & adapter audit fixes
# ---------------------------------------------------------------------------


def test_fairness_protocol_doc_exists_and_codifies_required_rules() -> None:
    doc = (ROOT / "docs" / "COMPETITOR_FAIRNESS_PROTOCOL.md").read_text(encoding="utf-8")
    for token in (
        "JAX_ENABLE_X64=1",
        "lax.map",
        "pmap",
        "normal_id_glm",
        "bernoulli_logit_glm",
        "Turing.jl",
        "compile_s",
        "warmup_s",
        "sample_s",
        "total_s",
        "whitebox_ported",
        "whitebox_native",
        "Never patch upstream competitor bugs",
    ):
        assert token in doc, f"missing protocol requirement {token!r}"


def test_walnutpie_baseline_fixes_min_sampling_iter_to_requested_samples() -> None:
    captured: dict[str, Any] = {}

    def fake_pyfunc(logp, *, num_params, num_chains, **kw):
        captured.update(kw)
        return [np.zeros((kw["max_sampling_iter"], num_params), dtype=np.float64) for _ in range(num_chains)]

    mock_wp = SimpleNamespace(__version__="0.0.2", walnuts_pyfunc=fake_pyfunc)
    sub, metrics = walnutpie_adapter.run_walnutpie_baseline(
        case_id="test_wp",
        dim=3,
        access_contract="blackbox",
        logp_grad=lambda x: (0.0, np.zeros_like(x)),
        chains=2,
        warmup=300,
        samples=600,
        walnutpie_module=mock_wp,
    )
    assert sub.status == "ok"
    assert metrics.divergences is None
    assert captured["min_sampling_iter"] == 600
    assert captured["max_sampling_iter"] == 600
    assert captured["max_warmup_iter"] == 300


def test_walnutpie_metered_default_draws_does_not_truncate_at_50(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class FakeOut:
        raw_parameters = ("x",)
        data = np.zeros((10, 1))

    class FakeModel:
        def __init__(self, *a, **kw):
            pass

    class FakeMeter:
        path = tmp_path / "meter.so"

        def reset_counts(self):
            pass

        def ledger(self):
            return {"log_density": 0, "log_density_gradient": 10, "grad_equiv_evals": 10, "total_evals": 10}

    def fake_walnuts_stan(model, **kw):
        captured.update(kw)
        return [FakeOut(), FakeOut()]

    _meter._run_walnuts_metered(
        SimpleNamespace(walnuts_stan=fake_walnuts_stan),
        FakeMeter(),  # type: ignore[arg-type]
        tmp_path / "real.so",
        {},
        0.0,
        chains=None,
        tune=None,
        draws=None,
        seed=1,
        cores=1,
        bridgestan_module=SimpleNamespace(StanModel=FakeModel),
    )
    assert captured["min_sampling_iter"] == 1000
    assert captured["max_sampling_iter"] == 1000


def test_stanli_cold_subprocess_pins_blas_to_1_on_multicore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    seen_env: dict[str, str] = {}

    def fake_run(cmd, *, env, capture_output, text, timeout, check):
        seen_env.update(env)
        cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        np.savez(cfg["out_npz"], draws=np.ones((20, 1)), lp=np.zeros(20))
        Path(cfg["out_meta"]).write_text(
            json.dumps(
                {
                    "compile_seconds": 0.01,
                    "sample_seconds": 0.1,
                    "warmup_seconds": 0.04,
                    "sampling_seconds": 0.06,
                    "warmup_evals": 10,
                    "sampling_evals": 20,
                    "total_evals": 30,
                    "divergences": 0,
                    "max_treedepth_hits": 0,
                    "stanli_version": "0.45.0",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(stanli.importlib.util, "find_spec", lambda name: object() if name == "stanli" else None)
    monkeypatch.setattr(stanli.subprocess, "run", fake_run)
    sub, _ = stanli.run_stanli_baseline(
        case_id="exact_multimodal_4d",
        stan_file=stan_file,
        chains=4,
        warmup=5,
        samples=5,
        timing_policy="cold",
        cold_subprocess=True,
        cpu_cores_pinned=4,
    )
    assert sub.status == "ok"
    assert seen_env["STAN_NUM_THREADS"] == "4"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert seen_env[k] == "1"


def test_isolated_inproc_peer_pins_blas_to_1_on_multicore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_env: dict[str, str] = {}

    class FakeProc:
        pid = 99998
        returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    def fake_popen(cmd, *, cwd, env, stdout, stderr, text, start_new_session):
        seen_env.update(env)
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps({"status": "ok", "wall_seconds": 0.5, "evals": 100}))
        np.save(out_dir / "draws.npy", np.zeros((4, 10, 2)))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    stan, data, so = tmp_path / "m.stan", tmp_path / "d.json", tmp_path / "m.so"
    for p in (stan, data, so):
        p.write_text("{}")
    cell = co.Cell("b0000-m0", 0, "exact_multimodal_4d", 0, "nutpie", 0)
    cb = co.CellBudget(
        n_draws=40, n_chains=4, threads=4, draws_per_chain=10,
        max_evals=1000, max_seconds=30.0, warmup=10, seed=1, cpus=(0, 1, 2, 3),
    )
    co._run_isolated_inproc_peer("nutpie", cell, cb, stan, data, so, compile_s=1.0)
    assert seen_env["RAYON_NUM_THREADS"] == "4"
    assert seen_env["STAN_NUM_THREADS"] == "4"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert seen_env[k] == "1"


def test_configure_jax_threads_sets_x64_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    co._configure_jax_threads(4)
    assert os.environ.get("JAX_ENABLE_X64") == "1"
    assert "--xla_cpu_multi_thread_eigen=false" in os.environ.get("XLA_FLAGS", "")
    assert "--xla_force_host_platform_device_count=4" in os.environ.get("XLA_FLAGS", "")


def test_numpyro_and_cmdstan_practitioner_hyperparameter_knobs() -> None:
    import inspect

    sig_np = inspect.signature(numpyro_adapter.run_numpyro_nuts)
    assert sig_np.parameters["target_accept_prob"].default == 0.8
    assert sig_np.parameters["max_tree_depth"].default == 10

    sig_cs = inspect.signature(cmdstan.run_cmdstan_baseline)
    assert sig_cs.parameters["adapt_delta"].default is None
    assert sig_cs.parameters["max_treedepth"].default is None

    # Verify blackjax_nuts_adapter sets JAX_ENABLE_X64=1 before importing jax.
    src_bj = Path(blackjax_nuts_adapter.__file__).read_text(encoding="utf-8")
    assert 'os.environ.setdefault("JAX_ENABLE_X64", "1")' in src_bj

    # Verify cmdstan protocol.extra records adapt_delta and max_treedepth.
    src_cs = Path(cmdstan.__file__).read_text(encoding="utf-8")
    assert '"adapt_delta"' in src_cs and '"max_treedepth"' in src_cs


# ---------------------------------------------------------------------------
# 2. v0.8 Active Boards & 9 Pruned Targets
# ---------------------------------------------------------------------------


def test_v08_prunes_9_retired_targets_and_retains_2_bnns() -> None:
    assert len(V08_RETIRED_CASE_IDS) == 9
    expected_retired = {
        "exact_bimodal_2d",
        "friends_few_group_j4",
        "pdb_blr",
        "pdb_arma11",
        "pdb_gp_regr",
        "friends_bnn_xor_moons",
        "friends_digits_bnn",
        "bnn_sinusoidal_tanh3",
        "bnn_forest_fire_tanh3",
    }
    assert set(V08_RETIRED_CASE_IDS) == expected_retired
    assert set(V08_ALL_ACTIVE_CASE_IDS).isdisjoint(expected_retired)
    assert V08_BNN_CASE_IDS == ("bnn_diabetes_tanh3", "friends_breast_cancer_bnn")
    assert all(is_retired_in_v08(cid) for cid in expected_retired)
    assert is_retired_in_v08("blr") and is_retired_in_v08("arma11") and is_retired_in_v08("gp_regr")

    # Promoted models are on active v0.8 boards and resolve cleanly through the orchestrator.
    for cid in V08_PROMOTED_PDB_CASE_IDS:
        assert cid in V08_ALL_ACTIVE_CASE_IDS
        assert cid in ALL_PDB_CASE_IDS
    for split, expected in V08_HEADLINE_SPLITS.items():
        got, resolved = co.resolve_split_cases((), split)
        assert resolved == split
        assert got == expected

    # Zero family leakage and split consistency across v0.8 public vs holdout splits.
    reg = load_split_registry()
    reg.check_no_leakage(V08_HEADLINE_SPLITS["v08_dev"], V08_HEADLINE_SPLITS["v08_val"])
    reg.check_no_leakage(V08_HEADLINE_SPLITS["v08_dev"], V08_HEADLINE_SPLITS["v08_holdout"])
    reg.check_no_leakage(V08_HEADLINE_SPLITS["v08_posteriordb"], V08_HEADLINE_SPLITS["v08_posteriordb_holdout"])
    for cid in V08_HEADLINE_SPLITS["v08_posteriordb_holdout"]:
        entry = reg.get(cid)
        assert entry.split == "holdout" and entry.bench == "held-out", (cid, entry)


# ---------------------------------------------------------------------------
# 3. Promoted Shipped Models: Grade B References, Pools, JAX Mirrors, .num
# ---------------------------------------------------------------------------


def test_reference_summarise_disjoint_pilot_eliminates_highd_mp_false_disputes() -> None:
    """High-D isotropic Gaussian with 24 chains must have 0 BH disputes once PCA pilot is disjoint."""
    rng = np.random.default_rng(2026)
    d, n_draws, n_chains = 120, 400, 24
    draws = {f"x.{j + 1}": rng.standard_normal((n_draws, n_chains)) for j in range(d)}
    ref = reference.summarise(draws, model="iso_120d_test", source="local")
    assert int(reference.disputed(ref).sum()) == 0


@pytest.mark.parametrize("cid", PDB_V08_PROMOTED_CASE_IDS)
def test_promoted_models_are_grade_b_with_scorable_pools_and_numpy_jax_mirror(cid: str) -> None:
    model_name = cid.removeprefix("pdb_")
    reg = load_split_registry()
    entry = reg.get(cid)
    assert entry.reference_grade == "B", f"{cid} must be Grade B, got {entry.reference_grade}"

    ref = reference.load(model_name)
    assert ref is not None and not reference.disputed(ref).any()

    pool_path = ROOT / "models" / "reference" / "posteriordb" / f"{cid}.npz"
    assert pool_path.is_file() and pool_path.stat().st_size <= 1_048_576
    target = get_posteriordb_target(cid)
    assert target.dim == models.ALL_PDB_DIMENSIONS[cid]
    assert target.chains.shape[2] == len(target.param_names)

    # Verify mean and SD of the shipped pool agree closely (< 0.05 SD median, < 0.15 SD max)
    # with the full Grade B reference summary JSON across every scored coordinate.
    flat = target.chains.reshape(-1, len(target.param_names))
    name_to_ref_idx = {n: i for i, n in enumerate(ref.names)}
    mean_drifts = []
    sd_drifts = []
    for j, pname in enumerate(target.param_names):
        ri = name_to_ref_idx[pname]
        ref_loc = float(ref.loc[ri])
        ref_scale = float(ref.scale[ri])
        mean_drifts.append(abs(float(flat[:, j].mean()) - ref_loc) / ref_scale)
        sd_drifts.append(abs(float(flat[:, j].std(ddof=1)) - ref_scale) / ref_scale)
    assert float(np.median(mean_drifts)) < 0.05, f"{cid} median mean drift {np.median(mean_drifts):.4f}"
    assert float(np.max(mean_drifts)) < 0.15, f"{cid} max mean drift {np.max(mean_drifts):.4f}"
    assert float(np.median(sd_drifts)) < 0.05, f"{cid} median sd drift {np.median(sd_drifts):.4f}"

    # Actually execute BOTH RefereeV2 construction AND panels._reference_panel_case end-to-end!
    secret = RefereeSecret(b"v08-promoted-scoring-test-secret!")
    referee = target.referee(n_draws=256, secret=secret, n_null=20)
    assert referee.transform.dim == len(target.param_names)
    pcase = panels._reference_panel_case(cid, seed=0)
    assert pcase.case_id == cid and len(pcase.case_spec.coord_refs) == len(target.param_names)

    # Check JAX mirror on NumPy backend without triggering any network fetch in offline CI.
    m = models.load()[model_name]
    cached_data = models.cache_dir() / f"{m.data_name}.json"
    local_zip = ROOT / "upstream" / "posteriordb" / "posterior_database" / "data" / "data" / f"{m.data_name}.json.zip"
    if not (m.data_shipped or cached_data.is_file() or local_zip.is_file()):
        pytest.skip(f"offline CI without posteriordb submodule or cached {m.data_name}.json")
    data_path = m.data_file(fetch=True)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    fn = _jax_lane.jax_bundle_logp(cid, data, jnp=np)
    for seed in (0, 4):
        pts, lp_tol, grad_tol = _jax_lane.case_parity_spec(cid, target.dim, seed=seed)
        assert lp_tol == _jax_lane.LP_TOL and grad_tol == _jax_lane.GRAD_TOL
        vals = np.array([float(fn(p)) for p in pts], dtype=np.float64)
        assert np.isfinite(vals).all(), f"non-finite logp on {cid} seed={seed}"


# ---------------------------------------------------------------------------
# 4. Native .num Twins & Verified BridgeStan Parity Receipts
# ---------------------------------------------------------------------------


def test_v08_num_twins_and_parity_receipts_pass() -> None:
    receipts_doc = json.loads((ROOT / "models" / "num" / "parity_receipts.json").read_text(encoding="utf-8"))
    by_case = {r["case_id"]: r for r in receipts_doc["receipts"]}
    required_cases = (
        "pdb_diamonds",
        "pdb_radon_variable_intercept_slope_noncentered",
        "radon_varying_slopes",
        "pdb_bym2_offset_only",
        "friends_hmm_regime",
        "friends_weibull_survival",
        "friends_meas_error_missing",
        "friends_mrp_crossed_logistic",
        "friends_horseshoe_sparse",
        "friends_dyadic_network",
    )
    for cid in required_cases:
        assert cid in by_case, f"missing parity receipt for {cid}"
        rec = by_case[cid]
        assert rec["passed"] is True, f"parity receipt failed for {cid}: {rec}"
        assert rec["max_lp_rel_err"] < 1e-10
        assert rec["max_grad_rel_err"] < 1e-10
        assert rec["native_grad_max_rel_err"] is not None, f"missing native-regime grad check for {cid}"
        if cid == "radon_varying_slopes":
            assert rec["native_vs_bb_max_err"] is not None and rec["native_vs_bb_max_err"] < 1e-10
            assert rec["native_grad_max_rel_err"] < 1e-6
        num_file = ROOT / "models" / "num" / f"{rec['model']}.num"
        assert num_file.is_file(), f"missing .num file {num_file}"
