"""Unit tests for pre-v0.8.0 eval suite updates:
1. CPU method roster (drop blackjax_nuts on CPU; keep GPU, SMC, CmdStan diag/dense, Stanli).
2. Stanli adapter hardening (install hint, cpu-1 vs cpu-N phase aggregation, cold subprocess, orchestrator path).
3. Split walltime (compile_s, warmup_s, sample_s, total_s) across runners, apin.run.v1, and GPU scorecard.
"""

from __future__ import annotations

import json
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

from apin_eval import eval_orchestrator as co
from apin_eval.baselines import stanli as stanli_mod
from apin_eval.baselines.stanli import (
    StanliUnavailableError,
    _construct_stanli_model,
    _extract_stanli_phase_metrics,
    run_stanli_baseline,
)


# ---------------------------------------------------------------------------
# 1. CPU & GPU method rosters
# ---------------------------------------------------------------------------


def test_cpu_method_rosters_drop_blackjax_nuts_and_keep_required_peers() -> None:
    from scripts import run_friends_v06_bakeoff as bakeoff

    # Bucket A2 promoted `blackjax_nuts` back into the default CPU peer roster after fixing
    # `max_num_doublings` stripping, finite-init retry, and max_treedepth telemetry.
    assert "blackjax_nuts" in co.PEER_METHODS
    assert "blackjax_nuts" in co.BASELINE_METHODS
    assert "blackjax_nuts" in bakeoff.CPU_DEFAULT_PEERS

    for keep in ("cmdstan_diag_e", "cmdstan_dense_e", "blackjax_nuts", "blackjax_smc", "stanli", "nutpie", "walnutpie", "numpyro"):
        assert keep in co.PEER_METHODS
        assert keep in bakeoff.CPU_DEFAULT_PEERS

    # Explicit peer_max_evals cap still rejects uncapped peers including stanli, blackjax_nuts, and pymc_nutpie.
    for peer in ("stanli", "blackjax_nuts", "blackjax_smc", "cmdstan_diag_e", "cmdstan_dense_e", "pymc_nutpie"):
        with pytest.raises(ValueError, match=f"peer_max_evals.*{peer}"):
            co.make_plan(("exact_bimodal_2d",), [peer], budget={"peer_max_evals": 50_000})


def test_gpu_roster_keeps_blackjax_nuts_t4() -> None:
    from scripts import colab_bench_gpu_t4 as g4

    sys.path.insert(0, str(ROOT / "eval" / "scripts"))
    import export_v05_apin_release as v05

    assert "blackjax_nuts_t4" in g4._POSTERIOR_RUNNER_FNS
    assert "blackjax_nuts_t4" in v05.GPU_METHODS
    assert v05.GPU_COMPARATOR == "blackjax_nuts_t4"


# ---------------------------------------------------------------------------
# 2. Stanli adapter: missing-install hint, phase timing, cold subprocess, orchestrator
# ---------------------------------------------------------------------------


def test_stanli_missing_install_hint_and_orchestrator_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _missing(name: str) -> Any:
        if name == "stanli":
            raise ImportError("No module named 'stanli'")
        return orig_import(name)

    orig_import = stanli_mod.importlib.import_module
    monkeypatch.setattr(stanli_mod.importlib, "import_module", _missing)

    with pytest.raises(StanliUnavailableError) as exc_info:
        stanli_mod._import_stanli()
    msg = str(exc_info.value)
    assert "pip install stanli" in msg
    assert "uv run --with stanli" in msg

    # Inside peer-cell CLI, missing stanli yields clean status="unavailable" without crashing.
    req = {
        "method": "stanli",
        "case_id": "exact_bimodal_2d",
        "cell_seed": 0,
        "stan_file": str(tmp_path / "model.stan"),
        "data_file": str(tmp_path / "data.json"),
        "real_so": str(tmp_path / "model.stan"),
        "n_draws": 100,
        "n_chains": 2,
        "threads": 1,
        "draws_per_chain": 50,
        "warmup": 20,
        "seed": 1,
        "peer_max_evals": 0,
        "package_defaults": False,
    }
    req_file = tmp_path / "req.json"
    out_dir = tmp_path / "out"
    req_file.write_text(json.dumps(req), encoding="utf-8")
    rc = co._run_peer_cell_cli(req_file, out_dir)
    assert rc == 0
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == "unavailable"
    assert "pip install stanli" in res["error"]


def test_stanli_construct_model_and_phase_metrics_cpu1_vs_cpun() -> None:
    seen_kwargs: dict[str, Any] = {}

    class StrictModel:
        def __init__(self, stan_file=None, data=None, seed=None, threads_per_chain=1, parallel_blas=False):
            seen_kwargs.update(
                stan_file=stan_file,
                data=data,
                seed=seed,
                threads_per_chain=threads_per_chain,
                parallel_blas=parallel_blas,
            )

    _construct_stanli_model(
        SimpleNamespace(Model=StrictModel),
        stan_file="models/m.stan",
        data_arg="models/d.json",
        seed=7,
    )
    assert seen_kwargs["threads_per_chain"] == 1
    assert seen_kwargs["parallel_blas"] is False

    # Phase timing: cpu-1 sums across chains; cpu-N takes max across parallel chains.
    stats = np.zeros((4, 30, 7))
    stats[:, :10, 4] = 5  # warmup leapfrogs: 4 * 10 * 5 = 200
    stats[:, 10:, 4] = 8  # sampling leapfrogs: 4 * 20 * 8 = 640
    stats[:, 10:, 5] = 0
    stats[0, 12, 5] = 1  # 1 post-warmup divergence
    fit = SimpleNamespace(
        sampler_stats=stats,
        warmup_seconds=np.array([0.1, 0.2, 0.15, 0.25]),
        sampling_seconds=np.array([0.3, 0.4, 0.35, 0.5]),
        max_treedepth_hits=np.array([0, 1, 0, 2]),
    )
    m_cpu1 = _extract_stanli_phase_metrics(fit, warmup=10, parallel_chains=1)
    assert m_cpu1["warmup_seconds"] == pytest.approx(0.7)
    assert m_cpu1["sampling_seconds"] == pytest.approx(1.55)
    assert (m_cpu1["warmup_evals"], m_cpu1["sampling_evals"], m_cpu1["total_evals"]) == (200, 640, 840)
    assert (m_cpu1["divergences"], m_cpu1["max_treedepth_hits"]) == (1, 3)

    m_cpun = _extract_stanli_phase_metrics(fit, warmup=10, parallel_chains=4)
    assert m_cpun["warmup_seconds"] == pytest.approx(0.25)
    assert m_cpun["sampling_seconds"] == pytest.approx(0.5)

    # Graceful None when warmup_seconds / sampling_seconds are absent.
    fit_minimal = SimpleNamespace(sampler_stats=stats)
    m_min = _extract_stanli_phase_metrics(fit_minimal, warmup=10, parallel_chains=1)
    assert m_min["warmup_seconds"] is None
    assert m_min["sampling_seconds"] is None


def test_stanli_cold_subprocess_threads_phase_timings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")

    def fake_run(cmd, *, env, capture_output, text, timeout, check):
        cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        assert cfg["parallel_chains"] == 2
        assert "save_warmup=True" in cmd[2]
        assert "saved_warmup=cfg['warmup']" in cmd[2]
        np.savez(cfg["out_npz"], draws=np.ones((20, 1)), lp=np.zeros(20))
        Path(cfg["out_meta"]).write_text(
            json.dumps(
                {
                    "compile_seconds": 0.015,
                    "sample_seconds": 0.42,
                    "warmup_seconds": 0.18,
                    "sampling_seconds": 0.24,
                    "warmup_evals": 120,
                    "sampling_evals": 180,
                    "total_evals": 300,
                    "divergences": 0,
                    "max_treedepth_hits": 0,
                    "stanli_version": "0.45.0",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(stanli_mod.importlib.util, "find_spec", lambda name: object() if name == "stanli" else None)
    monkeypatch.setattr(stanli_mod.subprocess, "run", fake_run)
    sub, met = run_stanli_baseline(
        case_id="exact_bimodal_2d",
        stan_file=stan_file,
        chains=2,
        warmup=10,
        samples=10,
        timing_policy="cold",
        cold_subprocess=True,
        cpu_cores_pinned=4,
    )
    assert sub.status == "ok"
    assert sub.oracle_counts == {"log_density_gradient": 300}
    assert met.compile_seconds == pytest.approx(0.015)
    assert met.warmup_seconds == pytest.approx(0.18)
    assert met.sampling_seconds == pytest.approx(0.24)
    assert (met.warmup_evals, met.sampling_evals, met.total_evals) == (120, 180, 300)
    assert met.total_seconds >= 0.0


def test_stanli_cold_subprocess_raises_unavailable_before_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    monkeypatch.setattr(stanli_mod.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        stanli_mod.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("should not spawn subprocess when stanli is absent"),
    )
    with pytest.raises(StanliUnavailableError, match="pip install stanli"):
        run_stanli_baseline(
            case_id="exact_bimodal_2d",
            stan_file=stan_file,
            timing_policy="cold",
            cold_subprocess=True,
        )


def test_isolated_inproc_peer_does_not_double_count_setup_compile_in_total_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeProc:
        pid = 99999
        returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    def fake_popen(cmd, *, cwd, env, stdout, stderr, text, start_new_session):
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "wall_seconds": 1.5,
                    "setup_compile_seconds": 0.3,
                    "evals": 1000,
                }
            ),
            encoding="utf-8",
        )
        np.save(out_dir / "draws.npy", np.zeros((2, 10, 2)))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    stan = tmp_path / "m.stan"
    data = tmp_path / "d.json"
    so = tmp_path / "m.so"
    for p in (stan, data, so):
        p.write_text("{}", encoding="utf-8")
    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "nutpie", 0)
    cb = co.CellBudget(
        n_draws=20, n_chains=2, threads=1, draws_per_chain=10,
        max_evals=1000, max_seconds=30.0, warmup=10, seed=1, cpus=(0,),
    )
    out = co._run_isolated_inproc_peer("nutpie", cell, cb, stan, data, so, compile_s=10.0)
    assert out["status"] == "ok"
    assert out["compile_seconds"] == pytest.approx(10.3)
    assert out["wall_seconds"] == pytest.approx(1.5)
    assert out["total_seconds"] == pytest.approx(11.8)
    assert out["total_seconds"] == pytest.approx(out["compile_seconds"] + out["wall_seconds"])
    assert "setup_compile_seconds" not in out


def test_native_3regime_showcase_total_s_includes_compile_s() -> None:
    from scripts import run_native_3regime_eval as r3

    assert r3._showcase_total_s({"compile_s": 0.04, "wall_time_s": 0.02}) == pytest.approx(0.06)
    assert r3._showcase_total_s({"compile_s": 0.04, "wall_time_s": 0.02, "total_s": 0.075}) == pytest.approx(0.075)


# ---------------------------------------------------------------------------
# 3. Split walltime across orchestrator, JAX peers, native 3-regime, gap table, GPU
# ---------------------------------------------------------------------------


def test_score_cell_and_collect_propagate_split_walltime_without_fabricating(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["full_split", "partial_split"], n_seeds=2, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    from apin_eval.frontier_stan import _canonical_target

    def runner(cell: co.Cell, plan_doc: dict, bundle: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        data = json.loads((bundle / "data.json").read_text(encoding="utf-8"))
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        rng = np.random.default_rng(100 + cell.seed)
        u = _canonical_target(cell.case_id).sample_exact(rng, 200)
        z = np.linalg.solve(a, (u - b).T).T.reshape(2, 100, 2)
        if cell.method == "full_split":
            return {
                "status": "ok",
                "draws": z,
                "wall_seconds": 1.25,
                "compile_seconds": 0.02,
                "warmup_seconds": 0.45,
                "sampling_seconds": 0.78,
                "total_seconds": 1.27,
                "evals": 4000,
                "divergences": 0,
            }
        # partial_split has no warmup/sampling split and no compile_seconds
        return {
            "status": "ok",
            "draws": z,
            "wall_seconds": 0.80,
            "evals": 2500,
            "divergences": 0,
        }

    res = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [res], max_bytes=None)

    full = doc["per_case"][case]["full_split"]
    assert full["median_compile_s"] == pytest.approx(0.02)
    assert full["median_warmup_s"] == pytest.approx(0.45)
    assert full["median_sample_s"] == pytest.approx(0.78)
    assert full["median_sampling_s"] == pytest.approx(0.78)
    assert full["median_total_s"] == pytest.approx(1.27)
    assert full["median_wall_s"] == pytest.approx(1.25)

    part = doc["per_case"][case]["partial_split"]
    assert "median_compile_s" not in part
    assert "median_warmup_s" not in part
    assert "median_sample_s" not in part
    assert "median_total_s" not in part
    assert part["median_wall_s"] == pytest.approx(0.80)


def test_jax_peer_uses_xla_jit_as_compile_seconds_not_bridgestan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval.baselines import _jax_lane, blackjax_smc_adapter, numpyro_adapter
    from apin_eval.contracts import RunSubmission

    stan = tmp_path / "m.stan"
    data = tmp_path / "d.json"
    so = tmp_path / "m.so"
    stan.write_text("parameters { real x; }", encoding="utf-8")
    data.write_text('{"D": 2}', encoding="utf-8")
    so.write_bytes(b"")

    monkeypatch.setitem(
        sys.modules,
        "bridgestan",
        SimpleNamespace(StanModel=lambda *a, **kw: SimpleNamespace(param_unc_num=lambda: 2)),
    )
    monkeypatch.setattr(_jax_lane, "jax_bundle_logp", lambda cid, d: (lambda z: 0.0))
    monkeypatch.setattr(_jax_lane, "bridgestan_lp_grad", lambda m: (lambda x: (0.0, np.zeros(2))))

    fake_draws = np.zeros((2, 10, 2))
    fake_sub = RunSubmission(
        case_id="exact_bimodal_2d",
        method_id="blackjax_smc",
        run_id=0,
        wall_seconds=1.5,
        status="ok",
        draws=fake_draws.reshape(-1, 2),
        oracle_counts={"log_density_gradient": 100, "log_density": 20},
        chains=fake_draws,
    )
    fake_run = numpyro_adapter.JaxPeerRun(
        submission=fake_sub,
        draws_chains=fake_draws,
        parity=None,
        timing=_jax_lane.LaneTiming(jit_s=3.25, sampling_s=1.5, warmup_s=0.0),
        protocol=SimpleNamespace(),  # type: ignore[arg-type]
        sampling_seconds=1.5,
    )
    monkeypatch.setattr(blackjax_smc_adapter, "run_blackjax_smc", lambda **kw: fake_run)
    monkeypatch.setattr(co, "_configure_jax_threads", lambda t: None)

    out = co._exec_inproc_peer_request(
        {
            "method": "blackjax_smc",
            "case_id": "exact_bimodal_2d",
            "cell_seed": 0,
            "stan_file": str(stan),
            "data_file": str(data),
            "real_so": str(so),
            "n_draws": 20,
            "n_chains": 2,
            "threads": 1,
            "draws_per_chain": 10,
            "warmup": 10,
            "seed": 1,
            "peer_max_evals": 0,
            "package_defaults": False,
        }
    )
    assert out["compile_seconds"] == pytest.approx(3.25)
    assert out["jit_seconds"] == pytest.approx(3.25)
    assert out["sampling_seconds"] == pytest.approx(1.5)
    assert "warmup_seconds" not in out
    assert out["total_seconds"] == pytest.approx(4.75)


def test_native_3regime_split_walltime_and_gap_table_formatting() -> None:
    from scripts import run_friends_v06_bakeoff as bakeoff
    from scripts import run_native_3regime_eval as r3

    wt = r3._split_walltime(
        {"compile_seconds": 0.0042, "wall_seconds": 0.35, "total_seconds": 0.35},
        {"warmup_seconds": 0.12, "sampling_seconds": 0.21},
    )
    assert wt == {"compile_s": 0.0042, "warmup_s": 0.12, "sample_s": 0.21, "total_s": 0.35}

    doc = {
        "case_ids": ["exact_bimodal_2d"],
        "methods": ["stanli"],
        "per_case": {
            "exact_bimodal_2d": {
                "stanli": {
                    "n": 2,
                    "status": {"ok": 2},
                    "access_contract": "whitebox",
                    "reliability": "ok",
                    "bias_ess": {"bias_ess": 500.0},
                    "median_compile_s": 0.015,
                    "median_warmup_s": 0.12,
                    "median_sample_s": 0.23,
                    "median_total_s": 0.37,
                    "median_wall_s": 0.35,
                    "median_evals": 4200,
                    "median_max_rhat": 1.002,
                    "median_divs": 0,
                    "seed_diag_clean": [True, True],
                    "seed_max_rhat": [1.001, 1.003],
                }
            }
        },
    }
    md, silent = bakeoff.format_gap_table(doc)
    assert silent == []
    assert "Compile (s) | Warmup (s) | Sample (s) | Total (s)" in md
    assert "| 0.01 | 0.12 | 0.23 | 0.37 | 0.35 |" in md or "| 0.02 | 0.12 | 0.23 | 0.37 | 0.35 |" in md


def test_gpu_scorecard_records_split_walltime_when_present() -> None:
    from apin_eval.contracts import RunSubmission
    from apin_eval.gpu_targets import GPUHighDBimodalTarget
    from scripts import colab_bench_gpu_t4 as g4

    tgt = GPUHighDBimodalTarget(dim=4)
    spec = tgt.build_case_spec()
    rng = np.random.default_rng(1)
    draws = tgt.sample_exact(rng, 200)
    chains = draws.reshape(2, 100, tgt.dim)
    subs = [
        RunSubmission(
            case_id=tgt.case_id,
            method_id="blackjax_nuts_t4",
            run_id=r,
            wall_seconds=5.0 + r,
            status="ok",
            draws=draws,
            chains=chains,
        )
        for r in range(2)
    ]
    timing_by_case = {
        tgt.case_id: [
            {"compile_s": 2.0, "warmup_s": 1.0, "sample_s": 1.5, "total_s": 5.0},
            {"compile_s": 2.4, "warmup_s": 1.2, "sample_s": 1.7, "total_s": 6.0},
        ]
    }
    payload = g4._scorecard_to_payload(
        method_id="blackjax_nuts_t4",
        role="baseline",
        precision="fp32",
        timing_mode="cold",
        access_contract="whitebox",
        method_summary="test",
        cases=[spec],
        subs=subs,
        gpu_meta={"gpu": "test"},
        expected_replicates=2,
        timing_by_case=timing_by_case,
    )
    row = payload["metrics"]["cases"][0]
    assert row["compile_s"] == pytest.approx(2.2)
    assert row["warmup_s"] == pytest.approx(1.1)
    assert row["sample_s"] == pytest.approx(1.6)
    assert row["total_s"] == pytest.approx(5.5)

    # Without timing_by_case, split walltime fields are omitted cleanly.
    payload_legacy = g4._scorecard_to_payload(
        method_id="blackjax_nuts_t4",
        role="baseline",
        precision="fp32",
        timing_mode="cold",
        access_contract="whitebox",
        method_summary="test",
        cases=[spec],
        subs=subs,
        gpu_meta={"gpu": "test"},
        expected_replicates=2,
    )
    row_legacy = payload_legacy["metrics"]["cases"][0]
    for k in ("compile_s", "warmup_s", "sample_s", "total_s"):
        assert k not in row_legacy


def test_run_numenomics_native_reports_unsupported_on_clean_stan_import_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apin_eval.baselines import numenomics_adapter as na

    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    stan = tmp_path / "model.stan"
    stan.write_text("functions { real f(real x) { return x; } } parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")

    # Clean rc=1 stan-import refusal -> status="unsupported"
    monkeypatch.setattr(
        na.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "numenomics-worker: stan-import failed: unsupported Stan construct `functions` on line 1\n",
        ),
    )
    out_refused = na.run_numenomics_native(
        case_id="pdb_lotka_volterra",
        model_file=stan,
        data_file=None,
        worker_binary=worker,
        regime="ported",
    )
    assert out_refused["status"] == "unsupported"
    assert "stan-import failed:" in (out_refused["error"] or "")

    # Non-refusal crash (e.g. rc=139 or panic without stan-import prefix) -> stays status="crash"
    monkeypatch.setattr(
        na.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd,
            139,
            "",
            "numenomics-worker: stan-import failed: fake segfault\n",
        ),
    )
    out_sig = na.run_numenomics_native(
        case_id="pdb_lotka_volterra",
        model_file=stan,
        data_file=None,
        worker_binary=worker,
        regime="ported",
    )
    assert out_sig["status"] == "crash"

    monkeypatch.setattr(
        na.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "thread 'main' panicked at runtime: unexpected NaN\n",
        ),
    )
    out_panic = na.run_numenomics_native(
        case_id="pdb_lotka_volterra",
        model_file=stan,
        data_file=None,
        worker_binary=worker,
        regime="ported",
    )
    assert out_panic["status"] == "crash"
