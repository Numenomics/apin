"""Tests for apin v0.10.0 harness & measurement queue:
1. `max_rss_mb` peak RSS capture via `wait4` / `getrusage` and schema propagation.
2. Wall-time to 400 Min-ESS (`warm` & `cold`) and 400 Bias-ESS metrics with convergence gating.
3. `Turing.jl` (`AdvancedHMC`) peer runner (`turing_nuts`) & prerequisite detection.
4. CmdStan / BridgeStan `--O1` & C++ `-O3` / `-march=native` optimization flag audit.
5. ABBA interleaved gradient evaluation micro-benchmark (linear drift cancellation + CLI smoke).
"""

from __future__ import annotations

import json
import math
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

from apin_eval import abba_bench
from apin_eval import eval_orchestrator as co
from apin_eval import rusage as rusage_mod
from apin_eval import stan_toolchain
from apin_eval.baselines import _meter, cmdstan, cmdstan_pathfinder_adapter, turing_adapter
from apin_eval.diagnostics import (
    TARGET_ESS_400,
    compute_time_to_400_bias_ess,
    compute_time_to_400_min_ess,
)


# ---------------------------------------------------------------------------
# 1. max_rss_mb logging & schema propagation
# ---------------------------------------------------------------------------


def test_rusage_conversion_and_real_subprocess_max_rss_mb() -> None:
    assert rusage_mod.ru_maxrss_to_mb(None) is None
    assert rusage_mod.ru_maxrss_to_mb(0) is None
    assert rusage_mod.ru_maxrss_to_mb(-5) is None
    assert rusage_mod.valid_rss_mb(True) is None
    assert rusage_mod.valid_rss_mb(math.nan) is None
    assert rusage_mod.valid_rss_mb(math.inf) is None
    assert rusage_mod.valid_rss_mb(42.12345) == pytest.approx(42.123)

    self_rss = rusage_mod.current_process_max_rss_mb()
    assert self_rss is not None and self_rss > 0.0

    # Spawn a real Python child allocating ~4 MiB and verify wait4 captures positive max_rss_mb.
    res = rusage_mod.run_with_rusage(
        [sys.executable, "-c", "buf = bytearray(4 * 1024 * 1024); print(len(buf))"],
        timeout=15.0,
    )
    assert res.returncode == 0
    assert res.stdout.strip() == str(4 * 1024 * 1024)
    assert isinstance(res, subprocess.CompletedProcess)
    assert res.max_rss_mb is not None and res.max_rss_mb >= 4.0


def test_rusage_timeout_kills_process_group_and_raises() -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        rusage_mod.run_with_rusage(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=0.15,
        )


def test_max_rss_mb_and_time_to_400_propagate_through_orchestrator_and_export(tmp_path: Path) -> None:
    from apin_eval.frontier_stan import _canonical_target

    sys.path.insert(0, str(ROOT / "eval" / "scripts"))
    import export_v05_apin_release as v05

    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["converged_m", "nonconv_m", "legacy_m"], n_seeds=2, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell: co.Cell, plan_doc: dict, bundle: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        data = json.loads((bundle / "data.json").read_text(encoding="utf-8"))
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        rng = np.random.default_rng(1000 + cell.seed)
        u = _canonical_target(cell.case_id).sample_exact(rng, 200)
        z = np.linalg.solve(a, (u - b).T).T.reshape(2, 100, 2)

        if cell.method == "converged_m":
            return {
                "status": "ok",
                "draws": z,
                "wall_seconds": 1.0,
                "compile_seconds": 0.5,
                "warmup_seconds": 0.4,
                "sampling_seconds": 0.6,
                "total_seconds": 1.5,
                "evals": 2000,
                "divergences": 0,
                "max_rss_mb": 128.5 + 10.0 * cell.seed,
            }
        if cell.method == "nonconv_m":
            # Seed 0 stuck on distinct constant chains -> R-hat = inf, ESS = 0 -> non-converged.
            z_bad = z.copy()
            if cell.seed == 0:
                z_bad[0, :, :] = 1.0
                z_bad[1, :, :] = -1.0
            return {
                "status": "ok",
                "draws": z_bad,
                "wall_seconds": 1.0,
                "compile_seconds": 0.2,
                "evals": 2000,
                "divergences": 0,
                "max_rss_mb": 64.0,
            }
        # legacy_m omits max_rss_mb and split phase timings
        return {
            "status": "ok",
            "draws": z,
            "wall_seconds": 0.8,
            "evals": 1500,
            "divergences": 0,
        }

    res = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [res], max_bytes=None)

    # CELLS_COLUMNS must remain untouched for backward schema compatibility.
    assert tuple(doc["cells_columns"]) == v05.CELLS_COLUMNS

    conv = doc["per_case"][case]["converged_m"]
    assert conv["seed_max_rss_mb"] == [128.5, 138.5]
    assert conv["median_max_rss_mb"] == pytest.approx(133.5)
    assert conv["max_rss_mb"] == pytest.approx(138.5)
    assert conv["time_to_400_min_ess_warm_s"] is not None and conv["time_to_400_min_ess_warm_s"] > 0.0
    assert conv["time_to_400_min_ess_cold_s"] == pytest.approx(conv["time_to_400_min_ess_warm_s"] + 0.5, rel=1e-5)
    assert conv["time_to_400_bias_ess_s"] is not None and conv["time_to_400_bias_ess_s"] > 0.0

    # Non-converged seed 0 must produce None (never 0.0) and block cell-level survivor bias.
    nonconv = doc["per_case"][case]["nonconv_m"]
    assert nonconv["seed_time_to_400_min_ess_warm_s"][0] is None
    assert nonconv["seed_time_to_400_min_ess_cold_s"][0] is None
    assert nonconv["time_to_400_min_ess_warm_s"] is None
    assert nonconv["time_to_400_min_ess_cold_s"] is None

    # Historical / legacy run without max_rss_mb omits max_rss_mb cleanly.
    legacy = doc["per_case"][case]["legacy_m"]
    assert "max_rss_mb" not in legacy
    assert "median_max_rss_mb" not in legacy
    assert "seed_max_rss_mb" not in legacy

    # Export apin_context passes through new fields only when present (zero impact on historical exports).
    ctx_conv = v05.apin_context(conv)
    assert ctx_conv["max_rss_mb"] == pytest.approx(133.5)
    assert ctx_conv["time_to_400_min_ess_warm_s"] == conv["time_to_400_min_ess_warm_s"]
    assert ctx_conv["time_to_400_min_ess_cold_s"] == conv["time_to_400_min_ess_cold_s"]
    assert ctx_conv["time_to_400_bias_ess_s"] == conv["time_to_400_bias_ess_s"]

    ctx_hist = v05.apin_context({"bias_ess": {"bias_ess": 200.0}, "median_wall_s": 1.0})
    assert "max_rss_mb" not in ctx_hist
    assert "time_to_400_min_ess_warm_s" not in ctx_hist
    assert "time_to_400_min_ess_cold_s" not in ctx_hist
    assert "time_to_400_bias_ess_s" not in ctx_hist

    # JSON serialization never crashes or writes NaN/Inf.
    raw_json = co.dump_run(doc).decode("utf-8")
    parsed = json.loads(raw_json)
    assert parsed["per_case"][case]["nonconv_m"]["time_to_400_min_ess_warm_s"] is None


# ---------------------------------------------------------------------------
# 2. Wall-Time to 400 Min-ESS & Bias-ESS unit math & edge cases
# ---------------------------------------------------------------------------


def test_compute_time_to_400_min_ess_and_bias_ess_math_and_edge_cases() -> None:
    assert TARGET_ESS_400 == 400.0

    # Exact fixed point at min_ess == 400: warm == wall_s, cold == compile_s + wall_s.
    w, c = compute_time_to_400_min_ess(
        min_ess_bulk=600.0,
        min_ess_tail=400.0,
        wall_seconds=2.5,
        warmup_seconds=1.0,
        sampling_seconds=1.5,
        compile_seconds=10.0,
        converged=True,
        max_rhat=1.005,
    )
    assert w == pytest.approx(2.5)
    assert c == pytest.approx(12.5)

    # Split-aware scaling: warmup fixed (1.0s), sampling scaled by 400/200 = 2x -> 1.0 + 3.0 = 4.0s.
    w2, c2 = compute_time_to_400_min_ess(
        min_ess_bulk=200.0,
        min_ess_tail=300.0,
        wall_seconds=2.5,
        warmup_seconds=1.0,
        sampling_seconds=1.5,
        compile_seconds=5.0,
        converged=True,
        max_rhat=1.01,
    )
    assert w2 == pytest.approx(4.0)
    assert c2 == pytest.approx(9.0)

    # Without phase split: wall_s * (400 / min_ess).
    w3, c3 = compute_time_to_400_min_ess(
        min_ess_bulk=800.0,
        wall_seconds=2.0,
        compile_seconds=3.0,
        converged=True,
    )
    assert w3 == pytest.approx(1.0)
    assert c3 == pytest.approx(4.0)

    # Non-converged / zero-ESS / invalid status -> (None, None), NEVER 0.0.
    assert compute_time_to_400_min_ess(min_ess_bulk=500.0, wall_seconds=1.0, converged=False) == (None, None)
    assert compute_time_to_400_min_ess(min_ess_bulk=500.0, wall_seconds=1.0, max_rhat=1.12) == (None, None)
    assert compute_time_to_400_min_ess(min_ess_bulk=0.0, wall_seconds=1.0, converged=True) == (None, None)
    assert compute_time_to_400_min_ess(min_ess_bulk=500.0, min_ess_tail=0.0, wall_seconds=1.0, converged=True) == (None, None)
    assert compute_time_to_400_min_ess(min_ess_bulk=math.nan, wall_seconds=1.0, converged=True) == (None, None)
    assert compute_time_to_400_min_ess(min_ess_bulk=500.0, wall_seconds=0.0, converged=True) == (None, None)
    assert compute_time_to_400_min_ess(min_ess_bulk=500.0, wall_seconds=1.0, status="timeout") == (None, None)

    # Bias-ESS scaling and gating.
    assert compute_time_to_400_bias_ess(bias_ess=200.0, wall_seconds=1.5) == pytest.approx(3.0)
    assert compute_time_to_400_bias_ess(bias_ess=800.0, wall_seconds=2.0, sampling_seconds=1.2) == pytest.approx(1.4)
    assert compute_time_to_400_bias_ess(bias_ess=0.0, wall_seconds=1.0) is None
    assert compute_time_to_400_bias_ess(bias_ess=500.0, wall_seconds=1.0, max_rhat=1.2) is None
    assert compute_time_to_400_bias_ess(bias_ess=500.0, wall_seconds=1.0, status="crash") is None


# ---------------------------------------------------------------------------
# 3. Turing.jl (AdvancedHMC) peer runner & prerequisite detection
# ---------------------------------------------------------------------------


def test_turing_prerequisite_detection_missing_julia_and_missing_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing Julia binary -> clean unavailable with actionable install hint.
    monkeypatch.setattr(turing_adapter, "discover_julia_binary", lambda julia_bin=None: None)
    pr_no_jl = turing_adapter.check_turing_prerequisites()
    assert not pr_no_jl.available
    assert pr_no_jl.julia_bin is None
    assert pr_no_jl.reason is not None and "AdvancedHMC" in pr_no_jl.reason

    # Julia binary present, but AdvancedHMC missing.
    monkeypatch.setattr(turing_adapter, "discover_julia_binary", lambda julia_bin=None: Path("/usr/bin/julia"))
    monkeypatch.setattr(
        turing_adapter.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "JULIA_VERSION=1.11.2\nPKG:Turing=MISSING\nPKG:AdvancedHMC=MISSING\nPKG:LogDensityProblems=2.1.1\n", ""
        ),
    )
    pr_missing_pkg = turing_adapter.check_turing_prerequisites()
    assert not pr_missing_pkg.available
    assert pr_missing_pkg.julia_version == "1.11.2"
    assert "AdvancedHMC" in (pr_missing_pkg.reason or "")

    # All required packages present -> available=True with clean version tag.
    monkeypatch.setattr(
        turing_adapter.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "JULIA_VERSION=1.11.2\nPKG:Turing=0.35.1\nPKG:AdvancedHMC=0.6.3\nPKG:LogDensityProblems=2.1.1\n", ""
        ),
    )
    pr_ok = turing_adapter.check_turing_prerequisites()
    assert pr_ok.available
    assert pr_ok.package_version == "julia-1.11.2+Turing-0.35.1+AdvancedHMC-0.6.3"


def test_turing_baseline_mocked_subprocess_protocol_timing_and_orchestrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "turing_nuts" in co.PEER_METHODS
    assert "turing_nuts" in co._RETRY_BASE_METHODS

    stan = tmp_path / "model.stan"
    data = tmp_path / "data.json"
    real_so = tmp_path / "model_model.so"
    stan.write_text("parameters { real x; real y; } model { x ~ std_normal(); y ~ std_normal(); }", encoding="utf-8")
    data.write_text('{"D": 2}', encoding="utf-8")
    real_so.write_bytes(b"fake_so")

    fake_prereqs = turing_adapter.TuringPrerequisites(
        available=True,
        julia_bin="/usr/bin/julia",
        julia_version="1.11.2",
        julia_project=None,
        packages={"Turing": "0.35.1", "AdvancedHMC": "0.6.3", "LogDensityProblems": "2.1.1"},
    )
    seen_cmds: list[list[str]] = []
    seen_envs: list[dict[str, str]] = []

    def fake_run(cmd, *, env, capture_output, text, timeout, check):
        seen_cmds.append(list(cmd))
        seen_envs.append(dict(env))
        # Script args: script, lib_path, data_file, out_draws, out_meta, chains, warmup, samples, ...
        script_idx = next(i for i, a in enumerate(cmd) if a.endswith("run_turing_nuts.jl"))
        out_draws = Path(cmd[script_idx + 3])
        out_meta = Path(cmd[script_idx + 4])
        n_chains = int(cmd[script_idx + 5])
        n_samples = int(cmd[script_idx + 7])
        rng = np.random.default_rng(123)
        draws = rng.normal(size=(n_chains, n_samples, 2)).astype("<f8")
        draws.tofile(out_draws)
        out_meta.write_text(
            json.dumps(
                {
                    "dim": 2,
                    "n_chains": n_chains,
                    "n_samples": n_samples,
                    "compile_seconds": 4.2,
                    "sample_seconds": 0.95,
                    "warmup_seconds": 0.40,
                    "sampling_seconds": 0.55,
                    "warmup_evals": 1200,
                    "sampling_evals": 1800,
                    "total_evals": 3000,
                    "divergences": 1,
                    "max_treedepth_hits": 2,
                    "max_treedepth_pct": 1.0,
                    "julia_threads": 4,
                }
            ),
            encoding="utf-8",
        )
        return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=312.5)

    monkeypatch.setattr(turing_adapter.subprocess, "run", fake_run)
    sub, met, draws_3d = turing_adapter.run_turing_baseline(
        case_id="exact_bimodal_2d",
        stan_file=stan,
        data_file=data,
        real_so=real_so,
        meter_so=tmp_path / "no_meter.so",
        chains=4,
        warmup=100,
        samples=50,
        seed=7,
        cpu_cores_pinned=4,
        prereqs=fake_prereqs,
    )
    assert sub.status == "ok"
    assert draws_3d is not None and draws_3d.shape == (4, 50, 2)
    assert sub.draws is not None and sub.draws.shape == (200, 2)
    assert sub.max_rss_mb == pytest.approx(312.5)
    assert met.compile_seconds == pytest.approx(4.2)
    assert met.warmup_seconds == pytest.approx(0.40)
    assert met.sampling_seconds == pytest.approx(0.55)
    assert met.total_seconds == pytest.approx(5.15)
    assert met.total_evals == 3000
    assert met.divergences == 1
    assert met.max_treedepth_hits == 2
    assert met.max_rss_mb == pytest.approx(312.5)
    assert "--threads=4" in seen_cmds[0]
    assert "--startup-file=no" in seen_cmds[0]
    for blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert seen_envs[0][blas_var] == "1"
    assert seen_envs[0]["JULIA_NUM_THREADS"] == "4"

    # When Julia is unavailable, orchestrator turns TuringUnavailableError into clean status="unavailable".
    monkeypatch.setattr(turing_adapter, "discover_julia_binary", lambda julia_bin=None: None)
    monkeypatch.setattr(co, "_precompiled_real_so", lambda sf: (real_so, 0.01))
    plan = co.make_plan(("exact_bimodal_2d",), ["turing_nuts"], n_seeds=1, n_draws=40)
    cell = co.Cell(**plan["cells"][0])
    out_unavail = co.run_method_cell(cell, plan, tmp_path, (0, None))
    assert out_unavail["status"] == "unavailable"
    assert "Julia" in (out_unavail.get("error") or "")


@pytest.mark.skipif(
    not turing_adapter.is_turing_available(),
    reason="Julia + AdvancedHMC/Turing.jl not installed in this environment",
)
def test_turing_live_prerequisites_smoke() -> None:
    pr = turing_adapter.check_turing_prerequisites()
    assert pr.available
    assert pr.julia_bin is not None
    assert pr.julia_version is not None


# ---------------------------------------------------------------------------
# 4. CmdStan --O1 & C++ -O3 / -march=native optimization flag audit
# ---------------------------------------------------------------------------


def test_stan_toolchain_flags_and_cmdstan_tuned_tree_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "--O1" in stan_toolchain.STANC_ARGS
    assert stan_toolchain.CXX_OPTIM_LEVEL == "3"
    assert "O=3" in stan_toolchain.MAKE_LOCAL
    assert "CXXFLAGS_OPTIM=-march=native" in stan_toolchain.MAKE_LOCAL
    assert "STANCFLAGS+=--O1" in stan_toolchain.MAKE_LOCAL

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    stock = tmp_path / "cmdstan-2.38.0"
    (stock / "bin").mkdir(parents=True)
    (stock / "make").mkdir(parents=True)
    (stock / "makefile").write_text("CMDSTAN_VERSION := 2.38.0\n", encoding="utf-8")
    (stock / "bin" / "stanc").write_text("#!/bin/sh\n", encoding="utf-8")

    stock_audit = stan_toolchain.audit_stan_build_flags(stock)
    assert not stock_audit["ok"]
    assert not stock_audit["stanc_o1"]
    assert not stock_audit["cxx_o3"]

    tuned = stan_toolchain.tuned_tree(stock)
    tuned_audit = stan_toolchain.audit_stan_build_flags(tuned)
    assert tuned_audit["ok"] is True
    assert tuned_audit["stanc_o1"] is True
    assert tuned_audit["cxx_o3"] is True
    assert tuned_audit["march_native"] is True
    # Already-tuned tree is idempotent (no redundant nested copy).
    assert stan_toolchain.tuned_tree(tuned) == tuned

    # Direct `run_cmdstan_baseline` build (no prebuilt_binary) MUST build inside `tuned_tree(stock)`!
    seen_make_cmds: list[list[str]] = []

    def fake_run_pg(cmd: list[str], *, env: Any = None, timeout: float | None = None) -> Any:
        if cmd[0] == "make":
            seen_make_cmds.append(list(cmd))
            exe = Path(cmd[3])
            exe.write_text("", encoding="utf-8")
            return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=50.0)
        out_arg = next(a for a in cmd if a.startswith("file="))
        out_prefix = Path(out_arg.split("=", 1)[1])
        body = "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,x\n-1.0,0.9,0.1,2,4,0,1.0,0.2\n-1.1,0.9,0.1,2,4,0,1.0,0.3\n"
        for ch in (1, 2):
            out_prefix.with_name(f"{out_prefix.stem}_{ch}.csv").write_text(body, encoding="utf-8")
        return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=88.5)

    monkeypatch.setattr(cmdstan, "run_process_group", fake_run_pg)
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    sub, met = cmdstan.run_cmdstan_baseline(
        case_id="c",
        stan_file=stan_file,
        chains=2,
        warmup=2,
        samples=2,
        timing_policy="cold",
        cmdstan_path=stock,
    )
    assert sub.status == "ok"
    assert len(seen_make_cmds) == 1
    assert seen_make_cmds[0][1] == "-C"
    assert Path(seen_make_cmds[0][2]) == tuned
    assert stan_toolchain.audit_stan_build_flags(Path(seen_make_cmds[0][2]))["ok"] is True
    extra = dict(met.protocol.extra)
    assert "--O1" in extra["stanc_flags"]
    assert "-O3" in extra["cxx_optim"]
    assert "-march=native" in extra["cxx_optim"]
    assert met.max_rss_mb == pytest.approx(88.5)
    assert sub.max_rss_mb == pytest.approx(88.5)

    # Same verification for `run_cmdstan_pathfinder` direct build!
    pf_make_cmds: list[list[str]] = []

    def fake_pf_pg(cmd: list[str], *, env: Any = None, timeout: float | None = None) -> Any:
        if cmd[0] == "make":
            pf_make_cmds.append(list(cmd))
            Path(cmd[3]).write_text("", encoding="utf-8")
            return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=40.0)
        out_arg = next(a for a in cmd if a.startswith("file="))
        Path(out_arg.split("=", 1)[1]).write_text("lp_approx__,lp__,path__,x\n-1.0,-1.0,1,0.5\n", encoding="utf-8")
        return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=72.0)

    monkeypatch.setattr(cmdstan_pathfinder_adapter, "run_process_group", fake_pf_pg)
    sub_pf, met_pf = cmdstan_pathfinder_adapter.run_cmdstan_pathfinder(
        case_id="c",
        stan_file=stan_file,
        timing_policy="cold",
        cmdstan_path=stock,
    )
    assert sub_pf.status == "ok"
    assert Path(pf_make_cmds[0][2]) == tuned
    assert "--O1" in dict(met_pf.protocol.extra)["stanc_flags"]
    assert "-O3" in dict(met_pf.protocol.extra)["cxx_optim"]
    assert met_pf.max_rss_mb == pytest.approx(72.0)

    # BridgeStan `compile_real_model` passes `--O1` via `stanc_args` and sets `BRIDGESTAN` to tuned tree.
    bs_stock = tmp_path / "bridgestan-2.9.0"
    (bs_stock / "make").mkdir(parents=True)
    (bs_stock / "Makefile").write_text("all:\n", encoding="utf-8")
    captured_bs: dict[str, Any] = {}

    def fake_compile_model(stan_path: str, *, make_args: list[str], stanc_args: list[str]) -> str:
        captured_bs["make_args"] = list(make_args)
        captured_bs["stanc_args"] = list(stanc_args)
        captured_bs["bridgestan_env"] = stan_toolchain.audit_stan_build_flags(Path(os.environ["BRIDGESTAN"]))
        so = tmp_path / "m_model.so"
        so.write_bytes(b"")
        return str(so)

    import os

    fake_bs = SimpleNamespace(
        compile=SimpleNamespace(get_bridgestan_path=lambda: str(bs_stock)),
        compile_model=fake_compile_model,
    )
    _meter.compile_real_model(stan_file, bridgestan_module=fake_bs)
    assert "--O1" in captured_bs["stanc_args"]
    assert "STAN_THREADS=true" in captured_bs["make_args"]
    assert captured_bs["bridgestan_env"]["ok"] is True


# ---------------------------------------------------------------------------
# 5. ABBA gradient micro-benchmark harness
# ---------------------------------------------------------------------------


def test_abba_cancels_linear_thermal_drift_exactly() -> None:
    """Under strong linear clock drift d(k) = base + slope * k, every ABBA quartet cancels drift exactly."""
    eval_a, eval_b = abba_bench.make_synthetic_grad_evaluators(dim=4, extra_work_a=1, extra_work_b=1)

    # Deterministic synthetic clock:
    # True cost: A = 2000 ns/eval, B = 1000 ns/eval (exact 2.0x speedup for B over A).
    # Massive linear drift: +300 ns/eval per slot index s!
    slot_idx = 0
    now_ns = 0
    n_iters = 100
    pattern = "ABBA"

    def fake_clock_ns() -> int:
        nonlocal slot_idx, now_ns
        # Called twice per slot: t0 then t1.
        is_end = (slot_idx % 2) == 1
        k = slot_idx // 2
        slot_idx += 1
        if is_end:
            sym = pattern[k % 4]
            true_cost = 2000 if sym == "A" else 1000
            drift = 300 * k
            now_ns += (true_cost + drift) * n_iters
        return now_ns

    res = abba_bench.run_abba_grad_benchmark(
        eval_a,
        eval_b,
        n_blocks=8,
        iters_per_slot=n_iters,
        warmup_iters=0,
        mode="abba",
        seed=42,
        clock_ns=fake_clock_ns,
    )
    assert res.parity.passed is True
    assert res.drift_a_pct > 100.0  # huge linear drift present in raw A/B series!
    # Every quartet's linear drift cancels identically: diff == 2000 - 1000 == 1000.0 ns/eval!
    for q in res.quartets:
        assert q.diff_ns_per_eval == pytest.approx(1000.0, abs=1e-9)
    assert res.median_diff_ns == pytest.approx(1000.0, abs=1e-9)
    assert res.sign_test_p_value < 0.01


def test_abba_parity_gate_and_cli_smoke(tmp_path: Path) -> None:
    # Parity gate rejects mismatched gradients.
    ev_a = abba_bench.CallableGradEvaluator("A", lambda x: (-0.5 * float(x @ x), -x), dim=3)
    ev_bad = abba_bench.CallableGradEvaluator("B_bad", lambda x: (-0.5 * float(x @ x), -2.0 * x), dim=3)
    with pytest.raises(ValueError, match="ABBA parity check failed"):
        abba_bench.run_abba_grad_benchmark(ev_a, ev_bad, n_blocks=2, iters_per_slot=10, warmup_iters=0)

    # CLI smoke test via scripts/bench_abba_grad.py
    out_json = tmp_path / "abba.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "bench_abba_grad.py"),
            "--synthetic-dim",
            "8",
            "--blocks",
            "6",
            "--iters",
            "150",
            "--warmup",
            "50",
            "--mode",
            "abba-baab",
            "--json-out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ABBA Gradient Micro-Benchmark" in proc.stdout
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == abba_bench.ABBA_BENCH_SCHEMA
    assert doc["dim"] == 8
    assert doc["mode"] == "abba-baab"
    assert len(doc["quartets"]) == 6
    assert [q["order"] for q in doc["quartets"]] == ["ABBA", "BAAB", "ABBA", "BAAB", "ABBA", "BAAB"]
    assert doc["parity"]["passed"] is True
    assert doc["summary"]["median_a_ns_per_eval"] > 0.0
    assert doc["summary"]["median_b_ns_per_eval"] > 0.0
    assert doc["max_rss_mb"] is not None and doc["max_rss_mb"] > 0.0


# ---------------------------------------------------------------------------
# 6. Regression tests for R1 P1/P2 audit findings (#3-#6, #8-#12)
# ---------------------------------------------------------------------------


def test_turing_budget_refuses_unmetered_fallback_missing_ledger_and_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #3: mandatory budget enforcement, authoritative ledger, and pre-compile prereq check."""
    stan = tmp_path / "m.stan"
    data = tmp_path / "d.json"
    real_so = tmp_path / "m_model.so"
    meter_so = tmp_path / "libapin_meter.so"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    data.write_text('{"D": 1}', encoding="utf-8")
    real_so.write_bytes(b"so")
    meter_so.write_bytes(b"meter")

    fake_prereqs = turing_adapter.TuringPrerequisites(
        available=True,
        julia_bin="/usr/bin/julia",
        julia_version="1.11.2",
        julia_project=None,
        packages={"AdvancedHMC": "0.6.3", "LogDensityProblems": "2.1.1"},
    )

    # 3a. max_evals > 0 with missing meter_so MUST raise MeterUnavailableError (no silent unmetered fallback).
    with pytest.raises(_meter.MeterUnavailableError, match="requires libapin_meter.so"):
        turing_adapter.run_turing_baseline(
            case_id="c",
            stan_file=stan,
            data_file=data,
            real_so=real_so,
            meter_so=tmp_path / "does_not_exist.so",
            max_evals=500,
            prereqs=fake_prereqs,
        )

    # 3b. Metered run missing counts ledger MUST fail closed (never substitute leapfrog steps).
    def fake_run_no_ledger(cmd, *, env, capture_output, text, timeout, check):
        idx = next(i for i, a in enumerate(cmd) if a.endswith("run_turing_nuts.jl"))
        np.zeros((2, 10, 1), dtype="<f8").tofile(Path(cmd[idx + 3]))
        Path(cmd[idx + 4]).write_text(
            json.dumps(
                {
                    "dim": 1,
                    "n_chains": 2,
                    "n_samples": 10,
                    "compile_seconds": 0.1,
                    "sample_seconds": 0.1,
                    "total_evals": 100,
                    "divergences": 0,
                }
            ),
            encoding="utf-8",
        )
        return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=50.0)

    monkeypatch.setattr(turing_adapter.subprocess, "run", fake_run_no_ledger)
    sub_nl, _, draws_nl = turing_adapter.run_turing_baseline(
        case_id="c",
        stan_file=stan,
        data_file=data,
        real_so=real_so,
        meter_so=meter_so,
        max_evals=500,
        chains=2,
        warmup=10,
        samples=10,
        prereqs=fake_prereqs,
    )
    assert sub_nl.status == "crash"
    assert draws_nl is None
    assert "missing authoritative apin-meter counts ledger" in (sub_nl.error or "")

    # 3c. Metered run with budget_rejects > 0 MUST report status="invalid" (never "ok").
    def fake_run_budget_exhausted(cmd, *, env, capture_output, text, timeout, check):
        idx = next(i for i, a in enumerate(cmd) if a.endswith("run_turing_nuts.jl"))
        np.zeros((2, 10, 1), dtype="<f8").tofile(Path(cmd[idx + 3]))
        Path(cmd[idx + 4]).write_text(
            json.dumps(
                {
                    "dim": 1,
                    "n_chains": 2,
                    "n_samples": 10,
                    "compile_seconds": 0.1,
                    "sample_seconds": 0.1,
                    "total_evals": 500,
                    "divergences": 0,
                }
            ),
            encoding="utf-8",
        )
        Path(env["APIN_METER_COUNTS_FILE"]).write_text(
            json.dumps(
                {
                    "log_density_calls": 0,
                    "log_density_grad_calls": 500,
                    "grad_equiv_evals": 500,
                    "total_evals": 500,
                    "budget_rejects": 17,
                }
            ),
            encoding="utf-8",
        )
        return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=55.0)

    monkeypatch.setattr(turing_adapter.subprocess, "run", fake_run_budget_exhausted)
    sub_ex, met_ex, _ = turing_adapter.run_turing_baseline(
        case_id="c",
        stan_file=stan,
        data_file=data,
        real_so=real_so,
        meter_so=meter_so,
        max_evals=500,
        chains=2,
        warmup=10,
        samples=10,
        prereqs=fake_prereqs,
    )
    assert sub_ex.status == "invalid"
    assert "budget_exceeded" in (sub_ex.error or "")
    assert sub_ex.oracle_counts["budget_rejects"] == 17
    assert met_ex.evals_source == "apin_meter"

    # 3d. Orchestrator fails fast BEFORE expensive BridgeStan compilation when Julia is missing.
    compile_called = False

    def fail_if_compiled(_sf: Path):
        nonlocal compile_called
        compile_called = True
        raise AssertionError("_precompiled_real_so must not run when Julia is unavailable")

    monkeypatch.setattr(turing_adapter, "discover_julia_binary", lambda julia_bin=None: None)
    monkeypatch.setattr(co, "_precompiled_real_so", fail_if_compiled)
    plan = co.make_plan(("exact_bimodal_2d",), ["turing_nuts"], n_seeds=1, n_draws=40)
    out = co.run_method_cell(co.Cell(**plan["cells"][0]), plan, tmp_path, (0, None))
    assert out["status"] == "unavailable"
    assert compile_called is False


def test_turing_chain_seeds_disjoint_and_deterministic() -> None:
    """P1 #4: adjacent run seeds share 0% chain seeds and are 100% deterministic."""
    all_seeds: set[int] = set()
    for run_seed in range(1, 21):
        s1 = turing_adapter.derive_turing_chain_seeds(run_seed, 4)
        s2 = turing_adapter.derive_turing_chain_seeds(run_seed, 4)
        assert s1 == s2
        assert len(set(s1)) == 4
        assert all(1 <= v < (1 << 63) for v in s1)
        assert not (all_seeds & set(s1)), f"overlap detected for run_seed={run_seed}"
        all_seeds.update(s1)
    assert len(all_seeds) == 80


def test_turing_cold_timing_captures_startup_delay_and_multi_wave_omits_phase_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #5 & P2 #10: cold timing captures startup/import delay; multi-wave omits phase split."""
    import time

    stan = tmp_path / "m.stan"
    data = tmp_path / "d.json"
    real_so = tmp_path / "m_model.so"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    data.write_text('{"D": 1}', encoding="utf-8")
    real_so.write_bytes(b"so")

    fake_prereqs = turing_adapter.TuringPrerequisites(
        available=True,
        julia_bin="/usr/bin/julia",
        julia_version="1.11.2",
        julia_project=None,
        packages={"AdvancedHMC": "0.6.3", "LogDensityProblems": "2.1.1"},
    )

    def fake_run_delayed(cmd, *, env, capture_output, text, timeout, check):
        idx = next(i for i, a in enumerate(cmd) if a.endswith("run_turing_nuts.jl"))
        n_chains = int(cmd[idx + 5])
        n_samples = int(cmd[idx + 7])
        chain_seeds_arg = [int(x) for x in cmd[idx + 14].split(",")]
        assert len(chain_seeds_arg) == n_chains
        assert tuple(chain_seeds_arg) == turing_adapter.derive_turing_chain_seeds(int(cmd[idx + 8]), n_chains)
        # Simulate Julia startup + `using AdvancedHMC` delay BEFORE `main()`.
        time.sleep(0.15)
        np.zeros((n_chains, n_samples, 1), dtype="<f8").tofile(Path(cmd[idx + 3]))
        Path(cmd[idx + 4]).write_text(
            json.dumps(
                {
                    "dim": 1,
                    "n_chains": n_chains,
                    "n_samples": n_samples,
                    "compile_seconds": 0.01,
                    "sample_seconds": 0.02,
                    "extract_seconds": 0.005,
                    "warmup_seconds": 0.008,
                    "sampling_seconds": 0.012,
                    "total_evals": 100,
                    "divergences": 0,
                    "julia_threads": 2,
                }
            ),
            encoding="utf-8",
        )
        return rusage_mod.CompletedProcessWithRusage(cmd, 0, "", "", max_rss_mb=120.0)

    monkeypatch.setattr(turing_adapter.subprocess, "run", fake_run_delayed)
    sub, met, _ = turing_adapter.run_turing_baseline(
        case_id="c",
        stan_file=stan,
        data_file=data,
        real_so=real_so,
        meter_so=tmp_path / "no_meter.so",
        chains=4,
        warmup=10,
        samples=10,
        seed=3,
        timing_policy="cold",
        cpu_cores_pinned=2,  # 4 chains on 2 threads => multi-wave!
        prereqs=fake_prereqs,
    )
    assert sub.status == "ok"
    # Cold compile_seconds & total_seconds must include the 0.15s startup delay.
    assert met.compile_seconds >= 0.11
    assert met.total_seconds >= 0.15
    assert sub.wall_seconds == pytest.approx(met.total_seconds)
    # Multi-wave (1 < 2 < 4) must omit undercounted warmup/sampling phase split.
    assert met.warmup_seconds is None
    assert met.sampling_seconds is None


def test_bias_ess_time_to_400_gates_every_seed_not_median_rhat_and_weighted_pareto_k(tmp_path: Path) -> None:
    """P1 #6: one divergent R-hat (1.40), one None R-hat, or failed Pareto-k MUST return None."""
    from apin_eval.frontier_stan import _canonical_target

    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["one_bad_rhat", "one_none_rhat", "bad_pareto", "all_good"], n_seeds=3, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell: co.Cell, plan_doc: dict, bundle: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        data = json.loads((bundle / "data.json").read_text(encoding="utf-8"))
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        rng = np.random.default_rng(500 + cell.seed)
        u = _canonical_target(cell.case_id).sample_exact(rng, 200)
        z = np.linalg.solve(a, (u - b).T).T.reshape(2, 100, 2)
        if cell.method == "one_bad_rhat":
            if cell.seed == 2:
                # Seed 2 has shifted chains -> R-hat >> 1.40 while seeds 0 and 1 have R-hat ~ 1.01 (median <= 1.05!)
                z = z.copy()
                z[0, :, 0] += 5.0
                z[1, :, 0] -= 5.0
            return {"status": "ok", "draws": z, "wall_seconds": 1.0, "evals": 1000, "divergences": 0}
        if cell.method == "one_none_rhat":
            if cell.seed == 2:
                # Distinct constant chains -> R-hat = inf -> serialized as None!
                z = np.zeros_like(z)
                z[0, :, :] = 1.0
                z[1, :, :] = -1.0
            return {"status": "ok", "draws": z, "wall_seconds": 1.0, "evals": 1000, "divergences": 0}
        if cell.method == "bad_pareto":
            # Weighted importance samples: seed 2 has collapsed weights (Pareto k-hat = inf -> converged=False).
            lw = np.zeros(200, dtype=np.float64)
            lw[0] = 0.01  # trigger importance_diagnostics path on seeds 0 & 1 (k_hat ~ 0 -> converged=True)
            if cell.seed == 2:
                lw = np.full(200, -1000.0, dtype=np.float64)
                lw[0] = 0.0
            return {"status": "ok", "draws": z.reshape(200, 2), "log_weights": lw, "wall_seconds": 1.0, "evals": 1000}
        return {"status": "ok", "draws": z, "wall_seconds": 1.0, "evals": 1000, "divergences": 0}

    res = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [res], max_bytes=None)

    # Confirm median R-hat is indeed <= 1.05 on one_bad_rhat, yet time_to_400_bias_ess_s is still gated to None!
    bad_rhat_cell = doc["per_case"][case]["one_bad_rhat"]
    assert bad_rhat_cell["median_max_rhat"] <= 1.05
    assert max(r for r in bad_rhat_cell["seed_max_rhat"] if r is not None) > 1.40
    assert bad_rhat_cell["time_to_400_bias_ess_s"] is None

    none_rhat_cell = doc["per_case"][case]["one_none_rhat"]
    assert None in none_rhat_cell["seed_max_rhat"]
    assert none_rhat_cell["time_to_400_bias_ess_s"] is None

    bad_pareto_cell = doc["per_case"][case]["bad_pareto"]
    assert bad_pareto_cell["time_to_400_bias_ess_s"] is None

    good_cell = doc["per_case"][case]["all_good"]
    assert good_cell["time_to_400_bias_ess_s"] is not None and good_cell["time_to_400_bias_ess_s"] > 0.0


def test_rusage_wait4_oserror_propagates_and_never_manufactures_exit_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2 #8: wait4 OSError on a failing child must raise, never return exit code 0."""
    import errno

    def failing_wait4(_pid: int, _opts: int):
        raise OSError(errno.EPERM, "injected wait4 failure")

    monkeypatch.setattr(rusage_mod.os, "wait4", failing_wait4)
    with pytest.raises(OSError, match="injected wait4 failure"):
        rusage_mod.run_with_rusage([sys.executable, "-c", "raise SystemExit(1)"], timeout=10.0)


def test_stanli_inproc_rss_is_none_and_cmdstan_pathfinder_preserve_timeout_rss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #9: non-isolated in-process stanli omits RSS; CmdStan & Pathfinder keep timeout RSS."""
    from apin_eval.baselines import stanli as stanli_mod

    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")

    # 9a. In-process stanli run must NOT report lifetime host/children peak RSS.
    stats = np.zeros((2, 14, 7))
    stats[:, :, 4] = 3
    fake_fit = SimpleNamespace(
        names=["x"],
        draws=lambda: np.zeros((2, 14, 1)),
        sampler_stats=stats,
        warmup_seconds=np.array([0.05, 0.05]),
        sampling_seconds=np.array([0.05, 0.05]),
        max_treedepth_hits=np.array([0, 0]),
    )
    fake_stanli = SimpleNamespace(
        __version__="0.45.0",
        Model=lambda **kw: SimpleNamespace(sample=lambda **skw: fake_fit),
    )
    sub_s, met_s = stanli_mod.run_stanli_baseline(
        case_id="c",
        stan_file=stan,
        chains=2,
        warmup=4,
        samples=10,
        timing_policy="warm",
        stanli_module=fake_stanli,
    )
    assert sub_s.status == "ok"
    assert sub_s.max_rss_mb is None
    assert met_s.max_rss_mb is None

    # 9b. CmdStan & Pathfinder preserve max_rss_mb attached to TimeoutExpired.
    exe = tmp_path / "m"
    exe.write_text("", encoding="utf-8")

    def timeout_with_rss(cmd, *, env=None, timeout=None):
        exc = subprocess.TimeoutExpired(cmd=cmd, timeout=timeout or 1.0)
        exc.max_rss_mb = 217.5  # type: ignore[attr-defined]
        raise exc

    monkeypatch.setattr(cmdstan, "run_process_group", timeout_with_rss)
    sub_cs, met_cs = cmdstan.run_cmdstan_baseline(
        case_id="c", stan_file=stan, prebuilt_binary=exe, timing_policy="warm"
    )
    assert sub_cs.status == "timeout"
    assert sub_cs.max_rss_mb == pytest.approx(217.5)
    assert met_cs.max_rss_mb == pytest.approx(217.5)

    monkeypatch.setattr(cmdstan_pathfinder_adapter, "run_process_group", timeout_with_rss)
    sub_pf, met_pf = cmdstan_pathfinder_adapter.run_cmdstan_pathfinder(
        case_id="c", stan_file=stan, prebuilt_binary=exe, timing_policy="warm"
    )
    assert sub_pf.status == "timeout"
    assert sub_pf.max_rss_mb == pytest.approx(217.5)
    assert met_pf.max_rss_mb == pytest.approx(217.5)


def test_stan_toolchain_read_only_and_symlinked_make_local_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #11: read-only tuned stock still copies to writable cache; symlinked make/local never mutated."""
    import os

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # 11a. External symlink target for make/local must NEVER be mutated.
    ext_cfg = tmp_path / "external_shared_local.mk"
    ext_cfg.write_text("CXX=clang++\n", encoding="utf-8")
    stock_sym = tmp_path / "cmdstan-sym"
    (stock_sym / "make").mkdir(parents=True)
    (stock_sym / "makefile").write_text("all:\n", encoding="utf-8")
    (stock_sym / "make" / "local").symlink_to(ext_cfg)

    tuned_sym = stan_toolchain.tuned_tree(stock_sym)
    assert tuned_sym != stock_sym
    assert not (tuned_sym / "make" / "local").is_symlink()
    assert stan_toolchain.audit_stan_build_flags(tuned_sym)["ok"] is True
    assert ext_cfg.read_text(encoding="utf-8") == "CXX=clang++\n"

    # 11b. Read-only stock install that already contains MAKE_LOCAL must STILL copy to writable cache.
    stock_ro = tmp_path / "cmdstan-readonly"
    (stock_ro / "make").mkdir(parents=True)
    (stock_ro / "makefile").write_text("all:\n", encoding="utf-8")
    (stock_ro / "make" / "local").write_text(stan_toolchain.MAKE_LOCAL, encoding="utf-8")
    os.chmod(stock_ro / "make" / "local", 0o444)
    os.chmod(stock_ro / "make", 0o555)
    os.chmod(stock_ro, 0o555)
    try:
        tuned_ro = stan_toolchain.tuned_tree(stock_ro)
        assert tuned_ro != stock_ro
        assert os.access(tuned_ro, os.W_OK)
        assert os.access(tuned_ro / "make" / "local", os.W_OK)
        assert stan_toolchain.audit_stan_build_flags(tuned_ro)["ok"] is True
        # Cached writable copy is idempotent on repeat calls.
        assert stan_toolchain.tuned_tree(tuned_ro) == tuned_ro
    finally:
        os.chmod(stock_ro, 0o755)
        os.chmod(stock_ro / "make", 0o755)
        os.chmod(stock_ro / "make" / "local", 0o644)


def test_abba_batch_parity_shape_and_nonfinite_checksum_validation() -> None:
    """P2 #12: validate gradient shapes, eval_batch vs eval_grad parity, and finite checksums."""
    # 12a. Wrong gradient shape rejected cleanly.
    good = abba_bench.CallableGradEvaluator("good", lambda x: (-0.5 * float(x @ x), -x), dim=3)
    bad_shape = abba_bench.CallableGradEvaluator("bad_shape", lambda x: (-0.5 * float(x @ x), np.zeros(4)), dim=3)
    with pytest.raises(ValueError, match="gradient shape mismatch"):
        abba_bench.check_grad_parity(good, bad_shape)

    # 12b. eval_batch mismatching eval_grad fails parity gate outside timed loop.
    class LyingBatchEval:
        name = "lying_batch"
        dim = 3

        def eval_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
            return -0.5 * float(theta @ theta), -theta

        def eval_batch(self, thetas: np.ndarray) -> float:
            return 0.0  # skips computation!

        def close(self) -> None:
            return None

    rep = abba_bench.check_grad_parity(good, LyingBatchEval())
    assert rep.batch_parity_passed is False
    assert rep.passed is False
    with pytest.raises(ValueError, match="ABBA parity check failed"):
        abba_bench.run_abba_grad_benchmark(good, LyingBatchEval(), n_blocks=2, iters_per_slot=5, warmup_iters=0)

    # 12c. Non-finite checksum during timed slot raises ValueError even with require_parity=False.
    class NanBatchEval(LyingBatchEval):
        name = "nan_batch"

        def eval_batch(self, thetas: np.ndarray) -> float:
            return math.nan

    with pytest.raises(ValueError, match="non-finite batch checksum"):
        abba_bench.run_abba_grad_benchmark(
            good, NanBatchEval(), n_blocks=1, iters_per_slot=4, warmup_iters=0, require_parity=False
        )


def test_r2_turing_jit_seed_int_bias_ess_no_evidence_and_symlink_make_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra R2 fixes: Julia jit_seed is Int, Bias-ESS rejects missing evidence, symlinked make/ dir isolated."""
    # 1. Julia JIT precompile seed casts XOR to signed Int (not UInt64).
    assert "Int(xor(UInt64(chain_seeds[1]), UInt64(0x517cc1b727220a95)) & UInt64(0x7fff_ffff_ffff_ffff))" in (
        turing_adapter._JULIA_RUNNER_SCRIPT
    )

    # 2. Bias-ESS convergence gate rejects cells where every seed has converged=None and no diagnostics.
    from apin_eval.frontier_stan import _canonical_target

    plan = co.make_plan(("exact_bimodal_2d",), ["no_diag"], n_seeds=2, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell: co.Cell, plan_doc: dict, bundle: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        data = json.loads((bundle / "data.json").read_text(encoding="utf-8"))
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        rng = np.random.default_rng(700 + cell.seed)
        u = _canonical_target(cell.case_id).sample_exact(rng, 200)
        z = np.linalg.solve(a, (u - b).T).T.reshape(2, 100, 2)
        return {"status": "ok", "draws": z, "wall_seconds": 1.0, "evals": 1000, "divergences": 0}

    res = co.run_worker(shard, tmp_path / "w_nodiag", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    for row in res["rows"]:
        row["converged"] = None
        row.pop("max_rhat", None)
        row.pop("pareto_k", None)
    doc = co.collect(plan, [res], max_bytes=None)
    assert doc["per_case"]["exact_bimodal_2d"]["no_diag"]["bias_ess"]["bias_ess"] is not None
    assert doc["per_case"]["exact_bimodal_2d"]["no_diag"]["time_to_400_bias_ess_s"] is None

    # 3. Symlinked `make` directory inside stock CmdStan must be materialized locally, never mutating target.
    ext_make = tmp_path / "external_make"
    ext_make.mkdir()
    ext_local = ext_make / "local"
    ext_local.write_text("# external original\n", encoding="utf-8")
    stock = tmp_path / "stock_symlink_make"
    stock.mkdir()
    (stock / "make").symlink_to(ext_make)
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    tuned = stan_toolchain.tuned_tree(stock)
    assert not (tuned / "make").is_symlink()
    assert stan_toolchain.is_tuned_tree(tuned)
    assert ext_local.read_text(encoding="utf-8") == "# external original\n"

    # 3b. Relative symlinked `make/` directory resolves against `stock`, preserving original Makefiles.
    rel_make = tmp_path / "rel_shared_make"
    rel_make.mkdir()
    (rel_make / "program").write_text("# makefile rule\n", encoding="utf-8")
    (rel_make / "local").write_text("# relative original\n", encoding="utf-8")
    stock_rel = tmp_path / "stock_rel_symlink_make"
    stock_rel.mkdir()
    (stock_rel / "make").symlink_to(Path("..") / "rel_shared_make")
    tuned_rel = stan_toolchain.tuned_tree(stock_rel)
    assert not (tuned_rel / "make").is_symlink()
    assert (tuned_rel / "make" / "program").read_text(encoding="utf-8") == "# makefile rule\n"
    assert stan_toolchain.is_tuned_tree(tuned_rel)
    assert (rel_make / "local").read_text(encoding="utf-8") == "# relative original\n"
