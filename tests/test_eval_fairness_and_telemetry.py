"""Focused unit tests for harness fairness & telemetry fixes:

1. `walnutpie` honest diagnostic cleanliness (`divs_unreported` vs `divs > 0`) and `cores`/thread propagation.
2. `full_native.cases` plain Stan diagnostics (`min_ess_bulk`, `min_ess_tail`, `max_rhat`, `divs`, ESS/s) and
   compile-inclusive timing disclosure in `eval/scripts/export_v08_apin_release.py`.
3. `_runtime_meta()` host physical core vs pinned-shard affinity core reporting.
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

from apin_eval import eval_orchestrator as co
from apin_eval.baselines import _meter, walnutpie_adapter
from apin_eval.frontier_stan import materialize_salted_frontier_bundle
from apin_eval.referee_v2 import run_diagnostics


# ---------------------------------------------------------------------------
# 1. walnutpie Diag Clean & cores / STAN_NUM_THREADS propagation
# ---------------------------------------------------------------------------


def test_walnutpie_score_cell_honest_diag_clean_and_divs_unreported(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["walnutpie", "nutpie"], n_seeds=2, n_draws=200, n_null=20)
    refs = co.RefereeCache(plan, n_null=20)
    ref = refs.get(case)
    salt = co.bench_salt(plan["plan_id"])
    receipt = materialize_salted_frontier_bundle(case, salt, 0, tmp_path / "b0")

    # Well-converged 4-chain draws matching exact_bimodal_2d (+/- 2.5, 0) + N(0, I) in u-space,
    # mapped back to z-space so score_cell maps them via receipt.z_to_u.
    rng = np.random.default_rng(7)
    n_chains, n_per_chain = 4, 50
    u_good = rng.normal(size=(n_chains, n_per_chain, 2))
    u_good[:, :, 0] += 2.5 * rng.choice([-1.0, 1.0], size=(n_chains, n_per_chain))
    # Invert z_to_u: u = A z + b => z = A^{-1} (u - b)
    a = receipt.A
    b = receipt.b
    z_good = np.linalg.solve(a, (u_good.reshape(-1, 2) - b).T).T.reshape(u_good.shape)

    # 1a. walnutpie converged with unreported divergences -> diag_clean=True, divs_unreported=True, divergences=None.
    wp_ok = co.score_cell(
        {"status": "ok", "draws": z_good, "wall_seconds": 0.2, "evals": 1000, "divergences": None},
        receipt,
        ref,
        method="walnutpie",
    )
    assert wp_ok["status"] == "ok"
    assert wp_ok.get("divergences") is None
    assert wp_ok["converged"] is True
    assert wp_ok["diag_clean"] is True
    assert wp_ok["divs_unreported"] is True

    # 1b. walnutpie non-converged with unreported divergences -> diag_clean=False, divs_unreported=True.
    z_bad = np.zeros_like(z_good)
    for c in range(n_chains):
        z_bad[c, :, 0] = float(c * 10.0)
    wp_bad = co.score_cell(
        {"status": "ok", "draws": z_bad, "wall_seconds": 0.2, "evals": 1000, "divergences": None},
        receipt,
        ref,
        method="walnutpie",
    )
    assert wp_bad["converged"] is False
    assert wp_bad["diag_clean"] is False
    assert wp_bad["divs_unreported"] is True

    # 1c. If a future walnutpie build DOES report divergences > 0, diag_clean MUST become False.
    wp_div = co.score_cell(
        {"status": "ok", "draws": z_good, "wall_seconds": 0.2, "evals": 1000, "divergences": 3},
        receipt,
        ref,
        method="walnutpie",
    )
    assert wp_div["converged"] is True
    assert wp_div["divergences"] == 3
    assert wp_div["diag_clean"] is False
    assert wp_div["divs_unreported"] is False

    # 1d. HMC/NUTS peers that expose divergences (e.g. nutpie) STILL enforce require_divergences=True.
    np_missing_div = co.score_cell(
        {"status": "ok", "draws": z_good, "wall_seconds": 0.2, "evals": 1000, "divergences": None},
        receipt,
        ref,
        method="nutpie",
    )
    assert np_missing_div["converged"] is True
    assert np_missing_div["diag_clean"] is None
    assert np_missing_div["divs_unreported"] is True

    # 1e. End-to-end collect() records divs_unreported=True and real seed_diag_clean without fabricating median_divs.
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell, sdoc, out_dir, pair):
        return {
            "status": "ok",
            "draws": z_good,
            "wall_seconds": 0.15,
            "evals": 800,
            "divergences": None if cell.method == "walnutpie" else 0,
        }

    sr = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [sr])
    wp_cell = doc["per_case"][case]["walnutpie"]
    assert wp_cell["seed_diag_clean"] == [True, True]
    assert wp_cell.get("divs_unreported") is True
    assert "median_divs" not in wp_cell
    np_cell = doc["per_case"][case]["nutpie"]
    assert np_cell["seed_diag_clean"] == [True, True]
    assert np_cell["median_divs"] == 0.0
    assert "divs_unreported" not in np_cell


def test_walnutpie_meter_propagates_cores_and_stan_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STAN_NUM_THREADS", "99")

    class FakeOut:
        raw_parameters = ("x",)
        data = np.zeros((10, 1))

    class FakeMeter:
        path = tmp_path / "meter.so"

        def reset_counts(self):
            pass

        def ledger(self):
            return {"log_density": 0, "log_density_gradient": 10, "grad_equiv_evals": 10, "total_evals": 10}

    fake_bs = SimpleNamespace(StanModel=lambda *a, **kw: object())

    # 1. Explicit `cores` parameter on walnuts_stan receives cores and STAN_NUM_THREADS.
    seen_explicit: dict[str, Any] = {}

    def wp_with_cores(model, *, seed=None, num_chains=4, min_warmup_iter=50, max_warmup_iter=1000,
                      min_sampling_iter=50, max_sampling_iter=1000, cores=1):
        seen_explicit["cores"] = cores
        seen_explicit["env"] = os.environ.get("STAN_NUM_THREADS")
        return [FakeOut(), FakeOut()]

    _meter._run_walnuts_metered(
        SimpleNamespace(walnuts_stan=wp_with_cores),
        FakeMeter(),  # type: ignore[arg-type]
        tmp_path / "real.so",
        {},
        0.0,
        chains=2,
        tune=50,
        draws=10,
        seed=1,
        cores=4,
        bridgestan_module=fake_bs,
    )
    assert seen_explicit == {"cores": 4, "env": "4"}
    assert os.environ.get("STAN_NUM_THREADS") == "99"

    # 2. Explicit `num_threads` parameter receives num_threads=4.
    seen_threads: dict[str, Any] = {}

    def wp_with_num_threads(model, *, seed=None, num_chains=4, min_warmup_iter=50, max_warmup_iter=1000,
                            min_sampling_iter=50, max_sampling_iter=1000, num_threads=1):
        seen_threads["num_threads"] = num_threads
        seen_threads["env"] = os.environ.get("STAN_NUM_THREADS")
        return [FakeOut(), FakeOut()]

    _meter._run_walnuts_metered(
        SimpleNamespace(walnuts_stan=wp_with_num_threads),
        FakeMeter(),  # type: ignore[arg-type]
        tmp_path / "real.so",
        {},
        0.0,
        chains=2,
        tune=50,
        draws=10,
        seed=1,
        cores=4,
        bridgestan_module=fake_bs,
    )
    assert seen_threads == {"num_threads": 4, "env": "4"}

    # 3. Strict upstream walnuts_stan signature (no cores/num_threads kwarg) works cleanly and scopes STAN_NUM_THREADS.
    seen_strict: dict[str, Any] = {}

    def wp_strict_upstream(model, *, seed=None, num_chains=4, min_warmup_iter=50, max_warmup_iter=1000,
                           min_sampling_iter=50, max_sampling_iter=1000):
        seen_strict["env"] = os.environ.get("STAN_NUM_THREADS")
        return [FakeOut(), FakeOut()]

    _meter._run_walnuts_metered(
        SimpleNamespace(walnuts_stan=wp_strict_upstream),
        FakeMeter(),  # type: ignore[arg-type]
        tmp_path / "real.so",
        {},
        0.0,
        chains=2,
        tune=50,
        draws=10,
        seed=1,
        cores=4,
        bridgestan_module=fake_bs,
    )
    assert seen_strict["env"] == "4"

    # 4. Forwarding **kwargs wrapper calling strict upstream walnuts_stan falls back cleanly without TypeError.
    seen_wrap: dict[str, Any] = {"calls": 0}

    def wp_forwarding_wrapper(model, **kw):
        seen_wrap["calls"] += 1
        seen_wrap["env"] = os.environ.get("STAN_NUM_THREADS")
        return wp_strict_upstream(model, **kw)

    _meter._run_walnuts_metered(
        SimpleNamespace(walnuts_stan=wp_forwarding_wrapper),
        FakeMeter(),  # type: ignore[arg-type]
        tmp_path / "real.so",
        {},
        0.0,
        chains=2,
        tune=50,
        draws=10,
        seed=1,
        cores=4,
        bridgestan_module=fake_bs,
    )
    assert seen_wrap["calls"] == 2
    assert seen_wrap["env"] == "4"
    assert os.environ.get("STAN_NUM_THREADS") == "99"

    # 5. Divergence extraction returns real counts when exposed (divergent__ or attribute) and None otherwise.
    class FakeDivOut:
        raw_parameters = ("divergent__", "x")
        data = np.zeros((4, 2))

        def get(self, key: str) -> np.ndarray:
            return np.array([0, 1, 0, 1]) if key == "divergent__" else np.zeros(4)

    assert _meter._extract_walnutpie_divergences([FakeDivOut(), FakeDivOut()]) == 4
    assert _meter._extract_walnutpie_divergences([FakeOut(), FakeOut()]) is None

    # 6. Standalone adapter passes cores + STAN_NUM_THREADS too.
    seen_standalone: dict[str, Any] = {}

    def fake_stan_standalone(model, **kw):
        seen_standalone.update(kw)
        seen_standalone["env"] = os.environ.get("STAN_NUM_THREADS")
        return [FakeOut(), FakeOut()]

    sub, met = walnutpie_adapter.run_walnutpie_baseline(
        case_id="test_wp",
        dim=1,
        access_contract="whitebox",
        stan_model=object(),
        chains=2,
        warmup=20,
        samples=10,
        cpu_cores_pinned=4,
        walnutpie_module=SimpleNamespace(__version__="0.0.2", walnuts_stan=fake_stan_standalone),
    )
    assert sub.status == "ok"
    assert met.divergences is None
    assert seen_standalone["cores"] == 4
    assert seen_standalone["env"] == "4"


def test_isolated_inproc_peer_sets_stan_num_threads_for_cpu1_and_cpun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_envs: list[dict[str, str]] = []

    class FakeProc:
        pid = 99999
        returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    def fake_popen(cmd, *, cwd, env, stdout, stderr, text, start_new_session):
        seen_envs.append(dict(env))
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(
            json.dumps({"status": "ok", "wall_seconds": 0.5, "evals": 100}), encoding="utf-8"
        )
        np.save(out_dir / "draws.npy", np.zeros((2, 10, 2)))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    stan, data, so = tmp_path / "m.stan", tmp_path / "d.json", tmp_path / "m.so"
    for p in (stan, data, so):
        p.write_text("{}", encoding="utf-8")
    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "walnutpie", 0)
    for threads in (1, 4):
        cb = co.CellBudget(
            n_draws=20, n_chains=2, threads=threads, draws_per_chain=10,
            max_evals=0, max_seconds=30.0, warmup=10, seed=1, cpus=tuple(range(threads)),
        )
        co._run_isolated_inproc_peer("walnutpie", cell, cb, stan, data, so, compile_s=1.0)
    assert [e["STAN_NUM_THREADS"] for e in seen_envs] == ["1", "4"]


# ---------------------------------------------------------------------------
# 2. full_native plain Stan diagnostics & compile-inclusive timing export
# ---------------------------------------------------------------------------


def test_export_v08_full_native_plain_stan_diagnostics_and_timing_disclosure(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "eval" / "scripts"))
    import export_v05_apin_release as v05
    import export_v08_apin_release as v08

    # 2a. Canonical exported v0.8.0.json has plain Stan diagnostics on all 26 full_native cases.
    rel = json.loads((ROOT / "eval" / "web" / "data" / "releases" / "v0.8.0.json").read_text(encoding="utf-8"))
    fn = rel["full_native"]
    assert fn["n_models"] == 26
    assert fn["wall_s_includes_compile"] is True
    assert "compile-inclusive" in fn["timing_note"]
    assert fn["median_min_ess_bulk_per_s"] > 0
    assert fn["median_min_ess_tail_per_s"] > 0
    for c in fn["cases"]:
        for key in ("min_ess_bulk", "min_ess_tail", "min_ess_bulk_per_s", "min_ess_tail_per_s", "max_rhat"):
            assert isinstance(c[key], (int, float)) and c[key] > 0, f"{c['target']} missing {key}"
        assert isinstance(c["divs"], int) and c["divs"] >= 0
        assert c["wall_s"] == pytest.approx(c["total_s"], rel=0.02)

    # 2b. Synthetic fallback: derives min_ess_bulk_per_s / min_ess_tail_per_s from wall_s when absent in raw input,
    #     and preserves None when diagnostics are absent.
    synth = {
        "schema": v05.RUN_SCHEMA,
        "plan_id": "plan_synth",
        "split": "v08_dev",
        "hardware_profile": "cpu-4",
        "quarantined_shards": [],
        "quarantine_policy": "excluded",
        "n_draws": 1000,
        "n_seeds": 2,
        "case_ids": ["exact_bimodal_2d", "exact_funnel_10d"],
        "methods": ["numenomics_whitebox:/w"],
        "cells_columns": list(v05.CELLS_COLUMNS),
        "cells": [
            ["b0000-m0", "ok", "Precision", 1000, 0.5, 4000, 0],
            ["b0001-m0", "ok", "Standard", 250, 1.0, 6000, 0],
            ["b0002-m0", "ok", "Precision", 1000, 0.5, 4000, 0],
            ["b0003-m0", "ok", "Standard", 250, 1.0, 6000, 0],
        ],
        "per_case": {
            "exact_bimodal_2d": {
                "numenomics_whitebox:/w": {
                    "n": 2,
                    "status": {"ok": 2},
                    "reliability": "ok",
                    "rungs": {"Precision": 2},
                    "median_n_rel": 1000.0,
                    "median_wall_s": 0.5,
                    "median_total_s": 0.5,
                    "median_compile_s": 0.01,
                    "median_warmup_s": 0.1,
                    "median_sampling_s": 0.35,
                    "median_evals": 4000.0,
                    "median_min_ess_bulk": 2000.0,
                    "median_min_ess_tail": 1500.0,
                    "median_max_rhat": 1.002,
                    "median_divs": 0.0,
                    "seed_diag_clean": [True, True],
                    "bias_ess": {"bias_ess": 900.0},
                }
            },
            "exact_funnel_10d": {
                "numenomics_whitebox:/w": {
                    "n": 2,
                    "status": {"ok": 2},
                    "reliability": "ok",
                    "rungs": {"Standard": 2},
                    "median_n_rel": 250.0,
                    "median_wall_s": 1.0,
                    "median_total_s": 1.0,
                    "median_compile_s": 0.02,
                    "median_evals": 6000.0,
                    "median_min_ess_bulk": 800.0,
                    "median_min_ess_tail": 600.0,
                    "median_ess_bulk_per_s": 810.0,
                    "median_ess_tail_per_s": 605.0,
                    "median_max_rhat": 1.008,
                    "median_divs": 2.0,
                    "seed_diag_clean": [False, False],
                    "bias_ess": {"bias_ess": 400.0},
                }
            },
        },
        "shards": [{"shard": 0, "calibration": {"drift": 0.01}}],
    }
    (tmp_path / "sota_bakeoff_v08_full_native_dev.json").write_text(json.dumps(synth), encoding="utf-8")
    built = v08._build_full_native_block(tmp_path)
    assert built is not None
    c0, c1 = built["cases"]
    assert c0["min_ess_bulk"] == 2000.0
    assert c0["min_ess_tail"] == 1500.0
    assert c0["min_ess_bulk_per_s"] == pytest.approx(4000.0)
    assert c0["min_ess_tail_per_s"] == pytest.approx(3000.0)
    assert c0["max_rhat"] == 1.002
    assert c0["divs"] == 0
    assert c0["warmup_s"] == 0.1
    assert c0["sampling_s"] == 0.35
    assert c1["min_ess_bulk_per_s"] == 810.0
    assert c1["min_ess_tail_per_s"] == 605.0
    assert c1["divs"] == 2


# ---------------------------------------------------------------------------
# 3. _runtime_meta() host physical cores vs pinned-shard CPU affinity
# ---------------------------------------------------------------------------


def _write_fake_ryzen_5900x_sysfs(root: Path) -> tuple[Path, Path]:
    """Create a synthetic 12-core / 24-thread Ryzen 9 5900X sysfs + /proc/cpuinfo."""
    sys_cpu = root / "sys_cpu"
    stanzas: list[str] = []
    for core in range(12):
        for sib_idx, cpu in enumerate((core, core + 12)):
            topo = sys_cpu / f"cpu{cpu}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "physical_package_id").write_text("0\n", encoding="utf-8")
            (topo / "core_id").write_text(f"{core}\n", encoding="utf-8")
            (topo / "thread_siblings_list").write_text(f"{core},{core + 12}\n", encoding="utf-8")
            stanzas.append(
                "\n".join(
                    [
                        f"processor\t: {cpu}",
                        "model name\t: AMD Ryzen 9 5900X 12-Core Processor",
                        "physical id\t: 0",
                        f"core id\t\t: {core}",
                        "cpu cores\t: 12",
                    ]
                )
            )
    cpuinfo = root / "cpuinfo"
    cpuinfo.write_text("\n\n".join(stanzas) + "\n", encoding="utf-8")
    return sys_cpu, cpuinfo


def test_runtime_meta_distinguishes_host_physical_cores_from_pinned_shard(tmp_path: Path) -> None:
    sys_cpu, cpuinfo = _write_fake_ryzen_5900x_sysfs(tmp_path)

    # Case A: Pinned to 4 logical CPUs spanning 2 SMT physical cores ([0, 12, 1, 13]).
    meta_2c = co._runtime_meta(sys_cpu=sys_cpu, cpuinfo_path=cpuinfo, allowed_cpus=[0, 12, 1, 13])
    assert meta_2c["cpu_model"] == "AMD Ryzen 9 5900X 12-Core Processor"
    assert meta_2c["cpu_count"] == 24
    assert meta_2c["host_physical_cores"] == 12
    assert meta_2c["physical_cores"] == 12
    assert meta_2c["assigned_logical_cpus"] == 4
    assert meta_2c["assigned_physical_cores"] == 2

    # Case B: Pinned to 4 logical CPUs on 4 DISTINCT physical cores ([0, 1, 2, 3], PR #138 SMT avoidance).
    meta_4c = co._runtime_meta(sys_cpu=sys_cpu, cpuinfo_path=cpuinfo, allowed_cpus=[0, 1, 2, 3])
    assert meta_4c["host_physical_cores"] == 12
    assert meta_4c["physical_cores"] == 12
    assert meta_4c["assigned_logical_cpus"] == 4
    assert meta_4c["assigned_physical_cores"] == 4

    # Case C: Unpinned across all 24 logical CPUs.
    meta_all = co._runtime_meta(sys_cpu=sys_cpu, cpuinfo_path=cpuinfo, allowed_cpus=list(range(24)))
    assert meta_all["host_physical_cores"] == 12
    assert meta_all["assigned_logical_cpus"] == 24
    assert meta_all["assigned_physical_cores"] == 12


def test_runtime_meta_falls_back_to_proc_cpuinfo_without_sysfs(tmp_path: Path) -> None:
    _, cpuinfo = _write_fake_ryzen_5900x_sysfs(tmp_path)
    missing_sys = tmp_path / "no_sys_cpu"

    meta = co._runtime_meta(sys_cpu=missing_sys, cpuinfo_path=cpuinfo, allowed_cpus=[0, 12, 1, 13])
    assert meta["cpu_model"] == "AMD Ryzen 9 5900X 12-Core Processor"
    assert meta["cpu_count"] == 24
    assert meta["host_physical_cores"] == 12
    assert meta["physical_cores"] == 12
    assert meta["assigned_logical_cpus"] == 4
    assert meta["assigned_physical_cores"] == 2


def test_run_diagnostics_divs_unreported_flag() -> None:
    rng = np.random.default_rng(123)
    good = rng.standard_normal((4, 200, 2))
    d_unrep = run_diagnostics(good, divergences=None, require_divergences=False)
    assert d_unrep["diag_clean"] is True
    assert d_unrep["divs_unreported"] is True

    d_zero = run_diagnostics(good, divergences=0, require_divergences=True)
    assert d_zero["diag_clean"] is True
    assert d_zero["divs_unreported"] is False

    d_pos = run_diagnostics(good, divergences=2, require_divergences=False)
    assert d_pos["diag_clean"] is False
    assert d_pos["divs_unreported"] is False


def test_export_v08_host_meta_prefers_host_physical_cores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(ROOT / "eval" / "scripts"))
    import export_v05_apin_release as v05
    import export_v08_apin_release as v08

    # Copy one canonical v08 split and inject updated _runtime_meta() fields into shard 0.
    src_name = "sota_bakeoff_v08_dev.json"
    doc = json.loads((ROOT / "flywheel" / "baselines" / src_name).read_text(encoding="utf-8"))
    doc["shards"][0]["runtime"] = {
        "python": "3.13.5",
        "machine": "x86_64",
        "cpu_model": "AMD Ryzen 9 5900X 12-Core Processor",
        "cpu_count": 24,
        "host_physical_cores": 12,
        "physical_cores": 12,
        "assigned_logical_cpus": 4,
        "assigned_physical_cores": 2,
    }
    (tmp_path / src_name).write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(v08, "V08_CPU_FILES", (("v08_dev", src_name),))
    monkeypatch.setattr(v08, "V08_NATIVE_FILES", ())
    monkeypatch.setattr(v05, "GPU_FILES", ())

    rel = v08.build_release(tmp_path)
    host = rel["provenance"]["host"]
    assert host["cpu_model"] == "AMD Ryzen 9 5900X 12-Core Processor"
    assert host["logical_cpus"] == 24
    assert host["host_physical_cores"] == 12
    assert host["physical_cores"] == 12
    assert host["assigned_logical_cpus"] == 4
    assert host["assigned_physical_cores"] == 2
