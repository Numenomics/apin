"""Focused unit tests for harness fairness & telemetry fixes:

1. `walnutpie` honest diagnostic cleanliness (`divs_unreported` vs `divs > 0`) and `cores`/thread propagation.
2. `full_native.cases` plain Stan diagnostics (`min_ess_bulk`, `min_ess_tail`, `max_rhat`, `divs`, ESS/s) and
   compile-inclusive timing disclosure in `eval/scripts/export_v08_apin_release.py`.
3. `_runtime_meta()` host physical core vs pinned-shard affinity core reporting.
4. `nutpie` matched `4 x (1,000 + 1,000)` schedule unless opt-in `nutpie_package_defaults`.
5. CmdStan `save_warmup=0` default during timed runs with intact phase timings.
6. Removal of `walnutpie`-only 100-try `param_initialize()` retry loop.
7. `collect()` support for crashed/timed-out peer cells, per-row provenance, and tamper-proof quarantine.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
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

    # 1a. walnutpie converged with unreported divergences -> diag_clean=None (unknown/n/a, NEVER True!),
    #     converged=True, divs_unreported=True, divergences=None.
    wp_ok = co.score_cell(
        {"status": "ok", "draws": z_good, "wall_seconds": 0.2, "evals": 1000, "divergences": None},
        receipt,
        ref,
        method="walnutpie",
    )
    assert wp_ok["status"] == "ok"
    assert wp_ok.get("divergences") is None
    assert wp_ok["converged"] is True
    assert wp_ok["diag_clean"] is None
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

    # 1c. If a future walnutpie build DOES report divergences == 0 / > 0, diag_clean reflects it honestly.
    wp_zero = co.score_cell(
        {"status": "ok", "draws": z_good, "wall_seconds": 0.2, "evals": 1000, "divergences": 0},
        receipt,
        ref,
        method="walnutpie",
    )
    assert wp_zero["diag_clean"] is True
    assert wp_zero["divs_unreported"] is False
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

    # 1e. End-to-end collect() records divs_unreported=True and never credits walnutpie as diag_clean=True.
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
    assert all(x is None for x in (wp_cell.get("seed_diag_clean") or ()))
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
    assert built["wall_s_includes_compile"] is True

    # 2c. Post-apin#153 native `.num` runs with compile-separated `wall_s`
    #     (`compile_seconds_scope="setup_and_compile"` or `total_s == compile_s + wall_s`)
    #     attribute `compile_s`, `sample_s`/`sampling_s`, `wall_s`, and `total_s` separately
    #     and set `wall_s_includes_compile = False`.
    sep_dir = tmp_path / "separated"
    sep_dir.mkdir()
    sep_doc = {
        "schema": v05.RUN_SCHEMA,
        "plan_id": "plan_sep",
        "split": "v08_dev",
        "hardware_profile": "cpu-4",
        "quarantined_shards": [],
        "quarantine_policy": "excluded",
        "n_draws": 1000,
        "n_seeds": 2,
        "case_ids": ["exact_bimodal_2d"],
        "methods": ["numenomics_whitebox:/w"],
        "cells_columns": list(v05.CELLS_COLUMNS),
        "cells": [
            ["b0000-m0", "ok", "Precision", 1000, 0.40, 4000, 0],
            ["b0001-m0", "ok", "Precision", 1000, 0.40, 4000, 0],
        ],
        "per_case": {
            "exact_bimodal_2d": {
                "numenomics_whitebox:/w": {
                    "n": 2,
                    "status": {"ok": 2},
                    "reliability": "ok",
                    "rungs": {"Precision": 2},
                    "median_n_rel": 1000.0,
                    "median_compile_s": 0.12,
                    "median_warmup_s": 0.15,
                    "median_sample_s": 0.25,
                    "median_wall_s": 0.40,
                    "median_evals": 4000.0,
                    "median_min_ess_bulk": 2000.0,
                    "median_min_ess_tail": 1600.0,
                    "median_max_rhat": 1.003,
                    "median_divs": 0.0,
                    "seed_diag_clean": [True, True],
                    "diagnostics": {"compile_seconds_scope": "setup_and_compile"},
                    "bias_ess": {"bias_ess": 900.0},
                }
            }
        },
        "shards": [{"shard": 0, "calibration": {"drift": 0.01}}],
    }
    (sep_dir / "sota_bakeoff_v08_full_native_dev.json").write_text(json.dumps(sep_doc), encoding="utf-8")
    built_sep = v08._build_full_native_block(sep_dir)
    assert built_sep is not None
    assert built_sep["wall_s_includes_compile"] is False
    assert "sampling-only" in built_sep["timing_note"]
    cs = built_sep["cases"][0]
    assert cs["compile_s"] == pytest.approx(0.12)
    assert cs["warmup_s"] == pytest.approx(0.15)
    assert cs["sampling_s"] == pytest.approx(0.25)
    assert cs["sample_s"] == pytest.approx(0.25)
    assert cs["wall_s"] == pytest.approx(0.40)
    assert cs["total_s"] == pytest.approx(0.52)

    # 2d. Mixed compile-inclusive and compile-separated cases in one full_native block must fail closed.
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    mixed_doc = {
        **sep_doc,
        "case_ids": ["exact_bimodal_2d", "exact_funnel_10d"],
        "cells": [
            ["b0000-m0", "ok", "Precision", 1000, 0.40, 4000, 0],
            ["b0001-m0", "ok", "Precision", 1000, 0.50, 4000, 0],
            ["b0002-m0", "ok", "Precision", 1000, 0.40, 4000, 0],
            ["b0003-m0", "ok", "Precision", 1000, 0.50, 4000, 0],
        ],
        "per_case": {
            "exact_bimodal_2d": sep_doc["per_case"]["exact_bimodal_2d"],
            "exact_funnel_10d": {
                "numenomics_whitebox:/w": {
                    "n": 2,
                    "status": {"ok": 2},
                    "reliability": "ok",
                    "rungs": {"Precision": 2},
                    "median_n_rel": 1000.0,
                    "median_compile_s": 0.15,
                    "median_wall_s": 0.50,
                    "median_total_s": 0.50,
                    "median_evals": 4000.0,
                    "seed_diag_clean": [True, True],
                    "bias_ess": {"bias_ess": 800.0},
                }
            },
        },
    }
    (mixed_dir / "sota_bakeoff_v08_full_native_dev.json").write_text(json.dumps(mixed_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="mixed full_native compile-time attribution"):
        v08._build_full_native_block(mixed_dir)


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

    # 3a. Published v0.8.0.json (from legacy shards) never misreports pinned physical_cores=2 as host cores,
    #     and tags walnutpie cells with divs_unreported=True.
    published = json.loads((ROOT / "eval" / "web" / "data" / "releases" / "v0.8.0.json").read_text(encoding="utf-8"))
    pub_host = published["provenance"]["host"]
    assert pub_host["cpu_model"] == "AMD Ryzen 9 5900X 12-Core Processor"
    assert pub_host["logical_cpus"] == 24
    assert pub_host["host_physical_cores"] is None
    assert "physical_cores" not in pub_host
    assert pub_host["assigned_physical_cores"] == 2
    wp_target = next(t for t in published["paper_evals"]["targets"] if "walnutpie" in t["methods"])
    assert wp_target["methods"]["walnutpie"]["divs_unreported"] is True
    assert wp_target["methods"]["walnutpie"]["apin"]["divs_unreported"] is True

    # 3b. Legacy shard 0 followed by new shard 1 still picks up first non-null host_physical_cores!
    src_name = "sota_bakeoff_v08_dev.json"
    doc = json.loads((ROOT / "flywheel/baselines" / src_name).read_text(encoding="utf-8"))
    doc["shards"][0]["runtime"] = {
        "python": "3.13.5",
        "machine": "x86_64",
        "cpu_model": "AMD Ryzen 9 5900X 12-Core Processor",
        "cpu_count": 24,
        "physical_cores": 2,
    }
    doc["shards"][1]["runtime"] = {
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


# ---------------------------------------------------------------------------
# 4. P0-4: nutpie matched 4 x (1,000 + 1,000) schedule unless opt-in defaults
# ---------------------------------------------------------------------------


def test_nutpie_uses_matched_4x1000_schedule_unless_nutpie_package_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apin_eval.baselines import nutpie_adapter
    from apin_eval.contracts import RunSubmission

    captured: list[dict[str, Any]] = []

    def fake_nutpie_metered(**kw: Any) -> Any:
        captured.append(dict(kw))
        return SimpleNamespace(
            submission=RunSubmission(
                case_id=kw["case_id"],
                method_id="nutpie_metered",
                run_id=kw["run_id"],
                wall_seconds=0.1,
                status="ok",
                draws=np.zeros((40, 2)),
            ),
            draws_chains=np.zeros((4, 10, 2)),
            param_names=("x", "y"),
            oracle_counts={"log_density_gradient": 100, "log_density": 0},
            compile_seconds=0.01,
            divergences=0,
        )

    monkeypatch.setattr(nutpie_adapter, "run_nutpie_metered_stan", fake_nutpie_metered)

    base_req = {
        "method": "nutpie",
        "case_id": "exact_bimodal_2d",
        "cell_seed": 0,
        "stan_file": str(tmp_path / "m.stan"),
        "data_file": str(tmp_path / "d.json"),
        "real_so": str(tmp_path / "m.so"),
        "n_draws": 4000,
        "n_chains": 4,
        "threads": 4,
        "draws_per_chain": 1000,
        "warmup": 1000,
        "seed": 1,
        "peer_max_evals": 0,
        "package_defaults": True,
    }

    # Default package_defaults=True (SOTA bakeoff) MUST pass explicit 4 x (1000 + 1000) to nutpie.
    co._exec_inproc_peer_request(base_req)
    assert captured[-1]["chains"] == 4
    assert captured[-1]["tune"] == 1000
    assert captured[-1]["draws"] == 1000

    # Opt-in nutpie_package_defaults=True delegates chains/tune/draws to nutpie's own upstream defaults.
    co._exec_inproc_peer_request({**base_req, "nutpie_package_defaults": True})
    assert captured[-1]["chains"] is None
    assert captured[-1]["tune"] is None
    assert captured[-1]["draws"] is None

    # CellBudget.from_plan propagates nutpie_package_defaults cleanly.
    plan = co.make_plan(
        ("exact_bimodal_2d",),
        ["nutpie"],
        n_seeds=1,
        budget={**co.sota_bakeoff_budget(4), "nutpie_package_defaults": True},
    )
    cb = co.CellBudget.from_plan(plan, co.shard_cells(plan, 0)[0], (0, None))
    assert cb.nutpie_package_defaults is True


# ---------------------------------------------------------------------------
# 5. P1-8: CmdStan save_warmup=0 during timed run (no CSV I/O penalty)
# ---------------------------------------------------------------------------


def test_cmdstan_defaults_to_save_warmup_zero_and_keeps_phase_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apin_eval.baselines import cmdstan as cs

    seen_cmds: list[list[str]] = []

    def fake_run_pg(cmd: list[str], *, env: Any = None, timeout: float = 0.0) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        out_arg = next(a for a in cmd if a.startswith("file="))
        out_prefix = Path(out_arg.split("=", 1)[1])
        save_w = "save_warmup=1" in cmd
        rows = (["-1.0,0.8,0.1,2,3,0,1.0,0.5,0.2"] * 2) if save_w else []
        rows += ["-1.0,0.8,0.1,2,5,0,1.0,0.1,0.2", "-1.1,0.9,0.1,2,7,1,1.0,0.3,0.4"]
        body = "\n".join(
            [
                "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,x,y",
                *rows,
                "#  Elapsed Time: 0.12 seconds (Warm-up)",
                "#                0.34 seconds (Sampling)",
            ]
        )
        for ch in (1, 2):
            out_prefix.with_name(f"{out_prefix.stem}_{ch}.csv").write_text(body + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cs, "run_process_group", fake_run_pg)
    exe = tmp_path / "model"
    exe.write_text("", encoding="utf-8")
    stan = tmp_path / "model.stan"
    stan.write_text("parameters { real x; real y; } model { x ~ std_normal(); y ~ std_normal(); }", encoding="utf-8")

    # Default: save_warmup=0 during timed run; NEVER populates total evals with sampling-only counts!
    sub, met = cs.run_cmdstan_baseline(
        case_id="exact_bimodal_2d",
        stan_file=stan,
        chains=2,
        warmup=2,
        samples=2,
        timing_policy="warm",
        cpu_cores_pinned=2,
        prebuilt_binary=exe,
    )
    assert sub.status == "ok"
    assert "save_warmup=0" in seen_cmds[0]
    assert "save_warmup=1" not in seen_cmds[0]
    assert dict(met.protocol.extra)["save_warmup"] == "0"
    assert met.divergences == 2
    assert sub.oracle_counts is None
    assert met.total_evals is None
    assert met.sampling_leapfrog_evals == 24
    assert met.evals_scope == "sampling_only"
    assert met.warmup_evals is None
    assert met.sampling_evals == 24
    assert met.warmup_seconds == pytest.approx(0.12)
    assert met.sampling_seconds == pytest.approx(0.34)
    assert sub.draws is not None and sub.draws.shape == (4, 2)

    # Scoring a sampling-only CmdStan cell keeps evals=None and never fabricates ess_bulk_per_1k_evals.
    plan = co.make_plan(("exact_bimodal_2d",), ["cmdstan_diag_e"], n_seeds=1, n_draws=200, n_null=20)
    refs = co.RefereeCache(plan, n_null=20)
    receipt = materialize_salted_frontier_bundle("exact_bimodal_2d", co.bench_salt(plan["plan_id"]), 0, tmp_path / "b0")
    scored_cs = co.score_cell(
        {
            "status": "ok",
            "draws": np.random.default_rng(1).normal(size=(4, 50, 2)),
            "wall_seconds": 0.34,
            "evals": None,
            "grad_evals": None,
            "evals_scope": "sampling_only",
            "sampling_leapfrog_evals": 24,
            "sampling_evals": 24,
            "divergences": 0,
        },
        receipt,
        refs.get("exact_bimodal_2d"),
        method="cmdstan_diag_e",
    )
    assert scored_cs["evals"] is None
    assert scored_cs.get("grad_evals") is None
    assert scored_cs["evals_scope"] == "sampling_only"
    assert scored_cs["sampling_leapfrog_evals"] == 24
    assert "ess_bulk_per_1k_evals" not in scored_cs
    assert scored_cs["evals_per_draw"] == pytest.approx(24 / 200)

    # collect() preserves unmeasured evals as None (null in JSON) in `cells`, not 0.
    shard_cs = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }
    sr_cs = co.run_worker(
        shard_cs,
        tmp_path / "w_cs",
        method_runner=lambda *a: {
            "status": "ok",
            "draws": np.random.default_rng(1).normal(size=(4, 50, 2)),
            "wall_seconds": 0.34,
            "evals": None,
            "grad_evals": None,
            "evals_scope": "sampling_only",
            "sampling_leapfrog_evals": 24,
            "sampling_evals": 24,
            "divergences": 0,
        },
        probe=lambda: 1.0,
        pairs=[(0, None)],
    )
    doc_cs = co.collect(plan, [sr_cs])
    assert doc_cs["cells"][0][5] is None

    # Opt-in save_warmup=True still strips warmup draws and counts both warmup & sampling leapfrogs.
    sub_w, met_w = cs.run_cmdstan_baseline(
        case_id="exact_bimodal_2d",
        stan_file=stan,
        chains=2,
        warmup=2,
        samples=2,
        save_warmup=True,
        timing_policy="warm",
        cpu_cores_pinned=2,
        prebuilt_binary=exe,
    )
    assert sub_w.status == "ok"
    assert "save_warmup=1" in seen_cmds[1]
    assert dict(met_w.protocol.extra)["save_warmup"] == "1"
    assert sub_w.oracle_counts == {"log_density_gradient": 36}
    assert met_w.warmup_evals == 12
    assert met_w.sampling_evals == 24
    assert met_w.sampling_leapfrog_evals == 24
    assert met_w.total_evals == 36
    assert met_w.evals_scope == "warmup_and_sampling"
    assert sub_w.draws is not None and sub_w.draws.shape == (4, 2)


# ---------------------------------------------------------------------------
# 6. P1-7: No walnutpie-only 100-try param_initialize() retry loop
# ---------------------------------------------------------------------------


def test_walnutpie_meter_has_no_special_case_init_retry(tmp_path: Path) -> None:
    calls = 0

    def failing_walnuts_stan(model: Any, **kw: Any) -> Any:
        nonlocal calls
        calls += 1
        raise RuntimeError("param_initialize() failed on ODE step limit")

    class FakeMeter:
        path = tmp_path / "meter.so"

        def reset_counts(self) -> None:
            pass

        def ledger(self) -> dict[str, int]:
            return {"log_density": 0, "log_density_gradient": 0}

    with pytest.raises(RuntimeError, match="param_initialize\\(\\) failed"):
        _meter._run_walnuts_metered(
            SimpleNamespace(walnuts_stan=failing_walnuts_stan),
            FakeMeter(),  # type: ignore[arg-type]
            tmp_path / "real.so",
            {},
            0.0,
            chains=2,
            tune=50,
            draws=10,
            seed=1,
            cores=1,
            bridgestan_module=SimpleNamespace(StanModel=lambda *a, **kw: object()),
        )
    assert calls == 1


# ---------------------------------------------------------------------------
# 7. P0-3 / P0-5: Crashed peer cells in collect(), per-row provenance, quarantine
# ---------------------------------------------------------------------------


def test_collect_handles_crashed_and_timed_out_peer_cells_cleanly(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan(
        (case,),
        ["numenomics", "stanli", "walnutpie"],
        n_seeds=2,
        n_draws=200,
        n_null=20,
        budget=co.sota_bakeoff_budget(4),
        block_split_ref=True,
    )
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell: co.Cell, sdoc: Mapping[str, Any], out_dir: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        if cell.method == "walnutpie":
            return {"status": "crash", "wall_seconds": 0.5, "evals": 0, "error": "init crash"}
        if cell.method == "stanli" and cell.seed == 1:
            return {"status": "timeout", "wall_seconds": 1800.0, "evals": 0, "error": "timed out"}
        rng = np.random.default_rng(100 + cell.seed)
        draws = rng.normal(size=(4, 50, 2))
        return {"status": "ok", "draws": draws, "wall_seconds": 0.2, "evals": 1000, "divergences": 0}

    sr = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [sr])
    pc = doc["per_case"][case]
    assert pc["numenomics"]["status"] == {"ok": 2}
    assert pc["numenomics"]["bias_ess"] is not None
    assert pc["stanli"]["status"] == {"ok": 1, "timeout": 1}
    assert len(pc["stanli"]["seed_bias_ess"]) == 2
    assert pc["stanli"]["seed_bias_ess"][0] is not None and pc["stanli"]["seed_bias_ess"][1] is None
    # Prevent survivor bias: partial surviving seeds must NOT publish aggregate bias_ess or paired contrast.
    assert pc["stanli"]["bias_ess"] is None
    assert "paired_risk_vs_numenomics" not in pc["stanli"]
    assert pc["walnutpie"]["status"] == {"crash": 2}
    assert pc["walnutpie"]["bias_ess"] is None
    assert doc["rankings"][case] == ["numenomics"]

    # Explicit require_complete=True still rejects peer runtime failures.
    with pytest.raises(ValueError, match="runtime failure"):
        co.collect(plan, [sr], require_complete=True)


def test_collect_preserves_per_row_provenance_and_blocks_quarantine_wiping(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["numenomics", "nutpie"], n_seeds=2, n_draws=200, n_null=20, n_shards=2, session_id="batch-v08")
    assert plan["session_id"] == "batch-v08"
    s0 = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}
    s1 = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 1, "cells": [c.to_json() for c in co.shard_cells(plan, 1)]}

    def runner(cell: co.Cell, sdoc: Mapping[str, Any], out_dir: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        rng = np.random.default_rng(50 + cell.seed)
        return {
            "status": "ok",
            "draws": rng.normal(size=(4, 50, 2)),
            "wall_seconds": 0.15,
            "evals": 800,
            "divergences": 0,
            "engine_sha": f"sha_seed_{cell.seed}" if cell.method == "numenomics" else f"peer_sha_{cell.seed}",
            "timestamp_utc": f"2026-12-29T12:00:0{cell.seed}Z",
        }

    # Shards from the same plan inherit the shared plan-level session_id automatically.
    r0 = co.run_worker(s0, tmp_path / "w0", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    probe_vals = iter([1.0, 1.12])  # 12% calibration drift (> 5% DRIFT_LIMIT)
    r1 = co.run_worker(s1, tmp_path / "w1", method_runner=runner, probe=lambda: next(probe_vals), pairs=[(0, None)])
    assert r0["session_id"] == "batch-v08"
    assert r1["session_id"] == "batch-v08"
    assert r1["quarantined"] is True

    # Tamper shard 1 to claim quarantined=False (and even forge drift=0.01 while keeping before_s/after_s).
    tampered_r1 = {
        **r1,
        "quarantined": False,
        "calibration": {**r1["calibration"], "drift": 0.01},
    }
    doc = co.collect(plan, [r0, tampered_r1])
    # Quarantine MUST NOT be silently wiped to [].
    assert doc["session_id"] == "batch-v08"
    assert doc["quarantined_shards"] == [1]
    assert doc["quarantine_policy"] == "excluded"
    assert doc["shards"][1]["quarantined"] is True
    q_by_cell = {row[0]: row[6] for row in doc["cells"]}
    for r in r1["rows"]:
        assert q_by_cell[r["cell_id"]] == 1
    for r in r0["rows"]:
        assert q_by_cell[r["cell_id"]] == 0

    # Per-row provenance (session_id, engine_sha, timestamp_utc) preserved exactly across shards.
    prov = doc["cell_provenance"]
    for r in r0["rows"]:
        assert prov[r["cell_id"]]["session_id"] == "batch-v08"
        assert prov[r["cell_id"]]["timestamp_utc"] == "2026-12-29T12:00:00Z"
        assert prov[r["cell_id"]]["engine_sha"] == ("sha_seed_0" if r["method"] == "numenomics" else "peer_sha_0")
    for r in r1["rows"]:
        assert prov[r["cell_id"]]["session_id"] == "batch-v08"
        assert prov[r["cell_id"]]["timestamp_utc"] == "2026-12-29T12:00:01Z"

    # B2: 1 quarantined shard out of 2 MUST be REJECTED under require_complete=True!
    with pytest.raises(ValueError, match="quarantined shards"):
        co.collect(plan, [r0, r1], require_complete=True)
    with pytest.raises(ValueError, match="quarantined shards"):
        co.collect(plan, [r0, r1], require_complete=True, include_quarantined=True)

    # M3 + Nit 1: Missing/incomplete/invalid calibration fails closed (quarantined=True).
    assert co._shard_is_quarantined({"shard": 0}) is True
    assert co._shard_is_quarantined({"shard": 0, "calibration": {}}) is True
    assert co._shard_is_quarantined({"shard": 0, "calibration": {"drift": 0.0}}) is True
    assert co._shard_is_quarantined({"shard": 0, "calibration": {"before_s": 0.05, "drift": 0.0}}) is True
    assert co._shard_is_quarantined({"shard": 0, "calibration": {"before_s": 0.0, "after_s": 0.05, "drift": 0.0}}) is True
    assert co._shard_is_quarantined({"shard": 0, "calibration": {"before_s": 0.05, "after_s": 0.05, "drift": -0.01}}) is True
    assert co._shard_is_quarantined({"shard": 0, "calibration": {"before_s": 0.05, "after_s": 0.05, "drift": 0.0}}) is False
    missing_cal_r1 = {k: v for k, v in r1.items() if k != "quarantined"}
    missing_cal_r1["calibration"] = {}
    doc_missing_cal = co.collect(plan, [r0, missing_cal_r1])
    assert doc_missing_cal["quarantined_shards"] == [1]

    # verify_quarantine_integrity rejects documents that silently wipe quarantined_shards to [].
    wiped = {**doc, "quarantined_shards": []}
    with pytest.raises(ValueError, match="calibration drift exceeds limit"):
        co.verify_quarantine_integrity(wiped)


# ---------------------------------------------------------------------------
# 8. v0.9.0 Stage 4 reactive_retry companion exporter invariants
# ---------------------------------------------------------------------------


def test_v090_reactive_retry_companion_invariants_and_fail_closed(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "eval" / "scripts"))
    import export_v090_apin_release as v090

    baselines = ROOT / "flywheel" / "baselines"
    release_payload = v090.build_release(baselines)
    retry_payload = v090.build_reactive_retry(baselines, release_payload)
    assert retry_payload is not None
    assert retry_payload["n_cases"] == 36
    assert retry_payload["n_case_method_pairs"] == 141
    assert retry_payload["n_cells"] == 564
    assert retry_payload["n_missing"] == 0
    assert retry_payload["throttle_events"] == 0
    assert retry_payload["summary"]["stan_bnn"] == {"n_cases": 25, "n_pairs": 110, "n_cells": 440}
    assert retry_payload["summary"]["cross_ppl"] == {"n_cases": 11, "n_pairs": 31, "n_cells": 124}
    assert len(retry_payload["targets"]) == 36
    assert sum(len(t["methods"]) for t in retry_payload["targets"]) == 141

    # Primary paper_evals and cross_ppl remain strictly default-method (zero *_retry pollution).
    for t in release_payload["paper_evals"]["targets"]:
        assert all(not m.endswith("_retry") for m in t["methods"])
    for t in release_payload["cross_ppl"]["targets"]:
        assert all(not m.endswith("_retry") for m in t["methods"])

    # Fail closed on non-zero missing cells, non-zero throttles, or non-retry method names.
    src_bundle = json.loads((baselines / v090.REACTIVE_RETRY_FILE).read_text(encoding="utf-8"))
    bad_missing = {**src_bundle, "n_missing": 1}
    p_missing = tmp_path / "bad_missing.json"
    p_missing.write_text(json.dumps(bad_missing), encoding="utf-8")
    with pytest.raises(ValueError, match="n_missing"):
        v090.load_v090_reactive_retry(p_missing)

    bad_throttle = {**src_bundle, "throttle_events": 1}
    p_throttle = tmp_path / "bad_throttle.json"
    p_throttle.write_text(json.dumps(bad_throttle), encoding="utf-8")
    with pytest.raises(ValueError, match="throttle_events"):
        v090.load_v090_reactive_retry(p_throttle)

    first_cid = next(iter(src_bundle["cases"]))
    bad_method_case = json.loads(json.dumps(src_bundle["cases"][first_cid]))
    bad_method_case["run"]["methods"][0] = "nutpie"
    bad_methods = {**src_bundle, "cases": {**src_bundle["cases"], first_cid: bad_method_case}}
    p_method = tmp_path / "bad_method.json"
    p_method.write_text(json.dumps(bad_methods), encoding="utf-8")
    with pytest.raises(ValueError, match="non-retry method"):
        v090.load_v090_reactive_retry(p_method)


# ---------------------------------------------------------------------------
# 9. v0.10.0 flat-2270 MHz m0pad delta-sweep release exporter invariants
# ---------------------------------------------------------------------------


def test_v010_delta_sweep_exporter_invariants_and_fail_closed(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "eval" / "scripts"))
    import export_v010_apin_release as v010

    baselines = ROOT / "flywheel" / "baselines"
    payload = v010.build_release(baselines)
    assert payload["rev"] == "v0.10.0"
    assert payload["provenance"]["engine"]["numenomics_git_sha"] == v010.EXPECTED_NUMENOMICS_GIT_SHA
    assert payload["provenance"]["engine"]["worker_sha256"] == v010.EXPECTED_WORKER_SHA256
    assert payload["provenance"]["delta_sweep"]["competitor_archive_rev"] == "v0.9.0"
    assert payload["provenance"]["delta_sweep"]["calibration_probe"]["v010_n_shards"] == 45
    assert payload["provenance"]["carried_over"]["gpu_t4"]["carried_over_from_rev"] == "v0.9.0"
    assert payload["provenance"]["carried_over"]["prism_sbi"]["carried_over_from_rev"] == "v0.9.0"
    assert payload["provenance"]["carried_over"]["pfn_ppd"]["carried_over_from_rev"] == "v0.9.0"
    assert payload["paper_evals"]["n_targets"] == 35
    assert payload["cross_ppl"]["n_targets"] == 13
    sbi_payload = v010.build_prism_sbi(baselines)
    pfn_payload = v010.build_pfn_ppd(baselines)
    assert sbi_payload is not None and sbi_payload["provenance"]["carried_over_from_rev"] == "v0.9.0"
    assert pfn_payload is not None and pfn_payload["provenance"]["carried_over_from_rev"] == "v0.9.0"

    # Fail closed on missing cells, quarantined shard, wrong SHA, wrong worker SHA-256,
    # non-zero throttles, host path leak, private target id, or budget mismatch.
    src_dev = json.loads((baselines / "sota_bakeoff_v010_dev.json").read_text(encoding="utf-8"))
    arch_dev = json.loads((baselines / "sota_bakeoff_v090_dev.json").read_text(encoding="utf-8"))
    expected_methods = ["numenomics", "cascade_v06_blackbox"]

    def _write_case(name: str, doc: dict[str, Any]) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    with pytest.raises(ValueError, match="missing cells"):
        v010.load_v010_delta_run(_write_case("missing.json", {**src_dev, "n_missing": 1}), "v08_dev", expected_methods)

    with pytest.raises(ValueError, match="quarantined"):
        v010.load_v010_delta_run(
            _write_case("quar.json", {**src_dev, "quarantined_shards": [0]}), "v08_dev", expected_methods
        )

    with pytest.raises(ValueError, match="numenomics_git_sha"):
        v010.load_v010_delta_run(
            _write_case("bad_sha.json", {**src_dev, "numenomics_git_sha": "deadbeef" * 5}),
            "v08_dev",
            expected_methods,
        )

    with pytest.raises(ValueError, match="worker_sha256"):
        v010.load_v010_delta_run(
            _write_case("bad_worker.json", {**src_dev, "worker_sha256": "0" * 64}),
            "v08_dev",
            expected_methods,
        )

    bad_ta = {**src_dev, "thermal_audit": {**src_dev["thermal_audit"], "throttle_events": 1}}
    with pytest.raises(ValueError, match="throttle_events"):
        v010.load_v010_delta_run(_write_case("bad_ta.json", bad_ta), "v08_dev", expected_methods)

    old_m = src_dev["methods"][0]
    bad_m = "numenomics_whitebox:/home/user/worker"
    bad_host = {
        **src_dev,
        "methods": [bad_m, src_dev["methods"][1]],
        "per_case": {
            cid: {(bad_m if m == old_m else m): agg for m, agg in m_map.items()}
            for cid, m_map in src_dev["per_case"].items()
        },
    }
    with pytest.raises(ValueError, match="host path"):
        v010.load_v010_delta_run(_write_case("bad_host.json", bad_host), "v08_dev", expected_methods)

    private_case_id = "priv" + "_synthetic_holdout"
    first_cid = src_dev["case_ids"][0]
    bad_priv = {
        **src_dev,
        "case_ids": [private_case_id, *src_dev["case_ids"][1:]],
        "per_case": {
            (private_case_id if cid == first_cid else cid): m_map
            for cid, m_map in src_dev["per_case"].items()
        },
    }
    with pytest.raises(ValueError, match="private"):
        v010.load_v010_delta_run(_write_case("bad_priv.json", bad_priv), "v08_dev", expected_methods)

    for marker_name, marker_val in (
        ("bad_hyphen_marker.json", "priv" + "-secret-pack"),
        ("bad_holdout_marker.json", "private" + "_holdout_suite"),
        ("bad_pack_marker.json", "apin" + "-private/pack"),
    ):
        bad_marker = {**src_dev, "session_id": marker_val}
        with pytest.raises(ValueError, match="private"):
            v010.load_v010_delta_run(_write_case(marker_name, bad_marker), "v08_dev", expected_methods)

    bad_budget = {**src_dev, "budget": {**src_dev["budget"], "max_seconds": 999}}
    with pytest.raises(ValueError, match="budget mismatch"):
        v010.merge_v010_with_v090_archive(bad_budget, arch_dev, "v08_dev", "bad_budget.json", "arch.json")

    # Fail closed if a competitor cell drifts from locked v0.9.0.json.
    tampered = json.loads(json.dumps(payload))
    tampered["paper_evals"]["targets"][0]["methods"]["nutpie"]["time_s"] = 99999.0
    with pytest.raises(ValueError, match="drifted from locked v0.9.0"):
        v010.verify_v090_competitor_parity(tampered)
