"""Regression tests for Cascade v0.6 adversarial audit fixes across metering, pools, runner, and exporters."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import colab_orchestrator as co
from apin_eval.baselines._jax_lane import LaneTiming
from apin_eval.baselines._meter import ApinMeter, _run_walnuts_metered
from apin_eval.baselines.numenomics_adapter import run_numenomics_metered_stan
from apin_eval.friends_targets import load_or_bootstrap_friends_referee
from apin_eval.referee_v2 import WhitenedAsinhTransform


DUAL_MODE_WORKER = """#!{python}
import json, os, sys
import numpy as np
sys.path.insert(0, {root!r})
from harness.v2_ipc import encode_approx_v2_result
a = sys.argv[1:]
arg = lambda k: a[a.index(k) + 1]
has_stan_file = "--stan-file" in a
wb_env = os.environ.get("NUMENOMICS_V06_WHITEBOX")
counts_file = os.environ.get("APIN_METER_COUNTS_FILE")
data = json.load(open(arg("--data")))
c, n, d = int(arg("--n-chains")), int(arg("--max-draws")), int(data["D"])
from apin_eval.frontier_stan import _canonical_target
u = _canonical_target({case!r}).sample_exact(np.random.default_rng(int(arg("--seed"))), c * n)
z = np.linalg.solve(np.asarray(data["A"]), (u - np.asarray(data["b"])).T).T.reshape(c, n, d)
wb_active = bool(has_stan_file and wb_env != "0")
diag = {{
    "cascade_version": "0.6.0",
    "output_contract": "distribution",
    "kernel": "AdaptiveWalnuts",
    "whitebox_active": wb_active,
    "whitebox_lift_level": "L2" if wb_active else "none",
    "whitebox_affine_peeled": 2 if wb_active else 0,
    "whitebox_funnel_edges": 1 if wb_active else 0,
    "whitebox_schur_eliminated": 3 if wb_active else 0,
    "warmup_evals": 100,
    "sampling_evals": 400,
    "total_evals": 500,
    "warmup_seconds": 0.05,
    "sampling_seconds": 0.15,
}}
if counts_file and {write_ledger!r}:
    with open(counts_file, "w", encoding="utf-8") as fh:
        json.dump({{
            "log_density_calls": 10,
            "log_density_grad_calls": 480,
            "hvp_calls": 12,
            "hessian_calls": 0,
            "hessian_grad_equiv": 0,
            "grad_equiv_evals": 504,
            "total_evals": 514,
            "budget_rejects": 0,
        }}, fh)
open(arg("--out"), "wb").write(encode_approx_v2_result(z, None, diag))
json.dump(diag, open(arg("--out") + ".json", "w"))
"""


def test_numenomics_adapter_reads_apin_meter_counts_file_and_dual_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = "exact_bimodal_2d"
    worker = tmp_path / "numenomics-worker"
    worker.write_text(DUAL_MODE_WORKER.format(python=sys.executable, root=str(ROOT), case=case, write_ledger=True), encoding="utf-8")
    worker.chmod(0o755)
    meter = tmp_path / "libapin_meter.so"
    meter.write_bytes(b"")
    monkeypatch.setenv("APIN_METER_SO", str(meter))
    monkeypatch.setattr(co, "_precompiled_real_so", lambda stan_file: (tmp_path / "real.so", 0.25))

    plan = co.make_plan(
        (case,),
        [f"numenomics_whitebox:{worker}", f"numenomics_blackbox:{worker}"],
        n_seeds=2,
        n_draws=200,
        n_null=30,
    )
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }
    res = co.run_worker(shard, tmp_path / "w", probe=lambda: 1.0, pairs=[(min(os.sched_getaffinity(0)), None)])
    doc = co.collect(plan, [res])

    wb = doc["per_case"][case][f"numenomics_whitebox:{worker}"]
    bb = doc["per_case"][case][f"numenomics_blackbox:{worker}"]

    assert wb["evals_source"] == "apin_meter"
    assert wb["median_evals"] == 514.0
    assert wb["median_grad_evals"] == 504.0
    assert wb["median_density_evals"] == 10.0
    assert wb["median_worker_reported_evals"] == 500.0
    assert wb["median_meter_evals_diff"] == 14.0
    assert wb["access_contract"] == "whitebox"
    assert wb["diagnostics"]["cascade_version"] == "0.6.0"
    assert wb["diagnostics"]["output_contract"] == "distribution"
    assert wb["diagnostics"]["access_contract"] == "whitebox"
    assert wb["diagnostics"]["whitebox_active"] is True
    assert wb["diagnostics"]["whitebox_lift_level"] == "L2"
    assert wb["diagnostics"]["whitebox_affine_peeled"] == 2
    assert wb["diagnostics"]["whitebox_funnel_edges"] == 1
    assert wb["diagnostics"]["whitebox_schur_eliminated"] == 3

    assert bb["evals_source"] == "apin_meter"
    assert bb["access_contract"] == "blackbox"
    assert bb["diagnostics"]["access_contract"] == "blackbox"
    assert bb["diagnostics"]["whitebox_active"] is False
    assert bb["diagnostics"]["whitebox_lift_level"] == "none"
    assert bb["diagnostics"]["whitebox_affine_peeled"] == 0
    assert bb["diagnostics"]["whitebox_funnel_edges"] == 0
    assert bb["diagnostics"]["whitebox_schur_eliminated"] == 0


def test_numenomics_adapter_falls_back_when_no_meter_ledger(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    worker = tmp_path / "numenomics-worker"
    worker.write_text(DUAL_MODE_WORKER.format(python=sys.executable, root=str(ROOT), case=case, write_ledger=False), encoding="utf-8")
    worker.chmod(0o755)
    meter = tmp_path / "libapin_meter.so"
    meter.write_bytes(b"")
    stan = tmp_path / "model.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"D": 2, "A": [[1.0, 0.0], [0.0, 1.0]], "b": [0.0, 0.0]}), encoding="utf-8")

    out = run_numenomics_metered_stan(
        case_id=case,
        stan_file=stan,
        data_file=data,
        worker_binary=worker,
        meter_so=meter,
        real_so=tmp_path / "real.so",
        n_chains=2,
        draws_per_chain=50,
        whitebox=False,
    )
    assert out["status"] == "ok"
    assert out["evals_source"] == "worker_diagnostics"
    assert out["evals"] == 500
    assert out["worker_reported_evals"] == 500
    assert out["meter_evals_diff"] is None
    assert out["access_contract"] == "blackbox"
    assert out["diagnostics"]["whitebox_active"] is False


def test_git_head_sha_marks_dirty_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    f = repo / "a.txt"
    f.write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    clean_sha = co._git_head_sha(repo)
    assert clean_sha is not None and not clean_sha.endswith("-dirty")
    f.write_text("dirty\n", encoding="utf-8")
    dirty_sha = co._git_head_sha(repo)
    assert dirty_sha == f"{clean_sha}-dirty"


def test_walnutpie_meter_divergences_none_when_unreported(tmp_path: Path) -> None:
    fake_meter = SimpleNamespace(
        path=tmp_path / "libapin_meter.so",
        reset_counts=lambda: None,
        ledger=lambda: {"log_density": 0, "log_density_gradient": 10},
    )
    fake_out = SimpleNamespace(raw_parameters=["x"], data=np.zeros((10, 1)))
    fake_wp = SimpleNamespace(walnuts_stan=lambda model, **kw: [fake_out, fake_out])
    fake_bs = SimpleNamespace(StanModel=lambda *a, **kw: object())

    res = _run_walnuts_metered(
        fake_wp,
        fake_meter,  # type: ignore[arg-type]
        tmp_path / "real.so",
        {},
        0.0,
        chains=2,
        tune=50,
        draws=10,
        seed=1,
        bridgestan_module=fake_bs,
    )
    assert res.divergences is None


def test_jax_lane_sample_wall_excludes_jit() -> None:
    t = LaneTiming(jit_s=4.5, warmup_s=1.2, sampling_s=2.3)
    assert t.sample_wall_s == pytest.approx(3.5)
    assert t.total_s == pytest.approx(8.0)


def test_friends_referee_block_mode_out_of_sample_null_and_shrinkage(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    d = 30
    chains = rng.standard_normal((16, 40, d))
    half = 8
    pool_a_full = chains[:half].reshape(-1, d)
    # Test fallback without precomputed asinh_stats when sub-split M < D + 2 (uses Ledoit-Wolf).
    ref_path = tmp_path / "friends_hmetad_sdt.npz"
    np.savez_compressed(ref_path, chains=chains.astype(np.float32))

    # Capture args passed into RefereeV2.build to prove null_chains is disjoint from ref_calib & ref_eval.
    import apin_eval.referee_v2 as rv2

    captured = {}
    orig_build = rv2.RefereeV2.build

    @classmethod  # type: ignore[misc]
    def spy_build(cls, **kw):
        captured.update(kw)
        return orig_build.__func__(cls, **kw)

    old_build = rv2.RefereeV2.build
    rv2.RefereeV2.build = spy_build  # type: ignore[method-assign]
    try:
        ref = load_or_bootstrap_friends_referee(
            "friends_hmetad_sdt",
            200,
            co.bench_secret("test-oos"),
            n_null=20,
            ref_dir=tmp_path,
            shared_reference=False,
        )
    finally:
        rv2.RefereeV2.build = old_build  # type: ignore[method-assign]

    assert ref is not None
    assert captured["shrink_cov"] is True
    # Confirm ref_calib and ref_eval do not overlap with null_chains draws.
    null_draw = captured["null_sampler"](np.random.default_rng(0), 20)
    calib_rows = set(map(tuple, np.round(captured["ref_calib"], 5)))
    eval_rows = set(map(tuple, np.round(captured["ref_eval"], 5)))
    null_rows = set(map(tuple, np.round(null_draw, 5)))
    assert calib_rows.isdisjoint(null_rows)
    assert eval_rows.isdisjoint(null_rows)

    # Test precomputed asinh_stats path.
    asinh = rv2.AsinhTransform.fit(pool_a_full)
    a = asinh.transform(pool_a_full)
    t_pre = WhitenedAsinhTransform.fit(
        pool_a_full[:10],
        asinh_stats={
            "medians": asinh.medians,
            "scales": asinh.scales,
            "center": a.mean(axis=0),
            "cov": np.atleast_2d(np.cov(a, rowvar=False)),
        },
    )
    assert t_pre.dim == d


def test_bakeoff_table_renders_unavailable_and_dual_mode_header() -> None:
    from scripts.run_friends_v06_bakeoff import _format_provenance_header, _physical_core_pools, format_gap_table

    doc = {
        "plan_id": "deadbeef12345678",
        "split": "applied_v06",
        "hardware_profile": "cpu-4",
        "numenomics_git_sha": "abc1234",
        "worker_sha256": "f" * 64,
        "quarantined_shards": [],
        "quarantine_policy": "excluded",
        "case_ids": ["friends_horseshoe_sparse"],
        "methods": ["numenomics_whitebox:/w", "numenomics_blackbox:/w", "numpyro"],
        "per_case": {
            "friends_horseshoe_sparse": {
                "numenomics_whitebox:/w": {
                    "n": 4,
                    "status": {"ok": 4},
                    "access_contract": "whitebox",
                    "bias_ess": {"bias_ess": 120.5},
                    "median_wall_s": 2.5,
                    "median_evals": 4000.0,
                    "median_max_rhat": 1.005,
                    "median_divs": 0.0,
                    "seed_diag_clean": [True, True, True, True],
                    "seed_max_rhat": [1.004, 1.005, 1.008, 1.02],
                },
                "numenomics_blackbox:/w": {
                    "n": 4,
                    "status": {"ok": 4},
                    "access_contract": "blackbox",
                    "bias_ess": {"bias_ess": 40.0},
                    "median_wall_s": 4.0,
                    "median_evals": 8000.0,
                    "median_max_rhat": 1.02,
                    "median_divs": 1.0,
                    "seed_diag_clean": [True, False, False, True],
                    "seed_max_rhat": [1.009, 1.02, 1.03, 1.015],
                },
                "numpyro": {
                    "n": 4,
                    "status": {"unavailable": 4},
                    "reliability": None,
                },
            }
        },
    }
    hdr = _format_provenance_header(doc, cascade_label="cascade_v06")
    assert "deadbeef12345678" in hdr
    assert "abc1234" in hdr
    assert "applied_v06" in hdr
    assert "whitebox" in hdr and "blackbox" in hdr

    tbl, _ = format_gap_table(doc, cascade_label="cascade_v06")
    assert "cascade_v06_whitebox" in tbl
    assert "cascade_v06_blackbox" in tbl
    assert "3/4" in tbl  # R-hat <= 1.01 count for whitebox
    assert "N/A (unavail)" in tbl
    assert "0/4" not in tbl.splitlines()[-1]

    pools = _physical_core_pools(threads=2, parallel_shards=2)
    if len(pools) >= 2:
        assert set(pools[0]).isdisjoint(set(pools[1]))


def _fake_disjoint_pool_shard(args):
    import time

    shard_doc, _work_dir, out_path, _pairs, pin_cpus, _arm = args
    shard_id = shard_doc["shard"]
    # Shard 0 is slower than shard 1 so shard 2 dispatches while shard 0 is still running.
    delay = 0.25 if shard_id == 0 else 0.04
    t0 = time.monotonic()
    time.sleep(delay)
    t1 = time.monotonic()
    Path(out_path).write_text(json.dumps({"shard": shard_id, "cpus": pin_cpus, "t0": t0, "t1": t1}), encoding="utf-8")
    return out_path


def test_parallel_shards_never_overlap_physical_core_pools(tmp_path: Path) -> None:
    from scripts.run_friends_v06_bakeoff import _run_shards_with_disjoint_pools

    core_pools = [[0, 2], [4, 6]]
    shard_specs = [
        ({"shard": s}, str(tmp_path / f"w{s}"), str(tmp_path / f"s{s}.json"), None)
        for s in range(4)
    ]
    done = _run_shards_with_disjoint_pools(
        shard_specs,
        core_pools,
        parallel=2,
        runner=_fake_disjoint_pool_shard,
    )
    records = [json.loads(Path(p).read_text(encoding="utf-8")) for p in done]
    assert len(records) == 4
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a, b = records[i], records[j]
            overlaps = a["t0"] < b["t1"] and b["t0"] < a["t1"]
            if overlaps:
                assert set(a["cpus"]).isdisjoint(set(b["cpus"])), f"overlapping shards shared cores: {a} vs {b}"


def test_export_v3_and_v06_dual_mode_access_contract_and_labeling() -> None:
    from eval.scripts import export_v06_apin_release as exp_v06
    from scripts import export_v3_site_data as exp_v3

    assert exp_v3.canonical_method("numenomics_whitebox:/w") == "numenomics_cascade_v06_whitebox"
    assert exp_v3.canonical_method("numenomics_blackbox:/w") == "numenomics_cascade_v06_blackbox"
    assert (
        exp_v3.canonical_method("numenomics:/w", doc={"split": "applied_v06"}, cell={"diagnostics": {"whitebox_active": True}})
        == "numenomics_cascade_v06_whitebox"
    )
    assert (
        exp_v3.canonical_method("numenomics:/w", doc={"cascade_version": "0.6.0"}, cell={"diagnostics": {"whitebox_active": False}})
        == "numenomics_cascade_v06_blackbox"
    )
    assert exp_v3._normalize_run({
        "arena": "posterior",
        "hardware_profile": "cpu-4",
        "suite": "applied_v06",
        "method": "numenomics_cascade_v06_whitebox",
    })["access_contract"] == "whitebox"

    # Legacy v0.5.2 labeling stays intact.
    assert exp_v3.canonical_method("numenomics:/w", git_sha="9b07f01") == "numenomics_cascade_v052"
    assert exp_v3.canonical_method("numenomics:/w", git_sha="cc4df62") == "numenomics_sota_v050"

    # Cascade v0.7.0 is recognized cleanly (never misclassified as v052 or v06).
    for cv in ("0.7.0", "0.7", "v0.7.0", "v0.7", "cascade_v07"):
        assert (
            exp_v3.canonical_method("numenomics:/w", doc={"cascade_version": cv}, cell={"diagnostics": {"whitebox_active": True}})
            == "numenomics_cascade_v07_whitebox"
        )
        assert (
            exp_v3.canonical_method("numenomics:/w", doc={"cascade_version": cv}, cell={"diagnostics": {"whitebox_active": False}})
            == "numenomics_cascade_v07_blackbox"
        )
        assert (
            exp_v3.canonical_method("numenomics_whitebox:/w", doc={"cascade_version": cv})
            == "numenomics_cascade_v07_whitebox"
        )
        assert (
            exp_v3.canonical_method("numenomics_blackbox:/w", doc={"cascade_version": cv})
            == "numenomics_cascade_v07_blackbox"
        )
    assert (
        exp_v3.canonical_method(
            "numenomics:/w",
            doc={"split": "applied_v06"},
            cell={"diagnostics": {"cascade_version": "0.7.0", "whitebox_active": True}},
        )
        == "numenomics_cascade_v07_whitebox"
    )
    assert exp_v3.method_label("numenomics_cascade_v07_whitebox") == "Cascade v0.7 (white-box)"
    assert exp_v3.method_label("numenomics_cascade_v07_blackbox") == "Cascade v0.7 (black-box)"

    # Cascade v0.8.0 is recognized cleanly (never misclassified as v052, v06, or v07).
    for cv in ("0.8.0", "0.8", "v0.8.0", "v0.8", "cascade_v08"):
        assert (
            exp_v3.canonical_method("numenomics:/w", doc={"cascade_version": cv}, cell={"diagnostics": {"whitebox_active": True}})
            == "numenomics_cascade_v08_whitebox"
        )
        assert (
            exp_v3.canonical_method("numenomics:/w", doc={"cascade_version": cv}, cell={"diagnostics": {"whitebox_active": False}})
            == "numenomics_cascade_v08_blackbox"
        )
        assert (
            exp_v3.canonical_method("numenomics_whitebox:/w", doc={"cascade_version": cv})
            == "numenomics_cascade_v08_whitebox"
        )
        assert (
            exp_v3.canonical_method("numenomics_blackbox:/w", doc={"cascade_version": cv})
            == "numenomics_cascade_v08_blackbox"
        )
    assert (
        exp_v3.canonical_method(
            "numenomics:/w",
            doc={"split": "applied_v06"},
            cell={"diagnostics": {"cascade_version": "0.8.0", "whitebox_active": True}},
        )
        == "numenomics_cascade_v08_whitebox"
    )
    assert (
        exp_v3.canonical_method("numenomics_blackbox:/w", doc={"cascade_arm": "v0.8"})
        == "numenomics_cascade_v08_blackbox"
    )
    assert exp_v3.method_label("numenomics_cascade_v08_whitebox") == "Cascade v0.8 (white-box)"
    assert exp_v3.method_label("numenomics_cascade_v08_blackbox") == "Cascade v0.8 (black-box)"
    assert exp_v3.method_label("numenomics_cascade_v080_whitebox") == "Cascade v0.8.0 (white-box)"
    assert exp_v3.method_label("numenomics_cascade_v080_blackbox") == "Cascade v0.8.0 (black-box)"

    # Dual-mode v0.6.0 release export preserves both modes side-by-side.
    doc = {
        "schema": "apin.run.v1",
        "plan_id": "plan123",
        "split": "applied_v06",
        "hardware_profile": "cpu-4",
        "numenomics_git_sha": "abc1234",
        "worker_sha256": "e" * 64,
        "quarantined_shards": [],
        "quarantine_policy": "excluded",
        "n_draws": 4000,
        "n_seeds": 2,
        "case_ids": ["friends_horseshoe_sparse"],
        "methods": ["numenomics_whitebox:/w", "numenomics_blackbox:/w", "nutpie"],
        "cells_columns": ["cell_id", "status", "rung", "n_rel", "wall_s", "evals", "quarantined"],
        "cells": [
            ["b0000-m0", "ok", "Precision", 4000, 1.0, 500, 0],
            ["b0001-m0", "ok", "Precision", 4000, 1.2, 520, 0],
            ["b0000-m1", "ok", "Standard", 1000, 2.0, 900, 0],
            ["b0001-m1", "ok", "Standard", 1000, 2.2, 950, 0],
            ["b0000-m2", "ok", "Standard", 1000, 3.0, 1200, 0],
            ["b0001-m2", "ok", "Standard", 1000, 3.4, 1300, 0],
        ],
        "per_case": {
            "friends_horseshoe_sparse": {
                "numenomics_whitebox:/w": {
                    "n": 2,
                    "status": {"ok": 2},
                    "rungs": {"Precision": 2},
                    "median_wall_s": 1.1,
                    "median_evals": 510.0,
                    "median_n_rel": 4000.0,
                    "bias_ess": {"bias_ess": 300.0},
                    "evals_source": "apin_meter",
                    "access_contract": "whitebox",
                    "median_worker_reported_evals": 500.0,
                    "median_meter_evals_diff": 10.0,
                    "diagnostics": {"cascade_version": "0.6.0", "whitebox_active": True, "whitebox_lift_level": "L2"},
                },
                "numenomics_blackbox:/w": {
                    "n": 2,
                    "status": {"ok": 2},
                    "rungs": {"Standard": 2},
                    "median_wall_s": 2.1,
                    "median_evals": 925.0,
                    "median_n_rel": 1000.0,
                    "bias_ess": {"bias_ess": 120.0},
                    "evals_source": "apin_meter",
                    "access_contract": "blackbox",
                    "diagnostics": {"cascade_version": "0.6.0", "whitebox_active": False},
                },
                "nutpie": {
                    "n": 2,
                    "status": {"ok": 2},
                    "rungs": {"Standard": 2},
                    "median_wall_s": 3.2,
                    "median_evals": 1250.0,
                    "median_n_rel": 1000.0,
                    "bias_ess": {"bias_ess": 100.0},
                },
            }
        },
    }
    rel = exp_v06.build_v06_dual_mode_release(doc)
    assert rel["rev"] == "v0.6.0"
    assert rel["provenance"]["method_contracts"] == {
        "cascade_v06_whitebox": "whitebox",
        "cascade_v06_blackbox": "blackbox",
    }
    m = rel["paper_evals"]["targets"][0]["methods"]
    assert m["cascade_v06_whitebox"]["apin"]["access_contract"] == "whitebox"
    assert m["cascade_v06_whitebox"]["apin"]["evals_source"] == "apin_meter"
    assert m["cascade_v06_whitebox"]["apin"]["whitebox_lift_level"] == "L2"
    assert m["cascade_v06_whitebox"]["apin"]["median_meter_evals_diff"] == 10.0
    assert m["cascade_v06_blackbox"]["apin"]["access_contract"] == "blackbox"
    assert rel["paper_evals"]["targets"][0]["rel"]["cascade_v06_whitebox"]["min_ess"] == 3.0
    assert rel["paper_evals"]["targets"][0]["rel"]["cascade_v06_blackbox"]["min_ess"] == 1.2

    # Quarantined documents are refused.
    bad = {**doc, "quarantined_shards": [0]}
    with pytest.raises(ValueError, match="quarantined"):
        exp_v06.build_v06_dual_mode_release(bad)
