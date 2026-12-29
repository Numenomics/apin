"""Colab orchestrator: Latin-square plans, shards, CPU pairs, drift guard, run.json size, stop-by-name."""

from __future__ import annotations

import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apin_eval import eval_orchestrator as co
from apin_eval.frontier_stan import _canonical_target

CASES = ("exact_bimodal_2d", "exact_student_t_4d")


def test_stop_command_never_targets_all_sessions() -> None:
    s = co.ColabSession("opus2-apin-spine", Path("/tmp/x.json"), Path("/bin/colab"))
    assert s.stop_cmd() == ["/bin/colab", "--config", "/tmp/x.json", "stop", "-s", "opus2-apin-spine"]
    assert co.stop_session_cmd("abc") [-3:] == ["stop", "-s", "abc"]
    for cmd in (s.new_cmd(), s.exec_cmd("f.py"), s.upload_cmd("a", "/b"), s.download_cmd("/b", "a"), s.stop_cmd()):
        assert "--all" not in cmd and cmd[cmd.index("-s") + 1] == "opus2-apin-spine"
    with pytest.raises(ValueError):
        co.ColabSession("--all")
    with pytest.raises(ValueError):
        co.ColabSession("")
    with pytest.raises(ValueError, match="--all"):
        co.run_cmd(["colab", "stop", "--all"])


def test_latin_square_balances_positions() -> None:
    orders = co.latin_square_orders(3, 6)
    for b in orders:
        assert sorted(b) == [0, 1, 2]
    for m in range(3):
        assert Counter(o.index(m) for o in orders) == Counter({0: 2, 1: 2, 2: 2})


def test_plan_is_deterministic_and_shards_hold_whole_blocks() -> None:
    p1 = co.make_plan(CASES, ["submission:/x.py", "nutpie", "pathfinder"], n_seeds=4, n_shards=3)
    p2 = co.make_plan(CASES, ["submission:/x.py", "nutpie", "pathfinder"], n_seeds=4, n_shards=3)
    assert p1 == p2 and len(p1["cells"]) == 2 * 4 * 3
    seen: list[str] = []
    for k in range(3):
        cells = co.shard_cells(p1, k)
        blocks = {c.block for c in cells}
        assert all(sum(1 for c in cells if c.block == b) == 3 for b in blocks)
        seen += [c.cell_id for c in cells]
    assert sorted(seen) == sorted(c["cell_id"] for c in p1["cells"])
    assert p1["plan_id"] != co.make_plan(CASES, ["nutpie"], n_seeds=4)["plan_id"]
    with pytest.raises(ValueError):
        co.make_plan(["nope"], ["nutpie"], n_seeds=1)
    with pytest.raises(ValueError):
        co.make_plan(CASES, ["nutpie", "nutpie"], n_seeds=1)


def test_cpu_pairs_from_sysfs(tmp_path: Path) -> None:
    for cpu, sib in {0: "0,2", 1: "1,3", 2: "0,2", 3: "1,3", 4: "4"}.items():
        d = tmp_path / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(sib + "\n")
    assert co.cpu_pairs(tmp_path, allowed=[0, 1, 2, 3, 4]) == [(0, 2), (1, 3), (4, None)]
    assert co.cpu_pairs(tmp_path, allowed=[0, 1]) == [(0, 1)]
    (tmp_path / "cpu5" / "topology").mkdir(parents=True)
    (tmp_path / "cpu5" / "topology" / "thread_siblings_list").write_text("5-6\n")
    assert co.cpu_pairs(tmp_path, allowed=[5, 6]) == [(5, 6)]


def test_calibration_drift() -> None:
    assert co.calibration_drift(1.0, 1.04) < co.DRIFT_LIMIT < co.calibration_drift(1.0, 1.06)
    assert co.calibration_drift(0.0, 1.0) == float("inf")
    assert co.calibration_probe(reps=2, inner=2) > 0


def _exact_runner(cell: co.Cell, plan: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
    """Fake method: exact draws mapped into the bundle's z space; `bad` returns a shrunken copy."""
    data = json.loads((bundle_dir / "data.json").read_text())
    a, b = np.asarray(data["A"]), np.asarray(data["b"])
    rng = np.random.default_rng(cell.seed * 7 + (cell.method == "bad"))
    u = _canonical_target(cell.case_id).sample_exact(rng, plan["n_draws"])
    if cell.method == "bad":
        u = u.mean(0) + 0.3 * (u - u.mean(0))
    z = np.linalg.solve(a, (u - b).T).T
    if cell.method == "absent":
        return {"status": "unavailable", "error": "not installed"}
    return {"status": "ok", "draws": z[None], "wall_seconds": 0.01 + 0.001 * cell.seed, "evals": 0}


@pytest.fixture(scope="module")
def worker_result(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = co.make_plan(("exact_bimodal_2d",), ["good", "bad", "absent"], n_seeds=3, n_draws=400, n_null=60)
    shard = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}
    res = co.run_worker(shard, tmp_path_factory.mktemp("w"), method_runner=_exact_runner, probe=lambda: 1.0, pairs=[(0, 1)])
    return plan, res


def test_worker_and_collect_rank_exact_over_shrunk(worker_result: tuple[dict[str, Any], dict[str, Any]]) -> None:
    plan, res = worker_result
    assert not res["quarantined"] and res["cpu_pair"] == [0, 1] and len(res["rows"]) == 9
    run = co.collect(plan, [res])
    pc = run["per_case"]["exact_bimodal_2d"]
    assert pc["good"]["reliability"] == "ok"
    assert pc["bad"]["reliability"] == "silent_fail"
    assert pc["absent"]["reliability"] is None
    assert pc["good"]["open_score"] > pc["bad"]["open_score"] > -8.0
    assert "open_score" not in pc["absent"]
    assert run["rankings"]["exact_bimodal_2d"] == ["good", "bad"]
    assert run["n_missing"] == 0 and len(co.dump_run(run)) < co.RUN_JSON_MAX_BYTES


def test_predictive_summary_requires_complete_finite_scores(worker_result: tuple[dict[str, Any], dict[str, Any]]) -> None:
    plan, res = worker_result
    rows = []
    for r in res["rows"]:
        summary = {"elpd": -10.0 - r["seed"], "ece": 0.1 if r["seed"] else float("nan")}
        rows.append({**r, "diagnostics": {"predictive_summary": summary}})
    doc = co.collect(plan, [{**res, "rows": rows}])
    # Posterior failures still have usable predictions. Never drop a bad seed to get a finite median.
    assert doc["per_case"][CASES[0]]["bad"]["predictive_summary"] == {"elpd": -11.0}
    next(r for r in rows if r["method"] == "bad")["status"] = "timeout"
    partial = co.collect(plan, [{**res, "rows": rows}])
    assert "predictive_summary" not in partial["per_case"][CASES[0]]["bad"]


def test_collect_quarantine_duplicates_and_plan_mismatch(worker_result: tuple[dict[str, Any], dict[str, Any]]) -> None:
    plan, res = worker_result
    q = {**res, "quarantined": True}
    run = co.collect(plan, [q])
    assert run["per_case"] == {} and run["quarantined_shards"] == [0] and run["quarantine_policy"] == "excluded"
    assert co.collect(plan, [q], include_quarantined=True)["rankings"]["exact_bimodal_2d"][0] == "good"
    with pytest.raises(ValueError, match="duplicate"):
        co.collect(plan, [res, res])
    with pytest.raises(ValueError, match="does not match"):
        co.collect(plan, [{**res, "plan_id": "other"}])


def test_enforce_size_drops_cells_then_fails() -> None:
    doc = {"cells": [["x" * 100]] * 2000, "shards": [{"shard": 0, "calibration": {}, "runtime": {}}], "per_case": {}}
    small = co.enforce_size(doc, limit=10_000)
    assert small["cells"] == [] and small["cells_truncated"]
    with pytest.raises(ValueError):
        co.enforce_size({"cells": [], "shards": [], "per_case": {"x": "y" * 20_000}}, limit=10_000)


def test_remote_sources_pass_the_air_gap_lint(tmp_path: Path) -> None:
    from harness.verify_policy import lint_notebook_source

    assert lint_notebook_source(co.remote_worker_source("shard_000.json", "res.json", ["submission_00.py"])) == []
    shard = co.write_shard(co.make_plan(CASES, ["nutpie"], n_seeds=1), 0, tmp_path / "shard_000.json")
    run = co.run_shard_on_colab(co.ColabSession("s1"), shard, tmp_path / "apin.tgz", tmp_path / "r.json", dry_run=True)
    assert run.commands[-1][-3:] == ["stop", "-s", "s1"]
    assert all("--all" not in c for c in run.commands)


def test_pack_apin_excludes_build_and_secrets(tmp_path: Path) -> None:
    import tarfile

    root = tmp_path / "apin"
    (root / "apin_eval" / "__pycache__").mkdir(parents=True)
    (root / "apin_eval" / "x.py").write_text("x = 1\n")
    (root / "apin_eval" / "__pycache__" / "x.pyc").write_bytes(b"\0")
    (root / "harness").mkdir()
    (root / "harness" / ".env").write_text("SECRET=1\n")
    (root / "target").mkdir()
    out = co.pack_apin(root, tmp_path / "a.tgz")
    names = tarfile.open(out).getnames()
    assert "apin/apin_eval/x.py" in names
    assert not any("__pycache__" in n or n.endswith(".env") or "target" in n for n in names)


def test_remote_shard_ships_submissions_without_renaming_methods(tmp_path: Path) -> None:
    sub = tmp_path / "my_sampler.py"
    sub.write_text("def approximate(oracle, budget, rng):\n    pass\n")
    plan = co.make_plan(("exact_bimodal_2d",), [f"submission:{sub}", "nutpie"], n_seeds=1)
    shard = co.write_shard(plan, 0, tmp_path / "shard_000.json")
    run = co.run_shard_on_colab(co.ColabSession("s2"), shard, tmp_path / "apin.tgz", tmp_path / "r.json", dry_run=True)
    uploads = [c for c in run.commands if "upload" in c]
    assert [str(sub), "/content/apin_run_submission_00.py"] == uploads[-1][-2:]
    assert all(c[-1].startswith("/content/apin_run_") for c in uploads)  # flat: colab upload makes no dirs
    shipped = json.loads(Path(uploads[1][-2]).read_text())
    assert shipped["submission_paths"] == {f"submission:{sub}": "/content/apin_run/submission_00.py"}
    assert {c["method"] for c in shipped["cells"]} == {f"submission:{sub}", "nutpie"}
    src = co.remote_worker_source("shard_000.json", "shard_result.json", ["submission_00.py"])
    compile(src, "<kernel>", "exec")
    assert "apin_run_submission_00.py" in src


def test_plans_cover_exactly_one_split() -> None:
    from apin_eval.frontier_stan import FRONTIER_HOLDOUT_CASE_IDS, FRONTIER_VAL_CASE_IDS

    dev = co.make_plan(CASES, ["nutpie"], n_seeds=1)
    assert dev["split"] == "dev" and dev["budget"]["n_chains"] == 4 and dev["budget"]["threads"] == 1
    val = co.plan_for_split("val", ["nutpie", "numenomics:/w"], n_seeds=2)
    assert val["split"] == "val" and tuple(val["case_ids"]) == FRONTIER_VAL_CASE_IDS and len(val["cells"]) == 3 * 2 * 2
    assert tuple(co.make_plan((), ["nutpie"], n_seeds=1, split="holdout")["case_ids"]) == FRONTIER_HOLDOUT_CASE_IDS
    with pytest.raises(ValueError, match="mixed-split"):
        co.make_plan(("exact_funnel_10d", "val_twisted_banana_12d"), ["nutpie"], n_seeds=1)
    with pytest.raises(ValueError, match="not in split"):
        co.make_plan(("exact_funnel_10d",), ["nutpie"], n_seeds=1, split="holdout")
    with pytest.raises(ValueError, match="unknown split"):
        co.make_plan((), ["nutpie"], n_seeds=1, split="train")
    with pytest.raises(ValueError, match="duplicate"):
        co.make_plan(("exact_funnel_10d", "exact_funnel_10d"), ["nutpie"], n_seeds=1)
    with pytest.raises(ValueError, match="empty"):
        co.make_plan((), ["nutpie"], n_seeds=1)
    p = co.make_plan(CASES, ["nutpie"], n_seeds=1, budget={"max_evaluations": 10, "max_seconds": 1.0, "threads": 4})
    assert p["budget"] == {
        "max_evaluations": 10,
        "max_seconds": 1.0,
        "n_chains": 4,
        "threads": 4,
        "warmup": 1000,
        "peer_max_evals": 0,
        "peer_timeout_seconds": 300.0,
    } and co.hardware_profile(4) == "cpu-4"


def test_sota_bakeoff_budget_defaults_to_uncapped_schedules_without_timeouts(tmp_path: Path) -> None:
    from apin_eval.baselines.cmdstan import run_process_group

    assert run_process_group(["true"], timeout=0.0).returncode == 0
    assert run_process_group(["true"], timeout=10.0).returncode == 0

    budget = co.sota_bakeoff_budget(4)
    plan = co.make_plan(("exact_bimodal_2d",), ["good", "bad"], n_seeds=2, n_draws=co.DEFAULT_SOTA_N_DRAWS, n_null=20, budget=budget)
    assert plan["n_draws"] == 4000
    assert plan["budget"] == {
        **co.DEFAULT_BUDGET, "threads": 4, "max_seconds": 0.0, "max_evaluations": 0,
        "peer_max_evals": 0, "peer_timeout_seconds": 0.0, "package_defaults": True,
    }
    for cell in co.shard_cells(plan, 0):
        cb = co.CellBudget.from_plan(plan, cell, (0, None))
        assert cb.max_seconds == cb.peer_timeout_seconds == 0.0
        assert cb.max_evals == 0 and cb.peer_max_evals == 0 and cb.package_defaults is True
        assert cb.n_draws == 4000 and cb.draws_per_chain == 1000
    shard = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}

    def _over_cap_runner(cell: co.Cell, plan_doc: dict, bundle: Path, cpus: tuple[int, int | None]) -> dict:
        if cell.method == "good":
            data = json.loads((bundle / "data.json").read_text())
            a, b = np.asarray(data["A"]), np.asarray(data["b"])
            rng = np.random.default_rng(1000 + cell.seed)
            # Simulate nutpie native defaults returning 6 x 1,000 = 6,000 draws (> 4,000 cap).
            u = _canonical_target(cell.case_id).sample_exact(rng, 6000)
            z = np.linalg.solve(a, (u - b).T).T.reshape(6, 1000, -1)
            return {"status": "ok", "draws": z, "wall_seconds": 0.25, "evals": 12000}
        return _exact_runner(cell, plan_doc, bundle, cpus)

    res = co.run_worker(shard, tmp_path / "w_sota", method_runner=_over_cap_runner, probe=lambda: 1.0, pairs=[(0, None)])
    collected = co.collect(plan, [res], max_bytes=None)
    assert collected["budget"]["package_defaults"] is True
    pc = collected["per_case"]["exact_bimodal_2d"]
    assert pc["good"]["reliability"] == "ok"
    assert pc["good"]["median_n_rel"] == 4000.0
    assert math.isfinite(pc["good"]["rmst_s"]) and pc["good"]["rmst_s"] >= 0.0
    assert math.isfinite(pc["bad"]["rmst_s"]) and pc["bad"]["rmst_s"] > 0.0
    custom = co.sota_bakeoff_budget(1, max_evaluations=900_000, max_seconds=90.0)
    assert custom["max_seconds"] == custom["peer_timeout_seconds"] == 90.0
    assert custom["max_evaluations"] == 900_000 and custom["peer_max_evals"] == 0
    assert co.DEFAULT_BUDGET["max_seconds"] == 60.0


@pytest.mark.parametrize("peer", [
    "cmdstan_diag_e", "cmdstan_dense_e", "numpyro", "blackjax_nuts", "blackjax_smc", "pathfinder", "cmdstan_pathfinder",
])
def test_plan_rejects_unsupported_peer_caps(peer: str) -> None:
    budget = {"peer_max_evals": 200_000}
    for methods in ([peer], ["nutpie", "walnutpie", peer]):
        with pytest.raises(ValueError, match=f"peer_max_evals.*{peer}"):
            co.make_plan(CASES, methods, budget=budget)
    plan = co.make_plan(CASES, ["numenomics", "nutpie", "walnutpie"], budget=budget)
    assert plan["budget"]["peer_max_evals"] == 200_000


def test_unconverged_runs_are_flagged_whatever_their_accuracy(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"

    def runner(cell: co.Cell, shard: dict[str, Any], bundle_dir: Path, pair: tuple[int, int | None]) -> dict[str, Any]:
        rng = np.random.default_rng(100 + cell.seed)
        m = json.loads((bundle_dir / "data.json").read_text())
        a, b = np.asarray(m["A"]), np.asarray(m["b"])
        u = _canonical_target(case).sample_exact(rng, 400)
        if cell.method.startswith("split"):
            # Accurate when pooled, but each chain covers its own half of the target.
            u = u[np.argsort(u[:, 0])]
            u = np.concatenate([rng.permutation(half) for half in np.split(u, 2)])
        if cell.method.endswith("shifted"):
            u = u + 20.0
        z = np.linalg.solve(a, (u - b).T).T.reshape(2, 200, 2)
        divs = 3 if cell.method.startswith("divergent") else 0
        return {"status": "ok", "draws": z, "wall_seconds": 0.01, "evals": 0, "divergences": divs}

    methods = ["mixed", "split", "divergent", "mixed_shifted", "split_shifted", "divergent_shifted"]
    plan = co.make_plan([case], methods, n_seeds=2, n_draws=400, n_null=200)
    res = co.run_worker({**plan, "shard": 0}, tmp_path, method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    cells = co.collect(plan, [res])["per_case"][case]
    assert {m: c["seed_reliability"] for m, c in cells.items()} == {
        "mixed": ["ok"] * 2,
        "split": ["flagged"] * 2,
        "divergent": ["ok"] * 2,
        "mixed_shifted": ["silent_fail"] * 2,
        "split_shifted": ["flagged"] * 2,
        "divergent_shifted": ["flagged"] * 2,
    }
    assert {m: c["reliability"] for m, c in cells.items()} == {m: c["seed_reliability"][0] for m, c in cells.items()}
    # The measured accuracy stays visible, but an unconverged run has not reached the target.
    assert "none" not in cells["split"]["rungs"]
    assert cells["split"]["rmst_s"] > cells["mixed"]["rmst_s"]


def test_execution_status_survives_referee_penalties(tmp_path: Path) -> None:
    case = CASES[0]
    outcomes = {
        "silent": {"status": "ok", "draws": np.zeros((1, 100, 2))},
        "invalid": {"status": "ok", "draws": np.full((1, 100, 2), np.nan)},
        "missing": {"status": "ok"},
        "abstain": {"status": "ok", "abstain": True},
        "timeout": {"status": "timeout"},
        "crash": {"status": "crash"},
    }
    plan = co.make_plan([case], list(outcomes), n_seeds=2, n_draws=100, n_null=20)
    shard = {**plan, "shard": 0}
    result = co.run_worker(
        shard, tmp_path, method_runner=lambda cell, *_: outcomes[cell.method], probe=lambda: 1.0, pairs=[(0, None)]
    )
    doc = co.collect(plan, [result])
    expected = {"silent": "ok", "missing": "invalid"}
    for method, agg in doc["per_case"][case].items():
        assert agg["status"] == {expected.get(method, method): 2}
    assert doc["per_case"][case]["silent"]["reliability"] == "silent_fail"
    assert doc["per_case"][case]["abstain"]["reliability"] == "abstain"
    assert Counter(row[1] for row in doc["cells"]) == Counter(ok=2, invalid=4, abstain=2, timeout=2, crash=2)


def test_cell_budget_is_shared_by_every_peer() -> None:
    plan = co.make_plan(CASES, ["nutpie", "numenomics"], n_seeds=1, n_draws=1000)
    assert plan["budget"]["max_seconds"] == 60.0
    assert plan["budget"]["warmup"] == 1000
    assert plan["budget"]["peer_max_evals"] == 0
    assert plan["budget"]["peer_timeout_seconds"] == 300.0
    plan_alt = co.make_plan(CASES, ["nutpie", "numenomics"], n_seeds=1, n_draws=1000, budget={"warmup": 500})
    assert plan_alt["plan_id"] != plan["plan_id"]
    cell = co.Cell(**plan["cells"][0])
    cb = co.CellBudget.from_plan(plan, cell, (0, None))
    assert (cb.n_chains, cb.draws_per_chain, cb.threads, cb.max_evals, cb.max_seconds, cb.seed) == (4, 250, 1, 200_000, 60.0, cell.seed + 1)
    assert cb.warmup == 1000
    assert cb.peer_max_evals == 0
    assert cb.peer_timeout_seconds == 300.0
    assert len(cb.cpus) == 1 and cb.hardware_profile == "cpu-1"
    for m in co.PEER_METHODS + ("numenomics", "numenomics:/x", "bridgestan:/x"):
        assert co.is_peer_method(m), m
    assert not co.is_peer_method("bogus")
    with pytest.raises(ValueError, match="unknown method"):
        co.run_method_cell(co.Cell("c", 0, CASES[0], 0, "bogus", 0), plan, Path("/nonexistent"), (0, None))


def test_isolated_peer_kills_blocking_native_call_on_timeout(tmp_path: Path) -> None:
    import sys
    import time

    stan = tmp_path / "m.stan"
    data = tmp_path / "data.json"
    real_so = tmp_path / "real.so"
    stan.write_text("", encoding="utf-8")
    data.write_text('{"D": 2}', encoding="utf-8")
    real_so.write_bytes(b"")

    plan = co.make_plan((CASES[0],), ["nutpie"], n_seeds=1, budget={"peer_timeout_seconds": 0.2})
    cell = co.Cell(**plan["cells"][0])
    cb = co.CellBudget.from_plan(plan, cell, (0, None))
    # Block inside native C `poll(NULL, 0, 5000)` with SIGALRM ignored so only parent kill works.
    hang_code = (
        "import ctypes, signal; "
        "signal.signal(signal.SIGALRM, signal.SIG_IGN); "
        "ctypes.CDLL(None).poll(None, 0, 5000)"
    )
    t0 = time.perf_counter()
    out = co._run_isolated_inproc_peer(
        "nutpie",
        cell,
        cb,
        stan,
        data,
        real_so,
        0.5,
        cmd_override=[sys.executable, "-c", hang_code],
    )
    elapsed = time.perf_counter() - t0
    assert out["status"] == "timeout"
    assert out["draws"] is None
    assert out["compile_seconds"] == 0.5
    assert elapsed < 2.0


def test_pinned_to_restores_affinity() -> None:
    import os

    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("no sched_setaffinity")
    before = os.sched_getaffinity(0)
    cpu = min(before)
    with co.pinned_to([cpu]):
        assert os.sched_getaffinity(0) == {cpu}
    assert os.sched_getaffinity(0) == before


FAKE_WORKER = """#!{python}
import json, sys
sys.path.insert(0, {root!r})
import numpy as np
from harness.v2_ipc import encode_approx_v2_result
a = sys.argv[1:]
arg = lambda k: a[a.index(k) + 1]
data = json.load(open(arg("--data")))
c, n, d = int(arg("--n-chains")), int(arg("--max-draws")), int(data["D"])
assert arg("--threads") == "1" and arg("--bridgestan-so").endswith("libapin_meter.so")
from apin_eval.frontier_stan import _canonical_target
u = _canonical_target({case!r}).sample_exact(np.random.default_rng(int(arg("--seed"))), c * n)
z = np.linalg.solve(np.asarray(data["A"]), (u - np.asarray(data["b"])).T).T.reshape(c, n, d)
diag = {{"kernel": "RowMhmc", "cgtt_rank": 1, "cgtt_declined_at_stage0": False, "cgtt_grad_evals": 77,
        "harmonic_rank": 2, "thin": 1, "warmup_evals": 900, "sampling_evals": 3421,
        "warmup_seconds": 0.1, "sampling_seconds": 0.2, "total_evals": 4321, "notes": ["fake"], "dim": d}}
open(arg("--out"), "wb").write(encode_approx_v2_result(z, None, diag))
json.dump(diag, open(arg("--out") + ".json", "w"))
"""


def test_numenomics_cell_end_to_end_with_fake_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from apin_eval.baselines import ROOT

    case = "exact_bimodal_2d"
    worker = tmp_path / "numenomics-worker"
    worker.write_text(FAKE_WORKER.format(python=sys.executable, root=str(ROOT), case=case))
    worker.chmod(0o755)
    meter = tmp_path / "libapin_meter.so"
    meter.write_bytes(b"")
    monkeypatch.setenv("APIN_METER_SO", str(meter))
    monkeypatch.setattr(co, "_precompiled_real_so", lambda stan_file: (tmp_path / "real.so", 1.25))
    plan = co.make_plan((case,), [f"numenomics:{worker}"], n_seeds=2, n_draws=400, n_null=40)
    shard = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}
    res = co.run_worker(shard, tmp_path / "w", probe=lambda: 1.0, pairs=[(min(__import__("os").sched_getaffinity(0)), None)])
    rows = res["rows"]
    assert [r["status"] for r in rows] == ["ok", "ok"], rows
    r0 = rows[0]
    assert r0["evals"] == 4321 and r0["evals_source"] == "worker_diagnostics" and r0["compile_seconds"] == 1.25
    assert r0["diagnostics"]["kernel"] == "RowMhmc" and r0["diagnostics"]["cgtt_grad_evals"] == 77 and "dim" not in r0["diagnostics"]
    assert r0["verdict"]["reliability"] == "ok"
    run = co.collect(plan, [res])
    pc = run["per_case"][case][f"numenomics:{worker}"]
    assert (pc["median_warmup_evals"], pc["median_sampling_evals"]) == (900, 3421)
    assert (pc["median_warmup_s"], pc["median_sampling_s"]) == (0.1, 0.2)
    assert pc["routing"]["kernel"] == {"RowMhmc": 2} and pc["routing"]["median_total_evals"] == 4321.0
    assert pc["bias_ess"] is not None and run["split"] == "dev" and run["hardware_profile"] == "cpu-1"
    assert run["budget"]["max_seconds"] == 60.0 and run["budget"]["warmup"] == 1000 and run["budget"]["peer_timeout_seconds"] == 300.0


def test_numenomics_adapter_reports_missing_binaries_and_crashes(tmp_path: Path) -> None:
    from apin_eval.baselines.numenomics_adapter import NumenomicsUnavailableError, run_numenomics_metered_stan

    data = tmp_path / "data.json"
    data.write_text('{"D": 2}')
    meter = tmp_path / "libapin_meter.so"
    meter.write_bytes(b"")
    kw = dict(case_id="x", stan_file=tmp_path / "m.stan", data_file=data, real_so=tmp_path / "r.so", meter_so=meter, max_seconds=5.0)
    with pytest.raises(NumenomicsUnavailableError):
        run_numenomics_metered_stan(worker_binary=tmp_path / "missing", **kw)
    bad = tmp_path / "bad-worker"
    bad.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    bad.chmod(0o755)
    out = run_numenomics_metered_stan(worker_binary=bad, **kw)
    assert out["status"] == "crash" and "boom" in out["error"] and out["draws"] is None


def test_collect_excludes_zero_timeout_sentinel_from_median_evals() -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["cmdstan_dense_e"], n_seeds=2, n_draws=400, n_null=40)
    cells = co.shard_cells(plan, 0)
    rows = [
        {
            "cell_id": cells[0].cell_id,
            "case_id": case,
            "method": "cmdstan_dense_e",
            "seed": cells[0].seed,
            "status": "timeout",
            "wall_seconds": 300.0,
            "evals": 0,
            "grad_evals": 0,
            "density_evals": 0,
            "evals_source": None,
            "verdict": {"status": "timeout", "reliability": "silent_fail", "rung": None, "n_rung": 0, "n_rel": 0},
        },
        {
            "cell_id": cells[1].cell_id,
            "case_id": case,
            "method": "cmdstan_dense_e",
            "seed": cells[1].seed,
            "status": "ok",
            "wall_seconds": 42.0,
            "evals": 4909873,
            "grad_evals": 4909873,
            "density_evals": 0,
            "evals_source": "csv_n_leapfrog_proxy",
            "verdict": {"status": "ok", "reliability": "ok", "rung": "Standard", "n_rung": 250, "n_rel": 250},
        },
    ]
    shard_res = {
        "shard": 0,
        "plan_id": plan["plan_id"],
        "quarantined": False,
        "calibration": {"before_s": 0.1, "after_s": 0.1, "drift": 0.0, "limit": 0.05},
        "rows": rows,
    }
    doc = co.collect(plan, [shard_res])
    pc = doc["per_case"][case]["cmdstan_dense_e"]
    assert pc["median_evals"] == 4909873.0
    assert pc["median_grad_evals"] == 4909873.0
    assert pc["evals_source"] == "csv_n_leapfrog_proxy"
    assert "numenomics_git_sha" in doc and doc["numenomics_git_sha"] is None
    assert "worker_sha256" in doc and doc["worker_sha256"] is None


def test_collect_records_numenomics_git_sha_and_worker_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import sys

    from apin_eval.baselines import ROOT

    case = "exact_bimodal_2d"
    worker = tmp_path / "numenomics-worker"
    worker.write_text(FAKE_WORKER.format(python=sys.executable, root=str(ROOT), case=case), encoding="utf-8")
    worker.chmod(0o755)
    expected_worker_sha = hashlib.sha256(worker.read_bytes()).hexdigest()
    expected_git_sha = "deadbeef1234567890abcdef1234567890abcdef"

    meter = tmp_path / "libapin_meter.so"
    meter.write_bytes(b"")
    monkeypatch.setenv("APIN_METER_SO", str(meter))
    monkeypatch.setenv("APIN_NUMENOMICS_GIT_SHA", expected_git_sha)
    monkeypatch.setattr(co, "_precompiled_real_so", lambda stan_file: (tmp_path / "real.so", 0.5))

    plan = co.make_plan((case,), [f"numenomics:{worker}"], n_seeds=2, n_draws=400, n_null=40)
    shard = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}
    res = co.run_worker(shard, tmp_path / "w", probe=lambda: 1.0, pairs=[(min(__import__("os").sched_getaffinity(0)), None)])
    assert res["provenance"]["worker_sha256"] == expected_worker_sha
    assert res["provenance"]["numenomics_git_sha"] == expected_git_sha

    # Even if the worker file is removed before host-side collect(), shard provenance is preserved.
    worker.unlink()
    monkeypatch.delenv("APIN_NUMENOMICS_GIT_SHA", raising=False)
    doc = co.collect(plan, [res])
    assert doc["worker_sha256"] == expected_worker_sha
    assert doc["numenomics_git_sha"] == expected_git_sha


def test_stan_program_is_built_once_across_seed_bundles(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from apin_eval import stan_toolchain
    from apin_eval.baselines import _meter, cmdstan

    monkeypatch.delenv("APIN_STAN_BUILD_CACHE", raising=False)
    monkeypatch.setattr(co, "_COMPILE_CACHE", {})
    built: list[Path] = []

    def fake_so(stan_file):
        so = Path(stan_file).with_suffix(".so")
        so.write_bytes(b"")
        built.append(so)
        return so

    def fake_make(cmd, *, timeout):
        exe = Path(cmd[3])
        exe.write_bytes(b"")
        built.append(exe)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_meter, "compile_real_model", fake_so)
    monkeypatch.setattr(cmdstan, "discover_cmdstan_path", lambda: tmp_path)
    monkeypatch.setattr(cmdstan, "run_process_group", fake_make)
    monkeypatch.setattr(stan_toolchain, "tuned_tree", lambda stock: stock)
    monkeypatch.setitem(sys.modules, "bridgestan", SimpleNamespace(compile=SimpleNamespace(get_bridgestan_path=lambda: tmp_path)))

    def bundle(name, program):
        d = tmp_path / name
        d.mkdir()
        (d / "model.stan").write_text(program, encoding="utf-8")
        return d / "model.stan"

    seeds = [bundle(f"block{b}", "parameters { real x; }") for b in range(3)]
    other = bundle("other", "parameters { real y; }")
    for build in (co._precompiled_real_so, lambda f: co._precompiled_cmdstan(f, stan_threads=True)):
        built.clear()
        first = build(seeds[0])
        assert [build(f) for f in seeds] == [first] * 3 and len(built) == 1
        assert build(other)[0] != first[0] and len(built) == 2
        first[0].unlink()  # a swept work dir must rebuild, not hand out a dead path
        assert build(seeds[1])[0].is_file() and len(built) == 3


def test_efficiency_charges_every_evaluation_not_only_metered_gradients():
    row = {"wall_seconds": 2.0, "min_ess_bulk": 400.0, "min_ess_tail": 100.0, "evals": 8000, "grad_evals": 72, "sampling_evals": 6000}
    assert co._efficiency(row, n_draws=2000) == {
        "ess_bulk_per_s": 200.0, "ess_tail_per_s": 50.0, "ess_bulk_per_1k_evals": 50.0, "evals_per_draw": 3.0,
    }
    assert co._efficiency({"wall_seconds": 0.0, "evals": 0}, n_draws=0) == {}


def test_tuned_tree_copies_the_stock_install_and_drops_generic_objects(tmp_path, monkeypatch):
    from apin_eval.stan_toolchain import MAKE_LOCAL, tuned_tree

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    stock = tmp_path / "cmdstan-9"
    (stock / "src").mkdir(parents=True)
    (stock / "make").mkdir()
    (stock / "make" / "local").write_text("CXX=clang++")
    (stock / "makefile").write_text("all:")
    (stock / "src" / "main_threads.o").write_bytes(b"generic x86-64")

    tree = tuned_tree(stock)
    assert (tree / "makefile").is_file()
    assert not (tree / "src" / "main_threads.o").exists()  # linking it would mix Eigen alignments
    assert (tree / "make" / "local").read_text() == "CXX=clang++\n" + MAKE_LOCAL
    assert (stock / "make" / "local").read_text() == "CXX=clang++"
    assert tuned_tree(stock) == tree


def test_run_cmd_defaults_colab_assign_retries_zero_and_blocks_denylist(monkeypatch) -> None:
    captured_env: dict[str, str] = {}

    def fake_run(cmd, *, capture_output, text, timeout, check, env):
        captured_env.update(env)
        if "denylist" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", 'HTTP 503 {"outcome": 5} Outcome.DENYLISTED')
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)

    res = co.run_cmd(["colab", "new", "-s", "ok-session"])
    assert res.returncode == 0
    assert captured_env["COLAB_CLI_ASSIGN_RETRIES"] == "0"

    with pytest.raises(co.ColabAssignmentBlockedError, match="blocked"):
        co.run_cmd(["colab", "new", "-s", "denylist"])


def test_run_worker_pins_calibration_probe_to_worker_cpu(tmp_path: Path, monkeypatch) -> None:
    plan = co.make_plan(("exact_bimodal_2d",), ["good"], n_seeds=1, n_draws=100, n_null=20)
    shard = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}
    probe_pins: list[set[int]] = []
    allowed_cpu = min(__import__("os").sched_getaffinity(0))

    def recording_probe() -> float:
        probe_pins.append(set(__import__("os").sched_getaffinity(0)))
        return 0.05

    res = co.run_worker(
        shard,
        tmp_path / "w",
        method_runner=_exact_runner,
        probe=recording_probe,
        pairs=[(allowed_cpu, None)],
    )
    assert not res["quarantined"]
    assert probe_pins == [{allowed_cpu}, {allowed_cpu}]


def test_isolated_peer_pins_blas_threads_for_cpu1(tmp_path: Path, monkeypatch) -> None:
    captured_env: dict[str, str] = {}

    class FakeProc:
        pid = 12345
        returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    def fake_popen(cmd, *, cwd, env, stdout, stderr, text, start_new_session):
        captured_env.update(env)
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps({"status": "ok", "wall_seconds": 0.1, "evals": 10}))
        np.save(out_dir / "draws.npy", np.zeros((1, 4, 2)))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    stan = tmp_path / "m.stan"
    data = tmp_path / "d.json"
    so = tmp_path / "m.so"
    for p in (stan, data, so):
        p.write_text("{}")
    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "nutpie", 0)
    cb = co.CellBudget(n_draws=4, n_chains=1, threads=1, draws_per_chain=4, max_evals=100, max_seconds=10.0, warmup=10, seed=1, cpus=(0,))
    out = co._run_isolated_inproc_peer("nutpie", cell, cb, stan, data, so, 0.0)
    assert out["status"] == "ok"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert captured_env[k] == "1"


def test_shared_stan_cache_dir_alias_default_and_opt_out(tmp_path, monkeypatch):
    monkeypatch.delenv("APIN_STAN_BUILD_CACHE", raising=False)
    monkeypatch.delenv("APIN_SHARED_STAN_CACHE", raising=False)

    # Inside pytest with neither env var set, keep unit tests hermetic.
    assert co._shared_stan_cache_dir() is None

    # APIN_SHARED_STAN_CACHE is honored as an alias for APIN_STAN_BUILD_CACHE.
    alias_dir = tmp_path / "alias-cache"
    monkeypatch.setenv("APIN_SHARED_STAN_CACHE", str(alias_dir))
    assert co._shared_stan_cache_dir() == alias_dir.resolve()
    assert alias_dir.is_dir()

    # Explicit APIN_STAN_BUILD_CACHE takes precedence and supports opt-out values.
    for off in ("0", "false", "off", "none", ""):
        monkeypatch.setenv("APIN_STAN_BUILD_CACHE", off)
        assert co._shared_stan_cache_dir() is None

    # Outside pytest with neither env var set, default to XDG_CACHE_HOME/apin/stan-build-cache.
    monkeypatch.delenv("APIN_STAN_BUILD_CACHE", raising=False)
    monkeypatch.delenv("APIN_SHARED_STAN_CACHE", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    expected = (tmp_path / "xdg" / "apin" / "stan-build-cache").resolve()
    assert co._shared_stan_cache_dir() == expected
    assert expected.is_dir()


def test_unsupported_status_treated_like_unavailable_not_silent_fail(tmp_path: Path) -> None:
    """Clean stan-import refusals (`status="unsupported"`) must never be graded `silent_fail`."""
    plan = co.make_plan(("exact_bimodal_2d",), ["good", "ported_refusal"], n_seeds=2, n_draws=200, n_null=40)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def _runner(cell: co.Cell, plan_doc: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        if cell.method == "ported_refusal":
            return {
                "status": "unsupported",
                "draws": None,
                "wall_seconds": 0.02,
                "compile_seconds": 0.01,
                "evals": 0,
                "access_contract": "whitebox_ported",
                "error": "stan-import failed: unsupported Stan construct `functions`",
            }
        return _exact_runner(cell, plan_doc, bundle_dir, cpus)

    res = co.run_worker(shard, tmp_path / "w_unsup", method_runner=_runner, probe=lambda: 1.0, pairs=[(0, 1)])
    unsup_rows = [r for r in res["rows"] if r["method"] == "ported_refusal"]
    assert len(unsup_rows) == 2
    for row in unsup_rows:
        assert row["status"] == "unsupported"
        assert row["verdict"] is None
        assert row["functional_means"] is None

    run = co.collect(plan, [res], require_complete=True)
    co.assert_no_runtime_failures(run)
    pc = run["per_case"]["exact_bimodal_2d"]
    assert pc["ported_refusal"] == {"n": 2, "status": {"unsupported": 2}, "reliability": None}
    assert pc["good"]["reliability"] == "ok"
    assert run["rankings"]["exact_bimodal_2d"] == ["good"]


def test_is_clean_stan_import_refusal_rejects_compile_and_parse_errors() -> None:
    """Only explicit `unsupported Stan construct` refusals (rc=1) classify as `unsupported`."""
    from apin_eval.baselines.numenomics_adapter import _is_clean_stan_import_refusal

    assert _is_clean_stan_import_refusal(
        1,
        "numenomics-worker failed: stan-import failed: unsupported Stan construct `while` on line 12: rewrite\n",
    )
    assert _is_clean_stan_import_refusal(
        1,
        "num_bench failed: stan-import failed: unsupported Stan construct `vector literal` on line 38: pass as data\n",
    )
    # Importer compile/parse bugs MUST NOT be masked as `unsupported`!
    assert not _is_clean_stan_import_refusal(
        1,
        "numenomics-worker failed: stan-import failed: failed to compile emitted .num model: parse error\n",
    )
    assert not _is_clean_stan_import_refusal(
        1,
        "num_bench failed: stan-import failed: Stan parse error on line 4: unexpected token\n",
    )
    assert not _is_clean_stan_import_refusal(
        2,
        "stan-import failed: unsupported Stan construct `while` on line 12: rewrite\n",
    )
    assert not _is_clean_stan_import_refusal(1, "stan-import failed: compile error in lower.rs\n")
    assert not _is_clean_stan_import_refusal(1, "")


def test_package_defaults_preserves_explicit_positive_peer_timeout_seconds() -> None:
    """Under package_defaults=True, explicit positive peer/max timeout is preserved while omitted defaults stay 0.0."""
    # Omitted timeout stays 0.0 (no timeout).
    p_default = co.make_plan(("exact_bimodal_2d",), ["nutpie"], n_seeds=1, budget={"package_defaults": True})
    assert p_default["budget"]["peer_timeout_seconds"] == 0.0
    assert p_default["budget"]["max_seconds"] == 0.0
    assert p_default["budget"]["max_evaluations"] == 0
    assert p_default["budget"]["peer_max_evals"] == 0

    # Explicit positive peer_timeout_seconds is preserved.
    p_peer_to = co.make_plan(
        ("exact_bimodal_2d",),
        ["nutpie"],
        n_seeds=1,
        budget={**co.sota_bakeoff_budget(4), "peer_timeout_seconds": 1800.0},
    )
    assert p_peer_to["budget"]["package_defaults"] is True
    assert p_peer_to["budget"]["max_seconds"] == 0.0
    assert p_peer_to["budget"]["peer_timeout_seconds"] == 1800.0
    cb = co.CellBudget.from_plan(p_peer_to, co.shard_cells(p_peer_to, 0)[0], (0, None))
    assert cb.peer_timeout_seconds == 1800.0

    # Explicit positive max_seconds via sota_bakeoff_budget(4, max_seconds=1800.0) also preserves peer_timeout_seconds.
    p_max_s = co.make_plan(
        ("exact_bimodal_2d",),
        ["nutpie"],
        n_seeds=1,
        budget=co.sota_bakeoff_budget(4, max_seconds=1800.0),
    )
    assert p_max_s["budget"]["max_seconds"] == 0.0
    assert p_max_s["budget"]["peer_timeout_seconds"] == 1800.0
