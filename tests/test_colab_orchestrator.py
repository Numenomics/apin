"""Colab orchestrator: Latin-square plans, shards, CPU pairs, drift guard, run.json size, stop-by-name."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apin_eval import colab_orchestrator as co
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
    assert run["rankings"]["exact_bimodal_2d"] == ["good", "bad"]
    assert run["n_missing"] == 0 and len(co.dump_run(run)) < co.RUN_JSON_MAX_BYTES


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
