"""Canonical Frontier boards, continuous sealed evaluation, `apin bench|submit`, and verifier lanes."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from apin_eval.broker import broker_binary
from apin_eval.frontier_eval import FAILURE_FLOOR, _native_target_json, evaluate_frontier_submission
from apin_eval.panels import (
    FRONTIER_BOARD_SPECS,
    FRONTIER_CASE_IDS,
    OPEN_ENDED_FRONTIER_SUITES,
    build_canonical_frontier_panel,
    build_frontier_board_panel,
)
from harness import cli

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / "examples" / "starter_sampler.py"
RUST_STARTER = ROOT / "examples" / "starter_sampler.rs"
needs_rustc = pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc not installed")
EXPECTED_CASES = (
    "exact_bimodal_2d",
    "exact_multimodal_4d",
    "exact_student_t_4d",
    "exact_funnel_10d",
    "ill_cond_gaussian_100d",
    "student_t_mix_10d",
)


def test_frontier_board_specs_cover_six_geometries_and_the_crown() -> None:
    assert FRONTIER_CASE_IDS == EXPECTED_CASES
    assert len(OPEN_ENDED_FRONTIER_SUITES) == 7
    assert FRONTIER_BOARD_SPECS["frontier"].case_ids == EXPECTED_CASES
    assert FRONTIER_BOARD_SPECS["frontier"].label == "All six (Generalist)"
    singles = [s for s in FRONTIER_BOARD_SPECS.values() if s.suite != "frontier"]
    assert sorted(c for s in singles for c in s.case_ids) == sorted(EXPECTED_CASES)
    assert all(len(s.case_ids) == 1 for s in singles)


def test_canonical_frontier_panel_has_six_equal_weight_cases() -> None:
    panel = build_canonical_frontier_panel()
    assert tuple(c.case_id for c in panel) == EXPECTED_CASES
    assert all(math.isclose(c.case_spec.weight, 1.0 / 6.0) for c in panel)


@pytest.mark.parametrize("suite", sorted(OPEN_ENDED_FRONTIER_SUITES - {"frontier"}))
def test_single_geometry_board_returns_one_case(suite: str) -> None:
    panel = build_frontier_board_panel(suite)
    assert [c.case_id for c in panel] == list(FRONTIER_BOARD_SPECS[suite].case_ids)
    assert panel[0].case_spec.weight == 1.0


def test_unknown_board_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown Frontier board"):
        build_frontier_board_panel("frontier_nope")


@pytest.mark.parametrize("salted", [False, True])
def test_starter_sampler_scores_continuously_on_bimodal(salted: bool) -> None:
    res = evaluate_frontier_submission(
        STARTER, suite="frontier_bimodal_2d", salted=salted, salt="test-salt" if salted else None,
        n_replicates=1, strict_sandbox=False,
    )
    assert res["salted"] is salted
    assert math.isfinite(res["open_score"]) and res["open_score"] > -8.0
    assert res["primary_score"] == res["open_score"]
    assert 0.0 <= res["s_standard"] <= 1.0
    assert res["n_ok_runs"] == 1
    (case,) = res["cases"]
    assert case["case_id"] == "exact_bimodal_2d"
    assert isinstance(case["diagnosis"], str) and case["diagnosis"]
    assert case["wall_s"] is not None and case["wall_s"] < 15.0


def test_salt_changes_the_targets_the_submission_sees(tmp_path: Path) -> None:
    # A submission that ignores the oracle and returns fixed draws scores differently once
    # the secret affine reparameterization changes; a crash is diagnosed, not raised.
    fixed = tmp_path / "fixed.py"
    fixed.write_text("import numpy as np\ndef approximate(oracle, budget, rng):\n    return np.zeros((200, oracle.dim)), None\n")
    crash = tmp_path / "crash.py"
    crash.write_text("def approximate(oracle, budget, rng):\n    raise ValueError('boom')\n")
    kw = {"suite": "frontier_bimodal_2d", "n_replicates": 1, "strict_sandbox": False}
    a = evaluate_frontier_submission(fixed, salted=True, salt="a", **kw)["cases"][0]["mean_err"]
    b = evaluate_frontier_submission(fixed, salted=True, salt="b", **kw)["cases"][0]["mean_err"]
    assert a != b
    res = evaluate_frontier_submission(crash, salted=False, **kw)
    assert res["n_ok_runs"] == 0
    assert res["open_score"] == -8.0
    assert res["cases"][0]["diagnosis"].startswith("crash")


def test_cli_bench_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["bench", str(STARTER), "--board", "frontier_bimodal_2d", "--reps", "1", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["suite"] == "frontier_bimodal_2d" and math.isfinite(out["open_score"])


def test_cli_submit_dry_run_fills_contract(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(
        [
            "submit", str(STARTER), "--board", "frontier_bimodal_2d", "--name", "starter_test",
            "--summary", "Starter test", "--reps", "1", "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["arena"] == "posterior" and payload["hardware_profile"] == "cpu-1"
    assert payload["suite"] == "frontier_bimodal_2d" and payload["method_family"] == "starter_test"
    assert payload["source"] == STARTER.read_text(encoding="utf-8")
    assert math.isfinite(payload["claimed_primary_score"])
    assert payload["claimed_metrics"]["cases"][0]["case_id"] == "exact_bimodal_2d"


def test_verify_worker_supports_all_frontier_lanes_and_stan_core() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import colab_verify_worker as worker
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    for suite in OPEN_ENDED_FRONTIER_SUITES:
        assert ("posterior", "cpu-1", suite) in worker.SUPPORTED_LANES
    assert ("posterior", "cpu-1", "stan_core") in worker.SUPPORTED_LANES
    assert ("posterior", "cpu-N", "stan_core") in worker.SUPPORTED_LANES
    lanes = worker.lanes_for("cpu-1", "all")
    assert lanes[-1] == ("posterior", "cpu-1", "stan_core") and len(lanes) == 8
    assert worker.lanes_for("cpu-N", "all") == [("posterior", "cpu-N", "stan_core")]


@pytest.mark.parametrize("case_id", EXPECTED_CASES)
def test_rust_broker_targets_match_python_affine_oracle(case_id: str, tmp_path: Path) -> None:
    # `apin-broker eval --synthetic <case> --affine-json` must reproduce AffineTransformedOracle.
    from harness.model_bench import AffineTransformedOracle, UnconstrainedAffineTransform

    (case,) = [c for c in build_canonical_frontier_panel() if c.case_id == case_id]
    dim = case.target.dim
    tr = UnconstrainedAffineTransform.from_seed(dim, 20261209)
    oracle = AffineTransformedOracle(case.target, tr)
    rng = np.random.default_rng(7)
    z = tr.u_to_z(1.5 * rng.standard_normal((32, dim)))
    affine = tmp_path / "affine.json"
    affine.write_text(json.dumps({"A": tr.A.tolist(), "b": tr.b.tolist(), "log_abs_det_A": float(tr.log_abs_det_A)}))
    points = tmp_path / "points.bin"
    points.write_bytes(z.astype("<f8").tobytes())
    cmd = [str(broker_binary()), "eval", "--synthetic", case_id, "--affine-json", str(affine), "--points", str(points)]
    params = _native_target_json(case)
    if params is not None:
        (tmp_path / "target.json").write_text(json.dumps(params))
        cmd += ["--target-json", str(tmp_path / "target.json")]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    lp_rs, g_rs = np.array(out["lp"]), np.array(out["grad"]).reshape(-1, dim)
    lp_py, g_py = zip(*(oracle.log_density_gradient(zi) for zi in z))

    def rel_err(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))

    assert out["dim"] == dim
    assert rel_err(lp_rs, np.array(lp_py)) < 1e-10
    assert rel_err(g_rs, np.array(g_py)) < 1e-10


@needs_rustc
@pytest.mark.parametrize("salted", [False, True])
def test_rust_starter_scores_continuously_on_bimodal(salted: bool) -> None:
    res = evaluate_frontier_submission(
        RUST_STARTER, suite="frontier_bimodal_2d", salted=salted, salt="test-salt" if salted else None,
        n_replicates=1, strict_sandbox=False,
    )
    assert res["language"] == "rust" and res["salted"] is salted
    assert res["n_ok_runs"] == 1
    assert math.isfinite(res["open_score"]) and res["open_score"] > -8.0
    (case,) = res["cases"]
    assert case["case_id"] == "exact_bimodal_2d"
    assert case["mean_err"] is not None and case["mean_err"] < 0.5
    assert case["wall_s"] is not None and case["wall_s"] < 5.0


@needs_rustc
def test_rust_compile_error_scores_the_floor_without_raising(tmp_path: Path) -> None:
    bad = tmp_path / "bad.rs"
    bad.write_text('fn main() { let x: i32 = "not a number"; }\n')
    res = evaluate_frontier_submission(bad, suite="frontier_bimodal_2d", n_replicates=1, strict_sandbox=False)
    assert res["language"] == "rust"
    assert res["open_score"] == -8.0 and res["s_standard"] == 0.0 and res["n_ok_runs"] == 0
    assert res["cases"][0]["diagnosis"].startswith("compile_error: error")


@needs_rustc
def test_cli_bench_and_submit_rust(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["bench", str(RUST_STARTER), "--board", "frontier_bimodal_2d", "--reps", "1", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["language"] == "rust" and math.isfinite(out["open_score"])
    rc = cli.main(
        [
            "submit", str(RUST_STARTER), "--board", "frontier_bimodal_2d", "--name", "rust_smoke",
            "--summary", "Rust starter", "--reps", "1", "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["language"] == "rust"
    assert payload["source"] == RUST_STARTER.read_text(encoding="utf-8")
    assert math.isfinite(payload["claimed_primary_score"])


@needs_rustc
def test_rustc_compile_blocks_env_and_filesystem_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN", "apfw_secret_canary_999")
    monkeypatch.setenv("APIN_SEALED_HOLDOUT_SALT", "salt_secret_canary_999")

    env_probe = b'fn main() { compile_error!(env!("APIN_FLYWHEEL_TOKEN")); }\n'
    res_env = evaluate_frontier_submission(
        env_probe, suite="frontier_bimodal_2d", language="rust", n_replicates=1, timeout_s=5.0, strict_sandbox=True
    )
    assert res_env["open_score"] == FAILURE_FLOOR
    assert "apfw_secret_canary_999" not in res_env["cases"][0]["diagnosis"]

    fs_probe = b'fn main() { compile_error!(include_str!("/etc/passwd")); }\n'
    res_fs = evaluate_frontier_submission(
        fs_probe, suite="frontier_bimodal_2d", language="rust", n_replicates=1, timeout_s=5.0, strict_sandbox=True
    )
    assert res_fs["open_score"] == FAILURE_FLOOR
    assert "root:" not in res_fs["cases"][0]["diagnosis"]


def test_python_worker_cannot_kill_parent_under_strict_sandbox() -> None:
    kill_parent = (
        b"import os, signal\n"
        b"def approximate(oracle, budget, rng):\n"
        b"    assert os.getpid() == 1 and os.getppid() == 0, f'not isolated: pid={os.getpid()} ppid={os.getppid()}'\n"
        b"    os.kill(os.getppid(), signal.SIGKILL)\n"
        b"    return rng.normal(size=(10, oracle.dim)), None\n"
    )
    res = evaluate_frontier_submission(
        kill_parent, suite="frontier_bimodal_2d", language="python", n_replicates=1, timeout_s=5.0, strict_sandbox=True
    )
    # Parent survived; worker ran as PID 1 (ppid=0) in its private PID namespace, where
    # kill(0, SIGKILL) is either blocked by seccomp or ignored by PID 1 without touching parent.
    assert math.isfinite(res["open_score"])
    assert "not isolated" not in res["cases"][0]["diagnosis"]
