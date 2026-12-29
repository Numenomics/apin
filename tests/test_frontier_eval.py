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
    FRONTIER_SEALED_HOLDOUT_CASE_IDS,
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
    "student_t_mix_10d",
    "ill_cond_gaussian_100d",
    "friends_few_group_j4",
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_gp_lengthscale_funnel",
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
    "pdb_eight_schools_centered",
    "pdb_eight_schools_noncentered",
    "pdb_gp_regr",
    "pdb_garch11",
    "pdb_low_dim_gauss_mix",
    "pdb_blr",
)
EXPECTED_SEALED = (
    "val_rotated_multidriver_funnel_16d",
    "val_twisted_banana_12d",
    "val_logistic_tail_bimodal_8d",
    "holdout_crossed_hierarchy_20d",
    "holdout_skew_anisotropic_64d",
    "holdout_laplace_multimodal_10d",
    "pdb_lotka_volterra",
    "pdb_arma11",
)


def test_frontier_board_specs_cover_public_targets_and_combined_board() -> None:
    assert FRONTIER_SEALED_HOLDOUT_CASE_IDS == EXPECTED_SEALED
    assert FRONTIER_CASE_IDS == EXPECTED_CASES
    assert len(OPEN_ENDED_FRONTIER_SUITES) == 20
    assert FRONTIER_BOARD_SPECS["frontier"].case_ids == EXPECTED_CASES
    assert FRONTIER_BOARD_SPECS["frontier"].label == "General Posterior Approximation"
    singles = [s for s in FRONTIER_BOARD_SPECS.values() if s.suite != "frontier"]
    assert sorted(c for s in singles for c in s.case_ids) == sorted(EXPECTED_CASES)
    assert all(len(s.case_ids) == 1 for s in singles)


def test_canonical_frontier_panel_has_nineteen_equal_weight_cases() -> None:
    panel = build_canonical_frontier_panel()
    assert tuple(c.case_id for c in panel) == EXPECTED_CASES
    assert all(math.isclose(c.case_spec.weight, 1.0 / 19.0) for c in panel)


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


def test_verify_worker_supports_only_frontier_lanes() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import colab_verify_worker as worker
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    for suite in OPEN_ENDED_FRONTIER_SUITES:
        assert ("posterior", "cpu-1", suite) in worker.SUPPORTED_LANES
    assert ("posterior", "cpu-1", "frontier_v08_fast") in worker.SUPPORTED_LANES
    assert ("posterior", "cpu-N", "frontier_v08") in worker.SUPPORTED_LANES
    lanes_cpu1 = worker.lanes_for("cpu-1", "all")
    lanes_cpun = worker.lanes_for("cpu-N", "all")
    assert set(lanes_cpu1) | set(lanes_cpun) == worker.SUPPORTED_LANES
    assert len(lanes_cpu1) == 21
    assert lanes_cpun == [("posterior", "cpu-N", "frontier_v08")]
    assert worker.lanes_for("gpu-T4", "all") == []


@pytest.mark.parametrize("case_id", [c for c in EXPECTED_CASES + EXPECTED_SEALED if not c.startswith("pdb_")])
def test_rust_broker_targets_match_python_affine_oracle(case_id: str, tmp_path: Path) -> None:
    # `apin-broker eval --synthetic <case> --affine-json` must reproduce AffineTransformedOracle.
    from apin_eval.panels import _build_frontier_case
    from harness.model_bench import AffineTransformedOracle, UnconstrainedAffineTransform

    case = _build_frontier_case(case_id, 3200)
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


def test_sealed_frontier_weights_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval.panels import _reference_seed, _sample_exact_reference

    panel = build_frontier_board_panel("frontier", salted=True)
    assert tuple(c.case_id for c in panel) == EXPECTED_CASES + EXPECTED_SEALED
    assert all(c.case_spec.weight == 1 / 27 for c in panel)
    seen = []

    def run(case, transform, seed, tmp):
        seen.append(case.case_id)
        if case.case_id == EXPECTED_SEALED[0]:
            rng = np.random.default_rng(_reference_seed(case.case_id, 3200))
            a, _ = _sample_exact_reference(case.target, rng)
            x = a[:2048]
        elif case.case_id in EXPECTED_SEALED:
            return ("crash", 0.1, None, None, case.case_id)
        elif case.case_id == "friends_few_group_j4":
            x = case.target.sample_exact(np.random.default_rng(seed), 2000)
        else:
            x = np.random.default_rng(seed).standard_normal((100, len(case.case_spec.coord_refs)))
        return ("ok", 0.1, x, None, None)

    monkeypatch.setattr("apin_eval.frontier_eval._broker_runner", lambda *a, **k: run)
    res = evaluate_frontier_submission(b"", salted=True, salt="test", n_replicates=1, strict_sandbox=False)
    assert seen == list(EXPECTED_CASES + EXPECTED_SEALED)
    assert [c["case_id"] for c in res["cases"]] == list(EXPECTED_CASES)
    assert all(cid not in json.dumps(res) for cid in EXPECTED_SEALED)
    oe = res["open_ended"]
    assert res["n_cases"] == 27
    assert oe["holdout_open_score"] > FAILURE_FLOOR
    assert oe["holdout_s_standard"] == pytest.approx(1 / 8, abs=1e-6)
    assert oe["public_s_standard"] > 0
    assert res["primary_score"] == res["open_score"]
    for metric in ("open_score", "s_standard"):
        assert res[metric] == pytest.approx((19 * oe["public_" + metric] + 8 * oe["holdout_" + metric]) / 27, abs=1e-6)


@pytest.mark.parametrize("case_id", EXPECTED_CASES[6:] + EXPECTED_SEALED)
def test_reference_pool_standard(case_id: str) -> None:
    from apin_eval.contracts import DEFAULT_RUNGS, RunSubmission
    from apin_eval.frontier_eval import FRONTIER_BUDGETS
    from apin_eval.friends_targets import load_friends_reference_pool
    from apin_eval.panels import _build_frontier_case, _reference_seed, _sample_exact_reference
    from apin_eval.scorer import evaluate_run

    case = _build_frontier_case(case_id, 3200)
    if case_id.startswith("pdb_"):
        sub = np.vstack(case.target.halves(0)[0])
        exact_self = False
    elif hasattr(case.target, "sample_exact"):
        rng = np.random.default_rng(_reference_seed(case_id, 3200))
        a, _ = _sample_exact_reference(case.target, rng)
        sub = a[:2048]
        exact_self = False
    else:
        pool = load_friends_reference_pool(case_id)
        if pool.get("summary") is not None:
            ch = pool["chains"]
            sub = ch.reshape(-1, ch.shape[-1])
            exact_self = False
        else:
            a = pool["pool_a"]
            sub = a[:600]
            exact_self = len(a) <= 600
    ev = evaluate_run(case.case_spec, RunSubmission(case_id, "ref", 0, 0.1, draws=sub), FRONTIER_BUDGETS, DEFAULT_RUNGS)
    f = ev.functionals
    assert f is not None
    assert ev.passes["b_high", "Standard"], (f.max_mean_err, f.max_spread_err, f.max_tail_err, f.max_cov_err, ev.mmd)
    if exact_self:
        assert ev.passes["b_high", "Precision"]


def test_frontier_reference_resolution_and_fixed_panel_mcse_floor() -> None:
    from apin_eval.contracts import DEFAULT_RUNGS
    from apin_eval.scorer import check_case_rung_eligibility

    std = next(r for r in DEFAULT_RUNGS if r.name == "Standard")
    panel = build_frontier_board_panel("frontier", salted=True)
    for case in panel:
        spec = case.case_spec
        excl = check_case_rung_eligibility(spec, std)
        # The shipped high-dimensional predictive pools have finite yet
        # insufficient MCSE for an unrestricted Standard resolution claim.
        if case.case_id in {"friends_breast_cancer_bnn", "friends_digits_bnn"}:
            assert excl is not None and excl.details["spread_mcse"] > std.max_spread_err / 4
        else:
            assert excl is None, f"{case.case_id} failed Standard resolution: {excl.reason}"
        ratios = [
            max((cr.mean_mcse for cr in spec.coord_refs), default=0.0) / std.max_mean_err,
            max((cr.spread_mcse for cr in spec.coord_refs), default=0.0) / std.max_spread_err,
            max((cr.tail_mcse for cr in spec.coord_refs), default=0.0) / std.max_tail_err,
            max((q.mcse for q in spec.queries), default=0.0) / std.max_query_err,
        ]
        if spec.ref_corr is not None and std.max_cov_err is not None:
            ratios.append(spec.corr_mcse / std.max_cov_err)
        r_max = max(ratios)
        assert math.isfinite(r_max) and (r_max <= 0.25) == (excl is None)


def test_frontier_summary_reports_uncertainty_and_mcse_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval.frontier_eval import format_frontier_result

    panel = build_frontier_board_panel("frontier_few_group_6d")
    case = panel[0]
    rng = np.random.default_rng(12345)
    good_draws = case.target.sample_exact(rng, 2000)
    bad_draws = rng.standard_normal((200, case.target.dim)) * 5.0
    outcomes = [("ok", 0.1, good_draws, None, None), ("ok", 0.2, bad_draws, None, None)]
    calls = {"i": 0}

    def run(_case, _transform, _seed, _tmp):
        out = outcomes[calls["i"] % len(outcomes)]
        calls["i"] += 1
        return out

    monkeypatch.setattr("apin_eval.frontier_eval._broker_runner", lambda *a, **k: run)
    res1 = evaluate_frontier_submission(b"", suite="frontier_few_group_6d", n_replicates=1, strict_sandbox=False)
    assert res1["open_score_se"] is None
    assert res1["open_ended"]["open_score_se"] is None
    c1 = res1["cases"][0]
    assert c1["open_score_se"] is None
    assert len(c1["rep_scores"]) == 1
    assert c1["ref_mcse_ratio"] > 0.0 and c1["ref_mcse_ratio"] <= 0.25
    assert c1["accuracy_cap"] is not None and c1["accuracy_cap"] > 0.3

    calls["i"] = 0
    res2 = evaluate_frontier_submission(b"", suite="frontier_few_group_6d", n_replicates=2, strict_sandbox=False)
    assert res2["open_score_se"] is not None and res2["open_score_se"] > 0.0
    assert res2["open_ended"]["open_score_se"] == res2["open_score_se"]
    c2 = res2["cases"][0]
    assert len(c2["rep_scores"]) == 2
    assert c2["open_score_se"] == res2["open_score_se"]
    assert isinstance(c2["mcse_floor_hit"], bool)
    rendered = format_frontier_result(res2)
    assert "±" in rendered


def test_verify_split_half_agreement_detects_scale_mismatch() -> None:
    from apin_eval.friends_targets import verify_split_half_agreement

    rng = np.random.default_rng(99)
    ch_ok = rng.standard_normal((8, 512, 4))
    a_ok, b_ok = ch_ok[:4].reshape(-1, 4), ch_ok[4:].reshape(-1, 4)
    assert verify_split_half_agreement(a_ok, b_ok, chains=ch_ok)["agreed"] is True

    ch_bad = ch_ok.copy()
    ch_bad[4:, :, 0] *= 1.5  # same mean (0), different SD
    a_bad, b_bad = ch_bad[:4].reshape(-1, 4), ch_bad[4:].reshape(-1, 4)
    chk = verify_split_half_agreement(a_bad, b_bad, chains=ch_bad)
    assert chk["agreed"] is False and chk["max_log_sd_z"] > 5.0


def test_bnn_broker_scores_predictive_probabilities(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from apin_eval.frontier_eval import _broker_runner
    from harness.model_bench import UnconstrainedAffineTransform

    (case,) = build_frontier_board_panel("frontier_bnn_moons_28d")
    transform = UnconstrainedAffineTransform.from_seed(28, 17)
    z = np.random.default_rng(42).standard_normal((32, 28))
    weights = np.arange(32, dtype=float)
    response = SimpleNamespace(status="ok", draws=z, log_weights=weights, wall_seconds=0.1, error=None, oracle_counts={})
    monkeypatch.setattr("apin_eval.broker.run_python_submission_via_broker", lambda *a, **k: response)
    run = _broker_runner(STARTER, lang="python", timeout_s=1, strict_sandbox=False)
    status, _, draws, log_w, _ = run(case, transform, 42, tmp_path)
    assert status == "ok" and log_w is weights and draws.shape == (32, 40)
    np.testing.assert_allclose(draws, case.target.forward_predictive(transform.z_to_u(z)))

def test_salted_panel_scores_affine_draws_in_reference_space(monkeypatch):
    from types import SimpleNamespace
    from apin_eval import frontier_eval
    from apin_eval.friends_targets import FRIENDS_BNN_CASE_IDS, load_friends_reference_pool

    from apin_eval.posteriordb_targets import PosteriorDBTarget

    panel = build_frontier_board_panel("frontier", salted=True)
    by_id = {c.case_id: c for c in panel}
    expected = {}

    def model(target):
        bs = SimpleNamespace(
            param_unc_num=lambda: target.dim,
            param_names=lambda **kw: target.param_names,
            param_constrain=lambda x, **kw: np.exp(x),
        )
        return SimpleNamespace(library=target.case_id + ".so", data_path=target.case_id + ".json", bs=bs)

    monkeypatch.setattr(PosteriorDBTarget, "stan", property(model))

    def broker(*args, synthetic=None, affine_json, **kwargs):
        cid = synthetic or Path(kwargs["so_path"]).stem
        case = by_id[cid]
        if case.is_stan:
            assert synthetic is None and kwargs["data_path"] == cid + ".json"
        affine = json.loads(affine_json.read_text())
        z = np.random.default_rng(42).standard_normal((64, case.target.dim))
        u = z @ np.asarray(affine["A"]).T + affine["b"]
        assert not np.allclose(z, u)
        if cid in FRIENDS_BNN_CASE_IDS:
            pool = load_friends_reference_pool(cid)
            expected[cid] = case.target.forward_predictive(u)
            assert pool["pool_a"].shape[1] == pool["pool_b"].shape[1] == expected[cid].shape[1] == 40
            assert case.case_spec.ref_halves is not None
        elif case.is_stan:
            expected[cid] = np.exp(u)
        else:
            expected[cid] = u
        return SimpleNamespace(status="ok", draws=z, log_weights=None, wall_seconds=.1, error=None, oracle_counts={})

    original = frontier_eval.score_benchmark

    def check(cases, submissions, **kwargs):
        assert len(expected) == len(submissions) == 27
        for row in submissions:
            np.testing.assert_allclose(row.draws, expected[row.case_id], atol=1e-12)
        return original(cases, submissions, **kwargs)

    monkeypatch.setattr("apin_eval.broker.run_python_submission_via_broker", broker)
    monkeypatch.setattr(frontier_eval, "score_benchmark", check)
    result = evaluate_frontier_submission(b"", salted=True, salt="shared-test-key", n_replicates=1)
    assert result["n_ok_runs"] == 27
    assert len(result["cases"]) == 19
    for case in result["cases"]:
        if case["case_id"] not in {"friends_breast_cancer_bnn", "friends_digits_bnn"}:
            continue
        assert case["ref_mcse_ratio"] > .25
        assert FAILURE_FLOOR < case["open_score"] <= case["accuracy_cap"] + 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("source", [STARTER, RUST_STARTER])
def test_salted_posteriordb_broker(source):
    result = evaluate_frontier_submission(
        source, suite="frontier_pdb_eight_schools_noncentered", salted=True, salt="pdb-test",
        n_replicates=1, strict_sandbox=True,
    )
    assert result["n_ok_runs"] == 1, result["cases"]
    assert result["cases"][0]["case_id"] == "pdb_eight_schools_noncentered"
    assert result["open_score"] > FAILURE_FLOOR


def test_resolve_bench_salt_modes() -> None:
    from apin_eval.frontier_eval import resolve_bench_salt

    salted, key, label = resolve_bench_salt("public")
    assert (salted, key, label) == (False, None, "public")

    s1, k1, l1 = resolve_bench_salt("random")
    s2, k2, l2 = resolve_bench_salt("random")
    assert s1 and s2
    assert k1 is not None and k2 is not None and k1 == l1 and k2 == l2
    assert len(bytes.fromhex(k1)) == 32
    assert k1 != k2

    sh, kh, lh = resolve_bench_salt("DeAdBeEf0123")
    assert sh is True and kh == "deadbeef0123" and lh == "deadbeef0123"

    with pytest.raises(ValueError, match="invalid --salt"):
        resolve_bench_salt("not-hex!!")
    with pytest.raises(ValueError, match="non-empty"):
        resolve_bench_salt("   ")


def test_compare_frontier_paired_se_gate_standard_and_crash_guards() -> None:
    from apin_eval.frontier_eval import compare_frontier_paired, format_paired_comparison

    def make_res(
        lang: str,
        rep_scores: list[float],
        n_crashes: int = 0,
        *,
        s_standard: float = 1.0,
        reliability: str = "ok",
    ) -> dict:
        return {
            "suite": "frontier_bimodal_2d",
            "language": lang,
            "salted": True,
            "n_replicates": len(rep_scores),
            "open_score": sum(rep_scores) / len(rep_scores),
            "n_crashes": n_crashes,
            "reliability": reliability,
            "cases": [
                {
                    "case_id": "exact_bimodal_2d",
                    "open_score": sum(rep_scores) / len(rep_scores),
                    "rep_scores": rep_scores,
                    "s_standard": s_standard,
                    "n_crashes": n_crashes,
                    "diagnosis": "ok" if n_crashes == 0 else "crash: boom",
                }
            ],
        }

    # Positive mean_delta strictly exceeding 1 paired SE (even if < 2 SE) promotes locally.
    cand = make_res("rust", [0.22, 0.14, 0.18])
    inc = make_res("python", [0.10, 0.12, 0.10])
    paired = compare_frontier_paired(cand, inc, salt_label="abcd1234", panel_seed=3200)
    assert paired["mean_delta"] == pytest.approx(0.073333, abs=1e-5)
    assert paired["paired_se"] is not None and paired["mean_delta"] > paired["paired_se"]
    assert paired["promoted"] is True
    assert paired["screening_promoted"] is True
    assert paired["official_confirmation_required"] is True
    assert paired["cand_language"] == "rust" and paired["inc_language"] == "python"
    rendered = format_paired_comparison(paired)
    assert "PROMOTED" in rendered and "exact_bimodal_2d" in rendered

    # Noisy tiny positive mean_delta <= paired_se does NOT promote.
    noisy = compare_frontier_paired(
        make_res("rust", [0.10, 0.00, 0.02]),
        make_res("python", [0.00, 0.06, 0.04]),
        salt_label="abcd1234",
        panel_seed=3200,
    )
    assert noisy["mean_delta"] > 0.0
    assert noisy["paired_se"] is not None and noisy["mean_delta"] <= noisy["paired_se"]
    assert noisy["promoted"] is False

    # Any Standard-tier regression blocks promotion even when mean_delta > paired_se.
    std_reg = compare_frontier_paired(
        make_res("rust", [0.5, 0.52, 0.51], s_standard=0.8),
        make_res("rust", [0.1, 0.11, 0.09], s_standard=1.0),
    )
    assert std_reg["mean_delta"] > (std_reg["paired_se"] or 0.0)
    assert std_reg["n_standard_regressions"] == 1
    assert std_reg["promoted"] is False

    # Unreliable (silent_fail / flagged) candidate is blocked from official promotion.
    for bad_rel in ("silent_fail", "flagged"):
        bad = compare_frontier_paired(
            make_res("rust", [0.5, 0.52, 0.51], reliability=bad_rel),
            make_res("rust", [0.1, 0.11, 0.09], reliability="ok"),
        )
        assert bad["cand_official_record_eligible"] is False
        assert bad["promoted"] is False

    # New crash blocks promotion even when mean_delta > paired_se.
    paired_crash = compare_frontier_paired(make_res("rust", [0.5, 0.5], n_crashes=1), make_res("rust", [0.1, 0.1], n_crashes=0))
    assert paired_crash["mean_delta"] > 0.0
    assert paired_crash["promoted"] is False
    assert paired_crash["n_crash_regressions"] == 1
    assert "NOT PROMOTED" in format_paired_comparison(paired_crash)

    # Negative mean_delta does not promote.
    paired_neg = compare_frontier_paired(make_res("python", [0.1, 0.2]), make_res("python", [0.3, 0.2]))
    assert paired_neg["mean_delta"] < 0.0
    assert paired_neg["promoted"] is False


def test_cli_bench_vs_incumbent_shares_fresh_salt_for_py_and_rs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from apin_eval import frontier_eval

    cand_rs = tmp_path / "cand.rs"
    cand_rs.write_text("fn main() {}\n")
    inc_py = tmp_path / "inc.py"
    inc_py.write_text("def approximate(oracle, budget, rng): pass\n")

    seen: list[dict] = []

    def fake_eval(path, **kw):
        seen.append({"path": Path(path), "kw": dict(kw)})
        score = 0.55 if Path(path).suffix == ".rs" else 0.40
        return {
            "suite": kw["suite"],
            "label": "Bimodal 2D",
            "language": "rust" if Path(path).suffix == ".rs" else "python",
            "salted": kw["salted"],
            "n_replicates": kw["n_replicates"],
            "open_score": score,
            "primary_score": score,
            "s_exploratory": 1.0,
            "s_standard": 1.0,
            "s_precision": 0.5,
            "wall_s_median": 0.2,
            "n_ok_runs": kw["n_replicates"],
            "n_crashes": 0,
            "cases": [
                {
                    "case_id": "exact_bimodal_2d",
                    "open_score": score,
                    "rep_scores": [score] * kw["n_replicates"],
                    "n_crashes": 0,
                    "s_standard": 1.0,
                    "wall_s": 0.2,
                    "mean_err": 0.05,
                    "spread_err": 0.05,
                    "tail_err": 0.05,
                    "diagnosis": "ok",
                }
            ],
        }

    monkeypatch.setattr(frontier_eval, "evaluate_frontier_submission", fake_eval)
    rc = cli.main(
        [
            "bench",
            str(cand_rs),
            "--vs-incumbent",
            str(inc_py),
            "--board",
            "frontier_bimodal_2d",
            "--salt",
            "random",
            "--reps",
            "2",
            "--seed",
            "777",
            "--json",
        ]
    )
    assert rc == 0
    assert len(seen) == 2
    assert seen[0]["path"] == cand_rs and seen[1]["path"] == inc_py
    # Both share the exact same freshly generated 32-byte salt, board, reps, and seed,
    # and local bench explicitly disables sealed holdouts even when salted=True.
    assert seen[0]["kw"]["salted"] is True and seen[1]["kw"]["salted"] is True
    assert seen[0]["kw"]["include_holdout"] is False and seen[1]["kw"]["include_holdout"] is False
    assert seen[0]["kw"]["salt"] == seen[1]["kw"]["salt"]
    assert len(bytes.fromhex(seen[0]["kw"]["salt"])) == 32
    assert seen[0]["kw"]["suite"] == seen[1]["kw"]["suite"] == "frontier_bimodal_2d"
    assert seen[0]["kw"]["n_replicates"] == seen[1]["kw"]["n_replicates"] == 2
    assert seen[0]["kw"]["panel_seed"] == seen[1]["kw"]["panel_seed"] == 777

    out = json.loads(capsys.readouterr().out)
    pc = out["paired_comparison"]
    assert pc["salt"] == seen[0]["kw"]["salt"]
    assert pc["mean_delta"] == pytest.approx(0.15)
    assert pc["promoted"] is True

    # Invalid combining of --vs and --vs-incumbent fails fast.
    assert cli.main(["bench", str(inc_py), "--vs", "nutpie", "--vs-incumbent", str(cand_rs)]) == 2
