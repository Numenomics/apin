"""Tests for research flywheel enhancements: negative memory, doctor CLI, cross-lane
composition, adversarial red-team controls, and procedural high-D holdout targets."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import autoresearch, cli, compose, flywheel, holdout_targets, logdensity, negative_memory, v2_lanes

ROOT = Path(__file__).resolve().parent.parent


def test_repo_integrity_script_passes():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_repo_integrity.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"


def test_apin_doctor_cli_json_and_invalid_prebuilt_dir(capsys, monkeypatch, tmp_path):
    rc = cli.main(["doctor", "--offline", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    names = {c["name"] for c in out["checks"]}
    assert {"python_numerics", "model_manifest", "worker_sandbox"} <= names

    # Invalid APIN_PREBUILT_DIR (missing dir OR valid manifest with 0 models & missing runtime) must fail (S9)
    monkeypatch.setenv("APIN_PREBUILT_DIR", str(tmp_path / "does_not_exist"))
    rc_bad = cli.main(["doctor", "--offline", "--json"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ok"] is False
    bs = next(c for c in out_bad["checks"] if c["name"] == "bridgestan_runtime")
    assert bs["status"] == "fail"

    empty_pb = tmp_path / "empty_prebuilt"
    empty_pb.mkdir()
    (empty_pb / "manifest.json").write_text(
        json.dumps({
            "schema": 1,
            "bridgestan": {"package": "2.9.0", "tree": {}},
            "runtime": {"libtbb.so.2": "0" * 64},
            "models": {},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APIN_PREBUILT_DIR", str(empty_pb))
    rc_empty = cli.main(["doctor", "--offline", "--json"])
    assert rc_empty == 1
    out_empty = json.loads(capsys.readouterr().out)
    assert out_empty["ok"] is False
    bs_empty = next(c for c in out_empty["checks"] if c["name"] == "bridgestan_runtime")
    assert bs_empty["status"] == "fail"


def test_negative_memory_local_filtering_and_brief_sanitization(tmp_path, capsys, monkeypatch):
    # All 5 lanes should have a curated NEGATIVE_MEMORY.md baseline
    for lane in ("O", "C1", "C2", "C3", "S"):
        note = negative_memory.local_negative_memory_notes(lane)
        assert note is not None and len(note) > 80, f"missing NEGATIVE_MEMORY.md for lane {lane}"

    # Local ledger extraction: discard_invalid without outcome, floor_violation, kernel_failed (S8)
    fake_root = tmp_path / "repo"
    run_dir = fake_root / "autoresearch" / "lanes" / "C2" / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "ledger.jsonl").write_text(
        "\n".join([
            json.dumps({"trial_id": "T0001", "decision": "keep", "outcome": "passed", "speedup": 1.3}),
            json.dumps({"trial_id": "T0002", "decision": "discard_invalid", "outcome": "invalid", "sbc_passed": False, "title": "NaN crash", "reason": "NaN"}),
            json.dumps({"trial_id": "T0003", "decision": "discard_no_gain", "outcome": "floor_violation", "title": "Collapsed"}),
            json.dumps({"trial_id": "T0004", "decision": "discard_gate", "outcome": "kernel_failed", "title": "ULA", "tripped_models": ["banana"]}),
            json.dumps({"trial_id": "T0005", "decision": "discard_gate", "outcome": "failed_bias", "sbc_passed": False, "title": "Bias"}),
        ]) + "\n",
        encoding="utf-8",
    )

    all_local = negative_memory.collect_negative_memory(lane="C2", include_remote=False, root=fake_root)
    modes = {e["node_id"]: e["failure_mode"] for e in all_local["entries"]}
    assert modes == {
        "C2:r1:T0002": "discarded",
        "C2:r1:T0003": "class_floor_broken",
        "C2:r1:T0004": "invariance_failed",
        "C2:r1:T0005": "real_gate_failed",
    }

    # Filter before limit must find the matching entry even with limit=1 (S8)
    filtered = negative_memory.collect_negative_memory(
        lane="C2", failure_mode="invariance_failed", limit=1, include_remote=False, root=fake_root
    )
    assert len(filtered["entries"]) == 1 and filtered["entries"][0]["node_id"] == "C2:r1:T0004"

    out_jsonl = tmp_path / "neg.jsonl"
    negative_memory.write_jsonl(filtered, out_jsonl)
    lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1 and lines[0]["node_id"] == "C2:r1:T0004"

    # build_research_brief with live negative memory must not raise NameError (S1)
    monkeypatch.setattr(flywheel, "get_frontier", lambda **kw: {"frontier": {}})
    monkeypatch.setattr(flywheel, "get_claims", lambda **kw: {"claims": []})
    monkeypatch.setattr(flywheel, "get_nodes", lambda **kw: {"nodes": []})
    monkeypatch.setattr(flywheel, "list_notes", lambda **kw: {"notes": []})
    monkeypatch.setattr(
        flywheel,
        "get_negative_memory",
        lambda **kw: {
            "summary_by_mode": {"invariance_failed": 1},
            "entries": [{
                "lane": "C2",
                "node_id": "C2:r1:bad_trial",
                "failure_mode": "invariance_failed",
                "tripped_models": ["banana"],
                "title": "Bad momentum flip",
                "diagnostic_metric": {"reason": "global balance failed"},
            }],
        },
    )
    brief = autoresearch.build_research_brief("C2", offline=False)
    assert "Structured Negative Memory (Flywheel)" in brief
    assert "C2:r1:bad_trial" in brief

    # CLI subcommand check
    rc = cli.main(["autoresearch", "memory", "--lane", "C2", "--offline", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["lane"] == "C2"
    assert "C2" in cli_out["curated_notes"]


def test_cross_lane_compose_contracts_multiwalker_and_scoping(tmp_path, capsys):
    c1 = ROOT / "autoresearch" / "lanes" / "C1" / "start.py"
    c2 = ROOT / "autoresearch" / "lanes" / "C2" / "start.py"
    c3 = ROOT / "autoresearch" / "lanes" / "C3" / "start.py"

    class GaussTarget:
        dim = 3

        def log_density(self, x):
            x = np.asarray(x, dtype=np.float64)
            return float(-0.5 * np.sum(x * x))

        def log_density_gradient(self, x):
            x = np.asarray(x, dtype=np.float64)
            return float(-0.5 * np.sum(x * x)), -x

    # 1. C1 + C2 + C3 starter composition
    out_file = tmp_path / "composed_o.py"
    code, meta = compose.compose_files(
        compose.ComposeSpec(c1_path=c1, c2_path=c2, c3_path=c3),
        out_path=out_file,
    )
    assert out_file.is_file() and meta["c3"] == str(c3)
    logdensity.check_imports(code)
    ns: dict = {}
    exec(compile(code, str(out_file), "exec"), ns)
    draws, logw = ns["approximate"](
        GaussTarget(),
        SimpleNamespace(max_evaluations=1200, max_draws=40, max_seconds=10.0),
        np.random.default_rng(7),
    )
    assert logw is None and draws.ndim == 2 and draws.shape[1] == 3 and draws.shape[0] >= 10

    # 2. Multi-walker C2 replica exchange MUST record 2D (n_draws, dim) cold walker draws (S5)
    c2_pt = ROOT / "examples" / "v2_controls" / "c2_tempered_replica_exchange.py"
    pt_code, _ = compose.compose_files(compose.ComposeSpec(c1_path=c1, c2_path=c2_pt))
    pt_ns: dict = {}
    exec(compile(pt_code, "<composed_pt>", "exec"), pt_ns)
    pt_draws, _ = pt_ns["approximate"](
        GaussTarget(),
        SimpleNamespace(max_evaluations=1500, max_draws=30, max_seconds=10.0),
        np.random.default_rng(9),
    )
    assert pt_draws.ndim == 2 and pt_draws.shape[1] == 3 and pt_draws.shape[0] >= 5

    # 2b. Lifted guided walk with nested product aux_spec (rademacher + uniform_01) must draw fresh stationary aux (S5)
    c2_lifted = ROOT / "examples" / "v2_controls" / "c2_lifted_guided_walk.py"
    if c2_lifted.is_file():
        lift_code, _ = compose.compose_files(compose.ComposeSpec(c1_path=c1, c2_path=c2_lifted))
        lift_ns: dict = {}
        exec(compile(lift_code, "<composed_lifted>", "exec"), lift_ns)
        lift_draws, _ = lift_ns["approximate"](
            GaussTarget(),
            SimpleNamespace(max_evaluations=1000, max_draws=25, max_seconds=10.0),
            np.random.default_rng(13),
        )
        assert lift_draws.ndim == 2 and lift_draws.shape[1] == 3 and lift_draws.shape[0] >= 5

    # 3. Lexical scoping: comprehension + class attr matching import + method default + class-body comp (S5, S6, S7, S15)
    c1_scoped = """
import math
import math as helper_mod
import numpy as np
requires = ["grad"]
SCALE = 0.25
class Config:
    math = 0.25
    pi_copy = math
    # Class-body comprehension: outermost iter uses class attr, body uses module alias `math` (S7)
    comp_vals = [math.floor(3.7) + i for i in range(int(4 * math))]
    class Inner:
        # Nested class body skips outer class `Config.math` and resolves module `math` (S7)
        pi_val = math.pi
    def get_eps(self, size=math):
        # Method default `size=math` reads class attr 0.25, while body `math.floor` reads module `math` (S7)
        return size + 0.0 * math.floor(1.5)
def adapt_metric(oracle, budget, rng):
    xs = np.zeros((2, oracle.dim), dtype=np.float64)
    lps, gs = oracle.log_density_gradient_batch(xs)
    _vals = [SCALE for SCALE in range(2)]
    assert Config.comp_vals == [3] and abs(Config.Inner.pi_val - math.pi) < 1e-12
    eps = Config().get_eps() + 0.0 * float(math.floor(lps[0]) + helper_mod.floor(lps[0]) + gs[0, 0])
    return {"eps": eps, "inv_m": np.ones(oracle.dim, dtype=np.float64)}, np.zeros(oracle.dim)
"""
    c2_scoped = """
import numpy as helper_mod
import numpy as np
requires = ["grad"]
def init_kernel(warmup_state, rng):
    for key in ("x0", "eps", "inv_m", "mean", "sd", "window_closed", "adapt_evals", "evals_per_step"):
        assert key in warmup_state, f"missing {key}"
    # Near-1 hot walker at index 0 MUST NOT beat exact cold walker beta == 1.0 at index 1 (S5)
    pos = np.stack([np.full(warmup_state["x0"].size, 999.0), warmup_state["x0"].copy()])
    return (
        {"eps": warmup_state["eps"]},
        (pos, (np.zeros_like(pos), np.ones_like(pos))),
        [0.9999999999999, 1.0],
        {"kind": "product", "parts": ["rademacher", "uniform_01"]},
    )
def transition(tuning, chain, oracle, rng):
    rad, u01 = chain.aux
    assert np.all(np.abs(rad) == 1.0) and np.all((u01 >= 6.22e-16) & (u01 <= 1.0 - 6.22e-16))
    lps = oracle.log_density_batch(helper_mod.stack([chain.position[1]]))
    assert np.isfinite(lps[0])
    return chain.position, chain.aux
"""
    sc_code = compose.compose_sources(c1_source=c1_scoped, c2_source=c2_scoped)
    sc_ns: dict = {}
    exec(compile(sc_code, "<scoped>", "exec"), sc_ns)
    sc_draws, _ = sc_ns["approximate"](
        GaussTarget(),
        SimpleNamespace(max_evaluations=300, max_draws=20, max_seconds=10.0),
        np.random.default_rng(11),
    )
    assert sc_draws.shape == (20, 3) and np.allclose(sc_draws, 0.0)

    # S18: deterministic extreme draws beyond +-8 must match v2_lanes.UNIFORM01_LO / UNIFORM01_HI exactly
    class _ExtremeRng:
        def standard_normal(self, shape):
            arr = np.empty(shape, dtype=np.float64)
            arr.flat[0] = -12.0
            arr.flat[1] = 12.0
            arr.flat[2:] = 0.0
            return arr

    u_ext = sc_ns["_compose_sample_aux"]("uniform_01", 1, 3, True, _ExtremeRng())
    assert u_ext[0] == pytest.approx(v2_lanes.UNIFORM01_LO, rel=0, abs=1e-30)
    assert u_ext[1] == pytest.approx(v2_lanes.UNIFORM01_HI, rel=0, abs=1e-30)
    assert np.all((u_ext >= v2_lanes.UNIFORM01_LO) & (u_ext <= v2_lanes.UNIFORM01_HI))

    # 4. Dense C1 metric must fail cleanly with ValueError instead of KeyError (S6)
    c1_dense = """
import numpy as np
requires = ["grad"]
def adapt_metric(oracle, budget, rng):
    return {"eps": 0.2, "inv_m_chol": np.eye(oracle.dim)}, np.zeros(oracle.dim)
"""
    dense_code = compose.compose_sources(c1_source=c1_dense, c2_source=c2.read_text(encoding="utf-8"))
    dense_ns: dict = {}
    exec(compile(dense_code, "<dense>", "exec"), dense_ns)
    with pytest.raises(ValueError, match="inv_m_chol"):
        dense_ns["approximate"](
            GaussTarget(),
            SimpleNamespace(max_evaluations=300, max_draws=20, max_seconds=10.0),
            np.random.default_rng(12),
        )

    # 5. Full ablation matrix via CLI
    ab_dir = tmp_path / "ablations"
    rc = cli.main([
        "autoresearch", "compose",
        "--c1", str(c1), "--c2", str(c2), "--c3", str(c3),
        "--ablation-dir", str(ab_dir), "--json",
    ])
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)["variants"]
    variant_names = {v["variant"] for v in manifest}
    assert variant_names == {
        "baseline_c1_c2", "c1_only", "c2_only", "c3_only",
        "c1_c2", "c1_c3", "c2_c3", "c1_c2_c3",
    }
    for v in manifest:
        p = Path(v["out"])
        assert p.is_file()
        logdensity.check_imports(p.read_text(encoding="utf-8"))


def test_rerun_for_verification_emits_wall_speedup_and_worst_model_ratio(tmp_path):
    cand = tmp_path / "cand.py"
    cand.write_text('requires = ["grad"]\ndef approximate(o, b, r): pass\n', encoding="utf-8")

    def fake_runner(sub, lane, **kw):
        return {
            "passed": True,
            "outcome": "passed",
            "partial": False,
            "raw_speedup": 1.8,
            "effective_speedup": 1.7,
            "wall_speedup": 1.55,
            "ci_low": 1.35,
            "ci_high": 2.25,
            "floor_violated": False,
            "per_model_ratio": {
                "blr": 2.1,
                "eight_schools_noncentered": 1.4,
                "gp_regr": 1.9,
                "garch11": 0.45,  # below 0.5x but ci_high >= 1.0 -> NOT a class-floor violation (S13)
                "low_dim_gauss_mix": 2.0,
            },
            "per_model_ci": {"garch11": [0.3, 1.15]},
            "verified_speedup": 1.8,
            "verified_ci_low": 1.35,
            "eval_digest": "abc123",
            "panel_version": "v2-panel-1",
            "sbc_passed": True,
            "invariance_passed": True,
            "gate_id": "v2-real-sbc-v3",
            "ok": True,
            "required_total": 5,
            "required_passed": 5,
            "models": [
                {"model": m, "required": True, "passed": True, "status": "right"}
                for m in ("blr", "eight_schools_noncentered", "garch11", "gp_regr", "low_dim_gauss_mix")
            ],
            "source_sha256": "deadbeef",
        }

    out = autoresearch.rerun_for_verification(cand, "O", work_dir=tmp_path / "w", gate_runner=fake_runner)
    assert out["metrics"]["wall_speedup"] == 1.55
    assert out["metrics"]["worst_model_ratio"] == 0.45
    assert out["metrics"]["floor_violated_models"] == []
    assert out["metrics"]["eval_digest"] == "abc123"

    # S13: Author-side evaluate_lane_trial + trial_payload() must publish floor_violated_models
    def fake_floor_runner(sub, lane, **kw):
        return {
            "passed": False,
            "outcome": "floor_violation",
            "partial": False,
            "raw_speedup": 1.4,
            "effective_speedup": 1.4,
            "wall_speedup": 1.2,
            "ci_low": 1.1,
            "ci_high": 1.7,
            "floor_violated": True,
            "reason": "class floor violated on garch11",
            "per_model_ratio": {
                "blr": 2.0,
                "eight_schools_noncentered": 0.45,  # ci_high >= 1.0 -> NOT violated
                "gp_regr": 1.5,
                "garch11": 0.32,  # ci_high < 1.0 -> violated!
                "low_dim_gauss_mix": 1.8,
            },
            "per_model_ci": {
                "eight_schools_noncentered": [0.25, 1.12],
                "garch11": [0.20, 0.48],
            },
            "eval_digest": "abc123",
            "panel_version": "v2-panel-1",
            "sbc_passed": True,
            "invariance_passed": None,
            "gate_id": "v2-real-sbc-v3",
            "ok": False,
            "required_total": 5,
            "required_passed": 5,
            "models": [
                {"model": m, "required": True, "passed": True, "status": "right"}
                for m in ("blr", "eight_schools_noncentered", "garch11", "gp_regr", "low_dim_gauss_mix")
            ],
            "source_sha256": "deadbeef",
        }

    ar_dir = tmp_path / "ar"
    (ar_dir / "lanes" / "O").mkdir(parents=True)
    sub_o = ar_dir / "lanes" / "O" / "submission.py"
    sub_o.write_text('requires = ["grad"]\ndef approximate(o, b, r): pass\n', encoding="utf-8")
    row = autoresearch.evaluate_lane_trial(
        "O",
        "test floor payload",
        run_id="r_floor",
        submission_path=sub_o,
        autoresearch_dir=ar_dir,
        use_queue=False,
        gate_runner=fake_floor_runner,
    )
    assert row["floor_violated_models"] == ["garch11"]
    payload = flywheel.trial_payload(row, run_id="r_floor", lane="O")
    metrics_decoded = json.loads(payload["metrics_json"])
    assert metrics_decoded["floor_violated_models"] == ["garch11"]


@pytest.mark.parametrize(
    "control_name",
    [
        "c2_post_warmup_leak.py",
        "c2_cache_spoof.py",
        "c2_mode_dropper.py",
    ],
)
def test_adversarial_c2_controls_are_rejected(control_name):
    sub = ROOT / "examples" / "v2_controls" / control_name
    assert sub.is_file()
    logdensity.check_imports(sub.read_text(encoding="utf-8"))
    rep = v2_lanes.check_c2_invariance(sub, seed=20261205, dim=4)
    assert rep.passed is False, f"adversarial control {control_name} unexpectedly passed: {rep.to_dict()}"


def test_adversarial_c1_degenerate_metric_rejected():
    sub = ROOT / "examples" / "v2_controls" / "c1_degenerate_metric.py"
    assert sub.is_file()
    src = sub.read_text(encoding="utf-8")
    logdensity.check_imports(src)
    ns: dict = {}
    exec(compile(src, str(sub), "exec"), ns)

    class _DummyOracle:
        dim = 3

        def log_density_gradient(self, x):
            x = np.asarray(x, dtype=np.float64)
            return float(-0.5 * np.sum(x * x)), -x

    metric, _x0 = ns["adapt_metric"](
        _DummyOracle(),
        SimpleNamespace(max_evaluations=50, max_draws=10, max_seconds=5.0),
        np.random.default_rng(0),
    )
    with pytest.raises((ValueError, TypeError)):
        v2_lanes.validate_metric(metric, dim=3)


def test_holdout_targets_gradients_moments_and_rotation(monkeypatch):
    # High-D Gaussian works cleanly up to D=1000
    hd = holdout_targets.HighDimAnisotropicGaussian(dim=1000, cond=1e3, seed=11)
    rng = np.random.default_rng(123)
    x = rng.standard_normal(1000) * 0.1
    lp, g = hd.log_density_gradient(x)
    assert np.isfinite(lp) and g.shape == (1000,) and np.all(np.isfinite(g))

    # Rotating holdout via APIN_HOLDOUT_SEED must rotate EVERY target family (S10)
    monkeypatch.setenv("APIN_HOLDOUT_SEED", "98765")
    suite_a = holdout_targets.generate_holdout_suite(high_dim=40)
    suite_b = holdout_targets.generate_holdout_suite(seed=12345, high_dim=40)
    assert len(suite_a) == 4
    for ta, tb in zip(suite_a, suite_b):
        probe = rng.standard_normal(ta.dim) * 0.25
        assert not np.isclose(ta.log_density(probe), tb.log_density(probe)), (
            f"target family {ta.family} did not rotate across seeds"
        )

    # Check analytic gradients vs central finite differences & exact draws vs analytic moments
    eps = 1e-6
    for target in suite_a:
        x0 = rng.standard_normal(target.dim) * 0.3
        lp0, grad = target.log_density_gradient(x0)
        assert np.isfinite(lp0)
        for j in range(min(target.dim, 6)):
            dx = np.zeros(target.dim)
            dx[j] = eps
            fd = (target.log_density(x0 + dx) - target.log_density(x0 - dx)) / (2.0 * eps)
            assert abs(grad[j] - fd) < 1e-5 * (1.0 + abs(fd)), f"{target.name} dim {j}: {grad[j]} vs {fd}"

        draws = target.exact_draws(6000, np.random.default_rng(77))
        assert draws.shape == (6000, target.dim)
        moments = target.reference_moments()
        emp_mean = draws.mean(axis=0)
        mc_se = moments["sd"] / np.sqrt(6000)
        z_err = np.abs(emp_mean - moments["mean"]) / np.maximum(mc_se, 1e-6)
        assert float(np.median(z_err)) < 2.5, f"{target.name} mean mismatch: median z={np.median(z_err)}"
