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

from harness import cli, compose, holdout_targets, logdensity, negative_memory, v2_lanes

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


def test_apin_doctor_cli_json(capsys):
    rc = cli.main(["doctor", "--offline", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    names = {c["name"] for c in out["checks"]}
    assert {"python_numerics", "model_manifest", "worker_sandbox"} <= names


def test_negative_memory_local_and_all_lane_notes(tmp_path, capsys):
    # All 5 lanes should have a curated NEGATIVE_MEMORY.md baseline
    for lane in ("O", "C1", "C2", "C3", "S"):
        note = negative_memory.local_negative_memory_notes(lane)
        assert note is not None and len(note) > 80, f"missing NEGATIVE_MEMORY.md for lane {lane}"

    # Local ledger extraction + JSONL mirror export
    fake_root = tmp_path / "repo"
    run_dir = fake_root / "autoresearch" / "lanes" / "C2" / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "ledger.jsonl").write_text(
        json.dumps({"trial_id": "T0001", "decision": "keep", "outcome": "passed", "speedup": 1.3}) + "\n"
        + json.dumps({
            "trial_id": "T0002",
            "decision": "discard",
            "outcome": "invariance_failed",
            "title": "Unadjusted leapfrog",
            "tripped_models": ["banana"],
            "reason": "global balance failed",
        }) + "\n",
        encoding="utf-8",
    )
    payload = negative_memory.collect_negative_memory(
        lane="C2",
        include_remote=False,
        root=fake_root,
    )
    assert len(payload["entries"]) == 1
    assert payload["entries"][0]["failure_mode"] == "invariance_failed"
    assert payload["entries"][0]["tripped_models"] == ["banana"]

    out_jsonl = tmp_path / "neg.jsonl"
    negative_memory.write_jsonl(payload, out_jsonl)
    lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1 and lines[0]["node_id"] == "C2:r1:T0002"

    # CLI subcommand check
    rc = cli.main(["autoresearch", "memory", "--lane", "C2", "--offline", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["lane"] == "C2"
    assert "C2" in cli_out["curated_notes"]


def test_cross_lane_compose_and_ablation_matrix(tmp_path, capsys):
    c1 = ROOT / "autoresearch" / "lanes" / "C1" / "start.py"
    c2 = ROOT / "autoresearch" / "lanes" / "C2" / "start.py"
    c3 = ROOT / "autoresearch" / "lanes" / "C3" / "start.py"

    out_file = tmp_path / "composed_o.py"
    code, meta = compose.compose_files(
        compose.ComposeSpec(c1_path=c1, c2_path=c2, c3_path=c3),
        out_path=out_file,
    )
    assert out_file.is_file()
    assert meta["c3"] == str(c3)
    # Must pass AST import/builtin linter
    logdensity.check_imports(code)

    # Execute composed Track O submission on a simple 3D Gaussian
    ns: dict = {}
    exec(compile(code, str(out_file), "exec"), ns)

    class GaussTarget:
        dim = 3

        def log_density(self, x):
            x = np.asarray(x, dtype=np.float64)
            return float(-0.5 * np.sum(x * x))

        def log_density_gradient(self, x):
            x = np.asarray(x, dtype=np.float64)
            return float(-0.5 * np.sum(x * x)), -x

    draws, logw = ns["approximate"](
        GaussTarget(),
        SimpleNamespace(max_evaluations=1200, max_draws=40, max_seconds=10.0),
        np.random.default_rng(7),
    )
    assert logw is None
    assert draws.ndim == 2 and draws.shape[1] == 3 and draws.shape[0] >= 10
    assert np.all(np.isfinite(draws))

    # Full ablation matrix via CLI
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

    # Rotating holdout via APIN_HOLDOUT_SEED
    monkeypatch.setenv("APIN_HOLDOUT_SEED", "98765")
    suite_a = holdout_targets.generate_holdout_suite(high_dim=40)
    suite_b = holdout_targets.generate_holdout_suite(seed=12345, high_dim=40)
    assert len(suite_a) == 4
    assert not np.allclose(suite_a[0].mu, suite_b[0].mu)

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
        # Mean within ~6 MC standard errors
        emp_mean = draws.mean(axis=0)
        mc_se = moments["sd"] / np.sqrt(6000)
        z_err = np.abs(emp_mean - moments["mean"]) / np.maximum(mc_se, 1e-6)
        assert float(np.median(z_err)) < 2.5, f"{target.name} mean mismatch: median z={np.median(z_err)}"
