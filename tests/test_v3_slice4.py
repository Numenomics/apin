"""Slice 4 tests: `apin v3` CLI subcommands and `v3_baseline.json` schema/numeric sanity."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from unittest import mock

import pytest

from harness import cli, flywheel
from harness.cli_ops import v3_ops

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"


def _load_exporter():
    spec = importlib.util.spec_from_file_location("_export_v3", ROOT / "scripts" / "export_v3_site_data.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v3_baseline_json_schema_and_numeric_sanity() -> None:
    assert BASELINE_PATH.is_file(), f"Missing {BASELINE_PATH}"
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    # Verify committed JSON matches scripts/export_v3_site_data.py exactly
    exporter = _load_exporter()
    assert data == exporter.build_v3_baseline_payload()

    assert data["schema_version"] == 1
    assert data["source"] == "baseline_snapshot"
    runs = data["runs"]
    assert len(runs) >= 20

    arenas = {r["arena"] for r in runs}
    profiles = {r["hardware_profile"] for r in runs}
    methods = {r["method"] for r in runs}
    assert set(data["arenas"]) == arenas == {"posterior", "sbi", "amortized"}
    assert profiles == {"cpu-1", "cpu-N", "gpu-T4"}
    assert {
        "numenomics_cascade_v080_whitebox",
        "numenomics_cascade_v080_blackbox",
        "numenomics_cascade_v072_whitebox",
        "numenomics_cascade_v072_blackbox",
        "nutpie",
        "prism",
        "PriorLabsTabPFNV2",
        "NumenomicsPFN",
    } <= methods

    seen_ids: set[str] = set()
    for r in runs:
        assert r["id"] not in seen_ids, f"duplicate id {r['id']}"
        seen_ids.add(r["id"])
        assert r["source"] == "baseline_snapshot"
        assert r["provenance"] == "verified"
        errors = v3_ops.validate_v3_run_payload(r)
        assert not errors, f"validation errors for {r['id']}: {errors}"
        assert math.isfinite(float(r["primary_score"]))


def test_cli_v3_yardstick_healthy_and_drifted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    healthy_file = tmp_path / "healthy.jsonl"
    healthy_rows = [
        {"revision_id": "r1", "yardstick_score": 1.0, "true_score": 1.0, "true_noise": 0.05},
        {"revision_id": "r2", "yardstick_score": 1.4, "true_score": 1.5, "true_noise": 0.05},
        {"revision_id": "r3", "yardstick_score": 1.9, "true_score": 2.0, "true_noise": 0.05},
        {"revision_id": "r4", "yardstick_score": 2.5, "true_score": 2.7, "true_noise": 0.05},
    ]
    healthy_file.write_text("\n".join(json.dumps(r) for r in healthy_rows) + "\n", encoding="utf-8")

    rc = cli.main(["v3", "yardstick", "--file", str(healthy_file), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "healthy"
    assert out["kendall_tau"] == pytest.approx(1.0)
    assert out["n_resolved_pairs"] == 6

    drifted_file = tmp_path / "drifted.jsonl"
    drifted_rows = [
        {"trial_id": "T1", "claimed_speedup": 4.0, "verified_speedup": 1.0},
        {"trial_id": "T2", "claimed_speedup": 3.0, "verified_speedup": 2.0},
        {"trial_id": "T3", "claimed_speedup": 2.0, "verified_speedup": 3.0},
        {"trial_id": "T4", "claimed_speedup": 1.0, "verified_speedup": 4.0},
    ]
    drifted_file.write_text("\n".join(json.dumps(r) for r in drifted_rows) + "\n", encoding="utf-8")

    rc_drift = cli.main(["v3", "yardstick", "--file", str(drifted_file)])
    assert rc_drift == 1
    out_drift = capsys.readouterr().out
    assert "status=drifted" in out_drift
    assert "kendall_tau=-1.0000" in out_drift


def test_cli_v3_arenas_and_slice0_help(capsys: pytest.CaptureFixture[str]) -> None:
    for subcmd in ("arenas", "slice0", "yardstick", "publish"):
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["v3", subcmd, "--help"])
        assert excinfo.value.code == 0
        help_text = capsys.readouterr().out
        assert subcmd in help_text


def test_cli_v3_publish_validation_and_mocked_http(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    valid_payload = {
        "id": "v3:cli:test1",
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": "blackbox",
        "workload": "single",
        "hardware_profile": "cpu-1",
        "suite": "frontier",
        "method": "defensive_is",
        "method_summary": "Defensive mixture importance sampling for multimodal posteriors.",
        "s_exploratory": 1.0,
        "s_standard": 0.933,
        "s_precision": 0.767,
        "primary_score": 0.933,
        "wall_s_median": 0.0063,
        "metrics": {"note": "cli test"},
    }
    good_file = tmp_path / "run.json"
    good_file.write_text(json.dumps(valid_payload), encoding="utf-8")

    # Dry run validates cleanly
    rc_dry = cli.main(["v3", "publish", "--file", str(good_file), "--dry-run"])
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["valid"] is True

    # Missing method_summary is rejected unless supplied via --summary
    no_summary = {k: v for k, v in valid_payload.items() if k != "method_summary"}
    no_sum_file = tmp_path / "no_summary.json"
    no_sum_file.write_text(json.dumps(no_summary), encoding="utf-8")
    assert cli.main(["v3", "publish", "--file", str(no_sum_file), "--dry-run"]) == 2
    assert "method_summary" in capsys.readouterr().err

    # Supplying --summary, --delta, and --parent succeeds
    rc_override = cli.main([
        "v3", "publish",
        "--file", str(no_sum_file),
        "--summary", "Defensive Student-t proposal for multimodal posteriors.",
        "--delta", "Adds Student-t tails to prevent infinite importance weights.",
        "--parent", "v3:cli:test0",
        "--dry-run",
    ])
    assert rc_override == 0
    override_out = json.loads(capsys.readouterr().out)
    assert override_out["payload"]["delta_summary"].startswith("Adds Student-t")
    assert override_out["payload"]["parent_id"] == "v3:cli:test0"

    # Invalid payload fails validation before any network call (including unhashable list/dict enums and incompatible contracts)
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({**valid_payload, "arena": ["bogus"], "s_standard": 2.0}), encoding="utf-8")
    rc_bad = cli.main(["v3", "publish", "--file", str(bad_file), "--dry-run"])
    assert rc_bad == 2
    err_txt = capsys.readouterr().err
    assert "arena must be one of" in err_txt
    assert "s_standard must be in [0, 1]" in err_txt

    incompat_file = tmp_path / "incompat.json"
    incompat_file.write_text(
        json.dumps({**valid_payload, "arena": "sbi", "output_contract": "distribution", "workload": "single"}),
        encoding="utf-8",
    )
    rc_incompat = cli.main(["v3", "publish", "--file", str(incompat_file), "--dry-run"])
    assert rc_incompat == 2
    assert "incompatible (arena, output_contract, workload)" in capsys.readouterr().err

    # Mocked HTTP publish posts to /api/submissions
    fake_resp = {"ok": True, "created": True, "submission": {**valid_payload, "state": "claimed"}}
    with mock.patch.object(flywheel, "_request_json", return_value=fake_resp) as mocked:
        rc_pub = cli.main([
            "v3", "publish",
            "--file", str(good_file),
            "--url", "https://example.test",
            "--token", "apfw_test_token",
        ])
    assert rc_pub == 0
    mocked.assert_called_once_with(
        "POST",
        "/api/submissions",
        valid_payload,
        url="https://example.test",
        token="apfw_test_token",
        timeout=15.0,
    )
    pub_out = capsys.readouterr().out
    assert "Published v3 submission v3:cli:test1" in pub_out
    assert "state=claimed" in pub_out


def test_cli_top_level_aliases_and_yardstick_v3_fields(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Top-level `apin yardstick` and `apin publish` work without `v3` prefix and accept Flywheel score fields."""
    ys_file = tmp_path / "flywheel_pairs.jsonl"
    rows = [
        {"id": "sub:1", "claimed_primary_score": 0.25, "primary_score": 0.24, "score_se": 0.02},
        {"id": "sub:2", "claimed_primary_score": 0.45, "primary_score": 0.48, "score_se": 0.02},
        {"id": "sub:3", "claimed_primary_score": 0.65, "primary_score": 0.67, "score_se": 0.02},
        {"id": "sub:4", "claimed_primary_score": 0.85, "primary_score": 0.86, "score_se": 0.02},
    ]
    ys_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rc = cli.main(["yardstick", "--file", str(ys_file), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "healthy"
    assert out["kendall_tau"] == pytest.approx(1.0)
    assert out["n_resolved_pairs"] == 6

    for subcmd in ("arenas", "slice0", "yardstick", "publish", "leaderboard", "negative-memory", "claims"):
        with pytest.raises(SystemExit) as excinfo:
            cli.main([subcmd, "--help"])
        assert excinfo.value.code == 0
        capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    top_help = capsys.readouterr().out
    assert "v3" not in top_help.split()
