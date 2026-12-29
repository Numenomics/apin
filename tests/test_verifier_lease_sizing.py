"""Unit tests for dynamic verifier lease TTL sizing in scripts/colab_verify_worker.py."""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.frontier_eval import resolve_suite_budget
from apin_eval.panels import OPEN_ENDED_FRONTIER_SUITES
from harness import flywheel
from scripts import colab_verify_worker as cvw


def test_lease_max_matches_flywheel_config() -> None:
    cfg_text = (ROOT / "flywheel" / "src" / "config.ts").read_text(encoding="utf-8")
    m = re.search(r"leaseMinutesMax:\s*(\d+)", cfg_text)
    assert m is not None, "leaseMinutesMax not found in flywheel/src/config.ts"
    assert cvw.LEASE_MINUTES_MAX == int(m.group(1))


def test_sealed_target_counts_match_panel_definitions() -> None:
    single_suite = next(s for s in sorted(OPEN_ENDED_FRONTIER_SUITES) if s != "frontier")
    assert cvw.sealed_target_count(single_suite) == 1
    assert cvw.sealed_target_count("frontier") == 27  # 19 public + 8 sealed holdouts
    assert cvw.sealed_target_count("frontier_v08_fast") == 35  # 27 public + 8 sealed holdouts
    assert cvw.sealed_target_count("frontier_v08") == 38  # 30 public + 8 sealed holdouts


@pytest.mark.parametrize(
    ("suite", "expected_targets", "expected_max_s", "expected_ttl"),
    [
        ("frontier_bimodal_2d", 1, 15.0, 20),
        ("frontier", 27, 15.0, 36),
        ("frontier_v08_fast", 35, 15.0, 42),
        ("frontier_v08", 38, 30.0, 72),
    ],
)
def test_compute_lease_ttl_covers_worst_case_execution(
    suite: str,
    expected_targets: int,
    expected_max_s: float,
    expected_ttl: int,
) -> None:
    n_replicates = 3
    budget = resolve_suite_budget(suite)
    assert budget["max_seconds"] == expected_max_s
    assert cvw.sealed_target_count(suite) == expected_targets

    ttl = cvw.compute_lease_ttl_minutes(suite, n_replicates=n_replicates)
    worst_case_min = (expected_targets * n_replicates * expected_max_s) / 60.0
    assert ttl == expected_ttl
    assert ttl >= math.ceil(worst_case_min) + cvw.LEASE_OVERHEAD_MINUTES or ttl == cvw.LEASE_MINUTES_MIN
    assert ttl > worst_case_min
    assert ttl <= cvw.LEASE_MINUTES_MAX


def test_compute_lease_ttl_respects_overrides_and_cap() -> None:
    # Lower floor stays intact for tiny jobs
    assert cvw.compute_lease_ttl_minutes("frontier_bimodal_2d", n_replicates=1, max_seconds=5.0) == cvw.LEASE_MINUTES_MIN
    # Upper cap prevents unbounded leases and agrees with Flywheel LIMITS.leaseMinutesMax
    assert cvw.compute_lease_ttl_minutes("frontier_v08", n_replicates=10, max_seconds=600.0) == cvw.LEASE_MINUTES_MAX
    # Explicit target_count override works
    assert cvw.compute_lease_ttl_minutes("frontier", n_replicates=3, max_seconds=15.0, target_count=10) == 23


def test_process_one_lease_sends_dynamic_ttl_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    src_code = "def approximate(o, b, r): pass\n"
    src_sha = hashlib.sha256(src_code.encode("utf-8")).hexdigest()
    claim_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        flywheel,
        "verify_queue",
        lambda **kw: {
            "items": [
                {
                    "submission_id": "sub:v08:1",
                    "available": True,
                    "submission": {"source_sha": src_sha, "language": "python"},
                }
            ]
        },
    )

    def _fake_claim(**kw: Any) -> dict[str, Any]:
        claim_calls.append(dict(kw))
        return {
            "ok": True,
            "lease": {
                "submission_id": "sub:v08:1",
                "lease_token": "vlease_v08",
                "source_sha256": src_sha,
                "arena": "posterior",
                "hardware_profile": "cpu-N",
                "suite": "frontier_v08",
            },
            "submission": {"id": "sub:v08:1"},
        }

    monkeypatch.setattr(flywheel, "verify_v3_claim", _fake_claim)
    monkeypatch.setattr(flywheel, "get_submission_source", lambda sid, **kw: {"source": src_code})
    monkeypatch.setattr(cvw, "_evaluate_frontier_sealed", lambda **kw: None)

    cvw.process_one_lease(
        arena="posterior",
        profile="cpu-N",
        suite="frontier_v08",
        n_replicates=3,
        max_seconds=None,
        url="https://example.invalid",
        token="apfw_test",
        dry_run=False,
    )
    assert len(claim_calls) == 1
    assert claim_calls[0]["ttl_minutes"] == 72
