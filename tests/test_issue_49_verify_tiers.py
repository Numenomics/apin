"""Unit tests for Issue #49: verification_tier/backend metadata, --community-only, and paired Frontier worker."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from harness import cli, flywheel


def test_flywheel_claim_and_result_pass_tier_and_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def _fake_req(method: str, path: str, body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append((method, path, dict(body)))
        return {"ok": True}

    monkeypatch.setattr(flywheel, "_request_json", _fake_req)

    flywheel.verify_v3_claim(
        arena="posterior",
        profile="cpu-1",
        suite="frontier",
        verification_tier="community",
        backend="donate",
    )
    assert calls[-1][0] == "POST"
    assert calls[-1][1] == "/api/verify/claim"
    assert calls[-1][2]["tier"] == "community"
    assert calls[-1][2]["backend"] == "donate"

    flywheel.verify_v3_result(
        "sub:1",
        "vlease_tok",
        True,
        verification_tier="community",
        backend="colab-remote",
        verifier_meta={"profile": "cpu-1", "colab": True},
        paired_log_ratio_median=0.25,
        paired_log_ratio_ci_lo=0.10,
        paired_log_ratio_ci_hi=0.40,
    )
    assert calls[-1][1] == "/api/verify/sub%3A1/result"
    assert calls[-1][2]["verification_tier"] == "community"
    assert calls[-1][2]["backend"] == "colab-remote"
    assert calls[-1][2]["verifier_meta"] == {"profile": "cpu-1", "colab": True}
    assert calls[-1][2]["paired_log_ratio_median"] == 0.25


def test_verify_remote_community_only_cli_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from harness import verify_driver as vd
    from harness import verify_policy

    sub = tmp_path / "sampler.py"
    sub.write_text("def approximate(oracle, budget, rng):\n    pass\n", encoding="utf-8")
    out_file = tmp_path / "report.json"

    # Mutually exclusive flags return exit code 2.
    assert cli.main(["verify-remote", str(sub), "--community-only", "--crown-only"]) == 2

    called_tiers: list[str] = []
    monkeypatch.setattr(verify_policy, "resolve_tier_salt", lambda tier: b"salt")
    monkeypatch.setattr(
        vd,
        "verify_local",
        lambda path, **kw: called_tiers.append(kw["tier"]) or {"reliability": "ok", "tier": kw["tier"]},
    )
    rc = cli.main(["verify-remote", str(sub), "--community-only", "--out", str(out_file)])
    assert rc == 0
    assert called_tiers == ["community"]
    import json

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["verification_tier"] == "community"
    assert list(saved["tiers"].keys()) == ["community"]


def test_colab_verify_worker_community_only_emits_paired_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.colab_verify_worker as w

    src_code = "def approximate(oracle, budget, rng):\n    return None\n"
    src_sha = hashlib.sha256(src_code.encode("utf-8")).hexdigest()
    claim_calls: list[dict[str, Any]] = []
    result_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        flywheel,
        "verify_queue",
        lambda **kw: {
            "items": [
                {
                    "submission_id": "sub:frontier:1",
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
                "submission_id": "sub:frontier:1",
                "lease_token": "vlease_abc",
                "source_sha256": src_sha,
                "arena": "posterior",
                "hardware_profile": "cpu-1",
                "suite": "frontier",
            },
            "submission": {
                "id": "sub:frontier:1",
                "method": "test_m",
                "claimed_incumbent_id": "snap:posterior:cpu-1:frontier:inc",
                "claimed_incumbent_sha256": "a" * 64,
            },
        }

    monkeypatch.setattr(flywheel, "verify_v3_claim", _fake_claim)
    monkeypatch.setattr(flywheel, "get_submission_source", lambda sid, **kw: {"source": src_code})
    monkeypatch.setattr(
        w,
        "_evaluate_frontier_sealed",
        lambda **kw: {
            "passed": True,
            "primary_score": 1.25,
            "s_exploratory": 1.0,
            "s_standard": 1.0,
            "s_precision": 0.5,
            "wall_s_median": 0.4,
            "n_replicates": 2,
            **w._paired_frontier_payload(
                {
                    "primary_score": 1.25,
                    "cases": [
                        {"case_id": "exact_bimodal_2d", "open_score": 1.1},
                        {"case_id": "exact_funnel_10d", "open_score": 1.4},
                    ],
                },
                kw.get("sub"),
            ),
            "metrics": {"cases": [], "open_ended": {}},
            "eval_digest": w.FRONTIER_EVAL_DIGEST,
            "note": "ok",
        },
    )

    def _fake_result(sub_id: str, lease_token: str, passed: bool, **kw: Any) -> dict[str, Any]:
        result_calls.append({"sub_id": sub_id, "lease_token": lease_token, "passed": passed, **kw})
        return {"ok": True, "verification_tier": "community"}

    monkeypatch.setattr(flywheel, "verify_v3_result", _fake_result)

    ok = w.process_one_lease(
        arena="posterior",
        profile="cpu-1",
        suite="frontier",
        n_replicates=2,
        max_seconds=16.0,
        url="https://example.invalid",
        token="apfw_test",
        dry_run=False,
        community_only=True,
    )
    assert ok is True
    assert claim_calls[0]["tier"] == "community"
    assert claim_calls[0]["backend"] in ("donate", "colab-remote")
    assert result_calls[0]["verification_tier"] == "community"
    assert result_calls[0]["primary_score"] == 1.25
    assert "paired_log_ratio_median" not in result_calls[0]
    assert "paired_log_ratio_ci_lo" not in result_calls[0]
    assert result_calls[0]["incumbent_id"] == "snap:posterior:cpu-1:frontier:inc"
    assert result_calls[0]["incumbent_sha256"] == "a" * 64
