from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from harness import flywheel

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_seed_v3_module():
    spec = importlib.util.spec_from_file_location(
        "seed_v3", REPO_ROOT / "flywheel" / "seed_v3.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _isolated_token_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never read the developer's real ~/.config/apin/flywheel_token."""
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN_FILE", str(tmp_path / "no-token-here"))


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_unconfigured_client_cleanly_noops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("APIN_FLYWHEEL_URL", raising=False)
    monkeypatch.delenv("APIN_FLYWHEEL_TOKEN", raising=False)

    assert flywheel.configured() is False
    assert flywheel.get_frontier() is None
    assert flywheel.claim_task("A1:t1", "A1", "agent") is None
    assert flywheel.release_claim("claim-1", status="done") is None
    assert flywheel.post_node({"lane": "A1", "run_id": "r1", "decision": "keep"}) is None

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"trial_id":"T0001","decision":"keep_baseline"}\n', encoding="utf-8")
    assert flywheel.sync_ledger(ledger, lane="A1", run_id="r1") == []


def test_client_http_calls_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APIN_FLYWHEEL_URL", "https://flywheel.example.dev/")
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN", "secret-123")
    assert flywheel.configured() is True

    calls: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=10.0):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append(
            {
                "method": req.get_method(),
                "url": req.full_url,
                "headers": dict(req.header_items()),
                "body": body,
                "timeout": timeout,
            }
        )
        if req.full_url.endswith("/api/frontier"):
            return _FakeResponse({"frontier": {"A1": {"id": "A1:r1:T0001"}}, "count": 1})
        if req.full_url.endswith("/api/claims"):
            return _FakeResponse({"ok": True, "claim": {"id": "c-1", "status": "active"}})
        if "/api/claims/" in req.full_url:
            return _FakeResponse({"ok": True, "claim": {"id": "c-1", "status": "done"}})
        return _FakeResponse({"ok": True, "node": body})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    frontier = flywheel.get_frontier()
    assert frontier == {"frontier": {"A1": {"id": "A1:r1:T0001"}}, "count": 1}

    claim = flywheel.claim_task("A3:pdmp", "A3", "GLM-5.3", summary="Try zigzag", ttl_minutes=45)
    assert claim["claim"]["id"] == "c-1"

    released = flywheel.release_claim("c-1", status="done", summary="Completed")
    assert released["claim"]["status"] == "done"

    posted = flywheel.post_node({"lane": "A3", "run_id": "r1", "decision": "keep"})
    assert posted["ok"] is True

    assert [c["method"] for c in calls] == ["GET", "POST", "PATCH", "POST"]
    assert calls[0]["url"] == "https://flywheel.example.dev/api/frontier"
    assert calls[1]["url"] == "https://flywheel.example.dev/api/claims"
    assert calls[1]["body"]["ttl_minutes"] == 45
    assert calls[2]["url"] == "https://flywheel.example.dev/api/claims/c-1"
    assert calls[2]["body"] == {"status": "done", "summary": "Completed"}
    assert calls[3]["url"] == "https://flywheel.example.dev/api/nodes"
    for call in calls:
        assert call["headers"]["Authorization"] == "Bearer secret-123"


def test_client_http_error_raises_flywheel_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req, timeout=10.0):
        raise urllib.error.HTTPError(
            req.full_url,
            409,
            "Conflict",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"already_claimed"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    with pytest.raises(flywheel.FlywheelError) as exc_info:
        flywheel.claim_task("dup-task", "A1", "bot", url="https://flywheel.example.dev")

    assert exc_info.value.status == 409
    assert exc_info.value.body == {"error": "already_claimed"}


def test_sync_ledger_links_incumbent_lineage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {
            "trial_id": "T0001",
            "timestamp": "2026-11-21T10:00:00+00:00",
            "lane": "A2",
            "candidate_sha": "sha1",
            "dim": 6,
            "hypothesis": "Baseline",
            "codex_refs": ["ref1"],
            "soft_min_eff": 0.0002,
            "ratio_vs_incumbent": 1.0,
            "decision": "keep_baseline",
        },
        {
            "trial_id": "T0002",
            "timestamp": "2026-11-21T10:05:00+00:00",
            "lane": "A2",
            "candidate_sha": "sha2",
            "dim": 6,
            "hypothesis": "Discarded idea",
            "soft_min_eff": 0.0001,
            "ratio_vs_incumbent": 0.5,
            "decision": "discard_no_gain",
        },
        {
            "trial_id": "T0003",
            "timestamp": "2026-11-21T10:10:00+00:00",
            "lane": "A2",
            "candidate_sha": "sha3",
            "dims": [6, 20],
            "hypothesis": "Breakthrough keep",
            "short_horizon_soft_min": 0.0003,
            "long_horizon_soft_min": 0.0006,
            "soft_min_eff": 0.0005,
            "ratio_vs_incumbent": 2.5,
            "decision": "keep",
        },
        {
            "trial_id": "T0004",
            "timestamp": "2026-11-21T10:15:00+00:00",
            "lane": "A2",
            "candidate_sha": "sha4",
            "hypothesis": "Follow-up off T0003",
            "soft_min_eff": 0.0004,
            "ratio_vs_incumbent": 0.8,
            "decision": "archive_only",
        },
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    posted_nodes: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=10.0):
        payload = json.loads(req.data.decode("utf-8"))
        posted_nodes.append(payload)
        return _FakeResponse({"ok": True, "node": payload})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    out = flywheel.sync_ledger(
        ledger,
        lane="A2",
        run_id="demo_run",
        agent_model="Muse-1.3",
        url="https://flywheel.example.dev",
        token="tok",
    )
    assert len(out) == 4
    assert [n["parent_id"] for n in posted_nodes] == [
        None,
        "A2:demo_run:T0001",
        "A2:demo_run:T0001",
        "A2:demo_run:T0003",
    ]
    assert posted_nodes[2]["dims"] == [6, 20]
    assert posted_nodes[2]["short_horizon_eff"] == 0.0003
    assert posted_nodes[2]["long_horizon_eff"] == 0.0006


def test_seed_v3_generates_idempotent_sql_matching_schema(tmp_path: Path) -> None:
    seed_mod = _load_seed_v3_module()
    baseline_path = REPO_ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    out_sql = tmp_path / "seed.sql"

    rc = seed_mod.main(["--input", str(baseline_path), "--out", str(out_sql)])
    assert rc == 0
    sql = out_sql.read_text(encoding="utf-8")
    assert "ON CONFLICT(id) DO UPDATE" in sql
    assert "INSERT OR REPLACE" not in sql

    schema_sql = (REPO_ROOT / "flywheel" / "schema.sql").read_text(encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    # Apply twice to verify full idempotency and trigger counter accuracy.
    conn.executescript(sql)
    conn.executescript(sql)

    expected_n = len(baseline["runs"])
    assert conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0] == expected_n
    assert conn.execute("SELECT SUM(total_submissions), SUM(verified_submissions) FROM view_stats").fetchone() == (
        expected_n,
        expected_n,
    )
    assert conn.execute("SELECT value FROM flywheel_counters WHERE name = 'submissions'").fetchone()[0] == expected_n
    # Every seeded submission must carry a non-empty standalone method_summary.
    missing_pitch = conn.execute(
        "SELECT id FROM submissions WHERE method_summary IS NULL OR TRIM(method_summary) = ''"
    ).fetchall()
    assert missing_pitch == []
    # Every seeded runged submission must obey primary_score == s_standard.
    mismatches = conn.execute(
        "SELECT id FROM submissions WHERE arena IN ('posterior','evidence','optimum','pde') "
        "AND (primary_score IS NULL OR s_standard IS NULL OR ABS(primary_score - s_standard) > 1e-9)"
    ).fetchall()
    assert mismatches == []
    # Frontier steps should be computed for at least one verified contender view.
    steps = conn.execute("SELECT COUNT(*) FROM submissions WHERE frontier_step = 1").fetchone()[0]
    assert steps >= 5
    conn.close()


def test_v3_flywheel_client_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APIN_FLYWHEEL_URL", "https://flywheel.example.dev")
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN", "apfw_v3_tok")

    calls: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=10.0):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append({
            "method": req.get_method(),
            "url": req.full_url,
            "auth": req.get_header("Authorization"),
            "body": body,
        })
        return _FakeResponse({"ok": True, "echo": body})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    flywheel.get_v3_overview()
    flywheel.get_leaderboard(arena="posterior", profile="cpu-1", suite="core", provenance="verified", latest_per_family=True)
    flywheel.get_submission("v3:posterior:cpu-1:core:bayessort")
    flywheel.get_yardstick_fidelity(arena="posterior")
    flywheel.post_submission({
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": "blackbox",
        "workload": "single",
        "hardware_profile": "cpu-1",
        "suite": "core",
        "method": "demo",
        "method_summary": "Standalone pitch.",
        "delta_summary": "Adds preconditioning over parent.",
    })
    flywheel.verify_v3_claim(arena="posterior", profile="cpu-1")
    flywheel.verify_v3_result("v3:sub:1", "lease_1", True, primary_score=0.85, s_standard=0.85)

    assert [c["method"] for c in calls] == ["GET", "GET", "GET", "GET", "POST", "POST", "POST"]
    assert calls[0]["url"] == "https://flywheel.example.dev/api/overview"
    assert "arena=posterior" in calls[1]["url"] and "latest_per_family=1" in calls[1]["url"]
    assert calls[2]["url"].endswith("/api/submissions/v3%3Aposterior%3Acpu-1%3Acore%3Abayessort")
    assert calls[3]["url"].endswith("/api/yardstick-fidelity?arena=posterior")
    assert calls[4]["url"].endswith("/api/submissions")
    assert calls[4]["body"]["delta_summary"] == "Adds preconditioning over parent."
    assert calls[5]["url"].endswith("/api/verify/claim")
    assert calls[6]["url"].endswith("/api/verify/v3%3Asub%3A1/result")
    assert calls[6]["body"]["passed"] is True
    assert calls[6]["body"]["s_standard"] == 0.85


def test_token_only_defaults_to_public_url_and_post_trial_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APIN_FLYWHEEL_URL", raising=False)
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN", "apfw_contributor_tok")

    assert flywheel.configured() is True
    calls: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=10.0):
        calls.append({
            "url": req.full_url,
            "auth": req.get_header("Authorization"),
            "body": json.loads(req.data.decode("utf-8")) if req.data else None,
        })
        return _FakeResponse({"ok": True, "node": {"id": "A4:r1:T0002"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    resp = flywheel.post_trial_row(
        {
            "trial_id": "T0002",
            "lane": "A4",
            "hypothesis": "Try sinh warp",
            "decision": "keep",
            "speedup": 1.27,
            "yardstick": "A4-0123456789ab",
            "soft_min_eff": 0.0008,
            "dims": [6, 20],
            "candidate_sha": "abc123",
            "timestamp": "2026-11-22T00:00:00+00:00",
        },
        run_id="r1",
        parent_id="A4:r1:T0001",
    )
    assert resp is not None
    assert calls[0]["url"] == f"{flywheel.DEFAULT_PUBLIC_URL}/api/nodes"
    assert calls[0]["auth"] == "Bearer apfw_contributor_tok"
    assert calls[0]["body"]["id"] == "A4:r1:T0002"
    assert calls[0]["body"]["parent_id"] == "A4:r1:T0001"
    assert calls[0]["body"]["verified"] == 0
    # The ledger's speed-up is posted as the author's claim; only a verifier posts verified_speedup.
    assert calls[0]["body"]["claimed_speedup"] == 1.27 and calls[0]["body"]["yardstick"] == "A4-0123456789ab"
    assert "speedup" not in calls[0]["body"] and "verified_speedup" not in calls[0]["body"]
    assert calls[0]["body"]["soft_min_eff"] == 0.0008


def test_cli_claim_and_release_report_next_step(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """`apin autoresearch claim/release` wrap the claim ledger and say what to do next."""
    from harness import cli

    seen: dict[str, Any] = {}

    def fake_claim(task_id, lane, agent, summary="", ttl_minutes=60, **_):
        seen["claim"] = (task_id, lane, agent, summary, ttl_minutes)
        return {"claim": {"id": "c-1", "expires_at": "2026-11-23T01:00:00Z"}}

    monkeypatch.setattr(flywheel, "claim_task", fake_claim)
    monkeypatch.setattr(flywheel, "release_claim", lambda claim_id, status="done", **_: {"claim": {"id": claim_id, "status": status}})

    assert cli.main(["autoresearch", "claim", "--task", "a1-heavy-tail-robust-fisher", "--lane", "A1", "--agent", "me", "--summary", "MAD scale"]) == 0
    assert seen["claim"] == ("a1-heavy-tail-robust-fisher", "A1", "me", "MAD scale", 60)
    out = capsys.readouterr().out
    assert "2026-11-23T01:00:00Z" in out and "release --claim c-1" in out

    assert cli.main(["autoresearch", "release", "--claim", "c-1", "--status", "abandoned"]) == 0
    assert "abandoned" in capsys.readouterr().out

    def taken(*_, **__):
        raise flywheel.FlywheelError("conflict", status=409)

    monkeypatch.setattr(flywheel, "claim_task", taken)
    assert cli.main(["autoresearch", "claim", "--task", "t", "--lane", "A1", "--agent", "me"]) == 1
    assert "already claimed" in capsys.readouterr().err

    monkeypatch.setattr(flywheel, "claim_task", lambda *_, **__: None)
    assert cli.main(["autoresearch", "claim", "--task", "t", "--lane", "A1", "--agent", "me"]) == 1
    assert "APIN_FLYWHEEL_TOKEN" in capsys.readouterr().err
