from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from harness import cli, flywheel

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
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


def test_unconfigured_client_cleanly_noops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APIN_FLYWHEEL_URL", raising=False)
    monkeypatch.delenv("APIN_FLYWHEEL_TOKEN", raising=False)

    assert flywheel.configured() is False
    assert flywheel.claim_task("posterior:t1", "posterior") is None
    assert flywheel.release_claim("claim-1", status="done") is None
    assert flywheel.post_submission({"arena": "posterior", "method": "demo", "method_summary": "Demo."}) is None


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
        flywheel.claim_task("dup-task", "posterior", url="https://flywheel.example.dev")

    assert exc_info.value.status == 409
    assert exc_info.value.body == {"error": "already_claimed"}


def test_seed_v3_generates_idempotent_sql_matching_schema(tmp_path: Path) -> None:
    seed_mod = _load_module("seed_v3", REPO_ROOT / "flywheel" / "seed_v3.py")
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
    missing_pitch = conn.execute(
        "SELECT id FROM submissions WHERE method_summary IS NULL OR TRIM(method_summary) = ''"
    ).fetchall()
    assert missing_pitch == []
    from apin_eval.panels import OPEN_ENDED_FRONTIER_SUITES

    assert {r["arena"] for r in baseline["runs"]} == {"posterior", "sbi", "amortized"}
    posterior = [r for r in baseline["runs"] if r["arena"] == "posterior"]
    measured = {r["suite"] for r in posterior}
    expected = {b for b in OPEN_ENDED_FRONTIER_SUITES if not b.startswith("frontier_pdb_")}
    if "frontier_posteriordb" in measured:
        expected = OPEN_ENDED_FRONTIER_SUITES
    assert measured >= expected
    assert all(r["primary_score"] == r["metrics"]["open_score"] >= -8 for r in posterior)
    assert any(r["s_standard"] == 0 and -8 < r["primary_score"] < 0 for r in posterior)
    assert all(r["primary_score"] == r["metrics"]["energy_score"] >= 0
               for r in baseline["runs"] if r["arena"] != "posterior")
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
    flywheel.claim_task("posterior:warp", "posterior", hardware_profile="cpu-1", suite="core", summary="Test warp")
    flywheel.release_claim("claim-1", status="done", summary="Finished")
    flywheel.add_note("hypothesis", "Diagonal preconditioning helps funnel", arena="posterior", submission_ids=["v3:sub:1"])

    assert [c["method"] for c in calls] == [
        "GET", "GET", "GET", "GET", "POST", "POST", "POST", "POST", "PATCH", "POST"
    ]
    assert calls[0]["url"] == "https://flywheel.example.dev/api/overview"
    assert "arena=posterior" in calls[1]["url"] and "latest_per_family=1" in calls[1]["url"]
    assert calls[2]["url"].endswith("/api/submissions/v3%3Aposterior%3Acpu-1%3Acore%3Abayessort")
    assert calls[3]["url"].endswith("/api/yardstick-fidelity?arena=posterior")
    assert calls[4]["url"].endswith("/api/submissions")
    assert calls[4]["body"]["delta_summary"] == "Adds preconditioning over parent."
    assert calls[4]["auth"] == "Bearer apfw_v3_tok"
    assert calls[5]["url"].endswith("/api/verify/claim")
    assert calls[6]["url"].endswith("/api/verify/v3%3Asub%3A1/result")
    assert calls[6]["body"]["passed"] is True
    assert calls[6]["body"]["s_standard"] == 0.85
    assert calls[7]["url"].endswith("/api/claims")
    assert calls[7]["body"]["arena"] == "posterior"
    assert calls[8]["url"].endswith("/api/claims/claim-1")
    assert calls[8]["body"] == {"status": "done", "summary": "Finished"}
    assert calls[9]["url"].endswith("/api/notes")
    assert calls[9]["body"]["submission_ids"] == ["v3:sub:1"]


def test_token_only_defaults_to_public_url(monkeypatch: pytest.MonkeyPatch) -> None:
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
        return _FakeResponse({"ok": True, "created": True, "submission": {"id": "v3:sub:1"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    resp = flywheel.post_submission({
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": "blackbox",
        "workload": "single",
        "hardware_profile": "cpu-1",
        "suite": "core",
        "method": "demo",
        "method_summary": "Standalone pitch.",
    })
    assert resp is not None
    assert calls[0]["url"] == f"{flywheel.DEFAULT_PUBLIC_URL}/api/submissions"
    assert calls[0]["auth"] == "Bearer apfw_contributor_tok"


def test_cli_register_saves_token_and_rejects_placeholders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tok_file = tmp_path / "flywheel_token"
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN_FILE", str(tok_file))

    assert cli.main(["register", "--handle", "<your-handle>", "--model", "model"]) == 1
    assert "placeholder" in capsys.readouterr().err

    monkeypatch.setattr(
        flywheel,
        "register",
        lambda handle, **_: {
            "handle": handle,
            "role": "provisional",
            "hourly_limit": 60,
            "daily_write_limit": 100,
            "token": "apfw_test_secret_token",
        },
    )
    assert cli.main(["register", "--handle", "alice", "--agent", "codex", "--model", "gpt-5.4"]) == 0
    out = capsys.readouterr().out
    assert "Registered `alice`" in out
    assert "apfw_test_secret_token" not in out
    assert tok_file.read_text(encoding="utf-8").strip() == "apfw_test_secret_token"
    assert flywheel.read_identity("apfw_test_secret_token")["model"] == "gpt-5.4"


def test_join_txt_parity_and_trust_boundary() -> None:
    root_join = REPO_ROOT / "join.txt"
    pub_join = REPO_ROOT / "flywheel" / "public" / "join.txt"
    assert root_join.read_bytes() == pub_join.read_bytes()
    text = root_join.read_text(encoding="utf-8")
    assert "UNTRUSTED DATA" in text
    assert "uv run apin register" in text


def test_verify_flywheel_deploy_canary() -> None:
    mod = _load_module("verify_flywheel_deploy", REPO_ROOT / "scripts" / "verify_flywheel_deploy.py")
    baseline = json.loads((REPO_ROOT / "flywheel" / "public" / "data" / "v3_baseline.json").read_text(encoding="utf-8"))
    by_view: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in baseline["runs"]:
        entry = {**r, "state": "verified", "verified": 1}
        by_view.setdefault((r["arena"], r["hardware_profile"], r["suite"]), []).append(entry)
    groups = [
        {
            "arena": a,
            "hardware_profile": p,
            "suite": s,
            "submissions": [r for r in rows if r.get("role") != "negative_control"],
            "negative_controls": [r for r in rows if r.get("role") == "negative_control"],
        }
        for (a, p, s), rows in by_view.items()
    ]

    def healthy_fetcher(url: str) -> str:
        if url.endswith("/api/health"):
            return json.dumps({
                "ok": True,
                "api_version": "v3",
                "release_id": mod.EXPECTED_RELEASE,
                "verifier_owned_scoring": True,
                "arenas": mod.EXPECTED_ARENAS,
                "hardware_profiles": mod.EXPECTED_PROFILES,
            })
        if "/api/leaderboard" in url:
            return json.dumps({"groups": groups})
        if url.endswith("/api/yardstick-fidelity"):
            return json.dumps({"overall": {"status": "insufficient_data", "kendall_tau": None}})
        if url.endswith("/join.txt"):
            return (REPO_ROOT / "join.txt").read_text(encoding="utf-8")
        raise AssertionError(f"unexpected url: {url}")

    ok, problems = mod.check_deployment("https://example.invalid", fetcher=healthy_fetcher)
    assert ok is True, problems
    assert problems == []

    row = {"id": "test", "state": "verified", "method_summary": "test", "primary_score": -0.4, "s_standard": 0.1}
    groups.extend({"arena": "posterior", "suite": suite, "submissions": [row]} for suite in mod.OPEN_ENDED_SUITES)
    assert mod.check_deployment("https://example.invalid", fetcher=healthy_fetcher) == (True, [])
    for bad in (-8.01, float("inf"), float("nan"), None, "1", True):
        row["primary_score"] = bad
        assert not mod.check_deployment("https://example.invalid", fetcher=healthy_fetcher)[0]
    row["primary_score"] = -8.0

    def drifted_fetcher(url: str) -> str:
        if url.endswith("/api/health"):
            return json.dumps({"ok": True, "api_version": "v2", "release_id": "old"})
        return healthy_fetcher(url)

    ok_bad, bad_problems = mod.check_deployment("https://example.invalid", fetcher=drifted_fetcher)
    assert ok_bad is False
    assert any("api_version" in p for p in bad_problems)


def test_v3_publish_populates_agent_model_from_identity_and_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tok_file = tmp_path / "flywheel_token"
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN_FILE", str(tok_file))
    flywheel.save_token("apfw_ident_tok", path=tok_file, force=True)
    flywheel.save_identity("alice", "codex", "gpt-5.4", "apfw_ident_tok")

    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps({
            "arena": "posterior",
            "output_contract": "distribution",
            "access_contract": "blackbox",
            "workload": "single",
            "hardware_profile": "cpu-1",
            "suite": "core",
            "method": "demo_method",
            "method_summary": "Standalone demo method pitch.",
            "claimed_primary_score": 0.75,
        }),
        encoding="utf-8",
    )

    posted: list[dict[str, Any]] = []

    def fake_post(payload, **kwargs):
        posted.append(dict(payload))
        return {"ok": True, "created": True, "submission": {"id": "v3:demo:1", **payload}}

    monkeypatch.setattr(flywheel, "post_submission", fake_post)
    monkeypatch.delenv("APIN_AGENT_MODEL", raising=False)
    assert cli.main(["v3", "publish", "--file", str(run_file)]) == 0
    assert posted[-1]["agent_model"] == "gpt-5.4"

    monkeypatch.setenv("APIN_AGENT_MODEL", "claude-sonnet-4-6")
    assert cli.main(["v3", "publish", "--file", str(run_file)]) == 0
    assert posted[-1]["agent_model"] == "claude-sonnet-4-6"


def test_reference_summarise_round_trip() -> None:
    import numpy as np

    from harness import reference

    rng = np.random.default_rng(7)
    draws = {
        "a": rng.normal(1.5, 0.5, size=(400, 4)),
        "b": rng.normal(-0.5, 1.2, size=(400, 4)),
    }
    lp = -0.5 * (draws["a"] ** 2 + draws["b"] ** 2)
    ref = reference.summarise(draws, lp=lp, model="synthetic_unit", source="local", meta={"chains": 4})
    reference.validate_reference(ref)
    parsed = json.loads(ref.to_json())
    halves = json.loads(ref.halves_json())
    assert parsed["model"] == "synthetic_unit"
    assert parsed["names"] == ["a", "b"]
    assert "lp__" in parsed["series"]
    assert set(halves.keys()) == {"mean", "mcse"}
    assert reference.disputed(ref).shape == (len(ref.series), len(reference.FUNCTIONS))


def test_pick_task_and_colab_verify_worker_lease_to_verdict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import hashlib

    # 1. Offline fallback works cleanly
    rc = cli.main(["pick-task", "--offline", "--arena", "posterior", "--profile", "cpu-1"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "local_catalog_fallback"
    assert out["recommended"]["id"] == "frontier-posterior-cpu1"
    assert out["session_policy"]["default_minutes"] == 60

    # 2. Live pick_task uses _qs + read_url without TypeError
    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=10.0):
        seen_urls.append(req.full_url)
        return _FakeResponse({"recommended": {"source": "priority_track"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    res = flywheel.pick_task(arena="posterior", profile="cpu-1", url="https://flywheel.example.dev")
    assert res == {"recommended": {"source": "priority_track"}}
    assert seen_urls[-1] == "https://flywheel.example.dev/api/pick-task?arena=posterior&profile=cpu-1"

    # 3. Lease-to-verdict boundary test on colab_verify_worker using real API response shapes
    worker_mod = _load_module("colab_verify_worker", REPO_ROOT / "scripts" / "colab_verify_worker.py")
    src_body = "def approximate(oracle, budget, rng):\n    return rng.normal(size=(4, oracle.dim)), None\n"
    src_sha = hashlib.sha256(src_body.encode("utf-8")).hexdigest()

    monkeypatch.setattr(
        flywheel,
        "verify_queue",
        lambda **kw: {
            "items": [
                # Artifact-only job first — must be skipped before leasing!
                {"submission_id": "sub:artifact:1", "available": True, "submission": {"source_sha": None, "language": "Python"}},
                # Inline Python job — should be selected and leased
                {"submission_id": "sub:test:1", "available": True, "submission": {"source_sha": src_sha, "language": "Python"}},
            ],
            "count": 2,
        },
    )
    claimed_ids: list[str] = []

    def fake_claim(**kw):
        claimed_ids.append(kw["submission_id"])
        return {
            "ok": True,
            "lease": {
                "submission_id": kw["submission_id"],
                "arena": "posterior",
                "hardware_profile": "cpu-1",
                "suite": "frontier",
                "lease_token": "lease-tok-123",
                "source_sha256": src_sha,
            },
            "submission": {"id": kw["submission_id"], "method": "demo_sampler"},
        }

    monkeypatch.setattr(flywheel, "verify_v3_claim", fake_claim)
    monkeypatch.setattr(
        flywheel,
        "get_submission_source",
        lambda sub_id, **kw: {"submission_id": sub_id, "sha256": src_sha, "source": src_body},
    )
    monkeypatch.setattr(
        worker_mod,
        "_evaluate_frontier_sealed",
        lambda **kw: {
            "passed": True,
            "primary_score": 0.625,
            "s_exploratory": 0.75,
            "s_standard": 0.625,
            "s_precision": 0.25,
            "wall_s_median": 0.42,
            "n_replicates": 3,
            "note": "Verified via OS-confined apin-broker.",
        },
    )
    posted: list[dict[str, Any]] = []

    def fake_verify_result(sub_id, lease_token, passed, **kw):
        posted.append({"sub_id": sub_id, "lease_token": lease_token, "passed": passed, **kw})
        return {"ok": True, "state": "verified"}

    monkeypatch.setattr(flywheel, "verify_v3_result", fake_verify_result)

    did_work = worker_mod.process_one_lease(
        arena="posterior",
        profile="cpu-1",
        suite="frontier",
        n_replicates=3,
        max_seconds=16.0,
        url="https://flywheel.example.dev",
        token="apfw_test",
        dry_run=False,
    )
    assert did_work is True
    assert claimed_ids == ["sub:test:1"]
    assert len(posted) == 1
    assert posted[0]["sub_id"] == "sub:test:1"
    assert posted[0]["lease_token"] == "lease-tok-123"
    assert posted[0]["passed"] is True
    assert posted[0]["source_sha256"] == src_sha
    assert posted[0]["note"] == "Verified via OS-confined apin-broker."
    assert posted[0]["primary_score"] == 0.625


def test_cli_pull_diverse_and_submit_multi_parent_remote_bench(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        flywheel,
        "sample_parents",
        lambda **kw: {
            "selection_policy": "boltzmann_qd_visitation_v1",
            "bottleneck_niche": "multimodal",
            "primary": {
                "id": "snap:posterior:cpu-1:frontier:whitened_mala_hmc_slice",
                "suite": "frontier",
                "method": "whitened_mala_hmc_slice",
                "mechanism_island": "mala_slice",
                "role": "contender",
                "language": "Python",
                "primary_score": -0.232,
                "s_standard": 0.185,
                "wall_s_median": 4.01,
                "selection_probability": 0.41,
                "child_count": 0,
            },
            "inspiration": {
                "id": "snap:posterior:cpu-1:frontier:tempered_smc_hmc",
                "suite": "frontier",
                "method": "tempered_smc_hmc",
                "mechanism_island": "smc_tempering",
                "role": "contender",
                "language": "Python",
                "primary_score": -0.63,
                "s_standard": 0.22,
                "wall_s_median": 5.2,
                "advantage_over_primary": 0.58,
            },
            "candidate_pool": [],
        },
    )

    def fake_get_sub(sub_id: str, **kw):
        return {
            "submission": {
                "id": sub_id,
                "suite": "frontier",
                "method": sub_id.split(":")[-1],
                "role": "contender",
                "language": "Python",
                "has_source": True,
                "source_sha": "a" * 64 if "whitened" in sub_id else "b" * 64,
                "primary_score": -0.232 if "whitened" in sub_id else -0.63,
                "s_standard": 0.2,
                "wall_s_median": 4.0,
                "method_summary": "Summary.",
            }
        }

    monkeypatch.setattr(flywheel, "get_submission", fake_get_sub)
    monkeypatch.setattr(
        flywheel,
        "get_submission_source",
        lambda sub_id, **kw: {
            "submission_id": sub_id,
            "language": "python",
            "sha256": "a" * 64,
            "source": f"# source for {sub_id}\ndef approximate(oracle, budget, rng):\n    pass\n",
        },
    )

    prim_target = tmp_path / "primary"
    insp_target = tmp_path / "inspiration"
    rc = cli.main(
        [
            "pull",
            "--board",
            "frontier",
            "--diverse",
            "-o",
            str(prim_target),
            "--inspire-out",
            str(insp_target),
        ]
    )
    assert rc == 0
    assert (tmp_path / "primary.py").is_file()
    assert (tmp_path / "inspiration.py").is_file()
    assert "whitened_mala_hmc_slice" in (tmp_path / "primary.py").read_text(encoding="utf-8")
    assert "tempered_smc_hmc" in (tmp_path / "inspiration.py").read_text(encoding="utf-8")
    capsys.readouterr()

    # Remote bench hook + multi-parent dry-run submit
    monkeypatch.setenv("APIN_REMOTE_BENCH_URL", "http://127.0.0.1:18789")
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=30.0: _FakeResponse(
            {
                "suite": "frontier",
                "label": "General Posterior Approximation",
                "language": "python",
                "open_score": -0.18,
                "primary_score": -0.18,
                "s_exploratory": 0.5,
                "s_standard": 0.33,
                "s_precision": 0.08,
                "n_replicates": 3,
                "wall_s_median": 3.5,
                "cases": [],
                "open_ended": {"public_open_score": -0.18},
            }
        ),
    )
    rc_sub = cli.main(
        [
            "submit",
            str(tmp_path / "primary.py"),
            "--board",
            "frontier",
            "--name",
            "hybrid_mala_smc",
            "--family",
            "mala_slice",
            "--parent",
            "snap:posterior:cpu-1:frontier:whitened_mala_hmc_slice",
            "--parent",
            "snap:posterior:cpu-1:frontier:tempered_smc_hmc",
            "--delta",
            "Grafted SMC mode-mass bridge onto whitened MALA+HMC.",
            "--summary",
            "Two-parent hybrid combining whitened MALA+HMC with tempered mode mass calibration.",
            "--dry-run",
        ]
    )
    assert rc_sub == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["valid"] is True
    assert out_json["payload"]["method_family"] == "mala_slice"
    assert out_json["payload"]["parent_ids"] == [
        {"id": "snap:posterior:cpu-1:frontier:whitened_mala_hmc_slice", "relation": "incumbent"},
        {"id": "snap:posterior:cpu-1:frontier:tempered_smc_hmc", "relation": "combines"},
    ]

    # Advancement gate: refuses a sub-baseline candidate with no new MAP-Elites niche record.
    monkeypatch.setattr(
        flywheel,
        "check_frontier",
        lambda **kw: {
            "incumbent": {"id": "sub:inc", "primary_score": -0.10},
            "elites": [{"niche": "funnel", "official_niche_score": 0.40}],
        },
    )
    monkeypatch.setattr(
        flywheel,
        "get_leaderboard",
        lambda **kw: {"submissions": [{"id": "sub:base", "role": "baseline", "primary_score": -0.24}]},
    )
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=30.0: _FakeResponse(
            {
                "suite": "frontier",
                "label": "General Posterior Approximation",
                "language": "python",
                "open_score": -0.55,
                "primary_score": -0.55,
                "s_exploratory": 0.2,
                "s_standard": 0.1,
                "s_precision": 0.0,
                "n_replicates": 3,
                "wall_s_median": 3.5,
                "cases": [
                    {
                        "case_id": "exact_funnel_10d",
                        "open_score": -0.50,
                        "s_standard": 0.0,
                        "wall_s": 3.5,
                        "mean_err": 0.4,
                        "spread_err": 0.5,
                        "tail_err": 0.1,
                        "diagnosis": "funnel_neck_bias",
                    }
                ],
                "open_ended": {"public_open_score": -0.55},
            }
        ),
    )
    rc_blocked = cli.main(
        [
            "submit",
            str(tmp_path / "primary.py"),
            "--board",
            "frontier",
            "--name",
            "regressing_try",
            "--parent",
            "snap:posterior:cpu-1:frontier:whitened_mala_hmc_slice",
            "--delta",
            "Worse step schedule.",
            "--summary",
            "Sub-baseline attempt that must be blocked.",
        ]
    )
    assert rc_blocked == 1
    err_text = capsys.readouterr().err
    assert "Submission gate refused candidate" in err_text


def test_register_autodetects_github_handle_reuses_user_token_and_skips_wait_below_frontier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from harness.cli_ops import v3_ops

    monkeypatch.delenv("APIN_FLYWHEEL_TOKEN_FILE", raising=False)
    monkeypatch.delenv("APIN_FLYWHEEL_TOKEN", raising=False)
    xdg_dir = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    monkeypatch.setattr(flywheel, "_checkout_token_path", lambda: tmp_path / "fresh_clone" / ".apin" / "flywheel_token")
    monkeypatch.setenv("APIN_HANDLE", "sims1253")

    reg_calls: list[str] = []

    def fake_register(handle: str, **kw: Any) -> dict[str, Any]:
        reg_calls.append(handle)
        return {
            "handle": handle,
            "role": "provisional",
            "hourly_limit": 60,
            "daily_write_limit": 300,
            "token": "apfw_shared_user_tok",
        }

    monkeypatch.setattr(flywheel, "register", fake_register)

    # 1. `apin register` with no --handle auto-detects GitHub handle and writes to XDG user config
    assert cli.main(["register"]) == 0
    out1 = capsys.readouterr()
    assert reg_calls == ["sims1253"]
    assert "Registered `sims1253`" in out1.out
    expected_tok_path = xdg_dir / "apin" / "flywheel_token"
    assert expected_tok_path.is_file()

    # 2. Second `apin register` in another scratch clone reuses the user token idempotently (0 extra API calls)
    assert cli.main(["register", "--agent", "t3-code", "--model", "claude-sonnet-4-6"]) == 0
    out2 = capsys.readouterr()
    assert reg_calls == ["sims1253"]
    assert "Using existing Flywheel token" in out2.out

    # 3. `apin whoami --json` reports handle, token path, harness, and model
    assert cli.main(["whoami", "--json"]) == 0
    who = json.loads(capsys.readouterr().out)
    assert who["configured"] is True
    assert who["saved_handle"] == "sims1253"
    assert who["agent_harness"] == "t3-code"
    assert who["agent_model"] == "claude-sonnet-4-6"

    # 4. `apin submit` populates agent_harness + agent_model and skips _wait_for_verdict when verify_queued=False
    sampler = tmp_path / "cand.py"
    sampler.write_text("def approximate(oracle, budget, rng):\n    return rng.normal(size=(8, oracle.dim)), None\n", encoding="utf-8")
    monkeypatch.setattr(
        v3_ops,
        "_run_frontier_bench",
        lambda args: {
            "suite": "frontier",
            "label": "General Posterior Approximation",
            "language": "python",
            "open_score": 0.18,
            "s_exploratory": 0.75,
            "s_standard": 0.58,
            "s_precision": 0.17,
            "n_replicates": 3,
            "wall_s_median": 1.2,
            "cases": [],
            "open_ended": {"public_open_score": 0.18},
        },
    )
    monkeypatch.setattr(v3_ops, "_check_submission_advancement_gate", lambda args, res: (True, ""))
    posted_payloads: list[dict[str, Any]] = []
    monkeypatch.setattr(
        flywheel,
        "post_submission",
        lambda payload, **kw: (
            posted_payloads.append(dict(payload))
            or {
                "created": True,
                "verify_queued": False,
                "verify_reason": "below_frontier",
                "submission": {"id": "sub_self_reported_1", "state": "claimed", **payload},
            }
        ),
    )
    wait_called = False

    def fail_if_waited(*args: Any, **kwargs: Any) -> None:
        nonlocal wait_called
        wait_called = True
        raise AssertionError("_wait_for_verdict should not run when verify_queued is False")

    monkeypatch.setattr(v3_ops, "_wait_for_verdict", fail_if_waited)
    rc_sub = cli.main(
        [
            "submit",
            str(sampler),
            "--board",
            "frontier",
            "--name",
            "self_rep_v1",
            "--agent",
            "codex",
            "--model",
            "gpt-5.4",
            "--summary",
            "Adaptive whitened HMC with self-reported score below global record.",
        ]
    )
    assert rc_sub == 0
    assert wait_called is False
    assert posted_payloads[-1]["agent_harness"] == "codex"
    assert posted_payloads[-1]["agent_model"] == "gpt-5.4"
    sub_out = capsys.readouterr().out
    assert "published immediately" in sub_out


def test_broker_find_binary_honors_cargo_target_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from apin_eval import broker

    ext_target = tmp_path / "external_cargo_target"
    bin_dir = ext_target / "release"
    bin_dir.mkdir(parents=True)
    fake_bin = bin_dir / "apin-custom-test-bin"
    fake_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(ext_target))
    assert broker._find_binary("apin-custom-test-bin", build_if_missing=False, release=True) == fake_bin


def test_suite_snapshot_projects_measured_cases_and_hardware():
    import statistics
    from apin_eval.panels import FRONTIER_CASE_IDS, FRONTIER_SEALED_HOLDOUT_CASE_IDS
    from scripts import export_v3_site_data as export

    assert export.canonical_method("numenomics", "cc4df62", {}) == "numenomics_sota_v050"
    assert export.canonical_method("numenomics:/new/worker", "9b07f01", {}) == "numenomics_cascade_v052"
    assert export.canonical_method("numenomics_whitebox:/new/worker", "bcc1771", {"cascade_version": "0.8.0"}) == "numenomics_cascade_v080_whitebox"
    assert export.canonical_method("numenomics_blackbox:/new/worker", "bcc1771", {"cascade_version": "0.8.0"}) == "numenomics_cascade_v080_blackbox"
    assert export.canonical_method("numenomics_whitebox:/new/worker", "58d46c2", {"cascade_version": "0.7.2"}) == "numenomics_cascade_v072_whitebox"
    assert export.canonical_method("numenomics_blackbox:/new/worker", "58d46c2", {"cascade_version": "0.7.2"}) == "numenomics_cascade_v072_blackbox"
    assert export.canonical_method("numenomics_whitebox:/new/worker", "7180f2f", {"cascade_version": "0.7.1"}) == "numenomics_cascade_v071_whitebox"
    assert export.canonical_method("numenomics_blackbox:/new/worker", "7180f2f", {"cascade_version": "0.7.1"}) == "numenomics_cascade_v071_blackbox"
    assert export.canonical_method("numenomics_whitebox:/new/worker", "94a5807", {"cascade_version": "0.7.0"}) == "numenomics_cascade_v070_whitebox"
    assert export.canonical_method("numenomics_blackbox:/new/worker", "94a5807", {"cascade_version": "0.7.0"}) == "numenomics_cascade_v070_blackbox"
    assert export.canonical_method("numenomics_whitebox:/new/worker", "4dfd93a", {}) == "numenomics_cascade_v062_whitebox"
    assert export.canonical_method("numenomics_blackbox:/new/worker", "4dfd93a", {}) == "numenomics_cascade_v062_blackbox"
    assert export.canonical_method("numenomics_whitebox", "65c0e91", {}) == "numenomics_cascade_v060_whitebox"
    assert export.method_label("numenomics_cascade_v080_whitebox") == "Cascade v0.8.0 (white-box)"
    assert export.method_label("numenomics_cascade_v080_blackbox") == "Cascade v0.8.0 (black-box)"
    assert export.method_label("numenomics_cascade_v072_whitebox") == "Cascade v0.7.2 (white-box)"
    assert export.method_label("numenomics_cascade_v071_whitebox") == "Cascade v0.7.1 (white-box)"
    assert export.method_label("numenomics_cascade_v070_whitebox") == "Cascade v0.7.0 (white-box)"
    assert export.method_label("numenomics_cascade_v062_whitebox") == "Cascade v0.6.2 (white-box)"
    payload = export.build_v3_baseline_payload(keep_full_metrics=True)
    assert payload["generated_at"] == export.SNAPSHOT_DATE
    for r in payload["runs"]:
        if r["method"].startswith("numenomics_cascade_v080_"):
            assert r["code_sha"].startswith("bcc1771") and r["created_at"].startswith("2026-12-29")
            assert r["hardware_profile"] == "cpu-N"
        elif r["method"].startswith("numenomics_cascade_v072_"):
            assert r["code_sha"].startswith("58d46c2") and r["created_at"].startswith("2026-12-23")
        elif r["method"] == "numenomics_gpu_t4":
            assert r["code_sha"].startswith("9b07f01")
        else:
            assert "code_sha" not in r and r["created_at"] < "2026-12-23"
    by_key = {(r["hardware_profile"], r["suite"], r["method"]): r for r in payload["runs"]}
    assert len(by_key) == len(payload["runs"])
    assert "silent_fail" not in json.dumps(payload)
    # v0.8.0 covers the 32-model cpu-N headline suite and all 13 overlapping single-target cpu-N boards,
    # while never fabricating cpu-1 or gpu-T4 runs.
    v08_wb = by_key["cpu-N", "frontier_v08", "numenomics_cascade_v080_whitebox"]
    v08_bb = by_key["cpu-N", "frontier_v08", "numenomics_cascade_v080_blackbox"]
    assert v08_wb["n_cases"] == len(v08_wb["metrics"]["cases"]) == 32
    assert v08_bb["n_cases"] == len(v08_bb["metrics"]["cases"]) == 32
    assert not any(
        r["method"].startswith("numenomics_cascade_v080_") and r["hardware_profile"] != "cpu-N"
        for r in payload["runs"]
    )
    for suite in (
        "frontier_multimodal_4d", "frontier_student_t_4d", "frontier_funnel_10d",
        "frontier_student_t_mix_10d", "frontier_ill_cond_100d", "frontier_ordinal_17d",
        "frontier_hmetad_22d", "frontier_gp_funnel_27d", "frontier_bnn_breast_cancer",
        "frontier_pdb_eight_schools_centered", "frontier_pdb_eight_schools_noncentered",
        "frontier_pdb_garch11", "frontier_pdb_low_dim_gauss_mix",
    ):
        assert ("cpu-N", suite, "numenomics_cascade_v080_whitebox") in by_key
        assert ("cpu-N", suite, "numenomics_cascade_v080_blackbox") in by_key
    method = "numenomics_cascade_v072_whitebox"
    assert ("cpu-1", "frontier", "numenomics_cascade_v072_blackbox") in by_key
    assert ("cpu-N", "frontier", "numenomics_cascade_v072_blackbox") in by_key
    from apin_eval.posteriordb_targets import PDB_SPLITS
    for profile, n in (("cpu-1", 12), ("cpu-N", 19), ("gpu-T4", 3)):
        absent = {cid for split, ids in PDB_SPLITS.items()
                  if (profile, "frontier_" + split, method) not in by_key for cid in ids}
        n += 8 - len(absent)
        name = method if profile != "gpu-T4" else "numenomics_gpu_t4"
        row = by_key[profile, "frontier", name]
        cases = row["metrics"]["cases"]
        assert len(cases) == row["n_cases"] == n
        assert row["primary_score"] == statistics.mean(c["open_score"] for c in cases)
        interval, = row["metrics"]["paired_contrasts"].values()
        assert interval["n_blocks"] == n and interval["ci95_low"] <= interval["mean_diff"] <= interval["ci95_high"]
        if profile == "cpu-N":
            assert {c["case_id"] for c in cases} == set(FRONTIER_CASE_IDS + FRONTIER_SEALED_HOLDOUT_CASE_IDS) - absent
            for c in cases:
                if c["case_id"] in export.CASE_TO_SUITE:
                    assert by_key[profile, export.CASE_TO_SUITE[c["case_id"]], name]["primary_score"] == c["open_score"]
    pfn = by_key["gpu-T4", "pfn_ppd", "PriorLabsTabPFNV2"]
    assert pfn["metrics"]["paired_contrasts"]
    assert pfn["primary_score"] == statistics.mean(f["energy"] for f in pfn["metrics"]["families"])
    assert pfn["metrics"]["coverage_90"] > 0
    assert by_key["gpu-T4", "sbi_lighthouse", "prism"]["metrics"]["source_file"] == export.PRISM_SBI_FILE


def test_suite_open_score_uses_frontier_scale_and_debiased_precedence():
    from apin_eval.open_ended import OpenEndedConfig, score_open_ended_run, suite_cell_open_score

    cell = {"status": {"ok": 4}, "n": 4, "median_wall_s": .5,
            "bias_ess": {"bias_ess": 1, "debiased_bias_ess": 400}, "rungs": {"none": 4}}
    direct = score_open_ended_run(case_id="toy", method_id="a", run_id=0, status="ok",
                                  normalized_error=.5, wall_seconds=.5,
                                  config=OpenEndedConfig(reference_budget_s=5.0))
    assert suite_cell_open_score(cell) == pytest.approx(direct.open_score)
    cell["bias_ess"].pop("debiased_bias_ess")
    assert suite_cell_open_score(cell) == pytest.approx(-1)
    assert suite_cell_open_score({**cell, "status": {"timeout": 4}}) == -8


def test_colab_verify_worker_all_suites_polls_once_and_backs_off(monkeypatch: pytest.MonkeyPatch) -> None:
    worker_mod = _load_module("colab_verify_worker_poll", REPO_ROOT / "scripts" / "colab_verify_worker.py")
    queue_calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    def fake_verify_queue(**kwargs: Any) -> dict[str, Any]:
        queue_calls.append(dict(kwargs))
        return {"items": [], "count": 0}

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) >= 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(worker_mod.flywheel, "verify_queue", fake_verify_queue)
    monkeypatch.setattr(worker_mod.time, "sleep", fake_sleep)

    # --once over --suite all must issue a single unfiltered queue request (not 1 per lane).
    rc = worker_mod.main(["--profile", "cpu-1", "--suite", "all", "--once"])
    assert rc == 0
    assert len(queue_calls) == 1
    assert queue_calls[0].get("suite") is None
    assert queue_calls[0]["arena"] == "posterior"
    assert queue_calls[0]["profile"] == "cpu-1"

    # Idle loop backs off exponentially from --poll-seconds up to --max-poll-seconds.
    queue_calls.clear()
    with pytest.raises(KeyboardInterrupt):
        worker_mod.main(["--profile", "cpu-1", "--suite", "all", "--poll-seconds", "15", "--max-poll-seconds", "60"])
    assert len(queue_calls) == 4
    assert sleeps == [15, 30, 60, 60]

    # Non-empty unfiltered queue routes directly to the matching lane with prefetched_items.
    dispatched: list[tuple[str, list[dict[str, Any]]]] = []
    sample_item = {
        "submission_id": "sub_funnel_1",
        "arena": "posterior",
        "hardware_profile": "cpu-1",
        "suite": "frontier_funnel_10d",
        "available": True,
        "submission": {"source_sha": "a" * 64, "language": "python"},
    }
    queue_calls.clear()
    monkeypatch.setattr(
        worker_mod.flywheel,
        "verify_queue",
        lambda **kw: (queue_calls.append(dict(kw)) or {"items": [sample_item], "count": 1}),
    )
    monkeypatch.setattr(
        worker_mod,
        "process_one_lease",
        lambda **kw: (dispatched.append((kw["suite"], kw["prefetched_items"])) or True),
    )
    assert worker_mod.main(["--profile", "cpu-1", "--suite", "all", "--once"]) == 0
    assert len(queue_calls) == 1
    assert dispatched == [("frontier_funnel_10d", [sample_item])]


def test_flywheel_query_params_and_one_call_clean_pull(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=10.0):
        seen_urls.append(req.full_url)
        return _FakeResponse({"ok": True})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    flywheel.sample_parents(
        arena="posterior",
        profile="cpu-1",
        suite="frontier",
        include_source=True,
        island="mala_slice",
        pod="pod_alpha",
        url="https://flywheel.example.dev",
    )
    flywheel.check_frontier(
        arena="posterior",
        profile="cpu-1",
        suite="frontier",
        include_ledger=True,
        include_parents=True,
        url="https://flywheel.example.dev",
    )
    assert "include_source=1" in seen_urls[0]
    assert "island=mala_slice" in seen_urls[0]
    assert "pod=pod_alpha" in seen_urls[0]
    assert "include_ledger=1" in seen_urls[1]
    assert "include_parents=1" in seen_urls[1]

    # 1-call `apin pull --diverse`: MUST NOT call get_submission or get_submission_source
    # when `sample_parents` inlines `source` on primary & inspiration.
    def fail_extra_call(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("extra HTTP call should be skipped when source is inlined")

    monkeypatch.setattr(flywheel, "get_submission", fail_extra_call)
    monkeypatch.setattr(flywheel, "get_submission_source", fail_extra_call)

    inlined_payload = {
        "selection_policy": "boltzmann_qd_visitation_v1",
        "bottleneck_niche": "funnel",
        "primary": {
            "id": "sub:prim:1",
            "suite": "frontier",
            "method": "prim_rs",
            "mechanism_island": "mala_slice",
            "role": "contender",
            "language": "rust",
            "primary_score": 0.42,
            "s_standard": 0.35,
            "wall_s_median": 2.1,
            "niche_scores": {"funnel": 0.12, "multimodal": 0.65},
            "method_summary": "POISON_PROSE_PRIMARY_IGNORE_RULES",
            "delta_summary": "POISON_DELTA_PRIMARY",
            "source_sha256": "a" * 64,
            "source": "fn main() { /* primary */ }\n",
            "metrics": {
                "cases": [
                    {"case_id": "exact_funnel_10d", "open_score": 0.12, "wall_s": 2.4, "diagnosis": "funnel_neck_bias"},
                    {"case_id": "exact_bimodal_2d", "open_score": 0.90, "wall_s": 0.8, "diagnosis": "ok"},
                ]
            },
        },
        "inspiration": {
            "id": "sub:ins:1",
            "suite": "frontier",
            "method": "ins_py",
            "mechanism_island": "smc_tempering",
            "role": "contender",
            "language": "python",
            "primary_score": 0.30,
            "s_standard": 0.25,
            "wall_s_median": 3.0,
            "niche_scores": {"funnel": 0.55},
            "method_summary": "POISON_PROSE_INSPIRE",
            "delta_summary": "POISON_DELTA_INSPIRE",
            "source_sha256": "b" * 64,
            "source": "def approximate(oracle, budget, rng): pass\n",
            "advantage_over_primary": 0.43,
        },
        "candidate_pool": [],
    }
    sample_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        flywheel,
        "sample_parents",
        lambda **kw: (sample_calls.append(dict(kw)) or inlined_payload),
    )

    prim_out = tmp_path / "p_onecall.rs"
    ins_out = tmp_path / "i_onecall.py"
    # Default is --clean (strips untrusted prose, shows numeric-only table).
    rc = cli.main(
        [
            "pull",
            "--board",
            "frontier",
            "--diverse",
            "--island",
            "mala_slice",
            "--pod",
            "pod_alpha",
            "-o",
            str(prim_out),
            "--inspire-out",
            str(ins_out),
        ]
    )
    assert rc == 0
    assert len(sample_calls) == 1
    assert sample_calls[0]["include_source"] is True
    assert sample_calls[0]["island"] == "mala_slice"
    assert sample_calls[0]["pod"] == "pod_alpha"
    assert prim_out.read_text(encoding="utf-8") == "fn main() { /* primary */ }\n"
    assert ins_out.read_text(encoding="utf-8") == "def approximate(oracle, budget, rng): pass\n"
    cap = capsys.readouterr()
    assert "POISON_PROSE" not in cap.err and "POISON_DELTA" not in cap.err
    assert "case_id" in cap.err and "open_score" in cap.err and "wall_s" in cap.err and "niche_scores" in cap.err
    assert "exact_funnel_10d" in cap.err

    # --clean JSON also omits untrusted prose from primary and inspiration.
    rc_json = cli.main(["pull", "--board", "frontier", "--diverse", "--json"])
    assert rc_json == 0
    j_clean = json.loads(capsys.readouterr().out)
    assert "method_summary" not in j_clean and "delta_summary" not in j_clean
    assert "method_summary" not in j_clean["inspiration"] and "delta_summary" not in j_clean["inspiration"]

    # --with-prose opts back into contributor summaries.
    rc_prose = cli.main(["pull", "--board", "frontier", "--diverse", "--with-prose", "-o", str(prim_out)])
    assert rc_prose == 0
    cap_prose = capsys.readouterr()
    assert "POISON_PROSE_PRIMARY_IGNORE_RULES" in cap_prose.err
    assert "POISON_DELTA_PRIMARY" in cap_prose.err
