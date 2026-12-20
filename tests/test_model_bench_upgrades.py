"""Fast unit tests for Track 3 `harness/model_bench.py` upgrades.

Covers:
1. Effective-work generated-token `W` clock & exact integer `NanoUsd` split pricing
   (OpenAI, Anthropic, Gemini/separate-reasoning, proxy caps & reservations).
2. `LivePoolBudget` thread-safe slot reservation/settlement, cap enforcement,
   hot-editable USD override file, and Q1->Q4 marginal-gain collapse detection.
3. Clean amnesic workspace reset (`reset_worker_workspace`) and `clean_reset=True`
   campaign integration with persistent host-side `journal.jsonl`.
4. Uphill measurement-integrity guards (`snapshot_protected_hashes`,
   `verify_protected_hashes`, `should_trigger_fresh_salt_audit`).
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from harness.model_bench import (
    NANO_USD_PER_USD,
    LivePoolBudget,
    OfflineInferenceProxy,
    SplitPricing,
    parse_usage_payload,
    reset_worker_workspace,
    resolve_split_pricing,
    run_offline_campaign,
    should_trigger_fresh_salt_audit,
    snapshot_protected_hashes,
    usd_to_nano_usd,
    verify_protected_hashes,
)


class _ScriptedUsageUpstream:
    """Context manager running a loopback HTTP server that serves scripted usage payloads."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self._lock = threading.Lock()
        self.hits = 0

        owner = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                with owner._lock:
                    owner.hits += 1
                    idx = min(owner._idx, len(owner._responses) - 1)
                    payload = owner._responses[idx]
                    owner._idx += 1
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> _ScriptedUsageUpstream:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _post_chat(base_url: str, *, model: str = "test-model", max_tokens: int | None = 16, path: str = "/v1/chat/completions") -> tuple[int, dict[str, Any]]:
    payload: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Usage parsing, generated-token W clock, and exact integer NanoUsd pricing
# ---------------------------------------------------------------------------


def test_parse_usage_openai_anthropic_gemini_and_exact_nanousd() -> None:
    pricing = SplitPricing(
        uncached_input_per_mtok=2.00,
        cached_input_per_mtok=0.50,
        output_per_mtok=10.00,
        reasoning_per_mtok=20.00,
    )

    # OpenAI: cached is subset of prompt_tokens; reasoning_tokens is subset of completion_tokens
    oa = parse_usage_payload(
        {
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens": 60,
            "completion_tokens_details": {"reasoning_tokens": 40},
            "total_tokens": 160,
        }
    )
    assert oa is not None
    assert oa.prompt_tokens == 100
    assert oa.cached_prompt_tokens == 40
    assert oa.uncached_prompt_tokens == 60
    assert oa.completion_tokens == 60
    assert oa.reasoning_tokens == 40
    assert oa.generated_tokens == 60  # no double counting
    assert oa.reasoning_included_in_completion is True
    assert oa.total_tokens == 160
    oa_cost = pricing.compute_cost_nano_usd(
        uncached_prompt_tokens=oa.uncached_prompt_tokens,
        cached_prompt_tokens=oa.cached_prompt_tokens,
        completion_tokens=oa.completion_tokens,
        reasoning_tokens=oa.reasoning_tokens,
        reasoning_included_in_completion=oa.reasoning_included_in_completion,
    )
    # 60*2000 + 40*500 + 20*10000 + 40*20000 = 1_140_000
    assert oa_cost == 1_140_000

    # OpenAI Responses API variant
    oar = parse_usage_payload(
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 30},
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 20},
            "total_tokens": 150,
        }
    )
    assert oar is not None
    assert oar.uncached_prompt_tokens == 70
    assert oar.cached_prompt_tokens == 30
    assert oar.generated_tokens == 50
    assert oar.reasoning_tokens == 20
    assert oar.reasoning_included_in_completion is True

    # Anthropic: input_tokens excludes cache_read and cache_creation
    anth = parse_usage_payload(
        {
            "input_tokens": 20,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 10,
            "output_tokens": 50,
        }
    )
    assert anth is not None
    assert anth.uncached_prompt_tokens == 30
    assert anth.cached_prompt_tokens == 100
    assert anth.prompt_tokens == 130
    assert anth.completion_tokens == 50
    assert anth.reasoning_tokens == 0
    assert anth.generated_tokens == 50
    assert anth.total_tokens == 180
    anth_cost = pricing.compute_cost_nano_usd(
        uncached_prompt_tokens=anth.uncached_prompt_tokens,
        cached_prompt_tokens=anth.cached_prompt_tokens,
        completion_tokens=anth.completion_tokens,
        reasoning_tokens=anth.reasoning_tokens,
        reasoning_included_in_completion=anth.reasoning_included_in_completion,
    )
    # 30*2000 + 100*500 + 50*10000 = 610_000
    assert anth_cost == 610_000

    # Separate reasoning tokens (Gemini-style / sibling reasoning_tokens)
    gem = parse_usage_payload(
        {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 25,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 40,
            "totalTokenCount": 160,
        }
    )
    assert gem is not None
    assert gem.uncached_prompt_tokens == 75
    assert gem.cached_prompt_tokens == 25
    assert gem.completion_tokens == 20
    assert gem.reasoning_tokens == 40
    assert gem.generated_tokens == 60  # W = completion + reasoning
    assert gem.reasoning_included_in_completion is False
    gem_cost = pricing.compute_cost_nano_usd(
        uncached_prompt_tokens=gem.uncached_prompt_tokens,
        cached_prompt_tokens=gem.cached_prompt_tokens,
        completion_tokens=gem.completion_tokens,
        reasoning_tokens=gem.reasoning_tokens,
        reasoning_included_in_completion=gem.reasoning_included_in_completion,
    )
    # 75*2000 + 25*500 + 20*10000 + 40*20000 = 1_162_500
    assert gem_cost == 1_162_500

    # Sibling reasoning_tokens when total_tokens == prompt + completion + reasoning
    sep = parse_usage_payload(
        {
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "reasoning_tokens": 30,
            "total_tokens": 90,
        }
    )
    assert sep is not None
    assert sep.generated_tokens == 40
    assert sep.reasoning_included_in_completion is False

    # Zero float drift over 10,000 tiny accumulations
    tiny = SplitPricing(0.15, 0.075, 0.60, 0.60)
    acc = sum(tiny.compute_cost_nano_usd(uncached_prompt_tokens=1, cached_prompt_tokens=1, completion_tokens=1) for _ in range(10_000))
    assert isinstance(acc, int)
    # per call: 150 + 75 + 600 = 825 nanoUSD
    assert acc == 8_250_000

    assert usd_to_nano_usd(0.0001) == 100_000
    assert usd_to_nano_usd(1.5) == 1_500_000_000
    assert resolve_split_pricing("claude-sonnet-4-20250514").output_per_mtok == 15.00
    assert resolve_split_pricing("unknown-model-xyz", usd_per_1k_tokens=0.01).uncached_input_per_mtok == 10.00


def test_proxy_split_accounting_and_w_and_nanousd_caps() -> None:
    pricing = SplitPricing(
        uncached_input_per_mtok=2.00,
        cached_input_per_mtok=0.50,
        output_per_mtok=10.00,
        reasoning_per_mtok=20.00,
    )
    responses = [
        {
            "id": "oa-1",
            "usage": {
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens": 60,
                "completion_tokens_details": {"reasoning_tokens": 40},
                "total_tokens": 160,
            },
        },
        {
            "id": "anth-1",
            "usage": {
                "input_tokens": 20,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 10,
                "output_tokens": 50,
            },
        },
    ]

    with _ScriptedUsageUpstream(responses) as up:
        # 1. Mixed OpenAI + Anthropic accounting with exact NanoUsd & W cap
        with OfflineInferenceProxy(
            upstream_url=up.url,
            pinned_model_id="test-model",
            split_pricing=pricing,
            max_generated_tokens=110,
        ) as proxy:
            s1, _ = _post_chat(proxy.listen_url, max_tokens=50)
            assert s1 == 200
            assert proxy.stats.prompt_tokens == 100
            assert proxy.stats.cached_prompt_tokens == 40
            assert proxy.stats.uncached_prompt_tokens == 60
            assert proxy.stats.completion_tokens == 60
            assert proxy.stats.reasoning_tokens == 40
            assert proxy.stats.generated_tokens == 60
            assert proxy.stats.cost_nano_usd == 1_140_000
            assert proxy.stats.cost_usd == pytest.approx(1_140_000 / NANO_USD_PER_USD, abs=1e-12)

            s2, _ = _post_chat(proxy.listen_url, max_tokens=50, path="/v1/messages")
            assert s2 == 200
            assert proxy.stats.prompt_tokens == 230
            assert proxy.stats.cached_prompt_tokens == 140
            assert proxy.stats.uncached_prompt_tokens == 90
            assert proxy.stats.completion_tokens == 110
            assert proxy.stats.reasoning_tokens == 40
            assert proxy.stats.generated_tokens == 110
            assert proxy.stats.cost_nano_usd == 1_750_000
            assert proxy.stats.generated_token_cap_hit is True
            assert proxy.stats.over_budget is False

            # Next call blocked by W cap before hitting upstream
            hits_before = up.hits
            with pytest.raises(urllib.error.HTTPError) as exc:
                _post_chat(proxy.listen_url, max_tokens=10)
            assert exc.value.code == 429
            assert up.hits == hits_before

    # 2. Exact max_budget_nano_usd cap enforcement
    with _ScriptedUsageUpstream([responses[0]]) as up:
        with OfflineInferenceProxy(
            upstream_url=up.url,
            pinned_model_id="test-model",
            split_pricing=pricing,
            max_budget_nano_usd=1_500_000,
        ) as proxy:
            s1, _ = _post_chat(proxy.listen_url, max_tokens=50)
            assert s1 == 200
            assert proxy.stats.cost_nano_usd == 1_140_000
            # Remaining 360_000 nanoUSD; projected 50 output tokens costs 500_000 nanoUSD -> 429
            with pytest.raises(urllib.error.HTTPError) as exc:
                _post_chat(proxy.listen_url, max_tokens=50)
            assert exc.value.code == 429
            assert proxy.stats.budget_nano_usd_cap_hit is True
            assert proxy.stats.cost_cap_hit is True
            assert up.hits == 1


# ---------------------------------------------------------------------------
# 2. LivePoolBudget
# ---------------------------------------------------------------------------


def test_live_pool_budget_reservation_override_and_collapse(tmp_path: Path) -> None:
    override_file = tmp_path / "budget_override.txt"
    override_file.write_text("1.00\n", encoding="utf-8")

    pool = LivePoolBudget(
        max_budget_nano_usd=500_000_000,  # $0.50 base, overridden to $1.00
        budget_override_path=override_file,
        max_generated_tokens=1000,
        baseline_score=0.0,
    )
    assert pool.effective_cap_nano_usd == 1_000_000_000

    # Rolling slot reservation & cap enforcement
    assert pool.reserve_slot("s1", 250_000_000, estimated_generated_tokens=200) is True
    assert pool.reserve_slot("s2", 800_000_000, estimated_generated_tokens=100) is False
    assert pool.reserved_nano_usd == 250_000_000
    assert pool.remaining_nano_usd == 750_000_000
    with pytest.raises(ValueError):
        pool.reserve_slot("s1", 10)

    # Settle Q1 (+0.50 gain)
    rem = pool.settle_slot("s1", 200_000_000, actual_generated_tokens=150, score=0.50)
    assert rem == 800_000_000
    assert pool.spent_nano_usd == 200_000_000
    assert pool.spent_generated_tokens == 150
    assert pool.marginal_gain_ratio() is None  # not in Q4 yet

    # Release cancels reservation cleanly
    assert pool.reserve_slot("tmp", 100_000_000) is True
    pool.release_slot("tmp")
    assert pool.reserved_nano_usd == 0

    # Settle Q2, Q3, Q4 with flat progress -> collapse detected
    assert pool.reserve_slot("s2", 300_000_000) is True
    pool.settle_slot("s2", 300_000_000, score=0.60)
    assert pool.reserve_slot("s3", 250_000_000) is True
    pool.settle_slot("s3", 250_000_000, score=0.65)
    # Exactly at Q3/Q4 boundary (750M/1000M) with no Q4 eval yet -> must still be None
    assert pool.marginal_gain_ratio() is None
    assert pool.reserve_slot("s4", 200_000_000) is True
    pool.settle_slot("s4", 200_000_000, score=0.66)

    ratio = pool.marginal_gain_ratio()
    assert ratio is not None
    # Q1 gain = 0.50, Q4 gain = 0.01 -> ratio = 0.02 < 0.10
    assert ratio == pytest.approx(0.02, abs=1e-9)
    assert pool.is_late_budget_collapse(threshold=0.10) is True
    assert pool.is_late_budget_collapse(threshold=0.01) is False

    # Hot-edit override file lowers cap -> over_budget flips True without restart
    override_file.write_text("0.50\n", encoding="utf-8")
    assert pool.effective_cap_nano_usd == 500_000_000
    assert pool.over_budget is True
    assert pool.reserve_slot("after_cut", 1) is False

    # Garbage in override file preserves last valid override safely
    override_file.write_text("not-a-number\n", encoding="utf-8")
    assert pool.effective_cap_nano_usd == 500_000_000

    # Concurrent slot reservations never exceed cap
    conc_pool = LivePoolBudget(max_budget_nano_usd=500)
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda i: conc_pool.reserve_slot(f"c{i}", 100), range(16)))
    assert sum(1 for ok in results if ok) == 5
    assert conc_pool.reserved_nano_usd == 500


# ---------------------------------------------------------------------------
# 3. Clean amnesic workspace reset & journal persistence
# ---------------------------------------------------------------------------


def test_reset_worker_workspace_strips_history_and_preserves_public_eval(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    pub = ws / "public_eval"
    pub.mkdir()
    (pub / "cases.json").write_text('{"cases": []}', encoding="utf-8")
    (ws / "program.md").write_text("# Program\n", encoding="utf-8")
    (ws / "experiments.tsv").write_text("iter\tfamily\tscore\n1\thmca\t0.4\n", encoding="utf-8")
    (ws / "CONTINUATION_FEEDBACK.md").write_text("Try more families!\n", encoding="utf-8")
    (ws / "scratch_notes.md").write_text("failed idea\n", encoding="utf-8")
    (ws / "thoughts.txt").write_text("debugging log\n", encoding="utf-8")
    git_dir = ws / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (ws / "submission.py").write_text("# regressed\n", encoding="utf-8")

    # Outside target of a symlink at scratch.md must NEVER be touched
    outside = tmp_path / "outside.txt"
    outside.write_text("KEEP_ME", encoding="utf-8")
    (ws / "evil_link.md").symlink_to(outside)

    best_bytes = b"def approximate(oracle, budget, rng):\n    return None, None\n"
    info = reset_worker_workspace(
        ws,
        best_bytes,
        "submission.py",
        bottleneck_table=[
            {
                "case_id": "case_a",
                "score": 0.42,
                "open_ended_score": 0.55,
                "failure_diagnosis": "DO_NOT_LEAK_PROSE",
            }
        ],
        stretch_target=0.85,
    )

    assert not (ws / "experiments.tsv").exists()
    assert not (ws / "CONTINUATION_FEEDBACK.md").exists()
    assert not (ws / "scratch_notes.md").exists()
    assert not (ws / "thoughts.txt").exists()
    assert not (ws / ".git").exists()
    assert not (ws / "evil_link.md").exists()
    assert outside.read_text(encoding="utf-8") == "KEEP_ME"

    assert (ws / "public_eval" / "cases.json").read_text(encoding="utf-8") == '{"cases": []}'
    assert (ws / "program.md").read_text(encoding="utf-8") == "# Program\n"
    assert (ws / "submission.py").read_bytes() == best_bytes
    assert info["restored_sha256"] == hashlib.sha256(best_bytes).hexdigest()

    btsv = (ws / "BOTTLENECKS.tsv").read_text(encoding="utf-8")
    assert "case_a\t0.420000\t0.550000\t0.580000" in btsv
    assert "DO_NOT_LEAK_PROSE" not in btsv
    assert (ws / "TARGET.txt").read_text(encoding="utf-8").strip() == "0.850000"


def test_run_offline_campaign_clean_reset_and_host_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import harness.model_bench as mb

    s1 = "import numpy as np\ndef approximate(oracle, budget, rng):\n    return np.zeros((8, int(oracle.dim))), None\n"
    s2 = "import numpy as np\ndef approximate(oracle, budget, rng):\n    return np.ones((8, int(oracle.dim))), None\n"
    sha1 = hashlib.sha256(s1.encode("utf-8")).hexdigest()
    sha2 = hashlib.sha256(s2.encode("utf-8")).hexdigest()
    scores = {sha1: 0.40, sha2: 0.85}  # +0.45 jump triggers fresh-salt audit

    def _mk_eval(split_name: str, sub_b: bytes) -> dict[str, Any]:
        sha = hashlib.sha256(sub_b).hexdigest()
        val = scores.get(sha, 0.40)
        return {
            "split": split_name,
            "checkpoint_label": "final",
            "native_metric_name": "S_standard",
            "native_metric_value": val,
            "open_ended_score": val,
            "metric_direction": "higher_is_better",
            "eligibility": "eligible",
            "normalized_utility": val,
            "auarc": None,
            "failure_mode": None,
            "seed_panel_digest": f"seed-{split_name}",
            "per_case": [{"case_id": "c1", "score": val, "open_ended_score": val, "failure_diagnosis": "mode_drop"}],
            "eval_digest": f"ev-{split_name}-{sha[:8]}",
            "gate_failures": [],
            "deadline_truncated": False,
        }

    monkeypatch.setattr(mb, "_build_public_panel_cases", lambda rel: [])
    monkeypatch.setattr(mb, "_build_heldout_panel_cases", lambda rel, holdout_salt=None: (1, []))
    monkeypatch.setattr(
        mb,
        "_evaluate_captured_submission_split",
        lambda **kw: _mk_eval(str(kw["split"]), bytes(kw["submission_bytes"])),
    )
    monkeypatch.setattr(
        mb,
        "_evaluate_submission_on_sealed_public",
        lambda **kw: _mk_eval("public", bytes(kw["submission_bytes"])),
    )
    monkeypatch.setattr(
        mb,
        "_evaluate_submission_on_sealed_holdout",
        lambda **kw: _mk_eval("heldout", bytes(kw["submission_bytes"])),
    )

    journal_file = tmp_path / "host" / "journal.jsonl"
    agent_src = (
        "import json, os\nfrom pathlib import Path\n"
        f"S1 = {s1!r}\nS2 = {s2!r}\n"
        "t = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        "if t == 1:\n"
        "    Path('experiments.tsv').write_text('iter\\tfamily\\tscore\\n1\\tfam1\\t0.4\\n', encoding='utf-8')\n"
        "    Path('scratch.md').write_text('poisonous handoff note', encoding='utf-8')\n"
        "    Path('submission.py').write_text(S1, encoding='utf-8')\n"
        "    Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8')\n"
        "else:\n"
        "    assert os.environ.get('APIN_CLEAN_RESET') == '1'\n"
        "    assert not Path('experiments.tsv').exists()\n"
        "    assert not Path('CONTINUATION_FEEDBACK.md').exists()\n"
        "    assert not Path('scratch.md').exists()\n"
        "    assert Path('BOTTLENECKS.tsv').is_file()\n"
        "    assert 'mode_drop' not in Path('BOTTLENECKS.tsv').read_text(encoding='utf-8')\n"
        "    assert Path('TARGET.txt').is_file()\n"
        "    assert Path('submission.py').read_text(encoding='utf-8') == S1\n"
        "    Path('submission.py').write_text(S2, encoding='utf-8')\n"
        "    Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 2}), encoding='utf-8')\n"
    )
    res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-clean-reset-test",
        model="m-clean",
        agent_cmd=[sys.executable, "-c", agent_src],
        wall_cap_seconds=60.0,
        eval_cap=20,
        max_continuation_turns=2,
        min_budget_utilization=0.95,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
        clean_reset=True,
        journal_path=journal_file,
    )
    assert res["campaign"]["infra_status"] == "ok"
    assert res["campaign"]["continuation_turns"] == 2
    assert res["meta"]["clean_reset"] is True
    assert res["meta"]["journal_entries"] == 2
    assert res["meta"]["fresh_salt_audit_triggered"] is True

    lines = [json.loads(ln) for ln in journal_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["candidate_score"] == 0.40
    assert lines[1]["candidate_score"] == 0.85
    assert lines[1]["fresh_salt_audit_triggered"] is True


# ---------------------------------------------------------------------------
# 4. Uphill measurement-integrity guards
# ---------------------------------------------------------------------------


def test_uphill_protected_hashes_and_fresh_salt_audit(tmp_path: Path) -> None:
    for d in ("apin_eval", "harness", "models"):
        (tmp_path / d).mkdir()
    (tmp_path / "apin_eval" / "scorer.py").write_text("SCORE = 1\n", encoding="utf-8")
    (tmp_path / "harness" / "runner.py").write_text("RUN = 1\n", encoding="utf-8")
    (tmp_path / "models" / "spec.py").write_text("SPEC = 1\n", encoding="utf-8")
    cache_dir = tmp_path / "harness" / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "runner.cpython-312.pyc").write_bytes(b"\x00\x01")

    baseline = snapshot_protected_hashes(tmp_path)
    assert sorted(baseline.keys()) == [
        "apin_eval/scorer.py",
        "harness/runner.py",
        "models/spec.py",
    ]
    assert verify_protected_hashes(tmp_path, baseline) == []

    # Modify, add, delete
    (tmp_path / "apin_eval" / "scorer.py").write_text("SCORE = 999\n", encoding="utf-8")
    (tmp_path / "harness" / "injected.py").write_text("EVIL = True\n", encoding="utf-8")
    (tmp_path / "models" / "spec.py").unlink()
    violations = verify_protected_hashes(tmp_path, baseline)
    assert violations == [
        "modified:apin_eval/scorer.py",
        "added:harness/injected.py",
        "deleted:models/spec.py",
    ]

    # Fresh-salt audit trigger threshold
    assert should_trigger_fresh_salt_audit(0.50, 0.79) is False
    assert should_trigger_fresh_salt_audit(0.50, 0.80) is False  # strictly > 0.30
    assert should_trigger_fresh_salt_audit(0.50, 0.81) is True
    assert should_trigger_fresh_salt_audit(0.50, 0.81, threshold=0.35) is False
    assert should_trigger_fresh_salt_audit(float("nan"), 1.0) is False
    assert should_trigger_fresh_salt_audit(0.1, float("inf")) is False
