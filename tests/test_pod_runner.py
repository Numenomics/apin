"""Unit tests for local-first pod runner (`harness.pod_runner` and `apin pod`)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from harness import cli, flywheel, pod_runner


def test_init_archive_zero_api_calls_and_optional_single_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_if_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("init_archive must make 0 API calls when sync_remote=False")

    monkeypatch.setattr(flywheel, "sample_parents", fail_if_called)

    arch_dir = tmp_path / "local_archive"
    arch = pod_runner.init_archive(arch_dir)
    assert (arch_dir / "manifest.json").is_file()
    assert (arch_dir / "journal.jsonl").is_file()
    assert (arch_dir / "incumbents").is_dir()
    assert (arch_dir / "pods").is_dir()

    pod_ids = set(arch.pods.keys())
    assert "sota_mutator" in pod_ids
    assert "specialist_student_t_mix_10d" in pod_ids
    assert "specialist_funnel_10d" in pod_ids
    assert "specialist_ill_cond_100d" in pod_ids
    assert arch.incumbent_path("sota_mutator").read_bytes() == pod_runner.DEFAULT_SOTA_SEED.read_bytes()
    assert arch.incumbent_path("specialist_funnel_10d").read_bytes() == pod_runner.DEFAULT_STARTER_SEED.read_bytes()

    # Optional sync_remote makes at most 1 sample_parents(include_source=True) call.
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        flywheel,
        "sample_parents",
        lambda **kw: (
            calls.append(dict(kw))
            or {
                "primary": {
                    "id": "sub:remote:1",
                    "language": "rust",
                    "primary_score": 1.25,
                    "source": "fn main() { /* remote elite */ }\n",
                }
            }
        ),
    )
    arch2 = pod_runner.init_archive(tmp_path / "synced_archive", sync_remote=True)
    assert len(calls) == 1
    assert calls[0]["include_source"] is True
    assert "remote_elite" in arch2.pods
    assert arch2.global_sota_score == pytest.approx(1.25)
    assert arch2.incumbent_path("remote_elite").read_text(encoding="utf-8") == "fn main() { /* remote elite */ }\n"


def test_compute_stretch_target_tiers_and_mcse_clamp() -> None:
    assert pod_runner.compute_stretch_target(0.50, tier="tight") == pytest.approx(0.55)
    assert pod_runner.compute_stretch_target(0.50, tier="medium") == pytest.approx(0.65)
    assert pod_runner.compute_stretch_target(0.50, tier="bold") == pytest.approx(0.80)

    # Clamped strictly below accuracy_cap - 0.05.
    clamped = pod_runner.compute_stretch_target(1.85, accuracy_cap=2.00, tier="bold")
    assert clamped < 2.00 - 0.05

    # Even if already above accuracy_cap - 0.05, still strictly below accuracy_cap - 0.05.
    clamped_at_cap = pod_runner.compute_stretch_target(1.98, accuracy_cap=2.00, tier="tight")
    assert clamped_at_cap < 2.00 - 0.05

    with pytest.raises(ValueError, match="unknown stretch tier"):
        pod_runner.compute_stretch_target(0.1, tier="extreme")


def test_stage_disposable_agent_home_strips_refresh_tokens_and_sets_0444(tmp_path: Path) -> None:
    src_home = tmp_path / "fake_home"
    (src_home / ".codex").mkdir(parents=True)
    (src_home / ".codex" / "auth.json").write_text(
        json.dumps(
            {
                "access_token": "tok_ok",
                "refresh_token": "SECRET_REFRESH_1",
                "nested": {"refreshToken": "SECRET_REFRESH_2", "email": "dev@example.com"},
            }
        ),
        encoding="utf-8",
    )
    (src_home / "oauth_creds.json").write_text(
        json.dumps({"access_token": "oa", "items": [{"refreshToken": "SECRET_REFRESH_3", "k": "v"}]}),
        encoding="utf-8",
    )
    # Non-allowlisted files (memory, git, ledger) must never be copied.
    (src_home / "MEMORY.md").write_text("secret memory", encoding="utf-8")
    (src_home / "journal.jsonl").write_text("{}\n", encoding="utf-8")
    (src_home / ".git").mkdir()
    (src_home / ".git" / "config").write_text("[core]\n", encoding="utf-8")

    staged = pod_runner.stage_disposable_agent_home(tmp_path / "agent_home", source_home=src_home)
    rel_files = sorted(str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file())
    assert rel_files == [".codex/auth.json", "oauth_creds.json"]
    assert not (staged / ".git").exists()
    assert not (staged / "MEMORY.md").exists()
    assert not (staged / "journal.jsonl").exists()

    for rel in rel_files:
        fp = staged / rel
        mode = stat.S_IMODE(os.stat(fp).st_mode)
        assert mode == 0o444
        raw = fp.read_text(encoding="utf-8")
        assert "refreshToken" not in raw and "refresh_token" not in raw
        assert "SECRET_REFRESH" not in raw

    codex_auth = json.loads((staged / ".codex" / "auth.json").read_text(encoding="utf-8"))
    assert codex_auth["access_token"] == "tok_ok"
    assert codex_auth["nested"] == {"email": "dev@example.com"}


def test_stage_role_a_leg_is_strictly_amnesic_three_files(tmp_path: Path) -> None:
    arch = pod_runner.init_archive(tmp_path / "archive")
    arch.pods["sota_mutator"].best_open_score = 0.50
    arch.pods["sota_mutator"].accuracy_cap = 0.62
    arch.save()
    arch.append_journal(
        {
            "pod_id": "sota_mutator",
            "note": "SECRET_HOST_LEDGER_PROSE",
            "case_metrics": [
                {
                    "case_id": "exact_funnel_10d",
                    "open_score": 0.12,
                    "wall_s": 1.4,
                    "mean_err": 0.08,
                    "spread_err": 0.11,
                    "tail_err": 0.09,
                    "diagnosis": "POISON_PROSE_FAILURE_DO_NOT_COPY",
                }
            ],
        }
    )

    leg_dir = pod_runner.stage_role_a_leg(arch, "sota_mutator", tmp_path / "leg1", tier="bold")
    assert sorted(p.name for p in leg_dir.iterdir()) == ["BOTTLENECKS.tsv", "TARGET.txt", "candidate.rs"]

    tsv = (leg_dir / "BOTTLENECKS.tsv").read_text(encoding="utf-8")
    assert "POISON_PROSE" not in tsv and "SECRET_HOST_LEDGER_PROSE" not in tsv
    assert "exact_funnel_10d" in tsv and "0.120000" in tsv

    target_txt = (leg_dir / "TARGET.txt").read_text(encoding="utf-8").strip()
    assert float(target_txt) < 0.62 - 0.05

    # Role-B brief mode writes the single concrete brief.
    leg_brief = pod_runner.stage_role_a_leg(
        arch,
        "sota_mutator",
        tmp_path / "leg2",
        brief="Replace diagonal mass matrix with block-tridiagonal Fisher preconditioner.",
    )
    assert "block-tridiagonal Fisher" in (leg_brief / "TARGET.txt").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="must be empty"):
        pod_runner.stage_role_a_leg(arch, "sota_mutator", leg_dir)


def test_detect_plateau_and_role_b_review_packet(tmp_path: Path) -> None:
    # Rule: stall_streak >= max(5, int(0.25 * best_attempt_idx))
    assert pod_runner.plateau_threshold(0) == 5
    assert pod_runner.plateau_threshold(12) == 5
    assert pod_runner.plateau_threshold(20) == 5
    assert pod_runner.plateau_threshold(40) == 10

    assert pod_runner.detect_plateau(4, 0) is False
    assert pod_runner.detect_plateau(5, 0) is True
    assert pod_runner.detect_plateau(9, 40) is False
    assert pod_runner.detect_plateau(10, 40) is True

    arch = pod_runner.init_archive(tmp_path / "archive")
    pod = arch.pods["specialist_funnel_10d"]
    pod.best_open_score = 0.20
    pod.best_attempt_idx = 4
    pod.stall_streak = 5
    pod.stalled_refreshes = 2
    arch.save()
    arch.append_journal(
        {
            "pod_id": "specialist_funnel_10d",
            "attempt_idx": 5,
            "promoted": False,
            "mean_delta": -0.02,
            "case_metrics": [
                {
                    "case_id": "exact_funnel_10d",
                    "open_score": 0.18,
                    "diagnosis": "funnel_neck_bias",
                }
            ],
        }
    )

    pkt = pod_runner.build_role_b_review_packet(arch, "specialist_funnel_10d")
    assert pkt["plateau_detected"] is True
    assert pkt["idea_floor_reached"] is True
    assert pkt["incumbent_source"]
    assert len(pkt["journal_history"]) == 1
    assert pkt["per_case_errors"][0]["diagnosis"] == "funnel_neck_bias"
    assert len(pkt["codex_cards"]) >= 1
    assert "EXACTLY 3 ranked concrete structural rewrites" in pkt["prompt"]
    assert "STRICTLY FORBIDDEN" in pkt["prompt"]
    assert "Omit failure prose" in pkt["prompt"]


def test_record_and_promote_and_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arch = pod_runner.init_archive(tmp_path / "archive", global_sota_score=1.00)
    cand_v1 = tmp_path / "cand_v1.rs"
    cand_v1.write_text("fn main() { /* v1 */ }\n", encoding="utf-8")
    cand_v2 = tmp_path / "cand_v2.rs"
    cand_v2.write_text("fn main() { /* v2 crash */ }\n", encoding="utf-8")
    cand_v3 = tmp_path / "cand_v3.rs"
    cand_v3.write_text("fn main() { /* v3 sota */ }\n", encoding="utf-8")

    # 1. Small positive delta (< 2*SE) with 3 reps promotes incumbent, NOT ready_to_submit.
    d1 = pod_runner.record_and_promote(
        arch,
        "sota_mutator",
        cand_v1,
        {
            "mean_delta": 0.01,
            "paired_se": 0.05,
            "cand_open_score": 1.05,
            "inc_open_score": 1.04,
            "candidate_crashes": 0,
            "incumbent_crashes": 0,
            "n_replicates": 3,
            "salt": "deadbeef",
        },
    )
    assert d1["promoted"] is True
    assert d1["ready_to_submit"] is False
    assert arch.incumbent_path("sota_mutator").read_text(encoding="utf-8") == "fn main() { /* v1 */ }\n"

    # 2. Positive delta with new crash does NOT promote and increments stall_streak & stalled_refreshes.
    d2 = pod_runner.record_and_promote(
        arch,
        "sota_mutator",
        cand_v2,
        {
            "mean_delta": 0.50,
            "paired_se": 0.02,
            "cand_open_score": 1.55,
            "inc_open_score": 1.05,
            "candidate_crashes": 1,
            "incumbent_crashes": 0,
            "n_replicates": 10,
            "salt": "cafebabe",
        },
        clean_refresh=True,
    )
    assert d2["promoted"] is False
    assert d2["stall_streak"] == 1
    assert d2["stalled_refreshes"] == 1
    assert arch.incumbent_path("sota_mutator").read_text(encoding="utf-8") == "fn main() { /* v1 */ }\n"

    # 3. Positive delta with reps >= 10 beating global_sota_score sets ready_to_submit=True.
    d3 = pod_runner.record_and_promote(
        arch,
        "sota_mutator",
        cand_v3,
        {
            "mean_delta": 0.12,
            "paired_se": 0.03,
            "cand_open_score": 1.17,
            "inc_open_score": 1.05,
            "candidate_crashes": 0,
            "incumbent_crashes": 0,
            "n_replicates": 10,
            "salt": "01020304",
        },
    )
    assert d3["promoted"] is True
    assert d3["ready_to_submit"] is True
    assert d3["stalled_refreshes"] == 0
    assert arch.pods["sota_mutator"].ready_to_submit is True
    assert len(arch.read_journal("sota_mutator")) == 3

    # 4. Subsequent reps=3 promotion overwrites incumbent and clears ready_to_submit until reps>=10 re-verifies.
    d4 = pod_runner.record_and_promote(
        arch,
        "sota_mutator",
        cand_v1,
        {
            "mean_delta": 0.02,
            "paired_se": 0.01,
            "cand_open_score": 1.19,
            "inc_open_score": 1.17,
            "candidate_crashes": 0,
            "incumbent_crashes": 0,
            "n_replicates": 3,
            "salt": "05060708",
            "cases": [{"case_id": "exact_bimodal_2d", "cand_open_score": 1.19}],
        },
    )
    assert d4["promoted"] is True
    assert d4["ready_to_submit"] is False
    assert arch.pods["sota_mutator"].ready_to_submit is False
    leg_after_bare = pod_runner.stage_role_a_leg(arch, "sota_mutator", tmp_path / "leg_bare_cases")
    assert "1.190000" in (leg_after_bare / "BOTTLENECKS.tsv").read_text(encoding="utf-8")

    # 5. Single-board specialist pod never flips ready_to_submit on full-frontier SOTA.
    d_spec = pod_runner.record_and_promote(
        arch,
        "specialist_funnel_10d",
        cand_v3,
        {
            "mean_delta": 0.30,
            "paired_se": 0.02,
            "cand_open_score": 1.40,
            "inc_open_score": 1.10,
            "candidate_crashes": 0,
            "incumbent_crashes": 0,
            "n_replicates": 10,
            "salt": "090a0b0c",
        },
    )
    assert d_spec["promoted"] is True
    assert d_spec["ready_to_submit"] is False

    # CLI smoke tests: init, status, stage-leg, review-packet.
    cli_arch = tmp_path / "cli_archive"
    assert cli.main(["pod", "init", "--dir", str(cli_arch), "--json"]) == 0
    assert "sota_mutator" in json.loads(capsys.readouterr().out)["pods"]

    assert cli.main(["pod", "status", "--dir", str(cli_arch), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert len(st["pods"]) == 4

    assert cli.main(["pod", "stage-leg", "--dir", str(cli_arch), "--pod", "sota_mutator", "--out", str(tmp_path / "cli_leg"), "--json"]) == 0
    leg_out = json.loads(capsys.readouterr().out)
    assert leg_out["files"] == ["BOTTLENECKS.tsv", "TARGET.txt", "candidate.rs"]

    assert cli.main(["pod", "review-packet", "--dir", str(cli_arch), "--pod", "sota_mutator", "--json"]) == 0
    rp_out = json.loads(capsys.readouterr().out)
    assert rp_out["pod_id"] == "sota_mutator" and "codex_cards" in rp_out
    repo_ids = {r["id"] for r in rp_out["reference_repos"]}
    assert {"numenomics", "harlequin"}.issubset(repo_ids)
    assert "Numenomics/harlequin" in rp_out["prompt"]
    assert "Numenomics/numenomics" in rp_out["prompt"]
