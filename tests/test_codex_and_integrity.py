"""Unit tests for Issue #50: codex/INDEX.yaml validation and check_repo_integrity.py guards."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from harness import cli

ROOT = Path(__file__).resolve().parent.parent


def _load_integrity_mod():
    spec = importlib.util.spec_from_file_location("_check_repo_integrity", ROOT / "scripts" / "check_repo_integrity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_codex_validate_accepts_repo_index() -> None:
    assert cli._validate_codex(ROOT / "codex" / "INDEX.yaml") == 0


def test_codex_validate_rejects_pin_placeholder(tmp_path: Path) -> None:
    codex_dir = tmp_path / "codex"
    codex_dir.mkdir()
    (codex_dir / "cards").mkdir()
    (codex_dir / "cards" / "c.md").write_text("# card\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    idx = codex_dir / "INDEX.yaml"
    idx.write_text(
        """schema_version: 2
repositories:
  - id: r1
    tier: 2
    url: https://example.com/r1
    license: MIT
    reuse_policy: direct_port_with_attribution
    checkout: .codex_cache/r1
    commit: PIN_AT_SLICE_5
cards: []
""",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="PIN_"):
        cli._validate_codex(idx)


def test_codex_validate_rejects_missing_test_id(tmp_path: Path) -> None:
    codex_dir = tmp_path / "codex"
    codex_dir.mkdir()
    (codex_dir / "cards").mkdir()
    (codex_dir / "cards" / "c.md").write_text("# card\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_real(): pass\n", encoding="utf-8")
    idx = codex_dir / "INDEX.yaml"
    idx.write_text(
        """schema_version: 2
repositories:
  - id: r1
    tier: 2
    url: https://example.com/r1
    license: MIT
    reuse_policy: direct_port_with_attribution
    checkout: .codex_cache/r1
    commit: null
cards:
  - id: c1
    card: cards/c.md
    axis: 1
    arenas: [posterior]
    phase: adapt
    requires: [grad]
    state_schema: {}
    invariance_obligations: {}
    cost: {}
    incompatible_with: []
    source: {repo: r1, path: x.py, symbol: f}
    reuse_policy: direct_port_with_attribution
    evidence: [paper]
    test_ids: [tests/test_x.py::test_nonexistent]
""",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="not found"):
        cli._validate_codex(idx)


def test_integrity_rejects_duplicate_manifest_and_orphan_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_integrity_mod()
    (tmp_path / "models" / "reference" / "halves").mkdir(parents=True)
    (tmp_path / "models" / "m1.stan").write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    (tmp_path / "models" / "reference" / "m1.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "models" / "reference" / "halves" / "m1.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "models" / "reference" / "orphan.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "models" / "reference" / "halves" / "orphan_half.json").write_text("{}\n", encoding="utf-8")
    manifest = [
        {"model": "m1", "data_shipped": False, "reference": {"source": "posteriordb"}},
        {"model": "m1", "data_shipped": False, "reference": {"source": "posteriordb"}},
    ]
    (tmp_path / "models" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    problems = mod.check_model_manifest()
    assert any("duplicate model id" in p for p in problems)
    assert any("orphan.json" in p for p in problems)
    assert any("orphan_half.json" in p for p in problems)


def test_integrity_zero_leak_guard_passes_on_public_repo() -> None:
    mod = _load_integrity_mod()
    assert mod.check_private_holdout_zero_leak() == []
