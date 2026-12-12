"""Split registry: no family leakage, manifest coverage, grade C <-> reference disputes."""

from __future__ import annotations

import json

import pytest

from apin_eval.split_registry import REGISTRY_PATH, SplitEntry, load_split_registry, parse_registry, validate_entries
from harness import models, reference


def test_registry_loads_and_partitions() -> None:
    reg = load_split_registry()
    assert set(reg.targets()) == set(reg.by_id)
    assert set(reg.targets("dev")) | set(reg.targets("val")) | set(reg.targets("holdout")) == set(reg.targets())
    assert all(reg.get(t).reference_grade != "C" for t in reg.targets(scorable_only=True))
    with pytest.raises(ValueError):
        reg.targets("train")
    with pytest.raises(KeyError):
        reg.get("not_a_target")


def test_every_manifest_model_is_registered() -> None:
    reg = load_split_registry()
    missing = sorted(set(models.load()) - set(reg.by_id))
    assert not missing, missing


def test_families_never_cross_splits() -> None:
    reg = load_split_registry()
    fam: dict[str, set[str]] = {}
    for e in reg.entries:
        fam.setdefault(e.family_key, set()).add(e.split)
    assert all(len(s) == 1 for s in fam.values())
    dev = reg.targets("dev")
    reg.check_no_leakage(dev, reg.targets("holdout"))
    with pytest.raises(ValueError, match="leakage"):
        reg.check_no_leakage(dev[:1], dev[:1])


def test_validate_rejects_bad_entries() -> None:
    a = SplitEntry("a", "x", "fam", "dev", "B", "", "public")
    with pytest.raises(ValueError, match="duplicate"):
        validate_entries([a, a])
    with pytest.raises(ValueError, match="leaks"):
        validate_entries([a, SplitEntry("b", "x", "fam", "holdout", "B", "", "held-out")])
    with pytest.raises(ValueError, match="public"):
        validate_entries([SplitEntry("c", "x", "fam2", "holdout", "B", "", "public")])
    with pytest.raises(ValueError, match="schema"):
        parse_registry({"schema": "v0", "targets": []})


def test_grade_c_matches_reference_disputes() -> None:
    """Manifest models are grade C exactly when their reference is missing or BH-disputed."""
    reg = load_split_registry()
    doc = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    for t in doc["targets"]:
        if t["source"] != "models/manifest.json":
            continue
        ref = reference.load(t["target_id"])
        bad = ref is None or not ref.halves or bool(reference.disputed(ref).any())
        assert (reg.get(t["target_id"]).reference_grade == "C") == bad, t["target_id"]
