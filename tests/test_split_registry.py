"""Split registry: no family leakage, manifest coverage, grade C <-> reference disputes."""

from __future__ import annotations

import json

import pytest

from apin_eval.split_registry import (
    REGISTRY_PATH,
    SPLITS,
    SplitEntry,
    SplitRegistry,
    assert_zero_leakage,
    load_split_registry,
    parse_registry,
    validate_entries,
)
from harness import models, reference


def test_registry_loads_and_partitions() -> None:
    reg = load_split_registry()
    assert set(reg.targets()) == set(reg.by_id)
    assert set().union(*(reg.targets(s) for s in SPLITS)) == set(reg.targets())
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


def test_zero_leakage_across_all_three_splits() -> None:
    from apin_eval.frontier_stan import FRONTIER_BY_SPLIT

    reg = load_split_registry()
    assert_zero_leakage(reg)
    dev, val, hold = reg.targets("dev"), reg.targets("val"), reg.targets("holdout")
    reg.check_no_leakage(dev, val)
    reg.check_no_leakage(dev + val, hold)
    for split, cases in FRONTIER_BY_SPLIT.items():
        for cid in cases:
            e = reg.get(cid)
            assert (e.split, e.reference_grade) == (split, "A"), cid
            if split != "dev":
                assert e.bench == "held-out", cid
    new_fams = {reg.get(c).family_key for s in ("val", "holdout") for c in FRONTIER_BY_SPLIT[s]}
    assert len(new_fams) == 6 and not new_fams & {e.family_key for e in reg.entries if e.split == "dev"}


def test_assert_zero_leakage_rejects_misfiled_frontier_case() -> None:
    reg = load_split_registry()
    moved = tuple(
        SplitEntry(e.target_id, e.source, "fam_moved", "dev", e.reference_grade, e.grade_note, e.bench)
        if e.target_id == "val_twisted_banana_12d"
        else e
        for e in reg.entries
    )
    with pytest.raises(ValueError, match="val_twisted_banana_12d"):
        assert_zero_leakage(SplitRegistry(moved))
    assert_zero_leakage(SplitRegistry(moved), frontier=False)


def test_frontier_public_and_sealed_registry_entries() -> None:
    from apin_eval.panels import FRONTIER_CASE_IDS, FRONTIER_SEALED_HOLDOUT_CASE_IDS

    reg = load_split_registry()
    reg.check_no_leakage(FRONTIER_CASE_IDS, FRONTIER_SEALED_HOLDOUT_CASE_IDS)
    for cid in FRONTIER_CASE_IDS:
        entry = reg.get(cid)
        assert entry.bench == "public" and entry.split in {"dev", "applied"}
        assert entry.reference_grade in {"A", "B"}
    for cid in FRONTIER_SEALED_HOLDOUT_CASE_IDS:
        entry = reg.get(cid)
        assert entry.bench == "held-out" and entry.split in {"val", "holdout"}
        assert entry.reference_grade == ("B" if cid.startswith("pdb_") else "A")
