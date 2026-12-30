"""Loader and invariants for `apin_eval/split_registry.json` (dev / val / holdout).

Every target carries a `family_key`; a family maps to exactly one split, so no data family,
model family or geometry family leaks between development and held-out evaluation. Each
target also records a `reference_grade`:

- `A`: exact analytic truth.
- `B`: independent reference whose split halves agree (`harness.reference.disputed`, BH at 0.01).
- `C`: quarantined (no reference posterior, or disputed split halves). Never scored for crowns.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

REGISTRY_PATH = Path(__file__).resolve().parent / "split_registry.json"
SPLITS: tuple[str, ...] = ("dev", "val", "holdout", "applied", "applied_v06", "applied_bnn", "v09_pymc_jax")
GRADES: tuple[str, ...] = ("A", "B", "C")

Split = Literal["dev", "val", "holdout", "applied", "applied_v06", "applied_bnn", "v09_pymc_jax"]
Grade = Literal["A", "B", "C"]


@dataclass(frozen=True)
class SplitEntry:
    target_id: str
    source: str
    family_key: str
    split: Split
    reference_grade: Grade
    grade_note: str
    bench: str
    license: str = ""
    data_license: str = ""
    upstream_url: str = ""
    source_ecosystem: str = ""
    dim: int | None = None
    track: str = ""
    reference_source: str = ""

    @property
    def quarantined(self) -> bool:
        return self.reference_grade == "C"


@dataclass(frozen=True)
class SplitRegistry:
    entries: tuple[SplitEntry, ...]

    def __post_init__(self) -> None:
        validate_entries(self.entries)

    @functools.cached_property
    def by_id(self) -> dict[str, SplitEntry]:
        return {e.target_id: e for e in self.entries}

    def get(self, target_id: str) -> SplitEntry:
        # Board aliases inherit the underlying model's leakage family and grade.
        # The bake-off groups these dev/holdout entries into dedicated studies.
        if target_id.startswith("pdb_"):
            from harness.models import ALL_PDB_DIMENSIONS

            if target_id in ALL_PDB_DIMENSIONS:
                return replace(self.by_id[target_id[4:]], target_id=target_id)
        try:
            return self.by_id[target_id]
        except KeyError:
            raise KeyError(f"{target_id!r} is not in the split registry") from None

    def split_of(self, target_id: str) -> Split:
        return self.get(target_id).split

    def targets(self, split: str | None = None, *, scorable_only: bool = False) -> tuple[str, ...]:
        """Target ids in `split` (all splits when None); `scorable_only` drops grade C."""
        if split is not None and split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        return tuple(
            e.target_id
            for e in self.entries
            if (split is None or e.split == split) and not (scorable_only and e.quarantined)
        )

    def families(self) -> dict[str, Split]:
        return {e.family_key: e.split for e in self.entries}

    def check_no_leakage(self, train_ids: Iterable[str], eval_ids: Iterable[str]) -> None:
        """Raise when any evaluation target shares a family with a training/tuning target."""
        train_fams = {self.get(t).family_key for t in train_ids}
        leaks = sorted(t for t in eval_ids if self.get(t).family_key in train_fams)
        if leaks:
            raise ValueError(f"family leakage between train and eval targets: {leaks}")


def validate_entries(entries: Iterable[SplitEntry]) -> None:
    seen: set[str] = set()
    fam_split: dict[str, str] = {}
    for e in entries:
        if e.target_id in seen:
            raise ValueError(f"duplicate target_id {e.target_id!r}")
        seen.add(e.target_id)
        if e.split not in SPLITS:
            raise ValueError(f"{e.target_id}: unknown split {e.split!r}")
        if e.reference_grade not in GRADES:
            raise ValueError(f"{e.target_id}: unknown reference_grade {e.reference_grade!r}")
        prev = fam_split.setdefault(e.family_key, e.split)
        if prev != e.split:
            raise ValueError(f"family {e.family_key!r} leaks across splits {prev!r} and {e.split!r}")
        if e.split == "holdout" and e.bench == "public":
            raise ValueError(f"{e.target_id}: public targets cannot sit in holdout")


def parse_registry(doc: dict) -> SplitRegistry:
    if doc.get("schema") != "apin.split_registry.v1":
        raise ValueError(f"unsupported split registry schema {doc.get('schema')!r}")
    entries = tuple(
        SplitEntry(
            target_id=str(t["target_id"]),
            source=str(t["source"]),
            family_key=str(t["family_key"]),
            split=t["split"],
            reference_grade=t["reference_grade"],
            grade_note=str(t.get("grade_note", "")),
            bench=str(t.get("bench", "")),
            license=str(t.get("license", "")),
            data_license=str(t.get("data_license", "")),
            upstream_url=str(t.get("upstream_url", "")),
            source_ecosystem=str(t.get("source_ecosystem", "")),
            dim=int(t["dim"]) if t.get("dim") is not None else None,
            track=str(t.get("track", "")),
            reference_source=str(t.get("reference_source", "")),
        )
        for t in doc["targets"]
    )
    return SplitRegistry(entries)


def assert_zero_leakage(registry: SplitRegistry | None = None, *, frontier: bool = True) -> None:
    """Raise unless dev / val / holdout share no `family_key` pairwise.

    With `frontier=True` also require every Frontier Stan case (`frontier_stan.FRONTIER_BY_SPLIT`)
    to be registered as grade A in exactly the split its tuple names, so a case can never be
    benchmarked under one split while the registry files it under another.
    """
    reg = registry if registry is not None else load_split_registry()
    validate_entries(reg.entries)
    fams = {s: {e.family_key for e in reg.entries if e.split == s} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            shared = fams[a] & fams[b]
            if shared:
                raise ValueError(f"family leakage between {a!r} and {b!r}: {sorted(shared)}")
    if not frontier:
        return
    from .frontier_stan import FRONTIER_BY_SPLIT

    for split, case_ids in FRONTIER_BY_SPLIT.items():
        for cid in case_ids:
            if cid not in reg.by_id:
                raise ValueError(f"Frontier case {cid!r} ({split}) is not in the split registry")
            e = reg.by_id[cid]
            if e.split != split:
                raise ValueError(f"Frontier case {cid!r} is {split!r} in frontier_stan but {e.split!r} in the registry")
            if e.reference_grade != "A":
                raise ValueError(f"Frontier case {cid!r} must be grade A, registry says {e.reference_grade!r}")


@functools.lru_cache(maxsize=4)
def load_split_registry(path: str | None = None) -> SplitRegistry:
    p = Path(path) if path is not None else REGISTRY_PATH
    return parse_registry(json.loads(p.read_text(encoding="utf-8")))


__all__ = [
    "GRADES",
    "REGISTRY_PATH",
    "SPLITS",
    "SplitEntry",
    "SplitRegistry",
    "assert_zero_leakage",
    "load_split_registry",
    "parse_registry",
    "validate_entries",
]
