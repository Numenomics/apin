"""Opt-in external private holdout pack loader and strict manifest validation.

Public ``Numenomics/apin`` has zero dependency on any private holdout repository.
When neither ``--pack-dir`` nor ``APIN_PRIVATE_HOLDOUT_DIR`` is configured, public
``apin`` runs completely unchanged.

When explicitly configured, this module loads and validates a versioned private
holdout pack directory containing:

1. ``pack_manifest.json`` (schema ``apin.private_pack.v1``):
   - Primary unsalted split (canonical: ``private_holdout_v09``) with paired
     ``.stan``, ``.num``, ``data.json``, and SHA-256-verified Grade-B reference
     ``.npz`` archives.
   - Optional isolated black-box salted split (canonical:
     ``private_holdout_v09_bb_salted``), strictly segregated so it is **never**
     pooled with the primary split.
2. Optional ``logz_manifest.json`` (schema ``apin.logz_manifest.v1``):
   - Canonical 10-model evidence suite combining Grade-A analytical and Grade-B
     cross-algorithm consensus targets, enforcing ``propto == False``,
     ``jacobian == True``, ``c_trunc_nats == 0.0``, and explicit
     :class:`NormalizationProvenance` stratification.

Fail-closed invariants enforced on load:
- Every private target ID must start with ``priv_`` and have zero overlap with
  ``apin_eval/split_registry.json`` (neither ``target_id`` nor ``family_key``).
- Every relative file path must stay strictly inside ``pack_dir`` (no traversal).
- Every reference ``.npz`` archive's SHA-256 digest must match its manifest entry.
- Primary and salted splits can never be pooled in a single plan or evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .evidence import EvidenceConsensusReport, check_evidence_consensus
from .posteriordb_targets import PosteriorDBTarget, StanBundle
from .split_registry import SplitRegistry, load_split_registry

PRIVATE_PACK_ENV_VAR = "APIN_PRIVATE_HOLDOUT_DIR"
PACK_MANIFEST_FILENAME = "pack_manifest.json"
LOGZ_MANIFEST_FILENAME = "logz_manifest.json"
PACK_MANIFEST_SCHEMA = "apin.private_pack.v1"
LOGZ_MANIFEST_SCHEMA = "apin.logz_manifest.v1"

PRIMARY_PRIVATE_SPLIT = "private_holdout_v09"
SALTED_PRIVATE_SPLIT = "private_holdout_v09_bb_salted"
PRIVATE_SPLIT_PREFIX = "private_"
PRIVATE_TARGET_PREFIX = "priv_"
LOGZ_EXPECTED_MODEL_COUNT = 10

_PRIVATE_ID_RE = re.compile(r"^priv_[a-z0-9][a-z0-9_]*$")
_PRIVATE_SPLIT_RE = re.compile(r"^private_[a-z0-9][a-z0-9_]*$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

PrivateGrade = Literal["A", "B"]


class PrivatePackError(ValueError):
    """Raised when an external private holdout pack fails schema or integrity validation."""


class NormalizationProvenance(str, Enum):
    """Stratification of how a ``log Z`` target's exact normalization is established.

    Every stratum still requires ``propto=False``, ``jacobian=True``, and
    ``c_trunc_nats == 0.0`` (zero dropped half-prior truncation constants).
    """

    EXACT_ANALYTICAL = "exact_analytical"
    PROPER_PRIOR_UNTRUNCATED = "proper_prior_untruncated"
    EXPLICIT_TRUNCATION_CORRECTED = "explicit_truncation_corrected"
    CROSS_ALGORITHM_CONSENSUS = "cross_algorithm_consensus"


def sha256_file(path: Path) -> str:
    """Stream SHA-256 hex digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_pack_dir(
    pack_dir: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve optional private pack directory from ``--pack-dir`` or ``APIN_PRIVATE_HOLDOUT_DIR``.

    Returns ``None`` when neither source is configured (strictly opt-in).
    Fails closed with :class:`PrivatePackError` if configured to a missing or non-directory path.
    """
    raw: Path | str | None = pack_dir
    if raw is None:
        source_env = os.environ if env is None else env
        env_val = source_env.get(PRIVATE_PACK_ENV_VAR, "").strip()
        if not env_val:
            return None
        raw = env_val
    elif isinstance(raw, str) and not raw.strip():
        return None

    resolved = Path(raw).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise PrivatePackError(f"private holdout pack directory does not exist or is not a directory: {resolved}")
    return resolved


def _resolve_inside_pack(pack_root: Path, rel_path: Any, *, field_name: str, expected_suffix: str | None = None) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise PrivatePackError(f"{field_name} must be a non-empty relative path string")
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise PrivatePackError(f"{field_name} must be relative to pack_dir, got absolute path {rel_path!r}")
    resolved = (pack_root / candidate).resolve()
    try:
        resolved.relative_to(pack_root)
    except ValueError:
        raise PrivatePackError(f"{field_name} escapes pack_dir via path traversal: {rel_path!r}") from None
    if not resolved.is_file():
        raise PrivatePackError(f"{field_name} missing file inside pack_dir: {rel_path!r}")
    if expected_suffix is not None and resolved.suffix != expected_suffix:
        raise PrivatePackError(f"{field_name} expected suffix {expected_suffix!r}, got {resolved.name!r}")
    return resolved


def _validate_sha256_digest(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.match(value):
        raise PrivatePackError(f"{field_name} must be a 64-char lowercase hex SHA-256 digest, got {value!r}")
    return value


def _verify_file_sha256(path: Path, expected_sha256: str, *, label: str) -> str:
    digest = _validate_sha256_digest(expected_sha256, field_name=f"{label} sha256")
    actual = sha256_file(path)
    if actual != digest:
        raise PrivatePackError(
            f"SHA-256 mismatch for {label} ({path.name}): expected {digest}, got {actual}"
        )
    return actual


def _public_registry_collision_sets(registry: SplitRegistry | None = None) -> tuple[set[str], set[str]]:
    reg = load_split_registry() if registry is None else registry
    pub_ids: set[str] = set()
    pub_fams: set[str] = set()
    for e in reg.entries:
        pub_ids.add(e.target_id)
        if e.target_id.startswith("pdb_"):
            pub_ids.add(e.target_id.removeprefix("pdb_"))
        else:
            pub_ids.add(f"pdb_{e.target_id}")
        pub_fams.add(e.family_key)
    return pub_ids, pub_fams


def _validate_private_target_id(
    target_id: Any,
    *,
    pub_ids: set[str],
    context: str,
) -> str:
    if not isinstance(target_id, str) or not _PRIVATE_ID_RE.match(target_id):
        raise PrivatePackError(
            f"{context}: private target_id must match {PRIVATE_TARGET_PREFIX}<slug> "
            f"({_PRIVATE_ID_RE.pattern}), got {target_id!r}"
        )
    stripped = target_id.removeprefix(PRIVATE_TARGET_PREFIX)
    if target_id in pub_ids or stripped in pub_ids or f"pdb_{stripped}" in pub_ids:
        raise PrivatePackError(
            f"{context}: target_id {target_id!r} collides with public apin_eval/split_registry.json"
        )
    return target_id


@dataclass(frozen=True)
class PrivatePackTarget:
    """One strictly validated private holdout target from an external pack."""

    target_id: str
    family_key: str
    split: str
    reference_grade: PrivateGrade
    dim: int
    stan_path: Path
    num_path: Path | None
    data_path: Path
    reference_npz_path: Path
    reference_npz_sha256: str
    stan_sha256: str = ""
    data_sha256: str = ""
    num_sha256: str | None = None
    salted: bool = False
    param_names: tuple[str, ...] | None = None
    grade_note: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.split == PRIMARY_PRIVATE_SPLIT and self.salted:
            raise PrivatePackError(
                f"{self.target_id}: primary split {PRIMARY_PRIVATE_SPLIT!r} must have salted=False"
            )
        if self.split == SALTED_PRIVATE_SPLIT and not self.salted:
            raise PrivatePackError(
                f"{self.target_id}: salted split {SALTED_PRIVATE_SPLIT!r} must have salted=True"
            )
        if not self.salted and self.num_path is None:
            raise PrivatePackError(
                f"{self.target_id}: unsalted primary target requires a paired .num file"
            )

    def load_reference_target(self) -> PrivateHoldoutPosteriorTarget:
        """Load and validate the SHA-256-verified reference ``.npz`` pool."""
        _verify_file_sha256(
            self.reference_npz_path,
            self.reference_npz_sha256,
            label=f"{self.target_id} reference_npz",
        )
        with np.load(self.reference_npz_path, allow_pickle=False) as pool:
            if "chains" not in pool or "param_names" not in pool:
                raise PrivatePackError(
                    f"{self.target_id}: reference archive {self.reference_npz_path.name} "
                    "must contain 'chains' and 'param_names'"
                )
            raw_chains = pool["chains"]
            if raw_chains.dtype not in (np.float64, np.float32):
                raise PrivatePackError(
                    f"{self.target_id}: unsupported reference chains dtype {raw_chains.dtype}"
                )
            chains = np.asarray(raw_chains, dtype=np.float64)
            names = tuple(str(x) for x in pool["param_names"].tolist())

        if self.param_names is not None and names != self.param_names:
            raise PrivatePackError(
                f"{self.target_id}: manifest param_names {self.param_names} != archive param_names {names}"
            )
        half_draws = (chains.shape[0] // 2) * chains.shape[1] if chains.ndim == 3 else 0
        if (
            chains.ndim != 3
            or chains.shape[0] < 4
            or chains.shape[0] % 2 != 0
            or half_draws < 64
            or chains.shape[2] != len(names)
            or not np.isfinite(chains).all()
        ):
            raise PrivatePackError(
                f"{self.target_id}: invalid reference chains shape={chains.shape} for {len(names)} params"
            )
        chains.flags.writeable = False
        return PrivateHoldoutPosteriorTarget(
            case_id=self.target_id,
            param_names=names,
            chains=chains,
            target_dim=self.dim,
            stan_path=self.stan_path,
            data_path=self.data_path,
            num_path=self.num_path,
        )

    def materialize(self, out_dir: Path) -> StanBundle:
        """Copy ``model.stan``, ``data.json`` (and ``model.num`` when unsalted) into ``out_dir``."""
        out_dir.mkdir(parents=True, exist_ok=True)
        files: list[tuple[str, Path]] = [("model.stan", self.stan_path), ("data.json", self.data_path)]
        if self.num_path is not None:
            files.append(("model.num", self.num_path))
        for name, source in files:
            dest = out_dir / name
            content = source.read_bytes()
            if not dest.is_file() or dest.read_bytes() != content:
                dest.write_bytes(content)
        return StanBundle(self.target_id, out_dir)


@dataclass(frozen=True)
class PrivateHoldoutPosteriorTarget(PosteriorDBTarget):
    """PosteriorDB-compatible target wrapper backed by an external private pack."""

    target_dim: int = 0
    stan_path: Path = Path()
    data_path: Path = Path()
    num_path: Path | None = None

    @property
    def dim(self) -> int:
        return int(self.target_dim)

    def materialize(self, out_dir: Path) -> StanBundle:
        out_dir.mkdir(parents=True, exist_ok=True)
        files: list[tuple[str, Path]] = [("model.stan", self.stan_path), ("data.json", self.data_path)]
        if self.num_path is not None:
            files.append(("model.num", self.num_path))
        for name, source in files:
            dest = out_dir / name
            content = source.read_bytes()
            if not dest.is_file() or dest.read_bytes() != content:
                dest.write_bytes(content)
        return StanBundle(self.case_id, out_dir)


@dataclass(frozen=True)
class LogZModelEntry:
    """One strictly normalized ``log Z`` benchmark model entry."""

    target_id: str
    dim: int
    reference_grade: PrivateGrade
    normalization_provenance: NormalizationProvenance
    true_log_z: float
    reference_mcse: float
    c_trunc_nats: float = 0.0
    c_trunc_count: int = 0
    propto: bool = False
    jacobian: bool = True
    consensus: EvidenceConsensusReport | None = None
    stan_path: Path | None = None
    num_path: Path | None = None
    data_path: Path | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.propto:
            raise PrivatePackError(f"{self.target_id}: logz targets must set propto=False")
        if not self.jacobian:
            raise PrivatePackError(f"{self.target_id}: logz targets must set jacobian=True")
        if not math.isfinite(self.c_trunc_nats) or self.c_trunc_nats != 0.0:
            raise PrivatePackError(
                f"{self.target_id}: logz target requires c_trunc_nats == 0.0, got {self.c_trunc_nats!r}"
            )
        if int(self.c_trunc_count) != 0:
            raise PrivatePackError(
                f"{self.target_id}: logz target requires c_trunc_count == 0, got {self.c_trunc_count!r}"
            )
        if self.dim < 1:
            raise PrivatePackError(f"{self.target_id}: dim must be >= 1, got {self.dim}")
        if not math.isfinite(self.true_log_z):
            raise PrivatePackError(f"{self.target_id}: true_log_z must be finite, got {self.true_log_z!r}")
        if not math.isfinite(self.reference_mcse) or self.reference_mcse < 0.0:
            raise PrivatePackError(
                f"{self.target_id}: reference_mcse must be non-negative finite, got {self.reference_mcse!r}"
            )
        if self.reference_grade == "A":
            if self.reference_mcse != 0.0:
                raise PrivatePackError(
                    f"{self.target_id}: Grade-A analytical logz target must have reference_mcse == 0.0"
                )
        elif self.reference_grade == "B":
            if self.consensus is None or not self.consensus.agreed:
                raise PrivatePackError(
                    f"{self.target_id}: Grade-B logz target requires agreed cross-algorithm consensus"
                )
            if self.reference_mcse <= 0.0:
                raise PrivatePackError(
                    f"{self.target_id}: Grade-B logz target must publish positive reference_mcse"
                )
        else:
            raise PrivatePackError(f"{self.target_id}: invalid reference_grade {self.reference_grade!r}")


@dataclass(frozen=True)
class LogZManifest:
    """Validated ``logz_manifest.json`` with Grade-A/B and NormalizationProvenance stratification."""

    schema: str
    models: tuple[LogZModelEntry, ...]
    manifest_path: Path
    manifest_sha256: str

    @property
    def by_id(self) -> dict[str, LogZModelEntry]:
        return {m.target_id: m for m in self.models}

    def stratify_by_provenance(self) -> dict[NormalizationProvenance, tuple[LogZModelEntry, ...]]:
        """Group models by :class:`NormalizationProvenance` stratum (never conflated)."""
        grouped: dict[NormalizationProvenance, list[LogZModelEntry]] = {}
        for m in self.models:
            grouped.setdefault(m.normalization_provenance, []).append(m)
        return {k: tuple(v) for k, v in grouped.items()}

    def stratify_by_grade(self) -> dict[PrivateGrade, tuple[LogZModelEntry, ...]]:
        """Group models by reference grade (``A`` analytical vs ``B`` cross-algorithm consensus)."""
        grouped: dict[PrivateGrade, list[LogZModelEntry]] = {}
        for m in self.models:
            grouped.setdefault(m.reference_grade, []).append(m)
        return {k: tuple(v) for k, v in grouped.items()}


@dataclass(frozen=True)
class PrivateHoldoutPack:
    """Loaded, schema- and SHA-256-verified external private holdout pack."""

    pack_dir: Path
    pack_id: str
    pack_version: str
    primary_split: str
    salted_split: str | None
    primary_targets: tuple[PrivatePackTarget, ...]
    salted_targets: tuple[PrivatePackTarget, ...] = ()
    logz_manifest: LogZManifest | None = None
    manifest_path: Path = Path()
    manifest_sha256: str = ""

    @property
    def splits(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, tuple[str, ...]] = {
            self.primary_split: tuple(t.target_id for t in self.primary_targets),
        }
        if self.salted_split is not None and self.salted_targets:
            out[self.salted_split] = tuple(t.target_id for t in self.salted_targets)
        return out

    @property
    def all_targets_by_id(self) -> dict[str, PrivatePackTarget]:
        return {t.target_id: t for t in (*self.primary_targets, *self.salted_targets)}

    def get_target(self, target_id: str) -> PrivatePackTarget:
        try:
            return self.all_targets_by_id[target_id]
        except KeyError:
            raise PrivatePackError(f"unknown private target_id {target_id!r} in pack {self.pack_id!r}") from None

    def targets_for_split(self, split: str) -> tuple[PrivatePackTarget, ...]:
        """Return targets for exactly one isolated split (never pools primary and salted)."""
        if split == self.primary_split:
            return self.primary_targets
        if self.salted_split is not None and split == self.salted_split:
            return self.salted_targets
        raise PrivatePackError(
            f"unknown private split {split!r}; expected one of {tuple(self.splits)}"
        )

    def resolve_cases(
        self,
        case_ids: Sequence[str],
        split: str | None,
    ) -> tuple[tuple[str, ...], str]:
        """Resolve a single isolated private split; refuses pooling primary and salted splits."""
        cases = tuple(case_ids)
        dupes = sorted({c for c in cases if cases.count(c) > 1})
        if dupes:
            raise PrivatePackError(f"duplicate private case_ids: {dupes}")
        by_id = self.all_targets_by_id
        unknown = [c for c in cases if c not in by_id]
        if unknown:
            raise PrivatePackError(f"unknown private case_ids {unknown} in pack {self.pack_id!r}")

        if split is None:
            if not cases:
                return tuple(t.target_id for t in self.primary_targets), self.primary_split
            inferred = sorted({by_id[c].split for c in cases})
            if len(inferred) != 1:
                raise PrivatePackError(
                    f"refusing to pool private splits {inferred}: "
                    f"{self.primary_split!r} and {self.salted_split!r} must stay strictly isolated"
                )
            return cases, inferred[0]

        allowed_targets = self.targets_for_split(split)
        allowed_ids = {t.target_id for t in allowed_targets}
        if not cases:
            return tuple(t.target_id for t in allowed_targets), split
        foreign = [c for c in cases if c not in allowed_ids]
        if foreign:
            foreign_splits = sorted({by_id[c].split for c in foreign})
            raise PrivatePackError(
                f"refusing to pool cases {foreign} (from {foreign_splits}) into split {split!r}"
            )
        return cases, split

    def reference_npz_hashes(self) -> dict[str, str]:
        """Return ``{target_id: sha256}`` for every private reference ``.npz`` archive."""
        return {
            t.target_id: t.reference_npz_sha256
            for t in (*self.primary_targets, *self.salted_targets)
        }

    def summary_dict(self) -> dict[str, Any]:
        """Public-safe structural summary (counts, schema, and split names; never leaks raw model content)."""
        out: dict[str, Any] = {
            "schema": PACK_MANIFEST_SCHEMA,
            "pack_id": self.pack_id,
            "pack_version": self.pack_version,
            "primary_split": self.primary_split,
            "n_primary_targets": len(self.primary_targets),
            "salted_split": self.salted_split,
            "n_salted_targets": len(self.salted_targets),
            "manifest_sha256": self.manifest_sha256,
        }
        if self.logz_manifest is not None:
            out["logz"] = {
                "schema": self.logz_manifest.schema,
                "n_models": len(self.logz_manifest.models),
                "by_grade": {g: len(v) for g, v in self.logz_manifest.stratify_by_grade().items()},
                "by_provenance": {
                    p.value: len(v) for p, v in self.logz_manifest.stratify_by_provenance().items()
                },
                "manifest_sha256": self.logz_manifest.manifest_sha256,
            }
        return out


def load_logz_manifest(
    path: Path | str,
    *,
    pack_dir: Path | str | None = None,
    expected_count: int | None = LOGZ_EXPECTED_MODEL_COUNT,
    registry: SplitRegistry | None = None,
) -> LogZManifest:
    """Load and strictly validate a ``logz_manifest.json`` file.

    Enforces:
    - Schema ``apin.logz_manifest.v1``.
    - Expected model count (default 10 for the canonical evidence suite; pass ``None`` to skip count pin).
    - Every entry has a unique ``priv_*`` ID with zero overlap with public ``split_registry.json``.
    - Strict ``propto=False``, ``jacobian=True``, ``c_trunc_nats == 0.0``, ``c_trunc_count == 0``.
    - Explicit ``NormalizationProvenance`` stratum per model.
    - Grade-B entries must pass ``check_evidence_consensus`` with two distinct algorithms and
      ``true_log_z`` matching the consensus pooled estimate.
    """
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise PrivatePackError(f"missing logz manifest: {manifest_path}")
    pack_root = manifest_path.parent if pack_dir is None else Path(pack_dir).expanduser().resolve()
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrivatePackError(f"invalid JSON in {manifest_path.name}: {exc}") from exc

    if not isinstance(doc, Mapping) or doc.get("schema") != LOGZ_MANIFEST_SCHEMA:
        raise PrivatePackError(
            f"unsupported logz_manifest schema {doc.get('schema') if isinstance(doc, Mapping) else None!r}; "
            f"expected {LOGZ_MANIFEST_SCHEMA!r}"
        )
    raw_models = doc.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise PrivatePackError("logz_manifest.models must be a non-empty list")
    if expected_count is not None and len(raw_models) != expected_count:
        raise PrivatePackError(
            f"logz_manifest must declare exactly {expected_count} models, got {len(raw_models)}"
        )

    pub_ids, _ = _public_registry_collision_sets(registry)
    seen_ids: set[str] = set()
    entries: list[LogZModelEntry] = []

    for idx, item in enumerate(raw_models):
        if not isinstance(item, Mapping):
            raise PrivatePackError(f"logz_manifest.models[{idx}] must be a JSON object")
        tid = _validate_private_target_id(item.get("target_id"), pub_ids=pub_ids, context=f"logz_manifest[{idx}]")
        if tid in seen_ids:
            raise PrivatePackError(f"duplicate target_id {tid!r} in logz_manifest.json")
        seen_ids.add(tid)

        grade = item.get("reference_grade")
        if grade not in ("A", "B"):
            raise PrivatePackError(f"{tid}: logz reference_grade must be 'A' or 'B', got {grade!r}")

        raw_prov = item.get("normalization_provenance")
        try:
            prov = NormalizationProvenance(str(raw_prov))
        except ValueError:
            valid = [p.value for p in NormalizationProvenance]
            raise PrivatePackError(
                f"{tid}: invalid normalization_provenance {raw_prov!r}; expected one of {valid}"
            ) from None

        if "propto" not in item or item["propto"] is not False:
            raise PrivatePackError(f"{tid}: logz entry must explicitly set propto=false")
        if "jacobian" not in item or item["jacobian"] is not True:
            raise PrivatePackError(f"{tid}: logz entry must explicitly set jacobian=true")

        raw_c_trunc = item.get("c_trunc_nats")
        if raw_c_trunc is None or isinstance(raw_c_trunc, bool) or not isinstance(raw_c_trunc, (int, float)):
            raise PrivatePackError(f"{tid}: c_trunc_nats must be an explicit numeric 0.0, got {raw_c_trunc!r}")
        c_trunc_nats = float(raw_c_trunc)
        if not math.isfinite(c_trunc_nats) or c_trunc_nats != 0.0:
            raise PrivatePackError(f"{tid}: c_trunc_nats must be 0.0, got {c_trunc_nats!r}")

        raw_c_count = item.get("c_trunc_count", 0)
        if isinstance(raw_c_count, bool) or not isinstance(raw_c_count, int) or raw_c_count != 0:
            raise PrivatePackError(f"{tid}: c_trunc_count must be 0, got {raw_c_count!r}")

        dim = item.get("dim")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise PrivatePackError(f"{tid}: dim must be a positive int, got {dim!r}")

        raw_lz = item.get("true_log_z")
        if isinstance(raw_lz, bool) or not isinstance(raw_lz, (int, float)) or not math.isfinite(float(raw_lz)):
            raise PrivatePackError(f"{tid}: true_log_z must be finite numeric, got {raw_lz!r}")
        true_log_z = float(raw_lz)

        raw_mcse = item.get("reference_mcse", 0.0)
        if isinstance(raw_mcse, bool) or not isinstance(raw_mcse, (int, float)) or not math.isfinite(float(raw_mcse)):
            raise PrivatePackError(f"{tid}: reference_mcse must be finite numeric, got {raw_mcse!r}")
        ref_mcse = float(raw_mcse)

        consensus_report: EvidenceConsensusReport | None = None
        if grade == "B":
            raw_cons = item.get("consensus")
            if not isinstance(raw_cons, Mapping):
                raise PrivatePackError(
                    f"{tid}: Grade-B logz entry must include a 'consensus' object with two independent methods"
                )
            try:
                consensus_report = check_evidence_consensus(
                    tid,
                    str(raw_cons["method_a"]),
                    float(raw_cons["log_z_a"]),
                    float(raw_cons["mcse_a"]),
                    str(raw_cons["method_b"]),
                    float(raw_cons["log_z_b"]),
                    float(raw_cons["mcse_b"]),
                    z_crit=float(raw_cons.get("z_crit", 3.0)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise PrivatePackError(f"{tid}: invalid Grade-B consensus block: {exc}") from exc
            if not consensus_report.agreed:
                raise PrivatePackError(
                    f"{tid}: Grade-B cross-algorithm consensus disagreed "
                    f"(z={consensus_report.z_score:.2f} > {consensus_report.z_crit:.2f})"
                )
            tol = max(1e-4, 0.5 * consensus_report.pooled_mcse)
            if abs(true_log_z - consensus_report.pooled_log_z) > tol:
                raise PrivatePackError(
                    f"{tid}: true_log_z={true_log_z:.6f} inconsistent with consensus pooled_log_z="
                    f"{consensus_report.pooled_log_z:.6f} (tol={tol:.6f})"
                )
        elif item.get("consensus") is not None:
            raise PrivatePackError(f"{tid}: Grade-A analytical entry must not carry a Grade-B consensus block")

        stan_path = (
            _resolve_inside_pack(pack_root, item["stan"], field_name=f"{tid}.stan", expected_suffix=".stan")
            if item.get("stan") is not None
            else None
        )
        num_path = (
            _resolve_inside_pack(pack_root, item["num"], field_name=f"{tid}.num", expected_suffix=".num")
            if item.get("num") is not None
            else None
        )
        data_path = (
            _resolve_inside_pack(pack_root, item["data"], field_name=f"{tid}.data", expected_suffix=".json")
            if item.get("data") is not None
            else None
        )

        entries.append(
            LogZModelEntry(
                target_id=tid,
                dim=dim,
                reference_grade=grade,
                normalization_provenance=prov,
                true_log_z=true_log_z,
                reference_mcse=ref_mcse,
                c_trunc_nats=c_trunc_nats,
                c_trunc_count=raw_c_count,
                propto=False,
                jacobian=True,
                consensus=consensus_report,
                stan_path=stan_path,
                num_path=num_path,
                data_path=data_path,
                description=str(item.get("description", "")),
            )
        )

    return LogZManifest(
        schema=LOGZ_MANIFEST_SCHEMA,
        models=tuple(entries),
        manifest_path=manifest_path,
        manifest_sha256=sha256_file(manifest_path),
    )


def _parse_pack_target(
    item: Any,
    *,
    pack_root: Path,
    expected_split: str,
    salted: bool,
    pub_ids: set[str],
    pub_fams: set[str],
    seen_ids: set[str],
    context: str,
) -> PrivatePackTarget:
    if not isinstance(item, Mapping):
        raise PrivatePackError(f"{context}: target entry must be a JSON object")
    tid = _validate_private_target_id(item.get("target_id"), pub_ids=pub_ids, context=context)
    if tid in seen_ids:
        raise PrivatePackError(f"{context}: duplicate target_id {tid!r}")
    seen_ids.add(tid)

    family_key = item.get("family_key")
    if not isinstance(family_key, str) or not family_key.strip():
        raise PrivatePackError(f"{tid}: family_key must be a non-empty string")
    if family_key in pub_fams:
        raise PrivatePackError(
            f"{tid}: family_key {family_key!r} collides with public apin_eval/split_registry.json"
        )

    split = str(item.get("split", expected_split))
    if split != expected_split:
        raise PrivatePackError(f"{tid}: target split {split!r} does not match expected split {expected_split!r}")

    if "salted" in item:
        raw_salted_flag = item["salted"]
        if not isinstance(raw_salted_flag, bool):
            raise PrivatePackError(f"{tid}: salted flag must be a boolean, got {raw_salted_flag!r}")
        if raw_salted_flag is not salted:
            raise PrivatePackError(
                f"{tid}: salted={raw_salted_flag} conflicts with lane {expected_split!r} (expected salted={salted})"
            )

    grade = item.get("reference_grade", "B")
    if grade not in ("A", "B"):
        raise PrivatePackError(f"{tid}: private target reference_grade must be 'A' or 'B', got {grade!r}")

    dim = item.get("dim")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise PrivatePackError(f"{tid}: dim must be a positive int, got {dim!r}")

    stan_path = _resolve_inside_pack(pack_root, item.get("stan"), field_name=f"{tid}.stan", expected_suffix=".stan")
    verified_stan_sha = _verify_file_sha256(
        stan_path,
        item.get("stan_sha256"),  # type: ignore[arg-type]
        label=f"{tid}.stan",
    )
    data_path = _resolve_inside_pack(pack_root, item.get("data"), field_name=f"{tid}.data", expected_suffix=".json")
    verified_data_sha = _verify_file_sha256(
        data_path,
        item.get("data_sha256"),  # type: ignore[arg-type]
        label=f"{tid}.data",
    )
    try:
        parsed_data = json.loads(data_path.read_text(encoding="utf-8"))
        if not isinstance(parsed_data, Mapping):
            raise PrivatePackError(f"{tid}: data file {data_path.name} must contain a JSON object")
    except (OSError, json.JSONDecodeError) as exc:
        raise PrivatePackError(f"{tid}: invalid data JSON ({data_path.name}): {exc}") from exc

    raw_num = item.get("num")
    verified_num_sha: str | None = None
    if not salted:
        if raw_num is None:
            raise PrivatePackError(
                f"{tid}: unsalted primary target in {expected_split!r} requires a paired .num file"
            )
        num_path: Path | None = _resolve_inside_pack(pack_root, raw_num, field_name=f"{tid}.num", expected_suffix=".num")
        verified_num_sha = _verify_file_sha256(
            num_path,
            item.get("num_sha256"),  # type: ignore[arg-type]
            label=f"{tid}.num",
        )
    else:
        num_path = (
            _resolve_inside_pack(pack_root, raw_num, field_name=f"{tid}.num", expected_suffix=".num")
            if raw_num is not None
            else None
        )
        if num_path is not None:
            verified_num_sha = _verify_file_sha256(
                num_path,
                item.get("num_sha256"),  # type: ignore[arg-type]
                label=f"{tid}.num",
            )

    ref_npz = _resolve_inside_pack(
        pack_root,
        item.get("reference_npz"),
        field_name=f"{tid}.reference_npz",
        expected_suffix=".npz",
    )
    expected_npz_sha = item.get("reference_npz_sha256")
    verified_npz_sha = _verify_file_sha256(
        ref_npz,
        expected_npz_sha,  # type: ignore[arg-type]
        label=f"{tid}.reference_npz",
    )

    raw_names = item.get("param_names")
    param_names: tuple[str, ...] | None = None
    if raw_names is not None:
        if not isinstance(raw_names, list) or not raw_names or not all(isinstance(n, str) and n for n in raw_names):
            raise PrivatePackError(f"{tid}: param_names must be a non-empty list of strings")
        param_names = tuple(raw_names)

    return PrivatePackTarget(
        target_id=tid,
        family_key=family_key,
        split=split,
        reference_grade=grade,
        dim=dim,
        stan_path=stan_path,
        num_path=num_path,
        data_path=data_path,
        reference_npz_path=ref_npz,
        reference_npz_sha256=verified_npz_sha,
        stan_sha256=verified_stan_sha,
        data_sha256=verified_data_sha,
        num_sha256=verified_num_sha,
        salted=salted,
        param_names=param_names,
        grade_note=str(item.get("grade_note", "")),
        metadata=dict(item.get("metadata") or {}),
    )


def load_private_pack(
    pack_dir: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    registry: SplitRegistry | None = None,
    expected_logz_count: int | None = LOGZ_EXPECTED_MODEL_COUNT,
) -> PrivateHoldoutPack | None:
    """Load and strictly validate an external private holdout pack directory.

    Returns ``None`` when neither ``pack_dir`` nor ``APIN_PRIVATE_HOLDOUT_DIR`` is set.
    Fails closed with :class:`PrivatePackError` on any schema violation, public-ID collision,
    path traversal, SHA-256 mismatch, or invalid ``logz_manifest.json``.
    """
    pack_root = resolve_pack_dir(pack_dir, env=env)
    if pack_root is None:
        return None

    manifest_path = pack_root / PACK_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise PrivatePackError(f"missing {PACK_MANIFEST_FILENAME} in pack_dir: {pack_root}")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrivatePackError(f"invalid JSON in {manifest_path}: {exc}") from exc

    if not isinstance(doc, Mapping) or doc.get("schema") != PACK_MANIFEST_SCHEMA:
        raise PrivatePackError(
            f"unsupported pack_manifest schema {doc.get('schema') if isinstance(doc, Mapping) else None!r}; "
            f"expected {PACK_MANIFEST_SCHEMA!r}"
        )

    pack_id = doc.get("pack_id")
    if not isinstance(pack_id, str) or not pack_id.strip():
        raise PrivatePackError("pack_manifest.pack_id must be a non-empty string")
    pack_version = doc.get("pack_version")
    if not isinstance(pack_version, str) or not pack_version.strip():
        raise PrivatePackError("pack_manifest.pack_version must be a non-empty string")

    primary_split = str(doc.get("primary_split", PRIMARY_PRIVATE_SPLIT))
    if not _PRIVATE_SPLIT_RE.match(primary_split):
        raise PrivatePackError(f"primary_split must match {PRIVATE_SPLIT_PREFIX}<slug>, got {primary_split!r}")

    raw_salted_split = doc.get("salted_split")
    salted_split: str | None = None
    if raw_salted_split is not None:
        salted_split = str(raw_salted_split)
        if not _PRIVATE_SPLIT_RE.match(salted_split):
            raise PrivatePackError(f"salted_split must match {PRIVATE_SPLIT_PREFIX}<slug>, got {salted_split!r}")
        if salted_split == primary_split:
            raise PrivatePackError(
                f"salted_split ({salted_split!r}) must be strictly distinct from primary_split ({primary_split!r})"
            )

    raw_targets = doc.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise PrivatePackError("pack_manifest.targets must be a non-empty list")

    pub_ids, pub_fams = _public_registry_collision_sets(registry)
    seen_ids: set[str] = set()
    primary_targets = tuple(
        _parse_pack_target(
            item,
            pack_root=pack_root,
            expected_split=primary_split,
            salted=False,
            pub_ids=pub_ids,
            pub_fams=pub_fams,
            seen_ids=seen_ids,
            context=f"targets[{i}]",
        )
        for i, item in enumerate(raw_targets)
    )

    raw_salted = doc.get("salted_targets")
    salted_targets: tuple[PrivatePackTarget, ...] = ()
    if raw_salted is not None:
        if not isinstance(raw_salted, list):
            raise PrivatePackError("pack_manifest.salted_targets must be a list when present")
        if raw_salted:
            if salted_split is None:
                salted_split = SALTED_PRIVATE_SPLIT
            if salted_split == primary_split:
                raise PrivatePackError("salted_targets cannot share primary_split (must never pool)")
            salted_targets = tuple(
                _parse_pack_target(
                    item,
                    pack_root=pack_root,
                    expected_split=salted_split,
                    salted=True,
                    pub_ids=pub_ids,
                    pub_fams=pub_fams,
                    seen_ids=seen_ids,
                    context=f"salted_targets[{i}]",
                )
                for i, item in enumerate(raw_salted)
            )

    logz_manifest: LogZManifest | None = None
    raw_logz_rel = doc.get("logz_manifest")
    if raw_logz_rel is not None:
        logz_path = _resolve_inside_pack(pack_root, raw_logz_rel, field_name="logz_manifest", expected_suffix=".json")
        logz_manifest = load_logz_manifest(
            logz_path,
            pack_dir=pack_root,
            expected_count=expected_logz_count,
            registry=registry,
        )
    elif (pack_root / LOGZ_MANIFEST_FILENAME).is_file():
        logz_manifest = load_logz_manifest(
            pack_root / LOGZ_MANIFEST_FILENAME,
            pack_dir=pack_root,
            expected_count=expected_logz_count,
            registry=registry,
        )

    return PrivateHoldoutPack(
        pack_dir=pack_root,
        pack_id=pack_id,
        pack_version=pack_version,
        primary_split=primary_split,
        salted_split=salted_split,
        primary_targets=primary_targets,
        salted_targets=salted_targets,
        logz_manifest=logz_manifest,
        manifest_path=manifest_path,
        manifest_sha256=sha256_file(manifest_path),
    )


def assert_no_private_split_pooling(splits: Iterable[str]) -> None:
    """Fail closed if a caller attempts to pool primary & salted private splits (or private & public)."""
    unique = sorted({s for s in splits if s})
    if len(unique) <= 1:
        return
    priv = [s for s in unique if s.startswith(PRIVATE_SPLIT_PREFIX)]
    if priv:
        raise PrivatePackError(
            f"refusing to pool splits {unique}: private holdout splits must stay isolated "
            f"(never pool {PRIMARY_PRIVATE_SPLIT!r} with {SALTED_PRIVATE_SPLIT!r} or public splits)"
        )


__all__ = [
    "LOGZ_EXPECTED_MODEL_COUNT",
    "LOGZ_MANIFEST_FILENAME",
    "LOGZ_MANIFEST_SCHEMA",
    "NormalizationProvenance",
    "PACK_MANIFEST_FILENAME",
    "PACK_MANIFEST_SCHEMA",
    "PRIMARY_PRIVATE_SPLIT",
    "PRIVATE_PACK_ENV_VAR",
    "PRIVATE_SPLIT_PREFIX",
    "PRIVATE_TARGET_PREFIX",
    "PrivateGrade",
    "PrivateHoldoutPack",
    "PrivateHoldoutPosteriorTarget",
    "PrivatePackError",
    "PrivatePackTarget",
    "SALTED_PRIVATE_SPLIT",
    "LogZManifest",
    "LogZModelEntry",
    "assert_no_private_split_pooling",
    "load_logz_manifest",
    "load_private_pack",
    "resolve_pack_dir",
    "sha256_file",
]
