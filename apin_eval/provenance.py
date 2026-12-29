"""4-Point "Steve-Bronder-Proof Provenance Contract" enforcement helpers.

Provides fail-closed provenance primitives for release & private-holdout evaluations:

1. **Anti-P0-1 (Pre-run evaluation ledger):**
   :func:`append_eval_ledger` atomically appends a hash-chained pre-run record to
   ``<pack_dir>/ledger/eval_ledger.jsonl`` *before* sampling starts and returns the
   exact ``prior_private_eval_count`` for release metadata.
2. **Anti-P0-2 (Single-session, single-SHA enforcement):**
   :func:`validate_release_batch` enforces one ``release_batch_id``, one
   ``numenomics_git_sha`` (and ``worker_sha256`` when present), a bounded execution
   window (default ``<= 48h``), and rejects mixed-SHA or stitched single-peer shards.
3. **Anti-P0-3 (Immutable raw-shard quarantine checksums):**
   :func:`compute_raw_shard_checksums` writes write-once ``raw_shard_checksums.json``
   inside ``shard_dir``, refuses silent quarantine wiping or post-hoc tampering, and
   aborts if ``max_drift > 0.15``.
4. **Combined release provenance receipt:**
   :func:`build_release_provenance_receipt` binds the pre-run ledger count, validated
   release batch, immutable shard checksums, and optional private pack manifest digest
   into one auditable JSON-serializable record.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

EVAL_LEDGER_RELPATH = Path("ledger") / "eval_ledger.jsonl"
EVAL_LEDGER_SCHEMA = "apin.eval_ledger_entry.v1"
LEDGER_KIND_BATCH_PRE_RUN = "batch_pre_run"
LEDGER_KIND_SHARD_LAUNCH = "shard_launch"
RAW_SHARD_CHECKSUMS_FILENAME = "raw_shard_checksums.json"
RAW_SHARD_CHECKSUMS_SCHEMA = "apin.raw_shard_checksums.v1"
RELEASE_PROVENANCE_SCHEMA = "apin.release_provenance.v1"

DEFAULT_MAX_BATCH_WINDOW_HOURS = 48.0
QUARANTINE_DRIFT_THRESHOLD = 0.05
MAX_ALLOWED_DRIFT = 0.15
_GENESIS_SHA256 = "0" * 64
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SHARD_SCHEMA = "apin.shard_result.v1"


class ProvenanceError(ValueError):
    """Raised whenever any provenance, ledger, batch-coherence, or quarantine invariant is violated."""


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_git_sha(value: Any, *, field_name: str = "numenomics_git_sha") -> str:
    if not isinstance(value, str) or not _GIT_SHA_RE.match(value.strip()):
        raise ProvenanceError(
            f"{field_name} must be a 7-40 char hex git SHA, got {value!r}"
        )
    return value.strip().lower()


def _parse_utc_timestamp(value: Any, *, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceError(f"{label} must be a non-empty ISO-8601 timestamp string, got {value!r}")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ProvenanceError(f"{label} is not a valid ISO-8601 timestamp ({value!r}): {exc}") from exc
    if dt.tzinfo is None:
        raise ProvenanceError(f"{label} must include an explicit timezone offset (UTC recommended): {value!r}")
    return dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Anti-P0-1: Pre-run atomic evaluation ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalLedgerRecord:
    """One immutable pre-run entry in ``<pack_dir>/ledger/eval_ledger.jsonl``."""

    schema: str
    entry_index: int
    prior_private_eval_count: int
    release_batch_id: str
    numenomics_git_sha: str
    split: str
    phase: str
    recorded_at: str
    prev_entry_sha256: str
    entry_sha256: str
    ledger_path: Path
    metadata: Mapping[str, Any]
    entry_kind: str = LEDGER_KIND_BATCH_PRE_RUN
    plan_id: str | None = None
    manifest_sha256: str | None = None
    shard: int | None = None
    parent_entry_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "entry_kind": self.entry_kind,
            "entry_index": self.entry_index,
            "prior_private_eval_count": self.prior_private_eval_count,
            "release_batch_id": self.release_batch_id,
            "numenomics_git_sha": self.numenomics_git_sha,
            "split": self.split,
            "phase": self.phase,
            "recorded_at": self.recorded_at,
            "prev_entry_sha256": self.prev_entry_sha256,
            "entry_sha256": self.entry_sha256,
            "metadata": dict(self.metadata),
        }
        if self.plan_id is not None:
            out["plan_id"] = self.plan_id
        if self.manifest_sha256 is not None:
            out["manifest_sha256"] = self.manifest_sha256
        if self.shard is not None:
            out["shard"] = self.shard
        if self.parent_entry_sha256 is not None:
            out["parent_entry_sha256"] = self.parent_entry_sha256
        return out


def _parse_and_verify_ledger_lines(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    raw_text = ledger_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return []
    entries: list[dict[str, Any]] = []
    batch_count = 0
    expected_prev = _GENESIS_SHA256
    batch_entries_by_sha: dict[str, dict[str, Any]] = {}
    for idx, line in enumerate(raw_text.splitlines()):
        if not line.strip():
            raise ProvenanceError(f"eval ledger contains blank line at index {idx}: {ledger_path}")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProvenanceError(f"corrupt JSON in eval ledger line {idx}: {exc}") from exc
        if not isinstance(obj, dict) or obj.get("schema") != EVAL_LEDGER_SCHEMA:
            raise ProvenanceError(f"invalid eval ledger entry schema at line {idx}")
        if obj.get("entry_index") != idx:
            raise ProvenanceError(
                f"eval ledger index discontinuity at line {idx}: got {obj.get('entry_index')!r}"
            )
        entry_kind = str(obj.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN)
        if entry_kind not in (LEDGER_KIND_BATCH_PRE_RUN, LEDGER_KIND_SHARD_LAUNCH):
            raise ProvenanceError(f"invalid eval ledger entry_kind at line {idx}: {entry_kind!r}")
        if entry_kind == LEDGER_KIND_BATCH_PRE_RUN:
            if obj.get("prior_private_eval_count") != batch_count:
                raise ProvenanceError(
                    f"eval ledger prior_private_eval_count mismatch at line {idx}: "
                    f"expected {batch_count}, got {obj.get('prior_private_eval_count')!r}"
                )
        else:
            parent_sha = obj.get("parent_entry_sha256")
            if not isinstance(parent_sha, str) or parent_sha not in batch_entries_by_sha:
                raise ProvenanceError(
                    f"eval ledger shard_launch at line {idx} references unknown parent_entry_sha256 {parent_sha!r}"
                )
            parent = batch_entries_by_sha[parent_sha]
            if obj.get("prior_private_eval_count") != parent.get("prior_private_eval_count"):
                raise ProvenanceError(
                    f"eval ledger shard_launch prior_private_eval_count mismatch at line {idx}"
                )
        if obj.get("prev_entry_sha256") != expected_prev:
            raise ProvenanceError(
                f"eval ledger hash chain broken at line {idx}: "
                f"expected prev={expected_prev}, got {obj.get('prev_entry_sha256')!r}"
            )
        body = {k: v for k, v in obj.items() if k != "entry_sha256"}
        recomputed = _sha256_bytes(_canonical_json_bytes(body))
        if obj.get("entry_sha256") != recomputed:
            raise ProvenanceError(
                f"eval ledger entry_sha256 tamper detected at line {idx}: "
                f"expected {recomputed}, got {obj.get('entry_sha256')!r}"
            )
        if entry_kind == LEDGER_KIND_BATCH_PRE_RUN:
            batch_entries_by_sha[recomputed] = obj
            batch_count += 1
        expected_prev = recomputed
        entries.append(obj)
    return entries


def _normalize_sha256(value: Any, *, field_name: str = "worker_sha256") -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.match(value.strip()):
        raise ProvenanceError(f"{field_name} must be a 64-char hex SHA-256 digest, got {value!r}")
    return value.strip().lower()


def _recompute_and_validate_calibration(
    doc: Mapping[str, Any],
    *,
    label: str,
    quarantine_threshold: float = QUARANTINE_DRIFT_THRESHOLD,
) -> tuple[float, bool]:
    """Recompute calibration drift from raw ``before_s`` / ``after_s`` timings; never trust stored flags."""
    cal = doc.get("calibration")
    if not isinstance(cal, Mapping):
        raise ProvenanceError(f"{label} missing calibration block")
    raw_before = cal.get("before_s")
    raw_after = cal.get("after_s")
    if (
        raw_before is None
        or raw_after is None
        or isinstance(raw_before, bool)
        or isinstance(raw_after, bool)
        or not isinstance(raw_before, (int, float))
        or not isinstance(raw_after, (int, float))
    ):
        raise ProvenanceError(
            f"{label} calibration missing numeric before_s/after_s: before_s={raw_before!r}, after_s={raw_after!r}"
        )
    before_s = float(raw_before)
    after_s = float(raw_after)
    if not (before_s > 0.0 and math.isfinite(before_s) and after_s >= 0.0 and math.isfinite(after_s)):
        raise ProvenanceError(
            f"{label} calibration has invalid before_s={before_s!r} / after_s={after_s!r}"
        )
    recomputed = abs(after_s / before_s - 1.0)
    if not math.isfinite(recomputed):
        raise ProvenanceError(f"{label} recomputed calibration drift is non-finite")

    raw_stored_drift = cal.get("drift")
    if raw_stored_drift is not None:
        if isinstance(raw_stored_drift, bool) or not isinstance(raw_stored_drift, (int, float)):
            raise ProvenanceError(f"{label} non-numeric stored calibration.drift: {raw_stored_drift!r}")
        stored_drift = float(raw_stored_drift)
        if not math.isfinite(stored_drift) or abs(stored_drift - recomputed) > max(1e-6, 1e-5 * recomputed):
            raise ProvenanceError(
                f"{label} calibration.drift mismatch: stored={stored_drift!r} != "
                f"recomputed={recomputed:.8f} from before_s={before_s}, after_s={after_s}"
            )

    raw_limit = cal.get("limit", quarantine_threshold)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, (int, float)) or not math.isfinite(float(raw_limit)):
        raise ProvenanceError(f"{label} invalid calibration.limit: {raw_limit!r}")
    eff_threshold = min(float(raw_limit), float(quarantine_threshold))
    if eff_threshold <= 0.0:
        raise ProvenanceError(f"{label} invalid calibration.limit: {raw_limit!r}")

    is_quarantined = bool(doc.get("quarantined", False))
    if recomputed > eff_threshold and not is_quarantined:
        raise ProvenanceError(
            f"{label} unflagged quarantine bypass: recomputed drift={recomputed:.4f} > "
            f"{eff_threshold:.4f} but quarantined={is_quarantined!r}"
        )
    return recomputed, is_quarantined


def _record_from_entry_dict(entry: Mapping[str, Any], ledger_path: Path) -> EvalLedgerRecord:
    meta = dict(entry.get("metadata") or {})
    plan_id = entry.get("plan_id") if entry.get("plan_id") is not None else meta.get("plan_id")
    manifest_sha = (
        entry.get("manifest_sha256")
        if entry.get("manifest_sha256") is not None
        else meta.get("manifest_sha256")
    )
    raw_shard = entry.get("shard") if entry.get("shard") is not None else meta.get("shard")
    shard_val = int(raw_shard) if isinstance(raw_shard, int) and not isinstance(raw_shard, bool) else None
    return EvalLedgerRecord(
        schema=str(entry["schema"]),
        entry_kind=str(entry.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN),
        entry_index=int(entry["entry_index"]),
        prior_private_eval_count=int(entry["prior_private_eval_count"]),
        release_batch_id=str(entry["release_batch_id"]),
        numenomics_git_sha=str(entry["numenomics_git_sha"]),
        split=str(entry["split"]),
        phase=str(entry["phase"]),
        recorded_at=str(entry["recorded_at"]),
        prev_entry_sha256=str(entry["prev_entry_sha256"]),
        entry_sha256=str(entry["entry_sha256"]),
        ledger_path=ledger_path,
        metadata=meta,
        plan_id=str(plan_id) if plan_id is not None else None,
        manifest_sha256=str(manifest_sha) if manifest_sha is not None else None,
        shard=shard_val,
        parent_entry_sha256=str(entry["parent_entry_sha256"]) if entry.get("parent_entry_sha256") is not None else None,
    )


def _entry_field(entry: Mapping[str, Any], key: str) -> Any:
    if entry.get(key) is not None:
        return entry[key]
    meta = entry.get("metadata")
    if isinstance(meta, Mapping):
        return meta.get(key)
    return None


def _count_batch_entries(entries: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for e in entries
        if str(e.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN) == LEDGER_KIND_BATCH_PRE_RUN
    )


def _launched_shards_for_batch(entries: Sequence[Mapping[str, Any]], batch_entry_sha: str) -> set[int]:
    launched: set[int] = set()
    for e in entries:
        kind = str(e.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN)
        if kind == LEDGER_KIND_BATCH_PRE_RUN and e.get("entry_sha256") == batch_entry_sha:
            sh = _entry_field(e, "shard")
            if isinstance(sh, int) and not isinstance(sh, bool):
                launched.add(sh)
        elif kind == LEDGER_KIND_SHARD_LAUNCH and e.get("parent_entry_sha256") == batch_entry_sha:
            sh = _entry_field(e, "shard")
            if isinstance(sh, int) and not isinstance(sh, bool):
                launched.add(sh)
    return launched


def _write_ledger_line(ledger_path: Path, body: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    entry_sha = _sha256_bytes(_canonical_json_bytes(body))
    full_entry = {**body, "entry_sha256": entry_sha}
    line_bytes = _canonical_json_bytes(full_entry) + b"\n"
    fd = os.open(str(ledger_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = 0
        while written < len(line_bytes):
            n = os.write(fd, line_bytes[written:])
            if n <= 0:
                raise ProvenanceError(f"short write while appending to {ledger_path}")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    return full_entry, entry_sha


def find_eval_ledger_entry(
    pack_dir: Path | str,
    *,
    release_batch_id: str,
    numenomics_git_sha: str | None = None,
    split: str | None = None,
    plan_id: str | None = None,
    manifest_sha256: str | None = None,
    ledger_entry_sha256: str | None = None,
    batch_start_at: str | datetime | None = None,
) -> EvalLedgerRecord:
    """Locate and verify a pre-run batch ledger record (fail closed if absent, mismatched, or post-run)."""
    pack_root = Path(pack_dir).expanduser().resolve()
    ledger_path = pack_root / EVAL_LEDGER_RELPATH
    entries = _parse_and_verify_ledger_lines(ledger_path)
    batch_entries = [
        e for e in entries
        if str(e.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN) == LEDGER_KIND_BATCH_PRE_RUN
    ]

    if ledger_entry_sha256 is not None:
        norm_lsha = _normalize_sha256(ledger_entry_sha256, field_name="ledger_entry_sha256")
        matches = [e for e in batch_entries if e.get("entry_sha256") == norm_lsha]
        if not matches:
            raise ProvenanceError(
                f"eval ledger entry_sha256 {norm_lsha!r} not found as a batch_pre_run record in {ledger_path}"
            )
        entry = matches[0]
        if entry.get("release_batch_id") != release_batch_id:
            raise ProvenanceError(
                f"eval ledger release_batch_id mismatch for entry {norm_lsha!r}: "
                f"ledger={entry.get('release_batch_id')!r} != {release_batch_id!r}"
            )
    else:
        matches = [
            e for e in batch_entries
            if e.get("release_batch_id") == release_batch_id
            and (plan_id is None or _entry_field(e, "plan_id") == plan_id)
            and (manifest_sha256 is None or _entry_field(e, "manifest_sha256") == manifest_sha256)
        ]
        if not matches:
            raise ProvenanceError(
                f"missing pre-run eval ledger record for release_batch_id={release_batch_id!r} "
                f"(plan_id={plan_id!r}, manifest_sha256={manifest_sha256!r}) in {ledger_path}"
            )
        entry = matches[-1]

    if numenomics_git_sha is not None:
        norm_sha = _normalize_git_sha(numenomics_git_sha)
        if entry.get("numenomics_git_sha") != norm_sha:
            raise ProvenanceError(
                f"eval ledger numenomics_git_sha mismatch for {release_batch_id!r}: "
                f"ledger={entry.get('numenomics_git_sha')!r} != {norm_sha!r}"
            )
    if split is not None and entry.get("split") != split:
        raise ProvenanceError(
            f"eval ledger split mismatch for {release_batch_id!r}: "
            f"ledger={entry.get('split')!r} != {split!r}"
        )
    if plan_id is not None and _entry_field(entry, "plan_id") != plan_id:
        raise ProvenanceError(
            f"eval ledger plan_id mismatch for {release_batch_id!r}: "
            f"ledger={_entry_field(entry, 'plan_id')!r} != {plan_id!r}"
        )
    if manifest_sha256 is not None and _entry_field(entry, "manifest_sha256") != manifest_sha256:
        raise ProvenanceError(
            f"eval ledger manifest_sha256 mismatch for {release_batch_id!r}: "
            f"ledger={_entry_field(entry, 'manifest_sha256')!r} != {manifest_sha256!r}"
        )

    if batch_start_at is not None:
        ledger_dt = _parse_utc_timestamp(entry.get("recorded_at"), label="eval_ledger.recorded_at")
        start_dt = (
            batch_start_at.astimezone(timezone.utc)
            if isinstance(batch_start_at, datetime)
            else _parse_utc_timestamp(batch_start_at, label="batch.window_start")
        )
        if ledger_dt > start_dt:
            raise ProvenanceError(
                f"post-run eval ledger rejected: ledger recorded_at ({ledger_dt.isoformat()}) > "
                f"batch window_start ({start_dt.isoformat()})"
            )

    return _record_from_entry_dict(entry, ledger_path)


def ensure_eval_ledger_entry(
    pack_dir: Path | str,
    batch_meta: Mapping[str, Any],
) -> EvalLedgerRecord:
    """Atomically record a pre-run evaluation or attach a first-time sibling shard launch.

    Anti-cherry-picking invariants:
    - Ledger reuse is strictly keyed on ``(release_batch_id, numenomics_git_sha, split, plan_id, manifest_sha256)``.
      Any distinct ``plan_id`` or ``manifest_sha256`` (even under the same ``release_batch_id`` and
      ``numenomics_git_sha``) appends a new ``batch_pre_run`` entry and increments ``prior_private_eval_count``.
    - Each sibling shard's first launch appends a ``shard_launch`` line referencing the active
      ``batch_pre_run`` entry without double-counting sibling shards of one run.
    - Rerunning an already-launched shard of the same plan/batch starts a **new** ``batch_pre_run``
      entry with incremented ``prior_private_eval_count`` and a fresh ``entry_sha256``, so repeat
      runs are always counted and cannot be silently mixed with prior shard outputs.
    """
    pack_root = Path(pack_dir).expanduser().resolve()
    if not pack_root.exists() or not pack_root.is_dir():
        raise ProvenanceError(f"pack_dir does not exist or is not a directory: {pack_root}")
    if not isinstance(batch_meta, Mapping):
        raise ProvenanceError("batch_meta must be a mapping")

    release_batch_id = batch_meta.get("release_batch_id")
    if not isinstance(release_batch_id, str) or not release_batch_id.strip():
        raise ProvenanceError("batch_meta.release_batch_id must be a non-empty string")
    release_batch_id = release_batch_id.strip()

    git_sha = _normalize_git_sha(batch_meta.get("numenomics_git_sha"), field_name="batch_meta.numenomics_git_sha")

    split = batch_meta.get("split")
    if not isinstance(split, str) or not split.strip():
        raise ProvenanceError("batch_meta.split must be a non-empty string")
    split = split.strip()

    plan_id = batch_meta.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise ProvenanceError("batch_meta.plan_id must be a non-empty string")
    plan_id = plan_id.strip()

    manifest_sha256 = _normalize_sha256(batch_meta.get("manifest_sha256"), field_name="batch_meta.manifest_sha256")

    raw_shard = batch_meta.get("shard")
    if raw_shard is None or isinstance(raw_shard, bool) or not isinstance(raw_shard, int) or raw_shard < 0:
        raise ProvenanceError(f"batch_meta.shard must be a non-negative int, got {raw_shard!r}")
    shard_idx = int(raw_shard)

    phase = str(batch_meta.get("phase") or "pre_run").strip()
    if phase != "pre_run":
        raise ProvenanceError(f"eval ledger entries must be recorded pre-run (phase='pre_run'), got {phase!r}")

    recorded_raw = batch_meta.get("recorded_at")
    recorded_at = (
        datetime.now(timezone.utc).isoformat()
        if recorded_raw is None
        else _parse_utc_timestamp(recorded_raw, label="batch_meta.recorded_at").isoformat()
    )

    reserved_keys = {
        "release_batch_id", "numenomics_git_sha", "split", "phase",
        "recorded_at", "plan_id", "manifest_sha256", "shard",
    }
    extra_meta = {k: v for k, v in batch_meta.items() if k not in reserved_keys}
    try:
        _canonical_json_bytes(extra_meta)
    except (TypeError, ValueError) as exc:
        raise ProvenanceError(f"batch_meta contains non-JSON-serializable values: {exc}") from exc

    ledger_dir = pack_root / EVAL_LEDGER_RELPATH.parent
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = pack_root / EVAL_LEDGER_RELPATH
    lock_path = ledger_dir / ".eval_ledger.lock"

    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing = _parse_and_verify_ledger_lines(ledger_path)
        prev_sha = existing[-1]["entry_sha256"] if existing else _GENESIS_SHA256
        next_index = len(existing)

        matching_batches = [
            e
            for e in existing
            if str(e.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN) == LEDGER_KIND_BATCH_PRE_RUN
            and e.get("release_batch_id") == release_batch_id
            and e.get("numenomics_git_sha") == git_sha
            and e.get("split") == split
            and _entry_field(e, "plan_id") == plan_id
            and _entry_field(e, "manifest_sha256") == manifest_sha256
        ]

        if matching_batches:
            latest_batch = matching_batches[-1]
            batch_sha = str(latest_batch["entry_sha256"])
            launched = _launched_shards_for_batch(existing, batch_sha)
            if shard_idx not in launched:
                shard_body: dict[str, Any] = {
                    "schema": EVAL_LEDGER_SCHEMA,
                    "entry_kind": LEDGER_KIND_SHARD_LAUNCH,
                    "entry_index": next_index,
                    "prior_private_eval_count": int(latest_batch["prior_private_eval_count"]),
                    "release_batch_id": release_batch_id,
                    "numenomics_git_sha": git_sha,
                    "split": split,
                    "plan_id": plan_id,
                    "manifest_sha256": manifest_sha256,
                    "shard": shard_idx,
                    "phase": phase,
                    "recorded_at": recorded_at,
                    "parent_entry_sha256": batch_sha,
                    "prev_entry_sha256": prev_sha,
                    "metadata": extra_meta,
                }
                _write_ledger_line(ledger_path, shard_body)
                return _record_from_entry_dict(latest_batch, ledger_path)

        prior_count = _count_batch_entries(existing)
        batch_meta_out = dict(extra_meta)
        if matching_batches:
            batch_meta_out["rerun_of_entry_sha256"] = str(matching_batches[-1]["entry_sha256"])
        batch_body: dict[str, Any] = {
            "schema": EVAL_LEDGER_SCHEMA,
            "entry_kind": LEDGER_KIND_BATCH_PRE_RUN,
            "entry_index": next_index,
            "prior_private_eval_count": prior_count,
            "release_batch_id": release_batch_id,
            "numenomics_git_sha": git_sha,
            "split": split,
            "plan_id": plan_id,
            "manifest_sha256": manifest_sha256,
            "shard": shard_idx,
            "phase": phase,
            "recorded_at": recorded_at,
            "prev_entry_sha256": prev_sha,
            "metadata": batch_meta_out,
        }
        full_entry, _ = _write_ledger_line(ledger_path, batch_body)
        return _record_from_entry_dict(full_entry, ledger_path)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def read_eval_ledger(pack_dir: Path | str) -> list[dict[str, Any]]:
    """Read and hash-chain verify ``<pack_dir>/ledger/eval_ledger.jsonl``."""
    ledger_path = Path(pack_dir).expanduser().resolve() / EVAL_LEDGER_RELPATH
    return _parse_and_verify_ledger_lines(ledger_path)


def append_eval_ledger(
    pack_dir: Path | str,
    batch_meta: Mapping[str, Any],
) -> EvalLedgerRecord:
    """Atomically append a pre-run record to ``<pack_dir>/ledger/eval_ledger.jsonl``.

    Must be invoked *before* private-holdout sampling begins. Uses an exclusive
    ``fcntl.flock`` lock + ``O_APPEND`` + ``os.fsync`` so concurrent invocations
    serialize cleanly and ``prior_private_eval_count`` is exact and tamper-evident.
    """
    pack_root = Path(pack_dir).expanduser().resolve()
    if not pack_root.exists() or not pack_root.is_dir():
        raise ProvenanceError(f"pack_dir does not exist or is not a directory: {pack_root}")
    if not isinstance(batch_meta, Mapping):
        raise ProvenanceError("batch_meta must be a mapping")

    release_batch_id = batch_meta.get("release_batch_id")
    if not isinstance(release_batch_id, str) or not release_batch_id.strip():
        raise ProvenanceError("batch_meta.release_batch_id must be a non-empty string")
    release_batch_id = release_batch_id.strip()

    git_sha = _normalize_git_sha(batch_meta.get("numenomics_git_sha"), field_name="batch_meta.numenomics_git_sha")

    split = batch_meta.get("split")
    if not isinstance(split, str) or not split.strip():
        raise ProvenanceError("batch_meta.split must be a non-empty string")
    split = split.strip()

    phase = str(batch_meta.get("phase") or "pre_run").strip()
    if phase != "pre_run":
        raise ProvenanceError(f"eval ledger entries must be recorded pre-run (phase='pre_run'), got {phase!r}")

    recorded_raw = batch_meta.get("recorded_at")
    if recorded_raw is None:
        recorded_at = datetime.now(timezone.utc).isoformat()
    else:
        recorded_at = _parse_utc_timestamp(recorded_raw, label="batch_meta.recorded_at").isoformat()

    extra_meta = {
        k: v
        for k, v in batch_meta.items()
        if k not in ("release_batch_id", "numenomics_git_sha", "split", "phase", "recorded_at")
    }
    # Ensure metadata is strictly JSON-serializable without NaN/Inf.
    try:
        _canonical_json_bytes(extra_meta)
    except (TypeError, ValueError) as exc:
        raise ProvenanceError(f"batch_meta contains non-JSON-serializable values: {exc}") from exc

    ledger_dir = pack_root / EVAL_LEDGER_RELPATH.parent
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = pack_root / EVAL_LEDGER_RELPATH
    lock_path = ledger_dir / ".eval_ledger.lock"

    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing = _parse_and_verify_ledger_lines(ledger_path)
        if any(e.get("release_batch_id") == release_batch_id for e in existing):
            raise ProvenanceError(
                f"duplicate release_batch_id {release_batch_id!r} already recorded in eval ledger"
            )
        prior_count = _count_batch_entries(existing)
        prev_sha = existing[-1]["entry_sha256"] if existing else _GENESIS_SHA256

        body: dict[str, Any] = {
            "schema": EVAL_LEDGER_SCHEMA,
            "entry_kind": LEDGER_KIND_BATCH_PRE_RUN,
            "entry_index": len(existing),
            "prior_private_eval_count": prior_count,
            "release_batch_id": release_batch_id,
            "numenomics_git_sha": git_sha,
            "split": split,
            "phase": phase,
            "recorded_at": recorded_at,
            "prev_entry_sha256": prev_sha,
            "metadata": extra_meta,
        }
        full_entry, _ = _write_ledger_line(ledger_path, body)
        return _record_from_entry_dict(full_entry, ledger_path)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


# ---------------------------------------------------------------------------
# Anti-P0-2: Single-session, single-SHA, bounded-window, anti-stitching guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReleaseBatchValidationReport:
    """Verified single-session, single-SHA release batch provenance summary."""

    release_batch_id: str
    numenomics_git_sha: str
    worker_sha256: str | None
    plan_id: str | None
    n_shards: int
    methods: tuple[str, ...]
    window_start: str
    window_end: str
    window_hours: float
    max_window_hours: float
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "release_batch_id": self.release_batch_id,
            "numenomics_git_sha": self.numenomics_git_sha,
            "worker_sha256": self.worker_sha256,
            "plan_id": self.plan_id,
            "n_shards": self.n_shards,
            "methods": list(self.methods),
            "window_start": self.window_start,
            "window_end": self.window_end,
            "window_hours": round(self.window_hours, 6),
            "max_window_hours": self.max_window_hours,
            "valid": self.valid,
        }


def _load_shard_doc(item: Mapping[str, Any] | Path | str, idx: int) -> Mapping[str, Any]:
    if isinstance(item, Mapping):
        return item
    path = Path(item)
    if not path.is_file():
        raise ProvenanceError(f"shard[{idx}] file missing: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProvenanceError(f"shard[{idx}] invalid JSON ({path.name}): {exc}") from exc
    if not isinstance(doc, Mapping):
        raise ProvenanceError(f"shard[{idx}] must be a JSON object")
    return doc


def _extract_shard_field(shard: Mapping[str, Any], key: str) -> Any:
    if shard.get(key) is not None:
        return shard[key]
    prov = shard.get("provenance")
    if isinstance(prov, Mapping) and prov.get(key) is not None:
        return prov[key]
    return None


def _extract_shard_timestamps(shard: Mapping[str, Any], idx: int) -> tuple[datetime, datetime]:
    prov = shard.get("provenance") if isinstance(shard.get("provenance"), Mapping) else {}
    runtime = shard.get("runtime") if isinstance(shard.get("runtime"), Mapping) else {}

    started_raw = (
        shard.get("started_at")
        or prov.get("started_at")
        or runtime.get("started_at")
    )
    completed_raw = (
        shard.get("completed_at")
        or prov.get("completed_at")
        or runtime.get("completed_at")
    )
    single_raw = (
        shard.get("recorded_at")
        or shard.get("timestamp")
        or prov.get("recorded_at")
        or prov.get("timestamp")
        or runtime.get("recorded_at")
        or runtime.get("timestamp")
    )

    if started_raw is not None and completed_raw is not None:
        start_dt = _parse_utc_timestamp(started_raw, label=f"shard[{idx}].started_at")
        end_dt = _parse_utc_timestamp(completed_raw, label=f"shard[{idx}].completed_at")
        if end_dt < start_dt:
            raise ProvenanceError(
                f"shard[{idx}] completed_at ({end_dt.isoformat()}) precedes started_at ({start_dt.isoformat()})"
            )
        return start_dt, end_dt
    if started_raw is not None:
        dt = _parse_utc_timestamp(started_raw, label=f"shard[{idx}].started_at")
        return dt, dt
    if completed_raw is not None:
        dt = _parse_utc_timestamp(completed_raw, label=f"shard[{idx}].completed_at")
        return dt, dt
    if single_raw is not None:
        dt = _parse_utc_timestamp(single_raw, label=f"shard[{idx}].timestamp")
        return dt, dt
    raise ProvenanceError(
        f"shard[{idx}] missing execution timestamp (started_at/completed_at/recorded_at)"
    )


def validate_release_batch(
    shards: Sequence[Mapping[str, Any] | Path | str],
    *,
    max_window_hours: float = DEFAULT_MAX_BATCH_WINDOW_HOURS,
    max_drift_limit: float = MAX_ALLOWED_DRIFT,
    expected_methods: Sequence[str] | None = None,
    expected_shards: Sequence[int] | None = None,
    require_multi_peer: bool = True,
    require_worker_sha256: bool = True,
) -> ReleaseBatchValidationReport:
    """Enforce Anti-P0-2 single-session, single-SHA, bounded-window, non-stitched release batch.

    Fails closed (:class:`ProvenanceError`) on:
    - Empty shard list or missing/extra shards relative to ``expected_shards``.
    - Missing or mismatched ``release_batch_id`` across shards.
    - Missing or mixed ``numenomics_git_sha`` / ``engine_sha`` across shards or rows.
    - Missing (when ``require_worker_sha256=True``) or mixed ``worker_sha256`` across shards or rows.
    - Mixed ``plan_id`` or duplicate shard indices.
    - Missing timestamps or total batch window exceeding ``max_window_hours`` (default 48h).
    - Recomputed calibration drift exceeding ``max_drift_limit`` (default 0.15) or unflagged quarantine.
    - Stitched single-peer shards (a shard containing only one peer when the batch compares
      multiple peers, or a ``(case_id, seed)`` block split across multiple shards / missing peers).
    """
    if not shards:
        raise ProvenanceError("release batch has zero shards")
    if not math.isfinite(max_window_hours) or max_window_hours <= 0.0:
        raise ProvenanceError(f"max_window_hours must be positive finite, got {max_window_hours!r}")
    if not math.isfinite(max_drift_limit) or max_drift_limit <= 0.0:
        raise ProvenanceError(f"max_drift_limit must be positive finite, got {max_drift_limit!r}")

    docs = [_load_shard_doc(s, i) for i, s in enumerate(shards)]

    batch_ids: set[str] = set()
    git_shas: set[str] = set()
    worker_shas: set[str] = set()
    plan_ids: set[str] = set()
    seen_shard_indices: set[int] = set()
    all_timestamps: list[datetime] = []

    shard_method_sets: list[set[str]] = []
    block_to_shard: dict[tuple[str, int], int] = {}
    block_methods: dict[tuple[str, int], set[str]] = {}

    for idx, doc in enumerate(docs):
        raw_bid = _extract_shard_field(doc, "release_batch_id")
        if not isinstance(raw_bid, str) or not raw_bid.strip():
            raise ProvenanceError(f"shard[{idx}] missing release_batch_id")
        batch_ids.add(raw_bid.strip())

        raw_sha = _extract_shard_field(doc, "numenomics_git_sha")
        norm_sha = _normalize_git_sha(raw_sha, field_name=f"shard[{idx}].numenomics_git_sha")
        git_shas.add(norm_sha)

        raw_wsha = _extract_shard_field(doc, "worker_sha256")
        shard_wsha: str | None = None
        if raw_wsha is not None:
            shard_wsha = _normalize_sha256(raw_wsha, field_name=f"shard[{idx}].worker_sha256")
            worker_shas.add(shard_wsha)
        elif require_worker_sha256:
            raise ProvenanceError(f"shard[{idx}] missing required worker_sha256")

        raw_pid = doc.get("plan_id")
        if raw_pid is not None:
            plan_ids.add(str(raw_pid))

        raw_sidx = doc.get("shard")
        if raw_sidx is not None:
            if isinstance(raw_sidx, bool) or not isinstance(raw_sidx, int):
                raise ProvenanceError(f"shard[{idx}] invalid shard index {raw_sidx!r}")
            sidx = int(raw_sidx)
            if sidx in seen_shard_indices:
                raise ProvenanceError(f"duplicate shard index {sidx} in release batch")
            seen_shard_indices.add(sidx)
        elif expected_shards is not None:
            raise ProvenanceError(f"shard[{idx}] missing shard index")

        # Always recompute calibration drift from raw timings and enforce drift + quarantine gates.
        recomputed_drift, _ = _recompute_and_validate_calibration(doc, label=f"shard[{idx}]")
        if recomputed_drift > max_drift_limit:
            raise ProvenanceError(
                f"shard[{idx}] recomputed drift={recomputed_drift:.4f} exceeds limit {max_drift_limit:.4f}"
            )

        t_start, t_end = _extract_shard_timestamps(doc, idx)
        all_timestamps.extend((t_start, t_end))

        rows = doc.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ProvenanceError(f"shard[{idx}] missing non-empty rows list")

        methods_in_shard: set[str] = set()
        declared_methods = doc.get("methods")
        if isinstance(declared_methods, list):
            for m in declared_methods:
                if isinstance(m, str) and m.strip():
                    methods_in_shard.add(m.strip())

        row_methods: set[str] = set()
        for r_idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ProvenanceError(f"shard[{idx}].rows[{r_idx}] must be a mapping")
            diags = row.get("diagnostics") if isinstance(row.get("diagnostics"), Mapping) else {}
            for sha_key, raw_row_sha in (
                ("numenomics_git_sha", row.get("numenomics_git_sha")),
                ("engine_sha", row.get("engine_sha")),
                ("diagnostics.numenomics_git_sha", diags.get("numenomics_git_sha")),
                ("diagnostics.engine_sha", diags.get("engine_sha")),
            ):
                if raw_row_sha is not None:
                    row_norm_sha = _normalize_git_sha(
                        raw_row_sha,
                        field_name=f"shard[{idx}].rows[{r_idx}].{sha_key}",
                    )
                    if row_norm_sha != norm_sha:
                        raise ProvenanceError(
                            f"mixed numenomics_git_sha/engine_sha inside shard[{idx}]: "
                            f"shard={norm_sha}, row[{r_idx}].{sha_key}={row_norm_sha}"
                        )
            for w_key, raw_row_wsha in (
                ("worker_sha256", row.get("worker_sha256")),
                ("diagnostics.worker_sha256", diags.get("worker_sha256")),
            ):
                if raw_row_wsha is not None:
                    row_norm_wsha = _normalize_sha256(
                        raw_row_wsha,
                        field_name=f"shard[{idx}].rows[{r_idx}].{w_key}",
                    )
                    if shard_wsha is not None and row_norm_wsha != shard_wsha:
                        raise ProvenanceError(
                            f"mixed worker_sha256 inside shard[{idx}]: "
                            f"shard={shard_wsha}, row[{r_idx}].{w_key}={row_norm_wsha}"
                        )
                    worker_shas.add(row_norm_wsha)
            m = row.get("method")
            if not isinstance(m, str) or not m.strip():
                raise ProvenanceError(f"shard[{idx}].rows[{r_idx}] missing method")
            m = m.strip()
            row_methods.add(m)
            cid = row.get("case_id")
            seed = row.get("seed")
            if isinstance(cid, str) and cid and isinstance(seed, int) and not isinstance(seed, bool):
                bkey = (cid, seed)
                prev_shard = block_to_shard.get(bkey)
                if prev_shard is not None and prev_shard != idx:
                    raise ProvenanceError(
                        f"stitched block detected: (case_id={cid!r}, seed={seed}) split across "
                        f"shards {prev_shard} and {idx} (paired methods must run in one shard)"
                    )
                block_to_shard[bkey] = idx
                block_methods.setdefault(bkey, set()).add(m)

        if declared_methods is not None and row_methods != methods_in_shard:
            raise ProvenanceError(
                f"shard[{idx}] declared methods {sorted(methods_in_shard)} != "
                f"observed row methods {sorted(row_methods)}"
            )
        shard_method_sets.append(row_methods)

    if len(batch_ids) != 1:
        raise ProvenanceError(f"mixed release_batch_id across shards: {sorted(batch_ids)}")
    if len(git_shas) != 1:
        raise ProvenanceError(f"mixed numenomics_git_sha across shards: {sorted(git_shas)}")
    if require_worker_sha256 and len(worker_shas) != 1:
        raise ProvenanceError(f"expected exactly one worker_sha256 across batch, got {sorted(worker_shas)}")
    if len(worker_shas) > 1:
        raise ProvenanceError(f"mixed worker_sha256 across shards: {sorted(worker_shas)}")
    if len(plan_ids) > 1:
        raise ProvenanceError(f"mixed plan_id across shards: {sorted(plan_ids)}")
    if expected_shards is not None:
        exp_shard_set = {int(s) for s in expected_shards}
        if seen_shard_indices != exp_shard_set:
            missing_s = sorted(exp_shard_set - seen_shard_indices)
            extra_s = sorted(seen_shard_indices - exp_shard_set)
            raise ProvenanceError(
                f"incomplete or mismatched shard set: missing={missing_s}, extra={extra_s}"
            )

    win_start = min(all_timestamps)
    win_end = max(all_timestamps)
    span_hours = (win_end - win_start).total_seconds() / 3600.0
    if (win_end - win_start) > timedelta(hours=max_window_hours):
        raise ProvenanceError(
            f"release batch execution window ({span_hours:.2f}h) exceeds maximum allowed "
            f"{max_window_hours:.2f}h ({win_start.isoformat()} -> {win_end.isoformat()})"
        )

    union_methods = set().union(*shard_method_sets)
    if expected_methods is not None:
        exp_set = {m.strip() for m in expected_methods if m.strip()}
        if not exp_set:
            raise ProvenanceError("expected_methods must be non-empty when provided")
        if union_methods != exp_set:
            raise ProvenanceError(
                f"release batch methods {sorted(union_methods)} != expected_methods {sorted(exp_set)}"
            )
    if require_multi_peer and len(union_methods) < 2:
        raise ProvenanceError(
            f"single-peer release batch rejected (observed methods={sorted(union_methods)}); "
            "paired release batches require >= 2 peers in the same session"
        )

    for idx, sm in enumerate(shard_method_sets):
        if len(sm) < 2 and (require_multi_peer or len(union_methods) >= 2):
            raise ProvenanceError(
                f"stitched single-peer shard detected at shard[{idx}]: "
                f"shard methods={sorted(sm)}, batch methods={sorted(union_methods)}"
            )
        if sm != union_methods:
            raise ProvenanceError(
                f"stitched/asymmetric peer set at shard[{idx}]: "
                f"shard methods={sorted(sm)} != batch methods={sorted(union_methods)}"
            )

    for (cid, seed), bmethods in sorted(block_methods.items()):
        if bmethods != union_methods:
            raise ProvenanceError(
                f"incomplete paired block (case_id={cid!r}, seed={seed}): "
                f"methods={sorted(bmethods)} != batch methods={sorted(union_methods)}"
            )

    return ReleaseBatchValidationReport(
        release_batch_id=next(iter(batch_ids)),
        numenomics_git_sha=next(iter(git_shas)),
        worker_sha256=next(iter(worker_shas)) if worker_shas else None,
        plan_id=next(iter(plan_ids)) if plan_ids else None,
        n_shards=len(docs),
        methods=tuple(sorted(union_methods)),
        window_start=win_start.isoformat(),
        window_end=win_end.isoformat(),
        window_hours=span_hours,
        max_window_hours=float(max_window_hours),
        valid=True,
    )


# ---------------------------------------------------------------------------
# Anti-P0-3: Write-once raw-shard quarantine checksums & max_drift <= 0.15 gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawShardChecksumEntry:
    """Checksum and calibration-drift metadata for one raw shard artifact."""

    filename: str
    sha256: str
    size_bytes: int
    shard: int | None
    drift: float
    quarantined: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "shard": self.shard,
            "drift": self.drift,
            "quarantined": self.quarantined,
        }


@dataclass(frozen=True)
class RawShardChecksumManifest:
    """Write-once ``raw_shard_checksums.json`` manifest."""

    schema: str
    checksums_path: Path
    recorded_at: str
    max_drift: float
    max_drift_limit: float
    quarantined_shards: tuple[str, ...]
    files: Mapping[str, RawShardChecksumEntry]
    verified_existing: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "recorded_at": self.recorded_at,
            "max_drift": self.max_drift,
            "max_drift_limit": self.max_drift_limit,
            "quarantined_shards": list(self.quarantined_shards),
            "files": {name: entry.to_dict() for name, entry in sorted(self.files.items())},
        }


def _discover_shard_files(shard_root: Path) -> list[Path]:
    shard_files: list[Path] = []
    for path in sorted(shard_root.glob("*.json")):
        if path.name == RAW_SHARD_CHECKSUMS_FILENAME:
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            if path.name.startswith("shard_"):
                raise ProvenanceError(f"corrupt shard JSON {path.name}: {exc}") from exc
            continue
        if isinstance(doc, Mapping) and (doc.get("schema") == _SHARD_SCHEMA or path.name.startswith("shard_")):
            shard_files.append(path)
    return shard_files


def _scan_raw_shards(
    shard_root: Path,
    *,
    max_drift_limit: float,
    allow_empty: bool = False,
) -> tuple[dict[str, RawShardChecksumEntry], float, tuple[str, ...]]:
    shard_files = _discover_shard_files(shard_root)
    if not shard_files:
        if allow_empty:
            return {}, 0.0, ()
        raise ProvenanceError(f"no raw shard JSON files found in {shard_root}")

    entries: dict[str, RawShardChecksumEntry] = {}
    drifts: list[float] = []
    quarantined: list[str] = []

    for path in shard_files:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProvenanceError(f"unreadable shard file {path.name}: {exc}") from exc
        if not isinstance(doc, Mapping):
            raise ProvenanceError(f"shard file {path.name} must be a JSON object")

        # Always recompute drift directly from raw before_s/after_s timings and enforce quarantine parity.
        drift, is_quarantined = _recompute_and_validate_calibration(doc, label=f"shard file {path.name}")
        raw_shard_idx = doc.get("shard")
        shard_idx = int(raw_shard_idx) if isinstance(raw_shard_idx, int) and not isinstance(raw_shard_idx, bool) else None

        entries[path.name] = RawShardChecksumEntry(
            filename=path.name,
            sha256=_sha256_file(path),
            size_bytes=path.stat().st_size,
            shard=shard_idx,
            drift=drift,
            quarantined=is_quarantined,
        )
        drifts.append(drift)
        if is_quarantined:
            quarantined.append(path.name)

    max_drift = max(drifts)
    if max_drift > max_drift_limit:
        raise ProvenanceError(
            f"aborting shard seal: max_drift={max_drift:.4f} exceeds limit {max_drift_limit:.4f} "
            f"in {shard_root}"
        )
    return entries, max_drift, tuple(sorted(quarantined))


def _verify_against_existing_checksums(
    checksums_path: Path,
    observed: Mapping[str, RawShardChecksumEntry],
    observed_max_drift: float,
    *,
    max_drift_limit: float,
) -> RawShardChecksumManifest:
    try:
        sealed = json.loads(checksums_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProvenanceError(f"corrupt {RAW_SHARD_CHECKSUMS_FILENAME}: {exc}") from exc

    if not isinstance(sealed, Mapping) or sealed.get("schema") != RAW_SHARD_CHECKSUMS_SCHEMA:
        raise ProvenanceError(f"unsupported {RAW_SHARD_CHECKSUMS_FILENAME} schema: {sealed.get('schema') if isinstance(sealed, Mapping) else None!r}")

    sealed_files = sealed.get("files")
    if not isinstance(sealed_files, Mapping) or not sealed_files:
        raise ProvenanceError(f"{RAW_SHARD_CHECKSUMS_FILENAME} missing 'files' map")

    sealed_quarantined = set(sealed.get("quarantined_shards") or ())

    # 1. Detect silent deletion / quarantine wiping.
    missing = sorted(set(sealed_files) - set(observed))
    if missing:
        wiped_q = sorted(set(missing) & sealed_quarantined)
        if wiped_q:
            raise ProvenanceError(
                f"silent quarantine wiping detected: sealed quarantined shard(s) removed: {wiped_q}"
            )
        raise ProvenanceError(f"raw shard file(s) missing after checksum sealing: {missing}")

    # 2. Detect unexpected post-seal additions.
    added = sorted(set(observed) - set(sealed_files))
    if added:
        raise ProvenanceError(
            f"refusing to overwrite write-once {RAW_SHARD_CHECKSUMS_FILENAME}: "
            f"unexpected shard file(s) added after sealing: {added}"
        )

    # 3. Verify every file's SHA-256 and quarantine bit remained untouched.
    for fname, s_entry in sorted(sealed_files.items()):
        obs = observed[fname]
        if obs.sha256 != s_entry.get("sha256"):
            if fname in sealed_quarantined or bool(s_entry.get("quarantined")):
                raise ProvenanceError(
                    f"tampering with sealed quarantined shard {fname!r}: "
                    f"expected sha256={s_entry.get('sha256')}, got {obs.sha256}"
                )
            raise ProvenanceError(
                f"raw shard checksum mismatch for {fname!r}: "
                f"expected {s_entry.get('sha256')}, got {obs.sha256}"
            )
        if bool(s_entry.get("quarantined")) and not obs.quarantined:
            raise ProvenanceError(f"quarantined flag stripped from {fname!r}")

    sealed_max_drift = float(sealed.get("max_drift", observed_max_drift))
    if not math.isfinite(sealed_max_drift) or sealed_max_drift > max_drift_limit:
        raise ProvenanceError(
            f"sealed max_drift={sealed_max_drift:.4f} exceeds limit {max_drift_limit:.4f}"
        )

    return RawShardChecksumManifest(
        schema=RAW_SHARD_CHECKSUMS_SCHEMA,
        checksums_path=checksums_path,
        recorded_at=str(sealed.get("recorded_at") or ""),
        max_drift=observed_max_drift,
        max_drift_limit=float(max_drift_limit),
        quarantined_shards=tuple(sorted(sealed_quarantined)),
        files=dict(observed),
        verified_existing=True,
    )


def compute_raw_shard_checksums(
    shard_dir: Path | str,
    *,
    max_drift_limit: float = MAX_ALLOWED_DRIFT,
    verify_only: bool = False,
    expected_files: Sequence[Path | str] | None = None,
) -> RawShardChecksumManifest:
    """Write write-once ``raw_shard_checksums.json``, block silent quarantine wiping, and abort if ``max_drift > 0.15``.

    - Always recomputes drift directly from raw ``before_s`` / ``after_s`` timings (never trusts
      stored ``drift`` or ``quarantined: false``).
    - When ``expected_files`` is provided, verifies every collected shard file matches the sealed
      file set in ``shard_dir`` by exact resolved path and SHA-256 digest.
    - On first run: aborts if ``max_drift > max_drift_limit`` (default ``0.15``), then writes
      ``raw_shard_checksums.json`` atomically with ``O_CREAT | O_EXCL`` (write-once).
    - On subsequent runs: refuses to overwrite; verifies every sealed shard's presence, SHA-256
      digest, recomputed drift, and quarantine status.
    """
    shard_root = Path(shard_dir).expanduser().resolve()
    if not shard_root.exists() or not shard_root.is_dir():
        raise ProvenanceError(f"shard_dir does not exist or is not a directory: {shard_root}")
    if not math.isfinite(max_drift_limit) or max_drift_limit <= 0.0:
        raise ProvenanceError(f"max_drift_limit must be positive finite, got {max_drift_limit!r}")

    checksums_path = shard_root / RAW_SHARD_CHECKSUMS_FILENAME
    has_existing = checksums_path.exists()
    observed, max_drift, quarantined = _scan_raw_shards(
        shard_root,
        max_drift_limit=max_drift_limit,
        allow_empty=has_existing,
    )

    if has_existing:
        manifest = _verify_against_existing_checksums(
            checksums_path,
            observed,
            max_drift,
            max_drift_limit=max_drift_limit,
        )
    else:
        if verify_only:
            raise ProvenanceError(f"missing write-once {RAW_SHARD_CHECKSUMS_FILENAME} in {shard_root}")

        recorded_at = datetime.now(timezone.utc).isoformat()
        manifest = RawShardChecksumManifest(
            schema=RAW_SHARD_CHECKSUMS_SCHEMA,
            checksums_path=checksums_path,
            recorded_at=recorded_at,
            max_drift=max_drift,
            max_drift_limit=float(max_drift_limit),
            quarantined_shards=quarantined,
            files=observed,
            verified_existing=False,
        )
        payload_bytes = (json.dumps(manifest.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

        try:
            fd = os.open(str(checksums_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                manifest = _verify_against_existing_checksums(
                    checksums_path,
                    observed,
                    max_drift,
                    max_drift_limit=max_drift_limit,
                )
            else:
                raise ProvenanceError(f"failed to create write-once {checksums_path}: {exc}") from exc
        else:
            try:
                written = 0
                while written < len(payload_bytes):
                    n = os.write(fd, payload_bytes[written:])
                    if n <= 0:
                        raise ProvenanceError(f"short write while writing {checksums_path}")
                    written += n
                os.fsync(fd)
            finally:
                os.close(fd)

    if expected_files is not None:
        exp_map: dict[str, Path] = {}
        for raw_p in expected_files:
            rp = Path(raw_p).expanduser().resolve()
            if not rp.is_file():
                raise ProvenanceError(f"collected shard file missing: {rp}")
            try:
                rel = rp.relative_to(shard_root)
            except ValueError:
                raise ProvenanceError(
                    f"collected shard {rp} does not reside inside sealed shard_dir {shard_root}"
                ) from None
            if len(rel.parts) != 1:
                raise ProvenanceError(
                    f"collected shard {rp} must reside directly inside sealed shard_dir {shard_root}"
                )
            if rel.name in exp_map:
                raise ProvenanceError(f"duplicate collected shard file: {rel.name}")
            exp_map[rel.name] = rp
        sealed_names = set(manifest.files)
        collected_names = set(exp_map)
        if collected_names != sealed_names:
            raise ProvenanceError(
                f"collected shard set mismatch vs sealed {shard_root}: "
                f"missing_from_collect={sorted(sealed_names - collected_names)}, "
                f"unsealed_collected={sorted(collected_names - sealed_names)}"
            )
        for name, rp in sorted(exp_map.items()):
            actual_sha = _sha256_file(rp)
            if actual_sha != manifest.files[name].sha256:
                raise ProvenanceError(
                    f"collected shard {name!r} SHA-256 mismatch against seal: "
                    f"expected {manifest.files[name].sha256}, got {actual_sha}"
                )

    return manifest


def verify_raw_shard_checksums(
    shard_dir: Path | str,
    *,
    max_drift_limit: float = MAX_ALLOWED_DRIFT,
    expected_files: Sequence[Path | str] | None = None,
) -> RawShardChecksumManifest:
    """Verify an existing write-once ``raw_shard_checksums.json`` without creating one."""
    return compute_raw_shard_checksums(
        shard_dir,
        max_drift_limit=max_drift_limit,
        verify_only=True,
        expected_files=expected_files,
    )


# ---------------------------------------------------------------------------
# Point 4: Unified release provenance receipt
# ---------------------------------------------------------------------------


def build_release_provenance_receipt(
    *,
    ledger_record: EvalLedgerRecord,
    batch_report: ReleaseBatchValidationReport,
    checksum_manifest: RawShardChecksumManifest,
    pack_summary: Mapping[str, Any] | None = None,
    pack_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Combine pre-run ledger, release batch validation, and immutable shard checksums into one receipt.

    Verifies cross-artifact consistency between ``ledger_record`` and ``batch_report``
    (matching ``release_batch_id`` and ``numenomics_git_sha``). When ``pack_dir`` is given,
    reads and hash-verifies the full ledger to expose ``total_private_eval_count`` (total
    matching split batch entries across the entire ledger, catching any later reruns even when
    collecting an earlier batch) and ``ledger_head_sha256`` (the final ledger entry's hash).
    """
    if ledger_record.release_batch_id != batch_report.release_batch_id:
        raise ProvenanceError(
            f"ledger release_batch_id {ledger_record.release_batch_id!r} != "
            f"batch release_batch_id {batch_report.release_batch_id!r}"
        )
    if ledger_record.numenomics_git_sha != batch_report.numenomics_git_sha:
        raise ProvenanceError(
            f"ledger numenomics_git_sha {ledger_record.numenomics_git_sha!r} != "
            f"batch numenomics_git_sha {batch_report.numenomics_git_sha!r}"
        )
    total_private_eval_count = ledger_record.prior_private_eval_count + 1
    split_private_eval_count: int | None = None
    ledger_head_sha256 = ledger_record.entry_sha256
    if pack_dir is not None:
        entries = read_eval_ledger(pack_dir)
        target_split = str(ledger_record.split or "")
        all_batches = [
            e
            for e in entries
            if str(e.get("entry_kind") or LEDGER_KIND_BATCH_PRE_RUN) == LEDGER_KIND_BATCH_PRE_RUN
        ]
        split_batches = [
            e
            for e in all_batches
            if not target_split or str(e.get("split") or "") == target_split
        ]
        total_private_eval_count = len(all_batches)
        split_private_eval_count = len(split_batches)
        if entries:
            ledger_head_sha256 = str(entries[-1]["entry_sha256"])
    receipt: dict[str, Any] = {
        "schema": RELEASE_PROVENANCE_SCHEMA,
        "release_batch_id": batch_report.release_batch_id,
        "numenomics_git_sha": batch_report.numenomics_git_sha,
        "worker_sha256": batch_report.worker_sha256,
        "prior_private_eval_count": ledger_record.prior_private_eval_count,
        "total_private_eval_count": total_private_eval_count,
        **({"split_private_eval_count": split_private_eval_count} if split_private_eval_count is not None else {}),
        "ledger_entry_sha256": ledger_record.entry_sha256,
        "ledger_head_sha256": ledger_head_sha256,
        "ledger_recorded_at": ledger_record.recorded_at,
        "batch": batch_report.to_dict(),
        "raw_shard_checksums": {
            "schema": checksum_manifest.schema,
            "max_drift": checksum_manifest.max_drift,
            "max_drift_limit": checksum_manifest.max_drift_limit,
            "n_files": len(checksum_manifest.files),
            "quarantined_shards": list(checksum_manifest.quarantined_shards),
            "manifest_sha256": _sha256_file(checksum_manifest.checksums_path),
        },
    }
    if pack_summary is not None:
        receipt["private_pack"] = dict(pack_summary)
    return receipt


__all__ = [
    "DEFAULT_MAX_BATCH_WINDOW_HOURS",
    "EVAL_LEDGER_RELPATH",
    "EVAL_LEDGER_SCHEMA",
    "MAX_ALLOWED_DRIFT",
    "QUARANTINE_DRIFT_THRESHOLD",
    "RAW_SHARD_CHECKSUMS_FILENAME",
    "RAW_SHARD_CHECKSUMS_SCHEMA",
    "RELEASE_PROVENANCE_SCHEMA",
    "EvalLedgerRecord",
    "ProvenanceError",
    "RawShardChecksumEntry",
    "RawShardChecksumManifest",
    "ReleaseBatchValidationReport",
    "append_eval_ledger",
    "build_release_provenance_receipt",
    "compute_raw_shard_checksums",
    "ensure_eval_ledger_entry",
    "find_eval_ledger_entry",
    "read_eval_ledger",
    "validate_release_batch",
    "verify_raw_shard_checksums",
]
