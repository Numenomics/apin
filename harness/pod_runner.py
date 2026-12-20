"""Local-first, zero-inner-loop-API pod orchestration with Role-A/Role-B split.

Layout of ``local_archive/``:
- ``manifest.json``          pod registry and promotion state
- ``incumbents/<pod>.{rs,py}`` current promoted incumbent source per pod
- ``journal.jsonl``          host-only experiment ledger (NEVER staged into worker workspaces)
- ``pods/<pod_id>/``         per-pod host metadata/scratch directory

Design invariants:
- Inner loop uses zero Flywheel HTTP calls by default; ``init_archive(..., sync_remote=True)``
  makes at most one ``sample_parents(include_source=True)`` call.
- Role-A legs are amnesic: only ``candidate.{rs,py}``, numeric-only ``BOTTLENECKS.tsv``, and
  ``TARGET.txt`` (bare MCSE-clamped numeric stretch target or one concrete Role-B brief).
- Disposable ``agent_home`` directories contain only allowlisted credential files with mode
  ``0444`` and JSON ``refreshToken``/``refresh_token`` keys recursively stripped.
- Promotion is strictly host-verified paired fresh-salt ``mean_delta > 0`` with no new crashes
  (no static 2-sigma inner commit gate). ``ready_to_submit`` requires full-panel ``reps >= 10``
  beating ``global_sota_score``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import flywheel
from .models import ROOT

ARCHIVE_SCHEMA_VERSION = 1
DEFAULT_ARCHIVE_DIR = Path("local_archive")
DEFAULT_SOTA_SEED = ROOT / "examples" / "frontier_seeds" / "cascade_sota.rs"
DEFAULT_STARTER_SEED = ROOT / "examples" / "starter_sampler.rs"
DEFAULT_CODEX_CARDS_DIR = ROOT / "codex" / "cards"
DEFAULT_SPECIALIST_BOARDS: tuple[str, ...] = (
    "frontier_student_t_mix_10d",
    "frontier_funnel_10d",
    "frontier_ill_cond_100d",
)
STRETCH_TIERS: dict[str, float] = {
    "tight": 0.05,
    "medium": 0.15,
    "bold": 0.30,
}
MCSE_SAFETY_MARGIN = 0.05
MIN_SUBMIT_REPS = 10
IDEA_FLOOR_REFRESHES = 2
REFRESH_TOKEN_KEYS = frozenset({"refreshToken", "refresh_token"})
DEFAULT_CREDENTIAL_ALLOWLIST: tuple[str, ...] = (
    "auth.json",
    "credentials.json",
    "oauth_creds.json",
    ".codex/auth.json",
    ".claude/.credentials.json",
    ".config/gcloud/application_default_credentials.json",
)
_FAILURE_CARD_MAP: dict[str, tuple[str, ...]] = {
    "mode_drop": ("nrpt-deo-tempering.md", "mpart-monotone-transport.md", "surrogate-and-ess.md"),
    "funnel_neck_bias": ("walnuts-drghmc.md", "mpart-monotone-transport.md", "mams-microcanonical.md"),
    "tail_mismatch": ("walnuts-drghmc.md", "pdmp-boomerang-zigzag.md", "nrpt-deo-tempering.md"),
    "joint_covariance_mismatch": ("fisher-low-rank.md", "mpart-monotone-transport.md", "walnuts-drghmc.md"),
    "scale_mismatch": ("fisher-low-rank.md", "walnuts-drghmc.md", "mams-microcanonical.md"),
    "mean_bias": ("mams-microcanonical.md", "fisher-low-rank.md", "surrogate-and-ess.md"),
    "over_budget": ("surrogate-and-ess.md", "mams-microcanonical.md", "fisher-low-rank.md"),
    "nan_or_inf": ("walnuts-drghmc.md", "fisher-low-rank.md"),
    "crash": ("walnuts-drghmc.md", "mams-microcanonical.md"),
    "timeout": ("surrogate-and-ess.md", "mams-microcanonical.md"),
    "student_t": ("walnuts-drghmc.md", "pdmp-boomerang-zigzag.md", "nrpt-deo-tempering.md"),
    "ill_cond": ("fisher-low-rank.md", "mams-microcanonical.md", "walnuts-drghmc.md"),
    "multimodal": ("nrpt-deo-tempering.md", "mpart-monotone-transport.md", "surrogate-and-ess.md"),
    "funnel": ("walnuts-drghmc.md", "mpart-monotone-transport.md"),
}


@dataclass
class PodSpec:
    pod_id: str
    role_kind: str  # "sota_mutator" | "specialist" | "remote_elite"
    target_board: str
    language: str  # "rust" | "python"
    incumbent_file: str  # relative path inside archive root, e.g. "incumbents/sota_mutator.rs"
    best_open_score: float | None = None
    best_attempt_idx: int = 0
    attempt_count: int = 0
    stall_streak: int = 0
    refresh_count: int = 0
    stalled_refreshes: int = 0
    accuracy_cap: float | None = None
    global_sota_score: float | None = None
    ready_to_submit: bool = False
    last_parent_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PodSpec":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        with _SuppressOSError():
            os.unlink(tmp_name)
        raise


class _SuppressOSError:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return isinstance(exc, OSError)


def _board_slug(board: str) -> str:
    slug = board.strip()
    if slug.startswith("frontier_"):
        slug = slug[len("frontier_"):]
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in slug).strip("_") or "board"


def _ext_for_language(lang: str) -> str:
    normalized = (lang or "rust").strip().lower()
    if normalized in ("rust", "rs"):
        return ".rs"
    if normalized in ("python", "py"):
        return ".py"
    raise ValueError(f"unsupported pod language {lang!r}")


def _lang_from_path_or_str(path: Path | None, lang: str | None = None) -> str:
    raw = (lang or "").strip().lower()
    if raw in ("rust", "rs"):
        return "rust"
    if raw in ("python", "py"):
        return "python"
    if path is not None and path.suffix.lower() == ".py":
        return "python"
    return "rust"


class PodArchive:
    """Host-owned local archive managing pod state, incumbents, and journal.jsonl."""

    def __init__(self, root: Path | str = DEFAULT_ARCHIVE_DIR) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.incumbents_dir = self.root / "incumbents"
        self.journal_path = self.root / "journal.jsonl"
        self.pods_dir = self.root / "pods"
        self.schema_version = ARCHIVE_SCHEMA_VERSION
        self.global_sota_score: float | None = None
        self.pods: dict[str, PodSpec] = {}

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.incumbents_dir.mkdir(parents=True, exist_ok=True)
        self.pods_dir.mkdir(parents=True, exist_ok=True)
        if not self.journal_path.exists():
            self.journal_path.write_text("", encoding="utf-8")

    def incumbent_path(self, pod_id: str) -> Path:
        pod = self.get_pod(pod_id)
        return self.root / pod.incumbent_file

    def get_pod(self, pod_id: str) -> PodSpec:
        if pod_id not in self.pods:
            raise KeyError(f"unknown pod {pod_id!r}; available: {sorted(self.pods)}")
        return self.pods[pod_id]

    def list_pods(self) -> list[PodSpec]:
        return [self.pods[k] for k in sorted(self.pods)]

    def to_manifest(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "global_sota_score": self.global_sota_score,
            "pods": {k: asdict(v) for k, v in sorted(self.pods.items())},
        }

    def save(self) -> None:
        self.ensure_dirs()
        _atomic_write_text(self.manifest_path, json.dumps(self.to_manifest(), indent=2) + "\n")

    @classmethod
    def load(cls, root: Path | str = DEFAULT_ARCHIVE_DIR) -> "PodArchive":
        archive = cls(root)
        if not archive.manifest_path.is_file():
            raise FileNotFoundError(f"pod archive manifest not found: {archive.manifest_path}")
        raw = json.loads(archive.manifest_path.read_text(encoding="utf-8"))
        archive.schema_version = int(raw.get("schema_version") or ARCHIVE_SCHEMA_VERSION)
        gs = raw.get("global_sota_score")
        archive.global_sota_score = float(gs) if isinstance(gs, (int, float)) and math.isfinite(float(gs)) else None
        pods_raw = raw.get("pods") or {}
        archive.pods = {str(k): PodSpec.from_dict(v) for k, v in pods_raw.items() if isinstance(v, dict)}
        return archive

    def append_journal(self, record: dict[str, Any]) -> None:
        self.ensure_dirs()
        line = json.dumps(record, sort_keys=True) + "\n"
        with self.journal_path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def read_journal(self, pod_id: str | None = None) -> list[dict[str, Any]]:
        if not self.journal_path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for raw in self.journal_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            if pod_id is not None and entry.get("pod_id") != pod_id:
                continue
            out.append(entry)
        return out


def init_archive(
    archive_dir: Path | str = DEFAULT_ARCHIVE_DIR,
    *,
    sota_seed: Path | None = None,
    starter_seed: Path | None = None,
    specialist_boards: Sequence[str] = DEFAULT_SPECIALIST_BOARDS,
    sync_remote: bool = False,
    flywheel_url: str | None = None,
    global_sota_score: float | None = None,
) -> PodArchive:
    """Seed a local pod archive with zero Flywheel API calls by default.

    Creates:
    - ``sota_mutator`` seeded from ``examples/frontier_seeds/cascade_sota.rs`` (or ``sota_seed``)
    - clean-skeleton specialist pods seeded from ``examples/starter_sampler.rs`` (or ``starter_seed``)
      targeting each board in ``specialist_boards``.

    With ``sync_remote=True``, makes at most one ``sample_parents(include_source=True)`` HTTP call.
    """
    sota_path = Path(sota_seed) if sota_seed is not None else DEFAULT_SOTA_SEED
    starter_path = Path(starter_seed) if starter_seed is not None else DEFAULT_STARTER_SEED
    if not sota_path.is_file():
        raise FileNotFoundError(f"sota seed not found: {sota_path}")
    if not starter_path.is_file():
        raise FileNotFoundError(f"starter seed not found: {starter_path}")

    archive = PodArchive(archive_dir)
    archive.ensure_dirs()
    archive.global_sota_score = (
        float(global_sota_score)
        if global_sota_score is not None and math.isfinite(float(global_sota_score))
        else None
    )

    def _seed_pod(pod_id: str, role_kind: str, board: str, src_path: Path, lang: str | None = None) -> None:
        resolved_lang = _lang_from_path_or_str(src_path, lang)
        ext = _ext_for_language(resolved_lang)
        rel_file = f"incumbents/{pod_id}{ext}"
        dest = archive.root / rel_file
        shutil.copyfile(src_path, dest)
        (archive.pods_dir / pod_id).mkdir(parents=True, exist_ok=True)
        archive.pods[pod_id] = PodSpec(
            pod_id=pod_id,
            role_kind=role_kind,
            target_board=board,
            language=resolved_lang,
            incumbent_file=rel_file,
            global_sota_score=archive.global_sota_score,
        )

    _seed_pod("sota_mutator", "sota_mutator", "frontier", sota_path)
    for board in specialist_boards:
        pid = f"specialist_{_board_slug(board)}"
        _seed_pod(pid, "specialist", board, starter_path)

    if sync_remote:
        sampled = flywheel.sample_parents(
            arena="posterior",
            profile="cpu-1",
            suite="frontier",
            include_source=True,
            url=flywheel_url,
        ) or {}
        prim = sampled.get("primary")
        if isinstance(prim, dict):
            prim_score = prim.get("primary_score")
            if isinstance(prim_score, (int, float)) and math.isfinite(float(prim_score)):
                f_score = float(prim_score)
                if archive.global_sota_score is None or f_score > archive.global_sota_score:
                    archive.global_sota_score = f_score
                for pod in archive.pods.values():
                    pod.global_sota_score = archive.global_sota_score
            prim_source = prim.get("source")
            if isinstance(prim_source, str) and prim_source.strip():
                prim_lang = _lang_from_path_or_str(None, str(prim.get("language") or "python"))
                ext = _ext_for_language(prim_lang)
                rel_file = f"incumbents/remote_elite{ext}"
                _atomic_write_text(archive.root / rel_file, prim_source)
                (archive.pods_dir / "remote_elite").mkdir(parents=True, exist_ok=True)
                archive.pods["remote_elite"] = PodSpec(
                    pod_id="remote_elite",
                    role_kind="remote_elite",
                    target_board="frontier",
                    language=prim_lang,
                    incumbent_file=rel_file,
                    best_open_score=float(prim_score) if isinstance(prim_score, (int, float)) else None,
                    global_sota_score=archive.global_sota_score,
                    last_parent_id=str(prim["id"]) if prim.get("id") else None,
                )

    archive.save()
    return archive


def compute_stretch_target(
    open_score: float,
    *,
    accuracy_cap: float | None = None,
    tier: str = "medium",
) -> float:
    """Compute a bare numeric stretch target clamped strictly below ``accuracy_cap - 0.05``."""
    tier_key = (tier or "medium").strip().lower()
    if tier_key not in STRETCH_TIERS:
        raise ValueError(f"unknown stretch tier {tier!r}; expected one of {sorted(STRETCH_TIERS)}")
    if not math.isfinite(float(open_score)):
        raise ValueError(f"open_score must be finite, got {open_score!r}")
    raw_target = float(open_score) + STRETCH_TIERS[tier_key]
    if accuracy_cap is not None and math.isfinite(float(accuracy_cap)):
        ceiling = float(accuracy_cap) - MCSE_SAFETY_MARGIN
        if raw_target >= ceiling:
            # Round strictly downward so formatted 4-decimal output remains < accuracy_cap - 0.05.
            clamped = math.floor((ceiling - 1e-6) * 10_000.0) / 10_000.0
            return clamped
    return round(raw_target, 4)


def _strip_refresh_tokens(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_refresh_tokens(v) for k, v in obj.items() if k not in REFRESH_TOKEN_KEYS}
    if isinstance(obj, list):
        return [_strip_refresh_tokens(v) for v in obj]
    return obj


def _copy_sanitized_credential(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.suffix.lower() == ".json":
        parsed = json.loads(src.read_text(encoding="utf-8"))
        sanitized = _strip_refresh_tokens(parsed)
        dst.write_text(json.dumps(sanitized, indent=2) + "\n", encoding="utf-8")
    else:
        shutil.copyfile(src, dst)
    os.chmod(dst, 0o444)


def stage_disposable_agent_home(
    dest_dir: Path | None = None,
    *,
    source_home: Path | None = None,
    allowlist: Sequence[str] = DEFAULT_CREDENTIAL_ALLOWLIST,
    explicit_files: Sequence[Path] | None = None,
) -> Path:
    """Create a disposable credential-only ``agent_home`` with ``0444`` files and stripped refresh tokens.

    Never creates memory files, ``.git`` directories, or ledger files.
    """
    home_src = Path(source_home) if source_home is not None else Path.home()
    if dest_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="apin_agent_home_"))
    else:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    staged: set[Path] = set()
    for rel in allowlist:
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"credential allowlist entry must be a safe relative path: {rel!r}")
        src = home_src / rel_path
        if src.is_file():
            dst = out_dir / rel_path
            _copy_sanitized_credential(src, dst)
            staged.add(dst.resolve())

    if explicit_files:
        for item in explicit_files:
            src = Path(item)
            if not src.is_file():
                continue
            try:
                rel_path = src.resolve().relative_to(home_src.resolve())
            except ValueError:
                rel_path = Path(src.name)
            dst = out_dir / rel_path
            if dst.resolve() in staged:
                continue
            _copy_sanitized_credential(src, dst)
            staged.add(dst.resolve())

    return out_dir


def _format_num(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return f"{float(value):.6f}"
    return ""


def _row_open_score(row: dict[str, Any]) -> Any:
    if "open_score" in row and row.get("open_score") is not None:
        return row.get("open_score")
    return row.get("cand_open_score")


def _render_bottlenecks_tsv(
    pod: PodSpec,
    case_metrics: Sequence[dict[str, Any]] | None,
) -> str:
    lines = ["case_id\topen_score\twall_s\tmean_err\tspread_err\ttail_err"]
    rows = [r for r in (case_metrics or ()) if isinstance(r, dict) and r.get("case_id")]
    if rows:
        ranked = sorted(
            rows,
            key=lambda r: float(_row_open_score(r))
            if isinstance(_row_open_score(r), (int, float)) and math.isfinite(float(_row_open_score(r)))
            else float("inf"),
        )
        for r in ranked:
            cid = str(r["case_id"]).replace("\t", "_").replace("\n", "_")
            lines.append(
                "\t".join(
                    (
                        cid,
                        _format_num(_row_open_score(r)),
                        _format_num(r.get("wall_s")),
                        _format_num(r.get("mean_err")),
                        _format_num(r.get("spread_err")),
                        _format_num(r.get("tail_err")),
                    )
                )
            )
    elif pod.best_open_score is not None:
        lines.append(f"{pod.target_board}\t{_format_num(pod.best_open_score)}\t\t\t\t")
    return "\n".join(lines) + "\n"


def stage_role_a_leg(
    archive: PodArchive,
    pod_id: str,
    dest_dir: Path | None = None,
    *,
    tier: str = "medium",
    target_override: float | None = None,
    brief: str | None = None,
    case_metrics: Sequence[dict[str, Any]] | None = None,
) -> Path:
    """Stage an amnesic Role-A workspace containing ONLY 3 files.

    Files written:
    1. ``candidate.rs`` or ``candidate.py`` (copied from the pod's incumbent)
    2. ``BOTTLENECKS.tsv`` (pure numeric table, zero prose)
    3. ``TARGET.txt`` (bare numeric stretch target OR a single concrete Role-B brief)
    """
    pod = archive.get_pod(pod_id)
    inc_path = archive.incumbent_path(pod_id)
    if not inc_path.is_file():
        raise FileNotFoundError(f"incumbent source missing for pod {pod_id!r}: {inc_path}")

    if dest_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix=f"apin_leg_{pod_id}_"))
    else:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = list(out_dir.iterdir())
        if existing:
            raise ValueError(f"Role-A leg destination must be empty: {out_dir}")

    cand_name = f"candidate{_ext_for_language(pod.language)}"
    shutil.copyfile(inc_path, out_dir / cand_name)

    resolved_metrics = case_metrics
    if resolved_metrics is None:
        journal = archive.read_journal(pod_id)
        for entry in reversed(journal):
            cm = entry.get("case_metrics")
            if isinstance(cm, list) and cm:
                resolved_metrics = cm
                break
    (out_dir / "BOTTLENECKS.tsv").write_text(_render_bottlenecks_tsv(pod, resolved_metrics), encoding="utf-8")

    if brief is not None and brief.strip():
        target_text = brief.strip() + "\n"
    else:
        if target_override is not None:
            target_val = float(target_override)
        else:
            base = float(pod.best_open_score) if pod.best_open_score is not None else 0.0
            target_val = compute_stretch_target(base, accuracy_cap=pod.accuracy_cap, tier=tier)
        target_text = f"{target_val:.4f}\n"
    (out_dir / "TARGET.txt").write_text(target_text, encoding="utf-8")
    return out_dir


def plateau_threshold(best_attempt_idx: int) -> int:
    """Return the mechanical plateau threshold ``max(5, int(0.25 * best_attempt_idx))``."""
    return max(5, int(0.25 * max(0, int(best_attempt_idx))))


def detect_plateau(stall_streak: int, best_attempt_idx: int) -> bool:
    """Mechanical plateau rule from autoresearch-scaling: ``stall_streak >= max(5, int(0.25 * best_attempt_idx))``."""
    return int(stall_streak) >= plateau_threshold(best_attempt_idx)


def needs_role_b_review(stalled_refreshes: int) -> bool:
    """Idea Floor trigger: True after 2+ stalled clean refreshes."""
    return int(stalled_refreshes) >= IDEA_FLOOR_REFRESHES


def match_codex_cards(
    failure_tags: Sequence[str],
    *,
    codex_dir: Path | None = None,
    limit: int = 3,
    max_chars_per_card: int = 2400,
) -> list[dict[str, str]]:
    """Return matching ``codex/cards/*.md`` excerpts for functional failure modes."""
    cards_dir = Path(codex_dir) if codex_dir is not None else DEFAULT_CODEX_CARDS_DIR
    if not cards_dir.is_dir():
        return []
    ordered_names: list[str] = []
    for tag in failure_tags:
        low = str(tag).lower()
        for key, filenames in _FAILURE_CARD_MAP.items():
            if key in low:
                for fn in filenames:
                    if fn not in ordered_names:
                        ordered_names.append(fn)
    if not ordered_names:
        for fallback in ("walnuts-drghmc.md", "fisher-low-rank.md", "nrpt-deo-tempering.md"):
            ordered_names.append(fallback)

    out: list[dict[str, str]] = []
    for fn in ordered_names:
        if len(out) >= limit:
            break
        card_path = cards_dir / fn
        if not card_path.is_file():
            continue
        content = card_path.read_text(encoding="utf-8")
        if len(content) > max_chars_per_card:
            content = content[:max_chars_per_card] + "\n..."
        out.append({"card": fn, "path": str(card_path), "content": content})
    return out


def _collect_per_case_errors(journal: Sequence[dict[str, Any]], target_board: str) -> tuple[list[dict[str, Any]], list[str]]:
    latest_metrics: list[dict[str, Any]] = []
    failure_tags: list[str] = []
    if target_board:
        failure_tags.append(target_board)
    for entry in reversed(journal):
        cm = entry.get("case_metrics")
        if isinstance(cm, list) and cm:
            latest_metrics = [r for r in cm if isinstance(r, dict)]
            break
    for row in latest_metrics:
        diag = str(row.get("diagnosis") or "").strip()
        if diag and diag != "ok":
            failure_tags.append(diag)
        cid = str(row.get("case_id") or "").strip()
        if cid:
            failure_tags.append(cid)
    return latest_metrics, failure_tags


def build_role_b_review_packet(
    archive: PodArchive,
    pod_id: str,
    *,
    codex_dir: Path | None = None,
    max_journal_entries: int = 40,
) -> dict[str, Any]:
    """Compile a read-only Role-B structural review prompt and context bundle."""
    pod = archive.get_pod(pod_id)
    inc_path = archive.incumbent_path(pod_id)
    incumbent_source = inc_path.read_text(encoding="utf-8") if inc_path.is_file() else ""
    journal_all = archive.read_journal(pod_id)
    journal_tail = journal_all[-max_journal_entries:] if max_journal_entries > 0 else []
    per_case_errors, failure_tags = _collect_per_case_errors(journal_all, pod.target_board)
    cards = match_codex_cards(failure_tags, codex_dir=codex_dir)
    threshold = plateau_threshold(pod.best_attempt_idx)
    plateau = detect_plateau(pod.stall_streak, pod.best_attempt_idx)
    idea_floor = needs_role_b_review(pod.stalled_refreshes)

    prompt = (
        "ROLE-B STRUCTURAL REVIEW (READ-ONLY)\n"
        f"Pod: {pod.pod_id} | Board: {pod.target_board} | Language: {pod.language}\n"
        f"Best open_score: {pod.best_open_score} | best_attempt_idx: {pod.best_attempt_idx} | "
        f"stall_streak: {pod.stall_streak} / threshold={threshold} | stalled_refreshes: {pod.stalled_refreshes}\n\n"
        "IDEA & ARCHITECTURE SOURCES TO MINE:\n"
        "- Numenomics/numenomics (https://github.com/Numenomics/numenomics): Cascade M1a/M1b/M2/M3 "
        "(rotation-equivariant subspace discovery, CGTT, frozen DPLR split-harmonic ROW-MHMC, "
        "MultiChartResidualBridge + RadialF2 + DEO) and crates/numenomics-algo.\n"
        "- Numenomics/harlequin (https://github.com/Numenomics/harlequin): ONTOLOGY.md and projects/ "
        "(161+ method prototypes across geometry, tempering, transport, and preconditioning).\n"
        "- Local codex/INDEX.yaml and codex/cards/*.md excerpts included below.\n\n"
        "STRICT OUTPUT CONTRACT:\n"
        "- Output EXACTLY 3 ranked concrete structural rewrites (4-6 sentences each).\n"
        "- Hyperparameter, constant, and schedule tuning are STRICTLY FORBIDDEN.\n"
        "- Each rewrite must change the algorithmic mechanism, geometry adaptation, transport map, or proposal kernel.\n"
        "- Omit failure prose, stall commentary, and history from the emitted worker briefs so Role-A receives only "
        "positive concrete architectural instructions.\n"
    )
    reference_repos = [
        {
            "id": "numenomics",
            "url": "https://github.com/Numenomics/numenomics",
            "focus": "Cascade M1a/M1b/M2/M3 (crates/numenomics-vnext/src/cascade/) and crates/numenomics-algo/",
        },
        {
            "id": "harlequin",
            "url": "https://github.com/Numenomics/harlequin",
            "focus": "ONTOLOGY.md and projects/ (161+ sampler and transport prototypes)",
        },
    ]
    return {
        "pod_id": pod.pod_id,
        "target_board": pod.target_board,
        "language": pod.language,
        "best_open_score": pod.best_open_score,
        "best_attempt_idx": pod.best_attempt_idx,
        "stall_streak": pod.stall_streak,
        "plateau_threshold": threshold,
        "plateau_detected": plateau,
        "stalled_refreshes": pod.stalled_refreshes,
        "idea_floor_reached": idea_floor,
        "incumbent_source": incumbent_source,
        "journal_history": journal_tail,
        "per_case_errors": per_case_errors,
        "codex_cards": cards,
        "reference_repos": reference_repos,
        "prompt": prompt,
    }


def record_and_promote(
    archive: PodArchive,
    pod_id: str,
    candidate_path: Path | str,
    paired_result: dict[str, Any],
    *,
    reps: int | None = None,
    case_metrics: Sequence[dict[str, Any]] | None = None,
    global_sota_score: float | None = None,
    clean_refresh: bool = False,
    note: str | None = None,
) -> dict[str, Any]:
    """Record a paired fresh-salt eval in host-only ``journal.jsonl`` and promote strictly on ``mean_delta > 0``.

    Accepts either a ``paired_comparison`` dict directly or the full ``apin bench --vs-incumbent --json``
    output containing ``"paired_comparison"``.
    """
    pod = archive.get_pod(pod_id)
    cand_file = Path(candidate_path)
    paired = (
        paired_result["paired_comparison"]
        if isinstance(paired_result.get("paired_comparison"), dict)
        else paired_result
    )

    mean_delta = float(paired["mean_delta"])
    paired_se = paired.get("paired_se")
    cand_open = float(paired["cand_open_score"])
    inc_open = float(paired["inc_open_score"])
    cand_crashes = int(paired.get("candidate_crashes", 0))
    inc_crashes = int(paired.get("incumbent_crashes", 0))
    eff_reps = int(reps if reps is not None else (paired.get("n_replicates") or 1))
    salt_label = str(paired.get("salt") or paired_result.get("salt") or "public")

    promoted = bool(mean_delta > 0.0 and cand_crashes <= inc_crashes)

    pod.attempt_count += 1
    if global_sota_score is not None and math.isfinite(float(global_sota_score)):
        gs = float(global_sota_score)
        pod.global_sota_score = gs
        if archive.global_sota_score is None or gs > archive.global_sota_score:
            archive.global_sota_score = gs

    if promoted:
        if not cand_file.is_file():
            raise FileNotFoundError(f"candidate file missing for promotion: {cand_file}")
        shutil.copyfile(cand_file, archive.incumbent_path(pod_id))
        pod.best_open_score = cand_open
        pod.best_attempt_idx = pod.attempt_count
        pod.stall_streak = 0
        pod.stalled_refreshes = 0
        if clean_refresh:
            pod.refresh_count += 1
    else:
        pod.stall_streak += 1
        if clean_refresh:
            pod.refresh_count += 1
            pod.stalled_refreshes += 1

    eff_sota = pod.global_sota_score if pod.global_sota_score is not None else archive.global_sota_score
    is_full_frontier = pod.target_board == "frontier"
    ready_to_submit = bool(
        promoted
        and is_full_frontier
        and eff_reps >= MIN_SUBMIT_REPS
        and eff_sota is not None
        and cand_open > eff_sota
    )
    if promoted:
        pod.ready_to_submit = ready_to_submit

    plateau = detect_plateau(pod.stall_streak, pod.best_attempt_idx)
    resolved_metrics = (
        list(case_metrics)
        if case_metrics is not None
        else (
            list(paired_result["cases"])
            if isinstance(paired_result.get("cases"), list)
            else list(paired.get("cases") or [])
        )
    )

    decision = {
        "timestamp": round(time.time(), 3),
        "pod_id": pod_id,
        "attempt_idx": pod.attempt_count,
        "promoted": promoted,
        "ready_to_submit": ready_to_submit,
        "cand_open_score": round(cand_open, 6),
        "inc_open_score": round(inc_open, 6),
        "mean_delta": round(mean_delta, 6),
        "paired_se": paired_se,
        "candidate_crashes": cand_crashes,
        "incumbent_crashes": inc_crashes,
        "n_replicates": eff_reps,
        "salt": salt_label,
        "stall_streak": pod.stall_streak,
        "best_attempt_idx": pod.best_attempt_idx,
        "plateau": plateau,
        "stalled_refreshes": pod.stalled_refreshes,
        "idea_floor_reached": needs_role_b_review(pod.stalled_refreshes),
        "clean_refresh": bool(clean_refresh),
        "case_metrics": resolved_metrics,
        "note": note,
    }
    archive.append_journal(decision)
    archive.save()
    return decision


# ---------------------------------------------------------------------------
# CLI wiring (`apin pod init|stage-leg|review-packet|status`)
# ---------------------------------------------------------------------------


def add_pod_subcommands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    pod = sub.add_parser("pod", help="local-first zero-API pod archive and Role-A/Role-B orchestration")
    pod_sub = pod.add_subparsers(dest="pod_cmd", required=True)

    p_init = pod_sub.add_parser("init", help="seed local pod archive (0 API calls unless --sync-remote)")
    p_init.add_argument("--dir", type=Path, default=DEFAULT_ARCHIVE_DIR, dest="archive_dir")
    p_init.add_argument("--sota-seed", type=Path, default=None)
    p_init.add_argument("--starter-seed", type=Path, default=None)
    p_init.add_argument("--sync-remote", action="store_true", help="make at most 1 remote sample-parents?include_source=1 call")
    p_init.add_argument("--url", default=None, help="override APIN_FLYWHEEL_URL for --sync-remote")
    p_init.add_argument("--json", action="store_true", dest="json_output")

    p_stage = pod_sub.add_parser("stage-leg", help="stage an amnesic 3-file Role-A workspace")
    p_stage.add_argument("--pod", required=True, dest="pod_id")
    p_stage.add_argument("--dir", type=Path, default=DEFAULT_ARCHIVE_DIR, dest="archive_dir")
    p_stage.add_argument("--out", type=Path, default=None)
    p_stage.add_argument("--tier", choices=sorted(STRETCH_TIERS), default="medium")
    p_stage.add_argument("--target", type=float, default=None, dest="target_override")
    p_stage.add_argument("--brief", default=None)
    p_stage.add_argument("--json", action="store_true", dest="json_output")

    p_rev = pod_sub.add_parser("review-packet", help="compile a read-only Role-B structural review packet")
    p_rev.add_argument("--pod", required=True, dest="pod_id")
    p_rev.add_argument("--dir", type=Path, default=DEFAULT_ARCHIVE_DIR, dest="archive_dir")
    p_rev.add_argument("--out", type=Path, default=None)
    p_rev.add_argument("--json", action="store_true", dest="json_output")

    p_st = pod_sub.add_parser("status", help="show local pod archive status and plateau state")
    p_st.add_argument("--dir", type=Path, default=DEFAULT_ARCHIVE_DIR, dest="archive_dir")
    p_st.add_argument("--json", action="store_true", dest="json_output")


def dispatch_pod_cmd(args: argparse.Namespace) -> int:
    sub = args.pod_cmd
    if sub == "init":
        archive = init_archive(
            args.archive_dir,
            sota_seed=args.sota_seed,
            starter_seed=args.starter_seed,
            sync_remote=bool(args.sync_remote),
            flywheel_url=args.url,
        )
        if args.json_output:
            print(json.dumps(archive.to_manifest(), indent=2))
        else:
            print(f"Initialized pod archive at {archive.root} ({len(archive.pods)} pods):")
            for pod in archive.list_pods():
                print(f"  {pod.pod_id:<30} role={pod.role_kind:<12} board={pod.target_board:<28} lang={pod.language}")
        return 0
    if sub == "stage-leg":
        archive = PodArchive.load(args.archive_dir)
        out_dir = stage_role_a_leg(
            archive,
            args.pod_id,
            args.out,
            tier=args.tier,
            target_override=args.target_override,
            brief=args.brief,
        )
        files = sorted(p.name for p in out_dir.iterdir())
        if args.json_output:
            print(json.dumps({"pod_id": args.pod_id, "leg_dir": str(out_dir), "files": files}, indent=2))
        else:
            print(f"Staged Role-A leg for {args.pod_id} -> {out_dir} ({', '.join(files)})")
        return 0
    if sub == "review-packet":
        archive = PodArchive.load(args.archive_dir)
        packet = build_role_b_review_packet(archive, args.pod_id)
        if args.out is not None:
            _atomic_write_text(args.out, json.dumps(packet, indent=2) + "\n")
        if args.json_output or args.out is None:
            print(json.dumps(packet, indent=2) if args.json_output else packet["prompt"])
        else:
            print(f"Wrote Role-B review packet for {args.pod_id} -> {args.out}")
        return 0
    if sub == "status":
        archive = PodArchive.load(args.archive_dir)
        rows = []
        for pod in archive.list_pods():
            rows.append(
                {
                    **asdict(pod),
                    "plateau_threshold": plateau_threshold(pod.best_attempt_idx),
                    "plateau": detect_plateau(pod.stall_streak, pod.best_attempt_idx),
                    "idea_floor_reached": needs_role_b_review(pod.stalled_refreshes),
                }
            )
        if args.json_output:
            print(json.dumps({"archive_dir": str(archive.root), "global_sota_score": archive.global_sota_score, "pods": rows}, indent=2))
        else:
            print(f"Pod archive: {archive.root}  global_sota={archive.global_sota_score}")
            print(f"  {'pod_id':<30} {'board':<26} {'best':>8} {'att':>4} {'stall':>7} {'ref':>4} {'plat':>5} {'ready':>5}")
            for r in rows:
                best_s = f"{r['best_open_score']:+.3f}" if isinstance(r["best_open_score"], (int, float)) else "-"
                print(
                    f"  {r['pod_id']:<30} {r['target_board']:<26} {best_s:>8} {r['attempt_count']:>4} "
                    f"{r['stall_streak']}/{r['plateau_threshold']:<5} {r['stalled_refreshes']:>4} "
                    f"{'YES' if r['plateau'] else 'no':>5} {'YES' if r['ready_to_submit'] else 'no':>5}"
                )
        return 0
    print(f"unknown pod subcommand {sub!r}", file=sys.stderr)
    return 2


__all__ = [
    "ARCHIVE_SCHEMA_VERSION",
    "DEFAULT_ARCHIVE_DIR",
    "DEFAULT_CODEX_CARDS_DIR",
    "DEFAULT_CREDENTIAL_ALLOWLIST",
    "DEFAULT_SOTA_SEED",
    "DEFAULT_SPECIALIST_BOARDS",
    "DEFAULT_STARTER_SEED",
    "IDEA_FLOOR_REFRESHES",
    "MCSE_SAFETY_MARGIN",
    "MIN_SUBMIT_REPS",
    "REFRESH_TOKEN_KEYS",
    "STRETCH_TIERS",
    "PodArchive",
    "PodSpec",
    "add_pod_subcommands",
    "build_role_b_review_packet",
    "compute_stretch_target",
    "detect_plateau",
    "dispatch_pod_cmd",
    "init_archive",
    "match_codex_cards",
    "needs_role_b_review",
    "plateau_threshold",
    "record_and_promote",
    "stage_disposable_agent_home",
    "stage_role_a_leg",
]
