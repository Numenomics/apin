"""Cross-lane structured negative memory: local ledger + Flywheel digest.

Combines failed/discarded trials from the Flywheel `/api/negative-memory` endpoint,
any local run ledger (`ledger.jsonl`), and hand-curated lane notes (`NEGATIVE_MEMORY.md`)
into compact, structured "do not retry unless you address X" priors for autonomous agents.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import flywheel

ROOT = Path(__file__).resolve().parent.parent

# Geometry tags linking codex/cards/*.md to the model regimes they target.
CODEX_CARD_GEOMETRIES: dict[str, dict[str, Any]] = {
    "fisher-low-rank": {
        "lanes": ["C1", "O"],
        "geometries": ["high_dim_correlated", "anisotropic_gaussian", "gp_spatial"],
    },
    "mams-microcanonical": {
        "lanes": ["C2", "O"],
        "geometries": ["high_dim_smooth", "hierarchical_noncentered", "gp_spatial"],
    },
    "mpart-monotone-transport": {
        "lanes": ["C3", "O"],
        "geometries": ["funnel", "banana", "nonlinear_curved"],
    },
    "nrpt-deo-tempering": {
        "lanes": ["C2", "O"],
        "geometries": ["multimodal", "separated_modes", "low_dim_gauss_mix"],
    },
    "pdmp-boomerang-zigzag": {
        "lanes": ["C2", "O"],
        "geometries": ["high_dim_sparse", "heavy_tail", "nonreversible"],
    },
    "surrogate-and-ess": {
        "lanes": ["C2", "O"],
        "geometries": ["expensive_likelihood", "ode_posterior", "density_only"],
    },
    "walnuts-drghmc": {
        "lanes": ["C2", "O"],
        "geometries": ["hierarchical_funnel", "multiscale", "eight_schools_centered"],
    },
}


def local_negative_memory_notes(lane: str, *, root: Path = ROOT) -> str | None:
    """Read a lane's curated NEGATIVE_MEMORY.md if present."""
    path = root / "autoresearch" / "lanes" / lane / "NEGATIVE_MEMORY.md"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def _normalize_failure_mode(decision: str, outcome: str, row: dict[str, Any]) -> str:
    """Map raw ledger outcomes/decisions onto the canonical CLI/Flywheel failure modes.

    Explicit outcomes are mapped before consulting fallback boolean flags (S8).
    """
    d = decision.strip().lower()
    o = outcome.strip().lower()
    reason = str(row.get("reason") or row.get("error") or "").lower()
    if o in ("kernel_failed", "invariance_failed"):
        return "invariance_failed"
    if o == "sbc_failed":
        return "sbc_failed"
    if o in ("floor_violation", "class_floor_broken"):
        return "class_floor_broken"
    if o in ("failed_bias", "unproven", "real_gate_failed"):
        return "real_gate_failed"
    if o in ("invalid", "crash", "error", "timeout", "budget_exceeded"):
        return "discarded"
    if row.get("invariance_passed") is False:
        return "invariance_failed"
    if row.get("sbc_passed") is False:
        return "sbc_failed"
    if row.get("floor_violated") is True or "class floor" in reason or "class_floor" in reason:
        return "class_floor_broken"
    if d == "discard_gate":
        return "real_gate_failed"
    if d == "retracted":
        return "retracted"
    if d == "disputed":
        return "disputed"
    return "discarded"


def local_ledger_failures(
    lane: str,
    *,
    run_id: str | None = None,
    failure_mode: str | None = None,
    root: Path = ROOT,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Extract failed/discarded trials from local run ledgers under autoresearch/lanes/<lane>/runs/."""
    runs_dir = root / "autoresearch" / "lanes" / lane / "runs"
    if not runs_dir.is_dir():
        return []
    ledgers: list[Path] = []
    if run_id:
        cand = runs_dir / run_id / "ledger.jsonl"
        if cand.is_file():
            ledgers.append(cand)
    else:
        ledgers = sorted(runs_dir.glob("*/ledger.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)

    entries: list[dict[str, Any]] = []
    for ledger in ledgers:
        for line in ledger.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            decision = str(row.get("decision") or "").lower()
            outcome = str(row.get("outcome") or "").lower()
            is_failed_decision = decision.startswith("discard") or decision in ("fail", "crash", "error", "reject")
            is_failed_outcome = outcome not in ("", "passed", "ok", "diagnostic_only")
            if not is_failed_decision and not is_failed_outcome:
                continue
            mode = _normalize_failure_mode(decision, outcome, row)
            if failure_mode and mode != failure_mode:
                continue
            entries.append(
                {
                    "source": "local_ledger",
                    "lane": lane,
                    "run_id": ledger.parent.name,
                    "node_id": f"{lane}:{ledger.parent.name}:{row.get('trial_id', '?')}",
                    "parent_id": row.get("parent_id"),
                    "title": row.get("title") or row.get("trial_id"),
                    "hypothesis": row.get("hypothesis"),
                    "failure_mode": mode,
                    "tripped_models": list(row.get("tripped_models") or []),
                    "diagnostic_metric": {
                        "claimed_speedup": row.get("speedup") or row.get("claimed_speedup"),
                        "reason": row.get("reason") or row.get("error"),
                    },
                    "created_at": row.get("timestamp") or row.get("created_at"),
                }
            )
            if len(entries) >= limit:
                return entries
    return entries


def collect_negative_memory(
    *,
    lane: str | None = None,
    failure_mode: str | None = None,
    limit: int = 30,
    include_remote: bool = True,
    url: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Collect structured negative memory from Flywheel (if reachable) + local ledgers + lane notes."""
    remote_entries: list[dict[str, Any]] = []
    refuted_hypotheses: list[dict[str, Any]] = []
    summary_by_mode: dict[str, int] = {}
    remote_error: str | None = None

    if include_remote:
        try:
            resp = flywheel.get_negative_memory(
                lane=lane,
                failure_mode=failure_mode,
                limit=limit,
                url=url,
            )
            if isinstance(resp, dict):
                remote_entries = list(resp.get("entries") or [])
                refuted_hypotheses = list(resp.get("refuted_hypotheses") or [])
                summary_by_mode = dict(resp.get("summary_by_mode") or {})
        except Exception as exc:
            remote_error = str(exc)

    lanes_to_scan = [lane] if lane else ["O", "C1", "C2", "C3", "S"]
    local_entries: list[dict[str, Any]] = []
    curated_notes: dict[str, str] = {}
    for ln in lanes_to_scan:
        note = local_negative_memory_notes(ln, root=root)
        if note:
            curated_notes[ln] = note
        local_entries.extend(
            local_ledger_failures(ln, failure_mode=failure_mode, root=root, limit=limit)
        )

    # Deduplicate by node_id, preferring Flywheel entries (which carry verifier verdicts)
    seen = {e.get("node_id") for e in remote_entries if e.get("node_id")}
    merged = list(remote_entries)
    for e in local_entries:
        if e.get("node_id") not in seen:
            merged.append(e)
            mode = str(e.get("failure_mode") or "discarded")
            summary_by_mode[mode] = summary_by_mode.get(mode, 0) + 1

    cards = {
        cid: meta
        for cid, meta in CODEX_CARD_GEOMETRIES.items()
        if not lane or lane in meta["lanes"]
    }

    return {
        "lane": lane,
        "entries": merged[:limit],
        "refuted_hypotheses": refuted_hypotheses,
        "curated_notes": curated_notes,
        "summary_by_mode": summary_by_mode,
        "codex_cards": cards,
        "remote_error": remote_error,
    }


def write_jsonl(payload: dict[str, Any], out_path: Path) -> Path:
    """Write a compact JSONL negative-memory mirror (e.g., into a run directory)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e, sort_keys=True) for e in payload.get("entries") or []]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def format_digest(payload: dict[str, Any]) -> str:
    """Render a compact human/agent-readable digest of negative memory."""
    lane = payload.get("lane") or "ALL"
    lines = [f"=== Negative Memory ({lane}) ==="]
    summary = payload.get("summary_by_mode") or {}
    if summary:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(summary.items()))
        lines.append(f"Summary by failure mode: {parts}")
    entries = payload.get("entries") or []
    if not entries:
        lines.append("No failed/discarded trials recorded yet.")
    else:
        for e in entries:
            tripped = e.get("tripped_models") or []
            tripped_s = f" tripped={','.join(tripped)}" if tripped else ""
            diag = e.get("diagnostic_metric") or {}
            reason = diag.get("reason") or ""
            reason_s = f" — {reason}" if reason else ""
            lines.append(
                f"  - [{e.get('lane')}] {e.get('node_id')} ({e.get('failure_mode')}){tripped_s}: "
                f"{e.get('title') or '(untitled)'}{reason_s}"
            )
    refuted = payload.get("refuted_hypotheses") or []
    if refuted:
        lines.append("Refuted hypotheses:")
        for r in refuted[:10]:
            lines.append(f"  - [{r.get('lane') or '*'}] {r.get('title')}: {r.get('state_reason') or r.get('body') or ''}")
    notes = payload.get("curated_notes") or {}
    for ln, text in sorted(notes.items()):
        first_lines = " | ".join(l.strip() for l in text.splitlines()[:4] if l.strip())
        lines.append(f"Curated note [{ln}]: {first_lines}")
    if payload.get("remote_error"):
        lines.append(f"(Flywheel unreachable: {payload['remote_error']}; showing local records only)")
    return "\n".join(lines)
