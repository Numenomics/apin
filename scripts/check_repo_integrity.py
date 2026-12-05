#!/usr/bin/env python3
"""Repository integrity checks run in CI.

Checks:
  1. No forbidden local/cache files tracked by Git (.wrangler/, .apin/, flywheel/seed.sql, etc.).
  2. Byte-for-byte parity between join.txt and flywheel/public/join.txt.
  3. 1:1 parity across models/manifest.json, models/*.stan, shipped data/*.json (including SHA-256),
     and models/reference/*.json (+ halves/).
  4. Release gate constant agreement across autoresearch/real_gate.json, flywheel/src/ (REAL_GATE),
     the latest release migration in flywheel/migrations/, and flywheel/seed_from_apin.py.
  5. Clean SQLite replay of flywheel/schema.sql + flywheel/migrations/*.sql from scratch.

Usage:
    uv run python scripts/check_repo_integrity.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PREFIXES = (
    ".wrangler/",
    "flywheel/.wrangler/",
    ".apin/",
    ".venv/",
    "flywheel/node_modules/",
)
FORBIDDEN_EXACT = {
    "flywheel/seed.sql",
    ".apin_eval_queue.lock",
    ".apin_eval_queue.json",
}


def check_forbidden_tracked() -> list[str]:
    problems: list[str] = []
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for rel in res.stdout.splitlines():
        if rel in FORBIDDEN_EXACT or any(rel.startswith(p) for p in FORBIDDEN_PREFIXES):
            problems.append(f"forbidden tracked file: {rel}")
    return problems


def check_join_parity() -> list[str]:
    root_join = ROOT / "join.txt"
    pub_join = ROOT / "flywheel" / "public" / "join.txt"
    if not root_join.is_file():
        return ["missing: join.txt"]
    if not pub_join.is_file():
        return ["missing: flywheel/public/join.txt"]
    if root_join.read_bytes() != pub_join.read_bytes():
        return ["drift: join.txt != flywheel/public/join.txt"]
    return []


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_model_manifest() -> list[str]:
    problems: list[str] = []
    manifest_path = ROOT / "models" / "manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_models: set[str] = set()
    for entry in entries:
        name = entry["model"]
        manifest_models.add(name)
        stan = ROOT / "models" / f"{name}.stan"
        if not stan.is_file():
            problems.append(f"manifest model missing .stan: models/{name}.stan")
        if entry.get("data_shipped"):
            data_path = ROOT / "data" / f"{entry['data']}.json"
            if not data_path.is_file():
                problems.append(f"manifest shipped data missing: data/{entry['data']}.json")
            elif entry.get("data_sha256") and _sha256(data_path) != entry["data_sha256"]:
                problems.append(f"data SHA-256 mismatch: data/{entry['data']}.json")
        ref = entry.get("reference") or {}
        if ref.get("stan"):
            ref_stan = ROOT / "models" / ref["stan"]
            if not ref_stan.is_file():
                problems.append(f"manifest reference stan missing: models/{ref['stan']}")
        if ref.get("source") != "none":
            ref_json = ROOT / "models" / "reference" / f"{name}.json"
            halves_json = ROOT / "models" / "reference" / "halves" / f"{name}.json"
            if not ref_json.is_file():
                problems.append(f"missing reference posterior: models/reference/{name}.json")
            if not halves_json.is_file():
                problems.append(f"missing reference halves: models/reference/halves/{name}.json")
    for stan in sorted((ROOT / "models").glob("*.stan")):
        if stan.stem not in manifest_models:
            problems.append(f"unlisted Stan model in models/: {stan.name}")
    return problems


def _read_flywheel_real_gate_source() -> str:
    # Support both monolithic flywheel/src/index.ts and modular flywheel/src/config.ts
    for candidate in (ROOT / "flywheel" / "src" / "config.ts", ROOT / "flywheel" / "src" / "index.ts"):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8")
            if "export const REAL_GATE" in text:
                return text
    return ""


def check_release_gate_parity() -> list[str]:
    problems: list[str] = []
    gate = json.loads((ROOT / "autoresearch" / "real_gate.json").read_text(encoding="utf-8"))
    gate_id = gate["id"]
    yardstick = gate["yardstick"]
    required_models = sorted(gate["required"])
    canonical_models = json.dumps(required_models, separators=(",", ":"))

    ts_src = _read_flywheel_real_gate_source()
    if not ts_src:
        problems.append("missing export const REAL_GATE in flywheel/src/")
    else:
        if f'id: "{gate_id}"' not in ts_src:
            problems.append(f'flywheel REAL_GATE.id does not match autoresearch/real_gate.json ("{gate_id}")')
        if f'yardstick: "{yardstick}"' not in ts_src:
            problems.append(f'flywheel REAL_GATE.yardstick does not match autoresearch/real_gate.json ("{yardstick}")')
        for m in required_models:
            if f'"{m}"' not in ts_src:
                problems.append(f'flywheel REAL_GATE missing required model "{m}"')

    migrations = sorted((ROOT / "flywheel" / "migrations").glob("*.sql"))
    release_migrations = [p for p in migrations if "BACKFILL BEGIN" in p.read_text(encoding="utf-8")]
    if not release_migrations:
        problems.append("no release migration with BACKFILL block in flywheel/migrations/")
    else:
        latest = release_migrations[-1]
        sql = latest.read_text(encoding="utf-8")
        if f"real_gate = '{gate_id}'" not in sql:
            problems.append(f"{latest.name} missing real_gate = '{gate_id}'")
        if f"yardstick = '{yardstick}'" not in sql:
            problems.append(f"{latest.name} missing yardstick = '{yardstick}'")
        if f"real_models_passed = '{canonical_models}'" not in sql:
            problems.append(f"{latest.name} missing canonical real_models_passed = '{canonical_models}'")
        seed_py = (ROOT / "flywheel" / "seed_from_apin.py").read_text(encoding="utf-8")
        m_flag = re.search(r'FLAG_MIGRATION\s*=[^\n]*/\s*"([^"]+\.sql)"', seed_py)
        if not m_flag or m_flag.group(1) != latest.name:
            problems.append(
                f"flywheel/seed_from_apin.py FLAG_MIGRATION ({m_flag.group(1) if m_flag else None}) "
                f"!= latest release migration ({latest.name})"
            )
    return problems


def check_d1_migration_replay() -> list[str]:
    problems: list[str] = []
    schema_path = ROOT / "flywheel" / "schema.sql"
    migrations = sorted((ROOT / "flywheel" / "migrations").glob("*.sql"))
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        for mig in migrations:
            conn.executescript(mig.read_text(encoding="utf-8"))
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        indexes = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        for req_table in ("nodes", "claims", "notes", "api_keys", "lane_stats"):
            if req_table not in tables:
                problems.append(f"D1 migration replay missing table: {req_table}")
        if "idx_nodes_eligible" not in indexes:
            problems.append("D1 migration replay missing index: idx_nodes_eligible")
    except sqlite3.Error as exc:
        problems.append(f"D1 migration replay failed: {exc}")
    finally:
        conn.close()
    return problems


def main() -> int:
    all_problems: list[str] = []
    for name, fn in (
        ("forbidden_tracked", check_forbidden_tracked),
        ("join_parity", check_join_parity),
        ("model_manifest", check_model_manifest),
        ("release_gate_parity", check_release_gate_parity),
        ("d1_migration_replay", check_d1_migration_replay),
    ):
        found = fn()
        if found:
            for item in found:
                print(f"FAIL [{name}]: {item}", file=sys.stderr)
            all_problems.extend(found)
        else:
            print(f"ok   [{name}]")
    return 1 if all_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
