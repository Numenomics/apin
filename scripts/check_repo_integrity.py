#!/usr/bin/env python3
"""Repository integrity checks run in CI.

Checks:
  1. No forbidden local/cache files tracked by Git (.wrangler/, .apin/, flywheel/seed.sql, etc.).
  2. Byte-for-byte parity across join.txt, the public asset and the Worker response.
  3. 1:1 parity across models/manifest.json, models/*.stan, shipped models/data/*.json (including SHA-256),
     and models/reference/*.json (+ halves/).
  4. Release constant agreement across flywheel/src/config.ts (V3_RELEASE_ID),
     scripts/export_v3_site_data.py, and flywheel/public/data/v3_baseline.json.
  5. Clean SQLite replay of flywheel/schema.sql + flywheel/seed_v3.py from scratch.

Usage:
    uv run python scripts/check_repo_integrity.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
    worker = (ROOT / "flywheel" / "src" / "routes" / "autoresearch.ts").read_bytes()
    text = worker.partition(b"export const JOIN_TEXT = `")[2].partition(b"`;")[0]
    if text != root_join.read_bytes():
        return ["drift: join.txt != JOIN_TEXT in flywheel/src/routes/autoresearch.ts"]
    return []


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_model_manifest() -> list[str]:
    problems: list[str] = []
    manifest_path = ROOT / "models" / "manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_models: set[str] = set()
    expected_ref_models: set[str] = set()
    for entry in entries:
        name = entry["model"]
        if name in manifest_models:
            problems.append(f"duplicate model id in models/manifest.json: {name}")
            continue
        manifest_models.add(name)
        stan = ROOT / "models" / f"{name}.stan"
        if not stan.is_file():
            problems.append(f"manifest model missing .stan: models/{name}.stan")
        if entry.get("data_shipped"):
            data_path = ROOT / "models" / "data" / f"{entry['data']}.json"
            if not data_path.is_file():
                problems.append(f"manifest shipped data missing: models/data/{entry['data']}.json")
            elif entry.get("data_sha256") and _sha256(data_path) != entry["data_sha256"]:
                problems.append(f"data SHA-256 mismatch: models/data/{entry['data']}.json")
        ref = entry.get("reference") or {}
        if ref.get("stan"):
            ref_stan = ROOT / "models" / ref["stan"]
            if not ref_stan.is_file():
                problems.append(f"manifest reference stan missing: models/{ref['stan']}")
        if ref.get("source") != "none":
            expected_ref_models.add(name)
            ref_json = ROOT / "models" / "reference" / f"{name}.json"
            halves_json = ROOT / "models" / "reference" / "halves" / f"{name}.json"
            if not ref_json.is_file():
                problems.append(f"missing reference posterior: models/reference/{name}.json")
            if not halves_json.is_file():
                problems.append(f"missing reference halves: models/reference/halves/{name}.json")
    for stan in sorted((ROOT / "models").glob("*.stan")):
        if stan.stem not in manifest_models:
            problems.append(f"unlisted Stan model in models/: {stan.name}")
    ref_dir = ROOT / "models" / "reference"
    if ref_dir.is_dir():
        for ref_file in sorted(ref_dir.glob("*.json")):
            if ref_file.stem not in expected_ref_models:
                problems.append(f"orphaned reference posterior not in manifest: models/reference/{ref_file.name}")
    halves_dir = ref_dir / "halves"
    if halves_dir.is_dir():
        for halves_file in sorted(halves_dir.glob("*.json")):
            if halves_file.stem not in expected_ref_models:
                problems.append(f"orphaned reference halves not in manifest: models/reference/halves/{halves_file.name}")
    return problems


def check_v3_release_parity() -> list[str]:
    problems: list[str] = []
    baseline_path = ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"
    cfg_path = ROOT / "flywheel" / "src" / "config.ts"
    export_path = ROOT / "scripts" / "export_v3_site_data.py"
    if not baseline_path.is_file():
        return ["missing flywheel/public/data/v3_baseline.json"]
    if not cfg_path.is_file():
        return ["missing flywheel/src/config.ts"]
    if not export_path.is_file():
        return ["missing scripts/export_v3_site_data.py"]

    on_disk_bytes = baseline_path.read_bytes()
    baseline = json.loads(on_disk_bytes.decode("utf-8"))
    release_id = baseline.get("release_id")
    cfg_src = cfg_path.read_text(encoding="utf-8")
    if f'V3_RELEASE_ID = "{release_id}"' not in cfg_src:
        problems.append(f'flywheel/src/config.ts V3_RELEASE_ID does not match v3_baseline.json ("{release_id}")')
    for arena in ("posterior", "evidence", "amortized", "sbi", "audit", "optimum", "pde"):
        if f'"{arena}"' not in cfg_src:
            problems.append(f'flywheel/src/config.ts missing arena "{arena}"')

    # Verify every embedded report path exists on disk.
    for rel in baseline.get("reports") or []:
        if not isinstance(rel, str) or not (ROOT / rel).is_file():
            problems.append(f"missing report referenced in v3_baseline.json: {rel!r}")
    sciml_report = (baseline.get("sciml_diagnostics") or {}).get("report")
    if sciml_report is not None and (not isinstance(sciml_report, str) or not (ROOT / sciml_report).is_file()):
        problems.append(f"missing sciml_diagnostics.report referenced in v3_baseline.json: {sciml_report!r}")

    # Verify export_v3_site_data.py RELEASE_ID parity and deterministic byte-for-byte regeneration.
    spec = importlib.util.spec_from_file_location("_export_v3_site_data", export_path)
    assert spec and spec.loader
    exp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp_mod)
    if exp_mod.RELEASE_ID != release_id:
        problems.append(
            f'scripts/export_v3_site_data.py RELEASE_ID ("{exp_mod.RELEASE_ID}") '
            f'does not match v3_baseline.json ("{release_id}")'
        )
    regen_payload = exp_mod.build_v3_baseline_payload()
    regen_text = json.dumps(regen_payload, indent=2) + "\n"
    if len(regen_text.encode("utf-8")) >= exp_mod.MAX_BASELINE_BYTES:
        regen_text = json.dumps(regen_payload, separators=(",", ":")) + "\n"
    if regen_text.encode("utf-8") != on_disk_bytes:
        problems.append(
            "drift: regenerating flywheel/public/data/v3_baseline.json via "
            "scripts/export_v3_site_data.py does not match checked-in file"
        )
    return problems


def check_d1_schema_replay() -> list[str]:
    problems: list[str] = []
    schema_path = ROOT / "flywheel" / "schema.sql"
    seed_script = ROOT / "flywheel" / "seed_v3.py"
    baseline_path = ROOT / "flywheel" / "public" / "data" / "v3_baseline.json"
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        indexes = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        for req_table in (
            "submissions",
            "submission_parents",
            "sources",
            "verify_queue",
            "claims",
            "notes",
            "note_links",
            "api_keys",
            "view_stats",
            "flywheel_counters",
        ):
            if req_table not in tables:
                problems.append(f"D1 schema replay missing table: {req_table}")
        for req_idx in ("idx_submissions_board_desc", "idx_submissions_board_asc", "idx_submissions_frontier_eligible"):
            if req_idx not in indexes:
                problems.append(f"D1 schema replay missing index: {req_idx}")

        # Also replay seed_v3.py cleanly twice to confirm idempotency and trigger accuracy.
        spec = importlib.util.spec_from_file_location("_seed_v3", seed_script)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        sql = mod.generate_seed_sql(payload)
        conn.executescript(sql)
        conn.executescript(sql)
        n_subs = conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
        n_stat = conn.execute("SELECT COALESCE(SUM(total_submissions), 0) FROM view_stats").fetchone()[0]
        if n_subs != len(payload["runs"]) or n_stat != n_subs:
            problems.append(f"D1 seed count mismatch: submissions={n_subs}, view_stats={n_stat}, expected={len(payload['runs'])}")
    except sqlite3.Error as exc:
        problems.append(f"D1 schema replay failed: {exc}")
    finally:
        conn.close()
    return problems


def main() -> int:
    all_problems: list[str] = []
    for name, fn in (
        ("forbidden_tracked", check_forbidden_tracked),
        ("join_parity", check_join_parity),
        ("model_manifest", check_model_manifest),
        ("v3_release_parity", check_v3_release_parity),
        ("d1_schema_replay", check_d1_schema_replay),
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
