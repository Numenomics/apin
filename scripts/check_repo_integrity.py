#!/usr/bin/env python3
"""Repository integrity checks run in CI.

Checks:
  1. No forbidden local/cache files tracked by Git (.wrangler/, .apin/, flywheel/seed.sql, etc.).
  2. Byte-for-byte parity across join.txt, the public asset and the Worker response.
  3. 1:1 parity across models/manifest.json, models/*.stan, shipped models/data/*.json (including SHA-256),
     models/reference/*.json (+ halves/) and shipped posteriordb chain archives.
  4. Release constant agreement across flywheel/src/config.ts (V3_RELEASE_ID),
     scripts/export_v3_site_data.py, and flywheel/public/data/v3_baseline.json.
  5. SQLite replay of flywheel/schema.sql and flywheel/seed_v3.py over clean and outdated snapshots.

Usage:
    uv run python scripts/check_repo_integrity.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sqlite3
import subprocess
import sys
import zipfile
from collections.abc import Iterable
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

PRIVATE_LEAK_FORBIDDEN_FILENAMES = frozenset({
    "pack_manifest.json",
    "logz_manifest.json",
    "eval_ledger.jsonl",
    "raw_shard_checksums.json",
})
PRIVATE_LEAK_ARTIFACT_SUFFIXES = frozenset({".stan", ".num", ".npz"})
# Only schema/guard tests, the guard module itself, and docs may contain synthetic `priv_test_*` fixtures.
PRIVATE_LEAK_SYNTHETIC_ALLOWLIST_FILES = frozenset({
    "tests/test_private_pack_and_provenance.py",
    "tests/test_codex_and_integrity.py",
    "scripts/check_repo_integrity.py",
})
PRIVATE_LEAK_SYNTHETIC_ALLOWLIST_PREFIXES = ("docs/",)
_PRIVATE_ANY_ID_RE = re.compile(r"(?<![a-z0-9])(?:pdb_)?priv_[a-z0-9][a-z0-9_]*\b", re.IGNORECASE)
_PRIVATE_REAL_ID_RE = re.compile(r"(?<![a-z0-9])(?:pdb_)?priv_(?!test_)[a-z0-9][a-z0-9_]*\b", re.IGNORECASE)
_PRIVATE_REF_NPZ_HASH_RE = re.compile(
    r"""(?:['"]?reference_npz_sha256['"]?\s*[:=]\s*['"]?([0-9a-f]{64})['"]?)""",
    re.IGNORECASE,
)
_PRIVATE_NPZ_REF_RE = re.compile(r"(?<![a-z0-9])(?:pdb_)?priv_[a-z0-9_]+\.npz\b", re.IGNORECASE)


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
    from apin_eval.posteriordb_targets import ALL_PDB_CASE_IDS, PDB_CASE_IDS, load_pool

    expected = {"pdb_" + e["model"] for e in entries
                if e["data_shipped"] and e["reference"]["source"] == "posteriordb"}
    if set(PDB_CASE_IDS) != expected or len(expected) != 8:
        problems.append("posteriordb cases differ from the eight shipped manifest entries")
    for cid in ALL_PDB_CASE_IDS:
        try:
            names = json.loads((ref_dir / f"{cid[4:]}.json").read_text())["names"]
            load_pool(ref_dir / "posteriordb" / f"{cid}.npz", names)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            problems.append(f"invalid posteriordb reference for {cid}: {exc}")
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
    arenas = ["posterior", "sbi", "amortized"]
    if baseline.get("arenas") != arenas or {r["arena"] for r in baseline["runs"]} != set(arenas):
        problems.append("snapshot must cover exactly the three Evaluation Suite pillars")
    if f"export const ARENAS = {json.dumps(arenas)} as const" not in cfg_src:
        problems.append("Worker arena registry drift")
    from apin_eval.panels import FRONTIER_BOARD_SPECS, FRONTIER_CASE_NICHES, FRONTIER_SEALED_HOLDOUT_CASE_IDS
    from apin_eval.friends_targets import FRIENDS_CASE_IDS
    from apin_eval.frontier_stan import FRONTIER_DEV_CASE_IDS, FRONTIER_VAL_CASE_IDS, FRONTIER_HOLDOUT_CASE_IDS
    from apin_eval.open_ended import DEFAULT_OPEN_ENDED_CONFIG, DEFAULT_REFERENCE_BUDGET_S
    from apin_eval.posteriordb_targets import PDB_SPLITS
    from apin_eval.v08_suite import V08_PUBLIC_CASE_IDS, V08_SEALED_HOLDOUT_CASE_IDS

    public = set(FRONTIER_DEV_CASE_IDS + FRIENDS_CASE_IDS + PDB_SPLITS["posteriordb"])
    boards = [(b.suite, b.case_ids[0]) for b in FRONTIER_BOARD_SPECS.values() if not b.is_generalist]
    if len(boards) != 19 or {cid for _, cid in boards} != public or set(FRONTIER_CASE_NICHES) != public:
        problems.append("public challenge targets differ from the Evaluation Suite")
    if FRONTIER_SEALED_HOLDOUT_CASE_IDS != FRONTIER_VAL_CASE_IDS + FRONTIER_HOLDOUT_CASE_IDS + PDB_SPLITS["posteriordb_holdout"]:
        problems.append("sealed challenge targets differ from the Evaluation Suite")

    # Single-source-of-truth parity across apin_eval, export_v08, split_registry, Worker, and site.js
    if DEFAULT_REFERENCE_BUDGET_S != 5.0 or DEFAULT_OPEN_ENDED_CONFIG.reference_budget_s != 5.0:
        problems.append("OpenEndedConfig.reference_budget_s must equal 5.0")
    split_reg = json.loads((ROOT / "apin_eval" / "split_registry.json").read_text(encoding="utf-8"))
    declared_splits = set(split_reg.get("splits") or [])
    used_splits = {t.get("split") for t in split_reg.get("targets") or []}
    missing_header_splits = sorted(s for s in used_splits if s and s not in declared_splits)
    if missing_header_splits:
        problems.append(f"apin_eval/split_registry.json header splits missing: {missing_header_splits}")
    v08_exp_spec = importlib.util.spec_from_file_location(
        "_export_v08_apin_release", ROOT / "eval" / "scripts" / "export_v08_apin_release.py"
    )
    assert v08_exp_spec and v08_exp_spec.loader
    v08_exp_mod = importlib.util.module_from_spec(v08_exp_spec)
    v08_exp_spec.loader.exec_module(v08_exp_mod)
    if set(v08_exp_mod.V08_SEALED_HOLDOUT_CASE_IDS) != set(V08_SEALED_HOLDOUT_CASE_IDS):
        problems.append("export_v08_apin_release.V08_SEALED_HOLDOUT_CASE_IDS drifted from apin_eval.v08_suite")
    if "v08_orthogonal" in v08_exp_mod.V08_HOLDOUT_SPLITS:
        problems.append("v08_orthogonal must be public (not in V08_HOLDOUT_SPLITS)")
    if len(V08_PUBLIC_CASE_IDS) != 30 or len(V08_SEALED_HOLDOUT_CASE_IDS) != 8:
        problems.append("v08_suite target counts must be 30 public and 8 sealed holdouts")
    if '"frontier_v08"' not in cfg_src or '"frontier_v08_fast"' not in cfg_src:
        problems.append("flywheel/src/config.ts missing frontier_v08 / frontier_v08_fast in V08_HEADLINE_SUITES")
    db_src = (ROOT / "flywheel" / "src" / "db.ts").read_text(encoding="utf-8")
    if "V08_HEADLINE_SUITES" not in db_src or "isOfficialRecordEligible" not in db_src:
        problems.append("flywheel/src/db.ts missing V08_HEADLINE_SUITES or official record gate")
    site_src = (ROOT / "flywheel" / "public" / "assets" / "site.js").read_text(encoding="utf-8")
    if "frontier_v08" not in site_src or "frontier_v08_fast" not in site_src:
        problems.append("flywheel/public/assets/site.js missing frontier_v08 / frontier_v08_fast")
    if '.replace(/^numenomics_gpu_t4$/, "Cascade v0.5.2 (GPU)")' in site_src:
        problems.append("flywheel/public/assets/site.js still contains hardcoded Cascade v0.5.2 (GPU) regex")
    # Verify every embedded report path exists on disk.
    for rel in baseline.get("reports") or []:
        if not isinstance(rel, str) or not (ROOT / rel).is_file():
            problems.append(f"missing report referenced in v3_baseline.json: {rel!r}")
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
    for path, rendered in exp_mod.registry_projections():
        if path.read_text() != rendered:
            problems.append(f"challenge registry drift in {path.name}")
    for source, public_name in exp_mod.METHOD_SOURCE_FILES.values():
        public_file = exp_mod.PUBLIC_SOURCES_DIR / public_name
        if not public_file.is_file() or public_file.read_bytes() != (ROOT / source).read_bytes():
            problems.append(f"stale source template {public_name}")
    regen_payload = exp_mod.build_v3_baseline_payload()
    regen_text = json.dumps(regen_payload, separators=(",", ":"), allow_nan=False) + "\n"
    if len(regen_text.encode()) >= exp_mod.MAX_BASELINE_BYTES:
        problems.append("baseline snapshot exceeds its size limit")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        full = exp_mod.build_v3_baseline_payload(keep_full_metrics=True)
        exp_mod._write_per_board_artifacts(Path(tmp) / baseline_path.name, full["runs"])
        def files(directory):
            return {p.name: p.read_bytes() for p in (directory / "boards").glob("*.json")}
        if files(Path(tmp)) != files(baseline_path.parent):
            problems.append("stale or missing board details")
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
        # Reproduce the older schema, which accepted the now retired arenas.
        conn.execute("PRAGMA ignore_check_constraints = ON")
        keep = payload["runs"][0]
        columns = [row[1] for row in conn.execute("PRAGMA table_info(submissions)")]
        clone = dict(zip(columns, conn.execute("SELECT * FROM submissions WHERE id=?", (keep["id"],)).fetchone()))

        def add_row(row_id, arena, suite):
            clone.update(id=row_id, arena=arena, suite=suite, created_at="2099-01-01")
            conn.execute(f"INSERT INTO submissions VALUES ({','.join('?' for _ in columns)})", tuple(clone.values()))

        add_row("contributor", "posterior", "frontier")
        conn.execute("INSERT INTO submission_parents(child,parent) VALUES ('contributor',?)", (keep["id"],))
        renamed = [(old, new, next(r["id"] for r in payload["runs"] if r["method"] == new))
                   for old, new in mod.RENAMED_SNAPSHOT_METHODS.items()]
        for _, _, new_id in renamed:
            conn.execute("INSERT OR IGNORE INTO submission_parents(child,parent) VALUES ('contributor',?)", (new_id,))
        original_edges = set(conn.execute("SELECT * FROM submission_parents"))
        for stale_id, arena, suite in (
            ("snap:evidence:cpu-1:core:old", "evidence", "core"),
            ("snap:posterior:cpu-1:frontier_blr_5d:old", "posterior", "frontier_blr_5d"),
            ("snap:obsolete", keep["arena"], keep["suite"]),
            ("old-contributor", "audit", "core"),
        ):
            add_row(stale_id, arena, suite)
            conn.execute("INSERT INTO submission_parents(child,parent) VALUES (?,?)", (stale_id, keep["id"]))
            conn.execute("INSERT INTO submission_parents(child,parent) VALUES (?,?)", ("contributor", stale_id))
        # Edges to a renamed snapshot slug must follow it instead of being pruned.
        for old, new, new_id in renamed:
            conn.execute("UPDATE submission_parents SET parent=? WHERE child='contributor' AND parent=?",
                         (new_id.replace(new, old), new_id))
        conn.execute("PRAGMA ignore_check_constraints = OFF")
        conn.executescript(sql)
        conn.executescript(sql)
        if set(conn.execute("SELECT * FROM submission_parents")) != original_edges:
            problems.append("D1 seed did not preserve exactly the live lineage")
        if {row[0] for row in conn.execute("SELECT id FROM submissions")} != {"contributor", *(r["id"] for r in payload["runs"])}:
            problems.append("D1 seed did not preserve exactly the current snapshot and live contributor")
        actual = set(conn.execute("SELECT * FROM view_stats"))
        expected = set(conn.execute("""
            SELECT arena, hardware_profile, suite, COUNT(*), SUM(state='verified'),
                   SUM(state IN ('claimed','needs-verification')), SUM(frontier_step=1), MAX(created_at)
            FROM submissions GROUP BY arena, hardware_profile, suite
        """))
        if actual != expected:
            problems.append("D1 view_stats differs from grouped submissions after pruning")
        counter = conn.execute("SELECT value FROM flywheel_counters WHERE name='submissions'").fetchone()
        if counter != (len(payload["runs"]) + 1,):
            problems.append("D1 submissions counter drifted during pruning")

        # Verify in-place production deploy migration: pre-0005 submissions schema + ci.yml
        # additive ALTER TABLE statements (applied twice for idempotency) + schema.sql + seed.sql.
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        if not ci_path.is_file():
            problems.append("missing .github/workflows/ci.yml for deploy migration parity check")
        else:
            ci_text = ci_path.read_text(encoding="utf-8")
            import re as _re
            alters = _re.findall(r'ALTER TABLE submissions ADD COLUMN [^"\n]+;', ci_text)
            mig0005_cols = (
                "rhat", "ess_bulk", "ess_tail", "divergences", "diag_clean",
                "reliability", "compile_s", "warmup_s", "sample_s", "ebfmi",
            )
            missing_ci_cols = [c for c in mig0005_cols if not any(f"ADD COLUMN {c} " in a for a in alters)]
            if missing_ci_cols:
                problems.append(f".github/workflows/ci.yml deploy-flywheel missing 0005 ALTER TABLE for: {missing_ci_cols}")
            else:
                schema_text = schema_path.read_text(encoding="utf-8")
                pre_lines = [
                    ln for ln in schema_text.splitlines()
                    if not _re.match(r"^\s*(?:" + "|".join(mig0005_cols) + r")\s+(?:REAL|INTEGER|TEXT)\b", ln)
                ]
                upg = sqlite3.connect(":memory:")
                try:
                    upg.executescript("\n".join(pre_lines))
                    # Apply twice to verify idempotency (second pass must only hit duplicate column name).
                    for pass_idx in range(2):
                        for stmt in alters:
                            try:
                                upg.execute(stmt)
                            except sqlite3.OperationalError as exc:
                                if pass_idx == 1 and "duplicate column name" in str(exc).lower():
                                    continue
                                raise
                    upg.executescript(schema_text)
                    upg.executescript(sql)
                    upg_cols = {row[1] for row in upg.execute("PRAGMA table_info(submissions)")}
                    still_missing = [c for c in mig0005_cols if c not in upg_cols]
                    if still_missing:
                        problems.append(f"in-place D1 upgrade replay missing columns: {still_missing}")
                finally:
                    upg.close()
    except sqlite3.Error as exc:
        problems.append(f"D1 schema replay failed: {exc}")
    finally:
        conn.close()
    return problems


def check_prompt_role_isolation() -> list[str]:
    """Verify AGENT_PROMPT and UNUSED_TOKENS_PROMPT in site.js enforce Role-A/B isolation and --reps 10 --salt random."""
    problems: list[str] = []
    site_js = (ROOT / "flywheel" / "public" / "assets" / "site.js").read_text(encoding="utf-8")
    for const_name in ("AGENT_PROMPT", "UNUSED_TOKENS_PROMPT"):
        marker = f"const {const_name} = "
        if marker not in site_js:
            problems.append(f"missing {const_name} in flywheel/public/assets/site.js")
            continue
        raw = site_js.split(marker, 1)[1].split(";\n", 1)[0]
        try:
            prompt_text = json.loads(raw)
        except json.JSONDecodeError as exc:
            problems.append(f"could not parse {const_name} JSON string in site.js: {exc}")
            continue
        for required in ("--diverse --clean", "--reps 10", "--salt random", "Role-A", "Role-B", "include_ledger=1"):
            if required not in prompt_text:
                problems.append(f"{const_name} in site.js missing required Role-A/B / screening directive: {required!r}")
        for forbidden in ("read `GET /api/notes", "and `GET /api/notes", "Harvest `salvage` insights and `/api/notes`", "--reps 3"):
            if forbidden in prompt_text:
                problems.append(f"{const_name} in site.js leaks forbidden Role-A graveyard/notes directive: {forbidden!r}")
    # Confirm auto-research.md and join.txt carry the same core directives
    for doc_name in ("auto-research.md", "join.txt"):
        doc_text = (ROOT / doc_name).read_text(encoding="utf-8")
        for required in ("--diverse --clean", "--reps 10", "--salt random", "Role-A", "Role-B", "include_ledger=1"):
            if required not in doc_text:
                problems.append(f"{doc_name} missing Role-A/B / screening directive: {required!r}")
    return problems


def _tracked_repo_files() -> list[str]:
    if (ROOT / ".git").exists():
        res = subprocess.run(
            ["git", "ls-files"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        # Keep tracked files under upstream/ (e.g. upstream/*.md); git submodule gitlinks are
        # directories and are naturally skipped by `path.is_file()`.
        return [rel for rel in res.stdout.splitlines() if rel]
    skip_dirs = {".git", ".venv", "__pycache__", "node_modules", "target"}
    rels: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(ROOT).parts
        if any(p in skip_dirs for p in rel_parts):
            continue
        rels.append(path.relative_to(ROOT).as_posix())
    return rels


def _is_synthetic_test_allowlisted(rel: str) -> bool:
    return rel in PRIVATE_LEAK_SYNTHETIC_ALLOWLIST_FILES or any(
        rel.startswith(prefix) for prefix in PRIVATE_LEAK_SYNTHETIC_ALLOWLIST_PREFIXES
    )


def _read_text_if_not_binary(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return ""
    # Detect UTF-16 (BOM or BOM-less alternating NUL bytes) before rejecting binary NULs.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            return raw.decode("utf-16", errors="ignore")
    head = raw[:8192]
    if b"\x00" in head:
        if len(head) >= 4 and len(head) % 2 == 0:
            even_nuls = sum(1 for b in head[0::2] if b == 0)
            odd_nuls = sum(1 for b in head[1::2] if b == 0)
            half = len(head) // 2
            if odd_nuls >= 0.7 * half and even_nuls <= 0.1 * half:
                return raw.decode("utf-16-le", errors="ignore")
            if even_nuls >= 0.7 * half and odd_nuls <= 0.1 * half:
                return raw.decode("utf-16-be", errors="ignore")
        return None
    return raw.decode("utf-8", errors="ignore")


def check_private_holdout_zero_leak(
    *,
    forbidden_npz_hashes: Iterable[str] = (),
) -> list[str]:
    """Fail closed if private holdout target IDs, model files, or reference `.npz` hashes leak into public `apin`.

    Scans ALL git-tracked text files (any extension, including extensionless files and tracked
    files under `upstream/`) case-insensitively. Synthetic `priv_test_*` fixture IDs are permitted
    ONLY inside allowlisted schema/guard tests and docs.
    """
    problems: list[str] = []
    extra_hashes = {h.strip().lower() for h in forbidden_npz_hashes if h and h.strip()}

    split_reg_path = ROOT / "apin_eval" / "split_registry.json"
    if split_reg_path.is_file():
        try:
            split_reg = json.loads(split_reg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"unreadable apin_eval/split_registry.json: {exc}")
        else:
            for s in split_reg.get("splits") or ():
                if isinstance(s, str) and s.lower().startswith("private_"):
                    problems.append(f"private split leaked into apin_eval/split_registry.json: {s!r}")
            for entry in split_reg.get("targets") or ():
                tid = str(entry.get("target_id") or "")
                sp = str(entry.get("split") or "")
                tid_l = tid.lower()
                if tid_l.startswith(("priv_", "pdb_priv_")) or sp.lower().startswith("private_"):
                    problems.append(f"private target leaked into apin_eval/split_registry.json: {tid!r} ({sp!r})")

    manifest_path = ROOT / "models" / "manifest.json"
    if manifest_path.is_file():
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"unreadable models/manifest.json: {exc}")
        else:
            for entry in entries if isinstance(entries, list) else ():
                model = str(entry.get("model") or "")
                if model.lower().startswith(("priv_", "pdb_priv_")):
                    problems.append(f"private model leaked into models/manifest.json: {model!r}")

    for rel in _tracked_repo_files():
        path = ROOT / rel
        if not path.is_file():
            continue
        p = Path(rel)
        name = p.name
        lower_rel = rel.lower()

        if name.lower() in PRIVATE_LEAK_FORBIDDEN_FILENAMES:
            problems.append(f"private holdout manifest/ledger artifact tracked in public repo: {rel}")
        if p.stem.lower().startswith(("priv_", "pdb_priv_")) or any(
            part.lower().startswith(("priv_", "pdb_priv_")) for part in p.parts
        ):
            problems.append(f"private holdout file path tracked in public repo: {rel}")
        if (
            p.suffix.lower() in PRIVATE_LEAK_ARTIFACT_SUFFIXES
            or lower_rel.startswith("models/data/")
            or lower_rel.startswith("models/reference/")
        ) and "private_holdout" in lower_rel:
            problems.append(f"private holdout model/reference artifact tracked in public repo: {rel}")

        text = _read_text_if_not_binary(path)
        if text is None:
            continue

        allowlisted = _is_synthetic_test_allowlisted(rel)
        pat = _PRIVATE_REAL_ID_RE if allowlisted else _PRIVATE_ANY_ID_RE
        hits = sorted(set(pat.findall(text)))
        if hits:
            problems.append(f"private target ID leak in {rel}: {hits[:8]}")

        # Never allowlist docs/ (or any file) for literal reference_npz_sha256 digests!
        if _PRIVATE_REF_NPZ_HASH_RE.search(text):
            problems.append(f"private reference_npz_sha256 digest leaked in {rel}")
        if not allowlisted:
            npz_hits = sorted(set(_PRIVATE_NPZ_REF_RE.findall(text)))
            if npz_hits:
                problems.append(f"private reference .npz path leaked in {rel}: {npz_hits[:8]}")

        if extra_hashes:
            lower_text = text.lower()
            leaked_hashes = sorted(h for h in extra_hashes if h in lower_text)
            if leaked_hashes:
                problems.append(f"private reference .npz SHA-256 hash leaked in {rel}: {leaked_hashes[:4]}")

    return problems


def check_eval_model_sources() -> list[str]:
    """No held-out source in any file eval.numenomics.com serves, and a bundle that matches its sources."""
    spec = importlib.util.spec_from_file_location(
        "_export_public_model_sources", ROOT / "eval" / "scripts" / "export_public_model_sources.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.problems(ROOT)


def main() -> int:
    all_problems: list[str] = []
    for name, fn in (
        ("forbidden_tracked", check_forbidden_tracked),
        ("private_holdout_zero_leak", check_private_holdout_zero_leak),
        ("eval_model_sources", check_eval_model_sources),
        ("join_parity", check_join_parity),
        ("prompt_role_isolation", check_prompt_role_isolation),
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
