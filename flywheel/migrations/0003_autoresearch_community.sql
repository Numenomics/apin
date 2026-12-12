-- Upgrade existing Flywheel v3 D1 databases to the auto-research community features:
--   1. Attempt & Useful-Failure ("Graveyard") Ledger (`attempts` table)
--   2. MAP-Elites per-geometry-niche scores on submissions (`niche_scores_json`)
--      plus Yukon/LeftToSolve-style `model_id` / `agent_harness` attribution
--   3. Optional Lean 4 (`pudding`) formal invariance certificate metadata
--      (`lean_theorem`, `lean_source_sha256`, server-controlled `lean_verified`)
-- All changes are additive/optional: existing submissions and tiers are preserved.
-- Run once on an existing v3 D1 database before deploying:
--   npx wrangler d1 execute apin-flywheel --remote --yes --file=./migrations/0003_autoresearch_community.sql

ALTER TABLE submissions ADD COLUMN model_id TEXT;
ALTER TABLE submissions ADD COLUMN agent_harness TEXT;
ALTER TABLE submissions ADD COLUMN niche_scores_json TEXT;
ALTER TABLE submissions ADD COLUMN lean_theorem TEXT;
ALTER TABLE submissions ADD COLUMN lean_source_sha256 TEXT CHECK (lean_source_sha256 IS NULL OR length(lean_source_sha256) = 64);
ALTER TABLE submissions ADD COLUMN lean_verified INTEGER NOT NULL DEFAULT 0 CHECK (lean_verified IN (0, 1));
ALTER TABLE submissions ADD COLUMN lean_verified_at TEXT;
ALTER TABLE submissions ADD COLUMN lean_verified_by TEXT;

CREATE TABLE IF NOT EXISTS attempts (
  id TEXT PRIMARY KEY,
  agent_id TEXT NOT NULL,
  author TEXT NOT NULL,
  model_id TEXT,
  arena TEXT CHECK (arena IS NULL OR arena IN ('posterior', 'evidence', 'amortized', 'sbi', 'audit', 'optimum', 'pde')),
  niche TEXT,
  outcome TEXT NOT NULL DEFAULT 'working' CHECK (outcome IN ('working', 'dead_end', 'stepping_stone', 'submitted', 'abandoned')),
  strategy TEXT NOT NULL,
  breaks_at TEXT,
  salvage TEXT,
  submission_id TEXT,
  suite TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_attempts_arena_outcome ON attempts (arena, outcome, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_niche_outcome ON attempts (niche, outcome, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_agent ON attempts (lower(agent_id), created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_submission ON attempts (submission_id, created_at DESC)
  WHERE submission_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_submissions_lean_verified
  ON submissions (lean_verified, arena, created_at DESC)
  WHERE lean_verified = 1;
