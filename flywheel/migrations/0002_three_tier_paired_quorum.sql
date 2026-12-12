-- Upgrade existing Flywheel v3 D1 databases to the 3-Tier Paired-Against-Incumbent
-- Community Benchmark & Donated-Compute Verification Spine.
-- Note: submission_parents.relation already permits 'incumbent' in v3 schema.sql.
-- Run once on an existing v3 D1 database before deploying:
--   npx wrangler d1 execute apin-flywheel --remote --yes --file=./migrations/0002_three_tier_paired_quorum.sql

-- Author-writable claimed paired columns
ALTER TABLE submissions ADD COLUMN claimed_incumbent_id TEXT;
ALTER TABLE submissions ADD COLUMN claimed_incumbent_sha256 TEXT CHECK (claimed_incumbent_sha256 IS NULL OR length(claimed_incumbent_sha256) = 64);
ALTER TABLE submissions ADD COLUMN claimed_paired_log_ratio_median REAL;
ALTER TABLE submissions ADD COLUMN claimed_paired_log_ratio_ci_lo REAL;
ALTER TABLE submissions ADD COLUMN claimed_paired_log_ratio_ci_hi REAL;
ALTER TABLE submissions ADD COLUMN claimed_bias_ess_per_1k_evals REAL CHECK (claimed_bias_ess_per_1k_evals IS NULL OR claimed_bias_ess_per_1k_evals >= 0);

-- Verifier-owned paired & 3-tier columns
ALTER TABLE submissions ADD COLUMN incumbent_id TEXT;
ALTER TABLE submissions ADD COLUMN incumbent_sha256 TEXT CHECK (incumbent_sha256 IS NULL OR length(incumbent_sha256) = 64);
ALTER TABLE submissions ADD COLUMN paired_log_ratio_median REAL;
ALTER TABLE submissions ADD COLUMN paired_log_ratio_ci_lo REAL;
ALTER TABLE submissions ADD COLUMN paired_log_ratio_ci_hi REAL;
ALTER TABLE submissions ADD COLUMN paired_vs_nutpie_median REAL;
ALTER TABLE submissions ADD COLUMN paired_vs_nutpie_ci_lo REAL;
ALTER TABLE submissions ADD COLUMN paired_vs_nutpie_ci_hi REAL;
ALTER TABLE submissions ADD COLUMN bias_ess_per_1k_evals REAL CHECK (bias_ess_per_1k_evals IS NULL OR bias_ess_per_1k_evals >= 0);
ALTER TABLE submissions ADD COLUMN verification_tier TEXT NOT NULL DEFAULT 'claimed' CHECK (verification_tier IN ('claimed', 'community', 'official'));
ALTER TABLE submissions ADD COLUMN community_verified_at TEXT;

-- Preserve existing verified rows as official
UPDATE submissions SET verification_tier = 'official' WHERE state = 'verified' AND verification_tier = 'claimed';

-- Concurrent verification leases table
CREATE TABLE IF NOT EXISTS verify_leases (
  lease_token_hash TEXT PRIMARY KEY,
  submission_id TEXT NOT NULL,
  leased_by TEXT NOT NULL,
  verifier_role TEXT NOT NULL CHECK (verifier_role IN ('contributor', 'admin')),
  kind TEXT NOT NULL DEFAULT 'challenger' CHECK (kind IN ('challenger', 'canary', 'crown')),
  backend TEXT NOT NULL DEFAULT 'local' CHECK (backend IN ('local', 'colab-remote', 'donate')),
  lease_mode TEXT NOT NULL DEFAULT 'legacy' CHECK (lease_mode IN ('legacy', 'community', 'crown', 'canary')),
  canary_target_id TEXT,
  expected_passed INTEGER,
  expected_median REAL,
  expected_tol REAL,
  lease_arena TEXT NOT NULL,
  lease_hardware_profile TEXT NOT NULL,
  lease_suite TEXT NOT NULL,
  lease_source_sha TEXT,
  lease_artifact_ref TEXT,
  leased_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'completed', 'expired', 'revoked'))
);

-- Immutable verification attempt ledger
CREATE TABLE IF NOT EXISTS verification_attempts (
  id TEXT PRIMARY KEY,
  submission_id TEXT NOT NULL,
  verifier TEXT NOT NULL,
  verifier_role TEXT NOT NULL CHECK (verifier_role IN ('contributor', 'admin')),
  kind TEXT NOT NULL CHECK (kind IN ('challenger', 'canary', 'crown')),
  backend TEXT NOT NULL DEFAULT 'local' CHECK (backend IN ('local', 'colab-remote', 'donate')),
  incumbent_id TEXT,
  incumbent_sha256 TEXT,
  paired_log_ratio_median REAL,
  paired_log_ratio_ci_lo REAL,
  paired_log_ratio_ci_hi REAL,
  paired_vs_nutpie_median REAL,
  paired_vs_nutpie_ci_lo REAL,
  paired_vs_nutpie_ci_hi REAL,
  bias_ess_per_1k_evals REAL,
  primary_score REAL,
  passed INTEGER NOT NULL,
  draws_sha256 TEXT,
  eval_digest TEXT,
  flagged INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  UNIQUE (submission_id, verifier, kind)
);

DROP INDEX IF EXISTS idx_submissions_frontier_eligible;
CREATE INDEX IF NOT EXISTS idx_submissions_frontier_eligible
  ON submissions (arena, hardware_profile, suite, created_at ASC, id ASC)
  WHERE state = 'verified' AND verification_tier = 'official' AND role = 'contender' AND primary_score IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_submissions_tier
  ON submissions (verification_tier, arena, hardware_profile, suite, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_verify_leases_sub_status ON verify_leases (submission_id, status, expires_at);
CREATE INDEX IF NOT EXISTS idx_verify_leases_holder ON verify_leases (lower(leased_by), status, expires_at);
CREATE INDEX IF NOT EXISTS idx_verification_attempts_sub ON verification_attempts (submission_id, kind, verifier_role, flagged, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_verification_attempts_verifier ON verification_attempts (lower(verifier), flagged, created_at DESC);
