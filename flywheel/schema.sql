-- apin Flywheel v3 D1 SQLite schema (clean-slate first-principles design).
-- Unified Research DAG + 3 Evaluation Suite pillars + Verifier-Owned Scoring + Bounded Reads.

CREATE TABLE IF NOT EXISTS submissions (
  id TEXT PRIMARY KEY,
  -- Typed (Output, Access, Workload) task contract projected into 3 arenas x 3 unpooled hardware profiles
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'sbi', 'amortized')),
  output_contract TEXT NOT NULL CHECK (output_contract IN ('distribution', 'queries')),
  access_contract TEXT NOT NULL CHECK (access_contract IN ('blackbox', 'whitebox', 'simulator', 'multifidelity')),
  workload TEXT NOT NULL,
  hardware_profile TEXT NOT NULL CHECK (hardware_profile IN ('cpu-1', 'cpu-N', 'gpu-T4')),
  suite TEXT NOT NULL,
  release_id TEXT NOT NULL,

  -- Method identity & structured taxonomy
  method TEXT NOT NULL,
  method_family TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'contender' CHECK (role IN ('contender', 'baseline', 'negative_control')),
  language TEXT,
  precision TEXT CHECK (precision IS NULL OR precision IN ('fp32', 'fp64', 'mixed')),
  timing_mode TEXT CHECK (timing_mode IS NULL OR timing_mode IN ('cold', 'warm')),
  training_provenance TEXT CHECK (training_provenance IS NULL OR training_provenance IN ('verifier_metered', 'supplied_artifact')),
  certified INTEGER CHECK (certified IS NULL OR certified IN (0, 1)),
  harlequin_id TEXT,
  codex_refs TEXT NOT NULL DEFAULT '[]',

  -- Two-level elevator pitches & scientific narrative
  method_summary TEXT NOT NULL,
  delta_summary TEXT,
  hypothesis TEXT,
  decision TEXT NOT NULL DEFAULT 'submitted' CHECK (decision IN (
    'submitted', 'keep', 'keep_baseline', 'keep_simpler',
    'discard_no_gain', 'discard_failed', 'discard_invalid', 'exploratory'
  )),

  -- Author & agent metadata
  author TEXT NOT NULL,
  author_tier TEXT NOT NULL CHECK (author_tier IN ('provisional', 'contributor', 'admin')),
  agent_model TEXT,
  model_id TEXT,
  agent_harness TEXT,
  run_id TEXT,

  -- Reproducibility: inline source blob and/or pinned external artifact URI
  source_sha TEXT,
  artifact_ref TEXT,
  code_sha TEXT,

  -- Auto-research community metadata (all optional/additive)
  niche_scores_json TEXT,
  lean_theorem TEXT,
  lean_source_sha256 TEXT CHECK (lean_source_sha256 IS NULL OR length(lean_source_sha256) = 64),
  lean_verified INTEGER NOT NULL DEFAULT 0 CHECK (lean_verified IN (0, 1)),
  lean_verified_at TEXT,
  lean_verified_by TEXT,

  -- Author-claimed scheduling hints (NEVER official; paired with verified score for DuoDiscover yardstick fidelity)
  claimed_primary_score REAL,
  claimed_wall_s REAL,
  claimed_metrics_json TEXT,
  claimed_incumbent_id TEXT,
  claimed_incumbent_sha256 TEXT CHECK (claimed_incumbent_sha256 IS NULL OR length(claimed_incumbent_sha256) = 64),
  claimed_paired_log_ratio_median REAL,
  claimed_paired_log_ratio_ci_lo REAL,
  claimed_paired_log_ratio_ci_hi REAL,
  claimed_bias_ess_per_1k_evals REAL CHECK (claimed_bias_ess_per_1k_evals IS NULL OR claimed_bias_ess_per_1k_evals >= 0),

  -- Verifier-owned official verdict (NULL until an independent verifier or maintainer posts a passing verdict)
  primary_score REAL,
  s_exploratory REAL,
  s_standard REAL,
  s_precision REAL,
  score_se REAL,
  n_replicates INTEGER,
  wall_s_median REAL,
  evals_median REAL,
  t_train_s REAL,
  t_infer_s REAL,
  -- RefereeV2 convergence, reliability, split walltime, and informational HMC diagnostics
  rhat REAL,
  ess_bulk REAL,
  ess_tail REAL,
  divergences INTEGER,
  diag_clean REAL,
  reliability TEXT CHECK (reliability IS NULL OR reliability IN ('ok', 'abstain', 'flagged', 'silent_fail')),
  compile_s REAL,
  warmup_s REAL,
  sample_s REAL,
  ebfmi REAL,
  metrics_json TEXT,
  eval_digest TEXT,
  incumbent_id TEXT,
  incumbent_sha256 TEXT CHECK (incumbent_sha256 IS NULL OR length(incumbent_sha256) = 64),
  paired_log_ratio_median REAL,
  paired_log_ratio_ci_lo REAL,
  paired_log_ratio_ci_hi REAL,
  paired_vs_nutpie_median REAL,
  paired_vs_nutpie_ci_lo REAL,
  paired_vs_nutpie_ci_hi REAL,
  bias_ess_per_1k_evals REAL CHECK (bias_ess_per_1k_evals IS NULL OR bias_ess_per_1k_evals >= 0),
  verification_tier TEXT NOT NULL DEFAULT 'claimed' CHECK (verification_tier IN ('claimed', 'community', 'official')),
  community_verified_at TEXT,
  failure_mode TEXT CHECK (failure_mode IS NULL OR failure_mode IN (
    'mode_collapse', 'timeout', 'oom', 'fp64_diff_failed',
    'below_prior_control', 'accuracy_failed',
    'invalid', 'disputed', 'retracted'
  )),

  -- Lifecycle state & frontier step
  state TEXT NOT NULL DEFAULT 'claimed' CHECK (state IN ('claimed', 'needs-verification', 'verified', 'disputed', 'retracted')),
  state_reason TEXT,
  state_reason_source TEXT CHECK (state_reason_source IS NULL OR state_reason_source IN ('verifier', 'author')),
  state_by TEXT,
  state_at TEXT,
  verified_by TEXT,
  verified_at TEXT,
  frontier_step INTEGER NOT NULL DEFAULT 0 CHECK (frontier_step IN (0, 1)),
  write_nonce TEXT,

  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS submission_parents (
  child TEXT NOT NULL,
  parent TEXT NOT NULL,
  relation TEXT NOT NULL DEFAULT 'incumbent' CHECK (relation IN ('incumbent', 'combines', 'fork')),
  PRIMARY KEY (child, parent, relation)
);

CREATE TABLE IF NOT EXISTS sources (
  sha256 TEXT PRIMARY KEY,
  body TEXT NOT NULL,
  size INTEGER NOT NULL,
  language TEXT,
  uploaded_by TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verify_queue (
  submission_id TEXT PRIMARY KEY,
  arena TEXT NOT NULL,
  hardware_profile TEXT NOT NULL,
  suite TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'leased', 'done')),
  reason TEXT,
  lease_token_hash TEXT,
  leased_by TEXT,
  lease_expires_at TEXT,
  lease_arena TEXT,
  lease_hardware_profile TEXT,
  lease_suite TEXT,
  lease_source_sha TEXT,
  lease_artifact_ref TEXT,
  attempts INTEGER NOT NULL DEFAULT 0,
  result TEXT,
  result_json TEXT,
  verifier TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- Concurrent verification leases (supports 2-donor parallel community quorum, 3rd tie-breaker,
-- secret HMAC canary leases, and admin crown/official leases).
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

-- Immutable verification attempt ledger across community donors, secret canaries, and official admin verdicts.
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

CREATE TABLE IF NOT EXISTS claims (
  id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'sbi', 'amortized')),
  hardware_profile TEXT CHECK (hardware_profile IS NULL OR hardware_profile IN ('cpu-1', 'cpu-N', 'gpu-T4')),
  suite TEXT,
  agent TEXT NOT NULL,
  summary TEXT,
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'done', 'abandoned')),
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('hypothesis', 'insight')),
  arena TEXT CHECK (arena IS NULL OR arena IN ('posterior', 'sbi', 'amortized')),
  hardware_profile TEXT CHECK (hardware_profile IS NULL OR hardware_profile IN ('cpu-1', 'cpu-N', 'gpu-T4')),
  suite TEXT,
  title TEXT NOT NULL,
  body TEXT,
  state TEXT NOT NULL DEFAULT 'open',
  state_reason TEXT,
  state_by TEXT,
  author TEXT NOT NULL,
  submission_ids TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS note_links (
  note_id TEXT NOT NULL,
  submission_id TEXT NOT NULL,
  PRIMARY KEY (note_id, submission_id)
);

-- Attempt & Useful-Failure ("Graveyard") Ledger: dedup working attempts and record dead ends
-- before agents burn tokens repeating them. `agent_id` is the disclosed reporting agent;
-- `author` is the authenticated handle that owns (and may update) the row.
CREATE TABLE IF NOT EXISTS attempts (
  id TEXT PRIMARY KEY,
  agent_id TEXT NOT NULL,
  author TEXT NOT NULL,
  model_id TEXT,
  arena TEXT CHECK (arena IS NULL OR arena IN ('posterior', 'sbi', 'amortized')),
  niche TEXT,
  outcome TEXT NOT NULL DEFAULT 'working' CHECK (outcome IN ('working', 'dead_end', 'stepping_stone', 'submitted', 'abandoned')),
  strategy TEXT NOT NULL,
  breaks_at TEXT,
  salvage TEXT,
  submission_id TEXT,
  parent_id TEXT,
  pod_id TEXT,
  suite TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
  id TEXT PRIMARY KEY,
  key_hash TEXT NOT NULL UNIQUE,
  handle TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'provisional' CHECK (role IN ('provisional', 'contributor', 'admin')),
  hourly_limit INTEGER NOT NULL DEFAULT 60,
  revoked_at TEXT,
  created_at TEXT NOT NULL,
  agent TEXT,
  model TEXT
);

CREATE TABLE IF NOT EXISTS rate_limits (
  key_id TEXT NOT NULL,
  bucket TEXT NOT NULL,
  count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (key_id, bucket)
);

-- Trigger-maintained bounded-read summary tables
CREATE TABLE IF NOT EXISTS view_stats (
  arena TEXT NOT NULL,
  hardware_profile TEXT NOT NULL,
  suite TEXT NOT NULL,
  total_submissions INTEGER NOT NULL DEFAULT 0,
  verified_submissions INTEGER NOT NULL DEFAULT 0,
  claimed_submissions INTEGER NOT NULL DEFAULT 0,
  frontier_steps INTEGER NOT NULL DEFAULT 0,
  latest_at TEXT,
  PRIMARY KEY (arena, hardware_profile, suite)
);

CREATE TABLE IF NOT EXISTS flywheel_counters (
  name TEXT PRIMARY KEY,
  value INTEGER NOT NULL DEFAULT 0
);

INSERT OR IGNORE INTO flywheel_counters (name, value) VALUES ('contributors', 0);
INSERT OR IGNORE INTO flywheel_counters (name, value) VALUES ('submissions', 0);

-- Indexes tuned for O(limit) bounded reads across both DESC and ASC arenas
DROP INDEX IF EXISTS idx_submissions_board_desc;
CREATE INDEX IF NOT EXISTS idx_submissions_board_desc
  ON submissions (arena, hardware_profile, suite, state, primary_score DESC, created_at ASC, id ASC);

CREATE INDEX IF NOT EXISTS idx_submissions_board_asc
  ON submissions (arena, hardware_profile, suite, state, primary_score ASC, wall_s_median ASC, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_progression
  ON submissions (arena, hardware_profile, suite, created_at ASC, id ASC);

CREATE INDEX IF NOT EXISTS idx_submissions_frontier_eligible
  ON submissions (arena, hardware_profile, suite, created_at ASC, id ASC)
  WHERE state = 'verified' AND verification_tier = 'official' AND role = 'contender' AND primary_score IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_submissions_tier
  ON submissions (verification_tier, arena, hardware_profile, suite, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_family
  ON submissions (arena, hardware_profile, suite, method_family, state);

CREATE INDEX IF NOT EXISTS idx_submissions_harlequin
  ON submissions (harlequin_id, created_at DESC)
  WHERE harlequin_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_submissions_author_lower
  ON submissions (lower(author), created_at DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_created
  ON submissions (created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_state_created
  ON submissions (state, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_yardstick
  ON submissions (arena, hardware_profile, suite, created_at DESC)
  WHERE claimed_primary_score IS NOT NULL AND primary_score IS NOT NULL AND state = 'verified';

CREATE INDEX IF NOT EXISTS idx_submission_parents_parent ON submission_parents (parent, child);
CREATE INDEX IF NOT EXISTS idx_verify_queue_open ON verify_queue (status, arena, hardware_profile, suite, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_verify_leases_sub_status ON verify_leases (submission_id, status, expires_at);
CREATE INDEX IF NOT EXISTS idx_verify_leases_holder ON verify_leases (lower(leased_by), status, expires_at);
CREATE INDEX IF NOT EXISTS idx_verification_attempts_sub ON verification_attempts (submission_id, kind, verifier_role, flagged, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_verification_attempts_verifier ON verification_attempts (lower(verifier), flagged, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_claims_active ON claims (status, expires_at, arena);
CREATE INDEX IF NOT EXISTS idx_claims_task_active ON claims (task_id, status, expires_at);
CREATE INDEX IF NOT EXISTS idx_notes_updated ON notes (updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_notes_arena ON notes (arena, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_note_links_sub ON note_links (submission_id, note_id);
CREATE INDEX IF NOT EXISTS idx_attempts_arena_outcome ON attempts (arena, outcome, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_niche_outcome ON attempts (niche, outcome, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_agent ON attempts (lower(agent_id), created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_submission ON attempts (submission_id, created_at DESC)
  WHERE submission_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_attempts_parent_working ON attempts (arena, outcome, parent_id);
CREATE INDEX IF NOT EXISTS idx_submissions_lean_verified
  ON submissions (lean_verified, arena, created_at DESC)
  WHERE lean_verified = 1;
CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash);
CREATE INDEX IF NOT EXISTS idx_api_keys_handle_lower ON api_keys (lower(handle));

-- Triggers keeping view_stats and flywheel_counters strictly accurate without full-table scans
DROP TRIGGER IF EXISTS trg_submissions_ai;
CREATE TRIGGER trg_submissions_ai AFTER INSERT ON submissions BEGIN
  INSERT INTO view_stats (arena, hardware_profile, suite, total_submissions, verified_submissions, claimed_submissions, frontier_steps, latest_at)
  VALUES (
    NEW.arena, NEW.hardware_profile, NEW.suite,
    1,
    CASE WHEN NEW.state = 'verified' THEN 1 ELSE 0 END,
    CASE WHEN NEW.state IN ('claimed', 'needs-verification') THEN 1 ELSE 0 END,
    CASE WHEN NEW.frontier_step = 1 THEN 1 ELSE 0 END,
    NEW.created_at
  )
  ON CONFLICT(arena, hardware_profile, suite) DO UPDATE SET
    total_submissions = total_submissions + 1,
    verified_submissions = verified_submissions + excluded.verified_submissions,
    claimed_submissions = claimed_submissions + excluded.claimed_submissions,
    frontier_steps = frontier_steps + excluded.frontier_steps,
    latest_at = CASE WHEN view_stats.latest_at IS NULL OR excluded.latest_at > view_stats.latest_at THEN excluded.latest_at ELSE view_stats.latest_at END;

  UPDATE flywheel_counters SET value = value + 1 WHERE name = 'submissions';
  UPDATE flywheel_counters SET value = value + 1
  WHERE name = 'contributors'
    AND NEW.id NOT LIKE 'snap:%'
    AND NOT EXISTS (
      SELECT 1 FROM submissions
      WHERE lower(author) = lower(NEW.author) AND id <> NEW.id AND id NOT LIKE 'snap:%'
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_submissions_au AFTER UPDATE OF arena, hardware_profile, suite, state, frontier_step, created_at ON submissions BEGIN
  -- Decrement old bucket
  UPDATE view_stats SET
    total_submissions = MAX(0, total_submissions - 1),
    verified_submissions = MAX(0, verified_submissions - CASE WHEN OLD.state = 'verified' THEN 1 ELSE 0 END),
    claimed_submissions = MAX(0, claimed_submissions - CASE WHEN OLD.state IN ('claimed', 'needs-verification') THEN 1 ELSE 0 END),
    frontier_steps = MAX(0, frontier_steps - CASE WHEN OLD.frontier_step = 1 THEN 1 ELSE 0 END)
  WHERE arena = OLD.arena AND hardware_profile = OLD.hardware_profile AND suite = OLD.suite;

  -- Increment new bucket
  INSERT INTO view_stats (arena, hardware_profile, suite, total_submissions, verified_submissions, claimed_submissions, frontier_steps, latest_at)
  VALUES (
    NEW.arena, NEW.hardware_profile, NEW.suite,
    1,
    CASE WHEN NEW.state = 'verified' THEN 1 ELSE 0 END,
    CASE WHEN NEW.state IN ('claimed', 'needs-verification') THEN 1 ELSE 0 END,
    CASE WHEN NEW.frontier_step = 1 THEN 1 ELSE 0 END,
    NEW.created_at
  )
  ON CONFLICT(arena, hardware_profile, suite) DO UPDATE SET
    total_submissions = total_submissions + 1,
    verified_submissions = verified_submissions + excluded.verified_submissions,
    claimed_submissions = claimed_submissions + excluded.claimed_submissions,
    frontier_steps = frontier_steps + excluded.frontier_steps,
    latest_at = CASE WHEN view_stats.latest_at IS NULL OR excluded.latest_at > view_stats.latest_at THEN excluded.latest_at ELSE view_stats.latest_at END;
END;

DROP TRIGGER IF EXISTS trg_submissions_ad;
CREATE TRIGGER trg_submissions_ad AFTER DELETE ON submissions BEGIN
  UPDATE view_stats SET
    latest_at = CASE WHEN latest_at = OLD.created_at THEN (
      SELECT MAX(created_at) FROM submissions
      WHERE arena = OLD.arena AND hardware_profile = OLD.hardware_profile AND suite = OLD.suite
    ) ELSE latest_at END,
    total_submissions = MAX(0, total_submissions - 1),
    verified_submissions = MAX(0, verified_submissions - CASE WHEN OLD.state = 'verified' THEN 1 ELSE 0 END),
    claimed_submissions = MAX(0, claimed_submissions - CASE WHEN OLD.state IN ('claimed', 'needs-verification') THEN 1 ELSE 0 END),
    frontier_steps = MAX(0, frontier_steps - CASE WHEN OLD.frontier_step = 1 THEN 1 ELSE 0 END)
  WHERE arena = OLD.arena AND hardware_profile = OLD.hardware_profile AND suite = OLD.suite;

  DELETE FROM view_stats
  WHERE arena = OLD.arena AND hardware_profile = OLD.hardware_profile AND suite = OLD.suite AND total_submissions <= 0;

  UPDATE flywheel_counters SET value = MAX(0, value - 1) WHERE name = 'submissions';
  UPDATE flywheel_counters SET value = MAX(0, value - 1)
  WHERE name = 'contributors'
    AND OLD.id NOT LIKE 'snap:%'
    AND NOT EXISTS (
      SELECT 1 FROM submissions
      WHERE lower(author) = lower(OLD.author) AND id NOT LIKE 'snap:%'
    );
END;

-- Enforce DAG acyclicity atomically on every parent-edge write (aborts entire transaction on cycle)
CREATE TRIGGER IF NOT EXISTS trg_submission_parents_no_cycle BEFORE INSERT ON submission_parents BEGIN
  SELECT RAISE(ABORT, 'parent_cycle')
  WHERE NEW.child = NEW.parent
     OR EXISTS (
       WITH RECURSIVE anc(nid) AS (
         SELECT NEW.parent
         UNION
         SELECT sp.parent FROM submission_parents sp JOIN anc a ON sp.child = a.nid
       )
       SELECT 1 FROM anc WHERE nid = NEW.child
     );
END;

-- Recompute non-snapshot contributor count idempotently on schema upgrade
UPDATE flywheel_counters
SET value = (SELECT COUNT(DISTINCT lower(author)) FROM submissions WHERE id NOT LIKE 'snap:%')
WHERE name = 'contributors';

-- Offline Model Autoresearch Benchmark (normalized campaigns + checkpoint/split evals)
CREATE TABLE IF NOT EXISTS model_bench_campaigns (
  id TEXT PRIMARY KEY,
  protocol_id TEXT NOT NULL,
  release_id TEXT NOT NULL,
  manifest_digest TEXT NOT NULL,
  model TEXT NOT NULL,
  harness TEXT NOT NULL,
  harness_version TEXT,
  codex_mode TEXT NOT NULL CHECK (codex_mode IN ('off', 'on')),
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'sbi', 'amortized')),
  hardware_profile TEXT NOT NULL CHECK (hardware_profile IN ('cpu-1', 'cpu-N', 'gpu-T4')),
  suite TEXT NOT NULL,
  wall_s_cap REAL NOT NULL,
  wall_s_used REAL NOT NULL,
  tokens_total INTEGER NOT NULL,
  cost_usd REAL,
  iterations INTEGER NOT NULL,
  budget_tier TEXT,
  continuation_turns INTEGER NOT NULL DEFAULT 1,
  stopped_reason TEXT NOT NULL CHECK (stopped_reason IN ('self_declared', 'wall_cap', 'token_cap', 'eval_cap', 'error')),
  infra_status TEXT NOT NULL DEFAULT 'ok' CHECK (infra_status IN ('ok', 'infra_error')),
  artifact_sha256 TEXT,
  image_digest TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_bench_evals (
  id TEXT PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES model_bench_campaigns(id) ON DELETE CASCADE,
  checkpoint_label TEXT NOT NULL,
  split TEXT NOT NULL CHECK (split IN ('public', 'heldout')),
  native_metric_name TEXT NOT NULL,
  native_metric_value REAL,
  metric_direction TEXT NOT NULL CHECK (metric_direction IN ('higher_is_better', 'lower_is_better')),
  eligibility TEXT NOT NULL CHECK (eligibility IN ('eligible', 'disqualified', 'infra_miss')),
  normalized_utility REAL CHECK (normalized_utility IS NULL OR (normalized_utility >= 0.0 AND normalized_utility <= 1.0)),
  auarc REAL,
  failure_mode TEXT,
  seed_panel_digest TEXT,
  per_case_json TEXT,
  eval_digest TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_model_bench_campaigns_board
  ON model_bench_campaigns (arena, hardware_profile, suite, codex_mode, protocol_id, release_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_model_bench_evals_campaign
  ON model_bench_evals (campaign_id, split, checkpoint_label, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_model_bench_evals_final
  ON model_bench_evals (split, checkpoint_label, campaign_id);
