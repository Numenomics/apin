-- apin Flywheel v3 D1 SQLite schema (clean-slate first-principles design).
-- Unified Research DAG + 7 Universal Arenas + Verifier-Owned Scoring + Bounded Reads.

CREATE TABLE IF NOT EXISTS submissions (
  id TEXT PRIMARY KEY,
  -- Typed (Output, Access, Workload) task contract projected into 7 arenas x 3 unpooled hardware profiles
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'evidence', 'amortized', 'sbi', 'audit', 'optimum', 'pde')),
  output_contract TEXT NOT NULL CHECK (output_contract IN ('distribution', 'queries', 'evidence', 'audit', 'optimum', 'pde_solution')),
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
  run_id TEXT,

  -- Reproducibility: inline source blob and/or pinned external artifact URI
  source_sha TEXT,
  artifact_ref TEXT,
  code_sha TEXT,

  -- Author-claimed scheduling hints (NEVER official; paired with verified score for DuoDiscover yardstick fidelity)
  claimed_primary_score REAL,
  claimed_wall_s REAL,
  claimed_metrics_json TEXT,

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
  tpr_seen REAL,
  tpr_held_out REAL,
  fpr_ucb_95 REAL,
  cert_violations INTEGER,
  metrics_json TEXT,
  eval_digest TEXT,
  failure_mode TEXT CHECK (failure_mode IS NULL OR failure_mode IN (
    'mode_collapse', 'timeout', 'oom', 'cert_violation', 'fp64_diff_failed',
    'fpr_exceeded', 'below_prior_control', 'boundary_failed', 'accuracy_failed',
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

CREATE TABLE IF NOT EXISTS claims (
  id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'evidence', 'amortized', 'sbi', 'audit', 'optimum', 'pde')),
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
  arena TEXT CHECK (arena IS NULL OR arena IN ('posterior', 'evidence', 'amortized', 'sbi', 'audit', 'optimum', 'pde')),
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
CREATE INDEX IF NOT EXISTS idx_submissions_board_desc
  ON submissions (arena, hardware_profile, suite, state, primary_score DESC, s_precision DESC, s_exploratory DESC, wall_s_median ASC, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_board_asc
  ON submissions (arena, hardware_profile, suite, state, primary_score ASC, wall_s_median ASC, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_progression
  ON submissions (arena, hardware_profile, suite, created_at ASC, id ASC);

CREATE INDEX IF NOT EXISTS idx_submissions_frontier_eligible
  ON submissions (arena, hardware_profile, suite, created_at ASC, id ASC)
  WHERE state = 'verified' AND role = 'contender' AND primary_score IS NOT NULL;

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
CREATE INDEX IF NOT EXISTS idx_claims_active ON claims (status, expires_at, arena);
CREATE INDEX IF NOT EXISTS idx_claims_task_active ON claims (task_id, status, expires_at);
CREATE INDEX IF NOT EXISTS idx_notes_updated ON notes (updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_notes_arena ON notes (arena, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_note_links_sub ON note_links (submission_id, note_id);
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
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'evidence', 'amortized', 'sbi', 'audit', 'optimum', 'pde')),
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
