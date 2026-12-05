-- Migration 0012: extend v3_runs.arena and v3_runs.output_contract for Slice 6 (optimum, pde).
-- Preserves all existing rows and recreates all indexes cleanly.

CREATE TABLE v3_runs_new (
  id TEXT PRIMARY KEY,
  arena TEXT NOT NULL CHECK (arena IN ('posterior', 'evidence', 'repeated', 'audit', 'optimum', 'pde')),
  output_contract TEXT NOT NULL CHECK (output_contract IN ('distribution', 'queries', 'evidence', 'audit', 'optimum', 'pde_solution')),
  access_contract TEXT NOT NULL CHECK (access_contract IN ('blackbox', 'whitebox', 'simulator', 'multifidelity')),
  workload TEXT NOT NULL,
  hardware_profile TEXT NOT NULL CHECK (hardware_profile IN ('cpu-1', 'cpu-N', 'gpu-T4')),
  suite TEXT NOT NULL,
  method TEXT NOT NULL,
  author TEXT NOT NULL,
  author_tier TEXT NOT NULL,
  agent_model TEXT,
  language TEXT,
  s_exploratory REAL,
  s_standard REAL,
  s_precision REAL,
  primary_score REAL NOT NULL,
  wall_s_median REAL,
  evals_median REAL,
  metrics_json TEXT,
  provenance TEXT NOT NULL DEFAULT 'claimed' CHECK (provenance IN ('claimed', 'verified')),
  verified_by TEXT,
  verified_at TEXT,
  release_id TEXT NOT NULL,
  created_at TEXT NOT NULL
);

INSERT INTO v3_runs_new SELECT * FROM v3_runs;
DROP TABLE v3_runs;
ALTER TABLE v3_runs_new RENAME TO v3_runs;

CREATE INDEX IF NOT EXISTS idx_v3_runs_board
  ON v3_runs (arena, hardware_profile, suite, provenance, primary_score DESC, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_v3_runs_view
  ON v3_runs (arena, hardware_profile, provenance, primary_score DESC);

CREATE INDEX IF NOT EXISTS idx_v3_runs_author
  ON v3_runs (author, created_at DESC);
