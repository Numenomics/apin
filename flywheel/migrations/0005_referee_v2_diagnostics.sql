-- Migration 0005: Persist RefereeV2 diagnostics, reliability gate, split walltime, and informational E-BFMI.
ALTER TABLE submissions ADD COLUMN rhat REAL;
ALTER TABLE submissions ADD COLUMN ess_bulk REAL;
ALTER TABLE submissions ADD COLUMN ess_tail REAL;
ALTER TABLE submissions ADD COLUMN divergences INTEGER;
ALTER TABLE submissions ADD COLUMN diag_clean REAL;
ALTER TABLE submissions ADD COLUMN reliability TEXT CHECK (reliability IS NULL OR reliability IN ('ok', 'abstain', 'flagged', 'silent_fail'));
ALTER TABLE submissions ADD COLUMN compile_s REAL;
ALTER TABLE submissions ADD COLUMN warmup_s REAL;
ALTER TABLE submissions ADD COLUMN sample_s REAL;
ALTER TABLE submissions ADD COLUMN ebfmi REAL;
