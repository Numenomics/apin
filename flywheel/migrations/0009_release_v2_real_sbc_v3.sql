-- 0009: release v2-real-sbc-v3. Calibrated quadrature 0.1-SD gate (R = 12 required reps: 6 low,
-- 6 high; 2 reported diagnostic reps; ALPHA_RIGHT = 0.025; unified required curve) and strict
-- paired-bootstrap CI promotion: a frontier step now requires verified_ci_low > 1.0 (2.5th
-- percentile of 10,000 stratified paired bootstrap draws) in addition to verified_speedup >= 1.2x
-- the bar, every required model passed, fresh-data SBC passed and, on C2, invariance passed.
--
-- Verdicts measured under v2-real-sbc-v1 or v2-real-sbc-v2 do not carry over: they ran a different
-- gate and lacked verified_ci_low, so after this migration no posterior lane has a frontier until
-- an independent verifier posts a passing verdict under v2-real-sbc-v3.
--
-- Following the bump rule of 0007/0008: this migration adds nodes.verified_ci_low, recreates
-- idx_nodes_eligible, the three nodes_steps_dirty triggers and lane_stats_release_ai with the new
-- constants (REAL_GATE in src/index.ts and autoresearch/real_gate.json) and ends with the BACKFILL
-- block under them. seed_from_apin.py copies this BACKFILL block.
--
-- Step-eligible (sqlStepEligible in src/index.ts, idx_nodes_eligible, the triggers and the
-- BACKFILL block below must spell it identically, or the INDEXED BY clauses fail):
--   lane IN ('O', 'C1', 'C2', 'C3') AND yardstick = 'v2-real-sbc-v3'
--   AND state NOT IN ('retracted', 'disputed') AND (verified = 1 OR state = 'replicated')
--   AND verified_speedup IS NOT NULL AND verified_speedup > 0
--   AND verified_ci_low IS NOT NULL AND verified_ci_low > 1.0
--   AND real_gate = 'v2-real-sbc-v3' AND real_stan_total = 5 AND real_stan_passed = 5
--   AND eval_digest IS NOT NULL AND panel_version IS NOT NULL
--   AND real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND sbc_passed = 1 AND (lane <> 'C2' OR invariance_passed = 1)
--
-- Apply it and deploy the Worker together.

ALTER TABLE nodes ADD COLUMN verified_ci_low REAL;

DROP TRIGGER IF EXISTS nodes_steps_dirty_ai;
DROP TRIGGER IF EXISTS nodes_steps_dirty_au;
DROP TRIGGER IF EXISTS nodes_steps_dirty_ad;
DROP TRIGGER IF EXISTS lane_stats_release_ai;
DROP INDEX IF EXISTS idx_nodes_eligible;

-- The step walk and the latest step before a trial. The condition must match sqlStepEligible()
-- in src/index.ts, or the INDEXED BY clauses there fail.
CREATE INDEX IF NOT EXISTS idx_nodes_eligible ON nodes (lane, created_at, id)
  WHERE (lane IN ('O', 'C1', 'C2', 'C3') AND yardstick = 'v2-real-sbc-v3'
    AND state NOT IN ('retracted', 'disputed') AND (verified = 1 OR state = 'replicated')
    AND verified_speedup IS NOT NULL AND verified_speedup > 0
    AND verified_ci_low IS NOT NULL AND verified_ci_low > 1.0
    AND real_gate = 'v2-real-sbc-v3' AND real_stan_total = 5 AND real_stan_passed = 5
    AND eval_digest IS NOT NULL AND panel_version IS NOT NULL
    AND real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND sbc_passed = 1 AND (lane <> 'C2' OR invariance_passed = 1));

-- The release-owned yardstick of the posterior-frontier lanes.
CREATE TRIGGER IF NOT EXISTS lane_stats_release_ai AFTER INSERT ON lane_stats
WHEN new.lane IN ('O', 'C1', 'C2', 'C3')
BEGIN
  UPDATE lane_stats SET yardstick = 'v2-real-sbc-v3' WHERE lane = new.lane AND yardstick IS NOT 'v2-real-sbc-v3';
END;

-- lane_stats.steps_dirty (see 0007).

CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_ai AFTER INSERT ON nodes
WHEN (new.lane IN ('O', 'C1', 'C2', 'C3') AND new.yardstick = 'v2-real-sbc-v3'
    AND new.state NOT IN ('retracted', 'disputed') AND (new.verified = 1 OR new.state = 'replicated')
    AND new.verified_speedup IS NOT NULL AND new.verified_speedup > 0
    AND new.verified_ci_low IS NOT NULL AND new.verified_ci_low > 1.0
    AND new.real_gate = 'v2-real-sbc-v3' AND new.real_stan_total = 5 AND new.real_stan_passed = 5
    AND new.eval_digest IS NOT NULL AND new.panel_version IS NOT NULL
    AND new.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND new.sbc_passed = 1 AND (new.lane <> 'C2' OR new.invariance_passed = 1))
  AND EXISTS (SELECT 1 FROM nodes AS a WHERE a.lane = new.lane AND a.frontier_step = 1
    AND (a.created_at, a.id) > (new.created_at, new.id))
BEGIN
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane = new.lane AND steps_dirty = 0;
END;

CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_au
AFTER UPDATE OF lane, yardstick, state, verified, created_at, verified_speedup, verified_ci_low, real_gate,
  real_stan_total, real_stan_passed, sbc_passed, invariance_passed, eval_digest, panel_version,
  real_models_passed ON nodes
WHEN (old.frontier_step = 1
    OR (new.lane IN ('O', 'C1', 'C2', 'C3') AND new.yardstick = 'v2-real-sbc-v3'
      AND new.state NOT IN ('retracted', 'disputed') AND (new.verified = 1 OR new.state = 'replicated')
      AND new.verified_speedup IS NOT NULL AND new.verified_speedup > 0
      AND new.verified_ci_low IS NOT NULL AND new.verified_ci_low > 1.0
      AND new.real_gate = 'v2-real-sbc-v3' AND new.real_stan_total = 5 AND new.real_stan_passed = 5
      AND new.eval_digest IS NOT NULL AND new.panel_version IS NOT NULL
    AND new.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND new.sbc_passed = 1 AND (new.lane <> 'C2' OR new.invariance_passed = 1)))
  AND NOT coalesce(
    (old.lane IN ('O', 'C1', 'C2', 'C3') AND old.yardstick = 'v2-real-sbc-v3'
      AND old.state NOT IN ('retracted', 'disputed') AND (old.verified = 1 OR old.state = 'replicated')
      AND old.verified_speedup IS NOT NULL AND old.verified_speedup > 0
      AND old.verified_ci_low IS NOT NULL AND old.verified_ci_low > 1.0
      AND old.real_gate = 'v2-real-sbc-v3' AND old.real_stan_total = 5 AND old.real_stan_passed = 5
      AND old.eval_digest IS NOT NULL AND old.panel_version IS NOT NULL
    AND old.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND old.sbc_passed = 1 AND (old.lane <> 'C2' OR old.invariance_passed = 1))
    AND (new.lane IN ('O', 'C1', 'C2', 'C3') AND new.yardstick = 'v2-real-sbc-v3'
      AND new.state NOT IN ('retracted', 'disputed') AND (new.verified = 1 OR new.state = 'replicated')
      AND new.verified_speedup IS NOT NULL AND new.verified_speedup > 0
      AND new.verified_ci_low IS NOT NULL AND new.verified_ci_low > 1.0
      AND new.real_gate = 'v2-real-sbc-v3' AND new.real_stan_total = 5 AND new.real_stan_passed = 5
      AND new.eval_digest IS NOT NULL AND new.panel_version IS NOT NULL
    AND new.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND new.sbc_passed = 1 AND (new.lane <> 'C2' OR new.invariance_passed = 1))
    AND old.lane IS new.lane AND old.created_at IS new.created_at AND old.verified_speedup IS new.verified_speedup, 0)
BEGIN
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane IN (old.lane, new.lane) AND steps_dirty = 0;
END;

CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_ad AFTER DELETE ON nodes
WHEN old.frontier_step = 1
BEGIN
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane = old.lane AND steps_dirty = 0;
END;

-- BACKFILL BEGIN
INSERT INTO lane_stats (lane) SELECT DISTINCT lane FROM nodes WHERE lane NOT IN (SELECT lane FROM lane_stats);
INSERT INTO lane_stats (lane) SELECT v.lane FROM (
    SELECT 'O' AS lane UNION ALL SELECT 'C1' UNION ALL SELECT 'C2' UNION ALL SELECT 'C3'
  ) AS v WHERE NOT EXISTS (SELECT 1 FROM lane_stats AS l WHERE l.lane = v.lane);
UPDATE lane_stats SET steps_dirty = 1;
UPDATE lane_stats SET yardstick = r.yardstick,
  standard = (SELECT COUNT(*) FROM nodes AS g INDEXED BY idx_nodes_lane_graded WHERE g.lane = r.lane AND g.yardstick = r.yardstick)
FROM (SELECT d.lane, CASE WHEN d.lane IN ('O', 'C1', 'C2', 'C3') THEN 'v2-real-sbc-v3' END AS yardstick
      FROM lane_stats AS d INDEXED BY idx_lane_stats_dirty WHERE d.steps_dirty = 1) AS r
WHERE lane_stats.lane = r.lane AND lane_stats.yardstick IS NOT r.yardstick;
UPDATE nodes SET frontier_step = 1 - frontier_step WHERE id IN (
  WITH RECURSIVE walk(lane, created_at, id, bar) AS (
    SELECT lane, '', '', 1.0 FROM lane_stats INDEXED BY idx_lane_stats_dirty WHERE steps_dirty = 1
    UNION ALL
    SELECT n.lane, n.created_at, n.id, n.verified_speedup FROM walk AS w JOIN nodes AS n ON n.id = (
      SELECT p.id FROM nodes AS p INDEXED BY idx_nodes_eligible
      WHERE p.lane = w.lane AND (p.created_at, p.id) > (w.created_at, w.id)
        AND p.verified_speedup >= w.bar * 1.199999999999
        AND (p.lane IN ('O', 'C1', 'C2', 'C3') AND p.yardstick = 'v2-real-sbc-v3'
          AND p.state NOT IN ('retracted', 'disputed') AND (p.verified = 1 OR p.state = 'replicated')
          AND p.verified_speedup IS NOT NULL AND p.verified_speedup > 0
          AND p.verified_ci_low IS NOT NULL AND p.verified_ci_low > 1.0
          AND p.real_gate = 'v2-real-sbc-v3' AND p.real_stan_total = 5 AND p.real_stan_passed = 5
          AND p.eval_digest IS NOT NULL AND p.panel_version IS NOT NULL
    AND p.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr","low_dim_gauss_mix"]' AND p.sbc_passed = 1 AND (p.lane <> 'C2' OR p.invariance_passed = 1))
      ORDER BY p.created_at, p.id LIMIT 1)
  )
  SELECT n.id FROM walk AS w JOIN nodes AS n ON n.id = w.id WHERE n.frontier_step = 0
  UNION ALL
  SELECT n.id FROM lane_stats AS d INDEXED BY idx_lane_stats_dirty CROSS JOIN nodes AS n INDEXED BY idx_nodes_steps
  WHERE d.steps_dirty = 1 AND n.lane = d.lane AND n.frontier_step = 1 AND n.id NOT IN (SELECT id FROM walk));
UPDATE lane_stats SET steps_dirty = 0 WHERE steps_dirty = 1;
UPDATE lane_stats SET
  standard = (SELECT COUNT(*) FROM nodes n INDEXED BY idx_nodes_lane_graded WHERE n.lane = lane_stats.lane AND n.yardstick = lane_stats.yardstick),
  steps = (SELECT COUNT(*) FROM nodes n INDEXED BY idx_nodes_steps WHERE n.lane = lane_stats.lane AND n.frontier_step = 1);
-- BACKFILL END
