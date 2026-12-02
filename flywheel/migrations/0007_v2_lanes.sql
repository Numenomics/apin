-- 0007: the v2 lanes and verifier-owned scoring. A clean slate: the v1 lanes (A0-A4, S2, S3)
-- are retired and lose every frontier step, and the posterior frontier is rebuilt from the
-- verdicts that independent verifiers post. Nothing from a v1 score carries over.
--
--   * Lanes. The posterior-frontier lanes are O, C1, C2 and C3 (REAL_GATE.algoLanes in
--     src/index.ts). Lane S (engine and rewind work) takes trials but has other units and
--     acceptance rules, so it is never on the posterior frontier. Retired lanes keep their rows
--     as history, are never step-eligible and are never leased by POST /api/verify/claim.
--   * Release-owned yardstick. Every posterior-frontier lane has one active yardstick, set by the
--     release, not derived from the trials: 'v2-real-sbc-v1' (REAL_GATE.yardstick). The
--     migration seeds it in lane_stats.yardstick, and a trigger puts it back whenever a lane_stats
--     row of such a lane is created again (0003 deletes a lane's row with its last run). The queue
--     and the step rule name the constant, not lane_stats, so the very first source-bearing trial
--     of a lane, with no claimed speed-up and no verdict, is leasable at once. (v1 derived the
--     yardstick from yardstick-eligible trials, and a trial needed the verifier to become one: a
--     fresh lane could deadlock with lane_stats.yardstick NULL.)
--   * nodes.claimed_speedup: the author's own speed-up. A scheduling hint for the verification
--     queue (highest first), never a score: it moves no frontier and sets no bar.
--   * The verdict, written only by the lease holder's POST /api/verify/:id/result or a maintainer
--     (POST /api/admin/nodes/:id/verify, a maintainer's POST /api/nodes), never from an author's
--     payload: nodes.verified_speedup (the official score: efficiency over Stan NUTS at 1.0),
--     eval_digest (the verifier's v2 release fingerprint), panel_version (the panel it ran),
--     sbc_passed and invariance_passed (0, 1 or NULL), real_models_passed (a JSON list of the
--     required models that passed), and the real_gate / real_stan_* / real_gate_by columns of
--     0006. real_gate_by names the handle that posted the stored verdict, so a purge takes back
--     exactly the verdicts its handle posted. A new source, a lane change, a needs-replication
--     flag or a purge clears the verdict, in the same batch that settles the frontier.
--   * verify_queue.lease_source_sha / lease_lane / lease_yardstick: the subject a lease was taken
--     on. The result is written only while the trial still has that source, lane and yardstick,
--     in the same statement that checks the lease.
--   * nodes.speedup (0005) is dropped: v1 speed-ups were measured on the synthetic grader and
--     compare with nothing in v2. idx_nodes_reviewed_best (the v1 queue bar) is dropped: the v2
--     queue admits every source-bearing trial on the active yardstick, whatever it claims.
--
-- Step-eligible (sqlStepEligible in src/index.ts, idx_nodes_eligible, the triggers and the
-- BACKFILL block below must spell it identically, or the INDEXED BY clauses fail):
--   lane IN ('O', 'C1', 'C2', 'C3') AND yardstick = 'v2-real-sbc-v1'
--   AND state NOT IN ('retracted', 'disputed') AND (verified = 1 OR state = 'replicated')
--   AND verified_speedup IS NOT NULL AND verified_speedup > 0
--   AND real_gate = 'v2-real-sbc-v1' AND real_stan_total = 4 AND real_stan_passed = 4
--   AND eval_digest IS NOT NULL AND panel_version IS NOT NULL
--   AND real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND sbc_passed = 1 AND (lane <> 'C2' OR invariance_passed = 1)
-- An independent verifier's pass leaves the trial 'replicated' with verified = 0, and that
-- counts: only a maintainer sets verified = 1.
--
-- Step walk: a lane's step-eligible trials in (created_at, id) order, starting from a bar of 1.0
-- (Stan NUTS). A trial is a step when its verified_speedup is at least 1.199999999999 times the
-- bar (STEP_FACTOR in src/index.ts: 1.20 less a rounding allowance), and a step raises the bar to
-- its own verified_speedup. So the first step must beat NUTS by 20%, and every later step must
-- beat the latest step by 20%. The lane frontier is the latest step.
--
-- Like 0002 to 0006, the triggers avoid conflict clauses, and nodes must never be written with
-- INSERT OR REPLACE.
--
-- REBUILD (safe to re-run): run the BACKFILL block. It supersedes the BACKFILL blocks of 0005
-- and 0006. seed_from_apin.py copies it to the end of seed.sql and prints it with --backfill-sql.
--
-- To bump the release (gate id, yardstick, required models or lanes): change REAL_GATE in
-- src/index.ts and autoresearch/real_gate.json together, and add a migration that recreates
-- idx_nodes_eligible, the three nodes_steps_dirty triggers and lane_stats_release_ai with the new
-- constants and ends with this BACKFILL block under them. Apply it and deploy the Worker together.

ALTER TABLE nodes ADD COLUMN claimed_speedup REAL;
ALTER TABLE nodes ADD COLUMN verified_speedup REAL;
ALTER TABLE nodes ADD COLUMN eval_digest TEXT;
ALTER TABLE nodes ADD COLUMN panel_version TEXT;
ALTER TABLE nodes ADD COLUMN sbc_passed INTEGER;
ALTER TABLE nodes ADD COLUMN invariance_passed INTEGER;
ALTER TABLE nodes ADD COLUMN real_models_passed TEXT;

ALTER TABLE verify_queue ADD COLUMN lease_source_sha TEXT;
ALTER TABLE verify_queue ADD COLUMN lease_lane TEXT;
ALTER TABLE verify_queue ADD COLUMN lease_yardstick TEXT;

-- What 0005 and 0006 built on the v1 rules, then the v1 speed-up itself.
DROP TRIGGER IF EXISTS nodes_steps_dirty_ai;
DROP TRIGGER IF EXISTS nodes_steps_dirty_au;
DROP TRIGGER IF EXISTS nodes_steps_dirty_ad;
DROP INDEX IF EXISTS idx_nodes_eligible;
DROP INDEX IF EXISTS idx_nodes_reviewed_best;
ALTER TABLE nodes DROP COLUMN speedup;

-- The step walk and the latest step before a trial. The condition must match sqlStepEligible()
-- in src/index.ts, or the INDEXED BY clauses there fail.
CREATE INDEX IF NOT EXISTS idx_nodes_eligible ON nodes (lane, created_at, id)
  WHERE (lane IN ('O', 'C1', 'C2', 'C3') AND yardstick = 'v2-real-sbc-v1'
    AND state NOT IN ('retracted', 'disputed') AND (verified = 1 OR state = 'replicated')
    AND verified_speedup IS NOT NULL AND verified_speedup > 0
    AND real_gate = 'v2-real-sbc-v1' AND real_stan_total = 4 AND real_stan_passed = 4
    AND eval_digest IS NOT NULL AND panel_version IS NOT NULL
    AND real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND sbc_passed = 1 AND (lane <> 'C2' OR invariance_passed = 1));
-- The verification queue's order: claimed speed-up first (a hint), then age.
CREATE INDEX IF NOT EXISTS idx_verify_queue_pick ON verify_queue (status, lane, created_at, node_id);

-- The release-owned yardstick ------------------------------------------------------
-- Seeded for the posterior-frontier lanes, cleared for every other lane, and put back when a
-- lane_stats row of a posterior-frontier lane is created again.

INSERT INTO lane_stats (lane) SELECT v.lane FROM (
    SELECT 'O' AS lane UNION ALL SELECT 'C1' UNION ALL SELECT 'C2' UNION ALL SELECT 'C3'
  ) AS v WHERE NOT EXISTS (SELECT 1 FROM lane_stats AS l WHERE l.lane = v.lane);

CREATE TRIGGER IF NOT EXISTS lane_stats_release_ai AFTER INSERT ON lane_stats
WHEN new.lane IN ('O', 'C1', 'C2', 'C3')
BEGIN
  UPDATE lane_stats SET yardstick = 'v2-real-sbc-v1' WHERE lane = new.lane AND yardstick IS NOT 'v2-real-sbc-v1';
END;

-- A posterior lane keeps its lane_stats row (and so its release yardstick) when its last run
-- goes: 0003 deleted the row, and an empty posterior lane then read a NULL yardstick until its
-- next trial. Other lanes still drop their empty rows.
DROP TRIGGER IF EXISTS run_stats_lane_ad;
CREATE TRIGGER IF NOT EXISTS run_stats_lane_ad AFTER DELETE ON run_stats BEGIN
  UPDATE lane_stats SET
    runs = runs - 1,
    trials = trials - old.trials,
    kept = kept - old.kept,
    archived = archived - old.archived,
    stan = stan - old.stan,
    latest_at = (SELECT MAX(last_at) FROM run_stats WHERE lane = old.lane)
  WHERE lane = old.lane;
  DELETE FROM lane_stats WHERE lane = old.lane AND runs <= 0 AND lane NOT IN ('O', 'C1', 'C2', 'C3');
END;

-- Retired lanes lose their steps here too (the BACKFILL below would clear them anyway).
UPDATE nodes SET frontier_step = 0 WHERE frontier_step = 1 AND lane NOT IN ('O', 'C1', 'C2', 'C3');
-- Retired lanes are archived: their open queue items are closed, so nobody leases them.
UPDATE verify_queue SET status = 'done', result = coalesce(result, 'retired'), lease_token_hash = NULL,
  leased_by = NULL, lease_expires_at = NULL
  WHERE status <> 'done' AND lane NOT IN ('O', 'C1', 'C2', 'C3');

-- lane_stats.steps_dirty ------------------------------------------------------------
-- A trial that is not a step never changes the bar for a later trial, so a change can move
-- other flags only when the trial was a step or is step-eligible now. It cannot when the trial
-- stays step-eligible at the same position with the same verified_speedup. The yardstick is the
-- release's, so no trial can change it. A new trial can move other flags only when it is
-- step-eligible and a step follows it (a backdated maintainer insert). For the usual post, the
-- newest trial, the Worker sets its own flag in its batch (stepSelfStmt in src/index.ts). The
-- eligibility test must match sqlStepEligible() in src/index.ts.

CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_ai AFTER INSERT ON nodes
WHEN (new.lane IN ('O', 'C1', 'C2', 'C3') AND new.yardstick = 'v2-real-sbc-v1'
    AND new.state NOT IN ('retracted', 'disputed') AND (new.verified = 1 OR new.state = 'replicated')
    AND new.verified_speedup IS NOT NULL AND new.verified_speedup > 0
    AND new.real_gate = 'v2-real-sbc-v1' AND new.real_stan_total = 4 AND new.real_stan_passed = 4
    AND new.eval_digest IS NOT NULL AND new.panel_version IS NOT NULL
    AND new.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND new.sbc_passed = 1 AND (new.lane <> 'C2' OR new.invariance_passed = 1))
  AND EXISTS (SELECT 1 FROM nodes AS a WHERE a.lane = new.lane AND a.frontier_step = 1
    AND (a.created_at, a.id) > (new.created_at, new.id))
BEGIN
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane = new.lane AND steps_dirty = 0;
END;

CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_au
AFTER UPDATE OF lane, yardstick, state, verified, created_at, verified_speedup, real_gate,
  real_stan_total, real_stan_passed, sbc_passed, invariance_passed, eval_digest, panel_version,
  real_models_passed ON nodes
WHEN (old.frontier_step = 1
    OR (new.lane IN ('O', 'C1', 'C2', 'C3') AND new.yardstick = 'v2-real-sbc-v1'
      AND new.state NOT IN ('retracted', 'disputed') AND (new.verified = 1 OR new.state = 'replicated')
      AND new.verified_speedup IS NOT NULL AND new.verified_speedup > 0
      AND new.real_gate = 'v2-real-sbc-v1' AND new.real_stan_total = 4 AND new.real_stan_passed = 4
      AND new.eval_digest IS NOT NULL AND new.panel_version IS NOT NULL
    AND new.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND new.sbc_passed = 1 AND (new.lane <> 'C2' OR new.invariance_passed = 1)))
  AND NOT coalesce(
    (old.lane IN ('O', 'C1', 'C2', 'C3') AND old.yardstick = 'v2-real-sbc-v1'
      AND old.state NOT IN ('retracted', 'disputed') AND (old.verified = 1 OR old.state = 'replicated')
      AND old.verified_speedup IS NOT NULL AND old.verified_speedup > 0
      AND old.real_gate = 'v2-real-sbc-v1' AND old.real_stan_total = 4 AND old.real_stan_passed = 4
      AND old.eval_digest IS NOT NULL AND old.panel_version IS NOT NULL
    AND old.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND old.sbc_passed = 1 AND (old.lane <> 'C2' OR old.invariance_passed = 1))
    AND (new.lane IN ('O', 'C1', 'C2', 'C3') AND new.yardstick = 'v2-real-sbc-v1'
      AND new.state NOT IN ('retracted', 'disputed') AND (new.verified = 1 OR new.state = 'replicated')
      AND new.verified_speedup IS NOT NULL AND new.verified_speedup > 0
      AND new.real_gate = 'v2-real-sbc-v1' AND new.real_stan_total = 4 AND new.real_stan_passed = 4
      AND new.eval_digest IS NOT NULL AND new.panel_version IS NOT NULL
    AND new.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND new.sbc_passed = 1 AND (new.lane <> 'C2' OR new.invariance_passed = 1))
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
-- Every lane is dirty (the posterior-frontier lanes have a row even before their first trial),
-- then the Worker's recompute runs: the two statements after the dirty mark equal
-- SQL_SETTLE_YARDSTICK and SQL_SETTLE_STEPS in src/index.ts.
--
-- The first sets each dirty lane's yardstick to the release's ('v2-real-sbc-v1' on O, C1, C2 and
-- C3, NULL elsewhere) where it differs, and counts the lane's graded trials on it again.
--
-- The second walks each dirty lane's step-eligible trials from step to step: from the latest step
-- found (at first, nothing, with a bar of 1.0: Stan NUTS), the next step is the first
-- step-eligible trial after it whose verified_speedup is at least 1.199999999999 times the bar
-- (STEP_FACTOR in src/index.ts). Each search seeks idx_nodes_eligible once and reads on to the
-- next step, so the walk reads each step-eligible trial about once. Then it toggles each flag
-- that differs: a walked trial that is not marked, and a marked trial the walk skipped (any
-- retired lane's, any lane S's).
INSERT INTO lane_stats (lane) SELECT DISTINCT lane FROM nodes WHERE lane NOT IN (SELECT lane FROM lane_stats);
INSERT INTO lane_stats (lane) SELECT v.lane FROM (
    SELECT 'O' AS lane UNION ALL SELECT 'C1' UNION ALL SELECT 'C2' UNION ALL SELECT 'C3'
  ) AS v WHERE NOT EXISTS (SELECT 1 FROM lane_stats AS l WHERE l.lane = v.lane);
UPDATE lane_stats SET steps_dirty = 1;
UPDATE lane_stats SET yardstick = r.yardstick,
  standard = (SELECT COUNT(*) FROM nodes AS g INDEXED BY idx_nodes_lane_graded WHERE g.lane = r.lane AND g.yardstick = r.yardstick)
FROM (SELECT d.lane, CASE WHEN d.lane IN ('O', 'C1', 'C2', 'C3') THEN 'v2-real-sbc-v1' END AS yardstick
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
        AND (p.lane IN ('O', 'C1', 'C2', 'C3') AND p.yardstick = 'v2-real-sbc-v1'
          AND p.state NOT IN ('retracted', 'disputed') AND (p.verified = 1 OR p.state = 'replicated')
          AND p.verified_speedup IS NOT NULL AND p.verified_speedup > 0
          AND p.real_gate = 'v2-real-sbc-v1' AND p.real_stan_total = 4 AND p.real_stan_passed = 4
          AND p.eval_digest IS NOT NULL AND p.panel_version IS NOT NULL
    AND p.real_models_passed = '["blr","eight_schools_noncentered","garch11","gp_regr"]' AND p.sbc_passed = 1 AND (p.lane <> 'C2' OR p.invariance_passed = 1))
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
