// D1 query helpers, node serialization, frontier-step settlement and verdict parsing.

import type {
  AlignmentPoint,
  Args,
  ClaimRow,
  D1DatabaseLike,
  D1PreparedStatement,
  D1Result,
  DagEdge,
  NodeRecord,
  NodeRow,
  Outcome,
} from "./types.ts";
import {
  FRONTIER_EXCLUDED_STATES,
  ID_RE,
  ID_RULE,
  LIMITS,
  LOCKED_STATES,
  PARENT_RELATIONS,
  REAL_GATE,
  REAL_GATE_ID_RE,
  STEP_BASE,
  STEP_FACTOR,
  STEP_MARGIN,
} from "./config.ts";
import {
  changesOf,
  clampLimit,
  clampOffset,
  nowIso,
  out,
  parseJsonSafe,
  placeholders,
  toBool,
  toFiniteInt,
  toFiniteNumber,
  toNullableString,
} from "./utils.ts";

export const NODE_SEARCH_TEXT =
  "(coalesce(title, '') || ' ' || coalesce(hypothesis, '') || ' ' || id || ' ' || run_id || ' ' || " +
  "coalesce(author, '') || ' ' || coalesce(agent_model, '') || ' ' || coalesce(codex_refs, ''))";

export function searchTerms(q: string): string[] {
  return (q.match(/[\p{L}\p{N}_.:-]+/gu) ?? [])
    .map((t) => t.slice(0, 64))
    .filter((t, i, all) => all.indexOf(t) === i)
    .slice(0, 6);
}

export function likePattern(term: string): string {
  return `%${term.replace(/[\\%_]/g, (c) => `\\${c}`)}%`;
}

// ---------------------------------------------------------------------------
// Node (trial) records
// ---------------------------------------------------------------------------

export function parseModelList(raw: string | null | undefined): string[] | null {
  const v = parseJsonSafe<unknown>(raw, null);
  return Array.isArray(v) ? v.map((x) => String(x)) : null;
}

export function deserializeNode(row: NodeRow): NodeRecord {
  const parsedDims = parseJsonSafe<unknown>(row.dims, null);
  const dims = Array.isArray(parsedDims)
    ? parsedDims.map((x) => Number(x)).filter((x) => Number.isFinite(x))
    : null;

  const parsedRefs = parseJsonSafe<unknown>(row.codex_refs, []);
  const codex_refs = Array.isArray(parsedRefs)
    ? parsedRefs.map((x) => String(x)).filter((x) => x.length > 0)
    : [];

  const parsedMetrics = parseJsonSafe<Record<string, unknown> | null>(row.metrics_json, null);
  const verified = row.verified ? 1 : 0;

  return {
    id: row.id,
    parent_id: row.parent_id ?? null,
    lane: row.lane,
    run_id: row.run_id,
    trial_id: row.trial_id ?? null,
    agent_model: row.agent_model ?? null,
    author: row.author ?? null,
    author_tier: row.author_tier ?? null,
    title: row.title ?? null,
    hypothesis: row.hypothesis ?? null,
    decision: row.decision,
    soft_min_eff: toFiniteNumber(row.soft_min_eff),
    ratio_vs_incumbent: toFiniteNumber(row.ratio_vs_incumbent),
    short_horizon_eff: toFiniteNumber(row.short_horizon_eff),
    long_horizon_eff: toFiniteNumber(row.long_horizon_eff),
    real_stan_passed: toFiniteInt(row.real_stan_passed),
    real_stan_total: toFiniteInt(row.real_stan_total),
    real_ess_per_cost: toFiniteNumber(row.real_ess_per_cost),
    real_gate: row.real_gate ?? null,
    real_gate_by: row.real_gate_by ?? null,
    overhead_ratio: toFiniteNumber(row.overhead_ratio),
    b2_max: toFiniteNumber(row.b2_max),
    dims,
    codex_refs,
    code_sha: row.code_sha ?? null,
    metrics_json: row.metrics_json ?? null,
    metrics: parsedMetrics,
    verified,
    state: row.state ?? (verified ? "verified" : "unverified"),
    state_reason: row.state_reason ?? null,
    state_by: row.state_by ?? null,
    state_at: row.state_at ?? null,
    has_source: Boolean(row.source_sha),
    claimed_speedup: toFiniteNumber(row.claimed_speedup),
    verified_speedup: toFiniteNumber(row.verified_speedup),
    verified_ci_low: toFiniteNumber(row.verified_ci_low),
    eval_digest: row.eval_digest ?? null,
    panel_version: row.panel_version ?? null,
    sbc_passed: toFiniteInt(row.sbc_passed),
    invariance_passed: toFiniteInt(row.invariance_passed),
    real_models_passed: parseModelList(row.real_models_passed),
    // Pending until a verdict or a failed rerun (disputed) is recorded.
    score_status: stepEligibleRow(row) ? "passed" : row.real_gate_by || row.state === "disputed" ? "failed" : "pending",
    yardstick: row.yardstick ?? null,
    standard: row.yardstick !== null && row.yardstick !== undefined,
    frontier_step: Number(row.frontier_step) === 1,
    created_at: row.created_at,
    updated_at: row.updated_at ?? null,
  };
}

// ---------------------------------------------------------------------------
// Bounded reads
//
// Every helper below hands the Worker a bounded number of rows, whatever the number of
// trials: counts come from run_stats (kept current by triggers, migration 0002) and lists
// use indexed ORDER BY ... LIMIT. Nothing loads the whole nodes table into JavaScript.
// ---------------------------------------------------------------------------

/** Decisions counted as "kept" in counts, filters and run charts (run_stats.kept). */
export const OUTCOME_KEPT = ["keep", "keep_baseline", "keep_simpler", "keep_incumbent_failed"];
export const sqlList = (xs: readonly string[]) => xs.map((x) => `'${x}'`).join(", ");
export const SQL_OUTCOME_KEPT = sqlList(OUTCOME_KEPT);
export const sqlIn = (xs: readonly string[]) => `(${sqlList(xs)})`;
/**
 * A trial that takes part in the step walk (migration 0007): on a posterior-frontier lane and the
 * release's yardstick, reviewed (a maintainer's verified, or an independent verifier's
 * replicated), not retracted or disputed, with a verdict under the current gate on which every
 * required model passed, fresh-data SBC passed and, on C2, invariance passed. `t` is a table alias
 * with its dot, or "" for the bare table. Must equal, term for term, the condition of
 * idx_nodes_eligible, the nodes_steps_dirty triggers and the BACKFILL block of the latest release
 * migration (0008), or
 * the INDEXED BY clauses below fail.
 */
/** The release's required models as the Worker stores a full pass: sorted JSON, no spaces. */
export const CANONICAL_MODELS = JSON.stringify([...REAL_GATE.requiredModels].sort());
export const sqlStepEligible = (t = "") =>
  `(${t}lane IN ${sqlIn(REAL_GATE.algoLanes)} AND ${t}yardstick = '${REAL_GATE.yardstick}'
    AND ${t}state NOT IN ${sqlIn(FRONTIER_EXCLUDED_STATES)} AND (${t}verified = 1 OR ${t}state = 'replicated')
    AND ${t}verified_speedup IS NOT NULL AND ${t}verified_speedup > 0
    AND ${t}verified_ci_low IS NOT NULL AND ${t}verified_ci_low > 1.0
    AND ${t}real_gate = '${REAL_GATE.id}' AND ${t}real_stan_total = ${REAL_GATE.required} AND ${t}real_stan_passed = ${REAL_GATE.required}
    AND ${t}eval_digest IS NOT NULL AND ${t}panel_version IS NOT NULL
    AND ${t}real_models_passed = '${CANONICAL_MODELS}' AND ${t}sbc_passed = 1 AND (${t}lane <> 'C2' OR ${t}invariance_passed = 1))`;

/** sqlStepEligible in JavaScript, for one row as read (score_status). */
export function stepEligibleRow(r: NodeRow): boolean {
  const lanes: readonly string[] = REAL_GATE.algoLanes;
  const state = r.state ?? (r.verified ? "verified" : "unverified");
  const v = toFiniteNumber(r.verified_speedup);
  const ciLow = toFiniteNumber(r.verified_ci_low);
  return lanes.includes(r.lane) && r.yardstick === REAL_GATE.yardstick
    && !FRONTIER_EXCLUDED_STATES.includes(state) && (Number(r.verified) === 1 || state === "replicated")
    && v !== null && v > 0
    && ciLow !== null && ciLow > 1.0
    && r.real_gate === REAL_GATE.id && Number(r.real_stan_total) === REAL_GATE.required
    && Number(r.real_stan_passed) === REAL_GATE.required
    && r.eval_digest != null && r.panel_version != null && r.real_models_passed === CANONICAL_MODELS
    && Number(r.sbc_passed) === 1 && (r.lane !== "C2" || Number(r.invariance_passed) === 1);
}

/** The release yardstick of a lane: REAL_GATE.yardstick on a posterior-frontier lane, else NULL. */
export const SQL_LANE_YARDSTICK = (lane: string) =>
  `CASE WHEN ${lane} IN ${sqlIn(REAL_GATE.algoLanes)} THEN '${REAL_GATE.yardstick}' END`;

export type NodeWithoutRaw = Omit<NodeRecord, "metrics_json">;

export function stripRaw(n: NodeRecord): NodeWithoutRaw {
  const { metrics_json: _raw, ...rest } = n;
  return rest;
}

/** Runs statements as one D1 batch (one transaction); sequentially where batch() is missing. */
export async function runBatch(db: D1DatabaseLike, stmts: D1PreparedStatement[]): Promise<D1Result[]> {
  if (db.batch) return db.batch(stmts);
  const results: D1Result[] = [];
  for (const s of stmts) results.push(await s.run());
  return results;
}

/** Runs read statements in one D1 round trip when the binding supports batch(). */
export async function batchAll<T>(db: D1DatabaseLike, stmts: D1PreparedStatement[]): Promise<T[][]> {
  if (stmts.length === 0) return [];
  if (db.batch) return (await db.batch<T>(stmts)).map((r) => r.results ?? []);
  const rows: T[][] = [];
  for (const s of stmts) rows.push((await s.all<T>()).results ?? []);
  return rows;
}

export async function getNodeRow(db: D1DatabaseLike, id: string): Promise<NodeRow | null> {
  return db.prepare("SELECT * FROM nodes WHERE id = ?").bind(id).first<NodeRow>();
}

export interface LaneStat {
  lane: string;
  trials: number;
  kept: number;
  runs: number;
  latest_at: string | null;
  /** Frontier steps in the lane, the first one included (lane_stats.steps, migration 0004). */
  steps: number;
}

/** Lanes that have trials, from lane_stats (at most LIMITS.overviewLanes, busiest first, then sorted by name). */
export async function laneStats(db: D1DatabaseLike, lane?: string | null): Promise<LaneStat[]> {
  const res = await db
    .prepare(
      `SELECT lane, trials, kept, runs, latest_at, steps FROM lane_stats
       WHERE trials > 0${lane ? " AND lane = ?" : ""} ORDER BY trials DESC, lane LIMIT ?`
    )
    .bind(...(lane ? [lane] : []), LIMITS.overviewLanes)
    .all<LaneStat>();
  return (res.results ?? [])
    .map((r) => ({
      lane: r.lane,
      trials: Number(r.trials),
      kept: Number(r.kept),
      runs: Number(r.runs),
      latest_at: r.latest_at ?? null,
      steps: Number(r.steps ?? 0),
    }))
    .sort((a, b) => a.lane.localeCompare(b.lane));
}

/**
 * Each lane's frontier, its latest step: one row of idx_nodes_steps per lane. Only trials on the
 * lane's current yardstick are steps, so this is the best on it. No step, no frontier.
 */
export async function laneFrontiers(db: D1DatabaseLike, lanes: string[]): Promise<Record<string, NodeRecord>> {
  const rows = await batchAll<NodeRow>(
    db,
    lanes.map((l) =>
      db
        .prepare(
          `SELECT * FROM nodes INDEXED BY idx_nodes_steps WHERE lane = ? AND frontier_step = 1
           ORDER BY created_at DESC, id DESC LIMIT 1`
        )
        .bind(l)
    )
  );
  const frontier: Record<string, NodeRecord> = {};
  lanes.forEach((l, i) => {
    if (rows[i]?.[0]) frontier[l] = deserializeNode(rows[i][0]);
  });
  const sorted: Record<string, NodeRecord> = {};
  for (const l of Object.keys(frontier).sort()) sorted[l] = frontier[l];
  return sorted;
}

// ---------------------------------------------------------------------------
// Frontier steps
//
// The posterior frontier (lanes REAL_GATE.algoLanes) is verifier-owned. Each such lane has one
// active yardstick, set by the release (REAL_GATE.yardstick, seeded in lane_stats by migration
// 0007), so no trial can move it. Walk the lane's step-eligible trials (sqlStepEligible) in
// (created_at, id) order from a bar of STEP_BASE (1.0, Stan NUTS). A trial is a step when its
// verified_speedup is at least STEP_MARGIN times the bar, and a step raises the bar to its own
// verified_speedup. A trial under the bar is not a step and does not raise it. Lane S and the
// retired v1 lanes are never step-eligible. nodes.frontier_step stores the result, and the lane
// frontier is the latest step. A lane may have none. claimed_speedup plays no part.
//
// Every flag a write changes commits in the write's own batch, computed in SQL from the rows
// as they are inside that transaction, so overlapping requests cannot leave stale flags.
//   * A new trial: stepSelfStmt sets its own flag from the latest step before it. When a step
//     follows it (a maintainer's backdated insert), the insert trigger of migration 0007 marks
//     the lane dirty. An author cannot post a verdict, so an author's new trial is never a step.
//   * Any other change: the triggers mark the lane dirty when other flags may move: the trial was
//     a step, or is step-eligible now and changed its eligibility, position or verified_speedup
//     (the update trigger of migration 0007). A verifier's passing verdict is such a change, so
//     the frontier moves in the verdict's own batch.
//   * settleStepsStmts, last in every batch that writes trials, puts back each dirty lane's
//     release yardstick if it differs, walks the lane again from its first trial and clears the
//     mark. That reads the lane's step-eligible trials about once: the rare path.
// ---------------------------------------------------------------------------

/**
 * Sets one trial's own flag from the latest step before it (or STEP_BASE). Earlier flags never
 * depend on later trials. Correct for a new trial on a lane that is not dirty, and a no-op for an
 * unchanged one. A dirty lane is walked again by settleStepsStmts in the same batch.
 */
export function stepSelfStmt(db: D1DatabaseLike, id: string): D1PreparedStatement {
  return db
    .prepare(
      `UPDATE nodes SET frontier_step = CASE WHEN ${sqlStepEligible()}
         AND verified_speedup >= ${STEP_FACTOR} * coalesce((
           SELECT p.verified_speedup FROM nodes AS p INDEXED BY idx_nodes_steps
           WHERE p.lane = nodes.lane AND p.frontier_step = 1 AND (p.created_at, p.id) < (nodes.created_at, nodes.id)
           ORDER BY p.created_at DESC, p.id DESC LIMIT 1), ${STEP_BASE.toFixed(1)})
         THEN 1 ELSE 0 END
       WHERE id = ?`
    )
    .bind(id);
}

/**
 * Puts back each dirty lane's release yardstick (SQL_LANE_YARDSTICK) where it differs, and then
 * counts the lane's graded trials on it again (lane_stats.standard). Reads no row when no lane is
 * dirty. Must equal the first recompute statement of the BACKFILL block of migrations 0007 and 0008.
 */
export const SQL_SETTLE_YARDSTICK = `UPDATE lane_stats SET yardstick = r.yardstick,
  standard = (SELECT COUNT(*) FROM nodes AS g INDEXED BY idx_nodes_lane_graded WHERE g.lane = r.lane AND g.yardstick = r.yardstick)
FROM (SELECT d.lane, ${SQL_LANE_YARDSTICK("d.lane")} AS yardstick
      FROM lane_stats AS d INDEXED BY idx_lane_stats_dirty WHERE d.steps_dirty = 1) AS r
WHERE lane_stats.lane = r.lane AND lane_stats.yardstick IS NOT r.yardstick`;

/**
 * Walks every dirty lane from step to step and toggles each flag that differs from the walk. The
 * walk starts before the lane's first trial with a bar of STEP_BASE. From each step it seeks the
 * first step-eligible trial after it whose verified_speedup clears the bar. It reads
 * idx_nodes_eligible forward from the step, so the searches together read each step-eligible
 * trial of the lane about once. A marked trial the walk skipped is cleared. Reads no row when no
 * lane is dirty. Must equal the second recompute statement of the BACKFILL block of migrations 0007 and 0008.
 */
export const SQL_SETTLE_STEPS = `UPDATE nodes SET frontier_step = 1 - frontier_step WHERE id IN (
  WITH RECURSIVE walk(lane, created_at, id, bar) AS (
    SELECT lane, '', '', ${STEP_BASE.toFixed(1)} FROM lane_stats INDEXED BY idx_lane_stats_dirty WHERE steps_dirty = 1
    UNION ALL
    SELECT n.lane, n.created_at, n.id, n.verified_speedup FROM walk AS w JOIN nodes AS n ON n.id = (
      SELECT p.id FROM nodes AS p INDEXED BY idx_nodes_eligible
      WHERE p.lane = w.lane AND (p.created_at, p.id) > (w.created_at, w.id)
        AND p.verified_speedup >= w.bar * ${STEP_FACTOR}
        AND ${sqlStepEligible("p.")}
      ORDER BY p.created_at, p.id LIMIT 1)
  )
  SELECT n.id FROM walk AS w JOIN nodes AS n ON n.id = w.id WHERE n.frontier_step = 0
  UNION ALL
  SELECT n.id FROM lane_stats AS d INDEXED BY idx_lane_stats_dirty CROSS JOIN nodes AS n INDEXED BY idx_nodes_steps
  WHERE d.steps_dirty = 1 AND n.lane = d.lane AND n.frontier_step = 1 AND n.id NOT IN (SELECT id FROM walk))`;

export function settleStepsStmts(db: D1DatabaseLike): D1PreparedStatement[] {
  return [
    db.prepare(SQL_SETTLE_YARDSTICK),
    db.prepare(SQL_SETTLE_STEPS),
    db.prepare("UPDATE lane_stats INDEXED BY idx_lane_stats_dirty SET steps_dirty = 0 WHERE steps_dirty = 1"),
  ];
}

export interface StanRow {
  id: string;
  run_id: string;
  trial_id: string | null;
  real_stan_passed: number | null;
  real_stan_total: number;
}

/** The lane's best real-Stan pass share, newest on ties: one row of idx_nodes_stan_share (exact, no window). */
export function laneStanStmt(db: D1DatabaseLike, lane: string): D1PreparedStatement {
  return db
    .prepare(
      `SELECT id, run_id, trial_id, real_stan_passed, real_stan_total FROM nodes INDEXED BY idx_nodes_stan_share
       WHERE lane = ? AND real_stan_total > 0
       ORDER BY CAST(coalesce(real_stan_passed, 0) AS REAL) / real_stan_total DESC, created_at DESC, id DESC LIMIT 1`
    )
    .bind(lane);
}

export const ALIGNMENT_COLUMNS =
  "id, lane, run_id, trial_id, agent_model, title, decision, soft_min_eff, ratio_vs_incumbent, " +
  "real_stan_passed, real_stan_total, real_ess_per_cost, overhead_ratio, verified";

/** Newest trials with both a proxy score and a real-Stan score, oldest first. */
export async function recentAlignment(db: D1DatabaseLike, lane?: string | null): Promise<AlignmentPoint[]> {
  const res = await db
    .prepare(
      `SELECT ${ALIGNMENT_COLUMNS} FROM nodes
       WHERE real_stan_total > 0 AND real_stan_passed IS NOT NULL AND soft_min_eff IS NOT NULL${lane ? " AND lane = ?" : ""}
       ORDER BY created_at DESC, id DESC LIMIT ?`
    )
    .bind(...(lane ? [lane] : []), LIMITS.alignmentPoints)
    .all<NodeRow>();
  return (res.results ?? []).reverse().map((n) => ({
    id: n.id,
    lane: n.lane,
    run_id: n.run_id,
    trial_id: n.trial_id ?? null,
    agent_model: n.agent_model ?? null,
    title: n.title ?? null,
    decision: n.decision,
    soft_min_eff: Number(n.soft_min_eff),
    ratio_vs_incumbent: toFiniteNumber(n.ratio_vs_incumbent),
    real_stan_passed: Number(n.real_stan_passed),
    real_stan_total: Number(n.real_stan_total),
    real_stan_pass_rate: Number(n.real_stan_passed) / Number(n.real_stan_total),
    real_ess_per_cost: toFiniteNumber(n.real_ess_per_cost),
    overhead_ratio: toFiniteNumber(n.overhead_ratio),
    verified: n.verified ? 1 : 0,
  }));
}

/** Alignment points among already-loaded trials (the DAG's newest trials). */
export function alignmentOf(nodes: NodeRecord[]): AlignmentPoint[] {
  return nodes
    .filter((n) => n.soft_min_eff !== null && n.real_stan_passed !== null && (n.real_stan_total ?? 0) > 0)
    .map((n) => ({
      id: n.id,
      lane: n.lane,
      run_id: n.run_id,
      trial_id: n.trial_id,
      agent_model: n.agent_model,
      title: n.title,
      decision: n.decision,
      soft_min_eff: n.soft_min_eff as number,
      ratio_vs_incumbent: n.ratio_vs_incumbent,
      real_stan_passed: n.real_stan_passed as number,
      real_stan_total: n.real_stan_total as number,
      real_stan_pass_rate: (n.real_stan_passed as number) / (n.real_stan_total as number),
      real_ess_per_cost: n.real_ess_per_cost,
      overhead_ratio: n.overhead_ratio,
      verified: n.verified,
    }));
}

export async function queryActiveClaims(db: D1DatabaseLike, lane?: string | null, limit: number = LIMITS.claimsList): Promise<ClaimRow[]> {
  const res = await db
    .prepare(
      `SELECT * FROM claims WHERE status = 'active' AND expires_at > ?${lane ? " AND lane = ?" : ""}
       ORDER BY created_at DESC LIMIT ?`
    )
    .bind(nowIso(), ...(lane ? [lane] : []), limit)
    .all<ClaimRow>();
  return res.results ?? [];
}

export async function countActiveClaims(db: D1DatabaseLike): Promise<number> {
  const row = await db
    .prepare("SELECT COUNT(*) AS count FROM claims WHERE status = 'active' AND expires_at > ?")
    .bind(nowIso())
    .first<{ count: number }>();
  return Number(row?.count ?? 0);
}

export async function totalTrials(db: D1DatabaseLike, lane?: string | null): Promise<number> {
  const row = await db
    .prepare(`SELECT COALESCE(SUM(trials), 0) AS n FROM lane_stats${lane ? " WHERE lane = ?" : ""}`)
    .bind(...(lane ? [lane] : []))
    .first<{ n: number }>();
  return Number(row?.n ?? 0);
}

/** Lineage edges among a set of trials: node_parents rows plus legacy nodes.parent_id. */
export async function edgesAmong(db: D1DatabaseLike, nodes: NodeRecord[]): Promise<DagEdge[]> {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const ids = [...byId.keys()];
  const rows: { child: string; parent: string; relation: string }[] = [];
  // D1 allows 100 bound parameters per statement.
  const stmts: D1PreparedStatement[] = [];
  for (let i = 0; i < ids.length; i += 90) {
    const chunk = ids.slice(i, i + 90);
    stmts.push(
      db.prepare(`SELECT child, parent, relation FROM node_parents WHERE child IN (${placeholders(chunk.length)})`).bind(...chunk)
    );
  }
  for (const part of await batchAll<{ child: string; parent: string; relation: string }>(db, stmts)) rows.push(...part);
  const seen = new Set<string>();
  const edges: DagEdge[] = [];
  const push = (parent: string, child: string, relation: string) => {
    const target = byId.get(child);
    if (!target || !byId.has(parent)) return;
    const key = `${parent}\u0000${child}\u0000${relation}`;
    if (seen.has(key)) return;
    seen.add(key);
    edges.push({ source: parent, target: child, lane: target.lane, decision: target.decision, relation });
  };
  for (const n of nodes) if (n.parent_id) push(n.parent_id, n.id, "incumbent");
  rows.sort((a, b) => (a.child + a.parent + a.relation).localeCompare(b.child + b.parent + b.relation));
  for (const r of rows) push(r.parent, r.child, r.relation);
  return edges;
}

export const NODE_OUTCOMES = new Set(["kept", "archived", "discarded"]);

/** SQL for an outcome; the same predicates define the partial outcome indexes (migration 0003). */
export const OUTCOME_SQL: Record<string, string> = {
  kept: `decision IN (${SQL_OUTCOME_KEPT})`,
  archived: "decision = 'archive_only'",
  discarded: `decision NOT IN (${SQL_OUTCOME_KEPT}, 'archive_only')`,
};

/**
 * Index-served filter groups for /api/nodes, tried in order: the first group whose filters
 * are all present drives the read through its index; every other filter is "remaining".
 */
export const DRIVING_INDEXES: { keys: string[]; index: (outcome: string | null) => string }[] = [
  // Steps are few, so any other filter (q included) runs over all of them, not over a window of trials.
  { keys: ["lane", "step"], index: () => "idx_nodes_steps" },
  { keys: ["step"], index: () => "idx_nodes_steps_created" },
  { keys: ["lane", "run_id"], index: () => "idx_nodes_run_created" },
  { keys: ["run_id"], index: () => "idx_nodes_runid_created" },
  { keys: ["lane", "outcome"], index: (o) => `idx_nodes_lane_${o}` },
  { keys: ["lane", "stan"], index: () => "idx_nodes_stan_lane" },
  { keys: ["lane"], index: () => "idx_nodes_lane_newest" },
  { keys: ["outcome"], index: (o) => `idx_nodes_${o}_created` },
  { keys: ["stan"], index: () => "idx_nodes_stan_created" },
  { keys: ["model"], index: () => "idx_nodes_model_newest" },
  { keys: [], index: () => "idx_nodes_created" },
];

export interface NodeQueryPlan {
  /** FROM clause: the driving index, wrapped in a newest-first window when filters remain. */
  from: string;
  fromParams: unknown[];
  where: string;
  whereParams: unknown[];
  windowed: boolean;
  /** lane_stats / run_stats column when the count is exact from the counters. */
  statCount: string | null;
  lane: string | null;
  runId: string | null;
}

/**
 * Plans an /api/nodes read whose D1 cost is bounded: one filter group is served by its index;
 * any other filter (decision, state, verified, q, or a second group) is applied inside the
 * newest LIMITS.searchWindow trials of that index, so a sparse or empty filter never scans
 * the table.
 */
export function planNodeQuery(args: Args): NodeQueryPlan | Outcome {
  const clauses = new Map<string, { sql: string; params: unknown[] }>();
  for (const [key, col] of [["lane", "lane"], ["run_id", "run_id"], ["decision", "decision"], ["state", "state"], ["model", "agent_model"]]) {
    const val = toNullableString(args[key]);
    if (val) clauses.set(key, { sql: `${col} = ?`, params: [val] });
  }
  const verified = args.verified;
  if (verified !== undefined && verified !== null && verified !== "") {
    clauses.set("verified", { sql: "verified = ?", params: [toBool(String(verified).toLowerCase()) ? 1 : 0] });
  }
  const outcome = toNullableString(args.outcome);
  if (outcome) {
    if (!NODE_OUTCOMES.has(outcome)) return out(400, { error: "invalid_outcome", allowed: [...NODE_OUTCOMES] });
    clauses.set("outcome", { sql: OUTCOME_SQL[outcome], params: [] });
  }
  if (toBool(args.stan)) clauses.set("stan", { sql: "real_stan_total > 0", params: [] });
  if (toBool(args.step)) clauses.set("step", { sql: "frontier_step = 1", params: [] });
  const q = toNullableString(args.q);
  if (q) {
    if (q.length > LIMITS.queryChars) return out(400, { error: "field_too_long", field: "q", max: LIMITS.queryChars });
    const terms = searchTerms(q);
    if (terms.length === 0) return out(400, { error: "empty_query" });
    clauses.set("q", {
      sql: terms.map(() => `${NODE_SEARCH_TEXT} LIKE ? ESCAPE '\\'`).join(" AND "),
      params: terms.map(likePattern),
    });
  }

  const driving = DRIVING_INDEXES.find((d) => d.keys.every((k) => clauses.has(k))) as (typeof DRIVING_INDEXES)[number];
  const join = (keys: string[]) => {
    const parts = keys.map((k) => clauses.get(k) as { sql: string; params: unknown[] });
    return { sql: parts.map((p) => p.sql).join(" AND "), params: parts.flatMap((p) => p.params) };
  };
  const drive = join(driving.keys);
  const remainingKeys = [...clauses.keys()].filter((k) => !driving.keys.includes(k));
  const remaining = join(remainingKeys);
  const indexed = `nodes INDEXED BY ${driving.index(outcome)}${drive.sql ? ` WHERE ${drive.sql}` : ""}`;
  const windowed = remainingKeys.length > 0;

  let statCount: string | null = null;
  const used = [...clauses.keys()];
  if (!windowed && clauses.has("step")) {
    statCount = "steps"; // only lane and step are in use: lane_stats.steps
  } else if (!windowed && used.every((k) => ["lane", "run_id", "outcome", "stan"].includes(k)) && !(clauses.has("outcome") && clauses.has("stan"))) {
    statCount = outcome === "kept" ? "kept" : outcome === "archived" ? "archived" : outcome === "discarded"
      ? "trials - kept - archived" : clauses.has("stan") ? "stan" : "trials";
  }
  return {
    // The window takes the newest trials in the page's own order; every driving index ends
    // in (created_at, id), so neither needs a sort.
    from: windowed ? `(SELECT * FROM ${indexed} ORDER BY created_at DESC, id DESC LIMIT ?) AS nodes` : indexed,
    fromParams: windowed ? [...drive.params, LIMITS.searchWindow] : drive.params,
    where: windowed ? `WHERE ${remaining.sql}` : "",
    whereParams: windowed ? remaining.params : [],
    windowed,
    statCount,
    lane: toNullableString(args.lane),
    runId: toNullableString(args.run_id),
  };
}

export interface ParentEdge {
  parent: string;
  relation: string;
}

/** Legacy `parent_id` (relation incumbent) plus `parent_ids: [id | {id, relation}]`. */
export function parseParents(payload: Args, childId: string): { edges: ParentEdge[]; given: boolean } | Outcome {
  const edges: ParentEdge[] = [];
  const seen = new Set<string>();
  const add = (parentRaw: unknown, relationRaw: unknown): Outcome | null => {
    const parent = toNullableString(parentRaw);
    if (!parent) return out(400, { error: "invalid_parent", detail: "parent id must be a non-empty string" });
    if (!ID_RE.test(parent)) return out(400, { error: "invalid_identifier", field: "parent_ids", rule: ID_RULE });
    const relation = toNullableString(relationRaw) ?? "incumbent";
    if (!PARENT_RELATIONS.has(relation)) {
      return out(400, { error: "invalid_relation", allowed: [...PARENT_RELATIONS] });
    }
    if (parent === childId) return out(400, { error: "self_parent" });
    const key = `${parent}\u0000${relation}`;
    if (!seen.has(key)) {
      seen.add(key);
      edges.push({ parent, relation });
    }
    return null;
  };

  const hasLegacy = payload.parent_id !== undefined && payload.parent_id !== null && payload.parent_id !== "";
  if (hasLegacy) {
    const err = add(payload.parent_id, "incumbent");
    if (err) return err;
  }
  const list = payload.parent_ids;
  if (list !== undefined && list !== null) {
    if (!Array.isArray(list)) return out(400, { error: "invalid_parent_ids", detail: "expected an array" });
    if (list.length > LIMITS.maxParents) {
      return out(400, { error: "too_many_parents", max: LIMITS.maxParents });
    }
    for (const item of list) {
      const err = item && typeof item === "object"
        ? add((item as Args).id, (item as Args).relation)
        : add(item, "incumbent");
      if (err) return err;
    }
  }
  return { edges, given: hasLegacy || (Array.isArray(list) && list.length > 0) || "parent_id" in payload };
}

export const NODE_DATA_COLUMNS = [
  "parent_id", "lane", "run_id", "trial_id", "agent_model", "title", "hypothesis", "decision",
  "soft_min_eff", "ratio_vs_incumbent", "short_horizon_eff", "long_horizon_eff", "overhead_ratio",
  "b2_max", "dims", "codex_refs", "code_sha", "metrics_json", "claimed_speedup", "yardstick",
] as const;
/**
 * The verdict: only the lease holder's verify result or a maintainer writes it, never an author.
 * It is one record, measured on one (source, lane, yardstick): a new verdict replaces all of it,
 * and a new source, a lane change, a needs-replication flag or a purge clears all of it.
 */
export const VERDICT_COLUMNS = [
  "verified_speedup", "verified_ci_low", "eval_digest", "panel_version", "sbc_passed", "invariance_passed",
  "real_gate", "real_stan_passed", "real_stan_total", "real_models_passed", "real_ess_per_cost",
] as const;
export type VerdictColumn = (typeof VERDICT_COLUMNS)[number];
/**
 * nodes.real_gate_by: the handle that posted the stored verdict. The Worker sets it with the
 * verdict and clears it with it, never from a payload, so a purge can take back exactly the
 * verdicts its handle posted, whoever changed the trial's state or reran it since.
 */
export const GATE_BY = "real_gate_by";
export const VERDICT_STORED_COLUMNS = [...VERDICT_COLUMNS, GATE_BY] as const;
/** SET clause that clears the stored verdict. */
export const SQL_CLEAR_VERDICT = VERDICT_STORED_COLUMNS.map((c) => `${c} = NULL`).join(", ");
export const DIGEST_RE = /^[A-Za-z0-9._:-]{1,128}$/;

/**
 * The verdict fields in a payload, checked and normalised to their stored form. A field left out
 * is absent from `fields`; null clears it.
 *   * verified_speedup: a number above 0. eval_digest and panel_version: identifiers (letters,
 *     digits, `._:-`) of at most 128 characters.
 *   * sbc_passed, invariance_passed: true/false or 1/0.
 *   * real_gate: a short id. real_stan_passed <= real_stan_total <= REAL_GATE.maxModels.
 *     real_models_passed: distinct names, each one of REAL_GATE.requiredModels when real_gate is
 *     the current id, as many as real_stan_passed. A result under the current id counts
 *     REAL_GATE.required models in total.
 *   * real_ess_per_cost: a number of at least 0.
 * `complete` (a verify result) asks for the gate fields together (real_gate, real_stan_passed,
 * real_stan_total, real_models_passed) or none of them.
 */
export function parseVerdict(payload: Args, complete: boolean): { fields: Partial<Record<VerdictColumn, unknown>> } | Outcome {
  const bad = (detail: string) => out(400, { error: "invalid_verdict", detail });
  const badGate = (detail: string) => out(400, { error: "invalid_real_gate", detail });
  const fields: Partial<Record<VerdictColumn, unknown>> = {};
  for (const c of VERDICT_COLUMNS) if (payload[c] !== undefined) fields[c] = payload[c];
  for (const c of ["verified_speedup", "verified_ci_low"] as const) {
    const v = fields[c];
    if (v !== undefined && v !== null && !(typeof v === "number" && Number.isFinite(v) && v > 0)) {
      return bad(`${c} must be a number above 0, or null`);
    }
  }
  for (const c of ["eval_digest", "panel_version"] as const) {
    const x = fields[c];
    if (x !== undefined && x !== null && !(typeof x === "string" && DIGEST_RE.test(x))) {
      return bad(`${c} must be 1-128 letters, digits or ._:-`);
    }
  }
  for (const c of ["sbc_passed", "invariance_passed"] as const) {
    const x = fields[c];
    if (x === undefined || x === null) continue;
    if (x === true || x === 1) fields[c] = 1;
    else if (x === false || x === 0) fields[c] = 0;
    else return bad(`${c} must be true, false or null`);
  }
  for (const c of ["real_stan_passed", "real_stan_total"] as const) {
    const x = fields[c];
    if (x !== undefined && x !== null && !(Number.isInteger(x) && (x as number) >= 0 && (x as number) <= REAL_GATE.maxModels)) {
      return badGate(`${c} must be an integer from 0 to ${REAL_GATE.maxModels}`);
    }
  }
  const [passed, total] = [fields.real_stan_passed, fields.real_stan_total];
  if (typeof passed === "number" && typeof total === "number" && passed > total) {
    return badGate("real_stan_passed must not exceed real_stan_total");
  }
  const gate = fields.real_gate;
  if (gate !== undefined && gate !== null && !(typeof gate === "string" && REAL_GATE_ID_RE.test(gate))) {
    return badGate("real_gate must be 1-64 letters, digits, '.', '_' or '-'");
  }
  const ess = fields.real_ess_per_cost;
  if (ess !== undefined && ess !== null && !(typeof ess === "number" && Number.isFinite(ess) && ess >= 0)) {
    return badGate("real_ess_per_cost must be a number of at least 0");
  }
  const models = fields.real_models_passed;
  if (models !== undefined && models !== null) {
    if (!Array.isArray(models) || models.length > REAL_GATE.maxModels
        || !models.every((m) => typeof m === "string" && REAL_GATE_ID_RE.test(m))
        || new Set(models).size !== models.length) {
      return badGate(`real_models_passed must be a list of at most ${REAL_GATE.maxModels} distinct model names`);
    }
    const required: readonly string[] = REAL_GATE.requiredModels;
    if (gate === REAL_GATE.id && !models.every((m) => required.includes(m as string))) {
      return badGate(`real_models_passed may name only the required models of gate ${REAL_GATE.id}: ${required.join(", ")}`);
    }
    if (typeof passed === "number" && models.length !== passed) {
      return badGate("real_models_passed must name exactly real_stan_passed models");
    }
    fields.real_models_passed = JSON.stringify([...(models as string[])].sort());
  }
  if (gate === REAL_GATE.id && total !== undefined && total !== null && total !== REAL_GATE.required) {
    return badGate(`real_stan_total must be ${REAL_GATE.required}, the required models of gate ${REAL_GATE.id}`);
  }
  if (complete) {
    const keys = ["real_stan_passed", "real_stan_total", "real_gate", "real_models_passed"] as const;
    const given = keys.filter((c) => fields[c] !== undefined && fields[c] !== null);
    if (given.length !== 0 && given.length !== keys.length) {
      return badGate("send real_gate, real_stan_passed, real_stan_total and real_models_passed together");
    }
    if (given.length === 0 && ess !== undefined && ess !== null) return badGate("real_ess_per_cost needs a gate result");
  }
  return { fields };
}

/** The verdict columns of a passing result, checked against the release: every gate must pass. */
export function passingVerdictRefusal(fields: Partial<Record<VerdictColumn, unknown>>, lane: string): Outcome | null {
  const missing: string[] = [];
  if (fields.verified_speedup === undefined || fields.verified_speedup === null) missing.push("verified_speedup");
  if (!fields.eval_digest) missing.push("eval_digest");
  if (!fields.panel_version) missing.push("panel_version");
  if (fields.real_gate !== REAL_GATE.id || fields.real_stan_passed !== REAL_GATE.required || fields.real_stan_total !== REAL_GATE.required
      || fields.real_models_passed !== JSON.stringify([...REAL_GATE.requiredModels].sort())) {
    missing.push(`real_gate ${REAL_GATE.id} with real_models_passed = ${REAL_GATE.requiredModels.join(", ")}`);
  }
  if (fields.sbc_passed !== 1) missing.push("sbc_passed = true");
  if ((REAL_GATE.invarianceLanes as readonly string[]).includes(lane) && fields.invariance_passed !== 1) {
    missing.push("invariance_passed = true");
  }
  return missing.length === 0
    ? null
    : out(400, {
        error: "inconsistent_verdict",
        detail: `a passing result on lane ${lane} must carry every gate of release ${REAL_GATE.id} as passed`,
        missing,
      });
}

/** Payload fields an author may never send: the verdict and its poster. */
export const VERIFIER_OWNED_FIELDS = [...VERDICT_STORED_COLUMNS] as const;

/**
 * A queue item worth verifying now: its trial has source and sits on a posterior-frontier lane
 * and the release's yardstick, whatever it claims. A trial re-posted on another yardstick keeps
 * its queue row, so the queue checks the trial as it is now. `n` is the trial. Names the release
 * constants, not lane_stats, so a lane's first trial is leasable at once.
 */
export const SQL_QUEUE_WORTH =
  `n.lane IN ${sqlIn(REAL_GATE.algoLanes)} AND n.yardstick = '${REAL_GATE.yardstick}' AND n.source_sha IS NOT NULL`;
/** The queue's order: the author's claimed speed-up first (a hint only, unclaimed last), then age. */
export const SQL_QUEUE_ORDER = "(n.claimed_speedup IS NULL), n.claimed_speedup DESC, q.created_at ASC, q.node_id ASC";

/**
 * A trial with source on a posterior-frontier lane and the release's yardstick is queued for an
 * independent verifier, with or without a claimed speed-up: only a verifier's measurement can
 * score it. A verified, retracted or disputed trial is not.
 */
export async function maybeEnqueue(db: D1DatabaseLike, node: NodeRecord): Promise<boolean> {
  if (!node.has_source || node.yardstick !== REAL_GATE.yardstick) return false;
  if (!(REAL_GATE.algoLanes as readonly string[]).includes(node.lane)) return false;
  if (LOCKED_STATES.has(node.state) || FRONTIER_EXCLUDED_STATES.includes(node.state)) return false;
  const now = nowIso();
  const res = await db
    .prepare(
      `INSERT OR IGNORE INTO verify_queue (node_id, lane, status, reason, attempts, created_at, updated_at)
       SELECT id, lane, 'queued', 'new_trial', 0, ?, ? FROM nodes AS n WHERE id = ? AND ${SQL_QUEUE_WORTH}`
    )
    .bind(now, now, node.id)
    .run();
  return changesOf(res) > 0;
}

/**
 * In a re-post's upsert: the post keeps the trial's lane, yardstick and source (a post without
 * source keeps the stored one), which are what a verdict was measured on.
 */
export const SQL_REPOST_SAME_SUBJECT =
  "(nodes.lane IS excluded.lane AND nodes.yardstick IS excluded.yardstick AND (excluded.source_sha IS NULL OR excluded.source_sha IS nodes.source_sha))";

/** Fields whose change would alter what a reviewer scored. */
export const SCORED_COLUMNS = [
  "lane", "decision", "soft_min_eff", "ratio_vs_incumbent", "short_horizon_eff", "long_horizon_eff",
  "overhead_ratio", "b2_max", "code_sha", "claimed_speedup", "yardstick",
] as const;
export const SCORED_JSON_COLUMNS = ["dims", "metrics_json"] as const;

/** JSON text compared by value (key order and spacing ignored). */
export function canonicalJson(raw: unknown): string | null {
  if (raw === null || raw === undefined) return null;
  const sortKeys = (v: unknown): unknown =>
    Array.isArray(v)
      ? v.map(sortKeys)
      : v && typeof v === "object"
        ? Object.fromEntries(Object.keys(v as Args).sort().map((k) => [k, sortKeys((v as Args)[k])]))
        : v;
  try {
    return JSON.stringify(sortKeys(JSON.parse(String(raw))));
  } catch {
    return String(raw);
  }
}

export function scoredFieldsChanged(existing: NodeRow, values: Record<string, unknown>, sourceSha: string | null): string[] {
  const row = existing as unknown as Record<string, unknown>;
  const changed: string[] = SCORED_COLUMNS.filter((c) => (row[c] ?? null) !== (values[c] ?? null));
  for (const c of SCORED_JSON_COLUMNS) if (canonicalJson(row[c]) !== canonicalJson(values[c])) changed.push(c);
  if (sourceSha && sourceSha !== existing.source_sha) changed.push("source");
  return changed;
}

