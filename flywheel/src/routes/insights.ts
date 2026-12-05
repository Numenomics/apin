// Structured cross-lane negative memory and multi-objective Pareto frontier endpoints.

import type { NodeRecord, NodeRow, NoteRow, Op } from "../types.ts";
import { FRONTIER_EXCLUDED_STATES, LIMITS, REAL_GATE } from "../config.ts";
import {
  badIdentifier,
  clampLimit,
  clampOffset,
  nextOffset,
  out,
  parseJsonSafe,
  toFiniteNumber,
  toNullableString,
} from "../utils.ts";
import { deserializeNode, sqlIn } from "../db.ts";

export type FailureMode =
  | "invariance_failed"
  | "sbc_failed"
  | "class_floor_broken"
  | "real_gate_failed"
  | "disputed"
  | "retracted"
  | "discarded";

const FAILED_DECISIONS = ["discard", "fail", "crash", "error", "reject"] as const;

export interface NegativeMemoryEntry {
  node_id: string;
  lane: string;
  parent_id: string | null;
  title: string | null;
  hypothesis: string | null;
  codex_refs: string[];
  failure_mode: FailureMode;
  tripped_models: string[];
  diagnostic_metric: {
    claimed_speedup: number | null;
    verified_speedup: number | null;
    verified_ci_low: number | null;
    real_stan_passed: number | null;
    real_stan_total: number | null;
    sbc_passed: boolean | null;
    invariance_passed: boolean | null;
    worst_model_ratio: number | null;
    reason: string | null;
  };
  state: string;
  decision: string;
  created_at: string;
}

function extractWorstModelRatio(metrics: Record<string, unknown> | null): number | null {
  if (!metrics) return null;
  const direct = toFiniteNumber(metrics.worst_model_ratio ?? metrics.min_model_ratio);
  if (direct !== null && direct > 0) return direct;
  const byModel = metrics.by_model_ratio ?? metrics.model_ratios ?? metrics.by_model;
  if (byModel && typeof byModel === "object" && !Array.isArray(byModel)) {
    let minVal: number | null = null;
    for (const v of Object.values(byModel as Record<string, unknown>)) {
      const n =
        typeof v === "number"
          ? toFiniteNumber(v)
          : v && typeof v === "object"
            ? toFiniteNumber((v as Record<string, unknown>).ratio ?? (v as Record<string, unknown>).speedup)
            : null;
      if (n !== null && n > 0 && (minVal === null || n < minVal)) minVal = n;
    }
    return minVal;
  }
  return null;
}

function extractReason(metrics: Record<string, unknown> | null, stateReason: string | null): string | null {
  const mReason = metrics ? toNullableString(metrics.reason ?? metrics.failure_reason ?? metrics.outcome_reason) : null;
  return mReason ?? stateReason ?? null;
}

function classifyFailure(node: NodeRecord): { mode: FailureMode; tripped: string[]; reason: string | null } {
  const metrics = node.metrics;
  const reason = extractReason(metrics, node.state_reason);
  const tripped: string[] = [];

  if (metrics) {
    const explicit = metrics.tripped_models ?? metrics.failed_models;
    if (Array.isArray(explicit)) {
      for (const item of explicit) {
        if (typeof item === "string" && item.trim()) tripped.push(item.trim());
      }
    }
    const single = toNullableString(metrics.tripped_model ?? metrics.failed_model);
    if (single && !tripped.includes(single)) tripped.push(single);
  }

  if (
    tripped.length === 0 &&
    node.real_gate === REAL_GATE.id &&
    Array.isArray(node.real_models_passed) &&
    node.real_stan_total !== null &&
    node.real_stan_passed !== null &&
    node.real_stan_passed < node.real_stan_total
  ) {
    const passedSet = new Set(node.real_models_passed);
    for (const m of REAL_GATE.requiredModels) {
      if (!passedSet.has(m)) tripped.push(m);
    }
  }

  const reasonLower = (reason ?? "").toLowerCase();
  const outcomeLower = String(metrics?.outcome ?? "").toLowerCase();

  if (node.invariance_passed === 0) {
    return { mode: "invariance_failed", tripped, reason };
  }
  if (node.sbc_passed === 0) {
    return { mode: "sbc_failed", tripped, reason };
  }
  if (
    metrics?.class_floor_broken === true ||
    outcomeLower.includes("class_floor") ||
    reasonLower.includes("class floor") ||
    reasonLower.includes("class_floor")
  ) {
    return { mode: "class_floor_broken", tripped, reason };
  }
  if (
    node.real_stan_total !== null &&
    node.real_stan_total > 0 &&
    node.real_stan_passed !== null &&
    node.real_stan_passed < node.real_stan_total
  ) {
    return { mode: "real_gate_failed", tripped, reason };
  }
  if (node.state === "retracted") {
    return { mode: "retracted", tripped, reason };
  }
  if (node.state === "disputed") {
    return { mode: "disputed", tripped, reason };
  }
  return { mode: "discarded", tripped, reason };
}

/**
 * GET /api/negative-memory
 *
 * Structured cross-lane negative memory automatically derived from failed/discarded/disputed/
 * retracted trials, failed verifier gates (invariance, SBC, real-posterior gate, class floor)
 * and refuted hypothesis notes. Reads are bounded to LIMITS.searchWindow rows.
 */
export const opNegativeMemory: Op = async (ctx, args) => {
  const bad = badIdentifier(args, [], ["lane"]);
  if (bad) return bad;
  const db = ctx.env.DB;
  const lane = toNullableString(args.lane);
  const modeFilter = toNullableString(args.failure_mode);
  const limit = clampLimit(args.limit, 50, LIMITS.nodesLimitMax);
  const offset = clampOffset(args.offset);
  const window = LIMITS.searchWindow;

  const laneSql = lane ? "lane = ? AND " : "";
  const laneParams = lane ? [lane] : [];

  const failureWhere = `(
    decision IN ${sqlIn(FAILED_DECISIONS)}
    OR state IN ${sqlIn(FRONTIER_EXCLUDED_STATES)}
    OR sbc_passed = 0
    OR invariance_passed = 0
    OR (real_stan_total IS NOT NULL AND real_stan_total > 0 AND real_stan_passed IS NOT NULL AND real_stan_passed < real_stan_total)
  )`;

  const [nodeRes, noteRes] = await Promise.all([
    db
      .prepare(
        `SELECT * FROM nodes
         WHERE ${laneSql}${failureWhere}
         ORDER BY created_at DESC, id DESC
         LIMIT ?`
      )
      .bind(...laneParams, window)
      .all<NodeRow>(),
    db
      .prepare(
        `SELECT * FROM notes
         WHERE kind = 'hypothesis' AND state = 'refuted'${lane ? " AND lane = ?" : ""}
         ORDER BY updated_at DESC, id DESC
         LIMIT 50`
      )
      .bind(...laneParams)
      .all<NoteRow>(),
  ]);

  const allEntries: NegativeMemoryEntry[] = [];
  const summaryByMode: Record<string, number> = {};

  for (const row of nodeRes.results ?? []) {
    const node = deserializeNode(row);
    const { mode, tripped, reason } = classifyFailure(node);
    summaryByMode[mode] = (summaryByMode[mode] ?? 0) + 1;
    if (modeFilter && mode !== modeFilter) continue;
    allEntries.push({
      node_id: node.id,
      lane: node.lane,
      parent_id: node.parent_id,
      title: node.title,
      hypothesis: node.hypothesis,
      codex_refs: node.codex_refs,
      failure_mode: mode,
      tripped_models: tripped,
      diagnostic_metric: {
        claimed_speedup: node.claimed_speedup,
        verified_speedup: node.verified_speedup,
        verified_ci_low: node.verified_ci_low,
        real_stan_passed: node.real_stan_passed,
        real_stan_total: node.real_stan_total,
        sbc_passed: node.sbc_passed === null ? null : Boolean(node.sbc_passed),
        invariance_passed: node.invariance_passed === null ? null : Boolean(node.invariance_passed),
        worst_model_ratio: extractWorstModelRatio(node.metrics),
        reason,
      },
      state: node.state,
      decision: node.decision,
      created_at: node.created_at,
    });
  }

  const page = allEntries.slice(offset, offset + limit);
  const refutedHypotheses = (noteRes.results ?? []).map((r) => ({
    id: r.id,
    lane: r.lane ?? null,
    title: r.title,
    body: r.body ?? null,
    state_reason: r.state_reason ?? null,
    node_ids: parseJsonSafe<string[]>(r.node_ids, []),
    updated_at: r.updated_at,
  }));

  return out(200, {
    lane,
    release: REAL_GATE.id,
    entries: page,
    refuted_hypotheses: refutedHypotheses,
    summary_by_mode: summaryByMode,
    total_in_window: allEntries.length,
    window,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, page.length, allEntries.length),
  });
};

// ---------------------------------------------------------------------------
// Multi-objective Pareto frontier
// ---------------------------------------------------------------------------

export interface ParetoPoint {
  node_id: string;
  lane: string;
  title: string | null;
  author: string | null;
  agent_model: string | null;
  state: string;
  frontier_step: boolean;
  verified_speedup: number;
  verified_ci_low: number | null;
  worst_model_ratio: number | null;
  wall_speedup: number | null;
  sbc_passed: boolean | null;
  invariance_passed: boolean | null;
  created_at: string;
}

function wallSpeedupOf(node: NodeRecord): number | null {
  const fromMetrics = node.metrics ? toFiniteNumber(node.metrics.wall_speedup) : null;
  if (fromMetrics !== null && fromMetrics > 0) return fromMetrics;
  if (node.overhead_ratio !== null && node.overhead_ratio > 0) {
    return 1 / node.overhead_ratio;
  }
  return null;
}

/**
 * True iff `a` Pareto-dominates `b`: for every objective present on `b`, `a` has a value >= `b`,
 * and `a` is strictly greater on at least one objective.
 */
function dominates(a: ParetoPoint, b: ParetoPoint): boolean {
  const dims: readonly (keyof Pick<
    ParetoPoint,
    "verified_speedup" | "verified_ci_low" | "worst_model_ratio" | "wall_speedup"
  >)[] = ["verified_speedup", "verified_ci_low", "worst_model_ratio", "wall_speedup"];

  let strictlyBetter = false;
  for (const d of dims) {
    const va = a[d];
    const vb = b[d];
    if (vb === null) {
      if (va !== null) strictlyBetter = true;
      continue;
    }
    if (va === null || va < vb) return false;
    if (va > vb) strictlyBetter = true;
  }
  return strictlyBetter;
}

export function computeParetoFrontier(points: ParetoPoint[]): {
  frontier: ParetoPoint[];
  dominated_count: number;
} {
  const frontier: ParetoPoint[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    let dominated = false;
    for (let j = 0; j < points.length; j++) {
      if (i !== j && dominates(points[j], p)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) frontier.push(p);
  }
  frontier.sort((a, b) => b.verified_speedup - a.verified_speedup || a.node_id.localeCompare(b.node_id));
  return { frontier, dominated_count: points.length - frontier.length };
}

/**
 * GET /api/pareto
 *
 * Multi-objective Pareto frontier over verified passing trials on the active release
 * (objectives: verified_speedup, verified_ci_low, worst_model_ratio, wall_speedup).
 */
export const opPareto: Op = async (ctx, args) => {
  const bad = badIdentifier(args, [], ["lane"]);
  if (bad) return bad;
  const db = ctx.env.DB;
  const lane = toNullableString(args.lane);
  const lanes = lane ? [lane] : [...REAL_GATE.algoLanes];
  const window = LIMITS.searchWindow;

  const laneSql = lane ? "lane = ? AND " : `lane IN ${sqlIn(REAL_GATE.algoLanes)} AND `;
  const params: unknown[] = lane ? [lane, REAL_GATE.yardstick, window] : [REAL_GATE.yardstick, window];

  const res = await db
    .prepare(
      `SELECT * FROM nodes
       WHERE ${laneSql}yardstick = ?
         AND state NOT IN ${sqlIn(FRONTIER_EXCLUDED_STATES)}
         AND (verified = 1 OR state = 'replicated')
         AND verified_speedup IS NOT NULL AND verified_speedup > 0
         AND (sbc_passed IS NULL OR sbc_passed = 1)
         AND (lane <> 'C2' OR invariance_passed IS NULL OR invariance_passed = 1)
       ORDER BY verified_speedup DESC, created_at DESC, id DESC
       LIMIT ?`
    )
    .bind(...params)
    .all<NodeRow>();

  const byLane = new Map<string, ParetoPoint[]>();
  for (const l of lanes) byLane.set(l, []);

  for (const row of res.results ?? []) {
    const node = deserializeNode(row);
    if (node.verified_speedup === null) continue;
    const pt: ParetoPoint = {
      node_id: node.id,
      lane: node.lane,
      title: node.title,
      author: node.author,
      agent_model: node.agent_model,
      state: node.state,
      frontier_step: node.frontier_step,
      verified_speedup: node.verified_speedup,
      verified_ci_low: node.verified_ci_low,
      worst_model_ratio: extractWorstModelRatio(node.metrics),
      wall_speedup: wallSpeedupOf(node),
      sbc_passed: node.sbc_passed === null ? null : Boolean(node.sbc_passed),
      invariance_passed: node.invariance_passed === null ? null : Boolean(node.invariance_passed),
      created_at: node.created_at,
    };
    const arr = byLane.get(node.lane) ?? [];
    arr.push(pt);
    byLane.set(node.lane, arr);
  }

  const outLanes: Record<
    string,
    { frontier: ParetoPoint[]; dominated_count: number; total_considered: number }
  > = {};
  for (const [l, pts] of byLane.entries()) {
    const { frontier, dominated_count } = computeParetoFrontier(pts);
    outLanes[l] = { frontier, dominated_count, total_considered: pts.length };
  }

  return out(200, {
    release: REAL_GATE.id,
    objectives: ["verified_speedup", "verified_ci_low", "worst_model_ratio", "wall_speedup"],
    lanes: outLanes,
  });
};
