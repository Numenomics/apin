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
import { deserializeNode, sqlIn, sqlStepEligible } from "../db.ts";

export type FailureMode =
  | "invariance_failed"
  | "sbc_failed"
  | "class_floor_broken"
  | "real_gate_failed"
  | "disputed"
  | "retracted"
  | "discarded";

const FAILED_EXACT_DECISIONS = ["fail", "crash", "error", "reject"] as const;

interface NodeWithVerifierRow extends NodeRow {
  vq_result?: string | null;
  vq_result_json?: string | null;
  vq_verifier?: string | null;
}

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
  const byModel = metrics.per_model_ratio ?? metrics.by_model_ratio ?? metrics.model_ratios ?? metrics.by_model;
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

function extractWallSpeedup(metrics: Record<string, unknown> | null): number | null {
  if (!metrics) return null;
  const ws = toFiniteNumber(metrics.wall_speedup);
  return ws !== null && ws > 0 ? ws : null;
}

function extractReason(
  verifierMetrics: Record<string, unknown> | null,
  authorMetrics: Record<string, unknown> | null,
  stateReason: string | null
): string | null {
  const vReason = verifierMetrics
    ? toNullableString(
        verifierMetrics.reason ?? verifierMetrics.failure_reason ?? verifierMetrics.outcome_reason ?? verifierMetrics.error
      )
    : null;
  if (vReason) return vReason;
  if (stateReason) return stateReason;
  const aReason = authorMetrics
    ? toNullableString(
        authorMetrics.reason ?? authorMetrics.failure_reason ?? authorMetrics.outcome_reason ?? authorMetrics.error
      )
    : null;
  return aReason ?? null;
}

function collectTrippedModels(
  node: NodeRecord,
  verifierMetrics: Record<string, unknown> | null,
  authorMetrics: Record<string, unknown> | null
): string[] {
  const tripped: string[] = [];
  const add = (m: unknown) => {
    if (typeof m === "string" && m.trim() && !tripped.includes(m.trim())) tripped.push(m.trim());
  };

  for (const src of [verifierMetrics, authorMetrics]) {
    if (!src) continue;
    const explicit = src.tripped_models ?? src.failed_models ?? src.floor_violated_models;
    if (Array.isArray(explicit)) explicit.forEach(add);
    add(src.tripped_model ?? src.failed_model);
    if (tripped.length > 0) break;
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
      if (!passedSet.has(m)) add(m);
    }
  }

  return tripped;
}

function mapExplicitOutcome(outcomeLower: string): FailureMode | null {
  if (outcomeLower === "kernel_failed" || outcomeLower === "invariance_failed") return "invariance_failed";
  if (outcomeLower === "sbc_failed") return "sbc_failed";
  if (outcomeLower === "floor_violation" || outcomeLower.includes("class_floor")) return "class_floor_broken";
  if (outcomeLower === "failed_bias" || outcomeLower === "unproven" || outcomeLower === "real_gate_failed") {
    return "real_gate_failed";
  }
  if (
    outcomeLower === "invalid" ||
    outcomeLower === "crash" ||
    outcomeLower === "error" ||
    outcomeLower === "timeout" ||
    outcomeLower === "budget_exceeded"
  ) {
    return "discarded";
  }
  return null;
}

function classifyFailure(
  node: NodeRecord,
  verifierMetrics: Record<string, unknown> | null
): { mode: FailureMode; tripped: string[]; reason: string | null } {
  const authorMetrics = node.metrics;
  const primary = verifierMetrics ?? authorMetrics;
  const reason = extractReason(verifierMetrics, authorMetrics, node.state_reason);
  const tripped = collectTrippedModels(node, verifierMetrics, authorMetrics);

  const reasonLower = (reason ?? "").toLowerCase();
  const verifierOutcome = String(verifierMetrics?.outcome ?? "").toLowerCase();
  const authorOutcome = String(authorMetrics?.outcome ?? "").toLowerCase();
  const decisionLower = String(node.decision ?? "").toLowerCase();

  // 1. Independent verifier outcome & verdict columns take precedence when present.
  const mappedVerifierOutcome = mapExplicitOutcome(verifierOutcome);
  if (mappedVerifierOutcome) return { mode: mappedVerifierOutcome, tripped, reason };
  if (node.invariance_passed === 0) return { mode: "invariance_failed", tripped, reason };
  if (node.sbc_passed === 0) return { mode: "sbc_failed", tripped, reason };
  if (verifierMetrics?.class_floor_broken === true || verifierMetrics?.floor_violated === true) {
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

  // 2. Author trial_payload() explicit outcome BEFORE boolean fallback flags (S2).
  const mappedAuthorOutcome = mapExplicitOutcome(authorOutcome);
  if (mappedAuthorOutcome) return { mode: mappedAuthorOutcome, tripped, reason };

  // 3. Fallback flags & decision / state when no explicit outcome was recorded.
  if (
    primary?.class_floor_broken === true ||
    primary?.floor_violated === true ||
    reasonLower.includes("class floor") ||
    reasonLower.includes("class_floor")
  ) {
    return { mode: "class_floor_broken", tripped, reason };
  }
  if (primary?.invariance_passed === false) return { mode: "invariance_failed", tripped, reason };
  if (primary?.sbc_passed === false) return { mode: "sbc_failed", tripped, reason };
  if (decisionLower === "discard_gate") return { mode: "real_gate_failed", tripped, reason };
  if (node.state === "retracted") return { mode: "retracted", tripped, reason };
  if (node.state === "disputed") return { mode: "disputed", tripped, reason };
  return { mode: "discarded", tripped, reason };
}

/**
 * GET /api/negative-memory
 *
 * Structured cross-lane negative memory derived from failed/discarded/disputed/retracted trials
 * (including `discard_gate`, `discard_invalid`, `discard_no_gain`, `discard_error`), failed
 * verifier gates, and refuted hypothesis notes. Reads are bounded to LIMITS.searchWindow rows.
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

  const laneSql = lane ? "n.lane = ? AND " : "";
  const laneParams = lane ? [lane] : [];

  const failureWhere = `(
    n.decision LIKE 'discard%'
    OR n.decision IN ${sqlIn(FAILED_EXACT_DECISIONS)}
    OR n.state IN ${sqlIn(FRONTIER_EXCLUDED_STATES)}
    OR n.sbc_passed = 0
    OR n.invariance_passed = 0
    OR (n.real_stan_total IS NOT NULL AND n.real_stan_total > 0 AND n.real_stan_passed IS NOT NULL AND n.real_stan_passed < n.real_stan_total)
  )`;

  const [nodeRes, noteRes] = await Promise.all([
    db
      .prepare(
        `SELECT n.*, q.result AS vq_result, q.result_json AS vq_result_json, q.verifier AS vq_verifier
         FROM nodes AS n
         LEFT JOIN verify_queue AS q
           ON q.node_id = n.id
          AND q.status = 'done'
          AND (
            (n.real_gate_by IS NOT NULL AND q.verifier = n.real_gate_by)
            OR (
              n.real_gate_by IS NULL
              AND n.state = 'disputed'
              AND q.result = 'fail'
              AND q.verifier = n.state_by
              AND q.updated_at = n.state_at
            )
          )
         WHERE ${laneSql}${failureWhere}
         ORDER BY n.created_at DESC, n.id DESC
         LIMIT ?`
      )
      .bind(...laneParams, window)
      .all<NodeWithVerifierRow>(),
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
    const verifierMetrics = parseJsonSafe<Record<string, unknown> | null>(row.vq_result_json, null);
    const { mode, tripped, reason } = classifyFailure(node, verifierMetrics);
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
        worst_model_ratio: extractWorstModelRatio(verifierMetrics ?? node.metrics),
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
 * Multi-objective Pareto frontier over gate-eligible verified passing trials on the active release.
 * Shares `sqlStepEligible("n.")` with the frontier so incomplete/failing verdicts (missing models,
 * missing eval_digest/panel_version, failed SBC/invariance, or verified_ci_low <= 1.0) are excluded.
 * Secondary objectives (`worst_model_ratio`, `wall_speedup`) are read strictly from verifier-owned
 * `verify_queue.result_json`, never from author-submitted `nodes.metrics_json`.
 */
export const opPareto: Op = async (ctx, args) => {
  const bad = badIdentifier(args, [], ["lane"]);
  if (bad) return bad;
  const db = ctx.env.DB;
  const lane = toNullableString(args.lane);
  const lanes = lane ? [lane] : [...REAL_GATE.algoLanes];
  const window = LIMITS.searchWindow;

  const laneSql = lane ? "n.lane = ? AND " : "";
  const params: unknown[] = lane ? [lane, window] : [window];

  const res = await db
    .prepare(
      `SELECT n.*, q.result AS vq_result, q.result_json AS vq_result_json, q.verifier AS vq_verifier
       FROM nodes AS n
       LEFT JOIN verify_queue AS q
         ON q.node_id = n.id
        AND q.status = 'done'
        AND q.result = 'pass'
        AND n.real_gate_by IS NOT NULL
        AND q.verifier = n.real_gate_by
       WHERE ${laneSql}${sqlStepEligible("n.")}
       ORDER BY n.verified_speedup DESC, n.created_at DESC, n.id DESC
       LIMIT ?`
    )
    .bind(...params)
    .all<NodeWithVerifierRow>();

  const byLane = new Map<string, ParetoPoint[]>();
  for (const l of lanes) byLane.set(l, []);

  for (const row of res.results ?? []) {
    const node = deserializeNode(row);
    if (node.verified_speedup === null) continue;
    // Use verify_queue.result_json only when it belongs to the current verdict (S12)
    let verifierMetrics = parseJsonSafe<Record<string, unknown> | null>(row.vq_result_json, null);
    if (verifierMetrics) {
      const mDigest = toNullableString(verifierMetrics.eval_digest);
      const mSpeedup = toFiniteNumber(verifierMetrics.raw_speedup);
      if (
        (mDigest !== null && node.eval_digest !== null && mDigest !== node.eval_digest) ||
        (mSpeedup !== null && Math.abs(mSpeedup - node.verified_speedup) > 1e-4 * Math.max(1, Math.abs(node.verified_speedup)))
      ) {
        verifierMetrics = null;
      }
    }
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
      worst_model_ratio: extractWorstModelRatio(verifierMetrics),
      wall_speedup: extractWallSpeedup(verifierMetrics),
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
    ci_low_threshold: 1.0,
    objectives: ["verified_speedup", "verified_ci_low", "worst_model_ratio", "wall_speedup"],
    lanes: outLanes,
  });
};
