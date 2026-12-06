// v3 analytical intelligence routes:
//   - GET /api/pareto             (arena-specific multi-objective Pareto frontier)
//   - GET /api/negative-memory    (structured v3 dead ends & refuted hypotheses)
//   - GET /api/yardstick-fidelity (DuoDiscover noise-filtered exact Kendall's tau)

import type { D1PreparedStatement, NoteRow, Op, SubmissionRecord, SubmissionRow } from "../types.ts";
import {
  ACCESS_CONTRACTS,
  ARENAS,
  type Arena,
  FAILURE_MODES,
  type FailureMode,
  HARDWARE_PROFILES,
  ID_RULE,
  LIMITS,
  SIMPLE_ID_RE,
  V3_RELEASE_ID,
} from "../config.ts";
import {
  clampLimit,
  clampOffset,
  nextOffset,
  out,
  parseJsonSafe,
  toFiniteNumber,
  toNullableBoolInt,
  toNullableString,
} from "../utils.ts";
import {
  aggregateFidelityReports,
  ARENA_SET,
  batchAll,
  computeYardstickFidelity,
  deserializeSubmission,
  FAILURE_MODE_SET,
  type FidelityObservation,
} from "../db.ts";

const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);
const ACCESS_SET = new Set<string>(ACCESS_CONTRACTS);

// ---------------------------------------------------------------------------
// Arena-aware multi-objective Pareto frontier
// ---------------------------------------------------------------------------

interface ObjectiveSpec {
  key: string;
  direction: "max" | "min";
  get: (s: SubmissionRecord) => number | null;
}

const ARENA_OBJECTIVES: Record<Arena, ObjectiveSpec[]> = {
  posterior: [
    { key: "s_standard", direction: "max", get: (s) => s.s_standard ?? s.primary_score ?? s.claimed_primary_score },
    { key: "s_precision", direction: "max", get: (s) => s.s_precision },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
  evidence: [
    { key: "s_standard", direction: "max", get: (s) => s.s_standard ?? s.primary_score ?? s.claimed_primary_score },
    { key: "s_precision", direction: "max", get: (s) => s.s_precision },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
  optimum: [
    { key: "s_standard", direction: "max", get: (s) => s.s_standard ?? s.primary_score ?? s.claimed_primary_score },
    { key: "s_precision", direction: "max", get: (s) => s.s_precision },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
  pde: [
    { key: "s_standard", direction: "max", get: (s) => s.s_standard ?? s.primary_score ?? s.claimed_primary_score },
    { key: "s_precision", direction: "max", get: (s) => s.s_precision },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
  amortized: [
    { key: "primary_score", direction: "min", get: (s) => s.primary_score ?? s.claimed_primary_score },
    { key: "t_train_s", direction: "min", get: (s) => s.t_train_s },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
  sbi: [
    { key: "primary_score", direction: "min", get: (s) => s.primary_score ?? s.claimed_primary_score },
    { key: "t_train_s", direction: "min", get: (s) => s.t_train_s },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
  audit: [
    { key: "tpr_held_out", direction: "max", get: (s) => s.tpr_held_out ?? s.primary_score ?? s.claimed_primary_score },
    { key: "tpr_seen", direction: "max", get: (s) => s.tpr_seen },
    { key: "fpr_ucb_95", direction: "min", get: (s) => s.fpr_ucb_95 },
    { key: "wall_s_median", direction: "min", get: (s) => s.wall_s_median ?? s.claimed_wall_s },
  ],
};

function dominates(a: SubmissionRecord, b: SubmissionRecord, specs: ObjectiveSpec[]): boolean {
  let strictlyBetter = false;
  for (const spec of specs) {
    const va = spec.get(a);
    const vb = spec.get(b);
    if (vb === null) {
      if (va !== null) strictlyBetter = true;
      continue;
    }
    if (va === null) return false;
    if (spec.direction === "max") {
      if (va < vb) return false;
      if (va > vb) strictlyBetter = true;
    } else {
      if (va > vb) return false;
      if (va < vb) strictlyBetter = true;
    }
  }
  return strictlyBetter;
}

export function computePareto(
  records: SubmissionRecord[],
  arena: Arena
): { frontier: SubmissionRecord[]; dominated_count: number; objectives: string[] } {
  const specs = ARENA_OBJECTIVES[arena];
  const frontier: SubmissionRecord[] = [];
  for (let i = 0; i < records.length; i += 1) {
    const p = records[i];
    let dominated = false;
    for (let j = 0; j < records.length; j += 1) {
      if (i !== j && dominates(records[j], p, specs)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) frontier.push(p);
  }
  return {
    frontier,
    dominated_count: records.length - frontier.length,
    objectives: specs.map((s) => `${s.direction}(${s.key})`),
  };
}

/**
 * GET /api/pareto
 * Multi-objective Pareto frontier strictly per `(arena, hardware_profile, suite)`.
 */
export const opPareto: Op = async ({ env }, args) => {
  const db = env.DB;
  const arenaRaw = toNullableString(args.arena);
  const arena = arenaRaw && arenaRaw !== "all" ? (arenaRaw as Arena) : null;
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profileRaw = toNullableString(args.profile ?? args.hardware_profile);
  const profile = profileRaw && profileRaw !== "all" ? profileRaw : null;
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suiteRaw = toNullableString(args.suite);
  const suite = suiteRaw && suiteRaw !== "all" ? suiteRaw : null;
  if (suite && !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }
  const accessRaw = toNullableString(args.access_contract ?? args.access);
  const access = accessRaw && accessRaw !== "all" ? accessRaw : null;
  if (access && !ACCESS_SET.has(access)) {
    return out(400, { error: "invalid_access_contract", allowed: [...ACCESS_CONTRACTS] });
  }

  const certifiedFilter = toNullableBoolInt(args.certified);
  const provenance = toNullableString(args.provenance) ?? "verified";
  if (provenance !== "verified" && provenance !== "all") {
    return out(400, { error: "invalid_provenance", allowed: ["verified", "all"] });
  }

  const buildViewParetoQuery = (a: Arena, p: string, s: string): D1PreparedStatement => {
    const where: string[] = [
      "arena = ?",
      "hardware_profile = ?",
      "suite = ?",
      provenance === "verified" ? "state = 'verified'" : "state NOT IN ('retracted', 'disputed')",
      provenance === "verified" ? "primary_score IS NOT NULL" : "(primary_score IS NOT NULL OR claimed_primary_score IS NOT NULL)",
      "role <> 'negative_control'",
    ];
    const params: unknown[] = [a, p, s];
    if (access) {
      where.push("access_contract = ?");
      params.push(access);
    }
    if (certifiedFilter !== null) {
      where.push("certified = ?");
      params.push(certifiedFilter);
    }
    // Index-backed ordering (zero temp B-tree sort):
    //   - verified: uses idx_submissions_board_desc / idx_submissions_board_asc directly
    //   - all: uses idx_submissions_progression (backwards scan on created_at DESC, id DESC) to bound candidates
    const orderClause =
      provenance === "verified"
        ? a === "amortized" || a === "sbi"
          ? "ORDER BY primary_score ASC, wall_s_median ASC"
          : "ORDER BY primary_score DESC, s_precision DESC, s_exploratory DESC, wall_s_median ASC"
        : "ORDER BY created_at DESC, id DESC";
    return db
      .prepare(
        `SELECT * FROM submissions
         WHERE ${where.join(" AND ")}
         ${orderClause}
         LIMIT ?`
      )
      .bind(...params, LIMITS.paretoWindow + 1);
  };

  let targetViews: Array<{ arena: Arena; hardware_profile: string; suite: string }>;
  if (arena && profile && suite) {
    targetViews = [{ arena: arena as Arena, hardware_profile: profile, suite }];
  } else {
    const vw: string[] = ["total_submissions > 0"];
    const vp: unknown[] = [];
    if (arena) {
      vw.push("arena = ?");
      vp.push(arena);
    }
    if (profile) {
      vw.push("hardware_profile = ?");
      vp.push(profile);
    }
    if (suite) {
      vw.push("suite = ?");
      vp.push(suite);
    }
    const viewRes = await db
      .prepare(
        `SELECT arena, hardware_profile, suite FROM view_stats
         WHERE ${vw.join(" AND ")}
         ORDER BY arena ASC, hardware_profile ASC, suite ASC
         LIMIT ?`
      )
      .bind(...vp, LIMITS.overviewViewsMax)
      .all<{ arena: Arena; hardware_profile: string; suite: string }>();
    targetViews = viewRes.results ?? [];
  }

  const rowBatches = targetViews.length
    ? await batchAll<SubmissionRow>(
        db,
        targetViews.map((v) => buildViewParetoQuery(v.arena, v.hardware_profile, v.suite))
      )
    : [];

  const views = [];
  for (let i = 0; i < targetViews.length; i += 1) {
    const v = targetViews[i];
    const rawRows = rowBatches[i] ?? [];
    if (rawRows.length === 0) continue;
    const truncated = rawRows.length > LIMITS.paretoWindow;
    const rows = (truncated ? rawRows.slice(0, LIMITS.paretoWindow) : rawRows).map((r) => deserializeSubmission(r));
    const { frontier, dominated_count, objectives } = computePareto(rows, v.arena);
    views.push({
      arena: v.arena,
      hardware_profile: v.hardware_profile,
      suite: v.suite,
      objectives,
      total_considered: rows.length,
      truncated,
      window_cap: LIMITS.paretoWindow,
      dominated_count,
      frontier,
    });
  }

  return out(200, {
    release_id: V3_RELEASE_ID,
    views,
  });
};

// ---------------------------------------------------------------------------
// Structured v3 Negative Memory
// ---------------------------------------------------------------------------

function extractFailureReason(sub: SubmissionRecord): { reason: string | null; source: "verifier" | "author" | null } {
  const stateReason = toNullableString(sub.state_reason);
  if (stateReason) {
    if (sub.state_reason_source === "author" || sub.state_reason_source === "verifier") {
      return { reason: stateReason, source: sub.state_reason_source };
    }
    const byAuthor = Boolean(sub.state_by && sub.state_by.toLowerCase() === sub.author.toLowerCase() && sub.state === "retracted");
    return { reason: stateReason, source: byAuthor ? "author" : "verifier" };
  }
  const verifierMetricReason =
    typeof sub.metrics?.error === "string" ? toNullableString(sub.metrics.error) : null;
  if (verifierMetricReason) return { reason: verifierMetricReason, source: "verifier" };
  const authorReason =
    typeof sub.claimed_metrics?.error === "string" ? toNullableString(sub.claimed_metrics.error) : null;
  if (authorReason) return { reason: authorReason, source: "author" };
  return { reason: null, source: null };
}

function inferFailureMode(sub: SubmissionRecord, reasonText: string | null): FailureMode | null {
  if (sub.failure_mode && FAILURE_MODE_SET.has(sub.failure_mode)) return sub.failure_mode;
  if (sub.state === "retracted") return "retracted";
  if (sub.cert_violations !== null && sub.cert_violations > 0) return "cert_violation";
  if (sub.arena === "audit" && sub.fpr_ucb_95 !== null && sub.fpr_ucb_95 > 0.05) return "fpr_exceeded";
  if (sub.decision === "discard_invalid") return "invalid";
  if (sub.state === "disputed") return "disputed";
  const reason = (reasonText ?? "").toLowerCase();
  if (reason.includes("oom") || reason.includes("out of memory")) return "oom";
  if (reason.includes("timeout")) return "timeout";
  if (reason.includes("mode") || reason.includes("collapse")) return "mode_collapse";
  if (reason.includes("fp64")) return "fp64_diff_failed";
  if (reason.includes("boundary")) return "boundary_failed";
  return null;
}

/**
 * GET /api/negative-memory
 * Structured dead-end memory across failed/disputed/retracted/discarded v3 submissions + refuted hypotheses.
 */
export const opNegativeMemory: Op = async ({ env }, args) => {
  const db = env.DB;
  const arenaRaw = toNullableString(args.arena);
  const arena = arenaRaw && arenaRaw !== "all" ? arenaRaw : null;
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profileRaw = toNullableString(args.profile ?? args.hardware_profile);
  const profile = profileRaw && profileRaw !== "all" ? profileRaw : null;
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suiteRaw = toNullableString(args.suite);
  const suite = suiteRaw && suiteRaw !== "all" ? suiteRaw : null;
  const modeFilter = toNullableString(args.failure_mode);
  if (modeFilter && !FAILURE_MODE_SET.has(modeFilter)) {
    return out(400, { error: "invalid_failure_mode", allowed: [...FAILURE_MODES] });
  }

  const limit = clampLimit(args.limit, 50, LIMITS.submissionsLimitMax);
  const offset = clampOffset(args.offset);

  const subWhere = [
    `(state IN ('disputed', 'retracted')
      OR decision IN ('discard_failed', 'discard_invalid', 'discard_no_gain')
      OR failure_mode IS NOT NULL
      OR (cert_violations IS NOT NULL AND cert_violations > 0))`,
  ];
  const subParams: unknown[] = [];
  if (arena) {
    subWhere.push("arena = ?");
    subParams.push(arena);
  }
  if (profile) {
    subWhere.push("hardware_profile = ?");
    subParams.push(profile);
  }
  if (suite) {
    subWhere.push("suite = ?");
    subParams.push(suite);
  }

  const noteWhere = ["kind = 'hypothesis'", "state = 'refuted'"];
  const noteParams: unknown[] = [];
  if (arena) {
    noteWhere.push("arena = ?");
    noteParams.push(arena);
  }
  if (profile) {
    noteWhere.push("hardware_profile = ?");
    noteParams.push(profile);
  }
  if (suite) {
    noteWhere.push("suite = ?");
    noteParams.push(suite);
  }

  const [subRows, noteRows] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(
        `SELECT * FROM submissions
         WHERE ${subWhere.join(" AND ")}
         ORDER BY created_at DESC, id DESC
         LIMIT ?`
      )
      .bind(...subParams, LIMITS.searchWindow),
    db
      .prepare(
        `SELECT * FROM notes
         WHERE ${noteWhere.join(" AND ")}
         ORDER BY updated_at DESC, id DESC
         LIMIT 50`
      )
      .bind(...noteParams),
  ]);

  const summaryByMode: Record<string, number> = {};
  const entries: Record<string, unknown>[] = [];

  for (const row of subRows as unknown as SubmissionRow[]) {
    const sub = deserializeSubmission(row);
    const { reason, source: reasonSource } = extractFailureReason(sub);
    const mode = inferFailureMode(sub, reason);
    const modeKey = mode ?? "unspecified";
    summaryByMode[modeKey] = (summaryByMode[modeKey] ?? 0) + 1;
    if (modeFilter && mode !== modeFilter) continue;
    entries.push({
      submission_id: sub.id,
      arena: sub.arena,
      hardware_profile: sub.hardware_profile,
      suite: sub.suite,
      method: sub.method,
      method_family: sub.method_family,
      role: sub.role,
      method_summary: sub.method_summary,
      delta_summary: sub.delta_summary,
      hypothesis: sub.hypothesis,
      failure_mode: mode,
      state: sub.state,
      decision: sub.decision,
      reason,
      reason_source: reasonSource,
      claimed_primary_score: sub.claimed_primary_score,
      primary_score: sub.primary_score,
      cert_violations: sub.cert_violations,
      fpr_ucb_95: sub.fpr_ucb_95,
      codex_refs: sub.codex_refs,
      author: sub.author,
      created_at: sub.created_at,
    });
  }

  const page = entries.slice(offset, offset + limit);
  const refutedHypotheses = (noteRows as unknown as NoteRow[]).map((r) => ({
    id: r.id,
    arena: r.arena ?? null,
    hardware_profile: r.hardware_profile ?? null,
    suite: r.suite ?? null,
    title: r.title,
    body: r.body ?? null,
    state_reason: r.state_reason ?? null,
    submission_ids: parseJsonSafe<string[]>(r.submission_ids, []),
    author: r.author,
    updated_at: r.updated_at,
  }));

  return out(200, {
    release_id: V3_RELEASE_ID,
    filters: { arena, hardware_profile: profile, suite, failure_mode: modeFilter },
    entries: page,
    refuted_hypotheses: refutedHypotheses,
    summary_by_mode: summaryByMode,
    total_in_window: entries.length,
    window: LIMITS.searchWindow,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, page.length, entries.length),
  });
};

// ---------------------------------------------------------------------------
// DuoDiscover Two-Loop Yardstick Fidelity (noise-filtered Kendall's tau)
// ---------------------------------------------------------------------------

/**
 * GET /api/yardstick-fidelity
 * Measures whether author-side claimed scores track independent verifier-owned scores,
 * filtering out pairs inside the quadrature noise floor `2 * sqrt(se_i^2 + se_j^2)`.
 */
export const opYardstickFidelity: Op = async ({ env }, args) => {
  const db = env.DB;
  const arenaRaw = toNullableString(args.arena);
  const arena = arenaRaw && arenaRaw !== "all" ? arenaRaw : null;
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profileRaw = toNullableString(args.profile ?? args.hardware_profile);
  const profile = profileRaw && profileRaw !== "all" ? profileRaw : null;
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suiteRaw = toNullableString(args.suite);
  const suite = suiteRaw && suiteRaw !== "all" ? suiteRaw : null;

  const where = [
    "state = 'verified'",
    "claimed_primary_score IS NOT NULL",
    "primary_score IS NOT NULL",
  ];
  const params: unknown[] = [];
  if (arena) {
    where.push("arena = ?");
    params.push(arena);
  }
  if (profile) {
    where.push("hardware_profile = ?");
    params.push(profile);
  }
  if (suite) {
    where.push("suite = ?");
    params.push(suite);
  }

  const res = await db
    .prepare(
      `SELECT id, arena, hardware_profile, suite, claimed_primary_score, primary_score, score_se
       FROM submissions
       WHERE ${where.join(" AND ")}
       ORDER BY created_at DESC, id DESC
       LIMIT ?`
    )
    .bind(...params, LIMITS.yardstickWindow)
    .all<{
      id: string;
      arena: Arena;
      hardware_profile: string;
      suite: string;
      claimed_primary_score: number;
      primary_score: number;
      score_se: number | null;
    }>();

  const rows = res.results ?? [];
  const byView = new Map<string, { arena: Arena; hardware_profile: string; suite: string; obs: FidelityObservation[] }>();

  for (const r of rows) {
    const obs: FidelityObservation = {
      id: r.id,
      claimed_score: Number(r.claimed_primary_score),
      verified_score: Number(r.primary_score),
      score_se: toFiniteNumber(r.score_se) ?? 0,
    };
    const key = `${r.arena}::${r.hardware_profile}::${r.suite}`;
    const bucket = byView.get(key) ?? {
      arena: r.arena,
      hardware_profile: r.hardware_profile,
      suite: r.suite,
      obs: [],
    };
    bucket.obs.push(obs);
    byView.set(key, bucket);
  }

  const views = [...byView.values()]
    .sort((a, b) =>
      a.arena.localeCompare(b.arena) ||
      a.hardware_profile.localeCompare(b.hardware_profile) ||
      a.suite.localeCompare(b.suite)
    )
    .map((v) => ({
      arena: v.arena,
      hardware_profile: v.hardware_profile,
      suite: v.suite,
      ...computeYardstickFidelity(v.obs),
    }));

  return out(200, {
    release_id: V3_RELEASE_ID,
    filters: { arena, hardware_profile: profile, suite },
    overall: aggregateFidelityReports(views),
    views,
  });
};
