// v3 analytical intelligence routes:
//   - GET /api/pareto             (arena-specific multi-objective Pareto frontier)
//   - GET /api/negative-memory    (structured v3 dead ends & refuted hypotheses)
//   - GET /api/yardstick-fidelity (DuoDiscover noise-filtered exact Kendall's tau)

import type { ClaimRow, D1PreparedStatement, NoteRow, Op, SubmissionRecord, SubmissionRow, ViewStatRow } from "../types.ts";
import {
  ACCESS_CONTRACTS,
  ARENAS,
  type Arena,
  ARENA_RANKING,
  FAILURE_MODES,
  type FailureMode,
  FEATURED_ROUND,
  FRONTIER_BOARDS,
  HARDWARE_PROFILES,
  ID_RULE,
  isArchivedSuite,
  isOpenEndedView,
  LIMITS,
  PRIORITY_TRACKS,
  SIMPLE_ID_RE,
  V3_RELEASE_ID,
} from "../config.ts";
import {
  clampLimit,
  clampOffset,
  nextOffset,
  nowIso,
  out,
  parseJsonSafe,
  placeholders,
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
  orderSqlFor,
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

// ---------------------------------------------------------------------------
// Featured Round spotlight (autoprize-style single focal challenge)
// ---------------------------------------------------------------------------

/**
 * GET /api/featured
 * Returns the active featured round, live standings (top 5), baseline comparison,
 * view stats, and active claims for the spotlight view. Strictly bounded.
 */
export const opFeatured: Op = async ({ env }) => {
  const db = env.DB;
  const now = nowIso();
  const { arena, hardware_profile: profile, suite } = FEATURED_ROUND;
  const ranking = ARENA_RANKING[arena];
  const orderClause = orderSqlFor(arena, false, suite);

  const boardSuites = FRONTIER_BOARDS.map((b) => b.suite);
  const boardStmts: D1PreparedStatement[] = [
    db
      .prepare(
        `SELECT suite, verified_submissions
         FROM view_stats
         WHERE arena = ? AND hardware_profile = ? AND suite IN (${placeholders(boardSuites.length)})`
      )
      .bind(arena, profile, ...boardSuites),
  ];
  for (const b of FRONTIER_BOARDS) {
    const boardOrderClause = orderSqlFor(arena, false, b.suite);
    boardStmts.push(
      db
        .prepare(
          `SELECT id, method, author, COALESCE(NULLIF(agent_model, ''), NULLIF(model_id, '')) AS agent_model,
                  verification_tier, primary_score, s_standard, wall_s_median, verified_at
           FROM submissions
           WHERE arena = ? AND hardware_profile = ? AND suite = ?
             AND state = 'verified' AND primary_score IS NOT NULL AND role <> 'negative_control'
           ${boardOrderClause}
           LIMIT 1`
        )
        .bind(arena, profile, b.suite),
      db
        .prepare(
          `SELECT id, method, verification_tier, primary_score, s_standard, wall_s_median
           FROM submissions
           WHERE arena = ? AND hardware_profile = ? AND suite = ?
             AND state = 'verified' AND role = 'baseline' AND primary_score IS NOT NULL
           ${boardOrderClause}
           LIMIT 1`
        )
        .bind(arena, profile, b.suite),
      db
        .prepare(
          `SELECT id, method, author, verification_tier, primary_score, s_standard, wall_s_median, created_at, verified_at, delta_summary
           FROM submissions
           WHERE arena = ? AND hardware_profile = ? AND suite = ?
             AND state = 'verified' AND frontier_step = 1 AND primary_score IS NOT NULL
           ORDER BY created_at ASC, id ASC
           LIMIT 30`
        )
        .bind(arena, profile, b.suite)
    );
  }

  const allRows = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare("SELECT * FROM view_stats WHERE arena = ? AND hardware_profile = ? AND suite = ?")
      .bind(arena, profile, suite),
    db
      .prepare(
        `SELECT * FROM submissions
         WHERE arena = ? AND hardware_profile = ? AND suite = ?
           AND state = 'verified' AND primary_score IS NOT NULL AND role <> 'negative_control'
         ${orderClause}
         LIMIT 5`
      )
      .bind(arena, profile, suite),
    db
      .prepare(
        `SELECT * FROM submissions
         WHERE arena = ? AND hardware_profile = ? AND suite = ?
           AND state = 'verified' AND role = 'baseline' AND primary_score IS NOT NULL
         ${orderClause}
         LIMIT 1`
      )
      .bind(arena, profile, suite),
    db
      .prepare(
        `SELECT id, task_id, arena, hardware_profile, suite, agent, summary, expires_at, created_at
         FROM claims
         WHERE status = 'active' AND expires_at > ? AND arena = ?
           AND (hardware_profile IS NULL OR hardware_profile = ?)
           AND (suite IS NULL OR suite = ?)
         ORDER BY created_at DESC
         LIMIT 20`
      )
      .bind(now, arena, profile, suite),
    db
      .prepare(
        `SELECT COUNT(*) AS cnt
         FROM claims
         WHERE status = 'active' AND expires_at > ? AND arena = ?
           AND (hardware_profile IS NULL OR hardware_profile = ?)
           AND (suite IS NULL OR suite = ?)`
      )
      .bind(now, arena, profile, suite),
    ...boardStmts,
  ]);

  const [statRows, topRows, baselineRows, claimRows, claimCountRows, boardStatRows, ...perBoardRows] = allRows;

  const verifiedCountBySuite = new Map<string, number>();
  for (const r of boardStatRows) {
    verifiedCountBySuite.set(String(r.suite), Number(r.verified_submissions ?? 0));
  }

  const boards = FRONTIER_BOARDS.map((b, idx) => {
    const leaderRow = perBoardRows[idx * 3]?.[0] ?? null;
    const baseRow = perBoardRows[idx * 3 + 1]?.[0] ?? null;
    const stepRows = perBoardRows[idx * 3 + 2] ?? [];
    return {
      suite: b.suite,
      case_id: b.case_id,
      label: b.label,
      glyph: b.glyph,
      is_generalist: Boolean(b.is_generalist),
      open_ended: true as const,
      verified_count: verifiedCountBySuite.get(b.suite) ?? 0,
      leader: leaderRow
        ? {
            id: String(leaderRow.id),
            method: String(leaderRow.method),
            author: String(leaderRow.author),
            agent_model: (leaderRow.agent_model as string | null) ?? null,
            verification_tier: toNullableString(leaderRow.verification_tier) ?? "official",
            primary_score: toFiniteNumber(leaderRow.primary_score),
            s_standard: toFiniteNumber(leaderRow.s_standard),
            wall_s_median: toFiniteNumber(leaderRow.wall_s_median),
            verified_at: (leaderRow.verified_at as string | null) ?? null,
          }
        : null,
      baseline: baseRow
        ? {
            id: String(baseRow.id),
            method: String(baseRow.method),
            verification_tier: toNullableString(baseRow.verification_tier) ?? "official",
            primary_score: toFiniteNumber(baseRow.primary_score),
            s_standard: toFiniteNumber(baseRow.s_standard),
            wall_s_median: toFiniteNumber(baseRow.wall_s_median),
          }
        : null,
      steps: stepRows.map((r) => ({
        id: String(r.id),
        method: String(r.method),
        author: String(r.author),
        verification_tier: toNullableString(r.verification_tier) ?? "official",
        primary_score: toFiniteNumber(r.primary_score),
        s_standard: toFiniteNumber(r.s_standard),
        wall_s_median: toFiniteNumber(r.wall_s_median),
        created_at: String(r.created_at),
        verified_at: (r.verified_at as string | null) ?? null,
        delta_summary: (r.delta_summary as string | null) ?? null,
      })),
    };
  });

  const stat = (statRows[0] as unknown as ViewStatRow | undefined) ?? null;
  const top = (topRows as unknown as SubmissionRow[]).map((r) => deserializeSubmission(r));
  const baseline = baselineRows[0] ? deserializeSubmission(baselineRows[0] as unknown as SubmissionRow) : null;
  const leader = top[0] ?? null;
  const activeClaimCount = Number((claimCountRows[0] as { cnt?: number } | undefined)?.cnt ?? claimRows.length);

  return out(200, {
    release_id: V3_RELEASE_ID,
    round: FEATURED_ROUND,
    ranking,
    stats: {
      total_submissions: Number(stat?.total_submissions ?? 0),
      verified_submissions: Number(stat?.verified_submissions ?? 0),
      claimed_submissions: Number(stat?.claimed_submissions ?? 0),
      frontier_steps: Number(stat?.frontier_steps ?? 0),
      active_claims: activeClaimCount,
    },
    leader,
    baseline,
    top,
    active_claims: claimRows,
    boards,
  });
};

// ---------------------------------------------------------------------------
// Community Contributors & Disclosed Agent Standings (Supers-style relay stats)
// ---------------------------------------------------------------------------

/**
 * GET /api/contributors
 * All submissions in scope and recent notes feed the contributor leaderboard
 * (verified runs, frontier advances, lead minutes, negative memory, disclosed agents)
 * plus disclosed agent/model standings.
 */
export const opContributors: Op = async ({ env }, args) => {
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
  const limit = clampLimit(args.limit, 50, 100);
  const excludeArchived = toNullableBoolInt(args.exclude_archived) === 1;

  const subWhere: string[] = ["state <> 'retracted'"];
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

  const noteWhere: string[] = ["1 = 1"];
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

  const attemptWhere: string[] = ["outcome = 'dead_end'"];
  const attemptParams: unknown[] = [];
  if (arena) {
    attemptWhere.push("arena = ?");
    attemptParams.push(arena);
  }
  if (suite) {
    attemptWhere.push("suite = ?");
    attemptParams.push(suite);
  }

  const [subRows, noteRows, attemptRows] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(
        `SELECT id, arena, hardware_profile, suite, author, author_tier, role,
                COALESCE(NULLIF(agent_model, ''), NULLIF(model_id, '')) AS resolved_agent,
                state, decision, failure_mode, frontier_step, primary_score, verified_at, created_at,
                s_standard, s_precision, s_exploratory, wall_s_median, COALESCE(cert_violations, 0) AS violations
         FROM submissions
         WHERE ${subWhere.join(" AND ")}
         ORDER BY created_at DESC, id DESC`
      )
      .bind(...subParams),
    db
      .prepare(
        `SELECT author, kind, state, created_at
         FROM notes
         WHERE ${noteWhere.join(" AND ")}
         ORDER BY created_at DESC
         LIMIT 200`
      )
      .bind(...noteParams),
    db
      .prepare(
        `SELECT author, NULLIF(model_id, '') AS model_id, submission_id, suite, created_at
         FROM attempts
         WHERE ${attemptWhere.join(" AND ")}
         ORDER BY created_at DESC
         LIMIT 500`
      )
      .bind(...attemptParams),
  ]);

  interface Solutions {
    viable_solutions: number;
    frontier_solutions: number;
    flagship_score: number | null;
  }
  const emptySolutions = (): Solutions => ({ viable_solutions: 0, frontier_solutions: 0, flagship_score: null });

  interface ContribAcc extends Solutions {
    handle: string;
    author_tier: string;
    total_submissions: number;
    verified_submissions: number;
    claimed_submissions: number;
    frontier_steps: number;
    negative_results: number;
    notes_count: number;
    lead_minutes: number;
    longest_reign_minutes: number;
    agents: Set<string>;
    arenas: Set<string>;
    first_seen_at: string;
    latest_at: string;
  }

  interface AgentAcc extends Solutions {
    agent_model: string;
    submissions: number;
    verified: number;
    claimed: number;
    frontier_steps: number;
    contributors: Set<string>;
  }

  const contribs = new Map<string, ContribAcc>();
  const agents = new Map<string, AgentAcc>();
  interface Entry {
    contributor: ContribAcc;
    agent: AgentAcc;
    row: Record<string, unknown>;
    score: number;
    ts: number;
  }
  const verifiedByView = new Map<string, { arena: Arena; suite: string; entries: Entry[] }>();

  const ensureContrib = (handle: string, tier: string, ts: string): ContribAcc => {
    let acc = contribs.get(handle);
    if (!acc) {
      acc = {
        ...emptySolutions(),
        handle,
        author_tier: tier,
        total_submissions: 0,
        verified_submissions: 0,
        claimed_submissions: 0,
        frontier_steps: 0,
        negative_results: 0,
        notes_count: 0,
        lead_minutes: 0,
        longest_reign_minutes: 0,
        agents: new Set<string>(),
        arenas: new Set<string>(),
        first_seen_at: ts,
        latest_at: ts,
      };
      contribs.set(handle, acc);
    }
    if (ts < acc.first_seen_at) acc.first_seen_at = ts;
    if (ts > acc.latest_at) acc.latest_at = ts;
    return acc;
  };

  const negSubIds = new Set<string>();
  for (const r of subRows) {
    if (excludeArchived && isArchivedSuite(String(r.suite ?? ""))) continue;
    const handle = String(r.author);
    const tier = String(r.author_tier ?? "contributor");
    const ts = String(r.created_at ?? "");
    const acc = ensureContrib(handle, tier, ts);
    acc.total_submissions += 1;
    acc.arenas.add(String(r.arena));
    const isVerified = String(r.state) === "verified";
    const isClaimed = String(r.state) === "claimed" || String(r.state) === "needs-verification";
    const isStep = Number(r.frontier_step) === 1;
    if (isVerified) acc.verified_submissions += 1;
    if (isClaimed) acc.claimed_submissions += 1;
    if (isStep) acc.frontier_steps += 1;
    const dec = String(r.decision ?? "");
    if (dec.startsWith("discard_") || r.failure_mode) {
      acc.negative_results += 1;
      negSubIds.add(String(r.id));
    }

    const agentLabel = toNullableString(r.resolved_agent) ?? "undisclosed";
    if (agentLabel !== "undisclosed") {
      acc.agents.add(agentLabel);
    }
    let ag = agents.get(agentLabel);
    if (!ag) {
      ag = { ...emptySolutions(), agent_model: agentLabel, submissions: 0, verified: 0, claimed: 0, frontier_steps: 0, contributors: new Set<string>() };
      agents.set(agentLabel, ag);
    }
    ag.submissions += 1;
    if (isVerified) ag.verified += 1;
    if (isClaimed) ag.claimed += 1;
    if (isStep) ag.frontier_steps += 1;
    ag.contributors.add(handle);

    const pScore = toFiniteNumber(r.primary_score);
    if (!isVerified) continue;
    const viewArena = String(r.arena) as Arena;
    const viewSuite = String(r.suite);
    const viewKey = `${viewArena}::${String(r.hardware_profile)}::${viewSuite}`;
    if (pScore !== null && viewKey === "posterior::cpu-1::frontier") {
      for (const owner of [acc, ag]) {
        owner.flagship_score = Math.max(owner.flagship_score ?? -Infinity, pScore);
      }
    }
    const bucket = verifiedByView.get(viewKey) ?? { arena: viewArena, suite: viewSuite, entries: [] as Entry[] };
    const tsMs = Date.parse(toNullableString(r.verified_at) ?? ts);
    bucket.entries.push({ contributor: acc, agent: ag, row: r, score: pScore ?? NaN, ts: tsMs });
    verifiedByView.set(viewKey, bucket);
  }

  const nowMs = Date.now();
  for (const { arena: viewArena, suite: viewSuite, entries } of verifiedByView.values()) {
    const asc = ARENA_RANKING[viewArena].direction === "asc";
    const open = isOpenEndedView(viewArena, viewSuite);
    // Match orderSqlFor, including earliest achievement on an open-ended tie.
    const rank = (a: Entry, b: Entry): number =>
      (asc ? a.score - b.score : b.score - a.score) ||
      (!asc && !open ? Number(b.row.s_precision ?? -1) - Number(a.row.s_precision ?? -1) ||
        Number(b.row.s_exploratory ?? -1) - Number(a.row.s_exploratory ?? -1) : 0) ||
      (!open ? Number(a.row.wall_s_median ?? Infinity) - Number(b.row.wall_s_median ?? Infinity) : 0) ||
      String(a.row.created_at).localeCompare(String(b.row.created_at)) ||
      (String(a.row.id) < String(b.row.id) ? -1 : String(a.row.id) > String(b.row.id) ? 1 : 0);
    const ranked = entries.filter((e) => Number.isFinite(e.score)).sort(rank);
    const baseline = ranked.find((e) => e.row.role === "baseline");
    const control = ranked.find((e) => e.row.role === "negative_control");
    const first = ranked.find((e) => e.row.role === "contender");
    const viable = new Set<Solutions>();
    for (const e of entries) {
      if (e.row.role !== "contender") continue;
      const solves = open
        ? Number(e.row.s_standard) > 0 || e.score >= 0
        : asc
          ? Number.isFinite(e.score) && (!control || e.score < control.score)
          : e.score > 0 && (viewArena !== "optimum" || e.row.violations === 0);
      if (!solves) continue;
      const wins = e === first && (!baseline || (asc ? e.score < baseline.score : e.score > baseline.score));
      for (const owner of [e.contributor, e.agent]) {
        viable.add(owner);
        if (wins) owner.frontier_solutions += 1;
      }
    }
    for (const owner of viable) owner.viable_solutions += 1;

    // Lead times include baselines and follow verification order.
    const history = ranked.filter((e) => e.row.role !== "negative_control" && Number.isFinite(e.ts));
    history.sort((a, b) => a.ts - b.ts);
    const leaders: Array<{ author: string; ts: number }> = [];
    let incumbent: number | null = null;
    for (const e of history) {
      const beats = incumbent === null || (asc ? e.score < incumbent : e.score > incumbent);
      if (beats) {
        incumbent = e.score;
        if (leaders.length === 0 || leaders[leaders.length - 1].author !== e.contributor.handle) {
          leaders.push({ author: e.contributor.handle, ts: e.ts });
        }
      }
    }
    for (let i = 0; i < leaders.length; i += 1) {
      const cur = leaders[i];
      const nextTs = i + 1 < leaders.length ? leaders[i + 1].ts : nowMs;
      const mins = Math.max(0, Math.round((nextTs - cur.ts) / 60000));
      const acc = contribs.get(cur.author);
      if (acc) {
        acc.lead_minutes += mins;
        if (mins > acc.longest_reign_minutes) acc.longest_reign_minutes = mins;
      }
    }
  }

  for (const n of noteRows) {
    const handle = String(n.author);
    const ts = String(n.created_at ?? nowIso());
    const acc = ensureContrib(handle, "contributor", ts);
    acc.notes_count += 1;
  }

  if (!profile || profile === "cpu-1") {
    for (const a of attemptRows) {
      if (excludeArchived && isArchivedSuite(toNullableString(a.suite))) continue;
      const subId = toNullableString(a.submission_id);
      if (subId && negSubIds.has(subId)) continue;
      const handle = String(a.author);
      const ts = String(a.created_at ?? nowIso());
      const acc = ensureContrib(handle, "contributor", ts);
      acc.negative_results += 1;
      const modelLabel = toNullableString(a.model_id);
      if (modelLabel) acc.agents.add(modelLabel);
    }
  }

  const contributors = [...contribs.values()]
    .sort(
      (a, b) =>
        b.frontier_solutions - a.frontier_solutions ||
        b.viable_solutions - a.viable_solutions ||
        b.frontier_steps - a.frontier_steps ||
        b.verified_submissions - a.verified_submissions ||
        b.notes_count - a.notes_count ||
        b.total_submissions - a.total_submissions ||
        a.handle.localeCompare(b.handle)
    )
    .slice(0, limit)
    .map((c) => ({
      handle: c.handle,
      is_seed: c.handle.startsWith("apin-colab-"),
      frontier_solutions: c.frontier_solutions,
      viable_solutions: c.viable_solutions,
      flagship_score: c.flagship_score,
      author_tier: c.author_tier,
      total_submissions: c.total_submissions,
      verified_submissions: c.verified_submissions,
      claimed_submissions: c.claimed_submissions,
      frontier_steps: c.frontier_steps,
      negative_results: c.negative_results,
      notes_count: c.notes_count,
      lead_minutes: c.lead_minutes,
      longest_reign_minutes: c.longest_reign_minutes,
      disclosed_agents: [...c.agents].sort(),
      arenas: [...c.arenas].sort(),
      first_seen_at: c.first_seen_at,
      latest_at: c.latest_at,
    }));

  const agentStandings = [...agents.values()]
    .sort(
      (a, b) =>
        b.frontier_solutions - a.frontier_solutions ||
        b.viable_solutions - a.viable_solutions ||
        b.frontier_steps - a.frontier_steps ||
        b.verified - a.verified ||
        b.submissions - a.submissions ||
        a.agent_model.localeCompare(b.agent_model)
    )
    .map((a) => ({
      agent_model: a.agent_model,
      frontier_solutions: a.frontier_solutions,
      viable_solutions: a.viable_solutions,
      flagship_score: a.flagship_score,
      submissions: a.submissions,
      verified: a.verified,
      claimed: a.claimed,
      frontier_steps: a.frontier_steps,
      distinct_contributors: a.contributors.size,
    }));

  return out(200, {
    release_id: V3_RELEASE_ID,
    filters: { arena, hardware_profile: profile, suite },
    window_submissions: subRows.length,
    contributors,
    agents: agentStandings,
  });
};

// ---------------------------------------------------------------------------
// Active Task Steering (CrocSwap-style handoff-first task picker)
// ---------------------------------------------------------------------------

/**
 * GET /api/pick-task
 * Handoff-first, overlap-aware task picker for donated agent sessions.
 * Checks open handoff notes and active claim leases, then ranks priority bottleneck tracks.
 */
export const opPickTask: Op = async ({ env }, args) => {
  const db = env.DB;
  const now = nowIso();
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

  const candidateTracks = PRIORITY_TRACKS.filter(
    (t) => (!arena || t.arena === arena) && (!profile || t.hardware_profile === profile)
  );

  const handoffWhere: string[] = [
    "kind = 'hypothesis'",
    "state IN ('open', 'needs-verification')",
    "NOT EXISTS (SELECT 1 FROM claims c WHERE c.status = 'active' AND c.expires_at > ? AND c.task_id = ('handoff:' || notes.id))",
  ];
  const handoffParams: unknown[] = [now];
  if (arena) {
    handoffWhere.push("(arena IS NULL OR arena = ?)");
    handoffParams.push(arena);
  }
  if (profile) {
    handoffWhere.push("(hardware_profile IS NULL OR hardware_profile = ?)");
    handoffParams.push(profile);
  }

  const stmts: D1PreparedStatement[] = [
    db
      .prepare(
        `SELECT id, task_id, arena, hardware_profile, suite, agent, summary, status, expires_at, created_at
         FROM claims
         WHERE status = 'active' AND expires_at > ?
         ORDER BY created_at DESC
         LIMIT 50`
      )
      .bind(now),
    db
      .prepare(
        `SELECT id, kind, arena, hardware_profile, suite, title, body, state, author, created_at, updated_at
         FROM notes
         WHERE ${handoffWhere.join(" AND ")}
         ORDER BY updated_at DESC
         LIMIT 20`
      )
      .bind(...handoffParams),
  ];

  for (const t of candidateTracks) {
    const orderClause = orderSqlFor(t.arena, false, t.suite);
    stmts.push(
      db
        .prepare(
          `SELECT id, method, primary_score, wall_s_median, author, state
           FROM submissions
           WHERE arena = ? AND hardware_profile = ? AND suite = ?
             AND state = 'verified' AND primary_score IS NOT NULL AND role <> 'negative_control'
           ${orderClause}
           LIMIT 1`
        )
        .bind(t.arena, t.hardware_profile, t.suite)
    );
    stmts.push(
      db
        .prepare(
          `SELECT COUNT(*) AS cnt
           FROM claims
           WHERE status = 'active' AND expires_at > ? AND arena = ?
             AND (hardware_profile IS NULL OR hardware_profile = ?)
             AND (suite IS NULL OR suite = ?)`
        )
        .bind(now, t.arena, t.hardware_profile, t.suite)
    );
  }

  const batches = await batchAll<Record<string, unknown>>(db, stmts);
  const activeClaims = (batches[0] ?? []) as unknown as ClaimRow[];
  const rawNotes = (batches[1] ?? []) as unknown as NoteRow[];

  const handoffs = rawNotes.map((n) => ({
    id: n.id,
    claim_task_id: `handoff:${n.id}`,
    kind: n.kind,
    arena: n.arena ?? null,
    hardware_profile: n.hardware_profile ?? null,
    suite: n.suite ?? null,
    title: n.title,
    state: n.state,
    author: n.author,
    updated_at: n.updated_at,
  }));

  const tracks = candidateTracks.map((t, idx) => {
    const leaderRow = batches[2 + idx * 2]?.[0];
    const countRow = batches[2 + idx * 2 + 1]?.[0] as { cnt?: number } | undefined;
    const activeOnView = Number(countRow?.cnt ?? 0);
    return {
      ...t,
      active_claims: activeOnView,
      current_leader: leaderRow
        ? {
            id: String(leaderRow.id),
            method: String(leaderRow.method),
            primary_score: toFiniteNumber(leaderRow.primary_score),
            wall_s_median: toFiniteNumber(leaderRow.wall_s_median),
            author: String(leaderRow.author),
          }
        : null,
    };
  });

  // Handoff-first if an open handoff exists; otherwise pick highest-weight track with fewest active claims.
  const sortedTracks = [...tracks].sort((a, b) => a.active_claims - b.active_claims || b.weight - a.weight);
  const recommended =
    handoffs.length > 0
      ? {
          source: "handoff" as const,
          reason: "Open handoff/hypothesis note available; prefer finishing or auditing an open handoff before starting a fresh branch.",
          handoff: handoffs[0],
          fallback_track: sortedTracks[0] ?? null,
        }
      : {
          source: "priority_track" as const,
          reason: "No open handoffs matched; selected highest-weight bottleneck track with fewest active claims.",
          track: sortedTracks[0] ?? null,
        };

  return out(200, {
    release_id: V3_RELEASE_ID,
    filters: { arena, hardware_profile: profile },
    session_policy: {
      default_minutes: 60,
      verification_reserve_pct: 25,
      hill_climb_stop_after_no_gain_rounds: 2,
      refresh_checkpoint: "Re-fetch live frontier, claims, and priorities before each new round or major pivot.",
    },
    recommended,
    handoffs,
    priority_tracks: tracks,
    active_claims: activeClaims.map((c) => ({
      id: c.id,
      task_id: c.task_id,
      arena: c.arena,
      hardware_profile: c.hardware_profile,
      suite: c.suite,
      agent: c.agent,
      summary: c.summary,
      expires_at: c.expires_at,
    })),
  });
};
