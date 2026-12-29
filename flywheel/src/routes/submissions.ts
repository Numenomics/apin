// Unified v3 submission routes: overview, unpooled leaderboard, progression, DAG detail + lineage,
// source fetch, ingestion, and lifecycle state transitions.

import type {
  Args,
  AuthPrincipal,
  D1DatabaseLike,
  D1PreparedStatement,
  Op,
  QueueRow,
  SubmissionRecord,
  SubmissionRow,
  ViewStatRow,
} from "../types.ts";
import {
  ACCESS_CONTRACTS,
  ARENAS,
  type Arena,
  DECISIONS,
  FLAG_STATES,
  HARDWARE_PROFILES,
  ID_RULE,
  allowedHardwareProfilesForSuite,
  isArchivedView,
  isChallengeSuite,
  isCompatibleContract,
  isCompatibleHardwareSuite,
  V08_HEADLINE_SUITES,
  LIMITS,
  OPEN_ENDED_FAILURE_FLOOR,
  LOCKED_STATES,
  OUTPUT_CONTRACTS,
  PRECISIONS,
  SIMPLE_ID_RE,
  SUBMISSION_ROLES,
  SUBMISSION_STATES,
  TIMING_MODES,
  TRAINING_PROVENANCES,
  V3_RELEASE_ID,
  VERIFICATION_TIERS,
  type VerificationTier,
  VERIFIER_OWNED_FIELDS,
  WORKLOAD_RE,
} from "../config.ts";
import {
  badIdentifier,
  changesOf,
  clampLimit,
  clampOffset,
  nextOffset,
  nowIso,
  out,
  parseJsonSafe,
  placeholders,
  randomToken,
  sha256Hex,
  toBool,
  toFiniteNumber,
  toNullableBoolInt,
  toNullableString,
  tooLongField,
  utf8Length,
} from "../utils.ts";
import { consumeProvisionalSubmission } from "../auth.ts";
import {
  ARENA_SET,
  batchAll,
  SUITE_VIEW_SQL,
  countActiveClaims,
  deriveNicheScoresFromMetrics,
  deserializeSubmission,
  getSubmissionLineage,
  getSubmissionRow,
  isOfficialRecordEligible,
  likePattern,
  orderSqlFor,
  parseCodexRefs,
  parseParents,
  queryActiveClaims,
  rankingFor,
  recomputeViewFrontier,
  runBatch,
  sanitizeNicheScores,
  searchTerms,
  SUBMISSION_SEARCH_TEXT,
  validateAutoresearchFields,
  validateClaimedPairedFields,
  validateGpuT4Verification,
  validateMetricsJson,
  validateVerifiedPairedFields,
  validateVerifiedScores,
} from "../db.ts";
import { computeElites } from "./autoresearch.ts";
import { publicQueueFields } from "./verify.ts";

const OUTPUT_SET = new Set<string>(OUTPUT_CONTRACTS);
const ACCESS_SET = new Set<string>(ACCESS_CONTRACTS);
const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);
const ROLE_SET = new Set<string>(SUBMISSION_ROLES);
const STATE_SET = new Set<string>(SUBMISSION_STATES);
const DECISION_SET = new Set<string>(DECISIONS);
const PRECISION_SET = new Set<string>(PRECISIONS);
const TIMING_SET = new Set<string>(TIMING_MODES);
const TRAINING_SET = new Set<string>(TRAINING_PROVENANCES);
const TIER_SET = new Set<string>(VERIFICATION_TIERS);

function extractLeaderComparableScore(
  arena: string,
  suite: string,
  leaderPrimary: number,
  leaderMetricsJson: string | null
): number {
  if (arena !== "posterior" || (suite !== "frontier" && !V08_HEADLINE_SUITES.has(suite))) return leaderPrimary;
  const metrics = parseJsonSafe<Record<string, unknown> | null>(leaderMetricsJson, null);
  if (!metrics) return leaderPrimary;
  const oe = metrics.open_ended;
  if (oe && typeof oe === "object") {
    const pub = toFiniteNumber((oe as Record<string, unknown>).public_open_score);
    if (pub !== null) return Math.min(leaderPrimary, pub);
  }
  if (Array.isArray(metrics.cases)) {
    const vals: number[] = [];
    for (const c of metrics.cases) {
      if (c && typeof c === "object") {
        const sc = toFiniteNumber((c as Record<string, unknown>).open_score);
        if (sc !== null) vals.push(sc);
      }
    }
    if (vals.length > 0) {
      const pubMean = vals.reduce((a, b) => a + b, 0) / vals.length;
      return Math.min(leaderPrimary, pubMean);
    }
  }
  return leaderPrimary;
}

async function evaluateFrontierVerificationNeed(
  db: D1DatabaseLike,
  opts: {
    id: string;
    arena: Arena;
    hardwareProfile: string;
    suite: string;
    claimedPrimary: number | null;
    claimedPairedCiLo: number | null;
    effectiveClaimedMetrics: string | null;
    effectiveNicheScoresJson: string | null;
    requestVerification: boolean;
  }
): Promise<{ queue: boolean; reason: string }> {
  if (opts.requestVerification) return { queue: true, reason: "explicit_verification_request" };
  // Official record gate: silent_fail / flagged runs MUST NOT claim official frontier or niche records.
  const claimedMetricsPre = parseJsonSafe<Record<string, unknown> | null>(opts.effectiveClaimedMetrics, null);
  if (!isOfficialRecordEligible(null, claimedMetricsPre)) {
    return { queue: false, reason: "ineligible_reliability" };
  }
  if (opts.claimedPairedCiLo !== null && opts.claimedPairedCiLo > 0) {
    return { queue: true, reason: "paired_win_claim" };
  }
  const leaderCandidates = await db
    .prepare(
      `SELECT id, role, state, verification_tier, primary_score, reliability, metrics_json
       FROM submissions
       WHERE arena = ? AND hardware_profile = ? AND suite = ?
         AND state = 'verified' AND verification_tier = 'official' AND primary_score IS NOT NULL
         AND role <> 'negative_control' AND id <> ?
         AND (reliability IS NULL OR reliability NOT IN ('silent_fail', 'flagged'))
       ${orderSqlFor(opts.arena, false)}
       LIMIT 20`
    )
    .bind(opts.arena, opts.hardwareProfile, opts.suite, opts.id)
    .all<{
      id: string;
      role: string;
      state: string;
      verification_tier: string | null;
      primary_score: number;
      reliability: string | null;
      metrics_json: string | null;
    }>();

  const leaderRow = (leaderCandidates.results ?? []).find((r) =>
    isOfficialRecordEligible(r.reliability, parseJsonSafe<Record<string, unknown> | null>(r.metrics_json, null), {
      arena: opts.arena,
      id: r.id,
      role: r.role,
      state: r.state,
      verification_tier: r.verification_tier,
    })
  ) ?? null;

  if (!leaderRow || toFiniteNumber(leaderRow.primary_score) === null) {
    return { queue: true, reason: "empty_verified_board" };
  }
  if (opts.claimedPrimary === null) {
    return { queue: true, reason: "unscored_claim" };
  }

  const leaderPrimary = Number(leaderRow.primary_score);
  const dir = rankingFor(opts.arena).direction;
  const comparableLeader = extractLeaderComparableScore(
    opts.arena,
    opts.suite,
    leaderPrimary,
    leaderRow.metrics_json
  );
  const beatsLeader =
    dir === "asc"
      ? opts.claimedPrimary < leaderPrimary - 1e-9
      : opts.claimedPrimary > comparableLeader + 1e-9;
  if (beatsLeader) {
    return { queue: true, reason: "frontier_claim" };
  }

  if (opts.arena === "posterior" && (opts.suite === "frontier" || V08_HEADLINE_SUITES.has(opts.suite)) && opts.claimedPrimary > -4.0) {
    const claimedMetricsObj = parseJsonSafe<Record<string, unknown> | null>(opts.effectiveClaimedMetrics, null);
    const claimedNiches =
      deriveNicheScoresFromMetrics(claimedMetricsObj) ??
      sanitizeNicheScores(parseJsonSafe<unknown>(opts.effectiveNicheScoresJson, null));
    if (claimedNiches && Object.keys(claimedNiches).length > 0) {
      const { entries } = await computeElites(db, {
        arena: opts.arena,
        profile: opts.hardwareProfile,
        suite: opts.suite,
      });
      for (const entry of entries) {
        const candScore = claimedNiches[entry.niche];
        if (typeof candScore !== "number" || !Number.isFinite(candScore)) continue;
        if (entry.official_niche_score === null || candScore >= entry.official_niche_score + 0.03 - 1e-9) {
          return { queue: true, reason: "niche_record_claim" };
        }
      }
    }
  }

  return { queue: false, reason: "below_frontier" };
}

function collapseByFamily(records: SubmissionRecord[]): SubmissionRecord[] {
  const seen = new Map<string, SubmissionRecord & { family_count?: number }>();
  const outList: (SubmissionRecord & { family_count?: number })[] = [];
  for (const r of records) {
    const existing = seen.get(r.method_family);
    if (!existing) {
      const copy: SubmissionRecord & { family_count?: number } = { ...r, family_count: 1 };
      seen.set(r.method_family, copy);
      outList.push(copy);
    } else {
      existing.family_count = (existing.family_count ?? 1) + 1;
    }
  }
  return outList;
}

/**
 * GET /api/overview
 * Bounded O(views) summary from trigger-maintained `view_stats` and `flywheel_counters`,
 * plus top verified leader per `(arena, hardware_profile, suite)` view via one batched D1 call.
 */
export const opOverview: Op = async ({ env }, args) => {
  const db = env.DB;
  const arena = toNullableString(args.arena);
  if (arena && arena !== "all" && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profile = toNullableString(args.profile ?? args.hardware_profile);
  if (profile && profile !== "all" && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const provenance = toNullableString(args.provenance) ?? "verified";
  if (provenance !== "verified" && provenance !== "all") {
    return out(400, { error: "invalid_provenance", allowed: ["verified", "all"] });
  }

  const where: string[] = ["total_submissions > 0", SUITE_VIEW_SQL];
  const params: unknown[] = [];
  if (arena && arena !== "all") {
    where.push("arena = ?");
    params.push(arena);
  }
  if (profile && profile !== "all") {
    where.push("hardware_profile = ?");
    params.push(profile);
  }

  const [totalsRows, counterRows, viewRows] = await batchAll<Record<string, unknown>>(db, [
    db.prepare(
      `SELECT
         COALESCE(SUM(total_submissions), 0) AS submissions,
         COALESCE(SUM(verified_submissions), 0) AS verified,
         COALESCE(SUM(claimed_submissions), 0) AS claimed,
         COALESCE(SUM(frontier_steps), 0) AS frontier_steps,
         MAX(latest_at) AS latest_at
       FROM view_stats WHERE ${SUITE_VIEW_SQL}`
    ),
    db.prepare("SELECT name, value FROM flywheel_counters"),
    db
      .prepare(
        `SELECT * FROM view_stats
         WHERE ${where.join(" AND ")}
         ORDER BY arena ASC, hardware_profile ASC, suite ASC
         LIMIT ?`
      )
      .bind(...params, LIMITS.overviewViewsMax),
  ]);

  const counters = new Map(counterRows.map((r) => [String(r.name), Number(r.value ?? 0)]));
  const views = viewRows as unknown as ViewStatRow[];

  // One batched query for top verified/claimed leaders across all active views.
  const topStmts = views.map((v) => {
    const stateSql = provenance === "verified" ? "AND state = 'verified' AND primary_score IS NOT NULL" : "AND state NOT IN ('retracted', 'disputed')";
    return db
      .prepare(
        `SELECT * FROM submissions
         WHERE arena = ? AND hardware_profile = ? AND suite = ? AND role <> 'negative_control' ${stateSql}
         ${orderSqlFor(v.arena, provenance === "all")}
         LIMIT ?`
      )
      .bind(v.arena, v.hardware_profile, v.suite, LIMITS.overviewTopPerView);
  });

  const topResults = await batchAll<SubmissionRow>(db, topStmts);
  const formattedViews = views.map((v, idx) => {
    const top = (topResults[idx] ?? []).map((r, i) => deserializeSubmission(r, i + 1));
    const rank = rankingFor(v.arena);
    const first = top[0] ?? null;
    const leader =
      first &&
      (rank.direction === "asc" ||
        (first.primary_score !== null &&
          first.primary_score > OPEN_ENDED_FAILURE_FLOOR))
        ? first
        : null;
    return {
      arena: v.arena,
      hardware_profile: v.hardware_profile,
      suite: v.suite,
      total_submissions: Number(v.total_submissions),
      verified_submissions: Number(v.verified_submissions),
      claimed_submissions: Number(v.claimed_submissions),
      frontier_steps: Number(v.frontier_steps),
      latest_at: v.latest_at ?? null,
      ranking: rank,
      leader,
      top,
    };
  });

  const t = totalsRows[0] ?? {};
  return out(200, {
    release_id: V3_RELEASE_ID,
    arenas: [...ARENAS],
    hardware_profiles: [...HARDWARE_PROFILES],
    totals: {
      submissions: Number(t.submissions ?? 0),
      verified: Number(t.verified ?? 0),
      claimed: Number(t.claimed ?? 0),
      frontier_steps: Number(t.frontier_steps ?? 0),
      contributors: counters.get("contributors") ?? 0,
      active_claims: await countActiveClaims(db),
      latest_at: (t.latest_at as string | null) ?? null,
    },
    views: formattedViews,
    claims: await queryActiveClaims(db, {}, LIMITS.overviewClaims),
  });
};

/**
 * GET /api/leaderboard
 * Strictly unpooled per `(arena, hardware_profile, suite)` ranking. Never mixes suites or
 * hardware profiles into one shared rank. Separates `negative_control` rows from ranked competitors.
 */
export const opLeaderboard: Op = async ({ env }, args) => {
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

  const accessRaw = toNullableString(args.access ?? args.access_contract);
  const access = accessRaw && accessRaw !== "all" ? accessRaw : null;
  if (access && !ACCESS_SET.has(access)) {
    return out(400, { error: "invalid_access_contract", allowed: [...ACCESS_CONTRACTS] });
  }

  const outputRaw = toNullableString(args.output ?? args.output_contract);
  const output = outputRaw && outputRaw !== "all" ? outputRaw : null;
  if (output && !OUTPUT_SET.has(output)) {
    return out(400, { error: "invalid_output_contract", allowed: [...OUTPUT_CONTRACTS] });
  }

  const workloadRaw = toNullableString(args.workload);
  const workload = workloadRaw && workloadRaw !== "all" ? workloadRaw : null;
  if (workload && !WORKLOAD_RE.test(workload)) {
    return out(400, { error: "invalid_workload", rule: "single or repeated(K) with positive integer K" });
  }

  const roleRaw = toNullableString(args.role);
  const role = roleRaw && roleRaw !== "all" ? roleRaw : null;
  if (role && !ROLE_SET.has(role)) {
    return out(400, { error: "invalid_role", allowed: [...SUBMISSION_ROLES] });
  }

  const harlequinId = toNullableString(args.harlequin_id);
  if (harlequinId && !SIMPLE_ID_RE.test(harlequinId)) {
    return out(400, { error: "invalid_identifier", field: "harlequin_id", rule: ID_RULE });
  }

  const certifiedFilter = toNullableBoolInt(args.certified);
  const provenance = toNullableString(args.provenance) ?? "verified";
  if (provenance !== "verified" && provenance !== "all") {
    return out(400, { error: "invalid_provenance", allowed: ["verified", "all"] });
  }
  const tierRaw = toNullableString(args.verification_tier);
  const verificationTier = tierRaw && tierRaw !== "all" ? (tierRaw as VerificationTier) : null;
  if (verificationTier && !TIER_SET.has(verificationTier)) {
    return out(400, { error: "invalid_verification_tier", allowed: [...VERIFICATION_TIERS] });
  }
  const latestPerFamily = toBool(args.latest_per_family);
  const limit = clampLimit(args.limit, LIMITS.leaderboardLimitDefault, LIMITS.leaderboardLimitMax);

  const buildViewQueries = (a: string, p: string, s: string): { primary: D1PreparedStatement | null; controls: D1PreparedStatement | null } => {
    const baseWhere = ["arena = ?", "hardware_profile = ?", "suite = ?", SUITE_VIEW_SQL];
    const basePrm: unknown[] = [a, p, s];
    let includeClaimedOrder = provenance === "all";
    if (verificationTier === "official") {
      baseWhere.push("verification_tier = 'official'", "state = 'verified'");
      includeClaimedOrder = false;
    } else if (verificationTier === "community") {
      baseWhere.push("verification_tier = 'community'", "state NOT IN ('retracted', 'disputed')");
      includeClaimedOrder = true;
    } else if (verificationTier === "claimed") {
      baseWhere.push("verification_tier = 'claimed'", "state NOT IN ('retracted', 'disputed')");
      includeClaimedOrder = true;
    } else if (provenance === "verified") {
      baseWhere.push("state = 'verified'");
    } else {
      baseWhere.push("state NOT IN ('retracted', 'disputed')");
    }
    if (!includeClaimedOrder) baseWhere.push("primary_score IS NOT NULL");
    if (access) {
      baseWhere.push("access_contract = ?");
      basePrm.push(access);
    }
    if (output) {
      baseWhere.push("output_contract = ?");
      basePrm.push(output);
    }
    if (workload) {
      baseWhere.push("workload = ?");
      basePrm.push(workload);
    }
    if (harlequinId) {
      baseWhere.push("harlequin_id = ?");
      basePrm.push(harlequinId);
    }
    if (certifiedFilter !== null) {
      baseWhere.push("certified = ?");
      basePrm.push(certifiedFilter);
    }
    const ord = orderSqlFor(a, includeClaimedOrder);

    if (role === "negative_control") {
      // Negative controls are always returned unranked in `negative_controls`.
      const ctrlStmt = db
        .prepare(`SELECT * FROM submissions WHERE ${[...baseWhere, "role = 'negative_control'"].join(" AND ")} ${ord} LIMIT ?`)
        .bind(...basePrm, limit);
      return { primary: null, controls: ctrlStmt };
    }

    const primaryWhere = [...baseWhere, role ? "role = ?" : "role <> 'negative_control'"];
    const primaryPrm = role ? [...basePrm, role] : [...basePrm];
    // Fetch a bit extra if collapsing by family so we still return up to `limit` distinct families.
    const fetchLimit = latestPerFamily ? Math.min(limit * 4, LIMITS.leaderboardLimitMax * 2) : limit;
    const primaryStmt = db
      .prepare(`SELECT * FROM submissions WHERE ${primaryWhere.join(" AND ")} ${ord} LIMIT ?`)
      .bind(...primaryPrm, fetchLimit);

    // Query negative controls separately with their own cap so they never consume ranked slots.
    const controlsStmt = role
      ? null
      : db
          .prepare(`SELECT * FROM submissions WHERE ${[...baseWhere, "role = 'negative_control'"].join(" AND ")} ${ord} LIMIT ?`)
          .bind(...basePrm, Math.min(limit, 50));

    return { primary: primaryStmt, controls: controlsStmt };
  };

  const formatGroupRows = (primaryRows: SubmissionRow[], controlRows: SubmissionRow[]) => {
    const primary = primaryRows.map((r) => deserializeSubmission(r));
    const controls = controlRows.map((r) => deserializeSubmission(r));
    const collapsed = latestPerFamily ? collapseByFamily(primary) : primary;
    const ranked = collapsed.slice(0, limit).map((r, idx) => ({ ...r, rank: idx + 1 }));
    return { submissions: ranked, negative_controls: controls };
  };

  // Single exact (arena, hardware_profile, suite) view
  if (arena && profile && suite) {
    const q = buildViewQueries(arena, profile, suite);
    const stmts: D1PreparedStatement[] = [];
    if (q.primary) stmts.push(q.primary);
    if (q.controls) stmts.push(q.controls);
    const statIdx = stmts.length;
    stmts.push(
      db
        .prepare("SELECT claimed_submissions FROM view_stats WHERE arena = ? AND hardware_profile = ? AND suite = ?")
        .bind(arena, profile, suite)
    );
    const resBatches = await batchAll<Record<string, unknown>>(db, stmts);
    const primaryRows = q.primary ? ((resBatches[0] ?? []) as unknown as SubmissionRow[]) : [];
    const controlRows = q.controls ? ((resBatches[q.primary ? 1 : 0] ?? []) as unknown as SubmissionRow[]) : [];
    const claimedCount = Number((resBatches[statIdx]?.[0]?.claimed_submissions as number | undefined) ?? 0);
    const { submissions, negative_controls } = formatGroupRows(primaryRows, controlRows);
    return out(200, {
      release_id: V3_RELEASE_ID,
      filters: {
        arena,
        hardware_profile: profile,
        suite,
        access_contract: access,
        output_contract: output,
        workload,
        role,
        certified: certifiedFilter === null ? null : certifiedFilter === 1,
        harlequin_id: harlequinId,
        provenance,
        verification_tier: verificationTier,
        latest_per_family: latestPerFamily,
      },
      ranking: rankingFor(arena),
      count: submissions.length,
      claimed_count: claimedCount,
      limit,
      submissions,
      negative_controls,
    });
  }

  // Discover non-empty (arena, hardware_profile, suite) views from view_stats (bounded!)
  const vw: string[] = ["total_submissions > 0", SUITE_VIEW_SQL];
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
      `SELECT arena, hardware_profile, suite, claimed_submissions FROM view_stats
       WHERE ${vw.join(" AND ")}
       ORDER BY arena ASC, hardware_profile ASC, suite ASC
       LIMIT ?`
    )
    .bind(...vp, LIMITS.overviewViewsMax)
    .all<{ arena: Arena; hardware_profile: string; suite: string; claimed_submissions: number }>();

  const targetViews = viewRes.results ?? [];
  const allStmts: D1PreparedStatement[] = [];
  const viewSlots: Array<{ primaryIdx: number | null; controlIdx: number | null }> = [];
  for (const v of targetViews) {
    const q = buildViewQueries(v.arena, v.hardware_profile, v.suite);
    const slot: { primaryIdx: number | null; controlIdx: number | null } = { primaryIdx: null, controlIdx: null };
    if (q.primary) {
      slot.primaryIdx = allStmts.length;
      allStmts.push(q.primary);
    }
    if (q.controls) {
      slot.controlIdx = allStmts.length;
      allStmts.push(q.controls);
    }
    viewSlots.push(slot);
  }
  const rowBatches = allStmts.length ? await batchAll<SubmissionRow>(db, allStmts) : [];

  const groups: Record<string, unknown>[] = [];
  let totalCount = 0;
  let totalClaimed = 0;
  for (let i = 0; i < targetViews.length; i += 1) {
    const v = targetViews[i];
    const slot = viewSlots[i];
    const primaryRows = slot.primaryIdx !== null ? (rowBatches[slot.primaryIdx] ?? []) : [];
    const controlRows = slot.controlIdx !== null ? (rowBatches[slot.controlIdx] ?? []) : [];
    const { submissions, negative_controls } = formatGroupRows(primaryRows, controlRows);
    const viewClaimed = Number(v.claimed_submissions ?? 0);
    totalClaimed += viewClaimed;
    if (submissions.length === 0 && negative_controls.length === 0 && viewClaimed === 0) continue;
    totalCount += submissions.length;
    groups.push({
      arena: v.arena,
      hardware_profile: v.hardware_profile,
      suite: v.suite,
      ranking: rankingFor(v.arena),
      count: submissions.length,
      claimed_count: viewClaimed,
      submissions,
      negative_controls,
    });
  }

  return out(200, {
    release_id: V3_RELEASE_ID,
    filters: {
      arena,
      hardware_profile: profile,
      suite,
      access_contract: access,
      output_contract: output,
      workload,
      role,
      certified: certifiedFilter === null ? null : certifiedFilter === 1,
      harlequin_id: harlequinId,
      provenance,
      verification_tier: verificationTier,
      latest_per_family: latestPerFamily,
    },
    ranking: arena ? rankingFor(arena) : { direction: "per_view", metric: "ranked strictly per (arena, hardware_profile, suite)" },
    count: totalCount,
    claimed_count: totalClaimed,
    limit,
    groups,
  });
};

/**
 * GET /api/progression
 * Chronological progression points for one `(arena, hardware_profile, suite)` view, oldest first,
 * cursor-paginated. Drives the Autoresearch frontier-step chart with elevator pitches!
 */
export const opProgression: Op = async ({ env }, args) => {
  const arena = toNullableString(args.arena);
  const profile = toNullableString(args.profile ?? args.hardware_profile);
  const suite = toNullableString(args.suite);
  if (!arena || !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  if (!profile || !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  if (!suite || !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }

  // Opt-in, because it reads each run's metrics document.
  const caseColumns = toNullableBoolInt(args.include_cases) === 1
    ? `, json_extract(metrics_json, '$.n_cases') AS n_cases,
         json_extract(metrics_json, '$.debiased_bias_ess') AS debiased_bias_ess,
         json_extract(metrics_json, '$.diag_clean') AS diag_clean,
         json_extract(metrics_json, '$.total_cells') AS total_cells,
         json_extract(metrics_json, '$.silent_fail_cells') AS silent_fail_cells,
         json_extract(metrics_json, '$.flagged_cells') AS flagged_cells,
         json_extract(metrics_json, '$.flagged_passing_cells') AS flagged_passing_cells,
         (SELECT json_group_object(json_extract(c.value, '$.case_id'), json_extract(c.value, '$.open_score'))
          FROM json_each(submissions.metrics_json, '$.cases') c) AS case_scores`
    : "";
  const limit = clampLimit(args.limit, LIMITS.progressionLimitDefault, LIMITS.progressionLimitMax);
  const afterRaw = toNullableString(args.after);
  let afterSql = "";
  const params: unknown[] = [arena, profile, suite];
  if (afterRaw) {
    const sep = afterRaw.indexOf("|");
    if (sep <= 0 || sep === afterRaw.length - 1) {
      return out(400, { error: "invalid_after", detail: "expected '<created_at>|<id>'" });
    }
    afterSql = "AND (created_at > ? OR (created_at = ? AND id > ?))";
    const ts = afterRaw.slice(0, sep);
    const id = afterRaw.slice(sep + 1);
    params.push(ts, ts, id);
  }

  const [statRows, pointRows] = await batchAll<Record<string, unknown>>(env.DB, [
    env.DB
      .prepare("SELECT * FROM view_stats WHERE arena = ? AND hardware_profile = ? AND suite = ?")
      .bind(arena, profile, suite),
    env.DB
      .prepare(
        `SELECT id, method, method_family, role, access_contract, timing_mode, precision, language,
                author, author_tier, COALESCE(NULLIF(agent_model, ''), NULLIF(model_id, '')) AS agent_model,
                decision, state, verification_tier,
                primary_score, claimed_primary_score, claimed_wall_s,
                s_exploratory, s_standard, s_precision,
                wall_s_median, rhat, ess_bulk, ess_tail, divergences, diag_clean, reliability,
                compile_s, warmup_s, sample_s, ebfmi,
                frontier_step, delta_summary, method_summary, created_at${caseColumns}
         FROM submissions
         WHERE arena = ? AND hardware_profile = ? AND suite = ? AND ${SUITE_VIEW_SQL} AND state <> 'retracted' ${afterSql}
         ORDER BY created_at ASC, id ASC
         LIMIT ?`
      )
      .bind(...params, limit + 1),
  ]);

  const hasMore = pointRows.length > limit;
  const slice = hasMore ? pointRows.slice(0, limit) : pointRows;
  const last = slice[slice.length - 1];
  const nextAfter = hasMore && last ? `${String(last.created_at)}|${String(last.id)}` : null;
  const stat = (statRows[0] as unknown as ViewStatRow | undefined) ?? null;

  // Bounded single-parameter lookup of direct DAG parents via json_each() (never hits D1's 100-param bind limit).
  const parentsByChild = new Map<string, Array<{ parent: string; relation: string }>>();
  if (slice.length > 0) {
    const ids = slice.map((r) => String(r.id));
    const parentRes = await env.DB
      .prepare(
        `SELECT child, parent, relation FROM submission_parents
         WHERE child IN (SELECT value FROM json_each(?))`
      )
      .bind(JSON.stringify(ids))
      .all<{ child: string; parent: string; relation: string }>();
    for (const row of parentRes.results ?? []) {
      const list = parentsByChild.get(row.child) ?? [];
      list.push({ parent: row.parent, relation: row.relation });
      parentsByChild.set(row.child, list);
    }
  }

  return out(200, {
    release_id: V3_RELEASE_ID,
    arena,
    hardware_profile: profile,
    suite,
    ranking: rankingFor(arena),
    total: Number(stat?.total_submissions ?? 0),
    verified: Number(stat?.verified_submissions ?? 0),
    steps: Number(stat?.frontier_steps ?? 0),
    limit,
    next_after: nextAfter,
    points: slice.map((r) => ({
      id: String(r.id),
      ...(caseColumns && {
        case_scores: JSON.parse(String(r.case_scores ?? "{}")) as Record<string, number | null>,
        metrics: {
          n_cases: toFiniteNumber(r.n_cases),
          debiased_bias_ess: toFiniteNumber(r.debiased_bias_ess),
          diag_clean: toFiniteNumber(r.diag_clean),
          ...(toFiniteNumber(r.total_cells) !== null ? { total_cells: toFiniteNumber(r.total_cells) } : {}),
          ...(toFiniteNumber(r.silent_fail_cells) !== null ? { silent_fail_cells: toFiniteNumber(r.silent_fail_cells) } : {}),
          ...(toFiniteNumber(r.flagged_cells) !== null ? { flagged_cells: toFiniteNumber(r.flagged_cells) } : {}),
          ...(toFiniteNumber(r.flagged_passing_cells) !== null
            ? { flagged_passing_cells: toFiniteNumber(r.flagged_passing_cells) }
            : {}),
        },
      }),
      method: String(r.method),
      method_family: String(r.method_family),
      role: String(r.role),
      access_contract: (r.access_contract as string | null) ?? null,
      timing_mode: (r.timing_mode as string | null) ?? null,
      precision: (r.precision as string | null) ?? null,
      language: (r.language as string | null) ?? null,
      author: String(r.author),
      author_tier: String(r.author_tier),
      agent_model: (r.agent_model as string | null) ?? null,
      decision: String(r.decision),
      state: String(r.state),
      verification_tier: toNullableString(r.verification_tier),
      primary_score: toFiniteNumber(r.primary_score),
      claimed_primary_score: toFiniteNumber(r.claimed_primary_score),
      claimed_wall_s: toFiniteNumber(r.claimed_wall_s),
      s_exploratory: toFiniteNumber(r.s_exploratory),
      s_standard: toFiniteNumber(r.s_standard),
      s_precision: toFiniteNumber(r.s_precision),
      wall_s_median: toFiniteNumber(r.wall_s_median),
      rhat: toFiniteNumber(r.rhat),
      ess_bulk: toFiniteNumber(r.ess_bulk),
      ess_tail: toFiniteNumber(r.ess_tail),
      divergences: toFiniteNumber(r.divergences),
      diag_clean: toFiniteNumber(r.diag_clean),
      reliability: toNullableString(r.reliability),
      official_record_eligible: isOfficialRecordEligible(
        toNullableString(r.reliability),
        caseColumns ? { flagged_passing_cells: toFiniteNumber(r.flagged_passing_cells) } : null,
        {
          arena,
          id: String(r.id),
          role: String(r.role),
          state: String(r.state),
          verification_tier: toNullableString(r.verification_tier),
        }
      ),
      compile_s: toFiniteNumber(r.compile_s),
      warmup_s: toFiniteNumber(r.warmup_s),
      sample_s: toFiniteNumber(r.sample_s),
      ebfmi: toFiniteNumber(r.ebfmi),
      step: Number(r.frontier_step) === 1,
      parents: parentsByChild.get(String(r.id)) ?? [],
      delta_summary: (r.delta_summary as string | null) ?? null,
      method_summary: String(r.method_summary ?? ""),
      created_at: String(r.created_at),
    })),
  });
};

/**
 * GET /api/submissions
 * Bounded, filterable, searchable list of submissions (newest first).
 */
export const opListSubmissions: Op = async ({ env }, args) => {
  const db = env.DB;
  const arena = toNullableString(args.arena);
  if (arena && arena !== "all" && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profile = toNullableString(args.profile ?? args.hardware_profile);
  if (profile && profile !== "all" && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(args.suite);
  if (suite && suite !== "all" && !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }
  const state = toNullableString(args.state);
  if (state && !STATE_SET.has(state)) {
    return out(400, { error: "invalid_state", allowed: [...SUBMISSION_STATES] });
  }
  const tierRaw = toNullableString(args.verification_tier);
  const verificationTier = tierRaw && tierRaw !== "all" ? tierRaw : null;
  if (verificationTier && !TIER_SET.has(verificationTier)) {
    return out(400, { error: "invalid_verification_tier", allowed: [...VERIFICATION_TIERS] });
  }
  const role = toNullableString(args.role);
  if (role && !ROLE_SET.has(role)) {
    return out(400, { error: "invalid_role", allowed: [...SUBMISSION_ROLES] });
  }
  const methodFamily = toNullableString(args.method_family);
  const author = toNullableString(args.author);
  const harlequinId = toNullableString(args.harlequin_id);
  const stepOnly = toBool(args.step);
  const q = toNullableString(args.q);
  if (q && q.length > LIMITS.queryChars) {
    return out(400, { error: "field_too_long", field: "q", max: LIMITS.queryChars });
  }
  const terms = q ? searchTerms(q) : [];

  const limit = clampLimit(args.limit, LIMITS.submissionsLimitDefault, LIMITS.submissionsLimitMax);
  const offset = clampOffset(args.offset);

  // Bounded window read (newest LIMITS.searchWindow rows matching primary scope)
  const baseWhere: string[] = [SUITE_VIEW_SQL];
  const baseParams: unknown[] = [];
  if (arena && arena !== "all") {
    baseWhere.push("arena = ?");
    baseParams.push(arena);
  }
  if (profile && profile !== "all") {
    baseWhere.push("hardware_profile = ?");
    baseParams.push(profile);
  }
  if (suite && suite !== "all") {
    baseWhere.push("suite = ?");
    baseParams.push(suite);
  }
  if (harlequinId) {
    baseWhere.push("harlequin_id = ?");
    baseParams.push(harlequinId);
  }
  if (author) {
    baseWhere.push("lower(author) = lower(?)");
    baseParams.push(author);
  }

  const extraWhere: string[] = [];
  const extraParams: unknown[] = [];
  if (state) {
    extraWhere.push("state = ?");
    extraParams.push(state);
  }
  if (verificationTier) {
    extraWhere.push("verification_tier = ?");
    extraParams.push(verificationTier);
  }
  if (role) {
    extraWhere.push("role = ?");
    extraParams.push(role);
  }
  if (methodFamily) {
    extraWhere.push("method_family = ?");
    extraParams.push(methodFamily);
  }
  if (stepOnly) {
    extraWhere.push("frontier_step = 1");
  }
  for (const t of terms) {
    extraWhere.push(`${SUBMISSION_SEARCH_TEXT} LIKE ? ESCAPE '\\'`);
    extraParams.push(likePattern(t));
  }

  const baseSql = baseWhere.length ? `WHERE ${baseWhere.join(" AND ")}` : "";
  const extraSql = extraWhere.length ? `WHERE ${extraWhere.join(" AND ")}` : "";

  const windowed = `(SELECT * FROM submissions ${baseSql} ORDER BY created_at DESC, id DESC LIMIT ?) AS w`;
  const [rows, countRows] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(`SELECT * FROM ${windowed} ${extraSql} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?`)
      .bind(...baseParams, LIMITS.searchWindow, ...extraParams, limit, offset),
    db
      .prepare(`SELECT COUNT(*) AS n FROM ${windowed} ${extraSql}`)
      .bind(...baseParams, LIMITS.searchWindow, ...extraParams),
  ]);

  const submissions = (rows as unknown as SubmissionRow[]).map((r) => deserializeSubmission(r));
  const count = Number(countRows[0]?.n ?? 0);

  return out(200, {
    submissions,
    count,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, submissions.length, count),
    filter_window: LIMITS.searchWindow,
  });
};

/**
 * GET /api/submissions/:id
 * Full submission detail + direct parents + children + bounded ancestor lineage (depth <= 32)
 * + citing notes + verification queue state.
 */
export const opGetSubmission: Op = async ({ env }, args) => {
  const db = env.DB;
  const bad = badIdentifier(args, ["id"]);
  if (bad) return bad;
  const id = toNullableString(args.id);
  if (!id) return out(400, { error: "missing_id" });

  const row = await getSubmissionRow(db, id);
  if (!row) return out(404, { error: "not_found", id });

  const [parentRows, childRows, noteRows, queueRows] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(
        `SELECT p.parent AS id, p.relation, s.method, s.arena, s.hardware_profile, s.suite,
                s.state, s.primary_score, s.delta_summary, s.method_summary
         FROM submission_parents p
         LEFT JOIN submissions s ON s.id = p.parent
         WHERE p.child = ?
         ORDER BY p.relation ASC, p.parent ASC`
      )
      .bind(id),
    db
      .prepare(
        `SELECT p.child AS id, p.relation, s.method, s.arena, s.hardware_profile, s.suite,
                s.state, s.primary_score, s.delta_summary, s.method_summary, s.decision
         FROM submission_parents p
         JOIN submissions s ON s.id = p.child
         WHERE p.parent = ?
         ORDER BY s.created_at DESC, s.id DESC
         LIMIT ?`
      )
      .bind(id, LIMITS.childrenLimit),
    db
      .prepare(
        `SELECT n.id, n.kind, n.title, n.state, n.author, n.updated_at
         FROM note_links l
         JOIN notes n ON n.id = l.note_id
         WHERE l.submission_id = ?
         ORDER BY n.updated_at DESC, n.id DESC
         LIMIT ?`
      )
      .bind(id, LIMITS.submissionNotesLimit),
    db.prepare("SELECT * FROM verify_queue WHERE submission_id = ?").bind(id),
  ]);

  const lineage = await getSubmissionLineage(db, id);
  const queue = queueRows[0] as unknown as QueueRow | undefined;

  return out(200, {
    submission: deserializeSubmission(row),
    parents: parentRows.map((r) => ({
      id: String(r.id),
      relation: String(r.relation),
      method: (r.method as string | null) ?? null,
      arena: (r.arena as string | null) ?? null,
      hardware_profile: (r.hardware_profile as string | null) ?? null,
      suite: (r.suite as string | null) ?? null,
      state: (r.state as string | null) ?? null,
      primary_score: toFiniteNumber(r.primary_score),
      delta_summary: (r.delta_summary as string | null) ?? null,
      method_summary: (r.method_summary as string | null) ?? null,
    })),
    children: childRows.map((r) => ({
      id: String(r.id),
      relation: String(r.relation),
      method: String(r.method),
      arena: String(r.arena),
      hardware_profile: String(r.hardware_profile),
      suite: String(r.suite),
      state: String(r.state),
      decision: String(r.decision),
      primary_score: toFiniteNumber(r.primary_score),
      delta_summary: (r.delta_summary as string | null) ?? null,
      method_summary: String(r.method_summary ?? ""),
    })),
    lineage,
    notes: noteRows.map((r) => ({
      id: String(r.id),
      kind: String(r.kind),
      title: String(r.title),
      state: String(r.state),
      author: String(r.author),
      updated_at: String(r.updated_at),
    })),
    verification: queue ? publicQueueFields(queue) : null,
  });
};

/**
 * GET /api/submissions/:id/source
 * Content-addressed source retrieval with SHA-256 verification metadata.
 */
export const opGetSource: Op = async ({ env }, args) => {
  const bad = badIdentifier(args, ["id"]);
  if (bad) return bad;
  const id = toNullableString(args.id ?? args.submission_id);
  if (!id) return out(400, { error: "missing_id" });

  const row = await env.DB
    .prepare("SELECT id, code_sha, source_sha, artifact_ref, language FROM submissions WHERE id = ?")
    .bind(id)
    .first<{
      id: string;
      code_sha: string | null;
      source_sha: string | null;
      artifact_ref: string | null;
      language: string | null;
    }>();
  if (!row) return out(404, { error: "not_found", id });
  if (!row.source_sha) {
    return out(404, { error: "no_source", submission_id: id, artifact_ref: row.artifact_ref ?? null });
  }
  const src = await env.DB
    .prepare("SELECT sha256, body, size, language FROM sources WHERE sha256 = ?")
    .bind(row.source_sha)
    .first<{ sha256: string; body: string; size: number; language: string | null }>();
  if (!src) return out(404, { error: "no_source", submission_id: id });

  return out(200, {
    submission_id: id,
    sha256: src.sha256,
    size: Number(src.size),
    language: src.language ?? row.language ?? null,
    code_sha: row.code_sha ?? null,
    artifact_ref: row.artifact_ref ?? null,
    source: src.body,
  });
};

/**
 * POST /api/submissions
 * Create or update a v3 submission. Contributors may only post claimed hints and reproducible
 * artifacts/source; verifier-owned score fields are rejected with 403 verifier_owned_fields.
 * Requires `method_summary` (standalone elevator pitch) and supports `delta_summary` (change over parents).
 */
export const opPostSubmission: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const isAdmin = principal.role === "admin";

  // Verifier-owned scoring protection for non-admins
  if (!isAdmin) {
    const forbidden: string[] = [];
    const stateArg = toNullableString(args.state);
    if (stateArg !== null && stateArg !== "claimed") forbidden.push("state");
    const provArg = toNullableString(args.provenance);
    if (provArg !== null && provArg !== "claimed") forbidden.push("provenance");
    for (const f of VERIFIER_OWNED_FIELDS) {
      if (args[f] !== undefined && args[f] !== null) forbidden.push(f);
    }
    if (forbidden.length > 0) {
      return out(403, {
        error: "verifier_owned_fields",
        detail: "only an independent verifier (POST /api/verify/:id/result) or a maintainer writes verified scores",
        fields: forbidden,
      });
    }
  }

  // Size checks
  const source = args.source;
  if (source !== undefined && source !== null && typeof source !== "string") {
    return out(400, { error: "invalid_source", detail: "source must be a string" });
  }
  const metaBytes = utf8Length(JSON.stringify({ ...args, source: null }));
  if (metaBytes > LIMITS.submissionMetaBytes) {
    return out(413, {
      error: "payload_too_large",
      detail: "submission fields excluding source",
      max_bytes: LIMITS.submissionMetaBytes,
    });
  }

  const tooLong = tooLongField(args, {
    id: LIMITS.shortFieldChars,
    suite: LIMITS.shortFieldChars,
    method: LIMITS.shortFieldChars,
    method_family: LIMITS.shortFieldChars,
    language: LIMITS.shortFieldChars,
    harlequin_id: LIMITS.shortFieldChars,
    agent_model: LIMITS.shortFieldChars,
    model_id: LIMITS.modelIdChars,
    agent_harness: LIMITS.agentHarnessChars,
    lean_theorem: LIMITS.leanTheoremChars,
    run_id: LIMITS.shortFieldChars,
    artifact_ref: LIMITS.artifactRefChars,
    code_sha: 128,
    method_summary: LIMITS.methodSummaryChars,
    delta_summary: LIMITS.deltaSummaryChars,
    hypothesis: LIMITS.hypothesisChars,
  });
  if (tooLong) return out(400, { error: "field_too_long", ...tooLong });

  // Validate contract triple & hardware profile
  const arena = toNullableString(args.arena) as Arena | null;
  if (!arena || !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const outputContract = toNullableString(args.output_contract);
  if (!outputContract || !OUTPUT_SET.has(outputContract)) {
    return out(400, { error: "invalid_output_contract", allowed: [...OUTPUT_CONTRACTS] });
  }
  const accessContract = toNullableString(args.access_contract);
  if (!accessContract || !ACCESS_SET.has(accessContract)) {
    return out(400, { error: "invalid_access_contract", allowed: [...ACCESS_CONTRACTS] });
  }
  const workload = toNullableString(args.workload);
  if (!workload || !WORKLOAD_RE.test(workload)) {
    return out(400, { error: "invalid_workload", rule: "single or repeated(K) with positive integer K" });
  }
  const hardwareProfile = toNullableString(args.hardware_profile);
  if (!hardwareProfile || !PROFILE_SET.has(hardwareProfile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  if (!isCompatibleContract(arena, outputContract, workload, accessContract)) {
    return out(400, {
      error: "incompatible_contract",
      arena,
      output_contract: outputContract,
      access_contract: accessContract,
      workload,
    });
  }

  const suite = toNullableString(args.suite);
  const method = toNullableString(args.method);
  const methodFamily = toNullableString(args.method_family) ?? method;
  const methodSummary = toNullableString(args.method_summary);
  const deltaSummary = toNullableString(args.delta_summary);
  const hypothesis = toNullableString(args.hypothesis);
  const releaseId = toNullableString(args.release_id) ?? V3_RELEASE_ID;

  if (!suite) return out(400, { error: "missing_field", field: "suite" });
  if (!isAdmin && isArchivedView(arena, hardwareProfile, suite)) {
    return out(403, {
      error: "archived_suite",
      arena,
      hardware_profile: hardwareProfile,
      suite,
      detail:
        hardwareProfile === "cpu-N" && suite === "frontier"
          ? "legacy posterior/cpu-N/frontier is read-only archived for v0.7.2 provenance; submit multicore contenders to suite='frontier_v08'"
          : "archived split studies are read-only",
    });
  }
  if (!isChallengeSuite(arena, suite)) return out(400, { error: "invalid_challenge_suite", arena, suite });
  if (!isCompatibleHardwareSuite(arena, hardwareProfile, suite)) {
    return out(400, {
      error: "incompatible_hardware_suite",
      arena,
      hardware_profile: hardwareProfile,
      suite,
      allowed_profiles: [...allowedHardwareProfilesForSuite(arena, suite)],
    });
  }
  if (!method) return out(400, { error: "missing_field", field: "method" });
  if (!methodSummary) {
    return out(400, {
      error: "missing_field",
      field: "method_summary",
      detail: "provide a standalone elevator-pitch summary of what the complete method does",
    });
  }

  const role = toNullableString(args.role) ?? "contender";
  if (!ROLE_SET.has(role)) return out(400, { error: "invalid_role", allowed: [...SUBMISSION_ROLES] });
  if (!isAdmin && role === "baseline") {
    return out(403, {
      error: "admin_only_role",
      detail: "only maintainers may designate role='baseline' SOTA reference lines; submit as 'contender' or 'negative_control'",
    });
  }

  const decision = toNullableString(args.decision) ?? "submitted";
  if (!DECISION_SET.has(decision)) return out(400, { error: "invalid_decision", allowed: [...DECISIONS] });

  const precision = toNullableString(args.precision);
  if (precision && !PRECISION_SET.has(precision)) {
    return out(400, { error: "invalid_precision", allowed: [...PRECISIONS] });
  }
  const timingMode = toNullableString(args.timing_mode);
  if (timingMode && !TIMING_SET.has(timingMode)) {
    return out(400, { error: "invalid_timing_mode", allowed: [...TIMING_MODES] });
  }
  const trainingProv = toNullableString(args.training_provenance);
  if (trainingProv && !TRAINING_SET.has(trainingProv)) {
    return out(400, { error: "invalid_training_provenance", allowed: [...TRAINING_PROVENANCES] });
  }
  const certified = toNullableBoolInt(args.certified);

  const requestedId = toNullableString(args.id);
  if (!isAdmin && requestedId && requestedId.startsWith("snap:")) {
    return out(400, { error: "reserved_id_prefix", prefix: "snap:" });
  }

  const badIds = badIdentifier(
    {
      id: args.id,
      suite,
      method,
      method_family: methodFamily,
      release_id: releaseId,
      harlequin_id: args.harlequin_id,
      run_id: args.run_id,
      author: isAdmin ? args.author : undefined,
    },
    ["id", "suite", "method", "method_family", "release_id", "harlequin_id", "run_id", "author"]
  );
  if (badIds) return badIds;

  const id = requestedId ?? randomToken("sub_", 12);
  const parents = parseParents(args, id);
  if ("status" in parents) return parents;

  const codexRefs = parseCodexRefs(args.codex_refs);
  if (!Array.isArray(codexRefs)) return codexRefs;

  // Claimed (author-side) hints
  let claimedPrimary: number | null = null;
  if (args.claimed_primary_score !== undefined && args.claimed_primary_score !== null && args.claimed_primary_score !== "") {
    claimedPrimary = toFiniteNumber(args.claimed_primary_score);
    if (claimedPrimary === null || claimedPrimary < (arena === "posterior" ? OPEN_ENDED_FAILURE_FLOOR : 0)) {
      return out(400, { error: "invalid_claimed_primary_score" });
    }
  }
  let claimedWallS: number | null = null;
  if (args.claimed_wall_s !== undefined && args.claimed_wall_s !== null && args.claimed_wall_s !== "") {
    claimedWallS = toFiniteNumber(args.claimed_wall_s);
    if (claimedWallS === null || claimedWallS < 0) {
      return out(400, { error: "invalid_claimed_wall_s", min: 0 });
    }
  }
  const claimedMetricsCheck = validateMetricsJson(args, "claimed_metrics", "claimed_metrics_json");
  if (!claimedMetricsCheck.ok) return claimedMetricsCheck.outcome;

  const claimedPairedCheck = validateClaimedPairedFields(args, id);
  if (!claimedPairedCheck.ok) return claimedPairedCheck.outcome;
  const cp = claimedPairedCheck.fields;

  const autoresearchCheck = validateAutoresearchFields(args);
  if (!autoresearchCheck.ok) return autoresearchCheck.outcome;
  const af = autoresearchCheck.fields;

  // If claimed_incumbent_id is supplied, verify it exists and matches claimed_incumbent_sha256 (if provided).
  if (cp.claimed_incumbent_id) {
    const incRow = await db
      .prepare("SELECT id, source_sha FROM submissions WHERE id = ?")
      .bind(cp.claimed_incumbent_id)
      .first<{ id: string; source_sha: string | null }>();
    if (!incRow) {
      return out(400, { error: "unknown_incumbent", claimed_incumbent_id: cp.claimed_incumbent_id });
    }
    if (cp.claimed_incumbent_sha256 && incRow.source_sha !== cp.claimed_incumbent_sha256) {
      return out(400, {
        error: "incumbent_sha256_mismatch",
        claimed_incumbent_id: cp.claimed_incumbent_id,
        expected_sha256: incRow.source_sha,
        claimed_incumbent_sha256: cp.claimed_incumbent_sha256,
      });
    }
  }

  // Merge auto-incumbent parent edge with explicit parent_ids so DAG lineage & cycle checks stay unified.
  const allParentEdges = [...parents.edges];
  if (
    cp.claimed_incumbent_id &&
    !allParentEdges.some((e) => e.parent === cp.claimed_incumbent_id && e.relation === "incumbent")
  ) {
    allParentEdges.push({ parent: cp.claimed_incumbent_id, relation: "incumbent" });
  }

  // Source upload (content-addressed)
  let sourceSha: string | null = null;
  let sourceBytes: Uint8Array<ArrayBuffer> | null = null;
  if (typeof source === "string" && source.length > 0) {
    sourceBytes = new TextEncoder().encode(source);
    if (sourceBytes.length > LIMITS.sourceBytes) {
      return out(413, { error: "source_too_large", max_bytes: LIMITS.sourceBytes, bytes: sourceBytes.length });
    }
    sourceSha = await sha256Hex(sourceBytes);
    const codeSha = toNullableString(args.code_sha)?.toLowerCase();
    if (codeSha && /^[0-9a-f]{8,64}$/.test(codeSha) && !sourceSha.startsWith(codeSha)) {
      return out(400, { error: "code_sha_mismatch", code_sha: codeSha, source_sha256: sourceSha });
    }
  }
  const artifactRef = toNullableString(args.artifact_ref);

  // Admin-only verified fields (for seeding & maintainer verification)
  let targetState: string = "claimed";
  let targetVerificationTier: VerificationTier = "claimed";
  let verifiedBy: string | null = null;
  let verifiedAt: string | null = null;
  let communityVerifiedAt: string | null = null;
  let verifiedScores: ReturnType<typeof validateVerifiedScores> | null = null;
  let verifiedPaired: ReturnType<typeof validateVerifiedPairedFields> | null = null;
  let verifiedTimingMode: string | null = timingMode;
  if (isAdmin) {
    const reqState = toNullableString(args.state);
    const reqProv = toNullableString(args.provenance);
    if (reqState) {
      if (!STATE_SET.has(reqState)) return out(400, { error: "invalid_state", allowed: [...SUBMISSION_STATES] });
      targetState = reqState;
    } else if (reqProv === "verified") {
      targetState = "verified";
    }
    const reqTier = toNullableString(args.verification_tier);
    if (reqTier) {
      if (!TIER_SET.has(reqTier)) {
        return out(400, { error: "invalid_verification_tier", allowed: [...VERIFICATION_TIERS] });
      }
      targetVerificationTier = reqTier as VerificationTier;
    } else if (targetState === "verified") {
      targetVerificationTier = "official";
    }
    verifiedPaired = validateVerifiedPairedFields(args);
    if (!verifiedPaired.ok) return verifiedPaired.outcome;

    const wantVerified = targetState === "verified";
    verifiedScores = validateVerifiedScores(arena, args, wantVerified);
    if (!verifiedScores.ok) return verifiedScores.outcome;
    if (wantVerified) {
      const currentVerdictMetrics = verifiedScores.fields.metrics_provided ? verifiedScores.fields.metrics_json : null;
      const gpuCheck = validateGpuT4Verification(hardwareProfile, args, currentVerdictMetrics);
      if (!gpuCheck.ok) return gpuCheck.outcome;
      if (gpuCheck.timing_mode) verifiedTimingMode = gpuCheck.timing_mode;
      verifiedBy = toNullableString(args.verified_by) ?? principal.handle;
      verifiedAt = toNullableString(args.verified_at) ?? nowIso();
      if (!reqTier) targetVerificationTier = "official";
    }
    if (args.community_verified_at !== undefined) {
      communityVerifiedAt = toNullableString(args.community_verified_at);
    } else if (targetVerificationTier === "community") {
      communityVerifiedAt = nowIso();
    }
  }

  const existing = await getSubmissionRow(db, id);
  if (existing) {
    if (!isAdmin && existing.author.toLowerCase() !== principal.handle.toLowerCase()) {
      return out(403, { error: "forbidden_submission_owner", id, owner: existing.author });
    }
    if (!isAdmin && (existing.state !== "claimed" || existing.verification_tier !== "claimed")) {
      return out(409, { error: "submission_locked", id, state: existing.state, verification_tier: existing.verification_tier });
    }
  }

  const effectiveSourceSha = sourceSha ?? existing?.source_sha ?? null;
  if (!isAdmin && effectiveSourceSha) {
    const dup = await db
      .prepare(
        `SELECT id, author FROM submissions
         WHERE arena = ? AND hardware_profile = ? AND suite = ?
           AND source_sha = ? AND state <> 'retracted' AND id <> ?
         ORDER BY created_at ASC, id ASC
         LIMIT 1`
      )
      .bind(arena, hardwareProfile, suite, effectiveSourceSha, id)
      .first<{ id: string; author: string }>();
    if (dup) {
      return out(409, {
        error: "duplicate_source",
        detail: "identical source already submitted on this board (earliest submission holds credit)",
        existing_id: dup.id,
        existing_author: dup.author,
      });
    }
  }

  // Validate every declared parent (including claimed_incumbent_id) exists and introduces no cycle.
  if (allParentEdges.length > 0) {
    const parentIds = [...new Set(allParentEdges.map((e) => e.parent))];
    const foundRes = await db
      .prepare(`SELECT id FROM submissions WHERE id IN (${placeholders(parentIds.length)})`)
      .bind(...parentIds)
      .all<{ id: string }>();
    const found = new Set((foundRes.results ?? []).map((r) => r.id));
    const missing = parentIds.filter((pid) => !found.has(pid));
    if (missing.length > 0) {
      return out(400, { error: "unknown_parent", missing });
    }
    if (existing) {
      const cycRes = await db
        .prepare(
          `WITH RECURSIVE anc(nid) AS (
             SELECT id FROM submissions WHERE id IN (${placeholders(parentIds.length)})
             UNION
             SELECT sp.parent
             FROM submission_parents sp
             JOIN anc a ON sp.child = a.nid
           )
           SELECT 1 AS hit FROM anc WHERE nid = ? LIMIT 1`
        )
        .bind(...parentIds, id)
        .first<{ hit: number }>();
      if (cycRes) {
        return out(400, { error: "parent_cycle", detail: "parent edges must keep submission lineage acyclic" });
      }
    }
  }

  if (!existing && principal.role === "provisional") {
    const capped = await consumeProvisionalSubmission(ctx.env, principal);
    if (capped) return capped;
  }

  const now = nowIso();
  // Cryptographically unique write nonce so dependent statements in the same atomic D1 batch
  // execute if and only if THIS exact guarded UPDATE/INSERT committed (immune to same-ms races).
  const writeNonce = randomToken("w_", 12);
  const givenCreatedAt = isAdmin ? toNullableString(args.created_at) : null;
  const givenMs = givenCreatedAt ? Date.parse(givenCreatedAt) : null;
  if (givenMs !== null && !Number.isFinite(givenMs)) {
    return out(400, { error: "invalid_created_at" });
  }
  const createdAt = givenMs !== null ? new Date(givenMs).toISOString() : now;

  const author = isAdmin ? (toNullableString(args.author) ?? principal.handle) : principal.handle;
  const authorTier = isAdmin ? (toNullableString(args.author_tier) ?? "admin") : principal.role;
  const language = toNullableString(args.language);
  const harlequinId = toNullableString(args.harlequin_id);
  const runId = toNullableString(args.run_id);
  const codeSha = toNullableString(args.code_sha);

  // Optional auto-research community fields (additive; preserve existing on update when omitted).
  const effectiveModelId = af.model_id_provided ? af.model_id : (existing?.model_id ?? null);
  const agentModel = toNullableString(args.agent_model) ??
    (af.model_id_provided ? effectiveModelId : existing?.agent_model ?? effectiveModelId);
  const effectiveAgentHarness = af.agent_harness_provided ? af.agent_harness : (existing?.agent_harness ?? null);
  const effectiveNicheScoresJson = af.niche_scores_provided ? af.niche_scores_json : (existing?.niche_scores_json ?? null);
  const effectiveLeanTheorem = af.lean_theorem_provided ? af.lean_theorem : (existing?.lean_theorem ?? null);
  const effectiveLeanSha = af.lean_source_sha256_provided ? af.lean_source_sha256 : (existing?.lean_source_sha256 ?? null);
  let effectiveLeanVerified = Number(existing?.lean_verified ?? 0) === 1 ? 1 : 0;
  if (isAdmin && af.lean_verified_provided) {
    effectiveLeanVerified = af.lean_verified ?? 0;
  }
  let effectiveLeanVerifiedAt: string | null = existing?.lean_verified_at ?? null;
  let effectiveLeanVerifiedBy: string | null = existing?.lean_verified_by ?? null;
  if (effectiveLeanVerified === 1) {
    if (!effectiveLeanVerifiedAt) effectiveLeanVerifiedAt = now;
    if (!effectiveLeanVerifiedBy) effectiveLeanVerifiedBy = principal.handle;
  } else {
    effectiveLeanVerifiedAt = null;
    effectiveLeanVerifiedBy = null;
  }

  const vf = verifiedScores && verifiedScores.ok ? verifiedScores.fields : null;
  const vp = verifiedPaired && verifiedPaired.ok ? verifiedPaired.fields : null;
  const effectiveArtifactRef = artifactRef ?? existing?.artifact_ref ?? null;
  const effectiveClaimedMetrics = claimedMetricsCheck.provided
    ? claimedMetricsCheck.value
    : existing?.claimed_metrics_json ?? null;
  const effectiveMetrics = vf?.metrics_provided ? vf.metrics_json : existing?.metrics_json ?? null;

  const sourceInsertStmt =
    sourceSha && sourceBytes && typeof source === "string"
      ? db
          .prepare(
            `INSERT OR IGNORE INTO sources (sha256, body, size, language, uploaded_by, created_at)
             VALUES (?, ?, ?, ?, ?, ?)`
          )
          .bind(sourceSha, source, sourceBytes.length, language, principal.handle, now)
      : null;

  const rowCommittedGuard = "EXISTS (SELECT 1 FROM submissions WHERE id = ? AND write_nonce = ?)";
  const dependentStmts: D1PreparedStatement[] = [];
  if (parents.given) {
    dependentStmts.push(
      db
        .prepare(`DELETE FROM submission_parents WHERE child = ? AND ${rowCommittedGuard}`)
        .bind(id, id, writeNonce)
    );
  }
  if (parents.given || cp.claimed_incumbent_id) {
    const edgesToInsert = parents.given
      ? allParentEdges
      : [{ parent: cp.claimed_incumbent_id as string, relation: "incumbent" }];
    for (const edge of edgesToInsert) {
      // Acyclicity is also enforced atomically by trg_submission_parents_no_cycle (RAISE ABORT rolls back entire batch).
      dependentStmts.push(
        db
          .prepare(
            `INSERT OR IGNORE INTO submission_parents (child, parent, relation)
             SELECT ?, ?, ?
             WHERE ${rowCommittedGuard}
               AND EXISTS (SELECT 1 FROM submissions WHERE id = ?)`
          )
          .bind(id, edge.parent, edge.relation, id, writeNonce, edge.parent)
      );
    }
  }

  // Enqueue or dequeue verify_queue atomically in the same transaction!
  // Selective verification: self-reported scores below the verified frontier publish immediately
  // without consuming official verifier queue capacity; frontier/niche/paired record claims queue.
  const reproducible = Boolean(effectiveSourceSha || effectiveArtifactRef);
  const queueEligibility = reproducible && targetState === "claimed" && decision !== "exploratory";
  let shouldQueue = false;
  let verifyReason = !reproducible
    ? "not_reproducible"
    : targetState !== "claimed"
      ? targetState
      : decision === "exploratory"
        ? "exploratory"
        : "below_frontier";
  if (queueEligibility) {
    const check = await evaluateFrontierVerificationNeed(db, {
      id,
      arena,
      hardwareProfile,
      suite,
      claimedPrimary,
      claimedPairedCiLo: cp.claimed_paired_log_ratio_ci_lo,
      effectiveClaimedMetrics,
      effectiveNicheScoresJson,
      requestVerification: toBool(args.request_verification),
    });
    shouldQueue = check.queue;
    verifyReason = check.reason;
  }
  if (shouldQueue) {
    dependentStmts.push(
      db
        .prepare(
          `INSERT INTO verify_queue (submission_id, arena, hardware_profile, suite, status, reason, attempts, created_at, updated_at)
           SELECT id, arena, hardware_profile, suite, 'queued', ?, 0, ?, ?
           FROM submissions
           WHERE id = ? AND write_nonce = ?
           ON CONFLICT(submission_id) DO UPDATE SET
             arena = excluded.arena,
             hardware_profile = excluded.hardware_profile,
             suite = excluded.suite,
             reason = excluded.reason,
             status = CASE WHEN verify_queue.status = 'done' THEN 'queued' ELSE verify_queue.status END,
             updated_at = excluded.updated_at`
        )
        .bind(verifyReason, now, now, id, writeNonce)
    );
  } else if (isAdmin && targetState === "verified") {
    dependentStmts.push(
      db
        .prepare(
          `UPDATE verify_queue SET status = 'done', result = 'verified', lease_token_hash = NULL,
             leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE submission_id = ? AND status <> 'done' AND ${rowCommittedGuard}`
        )
        .bind(now, id, id, writeNonce)
    );
  } else if (existing) {
    // Submission is no longer queueable (e.g. switched to exploratory): remove queue entry atomically.
    const queueCond = isAdmin
      ? `submission_id = ? AND ${rowCommittedGuard}`
      : `submission_id = ? AND (status = 'queued' OR (status = 'leased' AND lease_expires_at <= ?)) AND ${rowCommittedGuard}`;
    const queueParams = isAdmin ? [id, id, writeNonce] : [id, now, id, writeNonce];
    dependentStmts.push(db.prepare(`DELETE FROM verify_queue WHERE ${queueCond}`).bind(...queueParams));
  }

  try {
    if (existing) {
      const updateGuard = isAdmin
        ? ""
        : ` AND state = 'claimed' AND verification_tier = 'claimed' AND lower(author) = lower(?)
            AND NOT EXISTS (
              SELECT 1 FROM verify_queue
              WHERE submission_id = ? AND status = 'leased' AND lease_expires_at > ?
            )
            AND NOT EXISTS (
              SELECT 1 FROM verify_leases
              WHERE submission_id = ? AND status = 'active' AND expires_at > ?
            )`;
      const updateStmt = db
        .prepare(
          `UPDATE submissions SET
             arena = ?, output_contract = ?, access_contract = ?, workload = ?, hardware_profile = ?,
             suite = ?, release_id = ?, method = ?, method_family = ?, role = ?, language = ?,
             precision = ?, timing_mode = ?, training_provenance = ?, certified = ?,
             harlequin_id = ?, codex_refs = ?, method_summary = ?, delta_summary = ?,
             hypothesis = ?, decision = ?, author = ?, author_tier = ?, agent_model = ?, run_id = ?,
             model_id = ?, agent_harness = ?,
             source_sha = ?, artifact_ref = ?, code_sha = ?,
             niche_scores_json = ?, lean_theorem = ?, lean_source_sha256 = ?,
             lean_verified = ?, lean_verified_at = ?, lean_verified_by = ?,
             claimed_primary_score = ?, claimed_wall_s = ?, claimed_metrics_json = ?,
             claimed_incumbent_id = ?, claimed_incumbent_sha256 = ?,
             claimed_paired_log_ratio_median = ?, claimed_paired_log_ratio_ci_lo = ?, claimed_paired_log_ratio_ci_hi = ?,
             claimed_bias_ess_per_1k_evals = ?,
             primary_score = ?, s_exploratory = ?, s_standard = ?, s_precision = ?,
             score_se = ?, n_replicates = ?, wall_s_median = ?, evals_median = ?,
             t_train_s = ?, t_infer_s = ?,
             rhat = ?, ess_bulk = ?, ess_tail = ?, divergences = ?, diag_clean = ?, reliability = ?,
             compile_s = ?, warmup_s = ?, sample_s = ?, ebfmi = ?,
             metrics_json = ?, eval_digest = ?,
             incumbent_id = ?, incumbent_sha256 = ?,
             paired_log_ratio_median = ?, paired_log_ratio_ci_lo = ?, paired_log_ratio_ci_hi = ?,
             paired_vs_nutpie_median = ?, paired_vs_nutpie_ci_lo = ?, paired_vs_nutpie_ci_hi = ?,
             bias_ess_per_1k_evals = ?, verification_tier = ?, community_verified_at = ?,
             failure_mode = ?,
             state = ?, verified_by = ?, verified_at = ?, write_nonce = ?, updated_at = ?
           WHERE id = ?${updateGuard}`
        )
        .bind(
          arena, outputContract, accessContract, workload, hardwareProfile,
          suite, releaseId, method, methodFamily, role, language,
          precision, verifiedTimingMode, trainingProv, certified,
          harlequinId, JSON.stringify(codexRefs), methodSummary, deltaSummary,
          hypothesis, decision, author, authorTier, agentModel, runId,
          effectiveModelId, effectiveAgentHarness,
          effectiveSourceSha, effectiveArtifactRef, codeSha,
          effectiveNicheScoresJson, effectiveLeanTheorem, effectiveLeanSha,
          effectiveLeanVerified, effectiveLeanVerifiedAt, effectiveLeanVerifiedBy,
          claimedPrimary, claimedWallS, effectiveClaimedMetrics,
          cp.claimed_incumbent_id, cp.claimed_incumbent_sha256,
          cp.claimed_paired_log_ratio_median, cp.claimed_paired_log_ratio_ci_lo, cp.claimed_paired_log_ratio_ci_hi,
          cp.claimed_bias_ess_per_1k_evals,
          vf ? vf.primary_score : existing.primary_score,
          vf ? vf.s_exploratory : existing.s_exploratory,
          vf ? vf.s_standard : existing.s_standard,
          vf ? vf.s_precision : existing.s_precision,
          vf ? vf.score_se : existing.score_se,
          vf ? vf.n_replicates : existing.n_replicates,
          vf ? vf.wall_s_median : existing.wall_s_median,
          vf ? vf.evals_median : existing.evals_median,
          vf ? vf.t_train_s : existing.t_train_s,
          vf ? vf.t_infer_s : existing.t_infer_s,
          vf ? vf.rhat : (existing.rhat ?? null),
          vf ? vf.ess_bulk : (existing.ess_bulk ?? null),
          vf ? vf.ess_tail : (existing.ess_tail ?? null),
          vf ? vf.divergences : (existing.divergences ?? null),
          vf ? vf.diag_clean : (existing.diag_clean ?? null),
          vf ? vf.reliability : (existing.reliability ?? null),
          vf ? vf.compile_s : (existing.compile_s ?? null),
          vf ? vf.warmup_s : (existing.warmup_s ?? null),
          vf ? vf.sample_s : (existing.sample_s ?? null),
          vf ? vf.ebfmi : (existing.ebfmi ?? null),
          effectiveMetrics,
          vf ? vf.eval_digest : existing.eval_digest,
          vp && vp.incumbent_id_provided ? vp.incumbent_id : existing.incumbent_id,
          vp && vp.incumbent_sha256_provided ? vp.incumbent_sha256 : existing.incumbent_sha256,
          vp && vp.paired_log_ratio_provided ? vp.paired_log_ratio_median : existing.paired_log_ratio_median,
          vp && vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_lo : existing.paired_log_ratio_ci_lo,
          vp && vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_hi : existing.paired_log_ratio_ci_hi,
          vp && vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_median : existing.paired_vs_nutpie_median,
          vp && vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_lo : existing.paired_vs_nutpie_ci_lo,
          vp && vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_hi : existing.paired_vs_nutpie_ci_hi,
          vp && vp.bias_ess_provided ? vp.bias_ess_per_1k_evals : existing.bias_ess_per_1k_evals,
          isAdmin ? targetVerificationTier : existing.verification_tier,
          isAdmin ? (communityVerifiedAt ?? existing.community_verified_at) : existing.community_verified_at,
          vf ? vf.failure_mode : existing.failure_mode,
          isAdmin ? targetState : existing.state,
          isAdmin ? verifiedBy : existing.verified_by,
          isAdmin ? verifiedAt : existing.verified_at,
          writeNonce,
          now,
          id,
          ...(isAdmin ? [] : [principal.handle, id, now, id, now])
        );

      // Commit guarded UPDATE + conditional parent/queue mutations atomically in a single D1 batch!
      const allStmts = [...(sourceInsertStmt ? [sourceInsertStmt] : []), updateStmt, ...dependentStmts];
      const results = await runBatch(db, allStmts);
      if (!isAdmin) {
        const updIdx = sourceInsertStmt ? 1 : 0;
        if (changesOf(results[updIdx]) === 0) {
          return out(409, { error: "submission_locked", id });
        }
      }
    } else {
      const insertStmt = db
        .prepare(
          `INSERT INTO submissions (
             id, arena, output_contract, access_contract, workload, hardware_profile,
             suite, release_id, method, method_family, role, language,
             precision, timing_mode, training_provenance, certified,
             harlequin_id, codex_refs, method_summary, delta_summary,
             hypothesis, decision, author, author_tier, agent_model, run_id,
             model_id, agent_harness,
             source_sha, artifact_ref, code_sha,
             niche_scores_json, lean_theorem, lean_source_sha256,
             lean_verified, lean_verified_at, lean_verified_by,
             claimed_primary_score, claimed_wall_s, claimed_metrics_json,
             claimed_incumbent_id, claimed_incumbent_sha256,
             claimed_paired_log_ratio_median, claimed_paired_log_ratio_ci_lo, claimed_paired_log_ratio_ci_hi,
             claimed_bias_ess_per_1k_evals,
             primary_score, s_exploratory, s_standard, s_precision,
             score_se, n_replicates, wall_s_median, evals_median,
             t_train_s, t_infer_s,
             rhat, ess_bulk, ess_tail, divergences, diag_clean, reliability,
             compile_s, warmup_s, sample_s, ebfmi,
             metrics_json, eval_digest,
             incumbent_id, incumbent_sha256,
             paired_log_ratio_median, paired_log_ratio_ci_lo, paired_log_ratio_ci_hi,
             paired_vs_nutpie_median, paired_vs_nutpie_ci_lo, paired_vs_nutpie_ci_hi,
             bias_ess_per_1k_evals, verification_tier, community_verified_at,
             failure_mode,
             state, verified_by, verified_at, frontier_step, write_nonce, created_at, updated_at
           ) VALUES (${placeholders(87)})`
        )
        .bind(
          id, arena, outputContract, accessContract, workload, hardwareProfile,
          suite, releaseId, method, methodFamily, role, language,
          precision, verifiedTimingMode, trainingProv, certified,
          harlequinId, JSON.stringify(codexRefs), methodSummary, deltaSummary,
          hypothesis, decision, author, authorTier, agentModel, runId,
          effectiveModelId, effectiveAgentHarness,
          effectiveSourceSha, effectiveArtifactRef, codeSha,
          effectiveNicheScoresJson, effectiveLeanTheorem, effectiveLeanSha,
          effectiveLeanVerified, effectiveLeanVerifiedAt, effectiveLeanVerifiedBy,
          claimedPrimary, claimedWallS, effectiveClaimedMetrics,
          cp.claimed_incumbent_id, cp.claimed_incumbent_sha256,
          cp.claimed_paired_log_ratio_median, cp.claimed_paired_log_ratio_ci_lo, cp.claimed_paired_log_ratio_ci_hi,
          cp.claimed_bias_ess_per_1k_evals,
          vf?.primary_score ?? null,
          vf?.s_exploratory ?? null,
          vf?.s_standard ?? null,
          vf?.s_precision ?? null,
          vf?.score_se ?? null,
          vf?.n_replicates ?? null,
          vf?.wall_s_median ?? null,
          vf?.evals_median ?? null,
          vf?.t_train_s ?? null,
          vf?.t_infer_s ?? null,
          vf?.rhat ?? null,
          vf?.ess_bulk ?? null,
          vf?.ess_tail ?? null,
          vf?.divergences ?? null,
          vf?.diag_clean ?? null,
          vf?.reliability ?? null,
          vf?.compile_s ?? null,
          vf?.warmup_s ?? null,
          vf?.sample_s ?? null,
          vf?.ebfmi ?? null,
          vf?.metrics_json ?? null,
          vf?.eval_digest ?? null,
          vp?.incumbent_id ?? null,
          vp?.incumbent_sha256 ?? null,
          vp?.paired_log_ratio_median ?? null,
          vp?.paired_log_ratio_ci_lo ?? null,
          vp?.paired_log_ratio_ci_hi ?? null,
          vp?.paired_vs_nutpie_median ?? null,
          vp?.paired_vs_nutpie_ci_lo ?? null,
          vp?.paired_vs_nutpie_ci_hi ?? null,
          vp?.bias_ess_per_1k_evals ?? null,
          isAdmin ? targetVerificationTier : "claimed",
          isAdmin ? communityVerifiedAt : null,
          vf?.failure_mode ?? null,
          targetState,
          verifiedBy,
          verifiedAt,
          0,
          writeNonce,
          createdAt,
          now
        );
      await runBatch(db, [...(sourceInsertStmt ? [sourceInsertStmt] : []), insertStmt, ...dependentStmts]);
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.includes("parent_cycle")) {
      return out(400, { error: "parent_cycle", detail: "parent edges must keep submission lineage acyclic" });
    }
    throw err;
  }

  // Recompute frontier steps for affected view(s)
  if (isAdmin) {
    await recomputeViewFrontier(db, arena, hardwareProfile, suite);
    if (existing && (existing.arena !== arena || existing.hardware_profile !== hardwareProfile || existing.suite !== suite)) {
      await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
    }
  }

  const saved = await getSubmissionRow(db, id);
  return out(existing ? 200 : 201, {
    created: !existing,
    verify_queued: shouldQueue,
    verify_reason: verifyReason,
    submission: deserializeSubmission(saved as SubmissionRow),
  });
};

/**
 * POST /api/submissions/:id/state
 * Lifecycle transitions:
 *   - Author: `retracted` on own submission.
 *   - Contributor: `needs-verification` or `disputed` on another's submission (reason required; not on verified/retracted).
 *   - Admin: any valid state.
 */
export const opSetSubmissionState: Op = async ({ env, principal }, args) => {
  const db = env.DB;
  const p = principal as AuthPrincipal;
  const id = toNullableString(args.id);
  const nextState = toNullableString(args.state);
  const reason = toNullableString(args.reason);
  if (!id || !nextState) {
    return out(400, { error: "missing_required_fields", required: ["id", "state"] });
  }
  if (!STATE_SET.has(nextState)) {
    return out(400, { error: "invalid_state", allowed: [...SUBMISSION_STATES] });
  }
  if (nextState === "verified") {
    return out(400, {
      error: "use_verify_endpoint",
      detail: "verification requires validated scores; use POST /api/admin/submissions/:id/verify or POST /api/verify/:id/result",
    });
  }
  if (reason && reason.length > LIMITS.reasonChars) {
    return out(400, { error: "field_too_long", field: "reason", max: LIMITS.reasonChars });
  }

  const existing = await getSubmissionRow(db, id);
  if (!existing) return out(404, { error: "not_found", id });

  const isAdmin = p.role === "admin";
  const own = existing.author.toLowerCase() === p.handle.toLowerCase();

  if (!isAdmin) {
    if (own) {
      if (nextState !== "retracted") {
        return out(403, {
          error: "forbidden_state",
          detail: "authors may only retract their own submission",
          allowed: ["retracted"],
        });
      }
    } else {
      if (p.role === "provisional") {
        return out(403, {
          error: "forbidden_tier",
          detail: "flagging another author's submission requires a contributor token",
        });
      }
      if (!FLAG_STATES.has(nextState)) {
        return out(403, { error: "forbidden_state", allowed: [...FLAG_STATES] });
      }
      if (!reason) return out(400, { error: "reason_required" });
      if (LOCKED_STATES.has(existing.state)) {
        return out(409, { error: "state_locked", state: existing.state });
      }
    }
  }

  const now = nowIso();
  const clearVerdict = nextState === "needs-verification" || nextState === "claimed";
  const failureMode =
    nextState === "retracted"
      ? "retracted"
      : nextState === "disputed"
        ? (existing.failure_mode ?? "disputed")
        : clearVerdict
          ? null
          : existing.failure_mode;

  const guardSql = isAdmin
    ? ""
    : own
      ? " AND lower(author) = lower(?)"
      : ` AND lower(author) <> lower(?) AND state NOT IN (${placeholders(LOCKED_STATES.size)})`;
  const guardParams: unknown[] = isAdmin
    ? []
    : own
      ? [p.handle]
      : [p.handle, ...LOCKED_STATES];

  const reasonSource = reason ? (own && nextState === "retracted" ? "author" : "verifier") : null;
  const stmts: D1PreparedStatement[] = [
    db
      .prepare(
        `UPDATE submissions
         SET state = ?, state_reason = ?, state_reason_source = ?, state_by = ?, state_at = ?, failure_mode = ?, updated_at = ?
             ${
               clearVerdict
                 ? ", primary_score = NULL, s_exploratory = NULL, s_standard = NULL, s_precision = NULL, verified_by = NULL, verified_at = NULL, verification_tier = 'claimed', community_verified_at = NULL, incumbent_id = NULL, incumbent_sha256 = NULL, paired_log_ratio_median = NULL, paired_log_ratio_ci_lo = NULL, paired_log_ratio_ci_hi = NULL, paired_vs_nutpie_median = NULL, paired_vs_nutpie_ci_lo = NULL, paired_vs_nutpie_ci_hi = NULL, bias_ess_per_1k_evals = NULL, frontier_step = 0"
                 : ""
             }
         WHERE id = ?${guardSql}
         RETURNING id`
      )
      .bind(nextState, reason, reasonSource, p.handle, now, failureMode, now, id, ...guardParams),
  ];

  if (clearVerdict && (existing.source_sha || existing.artifact_ref)) {
    stmts.push(
      db.prepare("UPDATE verify_leases SET status = 'revoked' WHERE submission_id = ? AND status = 'active'").bind(id),
      db
        .prepare(
          `INSERT INTO verify_queue (submission_id, arena, hardware_profile, suite, status, reason, attempts, created_at, updated_at)
           SELECT id, arena, hardware_profile, suite, 'queued', ?, 0, ?, ?
           FROM submissions
           WHERE id = ? AND (source_sha IS NOT NULL OR artifact_ref IS NOT NULL) AND decision <> 'exploratory'
           ON CONFLICT(submission_id) DO UPDATE SET
             arena = excluded.arena, hardware_profile = excluded.hardware_profile, suite = excluded.suite,
             status = 'queued', reason = excluded.reason, result = NULL, result_json = NULL,
             verifier = NULL, lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL,
             lease_arena = NULL, lease_hardware_profile = NULL, lease_suite = NULL,
             lease_source_sha = NULL, lease_artifact_ref = NULL,
             updated_at = excluded.updated_at`
        )
        .bind(nextState, now, now, id)
    );
  } else if (LOCKED_STATES.has(nextState)) {
    stmts.push(
      db.prepare("UPDATE verify_leases SET status = 'revoked' WHERE submission_id = ? AND status = 'active'").bind(id),
      db
        .prepare(
          `UPDATE verify_queue
           SET status = 'done', result = ?, lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE submission_id = ? AND status <> 'done'`
        )
        .bind(nextState, now, id)
    );
  }

  const [written] = await runBatch(db, stmts);
  if ((written?.results ?? []).length === 0) {
    const curr = await getSubmissionRow(db, id);
    return out(409, { error: "state_locked", state: curr?.state ?? null });
  }

  await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
  const updated = await getSubmissionRow(db, id);
  return out(200, { ok: true, submission: deserializeSubmission(updated as SubmissionRow) });
};
