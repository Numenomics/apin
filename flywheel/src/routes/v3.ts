// apin v3 universal inference arena routes: /api/v3/overview, /api/v3/leaderboard, /api/v3/runs.

import type { Args, Op, Outcome } from "../types.ts";
import {
  ID_RE,
  ID_RULE,
  LIMITS,
  V3_ACCESS_CONTRACTS,
  V3_ARENAS,
  V3_HARDWARE_PROFILES,
  V3_OUTPUT_CONTRACTS,
  V3_PROVENANCE,
  V3_RELEASE_ID,
  V3_WORKLOAD_RE,
} from "../config.ts";
import {
  badIdentifier,
  changesOf,
  clampLimit,
  nowIso,
  out,
  parseJsonSafe,
  randomToken,
  serializeJsonField,
  toFiniteNumber,
  toNullableString,
  tooLongField,
  utf8Length,
} from "../utils.ts";

export interface V3RunRow {
  id: string;
  arena: string;
  output_contract: string;
  access_contract: string;
  workload: string;
  hardware_profile: string;
  suite: string;
  method: string;
  author: string;
  author_tier: string;
  agent_model: string | null;
  language: string | null;
  s_exploratory: number | null;
  s_standard: number | null;
  s_precision: number | null;
  primary_score: number;
  wall_s_median: number | null;
  evals_median: number | null;
  metrics_json: string | null;
  provenance: string;
  verified_by: string | null;
  verified_at: string | null;
  release_id: string;
  created_at: string;
}

const ARENA_SET = new Set<string>(V3_ARENAS);
const OUTPUT_SET = new Set<string>(V3_OUTPUT_CONTRACTS);
const ACCESS_SET = new Set<string>(V3_ACCESS_CONTRACTS);
const PROFILE_SET = new Set<string>(V3_HARDWARE_PROFILES);
const PROVENANCE_SET = new Set<string>(V3_PROVENANCE);

const ARENA_RANKING: Record<string, { direction: "asc" | "desc"; metric: string }> = {
  posterior: { direction: "desc", metric: "S(b, Standard) weighted avg" },
  evidence: { direction: "desc", metric: "S(b, Standard <=0.2 nats) weighted avg" },
  repeated: { direction: "asc", metric: "Energy Score (lower is better)" },
  audit: { direction: "desc", metric: "Sensitivity (TPR Overall)" },
  optimum: { direction: "desc", metric: "S(b, Standard <=1e-3 gap) weighted avg" },
  pde: { direction: "desc", metric: "S(b, Standard <=2e-2 rel L2) weighted avg" },
};

function rankingFor(arena: string | null): { direction: "asc" | "desc"; metric: string } {
  if (arena && ARENA_RANKING[arena]) return ARENA_RANKING[arena];
  return { direction: "desc", metric: "primary_score" };
}

function orderSqlFor(arena: string | null): string {
  const dir = rankingFor(arena).direction === "asc" ? "ASC" : "DESC";
  return `ORDER BY primary_score ${dir}, COALESCE(wall_s_median, 1e18) ASC, created_at DESC, id DESC`;
}

function isCompatibleContract(arena: string, outputContract: string, workload: string): boolean {
  if (arena === "posterior") {
    return (outputContract === "distribution" || outputContract === "queries") && workload === "single";
  }
  if (arena === "evidence") {
    return outputContract === "evidence" && workload === "single";
  }
  if (arena === "repeated") {
    return outputContract === "distribution" && workload.startsWith("repeated(");
  }
  if (arena === "audit") {
    return outputContract === "audit" && workload === "single";
  }
  if (arena === "optimum") {
    return outputContract === "optimum" && workload === "single";
  }
  if (arena === "pde") {
    return outputContract === "pde_solution" && workload === "single";
  }
  return false;
}

function formatV3Run(row: V3RunRow, rank?: number): Record<string, unknown> {
  const record: Record<string, unknown> = {
    id: row.id,
    arena: row.arena,
    output_contract: row.output_contract,
    access_contract: row.access_contract,
    workload: row.workload,
    hardware_profile: row.hardware_profile,
    suite: row.suite,
    method: row.method,
    author: row.author,
    author_tier: row.author_tier,
    agent_model: row.agent_model,
    language: row.language,
    s_exploratory: row.s_exploratory,
    s_standard: row.s_standard,
    s_precision: row.s_precision,
    primary_score: row.primary_score,
    wall_s_median: row.wall_s_median,
    evals_median: row.evals_median,
    metrics: parseJsonSafe<Record<string, unknown> | null>(row.metrics_json, null),
    provenance: row.provenance,
    verified_by: row.verified_by,
    verified_at: row.verified_at,
    release_id: row.release_id,
    created_at: row.created_at,
  };
  if (rank !== undefined) record.rank = rank;
  return record;
}

function validateOptionalUnitScore(args: Args, field: string): { ok: true; value: number | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined || args[field] === null || args[field] === "") {
    return { ok: true, value: null };
  }
  const num = toFiniteNumber(args[field]);
  if (num === null || num < 0 || num > 1) {
    return { ok: false, outcome: out(400, { error: "invalid_score_range", field, range: [0, 1] }) };
  }
  return { ok: true, value: num };
}

function validateOptionalNonNeg(args: Args, field: string): { ok: true; value: number | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined || args[field] === null || args[field] === "") {
    return { ok: true, value: null };
  }
  const num = toFiniteNumber(args[field]);
  if (num === null || num < 0) {
    return { ok: false, outcome: out(400, { error: "invalid_metric", field, min: 0 }) };
  }
  return { ok: true, value: num };
}

function validateMetricsInput(args: Args): { ok: true; provided: boolean; value: string | null } | { ok: false; outcome: Outcome } {
  const hasMetrics = args.metrics !== undefined;
  const hasMetricsJson = args.metrics_json !== undefined;
  if (!hasMetrics && !hasMetricsJson) {
    return { ok: true, provided: false, value: null };
  }
  const raw = hasMetrics ? args.metrics : args.metrics_json;
  if (raw === null || raw === "") {
    return { ok: true, provided: true, value: null };
  }
  let serialized: string | null;
  if (typeof raw === "string") {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") {
        return { ok: false, outcome: out(400, { error: "invalid_metrics_json" }) };
      }
      serialized = JSON.stringify(parsed);
    } catch {
      return { ok: false, outcome: out(400, { error: "invalid_metrics_json" }) };
    }
  } else if (typeof raw === "object") {
    serialized = serializeJsonField(raw);
  } else {
    return { ok: false, outcome: out(400, { error: "invalid_metrics_json" }) };
  }
  if (serialized !== null && utf8Length(serialized) > LIMITS.v3MetricsBytes) {
    return {
      ok: false,
      outcome: out(413, {
        error: "payload_too_large",
        field: "metrics_json",
        max_bytes: LIMITS.v3MetricsBytes,
      }),
    };
  }
  return { ok: true, provided: true, value: serialized };
}

/**
 * GET /api/v3/overview
 * Counts and top leaderboard entries per (arena, hardware_profile) view.
 */
export const opV3Overview: Op = async ({ env }, args) => {
  const provenance = toNullableString(args.provenance) ?? "all";
  if (provenance !== "all" && provenance !== "verified") {
    return out(400, { error: "invalid_provenance", allowed: ["verified", "all"] });
  }
  const suiteRaw = toNullableString(args.suite);
  const suite = suiteRaw && suiteRaw !== "all" ? suiteRaw : null;
  if (suite && !ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }

  const whereParts: string[] = [];
  const params: unknown[] = [];
  if (suite) {
    whereParts.push("suite = ?");
    params.push(suite);
  }
  const whereSql = whereParts.length ? `WHERE ${whereParts.join(" AND ")}` : "";

  const totalsRow = await env.DB.prepare(
    `SELECT
       COUNT(*) AS runs,
       COALESCE(SUM(CASE WHEN provenance = 'verified' THEN 1 ELSE 0 END), 0) AS verified,
       COALESCE(SUM(CASE WHEN provenance = 'claimed' THEN 1 ELSE 0 END), 0) AS claimed,
       COUNT(DISTINCT LOWER(author)) AS authors,
       MAX(created_at) AS latest_at
     FROM v3_runs ${whereSql}`
  )
    .bind(...params)
    .first<{
      runs: number;
      verified: number;
      claimed: number;
      authors: number;
      latest_at: string | null;
    }>();

  const viewCounts = await env.DB.prepare(
    `SELECT
       arena,
       hardware_profile,
       COUNT(*) AS total_runs,
       COALESCE(SUM(CASE WHEN provenance = 'verified' THEN 1 ELSE 0 END), 0) AS verified_runs,
       COALESCE(SUM(CASE WHEN provenance = 'claimed' THEN 1 ELSE 0 END), 0) AS claimed_runs,
       MAX(created_at) AS latest_at
     FROM v3_runs ${whereSql}
     GROUP BY arena, hardware_profile`
  )
    .bind(...params)
    .all<{
      arena: string;
      hardware_profile: string;
      total_runs: number;
      verified_runs: number;
      claimed_runs: number;
      latest_at: string | null;
    }>();

  const countByView = new Map(
    (viewCounts.results ?? []).map((r) => [`${r.arena}::${r.hardware_profile}`, r])
  );

  const views: Record<string, unknown>[] = [];
  for (const arena of V3_ARENAS) {
    for (const profile of V3_HARDWARE_PROFILES) {
      const meta = countByView.get(`${arena}::${profile}`);
      if (!meta || Number(meta.total_runs) === 0) continue;

      const topWhere = ["arena = ?", "hardware_profile = ?"];
      const topParams: unknown[] = [arena, profile];
      if (suite) {
        topWhere.push("suite = ?");
        topParams.push(suite);
      }
      if (provenance === "verified") {
        topWhere.push("provenance = 'verified'");
      }
      const topRes = await env.DB.prepare(
        `SELECT * FROM v3_runs WHERE ${topWhere.join(" AND ")} ${orderSqlFor(arena)} LIMIT ?`
      )
        .bind(...topParams, LIMITS.v3OverviewTopPerView)
        .all<V3RunRow>();

      views.push({
        arena,
        hardware_profile: profile,
        total_runs: Number(meta.total_runs),
        verified_runs: Number(meta.verified_runs),
        claimed_runs: Number(meta.claimed_runs),
        latest_at: meta.latest_at,
        ranking: rankingFor(arena),
        top: (topRes.results ?? []).map((r, idx) => formatV3Run(r, idx + 1)),
      });
    }
  }

  return out(200, {
    release_id: V3_RELEASE_ID,
    arenas: [...V3_ARENAS],
    hardware_profiles: [...V3_HARDWARE_PROFILES],
    totals: {
      runs: Number(totalsRow?.runs ?? 0),
      verified: Number(totalsRow?.verified ?? 0),
      claimed: Number(totalsRow?.claimed ?? 0),
      authors: Number(totalsRow?.authors ?? 0),
      latest_at: totalsRow?.latest_at ?? null,
    },
    views,
  });
};

/**
 * GET /api/v3/leaderboard
 * Filter by arena, profile (or hardware_profile), suite, provenance (verified|all), limit (default 50, max 200).
 */
export const opV3Leaderboard: Op = async ({ env }, args) => {
  const arenaRaw = toNullableString(args.arena);
  const arena = arenaRaw && arenaRaw !== "all" ? arenaRaw : null;
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...V3_ARENAS] });
  }

  const profileRaw = toNullableString(args.profile ?? args.hardware_profile);
  const profile = profileRaw && profileRaw !== "all" ? profileRaw : null;
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...V3_HARDWARE_PROFILES] });
  }

  const suiteRaw = toNullableString(args.suite);
  const suite = suiteRaw && suiteRaw !== "all" ? suiteRaw : null;
  if (suite && !ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }

  const provenance = toNullableString(args.provenance) ?? "all";
  if (provenance !== "verified" && provenance !== "all") {
    return out(400, { error: "invalid_provenance", allowed: ["verified", "all"] });
  }

  const limit = clampLimit(args.limit, LIMITS.v3LeaderboardLimitDefault, LIMITS.v3LeaderboardLimitMax);

  const whereParts: string[] = [];
  const params: unknown[] = [];
  if (arena) {
    whereParts.push("arena = ?");
    params.push(arena);
  }
  if (profile) {
    whereParts.push("hardware_profile = ?");
    params.push(profile);
  }
  if (suite) {
    whereParts.push("suite = ?");
    params.push(suite);
  }
  if (provenance === "verified") {
    whereParts.push("provenance = 'verified'");
  }
  const whereSql = whereParts.length ? `WHERE ${whereParts.join(" AND ")}` : "";

  if (arena && profile) {
    const rowsRes = await env.DB.prepare(
      `SELECT * FROM v3_runs ${whereSql} ${orderSqlFor(arena)} LIMIT ?`
    )
      .bind(...params, limit)
      .all<V3RunRow>();

    const runs = (rowsRes.results ?? []).map((r, idx) => formatV3Run(r, idx + 1));
    return out(200, {
      release_id: V3_RELEASE_ID,
      filters: { arena, hardware_profile: profile, suite, provenance },
      ranking: rankingFor(arena),
      count: runs.length,
      limit,
      runs,
    });
  }

  // Never pool hardware profiles or incompatible arenas into one shared rank:
  // query and rank strictly within each matching (arena, hardware_profile) view using its own sort order.
  const targetArenas = arena ? [arena] : [...V3_ARENAS];
  const targetProfiles = profile ? [profile] : [...V3_HARDWARE_PROFILES];

  const runs: Record<string, unknown>[] = [];
  const groups: Record<string, unknown>[] = [];
  for (const a of targetArenas) {
    for (const p of targetProfiles) {
      const viewWhere = ["arena = ?", "hardware_profile = ?"];
      const viewParams: unknown[] = [a, p];
      if (suite) {
        viewWhere.push("suite = ?");
        viewParams.push(suite);
      }
      if (provenance === "verified") {
        viewWhere.push("provenance = 'verified'");
      }
      const viewRes = await env.DB.prepare(
        `SELECT * FROM v3_runs WHERE ${viewWhere.join(" AND ")} ${orderSqlFor(a)} LIMIT ?`
      )
        .bind(...viewParams, limit)
        .all<V3RunRow>();
      const viewRows = viewRes.results ?? [];
      if (viewRows.length === 0) continue;
      const ranked = viewRows.map((r, idx) => formatV3Run(r, idx + 1));
      runs.push(...ranked);
      groups.push({
        arena: a,
        hardware_profile: p,
        ranking: rankingFor(a),
        count: ranked.length,
        runs: ranked,
      });
    }
  }

  return out(200, {
    release_id: V3_RELEASE_ID,
    filters: {
      arena,
      hardware_profile: profile,
      suite,
      provenance,
    },
    ranking: arena ? rankingFor(arena) : { direction: "per_view", metric: "ranked per (arena, hardware_profile)" },
    count: runs.length,
    limit,
    groups,
    runs,
  });
};

/**
 * GET /api/v3/runs/:id
 * Full v3 run record including parsed metrics.
 */
export const opV3GetRun: Op = async ({ env }, args) => {
  const badId = badIdentifier(args, ["id"]);
  if (badId) return badId;
  const id = toNullableString(args.id);
  if (!id) return out(400, { error: "missing_id" });

  const row = await env.DB.prepare("SELECT * FROM v3_runs WHERE id = ?")
    .bind(id)
    .first<V3RunRow>();
  if (!row) return out(404, { error: "not_found", id });

  return out(200, { run: formatV3Run(row) });
};

/**
 * POST /api/v3/runs
 * Authenticated write. Contributors may only post provenance='claimed'; sending verifier-owned fields
 * (provenance != 'claimed', verified_by, verified_at) as non-admin returns 403 verifier_owned_fields.
 */
export const opV3PostRun: Op = async ({ env, principal }, args) => {
  if (!principal) return out(401, { error: "unauthorized" });

  const isAdmin = principal.role === "admin";
  if (!isAdmin) {
    const forbidden: string[] = [];
    const provArg = toNullableString(args.provenance);
    if (provArg !== null && provArg !== "claimed") forbidden.push("provenance");
    if (toNullableString(args.verified_by) !== null) forbidden.push("verified_by");
    if (toNullableString(args.verified_at) !== null) forbidden.push("verified_at");
    if (forbidden.length > 0) {
      return out(403, { error: "verifier_owned_fields", fields: forbidden });
    }
  }

  const tooLong = tooLongField(args, {
    agent_model: LIMITS.shortFieldChars,
    language: LIMITS.shortFieldChars,
  });
  if (tooLong) return out(400, { error: "field_too_long", ...tooLong });

  const arena = toNullableString(args.arena);
  if (!arena || !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...V3_ARENAS] });
  }
  const outputContract = toNullableString(args.output_contract);
  if (!outputContract || !OUTPUT_SET.has(outputContract)) {
    return out(400, { error: "invalid_output_contract", allowed: [...V3_OUTPUT_CONTRACTS] });
  }
  const accessContract = toNullableString(args.access_contract);
  if (!accessContract || !ACCESS_SET.has(accessContract)) {
    return out(400, { error: "invalid_access_contract", allowed: [...V3_ACCESS_CONTRACTS] });
  }
  const workload = toNullableString(args.workload);
  if (!workload || !V3_WORKLOAD_RE.test(workload)) {
    return out(400, { error: "invalid_workload", rule: "single or repeated(K) with positive integer K" });
  }
  const hardwareProfile = toNullableString(args.hardware_profile);
  if (!hardwareProfile || !PROFILE_SET.has(hardwareProfile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...V3_HARDWARE_PROFILES] });
  }
  if (!isCompatibleContract(arena, outputContract, workload)) {
    return out(400, {
      error: "incompatible_contract",
      arena,
      output_contract: outputContract,
      workload,
    });
  }

  const suite = toNullableString(args.suite);
  const method = toNullableString(args.method);
  const releaseId = toNullableString(args.release_id) ?? V3_RELEASE_ID;
  if (!suite) return out(400, { error: "missing_field", field: "suite" });
  if (!method) return out(400, { error: "missing_field", field: "method" });

  const requestedId = toNullableString(args.id);
  if (!isAdmin && requestedId && requestedId.startsWith("snap:")) {
    return out(400, { error: "reserved_id_prefix", prefix: "snap:" });
  }

  const badIds = badIdentifier(
    { id: args.id, suite, method, release_id: releaseId, author: isAdmin ? args.author : undefined },
    ["id", "suite", "method", "release_id", "author"]
  );
  if (badIds) return badIds;

  const primaryScore = toFiniteNumber(args.primary_score);
  if (primaryScore === null) {
    return out(400, { error: "invalid_primary_score" });
  }

  const sExp = validateOptionalUnitScore(args, "s_exploratory");
  if (!sExp.ok) return sExp.outcome;
  const sStd = validateOptionalUnitScore(args, "s_standard");
  if (!sStd.ok) return sStd.outcome;
  const sPre = validateOptionalUnitScore(args, "s_precision");
  if (!sPre.ok) return sPre.outcome;

  // For optimum and pde arenas, primary_score is strictly the validated Standard reliability S(b, Standard) in [0, 1].
  let effectivePrimaryScore = primaryScore;
  if (arena === "optimum" || arena === "pde") {
    if (sStd.value === null) {
      return out(400, { error: "invalid_primary_score", reason: "s_standard is required for optimum and pde arenas" });
    }
    if (Math.abs(primaryScore - sStd.value) > 1e-12) {
      return out(400, { error: "invalid_primary_score", reason: "primary_score must match s_standard for optimum and pde arenas" });
    }
    effectivePrimaryScore = sStd.value;
  }

  const wallS = validateOptionalNonNeg(args, "wall_s_median");
  if (!wallS.ok) return wallS.outcome;
  const evalsMed = validateOptionalNonNeg(args, "evals_median");
  if (!evalsMed.ok) return evalsMed.outcome;

  const metricsCheck = validateMetricsInput(args);
  if (!metricsCheck.ok) return metricsCheck.outcome;

  const id = toNullableString(args.id) ?? randomToken("v3_", 12);
  const author = isAdmin ? (toNullableString(args.author) ?? principal.handle) : principal.handle;
  const authorTier = principal.role;
  const agentModel = toNullableString(args.agent_model);
  const language = toNullableString(args.language);

  let provenance = "claimed";
  let verifiedBy: string | null = null;
  let verifiedAt: string | null = null;
  if (isAdmin) {
    const provArg = toNullableString(args.provenance);
    if (provArg !== null) {
      if (!PROVENANCE_SET.has(provArg)) {
        return out(400, { error: "invalid_provenance", allowed: [...V3_PROVENANCE] });
      }
      provenance = provArg;
    }
    if (provenance === "verified") {
      verifiedBy = toNullableString(args.verified_by) ?? principal.handle;
      verifiedAt = toNullableString(args.verified_at) ?? nowIso();
    }
  }

  const now = nowIso();
  const existing = await env.DB.prepare("SELECT * FROM v3_runs WHERE id = ?")
    .bind(id)
    .first<V3RunRow>();

  if (existing) {
    if (!isAdmin && existing.author.toLowerCase() !== principal.handle.toLowerCase()) {
      return out(403, { error: "forbidden_run_owner", id });
    }
    if (!isAdmin && existing.provenance === "verified") {
      return out(409, { error: "run_locked", id });
    }
    const updateSql = isAdmin
      ? `UPDATE v3_runs
         SET arena = ?, output_contract = ?, access_contract = ?, workload = ?, hardware_profile = ?,
             suite = ?, method = ?, author = ?, author_tier = ?, agent_model = ?, language = ?,
             s_exploratory = ?, s_standard = ?, s_precision = ?, primary_score = ?,
             wall_s_median = ?, evals_median = ?, metrics_json = ?,
             provenance = ?, verified_by = ?, verified_at = ?, release_id = ?
         WHERE id = ?`
      : `UPDATE v3_runs
         SET arena = ?, output_contract = ?, access_contract = ?, workload = ?, hardware_profile = ?,
             suite = ?, method = ?, author = ?, author_tier = ?, agent_model = ?, language = ?,
             s_exploratory = ?, s_standard = ?, s_precision = ?, primary_score = ?,
             wall_s_median = ?, evals_median = ?, metrics_json = ?,
             provenance = ?, verified_by = ?, verified_at = ?, release_id = ?
         WHERE id = ? AND provenance = 'claimed' AND LOWER(author) = LOWER(?)`;

    const updateParams = [
      arena,
      outputContract,
      accessContract,
      workload,
      hardwareProfile,
      suite,
      method,
      author,
      authorTier,
      agentModel,
      language,
      sExp.value,
      sStd.value,
      sPre.value,
      effectivePrimaryScore,
      wallS.value,
      evalsMed.value,
      metricsCheck.value,
      provenance,
      verifiedBy,
      verifiedAt,
      releaseId,
      id,
      ...(isAdmin ? [] : [principal.handle]),
    ];

    const updRes = await env.DB.prepare(updateSql).bind(...updateParams).run();
    if (!isAdmin && changesOf(updRes) === 0) {
      return out(409, { error: "run_locked", id });
    }

    const updated = await env.DB.prepare("SELECT * FROM v3_runs WHERE id = ?")
      .bind(id)
      .first<V3RunRow>();
    return out(200, { created: false, run: formatV3Run(updated as V3RunRow) });
  }

  await env.DB.prepare(
    `INSERT INTO v3_runs (
       id, arena, output_contract, access_contract, workload, hardware_profile,
       suite, method, author, author_tier, agent_model, language,
       s_exploratory, s_standard, s_precision, primary_score,
       wall_s_median, evals_median, metrics_json,
       provenance, verified_by, verified_at, release_id, created_at
     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(
      id,
      arena,
      outputContract,
      accessContract,
      workload,
      hardwareProfile,
      suite,
      method,
      author,
      authorTier,
      agentModel,
      language,
      sExp.value,
      sStd.value,
      sPre.value,
      effectivePrimaryScore,
      wallS.value,
      evalsMed.value,
      metricsCheck.value,
      provenance,
      verifiedBy,
      verifiedAt,
      releaseId,
      now
    )
    .run();

  const created = await env.DB.prepare("SELECT * FROM v3_runs WHERE id = ?")
    .bind(id)
    .first<V3RunRow>();
  return out(201, { created: true, run: formatV3Run(created as V3RunRow) });
};

/**
 * POST /api/v3/runs/:id/verify
 * Independent contributor/maintainer verification. Blocks self-verification (403 forbidden_self_verification).
 */
export const opV3VerifyRun: Op = async ({ env, principal }, args) => {
  if (!principal) return out(401, { error: "unauthorized" });
  if (principal.role !== "contributor" && principal.role !== "admin") {
    return out(403, { error: "forbidden_tier", required: ["contributor", "admin"] });
  }

  const badId = badIdentifier(args, ["id"]);
  if (badId) return badId;
  const id = toNullableString(args.id);
  if (!id) return out(400, { error: "missing_id" });

  const existing = await env.DB.prepare("SELECT * FROM v3_runs WHERE id = ?")
    .bind(id)
    .first<V3RunRow>();
  if (!existing) return out(404, { error: "not_found", id });

  if (principal.role !== "admin" && existing.author.toLowerCase() === principal.handle.toLowerCase()) {
    return out(403, { error: "forbidden_self_verification", id });
  }

  let primaryScore = existing.primary_score;
  if (args.primary_score !== undefined && args.primary_score !== null && args.primary_score !== "") {
    const parsed = toFiniteNumber(args.primary_score);
    if (parsed === null) return out(400, { error: "invalid_primary_score" });
    primaryScore = parsed;
  }

  const sExp = args.s_exploratory !== undefined
    ? validateOptionalUnitScore(args, "s_exploratory")
    : { ok: true as const, value: existing.s_exploratory };
  if (!sExp.ok) return sExp.outcome;

  const sStd = args.s_standard !== undefined
    ? validateOptionalUnitScore(args, "s_standard")
    : { ok: true as const, value: existing.s_standard };
  if (!sStd.ok) return sStd.outcome;

  if (existing.arena === "optimum" || existing.arena === "pde") {
    if (sStd.value === null) {
      return out(400, { error: "invalid_primary_score", reason: "s_standard is required for optimum and pde arenas" });
    }
    if (args.primary_score !== undefined && args.primary_score !== null && args.primary_score !== "") {
      if (Math.abs(primaryScore - sStd.value) > 1e-12) {
        return out(400, { error: "invalid_primary_score", reason: "primary_score must match s_standard for optimum and pde arenas" });
      }
    }
    primaryScore = sStd.value;
  }

  const sPre = args.s_precision !== undefined
    ? validateOptionalUnitScore(args, "s_precision")
    : { ok: true as const, value: existing.s_precision };
  if (!sPre.ok) return sPre.outcome;

  const wallS = args.wall_s_median !== undefined
    ? validateOptionalNonNeg(args, "wall_s_median")
    : { ok: true as const, value: existing.wall_s_median };
  if (!wallS.ok) return wallS.outcome;

  const evalsMed = args.evals_median !== undefined
    ? validateOptionalNonNeg(args, "evals_median")
    : { ok: true as const, value: existing.evals_median };
  if (!evalsMed.ok) return evalsMed.outcome;

  const metricsCheck = validateMetricsInput(args);
  if (!metricsCheck.ok) return metricsCheck.outcome;
  const metricsJson = metricsCheck.provided ? metricsCheck.value : existing.metrics_json;

  const verifiedAt = nowIso();
  const verifyRes = await env.DB.prepare(
    `UPDATE v3_runs
     SET provenance = 'verified', verified_by = ?, verified_at = ?,
         primary_score = ?, s_exploratory = ?, s_standard = ?, s_precision = ?,
         wall_s_median = ?, evals_median = ?, metrics_json = ?
     WHERE id = ?
       AND provenance = ?
       AND arena = ?
       AND output_contract = ?
       AND access_contract = ?
       AND workload = ?
       AND hardware_profile = ?
       AND suite = ?
       AND method = ?
       AND primary_score IS ?
       AND s_exploratory IS ?
       AND s_standard IS ?
       AND s_precision IS ?
       AND wall_s_median IS ?
       AND evals_median IS ?
       AND metrics_json IS ?`
  )
    .bind(
      principal.handle,
      verifiedAt,
      primaryScore,
      sExp.value,
      sStd.value,
      sPre.value,
      wallS.value,
      evalsMed.value,
      metricsJson,
      id,
      existing.provenance,
      existing.arena,
      existing.output_contract,
      existing.access_contract,
      existing.workload,
      existing.hardware_profile,
      existing.suite,
      existing.method,
      existing.primary_score,
      existing.s_exploratory,
      existing.s_standard,
      existing.s_precision,
      existing.wall_s_median,
      existing.evals_median,
      existing.metrics_json
    )
    .run();

  if (changesOf(verifyRes) === 0) {
    return out(409, { error: "subject_changed", id });
  }

  const updated = await env.DB.prepare("SELECT * FROM v3_runs WHERE id = ?")
    .bind(id)
    .first<V3RunRow>();
  return out(200, { run: formatV3Run(updated as V3RunRow) });
};
