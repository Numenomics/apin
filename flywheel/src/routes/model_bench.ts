// Offline Model Autoresearch Benchmark routes:
// GET /api/model-bench, GET /api/model-bench/:id, POST /api/model-bench (admin/verifier only).

import type {
  Args,
  D1PreparedStatement,
  ModelBenchCampaignRow,
  ModelBenchEvalRow,
  Op,
} from "../types.ts";
import {
  ARENAS,
  type Arena,
  HARDWARE_PROFILES,
  ID_RULE,
  LIMITS,
  MODEL_BENCH_CODEX_MODES,
  MODEL_BENCH_DIRECTIONS,
  MODEL_BENCH_ELIGIBILITIES,
  MODEL_BENCH_INFRA_STATUSES,
  MODEL_BENCH_SPLITS,
  MODEL_BENCH_STOPPED_REASONS,
  SIMPLE_ID_RE,
  V3_RELEASE_ID,
} from "../config.ts";
import {
  clampLimit,
  nowIso,
  out,
  randomToken,
  toFiniteNumber,
  toNullableString,
  utf8Length,
} from "../utils.ts";
import { ARENA_SET, batchAll, rankingFor, runBatch } from "../db.ts";

const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);
const CODEX_SET = new Set<string>(MODEL_BENCH_CODEX_MODES);
const STOPPED_SET = new Set<string>(MODEL_BENCH_STOPPED_REASONS);
const INFRA_SET = new Set<string>(MODEL_BENCH_INFRA_STATUSES);
const SPLIT_SET = new Set<string>(MODEL_BENCH_SPLITS);
const DIRECTION_SET = new Set<string>(MODEL_BENCH_DIRECTIONS);
const ELIGIBILITY_SET = new Set<string>(MODEL_BENCH_ELIGIBILITIES);

function defaultDirectionForArena(arena: Arena): "higher_is_better" | "lower_is_better" {
  return rankingFor(arena).direction === "asc" ? "lower_is_better" : "higher_is_better";
}

const ARENA_DIR_CASE = `CASE c.arena ${ARENAS.map((a) => `WHEN '${a}' THEN '${defaultDirectionForArena(a)}'`).join(" ")} ELSE 'higher_is_better' END`;

function parseJsonSafe(raw: string | null): unknown {
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function deserializeEval(row: ModelBenchEvalRow): Record<string, unknown> {
  return {
    id: row.id,
    campaign_id: row.campaign_id,
    checkpoint_label: row.checkpoint_label,
    split: row.split,
    native_metric_name: row.native_metric_name,
    native_metric_value: toFiniteNumber(row.native_metric_value),
    metric_direction: row.metric_direction,
    eligibility: row.eligibility,
    normalized_utility: toFiniteNumber(row.normalized_utility),
    auarc: toFiniteNumber(row.auarc),
    failure_mode: row.failure_mode ?? null,
    seed_panel_digest: row.seed_panel_digest ?? null,
    per_case: parseJsonSafe(row.per_case_json),
    eval_digest: row.eval_digest,
    created_at: row.created_at,
  };
}

function deserializeCampaign(row: ModelBenchCampaignRow): Record<string, unknown> {
  return {
    id: row.id,
    protocol_id: row.protocol_id,
    release_id: row.release_id,
    manifest_digest: row.manifest_digest,
    model: row.model,
    harness: row.harness,
    harness_version: row.harness_version ?? null,
    codex_mode: row.codex_mode,
    arena: row.arena,
    hardware_profile: row.hardware_profile,
    suite: row.suite,
    wall_s_cap: Number(row.wall_s_cap),
    wall_s_used: Number(row.wall_s_used),
    tokens_total: Number(row.tokens_total),
    cost_usd: toFiniteNumber(row.cost_usd),
    iterations: Number(row.iterations),
    budget_tier: row.budget_tier ?? null,
    continuation_turns: Number(row.continuation_turns ?? 1),
    stopped_reason: row.stopped_reason,
    infra_status: row.infra_status,
    artifact_sha256: row.artifact_sha256 ?? null,
    image_digest: row.image_digest ?? null,
    created_at: row.created_at,
  };
}

function rowSlice(row: Record<string, unknown>, prefix: string): Record<string, unknown> {
  const outObj: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(row)) {
    if (k.startsWith(prefix)) {
      outObj[k.slice(prefix.length)] = v;
    }
  }
  return outObj;
}

/**
 * GET /api/model-bench
 * Lists offline model autoresearch campaigns joined with final heldout/public evals in SQL,
 * ranking by eligibility (eligible > disqualified > infra_miss), then direction-aware native metric
 * (or normalized utility across mixed directions), then wall_s_used ASC BEFORE applying LIMIT.
 */
export const opListModelBench: Op = async ({ env }, args) => {
  const arena = toNullableString(args.arena);
  if (arena && arena !== "all" && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profile = toNullableString(args.hardware_profile ?? args.profile);
  if (profile && profile !== "all" && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(args.suite);
  if (suite && suite !== "all" && !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }
  const codexMode = toNullableString(args.codex_mode);
  if (codexMode && codexMode !== "all" && !CODEX_SET.has(codexMode)) {
    return out(400, { error: "invalid_codex_mode", allowed: [...MODEL_BENCH_CODEX_MODES] });
  }
  const protocolId = toNullableString(args.protocol_id);
  const releaseId = toNullableString(args.release_id);
  const model = toNullableString(args.model);
  const harness = toNullableString(args.harness);
  const limit = clampLimit(args.limit, 100, LIMITS.leaderboardLimitMax);

  const where: string[] = [];
  const params: unknown[] = [];
  if (arena && arena !== "all") {
    where.push("c.arena = ?");
    params.push(arena);
  }
  if (profile && profile !== "all") {
    where.push("c.hardware_profile = ?");
    params.push(profile);
  }
  if (suite && suite !== "all") {
    where.push("c.suite = ?");
    params.push(suite);
  }
  if (codexMode && codexMode !== "all") {
    where.push("c.codex_mode = ?");
    params.push(codexMode);
  }
  if (protocolId && protocolId !== "all") {
    where.push("c.protocol_id = ?");
    params.push(protocolId);
  }
  if (releaseId && releaseId !== "all") {
    where.push("c.release_id = ?");
    params.push(releaseId);
  }
  if (model && model !== "all") {
    where.push("c.model = ?");
    params.push(model);
  }
  if (harness && harness !== "all") {
    where.push("c.harness = ?");
    params.push(harness);
  }

  const whereSql = where.length ? `WHERE ${where.join(" AND ")}` : "";

  const listSql = `
    WITH ranked_evals AS (
      SELECT
        id, campaign_id, checkpoint_label, split, native_metric_name, native_metric_value,
        metric_direction, eligibility, normalized_utility, auarc, failure_mode,
        seed_panel_digest, per_case_json, eval_digest, created_at,
        ROW_NUMBER() OVER (PARTITION BY campaign_id, split ORDER BY created_at DESC, id DESC) AS rn
      FROM model_bench_evals
      WHERE checkpoint_label = 'final' AND split IN ('heldout', 'public')
    ),
    joined AS (
      SELECT
        c.id AS c_id,
        c.protocol_id AS c_protocol_id,
        c.release_id AS c_release_id,
        c.manifest_digest AS c_manifest_digest,
        c.model AS c_model,
        c.harness AS c_harness,
        c.harness_version AS c_harness_version,
        c.codex_mode AS c_codex_mode,
        c.arena AS c_arena,
        c.hardware_profile AS c_hardware_profile,
        c.suite AS c_suite,
        c.wall_s_cap AS c_wall_s_cap,
        c.wall_s_used AS c_wall_s_used,
        c.tokens_total AS c_tokens_total,
        c.cost_usd AS c_cost_usd,
        c.iterations AS c_iterations,
        c.budget_tier AS c_budget_tier,
        c.continuation_turns AS c_continuation_turns,
        c.stopped_reason AS c_stopped_reason,
        c.infra_status AS c_infra_status,
        c.artifact_sha256 AS c_artifact_sha256,
        c.image_digest AS c_image_digest,
        c.created_at AS c_created_at,
        h.id AS h_id,
        h.campaign_id AS h_campaign_id,
        h.checkpoint_label AS h_checkpoint_label,
        h.split AS h_split,
        h.native_metric_name AS h_native_metric_name,
        h.native_metric_value AS h_native_metric_value,
        h.metric_direction AS h_metric_direction,
        h.eligibility AS h_eligibility,
        h.normalized_utility AS h_normalized_utility,
        h.auarc AS h_auarc,
        h.failure_mode AS h_failure_mode,
        h.seed_panel_digest AS h_seed_panel_digest,
        h.per_case_json AS h_per_case_json,
        h.eval_digest AS h_eval_digest,
        h.created_at AS h_created_at,
        p.id AS p_id,
        p.campaign_id AS p_campaign_id,
        p.checkpoint_label AS p_checkpoint_label,
        p.split AS p_split,
        p.native_metric_name AS p_native_metric_name,
        p.native_metric_value AS p_native_metric_value,
        p.metric_direction AS p_metric_direction,
        p.eligibility AS p_eligibility,
        p.normalized_utility AS p_normalized_utility,
        p.auarc AS p_auarc,
        p.failure_mode AS p_failure_mode,
        p.seed_panel_digest AS p_seed_panel_digest,
        p.per_case_json AS p_per_case_json,
        p.eval_digest AS p_eval_digest,
        p.created_at AS p_created_at,
        (${ARENA_DIR_CASE}) AS expected_dir,
        COALESCE(h.metric_direction, ${ARENA_DIR_CASE}) AS eff_dir,
        CASE
          WHEN c.infra_status = 'infra_error' THEN 2
          WHEN h.eligibility = 'eligible'
            AND h.native_metric_value IS NOT NULL
            AND (h.metric_direction IS NULL OR h.metric_direction = ${ARENA_DIR_CASE}) THEN 0
          WHEN h.eligibility = 'eligible' THEN 1
          WHEN h.eligibility = 'disqualified' THEN 1
          WHEN h.eligibility = 'infra_miss' THEN 2
          ELSE 2
        END AS eff_elig_rank
      FROM model_bench_campaigns c
      LEFT JOIN ranked_evals h ON h.campaign_id = c.id AND h.split = 'heldout' AND h.rn = 1
      LEFT JOIN ranked_evals p ON p.campaign_id = c.id AND p.split = 'public' AND p.rn = 1
      ${whereSql}
    ),
    with_dir_bounds AS (
      SELECT
        *,
        MIN(eff_dir) OVER () AS min_dir,
        MAX(eff_dir) OVER () AS max_dir
      FROM joined
    )
    SELECT *
    FROM with_dir_bounds
    ORDER BY
      eff_elig_rank ASC,
      CASE
        WHEN eff_elig_rank = 0 AND min_dir = max_dir AND min_dir = 'lower_is_better' THEN h_native_metric_value
        ELSE NULL
      END ASC,
      CASE
        WHEN eff_elig_rank = 0 AND min_dir = max_dir AND min_dir = 'higher_is_better' THEN h_native_metric_value
        WHEN eff_elig_rank = 0 AND min_dir != max_dir THEN COALESCE(h_normalized_utility, -1e18)
        ELSE NULL
      END DESC,
      c_wall_s_used ASC,
      c_created_at DESC,
      c_id DESC
    LIMIT ?
  `;

  const cohortSql = `
    WITH ranked_evals AS (
      SELECT
        campaign_id, split, native_metric_value, metric_direction, eligibility,
        ROW_NUMBER() OVER (PARTITION BY campaign_id, split ORDER BY created_at DESC, id DESC) AS rn
      FROM model_bench_evals
      WHERE checkpoint_label = 'final' AND split = 'heldout'
    )
    SELECT
      COUNT(DISTINCT c.protocol_id) AS n_proto,
      COUNT(DISTINCT c.release_id) AS n_rel
    FROM model_bench_campaigns c
    INNER JOIN ranked_evals h ON h.campaign_id = c.id AND h.rn = 1
    ${whereSql ? `${whereSql} AND` : "WHERE"}
      c.infra_status != 'infra_error'
      AND h.eligibility = 'eligible'
      AND h.native_metric_value IS NOT NULL
      AND (h.metric_direction IS NULL OR h.metric_direction = ${ARENA_DIR_CASE})
  `;

  const [joinedRows, trackRows, cohortRows] = await batchAll<Record<string, unknown>>(env.DB, [
    env.DB.prepare(listSql).bind(...params, limit),
    env.DB.prepare(
      `SELECT arena, hardware_profile, suite, COUNT(*) AS count
       FROM model_bench_campaigns
       GROUP BY arena, hardware_profile, suite
       ORDER BY arena ASC, hardware_profile ASC, suite ASC`
    ),
    env.DB.prepare(cohortSql).bind(...params),
  ]);

  const uniformDirection: "higher_is_better" | "lower_is_better" | null =
    arena && arena !== "all"
      ? defaultDirectionForArena(arena as Arena)
      : joinedRows.length > 0 && joinedRows[0].min_dir && joinedRows[0].min_dir === joinedRows[0].max_dir
        ? (joinedRows[0].min_dir as "higher_is_better" | "lower_is_better")
        : null;

  const explicitCohort = Boolean(
    arena && arena !== "all" && profile && profile !== "all" && suite && suite !== "all"
  );

  const prepared = joinedRows.map((row) => {
    const campaign = rowSlice(row, "c_") as unknown as ModelBenchCampaignRow;
    const held = row.h_id ? (rowSlice(row, "h_") as unknown as ModelBenchEvalRow) : null;
    const pub = row.p_id ? (rowSlice(row, "p_") as unknown as ModelBenchEvalRow) : null;
    const effEligibility =
      campaign.infra_status === "infra_error" ? "infra_miss" : (held?.eligibility ?? "infra_miss");
    const isEligible = effEligibility === "eligible";
    const expectedDir = defaultDirectionForArena(campaign.arena);
    const heldDir = held?.metric_direction ?? expectedDir;
    const heldVal = toFiniteNumber(held?.native_metric_value);
    const isRankable = isEligible && heldVal !== null && heldDir === expectedDir;
    const pubEligibility = pub?.eligibility ?? null;
    const pubVal = toFiniteNumber(pub?.native_metric_value);
    const pubName = pub?.native_metric_name ?? null;
    const heldName = held?.native_metric_name ?? null;
    const sameMetric = Boolean(
      pubName && heldName && pubName === heldName && (pub?.metric_direction ?? expectedDir) === heldDir
    );
    const bothEligible = isEligible && pubEligibility === "eligible";
    const gap =
      bothEligible && heldVal !== null && pubVal !== null && sameMetric
        ? Number((heldVal - pubVal).toFixed(6))
        : null;

    return {
      campaign,
      held,
      pub,
      effEligibility,
      pubEligibility,
      isEligible,
      heldDir,
      heldVal,
      isRankable,
      pubVal,
      pubName,
      gap,
    };
  });

  const cohortRow = cohortRows[0] ?? {};
  const nProto = Number(cohortRow.n_proto ?? 0);
  const nRel = Number(cohortRow.n_rel ?? 0);
  const comparableCohort = explicitCohort && nProto <= 1 && nRel <= 1;

  let rankCounter = 0;
  const runs = prepared.map((item) => {
    const {
      campaign,
      held,
      pub,
      effEligibility,
      pubEligibility,
      isEligible,
      heldDir,
      heldVal,
      isRankable,
      pubVal,
      pubName,
      gap,
    } = item;

    return {
      rank: comparableCohort && isRankable ? ++rankCounter : null,
      ...deserializeCampaign(campaign),
      eligibility: effEligibility,
      public_eligibility: pubEligibility,
      native_metric_name: held?.native_metric_name ?? pub?.native_metric_name ?? rankingFor(campaign.arena).metric,
      public_metric_name: pubName,
      metric_direction: heldDir,
      heldout_metric_value: heldVal,
      public_metric_value: pubVal,
      public_to_heldout_gap: gap,
      normalized_utility: isEligible ? toFiniteNumber(held?.normalized_utility) : null,
      auarc: toFiniteNumber(held?.auarc),
      failure_mode: held?.failure_mode ?? null,
      eval_digest: held?.eval_digest ?? null,
      final_heldout: held ? deserializeEval(held) : null,
      final_public: pub ? deserializeEval(pub) : null,
    };
  });

  return out(200, {
    release_id: releaseId ?? V3_RELEASE_ID,
    filters: {
      arena: arena && arena !== "all" ? arena : null,
      hardware_profile: profile && profile !== "all" ? profile : null,
      suite: suite && suite !== "all" ? suite : null,
      codex_mode: codexMode && codexMode !== "all" ? codexMode : null,
      protocol_id: protocolId && protocolId !== "all" ? protocolId : null,
      release_id: releaseId && releaseId !== "all" ? releaseId : null,
      model: model && model !== "all" ? model : null,
      harness: harness && harness !== "all" ? harness : null,
    },
    ranking_mode: uniformDirection ? `native_${uniformDirection}` : "normalized_utility",
    count: runs.length,
    tracks: trackRows.map((t) => ({
      arena: String(t.arena),
      hardware_profile: String(t.hardware_profile),
      suite: String(t.suite),
      count: Number(t.count ?? 0),
    })),
    runs,
  });
};

/**
 * GET /api/model-bench/:id
 * Returns one campaign plus all checkpoint evals (public + heldout) and per-case outcomes.
 */
export const opGetModelBench: Op = async ({ env }, args) => {
  const id = toNullableString(args.id);
  if (!id || !SIMPLE_ID_RE.test(id)) {
    return out(400, { error: "invalid_identifier", field: "id", rule: ID_RULE });
  }

  const [campaignRows, evalRows] = await batchAll<Record<string, unknown>>(env.DB, [
    env.DB.prepare("SELECT * FROM model_bench_campaigns WHERE id = ?").bind(id),
    env.DB
      .prepare(
        "SELECT * FROM model_bench_evals WHERE campaign_id = ? ORDER BY created_at ASC, split ASC, checkpoint_label ASC, id ASC"
      )
      .bind(id),
  ]);

  const campaign = campaignRows[0] as unknown as ModelBenchCampaignRow | undefined;
  if (!campaign) return out(404, { error: "not_found", id });

  const evals = (evalRows as unknown as ModelBenchEvalRow[]).map(deserializeEval);
  const finalHeldout =
    evals.find((e) => e.split === "heldout" && e.checkpoint_label === "final") ?? null;
  const finalPublic =
    evals.find((e) => e.split === "public" && e.checkpoint_label === "final") ?? null;

  return out(200, {
    campaign: deserializeCampaign(campaign),
    final_heldout: finalHeldout,
    final_public: finalPublic,
    evals,
  });
};

/**
 * POST /api/model-bench
 * Admin / verifier-only ingestion of an offline model autoresearch campaign and its eval checkpoints.
 */
export const opPostModelBench: Op = async ({ env }, args) => {
  const rawCampaign =
    args.campaign && typeof args.campaign === "object" && !Array.isArray(args.campaign)
      ? (args.campaign as Record<string, unknown>)
      : args;

  const id = toNullableString(rawCampaign.id) ?? randomToken("mb_", 12);
  if (!SIMPLE_ID_RE.test(id)) {
    return out(400, { error: "invalid_identifier", field: "id", rule: ID_RULE });
  }

  const protocolId = toNullableString(rawCampaign.protocol_id);
  if (!protocolId) return out(400, { error: "missing_field", field: "protocol_id" });

  const releaseId = toNullableString(rawCampaign.release_id) ?? V3_RELEASE_ID;
  const manifestDigest = toNullableString(rawCampaign.manifest_digest);
  if (!manifestDigest) return out(400, { error: "missing_field", field: "manifest_digest" });

  const model = toNullableString(rawCampaign.model);
  if (!model) return out(400, { error: "missing_field", field: "model" });

  const harness = toNullableString(rawCampaign.harness);
  if (!harness) return out(400, { error: "missing_field", field: "harness" });

  const harnessVersion = toNullableString(rawCampaign.harness_version);
  const codexMode = toNullableString(rawCampaign.codex_mode);
  if (!codexMode || !CODEX_SET.has(codexMode)) {
    return out(400, { error: "invalid_codex_mode", allowed: [...MODEL_BENCH_CODEX_MODES] });
  }

  const arena = toNullableString(rawCampaign.arena);
  if (!arena || !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }

  const hardwareProfile = toNullableString(rawCampaign.hardware_profile ?? rawCampaign.profile);
  if (!hardwareProfile || !PROFILE_SET.has(hardwareProfile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }

  const suite = toNullableString(rawCampaign.suite);
  if (!suite || !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }

  const wallSCap = toFiniteNumber(rawCampaign.wall_s_cap);
  if (wallSCap === null || wallSCap <= 0) {
    return out(400, { error: "invalid_field", field: "wall_s_cap", detail: "must be > 0" });
  }
  const wallSUsed = toFiniteNumber(rawCampaign.wall_s_used);
  if (wallSUsed === null || wallSUsed < 0) {
    return out(400, { error: "invalid_field", field: "wall_s_used", detail: "must be >= 0" });
  }
  const tokensTotal = toFiniteNumber(rawCampaign.tokens_total);
  if (tokensTotal === null || tokensTotal < 0 || !Number.isInteger(tokensTotal)) {
    return out(400, { error: "invalid_field", field: "tokens_total", detail: "must be a non-negative integer" });
  }
  const costUsd = toFiniteNumber(rawCampaign.cost_usd);
  if (costUsd !== null && costUsd < 0) {
    return out(400, { error: "invalid_field", field: "cost_usd", detail: "must be >= 0" });
  }
  const iterations = toFiniteNumber(rawCampaign.iterations);
  if (iterations === null || iterations < 0 || !Number.isInteger(iterations)) {
    return out(400, { error: "invalid_field", field: "iterations", detail: "must be a non-negative integer" });
  }

  const rawMeta =
    args.meta && typeof args.meta === "object" && !Array.isArray(args.meta)
      ? (args.meta as Record<string, unknown>)
      : null;
  const budgetTier = toNullableString(rawCampaign.budget_tier ?? rawMeta?.budget_tier);
  if (budgetTier !== null && !SIMPLE_ID_RE.test(budgetTier)) {
    return out(400, { error: "invalid_identifier", field: "budget_tier", rule: ID_RULE });
  }

  const rawContinuationTurns = rawCampaign.continuation_turns ?? rawMeta?.continuation_turns;
  let continuationTurns = 1;
  if (rawContinuationTurns !== undefined && rawContinuationTurns !== null && rawContinuationTurns !== "") {
    const parsedTurns = toFiniteNumber(rawContinuationTurns);
    if (parsedTurns === null || parsedTurns < 0 || !Number.isInteger(parsedTurns)) {
      return out(400, {
        error: "invalid_field",
        field: "continuation_turns",
        detail: "must be a non-negative integer",
      });
    }
    continuationTurns = parsedTurns;
  }

  const stoppedReason = toNullableString(rawCampaign.stopped_reason);
  if (!stoppedReason || !STOPPED_SET.has(stoppedReason)) {
    return out(400, { error: "invalid_stopped_reason", allowed: [...MODEL_BENCH_STOPPED_REASONS] });
  }

  const infraStatus = toNullableString(rawCampaign.infra_status) ?? "ok";
  if (!INFRA_SET.has(infraStatus)) {
    return out(400, { error: "invalid_infra_status", allowed: [...MODEL_BENCH_INFRA_STATUSES] });
  }

  const artifactSha = toNullableString(rawCampaign.artifact_sha256);
  const imageDigest = toNullableString(rawCampaign.image_digest);
  const createdAt = toNullableString(rawCampaign.created_at) ?? nowIso();

  const rawEvals = Array.isArray(args.evals) ? args.evals : [];
  const validatedEvals: Array<{
    id: string;
    checkpoint_label: string;
    split: "public" | "heldout";
    native_metric_name: string;
    native_metric_value: number | null;
    metric_direction: "higher_is_better" | "lower_is_better";
    eligibility: "eligible" | "disqualified" | "infra_miss";
    normalized_utility: number | null;
    auarc: number | null;
    failure_mode: string | null;
    seed_panel_digest: string | null;
    per_case_json: string | null;
    eval_digest: string;
    created_at: string;
  }> = [];

  for (let i = 0; i < rawEvals.length; i += 1) {
    const ev = rawEvals[i];
    if (!ev || typeof ev !== "object" || Array.isArray(ev)) {
      return out(400, { error: "invalid_eval", index: i });
    }
    const e = ev as Record<string, unknown>;
    const evalId = toNullableString(e.id) ?? `${id}:eval:${i + 1}`;
    if (!SIMPLE_ID_RE.test(evalId)) {
      return out(400, { error: "invalid_identifier", field: `evals[${i}].id`, rule: ID_RULE });
    }
    const checkpointLabel = toNullableString(e.checkpoint_label) ?? "final";
    const split = toNullableString(e.split);
    if (!split || !SPLIT_SET.has(split)) {
      return out(400, { error: "invalid_split", index: i, allowed: [...MODEL_BENCH_SPLITS] });
    }
    const nativeMetricName = toNullableString(e.native_metric_name);
    if (!nativeMetricName) {
      return out(400, { error: "missing_field", field: `evals[${i}].native_metric_name` });
    }
    const expectedDirection = defaultDirectionForArena(arena as Arena);
    const nativeMetricValue = toFiniteNumber(e.native_metric_value);
    const metricDirection =
      toNullableString(e.metric_direction) ?? expectedDirection;
    if (!DIRECTION_SET.has(metricDirection)) {
      return out(400, { error: "invalid_metric_direction", index: i, allowed: [...MODEL_BENCH_DIRECTIONS] });
    }
    if (metricDirection !== expectedDirection) {
      return out(400, {
        error: "incompatible_metric_direction",
        index: i,
        arena,
        expected: expectedDirection,
        got: metricDirection,
      });
    }
    const eligibility = toNullableString(e.eligibility);
    if (!eligibility || !ELIGIBILITY_SET.has(eligibility)) {
      return out(400, { error: "invalid_eligibility", index: i, allowed: [...MODEL_BENCH_ELIGIBILITIES] });
    }
    if (eligibility === "eligible" && nativeMetricValue === null) {
      return out(400, {
        error: "eligible_requires_native_metric_value",
        index: i,
        detail: "native_metric_value must be a finite number when eligibility is 'eligible'",
      });
    }
    const normalizedUtility = toFiniteNumber(e.normalized_utility);
    if (normalizedUtility !== null) {
      if (eligibility !== "eligible") {
        return out(400, {
          error: "disqualified_utility_must_be_null",
          index: i,
          detail: "normalized_utility must be null when eligibility is not 'eligible'",
        });
      }
      if (normalizedUtility < 0 || normalizedUtility > 1) {
        return out(400, {
          error: "invalid_normalized_utility",
          index: i,
          detail: "normalized_utility must be in [0, 1]",
        });
      }
    }
    const auarc = toFiniteNumber(e.auarc);
    const failureMode = toNullableString(e.failure_mode);
    const seedPanelDigest = toNullableString(e.seed_panel_digest);
    const evalDigest = toNullableString(e.eval_digest);
    if (!evalDigest) {
      return out(400, { error: "missing_field", field: `evals[${i}].eval_digest` });
    }

    let rawPerCase: unknown = e.per_case;
    if (rawPerCase === undefined && typeof e.per_case_json === "string" && e.per_case_json.trim()) {
      try {
        rawPerCase = JSON.parse(e.per_case_json);
      } catch {
        return out(400, { error: "invalid_per_case", index: i, detail: "per_case_json must be valid JSON" });
      }
    }
    let perCaseJson: string | null = null;
    if (rawPerCase !== undefined && rawPerCase !== null) {
      if (!Array.isArray(rawPerCase)) {
        return out(400, { error: "invalid_per_case", index: i, detail: "per_case must be an array of objects" });
      }
      for (let j = 0; j < rawPerCase.length; j += 1) {
        const item = rawPerCase[j];
        if (!item || typeof item !== "object" || Array.isArray(item)) {
          return out(400, {
            error: "invalid_per_case",
            index: i,
            case_index: j,
            detail: "each per_case entry must be a non-null object",
          });
        }
      }
      perCaseJson = JSON.stringify(rawPerCase);
    }
    if (perCaseJson && utf8Length(perCaseJson) > LIMITS.metricsBytes * 2) {
      return out(400, { error: "per_case_too_large", index: i });
    }

    validatedEvals.push({
      id: evalId,
      checkpoint_label: checkpointLabel,
      split: split as "public" | "heldout",
      native_metric_name: nativeMetricName,
      native_metric_value: nativeMetricValue,
      metric_direction: metricDirection as "higher_is_better" | "lower_is_better",
      eligibility: eligibility as "eligible" | "disqualified" | "infra_miss",
      normalized_utility: normalizedUtility,
      auarc,
      failure_mode: failureMode,
      seed_panel_digest: seedPanelDigest,
      per_case_json: perCaseJson,
      eval_digest: evalDigest,
      created_at: toNullableString(e.created_at) ?? createdAt,
    });
  }

  const stmts: D1PreparedStatement[] = [
    env.DB
      .prepare(
        `INSERT INTO model_bench_campaigns (
          id, protocol_id, release_id, manifest_digest, model, harness, harness_version,
          codex_mode, arena, hardware_profile, suite, wall_s_cap, wall_s_used, tokens_total,
          cost_usd, iterations, budget_tier, continuation_turns, stopped_reason, infra_status,
          artifact_sha256, image_digest, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          protocol_id = excluded.protocol_id,
          release_id = excluded.release_id,
          manifest_digest = excluded.manifest_digest,
          model = excluded.model,
          harness = excluded.harness,
          harness_version = excluded.harness_version,
          codex_mode = excluded.codex_mode,
          arena = excluded.arena,
          hardware_profile = excluded.hardware_profile,
          suite = excluded.suite,
          wall_s_cap = excluded.wall_s_cap,
          wall_s_used = excluded.wall_s_used,
          tokens_total = excluded.tokens_total,
          cost_usd = excluded.cost_usd,
          iterations = excluded.iterations,
          budget_tier = excluded.budget_tier,
          continuation_turns = excluded.continuation_turns,
          stopped_reason = excluded.stopped_reason,
          infra_status = excluded.infra_status,
          artifact_sha256 = excluded.artifact_sha256,
          image_digest = excluded.image_digest,
          created_at = excluded.created_at`
      )
      .bind(
        id,
        protocolId,
        releaseId,
        manifestDigest,
        model,
        harness,
        harnessVersion,
        codexMode,
        arena,
        hardwareProfile,
        suite,
        wallSCap,
        wallSUsed,
        tokensTotal,
        costUsd,
        iterations,
        budgetTier,
        continuationTurns,
        stoppedReason,
        infraStatus,
        artifactSha,
        imageDigest,
        createdAt
      ),
  ];

  for (const ev of validatedEvals) {
    stmts.push(
      env.DB
        .prepare(
          `INSERT OR REPLACE INTO model_bench_evals (
            id, campaign_id, checkpoint_label, split, native_metric_name, native_metric_value,
            metric_direction, eligibility, normalized_utility, auarc, failure_mode,
            seed_panel_digest, per_case_json, eval_digest, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          ev.id,
          id,
          ev.checkpoint_label,
          ev.split,
          ev.native_metric_name,
          ev.native_metric_value,
          ev.metric_direction,
          ev.eligibility,
          ev.normalized_utility,
          ev.auarc,
          ev.failure_mode,
          ev.seed_panel_digest,
          ev.per_case_json,
          ev.eval_digest,
          ev.created_at
        )
    );
  }

  await runBatch(env.DB, stmts);

  return out(201, {
    ok: true,
    id,
    eval_count: validatedEvals.length,
  });
};
