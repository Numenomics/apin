// Deep persistence & domain-invariant module for apin Flywheel v3.

import type {
  Args,
  ClaimRow,
  D1DatabaseLike,
  D1PreparedStatement,
  D1Result,
  LineageEntry,
  Outcome,
  SubmissionRecord,
  SubmissionRow,
  VerificationAttemptRow,
} from "./types.ts";
import {
  ARENA_RANKING,
  ARENAS,
  type Arena,
  FAILURE_MODES,
  GEOMETRY_NICHES,
  ID_RULE,
  isOpenEndedView,
  LIMITS,
  OPEN_ENDED_FAILURE_FLOOR,
  OPEN_ENDED_STEP_MIN_ABS_DELTA,
  PARENT_RELATIONS,
  SIMPLE_ID_RE,
  type VerificationTier,
} from "./config.ts";
import {
  nowIso,
  out,
  parseJsonSafe,
  serializeJsonField,
  toFiniteInt,
  toFiniteNumber,
  toNullableString,
  utf8Length,
} from "./utils.ts";

export const ARENA_SET = new Set<string>(ARENAS);
export const FAILURE_MODE_SET = new Set<string>(FAILURE_MODES);

export const SUBMISSION_SEARCH_TEXT =
  "(coalesce(method, '') || ' ' || coalesce(method_family, '') || ' ' || coalesce(method_summary, '') || ' ' || " +
  "coalesce(delta_summary, '') || ' ' || coalesce(hypothesis, '') || ' ' || id || ' ' || " +
  "coalesce(author, '') || ' ' || coalesce(agent_model, '') || ' ' || coalesce(harlequin_id, '') || ' ' || " +
  "coalesce(codex_refs, '') || ' ' || suite)";

export function searchTerms(q: string): string[] {
  return (q.match(/[\p{L}\p{N}_.:/-]+/gu) ?? [])
    .map((t) => t.slice(0, 64))
    .filter((t, i, all) => all.indexOf(t) === i)
    .slice(0, 6);
}

export function likePattern(term: string): string {
  return `%${term.replace(/[\\%_]/g, (c) => `\\${c}`)}%`;
}

const GEOMETRY_NICHE_SET = new Set<string>(GEOMETRY_NICHES);

export const FRONTIER_CASE_NICHES: Record<string, ReadonlyArray<string>> = {
  exact_bimodal_2d: ["multimodal"],
  exact_multimodal_4d: ["multimodal"],
  exact_student_t_4d: ["heavy_tail"],
  exact_funnel_10d: ["funnel"],
  student_t_mix_10d: ["multimodal", "heavy_tail"],
  ill_cond_gaussian_100d: ["stiff_high_d"],
  exact_blr_5d: ["stiff_high_d"],
  friends_few_group_j4: ["glmm_non_gaussian"],
  friends_ordinal_j5_k4: ["glmm_non_gaussian"],
  friends_hmetad_sdt: ["glmm_non_gaussian"],
  friends_gp_lengthscale_funnel: ["funnel"],
  friends_bnn_xor_moons: ["glmm_non_gaussian"],
};

/** Derive canonical MAP-Elites geometry-niche means from open-ended `metrics.cases` when present. */
export function deriveNicheScoresFromMetrics(metrics: Record<string, unknown> | null): Record<string, number> | null {
  if (!metrics || !Array.isArray(metrics.cases)) return null;
  const sums: Record<string, { sum: number; count: number }> = {};
  for (const rawCase of metrics.cases) {
    if (!rawCase || typeof rawCase !== "object") continue;
    const item = rawCase as Record<string, unknown>;
    const caseId = typeof item.case_id === "string" ? item.case_id : typeof item.case === "string" ? item.case : null;
    const openScore = toFiniteNumber(item.open_score);
    if (!caseId || openScore === null || Math.abs(openScore) > 100) continue;
    const niches = FRONTIER_CASE_NICHES[caseId];
    if (!niches) continue;
    for (const niche of niches) {
      const acc = sums[niche] ?? { sum: 0, count: 0 };
      acc.sum += openScore;
      acc.count += 1;
      sums[niche] = acc;
    }
  }
  const derived: Record<string, number> = {};
  for (const niche of GEOMETRY_NICHES) {
    const acc = sums[niche];
    if (acc && acc.count > 0) {
      derived[niche] = Number((acc.sum / acc.count).toFixed(6));
    }
  }
  return Object.keys(derived).length > 0 ? derived : null;
}

/** Resolve authoritative `niche_scores_json` on verification, replacing contributor claims with measured metrics. */
export function verifiedNicheScoresJson(existing: SubmissionRow, effectiveMetricsJson: string | null): string | null {
  const derived = deriveNicheScoresFromMetrics(parseJsonSafe<Record<string, unknown> | null>(effectiveMetricsJson, null));
  if (derived) return JSON.stringify(derived);
  if (isOpenEndedView(existing.arena, existing.suite) || existing.author_tier !== "admin") return null;
  return existing.niche_scores_json;
}

/** Coerce a stored/parsed niche-score map to canonical finite numbers only (null if unusable/empty). */
export function sanitizeNicheScores(raw: unknown): Record<string, number> | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const outScores: Record<string, number> = {};
  for (const niche of GEOMETRY_NICHES) {
    const v = toFiniteNumber((raw as Record<string, unknown>)[niche]);
    if (v !== null && Number.isFinite(v)) outScores[niche] = v;
  }
  // Preserve any non-canonical keys only if already sanitized upstream; deserialize stays canonical.
  void GEOMETRY_NICHE_SET;
  return Object.keys(outScores).length > 0 ? outScores : null;
}

export async function runBatch(db: D1DatabaseLike, stmts: D1PreparedStatement[]): Promise<D1Result[]> {
  if (stmts.length === 0) return [];
  if (typeof db.batch === "function") return db.batch(stmts);
  const results: D1Result[] = [];
  for (const s of stmts) results.push(await s.run());
  return results;
}

export async function batchAll<T = Record<string, unknown>>(
  db: D1DatabaseLike,
  stmts: D1PreparedStatement[]
): Promise<T[][]> {
  if (stmts.length === 0) return [];
  if (typeof db.batch === "function") {
    const res = await db.batch<T>(stmts);
    return res.map((r) => r.results ?? []);
  }
  const outRows: T[][] = [];
  for (const s of stmts) {
    const r = await s.all<T>();
    outRows.push(r.results ?? []);
  }
  return outRows;
}

export function rankingFor(arena: string | null): { direction: "asc" | "desc"; metric: string } {
  if (arena && arena in ARENA_RANKING) {
    const r = ARENA_RANKING[arena as Arena];
    return { direction: r.direction, metric: r.metric };
  }
  return { direction: "desc", metric: "primary_score" };
}

export function orderSqlFor(arena: string, includeClaimed = false, suite?: string): string {
  const dir = rankingFor(arena).direction;
  const openEnded = suite ? isOpenEndedView(arena, suite) : false;
  if (includeClaimed) {
    // Verified rows always rank above claimed rows when both are shown.
    const verifiedFirst = "CASE WHEN state = 'verified' THEN 0 ELSE 1 END ASC";
    if (openEnded) {
      return `ORDER BY ${verifiedFirst}, COALESCE(primary_score, claimed_primary_score, -1e18) DESC, created_at ASC, id ASC`;
    }
    if (dir === "asc") {
      return `ORDER BY ${verifiedFirst}, COALESCE(primary_score, claimed_primary_score, 1e18) ASC, COALESCE(wall_s_median, claimed_wall_s, 1e18) ASC, created_at ASC, id ASC`;
    }
    return `ORDER BY ${verifiedFirst}, COALESCE(primary_score, claimed_primary_score, -1e18) DESC, COALESCE(s_precision, -1) DESC, COALESCE(s_exploratory, -1) DESC, COALESCE(wall_s_median, claimed_wall_s, 1e18) ASC, created_at ASC, id ASC`;
  }
  if (openEnded) {
    return "ORDER BY COALESCE(primary_score, -1e18) DESC, created_at ASC, id ASC";
  }
  if (dir === "asc") {
    return "ORDER BY COALESCE(primary_score, 1e18) ASC, COALESCE(wall_s_median, 1e18) ASC, created_at ASC, id ASC";
  }
  return "ORDER BY COALESCE(primary_score, -1e18) DESC, COALESCE(s_precision, -1) DESC, COALESCE(s_exploratory, -1) DESC, COALESCE(wall_s_median, 1e18) ASC, created_at ASC, id ASC";
}

export function deserializeSubmission(row: SubmissionRow, rank?: number): SubmissionRecord {
  const parsedRefs = parseJsonSafe<unknown>(row.codex_refs, []);
  const codexRefs = Array.isArray(parsedRefs)
    ? parsedRefs.map((x) => String(x)).filter((x) => x.length > 0)
    : [];

  const metrics = parseJsonSafe<Record<string, unknown> | null>(row.metrics_json, null);
  const explicitNicheScores = sanitizeNicheScores(parseJsonSafe<unknown>(row.niche_scores_json, null));

  const rec: SubmissionRecord = {
    id: row.id,
    arena: row.arena,
    output_contract: row.output_contract,
    access_contract: row.access_contract,
    workload: row.workload,
    hardware_profile: row.hardware_profile,
    suite: row.suite,
    release_id: row.release_id,

    method: row.method,
    method_family: row.method_family,
    role: row.role,
    language: row.language ?? null,
    precision: row.precision ?? null,
    timing_mode: row.timing_mode ?? null,
    training_provenance: row.training_provenance ?? null,
    certified: row.certified === null || row.certified === undefined ? null : Number(row.certified) === 1,
    harlequin_id: row.harlequin_id ?? null,
    codex_refs: codexRefs,

    method_summary: row.method_summary,
    delta_summary: row.delta_summary ?? null,
    hypothesis: row.hypothesis ?? null,
    decision: row.decision,

    author: row.author,
    author_tier: row.author_tier,
    agent_model: row.agent_model ?? null,
    model_id: row.model_id ?? null,
    agent_harness: row.agent_harness ?? null,
    run_id: row.run_id ?? null,

    has_source: Boolean(row.source_sha),
    source_sha: row.source_sha ?? null,
    artifact_ref: row.artifact_ref ?? null,
    code_sha: row.code_sha ?? null,
    niche_scores: explicitNicheScores ?? deriveNicheScoresFromMetrics(metrics),
    lean_theorem: row.lean_theorem ?? null,
    lean_source_sha256: row.lean_source_sha256 ?? null,
    lean_verified: Number(row.lean_verified ?? 0) === 1,
    lean_verified_at: row.lean_verified_at ?? null,
    lean_verified_by: row.lean_verified_by ?? null,

    claimed_primary_score: toFiniteNumber(row.claimed_primary_score),
    claimed_wall_s: toFiniteNumber(row.claimed_wall_s),
    claimed_metrics: parseJsonSafe<Record<string, unknown> | null>(row.claimed_metrics_json, null),
    claimed_incumbent_id: row.claimed_incumbent_id ?? null,
    claimed_incumbent_sha256: row.claimed_incumbent_sha256 ?? null,
    claimed_paired_log_ratio_median: toFiniteNumber(row.claimed_paired_log_ratio_median),
    claimed_paired_log_ratio_ci_lo: toFiniteNumber(row.claimed_paired_log_ratio_ci_lo),
    claimed_paired_log_ratio_ci_hi: toFiniteNumber(row.claimed_paired_log_ratio_ci_hi),
    claimed_bias_ess_per_1k_evals: toFiniteNumber(row.claimed_bias_ess_per_1k_evals),

    primary_score: toFiniteNumber(row.primary_score),
    s_exploratory: toFiniteNumber(row.s_exploratory),
    s_standard: toFiniteNumber(row.s_standard),
    s_precision: toFiniteNumber(row.s_precision),
    score_se: toFiniteNumber(row.score_se),
    n_replicates: toFiniteInt(row.n_replicates),
    wall_s_median: toFiniteNumber(row.wall_s_median),
    evals_median: toFiniteNumber(row.evals_median),
    t_train_s: toFiniteNumber(row.t_train_s),
    t_infer_s: toFiniteNumber(row.t_infer_s),
    tpr_seen: toFiniteNumber(row.tpr_seen),
    tpr_held_out: toFiniteNumber(row.tpr_held_out),
    fpr_ucb_95: toFiniteNumber(row.fpr_ucb_95),
    cert_violations: toFiniteInt(row.cert_violations),
    metrics,
    eval_digest: row.eval_digest ?? null,
    incumbent_id: row.incumbent_id ?? null,
    incumbent_sha256: row.incumbent_sha256 ?? null,
    paired_log_ratio_median: toFiniteNumber(row.paired_log_ratio_median),
    paired_log_ratio_ci_lo: toFiniteNumber(row.paired_log_ratio_ci_lo),
    paired_log_ratio_ci_hi: toFiniteNumber(row.paired_log_ratio_ci_hi),
    paired_vs_nutpie_median: toFiniteNumber(row.paired_vs_nutpie_median),
    paired_vs_nutpie_ci_lo: toFiniteNumber(row.paired_vs_nutpie_ci_lo),
    paired_vs_nutpie_ci_hi: toFiniteNumber(row.paired_vs_nutpie_ci_hi),
    bias_ess_per_1k_evals: toFiniteNumber(row.bias_ess_per_1k_evals),
    verification_tier: (row.verification_tier ?? (row.state === "verified" ? "official" : "claimed")) as VerificationTier,
    community_verified_at: row.community_verified_at ?? null,
    failure_mode: row.failure_mode ?? null,

    state: row.state,
    provenance: row.state === "verified" ? "verified" : "claimed",
    state_reason: row.state_reason ?? null,
    state_reason_source: row.state_reason_source ?? null,
    state_by: row.state_by ?? null,
    state_at: row.state_at ?? null,
    verified_by: row.verified_by ?? null,
    verified_at: row.verified_at ?? null,
    frontier_step: Number(row.frontier_step) === 1,

    created_at: row.created_at,
    updated_at: row.updated_at,
  };
  if (rank !== undefined) rec.rank = rank;
  return rec;
}

export async function getSubmissionRow(db: D1DatabaseLike, id: string): Promise<SubmissionRow | null> {
  return db.prepare("SELECT * FROM submissions WHERE id = ?").bind(id).first<SubmissionRow>();
}

// ---------------------------------------------------------------------------
// Input validators for parents, codex refs, metrics JSON, and verified scores
// ---------------------------------------------------------------------------

export interface ParentEdgeInput {
  parent: string;
  relation: string;
}

export function parseParents(
  args: Args,
  selfId: string
): { given: boolean; edges: ParentEdgeInput[] } | Outcome {
  const hasParentIds = args.parent_ids !== undefined;
  const hasParentId = args.parent_id !== undefined;
  if (!hasParentIds && !hasParentId) return { given: false, edges: [] };

  const edges: ParentEdgeInput[] = [];
  const seen = new Set<string>();
  const add = (parent: string, relation: string): Outcome | null => {
    if (!SIMPLE_ID_RE.test(parent)) {
      return out(400, { error: "invalid_identifier", field: "parent_ids", rule: ID_RULE });
    }
    if (parent === selfId) {
      return out(400, { error: "self_parent", detail: "a submission cannot be its own parent" });
    }
    if (!PARENT_RELATIONS.has(relation)) {
      return out(400, { error: "invalid_parent_relation", allowed: [...PARENT_RELATIONS] });
    }
    const key = `${parent}|${relation}`;
    if (!seen.has(key)) {
      seen.add(key);
      edges.push({ parent, relation });
    }
    return null;
  };

  if (hasParentIds && args.parent_ids !== null) {
    if (!Array.isArray(args.parent_ids)) {
      return out(400, { error: "invalid_parent_ids", detail: "parent_ids must be an array" });
    }
    if (args.parent_ids.length > LIMITS.maxParents) {
      return out(400, { error: "too_many_parents", max: LIMITS.maxParents });
    }
    for (const item of args.parent_ids) {
      if (typeof item === "string" || Number.isSafeInteger(item)) {
        const p = String(item).trim();
        if (!p) continue;
        const err = add(p, "incumbent");
        if (err) return err;
      } else if (item && typeof item === "object" && !Array.isArray(item)) {
        const obj = item as Record<string, unknown>;
        const p = toNullableString(obj.id ?? obj.parent);
        if (!p) return out(400, { error: "invalid_parent_ids", detail: "each parent entry requires id" });
        const rel = toNullableString(obj.relation) ?? "incumbent";
        const err = add(p, rel);
        if (err) return err;
      } else {
        return out(400, { error: "invalid_parent_ids" });
      }
    }
  }

  if (hasParentId && args.parent_id !== null) {
    const p = toNullableString(args.parent_id);
    if (p) {
      const err = add(p, "incumbent");
      if (err) return err;
    }
  }
  return { given: true, edges };
}

export function parseCodexRefs(raw: unknown): string[] | Outcome {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) return out(400, { error: "invalid_codex_refs", detail: "expected an array of strings" });
  if (raw.length > LIMITS.maxCodexRefs) return out(400, { error: "too_many_codex_refs", max: LIMITS.maxCodexRefs });
  const refs: string[] = [];
  for (const item of raw) {
    const s = toNullableString(item);
    if (!s || !SIMPLE_ID_RE.test(s)) {
      return out(400, { error: "invalid_identifier", field: "codex_refs", rule: ID_RULE });
    }
    if (!refs.includes(s)) refs.push(s);
  }
  return refs;
}

export function validateMetricsJson(
  args: Args,
  objKey: string,
  jsonKey: string,
  maxBytes = LIMITS.metricsBytes
): { ok: true; provided: boolean; value: string | null } | { ok: false; outcome: Outcome } {
  const hasObj = args[objKey] !== undefined;
  const hasStr = args[jsonKey] !== undefined;
  if (!hasObj && !hasStr) return { ok: true, provided: false, value: null };
  const raw = hasObj ? args[objKey] : args[jsonKey];
  if (raw === null || raw === "") return { ok: true, provided: true, value: null };

  let serialized: string | null;
  if (typeof raw === "string") {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { ok: false, outcome: out(400, { error: "invalid_metrics_json", field: jsonKey }) };
      }
      serialized = JSON.stringify(parsed);
    } catch {
      return { ok: false, outcome: out(400, { error: "invalid_metrics_json", field: jsonKey }) };
    }
  } else if (typeof raw === "object" && !Array.isArray(raw)) {
    serialized = serializeJsonField(raw);
  } else {
    return { ok: false, outcome: out(400, { error: "invalid_metrics_json", field: objKey }) };
  }

  if (serialized !== null && utf8Length(serialized) > maxBytes) {
    return {
      ok: false,
      outcome: out(413, { error: "payload_too_large", field: jsonKey, max_bytes: maxBytes }),
    };
  }
  return { ok: true, provided: true, value: serialized };
}

export interface VerifiedScoreFields {
  primary_score: number | null;
  s_exploratory: number | null;
  s_standard: number | null;
  s_precision: number | null;
  score_se: number | null;
  n_replicates: number | null;
  wall_s_median: number | null;
  evals_median: number | null;
  t_train_s: number | null;
  t_infer_s: number | null;
  tpr_seen: number | null;
  tpr_held_out: number | null;
  fpr_ucb_95: number | null;
  cert_violations: number | null;
  metrics_json: string | null;
  metrics_provided: boolean;
  eval_digest: string | null;
  failure_mode: string | null;
}

function optUnit(args: Args, field: string): { ok: true; value: number | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined || args[field] === null || args[field] === "") return { ok: true, value: null };
  const n = toFiniteNumber(args[field]);
  if (n === null || n < 0 || n > 1) {
    return { ok: false, outcome: out(400, { error: "invalid_score_range", field, range: [0, 1] }) };
  }
  return { ok: true, value: n };
}

function optNonNeg(args: Args, field: string): { ok: true; value: number | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined || args[field] === null || args[field] === "") return { ok: true, value: null };
  const n = toFiniteNumber(args[field]);
  if (n === null || n < 0) {
    return { ok: false, outcome: out(400, { error: "invalid_metric", field, min: 0 }) };
  }
  return { ok: true, value: n };
}

function optNonNegInt(args: Args, field: string, min = 0): { ok: true; value: number | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined || args[field] === null || args[field] === "") return { ok: true, value: null };
  const n = toFiniteNumber(args[field]);
  if (n === null || !Number.isInteger(n) || n < min) {
    return { ok: false, outcome: out(400, { error: "invalid_metric", field, min, integer: true }) };
  }
  return { ok: true, value: n };
}

function optFinite(args: Args, field: string): { ok: true; provided: boolean; value: number | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined) return { ok: true, provided: false, value: null };
  if (args[field] === null || args[field] === "") return { ok: true, provided: true, value: null };
  const n = toFiniteNumber(args[field]);
  if (n === null) {
    return { ok: false, outcome: out(400, { error: "invalid_metric", field }) };
  }
  return { ok: true, provided: true, value: n };
}

function optSha256(args: Args, field: string): { ok: true; provided: boolean; value: string | null } | { ok: false; outcome: Outcome } {
  if (args[field] === undefined) return { ok: true, provided: false, value: null };
  const raw = toNullableString(args[field]);
  if (raw === null) return { ok: true, provided: true, value: null };
  const hex = raw.toLowerCase();
  if (!/^[0-9a-f]{64}$/.test(hex)) {
    return {
      ok: false,
      outcome: out(400, { error: `invalid_${field}`, field, detail: `${field} must be 64 lowercase hex characters` }),
    };
  }
  return { ok: true, provided: true, value: hex };
}

function checkCiOrder(
  lo: number | null,
  med: number | null,
  hi: number | null,
  prefix: string
): Outcome | null {
  if (lo !== null && med !== null && lo > med) {
    return out(400, {
      error: "invalid_paired_ci",
      detail: `${prefix}_ci_lo (${lo}) must be <= ${prefix}_median (${med})`,
    });
  }
  if (med !== null && hi !== null && med > hi) {
    return out(400, {
      error: "invalid_paired_ci",
      detail: `${prefix}_median (${med}) must be <= ${prefix}_ci_hi (${hi})`,
    });
  }
  if (lo !== null && hi !== null && lo > hi) {
    return out(400, {
      error: "invalid_paired_ci",
      detail: `${prefix}_ci_lo (${lo}) must be <= ${prefix}_ci_hi (${hi})`,
    });
  }
  return null;
}

export interface ClaimedPairedFields {
  claimed_incumbent_id: string | null;
  claimed_incumbent_sha256: string | null;
  claimed_paired_log_ratio_median: number | null;
  claimed_paired_log_ratio_ci_lo: number | null;
  claimed_paired_log_ratio_ci_hi: number | null;
  claimed_bias_ess_per_1k_evals: number | null;
}

export function validateClaimedPairedFields(
  args: Args,
  selfId: string
): { ok: true; fields: ClaimedPairedFields } | { ok: false; outcome: Outcome } {
  const incId = toNullableString(args.claimed_incumbent_id);
  if (incId !== null) {
    if (!SIMPLE_ID_RE.test(incId)) {
      return { ok: false, outcome: out(400, { error: "invalid_identifier", field: "claimed_incumbent_id", rule: ID_RULE }) };
    }
    if (incId === selfId) {
      return { ok: false, outcome: out(400, { error: "self_parent", detail: "a submission cannot be its own incumbent" }) };
    }
  }
  const incSha = optSha256(args, "claimed_incumbent_sha256");
  if (!incSha.ok) return incSha;
  const med = optFinite(args, "claimed_paired_log_ratio_median");
  if (!med.ok) return med;
  const lo = optFinite(args, "claimed_paired_log_ratio_ci_lo");
  if (!lo.ok) return lo;
  const hi = optFinite(args, "claimed_paired_log_ratio_ci_hi");
  if (!hi.ok) return hi;
  const ciErr = checkCiOrder(lo.value, med.value, hi.value, "claimed_paired_log_ratio");
  if (ciErr) return { ok: false, outcome: ciErr };

  const biasEss = optNonNeg(args, "claimed_bias_ess_per_1k_evals");
  if (!biasEss.ok) return biasEss;

  return {
    ok: true,
    fields: {
      claimed_incumbent_id: incId,
      claimed_incumbent_sha256: incSha.value,
      claimed_paired_log_ratio_median: med.value,
      claimed_paired_log_ratio_ci_lo: lo.value,
      claimed_paired_log_ratio_ci_hi: hi.value,
      claimed_bias_ess_per_1k_evals: biasEss.value,
    },
  };
}

export interface AutoresearchSubmissionFields {
  niche_scores_json: string | null;
  niche_scores_provided: boolean;
  model_id: string | null;
  model_id_provided: boolean;
  agent_harness: string | null;
  agent_harness_provided: boolean;
  lean_theorem: string | null;
  lean_theorem_provided: boolean;
  lean_source_sha256: string | null;
  lean_source_sha256_provided: boolean;
  lean_verified: number | null;
  lean_verified_provided: boolean;
}

/**
 * Validates the optional, additive auto-research community fields on a submission:
 * per-geometry `niche_scores`, Yukon/LeftToSolve-style `model_id`/`agent_harness`
 * attribution, and Lean (`pudding`) certificate metadata. `lean_verified` is
 * server-controlled (admin endpoint only); non-admins are rejected upstream via
 * VERIFIER_OWNED_FIELDS, and this parser simply reports what an admin requested.
 */
export function validateAutoresearchFields(
  args: Args
): { ok: true; fields: AutoresearchSubmissionFields } | { ok: false; outcome: Outcome } {
  // --- niche_scores: canonical geometry niches only, finite numeric values.
  // Values are either unit scores in [0, 1] or paired log-ratios (any finite
  // number); both conventions are "higher is better" for the elites board.
  const nicheProvided = args.niche_scores !== undefined || args.niche_scores_json !== undefined;
  let nicheJson: string | null = null;
  if (nicheProvided) {
    const rawNiche = args.niche_scores !== undefined ? args.niche_scores : args.niche_scores_json;
    if (rawNiche !== null && rawNiche !== "") {
      let parsed: unknown = rawNiche;
      if (typeof rawNiche === "string") {
        try {
          parsed = JSON.parse(rawNiche);
        } catch {
          return { ok: false, outcome: out(400, { error: "invalid_niche_scores", detail: "niche_scores must be a JSON object keyed by geometry niche" }) };
        }
      }
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { ok: false, outcome: out(400, { error: "invalid_niche_scores", detail: "niche_scores must be an object keyed by geometry niche" }) };
      }
      const obj = parsed as Record<string, unknown>;
      const clean: Record<string, number> = {};
      for (const key of Object.keys(obj)) {
        if (!GEOMETRY_NICHE_SET.has(key)) {
          return {
            ok: false,
            outcome: out(400, {
              error: "invalid_niche",
              field: "niche_scores",
              niche: key,
              allowed: [...GEOMETRY_NICHES],
            }),
          };
        }
        const val = obj[key];
        const num = typeof val === "boolean" ? null : toFiniteNumber(val);
        if (num === null || !Number.isFinite(num) || Math.abs(num) > 100) {
          return {
            ok: false,
            outcome: out(400, {
              error: "invalid_niche_score",
              field: "niche_scores",
              niche: key,
              detail: "niche scores must be finite numbers in [0, 1] (unit score) or a paired log-ratio",
            }),
          };
        }
        clean[key] = num;
      }
      if (Object.keys(clean).length > 0) {
        // Serialize in canonical niche order for deterministic storage/dedup.
        const ordered: Record<string, number> = {};
        for (const niche of GEOMETRY_NICHES) {
          if (niche in clean) ordered[niche] = clean[niche];
        }
        nicheJson = JSON.stringify(ordered);
      }
    }
  }

  const modelIdProvided = args.model_id !== undefined;
  const modelId = toNullableString(args.model_id);
  if (modelId !== null && modelId.length > LIMITS.modelIdChars) {
    return { ok: false, outcome: out(400, { error: "field_too_long", field: "model_id", max: LIMITS.modelIdChars }) };
  }
  const harnessProvided = args.agent_harness !== undefined;
  const harness = toNullableString(args.agent_harness);
  if (harness !== null && harness.length > LIMITS.agentHarnessChars) {
    return { ok: false, outcome: out(400, { error: "field_too_long", field: "agent_harness", max: LIMITS.agentHarnessChars }) };
  }

  const leanTheoremProvided = args.lean_theorem !== undefined;
  const leanTheorem = toNullableString(args.lean_theorem);
  if (leanTheorem !== null) {
    if (leanTheorem.length > LIMITS.leanTheoremChars || !/^[A-Za-z_][A-Za-z0-9_.\-]*$/.test(leanTheorem)) {
      return {
        ok: false,
        outcome: out(400, {
          error: "invalid_lean_theorem",
          field: "lean_theorem",
          detail: "lean_theorem must be a dotted Lean identifier such as Cascade.MultiDriverCgtt.cgtt_left_inverse",
        }),
      };
    }
  }

  const leanSha = optSha256(args, "lean_source_sha256");
  if (!leanSha.ok) return leanSha;

  const leanVerifiedProvided = args.lean_verified !== undefined;
  let leanVerified: number | null = null;
  if (leanVerifiedProvided && args.lean_verified !== null && args.lean_verified !== "") {
    if (args.lean_verified === true || args.lean_verified === 1 || args.lean_verified === "1" || args.lean_verified === "true") {
      leanVerified = 1;
    } else if (args.lean_verified === false || args.lean_verified === 0 || args.lean_verified === "0" || args.lean_verified === "false") {
      leanVerified = 0;
    } else {
      return { ok: false, outcome: out(400, { error: "invalid_lean_verified", detail: "lean_verified must be a boolean" }) };
    }
  }

  return {
    ok: true,
    fields: {
      niche_scores_json: nicheJson,
      niche_scores_provided: nicheProvided,
      model_id: modelId,
      model_id_provided: modelIdProvided,
      agent_harness: harness,
      agent_harness_provided: harnessProvided,
      lean_theorem: leanTheorem,
      lean_theorem_provided: leanTheoremProvided,
      lean_source_sha256: leanSha.value,
      lean_source_sha256_provided: leanSha.provided,
      lean_verified: leanVerified,
      lean_verified_provided: leanVerifiedProvided,
    },
  };
}

export interface VerifiedPairedFields {
  incumbent_id: string | null;
  incumbent_id_provided: boolean;
  incumbent_sha256: string | null;
  incumbent_sha256_provided: boolean;
  paired_log_ratio_median: number | null;
  paired_log_ratio_ci_lo: number | null;
  paired_log_ratio_ci_hi: number | null;
  paired_log_ratio_provided: boolean;
  paired_vs_nutpie_median: number | null;
  paired_vs_nutpie_ci_lo: number | null;
  paired_vs_nutpie_ci_hi: number | null;
  paired_vs_nutpie_provided: boolean;
  bias_ess_per_1k_evals: number | null;
  bias_ess_provided: boolean;
  draws_sha256: string | null;
}

export function validateVerifiedPairedFields(
  args: Args
): { ok: true; fields: VerifiedPairedFields } | { ok: false; outcome: Outcome } {
  const incIdProvided = args.incumbent_id !== undefined;
  const incId = toNullableString(args.incumbent_id);
  if (incId !== null && !SIMPLE_ID_RE.test(incId)) {
    return { ok: false, outcome: out(400, { error: "invalid_identifier", field: "incumbent_id", rule: ID_RULE }) };
  }
  const incSha = optSha256(args, "incumbent_sha256");
  if (!incSha.ok) return incSha;

  const pMed = optFinite(args, "paired_log_ratio_median");
  if (!pMed.ok) return pMed;
  const pLo = optFinite(args, "paired_log_ratio_ci_lo");
  if (!pLo.ok) return pLo;
  const pHi = optFinite(args, "paired_log_ratio_ci_hi");
  if (!pHi.ok) return pHi;
  const pCiErr = checkCiOrder(pLo.value, pMed.value, pHi.value, "paired_log_ratio");
  if (pCiErr) return { ok: false, outcome: pCiErr };

  const nMed = optFinite(args, "paired_vs_nutpie_median");
  if (!nMed.ok) return nMed;
  const nLo = optFinite(args, "paired_vs_nutpie_ci_lo");
  if (!nLo.ok) return nLo;
  const nHi = optFinite(args, "paired_vs_nutpie_ci_hi");
  if (!nHi.ok) return nHi;
  const nCiErr = checkCiOrder(nLo.value, nMed.value, nHi.value, "paired_vs_nutpie");
  if (nCiErr) return { ok: false, outcome: nCiErr };

  const biasEssProvided = args.bias_ess_per_1k_evals !== undefined;
  const biasEss = optNonNeg(args, "bias_ess_per_1k_evals");
  if (!biasEss.ok) return biasEss;

  const drawsSha = optSha256(args, "draws_sha256");
  if (!drawsSha.ok) return drawsSha;

  return {
    ok: true,
    fields: {
      incumbent_id: incId,
      incumbent_id_provided: incIdProvided,
      incumbent_sha256: incSha.value,
      incumbent_sha256_provided: incSha.provided,
      paired_log_ratio_median: pMed.value,
      paired_log_ratio_ci_lo: pLo.value,
      paired_log_ratio_ci_hi: pHi.value,
      paired_log_ratio_provided: pMed.provided || pLo.provided || pHi.provided,
      paired_vs_nutpie_median: nMed.value,
      paired_vs_nutpie_ci_lo: nLo.value,
      paired_vs_nutpie_ci_hi: nHi.value,
      paired_vs_nutpie_provided: nMed.provided || nLo.provided || nHi.provided,
      bias_ess_per_1k_evals: biasEss.value,
      bias_ess_provided: biasEssProvided,
      draws_sha256: drawsSha.value,
    },
  };
}

/**
 * Validates verifier-owned score fields strictly against the arena's mathematical invariants.
 * When `requirePassing` is true, primary_score (and s_standard on runged arenas) is required.
 */
export function validateVerifiedScores(
  arena: Arena,
  args: Args,
  requirePassing: boolean,
  suite?: string,
  allowPairedWithoutPrimary = false
): { ok: true; fields: VerifiedScoreFields } | { ok: false; outcome: Outcome } {
  const rank = ARENA_RANKING[arena];
  const openEnded = Boolean(suite && isOpenEndedView(arena, suite));
  const mustHavePrimary = requirePassing && !allowPairedWithoutPrimary;

  const sExp = optUnit(args, "s_exploratory");
  if (!sExp.ok) return sExp;
  const sStd = optUnit(args, "s_standard");
  if (!sStd.ok) return sStd;
  const sPre = optUnit(args, "s_precision");
  if (!sPre.ok) return sPre;

  const scoreSe = optNonNeg(args, "score_se");
  if (!scoreSe.ok) return scoreSe;
  const nReps = optNonNegInt(args, "n_replicates", 1);
  if (!nReps.ok) return nReps;
  const wallS = optNonNeg(args, "wall_s_median");
  if (!wallS.ok) return wallS;
  const evalsMed = optNonNeg(args, "evals_median");
  if (!evalsMed.ok) return evalsMed;
  const tTrain = optNonNeg(args, "t_train_s");
  if (!tTrain.ok) return tTrain;
  const tInfer = optNonNeg(args, "t_infer_s");
  if (!tInfer.ok) return tInfer;
  const tprSeen = optUnit(args, "tpr_seen");
  if (!tprSeen.ok) return tprSeen;
  const tprHeld = optUnit(args, "tpr_held_out");
  if (!tprHeld.ok) return tprHeld;
  const fprUcb = optUnit(args, "fpr_ucb_95");
  if (!fprUcb.ok) return fprUcb;
  const certViol = optNonNegInt(args, "cert_violations", 0);
  if (!certViol.ok) return certViol;

  const metricsCheck = validateMetricsJson(args, "metrics", "metrics_json");
  if (!metricsCheck.ok) return metricsCheck;

  const evalDigest = toNullableString(args.eval_digest);
  if (evalDigest !== null && !SIMPLE_ID_RE.test(evalDigest)) {
    return { ok: false, outcome: out(400, { error: "invalid_identifier", field: "eval_digest", rule: ID_RULE }) };
  }

  const failureMode = toNullableString(args.failure_mode);
  if (failureMode !== null && !FAILURE_MODE_SET.has(failureMode)) {
    return { ok: false, outcome: out(400, { error: "invalid_failure_mode", allowed: [...FAILURE_MODES] }) };
  }

  const rawPrimary = args.primary_score === undefined || args.primary_score === null || args.primary_score === ""
    ? null
    : toFiniteNumber(args.primary_score);
  if (args.primary_score !== undefined && args.primary_score !== null && args.primary_score !== "" && rawPrimary === null) {
    return { ok: false, outcome: out(400, { error: "invalid_primary_score" }) };
  }

  let primaryScore = rawPrimary;

  // Enforce arena-specific mathematical invariants (zero loopholes!)
  if (openEnded) {
    if (mustHavePrimary && primaryScore === null) {
      return {
        ok: false,
        outcome: out(400, {
          error: "missing_primary_score",
          detail: "primary_score (unbounded open-ended score >= -8.0) is required for verified frontier submissions",
        }),
      };
    }
    if (primaryScore !== null && primaryScore < OPEN_ENDED_FAILURE_FLOOR) {
      return {
        ok: false,
        outcome: out(400, {
          error: "invalid_score_range",
          field: "primary_score",
          min: OPEN_ENDED_FAILURE_FLOOR,
        }),
      };
    }
  } else if (rank.usesRungs) {
    if (mustHavePrimary && sStd.value === null) {
      return {
        ok: false,
        outcome: out(400, {
          error: "invalid_primary_score",
          detail: `s_standard in [0, 1] is required for verified ${arena} submissions`,
        }),
      };
    }
    if (primaryScore === null && sStd.value !== null) {
      primaryScore = sStd.value;
    }
    if (primaryScore !== null) {
      if (primaryScore < 0 || primaryScore > 1) {
        return { ok: false, outcome: out(400, { error: "invalid_score_range", field: "primary_score", range: [0, 1] }) };
      }
      if (sStd.value !== null && Math.abs(primaryScore - sStd.value) > 1e-12) {
        return {
          ok: false,
          outcome: out(400, {
            error: "invalid_primary_score",
            detail: `primary_score (${primaryScore}) must equal s_standard (${sStd.value}) for arena=${arena}`,
          }),
        };
      }
    }
    if (arena === "optimum" && certViol.value !== null && certViol.value > 0) {
      if ((primaryScore !== null && primaryScore > 0) || (sStd.value !== null && sStd.value > 0)) {
        return {
          ok: false,
          outcome: out(400, {
            error: "unsound_certificate_score",
            detail: "optimum submissions with cert_violations > 0 must score 0.0 (zero tolerance)",
          }),
        };
      }
    }
  } else if (arena === "audit") {
    if (mustHavePrimary && primaryScore === null) {
      return { ok: false, outcome: out(400, { error: "missing_primary_score", detail: "primary_score (overall TPR) is required" }) };
    }
    if (primaryScore !== null && (primaryScore < 0 || primaryScore > 1)) {
      return { ok: false, outcome: out(400, { error: "invalid_score_range", field: "primary_score", range: [0, 1] }) };
    }
  } else if (arena === "amortized" || arena === "sbi") {
    if (mustHavePrimary && primaryScore === null) {
      return { ok: false, outcome: out(400, { error: "missing_primary_score", detail: "primary_score (Energy Score >= 0) is required" }) };
    }
    if (primaryScore !== null && primaryScore < 0) {
      return { ok: false, outcome: out(400, { error: "invalid_metric", field: "primary_score", min: 0 }) };
    }
  }

  return {
    ok: true,
    fields: {
      primary_score: primaryScore,
      s_exploratory: sExp.value,
      s_standard: sStd.value,
      s_precision: sPre.value,
      score_se: scoreSe.value,
      n_replicates: nReps.value,
      wall_s_median: wallS.value,
      evals_median: evalsMed.value,
      t_train_s: tTrain.value,
      t_infer_s: tInfer.value,
      tpr_seen: tprSeen.value,
      tpr_held_out: tprHeld.value,
      fpr_ucb_95: fprUcb.value,
      cert_violations: certViol.value,
      metrics_json: metricsCheck.value,
      metrics_provided: metricsCheck.provided,
      eval_digest: evalDigest,
      failure_mode: failureMode,
    },
  };
}

export function validateGpuT4Verification(
  hardwareProfile: string,
  args: Args,
  metricsJson: string | null
): { ok: true; timing_mode: string | null } | { ok: false; outcome: Outcome } {
  if (hardwareProfile !== "gpu-T4") {
    return { ok: true, timing_mode: null };
  }
  const metricsObj = parseJsonSafe<Record<string, unknown> | null>(metricsJson, null);
  const rawTiming = toNullableString(args.timing_mode ?? metricsObj?.timing_mode);
  if (rawTiming !== "cold") {
    return {
      ok: false,
      outcome: out(400, {
        error: "invalid_gpu_timing",
        detail: "verified gpu-T4 submissions require verifier-confirmed timing_mode='cold'",
      }),
    };
  }
  const fp64PassedRaw = args.fp64_diff_passed ?? metricsObj?.fp64_diff_passed;
  const fp64DiffRaw = args.fp64_max_abs_diff ?? metricsObj?.fp64_max_abs_diff;
  const fp64Diff = toFiniteNumber(fp64DiffRaw);
  const fp64Ok =
    fp64PassedRaw === true ||
    fp64PassedRaw === 1 ||
    (fp64PassedRaw !== false && fp64PassedRaw !== 0 && fp64Diff !== null && fp64Diff >= 0 && fp64Diff <= 1e-4);
  if (!fp64Ok) {
    return {
      ok: false,
      outcome: out(400, {
        error: "invalid_gpu_fp64_parity",
        detail: "verified gpu-T4 submissions require verifier-confirmed fp64_diff_passed=true (or fp64_max_abs_diff <= 1e-4)",
      }),
    };
  }
  return { ok: true, timing_mode: "cold" };
}

// ---------------------------------------------------------------------------
// Frontier step settlement per (arena, hardware_profile, suite)
// ---------------------------------------------------------------------------

/**
 * Recomputes `frontier_step` for one `(arena, hardware_profile, suite)` view.
 * Only verified `contender` submissions with a finite `primary_score` (and on `optimum`,
 * `cert_violations = 0` or null) can set a frontier step.
 */
export async function recomputeViewFrontier(
  db: D1DatabaseLike,
  arena: Arena,
  hardwareProfile: string,
  suite: string
): Promise<void> {
  const rank = ARENA_RANKING[arena];
  const openEnded = isOpenEndedView(arena, suite);
  const unitScore = openEnded ? false : rank.unitScore;
  const stepMinAbsDelta = openEnded ? OPEN_ENDED_STEP_MIN_ABS_DELTA : rank.stepMinAbsDelta;
  const res = await db
    .prepare(
      `SELECT id, state, verification_tier, role, primary_score, paired_log_ratio_ci_lo, paired_log_ratio_median,
              s_exploratory, s_precision, wall_s_median, cert_violations, frontier_step, created_at
       FROM submissions
       WHERE arena = ? AND hardware_profile = ? AND suite = ?
       ORDER BY created_at ASC, id ASC`
    )
    .bind(arena, hardwareProfile, suite)
    .all<{
      id: string;
      state: string;
      verification_tier: string;
      role: string;
      primary_score: number | null;
      paired_log_ratio_ci_lo: number | null;
      paired_log_ratio_median: number | null;
      s_exploratory: number | null;
      s_precision: number | null;
      wall_s_median: number | null;
      cert_violations: number | null;
      frontier_step: number;
      created_at: string;
    }>();

  const rows = res.results ?? [];

  // Initialize the frontier bar from the strongest officially verified baseline in this view so a contender
  // that loses to an existing baseline never earns a frontier step.
  let bar: number | null = null;
  let satWall: number | null = null;
  for (const r of rows) {
    const validBaseline =
      r.state === "verified" &&
      r.verification_tier === "official" &&
      r.role === "baseline" &&
      r.primary_score !== null &&
      Number.isFinite(Number(r.primary_score)) &&
      (arena !== "optimum" || r.cert_violations === null || Number(r.cert_violations) === 0);
    if (!validBaseline) continue;
    const score = Number(r.primary_score);
    const wall = r.wall_s_median !== null && Number.isFinite(Number(r.wall_s_median)) && Number(r.wall_s_median) > 0
      ? Number(r.wall_s_median)
      : null;
    if (rank.direction === "desc") {
      if (bar === null || score > bar) {
        bar = score;
        satWall = unitScore && score >= 1 - 1e-12 ? wall : null;
      } else if (unitScore && score >= 1 - 1e-12 && wall !== null && (satWall === null || wall < satWall)) {
        satWall = wall;
      }
    } else if (bar === null || score < bar) {
      bar = score;
    }
  }

  const compareBatchBest = (a: (typeof rows)[number], b: (typeof rows)[number]): number => {
    const sa = a.primary_score !== null ? Number(a.primary_score) : Number(a.paired_log_ratio_median ?? 0);
    const sb = b.primary_score !== null ? Number(b.primary_score) : Number(b.paired_log_ratio_median ?? 0);
    if (Math.abs(sa - sb) > 1e-12) return rank.direction === "desc" ? sb - sa : sa - sb;
    if (openEnded) {
      return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
    }
    if (rank.direction === "desc") {
      const pa = a.s_precision !== null && Number.isFinite(Number(a.s_precision)) ? Number(a.s_precision) : -1;
      const pb = b.s_precision !== null && Number.isFinite(Number(b.s_precision)) ? Number(b.s_precision) : -1;
      if (Math.abs(pa - pb) > 1e-12) return pb - pa;
      const ea = a.s_exploratory !== null && Number.isFinite(Number(a.s_exploratory)) ? Number(a.s_exploratory) : -1;
      const eb = b.s_exploratory !== null && Number.isFinite(Number(b.s_exploratory)) ? Number(b.s_exploratory) : -1;
      if (Math.abs(ea - eb) > 1e-12) return eb - ea;
    }
    const wa = a.wall_s_median !== null && Number.isFinite(Number(a.wall_s_median)) && Number(a.wall_s_median) > 0
      ? Number(a.wall_s_median)
      : Number.POSITIVE_INFINITY;
    const wb = b.wall_s_median !== null && Number.isFinite(Number(b.wall_s_median)) && Number(b.wall_s_median) > 0
      ? Number(b.wall_s_median)
      : Number.POSITIVE_INFINITY;
    if (Math.abs(wa - wb) > 1e-12) return wa - wb;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  };

  // Group simultaneous created_at batches (e.g. initial benchmark snapshots) so identical timestamps
  // never synthesize a multi-step chronological trajectory based on alphabetical ID tie-breaks.
  const nextStepById = new Map<string, number>();
  let idx = 0;
  while (idx < rows.length) {
    const batchTs = rows[idx].created_at;
    const batch: typeof rows = [];
    while (idx < rows.length && rows[idx].created_at === batchTs) {
      batch.push(rows[idx]);
      nextStepById.set(rows[idx].id, 0);
      idx += 1;
    }

    const eligible = batch.filter(
      (r) =>
        r.state === "verified" &&
        r.verification_tier === "official" &&
        r.role === "contender" &&
        ((r.primary_score !== null && Number.isFinite(Number(r.primary_score))) ||
          (r.paired_log_ratio_ci_lo !== null && Number.isFinite(Number(r.paired_log_ratio_ci_lo)) && Number(r.paired_log_ratio_ci_lo) > 0)) &&
        (arena !== "optimum" || r.cert_violations === null || Number(r.cert_violations) === 0)
    );
    if (!eligible.length) continue;

    // Filter to contenders that actually qualify against the current (bar, satWall) BEFORE choosing
    // the batch winner, so a higher-precision non-qualifying run never suppresses a qualifying speedup.
    const qualifies = (r: (typeof rows)[number]): boolean => {
      if (r.primary_score === null) {
        return r.paired_log_ratio_ci_lo !== null && Number(r.paired_log_ratio_ci_lo) > 0;
      }
      const score = Number(r.primary_score);
      const wall = r.wall_s_median !== null && Number.isFinite(Number(r.wall_s_median)) && Number(r.wall_s_median) > 0
        ? Number(r.wall_s_median)
        : null;
      if (rank.direction === "desc") {
        if (bar === null) return openEnded ? score > OPEN_ENDED_FAILURE_FLOOR : score > 0;
        if (score >= bar + stepMinAbsDelta - 1e-12) return true;
        if (unitScore && bar < 1 - 1e-12 && score >= 1 - 1e-12) return true;
        if (
          unitScore &&
          bar >= 1 - 1e-12 &&
          score >= 1 - 1e-12 &&
          wall !== null &&
          (satWall === null || wall <= satWall * 0.80 + 1e-12)
        ) {
          return true;
        }
        return false;
      }
      return bar === null || (score <= bar * (1 - rank.stepMinRelImprovement) + 1e-12 && score < bar);
    };

    const qualifying = eligible.filter(qualifies);
    if (!qualifying.length) continue;

    qualifying.sort(compareBatchBest);
    const best = qualifying[0];
    nextStepById.set(best.id, 1);
    if (best.primary_score !== null) {
      const score = Number(best.primary_score);
      const wall = best.wall_s_median !== null && Number.isFinite(Number(best.wall_s_median)) && Number(best.wall_s_median) > 0
        ? Number(best.wall_s_median)
        : null;
      if (rank.direction === "desc") {
        if (bar === null || score > bar) {
          bar = score;
          satWall = unitScore && score >= 1 - 1e-12 ? wall : null;
        } else if (unitScore && bar >= 1 - 1e-12 && score >= 1 - 1e-12 && wall !== null) {
          satWall = wall;
        }
      } else {
        bar = score;
      }
    }
  }

  const stmts: D1PreparedStatement[] = [];
  for (const r of rows) {
    const nextStep = nextStepById.get(r.id) ?? 0;
    if (Number(r.frontier_step) !== nextStep) {
      stmts.push(
        db.prepare("UPDATE submissions SET frontier_step = ? WHERE id = ?").bind(nextStep, r.id)
      );
    }
  }

  if (stmts.length > 0) {
    await runBatch(db, stmts);
  }
}

// ---------------------------------------------------------------------------
// Bounded recursive ancestor lineage (depth <= LIMITS.maxLineageDepth)
// ---------------------------------------------------------------------------

export async function getSubmissionLineage(
  db: D1DatabaseLike,
  submissionId: string,
  maxDepth = LIMITS.maxLineageDepth
): Promise<LineageEntry[]> {
  const res = await db
    .prepare(
      `WITH RECURSIVE anc(id, depth, relation, visited) AS (
         SELECT p.parent, 1, p.relation, ',' || ? || ',' || p.parent || ','
         FROM submission_parents p
         WHERE p.child = ?
         UNION ALL
         SELECT p.parent, a.depth + 1, p.relation, a.visited || p.parent || ','
         FROM anc a
         JOIN submission_parents p ON p.child = a.id
         WHERE a.depth < ? AND instr(a.visited, ',' || p.parent || ',') = 0
       )
       SELECT a.id, MIN(a.depth) AS depth, MIN(a.relation) AS relation,
              s.method, s.method_family, s.arena, s.hardware_profile, s.suite,
              s.state, s.primary_score, s.claimed_primary_score,
              s.delta_summary, s.method_summary, s.author, s.created_at
       FROM anc a
       JOIN submissions s ON s.id = a.id
       GROUP BY a.id
       ORDER BY depth DESC, s.created_at ASC
       LIMIT ?`
    )
    .bind(submissionId, submissionId, maxDepth, maxDepth * 2)
    .all<Record<string, unknown>>();

  return (res.results ?? []).map((r) => ({
    id: String(r.id),
    depth: Number(r.depth),
    relation: String(r.relation),
    method: String(r.method),
    method_family: String(r.method_family),
    arena: r.arena as Arena,
    hardware_profile: r.hardware_profile as SubmissionRow["hardware_profile"],
    suite: String(r.suite),
    state: r.state as SubmissionRow["state"],
    primary_score: toFiniteNumber(r.primary_score),
    claimed_primary_score: toFiniteNumber(r.claimed_primary_score),
    delta_summary: (r.delta_summary as string | null) ?? null,
    method_summary: String(r.method_summary ?? ""),
    author: String(r.author ?? ""),
    created_at: String(r.created_at ?? ""),
  }));
}

// ---------------------------------------------------------------------------
// DuoDiscover noise-filtered exact Kendall's tau (matches apin_eval/yardstick.py)
// ---------------------------------------------------------------------------

export interface FidelityObservation {
  id: string;
  claimed_score: number;
  verified_score: number;
  score_se: number;
}

export interface FidelityReport {
  status: "healthy" | "insufficient_pairs" | "drifted";
  kendall_tau: number | null;
  n_observations: number;
  n_total_pairs: number;
  n_resolved_pairs: number;
  concordant: number;
  discordant: number;
  tied_claimed: number;
  min_resolved_pairs: number;
  drift_threshold: number;
  noise_multiplier: number;
}

export function computeYardstickFidelity(
  observations: FidelityObservation[],
  opts?: {
    minResolvedPairs?: number;
    driftThreshold?: number;
    noiseMultiplier?: number;
  }
): FidelityReport {
  const minResolvedPairs = opts?.minResolvedPairs ?? 3;
  const driftThreshold = opts?.driftThreshold ?? 0.5;
  const noiseMultiplier = opts?.noiseMultiplier ?? 1.0;

  const n = observations.length;
  const nTotalPairs = (n * (n - 1)) / 2;
  let nResolved = 0;
  let concordant = 0;
  let discordant = 0;
  let tiedClaimed = 0;

  for (let i = 0; i < n; i += 1) {
    const a = observations[i];
    for (let j = i + 1; j < n; j += 1) {
      const b = observations[j];
      const trueDiff = a.verified_score - b.verified_score;
      const noiseFloor = noiseMultiplier * Math.hypot(Math.max(0, a.score_se), Math.max(0, b.score_se));
      if (Math.abs(trueDiff) <= noiseFloor || trueDiff === 0) continue;

      nResolved += 1;
      const yardDiff = a.claimed_score - b.claimed_score;
      if (yardDiff === 0) {
        tiedClaimed += 1;
      } else if ((yardDiff > 0 && trueDiff > 0) || (yardDiff < 0 && trueDiff < 0)) {
        concordant += 1;
      } else {
        discordant += 1;
      }
    }
  }

  if (nResolved < minResolvedPairs) {
    return {
      status: "insufficient_pairs",
      kendall_tau: null,
      n_observations: n,
      n_total_pairs: nTotalPairs,
      n_resolved_pairs: nResolved,
      concordant,
      discordant,
      tied_claimed: tiedClaimed,
      min_resolved_pairs: minResolvedPairs,
      drift_threshold: driftThreshold,
      noise_multiplier: noiseMultiplier,
    };
  }

  const tau = (concordant - discordant) / nResolved;
  return {
    status: tau < driftThreshold ? "drifted" : "healthy",
    kendall_tau: Number(tau.toFixed(6)),
    n_observations: n,
    n_total_pairs: nTotalPairs,
    n_resolved_pairs: nResolved,
    concordant,
    discordant,
    tied_claimed: tiedClaimed,
    min_resolved_pairs: minResolvedPairs,
    drift_threshold: driftThreshold,
    noise_multiplier: noiseMultiplier,
  };
}

/**
 * Aggregates per-view DuoDiscover fidelity reports without ever forming cross-view pairs.
 * Only pairs within the same `(arena, hardware_profile, suite)` view are comparable.
 */
export function aggregateFidelityReports(
  reports: FidelityReport[],
  opts?: {
    minResolvedPairs?: number;
    driftThreshold?: number;
    noiseMultiplier?: number;
  }
): FidelityReport {
  const minResolvedPairs = opts?.minResolvedPairs ?? 3;
  const driftThreshold = opts?.driftThreshold ?? 0.5;
  const noiseMultiplier = opts?.noiseMultiplier ?? 1.0;

  let nObs = 0;
  let nTotal = 0;
  let nResolved = 0;
  let concordant = 0;
  let discordant = 0;
  let tiedClaimed = 0;

  for (const r of reports) {
    nObs += r.n_observations;
    nTotal += r.n_total_pairs;
    nResolved += r.n_resolved_pairs;
    concordant += r.concordant;
    discordant += r.discordant;
    tiedClaimed += r.tied_claimed;
  }

  if (nResolved < minResolvedPairs) {
    return {
      status: "insufficient_pairs",
      kendall_tau: null,
      n_observations: nObs,
      n_total_pairs: nTotal,
      n_resolved_pairs: nResolved,
      concordant,
      discordant,
      tied_claimed: tiedClaimed,
      min_resolved_pairs: minResolvedPairs,
      drift_threshold: driftThreshold,
      noise_multiplier: noiseMultiplier,
    };
  }

  const tau = (concordant - discordant) / nResolved;
  return {
    status: tau < driftThreshold ? "drifted" : "healthy",
    kendall_tau: Number(tau.toFixed(6)),
    n_observations: nObs,
    n_total_pairs: nTotal,
    n_resolved_pairs: nResolved,
    concordant,
    discordant,
    tied_claimed: tiedClaimed,
    min_resolved_pairs: minResolvedPairs,
    drift_threshold: driftThreshold,
    noise_multiplier: noiseMultiplier,
  };
}

// ---------------------------------------------------------------------------
// Active claims helpers
// ---------------------------------------------------------------------------

export async function queryActiveClaims(
  db: D1DatabaseLike,
  filters: { arena?: string | null; hardware_profile?: string | null; suite?: string | null } = {},
  limit: number = LIMITS.claimsList
): Promise<ClaimRow[]> {
  const now = nowIso();
  const where = ["status = 'active'", "expires_at > ?"];
  const params: unknown[] = [now];
  if (filters.arena) {
    where.push("arena = ?");
    params.push(filters.arena);
  }
  if (filters.hardware_profile) {
    where.push("hardware_profile = ?");
    params.push(filters.hardware_profile);
  }
  if (filters.suite) {
    where.push("suite = ?");
    params.push(filters.suite);
  }
  const res = await db
    .prepare(`SELECT * FROM claims WHERE ${where.join(" AND ")} ORDER BY created_at DESC LIMIT ?`)
    .bind(...params, limit)
    .all<ClaimRow>();
  return res.results ?? [];
}

export async function countActiveClaims(db: D1DatabaseLike): Promise<number> {
  const row = await db
    .prepare("SELECT COUNT(*) AS n FROM claims WHERE status = 'active' AND expires_at > ?")
    .bind(nowIso())
    .first<{ n: number }>();
  return Number(row?.n ?? 0);
}

// ---------------------------------------------------------------------------
// 3-Tier Community Donor Quorum & Pooling
// ---------------------------------------------------------------------------

export interface QuorumResult {
  status: "skipped" | "pending" | "community" | "disputed" | "disputed_fail";
  attempts: number;
  agreeing: number;
}

function medianOf(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function meanOf(values: number[]): number | null {
  if (values.length === 0) return null;
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

function finiteValues(list: Array<number | null | undefined>): number[] {
  const outNums: number[] = [];
  for (const x of list) {
    const n = toFiniteNumber(x);
    if (n !== null) outNums.push(n);
  }
  return outNums;
}

export function passingAttemptsAgree(a: VerificationAttemptRow, b: VerificationAttemptRow): boolean {
  if (Number(a.passed) !== 1 || Number(b.passed) !== 1) return false;

  const aMed = toFiniteNumber(a.paired_log_ratio_median);
  const bMed = toFiniteNumber(b.paired_log_ratio_median);
  if (aMed !== null && bMed !== null) {
    const aLo = toFiniteNumber(a.paired_log_ratio_ci_lo);
    const aHi = toFiniteNumber(a.paired_log_ratio_ci_hi);
    const bLo = toFiniteNumber(b.paired_log_ratio_ci_lo);
    const bHi = toFiniteNumber(b.paired_log_ratio_ci_hi);
    if (aLo !== null && aHi !== null && bLo !== null && bHi !== null) {
      const overlap = Math.max(aLo, bLo) <= Math.min(aHi, bHi) + 1e-12;
      const halfWidthSum = 0.5 * ((aHi - aLo) + (bHi - bLo));
      const tol = Math.max(0.10, halfWidthSum);
      return overlap && Math.abs(aMed - bMed) <= tol + 1e-12;
    }
    return Math.abs(aMed - bMed) <= 0.10 + 1e-12;
  }

  const aPrimary = toFiniteNumber(a.primary_score);
  const bPrimary = toFiniteNumber(b.primary_score);
  if (aPrimary !== null && bPrimary !== null) {
    const denom = Math.max(Math.abs(aPrimary), Math.abs(bPrimary), 1e-9);
    return Math.abs(aPrimary - bPrimary) / denom <= 0.10 + 1e-12;
  }

  if ((aMed !== null) !== (bMed !== null)) return false;
  return true;
}

function findAgreeingPassingCluster(attempts: VerificationAttemptRow[]): VerificationAttemptRow[] {
  const passing = attempts.filter((a) => Number(a.passed) === 1);
  if (passing.length < 2) return [];

  // Prefer the largest pairwise-agreeing clique (typically size 2 or 3).
  if (passing.length >= 3) {
    for (let i = 0; i < passing.length; i += 1) {
      for (let j = i + 1; j < passing.length; j += 1) {
        if (!passingAttemptsAgree(passing[i], passing[j])) continue;
        const clique = [passing[i], passing[j]];
        for (let k = j + 1; k < passing.length; k += 1) {
          if (clique.every((m) => passingAttemptsAgree(m, passing[k]))) {
            clique.push(passing[k]);
          }
        }
        if (clique.length >= 3) return clique;
      }
    }
  }

  for (let i = 0; i < passing.length; i += 1) {
    for (let j = i + 1; j < passing.length; j += 1) {
      if (passingAttemptsAgree(passing[i], passing[j])) {
        return [passing[i], passing[j]];
      }
    }
  }
  return [];
}

/**
 * Recomputes the community verification quorum for one non-official submission from all
 * unflagged contributor `challenger` rows in `verification_attempts`.
 *
 * Used both on forward verdict arrival (1st donor, 2nd donor, 3rd tie-breaker) and on
 * rollback (canary trap key revocation or admin handle purge). Never sets `frontier_step = 1`
 * or `verification_tier = 'official'`.
 */
export async function recomputeCommunityQuorum(
  db: D1DatabaseLike,
  submissionId: string,
  now: string,
  latestMeta?: {
    failureMode?: string | null;
    evalDigest?: string | null;
    metricsJson?: string | null;
    timingMode?: string | null;
  }
): Promise<QuorumResult> {
  const existing = await getSubmissionRow(db, submissionId);
  if (
    !existing ||
    existing.verification_tier === "official" ||
    existing.state === "verified" ||
    existing.state === "retracted"
  ) {
    return { status: "skipped", attempts: 0, agreeing: 0 };
  }

  const res = await db
    .prepare(
      `SELECT * FROM verification_attempts
       WHERE submission_id = ? AND verifier_role = 'contributor' AND kind = 'challenger' AND flagged = 0
       ORDER BY created_at ASC, id ASC`
    )
    .bind(submissionId)
    .all<VerificationAttemptRow>();
  const attempts = res.results ?? [];
  const n = attempts.length;

  const activeLeasesRow = await db
    .prepare(
      `SELECT COUNT(*) AS cnt FROM verify_leases
       WHERE submission_id = ? AND verifier_role = 'contributor' AND kind = 'challenger'
         AND status = 'active' AND expires_at > ?`
    )
    .bind(submissionId, now)
    .first<{ cnt: number }>();
  const activeCount = Number(activeLeasesRow?.cnt ?? 0);

  if (n < 2) {
    const queueStatus = activeCount + n >= 2 ? "leased" : "queued";
    await runBatch(db, [
      db
        .prepare(
          `UPDATE submissions
           SET verification_tier = 'claimed', community_verified_at = NULL,
               state = 'claimed', state_reason = NULL, state_reason_source = NULL,
               state_by = NULL, state_at = NULL, failure_mode = NULL,
               incumbent_id = NULL, incumbent_sha256 = NULL,
               paired_log_ratio_median = NULL, paired_log_ratio_ci_lo = NULL, paired_log_ratio_ci_hi = NULL,
               paired_vs_nutpie_median = NULL, paired_vs_nutpie_ci_lo = NULL, paired_vs_nutpie_ci_hi = NULL,
               bias_ess_per_1k_evals = NULL, primary_score = NULL,
               frontier_step = 0, updated_at = ?
           WHERE id = ? AND verification_tier <> 'official' AND state NOT IN ('verified', 'retracted')`
        )
        .bind(now, submissionId),
      db
        .prepare(
          `INSERT INTO verify_queue (submission_id, arena, hardware_profile, suite, status, reason, attempts, created_at, updated_at)
           SELECT id, arena, hardware_profile, suite, ?, 'quorum_pending', ?, ?, ?
           FROM submissions
           WHERE id = ? AND (source_sha IS NOT NULL OR artifact_ref IS NOT NULL) AND decision <> 'exploratory'
           ON CONFLICT(submission_id) DO UPDATE SET
             status = excluded.status,
             result = NULL,
             verifier = NULL,
             updated_at = excluded.updated_at`
        )
        .bind(queueStatus, n, now, now, submissionId),
    ]);
    return { status: "pending", attempts: n, agreeing: 0 };
  }

  const cluster = findAgreeingPassingCluster(attempts);
  if (cluster.length >= 2) {
    const pairedMed = medianOf(finiteValues(cluster.map((a) => a.paired_log_ratio_median)));
    const pairedLoRaw = meanOf(finiteValues(cluster.map((a) => a.paired_log_ratio_ci_lo)));
    const pairedHiRaw = meanOf(finiteValues(cluster.map((a) => a.paired_log_ratio_ci_hi)));
    const pairedLo = pairedMed !== null && pairedLoRaw !== null ? Math.min(pairedLoRaw, pairedMed) : pairedLoRaw;
    const pairedHi = pairedMed !== null && pairedHiRaw !== null ? Math.max(pairedHiRaw, pairedMed) : pairedHiRaw;

    const nutMed = medianOf(finiteValues(cluster.map((a) => a.paired_vs_nutpie_median)));
    const nutLoRaw = meanOf(finiteValues(cluster.map((a) => a.paired_vs_nutpie_ci_lo)));
    const nutHiRaw = meanOf(finiteValues(cluster.map((a) => a.paired_vs_nutpie_ci_hi)));
    const nutLo = nutMed !== null && nutLoRaw !== null ? Math.min(nutLoRaw, nutMed) : nutLoRaw;
    const nutHi = nutMed !== null && nutHiRaw !== null ? Math.max(nutHiRaw, nutMed) : nutHiRaw;

    const biasEss = medianOf(finiteValues(cluster.map((a) => a.bias_ess_per_1k_evals)));
    const primaryScore = medianOf(finiteValues(cluster.map((a) => a.primary_score)));
    const incId = cluster.find((a) => a.incumbent_id)?.incumbent_id ?? existing.claimed_incumbent_id ?? null;
    const incSha = cluster.find((a) => a.incumbent_sha256)?.incumbent_sha256 ?? existing.claimed_incumbent_sha256 ?? null;
    const evalDigest = latestMeta?.evalDigest ?? cluster[cluster.length - 1].eval_digest ?? existing.eval_digest ?? null;
    const mergedMetricsJson = latestMeta?.metricsJson ?? existing.metrics_json;
    const quorumNicheScoresJson = verifiedNicheScoresJson(existing, mergedMetricsJson);
    const lastVerifier = cluster[cluster.length - 1].verifier;
    const reason = `community quorum (${cluster.length}/${n} independent donors)`;

    await runBatch(db, [
      db
        .prepare(
          `UPDATE submissions
           SET verification_tier = 'community',
               community_verified_at = COALESCE(community_verified_at, ?),
               state = 'claimed',
               state_reason = ?, state_reason_source = 'verifier', state_by = ?, state_at = ?,
               failure_mode = NULL,
               incumbent_id = ?, incumbent_sha256 = ?,
               paired_log_ratio_median = ?, paired_log_ratio_ci_lo = ?, paired_log_ratio_ci_hi = ?,
               paired_vs_nutpie_median = ?, paired_vs_nutpie_ci_lo = ?, paired_vs_nutpie_ci_hi = ?,
               bias_ess_per_1k_evals = ?, primary_score = ?,
               eval_digest = ?, metrics_json = COALESCE(?, metrics_json), niche_scores_json = ?,
               timing_mode = COALESCE(?, timing_mode),
               frontier_step = 0, updated_at = ?
           WHERE id = ? AND verification_tier <> 'official' AND state NOT IN ('verified', 'retracted')`
        )
        .bind(
          now,
          reason,
          lastVerifier,
          now,
          incId,
          incSha,
          pairedMed,
          pairedLo,
          pairedHi,
          nutMed,
          nutLo,
          nutHi,
          biasEss,
          primaryScore,
          evalDigest,
          latestMeta?.metricsJson ?? null,
          quorumNicheScoresJson,
          latestMeta?.timingMode ?? null,
          now,
          submissionId
        ),
      // Revoke remaining open contributor leases now that community quorum is reached.
      db
        .prepare(
          `UPDATE verify_leases
           SET status = 'revoked'
           WHERE submission_id = ? AND verifier_role = 'contributor' AND status = 'active'`
        )
        .bind(submissionId),
      // Keep verify_queue open ('queued') so an official admin (--crown-only) can claim it.
      db
        .prepare(
          `UPDATE verify_queue
           SET status = 'queued', result = 'community_pass', verifier = ?,
               lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE submission_id = ? AND status <> 'done'`
        )
        .bind(lastVerifier, now, submissionId),
    ]);
    return { status: "community", attempts: n, agreeing: cluster.length };
  }

  const failCount = attempts.filter((a) => Number(a.passed) === 0).length;
  const lastVerifier = attempts[attempts.length - 1].verifier;
  if (failCount >= 2) {
    const reason = `community quorum fail (${failCount}/${n} independent donors)`;
    await runBatch(db, [
      db
        .prepare(
          `UPDATE submissions
           SET verification_tier = 'claimed', community_verified_at = NULL,
               state = 'disputed', state_reason = ?, state_reason_source = 'verifier',
               state_by = ?, state_at = ?, failure_mode = ?,
               incumbent_id = NULL, incumbent_sha256 = NULL,
               paired_log_ratio_median = NULL, paired_log_ratio_ci_lo = NULL, paired_log_ratio_ci_hi = NULL,
               paired_vs_nutpie_median = NULL, paired_vs_nutpie_ci_lo = NULL, paired_vs_nutpie_ci_hi = NULL,
               bias_ess_per_1k_evals = NULL, primary_score = NULL,
               frontier_step = 0, updated_at = ?
           WHERE id = ? AND verification_tier <> 'official' AND state NOT IN ('verified', 'retracted')`
        )
        .bind(reason, lastVerifier, now, latestMeta?.failureMode ?? "disputed", now, submissionId),
      db
        .prepare(
          `UPDATE verify_leases
           SET status = 'revoked'
           WHERE submission_id = ? AND verifier_role = 'contributor' AND status = 'active'`
        )
        .bind(submissionId),
      db
        .prepare(
          `UPDATE verify_queue
           SET status = 'done', result = 'fail', verifier = ?,
               lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE submission_id = ?`
        )
        .bind(lastVerifier, now, submissionId),
    ]);
    return { status: "disputed_fail", attempts: n, agreeing: 0 };
  }

  // Disagreement between donors (e.g. 1 pass vs 1 fail, or disjoint CIs):
  // mark disputed so a 3rd tie-breaking donor can lease it (when n < 3).
  const queueStatus = n >= 3 ? "done" : activeCount + n >= 3 ? "leased" : "queued";
  const reason =
    n >= 3
      ? `donor disagreement unresolved after ${n} attempts`
      : `donor disagreement (${n} attempts); awaiting tie-breaker`;
  await runBatch(db, [
    db
      .prepare(
        `UPDATE submissions
         SET verification_tier = 'claimed', community_verified_at = NULL,
             state = 'disputed', state_reason = ?, state_reason_source = 'verifier',
             state_by = ?, state_at = ?, failure_mode = 'disputed',
             incumbent_id = NULL, incumbent_sha256 = NULL,
             paired_log_ratio_median = NULL, paired_log_ratio_ci_lo = NULL, paired_log_ratio_ci_hi = NULL,
             paired_vs_nutpie_median = NULL, paired_vs_nutpie_ci_lo = NULL, paired_vs_nutpie_ci_hi = NULL,
             bias_ess_per_1k_evals = NULL, primary_score = NULL,
             frontier_step = 0, updated_at = ?
         WHERE id = ? AND verification_tier <> 'official' AND state NOT IN ('verified', 'retracted')`
      )
      .bind(reason, lastVerifier, now, now, submissionId),
    db
      .prepare(
        `UPDATE verify_queue
         SET status = ?, result = 'disputed', verifier = ?, updated_at = ?
         WHERE submission_id = ?`
      )
      .bind(queueStatus, lastVerifier, now, submissionId),
  ]);
  return { status: "disputed", attempts: n, agreeing: 0 };
}
