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
} from "./types.ts";
import {
  ARENA_RANKING,
  ARENAS,
  type Arena,
  FAILURE_MODES,
  ID_RULE,
  isOpenEndedView,
  LIMITS,
  OPEN_ENDED_FAILURE_FLOOR,
  OPEN_ENDED_STEP_MIN_ABS_DELTA,
  PARENT_RELATIONS,
  SIMPLE_ID_RE,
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
    run_id: row.run_id ?? null,

    has_source: Boolean(row.source_sha),
    source_sha: row.source_sha ?? null,
    artifact_ref: row.artifact_ref ?? null,
    code_sha: row.code_sha ?? null,

    claimed_primary_score: toFiniteNumber(row.claimed_primary_score),
    claimed_wall_s: toFiniteNumber(row.claimed_wall_s),
    claimed_metrics: parseJsonSafe<Record<string, unknown> | null>(row.claimed_metrics_json, null),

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
    metrics: parseJsonSafe<Record<string, unknown> | null>(row.metrics_json, null),
    eval_digest: row.eval_digest ?? null,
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
      if (typeof item === "string") {
        const p = item.trim();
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

/**
 * Validates verifier-owned score fields strictly against the arena's mathematical invariants.
 * When `requirePassing` is true, primary_score (and s_standard on runged arenas) is required.
 */
export function validateVerifiedScores(
  arena: Arena,
  args: Args,
  requirePassing: boolean,
  suite?: string
): { ok: true; fields: VerifiedScoreFields } | { ok: false; outcome: Outcome } {
  const rank = ARENA_RANKING[arena];
  const openEnded = Boolean(suite && isOpenEndedView(arena, suite));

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
    if (requirePassing && primaryScore === null) {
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
    if (requirePassing && sStd.value === null) {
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
    if (requirePassing && primaryScore === null) {
      return { ok: false, outcome: out(400, { error: "missing_primary_score", detail: "primary_score (overall TPR) is required" }) };
    }
    if (primaryScore !== null && (primaryScore < 0 || primaryScore > 1)) {
      return { ok: false, outcome: out(400, { error: "invalid_score_range", field: "primary_score", range: [0, 1] }) };
    }
  } else if (arena === "amortized" || arena === "sbi") {
    if (requirePassing && primaryScore === null) {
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
      `SELECT id, state, role, primary_score, s_exploratory, s_precision, wall_s_median, cert_violations, frontier_step, created_at
       FROM submissions
       WHERE arena = ? AND hardware_profile = ? AND suite = ?
       ORDER BY created_at ASC, id ASC`
    )
    .bind(arena, hardwareProfile, suite)
    .all<{
      id: string;
      state: string;
      role: string;
      primary_score: number | null;
      s_exploratory: number | null;
      s_precision: number | null;
      wall_s_median: number | null;
      cert_violations: number | null;
      frontier_step: number;
      created_at: string;
    }>();

  const rows = res.results ?? [];

  // Initialize the frontier bar from the strongest verified baseline in this view so a contender
  // that loses to an existing baseline never earns a frontier step.
  let bar: number | null = null;
  let satWall: number | null = null;
  for (const r of rows) {
    const validBaseline =
      r.state === "verified" &&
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
    const sa = Number(a.primary_score);
    const sb = Number(b.primary_score);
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
        r.role === "contender" &&
        r.primary_score !== null &&
        Number.isFinite(Number(r.primary_score)) &&
        (arena !== "optimum" || r.cert_violations === null || Number(r.cert_violations) === 0)
    );
    if (!eligible.length) continue;

    // Filter to contenders that actually qualify against the current (bar, satWall) BEFORE choosing
    // the batch winner, so a higher-precision non-qualifying run never suppresses a qualifying speedup.
    const qualifies = (r: (typeof rows)[number]): boolean => {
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
    const score = Number(best.primary_score);
    const wall = best.wall_s_median !== null && Number.isFinite(Number(best.wall_s_median)) && Number(best.wall_s_median) > 0
      ? Number(best.wall_s_median)
      : null;

    nextStepById.set(best.id, 1);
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
