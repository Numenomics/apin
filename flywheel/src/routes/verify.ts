// Independent v3 verification queue: listing, atomic subject-bound leases, and verdict posting.

import type { AuthPrincipal, Op, Outcome, QueueRow, SubmissionRow } from "../types.ts";
import {
  ARENAS,
  HARDWARE_PROFILES,
  LIMITS,
  RESULT_WRITABLE_STATES,
  V3_RELEASE_ID,
} from "../config.ts";
import {
  clampLimit,
  nowIso,
  out,
  parseJsonSafe,
  placeholders,
  randomToken,
  sha256Hex,
  toNullableString,
} from "../utils.ts";
import {
  ARENA_SET,
  deserializeSubmission,
  getSubmissionRow,
  recomputeViewFrontier,
  runBatch,
  validateGpuT4Verification,
  validateVerifiedScores,
} from "../db.ts";

const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);

export function publicQueueFields(row: QueueRow) {
  const now = nowIso();
  return {
    submission_id: row.submission_id,
    arena: row.arena,
    hardware_profile: row.hardware_profile,
    suite: row.suite,
    status: row.status,
    available: row.status === "queued" || (row.status === "leased" && (row.lease_expires_at ?? "") <= now),
    reason: row.reason ?? null,
    attempts: Number(row.attempts ?? 0),
    leased_by: row.leased_by ?? null,
    lease_expires_at: row.lease_expires_at ?? null,
    result: row.result ?? null,
    result_metrics: parseJsonSafe<Record<string, unknown> | null>(row.result_json, null),
    verifier: row.verifier ?? null,
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

function verifierTierRefusal(principal: AuthPrincipal): Outcome | null {
  return principal.role === "provisional"
    ? out(403, {
        error: "forbidden_tier",
        detail: "verification requires a contributor token (invite code or maintainer promotion)",
      })
    : null;
}

/**
 * GET /api/verify/queue
 * Lists submissions awaiting independent verification, prioritized by claimed score (best first).
 */
export const opVerifyQueue: Op = async ({ env }, args) => {
  const status = toNullableString(args.status) ?? "open";
  const statuses =
    status === "open"
      ? ["queued", "leased"]
      : status === "all"
        ? ["queued", "leased", "done"]
        : [status];
  if (!statuses.every((s) => ["queued", "leased", "done"].includes(s))) {
    return out(400, { error: "invalid_status", allowed: ["open", "queued", "leased", "done", "all"] });
  }

  const arena = toNullableString(args.arena);
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profile = toNullableString(args.profile ?? args.hardware_profile);
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(args.suite);
  const limit = clampLimit(args.limit, LIMITS.queueLimitDefault, LIMITS.queueLimitMax);

  const where = [
    `q.status IN (${placeholders(statuses.length)})`,
    "s.state NOT IN ('verified', 'retracted')",
    "s.decision <> 'exploratory'",
  ];
  const params: unknown[] = [...statuses];
  if (arena) {
    where.push("s.arena = ?");
    params.push(arena);
  }
  if (profile) {
    where.push("s.hardware_profile = ?");
    params.push(profile);
  }
  if (suite) {
    where.push("s.suite = ?");
    params.push(suite);
  }

  const res = await env.DB
    .prepare(
      `SELECT q.*, s.*, q.created_at AS q_created_at, q.updated_at AS q_updated_at
       FROM verify_queue q
       JOIN submissions s ON s.id = q.submission_id
       WHERE ${where.join(" AND ")}
       ORDER BY (s.claimed_primary_score IS NULL) ASC,
                CASE WHEN s.arena IN ('amortized', 'sbi') THEN s.claimed_primary_score ELSE -s.claimed_primary_score END ASC,
                q.created_at ASC
       LIMIT ?`
    )
    .bind(...params, limit)
    .all<SubmissionRow & QueueRow & { q_created_at: string; q_updated_at: string }>();

  const items = (res.results ?? []).map((r) => ({
    ...publicQueueFields({ ...r, created_at: r.q_created_at, updated_at: r.q_updated_at }),
    submission: deserializeSubmission(r),
  }));
  return out(200, { items, count: items.length });
};

const ALLOWED_CLAIM_FIELDS = new Set([
  "arena",
  "profile",
  "hardware_profile",
  "suite",
  "submission_id",
  "id",
  "ttl_minutes",
]);

/**
 * POST /api/verify/claim
 * Atomically leases the next available submission (never your own unless admin), bound to its
 * current `(source_sha, artifact_ref)` so the author cannot swap code mid-verification.
 */
export const opVerifyClaim: Op = async ({ env, principal }, args) => {
  const db = env.DB;
  const p = principal as AuthPrincipal;
  const refused = verifierTierRefusal(p);
  if (refused) return refused;

  const unsupportedFields = Object.keys(args).filter((k) => !ALLOWED_CLAIM_FIELDS.has(k));
  if (unsupportedFields.length > 0) {
    return out(400, {
      error: "invalid_claim_request",
      unsupported_fields: unsupportedFields.sort(),
      allowed_fields: [...ALLOWED_CLAIM_FIELDS],
    });
  }

  for (const field of ["arena", "profile", "hardware_profile", "suite", "submission_id", "id"] as const) {
    if (field in args) {
      const val = args[field];
      if (typeof val !== "string" || val.trim().length === 0) {
        return out(400, { error: "invalid_claim_request", field });
      }
    }
  }

  const arena = toNullableString(args.arena);
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profile = toNullableString(args.profile ?? args.hardware_profile);
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(args.suite);
  const submissionId = toNullableString(args.submission_id ?? args.id);

  let ttlRaw: number;
  if (!("ttl_minutes" in args) || args.ttl_minutes === undefined) {
    ttlRaw = LIMITS.leaseMinutesDefault;
  } else if (typeof args.ttl_minutes !== "number" || !Number.isFinite(args.ttl_minutes) || args.ttl_minutes <= 0) {
    return out(400, { error: "invalid_ttl_minutes" });
  } else {
    ttlRaw = args.ttl_minutes;
  }
  const ttl = Math.min(ttlRaw, LIMITS.leaseMinutesMax);

  const nowMs = Date.now();
  const now = new Date(nowMs).toISOString();
  const expires = new Date(nowMs + ttl * 60_000).toISOString();
  const leaseToken = randomToken("vlease_", 24);
  const leaseHash = await sha256Hex(leaseToken);

  const pick: string[] = [
    "(q.status = 'queued' OR (q.status = 'leased' AND q.lease_expires_at <= ?))",
    "s.state NOT IN ('verified', 'retracted')",
    "s.decision <> 'exploratory'",
    "(s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)",
  ];
  const pickParams: unknown[] = [now];
  if (p.role !== "admin") {
    pick.push("lower(s.author) <> lower(?)");
    pickParams.push(p.handle);
  }
  if (arena) {
    pick.push("s.arena = ?");
    pickParams.push(arena);
  }
  if (profile) {
    pick.push("s.hardware_profile = ?");
    pickParams.push(profile);
  }
  if (suite) {
    pick.push("s.suite = ?");
    pickParams.push(suite);
  }
  if (submissionId) {
    pick.push("q.submission_id = ?");
    pickParams.push(submissionId);
  }

  const leased = await db
    .prepare(
      `UPDATE verify_queue
       SET status = 'leased',
           lease_token_hash = ?,
           leased_by = ?,
           lease_expires_at = ?,
           attempts = attempts + 1,
           updated_at = ?,
           arena = (SELECT s.arena FROM submissions s WHERE s.id = verify_queue.submission_id),
           hardware_profile = (SELECT s.hardware_profile FROM submissions s WHERE s.id = verify_queue.submission_id),
           suite = (SELECT s.suite FROM submissions s WHERE s.id = verify_queue.submission_id),
           lease_arena = (SELECT s.arena FROM submissions s WHERE s.id = verify_queue.submission_id),
           lease_hardware_profile = (SELECT s.hardware_profile FROM submissions s WHERE s.id = verify_queue.submission_id),
           lease_suite = (SELECT s.suite FROM submissions s WHERE s.id = verify_queue.submission_id),
           lease_source_sha = (SELECT s.source_sha FROM submissions s WHERE s.id = verify_queue.submission_id),
           lease_artifact_ref = (SELECT s.artifact_ref FROM submissions s WHERE s.id = verify_queue.submission_id)
       WHERE submission_id = (
         SELECT q.submission_id
         FROM verify_queue q
         JOIN submissions s ON s.id = q.submission_id
         WHERE ${pick.join(" AND ")}
         ORDER BY (s.claimed_primary_score IS NULL) ASC,
                  CASE WHEN s.arena IN ('amortized', 'sbi') THEN s.claimed_primary_score ELSE -s.claimed_primary_score END ASC,
                  q.created_at ASC
         LIMIT 1
       )
       AND (status = 'queued' OR (status = 'leased' AND lease_expires_at <= ?))
       RETURNING submission_id, lease_arena, lease_hardware_profile, lease_suite, lease_expires_at, attempts, lease_source_sha, lease_artifact_ref`
    )
    .bind(leaseHash, p.handle, expires, now, ...pickParams, now)
    .first<{
      submission_id: string;
      lease_arena: string;
      lease_hardware_profile: string;
      lease_suite: string;
      lease_expires_at: string;
      attempts: number;
      lease_source_sha: string | null;
      lease_artifact_ref: string | null;
    }>();

  if (!leased) {
    if (submissionId) {
      const item = await db
        .prepare("SELECT * FROM verify_queue WHERE submission_id = ?")
        .bind(submissionId)
        .first<QueueRow>();
      if (!item) return out(404, { error: "not_queued", submission_id: submissionId });
      const sub = await getSubmissionRow(db, submissionId);
      if (sub && p.role !== "admin" && sub.author.toLowerCase() === p.handle.toLowerCase()) {
        return out(403, { error: "forbidden_self_verification" });
      }
      if (sub && (sub.state === "verified" || sub.state === "retracted")) {
        return out(409, { error: "state_locked", state: sub.state });
      }
      return out(409, { error: "not_available", status: item.status, lease_expires_at: item.lease_expires_at });
    }
    return out(404, { error: "queue_empty", arena, hardware_profile: profile, suite });
  }

  const row = await getSubmissionRow(db, leased.submission_id);
  return out(200, {
    ok: true,
    lease: {
      submission_id: leased.submission_id,
      arena: leased.lease_arena,
      hardware_profile: leased.lease_hardware_profile,
      suite: leased.lease_suite,
      release_id: V3_RELEASE_ID,
      lease_token: leaseToken,
      lease_expires_at: leased.lease_expires_at,
      attempts: Number(leased.attempts),
      source_sha256: leased.lease_source_sha ?? null,
      artifact_ref: leased.lease_artifact_ref ?? null,
    },
    submission: row ? deserializeSubmission(row) : null,
  });
};

/**
 * POST /api/verify/:id/result
 * Posts an independent verification verdict (`passed: true | false`) guarded by lease token,
 * lease expiry, subject immutability (`source_sha`, `artifact_ref`), and non-verified state.
 * Never overwrites an already-verified or retracted submission!
 */
export const opVerifyResult: Op = async ({ env, principal }, args) => {
  const db = env.DB;
  const p = principal as AuthPrincipal;
  const refused = verifierTierRefusal(p);
  if (refused) return refused;

  const submissionId = toNullableString(args.id ?? args.submission_id);
  const leaseToken = toNullableString(args.lease_token);
  if (!submissionId || !leaseToken || typeof args.passed !== "boolean") {
    return out(400, {
      error: "missing_required_fields",
      required: ["id", "lease_token", "passed (boolean)"],
    });
  }

  const note = toNullableString(args.note);
  if (note && note.length > LIMITS.reasonChars) {
    return out(400, { error: "field_too_long", field: "note", max: LIMITS.reasonChars });
  }

  const sourceClaim = toNullableString(args.source_sha256)?.toLowerCase() ?? null;
  if (sourceClaim !== null && !/^[0-9a-f]{64}$/.test(sourceClaim)) {
    return out(400, { error: "invalid_source_sha256", detail: "source_sha256 must be 64 hex digits" });
  }

  const existing = await getSubmissionRow(db, submissionId);
  if (!existing) return out(404, { error: "not_found", id: submissionId });

  if (p.role !== "admin" && existing.author.toLowerCase() === p.handle.toLowerCase()) {
    return out(403, { error: "forbidden_self_verification" });
  }
  if (existing.state === "verified" || existing.state === "retracted") {
    return out(409, {
      error: "state_locked",
      state: existing.state,
      detail: "verified or retracted submissions cannot be overwritten by a verifier result",
    });
  }

  const passed = args.passed === true;
  const scoreCheck = validateVerifiedScores(existing.arena, args, passed, existing.suite);
  if (!scoreCheck.ok) return scoreCheck.outcome;
  const vf = scoreCheck.fields;

  // Enforce verifier-confirmed cold timing & FP64 diff parity on the CURRENT verdict (never reusing stale metrics!)
  const currentVerdictMetrics = vf.metrics_provided ? vf.metrics_json : null;
  const effectiveMetrics = vf.metrics_provided ? vf.metrics_json : existing.metrics_json;
  let verifiedTimingMode = existing.timing_mode;
  if (passed) {
    const gpuCheck = validateGpuT4Verification(existing.hardware_profile, args, currentVerdictMetrics);
    if (!gpuCheck.ok) return gpuCheck.outcome;
    if (gpuCheck.timing_mode) verifiedTimingMode = gpuCheck.timing_mode;
  }

  const now = nowIso();
  const leaseHash = await sha256Hex(leaseToken);
  const holderClause = p.role === "admin" ? "" : " AND lower(leased_by) = lower(?)";
  const holderParams = p.role === "admin" ? [] : [p.handle];

  const leaseOk = `submission_id = ? AND status = 'leased' AND lease_token_hash = ? AND lease_expires_at > ?${holderClause}
    AND EXISTS (
      SELECT 1 FROM submissions s
      WHERE s.id = verify_queue.submission_id
        AND s.arena IS verify_queue.lease_arena
        AND s.hardware_profile IS verify_queue.lease_hardware_profile
        AND s.suite IS verify_queue.lease_suite
        AND s.arena = ?
        AND s.hardware_profile = ?
        AND s.suite = ?
        AND s.source_sha IS verify_queue.lease_source_sha
        AND s.artifact_ref IS verify_queue.lease_artifact_ref
        AND (? IS NULL OR s.source_sha IS ?)
    )`;
  const leaseParams = [
    submissionId,
    leaseHash,
    now,
    ...holderParams,
    existing.arena,
    existing.hardware_profile,
    existing.suite,
    sourceClaim,
    sourceClaim,
  ];

  const newState = passed ? "verified" : "disputed";
  const failureMode = passed ? null : (vf.failure_mode ?? "disputed");
  const reason = `independent verification by ${p.handle}: ${passed ? "pass" : "fail"}${note ? ` (${note})` : ""}`.slice(
    0,
    LIMITS.reasonChars
  );

  const [, done] = await runBatch(db, [
    db
      .prepare(
        `UPDATE submissions
         SET state = ?, state_reason = ?, state_reason_source = 'verifier', state_by = ?, state_at = ?,
             verified_by = ?, verified_at = ?,
             primary_score = ?, s_exploratory = ?, s_standard = ?, s_precision = ?,
             score_se = ?, n_replicates = ?, wall_s_median = ?, evals_median = ?,
             t_train_s = ?, t_infer_s = ?, tpr_seen = ?, tpr_held_out = ?, fpr_ucb_95 = ?,
             cert_violations = ?, metrics_json = ?, eval_digest = ?, failure_mode = ?,
             timing_mode = ?, updated_at = ?
         WHERE id = ?
           AND state IN (${placeholders(RESULT_WRITABLE_STATES.length)})
           AND EXISTS (SELECT 1 FROM verify_queue WHERE ${leaseOk})`
      )
      .bind(
        newState,
        reason,
        p.handle,
        now,
        passed ? p.handle : null,
        passed ? now : null,
        passed ? vf.primary_score : null,
        vf.s_exploratory,
        vf.s_standard,
        vf.s_precision,
        vf.score_se,
        vf.n_replicates,
        vf.wall_s_median,
        vf.evals_median,
        vf.t_train_s,
        vf.t_infer_s,
        vf.tpr_seen,
        vf.tpr_held_out,
        vf.fpr_ucb_95,
        vf.cert_violations,
        effectiveMetrics,
        vf.eval_digest,
        failureMode,
        verifiedTimingMode,
        now,
        submissionId,
        ...RESULT_WRITABLE_STATES,
        ...leaseParams
      ),
    db
      .prepare(
        `UPDATE verify_queue
         SET status = 'done', result = ?, result_json = ?, verifier = ?,
             lease_token_hash = NULL, updated_at = ?
         WHERE ${leaseOk}
           AND EXISTS (
             SELECT 1 FROM submissions w
             WHERE w.id = verify_queue.submission_id
               AND w.state = ? AND w.state_by = ? AND w.state_at = ?
           )
         RETURNING submission_id`
      )
      .bind(
        passed ? "pass" : "fail",
        vf.metrics_json,
        p.handle,
        now,
        ...leaseParams,
        newState,
        p.handle,
        now
      ),
  ]);

  if ((done?.results ?? []).length === 0) {
    const item = await db
      .prepare("SELECT * FROM verify_queue WHERE submission_id = ?")
      .bind(submissionId)
      .first<QueueRow>();
    if (!item) return out(404, { error: "not_queued", submission_id: submissionId });
    if (item.status !== "leased") return out(409, { error: "not_leased", status: item.status });
    if ((item.lease_expires_at ?? "") <= now) {
      return out(409, { error: "lease_expired", lease_expires_at: item.lease_expires_at });
    }
    const curr = await getSubmissionRow(db, submissionId);
    if (
      curr &&
      (curr.source_sha !== item.lease_source_sha ||
        curr.artifact_ref !== item.lease_artifact_ref ||
        (sourceClaim !== null && curr.source_sha !== sourceClaim))
    ) {
      return out(409, { error: "subject_changed", detail: "submission artifact changed after lease" });
    }
    if (curr && !(RESULT_WRITABLE_STATES as readonly string[]).includes(curr.state)) {
      return out(409, { error: "state_locked", state: curr.state });
    }
    return out(409, { error: "stale_lease", detail: "lease token does not match the current lease" });
  }

  await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
  const updated = await getSubmissionRow(db, submissionId);
  return out(200, {
    ok: true,
    submission_id: submissionId,
    result: passed ? "pass" : "fail",
    submission: deserializeSubmission(updated as SubmissionRow),
  });
};
