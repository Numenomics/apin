// Independent v3 verification queue: listing, atomic subject-bound leases, and verdict posting.
//
// Three verification modes share one lease/result contract (identical lease payload shape):
//  - legacy (default, no `tier`/`backend`/`crown_only`): single-pass contributor verdict promotes a
//    passing submission straight to verified/official. This preserves the pre-3-tier route contract
//    asserted by tests/core.test.mjs and tests/verify_and_insights.test.mjs (1 contributor pass ->
//    state='verified', frontier recompute). Every legacy result is still ledgered in
//    verification_attempts.
//  - community (`tier: 'community'` or `backend: 'donate'` from a contributor): concurrent challenger
//    leases for up to 2 (3rd tie-breaker when disputed) distinct donors; 2 agreeing unflagged donors
//    promote verification_tier='community' with pooled paired stats and frontier_step left 0.
//    A secret 10% HMAC canary roll (CANARY_HMAC_KEY / CANARY_TEST_FORCE) may divert the lease to a
//    curated canary submission instead — never exposed in the claim response.
//  - crown (admin, `crown_only: true` or `tier: 'official'`): leases only community-tier contenders
//    with COALESCE(paired_log_ratio_ci_lo, 1.0) > 0 (an explicit submission_id is an explicit crown
//    challenge); the admin verdict sets verification_tier='official'.

import type { AuthPrincipal, Env, Op, Outcome, QueueRow, SubmissionRow, VerifyLeaseRow } from "../types.ts";
import {
  ARENAS,
  HARDWARE_PROFILES,
  LIMITS,
  RESULT_WRITABLE_STATES,
  V3_RELEASE_ID,
  VERIFICATION_TIERS,
  VERIFY_BACKENDS,
  type VerificationTier,
  type VerifyBackend,
  type VerifyKind,
} from "../config.ts";
import {
  clampLimit,
  hmacSha256Bytes,
  nowIso,
  out,
  parseJsonSafe,
  placeholders,
  randomToken,
  sha256Hex,
  toFiniteNumber,
  toNullableString,
  utcDay,
} from "../utils.ts";
import {
  ARENA_SET,
  deserializeSubmission,
  getSubmissionRow,
  isOfficialRecordEligible,
  recomputeCommunityQuorum,
  recomputeViewFrontier,
  runBatch,
  validateGpuT4Verification,
  validateVerifiedPairedFields,
  validateVerifiedScores,
  verifiedNicheScoresJson,
  type VerifiedPairedFields,
} from "../db.ts";

const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);
const TIER_SET = new Set<string>(VERIFICATION_TIERS);
const BACKEND_SET = new Set<string>(VERIFY_BACKENDS);

type LeaseMode = "legacy" | "community" | "crown" | "canary";

interface OfficialPromotionTransition {
  attemptKind: VerifyKind;
  newState: "verified" | "disputed";
  newTier: VerificationTier;
}

/**
 * Unified 3-tier promotion state machine (`claimed -> community -> official` / `verified`).
 *
 * - Community mode (`leaseMode === "community"` or explicit `requestedTier === "community"`):
 *   handled via 2-donor quorum (`recomputeCommunityQuorum`), promoting `claimed -> community`
 *   with `state = 'claimed'` and `frontier_step = 0` (or `claimed` / `disputed` on disagreement).
 * - Official/crown/legacy mode:
 *   - `passed === true` promotes to `verification_tier = "official"`, `state = "verified"`.
 *   - `passed === false` marks `state = "disputed"` and keeps/demotes `verification_tier = "claimed"`
 *     (never promoting a failed crown verdict to `"official"`).
 */
function resolveOfficialTransition(
  leaseMode: Exclude<LeaseMode, "canary" | "community">,
  passed: boolean,
  existingTier: VerificationTier
): OfficialPromotionTransition {
  const isCrown = leaseMode === "crown";
  const attemptKind: VerifyKind = isCrown ? "crown" : "challenger";
  if (passed) {
    return { attemptKind, newState: "verified", newTier: "official" };
  }
  const newTier: VerificationTier = isCrown ? "claimed" : existingTier === "official" ? "claimed" : existingTier;
  return { attemptKind, newState: "disputed", newTier };
}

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

/** The verify_queue columns publicQueueFields reads (lease secrets such as lease_token_hash stay out). */
const QUEUE_LISTING_COLUMNS = [
  "submission_id",
  "arena",
  "hardware_profile",
  "suite",
  "status",
  "reason",
  "attempts",
  "leased_by",
  "lease_expires_at",
  "result",
  "result_json",
  "verifier",
  "created_at",
  "updated_at",
] as const satisfies readonly (keyof QueueRow)[];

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
    where.push("q.arena = ?");
    params.push(arena);
  }
  if (profile) {
    where.push("q.hardware_profile = ?");
    params.push(profile);
  }
  if (suite) {
    where.push("q.suite = ?");
    params.push(suite);
  }

  // D1 caps a result set at 100 columns, and `submissions` alone is close to that. Page the queue
  // with only its own columns, then load the submission rows in a second query, so this route
  // never breaks again when either table gains a column.
  const page = await env.DB
    .prepare(
      `SELECT ${QUEUE_LISTING_COLUMNS.map((c) => `q.${c}`).join(", ")}
       FROM verify_queue q
       JOIN submissions s ON s.id = q.submission_id
       WHERE ${where.join(" AND ")}
       ORDER BY COALESCE(s.claimed_paired_log_ratio_ci_lo, -1e9) DESC,
                (s.claimed_primary_score IS NULL) ASC,
                CASE WHEN s.arena IN ('amortized', 'sbi') THEN s.claimed_primary_score ELSE -s.claimed_primary_score END ASC,
                q.created_at ASC
       LIMIT ?`
    )
    .bind(...params, limit)
    .all<QueueRow>();
  const queueRows = page.results ?? [];
  if (queueRows.length === 0) return out(200, { items: [], count: 0 });

  const subs = await env.DB
    .prepare("SELECT * FROM submissions WHERE id IN (SELECT value FROM json_each(?))")
    .bind(JSON.stringify(queueRows.map((q) => q.submission_id)))
    .all<SubmissionRow>();
  const subById = new Map((subs.results ?? []).map((sub) => [sub.id, sub]));

  const items = queueRows.flatMap((q) => {
    const sub = subById.get(q.submission_id);
    return sub ? [{ ...publicQueueFields(q), submission: deserializeSubmission(sub) }] : [];
  });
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
  "tier",
  "backend",
  "crown_only",
]);

/** Identical lease payload shape for legacy, community, crown, and canary claims. */
function leasePayload(lease: {
  submission_id: string;
  arena: string;
  hardware_profile: string;
  suite: string;
  lease_token: string;
  lease_expires_at: string;
  attempts: number;
  source_sha256: string | null;
  artifact_ref: string | null;
}) {
  return {
    submission_id: lease.submission_id,
    arena: lease.arena,
    hardware_profile: lease.hardware_profile,
    suite: lease.suite,
    release_id: V3_RELEASE_ID,
    lease_token: lease.lease_token,
    lease_expires_at: lease.lease_expires_at,
    attempts: Number(lease.attempts),
    source_sha256: lease.source_sha256 ?? null,
    artifact_ref: lease.artifact_ref ?? null,
  };
}

type AttemptInput = {
  submissionId: string;
  verifier: string;
  verifierRole: "contributor" | "admin";
  kind: VerifyKind;
  backend: VerifyBackend;
  incumbentId: string | null;
  incumbentSha256: string | null;
  vp: VerifiedPairedFields;
  primaryScore: number | null;
  passed: boolean;
  evalDigest: string | null;
  flagged: boolean;
  now: string;
};

function isUniqueConstraintError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /UNIQUE constraint failed/i.test(msg);
}

function attemptUpsertClause(kind: VerifyKind): string {
  return kind === "canary" || kind === "crown"
    ? ` ON CONFLICT(submission_id, verifier, kind) DO UPDATE SET
          id = excluded.id,
          verifier_role = excluded.verifier_role,
          backend = excluded.backend,
          incumbent_id = excluded.incumbent_id,
          incumbent_sha256 = excluded.incumbent_sha256,
          paired_log_ratio_median = excluded.paired_log_ratio_median,
          paired_log_ratio_ci_lo = excluded.paired_log_ratio_ci_lo,
          paired_log_ratio_ci_hi = excluded.paired_log_ratio_ci_hi,
          paired_vs_nutpie_median = excluded.paired_vs_nutpie_median,
          paired_vs_nutpie_ci_lo = excluded.paired_vs_nutpie_ci_lo,
          paired_vs_nutpie_ci_hi = excluded.paired_vs_nutpie_ci_hi,
          bias_ess_per_1k_evals = excluded.bias_ess_per_1k_evals,
          primary_score = excluded.primary_score,
          passed = excluded.passed,
          draws_sha256 = excluded.draws_sha256,
          eval_digest = excluded.eval_digest,
          flagged = excluded.flagged,
          created_at = excluded.created_at`
    : "";
}

function attemptBindValues(attempt: AttemptInput): unknown[] {
  return [
    crypto.randomUUID(),
    attempt.submissionId,
    attempt.verifier,
    attempt.verifierRole,
    attempt.kind,
    attempt.backend,
    attempt.incumbentId,
    attempt.incumbentSha256,
    attempt.vp.paired_log_ratio_provided ? attempt.vp.paired_log_ratio_median : null,
    attempt.vp.paired_log_ratio_provided ? attempt.vp.paired_log_ratio_ci_lo : null,
    attempt.vp.paired_log_ratio_provided ? attempt.vp.paired_log_ratio_ci_hi : null,
    attempt.vp.paired_vs_nutpie_provided ? attempt.vp.paired_vs_nutpie_median : null,
    attempt.vp.paired_vs_nutpie_provided ? attempt.vp.paired_vs_nutpie_ci_lo : null,
    attempt.vp.paired_vs_nutpie_provided ? attempt.vp.paired_vs_nutpie_ci_hi : null,
    attempt.vp.bias_ess_provided ? attempt.vp.bias_ess_per_1k_evals : null,
    attempt.primaryScore,
    attempt.passed ? 1 : 0,
    attempt.vp.draws_sha256,
    attempt.evalDigest,
    attempt.flagged ? 1 : 0,
    attempt.now,
  ];
}

/**
 * Atomically records a verification attempt and transitions the active lease to 'completed'
 * in a single D1/SQLite transaction so concurrent /verify/claim requests never observe a gap
 * where the donor holds neither an active lease nor a recorded attempt, and a failed attempt
 * insert rolls back without burning the lease token.
 */
async function completeLeaseWithAttempt(
  db: Env["DB"],
  leaseHash: string,
  now: string,
  attempt: AttemptInput
): Promise<Outcome | null> {
  const upsertClause = attemptUpsertClause(attempt.kind);
  let batchRes;
  try {
    batchRes = await runBatch(db, [
      db
        .prepare(
          `INSERT INTO verification_attempts (
             id, submission_id, verifier, verifier_role, kind, backend,
             incumbent_id, incumbent_sha256,
             paired_log_ratio_median, paired_log_ratio_ci_lo, paired_log_ratio_ci_hi,
             paired_vs_nutpie_median, paired_vs_nutpie_ci_lo, paired_vs_nutpie_ci_hi,
             bias_ess_per_1k_evals, primary_score, passed, draws_sha256, eval_digest, flagged, created_at
           )
           SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
           FROM verify_leases vl
           WHERE vl.lease_token_hash = ? AND vl.status = 'active' AND vl.expires_at > ?${upsertClause}`
        )
        .bind(...attemptBindValues(attempt), leaseHash, now),
      db
        .prepare(
          `UPDATE verify_leases
           SET status = 'completed'
           WHERE lease_token_hash = ? AND status = 'active' AND expires_at > ?`
        )
        .bind(leaseHash, now),
    ]);
  } catch (err) {
    if (isUniqueConstraintError(err)) {
      return out(409, { error: "duplicate_attempt", detail: "this verifier already recorded an attempt" });
    }
    throw err;
  }
  const attemptChanges = Number(batchRes[0]?.meta?.changes ?? 0);
  const leaseChanges = Number(batchRes[1]?.meta?.changes ?? 0);
  if (attemptChanges === 1 && leaseChanges === 1) return null;

  const current = await db
    .prepare("SELECT status, expires_at FROM verify_leases WHERE lease_token_hash = ?")
    .bind(leaseHash)
    .first<{ status: string; expires_at: string }>();
  if (current && current.status === "active" && (current.expires_at ?? "") <= now) {
    return out(409, { error: "lease_expired", lease_expires_at: current.expires_at });
  }
  return out(409, { error: "lease_not_active", status: current?.status ?? "completed" });
}

/**
 * Deterministic secret 10% HMAC canary roll:
 *   hmac_sha256(env.CANARY_HMAC_KEY || "dev-canary-key", "${verifier}:${utcDay}:${claimNonce}")
 *   triggers when byte0 % 10 === 0.
 * CANARY_TEST_FORCE="1"/"0" provides a test-only override.
 */
async function canaryRoll(env: Env, verifier: string, claimNonce: string): Promise<boolean> {
  const force = env.CANARY_TEST_FORCE?.trim();
  if (force === "1") return true;
  if (force === "0") return false;
  const key = env.CANARY_HMAC_KEY?.trim() || "dev-canary-key";
  const bytes = await hmacSha256Bytes(key, `${verifier}:${utcDay()}:${claimNonce}`);
  return bytes[0] % 10 === 0;
}

async function alreadyAttempted(
  db: Env["DB"],
  submissionId: string,
  verifier: string,
  kind: VerifyKind
): Promise<boolean> {
  const row = await db
    .prepare(
      "SELECT id FROM verification_attempts WHERE submission_id = ? AND lower(verifier) = lower(?) AND kind = ?"
    )
    .bind(submissionId, verifier, kind)
    .first<{ id: string }>();
  return row !== null;
}

async function insertAttempt(db: Env["DB"], attempt: AttemptInput): Promise<Outcome | null> {
  const upsertClause = attemptUpsertClause(attempt.kind);
  try {
    await db
      .prepare(
        `INSERT INTO verification_attempts (
           id, submission_id, verifier, verifier_role, kind, backend,
           incumbent_id, incumbent_sha256,
           paired_log_ratio_median, paired_log_ratio_ci_lo, paired_log_ratio_ci_hi,
           paired_vs_nutpie_median, paired_vs_nutpie_ci_lo, paired_vs_nutpie_ci_hi,
           bias_ess_per_1k_evals, primary_score, passed, draws_sha256, eval_digest, flagged, created_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)${upsertClause}`
      )
      .bind(...attemptBindValues(attempt))
      .run();
    return null;
  } catch (err) {
    if (isUniqueConstraintError(err)) {
      return out(409, { error: "duplicate_attempt", detail: "this verifier already recorded an attempt" });
    }
    throw err;
  }
}

/**
 * Resolves the effective incumbent for a verdict and verifies a donor-supplied incumbent sha256
 * against the incumbent submission's current source_sha when both are supplied.
 */
async function resolveIncumbent(
  db: Env["DB"],
  existing: SubmissionRow,
  vp: VerifiedPairedFields
): Promise<{ incId: string | null; incSha: string | null } | Outcome> {
  let incId = vp.incumbent_id_provided ? vp.incumbent_id : (existing.incumbent_id ?? existing.claimed_incumbent_id);
  let incSha = vp.incumbent_sha256_provided
    ? vp.incumbent_sha256
    : (existing.incumbent_sha256 ?? existing.claimed_incumbent_sha256);
  if (vp.incumbent_id) {
    const incRow = await db
      .prepare("SELECT id, source_sha FROM submissions WHERE id = ?")
      .bind(vp.incumbent_id)
      .first<{ id: string; source_sha: string | null }>();
    if (!incRow) {
      return out(400, { error: "unknown_incumbent", incumbent_id: vp.incumbent_id });
    }
    if (vp.incumbent_sha256 && incRow.source_sha !== vp.incumbent_sha256) {
      return out(400, {
        error: "incumbent_sha256_mismatch",
        incumbent_id: vp.incumbent_id,
        expected_sha256: incRow.source_sha,
        incumbent_sha256: vp.incumbent_sha256,
      });
    }
    if (!incSha) incSha = incRow.source_sha ?? null;
  }
  return { incId, incSha };
}

/** Flags every attempt by a verifier, revokes their API key + active leases, and rolls back quorums. */
async function flagVerifierAndRollback(db: Env["DB"], handle: string, now: string) {
  const prior = await db
    .prepare("SELECT DISTINCT submission_id FROM verification_attempts WHERE lower(verifier) = lower(?)")
    .bind(handle)
    .all<{ submission_id: string }>();
  await runBatch(db, [
    db
      .prepare("UPDATE verification_attempts SET flagged = 1 WHERE lower(verifier) = lower(?)")
      .bind(handle),
    db
      .prepare("UPDATE api_keys SET revoked_at = ? WHERE lower(handle) = lower(?) AND revoked_at IS NULL")
      .bind(now, handle),
    db
      .prepare("UPDATE verify_leases SET status = 'revoked' WHERE lower(leased_by) = lower(?) AND status = 'active'")
      .bind(handle),
  ]);
  for (const row of prior.results ?? []) {
    await recomputeCommunityQuorum(db, row.submission_id, now);
  }
}

/**
 * POST /api/verify/claim
 * Atomically leases the next available submission (never your own unless admin), bound to its
 * current `(source_sha, artifact_ref)` so the author cannot swap code mid-verification.
 * Modes: legacy single-pass (default), 2-donor community quorum (`tier: 'community'` /
 * `backend: 'donate'`, with a secret 10% canary roll), and admin crown-only official leases.
 */
export const opVerifyClaim: Op = async ({ env, request, principal }, args) => {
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

  for (const field of ["arena", "profile", "hardware_profile", "suite", "submission_id", "id", "tier", "backend"] as const) {
    if (field in args) {
      const val = args[field];
      if (typeof val !== "string" || val.trim().length === 0) {
        return out(400, { error: "invalid_claim_request", field });
      }
    }
  }
  if ("crown_only" in args && args.crown_only !== undefined && typeof args.crown_only !== "boolean") {
    return out(400, { error: "invalid_claim_request", field: "crown_only" });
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

  const tierRaw = toNullableString(args.tier);
  const tier: VerificationTier | null = tierRaw as VerificationTier | null;
  if (tierRaw && !TIER_SET.has(tierRaw)) {
    return out(400, { error: "invalid_verification_tier", allowed: [...VERIFICATION_TIERS] });
  }
  const backendRaw = toNullableString(args.backend);
  const backend: VerifyBackend | null = backendRaw as VerifyBackend | null;
  if (backendRaw && !BACKEND_SET.has(backendRaw)) {
    return out(400, { error: "invalid_backend", allowed: [...VERIFY_BACKENDS] });
  }

  const isAdmin = p.role === "admin";
  const crownOnly = args.crown_only === true || tier === "official";
  if (crownOnly && !isAdmin) {
    return out(403, {
      error: "forbidden_crown_only",
      detail: "crown-only official verification requires an admin (maintainer) token",
    });
  }
  const communityFlow =
    !isAdmin && !crownOnly && (tier === "community" || backend === "donate" || backend === "colab-remote");
  const effectiveBackend: VerifyBackend = backend ?? (communityFlow ? "donate" : "local");

  // Explicit self-verification is always refused for non-admins, in every mode.
  if (submissionId && !isAdmin) {
    const explicitSub = await getSubmissionRow(db, submissionId);
    if (explicitSub && explicitSub.author.toLowerCase() === p.handle.toLowerCase()) {
      return out(403, { error: "forbidden_self_verification" });
    }
  }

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

  const claimNotAvailable = async (explicitId: string): Promise<Outcome> => {
    const item = await db
      .prepare("SELECT * FROM verify_queue WHERE submission_id = ?")
      .bind(explicitId)
      .first<QueueRow>();
    if (!item) return out(404, { error: "not_queued", submission_id: explicitId });
    const sub = await getSubmissionRow(db, explicitId);
    if (sub && !isAdmin && sub.author.toLowerCase() === p.handle.toLowerCase()) {
      return out(403, { error: "forbidden_self_verification" });
    }
    if (sub && (sub.state === "verified" || sub.state === "retracted")) {
      return out(409, { error: "state_locked", state: sub.state, verification_tier: sub.verification_tier });
    }
    return out(409, {
      error: "not_available",
      status: item.status,
      lease_expires_at: item.lease_expires_at,
      submission_id: explicitId,
      state: sub?.state ?? null,
      verification_tier: sub?.verification_tier ?? null,
    });
  };

  // --- Secret canary trap: a community contributor claim may lease a curated canary instead. ---
  const canaryEligible = communityFlow && (!submissionId || env.CANARY_TEST_FORCE?.trim() === "1");
  const claimNonce = request.headers.get("X-Canary-Nonce") ?? leaseToken;
  if (canaryEligible && (await canaryRoll(env, p.handle, claimNonce))) {
    let viewArena = arena;
    let viewProfile = profile;
    let viewSuite = suite;
    if (submissionId) {
      const explicitSub = await getSubmissionRow(db, submissionId);
      if (explicitSub) {
        viewArena = explicitSub.arena;
        viewProfile = explicitSub.hardware_profile;
        viewSuite = explicitSub.suite;
      }
    }
    const canaryWhere = [
      "s.state = 'verified'",
      "s.verification_tier = 'official'",
      "(s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)",
      "lower(s.author) <> lower(?)",
    ];
    const canaryParams: unknown[] = [p.handle];
    if (submissionId) {
      canaryWhere.push("s.id <> ?");
      canaryParams.push(submissionId);
    }
    if (viewArena) {
      canaryWhere.push("s.arena = ?");
      canaryParams.push(viewArena);
    }
    if (viewProfile) {
      canaryWhere.push("s.hardware_profile = ?");
      canaryParams.push(viewProfile);
    }
    if (viewSuite) {
      canaryWhere.push("s.suite = ?");
      canaryParams.push(viewSuite);
    }
    const canaryRes = await db
      .prepare(
        `SELECT s.* FROM submissions s WHERE ${canaryWhere.join(" AND ")}
         ORDER BY CASE WHEN s.role = 'baseline' THEN 0 ELSE 1 END ASC,
                  s.created_at DESC, s.id ASC
         LIMIT 10`
      )
      .bind(...canaryParams)
      .all<SubmissionRow>();
    for (const canary of canaryRes.results ?? []) {
      // For a self-paired baseline canary without a stored paired_log_ratio_median, true paired log ratio is 0.0.
      const expectedMedian =
        toFiniteNumber(canary.paired_log_ratio_median) ?? (canary.role === "baseline" ? 0.0 : null);
      const insRes = await db
        .prepare(
          `INSERT INTO verify_leases (
             lease_token_hash, submission_id, leased_by, verifier_role, kind, backend, lease_mode,
             canary_target_id, expected_passed, expected_median, expected_tol,
             lease_arena, lease_hardware_profile, lease_suite, lease_source_sha, lease_artifact_ref,
             leased_at, expires_at, status
           )
           SELECT
             ?, s.id, ?, 'contributor', 'canary', ?, 'canary',
             s.id, 1, ?, 0.25,
             s.arena, s.hardware_profile, s.suite, s.source_sha, s.artifact_ref,
             ?, ?, 'active'
           FROM submissions s
           WHERE s.id = ?
             AND s.state = 'verified'
             AND s.verification_tier = 'official'
             AND (s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)
             AND lower(s.author) <> lower(?)
             AND NOT EXISTS (
               SELECT 1 FROM verify_leases vl
               WHERE vl.submission_id = s.id
                 AND lower(vl.leased_by) = lower(?)
                 AND vl.kind = 'canary'
                 AND vl.status = 'active'
                 AND vl.expires_at > ?
             )`
        )
        .bind(
          leaseHash,
          p.handle,
          effectiveBackend,
          expectedMedian,
          now,
          expires,
          canary.id,
          p.handle,
          p.handle,
          now
        )
        .run();
      if (Number(insRes.meta?.changes ?? 0) !== 1) continue;
      // Byte-identical lease & masked submission payload shape; `kind: 'canary'` is never exposed.
      const maskedSubmission = {
        ...deserializeSubmission(canary),
        state: "claimed" as const,
        provenance: "claimed" as const,
        verification_tier: "claimed" as const,
        community_verified_at: null,
        verified_by: null,
        verified_at: null,
        frontier_step: false,
        primary_score: null,
        paired_log_ratio_median: null,
        paired_log_ratio_ci_lo: null,
        paired_log_ratio_ci_hi: null,
      };
      return out(200, {
        ok: true,
        lease: leasePayload({
          submission_id: canary.id,
          arena: canary.arena,
          hardware_profile: canary.hardware_profile,
          suite: canary.suite,
          lease_token: leaseToken,
          lease_expires_at: expires,
          attempts: 1,
          source_sha256: canary.source_sha,
          artifact_ref: canary.artifact_ref,
        }),
        submission: maskedSubmission,
      });
    }
    // No curated canary available in this view: fall through to a normal challenger lease.
  }

  // --- Community quorum claim: concurrent challenger leases (2 donors, 3rd tie-breaker). ---
  if (communityFlow) {
    const candWhere = [
      "q.status IN ('queued', 'leased')",
      "s.verification_tier = 'claimed'",
      "s.state IN ('claimed', 'needs-verification', 'disputed')",
      "s.decision <> 'exploratory'",
      "(s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)",
      "lower(s.author) <> lower(?)",
    ];
    const candParams: unknown[] = [p.handle];
    if (arena) {
      candWhere.push("q.arena = ?");
      candParams.push(arena);
    }
    if (profile) {
      candWhere.push("q.hardware_profile = ?");
      candParams.push(profile);
    }
    if (suite) {
      candWhere.push("q.suite = ?");
      candParams.push(suite);
    }
    if (submissionId) {
      candWhere.push("q.submission_id = ?");
      candParams.push(submissionId);
    }
    const candRes = await db
      .prepare(
        `SELECT s.*, q.attempts AS queue_attempts
         FROM verify_queue q JOIN submissions s ON s.id = q.submission_id
         WHERE ${candWhere.join(" AND ")}
         ORDER BY COALESCE(s.claimed_paired_log_ratio_ci_lo, -1e9) DESC,
                  (s.claimed_primary_score IS NULL) ASC,
                  CASE WHEN s.arena IN ('amortized', 'sbi') THEN s.claimed_primary_score ELSE -s.claimed_primary_score END ASC,
                  q.created_at ASC
         LIMIT 50`
      )
      .bind(...candParams)
      .all<SubmissionRow & { queue_attempts: number }>();

    let picked: (SubmissionRow & { queue_attempts: number }) | null = null;
    for (const candidate of candRes.results ?? []) {
      const batchRes = await runBatch(db, [
        db
          .prepare(
            `INSERT INTO verify_leases (
               lease_token_hash, submission_id, leased_by, verifier_role, kind, backend, lease_mode,
               canary_target_id, expected_passed, expected_median, expected_tol,
               lease_arena, lease_hardware_profile, lease_suite, lease_source_sha, lease_artifact_ref,
               leased_at, expires_at, status
             )
             SELECT
               ?, s.id, ?, 'contributor', 'challenger', ?, 'community',
               NULL, NULL, NULL, NULL,
               s.arena, s.hardware_profile, s.suite, s.source_sha, s.artifact_ref,
               ?, ?, 'active'
             FROM verify_queue q
             JOIN submissions s ON s.id = q.submission_id
             WHERE q.submission_id = ?
               AND q.status IN ('queued', 'leased')
               AND s.verification_tier = 'claimed'
               AND s.state IN ('claimed', 'needs-verification', 'disputed')
               AND s.decision <> 'exploratory'
               AND (s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)
               AND lower(s.author) <> lower(?)
               AND NOT EXISTS (
                 SELECT 1 FROM verify_leases vl
                 WHERE vl.submission_id = s.id
                   AND lower(vl.leased_by) = lower(?)
                   AND vl.status = 'active'
                   AND vl.expires_at > ?
               )
               AND NOT EXISTS (
                 SELECT 1 FROM verification_attempts va
                 WHERE va.submission_id = s.id
                   AND lower(va.verifier) = lower(?)
                   AND va.kind = 'challenger'
               )
               AND (
                 (SELECT COUNT(*) FROM verification_attempts va
                  WHERE va.submission_id = s.id
                    AND va.verifier_role = 'contributor'
                    AND va.kind = 'challenger'
                    AND va.flagged = 0)
                 +
                 (SELECT COUNT(*) FROM verify_leases vl
                  WHERE vl.submission_id = s.id
                    AND vl.kind = 'challenger'
                    AND vl.status = 'active'
                    AND vl.expires_at > ?)
               ) < CASE WHEN s.state = 'disputed' THEN 3 ELSE 2 END`
          )
          .bind(
            leaseHash,
            p.handle,
            effectiveBackend,
            now,
            expires,
            candidate.id,
            p.handle,
            p.handle,
            now,
            p.handle,
            now
          ),
        db
          .prepare(
            `UPDATE verify_queue
             SET status = 'leased', leased_by = ?, lease_expires_at = ?, attempts = attempts + 1, updated_at = ?
             WHERE submission_id = ?
               AND EXISTS (SELECT 1 FROM verify_leases WHERE lease_token_hash = ?)`
          )
          .bind(p.handle, expires, now, candidate.id, leaseHash),
      ]);
      if (Number(batchRes[0]?.meta?.changes ?? 0) === 1) {
        picked = candidate;
        break;
      }
    }

    if (!picked) {
      if (submissionId) return claimNotAvailable(submissionId);
      return out(404, { error: "queue_empty", arena, hardware_profile: profile, suite });
    }

    const row = await getSubmissionRow(db, picked.id);
    return out(200, {
      ok: true,
      lease: leasePayload({
        submission_id: picked.id,
        arena: row?.arena ?? picked.arena,
        hardware_profile: row?.hardware_profile ?? picked.hardware_profile,
        suite: row?.suite ?? picked.suite,
        lease_token: leaseToken,
        lease_expires_at: expires,
        attempts: Number(picked.queue_attempts ?? 0) + 1,
        source_sha256: row?.source_sha ?? picked.source_sha,
        artifact_ref: row?.artifact_ref ?? picked.artifact_ref,
      }),
      submission: row ? deserializeSubmission(row) : null,
    });
  }

  // --- Admin crown-only claim: only community-tier contenders (explicit ids are crown challenges). ---
  if (crownOnly) {
    const candWhere = [
      "(q.status = 'queued' OR (q.status = 'leased' AND q.lease_expires_at <= ?))",
      "s.state NOT IN ('verified', 'retracted')",
      "s.verification_tier <> 'official'",
      "s.decision <> 'exploratory'",
      "(s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)",
    ];
    const candParams: unknown[] = [now];
    if (submissionId) {
      candWhere.push("q.submission_id = ?");
      candParams.push(submissionId);
    } else {
      candWhere.push(
        "s.role = 'contender'",
        "((s.verification_tier = 'community' AND s.state = 'claimed' AND COALESCE(s.paired_log_ratio_ci_lo, 1.0) > 0) OR q.reason = 'crown_challenge')"
      );
    }
    if (arena) {
      candWhere.push("q.arena = ?");
      candParams.push(arena);
    }
    if (profile) {
      candWhere.push("q.hardware_profile = ?");
      candParams.push(profile);
    }
    if (suite) {
      candWhere.push("q.suite = ?");
      candParams.push(suite);
    }
    const candRes = await db
      .prepare(
        `SELECT s.*, q.attempts AS queue_attempts
         FROM verify_queue q JOIN submissions s ON s.id = q.submission_id
         WHERE ${candWhere.join(" AND ")}
         ORDER BY COALESCE(s.paired_log_ratio_ci_lo, -1e9) DESC,
                  COALESCE(s.paired_log_ratio_median, -1e9) DESC,
                  (s.claimed_primary_score IS NULL) ASC,
                  CASE WHEN s.arena IN ('amortized', 'sbi') THEN s.claimed_primary_score ELSE -s.claimed_primary_score END ASC,
                  q.created_at ASC
         LIMIT 20`
      )
      .bind(...candParams)
      .all<SubmissionRow & { queue_attempts: number }>();

    const crownEligibilitySql = submissionId
      ? ""
      : "AND s.role = 'contender' AND ((s.verification_tier = 'community' AND s.state = 'claimed' AND COALESCE(s.paired_log_ratio_ci_lo, 1.0) > 0) OR q.reason = 'crown_challenge')";
    let picked: (SubmissionRow & { queue_attempts: number }) | null = null;
    for (const candidate of candRes.results ?? []) {
      const batchRes = await runBatch(db, [
        db
          .prepare(
            `INSERT INTO verify_leases (
               lease_token_hash, submission_id, leased_by, verifier_role, kind, backend, lease_mode,
               canary_target_id, expected_passed, expected_median, expected_tol,
               lease_arena, lease_hardware_profile, lease_suite, lease_source_sha, lease_artifact_ref,
               leased_at, expires_at, status
             )
             SELECT
               ?, s.id, ?, 'admin', 'crown', ?, 'crown',
               NULL, NULL, NULL, NULL,
               s.arena, s.hardware_profile, s.suite, s.source_sha, s.artifact_ref,
               ?, ?, 'active'
             FROM verify_queue q
             JOIN submissions s ON s.id = q.submission_id
             WHERE q.submission_id = ?
               AND (q.status = 'queued' OR (q.status = 'leased' AND q.lease_expires_at <= ?))
               AND s.state NOT IN ('verified', 'retracted')
               AND s.verification_tier <> 'official'
               AND s.decision <> 'exploratory'
               AND (s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)
               ${crownEligibilitySql}
               AND NOT EXISTS (
                 SELECT 1 FROM verify_leases vl
                 WHERE vl.submission_id = s.id
                   AND vl.kind = 'crown'
                   AND vl.status = 'active'
                   AND vl.expires_at > ?
               )`
          )
          .bind(
            leaseHash,
            p.handle,
            effectiveBackend,
            now,
            expires,
            candidate.id,
            now,
            now
          ),
        db
          .prepare(
            `UPDATE verify_queue
             SET status = 'leased', lease_token_hash = ?, leased_by = ?, lease_expires_at = ?,
                 attempts = attempts + 1, updated_at = ?,
                 lease_arena = (SELECT s.arena FROM submissions s WHERE s.id = verify_queue.submission_id),
                 lease_hardware_profile = (SELECT s.hardware_profile FROM submissions s WHERE s.id = verify_queue.submission_id),
                 lease_suite = (SELECT s.suite FROM submissions s WHERE s.id = verify_queue.submission_id),
                 lease_source_sha = (SELECT s.source_sha FROM submissions s WHERE s.id = verify_queue.submission_id),
                 lease_artifact_ref = (SELECT s.artifact_ref FROM submissions s WHERE s.id = verify_queue.submission_id)
             WHERE submission_id = ?
               AND EXISTS (SELECT 1 FROM verify_leases WHERE lease_token_hash = ?)`
          )
          .bind(leaseHash, p.handle, expires, now, candidate.id, leaseHash),
      ]);
      if (Number(batchRes[0]?.meta?.changes ?? 0) === 1) {
        picked = candidate;
        break;
      }
    }
    if (!picked) {
      if (submissionId) return claimNotAvailable(submissionId);
      return out(404, { error: "queue_empty", arena, hardware_profile: profile, suite });
    }

    const row = await getSubmissionRow(db, picked.id);
    return out(200, {
      ok: true,
      lease: leasePayload({
        submission_id: picked.id,
        arena: row?.arena ?? picked.arena,
        hardware_profile: row?.hardware_profile ?? picked.hardware_profile,
        suite: row?.suite ?? picked.suite,
        lease_token: leaseToken,
        lease_expires_at: expires,
        attempts: Number(picked.queue_attempts ?? 0) + 1,
        source_sha256: row?.source_sha ?? picked.source_sha,
        artifact_ref: row?.artifact_ref ?? picked.artifact_ref,
      }),
      submission: row ? deserializeSubmission(row) : null,
    });
  }

  // --- Legacy single-lease claim (default; also used by admins without crown_only). ---
  const pick: string[] = [
    "(q.status = 'queued' OR (q.status = 'leased' AND q.lease_expires_at <= ?))",
    "NOT EXISTS (SELECT 1 FROM verify_leases vl WHERE vl.submission_id = q.submission_id AND vl.status = 'active' AND vl.expires_at > ?)",
    "s.state NOT IN ('verified', 'retracted')",
    "s.decision <> 'exploratory'",
    "(s.source_sha IS NOT NULL OR s.artifact_ref IS NOT NULL)",
  ];
  const pickParams: unknown[] = [now, now];
  if (!isAdmin) {
    pick.push("lower(s.author) <> lower(?)");
    pickParams.push(p.handle);
    // Legacy contributor leases never take community-tier submissions (crown-only territory).
    pick.push("s.verification_tier = 'claimed'");
  }
  if (arena) {
    pick.push("q.arena = ?");
    pickParams.push(arena);
  }
  if (profile) {
    pick.push("q.hardware_profile = ?");
    pickParams.push(profile);
  }
  if (suite) {
    pick.push("q.suite = ?");
    pickParams.push(suite);
  }
  if (submissionId) {
    pick.push("q.submission_id = ?");
    pickParams.push(submissionId);
  }

  const legacyBatch = await runBatch(db, [
    db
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
         AND NOT EXISTS (
           SELECT 1 FROM verify_leases vl
           WHERE vl.submission_id = verify_queue.submission_id
             AND vl.status = 'active'
             AND vl.expires_at > ?
         )
         RETURNING submission_id, lease_arena, lease_hardware_profile, lease_suite, lease_expires_at, attempts, lease_source_sha, lease_artifact_ref`
      )
      .bind(leaseHash, p.handle, expires, now, ...pickParams, now, now),
    // Mirror the legacy queue lease into verify_leases in the exact same transaction so no
    // concurrent community claim can observe a leased queue row without its verify_leases entry.
    db
      .prepare(
        `INSERT INTO verify_leases (
           lease_token_hash, submission_id, leased_by, verifier_role, kind, backend, lease_mode,
           canary_target_id, expected_passed, expected_median, expected_tol,
           lease_arena, lease_hardware_profile, lease_suite, lease_source_sha, lease_artifact_ref,
           leased_at, expires_at, status
         )
         SELECT
           q.lease_token_hash, q.submission_id, ?, ?, ?, ?, ?,
           NULL, NULL, NULL, NULL,
           q.lease_arena, q.lease_hardware_profile, q.lease_suite, q.lease_source_sha, q.lease_artifact_ref,
           ?, q.lease_expires_at, 'active'
         FROM verify_queue q
         WHERE q.lease_token_hash = ? AND q.status = 'leased'`
      )
      .bind(
        p.handle,
        isAdmin ? "admin" : "contributor",
        isAdmin ? "crown" : "challenger",
        effectiveBackend,
        isAdmin ? "crown" : "legacy",
        now,
        leaseHash
      ),
  ]);

  type LegacyLeasedRow = {
    submission_id: string;
    lease_arena: string;
    lease_hardware_profile: string;
    lease_suite: string;
    lease_expires_at: string;
    attempts: number;
    lease_source_sha: string | null;
    lease_artifact_ref: string | null;
  };
  let leased = (legacyBatch[0]?.results?.[0] as LegacyLeasedRow | undefined) ?? null;
  if (!leased && Number(legacyBatch[0]?.meta?.changes ?? 0) === 1) {
    leased = await db
      .prepare(
        `SELECT submission_id, lease_arena, lease_hardware_profile, lease_suite,
                lease_expires_at, attempts, lease_source_sha, lease_artifact_ref
         FROM verify_queue WHERE lease_token_hash = ?`
      )
      .bind(leaseHash)
      .first<LegacyLeasedRow>();
  }

  if (!leased) {
    if (submissionId) return claimNotAvailable(submissionId);
    return out(404, { error: "queue_empty", arena, hardware_profile: profile, suite });
  }

  const row = await getSubmissionRow(db, leased.submission_id);
  return out(200, {
    ok: true,
    lease: leasePayload({
      submission_id: leased.submission_id,
      arena: leased.lease_arena,
      hardware_profile: leased.lease_hardware_profile,
      suite: leased.lease_suite,
      lease_token: leaseToken,
      lease_expires_at: leased.lease_expires_at,
      attempts: Number(leased.attempts),
      source_sha256: leased.lease_source_sha,
      artifact_ref: leased.lease_artifact_ref,
    }),
    submission: row ? deserializeSubmission(row) : null,
  });
};

/**
 * POST /api/verify/:id/result
 * Posts an independent verification verdict (`passed: true | false`) guarded by lease token,
 * lease expiry, subject immutability (`source_sha`, `artifact_ref`), and non-verified state.
 * Never overwrites an already-verified or retracted submission! (Canary leases are the sole
 * exception: their target is already verified, and a canary verdict never mutates it.)
 * Every accepted verdict is ledgered in verification_attempts (challenger / canary / crown).
 */
export const opVerifyResult: Op = async ({ env, principal }, args) => {
  const db = env.DB;
  const p = principal as AuthPrincipal;
  const refused = verifierTierRefusal(p);
  if (refused) return refused;
  const isAdmin = p.role === "admin";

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

  const requestedTierRaw = toNullableString(args.verification_tier);
  if (requestedTierRaw && !TIER_SET.has(requestedTierRaw)) {
    return out(400, { error: "invalid_verification_tier", allowed: [...VERIFICATION_TIERS] });
  }
  const requestedTier = requestedTierRaw as VerificationTier | null;
  if (requestedTier === "official" && !isAdmin) {
    return out(403, {
      error: "forbidden_crown_only",
      detail: "official crown promotion requires an admin (maintainer) token",
    });
  }

  const requestedBackendRaw = toNullableString(args.backend);
  if (requestedBackendRaw && !BACKEND_SET.has(requestedBackendRaw)) {
    return out(400, { error: "invalid_backend", allowed: [...VERIFY_BACKENDS] });
  }
  const requestedBackend = requestedBackendRaw as VerifyBackend | null;

  const existing = await getSubmissionRow(db, submissionId);
  if (!existing) return out(404, { error: "not_found", id: submissionId });

  if (!isAdmin && existing.author.toLowerCase() === p.handle.toLowerCase()) {
    return out(403, { error: "forbidden_self_verification" });
  }

  const passed = args.passed === true;
  const now = nowIso();
  const leaseHash = await sha256Hex(leaseToken);
  const leaseRow = await db
    .prepare("SELECT * FROM verify_leases WHERE lease_token_hash = ?")
    .bind(leaseHash)
    .first<VerifyLeaseRow>();

  const isCanaryLease = leaseRow?.kind === "canary";
  if (!isCanaryLease && (existing.state === "verified" || existing.state === "retracted")) {
    return out(409, {
      error: "state_locked",
      state: existing.state,
      detail: "verified or retracted submissions cannot be overwritten by a verifier result",
    });
  }
  if (leaseRow && leaseRow.submission_id !== submissionId) {
    return out(409, { error: "stale_lease", detail: "lease token does not match this submission" });
  }

  const vpCheck = validateVerifiedPairedFields(args);
  if (!vpCheck.ok) return vpCheck.outcome;
  const vp = vpCheck.fields;
  const allowPairedWithoutPrimary = vp.paired_log_ratio_provided && vp.paired_log_ratio_median !== null;
  const scoreCheck = validateVerifiedScores(existing.arena, args, passed, allowPairedWithoutPrimary);
  if (!scoreCheck.ok) return scoreCheck.outcome;
  const vf = scoreCheck.fields;

  const incumbent = await resolveIncumbent(db, existing, vp);
  if ("status" in incumbent) return incumbent;

  // Enforce verifier-confirmed cold timing & FP64 diff parity on the CURRENT verdict (never reusing stale metrics!)
  const currentVerdictMetrics = vf.metrics_provided ? vf.metrics_json : null;
  const effectiveMetrics = vf.metrics_provided ? vf.metrics_json : existing.metrics_json;
  const effectiveNicheScoresJson = verifiedNicheScoresJson(existing, effectiveMetrics);
  let verifiedTimingMode = existing.timing_mode;

  // --- Lease validity (verify_leases row, or legacy verify_queue fallback). ---
  let leaseMode: LeaseMode;
  let leaseBackend: VerifyBackend;
  if (leaseRow) {
    if (leaseRow.status !== "active") {
      return out(409, { error: "lease_not_active", status: leaseRow.status });
    }
    if ((leaseRow.expires_at ?? "") <= now) {
      return out(409, { error: "lease_expired", lease_expires_at: leaseRow.expires_at });
    }
    if (!isAdmin && leaseRow.leased_by.toLowerCase() !== p.handle.toLowerCase()) {
      return out(409, { error: "stale_lease", detail: "lease token does not match the current lease" });
    }
    if (
      leaseRow.lease_arena !== existing.arena ||
      leaseRow.lease_hardware_profile !== existing.hardware_profile ||
      leaseRow.lease_suite !== existing.suite ||
      leaseRow.lease_source_sha !== existing.source_sha ||
      leaseRow.lease_artifact_ref !== existing.artifact_ref ||
      (sourceClaim !== null && existing.source_sha !== sourceClaim)
    ) {
      return out(409, { error: "subject_changed", detail: "submission artifact changed after lease" });
    }
    leaseMode = leaseRow.lease_mode ?? (leaseRow.kind === "canary" ? "canary" : leaseRow.kind === "crown" ? "crown" : "legacy");
    leaseBackend = leaseRow.backend;
  } else {
    // Legacy queue-only lease fallback (leases issued before verify_leases existed).
    const item = await db
      .prepare("SELECT * FROM verify_queue WHERE submission_id = ?")
      .bind(submissionId)
      .first<QueueRow>();
    if (!item) return out(404, { error: "not_queued", submission_id: submissionId });
    if (item.status !== "leased") return out(409, { error: "not_leased", status: item.status });
    if ((item.lease_expires_at ?? "") <= now) {
      return out(409, { error: "lease_expired", lease_expires_at: item.lease_expires_at });
    }
    if (item.lease_token_hash !== leaseHash) {
      return out(409, { error: "stale_lease", detail: "lease token does not match the current lease" });
    }
    if (!isAdmin && (item.leased_by ?? "").toLowerCase() !== p.handle.toLowerCase()) {
      return out(409, { error: "stale_lease", detail: "lease token does not match the current lease" });
    }
    if (
      existing.source_sha !== item.lease_source_sha ||
      existing.artifact_ref !== item.lease_artifact_ref ||
      (sourceClaim !== null && existing.source_sha !== sourceClaim)
    ) {
      return out(409, { error: "subject_changed", detail: "submission artifact changed after lease" });
    }
    if (!(RESULT_WRITABLE_STATES as readonly string[]).includes(existing.state)) {
      return out(409, { error: "state_locked", state: existing.state });
    }
    leaseMode = isAdmin ? "crown" : "legacy";
    leaseBackend = "local";
  }

  const failureMode = passed ? null : (vf.failure_mode ?? "disputed");
  const reason = `independent verification by ${p.handle}: ${passed ? "pass" : "fail"}${note ? ` (${note})` : ""}`.slice(
    0,
    LIMITS.reasonChars
  );

  // --- Secret canary verdict: never mutates the (already verified) canary target. ---
  if (leaseMode === "canary" && leaseRow) {
    const tol = toFiniteNumber(leaseRow.expected_tol) ?? 0.25;
    const pairedFail =
      vp.paired_log_ratio_median !== null &&
      leaseRow.expected_median !== null &&
      Math.abs(vp.paired_log_ratio_median - Number(leaseRow.expected_median)) > tol;
    const primaryFail =
      vp.paired_log_ratio_median === null &&
      vf.primary_score !== null &&
      existing.primary_score !== null &&
      Math.abs(vf.primary_score - Number(existing.primary_score)) >
        Math.max(tol, 0.25 * Math.max(1, Math.abs(Number(existing.primary_score))));
    const passedMismatch =
      leaseRow.expected_passed !== null && (passed ? 1 : 0) !== Number(leaseRow.expected_passed);
    const flagged = pairedFail || primaryFail || passedMismatch;

    const leaseErr = await completeLeaseWithAttempt(db, leaseHash, now, {
      submissionId: leaseRow.submission_id,
      verifier: p.handle,
      verifierRole: "contributor",
      kind: "canary",
      backend: leaseBackend,
      incumbentId: incumbent.incId,
      incumbentSha256: incumbent.incSha,
      vp,
      primaryScore: vf.primary_score,
      passed,
      evalDigest: vf.eval_digest,
      flagged,
      now,
    });
    if (leaseErr) return leaseErr;
    if (flagged) {
      await flagVerifierAndRollback(db, p.handle, now);
    }
    const updated = await getSubmissionRow(db, submissionId);
    return out(200, {
      ok: true,
      submission_id: submissionId,
      result: passed ? "pass" : "fail",
      flagged,
      submission: deserializeSubmission(updated as SubmissionRow),
    });
  }

  // GPU/cold-timing parity applies to every passing non-canary verdict.
  if (passed) {
    const gpuCheck = validateGpuT4Verification(existing.hardware_profile, args, currentVerdictMetrics);
    if (!gpuCheck.ok) return gpuCheck.outcome;
    if (gpuCheck.timing_mode) verifiedTimingMode = gpuCheck.timing_mode;
  }

  const effectiveBackend: VerifyBackend = requestedBackend ?? leaseBackend;
  if (leaseMode === "community" && requestedTier === "official") {
    return out(403, {
      error: "forbidden_crown_only",
      detail: "community leases cannot promote directly to official tier",
    });
  }
  const effectiveMode: Exclude<LeaseMode, "canary"> =
    leaseMode === "community" || (!isAdmin && requestedTier === "community")
      ? "community"
      : leaseMode === "crown"
        ? "crown"
        : "legacy";

  // --- Community challenger verdict: ledger, then recompute the 2-donor quorum (claimed -> community). ---
  if (effectiveMode === "community") {
    if (await alreadyAttempted(db, submissionId, p.handle, "challenger")) {
      return out(409, { error: "duplicate_attempt", detail: "this verifier already recorded a challenger attempt" });
    }
    const communityAttempt: AttemptInput = {
      submissionId,
      verifier: p.handle,
      verifierRole: "contributor",
      kind: "challenger",
      backend: effectiveBackend,
      incumbentId: incumbent.incId,
      incumbentSha256: incumbent.incSha,
      vp,
      primaryScore: vf.primary_score,
      passed,
      evalDigest: vf.eval_digest,
      flagged: false,
      now,
    };
    const writeErr = leaseRow
      ? await completeLeaseWithAttempt(db, leaseHash, now, communityAttempt)
      : await insertAttempt(db, communityAttempt);
    if (writeErr) return writeErr;
    await db
      .prepare(
        `UPDATE verify_queue
         SET lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
         WHERE submission_id = ? AND lease_token_hash = ?`
      )
      .bind(now, submissionId, leaseHash)
      .run();
    const quorum = await recomputeCommunityQuorum(db, submissionId, now, {
      failureMode,
      evalDigest: vf.eval_digest,
      metricsJson: effectiveMetrics,
      timingMode: verifiedTimingMode,
    });
    const updated = (await getSubmissionRow(db, submissionId)) as SubmissionRow;
    return out(200, {
      ok: true,
      submission_id: submissionId,
      result: passed ? "pass" : "fail",
      state: updated.state,
      verification_tier: updated.verification_tier,
      backend: effectiveBackend,
      quorum_status: quorum.status,
      quorum_attempts: quorum.attempts,
      quorum_agreeing: quorum.agreeing,
      submission: deserializeSubmission(updated),
    });
  }

  // --- Crown / legacy verdict: unified official promotion state machine (claimed|community -> official/verified). ---
  const { attemptKind, newState, newTier } = resolveOfficialTransition(
    effectiveMode,
    passed,
    existing.verification_tier
  );
  if (await alreadyAttempted(db, submissionId, p.handle, attemptKind)) {
    // A repeated crown/legacy verdict by the same verifier cannot overwrite the ledger row.
    // (State checks above normally block this first for verified submissions.)
    return out(409, { error: "duplicate_attempt", detail: "this verifier already recorded an attempt" });
  }
  const officialAttempt: AttemptInput = {
    submissionId,
    verifier: p.handle,
    verifierRole: isAdmin ? "admin" : "contributor",
    kind: attemptKind,
    backend: effectiveBackend,
    incumbentId: incumbent.incId,
    incumbentSha256: incumbent.incSha,
    vp,
    primaryScore: passed ? vf.primary_score : null,
    passed,
    evalDigest: vf.eval_digest,
    flagged: false,
    now,
  };
  const writeErr = leaseRow
    ? await completeLeaseWithAttempt(db, leaseHash, now, officialAttempt)
    : await insertAttempt(db, officialAttempt);
  if (writeErr) return writeErr;

  const pairedMed = vp.paired_log_ratio_provided ? vp.paired_log_ratio_median : existing.paired_log_ratio_median;
  const pairedLo = vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_lo : existing.paired_log_ratio_ci_lo;
  const pairedHi = vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_hi : existing.paired_log_ratio_ci_hi;
  const nutMed = vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_median : existing.paired_vs_nutpie_median;
  const nutLo = vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_lo : existing.paired_vs_nutpie_ci_lo;
  const nutHi = vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_hi : existing.paired_vs_nutpie_ci_hi;
  const biasEss = vp.bias_ess_provided ? vp.bias_ess_per_1k_evals : existing.bias_ess_per_1k_evals;

  const stmts = [
    db
      .prepare(
        `UPDATE submissions
         SET state = ?, state_reason = ?, state_reason_source = 'verifier', state_by = ?, state_at = ?,
             verified_by = ?, verified_at = ?,
             primary_score = ?, s_exploratory = ?, s_standard = ?, s_precision = ?,
             score_se = ?, n_replicates = ?, wall_s_median = ?, evals_median = ?,
             t_train_s = ?, t_infer_s = ?,
             rhat = ?, ess_bulk = ?, ess_tail = ?, divergences = ?, diag_clean = ?, reliability = ?,
             compile_s = ?, warmup_s = ?, sample_s = ?, ebfmi = ?,
             metrics_json = ?, niche_scores_json = ?, eval_digest = ?, failure_mode = ?,
             timing_mode = ?, incumbent_id = ?, incumbent_sha256 = ?,
             paired_log_ratio_median = ?, paired_log_ratio_ci_lo = ?, paired_log_ratio_ci_hi = ?,
             paired_vs_nutpie_median = ?, paired_vs_nutpie_ci_lo = ?, paired_vs_nutpie_ci_hi = ?,
             bias_ess_per_1k_evals = ?, verification_tier = ?, updated_at = ?
         WHERE id = ?
           AND state IN (${placeholders(RESULT_WRITABLE_STATES.length)})`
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
        vf.rhat,
        vf.ess_bulk,
        vf.ess_tail,
        vf.divergences,
        vf.diag_clean,
        vf.reliability,
        vf.compile_s,
        vf.warmup_s,
        vf.sample_s,
        vf.ebfmi,
        effectiveMetrics,
        effectiveNicheScoresJson,
        vf.eval_digest,
        failureMode,
        verifiedTimingMode,
        incumbent.incId,
        incumbent.incSha,
        pairedMed,
        pairedLo,
        pairedHi,
        nutMed,
        nutLo,
        nutHi,
        biasEss,
        newTier,
        now,
        submissionId,
        ...RESULT_WRITABLE_STATES
      ),
    db
      .prepare(
        `UPDATE verify_queue
         SET status = 'done', result = ?, result_json = ?, verifier = ?,
             lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
         WHERE submission_id = ? AND lease_token_hash = ? AND status = 'leased'`
      )
      .bind(passed ? "pass" : "fail", vf.metrics_json, p.handle, now, submissionId, leaseHash),
  ];
  if (leaseRow) {
    stmts.push(
      db
        .prepare(
          "UPDATE verify_leases SET status = 'revoked' WHERE submission_id = ? AND lease_token_hash <> ? AND status = 'active'"
        )
        .bind(submissionId, leaseHash)
    );
  }
  await runBatch(db, stmts);

  await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
  const updated = (await getSubmissionRow(db, submissionId)) as SubmissionRow;
  const recordEligible = isOfficialRecordEligible(
    updated.reliability,
    parseJsonSafe<Record<string, unknown> | null>(updated.metrics_json, null),
    {
      arena: updated.arena,
      id: updated.id,
      role: updated.role,
      state: updated.state,
      verification_tier: updated.verification_tier,
    }
  );
  return out(200, {
    ok: true,
    submission_id: submissionId,
    result: passed ? "pass" : "fail",
    state: updated.state,
    verification_tier: updated.verification_tier,
    official_record_eligible: recordEligible,
    backend: effectiveBackend,
    submission: deserializeSubmission(updated),
  });
};
