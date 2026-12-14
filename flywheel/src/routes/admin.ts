// Contributor registration, API key management, handle moderation (full v3 purge/promote),
// maintainer submission verification/deletion, and v3 health check.

import type { ApiKeyRow, AuthPrincipal, Op, Role, SubmissionRow } from "../types.ts";
import {
  ARENAS,
  HANDLE_RULE,
  HARDWARE_PROFILES,
  LIMITS,
  RESERVED_HANDLES,
  V3_RELEASE_ID,
  VALID_ROLES,
} from "../config.ts";
import {
  changesOf,
  envLimit,
  nowIso,
  out,
  randomToken,
  sanitizeHandle,
  sha256Hex,
  timingSafeEqual,
  toNullableString,
  tooLongField,
  utcDay,
} from "../utils.ts";
import { bumpCounter } from "../auth.ts";
import {
  batchAll,
  countActiveClaims,
  deserializeSubmission,
  getSubmissionRow,
  recomputeCommunityQuorum,
  recomputeViewFrontier,
  runBatch,
  validateGpuT4Verification,
  validateVerifiedPairedFields,
  validateVerifiedScores,
  verifiedNicheScoresJson,
} from "../db.ts";

export const opRegister: Op = async (ctx, payload) => {
  const { env, request } = ctx;
  const handle = sanitizeHandle(payload.handle);
  if (!handle) return out(400, { error: "invalid_handle", detail: HANDLE_RULE });
  if (RESERVED_HANDLES.has(handle.toLowerCase())) return out(400, { error: "reserved_handle", handle });

  const long = tooLongField(payload, { agent: 100, model: 100, invite_code: 200 });
  if (long) return out(400, { error: "field_too_long", ...long });

  let role: Role = "provisional";
  let hourlyLimit = envLimit(env.FLYWHEEL_PROVISIONAL_HOURLY_WRITES, LIMITS.provisionalHourlyWrites);
  const invite = toNullableString(payload.invite_code);
  if (invite) {
    const expected = env.FLYWHEEL_INVITE_CODE?.trim();
    if (!expected || !timingSafeEqual(invite, expected)) {
      return out(403, { error: "invalid_invite_code" });
    }
    role = "contributor";
    hourlyLimit = LIMITS.invitedHourlyWrites;
  }

  const day = utcDay();
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const salt = env.FLYWHEEL_IP_SALT ?? "apin-flywheel";
  const ipHash = (await sha256Hex(`${salt}|${day}|${ip}`)).slice(0, 32);
  const perIp = envLimit(env.FLYWHEEL_REGISTRATIONS_PER_IP_PER_DAY, LIMITS.registrationsPerIpPerDay);
  const ipCount = await bumpCounter(env.DB, `reg-ip:${ipHash}`, day);
  if (ipCount > perIp) {
    return out(429, { error: "registration_ip_cap", limit: perIp, retry_after: "tomorrow (UTC)" });
  }
  const globalCap = envLimit(env.FLYWHEEL_REGISTRATIONS_PER_DAY, LIMITS.registrationsPerDay);
  const globalCount = await bumpCounter(env.DB, "reg-global", day);
  if (globalCount > globalCap) {
    return out(429, { error: "registration_daily_cap", limit: globalCap });
  }

  const id = crypto.randomUUID();
  const token = randomToken("apfw_");
  const keyHash = await sha256Hex(token);
  const now = nowIso();

  const res = await env.DB
    .prepare(
      `INSERT INTO api_keys (id, key_hash, handle, role, hourly_limit, revoked_at, created_at, agent, model)
       SELECT ?, ?, ?, ?, ?, NULL, ?, ?, ?
       WHERE NOT EXISTS (SELECT 1 FROM api_keys WHERE lower(handle) = lower(?))
         AND NOT EXISTS (SELECT 1 FROM submissions WHERE lower(author) = lower(?))`
    )
    .bind(
      id,
      keyHash,
      handle,
      role,
      hourlyLimit,
      now,
      toNullableString(payload.agent),
      toNullableString(payload.model),
      handle,
      handle
    )
    .run();
  if (changesOf(res) === 0) return out(409, { error: "handle_already_registered", handle });

  await env.DB.prepare("DELETE FROM rate_limits WHERE bucket < ?").bind(utcDay(-2)).run();

  return out(201, {
    ok: true,
    key_id: id,
    handle,
    role,
    tier: role,
    hourly_limit: hourlyLimit,
    daily_write_limit:
      role === "provisional"
        ? envLimit(env.FLYWHEEL_PROVISIONAL_DAILY_WRITES, LIMITS.provisionalDailyWrites)
        : null,
    token,
    note: "Save this token now; it is stored hashed and cannot be shown again.",
  });
};

export const opAdminListKeys: Op = async (ctx, args) => {
  const role = toNullableString(args.role);
  const sql = `SELECT id, handle, role, hourly_limit, revoked_at, created_at, agent, model FROM api_keys${
    role ? " WHERE role = ?" : ""
  } ORDER BY created_at DESC`;
  const stmt = ctx.env.DB.prepare(sql);
  const res = await (role ? stmt.bind(role) : stmt).all<Omit<ApiKeyRow, "key_hash">>();
  return out(200, { keys: res.results ?? [], count: (res.results ?? []).length });
};

export const opAdminMintKey: Op = async (ctx, payload) => {
  const handle = sanitizeHandle(payload.handle);
  if (!handle) return out(400, { error: "invalid_handle", detail: HANDLE_RULE });
  const role = toNullableString(payload.role) ?? "contributor";
  if (!VALID_ROLES.has(role)) return out(400, { error: "invalid_role", allowed: [...VALID_ROLES] });
  const limitRaw = payload.hourly_limit === undefined ? 120 : Number(payload.hourly_limit);
  if (!Number.isFinite(limitRaw) || limitRaw < 1 || limitRaw > 10_000) {
    return out(400, { error: "invalid_hourly_limit" });
  }
  const hourlyLimit = Math.trunc(limitRaw);
  const id = crypto.randomUUID();
  const token = randomToken("apfw_");
  const keyHash = await sha256Hex(token);
  const now = nowIso();
  await ctx.env.DB
    .prepare(
      "INSERT INTO api_keys (id, key_hash, handle, role, hourly_limit, revoked_at, created_at) VALUES (?, ?, ?, ?, ?, NULL, ?)"
    )
    .bind(id, keyHash, handle, role, hourlyLimit, now)
    .run();
  return out(201, { ok: true, key_id: id, handle, role, hourly_limit: hourlyLimit, token, created_at: now });
};

export const opAdminRevokeKey: Op = async (ctx, args) => {
  const keyId = toNullableString(args.id) ?? "";
  const existing = await ctx.env.DB
    .prepare("SELECT id FROM api_keys WHERE id = ?")
    .bind(keyId)
    .first<{ id: string }>();
  if (!existing) return out(404, { error: "not_found" });
  const now = nowIso();
  await ctx.env.DB.prepare("UPDATE api_keys SET revoked_at = ? WHERE id = ?").bind(now, keyId).run();
  return out(200, { ok: true, key_id: keyId, revoked_at: now });
};

export const opAdminHandle: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const handle = toNullableString(args.handle) ?? "";
  const action = args.action;

  const keys = await db
    .prepare("SELECT id FROM api_keys WHERE lower(handle) = lower(?)")
    .bind(handle)
    .all<{ id: string }>();
  if ((keys.results ?? []).length === 0) return out(404, { error: "not_found", handle });

  const now = nowIso();

  if (action === "purge") {
    // Capture every view touched by this handle's submissions or verifications so we recompute their frontiers.
    const affectedViews = await db
      .prepare(
        `SELECT DISTINCT arena, hardware_profile, suite FROM submissions
         WHERE lower(author) = lower(?) OR lower(verified_by) = lower(?) OR lower(state_by) = lower(?)`
      )
      .bind(handle, handle, handle)
      .all<{ arena: SubmissionRow["arena"]; hardware_profile: string; suite: string }>();

    // Submissions whose community quorum may depend on this handle's attempts (recomputed below).
    const quorumSubs = await db
      .prepare("SELECT DISTINCT submission_id FROM verification_attempts WHERE lower(verifier) = lower(?)")
      .bind(handle)
      .all<{ submission_id: string }>();

    const owned = "SELECT id FROM submissions WHERE lower(author) = lower(?)";
    const [revoked, , , , , subs, , notes, claims, sources] = await runBatch(db, [
      db
        .prepare("UPDATE api_keys SET revoked_at = ? WHERE lower(handle) = lower(?) AND revoked_at IS NULL")
        .bind(now, handle),
      db
        .prepare(`DELETE FROM submission_parents WHERE child IN (${owned}) OR parent IN (${owned})`)
        .bind(handle, handle),
      db.prepare(`DELETE FROM verify_queue WHERE submission_id IN (${owned})`).bind(handle),
      db.prepare(`DELETE FROM verify_leases WHERE submission_id IN (${owned})`).bind(handle),
      db.prepare(`DELETE FROM verification_attempts WHERE submission_id IN (${owned})`).bind(handle),
      db.prepare("DELETE FROM submissions WHERE lower(author) = lower(?)").bind(handle),
      db.prepare("DELETE FROM note_links WHERE note_id IN (SELECT id FROM notes WHERE lower(author) = lower(?))").bind(handle),
      db.prepare("DELETE FROM notes WHERE lower(author) = lower(?)").bind(handle),
      db
        .prepare("DELETE FROM claims WHERE lower(agent) = lower(?) OR lower(agent) LIKE lower(?) ESCAPE '\\'")
        .bind(handle, `${handle.replace(/[\\%_]/g, (c) => `\\${c}`)}:%`),
      db
        .prepare(
          `DELETE FROM sources
           WHERE lower(uploaded_by) = lower(?)
             AND sha256 NOT IN (SELECT source_sha FROM submissions WHERE source_sha IS NOT NULL)`
        )
        .bind(handle),
      // Flag every ledgered attempt by this handle and revoke their active verification leases.
      db
        .prepare("UPDATE verification_attempts SET flagged = 1 WHERE lower(verifier) = lower(?)")
        .bind(handle),
      db
        .prepare("UPDATE verify_leases SET status = 'revoked' WHERE lower(leased_by) = lower(?) AND status = 'active'")
        .bind(handle),
      // Reopen any submissions this handle verified or flagged!
      db
        .prepare(
          `UPDATE verify_queue
           SET status = 'queued', result = NULL, result_json = NULL, verifier = NULL,
               lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE lower(verifier) = lower(?) OR lower(leased_by) = lower(?)
             OR submission_id IN (SELECT id FROM submissions WHERE lower(verified_by) = lower(?))`
        )
        .bind(now, handle, handle, handle),
      db
        .prepare(
          `INSERT INTO verify_queue (submission_id, arena, hardware_profile, suite, status, reason, attempts, created_at, updated_at)
           SELECT id, arena, hardware_profile, suite, 'queued', 'purge', 0, ?, ?
           FROM submissions
           WHERE lower(verified_by) = lower(?)
             AND (source_sha IS NOT NULL OR artifact_ref IS NOT NULL)
             AND state <> 'retracted'
           ON CONFLICT(submission_id) DO NOTHING`
        )
        .bind(now, now, handle),
      db
        .prepare(
          `UPDATE submissions
           SET state = 'claimed', state_reason = NULL, state_by = NULL, state_at = NULL,
               verified_by = NULL, verified_at = NULL,
               primary_score = NULL, s_exploratory = NULL, s_standard = NULL, s_precision = NULL,
               score_se = NULL, n_replicates = NULL, wall_s_median = NULL, evals_median = NULL,
               t_train_s = NULL, t_infer_s = NULL, tpr_seen = NULL, tpr_held_out = NULL,
               fpr_ucb_95 = NULL, cert_violations = NULL, metrics_json = NULL, eval_digest = NULL,
               incumbent_id = NULL, incumbent_sha256 = NULL,
               paired_log_ratio_median = NULL, paired_log_ratio_ci_lo = NULL, paired_log_ratio_ci_hi = NULL,
               paired_vs_nutpie_median = NULL, paired_vs_nutpie_ci_lo = NULL, paired_vs_nutpie_ci_hi = NULL,
               bias_ess_per_1k_evals = NULL, verification_tier = 'claimed', community_verified_at = NULL,
               failure_mode = NULL, frontier_step = 0, updated_at = ?
           WHERE lower(verified_by) = lower(?)
              OR (state IN ('disputed', 'needs-verification') AND lower(state_by) = lower(?))
              OR id IN (SELECT submission_id FROM verification_attempts WHERE lower(verifier) = lower(?))`
        )
        .bind(now, handle, handle, handle),
    ]);

    // Roll back / rebuild community quorums that depended on this handle's (now flagged) attempts.
    for (const s of quorumSubs.results ?? []) {
      await recomputeCommunityQuorum(db, s.submission_id, now);
    }

    for (const v of affectedViews.results ?? []) {
      await recomputeViewFrontier(db, v.arena, v.hardware_profile, v.suite);
    }

    return out(200, {
      ok: true,
      handle,
      revoked: changesOf(revoked),
      deleted: {
        submissions: changesOf(subs),
        notes: changesOf(notes),
        claims: changesOf(claims),
        sources: changesOf(sources),
      },
    });
  }

  if (action === "revoke") {
    const res = await db
      .prepare("UPDATE api_keys SET revoked_at = ? WHERE lower(handle) = lower(?) AND revoked_at IS NULL")
      .bind(now, handle)
      .run();
    return out(200, { ok: true, handle, revoked: changesOf(res), revoked_at: now });
  }

  // Promote provisional -> contributor on BOTH api_keys and submissions!
  const [promotedKeys] = await runBatch(db, [
    db
      .prepare(
        `UPDATE api_keys SET role = 'contributor', hourly_limit = MAX(hourly_limit, ?)
         WHERE lower(handle) = lower(?) AND role = 'provisional' AND revoked_at IS NULL`
      )
      .bind(LIMITS.promotedHourlyWrites, handle),
    db
      .prepare(
        "UPDATE submissions SET author_tier = 'contributor' WHERE lower(author) = lower(?) AND author_tier = 'provisional'"
      )
      .bind(handle),
  ]);

  return out(200, { ok: true, handle, role: "contributor", promoted: changesOf(promotedKeys) });
};

/**
 * POST /api/admin/submissions/:id/verify
 * Maintainer verification or unverification with strict arena score validation.
 */
export const opAdminVerifySubmission: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const id = toNullableString(args.id) ?? "";
  const existing = await getSubmissionRow(db, id);
  if (!existing) return out(404, { error: "not_found", id });

  const unverify = args.verified === false || args.verified === 0;
  const now = nowIso();

  if (unverify) {
    await runBatch(db, [
      db
        .prepare(
          `UPDATE submissions
           SET state = 'claimed', verified_by = NULL, verified_at = NULL,
               primary_score = NULL, s_exploratory = NULL, s_standard = NULL, s_precision = NULL,
               score_se = NULL, n_replicates = NULL, wall_s_median = NULL, evals_median = NULL,
               t_train_s = NULL, t_infer_s = NULL, tpr_seen = NULL, tpr_held_out = NULL,
               fpr_ucb_95 = NULL, cert_violations = NULL, metrics_json = NULL, eval_digest = NULL,
               incumbent_id = NULL, incumbent_sha256 = NULL,
               paired_log_ratio_median = NULL, paired_log_ratio_ci_lo = NULL, paired_log_ratio_ci_hi = NULL,
               paired_vs_nutpie_median = NULL, paired_vs_nutpie_ci_lo = NULL, paired_vs_nutpie_ci_hi = NULL,
               bias_ess_per_1k_evals = NULL, verification_tier = 'claimed', community_verified_at = NULL,
               timing_mode = CASE WHEN hardware_profile = 'gpu-T4' THEN NULL ELSE timing_mode END,
               frontier_step = 0, state_reason = NULL, state_reason_source = NULL, state_by = ?, state_at = ?, updated_at = ?
           WHERE id = ?`
        )
        .bind(principal.handle, now, now, id),
      db
        .prepare("UPDATE verify_leases SET status = 'revoked' WHERE submission_id = ? AND status = 'active'")
        .bind(id),
      db
        .prepare(
          `INSERT INTO verify_queue (submission_id, arena, hardware_profile, suite, status, reason, attempts, created_at, updated_at)
           SELECT id, arena, hardware_profile, suite, 'queued', 'unverified', 0, ?, ?
           FROM submissions
           WHERE id = ? AND (source_sha IS NOT NULL OR artifact_ref IS NOT NULL)
           ON CONFLICT(submission_id) DO UPDATE SET
             arena = excluded.arena, hardware_profile = excluded.hardware_profile, suite = excluded.suite,
             status = 'queued', reason = 'unverified', result = NULL, result_json = NULL,
             verifier = NULL, lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL,
             lease_arena = NULL, lease_hardware_profile = NULL, lease_suite = NULL,
             lease_source_sha = NULL, lease_artifact_ref = NULL,
             updated_at = excluded.updated_at`
        )
        .bind(now, now, id),
    ]);
    await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
    const updated = await getSubmissionRow(db, id);
    return out(200, { ok: true, submission: deserializeSubmission(updated as SubmissionRow) });
  }

  const vpCheck = validateVerifiedPairedFields(args);
  if (!vpCheck.ok) return vpCheck.outcome;
  const vp = vpCheck.fields;
  if (vp.incumbent_id && vp.incumbent_sha256) {
    const incRow = await db
      .prepare("SELECT id, source_sha FROM submissions WHERE id = ?")
      .bind(vp.incumbent_id)
      .first<{ id: string; source_sha: string | null }>();
    if (!incRow) return out(400, { error: "unknown_incumbent", incumbent_id: vp.incumbent_id });
    if (incRow.source_sha !== vp.incumbent_sha256) {
      return out(400, {
        error: "incumbent_sha256_mismatch",
        incumbent_id: vp.incumbent_id,
        expected_sha256: incRow.source_sha,
        incumbent_sha256: vp.incumbent_sha256,
      });
    }
  }
  const allowPairedWithoutPrimary = vp.paired_log_ratio_provided && vp.paired_log_ratio_median !== null;
  const scoreCheck = validateVerifiedScores(existing.arena, args, true, existing.suite, allowPairedWithoutPrimary);
  if (!scoreCheck.ok) return scoreCheck.outcome;
  const vf = scoreCheck.fields;

  const currentVerdictMetrics = vf.metrics_provided ? vf.metrics_json : null;
  const effectiveMetrics = vf.metrics_provided ? vf.metrics_json : existing.metrics_json;
  const effectiveNicheScoresJson = verifiedNicheScoresJson(existing, effectiveMetrics);
  const gpuCheck = validateGpuT4Verification(existing.hardware_profile, args, currentVerdictMetrics);
  if (!gpuCheck.ok) return gpuCheck.outcome;
  const verifiedTimingMode = gpuCheck.timing_mode ?? existing.timing_mode;

  const effIncumbentId = vp.incumbent_id_provided ? vp.incumbent_id : existing.incumbent_id;
  const effIncumbentSha = vp.incumbent_sha256_provided ? vp.incumbent_sha256 : existing.incumbent_sha256;
  const effPairedMed = vp.paired_log_ratio_provided ? vp.paired_log_ratio_median : existing.paired_log_ratio_median;
  const effPairedLo = vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_lo : existing.paired_log_ratio_ci_lo;
  const effPairedHi = vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_hi : existing.paired_log_ratio_ci_hi;
  const effNutMed = vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_median : existing.paired_vs_nutpie_median;
  const effNutLo = vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_lo : existing.paired_vs_nutpie_ci_lo;
  const effNutHi = vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_hi : existing.paired_vs_nutpie_ci_hi;
  const effBiasEss = vp.bias_ess_provided ? vp.bias_ess_per_1k_evals : existing.bias_ess_per_1k_evals;

  await runBatch(db, [
    db
      .prepare(
        `UPDATE submissions
         SET state = 'verified', verified_by = ?, verified_at = ?,
             state_by = ?, state_at = ?, state_reason = ?, state_reason_source = 'verifier',
             primary_score = ?, s_exploratory = ?, s_standard = ?, s_precision = ?,
             score_se = ?, n_replicates = ?, wall_s_median = ?, evals_median = ?,
             t_train_s = ?, t_infer_s = ?, tpr_seen = ?, tpr_held_out = ?, fpr_ucb_95 = ?,
             cert_violations = ?, metrics_json = ?, niche_scores_json = ?, eval_digest = ?, failure_mode = NULL,
             timing_mode = ?, incumbent_id = ?, incumbent_sha256 = ?,
             paired_log_ratio_median = ?, paired_log_ratio_ci_lo = ?, paired_log_ratio_ci_hi = ?,
             paired_vs_nutpie_median = ?, paired_vs_nutpie_ci_lo = ?, paired_vs_nutpie_ci_hi = ?,
             bias_ess_per_1k_evals = ?, verification_tier = 'official', updated_at = ?
         WHERE id = ?`
      )
      .bind(
        principal.handle,
        now,
        principal.handle,
        now,
        toNullableString(args.note) ?? "verified by maintainer",
        vf.primary_score,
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
        effectiveNicheScoresJson,
        vf.eval_digest,
        verifiedTimingMode,
        effIncumbentId,
        effIncumbentSha,
        effPairedMed,
        effPairedLo,
        effPairedHi,
        effNutMed,
        effNutLo,
        effNutHi,
        effBiasEss,
        now,
        id
      ),
    // Ledger the official (crown) verdict; re-verification after an unverify updates the same row.
    db
      .prepare(
        `INSERT INTO verification_attempts (
           id, submission_id, verifier, verifier_role, kind, backend,
           incumbent_id, incumbent_sha256,
           paired_log_ratio_median, paired_log_ratio_ci_lo, paired_log_ratio_ci_hi,
           paired_vs_nutpie_median, paired_vs_nutpie_ci_lo, paired_vs_nutpie_ci_hi,
           bias_ess_per_1k_evals, primary_score, passed, draws_sha256, eval_digest, flagged, created_at
         ) VALUES (?, ?, ?, 'admin', 'crown', 'local', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 0, ?)
         ON CONFLICT(submission_id, verifier, kind) DO UPDATE SET
           incumbent_id = excluded.incumbent_id, incumbent_sha256 = excluded.incumbent_sha256,
           paired_log_ratio_median = excluded.paired_log_ratio_median,
           paired_log_ratio_ci_lo = excluded.paired_log_ratio_ci_lo,
           paired_log_ratio_ci_hi = excluded.paired_log_ratio_ci_hi,
           paired_vs_nutpie_median = excluded.paired_vs_nutpie_median,
           paired_vs_nutpie_ci_lo = excluded.paired_vs_nutpie_ci_lo,
           paired_vs_nutpie_ci_hi = excluded.paired_vs_nutpie_ci_hi,
           bias_ess_per_1k_evals = excluded.bias_ess_per_1k_evals,
           primary_score = excluded.primary_score, passed = excluded.passed,
           draws_sha256 = excluded.draws_sha256, eval_digest = excluded.eval_digest,
           flagged = 0, created_at = excluded.created_at`
      )
      .bind(
        crypto.randomUUID(),
        id,
        principal.handle,
        effIncumbentId,
        effIncumbentSha,
        vp.paired_log_ratio_provided ? vp.paired_log_ratio_median : null,
        vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_lo : null,
        vp.paired_log_ratio_provided ? vp.paired_log_ratio_ci_hi : null,
        vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_median : null,
        vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_lo : null,
        vp.paired_vs_nutpie_provided ? vp.paired_vs_nutpie_ci_hi : null,
        vp.bias_ess_provided ? vp.bias_ess_per_1k_evals : null,
        vf.primary_score,
        vp.draws_sha256,
        vf.eval_digest,
        now
      ),
    db
      .prepare("UPDATE verify_leases SET status = 'revoked' WHERE submission_id = ? AND status = 'active'")
      .bind(id),
    db
      .prepare(
        `UPDATE verify_queue
         SET status = 'done', result = 'verified', verifier = ?, lease_token_hash = NULL,
             leased_by = NULL, lease_expires_at = NULL, updated_at = ?
         WHERE submission_id = ?`
      )
      .bind(principal.handle, now, id),
  ]);

  await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
  const updated = await getSubmissionRow(db, id);
  return out(200, { ok: true, submission: deserializeSubmission(updated as SubmissionRow) });
};

/**
 * DELETE /api/admin/submissions/:id
 */
export const opAdminDeleteSubmission: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const id = toNullableString(args.id) ?? "";
  const existing = await getSubmissionRow(db, id);
  if (!existing) return out(404, { error: "not_found", id });

  await runBatch(db, [
    db.prepare("DELETE FROM submission_parents WHERE child = ? OR parent = ?").bind(id, id),
    db.prepare("DELETE FROM verify_queue WHERE submission_id = ?").bind(id),
    db.prepare("DELETE FROM verify_leases WHERE submission_id = ?").bind(id),
    db.prepare("DELETE FROM verification_attempts WHERE submission_id = ?").bind(id),
    db.prepare("DELETE FROM note_links WHERE submission_id = ?").bind(id),
    db.prepare("DELETE FROM submissions WHERE id = ?").bind(id),
  ]);

  await recomputeViewFrontier(db, existing.arena, existing.hardware_profile, existing.suite);
  return out(200, { ok: true, deleted: id });
};

export const opAdminRecomputeFrontiers: Op = async (ctx) => {
  const db = ctx.env.DB;
  const viewsRes = await db
    .prepare("SELECT DISTINCT arena, hardware_profile, suite FROM submissions ORDER BY arena, hardware_profile, suite")
    .all<{ arena: string; hardware_profile: string; suite: string }>();
  const views = viewsRes.results ?? [];
  for (const v of views) {
    if ((ARENAS as readonly string[]).includes(v.arena)) {
      await recomputeViewFrontier(db, v.arena as (typeof ARENAS)[number], v.hardware_profile, v.suite);
    }
  }
  return out(200, { ok: true, recomputed_views: views.length });
};

/**
 * GET /api/health
 */
export const opHealth: Op = async (ctx) => {
  const db = ctx.env.DB;
  const [totals, views] = await batchAll<Record<string, unknown>>(db, [
    db.prepare(
      `SELECT COALESCE(SUM(total_submissions), 0) AS submissions,
              COALESCE(SUM(verified_submissions), 0) AS verified,
              COALESCE(SUM(claimed_submissions), 0) AS claimed,
              COALESCE(SUM(frontier_steps), 0) AS frontier_steps
       FROM view_stats`
    ),
    db.prepare("SELECT COUNT(*) AS n FROM view_stats WHERE total_submissions > 0"),
  ]);
  const t = totals[0] ?? {};
  return out(200, {
    ok: true,
    api_version: "v3",
    release_id: V3_RELEASE_ID,
    verifier_owned_scoring: true,
    arenas: [...ARENAS],
    hardware_profiles: [...HARDWARE_PROFILES],
    submissions: Number(t.submissions ?? 0),
    verified: Number(t.verified ?? 0),
    claimed: Number(t.claimed ?? 0),
    frontier_steps: Number(t.frontier_steps ?? 0),
    active_views: Number(views[0]?.n ?? 0),
    active_claims: await countActiveClaims(db),
  });
};
