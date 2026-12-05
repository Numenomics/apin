// Task claim leases scoped cleanly to v3 (arena, hardware_profile?, suite?).

import type { AuthPrincipal, ClaimRow, Op } from "../types.ts";
import { ARENAS, HARDWARE_PROFILES, ID_RULE, LIMITS, SIMPLE_ID_RE, VALID_CLAIM_PATCH_STATUSES } from "../config.ts";
import { badIdentifier, changesOf, out, toNullableString, tooLongField } from "../utils.ts";
import { ARENA_SET, queryActiveClaims } from "../db.ts";

const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);

export function claimOwnedBy(agentField: string, handle: string): boolean {
  return agentField === handle || agentField.startsWith(`${handle}:`);
}

function claimOwnerSql(principal: AuthPrincipal): { sql: string; params: unknown[] } {
  if (principal.role === "admin") return { sql: "1 = 1", params: [] };
  const prefix = `${principal.handle}:`;
  return { sql: "(agent = ? OR substr(agent, 1, ?) = ?)", params: [principal.handle, prefix.length, prefix] };
}

export const opCreateClaim: Op = async (ctx, payload) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const task_id = toNullableString(payload.task_id);
  const arena = toNullableString(payload.arena);
  const rawAgent = toNullableString(payload.agent) ?? principal.handle;

  if (!task_id || !arena) {
    return out(400, { error: "missing_required_fields", required: ["task_id", "arena"] });
  }
  if (!ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const hardwareProfile = toNullableString(payload.hardware_profile ?? payload.profile);
  if (hardwareProfile && !PROFILE_SET.has(hardwareProfile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(payload.suite);
  if (suite && !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }
  const badId = badIdentifier(payload, ["task_id"]);
  if (badId) return badId;

  const tooLong = tooLongField(payload, { summary: LIMITS.reasonChars, agent: LIMITS.shortFieldChars });
  if (tooLong) return out(400, { error: "field_too_long", ...tooLong });

  const agent =
    principal.role === "admin"
      ? rawAgent
      : claimOwnedBy(rawAgent, principal.handle)
        ? rawAgent
        : `${principal.handle}:${rawAgent}`;

  const nowMs = Date.now();
  const now = new Date(nowMs).toISOString();
  const ttlRaw = payload.ttl_minutes === undefined ? 60 : Number(payload.ttl_minutes);
  if (!Number.isFinite(ttlRaw) || ttlRaw <= 0) {
    return out(400, { error: "invalid_ttl_minutes" });
  }
  const ttlMinutes = Math.min(ttlRaw, principal.role === "admin" ? 1440 : 240);
  const force = payload.force === true;

  if (force) {
    const own = claimOwnerSql(principal);
    await db
      .prepare(`UPDATE claims SET status = 'abandoned' WHERE task_id = ? AND status = 'active' AND expires_at > ? AND ${own.sql}`)
      .bind(task_id, now, ...own.params)
      .run();
  }

  const id = toNullableString(payload.id) ?? crypto.randomUUID();
  const expiresAt = new Date(nowMs + ttlMinutes * 60_000).toISOString();
  const summary = toNullableString(payload.summary);

  const res = await db
    .prepare(
      `INSERT INTO claims (id, task_id, arena, hardware_profile, suite, agent, summary, status, expires_at, created_at)
       SELECT ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?
       WHERE NOT EXISTS (SELECT 1 FROM claims WHERE task_id = ? AND status = 'active' AND expires_at > ?)`
    )
    .bind(id, task_id, arena, hardwareProfile, suite, agent, summary, expiresAt, now, task_id, now)
    .run();

  if (changesOf(res) === 0) {
    const existing = await db
      .prepare("SELECT * FROM claims WHERE task_id = ? AND status = 'active' AND expires_at > ? ORDER BY created_at DESC LIMIT 1")
      .bind(task_id, now)
      .first<ClaimRow>();
    return force
      ? out(403, { error: "forbidden_force_claim", existing_claim: existing })
      : out(409, { error: "already_claimed", existing_claim: existing });
  }

  const claim = await db.prepare("SELECT * FROM claims WHERE id = ?").bind(id).first<ClaimRow>();
  return out(201, { ok: true, claim });
};

export const opPatchClaim: Op = async (ctx, payload) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const claimId = toNullableString(payload.id) ?? "";
  const statusVal = toNullableString(payload.status);
  if (!statusVal || !VALID_CLAIM_PATCH_STATUSES.has(statusVal)) {
    return out(400, { error: "invalid_status", allowed: ["done", "abandoned"] });
  }

  const own = claimOwnerSql(principal);
  const hasSummary = payload.summary !== undefined;
  const res = await db
    .prepare(`UPDATE claims SET status = ?, summary = CASE WHEN ? THEN ? ELSE summary END WHERE id = ? AND ${own.sql}`)
    .bind(statusVal, hasSummary ? 1 : 0, hasSummary ? toNullableString(payload.summary) : null, claimId, ...own.params)
    .run();

  if (changesOf(res) === 0) {
    const existing = await db.prepare("SELECT agent FROM claims WHERE id = ?").bind(claimId).first<{ agent: string }>();
    if (!existing) return out(404, { error: "not_found" });
    return out(403, { error: "forbidden_claim_owner", owner: existing.agent });
  }

  const updated = await db.prepare("SELECT * FROM claims WHERE id = ?").bind(claimId).first<ClaimRow>();
  return out(200, { ok: true, claim: updated });
};

export const opListClaims: Op = async (ctx, args) => {
  const arena = toNullableString(args.arena);
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const hardware_profile = toNullableString(args.hardware_profile ?? args.profile);
  if (hardware_profile && !PROFILE_SET.has(hardware_profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(args.suite);
  const claims = await queryActiveClaims(ctx.env.DB, { arena, hardware_profile, suite });
  return out(200, { claims, count: claims.length });
};
