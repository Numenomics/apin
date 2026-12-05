// Contributor registration, API key management, handle moderation and health check.

import type { ApiKeyRow, AuthPrincipal, NodeRow, Op, Role } from "../types.ts";
import {
  HANDLE_RULE,
  LIMITS,
  REAL_GATE,
  RESERVED_HANDLES,
  STEP_BASE,
  STEP_MARGIN,
  VALID_ROLES,
} from "../config.ts";
import {
  badIdentifier,
  changesOf,
  envLimit,
  nowIso,
  out,
  randomToken,
  sanitizeHandle,
  sha256Hex,
  timingSafeEqual,
  toFiniteInt,
  toNullableString,
  tooLongField,
  utcDay,
} from "../utils.ts";
import { bumpCounter } from "../auth.ts";
import type { VerdictColumn } from "../db.ts";
import {
  batchAll,
  countActiveClaims,
  deserializeNode,
  GATE_BY,
  getNodeRow,
  parseModelList,
  parseVerdict,
  passingVerdictRefusal,
  runBatch,
  settleStepsStmts,
  SQL_CLEAR_VERDICT,
  stepSelfStmt,
  VERDICT_COLUMNS,
  VERDICT_STORED_COLUMNS,
} from "../db.ts";

// ---------------------------------------------------------------------------
// Registration and maintainer operations
// ---------------------------------------------------------------------------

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
    if (!expected || !timingSafeEqual(invite, expected)) return out(403, { error: "invalid_invite_code" });
    role = "contributor";
    hourlyLimit = LIMITS.invitedHourlyWrites;
  }

  // Caps before any write that could be abused: per hashed IP first, then global.
  const day = utcDay();
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const salt = env.FLYWHEEL_IP_SALT ?? "apin-flywheel";
  const ipHash = (await sha256Hex(`${salt}|${day}|${ip}`)).slice(0, 32);
  const perIp = envLimit(env.FLYWHEEL_REGISTRATIONS_PER_IP_PER_DAY, LIMITS.registrationsPerIpPerDay);
  const ipCount = await bumpCounter(env.DB, `reg-ip:${ipHash}`, day);
  if (ipCount > perIp) return out(429, { error: "registration_ip_cap", limit: perIp, retry_after: "tomorrow (UTC)" });
  const global = envLimit(env.FLYWHEEL_REGISTRATIONS_PER_DAY, LIMITS.registrationsPerDay);
  const globalCount = await bumpCounter(env.DB, "reg-global", day);
  if (globalCount > global) return out(429, { error: "registration_daily_cap", limit: global });

  const id = crypto.randomUUID();
  const token = randomToken("apfw_");
  const keyHash = await sha256Hex(token);
  const now = nowIso();
  // Atomic: a handle is taken if any key (even revoked) or any trial author already uses it.
  const res = await env.DB
    .prepare(
      `INSERT INTO api_keys (id, key_hash, handle, role, hourly_limit, revoked_at, created_at, agent, model)
       SELECT ?, ?, ?, ?, ?, NULL, ?, ?, ?
       WHERE NOT EXISTS (SELECT 1 FROM api_keys WHERE lower(handle) = lower(?))
         AND NOT EXISTS (SELECT 1 FROM nodes WHERE lower(author) = lower(?))`
    )
    .bind(
      id, keyHash, handle, role, hourlyLimit, now,
      toNullableString(payload.agent), toNullableString(payload.model), handle, handle
    )
    .run();
  if (changesOf(res) === 0) return out(409, { error: "handle_already_registered", handle });

  // Old counter buckets are no longer needed (hourly and daily buckets share this table).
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
  if (!Number.isFinite(limitRaw) || limitRaw < 1 || limitRaw > 10000) {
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
  const existing = await ctx.env.DB.prepare("SELECT id FROM api_keys WHERE id = ?").bind(keyId).first<{ id: string }>();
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
    // Revoke every key of the handle and delete everything it posted, in one batch (one
    // transaction), which ends by recomputing the steps of every lane it changed.
    const owned = "SELECT id FROM nodes WHERE lower(author) = lower(?)";
    const [revoked, , , nodes, notes, claims, sources] = await runBatch(db, [
      db.prepare("UPDATE api_keys SET revoked_at = ? WHERE lower(handle) = lower(?) AND revoked_at IS NULL").bind(now, handle),
      db.prepare(`DELETE FROM node_parents WHERE child IN (${owned}) OR parent IN (${owned})`).bind(handle, handle),
      db.prepare(`DELETE FROM verify_queue WHERE node_id IN (${owned})`).bind(handle),
      db.prepare("DELETE FROM nodes WHERE lower(author) = lower(?)").bind(handle),
      db.prepare("DELETE FROM notes WHERE lower(author) = lower(?)").bind(handle),
      db
        .prepare("DELETE FROM claims WHERE lower(agent) = lower(?) OR lower(agent) LIKE lower(?) ESCAPE '\\'")
        .bind(handle, `${handle.replace(/[\\%_]/g, (c) => `\\${c}`)}:%`),
      db
        .prepare(
          "DELETE FROM sources WHERE lower(uploaded_by) = lower(?) AND sha256 NOT IN (SELECT source_sha FROM nodes WHERE source_sha IS NOT NULL)"
        )
        .bind(handle),
      // Lease results this handle posted on others' trials are reopened, not trusted.
      db
        .prepare(
          `UPDATE nodes SET state = 'unverified', state_reason = NULL, state_by = NULL, state_at = NULL
           WHERE state IN ('replicated', 'disputed', 'needs-replication') AND lower(state_by) = lower(?)`
        )
        .bind(handle),
      // Their queue items are queued again, and so is the item of every trial whose stored gate
      // result the handle posted (real_gate_by), whoever flagged or reran the trial since: the
      // next statement clears that result, and a verifier must be able to lease the trial to
      // run the gate again.
      db
        .prepare(
          `UPDATE verify_queue SET status = 'queued', result = NULL, result_json = NULL, verifier = NULL,
             lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE lower(verifier) = lower(?) OR lower(leased_by) = lower(?)
             OR node_id IN (SELECT id FROM nodes WHERE lower(${GATE_BY}) = lower(?))`
        )
        .bind(now, handle, handle, handle),
      // A trial with source whose verdict the handle posted but that has no queue item (a
      // maintainer's seeded verdict, say) gets one, so it can be verified again.
      db
        .prepare(
          `INSERT INTO verify_queue (node_id, lane, status, reason, attempts, created_at, updated_at)
           SELECT n.id, n.lane, 'queued', 'purge', 0, ?, ? FROM nodes AS n
           WHERE lower(n.${GATE_BY}) = lower(?) AND n.source_sha IS NOT NULL AND n.state <> 'retracted'
           ON CONFLICT(node_id) DO NOTHING`
        )
        .bind(now, now, handle),
      // The verdicts the handle posted go (verified_speedup and every gate with them), so a
      // purged verifier cannot leave a frontier behind, even on a trial a maintainer marked
      // verified since without posting a verdict of their own (that keeps the verifier's name).
      // Those trials are reviewed again: unverified, and queued above. Another handle's verdict
      // stays (a maintainer's own verdict, say).
      db
        .prepare(
          `UPDATE nodes SET ${SQL_CLEAR_VERDICT}, verified = 0,
             state = CASE WHEN state IN ('verified', 'replicated', 'disputed', 'needs-replication') THEN 'unverified' ELSE state END,
             state_reason = CASE WHEN state IN ('verified', 'replicated', 'disputed', 'needs-replication') THEN NULL ELSE state_reason END
           WHERE lower(${GATE_BY}) = lower(?)`
        )
        .bind(handle),
      ...settleStepsStmts(db),
    ]);
    return out(200, {
      ok: true,
      handle,
      revoked: changesOf(revoked),
      deleted: {
        nodes: changesOf(nodes),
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
  const res = await db
    .prepare(
      `UPDATE api_keys SET role = 'contributor', hourly_limit = MAX(hourly_limit, ?)
       WHERE lower(handle) = lower(?) AND role = 'provisional' AND revoked_at IS NULL`
    )
    .bind(LIMITS.promotedHourlyWrites, handle)
    .run();
  await db
    .prepare("UPDATE nodes SET author_tier = 'contributor' WHERE lower(author) = lower(?) AND author_tier = 'provisional'")
    .bind(handle)
    .run();
  return out(200, { ok: true, handle, role: "contributor", promoted: changesOf(res) });
};

export const opAdminVerifyNode: Op = async (ctx, payload) => {
  const db = ctx.env.DB;
  const nodeId = toNullableString(payload.id) ?? "";
  const existing = await getNodeRow(db, nodeId);
  if (!existing) return out(404, { error: "not_found" });
  const verified = payload.verified === false || payload.verified === 0 ? 0 : 1;
  // A maintainer may set or clear any verdict field; a field left out keeps its stored value.
  const gate = parseVerdict(payload, false);
  if ("status" in gate) return gate;
  const kept = existing as unknown as Record<string, unknown>;
  // A request that sends any verdict field replaces the whole verdict under the maintainer's
  // name (fields it leaves out are cleared), so no verdict mixes evidence of two posters and a
  // purge of either removes what it posted. A state-only request (no verdict field) keeps the
  // stored verdict and its poster.
  const verdictGiven = VERDICT_COLUMNS.some((c) => c in gate.fields);
  const gateValues = VERDICT_COLUMNS.map((c) => (verdictGiven ? gate.fields[c] : kept[c]) ?? null);
  const merged = Object.fromEntries(VERDICT_COLUMNS.map((c, i) => [c, gateValues[i]])) as Record<VerdictColumn, unknown>;
  if (typeof merged.real_stan_passed === "number" && typeof merged.real_stan_total === "number"
      && merged.real_stan_passed > merged.real_stan_total) {
    return out(400, { error: "invalid_real_gate", detail: "real_stan_passed must not exceed real_stan_total" });
  }
  // The merged verdict must still be one record: its model list matches its count and gate.
  if (merged.real_models_passed !== null) {
    const models = parseModelList(merged.real_models_passed as string) ?? [];
    const required: readonly string[] = REAL_GATE.requiredModels;
    if ((typeof merged.real_stan_passed === "number" && models.length !== merged.real_stan_passed)
        || (merged.real_gate === REAL_GATE.id && !models.every((m) => required.includes(m)))) {
      return out(400, { error: "invalid_real_gate", detail: "real_models_passed must name exactly the real_stan_passed required models" });
    }
  }
  const state = verified ? "verified" : (existing.state === "verified" ? "unverified" : existing.state ?? "unverified");
  const handle = (ctx.principal as AuthPrincipal).handle;
  const gateBy = !verdictGiven
    ? existing.real_gate_by ?? null
    : gateValues.some((v) => v !== null) ? handle : null;
  const now = nowIso();
  // Preserve existing state_by/state_at when the request changes neither verified, state, nor verdict (S16).
  const stateUnchanged =
    !verdictGiven && verified === Number(existing.verified ?? 0) && state === (existing.state ?? "unverified");
  const nextStateBy = stateUnchanged ? (existing.state_by ?? handle) : handle;
  const nextStateAt = stateUnchanged ? (existing.state_at ?? now) : now;
  // Guarded on what this request read: the subject (source, lane, yardstick), the state and the
  // stored verdict. A write in between (a new source that cleared the verdict, a verifier's
  // result, a purge) makes the update a no-op and the request 409, so a verdict read before it
  // is never copied back onto a changed trial. The queue item closes in the same transaction,
  // only when the update landed.
  const guardCols = ["source_sha", "lane", "yardstick", "state", "verified", ...VERDICT_STORED_COLUMNS];
  const [changed] = await runBatch(db, [
    db
      .prepare(
        `UPDATE nodes SET verified = ?, state = ?, state_by = ?, state_at = ?,
           ${VERDICT_STORED_COLUMNS.map((c) => `${c} = ?`).join(", ")}
         WHERE id = ? AND ${guardCols.map((c) => `${c} IS ?`).join(" AND ")}
         RETURNING id`
      )
      .bind(verified, state, nextStateBy, nextStateAt, ...gateValues, gateBy, nodeId, ...guardCols.map((c) => kept[c] ?? null)),
    // The queue follows in the same transaction, conditioned on `changes() > 0` so a 409-rejected
    // optimistic update can NEVER touch or erase valid queue diagnostics even within the same ms (S17):
    //   - Any committed verdict replacement (verdictGiven, regardless of verified=0/1) clears stale
    //     verify_queue.result_json/verifier so superseded diagnostics never mix with the new verdict (S12/S14).
    //   - A state-only approval (verified=1, !verdictGiven) preserves an already-done verifier result_json
    //     and only closes pending/leased queue items.
    //   - Taking an approval back (verified=0, state='unverified') requeues the trial and clears stale diagnostics.
    verified
      ? (verdictGiven
          ? db
              .prepare(
                `UPDATE verify_queue SET status = 'done', result = 'verified', result_json = NULL, verifier = NULL,
                   lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
                 WHERE node_id = ? AND changes() > 0`
              )
              .bind(now, nodeId)
          : db
              .prepare(
                `UPDATE verify_queue SET status = 'done', result = 'verified', lease_token_hash = NULL, leased_by = NULL,
                   lease_expires_at = NULL, updated_at = ?
                 WHERE node_id = ? AND status <> 'done' AND changes() > 0`
              )
              .bind(now, nodeId))
      : (state === "unverified"
          ? db
              .prepare(
                `INSERT INTO verify_queue (node_id, lane, status, reason, attempts, created_at, updated_at)
                 SELECT id, lane, 'queued', 'unverified', 0, ?, ? FROM nodes AS w
                 WHERE w.id = ? AND w.source_sha IS NOT NULL AND w.state = 'unverified' AND changes() > 0
                 ON CONFLICT(node_id) DO UPDATE SET status = 'queued', reason = excluded.reason, lane = excluded.lane,
                   result = NULL, result_json = NULL, verifier = NULL, lease_token_hash = NULL, leased_by = NULL,
                   lease_expires_at = NULL, updated_at = excluded.updated_at`
              )
              .bind(now, now, nodeId)
          : (verdictGiven
              ? db
                  .prepare(
                    `UPDATE verify_queue SET result_json = NULL, verifier = NULL, updated_at = ?
                     WHERE node_id = ? AND changes() > 0`
                  )
                  .bind(now, nodeId)
              : db.prepare("SELECT 1 WHERE 0"))),
    ...settleStepsStmts(db),
  ]);
  if ((changed?.results ?? []).length === 0) {
    return out(409, { error: "subject_changed", detail: "the trial changed while this request ran (source, lane, yardstick, state or verdict); read it again" });
  }
  const updated = await getNodeRow(db, nodeId);
  return out(200, { ok: true, node: updated ? deserializeNode(updated) : null });
};

export const opAdminDeleteNode: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const nodeId = toNullableString(args.id) ?? "";
  const existing = await getNodeRow(db, nodeId);
  if (!existing) return out(404, { error: "not_found" });
  await runBatch(db, [
    db.prepare("DELETE FROM nodes WHERE id = ?").bind(nodeId),
    db.prepare("DELETE FROM node_parents WHERE child = ? OR parent = ?").bind(nodeId, nodeId),
    db.prepare("DELETE FROM verify_queue WHERE node_id = ?").bind(nodeId),
    ...settleStepsStmts(db),
  ]);
  return out(200, { ok: true, deleted: nodeId });
};

export const opHealth: Op = async (ctx) => {
  const db = ctx.env.DB;
  const [totals, lanes] = await batchAll<Record<string, unknown>>(db, [
    db.prepare("SELECT COALESCE(SUM(trials), 0) AS n FROM lane_stats"),
    db.prepare("SELECT lane FROM lane_stats WHERE trials > 0 ORDER BY lane LIMIT ?").bind(LIMITS.overviewLanes),
  ]);
  return out(200, {
    ok: true,
    nodes: Number(totals[0]?.n ?? 0),
    active_claims: await countActiveClaims(db),
    lanes: lanes.map((r) => String(r.lane)),
    real_gate: REAL_GATE.id,
    real_gate_required: REAL_GATE.required,
    real_gate_models: [...REAL_GATE.requiredModels],
    yardstick: REAL_GATE.yardstick,
    step_margin: STEP_MARGIN,
    step_base: STEP_BASE,
    verifier_owned_scoring: true,
    v2_lanes: [...REAL_GATE.allLanes],
    v2_algo_lanes: [...REAL_GATE.algoLanes],
  });
};

