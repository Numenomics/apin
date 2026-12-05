// Verification queue: listing, lease claim and verdict submission.

import type { AuthPrincipal, NodeRecord, NodeRow, Op, Outcome, QueueRow } from "../types.ts";
import { LIMITS, REAL_GATE, RESULT_WRITABLE_STATES, REVIEW_RESULT_STATES } from "../config.ts";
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
  toFiniteInt,
  toNullableString,
  tooLongField,
  utf8Length,
} from "../utils.ts";
import {
  deserializeNode,
  GATE_BY,
  getNodeRow,
  parseVerdict,
  passingVerdictRefusal,
  runBatch,
  settleStepsStmts,
  SQL_QUEUE_ORDER,
  SQL_QUEUE_WORTH,
  stepSelfStmt,
  VERDICT_COLUMNS,
  VERDICT_STORED_COLUMNS,
} from "../db.ts";

// ---------------------------------------------------------------------------
// Verification queue
// ---------------------------------------------------------------------------

export function publicQueueFields(row: QueueRow) {
  const now = nowIso();
  return {
    node_id: row.node_id,
    lane: row.lane,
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

export function queueNodeSummary(n: NodeRecord) {
  return {
    id: n.id,
    lane: n.lane,
    run_id: n.run_id,
    trial_id: n.trial_id,
    title: n.title,
    author: n.author,
    author_tier: n.author_tier,
    agent_model: n.agent_model,
    decision: n.decision,
    soft_min_eff: n.soft_min_eff,
    claimed_speedup: n.claimed_speedup,
    verified_speedup: n.verified_speedup,
    yardstick: n.yardstick,
    dims: n.dims,
    state: n.state,
    has_source: n.has_source,
    code_sha: n.code_sha,
  };
}

export const opVerifyQueue: Op = async (ctx, args) => {
  const status = toNullableString(args.status) ?? "open";
  const statuses = status === "open" ? ["queued", "leased"] : status === "all" ? ["queued", "leased", "done"] : [status];
  if (!statuses.every((s) => ["queued", "leased", "done"].includes(s))) {
    return out(400, { error: "invalid_status", allowed: ["open", "queued", "leased", "done", "all"] });
  }
  const lane = toNullableString(args.lane);
  const limit = clampLimit(args.limit, 50, LIMITS.queueLimitMax);
  const params: unknown[] = [...statuses];
  let laneClause = "";
  if (lane) {
    laneClause = " AND q.lane = ?";
    params.push(lane);
  }
  const res = await ctx.env.DB
    .prepare(
      `SELECT q.*, n.* , q.lane AS q_lane, q.created_at AS q_created_at, q.updated_at AS q_updated_at
       FROM verify_queue q JOIN nodes n ON n.id = q.node_id
       WHERE q.status IN (${placeholders(statuses.length)}) AND ${SQL_QUEUE_WORTH}${laneClause}
       ORDER BY ${SQL_QUEUE_ORDER} LIMIT ?`
    )
    .bind(...params, limit)
    .all<NodeRow & QueueRow & { q_lane: string; q_created_at: string; q_updated_at: string }>();
  const items = (res.results ?? []).map((r) => ({
    ...publicQueueFields({ ...r, lane: r.q_lane, created_at: r.q_created_at, updated_at: r.q_updated_at }),
    node: queueNodeSummary(deserializeNode(r)),
  }));
  return out(200, { items, count: items.length });
};

/** Verification needs a contributor (invited or promoted) or maintainer token. */
export function verifierTierRefusal(principal: AuthPrincipal): Outcome | null {
  return principal.role === "provisional"
    ? out(403, { error: "forbidden_tier", detail: "verification needs a contributor token (invite code or maintainer promotion)" })
    : null;
}

export const opVerifyClaim: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const refused = verifierTierRefusal(principal);
  if (refused) return refused;
  const lane = toNullableString(args.lane);
  const nodeId = toNullableString(args.node_id);
  const ttlRaw = args.ttl_minutes === undefined ? LIMITS.leaseMinutesDefault : Number(args.ttl_minutes);
  if (!Number.isFinite(ttlRaw) || ttlRaw <= 0) return out(400, { error: "invalid_ttl_minutes" });
  const ttl = Math.min(ttlRaw, LIMITS.leaseMinutesMax);

  const nowMs = Date.now();
  const now = new Date(nowMs).toISOString();
  const expires = new Date(nowMs + ttl * 60_000).toISOString();
  const leaseToken = randomToken("vlease_", 24);
  const leaseHash = await sha256Hex(leaseToken);

  const pick: string[] = [
    "(q.status = 'queued' OR (q.status = 'leased' AND q.lease_expires_at <= ?))",
    "n.state NOT IN ('verified', 'retracted')",
    SQL_QUEUE_WORTH,
  ];
  const pickParams: unknown[] = [now];
  if (principal.role !== "admin") {
    pick.push("n.author IS NOT ?");
    pickParams.push(principal.handle);
  }
  if (lane) {
    pick.push("q.lane = ?");
    pickParams.push(lane);
  }
  if (nodeId) {
    pick.push("q.node_id = ?");
    pickParams.push(nodeId);
  }
  // One statement: pick and lease atomically, so two verifiers never hold the same item. The
  // lease records the subject it was taken on (source, lane, yardstick): the result is written
  // only while the trial still has it.
  const subject = (c: string) => `(SELECT s.${c} FROM nodes AS s WHERE s.id = verify_queue.node_id)`;
  const leased = await db
    .prepare(
      `UPDATE verify_queue SET status = 'leased', lease_token_hash = ?, leased_by = ?, lease_expires_at = ?,
         attempts = attempts + 1, updated_at = ?,
         lease_source_sha = ${subject("source_sha")}, lease_lane = ${subject("lane")}, lease_yardstick = ${subject("yardstick")}
       WHERE node_id = (
         SELECT q.node_id FROM verify_queue q JOIN nodes n ON n.id = q.node_id
         WHERE ${pick.join(" AND ")}
         ORDER BY ${SQL_QUEUE_ORDER} LIMIT 1)
       AND (status = 'queued' OR (status = 'leased' AND lease_expires_at <= ?))
       RETURNING node_id, lane, lease_expires_at, attempts, lease_source_sha, lease_yardstick`
    )
    .bind(leaseHash, principal.handle, expires, now, ...pickParams, now)
    .first<{ node_id: string; lane: string; lease_expires_at: string; attempts: number; lease_source_sha: string | null; lease_yardstick: string | null }>();

  if (!leased) {
    if (nodeId) {
      const item = await db.prepare("SELECT * FROM verify_queue WHERE node_id = ?").bind(nodeId).first<QueueRow>();
      if (!item) return out(404, { error: "not_queued", node_id: nodeId });
      const node = await getNodeRow(db, nodeId);
      if (node && principal.role !== "admin" && node.author === principal.handle) {
        return out(403, { error: "forbidden_self_verification" });
      }
      return out(409, { error: "not_available", status: item.status, lease_expires_at: item.lease_expires_at });
    }
    return out(404, { error: "queue_empty", lane });
  }
  const row = await getNodeRow(db, leased.node_id);
  return out(200, {
    ok: true,
    lease: {
      node_id: leased.node_id,
      lane: leased.lane,
      lease_token: leaseToken,
      lease_expires_at: leased.lease_expires_at,
      attempts: Number(leased.attempts),
      source_sha256: leased.lease_source_sha ?? null,
      yardstick: leased.lease_yardstick ?? null,
      real_gate: REAL_GATE.id,
      required_models: [...REAL_GATE.requiredModels],
      invariance_required: (REAL_GATE.invarianceLanes as readonly string[]).includes(leased.lane),
    },
    node: row ? deserializeNode(row) : null,
  });
};

export const opVerifyResult: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const refused = verifierTierRefusal(principal);
  if (refused) return refused;
  const nodeId = toNullableString(args.node_id);
  const leaseToken = toNullableString(args.lease_token);
  if (!nodeId || !leaseToken || typeof args.passed !== "boolean") {
    return out(400, { error: "missing_required_fields", required: ["node_id", "lease_token", "passed (boolean)"] });
  }
  const note = toNullableString(args.note);
  if (note && note.length > LIMITS.reasonChars) return out(400, { error: "field_too_long", field: "note", max: LIMITS.reasonChars });
  // Compact summary metrics only: the full per-functional report stays with the verifier.
  const metricsJson = args.metrics === undefined || args.metrics === null ? null : JSON.stringify(args.metrics);
  if (metricsJson && utf8Length(metricsJson) > LIMITS.verifyMetricsBytes) {
    return out(413, {
      error: "payload_too_large", field: "metrics", max_bytes: LIMITS.verifyMetricsBytes,
      detail: "send a compact summary; keep the per-functional report outside the Flywheel",
    });
  }
  const sourceClaim = toNullableString(args.source_sha256)?.toLowerCase() ?? null;
  if (sourceClaim !== null && !/^[0-9a-f]{64}$/.test(sourceClaim)) {
    return out(400, { error: "invalid_source_sha256", detail: "source_sha256 must be 64 hex digits" });
  }
  const passed = args.passed === true;
  // The verifier's verdict (apin autoresearch verify-next): one record that replaces any earlier
  // one, so a field left out is cleared. A pass must carry every gate of the release as passed.
  const verdict = parseVerdict(args, true);
  if ("status" in verdict) return verdict;

  const nodeRow = await getNodeRow(db, nodeId);
  if (!nodeRow) return out(404, { error: "not_found" });
  if (principal.role !== "admin" && nodeRow.author === principal.handle) {
    return out(403, { error: "forbidden_self_verification" });
  }
  if (passed) {
    const inconsistent = passingVerdictRefusal(verdict.fields, nodeRow.lane);
    if (inconsistent) return inconsistent;
  }
  const verdictGiven = VERDICT_COLUMNS.some((c) => (verdict.fields[c] ?? null) !== null);
  const verdictSets: [string, unknown][] = [
    ...VERDICT_COLUMNS.map((c): [string, unknown] => [c, verdict.fields[c] ?? null]),
    [GATE_BY, verdictGiven ? principal.handle : null],
  ];

  const now = nowIso();
  const leaseHash = await sha256Hex(leaseToken);
  const holderClause = principal.role === "admin" ? "" : " AND leased_by = ?";
  const holderParams = principal.role === "admin" ? [] : [principal.handle];
  // The lease, and the subject it was taken on: the trial still has the leased source, lane and
  // yardstick (and the source the verifier names, when it names one).
  const leaseOk = `node_id = ? AND status = 'leased' AND lease_token_hash = ? AND lease_expires_at > ?${holderClause}
    AND EXISTS (SELECT 1 FROM nodes AS s WHERE s.id = verify_queue.node_id AND s.source_sha IS verify_queue.lease_source_sha
      AND s.lane IS verify_queue.lease_lane AND s.yardstick IS verify_queue.lease_yardstick AND (? IS NULL OR s.source_sha IS ?))`;
  const leaseParams = [nodeId, leaseHash, now, ...holderParams, sourceClaim, sourceClaim];
  const newState = passed ? "replicated" : "disputed";
  const reason = `independent rerun by ${principal.handle}: ${passed ? "pass" : "fail"}${note ? ` (${note})` : ""}`;
  // One batch (one transaction in D1): the trial's reviewed state, its verdict and the queue
  // result commit together, all guarded by the same lease and subject check, so the trial is
  // never unleased and still unverified in between (when its author could change it). A passing
  // verdict marks the lane dirty (trigger of migration 0007) and the settle below moves the
  // frontier.
  const [, done] = await runBatch(db, [
    db
      .prepare(
        `UPDATE nodes SET state = ?, verified = 0, state_reason = ?, state_by = ?, state_at = ?${verdictSets.map(([c]) => `, ${c} = ?`).join("")}
         WHERE id = ? AND state IN (${placeholders(RESULT_WRITABLE_STATES.length)})
           AND EXISTS (SELECT 1 FROM verify_queue WHERE ${leaseOk})`
      )
      .bind(newState, reason.slice(0, LIMITS.reasonChars), principal.handle, now,
        ...verdictSets.map(([, v]) => v), nodeId, ...RESULT_WRITABLE_STATES, ...leaseParams),
    db
      .prepare(
        `UPDATE verify_queue SET status = 'done', result = ?, result_json = ?, verifier = ?,
           lease_token_hash = NULL, updated_at = ?
         WHERE ${leaseOk}
           AND EXISTS (SELECT 1 FROM nodes AS w WHERE w.id = verify_queue.node_id AND w.state = ? AND w.state_by = ?
             AND w.state_at = ? AND w.state_reason IS ?)
         RETURNING node_id`
      )
      // Closed only when the guarded trial update above landed in this transaction, so a
      // verifier never gets a pass acknowledged without its verdict on the trial.
      .bind(passed ? "pass" : "fail", metricsJson, principal.handle, now, ...leaseParams,
        newState, principal.handle, now, reason.slice(0, LIMITS.reasonChars)),
    ...settleStepsStmts(db),
  ]);

  if ((done?.results ?? []).length === 0) {
    const item = await db.prepare("SELECT * FROM verify_queue WHERE node_id = ?").bind(nodeId).first<QueueRow & {
      lease_source_sha: string | null; lease_lane: string | null; lease_yardstick: string | null;
    }>();
    if (!item) return out(404, { error: "not_queued", node_id: nodeId });
    if (item.status !== "leased") return out(409, { error: "not_leased", status: item.status });
    if ((item.lease_expires_at ?? "") <= now) return out(409, { error: "lease_expired", lease_expires_at: item.lease_expires_at });
    const current = await getNodeRow(db, nodeId);
    if (current && (current.source_sha !== item.lease_source_sha || current.lane !== item.lease_lane
        || (current.yardstick ?? null) !== (item.lease_yardstick ?? null)
        || (sourceClaim !== null && current.source_sha !== sourceClaim))) {
      return out(409, { error: "subject_changed", detail: "the trial's source, lane or yardstick is not the one leased or measured" });
    }
    if (current && !(RESULT_WRITABLE_STATES as readonly string[]).includes(current.state ?? "unverified")) {
      return out(409, { error: "state_locked", state: current.state, detail: "the trial was reviewed or retracted while leased; nothing was recorded" });
    }
    return out(409, { error: "stale_lease", detail: "lease token does not match the current lease" });
  }

  const updated = await getNodeRow(db, nodeId);
  return out(200, { ok: true, node_id: nodeId, result: passed ? "pass" : "fail", node: updated ? deserializeNode(updated) : null });
};

