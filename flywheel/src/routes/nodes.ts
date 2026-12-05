// Trial (node) ingestion, listing, frontier, charts, overview, runs, source and state transitions.

import type {
  AlignmentPoint,
  Args,
  AuthPrincipal,
  DagEdge,
  D1PreparedStatement,
  NodeRecord,
  NodeRow,
  Op,
  QueueRow,
} from "../types.ts";
import {
  FLAG_STATES,
  LIMITS,
  LOCKED_STATES,
  NODE_STATES,
  REAL_GATE,
  REVIEW_RESULT_STATES,
  STEP_BASE,
  STEP_MARGIN,
} from "../config.ts";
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
  serializeJsonField,
  sha256Hex,
  toBool,
  toFiniteInt,
  toFiniteNumber,
  toNullableString,
  tooLongField,
  utf8Length,
} from "../utils.ts";
import { consumeProvisionalTrial } from "../auth.ts";
import type { LaneStat, StanRow, VerdictColumn } from "../db.ts";
import {
  alignmentOf,
  batchAll,
  countActiveClaims,
  deserializeNode,
  edgesAmong,
  GATE_BY,
  getNodeRow,
  laneFrontiers,
  laneStanStmt,
  laneStats,
  maybeEnqueue,
  NODE_DATA_COLUMNS,
  parseParents,
  parseVerdict,
  planNodeQuery,
  queryActiveClaims,
  recentAlignment,
  runBatch,
  SCORED_COLUMNS,
  SCORED_JSON_COLUMNS,
  scoredFieldsChanged,
  settleStepsStmts,
  SQL_CLEAR_VERDICT,
  SQL_OUTCOME_KEPT,
  SQL_REPOST_SAME_SUBJECT,
  sqlList,
  stepSelfStmt,
  stripRaw,
  totalTrials,
  VERDICT_COLUMNS,
  VERDICT_STORED_COLUMNS,
  VERIFIER_OWNED_FIELDS,
} from "../db.ts";
import { publicQueueFields } from "./verify.ts";

export const opPostNode: Op = async (ctx, payload) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const isAdmin = principal.role === "admin";

  const lane = toNullableString(payload.lane);
  const run_id = toNullableString(payload.run_id);
  const decision = toNullableString(payload.decision);
  if (!lane || !run_id || !decision) {
    return out(400, { error: "missing_required_fields", required: ["lane", "run_id", "decision"] });
  }

  const source = payload.source;
  if (source !== undefined && source !== null && typeof source !== "string") {
    return out(400, { error: "invalid_source", detail: "source must be a string" });
  }
  const metaBytes = utf8Length(JSON.stringify({ ...payload, source: null }));
  if (metaBytes > LIMITS.nodeMetaBytes) {
    return out(413, { error: "payload_too_large", detail: "trial fields excluding source", max_bytes: LIMITS.nodeMetaBytes });
  }
  const long = tooLongField(payload, {
    id: LIMITS.shortFieldChars,
    lane: 32,
    run_id: LIMITS.shortFieldChars,
    trial_id: LIMITS.shortFieldChars,
    agent_model: LIMITS.shortFieldChars,
    author: LIMITS.shortFieldChars,
    decision: 64,
    code_sha: 128,
    yardstick: LIMITS.yardstickChars,
    title: LIMITS.titleChars,
    hypothesis: LIMITS.hypothesisChars,
  });
  if (long) return out(400, { error: "field_too_long", ...long });
  const badId = badIdentifier(payload, ["id", "run_id", "trial_id", "author", "yardstick"], ["lane"]);
  if (badId) return badId;
  // A new trial goes to a v2 lane. A maintainer may still write any lane (seeding history).
  if (!isAdmin && !(REAL_GATE.allLanes as readonly string[]).includes(lane)) {
    const retired = (REAL_GATE.retiredLanes as readonly string[]).includes(lane);
    return out(400, {
      error: retired ? "lane_retired" : "invalid_lane",
      detail: retired ? `lane ${lane} is retired; post to a v2 lane` : "not a v2 lane",
      allowed: [...REAL_GATE.allLanes],
    });
  }
  // The author's claimed speed-up is a scheduling hint; it may be left out.
  const claimedSpeedup = payload.claimed_speedup ?? null;
  if (claimedSpeedup !== null && !(typeof claimedSpeedup === "number" && Number.isFinite(claimedSpeedup) && claimedSpeedup > 0)) {
    return out(400, { error: "invalid_claimed_speedup", detail: "claimed_speedup must be a number above 0, or null" });
  }
  // The verdict is verifier-owned: an author who sends any of it is refused, not ignored, so a
  // client cannot believe it set a score.
  if (!isAdmin) {
    const spoofed = VERIFIER_OWNED_FIELDS.filter((c) => payload[c] !== undefined && payload[c] !== null);
    if (spoofed.length > 0) {
      return out(403, {
        error: "verifier_owned_fields",
        detail: "only an independent verifier (POST /api/verify/:id/result) or a maintainer writes the verdict",
        fields: spoofed,
      });
    }
  }
  // created_at is the order of the frontier walk, so only a maintainer (seeding, backfills)
  // may set it. Everyone else gets the server time, and nobody can backdate a trial.
  const givenAt = isAdmin ? toNullableString(payload.created_at) : null;
  const givenMs = givenAt === null ? null : Date.parse(givenAt);
  if (givenMs !== null && !Number.isFinite(givenMs)) {
    return out(400, { error: "invalid_created_at", detail: "created_at must be a date, for example 2026-11-24T10:00:00Z" });
  }

  // Only a maintainer posts a verdict with a trial (seeding, backfills).
  const gate = isAdmin ? parseVerdict(payload, false) : { fields: {} as Partial<Record<VerdictColumn, unknown>> };
  if ("status" in gate) return gate;

  const id = toNullableString(payload.id) ?? crypto.randomUUID();
  const parents = parseParents(payload, id);
  if ("status" in parents) return parents;

  let sourceSha: string | null = null;
  let sourceBytes: Uint8Array<ArrayBuffer> | null = null;
  if (typeof source === "string" && source.length > 0) {
    sourceBytes = new TextEncoder().encode(source);
    if (sourceBytes.length > LIMITS.sourceBytes) {
      return out(413, { error: "source_too_large", max_bytes: LIMITS.sourceBytes, bytes: sourceBytes.length });
    }
    sourceSha = await sha256Hex(sourceBytes);
    const codeSha = toNullableString(payload.code_sha)?.toLowerCase();
    if (codeSha && /^[0-9a-f]{8,64}$/.test(codeSha) && !sourceSha.startsWith(codeSha)) {
      return out(400, { error: "code_sha_mismatch", code_sha: codeSha, source_sha256: sourceSha });
    }
  }

  const existing = await getNodeRow(db, id);
  if (existing && !isAdmin && existing.author !== principal.handle) {
    return out(403, { error: "forbidden_node_owner", id, owner: existing.author });
  }
  if (!existing && principal.role === "provisional") {
    const capped = await consumeProvisionalTrial(ctx.env, principal);
    if (capped) return capped;
  }

  const now = nowIso();

  const incumbent = parents.edges.find((e) => e.relation === "incumbent")?.parent ?? null;
  const explicitVerified = isAdmin && payload.verified !== undefined;
  const verified = isAdmin && toBool(payload.verified) ? 1 : 0;
  const values: Record<string, unknown> = {
    parent_id: toNullableString(payload.parent_id) ?? incumbent,
    lane,
    run_id,
    trial_id: toNullableString(payload.trial_id),
    agent_model: toNullableString(payload.agent_model),
    title: toNullableString(payload.title),
    hypothesis: toNullableString(payload.hypothesis),
    decision,
    soft_min_eff: toFiniteNumber(payload.soft_min_eff),
    ratio_vs_incumbent: toFiniteNumber(payload.ratio_vs_incumbent),
    short_horizon_eff: toFiniteNumber(payload.short_horizon_eff),
    long_horizon_eff: toFiniteNumber(payload.long_horizon_eff),
    overhead_ratio: toFiniteNumber(payload.overhead_ratio),
    b2_max: toFiniteNumber(payload.b2_max),
    dims: serializeJsonField(payload.dims),
    claimed_speedup: claimedSpeedup,
    yardstick: toNullableString(payload.yardstick),
    codex_refs: serializeJsonField(payload.codex_refs ?? []),
    code_sha: toNullableString(payload.code_sha),
    metrics_json:
      payload.metrics_json !== undefined
        ? serializeJsonField(payload.metrics_json)
        : payload.metrics !== undefined
          ? serializeJsonField(payload.metrics)
          : null,
    ...Object.fromEntries(VERDICT_COLUMNS.map((c) => [c, gate.fields[c] ?? null])),
    [GATE_BY]: VERDICT_COLUMNS.some((c) => (gate.fields[c] ?? null) !== null) ? principal.handle : null,
    id,
    author: isAdmin ? toNullableString(payload.author) : principal.handle,
    author_tier: isAdmin ? null : principal.role,
    verified,
    state: verified ? "verified" : "unverified",
    source_sha: sourceSha,
    created_at: givenMs === null ? now : new Date(givenMs).toISOString(),
    updated_at: now,
  };

  // A reviewed or leased trial is frozen: a re-post that changes what was scored (source,
  // lane, decision, scores) is refused unless the trial is still unverified and unleased.
  // An identical re-post stays a no-op success. Maintainers are exempt.
  if (existing && !isAdmin && existing.lane !== lane) {
    return out(409, { error: "lane_immutable", detail: "a trial's lane cannot change; post a new trial", lane: existing.lane });
  }
  const changed = existing && !isAdmin ? scoredFieldsChanged(existing, values, sourceSha) : [];
  if (changed.length > 0) {
    const lease = await db
      .prepare("SELECT 1 AS leased FROM verify_queue WHERE node_id = ? AND status = 'leased' AND lease_expires_at > ?")
      .bind(id, now)
      .first<{ leased: number }>();
    if ((existing?.state ?? "unverified") !== "unverified" || lease) {
      return out(409, {
        error: "trial_locked",
        detail: "a reviewed or leased trial's source, lane, decision and scores cannot change; post a new trial",
        state: existing?.state ?? null,
        leased: Boolean(lease),
        fields: changed,
      });
    }
  }

  // Idempotent upsert. A re-post by the same author updates the trial's data but never
  // its research state, author or created_at; another author's row is never touched.
  const columns = Object.keys(values);
  const updates: string[] = NODE_DATA_COLUMNS
    .filter((c) => c !== "parent_id" || parents.given)
    .map((c) => `${c} = excluded.${c}`);
  updates.push("source_sha = COALESCE(excluded.source_sha, nodes.source_sha)", "updated_at = excluded.updated_at");
  // A verdict belongs to what was scored: an author's change to it (allowed only while the
  // trial is unverified and unleased) drops the verdict, so a new source cannot keep an old pass.
  // The check is also in the write, against the row as stored, not only as read: a re-post
  // that lands after another write changed the subject (source, lane or yardstick) keeps no
  // verdict either, so a verdict is never carried onto a source it was not measured on.
  if (!isAdmin) {
    updates.push(changed.length > 0
      ? SQL_CLEAR_VERDICT
      : VERDICT_STORED_COLUMNS.map((c) => `${c} = CASE WHEN ${SQL_REPOST_SAME_SUBJECT} THEN nodes.${c} END`).join(", "));
  }
  if (isAdmin) {
    // The same holds for a maintainer's re-post: with another source or lane (the lane picks the
    // component the verifier swaps in) the trial keeps no earlier verdict. A post that carries
    // any verdict field replaces the whole verdict (fields it leaves out are cleared), so no
    // verdict is ever a merge of two records; one that carries none keeps the stored verdict on
    // the same subject.
    const verdictGiven = VERDICT_COLUMNS.some((c) => c in gate.fields);
    for (const c of VERDICT_STORED_COLUMNS) {
      updates.push(verdictGiven
        ? `${c} = excluded.${c}`
        : `${c} = CASE WHEN ${SQL_REPOST_SAME_SUBJECT} THEN nodes.${c} END`);
    }
    updates.push("author = COALESCE(excluded.author, nodes.author)");
    // So does a rerun's result: a replicated or disputed trial with another source or lane is
    // unverified again, and maybeEnqueue below queues it like a new trial (its finished queue
    // item goes in this batch). A maintainer's own `verified` and a retraction stay.
    const reopened = `(NOT ${SQL_REPOST_SAME_SUBJECT} AND nodes.state IN (${sqlList(REVIEW_RESULT_STATES)}))`;
    const state = `CASE WHEN ${reopened} THEN 'unverified' ELSE nodes.state END`;
    updates.push(...["state_reason", "state_by", "state_at"].map((c) => `${c} = CASE WHEN ${reopened} THEN NULL ELSE nodes.${c} END`));
    if (explicitVerified) {
      updates.push(
        "verified = excluded.verified",
        `state = CASE WHEN excluded.verified = 1 THEN 'verified' WHEN nodes.state = 'verified' THEN 'unverified' ELSE ${state} END`
      );
    } else {
      updates.push(`state = ${state}`);
    }
  }
  // The lock lives in the write itself, for every non-maintainer update: the row is updated
  // only if it is still unverified and unleased, or if neither this post (checked above) nor
  // anyone since the read (checked here, against the row as read) changed what was scored.
  const asRead = existing as unknown as Record<string, unknown> | null;
  const lockParams: unknown[] = [
    now,
    existing && changed.length === 0 ? 1 : 0,
    ...SCORED_COLUMNS.map((c) => asRead?.[c] ?? null),
    ...SCORED_JSON_COLUMNS.map((c) => asRead?.[c] ?? null),
    existing?.source_sha ?? null,
    existing?.state ?? null,
  ];
  const lock = [
    "nodes.author IS excluded.author",
    "nodes.lane IS excluded.lane",
    `((nodes.state = 'unverified' AND NOT EXISTS (SELECT 1 FROM verify_queue q WHERE q.node_id = nodes.id AND q.status = 'leased' AND q.lease_expires_at > ?))
      OR (? = 1 AND ${[...SCORED_COLUMNS, ...SCORED_JSON_COLUMNS, "source_sha", "state"].map((c) => `nodes.${c} IS ?`).join(" AND ")}))`,
  ].join(" AND ");
  const guard = isAdmin ? "" : ` WHERE ${lock}`;
  const upsert = db
    .prepare(
      `INSERT INTO nodes (${columns.join(", ")}) VALUES (${placeholders(columns.length)})
       ON CONFLICT(id) DO UPDATE SET ${updates.join(", ")}${guard}`
    )
    .bind(...columns.map((c) => values[c]), ...(isAdmin ? [] : lockParams));
  // One batch (one transaction in D1): the trial row and the source body it points to are
  // stored together, a maintainer's lane change moves the queue entry with it, and every
  // step flag the write changes is set from the rows as stored (see "Frontier steps").
  const writes: D1PreparedStatement[] = [upsert, stepSelfStmt(db, id)];
  if (isAdmin) {
    // Before the upsert, against the row as stored: a maintainer's new source, lane or yardstick
    // ends an active lease, so its holder cannot post a result for the old subject on the new
    // one, and removes the finished queue item of a replicated or disputed trial, whose review the
    // upsert takes back.
    const newSubject = "(lane IS NOT ? OR yardstick IS NOT ? OR (? IS NOT NULL AND source_sha IS NOT ?))";
    writes.unshift(
      db
        .prepare(
          `UPDATE verify_queue SET status = 'queued', lease_token_hash = NULL, leased_by = NULL, lease_expires_at = NULL, updated_at = ?
           WHERE node_id = ? AND status = 'leased'
             AND EXISTS (SELECT 1 FROM nodes WHERE id = ? AND ${newSubject})`
        )
        .bind(now, id, id, lane, values.yardstick, sourceSha, sourceSha),
      db
        .prepare(
          `DELETE FROM verify_queue WHERE node_id = ? AND status = 'done'
             AND EXISTS (SELECT 1 FROM nodes WHERE id = ? AND state IN (${sqlList(REVIEW_RESULT_STATES)}) AND ${newSubject})`
        )
        .bind(id, id, lane, values.yardstick, sourceSha, sourceSha)
    );
  }
  if (sourceSha && sourceBytes) {
    writes.push(
      db
        .prepare(
          `INSERT OR IGNORE INTO sources (sha256, body, size, uploaded_by, created_at)
           SELECT ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM nodes WHERE id = ? AND source_sha = ?)`
        )
        .bind(sourceSha, source, sourceBytes.length, principal.handle, now, id, sourceSha)
    );
  }
  if (isAdmin) {
    // Inside the batch, from the stored row: a concurrent lane move cannot split the trial
    // and its queue entry across lanes.
    writes.push(
      db
        .prepare(
          `UPDATE verify_queue SET lane = (SELECT lane FROM nodes WHERE id = ?), updated_at = ?
           WHERE node_id = ? AND lane IS NOT (SELECT lane FROM nodes WHERE id = ?)`
        )
        .bind(id, now, id, id)
    );
  }
  if (isAdmin && explicitVerified && !verified) {
    // Taking an approval back through a re-post reopens the review: a trial with source that is
    // unverified after this write gets its finished queue item back (an active lease stays).
    writes.push(
      db
        .prepare(
          `INSERT INTO verify_queue (node_id, lane, status, reason, attempts, created_at, updated_at)
           SELECT id, lane, 'queued', 'unverified', 0, ?, ? FROM nodes
           WHERE id = ? AND source_sha IS NOT NULL AND state = 'unverified' AND verified = 0
           ON CONFLICT(node_id) DO UPDATE SET status = 'queued', reason = excluded.reason, lane = excluded.lane,
             result = NULL, result_json = NULL, verifier = NULL, lease_token_hash = NULL, leased_by = NULL,
             lease_expires_at = NULL, updated_at = excluded.updated_at
           WHERE verify_queue.status = 'done'`
        )
        .bind(now, now, id)
    );
  }
  if (isAdmin && explicitVerified && verified) {
    // A maintainer's approval ends the review: the queue item and any lease on it close in the
    // same transaction, so the old holder cannot post a result afterwards.
    writes.push(
      db
        .prepare(
          `UPDATE verify_queue SET status = 'done', result = 'verified', lease_token_hash = NULL, leased_by = NULL,
             lease_expires_at = NULL, updated_at = ?
           WHERE node_id = ? AND status <> 'done' AND EXISTS (SELECT 1 FROM nodes WHERE id = ? AND verified = 1)`
        )
        .bind(now, id, id)
    );
  }
  writes.push(...settleStepsStmts(db));
  const res = (await runBatch(db, writes))[writes.indexOf(upsert)];
  if (changesOf(res) === 0) {
    return existing && existing.author === principal.handle
      ? out(409, { error: "trial_locked", detail: "the trial changed, was leased or was reviewed since it was read", fields: changed })
      : out(403, { error: "forbidden_node_owner", id });
  }

  if (parents.given) {
    if (existing) await db.prepare("DELETE FROM node_parents WHERE child = ?").bind(id).run();
    if (parents.edges.length > 0) {
      const binds: unknown[] = [];
      for (const e of parents.edges) binds.push(id, e.parent, e.relation, now);
      await db
        .prepare(
          `INSERT OR IGNORE INTO node_parents (child, parent, relation, created_at) VALUES ${parents.edges
            .map(() => "(?, ?, ?, ?)")
            .join(", ")}`
        )
        .bind(...binds)
        .run();
    }
  }

  const row = await getNodeRow(db, id);
  const node = row ? deserializeNode(row) : null;
  const queued = node ? await maybeEnqueue(db, node) : false;
  return out(existing ? 200 : 201, { ok: true, created: !existing, node, verify_queued: queued });
};

export const opListNodes: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const plan = planNodeQuery(args);
  if ("status" in plan) return plan;
  const limit = clampLimit(args.limit, LIMITS.nodesLimitDefault, LIMITS.nodesLimitMax);
  const offset = clampOffset(args.offset);
  const res = await db
    .prepare(`SELECT * FROM ${plan.from} ${plan.where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?`)
    .bind(...plan.fromParams, ...plan.whereParams, limit, offset)
    .all<NodeRow>();
  const nodes = (res.results ?? []).map((r) => stripRaw(deserializeNode(r)));

  // Exact from the counters, exact within the window, or counted up to LIMITS.countCap.
  let count: number;
  let capped = false;
  let windowFull = false;
  if (plan.statCount) {
    const where = [plan.lane ? "lane = ?" : "", plan.runId ? "run_id = ?" : ""].filter(Boolean).join(" AND ");
    const row = await db
      .prepare(`SELECT COALESCE(SUM(${plan.statCount}), 0) AS n FROM ${plan.runId ? "run_stats" : "lane_stats"}${where ? ` WHERE ${where}` : ""}`)
      .bind(...[plan.lane, plan.runId].filter((x): x is string => Boolean(x)))
      .first<{ n: number }>();
    count = Number(row?.n ?? 0);
  } else if (plan.windowed) {
    const row = await db
      .prepare(`SELECT COUNT(*) AS seen, COALESCE(SUM(CASE WHEN ${plan.where.slice("WHERE ".length)} THEN 1 ELSE 0 END), 0) AS n FROM ${plan.from}`)
      .bind(...plan.whereParams, ...plan.fromParams) // the CASE comes before FROM in the statement
      .first<{ seen: number; n: number }>();
    count = Number(row?.n ?? 0);
    windowFull = Number(row?.seen ?? 0) >= LIMITS.searchWindow;
  } else {
    const row = await db
      .prepare(`SELECT COUNT(*) AS n FROM (SELECT 1 FROM ${plan.from} LIMIT ?)`)
      .bind(...plan.fromParams, LIMITS.countCap + 1)
      .first<{ n: number }>();
    count = Math.min(Number(row?.n ?? 0), LIMITS.countCap);
    capped = Number(row?.n ?? 0) > LIMITS.countCap;
  }
  const body: Record<string, unknown> = {
    nodes,
    count,
    count_capped: capped,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, nodes.length, capped ? null : count),
  };
  if (plan.windowed) {
    // Filters without an index ran over the newest LIMITS.searchWindow trials of the indexed part.
    body.filter_window = LIMITS.searchWindow;
    body.window_truncated = windowFull;
    if (args.q) body.search_window = LIMITS.searchWindow;
  }
  return out(200, body);
};

export const opFrontier: Op = async (ctx, args) => {
  const lane = toNullableString(args.lane);
  // Only the posterior-frontier lanes have steps; every frontier passed the release's gates and
  // carries a verified_speedup. A lane without a step is left out.
  const algo: readonly string[] = REAL_GATE.algoLanes;
  const lanes = lane ? (algo.includes(lane) ? [lane] : []) : [...algo];
  const frontier = await laneFrontiers(ctx.env.DB, lanes);
  const meta = { real_gate: REAL_GATE.id, yardstick: REAL_GATE.yardstick, score: "verified_speedup", step_margin: STEP_MARGIN };
  if (lane) return out(200, { frontier, ...meta });
  return out(200, { frontier, count: Object.keys(frontier).length, ...meta });
};

/**
 * One lane's chart: its graded trials on the lane's current yardstick oldest first, slim, with
 * their step flags. One range of idx_nodes_lane_graded plus the lane's counter row. Trials on
 * other yardsticks are not comparable, so they are left out.
 */
export const opLaneChart: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const bad = badIdentifier(args, [], ["lane"]);
  if (bad) return bad;
  const lane = toNullableString(args.lane);
  if (!lane) return out(400, { error: "missing_required_fields", required: ["lane"] });
  const limit = clampLimit(args.limit, LIMITS.chartPoints, LIMITS.chartPoints);
  // `after` is the `next_after` of the previous page: "<created_at>|<id>" of its last point.
  // A cursor, not an offset, so every page costs the same and no lane is too long to read.
  // Split on the last "|": ids cannot hold one, but old created_at values are free text. Both
  // came in one trial payload, so a cursor the server issued is never longer than that.
  const after = toNullableString(args.after);
  const cut = after ? after.lastIndexOf("|") : -1;
  if (after && (cut <= 0 || cut === after.length - 1 || after.length > LIMITS.nodeMetaBytes + 1)) {
    return out(400, { error: "invalid_after" });
  }
  const cursor = after ? [after.slice(0, cut), after.slice(cut + 1)] : [];
  const [rows, stats] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(
        `SELECT id, trial_id, run_id, created_at, claimed_speedup, verified_speedup, real_gate_by, soft_min_eff, decision,
                state, verified, frontier_step, author, author_tier, agent_model, substr(coalesce(hypothesis, title), 1, ?) AS title
         FROM nodes INDEXED BY idx_nodes_lane_graded
         WHERE lane = ? AND yardstick = (SELECT l.yardstick FROM lane_stats AS l WHERE l.lane = ?)
           ${after ? "AND (created_at, id) > (?, ?)" : ""}
         ORDER BY created_at, id LIMIT ?`
      )
      .bind(LIMITS.chartTitleChars, lane, lane, ...cursor, limit),
    db.prepare("SELECT standard, steps, yardstick FROM lane_stats WHERE lane = ?").bind(lane),
  ]);
  const total = Number(stats[0]?.standard ?? 0);
  const last = rows.length === limit ? rows[rows.length - 1] : null;
  return out(200, {
    lane,
    yardstick: (stats[0]?.yardstick as string | null | undefined) ?? null,
    posterior_frontier: (REAL_GATE.algoLanes as readonly string[]).includes(lane),
    step_base: STEP_BASE,
    step_margin: STEP_MARGIN,
    points: rows.map((r) => ({
      id: r.id as string,
      trial_id: (r.trial_id as string | null) ?? null,
      run_id: r.run_id as string,
      created_at: r.created_at as string,
      verified_speedup: toFiniteNumber(r.verified_speedup),
      claimed_speedup: toFiniteNumber(r.claimed_speedup),
      verdict: Boolean(r.real_gate_by) || r.state === "disputed",
      soft_min_eff: toFiniteNumber(r.soft_min_eff),
      decision: r.decision as string,
      state: (r.state as string | null) ?? (r.verified ? "verified" : "unverified"),
      step: Number(r.frontier_step) === 1,
      author: (r.author as string | null) ?? null,
      author_tier: (r.author_tier as string | null) ?? null,
      agent_model: (r.agent_model as string | null) ?? null,
      title: (r.title as string | null) ?? null,
    })),
    total,
    steps: Number(stats[0]?.steps ?? 0),
    limit,
    next_after: last ? `${last.created_at as string}|${last.id as string}` : null,
  });
};

export const opGetNode: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const id = toNullableString(args.id);
  if (!id) return out(400, { error: "missing_required_fields", required: ["id"] });
  const row = await getNodeRow(db, id);
  if (!row) return out(404, { error: "not_found" });
  const node = deserializeNode(row);

  type Link = { id: string; relation: string; lane: string | null; trial_id: string | null; decision: string | null };
  const [parentRows, childRows, noteRows, queueRows, legacyParent] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(
        `SELECT p.parent AS id, p.relation, n.lane, n.trial_id, n.decision
         FROM node_parents p LEFT JOIN nodes n ON n.id = p.parent WHERE p.child = ? ORDER BY p.relation, p.parent`
      )
      .bind(id),
    db
      .prepare(
        `SELECT c.id, c.relation, n.lane, n.trial_id, n.decision, n.created_at FROM (
           SELECT child AS id, relation FROM node_parents WHERE parent = ?
           UNION SELECT id, 'incumbent' AS relation FROM nodes WHERE parent_id = ?
         ) c JOIN nodes n ON n.id = c.id ORDER BY n.created_at DESC, n.id DESC LIMIT ?`
      )
      .bind(id, id, LIMITS.nodeChildren),
    db
      .prepare(
        `SELECT n.id, n.kind, n.title, n.state FROM note_links l JOIN notes n ON n.id = l.note_id
         WHERE l.node_id = ? ORDER BY n.updated_at DESC, n.id DESC LIMIT ?`
      )
      .bind(id, LIMITS.nodeNotes),
    db.prepare("SELECT * FROM verify_queue WHERE node_id = ?").bind(id),
    db.prepare("SELECT * FROM nodes WHERE id = ?").bind(node.parent_id ?? ""),
  ]);
  const link = (r: Record<string, unknown>): Link => ({
    id: String(r.id),
    relation: String(r.relation),
    lane: (r.lane as string | null) ?? null,
    trial_id: (r.trial_id as string | null) ?? null,
    decision: (r.decision as string | null) ?? null,
  });
  const parents = parentRows.map(link);
  const parentNode = legacyParent[0] ? deserializeNode(legacyParent[0] as unknown as NodeRow) : null;
  if (node.parent_id && !parents.some((p) => p.id === node.parent_id && p.relation === "incumbent")) {
    parents.unshift({
      id: node.parent_id,
      relation: "incumbent",
      lane: parentNode?.lane ?? null,
      trial_id: parentNode?.trial_id ?? null,
      decision: parentNode?.decision ?? null,
    });
  }
  const queue = queueRows[0] as unknown as QueueRow | undefined;
  return out(200, {
    node,
    parent: parentNode,
    parents,
    children: childRows.reverse().map(link),
    notes: noteRows.map((r) => ({ id: r.id, kind: r.kind, title: r.title, state: r.state })),
    verification: queue ? publicQueueFields(queue) : null,
  });
};

/**
 * Home page and frontier header: totals, per-lane frontier/run/Stan, claims, alignment, models.
 * A lane's frontier is null until a trial passes the real-posterior gate `real_gate`.
 */
export const opOverview: Op = async (ctx) => {
  const db = ctx.env.DB;
  // Every v2 lane is listed, with or without trials, then any other lane that has trials.
  const busy = await laneStats(db);
  const v2: readonly string[] = REAL_GATE.allLanes;
  const empty = (lane: string): LaneStat => ({ lane, trials: 0, kept: 0, runs: 0, latest_at: null, steps: 0 });
  const lanes = [
    ...v2.map((l) => busy.find((b) => b.lane === l) ?? empty(l)),
    ...busy.filter((b) => !v2.includes(b.lane)),
  ];
  const frontier = await laneFrontiers(db, lanes.map((l) => l.lane).filter((l) => (REAL_GATE.algoLanes as readonly string[]).includes(l)));
  const [totalsRows, modelRows, ...stanRows] = await batchAll<Record<string, unknown>>(db, [
    // One row per lane plus a counter row; distinct models by skip scan (one index seek per
    // model, at most LIMITS.overviewModels).
    db.prepare(
      `SELECT COALESCE(SUM(trials), 0) AS trials, COALESCE(SUM(kept), 0) AS kept, COALESCE(SUM(runs), 0) AS runs,
              MAX(latest_at) AS latest_at, COALESCE(SUM(steps), 0) AS improvements,
              (SELECT value FROM flywheel_counters WHERE name = 'contributors') AS contributors
       FROM lane_stats`
    ),
    db
      .prepare(
        `WITH RECURSIVE m(v) AS (
           SELECT MIN(agent_model) FROM nodes WHERE agent_model IS NOT NULL
           UNION ALL SELECT (SELECT MIN(agent_model) FROM nodes WHERE agent_model > m.v) FROM m WHERE m.v IS NOT NULL
         )
         SELECT v AS agent_model FROM m WHERE v IS NOT NULL LIMIT ?`
      )
      .bind(LIMITS.overviewModels),
    ...lanes.map((l) => laneStanStmt(db, l.lane)),
  ]);
  const stanByLane = new Map(lanes.map((l, i) => [l.lane, stanRows[i]?.[0] as unknown as StanRow | undefined]));
  const t = totalsRows[0] ?? {};
  return out(200, {
    real_gate: REAL_GATE.id,
    yardstick: REAL_GATE.yardstick,
    v2_lanes: [...REAL_GATE.allLanes],
    v2_algo_lanes: [...REAL_GATE.algoLanes],
    totals: {
      trials: Number(t.trials ?? 0),
      kept: Number(t.kept ?? 0),
      runs: Number(t.runs ?? 0),
      contributors: Number(t.contributors ?? 0),
      improvements: Number(t.improvements ?? 0),
      claims: await countActiveClaims(db),
      latest_at: (t.latest_at as string | null) ?? null,
    },
    lanes: lanes.map((l) => {
      const f = frontier[l.lane] ?? null;
      const stan = stanByLane.get(l.lane);
      return {
        ...l,
        status: (REAL_GATE.algoLanes as readonly string[]).includes(l.lane) ? "posterior"
          : (REAL_GATE.allLanes as readonly string[]).includes(l.lane) ? "engine" : "retired",
        frontier: f,
        stan: stan
          ? {
              id: stan.id,
              run_id: stan.run_id,
              trial_id: stan.trial_id ?? null,
              real_stan_passed: toFiniteInt(stan.real_stan_passed),
              real_stan_total: Number(stan.real_stan_total),
            }
          : null,
      };
    }),
    claims: await queryActiveClaims(db, null, LIMITS.overviewClaims),
    alignment: await recentAlignment(db),
    models: modelRows.map((r) => String(r.agent_model)),
  });
};

export interface RunStatRow {
  lane: string;
  run_id: string;
  trials: number;
  kept: number;
  first_at: string | null;
  last_at: string | null;
  author: string | null;
  author_tier: string | null;
  agent_model: string | null;
  base_eff: number | null;
}

/** Runs by latest activity, each with its newest LIMITS.runNodes trials as slim rows. */
export const opRuns: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const lane = toNullableString(args.lane);
  const limit = clampLimit(args.limit, LIMITS.runsLimitDefault, LIMITS.runsLimitMax);
  const offset = clampOffset(args.offset);
  const laneWhere = lane ? "WHERE lane = ?" : "";
  const laneParams = lane ? [lane] : [];
  const [runRows, countRows] = await batchAll<Record<string, unknown>>(db, [
    db
      .prepare(`SELECT * FROM run_stats ${laneWhere} ORDER BY last_at DESC, lane DESC, run_id DESC LIMIT ? OFFSET ?`)
      .bind(...laneParams, limit, offset),
    db.prepare(`SELECT COALESCE(SUM(runs), 0) AS n FROM lane_stats ${laneWhere}`).bind(...laneParams),
  ]);
  const runs = runRows as unknown as RunStatRow[];
  const slices = await batchAll<Record<string, unknown>>(
    db,
    runs.map((r) =>
      db
        .prepare(
          `SELECT id, trial_id, decision, soft_min_eff, state, verified, real_stan_total, created_at FROM nodes
           WHERE lane = ? AND run_id = ? ORDER BY created_at DESC, id DESC LIMIT ?`
        )
        .bind(r.lane, r.run_id, LIMITS.runNodes)
    )
  );
  const count = Number(countRows[0]?.n ?? 0);
  return out(200, {
    runs: runs.map((r, i) => ({
      lane: r.lane,
      run_id: r.run_id,
      author: r.author ?? null,
      author_tier: r.author_tier ?? null,
      agent_model: r.agent_model ?? null,
      trials: Number(r.trials),
      kept: Number(r.kept),
      first_at: r.first_at ?? null,
      last_at: r.last_at ?? null,
      base_eff: toFiniteNumber(r.base_eff),
      truncated: Number(r.trials) > LIMITS.runNodes,
      nodes: (slices[i] ?? []).reverse().map((n) => ({
        id: n.id as string,
        trial_id: (n.trial_id as string | null) ?? null,
        decision: n.decision as string,
        soft_min_eff: toFiniteNumber(n.soft_min_eff),
        state: (n.state as string | null) ?? (n.verified ? "verified" : "unverified"),
        stan: Number(n.real_stan_total ?? 0) > 0,
        created_at: n.created_at as string,
      })),
    })),
    count,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, runs.length, count),
  });
};

export const opGetSource: Op = async (ctx, args) => {
  const id = toNullableString(args.node_id ?? args.id);
  if (!id) return out(400, { error: "missing_required_fields", required: ["node_id"] });
  const row = await ctx.env.DB
    .prepare("SELECT id, code_sha, source_sha FROM nodes WHERE id = ?")
    .bind(id)
    .first<{ id: string; code_sha: string | null; source_sha: string | null }>();
  if (!row) return out(404, { error: "not_found" });
  if (!row.source_sha) return out(404, { error: "no_source", node_id: id });
  const src = await ctx.env.DB
    .prepare("SELECT sha256, body, size FROM sources WHERE sha256 = ?")
    .bind(row.source_sha)
    .first<{ sha256: string; body: string; size: number }>();
  if (!src) return out(404, { error: "no_source", node_id: id });
  return out(200, {
    node_id: id,
    sha256: src.sha256,
    size: Number(src.size),
    code_sha: row.code_sha ?? null,
    source: src.body,
  });
};

export const opSetNodeState: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const id = toNullableString(args.id ?? args.node_id);
  const state = toNullableString(args.state);
  const reason = toNullableString(args.reason);
  if (!id || !state) return out(400, { error: "missing_required_fields", required: ["id", "state"] });
  if (!NODE_STATES.has(state)) return out(400, { error: "invalid_state", allowed: [...NODE_STATES] });
  if (reason && reason.length > LIMITS.reasonChars) {
    return out(400, { error: "field_too_long", field: "reason", max: LIMITS.reasonChars });
  }
  const row = await getNodeRow(db, id);
  if (!row) return out(404, { error: "not_found" });
  const node = deserializeNode(row);

  if (principal.role !== "admin") {
    const own = node.author === principal.handle;
    if (own) {
      if (state !== "retracted") {
        return out(403, { error: "forbidden_state", detail: "authors may only retract their own trial", allowed: ["retracted"] });
      }
    } else {
      if (principal.role === "provisional") {
        return out(403, { error: "forbidden_tier", detail: "flagging another author's trial needs a contributor token" });
      }
      if (!FLAG_STATES.has(state)) {
        return out(403, { error: "forbidden_state", allowed: [...FLAG_STATES] });
      }
      if (!reason) return out(400, { error: "reason_required" });
      if (LOCKED_STATES.has(node.state)) {
        return out(409, { error: "state_locked", state: node.state });
      }
    }
  }

  const now = nowIso();
  // Sending a trial back for review (needs-replication, or a maintainer's unverified) invalidates
  // its verdict: it is cleared with the state, and the settle below moves the frontier at once.
  const invalidates = state === "needs-replication" || state === "unverified";
  // The checks above ran on the row as read; the write repeats them against the row as stored,
  // so a maintainer's approval (or a retraction) that lands in between is never undone by a
  // flag: an author changes only their own trial, and a contributor's flag never moves a
  // locked trial.
  const guard = principal.role === "admin"
    ? { sql: "", params: [] as unknown[] }
    : node.author === principal.handle
      ? { sql: " AND author = ?", params: [principal.handle] as unknown[] }
      : { sql: ` AND (author IS NOT ? OR author IS NULL) AND state NOT IN (${placeholders(LOCKED_STATES.size)})`, params: [principal.handle, ...LOCKED_STATES] as unknown[] };
  // The queue follows the state in the same transaction, and only when the state write landed
  // (this request's state_at and state_by are on the row): a trial sent back for review (with
  // source) is queued again and any lease on it ends, so an old holder cannot post a result for
  // the cleared verdict; a locked one is closed.
  const landed = "EXISTS (SELECT 1 FROM nodes AS w WHERE w.id = ? AND w.state = ? AND w.state_by = ? AND w.state_at = ?)";
  const landedParams = [id, state, principal.handle, now];
  const queueStmt = invalidates
    ? db
        .prepare(
          `INSERT INTO verify_queue (node_id, lane, status, reason, attempts, created_at, updated_at)
           SELECT id, lane, 'queued', ?, 0, ?, ? FROM nodes WHERE id = ? AND source_sha IS NOT NULL AND ${landed}
           ON CONFLICT(node_id) DO UPDATE SET status = 'queued', reason = excluded.reason, lane = excluded.lane,
             result = NULL, result_json = NULL, verifier = NULL, lease_token_hash = NULL, leased_by = NULL,
             lease_expires_at = NULL, updated_at = excluded.updated_at`
        )
        .bind(state, now, now, id, ...landedParams)
    : LOCKED_STATES.has(state)
      ? db
          .prepare(
            `UPDATE verify_queue SET status = 'done', result = ?, lease_token_hash = NULL, leased_by = NULL,
               lease_expires_at = NULL, updated_at = ?
             WHERE node_id = ? AND status <> 'done' AND ${landed}`
          )
          .bind(state, now, id, ...landedParams)
      : null;
  const [written] = await runBatch(db, [
    db
      .prepare(`UPDATE nodes SET state = ?, verified = ?, state_reason = ?, state_by = ?, state_at = ?${invalidates ? `, ${SQL_CLEAR_VERDICT}` : ""}
                WHERE id = ?${guard.sql} RETURNING id`)
      .bind(state, state === "verified" ? 1 : 0, reason, principal.handle, now, id, ...guard.params),
    ...(queueStmt ? [queueStmt] : []),
    ...settleStepsStmts(db),
  ]);
  if ((written?.results ?? []).length === 0) {
    const current = await getNodeRow(db, id);
    return out(409, { error: "state_locked", state: current?.state ?? null, detail: "the trial was reviewed or changed since it was read" });
  }

  const updated = await getNodeRow(db, id);
  return out(200, { ok: true, node: updated ? deserializeNode(updated) : null });
};


/**
 * Kept for old clients, bounded: the newest LIMITS.dagNodes trials (oldest first) with the
 * edges among them, the frontier, active claims and the alignment points among those trials. `total` is
 * the number of trials (in the lane, with ?lane=) and `truncated` says whether some were left out.
 * Nodes carry the parsed `metrics` but not the raw `metrics_json`.
 */
export const opDag: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const lane = toNullableString(args.lane);
  const res = await db
    .prepare(`SELECT * FROM nodes${lane ? " WHERE lane = ?" : ""} ORDER BY created_at DESC, id DESC LIMIT ?`)
    .bind(...(lane ? [lane] : []), LIMITS.dagNodes)
    .all<NodeRow>();
  const recent = (res.results ?? []).reverse().map(deserializeNode);
  const edges = await edgesAmong(db, recent);
  const lanes = lane ? [lane] : (await laneStats(db)).map((l) => l.lane);
  const total = await totalTrials(db, lane);
  return out(200, {
    nodes: recent.map(stripRaw),
    edges,
    frontier: await laneFrontiers(db, lanes),
    claims: await queryActiveClaims(db, lane),
    alignment: alignmentOf(recent),
    total,
    truncated: total > recent.length,
  });
};

