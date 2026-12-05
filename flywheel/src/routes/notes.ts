// Notes (hypotheses & insights) and bounded search across trials and notes.

import type { Args, AuthPrincipal, D1DatabaseLike, NoteRow, Op, Outcome } from "../types.ts";
import { ID_RE, ID_RULE, LANE_RE, LANE_RULE, LIMITS, NOTE_STATES } from "../config.ts";
import {
  badIdentifier,
  clampLimit,
  clampOffset,
  nextOffset,
  nowIso,
  out,
  parseJsonSafe,
  randomToken,
  toFiniteNumber,
  toNullableString,
  tooLongField,
} from "../utils.ts";
import { likePattern, NODE_SEARCH_TEXT, searchTerms, totalTrials } from "../db.ts";

// ---------------------------------------------------------------------------
// Notes: hypotheses and insights
// ---------------------------------------------------------------------------

export function deserializeNote(row: NoteRow) {
  const ids = parseJsonSafe<unknown>(row.node_ids, []);
  return {
    id: row.id,
    kind: row.kind,
    lane: row.lane ?? null,
    title: row.title,
    body: row.body ?? null,
    state: row.state,
    state_reason: row.state_reason ?? null,
    state_by: row.state_by ?? null,
    author: row.author,
    node_ids: Array.isArray(ids) ? ids.map((x) => String(x)) : [],
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

export function parseNodeIds(raw: unknown): string[] | Outcome {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) return out(400, { error: "invalid_node_ids", detail: "expected an array of node ids" });
  if (raw.length > LIMITS.maxNoteLinks) return out(400, { error: "too_many_node_ids", max: LIMITS.maxNoteLinks });
  const ids: string[] = [];
  for (const item of raw) {
    const s = toNullableString(item);
    if (!s || !ID_RE.test(s)) return out(400, { error: "invalid_identifier", field: "node_ids", rule: ID_RULE });
    if (!ids.includes(s)) ids.push(s);
  }
  return ids;
}

export function validateNoteText(args: Args): Outcome | null {
  const long = tooLongField(args, {
    title: LIMITS.noteTitleChars,
    body: LIMITS.noteBodyChars,
    reason: LIMITS.reasonChars,
  });
  return long ? out(400, { error: "field_too_long", ...long }) : null;
}

export const opCreateNote: Op = async (ctx, args) => {
  const principal = ctx.principal as AuthPrincipal;
  const kind = toNullableString(args.kind);
  const title = toNullableString(args.title);
  if (!kind || !title) return out(400, { error: "missing_required_fields", required: ["kind", "title"] });
  const states = NOTE_STATES[kind];
  if (!states) return out(400, { error: "invalid_kind", allowed: Object.keys(NOTE_STATES) });
  const tooLong = validateNoteText(args);
  if (tooLong) return tooLong;
  const lane = toNullableString(args.lane);
  if (lane && !LANE_RE.test(lane)) return out(400, { error: "invalid_identifier", field: "lane", rule: LANE_RULE });
  const state = toNullableString(args.state) ?? "open";
  if (!states.includes(state)) return out(400, { error: "invalid_state", allowed: states });
  const nodeIds = parseNodeIds(args.node_ids);
  if (!Array.isArray(nodeIds)) return nodeIds;

  const id = randomToken("note_", 9);
  const now = nowIso();
  await ctx.env.DB
    .prepare(
      `INSERT INTO notes (id, kind, lane, title, body, state, state_reason, state_by, author, node_ids, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?)`
    )
    .bind(id, kind, lane, title, toNullableString(args.body), state, principal.handle, JSON.stringify(nodeIds), now, now)
    .run();
  const row = await ctx.env.DB.prepare("SELECT * FROM notes WHERE id = ?").bind(id).first<NoteRow>();
  return out(201, { ok: true, note: row ? deserializeNote(row) : null });
};

export const opListNotes: Op = async (ctx, args) => {
  const clauses: string[] = [];
  const params: unknown[] = [];
  for (const col of ["lane", "kind", "state", "author"]) {
    const val = toNullableString(args[col]);
    if (val) {
      clauses.push(`${col} = ?`);
      params.push(val);
    }
  }
  const limit = clampLimit(args.limit, 50, LIMITS.notesLimitMax);
  const offset = clampOffset(args.offset);
  const where = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
  const res = await ctx.env.DB
    .prepare(`SELECT * FROM notes ${where} ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?`)
    .bind(...params, limit, offset)
    .all<NoteRow>();
  const notes = (res.results ?? []).map(deserializeNote);
  return out(200, {
    notes,
    count: notes.length,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, notes.length, null),
  });
};

export const opGetNote: Op = async (ctx, args) => {
  const id = toNullableString(args.id);
  if (!id) return out(400, { error: "missing_required_fields", required: ["id"] });
  const row = await ctx.env.DB.prepare("SELECT * FROM notes WHERE id = ?").bind(id).first<NoteRow>();
  if (!row) return out(404, { error: "not_found" });
  return out(200, { note: deserializeNote(row) });
};

export const opUpdateNote: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const id = toNullableString(args.id);
  if (!id) return out(400, { error: "missing_required_fields", required: ["id"] });
  const row = await db.prepare("SELECT * FROM notes WHERE id = ?").bind(id).first<NoteRow>();
  if (!row) return out(404, { error: "not_found" });
  const tooLong = validateNoteText(args);
  if (tooLong) return tooLong;

  const isAdmin = principal.role === "admin";
  const own = row.author === principal.handle;
  const sets: string[] = [];
  const params: unknown[] = [];

  const contentFields = ["title", "body", "node_ids"].filter((f) => args[f] !== undefined);
  if (contentFields.length > 0) {
    if (!own && !isAdmin) return out(403, { error: "forbidden_note_owner", owner: row.author });
    if (args.title !== undefined) {
      const title = toNullableString(args.title);
      if (!title) return out(400, { error: "invalid_title" });
      sets.push("title = ?");
      params.push(title);
    }
    if (args.body !== undefined) {
      sets.push("body = ?");
      params.push(toNullableString(args.body));
    }
    if (args.node_ids !== undefined) {
      const ids = parseNodeIds(args.node_ids);
      if (!Array.isArray(ids)) return ids;
      sets.push("node_ids = ?");
      params.push(JSON.stringify(ids));
    }
  }
  if (args.state !== undefined) {
    const state = toNullableString(args.state);
    const allowed = NOTE_STATES[row.kind] ?? [];
    if (!state || !allowed.includes(state)) return out(400, { error: "invalid_state", allowed });
    if (!own && !isAdmin && principal.role === "provisional") {
      return out(403, { error: "forbidden_tier", detail: "changing another author's note needs a contributor token" });
    }
    sets.push("state = ?", "state_reason = ?", "state_by = ?");
    params.push(state, toNullableString(args.reason), principal.handle);
  }
  if (sets.length === 0) return out(400, { error: "nothing_to_update", fields: ["state", "reason", "title", "body", "node_ids"] });

  sets.push("updated_at = ?");
  params.push(nowIso(), id);
  await db.prepare(`UPDATE notes SET ${sets.join(", ")} WHERE id = ?`).bind(...params).run();
  const updated = await db.prepare("SELECT * FROM notes WHERE id = ?").bind(id).first<NoteRow>();
  return out(200, { ok: true, note: updated ? deserializeNote(updated) : null });
};

// ---------------------------------------------------------------------------
// Search (LIKE over trials and notes)
//
// Not FTS5: D1 cannot export a database that contains virtual tables, and export is
// the backup path. Every term must appear (AND); title hits rank first, then recency.
// One search reads every node and note row, so results are capped and edge-cached.
// ---------------------------------------------------------------------------

export const NOTE_SEARCH_TEXT = "(title || ' ' || coalesce(body, '') || ' ' || author || ' ' || id)";

export function makeSnippet(text: string, terms: string[], width = 80): string {
  const lower = text.toLowerCase();
  let at = -1;
  let term = "";
  for (const t of terms) {
    const i = lower.indexOf(t.toLowerCase());
    if (i >= 0 && (at < 0 || i < at)) {
      at = i;
      term = t;
    }
  }
  if (at < 0) return text.slice(0, width * 2);
  const start = Math.max(0, at - width);
  const end = Math.min(text.length, at + term.length + width);
  const hit = text.slice(at, at + term.length);
  return `${start > 0 ? "…" : ""}${text.slice(start, at)}[${hit}]${text.slice(at + term.length, end)}${end < text.length ? "…" : ""}`;
}

/** True when older trials or notes exist beyond the search window. */
export async function searchWindowTruncated(db: D1DatabaseLike, lane: string | null, kind: string | null): Promise<boolean> {
  if (kind !== "note" && (await totalTrials(db, lane)) > LIMITS.searchWindow) return true;
  if (kind === "node") return false;
  const older = await db
    .prepare(`SELECT 1 AS x FROM notes${lane ? " WHERE lane = ?" : ""} ORDER BY updated_at DESC, id DESC LIMIT 1 OFFSET ?`)
    .bind(...(lane ? [lane] : []), LIMITS.searchWindow)
    .first<{ x: number }>();
  return Boolean(older);
}

export const opSearch: Op = async (ctx, args) => {
  const q = toNullableString(args.q);
  if (!q) return out(400, { error: "missing_required_fields", required: ["q"] });
  if (q.length > LIMITS.queryChars) return out(400, { error: "field_too_long", field: "q", max: LIMITS.queryChars });
  const terms = searchTerms(q);
  if (terms.length === 0) return out(400, { error: "empty_query" });
  const lane = toNullableString(args.lane);
  const kind = toNullableString(args.kind);
  if (kind && kind !== "node" && kind !== "note") return out(400, { error: "invalid_kind", allowed: ["node", "note"] });
  const limit = clampLimit(args.limit, 20, LIMITS.searchLimitMax);
  const offset = Math.min(clampOffset(args.offset), LIMITS.searchOffsetMax);
  const patterns = terms.map(likePattern);

  // Each arm scans only the newest LIMITS.searchWindow trials / notes (of the lane, when given).
  const arm = (table: "nodes" | "notes"): { sql: string; params: unknown[] } => {
    const text = table === "nodes" ? NODE_SEARCH_TEXT : NOTE_SEARCH_TEXT;
    const where = patterns.map(() => `${text} LIKE ? ESCAPE '\\'`);
    const newest = table === "nodes" ? "created_at DESC, id DESC" : "updated_at DESC, id DESC";
    const windowed = `(SELECT * FROM ${table}${lane ? " WHERE lane = ?" : ""} ORDER BY ${newest} LIMIT ?) AS ${table}`;
    const params: unknown[] = [patterns[0], ...(lane ? [lane] : []), LIMITS.searchWindow, ...patterns];
    const cols = table === "nodes"
      ? "'node' AS kind, id, lane, title, author, decision, state, verified, soft_min_eff, claimed_speedup, verified_speedup, yardstick, source_sha, NULL AS note_kind, created_at, created_at AS updated_at, coalesce(hypothesis, '') AS text"
      : "'note' AS kind, id, lane, title, author, NULL AS decision, state, 0 AS verified, NULL AS soft_min_eff, NULL AS claimed_speedup, NULL AS verified_speedup, NULL AS yardstick, NULL AS source_sha, kind AS note_kind, created_at, updated_at, coalesce(body, '') AS text";
    return {
      sql: `SELECT ${cols}, (coalesce(title, '') LIKE ? ESCAPE '\\') AS title_hit FROM ${windowed} WHERE ${where.join(" AND ")}`,
      params,
    };
  };
  const arms = (kind ? [kind === "node" ? "nodes" : "notes"] : ["nodes", "notes"]).map((t) => arm(t as "nodes" | "notes"));
  const res = await ctx.env.DB
    .prepare(
      `SELECT * FROM (${arms.map((a) => a.sql).join(" UNION ALL ")})
       ORDER BY title_hit DESC, updated_at DESC, id DESC LIMIT ? OFFSET ?`
    )
    .bind(...arms.flatMap((a) => a.params), limit, offset)
    .all<Record<string, unknown>>();
  const rows = res.results ?? [];

  const results = rows.map((r) => {
    const title = (r.title as string | null) ?? null;
    const text = String(r.text ?? "");
    const inText = terms.some((t) => text.toLowerCase().includes(t.toLowerCase()));
    const snippet = makeSnippet(inText ? text : title ?? text, terms);
    const base = { kind: r.kind as string, id: r.id as string, lane: (r.lane as string | null) ?? null, title, author: (r.author as string | null) ?? null, snippet };
    if (r.kind === "node") {
      return {
        ...base,
        decision: r.decision as string,
        state: (r.state as string | null) ?? (r.verified ? "verified" : "unverified"),
        soft_min_eff: toFiniteNumber(r.soft_min_eff),
        claimed_speedup: toFiniteNumber(r.claimed_speedup),
        verified_speedup: toFiniteNumber(r.verified_speedup),
        yardstick: (r.yardstick as string | null) ?? null,
        has_source: Boolean(r.source_sha),
        created_at: r.created_at as string,
      };
    }
    return {
      ...base,
      note_kind: r.note_kind as string,
      state: r.state as string,
      created_at: r.created_at as string,
      updated_at: r.updated_at as string,
    };
  });
  return out(200, {
    q,
    terms,
    lane,
    kind,
    results,
    count: results.length,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, rows.length, null, LIMITS.searchOffsetMax),
    search_window: LIMITS.searchWindow,
    window_truncated: await searchWindowTruncated(ctx.env.DB, lane, kind),
  });
};

