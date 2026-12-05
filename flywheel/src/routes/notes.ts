// Notes (hypotheses & insights) scoped to v3 arenas + unified bounded search across submissions & notes.

import type { Args, AuthPrincipal, D1PreparedStatement, NoteRow, Op, Outcome } from "../types.ts";
import {
  ARENAS,
  HARDWARE_PROFILES,
  ID_RULE,
  LIMITS,
  NOTE_STATES,
  SIMPLE_ID_RE,
} from "../config.ts";
import {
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
import {
  ARENA_SET,
  likePattern,
  runBatch,
  searchTerms,
  SUBMISSION_SEARCH_TEXT,
} from "../db.ts";

const PROFILE_SET = new Set<string>(HARDWARE_PROFILES);

export function deserializeNote(row: NoteRow) {
  const ids = parseJsonSafe<unknown>(row.submission_ids, []);
  return {
    id: row.id,
    kind: row.kind,
    arena: row.arena ?? null,
    hardware_profile: row.hardware_profile ?? null,
    suite: row.suite ?? null,
    title: row.title,
    body: row.body ?? null,
    state: row.state,
    state_reason: row.state_reason ?? null,
    state_by: row.state_by ?? null,
    author: row.author,
    submission_ids: Array.isArray(ids) ? ids.map((x) => String(x)) : [],
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

function parseSubmissionIds(raw: unknown): string[] | Outcome {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) {
    return out(400, { error: "invalid_submission_ids", detail: "expected an array of submission ids" });
  }
  if (raw.length > LIMITS.maxNoteLinks) {
    return out(400, { error: "too_many_submission_ids", max: LIMITS.maxNoteLinks });
  }
  const ids: string[] = [];
  for (const item of raw) {
    const s = toNullableString(item);
    if (!s || !SIMPLE_ID_RE.test(s)) {
      return out(400, { error: "invalid_identifier", field: "submission_ids", rule: ID_RULE });
    }
    if (!ids.includes(s)) ids.push(s);
  }
  return ids;
}

function validateNoteText(args: Args): Outcome | null {
  const long = tooLongField(args, {
    title: LIMITS.noteTitleChars,
    body: LIMITS.noteBodyChars,
    reason: LIMITS.reasonChars,
  });
  return long ? out(400, { error: "field_too_long", ...long }) : null;
}

export const opCreateNote: Op = async (ctx, args) => {
  const db = ctx.env.DB;
  const principal = ctx.principal as AuthPrincipal;
  const kind = toNullableString(args.kind);
  const title = toNullableString(args.title);
  if (!kind || !title) {
    return out(400, { error: "missing_required_fields", required: ["kind", "title"] });
  }
  const states = NOTE_STATES[kind];
  if (!states) return out(400, { error: "invalid_kind", allowed: Object.keys(NOTE_STATES) });

  const tooLong = validateNoteText(args);
  if (tooLong) return tooLong;

  const arena = toNullableString(args.arena);
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const hardwareProfile = toNullableString(args.hardware_profile ?? args.profile);
  if (hardwareProfile && !PROFILE_SET.has(hardwareProfile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const suite = toNullableString(args.suite);
  if (suite && !SIMPLE_ID_RE.test(suite)) {
    return out(400, { error: "invalid_identifier", field: "suite", rule: ID_RULE });
  }

  const state = toNullableString(args.state) ?? "open";
  if (!states.includes(state)) return out(400, { error: "invalid_state", allowed: states });

  const subIds = parseSubmissionIds(args.submission_ids);
  if (!Array.isArray(subIds)) return subIds;

  const id = randomToken("note_", 9);
  const now = nowIso();
  const stmts: D1PreparedStatement[] = [
    db
      .prepare(
        `INSERT INTO notes (id, kind, arena, hardware_profile, suite, title, body, state, state_reason, state_by, author, submission_ids, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?)`
      )
      .bind(
        id,
        kind,
        arena,
        hardwareProfile,
        suite,
        title,
        toNullableString(args.body),
        state,
        principal.handle,
        JSON.stringify(subIds),
        now,
        now
      ),
    ...subIds.map((sid) =>
      db.prepare("INSERT OR IGNORE INTO note_links (note_id, submission_id) VALUES (?, ?)").bind(id, sid)
    ),
  ];
  await runBatch(db, stmts);

  const row = await db.prepare("SELECT * FROM notes WHERE id = ?").bind(id).first<NoteRow>();
  return out(201, { ok: true, note: row ? deserializeNote(row) : null });
};

export const opListNotes: Op = async (ctx, args) => {
  const clauses: string[] = [];
  const params: unknown[] = [];

  const arena = toNullableString(args.arena);
  if (arena && arena !== "all") {
    if (!ARENA_SET.has(arena)) return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
    clauses.push("arena = ?");
    params.push(arena);
  }
  const profile = toNullableString(args.hardware_profile ?? args.profile);
  if (profile && profile !== "all") {
    if (!PROFILE_SET.has(profile)) {
      return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
    }
    clauses.push("hardware_profile = ?");
    params.push(profile);
  }
  for (const col of ["suite", "kind", "state", "author"]) {
    const val = toNullableString(args[col]);
    if (val) {
      clauses.push(col === "author" ? "lower(author) = lower(?)" : `${col} = ?`);
      params.push(val);
    }
  }

  const limit = clampLimit(args.limit, LIMITS.notesLimitDefault, LIMITS.notesLimitMax);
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
  const own = row.author.toLowerCase() === principal.handle.toLowerCase();
  const sets: string[] = [];
  const params: unknown[] = [];
  let newSubIds: string[] | null = null;

  const contentFields = ["title", "body", "submission_ids"].filter((f) => args[f] !== undefined);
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
    if (args.submission_ids !== undefined) {
      const ids = parseSubmissionIds(args.submission_ids);
      if (!Array.isArray(ids)) return ids;
      newSubIds = ids;
      sets.push("submission_ids = ?");
      params.push(JSON.stringify(ids));
    }
  }

  if (args.state !== undefined) {
    const state = toNullableString(args.state);
    const allowed = NOTE_STATES[row.kind] ?? [];
    if (!state || !allowed.includes(state)) return out(400, { error: "invalid_state", allowed });
    if (!own && !isAdmin && principal.role === "provisional") {
      return out(403, {
        error: "forbidden_tier",
        detail: "changing another author's note requires a contributor token",
      });
    }
    sets.push("state = ?", "state_reason = ?", "state_by = ?");
    params.push(state, toNullableString(args.reason), principal.handle);
  }

  if (sets.length === 0) {
    return out(400, { error: "nothing_to_update", fields: ["state", "reason", "title", "body", "submission_ids"] });
  }

  sets.push("updated_at = ?");
  params.push(nowIso(), id);

  const stmts: D1PreparedStatement[] = [
    db.prepare(`UPDATE notes SET ${sets.join(", ")} WHERE id = ?`).bind(...params),
  ];
  if (newSubIds !== null) {
    stmts.push(db.prepare("DELETE FROM note_links WHERE note_id = ?").bind(id));
    for (const sid of newSubIds) {
      stmts.push(db.prepare("INSERT OR IGNORE INTO note_links (note_id, submission_id) VALUES (?, ?)").bind(id, sid));
    }
  }
  await runBatch(db, stmts);

  const updated = await db.prepare("SELECT * FROM notes WHERE id = ?").bind(id).first<NoteRow>();
  return out(200, { ok: true, note: updated ? deserializeNote(updated) : null });
};

// ---------------------------------------------------------------------------
// Unified bounded search across v3 submissions (including elevator pitches!) and notes
// ---------------------------------------------------------------------------

const NOTE_SEARCH_TEXT = "(title || ' ' || coalesce(body, '') || ' ' || author || ' ' || id)";

function makeSnippet(text: string, terms: string[], width = 80): string {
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

export const opSearch: Op = async (ctx, args) => {
  const q = toNullableString(args.q);
  if (!q) return out(400, { error: "missing_required_fields", required: ["q"] });
  if (q.length > LIMITS.queryChars) {
    return out(400, { error: "field_too_long", field: "q", max: LIMITS.queryChars });
  }
  const terms = searchTerms(q);
  if (terms.length === 0) return out(400, { error: "empty_query" });

  const arena = toNullableString(args.arena);
  if (arena && !ARENA_SET.has(arena)) {
    return out(400, { error: "invalid_arena", allowed: [...ARENAS] });
  }
  const profile = toNullableString(args.hardware_profile ?? args.profile);
  if (profile && !PROFILE_SET.has(profile)) {
    return out(400, { error: "invalid_hardware_profile", allowed: [...HARDWARE_PROFILES] });
  }
  const kind = toNullableString(args.kind);
  if (kind && kind !== "submission" && kind !== "note") {
    return out(400, { error: "invalid_kind", allowed: ["submission", "note"] });
  }

  const limit = clampLimit(args.limit, 20, LIMITS.searchLimitMax);
  const offset = Math.min(clampOffset(args.offset), LIMITS.searchOffsetMax);
  const patterns = terms.map(likePattern);

  const buildArm = (table: "submissions" | "notes"): { sql: string; params: unknown[] } => {
    const scopeWhere: string[] = [];
    const scopeParams: unknown[] = [];
    if (arena) {
      scopeWhere.push("arena = ?");
      scopeParams.push(arena);
    }
    if (profile) {
      scopeWhere.push("hardware_profile = ?");
      scopeParams.push(profile);
    }
    const scopeSql = scopeWhere.length ? ` WHERE ${scopeWhere.join(" AND ")}` : "";
    const textExpr = table === "submissions" ? SUBMISSION_SEARCH_TEXT : NOTE_SEARCH_TEXT;
    const matchClauses = patterns.map(() => `${textExpr} LIKE ? ESCAPE '\\'`);
    const newest = table === "submissions" ? "created_at DESC, id DESC" : "updated_at DESC, id DESC";
    const windowed = `(SELECT * FROM ${table}${scopeSql} ORDER BY ${newest} LIMIT ?) AS ${table}`;

    if (table === "submissions") {
      return {
        sql: `SELECT 'submission' AS kind, id, arena, hardware_profile, suite, method AS title,
                     author, state, role, primary_score, claimed_primary_score,
                     method_summary, delta_summary, NULL AS note_kind,
                     created_at, updated_at,
                     (coalesce(method_summary, '') || ' ' || coalesce(delta_summary, '') || ' ' || coalesce(hypothesis, '')) AS text,
                     (coalesce(method, '') LIKE ? ESCAPE '\\') AS title_hit
              FROM ${windowed}
              WHERE ${matchClauses.join(" AND ")}`,
        params: [patterns[0], ...scopeParams, LIMITS.searchWindow, ...patterns],
      };
    }
    return {
      sql: `SELECT 'note' AS kind, id, arena, hardware_profile, suite, title,
                   author, state, NULL AS role, NULL AS primary_score, NULL AS claimed_primary_score,
                   NULL AS method_summary, NULL AS delta_summary, kind AS note_kind,
                   created_at, updated_at,
                   coalesce(body, '') AS text,
                   (coalesce(title, '') LIKE ? ESCAPE '\\') AS title_hit
            FROM ${windowed}
            WHERE ${matchClauses.join(" AND ")}`,
      params: [patterns[0], ...scopeParams, LIMITS.searchWindow, ...patterns],
    };
  };

  const arms = (kind ? [kind === "submission" ? "submissions" : "notes"] : ["submissions", "notes"]).map((t) =>
    buildArm(t as "submissions" | "notes")
  );
  const res = await ctx.env.DB
    .prepare(
      `SELECT * FROM (${arms.map((a) => a.sql).join(" UNION ALL ")})
       ORDER BY title_hit DESC, updated_at DESC, id DESC
       LIMIT ? OFFSET ?`
    )
    .bind(...arms.flatMap((a) => a.params), limit, offset)
    .all<Record<string, unknown>>();

  const rows = res.results ?? [];
  const results = rows.map((r) => {
    const title = String(r.title ?? "");
    const text = String(r.text ?? "");
    const inText = terms.some((t) => text.toLowerCase().includes(t.toLowerCase()));
    const snippet = makeSnippet(inText ? text : title, terms);
    const base = {
      kind: String(r.kind),
      id: String(r.id),
      arena: (r.arena as string | null) ?? null,
      hardware_profile: (r.hardware_profile as string | null) ?? null,
      suite: (r.suite as string | null) ?? null,
      title,
      author: String(r.author ?? ""),
      state: String(r.state ?? ""),
      snippet,
      created_at: String(r.created_at),
      updated_at: String(r.updated_at),
    };
    if (r.kind === "submission") {
      return {
        ...base,
        role: String(r.role ?? "contender"),
        primary_score: toFiniteNumber(r.primary_score),
        claimed_primary_score: toFiniteNumber(r.claimed_primary_score),
        method_summary: (r.method_summary as string | null) ?? null,
        delta_summary: (r.delta_summary as string | null) ?? null,
      };
    }
    return {
      ...base,
      note_kind: String(r.note_kind ?? "note"),
    };
  });

  return out(200, {
    q,
    terms,
    arena,
    hardware_profile: profile,
    kind,
    results,
    count: results.length,
    limit,
    offset,
    next_offset: nextOffset(offset, limit, rows.length, null, LIMITS.searchOffsetMax),
    search_window: LIMITS.searchWindow,
  });
};
