// Pure helpers, validation utilities, edge-cache canonicalization, and JSON I/O.

import type { Args, CacheLike, D1Result, Env, EnvNumber, Outcome } from "./types.ts";
import { CORS_HEADERS, ID_RULE, SIMPLE_ID_RE } from "./config.ts";

export function badIdentifier(args: Args, idFields: string[]): Outcome | null {
  for (const f of idFields) {
    const v = toNullableString(args[f]);
    if (v !== null && !SIMPLE_ID_RE.test(v)) {
      return out(400, { error: "invalid_identifier", field: f, rule: ID_RULE });
    }
  }
  return null;
}

export function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
      ...extraHeaders,
    },
  });
}

export function out(status: number, body: Record<string, unknown>): Outcome {
  return { status, body };
}

export function envLimit(value: EnvNumber, fallback: number): number {
  if (value === undefined || value === null || value === "") return fallback;
  const num = Number(value);
  return Number.isFinite(num) && num >= 0 ? Math.trunc(num) : fallback;
}

export function nowIso(): string {
  return new Date().toISOString();
}

export function utcDay(offsetDays = 0): string {
  return new Date(Date.now() + offsetDays * 86_400_000).toISOString().slice(0, 10);
}

export function getEdgeCache(env: Env): CacheLike | null {
  if (env.CACHE) return env.CACHE;
  const globalCaches = (globalThis as unknown as { caches?: { default?: CacheLike } }).caches;
  return globalCaches?.default ?? null;
}

export function queryArgs(url: URL): Record<string, string> {
  return Object.fromEntries(url.searchParams.entries());
}

export function canonicalQuery(query: Record<string, string>, allowed: readonly string[]): string {
  const params = new URLSearchParams();
  for (const key of allowed) {
    const val = query[key];
    if (val !== undefined && val !== "") params.set(key, val);
  }
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

export function canonicalPublicCacheKey(url: URL, query: Record<string, string>): Request | null {
  const { origin, pathname } = url;
  const key = (qs: string) => new Request(`${origin}${pathname}${qs}`, { method: "GET" });
  if (pathname === "/api/health") return key("");
  if (pathname === "/api/overview") return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "provenance"]));
  if (pathname === "/api/leaderboard") {
    return key(
      canonicalQuery(query, [
        "arena", "profile", "hardware_profile", "suite", "access", "access_contract",
        "output", "output_contract", "workload", "role", "certified", "harlequin_id",
        "provenance", "verification_tier", "latest_per_family", "limit",
      ])
    );
  }
  if (pathname === "/api/progression") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite", "after", "limit"]));
  }
  if (pathname === "/api/submissions") {
    return key(
      canonicalQuery(query, [
        "arena", "profile", "hardware_profile", "suite", "method_family", "role",
        "state", "verification_tier", "author", "harlequin_id", "step", "q", "limit", "offset",
      ])
    );
  }
  if (pathname.startsWith("/api/submissions/") && pathname.length > "/api/submissions/".length) {
    return key("");
  }
  if (pathname === "/api/pareto") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite", "access", "access_contract", "provenance", "certified"]));
  }
  if (pathname === "/api/negative-memory") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite", "failure_mode", "limit", "offset"]));
  }
  if (pathname === "/api/yardstick-fidelity") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite"]));
  }
  if (pathname === "/api/featured") return key("");
  if (pathname === "/api/contributors") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite", "limit", "exclude_archived"]));
  }
  if (pathname === "/api/pick-task") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile"]));
  }
  if (pathname === "/api/claims") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite"]));
  }
  if (pathname === "/api/attempts") {
    return key(
      canonicalQuery(query, [
        "arena", "niche", "outcome", "agent_id", "model_id", "submission_id", "q", "limit", "offset",
      ])
    );
  }
  if (pathname === "/api/elites") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite", "niche"]));
  }
  if (pathname === "/api/check-frontier") {
    const ledgerRaw = (query.include_ledger ?? "").trim().toLowerCase();
    const parentsRaw = (query.include_parents ?? "").trim().toLowerCase();
    if (
      ledgerRaw === "1" ||
      ledgerRaw === "true" ||
      ledgerRaw === "yes" ||
      parentsRaw === "1" ||
      parentsRaw === "true" ||
      parentsRaw === "yes"
    ) {
      return null;
    }
    return key(
      canonicalQuery(query, [
        "arena",
        "profile",
        "hardware_profile",
        "suite",
        "niche",
      ])
    );
  }
  if (pathname === "/api/sample-parents") {
    const seed = (query.seed ?? "").trim();
    if (!seed) return null;
    return key(
      canonicalQuery(query, [
        "arena",
        "profile",
        "hardware_profile",
        "suite",
        "language",
        "temperature",
        "seed",
        "exclude",
        "island",
        "pod",
        "pod_id",
        "include_source",
      ])
    );
  }
  if (pathname === "/api/notes") {
    return key(canonicalQuery(query, ["arena", "profile", "hardware_profile", "suite", "kind", "state", "author", "limit", "offset"]));
  }
  if (pathname.startsWith("/api/notes/") && pathname.length > "/api/notes/".length) return key("");
  if (pathname === "/api/search") {
    return key(canonicalQuery(query, ["q", "arena", "profile", "hardware_profile", "kind", "limit", "offset"]));
  }
  if (pathname === "/api/model-bench") {
    return key(
      canonicalQuery(query, [
        "arena",
        "profile",
        "hardware_profile",
        "suite",
        "codex_mode",
        "protocol_id",
        "release_id",
        "model",
        "harness",
        "limit",
      ])
    );
  }
  if (pathname.startsWith("/api/model-bench/") && pathname.length > "/api/model-bench/".length) {
    return key("");
  }
  return null;
}

export function timingSafeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

export function bytesToHex(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 1) {
    s += bytes[i].toString(16).padStart(2, "0");
  }
  return s;
}

export async function sha256Hex(input: string | Uint8Array<ArrayBuffer>): Promise<string> {
  const data = typeof input === "string" ? new TextEncoder().encode(input) : input;
  const digest = await crypto.subtle.digest("SHA-256", data);
  return bytesToHex(new Uint8Array(digest));
}

export async function hmacSha256Bytes(secret: string, message: string): Promise<Uint8Array> {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
  return new Uint8Array(sig);
}

export function randomToken(prefix: string, bytes = 24): string {
  const buf = new Uint8Array(bytes);
  crypto.getRandomValues(buf);
  return `${prefix}${bytesToHex(buf)}`;
}

export function utf8Length(s: string): number {
  return new TextEncoder().encode(s).length;
}

export function sanitizeHandle(raw: unknown): string | null {
  const s = toNullableString(raw);
  if (!s) return null;
  if (!/^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,39}$/.test(s)) return null;
  return s;
}

export function parseJsonSafe<T>(raw: string | null | undefined, fallback: T): T {
  if (raw == null || raw === "") return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function toFiniteNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === "" || typeof value === "boolean") return null;
  const num = Number(value);
  return Number.isFinite(num) ? num : null;
}

export function toFiniteInt(value: unknown): number | null {
  const num = toFiniteNumber(value);
  return num === null ? null : Math.trunc(num);
}

export function toNullableString(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  const s = String(value).trim();
  return s.length > 0 ? s : null;
}

export function toBool(value: unknown): boolean {
  return value === true || value === 1 || value === "1" || value === "true";
}

export function toNullableBoolInt(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  if (value === true || value === 1 || value === "1" || value === "true") return 1;
  if (value === false || value === 0 || value === "0" || value === "false") return 0;
  return null;
}

export function serializeJsonField(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") {
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  return JSON.stringify(value);
}

export function clampLimit(raw: unknown, fallback: number, max: number): number {
  const parsed = Math.trunc(Number(raw));
  if (raw === undefined || raw === null || raw === "" || !Number.isFinite(parsed) || parsed <= 0) {
    return fallback;
  }
  return Math.min(parsed, max);
}

export const OFFSET_MAX = 10_000;

export function clampOffset(raw: unknown): number {
  const parsed = Math.trunc(Number(raw));
  return Number.isFinite(parsed) && parsed > 0 ? Math.min(parsed, OFFSET_MAX) : 0;
}

export function nextOffset(
  offset: number,
  limit: number,
  returned: number,
  total: number | null,
  cap = OFFSET_MAX
): number | null {
  const next = offset + limit;
  if (returned < limit || next > cap) return null;
  return total !== null && next >= total ? null : next;
}

export function tooLongField(args: Args, caps: Record<string, number>): { field: string; max: number } | null {
  for (const [field, max] of Object.entries(caps)) {
    const val = args[field];
    if (typeof val === "string" && val.length > max) return { field, max };
  }
  return null;
}

export function placeholders(n: number): string {
  return new Array(n).fill("?").join(", ");
}

export function changesOf(res: D1Result): number {
  return Number((res.meta as { changes?: number } | undefined)?.changes ?? 0);
}

export type BodyResult = { ok: true; value: Args } | { ok: false; outcome: Outcome };

export async function readJsonBody(request: Request, maxBytes: number, allowEmpty = false): Promise<BodyResult> {
  const tooLarge: BodyResult = {
    ok: false,
    outcome: out(413, { error: "payload_too_large", max_bytes: maxBytes }),
  };
  const lengthHeader = request.headers.get("Content-Length");
  if (lengthHeader !== null && Number(lengthHeader) > maxBytes) return tooLarge;

  const chunks: Uint8Array[] = [];
  let total = 0;
  if (request.body) {
    const reader = request.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        return tooLarge;
      }
      chunks.push(value);
    }
  }
  if (total === 0 && allowEmpty) return { ok: true, value: {} };
  const buf = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    buf.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    const parsed: unknown = JSON.parse(new TextDecoder().decode(buf));
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return { ok: true, value: parsed as Args };
    }
  } catch {
    // fall through
  }
  return { ok: false, outcome: out(400, { error: "invalid_json" }) };
}
