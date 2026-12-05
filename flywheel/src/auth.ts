// Bearer token authentication and fixed-window rate limiting.

import type { ApiKeyRow, AuthPrincipal, D1DatabaseLike, Env, Outcome, Role } from "./types.ts";
import { LIMITS } from "./config.ts";
import { envLimit, out, sha256Hex, timingSafeEqual, utcDay } from "./utils.ts";

export function bearerToken(request: Request): string | null {
  const header = request.headers.get("Authorization") ?? "";
  if (!header.toLowerCase().startsWith("bearer ")) return null;
  const token = header.slice(7).trim();
  return token.length > 0 ? token : null;
}

export async function authenticate(request: Request, env: Env): Promise<AuthPrincipal | null> {
  const rootKey = env.FLYWHEEL_API_KEY?.trim();
  const token = bearerToken(request);

  if (!token) {
    if (!rootKey && env.FLYWHEEL_DEV_OPEN_ADMIN === "1") {
      return { role: "admin", keyId: "local-dev", handle: "local-dev", hourlyLimit: 10_000 };
    }
    return null;
  }

  if (rootKey && timingSafeEqual(token, rootKey)) {
    return { role: "admin", keyId: "root", handle: "maintainer", hourlyLimit: 10_000 };
  }

  const hash = await sha256Hex(token);
  const row = await env.DB
    .prepare("SELECT * FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL")
    .bind(hash)
    .first<ApiKeyRow>();
  if (!row) return null;

  const role: Role =
    row.role === "admin" ? "admin" : row.role === "provisional" ? "provisional" : "contributor";
  return {
    role,
    keyId: row.id,
    handle: row.handle,
    hourlyLimit: Math.max(1, Number(row.hourly_limit) || LIMITS.invitedHourlyWrites),
  };
}

export async function bumpCounter(db: D1DatabaseLike, key: string, bucket: string): Promise<number> {
  await db
    .prepare(
      `INSERT INTO rate_limits (key_id, bucket, count) VALUES (?, ?, 1)
       ON CONFLICT(key_id, bucket) DO UPDATE SET count = count + 1`
    )
    .bind(key, bucket)
    .run();
  const row = await db
    .prepare("SELECT count FROM rate_limits WHERE key_id = ? AND bucket = ?")
    .bind(key, bucket)
    .first<{ count: number }>();
  return Number(row?.count ?? 0);
}

export async function consumeWrite(env: Env, principal: AuthPrincipal): Promise<Outcome | null> {
  if (principal.role === "admin") return null;
  const now = new Date();
  const hourBucket = now.toISOString().slice(0, 13);
  const hourly = await bumpCounter(env.DB, principal.keyId, hourBucket);
  if (hourly > principal.hourlyLimit) {
    return out(429, {
      error: "rate_limited",
      scope: "hourly",
      limit: principal.hourlyLimit,
      retry_after: "next UTC hour",
    });
  }
  if (principal.role === "provisional") {
    const dailyLimit = envLimit(env.FLYWHEEL_PROVISIONAL_DAILY_WRITES, LIMITS.provisionalDailyWrites);
    const daily = await bumpCounter(env.DB, `day:${principal.keyId}`, utcDay());
    if (daily > dailyLimit) {
      return out(429, {
        error: "rate_limited",
        scope: "daily",
        limit: dailyLimit,
        retry_after: "tomorrow (UTC)",
      });
    }
  }
  return null;
}

export async function consumeProvisionalSubmission(env: Env, principal: AuthPrincipal): Promise<Outcome | null> {
  if (principal.role !== "provisional") return null;
  const day = utcDay();
  const perKeyLimit = envLimit(
    env.FLYWHEEL_PROVISIONAL_SUBMISSIONS_PER_DAY,
    LIMITS.provisionalSubmissionsPerDay
  );
  const perKey = await bumpCounter(env.DB, `sub-day:${principal.keyId}`, day);
  if (perKey > perKeyLimit) {
    return out(429, {
      error: "rate_limited",
      scope: "provisional_submissions_daily",
      limit: perKeyLimit,
      retry_after: "tomorrow (UTC)",
    });
  }
  const globalLimit = envLimit(
    env.FLYWHEEL_PROVISIONAL_SUBMISSIONS_PER_DAY_GLOBAL,
    LIMITS.provisionalSubmissionsPerDayGlobal
  );
  const globalCount = await bumpCounter(env.DB, "sub-day-global", day);
  if (globalCount > globalLimit) {
    return out(429, {
      error: "rate_limited",
      scope: "provisional_submissions_global_daily",
      limit: globalLimit,
      retry_after: "tomorrow (UTC)",
    });
  }
  return null;
}
