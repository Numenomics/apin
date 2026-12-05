// Authentication, role resolution and per-token rate limiting.

import type { ApiKeyRow, AuthPrincipal, D1DatabaseLike, Env, Outcome, Role } from "./types.ts";
import { LIMITS } from "./config.ts";
import { envLimit, out, sha256Hex, timingSafeEqual, toBool, utcDay } from "./utils.ts";

// ---------------------------------------------------------------------------
// Auth, rate limits and request bodies
// ---------------------------------------------------------------------------

export function roleOf(raw: string): Role {
  if (raw === "admin") return "admin";
  if (raw === "provisional") return "provisional";
  return "contributor";
}

export async function authenticate(request: Request, env: Env): Promise<AuthPrincipal | null> {
  const configuredKey = env.FLYWHEEL_API_KEY?.trim();
  const authHeader = request.headers.get("Authorization") ?? "";
  const token = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";

  if (configuredKey && token.length > 0 && timingSafeEqual(token, configuredKey)) {
    return { role: "admin", keyId: "root-admin", handle: "admin", hourlyLimit: Number.POSITIVE_INFINITY };
  }

  if (token.length > 0) {
    const keyHash = await sha256Hex(token);
    const row = await env.DB.prepare(
      "SELECT id, handle, role, hourly_limit FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL LIMIT 1"
    )
      .bind(keyHash)
      .first<ApiKeyRow>();
    if (row) {
      const role = roleOf(row.role);
      const limit = Number.isFinite(Number(row.hourly_limit)) && Number(row.hourly_limit) > 0
        ? Math.trunc(Number(row.hourly_limit))
        : 120;
      return {
        role,
        keyId: row.id,
        handle: row.handle,
        hourlyLimit: role === "admin" ? Number.POSITIVE_INFINITY : limit,
      };
    }
  }

  // Fail closed: without FLYWHEEL_API_KEY nobody is maintainer, unless local development
  // opts in explicitly with FLYWHEEL_DEV_OPEN_ADMIN=1 (never set it on a deployed Worker).
  if (!configuredKey && toBool(String(env.FLYWHEEL_DEV_OPEN_ADMIN ?? "").trim().toLowerCase())) {
    return { role: "admin", keyId: "local-dev", handle: "admin", hourlyLimit: Number.POSITIVE_INFINITY };
  }
  return null;
}

export async function bumpCounter(db: D1DatabaseLike, key: string, bucket: string): Promise<number> {
  const row = await db
    .prepare(
      "INSERT INTO rate_limits (key_id, bucket, count) VALUES (?, ?, 1) ON CONFLICT(key_id, bucket) DO UPDATE SET count = count + 1 RETURNING count"
    )
    .bind(key, bucket)
    .first<{ count: number }>();
  return Number(row?.count ?? 1);
}

/** Consumes one write from the token's hourly bucket and, for provisional tokens, its daily bucket. */
export async function consumeWrite(env: Env, principal: AuthPrincipal): Promise<Outcome | null> {
  if (principal.role === "admin" || !Number.isFinite(principal.hourlyLimit)) return null;
  const hourBucket = new Date().toISOString().slice(0, 13); // UTC hour YYYY-MM-DDTHH
  const hourly = await bumpCounter(env.DB, principal.keyId, hourBucket);
  if (hourly > principal.hourlyLimit) {
    return out(429, { error: "rate_limit_exceeded", scope: "hourly", limit: principal.hourlyLimit, count: hourly });
  }
  if (principal.role === "provisional") {
    const dailyLimit = envLimit(env.FLYWHEEL_PROVISIONAL_DAILY_WRITES, LIMITS.provisionalDailyWrites);
    const daily = await bumpCounter(env.DB, `day:${principal.keyId}`, utcDay());
    if (daily > dailyLimit) {
      return out(429, { error: "rate_limit_exceeded", scope: "daily", limit: dailyLimit, count: daily });
    }
  }
  return null;
}

/**
 * New-trial budget for provisional tokens: per token and across all provisional tokens.
 * Every trial is read by /api/dag, so this bounds how fast open registration can grow it.
 */
export async function consumeProvisionalTrial(env: Env, principal: AuthPrincipal): Promise<Outcome | null> {
  const day = utcDay();
  const perToken = envLimit(env.FLYWHEEL_PROVISIONAL_TRIALS_PER_DAY, LIMITS.provisionalTrialsPerDay);
  const mine = await bumpCounter(env.DB, `trials:${principal.keyId}`, day);
  if (mine > perToken) {
    return out(429, { error: "rate_limit_exceeded", scope: "provisional_trials_daily", limit: perToken, count: mine });
  }
  const globalCap = envLimit(env.FLYWHEEL_PROVISIONAL_TRIALS_PER_DAY_GLOBAL, LIMITS.provisionalTrialsPerDayGlobal);
  const all = await bumpCounter(env.DB, "trials:provisional", day);
  if (all > globalCap) {
    return out(429, { error: "rate_limit_exceeded", scope: "provisional_trials_global_daily", limit: globalCap });
  }
  return null;
}

