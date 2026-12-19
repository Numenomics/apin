/**
 * apin Flywheel Worker: unified research DAG, 3 unified arenas, verifier-owned scoring,
 * two-level elevator pitches, negative memory, Pareto frontiers, DuoDiscover yardstick fidelity,
 * claim ledger, MCP server, and static editorial website.
 */

import type { Args, AuthPrincipal, Env, ExecutionContextLike, Op } from "./types.ts";
import { CORS_HEADERS, LIMITS, PUBLIC_READ_CACHE_SECONDS } from "./config.ts";
import {
  canonicalPublicCacheKey,
  getEdgeCache,
  jsonResponse,
  queryArgs,
  readJsonBody,
} from "./utils.ts";
import { authenticate, consumeWrite } from "./auth.ts";
import {
  opGetSource,
  opGetSubmission,
  opLeaderboard,
  opListSubmissions,
  opOverview,
  opPostSubmission,
  opProgression,
  opSetSubmissionState,
} from "./routes/submissions.ts";
import { opVerifyClaim, opVerifyQueue, opVerifyResult } from "./routes/verify.ts";
import {
  opContributors,
  opFeatured,
  opNegativeMemory,
  opPareto,
  opPickTask,
  opYardstickFidelity,
} from "./routes/insights.ts";
import { opCreateClaim, opListClaims, opPatchClaim } from "./routes/claims.ts";
import { opCreateNote, opGetNote, opListNotes, opSearch, opUpdateNote } from "./routes/notes.ts";
import {
  opAdminDeleteSubmission,
  opAdminHandle,
  opAdminListKeys,
  opAdminMintKey,
  opAdminRecomputeFrontiers,
  opAdminRevokeKey,
  opAdminVerifySubmission,
  opHealth,
  opRegister,
} from "./routes/admin.ts";
import { handleMcp } from "./mcp.ts";
import { opGetModelBench, opListModelBench, opPostModelBench } from "./routes/model_bench.ts";
import {
  JOIN_TEXT,
  opAdminLeanVerify,
  opCheckArenaFrontier,
  opGetElites,
  opListAttempts,
  opReportAttempt,
  opSampleParents,
} from "./routes/autoresearch.ts";

export type {
  ApiKeyRow,
  AssetsBindingLike,
  AttemptRow,
  AuthPrincipal,
  CacheLike,
  ClaimRow,
  D1DatabaseLike,
  D1PreparedStatement,
  D1Result,
  Env,
  ExecutionContextLike,
  LineageEntry,
  NoteRow,
  QueueRow,
  SubmissionRecord,
  SubmissionRow,
  ViewStatRow,
} from "./types.ts";

type Access = "public" | "write" | "admin";

interface Route {
  method: string;
  pattern: RegExp;
  params?: string[];
  access: Access;
  body?: number;
  allowEmptyBody?: boolean;
  op: Op;
}

const ROUTES: Route[] = [
  // Public reads
  { method: "GET", pattern: /^\/api\/health$/, access: "public", op: opHealth },
  { method: "GET", pattern: /^\/api\/overview$/, access: "public", op: opOverview },
  { method: "GET", pattern: /^\/api\/leaderboard$/, access: "public", op: opLeaderboard },
  { method: "GET", pattern: /^\/api\/progression$/, access: "public", op: opProgression },
  { method: "GET", pattern: /^\/api\/submissions$/, access: "public", op: opListSubmissions },
  { method: "GET", pattern: /^\/api\/submissions\/([^/]+)\/source$/, params: ["id"], access: "public", op: opGetSource },
  { method: "GET", pattern: /^\/api\/submissions\/([^/]+)$/, params: ["id"], access: "public", op: opGetSubmission },
  { method: "GET", pattern: /^\/api\/pareto$/, access: "public", op: opPareto },
  { method: "GET", pattern: /^\/api\/negative-memory$/, access: "public", op: opNegativeMemory },
  { method: "GET", pattern: /^\/api\/yardstick-fidelity$/, access: "public", op: opYardstickFidelity },
  { method: "GET", pattern: /^\/api\/featured$/, access: "public", op: opFeatured },
  { method: "GET", pattern: /^\/api\/contributors$/, access: "public", op: opContributors },
  { method: "GET", pattern: /^\/api\/pick-task$/, access: "public", op: opPickTask },
  { method: "GET", pattern: /^\/api\/claims$/, access: "public", op: opListClaims },
  { method: "GET", pattern: /^\/api\/notes$/, access: "public", op: opListNotes },
  { method: "GET", pattern: /^\/api\/notes\/([^/]+)$/, params: ["id"], access: "public", op: opGetNote },
  { method: "GET", pattern: /^\/api\/search$/, access: "public", op: opSearch },
  { method: "GET", pattern: /^\/api\/verify\/queue$/, access: "public", op: opVerifyQueue },
  { method: "GET", pattern: /^\/api\/model-bench$/, access: "public", op: opListModelBench },
  { method: "GET", pattern: /^\/api\/model-bench\/([^/]+)$/, params: ["id"], access: "public", op: opGetModelBench },
  { method: "GET", pattern: /^\/api\/attempts$/, access: "public", op: opListAttempts },
  { method: "GET", pattern: /^\/api\/elites$/, access: "public", op: opGetElites },
  { method: "GET", pattern: /^\/api\/sample-parents$/, access: "public", op: opSampleParents },
  { method: "GET", pattern: /^\/api\/check-frontier$/, access: "public", op: opCheckArenaFrontier },

  // Open self-registration
  { method: "POST", pattern: /^\/api\/register$/, access: "public", body: LIMITS.registerBodyBytes, op: opRegister },

  // Authenticated writes
  { method: "POST", pattern: /^\/api\/submissions$/, access: "write", body: LIMITS.submissionBodyBytes, op: opPostSubmission },
  {
    method: "POST",
    pattern: /^\/api\/submissions\/([^/]+)\/state$/,
    params: ["id"],
    access: "write",
    body: LIMITS.smallBodyBytes,
    op: opSetSubmissionState,
  },
  { method: "POST", pattern: /^\/api\/attempts$/, access: "write", body: LIMITS.noteBodyBytes, op: opReportAttempt },
  { method: "POST", pattern: /^\/api\/claims$/, access: "write", body: LIMITS.smallBodyBytes, op: opCreateClaim },
  {
    method: "PATCH",
    pattern: /^\/api\/claims\/([^/]+)$/,
    params: ["id"],
    access: "write",
    body: LIMITS.smallBodyBytes,
    op: opPatchClaim,
  },
  { method: "POST", pattern: /^\/api\/notes$/, access: "write", body: LIMITS.noteBodyBytes, op: opCreateNote },
  {
    method: "PATCH",
    pattern: /^\/api\/notes\/([^/]+)$/,
    params: ["id"],
    access: "write",
    body: LIMITS.noteBodyBytes,
    op: opUpdateNote,
  },
  {
    method: "POST",
    pattern: /^\/api\/verify\/claim$/,
    access: "write",
    body: LIMITS.smallBodyBytes,
    allowEmptyBody: true,
    op: opVerifyClaim,
  },
  {
    method: "POST",
    pattern: /^\/api\/verify\/([^/]+)\/result$/,
    params: ["id"],
    access: "write",
    body: LIMITS.verifyResultBodyBytes,
    op: opVerifyResult,
  },

  // Maintainer routes
  { method: "GET", pattern: /^\/api\/admin\/keys$/, access: "admin", op: opAdminListKeys },
  { method: "POST", pattern: /^\/api\/admin\/keys$/, access: "admin", body: LIMITS.smallBodyBytes, op: opAdminMintKey },
  { method: "DELETE", pattern: /^\/api\/admin\/keys\/([^/]+)$/, params: ["id"], access: "admin", op: opAdminRevokeKey },
  {
    method: "POST",
    pattern: /^\/api\/admin\/handles\/([^/]+)\/(promote|revoke|purge)$/,
    params: ["handle", "action"],
    access: "admin",
    body: LIMITS.smallBodyBytes,
    allowEmptyBody: true,
    op: opAdminHandle,
  },
  {
    method: "POST",
    pattern: /^\/api\/admin\/submissions\/([^/]+)\/verify$/,
    params: ["id"],
    access: "admin",
    body: LIMITS.verifyResultBodyBytes,
    allowEmptyBody: true,
    op: opAdminVerifySubmission,
  },
  {
    method: "DELETE",
    pattern: /^\/api\/admin\/submissions\/([^/]+)$/,
    params: ["id"],
    access: "admin",
    op: opAdminDeleteSubmission,
  },
  {
    method: "POST",
    pattern: /^\/api\/admin\/recompute-frontiers$/,
    access: "admin",
    op: opAdminRecomputeFrontiers,
  },
  {
    method: "POST",
    pattern: /^\/api\/admin\/lean-verify$/,
    access: "admin",
    body: LIMITS.smallBodyBytes,
    op: opAdminLeanVerify,
  },
  {
    method: "POST",
    pattern: /^\/api\/admin\/verify$/,
    access: "admin",
    body: LIMITS.smallBodyBytes,
    op: opAdminLeanVerify,
  },
  {
    method: "POST",
    pattern: /^\/api\/model-bench$/,
    access: "admin",
    body: LIMITS.submissionBodyBytes,
    op: opPostModelBench,
  },
];

function safeDecode(raw: string): string | null {
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
}

async function dispatch(
  request: Request,
  env: Env,
  url: URL,
  method: string,
  query: Record<string, string>
): Promise<Response | null> {
  for (const route of ROUTES) {
    if (route.method !== method) continue;
    const m = route.pattern.exec(url.pathname);
    if (!m) continue;

    const pathArgs: Args = {};
    for (let i = 0; i < (route.params ?? []).length; i += 1) {
      const decoded = safeDecode(m[i + 1]);
      if (decoded === null) return jsonResponse({ error: "invalid_path" }, 400);
      pathArgs[(route.params as string[])[i]] = decoded;
    }

    if (route.body !== undefined) {
      const declared = request.headers.get("Content-Length");
      if (declared !== null && Number(declared) > route.body) {
        return jsonResponse({ error: "payload_too_large", max_bytes: route.body }, 413);
      }
    }

    let principal: AuthPrincipal | null = null;
    if (route.access !== "public") {
      principal = await authenticate(request, env);
      if (!principal) return jsonResponse({ error: "unauthorized" }, 401);
      if (route.access === "admin" && principal.role !== "admin") {
        return jsonResponse({ error: "forbidden_admin_only" }, 403);
      }
      if (route.access === "write") {
        const limited = await consumeWrite(env, principal);
        if (limited) return jsonResponse(limited.body, limited.status);
      }
    }

    let args: Args;
    if (route.body !== undefined) {
      const parsed = await readJsonBody(request, route.body, route.allowEmptyBody ?? false);
      if (!parsed.ok) return jsonResponse(parsed.outcome.body, parsed.outcome.status);
      args = parsed.value;
    } else {
      args = query;
    }

    const outcome = await route.op({ env, request, principal }, { ...args, ...pathArgs });
    return jsonResponse(outcome.body, outcome.status, outcome.headers);
  }
  return null;
}

export async function handleRequest(
  request: Request,
  env: Env,
  ctx?: ExecutionContextLike
): Promise<Response> {
  const url = new URL(request.url);
  const { pathname } = url;
  const method = request.method.toUpperCase();

  // One-click agent onboarding: plain text at /join.txt (and /api/join.txt alias),
  // served before static assets so no public/join.txt file can shadow the guide.
  if (pathname === "/join.txt" || pathname === "/api/join.txt") {
    if (method !== "GET") {
      return new Response("Method Not Allowed\n", {
        status: 405,
        headers: { "Content-Type": "text/plain; charset=utf-8", ...CORS_HEADERS },
      });
    }
    return new Response(JOIN_TEXT, {
      status: 200,
      headers: { "Content-Type": "text/plain; charset=utf-8", ...CORS_HEADERS },
    });
  }

  if (!pathname.startsWith("/api/")) {
    if (env.ASSETS) return env.ASSETS.fetch(request);
    return jsonResponse({ error: "not_found", path: pathname }, 404);
  }
  if (method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }

  const query = queryArgs(url);
  const cacheKey = method === "GET" ? canonicalPublicCacheKey(url, query) : null;
  const edgeCache = cacheKey ? getEdgeCache(env) : null;
  if (cacheKey && edgeCache) {
    const cached = await edgeCache.match(cacheKey);
    if (cached) return cached;
  }

  const finalizePublicRead = (resp: Response): Response => {
    if (resp.status !== 200) return resp;
    if (!cacheKey) {
      if (
        method === "GET" &&
        (pathname === "/api/sample-parents" || pathname === "/api/check-frontier") &&
        !resp.headers.has("Cache-Control")
      ) {
        const headers = new Headers(resp.headers);
        headers.set("Cache-Control", "no-store");
        return new Response(resp.body, { status: resp.status, headers });
      }
      return resp;
    }
    const headers = new Headers(resp.headers);
    if (!headers.has("Cache-Control")) {
      headers.set(
        "Cache-Control",
        `public, max-age=${PUBLIC_READ_CACHE_SECONDS}, s-maxage=${PUBLIC_READ_CACHE_SECONDS}`
      );
    }
    const cachedResp = new Response(resp.body, { status: resp.status, headers });
    if (edgeCache) {
      const putPromise = edgeCache.put(cacheKey, cachedResp.clone());
      if (ctx) ctx.waitUntil(putPromise);
      else putPromise.catch(() => {});
    }
    return cachedResp;
  };

  try {
    if (pathname === "/api/mcp" && method === "POST") {
      return await handleMcp(request, env);
    }
    const resp = await dispatch(request, env, url, method, query);
    if (resp) return finalizePublicRead(resp);
    return jsonResponse({ error: "not_found", path: pathname }, 404);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return jsonResponse({ error: "internal_error", message }, 500);
  }
}

export default {
  fetch(request: Request, env: Env, ctx?: ExecutionContextLike): Promise<Response> {
    return handleRequest(request, env, ctx);
  },
};
