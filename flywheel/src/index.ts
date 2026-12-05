/**
 * apin Flywheel Worker: research DAG, claim ledger, verification queue, dashboard API and MCP server.
 *
 * Domain modules:
 *   - types.ts / config.ts / utils.ts / auth.ts / db.ts
 *   - routes/{nodes,claims,notes,verify,admin}.ts
 *   - mcp.ts
 */

import type { Args, AuthPrincipal, Env, ExecutionContextLike, Op } from "./types.ts";
import { CORS_HEADERS, LIMITS, PUBLIC_READ_CACHE_SECONDS, REAL_GATE } from "./config.ts";
import {
  canonicalPublicCacheKey,
  getEdgeCache,
  jsonResponse,
  queryArgs,
  readJsonBody,
} from "./utils.ts";
import { authenticate, consumeWrite } from "./auth.ts";
import {
  opDag,
  opFrontier,
  opGetNode,
  opGetSource,
  opLaneChart,
  opListNodes,
  opOverview,
  opPostNode,
  opRuns,
  opSetNodeState,
} from "./routes/nodes.ts";
import { opCreateClaim, opListClaims, opPatchClaim } from "./routes/claims.ts";
import { opCreateNote, opGetNote, opListNotes, opSearch, opUpdateNote } from "./routes/notes.ts";
import { opVerifyClaim, opVerifyQueue, opVerifyResult } from "./routes/verify.ts";
import { opNegativeMemory, opPareto } from "./routes/insights.ts";
import { opV3GetRun, opV3Leaderboard, opV3Overview, opV3PostRun, opV3VerifyRun } from "./routes/v3.ts";
import {
  opAdminDeleteNode,
  opAdminHandle,
  opAdminListKeys,
  opAdminMintKey,
  opAdminRevokeKey,
  opAdminVerifyNode,
  opHealth,
  opRegister,
} from "./routes/admin.ts";
import { handleMcp } from "./mcp.ts";

export { LIMITS, REAL_GATE };
export type {
  AlignmentPoint,
  ApiKeyRow,
  AuthPrincipal,
  AssetsBindingLike,
  CacheLike,
  ClaimRow,
  D1DatabaseLike,
  D1PreparedStatement,
  D1Result,
  DagEdge,
  Env,
  ExecutionContextLike,
  NodeRecord,
  NodeRow,
} from "./types.ts";

// ---------------------------------------------------------------------------
// REST router
// ---------------------------------------------------------------------------

type Access = "public" | "write" | "admin";

interface Route {
  method: string;
  pattern: RegExp;
  /** Names for the pattern's capture groups, merged into the op's args. */
  params?: string[];
  access: Access;
  /** Max request body in bytes; absent means the route takes no body (args come from the query). */
  body?: number;
  allowEmptyBody?: boolean;
  op: Op;
}

const ROUTES: Route[] = [
  { method: "GET", pattern: /^\/api\/health$/, access: "public", op: opHealth },
  { method: "GET", pattern: /^\/api\/dag$/, access: "public", op: opDag },
  { method: "GET", pattern: /^\/api\/frontier$/, access: "public", op: opFrontier },
  { method: "GET", pattern: /^\/api\/pareto$/, access: "public", op: opPareto },
  { method: "GET", pattern: /^\/api\/negative-memory$/, access: "public", op: opNegativeMemory },
  { method: "GET", pattern: /^\/api\/overview$/, access: "public", op: opOverview },
  { method: "GET", pattern: /^\/api\/runs$/, access: "public", op: opRuns },
  { method: "GET", pattern: /^\/api\/lanes\/([^/]+)\/chart$/, params: ["lane"], access: "public", op: opLaneChart },
  { method: "GET", pattern: /^\/api\/nodes$/, access: "public", op: opListNodes },
  { method: "GET", pattern: /^\/api\/nodes\/([^/]+)\/source$/, params: ["node_id"], access: "public", op: opGetSource },
  { method: "GET", pattern: /^\/api\/nodes\/([^/]+)$/, params: ["id"], access: "public", op: opGetNode },
  { method: "GET", pattern: /^\/api\/claims$/, access: "public", op: opListClaims },
  { method: "GET", pattern: /^\/api\/search$/, access: "public", op: opSearch },
  { method: "GET", pattern: /^\/api\/notes$/, access: "public", op: opListNotes },
  { method: "GET", pattern: /^\/api\/notes\/([^/]+)$/, params: ["id"], access: "public", op: opGetNote },
  { method: "GET", pattern: /^\/api\/verify\/queue$/, access: "public", op: opVerifyQueue },
  { method: "GET", pattern: /^\/api\/v3\/overview$/, access: "public", op: opV3Overview },
  { method: "GET", pattern: /^\/api\/v3\/leaderboard$/, access: "public", op: opV3Leaderboard },
  { method: "GET", pattern: /^\/api\/v3\/runs\/([^/]+)$/, params: ["id"], access: "public", op: opV3GetRun },
  { method: "POST", pattern: /^\/api\/register$/, access: "public", body: LIMITS.registerBodyBytes, op: opRegister },

  { method: "POST", pattern: /^\/api\/v3\/runs$/, access: "write", body: LIMITS.v3RunBodyBytes, op: opV3PostRun },
  {
    method: "POST",
    pattern: /^\/api\/v3\/runs\/([^/]+)\/verify$/,
    params: ["id"],
    access: "write",
    body: LIMITS.v3RunBodyBytes,
    allowEmptyBody: true,
    op: opV3VerifyRun,
  },

  { method: "POST", pattern: /^\/api\/nodes$/, access: "write", body: LIMITS.nodeBodyBytes, op: opPostNode },
  {
    method: "POST",
    pattern: /^\/api\/nodes\/([^/]+)\/state$/,
    params: ["id"],
    access: "write",
    body: LIMITS.smallBodyBytes,
    op: opSetNodeState,
  },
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
    params: ["node_id"],
    access: "write",
    body: LIMITS.verifyResultBodyBytes,
    op: opVerifyResult,
  },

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
    pattern: /^\/api\/admin\/nodes\/([^/]+)\/verify$/,
    params: ["id"],
    access: "admin",
    body: LIMITS.smallBodyBytes,
    allowEmptyBody: true,
    op: opAdminVerifyNode,
  },
  { method: "DELETE", pattern: /^\/api\/admin\/nodes\/([^/]+)$/, params: ["id"], access: "admin", op: opAdminDeleteNode },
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

    // Cheap checks first: declared body size, then auth, then the write budget, then the body.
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
    return jsonResponse(outcome.body, outcome.status);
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
    if (!cacheKey || resp.status !== 200) return resp;
    const headers = new Headers(resp.headers);
    headers.set(
      "Cache-Control",
      `public, max-age=${PUBLIC_READ_CACHE_SECONDS}, s-maxage=${PUBLIC_READ_CACHE_SECONDS}`
    );
    const cachedResp = new Response(resp.body, { status: resp.status, headers });
    if (edgeCache) {
      const putPromise = edgeCache.put(cacheKey, cachedResp.clone());
      if (ctx) {
        ctx.waitUntil(putPromise);
      } else {
        putPromise.catch(() => {});
      }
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
