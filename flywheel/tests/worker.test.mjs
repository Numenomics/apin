import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { AsyncLocalStorage } from "node:async_hooks";
import { DatabaseSync } from "node:sqlite";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import { handleRequest, REAL_GATE } from "../src/index.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SCHEMA_SQL = fs.readFileSync(path.resolve(__dirname, "../schema.sql"), "utf8");
const MIGRATIONS_DIR = path.resolve(__dirname, "../migrations");
const MIGRATIONS_SQL = fs
  .readdirSync(MIGRATIONS_DIR)
  .filter((f) => f.endsWith(".sql"))
  .sort()
  .map((f) => fs.readFileSync(path.join(MIGRATIONS_DIR, f), "utf8"));
/** The flag backfill of the latest release migration (0009, release v2-real-sbc-v3), for trials written straight into SQLite (as seed.sql does). */
const BACKFILL_SQL = fs
  .readFileSync(path.join(MIGRATIONS_DIR, "0009_release_v2_real_sbc_v3.sql"), "utf8")
  .split("-- BACKFILL BEGIN")[1]
  .split("-- BACKFILL END")[0];
/**
 * A passing verdict under the current release, as a verifier or a maintainer posts it: every
 * required model, SBC, invariance and paired bootstrap ci_low > 1.0. verified_speedup comes with it separately.
 */
const GATE_PASS = {
  real_gate: REAL_GATE.id, real_stan_passed: REAL_GATE.required, real_stan_total: REAL_GATE.required, real_models_passed: [...REAL_GATE.requiredModels],
  sbc_passed: true, invariance_passed: true, verified_ci_low: 1.15, eval_digest: "v2fp-0123456789abcdef", panel_version: "v2-panel-1",
};
/** The release's yardstick: the active yardstick of every posterior-frontier lane. */
const Y = REAL_GATE.yardstick;
/** The body of a passing verify result: a verified speed-up and every gate passed. */
const PASS_VERDICT = { verified_speedup: 1.5, ...GATE_PASS };
/** The release fields of GET /api/health. */
const V2_HEALTH = {
  real_gate: "v2-real-sbc-v3",
  real_gate_required: 5,
  real_gate_models: ["blr", "eight_schools_noncentered", "gp_regr", "garch11", "low_dim_gauss_mix"],
  yardstick: "v2-real-sbc-v3",
  step_margin: 1.2,
  step_base: 1,
  verifier_owned_scoring: true,
  v2_lanes: ["O", "C1", "C2", "C3", "S"],
  v2_algo_lanes: ["O", "C1", "C2", "C3"],
};
/**
 * What the deployed database holds beyond today's 0001 to 0004: the indexes of 0003 and the
 * indexes and triggers of 0004 as they were first applied, before 0005 replaced them.
 */
const DEPLOYED_BEFORE_0005 = `
CREATE INDEX IF NOT EXISTS idx_nodes_reviewed_eff ON nodes (lane, soft_min_eff)
  WHERE state IN ('replicated', 'verified') AND source_sha IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_nodes_frontier_pick ON nodes
  (lane, soft_min_eff DESC, verified DESC, (coalesce(real_stan_passed, -1)) DESC, created_at DESC, id DESC)
  WHERE state NOT IN ('retracted', 'disputed') AND (verified = 1 OR decision IN ('keep', 'keep_baseline', 'keep_simpler'));
CREATE INDEX IF NOT EXISTS idx_nodes_frontier_any ON nodes
  (lane, soft_min_eff DESC, verified DESC, (coalesce(real_stan_passed, -1)) DESC, created_at DESC, id DESC)
  WHERE state NOT IN ('retracted', 'disputed');
CREATE INDEX IF NOT EXISTS idx_nodes_lane_standard ON nodes (lane, standard, created_at, id);
CREATE INDEX IF NOT EXISTS idx_nodes_steps ON nodes (lane, created_at, id) WHERE frontier_step = 1;
CREATE INDEX IF NOT EXISTS idx_nodes_steps_created ON nodes (created_at, id) WHERE frontier_step = 1;
CREATE INDEX IF NOT EXISTS idx_nodes_reviewed_std ON nodes (lane, soft_min_eff)
  WHERE state IN ('replicated', 'verified') AND source_sha IS NOT NULL AND standard = 1;
CREATE INDEX IF NOT EXISTS idx_lane_stats_dirty ON lane_stats (lane) WHERE steps_dirty = 1;
CREATE TRIGGER IF NOT EXISTS nodes_lane_flags_ai AFTER INSERT ON nodes
WHEN new.standard = 1 OR new.frontier_step = 1
BEGIN
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET standard = standard + new.standard, steps = steps + new.frontier_step
  WHERE lane = new.lane;
END;
CREATE TRIGGER IF NOT EXISTS nodes_lane_flags_ad AFTER DELETE ON nodes
WHEN old.standard = 1 OR old.frontier_step = 1
BEGIN
  UPDATE lane_stats SET standard = standard - old.standard, steps = steps - old.frontier_step
  WHERE lane = old.lane;
END;
CREATE TRIGGER IF NOT EXISTS nodes_lane_flags_au AFTER UPDATE OF lane, standard, frontier_step ON nodes
WHEN old.lane IS NOT new.lane OR old.standard IS NOT new.standard OR old.frontier_step IS NOT new.frontier_step
BEGIN
  UPDATE lane_stats SET standard = standard - old.standard, steps = steps - old.frontier_step
  WHERE lane = old.lane;
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET standard = standard + new.standard, steps = steps + new.frontier_step
  WHERE lane = new.lane;
END;
CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_au
AFTER UPDATE OF lane, standard, soft_min_eff, decision, verified, state, created_at ON nodes
WHEN (old.frontier_step = 1
    OR (new.standard = 1 AND new.soft_min_eff > 0 AND new.state NOT IN ('retracted', 'disputed')
      AND (new.verified = 1 OR new.decision IN ('keep', 'keep_baseline', 'keep_simpler'))))
  AND NOT coalesce(
    old.standard = 1 AND old.soft_min_eff > 0 AND old.state NOT IN ('retracted', 'disputed')
      AND (old.verified = 1 OR old.decision IN ('keep', 'keep_baseline', 'keep_simpler'))
    AND new.standard = 1 AND new.soft_min_eff > 0 AND new.state NOT IN ('retracted', 'disputed')
      AND (new.verified = 1 OR new.decision IN ('keep', 'keep_baseline', 'keep_simpler'))
    AND old.lane IS new.lane AND old.created_at IS new.created_at AND old.soft_min_eff IS new.soft_min_eff, 0)
BEGIN
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane IN (old.lane, new.lane) AND steps_dirty = 0;
END;
CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_ad AFTER DELETE ON nodes
WHEN old.frontier_step = 1
BEGIN
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane = old.lane AND steps_dirty = 0;
END;
`;

/**
 * Minimal in-memory Cloudflare D1Database shim backed by node:sqlite.
 */
function createD1Shim(preMigration) {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(SCHEMA_SQL);
  if (preMigration) sqlite.exec(preMigration);
  for (const sql of MIGRATIONS_SQL) sqlite.exec(sql);
  return { sqlite, db: d1Over(sqlite) };
}

/** A D1Database over an open node:sqlite database. */
function d1Over(sqlite) {
  function makeStatement(query, boundValues = []) {
    return {
      bind(...values) {
        return makeStatement(query, values);
      },
      async first(colName) {
        const stmt = sqlite.prepare(query);
        const row = stmt.get(...boundValues);
        if (!row) return null;
        if (colName) return row[colName] ?? null;
        return { ...row };
      },
      async all() {
        const stmt = sqlite.prepare(query);
        const rows = stmt.all(...boundValues).map((r) => ({ ...r }));
        return { results: rows, success: true, meta: {} };
      },
      async run() {
        const stmt = sqlite.prepare(query);
        const info = stmt.run(...boundValues);
        return {
          results: [],
          success: true,
          meta: { changes: Number(info.changes ?? 0) },
        };
      },
      // Synchronous execution for batch(): rows (RETURNING or SELECT) and the change count.
      execSync() {
        const rows = sqlite.prepare(query).all(...boundValues).map((r) => ({ ...r }));
        const changes = Number(sqlite.prepare("SELECT changes() AS c").get().c);
        return { results: rows, success: true, meta: { changes } };
      },
    };
  }

  return {
    prepare(query) {
      return makeStatement(query);
    },
    // Like D1: one transaction, no other request interleaves, all or nothing.
    async batch(statements) {
      sqlite.exec("BEGIN");
      try {
        const results = statements.map((stmt) => stmt.execSync());
        sqlite.exec("COMMIT");
        return results;
      } catch (err) {
        sqlite.exec("ROLLBACK");
        throw err;
      }
    },
  };
}

function makeEnv(options = {}) {
  const { sqlite, db } = createD1Shim(options.preMigration);
  const assets = {
    async fetch(req) {
      const url = new URL(req.url);
      return new Response(`STATIC:${url.pathname}`, {
        status: 200,
        headers: { "Content-Type": "text/plain" },
      });
    },
  };
  return {
    sqlite,
    env: {
      DB: db,
      ASSETS: assets,
      FLYWHEEL_API_KEY: options.apiKey,
      // Tests without an API key act as the local maintainer, which needs the explicit opt-in.
      FLYWHEEL_DEV_OPEN_ADMIN: options.apiKey || options.closed ? undefined : "1",
    },
  };
}

async function reqJson(env, method, pathname, body = undefined, headers = {}) {
  const init = {
    method,
    headers: { ...headers },
  };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const resp = await handleRequest(new Request(`https://flywheel.test${pathname}`, init), env);
  const text = await resp.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : null;
  } catch {
    json = text;
  }
  return { status: resp.status, headers: resp.headers, json };
}

describe("apin Flywheel Worker", () => {
  it("serves static assets for non-/api routes and handles CORS preflight", async () => {
    const { env } = makeEnv();
    const assetResp = await handleRequest(new Request("https://flywheel.test/index.html"), env);
    assert.equal(assetResp.status, 200);
    assert.equal(await assetResp.text(), "STATIC:/index.html");

    const preflight = await handleRequest(
      new Request("https://flywheel.test/api/dag", { method: "OPTIONS" }),
      env
    );
    assert.equal(preflight.status, 204);
    assert.equal(preflight.headers.get("Access-Control-Allow-Origin"), "*");
  });

  it("handles full node lifecycle, DAG edges, frontier, alignment, and filters", async () => {
    const { env } = makeEnv();

    // Empty health check
    const health0 = await reqJson(env, "GET", "/api/health");
    assert.equal(health0.status, 200);
    assert.deepEqual(health0.json, { ok: true, nodes: 0, active_claims: 0, lanes: [], ...V2_HEALTH });

    // Validation failure on missing required fields
    const bad = await reqJson(env, "POST", "/api/nodes", { lane: "O" });
    assert.equal(bad.status, 400);
    assert.equal(bad.json.error, "missing_required_fields");

    // Post baseline node (explicit id)
    const n1 = await reqJson(env, "POST", "/api/nodes", {
      id: "O:run1:T0001",
      lane: "O",
      run_id: "run1",
      trial_id: "T0001",
      agent_model: "GLM-5.3-Flash",
      title: "T0001: baseline",
      hypothesis: "Diagonal baseline",
      decision: "keep_baseline",
      soft_min_eff: 0.0005,
      ratio_vs_incumbent: 1.0,
      dims: [6],
      codex_refs: ["fisher-low-rank"],
      code_sha: "aaa111",
      created_at: "2026-11-21T10:00:00Z",
    });
    assert.equal(n1.status, 201);
    assert.equal(n1.json.node.id, "O:run1:T0001");

    // Post kept child with a passing real-posterior gate result (a maintainer may post one)
    const n2 = await reqJson(env, "POST", "/api/nodes", {
      id: "O:run1:T0002",
      parent_id: "O:run1:T0001",
      lane: "O",
      run_id: "run1",
      trial_id: "T0002",
      agent_model: "GLM-5.3-Flash",
      title: "T0002: Stein-damped Fisher",
      hypothesis: "Low-rank Fisher improves ill-conditioned targets",
      decision: "keep",
      soft_min_eff: 0.0012,
      claimed_speedup: 2.5,
      verified_speedup: 2.4,
      yardstick: Y,
      ratio_vs_incumbent: 2.4,
      ...GATE_PASS,
      real_ess_per_cost: 0.024,
      overhead_ratio: 4.5,
      dims: [6, 20],
      verified: true,
      created_at: "2026-11-21T10:05:00Z",
    });
    assert.equal(n2.status, 201);
    assert.equal(n2.json.node.verified, 1);
    // T0001 was exploratory (no yardstick): it never takes part in the frontier.
    assert.deepEqual([n1.json.node.standard, n1.json.node.frontier_step, n1.json.node.verified_speedup, n1.json.node.yardstick, n1.json.node.score_status],
      [false, false, null, null, "pending"]);
    assert.deepEqual([n2.json.node.standard, n2.json.node.frontier_step, n2.json.node.verified_speedup, n2.json.node.claimed_speedup, n2.json.node.yardstick, n2.json.node.score_status],
      [true, true, 2.4, 2.5, Y, "passed"]);

    // Post discarded high-eff node (must NOT displace frontier!) + auto-generated ID
    const n3 = await reqJson(env, "POST", "/api/nodes", {
      parent_id: "O:run1:T0002",
      lane: "O",
      run_id: "run1",
      trial_id: "T0003",
      decision: "discard_tier0",
      soft_min_eff: 0.99,
      created_at: "2026-11-21T10:10:00Z",
    });
    assert.equal(n3.status, 201);
    assert.ok(n3.json.node.id.length > 8);

    // Post C2 lane node
    const n4 = await reqJson(env, "POST", "/api/nodes", {
      id: "C2:pdmp:T0001",
      lane: "C2",
      run_id: "pdmp",
      trial_id: "T0001",
      decision: "keep_baseline",
      soft_min_eff: 0.0003,
      verified_speedup: 1.3,
      verified: true,
      yardstick: Y,
      ratio_vs_incumbent: 1.0,
      short_horizon_eff: 0.0002,
      long_horizon_eff: 0.0004,
      dims: [6, 20],
      ...GATE_PASS,
      created_at: "2026-11-21T11:00:00Z",
    });
    assert.equal(n4.status, 201);

    // GET /api/health
    const health = await reqJson(env, "GET", "/api/health");
    assert.deepEqual(health.json, { ok: true, nodes: 4, active_claims: 0, lanes: ["C2", "O"], ...V2_HEALTH });

    // GET /api/frontier -> discarded 0.99 node excluded; O frontier is T0002
    const frontierRes = await reqJson(env, "GET", "/api/frontier");
    assert.equal(frontierRes.status, 200);
    assert.equal(frontierRes.json.frontier.O.id, "O:run1:T0002");
    assert.equal(frontierRes.json.frontier.C2.id, "C2:pdmp:T0001");

    // GET /api/dag
    const dagRes = await reqJson(env, "GET", "/api/dag");
    assert.equal(dagRes.status, 200);
    assert.equal(dagRes.json.nodes.length, 4);
    assert.equal(dagRes.json.edges.length, 2);
    assert.equal(dagRes.json.alignment.length, 2);
    assert.equal(dagRes.json.alignment.find((a) => a.id === "O:run1:T0002").real_stan_pass_rate, 1);

    // GET /api/nodes filtering
    const filteredVerified = await reqJson(env, "GET", "/api/nodes?lane=O&verified=1&limit=10");
    assert.equal(filteredVerified.status, 200);
    assert.equal(filteredVerified.json.count, 1);
    assert.equal(filteredVerified.json.nodes[0].id, "O:run1:T0002");

    const filteredDecision = await reqJson(env, "GET", "/api/nodes?decision=keep_baseline");
    assert.equal(filteredDecision.json.count, 2);

    // GET /api/nodes/:id
    const detail = await reqJson(
      env,
      "GET",
      `/api/nodes/${encodeURIComponent("O:run1:T0002")}`
    );
    assert.equal(detail.status, 200);
    assert.equal(detail.json.parent.id, "O:run1:T0001");
    assert.equal(detail.json.children.length, 1);

    const missing = await reqJson(env, "GET", "/api/nodes/nonexistent");
    assert.equal(missing.status, 404);
  });

  it("enforces claim conflict 409, force override, PATCH transitions, and TTL expiry", async () => {
    const { env, sqlite } = makeEnv();

    // Create initial claim
    const c1 = await reqJson(env, "POST", "/api/claims", {
      task_id: "C2:boomerang-v1",
      lane: "C2",
      agent: "GLM-5.3-Flash",
      summary: "Testing Boomerang PDMP",
      ttl_minutes: 60,
    });
    assert.equal(c1.status, 201);
    assert.equal(c1.json.claim.status, "active");

    // Duplicate active claim returns 409
    const dup = await reqJson(env, "POST", "/api/claims", {
      task_id: "C2:boomerang-v1",
      lane: "C2",
      agent: "DeepSeek-4.1",
    });
    assert.equal(dup.status, 409);
    assert.equal(dup.json.error, "already_claimed");
    assert.equal(dup.json.existing_claim.id, c1.json.claim.id);

    // Force claim succeeds and replaces active claim
    const forced = await reqJson(env, "POST", "/api/claims", {
      task_id: "C2:boomerang-v1",
      lane: "C2",
      agent: "DeepSeek-4.1",
      force: true,
    });
    assert.equal(forced.status, 201);
    assert.equal(forced.json.claim.agent, "DeepSeek-4.1");

    const activeList = await reqJson(env, "GET", "/api/claims");
    assert.equal(activeList.json.count, 1);
    assert.equal(activeList.json.claims[0].id, forced.json.claim.id);

    // PATCH invalid status -> 400
    const badPatch = await reqJson(env, "PATCH", `/api/claims/${forced.json.claim.id}`, {
      status: "active",
    });
    assert.equal(badPatch.status, 400);

    // PATCH done -> disappears from active claims
    const donePatch = await reqJson(env, "PATCH", `/api/claims/${forced.json.claim.id}`, {
      status: "done",
      summary: "Finished",
    });
    assert.equal(donePatch.status, 200);
    assert.equal(donePatch.json.claim.status, "done");

    const afterDone = await reqJson(env, "GET", "/api/claims");
    assert.equal(afterDone.json.count, 0);

    // Expired claim auto-filtered and does not block re-claiming same task_id
    sqlite
      .prepare(
        `INSERT INTO claims (id, task_id, lane, agent, summary, status, expires_at, created_at)
         VALUES ('expired-1', 'C1:expired-task', 'C1', 'old-agent', 'stale', 'active',
                 '2020-01-01T00:00:00.000Z', '2019-12-31T23:00:00.000Z')`
      )
      .run();

    const claimsList = await reqJson(env, "GET", "/api/claims");
    assert.equal(claimsList.json.count, 0);

    const reclaim = await reqJson(env, "POST", "/api/claims", {
      task_id: "C1:expired-task",
      lane: "C1",
      agent: "Muse-1.3",
    });
    assert.equal(reclaim.status, 201);
    assert.equal(reclaim.json.claim.agent, "Muse-1.3");
  });

  it("enforces Bearer auth on write routes and MCP write tools when FLYWHEEL_API_KEY is set", async () => {
    const { env } = makeEnv({ apiKey: "super-secret-token" });
    const authHeader = { Authorization: "Bearer super-secret-token" };

    // Public reads remain accessible without auth
    assert.equal((await reqJson(env, "GET", "/api/health")).status, 200);
    assert.equal((await reqJson(env, "GET", "/api/dag")).status, 200);
    assert.equal((await reqJson(env, "GET", "/api/frontier")).status, 200);

    // Unauthenticated writes rejected with 401
    assert.equal(
      (await reqJson(env, "POST", "/api/nodes", { lane: "O", run_id: "r1", decision: "keep" }))
        .status,
      401
    );
    assert.equal(
      (
        await reqJson(
          env,
          "POST",
          "/api/claims",
          { task_id: "t1", lane: "O", agent: "bot" },
          { Authorization: "Bearer wrong-token" }
        )
      ).status,
      401
    );

    // Authenticated writes succeed
    const createdClaim = await reqJson(
      env,
      "POST",
      "/api/claims",
      { task_id: "t1", lane: "O", agent: "bot" },
      authHeader
    );
    assert.equal(createdClaim.status, 201);

    // PATCH without auth fails, with auth succeeds
    assert.equal(
      (
        await reqJson(env, "PATCH", `/api/claims/${createdClaim.json.claim.id}`, {
          status: "abandoned",
        })
      ).status,
      401
    );
    assert.equal(
      (
        await reqJson(
          env,
          "PATCH",
          `/api/claims/${createdClaim.json.claim.id}`,
          { status: "abandoned" },
          authHeader
        )
      ).status,
      200
    );

    // MCP JSON-RPC: initialize & tools/list are public
    const initResp = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {},
    });
    assert.equal(initResp.status, 200);
    assert.equal(initResp.json.result.serverInfo.name, "apin-flywheel");

    const listResp = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
    });
    assert.equal(listResp.status, 200);
    const toolNames = listResp.json.result.tools.map((t) => t.name).sort();
    assert.deepEqual(toolNames, [
      "flywheel_add_note",
      "flywheel_claim_task",
      "flywheel_frontier",
      "flywheel_get_node",
      "flywheel_get_source",
      "flywheel_list_nodes",
      "flywheel_list_notes",
      "flywheel_post_node",
      "flywheel_register",
      "flywheel_search",
      "flywheel_set_node_state",
      "flywheel_update_note",
      "flywheel_verify_claim",
      "flywheel_verify_queue",
      "flywheel_verify_result",
    ]);

    // MCP write tool without bearer token -> 401
    const mcpWriteDenied = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: {
        name: "flywheel_post_node",
        arguments: { lane: "S", run_id: "mcp_run", decision: "keep", soft_min_eff: 0.002 },
      },
    });
    assert.equal(mcpWriteDenied.status, 401);
    assert.equal(mcpWriteDenied.json.error.code, -32001);

    // MCP write tool WITH bearer token -> succeeds
    const mcpWriteOk = await reqJson(
      env,
      "POST",
      "/api/mcp",
      {
        jsonrpc: "2.0",
        id: 4,
        method: "tools/call",
        params: {
          name: "flywheel_post_node",
          arguments: {
            id: "C1:mcp_run:T0001",
            lane: "C1",
            run_id: "mcp_run",
            trial_id: "T0001",
            decision: "keep",
            soft_min_eff: 0.002,
            verified_speedup: 1.3,
            verified: true,
            yardstick: Y,
            dims: [6, 20],
            ...GATE_PASS,
          },
        },
      },
      authHeader
    );
    assert.equal(mcpWriteOk.status, 200);
    assert.equal(mcpWriteOk.json.result.isError, false);
    assert.equal(mcpWriteOk.json.result.structuredContent.node.id, "C1:mcp_run:T0001");

    // MCP claim tool WITH bearer token -> succeeds, second call reports isError=true (conflict)
    const mcpClaim1 = await reqJson(
      env,
      "POST",
      "/api/mcp",
      {
        jsonrpc: "2.0",
        id: 5,
        method: "tools/call",
        params: {
          name: "flywheel_claim_task",
          arguments: { task_id: "S:mcp_task", lane: "S", agent: "mcp-agent" },
        },
      },
      authHeader
    );
    assert.equal(mcpClaim1.status, 200);
    assert.equal(mcpClaim1.json.result.isError, false);

    const mcpClaimConflict = await reqJson(
      env,
      "POST",
      "/api/mcp",
      {
        jsonrpc: "2.0",
        id: 6,
        method: "tools/call",
        params: {
          name: "flywheel_claim_task",
          arguments: { task_id: "S:mcp_task", lane: "S", agent: "other-agent" },
        },
      },
      authHeader
    );
    assert.equal(mcpClaimConflict.status, 200);
    assert.equal(mcpClaimConflict.json.result.isError, true);
    assert.equal(mcpClaimConflict.json.result.structuredContent.error, "already_claimed");

    // MCP read tools work without auth
    const mcpFrontier = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 7,
      method: "tools/call",
      params: { name: "flywheel_frontier", arguments: { lane: "C1" } },
    });
    assert.equal(mcpFrontier.status, 200);
    assert.equal(
      mcpFrontier.json.result.structuredContent.frontier.C1.id,
      "C1:mcp_run:T0001"
    );

    const mcpList = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 8,
      method: "tools/call",
      params: { name: "flywheel_list_nodes", arguments: { lane: "C1" } },
    });
    assert.equal(mcpList.status, 200);
    assert.equal(mcpList.json.result.structuredContent.count, 1);
  });

  it("enforces multi-contributor api_keys, ownership isolation, verified=0, rate limits, admin verify/revoke, and invite registration", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_INVITE_CODE = "apin-community-2026";
    const adminHdr = { Authorization: "Bearer root-admin-secret" };

    // 1. Admin mints a contributor key for alice with tight rate limit = 3/hour
    const mintAlice = await reqJson(
      env,
      "POST",
      "/api/admin/keys",
      { handle: "alice", role: "contributor", hourly_limit: 3 },
      adminHdr
    );
    assert.equal(mintAlice.status, 201);
    assert.ok(mintAlice.json.token.startsWith("apfw_"));
    const aliceHdr = { Authorization: `Bearer ${mintAlice.json.token}` };

    // 2. Self-serve registration via invite code for bob
    const badInvite = await reqJson(env, "POST", "/api/register", {
      handle: "bob",
      invite_code: "wrong",
    });
    assert.equal(badInvite.status, 403);

    const regBob = await reqJson(env, "POST", "/api/register", {
      handle: "bob",
      invite_code: "apin-community-2026",
    });
    assert.equal(regBob.status, 201);
    assert.equal(regBob.json.role, "contributor");
    const bobHdr = { Authorization: `Bearer ${regBob.json.token}` };

    // Duplicate handle rejected with 409
    const dupBob = await reqJson(env, "POST", "/api/register", {
      handle: "Bob",
      invite_code: "apin-community-2026",
    });
    assert.equal(dupBob.status, 409);

    // 3. Contributor cannot access admin endpoints
    const aliceKeys = await reqJson(env, "GET", "/api/admin/keys", undefined, aliceHdr);
    assert.equal(aliceKeys.status, 403);

    // 4. Contributor posts node trying to spoof verified=true and author="admin" -> forced verified=0 & author="alice"
    //    (a verdict field would be refused outright: see the v2 tests)
    const nAlice = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "O:alice_run:T0001",
        lane: "O",
        run_id: "alice_run",
        trial_id: "T0001",
        author: "admin",
        decision: "keep",
        soft_min_eff: 0.002,
        verified: true,
      },
      aliceHdr
    );
    assert.equal(nAlice.status, 201);
    assert.equal(nAlice.json.node.verified, 0);
    assert.equal(nAlice.json.node.author, "alice");
    assert.equal(nAlice.json.node.real_stan_passed, null);

    // 5. Bob cannot overwrite Alice's node -> 403
    const bobOverwrite = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "O:alice_run:T0001",
        lane: "O",
        run_id: "alice_run",
        decision: "discard_tier0",
      },
      bobHdr
    );
    assert.equal(bobOverwrite.status, 403);
    assert.equal(bobOverwrite.json.error, "forbidden_node_owner");

    // 6. Alice claims a task -> agent stamped with "alice:..."; Bob cannot force or PATCH Alice's claim
    const cAlice = await reqJson(
      env,
      "POST",
      "/api/claims",
      { task_id: "C3:warp", lane: "C3", agent: "glm53" },
      aliceHdr
    );
    assert.equal(cAlice.status, 201);
    assert.equal(cAlice.json.claim.agent, "alice:glm53");

    const bobForce = await reqJson(
      env,
      "POST",
      "/api/claims",
      { task_id: "C3:warp", lane: "C3", agent: "deepseek", force: true },
      bobHdr
    );
    assert.equal(bobForce.status, 403);

    const bobPatch = await reqJson(
      env,
      "PATCH",
      `/api/claims/${cAlice.json.claim.id}`,
      { status: "abandoned" },
      bobHdr
    );
    assert.equal(bobPatch.status, 403);

    // 7. Alice closes her own claim (3rd write -> hits hourly_limit=3), 4th write -> 429!
    const alicePatch = await reqJson(
      env,
      "PATCH",
      `/api/claims/${cAlice.json.claim.id}`,
      { status: "done" },
      aliceHdr
    );
    assert.equal(alicePatch.status, 200);

    const aliceRateLimited = await reqJson(
      env,
      "POST",
      "/api/nodes",
      { lane: "O", run_id: "alice_run", decision: "keep" },
      aliceHdr
    );
    assert.equal(aliceRateLimited.status, 429);
    assert.equal(aliceRateLimited.json.error, "rate_limit_exceeded");

    // 8. Admin verifies Alice's node with reproduced real-Stan score, and revokes Bob's key
    const verifiedRes = await reqJson(
      env,
      "POST",
      `/api/admin/nodes/${encodeURIComponent("O:alice_run:T0001")}/verify`,
      { verified: true, real_stan_passed: 4, real_stan_total: 5, real_ess_per_cost: 0.025 },
      adminHdr
    );
    assert.equal(verifiedRes.status, 200);
    assert.equal(verifiedRes.json.node.verified, 1);
    assert.equal(verifiedRes.json.node.real_stan_passed, 4);

    const revokeBob = await reqJson(
      env,
      "DELETE",
      `/api/admin/keys/${regBob.json.key_id}`,
      undefined,
      adminHdr
    );
    assert.equal(revokeBob.status, 200);

    // Revoked key is rejected immediately with 401
    const bobAfterRevoke = await reqJson(
      env,
      "POST",
      "/api/nodes",
      { lane: "O", run_id: "bob_run", decision: "keep" },
      bobHdr
    );
    assert.equal(bobAfterRevoke.status, 401);
  });

  it("caches public GET reads with canonical anti-cache-bust keys and 30s Cache-Control", async () => {
    const { env } = makeEnv();
    const store = new Map();
    let dbPrepares = 0;
    const origPrepare = env.DB.prepare.bind(env.DB);
    env.DB.prepare = (q) => {
      dbPrepares += 1;
      return origPrepare(q);
    };
    env.CACHE = {
      async match(req) {
        const key = typeof req === "string" ? req : req.url;
        const hit = store.get(key);
        return hit ? hit.clone() : undefined;
      },
      async put(req, resp) {
        const key = typeof req === "string" ? req : req.url;
        store.set(key, resp.clone());
      },
    };

    const r1 = await reqJson(env, "GET", "/api/dag?random_bust=1");
    assert.equal(r1.status, 200);
    assert.equal(r1.headers.get("Cache-Control"), "public, max-age=30, s-maxage=30");
    const preparesAfterFirst = dbPrepares;
    assert.ok(preparesAfterFirst > 0);

    // Different unknown query param must still hit the exact same canonical cache entry (0 extra D1 queries!)
    const r2 = await reqJson(env, "GET", "/api/dag?random_bust=99999&foo=bar");
    assert.equal(r2.status, 200);
    assert.equal(dbPrepares, preparesAfterFirst);
  });
});

// ---------------------------------------------------------------------------
// Research objects: open registration, sources, parents, notes, state, search,
// verification queue, abuse limits.
// ---------------------------------------------------------------------------

const ADMIN = { Authorization: "Bearer root-admin-secret" };
const bearer = (token) => ({ Authorization: `Bearer ${token}` });
const fromIp = (ip) => ({ "CF-Connecting-IP": ip });

async function register(env, handle, extra = {}, ip = "198.51.100.7") {
  return reqJson(env, "POST", "/api/register", { handle, ...extra }, fromIp(ip));
}

async function registerToken(env, handle, ip) {
  const res = await register(env, handle, {}, ip ?? `203.0.113.${Math.floor(Math.random() * 250) + 1}`);
  assert.equal(res.status, 201, JSON.stringify(res.json));
  return res.json.token;
}

/**
 * A graded trial on the release's yardstick, as an author posts it: with a claimed speed-up that
 * follows soft_min_eff (0.001 is Stan NUTS, 1.0x), and no verdict, which an author may not send.
 */
function trial(id, extra = {}) {
  const [lane, run_id, trial_id] = id.split(":");
  return { id, lane, run_id, trial_id, decision: "keep", soft_min_eff: 0.001, dims: [6, 20], yardstick: Y, claimed_speedup: speedupOf(extra.soft_min_eff ?? 0.001), ...extra };
}

/**
 * A trial with a stored passing verdict, as a maintainer seeds it: verified (state 'verified'),
 * a verified_speedup that follows soft_min_eff unless given, and every gate passed. A step when
 * it clears the bar.
 */
function verifiedTrial(id, extra = {}) {
  const base = trial(id, extra);
  return { ...base, verified: true, verified_speedup: speedupOf(extra.soft_min_eff ?? 0.001), ...GATE_PASS, ...extra };
}

function speedupOf(eff) {
  return typeof eff === "number" && eff > 0 ? eff * 1000 : null;
}

async function rawPost(env, pathname, bodyText, headers = {}) {
  const resp = await handleRequest(
    new Request(`https://flywheel.test${pathname}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: bodyText,
    }),
    env
  );
  return { status: resp.status, json: await resp.json() };
}

async function streamedPost(env, pathname, bodyText, headers = {}) {
  const bytes = new TextEncoder().encode(bodyText);
  const stream = new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 4096) controller.enqueue(bytes.slice(i, i + 4096));
      controller.close();
    },
  });
  const resp = await handleRequest(
    new Request(`https://flywheel.test${pathname}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: stream,
      duplex: "half",
    }),
    env
  );
  return { status: resp.status, json: await resp.json() };
}

describe("open registration and abuse limits", () => {
  it("registers provisional tokens without an invite, stores only hashes, and enforces handle rules", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });

    const reg = await register(env, "agent-ada", { agent: "claude-code", model: "claude-opus-5-5" });
    assert.equal(reg.status, 201);
    assert.equal(reg.json.role, "provisional");
    assert.equal(reg.json.tier, "provisional");
    assert.equal(reg.json.daily_write_limit, 300);
    assert.ok(reg.json.token.startsWith("apfw_"));

    // Stored hashed: the raw token appears in no column; the hash matches sha256(token).
    const row = sqlite.prepare("SELECT * FROM api_keys WHERE handle = 'agent-ada'").get();
    assert.ok(!Object.values(row).includes(reg.json.token));
    const crypto = await import("node:crypto");
    assert.equal(row.key_hash, crypto.createHash("sha256").update(reg.json.token).digest("hex"));
    assert.equal(row.agent, "claude-code");
    assert.equal(row.model, "claude-opus-5-5");

    assert.equal((await register(env, "x")).status, 400); // too short
    assert.equal((await register(env, "bad handle!")).status, 400);
    assert.equal((await register(env, "Admin")).json.error, "reserved_handle");
    // Case-insensitive uniqueness.
    const dup = await register(env, "AGENT-ADA", {}, "198.51.100.8");
    assert.equal(dup.status, 409);
    assert.equal(dup.json.error, "handle_already_registered");

    // A handle that already authors trials cannot be claimed by a newcomer.
    await reqJson(env, "POST", "/api/nodes", trial("O:seed:T0001", { author: "GLM-5.3-Flash" }), ADMIN);
    const squat = await register(env, "glm-5.3-flash", {}, "198.51.100.9");
    assert.equal(squat.status, 409);

    // A revoked handle stays reserved.
    await reqJson(env, "POST", "/api/admin/handles/agent-ada/revoke", undefined, ADMIN);
    assert.equal((await register(env, "agent-ada", {}, "198.51.100.10")).status, 409);

    // A valid invite code still gives the contributor tier at once; a wrong one is refused.
    env.FLYWHEEL_INVITE_CODE = "apin-community-2026";
    assert.equal((await register(env, "invited", { invite_code: "nope" }, "198.51.100.11")).status, 403);
    const invited = await register(env, "invited", { invite_code: "apin-community-2026" }, "198.51.100.11");
    assert.equal(invited.status, 201);
    assert.equal(invited.json.role, "contributor");
  });

  it("refuses registrations over the per-IP and global daily caps", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_REGISTRATIONS_PER_IP_PER_DAY = "2";
    env.FLYWHEEL_REGISTRATIONS_PER_DAY = "3";

    assert.equal((await register(env, "ip-one", {}, "192.0.2.1")).status, 201);
    assert.equal((await register(env, "ip-two", {}, "192.0.2.1")).status, 201);
    const third = await register(env, "ip-three", {}, "192.0.2.1");
    assert.equal(third.status, 429);
    assert.equal(third.json.error, "registration_ip_cap");
    // The IP is never stored raw.
    const keys = sqlite.prepare("SELECT key_id FROM rate_limits").all().map((r) => r.key_id);
    assert.ok(keys.every((k) => !k.includes("192.0.2.1")));

    assert.equal((await register(env, "other-ip", {}, "192.0.2.2")).status, 201);
    const overGlobal = await register(env, "late-ip", {}, "192.0.2.3");
    assert.equal(overGlobal.status, 429);
    assert.equal(overGlobal.json.error, "registration_daily_cap");

    // Global cap 0 closes registration.
    env.FLYWHEEL_REGISTRATIONS_PER_DAY = "0";
    assert.equal((await register(env, "closed", {}, "192.0.2.4")).status, 429);
  });

  it("refuses oversized bodies on every write endpoint, with or without Content-Length", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const token = await registerToken(env, "big-body");
    const big = (n) => JSON.stringify({ handle: "h", pad: "x".repeat(n) });

    assert.equal((await rawPost(env, "/api/register", big(4096))).status, 413);
    assert.equal((await streamedPost(env, "/api/register", big(4096))).status, 413);
    for (const [path, size] of [
      ["/api/nodes", 400 * 1024],
      ["/api/notes", 40 * 1024],
      ["/api/claims", 9 * 1024],
      ["/api/verify/claim", 9 * 1024],
      ["/api/nodes/x/state", 9 * 1024],
      ["/api/verify/x/result", 40 * 1024],
      ["/api/mcp", 400 * 1024],
    ]) {
      const viaLength = await rawPost(env, path, big(size), bearer(token));
      assert.equal(viaLength.status, 413, `${path} with Content-Length`);
      const viaStream = await streamedPost(env, path, big(size), bearer(token));
      assert.equal(viaStream.status, 413, `${path} streamed`);
    }

    // Trial fields outside `source` are capped separately; the source itself at 256 KB.
    const fat = await reqJson(env, "POST", "/api/nodes", trial("O:r:T0001", { hypothesis: "h".repeat(40 * 1024) }), bearer(token));
    assert.equal(fat.status, 413);
    const hugeSource = await reqJson(env, "POST", "/api/nodes", trial("O:r:T0001", { source: "#".repeat(257 * 1024) }), bearer(token));
    assert.equal(hugeSource.status, 413);
    assert.equal(hugeSource.json.error, "source_too_large");
  });

  it("caps provisional writes per day and provisional trials per token and globally", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_PROVISIONAL_DAILY_WRITES = "4";
    env.FLYWHEEL_PROVISIONAL_TRIALS_PER_DAY = "2";
    env.FLYWHEEL_PROVISIONAL_TRIALS_PER_DAY_GLOBAL = "3";
    const a = await registerToken(env, "prov-a");
    const b = await registerToken(env, "prov-b");

    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:a:T0001"), bearer(a))).status, 201);
    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:a:T0002"), bearer(a))).status, 201);
    const third = await reqJson(env, "POST", "/api/nodes", trial("O:a:T0003"), bearer(a));
    assert.equal(third.status, 429);
    assert.equal(third.json.scope, "provisional_trials_daily");
    // Re-posting an existing trial is not a new trial.
    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:a:T0001"), bearer(a))).status, 200);
    // Fifth write of the day hits the daily write cap.
    const fifth = await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "t" }, bearer(a));
    assert.equal(fifth.status, 429);
    assert.equal(fifth.json.scope, "daily");

    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:b:T0001"), bearer(b))).status, 201);
    const globalCap = await reqJson(env, "POST", "/api/nodes", trial("O:b:T0002"), bearer(b));
    assert.equal(globalCap.status, 429);
    assert.equal(globalCap.json.scope, "provisional_trials_global_daily");

    // Provisional trials stay visible in the DAG, marked with their tier. Their own real_* fields
    // are dropped, so none is a frontier before a verifier posts a gate result.
    const dag = await reqJson(env, "GET", "/api/dag");
    assert.equal(dag.json.nodes.length, 3);
    assert.ok(dag.json.nodes.every((n) => n.author_tier === "provisional" && n.state === "unverified"));
    assert.ok(dag.json.nodes.every((n) => n.real_gate === null && n.real_stan_total === null && !n.frontier_step));
    assert.equal(dag.json.frontier.O, undefined);
  });

  it("lets maintainers promote a handle, revoke it, and purge everything it posted in one call", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const spam = await registerToken(env, "spammer");
    const good = await registerToken(env, "good-agent");

    await reqJson(env, "POST", "/api/nodes", trial("O:good:T0001", { source: "print('good')\n" }), bearer(good));
    await reqJson(env, "POST", "/api/nodes", trial("O:spam:T0001", { source: "print('spam')\n" }), bearer(spam));
    await reqJson(
      env,
      "POST",
      "/api/nodes",
      trial("O:spam:T0002", { parent_ids: [{ id: "O:good:T0001", relation: "combines" }] }),
      bearer(spam)
    );
    await reqJson(env, "POST", "/api/notes", { kind: "insight", lane: "O", title: "buy pills" }, bearer(spam));
    await reqJson(env, "POST", "/api/claims", { task_id: "t", lane: "O", agent: "bot" }, bearer(spam));

    // Promote good-agent: role and existing trials move to contributor.
    const promoted = await reqJson(env, "POST", "/api/admin/handles/good-agent/promote", undefined, ADMIN);
    assert.equal(promoted.status, 200);
    assert.equal(promoted.json.promoted, 1);
    assert.equal(sqlite.prepare("SELECT role FROM api_keys WHERE handle = 'good-agent'").get().role, "contributor");
    assert.equal(sqlite.prepare("SELECT author_tier FROM nodes WHERE id = 'O:good:T0001'").get().author_tier, "contributor");
    // Non-admins cannot use maintainer routes.
    assert.equal((await reqJson(env, "POST", "/api/admin/handles/spammer/purge", undefined, bearer(good))).status, 403);

    const purge = await reqJson(env, "POST", "/api/admin/handles/spammer/purge", undefined, ADMIN);
    assert.equal(purge.status, 200);
    assert.deepEqual(purge.json.deleted, { nodes: 2, notes: 1, claims: 1, sources: 1 });
    assert.equal(purge.json.revoked, 1);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM node_parents").get().c, 0);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM sources").get().c, 1); // good-agent's source kept
    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:spam:T0003"), bearer(spam))).status, 401);
    const dag = await reqJson(env, "GET", "/api/dag");
    assert.deepEqual(dag.json.nodes.map((n) => n.id), ["O:good:T0001"]);

    // Admin key listing shows tier and agent metadata, never hashes.
    const keys = await reqJson(env, "GET", "/api/admin/keys?role=contributor", undefined, ADMIN);
    assert.deepEqual(keys.json.keys.map((k) => k.handle), ["good-agent"]);
    assert.ok(!("key_hash" in keys.json.keys[0]));
  });
});

describe("trials: idempotent writes, sources, parents and research state", () => {
  it("creates idempotently, never overwrites another author's trial, and keeps state on re-post", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const alice = await registerToken(env, "alice-p");
    const bob = await registerToken(env, "bob-p");

    const first = await reqJson(env, "POST", "/api/nodes", trial("C1:run:T0001", { hypothesis: "v1" }), bearer(alice));
    assert.equal(first.status, 201);
    assert.equal(first.json.created, true);
    const again = await reqJson(env, "POST", "/api/nodes", trial("C1:run:T0001", { hypothesis: "v1" }), bearer(alice));
    assert.equal(again.status, 200);
    assert.equal(again.json.created, false);
    assert.equal(again.json.node.created_at, first.json.node.created_at);

    const steal = await reqJson(env, "POST", "/api/nodes", trial("C1:run:T0001", { hypothesis: "mine now" }), bearer(bob));
    assert.equal(steal.status, 403);
    assert.equal(steal.json.error, "forbidden_node_owner");

    // Admin attaches reproduced real-Stan metrics; the author's re-post does not wipe them or the state.
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("C1:run:T0001")}/verify`, { real_stan_passed: 3, real_stan_total: 5 }, ADMIN);
    const repost = await reqJson(env, "POST", "/api/nodes", trial("C1:run:T0001", { hypothesis: "v2" }), bearer(alice));
    assert.equal(repost.json.node.hypothesis, "v2");
    assert.equal(repost.json.node.author, "alice-p");
    assert.equal(repost.json.node.real_stan_passed, 3);
    assert.equal(repost.json.node.state, "verified");
    assert.equal(repost.json.node.verified, 1);
  });

  it("stores sources out of line, content-addressed, and keeps bodies out of lists and the DAG", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const token = await registerToken(env, "src-agent");
    const source = "import numpy as np\n# UNIQUE-SOURCE-MARKER\ndef adapt(x):\n    return x\n";
    const crypto = await import("node:crypto");
    const sha = crypto.createHash("sha256").update(source).digest("hex");

    const bad = await reqJson(env, "POST", "/api/nodes", trial("O:s:T0001", { source, code_sha: "deadbeefdeadbeef" }), bearer(token));
    assert.equal(bad.status, 400);
    assert.equal(bad.json.error, "code_sha_mismatch");

    const posted = await reqJson(env, "POST", "/api/nodes", trial("O:s:T0001", { source, code_sha: sha.slice(0, 16) }), bearer(token));
    assert.equal(posted.status, 201);
    assert.equal(posted.json.node.has_source, true);
    await reqJson(env, "POST", "/api/nodes", trial("O:s:T0002", { source }), bearer(token));
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM sources").get().c, 1);
    await reqJson(env, "POST", "/api/nodes", trial("O:s:T0003"), bearer(token));

    const fetched = await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("O:s:T0002")}/source`);
    assert.equal(fetched.status, 200);
    assert.equal(fetched.json.source, source);
    assert.equal(fetched.json.sha256, sha);
    assert.equal(fetched.json.size, Buffer.byteLength(source));
    const none = await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("O:s:T0003")}/source`);
    assert.equal(none.status, 404);
    assert.equal(none.json.error, "no_source");

    for (const path of ["/api/dag", "/api/nodes", "/api/nodes?lane=O", `/api/nodes/${encodeURIComponent("O:s:T0001")}`, "/api/search?q=adapt"]) {
      const res = await reqJson(env, "GET", path);
      assert.ok(!JSON.stringify(res.json).includes("UNIQUE-SOURCE-MARKER"), `${path} leaked a source body`);
    }
    const listed = await reqJson(env, "GET", "/api/nodes?lane=O");
    assert.deepEqual(listed.json.nodes.map((n) => n.has_source).sort(), [false, true, true]);
  });

  it("records several parents with relations, backfills legacy parent_id, and returns all DAG edges", async () => {
    const legacy = `INSERT INTO nodes (id, parent_id, lane, run_id, decision, verified, created_at) VALUES
      ('C2:old:T0001', NULL, 'C2', 'old', 'keep_baseline', 1, '2026-11-01T00:00:00Z'),
      ('C2:old:T0002', 'C2:old:T0001', 'C2', 'old', 'keep', 0, '2026-11-01T00:01:00Z');`;
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret", preMigration: legacy });
    // Migration backfill: legacy parent_id became an incumbent edge; verified became state.
    assert.deepEqual(
      { ...sqlite.prepare("SELECT child, parent, relation FROM node_parents").get() },
      { child: "C2:old:T0002", parent: "C2:old:T0001", relation: "incumbent" }
    );
    assert.equal(sqlite.prepare("SELECT state FROM nodes WHERE id = 'C2:old:T0001'").get().state, "verified");

    const token = await registerToken(env, "combiner");
    const bad = await reqJson(env, "POST", "/api/nodes", trial("C2:new:T0001", { parent_ids: [{ id: "C2:old:T0001", relation: "stole" }] }), bearer(token));
    assert.equal(bad.status, 400);
    assert.equal(bad.json.error, "invalid_relation");

    const child = await reqJson(
      env,
      "POST",
      "/api/nodes",
      trial("C2:new:T0001", {
        parent_ids: [
          { id: "C2:old:T0002", relation: "incumbent" },
          { id: "C2:old:T0001", relation: "combines" },
        ],
      }),
      bearer(token)
    );
    assert.equal(child.status, 201);
    assert.equal(child.json.node.parent_id, "C2:old:T0002"); // kept for old clients

    const dag = await reqJson(env, "GET", "/api/dag");
    const edges = dag.json.edges.map((e) => `${e.source}>${e.target}:${e.relation}`).sort();
    assert.deepEqual(edges, [
      "C2:old:T0001>C2:new:T0001:combines",
      "C2:old:T0001>C2:old:T0002:incumbent",
      "C2:old:T0002>C2:new:T0001:incumbent",
    ]);
    assert.ok(dag.json.edges.every((e) => e.lane === "C2" && typeof e.decision === "string"));

    const detail = await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("C2:new:T0001")}`);
    assert.deepEqual(detail.json.parents.map((p) => `${p.id}:${p.relation}`).sort(), [
      "C2:old:T0001:combines",
      "C2:old:T0002:incumbent",
    ]);
    const root = await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("C2:old:T0001")}`);
    assert.deepEqual(root.json.children.map((c) => c.id).sort(), ["C2:new:T0001", "C2:old:T0002"]);
  });

  it("enforces research-state rules and keeps the verified column consistent", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_INVITE_CODE = "inv";
    const author = await registerToken(env, "state-author");
    const prov = await registerToken(env, "state-prov");
    const contrib = (await register(env, "state-contrib", { invite_code: "inv" }, "192.0.2.50")).json.token;
    const id = "C3:st:T0001";
    const path = `/api/nodes/${encodeURIComponent(id)}/state`;
    await reqJson(env, "POST", "/api/nodes", trial(id, { soft_min_eff: 0.9 }), bearer(author));
    await reqJson(env, "POST", "/api/nodes", trial("C3:st:T0002", { soft_min_eff: 0.1 }), bearer(author));
    passGate(sqlite, [id, "C3:st:T0002"]);

    assert.equal((await reqJson(env, "POST", path, { state: "bogus" }, bearer(contrib))).status, 400);
    // Only maintainers set verified, even the author cannot.
    assert.equal((await reqJson(env, "POST", path, { state: "verified" }, bearer(author))).status, 403);
    assert.equal((await reqJson(env, "POST", path, { state: "verified" }, bearer(contrib))).status, 403);
    // Provisional tokens cannot flag other authors' trials.
    assert.equal((await reqJson(env, "POST", path, { state: "disputed", reason: "x" }, bearer(prov))).json.error, "forbidden_tier");
    // Contributors flag with a reason.
    assert.equal((await reqJson(env, "POST", path, { state: "disputed" }, bearer(contrib))).json.error, "reason_required");
    const flagged = await reqJson(env, "POST", path, { state: "disputed", reason: "fails on dim 20" }, bearer(contrib));
    assert.equal(flagged.status, 200);
    assert.equal(flagged.json.node.state, "disputed");
    assert.equal(flagged.json.node.state_by, "state-contrib");
    // Disputed trials leave the frontier.
    assert.equal((await reqJson(env, "GET", "/api/frontier")).json.frontier.C3.id, "C3:st:T0002");

    const verified = await reqJson(env, "POST", path, { state: "verified", reason: "reproduced" }, ADMIN);
    assert.equal(verified.json.node.verified, 1);
    assert.equal(sqlite.prepare("SELECT verified FROM nodes WHERE id = ?").get(id).verified, 1);
    // Verified is locked against contributor flags.
    assert.equal((await reqJson(env, "POST", path, { state: "needs-replication", reason: "again" }, bearer(contrib))).status, 409);
    // Authors may retract their own trial at any time; verified drops back to 0.
    const retracted = await reqJson(env, "POST", path, { state: "retracted", reason: "bug in my eval" }, bearer(author));
    assert.equal(retracted.status, 200);
    assert.equal(retracted.json.node.state, "retracted");
    assert.equal(retracted.json.node.verified, 0);
    // ...but not someone else's.
    const other = `/api/nodes/${encodeURIComponent("C3:st:T0002")}/state`;
    assert.equal((await reqJson(env, "POST", other, { state: "retracted" }, bearer(contrib))).status, 403);
  });
});

describe("notes, search and MCP tools", () => {
  it("creates, lists, reads and updates hypotheses and insights with size caps and permissions", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_INVITE_CODE = "inv";
    const ada = await registerToken(env, "note-ada");
    const prov = await registerToken(env, "note-prov");
    const contrib = (await register(env, "note-contrib", { invite_code: "inv" }, "192.0.2.60")).json.token;

    assert.equal((await reqJson(env, "POST", "/api/notes", { kind: "rumour", title: "t" }, bearer(ada))).status, 400);
    assert.equal((await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "t".repeat(201) }, bearer(ada))).status, 400);
    assert.equal((await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "t", body: "b".repeat(16001) }, bearer(ada))).status, 400);
    assert.equal((await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "t", state: "supported" }, bearer(ada))).status, 400);

    const hyp = await reqJson(
      env,
      "POST",
      "/api/notes",
      { kind: "hypothesis", lane: "O", title: "Robust Fisher beats diagonal on funnels", body: "MAD scale estimate", node_ids: ["O:r:T0002"] },
      bearer(ada)
    );
    assert.equal(hyp.status, 201);
    assert.equal(hyp.json.note.state, "open");
    assert.equal(hyp.json.note.author, "note-ada");
    assert.deepEqual(hyp.json.note.node_ids, ["O:r:T0002"]);
    const id = hyp.json.note.id;
    await reqJson(env, "POST", "/api/notes", { kind: "insight", lane: "O", title: "Warmup starvation games Tier 1" }, bearer(ada));
    await reqJson(env, "POST", "/api/notes", { kind: "insight", lane: "C2", title: "Zigzag needs bounds" }, bearer(ada));

    const list = await reqJson(env, "GET", "/api/notes?lane=O&kind=hypothesis&state=open");
    assert.equal(list.json.count, 1);
    assert.equal(list.json.notes[0].id, id);
    assert.equal((await reqJson(env, "GET", "/api/notes?lane=O")).json.count, 2);
    const paged = await reqJson(env, "GET", "/api/notes?limit=2");
    assert.equal(paged.json.next_offset, 2);
    assert.equal((await reqJson(env, "GET", "/api/notes?limit=2&offset=2")).json.count, 1);
    assert.equal((await reqJson(env, "GET", `/api/notes/${id}`)).json.note.title, "Robust Fisher beats diagonal on funnels");

    const path = `/api/notes/${id}`;
    assert.equal((await reqJson(env, "PATCH", path, { state: "verified" }, bearer(ada))).status, 400);
    assert.equal((await reqJson(env, "PATCH", path, { state: "refuted" }, bearer(prov))).json.error, "forbidden_tier");
    assert.equal((await reqJson(env, "PATCH", path, { title: "hijack" }, bearer(contrib))).json.error, "forbidden_note_owner");
    const refuted = await reqJson(env, "PATCH", path, { state: "refuted", reason: "O:r:T0007 shows no gain" }, bearer(contrib));
    assert.equal(refuted.status, 200);
    assert.equal(refuted.json.note.state, "refuted");
    assert.equal(refuted.json.note.state_by, "note-contrib");
    const edited = await reqJson(env, "PATCH", path, { body: "MAD scale, revised", state: "needs-replication" }, bearer(ada));
    assert.equal(edited.json.note.body, "MAD scale, revised");
    assert.equal(edited.json.note.state, "needs-replication");
  });

  it("searches trials and notes with AND terms, lane and kind filters, and pagination", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const token = await registerToken(env, "searcher");
    await reqJson(env, "POST", "/api/nodes", trial("C2:pdmp:T0001", { hypothesis: "Zigzag PDMP with adaptive refresh", codex_refs: ["pdmp-zigzag"] }), bearer(token));
    await reqJson(env, "POST", "/api/nodes", trial("C2:pdmp:T0002", { title: "Boomerang sampler", hypothesis: "elliptical refresh" }), bearer(token));
    await reqJson(env, "POST", "/api/nodes", trial("O:fisher:T0001", { hypothesis: "Low-rank Fisher 100% better" }), bearer(token));
    await reqJson(env, "POST", "/api/notes", { kind: "insight", lane: "C2", title: "Refresh rate matters", body: "zigzag needs a refresh rate near 1" }, bearer(token));

    const both = await reqJson(env, "GET", "/api/search?q=zigzag");
    assert.equal(both.status, 200);
    assert.deepEqual(both.json.results.map((r) => r.kind).sort(), ["node", "note"]);
    const node = both.json.results.find((r) => r.kind === "node");
    assert.equal(node.id, "C2:pdmp:T0001");
    assert.match(node.snippet, /\[Zigzag\]/);
    assert.equal(node.author, "searcher");
    assert.equal(node.state, "unverified");

    assert.equal((await reqJson(env, "GET", "/api/search?q=zigzag%20refresh&kind=node")).json.count, 1);
    assert.equal((await reqJson(env, "GET", "/api/search?q=refresh&lane=O")).json.count, 0);
    assert.equal((await reqJson(env, "GET", "/api/search?q=searcher")).json.count, 4); // author
    assert.equal((await reqJson(env, "GET", "/api/search?q=pdmp-zigzag")).json.count, 1); // technique ref
    // LIKE wildcards are literal.
    assert.equal((await reqJson(env, "GET", "/api/search?q=100%25")).json.count, 1);
    assert.equal((await reqJson(env, "GET", "/api/search?q=%25%25")).status, 400);

    const page1 = await reqJson(env, "GET", "/api/search?q=refresh&limit=2");
    assert.equal(page1.json.count, 2);
    assert.equal(page1.json.next_offset, 2);
    // Title hits rank first.
    assert.equal(page1.json.results[0].title, "Refresh rate matters");
    const page2 = await reqJson(env, "GET", "/api/search?q=refresh&limit=2&offset=2");
    assert.equal(page2.json.count, 1);
    assert.equal(page2.json.next_offset, null);
  });

  it("exposes the new operations as MCP tools with the same auth and limits", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const call = (name, args, headers = {}) =>
      reqJson(env, "POST", "/api/mcp", { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } }, headers);

    const reg = await call("flywheel_register", { handle: "mcp-agent" }, fromIp("192.0.2.70"));
    assert.equal(reg.json.result.isError, false);
    const token = reg.json.result.structuredContent.token;

    assert.equal((await call("flywheel_add_note", { kind: "insight", title: "x" })).status, 401);
    const note = await call("flywheel_add_note", { kind: "hypothesis", lane: "C1", title: "Funnel reparam helps" }, bearer(token));
    assert.equal(note.json.result.isError, false);
    const posted = await call(
      "flywheel_post_node",
      { ...trial("C1:mcp:T0001"), source: "print(1)\n", parent_ids: [{ id: "C1:x:T0009", relation: "combines" }] },
      bearer(token)
    );
    assert.equal(posted.json.result.structuredContent.node.has_source, true);

    const src = await call("flywheel_get_source", { node_id: "C1:mcp:T0001" });
    assert.equal(src.json.result.structuredContent.source, "print(1)\n");
    const found = await call("flywheel_search", { q: "funnel" });
    assert.equal(found.json.result.structuredContent.results[0].kind, "note");
    const notes = await call("flywheel_list_notes", { lane: "C1", kind: "hypothesis" });
    assert.equal(notes.json.result.structuredContent.count, 1);
    const queue = await call("flywheel_verify_queue", {});
    assert.equal(queue.json.result.structuredContent.items[0].node_id, "C1:mcp:T0001");
    const own = await call("flywheel_verify_claim", {}, bearer(token));
    assert.equal(own.json.result.isError, true);
    const retract = await call("flywheel_set_node_state", { id: "C1:mcp:T0001", state: "retracted" }, bearer(token));
    assert.equal(retract.json.result.structuredContent.node.state, "retracted");
  });
});

describe("verification queue", () => {
  async function setup() {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_INVITE_CODE = "inv";
    // Verifying needs the contributor tier, so every party here registers with the invite.
    const author = (await register(env, "q-author", { invite_code: "inv" }, "192.0.2.81")).json.token;
    const v1 = (await register(env, "q-verifier-1", { invite_code: "inv" }, "192.0.2.82")).json.token;
    const v2 = (await register(env, "q-verifier-2", { invite_code: "inv" }, "192.0.2.80")).json.token;
    const post = (id, extra) => reqJson(env, "POST", "/api/nodes", trial(id, { source: `# ${id}\n`, ...extra }), bearer(author));
    return { env, sqlite, author, v1, v2, post };
  }

  it("queues every trial with source on a posterior lane and the release yardstick, whatever it claims, best claim first", async () => {
    const { env, post } = await setup();
    // The very first trial of a lane, with no claimed speed-up, is queued at once.
    assert.equal((await post("O:q:T0001", { decision: "keep_baseline", claimed_speedup: null })).json.verify_queued, true);
    assert.equal((await post("O:q:T0002", { decision: "keep", claimed_speedup: 1.1 })).json.verify_queued, true);
    // The author's decision is not a filter: only the verifier's measurement scores a trial.
    assert.equal((await post("O:q:T0003", { decision: "discard_no_gain", claimed_speedup: 0.5 })).json.verify_queued, true);
    assert.equal((await post("O:q:T0004", { decision: "keep", claimed_speedup: 9, source: null })).json.verify_queued, false); // no source
    assert.equal((await post("O:q:T0005", { decision: "keep", claimed_speedup: 3 })).json.verify_queued, true);
    // Idempotent: a re-post does not queue twice.
    assert.equal((await post("O:q:T0005", { decision: "keep", claimed_speedup: 3 })).json.verify_queued, false);
    // Exploratory (no yardstick), another yardstick, or a lane off the posterior frontier: never queued.
    assert.equal((await post("O:q:T0006", { yardstick: null, claimed_speedup: 5 })).json.verify_queued, false);
    assert.equal((await post("O:q:T0007", { yardstick: "v1-judge", claimed_speedup: 5 })).json.verify_queued, false);
    assert.equal((await post("S:q:T0001", { claimed_speedup: 5 })).json.verify_queued, false);

    const queue = await reqJson(env, "GET", "/api/verify/queue?lane=O");
    // Highest claim first, unclaimed last: a scheduling hint only.
    assert.deepEqual(queue.json.items.map((i) => i.node_id), ["O:q:T0005", "O:q:T0002", "O:q:T0003", "O:q:T0001"]);
    const item = queue.json.items[0];
    assert.equal(item.status, "queued");
    assert.equal(item.available, true);
    assert.equal(item.reason, "new_trial");
    assert.equal(item.node.author, "q-author");
    assert.equal(item.node.has_source, true);
    assert.deepEqual([item.node.claimed_speedup, item.node.verified_speedup], [3, null]);
    assert.ok(!("lease_token_hash" in item));
  });

  it("a trial without source is never queued, however much it claims, and does not hold back others", async () => {
    const { env, post } = await setup();
    assert.equal((await post("C1:p:T0001", { decision: "keep", claimed_speedup: 999, source: null })).json.verify_queued, false);
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("C1:p:T0001")}/verify`, {}, ADMIN);
    assert.equal((await post("C1:p:T0002", { decision: "keep", claimed_speedup: 1.01 })).json.verify_queued, true);
  });

  it("only contributors and maintainers may lease or post verification results (REST and MCP)", async () => {
    const { env, post } = await setup();
    const prov = await registerToken(env, "q-provisional");
    await post("O:q:T0001", { decision: "keep_baseline", soft_min_eff: 0.001 });
    const lease = await reqJson(env, "POST", "/api/verify/claim", { lane: "O" }, bearer(prov));
    assert.equal(lease.status, 403);
    assert.equal(lease.json.error, "forbidden_tier");
    const result = await reqJson(env, "POST", `/api/verify/${encodeURIComponent("O:q:T0001")}/result`, { lease_token: "vlease_x", passed: false }, bearer(prov));
    assert.equal(result.status, 403);
    assert.equal(result.json.error, "forbidden_tier");
    const mcp = await reqJson(env, "POST", "/api/mcp", { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "flywheel_verify_claim", arguments: {} } }, bearer(prov));
    assert.equal(mcp.json.result.structuredContent.error, "forbidden_tier");
    const flag = await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:q:T0001")}/state`, { state: "disputed", reason: "x" }, bearer(prov));
    assert.equal(flag.json.error, "forbidden_tier");
    // Provisional accounts still retract their own trials.
    await reqJson(env, "POST", "/api/nodes", trial("O:own:T0001"), bearer(prov));
    assert.equal((await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:own:T0001")}/state`, { state: "retracted" }, bearer(prov))).status, 200);
  });

  it("leases atomically, refuses self-verification and stale or expired leases, and sets replicated/disputed", async () => {
    const { env, sqlite, author, v1, v2, post } = await setup();
    await post("O:q:T0001", { decision: "keep_baseline", soft_min_eff: 0.001 });
    await post("O:q:T0002", { decision: "keep", soft_min_eff: 0.002 });

    // An author cannot lease or verify its own trial.
    const self = await reqJson(env, "POST", "/api/verify/claim", { lane: "O" }, bearer(author));
    assert.equal(self.status, 404);
    assert.equal(self.json.error, "queue_empty");
    const selfNamed = await reqJson(env, "POST", "/api/verify/claim", { node_id: "O:q:T0001" }, bearer(author));
    assert.equal(selfNamed.json.error, "forbidden_self_verification");
    const selfResult = await reqJson(env, "POST", `/api/verify/${encodeURIComponent("O:q:T0001")}/result`, { lease_token: "vlease_x", passed: true }, bearer(author));
    assert.equal(selfResult.status, 403);
    assert.equal(selfResult.json.error, "forbidden_self_verification");

    // Two verifiers get two different items; a third claim finds nothing.
    const l1 = await reqJson(env, "POST", "/api/verify/claim", { lane: "O" }, bearer(v1));
    const l2 = await reqJson(env, "POST", "/api/verify/claim", {}, bearer(v2));
    assert.equal(l1.status, 200);
    assert.equal(l2.status, 200);
    assert.notEqual(l1.json.lease.node_id, l2.json.lease.node_id);
    assert.ok(l1.json.lease.lease_token.startsWith("vlease_"));
    assert.equal(l1.json.node.has_source, true);
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", {}, bearer(v2))).json.error, "queue_empty");
    // The lease token is stored hashed.
    assert.ok(!JSON.stringify(sqlite.prepare("SELECT * FROM verify_queue").all()).includes(l1.json.lease.lease_token));

    const r1 = `/api/verify/${encodeURIComponent(l1.json.lease.node_id)}/result`;
    const stale = await reqJson(env, "POST", r1, { lease_token: l2.json.lease.lease_token, passed: true, ...PASS_VERDICT }, bearer(v1));
    assert.equal(stale.status, 409);
    assert.equal(stale.json.error, "stale_lease");
    // Someone else's correct token does not work for a different holder either.
    assert.equal((await reqJson(env, "POST", r1, { lease_token: l1.json.lease.lease_token, passed: true, ...PASS_VERDICT }, bearer(v2))).status, 409);

    const pass = await reqJson(env, "POST", r1, { lease_token: l1.json.lease.lease_token, passed: true, metrics: { soft_min_eff: 0.0011 }, ...PASS_VERDICT }, bearer(v1));
    assert.equal(pass.status, 200);
    assert.equal(pass.json.node.state, "replicated");
    assert.equal(pass.json.node.verified, 0);
    // Replaying the same token after completion is refused.
    assert.equal((await reqJson(env, "POST", r1, { lease_token: l1.json.lease.lease_token, passed: false }, bearer(v1))).json.error, "not_leased");

    // Expired lease: the item becomes available again and the old token is refused.
    const r2 = `/api/verify/${encodeURIComponent(l2.json.lease.node_id)}/result`;
    sqlite.prepare("UPDATE verify_queue SET lease_expires_at = '2020-01-01T00:00:00.000Z' WHERE node_id = ?").run(l2.json.lease.node_id);
    assert.equal((await reqJson(env, "POST", r2, { lease_token: l2.json.lease.lease_token, passed: true, ...PASS_VERDICT }, bearer(v2))).json.error, "lease_expired");
    const re = await reqJson(env, "POST", "/api/verify/claim", {}, bearer(v1));
    assert.equal(re.json.lease.node_id, l2.json.lease.node_id);
    assert.equal(re.json.lease.attempts, 2);
    assert.equal((await reqJson(env, "POST", r2, { lease_token: l2.json.lease.lease_token, passed: true, ...PASS_VERDICT }, bearer(v2))).status, 409);
    const fail = await reqJson(env, "POST", r2, { lease_token: re.json.lease.lease_token, passed: false, note: "tier1 failed on seed 7" }, bearer(v1));
    assert.equal(fail.json.node.state, "disputed");
    assert.match(fail.json.node.state_reason, /tier1 failed on seed 7/);

    const done = await reqJson(env, "GET", "/api/verify/queue?status=done");
    assert.deepEqual(done.json.items.map((i) => i.result).sort(), ["fail", "pass"]);
    assert.equal(done.json.items.find((i) => i.result === "pass").result_metrics.soft_min_eff, 0.0011);
    // A needs-replication flag puts a done item back in the queue.
    const flag = await reqJson(env, "POST", `/api/nodes/${encodeURIComponent(l1.json.lease.node_id)}/state`, { state: "needs-replication", reason: "rerun on new judge" }, bearer(v2));
    assert.equal(flag.status, 200);
    assert.equal((await reqJson(env, "GET", "/api/verify/queue")).json.items[0].reason, "needs-replication");
  });
});

// ---------------------------------------------------------------------------
// Bounded reads: /api/overview, /api/runs, /api/nodes filters, node detail, bounded DAG.
// ---------------------------------------------------------------------------

const TRIAL_COLUMNS = [
  "id", "parent_id", "lane", "run_id", "trial_id", "agent_model", "author", "author_tier", "title", "hypothesis",
  "decision", "soft_min_eff", "claimed_speedup", "verified_speedup", "yardstick", "real_stan_passed", "real_stan_total", "real_gate",
  "real_models_passed", "sbc_passed", "invariance_passed", "verified_ci_low", "real_gate_by", "eval_digest", "panel_version", "verified", "state", "codex_refs",
  "metrics_json", "dims", "created_at",
];

/** The stored form of GATE_PASS, for rows written straight into SQLite. */
const GATE_PASS_ROW = {
  real_gate: REAL_GATE.id, real_stan_passed: REAL_GATE.required, real_stan_total: REAL_GATE.required,
  real_models_passed: JSON.stringify([...REAL_GATE.requiredModels].sort()), sbc_passed: 1, invariance_passed: 1, verified_ci_low: 1.15, real_gate_by: "verifier",
  eval_digest: GATE_PASS.eval_digest, panel_version: GATE_PASS.panel_version,
};

/**
 * Inserts trials straight into SQLite (triggers keep run_stats current), then backfills the step
 * flags. With `gate`, a kept row that gives no real_stan_total gets a passing verdict
 * (GATE_PASS_ROW) and is 'replicated', as an independent verifier leaves it, so it can be a step;
 * without it, no seeded trial has a verdict. verified_speedup follows soft_min_eff.
 */
function seedTrials(sqlite, rows, { gate = false } = {}) {
  const stmt = sqlite.prepare(
    `INSERT INTO nodes (${TRIAL_COLUMNS.join(", ")}) VALUES (${TRIAL_COLUMNS.map(() => "?").join(", ")})`
  );
  sqlite.exec("BEGIN");
  for (const r of rows) {
    const [lane, run_id, trial_id] = r.id.split(":");
    const row = {
      parent_id: null, lane, run_id, trial_id, agent_model: "model-x", author: `${run_id}-author`, author_tier: null,
      title: `${trial_id}: ${r.hypothesis ?? "idea"}`, hypothesis: "idea", decision: "discard_no_gain",
      soft_min_eff: null, real_stan_passed: null, real_stan_total: null, verified: 0, state: "unverified",
      ...(gate && !("real_stan_total" in r) && String(r.decision ?? "").startsWith("keep") ? { ...GATE_PASS_ROW, state: "replicated" } : {}),
      codex_refs: "[]", metrics_json: '{"loc":10}', dims: "[6,20]", yardstick: Y,
      claimed_speedup: speedupOf(r.soft_min_eff), verified_speedup: speedupOf(r.soft_min_eff), ...r,
    };
    stmt.run(...TRIAL_COLUMNS.map((c) => row[c] ?? null));
  }
  sqlite.exec("COMMIT");
  sqlite.exec(BACKFILL_SQL);
}

const ts = (i) => new Date(Date.UTC(2026, 0, 1) + i * 60_000).toISOString();

/** Stores a passing verdict on trials an author posted (as a verifier would) and recomputes the flags. */
function passGate(sqlite, ids) {
  const stmt = sqlite.prepare(
    `UPDATE nodes SET state = 'replicated', verified_speedup = coalesce(verified_speedup, claimed_speedup, 1.5),
       verified_ci_low = coalesce(verified_ci_low, 1.15), real_gate = ?,
       real_stan_passed = ${REAL_GATE.required}, real_stan_total = ${REAL_GATE.required}, real_models_passed = ?, sbc_passed = 1, invariance_passed = 1, real_gate_by = 'verifier',
       eval_digest = 'v2fp-0123456789abcdef', panel_version = 'v2-panel-1'
     WHERE id = ?`
  );
  for (const id of ids) stmt.run(REAL_GATE.id, GATE_PASS_ROW.real_models_passed, id);
  sqlite.exec(BACKFILL_SQL);
}

describe("bounded reads", () => {
  it("/api/overview: totals, lanes with frontier, Stan pick, claims, alignment and models", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    seedTrials(sqlite, [
      // Lane O, run r1: first kept scored trial at T2 (0.1), then improvements; T6 is the frontier.
      { id: "O:r1:T1", decision: "discard_tier0", created_at: ts(1) },
      { id: "O:r1:T2", decision: "keep_baseline", soft_min_eff: 0.1, created_at: ts(2), agent_model: "glm", ...GATE_PASS_ROW, state: "replicated" },
      { id: "O:r1:T3", decision: "discard_no_gain", soft_min_eff: 0.05, created_at: ts(3) },
      { id: "O:r1:T4", decision: "keep", soft_min_eff: 0.2, created_at: ts(4), ...GATE_PASS_ROW, state: "replicated" },
      { id: "O:r1:T5", decision: "archive_only", soft_min_eff: 0.9, created_at: ts(5) },
      { id: "O:r1:T6", decision: "keep_incumbent_failed", soft_min_eff: 0.3, created_at: ts(6) },
      { id: "O:r1:T7", decision: "keep", soft_min_eff: 0.4, created_at: ts(7), ...GATE_PASS_ROW, state: "replicated" },
      // Another O run, never kept; a disputed high score that must not be the frontier.
      { id: "O:r2:T1", decision: "keep", soft_min_eff: 0.95, state: "disputed", created_at: ts(8), author: "bob", agent_model: "deepseek" },
      { id: "O:r2:T2", decision: "discard_no_gain", soft_min_eff: 0.01, created_at: ts(9), author: "bob",
        real_stan_passed: 4, real_stan_total: 5 },
      // Lane C2 with only discards: no frontier.
      { id: "C2:z:T1", decision: "discard_tier1", soft_min_eff: 0.002, created_at: ts(10), agent_model: null },
    ]);
    await reqJson(env, "POST", "/api/claims", { task_id: "t", lane: "O", agent: "x" }, ADMIN);

    const res = await reqJson(env, "GET", "/api/overview");
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Cache-Control"), "public, max-age=30, s-maxage=30");
    const o = res.json;
    assert.deepEqual(Object.keys(o).sort(), ["alignment", "claims", "lanes", "models", "real_gate", "totals", "v2_algo_lanes", "v2_lanes", "yardstick"]);
    assert.equal(o.real_gate, REAL_GATE.id);
    assert.deepEqual(
      { ...o.totals, latest_at: undefined },
      // Steps in O: T2, T4, T7, the trials with a passing verdict (T6 has none). In v2 every step,
      // the first one included, beat its bar (Stan NUTS, then the latest step) by 20%: three improvements.
      { trials: 10, kept: 5, runs: 3, contributors: 3, improvements: 3, claims: 1, latest_at: undefined }
    );
    assert.equal(o.totals.latest_at, ts(10));
    // Every v2 lane is listed, with or without trials.
    assert.deepEqual(o.lanes.map((l) => [l.lane, l.status]), [["O", "posterior"], ["C1", "posterior"], ["C2", "posterior"], ["C3", "posterior"], ["S", "engine"]]);

    const a1 = o.lanes[0];
    assert.deepEqual(
      { trials: a1.trials, kept: a1.kept, runs: a1.runs, latest_at: a1.latest_at, steps: a1.steps },
      { trials: 9, kept: 5, runs: 2, latest_at: ts(9), steps: 3 }
    );
    const frontier = await reqJson(env, "GET", "/api/frontier");
    assert.deepEqual(a1.frontier, frontier.json.frontier.O); // same row as /api/frontier
    assert.equal(a1.frontier.id, "O:r1:T7");
    assert.deepEqual([a1.frontier.verified_speedup, a1.frontier.yardstick, a1.frontier.score_status], [400, Y, "passed"]);
    assert.ok(!("run" in a1));
    // Highest pass share wins, newest on ties (T2, T4 and T7 are all 4/4; T7 is the newest).
    assert.deepEqual(a1.stan, { id: "O:r1:T7", run_id: "r1", trial_id: "T7", real_stan_passed: REAL_GATE.required, real_stan_total: REAL_GATE.required });

    const a3 = o.lanes.find((l) => l.lane === "C2");
    assert.deepEqual([a3.frontier, a3.steps], [null, 0]);
    assert.equal(a3.stan, null);

    assert.equal(o.claims.length, 1);
    assert.deepEqual(o.alignment.map((p) => p.id), ["O:r1:T2", "O:r1:T4", "O:r1:T7", "O:r2:T2"]);
    assert.equal(o.alignment[3].real_stan_pass_rate, 0.8);
    assert.deepEqual(o.models, ["deepseek", "glm", "model-x"]);
  });

  it("/api/runs: newest activity first, paging, slim nodes, truncation to the latest 150, base_eff over the whole run", async () => {
    const { env, sqlite } = makeEnv();
    const rows = [];
    for (let i = 1; i <= 200; i += 1) {
      rows.push({
        id: `O:big:T${String(i).padStart(4, "0")}`,
        decision: i === 3 ? "keep_baseline" : i % 50 === 0 ? "keep" : "discard_no_gain",
        soft_min_eff: i === 3 ? 0.07 : 0.01,
        real_stan_total: i === 199 ? 5 : null,
        real_stan_passed: i === 199 ? 2 : null,
        created_at: ts(i),
        author: "ada",
        author_tier: "provisional",
        agent_model: "claude",
      });
    }
    for (let r = 0; r < 30; r += 1) {
      rows.push({ id: `C1:small${r}:T1`, decision: "keep", soft_min_eff: 0.2, created_at: ts(1000 + r) });
    }
    seedTrials(sqlite, rows);

    const page1 = await reqJson(env, "GET", "/api/runs?limit=24");
    assert.equal(page1.status, 200);
    assert.equal(page1.json.count, 31);
    assert.equal(page1.json.runs.length, 24);
    assert.equal(page1.json.next_offset, 24);
    assert.equal(page1.json.runs[0].run_id, "small29"); // newest activity first
    const page2 = await reqJson(env, "GET", "/api/runs?limit=24&offset=24");
    assert.equal(page2.json.runs.length, 7);
    assert.equal(page2.json.next_offset, null);
    assert.equal(page2.json.runs.at(-1).run_id, "big");

    const big = (await reqJson(env, "GET", "/api/runs?lane=O")).json;
    assert.equal(big.count, 1);
    const run = big.runs[0];
    assert.deepEqual(
      { ...run, nodes: undefined },
      {
        lane: "O", run_id: "big", author: "ada", author_tier: "provisional", agent_model: "claude",
        trials: 200, kept: 5, first_at: ts(1), last_at: ts(200), base_eff: 0.07, truncated: true, nodes: undefined,
      }
    );
    assert.equal(run.nodes.length, 150);
    assert.equal(run.nodes[0].id, "O:big:T0051"); // the latest 150, in trial order
    assert.equal(run.nodes.at(-1).id, "O:big:T0200");
    assert.deepEqual(Object.keys(run.nodes[0]).sort(), ["created_at", "decision", "id", "soft_min_eff", "stan", "state", "trial_id"]);
    assert.equal(run.nodes.find((n) => n.id === "O:big:T0199").stan, true);
    assert.equal(run.nodes.find((n) => n.id === "O:big:T0198").stan, false);
    const small = page1.json.runs[0];
    assert.equal(small.truncated, false);
    assert.equal(small.nodes.length, 1);
    assert.equal((await reqJson(env, "GET", "/api/runs?limit=500")).json.limit, 60);
  });

  it("/api/nodes: offset, total count, outcome/stan/q/model filters, no metrics_json", async () => {
    const { env, sqlite } = makeEnv();
    const rows = [];
    const decisions = ["keep", "keep_baseline", "keep_simpler", "keep_incumbent_failed", "archive_only", "discard_no_gain", "discard_tier0"];
    for (let i = 0; i < 140; i += 1) {
      rows.push({
        id: `${["S", "O"][i % 2]}:run${i % 7}:T${i}`,
        decision: decisions[i % 7],
        soft_min_eff: i / 1000,
        agent_model: i % 3 === 0 ? "glm-5" : "opus",
        hypothesis: i === 77 ? "Zigzag PDMP with 100% refresh" : "plain idea",
        real_stan_total: i % 10 === 0 ? 5 : null,
        real_stan_passed: i % 10 === 0 ? 3 : null,
        created_at: ts(i),
      });
    }
    seedTrials(sqlite, rows);

    const first = await reqJson(env, "GET", "/api/nodes");
    assert.equal(first.json.count, 140);
    assert.equal(first.json.limit, 50);
    assert.equal(first.json.nodes.length, 50);
    assert.equal(first.json.next_offset, 50);
    assert.equal(first.json.nodes[0].id, "O:run6:T139"); // newest first
    assert.ok(!("metrics_json" in first.json.nodes[0]));
    assert.deepEqual(first.json.nodes[0].metrics, { loc: 10 });
    const last = await reqJson(env, "GET", "/api/nodes?offset=100");
    assert.equal(last.json.nodes.length, 40);
    assert.equal(last.json.next_offset, null);
    assert.equal((await reqJson(env, "GET", "/api/nodes?limit=999")).json.limit, 200);

    const count = async (qs) => (await reqJson(env, "GET", `/api/nodes?${qs}`)).json.count;
    assert.equal(await count("outcome=kept"), 80);
    assert.equal(await count("outcome=archived"), 20);
    assert.equal(await count("outcome=discarded"), 40);
    assert.equal(await count("stan=1"), 14);
    assert.equal(await count("lane=S&outcome=kept"), 40);
    assert.equal(await count("lane=S&run_id=run0&stan=1"), 2);
    assert.equal(await count("model=glm-5"), 47);
    assert.equal(await count("model=glm-5&outcome=kept&stan=1"), 3);
    const kept = await reqJson(env, "GET", "/api/nodes?outcome=kept&limit=200");
    assert.ok(kept.json.nodes.every((n) => decisions.slice(0, 4).includes(n.decision)));

    const q = await reqJson(env, "GET", "/api/nodes?q=zigzag%20100%25");
    assert.equal(q.json.count, 1);
    assert.equal(q.json.nodes[0].id, "O:run0:T77");
    assert.equal(await count("q=run6&lane=S"), 10); // run id is matched too
    assert.equal((await reqJson(env, "GET", "/api/nodes?outcome=lost")).status, 400);
    assert.equal((await reqJson(env, "GET", "/api/nodes?q=%25")).status, 400);
  });

  it("/api/nodes/:id: parents and children with lane/trial/decision, and the notes that cite it", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    seedTrials(sqlite, [
      { id: "O:r:T1", decision: "keep_baseline", created_at: ts(1) },
      { id: "C2:o:T9", decision: "keep", created_at: ts(2) },
    ]);
    const token = await registerToken(env, "linker");
    await reqJson(env, "POST", "/api/nodes", trial("O:r:T2", { parent_id: "O:r:T1", parent_ids: [{ id: "C2:o:T9", relation: "combines" }, { id: "A9:gone:T1", relation: "fork" }] }), bearer(token));
    await reqJson(env, "POST", "/api/nodes", trial("O:r:T3", { parent_id: "O:r:T2" }), bearer(token));
    const n1 = await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "T2 combines well", node_ids: ["O:r:T2", "O:r:T1"] }, bearer(token));
    await reqJson(env, "POST", "/api/notes", { kind: "hypothesis", title: "unrelated", node_ids: ["O:r:T1"] }, bearer(token));

    const d = (await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("O:r:T2")}`)).json;
    assert.deepEqual(d.parents, [
      { id: "C2:o:T9", relation: "combines", lane: "C2", trial_id: "T9", decision: "keep" },
      { id: "A9:gone:T1", relation: "fork", lane: null, trial_id: null, decision: null },
      { id: "O:r:T1", relation: "incumbent", lane: "O", trial_id: "T1", decision: "keep_baseline" },
    ]);
    assert.deepEqual(d.children, [{ id: "O:r:T3", relation: "incumbent", lane: "O", trial_id: "T3", decision: "keep" }]);
    assert.deepEqual(d.notes, [{ id: n1.json.note.id, kind: "insight", title: "T2 combines well", state: "open" }]);
    assert.equal(d.parent.id, "O:r:T1");
    assert.equal(d.node.id, "O:r:T2");
    // Re-linking a note moves its citation.
    await reqJson(env, "PATCH", `/api/notes/${n1.json.note.id}`, { node_ids: ["O:r:T3"] }, bearer(token));
    assert.equal((await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("O:r:T2")}`)).json.notes.length, 0);
    assert.equal((await reqJson(env, "GET", `/api/nodes/${encodeURIComponent("O:r:T1")}`)).json.notes.length, 1);
  });

  it("/api/dag: the newest 300 trials with their edges, plus total and truncated", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(
      sqlite,
      Array.from({ length: 400 }, (_, i) => ({
        id: `O:chain:T${String(i).padStart(4, "0")}`,
        parent_id: i > 0 ? `O:chain:T${String(i - 1).padStart(4, "0")}` : null,
        decision: "keep",
        soft_min_eff: i / 1e4,
        verified_speedup: 1.25 ** i,
        created_at: ts(i),
      })), { gate: true }
    );
    const dag = (await reqJson(env, "GET", "/api/dag")).json;
    assert.equal(dag.nodes.length, 300);
    assert.equal(dag.total, 400);
    assert.equal(dag.truncated, true);
    assert.equal(dag.nodes[0].id, "O:chain:T0100"); // oldest of the newest 300 first
    assert.equal(dag.edges.length, 299); // only edges whose both ends are present
    assert.ok(!("metrics_json" in dag.nodes[0]));
    // The frontier is the latest step: every trial here is 25% faster than the one before it.
    assert.equal(dag.frontier.O.id, "O:chain:T0399");
    assert.equal(dag.frontier.O.frontier_step, true);
    const small = (await reqJson(env, "GET", "/api/dag?lane=C1")).json;
    assert.deepEqual({ n: small.nodes.length, total: small.total, truncated: small.truncated }, { n: 0, total: 0, truncated: false });
  });

  it("keeps run_stats equal to a full recount through inserts, re-posts, state changes, moves and deletes", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const token = await registerToken(env, "counter");
    for (let i = 0; i < 30; i += 1) {
      const d = ["keep", "archive_only", "discard_no_gain", "keep_incumbent_failed"][i % 4];
      await reqJson(env, "POST", "/api/nodes", trial(`${["S", "O", "C1"][i % 3]}:run${i % 4}:T${i}`, { decision: d, soft_min_eff: (i % 5) / 10 }), bearer(token));
    }
    // Idempotent re-posts, a decision change, a run move, Stan scores, deletes, a purge.
    for (let i = 0; i < 30; i += 3) {
      await reqJson(env, "POST", "/api/nodes", trial(`${["S", "O", "C1"][i % 3]}:run${i % 4}:T${i}`, { decision: ["keep", "archive_only", "discard_no_gain", "keep_incumbent_failed"][i % 4], soft_min_eff: (i % 5) / 10 }), bearer(token));
    }
    await reqJson(env, "POST", "/api/nodes", trial("S:run0:T0", { decision: "discard_tier0", soft_min_eff: 0 }), bearer(token));
    await reqJson(env, "POST", "/api/nodes", { ...trial("O:run1:T1"), run_id: "moved" }, bearer(token));
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("C1:run2:T2")}/verify`, { real_stan_passed: 2, real_stan_total: 4 }, ADMIN);
    await reqJson(env, "DELETE", `/api/admin/nodes/${encodeURIComponent("S:run3:T3")}`, undefined, ADMIN);
    const recount = () =>
      sqlite
        .prepare(
          `SELECT lane, run_id, COUNT(*) AS trials,
             SUM(decision IN ('keep','keep_baseline','keep_simpler','keep_incumbent_failed')) AS kept,
             SUM(decision = 'archive_only') AS archived, SUM(coalesce(real_stan_total, 0) > 0) AS stan,
             MIN(created_at) AS first_at, MAX(created_at) AS last_at
           FROM nodes GROUP BY lane, run_id ORDER BY lane, run_id`
        )
        .all()
        .map((r) => ({ ...r }));
    const stats = () =>
      sqlite
        .prepare("SELECT lane, run_id, trials, kept, archived, stan, first_at, last_at FROM run_stats ORDER BY lane, run_id")
        .all()
        .map((r) => ({ ...r }));
    assert.deepEqual(stats(), recount());
    assert.equal((await reqJson(env, "GET", "/api/health")).json.nodes, 29);
    await reqJson(env, "POST", "/api/admin/handles/counter/purge", undefined, ADMIN);
    assert.deepEqual(stats(), []);
    assert.deepEqual((await reqJson(env, "GET", "/api/overview")).json.lanes.filter((l) => l.trials > 0), []);
  });
});

// ---------------------------------------------------------------------------
// Review fixes: one focused test per finding.
// ---------------------------------------------------------------------------

describe("review fixes", () => {
  it("freezes a reviewed or leased trial: re-posts that change what was scored get 409, identical ones succeed", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_INVITE_CODE = "inv";
    const author = await registerToken(env, "freeze-author");
    const verifier = (await register(env, "freeze-verifier", { invite_code: "inv" }, "192.0.2.90")).json.token;
    const base = trial("O:f:T0001", { soft_min_eff: 0.002, source: "print('v1')\n", metrics_json: '{"a": 1, "b": 2}', dims: [6, 20] });
    const post = (extra = {}) => reqJson(env, "POST", "/api/nodes", { ...base, ...extra }, bearer(author));
    assert.equal((await post()).status, 201);

    // Unverified and unleased: the author may still change it.
    assert.equal((await post({ soft_min_eff: 0.003 })).status, 200);
    assert.equal((await post({ soft_min_eff: 0.002 })).status, 200);

    // Leased: changes are refused, identical re-posts (even with reordered JSON) are fine.
    const lease = await reqJson(env, "POST", "/api/verify/claim", { node_id: "O:f:T0001" }, bearer(verifier));
    assert.equal(lease.status, 200);
    const leased = await post({ soft_min_eff: 0.9 });
    assert.equal(leased.status, 409);
    assert.equal(leased.json.error, "trial_locked");
    assert.equal(leased.json.leased, true);
    assert.deepEqual(leased.json.fields, ["soft_min_eff"]);
    assert.equal((await post({ metrics_json: '{"b":2,"a":1}', hypothesis: "reworded" })).status, 200);

    // Replicated: source, lane and decision are frozen too; Stan results stay.
    await reqJson(env, "POST", `/api/verify/${encodeURIComponent("O:f:T0001")}/result`, { lease_token: lease.json.lease.lease_token, passed: true, ...PASS_VERDICT }, bearer(verifier));
    sqlite.prepare("UPDATE nodes SET real_stan_passed = 4, real_stan_total = 5 WHERE id = 'O:f:T0001'").run();
    for (const change of [{ source: "print('v2')\n" }, { decision: "archive_only" }, { b2_max: 0.5 }]) {
      const res = await post(change);
      assert.equal(res.status, 409, JSON.stringify(change));
      assert.equal(res.json.state, "replicated");
    }
    const same = await post();
    assert.equal(same.status, 200);
    assert.equal(same.json.node.state, "replicated");
    assert.equal(same.json.node.soft_min_eff, 0.002);
    assert.equal(same.json.node.real_stan_passed, 4);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM sources").get().c, 1); // the refused source was not stored
  });

  it("fails closed: no FLYWHEEL_API_KEY means no maintainer, unless FLYWHEEL_DEV_OPEN_ADMIN opts in", async () => {
    for (const blank of [undefined, "", "   "]) {
      const { env } = makeEnv({ closed: true });
      env.FLYWHEEL_API_KEY = blank;
      assert.equal((await reqJson(env, "GET", "/api/admin/keys")).status, 401);
      assert.equal((await reqJson(env, "POST", "/api/admin/keys", { handle: "evil", role: "admin" })).status, 401);
      assert.equal((await reqJson(env, "POST", "/api/admin/handles/someone/purge")).status, 401);
      assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:x:T0001"))).status, 401);
      // Registered tokens still work.
      const token = await registerToken(env, "closed-user");
      assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:x:T0001"), bearer(token))).status, 201);
      assert.equal((await reqJson(env, "GET", "/api/admin/keys", undefined, bearer(token))).status, 403);
    }
    const { env } = makeEnv({ closed: true });
    env.FLYWHEEL_DEV_OPEN_ADMIN = "1";
    assert.equal((await reqJson(env, "GET", "/api/admin/keys")).status, 200);
  });

  it("uses one parse of the query for dispatch and the cache key", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, [
      { id: "O:r:T1", decision: "keep", soft_min_eff: 0.1, created_at: ts(1) },
      { id: "C1:r:T1", decision: "keep", soft_min_eff: 0.2, created_at: ts(2) },
    ], { gate: true });
    const store = new Map();
    env.CACHE = {
      async match(req) {
        const hit = store.get(typeof req === "string" ? req : req.url);
        return hit ? hit.clone() : undefined;
      },
      async put(req, resp) {
        store.set(typeof req === "string" ? req : req.url, resp.clone());
      },
    };
    const repeated = await reqJson(env, "GET", "/api/nodes?lane=O&lane=C1");
    assert.deepEqual(repeated.json.nodes.map((n) => n.lane), ["C1"]); // last occurrence wins
    assert.deepEqual((await reqJson(env, "GET", "/api/nodes?lane=O")).json.nodes.map((n) => n.lane), ["O"]);
    assert.deepEqual((await reqJson(env, "GET", "/api/nodes?lane=C1")).json.nodes.map((n) => n.lane), ["C1"]);
    // /api/frontier keeps `lane` in its key.
    assert.deepEqual(Object.keys((await reqJson(env, "GET", "/api/frontier?lane=O")).json.frontier), ["O"]);
    assert.deepEqual(Object.keys((await reqJson(env, "GET", "/api/frontier")).json.frontier), ["C1", "O"]);
  });

  it("returns next_offset null at the 10,000 offset cap (trials, runs, notes)", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, Array.from({ length: 10_100 }, (_, i) => ({ id: `O:r${i}:T1`, created_at: ts(i) })));
    const ins = sqlite.prepare("INSERT INTO notes (id, kind, title, state, author, node_ids, created_at, updated_at) VALUES (?, 'insight', 't', 'open', 'a', '[]', ?, ?)");
    sqlite.exec("BEGIN");
    for (let i = 0; i < 10_100; i += 1) ins.run(`note_${i}`, ts(i), ts(i));
    sqlite.exec("COMMIT");
    for (const path of ["/api/nodes", "/api/runs", "/api/notes"]) {
      const before = (await reqJson(env, "GET", `${path}?limit=50&offset=9900`)).json;
      assert.equal(before.next_offset, 9950, path);
      const atCap = (await reqJson(env, "GET", `${path}?limit=50&offset=9960`)).json;
      assert.equal(atCap.next_offset, null, path);
      assert.equal(atCap.offset, 9960, path);
    }
  });

  it("takes task claims in one statement and renews only the caller's own claims", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const a = await registerToken(env, "claim-a");
    const b = await registerToken(env, "claim-b");
    // Two agents racing for one task: exactly one gets it.
    const race = await Promise.all([
      reqJson(env, "POST", "/api/claims", { task_id: "race", lane: "O", agent: "x" }, bearer(a)),
      reqJson(env, "POST", "/api/claims", { task_id: "race", lane: "O", agent: "y" }, bearer(b)),
    ]);
    assert.deepEqual(race.map((r) => r.status).sort(), [201, 409]);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM claims WHERE task_id = 'race' AND status = 'active'").get().c, 1);

    // Two active claims (left by the old race): b's forced renewal must not abandon a's.
    const later = new Date(Date.now() + 3_600_000).toISOString();
    sqlite.prepare("INSERT INTO claims (id, task_id, lane, agent, status, expires_at, created_at) VALUES ('ca', 'dup', 'O', 'claim-a:x', 'active', ?, '2026-01-01T00:00:00Z')").run(later);
    sqlite.prepare("INSERT INTO claims (id, task_id, lane, agent, status, expires_at, created_at) VALUES ('cb', 'dup', 'O', 'claim-b:y', 'active', ?, '2026-01-02T00:00:00Z')").run(later);
    const forced = await reqJson(env, "POST", "/api/claims", { task_id: "dup", lane: "O", agent: "y", force: true }, bearer(b));
    assert.equal(forced.status, 403);
    assert.equal(sqlite.prepare("SELECT status FROM claims WHERE id = 'ca'").get().status, "active");
    // A handle that is a prefix of another does not own its claims.
    const c = await registerToken(env, "claim");
    assert.equal((await reqJson(env, "PATCH", "/api/claims/ca", { status: "done" }, bearer(c))).status, 403);
    assert.equal((await reqJson(env, "PATCH", "/api/claims/ca", { status: "done" }, bearer(a))).status, 200);
  });

  it("keeps run_stats.author on the earliest surviving trial, and lane and contributor counts exact", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const first = await registerToken(env, "first-author");
    const second = await registerToken(env, "second-author");
    await reqJson(env, "POST", "/api/nodes", trial("O:shared:T1", { created_at: ts(1) }), bearer(first));
    await reqJson(env, "POST", "/api/nodes", trial("O:shared:T2", { created_at: ts(2) }), bearer(second));
    const runAuthor = () => sqlite.prepare("SELECT author, author_tier FROM run_stats WHERE run_id = 'shared'").get();
    assert.equal(runAuthor().author, "first-author");
    await reqJson(env, "POST", "/api/admin/handles/first-author/purge", undefined, ADMIN);
    assert.deepEqual({ ...runAuthor() }, { author: "second-author", author_tier: "provisional" });
    await reqJson(env, "POST", "/api/admin/handles/second-author/promote", undefined, ADMIN);
    assert.equal(runAuthor().author_tier, "contributor");

    // The posterior-frontier lanes have a row before their first run (migration 0007): skip the empty ones.
    const lanes = () => sqlite.prepare("SELECT lane, trials, kept, archived, stan, runs FROM lane_stats WHERE runs > 0 ORDER BY lane").all().map((r) => ({ ...r }));
    const recount = () =>
      sqlite
        .prepare(
          `SELECT lane, SUM(trials) AS trials, SUM(kept) AS kept, SUM(archived) AS archived, SUM(stan) AS stan, COUNT(*) AS runs
           FROM run_stats GROUP BY lane ORDER BY lane`
        )
        .all()
        .map((r) => ({ ...r }));
    assert.deepEqual(lanes(), recount());
    assert.equal((await reqJson(env, "GET", "/api/overview")).json.totals.contributors, 1);
  });

  it("bounds D1 reads: capped filtered counts, and windowed unindexed filters, q= and search, all labelled", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, Array.from({ length: 2600 }, (_, i) => ({
      id: `O:r${i % 40}:T${i}`, decision: "discard_tier0", hypothesis: i < 100 ? "ancient zigzag" : "plain", created_at: ts(i),
    })));
    // decision has no index: it applies inside the newest 2,000 trials and says so.
    const counted = (await reqJson(env, "GET", "/api/nodes?decision=discard_tier0")).json;
    assert.deepEqual(
      { count: counted.count, window: counted.filter_window, truncated: counted.window_truncated, next: counted.next_offset },
      { count: 2000, window: 2000, truncated: true, next: 50 }
    );
    // Zero-match and sparse filters read only the window, never the whole table.
    const none = (await reqJson(env, "GET", "/api/nodes?decision=never_used")).json;
    assert.deepEqual({ count: none.count, n: none.nodes.length, window: none.filter_window, truncated: none.window_truncated }, { count: 0, n: 0, window: 2000, truncated: true });
    const sparse = (await reqJson(env, "GET", "/api/nodes?lane=O&state=verified")).json;
    assert.deepEqual({ count: sparse.count, window: sparse.filter_window }, { count: 0, window: 2000 });
    // model is indexed: counted through its index, capped at 1,000.
    const byModel = (await reqJson(env, "GET", "/api/nodes?model=model-x")).json;
    assert.deepEqual({ count: byModel.count, capped: byModel.count_capped, window: byModel.filter_window }, { count: 1000, capped: true, window: undefined });
    const exact = (await reqJson(env, "GET", "/api/nodes?lane=O")).json;
    assert.deepEqual({ count: exact.count, capped: exact.count_capped }, { count: 2600, capped: false });
    // The 100 oldest trials are outside the 2,000-trial window, so q= and search do not see them.
    const q = (await reqJson(env, "GET", "/api/nodes?q=zigzag")).json;
    assert.deepEqual({ count: q.count, window: q.search_window, truncated: q.window_truncated }, { count: 0, window: 2000, truncated: true });
    const search = (await reqJson(env, "GET", "/api/search?q=zigzag")).json;
    assert.deepEqual({ count: search.count, window: search.search_window, truncated: search.window_truncated }, { count: 0, window: 2000, truncated: true });
    assert.equal((await reqJson(env, "GET", "/api/search?q=plain&kind=node")).json.count, 20);
  });

  it("rejects unsafe identifiers on write", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const token = await registerToken(env, "safe-ids");
    // Real run ids use underscores (glm53_a1_dual_1h); the rule must not shut them out.
    const ok = await reqJson(env, "POST", "/api/nodes", { ...trial("O:glm53_a1_dual_1h:T0001"), run_id: "glm53_a1_dual_1h" }, bearer(token));
    assert.equal(ok.status, 201, JSON.stringify(ok.body));
    const bad = [
      { id: "O:r:T1;rm -rf ~" },
      { id: "../../etc/passwd" },
      { run_id: "run$(whoami)" },
      { trial_id: "T 1" },
      { lane: "O-x" },
      { lane: "LONGLANE9" },
      { parent_ids: [{ id: "O:r:`id`", relation: "combines" }] },
    ];
    for (const extra of bad) {
      const res = await reqJson(env, "POST", "/api/nodes", { ...trial("O:r:T1"), ...extra }, bearer(token));
      assert.equal(res.status, 400, JSON.stringify(extra));
      assert.equal(res.json.error, "invalid_identifier");
    }
    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:r_1.x-y:T0001"), bearer(token))).status, 201);
    assert.equal((await reqJson(env, "POST", "/api/claims", { task_id: "t/../x", lane: "O", agent: "a" }, bearer(token))).status, 400);
    assert.equal((await reqJson(env, "POST", "/api/claims", { task_id: "t", lane: "A 1", agent: "a" }, bearer(token))).status, 400);
    assert.equal((await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "t", node_ids: ["a b"] }, bearer(token))).status, 400);
    assert.equal((await reqJson(env, "POST", "/api/notes", { kind: "insight", title: "t", lane: "A_1" }, bearer(token))).status, 400);
    assert.equal((await register(env, "bad:handle")).status, 400);
    assert.equal((await register(env, "bad/handle")).status, 400);
  });
});

// ---------------------------------------------------------------------------
// Review round 2.
// ---------------------------------------------------------------------------

/** Runs `hook` once, right after the first statement whose SQL matches `pattern` has executed. */
function injectAfter(env, pattern, hook) {
  const db = env.DB;
  let fired = false;
  const fire = async (q) => {
    if (!fired && pattern.test(q)) {
      fired = true;
      await hook();
    }
  };
  const wrap = (q, stmt) => ({
    q,
    bind: (...v) => wrap(q, stmt.bind(...v)),
    first: async (c) => { const r = await stmt.first(c); await fire(q); return r; },
    all: async () => { const r = await stmt.all(); await fire(q); return r; },
    run: async () => { const r = await stmt.run(); await fire(q); return r; },
    execSync: () => stmt.execSync(),
  });
  env.DB = {
    prepare: (q) => wrap(q, db.prepare(q)),
    async batch(stmts) {
      const r = await db.batch(stmts);
      for (const st of stmts) await fire(st.q);
      return r;
    },
  };
}

/** Makes every statement whose SQL matches `pattern` throw, as a failed D1 write would. */
function failOn(env, pattern) {
  const db = env.DB;
  const wrap = (q, stmt) => {
    const boom = () => { throw new Error("D1_ERROR: simulated write failure"); };
    const bad = pattern.test(q);
    return {
      q,
      bind: (...v) => wrap(q, stmt.bind(...v)),
      first: bad ? async () => boom() : (c) => stmt.first(c),
      all: bad ? async () => boom() : () => stmt.all(),
      run: bad ? async () => boom() : () => stmt.run(),
      execSync: bad ? boom : () => stmt.execSync(),
    };
  };
  env.DB = { prepare: (q) => wrap(q, db.prepare(q)), batch: (stmts) => db.batch(stmts) };
}

describe("review round 2", () => {
  it("1a: the lock is in the write: an identical-looking re-post cannot overwrite a row changed or leased since the read", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const author = await registerToken(env, "race-author");
    const t = trial("O:race:T1", { soft_min_eff: 0.002, source: "print(1)\n" });
    assert.equal((await reqJson(env, "POST", "/api/nodes", t, bearer(author))).status, 201);
    // Between the re-post's read and its write, the score changes and a verifier leases the trial.
    injectAfter(env, /^SELECT \* FROM nodes WHERE id = \?$/, async () => {
      sqlite.prepare("UPDATE nodes SET soft_min_eff = 0.003 WHERE id = 'O:race:T1'").run();
      sqlite
        .prepare("UPDATE verify_queue SET status = 'leased', leased_by = 'v', lease_token_hash = 'h', lease_expires_at = ? WHERE node_id = 'O:race:T1'")
        .run(new Date(Date.now() + 3_600_000).toISOString());
    });
    const res = await reqJson(env, "POST", "/api/nodes", t, bearer(author));
    assert.equal(res.status, 409);
    assert.equal(res.json.error, "trial_locked");
    assert.equal(sqlite.prepare("SELECT soft_min_eff FROM nodes WHERE id = 'O:race:T1'").get().soft_min_eff, 0.003);
  });

  it("1b: a lease result and the reviewed state commit together, with no unlocked moment in between", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    env.FLYWHEEL_INVITE_CODE = "inv";
    const author = (await register(env, "r2-author", { invite_code: "inv" }, "192.0.2.101")).json.token;
    const verifier = (await register(env, "r2-verifier", { invite_code: "inv" }, "192.0.2.102")).json.token;
    const t = trial("O:gap:T1", { soft_min_eff: 0.002, source: "print(2)\n" });
    await reqJson(env, "POST", "/api/nodes", t, bearer(author));
    const lease = (await reqJson(env, "POST", "/api/verify/claim", {}, bearer(verifier))).json.lease;
    let repost = null;
    // The author re-posts a new score the moment the queue entry is marked done.
    injectAfter(env, /UPDATE verify_queue SET status = 'done'/, async () => {
      repost = await reqJson(env, "POST", "/api/nodes", { ...t, soft_min_eff: 0.9 }, bearer(author));
    });
    const result = await reqJson(env, "POST", `/api/verify/${encodeURIComponent("O:gap:T1")}/result`, { lease_token: lease.lease_token, passed: true, ...PASS_VERDICT }, bearer(verifier));
    assert.equal(result.status, 200);
    assert.equal(repost.status, 409);
    const row = sqlite.prepare("SELECT state, soft_min_eff FROM nodes WHERE id = 'O:gap:T1'").get();
    assert.deepEqual({ ...row }, { state: "replicated", soft_min_eff: 0.002 });
  });

  it("2: a trial and its source body are written together; a failed body write publishes nothing", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const author = await registerToken(env, "atomic-author");
    failOn(env, /INTO sources/);
    const res = await reqJson(env, "POST", "/api/nodes", trial("O:atomic:T1", { source: "print(3)\n" }), bearer(author));
    assert.equal(res.status, 500);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM nodes WHERE id = 'O:atomic:T1'").get().c, 0);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS c FROM sources").get().c, 0);
  });

  it("3: a trial's lane never changes for non-maintainers; a maintainer's change moves the queue entry", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const author = await registerToken(env, "lane-author");
    const t = trial("O:lane:T1", { soft_min_eff: 0.002, source: "print(4)\n" });
    assert.equal((await reqJson(env, "POST", "/api/nodes", t, bearer(author))).json.verify_queued, true);
    const moved = await reqJson(env, "POST", "/api/nodes", { ...t, lane: "C1" }, bearer(author));
    assert.equal(moved.status, 409);
    assert.equal(moved.json.error, "lane_immutable");
    assert.equal((await reqJson(env, "POST", "/api/nodes", { ...t, lane: "C1" }, ADMIN)).status, 200);
    assert.equal(sqlite.prepare("SELECT lane FROM verify_queue WHERE node_id = 'O:lane:T1'").get().lane, "C1");
    assert.equal(sqlite.prepare("SELECT lane FROM nodes WHERE id = 'O:lane:T1'").get().lane, "C1");
  });

  it("5: run_stats takes the author of the earliest surviving trial, even when it has none", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const author = await registerToken(env, "late-author");
    await reqJson(env, "POST", "/api/nodes", trial("O:mixed:T1", { created_at: ts(1) }), ADMIN); // no author
    await reqJson(env, "POST", "/api/nodes", trial("O:mixed:T2", { created_at: ts(2) }), bearer(author));
    const row = sqlite.prepare("SELECT author, author_tier FROM run_stats WHERE run_id = 'mixed'").get();
    assert.deepEqual({ ...row }, { author: null, author_tier: null });
    await reqJson(env, "DELETE", `/api/admin/nodes/${encodeURIComponent("O:mixed:T1")}`, undefined, ADMIN);
    assert.equal(sqlite.prepare("SELECT author FROM run_stats WHERE run_id = 'mixed'").get().author, "late-author");
  });

  it("6: the overview's Stan pick is the lane's exact best pass share, not a window's", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, Array.from({ length: 250 }, (_, i) => ({
      id: `O:stan:T${i}`, decision: "keep", soft_min_eff: 0.001, real_stan_total: 5, real_stan_passed: i === 0 ? 5 : 1, created_at: ts(i),
    })));
    const stan = (await reqJson(env, "GET", "/api/overview")).json.lanes[0].stan;
    assert.deepEqual({ id: stan.id, passed: stan.real_stan_passed }, { id: "O:stan:T0", passed: 5 });
  });

  it("7: identifiers need at least one letter or digit", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const token = await registerToken(env, "dots");
    for (const bad of [".", "..", "-", "_:", "...."]) {
      for (const field of ["id", "run_id", "trial_id"]) {
        const res = await reqJson(env, "POST", "/api/nodes", { ...trial("O:ok:T1"), [field]: bad }, bearer(token));
        assert.equal(res.status, 400, `${field}=${bad}`);
        assert.equal(res.json.error, "invalid_identifier");
      }
    }
    assert.equal((await reqJson(env, "POST", "/api/nodes", { ...trial("O:ok:T1"), run_id: "ok_run.1" }, bearer(token))).status, 201);
  });
});

describe("review round 3", () => {
  /** Records every statement (SQL and bound values) a request runs. */
  function recordQueries(env) {
    const db = env.DB;
    const seen = [];
    const wrap = (q, stmt, values = []) => ({
      q,
      values,
      bind: (...v) => wrap(q, stmt.bind(...v), v),
      first: (c) => (seen.push([q, values]), stmt.first(c)),
      all: () => (seen.push([q, values]), stmt.all()),
      run: () => (seen.push([q, values]), stmt.run()),
      execSync: () => stmt.execSync(),
    });
    env.DB = {
      prepare: (q) => wrap(q, db.prepare(q)),
      batch: (stmts) => {
        for (const st of stmts) seen.push([st.q, st.values]);
        return db.batch(stmts);
      },
    };
    return seen;
  }

  it("1: lane and model pages read their index in page order, never sorting a timestamp tie", async () => {
    const { env, sqlite } = makeEnv();
    const plainDb = env.DB;
    // 6,000 trials sharing one timestamp, as the reviewer reproduced.
    seedTrials(sqlite, Array.from({ length: 6000 }, (_, i) => ({ id: `O:tie:T${String(i).padStart(4, "0")}`, agent_model: "tie-model", created_at: ts(1) })));
    for (const path of ["/api/nodes?lane=O&limit=50", "/api/nodes?model=tie-model&limit=50", "/api/nodes?lane=O&state=verified", "/api/nodes?model=tie-model&decision=keep"]) {
      const seen = recordQueries(env);
      const res = await reqJson(env, "GET", path);
      assert.equal(res.status, 200, path);
      for (const [q, values] of seen.filter(([q]) => /FROM nodes INDEXED BY/.test(q))) {
        const plan = sqlite.prepare(`EXPLAIN QUERY PLAN ${q}`).all(...values).map((r) => r.detail).join(" | ");
        assert.ok(!/TEMP B-TREE/.test(plan), `${path}: ${plan}`);
      }
      env.DB = plainDb;
    }
    assert.deepEqual((await reqJson(env, "GET", "/api/nodes?lane=O&limit=2")).json.nodes.map((n) => n.id), ["O:tie:T5999", "O:tie:T5998"]);
  });

  it("the frontier pick reads one index row, even for a lane with no step and a long timestamp tie", async () => {
    const { env, sqlite } = makeEnv();
    const plainDb = env.DB;
    seedTrials(sqlite, [
      ...Array.from({ length: 3000 }, (_, i) => ({ id: `C1:tie:T${i}`, decision: "discard_tier1", soft_min_eff: 0.002, created_at: ts(1) })),
      ...Array.from({ length: 3000 }, (_, i) => ({ id: `O:tie:T${i}`, decision: "keep", soft_min_eff: 0.002, created_at: ts(1) })),
    ], { gate: true });
    for (const path of ["/api/frontier", "/api/overview", "/api/dag"]) {
      const seen = recordQueries(env);
      assert.equal((await reqJson(env, "GET", path)).status, 200, path);
      const picks = seen.filter(([q]) => /INDEXED BY idx_nodes_steps WHERE lane = \? AND frontier_step = 1\s+ORDER BY created_at DESC/.test(q));
      assert.ok(picks.length > 0, path);
      for (const [q, values] of picks) {
        const plan = sqlite.prepare(`EXPLAIN QUERY PLAN ${q}`).all(...values).map((r) => r.detail).join(" | ");
        assert.ok(!/TEMP B-TREE/.test(plan), `${path}: ${plan}`);
      }
      env.DB = plainDb;
    }
    const frontier = (await reqJson(env, "GET", "/api/frontier")).json.frontier;
    // C1 has only discards (no verdict). In O every verified score ties, so only the first trial (lowest id as text) is a step.
    assert.deepEqual([frontier.C1, frontier.O.id], [undefined, "O:tie:T0"]);
  });

  it("2: the filter window takes the newest trials in the page's own order when a tie crosses the cutoff", async () => {
    const { env, sqlite } = makeEnv();
    // 2,100 trials in one timestamp tie, inserted in descending id order so row order and id order differ.
    const rows = Array.from({ length: 2100 }, (_, i) => ({
      id: `C3:tie:T${String(2099 - i).padStart(4, "0")}`, agent_model: "m", created_at: ts(1),
      state: i === 0 || i === 2099 ? "disputed" : "unverified",
    }));
    seedTrials(sqlite, rows);
    // In created_at DESC, id DESC order the window holds T2099..T0100: T2099 is in, T0000 is out.
    for (const path of ["/api/nodes?lane=C3&state=disputed", "/api/nodes?model=m&state=disputed"]) {
      const res = (await reqJson(env, "GET", path)).json;
      assert.deepEqual({ ids: res.nodes.map((n) => n.id), count: res.count, truncated: res.window_truncated }, { ids: ["C3:tie:T2099"], count: 1, truncated: true }, path);
    }
  });

  it("3: a maintainer's re-post sets the queue entry's lane from the stored trial, even after a concurrent move", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const t = trial("O:move:T1", { soft_min_eff: 0.002, source: "print(5)\n" });
    assert.equal((await reqJson(env, "POST", "/api/nodes", t, ADMIN)).json.verify_queued, true);
    // Maintainer 1 re-posts it in O; between its read and its write, maintainer 2 moves it to C1.
    injectAfter(env, /^SELECT \* FROM nodes WHERE id = \?$/, async () => {
      assert.equal((await reqJson(env, "POST", "/api/nodes", { ...t, lane: "C1" }, ADMIN)).status, 200);
    });
    assert.equal((await reqJson(env, "POST", "/api/nodes", t, ADMIN)).status, 200);
    const node = sqlite.prepare("SELECT lane FROM nodes WHERE id = 'O:move:T1'").get().lane;
    const queued = sqlite.prepare("SELECT lane FROM verify_queue WHERE node_id = 'O:move:T1'").get().lane;
    assert.equal(queued, node);
  });
});

it("exports nothing that stops the Worker from starting", async () => {
  // workerd refuses a module whose named export is a bare number, string or boolean.
  const mod = await import("../src/index.ts");
  for (const [name, value] of Object.entries(mod)) {
    assert.ok(typeof value === "function" || (typeof value === "object" && value !== null), `export ${name} is a ${typeof value}`);
  }
});

// ---------------------------------------------------------------------------
// v2: verifier-owned frontier on the posterior lanes (migration 0007).
// ---------------------------------------------------------------------------

describe("v2 flywheel: verifier-owned frontier (migration 0007)", () => {
  /** The cutoff as the Worker (STEP_FACTOR) and the BACKFILL block write it. */
  const FACTOR = 1.199999999999;
  const ALGO = new Set(REAL_GATE.algoLanes);
  const MODELS = [...REAL_GATE.requiredModels];
  const byPosition = (a, b) =>
    a.lane < b.lane ? -1 : a.lane > b.lane ? 1 : a.created_at < b.created_at ? -1 : a.created_at > b.created_at ? 1 : a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  const ROW = "id, lane, created_at, verified_speedup, verified_ci_low, yardstick, verified, state, real_gate, real_stan_passed, real_stan_total, sbc_passed, invariance_passed, eval_digest, panel_version, real_models_passed";
  /** The step rule, independent of the Worker and the migration (sqlStepEligible). */
  const stepEligible = (r) =>
    ALGO.has(r.lane) && r.yardstick === Y && !["retracted", "disputed"].includes(r.state) && (r.verified === 1 || r.state === "replicated")
    && r.verified_speedup !== null && r.verified_speedup > 0
    && r.verified_ci_low !== null && r.verified_ci_low > 1.0
    && r.real_gate === REAL_GATE.id && r.real_stan_total === REAL_GATE.required && r.real_stan_passed === REAL_GATE.required
    && r.eval_digest !== null && r.panel_version !== null && r.real_models_passed === JSON.stringify([...MODELS].sort())
    && r.sbc_passed === 1 && (r.lane !== "C2" || r.invariance_passed === 1);
  /** From scratch over every trial: walk each lane from a bar of 1.0 (Stan NUTS). */
  function expected(sqlite) {
    const rows = sqlite.prepare(`SELECT ${ROW} FROM nodes`).all().sort(byPosition);
    const bar = new Map();
    const flags = {};
    for (const r of rows) {
      const step = stepEligible(r) && r.verified_speedup >= (bar.get(r.lane) ?? 1.0) * FACTOR;
      if (step) bar.set(r.lane, r.verified_speedup);
      flags[r.id] = [r.yardstick !== null ? 1 : 0, step ? 1 : 0];
    }
    return flags;
  }
  const stored = (sqlite) =>
    Object.fromEntries(
      sqlite.prepare("SELECT id, yardstick IS NOT NULL AS standard, frontier_step FROM nodes").all().map((r) => [r.id, [r.standard, r.frontier_step]])
    );
  const steps = (sqlite, lane = "O") =>
    sqlite.prepare("SELECT id FROM nodes WHERE lane = ? AND frontier_step = 1 ORDER BY created_at, id").all(lane).map((r) => r.id);
  const releaseYardstick = (lane) => (ALGO.has(lane) ? Y : null);

  /** Stored flags equal the walk, the lane counters equal a recount, and no lane is left dirty. */
  function assertConsistent(sqlite, label) {
    assert.deepEqual(stored(sqlite), expected(sqlite), label);
    const rows = sqlite.prepare(`SELECT ${ROW}, frontier_step FROM nodes`).all();
    const counters = sqlite.prepare("SELECT lane, yardstick, standard, steps FROM lane_stats WHERE trials > 0 ORDER BY lane").all().map((r) => ({ ...r }));
    const counted = [...new Set(rows.map((r) => r.lane))].sort().map((lane) => {
      const y = releaseYardstick(lane);
      const mine = rows.filter((r) => r.lane === lane);
      return { lane, yardstick: y, standard: mine.filter((r) => y !== null && r.yardstick === y).length, steps: mine.filter((r) => r.frontier_step === 1).length };
    });
    assert.deepEqual(counters, counted, `${label}: lane_stats yardstick and counters`);
    for (const r of sqlite.prepare("SELECT lane, yardstick FROM lane_stats").all()) assert.equal(r.yardstick, releaseYardstick(r.lane), `${label}: release yardstick of ${r.lane}`);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS n FROM lane_stats WHERE steps_dirty = 1").get().n, 0, `${label}: dirty lanes`);
  }
  /** The stored flags are what a fresh BACKFILL computes, and the counters too. */
  function assertBackfillAgrees(sqlite, label) {
    const flags = () => sqlite.prepare("SELECT id, frontier_step FROM nodes ORDER BY id").all().map((r) => ({ ...r }));
    const counters = () => sqlite.prepare("SELECT lane, yardstick, standard, steps FROM lane_stats ORDER BY lane").all().map((r) => ({ ...r }));
    const [f, c] = [flags(), counters()];
    sqlite.exec(BACKFILL_SQL);
    assert.deepEqual(flags(), f, `${label}: flags after a fresh backfill`);
    assert.deepEqual(counters(), c, `${label}: counters after a fresh backfill`);
  }

  /** An author posts trials with source; two contributors verify them; a maintainer seeds. */
  async function setup() {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const mint = async (handle) =>
      (await reqJson(env, "POST", "/api/admin/keys", { handle, role: "contributor", hourly_limit: 10000 }, ADMIN)).json.token;
    const author = await mint("v2-author");
    const v1 = await mint("v2-verifier-1");
    const v2 = await mint("v2-verifier-2");
    const post = (id, extra = {}, who = bearer(author)) =>
      reqJson(env, "POST", "/api/nodes", trial(id, { source: `# ${id}\n`, ...extra }), who);
    const seed = (id, extra = {}) => reqJson(env, "POST", "/api/nodes", verifiedTrial(id, extra), ADMIN);
    const node = async (id) => (await reqJson(env, "GET", `/api/nodes/${encodeURIComponent(id)}`)).json.node;
    const frontier = async (lane = "O") => (await reqJson(env, "GET", `/api/frontier?lane=${lane}`)).json.frontier[lane]?.id ?? null;
    const lease = async (token, nodeId) => {
      const res = await reqJson(env, "POST", "/api/verify/claim", nodeId ? { node_id: nodeId } : {}, bearer(token));
      assert.equal(res.status, 200, JSON.stringify(res.json));
      return res.json.lease;
    };
    const result = (token, nodeId, body) => reqJson(env, "POST", `/api/verify/${encodeURIComponent(nodeId)}/result`, body, bearer(token));
    return { env, sqlite, author, v1, v2, post, seed, node, frontier, lease, result };
  }

  it("names the release of autoresearch/real_gate.json, and the release migration (0009) inlines its gate, yardstick, models and lanes", () => {
    const gate = JSON.parse(fs.readFileSync(path.resolve(__dirname, "../../autoresearch/real_gate.json"), "utf8"));
    assert.equal(REAL_GATE.id, "v2-real-sbc-v3");
    assert.equal(REAL_GATE.id, gate.id);
    assert.deepEqual([...REAL_GATE.requiredModels], gate.required);
    assert.equal(REAL_GATE.required, gate.required.length);
    assert.equal(REAL_GATE.yardstick, gate.yardstick);
    assert.deepEqual([...REAL_GATE.algoLanes], gate.algo_lanes);
    assert.deepEqual([...REAL_GATE.allLanes], gate.lanes);
    assert.deepEqual([gate.sbc_required, gate.c2_invariance_required], [true, true]);
    const n = REAL_GATE.required;
    const lanes = REAL_GATE.algoLanes.map((l) => `'${l}'`).join(", ");
    for (const t of ["p.", ""]) {
      const text = t ? BACKFILL_SQL : fs.readFileSync(path.join(MIGRATIONS_DIR, "0009_release_v2_real_sbc_v3.sql"), "utf8");
      for (const term of [
        `${t}lane IN (${lanes})`, `${t}yardstick = '${Y}'`, `${t}real_gate = '${REAL_GATE.id}' AND ${t}real_stan_total = ${n} AND ${t}real_stan_passed = ${n}`,
        `${t}verified_ci_low IS NOT NULL AND ${t}verified_ci_low > 1.0`,
        `${t}sbc_passed = 1 AND (${t}lane <> 'C2' OR ${t}invariance_passed = 1)`, `(${t}verified = 1 OR ${t}state = 'replicated')`,
        `${t}real_models_passed = '${JSON.stringify([...REAL_GATE.requiredModels].sort())}'`,
      ]) assert.ok(text.includes(term), term);
    }
    assert.ok(BACKFILL_SQL.includes(`p.verified_speedup >= w.bar * ${FACTOR}`));
    assert.ok(BACKFILL_SQL.includes("SELECT lane, '', '', 1.0 FROM lane_stats"));
  });

  it("requires verified_ci_low > 1.0 for a frontier step while allowing passing non-promoting verdicts", async () => {
    const { env, sqlite, v1, post, node, frontier, lease, result } = await setup();
    await post("O:ci:T1", { claimed_speedup: 1.5 });
    let l = await lease(v1);
    const r1 = await result(v1, l.node_id, { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, verified_ci_low: 0.98 });
    assert.equal(r1.status, 200);
    assert.equal((await node("O:ci:T1")).frontier_step, false);
    assert.equal(await frontier("O"), null);

    await post("O:ci:T2", { claimed_speedup: 1.5 });
    l = await lease(v1);
    const r2 = await result(v1, l.node_id, { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, verified_ci_low: 1.05 });
    assert.equal(r2.status, 200);
    assert.equal((await node("O:ci:T2")).frontier_step, true);
    assert.equal(await frontier("O"), "O:ci:T2");
    assertConsistent(sqlite, "after verified_ci_low boundary check");
  });

  it("a lane's first trial, with no claimed speed-up, is leasable at once; an independent pass (replicated) makes it the first step", async () => {
    const { env, sqlite, author, v1, post, node, frontier, lease, result } = await setup();
    // The release seeded every posterior lane's yardstick before any trial: no NULL-yardstick deadlock.
    assert.deepEqual(sqlite.prepare("SELECT lane, yardstick FROM lane_stats ORDER BY lane").all().map((r) => [r.lane, r.yardstick]),
      [["C1", Y], ["C2", Y], ["C3", Y], ["O", Y]]);
    const posted = await post("O:first:T1", { claimed_speedup: null, decision: "keep_baseline" });
    assert.equal(posted.status, 201);
    assert.deepEqual([posted.json.verify_queued, posted.json.node.claimed_speedup, posted.json.node.verified_speedup, posted.json.node.score_status, posted.json.node.frontier_step],
      [true, null, null, "pending", false]);
    // The author never leases their own trial.
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", {}, bearer(author))).json.error, "queue_empty");
    const l = await lease(v1);
    const sha = sqlite.prepare("SELECT source_sha FROM nodes WHERE id = 'O:first:T1'").get().source_sha;
    assert.deepEqual([l.node_id, l.source_sha256, l.yardstick, l.real_gate, l.required_models, l.invariance_required],
      ["O:first:T1", sha, Y, REAL_GATE.id, MODELS, false]);
    const ok = await result(v1, "O:first:T1", { lease_token: l.lease_token, passed: true, source_sha256: sha, ...PASS_VERDICT, verified_speedup: 1.25,
      metrics: { functionals: 52, worst_z: 0.08 } });
    assert.equal(ok.status, 200, JSON.stringify(ok.json));
    const n = ok.json.node;
    assert.deepEqual([n.state, n.verified, n.verified_speedup, n.score_status, n.frontier_step, n.real_gate_by, n.real_models_passed, n.sbc_passed, n.eval_digest, n.panel_version],
      ["replicated", 0, 1.25, "passed", true, "v2-verifier-1", [...MODELS].sort(), 1, GATE_PASS.eval_digest, GATE_PASS.panel_version]);
    assert.equal(await frontier(), "O:first:T1");
    const f = (await reqJson(env, "GET", "/api/frontier")).json;
    assert.deepEqual([f.count, f.real_gate, f.yardstick, f.score], [1, REAL_GATE.id, Y, "verified_speedup"]);
    assert.equal((await node("O:first:T1")).verified_speedup, 1.25);
    assertConsistent(sqlite, "first step");
    assertBackfillAgrees(sqlite, "first step");
  });

  it("authors cannot write the verdict: every verifier-owned field is refused, and only v2 lanes take new trials", async () => {
    const { env, sqlite, post } = await setup();
    const spoofs = {
      verified_speedup: 9, eval_digest: "x", panel_version: "p", sbc_passed: true, invariance_passed: true,
      real_gate: REAL_GATE.id, real_gate_by: "v2-verifier-1", real_stan_passed: REAL_GATE.required, real_stan_total: REAL_GATE.required, real_models_passed: MODELS, real_ess_per_cost: 1,
    };
    for (const [field, value] of Object.entries(spoofs)) {
      const res = await post("O:spoof:T1", { [field]: value });
      assert.deepEqual([res.status, res.json.error, res.json.fields], [403, "verifier_owned_fields", [field]], field);
    }
    const all = await post("O:spoof:T1", { ...spoofs });
    assert.deepEqual([all.status, all.json.fields.length], [403, Object.keys(spoofs).length]);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS n FROM nodes").get().n, 0);
    // Nulls are no claim: a client that sends the keys empty may post.
    const nulls = await post("O:spoof:T1", { verified_speedup: null, real_gate: null, sbc_passed: null });
    assert.equal(nulls.status, 201);
    assert.deepEqual([nulls.json.node.verified_speedup, nulls.json.node.real_gate, nulls.json.node.sbc_passed, nulls.json.node.frontier_step], [null, null, null, false]);
    // claimed_speedup: a number above 0, or null or left out.
    for (const bad of [0, -1, "1.2", true]) {
      assert.deepEqual([(await post("O:spoof:T2", { claimed_speedup: bad })).json.error], ["invalid_claimed_speedup"], JSON.stringify(bad));
    }
    // Retired lanes and unknown lanes take no new trial from contributors; a maintainer may still seed history.
    for (const lane of REAL_GATE.retiredLanes) {
      const res = await post(`${lane}:x:T1`);
      assert.deepEqual([res.status, res.json.error], [400, "lane_retired"], lane);
    }
    assert.deepEqual([(await post("Z9:x:T1")).json.error], ["invalid_lane"]);
    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("A1:history:T1"), ADMIN)).status, 201);
    assert.equal((await post("S:engine:T1", { claimed_speedup: 3 })).status, 201);
  });

  it("the step walk starts from Stan NUTS: 1.19x is no step, 1.20x is, and each later step needs 1.20x the latest", async () => {
    const { env, sqlite, seed, frontier } = await setup();
    const at = (i) => ({ created_at: ts(i) });
    assert.equal((await seed("O:m:T1", { verified_speedup: 1.19, ...at(1) })).json.node.frontier_step, false);
    assert.equal(await frontier(), null);
    assert.equal((await seed("O:m:T2", { verified_speedup: 1.2, ...at(2) })).json.node.frontier_step, true);
    // 1.40 beats the bar (1.20) by under 20%: not a step, and the bar stays 1.20.
    assert.equal((await seed("O:m:T3", { verified_speedup: 1.4, ...at(3) })).json.node.frontier_step, false);
    // 1.44 is 1.2 times the bar, though under 20% above 1.40: a step.
    assert.equal((await seed("O:m:T4", { verified_speedup: 1.44, ...at(4) })).json.node.frontier_step, true);
    // Rounding does not hide a step exactly at the margin (2.72 * 1.2 > 3.264 in floats).
    await seed("O:r:T1", { verified_speedup: 2.72, ...at(10) });
    assert.equal((await seed("O:r:T2", { verified_speedup: 3.264, ...at(11) })).json.node.frontier_step, true);
    assert.deepEqual(steps(sqlite), ["O:m:T2", "O:m:T4", "O:r:T1", "O:r:T2"]);
    // claimed_speedup plays no part: a huge claim with a small verified score is no step.
    assert.equal((await seed("O:c:T1", { claimed_speedup: 100, verified_speedup: 3.5, ...at(12) })).json.node.frontier_step, false);
    assertConsistent(sqlite, "margin");
    sqlite.exec("UPDATE nodes SET frontier_step = 1 - frontier_step");
    sqlite.exec(BACKFILL_SQL);
    assertConsistent(sqlite, "margin after the backfill");
    const chart = (await reqJson(env, "GET", "/api/lanes/O/chart")).json;
    assert.deepEqual([chart.step_base, chart.step_margin, chart.posterior_frontier, chart.steps], [1, 1.2, true, 4]);
  });

  it("fresh-data SBC, invariance on C2, every required model and a review gate the frontier", async () => {
    const { env, sqlite, seed, frontier } = await setup();
    const admin = (id, body) => reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent(id)}/verify`, body, ADMIN);
    let i = 0;
    const no = async (id, extra, why) => {
      const res = await seed(id, { verified_speedup: 2, created_at: ts((i += 1)), ...extra });
      assert.equal(res.status, 201, `${why}: ${JSON.stringify(res.json)}`);
      assert.equal(res.json.node.frontier_step, false, why);
      assert.equal(res.json.node.score_status, "failed", why);
    };
    await no("O:g:T1", { sbc_passed: false }, "SBC failed");
    await no("O:g:T2", { sbc_passed: null }, "SBC not run");
    await no("O:g:T3", { real_stan_passed: 3, real_models_passed: MODELS.slice(0, 3) }, "3 of 5 models");
    await no("O:g:T4", { real_gate: "nuts-ref-v1", real_models_passed: MODELS.map((m) => `old-${m}`) }, "a stale gate id");
    await no("O:g:T5", { yardstick: "v1-judge" }, "another yardstick");
    await no("C2:g:T1", { invariance_passed: false }, "C2 failed invariance");
    await no("C2:g:T2", { invariance_passed: null }, "C2 without invariance");
    await no("S:g:T1", {}, "lane S is off the posterior frontier");
    await no("A1:g:T1", {}, "a retired lane");
    // A stored passing verdict that nobody reviewed (unverified) is not a step either.
    await no("O:g:T6", { verified: false }, "not reviewed");
    assert.deepEqual([await frontier("O"), await frontier("C2")], [null, null]);
    assert.equal((await reqJson(env, "GET", "/api/frontier?lane=S")).json.frontier.S, undefined);
    // Invariance is optional off C2.
    assert.equal((await seed("O:g:T7", { verified_speedup: 2, invariance_passed: null, created_at: ts(20) })).json.node.frontier_step, true);
    assert.equal((await seed("C2:g:T3", { verified_speedup: 2, created_at: ts(20) })).json.node.frontier_step, true);
    // A maintainer's verdict replaces the whole verdict: a partial body is not a passing one.
    const partial = (await admin("O:g:T1", { sbc_passed: true, verified_speedup: 2.5 })).json.node;
    assert.equal(partial.frontier_step, false);
    assert.equal(partial.real_gate, null);
    // A full passing verdict moves the frontier in the same batch (a score change, too).
    assert.equal((await admin("O:g:T1", { ...GATE_PASS, verified_speedup: 2.5 })).json.node.frontier_step, true);
    assert.deepEqual(steps(sqlite), ["O:g:T1"]); // earlier and faster than T7 (2.0 < 1.2 x 2.5): T7 is no longer a step
    assert.equal((await admin("O:g:T1", { ...GATE_PASS, verified_speedup: 1.1 })).json.node.frontier_step, false);
    assert.deepEqual(steps(sqlite), ["O:g:T7"]);
    // Disputed or retracted: off the frontier at once.
    await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("C2:g:T3")}/state`, { state: "disputed" }, ADMIN);
    assert.equal(await frontier("C2"), null);
    assertConsistent(sqlite, "gates");
    assertBackfillAgrees(sqlite, "gates");
  });

  it("a verify result is one consistent verdict: malformed fields, unknown models and a pass that misses a gate are refused", async () => {
    const { v1, post, node, lease, result } = await setup();
    await post("C2:g:T1");
    const l = await lease(v1, "C2:g:T1");
    for (const [bad, error, why] of [
      [{ real_stan_passed: 5, real_stan_total: 4 }, "invalid_real_gate", "passed > total"],
      [{ real_stan_passed: 2.5 }, "invalid_real_gate", "not an integer"],
      [{ real_stan_passed: 21, real_stan_total: 21, real_gate: "other", real_models_passed: [] }, "invalid_real_gate", "over the bound"],
      [{ real_gate: "nuts ref" }, "invalid_real_gate", "a gate id with a space"],
      [{ real_models_passed: ["blr", "blr", "gp_regr", "garch11"] }, "invalid_real_gate", "a duplicate model"],
      [{ real_models_passed: ["blr", "eight_schools_noncentered", "gp_regr", "radon"] }, "invalid_real_gate", "a model outside the gate"],
      [{ real_models_passed: MODELS.slice(0, 3) }, "invalid_real_gate", "fewer models than real_stan_passed"],
      [{ real_models_passed: "blr" }, "invalid_real_gate", "not a list"],
      [{ real_stan_total: REAL_GATE.required + 1 }, "invalid_real_gate", "a total other than the gate's"],
      [{ real_models_passed: undefined }, "invalid_real_gate", "gate fields not sent together"],
      [{ real_ess_per_cost: -1 }, "invalid_real_gate", "negative ess"],
      [{ verified_speedup: 0 }, "invalid_verdict", "a speed-up of 0"],
      [{ verified_speedup: "2" }, "invalid_verdict", "a string speed-up"],
      [{ sbc_passed: "yes" }, "invalid_verdict", "SBC not a boolean"],
      [{ eval_digest: "has space" }, "invalid_verdict", "a malformed digest"],
      [{ verified_speedup: null }, "inconsistent_verdict", "a pass without a speed-up"],
      [{ eval_digest: null }, "inconsistent_verdict", "a pass without a digest"],
      [{ panel_version: null }, "inconsistent_verdict", "a pass without a panel"],
      [{ sbc_passed: false }, "inconsistent_verdict", "a pass with SBC failed"],
      [{ invariance_passed: null }, "inconsistent_verdict", "a C2 pass without invariance"],
      [{ real_stan_passed: 3, real_models_passed: MODELS.slice(0, 3) }, "inconsistent_verdict", "a pass on 3 of 5 models"],
      [{ real_gate: null, real_stan_passed: null, real_stan_total: null, real_models_passed: null }, "inconsistent_verdict", "a pass without the gate"],
    ]) {
      const res = await result(v1, "C2:g:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, ...bad });
      assert.deepEqual([res.status, res.json.error], [400, error], why);
    }
    assert.deepEqual([(await node("C2:g:T1")).state, (await node("C2:g:T1")).real_gate_by], ["unverified", null]);
    // A failing result may carry a partial verdict: stored as measured, and never a step.
    const fail = await result(v1, "C2:g:T1", { lease_token: l.lease_token, passed: false, ...PASS_VERDICT, verified_speedup: 3, invariance_passed: false });
    assert.equal(fail.status, 200, JSON.stringify(fail.json));
    assert.deepEqual([fail.json.node.state, fail.json.node.verified_speedup, fail.json.node.invariance_passed, fail.json.node.score_status, fail.json.node.frontier_step],
      ["disputed", 3, 0, "failed", false]);
  });

  it("the metrics of a result stay compact; the full per-functional report stays outside", async () => {
    const { v1, post, lease, result } = await setup();
    await post("O:big:T1");
    const l = await lease(v1, "O:big:T1");
    const big = { functionals: Array.from({ length: 400 }, (_, k) => ({ name: `theta.${k}`, z: 0.01 })) };
    const res = await result(v1, "O:big:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, metrics: big });
    assert.deepEqual([res.status, res.json.error, res.json.max_bytes], [413, "payload_too_large", 8192]);
  });

  it("a verdict is bound to the leased source, lane and yardstick", async () => {
    const { env, sqlite, v1, post, node, frontier, lease, result } = await setup();
    await post("O:bind:T1");
    const l = await lease(v1, "O:bind:T1");
    // The source the verifier names must be the trial's.
    const wrong = await result(v1, "O:bind:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, source_sha256: "0".repeat(64) });
    assert.deepEqual([wrong.status, wrong.json.error], [409, "subject_changed"]);
    // Another writer changes the yardstick under the lease (the Worker itself refuses that change): refused.
    sqlite.prepare("UPDATE nodes SET yardstick = 'v1-judge' WHERE id = 'O:bind:T1'").run();
    const moved = await result(v1, "O:bind:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    assert.deepEqual([moved.status, moved.json.error], [409, "subject_changed"]);
    sqlite.prepare("UPDATE nodes SET yardstick = ? WHERE id = 'O:bind:T1'").run(Y);
    // A maintainer's new source ends the lease: the old token cannot score the new source.
    await reqJson(env, "POST", "/api/nodes", trial("O:bind:T1", { source: "# replaced\n", author: "v2-author" }), ADMIN);
    const stale = await result(v1, "O:bind:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    assert.deepEqual([stale.status, stale.json.error], [409, "not_leased"]);
    assert.deepEqual([(await node("O:bind:T1")).state, await frontier()], ["unverified", null]);
    // Leased again, on the new source, the verdict lands.
    const l2 = await lease(v1, "O:bind:T1");
    assert.equal(l2.source_sha256, sqlite.prepare("SELECT source_sha FROM nodes WHERE id = 'O:bind:T1'").get().source_sha);
    assert.equal((await result(v1, "O:bind:T1", { lease_token: l2.lease_token, passed: true, ...PASS_VERDICT })).status, 200);
    assert.equal(await frontier(), "O:bind:T1");
    assertConsistent(sqlite, "bound verdict");
  });

  it("source replacement, a lane change, invalidation, deletion, retraction and a verifier purge clear the verdict and settle the frontier", async () => {
    const { env, sqlite, author, v1, v2, post, node, frontier, lease, result } = await setup();
    const pass = async (token, id, speedup) => {
      const l = await lease(token, id);
      const res = await result(token, id, { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, verified_speedup: speedup });
      assert.equal(res.status, 200, JSON.stringify(res.json));
    };
    const verdictOf = async (id) => {
      const n = await node(id);
      return [n.verified_speedup, n.eval_digest, n.panel_version, n.sbc_passed, n.invariance_passed, n.real_gate, n.real_models_passed, n.real_gate_by];
    };
    const CLEARED = [null, null, null, null, null, null, null, null];
    for (const [k, id] of ["O:c:T1", "O:c:T2", "O:c:T3", "O:c:T4"].entries()) await post(id, { claimed_speedup: 1.5 + k });
    await pass(v1, "O:c:T1", 1.5);
    await pass(v1, "O:c:T2", 2);
    await pass(v2, "O:c:T3", 3);
    await pass(v2, "O:c:T4", 4);
    assert.deepEqual(steps(sqlite), ["O:c:T1", "O:c:T2", "O:c:T3", "O:c:T4"]);
    assertConsistent(sqlite, "four steps");

    // Invalidation: a needs-replication flag clears the verdict and requeues the trial.
    await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:c:T4")}/state`, { state: "needs-replication", reason: "rerun on the new panel" }, bearer(v1));
    assert.deepEqual(await verdictOf("O:c:T4"), CLEARED);
    assert.equal(await frontier(), "O:c:T3");
    assert.ok((await reqJson(env, "GET", "/api/verify/queue")).json.items.some((i) => i.node_id === "O:c:T4"));
    assertConsistent(sqlite, "after needs-replication");

    // Retraction by the author: off the frontier, the verdict stays as history.
    await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:c:T3")}/state`, { state: "retracted" }, bearer(author));
    assert.equal(await frontier(), "O:c:T2");
    assert.equal((await node("O:c:T3")).verified_speedup, 3);
    assertConsistent(sqlite, "after a retraction");

    // A maintainer's new source (or lane) clears the verdict and reopens the review.
    await reqJson(env, "POST", "/api/nodes", trial("O:c:T2", { source: "# v2 source\n", author: "v2-author" }), ADMIN);
    assert.deepEqual(await verdictOf("O:c:T2"), CLEARED);
    assert.equal((await node("O:c:T2")).state, "unverified");
    assert.equal(await frontier(), "O:c:T1");
    await reqJson(env, "POST", "/api/nodes", trial("O:c:T1", { lane: "C1", author: "v2-author" }), ADMIN);
    assert.deepEqual([await verdictOf("O:c:T1"), await frontier("O"), await frontier("C1")], [CLEARED, null, null]);
    assertConsistent(sqlite, "after a new source and a lane change");

    // Deletion of a step.
    await pass(v2, "O:c:T2", 2);
    assert.equal(await frontier(), "O:c:T2");
    await reqJson(env, "DELETE", `/api/admin/nodes/${encodeURIComponent("O:c:T2")}`, undefined, ADMIN);
    assert.equal(await frontier(), null);
    assertConsistent(sqlite, "after a deletion");

    // A purge takes back exactly the verdicts its handle posted, whoever acted on the trial since.
    await pass(v1, "O:c:T4", 2);
    await post("O:c:T5", { claimed_speedup: 3 });
    await pass(v2, "O:c:T5", 3);
    assert.deepEqual(steps(sqlite), ["O:c:T4", "O:c:T5"]);
    assert.equal((await reqJson(env, "POST", "/api/admin/handles/v2-verifier-1/purge", undefined, ADMIN)).status, 200);
    assert.deepEqual(await verdictOf("O:c:T4"), CLEARED);
    assert.equal((await node("O:c:T4")).state, "unverified");
    assert.equal((await node("O:c:T5")).real_gate_by, "v2-verifier-2");
    assert.deepEqual(steps(sqlite), ["O:c:T5"]);
    assert.ok((await reqJson(env, "GET", "/api/verify/queue")).json.items.some((i) => i.node_id === "O:c:T4"));
    assertConsistent(sqlite, "after the purge");
    assertBackfillAgrees(sqlite, "after the purge");
  });

  it("Sol review 1: a write between a maintainer's read and write makes the admin verify 409, never restoring an old verdict", async () => {
    const { env, sqlite, v1, post, node, frontier, lease, result } = await setup();
    await post("O:race:T1");
    const l = await lease(v1, "O:race:T1");
    assert.equal((await result(v1, "O:race:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT })).status, 200);
    assert.equal(await frontier(), "O:race:T1");
    // The source is replaced (verdict cleared) after the admin verify read the row, before its batch.
    const db = env.DB;
    env.DB = {
      prepare: (q) => db.prepare(q),
      batch: async (stmts) => {
        env.DB = db;
        await reqJson(env, "POST", "/api/nodes", trial("O:race:T1", { source: "# replaced\n", author: "v2-author" }), ADMIN);
        return db.batch(stmts);
      },
    };
    const res = await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:race:T1")}/verify`, { verified: true }, ADMIN);
    env.DB = db;
    assert.deepEqual([res.status, res.json.error], [409, "subject_changed"]);
    const n = await node("O:race:T1");
    assert.deepEqual([n.verified_speedup, n.real_gate_by, n.state, n.frontier_step], [null, null, "unverified", false]);
    assert.equal(await frontier(), null);
    // The replacement is queued again, not closed by the refused verify.
    assert.ok((await reqJson(env, "GET", "/api/verify/queue")).json.items.some((i) => i.node_id === "O:race:T1"));
    assertConsistent(sqlite, "admin verify race");
  });

  it("Sol review 2: a maintainer's incomplete verdict (no models, digest or panel) is never a step", async () => {
    const { sqlite, seed, frontier } = await setup();
    for (const [k, missing] of [["eval_digest", { eval_digest: null }], ["panel_version", { panel_version: null }]].entries()) {
      const res = await seed(`O:inc:T${k}`, { verified_speedup: 1.5, created_at: ts(k), ...missing[1] });
      assert.deepEqual([res.status, res.json.node.frontier_step, res.json.node.score_status], [201, false, "failed"], missing[0]);
    }
    // Counts without the model list: stored as sent, never a step.
    const noModels = await seed("O:inc:T9", { verified_speedup: 1.5, real_models_passed: null, created_at: ts(9) });
    assert.deepEqual([noModels.json.node.frontier_step, noModels.json.node.score_status], [false, "failed"]);
    assert.equal(await frontier(), null);
    assertConsistent(sqlite, "incomplete verdicts");
  });

  it("Sol review 3: purging a verifier clears its verdict even after a maintainer marked the trial verified", async () => {
    const { env, sqlite, v1, post, node, frontier, lease, result } = await setup();
    await post("O:pv:T1");
    const l = await lease(v1, "O:pv:T1");
    await result(v1, "O:pv:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    assert.equal((await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:pv:T1")}/verify`, { verified: true }, ADMIN)).status, 200);
    assert.deepEqual([(await node("O:pv:T1")).real_gate_by, await frontier()], ["v2-verifier-1", "O:pv:T1"]);
    assert.equal((await reqJson(env, "POST", "/api/admin/handles/v2-verifier-1/purge", undefined, ADMIN)).status, 200);
    const n = await node("O:pv:T1");
    assert.deepEqual([n.verified_speedup, n.real_gate_by, n.verified, n.state, n.frontier_step], [null, null, 0, "unverified", false]);
    assert.equal(await frontier(), null);
    assert.ok((await reqJson(env, "GET", "/api/verify/queue")).json.items.some((i) => i.node_id === "O:pv:T1"));
    assertConsistent(sqlite, "purge after an admin verify");
  });

  it("Sol review 4: node and queue state agree: a reset requeues, and a result after an admin verify is refused", async () => {
    const { env, sqlite, v1, v2, post, node, lease, result } = await setup();
    await post("O:q:T1");
    const l = await lease(v1, "O:q:T1");
    await result(v1, "O:q:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    // A maintainer's reset to unverified clears the verdict and makes the trial leasable again.
    await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:q:T1")}/state`, { state: "unverified" }, ADMIN);
    assert.equal((await node("O:q:T1")).verified_speedup, null);
    const l2 = await lease(v2, "O:q:T1");
    // A maintainer verifies it while v2 holds the lease: v2's result is refused, nothing lands.
    assert.equal((await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:q:T1")}/verify`, { verified: true }, ADMIN)).status, 200);
    const late = await result(v2, "O:q:T1", { lease_token: l2.lease_token, passed: true, ...PASS_VERDICT, verified_speedup: 9 });
    assert.equal(late.status, 409);
    assert.notEqual((await node("O:q:T1")).verified_speedup, 9);
    // If the trial is locked under a live lease, the result says so and the queue item stays open.
    await post("O:q:T2");
    const l3 = await lease(v1, "O:q:T2");
    sqlite.prepare("UPDATE nodes SET state = 'verified', verified = 1 WHERE id = 'O:q:T2'").run();
    const locked = await result(v1, "O:q:T2", { lease_token: l3.lease_token, passed: true, ...PASS_VERDICT });
    assert.deepEqual([locked.status, locked.json.error], [409, "state_locked"]);
    assert.equal(sqlite.prepare("SELECT status FROM verify_queue WHERE node_id = 'O:q:T2'").get().status, "leased");
    assert.equal((await node("O:q:T2")).verified_speedup, null);
  });

  it("Sol review 6: the metrics cap counts UTF-8 bytes", async () => {
    const { v1, post, lease, result } = await setup();
    await post("O:mb:T1");
    const l = await lease(v1, "O:mb:T1");
    // 4,200 two-byte characters: under 8,192 characters, over 8,192 bytes.
    const res = await result(v1, "O:mb:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, metrics: { s: "é".repeat(4200) } });
    assert.deepEqual([res.status, res.json.error], [413, "payload_too_large"]);
    const ok = await result(v1, "O:mb:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, metrics: { s: "é".repeat(4000) } });
    assert.equal(ok.status, 200);
  });

  /** Runs `between` after the request's reads, just before its first write batch. */
  async function pausedBefore(env, request, between) {
    const db = env.DB;
    env.DB = {
      prepare: (q) => db.prepare(q),
      batch: async (stmts) => {
        env.DB = db;
        await between();
        return db.batch(stmts);
      },
    };
    try {
      return await request();
    } finally {
      env.DB = db;
    }
  }

  it("Sol review 2.1: an author's re-post that lands after a source replacement keeps no verdict", async () => {
    const { env, sqlite, author, post, node, frontier } = await setup();
    await post("O:ap:T1");
    const res = await pausedBefore(env, () => post("O:ap:T1"), async () => {
      await reqJson(env, "POST", "/api/nodes", trial("O:ap:T1", { source: "# B\n", author: "v2-author", ...GATE_PASS, verified_speedup: 2 }), ADMIN);
    });
    assert.ok(res.status < 300, JSON.stringify(res.json));
    const n = await node("O:ap:T1");
    assert.deepEqual([n.verified_speedup, n.real_gate_by, n.frontier_step], [null, null, false]);
    // A maintainer approval afterwards cannot put the author's source on the frontier.
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:ap:T1")}/verify`, { verified: true }, ADMIN);
    assert.equal(await frontier(), null);
    assert.ok(author);
    assertConsistent(sqlite, "author re-post race");
  });

  it("Sol review 2.2: a verdict is never a merge: partial re-posts replace it, and a step needs the release's exact model list", async () => {
    const { env, sqlite, seed, node, frontier } = await setup();
    await seed("O:pm:T1", { verified_speedup: 2, real_gate: "nuts-ref-v1", real_models_passed: MODELS, created_at: ts(1) });
    assert.equal(await frontier(), null);
    // A maintainer re-post that sends only the current gate id replaces the whole verdict.
    await reqJson(env, "POST", "/api/nodes", trial("O:pm:T1", { author: "v2-author", real_gate: REAL_GATE.id }), ADMIN);
    const n = await node("O:pm:T1");
    assert.deepEqual([n.real_gate, n.real_models_passed, n.verified_speedup, n.frontier_step], [REAL_GATE.id, null, null, false]);
    // A stored full count with three models (a mixed record written by hand) is no step.
    sqlite.prepare(`UPDATE nodes SET verified_speedup = 2, real_stan_passed = ${REAL_GATE.required}, real_stan_total = ${REAL_GATE.required}, real_models_passed = ?,
      sbc_passed = 1, eval_digest = 'd', panel_version = 'p', real_gate_by = 'x' WHERE id = 'O:pm:T1'`).run(JSON.stringify(MODELS.slice(0, 3).sort()));
    sqlite.exec(BACKFILL_SQL);
    assert.equal(await frontier(), null);
    assertConsistent(sqlite, "merged verdicts");
  });

  it("Sol review 2.3: a reset ends an active lease, an approval closes it, and taking an approval back requeues", async () => {
    const { env, sqlite, v1, v2, post, node, lease, result } = await setup();
    const queue = (id) => sqlite.prepare("SELECT status, lease_token_hash FROM verify_queue WHERE node_id = ?").get(id);
    await post("O:rl:T1");
    const l = await lease(v1, "O:rl:T1");
    await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:rl:T1")}/state`, { state: "unverified" }, ADMIN);
    assert.deepEqual({ ...queue("O:rl:T1") }, { status: "queued", lease_token_hash: null });
    const old = await result(v1, "O:rl:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    assert.equal(old.status, 409);
    assert.equal((await node("O:rl:T1")).verified_speedup, null);
    // A maintainer's re-post with verified: true closes the item and its lease.
    const l2 = await lease(v2, "O:rl:T1");
    await reqJson(env, "POST", "/api/nodes", trial("O:rl:T1", { author: "v2-author", verified: true }), ADMIN);
    assert.equal(queue("O:rl:T1").status, "done");
    assert.equal((await result(v2, "O:rl:T1", { lease_token: l2.lease_token, passed: true, ...PASS_VERDICT })).status, 409);
    // Taking the approval back makes the trial unverified and leasable again.
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:rl:T1")}/verify`, { verified: false }, ADMIN);
    assert.deepEqual([(await node("O:rl:T1")).state, queue("O:rl:T1").status], ["unverified", "queued"]);
    const l3 = await lease(v1, "O:rl:T1");
    // verified: false on an unverified, leased trial ends the lease too.
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:rl:T1")}/verify`, { verified: false }, ADMIN);
    assert.equal((await result(v1, "O:rl:T1", { lease_token: l3.lease_token, passed: true, ...PASS_VERDICT })).status, 409);
    // An approval taken back through a re-post reopens the review.
    await reqJson(env, "POST", "/api/nodes", trial("O:rl:T1", { author: "v2-author", verified: true }), ADMIN);
    assert.equal(queue("O:rl:T1").status, "done");
    await reqJson(env, "POST", "/api/nodes", trial("O:rl:T1", { author: "v2-author", verified: false }), ADMIN);
    assert.deepEqual([(await node("O:rl:T1")).state, queue("O:rl:T1").status], ["unverified", "queued"]);
    assert.equal((await lease(v2, "O:rl:T1")).node_id, "O:rl:T1");
  });

  it("Sol review 2.4: a contributor's flag that lands after a maintainer's approval is refused and changes nothing", async () => {
    const { env, sqlite, v1, v2, post, node, lease, result } = await setup();
    await post("O:fl:T1");
    const l = await lease(v1, "O:fl:T1");
    await result(v1, "O:fl:T1", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    const res = await pausedBefore(env,
      () => reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:fl:T1")}/state`, { state: "needs-replication", reason: "rerun" }, bearer(v2)),
      async () => { await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:fl:T1")}/verify`, { verified: true }, ADMIN); });
    assert.deepEqual([res.status, res.json.error], [409, "state_locked"]);
    const n = await node("O:fl:T1");
    assert.deepEqual([n.state, n.verified_speedup, n.frontier_step], ["verified", 1.5, true]);
    assert.equal(sqlite.prepare("SELECT status FROM verify_queue WHERE node_id = 'O:fl:T1'").get().status, "done");
  });

  it("Sol review 2.5: a purge requeues trials without a queue item, and a maintainer's verdict edit replaces the whole verdict under the maintainer's name", async () => {
    const { env, sqlite, v1, v2, post, node, frontier, lease, result } = await setup();
    // A maintainer's seeded verdict with source and no queue item: a purge of that maintainer requeues it.
    const boss = (await reqJson(env, "POST", "/api/admin/keys", { handle: "v2-boss", role: "admin" }, ADMIN)).json.token;
    const boss2 = (await reqJson(env, "POST", "/api/admin/keys", { handle: "v2-boss2", role: "admin" }, ADMIN)).json.token;
    const seeded = await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:pg:T1", { source: "# s\n", created_at: ts(1) }), bearer(boss));
    assert.equal(seeded.status, 201, JSON.stringify(seeded.json));
    sqlite.exec("DELETE FROM verify_queue WHERE node_id = 'O:pg:T1'");
    assert.equal((await reqJson(env, "POST", "/api/admin/handles/v2-boss/purge", undefined, ADMIN)).status, 200);
    assert.equal(sqlite.prepare("SELECT status FROM verify_queue WHERE node_id = 'O:pg:T1'").get()?.status, "queued");
    assert.equal((await lease(v1, "O:pg:T1")).node_id, "O:pg:T1");
    // A maintainer's state-only approval keeps the verifier's verdict and name: it goes with the verifier's purge.
    await post("O:pg:T2");
    const l = await lease(v1, "O:pg:T2");
    await result(v1, "O:pg:T2", { lease_token: l.lease_token, passed: true, ...PASS_VERDICT });
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:pg:T2")}/verify`, { verified: true }, ADMIN);
    assert.deepEqual([(await node("O:pg:T2")).real_gate_by, await frontier()], ["v2-verifier-1", "O:pg:T2"]);
    await reqJson(env, "POST", "/api/admin/handles/v2-verifier-1/purge", undefined, ADMIN);
    assert.deepEqual([(await node("O:pg:T2")).verified_speedup, await frontier()], [null, null]);
    // Any verdict field from a maintainer replaces the whole verdict under the maintainer's name:
    // a score edit alone leaves no step (the rest is cleared), and a purge of that maintainer
    // takes a full replacement back.
    await post("O:pg:T3");
    const l3 = await lease(v2, "O:pg:T3");
    await result(v2, "O:pg:T3", { lease_token: l3.lease_token, passed: true, ...PASS_VERDICT });
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:pg:T3")}/verify`, { verified: true, verified_speedup: 9 }, bearer(boss2));
    const edited = await node("O:pg:T3");
    assert.deepEqual([edited.verified_speedup, edited.real_gate, edited.real_gate_by, edited.frontier_step], [9, null, "v2-boss2", false]);
    // An old-gate verdict cannot be promoted by sending only the new gate id.
    await reqJson(env, "POST", `/api/admin/nodes/${encodeURIComponent("O:pg:T3")}/verify`, { verified: true, ...PASS_VERDICT, verified_speedup: 9 }, bearer(boss2));
    assert.equal(await frontier(), "O:pg:T3");
    await reqJson(env, "POST", "/api/admin/handles/v2-boss2/purge", undefined, ADMIN);
    assert.deepEqual([(await node("O:pg:T3")).verified_speedup, await frontier()], [null, null]);
    assertConsistent(sqlite, "purge provenance");
  });

  it("Sol review 2.7: a failed rerun without verdict fields shows as failed, not pending", async () => {
    const { env, v1, post, node, lease, result } = await setup();
    await post("O:fx:T1");
    const l = await lease(v1, "O:fx:T1");
    assert.equal((await result(v1, "O:fx:T1", { lease_token: l.lease_token, passed: false })).status, 200);
    assert.equal((await node("O:fx:T1")).score_status, "failed");
    const point = (await reqJson(env, "GET", "/api/lanes/O/chart")).json.points.find((p) => p.id === "O:fx:T1");
    assert.equal(point.verdict, true);
  });

  it("a backdated maintainer insert in the middle of a lane is walked again with every trial after it", async () => {
    const { sqlite, seed, frontier } = await setup();
    const at = (id, v, i) => seed(id, { verified_speedup: v, created_at: ts(i) });
    await at("O:r:T1", 1.2, 10);
    await at("O:r:T2", 1.7, 20);
    await at("O:r:T3", 1.9, 30); // under 1.2 x 1.7: not a step
    await at("O:r:T4", 2.5, 40);
    assert.deepEqual(steps(sqlite), ["O:r:T1", "O:r:T2", "O:r:T4"]);
    // 1.5 at position 15 is a step: T2 (1.70) falls under the margin and T3 (1.90) clears it.
    assert.equal((await at("O:m:T1", 1.5, 15)).json.node.frontier_step, true);
    assert.deepEqual(steps(sqlite), ["O:r:T1", "O:m:T1", "O:r:T3", "O:r:T4"]);
    // At the very start, with the best score so far: the only step.
    await at("O:m:T0", 3, 1);
    assert.deepEqual(steps(sqlite), ["O:m:T0"]);
    // Ineligible in the middle (no review): nothing changes.
    await seed("O:m:T3", { verified_speedup: 9, verified: false, created_at: ts(5) });
    assert.deepEqual(steps(sqlite), ["O:m:T0"]);
    assert.equal(await frontier(), "O:m:T0");
    assertConsistent(sqlite, "backdated inserts");
    assertBackfillAgrees(sqlite, "backdated inserts");
  });

  /** Wraps env.DB and records every statement a request prepares, with its bound values. */
  function recordQueries(env) {
    const seen = [];
    const db = env.DB;
    const wrap = (q, stmt, values = []) => ({
      q, values,
      bind: (...v) => wrap(q, stmt.bind(...v), v),
      first: (c) => (seen.push([q, values]), stmt.first(c)),
      all: () => (seen.push([q, values]), stmt.all()),
      run: () => (seen.push([q, values]), stmt.run()),
      execSync: () => (seen.push([q, values]), stmt.execSync()),
    });
    env.DB = { prepare: (q) => wrap(q, db.prepare(q)), batch: (stmts) => db.batch(stmts) };
    return { seen, restore: () => void (env.DB = db) };
  }

  it("a new trial at the end of its lane reads a bounded number of rows, and every INDEXED BY names a usable index", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, Array.from({ length: 3000 }, (_, i) => ({
      id: `O:big:T${String(i).padStart(4, "0")}`, decision: i % 3 ? "discard_no_gain" : "keep", soft_min_eff: (1 + (i % 97) / 100) / 1000, created_at: ts(i),
    })), { gate: true });
    const { seen, restore } = recordQueries(env);
    const dirty = () => sqlite.prepare("SELECT COUNT(*) AS n FROM lane_stats WHERE steps_dirty = 1").get().n;
    const flagQueries = () => seen.filter(([q]) => /frontier_step|steps_dirty/.test(q) && !/^\s*INSERT/.test(q));
    const plan = ([q, v]) => sqlite.prepare(`EXPLAIN QUERY PLAN ${q}`).all(...v).map((r) => r.detail).join(" | ");

    // A step at the end: its own flag, no later step, so the insert trigger marks nothing dirty.
    const big = await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:new:T1", { verified_speedup: 5, created_at: ts(5000) }));
    assert.equal(big.json.node.frontier_step, true);
    assert.equal(dirty(), 0);
    const settle = flagQueries().filter(([q]) => /1 - frontier_step/.test(q));
    const settleYardstick = flagQueries().filter(([q]) => /UPDATE lane_stats SET yardstick/.test(q));
    assert.deepEqual([settle.length, settleYardstick.length], [1, 1]);
    assert.match(plan(settle[0]), /SETUP \| SCAN lane_stats USING (COVERING )?INDEX idx_lane_stats_dirty/);
    assert.match(plan(settle[0]), /SEARCH p USING INDEX idx_nodes_eligible \(lane=\? AND created_at>\?\)/);
    assert.match(plan(settleYardstick[0]), /idx_lane_stats_dirty/);
    assert.ok(!/SCAN (nodes|g)\b/.test(plan(settleYardstick[0])), plan(settleYardstick[0]));
    for (const q of flagQueries()) {
      if (q === settle[0] || q === settleYardstick[0]) continue;
      assert.ok(!/SCAN (nodes|n|a|x|p)\b|TEMP B-TREE/.test(plan(q)), plan(q));
    }
    // Not a step (under the margin): nothing dirty. An unchanged re-post changes no flag.
    seen.length = 0;
    assert.equal((await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:new:T2", { verified_speedup: 5.2, created_at: ts(5001) }))).json.node.frontier_step, false);
    assert.equal(dirty(), 0);
    const before = stored(sqlite);
    await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:new:T1", { verified_speedup: 5 }));
    assert.deepEqual(stored(sqlite), before);
    restore();
    assertConsistent(sqlite, "tail posts");
    // The forced INDEXED BY of the walk works on a lane with no eligible trial, and a full settle reads through it.
    sqlite.exec(BACKFILL_SQL);
    assertConsistent(sqlite, "after the backfill");
  });

  it("stored flags and lane counters equal a fresh backfill after any sequence of writes", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const mint = async (handle) =>
      (await reqJson(env, "POST", "/api/admin/keys", { handle, role: "contributor", hourly_limit: 10000 }, ADMIN)).json.token;
    const carol = await mint("carol");
    const dave = await mint("dave");
    const erin = await mint("erin");
    let [carolActive, daveActive] = [true, true];
    let seed = 20261202;
    const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    const pick = (xs) => xs[Math.floor(rand() * xs.length)];
    const LANES_ = ["O", "O", "C2", "S", "A1"];
    const SPEEDUPS = [1, 1.19, 1.2, 1.21, 1.44, 1.441, 1.7, 2.72, 3.264, 4, null];
    const YARDSTICKS = [Y, Y, Y, "v1-judge", null];
    // Verdicts: passing, SBC failed, invariance failed, 3 of 5 models, stale gate, cleared.
    const VERDICTS = [
      GATE_PASS, GATE_PASS, GATE_PASS,
      { ...GATE_PASS, sbc_passed: false },
      { ...GATE_PASS, invariance_passed: false },
      { ...GATE_PASS, real_stan_passed: 3, real_models_passed: MODELS.slice(0, 3) },
      { ...GATE_PASS, real_gate: "nuts-ref-v1", real_models_passed: MODELS.map((m) => `old-${m}`) },
      { real_gate: null, real_stan_passed: null, real_stan_total: null, real_models_passed: null, sbc_passed: null, invariance_passed: null, verified_speedup: null },
    ];
    const ids = [];
    let next = 0;
    const tally = {};
    let [maxSteps, replicatedStep] = [0, false];
    for (let step = 0; step < 320; step += 1) {
      const op = ids.length < 5 ? "post" : pick(["post", "post", "seed", "repost", "state", "flag", "verify", "admin_verdict", "delete", "lease", "lease"]);
      tally[op] = (tally[op] ?? 0) + 1;
      if (op === "post" || op === "seed") {
        const lane = pick(LANES_);
        const id = `${lane}:r${Math.floor(rand() * 3)}:T${(next += 1)}`;
        const author = carolActive && op === "post" && lane !== "A1";
        const body = op === "seed"
          ? verifiedTrial(id, { verified: rand() < 0.6, verified_speedup: pick(SPEEDUPS), yardstick: pick(YARDSTICKS), ...pick(VERDICTS), created_at: ts(Math.floor(rand() * 40)), source: `# ${id}\n` })
          : trial(id, { claimed_speedup: pick(SPEEDUPS), yardstick: pick(YARDSTICKS), created_at: ts(Math.floor(rand() * 40)), source: rand() < 0.8 ? `# ${id}\n` : undefined });
        const res = await reqJson(env, "POST", "/api/nodes", body, author ? bearer(carol) : ADMIN);
        assert.ok([200, 201].includes(res.status), JSON.stringify(res.json));
        ids.push(id);
      } else {
        const id = pick(ids);
        const p = encodeURIComponent(id);
        if (op === "repost") {
          const row = sqlite.prepare("SELECT lane, run_id, trial_id, author FROM nodes WHERE id = ?").get(id);
          if (!row) continue;
          await reqJson(env, "POST", "/api/nodes", {
            id, lane: rand() < 0.15 ? pick(LANES_) : row.lane, run_id: row.run_id, trial_id: row.trial_id, decision: "keep", author: row.author,
            claimed_speedup: pick(SPEEDUPS), yardstick: pick(YARDSTICKS), source: rand() < 0.3 ? `# ${id} ${step}\n` : undefined,
          }, ADMIN);
        } else if (op === "state") {
          await reqJson(env, "POST", `/api/nodes/${p}/state`, { state: pick(["unverified", "retracted", "disputed", "verified", "replicated", "needs-replication"]) }, ADMIN);
        } else if (op === "flag" && daveActive) {
          await reqJson(env, "POST", `/api/nodes/${p}/state`, { state: pick(["disputed", "needs-replication"]), reason: "rerun differs" }, bearer(dave));
        } else if (op === "verify") {
          await reqJson(env, "POST", `/api/admin/nodes/${p}/verify`, { verified: rand() < 0.7 }, ADMIN);
        } else if (op === "admin_verdict") {
          await reqJson(env, "POST", `/api/admin/nodes/${p}/verify`, { verified: rand() < 0.3, verified_speedup: pick(SPEEDUPS), ...pick(VERDICTS) }, ADMIN);
        } else if (op === "delete") {
          await reqJson(env, "DELETE", `/api/admin/nodes/${p}`, undefined, ADMIN);
        } else if (op === "lease") {
          const who = daveActive && rand() < 0.5 ? dave : erin;
          const lease = await reqJson(env, "POST", "/api/verify/claim", {}, bearer(who));
          if (lease.status === 200) {
            const passed = rand() < 0.6;
            const body = passed ? { ...PASS_VERDICT, verified_speedup: pick(SPEEDUPS.filter((x) => x !== null)) } : { ...pick(VERDICTS), verified_speedup: pick(SPEEDUPS) };
            const res = await reqJson(env, "POST", `/api/verify/${encodeURIComponent(lease.json.lease.node_id)}/result`,
              { lease_token: lease.json.lease.lease_token, passed, ...body }, bearer(who));
            assert.ok(res.status === 200 || (!passed && res.status === 400) || (passed && res.status === 400 && lease.json.lease.lane === "C2"), JSON.stringify(res.json));
          }
        }
      }
      if (step === 220) {
        assert.equal((await reqJson(env, "POST", "/api/admin/handles/dave/purge", undefined, ADMIN)).status, 200);
        daveActive = false;
      }
      if (step === 280) {
        assert.equal((await reqJson(env, "POST", "/api/admin/handles/carol/purge", undefined, ADMIN)).status, 200);
        carolActive = false;
      }
      assertConsistent(sqlite, `after op ${step} (${op})`);
      maxSteps = Math.max(maxSteps, sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE frontier_step = 1").get().n);
      replicatedStep ||= sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE state = 'replicated' AND frontier_step = 1").get().n > 0;
      if (step % 40 === 0) assertBackfillAgrees(sqlite, `after op ${step} (${op})`);
    }
    for (const op of ["post", "seed", "repost", "state", "flag", "verify", "admin_verdict", "delete", "lease"]) assert.ok(tally[op] > 0, op);
    assert.ok(maxSteps >= 3, `at most ${maxSteps} steps at once`);
    assert.ok(replicatedStep, "a verifier's pass (replicated) was a step at some point");
    // No step ever lands off the posterior lanes.
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE frontier_step = 1 AND lane NOT IN ('O', 'C1', 'C2', 'C3')").get().n, 0);
    assertBackfillAgrees(sqlite, "at the end");
  });

  /**
   * Runs requests at once with their D1 calls interleaved in a chosen order, as overlapping
   * requests interleave on D1. A batch still runs as one transaction.
   */
  async function interleave(env, requests, choose) {
    const als = new AsyncLocalStorage();
    const db = env.DB;
    const waiting = new Map();
    const done = new Set();
    const gate = () =>
      new Promise((resolve) => {
        const tag = als.getStore();
        waiting.set(tag, [...(waiting.get(tag) ?? []), resolve]);
      });
    const wrap = (stmt) => ({
      inner: stmt,
      bind: (...v) => wrap(stmt.bind(...v)),
      first: async (c) => (await gate(), stmt.first(c)),
      all: async () => (await gate(), stmt.all()),
      run: async () => (await gate(), stmt.run()),
    });
    env.DB = { prepare: (q) => wrap(db.prepare(q)), batch: async (stmts) => (await gate(), db.batch(stmts.map((x) => x.inner))) };
    const all = Promise.all(requests.map((fn, tag) => als.run(tag, fn).finally(() => done.add(tag))));
    try {
      for (;;) {
        await new Promise((r) => setImmediate(r));
        if (done.size === requests.length) break;
        if (waiting.size + done.size < requests.length) continue;
        const tags = [...waiting.keys()].sort((x, y) => x - y);
        const tag = tags[choose(tags.length)];
        const [release, ...rest] = waiting.get(tag);
        if (rest.length > 0) waiting.set(tag, rest);
        else waiting.delete(tag);
        release();
      }
      return await all;
    } finally {
      env.DB = db;
    }
  }

  async function everyInterleaving(setupCase, check) {
    const todo = [[]];
    let runs = 0;
    while (todo.length > 0) {
      const prefix = todo.pop();
      const trace = [];
      const c = await setupCase();
      const results = await interleave(c.env, c.requests, (n) => {
        const choice = trace.length < prefix.length ? prefix[trace.length] : 0;
        if (trace.length >= prefix.length) for (let alt = 1; alt < n; alt += 1) todo.push([...trace, alt]);
        trace.push(choice);
        return choice;
      });
      check(c, results, `interleaving ${trace.join("")}`);
      runs += 1;
    }
    return runs;
  }

  it("a verifier's pass and a retraction at once commit consistent flags in every interleaving", async () => {
    const runs = await everyInterleaving(
      async () => {
        const { env, sqlite, author, v1, post, seed, lease } = await setup();
        await seed("O:r:T1", { verified_speedup: 1.5, created_at: ts(1) });
        await post("O:r:T2");
        const l = await lease(v1, "O:r:T2");
        return {
          env, sqlite,
          requests: [
            () => reqJson(env, "POST", `/api/verify/${encodeURIComponent("O:r:T2")}/result`, { lease_token: l.lease_token, passed: true, ...PASS_VERDICT, verified_speedup: 2 }, bearer(v1)),
            () => reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:r:T1")}/state`, { state: "retracted" }, ADMIN),
          ],
        };
      },
      ({ sqlite }, results, label) => {
        assert.ok(results.every((r) => r.status === 200), `${label}: ${JSON.stringify(results.map((r) => r.json?.error))}`);
        assertConsistent(sqlite, label);
        assert.deepEqual(steps(sqlite), ["O:r:T2"], label);
      }
    );
    assert.ok(runs >= 3, `${runs} interleavings`);
  });

  it("a concurrent mix of verifier results, posts and state changes in one lane ends consistent", async () => {
    const { env, sqlite, v1, v2, post, seed } = await setup();
    let s = 11;
    const rand = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
    const ids = [];
    for (let k = 0; k < 10; k += 1) {
      ids.push(`O:r:T${k}`);
      await seed(`O:r:T${k}`, { verified_speedup: 1 + Math.round(rand() * 30) / 10, verified: rand() < 0.5, created_at: ts(k * 10) });
    }
    for (let round = 0; round < 25; round += 1) {
      const requests = [];
      for (let j = 0; j < 4; j += 1) {
        const u = rand();
        const any = ids[Math.floor(rand() * ids.length)];
        if (u < 0.3) {
          const id = `O:c${round}:T${j}`;
          ids.push(id);
          requests.push(() => post(id, { claimed_speedup: 2 }));
        } else if (u < 0.55) {
          const who = rand() < 0.5 ? v1 : v2;
          requests.push(async () => {
            const lease = await reqJson(env, "POST", "/api/verify/claim", {}, bearer(who));
            if (lease.status !== 200) return { status: 200, json: {} };
            return reqJson(env, "POST", `/api/verify/${encodeURIComponent(lease.json.lease.node_id)}/result`,
              { lease_token: lease.json.lease.lease_token, passed: true, ...PASS_VERDICT, verified_speedup: 1 + Math.round(rand() * 40) / 10 }, bearer(who));
          });
        } else {
          const state = ["retracted", "unverified", "disputed", "verified", "needs-replication"][Math.floor(rand() * 5)];
          requests.push(() => reqJson(env, "POST", `/api/nodes/${encodeURIComponent(any)}/state`, { state }, ADMIN));
        }
      }
      const results = await interleave(env, requests, (n) => Math.floor(rand() * n));
      assert.ok(results.every((r) => r.status < 300 || r.json?.error === "not_leased" || r.json?.error === "stale_lease"),
        JSON.stringify(results.map((r) => [r.status, r.json?.error])));
      assertConsistent(sqlite, `round ${round}`);
    }
    assert.ok(sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE frontier_step = 1").get().n >= 1);
    assertBackfillAgrees(sqlite, "concurrent mix");
  });

  it("trials written straight into SQLite, as seed.sql does, get their flags from the backfill, which is idempotent", async () => {
    const { env, sqlite } = makeEnv();
    await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:new:T1", { verified_speedup: 1.3, created_at: ts(1) }));
    await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:new:T2", { verified_speedup: 1.7, created_at: ts(3) }));
    const insert = sqlite.prepare(
      `INSERT INTO nodes (id, lane, run_id, decision, verified_speedup, verified_ci_low, yardstick, verified, state, created_at, real_gate, real_stan_passed,
         real_stan_total, real_models_passed, sbc_passed, invariance_passed, real_gate_by, eval_digest, panel_version)
       VALUES (?, ?, 'old', 'keep', ?, 1.15, ?, 0, 'replicated', ?, '${REAL_GATE.id}', ${REAL_GATE.required}, ${REAL_GATE.required}, ?, 1, ?, 'verifier', 'v2fp-0', 'v2-panel-1')`
    );
    const models = GATE_PASS_ROW.real_models_passed;
    insert.run("O:old:T1", "O", 1.6, Y, ts(2), models, null); // between the two: a step, and T2 (1.7) no longer is
    insert.run("O:old:T2", "O", 2.1, Y, ts(4), models, null);
    insert.run("O:old:T3", "O", 9, null, ts(5), models, null); // exploratory
    insert.run("C2:old:T1", "C2", 2, Y, ts(1), models, 0); // invariance failed
    insert.run("C1:old:T1", "C1", 1.5, Y, ts(1), models, null); // a lane the Worker never wrote
    insert.run("S:old:T1", "S", 5, Y, ts(1), models, null);
    insert.run("A1:old:T1", "A1", 5, Y, ts(1), models, null);
    assert.notDeepEqual(stored(sqlite), expected(sqlite));
    sqlite.exec(BACKFILL_SQL);
    assertConsistent(sqlite, "after the backfill");
    assert.deepEqual(steps(sqlite), ["O:new:T1", "O:old:T1", "O:old:T2"]);
    assert.deepEqual(
      sqlite.prepare("SELECT lane, yardstick, standard, steps FROM lane_stats WHERE lane IN ('A1', 'C1', 'C2', 'S') ORDER BY lane").all().map((r) => ({ ...r })),
      [{ lane: "A1", yardstick: null, standard: 0, steps: 0 }, { lane: "C1", yardstick: Y, standard: 1, steps: 1 },
        { lane: "C2", yardstick: Y, standard: 1, steps: 0 }, { lane: "S", yardstick: null, standard: 0, steps: 0 }]
    );
    const once = stored(sqlite);
    sqlite.exec(BACKFILL_SQL);
    assert.deepEqual(stored(sqlite), once);
    assertConsistent(sqlite, "after a second backfill");
  });

  it("a lane left dirty by another writer is recomputed by the next Worker write", async () => {
    const { env, sqlite } = makeEnv();
    await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:r:T1", { verified_speedup: 1.3, created_at: ts(1) }));
    await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:r:T2", { verified_speedup: 2, created_at: ts(2) }));
    sqlite.prepare("UPDATE nodes SET state = 'retracted' WHERE id = 'O:r:T2'").run();
    assert.equal(sqlite.prepare("SELECT steps_dirty FROM lane_stats WHERE lane = 'O'").get().steps_dirty, 1);
    await reqJson(env, "POST", "/api/nodes", trial("C1:r:T1", { created_at: ts(3) }));
    assertConsistent(sqlite, "after an unrelated write");
  });

  it("a posterior lane keeps its release yardstick when its last trial is deleted, and after it", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    await reqJson(env, "POST", "/api/nodes", trial("C3:r:T1", { source: "# x\n" }), ADMIN);
    await reqJson(env, "DELETE", `/api/admin/nodes/${encodeURIComponent("C3:r:T1")}`, undefined, ADMIN);
    assert.deepEqual({ ...sqlite.prepare("SELECT yardstick, runs, trials, standard, steps FROM lane_stats WHERE lane = 'C3'").get() },
      { yardstick: Y, runs: 0, trials: 0, standard: 0, steps: 0 });
    assert.equal((await reqJson(env, "GET", "/api/lanes/C3/chart")).json.yardstick, Y);
    // A row dropped by another writer is put back with the release yardstick (trigger of 0007).
    sqlite.exec("DELETE FROM lane_stats WHERE lane = 'C3'");
    const again = await reqJson(env, "POST", "/api/nodes", trial("C3:r:T2", { source: "# y\n" }), ADMIN);
    assert.equal(again.json.verify_queued, true);
    assert.deepEqual({ ...sqlite.prepare("SELECT yardstick, standard FROM lane_stats WHERE lane = 'C3'").get() }, { yardstick: Y, standard: 1 });
    // A non-posterior lane still drops its empty row.
    await reqJson(env, "POST", "/api/nodes", trial("S:r:T1"), ADMIN);
    await reqJson(env, "DELETE", `/api/admin/nodes/${encodeURIComponent("S:r:T1")}`, undefined, ADMIN);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS n FROM lane_stats WHERE lane = 'S'").get().n, 0);
    assertConsistent(sqlite, "empty and recreated lanes");
  });

  it("migrations 0007 and 0008 on a database built by 0001 to 0006 as deployed: retired lanes lose their steps and queue, nothing v1 or v2-real-sbc-v1 carries over", async () => {
    const sqlite = new DatabaseSync(":memory:");
    sqlite.exec(SCHEMA_SQL);
    for (const sql of MIGRATIONS_SQL.slice(0, 4)) sqlite.exec(sql);
    sqlite.exec(DEPLOYED_BEFORE_0005);
    for (const sql of MIGRATIONS_SQL.slice(4, 6)) sqlite.exec(sql);
    const insert = sqlite.prepare(
      `INSERT INTO nodes (id, lane, run_id, decision, speedup, yardstick, verified, state, created_at, real_gate, real_stan_passed, real_stan_total, source_sha)
       VALUES (?, ?, 'r', 'keep', ?, ?, ?, ?, ?, 'nuts-ref-v1', 4, 4, 'abc')`
    );
    insert.run("A1:r:T1", "A1", 1, "A1:judge-1:r8", 1, "verified", ts(1));
    insert.run("A1:r:T2", "A1", 1.5, "A1:judge-1:r8", 0, "unverified", ts(2));
    insert.run("A2:r:T1", "A2", 2, "A2:judge-1:r8", 0, "replicated", ts(1));
    insert.run("S2:r:T1", "S2", 1, "S2:judge-1:r8", 0, "unverified", ts(1));
    const queue = sqlite.prepare("INSERT INTO verify_queue (node_id, lane, status, attempts, created_at, updated_at) VALUES (?, ?, ?, 0, ?, ?)");
    queue.run("A1:r:T2", "A1", "queued", ts(2), ts(2));
    queue.run("S2:r:T1", "S2", "leased", ts(2), ts(2));
    sqlite.exec(fs.readFileSync(path.join(MIGRATIONS_DIR, "0006_real_gate.sql"), "utf8").split("-- BACKFILL BEGIN")[1].split("-- BACKFILL END")[0]);
    assert.ok(sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE frontier_step = 1").get().n >= 3);

    sqlite.exec(MIGRATIONS_SQL[6]);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE frontier_step = 1").get().n, 0);
    // A step under release v2-real-sbc-v1 (0007), then 0008 bumps the release: the old verdict
    // ran another panel and SBC suite, so it is no step under the new one.
    const v1 = "v2-real-sbc-v1";
    sqlite.prepare(
      `INSERT INTO nodes (id, lane, run_id, decision, verified_speedup, yardstick, verified, state, created_at, real_gate, real_stan_passed,
         real_stan_total, real_models_passed, sbc_passed, invariance_passed, real_gate_by, eval_digest, panel_version)
       VALUES ('O:v1:T1', 'O', 'v1', 'keep', 1.5, '${v1}', 0, 'replicated', ?, '${v1}', 4, 4,
         '["blr","eight_schools_noncentered","garch11","gp_regr"]', 1, NULL, 'verifier', 'v2fp-0', '${v1}')`
    ).run(ts(3));
    sqlite.exec(MIGRATIONS_SQL[6].split("-- BACKFILL BEGIN")[1].split("-- BACKFILL END")[0]);
    assert.equal(sqlite.prepare("SELECT frontier_step FROM nodes WHERE id = 'O:v1:T1'").get().frontier_step, 1);
    for (const sql of MIGRATIONS_SQL.slice(7)) sqlite.exec(sql);
    assert.equal(sqlite.prepare("SELECT COUNT(*) AS n FROM nodes WHERE frontier_step = 1").get().n, 0);
    sqlite.prepare("DELETE FROM nodes WHERE id = 'O:v1:T1'").run();
    assert.deepEqual(sqlite.prepare("SELECT lane, yardstick, standard, steps, steps_dirty FROM lane_stats ORDER BY lane").all().map((r) => ({ ...r })), [
      { lane: "A1", yardstick: null, standard: 0, steps: 0, steps_dirty: 0 }, { lane: "A2", yardstick: null, standard: 0, steps: 0, steps_dirty: 0 },
      { lane: "C1", yardstick: Y, standard: 0, steps: 0, steps_dirty: 0 }, { lane: "C2", yardstick: Y, standard: 0, steps: 0, steps_dirty: 0 },
      { lane: "C3", yardstick: Y, standard: 0, steps: 0, steps_dirty: 0 }, { lane: "O", yardstick: Y, standard: 0, steps: 0, steps_dirty: 0 },
      { lane: "S2", yardstick: null, standard: 0, steps: 0, steps_dirty: 0 },
    ]);
    assert.deepEqual(sqlite.prepare("SELECT node_id, status, result FROM verify_queue ORDER BY node_id").all().map((r) => ({ ...r })), [
      { node_id: "A1:r:T2", status: "done", result: "retired" }, { node_id: "S2:r:T1", status: "done", result: "retired" },
    ]);
    const columns = sqlite.prepare("SELECT name FROM pragma_table_info('nodes')").all().map((r) => r.name);
    for (const c of ["claimed_speedup", "verified_speedup", "eval_digest", "panel_version", "sbc_passed", "invariance_passed", "real_models_passed"]) assert.ok(columns.includes(c), c);
    assert.ok(!columns.includes("speedup"));
    const objects = sqlite.prepare("SELECT name FROM sqlite_master").all().map((r) => r.name);
    assert.ok(!objects.includes("idx_nodes_reviewed_best") && objects.includes("idx_nodes_eligible") && objects.includes("lane_stats_release_ai"));
    assertConsistent(sqlite, "after 0007");

    // The Worker then works on it: retired lanes are never leased, and the first O trial is.
    const env = { DB: d1Over(sqlite), FLYWHEEL_API_KEY: "root-admin-secret" };
    const dave = (await reqJson(env, "POST", "/api/admin/keys", { handle: "dave", role: "contributor" }, ADMIN)).json.token;
    sqlite.prepare("UPDATE verify_queue SET status = 'queued' WHERE node_id = 'A1:r:T2'").run(); // even if re-opened by hand
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", {}, bearer(dave))).json.error, "queue_empty");
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", { lane: "A1" }, bearer(dave))).json.error, "queue_empty");
    assert.deepEqual((await reqJson(env, "GET", "/api/verify/queue")).json.items, []);
    assert.equal((await reqJson(env, "POST", "/api/nodes", trial("O:g:T1", { source: "# g\n", author: "erin" }), ADMIN)).json.verify_queued, true);
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", {}, bearer(dave))).json.lease.node_id, "O:g:T1");
    assertConsistent(sqlite, "after the first v2 lease");
  });

  it("GET /api/lanes/:lane/chart: verified and claimed speed-ups oldest first, pending trials marked, paging and its cache key", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, [
      { id: "O:c:T1", decision: "keep", soft_min_eff: 0.0013, created_at: ts(1), hypothesis: "x".repeat(300) },
      { id: "O:c:T2", decision: "keep", soft_min_eff: 0.002, created_at: ts(2), hypothesis: null, title: "T2: short title" },
      { id: "O:c:T3", decision: "keep", soft_min_eff: 0.9, yardstick: null, created_at: ts(3) },
      { id: "O:c:T4", decision: "discard_no_gain", soft_min_eff: 0.003, verified_speedup: null, created_at: ts(4) },
      ...Array.from({ length: 1199 }, (_, i) => ({ id: `O:d:T${String(i).padStart(4, "0")}`, soft_min_eff: 0.001, created_at: ts(10 + i) })),
    ], { gate: true });
    const first = await reqJson(env, "GET", "/api/lanes/O/chart");
    assert.equal(first.status, 200);
    assert.equal(first.headers.get("Cache-Control"), "public, max-age=30, s-maxage=30");
    const c = first.json;
    assert.deepEqual(Object.keys(c).sort(), ["lane", "limit", "next_after", "points", "posterior_frontier", "step_base", "step_margin", "steps", "total", "yardstick"]);
    assert.deepEqual([c.lane, c.yardstick, c.total, c.steps, c.limit], ["O", Y, 1202, 2, 1000]);
    assert.equal(c.next_after, `${c.points.at(-1).created_at}|${c.points.at(-1).id}`);
    // T3 is exploratory, so not on the chart. T4 has no verdict: on the chart, pending, with its claim.
    assert.deepEqual(c.points.slice(0, 3).map((p) => [p.id, p.step, p.verified_speedup, p.claimed_speedup, p.verdict]),
      [["O:c:T1", true, 1.3, 1.3, true], ["O:c:T2", true, 2, 2, true], ["O:c:T4", false, null, 3, false]]);
    assert.deepEqual(Object.keys(c.points[0]).sort(), [
      "agent_model", "author", "author_tier", "claimed_speedup", "created_at", "decision", "id", "run_id", "soft_min_eff", "state", "step", "title",
      "trial_id", "verdict", "verified_speedup",
    ]);
    assert.equal(c.points[0].title, "x".repeat(140));
    const last = (await reqJson(env, "GET", `/api/lanes/O/chart?limit=5000&after=${encodeURIComponent(c.next_after)}`)).json;
    assert.deepEqual([last.points.length, last.limit, last.next_after], [202, 1000, null]);
    assert.equal((await reqJson(env, "GET", "/api/lanes/O/chart?after=nonsense")).json.error, "invalid_after");
    const none = (await reqJson(env, "GET", "/api/lanes/Z9/chart")).json;
    assert.deepEqual([none.points, none.total, none.next_after, none.posterior_frontier], [[], 0, null, false]);
    assert.equal((await reqJson(env, "GET", "/api/lanes/A-1/chart")).json.error, "invalid_identifier");
    const keys = [];
    env.CACHE = { match: async () => undefined, put: async (k) => void keys.push(typeof k === "string" ? k : k.url) };
    await reqJson(env, "GET", "/api/lanes/O/chart?limit=10&junk=1&after=x%7Cy");
    assert.deepEqual(keys, ["https://flywheel.test/api/lanes/O/chart?after=x%7Cy&limit=10"]);
  });

  it("/api/nodes?step=1: served by the step indexes, exact counts, and q searches every step", async () => {
    const { env, sqlite } = makeEnv();
    seedTrials(sqlite, [
      { id: "O:s:T1", decision: "keep", soft_min_eff: 0.0013, created_at: ts(1), hypothesis: "needle in the haystack" },
      { id: "O:s:T2", decision: "keep", soft_min_eff: 0.002, created_at: ts(2) },
      { id: "C1:s:T1", decision: "keep", soft_min_eff: 0.0013, created_at: ts(3), hypothesis: "needle too" },
      ...Array.from({ length: 2500 }, (_, i) => ({ id: `O:n:T${i}`, hypothesis: "needle", soft_min_eff: 0.001, created_at: ts(10 + i) })),
    ], { gate: true });
    const all = (await reqJson(env, "GET", "/api/nodes?step=1")).json;
    assert.deepEqual([all.nodes.map((n) => n.id), all.count, all.count_capped], [["C1:s:T1", "O:s:T2", "O:s:T1"], 3, false]);
    assert.ok(all.nodes.every((n) => n.frontier_step === true && n.standard === true && n.score_status === "passed"));
    const lane = (await reqJson(env, "GET", "/api/nodes?lane=O&step=1")).json;
    assert.deepEqual([lane.nodes.map((n) => n.id), lane.count], [["O:s:T2", "O:s:T1"], 2]);
    const q = (await reqJson(env, "GET", "/api/nodes?lane=O&step=1&q=needle")).json;
    assert.deepEqual([q.nodes.map((n) => n.id), q.count, q.window_truncated], [["O:s:T1"], 1, false]);
  });

  it("the server sets created_at: contributors cannot backdate a trial, maintainers must send a date", async () => {
    const { env, sqlite } = makeEnv({ apiKey: "root-admin-secret" });
    const carol = (await reqJson(env, "POST", "/api/admin/keys", { handle: "carol", role: "contributor" }, ADMIN)).json.token;
    await reqJson(env, "POST", "/api/nodes", verifiedTrial("O:r:T1", { verified_speedup: 1.3, created_at: ts(10) }), ADMIN);
    const t0 = Date.now();
    const back = await reqJson(env, "POST", "/api/nodes", trial("O:c:T1", { claimed_speedup: 2, created_at: "2000-01-01T00:00:00Z" }), bearer(carol));
    assert.equal(back.status, 201);
    const at = Date.parse(back.json.node.created_at);
    assert.ok(at >= t0 - 1000 && at <= Date.now() + 1000, back.json.node.created_at);
    passGate(sqlite, ["O:c:T1"]); // a verifier's verdict: carol cannot post one herself
    assert.deepEqual(steps(sqlite), ["O:r:T1", "O:c:T1"]);
    const again = await reqJson(env, "POST", "/api/nodes", trial("O:c:T1", { claimed_speedup: 2, created_at: "1999-01-01T00:00:00Z" }), bearer(carol));
    assert.equal(again.json.node.created_at, back.json.node.created_at);
    const seeded = await reqJson(env, "POST", "/api/nodes", trial("O:r:T0", { created_at: "2026-01-01T01:00:00+01:00" }), ADMIN);
    assert.equal(seeded.json.node.created_at, "2026-01-01T00:00:00.000Z");
    const bad = await reqJson(env, "POST", "/api/nodes", trial("O:r:T9", { created_at: "next tuesday" }), ADMIN);
    assert.deepEqual([bad.status, bad.json.error], [400, "invalid_created_at"]);
    assertConsistent(sqlite, "created_at");
  });

  it("the verification queue lists and leases only trials on the release yardstick now", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const dave = (await reqJson(env, "POST", "/api/admin/keys", { handle: "dave", role: "contributor" }, ADMIN)).json.token;
    const post = (id, extra) => reqJson(env, "POST", "/api/nodes", trial(id, { source: `# ${id}\n`, author: "erin", ...extra }), ADMIN);
    assert.equal((await post("O:q:T1")).json.verify_queued, true);
    // Re-posted as exploratory while queued: the queue row stays, but the trial is not leasable.
    await post("O:q:T1", { yardstick: null });
    // An exploratory trial sent for replication by hand is queued, but never leasable either.
    await post("O:q:T2", { yardstick: null });
    await reqJson(env, "POST", `/api/nodes/${encodeURIComponent("O:q:T2")}/state`, { state: "needs-replication" }, ADMIN);
    // Lane S trials are never queued for the posterior verifier.
    assert.equal((await post("S:q:T1")).json.verify_queued, false);
    const queue = (await reqJson(env, "GET", "/api/verify/queue?status=all")).json;
    assert.deepEqual([queue.items, queue.count], [[], 0]);
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", {}, bearer(dave))).json.error, "queue_empty");
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", { node_id: "O:q:T2" }, bearer(dave))).status, 409);
    await post("O:q:T1");
    const items = (await reqJson(env, "GET", "/api/verify/queue")).json.items;
    assert.deepEqual(items.map((i) => [i.node_id, i.node.yardstick]), [["O:q:T1", Y]]);
    assert.equal((await reqJson(env, "POST", "/api/verify/claim", {}, bearer(dave))).json.lease.node_id, "O:q:T1");
  });

  it("/api/health and /api/overview expose the release", async () => {
    const { env } = makeEnv();
    const h = (await reqJson(env, "GET", "/api/health")).json;
    assert.deepEqual({ ...h, nodes: undefined, active_claims: undefined, lanes: undefined, ok: undefined }, { ...V2_HEALTH, nodes: undefined, active_claims: undefined, lanes: undefined, ok: undefined });
    const o = (await reqJson(env, "GET", "/api/overview")).json;
    assert.deepEqual([o.real_gate, o.yardstick, o.v2_lanes, o.v2_algo_lanes], [REAL_GATE.id, Y, ["O", "C1", "C2", "C3", "S"], ["O", "C1", "C2", "C3"]]);
    assert.deepEqual(o.lanes.map((l) => [l.lane, l.trials, l.frontier]), [["O", 0, null], ["C1", 0, null], ["C2", 0, null], ["C3", 0, null], ["S", 0, null]]);
  });
});
