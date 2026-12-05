import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import {
  AsyncLocalStorage,
  DatabaseSync,
  SCHEMA_SQL,
  MIGRATIONS_DIR,
  MIGRATIONS_SQL,
  BACKFILL_SQL,
  GATE_PASS,
  Y,
  PASS_VERDICT,
  V2_HEALTH,
  DEPLOYED_BEFORE_0005,
  createD1Shim,
  d1Over,
  makeEnv,
  reqJson,
  handleRequest,
  REAL_GATE,
  ADMIN,
  bearer,
  fromIp,
  register,
  registerToken,
  trial,
  verifiedTrial,
  speedupOf,
  rawPost,
  streamedPost,
  injectAfter,
  failOn,
  TRIAL_COLUMNS,
  GATE_PASS_ROW,
  seedTrials,
  ts,
  passGate,
} from "./helpers.mjs";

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

