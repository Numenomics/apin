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

