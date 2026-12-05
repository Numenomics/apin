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

