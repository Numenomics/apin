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

