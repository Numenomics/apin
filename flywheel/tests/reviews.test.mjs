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

