import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import {
  __dirname,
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
