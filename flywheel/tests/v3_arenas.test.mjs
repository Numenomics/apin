import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import { createD1Shim, makeEnv, reqJson } from "./helpers.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.resolve(__dirname, "../public");

async function mintContributor(env, handle, role = "contributor") {
  const res = await reqJson(
    env,
    "POST",
    "/api/admin/keys",
    { handle, role, hourly_limit: 120 },
    { Authorization: "Bearer admin-secret" }
  );
  assert.equal(res.status, 201);
  return res.json.token;
}

function sampleRun(overrides = {}) {
  return {
    id: "v3:test:run1",
    arena: "posterior",
    output_contract: "distribution",
    access_contract: "blackbox",
    workload: "single",
    hardware_profile: "cpu-1",
    suite: "frontier",
    method: "bayessort",
    agent_model: "claude-opus-5-5",
    language: "Python",
    s_exploratory: 0.75,
    s_standard: 0.625,
    s_precision: 0.0,
    primary_score: 0.625,
    wall_s_median: 0.03,
    evals_median: 1200,
    metrics: {
      budgets_s: { b_fast: 0.25, b_std: 1.0, b_high: 5.0 },
      cases: [{ case: "exact_bimodal_2d", mean_err: 0.045 }],
    },
    release_id: "v3-arena-v1",
    ...overrides,
  };
}

describe("apin v3 arenas (migration 0010, REST API, MCP, static assets)", () => {
  it("applies migration 0010_v3_arenas.sql cleanly with expected table and indexes", () => {
    const { sqlite } = createD1Shim();
    const tables = sqlite
      .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='v3_runs'")
      .all();
    assert.equal(tables.length, 1);

    const indexes = sqlite
      .prepare("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='v3_runs'")
      .all()
      .map((r) => r.name);
    assert.ok(indexes.includes("idx_v3_runs_board"));
    assert.ok(indexes.includes("idx_v3_runs_view"));
    assert.ok(indexes.includes("idx_v3_runs_author"));
  });

  it("enforces auth, validation, 16 KiB metrics cap, and verifier-owned fields on POST /api/v3/runs", async () => {
    const { env } = makeEnv({ apiKey: "admin-secret" });
    const aliceToken = await mintContributor(env, "alice", "contributor");
    const bobToken = await mintContributor(env, "bob", "contributor");

    // Unauthenticated rejected
    const noAuth = await reqJson(env, "POST", "/api/v3/runs", sampleRun());
    assert.equal(noAuth.status, 401);

    // Contributor cannot set verifier-owned fields
    const spoofProv = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ provenance: "verified", verified_by: "alice" }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(spoofProv.status, 403);
    assert.equal(spoofProv.json.error, "verifier_owned_fields");
    assert.deepEqual(spoofProv.json.fields.sort(), ["provenance", "verified_by"]);

    // Invalid arena / workload / score bounds
    const badArena = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ arena: "invalid_arena" }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(badArena.status, 400);
    assert.equal(badArena.json.error, "invalid_arena");

    const badWorkload = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ workload: "repeated(0)" }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(badWorkload.status, 400);
    assert.equal(badWorkload.json.error, "invalid_workload");

    const badScore = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ s_standard: 1.5 }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(badScore.status, 400);
    assert.equal(badScore.json.error, "invalid_score_range");

    // Slice 5: multifidelity access contract persists through SQLite storage (migration 0011)
    const mfOk = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({
        id: "v3:test:mf1",
        access_contract: "multifidelity",
        suite: "sciml_frontier",
        method: "multifidelity_delayed_acceptance",
      }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(mfOk.status, 201);
    assert.equal(mfOk.json.run.access_contract, "multifidelity");

    // Slice 6: optimum and pde arenas + output contracts persist through migration 0012
    const optOk = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({
        id: "v3:test:opt1",
        arena: "optimum",
        output_contract: "optimum",
        access_contract: "blackbox",
        suite: "nonconvex_certified",
        method: "annealed_tunneling_opt",
        s_standard: 1.0,
        primary_score: 1.0,
      }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(optOk.status, 201);
    assert.equal(optOk.json.run.arena, "optimum");
    assert.equal(optOk.json.run.output_contract, "optimum");

    const pdeOk = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({
        id: "v3:test:pde1",
        arena: "pde",
        output_contract: "pde_solution",
        access_contract: "whitebox",
        suite: "highd_forward",
        method: "low_rank_spectral_pde",
        s_standard: 1.0,
        primary_score: 1.0,
      }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(pdeOk.status, 201);
    assert.equal(pdeOk.json.run.arena, "pde");
    assert.equal(pdeOk.json.run.output_contract, "pde_solution");

    // S6: primary_score must equal s_standard in [0, 1] on optimum and pde
    const inflatedOpt = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({
        id: "v3:test:opt_bad",
        arena: "optimum",
        output_contract: "optimum",
        s_standard: 0.5,
        primary_score: 99.0,
      }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(inflatedOpt.status, 400);
    assert.equal(inflatedOpt.json.error, "invalid_primary_score");

    const missingStdPde = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({
        id: "v3:test:pde_bad",
        arena: "pde",
        output_contract: "pde_solution",
        s_standard: null,
        primary_score: 1.0,
      }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(missingStdPde.status, 400);
    assert.equal(missingStdPde.json.error, "invalid_primary_score");

    // S6: verify path also rejects mismatched primary_score and derives primary_score from s_standard
    const badVerifyOpt = await reqJson(
      env,
      "POST",
      "/api/v3/runs/v3%3Atest%3Aopt1/verify",
      { s_standard: 0.75, primary_score: 2.0 },
      { Authorization: `Bearer ${bobToken}` }
    );
    assert.equal(badVerifyOpt.status, 400);
    assert.equal(badVerifyOpt.json.error, "invalid_primary_score");

    const okVerifyOpt = await reqJson(
      env,
      "POST",
      "/api/v3/runs/v3%3Atest%3Aopt1/verify",
      { s_standard: 0.75 },
      { Authorization: `Bearer ${bobToken}` }
    );
    assert.equal(okVerifyOpt.status, 200);
    assert.equal(okVerifyOpt.json.run.primary_score, 0.75);
    assert.equal(okVerifyOpt.json.run.s_standard, 0.75);

    const badOptContract = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ arena: "optimum", output_contract: "pde_solution", workload: "single" }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(badOptContract.status, 400);
    assert.equal(badOptContract.json.error, "incompatible_contract");

    // Incompatible (arena, output_contract, workload) rejected (S4)
    const badContract = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ arena: "evidence", output_contract: "distribution", workload: "single" }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(badContract.status, 400);
    assert.equal(badContract.json.error, "incompatible_contract");

    // Reserved snap: prefix rejected for contributors (S3)
    const reservedSnap = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ id: "snap:posterior:cpu-1:frontier:bayessort" }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(reservedSnap.status, 400);
    assert.equal(reservedSnap.json.error, "reserved_id_prefix");

    // Oversized metrics (> 16 KiB)
    const bigMetrics = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ metrics: { blob: "x".repeat(17 * 1024) } }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(bigMetrics.status, 413);
    assert.equal(bigMetrics.json.error, "payload_too_large");

    // Valid contributor post -> 201 claimed
    const created = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun(),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(created.status, 201);
    assert.equal(created.json.created, true);
    assert.equal(created.json.run.provenance, "claimed");
    assert.equal(created.json.run.author, "alice");
    assert.deepEqual(created.json.run.metrics.cases, [{ case: "exact_bimodal_2d", mean_err: 0.045 }]);

    // Another author cannot overwrite alice's run
    const hijacked = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ primary_score: 0.99 }),
      { Authorization: `Bearer ${bobToken}` }
    );
    assert.equal(hijacked.status, 403);
    assert.equal(hijacked.json.error, "forbidden_run_owner");
  });

  it("enforces anti-self-verification and contributor promotion on POST /api/v3/runs/:id/verify", async () => {
    const { env } = makeEnv({ apiKey: "admin-secret" });
    const aliceToken = await mintContributor(env, "alice", "contributor");
    const bobToken = await mintContributor(env, "bob", "contributor");
    const provToken = await mintContributor(env, "newbie", "provisional");

    const posted = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ id: "v3:verify:1", primary_score: 0.5 }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(posted.status, 201);

    // Provisional token cannot verify
    const provVerify = await reqJson(
      env,
      "POST",
      "/api/v3/runs/v3%3Averify%3A1/verify",
      {},
      { Authorization: `Bearer ${provToken}` }
    );
    assert.equal(provVerify.status, 403);
    assert.equal(provVerify.json.error, "forbidden_tier");

    // Self-verification blocked
    const selfVerify = await reqJson(
      env,
      "POST",
      "/api/v3/runs/v3%3Averify%3A1/verify",
      {},
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(selfVerify.status, 403);
    assert.equal(selfVerify.json.error, "forbidden_self_verification");

    // Independent contributor verifies with updated score
    const verified = await reqJson(
      env,
      "POST",
      "/api/v3/runs/v3%3Averify%3A1/verify",
      { primary_score: 0.625, s_standard: 0.625, metrics: { verified_note: "reproduced" } },
      { Authorization: `Bearer ${bobToken}` }
    );
    assert.equal(verified.status, 200);
    assert.equal(verified.json.run.provenance, "verified");
    assert.equal(verified.json.run.verified_by, "bob");
    assert.ok(verified.json.run.verified_at);
    assert.equal(verified.json.run.primary_score, 0.625);
    assert.equal(verified.json.run.metrics.verified_note, "reproduced");

    // Verified run is locked against author re-post
    const relock = await reqJson(
      env,
      "POST",
      "/api/v3/runs",
      sampleRun({ id: "v3:verify:1", primary_score: 0.99 }),
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(relock.status, 409);
    assert.equal(relock.json.error, "run_locked");
  });

  it("serves GET /api/v3/overview, /api/v3/leaderboard filtering & arena-appropriate ordering, and /api/v3/runs/:id", async () => {
    const { env } = makeEnv({ apiKey: "admin-secret" });
    const adminAuth = { Authorization: "Bearer admin-secret" };

    // Seed posterior (DESC) + repeated (ASC) + claimed run
    await reqJson(env, "POST", "/api/v3/runs", sampleRun({
      id: "v3:post:low", arena: "posterior", hardware_profile: "cpu-1", suite: "frontier",
      method: "single_chain_hmc", primary_score: 0.25, provenance: "verified",
    }), adminAuth);
    await reqJson(env, "POST", "/api/v3/runs", sampleRun({
      id: "v3:post:high", arena: "posterior", hardware_profile: "cpu-1", suite: "frontier",
      method: "bayessort", primary_score: 0.625, provenance: "verified",
    }), adminAuth);
    await reqJson(env, "POST", "/api/v3/runs", sampleRun({
      id: "v3:post:claimed", arena: "posterior", hardware_profile: "cpu-1", suite: "frontier",
      method: "unverified_fast", primary_score: 0.9, provenance: "claimed",
    }), adminAuth);
    await reqJson(env, "POST", "/api/v3/runs", sampleRun({
      id: "v3:rep:prior", arena: "repeated", output_contract: "distribution", access_contract: "simulator",
      workload: "repeated(1000)", hardware_profile: "cpu-1", suite: "sbi",
      method: "prior_only_control", primary_score: 0.9195, s_exploratory: null, s_standard: null, s_precision: null,
      provenance: "verified",
    }), adminAuth);
    await reqJson(env, "POST", "/api/v3/runs", sampleRun({
      id: "v3:rep:npe", arena: "repeated", output_contract: "distribution", access_contract: "simulator",
      workload: "repeated(1000)", hardware_profile: "cpu-1", suite: "sbi",
      method: "amortized_npe", primary_score: 0.3793, s_exploratory: null, s_standard: null, s_precision: null,
      provenance: "verified",
    }), adminAuth);

    // Posterior verified-only leaderboard: DESC order, excludes claimed
    const postBoard = await reqJson(env, "GET", "/api/v3/leaderboard?arena=posterior&profile=cpu-1&suite=frontier&provenance=verified");
    assert.equal(postBoard.status, 200);
    assert.equal(postBoard.json.ranking.direction, "desc");
    assert.deepEqual(postBoard.json.runs.map((r) => r.method), ["bayessort", "single_chain_hmc"]);
    assert.deepEqual(postBoard.json.runs.map((r) => r.rank), [1, 2]);

    // Posterior with provenance=all includes claimed at top
    const postAll = await reqJson(env, "GET", "/api/v3/leaderboard?arena=posterior&provenance=all");
    assert.equal(postAll.status, 200);
    assert.equal(postAll.json.runs[0].method, "unverified_fast");

    // Repeated leaderboard: ASC order (lower Energy Score first)
    const repBoard = await reqJson(env, "GET", "/api/v3/leaderboard?arena=repeated&profile=cpu-1");
    assert.equal(repBoard.status, 200);
    assert.equal(repBoard.json.ranking.direction, "asc");
    assert.deepEqual(repBoard.json.runs.map((r) => r.method), ["amortized_npe", "prior_only_control"]);

    // Unfiltered leaderboard never pools profiles or incompatible arenas into a shared rank (S1)
    await reqJson(env, "POST", "/api/v3/runs", sampleRun({
      id: "v3:post:gpu", arena: "posterior", hardware_profile: "gpu-T4", suite: "gpu",
      method: "jax_hmc", primary_score: 0.5, provenance: "verified",
    }), adminAuth);
    const multiBoard = await reqJson(env, "GET", "/api/v3/leaderboard?provenance=verified");
    assert.equal(multiBoard.status, 200);
    assert.equal(multiBoard.json.ranking.direction, "per_view");
    assert.equal(multiBoard.json.groups.length, 3);
    for (const g of multiBoard.json.groups) {
      assert.equal(g.runs[0].rank, 1);
    }
    const repGroup = multiBoard.json.groups.find((g) => g.arena === "repeated");
    assert.deepEqual(repGroup.runs.map((r) => r.method), ["amortized_npe", "prior_only_control"]);

    // Overview counts and views
    const ov = await reqJson(env, "GET", "/api/v3/overview");
    assert.equal(ov.status, 200);
    assert.equal(ov.json.totals.runs, 6);
    assert.equal(ov.json.totals.verified, 5);
    assert.equal(ov.json.totals.claimed, 1);
    assert.equal(ov.json.views.length, 3);

    // Get single run + 404
    const single = await reqJson(env, "GET", "/api/v3/runs/v3%3Apost%3Ahigh");
    assert.equal(single.status, 200);
    assert.equal(single.json.run.method, "bayessort");
    const missing = await reqJson(env, "GET", "/api/v3/runs/does-not-exist");
    assert.equal(missing.status, 404);
  });

  it("exposes v3_overview, v3_leaderboard, and v3_post_run via MCP", async () => {
    const { env } = makeEnv({ apiKey: "admin-secret" });
    const aliceToken = await mintContributor(env, "alice", "contributor");

    // v3_post_run requires Bearer token
    const noAuth = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: "v3_post_run", arguments: sampleRun({ id: "v3:mcp:1" }) },
    });
    assert.equal(noAuth.status, 401);

    // Authenticated v3_post_run succeeds
    const posted = await reqJson(
      env,
      "POST",
      "/api/mcp",
      {
        jsonrpc: "2.0",
        id: 2,
        method: "tools/call",
        params: { name: "v3_post_run", arguments: sampleRun({ id: "v3:mcp:1", method: "mcp_solver" }) },
      },
      { Authorization: `Bearer ${aliceToken}` }
    );
    assert.equal(posted.status, 200);
    assert.equal(posted.json.result.isError, false);
    assert.equal(posted.json.result.structuredContent.run.provenance, "claimed");

    // Public v3_overview and v3_leaderboard work without token
    const ov = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "v3_overview", arguments: {} },
    });
    assert.equal(ov.status, 200);
    assert.equal(ov.json.result.structuredContent.totals.runs, 1);

    const lb = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: { name: "v3_leaderboard", arguments: { arena: "posterior", provenance: "all" } },
    });
    assert.equal(lb.status, 200);
    assert.equal(lb.json.result.structuredContent.runs[0].method, "mcp_solver");
  });

  it("ships valid v3_baseline.json and /arenas/ static HTML/JS assets", () => {
    const baselinePath = path.join(PUBLIC_DIR, "data", "v3_baseline.json");
    const baseline = JSON.parse(fs.readFileSync(baselinePath, "utf8"));
    assert.equal(baseline.schema_version, 1);
    assert.equal(baseline.source, "baseline_snapshot");
    assert.ok(Array.isArray(baseline.runs) && baseline.runs.length >= 20);

    const arenas = new Set(baseline.runs.map((r) => r.arena));
    const profiles = new Set(baseline.runs.map((r) => r.hardware_profile));
    for (const a of ["posterior", "evidence", "repeated", "audit", "optimum", "pde"]) assert.ok(arenas.has(a));
    for (const p of ["cpu-1", "cpu-N", "gpu-T4"]) assert.ok(profiles.has(p));
    for (const r of baseline.runs) {
      assert.equal(r.source, "baseline_snapshot");
      assert.equal(typeof r.primary_score, "number");
    }

    const arenasHtml = fs.readFileSync(path.join(PUBLIC_DIR, "arenas", "index.html"), "utf8");
    const arenasJs = fs.readFileSync(path.join(PUBLIC_DIR, "assets", "arenas.js"), "utf8");
    const siteJs = fs.readFileSync(path.join(PUBLIC_DIR, "assets", "site.js"), "utf8");
    const homeHtml = fs.readFileSync(path.join(PUBLIC_DIR, "index.html"), "utf8");

    assert.ok(arenasHtml.includes("/assets/arenas.js"));
    assert.ok(arenasJs.includes("/data/v3_baseline.json"));
    assert.ok(arenasJs.includes("v3Leaderboard"));
    assert.ok(siteJs.includes('href: "/arenas/"'));
    assert.ok(homeHtml.includes('href="/arenas/"'));
    assert.ok(homeHtml.includes("Numenomics/harlequin"));
  });
});
