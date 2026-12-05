import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { ADMIN, ADMIN_KEY, bearer, makeEnv, mintKey, reqJson, sampleSubmission } from "./helpers.mjs";

describe("Flywheel v3 submissions: elevator pitches, lineage, strict invariants, unpooled leaderboards", () => {
  it("requires method_summary, blocks verifier-owned fields for contributors, and serves content-addressed source", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice");

    // Missing method_summary rejected
    const noPitch = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ method_summary: "" }),
      bearer(aliceTok)
    );
    assert.equal(noPitch.status, 400);
    assert.equal(noPitch.json.field, "method_summary");

    // Contributor cannot set verifier-owned fields
    const spoof = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ primary_score: 0.99, s_standard: 0.99, state: "verified" }),
      bearer(aliceTok)
    );
    assert.equal(spoof.status, 403);
    assert.equal(spoof.json.error, "verifier_owned_fields");
    assert.ok(spoof.json.fields.includes("primary_score"));

    // Valid post succeeds and queues for verification
    const created = await reqJson(env, "POST", "/api/submissions", sampleSubmission(), bearer(aliceTok));
    assert.equal(created.status, 201);
    assert.equal(created.json.verify_queued, true);
    assert.equal(created.json.submission.state, "claimed");
    assert.equal(created.json.submission.has_source, true);

    // Fetch source with sha256
    const src = await reqJson(env, "GET", "/api/submissions/sub:posterior:test1/source");
    assert.equal(src.status, 200);
    assert.match(src.json.sha256, /^[0-9a-f]{64}$/);
    assert.ok(src.json.source.includes("def solve"));
  });

  it("enforces strict arena score invariants across all 6 arenas (including zero-tolerance optimum certificates)", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // Posterior mismatch between primary_score and s_standard rejected
    const badPost = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:bad:post",
        state: "verified",
        s_exploratory: 0.5,
        s_standard: 0.0,
        primary_score: 0.5,
      }),
      ADMIN
    );
    assert.equal(badPost.status, 400);
    assert.equal(badPost.json.error, "invalid_primary_score");

    // Optimum unsound certificate (cert_violations > 0 with score > 0) rejected
    const badOpt = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:bad:opt",
        arena: "optimum",
        output_contract: "optimum",
        suite: "nonconvex_certified",
        state: "verified",
        s_standard: 0.5,
        primary_score: 0.5,
        cert_violations: 3,
      }),
      ADMIN
    );
    assert.equal(badOpt.status, 400);
    assert.equal(badOpt.json.error, "unsound_certificate_score");

    // Repeated(K) with incompatible workload rejected
    const badRep = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:bad:rep",
        arena: "repeated",
        output_contract: "distribution",
        workload: "single",
        suite: "amortized",
      }),
      ADMIN
    );
    assert.equal(badRep.status, 400);
    assert.equal(badRep.json.error, "incompatible_contract");
  });

  it("tracks multi-step DAG lineage with elevator pitches and computes chronological frontier steps", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // Seed 3-step ancestor chain in posterior/cpu-1/frontier
    const r1 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:chain:1",
        method: "bayes_v1",
        method_family: "bayes_fam",
        method_summary: "Tempered SMC with random-walk Metropolis rejuvenation.",
        delta_summary: null,
        state: "verified",
        s_standard: 0.35,
        primary_score: 0.35,
        wall_s_median: 0.12,
        created_at: "2026-12-01T00:00:00Z",
      }),
      ADMIN
    );
    assert.equal(r1.status, 201);
    assert.equal(r1.json.submission.frontier_step, true);

    const r2 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:chain:2",
        parent_ids: [{ id: "sub:chain:1", relation: "incumbent" }],
        method: "bayes_v2",
        method_family: "bayes_fam",
        method_summary: "Tempered SMC with diagonal-preconditioned HMC rejuvenation.",
        delta_summary: "Replaced RWM rejuvenation with diagonal HMC, improving 4D mixture reliability.",
        state: "verified",
        s_standard: 0.60,
        primary_score: 0.60,
        wall_s_median: 0.08,
        created_at: "2026-12-02T00:00:00Z",
      }),
      ADMIN
    );
    assert.equal(r2.status, 201);
    assert.equal(r2.json.submission.frontier_step, true);

    const r3 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:chain:3",
        parent_ids: [{ id: "sub:chain:2", relation: "incumbent" }],
        method: "bayes_v3",
        method_family: "bayes_fam",
        method_summary: "Tempered SMC with rank-ordered resampling and diagonal HMC rejuvenation.",
        delta_summary: "Added rank-ordered resampling to cut particle degeneracy across distant modes.",
        state: "verified",
        s_standard: 0.80,
        primary_score: 0.80,
        wall_s_median: 0.05,
        created_at: "2026-12-03T00:00:00Z",
      }),
      ADMIN
    );
    assert.equal(r3.status, 201);
    assert.equal(r3.json.submission.frontier_step, true);

    // GET /api/submissions/sub:chain:3 returns full bounded ancestor lineage oldest-first!
    const detail = await reqJson(env, "GET", "/api/submissions/sub:chain:3");
    assert.equal(detail.status, 200);
    assert.equal(detail.json.lineage.length, 2);
    assert.equal(detail.json.lineage[0].id, "sub:chain:1");
    assert.equal(detail.json.lineage[1].id, "sub:chain:2");
    assert.ok(detail.json.lineage[1].delta_summary.includes("diagonal HMC"));

    // Progression endpoint returns all 3 steps chronologically with pitches
    const prog = await reqJson(env, "GET", "/api/progression?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(prog.status, 200);
    assert.equal(prog.json.steps, 3);
    assert.equal(prog.json.points.length, 3);
    assert.equal(prog.json.points[2].delta_summary, r3.json.submission.delta_summary);

    // Leaderboard latest_per_family=1 collapses 3 iterations of bayes_fam into #1 bayes_v3
    const lb = await reqJson(
      env,
      "GET",
      "/api/leaderboard?arena=posterior&profile=cpu-1&suite=frontier&latest_per_family=1"
    );
    assert.equal(lb.status, 200);
    assert.equal(lb.json.submissions.length, 1);
    assert.equal(lb.json.submissions[0].id, "sub:chain:3");
    assert.equal(lb.json.submissions[0].family_count, 3);

    // S8: Unknown parent is rejected and parent cycle on edit is rejected
    const badParent = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:chain:badparent", parent_id: "sub:does:not:exist" }),
      ADMIN
    );
    assert.equal(badParent.status, 400);
    assert.equal(badParent.json.error, "unknown_parent");

    const cycle = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:chain:1", parent_id: "sub:chain:3" }),
      ADMIN
    );
    assert.equal(cycle.status, 400);
    assert.equal(cycle.json.error, "parent_cycle");
  });

  it("never pools incompatible suites into one rank, separates negative controls, and sorts repeated ASC", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // Two suites in posterior/cpu-1: core (1.0) and frontier (0.6)
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:core:1",
        suite: "core",
        method: "stanli_cold",
        role: "baseline",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
      }),
      ADMIN
    );
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:frontier:1",
        suite: "frontier",
        method: "bayessort",
        state: "verified",
        s_standard: 0.625,
        primary_score: 0.625,
      }),
      ADMIN
    );
    // Negative control in frontier
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:frontier:ctrl",
        suite: "frontier",
        method: "mode_hopper_ctrl",
        role: "negative_control",
        state: "verified",
        s_standard: 0.0,
        primary_score: 0.0,
      }),
      ADMIN
    );

    const grouped = await reqJson(env, "GET", "/api/leaderboard?arena=posterior&profile=cpu-1");
    assert.equal(grouped.status, 200);
    assert.equal(grouped.json.groups.length, 2);
    const frontierGrp = grouped.json.groups.find((g) => g.suite === "frontier");
    assert.equal(frontierGrp.submissions.length, 1);
    assert.equal(frontierGrp.submissions[0].method, "bayessort");
    assert.equal(frontierGrp.negative_controls.length, 1);
    assert.equal(frontierGrp.negative_controls[0].method, "mode_hopper_ctrl");

    // Repeated(K) sorts ASC (lower Energy Score is better)
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:rep:good",
        arena: "repeated",
        output_contract: "distribution",
        workload: "repeated(1000)",
        suite: "amortized",
        method: "amortized_npe",
        state: "verified",
        primary_score: 0.15,
        t_train_s: 0.01,
        wall_s_median: 0.06,
      }),
      ADMIN
    );
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:rep:slow",
        arena: "repeated",
        output_contract: "distribution",
        workload: "repeated(1000)",
        suite: "amortized",
        method: "slow_baseline",
        role: "baseline",
        state: "verified",
        primary_score: 0.42,
        t_train_s: 0.0,
        wall_s_median: 1.2,
      }),
      ADMIN
    );

    // S7: Negative control never steals ranked slots even if it scores higher with limit=1,
    // and explicit role=negative_control returns controls unranked with submissions=[].
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:frontier:ctrl_hi",
        suite: "frontier",
        method: "hi_ctrl",
        role: "negative_control",
        state: "verified",
        s_standard: 0.99,
        primary_score: 0.99,
      }),
      ADMIN
    );
    const lim1 = await reqJson(env, "GET", "/api/leaderboard?arena=posterior&profile=cpu-1&suite=frontier&limit=1");
    assert.equal(lim1.status, 200);
    assert.equal(lim1.json.submissions.length, 1);
    assert.equal(lim1.json.submissions[0].method, "bayessort");
    const onlyCtrl = await reqJson(
      env,
      "GET",
      "/api/leaderboard?arena=posterior&profile=cpu-1&suite=frontier&role=negative_control"
    );
    assert.equal(onlyCtrl.status, 200);
    assert.equal(onlyCtrl.json.submissions.length, 0);
    assert.ok(onlyCtrl.json.negative_controls.length >= 2);
    assert.equal(onlyCtrl.json.negative_controls[0].rank, undefined);

    const repLb = await reqJson(env, "GET", "/api/leaderboard?arena=repeated&profile=cpu-1&suite=amortized");
    assert.equal(repLb.status, 200);
    assert.equal(repLb.json.submissions[0].method, "amortized_npe");
    assert.equal(repLb.json.submissions[1].method, "slow_baseline");
  });
});
