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

    // Posterior mismatch between primary_score and s_standard rejected on runged suite
    const badPost = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:bad:post",
        suite: "stan_core",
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

    // Amortized with incompatible workload rejected
    const badRep = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:bad:amort",
        arena: "amortized",
        output_contract: "distribution",
        access_contract: "blackbox",
        workload: "single",
        suite: "core",
      }),
      ADMIN
    );
    assert.equal(badRep.status, 400);
    assert.equal(badRep.json.error, "incompatible_contract");

    // SBI with non-simulator access_contract rejected (must be strictly likelihood-free)
    const badSbi = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:bad:sbi",
        arena: "sbi",
        output_contract: "distribution",
        access_contract: "blackbox",
        workload: "repeated(1000)",
        suite: "core",
      }),
      ADMIN
    );
    assert.equal(badSbi.status, 400);
    assert.equal(badSbi.json.error, "incompatible_contract");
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

  it("never pools incompatible suites into one rank, separates negative controls, and sorts amortized/sbi ASC", async () => {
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

    // Amortized sorts ASC (lower Energy Score is better)
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:amort:good",
        arena: "amortized",
        output_contract: "distribution",
        access_contract: "blackbox",
        workload: "repeated(1000)",
        suite: "core",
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
        id: "sub:amort:slow",
        arena: "amortized",
        output_contract: "distribution",
        access_contract: "blackbox",
        workload: "repeated(1000)",
        suite: "core",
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

    const repLb = await reqJson(env, "GET", "/api/leaderboard?arena=amortized&profile=cpu-1&suite=core");
    assert.equal(repLb.status, 200);
    assert.equal(repLb.json.submissions[0].method, "amortized_npe");
    assert.equal(repLb.json.submissions[1].method, "slow_baseline");
  });

  it("initializes frontier bar from baselines, allows >=20% wall-time speedups at 1.000, hides 0.000 leaders, tracks claimed_count, and excludes snap:* from contributors", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // 1. Baseline-initialized frontier bar on ASC arena (sbi):
    // Stronger baseline (0.12) prevents a weaker contender (0.25) from getting frontier_step=true.
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "snap:sbi:cpu-1:core:bayesflow2",
        arena: "sbi",
        output_contract: "distribution",
        access_contract: "simulator",
        workload: "repeated(1000)",
        suite: "core",
        method: "bayesflow2_coupling_flow",
        role: "baseline",
        author: "apin-baseline",
        state: "verified",
        primary_score: 0.12,
        wall_s_median: 1.0,
        created_at: "2026-12-01T00:00:00Z",
      }),
      ADMIN
    );
    const weakerRep = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "snap:sbi:cpu-1:core:weak_npe",
        arena: "sbi",
        output_contract: "distribution",
        access_contract: "simulator",
        workload: "repeated(1000)",
        suite: "core",
        method: "amortized_npe",
        role: "contender",
        author: "apin-baseline",
        state: "verified",
        primary_score: 0.25,
        wall_s_median: 0.05,
        created_at: "2026-12-01T00:01:00Z",
      }),
      ADMIN
    );
    assert.equal(weakerRep.status, 201);
    assert.equal(weakerRep.json.submission.frontier_step, false);

    // 2. First saturation (0.99 -> 1.00) and saturated 1.000 wall-time speedup (>=20% faster) advance frontier on optimum:
    const nearSat = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:opt:near",
        arena: "optimum",
        output_contract: "optimum",
        suite: "nonconvex_certified",
        method: "opt_v0",
        role: "contender",
        state: "verified",
        s_standard: 0.99,
        primary_score: 0.99,
        wall_s_median: 1.0,
        created_at: "2026-12-01T00:00:00Z",
      }),
      ADMIN
    );
    assert.equal(nearSat.status, 201);
    assert.equal(nearSat.json.submission.frontier_step, true);

    const firstSat = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:opt:base",
        arena: "optimum",
        output_contract: "optimum",
        suite: "nonconvex_certified",
        method: "opt_v1",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
        wall_s_median: 0.8,
        created_at: "2026-12-01T00:00:30Z",
      }),
      ADMIN
    );
    assert.equal(firstSat.status, 201);
    assert.equal(firstSat.json.submission.frontier_step, true);

    const tinySpeedup = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:opt:marginal",
        arena: "optimum",
        output_contract: "optimum",
        suite: "nonconvex_certified",
        method: "opt_v2",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
        wall_s_median: 0.72, // only 10% faster (<20%)
        created_at: "2026-12-01T00:01:00Z",
      }),
      ADMIN
    );
    assert.equal(tinySpeedup.json.submission.frontier_step, false);

    const bigSpeedup = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:opt:fast",
        arena: "optimum",
        output_contract: "optimum",
        suite: "nonconvex_certified",
        method: "opt_v3",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
        wall_s_median: 0.4, // 50% faster (>=20%)
        created_at: "2026-12-01T00:02:00Z",
      }),
      ADMIN
    );
    assert.equal(bigSpeedup.json.submission.frontier_step, true);

    // 3. All-zero verified submissions on desc arena must NOT be crowned leader in /api/overview:
    const gpuPost = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "snap:posterior:gpu-T4:gpu_t4:zero_run",
        arena: "posterior",
        hardware_profile: "gpu-T4",
        suite: "gpu_t4",
        method: "zero_contender",
        role: "contender",
        author: "apin-baseline",
        state: "verified",
        timing_mode: "cold",
        s_standard: 0.0,
        primary_score: 0.0,
        wall_s_median: 5.0,
        metrics: { timing_mode: "cold", fp64_diff_passed: true },
      }),
      ADMIN
    );
    assert.equal(gpuPost.status, 201, JSON.stringify(gpuPost.json));
    const ov = await reqJson(env, "GET", "/api/overview");
    assert.equal(ov.status, 200);
    const gpuView = ov.json.views.find(
      (v) => v.arena === "posterior" && v.hardware_profile === "gpu-T4" && v.suite === "gpu_t4"
    );
    assert.ok(gpuView);
    assert.equal(gpuView.leader, null);

    // 4. snap:* baseline rows do not inflate contributors; non-admin cannot post role='baseline';
    // real contributor submission increments contributors and claimed-only suites stay visible in grouped leaderboard:
    const aliceTok = await mintKey(env, "alice");
    const baselineAttempt = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:posterior:alice:fakebase",
        arena: "posterior",
        hardware_profile: "cpu-1",
        suite: "frontier",
        method: "alice_fake_sota",
        role: "baseline",
        claimed_primary_score: 0.99,
      }),
      bearer(aliceTok)
    );
    assert.equal(baselineAttempt.status, 403);
    assert.equal(baselineAttempt.json.error, "admin_only_role");

    const ovBefore = await reqJson(env, "GET", "/api/overview");
    const contributorsBefore = ovBefore.json.totals.contributors;
    const claimed = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:posterior:alice:1",
        arena: "posterior",
        hardware_profile: "cpu-1",
        suite: "frontier",
        method: "alice_smc",
        claimed_primary_score: 0.72,
      }),
      bearer(aliceTok)
    );
    assert.equal(claimed.status, 201);
    const ovAfter = await reqJson(env, "GET", "/api/overview");
    assert.equal(ovAfter.json.totals.contributors, contributorsBefore + 1);

    const lbSingle = await reqJson(env, "GET", "/api/leaderboard?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(lbSingle.status, 200);
    assert.equal(lbSingle.json.claimed_count, 1);

    const lbGrouped = await reqJson(env, "GET", "/api/leaderboard?arena=posterior&profile=cpu-1");
    assert.equal(lbGrouped.status, 200);
    assert.equal(lbGrouped.json.claimed_count, 1);
    const claimedOnlyGroup = lbGrouped.json.groups.find((g) => g.suite === "frontier");
    assert.ok(claimedOnlyGroup);
    assert.equal(claimedOnlyGroup.claimed_count, 1);

    // 5. Simultaneous created_at batch awards at most one frontier_step (best performer, independent of alphabetical ID)
    const simA = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:pde:a_slow",
        arena: "pde",
        output_contract: "pde_solution",
        suite: "highd_forward",
        method: "a_slow_pde",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
        wall_s_median: 0.064,
        created_at: "2026-12-05T00:00:00Z",
      }),
      ADMIN
    );
    assert.equal(simA.status, 201);
    const simB = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:pde:b_fast",
        arena: "pde",
        output_contract: "pde_solution",
        suite: "highd_forward",
        method: "b_fast_pde",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
        wall_s_median: 0.0045,
        created_at: "2026-12-05T00:00:00Z",
      }),
      ADMIN
    );
    assert.equal(simB.status, 201);
    const pdeProg = await reqJson(env, "GET", "/api/progression?arena=pde&profile=cpu-1&suite=highd_forward");
    assert.equal(pdeProg.status, 200);
    assert.equal(pdeProg.json.steps, 1);
    const pdeStepIds = pdeProg.json.points.filter((p) => p.step).map((p) => p.id);
    assert.deepEqual(pdeStepIds, ["sub:pde:b_fast"]);

    // 5b. Simultaneous batch never lets a higher-precision non-qualifying run suppress a qualifying speedup,
    // and POST /api/admin/recompute-frontiers recomputes all views canonically.
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:ev:base100",
        arena: "evidence",
        output_contract: "evidence",
        suite: "core",
        method: "ev_base",
        role: "baseline",
        state: "verified",
        s_standard: 1.0,
        primary_score: 1.0,
        wall_s_median: 1.0,
        created_at: "2026-12-01T00:00:00Z",
      }),
      ADMIN
    );
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:ev:hi_prec_slow",
        arena: "evidence",
        output_contract: "evidence",
        suite: "core",
        method: "ev_slow",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        s_precision: 1.0,
        primary_score: 1.0,
        wall_s_median: 0.9, // only 10% faster -> does not qualify
        created_at: "2026-12-02T00:00:00Z",
      }),
      ADMIN
    );
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:ev:lo_prec_fast",
        arena: "evidence",
        output_contract: "evidence",
        suite: "core",
        method: "ev_fast",
        role: "contender",
        state: "verified",
        s_standard: 1.0,
        s_precision: 0.5,
        primary_score: 1.0,
        wall_s_median: 0.5, // 50% faster -> qualifies!
        created_at: "2026-12-02T00:00:00Z",
      }),
      ADMIN
    );
    const evProg = await reqJson(env, "GET", "/api/progression?arena=evidence&profile=cpu-1&suite=core");
    assert.deepEqual(
      evProg.json.points.filter((p) => p.step).map((p) => p.id),
      ["sub:ev:lo_prec_fast"]
    );
    const recomp = await reqJson(env, "POST", "/api/admin/recompute-frontiers", {}, ADMIN);
    assert.equal(recomp.status, 200);
    assert.equal(recomp.json.ok, true);
    assert.ok(recomp.json.recomputed_views >= 4);
  });

  it("publishes self-reported scores immediately without verification below frontier, and queues frontier or niche record claims", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "sims1253", "contributor");

    // Seed verified frontier leader at 0.240 overall (0.230 on 12 public cases, funnel niche = 0.200)
    const seedRes = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "snap:posterior:cpu-1:frontier:cascade_sota_rs",
        method: "cascade_sota_rs",
        role: "contender",
        state: "verified",
        primary_score: 0.240,
        s_standard: 0.722,
        wall_s_median: 0.45,
        metrics: {
          open_ended: { public_open_score: 0.230, holdout_open_score: 0.260 },
          cases: [{ case_id: "exact_funnel_10d", open_score: 0.200 }],
        },
        source: "fn main() {}\n",
      }),
      ADMIN
    );
    assert.equal(seedRes.status, 201, JSON.stringify(seedRes.json));

    // 1. Self-reported submission below frontier (0.180 < 0.230, funnel 0.210 < 0.200 + 0.03):
    // accepted immediately, NOT queued in verify_queue, and visible on /api/progression!
    const below = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:selective:below",
        method: "solid_non_frontier_v1",
        agent_harness: "codex",
        agent_model: "gpt-5.4",
        claimed_primary_score: 0.180,
        claimed_metrics: {
          open_ended: { public_open_score: 0.180 },
          cases: [{ case_id: "exact_funnel_10d", open_score: 0.210 }],
        },
        source: "def solve_below(oracle, budget, rng):\n    return {'draws': [1]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(below.status, 201, JSON.stringify(below.json));
    assert.equal(below.json.verify_queued, false);
    assert.equal(below.json.verify_reason, "below_frontier");
    assert.equal(below.json.submission.state, "claimed");
    assert.equal(below.json.submission.author, "sims1253");
    assert.equal(below.json.submission.agent_harness, "codex");
    assert.equal(below.json.submission.agent_model, "gpt-5.4");

    const q1 = await reqJson(env, "GET", "/api/verify/queue?status=queued");
    assert.equal(q1.json.items.length, 0);

    const prog = await reqJson(env, "GET", "/api/progression?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(prog.status, 200);
    const belowPt = prog.json.points.find((p) => p.id === "sub:selective:below");
    assert.ok(belowPt, "self-reported point should appear immediately in progression");
    assert.equal(belowPt.claimed_primary_score, 0.180);
    assert.equal(belowPt.step, false);

    // 2. Submission beating the 12-case public score (0.235 > 0.230) queues for frontier verification!
    const abovePub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:selective:frontier",
        method: "frontier_challenger_v1",
        claimed_primary_score: 0.235,
        source: "def solve_frontier(oracle, budget, rng):\n    return {'draws': [2]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(abovePub.status, 201, JSON.stringify(abovePub.json));
    assert.equal(abovePub.json.verify_queued, true);
    assert.equal(abovePub.json.verify_reason, "frontier_claim");

    // 3. Submission below global frontier (0.150) that sets a MAP-Elites niche record (+0.03) also queues!
    const nicheWin = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:selective:niche",
        method: "funnel_specialist_v1",
        claimed_primary_score: 0.150,
        claimed_metrics: {
          cases: [{ case_id: "exact_funnel_10d", open_score: 0.250 }],
        },
        source: "def solve_niche(oracle, budget, rng):\n    return {'draws': [3]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(nicheWin.status, 201, JSON.stringify(nicheWin.json));
    assert.equal(nicheWin.json.verify_queued, true);
    assert.equal(nicheWin.json.verify_reason, "niche_record_claim");

    const q2 = await reqJson(env, "GET", "/api/verify/queue?status=queued");
    assert.deepEqual(
      q2.json.items.map((i) => i.submission_id).sort(),
      ["sub:selective:frontier", "sub:selective:niche"]
    );
  });
});
