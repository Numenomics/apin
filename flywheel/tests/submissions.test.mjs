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

  it("keeps posterior diagnostics independent of the continuous primary score", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    for (const [score, status] of [[-8.01, 400], [-8, 201], [-0.5, 201], [1.8, 201]]) {
      const result = await reqJson(env, "POST", "/api/submissions", sampleSubmission({
        id: `sub:score:${score}`, suite: "frontier", state: "verified", s_standard: 0,
        primary_score: score, source: `# method ${score}`,
      }), ADMIN);
      assert.equal(result.status, status);
    }

    const orphan = await reqJson(env, "POST", "/api/submissions", sampleSubmission({ suite: "unknown" }), ADMIN);
    assert.equal(orphan.json.error, "invalid_challenge_suite");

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
        suite: "sbi_lighthouse",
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
        suite: "sbi_lighthouse",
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
        reliability: "ok",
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
        reliability: "ok",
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
        reliability: "ok",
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

    // Two suites in posterior/cpu-1: funnel (1.0) and frontier (0.6)
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:core:1",
        suite: "frontier_funnel_10d",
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
        suite: "pfn_ppd",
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
        suite: "pfn_ppd",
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

    const repLb = await reqJson(env, "GET", "/api/leaderboard?arena=amortized&profile=cpu-1&suite=pfn_ppd");
    assert.equal(repLb.status, 200);
    assert.equal(repLb.json.submissions[0].method, "amortized_npe");
    assert.equal(repLb.json.submissions[1].method, "slow_baseline");
  });

  it("initializes frontier bar from baselines, hides failed leaders, tracks claimed_count, and excludes snap:* from contributors", async () => {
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
        suite: "sbi_lighthouse",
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
        suite: "sbi_lighthouse",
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

    // A genuine execution failure at the Open Score floor cannot lead.
    const gpuPost = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "snap:posterior:gpu-T4:gpu_t4:zero_run",
        arena: "posterior",
        hardware_profile: "gpu-T4",
        suite: "frontier",
        method: "zero_contender",
        role: "contender",
        author: "apin-baseline",
        state: "verified",
        timing_mode: "cold",
        s_standard: 0.0,
        primary_score: -8.0,
        wall_s_median: 5.0,
        metrics: { timing_mode: "cold", fp64_diff_passed: true },
      }),
      ADMIN
    );
    assert.equal(gpuPost.status, 201, JSON.stringify(gpuPost.json));
    const ov = await reqJson(env, "GET", "/api/overview");
    assert.equal(ov.status, 200);
    const gpuView = ov.json.views.find(
      (v) => v.arena === "posterior" && v.hardware_profile === "gpu-T4" && v.suite === "frontier"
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

    // At most one step per timestamp. Neither a rung nor time breaks an Open Score tie.
    for (const [id, score, precision] of [["base", 1, 1], ["slow", 1.02, 1], ["best", 1.2, 0], ["tie", 1.2, 1]]) {
      const result = await reqJson(env, "POST", "/api/submissions", sampleSubmission({
        id: `sub:sim:${id}`, arena: "posterior", suite: "frontier_bnn_digits", method: id,
        role: id === "base" ? "baseline" : "contender", state: "verified", reliability: "ok", source: `# ${id}`,
        primary_score: score, s_standard: 0, s_precision: precision, wall_s_median: id === "best" ? 5 : 1,
        created_at: "2026-12-05T00:00:00Z",
      }), ADMIN);
      assert.equal(result.status, 201);
    }
    const prog = await reqJson(env, "GET", "/api/progression?arena=posterior&profile=cpu-1&suite=frontier_bnn_digits");
    assert.deepEqual(prog.json.points.filter(p => p.step).map(p => p.id), ["sub:sim:best"]);
    const recomp = await reqJson(env, "POST", "/api/admin/recompute-frontiers", {}, ADMIN);
    assert.equal(recomp.status, 200);
    assert.equal(recomp.json.ok, true);
    assert.ok(recomp.json.recomputed_views >= 4);
  });

  it("publishes self-reported scores immediately without verification below frontier, and queues frontier or niche record claims", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "sims1253", "contributor");

    // Seed verified frontier leader at 0.240 overall (0.230 on 19 public cases, funnel niche = 0.200)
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

    // 2. Submission beating the 19-case public score (0.235 > 0.230) queues for frontier verification!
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

  it("persists RefereeV2 diagnostics + informational E-BFMI, enforces silent_fail/flagged record gate, and archives legacy cpu-N/frontier", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice");
    const bobTok = await mintKey(env, "bob");

    // 1. Legacy posterior/cpu-N/frontier is archived read-only for non-admin contenders; frontier_v08 & frontier_v08_fast are open.
    const archivedLegacy = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:archived:legacy",
        hardware_profile: "cpu-N",
        suite: "frontier",
        method: "legacy_attempt",
        claimed_primary_score: 0.9,
      }),
      bearer(aliceTok)
    );
    assert.equal(archivedLegacy.status, 403);
    assert.equal(archivedLegacy.json.error, "archived_suite");

    const v08Sub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:v08:ok",
        hardware_profile: "cpu-N",
        suite: "frontier_v08",
        method: "v08_contender",
        claimed_primary_score: 0.85,
        source: "def solve_v08(oracle, budget, rng):\n    return {'draws': [10]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(v08Sub.status, 201, JSON.stringify(v08Sub.json));
    assert.equal(v08Sub.json.verify_queued, true);

    const v08FastSub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:v08fast:ok",
        hardware_profile: "cpu-1",
        suite: "frontier_v08_fast",
        method: "v08_fast_contender",
        claimed_primary_score: 0.72,
        source: "def solve_v08_fast(oracle, budget, rng):\n    return {'draws': [11]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(v08FastSub.status, 201, JSON.stringify(v08FastSub.json));

    // 2. Claimed silent_fail/flagged reliability does NOT auto-queue as a frontier record claim.
    const claimedSilent = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:claimed:silent",
        suite: "frontier",
        method: "unconverged_speed_cliff",
        claimed_primary_score: 9.9,
        claimed_metrics: { reliability: "silent_fail" },
        source: "def solve_silent(oracle, budget, rng):\n    return {'draws': [12]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(claimedSilent.status, 201, JSON.stringify(claimedSilent.json));
    assert.equal(claimedSilent.json.verify_queued, false);
    assert.equal(claimedSilent.json.verify_reason, "ineligible_reliability");

    // 3. Official record gate on verified submissions: silent_fail / flagged CANNOT earn frontier_step or MAP-Elites niche record.
    for (const [subId, rel, score] of [
      ["sub:ver:silent", "silent_fail", 2.5],
      ["sub:ver:flagged", "flagged", 2.8],
    ]) {
      const posted = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: subId,
          hardware_profile: "cpu-N",
          suite: "frontier_v08",
          method: subId,
          state: "verified",
          primary_score: score,
          rhat: 1.42,
          ess_bulk: 12.5,
          ess_tail: 8.0,
          divergences: 17,
          diag_clean: 0,
          reliability: rel,
          compile_s: 0.4,
          warmup_s: 1.1,
          sample_s: 2.3,
          ebfmi: 0.19,
          metrics: { cases: [{ case_id: "exact_funnel_10d", open_score: score }] },
          source: `def solve_${rel}(oracle, budget, rng):\n    return '${subId}'\n`,
        }),
        ADMIN
      );
      assert.equal(posted.status, 201, JSON.stringify(posted.json));
      assert.equal(posted.json.submission.frontier_step, false);
      assert.equal(posted.json.submission.official_record_eligible, false);
      assert.equal(posted.json.submission.reliability, rel);
      assert.equal(posted.json.submission.rhat, 1.42);
      assert.equal(posted.json.submission.ess_bulk, 12.5);
      assert.equal(posted.json.submission.ess_tail, 8.0);
      assert.equal(posted.json.submission.divergences, 17);
      assert.equal(posted.json.submission.diag_clean, 0);
      assert.equal(posted.json.submission.compile_s, 0.4);
      assert.equal(posted.json.submission.warmup_s, 1.1);
      assert.equal(posted.json.submission.sample_s, 2.3);
      assert.equal(posted.json.submission.ebfmi, 0.19);
      assert.equal(posted.json.submission.ebfmi_warning, true);
    }

    // Neither silent_fail nor flagged appears on MAP-Elites niche elites board!
    const elitesBefore = await reqJson(env, "GET", "/api/elites?arena=posterior&profile=cpu-N&suite=frontier_v08&niche=funnel");
    assert.equal(elitesBefore.status, 200);
    assert.equal(elitesBefore.json.by_niche.funnel.official, null);

    // 4. Clean `reliability: "ok"` submission verified via /api/verify/claim + result with informational E-BFMI < 0.3
    //    DOES persist all diagnostics and DOES earn frontier_step=true (E-BFMI is informational only, never a hard gate!).
    const claim = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: "sub:v08:ok" },
      bearer(bobTok)
    );
    assert.equal(claim.status, 200, JSON.stringify(claim.json));
    const resOk = await reqJson(
      env,
      "POST",
      "/api/verify/sub:v08:ok/result",
      {
        lease_token: claim.json.lease.lease_token,
        passed: true,
        primary_score: 1.15,
        rhat: 1.003,
        ess_bulk: 950.5,
        ess_tail: 810.2,
        divergences: 0,
        diag_clean: 1,
        reliability: "ok",
        compile_s: 0.25,
        warmup_s: 0.6,
        sample_s: 1.2,
        ebfmi: 0.24,
        metrics: { cases: [{ case_id: "exact_funnel_10d", open_score: 1.15 }] },
      },
      bearer(bobTok)
    );
    assert.equal(resOk.status, 200, JSON.stringify(resOk.json));
    assert.equal(resOk.json.official_record_eligible, true);
    assert.equal(resOk.json.submission.frontier_step, true);
    assert.equal(resOk.json.submission.reliability, "ok");
    assert.equal(resOk.json.submission.ebfmi, 0.24);
    assert.equal(resOk.json.submission.ebfmi_warning, true);
    assert.equal(resOk.json.submission.compile_s, 0.25);

    const elitesAfter = await reqJson(env, "GET", "/api/elites?arena=posterior&profile=cpu-N&suite=frontier_v08&niche=funnel");
    assert.equal(elitesAfter.json.by_niche.funnel.official.id, "sub:v08:ok");

    // 5. Verify migrations/0005_referee_v2_diagnostics.sql applies cleanly to a pre-0005 submissions table.
    const fs = await import("node:fs");
    const path = await import("node:path");
    const { DatabaseSync } = await import("node:sqlite");
    const { fileURLToPath } = await import("node:url");
    const here = path.dirname(fileURLToPath(import.meta.url));
    const migSql = fs.readFileSync(path.resolve(here, "../migrations/0005_referee_v2_diagnostics.sql"), "utf8");
    const migDb = new DatabaseSync(":memory:");
    migDb.exec("CREATE TABLE submissions (id TEXT PRIMARY KEY, method TEXT NOT NULL);");
    migDb.exec(migSql);
    const cols = migDb.prepare("PRAGMA table_info(submissions)").all().map((c) => c.name);
    for (const col of ["rhat", "ess_bulk", "ess_tail", "divergences", "diag_clean", "reliability", "compile_s", "warmup_s", "sample_s", "ebfmi"]) {
      assert.ok(cols.includes(col), `migration 0005 missing column ${col}`);
    }
    assert.throws(
      () => migDb.exec("INSERT INTO submissions (id, method, reliability) VALUES ('x', 'm', 'invalid_state');"),
      /CHECK constraint failed/
    );
    migDb.exec("INSERT INTO submissions (id, method, reliability, ebfmi) VALUES ('ok1', 'm', 'ok', 0.25);");

    // 6. B2 fail-closed: an official posterior verifier pass WITHOUT `reliability` MUST mark
    //    `official_record_eligible: false`, earn `frontier_step: false`, and stay excluded from elites & check-frontier incumbent!
    const noRelSub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:v08:no_rel",
        hardware_profile: "cpu-N",
        suite: "frontier_v08",
        method: "missing_reliability_sampler",
        claimed_primary_score: 3.5,
        source: "def solve_no_rel(oracle, budget, rng):\n    return 3.5\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(noRelSub.status, 201, JSON.stringify(noRelSub.json));
    const claimNoRel = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: "sub:v08:no_rel" },
      bearer(bobTok)
    );
    assert.equal(claimNoRel.status, 200, JSON.stringify(claimNoRel.json));
    const resNoRel = await reqJson(
      env,
      "POST",
      "/api/verify/sub:v08:no_rel/result",
      {
        lease_token: claimNoRel.json.lease.lease_token,
        passed: true,
        primary_score: 3.5,
        metrics: { cases: [{ case_id: "exact_funnel_10d", open_score: 3.5 }] },
      },
      bearer(bobTok)
    );
    assert.equal(resNoRel.status, 200, JSON.stringify(resNoRel.json));
    assert.equal(resNoRel.json.official_record_eligible, false);
    assert.equal(resNoRel.json.submission.official_record_eligible, false);
    assert.equal(resNoRel.json.submission.frontier_step, false);

    // 7. B3 multi-target speed-cliff gate: flagged_passing_cells > 0 is blocked even if reliability="ok".
    const fpSub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:v08:flagged_passing",
        hardware_profile: "cpu-N",
        suite: "frontier_v08",
        method: "speed_cliff_exploit",
        state: "verified",
        reliability: "ok",
        primary_score: 4.0,
        metrics: {
          flagged_passing_cells: 1,
          total_cells: 30,
          cases: [{ case_id: "exact_funnel_10d", open_score: 4.0 }],
        },
        source: "def solve_exploit(oracle, budget, rng):\n    return 4.0\n",
      }),
      ADMIN
    );
    assert.equal(fpSub.status, 201, JSON.stringify(fpSub.json));
    assert.equal(fpSub.json.submission.official_record_eligible, false);
    assert.equal(fpSub.json.submission.frontier_step, false);

    // Polish #1: check-frontier incumbent skips flagged, silent_fail, flagged_passing, and missing-reliability runs
    // and returns `sub:v08:ok` (primary_score 1.15) instead of higher-scoring ineligible rows (2.5 / 2.8 / 3.5 / 4.0)!
    const cf = await reqJson(
      env,
      "GET",
      "/api/check-frontier?arena=posterior&profile=cpu-N&suite=frontier_v08"
    );
    assert.equal(cf.status, 200, JSON.stringify(cf.json));
    assert.equal(cf.json.incumbent?.id, "sub:v08:ok");
    const elitesFinal = await reqJson(env, "GET", "/api/elites?arena=posterior&profile=cpu-N&suite=frontier_v08&niche=funnel");
    assert.equal(elitesFinal.json.by_niche.funnel.official.id, "sub:v08:ok");

    // 8. B4 strict (hardware_profile, suite) matching: reject cpu-1/frontier_v08 and gpu-T4/frontier_v08_fast with 400!
    for (const [prof, suiteName] of [
      ["cpu-1", "frontier_v08"],
      ["gpu-T4", "frontier_v08"],
      ["gpu-T4", "frontier_v08_fast"],
      ["cpu-N", "frontier_v08_fast"],
    ]) {
      const badLane = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: `sub:bad:${prof}:${suiteName}`,
          hardware_profile: prof,
          suite: suiteName,
          source: `def solve_${prof}_${suiteName}(): pass\n`,
        }),
        bearer(aliceTok)
      );
      assert.equal(badLane.status, 400, JSON.stringify(badLane.json));
      assert.equal(badLane.json.error, "incompatible_hardware_suite");
    }
  });
});
