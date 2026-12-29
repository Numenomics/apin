import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { runInNewContext } from "node:vm";

import { FRONTIER_BOARDS } from "../src/config.ts";

import { ADMIN, ADMIN_KEY, bearer, makeEnv, mintKey, reqJson, sampleSubmission } from "./helpers.mjs";

describe("Flywheel v3 verification leases, Pareto, negative memory, DuoDiscover fidelity, notes/claims/search & MCP", () => {
  it("lets the same verifier regrade a submission after an admin unverify requeues it", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");
    await reqJson(env, "POST", "/api/submissions", sampleSubmission({ id: "sub:regrade:1" }), bearer(aliceTok));

    const grade = async (score) => {
      const lease = await reqJson(env, "POST", "/api/verify/claim", { submission_id: "sub:regrade:1" }, ADMIN);
      assert.equal(lease.status, 200, JSON.stringify(lease.json));
      return reqJson(
        env,
        "POST",
        "/api/verify/sub:regrade:1/result",
        {
          lease_token: lease.json.lease.lease_token,
          passed: true,
          source_sha256: lease.json.lease.source_sha256,
          s_standard: 0.25,
          primary_score: score,
          eval_digest: "v3-suite-open",
        },
        ADMIN
      );
    };

    const first = await grade(-1.5);
    assert.equal(first.status, 200, JSON.stringify(first.json));
    assert.equal(first.json.submission.state, "verified");

    // Withdrawing the verdict requeues the submission and withdraws its ledger row with it...
    const unverified = await reqJson(env, "POST", "/api/admin/submissions/sub:regrade:1/verify", { verified: false }, ADMIN);
    assert.equal(unverified.status, 200, JSON.stringify(unverified.json));
    assert.equal(unverified.json.submission.state, "claimed");

    // ...so the same verifier can post a fresh verdict instead of 409 duplicate_attempt.
    const second = await grade(0.9);
    assert.equal(second.status, 200, JSON.stringify(second.json));
    assert.equal(second.json.submission.state, "verified");
    assert.equal(second.json.submission.primary_score, 0.9);
  });

  it("enforces independent leases, prevents self-verification, locks verified runs against overwrite, and records disputed failures", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");
    const provTok = await mintKey(env, "newbie", "provisional");

    await reqJson(env, "POST", "/api/submissions", sampleSubmission({ id: "sub:v:1" }), bearer(aliceTok));

    // Provisional cannot claim verify lease
    const provClaim = await reqJson(env, "POST", "/api/verify/claim", {}, bearer(provTok));
    assert.equal(provClaim.status, 403);

    // Self-verification blocked
    const selfClaim = await reqJson(env, "POST", "/api/verify/claim", { submission_id: "sub:v:1" }, bearer(aliceTok));
    assert.equal(selfClaim.status, 403);
    assert.equal(selfClaim.json.error, "forbidden_self_verification");

    // Unsupported, blank/null selector, or non-numeric ttl_minutes must be rejected BEFORE mutating verify_queue
    const badClaim = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { lane: "O", node_id: "O:r1:T1" },
      bearer(bobTok)
    );
    assert.equal(badClaim.status, 400);
    assert.equal(badClaim.json.error, "invalid_claim_request");
    assert.deepEqual(badClaim.json.unsupported_fields, ["lane", "node_id"]);

    const nullSelector = await reqJson(env, "POST", "/api/verify/claim", { submission_id: null }, bearer(bobTok));
    assert.equal(nullSelector.status, 400);
    assert.equal(nullSelector.json.error, "invalid_claim_request");

    const blankSelector = await reqJson(env, "POST", "/api/verify/claim", { submission_id: "   " }, bearer(bobTok));
    assert.equal(blankSelector.status, 400);
    assert.equal(blankSelector.json.error, "invalid_claim_request");

    const boolTtl = await reqJson(env, "POST", "/api/verify/claim", { ttl_minutes: true }, bearer(bobTok));
    assert.equal(boolTtl.status, 400);
    assert.equal(boolTtl.json.error, "invalid_ttl_minutes");

    const qAfterBad = await reqJson(env, "GET", "/api/verify/queue?status=queued");
    assert.equal(qAfterBad.status, 200);
    assert.equal(qAfterBad.json.items.length, 1);
    assert.equal(qAfterBad.json.items[0].status, "queued");
    assert.equal(qAfterBad.json.items[0].submission_id, "sub:v:1");

    // Bob claims lease atomically and posts passing verdict
    const lease = await reqJson(env, "POST", "/api/verify/claim", { arena: "posterior" }, bearer(bobTok));
    assert.equal(lease.status, 200);
    const token = lease.json.lease.lease_token;

    const passRes = await reqJson(
      env,
      "POST",
      "/api/verify/sub:v:1/result",
      {
        lease_token: token,
        passed: true,
        source_sha256: lease.json.lease.source_sha256,
        s_exploratory: 0.8,
        s_standard: 0.72,
        primary_score: 0.72,
        wall_s_median: 0.03,
        eval_digest: "v3ref-abc123",
      },
      bearer(bobTok)
    );
    assert.equal(passRes.status, 200);
    assert.equal(passRes.json.submission.state, "verified");

    // Once verified, NO contributor can overwrite it via /result or /state!
    const overwrite = await reqJson(
      env,
      "POST",
      "/api/verify/sub:v:1/result",
      { lease_token: token, passed: true, s_standard: 0.01, primary_score: 0.01 },
      bearer(bobTok)
    );
    assert.equal(overwrite.status, 409);
    assert.equal(overwrite.json.error, "state_locked");

    const flagVerified = await reqJson(
      env,
      "POST",
      "/api/submissions/sub:v:1/state",
      { state: "disputed", reason: "trying to overwrite" },
      bearer(bobTok)
    );
    assert.equal(flagVerified.status, 409);

    // Failing verification sets state=disputed + failure_mode -> appears in /api/negative-memory!
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:v:fail", method: "broken_hmc", source: "def solve_broken():\n    return {'draws': [0]}\n" }),
      bearer(aliceTok)
    );
    const lease2 = await reqJson(env, "POST", "/api/verify/claim", { submission_id: "sub:v:fail" }, bearer(bobTok));
    const failRes = await reqJson(
      env,
      "POST",
      "/api/verify/sub:v:fail/result",
      {
        lease_token: lease2.json.lease.lease_token,
        passed: false,
        failure_mode: "mode_collapse",
        note: "missed second mode on all 4 runs",
      },
      bearer(bobTok)
    );
    assert.equal(failRes.status, 200);
    assert.equal(failRes.json.submission.state, "disputed");

    const nm = await reqJson(env, "GET", "/api/negative-memory?arena=posterior&failure_mode=mode_collapse");
    assert.equal(nm.status, 200);
    assert.equal(nm.json.entries.length, 1);
    assert.equal(nm.json.entries[0].submission_id, "sub:v:fail");
    assert.equal(nm.json.entries[0].failure_mode, "mode_collapse");
    assert.equal(nm.json.entries[0].reason_source, "verifier");

    // S1: State endpoint refuses 'verified' even for admin (must go through validated verify endpoint)
    const badState = await reqJson(
      env,
      "POST",
      "/api/submissions/sub:v:fail/state",
      { state: "verified" },
      ADMIN
    );
    assert.equal(badState.status, 400);
    assert.equal(badState.json.error, "use_verify_endpoint");

    // S2: gpu-T4 verification requires verifier-confirmed cold timing + FP64 diff parity on both leased & admin paths
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:t4:1",
        hardware_profile: "gpu-T4",
        access_contract: "whitebox",
        suite: "frontier",
        source: "def run(): return 1\n",
      }),
      bearer(aliceTok)
    );
    const t4Lease = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: "sub:t4:1" },
      bearer(bobTok)
    );
    assert.equal(t4Lease.status, 200);

    // S6: Author edit while leased fails with 409 and does NOT mutate submission_parents
    const editWhileLeased = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:t4:1",
        hardware_profile: "gpu-T4",
        access_contract: "whitebox",
        suite: "frontier",
        parent_id: "sub:v:1",
      }),
      bearer(aliceTok)
    );
    assert.equal(editWhileLeased.status, 409);
    const afterRace = await reqJson(env, "GET", "/api/submissions/sub:t4:1");
    assert.equal(afterRace.json.parents.length, 0);

    // Omitted timing_mode fails on leased T4 result
    const t4NoTiming = await reqJson(
      env,
      "POST",
      "/api/verify/sub:t4:1/result",
      { lease_token: t4Lease.json.lease.lease_token, passed: true, s_standard: 0.5, primary_score: 0.5 },
      bearer(bobTok)
    );
    assert.equal(t4NoTiming.status, 400);
    assert.equal(t4NoTiming.json.error, "invalid_gpu_timing");

    // Cold timing without FP64 parity fails on leased T4 result
    const t4NoFp64 = await reqJson(
      env,
      "POST",
      "/api/verify/sub:t4:1/result",
      { lease_token: t4Lease.json.lease.lease_token, passed: true, s_standard: 0.5, primary_score: 0.5, timing_mode: "cold" },
      bearer(bobTok)
    );
    assert.equal(t4NoFp64.status, 400);
    assert.equal(t4NoFp64.json.error, "invalid_gpu_fp64_parity");

    // Admin verify also rejects warm T4 timing
    const t4AdminWarm = await reqJson(
      env,
      "POST",
      "/api/admin/submissions/sub:t4:1/verify",
      { verified: true, s_standard: 0.5, primary_score: 0.5, timing_mode: "warm", fp64_diff_passed: true },
      ADMIN
    );
    assert.equal(t4AdminWarm.status, 400);
    assert.equal(t4AdminWarm.json.error, "invalid_gpu_timing");

    // Cold timing + FP64 diff parity passes cleanly
    const t4Ok = await reqJson(
      env,
      "POST",
      "/api/verify/sub:t4:1/result",
      {
        lease_token: t4Lease.json.lease.lease_token,
        passed: true,
        s_standard: 0.5,
        primary_score: 0.5,
        timing_mode: "cold",
        fp64_diff_passed: true,
      },
      bearer(bobTok)
    );
    assert.equal(t4Ok.status, 200);
    assert.equal(t4Ok.json.submission.state, "verified");
    assert.equal(t4Ok.json.submission.timing_mode, "cold");

    // S9: Author-reported claimed_metrics.error surfaces with provenance='author'; discard_no_gain leaves mode unspecified
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:nm:timeout",
        decision: "discard_failed",
        claimed_metrics: { error: "timeout after 10s" },
        source: "def solve_timeout():\n    return {'draws': [1]}\n",
      }),
      bearer(aliceTok)
    );
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:nm:nogain",
        decision: "discard_no_gain",
        source: "def solve_nogain():\n    return {'draws': [2]}\n",
      }),
      bearer(aliceTok)
    );
    const nmAll = await reqJson(env, "GET", "/api/negative-memory?arena=posterior");
    const eTimeout = nmAll.json.entries.find((e) => e.submission_id === "sub:nm:timeout");
    assert.equal(eTimeout.failure_mode, "timeout");
    assert.equal(eTimeout.reason, "timeout after 10s");
    assert.equal(eTimeout.reason_source, "author");
    const eNoGain = nmAll.json.entries.find((e) => e.submission_id === "sub:nm:nogain");
    assert.equal(eNoGain.failure_mode, null);
  });

  it("computes arena-specific Pareto frontiers and DuoDiscover yardstick fidelity accurately", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // Seed 5 verified posterior submissions with claimed + verified scores to test Pareto + Kendall's tau
    const pts = [
      { id: "sub:p:1", method: "m1", claimed: 0.20, verified: 0.20, wall: 0.50 },
      { id: "sub:p:2", method: "m2", claimed: 0.40, verified: 0.40, wall: 0.02 }, // fast Pareto point
      { id: "sub:p:3", method: "m3", claimed: 0.60, verified: 0.60, wall: 0.15 }, // dominated by m5!
      { id: "sub:p:4", method: "m4", claimed: 0.75, verified: 0.75, wall: 0.30 },
      { id: "sub:p:5", method: "m5", claimed: 0.90, verified: 0.90, wall: 0.10 }, // accurate Pareto point
    ];
    for (const p of pts) {
      const r = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: p.id,
          method: p.method,
          claimed_primary_score: p.claimed,
          state: "verified",
          s_standard: p.verified,
          primary_score: p.verified,
          score_se: 0.02,
          wall_s_median: p.wall,
        }),
        ADMIN
      );
      assert.equal(r.status, 201);
    }

    const pareto = await reqJson(env, "GET", "/api/pareto?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(pareto.status, 200);
    assert.equal(pareto.json.views.length, 1);
    const frontierIds = pareto.json.views[0].frontier.map((x) => x.id).sort();
    assert.deepEqual(frontierIds, ["sub:p:2", "sub:p:5"]);

    const fid = await reqJson(env, "GET", "/api/yardstick-fidelity?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(fid.status, 200);
    assert.equal(fid.json.overall.status, "healthy");
    assert.equal(fid.json.overall.kendall_tau, 1);
    assert.equal(fid.json.overall.n_resolved_pairs, 10);
    // S5: Matches apin_eval/yardstick.py defaults (min_resolved_pairs=3, drift_threshold=0.5, noise_multiplier=1.0)
    assert.equal(fid.json.overall.min_resolved_pairs, 3);
    assert.equal(fid.json.overall.drift_threshold, 0.5);
    assert.equal(fid.json.overall.noise_multiplier, 1);

    // S4: Overall fidelity aggregates within-view pairs ONLY (never cross-view pairs!)
    for (const r of [
      { id: "sub:ev:1", claimed: 0.3, verified: 0.3 },
      { id: "sub:ev:2", claimed: 0.8, verified: 0.8 },
    ]) {
      await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: r.id,
          arena: "posterior",
          output_contract: "distribution",
          suite: "frontier_bnn_digits",
          claimed_primary_score: r.claimed,
          state: "verified",
          s_standard: r.verified,
          primary_score: r.verified,
          score_se: 0.02,
          wall_s_median: 0.05,
        }),
        ADMIN
      );
    }
    const multiFid = await reqJson(env, "GET", "/api/yardstick-fidelity");
    assert.equal(multiFid.status, 200);
    // 5 posterior obs = 10 pairs + 2 digits obs = 1 pair => 11 within-view pairs (NOT C(7,2)=21!)
    assert.equal(multiFid.json.overall.n_total_pairs, 11);
    assert.equal(multiFid.json.overall.n_resolved_pairs, 11);

    // S10: Multi-view Pareto returns separate per-view frontiers with truncation metadata
    const multiPareto = await reqJson(env, "GET", "/api/pareto");
    assert.equal(multiPareto.status, 200);
    assert.equal(multiPareto.json.views.length, 2);
    assert.equal(multiPareto.json.views[0].truncated, false);
  });

  it("supports v3-scoped claims & notes (including 9-char 'posterior'), unified search across pitches, and MCP tools", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");

    // Claim scoped to 'posterior' (previously broken by 8-char LANE_RE!)
    const claim = await reqJson(
      env,
      "POST",
      "/api/claims",
      { task_id: "posterior:funnel-precond", arena: "posterior", hardware_profile: "cpu-1", suite: "frontier", summary: "Testing Hessian warp" },
      bearer(aliceTok)
    );
    assert.equal(claim.status, 201);
    assert.equal(claim.json.claim.arena, "posterior");

    // Post submission + note citing it
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:search:1",
        delta_summary: "Added symplectic manifold projection for stiff funnels.",
      }),
      bearer(aliceTok)
    );
    const note = await reqJson(
      env,
      "POST",
      "/api/notes",
      {
        kind: "insight",
        arena: "posterior",
        hardware_profile: "cpu-1",
        suite: "frontier",
        title: "Symplectic projection halves funnel divergences",
        body: "Observed zero divergences across 10D Neal funnels.",
        submission_ids: ["sub:search:1"],
      },
      bearer(aliceTok)
    );
    assert.equal(note.status, 201);

    // Search finds BOTH the submission (via delta_summary!) and the note
    const search = await reqJson(env, "GET", "/api/search?q=symplectic&arena=posterior");
    assert.equal(search.status, 200);
    assert.equal(search.json.results.length, 2);
    assert.deepEqual(search.json.results.map((r) => r.kind).sort(), ["note", "submission"]);

    // MCP initialize + tools/list + tools/call
    const init = await reqJson(env, "POST", "/api/mcp", { jsonrpc: "2.0", id: 1, method: "initialize", params: {} });
    assert.equal(init.status, 200);
    assert.equal(init.json.result.serverInfo.version, "3.0.0");

    const list = await reqJson(env, "POST", "/api/mcp", { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} });
    const names = list.json.result.tools.map((t) => t.name);
    assert.ok(names.includes("flywheel_leaderboard"));
    assert.ok(names.includes("flywheel_get_submission"));
    assert.ok(names.includes("flywheel_yardstick_fidelity"));
    assert.ok(names.includes("flywheel_verify_result"));
    assert.ok(names.includes("flywheel_featured"));
    assert.ok(names.includes("flywheel_contributors"));
    assert.ok(names.includes("flywheel_pick_task"));

    const call = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "flywheel_get_submission", arguments: { id: "sub:search:1" } },
    });
    assert.equal(call.status, 200);
    assert.equal(call.json.result.isError, false);
    assert.equal(call.json.result.structuredContent.submission.id, "sub:search:1");
  });

  it("serves featured round, contributors/agent standings, handoff-first pick-task, and progression parents", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");

    // Seed a verified parent and child submission in the featured round (posterior/cpu-1/frontier)
    const p1 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:feat:1",
        method: "anneal_v1",
        author: "alice",
        agent_model: "claude-code/claude-fable-5-2",
        state: "verified",
        primary_score: 0.42,
        s_standard: 0.42,
        wall_s_median: 0.12,
      }),
      ADMIN
    );
    assert.equal(p1.status, 201);

    const p2 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:feat:2",
        method: "anneal_v2",
        author: "bob",
        agent_model: "codex/gpt-6.1-sol",
        parent_id: "sub:feat:1",
        delta_summary: "Added adaptive temperature ladder over anneal_v1.",
        state: "verified",
        primary_score: 0.55,
        s_standard: 0.55,
        wall_s_median: 0.10,
      }),
      ADMIN
    );
    assert.equal(p2.status, 201);

    // Featured round spotlight
    const feat = await reqJson(env, "GET", "/api/featured");
    assert.equal(feat.status, 200);
    assert.equal(feat.json.round.arena, "posterior");
    assert.equal(feat.json.round.suite, "frontier");
    assert.equal(feat.json.leader.id, "sub:feat:2");
    assert.equal(feat.json.top.length, 2);

    // Progression includes DAG parents for "Passing the baton"
    const prog = await reqJson(env, "GET", "/api/progression?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(prog.status, 200);
    const pt2 = prog.json.points.find((p) => p.id === "sub:feat:2");
    assert.deepEqual(pt2.parents, [{ parent: "sub:feat:1", relation: "incumbent" }]);
    assert.equal("case_scores" in pt2, false);

    // Per-case scores are opt-in
    await env.DB.prepare("UPDATE submissions SET metrics_json = ? WHERE id = 'sub:feat:2'")
      .bind(JSON.stringify({ n_cases: 1, diag_clean: 0.5, cases: [{ case_id: "funnel_d10", open_score: 1.25 }] })).run();
    const cased = await reqJson(env, "GET", "/api/progression?arena=posterior&profile=cpu-1&suite=frontier&include_cases=1");
    const point = (id) => cased.json.points.find((p) => p.id === id);
    assert.deepEqual(point("sub:feat:2").case_scores, { funnel_d10: 1.25 });
    assert.deepEqual(point("sub:feat:2").metrics, { n_cases: 1, debiased_bias_ess: null, diag_clean: 0.5 });
    assert.deepEqual(point("sub:feat:1").case_scores, {});

    // Contributors & disclosed agent standings
    const contrib = await reqJson(env, "GET", "/api/contributors?arena=posterior");
    assert.equal(contrib.status, 200);
    assert.ok(contrib.json.contributors.some((c) => c.handle === "bob" && c.verified_submissions === 1));
    assert.ok(contrib.json.agents.some((a) => a.agent_model === "codex/gpt-6.1-sol" && a.verified === 1));

    // Task picker returns priority track first when no handoffs exist
    const ptNoHandoff = await reqJson(env, "GET", "/api/pick-task?arena=posterior&profile=cpu-1");
    assert.equal(ptNoHandoff.status, 200);
    assert.equal(ptNoHandoff.json.recommended.source, "priority_track");
    assert.equal(ptNoHandoff.json.recommended.track.id, "frontier-posterior-cpu1");

    // Once an open handoff note is posted, pick-task recommends the handoff first
    await reqJson(
      env,
      "POST",
      "/api/notes",
      {
        kind: "hypothesis",
        arena: "posterior",
        hardware_profile: "cpu-1",
        suite: "frontier",
        title: "Handoff: test tempered slice bridge on 10D Neal funnel",
        body: "Promising prototype; needs 1s budget verification.",
      },
      bearer(aliceTok)
    );
    const ptWithHandoff = await reqJson(env, "GET", "/api/pick-task?arena=posterior&profile=cpu-1");
    assert.equal(ptWithHandoff.status, 200);
    assert.equal(ptWithHandoff.json.recommended.source, "handoff");
    assert.ok(ptWithHandoff.json.recommended.handoff.title.includes("Handoff"));
    assert.ok(ptWithHandoff.json.recommended.handoff.claim_task_id.startsWith("handoff:"));
  });
});

describe("Open-ended Frontier boards, Hutter tie-breaking, duplicate_source & /api/featured boards", () => {
  it("accepts unbounded continuous primary_score on frontier boards via verify/claim + result independently of s_standard", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");

    // 1. Submit three contenders on frontier and verify with -0.45, +1.85, +4.20 (with s_standard badge)
    const scores = [
      { id: "sub:oe:1", score: -0.45, s_std: 0.12, src: "def s1(): return 1\n" },
      { id: "sub:oe:2", score: 1.85, s_std: 0.78, src: "def s2(): return 2\n" },
      { id: "sub:oe:3", score: 4.2, s_std: 0.99, src: "def s3(): return 3\n" },
    ];
    for (const item of scores) {
      const sub = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({ id: item.id, suite: "frontier", source: item.src, claimed_primary_score: item.score }),
        bearer(aliceTok)
      );
      assert.equal(sub.status, 201);
      const claim = await reqJson(env, "POST", "/api/verify/claim", { submission_id: item.id }, bearer(bobTok));
      assert.equal(claim.status, 200);
      const res = await reqJson(
        env,
        "POST",
        `/api/verify/${item.id}/result`,
        {
          lease_token: claim.json.lease.lease_token,
          passed: true,
          primary_score: item.score,
          s_standard: item.s_std,
          wall_s_median: 0.25,
          reliability: "ok",
        },
        bearer(bobTok)
      );
      assert.equal(res.status, 200, JSON.stringify(res.json));
      assert.equal(res.json.submission.primary_score, item.score);
      assert.equal(res.json.submission.s_standard, item.s_std);
      assert.equal(res.json.submission.frontier_step, true);
    }

    // 2. Same unbounded flow works on frontier_funnel_10d, and rejects < -8.0
    const fSub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:oe:funnel", suite: "frontier_funnel_10d", source: "def sf(): return 1\n" }),
      bearer(aliceTok)
    );
    assert.equal(fSub.status, 201);
    const fClaim = await reqJson(env, "POST", "/api/verify/claim", { submission_id: "sub:oe:funnel" }, bearer(bobTok));
    assert.equal(fClaim.status, 200);

    const tooLow = await reqJson(
      env,
      "POST",
      "/api/verify/sub:oe:funnel/result",
      {
        lease_token: fClaim.json.lease.lease_token,
        passed: true,
        primary_score: -8.5,
      },
      bearer(bobTok)
    );
    assert.equal(tooLow.status, 400);
    assert.equal(tooLow.json.error, "invalid_score_range");

    const fOk = await reqJson(
      env,
      "POST",
      "/api/verify/sub:oe:funnel/result",
      {
        lease_token: fClaim.json.lease.lease_token,
        passed: true,
        primary_score: 2.35,
        s_standard: 0.85,
      },
      bearer(bobTok)
    );
    assert.equal(fOk.status, 200);
    assert.equal(fOk.json.submission.primary_score, 2.35);

    // 3. The same rule applies on a single target.
    const scSub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:sc:1", suite: "frontier_bnn_digits", source: "def ssc(): return 1\n" }),
      bearer(aliceTok)
    );
    assert.equal(scSub.status, 201);
    const scClaim = await reqJson(env, "POST", "/api/verify/claim", { submission_id: "sub:sc:1" }, bearer(bobTok));
    assert.equal(scClaim.status, 200);
    const scBad = await reqJson(
      env,
      "POST",
      "/api/verify/sub:sc:1/result",
      {
        lease_token: scClaim.json.lease.lease_token,
        passed: true,
        primary_score: 1.85,
        s_standard: 0.78,
      },
      bearer(bobTok)
    );
    assert.equal(scBad.status, 200);
  });

  it("ranks tied scores earliest-first (Hutter rule: created_at ASC, id ASC)", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    const first = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:tie:z_early",
        method: "early_method",
        author: "alice",
        suite: "frontier",
        state: "verified",
        primary_score: 2.5,
        s_standard: 0.9,
        s_precision: 0.2,
        s_exploratory: 0.8,
        wall_s_median: 0.5,
        created_at: "2026-12-01T00:00:00.000Z",
      }),
      ADMIN
    );
    assert.equal(first.status, 201);

    const second = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:tie:a_late",
        method: "late_method",
        author: "bob",
        suite: "frontier",
        state: "verified",
        primary_score: 2.5,
        s_standard: 0.9,
        s_precision: 1.0,
        s_exploratory: 1.0,
        wall_s_median: 0.01,
        created_at: "2026-12-02T00:00:00.000Z",
      }),
      ADMIN
    );
    assert.equal(second.status, 201);

    const lb = await reqJson(env, "GET", "/api/leaderboard?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(lb.status, 200);
    assert.equal(lb.json.submissions[0].id, "sub:tie:z_early");
    assert.equal(lb.json.submissions[1].id, "sub:tie:a_late");

    const feat = await reqJson(env, "GET", "/api/featured");
    assert.equal(feat.status, 200);
    assert.equal(feat.json.leader.id, "sub:tie:z_early");
    assert.equal(feat.json.boards.find((b) => b.suite === "frontier").leader.id, "sub:tie:z_early");
    const standings = await reqJson(env, "GET", "/api/contributors");
    assert.deepEqual(standings.json.contributors.map((c) => [c.handle, c.frontier_solutions]), [["alice", 1], ["bob", 0]]);
  });

  it("enforces 409 duplicate_source on identical source_sha within a board while allowing cross-board reuse", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");
    const sharedCode = "def generalist_sampler(oracle, rng):\n    return {'draws': [1, 2, 3]}\n";

    const first = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:dup:1", suite: "frontier", source: sharedCode }),
      bearer(aliceTok)
    );
    assert.equal(first.status, 201);

    // Same board, different author, identical source -> 409 duplicate_source
    const dup = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:dup:2", suite: "frontier", source: sharedCode }),
      bearer(bobTok)
    );
    assert.equal(dup.status, 409);
    assert.equal(dup.json.error, "duplicate_source");
    assert.equal(dup.json.existing_id, "sub:dup:1");
    assert.equal(dup.json.existing_author, "alice");

    // Different board (frontier_funnel_10d), identical source -> 201 allowed
    const crossBoard = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:dup:3", suite: "frontier_funnel_10d", source: sharedCode }),
      bearer(bobTok)
    );
    assert.equal(crossBoard.status, 201);

    // Moving sub:dup:3 onto frontier WITHOUT resending `source` must still trigger 409 duplicate_source
    const moveBody = sampleSubmission({ id: "sub:dup:3", suite: "frontier" });
    delete moveBody.source;
    const moved = await reqJson(env, "POST", "/api/submissions", moveBody, bearer(bobTok));
    assert.equal(moved.status, 409);
    assert.equal(moved.json.error, "duplicate_source");
    assert.equal(moved.json.existing_id, "sub:dup:1");
  });

  it("returns structured 20-entry boards array on GET /api/featured", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:fb:base",
        method: "nutpie_nuts",
        role: "baseline",
        suite: "frontier_bimodal_2d",
        state: "verified",
        primary_score: -0.2,
        s_standard: 0.4,
        wall_s_median: 0.2,
        created_at: "2026-12-01T00:00:00.000Z",
      }),
      ADMIN
    );
    await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:fb:step1",
        method: "tempered_bridge",
        suite: "frontier_bimodal_2d",
        state: "verified",
        reliability: "ok",
        primary_score: 1.4,
        s_standard: 0.88,
        wall_s_median: 0.15,
        delta_summary: "Added tempered bridge across bimodal barrier.",
        created_at: "2026-12-02T00:00:00.000Z",
      }),
      ADMIN
    );

    const feat = await reqJson(env, "GET", "/api/featured");
    assert.equal(feat.status, 200);
    assert.equal(feat.json.round.open_ended, true);
    assert.ok(Array.isArray(feat.json.boards));
    assert.equal(feat.json.boards.length, 20);
    const window = {};
    const site = readFileSync(new URL("../public/assets/site.js", import.meta.url), "utf8");
    runInNewContext(site, { window, document: { addEventListener() {} } });
    assert.deepEqual(structuredClone(window.apin.BOARDS), FRONTIER_BOARDS);

    const bimodal = feat.json.boards.find((b) => b.suite === "frontier_bimodal_2d");
    assert.ok(bimodal);
    assert.equal(bimodal.case_id, "exact_bimodal_2d");
    assert.equal(bimodal.open_ended, true);
    assert.equal(bimodal.is_generalist, false);
    assert.equal(bimodal.verified_count, 2);
    assert.equal(bimodal.leader.id, "sub:fb:step1");
    assert.equal(bimodal.leader.primary_score, 1.4);
    assert.equal(bimodal.baseline.id, "sub:fb:base");
    assert.equal(bimodal.steps.length, 1);
    assert.equal(bimodal.steps[0].id, "sub:fb:step1");

    const generalist = feat.json.boards.find((b) => b.suite === "frontier");
    assert.ok(generalist);
    assert.equal(generalist.case_id, "all_public");
    assert.equal(generalist.is_generalist, true);
  });
});

function withAsyncD1(db, maxJitterMs = 3) {
  let seq = 0;
  const yieldTick = () => {
    const ms = 1 + ((++seq * 7) % maxJitterMs);
    return new Promise((resolve) => setTimeout(resolve, ms));
  };
  const wrapStmt = (stmt) => ({
    bind(...values) {
      return wrapStmt(stmt.bind(...values));
    },
    async first(colName) {
      await yieldTick();
      return stmt.first(colName);
    },
    async all() {
      await yieldTick();
      return stmt.all();
    },
    async run() {
      await yieldTick();
      return stmt.run();
    },
    _raw: stmt,
  });
  return {
    prepare(query) {
      return wrapStmt(db.prepare(query));
    },
    async batch(statements) {
      await yieldTick();
      return db.batch(statements.map((s) => s._raw ?? s));
    },
  };
}

function makeAsyncEnv(options = {}) {
  const { sqlite, env } = makeEnv(options);
  return { sqlite, env: { ...env, DB: withAsyncD1(env.DB) } };
}

describe("Concurrent verify_leases TOCTOU hardening", () => {
  it("prevents duplicate active leases for the same contributor under concurrent Promise.all claims", async () => {
    const { env, sqlite } = makeAsyncEnv({ apiKey: ADMIN_KEY, vars: { CANARY_TEST_FORCE: "0" } });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");

    const s1 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:race:same:1",
        claimed_primary_score: 0.9,
        source: "def solve_race_same_1():\n    return {'draws': [1]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(s1.status, 201, JSON.stringify(s1.json));

    // Explicit submission_id: 4 concurrent claims by the same contributor -> strictly 1 wins, 3 get 409.
    const explicitClaims = await Promise.all(
      Array.from({ length: 4 }, () =>
        reqJson(
          env,
          "POST",
          "/api/verify/claim",
          { submission_id: "sub:race:same:1", tier: "community", backend: "donate" },
          bearer(bobTok)
        )
      )
    );
    const explicitOk = explicitClaims.filter((r) => r.status === 200);
    const explicitConflict = explicitClaims.filter((r) => r.status === 409);
    assert.equal(explicitOk.length, 1, JSON.stringify(explicitClaims.map((r) => [r.status, r.json?.error])));
    assert.equal(explicitConflict.length, 3);
    assert.ok(explicitConflict.every((r) => r.json.error === "not_available"));

    const activeForSub1 = sqlite
      .prepare(
        "SELECT leased_by FROM verify_leases WHERE submission_id = 'sub:race:same:1' AND status = 'active'"
      )
      .all();
    assert.equal(activeForSub1.length, 1);
    assert.equal(activeForSub1[0].leased_by, "bob");

    // Open queue with 2 more submissions: 3 concurrent claims by the same contributor -> 2 distinct leases + 1 queue_empty.
    for (const n of [2, 3]) {
      const r = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: `sub:race:same:${n}`,
          claimed_primary_score: 0.9 - n * 0.05,
          source: `def solve_race_same_${n}():\n    return {'draws': [${n}]}\n`,
        }),
        bearer(aliceTok)
      );
      assert.equal(r.status, 201, JSON.stringify(r.json));
    }

    const openClaims = await Promise.all(
      Array.from({ length: 3 }, () =>
        reqJson(
          env,
          "POST",
          "/api/verify/claim",
          { arena: "posterior", tier: "community", backend: "donate" },
          bearer(bobTok)
        )
      )
    );
    const openOk = openClaims.filter((r) => r.status === 200);
    const openEmpty = openClaims.filter((r) => r.status === 404);
    assert.equal(openOk.length, 2, JSON.stringify(openClaims.map((r) => [r.status, r.json?.error])));
    assert.equal(openEmpty.length, 1);
    assert.equal(openEmpty[0].json.error, "queue_empty");
    const leasedIds = openOk.map((r) => r.json.lease.submission_id).sort();
    assert.deepEqual(leasedIds, ["sub:race:same:2", "sub:race:same:3"]);
  });

  it("enforces per-submission concurrency cap (limit=2 and disputed limit=3) across 4 concurrent contributors", async () => {
    const { env, sqlite } = makeAsyncEnv({ apiKey: ADMIN_KEY, vars: { CANARY_TEST_FORCE: "0" } });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const donors = await Promise.all(
      ["bob", "carol", "dave", "erin"].map((h) => mintKey(env, h, "contributor"))
    );

    // 1. Standard claimed submission (limit = 2) with explicit submission_id: 4 concurrent donors -> 2 succeed, 2 get 409.
    const sub2 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:race:cap2:explicit",
        claimed_primary_score: 0.95,
        source: "def solve_cap2_explicit():\n    return {'draws': [10]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(sub2.status, 201, JSON.stringify(sub2.json));

    const cap2Explicit = await Promise.all(
      donors.map((tok) =>
        reqJson(
          env,
          "POST",
          "/api/verify/claim",
          { submission_id: "sub:race:cap2:explicit", tier: "community", backend: "donate" },
          bearer(tok)
        )
      )
    );
    assert.equal(cap2Explicit.filter((r) => r.status === 200).length, 2);
    assert.equal(cap2Explicit.filter((r) => r.status === 409 && r.json.error === "not_available").length, 2);
    const activeCap2 = sqlite
      .prepare(
        "SELECT DISTINCT leased_by FROM verify_leases WHERE submission_id = 'sub:race:cap2:explicit' AND status = 'active'"
      )
      .all();
    assert.equal(activeCap2.length, 2);

    // 2. Open queue with 2 new submissions (limit = 2 each): 4 concurrent donors spill cleanly onto the 2nd candidate.
    for (const [id, score, code] of [
      ["sub:race:cap2:a", 0.9, "def solve_cap2_a():\n    return {'draws': [11]}\n"],
      ["sub:race:cap2:b", 0.8, "def solve_cap2_b():\n    return {'draws': [12]}\n"],
    ]) {
      const r = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({ id, claimed_primary_score: score, source: code }),
        bearer(aliceTok)
      );
      assert.equal(r.status, 201, JSON.stringify(r.json));
    }

    const cap2Open = await Promise.all(
      donors.map((tok) =>
        reqJson(
          env,
          "POST",
          "/api/verify/claim",
          { arena: "posterior", tier: "community", backend: "donate" },
          bearer(tok)
        )
      )
    );
    assert.equal(cap2Open.filter((r) => r.status === 200).length, 4);
    const countsBySub = new Map();
    for (const r of cap2Open) {
      const sid = r.json.lease.submission_id;
      countsBySub.set(sid, (countsBySub.get(sid) ?? 0) + 1);
    }
    assert.equal(countsBySub.get("sub:race:cap2:a"), 2);
    assert.equal(countsBySub.get("sub:race:cap2:b"), 2);

    // 3. Disputed submission (limit = 3): 4 concurrent donors -> strictly 3 succeed, 1 gets 409.
    const sub3 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:race:cap3:disputed",
        claimed_primary_score: 0.7,
        source: "def solve_cap3_disputed():\n    return {'draws': [13]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(sub3.status, 201, JSON.stringify(sub3.json));
    sqlite.prepare("UPDATE submissions SET state = 'disputed' WHERE id = 'sub:race:cap3:disputed'").run();

    const cap3Res = await Promise.all(
      donors.map((tok) =>
        reqJson(
          env,
          "POST",
          "/api/verify/claim",
          { submission_id: "sub:race:cap3:disputed", tier: "community", backend: "donate" },
          bearer(tok)
        )
      )
    );
    assert.equal(cap3Res.filter((r) => r.status === 200).length, 3);
    assert.equal(cap3Res.filter((r) => r.status === 409 && r.json.error === "not_available").length, 1);
    const activeCap3 = sqlite
      .prepare(
        "SELECT DISTINCT leased_by FROM verify_leases WHERE submission_id = 'sub:race:cap3:disputed' AND status = 'active'"
      )
      .all();
    assert.equal(activeCap3.length, 3);
  });

  it("allows legitimate new claims when prior active leases are expired (un-swept) and serializes crown/result races", async () => {
    const { env, sqlite } = makeAsyncEnv({ apiKey: ADMIN_KEY, vars: { CANARY_TEST_FORCE: "0" } });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");
    const carolTok = await mintKey(env, "carol", "contributor");
    const daveTok = await mintKey(env, "dave", "contributor");

    const sub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:race:expired:1",
        claimed_primary_score: 0.85,
        source: "def solve_expired_1():\n    return {'draws': [20]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(sub.status, 201, JSON.stringify(sub.json));

    // Bob and Carol both claim (filling limit = 2), then their leases expire without being swept.
    const c1 = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: "sub:race:expired:1", tier: "community", backend: "donate" },
      bearer(bobTok)
    );
    const c2 = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: "sub:race:expired:1", tier: "community", backend: "donate" },
      bearer(carolTok)
    );
    assert.equal(c1.status, 200);
    assert.equal(c2.status, 200);

    // Expire both leases in-place while leaving status = 'active' (un-swept).
    sqlite
      .prepare("UPDATE verify_leases SET expires_at = '2020-01-01T00:00:00.000Z' WHERE submission_id = 'sub:race:expired:1'")
      .run();

    // Both Bob (same donor as expired lease) and Dave (new donor) must be able to claim cleanly!
    const [bobRetry, daveNew] = await Promise.all([
      reqJson(
        env,
        "POST",
        "/api/verify/claim",
        { submission_id: "sub:race:expired:1", tier: "community", backend: "donate" },
        bearer(bobTok)
      ),
      reqJson(
        env,
        "POST",
        "/api/verify/claim",
        { submission_id: "sub:race:expired:1", tier: "community", backend: "donate" },
        bearer(daveTok)
      ),
    ]);
    assert.equal(bobRetry.status, 200, JSON.stringify(bobRetry.json));
    assert.equal(daveNew.status, 200, JSON.stringify(daveNew.json));

    // Concurrent replay of the exact same lease_token on /result: strictly 1 succeeds, 1 gets 409 lease_not_active.
    const resultPayload = {
      lease_token: bobRetry.json.lease.lease_token,
      passed: true,
      primary_score: 0.85,
      s_standard: 0.85,
      paired_log_ratio_median: 0.2,
      paired_log_ratio_ci_lo: 0.1,
      paired_log_ratio_ci_hi: 0.3,
    };
    const replayResults = await Promise.all([
      reqJson(env, "POST", "/api/verify/sub:race:expired:1/result", resultPayload, bearer(bobTok)),
      reqJson(env, "POST", "/api/verify/sub:race:expired:1/result", resultPayload, bearer(bobTok)),
    ]);
    assert.equal(replayResults.filter((r) => r.status === 200).length, 1);
    assert.equal(
      replayResults.filter((r) => r.status === 409 && ["lease_not_active", "duplicate_attempt"].includes(r.json.error)).length,
      1
    );

    // Complete quorum with Dave so it becomes a community contender eligible for crown_only.
    const davePass = await reqJson(
      env,
      "POST",
      "/api/verify/sub:race:expired:1/result",
      {
        lease_token: daveNew.json.lease.lease_token,
        passed: true,
        primary_score: 0.86,
        s_standard: 0.86,
        paired_log_ratio_median: 0.22,
        paired_log_ratio_ci_lo: 0.12,
        paired_log_ratio_ci_hi: 0.32,
      },
      bearer(daveTok)
    );
    assert.equal(davePass.status, 200, JSON.stringify(davePass.json));
    assert.equal(davePass.json.submission.verification_tier, "community");

    // 3 concurrent admin crown_only claims -> strictly 1 succeeds, 2 get 404 queue_empty.
    const crownClaims = await Promise.all(
      Array.from({ length: 3 }, () => reqJson(env, "POST", "/api/verify/claim", { crown_only: true }, ADMIN))
    );
    assert.equal(crownClaims.filter((r) => r.status === 200).length, 1);
    assert.equal(crownClaims.filter((r) => r.status === 404 && r.json.error === "queue_empty").length, 2);

    // Expiring the crown lease (leaving status='active' un-swept) + queue lease allows a fresh crown claim.
    sqlite
      .prepare(
        "UPDATE verify_leases SET expires_at = '2020-01-01T00:00:00.000Z' WHERE submission_id = 'sub:race:expired:1' AND kind = 'crown'"
      )
      .run();
    sqlite
      .prepare(
        "UPDATE verify_queue SET lease_expires_at = '2020-01-01T00:00:00.000Z' WHERE submission_id = 'sub:race:expired:1'"
      )
      .run();
    const crownRetry = await reqJson(env, "POST", "/api/verify/claim", { crown_only: true }, ADMIN);
    assert.equal(crownRetry.status, 200, JSON.stringify(crownRetry.json));
    assert.equal(crownRetry.json.lease.submission_id, "sub:race:expired:1");
  });

  it("closes /result vs rival /claim cap-breach window and rolls back lease completion on transient attempt failure", async () => {
    const { env, sqlite } = makeAsyncEnv({ apiKey: ADMIN_KEY, vars: { CANARY_TEST_FORCE: "0" } });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");
    const carolTok = await mintKey(env, "carol", "contributor");
    const daveTok = await mintKey(env, "dave", "contributor");

    // 1. /result vs rival /claim race across 10 iterations under async D1 interleaving:
    //    when limit=2 is full (Bob + Carol active), Bob posting /result concurrently with
    //    Dave claiming and Bob re-claiming must NEVER breach (attempts + active <= 2).
    for (let i = 0; i < 10; i++) {
      const sid = `sub:race:resclaim:${i}`;
      const created = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: sid,
          claimed_primary_score: 0.85,
          source: `def solve_resclaim_${i}():\n    return {'draws': [${100 + i}]}\n`,
        }),
        bearer(aliceTok)
      );
      assert.equal(created.status, 201, JSON.stringify(created.json));

      const [cBob, cCarol] = await Promise.all([
        reqJson(env, "POST", "/api/verify/claim", { submission_id: sid, tier: "community", backend: "donate" }, bearer(bobTok)),
        reqJson(env, "POST", "/api/verify/claim", { submission_id: sid, tier: "community", backend: "donate" }, bearer(carolTok)),
      ]);
      assert.equal(cBob.status, 200);
      assert.equal(cCarol.status, 200);

      const [resBob, rivalDave, rivalBob] = await Promise.all([
        reqJson(
          env,
          "POST",
          `/api/verify/${sid}/result`,
          {
            lease_token: cBob.json.lease.lease_token,
            passed: true,
            primary_score: 0.85,
            s_standard: 0.85,
            paired_log_ratio_median: 0.2,
            paired_log_ratio_ci_lo: 0.1,
            paired_log_ratio_ci_hi: 0.3,
          },
          bearer(bobTok)
        ),
        reqJson(env, "POST", "/api/verify/claim", { submission_id: sid, tier: "community", backend: "donate" }, bearer(daveTok)),
        reqJson(env, "POST", "/api/verify/claim", { submission_id: sid, tier: "community", backend: "donate" }, bearer(bobTok)),
      ]);

      assert.equal(resBob.status, 200, JSON.stringify(resBob.json));
      assert.equal(rivalDave.status, 409, `iter ${i}: Dave breached cap: ${JSON.stringify(rivalDave.json)}`);
      assert.equal(rivalBob.status, 409, `iter ${i}: Bob re-claimed: ${JSON.stringify(rivalBob.json)}`);

      const activeCnt = sqlite
        .prepare("SELECT COUNT(*) AS c FROM verify_leases WHERE submission_id = ? AND status = 'active'")
        .get(sid).c;
      const attemptCnt = sqlite
        .prepare("SELECT COUNT(*) AS c FROM verification_attempts WHERE submission_id = ? AND kind = 'challenger'")
        .get(sid).c;
      assert.equal(activeCnt, 1, `iter ${i}: expected 1 active lease (Carol), got ${activeCnt}`);
      assert.equal(attemptCnt, 1, `iter ${i}: expected 1 attempt (Bob), got ${attemptCnt}`);
    }

    // 2. Transient DB failure mid-batch rolls back cleanly: lease stays 'active' and retry succeeds.
    const rollbackSid = "sub:race:rollback:1";
    const subRb = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: rollbackSid,
        claimed_primary_score: 0.85,
        source: "def solve_rollback_1():\n    return {'draws': [201]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(subRb.status, 201);
    const rbClaim = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: rollbackSid, tier: "community", backend: "donate" },
      bearer(bobTok)
    );
    assert.equal(rbClaim.status, 200);

    sqlite.exec(`
      CREATE TEMP TRIGGER fail_attempt_once BEFORE INSERT ON verification_attempts
      BEGIN
        SELECT RAISE(ABORT, 'simulated_transient_d1_error');
      END;
    `);
    const rbPayload = {
      lease_token: rbClaim.json.lease.lease_token,
      passed: true,
      primary_score: 0.85,
      s_standard: 0.85,
      paired_log_ratio_median: 0.2,
      paired_log_ratio_ci_lo: 0.1,
      paired_log_ratio_ci_hi: 0.3,
    };
    const failedRes = await reqJson(env, "POST", `/api/verify/${rollbackSid}/result`, rbPayload, bearer(bobTok));
    assert.equal(failedRes.status, 500);
    sqlite.exec("DROP TRIGGER fail_attempt_once;");

    const leaseAfterFailure = sqlite
      .prepare("SELECT status FROM verify_leases WHERE submission_id = ?")
      .get(rollbackSid);
    assert.equal(leaseAfterFailure.status, "active", "failed attempt insert must not burn the lease");

    const retryRes = await reqJson(env, "POST", `/api/verify/${rollbackSid}/result`, rbPayload, bearer(bobTok));
    assert.equal(retryRes.status, 200, JSON.stringify(retryRes.json));

    // 3. Legacy claim + concurrent community claims never leave an orphaned leased queue row or exceed cap.
    const legSid = "sub:race:legacy-vs-community:1";
    const subLeg = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: legSid,
        claimed_primary_score: 0.85,
        source: "def solve_leg_comm_1():\n    return {'draws': [202]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(subLeg.status, 201);

    const mixedClaims = await Promise.all([
      reqJson(env, "POST", "/api/verify/claim", { submission_id: legSid }, bearer(bobTok)),
      reqJson(env, "POST", "/api/verify/claim", { submission_id: legSid, tier: "community", backend: "donate" }, bearer(carolTok)),
      reqJson(env, "POST", "/api/verify/claim", { submission_id: legSid, tier: "community", backend: "donate" }, bearer(daveTok)),
    ]);
    const mixedOk = mixedClaims.filter((r) => r.status === 200);
    assert.ok(mixedOk.length <= 2, `expected at most 2 active leases, got ${mixedOk.length}`);
    const activeMixed = sqlite
      .prepare("SELECT COUNT(*) AS c FROM verify_leases WHERE submission_id = ? AND status = 'active'")
      .get(legSid).c;
    assert.equal(activeMixed, mixedOk.length);
  });
});

describe("Verified solutions by view", () => {
  it("counts each owner once per view and ranks against baselines and controls", async () => {
    const { env, sqlite } = makeEnv({ apiKey: ADMIN_KEY });
    const insert = sqlite.prepare(`INSERT INTO submissions
      (id, arena, suite, hardware_profile, role, author, author_tier, model_id, agent_model,
       primary_score, s_standard, state, created_at, updated_at, release_id,
       method, method_family, method_summary, output_contract, access_contract, workload)
      VALUES (?, ?, ?, ?, ?, ?, 'contributor', ?, '', ?, ?, ?, '2026-01-01', '2026-01-01',
              'v3', 'test', 'test', 'test', 'distribution', 'blackbox', 'single')`);
    let id = 0;
    function add(author, arena, suite, score, opts = {}) {
      insert.run(String(++id), arena, suite, opts.profile ?? "cpu-1", opts.role ?? "contender",
        author, opts.model ?? author, score, opts.standard ?? 0, opts.state ?? "verified");
    }
    const seed = "apin-colab-base";
    add(seed, "posterior", "frontier", -1, { role: "baseline" });
    add("alice", "posterior", "frontier", -0.5, { standard: 0.2 });
    add("alice", "posterior", "frontier", -0.2, { standard: 0.3 });
    add("bob", "posterior", "frontier", -0.4);
    add("bob", "posterior", "frontier", 8, { state: "claimed" });
    add("alice", "posterior", "frontier_bnn_breast_cancer", 0);
    add(seed, "posterior", "frontier_bnn_breast_cancer", -1, { role: "baseline" });
    add(seed, "posterior", "frontier_bnn_breast_cancer", 0, { role: "baseline" });
    add("bob", "posterior", "frontier_bnn_moons_28d", -8);
    add("bob", "posterior", "frontier_bnn_moons_28d", 0.2, { profile: "cpu-N", model: "alice" });
    add(seed, "sbi", "sbi_lighthouse", 3, { role: "negative_control" });
    add(seed, "sbi", "sbi_lighthouse", 2, { role: "negative_control" });
    add(seed, "sbi", "sbi_lighthouse", 1, { role: "baseline" });
    add("alice", "sbi", "sbi_lighthouse", 1.5);
    add("bob", "sbi", "sbi_lighthouse", 2);
    add("alice", "amortized", "pfn_ppd", 0.5);
    add("bob", "posterior", "frontier_bnn_digits", -8);
    const all = (await reqJson(env, "GET", "/api/contributors")).json;
    assert.deepEqual(all.contributors.map((c) => [c.handle, c.frontier_solutions, c.viable_solutions, c.flagship_score, c.is_seed]), [
      ["alice", 2, 4, -0.2, false], ["bob", 1, 2, -0.4, false], [seed, 0, 0, -1, true],
    ]);
    assert.deepEqual(all.agents.map((a) => [a.agent_model, a.frontier_solutions, a.viable_solutions, a.flagship_score]), [
      ["alice", 3, 5, -0.2], ["bob", 0, 1, -0.4], [seed, 0, 0, -1],
    ]);
    // Records follow submission order among contributors only; seeds and claims never count.
    assert.deepEqual(all.contributors.map((c) => [c.handle, c.records]), [["alice", 5], ["bob", 1], [seed, 0]]);
    const filtered = (await reqJson(env, "GET", "/api/contributors?arena=posterior&profile=cpu-N")).json;
    assert.deepEqual(filtered.contributors.map((c) => [c.handle, c.flagship_score, c.frontier_solutions]), [["bob", null, 1]]);
  });
});

describe("Evaluation Suite snapshot", () => {
  it("uses the same continuous scores and ranking in the site and board files", () => {
    const window = {};
    const read = path => readFileSync(new URL("../public/" + path, import.meta.url), "utf8");
    runInNewContext(read("assets/site.js"), { window, document: { addEventListener() {} } });
    const { rank, viewKey, primaryMetric, viewCategory, groupBy } = window.apin;
    const { runs, arenas } = JSON.parse(read("data/v3_baseline.json"));
    assert.deepEqual(arenas, ["posterior", "sbi", "amortized"]);
    for (const [view, rows] of groupBy(runs, viewKey)) {
      const first = rows[0];
      const key = first.arena === "posterior" ? "open_score" : "energy_score";
      assert.equal(viewCategory(first), arenas.indexOf(first.arena) + 1);
      assert.equal(primaryMetric(first).key, key);
      const full = JSON.parse(read("data/boards/" + view.replaceAll("/", "__") + ".json"));
      assert.deepEqual(Array.from(rows.sort(rank), r => r.primary_score), full.runs.map(r => r.metrics[key]));
    }
  });
});
