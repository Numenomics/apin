import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { ADMIN, ADMIN_KEY, bearer, makeEnv, mintKey, reqJson, sampleSubmission } from "./helpers.mjs";

describe("Flywheel v3 verification leases, Pareto, negative memory, DuoDiscover fidelity, notes/claims/search & MCP", () => {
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
    await reqJson(env, "POST", "/api/submissions", sampleSubmission({ id: "sub:v:fail", method: "broken_hmc" }), bearer(aliceTok));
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
        suite: "gpu",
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
        suite: "gpu",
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
          arena: "evidence",
          output_contract: "evidence",
          suite: "core",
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
    // 5 posterior obs = 10 pairs + 2 evidence obs = 1 pair => 11 within-view pairs (NOT C(7,2)=21!)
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
