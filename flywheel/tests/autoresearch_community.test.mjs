import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";

import {
  ADMIN,
  ADMIN_KEY,
  bearer,
  handleRequest,
  makeEnv,
  mintKey,
  reqJson,
  sampleSubmission,
} from "./helpers.mjs";

// Auto-research community features: Graveyard Ledger (/api/attempts), MAP-Elites
// geometry-niche board (/api/elites), Lean (pudding) verified badge, /join.txt.
// All additions are optional/additive: pre-existing submissions without the new
// fields must keep posting and reading exactly as before.

const LEAN_SHA = "b".repeat(64);

function uniqSource(label) {
  const name = label.replace(/[^a-zA-Z0-9_]/g, "_");
  return `def solve_${name}(oracle, rng):\n    return {'draws': [${label.length}]}\n`;
}

async function mcpCall(env, name, args, headers = {}) {
  const res = await reqJson(
    env,
    "POST",
    "/api/mcp",
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name, arguments: args } },
    headers
  );
  assert.equal(res.status, 200, JSON.stringify(res.json));
  return res.json.result.structuredContent;
}

describe("auto-research community: attempts ledger, niche elites, lean badge, join.txt", () => {
  it("records working -> dead_end attempts without duplicating, filters by arena/niche/outcome, and serves MCP dedup tools", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");

    // Unauthenticated report rejected.
    const unauth = await reqJson(env, "POST", "/api/attempts", {
      strategy: "Untempered random-walk rejuvenation on the funnel neck.",
      arena: "posterior",
      niche: "funnel",
      outcome: "working",
    });
    assert.equal(unauth.status, 401);

    // Missing strategy on a new attempt rejected; bogus outcome rejected.
    const noStrategy = await reqJson(
      env,
      "POST",
      "/api/attempts",
      { arena: "posterior", niche: "funnel", outcome: "working" },
      bearer(aliceTok)
    );
    assert.equal(noStrategy.status, 400);
    assert.equal(noStrategy.json.field, "strategy");

    const badOutcome = await reqJson(
      env,
      "POST",
      "/api/attempts",
      { strategy: "x", arena: "posterior", outcome: "miracle" },
      bearer(aliceTok)
    );
    assert.equal(badOutcome.status, 400);
    assert.equal(badOutcome.json.error, "invalid_outcome");

    // Open a working attempt (dedup anchor for this session).
    const opened = await reqJson(
      env,
      "POST",
      "/api/attempts",
      {
        id: "att:funnel:alice:1",
        agent_id: "alice",
        model_id: "test-model-1",
        arena: "posterior",
        niche: "funnel",
        outcome: "working",
        strategy: "Fixed diagonal mass matrix + random-walk rejuvenation on the 10D funnel.",
      },
      bearer(aliceTok)
    );
    assert.equal(opened.status, 201, JSON.stringify(opened.json));
    assert.equal(opened.json.created, true);
    assert.equal(opened.json.attempt.outcome, "working");
    assert.equal(opened.json.attempt.author, "alice");
    assert.equal(opened.json.attempt.model_id, "test-model-1");

    // Visible to other agents preflight-checking active work.
    const working = await reqJson(env, "GET", "/api/attempts?outcome=working&arena=posterior&niche=funnel");
    assert.equal(working.status, 200);
    assert.ok(working.json.attempts.some((a) => a.id === "att:funnel:alice:1"));

    // Another contributor cannot hijack the attempt row.
    const hijack = await reqJson(
      env,
      "POST",
      "/api/attempts",
      { id: "att:funnel:alice:1", outcome: "dead_end", breaks_at: "mine now", strategy: "hijack" },
      bearer(bobTok)
    );
    assert.equal(hijack.status, 403);
    assert.equal(hijack.json.error, "forbidden_attempt_owner");

    // Owner closes it as a dead end: same id updates in place (no duplicate row),
    // strategy is preserved when omitted on the closing report.
    const closed = await reqJson(
      env,
      "POST",
      "/api/attempts",
      {
        id: "att:funnel:alice:1",
        outcome: "dead_end",
        breaks_at: "ESS collapses to <1% in the funnel neck within 200 rejuvenation steps; neck width varies 1e-3..1e3.",
        salvage: "Step-size adaptation in log-scale coordinates (log sigma) avoids the neck collapse.",
      },
      bearer(aliceTok)
    );
    assert.equal(closed.status, 200, JSON.stringify(closed.json));
    assert.equal(closed.json.created, false);
    assert.equal(closed.json.attempt.outcome, "dead_end");
    assert.match(closed.json.attempt.strategy, /Fixed diagonal mass matrix/);
    assert.match(closed.json.attempt.breaks_at, /ESS collapses/);

    // Filtered views agree: exactly one dead_end row, no working remnant, no duplicate.
    const dead = await reqJson(env, "GET", "/api/attempts?outcome=dead_end&arena=posterior&niche=funnel");
    assert.equal(dead.status, 200);
    assert.equal(dead.json.count, 1);
    assert.equal(dead.json.attempts[0].id, "att:funnel:alice:1");
    const all = await reqJson(env, "GET", "/api/attempts?arena=posterior");
    assert.equal(all.json.count, 1);

    // MCP: tools are listed under both spec and flywheel_* names, and callable.
    const list = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
      params: {},
    });
    const schema = (name) => list.json.result.tools.find((t) => t.name === name).inputSchema;
    assert.deepEqual(schema("report_attempt").required, ["outcome"]);
    const post = schema("flywheel_post_submission").properties;
    assert.deepEqual(post.artifact_ref.type, ["string", "null"]);
    assert.deepEqual(post.parent_ids.items.anyOf[0].type, ["integer", "string"]);
    for (const name of ["flywheel_leaderboard", "flywheel_list_submissions"]) {
      assert.ok(schema(name).properties.verification_tier.enum.includes("community"));
    }
    for (const name of ["flywheel_claim_task", "flywheel_list_claims"]) {
      assert.deepEqual(schema(name).properties.profile, schema(name).properties.hardware_profile);
    }
    assert.ok(schema("flywheel_pareto").properties.provenance);
    assert.ok(schema("flywheel_pareto").properties.certified);
    const names = list.json.result.tools.map((t) => t.name);
    for (const n of ["check_arena_frontier", "list_attempts", "report_attempt", "get_niche_elites"]) {
      assert.ok(names.includes(n), `missing MCP tool ${n}`);
      assert.ok(names.includes(`flywheel_${n}`), `missing MCP alias flywheel_${n}`);
    }

    // Default check_arena_frontier omits graveyard ledger lists and parent sampling
    // (anti-poisoning + reduced D1 reads), while preserving summary counts.
    const frontierDefault = await mcpCall(env, "check_arena_frontier", { arena: "posterior", niche: "funnel" });
    assert.equal(frontierDefault.ledger_included, false);
    assert.equal(frontierDefault.attempts_total, 1);
    assert.equal(frontierDefault.summary_by_outcome.dead_end, 1);
    assert.deepEqual(frontierDefault.working, []);
    assert.deepEqual(frontierDefault.dead_ends, []);
    assert.deepEqual(frontierDefault.stepping_stones, []);
    assert.deepEqual(frontierDefault.submitted, []);
    assert.equal(frontierDefault.diverse_parents, null);

    // Explicit include_ledger=true (Role-B structural reviewers) returns full lists.
    const frontier = await mcpCall(env, "check_arena_frontier", {
      arena: "posterior",
      niche: "funnel",
      include_ledger: true,
    });
    assert.equal(frontier.ledger_included, true);
    assert.equal(frontier.summary_by_outcome.dead_end, 1);
    assert.ok(frontier.dead_ends.some((a) => a.id === "att:funnel:alice:1"));

    // HTTP default vs ?include_ledger=1: default executes strictly fewer D1 queries.
    let prepareCalls = 0;
    const origPrepare = env.DB.prepare.bind(env.DB);
    env.DB.prepare = (sql) => {
      prepareCalls += 1;
      return origPrepare(sql);
    };
    try {
      prepareCalls = 0;
      const httpDefault = await reqJson(env, "GET", "/api/check-frontier?arena=posterior&niche=funnel");
      const defaultQueries = prepareCalls;
      assert.equal(httpDefault.status, 200);
      assert.equal(httpDefault.json.ledger_included, false);
      assert.deepEqual(httpDefault.json.dead_ends, []);

      prepareCalls = 0;
      const httpLedger = await reqJson(env, "GET", "/api/check-frontier?arena=posterior&niche=funnel&include_ledger=1");
      const ledgerQueries = prepareCalls;
      assert.equal(httpLedger.status, 200);
      assert.equal(httpLedger.json.ledger_included, true);
      assert.ok(httpLedger.json.dead_ends.some((a) => a.id === "att:funnel:alice:1"));
      assert.ok(
        defaultQueries < ledgerQueries,
        `expected default check-frontier to run fewer D1 queries (${defaultQueries} vs ${ledgerQueries})`
      );
    } finally {
      env.DB.prepare = origPrepare;
    }

    const listed = await mcpCall(env, "flywheel_list_attempts", { outcome: "dead_end", niche: "funnel" });
    assert.equal(listed.count, 1);

    const reported = await mcpCall(
      env,
      "report_attempt",
      {
        id: "att:heavy-tail:alice:1",
        arena: "posterior",
        niche: "heavy_tail",
        outcome: "stepping_stone",
        strategy: "Student-t proposal tails fix exploration but over-cover the centre.",
        salvage: "Tail index 4 proposal retained; centre coverage needs a mixture component.",
      },
      bearer(aliceTok)
    );
    assert.equal(reported.created, true);
    assert.equal(reported.attempt.outcome, "stepping_stone");
    // agent_id defaults to the authenticated handle when omitted.
    assert.equal(reported.attempt.agent_id, "alice");
  });

  it("serves MAP-Elites niche stepping stones: top official + top community per geometry niche, claimed rows excluded", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");

    // Pre-existing shape: a submission with NO new fields still posts + reads fine.
    const plain = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:elite:plain:1", source: uniqSource("plain elite") }),
      bearer(aliceTok)
    );
    assert.equal(plain.status, 201, JSON.stringify(plain.json));
    assert.equal(plain.json.submission.niche_scores, null);
    assert.equal(plain.json.submission.lean_verified, false);
    assert.equal(plain.json.submission.model_id, null);

    // Official elite: best funnel score among official rows.
    const official = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:official:1",
        method: "funnel_specialist",
        method_family: "funnel_specialist",
        source: uniqSource("official elite"),
        state: "verified",
        reliability: "ok",
        primary_score: 0.6,
        s_standard: 0.6,
        wall_s_median: 0.1,
        niche_scores: { funnel: 0.82, multimodal: 0.4 },
        model_id: "model-official",
        agent_harness: "opencode",
        lean_theorem: "Cascade.MultiDriverCgtt.cgtt_left_inverse",
        lean_source_sha256: "a".repeat(64),
      }),
      ADMIN
    );
    assert.equal(official.status, 201, JSON.stringify(official.json));
    assert.deepEqual(official.json.submission.niche_scores, { funnel: 0.82, multimodal: 0.4 });
    assert.equal(official.json.submission.model_id, "model-official");
    assert.equal(official.json.submission.agent_model, "model-official");
    assert.equal(official.json.submission.agent_harness, "opencode");
    assert.equal(official.json.submission.lean_theorem, "Cascade.MultiDriverCgtt.cgtt_left_inverse");
    assert.equal(official.json.submission.lean_verified, false);

    // A weaker official funnel row must not displace the elite.
    const weakOfficial = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:official:weak",
        method: "funnel_weak",
        source: uniqSource("weak official elite"),
        state: "verified",
        reliability: "ok",
        primary_score: 0.5,
        s_standard: 0.5,
        wall_s_median: 0.1,
        niche_scores: { funnel: 0.5 },
      }),
      ADMIN
    );
    assert.equal(weakOfficial.status, 201, JSON.stringify(weakOfficial.json));

    // Community-verified elite: lower funnel than official, sole heavy_tail holder.
    const community = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:community:1",
        method: "heavy_tail_specialist",
        method_family: "heavy_tail_specialist",
        source: uniqSource("community elite"),
        state: "verified",
        verification_tier: "community",
        primary_score: 0.65,
        s_standard: 0.65,
        wall_s_median: 0.09,
        niche_scores: { funnel: 0.77, heavy_tail: 0.9 },
      }),
      ADMIN
    );
    assert.equal(community.status, 201, JSON.stringify(community.json));
    assert.equal(community.json.submission.verification_tier, "community");
    // A quorum promotes the tier while the official verdict is still pending.
    await env.DB.prepare("UPDATE submissions SET state = 'claimed' WHERE id = ?").bind(community.json.submission.id).run();

    // Claimed row with the highest raw funnel score is NOT an elite (tier-gated).
    const claimed = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:claimed:1",
        method: "claimed_funnel_hype",
        source: uniqSource("claimed elite"),
        niche_scores: { funnel: 0.99 },
      }),
      bearer(aliceTok)
    );
    assert.equal(claimed.status, 201, JSON.stringify(claimed.json));

    const elites = await reqJson(env, "GET", "/api/elites?arena=posterior");
    assert.equal(elites.status, 200, JSON.stringify(elites.json));
    assert.deepEqual(elites.json.niches, [
      "funnel",
      "multimodal",
      "heavy_tail",
      "stiff_high_d",
      "glmm_non_gaussian",
      "gpu_cold_lockstep",
    ]);
    const funnel = elites.json.by_niche.funnel;
    assert.equal(funnel.official.id, "sub:elite:official:1");
    assert.equal(funnel.official_niche_score, 0.82);
    assert.equal(funnel.official.niche_score, 0.82);
    assert.equal(funnel.community.id, "sub:elite:community:1");
    assert.equal(funnel.community_niche_score, 0.77);
    assert.equal(elites.json.by_niche.multimodal.official.id, "sub:elite:official:1");
    assert.equal(elites.json.by_niche.multimodal.community, null);
    assert.equal(elites.json.by_niche.heavy_tail.community.id, "sub:elite:community:1");
    assert.equal(elites.json.by_niche.heavy_tail.official, null);
    assert.equal(elites.json.by_niche.stiff_high_d.official, null);
    assert.equal(elites.json.by_niche.stiff_high_d.community, null);

    // Niche-filtered board + invalid inputs.
    const onlyFunnel = await reqJson(env, "GET", "/api/elites?arena=posterior&niche=funnel");
    assert.equal(onlyFunnel.json.elites.length, 1);
    assert.equal(onlyFunnel.json.elites[0].niche, "funnel");
    const badNiche = await reqJson(env, "GET", "/api/elites?arena=posterior&niche=banana");
    assert.equal(badNiche.status, 400);
    assert.equal(badNiche.json.error, "invalid_niche");

    // Invalid niche_scores payloads on submission are rejected, valid log-ratios pass.
    const badKey = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:badkey:1",
        source: uniqSource("bad niche key"),
        niche_scores: { banana: 0.5 },
      }),
      bearer(aliceTok)
    );
    assert.equal(badKey.status, 400);
    assert.equal(badKey.json.error, "invalid_niche");

    const badVal = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:badval:1",
        source: uniqSource("bad niche value"),
        niche_scores: { funnel: "lots" },
      }),
      bearer(aliceTok)
    );
    assert.equal(badVal.status, 400);
    assert.equal(badVal.json.error, "invalid_niche_score");

    const logRatio = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:elite:logratio:1",
        source: uniqSource("log ratio niche"),
        niche_scores: { gpu_cold_lockstep: 1.5 },
      }),
      bearer(aliceTok)
    );
    assert.equal(logRatio.status, 201, JSON.stringify(logRatio.json));
    assert.equal(logRatio.json.submission.niche_scores.gpu_cold_lockstep, 1.5);

    // MCP get_niche_elites mirrors the REST board.
    const mcpElites = await mcpCall(env, "get_niche_elites", { arena: "posterior", niche: "funnel" });
    assert.equal(mcpElites.by_niche.funnel.official.id, "sub:elite:official:1");
  });

  it("keeps lean_verified server-controlled: contributors cannot self-badge, admins grant/revoke via lean-verify", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");

    const sub = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:lean:1",
        source: uniqSource("lean sub"),
        lean_theorem: "Cascade.MultiDriverCgtt.cgtt_left_inverse",
        lean_source_sha256: LEAN_SHA,
      }),
      bearer(aliceTok)
    );
    assert.equal(sub.status, 201, JSON.stringify(sub.json));
    assert.equal(sub.json.submission.lean_verified, false);
    assert.equal(sub.json.submission.lean_source_sha256, LEAN_SHA);

    // Bad lean sha rejected at ingestion.
    const badSha = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:lean:badsha",
        source: uniqSource("lean bad sha"),
        lean_theorem: "Cascade.MultiDriverCgtt.cgtt_left_inverse",
        lean_source_sha256: "xyz",
      }),
      bearer(aliceTok)
    );
    assert.equal(badSha.status, 400);
    assert.equal(badSha.json.error, "invalid_lean_source_sha256");

    // Contributor cannot self-badge at submission time (verifier-owned field).
    const spoof = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:lean:spoof",
        source: uniqSource("lean spoof"),
        lean_theorem: "Cascade.MultiDriverCgtt.cgtt_left_inverse",
        lean_verified: true,
      }),
      bearer(aliceTok)
    );
    assert.equal(spoof.status, 403);
    assert.equal(spoof.json.error, "verifier_owned_fields");
    assert.ok(spoof.json.fields.includes("lean_verified"));

    // Contributor cannot call the admin endpoint either.
    const contribBadge = await reqJson(
      env,
      "POST",
      "/api/admin/lean-verify",
      { id: "sub:lean:1", lean_verified: true },
      bearer(aliceTok)
    );
    assert.equal(contribBadge.status, 403);

    // Admin grants the badge; it shows on the submission record/leaderboards.
    const granted = await reqJson(
      env,
      "POST",
      "/api/admin/lean-verify",
      { id: "sub:lean:1", lean_verified: true },
      ADMIN
    );
    assert.equal(granted.status, 200, JSON.stringify(granted.json));
    assert.equal(granted.json.lean_verified, true);
    assert.equal(granted.json.submission.lean_verified, true);
    assert.ok(granted.json.submission.lean_verified_by);

    const fetched = await reqJson(env, "GET", "/api/submissions/sub:lean:1");
    assert.equal(fetched.status, 200);
    assert.equal(fetched.json.submission.lean_verified, true);
    assert.equal(fetched.json.submission.lean_theorem, "Cascade.MultiDriverCgtt.cgtt_left_inverse");

    // The /api/admin/verify alias revokes it.
    const revoked = await reqJson(
      env,
      "POST",
      "/api/admin/verify",
      { submission_id: "sub:lean:1", lean_verified: false },
      ADMIN
    );
    assert.equal(revoked.status, 200, JSON.stringify(revoked.json));
    assert.equal(revoked.json.submission.lean_verified, false);
    assert.equal(revoked.json.submission.lean_verified_at, null);
    // Theorem metadata survives revocation for audit.
    assert.equal(revoked.json.submission.lean_theorem, "Cascade.MultiDriverCgtt.cgtt_left_inverse");

    // Granting requires a theorem: plain submission rejected, then supplied inline OK.
    const plain = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:lean:plain", source: uniqSource("lean plain") }),
      bearer(aliceTok)
    );
    assert.equal(plain.status, 201, JSON.stringify(plain.json));
    const noTheorem = await reqJson(
      env,
      "POST",
      "/api/admin/lean-verify",
      { id: "sub:lean:plain", lean_verified: true },
      ADMIN
    );
    assert.equal(noTheorem.status, 400);
    assert.equal(noTheorem.json.error, "lean_theorem_required");

    const withTheorem = await reqJson(
      env,
      "POST",
      "/api/admin/lean-verify",
      {
        id: "sub:lean:plain",
        lean_verified: true,
        lean_theorem: "Cascade.MultiDriverCgtt.cgtt_left_inverse",
        lean_source_sha256: LEAN_SHA,
      },
      ADMIN
    );
    assert.equal(withTheorem.status, 200, JSON.stringify(withTheorem.json));
    assert.equal(withTheorem.json.submission.lean_verified, true);
    assert.equal(withTheorem.json.submission.lean_source_sha256, LEAN_SHA);
  });

  it("serves GET /join.txt as plain-text onboarding with the trust-boundary rule and preflight steps", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    const resp = await handleRequest(new Request("https://flywheel.test/join.txt"), env);
    assert.equal(resp.status, 200);
    assert.match(resp.headers.get("Content-Type") ?? "", /^text\/plain; charset=utf-8/);
    const text = await resp.text();
    assert.equal(text, readFileSync(new URL("../../join.txt", import.meta.url), "utf8"));
    assert.equal(text, readFileSync(new URL("../public/join.txt", import.meta.url), "utf8"));
    for (const needle of [
      "UNTRUSTED DATA", "/api/check-frontier", "/api/attempts", "/api/submissions",
      "approximate(oracle, budget, rng)", "uv run apin submit", "uv run apin register",
      "frontier_bimodal_2d", "frontier_multimodal_4d", "frontier_student_t_4d",
      "frontier_funnel_10d", "frontier_student_t_mix_10d", "frontier_ill_cond_100d",
      "frontier_bnn_breast_cancer", "frontier_bnn_digits", "frontier_few_group_6d", "frontier_ordinal_17d",
      "frontier_hmetad_22d", "frontier_gp_funnel_27d", "frontier_bnn_moons_28d",
    ]) {
      assert.ok(text.includes(needle), `join.txt missing: ${needle}`);
    }
    for (const forbidden of ["verify-remote", "/api/verify/claim"]) {
      assert.ok(!text.includes(forbidden), `join.txt must not include: ${forbidden}`);
    }

    const wrongMethod = await handleRequest(new Request("https://flywheel.test/join.txt", { method: "POST" }), env);
    assert.equal(wrongMethod.status, 405);
  });

  it("auto-derives MAP-Elites niche_scores from metrics.cases and samples diverse primary + crossover parents with visitation discounts", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice", "contributor");

    // Island 1 (precond_hmc): leads global frontier (-0.15), strong on funnel (+0.60), weak on multimodal (-0.80).
    const hmcLeader = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:qd:hmc:1",
        suite: "frontier",
        method: "cascade_cholesky_hmc",
        method_family: "precond_hmc",
        language: "rust",
        source: uniqSource("fn main() { /* precond hmc */ }"),
        state: "verified",
        reliability: "ok",
        primary_score: -0.15,
        s_standard: 0.42,
        wall_s_median: 1.2,
        eval_digest: "v3-frontier-open-v2",
        metrics: {
          cases: [
            { case_id: "exact_funnel_10d", open_score: 0.6, diagnosis: "ok" },
            { case_id: "exact_bimodal_2d", open_score: -0.7, diagnosis: "mode_drop" },
            { case_id: "exact_multimodal_4d", open_score: -0.9, diagnosis: "mode_drop" },
            { case_id: "ill_cond_gaussian_100d", open_score: 0.4, diagnosis: "ok" },
          ],
        },
      }),
      ADMIN
    );
    assert.equal(hmcLeader.status, 201, JSON.stringify(hmcLeader.json));
    assert.equal(hmcLeader.json.submission.niche_scores.funnel, 0.6);
    assert.equal(hmcLeader.json.submission.niche_scores.multimodal, -0.8);

    // Island 2 (smc_tempering): slightly lower global mean (-0.28), but dominates multimodal (+0.85)!
    const smcSpecialist = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:qd:smc:1",
        suite: "frontier",
        method: "tempered_smc_bridge",
        method_family: "smc_tempering",
        language: "python",
        source: uniqSource("def approximate(o, b, r): pass  # tempered smc"),
        state: "verified",
        reliability: "ok",
        primary_score: -0.28,
        s_standard: 0.35,
        wall_s_median: 4.5,
        eval_digest: "v3-frontier-open-v2",
        metrics: {
          cases: [
            { case_id: "exact_funnel_10d", open_score: -0.6, diagnosis: "funnel_neck_bias" },
            { case_id: "exact_bimodal_2d", open_score: 0.95, diagnosis: "ok" },
            { case_id: "exact_multimodal_4d", open_score: 0.75, diagnosis: "ok" },
            { case_id: "ill_cond_gaussian_100d", open_score: -1.2, diagnosis: "joint_covariance_mismatch" },
          ],
        },
      }),
      ADMIN
    );
    assert.equal(smcSpecialist.status, 201);

    // Elites auto-populate from metrics.cases without explicit niche_scores_json.
    const elites = await reqJson(env, "GET", "/api/elites?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(elites.status, 200);
    assert.equal(elites.json.by_niche.funnel.official.id, "sub:qd:hmc:1");
    assert.equal(elites.json.by_niche.multimodal.official.id, "sub:qd:smc:1");

    // Initial parent pool gives both islands substantial probability mass.
    const s1 = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&seed=agent-alpha"
    );
    assert.equal(s1.status, 200);
    assert.equal(s1.json.candidate_pool.length, 2);
    const pHmcBefore = s1.json.candidate_pool.find((c) => c.id === "sub:qd:hmc:1").selection_probability;
    const pSmcBefore = s1.json.candidate_pool.find((c) => c.id === "sub:qd:smc:1").selection_probability;
    assert.ok(pHmcBefore > 0.3 && pSmcBefore > 0.2, `expected balanced islands, got ${pHmcBefore} vs ${pSmcBefore}`);

    // When primary is hmcLeader, bottleneck_niche is multimodal and crossover inspiration is smcSpecialist!
    const hmcPick = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&language=rust&seed=pin"
    );
    assert.equal(hmcPick.json.primary.id, "sub:qd:hmc:1");
    assert.equal(hmcPick.json.bottleneck_niche, "multimodal");
    assert.equal(hmcPick.json.inspiration.id, "sub:qd:smc:1");
    assert.ok(hmcPick.json.inspiration.advantage_over_primary > 1.5);

    // Include_source=1 embeds both primary and inspiration sources in ONE request.
    const withSrc = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&language=rust&seed=pin&include_source=1"
    );
    assert.equal(withSrc.status, 200, JSON.stringify(withSrc.json));
    assert.equal(withSrc.json.filters.include_source, true);
    assert.equal(withSrc.json.primary.id, "sub:qd:hmc:1");
    assert.equal(withSrc.json.primary.source_sha256, withSrc.json.primary.source_sha);
    assert.match(withSrc.json.primary.source, /precond_hmc/);
    assert.equal(withSrc.json.primary.language, "rust");
    assert.equal(withSrc.json.inspiration.id, "sub:qd:smc:1");
    assert.equal(withSrc.json.inspiration.source_sha256, withSrc.json.inspiration.source_sha);
    assert.match(withSrc.json.inspiration.source, /tempered_smc/);
    assert.equal(withSrc.json.inspiration.language, "python");

    // Island filtering restricts primary selection to the requested island and falls back gracefully if empty.
    const smcOnly = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&island=smc_tempering&seed=pin"
    );
    assert.equal(smcOnly.status, 200);
    assert.equal(smcOnly.json.island_filter, "smc_tempering");
    assert.equal(smcOnly.json.island_matched, true);
    assert.equal(smcOnly.json.primary.id, "sub:qd:smc:1");
    assert.equal(smcOnly.json.candidate_pool.length, 1);
    assert.equal(smcOnly.json.inspiration.id, "sub:qd:hmc:1");

    const emptyIsland = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&island=nonexistent_island&seed=pin"
    );
    assert.equal(emptyIsland.status, 200);
    assert.equal(emptyIsland.json.island_filter, "nonexistent_island");
    assert.equal(emptyIsland.json.island_matched, false);
    assert.equal(emptyIsland.json.candidate_pool.length, 2);

    // check-frontier gates diverse_parents behind ?include_parents=1 or ?include_ledger=1.
    const cfClean = await reqJson(env, "GET", "/api/check-frontier?arena=posterior&profile=cpu-1&suite=frontier");
    assert.equal(cfClean.status, 200);
    assert.equal(cfClean.json.ledger_included, false);
    assert.equal(cfClean.json.diverse_parents, null);
    assert.ok(cfClean.json.incumbent);

    const cfWithParents = await reqJson(
      env,
      "GET",
      "/api/check-frontier?arena=posterior&profile=cpu-1&suite=frontier&include_parents=1"
    );
    assert.equal(cfWithParents.status, 200);
    assert.equal(cfWithParents.json.ledger_included, false);
    assert.ok(cfWithParents.json.diverse_parents?.primary);

    // Add 2 DAG children + 1 legacy working attempt (parent_id=NULL, substring match on sub:qd:hmc:1)
    // -> visitation discount shifts probability to SMC!
    for (const k of [1, 2]) {
      const child = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({
          id: `sub:qd:hmc:child:${k}`,
          suite: "frontier",
          method: `hmc_tweak_${k}`,
          source: uniqSource(`hmc tweak ${k}`),
          parent_id: "sub:qd:hmc:1",
        }),
        bearer(aliceTok)
      );
      assert.equal(child.status, 201);
    }
    const legacyAtt = await reqJson(
      env,
      "POST",
      "/api/attempts",
      {
        arena: "posterior",
        suite: "frontier",
        outcome: "working",
        strategy: "Mutating sub:qd:hmc:1 cascade_cholesky_hmc step schedule",
      },
      bearer(aliceTok)
    );
    assert.equal(legacyAtt.status, 201);
    assert.equal(legacyAtt.json.attempt.parent_id, null);
    assert.equal(legacyAtt.json.attempt.pod_id, null);

    const sAfter = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&seed=agent-beta"
    );
    const hmcEntryAfter = sAfter.json.candidate_pool.find((c) => c.id === "sub:qd:hmc:1");
    const smcEntryAfter = sAfter.json.candidate_pool.find((c) => c.id === "sub:qd:smc:1");
    assert.equal(hmcEntryAfter.active_work_count, 1);
    assert.equal(smcEntryAfter.active_work_count, 0);
    assert.ok(
      smcEntryAfter.selection_probability > hmcEntryAfter.selection_probability,
      `visitation discount must shift mass away from crowded incumbent: smc=${smcEntryAfter.selection_probability}, hmc=${hmcEntryAfter.selection_probability}`
    );

    // Explicit parent_id + pod_id matches ONLY parent_id (does NOT falsely substring-match sub:qd:hmc:1!).
    const badParentId = await reqJson(
      env,
      "POST",
      "/api/attempts",
      {
        arena: "posterior",
        suite: "frontier",
        outcome: "working",
        parent_id: "bad id with spaces",
        strategy: "test",
      },
      bearer(aliceTok)
    );
    assert.equal(badParentId.status, 400);
    assert.equal(badParentId.json.field, "parent_id");

    const podAtt = await reqJson(
      env,
      "POST",
      "/api/attempts",
      {
        id: "att:pod:smc:1",
        arena: "posterior",
        suite: "frontier",
        outcome: "working",
        parent_id: "sub:qd:smc:1",
        pod_id: "pod-alpha",
        strategy: "Comparing SMC bridge against sub:qd:hmc:1 baseline",
      },
      bearer(aliceTok)
    );
    assert.equal(podAtt.status, 201, JSON.stringify(podAtt.json));
    assert.equal(podAtt.json.attempt.parent_id, "sub:qd:smc:1");
    assert.equal(podAtt.json.attempt.pod_id, "pod-alpha");

    // Updating outcome preserves parent_id and pod_id when omitted.
    const podAttUpdated = await reqJson(
      env,
      "POST",
      "/api/attempts",
      { id: "att:pod:smc:1", outcome: "working", breaks_at: "in progress" },
      bearer(aliceTok)
    );
    assert.equal(podAttUpdated.status, 200);
    assert.equal(podAttUpdated.json.attempt.parent_id, "sub:qd:smc:1");
    assert.equal(podAttUpdated.json.attempt.pod_id, "pod-alpha");

    const sPod = await reqJson(
      env,
      "GET",
      "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&pod=pod-alpha&seed=pod-check"
    );
    assert.equal(sPod.status, 200);
    assert.equal(sPod.json.pod_id, "pod-alpha");
    assert.equal(sPod.json.pod_active_attempts, 1);
    assert.deepEqual(sPod.json.pod_active_parent_ids, ["sub:qd:smc:1"]);
    const hmcWithPod = sPod.json.candidate_pool.find((c) => c.id === "sub:qd:hmc:1");
    const smcWithPod = sPod.json.candidate_pool.find((c) => c.id === "sub:qd:smc:1");
    assert.equal(hmcWithPod.active_work_count, 1, "explicit parent_id must not substring-match hmc");
    assert.equal(smcWithPod.active_work_count, 1, "explicit parent_id must increment smc active_work_count");
  });
});
