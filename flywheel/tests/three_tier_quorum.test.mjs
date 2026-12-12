import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { ADMIN, ADMIN_KEY, bearer, makeEnv, mintKey, reqJson, sampleSubmission } from "./helpers.mjs";

// 3-Tier Paired-Against-Incumbent Community Benchmark & Donated-Compute Verification Funnel.
// Backward compatibility: these tests use EXPLICIT community claims (`tier: 'community'` /
// `backend: 'donate'`). Legacy claims (no tier/backend) keep the pre-3-tier single-pass contract
// asserted by core.test.mjs / verify_and_insights.test.mjs (1 contributor pass -> verified).

const WRONG_SHA = "0".repeat(64);

const EXPECTED_LEASE_KEYS = [
  "arena",
  "artifact_ref",
  "attempts",
  "hardware_profile",
  "lease_expires_at",
  "lease_token",
  "release_id",
  "source_sha256",
  "submission_id",
  "suite",
].sort();

async function seedIncumbent(env) {
  const res = await reqJson(
    env,
    "POST",
    "/api/submissions",
    sampleSubmission({
      id: "sub:inc:1",
      method: "nutpie_nuts",
      role: "baseline",
      suite: "frontier",
      state: "verified",
      primary_score: 0.7,
      s_standard: 0.7,
      wall_s_median: 0.2,
      source: "def incumbent_nuts(oracle, rng):\n    return {'draws': [1]}\n",
    }),
    ADMIN
  );
  assert.equal(res.status, 201, JSON.stringify(res.json));
  return { id: "sub:inc:1", sha: res.json.submission.source_sha };
}

function challengerBody(id, inc, overrides = {}) {
  const suffix = id.replace(/[^a-zA-Z0-9_]/g, "_");
  return sampleSubmission({
    id,
    suite: "frontier",
    source: `def solve_${suffix}(oracle, rng):\n    return {'draws': [2]}\n`,
    claimed_primary_score: 0.85,
    claimed_incumbent_id: inc.id,
    claimed_incumbent_sha256: inc.sha,
    claimed_paired_log_ratio_median: 0.2,
    claimed_paired_log_ratio_ci_lo: 0.08,
    claimed_paired_log_ratio_ci_hi: 0.32,
    claimed_bias_ess_per_1k_evals: 12.5,
    ...overrides,
  });
}

async function claimCommunity(env, token, submissionId) {
  return reqJson(
    env,
    "POST",
    "/api/verify/claim",
    { submission_id: submissionId, tier: "community", backend: "donate" },
    bearer(token)
  );
}

async function postDonorPass(env, token, leaseToken, submissionId, paired, primary = 0.8) {
  return reqJson(
    env,
    "POST",
    `/api/verify/${submissionId}/result`,
    {
      lease_token: leaseToken,
      passed: true,
      primary_score: primary,
      s_standard: primary > 1 ? 0.9 : primary,
      paired_log_ratio_median: paired.median,
      paired_log_ratio_ci_lo: paired.lo,
      paired_log_ratio_ci_hi: paired.hi,
      eval_digest: "v3ref-quorum",
    },
    bearer(token)
  );
}

async function makeCommunity(env, subId, inc, authorTok, donorA, donorB) {
  const sub = await reqJson(env, "POST", "/api/submissions", challengerBody(subId, inc), bearer(authorTok));
  assert.equal(sub.status, 201, JSON.stringify(sub.json));
  const claimA = await claimCommunity(env, donorA, subId);
  assert.equal(claimA.status, 200, JSON.stringify(claimA.json));
  const claimB = await claimCommunity(env, donorB, subId);
  assert.equal(claimB.status, 200, JSON.stringify(claimB.json));
  const passA = await postDonorPass(env, donorA, claimA.json.lease.lease_token, subId, {
    median: 0.2,
    lo: 0.1,
    hi: 0.3,
  });
  assert.equal(passA.status, 200, JSON.stringify(passA.json));
  const passB = await postDonorPass(
    env,
    donorB,
    claimB.json.lease.lease_token,
    subId,
    { median: 0.22, lo: 0.12, hi: 0.32 },
    0.82
  );
  assert.equal(passB.status, 200, JSON.stringify(passB.json));
  assert.equal(passB.json.submission.verification_tier, "community");
  return passB.json.submission;
}

describe("3-Tier Paired Community Quorum, Canary Trap & Crown Verification", () => {
  it("validates paired-against-incumbent claimed fields, sha256, CI order, parents edge, and tier filtering", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const inc = await seedIncumbent(env);
    const aliceTok = await mintKey(env, "alice", "contributor");

    // ci_lo must be <= median <= ci_hi
    const badCi = await reqJson(
      env,
      "POST",
      "/api/submissions",
      challengerBody("sub:t3:badci:1", inc, {
        claimed_paired_log_ratio_median: 0.2,
        claimed_paired_log_ratio_ci_lo: 0.3,
        claimed_paired_log_ratio_ci_hi: 0.32,
      }),
      bearer(aliceTok)
    );
    assert.equal(badCi.status, 400);
    assert.equal(badCi.json.error, "invalid_paired_ci");

    // claimed incumbent sha256 must match the incumbent's source_sha
    const badSha = await reqJson(
      env,
      "POST",
      "/api/submissions",
      challengerBody("sub:t3:badsha:1", inc, { claimed_incumbent_sha256: WRONG_SHA }),
      bearer(aliceTok)
    );
    assert.equal(badSha.status, 400);
    assert.equal(badSha.json.error, "incumbent_sha256_mismatch");

    // unknown incumbent id rejected
    const unknownInc = await reqJson(
      env,
      "POST",
      "/api/submissions",
      challengerBody("sub:t3:unknown:1", inc, {
        claimed_incumbent_id: "sub:missing:1",
        claimed_incumbent_sha256: WRONG_SHA,
      }),
      bearer(aliceTok)
    );
    assert.equal(unknownInc.status, 400);
    assert.equal(unknownInc.json.error, "unknown_incumbent");

    const good = await reqJson(
      env,
      "POST",
      "/api/submissions",
      challengerBody("sub:t3:paired:1", inc),
      bearer(aliceTok)
    );
    assert.equal(good.status, 201, JSON.stringify(good.json));
    assert.equal(good.json.submission.claimed_incumbent_id, inc.id);
    assert.equal(good.json.submission.claimed_incumbent_sha256, inc.sha);
    assert.equal(good.json.submission.claimed_paired_log_ratio_median, 0.2);
    assert.equal(good.json.submission.verification_tier, "claimed");

    // Automatic 'incumbent' parent DAG edge from claimed_incumbent_id
    const detail = await reqJson(env, "GET", "/api/submissions/sub:t3:paired:1");
    assert.equal(detail.status, 200);
    const parents = detail.json.parents ?? detail.json.submission?.parents ?? [];
    assert.ok(
      parents.some((p) => (p.parent ?? p.id) === inc.id && p.relation === "incumbent"),
      `expected incumbent parent edge, got ${JSON.stringify(parents)}`
    );

    // ?verification_tier= filtering
    const claimedList = await reqJson(env, "GET", "/api/submissions?verification_tier=claimed");
    assert.equal(claimedList.status, 200);
    const claimedItems = claimedList.json.submissions ?? claimedList.json.items ?? [];
    assert.ok(claimedItems.some((s) => s.id === "sub:t3:paired:1"));
    const officialList = await reqJson(env, "GET", "/api/submissions?verification_tier=official");
    const officialItems = officialList.json.submissions ?? officialList.json.items ?? [];
    assert.ok(officialItems.some((s) => s.id === inc.id));
    assert.ok(!officialItems.some((s) => s.id === "sub:t3:paired:1"));
    const badTier = await reqJson(env, "GET", "/api/submissions?verification_tier=bogus");
    assert.equal(badTier.status, 400);
    assert.equal(badTier.json.error, "invalid_verification_tier");

    // Donor verdicts validate paired CI order too (and a 400 leaves the lease usable).
    const bobTok = await mintKey(env, "bob", "contributor");
    const claim = await claimCommunity(env, bobTok, "sub:t3:paired:1");
    assert.equal(claim.status, 200, JSON.stringify(claim.json));
    assert.deepEqual(Object.keys(claim.json.lease).sort(), EXPECTED_LEASE_KEYS);
    const badVerdictCi = await reqJson(
      env,
      "POST",
      "/api/verify/sub:t3:paired:1/result",
      {
        lease_token: claim.json.lease.lease_token,
        passed: true,
        primary_score: 0.8,
        s_standard: 0.8,
        paired_log_ratio_median: 0.2,
        paired_log_ratio_ci_lo: 0.5,
        paired_log_ratio_ci_hi: 0.6,
      },
      bearer(bobTok)
    );
    assert.equal(badVerdictCi.status, 400);
    assert.equal(badVerdictCi.json.error, "invalid_paired_ci");
  });

  it("leases concurrently to 2 donors and promotes to community quorum on agreement (frontier stays null)", async () => {
    const { env, sqlite } = makeEnv({ apiKey: ADMIN_KEY });
    const inc = await seedIncumbent(env);
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");
    const carolTok = await mintKey(env, "carol", "contributor");

    const subRes = await reqJson(
      env,
      "POST",
      "/api/submissions",
      challengerBody("sub:t3:quorum:1", inc),
      bearer(aliceTok)
    );
    assert.equal(subRes.status, 201, JSON.stringify(subRes.json));

    // Concurrent leases: both donors lease before either posts a verdict.
    const claimBob = await claimCommunity(env, bobTok, "sub:t3:quorum:1");
    assert.equal(claimBob.status, 200, JSON.stringify(claimBob.json));
    const claimCarol = await claimCommunity(env, carolTok, "sub:t3:quorum:1");
    assert.equal(claimCarol.status, 200, JSON.stringify(claimCarol.json));
    assert.equal(claimBob.json.lease.submission_id, "sub:t3:quorum:1");
    assert.equal(claimCarol.json.lease.submission_id, "sub:t3:quorum:1");
    assert.notEqual(claimBob.json.lease.lease_token, claimCarol.json.lease.lease_token);
    assert.deepEqual(Object.keys(claimBob.json.lease).sort(), EXPECTED_LEASE_KEYS);

    // 1st donor pass: still claimed tier, no pooled stats, no frontier step.
    const passBob = await postDonorPass(env, bobTok, claimBob.json.lease.lease_token, "sub:t3:quorum:1", {
      median: 0.2,
      lo: 0.1,
      hi: 0.3,
    });
    assert.equal(passBob.status, 200, JSON.stringify(passBob.json));
    assert.equal(passBob.json.quorum_status, "pending");
    assert.equal(passBob.json.submission.verification_tier, "claimed");
    assert.equal(passBob.json.submission.state, "claimed");
    assert.equal(passBob.json.submission.frontier_step, false);
    assert.equal(passBob.json.submission.paired_log_ratio_median, null);

    // The same donor cannot lease/vote twice on this submission.
    const bobAgain = await claimCommunity(env, bobTok, "sub:t3:quorum:1");
    assert.equal(bobAgain.status, 409, JSON.stringify(bobAgain.json));

    // 2nd agreeing donor: community promotion with pooled paired stats.
    const passCarol = await postDonorPass(
      env,
      carolTok,
      claimCarol.json.lease.lease_token,
      "sub:t3:quorum:1",
      { median: 0.22, lo: 0.12, hi: 0.32 },
      0.82
    );
    assert.equal(passCarol.status, 200, JSON.stringify(passCarol.json));
    assert.equal(passCarol.json.quorum_status, "community");
    const promoted = passCarol.json.submission;
    assert.equal(promoted.verification_tier, "community");
    assert.ok(promoted.community_verified_at, "community_verified_at should be set");
    assert.equal(promoted.frontier_step, false);
    assert.ok(
      Math.abs(promoted.paired_log_ratio_median - 0.21) < 1e-9,
      `pooled median should be ~0.21, got ${promoted.paired_log_ratio_median}`
    );

    // Ledger: two unflagged challenger attempts.
    const attempts = sqlite
      .prepare(
        "SELECT verifier, kind, flagged FROM verification_attempts WHERE submission_id = 'sub:t3:quorum:1' ORDER BY created_at ASC"
      )
      .all();
    assert.equal(attempts.length, 2);
    assert.ok(attempts.every((a) => a.kind === "challenger" && Number(a.flagged) === 0));

    // Tier filter now surfaces it as community.
    const communityList = await reqJson(env, "GET", "/api/submissions?verification_tier=community");
    const items = communityList.json.submissions ?? communityList.json.items ?? [];
    assert.ok(items.some((s) => s.id === "sub:t3:quorum:1"));
  });

  it("marks disjoint-CI donor disagreement disputed and lets a 3rd donor break the tie", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const inc = await seedIncumbent(env);
    const aliceTok = await mintKey(env, "alice", "contributor");
    const daveTok = await mintKey(env, "dave", "contributor");
    const erinTok = await mintKey(env, "erin", "contributor");
    const frankTok = await mintKey(env, "frank", "contributor");

    const subRes = await reqJson(
      env,
      "POST",
      "/api/submissions",
      challengerBody("sub:t3:dispute:1", inc),
      bearer(aliceTok)
    );
    assert.equal(subRes.status, 201, JSON.stringify(subRes.json));

    const claimDave = await claimCommunity(env, daveTok, "sub:t3:dispute:1");
    assert.equal(claimDave.status, 200, JSON.stringify(claimDave.json));
    const passDave = await postDonorPass(env, daveTok, claimDave.json.lease.lease_token, "sub:t3:dispute:1", {
      median: 0.2,
      lo: 0.15,
      hi: 0.25,
    });
    assert.equal(passDave.status, 200, JSON.stringify(passDave.json));

    const claimErin = await claimCommunity(env, erinTok, "sub:t3:dispute:1");
    assert.equal(claimErin.status, 200, JSON.stringify(claimErin.json));
    const passErin = await postDonorPass(
      env,
      erinTok,
      claimErin.json.lease.lease_token,
      "sub:t3:dispute:1",
      { median: 0.8, lo: 0.7, hi: 0.9 },
      0.9
    );
    assert.equal(passErin.status, 200, JSON.stringify(passErin.json));
    assert.equal(passErin.json.quorum_status, "disputed");
    assert.equal(passErin.json.submission.state, "disputed");
    assert.equal(passErin.json.submission.verification_tier, "claimed");

    // 3rd tie-breaking donor agrees with Dave -> community quorum.
    const claimFrank = await claimCommunity(env, frankTok, "sub:t3:dispute:1");
    assert.equal(claimFrank.status, 200, JSON.stringify(claimFrank.json));
    const passFrank = await postDonorPass(
      env,
      frankTok,
      claimFrank.json.lease.lease_token,
      "sub:t3:dispute:1",
      { median: 0.22, lo: 0.16, hi: 0.28 },
      0.81
    );
    assert.equal(passFrank.status, 200, JSON.stringify(passFrank.json));
    assert.equal(passFrank.json.quorum_status, "community");
    assert.equal(passFrank.json.submission.verification_tier, "community");
    assert.ok(Math.abs(passFrank.json.submission.paired_log_ratio_median - 0.21) < 1e-9);
    assert.equal(passFrank.json.submission.frontier_step, false);
  });

  it("secret HMAC canary trap flags a forged donor, revokes their key, and rolls back their quorum", async () => {
    const { env, sqlite } = makeEnv({
      apiKey: ADMIN_KEY,
      vars: { CANARY_HMAC_KEY: "test-canary-secret", CANARY_TEST_FORCE: "0" },
    });
    const inc = await seedIncumbent(env);
    const aliceTok = await mintKey(env, "alice", "contributor");
    const forgerTok = await mintKey(env, "forger", "contributor");
    const honestTok = await mintKey(env, "honest", "contributor");

    // Forger participates honestly in a 2-donor community quorum.
    const quorumSub = await makeCommunity(env, "sub:t3:canary-quorum:1", inc, aliceTok, forgerTok, honestTok);
    assert.equal(quorumSub.verification_tier, "community");

    // Next community claim is diverted to the curated canary (the official incumbent).
    // The lease payload shape is byte-identical and never exposes the canary kind.
    env.CANARY_TEST_FORCE = "1";
    const canaryClaim = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { tier: "community", backend: "donate", arena: "posterior" },
      bearer(forgerTok)
    );
    assert.equal(canaryClaim.status, 200, JSON.stringify(canaryClaim.json));
    assert.equal(canaryClaim.json.lease.submission_id, inc.id);
    assert.deepEqual(Object.keys(canaryClaim.json.lease).sort(), EXPECTED_LEASE_KEYS);
    assert.ok(!JSON.stringify(canaryClaim.json).includes("canary"), "claim response must not expose canary");

    // Forged canary verdict: correct passed flag but a median far outside the 0.25 tolerance.
    const forged = await reqJson(
      env,
      "POST",
      `/api/verify/${inc.id}/result`,
      {
        lease_token: canaryClaim.json.lease.lease_token,
        passed: true,
        primary_score: 0.99,
        s_standard: 0.99,
        paired_log_ratio_median: 2.5,
        paired_log_ratio_ci_lo: 2.4,
        paired_log_ratio_ci_hi: 2.6,
      },
      bearer(forgerTok)
    );
    assert.equal(forged.status, 200, JSON.stringify(forged.json));
    assert.equal(forged.json.flagged, true);

    // All of the forger's ledgered attempts are flagged; their API key is revoked.
    const forgerAttempts = sqlite
      .prepare("SELECT kind, flagged FROM verification_attempts WHERE lower(verifier) = 'forger'")
      .all();
    assert.ok(forgerAttempts.length >= 2, `expected challenger + canary attempts, got ${forgerAttempts.length}`);
    assert.ok(forgerAttempts.every((a) => Number(a.flagged) === 1));
    assert.ok(forgerAttempts.some((a) => a.kind === "canary"));
    const keyRow = sqlite.prepare("SELECT revoked_at FROM api_keys WHERE lower(handle) = 'forger'").get();
    assert.ok(keyRow?.revoked_at, "forger api key must be revoked");
    const honestRow = sqlite.prepare("SELECT revoked_at FROM api_keys WHERE lower(handle) = 'honest'").get();
    assert.equal(honestRow?.revoked_at ?? null, null);

    // The prior community quorum that depended on the forger is rolled back to claimed.
    const rolled = await reqJson(env, "GET", "/api/submissions/sub:t3:canary-quorum:1");
    assert.equal(rolled.status, 200);
    assert.equal(rolled.json.submission.verification_tier, "claimed");
    assert.equal(rolled.json.submission.community_verified_at, null);
    assert.equal(rolled.json.submission.paired_log_ratio_median, null);
    assert.equal(rolled.json.submission.frontier_step, false);

    // The revoked key can no longer authenticate.
    const reuse = await reqJson(env, "POST", "/api/verify/claim", {}, bearer(forgerTok));
    assert.equal(reuse.status, 401, JSON.stringify(reuse.json));

    // The canary target itself is untouched (still officially verified).
    const target = await reqJson(env, "GET", `/api/submissions/${inc.id}`);
    assert.equal(target.json.submission.state, "verified");
    assert.equal(target.json.submission.verification_tier, "official");
  });

  it("admin crown_only claim filters to community contenders and promotes to official + frontier step", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const inc = await seedIncumbent(env);
    const aliceTok = await mintKey(env, "alice", "contributor");
    const bobTok = await mintKey(env, "bob", "contributor");
    const carolTok = await mintKey(env, "carol", "contributor");

    // A decoy merely-claimed submission with a higher claimed score must not be crown-leased.
    const decoy = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({
        id: "sub:t3:decoy:1",
        claimed_primary_score: 0.99,
        source: "def decoy_solver():\n    return {'draws': [9]}\n",
      }),
      bearer(aliceTok)
    );
    assert.equal(decoy.status, 201, JSON.stringify(decoy.json));

    // Crown-only with no community contender -> queue_empty; contributors cannot crown-claim.
    const earlyCrown = await reqJson(env, "POST", "/api/verify/claim", { crown_only: true }, ADMIN);
    assert.equal(earlyCrown.status, 404);
    assert.equal(earlyCrown.json.error, "queue_empty");
    const contribCrown = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { crown_only: true },
      bearer(bobTok)
    );
    assert.equal(contribCrown.status, 403);
    assert.equal(contribCrown.json.error, "forbidden_crown_only");

    // Build a genuine community-tier contender (pooled ci_lo > 0).
    const communitySub = await makeCommunity(env, "sub:t3:crown:1", inc, aliceTok, bobTok, carolTok);
    assert.ok(communitySub.paired_log_ratio_ci_lo > 0);

    const crownClaim = await reqJson(env, "POST", "/api/verify/claim", { crown_only: true }, ADMIN);
    assert.equal(crownClaim.status, 200, JSON.stringify(crownClaim.json));
    assert.equal(crownClaim.json.lease.submission_id, "sub:t3:crown:1");
    assert.deepEqual(Object.keys(crownClaim.json.lease).sort(), EXPECTED_LEASE_KEYS);

    const crownResult = await reqJson(
      env,
      "POST",
      "/api/verify/sub:t3:crown:1/result",
      {
        lease_token: crownClaim.json.lease.lease_token,
        passed: true,
        primary_score: 0.85,
        s_standard: 0.85,
        incumbent_id: inc.id,
        incumbent_sha256: inc.sha,
        paired_log_ratio_median: 0.21,
        paired_log_ratio_ci_lo: 0.11,
        paired_log_ratio_ci_hi: 0.31,
        eval_digest: "v3ref-crown",
      },
      ADMIN
    );
    assert.equal(crownResult.status, 200, JSON.stringify(crownResult.json));
    assert.equal(crownResult.json.submission.verification_tier, "official");
    assert.equal(crownResult.json.submission.state, "verified");
    assert.equal(crownResult.json.submission.frontier_step, true);
    assert.equal(crownResult.json.submission.paired_log_ratio_median, 0.21);

    // Admin direct unverify resets tier/paired/community fields cleanly...
    const unverified = await reqJson(
      env,
      "POST",
      "/api/admin/submissions/sub:t3:crown:1/verify",
      { verified: false },
      ADMIN
    );
    assert.equal(unverified.status, 200, JSON.stringify(unverified.json));
    assert.equal(unverified.json.submission.verification_tier, "claimed");
    assert.equal(unverified.json.submission.community_verified_at, null);
    assert.equal(unverified.json.submission.paired_log_ratio_median, null);
    assert.equal(unverified.json.submission.state, "claimed");

    // ...and admin direct verify re-promotes to official with paired fields.
    const directlyVerified = await reqJson(
      env,
      "POST",
      "/api/admin/submissions/sub:t3:crown:1/verify",
      {
        verified: true,
        primary_score: 0.86,
        s_standard: 0.86,
        incumbent_id: inc.id,
        incumbent_sha256: inc.sha,
        paired_log_ratio_median: 0.25,
        paired_log_ratio_ci_lo: 0.15,
        paired_log_ratio_ci_hi: 0.35,
      },
      ADMIN
    );
    assert.equal(directlyVerified.status, 200, JSON.stringify(directlyVerified.json));
    assert.equal(directlyVerified.json.submission.verification_tier, "official");
    assert.equal(directlyVerified.json.submission.state, "verified");
    assert.equal(directlyVerified.json.submission.paired_log_ratio_median, 0.25);
    assert.equal(directlyVerified.json.submission.frontier_step, true);
  });
});
