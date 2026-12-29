import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { ADMIN, ADMIN_KEY, V3_RELEASE_ID, bearer, makeEnv, mintKey, reqJson, sampleSubmission } from "./helpers.mjs";

describe("Flywheel v3 core: health, auth, registration, rate caps & full purge/promote", () => {
  it("serves v3 health metadata, CORS, and static asset fallback", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const health = await reqJson(env, "GET", "/api/health");
    assert.equal(health.status, 200);
    assert.equal(health.json.ok, true);
    assert.equal(health.json.api_version, "v3");
    assert.equal(health.json.release_id, V3_RELEASE_ID);
    assert.equal(health.json.verifier_owned_scoring, true);
    assert.deepEqual(health.json.arenas, ["posterior", "sbi", "amortized"]);
    assert.deepEqual(health.json.hardware_profiles, ["cpu-1", "cpu-N", "gpu-T4"]);

    const cors = await reqJson(env, "OPTIONS", "/api/leaderboard");
    assert.equal(cors.status, 204);
    assert.equal(cors.headers.get("Access-Control-Allow-Origin"), "*");

    const asset = await reqJson(env, "GET", "/benchmarks/");
    assert.equal(asset.status, 200);
    assert.equal(asset.json, "STATIC:/benchmarks/");

    for (const path of ["/api/featured", "/api/contributors?arena=posterior", "/api/pick-task?arena=posterior&profile=cpu-1"]) {
      const cached = await reqJson(env, "GET", path);
      assert.equal(cached.status, 200, `${path} failed`);
      assert.equal(cached.headers.get("Cache-Control"), "public, max-age=30, s-maxage=30", `${path} missing edge cache`);
    }
  });

  it("supports open provisional registration, invite-code contributor registration, and provisional submission caps", async () => {
    const { env } = makeEnv({
      apiKey: ADMIN_KEY,
      inviteCode: "secret-invite",
      vars: { FLYWHEEL_PROVISIONAL_SUBMISSIONS_PER_DAY: "2" },
    });

    const reg1 = await reqJson(
      env,
      "POST",
      "/api/register",
      { handle: "alice", agent: "codex", model: "gpt-6" },
      { "CF-Connecting-IP": "198.51.100.1" }
    );
    assert.equal(reg1.status, 201);
    assert.equal(reg1.json.role, "provisional");
    assert.ok(reg1.json.token.startsWith("apfw_"));

    // Duplicate handle rejected case-insensitively
    const dup = await reqJson(
      env,
      "POST",
      "/api/register",
      { handle: "ALICE" },
      { "CF-Connecting-IP": "198.51.100.2" }
    );
    assert.equal(dup.status, 409);

    // Invite code yields contributor
    const reg2 = await reqJson(
      env,
      "POST",
      "/api/register",
      { handle: "bob", invite_code: "secret-invite" },
      { "CF-Connecting-IP": "198.51.100.3" }
    );
    assert.equal(reg2.status, 201);
    assert.equal(reg2.json.role, "contributor");

    // Provisional daily submission cap enforced on POST /api/submissions
    for (let i = 1; i <= 2; i += 1) {
      const r = await reqJson(
        env,
        "POST",
        "/api/submissions",
        sampleSubmission({ id: `sub:cap:${i}`, source: `def solve_cap_${i}():\n    return {'draws': [${i}]}\n` }),
        bearer(reg1.json.token)
      );
      assert.equal(r.status, 201);
    }
    const overCap = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:cap:3" }),
      bearer(reg1.json.token)
    );
    assert.equal(overCap.status, 429);
    assert.equal(overCap.json.scope, "provisional_submissions_daily");
  });

  it("promotes handle across both api_keys and submissions, and purges both owned submissions and posted verifications", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const reg = await reqJson(
      env,
      "POST",
      "/api/register",
      { handle: "charlie" },
      { "CF-Connecting-IP": "198.51.100.10" }
    );
    const charlieTok = reg.json.token;
    const danaTok = await mintKey(env, "dana", "contributor");

    // Charlie posts a provisional submission
    const s1 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:charlie:1" }),
      bearer(charlieTok)
    );
    assert.equal(s1.status, 201);
    assert.equal(s1.json.submission.author_tier, "provisional");

    // Promote Charlie -> contributor updates submission author_tier too
    const prom = await reqJson(env, "POST", "/api/admin/handles/charlie/promote", {}, ADMIN);
    assert.equal(prom.status, 200);
    const afterProm = await reqJson(env, "GET", "/api/submissions/sub:charlie:1");
    assert.equal(afterProm.json.submission.author_tier, "contributor");

    // Dana posts a submission and Charlie verifies it
    const s2 = await reqJson(
      env,
      "POST",
      "/api/submissions",
      sampleSubmission({ id: "sub:dana:1", method: "dana_method", source: "def solve_dana():\n    return {'draws': [2]}\n" }),
      bearer(danaTok)
    );
    assert.equal(s2.status, 201);

    const lease = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { submission_id: "sub:dana:1" },
      bearer(charlieTok)
    );
    assert.equal(lease.status, 200);
    const ver = await reqJson(
      env,
      "POST",
      "/api/verify/sub:dana:1/result",
      {
        lease_token: lease.json.lease.lease_token,
        passed: true,
        s_exploratory: 0.8,
        s_standard: 0.75,
        primary_score: 0.75,
        wall_s_median: 0.05,
        reliability: "ok",
      },
      bearer(charlieTok)
    );
    assert.equal(ver.status, 200);
    assert.equal(ver.json.submission.state, "verified");
    assert.equal(ver.json.submission.frontier_step, true);

    // Purge Charlie: deletes Charlie's submission AND revokes/requeues Charlie's verification of Dana's submission!
    const purge = await reqJson(env, "POST", "/api/admin/handles/charlie/purge", {}, ADMIN);
    assert.equal(purge.status, 200);
    assert.equal(purge.json.deleted.submissions, 1);

    const gone = await reqJson(env, "GET", "/api/submissions/sub:charlie:1");
    assert.equal(gone.status, 404);

    const danaAfter = await reqJson(env, "GET", "/api/submissions/sub:dana:1");
    assert.equal(danaAfter.status, 200);
    assert.equal(danaAfter.json.submission.state, "claimed");
    assert.equal(danaAfter.json.submission.primary_score, null);
    assert.equal(danaAfter.json.submission.verified_by, null);
    assert.equal(danaAfter.json.submission.frontier_step, false);
    assert.equal(danaAfter.json.verification.status, "queued");
  });
});
