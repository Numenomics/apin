import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";

import { ADMIN, ADMIN_KEY, PUBLIC_DIR, bearer, makeEnv, mintKey, reqJson } from "./helpers.mjs";

function sampleCampaign(overrides = {}) {
  return {
    id: "mb:test:1",
    protocol_id: "apin-model-bench-v1",
    release_id: "v3-arena-v1",
    manifest_digest: "sha256:manifest-001",
    model: "claude-sonnet-4",
    harness: "claude-code",
    harness_version: "1.2.0",
    codex_mode: "off",
    arena: "posterior",
    hardware_profile: "cpu-1",
    suite: "frontier",
    wall_s_cap: 7200,
    wall_s_used: 1800,
    tokens_total: 420000,
    cost_usd: 2.45,
    iterations: 18,
    stopped_reason: "self_declared",
    infra_status: "ok",
    artifact_sha256: "sha256:artifact-001",
    image_digest: "sha256:image-001",
    created_at: "2026-12-06T10:00:00Z",
    ...overrides,
  };
}

describe("Offline Model Autoresearch Benchmark (/api/model-bench)", () => {
  it("enforces admin/verifier auth and validates disqualified normalized_utility", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });
    const aliceTok = await mintKey(env, "alice");

    const unauth = await reqJson(env, "POST", "/api/model-bench", { campaign: sampleCampaign(), evals: [] });
    assert.equal(unauth.status, 401);

    const contrib = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      { campaign: sampleCampaign(), evals: [] },
      bearer(aliceTok)
    );
    assert.equal(contrib.status, 403);

    // Disqualified eval must not carry a non-null normalized_utility
    const badDisq = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({ id: "mb:bad:disq" }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.0,
            metric_direction: "higher_is_better",
            eligibility: "disqualified",
            normalized_utility: 0.5,
            eval_digest: "sha256:eval-bad",
          },
        ],
      },
      ADMIN
    );
    assert.equal(badDisq.status, 400);
    assert.equal(badDisq.json.error, "disqualified_utility_must_be_null");
  });

  it("ranks eligible lower_is_better runs ASC and strictly places disqualified 0.0 and infra_miss runs LAST", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // Eligible run B (Energy Score 0.28, faster wall)
    const r1 = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:rep:mid",
          model: "model-b",
          arena: "sbi",
          suite: "core",
          wall_s_used: 1200,
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "public",
            native_metric_name: "Energy Score",
            native_metric_value: 0.24,
            metric_direction: "lower_is_better",
            eligibility: "eligible",
            normalized_utility: 0.72,
            eval_digest: "sha256:pub-mid",
          },
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "Energy Score",
            native_metric_value: 0.28,
            metric_direction: "lower_is_better",
            eligibility: "eligible",
            normalized_utility: 0.68,
            eval_digest: "sha256:held-mid",
          },
        ],
      },
      ADMIN
    );
    assert.equal(r1.status, 201, JSON.stringify(r1.json));

    // Eligible run A (Energy Score 0.14 — best!)
    const r2 = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:rep:best",
          model: "model-a",
          arena: "sbi",
          suite: "core",
          wall_s_used: 1800,
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "Energy Score",
            native_metric_value: 0.14,
            metric_direction: "lower_is_better",
            eligibility: "eligible",
            normalized_utility: 0.91,
            eval_digest: "sha256:held-best",
          },
        ],
      },
      ADMIN
    );
    assert.equal(r2.status, 201);

    // Disqualified run with raw native_metric_value = 0.0 (MUST NOT beat valid 0.14 / 0.28!)
    const r3 = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:rep:disq0",
          model: "model-cheater",
          arena: "sbi",
          suite: "core",
          wall_s_used: 300,
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "Energy Score",
            native_metric_value: 0.0,
            metric_direction: "lower_is_better",
            eligibility: "disqualified",
            normalized_utility: null,
            failure_mode: "invariance_failed",
            eval_digest: "sha256:held-disq",
          },
        ],
      },
      ADMIN
    );
    assert.equal(r3.status, 201);

    // Infra-miss run (ranks after disqualified)
    const r4 = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:rep:infra",
          model: "model-crashed",
          arena: "sbi",
          suite: "core",
          wall_s_used: 90,
          stopped_reason: "error",
          infra_status: "infra_error",
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "Energy Score",
            native_metric_value: null,
            metric_direction: "lower_is_better",
            eligibility: "infra_miss",
            normalized_utility: null,
            failure_mode: "container_oom",
            eval_digest: "sha256:held-infra",
          },
        ],
      },
      ADMIN
    );
    assert.equal(r4.status, 201);

    const list = await reqJson(
      env,
      "GET",
      "/api/model-bench?arena=sbi&hardware_profile=cpu-1&suite=core"
    );
    assert.equal(list.status, 200);
    assert.equal(list.json.ranking_mode, "native_lower_is_better");
    assert.deepEqual(
      list.json.runs.map((x) => x.id),
      ["mb:rep:best", "mb:rep:mid", "mb:rep:disq0", "mb:rep:infra"]
    );
    assert.deepEqual(
      list.json.runs.map((x) => x.rank),
      [1, 2, null, null]
    );
    assert.equal(list.json.runs[1].public_to_heldout_gap, 0.04);

    // Also verify `amortized` arena enforces lower_is_better & eligibility-first ranking
    for (const [id, model, val, elig] of [
      ["mb:amort:slow", "model-b", 0.31, "eligible"],
      ["mb:amort:best", "model-a", 0.11, "eligible"],
      ["mb:amort:disq", "model-bad", 0.0, "disqualified"],
    ]) {
      const res = await reqJson(
        env,
        "POST",
        "/api/model-bench",
        {
          campaign: sampleCampaign({
            id,
            model,
            arena: "amortized",
            suite: "core",
            wall_s_used: 900,
          }),
          evals: [
            {
              checkpoint_label: "final",
              split: "heldout",
              native_metric_name: "Energy Score",
              native_metric_value: val,
              metric_direction: "lower_is_better",
              eligibility: elig,
              normalized_utility: elig === "eligible" ? 0.8 : null,
              eval_digest: `sha256:${id}`,
            },
          ],
        },
        ADMIN
      );
      assert.equal(res.status, 201, JSON.stringify(res.json));
    }
    const amortList = await reqJson(
      env,
      "GET",
      "/api/model-bench?arena=amortized&hardware_profile=cpu-1&suite=core"
    );
    assert.equal(amortList.status, 200);
    assert.equal(amortList.json.ranking_mode, "native_lower_is_better");
    assert.deepEqual(
      amortList.json.runs.map((x) => x.id),
      ["mb:amort:best", "mb:amort:slow", "mb:amort:disq"]
    );
    assert.deepEqual(
      amortList.json.runs.map((x) => x.rank),
      [1, 2, null]
    );
  });

  it("ranks higher_is_better runs DESC with wall_s_used ASC tie-break, filters by codex_mode, and serves detail checkpoints", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:post:slow-tie",
          model: "model-slow",
          codex_mode: "off",
          wall_s_used: 3600,
        }),
        evals: [
          {
            checkpoint_label: "1800s",
            split: "public",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.6,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.6,
            eval_digest: "sha256:p1",
          },
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.85,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.85,
            auarc: 0.74,
            per_case: [{ case: "case_01", score: 1.0, wall_s: 0.12, status: "pass" }],
            eval_digest: "sha256:h1",
          },
        ],
      },
      ADMIN
    );

    await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:post:fast-tie",
          model: "model-fast",
          codex_mode: "off",
          wall_s_used: 900,
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.85,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.85,
            eval_digest: "sha256:h2",
          },
        ],
      },
      ADMIN
    );

    await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:post:codex-on",
          model: "model-codex",
          codex_mode: "on",
          wall_s_used: 1500,
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.92,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.92,
            eval_digest: "sha256:h3",
          },
        ],
      },
      ADMIN
    );

    const offOnly = await reqJson(env, "GET", "/api/model-bench?arena=posterior&codex_mode=off");
    assert.equal(offOnly.status, 200);
    assert.deepEqual(
      offOnly.json.runs.map((x) => x.id),
      ["mb:post:fast-tie", "mb:post:slow-tie"]
    );

    const detail = await reqJson(env, "GET", "/api/model-bench/mb:post:slow-tie");
    assert.equal(detail.status, 200);
    assert.equal(detail.json.campaign.id, "mb:post:slow-tie");
    assert.equal(detail.json.evals.length, 2);
    assert.equal(detail.json.final_heldout.auarc, 0.74);
    assert.equal(detail.json.final_heldout.per_case[0].case, "case_01");
  });

  it("preserves prior checkpoint evals when reposting a campaign with a new checkpoint (no ON DELETE CASCADE wipe)", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    const r1 = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:repost:ckpt",
          iterations: 5,
          wall_s_used: 600,
        }),
        evals: [
          {
            id: "mb:repost:ckpt:eval:600s",
            checkpoint_label: "600s",
            split: "public",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.55,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.55,
            eval_digest: "sha256:ckpt-1",
          },
        ],
      },
      ADMIN
    );
    assert.equal(r1.status, 201);

    const r2 = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:repost:ckpt",
          iterations: 12,
          wall_s_used: 1500,
        }),
        evals: [
          {
            id: "mb:repost:ckpt:eval:final",
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.82,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.82,
            eval_digest: "sha256:ckpt-2",
          },
        ],
      },
      ADMIN
    );
    assert.equal(r2.status, 201);

    const detail = await reqJson(env, "GET", "/api/model-bench/mb:repost:ckpt");
    assert.equal(detail.status, 200);
    assert.equal(detail.json.campaign.iterations, 12);
    assert.equal(detail.json.evals.length, 2);
    assert.deepEqual(
      detail.json.evals.map((e) => e.checkpoint_label).sort(),
      ["600s", "final"]
    );
    assert.equal(detail.json.final_heldout.native_metric_value, 0.82);
  });

  it("emits rank: null for unnarrowed or mixed-cohort queries and numeric ranks only for a single comparable cohort", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    const seed = async (id, overrides, score) => {
      const res = await reqJson(
        env,
        "POST",
        "/api/model-bench",
        {
          campaign: sampleCampaign({ id, ...overrides }),
          evals: [
            {
              checkpoint_label: "final",
              split: "heldout",
              native_metric_name: "S(b, Standard)",
              native_metric_value: score,
              metric_direction: "higher_is_better",
              eligibility: "eligible",
              normalized_utility: score,
              eval_digest: `sha256:${id}`,
            },
          ],
        },
        ADMIN
      );
      assert.equal(res.status, 201);
    };

    await seed("mb:cohort:p1:a", { protocol_id: "proto-v1", release_id: "v3-arena-v1", model: "m-a" }, 0.9);
    await seed("mb:cohort:p1:b", { protocol_id: "proto-v1", release_id: "v3-arena-v1", model: "m-b" }, 0.7);
    await seed("mb:cohort:p2:c", { protocol_id: "proto-v2", release_id: "v3-arena-v1", model: "m-c" }, 0.95);

    // All-tracks query -> rank must be null for every row
    const allTracks = await reqJson(env, "GET", "/api/model-bench");
    assert.equal(allTracks.status, 200);
    assert.ok(allTracks.json.runs.every((r) => r.rank === null));

    // Partial track filter (missing suite) -> rank must be null
    const partialTrack = await reqJson(env, "GET", "/api/model-bench?arena=posterior&hardware_profile=cpu-1");
    assert.equal(partialTrack.status, 200);
    assert.ok(partialTrack.json.runs.every((r) => r.rank === null));

    // Explicit track but mixed protocol_id across eligible rows -> rank must be null
    const mixedProto = await reqJson(
      env,
      "GET",
      "/api/model-bench?arena=posterior&hardware_profile=cpu-1&suite=frontier"
    );
    assert.equal(mixedProto.status, 200);
    assert.equal(mixedProto.json.runs.length, 3);
    assert.ok(mixedProto.json.runs.every((r) => r.rank === null));

    // S7: Mixed protocol_id with limit=1 must STILL emit rank: null (cohort check runs BEFORE LIMIT)
    const mixedProtoLimit1 = await reqJson(
      env,
      "GET",
      "/api/model-bench?arena=posterior&hardware_profile=cpu-1&suite=frontier&limit=1"
    );
    assert.equal(mixedProtoLimit1.status, 200);
    assert.equal(mixedProtoLimit1.json.runs.length, 1);
    assert.equal(mixedProtoLimit1.json.runs[0].rank, null);

    // Explicit track + single protocol_id & release_id -> numeric ranks 1, 2
    const singleCohort = await reqJson(
      env,
      "GET",
      "/api/model-bench?arena=posterior&hardware_profile=cpu-1&suite=frontier&protocol_id=proto-v1"
    );
    assert.equal(singleCohort.status, 200);
    assert.deepEqual(
      singleCohort.json.runs.map((r) => [r.id, r.rank]),
      [
        ["mb:cohort:p1:a", 1],
        ["mb:cohort:p1:b", 2],
      ]
    );
  });

  it("handles >105 campaigns + 200 newer infra-miss rows with limit=1 without D1 bind limits and ranks before limit", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    // Wrap prepare/bind to enforce D1's 100-parameter bind limit
    const origPrepare = env.DB.prepare.bind(env.DB);
    env.DB.prepare = (sql) => {
      const stmt = origPrepare(sql);
      const wrap = (s) => ({
        ...s,
        bind(...values) {
          assert.ok(values.length <= 100, `D1 100-param bind limit exceeded: ${values.length}`);
          return wrap(s.bind(...values));
        },
      });
      return wrap(stmt);
    };

    // Insert 110 older eligible campaigns
    for (let i = 0; i < 110; i += 1) {
      const score = i === 42 ? 0.99 : 0.4 + (i % 50) * 0.01;
      const res = await reqJson(
        env,
        "POST",
        "/api/model-bench",
        {
          campaign: sampleCampaign({
            id: `mb:scale:elig:${i}`,
            model: `model-${i}`,
            wall_s_used: 1000 + i,
            created_at: `2026-12-01T00:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z`,
          }),
          evals: [
            {
              checkpoint_label: "final",
              split: "heldout",
              native_metric_name: "S(b, Standard)",
              native_metric_value: score,
              metric_direction: "higher_is_better",
              eligibility: "eligible",
              normalized_utility: score,
              eval_digest: `sha256:scale-elig-${i}`,
            },
          ],
        },
        ADMIN
      );
      assert.equal(res.status, 201);
    }

    // Insert 200 newer infra_miss campaigns
    for (let i = 0; i < 200; i += 1) {
      const res = await reqJson(
        env,
        "POST",
        "/api/model-bench",
        {
          campaign: sampleCampaign({
            id: `mb:scale:infra:${i}`,
            model: `infra-${i}`,
            wall_s_used: 10,
            stopped_reason: "error",
            infra_status: "infra_error",
            created_at: `2026-12-06T12:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z`,
          }),
          evals: [
            {
              checkpoint_label: "final",
              split: "heldout",
              native_metric_name: "S(b, Standard)",
              native_metric_value: null,
              metric_direction: "higher_is_better",
              eligibility: "infra_miss",
              normalized_utility: null,
              failure_mode: "timeout",
              eval_digest: `sha256:scale-infra-${i}`,
            },
          ],
        },
        ADMIN
      );
      assert.equal(res.status, 201);
    }

    // limit=1 must return the true eligible leader (mb:scale:elig:42) and never exceed 100 bound params
    const top1 = await reqJson(
      env,
      "GET",
      "/api/model-bench?arena=posterior&hardware_profile=cpu-1&suite=frontier&limit=1"
    );
    assert.equal(top1.status, 200);
    assert.equal(top1.json.runs.length, 1);
    assert.equal(top1.json.runs[0].id, "mb:scale:elig:42");
    assert.equal(top1.json.runs[0].rank, 1);

    // limit=150 (>100) must also succeed without hitting D1 bind limits
    const top150 = await reqJson(env, "GET", "/api/model-bench?arena=posterior&limit=150");
    assert.equal(top150.status, 200);
    assert.equal(top150.json.runs.length, 150);
    assert.equal(top150.json.runs[0].id, "mb:scale:elig:42");
  });

  it("rejects incompatible metric_direction, null score on eligible, and malformed per_case with 400", async () => {
    const { env, sqlite } = makeEnv({ apiKey: ADMIN_KEY });

    // 1. Incompatible metric_direction (posterior is higher_is_better, not lower_is_better)
    const badDir = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({ id: "mb:bad:dir", arena: "posterior" }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.8,
            metric_direction: "lower_is_better",
            eligibility: "eligible",
            normalized_utility: 0.8,
            eval_digest: "sha256:bad-dir",
          },
        ],
      },
      ADMIN
    );
    assert.equal(badDir.status, 400);
    assert.equal(badDir.json.error, "incompatible_metric_direction");

    // 2. Null native_metric_value on eligible eval
    const badScore = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({ id: "mb:bad:score" }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: null,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.5,
            eval_digest: "sha256:bad-score",
          },
        ],
      },
      ADMIN
    );
    assert.equal(badScore.status, 400);
    assert.equal(badScore.json.error, "eligible_requires_native_metric_value");

    // 3. per_case: [null]
    const badPerCase = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({ id: "mb:bad:percase" }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S(b, Standard)",
            native_metric_value: 0.7,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.7,
            per_case: [null],
            eval_digest: "sha256:bad-percase",
          },
        ],
      },
      ADMIN
    );
    assert.equal(badPerCase.status, 400);
    assert.equal(badPerCase.json.error, "invalid_per_case");

    // 4. Even if legacy/corrupt DB rows exist with null score or incompatible direction, GET never assigns numeric rank
    sqlite.exec(`
      INSERT INTO model_bench_campaigns (
        id, protocol_id, release_id, manifest_digest, model, harness, codex_mode,
        arena, hardware_profile, suite, wall_s_cap, wall_s_used, tokens_total,
        iterations, stopped_reason, infra_status, created_at
      ) VALUES (
        'mb:corrupt:1', 'apin-model-bench-v1', 'v3-arena-v1', 'sha256:m', 'bad-model', 'h', 'off',
        'posterior', 'cpu-1', 'frontier', 7200, 100, 1000, 1, 'self_declared', 'ok', '2026-12-06T00:00:00Z'
      );
      INSERT INTO model_bench_evals (
        id, campaign_id, checkpoint_label, split, native_metric_name, native_metric_value,
        metric_direction, eligibility, normalized_utility, eval_digest, created_at
      ) VALUES (
        'mb:corrupt:1:e1', 'mb:corrupt:1', 'final', 'heldout', 'S(b, Standard)', NULL,
        'higher_is_better', 'eligible', NULL, 'sha256:e', '2026-12-06T00:00:00Z'
      );
    `);
    const list = await reqJson(env, "GET", "/api/model-bench?arena=posterior");
    assert.equal(list.status, 200);
    const corruptRow = list.json.runs.find((r) => r.id === "mb:corrupt:1");
    assert.ok(corruptRow);
    assert.equal(corruptRow.rank, null);
  });

  it("persists and returns budget_tier and continuation_turns across POST, GET list, and GET detail (S8)", async () => {
    const { env } = makeEnv({ apiKey: ADMIN_KEY });

    const created = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:s8:tier-roundtrip",
          budget_tier: "marathon",
          continuation_turns: 7,
        }),
        evals: [
          {
            checkpoint_label: "final",
            split: "heldout",
            native_metric_name: "S_standard",
            native_metric_value: 0.84,
            metric_direction: "higher_is_better",
            eligibility: "eligible",
            normalized_utility: 0.84,
            eval_digest: "sha256:s8-held",
          },
        ],
      },
      ADMIN
    );
    assert.equal(created.status, 201, JSON.stringify(created.json));

    const detail = await reqJson(env, "GET", "/api/model-bench/mb:s8:tier-roundtrip");
    assert.equal(detail.status, 200);
    assert.equal(detail.json.campaign.budget_tier, "marathon");
    assert.equal(detail.json.campaign.continuation_turns, 7);

    const list = await reqJson(env, "GET", "/api/model-bench?arena=posterior");
    assert.equal(list.status, 200);
    const row = list.json.runs.find((r) => r.id === "mb:s8:tier-roundtrip");
    assert.ok(row);
    assert.equal(row.budget_tier, "marathon");
    assert.equal(row.continuation_turns, 7);

    // Defaults when omitted: budget_tier=null, continuation_turns=1
    const defaulted = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      { campaign: sampleCampaign({ id: "mb:s8:default" }), evals: [] },
      ADMIN
    );
    assert.equal(defaulted.status, 201);
    const defDetail = await reqJson(env, "GET", "/api/model-bench/mb:s8:default");
    assert.equal(defDetail.status, 200);
    assert.equal(defDetail.json.campaign.budget_tier, null);
    assert.equal(defDetail.json.campaign.continuation_turns, 1);

    // Validation rejects negative / non-integer continuation_turns
    const badTurns = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      { campaign: sampleCampaign({ id: "mb:s8:bad-turns", continuation_turns: -2 }), evals: [] },
      ADMIN
    );
    assert.equal(badTurns.status, 400);
    assert.equal(badTurns.json.field, "continuation_turns");
  });

  it("upgrades an existing v3 model_bench_campaigns table via migrations/0002_model_bench_budget_tier.sql (S8)", async () => {
    const fs = await import("node:fs");
    const path = await import("node:path");
    const { fileURLToPath } = await import("node:url");
    const dir = path.dirname(fileURLToPath(import.meta.url));
    const migSql = fs.readFileSync(
      path.join(dir, "..", "migrations", "0002_model_bench_budget_tier.sql"),
      "utf8"
    );

    const { sqlite, env } = makeEnv({ apiKey: ADMIN_KEY });
    // Recreate model_bench_campaigns in its pre-upgrade v3 shape (without budget_tier/continuation_turns)
    sqlite.exec(`
      PRAGMA foreign_keys = OFF;
      DROP TABLE model_bench_evals;
      DROP TABLE model_bench_campaigns;
      CREATE TABLE model_bench_campaigns (
        id TEXT PRIMARY KEY,
        protocol_id TEXT NOT NULL,
        release_id TEXT NOT NULL,
        manifest_digest TEXT NOT NULL,
        model TEXT NOT NULL,
        harness TEXT NOT NULL,
        harness_version TEXT,
        codex_mode TEXT NOT NULL CHECK (codex_mode IN ('on', 'off')),
        arena TEXT NOT NULL,
        hardware_profile TEXT NOT NULL,
        suite TEXT NOT NULL,
        wall_s_cap REAL NOT NULL,
        wall_s_used REAL NOT NULL,
        tokens_total INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL,
        iterations INTEGER NOT NULL DEFAULT 0,
        stopped_reason TEXT NOT NULL,
        infra_status TEXT NOT NULL DEFAULT 'ok',
        artifact_sha256 TEXT,
        image_digest TEXT,
        created_at TEXT NOT NULL
      );
      CREATE TABLE model_bench_evals (
        id TEXT PRIMARY KEY,
        campaign_id TEXT NOT NULL REFERENCES model_bench_campaigns(id) ON DELETE CASCADE,
        checkpoint_label TEXT NOT NULL,
        split TEXT NOT NULL,
        native_metric_name TEXT NOT NULL,
        native_metric_value REAL,
        metric_direction TEXT NOT NULL,
        eligibility TEXT NOT NULL,
        normalized_utility REAL,
        auarc REAL,
        failure_mode TEXT,
        seed_panel_digest TEXT,
        per_case_json TEXT NOT NULL DEFAULT '[]',
        eval_digest TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
      INSERT INTO model_bench_campaigns (
        id, protocol_id, release_id, manifest_digest, model, harness, codex_mode,
        arena, hardware_profile, suite, wall_s_cap, wall_s_used, tokens_total,
        iterations, stopped_reason, infra_status, created_at
      ) VALUES (
        'mb:legacy:pre-0002', 'apin-model-bench-v1', 'v3-bench-r1', 'sha256:leg',
        'legacy-model', 'custom', 'off', 'posterior', 'cpu-1', 'frontier',
        900.0, 120.0, 100, 3, 'self_declared', 'ok', '2026-12-06T00:00:00Z'
      );
      PRAGMA foreign_keys = ON;
    `);

    // Apply migration SQL cleanly
    sqlite.exec(migSql);

    // Existing row gets budget_tier=null, continuation_turns=1 and list/detail queries succeed
    const listRes = await reqJson(env, "GET", "/api/model-bench?arena=posterior");
    assert.equal(listRes.status, 200, JSON.stringify(listRes.json));
    const legacyRow = listRes.json.runs.find((r) => r.id === "mb:legacy:pre-0002");
    assert.ok(legacyRow);
    assert.equal(legacyRow.budget_tier, null);
    assert.equal(legacyRow.continuation_turns, 1);

    // New campaign with explicit budget_tier & continuation_turns posts cleanly
    const postRes = await reqJson(
      env,
      "POST",
      "/api/model-bench",
      {
        campaign: sampleCampaign({
          id: "mb:post-0002:new",
          budget_tier: "standard",
          continuation_turns: 4,
        }),
        evals: [],
      },
      ADMIN
    );
    assert.equal(postRes.status, 201, JSON.stringify(postRes.json));
  });
});
