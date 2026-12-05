import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ADMIN,
  GATE_PASS,
  Y,
  bearer,
  makeEnv,
  registerToken,
  reqJson,
  trial,
  verifiedTrial,
} from "./helpers.mjs";

describe("structured negative memory and multi-objective Pareto frontier", () => {
  it("GET /api/negative-memory captures discard_gate/discard_invalid/discard_no_gain author posts and verifier failures", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });

    // 1. Passing trial (should NOT appear in negative memory)
    let res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("C2:r1:pass1", {
        title: "Clean reversible step",
        verified_speedup: 1.4,
        verified_ci_low: 1.2,
      }),
      ADMIN
    );
    assert.equal(res.status, 201);

    // 2. Verifier-confirmed invariance failure on C2
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        ...trial("C2:r1:inv_fail", {
          title: "Broken nonreversible momentum flip",
          hypothesis: "Skip detailed-balance momentum reversal on boundary.",
          decision: "discard_gate",
          codex_refs: ["mams-microcanonical"],
          metrics: { reason: "exact-draw global balance failed on banana", tripped_model: "banana" },
        }),
        invariance_passed: false,
        sbc_passed: true,
        real_gate: GATE_PASS.real_gate,
        real_stan_passed: 5,
        real_stan_total: 5,
        real_models_passed: GATE_PASS.real_models_passed,
      },
      ADMIN
    );
    assert.equal(res.status, 201);

    // 3. Author-posted discard_gate with outcome=failed_bias + sbc_passed=false + error fallback (S2)
    const authorTok = await registerToken(env, "alice");
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "C1:r1:author_gate_fail",
        lane: "C1",
        run_id: "r1",
        trial_id: "author_gate_fail",
        title: "Aggressive shrinkage window",
        decision: "discard_gate",
        yardstick: Y,
        metrics: {
          outcome: "failed_bias",
          sbc_passed: false,
          error: "0.1-SD gate missed on garch11",
          failed_model: "garch11",
          by_model: { blr: 0.42 }, // below 0.5x without class-floor violation must NOT be marked tripped (S13)
        },
      },
      bearer(authorTok)
    );
    assert.equal(res.status, 201);

    // 4. Author-posted discard_invalid without outcome
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "O:r1:author_invalid",
        lane: "O",
        run_id: "r1",
        trial_id: "author_invalid",
        title: "NaN step size crash",
        decision: "discard_invalid",
        yardstick: Y,
        metrics: { reason: "NaN in leapfrog" },
      },
      bearer(authorTok)
    );
    assert.equal(res.status, 201);

    // 5. Author-posted discard_no_gain with floor_violation
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "O:r1:floor_fail",
        lane: "O",
        run_id: "r1",
        trial_id: "floor_fail",
        title: "Unregularized dense Hessian",
        decision: "discard_no_gain",
        yardstick: Y,
        metrics: {
          outcome: "floor_violation",
          floor_violated: true,
          floor_violated_models: ["eight_schools_noncentered"],
          by_model: { blr: 1.9, garch11: 0.45, eight_schools_noncentered: 0.31 },
          reason: "class floor broken on eight_schools_noncentered (0.31x)",
        },
      },
      bearer(authorTok)
    );
    assert.equal(res.status, 201);

    // 6. Refuted hypothesis note on C2
    res = await reqJson(
      env,
      "POST",
      "/api/notes",
      {
        kind: "hypothesis",
        lane: "C2",
        title: "Asymmetric step-size jitter preserves invariance",
        body: "Tested and refuted on exact-draw global balance.",
        node_ids: ["C2:r1:inv_fail"],
      },
      ADMIN
    );
    assert.equal(res.status, 201);
    const noteId = res.json.note.id;
    res = await reqJson(
      env,
      "PATCH",
      `/api/notes/${noteId}`,
      { state: "refuted", state_reason: "Violates detailed balance" },
      ADMIN
    );
    assert.equal(res.status, 200);

    // 7. S14: A verifier posts an SBC failure on C2, then an admin replaces it with an invariance failure
    // using `verified: false` on the disputed trial -> MUST report invariance_failed (not superseded sbc_failed!).
    const verifierTok = await registerToken(env, "dave");
    await reqJson(env, "POST", "/api/admin/handles/dave/promote", {}, ADMIN);
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "C2:r1:superseded_q",
        lane: "C2",
        run_id: "r1",
        trial_id: "superseded_q",
        title: "Superseded SBC->Invariance verdict",
        decision: "keep",
        yardstick: Y,
        claimed_speedup: 1.5,
        source: 'requires = ["grad"]\n# superseded_q\ndef init_kernel(w,r): pass\n',
      },
      bearer(authorTok)
    );
    assert.equal(res.status, 201);
    const lease = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { lane: "C2", node_id: "C2:r1:superseded_q" },
      bearer(verifierTok)
    );
    assert.equal(lease.status, 200);
    const vFail = await reqJson(
      env,
      "POST",
      "/api/verify/C2%3Ar1%3Asuperseded_q/result",
      {
        lease_token: lease.json.lease.lease_token,
        passed: false,
        ...GATE_PASS,
        sbc_passed: false,
        invariance_passed: true,
        metrics: { outcome: "sbc_failed", tripped_models: ["old_sbc_model"], reason: "old sbc failure" },
      },
      bearer(verifierTok)
    );
    assert.equal(vFail.status, 200);
    // Same-admin replacement on a disputed trial with verified: false (S14)
    const admRepl = await reqJson(
      env,
      "POST",
      "/api/admin/nodes/C2%3Ar1%3Asuperseded_q/verify",
      {
        verified: false,
        ...GATE_PASS,
        sbc_passed: true,
        invariance_passed: false,
      },
      ADMIN
    );
    assert.equal(admRepl.status, 200, JSON.stringify(admRepl.json));

    // 8. S16: Metrics-only failed rerun (no verdict columns, real_gate_by is NULL) must preserve SBC diagnostics!
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "C1:r1:metrics_only_fail",
        lane: "C1",
        run_id: "r1",
        trial_id: "metrics_only_fail",
        title: "Metrics-only SBC rerun failure",
        decision: "keep",
        yardstick: Y,
        claimed_speedup: 1.3,
        source: 'requires = ["grad"]\n# metrics_only_fail\ndef adapt_metric(o,b,r): pass\n',
      },
      bearer(authorTok)
    );
    assert.equal(res.status, 201);
    const leaseM = await reqJson(
      env,
      "POST",
      "/api/verify/claim",
      { lane: "C1", node_id: "C1:r1:metrics_only_fail" },
      bearer(verifierTok)
    );
    assert.equal(leaseM.status, 200);
    const vFailM = await reqJson(
      env,
      "POST",
      "/api/verify/C1%3Ar1%3Ametrics_only_fail/result",
      {
        lease_token: leaseM.json.lease.lease_token,
        passed: false,
        metrics: { outcome: "sbc_failed", failed_model: "bimodal_mixture", reason: "SBC failed on bimodal_mixture" },
      },
      bearer(verifierTok)
    );
    assert.equal(vFailM.status, 200);
    // S16: No-op `{ verified: false }` without verdict fields on a disputed metrics-only trial must preserve state_by/state_at & diagnostics!
    const noopUnverify = await reqJson(
      env,
      "POST",
      "/api/admin/nodes/C1%3Ar1%3Ametrics_only_fail/verify",
      { verified: false },
      ADMIN
    );
    assert.equal(noopUnverify.status, 200);

    const allRes = await reqJson(env, "GET", "/api/negative-memory");
    assert.equal(allRes.status, 200);
    assert.equal(allRes.json.entries.length, 6);
    assert.deepEqual(allRes.json.summary_by_mode, {
      invariance_failed: 2,
      real_gate_failed: 1,
      discarded: 1,
      class_floor_broken: 1,
      sbc_failed: 1,
    });
    assert.equal(allRes.json.refuted_hypotheses.length, 1);
    assert.equal(allRes.json.refuted_hypotheses[0].id, noteId);

    const byId = Object.fromEntries(allRes.json.entries.map((e) => [e.node_id, e]));
    assert.equal(byId["C2:r1:superseded_q"].failure_mode, "invariance_failed");
    assert.deepEqual(byId["C2:r1:superseded_q"].tripped_models, []);
    assert.equal(byId["C2:r1:superseded_q"].diagnostic_metric.sbc_passed, true);
    assert.equal(byId["C2:r1:superseded_q"].diagnostic_metric.invariance_passed, false);
    assert.equal(byId["C1:r1:metrics_only_fail"].failure_mode, "sbc_failed");
    assert.deepEqual(byId["C1:r1:metrics_only_fail"].tripped_models, ["bimodal_mixture"]);
    assert.equal(byId["C2:r1:inv_fail"].failure_mode, "invariance_failed");
    assert.deepEqual(byId["C2:r1:inv_fail"].tripped_models, ["banana"]);
    assert.equal(byId["C1:r1:author_gate_fail"].failure_mode, "real_gate_failed");
    assert.equal(byId["C1:r1:author_gate_fail"].diagnostic_metric.reason, "0.1-SD gate missed on garch11");
    assert.deepEqual(byId["C1:r1:author_gate_fail"].tripped_models, ["garch11"]);
    assert.equal(byId["O:r1:author_invalid"].failure_mode, "discarded");
    assert.equal(byId["O:r1:floor_fail"].failure_mode, "class_floor_broken");
    assert.deepEqual(byId["O:r1:floor_fail"].tripped_models, ["eight_schools_noncentered"]);
    assert.equal(byId["O:r1:floor_fail"].diagnostic_metric.worst_model_ratio, 0.31);

    const c2Res = await reqJson(env, "GET", "/api/negative-memory?lane=C2&failure_mode=invariance_failed");
    assert.equal(c2Res.status, 200);
    assert.equal(c2Res.json.entries.length, 2);
    assert.deepEqual(c2Res.json.entries.map((e) => e.node_id).sort(), ["C2:r1:inv_fail", "C2:r1:superseded_q"]);
  });

  it("GET /api/pareto enforces full release-gate eligibility and reads secondary objectives only from verifier results", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });
    const authorTok = await registerToken(env, "bob");
    const verifierTok = await registerToken(env, "carol");
    // Promote carol to contributor so she can lease & verify
    const prom = await reqJson(env, "POST", "/api/admin/handles/carol/promote", {}, ADMIN);
    assert.equal(prom.status, 200, JSON.stringify(prom.json));

    async function postAndVerify(id, title, authorMetrics, verifierMetrics, verifiedSpeedup, ciLow) {
      const p = await reqJson(
        env,
        "POST",
        "/api/nodes",
        {
          id,
          lane: "O",
          run_id: "p",
          trial_id: id.split(":")[2],
          title,
          decision: "keep",
          yardstick: Y,
          claimed_speedup: verifiedSpeedup,
          source: `requires = ["grad"]\n# ${id}\ndef approximate(o, b, r): pass\n`,
          metrics: authorMetrics,
        },
        bearer(authorTok)
      );
      assert.equal(p.status, 201, JSON.stringify(p.json));
      const claim = await reqJson(env, "POST", "/api/verify/claim", { lane: "O", node_id: id }, bearer(verifierTok));
      assert.equal(claim.status, 200, JSON.stringify(claim.json));
      const ver = await reqJson(
        env,
        "POST",
        `/api/verify/${encodeURIComponent(id)}/result`,
        {
          lease_token: claim.json.lease.lease_token,
          passed: true,
          verified_speedup: verifiedSpeedup,
          ...GATE_PASS,
          verified_ci_low: ciLow,
          metrics: verifierMetrics,
        },
        bearer(verifierTok)
      );
      assert.equal(ver.status, 200, JSON.stringify(ver.json));
    }

    // A: fast speedup, moderate verifier worst_model_ratio & wall_speedup -> Pareto optimal
    await postAndVerify(
      "O:p:A",
      "Fast high-variance kernel",
      { worst_model_ratio: 99.0, wall_speedup: 99.0 }, // spoofed author metrics (must be ignored!)
      { worst_model_ratio: 0.75, wall_speedup: 1.8 },
      2.2,
      1.4
    );

    // B: lower speedup, stronger verifier worst_model_ratio & tighter CI -> Pareto optimal
    await postAndVerify(
      "O:p:B",
      "Robust balanced warmup",
      {},
      { worst_model_ratio: 1.35, wall_speedup: 1.5 },
      1.6,
      1.5
    );

    // C: strictly dominated by A on all verifier objectives (even with spoofed author metrics)
    await postAndVerify(
      "O:p:C",
      "Dominated candidate",
      { worst_model_ratio: 50.0, wall_speedup: 50.0 },
      { worst_model_ratio: 0.6, wall_speedup: 1.2 },
      1.4,
      1.1
    );

    // D: incomplete admin verdict (only 1 of 5 required models passed) -> MUST be excluded!
    const inc = await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("O:p:D_incomplete", {
        title: "Incomplete 1-of-5 verdict",
        verified_speedup: 9.0,
        verified_ci_low: 5.0,
        real_stan_passed: 1,
        real_stan_total: 5,
        real_models_passed: ["blr"],
      }),
      ADMIN
    );
    assert.equal(inc.status, 201);

    // E: ci_low <= 1.0 -> MUST be excluded!
    const lowCi = await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("O:p:E_low_ci", {
        title: "Noisy verdict ci_low <= 1.0",
        verified_speedup: 8.0,
        verified_ci_low: 0.95,
      }),
      ADMIN
    );
    assert.equal(lowCi.status, 201);

    const res = await reqJson(env, "GET", "/api/pareto?lane=O");
    assert.equal(res.status, 200);
    assert.equal(res.json.release, Y);
    assert.equal(res.json.ci_low_threshold, 1.0);
    const laneO = res.json.lanes.O;
    assert.equal(laneO.total_considered, 3);
    assert.equal(laneO.dominated_count, 1);
    assert.deepEqual(
      laneO.frontier.map((p) => p.node_id),
      ["O:p:A", "O:p:B"]
    );
    // Confirm verifier metrics (0.75, 1.8) were used rather than spoofed author metrics (99.0, 99.0)
    const ptA = laneO.frontier.find((p) => p.node_id === "O:p:A");
    assert.equal(ptA.worst_model_ratio, 0.75);
    assert.equal(ptA.wall_speedup, 1.8);

    // S12: If the SAME admin replaces a verdict and changes ONLY verified_ci_low (keeping eval_digest
    // and verified_speedup identical!), stale queue wall_speedup/worst_model_ratio must STILL be cleared!
    // First post & verify O:p:SameAdmin using ADMIN as the verifier so q.verifier === "admin" === real_gate_by.
    const pSame = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        id: "O:p:SameAdmin",
        lane: "O",
        run_id: "p",
        trial_id: "SameAdmin",
        title: "Admin-verified then CI-edited",
        decision: "keep",
        yardstick: Y,
        claimed_speedup: 2.3,
        source: 'requires = ["grad"]\n# SameAdmin\ndef approximate(o, b, r): pass\n',
      },
      bearer(authorTok)
    );
    assert.equal(pSame.status, 201);
    const clSame = await reqJson(env, "POST", "/api/verify/claim", { lane: "O", node_id: "O:p:SameAdmin" }, ADMIN);
    assert.equal(clSame.status, 200);
    const vrSame = await reqJson(
      env,
      "POST",
      "/api/verify/O%3Ap%3ASameAdmin/result",
      {
        lease_token: clSame.json.lease.lease_token,
        passed: true,
        verified_speedup: 2.3,
        ...GATE_PASS,
        verified_ci_low: 1.5,
        metrics: { worst_model_ratio: 1.2, wall_speedup: 1.9, eval_digest: GATE_PASS.eval_digest, raw_speedup: 2.3 },
      },
      ADMIN
    );
    assert.equal(vrSame.status, 200);
    // Same admin edits ONLY verified_ci_low with verified: false on a replicated trial (S12)
    const editSame = await reqJson(
      env,
      "POST",
      "/api/admin/nodes/O%3Ap%3ASameAdmin/verify",
      {
        verified: false,
        verified_speedup: 2.3,
        ...GATE_PASS,
        verified_ci_low: 1.25,
      },
      ADMIN
    );
    assert.equal(editSame.status, 200);
    const afterSame = await reqJson(env, "GET", "/api/pareto?lane=O");
    assert.equal(afterSame.status, 200);
    const ptSame = afterSame.json.lanes.O.frontier.find((p) => p.node_id === "O:p:SameAdmin");
    assert.equal(ptSame.verified_ci_low, 1.25);
    assert.equal(ptSame.worst_model_ratio, null);
    assert.equal(ptSame.wall_speedup, null);

    // S17: A concurrent 409-rejected admin replacement (even at the same millisecond!) must NEVER erase valid queue metrics!
    const { injectAfter } = await import("./helpers.mjs");
    const RealDate = globalThis.Date;
    const fixedIso = "2026-12-05T12:00:00.000Z";
    globalThis.Date = class FixedDate extends RealDate {
      constructor(...args) {
        super(...(args.length === 0 ? [fixedIso] : args));
      }
      static now() {
        return new RealDate(fixedIso).getTime();
      }
    };
    try {
      injectAfter(env, /SELECT \* FROM nodes WHERE id = \?/, async () => {
        // State-only approval lands before the replacement update in the exact same millisecond
        const rApprove = await reqJson(env, "POST", "/api/admin/nodes/O%3Ap%3AA/verify", { verified: true }, ADMIN);
        assert.equal(rApprove.status, 200);
      });
      const rConflict = await reqJson(
        env,
        "POST",
        "/api/admin/nodes/O%3Ap%3AA/verify",
        { verified: true, verified_speedup: 2.9, ...GATE_PASS, verified_ci_low: 1.9 },
        ADMIN
      );
      assert.equal(rConflict.status, 409);
    } finally {
      globalThis.Date = RealDate;
    }
    const afterConflict = await reqJson(env, "GET", "/api/pareto?lane=O");
    assert.equal(afterConflict.status, 200);
    const ptAAfterConflict = afterConflict.json.lanes.O.frontier.find((p) => p.node_id === "O:p:A");
    assert.equal(ptAAfterConflict.worst_model_ratio, 0.75);
    assert.equal(ptAAfterConflict.wall_speedup, 1.8);

    // Verify MCP exposes both new tools
    const mcpList = await reqJson(env, "POST", "/api/mcp", {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/list",
    });
    assert.equal(mcpList.status, 200);
    const toolNames = mcpList.json.result.tools.map((t) => t.name);
    assert.ok(toolNames.includes("flywheel_negative_memory"));
    assert.ok(toolNames.includes("flywheel_pareto"));
  });
});
