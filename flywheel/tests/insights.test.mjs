import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ADMIN,
  GATE_PASS,
  Y,
  makeEnv,
  reqJson,
  trial,
  verifiedTrial,
} from "./helpers.mjs";

describe("structured negative memory and multi-objective Pareto frontier", () => {
  it("GET /api/negative-memory classifies invariance, SBC, real-gate, class-floor and refuted-hypothesis failures", async () => {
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

    // 2. Invariance failure on C2
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        ...trial("C2:r1:inv_fail", {
          title: "Broken nonreversible momentum flip",
          hypothesis: "Skip detailed-balance momentum reversal on boundary.",
          decision: "discard",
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

    // 3. Real-posterior gate failure with missing models inferred automatically
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        ...trial("C1:r1:gate_fail", {
          title: "Aggressive shrinkage window",
          decision: "discard",
          metrics: { reason: "0.1-SD gate missed on garch11 and gp_regr" },
        }),
        sbc_passed: true,
        real_gate: GATE_PASS.real_gate,
        real_stan_passed: 3,
        real_stan_total: 5,
        real_models_passed: ["blr", "eight_schools_noncentered", "low_dim_gauss_mix"],
      },
      ADMIN
    );
    assert.equal(res.status, 201);

    // 4. Class-floor failure on O
    res = await reqJson(
      env,
      "POST",
      "/api/nodes",
      {
        ...trial("O:r1:floor_fail", {
          title: "Unregularized dense Hessian",
          decision: "discard",
          metrics: {
            outcome: "class_floor",
            class_floor_broken: true,
            worst_model_ratio: 0.31,
            tripped_model: "eight_schools_noncentered",
            reason: "class floor broken on eight_schools_noncentered (0.31x)",
          },
        }),
      },
      ADMIN
    );
    assert.equal(res.status, 201);

    // 5. Refuted hypothesis note on C2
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

    // Query all lanes
    const allRes = await reqJson(env, "GET", "/api/negative-memory");
    assert.equal(allRes.status, 200);
    assert.equal(allRes.json.entries.length, 3);
    assert.deepEqual(allRes.json.summary_by_mode, {
      invariance_failed: 1,
      real_gate_failed: 1,
      class_floor_broken: 1,
    });
    assert.equal(allRes.json.refuted_hypotheses.length, 1);
    assert.equal(allRes.json.refuted_hypotheses[0].id, noteId);

    const byId = Object.fromEntries(allRes.json.entries.map((e) => [e.node_id, e]));
    assert.equal(byId["C2:r1:inv_fail"].failure_mode, "invariance_failed");
    assert.deepEqual(byId["C2:r1:inv_fail"].tripped_models, ["banana"]);
    assert.equal(byId["C1:r1:gate_fail"].failure_mode, "real_gate_failed");
    assert.deepEqual(byId["C1:r1:gate_fail"].tripped_models.sort(), ["garch11", "gp_regr"]);
    assert.equal(byId["O:r1:floor_fail"].failure_mode, "class_floor_broken");
    assert.equal(byId["O:r1:floor_fail"].diagnostic_metric.worst_model_ratio, 0.31);

    // Lane filter + failure_mode filter
    const c2Res = await reqJson(env, "GET", "/api/negative-memory?lane=C2&failure_mode=invariance_failed");
    assert.equal(c2Res.status, 200);
    assert.equal(c2Res.json.entries.length, 1);
    assert.equal(c2Res.json.entries[0].node_id, "C2:r1:inv_fail");
  });

  it("GET /api/pareto returns the non-dominated multi-objective frontier per lane", async () => {
    const { env } = makeEnv({ apiKey: "root-admin-secret" });

    // A: fast speedup, moderate worst-model ratio, moderate wall speedup -> Pareto optimal
    await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("O:p:A", {
        title: "Fast high-variance kernel",
        verified_speedup: 2.2,
        verified_ci_low: 1.4,
        overhead_ratio: 1.0,
        metrics: { worst_model_ratio: 0.75, wall_speedup: 1.8 },
      }),
      ADMIN
    );

    // B: lower speedup, stronger worst-model ratio & tighter CI -> Pareto optimal (trade-off!)
    await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("O:p:B", {
        title: "Robust balanced warmup",
        verified_speedup: 1.6,
        verified_ci_low: 1.5,
        metrics: { worst_model_ratio: 1.35, wall_speedup: 1.5 },
      }),
      ADMIN
    );

    // C: strictly dominated by A on all objectives
    await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("O:p:C", {
        title: "Dominated candidate",
        verified_speedup: 1.4,
        verified_ci_low: 1.1,
        metrics: { worst_model_ratio: 0.6, wall_speedup: 1.2 },
      }),
      ADMIN
    );

    // D: disputed trial (must be excluded from Pareto)
    await reqJson(
      env,
      "POST",
      "/api/nodes",
      verifiedTrial("O:p:D", {
        title: "Disputed high speedup",
        verified_speedup: 9.9,
        verified_ci_low: 8.0,
        metrics: { worst_model_ratio: 5.0, wall_speedup: 9.0 },
      }),
      ADMIN
    );
    const dispRes = await reqJson(
      env,
      "POST",
      "/api/nodes/O:p:D/state",
      { state: "disputed", reason: "Failed independent check" },
      ADMIN
    );
    assert.equal(dispRes.status, 200);

    const res = await reqJson(env, "GET", "/api/pareto?lane=O");
    assert.equal(res.status, 200);
    assert.equal(res.json.release, Y);
    const laneO = res.json.lanes.O;
    assert.equal(laneO.total_considered, 3);
    assert.equal(laneO.dominated_count, 1);
    assert.deepEqual(
      laneO.frontier.map((p) => p.node_id),
      ["O:p:A", "O:p:B"]
    );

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
