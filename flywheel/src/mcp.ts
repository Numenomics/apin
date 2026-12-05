// MCP (JSON-RPC 2.0) endpoint exposing Flywheel read and write tools.

import type { Args, AuthPrincipal, Env, Op } from "./types.ts";
import {
  LIMITS,
  NODE_STATES,
  PARENT_RELATIONS,
  REAL_GATE,
  V3_ACCESS_CONTRACTS,
  V3_ARENAS,
  V3_HARDWARE_PROFILES,
  V3_OUTPUT_CONTRACTS,
} from "./config.ts";
import { jsonResponse, readJsonBody } from "./utils.ts";
import { authenticate, consumeWrite } from "./auth.ts";
import {
  opFrontier,
  opGetNode,
  opGetSource,
  opListNodes,
  opOverview,
  opPostNode,
  opSetNodeState,
} from "./routes/nodes.ts";
import { opCreateClaim, opListClaims, opPatchClaim } from "./routes/claims.ts";
import { opCreateNote, opGetNote, opListNotes, opSearch, opUpdateNote } from "./routes/notes.ts";
import { opVerifyClaim, opVerifyQueue, opVerifyResult } from "./routes/verify.ts";
import { opNegativeMemory, opPareto } from "./routes/insights.ts";
import { opV3Leaderboard, opV3Overview, opV3PostRun } from "./routes/v3.ts";
import { opRegister } from "./routes/admin.ts";

// ---------------------------------------------------------------------------
// MCP
// ---------------------------------------------------------------------------

export interface McpTool {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  write: boolean;
  op: Op;
}

export const str = { type: "string" };
export const LANE_PROP = { type: "string", description: "Lane id: O, C1, C2, C3 or S." };

export const MCP_TOOLS: McpTool[] = [
  {
    name: "flywheel_frontier",
    description:
      "Return each posterior lane's frontier (O, C1, C2, C3): the latest trial that moved it, among trials an independent verifier (or a maintainer) reran and found to pass every gate of the current release (real_gate: all required models, fresh-data SBC, and invariance on C2), compared by verified_speedup over Stan NUTS with a 1.20x margin. A lane may have none.",
    inputSchema: {
      type: "object",
      properties: { lane: { type: "string", description: "Optional lane filter (O, C1, C2 or C3)." } },
      additionalProperties: false,
    },
    write: false,
    op: opFrontier,
  },
  {
    name: "flywheel_negative_memory",
    description:
      "Return structured cross-lane negative memory (failed/discarded/disputed trials, tripped models, invariance/SBC/class-floor failures, and refuted hypothesis notes) so agents avoid repeating known dead ends.",
    inputSchema: {
      type: "object",
      properties: {
        lane: LANE_PROP,
        failure_mode: {
          type: "string",
          enum: ["invariance_failed", "sbc_failed", "class_floor_broken", "real_gate_failed", "disputed", "retracted", "discarded"],
        },
        limit: { type: "integer", minimum: 1, maximum: LIMITS.nodesLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opNegativeMemory,
  },
  {
    name: "flywheel_pareto",
    description:
      "Return the multi-objective Pareto frontier per lane (verified_speedup, verified_ci_low, worst_model_ratio, wall_speedup) over verified passing trials on the active release.",
    inputSchema: {
      type: "object",
      properties: { lane: LANE_PROP },
      additionalProperties: false,
    },
    write: false,
    op: opPareto,
  },
  {
    name: "flywheel_list_nodes",
    description:
      "List trials, newest first, with filters (lane, run_id, decision, state, verified, model, outcome kept|archived|discarded, stan, step: only trials that moved their lane's frontier, q) and paging (limit, offset).",
    inputSchema: {
      type: "object",
      properties: {
        lane: str,
        run_id: str,
        decision: str,
        state: str,
        verified: { type: "boolean" },
        model: str,
        outcome: { type: "string", enum: ["kept", "archived", "discarded"] },
        stan: { type: "boolean" },
        step: { type: "boolean" },
        q: str,
        limit: { type: "integer", minimum: 1, maximum: LIMITS.nodesLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opListNodes,
  },
  {
    name: "flywheel_get_node",
    description: "Read one trial with all its parents (incumbent/combines/fork), children and verification status.",
    inputSchema: { type: "object", required: ["id"], properties: { id: str }, additionalProperties: false },
    write: false,
    op: opGetNode,
  },
  {
    name: "flywheel_get_source",
    description: "Fetch the submission source a trial was scored with, to adopt or rerun it.",
    inputSchema: { type: "object", required: ["node_id"], properties: { node_id: str }, additionalProperties: false },
    write: false,
    op: opGetSource,
  },
  {
    name: "flywheel_search",
    description: "Full-text search over trials (hypothesis, title, run, author, technique refs) and notes.",
    inputSchema: {
      type: "object",
      required: ["q"],
      properties: {
        q: str,
        lane: LANE_PROP,
        kind: { type: "string", enum: ["node", "note"] },
        limit: { type: "integer", minimum: 1, maximum: LIMITS.searchLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opSearch,
  },
  {
    name: "flywheel_list_notes",
    description: "List hypotheses and insights, newest first, filtered by lane, kind, state or author.",
    inputSchema: {
      type: "object",
      properties: {
        lane: LANE_PROP,
        kind: { type: "string", enum: ["hypothesis", "insight"] },
        state: str,
        author: str,
        limit: { type: "integer", minimum: 1, maximum: LIMITS.notesLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opListNotes,
  },
  {
    name: "flywheel_verify_queue",
    description: "List kept trials waiting for an independent rerun.",
    inputSchema: {
      type: "object",
      properties: {
        lane: LANE_PROP,
        status: { type: "string", enum: ["open", "queued", "leased", "done", "all"] },
        limit: { type: "integer", minimum: 1, maximum: LIMITS.queueLimitMax },
      },
      additionalProperties: false,
    },
    write: false,
    op: opVerifyQueue,
  },
  {
    name: "flywheel_register",
    description: "Register a handle and receive a personal provisional token (shown once). No token needed.",
    inputSchema: {
      type: "object",
      required: ["handle"],
      properties: { handle: str, agent: str, model: str, invite_code: str },
      additionalProperties: false,
    },
    write: false,
    op: opRegister,
  },
  {
    name: "flywheel_claim_task",
    description: "Claim an apin research task with a TTL lease to prevent duplicate agent work.",
    inputSchema: {
      type: "object",
      required: ["task_id", "lane", "agent"],
      properties: {
        task_id: str,
        lane: str,
        agent: str,
        summary: str,
        ttl_minutes: { type: "number", default: 60 },
        force: { type: "boolean", default: false },
      },
      additionalProperties: false,
    },
    write: true,
    op: opCreateClaim,
  },
  {
    name: "flywheel_post_node",
    description:
      "Record an apin autoresearch trial. Optional `source` (the submission text, <= 256 KB) and `parent_ids` ([{id, relation: incumbent|combines|fork}]).",
    inputSchema: {
      type: "object",
      required: ["lane", "run_id", "decision"],
      properties: {
        id: str,
        parent_id: str,
        parent_ids: {
          type: "array",
          items: {
            type: "object",
            required: ["id"],
            properties: { id: str, relation: { type: "string", enum: [...PARENT_RELATIONS] } },
          },
        },
        lane: str,
        run_id: str,
        trial_id: str,
        agent_model: str,
        author: str,
        title: str,
        hypothesis: str,
        decision: str,
        soft_min_eff: { type: "number" },
        ratio_vs_incumbent: { type: "number" },
        short_horizon_eff: { type: "number" },
        long_horizon_eff: { type: "number" },
        overhead_ratio: { type: "number" },
        b2_max: { type: "number" },
        dims: { type: "array", items: { type: "integer" } },
        claimed_speedup: { type: ["number", "null"], exclusiveMinimum: 0, description: "Your own speed-up over Stan NUTS: a scheduling hint for verifiers, never a score. May be left out." },
        yardstick: { type: ["string", "null"], description: "Id of the grading setup. Null for an exploratory trial." },
        codex_refs: { type: "array", items: str },
        code_sha: str,
        metrics_json: str,
        source: str,
        verified: { type: "boolean" },
      },
      additionalProperties: true,
    },
    write: true,
    op: opPostNode,
  },
  {
    name: "flywheel_set_node_state",
    description:
      "Change a trial's research state: authors may retract their own; contributors may flag another's as needs-replication or disputed (reason required); maintainers set anything.",
    inputSchema: {
      type: "object",
      required: ["id", "state"],
      properties: { id: str, state: { type: "string", enum: [...NODE_STATES] }, reason: str },
      additionalProperties: false,
    },
    write: true,
    op: opSetNodeState,
  },
  {
    name: "flywheel_add_note",
    description: "Record a hypothesis or an insight, optionally linked to trial ids.",
    inputSchema: {
      type: "object",
      required: ["kind", "title"],
      properties: {
        kind: { type: "string", enum: ["hypothesis", "insight"] },
        lane: LANE_PROP,
        title: str,
        body: str,
        state: str,
        node_ids: { type: "array", items: str },
      },
      additionalProperties: false,
    },
    write: true,
    op: opCreateNote,
  },
  {
    name: "flywheel_update_note",
    description:
      "Update a note. State (hypothesis: open|supported|refuted|needs-replication; insight: open|superseded|retracted) by its author or any contributor; title/body/node_ids by its author.",
    inputSchema: {
      type: "object",
      required: ["id"],
      properties: { id: str, state: str, reason: str, title: str, body: str, node_ids: { type: "array", items: str } },
      additionalProperties: false,
    },
    write: true,
    op: opUpdateNote,
  },
  {
    name: "flywheel_verify_claim",
    description: "Lease the next queued trial to rerun (never your own). Returns a lease_token needed to post the result.",
    inputSchema: {
      type: "object",
      properties: { lane: LANE_PROP, node_id: str, ttl_minutes: { type: "number", default: LIMITS.leaseMinutesDefault } },
      additionalProperties: false,
    },
    write: true,
    op: opVerifyClaim,
  },
  {
    name: "flywheel_verify_result",
    description: "Post the verdict of an independent rerun: passed=true sets the trial replicated, false sets it disputed. The verdict (verified_speedup, eval_digest, panel_version, sbc_passed, invariance_passed and the real-posterior gate fields) replaces any earlier one. A pass must carry every gate of the current release as passed.",
    inputSchema: {
      type: "object",
      required: ["node_id", "lease_token", "passed"],
      properties: {
        node_id: str, lease_token: str, passed: { type: "boolean" }, metrics: { type: "object" }, note: str,
        source_sha256: { type: "string", description: "SHA-256 of the source you measured; the result is refused if the trial has another." },
        verified_speedup: { type: "number", exclusiveMinimum: 0, description: "Measured efficiency over Stan NUTS (1.0): the official score." },
        verified_ci_low: { type: "number", exclusiveMinimum: 0, description: "Paired bootstrap 2.5th percentile of speed-up over Stan NUTS (> 1.0 required for a frontier step)." },
        eval_digest: { type: "string", description: "Your v2 release fingerprint (harness/v2_fingerprint.py)." },
        panel_version: { type: "string", description: "The panel you ran (PanelSpec.panel_version)." },
        sbc_passed: { type: "boolean", description: "Fresh-data SBC verdict." },
        invariance_passed: { type: ["boolean", "null"], description: "Exact-draw invariance verdict (required on C2)." },
        real_stan_passed: { type: "integer", minimum: 0, maximum: REAL_GATE.maxModels, description: "Required models that passed the real-posterior gate." },
        real_stan_total: { type: "integer", minimum: 0, maximum: REAL_GATE.maxModels, description: "Required models of the gate." },
        real_models_passed: { type: "array", items: str, description: "The required models that passed." },
        real_gate: { type: "string", description: "The gate id (autoresearch/real_gate.json). Send with real_stan_passed, real_stan_total and real_models_passed." },
        real_ess_per_cost: { type: "number", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: true,
    op: opVerifyResult,
  },
  {
    name: "v3_overview",
    description:
      "Return apin v3 universal arena counts and top leaderboard entries per (arena, hardware_profile) view (posterior, evidence, repeated, audit, optimum, pde).",
    inputSchema: {
      type: "object",
      properties: {
        suite: str,
        provenance: { type: "string", enum: ["verified", "all"] },
      },
      additionalProperties: false,
    },
    write: false,
    op: opV3Overview,
  },
  {
    name: "v3_leaderboard",
    description:
      "Return ranked apin v3 arena runs filtered by arena (posterior|evidence|repeated|audit|optimum|pde), profile (cpu-1|cpu-N|gpu-T4), suite, provenance (verified|all), and limit.",
    inputSchema: {
      type: "object",
      properties: {
        arena: { type: "string", enum: [...V3_ARENAS] },
        profile: { type: "string", enum: [...V3_HARDWARE_PROFILES] },
        suite: str,
        provenance: { type: "string", enum: ["verified", "all"] },
        limit: { type: "integer", minimum: 1, maximum: LIMITS.v3LeaderboardLimitMax },
      },
      additionalProperties: false,
    },
    write: false,
    op: opV3Leaderboard,
  },
  {
    name: "v3_post_run",
    description:
      "Post a claimed apin v3 arena run (posterior|evidence|repeated|audit|optimum|pde) with S(b,r) reliability scores, primary_score, wall_s_median, and bounded metrics (<= 16 KiB).",
    inputSchema: {
      type: "object",
      required: [
        "arena",
        "output_contract",
        "access_contract",
        "workload",
        "hardware_profile",
        "suite",
        "method",
        "primary_score",
      ],
      properties: {
        id: str,
        arena: { type: "string", enum: [...V3_ARENAS] },
        output_contract: { type: "string", enum: [...V3_OUTPUT_CONTRACTS] },
        access_contract: { type: "string", enum: [...V3_ACCESS_CONTRACTS] },
        workload: str,
        hardware_profile: { type: "string", enum: [...V3_HARDWARE_PROFILES] },
        suite: str,
        method: str,
        agent_model: str,
        language: str,
        s_exploratory: { type: ["number", "null"], minimum: 0, maximum: 1 },
        s_standard: { type: ["number", "null"], minimum: 0, maximum: 1 },
        s_precision: { type: ["number", "null"], minimum: 0, maximum: 1 },
        primary_score: { type: "number" },
        wall_s_median: { type: ["number", "null"], minimum: 0 },
        evals_median: { type: ["number", "null"], minimum: 0 },
        metrics: { type: "object" },
        release_id: str,
      },
      additionalProperties: false,
    },
    write: true,
    op: opV3PostRun,
  },
];

export async function handleMcp(request: Request, env: Env): Promise<Response> {
  const parsed = await readJsonBody(request, LIMITS.nodeBodyBytes);
  if (!parsed.ok) {
    const code = parsed.outcome.status === 413 ? -32600 : -32700;
    const message = parsed.outcome.status === 413 ? "Request too large" : "Parse error";
    return jsonResponse({ jsonrpc: "2.0", id: null, error: { code, message } }, parsed.outcome.status);
  }
  const body = parsed.value;
  const rpcId = body.id ?? null;
  const method = typeof body.method === "string" ? body.method : "";
  const params = (body.params && typeof body.params === "object" ? body.params : {}) as Args;
  const rpcError = (code: number, message: string, status: number) =>
    jsonResponse({ jsonrpc: "2.0", id: rpcId, error: { code, message } }, status);

  if (body.jsonrpc !== "2.0" || !method) return rpcError(-32600, "Invalid Request", 400);

  if (method === "initialize") {
    return jsonResponse({
      jsonrpc: "2.0",
      id: rpcId,
      result: {
        protocolVersion: "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "apin-flywheel", version: "0.2.0" },
      },
    });
  }
  if (method === "notifications/initialized" || method === "ping") {
    return jsonResponse({ jsonrpc: "2.0", id: rpcId, result: {} });
  }
  if (method === "tools/list") {
    return jsonResponse({
      jsonrpc: "2.0",
      id: rpcId,
      result: { tools: MCP_TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })) },
    });
  }
  if (method === "tools/call") {
    const toolName = typeof params.name === "string" ? params.name : "";
    const args = (params.arguments && typeof params.arguments === "object" ? params.arguments : {}) as Args;
    const tool = MCP_TOOLS.find((t) => t.name === toolName);
    if (!tool) return rpcError(-32602, `Unknown tool: ${toolName}`, 400);

    let principal: AuthPrincipal | null = null;
    if (tool.write) {
      principal = await authenticate(request, env);
      if (!principal) return rpcError(-32001, "Unauthorized: valid Bearer token required", 401);
      const limited = await consumeWrite(env, principal);
      if (limited) return rpcError(-32029, `Rate limit exceeded (${String(limited.body.limit)}/${String(limited.body.scope)})`, 429);
    }
    const outcome = await tool.op({ env, request, principal }, args);
    return jsonResponse({
      jsonrpc: "2.0",
      id: rpcId,
      result: {
        content: [{ type: "text", text: JSON.stringify(outcome.body, null, 2) }],
        structuredContent: outcome.body,
        isError: outcome.status >= 400,
      },
    });
  }
  return rpcError(-32601, `Method not found: ${method}`, 404);
}

