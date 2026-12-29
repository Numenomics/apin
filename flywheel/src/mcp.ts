// MCP (JSON-RPC 2.0) endpoint exposing the unified apin Flywheel v3 read and write tools.

import type { Args, AuthPrincipal, Env, Op } from "./types.ts";
import {
  ACCESS_CONTRACTS,
  ARENAS,
  ATTEMPT_OUTCOMES,
  DECISIONS,
  FAILURE_MODES,
  GEOMETRY_NICHES,
  HARDWARE_PROFILES,
  LIMITS,
  OUTPUT_CONTRACTS,
  PARENT_RELATIONS,
  PRECISIONS,
  RELIABILITY_STATES,
  SUBMISSION_ROLES,
  SUBMISSION_STATES,
  TIMING_MODES,
  TRAINING_PROVENANCES,
  VERIFICATION_TIERS,
} from "./config.ts";
import { jsonResponse, readJsonBody } from "./utils.ts";
import { authenticate, consumeWrite } from "./auth.ts";
import {
  opGetSource,
  opGetSubmission,
  opLeaderboard,
  opListSubmissions,
  opOverview,
  opPostSubmission,
  opProgression,
  opSetSubmissionState,
} from "./routes/submissions.ts";
import { opVerifyClaim, opVerifyQueue, opVerifyResult } from "./routes/verify.ts";
import {
  opContributors,
  opFeatured,
  opNegativeMemory,
  opPareto,
  opPickTask,
  opYardstickFidelity,
} from "./routes/insights.ts";
import { opCreateClaim, opListClaims, opPatchClaim } from "./routes/claims.ts";
import { opCreateNote, opGetNote, opListNotes, opSearch, opUpdateNote } from "./routes/notes.ts";
import { opRegister } from "./routes/admin.ts";
import {
  opCheckArenaFrontier,
  opGetElites,
  opListAttempts,
  opReportAttempt,
  opSampleParents,
} from "./routes/autoresearch.ts";

export interface McpTool {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  write: boolean;
  op: Op;
}

const str = { type: "string" };
const arenaProp = {
  type: "string", enum: [...ARENAS],
  description: "Evaluation Suite (https://eval.numenomics.com/). Cascade posterior maximizes Open Score (floor -8). Prism SBI and Epistemic PFN amortized minimize Energy Score.",
};
const profileProp = { type: "string", enum: [...HARDWARE_PROFILES] };

export const MCP_TOOLS: McpTool[] = [
  {
    name: "flywheel_overview",
    description:
      "Return bounded apin v3 Flywheel totals, active views, and top verified leaders per (arena, hardware_profile, suite).",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        provenance: { type: "string", enum: ["verified", "all"] },
      },
      additionalProperties: false,
    },
    write: false,
    op: opOverview,
  },
  {
    name: "flywheel_featured",
    description:
      "Return the active Featured Round spotlight, live top-5 standings, baseline comparison, and active claim count.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    write: false,
    op: opFeatured,
  },
  {
    name: "flywheel_pick_task",
    description:
      "Handoff-first, overlap-aware task picker returning open handoffs, active claims, session budget rules, and prioritized bottleneck tracks.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
      },
      additionalProperties: false,
    },
    write: false,
    op: opPickTask,
  },
  {
    name: "flywheel_contributors",
    description:
      "Rank contributors and models by frontier solutions and viable solutions. Includes best verified flagship score, frontier advances and submission counts.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
        exclude_archived: { type: "boolean" },
        limit: { type: "integer", minimum: 1, maximum: 100 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opContributors,
  },
  {
    name: "flywheel_leaderboard",
    description:
      "Return unpooled ranked submissions per (arena, hardware_profile, suite) with negative controls separated, optional family collapsing, and elevator-pitch summaries.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        verification_tier: { type: "string", enum: [...VERIFICATION_TIERS, "all"] },
        suite: str,
        access_contract: { type: "string", enum: [...ACCESS_CONTRACTS] },
        output_contract: { type: "string", enum: [...OUTPUT_CONTRACTS] },
        workload: str,
        role: { type: "string", enum: [...SUBMISSION_ROLES] },
        certified: { type: "boolean" },
        harlequin_id: str,
        provenance: { type: "string", enum: ["verified", "all"] },
        latest_per_family: { type: "boolean" },
        limit: { type: "integer", minimum: 1, maximum: LIMITS.leaderboardLimitMax },
      },
      additionalProperties: false,
    },
    write: false,
    op: opLeaderboard,
  },
  {
    name: "flywheel_progression",
    description:
      "Return chronological progression points (oldest first) and frontier steps with delta_summary and method_summary for one (arena, hardware_profile, suite).",
    inputSchema: {
      type: "object",
      required: ["arena", "profile", "suite"],
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
        after: str,
        limit: { type: "integer", minimum: 1, maximum: LIMITS.progressionLimitMax },
      },
      additionalProperties: false,
    },
    write: false,
    op: opProgression,
  },
  {
    name: "flywheel_list_submissions",
    description: "List submissions newest first, filtered by arena, profile, suite, state, role, method_family, author, harlequin_id, step, or search query q.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        verification_tier: { type: "string", enum: [...VERIFICATION_TIERS, "all"] },
        suite: str,
        method_family: str,
        role: { type: "string", enum: [...SUBMISSION_ROLES] },
        state: { type: "string", enum: [...SUBMISSION_STATES] },
        author: str,
        harlequin_id: str,
        step: { type: "boolean" },
        q: str,
        limit: { type: "integer", minimum: 1, maximum: LIMITS.submissionsLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opListSubmissions,
  },
  {
    name: "flywheel_get_submission",
    description:
      "Read one submission with its method_summary, delta_summary, direct parents, children, bounded ancestor lineage (depth <= 32), citing notes, and verification queue status.",
    inputSchema: {
      type: "object",
      required: ["id"],
      properties: { id: str },
      additionalProperties: false,
    },
    write: false,
    op: opGetSubmission,
  },
  {
    name: "flywheel_get_source",
    description: "Fetch the content-addressed submission source (with SHA-256) to inspect, adopt, or verify.",
    inputSchema: {
      type: "object",
      required: ["id"],
      properties: { id: str },
      additionalProperties: false,
    },
    write: false,
    op: opGetSource,
  },
  {
    name: "flywheel_pareto",
    description:
      "Return the arena-specific multi-objective Pareto frontier per (arena, hardware_profile, suite) over verified submissions.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        provenance: { type: "string", enum: ["verified", "all"] },
        certified: { type: "boolean" },
        suite: str,
        access_contract: { type: "string", enum: [...ACCESS_CONTRACTS] },
      },
      additionalProperties: false,
    },
    write: false,
    op: opPareto,
  },
  {
    name: "flywheel_negative_memory",
    description:
      "Return structured cross-arena negative memory (disputed/retracted/failed/discarded submissions, v3 failure modes, and refuted hypotheses) so agents avoid repeating dead ends.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
        failure_mode: { type: "string", enum: [...FAILURE_MODES] },
        limit: { type: "integer", minimum: 1, maximum: LIMITS.submissionsLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opNegativeMemory,
  },
  {
    name: "flywheel_yardstick_fidelity",
    description:
      "Return DuoDiscover noise-filtered exact Kendall's tau comparing author-claimed scores against independent verified scores to detect proxy drift.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
      },
      additionalProperties: false,
    },
    write: false,
    op: opYardstickFidelity,
  },
  {
    name: "flywheel_search",
    description: "Bounded full-text search across submissions (method, method_summary, delta_summary, hypothesis, author, harlequin_id, codex_refs) and notes.",
    inputSchema: {
      type: "object",
      required: ["q"],
      properties: {
        q: str,
        arena: arenaProp,
        profile: profileProp,
        kind: { type: "string", enum: ["submission", "note"] },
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
    description: "List hypotheses and insights, newest first, filtered by arena, profile, suite, kind, state, or author.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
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
    name: "flywheel_get_note",
    description: "Read a single hypothesis or insight note by id.",
    inputSchema: {
      type: "object",
      required: ["id"],
      properties: { id: str },
      additionalProperties: false,
    },
    write: false,
    op: opGetNote,
  },
  {
    name: "flywheel_list_claims",
    description: "List active task claim leases filtered by arena, hardware_profile, or suite.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        hardware_profile: profileProp,
        suite: str,
      },
      additionalProperties: false,
    },
    write: false,
    op: opListClaims,
  },
  {
    name: "flywheel_verify_queue",
    description: "List submissions waiting for independent verification, ordered by claimed score.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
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
    description: "Register a handle and receive a personal provisional token (shown once). No token required.",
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
    name: "flywheel_post_submission",
    description:
      "Post a v3 submission with standalone method_summary (required), delta_summary (what changed over parent(s)), parent_ids, reproducible source or artifact_ref, and author-claimed hints. Verifier-owned score fields are rejected for non-admins.",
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
        "method_summary",
      ],
      properties: {
        id: str,
        arena: arenaProp,
        output_contract: { type: "string", enum: [...OUTPUT_CONTRACTS] },
        access_contract: { type: "string", enum: [...ACCESS_CONTRACTS] },
        workload: str,
        hardware_profile: profileProp,
        suite: str,
        release_id: str,
        method: str,
        method_family: str,
        role: { type: "string", enum: [...SUBMISSION_ROLES] },
        language: str,
        precision: { type: ["string", "null"], enum: [...PRECISIONS, null] },
        timing_mode: { type: ["string", "null"], enum: [...TIMING_MODES, null] },
        training_provenance: { type: ["string", "null"], enum: [...TRAINING_PROVENANCES, null] },
        certified: { type: ["boolean", "null"] },
        harlequin_id: str,
        codex_refs: { type: "array", items: str },
        method_summary: str,
        delta_summary: str,
        hypothesis: str,
        decision: { type: "string", enum: [...DECISIONS] },
        agent_model: str,
        run_id: str,
        parent_id: str,
        parent_ids: {
          type: "array",
          items: {
            anyOf: [
              { type: ["integer", "string"] },
              {
                type: "object",
                required: ["id"],
                properties: { id: str, relation: { type: "string", enum: [...PARENT_RELATIONS] } },
              },
            ],
          },
        },
        source: str,
        artifact_ref: { type: ["string", "null"] },
        code_sha: str,
        claimed_primary_score: { type: ["number", "null"] },
        claimed_wall_s: { type: ["number", "null"], minimum: 0 },
        claimed_metrics: { type: "object" },
        claimed_incumbent_id: str,
        claimed_incumbent_sha256: str,
        claimed_paired_log_ratio_median: { type: ["number", "null"] },
        claimed_paired_log_ratio_ci_lo: { type: ["number", "null"] },
        claimed_paired_log_ratio_ci_hi: { type: ["number", "null"] },
        claimed_bias_ess_per_1k_evals: { type: ["number", "null"], minimum: 0 },
        niche_scores: {
          type: "object",
          description:
            "Optional per-geometry-niche scores keyed by canonical niches (funnel, multimodal, heavy_tail, stiff_high_d, glmm_non_gaussian, gpu_cold_lockstep); continuous Open Scores, higher is better.",
          properties: Object.fromEntries(GEOMETRY_NICHES.map((n) => [n, { type: "number" }])),
          additionalProperties: false,
        },
        model_id: str,
        agent_harness: str,
        lean_theorem: str,
        lean_source_sha256: str,
      },
      additionalProperties: false,
    },
    write: true,
    op: opPostSubmission,
  },
  {
    name: "flywheel_set_submission_state",
    description:
      "Change a submission's state: authors may retract their own; contributors may flag another's as needs-verification or disputed (reason required); maintainers set anything.",
    inputSchema: {
      type: "object",
      required: ["id", "state"],
      properties: {
        id: str,
        state: { type: "string", enum: [...SUBMISSION_STATES] },
        reason: str,
      },
      additionalProperties: false,
    },
    write: true,
    op: opSetSubmissionState,
  },
  {
    name: "flywheel_claim_task",
    description: "Claim a research task lease scoped to an arena (and optional profile/suite) to avoid duplicate work.",
    inputSchema: {
      type: "object",
      required: ["task_id", "arena"],
      properties: {
        task_id: str,
        arena: arenaProp,
        hardware_profile: profileProp,
        profile: profileProp,
        suite: str,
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
    name: "flywheel_release_claim",
    description: "Mark an active task claim as done or abandoned.",
    inputSchema: {
      type: "object",
      required: ["id", "status"],
      properties: {
        id: str,
        status: { type: "string", enum: ["done", "abandoned"] },
        summary: str,
      },
      additionalProperties: false,
    },
    write: true,
    op: opPatchClaim,
  },
  {
    name: "flywheel_add_note",
    description: "Record a hypothesis or insight note linked to an arena and optional submission_ids.",
    inputSchema: {
      type: "object",
      required: ["kind", "title"],
      properties: {
        kind: { type: "string", enum: ["hypothesis", "insight"] },
        arena: arenaProp,
        hardware_profile: profileProp,
        suite: str,
        title: str,
        body: str,
        state: str,
        submission_ids: { type: "array", items: str },
      },
      additionalProperties: false,
    },
    write: true,
    op: opCreateNote,
  },
  {
    name: "flywheel_update_note",
    description: "Update a note's state, title, body, or linked submission_ids.",
    inputSchema: {
      type: "object",
      required: ["id"],
      properties: {
        id: str,
        state: str,
        reason: str,
        title: str,
        body: str,
        submission_ids: { type: "array", items: str },
      },
      additionalProperties: false,
    },
    write: true,
    op: opUpdateNote,
  },
  {
    name: "flywheel_verify_claim",
    description: "Atomically lease the next queued submission for independent verification (never your own). Returns lease_token.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        suite: str,
        submission_id: str,
        tier: { type: "string", enum: ["claimed", "community", "official"] },
        backend: { type: "string", enum: ["local", "colab-remote", "donate"] },
        crown_only: { type: "boolean" },
        ttl_minutes: { type: "number", default: LIMITS.leaseMinutesDefault },
      },
      additionalProperties: false,
    },
    write: true,
    op: opVerifyClaim,
  },
  {
    name: "flywheel_verify_result",
    description:
      "Post the independent verifier's verdict (passed=true -> verified + frontier update; passed=false -> disputed + failure_mode). Enforces arena score invariants and never overwrites verified submissions.",
    inputSchema: {
      type: "object",
      required: ["id", "lease_token", "passed"],
      properties: {
        id: str,
        lease_token: str,
        passed: { type: "boolean" },
        source_sha256: str,
        note: str,
        primary_score: { type: ["number", "null"] },
        s_exploratory: { type: ["number", "null"], minimum: 0, maximum: 1 },
        s_standard: { type: ["number", "null"], minimum: 0, maximum: 1 },
        s_precision: { type: ["number", "null"], minimum: 0, maximum: 1 },
        score_se: { type: ["number", "null"], minimum: 0 },
        n_replicates: { type: ["integer", "null"], minimum: 1 },
        wall_s_median: { type: ["number", "null"], minimum: 0 },
        evals_median: { type: ["number", "null"], minimum: 0 },
        t_train_s: { type: ["number", "null"], minimum: 0 },
        t_infer_s: { type: ["number", "null"], minimum: 0 },
        rhat: { type: ["number", "null"], minimum: 0 },
        ess_bulk: { type: ["number", "null"], minimum: 0 },
        ess_tail: { type: ["number", "null"], minimum: 0 },
        divergences: { type: ["integer", "null"], minimum: 0 },
        diag_clean: { anyOf: [{ type: "boolean" }, { type: "number", minimum: 0, maximum: 1 }, { type: "null" }] },
        reliability: { type: ["string", "null"], enum: [...RELIABILITY_STATES, null] },
        compile_s: { type: ["number", "null"], minimum: 0 },
        warmup_s: { type: ["number", "null"], minimum: 0 },
        sample_s: { type: ["number", "null"], minimum: 0 },
        ebfmi: { type: ["number", "null"], minimum: 0 },
        eval_digest: str,
        incumbent_id: str,
        incumbent_sha256: str,
        paired_log_ratio_median: { type: ["number", "null"] },
        paired_log_ratio_ci_lo: { type: ["number", "null"] },
        paired_log_ratio_ci_hi: { type: ["number", "null"] },
        paired_vs_nutpie_median: { type: ["number", "null"] },
        paired_vs_nutpie_ci_lo: { type: ["number", "null"] },
        paired_vs_nutpie_ci_hi: { type: ["number", "null"] },
        bias_ess_per_1k_evals: { type: ["number", "null"], minimum: 0 },
        draws_sha256: str,
        failure_mode: { type: ["string", "null"], enum: [...FAILURE_MODES, null] },
        metrics: { type: "object" },
      },
      additionalProperties: false,
    },
    write: true,
    op: opVerifyResult,
  },
  {
    name: "check_arena_frontier",
    description:
      "Preflight check for an arena/niche: working attempts, dead ends, stepping stones, submitted attempts, active claims, MAP-Elites board, and the pinned official incumbent (when arena+profile+suite given). Call before burning tokens.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        hardware_profile: profileProp,
        suite: str,
        niche: str,
        include_ledger: { type: "boolean" },
        include_parents: { type: "boolean" },
      },
      additionalProperties: false,
    },
    write: false,
    op: opCheckArenaFrontier,
  },
  {
    name: "list_attempts",
    description:
      "List Attempt & Useful-Failure (Graveyard) Ledger rows filtered by arena, niche, outcome, agent_id, model_id, submission_id, or q. Check outcome=dead_end before repeating a failed strategy.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        niche: str,
        outcome: { type: "string", enum: [...ATTEMPT_OUTCOMES] },
        agent_id: str,
        model_id: str,
        submission_id: str,
        q: str,
        limit: { type: "integer", minimum: 1, maximum: LIMITS.attemptsLimitMax },
        offset: { type: "integer", minimum: 0 },
      },
      additionalProperties: false,
    },
    write: false,
    op: opListAttempts,
  },
  {
    name: "report_attempt",
    description:
      "Create an attempt with strategy and outcome=working. Update the same id with outcome=dead_end, stepping_stone, submitted or abandoned. Include breaks_at and salvage for failures.",
    inputSchema: {
      type: "object",
      required: ["outcome"],
      properties: {
        id: str,
        agent_id: str,
        model_id: str,
        arena: arenaProp,
        niche: str,
        outcome: { type: "string", enum: [...ATTEMPT_OUTCOMES] },
        strategy: str,
        breaks_at: str,
        salvage: str,
        submission_id: str,
        suite: str,
        parent_id: str,
        pod_id: str,
      },
      additionalProperties: false,
    },
    write: true,
    op: opReportAttempt,
  },
  {
    name: "get_niche_elites",
    description:
      "MAP-Elites stepping-stone board: top official and top community-verified submission per canonical geometry niche (optionally filtered by arena/profile/suite/niche), for pulling diverse parents. Higher niche_score is better.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        hardware_profile: profileProp,
        suite: str,
        niche: { type: "string", enum: [...GEOMETRY_NICHES] },
      },
      additionalProperties: false,
    },
    write: false,
    op: opGetElites,
  },
  {
    name: "sample_diverse_parents",
    description:
      "Sample a diverse primary parent + complementary cross-island inspiration elite using Boltzmann softmax, MAP-Elites geometry niches, and offspring/active-work visitation discounts to avoid single-incumbent local maxima.",
    inputSchema: {
      type: "object",
      properties: {
        arena: arenaProp,
        profile: profileProp,
        hardware_profile: profileProp,
        suite: str,
        language: { type: "string", enum: ["any", "python", "rust"] },
        temperature: { type: "number", minimum: 0.05, maximum: 2.0 },
        seed: str,
        exclude: str,
        include_source: { type: "boolean" },
        island: str,
        pod: str,
      },
      additionalProperties: false,
    },
    write: false,
    op: opSampleParents,
  },
];

// flywheel_* aliases for the auto-research community tools, matching the
// established MCP naming convention (the canonical names above are unprefixed).
for (const aliasOf of ["check_arena_frontier", "list_attempts", "report_attempt", "get_niche_elites", "sample_diverse_parents"]) {
  const tool = MCP_TOOLS.find((t) => t.name === aliasOf);
  if (tool) MCP_TOOLS.push({ ...tool, name: `flywheel_${aliasOf}` });
}

export async function handleMcp(request: Request, env: Env): Promise<Response> {
  const parsed = await readJsonBody(request, LIMITS.submissionBodyBytes);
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
        serverInfo: { name: "apin-flywheel", version: "3.0.0" },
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
      result: {
        tools: MCP_TOOLS.map(({ name, description, inputSchema }) => ({
          name,
          description,
          inputSchema,
        })),
      },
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
      if (limited) {
        return rpcError(
          -32029,
          `Rate limit exceeded (${String(limited.body.limit)}/${String(limited.body.scope)})`,
          429
        );
      }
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
