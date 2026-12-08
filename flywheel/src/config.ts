// apin Flywheel v3 configuration, limits, contracts, and ranking metadata.

export const V3_RELEASE_ID = "v3-arena-v1";

export const ARENAS = ["posterior", "evidence", "amortized", "sbi", "audit", "optimum", "pde"] as const;
export type Arena = (typeof ARENAS)[number];

export const OUTPUT_CONTRACTS = [
  "distribution",
  "queries",
  "evidence",
  "audit",
  "optimum",
  "pde_solution",
] as const;
export type OutputContract = (typeof OUTPUT_CONTRACTS)[number];

export const ACCESS_CONTRACTS = ["blackbox", "whitebox", "simulator", "multifidelity"] as const;
export type AccessContract = (typeof ACCESS_CONTRACTS)[number];

export const HARDWARE_PROFILES = ["cpu-1", "cpu-N", "gpu-T4"] as const;
export type HardwareProfile = (typeof HARDWARE_PROFILES)[number];

export const SUBMISSION_ROLES = ["contender", "baseline", "negative_control"] as const;
export type SubmissionRole = (typeof SUBMISSION_ROLES)[number];

export const PRECISIONS = ["fp32", "fp64", "mixed"] as const;
export const TIMING_MODES = ["cold", "warm"] as const;
export const TRAINING_PROVENANCES = ["verifier_metered", "supplied_artifact"] as const;

export const MODEL_BENCH_CODEX_MODES = ["off", "on"] as const;
export type ModelBenchCodexMode = (typeof MODEL_BENCH_CODEX_MODES)[number];

export const MODEL_BENCH_STOPPED_REASONS = [
  "self_declared",
  "wall_cap",
  "token_cap",
  "eval_cap",
  "error",
] as const;
export type ModelBenchStoppedReason = (typeof MODEL_BENCH_STOPPED_REASONS)[number];

export const MODEL_BENCH_INFRA_STATUSES = ["ok", "infra_error"] as const;
export type ModelBenchInfraStatus = (typeof MODEL_BENCH_INFRA_STATUSES)[number];

export const MODEL_BENCH_SPLITS = ["public", "heldout"] as const;
export type ModelBenchSplit = (typeof MODEL_BENCH_SPLITS)[number];

export const MODEL_BENCH_DIRECTIONS = ["higher_is_better", "lower_is_better"] as const;
export type ModelBenchDirection = (typeof MODEL_BENCH_DIRECTIONS)[number];

export const MODEL_BENCH_ELIGIBILITIES = ["eligible", "disqualified", "infra_miss"] as const;
export type ModelBenchEligibility = (typeof MODEL_BENCH_ELIGIBILITIES)[number];

export const SUBMISSION_STATES = [
  "claimed",
  "needs-verification",
  "verified",
  "disputed",
  "retracted",
] as const;
export type SubmissionState = (typeof SUBMISSION_STATES)[number];

/** States a contributor may set on someone else's submission (with a reason). */
export const FLAG_STATES = new Set<string>(["needs-verification", "disputed"]);
/** States only a maintainer may move a submission out of. */
export const LOCKED_STATES = new Set<string>(["verified", "retracted"]);
/** States a verifier lease result may overwrite. */
export const RESULT_WRITABLE_STATES = ["claimed", "needs-verification", "disputed"] as const;

export const DECISIONS = [
  "submitted",
  "keep",
  "keep_baseline",
  "keep_simpler",
  "discard_no_gain",
  "discard_failed",
  "discard_invalid",
  "exploratory",
] as const;

export const FAILURE_MODES = [
  "mode_collapse",
  "timeout",
  "oom",
  "cert_violation",
  "fp64_diff_failed",
  "fpr_exceeded",
  "below_prior_control",
  "boundary_failed",
  "accuracy_failed",
  "invalid",
  "disputed",
  "retracted",
] as const;
export type FailureMode = (typeof FAILURE_MODES)[number];

export const PARENT_RELATIONS = new Set(["incumbent", "combines", "fork"]);
export const VALID_CLAIM_PATCH_STATUSES = new Set(["done", "abandoned"]);
export const VALID_ROLES = new Set(["contributor", "admin", "provisional"]);
export const NOTE_STATES: Record<string, string[]> = {
  hypothesis: ["open", "supported", "refuted", "needs-verification"],
  insight: ["open", "superseded", "retracted"],
};

export const ARENA_RANKING: Record<
  Arena,
  {
    direction: "asc" | "desc";
    metric: string;
    unitScore: boolean;
    usesRungs: boolean;
    stepMinAbsDelta: number;
    stepMinRelImprovement: number;
  }
> = {
  posterior: {
    direction: "desc",
    metric: "S(b, Standard) weighted avg",
    unitScore: true,
    usesRungs: true,
    stepMinAbsDelta: 0.02,
    stepMinRelImprovement: 0,
  },
  evidence: {
    direction: "desc",
    metric: "S(b, Standard <=0.2 nats) weighted avg",
    unitScore: true,
    usesRungs: true,
    stepMinAbsDelta: 0.02,
    stepMinRelImprovement: 0,
  },
  amortized: {
    direction: "asc",
    metric: "Energy Score (lower is better)",
    unitScore: false,
    usesRungs: false,
    stepMinAbsDelta: 0,
    stepMinRelImprovement: 0.05,
  },
  sbi: {
    direction: "asc",
    metric: "Energy Score (lower is better)",
    unitScore: false,
    usesRungs: false,
    stepMinAbsDelta: 0,
    stepMinRelImprovement: 0.05,
  },
  audit: {
    direction: "desc",
    metric: "Sensitivity (TPR Overall)",
    unitScore: true,
    usesRungs: false,
    stepMinAbsDelta: 0.02,
    stepMinRelImprovement: 0,
  },
  optimum: {
    direction: "desc",
    metric: "S(b, Standard <=1e-3 gap) weighted avg",
    unitScore: true,
    usesRungs: true,
    stepMinAbsDelta: 0.02,
    stepMinRelImprovement: 0,
  },
  pde: {
    direction: "desc",
    metric: "S(b, Standard <=2e-2 rel L2) weighted avg",
    unitScore: true,
    usesRungs: true,
    stepMinAbsDelta: 0.02,
    stepMinRelImprovement: 0,
  },
};

export function isCompatibleContract(
  arena: string,
  outputContract: string,
  workload: string,
  accessContract?: string
): boolean {
  if (arena === "posterior") {
    return (outputContract === "distribution" || outputContract === "queries") && workload === "single";
  }
  if (arena === "evidence") {
    return outputContract === "evidence" && workload === "single";
  }
  if (arena === "amortized") {
    return (
      outputContract === "distribution" &&
      workload.startsWith("repeated(") &&
      (accessContract === undefined || accessContract !== "simulator")
    );
  }
  if (arena === "sbi") {
    return (
      outputContract === "distribution" &&
      workload.startsWith("repeated(") &&
      (accessContract === undefined || accessContract === "simulator")
    );
  }
  if (arena === "audit") {
    return outputContract === "audit" && workload === "single";
  }
  if (arena === "optimum") {
    return outputContract === "optimum" && workload === "single";
  }
  if (arena === "pde") {
    return outputContract === "pde_solution" && workload === "single";
  }
  return false;
}

export const WORKLOAD_RE = /^(?:single|repeated\([1-9]\d{0,6}\))$/;
export const ID_RE = /^(?=.*[A-Za-z0-9])[A-Za-z0-9_.:/-]{1,200}$/;
export const SIMPLE_ID_RE = /^(?=.*[A-Za-z0-9])[A-Za-z0-9_.:-]{1,200}$/;
export const ID_RULE = "letters, digits and _.:- only, at least one letter or digit, at most 200 characters";
export const HANDLE_RULE = "2-40 chars matching ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$";

export const RESERVED_HANDLES = new Set([
  "admin",
  "root",
  "root-admin",
  "local-dev",
  "maintainer",
  "maintainers",
  "system",
  "flywheel",
  "apin",
  "anonymous",
  "null",
  "undefined",
]);

export const VERIFIER_OWNED_FIELDS = [
  "primary_score",
  "s_exploratory",
  "s_standard",
  "s_precision",
  "score_se",
  "n_replicates",
  "wall_s_median",
  "evals_median",
  "t_train_s",
  "t_infer_s",
  "tpr_seen",
  "tpr_held_out",
  "fpr_ucb_95",
  "cert_violations",
  "metrics",
  "metrics_json",
  "eval_digest",
  "verified_by",
  "verified_at",
  "frontier_step",
] as const;

export const LIMITS = {
  registrationsPerIpPerDay: 5,
  registrationsPerDay: 200,
  provisionalHourlyWrites: 60,
  provisionalDailyWrites: 300,
  provisionalSubmissionsPerDay: 100,
  provisionalSubmissionsPerDayGlobal: 1000,
  invitedHourlyWrites: 60,
  promotedHourlyWrites: 120,

  registerBodyBytes: 2 * 1024,
  smallBodyBytes: 8 * 1024,
  noteBodyBytes: 32 * 1024,
  verifyResultBodyBytes: 32 * 1024,
  submissionBodyBytes: 384 * 1024,
  submissionMetaBytes: 48 * 1024,
  sourceBytes: 256 * 1024,
  metricsBytes: 16 * 1024,

  methodSummaryChars: 600,
  deltaSummaryChars: 280,
  hypothesisChars: 8000,
  shortFieldChars: 200,
  artifactRefChars: 500,
  noteTitleChars: 200,
  noteBodyChars: 16000,
  reasonChars: 1000,
  queryChars: 200,

  maxParents: 16,
  maxLineageDepth: 32,
  maxNoteLinks: 32,
  maxCodexRefs: 16,

  leaseMinutesDefault: 120,
  leaseMinutesMax: 480,

  leaderboardLimitDefault: 50,
  leaderboardLimitMax: 200,
  submissionsLimitDefault: 50,
  submissionsLimitMax: 200,
  progressionLimitDefault: 1000,
  progressionLimitMax: 1000,
  overviewTopPerView: 5,
  overviewViewsMax: 64,
  overviewClaims: 100,
  claimsList: 200,
  childrenLimit: 200,
  notesLimitDefault: 50,
  notesLimitMax: 100,
  submissionNotesLimit: 20,
  queueLimitDefault: 50,
  queueLimitMax: 100,
  searchLimitMax: 50,
  searchOffsetMax: 500,
  searchWindow: 2000,
  paretoWindow: 1000,
  yardstickWindow: 500,
  contributorsWindow: 500,
  countCap: 1000,
} as const;

export interface PriorityTrack {
  id: string;
  arena: Arena;
  hardware_profile: HardwareProfile;
  suite: string;
  title: string;
  bottleneck: string;
  target_score: number;
  direction: "asc" | "desc";
  repro_cmd: string;
  weight: number;
}

export const FEATURED_ROUND = {
  id: "round-1-frontier-posterior",
  title: "Break 0.50 on Frontier Posteriors",
  subtitle:
    "Single-core Bayesian samplers on multimodal, heavy-tailed Student-t (nu=1.5), and 10D Neal's funnel targets under fixed wall-time budgets.",
  arena: "posterior" as Arena,
  hardware_profile: "cpu-1" as HardwareProfile,
  suite: "frontier",
  target_score: 0.5,
  baseline_method: "nutpie_nuts",
  metric: "S(b, Standard) weighted avg",
  repro_cmd: "uv run python scripts/run_slice1_bench.py",
} as const;

export const PRIORITY_TRACKS: readonly PriorityTrack[] = [
  {
    id: "frontier-posterior-cpu1",
    arena: "posterior",
    hardware_profile: "cpu-1",
    suite: "frontier",
    title: "Frontier posteriors (multimodal, Student-t, 10D funnel)",
    bottleneck:
      "Current leader nonlinear_annealing sits at S(b, Standard)=0.389; local gradient samplers collapse on separated modes and narrow funnel necks.",
    target_score: 0.5,
    direction: "desc",
    repro_cmd: "uv run python scripts/run_slice1_bench.py",
    weight: 35,
  },
  {
    id: "gpu-t4-cold-posterior",
    arena: "posterior",
    hardware_profile: "gpu-T4",
    suite: "gpu",
    title: "First >0.0 verified score on cold-cache Colab T4",
    bottleneck:
      "All 4 baseline/contender JAX samplers currently score 0.0 under cold-cache import+JIT timing and FP64 diff parity on 64D GPU targets.",
    target_score: 0.25,
    direction: "desc",
    repro_cmd: "uv run python scripts/run_slice2_gpu.py --mode local-cpu",
    weight: 25,
  },
  {
    id: "nonconvex-certified-optimum",
    arena: "optimum",
    hardware_profile: "cpu-1",
    suite: "nonconvex_certified",
    title: "Beat multistart L-BFGS on non-convex & certified optimization",
    bottleneck:
      "multistart_lbfgs leads at 0.333 while tunneling (0.222) and certified branch-and-bound (0.111) trail on deceptive basins.",
    target_score: 0.5,
    direction: "desc",
    repro_cmd: "uv run apin optimum",
    weight: 20,
  },
  {
    id: "audit-heldout-diagnostics",
    arena: "audit",
    hardware_profile: "cpu-1",
    suite: "diagnostics",
    title: "Beat nuts_mmd_baseline on held-out posterior fault detection",
    bottleneck:
      "nuts_mmd_baseline leads at 0.625 TPR while fast auditors (bayes_afl 0.50, psis_hurwitz 0.458) miss held-out failure families.",
    target_score: 0.7,
    direction: "desc",
    repro_cmd: "uv run apin arenas --arena audit",
    weight: 10,
  },
  {
    id: "sbi-gpu-energy-score",
    arena: "sbi",
    hardware_profile: "gpu-T4",
    suite: "core",
    title: "Beat sbi_npe_nsf on simulator-only SBI (Energy Score)",
    bottleneck:
      "sbi_npe_nsf (0.728) and bayesflow2 (0.738) lead on sbibm tasks under fixed simulation budgets; new contenders must beat prior control (1.369) and 0.70.",
    target_score: 0.65,
    direction: "asc",
    repro_cmd: "uv run apin arenas --arena sbi",
    weight: 10,
  },
] as const;

export const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

export const PUBLIC_READ_CACHE_SECONDS = 30;
