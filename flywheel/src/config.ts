// apin Flywheel v3 configuration, limits, contracts, and ranking metadata.

export const V3_RELEASE_ID = "v3-arena-v1";

export const ARENAS = ["posterior", "sbi", "amortized"] as const;
export type Arena = (typeof ARENAS)[number];

export const OUTPUT_CONTRACTS = [
  "distribution",
  "queries",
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

/** Canonical Bayesian geometry niches for the MAP-Elites stepping-stone board. */
export const GEOMETRY_NICHES = [
  "funnel",
  "multimodal",
  "heavy_tail",
  "stiff_high_d",
  "glmm_non_gaussian",
  "gpu_cold_lockstep",
] as const;
export type GeometryNiche = (typeof GEOMETRY_NICHES)[number];

/** Outcomes for the shared Attempt & Useful-Failure ("Graveyard") Ledger. */
export const ATTEMPT_OUTCOMES = [
  "working",
  "dead_end",
  "stepping_stone",
  "submitted",
  "abandoned",
] as const;
export type AttemptOutcome = (typeof ATTEMPT_OUTCOMES)[number];

export const VERIFICATION_TIERS = ["claimed", "community", "official"] as const;
export type VerificationTier = (typeof VERIFICATION_TIERS)[number];

export const RELIABILITY_STATES = ["ok", "abstain", "flagged", "silent_fail"] as const;
export type ReliabilityState = (typeof RELIABILITY_STATES)[number];
export const INELIGIBLE_RELIABILITIES = new Set<string>(["silent_fail", "flagged"]);
export const EBFMI_WARNING_THRESHOLD = 0.3;

export const VERIFY_BACKENDS = ["local", "colab-remote", "donate"] as const;
export type VerifyBackend = (typeof VERIFY_BACKENDS)[number];

export const VERIFY_KINDS = ["challenger", "canary", "crown"] as const;
export type VerifyKind = (typeof VERIFY_KINDS)[number];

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
  "fp64_diff_failed",
  "below_prior_control",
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
    stepMinAbsDelta: number;
    stepMinRelImprovement: number;
  }
> = {
  posterior: {
    direction: "desc",
    metric: "open_score",
    stepMinAbsDelta: 0.05,
    stepMinRelImprovement: 0,
  },
  amortized: {
    direction: "asc",
    metric: "Energy Score",
    stepMinAbsDelta: 0,
    stepMinRelImprovement: 0.05,
  },
  sbi: {
    direction: "asc",
    metric: "Energy Score",
    stepMinAbsDelta: 0,
    stepMinRelImprovement: 0.05,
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
  "rhat",
  "ess_bulk",
  "ess_tail",
  "divergences",
  "diag_clean",
  "reliability",
  "compile_s",
  "warmup_s",
  "sample_s",
  "ebfmi",
  "metrics",
  "metrics_json",
  "eval_digest",
  "incumbent_id",
  "incumbent_sha256",
  "paired_log_ratio_median",
  "paired_log_ratio_ci_lo",
  "paired_log_ratio_ci_hi",
  "paired_vs_nutpie_median",
  "paired_vs_nutpie_ci_lo",
  "paired_vs_nutpie_ci_hi",
  "bias_ess_per_1k_evals",
  "verification_tier",
  "community_verified_at",
  "lean_verified",
  "lean_verified_at",
  "lean_verified_by",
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
  countCap: 1000,

  attemptsLimitDefault: 50,
  attemptsLimitMax: 200,
  elitesWindow: 1000,
  attemptStrategyChars: 1000,
  attemptBreaksAtChars: 2000,
  attemptSalvageChars: 2000,
  leanTheoremChars: 500,
  modelIdChars: 200,
  agentHarnessChars: 200,
  nicheChars: 200,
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

export interface FrontierBoard {
  suite: string;
  case_id: string;
  label: string;
  glyph: string;
  is_generalist?: boolean;
}

// Generated from apin_eval.panels by scripts/export_v3_site_data.py.
export const FRONTIER_BOARDS: readonly FrontierBoard[] = [
  { suite: "frontier_bimodal_2d", case_id: "exact_bimodal_2d", label: "Bimodal mixture, 2D", glyph: "bimodal" },
  { suite: "frontier_multimodal_4d", case_id: "exact_multimodal_4d", label: "Asymmetric 3-mode mixture, 4D", glyph: "multimodal" },
  { suite: "frontier_student_t_4d", case_id: "exact_student_t_4d", label: "Student-t (ν=1.5), 4D", glyph: "student_t" },
  { suite: "frontier_funnel_10d", case_id: "exact_funnel_10d", label: "Neal's funnel, 10D", glyph: "funnel" },
  { suite: "frontier_student_t_mix_10d", case_id: "student_t_mix_10d", label: "Student-t mixture, 10D", glyph: "student_t_mix" },
  { suite: "frontier_ill_cond_100d", case_id: "ill_cond_gaussian_100d", label: "Ill-conditioned Gaussian, 100D", glyph: "ill_cond" },
  { suite: "frontier_few_group_6d", case_id: "friends_few_group_j4", label: "Few-group multilevel normal, 6D", glyph: "hierarchical" },
  { suite: "frontier_ordinal_17d", case_id: "friends_ordinal_j5_k4", label: "Crossed multilevel ordinal GLMM, 17D", glyph: "ordinal" },
  { suite: "frontier_hmetad_22d", case_id: "friends_hmetad_sdt", label: "Hierarchical signal-detection (meta-d'), 22D", glyph: "sdt" },
  { suite: "frontier_gp_funnel_27d", case_id: "friends_gp_lengthscale_funnel", label: "GP regression with lengthscale funnel, 27D", glyph: "gp" },
  { suite: "frontier_bnn_moons_28d", case_id: "friends_bnn_xor_moons", label: "2-layer Bayesian neural network, 28D", glyph: "bnn" },
  { suite: "frontier_bnn_breast_cancer", case_id: "friends_breast_cancer_bnn", label: "Breast cancer BNN, 259D", glyph: "bnn" },
  { suite: "frontier_bnn_digits", case_id: "friends_digits_bnn", label: "Digits BNN, 612D", glyph: "bnn" },
  { suite: "frontier_pdb_eight_schools_centered", case_id: "pdb_eight_schools_centered", label: "Eight schools (centered), 10D", glyph: "funnel" },
  { suite: "frontier_pdb_eight_schools_noncentered", case_id: "pdb_eight_schools_noncentered", label: "Eight schools (noncentered), 10D", glyph: "hierarchical" },
  { suite: "frontier_pdb_gp_regr", case_id: "pdb_gp_regr", label: "GP regression, 3D", glyph: "gp" },
  { suite: "frontier_pdb_garch11", case_id: "pdb_garch11", label: "GARCH(1,1) volatility, 4D", glyph: "student_t" },
  { suite: "frontier_pdb_low_dim_gauss_mix", case_id: "pdb_low_dim_gauss_mix", label: "Ordered Gaussian mixture, 5D", glyph: "bimodal" },
  { suite: "frontier_pdb_blr", case_id: "pdb_blr", label: "Bayesian linear regression, 6D", glyph: "ill_cond" },
  { suite: "frontier", case_id: "all_public", label: "General Posterior Approximation", glyph: "generalist", is_generalist: true },
] as const;

export const V08_HEADLINE_SUITES = new Set(["frontier_v08", "frontier_v08_fast"]);
export const OPEN_ENDED_SUITES = new Set<string>([
  ...FRONTIER_BOARDS.map((b) => b.suite),
  ...V08_HEADLINE_SUITES,
]);

export const CHALLENGE_SUITES: Record<Arena, ReadonlySet<string>> = {
  posterior: OPEN_ENDED_SUITES,
  sbi: new Set(["sbi_lighthouse"]),
  amortized: new Set(["pfn_ppd", "pfn_ppd_blind"]),
};
export const SPLIT_STUDIES = new Set([
  "frontier_dev", "frontier_val", "frontier_holdout", "frontier_applied",
  "frontier_posteriordb", "frontier_posteriordb_holdout",
  "frontier_v08_dev", "frontier_v08_applied", "frontier_v08_applied_v06",
  "frontier_v08_bnn", "frontier_v08_posteriordb", "frontier_v08_posteriordb_holdout",
  "frontier_v08_orthogonal",
]);

export function isChallengeSuite(arena: Arena, suite: string): boolean {
  return CHALLENGE_SUITES[arena].has(suite);
}

/**
 * Canonical allowed hardware profiles for a `(arena, suite)` pair.
 * Enforces strict lane separation so callers cannot submit e.g. `cpu-1 / frontier_v08`
 * or `gpu-T4 / frontier_v08_fast`.
 */
export function allowedHardwareProfilesForSuite(arena: Arena, suite: string): readonly HardwareProfile[] {
  if (arena !== "posterior") return HARDWARE_PROFILES;
  if (suite === "frontier_v08_fast") return ["cpu-1"];
  if (suite === "frontier_v08" || suite.startsWith("frontier_v08_")) return ["cpu-N"];
  if (
    suite === "frontier" ||
    suite === "frontier_dev" ||
    suite === "frontier_val" ||
    suite === "frontier_holdout"
  ) {
    return ["cpu-1", "cpu-N", "gpu-T4"];
  }
  return ["cpu-1", "cpu-N"];
}

export function isCompatibleHardwareSuite(arena: Arena, hardwareProfile: string, suite: string): boolean {
  return (allowedHardwareProfilesForSuite(arena, suite) as readonly string[]).includes(hardwareProfile);
}

export function isOpenEndedView(arena: string, suite: string): boolean {
  return arena === "posterior" && OPEN_ENDED_SUITES.has(suite);
}

/**
 * Legacy `posterior / cpu-N / frontier` (v0.7.2 27-target multicore) and all split-study
 * boards are read-only archives for historical Paper 18/23 provenance. Active multicore
 * challenges run on `posterior / cpu-N / frontier_v08`, while `cpu-1` boards stay on `v0.7.2`
 * (or the tractable 1-core `frontier_v08_fast` board).
 */
export function isArchivedView(arena: string, hardwareProfile: string, suite: string | null | undefined): boolean {
  if (isArchivedSuite(suite)) return true;
  return arena === "posterior" && hardwareProfile === "cpu-N" && suite === "frontier";
}

export const OPEN_ENDED_STEP_MIN_ABS_DELTA = ARENA_RANKING.posterior.stepMinAbsDelta;
export const OPEN_ENDED_FAILURE_FLOOR = -8.0;

export const FEATURED_ROUND = {
  id: "round-1-frontier-posterior",
  title: "General Posterior Approximation",
  subtitle:
    "Single-core Bayesian samplers on 19 public posteriors and 8 sealed holdout posteriors.",
  arena: "posterior" as Arena,
  hardware_profile: "cpu-1" as HardwareProfile,
  suite: "frontier",
  target_score: 0.5,
  baseline_method: "nutpie",
  metric: "Open Score",
  repro_cmd: "uv run apin bench examples/starter_sampler.py --board frontier",
  evaluation_suite: "https://eval.numenomics.com/",
  open_ended: true,
  boards: FRONTIER_BOARDS,
} as const;

export const PRIORITY_TRACKS: readonly PriorityTrack[] = [
  {
    id: "frontier-posterior-cpu1",
    arena: "posterior",
    hardware_profile: "cpu-1",
    suite: "frontier",
    title: "General Posterior Approximation",
    bottleneck:
      "Maximize open_score across 19 public and 8 sealed holdout posteriors with a single sampler.",
    target_score: 0.5,
    direction: "desc",
    repro_cmd: "uv run apin bench examples/starter_sampler.py --board frontier",
    weight: 40,
  },
  {
    id: "frontier-funnel-10d-cpu1",
    arena: "posterior",
    hardware_profile: "cpu-1",
    suite: "frontier_funnel_10d",
    title: "10D Neal's Funnel (cpu-1)",
    bottleneck:
      "Extreme curvature variation between funnel neck and mouth stalls fixed-mass-matrix HMC and local proposals.",
    target_score: 0.5,
    direction: "desc",
    repro_cmd: "uv run apin bench examples/starter_sampler.py --board frontier_funnel_10d",
    weight: 25,
  },
  {
    id: "frontier-student-t-mix-10d-cpu1",
    arena: "posterior",
    hardware_profile: "cpu-1",
    suite: "frontier_student_t_mix_10d",
    title: "10D Student-t Mixture (cpu-1)",
    bottleneck:
      "Separated heavy-tailed modes require both global mode-hopping and tail-preserving local exploration.",
    target_score: 0.5,
    direction: "desc",
    repro_cmd: "uv run apin bench examples/starter_sampler.py --board frontier_student_t_mix_10d",
    weight: 20,
  },
  {
    id: "frontier-ill-cond-100d-cpu1",
    arena: "posterior",
    hardware_profile: "cpu-1",
    suite: "frontier_ill_cond_100d",
    title: "100D Ill-Conditioned Gaussian (cpu-1)",
    bottleneck:
      "High condition number in 100D demands accurate preconditioning within strict evaluation budgets.",
    target_score: 0.5,
    direction: "desc",
    repro_cmd: "uv run apin bench examples/starter_sampler.py --board frontier_ill_cond_100d",
    weight: 15,
  },
] as const;

export const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

export function isArchivedSuite(suite: string | null | undefined): boolean {
  return typeof suite === "string" && SPLIT_STUDIES.has(suite);
}

export const PUBLIC_READ_CACHE_SECONDS = 30;
