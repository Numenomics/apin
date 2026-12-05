// Flywheel configuration, limits, release-gate constants and validation rules.

/**
 * Abuse and size limits. Counts can be overridden per deployment with the
 * `FLYWHEEL_*` variables in `Env` (wrangler `[vars]` or `wrangler secret put`).
 */
export const LIMITS = {
  registrationsPerIpPerDay: 5,
  registrationsPerDay: 200,
  provisionalHourlyWrites: 60,
  provisionalDailyWrites: 300,
  invitedHourlyWrites: 60,
  promotedHourlyWrites: 120,
  registerBodyBytes: 2 * 1024,
  smallBodyBytes: 8 * 1024,
  noteBodyBytes: 32 * 1024,
  verifyResultBodyBytes: 32 * 1024,
  /** The compact metrics a verify result may store (the full per-functional report stays outside). */
  verifyMetricsBytes: 8 * 1024,
  nodeBodyBytes: 384 * 1024,
  nodeMetaBytes: 32 * 1024,
  sourceBytes: 256 * 1024,
  titleChars: 500,
  hypothesisChars: 8000,
  shortFieldChars: 200,
  noteTitleChars: 200,
  noteBodyChars: 16000,
  reasonChars: 1000,
  maxParents: 16,
  maxNoteLinks: 32,
  leaseMinutesDefault: 120,
  leaseMinutesMax: 480,
  searchLimitMax: 50,
  notesLimitMax: 100,
  queueLimitMax: 100,
  queryChars: 200,
  // Bounded reads (see "Bounded reads" below).
  nodesLimitDefault: 50,
  nodesLimitMax: 200,
  runsLimitDefault: 24,
  runsLimitMax: 60,
  runNodes: 150,
  dagNodes: 300,
  alignmentPoints: 300,
  overviewLanes: 32,
  overviewModels: 100,
  overviewClaims: 100,
  claimsList: 200,
  nodeChildren: 200,
  nodeNotes: 20,
  // D1 rows read per request (the free plan's daily read quota).
  countCap: 1000,
  searchWindow: 2000,
  searchOffsetMax: 500,
  provisionalTrialsPerDay: 100,
  provisionalTrialsPerDayGlobal: 1000,
  chartPoints: 1000,
  chartTitleChars: 140,
  yardstickChars: 120,
  // v3 arena limits
  v3RunBodyBytes: 32 * 1024,
  v3MetricsBytes: 16 * 1024,
  v3LeaderboardLimitDefault: 50,
  v3LeaderboardLimitMax: 200,
  v3OverviewTopPerView: 5,
} as const;

export const V3_RELEASE_ID = "v3-arena-v1";
export const V3_ARENAS = ["posterior", "evidence", "repeated", "audit", "optimum", "pde"] as const;
export const V3_OUTPUT_CONTRACTS = ["distribution", "queries", "evidence", "audit", "optimum", "pde_solution"] as const;
export const V3_ACCESS_CONTRACTS = ["blackbox", "whitebox", "simulator", "multifidelity"] as const;
export const V3_HARDWARE_PROFILES = ["cpu-1", "cpu-N", "gpu-T4"] as const;
export const V3_PROVENANCE = ["claimed", "verified"] as const;
export const V3_WORKLOAD_RE = /^(?:single|repeated\([1-9]\d{0,6}\))$/;

/**
 * A trial moves the frontier when its verified_speedup is at least this many times the bar: 1.0
 * (Stan NUTS) for a lane's first step, then the latest step's verified_speedup. A difference under
 * 20% is noise. Not exported: workerd refuses a module that exports a bare number.
 */
export const STEP_MARGIN = 1.20;
/**
 * The factor every comparison uses: STEP_MARGIN less a rounding allowance, so 3.264 over 2.72
 * counts (2.72 * 1.2 is 3.2640000000000002 in floats). It is written as this literal here, in
 * the BACKFILL block of migration 0007 and in the tests' reference walk, and always multiplied
 * with the bar once, so that all of them draw the line at the same number.
 */
export const STEP_FACTOR = 1.199999999999;
/** The bar of a lane's first step: Stan NUTS, the v2 baseline every verified_speedup is relative to. */
export const STEP_BASE = 1.0;

/**
 * The v2 release: the real-posterior gate a frontier step must have passed, the lanes and the
 * release-owned yardstick. `id`, `requiredModels` (`required` is its length), `algoLanes` and
 * `yardstick` must equal autoresearch/real_gate.json, and the latest release migration (0008 for
 * v2-real-sbc-v2; 0007 for v2-real-sbc-v1) inlines them in idx_nodes_eligible, its triggers and
 * its BACKFILL block. A trial is a step only when an
 * independent verifier (or a maintainer) posted a verdict under this id on which every required
 * model passed (real_gate = id, real_stan_total = real_stan_passed = required, and
 * real_models_passed is exactly `requiredModels`), fresh-data SBC passed and, on C2, the
 * invariance gate passed. To bump the release, change it here, in real_gate.json and in a new
 * migration together (see 0007's header; 0008 is the worked example). `maxModels` bounds the real_stan_* counts.
 *   * algoLanes: the posterior-frontier lanes. Each has the active yardstick `yardstick`, set by
 *     the release, so its very first source-bearing trial can be leased by a verifier.
 *   * allLanes: the lanes that take new trials from contributors. S (engine and rewind) is never
 *     on the posterior frontier.
 *   * retiredLanes: the v1 lanes. Their trials stay as history; they never step and are never leased.
 */
export const REAL_GATE = {
  id: "v2-real-sbc-v3",
  required: 5,
  requiredModels: ["blr", "eight_schools_noncentered", "gp_regr", "garch11", "low_dim_gauss_mix"],
  maxModels: 20,
  algoLanes: ["O", "C1", "C2", "C3"],
  allLanes: ["O", "C1", "C2", "C3", "S"],
  retiredLanes: ["A0", "A1", "A2", "A3", "A4", "S2", "S3"],
  yardstick: "v2-real-sbc-v3",
  invarianceLanes: ["C2"],
} as const;
export const REAL_GATE_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;


export const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

export const KEPT_DECISIONS = new Set(["keep", "keep_baseline", "keep_simpler"]);
export const VALID_CLAIM_PATCH_STATUSES = new Set(["done", "abandoned"]);
export const VALID_ROLES = new Set(["contributor", "admin", "provisional"]);
export const NODE_STATES = new Set([
  "unverified",
  "needs-replication",
  "replicated",
  "verified",
  "disputed",
  "retracted",
]);
/** States a contributor may set on someone else's trial (with a reason). */
export const FLAG_STATES = new Set(["needs-replication", "disputed"]);
/** States only a maintainer may move a trial out of. */
export const LOCKED_STATES = new Set(["verified", "retracted"]);
/** Trials in these states never define a lane's frontier. */
export const FRONTIER_EXCLUDED_STATES = ["retracted", "disputed"];
/** Node states a verification result may overwrite. */
export const RESULT_WRITABLE_STATES = ["unverified", "needs-replication", "replicated", "disputed"];
/** The states a verification result sets: a review of the trial's source in its lane. */
export const REVIEW_RESULT_STATES = ["replicated", "disputed"];
export const PARENT_RELATIONS = new Set(["incumbent", "combines", "fork"]);
export const NOTE_STATES: Record<string, string[]> = {
  hypothesis: ["open", "supported", "refuted", "needs-replication"],
  insight: ["open", "superseded", "retracted"],
};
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
export const HANDLE_RULE = "2-40 chars matching ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$";
/** Identifiers reach shells and file paths on clients: letters, digits and `_.:-` only. */
export const ID_RE = /^(?=.*[A-Za-z0-9])[A-Za-z0-9_.:-]{1,200}$/;
export const LANE_RE = /^[A-Za-z0-9]{1,8}$/;
export const ID_RULE = "letters, digits and _.:- only, at least one letter or digit, at most 200 characters";
export const LANE_RULE = "letters and digits only, at most 8 characters";


export const PUBLIC_READ_CACHE_SECONDS = 30;

