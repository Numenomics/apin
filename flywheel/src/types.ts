// Shared Flywheel Worker types.

export interface D1Result<T = Record<string, unknown>> {
  results: T[];
  success: boolean;
  meta?: Record<string, unknown>;
}

export interface D1PreparedStatement {
  bind(...values: unknown[]): D1PreparedStatement;
  first<T = Record<string, unknown>>(colName?: string): Promise<T | null>;
  all<T = Record<string, unknown>>(): Promise<D1Result<T>>;
  run(): Promise<D1Result>;
}

export interface D1DatabaseLike {
  prepare(query: string): D1PreparedStatement;
  batch?<T = Record<string, unknown>>(statements: D1PreparedStatement[]): Promise<D1Result<T>[]>;
}

export interface AssetsBindingLike {
  fetch(request: Request): Promise<Response>;
}

export interface ExecutionContextLike {
  waitUntil(promise: Promise<unknown>): void;
}

export interface CacheLike {
  match(request: Request | string): Promise<Response | undefined>;
  put(request: Request | string, response: Response): Promise<void>;
}

export type EnvNumber = string | number | undefined;

export interface Env {
  DB: D1DatabaseLike;
  ASSETS?: AssetsBindingLike;
  FLYWHEEL_API_KEY?: string;
  FLYWHEEL_INVITE_CODE?: string;
  /** Local development only: "1" makes token-less requests maintainer when FLYWHEEL_API_KEY is unset. */
  FLYWHEEL_DEV_OPEN_ADMIN?: string;
  CACHE?: CacheLike;
  /** Salt for hashing client IPs in the registration cap. Optional. */
  FLYWHEEL_IP_SALT?: string;
  FLYWHEEL_REGISTRATIONS_PER_IP_PER_DAY?: EnvNumber;
  /** Set to 0 to close open registration (invite-code registration is capped by it too). */
  FLYWHEEL_REGISTRATIONS_PER_DAY?: EnvNumber;
  FLYWHEEL_PROVISIONAL_HOURLY_WRITES?: EnvNumber;
  FLYWHEEL_PROVISIONAL_DAILY_WRITES?: EnvNumber;
  /** New trials one provisional token may create per UTC day. */
  FLYWHEEL_PROVISIONAL_TRIALS_PER_DAY?: EnvNumber;
  /** New trials all provisional tokens together may create per UTC day (bounds /api/dag growth). */
  FLYWHEEL_PROVISIONAL_TRIALS_PER_DAY_GLOBAL?: EnvNumber;
}

export type Role = "admin" | "contributor" | "provisional";

export interface ApiKeyRow {
  id: string;
  key_hash: string;
  handle: string;
  role: string;
  hourly_limit: number;
  revoked_at: string | null;
  created_at: string;
  agent?: string | null;
  model?: string | null;
}

export interface AuthPrincipal {
  role: Role;
  keyId: string;
  handle: string;
  hourlyLimit: number;
}

export interface NodeRow {
  id: string;
  parent_id: string | null;
  lane: string;
  run_id: string;
  trial_id: string | null;
  agent_model: string | null;
  author: string | null;
  title: string | null;
  hypothesis: string | null;
  decision: string;
  soft_min_eff: number | null;
  ratio_vs_incumbent: number | null;
  short_horizon_eff: number | null;
  long_horizon_eff: number | null;
  real_stan_passed: number | null;
  real_stan_total: number | null;
  real_ess_per_cost: number | null;
  real_gate?: string | null;
  real_gate_by?: string | null;
  overhead_ratio: number | null;
  b2_max: number | null;
  dims: string | null;
  codex_refs: string | null;
  code_sha: string | null;
  metrics_json: string | null;
  verified: number;
  created_at: string;
  state?: string | null;
  state_reason?: string | null;
  state_by?: string | null;
  state_at?: string | null;
  source_sha?: string | null;
  author_tier?: string | null;
  updated_at?: string | null;
  claimed_speedup?: number | null;
  verified_speedup?: number | null;
  verified_ci_low?: number | null;
  eval_digest?: string | null;
  panel_version?: string | null;
  sbc_passed?: number | null;
  invariance_passed?: number | null;
  real_models_passed?: string | null;
  yardstick?: string | null;
  frontier_step?: number | null;
}

export interface NodeRecord {
  id: string;
  parent_id: string | null;
  lane: string;
  run_id: string;
  trial_id: string | null;
  agent_model: string | null;
  author: string | null;
  author_tier: string | null;
  title: string | null;
  hypothesis: string | null;
  decision: string;
  soft_min_eff: number | null;
  ratio_vs_incumbent: number | null;
  short_horizon_eff: number | null;
  long_horizon_eff: number | null;
  real_stan_passed: number | null;
  real_stan_total: number | null;
  real_ess_per_cost: number | null;
  /** The real-posterior gate id the real_stan_* result was measured under (REAL_GATE). */
  real_gate: string | null;
  /** The handle that posted the stored gate result: a verifier or a maintainer. */
  real_gate_by: string | null;
  overhead_ratio: number | null;
  b2_max: number | null;
  dims: number[] | null;
  codex_refs: string[];
  code_sha: string | null;
  metrics_json: string | null;
  metrics: Record<string, unknown> | null;
  verified: number;
  state: string;
  state_reason: string | null;
  state_by: string | null;
  state_at: string | null;
  has_source: boolean;
  /** The author's own speed-up over Stan NUTS: a scheduling hint for the verifier, never a score. */
  claimed_speedup: number | null;
  /**
   * The official score: efficiency over Stan NUTS (1.0) as an independent verifier (or a
   * maintainer) measured it. Null until a verdict is posted.
   */
  verified_speedup: number | null;
  /** Paired bootstrap 2.5th percentile of speed-up over Stan NUTS; > 1.0 required for a frontier step. */
  verified_ci_low: number | null;
  /** The verifier's v2 release fingerprint (harness/v2_fingerprint.py). */
  eval_digest: string | null;
  /** The verifier's panel (PanelSpec.panel_version). */
  panel_version: string | null;
  /** Fresh-data SBC verdict: 1 passed, 0 failed, null not run. */
  sbc_passed: number | null;
  /** Exact-draw invariance verdict (required on C2): 1 passed, 0 failed, null not run. */
  invariance_passed: number | null;
  /** The required models of the real-posterior gate that passed, as the verifier posted them. */
  real_models_passed: string[] | null;
  /**
   * "pending" while the trial waits for a verdict, "passed" when its stored verdict passed every
   * gate of the current release (reviewed, verified_speedup > 0, real models, SBC and, on C2,
   * invariance: sqlStepEligible), "failed" otherwise. A passed trial is a step only when it also
   * clears the step bar.
   */
  score_status: "pending" | "passed" | "failed";
  /** The grading setup's id. Null for an exploratory trial. */
  yardstick: string | null;
  /** Graded: yardstick is not null. Only standard trials are on the chart and can move a frontier. */
  standard: boolean;
  /** Moved its lane's frontier (see "Frontier steps"). */
  frontier_step: boolean;
  created_at: string;
  updated_at: string | null;
}

export interface ClaimRow {
  id: string;
  task_id: string;
  lane: string;
  agent: string;
  summary: string | null;
  status: string;
  expires_at: string;
  created_at: string;
}

export interface DagEdge {
  source: string;
  target: string;
  lane: string;
  decision: string;
  relation: string;
}

export interface AlignmentPoint {
  id: string;
  lane: string;
  run_id: string;
  trial_id: string | null;
  agent_model: string | null;
  title: string | null;
  decision: string;
  soft_min_eff: number;
  ratio_vs_incumbent: number | null;
  real_stan_passed: number;
  real_stan_total: number;
  real_stan_pass_rate: number;
  real_ess_per_cost: number | null;
  overhead_ratio: number | null;
  verified: number;
}

export interface NoteRow {
  id: string;
  kind: string;
  lane: string | null;
  title: string;
  body: string | null;
  state: string;
  state_reason: string | null;
  state_by: string | null;
  author: string;
  node_ids: string | null;
  created_at: string;
  updated_at: string;
}

export interface QueueRow {
  node_id: string;
  lane: string;
  status: string;
  reason: string | null;
  lease_token_hash: string | null;
  leased_by: string | null;
  lease_expires_at: string | null;
  attempts: number;
  result: string | null;
  result_json: string | null;
  verifier: string | null;
  created_at: string;
  updated_at: string;
}

export type Args = Record<string, unknown>;

export interface Outcome {
  status: number;
  body: Record<string, unknown>;
}

export interface OpContext {
  env: Env;
  request: Request;
  principal: AuthPrincipal | null;
}

export type Op = (ctx: OpContext, args: Args) => Promise<Outcome>;

