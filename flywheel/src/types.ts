// Shared Flywheel v3 Worker types.

import type {
  AccessContract,
  Arena,
  FailureMode,
  HardwareProfile,
  OutputContract,
  ReliabilityState,
  SubmissionRole,
  SubmissionState,
  VerificationTier,
  VerifyBackend,
  VerifyKind,
} from "./config.ts";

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
  FLYWHEEL_IP_SALT?: string;
  FLYWHEEL_REGISTRATIONS_PER_IP_PER_DAY?: EnvNumber;
  FLYWHEEL_REGISTRATIONS_PER_DAY?: EnvNumber;
  FLYWHEEL_PROVISIONAL_HOURLY_WRITES?: EnvNumber;
  FLYWHEEL_PROVISIONAL_DAILY_WRITES?: EnvNumber;
  FLYWHEEL_PROVISIONAL_SUBMISSIONS_PER_DAY?: EnvNumber;
  FLYWHEEL_PROVISIONAL_SUBMISSIONS_PER_DAY_GLOBAL?: EnvNumber;
  /** Secret key for deterministic 10% HMAC canary injection on contributor verification claims. */
  CANARY_HMAC_KEY?: string;
  /** Test-only override: "1" forces canary roll, "0" disables canary roll. */
  CANARY_TEST_FORCE?: string;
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

export interface SubmissionRow {
  id: string;
  arena: Arena;
  output_contract: OutputContract;
  access_contract: AccessContract;
  workload: string;
  hardware_profile: HardwareProfile;
  suite: string;
  release_id: string;

  method: string;
  method_family: string;
  role: SubmissionRole;
  language: string | null;
  precision: string | null;
  timing_mode: string | null;
  training_provenance: string | null;
  certified: number | null;
  harlequin_id: string | null;
  codex_refs: string | null;

  method_summary: string;
  delta_summary: string | null;
  hypothesis: string | null;
  decision: string;

  author: string;
  author_tier: string;
  agent_model: string | null;
  model_id: string | null;
  agent_harness: string | null;
  run_id: string | null;

  source_sha: string | null;
  artifact_ref: string | null;
  code_sha: string | null;
  niche_scores_json: string | null;
  lean_theorem: string | null;
  lean_source_sha256: string | null;
  lean_verified: number;
  lean_verified_at: string | null;
  lean_verified_by: string | null;

  claimed_primary_score: number | null;
  claimed_wall_s: number | null;
  claimed_metrics_json: string | null;
  claimed_incumbent_id: string | null;
  claimed_incumbent_sha256: string | null;
  claimed_paired_log_ratio_median: number | null;
  claimed_paired_log_ratio_ci_lo: number | null;
  claimed_paired_log_ratio_ci_hi: number | null;
  claimed_bias_ess_per_1k_evals: number | null;

  primary_score: number | null;
  s_exploratory: number | null;
  s_standard: number | null;
  s_precision: number | null;
  score_se: number | null;
  n_replicates: number | null;
  wall_s_median: number | null;
  evals_median: number | null;
  t_train_s: number | null;
  t_infer_s: number | null;
  rhat?: number | null;
  ess_bulk?: number | null;
  ess_tail?: number | null;
  divergences?: number | null;
  diag_clean?: number | null;
  reliability?: ReliabilityState | null;
  compile_s?: number | null;
  warmup_s?: number | null;
  sample_s?: number | null;
  ebfmi?: number | null;
  metrics_json: string | null;
  eval_digest: string | null;
  incumbent_id: string | null;
  incumbent_sha256: string | null;
  paired_log_ratio_median: number | null;
  paired_log_ratio_ci_lo: number | null;
  paired_log_ratio_ci_hi: number | null;
  paired_vs_nutpie_median: number | null;
  paired_vs_nutpie_ci_lo: number | null;
  paired_vs_nutpie_ci_hi: number | null;
  bias_ess_per_1k_evals: number | null;
  verification_tier: VerificationTier;
  community_verified_at: string | null;
  failure_mode: FailureMode | null;

  state: SubmissionState;
  state_reason: string | null;
  state_reason_source: "verifier" | "author" | null;
  state_by: string | null;
  state_at: string | null;
  verified_by: string | null;
  verified_at: string | null;
  frontier_step: number;
  write_nonce?: string | null;

  created_at: string;
  updated_at: string;
}

export interface SubmissionRecord {
  id: string;
  arena: Arena;
  output_contract: OutputContract;
  access_contract: AccessContract;
  workload: string;
  hardware_profile: HardwareProfile;
  suite: string;
  release_id: string;

  method: string;
  method_family: string;
  role: SubmissionRole;
  language: string | null;
  precision: string | null;
  timing_mode: string | null;
  training_provenance: string | null;
  certified: boolean | null;
  harlequin_id: string | null;
  codex_refs: string[];

  method_summary: string;
  delta_summary: string | null;
  hypothesis: string | null;
  decision: string;

  author: string;
  author_tier: string;
  agent_model: string | null;
  model_id: string | null;
  agent_harness: string | null;
  run_id: string | null;

  has_source: boolean;
  source_sha: string | null;
  artifact_ref: string | null;
  code_sha: string | null;
  niche_scores: Record<string, number> | null;
  lean_theorem: string | null;
  lean_source_sha256: string | null;
  lean_verified: boolean;
  lean_verified_at: string | null;
  lean_verified_by: string | null;

  claimed_primary_score: number | null;
  claimed_wall_s: number | null;
  claimed_metrics: Record<string, unknown> | null;
  claimed_incumbent_id: string | null;
  claimed_incumbent_sha256: string | null;
  claimed_paired_log_ratio_median: number | null;
  claimed_paired_log_ratio_ci_lo: number | null;
  claimed_paired_log_ratio_ci_hi: number | null;
  claimed_bias_ess_per_1k_evals: number | null;

  primary_score: number | null;
  s_exploratory: number | null;
  s_standard: number | null;
  s_precision: number | null;
  score_se: number | null;
  n_replicates: number | null;
  wall_s_median: number | null;
  evals_median: number | null;
  t_train_s: number | null;
  t_infer_s: number | null;
  rhat: number | null;
  ess_bulk: number | null;
  ess_tail: number | null;
  divergences: number | null;
  diag_clean: number | null;
  reliability: ReliabilityState | null;
  official_record_eligible: boolean;
  compile_s: number | null;
  warmup_s: number | null;
  sample_s: number | null;
  ebfmi: number | null;
  ebfmi_warning: boolean;
  metrics: Record<string, unknown> | null;
  eval_digest: string | null;
  incumbent_id: string | null;
  incumbent_sha256: string | null;
  paired_log_ratio_median: number | null;
  paired_log_ratio_ci_lo: number | null;
  paired_log_ratio_ci_hi: number | null;
  paired_vs_nutpie_median: number | null;
  paired_vs_nutpie_ci_lo: number | null;
  paired_vs_nutpie_ci_hi: number | null;
  bias_ess_per_1k_evals: number | null;
  verification_tier: VerificationTier;
  community_verified_at: string | null;
  failure_mode: FailureMode | null;

  state: SubmissionState;
  provenance: "verified" | "claimed";
  state_reason: string | null;
  state_reason_source: "verifier" | "author" | null;
  state_by: string | null;
  state_at: string | null;
  verified_by: string | null;
  verified_at: string | null;
  frontier_step: boolean;

  created_at: string;
  updated_at: string;
  rank?: number;
}

export interface LineageEntry {
  id: string;
  depth: number;
  relation: string;
  method: string;
  method_family: string;
  arena: Arena;
  hardware_profile: HardwareProfile;
  suite: string;
  state: SubmissionState;
  primary_score: number | null;
  claimed_primary_score: number | null;
  delta_summary: string | null;
  method_summary: string;
  author: string;
  created_at: string;
}

export interface ClaimRow {
  id: string;
  task_id: string;
  arena: string;
  hardware_profile: string | null;
  suite: string | null;
  agent: string;
  summary: string | null;
  status: string;
  expires_at: string;
  created_at: string;
}

export interface NoteRow {
  id: string;
  kind: string;
  arena: string | null;
  hardware_profile: string | null;
  suite: string | null;
  title: string;
  body: string | null;
  state: string;
  state_reason: string | null;
  state_by: string | null;
  author: string;
  submission_ids: string | null;
  created_at: string;
  updated_at: string;
}

export interface QueueRow {
  submission_id: string;
  arena: string;
  hardware_profile: string;
  suite: string;
  status: string;
  reason: string | null;
  lease_token_hash: string | null;
  leased_by: string | null;
  lease_expires_at: string | null;
  lease_source_sha: string | null;
  lease_artifact_ref: string | null;
  attempts: number;
  result: string | null;
  result_json: string | null;
  verifier: string | null;
  created_at: string;
  updated_at: string;
}

export interface VerifyLeaseRow {
  lease_token_hash: string;
  submission_id: string;
  leased_by: string;
  verifier_role: "contributor" | "admin";
  kind: VerifyKind;
  backend: VerifyBackend;
  lease_mode: "legacy" | "community" | "crown" | "canary";
  canary_target_id: string | null;
  expected_passed: number | null;
  expected_median: number | null;
  expected_tol: number | null;
  lease_arena: string;
  lease_hardware_profile: string;
  lease_suite: string;
  lease_source_sha: string | null;
  lease_artifact_ref: string | null;
  leased_at: string;
  expires_at: string;
  status: "active" | "completed" | "expired" | "revoked";
}

export interface VerificationAttemptRow {
  id: string;
  submission_id: string;
  verifier: string;
  verifier_role: "contributor" | "admin";
  kind: VerifyKind;
  backend: VerifyBackend;
  incumbent_id: string | null;
  incumbent_sha256: string | null;
  paired_log_ratio_median: number | null;
  paired_log_ratio_ci_lo: number | null;
  paired_log_ratio_ci_hi: number | null;
  paired_vs_nutpie_median: number | null;
  paired_vs_nutpie_ci_lo: number | null;
  paired_vs_nutpie_ci_hi: number | null;
  bias_ess_per_1k_evals: number | null;
  primary_score: number | null;
  passed: number;
  draws_sha256: string | null;
  eval_digest: string | null;
  flagged: number;
  created_at: string;
}

export interface AttemptRow {
  id: string;
  agent_id: string;
  author: string;
  model_id: string | null;
  arena: string | null;
  niche: string | null;
  outcome: string;
  strategy: string;
  breaks_at: string | null;
  salvage: string | null;
  submission_id: string | null;
  suite: string | null;
  parent_id?: string | null;
  pod_id?: string | null;
  created_at: string;
  updated_at: string;
}

export interface ViewStatRow {
  arena: Arena;
  hardware_profile: HardwareProfile;
  suite: string;
  total_submissions: number;
  verified_submissions: number;
  claimed_submissions: number;
  frontier_steps: number;
  latest_at: string | null;
}

export interface ModelBenchCampaignRow {
  id: string;
  protocol_id: string;
  release_id: string;
  manifest_digest: string;
  model: string;
  harness: string;
  harness_version: string | null;
  codex_mode: "off" | "on";
  arena: Arena;
  hardware_profile: HardwareProfile;
  suite: string;
  wall_s_cap: number;
  wall_s_used: number;
  tokens_total: number;
  cost_usd: number | null;
  iterations: number;
  budget_tier: string | null;
  continuation_turns: number;
  stopped_reason: "self_declared" | "wall_cap" | "token_cap" | "eval_cap" | "error";
  infra_status: "ok" | "infra_error";
  artifact_sha256: string | null;
  image_digest: string | null;
  created_at: string;
}

export interface ModelBenchEvalRow {
  id: string;
  campaign_id: string;
  checkpoint_label: string;
  split: "public" | "heldout";
  native_metric_name: string;
  native_metric_value: number | null;
  metric_direction: "higher_is_better" | "lower_is_better";
  eligibility: "eligible" | "disqualified" | "infra_miss";
  normalized_utility: number | null;
  auarc: number | null;
  failure_mode: string | null;
  seed_panel_digest: string | null;
  per_case_json: string | null;
  eval_digest: string;
  created_at: string;
}

export type Args = Record<string, unknown>;

export interface Outcome {
  status: number;
  body: Record<string, unknown>;
  headers?: Record<string, string>;
}

export interface OpContext {
  env: Env;
  request: Request;
  principal: AuthPrincipal | null;
}

export type Op = (ctx: OpContext, args: Args) => Promise<Outcome>;
