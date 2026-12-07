// Shared Flywheel v3 Worker types.

import type {
  AccessContract,
  Arena,
  FailureMode,
  HardwareProfile,
  OutputContract,
  SubmissionRole,
  SubmissionState,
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
  run_id: string | null;

  source_sha: string | null;
  artifact_ref: string | null;
  code_sha: string | null;

  claimed_primary_score: number | null;
  claimed_wall_s: number | null;
  claimed_metrics_json: string | null;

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
  tpr_seen: number | null;
  tpr_held_out: number | null;
  fpr_ucb_95: number | null;
  cert_violations: number | null;
  metrics_json: string | null;
  eval_digest: string | null;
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
  run_id: string | null;

  has_source: boolean;
  source_sha: string | null;
  artifact_ref: string | null;
  code_sha: string | null;

  claimed_primary_score: number | null;
  claimed_wall_s: number | null;
  claimed_metrics: Record<string, unknown> | null;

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
  tpr_seen: number | null;
  tpr_held_out: number | null;
  fpr_ucb_95: number | null;
  cert_violations: number | null;
  metrics: Record<string, unknown> | null;
  eval_digest: string | null;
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
}

export interface OpContext {
  env: Env;
  request: Request;
  principal: AuthPrincipal | null;
}

export type Op = (ctx: OpContext, args: Args) => Promise<Outcome>;
