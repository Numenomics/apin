//! Parent-owned oracle server, capability enforcement, budget metering, and worker launcher.

use std::collections::HashSet;
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::protocol::*;
use crate::target::{create_socketpair_inheritable, OracleTarget};

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub max_draws: usize,
    pub max_evaluations: u64,
    pub max_seconds: f64,
    pub seed: u64,
    pub require_confinement: bool,
    pub n_chains: u32,
    pub use_v2_cmd: bool,
    pub worker_cpu: Option<usize>,
    pub broker_cpu: Option<usize>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            max_draws: 2000,
            max_evaluations: 100_000,
            max_seconds: 30.0,
            seed: 42,
            require_confinement: true,
            n_chains: 1,
            use_v2_cmd: false,
            worker_cpu: None,
            broker_cpu: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BrokerRunSummary {
    pub status: String,
    pub error: Option<String>,
    pub dim: usize,
    pub n_draws: usize,
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub has_log_weights: bool,
    pub abstained: bool,
    pub abstain_reason: Option<String>,
    pub diagnostics_json: Option<String>,
    pub n_density: u64,
    pub n_grad: u64,
    pub n_hvp: u64,
    pub batch_calls: u64,
    pub oracle_roundtrips: u64,
    pub wall_seconds: f64,
    pub eval_seconds: f64,
    pub parallel_mode: String,
    pub requires: Vec<String>,
    pub budget_exceeded: bool,
}

pub struct BrokerRunResult {
    pub summary: BrokerRunSummary,
    pub draws: Option<Vec<f64>>,
    pub log_weights: Option<Vec<f64>>,
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub abstained: bool,
    pub abstain_reason: Option<String>,
    pub diagnostics_json: Option<String>,
}

/// Pin the current OS thread to a single logical CPU on Linux; no-op elsewhere.
///
/// Async-signal-safe (zero heap allocations) so it can run inside `CommandExt::pre_exec`.
pub fn pin_current_thread_to_cpu(cpu: usize) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        if cpu >= libc::CPU_SETSIZE as usize {
            return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
        }
        unsafe {
            let mut cpuset: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut cpuset);
            libc::CPU_SET(cpu, &mut cpuset);
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &cpuset) != 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        Ok(())
    }
}

struct CpuAffinityGuard {
    #[cfg(target_os = "linux")]
    prev: Option<libc::cpu_set_t>,
}

impl CpuAffinityGuard {
    fn pin(cpu: usize) -> std::io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let mut prev: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let saved = unsafe {
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut prev) == 0
            };
            pin_current_thread_to_cpu(cpu)?;
            Ok(Self {
                prev: if saved { Some(prev) } else { None },
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = cpu;
            Ok(Self {})
        }
    }
}

impl Drop for CpuAffinityGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(ref prev) = self.prev {
            unsafe {
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), prev);
            }
        }
    }
}

#[derive(Debug)]
struct BudgetMeter {
    max_evaluations: u64,
    deadline: Option<Instant>,
    allow_grad: bool,
    allow_hvp: bool,
    n_density: u64,
    n_grad: u64,
    n_hvp: u64,
    batch_calls: u64,
    oracle_roundtrips: u64,
    eval_ns: u128,
    exceeded: bool,
    exceeded_reason: Option<String>,
}

impl BudgetMeter {
    fn new(max_evaluations: u64, deadline: Option<Instant>, allow_grad: bool, allow_hvp: bool) -> Self {
        Self {
            max_evaluations,
            deadline,
            allow_grad,
            allow_hvp,
            n_density: 0,
            n_grad: 0,
            n_hvp: 0,
            batch_calls: 0,
            oracle_roundtrips: 0,
            eval_ns: 0,
            exceeded: false,
            exceeded_reason: None,
        }
    }

    fn total_evals(&self) -> u64 {
        self.n_density + self.n_grad + self.n_hvp
    }

    fn check_and_charge(&mut self, count: u64) -> Result<(), String> {
        if self.exceeded {
            return Err(self
                .exceeded_reason
                .clone()
                .unwrap_or_else(|| "evaluation budget exceeded".to_string()));
        }
        if self.deadline.is_some_and(|end| Instant::now() >= end) {
            self.exceeded = true;
            self.exceeded_reason = Some("wall-clock deadline exceeded".to_string());
            return Err("wall-clock deadline exceeded".to_string());
        }
        if self.max_evaluations > 0 && self.total_evals().saturating_add(count) > self.max_evaluations {
            self.exceeded = true;
            let msg = format!(
                "evaluation budget exceeded ({} + {} > {})",
                self.total_evals(),
                count,
                self.max_evaluations
            );
            self.exceeded_reason = Some(msg.clone());
            return Err(msg);
        }
        Ok(())
    }

    fn check_deadline_after(&mut self) -> Result<(), String> {
        if self.deadline.is_some_and(|end| Instant::now() >= end) {
            self.exceeded = true;
            self.exceeded_reason = Some("wall-clock deadline exceeded".to_string());
            return Err("wall-clock deadline exceeded".to_string());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct HandshakeReady {
    requires: Vec<String>,
}

fn authorize_requires(requires: &[String]) -> Result<(bool, bool), String> {
    let mut seen = HashSet::new();
    for cap in requires {
        if !seen.insert(cap.as_str()) {
            return Err(format!("`requires` lists capability `{cap}` twice"));
        }
        match cap.as_str() {
            "grad" | "grad_batch" | "density_batch" | "hvp" => {}
            "hess" => return Err("capability `hess` is not permitted here".to_string()),
            other => return Err(format!("unknown capability `{other}` in `requires`")),
        }
    }
    Ok((
        seen.contains("grad") || seen.contains("grad_batch"),
        seen.contains("hvp"),
    ))
}

/// Serve an already-connected worker stream over the exact v2_ipc/v3 framed binary protocol.
pub fn serve_connection(
    stream: &mut UnixStream,
    target: &dyn OracleTarget,
    cfg: &RunConfig,
) -> BrokerRunResult {
    let t0 = Instant::now();
    let deadline = if cfg.max_seconds.is_finite() && cfg.max_seconds > 0.0 {
        Duration::try_from_secs_f64(cfg.max_seconds).ok().and_then(|d| t0.checked_add(d))
    } else {
        None
    };
    let dim = target.dim();
    let parallel_mode = target.parallel_mode().to_string();

    let make_err = |status: &str,
                    err: String,
                    meter: Option<&BudgetMeter>,
                    requires: Vec<String>|
     -> BrokerRunResult {
        BrokerRunResult {
            summary: BrokerRunSummary {
                status: status.to_string(),
                error: Some(err),
                dim,
                n_draws: 0,
                n_chains: 0,
                draws_per_chain: 0,
                has_log_weights: false,
                abstained: false,
                abstain_reason: None,
                diagnostics_json: None,
                n_density: meter.map_or(0, |m| m.n_density),
                n_grad: meter.map_or(0, |m| m.n_grad),
                n_hvp: meter.map_or(0, |m| m.n_hvp),
                batch_calls: meter.map_or(0, |m| m.batch_calls),
                oracle_roundtrips: meter.map_or(0, |m| m.oracle_roundtrips),
                wall_seconds: t0.elapsed().as_secs_f64(),
                eval_seconds: meter.map_or(0.0, |m| m.eval_ns as f64 * 1e-9),
                parallel_mode: parallel_mode.clone(),
                requires,
                budget_exceeded: meter.map_or(false, |m| m.exceeded),
            },
            draws: None,
            log_weights: None,
            n_chains: 0,
            draws_per_chain: 0,
            abstained: false,
            abstain_reason: None,
            diagnostics_json: None,
        }
    };

    // --- 1. Handshake (INIT + DECLARE) ---
    let mut confined_seen = false;
    let requires: Vec<String> = loop {
        let (tag, payload) = match recv_frame(stream, deadline) {
            Ok(f) => f,
            Err(WireError::DeadlineHit) => {
                return make_err("timeout", "wall-clock deadline exceeded during handshake".to_string(), None, vec![]);
            }
            Err(e) => {
                return make_err("crash", format!("handshake io error: {e}"), None, vec![]);
            }
        };

        if tag == TAG_RESP_SETUP_ERR {
            if confined_seen {
                return make_err("invalid", "worker sent setup error after confinement".to_string(), None, vec![]);
            }
            let msg = String::from_utf8_lossy(&payload).into_owned();
            return make_err("setup_error", format!("worker setup failed: {msg}"), None, vec![]);
        }
        if tag == TAG_WORKER_CONFINED {
            if confined_seen {
                return make_err("invalid", "worker announced confinement twice".to_string(), None, vec![]);
            }
            let v: serde_json::Value = match serde_json::from_slice(&payload) {
                Ok(v) => v,
                Err(e) => {
                    return make_err("setup_error", format!("unreadable confinement report: {e}"), None, vec![]);
                }
            };
            if cfg.require_confinement && v.get("active").and_then(|x| x.as_bool()) != Some(true) {
                return make_err("setup_error", format!("strict confinement inactive: {v}"), None, vec![]);
            }
            confined_seen = true;
            continue;
        }
        if is_oracle_op(tag) {
            return make_err("invalid", "oracle call before handshake authorization".to_string(), None, vec![]);
        }
        if cfg.require_confinement && !confined_seen {
            return make_err("invalid", format!("unexpected frame tag {tag} before confinement"), None, vec![]);
        }
        if tag == TAG_RESP_ERR {
            let msg = String::from_utf8_lossy(&payload).into_owned();
            return make_err("crash", format!("worker error during init: {msg}"), None, vec![]);
        }
        if tag == TAG_HANDSHAKE_READY {
            // Ensure exact key set {"requires"}
            let val: serde_json::Value = match serde_json::from_slice(&payload) {
                Ok(v) => v,
                Err(e) => return make_err("invalid", format!("unreadable handshake JSON: {e}"), None, vec![]),
            };
            let Some(obj) = val.as_object() else {
                return make_err("invalid", "handshake must be a JSON object".to_string(), None, vec![]);
            };
            if obj.len() != 1 || !obj.contains_key("requires") {
                return make_err("invalid", "handshake must contain exactly {\"requires\": [...]}".to_string(), None, vec![]);
            }
            let ready: HandshakeReady = match serde_json::from_value(val) {
                Ok(r) => r,
                Err(e) => return make_err("invalid", format!("invalid `requires` field: {e}"), None, vec![]),
            };
            break ready.requires;
        }
        return make_err("invalid", format!("unexpected frame tag {tag} during handshake"), None, vec![]);
    };

    // --- 2. Authorize ---
    let (allow_grad, allow_hvp) = match authorize_requires(&requires) {
        Ok(pair) => pair,
        Err(msg) => return make_err("invalid", msg, None, requires),
    };

    let mut meter = BudgetMeter::new(cfg.max_evaluations, deadline, allow_grad, allow_hvp);
    let rem_s = deadline.map_or(0.0, |end| end.saturating_duration_since(Instant::now()).as_secs_f64());
    if deadline.is_some() && rem_s <= 0.0 {
        meter.exceeded = true;
        return make_err("timeout", "wall-clock deadline exceeded".to_string(), Some(&meter), requires);
    }

    let cmd_res = if cfg.use_v2_cmd {
        let cmd_payload = encode_approx_cmd_v2(
            cfg.max_draws as u64,
            cfg.max_evaluations,
            rem_s,
            cfg.seed,
            cfg.n_chains.max(1),
            0,
        );
        send_frame(stream, TAG_CMD_APPROXIMATE_V2, &cmd_payload, deadline)
    } else {
        let cmd_payload = encode_approx_cmd(cfg.max_draws as u64, cfg.max_evaluations, rem_s, cfg.seed);
        send_frame(stream, TAG_CMD_APPROXIMATE, &cmd_payload, deadline)
    };
    if let Err(e) = cmd_res {
        let st = if matches!(e, WireError::DeadlineHit) { "timeout" } else { "crash" };
        return make_err(st, format!("failed sending approximate command: {e}"), Some(&meter), requires);
    }

    // --- 3. Running oracle loop ---
    let mut grad_scratch = vec![0.0f64; dim];
    let mut hvp_scratch = vec![0.0f64; dim];

    loop {
        let (tag, payload) = match recv_frame(stream, deadline) {
            Ok(f) => f,
            Err(WireError::DeadlineHit) => {
                meter.exceeded = true;
                return make_err("timeout", "wall-clock deadline exceeded".to_string(), Some(&meter), requires);
            }
            Err(e) => {
                return make_err("crash", format!("worker disconnected: {e}"), Some(&meter), requires);
            }
        };

        if tag == TAG_HANDSHAKE_READY {
            return make_err("invalid", "duplicate handshake ready frame".to_string(), Some(&meter), requires);
        }
        if tag == TAG_RESP_ERR {
            let msg = String::from_utf8_lossy(&payload).into_owned();
            return make_err("crash", msg, Some(&meter), requires);
        }
        if tag == TAG_RESP_APPROX_BIN {
            if meter.exceeded {
                let reason = meter
                    .exceeded_reason
                    .clone()
                    .unwrap_or_else(|| "budget exceeded".to_string());
                let st = if reason.contains("deadline") { "timeout" } else { "invalid" };
                return make_err(st, reason, Some(&meter), requires);
            }
            let (n_draws, draws, log_weights) = match decode_approx_result(&payload, dim, cfg.max_draws) {
                Ok(v) => v,
                Err(msg) => return make_err("invalid", msg, Some(&meter), requires),
            };
            let _ = send_frame(stream, TAG_CMD_QUIT, &[], Some(Instant::now() + Duration::from_millis(100)));
            return BrokerRunResult {
                summary: BrokerRunSummary {
                    status: "ok".to_string(),
                    error: None,
                    dim,
                    n_draws,
                    n_chains: 1,
                    draws_per_chain: n_draws,
                    has_log_weights: log_weights.is_some(),
                    abstained: false,
                    abstain_reason: None,
                    diagnostics_json: None,
                    n_density: meter.n_density,
                    n_grad: meter.n_grad,
                    n_hvp: meter.n_hvp,
                    batch_calls: meter.batch_calls,
                    oracle_roundtrips: meter.oracle_roundtrips,
                    wall_seconds: t0.elapsed().as_secs_f64(),
                    eval_seconds: meter.eval_ns as f64 * 1e-9,
                    parallel_mode,
                    requires,
                    budget_exceeded: false,
                },
                draws: Some(draws),
                log_weights,
                n_chains: 1,
                draws_per_chain: n_draws,
                abstained: false,
                abstain_reason: None,
                diagnostics_json: None,
            };
        }
        if tag == TAG_RESP_APPROX_V2_BIN {
            if meter.exceeded {
                let reason = meter
                    .exceeded_reason
                    .clone()
                    .unwrap_or_else(|| "budget exceeded".to_string());
                let st = if reason.contains("deadline") { "timeout" } else { "invalid" };
                return make_err(st, reason, Some(&meter), requires);
            }
            let v2 = match decode_approx_v2_result(&payload, dim, cfg.max_draws) {
                Ok(v) => v,
                Err(msg) => return make_err("invalid", msg, Some(&meter), requires),
            };
            let _ = send_frame(stream, TAG_CMD_QUIT, &[], Some(Instant::now() + Duration::from_millis(100)));
            let n_draws = if v2.abstained {
                0
            } else {
                v2.n_chains * v2.draws_per_chain
            };
            let (draws, log_weights) = if v2.abstained {
                (None, None)
            } else {
                (Some(v2.draws), v2.log_weights)
            };
            return BrokerRunResult {
                summary: BrokerRunSummary {
                    status: "ok".to_string(),
                    error: None,
                    dim,
                    n_draws,
                    n_chains: v2.n_chains,
                    draws_per_chain: v2.draws_per_chain,
                    has_log_weights: log_weights.is_some(),
                    abstained: v2.abstained,
                    abstain_reason: v2.abstain_reason.clone(),
                    diagnostics_json: v2.diagnostics_json.clone(),
                    n_density: meter.n_density,
                    n_grad: meter.n_grad,
                    n_hvp: meter.n_hvp,
                    batch_calls: meter.batch_calls,
                    oracle_roundtrips: meter.oracle_roundtrips,
                    wall_seconds: t0.elapsed().as_secs_f64(),
                    eval_seconds: meter.eval_ns as f64 * 1e-9,
                    parallel_mode,
                    requires,
                    budget_exceeded: false,
                },
                draws,
                log_weights,
                n_chains: v2.n_chains,
                draws_per_chain: v2.draws_per_chain,
                abstained: v2.abstained,
                abstain_reason: v2.abstain_reason,
                diagnostics_json: v2.diagnostics_json,
            };
        }

        if !is_oracle_op(tag) {
            return make_err("invalid", format!("unexpected frame tag {tag} during run"), Some(&meter), requires);
        }

        meter.oracle_roundtrips += 1;
        let (reply_tag, reply_payload) = serve_oracle_op(
            tag,
            &payload,
            target,
            &mut meter,
            dim,
            &mut grad_scratch,
            &mut hvp_scratch,
        );

        if let Err(e) = send_frame(stream, reply_tag, &reply_payload, deadline) {
            let st = if matches!(e, WireError::DeadlineHit) { "timeout" } else { "crash" };
            return make_err(st, format!("failed sending oracle reply: {e}"), Some(&meter), requires);
        }
    }
}

fn serve_oracle_op(
    tag: u8,
    payload: &[u8],
    target: &dyn OracleTarget,
    meter: &mut BudgetMeter,
    dim: usize,
    grad_scratch: &mut [f64],
    hvp_scratch: &mut [f64],
) -> (u8, Vec<u8>) {
    match tag {
        TAG_OP_HESS => (TAG_ERR_CAP, b"oracle.hess is not priced and not available".to_vec()),
        TAG_OP_DENSITY => {
            if payload.len() != dim * 8 {
                return (
                    TAG_ERR_VALUE,
                    format!("oracle call with {} bytes; expected {}", payload.len(), dim * 8).into_bytes(),
                );
            }
            let theta = f64_slice_from_bytes(payload);
            if !theta.iter().all(|v| v.is_finite()) {
                return (TAG_ERR_VALUE, b"theta must be finite".to_vec());
            }
            if let Err(msg) = meter.check_and_charge(1) {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            meter.n_density += 1;
            let et0 = Instant::now();
            let res = target.log_density(&theta);
            meter.eval_ns += et0.elapsed().as_nanos();
            if let Err(msg) = meter.check_deadline_after() {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            match res {
                Ok(lp) => (TAG_VAL_DENSITY, lp.to_le_bytes().to_vec()),
                Err(e) => (TAG_ERR_RUNTIME, e.into_bytes()),
            }
        }
        TAG_OP_GRAD => {
            if !meter.allow_grad {
                return (TAG_ERR_CAP, b"grad capability not declared in requires".to_vec());
            }
            if payload.len() != dim * 8 {
                return (
                    TAG_ERR_VALUE,
                    format!("oracle call with {} bytes; expected {}", payload.len(), dim * 8).into_bytes(),
                );
            }
            let theta = f64_slice_from_bytes(payload);
            if !theta.iter().all(|v| v.is_finite()) {
                return (TAG_ERR_VALUE, b"theta must be finite".to_vec());
            }
            if let Err(msg) = meter.check_and_charge(1) {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            meter.n_grad += 1;
            let et0 = Instant::now();
            let res = target.log_density_gradient(&theta, grad_scratch);
            meter.eval_ns += et0.elapsed().as_nanos();
            if let Err(msg) = meter.check_deadline_after() {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            match res {
                Ok(lp) => {
                    let mut out = Vec::with_capacity((1 + dim) * 8);
                    out.extend_from_slice(&lp.to_le_bytes());
                    for &g in grad_scratch.iter() {
                        out.extend_from_slice(&g.to_le_bytes());
                    }
                    (TAG_VAL_GRAD, out)
                }
                Err(e) => (TAG_ERR_RUNTIME, e.into_bytes()),
            }
        }
        TAG_OP_HVP => {
            if !meter.allow_hvp {
                return (TAG_ERR_CAP, b"hvp capability not declared in requires".to_vec());
            }
            if payload.len() != 2 * dim * 8 {
                return (
                    TAG_ERR_VALUE,
                    format!("hvp call with {} bytes; expected {}", payload.len(), 2 * dim * 8).into_bytes(),
                );
            }
            let both = f64_slice_from_bytes(payload);
            if !both.iter().all(|v| v.is_finite()) {
                return (TAG_ERR_VALUE, b"hvp inputs must be finite".to_vec());
            }
            if let Err(msg) = meter.check_and_charge(1) {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            meter.n_hvp += 1;
            let et0 = Instant::now();
            let res = target.log_density_hvp(&both[..dim], &both[dim..], hvp_scratch);
            meter.eval_ns += et0.elapsed().as_nanos();
            if let Err(msg) = meter.check_deadline_after() {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            match res {
                Ok(lp) => {
                    let mut out = Vec::with_capacity((1 + dim) * 8);
                    out.extend_from_slice(&lp.to_le_bytes());
                    for &hv in hvp_scratch.iter() {
                        out.extend_from_slice(&hv.to_le_bytes());
                    }
                    (TAG_VAL_HVP, out)
                }
                Err(e) => (TAG_ERR_RUNTIME, e.into_bytes()),
            }
        }
        TAG_OP_DENSITY_BATCH | TAG_OP_GRAD_BATCH => {
            if tag == TAG_OP_GRAD_BATCH && !meter.allow_grad {
                return (TAG_ERR_CAP, b"grad capability not declared in requires".to_vec());
            }
            let row_bytes = dim * 8;
            if row_bytes == 0 || payload.is_empty() || payload.len() % row_bytes != 0 {
                return (
                    TAG_ERR_VALUE,
                    format!(
                        "batched oracle call with {} bytes; expected positive multiple of {row_bytes}",
                        payload.len()
                    )
                    .into_bytes(),
                );
            }
            let n_rows = payload.len() / row_bytes;
            if n_rows > MAX_BATCH_ROWS {
                return (
                    TAG_ERR_VALUE,
                    format!("batched oracle call with {n_rows} rows exceeds {MAX_BATCH_ROWS}").into_bytes(),
                );
            }
            let thetas = f64_slice_from_bytes(payload);
            if !thetas.iter().all(|v| v.is_finite()) {
                return (TAG_ERR_VALUE, b"every row of a batched oracle call must be finite".to_vec());
            }
            if let Err(msg) = meter.check_and_charge(n_rows as u64) {
                return (TAG_ERR_BUDGET, msg.into_bytes());
            }
            meter.batch_calls += 1;
            if tag == TAG_OP_DENSITY_BATCH {
                meter.n_density += n_rows as u64;
                let et0 = Instant::now();
                let res = target.log_density_batch(&thetas, n_rows);
                meter.eval_ns += et0.elapsed().as_nanos();
                if let Err(msg) = meter.check_deadline_after() {
                    return (TAG_ERR_BUDGET, msg.into_bytes());
                }
                match res {
                    Ok(lps) => (TAG_VAL_DENSITY_BATCH, bytes_from_f64_slice(&lps)),
                    Err(e) => (TAG_ERR_RUNTIME, e.into_bytes()),
                }
            } else {
                meter.n_grad += n_rows as u64;
                let et0 = Instant::now();
                let res = target.log_density_gradient_batch(&thetas, n_rows);
                meter.eval_ns += et0.elapsed().as_nanos();
                if let Err(msg) = meter.check_deadline_after() {
                    return (TAG_ERR_BUDGET, msg.into_bytes());
                }
                match res {
                    Ok((lps, grads)) => {
                        let mut out = Vec::with_capacity((n_rows + n_rows * dim) * 8);
                        for &lp in &lps {
                            out.extend_from_slice(&lp.to_le_bytes());
                        }
                        for &g in &grads {
                            out.extend_from_slice(&g.to_le_bytes());
                        }
                        (TAG_VAL_GRAD_BATCH, out)
                    }
                    Err(e) => (TAG_ERR_RUNTIME, e.into_bytes()),
                }
            }
        }
        _ => (TAG_ERR_VALUE, format!("unknown oracle op {tag}").into_bytes()),
    }
}

/// Verify and return canonical paths `(prog_canon, script_canon)` for a strict-confinement
/// launch using a trusted deployment-owned Python interpreter and `<repo_root>/apin_eval/v3_worker.py`.
fn resolve_trusted_confinement_launcher(
    worker_program: &str,
    worker_args: &[String],
    cwd: Option<&Path>,
) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let script = worker_args.first()?;
    let prog_canon = std::fs::canonicalize(worker_program).ok()?;
    let script_canon = std::fs::canonicalize(script).ok()?;
    let root = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|d| d.parent()).and_then(|d| d.parent()).map(|d| d.to_path_buf()))
        .or_else(|| cwd.map(|p| p.to_path_buf()))?;
    let expected_launcher = std::fs::canonicalize(root.join("apin_eval").join("v3_worker.py")).ok()?;
    if script_canon != expected_launcher {
        return None;
    }

    // Return the absolute deployment-owned venv symlink path (preserving `pyvenv.cfg`
    // activation!) when matching `.venv/bin/python{,3}`, or canonical system Python path.
    for rel in [".venv/bin/python", ".venv/bin/python3"] {
        let venv_path = root.join(rel);
        if let Ok(vc) = std::fs::canonicalize(&venv_path) {
            if vc == prog_canon {
                return Some((venv_path, script_canon));
            }
        }
    }
    let sys_match = prog_canon
        .parent()
        .map(|d| d == Path::new("/usr/bin") || d == Path::new("/usr/local/bin"))
        .unwrap_or(false)
        && prog_canon
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.starts_with("python"))
            .unwrap_or(false);
    if sys_match {
        Some((prog_canon, script_canon))
    } else {
        None
    }
}

/// Spawn a worker process (Python or native executable) with an inherited `AF_UNIX` socketpair FD.
/// Any `{fd}` and `{dim}` placeholders in `worker_args` are replaced with the socket FD and target dim.
pub fn run_worker_process(
    target: &dyn OracleTarget,
    worker_program: &str,
    worker_args: &[String],
    cwd: Option<&Path>,
    cfg: &RunConfig,
) -> Result<BrokerRunResult, String> {
    let trusted_paths = if cfg.require_confinement {
        match resolve_trusted_confinement_launcher(worker_program, worker_args, cwd) {
            Some(pair) => Some(pair),
            None => {
                return Err(
                    "strict confinement requires launching via the trusted deployment Python + `apin_eval/v3_worker.py` launcher"
                        .to_string(),
                );
            }
        }
    } else {
        None
    };
    let (parent_fd, child_fd) = create_socketpair_inheritable()?;
    let dim = target.dim();

    let mut cmd = if let Some((ref prog_canon, _)) = trusted_paths {
        Command::new(prog_canon)
    } else {
        Command::new(worker_program)
    };
    for (idx, arg) in worker_args.iter().enumerate() {
        if idx == 0 {
            if let Some((_, ref script_canon)) = trusted_paths {
                cmd.arg(script_canon);
                continue;
            }
        }
        let replaced = arg
            .replace("{fd}", &child_fd.to_string())
            .replace("{dim}", &dim.to_string());
        cmd.arg(replaced);
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    // Place worker in its own session/process group for clean killpg cleanup,
    // and optionally pin the worker process to `cfg.worker_cpu` after setsid().
    let worker_cpu = cfg.worker_cpu;
    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if let Some(w_cpu) = worker_cpu {
                pin_current_thread_to_cpu(w_cpu)?;
            }
            Ok(())
        });
    }

    let mut child: Child = cmd.spawn().map_err(|e| {
        unsafe {
            libc::close(parent_fd);
            libc::close(child_fd);
        }
        format!("failed to spawn worker `{worker_program}`: {e}")
    })?;

    // Cancellable stderr drainer (poll-based, bounded 4 KB tail) so shutdown always
    // closes the pipe FD and joins the reader thread even if a descendant holds stderr open.
    let stop_stderr = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stderr_handle = child.stderr.take().map(|mut err_pipe| {
        let stop_flag = std::sync::Arc::clone(&stop_stderr);
        std::thread::spawn(move || {
            use std::io::Read;
            use std::os::fd::AsRawFd;
            let fd = err_pipe.as_raw_fd();
            let mut buf = [0u8; 2048];
            let mut tail: Vec<u8> = Vec::new();
            while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
                if rc <= 0 {
                    continue;
                }
                match err_pipe.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        tail.extend_from_slice(&buf[..n]);
                        if tail.len() > 4096 {
                            let drop_n = tail.len() - 4096;
                            tail.drain(..drop_n);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            // Bounded final non-blocking drain (at most 32 chunks = 64 KB) of already-buffered bytes
            // so a surviving descendant spamming stderr can never block shutdown.
            for _ in 0..32 {
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
                if rc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
                    break;
                }
                match err_pipe.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        tail.extend_from_slice(&buf[..n]);
                        if tail.len() > 4096 {
                            let drop_n = tail.len() - 4096;
                            tail.drain(..drop_n);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            drop(err_pipe);
            String::from_utf8_lossy(&tail).into_owned()
        })
    });

    // Parent closes its copy of child_fd immediately.
    unsafe { libc::close(child_fd) };

    let _broker_pin_guard = match cfg.broker_cpu {
        Some(b_cpu) => match CpuAffinityGuard::pin(b_cpu) {
            Ok(g) => Some(g),
            Err(e) => {
                unsafe {
                    libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
                }
                let _ = child.wait();
                unsafe {
                    libc::close(parent_fd);
                }
                stop_stderr.store(true, std::sync::atomic::Ordering::Relaxed);
                if let Some(handle) = stderr_handle {
                    let _ = handle.join();
                }
                return Err(format!("failed to pin broker to cpu {b_cpu}: {e}"));
            }
        },
        None => None,
    };

    let mut stream = unsafe { UnixStream::from_raw_fd(parent_fd) };
    let mut res = serve_connection(&mut stream, target, cfg);
    drop(stream);

    // Cleanly reap or terminate the worker's process group.
    let pid = child.id() as libc::pid_t;
    let grace_end = Instant::now() + Duration::from_millis(200);
    let mut exited = false;
    while Instant::now() < grace_end {
        if let Ok(Some(_)) = child.try_wait() {
            exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    if !exited {
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
        let _ = child.wait();
    }

    stop_stderr.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(handle) = stderr_handle {
        if let Ok(stderr_tail) = handle.join() {
            if !stderr_tail.trim().is_empty() && res.summary.status != "ok" {
                let prev = res.summary.error.take().unwrap_or_default();
                res.summary.error = Some(format!("{prev} | stderr: {}", stderr_tail.trim()));
            }
        }
    }

    Ok(res)
}
