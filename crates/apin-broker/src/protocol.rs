//! Exact framed AF_UNIX binary socket protocol matching `harness/v2_ipc.py`.

use std::cell::RefCell;
use std::io::{IoSlice, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

pub const TAG_HANDSHAKE_READY: u8 = 2;
pub const TAG_WORKER_CONFINED: u8 = 3;
pub const TAG_CMD_QUIT: u8 = 5;
pub const TAG_CMD_APPROXIMATE: u8 = 6;
pub const TAG_CMD_APPROXIMATE_V2: u8 = 7;

pub const TAG_OP_DENSITY: u8 = 10;
pub const TAG_OP_GRAD: u8 = 11;
pub const TAG_OP_HVP: u8 = 12;
pub const TAG_OP_HESS: u8 = 13;
pub const TAG_OP_DENSITY_BATCH: u8 = 14;
pub const TAG_OP_GRAD_BATCH: u8 = 15;

pub const TAG_VAL_DENSITY: u8 = 20;
pub const TAG_VAL_GRAD: u8 = 21;
pub const TAG_VAL_HVP: u8 = 22;
pub const TAG_VAL_DENSITY_BATCH: u8 = 24;
pub const TAG_VAL_GRAD_BATCH: u8 = 25;

pub const TAG_RESP_ERR: u8 = 31;
pub const TAG_RESP_SETUP_ERR: u8 = 32;
pub const TAG_RESP_APPROX_BIN: u8 = 33;
pub const TAG_RESP_APPROX_V2_BIN: u8 = 34;

pub const APPROX_V2_FLAG_HAS_LOG_WEIGHTS: u32 = 1 << 0;
pub const APPROX_V2_FLAG_ABSTAIN: u32 = 1 << 1;
pub const APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON: u32 = 1 << 2;
pub const APPROX_V2_ALL_FLAGS: u32 =
    APPROX_V2_FLAG_HAS_LOG_WEIGHTS | APPROX_V2_FLAG_ABSTAIN | APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;

pub const MAX_ABSTAIN_REASON_BYTES: usize = 65536;
pub const MAX_DIAGNOSTICS_JSON_BYTES: usize = 262144;

pub const TAG_ERR_BUDGET: u8 = 40;
pub const TAG_ERR_CAP: u8 = 41;
pub const TAG_ERR_VALUE: u8 = 42;
pub const TAG_ERR_RUNTIME: u8 = 43;

pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_CONTROL_FRAME_BYTES: usize = 1024 * 1024;
pub const MAX_BATCH_ROWS: usize = 16384;

pub fn is_oracle_op(tag: u8) -> bool {
    matches!(
        tag,
        TAG_OP_DENSITY
            | TAG_OP_GRAD
            | TAG_OP_HVP
            | TAG_OP_HESS
            | TAG_OP_DENSITY_BATCH
            | TAG_OP_GRAD_BATCH
    )
}

/// Largest payload accepted for a frame tag. Batch frames carry `rows x dim` doubles, so a fixed
/// 1-2 MiB cap refused ordinary batches on high-dimensional targets (612-D `friends_digits_bnn`
/// needs 3 MB for ~600 rows). They share the 64 MiB data-frame cap; row counts stay bounded by
/// `MAX_BATCH_ROWS`.
pub fn tag_limit(tag: u8) -> usize {
    match tag {
        TAG_RESP_APPROX_BIN | TAG_RESP_APPROX_V2_BIN => MAX_FRAME_BYTES,
        TAG_OP_DENSITY_BATCH | TAG_OP_GRAD_BATCH | TAG_VAL_DENSITY_BATCH | TAG_VAL_GRAD_BATCH => MAX_FRAME_BYTES,
        _ => MAX_CONTROL_FRAME_BYTES,
    }
}

#[derive(Debug)]
pub enum WireError {
    DeadlineHit,
    PeerClosed,
    Truncated(String),
    FrameTooLarge(String),
    Io(std::io::Error),
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WireError::DeadlineHit => write!(f, "wall-clock deadline exceeded"),
            WireError::PeerClosed => write!(f, "peer closed the connection"),
            WireError::Truncated(s) => write!(f, "truncated frame: {s}"),
            WireError::FrameTooLarge(s) => write!(f, "frame too large: {s}"),
            WireError::Io(e) => write!(f, "socket io error: {e}"),
        }
    }
}

impl std::error::Error for WireError {}

#[derive(Clone, Copy)]
struct TimeoutCacheEntry {
    fd: RawFd,
    deadline: Option<Instant>,
    set_at: Instant,
}

thread_local! {
    static LAST_READ_TIMEOUT: RefCell<Option<TimeoutCacheEntry>> = const { RefCell::new(None) };
    static LAST_WRITE_TIMEOUT: RefCell<Option<TimeoutCacheEntry>> = const { RefCell::new(None) };
}

fn ensure_timeout(
    stream: &UnixStream,
    deadline: Option<Instant>,
    is_read: bool,
) -> Result<(), WireError> {
    let fd = stream.as_raw_fd();
    let cache = if is_read {
        &LAST_READ_TIMEOUT
    } else {
        &LAST_WRITE_TIMEOUT
    };

    match deadline {
        None => {
            let needs_clear = cache.with(|c| {
                let b = c.borrow();
                matches!(*b, Some(entry) if entry.fd == fd && entry.deadline.is_some())
            });
            if needs_clear {
                if is_read {
                    stream.set_read_timeout(None).map_err(WireError::Io)?;
                } else {
                    stream.set_write_timeout(None).map_err(WireError::Io)?;
                }
                cache.with(|c| {
                    *c.borrow_mut() = Some(TimeoutCacheEntry {
                        fd,
                        deadline: None,
                        set_at: Instant::now(),
                    });
                });
            }
            Ok(())
        }
        Some(dl) => {
            let now = Instant::now();
            if now >= dl {
                return Err(WireError::DeadlineHit);
            }
            let rem = dl.duration_since(now);
            let refresh_interval = Duration::from_millis(50).min(rem / 4);
            let hit = cache.with(|c| {
                let b = c.borrow();
                matches!(
                    *b,
                    Some(entry)
                        if entry.fd == fd
                            && entry.deadline == Some(dl)
                            && !refresh_interval.is_zero()
                            && now.saturating_duration_since(entry.set_at) < refresh_interval
                )
            });
            if !hit {
                if is_read {
                    stream.set_read_timeout(Some(rem)).map_err(WireError::Io)?;
                } else {
                    stream.set_write_timeout(Some(rem)).map_err(WireError::Io)?;
                }
                cache.with(|c| {
                    *c.borrow_mut() = Some(TimeoutCacheEntry {
                        fd,
                        deadline: Some(dl),
                        set_at: now,
                    });
                });
            }
            Ok(())
        }
    }
}

fn check_deadline(deadline: Option<Instant>) -> Result<(), WireError> {
    if let Some(dl) = deadline {
        if Instant::now() >= dl {
            return Err(WireError::DeadlineHit);
        }
    }
    Ok(())
}

fn send_all(stream: &mut UnixStream, data: &[u8], deadline: Option<Instant>) -> Result<(), WireError> {
    if data.is_empty() {
        return check_deadline(deadline);
    }
    ensure_timeout(stream, deadline, false)?;
    let mut off = 0;
    while off < data.len() {
        if off > 0 {
            ensure_timeout(stream, deadline, false)?;
        }
        match stream.write(&data[off..]) {
            Ok(0) => return Err(WireError::PeerClosed),
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                ensure_timeout(stream, deadline, false)?;
                continue;
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Err(WireError::DeadlineHit);
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::BrokenPipe
                    || e.kind() == std::io::ErrorKind::ConnectionReset =>
            {
                return Err(WireError::PeerClosed);
            }
            Err(e) => return Err(WireError::Io(e)),
        }
    }
    Ok(())
}

fn send_hdr_and_payload(
    stream: &mut UnixStream,
    hdr: &[u8; 5],
    payload: &[u8],
    deadline: Option<Instant>,
) -> Result<(), WireError> {
    if payload.len() <= 4091 {
        let mut stack_buf = [0u8; 4096];
        stack_buf[..5].copy_from_slice(hdr);
        stack_buf[5..5 + payload.len()].copy_from_slice(payload);
        return send_all(stream, &stack_buf[..5 + payload.len()], deadline);
    }
    ensure_timeout(stream, deadline, false)?;
    let total = 5 + payload.len();
    let mut sent = 0usize;
    while sent < total {
        if sent > 0 {
            ensure_timeout(stream, deadline, false)?;
        }
        let res = if sent < 5 {
            let slices = [IoSlice::new(&hdr[sent..]), IoSlice::new(payload)];
            stream.write_vectored(&slices)
        } else {
            stream.write(&payload[sent - 5..])
        };
        match res {
            Ok(0) => return Err(WireError::PeerClosed),
            Ok(n) => sent += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                ensure_timeout(stream, deadline, false)?;
                continue;
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Err(WireError::DeadlineHit);
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::BrokenPipe
                    || e.kind() == std::io::ErrorKind::ConnectionReset =>
            {
                return Err(WireError::PeerClosed);
            }
            Err(e) => return Err(WireError::Io(e)),
        }
    }
    Ok(())
}

fn recv_exact(stream: &mut UnixStream, buf: &mut [u8], deadline: Option<Instant>) -> Result<(), WireError> {
    if buf.is_empty() {
        return check_deadline(deadline);
    }
    ensure_timeout(stream, deadline, true)?;
    let mut got = 0;
    while got < buf.len() {
        if got > 0 {
            ensure_timeout(stream, deadline, true)?;
        }
        match stream.read(&mut buf[got..]) {
            Ok(0) => {
                if got == 0 {
                    return Err(WireError::PeerClosed);
                } else {
                    return Err(WireError::Truncated(format!(
                        "peer closed after {got} of {} bytes",
                        buf.len()
                    )));
                }
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                ensure_timeout(stream, deadline, true)?;
                continue;
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Err(WireError::DeadlineHit);
            }
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {
                return Err(WireError::PeerClosed);
            }
            Err(e) => return Err(WireError::Io(e)),
        }
    }
    Ok(())
}

pub fn send_frame(
    stream: &mut UnixStream,
    tag: u8,
    payload: &[u8],
    deadline: Option<Instant>,
) -> Result<(), WireError> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge(format!(
            "frame of {} bytes exceeds {MAX_FRAME_BYTES}",
            payload.len()
        )));
    }
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    send_hdr_and_payload(stream, &hdr, payload, deadline)
}

pub fn recv_frame(stream: &mut UnixStream, deadline: Option<Instant>) -> Result<(u8, Vec<u8>), WireError> {
    let mut hdr = [0u8; 5];
    recv_exact(stream, &mut hdr, deadline)?;
    let tag = hdr[0];
    let length = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    let limit = tag_limit(tag);
    if length > limit {
        return Err(WireError::FrameTooLarge(format!(
            "frame tag {tag} announces {length} bytes, over {limit}-byte limit"
        )));
    }
    let mut payload = vec![0u8; length];
    if length > 0 {
        recv_exact(stream, &mut payload, deadline).map_err(|e| match e {
            WireError::PeerClosed => WireError::Truncated("eof in frame payload".to_string()),
            other => other,
        })?;
    }
    Ok((tag, payload))
}

const FRAMED_READ_BUF_CAP: usize = 64 * 1024;

/// Buffered framed `UnixStream` that collapses header+payload reads into a single `read()`
/// syscall for frames up to 64 KiB and reuses scratch buffers across roundtrips.
pub struct FramedStream {
    stream: UnixStream,
    read_buf: Vec<u8>,
    read_pos: usize,
    read_end: usize,
    send_buf: Vec<u8>,
}

impl FramedStream {
    pub fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            read_buf: vec![0u8; FRAMED_READ_BUF_CAP],
            read_pos: 0,
            read_end: 0,
            send_buf: Vec::with_capacity(4096),
        }
    }

    pub fn get_ref(&self) -> &UnixStream {
        &self.stream
    }

    pub fn get_mut(&mut self) -> &mut UnixStream {
        &mut self.stream
    }

    pub fn into_inner(self) -> UnixStream {
        self.stream
    }

    fn read_exact_buffered(
        &mut self,
        mut dst: &mut [u8],
        deadline: Option<Instant>,
    ) -> Result<(), WireError> {
        let total = dst.len();
        let mut got = 0;
        while !dst.is_empty() {
            let avail = self.read_end - self.read_pos;
            if avail > 0 {
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.read_buf[self.read_pos..self.read_pos + take]);
                self.read_pos += take;
                dst = &mut dst[take..];
                got += take;
                continue;
            }
            ensure_timeout(&self.stream, deadline, true)?;
            if dst.len() >= self.read_buf.len() {
                match self.stream.read(dst) {
                    Ok(0) => {
                        return if got == 0 {
                            Err(WireError::PeerClosed)
                        } else {
                            Err(WireError::Truncated(format!(
                                "peer closed after {got} of {total} bytes"
                            )))
                        };
                    }
                    Ok(n) => {
                        dst = &mut dst[n..];
                        got += n;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        return Err(WireError::DeadlineHit);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {
                        return Err(WireError::PeerClosed);
                    }
                    Err(e) => return Err(WireError::Io(e)),
                }
            } else {
                match self.stream.read(&mut self.read_buf) {
                    Ok(0) => {
                        return if got == 0 {
                            Err(WireError::PeerClosed)
                        } else {
                            Err(WireError::Truncated(format!(
                                "peer closed after {got} of {total} bytes"
                            )))
                        };
                    }
                    Ok(n) => {
                        self.read_pos = 0;
                        self.read_end = n;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        return Err(WireError::DeadlineHit);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {
                        return Err(WireError::PeerClosed);
                    }
                    Err(e) => return Err(WireError::Io(e)),
                }
            }
        }
        Ok(())
    }

    pub fn recv_frame_into(
        &mut self,
        payload_out: &mut Vec<u8>,
        deadline: Option<Instant>,
    ) -> Result<u8, WireError> {
        let mut hdr = [0u8; 5];
        self.read_exact_buffered(&mut hdr, deadline)?;
        let tag = hdr[0];
        let length = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let limit = tag_limit(tag);
        if length > limit {
            return Err(WireError::FrameTooLarge(format!(
                "frame tag {tag} announces {length} bytes, over {limit}-byte limit"
            )));
        }
        payload_out.resize(length, 0);
        if length > 0 {
            self.read_exact_buffered(payload_out, deadline).map_err(|e| match e {
                WireError::PeerClosed => WireError::Truncated("eof in frame payload".to_string()),
                other => other,
            })?;
        }
        Ok(tag)
    }

    pub fn recv_frame(&mut self, deadline: Option<Instant>) -> Result<(u8, Vec<u8>), WireError> {
        let mut payload = Vec::new();
        let tag = self.recv_frame_into(&mut payload, deadline)?;
        Ok((tag, payload))
    }

    pub fn send_frame(
        &mut self,
        tag: u8,
        payload: &[u8],
        deadline: Option<Instant>,
    ) -> Result<(), WireError> {
        if payload.len() > MAX_FRAME_BYTES {
            return Err(WireError::FrameTooLarge(format!(
                "frame of {} bytes exceeds {MAX_FRAME_BYTES}",
                payload.len()
            )));
        }
        let mut hdr = [0u8; 5];
        hdr[0] = tag;
        hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        if payload.len() <= 65536 {
            self.send_buf.clear();
            self.send_buf.reserve(5 + payload.len());
            self.send_buf.extend_from_slice(&hdr);
            self.send_buf.extend_from_slice(payload);
            send_all(&mut self.stream, &self.send_buf, deadline)
        } else {
            send_hdr_and_payload(&mut self.stream, &hdr, payload, deadline)
        }
    }
}

/// Encode `TAG_CMD_APPROXIMATE` payload (`<QQdQ`: max_draws, max_evaluations, max_seconds, seed).
pub fn encode_approx_cmd(max_draws: u64, max_evaluations: u64, max_seconds: f64, seed: u64) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&max_draws.to_le_bytes());
    out[8..16].copy_from_slice(&max_evaluations.to_le_bytes());
    out[16..24].copy_from_slice(&max_seconds.to_le_bytes());
    out[24..32].copy_from_slice(&seed.to_le_bytes());
    out
}

/// Decode `TAG_RESP_APPROX_BIN` payload (`<III` + draws + optional log_weights).
pub fn decode_approx_result(
    payload: &[u8],
    dim: usize,
    max_draws: usize,
) -> Result<(usize, Vec<f64>, Option<Vec<f64>>), String> {
    if payload.len() < 12 {
        return Err(format!("result frame is {} bytes, shorter than 12-byte header", payload.len()));
    }
    let n = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let got_dim = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let has_lw = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    if has_lw != 0 && has_lw != 1 {
        return Err(format!("has_log_weights must be 0 or 1, got {has_lw}"));
    }
    if got_dim != dim {
        return Err(format!("draws have dim {got_dim}, target has {dim}"));
    }
    if n < 2 || n > max_draws {
        return Err(format!("draw count N={n} outside [2, {max_draws}]"));
    }
    let draws_bytes = n.checked_mul(dim).and_then(|v| v.checked_mul(8))
        .ok_or_else(|| "draws byte length overflow".to_string())?;
    let lw_bytes = if has_lw == 1 {
        n.checked_mul(8).ok_or_else(|| "log_weights byte length overflow".to_string())?
    } else {
        0
    };
    let expected = 12usize.checked_add(draws_bytes).and_then(|v| v.checked_add(lw_bytes))
        .ok_or_else(|| "frame length overflow".to_string())?;
    if payload.len() != expected {
        return Err(format!("result frame is {} bytes, expected {expected}", payload.len()));
    }

    let mut draws = Vec::with_capacity(n * dim);
    let draw_slice = &payload[12..12 + draws_bytes];
    for chunk in draw_slice.chunks_exact(8) {
        let v = f64::from_le_bytes(chunk.try_into().unwrap());
        if !v.is_finite() {
            return Err("draws contain non-finite value".to_string());
        }
        draws.push(v);
    }

    let log_weights = if has_lw == 1 {
        let mut lw = Vec::with_capacity(n);
        let lw_slice = &payload[12 + draws_bytes..];
        let mut any_finite = false;
        for chunk in lw_slice.chunks_exact(8) {
            let v = f64::from_le_bytes(chunk.try_into().unwrap());
            if v.is_nan() || (v.is_infinite() && v.is_sign_positive()) {
                return Err("log_weights contain NaN or +inf".to_string());
            }
            if v.is_finite() {
                any_finite = true;
            }
            lw.push(v);
        }
        if !any_finite {
            return Err("log_weights have no finite entries".to_string());
        }
        Some(lw)
    } else {
        None
    };

    Ok((n, draws, log_weights))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApproxCmdV2 {
    pub max_draws: u64,
    pub max_evaluations: u64,
    pub max_seconds: f64,
    pub seed: u64,
    pub n_chains: u32,
    pub flags: u32,
}

/// Encode `TAG_CMD_APPROXIMATE_V2` payload (`<QQdQII`: max_draws, max_evaluations, max_seconds, seed, n_chains, flags).
pub fn encode_approx_cmd_v2(
    max_draws: u64,
    max_evaluations: u64,
    max_seconds: f64,
    seed: u64,
    n_chains: u32,
    flags: u32,
) -> [u8; 40] {
    let mut out = [0u8; 40];
    out[0..8].copy_from_slice(&max_draws.to_le_bytes());
    out[8..16].copy_from_slice(&max_evaluations.to_le_bytes());
    out[16..24].copy_from_slice(&max_seconds.to_le_bytes());
    out[24..32].copy_from_slice(&seed.to_le_bytes());
    out[32..36].copy_from_slice(&n_chains.to_le_bytes());
    out[36..40].copy_from_slice(&flags.to_le_bytes());
    out
}

/// Decode `TAG_CMD_APPROXIMATE_V2` payload (`<QQdQII`: 40 bytes little-endian).
pub fn decode_approx_cmd_v2(payload: &[u8]) -> Result<ApproxCmdV2, String> {
    if payload.len() != 40 {
        return Err(format!(
            "approx v2 command is {} bytes, expected 40",
            payload.len()
        ));
    }
    Ok(ApproxCmdV2 {
        max_draws: u64::from_le_bytes(payload[0..8].try_into().unwrap()),
        max_evaluations: u64::from_le_bytes(payload[8..16].try_into().unwrap()),
        max_seconds: f64::from_le_bytes(payload[16..24].try_into().unwrap()),
        seed: u64::from_le_bytes(payload[24..32].try_into().unwrap()),
        n_chains: u32::from_le_bytes(payload[32..36].try_into().unwrap()),
        flags: u32::from_le_bytes(payload[36..40].try_into().unwrap()),
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApproxV2Result {
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub dim: usize,
    pub draws: Vec<f64>,
    pub log_weights: Option<Vec<f64>>,
    pub abstained: bool,
    pub abstain_reason: Option<String>,
    pub diagnostics_json: Option<String>,
}

/// Encode a non-abstain `TAG_RESP_APPROX_V2_BIN` payload (chain-major `(C, N, D)`).
pub fn encode_approx_v2_result(
    n_chains: u32,
    draws_per_chain: u32,
    dim: u32,
    draws: &[f64],
    log_weights: Option<&[f64]>,
    diagnostics_json: Option<&str>,
) -> Result<Vec<u8>, String> {
    if n_chains == 0 || draws_per_chain == 0 {
        return Err("n_chains and draws_per_chain must be >= 1 for non-abstain v2 result".to_string());
    }
    let total_draws = (n_chains as usize)
        .checked_mul(draws_per_chain as usize)
        .ok_or_else(|| "total_draws overflow".to_string())?;
    let expected_vals = total_draws
        .checked_mul(dim as usize)
        .ok_or_else(|| "draws element count overflow".to_string())?;
    if draws.len() != expected_vals {
        return Err(format!("draws length {} != expected {}", draws.len(), expected_vals));
    }
    if let Some(lw) = log_weights {
        if lw.len() != total_draws {
            return Err(format!("log_weights length {} != total_draws {}", lw.len(), total_draws));
        }
    }
    if let Some(diag) = diagnostics_json {
        if diag.len() > MAX_DIAGNOSTICS_JSON_BYTES {
            return Err(format!(
                "diagnostics_json length {} exceeds {}",
                diag.len(),
                MAX_DIAGNOSTICS_JSON_BYTES
            ));
        }
    }

    let mut flags = 0u32;
    if log_weights.is_some() {
        flags |= APPROX_V2_FLAG_HAS_LOG_WEIGHTS;
    }
    if diagnostics_json.is_some() {
        flags |= APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
    }

    let diag_bytes = diagnostics_json.map_or(0, |d| 4 + d.len());
    let lw_bytes = log_weights.map_or(0, |lw| lw.len() * 8);
    let mut out = Vec::with_capacity(16 + draws.len() * 8 + lw_bytes + diag_bytes);
    out.extend_from_slice(&n_chains.to_le_bytes());
    out.extend_from_slice(&draws_per_chain.to_le_bytes());
    out.extend_from_slice(&dim.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    for &v in draws {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(lw) = log_weights {
        for &v in lw {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(diag) = diagnostics_json {
        out.extend_from_slice(&(diag.len() as u32).to_le_bytes());
        out.extend_from_slice(diag.as_bytes());
    }
    Ok(out)
}

/// Encode an honest abstention `TAG_RESP_APPROX_V2_BIN` payload.
pub fn encode_approx_v2_abstain(
    reason: &str,
    diagnostics_json: Option<&str>,
) -> Result<Vec<u8>, String> {
    if reason.len() > MAX_ABSTAIN_REASON_BYTES {
        return Err(format!(
            "abstain_reason length {} exceeds {}",
            reason.len(),
            MAX_ABSTAIN_REASON_BYTES
        ));
    }
    if let Some(diag) = diagnostics_json {
        if diag.len() > MAX_DIAGNOSTICS_JSON_BYTES {
            return Err(format!(
                "diagnostics_json length {} exceeds {}",
                diag.len(),
                MAX_DIAGNOSTICS_JSON_BYTES
            ));
        }
    }

    let mut flags = APPROX_V2_FLAG_ABSTAIN;
    if diagnostics_json.is_some() {
        flags |= APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
    }
    let diag_bytes = diagnostics_json.map_or(0, |d| 4 + d.len());
    let mut out = Vec::with_capacity(16 + 4 + reason.len() + diag_bytes);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(reason.len() as u32).to_le_bytes());
    out.extend_from_slice(reason.as_bytes());
    if let Some(diag) = diagnostics_json {
        out.extend_from_slice(&(diag.len() as u32).to_le_bytes());
        out.extend_from_slice(diag.as_bytes());
    }
    Ok(out)
}

fn read_u32_le(payload: &[u8], off: &mut usize, label: &str) -> Result<u32, String> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| format!("{label}: offset overflow"))?;
    if end > payload.len() {
        return Err(format!(
            "{label}: truncated u32 at offset {} of {}",
            *off,
            payload.len()
        ));
    }
    let val = u32::from_le_bytes(payload[*off..end].try_into().unwrap());
    *off = end;
    Ok(val)
}

fn read_utf8_len_prefixed(
    payload: &[u8],
    off: &mut usize,
    max_len: usize,
    label: &str,
) -> Result<String, String> {
    let len = read_u32_le(payload, off, label)? as usize;
    if len > max_len {
        return Err(format!("{label} length {len} exceeds {max_len}"));
    }
    let end = off
        .checked_add(len)
        .ok_or_else(|| format!("{label}: length overflow"))?;
    if end > payload.len() {
        return Err(format!(
            "{label}: truncated payload (need {end}, have {})",
            payload.len()
        ));
    }
    let s = std::str::from_utf8(&payload[*off..end])
        .map_err(|e| format!("{label} is not valid UTF-8: {e}"))?
        .to_string();
    *off = end;
    Ok(s)
}

/// Decode `TAG_RESP_APPROX_V2_BIN` payload (`<IIII` + body).
pub fn decode_approx_v2_result(
    payload: &[u8],
    dim: usize,
    max_draws: usize,
) -> Result<ApproxV2Result, String> {
    if payload.len() < 16 {
        return Err(format!(
            "v2 result frame is {} bytes, shorter than 16-byte header",
            payload.len()
        ));
    }
    let n_chains = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let draws_per_chain = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let got_dim = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(payload[12..16].try_into().unwrap());

    if flags & !APPROX_V2_ALL_FLAGS != 0 {
        return Err(format!("unknown v2 result flags: 0x{flags:x}"));
    }

    let mut off = 16usize;

    if flags & APPROX_V2_FLAG_ABSTAIN != 0 {
        if flags & APPROX_V2_FLAG_HAS_LOG_WEIGHTS != 0 {
            return Err("abstain v2 result cannot set APPROX_V2_FLAG_HAS_LOG_WEIGHTS".to_string());
        }
        if n_chains != 0 || draws_per_chain != 0 {
            return Err(format!(
                "abstain v2 result must have n_chains=0 and draws_per_chain=0, got ({n_chains}, {draws_per_chain})"
            ));
        }
        if got_dim != 0 && got_dim != dim {
            return Err(format!(
                "abstain v2 result has dim {got_dim}, expected 0 or {dim}"
            ));
        }
        let reason = read_utf8_len_prefixed(
            payload,
            &mut off,
            MAX_ABSTAIN_REASON_BYTES,
            "abstain_reason",
        )?;
        let diagnostics_json = if flags & APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON != 0 {
            Some(read_utf8_len_prefixed(
                payload,
                &mut off,
                MAX_DIAGNOSTICS_JSON_BYTES,
                "diagnostics_json",
            )?)
        } else {
            None
        };
        if off != payload.len() {
            return Err(format!(
                "abstain v2 result frame is {} bytes, expected {off}",
                payload.len()
            ));
        }
        return Ok(ApproxV2Result {
            n_chains: 0,
            draws_per_chain: 0,
            dim,
            draws: Vec::new(),
            log_weights: None,
            abstained: true,
            abstain_reason: Some(reason),
            diagnostics_json,
        });
    }

    if n_chains < 1 || draws_per_chain < 1 {
        return Err(format!(
            "v2 result requires n_chains >= 1 and draws_per_chain >= 1, got ({n_chains}, {draws_per_chain})"
        ));
    }
    if got_dim != dim {
        return Err(format!("draws have dim {got_dim}, target has {dim}"));
    }
    let total_draws = n_chains
        .checked_mul(draws_per_chain)
        .ok_or_else(|| "total_draws overflow".to_string())?;
    if total_draws < 2 || total_draws > max_draws {
        return Err(format!(
            "total draw count C*N={total_draws} outside [2, {max_draws}]"
        ));
    }

    let draws_bytes = total_draws
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| "draws byte length overflow".to_string())?;
    let draws_end = off
        .checked_add(draws_bytes)
        .ok_or_else(|| "draws end offset overflow".to_string())?;
    if draws_end > payload.len() {
        return Err(format!(
            "v2 result frame truncated in draws: need {draws_end}, have {}",
            payload.len()
        ));
    }
    let mut draws = Vec::with_capacity(total_draws * dim);
    for chunk in payload[off..draws_end].chunks_exact(8) {
        let v = f64::from_le_bytes(chunk.try_into().unwrap());
        if !v.is_finite() {
            return Err("draws contain non-finite value".to_string());
        }
        draws.push(v);
    }
    off = draws_end;

    let log_weights = if flags & APPROX_V2_FLAG_HAS_LOG_WEIGHTS != 0 {
        let lw_bytes = total_draws
            .checked_mul(8)
            .ok_or_else(|| "log_weights byte length overflow".to_string())?;
        let lw_end = off
            .checked_add(lw_bytes)
            .ok_or_else(|| "log_weights end offset overflow".to_string())?;
        if lw_end > payload.len() {
            return Err(format!(
                "v2 result frame truncated in log_weights: need {lw_end}, have {}",
                payload.len()
            ));
        }
        let mut lw = Vec::with_capacity(total_draws);
        let mut any_finite = false;
        for chunk in payload[off..lw_end].chunks_exact(8) {
            let v = f64::from_le_bytes(chunk.try_into().unwrap());
            if v.is_nan() || (v.is_infinite() && v.is_sign_positive()) {
                return Err("log_weights contain NaN or +inf".to_string());
            }
            if v.is_finite() {
                any_finite = true;
            }
            lw.push(v);
        }
        if !any_finite {
            return Err("log_weights have no finite entries".to_string());
        }
        off = lw_end;
        Some(lw)
    } else {
        None
    };

    let diagnostics_json = if flags & APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON != 0 {
        Some(read_utf8_len_prefixed(
            payload,
            &mut off,
            MAX_DIAGNOSTICS_JSON_BYTES,
            "diagnostics_json",
        )?)
    } else {
        None
    };

    if off != payload.len() {
        return Err(format!(
            "v2 result frame is {} bytes, expected {off}",
            payload.len()
        ));
    }

    Ok(ApproxV2Result {
        n_chains,
        draws_per_chain,
        dim,
        draws,
        log_weights,
        abstained: false,
        abstain_reason: None,
        diagnostics_json,
    })
}

pub fn copy_f64_slice_from_bytes(payload: &[u8], out: &mut [f64]) {
    let n = (payload.len() / 8).min(out.len());
    #[cfg(target_endian = "little")]
    {
        if n > 0 {
            // SAFETY: `payload` and `out` do not overlap, `n * 8 <= payload.len()`, and target
            // endianness is little-endian. `copy_nonoverlapping` handles unaligned byte slices.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    payload.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    n * std::mem::size_of::<f64>(),
                );
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (dst, chunk) in out[..n].iter_mut().zip(payload.chunks_exact(8)) {
            *dst = f64::from_le_bytes(chunk.try_into().unwrap());
        }
    }
}

pub fn f64_slice_from_bytes(payload: &[u8]) -> Vec<f64> {
    let n = payload.len() / 8;
    let mut out = vec![0.0; n];
    copy_f64_slice_from_bytes(payload, &mut out);
    out
}

pub fn bytes_from_f64_slice(vals: &[f64]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(vals);
        // SAFETY: `f64` has no padding bytes, `vals` is valid for `vals.len()` elements,
        // and target endianness matches little-endian wire encoding.
        let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), byte_len) };
        raw.to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_frames_share_the_data_frame_cap() {
        for tag in [TAG_OP_DENSITY_BATCH, TAG_OP_GRAD_BATCH, TAG_VAL_DENSITY_BATCH, TAG_VAL_GRAD_BATCH] {
            assert_eq!(tag_limit(tag), MAX_FRAME_BYTES);
        }
        // ~600 rows of a 612-D target: the request that 1 MiB used to refuse.
        assert!(600 * 612 * 8 <= tag_limit(TAG_OP_GRAD_BATCH));
        assert_eq!(tag_limit(TAG_OP_GRAD), MAX_CONTROL_FRAME_BYTES);
    }

    #[test]
    fn f64_bytes_roundtrip_special_bit_patterns() {
        let vals = [
            0.0_f64,
            -0.0_f64,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1), // smallest positive subnormal
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0042), // quiet NaN payload
        ];
        let bytes = bytes_from_f64_slice(&vals);
        assert_eq!(bytes.len(), vals.len() * 8);
        let decoded = f64_slice_from_bytes(&bytes);
        assert_eq!(decoded.len(), vals.len());
        for (a, b) in vals.iter().zip(&decoded) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // Unaligned byte slice roundtrip via copy_f64_slice_from_bytes
        let mut padded = vec![0xAAu8];
        padded.extend_from_slice(&bytes);
        let mut out = vec![0.0_f64; vals.len()];
        copy_f64_slice_from_bytes(&padded[1..], &mut out);
        for (a, b) in vals.iter().zip(&out) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn framing_rejects_truncated_and_oversized_and_handles_short_reads() {
        use std::thread;

        // 1. Clean EOF -> PeerClosed
        {
            let (mut a, b) = UnixStream::pair().unwrap();
            drop(b);
            assert!(matches!(recv_frame(&mut a, None), Err(WireError::PeerClosed)));
        }

        // 2. Truncated header (2 bytes) -> Truncated
        {
            let (mut a, mut b) = UnixStream::pair().unwrap();
            b.write_all(&[TAG_OP_GRAD, 0x10]).unwrap();
            drop(b);
            assert!(matches!(recv_frame(&mut a, None), Err(WireError::Truncated(_))));
        }

        // 3. Truncated payload -> Truncated
        {
            let (mut a, mut b) = UnixStream::pair().unwrap();
            let mut hdr = [0u8; 5];
            hdr[0] = TAG_OP_GRAD;
            hdr[1..5].copy_from_slice(&(16u32).to_le_bytes());
            b.write_all(&hdr).unwrap();
            b.write_all(&[1u8; 5]).unwrap();
            drop(b);
            assert!(matches!(recv_frame(&mut a, None), Err(WireError::Truncated(_))));
        }

        // 4. Oversized frame -> FrameTooLarge
        {
            let (mut a, mut b) = UnixStream::pair().unwrap();
            let mut hdr = [0u8; 5];
            hdr[0] = TAG_OP_GRAD; // limit = 1 MiB
            hdr[1..5].copy_from_slice(&((MAX_CONTROL_FRAME_BYTES as u32) + 1).to_le_bytes());
            b.write_all(&hdr).unwrap();
            drop(b);
            assert!(matches!(
                recv_frame(&mut a, None),
                Err(WireError::FrameTooLarge(_))
            ));
        }

        // 5. Partial 1-byte short reads + empty payload + FramedStream pipelining
        {
            let (a, mut b) = UnixStream::pair().unwrap();
            let writer = thread::spawn(move || {
                // Frame 1: empty payload written 1 byte at a time
                let f1 = [TAG_CMD_QUIT, 0, 0, 0, 0];
                for &byte in &f1 {
                    b.write_all(&[byte]).unwrap();
                    thread::yield_now();
                }
                // Frame 2 + Frame 3 pipelined in a single write
                let mut pipe = Vec::new();
                pipe.push(TAG_VAL_DENSITY);
                pipe.extend_from_slice(&(8u32).to_le_bytes());
                pipe.extend_from_slice(&(-3.5_f64).to_le_bytes());
                pipe.push(TAG_ERR_BUDGET);
                pipe.extend_from_slice(&(4u32).to_le_bytes());
                pipe.extend_from_slice(b"done");
                b.write_all(&pipe).unwrap();
            });
            let mut fs = FramedStream::new(a);
            let mut scratch = Vec::new();
            assert_eq!(fs.recv_frame_into(&mut scratch, None).unwrap(), TAG_CMD_QUIT);
            assert!(scratch.is_empty());
            assert_eq!(
                fs.recv_frame_into(&mut scratch, None).unwrap(),
                TAG_VAL_DENSITY
            );
            assert_eq!(f64_slice_from_bytes(&scratch), vec![-3.5_f64]);
            assert_eq!(
                fs.recv_frame_into(&mut scratch, None).unwrap(),
                TAG_ERR_BUDGET
            );
            assert_eq!(scratch, b"done");
            writer.join().unwrap();
        }

        // 6. Deadline hit + deadline transition Some(dl) -> None
        {
            let (mut a, _b) = UnixStream::pair().unwrap();
            let dl = Instant::now() + Duration::from_millis(25);
            assert!(matches!(
                recv_frame(&mut a, Some(dl)),
                Err(WireError::DeadlineHit)
            ));
            // Transitioning back to None must clear SO_RCVTIMEO and receive a subsequent frame.
            let mut b = _b;
            let t = thread::spawn(move || {
                thread::sleep(Duration::from_millis(40));
                send_frame(&mut b, TAG_CMD_QUIT, &[], None).unwrap();
            });
            let (tag, payload) = recv_frame(&mut a, None).unwrap();
            assert_eq!(tag, TAG_CMD_QUIT);
            assert!(payload.is_empty());
            t.join().unwrap();
        }
    }
}
