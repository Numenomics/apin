//! Exact framed AF_UNIX binary socket protocol matching `harness/v2_ipc.py`.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

pub const TAG_HANDSHAKE_READY: u8 = 2;
pub const TAG_WORKER_CONFINED: u8 = 3;
pub const TAG_CMD_QUIT: u8 = 5;
pub const TAG_CMD_APPROXIMATE: u8 = 6;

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

pub fn tag_limit(tag: u8) -> usize {
    match tag {
        TAG_RESP_APPROX_BIN => MAX_FRAME_BYTES,
        TAG_VAL_GRAD_BATCH => 2 * MAX_CONTROL_FRAME_BYTES,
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

fn remaining(deadline: Option<Instant>) -> Result<Option<Duration>, WireError> {
    match deadline {
        None => Ok(None),
        Some(dl) => {
            let now = Instant::now();
            if now >= dl {
                Err(WireError::DeadlineHit)
            } else {
                Ok(Some(dl.duration_since(now)))
            }
        }
    }
}

fn send_all(stream: &mut UnixStream, data: &[u8], deadline: Option<Instant>) -> Result<(), WireError> {
    let mut off = 0;
    while off < data.len() {
        let rem = remaining(deadline)?;
        stream.set_write_timeout(rem).map_err(WireError::Io)?;
        match stream.write(&data[off..]) {
            Ok(0) => return Err(WireError::PeerClosed),
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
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
    let mut got = 0;
    while got < buf.len() {
        let rem = remaining(deadline)?;
        stream.set_read_timeout(rem).map_err(WireError::Io)?;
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
    // Send header + payload in one buffer when small to avoid extra syscall.
    if payload.len() <= 65536 {
        let mut msg = Vec::with_capacity(5 + payload.len());
        msg.extend_from_slice(&hdr);
        msg.extend_from_slice(payload);
        send_all(stream, &msg, deadline)
    } else {
        send_all(stream, &hdr, deadline)?;
        send_all(stream, payload, deadline)
    }
}

pub fn recv_frame(stream: &mut UnixStream, deadline: Option<Instant>) -> Result<(u8, Vec<u8>), WireError> {
    let mut first = [0u8; 1];
    recv_exact(stream, &mut first, deadline)?;
    let tag = first[0];
    let mut len_bytes = [0u8; 4];
    recv_exact(stream, &mut len_bytes, deadline).map_err(|e| match e {
        WireError::PeerClosed => WireError::Truncated("eof in frame length".to_string()),
        other => other,
    })?;
    let length = u32::from_le_bytes(len_bytes) as usize;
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

pub fn f64_slice_from_bytes(payload: &[u8]) -> Vec<f64> {
    payload
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn bytes_from_f64_slice(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
