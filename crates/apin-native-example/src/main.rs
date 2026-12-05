//! Minimal native Rust HMC worker speaking the apin v3 AF_UNIX binary socket protocol.
//!
//! Proves true multi-language execution end-to-end: a compiled Rust binary communicates
//! directly with `apin-broker` (or Python `v2_ipc`) over the inherited Unix socket FD,
//! running adaptive HMC with diagonal mass-matrix warmup and returning posterior draws.
//!
//! Usage: `apin-native-example <fd> <dim>`

use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;

const TAG_HANDSHAKE_READY: u8 = 2;
const TAG_WORKER_CONFINED: u8 = 3;
const TAG_CMD_APPROXIMATE: u8 = 6;
const TAG_OP_GRAD: u8 = 11;
const TAG_VAL_GRAD: u8 = 21;
const TAG_RESP_ERR: u8 = 31;
const TAG_RESP_APPROX_BIN: u8 = 33;

fn send_frame(stream: &mut UnixStream, tag: u8, payload: &[u8]) -> std::io::Result<()> {
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr)?;
    stream.write_all(payload)
}

fn recv_frame(stream: &mut UnixStream) -> std::io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = hdr[0];
    let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload)?;
    }
    Ok((tag, payload))
}

/// Fast deterministic SplitMix64 + Box-Muller PRNG (zero external dependencies).
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform01(&mut self) -> f64 {
        // (0, 1) open interval for safe log()
        let v = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        v.clamp(1e-15, 1.0 - 1e-15)
    }

    fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.uniform01();
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

fn oracle_grad(stream: &mut UnixStream, q: &[f64]) -> Result<(f64, Vec<f64>), String> {
    let mut payload = Vec::with_capacity(q.len() * 8);
    for &x in q {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    send_frame(stream, TAG_OP_GRAD, &payload).map_err(|e| format!("send grad: {e}"))?;
    let (tag, resp) = recv_frame(stream).map_err(|e| format!("recv grad: {e}"))?;
    if tag != TAG_VAL_GRAD {
        let msg = String::from_utf8_lossy(&resp);
        return Err(format!("oracle error tag={tag}: {msg}"));
    }
    if resp.len() != (1 + q.len()) * 8 {
        return Err(format!("unexpected grad reply len {}", resp.len()));
    }
    let lp = f64::from_le_bytes(resp[0..8].try_into().unwrap());
    let mut grad = Vec::with_capacity(q.len());
    for chunk in resp[8..].chunks_exact(8) {
        grad.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok((lp, grad))
}

fn hmc_step(
    stream: &mut UnixStream,
    q: &mut Vec<f64>,
    lp: &mut f64,
    grad: &mut Vec<f64>,
    inv_mass: &[f64],
    eps: f64,
    n_leapfrog: usize,
    rng: &mut Rng,
) -> Result<bool, String> {
    let d = q.len();
    let mut p: Vec<f64> = (0..d).map(|j| rng.normal() / inv_mass[j].sqrt()).collect();
    let k0: f64 = p.iter().zip(inv_mass).map(|(pi, &mi)| 0.5 * mi * pi * pi).sum();

    let mut q_new = q.clone();
    let mut g_new = grad.clone();
    let mut lp_new = *lp;

    for j in 0..d {
        p[j] += 0.5 * eps * grad[j];
    }
    for step in 0..n_leapfrog {
        for j in 0..d {
            q_new[j] += eps * inv_mass[j] * p[j];
        }
        let (l, g) = oracle_grad(stream, &q_new)?;
        if !l.is_finite() || !g.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
        lp_new = l;
        g_new = g;
        if step + 1 != n_leapfrog {
            for j in 0..d {
                p[j] += eps * g_new[j];
            }
        }
    }
    for j in 0..d {
        p[j] += 0.5 * eps * g_new[j];
    }

    let k1: f64 = p.iter().zip(inv_mass).map(|(pi, &mi)| 0.5 * mi * pi * pi).sum();
    let log_alpha = (lp_new - k1) - (*lp - k0);
    if log_alpha.is_finite() && rng.uniform01().ln() < log_alpha.min(0.0) {
        *q = q_new;
        *lp = lp_new;
        *grad = g_new;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: apin-native-example <fd> <dim>");
        std::process::exit(2);
    }
    let fd: i32 = args[1].parse().expect("invalid fd");
    let dim: usize = args[2].parse().expect("invalid dim");
    let mut stream = unsafe { UnixStream::from_raw_fd(fd) };

    // Announce ready (native worker declares ["grad"]).
    // When launched via the trusted OS-confinement launcher (`APIN_PRECONFINED=1`),
    // the launcher already sent `TAG_WORKER_CONFINED` before `execv`ing this binary.
    if std::env::var("APIN_PRECONFINED").as_deref() != Ok("1") {
        let _ = send_frame(&mut stream, TAG_WORKER_CONFINED, br#"{"active":false,"native":true}"#);
    }
    if send_frame(&mut stream, TAG_HANDSHAKE_READY, br#"{"requires":["grad"]}"#).is_err() {
        return;
    }

    let (tag, payload) = match recv_frame(&mut stream) {
        Ok(f) => f,
        Err(_) => return,
    };
    if tag != TAG_CMD_APPROXIMATE || payload.len() != 32 {
        let _ = send_frame(&mut stream, TAG_RESP_ERR, b"expected TAG_CMD_APPROXIMATE");
        return;
    }

    let max_draws = u64::from_le_bytes(payload[0..8].try_into().unwrap()) as usize;
    let max_evals = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
    let seed = u64::from_le_bytes(payload[24..32].try_into().unwrap());
    let mut rng = Rng::new(seed);

    let n_leapfrog = 6usize;
    let target_draws = max_draws.min(800).max(2);
    let max_steps_allowed = (max_evals.saturating_sub(20)) / n_leapfrog.max(1);
    let n_warmup = 200usize.min(max_steps_allowed / 3).max(10);
    let n_draws = target_draws.min(max_steps_allowed.saturating_sub(n_warmup)).max(2);

    // Initialize at a finite point
    let mut q: Vec<f64> = (0..dim).map(|_| rng.normal() * 0.5).collect();
    let (mut lp, mut grad) = match oracle_grad(&mut stream, &q) {
        Ok(v) => v,
        Err(e) => {
            let _ = send_frame(&mut stream, TAG_RESP_ERR, e.as_bytes());
            return;
        }
    };
    for _ in 0..40 {
        if lp.is_finite() && grad.iter().all(|v| v.is_finite()) {
            break;
        }
        q = (0..dim).map(|_| rng.normal() * 0.2).collect();
        if let Ok((l, g)) = oracle_grad(&mut stream, &q) {
            lp = l;
            grad = g;
        }
    }

    let mut eps = 0.25f64;
    let mut inv_mass = vec![1.0f64; dim];
    let mut warmup_hist: Vec<Vec<f64>> = Vec::with_capacity(n_warmup);
    let half_w = n_warmup / 2;

    for t in 0..n_warmup {
        let eps_t = eps * (0.85 + 0.30 * rng.uniform01());
        let acc = match hmc_step(&mut stream, &mut q, &mut lp, &mut grad, &inv_mass, eps_t, n_leapfrog, &mut rng) {
            Ok(a) => a,
            Err(_) => break,
        };
        warmup_hist.push(q.clone());
        let rate = 0.08 / ((t as f64) + 4.0).sqrt();
        eps = (eps * (rate * ((if acc { 1.0 } else { 0.0 }) - 0.70)).exp()).clamp(0.02, 0.8);
        if t == half_w && half_w >= 30 {
            let start = half_w / 4;
            let count = (warmup_hist.len() - start) as f64;
            if count > 2.0 {
                for j in 0..dim {
                    let mean: f64 = warmup_hist[start..].iter().map(|v| v[j]).sum::<f64>() / count;
                    let var: f64 = warmup_hist[start..].iter().map(|v| (v[j] - mean).powi(2)).sum::<f64>() / count;
                    inv_mass[j] = var.clamp(0.05, 20.0);
                }
            }
        }
    }

    let mut draws: Vec<f64> = Vec::with_capacity(n_draws * dim);
    let mut collected = 0usize;
    for _ in 0..n_draws {
        let eps_i = eps * (0.85 + 0.30 * rng.uniform01());
        if hmc_step(&mut stream, &mut q, &mut lp, &mut grad, &inv_mass, eps_i, n_leapfrog, &mut rng).is_err() {
            break;
        }
        draws.extend_from_slice(&q);
        collected += 1;
    }

    if collected < 2 {
        let _ = send_frame(&mut stream, TAG_RESP_ERR, b"insufficient draws collected");
        return;
    }

    let mut resp = Vec::with_capacity(12 + draws.len() * 8);
    resp.extend_from_slice(&(collected as u32).to_le_bytes());
    resp.extend_from_slice(&(dim as u32).to_le_bytes());
    resp.extend_from_slice(&0u32.to_le_bytes());
    for &v in &draws {
        resp.extend_from_slice(&v.to_le_bytes());
    }
    let _ = send_frame(&mut stream, TAG_RESP_APPROX_BIN, &resp);
    let _ = recv_frame(&mut stream); // optional TAG_CMD_QUIT
}
