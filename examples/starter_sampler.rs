//! Starter Frontier sampler in Rust (single file, `std` only): batched, diagonally preconditioned
//! MALA over parallel chains plus occasional global independence jumps, the same algorithm as
//! `examples/starter_sampler.py`.
//!
//! Try it:   uv run apin bench examples/starter_sampler.rs --board frontier
//! The evaluator compiles it with `rustc --edition 2021 -O` (no crates) and runs it as
//! `<binary> <fd> <dim>` under `apin-broker`, talking the framed binary protocol on socket `fd`:
//! frame = tag u8 | len u32 LE | payload; all numbers little-endian.

use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

const TAG_HANDSHAKE_READY: u8 = 2;
const TAG_WORKER_CONFINED: u8 = 3;
const TAG_CMD_APPROXIMATE: u8 = 6; // payload: max_draws u64, max_evals u64, max_seconds f64, seed u64
const TAG_OP_GRAD_BATCH: u8 = 15; // payload: n*dim f64
const TAG_VAL_GRAD_BATCH: u8 = 25; // payload: n log-densities, then n*dim gradients
const TAG_RESP_ERR: u8 = 31;
const TAG_RESP_APPROX_BIN: u8 = 33; // payload: n u32, dim u32, has_log_weights u32, n*dim f64

const N_CHAINS: usize = 16;
const JUMP_EVERY: usize = 4; // every 4th step is a global jump

struct Oracle { s: UnixStream, d: usize, evals_left: usize }

impl Oracle {
    fn send(&mut self, tag: u8, payload: &[u8]) -> std::io::Result<()> {
        let mut frame = Vec::with_capacity(5 + payload.len());
        frame.push(tag);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        self.s.write_all(&frame)
    }
    fn recv(&mut self) -> std::io::Result<(u8, Vec<u8>)> {
        let mut hdr = [0u8; 5];
        self.s.read_exact(&mut hdr)?;
        let mut payload = vec![0u8; u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize];
        self.s.read_exact(&mut payload)?;
        Ok((hdr[0], payload))
    }
    /// Log density and gradient at every row of `x` (n rows of dim d), in one round trip.
    fn grad_batch(&mut self, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = x.len() / self.d;
        self.evals_left = self.evals_left.checked_sub(n).ok_or("out of evaluations")?;
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.send(TAG_OP_GRAD_BATCH, &bytes).map_err(|e| e.to_string())?;
        let (tag, p) = self.recv().map_err(|e| e.to_string())?;
        if tag != TAG_VAL_GRAD_BATCH {
            return Err(format!("oracle error {tag}: {}", String::from_utf8_lossy(&p)));
        }
        let v: Vec<f64> = p.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        Ok((v[..n].to_vec(), v[n..].to_vec()))
    }
}

/// SplitMix64 + Box-Muller.
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

fn sample(o: &mut Oracle, max_draws: usize, deadline: Option<Instant>, rng: &mut Rng) -> Result<Vec<f64>, String> {
    let (d, n) = (o.d, N_CHAINS);
    // Spend at most ~40% of the evaluation budget; 40% of the iterations are warmup.
    let n_iter = (o.evals_left * 2 / 5 / n).clamp(10, 3000);
    let n_warm = n_iter * 2 / 5;
    let mut x: Vec<f64> = (0..n * d).map(|_| 2.0 * rng.normal()).collect(); // overdispersed starts
    let (mut lp, mut g) = o.grad_batch(&x)?;
    let (mut center, mut scale) = (vec![0.0; d], vec![1.0; d]); // diagonal metric
    let mut step = vec![0.5 / (d as f64).sqrt(); n];
    let mut samples: Vec<f64> = Vec::new();

    for it in 1..=n_iter {
        if deadline.is_some_and(|end| Instant::now() > end) { break; }
        let jump = it % JUMP_EVERY == 0;
        // Proposal y and log q(x|y) - log q(y|x) up to the terms that need the new gradient.
        let mut y = vec![0.0; n * d];
        let mut log_q = vec![0.0; n];
        for c in 0..n {
            let h = step[c];
            for j in 0..d {
                let k = c * d + j;
                if jump { // independence proposal from a broad Gaussian around the chains
                    let s = 1.5 * scale[j];
                    y[k] = center[j] + s * rng.normal();
                    log_q[c] += 0.5 * (((y[k] - center[j]) / s).powi(2) - ((x[k] - center[j]) / s).powi(2));
                } else { // preconditioned Langevin step
                    let hj = h * scale[j];
                    let e = rng.normal();
                    y[k] = x[k] + 0.5 * hj * hj * g[k] + hj * e;
                    log_q[c] += 0.5 * e * e;
                }
            }
        }
        let (lp_y, g_y) = o.grad_batch(&y)?;
        for c in 0..n {
            let mut log_a = lp_y[c] - lp[c] + log_q[c];
            if !jump {
                for j in 0..d {
                    let (k, hj) = (c * d + j, step[c] * scale[j]);
                    log_a -= 0.5 * ((x[k] - y[k] - 0.5 * hj * hj * g_y[k]) / hj).powi(2);
                }
            }
            let accept = lp_y[c].is_finite() && rng.uniform().ln() < log_a;
            if accept {
                x[c * d..(c + 1) * d].copy_from_slice(&y[c * d..(c + 1) * d]);
                g[c * d..(c + 1) * d].copy_from_slice(&g_y[c * d..(c + 1) * d]);
                lp[c] = lp_y[c];
            }
            if !jump && it <= n_warm { // Robbins-Monro toward 57% acceptance
                step[c] *= ((accept as u8 as f64 - 0.57) / (it as f64).sqrt()).exp();
            }
        }
        if it <= n_warm && it % 25 == 0 { // pooled per-coordinate mean and sd across chains
            for j in 0..d {
                let m = (0..n).map(|c| x[c * d + j]).sum::<f64>() / n as f64;
                let v = (0..n).map(|c| (x[c * d + j] - m).powi(2)).sum::<f64>() / n as f64;
                center[j] = m;
                scale[j] = v.clamp(1e-6, 1e6).sqrt();
            }
        }
        if it > n_warm { samples.extend_from_slice(&x); }
    }
    if samples.is_empty() { samples = x; }
    let rows = samples.len() / d;
    let keep = max_draws.min(rows);
    Ok((0..keep)
        .flat_map(|i| { let r = i * (rows - 1) / (keep - 1).max(1); samples[r * d..(r + 1) * d].to_vec() })
        .collect())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let fd: i32 = args[1].parse().expect("fd");
    let d: usize = args[2].parse().expect("dim");
    let mut o = Oracle { s: unsafe { UnixStream::from_raw_fd(fd) }, d, evals_left: 0 };
    if std::env::var("APIN_PRECONFINED").as_deref() != Ok("1") {
        let _ = o.send(TAG_WORKER_CONFINED, br#"{"active":false,"native":true}"#);
    }
    if o.send(TAG_HANDSHAKE_READY, br#"{"requires":["grad"]}"#).is_err() { return; }
    let Ok((TAG_CMD_APPROXIMATE, cmd)) = o.recv() else { return };
    let field = |i: usize| <[u8; 8]>::try_from(&cmd[8 * i..8 * i + 8]).unwrap();
    let max_draws = u64::from_le_bytes(field(0)) as usize;
    o.evals_left = match u64::from_le_bytes(field(1)) {
        0 => 100_000, // Natural schedule when the broker only meters evaluations.
        limit => limit as usize,
    };
    let max_seconds = f64::from_le_bytes(field(2));
    let mut rng = Rng(u64::from_le_bytes(field(3)));
    let deadline = (max_seconds.is_finite() && max_seconds > 0.0)
        .then(|| Instant::now() + Duration::from_secs_f64(0.6 * max_seconds));

    match sample(&mut o, max_draws, deadline, &mut rng) {
        Ok(draws) => {
            let mut out = Vec::with_capacity(12 + 8 * draws.len());
            for h in [(draws.len() / d) as u32, d as u32, 0] { out.extend_from_slice(&h.to_le_bytes()); }
            out.extend(draws.iter().flat_map(|v| v.to_le_bytes()));
            let _ = o.send(TAG_RESP_APPROX_BIN, &out);
            let _ = o.recv(); // TAG_CMD_QUIT
        }
        Err(e) => { let _ = o.send(TAG_RESP_ERR, e.as_bytes()); }
    }
}
