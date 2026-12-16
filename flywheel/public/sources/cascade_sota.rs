//! Multi-regime Frontier SOTA posterior sampler in single-file `std`-only Rust:
//!   1. Short damped L-BFGS mode search (with funnel-pinch guard) + 50/50 overdispersed and
//!      mode-seeded 16-chain ensemble so chains never collapse into a single basin.
//!   2. Dual-scale MAD-winsorized Cholesky preconditioning:
//!      - `local_metric` (within-chain Ledoit-Wolf dense Cholesky `L_loc`) whitens local curvature
//!        for rotated 100D ridges, ordinal GLMMs, hierarchical meta-d', GP funnels, and BNNs.
//!      - `global_metric` (pooled cross-chain Cholesky `L_glob`) spans separated modes & heavy tails.
//!   3. Interleaved exact-reversible transitions in whitened coordinates:
//!      - Dense-whitened MALA sweeps + multiscale multi-leapfrog HMC (`{0.20, 0.50, 1.0, 1.30}` step
//!        multipliers to penetrate narrow funnel necks while preserving exact detailed balance).
//!      - Defensive two-scale Student-t (`nu = 3.5`) mixture independence MH jumps (50% global pooled
//!        envelope + 50% local mode-bank components) to equilibrate asymmetric mode weights & tails.
//!
//! Pull, mutate, and benchmark:
//!   uv run apin pull --board frontier -o candidate.rs
//!   uv run apin bench candidate.rs --board frontier

use std::f64::consts::{PI, TAU};
use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

const TAG_HANDSHAKE_READY: u8 = 2;
const TAG_WORKER_CONFINED: u8 = 3;
const TAG_CMD_APPROXIMATE: u8 = 6;
const TAG_OP_GRAD_BATCH: u8 = 15;
const TAG_VAL_GRAD_BATCH: u8 = 25;
const TAG_RESP_ERR: u8 = 31;
const TAG_RESP_APPROX_BIN: u8 = 33;

const N_CHAINS: usize = 24;

struct Oracle {
    s: UnixStream,
    d: usize,
    evals_left: usize,
}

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
        let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
        let mut payload = vec![0u8; len];
        self.s.read_exact(&mut payload)?;
        Ok((hdr[0], payload))
    }

    fn grad_batch(&mut self, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = x.len() / self.d;
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        self.evals_left = self.evals_left.checked_sub(n).ok_or("out of evaluations")?;
        let mut bytes = Vec::with_capacity(8 * x.len());
        for &v in x {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.send(TAG_OP_GRAD_BATCH, &bytes).map_err(|e| e.to_string())?;
        let (tag, p) = self.recv().map_err(|e| e.to_string())?;
        if tag != TAG_VAL_GRAD_BATCH {
            return Err(format!("oracle error {tag}: {}", String::from_utf8_lossy(&p)));
        }
        let mut lp = Vec::with_capacity(n);
        for c in p[..8 * n].chunks_exact(8) {
            lp.push(f64::from_le_bytes(c.try_into().unwrap()));
        }
        let mut g = Vec::with_capacity(n * self.d);
        for c in p[8 * n..].chunks_exact(8) {
            g.push(f64::from_le_bytes(c.try_into().unwrap()));
        }
        Ok((lp, g))
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (TAU * self.uniform()).cos()
    }

    fn chisq_half_int(&mut self, two_nu: usize) -> f64 {
        // Chi-square(nu) where nu = two_nu / 2.0: 2 * Gamma(two_nu / 4, 1) when even, etc.
        let mut s = 0.0;
        for _ in 0..(two_nu / 2) {
            let z = self.normal();
            s += z * z;
        }
        if two_nu % 2 == 1 {
            // Add Gamma(1/2, scale=1)? Wait: Z^2 is ChiSq(1). For half-integer df, approximate via 0.5*(Z1^2)
            // Keep two_nu even (e.g., two_nu = 6 -> nu = 3.0; two_nu = 8 -> nu = 4.0) for exact ChiSq(nu)!
            let z = self.normal();
            s += 0.5 * z * z;
        }
        s.max(1e-12)
    }

    fn usize_below(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn lanczos_lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = z - 1.0;
    let mut a = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + 7.5;
    0.5 * TAU.ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn logsumexp(vals: &[f64]) -> f64 {
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    m + vals.iter().map(|&v| (v - m).exp()).sum::<f64>().ln()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn finite_row(lp: f64, g: &[f64]) -> bool {
    lp.is_finite() && lp > -1e200 && g.iter().all(|v| v.is_finite())
}

#[derive(Clone)]
struct CholMetric {
    d: usize,
    l: Vec<f64>,
    log_det_l: f64,
}

impl CholMetric {
    fn from_diag(scale: &[f64]) -> Self {
        let d = scale.len();
        let mut l = vec![0.0; d * d];
        let mut log_det_l = 0.0;
        for i in 0..d {
            let s = scale[i].clamp(1e-4, 1e4);
            l[i * d + i] = s;
            log_det_l += s.ln();
        }
        Self { d, l, log_det_l }
    }

    fn from_cov_with_fallback(cov: &[f64], diag_scale: &[f64]) -> Self {
        let d = diag_scale.len();
        for jitter in [1e-6, 1e-4, 1e-2, 1e-1] {
            let mut l = vec![0.0; d * d];
            let mut ok = true;
            let mut log_det = 0.0;
            for i in 0..d {
                for j in 0..=i {
                    let mut sum = cov[i * d + j];
                    if i == j {
                        sum += jitter * diag_scale[i] * diag_scale[i] + 1e-8;
                    }
                    for k in 0..j {
                        sum -= l[i * d + k] * l[j * d + k];
                    }
                    if i == j {
                        if !sum.is_finite() || sum <= 1e-12 {
                            ok = false;
                            break;
                        }
                        let v = sum.sqrt();
                        l[i * d + i] = v;
                        log_det += v.ln();
                    } else {
                        l[i * d + j] = sum / l[j * d + j];
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                return Self { d, l, log_det_l: log_det };
            }
        }
        Self::from_diag(diag_scale)
    }

    fn mul_l(&self, z: &[f64], out: &mut [f64]) {
        let d = self.d;
        for i in 0..d {
            let row = &self.l[i * d..i * d + i + 1];
            let mut s = 0.0;
            for k in 0..=i {
                s += row[k] * z[k];
            }
            out[i] = s;
        }
    }

    fn mul_lt(&self, g: &[f64], out: &mut [f64]) {
        let d = self.d;
        for j in 0..d {
            let mut s = 0.0;
            for i in j..d {
                s += self.l[i * d + j] * g[i];
            }
            out[j] = s;
        }
    }

    fn solve_l(&self, diff: &[f64], y: &mut [f64]) {
        let d = self.d;
        for i in 0..d {
            let mut s = diff[i];
            let row = &self.l[i * d..i * d + i];
            for k in 0..i {
                s -= row[k] * y[k];
            }
            y[i] = s / self.l[i * d + i];
        }
    }

    fn solve_l_sqnorm(&self, diff: &[f64]) -> f64 {
        let mut y = vec![0.0; self.d];
        self.solve_l(diff, &mut y);
        dot(&y, &y)
    }
}

fn median_and_mad(vals: &mut [f64]) -> (f64, f64) {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let med = if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    };
    let mut devs: Vec<f64> = vals.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let mad = if n % 2 == 1 {
        devs[n / 2]
    } else {
        0.5 * (devs[n / 2 - 1] + devs[n / 2])
    };
    (med, (1.4826 * mad).clamp(1e-3, 1e3))
}

/// Short multi-start Adam/L-BFGS mode search (~8% of eval budget) with funnel-spike protection.
fn discover_modes(
    o: &mut Oracle,
    budget_evals: usize,
    deadline: Option<Instant>,
    rng: &mut Rng,
) -> Result<Vec<Vec<f64>>, String> {
    let d = o.d;
    let k = if d <= 12 { 20 } else if d <= 32 { 14 } else { 10 };
    let max_steps = (budget_evals / k).clamp(12, 28);

    let mut x = vec![0.0; k * d];
    for s in 1..k {
        let sigma = match s % 3 {
            0 => 0.8,
            1 => 2.2,
            _ => 4.5,
        };
        for j in 0..d {
            x[s * d + j] = sigma * rng.normal();
        }
    }

    let (mut lp, mut g) = o.grad_batch(&x)?;
    let mut m_mom = vec![0.0; k * d];
    let mut v_mom = vec![0.0; k * d];
    let init_gn: Vec<f64> = (0..k)
        .map(|s| {
            let gs = &g[s * d..(s + 1) * d];
            if finite_row(lp[s], gs) { norm2(gs).max(1.0) } else { 1e6 }
        })
        .collect();
    let mut frozen = vec![false; k];

    for it in 1..=max_steps {
        if deadline.is_some_and(|end| Instant::now() >= end) || o.evals_left < 2 * k {
            break;
        }
        let lr = if it <= max_steps * 2 / 3 { 0.18 } else { 0.06 };
        let b1_corr = 1.0 - 0.9f64.powi(it as i32);
        let b2_corr = 1.0 - 0.995f64.powi(it as i32);
        let mut x_next = x.clone();

        for s in 0..k {
            if frozen[s] {
                continue;
            }
            let gs = &g[s * d..(s + 1) * d];
            if !finite_row(lp[s], gs) {
                frozen[s] = true;
                continue;
            }
            let gn = norm2(gs);
            if gn > 150.0 * init_gn[s] || gn < 1e-6 {
                frozen[s] = true;
                continue;
            }
            let clip_scale = if gn > 80.0 { 80.0 / gn } else { 1.0 };
            let mut step_vec = vec![0.0; d];
            for j in 0..d {
                let gj = gs[j] * clip_scale;
                let idx = s * d + j;
                m_mom[idx] = 0.9 * m_mom[idx] + 0.1 * gj;
                v_mom[idx] = 0.995 * v_mom[idx] + 0.005 * gj * gj;
                let mh = m_mom[idx] / b1_corr;
                let vh = v_mom[idx] / b2_corr;
                step_vec[j] = lr * mh / (vh.sqrt() + 1e-8);
            }
            let sn = norm2(&step_vec);
            let max_sn = 1.2 * (d as f64).sqrt().min(4.0);
            let sc = if sn > max_sn { max_sn / sn } else { 1.0 };
            for j in 0..d {
                x_next[s * d + j] += sc * step_vec[j];
            }
        }

        let (lp_n, g_n) = o.grad_batch(&x_next)?;
        for s in 0..k {
            if frozen[s] {
                continue;
            }
            let gn_s = &g_n[s * d..(s + 1) * d];
            if finite_row(lp_n[s], gn_s) && lp_n[s] >= lp[s] - 8.0 {
                x[s * d..(s + 1) * d].copy_from_slice(&x_next[s * d..(s + 1) * d]);
                g[s * d..(s + 1) * d].copy_from_slice(gn_s);
                lp[s] = lp_n[s];
            } else {
                frozen[s] = true;
            }
        }
    }

    let mut cands: Vec<(Vec<f64>, f64)> = (0..k)
        .filter(|&s| finite_row(lp[s], &g[s * d..(s + 1) * d]))
        .map(|s| (x[s * d..(s + 1) * d].to_vec(), lp[s]))
        .collect();
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    let best_lp = cands.first().map(|c| c.1).unwrap_or(0.0);
    let mut modes: Vec<Vec<f64>> = Vec::new();
    let sep = 1.25 * (d as f64).powf(0.25);
    for (pt, lpv) in cands {
        if lpv < best_lp - 25.0 {
            continue;
        }
        let dup = modes.iter().any(|m| {
            pt.iter().zip(m).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt() < sep
        });
        if !dup {
            modes.push(pt);
            if modes.len() >= 6 {
                break;
            }
        }
    }
    Ok(modes)
}


fn chol_lower_reg(mat: &[f64], d: usize, ridge: f64) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = mat[i * d + j] + if i == j { ridge } else { 0.0 };
            for k in 0..j { sum -= l[i * d + k] * l[j * d + k]; }
            if i == j {
                if !sum.is_finite() || sum <= 1e-14 { return None; }
                l[i * d + i] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    Some(l)
}

/// Laplace graft (from hybrid_laplace_hmc_is): finite-difference Hessian at the best
/// mode -> inverse-Hessian covariance, blended 70/30 with its own diagonal for safety
/// on curved (funnel) targets. Used only as the initial local metric; warmup windows refit.
fn hessian_metric(o: &mut Oracle, mode: &[f64]) -> Option<CholMetric> {
    let d = o.d;
    if d == 0 || o.evals_left < d + 1 { return None; }
    let mut pts = vec![0.0; (d + 1) * d];
    pts[..d].copy_from_slice(mode);
    let mut hs = vec![0.0; d];
    for j in 0..d {
        let h = 1e-3 * (1.0 + mode[j].abs());
        hs[j] = h;
        pts[(j + 1) * d + j] = mode[j] + h;
        for k in 0..d { if k != j { pts[(j + 1) * d + k] = mode[k]; } }
    }
    let (_lp, g) = o.grad_batch(&pts).ok()?;
    let g0 = &g[..d];
    let mut hess = vec![0.0; d * d];
    for j in 0..d {
        let gj = &g[(j + 1) * d..(j + 2) * d];
        for i in 0..d {
            let v = -(gj[i] - g0[i]) / hs[j];
            if !v.is_finite() { return None; }
            hess[i * d + j] = v;
        }
    }
    for i in 0..d { for j in (i + 1)..d { let v = 0.5 * (hess[i * d + j] + hess[j * d + i]); hess[i * d + j] = v; hess[j * d + i] = v; } }
    let scale0 = (0..d).map(|i| hess[i * d + i].abs()).sum::<f64>() / (d as f64);
    if !scale0.is_finite() || scale0 <= 0.0 { return None; }
    let mut lchol = None;
    for r in [1e-8, 1e-6, 1e-4, 1e-3, 1e-2] {
        if let Some(l) = chol_lower_reg(&hess, d, r * scale0) { lchol = Some(l); break; }
    }
    let l = lchol?;
    // cov = H^{-1} by triangular solves against identity columns
    let mut cov = vec![0.0; d * d];
    let mut y = vec![0.0; d];
    let mut xcol = vec![0.0; d];
    for col in 0..d {
        for i in 0..d { y[i] = if i == col { 1.0 } else { 0.0 }; }
        for i in 0..d {
            let mut sum = y[i];
            for k in 0..i { sum -= l[i * d + k] * y[k]; }
            y[i] = sum / l[i * d + i];
        }
        for i in (0..d).rev() {
            let mut sum = y[i];
            for k in (i + 1)..d { sum -= l[k * d + i] * xcol[k]; }
            xcol[i] = sum / l[i * d + i];
        }
        for i in 0..d { cov[i * d + col] = xcol[i]; }
    }
    let mut diag_scale = vec![0.0; d];
    for i in 0..d {
        let v = cov[i * d + i];
        if !v.is_finite() || v <= 0.0 { return None; }
        diag_scale[i] = v.sqrt().clamp(1e-3, 1e3);
    }
    // reject absurd anisotropy in diagonal scales
    let mx = diag_scale.iter().cloned().fold(0.0f64, f64::max);
    let mn = diag_scale.iter().cloned().fold(f64::INFINITY, f64::min);
    if mx / mn.max(1e-12) > 1e4 { return None; }
    // blend 70% full cov + 30% its diagonal
    let mut blended = cov.clone();
    for i in 0..d { for j in 0..d {
        blended[i * d + j] = if i == j { cov[i * d + j] } else { 0.7 * cov[i * d + j] };
    } }
    Some(CholMetric::from_cov_with_fallback(&blended, &diag_scale))
}

fn log_mvt(pt: &[f64], mu: &[f64], metric: &CholMetric, infl: f64, nu: f64) -> f64 {
    let d = metric.d as f64;
    let log_c = lanczos_lgamma(0.5 * (nu + d))
        - lanczos_lgamma(0.5 * nu)
        - 0.5 * d * (nu * PI).ln()
        - (metric.log_det_l + d * infl.ln());
    let mut diff = vec![0.0; metric.d];
    for j in 0..metric.d {
        diff[j] = pt[j] - mu[j];
    }
    let q = metric.solve_l_sqnorm(&diff) / (infl * infl);
    log_c - 0.5 * (nu + d) * (1.0 + q / nu).ln()
}

/// Defensive two-scale Student-t (`nu = 4.0`) proposal density:
///   0.50 * MVT(pooled_center, 1.40 * global_metric, nu=4)
/// + 0.50 * (1/K) sum_k MVT(modes[k], 1.25 * local_metric, nu=4)
fn log_defensive_proposal(
    pt: &[f64],
    pooled_center: &[f64],
    global_metric: &CholMetric,
    modes: &[Vec<f64>],
    local_metric: &CholMetric,
    mode_metrics: &[CholMetric],
    mode_weights: &[f64],
) -> f64 {
    let nu = 4.0;
    let lp_glob = 0.5f64.ln() + log_mvt(pt, pooled_center, global_metric, 1.40, nu);
    if modes.is_empty() {
        return log_mvt(pt, pooled_center, global_metric, 1.40, nu);
    }
    let mut terms = Vec::with_capacity(1 + modes.len());
    terms.push(lp_glob);
    let wsum: f64 = mode_weights.iter().sum();
    for (j, mu) in modes.iter().enumerate() {
        let mj = if j < mode_metrics.len() { &mode_metrics[j] } else { local_metric };
        let wj = if j < mode_weights.len() && wsum > 0.0 { mode_weights[j] / wsum } else { 1.0 / (modes.len() as f64) };
        terms.push((0.5 * wj).ln() + log_mvt(pt, mu, mj, 1.25, nu));
    }
    logsumexp(&terms)
}

fn fit_dual_metrics(traces: &[Vec<f64>], d: usize) -> (CholMetric, CholMetric, Vec<f64>) {
    let t_len = traces.len();
    let mut pooled_center = vec![0.0; d];
    let mut global_diag = vec![1.0; d];
    let mut local_diag = vec![1.0; d];
    let mut chain_meds = vec![0.0; N_CHAINS * d];

    for j in 0..d {
        let mut all_vals = Vec::with_capacity(t_len * N_CHAINS);
        let mut within_devs = Vec::with_capacity(t_len * N_CHAINS);
        for c in 0..N_CHAINS {
            let mut c_vals: Vec<f64> = traces.iter().map(|snap| snap[c * d + j]).collect();
            let (c_med, _) = median_and_mad(&mut c_vals);
            chain_meds[c * d + j] = c_med;
            for snap in traces {
                let v = snap[c * d + j];
                all_vals.push(v);
                within_devs.push((v - c_med).abs());
            }
        }
        let (p_med, g_mad) = median_and_mad(&mut all_vals);
        pooled_center[j] = p_med;
        // Also compute pooled RMS clipped at 6 * g_mad so bimodal +-4 spread is captured accurately
        let cap_g = 6.0 * g_mad.max(0.5);
        let g_var = all_vals
            .iter()
            .map(|&v| (v - p_med).clamp(-cap_g, cap_g).powi(2))
            .sum::<f64>()
            / (all_vals.len().max(1) as f64);
        global_diag[j] = g_var.sqrt().max(g_mad).clamp(1e-3, 5e2);

        within_devs.sort_by(|a, b| a.total_cmp(b));
        let w_mad = within_devs[within_devs.len() / 2];
        local_diag[j] = (1.4826 * w_mad).clamp(1e-3, 5e2);
    }

    if t_len < 5 || d > 100 {
        return (
            CholMetric::from_diag(&local_diag),
            CholMetric::from_diag(&global_diag),
            pooled_center,
        );
    }

    let n_obs = (t_len * N_CHAINS) as f64;
    let mut cov_loc = vec![0.0; d * d];
    let mut cov_glob = vec![0.0; d * d];
    let mut r_loc = vec![0.0; d];
    let mut r_glob = vec![0.0; d];

    for snap in traces {
        for c in 0..N_CHAINS {
            for j in 0..d {
                let cl = 4.0 * local_diag[j];
                let cg = 5.5 * global_diag[j];
                r_loc[j] = (snap[c * d + j] - chain_meds[c * d + j]).clamp(-cl, cl);
                r_glob[j] = (snap[c * d + j] - pooled_center[j]).clamp(-cg, cg);
            }
            for i in 0..d {
                let rli = r_loc[i];
                let rgi = r_glob[i];
                let row_l = &mut cov_loc[i * d..i * d + i + 1];
                let row_g = &mut cov_glob[i * d..i * d + i + 1];
                for j in 0..=i {
                    row_l[j] += rli * r_loc[j];
                    row_g[j] += rgi * r_glob[j];
                }
            }
        }
    }

    let denom_l = (n_obs - N_CHAINS as f64).max(1.0);
    let denom_g = (n_obs - 1.0).max(1.0);
    let shrink = ((1.4 * d as f64) / (n_obs + 1.4 * d as f64)).clamp(0.06, 0.40);

    for i in 0..d {
        for j in 0..=i {
            let rl = cov_loc[i * d + j] / denom_l;
            let rg = cov_glob[i * d + j] / denom_g;
            let vl = if i == j {
                (1.0 - shrink) * rl.max(1e-6) + shrink * local_diag[i] * local_diag[i]
            } else {
                (1.0 - shrink) * rl
            };
            let vg = if i == j {
                (1.0 - shrink) * rg.max(1e-6) + shrink * global_diag[i] * global_diag[i]
            } else {
                (1.0 - shrink) * rg
            };
            cov_loc[i * d + j] = vl;
            cov_loc[j * d + i] = vl;
            cov_glob[i * d + j] = vg;
            cov_glob[j * d + i] = vg;
        }
    }

    (
        CholMetric::from_cov_with_fallback(&cov_loc, &local_diag),
        CholMetric::from_cov_with_fallback(&cov_glob, &global_diag),
        pooled_center,
    )
}

fn mala_sweep(
    o: &mut Oracle,
    x: &mut [f64],
    lp: &mut [f64],
    g: &mut [f64],
    metric: &CholMetric,
    h_mala: &[f64],
    rng: &mut Rng,
) -> Result<Vec<bool>, String> {
    let d = o.d;
    let mut y_prop = vec![0.0; N_CHAINS * d];
    let mut gy = vec![0.0; d];
    let mut dy_w = vec![0.0; d];
    let mut dx = vec![0.0; d];
    let mut lq_fwd = [0.0f64; N_CHAINS];

    for c in 0..N_CHAINS {
        let h = h_mala[c];
        metric.mul_lt(&g[c * d..(c + 1) * d], &mut gy);
        let mut s_f = 0.0;
        for j in 0..d {
            let eps = rng.normal();
            s_f += eps * eps;
            dy_w[j] = 0.5 * h * h * gy[j] + h * eps;
        }
        lq_fwd[c] = -0.5 * s_f;
        metric.mul_l(&dy_w, &mut dx);
        for j in 0..d {
            y_prop[c * d + j] = x[c * d + j] + dx[j];
        }
    }

    let (lp_y, g_y) = o.grad_batch(&y_prop)?;
    let mut accepted = vec![false; N_CHAINS];
    let mut gy_new = vec![0.0; d];
    let mut diff_x = vec![0.0; d];
    let mut diff_w = vec![0.0; d];

    for c in 0..N_CHAINS {
        let gy_c = &g_y[c * d..(c + 1) * d];
        if !finite_row(lp_y[c], gy_c) {
            continue;
        }
        let h = h_mala[c];
        metric.mul_lt(gy_c, &mut gy_new);
        for j in 0..d {
            diff_x[j] = x[c * d + j] - y_prop[c * d + j];
        }
        metric.solve_l(&diff_x, &mut diff_w);
        let mut s_b = 0.0;
        for j in 0..d {
            let eb = (diff_w[j] - 0.5 * h * h * gy_new[j]) / h;
            s_b += eb * eb;
        }
        let lq_bwd = -0.5 * s_b;
        let log_a = (lp_y[c] + lq_bwd) - (lp[c] + lq_fwd[c]);
        if log_a.is_finite() && rng.uniform().ln() < log_a {
            x[c * d..(c + 1) * d].copy_from_slice(&y_prop[c * d..(c + 1) * d]);
            g[c * d..(c + 1) * d].copy_from_slice(gy_c);
            lp[c] = lp_y[c];
            accepted[c] = true;
        }
    }
    Ok(accepted)
}

fn sample(
    o: &mut Oracle,
    max_draws: usize,
    deadline: Option<Instant>,
    rng: &mut Rng,
) -> Result<Vec<f64>, String> {
    let d = o.d;
    let total_budget = o.evals_left;

    // 1. Short multi-start mode search (~8% of eval budget)
    let opt_budget = (total_budget / 12).clamp(200, 6_000);
    let mut modes = discover_modes(o, opt_budget, deadline, rng)?;

    // 2. 50/50 overdispersed + mode-seeded starts so chains never collapse into one mode
    let mut x = vec![0.0; N_CHAINS * d];
    for c in 0..N_CHAINS {
        if c % 2 == 0 || modes.is_empty() {
            let sc = if c % 4 == 0 { 2.2 } else { 0.8 };
            for j in 0..d {
                x[c * d + j] = sc * rng.normal();
            }
        } else {
            let m = &modes[(c / 2) % modes.len()];
            let sc = if c % 3 == 0 { 1.5 } else { 0.45 };
            for j in 0..d {
                x[c * d + j] = m[j] + sc * rng.normal();
            }
        }
    }

    let (mut lp, mut g) = o.grad_batch(&x)?;
    for c in 0..N_CHAINS {
        if !finite_row(lp[c], &g[c * d..(c + 1) * d]) {
            for j in 0..d {
                x[c * d + j] = 0.25 * rng.normal();
            }
        }
    }
    let (lp2, g2) = o.grad_batch(&x)?;
    lp = lp2;
    g = g2;

    let init_diag = vec![1.0; d];
    let mut local_metric = CholMetric::from_diag(&init_diag);
    if !modes.is_empty() {
        if let Some(hm) = hessian_metric(o, &modes[0].clone()) { local_metric = hm; }
    }
    let mut global_metric = CholMetric::from_diag(&vec![2.0; d]);
    let mut mode_metrics: Vec<CholMetric> = Vec::new();
    let mut mode_weights: Vec<f64> = Vec::new();
    let mut pooled_center = vec![0.0; d];
    let mut h_mala = vec![0.45 / (d as f64).powf(0.25); N_CHAINS];
    let mut h_hmc = vec![0.32 / (d as f64).powf(0.20); N_CHAINS];

    // Budget ~35% warmup (3 adaptation windows), ~65% post-warmup collection
    // Interleaving: 3 MALA sweeps (cost 16 each) + 1 global mixture jump (cost 16) + 1 HMC trajectory every 3rd block (cost 16*7)
    // Average ~38 evals per sweep -> ~2,200 sweeps within 85,000 remaining evals!
    let target_sweeps = ((o.evals_left.saturating_sub(128)) / 51).clamp(60, 1900);
    let w1 = (target_sweeps / 8).max(12);
    let w2 = (target_sweeps / 4).max(w1 + 12);
    let w_end = (target_sweeps * 2 / 5).max(w2 + 12);

    let mut warm_traces: Vec<Vec<f64>> = Vec::with_capacity(w_end);
    let mut samples: Vec<f64> = Vec::new();
    let mults = [0.20f64, 0.50, 1.00, 1.30];
    let leap_choices = [5usize, 7, 9];

    let mut p0 = vec![0.0; N_CHAINS * d];
    let mut p = vec![0.0; N_CHAINS * d];
    let mut q = vec![0.0; N_CHAINS * d];
    let mut lt_g = vec![0.0; d];
    let mut l_p = vec![0.0; d];

    for sw in 1..=target_sweeps {
        if deadline.is_some_and(|end| Instant::now() >= end) || o.evals_left < N_CHAINS * 12 {
            break;
        }

        if sw > w1 && sw % 5 == 0 {
            // Defensive two-scale Student-t (nu = 4.0) mixture independence MH jump
            let nu = 4.0;
            let mut y = vec![0.0; N_CHAINS * d];
            let mut z = vec![0.0; d];
            let mut lz = vec![0.0; d];
            for c in 0..N_CHAINS {
                let chi = rng.chisq_half_int(8); // exact ChiSq(4)
                for j in 0..d {
                    z[j] = rng.normal();
                }
                if modes.is_empty() || rng.uniform() < 0.5 {
                    let sc = 1.40 * (nu / chi).sqrt();
                    global_metric.mul_l(&z, &mut lz);
                    for j in 0..d {
                        y[c * d + j] = pooled_center[j] + sc * lz[j];
                    }
                } else {
                    let comp = if !mode_weights.is_empty() && mode_weights.len() == modes.len() {
                        let u = rng.uniform();
                        let mut cum = 0.0;
                        let mut sel = modes.len() - 1;
                        for (j, w) in mode_weights.iter().enumerate() {
                            cum += *w;
                            if u <= cum { sel = j; break; }
                        }
                        sel
                    } else {
                        rng.usize_below(modes.len())
                    };
                    let sc = 1.25 * (nu / chi).sqrt();
                    if comp < mode_metrics.len() { mode_metrics[comp].mul_l(&z, &mut lz); } else { local_metric.mul_l(&z, &mut lz); }
                    for j in 0..d {
                        y[c * d + j] = modes[comp][j] + sc * lz[j];
                    }
                }
            }
            let (lp_y, g_y) = o.grad_batch(&y)?;
            for c in 0..N_CHAINS {
                let yc = &y[c * d..(c + 1) * d];
                let xc = &x[c * d..(c + 1) * d];
                if !finite_row(lp_y[c], &g_y[c * d..(c + 1) * d]) {
                    continue;
                }
                let lq_y = log_defensive_proposal(yc, &pooled_center, &global_metric, &modes, &local_metric, &mode_metrics, &mode_weights);
                let lq_x = log_defensive_proposal(xc, &pooled_center, &global_metric, &modes, &local_metric, &mode_metrics, &mode_weights);
                let log_a = (lp_y[c] - lq_y) - (lp[c] - lq_x);
                if log_a.is_finite() && rng.uniform().ln() < log_a {
                    x[c * d..(c + 1) * d].copy_from_slice(yc);
                    g[c * d..(c + 1) * d].copy_from_slice(&g_y[c * d..(c + 1) * d]);
                    lp[c] = lp_y[c];
                }
            }
        } else if sw % 4 == 0 {
            // Multiscale dense-Cholesky HMC trajectory
            let n_leap = leap_choices[rng.usize_below(leap_choices.len())];
            if o.evals_left < N_CHAINS * (n_leap + 1) {
                break;
            }
            let mut h_eff = [0.0f64; N_CHAINS];
            let mut ok = [true; N_CHAINS];
            q.copy_from_slice(&x);

            for c in 0..N_CHAINS {
                let sm = if sw <= w_end { 1.0 } else { mults[rng.usize_below(mults.len())] };
                h_eff[c] = h_hmc[c] * sm;
                for j in 0..d {
                    p0[c * d + j] = rng.normal();
                }
                local_metric.mul_lt(&g[c * d..(c + 1) * d], &mut lt_g);
                for j in 0..d {
                    p[c * d + j] = p0[c * d + j] + 0.5 * h_eff[c] * lt_g[j];
                }
            }

            let mut lp_q = lp.clone();
            let mut g_q = g.clone();
            for lf in 0..n_leap {
                for c in 0..N_CHAINS {
                    if !ok[c] {
                        continue;
                    }
                    local_metric.mul_l(&p[c * d..(c + 1) * d], &mut l_p);
                    for j in 0..d {
                        q[c * d + j] += h_eff[c] * l_p[j];
                    }
                }
                let (lp_new, g_new) = o.grad_batch(&q)?;
                lp_q = lp_new;
                g_q = g_new;
                let full = if lf + 1 < n_leap { 1.0 } else { 0.5 };
                for c in 0..N_CHAINS {
                    if !ok[c] || !finite_row(lp_q[c], &g_q[c * d..(c + 1) * d]) {
                        ok[c] = false;
                        continue;
                    }
                    local_metric.mul_lt(&g_q[c * d..(c + 1) * d], &mut lt_g);
                    for j in 0..d {
                        p[c * d + j] += full * h_eff[c] * lt_g[j];
                        if !p[c * d + j].is_finite() {
                            ok[c] = false;
                        }
                    }
                }
            }

            for c in 0..N_CHAINS {
                let kin0 = 0.5 * dot(&p0[c * d..(c + 1) * d], &p0[c * d..(c + 1) * d]);
                let kin1 = 0.5 * dot(&p[c * d..(c + 1) * d], &p[c * d..(c + 1) * d]);
                let log_a = if ok[c] { (lp_q[c] - kin1) - (lp[c] - kin0) } else { f64::NEG_INFINITY };
                if log_a.is_finite() && rng.uniform().ln() < log_a {
                    x[c * d..(c + 1) * d].copy_from_slice(&q[c * d..(c + 1) * d]);
                    g[c * d..(c + 1) * d].copy_from_slice(&g_q[c * d..(c + 1) * d]);
                    lp[c] = lp_q[c];
                }
                if sw <= w_end {
                    let acc_p = if log_a.is_finite() { log_a.min(0.0).exp() } else { 0.0 };
                    let lr = 0.50 / ((sw as f64) + 4.0).sqrt();
                    h_hmc[c] = (h_hmc[c] * (lr * (acc_p - 0.70)).exp()).clamp(5e-4, 2.0);
                }
            }
        } else {
            // Fast dense-whitened MALA sweep
            let acc = mala_sweep(o, &mut x, &mut lp, &mut g, &local_metric, &h_mala, rng)?;
            if sw <= w_end {
                let lr = 0.50 / ((sw as f64) + 4.0).sqrt();
                for c in 0..N_CHAINS {
                    let a = if acc[c] { 1.0 } else { 0.0 };
                    h_mala[c] = (h_mala[c] * (lr * (a - 0.57)).exp()).clamp(5e-4, 2.0);
                }
            }
        }

        if sw <= w_end {
            warm_traces.push(x.clone());
            if sw == w1 || sw == w2 || sw == w_end {
                let start = warm_traces.len() / 3;
                let (loc_m, glob_m, center) = fit_dual_metrics(&warm_traces[start..], d);
                local_metric = loc_m;
                global_metric = glob_m;
                pooled_center = center.clone();
                if modes.is_empty() {
                    modes.push(center);
                }
                if sw == w_end && !modes.is_empty() && o.evals_left > modes.len() * (d + 2) + 64 {
                    mode_metrics.clear();
                    mode_weights.clear();
                    let flat: Vec<f64> = modes.iter().flat_map(|m| m.iter().copied()).collect();
                    if let Ok((lp_m, _g_m)) = o.grad_batch(&flat) {
                        let mut logmass: Vec<f64> = Vec::new();
                        for k in 0..modes.len() {
                            let hm = hessian_metric(o, &modes[k].clone()).unwrap_or_else(|| local_metric.clone());
                            let lm = if lp_m[k].is_finite() { lp_m[k] + hm.log_det_l } else { f64::NEG_INFINITY };
                            logmass.push(lm);
                            mode_metrics.push(hm);
                        }
                        let mx = logmass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        if mx.is_finite() {
                            let kk = modes.len() as f64;
                            let mut ww: Vec<f64> = logmass.iter().map(|v| ((v - mx).clamp(-30.0, 0.0)).exp()).collect();
                            let sww: f64 = ww.iter().sum();
                            if sww > 0.0 {
                                for w in ww.iter_mut() { *w = 0.7 * (*w / sww) + 0.3 / kk; }
                                let s2: f64 = ww.iter().sum();
                                for w in ww.iter_mut() { *w /= s2; }
                                mode_weights = ww;
                            }
                        }
                    }
                }
                // Reset whitened step sizes at window transitions
                for c in 0..N_CHAINS {
                    h_mala[c] = 0.45 / (d as f64).powf(0.20);
                    h_hmc[c] = 0.32 / (d as f64).powf(0.18);
                }
            }
        } else {
            samples.extend_from_slice(&x);
        }
    }

    if samples.is_empty() {
        samples.extend_from_slice(&x);
    }
    let rows = samples.len() / d;
    let keep = max_draws.min(rows);
    let mut out = Vec::with_capacity(keep * d);
    for i in 0..keep {
        let r = if keep <= 1 { 0 } else { i * (rows - 1) / (keep - 1) };
        out.extend_from_slice(&samples[r * d..(r + 1) * d]);
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let fd: i32 = args[1].parse().expect("fd");
    let d: usize = args[2].parse().expect("dim");
    let mut o = Oracle {
        s: unsafe { UnixStream::from_raw_fd(fd) },
        d,
        evals_left: 0,
    };
    if std::env::var("APIN_PRECONFINED").as_deref() != Ok("1") {
        let _ = o.send(TAG_WORKER_CONFINED, br#"{"active":false,"native":true}"#);
    }
    if o.send(TAG_HANDSHAKE_READY, br#"{"requires":["grad"]}"#).is_err() {
        return;
    }
    let Ok((TAG_CMD_APPROXIMATE, cmd)) = o.recv() else {
        return;
    };
    let field = |i: usize| <[u8; 8]>::try_from(&cmd[8 * i..8 * i + 8]).unwrap();
    let max_draws = u64::from_le_bytes(field(0)) as usize;
    o.evals_left = match u64::from_le_bytes(field(1)) {
        0 => 100_000, // Natural schedule when the broker only meters evaluations.
        limit => limit as usize,
    };
    let max_seconds = f64::from_le_bytes(field(2));
    let mut rng = Rng(u64::from_le_bytes(field(3)));
    let deadline = (max_seconds.is_finite() && max_seconds > 0.0)
        .then(|| Instant::now() + Duration::from_secs_f64(0.78 * max_seconds));

    match sample(&mut o, max_draws, deadline, &mut rng) {
        Ok(draws) => {
            let mut out = Vec::with_capacity(12 + 8 * draws.len());
            for h in [(draws.len() / d) as u32, d as u32, 0] {
                out.extend_from_slice(&h.to_le_bytes());
            }
            for &v in &draws {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let _ = o.send(TAG_RESP_APPROX_BIN, &out);
            let _ = o.recv();
        }
        Err(e) => {
            let _ = o.send(TAG_RESP_ERR, e.as_bytes());
        }
    }
}
