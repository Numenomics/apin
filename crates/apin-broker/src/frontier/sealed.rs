//! Analytic generalization targets exported by apin_eval.panels.
use super::{dot, joint, normal_cdf, read_json, softplus, OracleTarget, HALF_LOG_2PI};
use serde::Deserialize;
use std::path::Path;

pub(super) fn build(name: &str, path: &Path) -> Result<Box<dyn OracleTarget>, String> {
    match name {
        "val_rotated_multidriver_funnel_16d" => {
            let p: Funnel = read_json(path)?;
            Ok(rotated(p.q, move |w, g| {
                let mut lp = -2.0 * p.sigma_t.ln() - 16.0 * HALF_LOG_2PI;
                for k in 0..2 {
                    let inv = (-w[k]).exp();
                    let mut sq = 0.0;
                    for i in 2 + 7 * k..9 + 7 * k {
                        sq += w[i] * w[i];
                        g[i] = -inv * w[i];
                    }
                    lp -= 0.5 * ((w[k] / p.sigma_t).powi(2) + 7.0 * w[k] + inv * sq);
                    g[k] = -w[k] / p.sigma_t.powi(2) + 0.5 * (inv * sq - 7.0);
                }
                lp
            }))
        }
        "val_twisted_banana_12d" => {
            let p: Banana = read_json(path)?;
            Ok(rotated(p.q, move |w, g| {
                let r = w[1] - p.banana_b * (w[0] * w[0] - p.s1 * p.s1);
                let mut lp = -12.0 * HALF_LOG_2PI;
                for (i, s) in [p.s1, p.s2].into_iter().chain(p.s_rest).enumerate() {
                    let x = if i == 1 { r } else { w[i] };
                    lp -= s.ln() + 0.5 * (x / s).powi(2);
                    g[i] = -x / (s * s);
                }
                g[0] -= 2.0 * p.banana_b * w[0] * g[1];
                lp
            }))
        }
        "holdout_crossed_hierarchy_20d" => {
            let p: Crossed = read_json(path)?;
            Ok(rotated(p.q, move |w, g| {
                let mut lp = -20.0 * HALF_LOG_2PI;
                for (i, s) in p.sigma_v.iter().enumerate() {
                    lp -= s.ln() + 0.5 * (w[i] / s).powi(2);
                    g[i] = -w[i] / (s * s);
                }
                for (i, row) in p.loadings.iter().enumerate() {
                    let eta = dot(row, &w[..3]);
                    let e = w[3 + i];
                    let inv = (-eta).exp();
                    let sq = inv * e * e;
                    lp -= 0.5 * (eta + sq);
                    g[3 + i] = -inv * e;
                    for j in 0..3 {
                        g[j] += 0.5 * (sq - 1.0) * row[j];
                    }
                }
                lp
            }))
        }
        "val_logistic_tail_bimodal_8d" => {
            let p: Logistic = read_json(path)?;
            Ok(rotated(p.q, move |w, g| {
                mixture(
                    w,
                    g,
                    &p.mu,
                    &p.log_w,
                    &p.s,
                    &p.log_s.map(|s| -s),
                    &[1.0; 8],
                    &[1.0; 8],
                )
            }))
        }
        "holdout_laplace_multimodal_10d" => {
            let p: BetaLogit = read_json(path)?;
            Ok(rotated(p.q, move |w, g| {
                mixture(
                    w, g, &p.mu, &p.log_w, &p.s, &p.const_j, &p.p_shape, &p.q_shape,
                )
            }))
        }
        "holdout_skew_anisotropic_64d" => {
            let p: Skew = read_json(path)?;
            if p.alpha.len() != 64 || p.linv.len() != 64 || p.linv.iter().any(|r| r.len() != 64) {
                return Err("expected 64D skew parameters".into());
            }
            Ok(joint(64, move |x, g| {
                let y: [f64; 64] = std::array::from_fn(|i| dot(&p.linv[i], x));
                let z = dot(&y, &p.alpha);
                let log_cdf = log_ndtr(z);
                let mills = (-0.5 * z * z - HALF_LOG_2PI - log_cdf).exp();
                for i in 0..64 {
                    let gy = -y[i] + mills * p.alpha[i];
                    for (gi, l) in g.iter_mut().zip(&p.linv[i]) {
                        *gi += gy * l;
                    }
                }
                std::f64::consts::LN_2 - 64.0 * HALF_LOG_2PI - p.logdet_l - 0.5 * dot(&y, &y)
                    + log_cdf
            }))
        }
        _ => Err(format!("unknown --synthetic target {name}")),
    }
}

// w = Q^T x, grad_x = Q grad_w. Rotation contributes no log Jacobian.
fn rotated<const D: usize>(
    q: [[f64; D]; D],
    eval: impl Fn(&[f64; D], &mut [f64; D]) -> f64 + Send + Sync + 'static,
) -> Box<dyn OracleTarget> {
    joint(D, move |x, g| {
        let mut w = [0.0; D];
        for (row, xi) in q.iter().zip(x) {
            for j in 0..D {
                w[j] += row[j] * xi;
            }
        }
        let mut gw = [0.0; D];
        let lp = eval(&w, &mut gw);
        for i in 0..D {
            g[i] = dot(&q[i], &gw);
        }
        lp
    })
}

// A logistic variate is logit(Beta(1,1)), giving both mixtures the same kernel.
fn mixture<const D: usize, const K: usize>(
    w: &[f64; D],
    g: &mut [f64; D],
    mu: &[[f64; D]; K],
    log_w: &[f64; K],
    s: &[f64; D],
    norm: &[f64; D],
    p: &[f64; D],
    q: &[f64; D],
) -> f64 {
    let mut lp = *log_w;
    let mut grads = [[0.0; D]; K];
    for k in 0..K {
        for j in 0..D {
            let t = (w[j] - mu[k][j]) / s[j];
            lp[k] += norm[j] - p[j] * softplus(-t) - q[j] * softplus(t);
            let th = (0.5 * t).tanh();
            grads[k][j] = 0.5 * (p[j] * (1.0 - th) - q[j] * (1.0 + th)) / s[j];
        }
    }
    let m = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total = m + lp.iter().map(|l| (l - m).exp()).sum::<f64>().ln();
    for k in 0..K {
        let weight = (lp[k] - total).exp();
        for j in 0..D {
            g[j] += weight * grads[k][j];
        }
    }
    total
}

fn log_ndtr(x: f64) -> f64 {
    if x > 0.0 {
        return (-normal_cdf(-x)).ln_1p();
    }
    if x > -20.0 {
        return normal_cdf(x).ln();
    }
    // Mills expansion avoids erfc underflow far into the negative tail.
    let mut term = 1.0;
    let mut sum = 0.0;
    for k in 1..=10 {
        term *= -((2 * k - 1) as f64) / (x * x);
        sum += term;
    }
    -0.5 * x * x - HALF_LOG_2PI - (-x).ln() + sum.ln_1p()
}

#[derive(Deserialize)]
struct Funnel {
    #[serde(rename = "Qval")]
    q: [[f64; 16]; 16],
    sigma_t: f64,
}
#[derive(Deserialize)]
struct Banana {
    #[serde(rename = "Qval")]
    q: [[f64; 12]; 12],
    s1: f64,
    s2: f64,
    banana_b: f64,
    s_rest: [f64; 10],
}
#[derive(Deserialize)]
struct Crossed {
    #[serde(rename = "Qval")]
    q: [[f64; 20]; 20],
    #[serde(rename = "Lambda")]
    loadings: [[f64; 3]; 17],
    sigma_v: [f64; 3],
}
#[derive(Deserialize)]
struct Logistic {
    #[serde(rename = "Qval")]
    q: [[f64; 8]; 8],
    mu: [[f64; 8]; 2],
    log_w: [f64; 2],
    s: [f64; 8],
    log_s: [f64; 8],
}
#[derive(Deserialize)]
struct BetaLogit {
    #[serde(rename = "Qval")]
    q: [[f64; 10]; 10],
    mu: [[f64; 10]; 3],
    log_w: [f64; 3],
    s: [f64; 10],
    const_j: [f64; 10],
    p_shape: [f64; 10],
    q_shape: [f64; 10],
}
#[derive(Deserialize)]
struct Skew {
    #[serde(rename = "Linv")]
    linv: Vec<Vec<f64>>,
    #[serde(rename = "logdet_L")]
    logdet_l: f64,
    alpha: Vec<f64>,
}
