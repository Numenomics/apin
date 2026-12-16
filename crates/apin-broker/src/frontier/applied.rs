//! Densities in unconstrained parameter space for the seven applied data sets.
use super::{dot, joint, normal_cdf, read_json, softplus, OracleTarget, HALF_LOG_2PI};
use serde::Deserialize;
use std::{f64::consts::LN_2, path::Path};

pub(super) fn build(name: &str, path: &Path) -> Result<Box<dyn OracleTarget>, String> {
    match name {
        "friends_few_group_j4" => {
            let p: FewGroup = read_json(path)?;
            Ok(joint(6, move |x, g| p.eval(x, g)))
        }
        "friends_ordinal_j5_k4" => {
            let p: Ordinal = read_json(path)?;
            let n = p.y.len();
            if p.subj_idx.len() != n
                || p.item_idx.len() != n
                || p.x_cov.len() != n
                || p.subj_idx.iter().any(|i| !(1..=5).contains(i))
                || p.item_idx.iter().any(|i| !(1..=6).contains(i))
                || p.y.iter().any(|&y| y > 3)
            {
                return Err("invalid ordinal data".into());
            }
            Ok(joint(17, move |x, g| p.eval(x, g)))
        }
        "friends_hmetad_sdt" => {
            let p: SignalDetection = read_json(path)?;
            Ok(joint(22, move |x, g| p.eval(x, g)))
        }
        "friends_gp_lengthscale_funnel" => {
            let p: GaussianProcess = read_json(path)?;
            Ok(joint(27, move |x, g| p.eval(x, g)))
        }
        "friends_bnn_xor_moons" => {
            let p: Moons = read_json(path)?;
            if p.x_train.len() != p.y_train.len() {
                return Err("mismatched training data".into());
            }
            Ok(joint(28, move |x, g| p.eval(x, g)))
        }
        "friends_breast_cancer_bnn" => Classifier::<30, 1>::build(path),
        "friends_digits_bnn" => Classifier::<64, 10>::build(path),
        _ => Err(format!("unknown --synthetic target {name}")),
    }
}

fn sigmoid(x: f64) -> f64 {
    let z = (-x.abs()).exp();
    if x >= 0.0 {
        1.0 / (1.0 + z)
    } else {
        z / (1.0 + z)
    }
}

fn normal(x: f64, mu: f64, sd: f64, g: &mut f64) -> f64 {
    let r = x - mu;
    *g -= r / (sd * sd);
    -0.5 * (r / sd).powi(2) - sd.ln() - HALF_LOG_2PI
}

// Half-normal on exp(x), including the log-scale Jacobian.
fn scale(x: f64, sd: f64, g: &mut f64) -> f64 {
    let z2 = (x.exp() / sd).powi(2);
    *g += 1.0 - z2;
    -0.5 * z2 - sd.ln() - HALF_LOG_2PI + LN_2 + x
}

fn effects(
    x: &[f64],
    g: &mut [f64],
    indices: std::ops::Range<usize>,
    location: Option<usize>,
    scale_idx: usize,
    prior_sd: f64,
) -> f64 {
    let log_sd = x[scale_idx];
    let inv = (-2.0 * log_sd).exp();
    let mut lp = scale(log_sd, prior_sd, &mut g[scale_idx]);
    for i in indices {
        let r = x[i] - location.map_or(0.0, |j| x[j]);
        lp -= 0.5 * r * r * inv + log_sd + HALF_LOG_2PI;
        g[i] -= r * inv;
        if let Some(j) = location {
            g[j] += r * inv;
        }
        g[scale_idx] += r * r * inv - 1.0;
    }
    lp
}

#[derive(Deserialize)]
struct FewGroup {
    n_j: [f64; 4],
    y_bar: [f64; 4],
    sigma_y: f64,
    sigma_mu: f64,
    sigma_tau: f64,
}
impl FewGroup {
    fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = normal(x[0], 0.0, self.sigma_mu, &mut g[0])
            + effects(x, g, 2..6, Some(0), 1, self.sigma_tau);
        for i in 0..4 {
            let r = x[i + 2] - self.y_bar[i];
            let prec = self.n_j[i] / self.sigma_y.powi(2);
            lp -= 0.5 * prec * r * r;
            g[i + 2] -= prec * r;
        }
        lp
    }
}

fn log1mexp(x: f64) -> (f64, f64) {
    let value = if x > -LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    };
    (value, x.exp() / x.exp_m1())
}

#[derive(Deserialize)]
struct Ordinal {
    subj_idx: Vec<usize>,
    item_idx: Vec<usize>,
    x_cov: Vec<f64>,
    y: Vec<usize>,
}
impl Ordinal {
    fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let gaps = [x[1].exp(), x[2].exp()];
        let cuts = [x[0], x[0] + gaps[0], x[0] + gaps[0] + gaps[1]];
        let log_gaps = gaps.map(|v| log1mexp(-v));
        let mut gc = [0.0; 3];
        let mut gg = [0.0; 2];
        let mut lp = x[1] + x[2] + normal(x[3], 0.0, 2.0, &mut g[3]);
        for i in 0..3 {
            lp += normal(cuts[i], 0.0, 2.5, &mut gc[i]);
        }
        lp += effects(x, g, 5..10, None, 4, 1.0) + effects(x, g, 11..17, None, 10, 1.0);
        for i in 0..self.y.len() {
            // Stan data uses one-based subject and item indices.
            let (s, m) = (4 + self.subj_idx[i], 10 + self.item_idx[i]);
            let eta = x[s] + x[m] + x[3] * self.x_cov[i];
            let c = self.y[i];
            let mut ge = 0.0;
            if c < 3 {
                let z = cuts[c] - eta;
                lp -= softplus(-z);
                let d = 1.0 - sigmoid(z);
                gc[c] += d;
                ge -= d;
            }
            if c > 0 {
                let z = cuts[c - 1] - eta;
                lp -= softplus(z);
                let d = sigmoid(z);
                gc[c - 1] -= d;
                ge += d;
            }
            if c > 0 && c < 3 {
                lp += log_gaps[c - 1].0;
                gg[c - 1] -= log_gaps[c - 1].1;
            }
            g[s] += ge;
            g[m] += ge;
            g[3] += ge * self.x_cov[i];
        }
        g[0] = gc.iter().sum();
        g[1] = 1.0 + gaps[0] * (gc[1] + gc[2] + gg[0]);
        g[2] = 1.0 + gaps[1] * (gc[2] + gg[1]);
        lp
    }
}

// Match the SDT reference's piecewise log Phi, including its polynomial derivative.
fn log_phi(x: f64) -> (f64, f64) {
    if x > -30.0 {
        let p = normal_cdf(x);
        return (p.ln(), (-0.5 * x * x - HALF_LOG_2PI).exp() / p);
    }
    let a = 1.0 / (x * x);
    let b = a * a;
    let poly = -a + 3.0 * b - 15.0 * b * a + 105.0 * b * b;
    let dp = (2.0 * a - 12.0 * b + 90.0 * b * a - 840.0 * b * b) / x;
    (
        -0.5 * x * x - (-x).ln() - HALF_LOG_2PI + poly.ln_1p(),
        -x - 1.0 / x + dp / (1.0 + poly),
    )
}

fn log_phi_diff(a: f64, b: f64) -> (f64, f64, f64) {
    let flip = a + b > 0.0;
    let (lo, glo) = log_phi(if flip { -b } else { a });
    let (hi, ghi) = log_phi(if flip { -a } else { b });
    let (v, d) = log1mexp(lo - hi);
    let (da, db) = (d * glo, (1.0 - d) * ghi);
    if flip {
        (hi + v, -db, -da)
    } else {
        (hi + v, da, db)
    }
}

#[derive(Deserialize)]
struct SignalDetection {
    counts: [[[[f64; 3]; 2]; 2]; 4],
}
impl SignalDetection {
    fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for (i, mu, sd) in [(0, 1.0, 2.0), (2, 0.0, 1.5), (4, 0.0, 1.0)] {
            lp += normal(x[i], mu, sd, &mut g[i]);
            lp += effects(x, g, 6 + 2 * i..10 + 2 * i, Some(i), i + 1, 1.0);
        }
        for i in 18..22 {
            lp += normal(x[i], -0.5, 1.0, &mut g[i]);
        }
        let [a, b, d, e] = [x[18], x[19], x[20], x[21]].map(f64::exp);
        for s in 0..4 {
            let (dp, c, em) = (x[6 + s], x[10 + s], x[14 + s].exp());
            for stim in 0..2 {
                let sign = stim as f64 - 0.5;
                let [left, right] = self.counts[s][stim];
                let (nl, nr) = (left.iter().sum::<f64>(), right.iter().sum::<f64>());
                let z1 = c - sign * dp;
                let (l0, g0) = log_phi(z1);
                let (l1, g1) = log_phi(-z1);
                lp += nl * l0 + nr * l1;
                let dz = nl * g0 - nr * g1;
                g[10 + s] += dz;
                g[6 + s] -= sign * dz;

                // Six ordered rating cells conditioned on the response side.
                let mu = sign * (dp * em);
                let z = [
                    c - a - b - mu,
                    c - a - mu,
                    c - mu,
                    c + d - mu,
                    c + d + e - mu,
                ];
                let (den_l, dl) = log_phi(z[2]);
                let (den_r, dr) = log_phi(-z[2]);
                let (low, gl) = log_phi(z[0]);
                let (high, gh) = log_phi(-z[4]);
                lp += left[0] * low + right[2] * high - nl * den_l - nr * den_r;
                let mut gz = [left[0] * gl, 0.0, nr * dr - nl * dl, 0.0, -right[2] * gh];
                for (j, n) in [left[1], left[2], right[0], right[1]]
                    .into_iter()
                    .enumerate()
                {
                    if n == 0.0 {
                        continue;
                    }
                    let (l, ga, gb) = log_phi_diff(z[j], z[j + 1]);
                    lp += n * l;
                    gz[j] += n * ga;
                    gz[j + 1] += n * gb;
                }
                let dc = gz.iter().sum::<f64>();
                g[10 + s] += dc;
                g[18] -= (gz[0] + gz[1]) * a;
                g[19] -= gz[0] * b;
                g[20] += (gz[3] + gz[4]) * d;
                g[21] += gz[4] * e;
                g[6 + s] -= dc * sign * em;
                g[14 + s] -= dc * mu;
            }
        }
        lp
    }
}

#[derive(Deserialize)]
struct Moons {
    #[serde(rename = "X_train")]
    x_train: Vec<[f64; 2]>,
    y_train: Vec<f64>,
}
impl Moons {
    fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = normal(x[24], 0.0, 2.0, &mut g[24]);
        for (idx, range) in [(25, 0..12), (26, 12..18), (27, 18..24)] {
            lp += effects(x, g, range, None, idx, 1.5);
        }
        for (row, &y) in self.x_train.iter().zip(&self.y_train) {
            let h: [f64; 6] =
                std::array::from_fn(|j| (dot(row, &x[2 * j..2 * j + 2]) + x[12 + j]).tanh());
            let logit = dot(&h, &x[18..24]) + x[24];
            lp -= softplus((1.0 - 2.0 * y) * logit);
            let d = y - sigmoid(logit);
            g[24] += d;
            for j in 0..6 {
                g[18 + j] += d * h[j];
                let dz = d * x[18 + j] * (1.0 - h[j] * h[j]);
                g[12 + j] += dz;
                g[2 * j] += dz * row[0];
                g[2 * j + 1] += dz * row[1];
            }
        }
        lp
    }
}

const N: usize = 24;
#[derive(Deserialize)]
struct GaussianProcess {
    sq_dist: [[f64; N]; N],
    y_obs: [f64; N],
}
impl GaussianProcess {
    fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = scale(x[0], 2.0, &mut g[0])
            + normal(x[1], 0.0, 0.7, &mut g[1])
            + scale(x[2], 1.0, &mut g[2]);
        let alpha = x[0].exp();
        let inv_l2 = (-2.0 * x[1]).exp();
        let inv_s2 = (-2.0 * x[2]).exp();
        let z = &x[3..];
        lp -= 0.5 * dot(z, z) + N as f64 * (2.0 * HALF_LOG_2PI + x[2]);
        let mut l = [[0.0; N]; N];
        let mut dl = [[0.0; N]; N];
        // Only log lengthscale affects L. Differentiate the triangular
        // recurrence directly, keeping dL/dlog(ell) alongside L.
        for i in 0..N {
            for j in 0..=i {
                let dist = self.sq_dist[i][j] * inv_l2;
                let kernel = (-0.5 * dist).exp();
                let mut r = if i == j { 1.0 + 1e-6 } else { kernel };
                let mut dr = kernel * dist;
                for k in 0..j {
                    r -= l[i][k] * l[j][k];
                    dr -= dl[i][k] * l[j][k] + l[i][k] * dl[j][k];
                }
                if i == j {
                    l[i][i] = r.sqrt();
                    dl[i][i] = 0.5 * dr / l[i][i];
                } else {
                    l[i][j] = r / l[j][j];
                    dl[i][j] = (dr - l[i][j] * dl[j][j]) / l[j][j];
                }
            }
            let f = alpha * dot(&l[i][..=i], z);
            let r = self.y_obs[i] - f;
            let df = r * inv_s2;
            lp -= 0.5 * r * df;
            g[0] += df * f;
            g[1] += df * alpha * dot(&dl[i][..=i], z);
            g[2] += r * df - 1.0;
            g[3 + i] -= z[i];
            for j in 0..=i {
                g[3 + j] += alpha * l[i][j] * df;
            }
        }
        lp
    }
}

// Both held-out classification targets use eight tanh units. Training labels
// are binary for the single logit and one-based for the softmax (Stan data).
#[derive(Deserialize)]
struct Classifier<const D: usize, const C: usize> {
    #[serde(rename = "X_train")]
    features: Vec<Vec<f64>>,
    y_train: Vec<usize>,
}

impl<const D: usize, const C: usize> Classifier<D, C> {
    const B1: usize = D * 8;
    const W2: usize = Self::B1 + 8;
    const B2: usize = Self::W2 + C * 8;
    const TAU: usize = Self::B2 + C;

    fn build(path: &Path) -> Result<Box<dyn OracleTarget>, String> {
        let p: Self = read_json(path)?;
        if p.features.len() != p.y_train.len()
            || p.features.iter().any(|row| row.len() != D)
            || p.y_train.iter().any(|&y| y > C || (C > 1 && y == 0))
        {
            return Err("invalid classifier data".into());
        }
        Ok(joint(Self::TAU + 2, move |x, g| p.eval(x, g)))
    }

    fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for (layer, weights) in [0..Self::B1, Self::W2..Self::B2].into_iter().enumerate() {
            let t = Self::TAU + layer;
            lp += normal(x[t], 0.0, 1.0, &mut g[t]);
            let inv = (-2.0 * x[t]).exp();
            for i in weights {
                let sq = x[i] * x[i] * inv;
                lp -= 0.5 * sq + x[t] + HALF_LOG_2PI;
                g[i] -= x[i] * inv;
                g[t] += sq - 1.0;
            }
        }
        for i in (Self::B1..Self::W2).chain(Self::B2..Self::TAU) {
            lp += normal(x[i], 0.0, 2.0, &mut g[i]);
        }

        for (row, &y) in self.features.iter().zip(&self.y_train) {
            let hidden: [f64; 8] = std::array::from_fn(|h| {
                (dot(row, &x[h * D..(h + 1) * D]) + x[Self::B1 + h]).tanh()
            });
            let mut delta: [f64; C] = std::array::from_fn(|c| {
                let start = Self::W2 + c * 8;
                dot(&hidden, &x[start..start + 8]) + x[Self::B2 + c]
            });
            if C == 1 {
                lp -= softplus((1.0 - 2.0 * y as f64) * delta[0]);
                delta[0] = y as f64 - sigmoid(delta[0]);
            } else {
                let max = delta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lse = max + delta.iter().map(|z| (z - max).exp()).sum::<f64>().ln();
                lp += delta[y - 1] - lse;
                for d in &mut delta {
                    *d = -(*d - lse).exp();
                }
                delta[y - 1] += 1.0;
            }
            let mut back = [0.0; 8];
            for (c, d) in delta.into_iter().enumerate() {
                g[Self::B2 + c] += d;
                for h in 0..8 {
                    let i = Self::W2 + c * 8 + h;
                    g[i] += d * hidden[h];
                    back[h] += d * x[i];
                }
            }
            for h in 0..8 {
                let dz = back[h] * (1.0 - hidden[h].powi(2));
                g[Self::B1 + h] += dz;
                for (j, v) in row.iter().enumerate() {
                    g[h * D + j] += dz * v;
                }
            }
        }
        lp
    }
}
