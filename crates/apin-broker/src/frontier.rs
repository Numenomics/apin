//! Frontier posterior targets and the affine change of variables used by the broker.
//! The parent supplies data and rotations through --target-json.

mod applied;
mod sealed;

use std::cell::Cell;
use std::f64::consts::PI;
use std::path::Path;

use rayon::prelude::*;
use serde::Deserialize;

use crate::target::{OracleTarget, SyntheticBimodal2DTarget, SyntheticGaussianTarget};

/// Names accepted by `--synthetic` (plus `gaussian:DIM`).
pub const SYNTHETIC_NAMES: &[&str] = &[
    "bimodal2d",
    "exact_bimodal_2d",
    "exact_multimodal_4d",
    "exact_student_t_4d",
    "exact_funnel_10d",
    "ill_cond_gaussian_100d",
    "student_t_mix_10d",
    "exact_blr_5d",
    "friends_few_group_j4",
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_gp_lengthscale_funnel",
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
    "val_rotated_multidriver_funnel_16d",
    "val_twisted_banana_12d",
    "val_logistic_tail_bimodal_8d",
    "holdout_crossed_hierarchy_20d",
    "holdout_skew_anisotropic_64d",
    "holdout_laplace_multimodal_10d",
];

thread_local! {
    static JOINT_WORKERS: Cell<usize> = const { Cell::new(1) };
}

struct WorkersGuard(usize);

impl WorkersGuard {
    fn set(workers: usize) -> Self {
        let prev = JOINT_WORKERS.with(|c| {
            let old = c.get();
            c.set(workers.max(1));
            old
        });
        Self(prev)
    }
}

impl Drop for WorkersGuard {
    fn drop(&mut self) {
        JOINT_WORKERS.with(|c| c.set(self.0));
    }
}

/// Build a built-in target by name, loading exported Python parameters where required.
pub fn build_synthetic(
    spec: &str,
    workers: usize,
    target_json: Option<&Path>,
) -> Result<Box<dyn OracleTarget>, String> {
    if let Some(path) = target_json {
        if matches!(spec, "ill_cond_gaussian_100d" | "exact_blr_5d") {
            return Ok(Box::new(PrecisionGaussianTarget::from_json(path)?));
        }
        let _guard = WorkersGuard::set(workers);
        if spec.starts_with("friends_") {
            return applied::build(spec, path);
        }
        if spec.starts_with("val_") || spec.starts_with("holdout_") {
            return sealed::build(spec, path);
        }
        return Err(format!("--target-json is not used by --synthetic {spec}"));
    }
    Ok(match spec {
        "bimodal2d" | "exact_bimodal_2d" => Box::new(SyntheticBimodal2DTarget::new(workers)),
        "exact_multimodal_4d" => Box::new(IsoMixtureTarget::multimodal_4d()),
        "exact_student_t_4d" => Box::new(StudentTTarget::new(4, 1.5, 0.5)),
        "exact_funnel_10d" => Box::new(FunnelTarget::new(10, 3.0)),
        "student_t_mix_10d" => Box::new(IsoMixtureTarget::student_t_mix_10d()),
        name if SYNTHETIC_NAMES.contains(&name) => return Err(format!("{name} needs --target-json")),
        other => match other.strip_prefix("gaussian:") {
            Some(d) => Box::new(SyntheticGaussianTarget::new(
                d.parse().map_err(|_| format!("invalid gaussian:DIM in {other}"))?,
                workers,
            )),
            None => return Err(format!("unknown --synthetic target {other}; expected one of {SYNTHETIC_NAMES:?} or gaussian:DIM")),
        },
    })
}

/// Adapter for targets that calculate the density and gradient together.
struct JointTarget<F> {
    dim: usize,
    eval: F,
    pool: Option<rayon::ThreadPool>,
}

impl<F> JointTarget<F> {
    fn with_workers(dim: usize, workers: usize, eval: F) -> Self {
        let pool = if workers > 1 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .ok()
        } else {
            None
        };
        Self { dim, eval, pool }
    }
}

fn joint(
    dim: usize,
    eval: impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync + 'static,
) -> Box<dyn OracleTarget> {
    let workers = JOINT_WORKERS.with(Cell::get);
    Box::new(JointTarget::with_workers(dim, workers, eval))
}

impl<F: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync> OracleTarget for JointTarget<F> {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> Result<f64, String> {
        Ok((self.eval)(x, &mut vec![0.0; self.dim]))
    }
    fn log_density_gradient(&self, x: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g.fill(0.0);
        Ok((self.eval)(x, g))
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], out: &mut [f64]) -> Result<f64, String> {
        fd_hvp(self, x, v, out)
    }
    fn log_density_batch(&self, thetas: &[f64], n_rows: usize) -> Result<Vec<f64>, String> {
        let d = self.dim;
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref pool) = self.pool {
            if n_rows >= 4 {
                return Ok(pool.install(|| {
                    (0..n_rows)
                        .into_par_iter()
                        .map_init(
                            || vec![0.0; d],
                            |g, i| {
                                g.fill(0.0);
                                (self.eval)(&thetas[i * d..(i + 1) * d], g)
                            },
                        )
                        .collect()
                }));
            }
        }
        let mut g = vec![0.0; d];
        let mut lps = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            g.fill(0.0);
            lps.push((self.eval)(&thetas[i * d..(i + 1) * d], &mut g));
        }
        Ok(lps)
    }
    fn log_density_gradient_batch(
        &self,
        thetas: &[f64],
        n_rows: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let d = self.dim;
        if n_rows == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut lps = vec![0.0f64; n_rows];
        let mut grads = vec![0.0f64; n_rows * d];
        if d == 0 {
            for (i, lp) in lps.iter_mut().enumerate() {
                *lp = (self.eval)(&thetas[i * d..i * d], &mut []);
            }
            return Ok((lps, grads));
        }
        if let Some(ref pool) = self.pool {
            if n_rows >= 4 {
                pool.install(|| {
                    lps.par_iter_mut()
                        .zip(grads.par_chunks_exact_mut(d))
                        .enumerate()
                        .for_each(|(i, (lp, g))| {
                            *lp = (self.eval)(&thetas[i * d..(i + 1) * d], g);
                        });
                });
                return Ok((lps, grads));
            }
        }
        for i in 0..n_rows {
            lps[i] = (self.eval)(
                &thetas[i * d..(i + 1) * d],
                &mut grads[i * d..(i + 1) * d],
            );
        }
        Ok((lps, grads))
    }
}

const HALF_LOG_2PI: f64 = 0.9189385332046727;

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn normal_cdf(x: f64) -> f64 {
    // SAFETY: libm erfc accepts every floating-point argument.
    0.5 * unsafe { erfc(-x * std::f64::consts::FRAC_1_SQRT_2) }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))
}

extern "C" {
    fn lgamma(x: f64) -> f64;
    fn erfc(x: f64) -> f64;
}

fn ln_gamma(x: f64) -> f64 {
    // SAFETY: libm `lgamma` is a pure function of its argument (only writes the global `signgam`).
    unsafe { lgamma(x) }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Central finite-difference HVP along `v` (step scaled to |v|), as `AffineTransformedOracle.hvp`.
fn fd_hvp(t: &dyn OracleTarget, theta: &[f64], v: &[f64], out: &mut [f64]) -> Result<f64, String> {
    let lp = t.log_density(theta)?;
    let norm = dot(v, v).sqrt();
    if norm == 0.0 {
        out.fill(0.0);
        return Ok(lp);
    }
    let h = 1e-5 / norm;
    let d = theta.len();
    let plus: Vec<f64> = (0..d).map(|i| theta[i] + h * v[i]).collect();
    let minus: Vec<f64> = (0..d).map(|i| theta[i] - h * v[i]).collect();
    let (mut gp, mut gm) = (vec![0.0; d], vec![0.0; d]);
    t.log_density_gradient(&plus, &mut gp)?;
    t.log_density_gradient(&minus, &mut gm)?;
    for i in 0..d {
        out[i] = (gp[i] - gm[i]) / (2.0 * h);
    }
    Ok(lp)
}

// ---------------------------------------------------------------------------
// Isotropic mixtures: exact_multimodal_4d (Gaussian) and student_t_mix_10d (Student-t)
// ---------------------------------------------------------------------------

/// Component log-density as a function of the squared distance r2 = |x - c_k|^2.
enum Profile {
    /// `log_norm - 0.5 * inv_var * r2`
    Gaussian { inv_var: f64 },
    /// `log_norm - 0.5 * (nu + d) * log1p(inv_scale2 * r2 / nu)`
    StudentT { nu: f64, inv_scale2: f64 },
}

pub struct IsoMixtureTarget {
    dim: usize,
    log_weights: Vec<f64>,
    centers: Vec<Vec<f64>>,
    log_norm: f64,
    profile: Profile,
}

impl IsoMixtureTarget {
    pub fn multimodal_4d() -> Self {
        let var = 0.9f64 * 0.9;
        Self {
            dim: 4,
            log_weights: [0.45f64, 0.35, 0.20].iter().map(|w| w.ln()).collect(),
            centers: vec![
                vec![-3.5, -3.5, 0.0, 0.0],
                vec![3.5, 3.5, 0.0, 0.0],
                vec![0.0, 0.0, 4.0, -4.0],
            ],
            log_norm: -0.5 * 4.0 * (2.0 * PI * var).ln(),
            profile: Profile::Gaussian { inv_var: 1.0 / var },
        }
    }

    pub fn student_t_mix_10d() -> Self {
        let (d, nu, scale) = (10usize, 3.0f64, 0.85f64);
        let mut centers = vec![vec![0.0; d]; 3];
        centers[0][..2].copy_from_slice(&[-3.0, -3.0]);
        centers[1][..2].copy_from_slice(&[3.0, 3.0]);
        centers[2][2..4].copy_from_slice(&[3.5, -3.5]);
        Self {
            dim: d,
            log_weights: [0.45f64, 0.35, 0.20].iter().map(|w| w.ln()).collect(),
            centers,
            log_norm: ln_gamma(0.5 * (nu + d as f64)) - ln_gamma(0.5 * nu)
                - 0.5 * d as f64 * (nu * PI * scale * scale).ln(),
            profile: Profile::StudentT { nu, inv_scale2: 1.0 / (scale * scale) },
        }
    }

    /// (component log-density, d log-density / d diff factor) for squared distance r2.
    #[inline]
    fn component(&self, r2: f64) -> (f64, f64) {
        match self.profile {
            Profile::Gaussian { inv_var } => (self.log_norm - 0.5 * inv_var * r2, -inv_var),
            Profile::StudentT { nu, inv_scale2 } => {
                let q = inv_scale2 * r2;
                let a = nu + self.dim as f64;
                (self.log_norm - 0.5 * a * (q / nu).ln_1p(), -(a / (nu + q)) * inv_scale2)
            }
        }
    }

    fn eval(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let k = self.centers.len();
        let mut lps = [0.0f64; 3];
        let mut factors = [0.0f64; 3];
        for c in 0..k {
            let r2: f64 = x.iter().zip(&self.centers[c]).map(|(xi, ci)| (xi - ci) * (xi - ci)).sum();
            let (lp, f) = self.component(r2);
            lps[c] = self.log_weights[c] + lp;
            factors[c] = f;
        }
        let m = lps[..k].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + lps[..k].iter().map(|l| (l - m).exp()).sum::<f64>().ln();
        if let Some(g) = grad {
            g.fill(0.0);
            for c in 0..k {
                let w = (lps[c] - lse).exp() * factors[c];
                for (gi, (xi, ci)) in g.iter_mut().zip(x.iter().zip(&self.centers[c])) {
                    *gi += w * (xi - ci);
                }
            }
        }
        lse
    }
}

impl OracleTarget for IsoMixtureTarget {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        Ok(self.eval(theta, None))
    }
    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        Ok(self.eval(theta, Some(grad_out)))
    }
    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        fd_hvp(self, theta, v, hvp_out)
    }
}

// ---------------------------------------------------------------------------
// exact_student_t_4d: multivariate t(nu, 0, Sigma) with Sigma_ij = rho^|i-j|
// ---------------------------------------------------------------------------

pub struct StudentTTarget {
    dim: usize,
    nu: f64,
    prec: Vec<f64>,
    log_norm: f64,
}

impl StudentTTarget {
    pub fn new(dim: usize, nu: f64, rho: f64) -> Self {
        // AR(1) correlation: closed-form tridiagonal precision and log-determinant.
        let s = 1.0 / (1.0 - rho * rho);
        let mut prec = vec![0.0; dim * dim];
        for i in 0..dim {
            let edge = i == 0 || i + 1 == dim;
            prec[i * dim + i] = if edge { s } else { (1.0 + rho * rho) * s };
            if i + 1 < dim {
                prec[i * dim + i + 1] = -rho * s;
                prec[(i + 1) * dim + i] = -rho * s;
            }
        }
        let logdet = (dim as f64 - 1.0) * (1.0 - rho * rho).ln();
        let df = dim as f64;
        Self {
            dim,
            nu,
            prec,
            log_norm: ln_gamma(0.5 * (nu + df)) - ln_gamma(0.5 * nu) - 0.5 * df * (nu * PI).ln() - 0.5 * logdet,
        }
    }

    fn eval(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let d = self.dim;
        let px: Vec<f64> = (0..d).map(|i| dot(&self.prec[i * d..(i + 1) * d], x)).collect();
        let q = dot(x, &px);
        let a = self.nu + d as f64;
        if let Some(g) = grad {
            let f = -(a / (self.nu + q));
            for i in 0..d {
                g[i] = f * px[i];
            }
        }
        self.log_norm - 0.5 * a * (q / self.nu).ln_1p()
    }
}

impl OracleTarget for StudentTTarget {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        Ok(self.eval(theta, None))
    }
    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        Ok(self.eval(theta, Some(grad_out)))
    }
    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        fd_hvp(self, theta, v, hvp_out)
    }
}

// ---------------------------------------------------------------------------
// exact_funnel_10d: v ~ N(0, 3^2), x_1..9 | v ~ N(0, exp(v)); |v| > 60 is outside support
// ---------------------------------------------------------------------------

pub struct FunnelTarget {
    dim: usize,
    v_var: f64,
}

impl FunnelTarget {
    pub fn new(dim: usize, v_sd: f64) -> Self {
        Self { dim, v_var: v_sd * v_sd }
    }

    fn eval(&self, th: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let v = th[0];
        if v.abs() > 60.0 {
            if let Some(g) = grad {
                g.fill(f64::NAN);
            }
            return f64::NEG_INFINITY;
        }
        let n = (self.dim - 1) as f64;
        let inv_ev = (-v).exp();
        let sq: f64 = th[1..].iter().map(|x| x * x).sum();
        let lp_v = -0.5 * (2.0 * PI * self.v_var).ln() - 0.5 * (v * v) / self.v_var;
        let lp_x = -n * (0.5 * (2.0 * PI).ln() + 0.5 * v) - 0.5 * inv_ev * sq;
        if let Some(g) = grad {
            g[0] = -v / self.v_var - 0.5 * n + 0.5 * inv_ev * sq;
            for (gi, xi) in g[1..].iter_mut().zip(&th[1..]) {
                *gi = -inv_ev * xi;
            }
        }
        lp_v + lp_x
    }
}

impl OracleTarget for FunnelTarget {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        Ok(self.eval(theta, None))
    }
    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        Ok(self.eval(theta, Some(grad_out)))
    }
    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        fd_hvp(self, theta, v, hvp_out)
    }
}

// ---------------------------------------------------------------------------
// ill_cond_gaussian_100d: N(mean, prec^-1) with parent-supplied parameters
// ---------------------------------------------------------------------------

pub struct PrecisionGaussianTarget {
    mean: Vec<f64>,
    prec: Vec<f64>,
    log_norm: f64,
}

#[derive(Deserialize)]
struct GaussianParams {
    mean: Vec<f64>,
    prec: Vec<Vec<f64>>,
    log_norm: f64,
}

impl PrecisionGaussianTarget {
    pub fn from_json(path: &Path) -> Result<Self, String> {
        let p: GaussianParams = read_json(path)?;
        let d = p.mean.len();
        if d == 0 || p.prec.len() != d || p.prec.iter().any(|r| r.len() != d) {
            return Err(format!("target JSON: prec must be {d}x{d}"));
        }
        let prec: Vec<f64> = p.prec.into_iter().flatten().collect();
        if !(p.log_norm.is_finite() && p.mean.iter().chain(&prec).all(|v| v.is_finite())) {
            return Err("target JSON: parameters must be finite".to_string());
        }
        Ok(Self { mean: p.mean, prec, log_norm: p.log_norm })
    }

    fn eval(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let d = self.mean.len();
        let diff: Vec<f64> = x.iter().zip(&self.mean).map(|(a, m)| a - m).collect();
        let pd: Vec<f64> = (0..d).map(|i| dot(&self.prec[i * d..(i + 1) * d], &diff)).collect();
        if let Some(g) = grad {
            for i in 0..d {
                g[i] = -pd[i];
            }
        }
        self.log_norm - 0.5 * dot(&diff, &pd)
    }
}

impl OracleTarget for PrecisionGaussianTarget {
    fn dim(&self) -> usize {
        self.mean.len()
    }
    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        Ok(self.eval(theta, None))
    }
    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        Ok(self.eval(theta, Some(grad_out)))
    }
    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        let d = self.mean.len();
        for i in 0..d {
            hvp_out[i] = -dot(&self.prec[i * d..(i + 1) * d], v);
        }
        Ok(self.eval(theta, None))
    }
}

// ---------------------------------------------------------------------------
// Secret affine reparameterization u = A z + b (the worker only ever sees z-space)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct AffineParams {
    A: Vec<Vec<f64>>,
    b: Vec<f64>,
    log_abs_det_A: f64,
}

/// `log p_z(z) = log p_u(A z + b) + log|det A|`, `grad_z = A^T grad_u`,
/// `H_z v = A^T H_u (A v)`, matching `harness.model_bench.UnconstrainedAffineTransform`.
pub struct AffineWrappedTarget {
    inner: Box<dyn OracleTarget>,
    a: Vec<f64>, // row-major d x d
    b: Vec<f64>,
    log_abs_det_a: f64,
}

impl AffineWrappedTarget {
    pub fn new(inner: Box<dyn OracleTarget>, a: Vec<f64>, b: Vec<f64>, log_abs_det_a: f64) -> Result<Self, String> {
        let d = inner.dim();
        if b.len() != d || a.len() != d * d {
            return Err(format!("affine transform must be {d}x{d} + {d} for a {d}-dim target"));
        }
        if !(log_abs_det_a.is_finite() && a.iter().chain(&b).all(|v| v.is_finite())) {
            return Err("affine transform parameters must be finite".to_string());
        }
        Ok(Self { inner, a, b, log_abs_det_a })
    }

    /// Load `{"A": [[...]], "b": [...], "log_abs_det_A": f}` (written by the trusted parent).
    pub fn from_json(inner: Box<dyn OracleTarget>, path: &Path) -> Result<Self, String> {
        let p: AffineParams = read_json(path)?;
        let d = p.b.len();
        if p.A.len() != d || p.A.iter().any(|r| r.len() != d) {
            return Err(format!("affine JSON: A must be {d}x{d}"));
        }
        Self::new(inner, p.A.into_iter().flatten().collect(), p.b, p.log_abs_det_A)
    }

    fn z_to_u(&self, z: &[f64], u: &mut [f64]) {
        let d = self.b.len();
        for i in 0..d {
            u[i] = dot(&self.a[i * d..(i + 1) * d], z) + self.b[i];
        }
    }

    /// out = A^T g
    fn at_mul(&self, g: &[f64], out: &mut [f64]) {
        let d = self.b.len();
        out.fill(0.0);
        for i in 0..d {
            let gi = g[i];
            for (o, aij) in out.iter_mut().zip(&self.a[i * d..(i + 1) * d]) {
                *o += aij * gi;
            }
        }
    }

    fn rows_to_u(&self, zs: &[f64], n_rows: usize) -> Vec<f64> {
        let d = self.b.len();
        let mut us = vec![0.0; n_rows * d];
        for r in 0..n_rows {
            self.z_to_u(&zs[r * d..(r + 1) * d], &mut us[r * d..(r + 1) * d]);
        }
        us
    }
}

impl OracleTarget for AffineWrappedTarget {
    fn dim(&self) -> usize {
        self.b.len()
    }

    fn parallel_mode(&self) -> &'static str {
        self.inner.parallel_mode()
    }

    fn log_density(&self, z: &[f64]) -> Result<f64, String> {
        let mut u = vec![0.0; self.b.len()];
        self.z_to_u(z, &mut u);
        Ok(self.inner.log_density(&u)? + self.log_abs_det_a)
    }

    fn log_density_gradient(&self, z: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        let d = self.b.len();
        let (mut u, mut gu) = (vec![0.0; d], vec![0.0; d]);
        self.z_to_u(z, &mut u);
        let lp = self.inner.log_density_gradient(&u, &mut gu)?;
        self.at_mul(&gu, grad_out);
        Ok(lp + self.log_abs_det_a)
    }

    fn log_density_hvp(&self, z: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        let d = self.b.len();
        let (mut u, mut av, mut hu) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        self.z_to_u(z, &mut u);
        for i in 0..d {
            av[i] = dot(&self.a[i * d..(i + 1) * d], v);
        }
        let lp = self.inner.log_density_hvp(&u, &av, &mut hu)?;
        self.at_mul(&hu, hvp_out);
        Ok(lp + self.log_abs_det_a)
    }

    fn log_density_batch(&self, zs: &[f64], n_rows: usize) -> Result<Vec<f64>, String> {
        let mut lps = self.inner.log_density_batch(&self.rows_to_u(zs, n_rows), n_rows)?;
        lps.iter_mut().for_each(|lp| *lp += self.log_abs_det_a);
        Ok(lps)
    }

    fn log_density_gradient_batch(&self, zs: &[f64], n_rows: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
        let d = self.b.len();
        let (mut lps, gus) = self.inner.log_density_gradient_batch(&self.rows_to_u(zs, n_rows), n_rows)?;
        let mut gzs = vec![0.0; n_rows * d];
        for r in 0..n_rows {
            lps[r] += self.log_abs_det_a;
            self.at_mul(&gus[r * d..(r + 1) * d], &mut gzs[r * d..(r + 1) * d]);
        }
        Ok((lps, gzs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fd_grad_check(t: &dyn OracleTarget, x: &[f64]) {
        let d = t.dim();
        let mut g = vec![0.0; d];
        t.log_density_gradient(x, &mut g).unwrap();
        for i in 0..d {
            let h = 1e-6;
            let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
            xp[i] += h;
            xm[i] -= h;
            let fd = (t.log_density(&xp).unwrap() - t.log_density(&xm).unwrap()) / (2.0 * h);
            assert!((fd - g[i]).abs() < 1e-5 * (1.0 + g[i].abs()), "coord {i}: fd {fd} vs grad {}", g[i]);
        }
    }

    fn point(d: usize, s: f64) -> Vec<f64> {
        (0..d).map(|i| ((i as f64 + 1.0) * s).sin() * 1.3).collect()
    }

    #[test]
    fn frontier_targets_have_consistent_gradients() {
        for name in ["exact_bimodal_2d", "exact_multimodal_4d", "exact_student_t_4d", "exact_funnel_10d", "student_t_mix_10d"] {
            let t = build_synthetic(name, 1, None).unwrap();
            for s in [0.37, 1.1, 2.9] {
                fd_grad_check(t.as_ref(), &point(t.dim(), s));
            }
        }
    }

    #[test]
    fn affine_wrapper_obeys_change_of_variables() {
        let d = 4;
        let a: Vec<f64> = (0..d * d).map(|k| if k % (d + 1) == 0 { 1.5 } else { 0.1 * (k as f64).sin() }).collect();
        let b = vec![0.3, -0.7, 1.1, 0.0];
        let t = AffineWrappedTarget::new(build_synthetic("exact_multimodal_4d", 1, None).unwrap(), a, b, 0.25).unwrap();
        let z = point(d, 0.8);
        fd_grad_check(&t, &z);
        let (lps, gs) = t.log_density_gradient_batch(&z, 1).unwrap();
        let mut g = vec![0.0; d];
        assert_eq!(t.log_density_gradient(&z, &mut g).unwrap(), lps[0]);
        assert_eq!(g, gs);
    }

    #[test]
    fn funnel_outside_support_is_neg_inf() {
        let t = FunnelTarget::new(10, 3.0);
        let mut x = vec![0.0; 10];
        x[0] = 61.0;
        assert_eq!(t.log_density(&x).unwrap(), f64::NEG_INFINITY);
    }

    #[test]
    fn unknown_or_misparameterized_targets_are_rejected() {
        assert!(build_synthetic("nope", 1, None).is_err());
        assert!(build_synthetic("ill_cond_gaussian_100d", 1, None).is_err());
        assert!(build_synthetic("exact_funnel_10d", 1, Some(Path::new("x.json"))).is_err());
    }

    #[test]
    fn joint_target_parallel_batch_matches_sequential_across_batch_sizes() {
        let eval_fn = |x: &[f64], g: &mut [f64]| -> f64 {
            let mut lp = 0.0;
            for i in 0..x.len() {
                let w = 1.0 + 0.1 * (i as f64);
                lp -= 0.5 * w * x[i] * x[i];
                g[i] = -w * x[i];
            }
            lp
        };

        let dim = 16;
        let seq = JointTarget::with_workers(dim, 1, eval_fn);
        let par = JointTarget::with_workers(dim, 4, eval_fn);

        for n_rows in [0usize, 1, 3, 4, 17, 64] {
            let thetas: Vec<f64> = (0..n_rows * dim)
                .map(|k| ((k as f64) * 0.37).sin() * 1.5)
                .collect();

            let (seq_lps, seq_gs) = seq.log_density_gradient_batch(&thetas, n_rows).unwrap();
            let (par_lps, par_gs) = par.log_density_gradient_batch(&thetas, n_rows).unwrap();
            assert_eq!(seq_lps.len(), n_rows);
            assert_eq!(seq_gs.len(), n_rows * dim);
            for (a, b) in seq_lps.iter().zip(&par_lps) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in seq_gs.iter().zip(&par_gs) {
                assert_eq!(a.to_bits(), b.to_bits());
            }

            let seq_d = seq.log_density_batch(&thetas, n_rows).unwrap();
            let par_d = par.log_density_batch(&thetas, n_rows).unwrap();
            for (a, b) in seq_d.iter().zip(&par_d) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in seq_d.iter().zip(&seq_lps) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        // Verify WorkersGuard restores thread-local state even on build_synthetic error.
        let _ = build_synthetic("friends_few_group_j4", 4, Some(Path::new("/nonexistent.json")));
        assert_eq!(JOINT_WORKERS.with(Cell::get), 1);
    }
}
