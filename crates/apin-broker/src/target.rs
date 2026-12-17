//! Oracle target backends: built-in exact targets + direct BridgeStan 2.9.0 C ABI.
//!
//! Thread-safety contract for BridgeStan (`cpu-N`):
//! Stan's autodiff arena is process-global unless compiled with `STAN_THREADS=true`.
//! `BridgeStanTarget` inspects `bs_model_info()` at load time:
//! - If `STAN_THREADS=true` is present AND `n_workers > 1`, batched ops dispatch across
//!   a `rayon::ThreadPool` sharing the thread-safe `bs_model*`.
//! - If `STAN_THREADS=true` is NOT present AND `n_workers > 1`, `BridgeStanTarget` NEVER
//!   runs concurrent autodiff in one process; instead it spawns a pinned `N`-process pool
//!   (`apin-broker --eval-worker --so ... --data ...`) where each process owns its own
//!   isolated Stan autodiff arena.

use std::ffi::{CStr, CString};
use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::os::raw::{c_char, c_double, c_int, c_uint, c_void};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use libloading::{Library, Symbol};
use rayon::prelude::*;

pub use crate::frontier::{build_synthetic, AffineWrappedTarget, SYNTHETIC_NAMES};

/// Unified parent-owned oracle backend.
pub trait OracleTarget: Send + Sync {
    fn dim(&self) -> usize;
    fn log_density(&self, theta: &[f64]) -> Result<f64, String>;
    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String>;
    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String>;

    fn parallel_mode(&self) -> &'static str {
        "threads"
    }

    fn log_density_batch(&self, thetas: &[f64], n_rows: usize) -> Result<Vec<f64>, String> {
        let d = self.dim();
        let mut lps = vec![0.0f64; n_rows];
        for i in 0..n_rows {
            lps[i] = self.log_density(&thetas[i * d..(i + 1) * d])?;
        }
        Ok(lps)
    }

    fn log_density_gradient_batch(
        &self,
        thetas: &[f64],
        n_rows: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let d = self.dim();
        let mut lps = vec![0.0f64; n_rows];
        let mut grads = vec![0.0f64; n_rows * d];
        for i in 0..n_rows {
            lps[i] = self.log_density_gradient(
                &thetas[i * d..(i + 1) * d],
                &mut grads[i * d..(i + 1) * d],
            )?;
        }
        Ok((lps, grads))
    }
}

// ---------------------------------------------------------------------------
// Built-in Synthetic Exact Targets (fast unit tests, zero Stan compilation)
// ---------------------------------------------------------------------------

/// Standard isotropic Gaussian N(0, I_d) for fast protocol and parallelism tests.
pub struct SyntheticGaussianTarget {
    dim: usize,
    log_norm: f64,
    pool: Option<rayon::ThreadPool>,
}

impl SyntheticGaussianTarget {
    pub fn new(dim: usize, n_workers: usize) -> Self {
        let pool = if n_workers > 1 {
            rayon::ThreadPoolBuilder::new().num_threads(n_workers).build().ok()
        } else {
            None
        };
        Self {
            dim,
            log_norm: -0.5 * (dim as f64) * (2.0 * std::f64::consts::PI).ln(),
            pool,
        }
    }
}

impl OracleTarget for SyntheticGaussianTarget {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        let sq: f64 = theta.iter().map(|x| x * x).sum();
        Ok(self.log_norm - 0.5 * sq)
    }

    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        let mut sq = 0.0;
        for (x, g) in theta.iter().zip(grad_out.iter_mut()) {
            sq += x * x;
            *g = -x;
        }
        Ok(self.log_norm - 0.5 * sq)
    }

    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        let lp = self.log_density(theta)?;
        for (vi, hi) in v.iter().zip(hvp_out.iter_mut()) {
            *hi = -vi;
        }
        Ok(lp)
    }

    fn log_density_batch(&self, thetas: &[f64], n_rows: usize) -> Result<Vec<f64>, String> {
        let d = self.dim;
        if let Some(ref pool) = self.pool {
            pool.install(|| {
                (0..n_rows)
                    .into_par_iter()
                    .map(|i| self.log_density(&thetas[i * d..(i + 1) * d]))
                    .collect()
            })
        } else {
            (0..n_rows)
                .map(|i| self.log_density(&thetas[i * d..(i + 1) * d]))
                .collect()
        }
    }

    fn log_density_gradient_batch(
        &self,
        thetas: &[f64],
        n_rows: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let d = self.dim;
        if let Some(ref pool) = self.pool {
            let mut lps = vec![0.0f64; n_rows];
            let mut grads = vec![0.0f64; n_rows * d];
            pool.install(|| {
                lps.par_iter_mut()
                    .zip(grads.par_chunks_exact_mut(d))
                    .enumerate()
                    .try_for_each(|(i, (lp, g))| {
                        *lp = self.log_density_gradient(&thetas[i * d..(i + 1) * d], g)?;
                        Ok::<(), String>(())
                    })
            })?;
            Ok((lps, grads))
        } else {
            let mut lps = vec![0.0f64; n_rows];
            let mut grads = vec![0.0f64; n_rows * d];
            for i in 0..n_rows {
                lps[i] = self.log_density_gradient(
                    &thetas[i * d..(i + 1) * d],
                    &mut grads[i * d..(i + 1) * d],
                )?;
            }
            Ok((lps, grads))
        }
    }
}

/// Exact separated 2D Gaussian mixture matching `apin_eval.slice0.ExactBimodalTarget`.
pub struct SyntheticBimodal2DTarget {
    pool: Option<rayon::ThreadPool>,
}

impl SyntheticBimodal2DTarget {
    pub fn new(n_workers: usize) -> Self {
        let pool = if n_workers > 1 {
            rayon::ThreadPoolBuilder::new().num_threads(n_workers).build().ok()
        } else {
            None
        };
        Self { pool }
    }

    #[inline]
    fn eval_point(x: &[f64]) -> (f64, [f64; 2]) {
        // Sigma = [[1.0, 0.3], [0.3, 1.0]], det = 0.91
        const DET: f64 = 0.91;
        const INV00: f64 = 1.0 / DET;
        const INV01: f64 = -0.3 / DET;
        let log_norm = -0.5 * (2.0 * (2.0 * std::f64::consts::PI).ln() + DET.ln());

        let d0x = x[0] + 4.0;
        let d0y = x[1] + 4.0;
        let p0x = INV00 * d0x + INV01 * d0y;
        let p0y = INV01 * d0x + INV00 * d0y;
        let lp0 = log_norm - 0.5 * (d0x * p0x + d0y * p0y);

        let d1x = x[0] - 4.0;
        let d1y = x[1] - 4.0;
        let p1x = INV00 * d1x + INV01 * d1y;
        let p1y = INV01 * d1x + INV00 * d1y;
        let lp1 = log_norm - 0.5 * (d1x * p1x + d1y * p1y);

        let m = lp0.max(lp1);
        let lse = m + ((lp0 - m).exp() + (lp1 - m).exp()).ln();
        let w0 = (lp0 - lse).exp();
        let w1 = (lp1 - lse).exp();
        let gx = -(w0 * p0x + w1 * p1x);
        let gy = -(w0 * p0y + w1 * p1y);
        (lse - 2.0f64.ln(), [gx, gy])
    }
}

impl OracleTarget for SyntheticBimodal2DTarget {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        Ok(Self::eval_point(theta).0)
    }

    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        let (lp, g) = Self::eval_point(theta);
        grad_out[0] = g[0];
        grad_out[1] = g[1];
        Ok(lp)
    }

    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        // Central finite-difference HVP for synthetic bimodal target
        let eps = 1e-6;
        let (lp, _) = Self::eval_point(theta);
        let xp = [theta[0] + eps * v[0], theta[1] + eps * v[1]];
        let xm = [theta[0] - eps * v[0], theta[1] - eps * v[1]];
        let (_, gp) = Self::eval_point(&xp);
        let (_, gm) = Self::eval_point(&xm);
        hvp_out[0] = (gp[0] - gm[0]) / (2.0 * eps);
        hvp_out[1] = (gp[1] - gm[1]) / (2.0 * eps);
        Ok(lp)
    }

    fn log_density_gradient_batch(
        &self,
        thetas: &[f64],
        n_rows: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let mut lps = vec![0.0f64; n_rows];
        let mut grads = vec![0.0f64; n_rows * 2];
        if let Some(ref pool) = self.pool {
            pool.install(|| {
                lps.par_iter_mut()
                    .zip(grads.par_chunks_exact_mut(2))
                    .enumerate()
                    .for_each(|(i, (lp, g))| {
                        let (v, gv) = Self::eval_point(&thetas[i * 2..(i + 1) * 2]);
                        *lp = v;
                        g[0] = gv[0];
                        g[1] = gv[1];
                    });
            });
        } else {
            for i in 0..n_rows {
                let (v, gv) = Self::eval_point(&thetas[i * 2..(i + 1) * 2]);
                lps[i] = v;
                grads[i * 2] = gv[0];
                grads[i * 2 + 1] = gv[1];
            }
        }
        Ok((lps, grads))
    }
}

// ---------------------------------------------------------------------------
// Direct BridgeStan 2.9.0 C ABI Backend
// ---------------------------------------------------------------------------

type BsModelConstructFn = unsafe extern "C" fn(*const c_char, c_uint, *mut *mut c_char) -> *mut c_void;
type BsModelDestructFn = unsafe extern "C" fn(*mut c_void);
type BsFreeErrorMsgFn = unsafe extern "C" fn(*mut c_char);
type BsModelInfoFn = unsafe extern "C" fn(*const c_void) -> *const c_char;
type BsParamUncNumFn = unsafe extern "C" fn(*const c_void) -> c_int;
type BsLogDensityFn = unsafe extern "C" fn(*const c_void, bool, bool, *const c_double, *mut c_double, *mut *mut c_char) -> c_int;
type BsLogDensityGradFn = unsafe extern "C" fn(*const c_void, bool, bool, *const c_double, *mut c_double, *mut c_double, *mut *mut c_char) -> c_int;
type BsLogDensityHvpFn = unsafe extern "C" fn(*const c_void, bool, bool, *const c_double, *const c_double, *mut c_double, *mut c_double, *mut *mut c_char) -> c_int;

struct RawBridgeStan {
    _lib: Library,
    model: *mut c_void,
    dim: usize,
    stan_threads: bool,
    model_info: String,
    destruct: BsModelDestructFn,
    free_err: BsFreeErrorMsgFn,
    fn_log_density: BsLogDensityFn,
    fn_log_density_grad: BsLogDensityGradFn,
    fn_log_density_hvp: BsLogDensityHvpFn,
}

unsafe impl Send for RawBridgeStan {}
unsafe impl Sync for RawBridgeStan {}

impl Drop for RawBridgeStan {
    fn drop(&mut self) {
        if !self.model.is_null() {
            unsafe { (self.destruct)(self.model) };
            self.model = std::ptr::null_mut();
        }
    }
}

impl RawBridgeStan {
    fn load(so_path: &Path, data_path: Option<&Path>, seed: u32) -> Result<Self, String> {
        let lib = unsafe { Library::new(so_path) }
            .map_err(|e| format!("failed to load BridgeStan library {}: {e}", so_path.display()))?;

        let construct: BsModelConstructFn = unsafe {
            let s: Symbol<BsModelConstructFn> = lib.get(b"bs_model_construct\0")
                .map_err(|e| format!("missing bs_model_construct: {e}"))?;
            *s
        };
        let destruct: BsModelDestructFn = unsafe {
            let s: Symbol<BsModelDestructFn> = lib.get(b"bs_model_destruct\0")
                .map_err(|e| format!("missing bs_model_destruct: {e}"))?;
            *s
        };
        let free_err: BsFreeErrorMsgFn = unsafe {
            let s: Symbol<BsFreeErrorMsgFn> = lib.get(b"bs_free_error_msg\0")
                .map_err(|e| format!("missing bs_free_error_msg: {e}"))?;
            *s
        };
        let model_info_fn: BsModelInfoFn = unsafe {
            let s: Symbol<BsModelInfoFn> = lib.get(b"bs_model_info\0")
                .map_err(|e| format!("missing bs_model_info: {e}"))?;
            *s
        };
        let param_unc_num: BsParamUncNumFn = unsafe {
            let s: Symbol<BsParamUncNumFn> = lib.get(b"bs_param_unc_num\0")
                .map_err(|e| format!("missing bs_param_unc_num: {e}"))?;
            *s
        };
        let fn_log_density: BsLogDensityFn = unsafe {
            let s: Symbol<BsLogDensityFn> = lib.get(b"bs_log_density\0")
                .map_err(|e| format!("missing bs_log_density: {e}"))?;
            *s
        };
        let fn_log_density_grad: BsLogDensityGradFn = unsafe {
            let s: Symbol<BsLogDensityGradFn> = lib.get(b"bs_log_density_gradient\0")
                .map_err(|e| format!("missing bs_log_density_gradient: {e}"))?;
            *s
        };
        let fn_log_density_hvp: BsLogDensityHvpFn = unsafe {
            let s: Symbol<BsLogDensityHvpFn> = lib.get(b"bs_log_density_hessian_vector_product\0")
                .map_err(|e| format!("missing bs_log_density_hessian_vector_product: {e}"))?;
            *s
        };

        let data_cstr = match data_path {
            Some(p) => Some(CString::new(p.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?),
            None => None,
        };
        let data_ptr = data_cstr.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let model = unsafe { construct(data_ptr, seed, &mut err_ptr) };
        if model.is_null() {
            let msg = if !err_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                unsafe { free_err(err_ptr) };
                s
            } else {
                "bs_model_construct returned null".to_string()
            };
            return Err(msg);
        }

        let dim = unsafe { param_unc_num(model) };
        if dim <= 0 {
            unsafe { destruct(model) };
            return Err(format!("invalid bs_param_unc_num: {dim}"));
        }

        let info_ptr = unsafe { model_info_fn(model) };
        let model_info = if !info_ptr.is_null() {
            unsafe { CStr::from_ptr(info_ptr).to_string_lossy().into_owned() }
        } else {
            String::new()
        };
        // BridgeStan's bs_model_info() reports `STAN_THREADS=true` (or `STAN_THREADS = true`)
        // when compiled with thread-local autodiff stacks.
        let stan_threads = model_info.contains("STAN_THREADS=true")
            || model_info.contains("STAN_THREADS = true")
            || model_info.contains("STAN_THREADS=1");

        Ok(Self {
            _lib: lib,
            model,
            dim: dim as usize,
            stan_threads,
            model_info,
            destruct,
            free_err,
            fn_log_density,
            fn_log_density_grad,
            fn_log_density_hvp,
        })
    }

    fn take_err(&self, err_ptr: *mut c_char) -> String {
        if err_ptr.is_null() {
            return "BridgeStan evaluation error".to_string();
        }
        let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
        unsafe { (self.free_err)(err_ptr) };
        s
    }

    /// A Stan exception during evaluation (a failed `check_*`, a non-positive-definite Cholesky
    /// factor, an out-of-support `lub_constrain`, ...) means the point lies outside the posterior's
    /// support. Stan's own samplers reject such a proposal, and so does every in-process BridgeStan
    /// caller (the eval suite runs Cascade this way), so the broker answers log density -inf with a
    /// zero gradient instead of a protocol error that a worker must treat as fatal.
    fn reject(&self, err_ptr: *mut c_char) -> f64 {
        drop(self.take_err(err_ptr));
        f64::NEG_INFINITY
    }

    fn eval_density(&self, theta: &[f64]) -> Result<f64, String> {
        if theta.len() != self.dim {
            return Err(format!("theta length {} != model dim {}", theta.len(), self.dim));
        }
        let mut lp = 0.0f64;
        let mut err: *mut c_char = std::ptr::null_mut();
        // propto=false, jacobian=true matches apin's sampling convention
        let rc = unsafe {
            (self.fn_log_density)(self.model, false, true, theta.as_ptr(), &mut lp, &mut err)
        };
        if rc != 0 {
            return Ok(self.reject(err));
        }
        Ok(lp)
    }

    fn eval_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        if theta.len() != self.dim || grad_out.len() != self.dim {
            return Err(format!(
                "buffer length mismatch: theta={}, grad_out={}, model dim={}",
                theta.len(),
                grad_out.len(),
                self.dim
            ));
        }
        let mut lp = 0.0f64;
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            (self.fn_log_density_grad)(
                self.model,
                false,
                true,
                theta.as_ptr(),
                &mut lp,
                grad_out.as_mut_ptr(),
                &mut err,
            )
        };
        if rc != 0 {
            grad_out.fill(0.0);
            return Ok(self.reject(err));
        }
        Ok(lp)
    }

    fn eval_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        if theta.len() != self.dim || v.len() != self.dim || hvp_out.len() != self.dim {
            return Err(format!(
                "buffer length mismatch: theta={}, v={}, hvp_out={}, model dim={}",
                theta.len(),
                v.len(),
                hvp_out.len(),
                self.dim
            ));
        }
        let mut lp = 0.0f64;
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            (self.fn_log_density_hvp)(
                self.model,
                false,
                true,
                theta.as_ptr(),
                v.as_ptr(),
                &mut lp,
                hvp_out.as_mut_ptr(),
                &mut err,
            )
        };
        if rc != 0 {
            hvp_out.fill(0.0);
            return Ok(self.reject(err));
        }
        Ok(lp)
    }
}

// ---------------------------------------------------------------------------
// Pinned N-Process Pool for non-STAN_THREADS BridgeStan libraries
// ---------------------------------------------------------------------------

const EVAL_OP_DENSITY_CHUNK: u8 = 1;
const EVAL_OP_GRAD_CHUNK: u8 = 2;
const EVAL_OP_QUIT: u8 = 255;

struct EvalWorkerHandle {
    child: Child,
    stream: UnixStream,
}

impl Drop for EvalWorkerHandle {
    fn drop(&mut self) {
        let _ = self.stream.write_all(&[EVAL_OP_QUIT]);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct ProcessEvalPool {
    workers: Vec<Mutex<EvalWorkerHandle>>,
    dim: usize,
}

impl ProcessEvalPool {
    fn spawn(so_path: &Path, data_path: Option<&Path>, n_workers: usize, dim: usize) -> Result<Self, String> {
        let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let (parent_fd, child_fd) = create_socketpair_inheritable()?;
            let mut cmd = Command::new(&exe);
            cmd.arg("--eval-worker")
                .arg("--fd")
                .arg(child_fd.to_string())
                .arg("--so")
                .arg(so_path);
            if let Some(dp) = data_path {
                cmd.arg("--data").arg(dp);
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let child = cmd.spawn().map_err(|e| {
                unsafe {
                    libc::close(parent_fd);
                    libc::close(child_fd);
                }
                format!("failed to spawn eval-worker: {e}")
            })?;
            unsafe { libc::close(child_fd) };
            let stream = unsafe { UnixStream::from_raw_fd(parent_fd) };
            workers.push(Mutex::new(EvalWorkerHandle { child, stream }));
        }
        Ok(Self { workers, dim })
    }

    fn eval_density_batch(&self, thetas: &[f64], n_rows: usize) -> Result<Vec<f64>, String> {
        let d = self.dim;
        let nw = self.workers.len().min(n_rows).max(1);
        let chunk_rows = (n_rows + nw - 1) / nw;
        let mut lps = vec![0.0f64; n_rows];

        // Dispatch chunks concurrently across worker threads (each owning one OS process pipe).
        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(nw);
            for (wi, lp_chunk) in lps.chunks_mut(chunk_rows).enumerate() {
                let start = wi * chunk_rows;
                let count = lp_chunk.len();
                let x_chunk = &thetas[start * d..(start + count) * d];
                let worker_lock = &self.workers[wi];
                handles.push(s.spawn(move || -> Result<(), String> {
                    let mut guard = worker_lock.lock().map_err(|_| "eval-worker mutex poisoned".to_string())?;
                    send_eval_chunk(&mut guard.stream, EVAL_OP_DENSITY_CHUNK, count, x_chunk)?;
                    recv_eval_density_reply(&mut guard.stream, lp_chunk)
                }));
            }
            for h in handles {
                h.join().map_err(|_| "eval-worker thread panicked".to_string())??;
            }
            Ok(())
        })?;
        Ok(lps)
    }

    fn eval_grad_batch(&self, thetas: &[f64], n_rows: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
        let d = self.dim;
        let nw = self.workers.len().min(n_rows).max(1);
        let chunk_rows = (n_rows + nw - 1) / nw;
        let mut lps = vec![0.0f64; n_rows];
        let mut grads = vec![0.0f64; n_rows * d];

        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(nw);
            for (wi, (lp_chunk, g_chunk)) in lps
                .chunks_mut(chunk_rows)
                .zip(grads.chunks_mut(chunk_rows * d))
                .enumerate()
            {
                let start = wi * chunk_rows;
                let count = lp_chunk.len();
                let x_chunk = &thetas[start * d..(start + count) * d];
                let worker_lock = &self.workers[wi];
                handles.push(s.spawn(move || -> Result<(), String> {
                    let mut guard = worker_lock.lock().map_err(|_| "eval-worker mutex poisoned".to_string())?;
                    send_eval_chunk(&mut guard.stream, EVAL_OP_GRAD_CHUNK, count, x_chunk)?;
                    recv_eval_grad_reply(&mut guard.stream, lp_chunk, g_chunk)
                }));
            }
            for h in handles {
                h.join().map_err(|_| "eval-worker thread panicked".to_string())??;
            }
            Ok(())
        })?;
        Ok((lps, grads))
    }
}

fn send_eval_chunk(stream: &mut UnixStream, op: u8, n_rows: usize, thetas: &[f64]) -> Result<(), String> {
    let mut hdr = [0u8; 5];
    hdr[0] = op;
    hdr[1..5].copy_from_slice(&(n_rows as u32).to_le_bytes());
    stream.write_all(&hdr).map_err(|e| format!("eval-worker write hdr: {e}"))?;
    let bytes = unsafe {
        std::slice::from_raw_parts(thetas.as_ptr() as *const u8, thetas.len() * std::mem::size_of::<f64>())
    };
    stream.write_all(bytes).map_err(|e| format!("eval-worker write body: {e}"))
}

fn recv_eval_density_reply(stream: &mut UnixStream, lps_out: &mut [f64]) -> Result<(), String> {
    let mut status = [0u8; 1];
    stream.read_exact(&mut status).map_err(|e| format!("eval-worker read status: {e}"))?;
    if status[0] != 0 {
        let mut elen = [0u8; 4];
        stream.read_exact(&mut elen).map_err(|e| e.to_string())?;
        let mut msg = vec![0u8; u32::from_le_bytes(elen) as usize];
        stream.read_exact(&mut msg).map_err(|e| e.to_string())?;
        return Err(String::from_utf8_lossy(&msg).into_owned());
    }
    let out_bytes = unsafe {
        std::slice::from_raw_parts_mut(lps_out.as_mut_ptr() as *mut u8, lps_out.len() * std::mem::size_of::<f64>())
    };
    stream.read_exact(out_bytes).map_err(|e| format!("eval-worker read lps: {e}"))
}

fn recv_eval_grad_reply(stream: &mut UnixStream, lps_out: &mut [f64], grads_out: &mut [f64]) -> Result<(), String> {
    recv_eval_density_reply(stream, lps_out)?;
    let g_bytes = unsafe {
        std::slice::from_raw_parts_mut(grads_out.as_mut_ptr() as *mut u8, grads_out.len() * std::mem::size_of::<f64>())
    };
    stream.read_exact(g_bytes).map_err(|e| format!("eval-worker read grads: {e}"))
}

/// Internal entry point for `apin-broker --eval-worker --fd <N> --so <path> [--data <path>]`.
pub fn run_eval_worker_main(fd: i32, so_path: &Path, data_path: Option<&Path>) -> Result<(), String> {
    let raw = RawBridgeStan::load(so_path, data_path, 12345)?;
    let d = raw.dim;
    let mut stream = unsafe { UnixStream::from_raw_fd(fd) };

    let mut op = [0u8; 1];
    let mut count_bytes = [0u8; 4];
    let mut x_buf: Vec<f64> = Vec::new();
    let mut lp_buf: Vec<f64> = Vec::new();
    let mut g_buf: Vec<f64> = Vec::new();

    loop {
        if stream.read_exact(&mut op).is_err() {
            break;
        }
        if op[0] == EVAL_OP_QUIT {
            break;
        }
        if stream.read_exact(&mut count_bytes).is_err() {
            break;
        }
        let n_rows = u32::from_le_bytes(count_bytes) as usize;
        x_buf.resize(n_rows * d, 0.0);
        let x_bytes = unsafe {
            std::slice::from_raw_parts_mut(x_buf.as_mut_ptr() as *mut u8, x_buf.len() * 8)
        };
        if stream.read_exact(x_bytes).is_err() {
            break;
        }

        if op[0] == EVAL_OP_DENSITY_CHUNK {
            lp_buf.resize(n_rows, 0.0);
            let mut err_msg: Option<String> = None;
            for i in 0..n_rows {
                match raw.eval_density(&x_buf[i * d..(i + 1) * d]) {
                    Ok(v) => lp_buf[i] = v,
                    Err(e) => {
                        err_msg = Some(e);
                        break;
                    }
                }
            }
            if let Some(msg) = err_msg {
                let mb = msg.as_bytes();
                let _ = stream.write_all(&[1u8]);
                let _ = stream.write_all(&(mb.len() as u32).to_le_bytes());
                let _ = stream.write_all(mb);
            } else {
                let _ = stream.write_all(&[0u8]);
                let lb = unsafe { std::slice::from_raw_parts(lp_buf.as_ptr() as *const u8, lp_buf.len() * 8) };
                let _ = stream.write_all(lb);
            }
        } else if op[0] == EVAL_OP_GRAD_CHUNK {
            lp_buf.resize(n_rows, 0.0);
            g_buf.resize(n_rows * d, 0.0);
            let mut err_msg: Option<String> = None;
            for i in 0..n_rows {
                match raw.eval_grad(&x_buf[i * d..(i + 1) * d], &mut g_buf[i * d..(i + 1) * d]) {
                    Ok(v) => lp_buf[i] = v,
                    Err(e) => {
                        err_msg = Some(e);
                        break;
                    }
                }
            }
            if let Some(msg) = err_msg {
                let mb = msg.as_bytes();
                let _ = stream.write_all(&[1u8]);
                let _ = stream.write_all(&(mb.len() as u32).to_le_bytes());
                let _ = stream.write_all(mb);
            } else {
                let _ = stream.write_all(&[0u8]);
                let lb = unsafe { std::slice::from_raw_parts(lp_buf.as_ptr() as *const u8, lp_buf.len() * 8) };
                let gb = unsafe { std::slice::from_raw_parts(g_buf.as_ptr() as *const u8, g_buf.len() * 8) };
                let _ = stream.write_all(lb);
                let _ = stream.write_all(gb);
            }
        }
    }
    Ok(())
}

/// Create an `AF_UNIX` `SOCK_STREAM` socketpair where `parent_fd` has `FD_CLOEXEC` set
/// and `child_fd` does NOT have `FD_CLOEXEC` set so the spawned child inherits it.
pub fn create_socketpair_inheritable() -> Result<(i32, i32), String> {
    let mut fds = [0i32; 2];
    let rc = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(format!("socketpair failed: {}", std::io::Error::last_os_error()));
    }
    // Set CLOEXEC on parent fd; ensure child fd is inheritable (no CLOEXEC).
    unsafe {
        let pflags = libc::fcntl(fds[0], libc::F_GETFD);
        libc::fcntl(fds[0], libc::F_SETFD, pflags | libc::FD_CLOEXEC);
        let cflags = libc::fcntl(fds[1], libc::F_GETFD);
        libc::fcntl(fds[1], libc::F_SETFD, cflags & !libc::FD_CLOEXEC);
    }
    Ok((fds[0], fds[1]))
}

enum BridgeStanParallel {
    Serial,
    Threads(rayon::ThreadPool),
    ProcessPool(ProcessEvalPool),
}

static NON_THREADED_STAN_LOCK: Mutex<()> = Mutex::new(());

pub struct BridgeStanTarget {
    raw: RawBridgeStan,
    parallel: BridgeStanParallel,
    pub so_path: PathBuf,
}

impl BridgeStanTarget {
    pub fn load(so_path: &Path, data_path: Option<&Path>, n_workers: usize, seed: u32) -> Result<Self, String> {
        let raw = RawBridgeStan::load(so_path, data_path, seed)?;
        let parallel = if n_workers <= 1 {
            BridgeStanParallel::Serial
        } else if raw.stan_threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_workers)
                .build()
                .map_err(|e| format!("failed to build rayon pool: {e}"))?;
            BridgeStanParallel::Threads(pool)
        } else {
            // Safe fallback: never run concurrent autodiff on a non-STAN_THREADS .so!
            let pool = ProcessEvalPool::spawn(so_path, data_path, n_workers, raw.dim)?;
            BridgeStanParallel::ProcessPool(pool)
        };
        Ok(Self {
            raw,
            parallel,
            so_path: so_path.to_path_buf(),
        })
    }

    pub fn stan_threads(&self) -> bool {
        self.raw.stan_threads
    }

    pub fn model_info(&self) -> &str {
        &self.raw.model_info
    }
}

impl OracleTarget for BridgeStanTarget {
    fn dim(&self) -> usize {
        self.raw.dim
    }

    fn parallel_mode(&self) -> &'static str {
        match self.parallel {
            BridgeStanParallel::Serial => "serial",
            BridgeStanParallel::Threads(_) => "stan_threads",
            BridgeStanParallel::ProcessPool(_) => "process_pool",
        }
    }

    fn log_density(&self, theta: &[f64]) -> Result<f64, String> {
        let _guard = if !self.raw.stan_threads {
            Some(NON_THREADED_STAN_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        self.raw.eval_density(theta)
    }

    fn log_density_gradient(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        let _guard = if !self.raw.stan_threads {
            Some(NON_THREADED_STAN_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        self.raw.eval_grad(theta, grad_out)
    }

    fn log_density_hvp(&self, theta: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Result<f64, String> {
        let _guard = if !self.raw.stan_threads {
            Some(NON_THREADED_STAN_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        self.raw.eval_hvp(theta, v, hvp_out)
    }

    fn log_density_batch(&self, thetas: &[f64], n_rows: usize) -> Result<Vec<f64>, String> {
        let d = self.raw.dim;
        if thetas.len() != n_rows * d {
            return Err(format!("batch buffer len {} != {} * {}", thetas.len(), n_rows, d));
        }
        if n_rows <= 1 {
            return Ok(vec![self.log_density(thetas)?]);
        }
        match &self.parallel {
            BridgeStanParallel::Serial => {
                let _guard = if !self.raw.stan_threads {
                    Some(NON_THREADED_STAN_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
                } else {
                    None
                };
                let mut lps = vec![0.0f64; n_rows];
                for i in 0..n_rows {
                    lps[i] = self.raw.eval_density(&thetas[i * d..(i + 1) * d])?;
                }
                Ok(lps)
            }
            BridgeStanParallel::Threads(pool) => pool.install(|| {
                (0..n_rows)
                    .into_par_iter()
                    .map(|i| self.raw.eval_density(&thetas[i * d..(i + 1) * d]))
                    .collect()
            }),
            BridgeStanParallel::ProcessPool(pool) => pool.eval_density_batch(thetas, n_rows),
        }
    }

    fn log_density_gradient_batch(
        &self,
        thetas: &[f64],
        n_rows: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let d = self.raw.dim;
        if thetas.len() != n_rows * d {
            return Err(format!("batch buffer len {} != {} * {}", thetas.len(), n_rows, d));
        }
        if n_rows <= 1 {
            let mut g = vec![0.0f64; d];
            let lp = self.log_density_gradient(thetas, &mut g)?;
            return Ok((vec![lp], g));
        }
        match &self.parallel {
            BridgeStanParallel::Serial => {
                let _guard = if !self.raw.stan_threads {
                    Some(NON_THREADED_STAN_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
                } else {
                    None
                };
                let mut lps = vec![0.0f64; n_rows];
                let mut grads = vec![0.0f64; n_rows * d];
                for i in 0..n_rows {
                    lps[i] = self.raw.eval_grad(
                        &thetas[i * d..(i + 1) * d],
                        &mut grads[i * d..(i + 1) * d],
                    )?;
                }
                Ok((lps, grads))
            }
            BridgeStanParallel::Threads(pool) => {
                let mut lps = vec![0.0f64; n_rows];
                let mut grads = vec![0.0f64; n_rows * d];
                pool.install(|| {
                    lps.par_iter_mut()
                        .zip(grads.par_chunks_exact_mut(d))
                        .enumerate()
                        .try_for_each(|(i, (lp, g))| {
                            *lp = self.raw.eval_grad(&thetas[i * d..(i + 1) * d], g)?;
                            Ok::<(), String>(())
                        })
                })?;
                Ok((lps, grads))
            }
            BridgeStanParallel::ProcessPool(pool) => pool.eval_grad_batch(thetas, n_rows),
        }
    }
}
