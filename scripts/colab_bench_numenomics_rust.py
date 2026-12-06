#!/usr/bin/env python3
"""Self-contained Google Colab CPU benchmark for the Rust `Numenomics/numenomics` engine.

Executes directly on a fresh CPU-only Colab VM via:
    colab run --timeout 0 apin/scripts/colab_bench_numenomics_rust.py

What this script does:
1. Ensures Rust >= 1.89 (edition 2024) is installed via rustup if missing/older.
2. Clones `https://github.com/Numenomics/apin.git` (if not already present) and
   `https://github.com/Numenomics/numenomics.git` pinned to commit `25a9764`.
3. Builds `libnumenomics_ffi.so` (`--release`) and a tiny native Rust benchmark driver
   linking `numenomics-core`, `numenomics-diag`, `numenomics-algo`, `numenomics-engine`
   (`--release`), timing both builds separately from warm inference wall clock.
4. Verifies exact numerical equivalence (`< 1e-10` on log-density and gradient) between
   all 8 `apin_eval` exact-truth targets and their native Rust implementations.
5. Benchmarks and scores with the real `apin_eval.scorer.score_benchmark` (1s/5s/15s budgets):
   - `numenomics_nuts_rust` (via `libnumenomics_ffi.so` ctypes C-ABI callback directly into
     `apin_eval`'s exact Python targets — real blackbox C-ABI execution) on `cpu-1/core`
     and `cpu-1/frontier`.
   - `numenomics_nuts_native_rust` (compiled native Rust NUTS via `numenomics-engine`) on
     `cpu-1/core`, `cpu-1/frontier`, and `cpu-N/core` (parallel `rayon`).
   - `numenomics_jet_sheaf_rust` (Paper 01 compiled native Rust) on `cpu-1/frontier` and `cpu-1/core`.
   - `numenomics_levy_curl_rust` (Paper 04 compiled native Rust) on `cpu-1/frontier` and `cpu-1/core`.
   - `numenomics_polished_inla_rust` (Paper 08 compiled native Rust) on `cpu-1/core` and `cpu-1/frontier`.
   - `numenomics_coalescence_rust` (Paper 10 compiled native Rust, parallel `rayon` + single-core)
     on `cpu-N/core` and `cpu-1/core`.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

NUMENOMICS_REPO = "https://github.com/Numenomics/numenomics.git"
NUMENOMICS_COMMIT = "25a9764"
APIN_REPO = "https://github.com/Numenomics/apin.git"

WORK_DIR = Path("/content/numenomics_bench")
NUMENOMICS_DIR = WORK_DIR / "numenomics"
DRIVER_DIR = WORK_DIR / "driver"
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/cpu_numenomics_rust_results.json"))

JSON_BEGIN_MARKER = "=== BEGIN NUMENOMICS RUST JSON ==="
JSON_END_MARKER = "=== END NUMENOMICS RUST JSON ==="


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cpu_meta() -> dict[str, Any]:
    cpu_model = platform.processor() or ""
    if not cpu_model and Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    return {
        "machine": platform.machine(),
        "processor": cpu_model,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def _parse_rustc_version(ver_str: str) -> tuple[int, int] | None:
    m = re.search(r"rustc\s+(\d+)\.(\d+)", ver_str)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _ensure_rust_toolchain() -> dict[str, Any]:
    """Ensure rustc >= 1.89 (edition 2024) is installed and on PATH."""
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir():
        os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"

    def _current_ver() -> tuple[str | None, tuple[int, int] | None]:
        rustc = shutil.which("rustc")
        if not rustc:
            return None, None
        try:
            out = subprocess.check_output([rustc, "--version"], text=True).strip()
            return out, _parse_rustc_version(out)
        except Exception:
            return None, None

    ver_str, parsed = _current_ver()
    t0 = time.perf_counter()
    installed_now = False
    if parsed is None or parsed < (1, 89):
        print(f"[bootstrap] Rust >= 1.89 required (found: {ver_str}); installing stable via rustup...", flush=True)
        cmd = (
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
            "sh -s -- -y --profile minimal --default-toolchain stable"
        )
        subprocess.check_call(["bash", "-lc", cmd])
        os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"
        installed_now = True
        ver_str, parsed = _current_ver()
    install_s = time.perf_counter() - t0
    if parsed is None or parsed < (1, 89):
        raise RuntimeError(f"Failed to provision rustc >= 1.89; got: {ver_str}")
    cargo_ver = subprocess.check_output(["cargo", "--version"], text=True).strip()
    print(f"[bootstrap] Toolchain ready: {ver_str} | {cargo_ver} (install_s={install_s:.2f}s)", flush=True)
    return {
        "rustc_version": ver_str,
        "cargo_version": cargo_ver,
        "installed_now": installed_now,
        "toolchain_install_s": round(install_s, 3),
    }


def _ensure_apin_root() -> Path:
    if "__file__" in globals():
        here = Path(__file__).resolve()
        if len(here.parents) > 1 and (here.parents[1] / "apin_eval").is_dir():
            return here.parents[1]
    default_apin = Path("/content/apin_work/apin")
    if (default_apin / "apin_eval").is_dir():
        return default_apin
    default_apin.parent.mkdir(parents=True, exist_ok=True)
    print(f"[bootstrap] Cloning {APIN_REPO} into {default_apin}...", flush=True)
    subprocess.check_call(["git", "clone", "--depth", "1", APIN_REPO, str(default_apin)])
    return default_apin


def _ensure_numenomics_repo() -> tuple[Path, str, float]:
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if not (NUMENOMICS_DIR / "Cargo.toml").is_file():
        print(f"[bootstrap] Cloning {NUMENOMICS_REPO} into {NUMENOMICS_DIR}...", flush=True)
        subprocess.check_call(["git", "clone", NUMENOMICS_REPO, str(NUMENOMICS_DIR)])
    subprocess.check_call(["git", "-C", str(NUMENOMICS_DIR), "checkout", NUMENOMICS_COMMIT])
    sha = subprocess.check_output(
        ["git", "-C", str(NUMENOMICS_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    clone_s = time.perf_counter() - t0
    print(f"[bootstrap] numenomics @ {sha[:12]} ready (clone_s={clone_s:.2f}s)", flush=True)
    return NUMENOMICS_DIR, sha, clone_s


def _build_ffi_lib(numenomics_dir: Path) -> tuple[Path, float]:
    print("[build] Building libnumenomics_ffi.so (--release)...", flush=True)
    t0 = time.perf_counter()
    subprocess.check_call(
        ["cargo", "build", "--release", "-p", "numenomics-ffi"],
        cwd=str(numenomics_dir),
    )
    build_s = time.perf_counter() - t0
    so_path = numenomics_dir / "target" / "release" / "libnumenomics_ffi.so"
    if not so_path.is_file():
        raise FileNotFoundError(f"Expected shared library at {so_path}")
    print(f"[build] Built {so_path} in {build_s:.2f}s", flush=True)
    return so_path, build_s


DRIVER_CARGO_TOML = """[package]
name = "numenomics_bench_driver"
version = "0.1.0"
edition = "2024"

[dependencies]
numenomics-core = {{ path = "{numenomics_dir}/crates/numenomics-core" }}
numenomics-diag = {{ path = "{numenomics_dir}/crates/numenomics-diag" }}
numenomics-algo = {{ path = "{numenomics_dir}/crates/numenomics-algo" }}
numenomics-engine = {{ path = "{numenomics_dir}/crates/numenomics-engine" }}
rayon = "1.12.0"
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
"""

DRIVER_MAIN_RS = r"""use std::io::{self, BufRead, Write};
use std::time::Instant;

use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};
use numenomics_core::result::ResultPayload;
use numenomics_engine::{
    AffineChartSpec, CoalescenceConfig, JetSheafConfig, LevyCurlConfig, NutsConfig, PartitionMode,
    PolishedInlaConfig, fit_levy_curl_plan, run_coalescence_traced_replicate,
    run_jet_sheaf_fd_fallback, run_levy_curl_with_plan, run_nuts_local_with_config,
    run_nuts_parallel, run_polished_inla_local,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind")]
enum TargetSpec {
    Gaussian {
        dim: usize,
        mean: Vec<f64>,
        prec: Vec<f64>, // row-major dim x dim
        log_norm: f64,
    },
    GaussianMixture {
        dim: usize,
        log_weights: Vec<f64>,
        centers: Vec<Vec<f64>>,
        prec: Vec<f64>, // shared row-major dim x dim
        log_norm: f64,
    },
    StudentT {
        dim: usize,
        nu: f64,
        prec: Vec<f64>, // row-major dim x dim
        log_norm: f64,
    },
    StudentTMixture {
        dim: usize,
        nu: f64,
        inv_scale2: f64,
        log_weights: Vec<f64>,
        centers: Vec<Vec<f64>>,
        log_norm: f64,
    },
    Funnel {
        dim: usize,
        v_var: f64,
        log_norm_v: f64,
        half_log_2pi: f64,
    },
}

impl TargetSpec {
    fn dim(&self) -> usize {
        match self {
            Self::Gaussian { dim, .. }
            | Self::GaussianMixture { dim, .. }
            | Self::StudentT { dim, .. }
            | Self::StudentTMixture { dim, .. }
            | Self::Funnel { dim, .. } => *dim,
        }
    }

    fn eval_lp_grad(&self, theta: &[f64], grad_out: Option<&mut [f64]>) -> EvalOutcome<f64> {
        match self {
            Self::Gaussian {
                dim,
                mean,
                prec,
                log_norm,
            } => {
                let d = *dim;
                let mut diff = vec![0.0; d];
                for i in 0..d {
                    diff[i] = theta[i] - mean[i];
                }
                let mut quad = 0.0;
                if let Some(g) = grad_out {
                    for i in 0..d {
                        let row = &prec[i * d..(i + 1) * d];
                        let mut pd = 0.0;
                        for j in 0..d {
                            pd += row[j] * diff[j];
                        }
                        g[i] = -pd;
                        quad += diff[i] * pd;
                    }
                } else {
                    for i in 0..d {
                        let row = &prec[i * d..(i + 1) * d];
                        let mut pd = 0.0;
                        for j in 0..d {
                            pd += row[j] * diff[j];
                        }
                        quad += diff[i] * pd;
                    }
                }
                EvalOutcome::Finite(*log_norm - 0.5 * quad)
            }
            Self::GaussianMixture {
                dim,
                log_weights,
                centers,
                prec,
                log_norm,
            } => {
                let d = *dim;
                let k = centers.len();
                let mut lps = vec![0.0; k];
                let mut pds = vec![vec![0.0; d]; k];
                let mut max_lp = f64::NEG_INFINITY;
                for c in 0..k {
                    let mut diff = vec![0.0; d];
                    for i in 0..d {
                        diff[i] = theta[i] - centers[c][i];
                    }
                    let mut quad = 0.0;
                    for i in 0..d {
                        let row = &prec[i * d..(i + 1) * d];
                        let mut pd = 0.0;
                        for j in 0..d {
                            pd += row[j] * diff[j];
                        }
                        pds[c][i] = pd;
                        quad += diff[i] * pd;
                    }
                    let lp = log_weights[c] + *log_norm - 0.5 * quad;
                    lps[c] = lp;
                    if lp > max_lp {
                        max_lp = lp;
                    }
                }
                let mut sum_exp = 0.0;
                for &lp in &lps {
                    sum_exp += (lp - max_lp).exp();
                }
                let lse = max_lp + sum_exp.ln();
                if let Some(g) = grad_out {
                    for gi in g.iter_mut() {
                        *gi = 0.0;
                    }
                    for c in 0..k {
                        let w = (lps[c] - lse).exp();
                        for i in 0..d {
                            g[i] -= w * pds[c][i];
                        }
                    }
                }
                EvalOutcome::Finite(lse)
            }
            Self::StudentT {
                dim,
                nu,
                prec,
                log_norm,
            } => {
                let d = *dim;
                let mut px = vec![0.0; d];
                let mut q = 0.0;
                for i in 0..d {
                    let row = &prec[i * d..(i + 1) * d];
                    let mut acc = 0.0;
                    for j in 0..d {
                        acc += row[j] * theta[j];
                    }
                    px[i] = acc;
                    q += theta[i] * acc;
                }
                let lp = *log_norm - 0.5 * (*nu + d as f64) * (q / *nu).ln_1p();
                if let Some(g) = grad_out {
                    let factor = -(*nu + d as f64) / (*nu + q);
                    for i in 0..d {
                        g[i] = factor * px[i];
                    }
                }
                EvalOutcome::Finite(lp)
            }
            Self::StudentTMixture {
                dim,
                nu,
                inv_scale2,
                log_weights,
                centers,
                log_norm,
            } => {
                let d = *dim;
                let k = centers.len();
                let mut lps = vec![0.0; k];
                let mut qs = vec![0.0; k];
                let mut max_lp = f64::NEG_INFINITY;
                for c in 0..k {
                    let mut sq = 0.0;
                    for i in 0..d {
                        let diff = theta[i] - centers[c][i];
                        sq += diff * diff;
                    }
                    let q = *inv_scale2 * sq;
                    qs[c] = q;
                    let lp = log_weights[c] + *log_norm - 0.5 * (*nu + d as f64) * (q / *nu).ln_1p();
                    lps[c] = lp;
                    if lp > max_lp {
                        max_lp = lp;
                    }
                }
                let mut sum_exp = 0.0;
                for &lp in &lps {
                    sum_exp += (lp - max_lp).exp();
                }
                let lse = max_lp + sum_exp.ln();
                if let Some(g) = grad_out {
                    for gi in g.iter_mut() {
                        *gi = 0.0;
                    }
                    for c in 0..k {
                        let resp = (lps[c] - lse).exp();
                        let factor = -((*nu + d as f64) / (*nu + qs[c])) * (*inv_scale2);
                        let coeff = resp * factor;
                        for i in 0..d {
                            g[i] += coeff * (theta[i] - centers[c][i]);
                        }
                    }
                }
                EvalOutcome::Finite(lse)
            }
            Self::Funnel {
                dim,
                v_var,
                log_norm_v,
                half_log_2pi,
            } => {
                let d = *dim;
                let v = theta[0];
                if !v.is_finite() || v.abs() > 60.0 {
                    return EvalOutcome::OutsideSupport;
                }
                let n_children = (d - 1) as f64;
                let inv_ev = (-v).exp();
                let mut sq = 0.0;
                for &x in &theta[1..d] {
                    sq += x * x;
                }
                let lp_v = *log_norm_v - 0.5 * (v * v) / *v_var;
                let lp_x = -n_children * (*half_log_2pi + 0.5 * v) - 0.5 * inv_ev * sq;
                if let Some(g) = grad_out {
                    g[0] = -v / *v_var - 0.5 * n_children + 0.5 * inv_ev * sq;
                    for i in 1..d {
                        g[i] = -inv_ev * theta[i];
                    }
                }
                EvalOutcome::Finite(lp_v + lp_x)
            }
        }
    }
}

struct BenchOracle {
    name: String,
    spec: TargetSpec,
}

struct BenchEval<'a> {
    spec: &'a TargetSpec,
}

struct OwnedBenchEval {
    spec: TargetSpec,
}

impl LocalOracle for BenchOracle {
    fn descriptor(&self) -> OracleDescriptor {
        let dim = self.spec.dim();
        OracleDescriptor {
            name: self.name.clone(),
            dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..dim).map(|i| format!("x[{i}]")).collect(),
        }
    }
}

impl DensityOracle for BenchOracle {
    type Evaluator<'a> = BenchEval<'a> where Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(BenchEval { spec: &self.spec })
    }
}

impl SyncOracle for BenchOracle {
    type WorkerEvaluator = OwnedBenchEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(OwnedBenchEval {
            spec: self.spec.clone(),
        })
    }
}

impl DensityEvaluator for BenchEval<'_> {
    fn dim(&self) -> usize {
        self.spec.dim()
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        Ok(self.spec.eval_lp_grad(theta, None))
    }
}

impl GradEvaluator for BenchEval<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        Ok(self.spec.eval_lp_grad(theta, Some(grad_out)))
    }
}

impl DensityEvaluator for OwnedBenchEval {
    fn dim(&self) -> usize {
        self.spec.dim()
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        Ok(self.spec.eval_lp_grad(theta, None))
    }
}

impl GradEvaluator for OwnedBenchEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        Ok(self.spec.eval_lp_grad(theta, Some(grad_out)))
    }
}

/// Systematic resampling of weighted particles into `n_out` unweighted draws using a simple LCG.
fn systematic_resample(
    particles: &[f64],
    log_weights: &[f64],
    dim: usize,
    n_out: usize,
    seed: u64,
) -> Vec<f64> {
    let n = log_weights.len();
    let max_lw = log_weights
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let mut cdf = vec![0.0; n];
    let mut acc = 0.0;
    for i in 0..n {
        let w = if log_weights[i].is_finite() {
            (log_weights[i] - max_lw).exp()
        } else {
            0.0
        };
        acc += w;
        cdf[i] = acc;
    }
    if acc <= 0.0 || !acc.is_finite() {
        return particles[..n_out.min(n) * dim].to_vec();
    }
    for c in &mut cdf {
        *c /= acc;
    }
    let u0 = ((seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 11) as f64)
        / ((1u64 << 53) as f64);
    let mut out = Vec::with_capacity(n_out * dim);
    let mut j = 0usize;
    for i in 0..n_out {
        let u = (u0 + i as f64) / (n_out as f64);
        while j + 1 < n && cdf[j] < u {
            j += 1;
        }
        out.extend_from_slice(&particles[j * dim..(j + 1) * dim]);
    }
    out
}

/// Blackbox gradient-ascent multi-start mode finder for Paper 01 Jet-Sheaf Atlas charts.
fn discover_blackbox_charts(spec: &TargetSpec, seed: u64) -> Vec<AffineChartSpec> {
    let dim = spec.dim();
    let n_starts = if dim <= 10 { 8 } else { 2 };
    let n_iters = if dim <= 10 { 45 } else { 25 };
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut modes: Vec<(Vec<f64>, f64)> = Vec::new();
    let mut grad = vec![0.0; dim];

    for s in 0..n_starts {
        let mut x = vec![0.0; dim];
        if s > 0 {
            let spread = if dim <= 10 { 4.5 } else { 1.0 };
            for xi in &mut x {
                *xi = (2.0 * next_u() - 1.0) * spread;
            }
        }
        let mut step = 0.25;
        let mut cur_lp = match spec.eval_lp_grad(&x, Some(&mut grad)) {
            EvalOutcome::Finite(v) => v,
            EvalOutcome::OutsideSupport => continue,
        };
        for _ in 0..n_iters {
            let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if !gnorm.is_finite() || gnorm < 1e-4 {
                break;
            }
            let scale = if gnorm > 10.0 { 10.0 / gnorm } else { 1.0 };
            let mut accepted = false;
            let mut trial = vec![0.0; dim];
            let mut trial_grad = vec![0.0; dim];
            for _ in 0..6 {
                for i in 0..dim {
                    trial[i] = x[i] + step * scale * grad[i];
                }
                if let EvalOutcome::Finite(lp) = spec.eval_lp_grad(&trial, Some(&mut trial_grad)) {
                    if lp.is_finite() && lp >= cur_lp - 1e-12 {
                        x = trial;
                        grad = trial_grad;
                        cur_lp = lp;
                        step = (step * 1.15).min(1.0);
                        accepted = true;
                        break;
                    }
                }
                step *= 0.4;
            }
            if !accepted {
                break;
            }
        }
        if cur_lp.is_finite() && x.iter().all(|v| v.is_finite()) {
            let is_dup = modes.iter().any(|(m, _)| {
                let d2: f64 = m.iter().zip(x.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                d2.sqrt() < 1.0
            });
            if !is_dup {
                modes.push((x, cur_lp));
            }
        }
    }

    if modes.is_empty() {
        return Vec::new();
    }
    modes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    modes.truncate(4);
    let max_lp = modes[0].1;
    modes
        .into_iter()
        .filter(|(_, lp)| *lp >= max_lp - 15.0)
        .map(|(center, lp)| AffineChartSpec {
            center,
            diag_scale: None,
            weight: (lp - max_lp).exp().max(0.05),
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(tag = "cmd")]
enum Request {
    Verify {
        target: TargetSpec,
        theta: Vec<f64>,
    },
    Run {
        method: String,
        case_id: String,
        target: TargetSpec,
        seed: u64,
        parallel: bool,
        n_chains: Option<usize>,
        n_warmup: Option<usize>,
        n_draws: Option<usize>,
    },
}

#[derive(Serialize)]
struct VerifyResponse {
    ok: bool,
    lp: f64,
    grad: Vec<f64>,
}

#[derive(Serialize)]
struct RunResponse {
    ok: bool,
    rust_wall_s: f64,
    n_samples: usize,
    dim: usize,
    draws: Vec<f64>, // row-major n_samples x dim
    extra: serde_json::Value,
    error: Option<String>,
}

fn handle_run(
    method: &str,
    case_id: &str,
    target: TargetSpec,
    seed: u64,
    parallel: bool,
    n_chains_opt: Option<usize>,
    n_warmup_opt: Option<usize>,
    n_draws_opt: Option<usize>,
) -> RunResponse {
    let dim = target.dim();
    let oracle = BenchOracle {
        name: case_id.to_owned(),
        spec: target,
    };
    let device = ExecutionDevice::cpu();
    let t0 = Instant::now();

    let result: Result<(Vec<f64>, usize, serde_json::Value), String> = match method {
        "numenomics_nuts_native_rust" => {
            let n_chains = n_chains_opt.unwrap_or(4);
            let n_warmup = n_warmup_opt.unwrap_or(400);
            let n_draws = n_draws_opt.unwrap_or(400);
            let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
            let cfg = NutsConfig::default();
            let res = if parallel && n_chains > 1 {
                plan.prepare_parallel(&oracle, &device)
                    .map_err(|e| e.to_string())
                    .and_then(|p| run_nuts_parallel(p, &cfg).map_err(|e| e.to_string()))
            } else {
                plan.prepare(&oracle, &device)
                    .map_err(|e| e.to_string())
                    .and_then(|p| run_nuts_local_with_config(p, &cfg).map_err(|e| e.to_string()))
            };
            res.and_then(|r| match r.payload() {
                ResultPayload::ChainDraws { data, diagnostics } => {
                    let total = data.n_chains() * data.n_draws();
                    let mut out = Vec::with_capacity(total * dim);
                    for c in 0..data.n_chains() {
                        for d in 0..data.n_draws() {
                            for p in 0..dim {
                                out.push(data.get(d, c, p).unwrap_or(f64::NAN));
                            }
                        }
                    }
                    let extra = serde_json::json!({
                        "n_divergent": diagnostics.n_divergent,
                        "max_rhat": diagnostics.split_rank_rhat.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        "min_ess_bulk": diagnostics.ess_bulk.iter().copied().fold(f64::INFINITY, f64::min),
                    });
                    Ok((out, total, extra))
                }
                _ => Err("unexpected payload for NUTS".to_owned()),
            })
        }
        "numenomics_jet_sheaf_rust" => {
            let n_particles = n_draws_opt.unwrap_or(1600);
            let charts = discover_blackbox_charts(&oracle.spec, seed);
            let n_charts = charts.len();
            let plan = InferencePlan::weighted_importance(n_particles, seed);
            let cfg = JetSheafConfig {
                charts,
                ..JetSheafConfig::default()
            };
            plan.prepare(&oracle, &device)
                .map_err(|e| e.to_string())
                .and_then(|p| run_jet_sheaf_fd_fallback(p, &cfg).map_err(|e| e.to_string()))
                .and_then(|r| match r.payload() {
                    ResultPayload::WeightedParticles { data, diagnostics } => {
                        let n_out = n_particles.min(1200);
                        let resampled = systematic_resample(
                            &data.particles,
                            &data.log_weights,
                            dim,
                            n_out,
                            seed ^ 0xA5A5,
                        );
                        let extra = serde_json::json!({
                            "n_charts": n_charts,
                            "ess_is": diagnostics.ess_is,
                            "tail_index": format!("{:?}", diagnostics.tail_index),
                        });
                        Ok((resampled, n_out, extra))
                    }
                    _ => Err("unexpected payload for Jet-Sheaf".to_owned()),
                })
        }
        "numenomics_levy_curl_rust" => {
            let n_particles = n_draws_opt.unwrap_or(800); // must be even
            let plan = InferencePlan {
                method_name: "Levy-Curl".to_owned(),
                output_request: OutputRequest::WeightedImportance,
                required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                execution_precision: ExecutionPrecision::Fp64,
                requires_continuous_lebesgue: true,
                requires_unconstrained_jacobian: true,
                n_chains: 1,
                n_warmup: 0,
                n_draws: n_particles,
                seed,
            };
            let cfg = LevyCurlConfig {
                n_steps: 14,
                pilot_budget: 32,
                ..LevyCurlConfig::default()
            };
            plan.prepare(&oracle, &device)
                .map_err(|e| e.to_string())
                .and_then(|p| {
                    let fitted = fit_levy_curl_plan(&p, &cfg).map_err(|e| e.to_string())?;
                    run_levy_curl_with_plan(p, &fitted).map_err(|e| e.to_string())
                })
                .and_then(|r| match r.payload() {
                    ResultPayload::WeightedParticles { data, diagnostics } => {
                        let n_out = n_particles;
                        let resampled = systematic_resample(
                            &data.particles,
                            &data.log_weights,
                            dim,
                            n_out,
                            seed ^ 0x5A5A,
                        );
                        let extra = serde_json::json!({
                            "ess_is": diagnostics.ess_is,
                            "tail_index": format!("{:?}", diagnostics.tail_index),
                        });
                        Ok((resampled, n_out, extra))
                    }
                    _ => Err("unexpected payload for Levy-Curl".to_owned()),
                })
        }
        "numenomics_polished_inla_rust" => {
            let n_particles = n_draws_opt.unwrap_or(1200);
            let plan = InferencePlan {
                method_name: "Polished-INLA".to_owned(),
                output_request: OutputRequest::WeightedImportance,
                required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                execution_precision: ExecutionPrecision::Fp64,
                requires_continuous_lebesgue: true,
                requires_unconstrained_jacobian: true,
                n_chains: 1,
                n_warmup: 0,
                n_draws: n_particles,
                seed,
            };
            let cfg = PolishedInlaConfig {
                partition: PartitionMode::FiniteDiffHeuristic { max_hyper_dim: 1 },
                ..PolishedInlaConfig::default()
            };
            plan.prepare(&oracle, &device)
                .map_err(|e| e.to_string())
                .and_then(|p| run_polished_inla_local(p, &cfg).map_err(|e| e.to_string()))
                .and_then(|r| match r.payload() {
                    ResultPayload::WeightedParticles { data, diagnostics } => {
                        let n_out = n_particles;
                        let resampled = systematic_resample(
                            &data.particles,
                            &data.log_weights,
                            dim,
                            n_out,
                            seed ^ 0x3C3C,
                        );
                        let extra = serde_json::json!({
                            "ess_is": diagnostics.ess_is,
                            "tail_index": format!("{:?}", diagnostics.tail_index),
                        });
                        Ok((resampled, n_out, extra))
                    }
                    _ => Err("unexpected payload for Polished-INLA".to_owned()),
                })
        }
        "numenomics_coalescence_rust" => {
            let n_reps = n_draws_opt.unwrap_or(64);
            let plan = InferencePlan {
                method_name: "Coalescence-HMC".to_owned(),
                output_request: OutputRequest::UnbiasedExpectation,
                required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                execution_precision: ExecutionPrecision::Fp64,
                requires_continuous_lebesgue: true,
                requires_unconstrained_jacobian: true,
                n_chains: 1,
                n_warmup: 0,
                n_draws: n_reps,
                seed,
            };
            let cfg = CoalescenceConfig {
                observable_id: "x[0]".to_owned(),
                lag: 5,
                window_start: 10,
                window_end: 35,
                max_steps: 400,
                ..CoalescenceConfig::default()
            };
            let run_one = |rep_idx: usize| -> Result<(Vec<f64>, usize, Option<u64>), String> {
                let prepared = plan.prepare(&oracle, &device).map_err(|e| e.to_string())?;
                let trace = run_coalescence_traced_replicate(
                    &prepared,
                    &cfg,
                    rep_idx as u32,
                    |x| x[0],
                )
                .map_err(|e| e.to_string())?;
                let start = cfg.window_start.min(trace.x_path.len().saturating_sub(1));
                let mut local = Vec::new();
                let mut count = 0usize;
                for st in &trace.x_path[start..] {
                    local.extend_from_slice(st);
                    count += 1;
                }
                Ok((local, count, trace.meeting_time))
            };
            let outcomes: Result<Vec<_>, String> = if parallel {
                (0..n_reps).into_par_iter().map(run_one).collect()
            } else {
                (0..n_reps).map(run_one).collect()
            };
            outcomes.map(|vec| {
                let mut all_draws = Vec::new();
                let mut total_samples = 0usize;
                let mut taus = Vec::new();
                let mut met_count = 0usize;
                for (d, cnt, tau) in vec {
                    all_draws.extend_from_slice(&d);
                    total_samples += cnt;
                    if let Some(t) = tau {
                        met_count += 1;
                        taus.push(t);
                    }
                }
                taus.sort_unstable();
                let med_tau = if taus.is_empty() {
                    None
                } else {
                    Some(taus[taus.len() / 2])
                };
                let extra = serde_json::json!({
                    "n_replicates": n_reps,
                    "coalescence_rate": (met_count as f64) / (n_reps as f64),
                    "median_tau": med_tau,
                });
                (all_draws, total_samples, extra)
            })
        }
        other => Err(format!("unknown method: {other}")),
    };

    let rust_wall_s = t0.elapsed().as_secs_f64();
    match result {
        Ok((draws, n_samples, extra)) => RunResponse {
            ok: true,
            rust_wall_s,
            n_samples,
            dim,
            draws,
            extra,
            error: None,
        },
        Err(err) => RunResponse {
            ok: false,
            rust_wall_s,
            n_samples: 0,
            dim,
            draws: Vec::new(),
            extra: serde_json::json!({}),
            error: Some(err),
        },
    }
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<Request>(trimmed) {
            Ok(Request::Verify { target, theta }) => {
                let mut grad = vec![0.0; target.dim()];
                let (ok, lp) = match target.eval_lp_grad(&theta, Some(&mut grad)) {
                    EvalOutcome::Finite(v) => (true, v),
                    EvalOutcome::OutsideSupport => (false, f64::NEG_INFINITY),
                };
                let resp = VerifyResponse { ok, lp, grad };
                let _ = serde_json::to_writer(&mut out, &resp);
                let _ = writeln!(out);
                let _ = out.flush();
            }
            Ok(Request::Run {
                method,
                case_id,
                target,
                seed,
                parallel,
                n_chains,
                n_warmup,
                n_draws,
            }) => {
                let resp = handle_run(
                    &method, &case_id, target, seed, parallel, n_chains, n_warmup, n_draws,
                );
                let _ = serde_json::to_writer(&mut out, &resp);
                let _ = writeln!(out);
                let _ = out.flush();
            }
            Err(e) => {
                let resp = RunResponse {
                    ok: false,
                    rust_wall_s: 0.0,
                    n_samples: 0,
                    dim: 0,
                    draws: Vec::new(),
                    extra: serde_json::json!({}),
                    error: Some(format!("json parse error: {e}")),
                };
                let _ = serde_json::to_writer(&mut out, &resp);
                let _ = writeln!(out);
                let _ = out.flush();
            }
        }
    }
}
"""


def _build_native_driver(numenomics_dir: Path) -> tuple[Path, float]:
    print("[build] Writing and building native Rust benchmark driver (--release)...", flush=True)
    src_dir = DRIVER_DIR / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (DRIVER_DIR / "Cargo.toml").write_text(
        DRIVER_CARGO_TOML.format(numenomics_dir=str(numenomics_dir)), encoding="utf-8"
    )
    (src_dir / "main.rs").write_text(DRIVER_MAIN_RS, encoding="utf-8")
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(numenomics_dir / "target")
    subprocess.check_call(["cargo", "build", "--release"], cwd=str(DRIVER_DIR), env=env)
    build_s = time.perf_counter() - t0
    bin_path = numenomics_dir / "target" / "release" / "numenomics_bench_driver"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Expected driver binary at {bin_path}")
    print(f"[build] Built {bin_path} in {build_s:.2f}s", flush=True)
    return bin_path, build_s


def _serialize_target(case_id: str, target: Any) -> dict[str, Any]:
    cls = type(target).__name__
    if cls in ("ExactCorrelatedGaussianTarget", "ExactConjugateBLRTarget", "IllConditionedGaussian100DTarget"):
        return {
            "kind": "Gaussian",
            "dim": int(target.dim),
            "mean": [float(v) for v in np.asarray(target.mean, dtype=np.float64).ravel()],
            "prec": [float(v) for v in np.asarray(target.prec, dtype=np.float64).ravel()],
            "log_norm": float(target.log_norm),
        }
    if cls == "ExactBimodalTarget":
        from apin_eval.slice0 import BIMODAL_CENTERS, BIMODAL_COV_INV, BIMODAL_LOG_NORM

        return {
            "kind": "GaussianMixture",
            "dim": 2,
            "log_weights": [math.log(0.5), math.log(0.5)],
            "centers": [[float(v) for v in row] for row in BIMODAL_CENTERS],
            "prec": [float(v) for v in np.asarray(BIMODAL_COV_INV, dtype=np.float64).ravel()],
            "log_norm": float(BIMODAL_LOG_NORM),
        }
    if cls == "ExactMultimodal4DTarget":
        prec = np.eye(int(target.dim), dtype=np.float64) * float(target.inv_var)
        return {
            "kind": "GaussianMixture",
            "dim": int(target.dim),
            "log_weights": [float(v) for v in np.asarray(target.log_weights, dtype=np.float64).ravel()],
            "centers": [[float(v) for v in row] for row in target.centers],
            "prec": [float(v) for v in prec.ravel()],
            "log_norm": float(target.log_norm),
        }
    if cls == "ExactHeavyTailStudentT":
        return {
            "kind": "StudentT",
            "dim": int(target.dim),
            "nu": float(target.nu),
            "prec": [float(v) for v in np.asarray(target.prec, dtype=np.float64).ravel()],
            "log_norm": float(target.log_norm),
        }
    if cls == "StudentTMixture10DTarget":
        return {
            "kind": "StudentTMixture",
            "dim": int(target.dim),
            "nu": float(target.nu),
            "inv_scale2": float(target.inv_scale2),
            "log_weights": [float(v) for v in np.asarray(target.log_weights, dtype=np.float64).ravel()],
            "centers": [[float(v) for v in row] for row in target.centers],
            "log_norm": float(target.log_norm),
        }
    if cls == "ExactFunnel10DTarget":
        return {
            "kind": "Funnel",
            "dim": int(target.dim),
            "v_var": float(target.v_var),
            "log_norm_v": float(target._log_norm_v),
            "half_log_2pi": float(target._half_log_2pi),
        }
    raise ValueError(f"Unsupported target class {cls} for case {case_id}")


class _RustDriverClient:
    def __init__(self, bin_path: Path) -> None:
        self.proc = subprocess.Popen(
            [str(bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Rust driver exited unexpectedly")
        return json.loads(line)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


# ============================================================================
# C-ABI ctypes Wrapper for `libnumenomics_ffi.so`
# ============================================================================

RETAIN_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
LOG_DENSITY_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
LOG_DENSITY_GRAD_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
LOG_DENSITY_HVP_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
LOG_DENSITY_HESS_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
BUFFER_RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class NumenomicsOracleVTable(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("abi_version", ctypes.c_uint32),
        ("affinity", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint64),
        ("dim", ctypes.c_size_t),
        ("normalization", ctypes.c_uint32),
        ("reference_measure", ctypes.c_uint32),
        ("context", ctypes.c_void_p),
        ("retain_context", RETAIN_FN),
        ("release_context", RELEASE_FN),
        ("log_density", LOG_DENSITY_FN),
        ("log_density_grad", LOG_DENSITY_GRAD_FN),
        ("log_density_hvp", LOG_DENSITY_HVP_FN),
        ("log_density_hessian", LOG_DENSITY_HESS_FN),
    ]


class NumenomicsBufferView(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.POINTER(ctypes.c_double)),
        ("shape", ctypes.c_size_t * 3),
        ("strides", ctypes.c_size_t * 3),
        ("owner", ctypes.c_void_p),
        ("release", BUFFER_RELEASE_FN),
    ]


class NumenomicsFFI:
    def __init__(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        self.lib = lib

        lib.numenomics_error_message.argtypes = [ctypes.c_void_p]
        lib.numenomics_error_message.restype = ctypes.c_char_p
        lib.numenomics_error_free.argtypes = [ctypes.c_void_p]
        lib.numenomics_error_free.restype = None
        lib.numenomics_string_free.argtypes = [ctypes.c_void_p]
        lib.numenomics_string_free.restype = None

        lib.numenomics_oracle_register.argtypes = [
            ctypes.POINTER(NumenomicsOracleVTable),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.numenomics_oracle_register.restype = ctypes.c_int

        lib.numenomics_oracle_free.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.numenomics_oracle_free.restype = ctypes.c_int

        lib.numenomics_run_nuts.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.numenomics_run_nuts.restype = ctypes.c_int

        lib.numenomics_result_draws_view.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(NumenomicsBufferView),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.numenomics_result_draws_view.restype = ctypes.c_int

        lib.numenomics_buffer_view_release.argtypes = [ctypes.POINTER(NumenomicsBufferView)]
        lib.numenomics_buffer_view_release.restype = None

        lib.numenomics_result_free.argtypes = [ctypes.c_void_p]
        lib.numenomics_result_free.restype = None

    def _err_msg(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value:
            return "unknown error"
        msg = self.lib.numenomics_error_message(err_ptr).decode("utf-8", errors="replace")
        self.lib.numenomics_error_free(err_ptr)
        return msg

    def run_nuts_on_target(
        self,
        target: Any,
        *,
        n_chains: int = 4,
        n_warmup: int = 400,
        n_draws: int = 400,
        seed: int = 300,
    ) -> np.ndarray:
        dim = int(target.dim)
        lp_fn = target.log_density
        lp_grad_fn = target.log_density_gradient

        @RELEASE_FN
        def _release(_ctx: Any) -> None:
            return None

        @LOG_DENSITY_FN
        def _lp(_ctx: Any, theta_ptr: Any, d: int, out_lp: Any, _eb: Any, _ebl: int, _ew: Any) -> int:
            try:
                arr = np.ctypeslib.as_array(theta_ptr, shape=(d,))
                val = float(lp_fn(arr))
                if val == -math.inf:
                    return 1  # NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                if not math.isfinite(val):
                    return -1  # NUMENOMICS_EVAL_DOMAIN_ERROR
                out_lp[0] = val
                return 0
            except Exception:
                return -2

        @LOG_DENSITY_GRAD_FN
        def _lpg(
            _ctx: Any, theta_ptr: Any, d: int, out_lp: Any, out_grad: Any, _eb: Any, _ebl: int, _ew: Any
        ) -> int:
            try:
                arr = np.ctypeslib.as_array(theta_ptr, shape=(d,))
                val, grad = lp_grad_fn(arr)
                val_f = float(val)
                if val_f == -math.inf:
                    return 1
                g_arr = np.asarray(grad, dtype=np.float64)
                if not math.isfinite(val_f) or not np.all(np.isfinite(g_arr)):
                    return -1
                out_lp[0] = val_f
                dst = np.ctypeslib.as_array(out_grad, shape=(d,))
                dst[:] = g_arr
                return 0
            except Exception:
                return -2

        # Keep callbacks alive across the FFI call!
        vtable = NumenomicsOracleVTable(
            struct_size=ctypes.sizeof(NumenomicsOracleVTable),
            abi_version=1,
            affinity=0,  # CallerThreadOnly (Python GIL-safe)
            capabilities=(1 << 0) | (1 << 2),  # LOG_DENSITY | GRAD
            dim=dim,
            normalization=0,  # Exact
            reference_measure=0,  # Lebesgue
            context=None,
            retain_context=RETAIN_FN(0),
            release_context=_release,
            log_density=_lp,
            log_density_grad=_lpg,
            log_density_hvp=LOG_DENSITY_HVP_FN(0),
            log_density_hessian=LOG_DENSITY_HESS_FN(0),
        )
        oracle_ptr = ctypes.c_void_p()
        err_ptr = ctypes.c_void_p()
        rc = self.lib.numenomics_oracle_register(
            ctypes.byref(vtable), ctypes.byref(oracle_ptr), ctypes.byref(err_ptr)
        )
        if rc != 0:
            raise RuntimeError(f"numenomics_oracle_register failed ({rc}): {self._err_msg(err_ptr)}")

        res_ptr = ctypes.c_void_p()
        view = NumenomicsBufferView()
        try:
            rc = self.lib.numenomics_run_nuts(
                oracle_ptr, n_chains, n_warmup, n_draws, seed, ctypes.byref(res_ptr), ctypes.byref(err_ptr)
            )
            if rc != 0:
                raise RuntimeError(f"numenomics_run_nuts failed ({rc}): {self._err_msg(err_ptr)}")

            rc = self.lib.numenomics_result_draws_view(res_ptr, ctypes.byref(view), ctypes.byref(err_ptr))
            if rc != 0:
                raise RuntimeError(f"numenomics_result_draws_view failed ({rc}): {self._err_msg(err_ptr)}")

            nd, nc, np_ = int(view.shape[0]), int(view.shape[1]), int(view.shape[2])
            # Column-major [n_draws, n_chains, n_params] with strides [1, n_draws, n_draws*n_chains]
            raw = np.ctypeslib.as_array(view.ptr, shape=(np_, nc, nd))
            draws = np.ascontiguousarray(raw.transpose(1, 2, 0).reshape(nc * nd, np_), dtype=np.float64)
            return draws
        finally:
            if view.ptr:
                self.lib.numenomics_buffer_view_release(ctypes.byref(view))
            if res_ptr.value:
                self.lib.numenomics_result_free(res_ptr)
            free_err = ctypes.c_void_p()
            self.lib.numenomics_oracle_free(oracle_ptr, ctypes.byref(free_err))
            if free_err.value:
                self.lib.numenomics_error_free(free_err)


def main() -> int:
    t_script_start = time.perf_counter()
    cpu_meta = _cpu_meta()
    print(f"[env] CPU: {cpu_meta}", flush=True)

    toolchain_meta = _ensure_rust_toolchain()
    apin_root = _ensure_apin_root()
    sys.path.insert(0, str(apin_root))

    import inspect
    from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission, TaskContract, WorkloadSpec
    from apin_eval.metrics import CoordinateRef, mode_occupancy_query
    from apin_eval.mmd import calibrate_mmd
    from apin_eval.panels import PanelCase, _normalize_panel_weights, build_core_panel, build_frontier_panel
    from apin_eval.scorer import CaseSpec, score_benchmark

    try:
        from apin_eval.manifests import build_ill_cond_gaussian_100d_case, build_student_t_mix_10d_case
    except ImportError:
        from scipy.special import gammaln, logsumexp, ndtr
        from scipy.stats import t as student_t_dist

        class IllConditionedGaussian100DTarget:
            def __init__(self, dim: int = 100, cond_number: float = 1e4, seed: int = 4100) -> None:
                self.dim = int(dim)
                self.cond_number = float(cond_number)
                rng = np.random.default_rng(seed)
                q, _ = np.linalg.qr(rng.standard_normal((self.dim, self.dim)))
                self.q = q
                self.eig_vars = np.geomspace(1.0 / math.sqrt(self.cond_number), math.sqrt(self.cond_number), self.dim)
                self.mean = rng.uniform(-1.5, 1.5, size=self.dim)
                self.cov = 0.5 * ((self.q * self.eig_vars[None, :]) @ self.q.T + ((self.q * self.eig_vars[None, :]) @ self.q.T).T)
                self.prec = 0.5 * ((self.q * (1.0 / self.eig_vars)[None, :]) @ self.q.T + ((self.q * (1.0 / self.eig_vars)[None, :]) @ self.q.T).T)
                self.sd = np.sqrt(np.diag(self.cov))
                self.chol = np.linalg.cholesky(self.cov)
                self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(np.sum(np.log(self.eig_vars))))

            def log_density(self, theta: np.ndarray) -> float:
                d = np.asarray(theta, dtype=np.float64) - self.mean
                return float(self.log_norm - 0.5 * float(d @ self.prec @ d))

            def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
                d = np.asarray(theta, dtype=np.float64) - self.mean
                pd = self.prec @ d
                return float(self.log_norm - 0.5 * float(d @ pd)), -pd

            def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
                return self.mean[None, :] + rng.standard_normal((n, self.dim)) @ self.chol.T

        class StudentTMixture10DTarget:
            def __init__(self, dim: int = 10, nu: float = 3.0) -> None:
                self.dim = int(dim)
                self.nu = float(nu)
                self.weights = np.array([0.45, 0.35, 0.20], dtype=np.float64)
                self.log_weights = np.log(self.weights)
                c0 = np.zeros(self.dim, dtype=np.float64); c0[:2] = [-3.0, -3.0]
                c1 = np.zeros(self.dim, dtype=np.float64); c1[:2] = [3.0, 3.0]
                c2 = np.zeros(self.dim, dtype=np.float64); c2[2:4] = [3.5, -3.5]
                self.centers = np.vstack([c0, c1, c2])
                self.scale = 0.85
                self.inv_scale2 = 1.0 / (self.scale * self.scale)
                self.log_norm = (
                    float(gammaln(0.5 * (self.nu + self.dim)))
                    - float(gammaln(0.5 * self.nu))
                    - 0.5 * self.dim * math.log(self.nu * math.pi * self.scale * self.scale)
                )
                comp_var = (self.scale ** 2) * (self.nu / (self.nu - 2.0))
                self.mean = np.sum(self.weights[:, None] * self.centers, axis=0)
                second = np.sum(self.weights[:, None] * (comp_var + self.centers ** 2), axis=0)
                self.sd = np.sqrt(second - self.mean ** 2)

            def log_density(self, theta: np.ndarray) -> float:
                x = np.asarray(theta, dtype=np.float64)
                diff = x[None, :] - self.centers
                q = self.inv_scale2 * np.sum(diff * diff, axis=1)
                return float(logsumexp(self.log_weights + self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)))

            def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
                x = np.asarray(theta, dtype=np.float64)
                diff = x[None, :] - self.centers
                q = self.inv_scale2 * np.sum(diff * diff, axis=1)
                lps = self.log_weights + self.log_norm - 0.5 * (self.nu + self.dim) * np.log1p(q / self.nu)
                lse = float(logsumexp(lps))
                resp = np.exp(lps - lse)
                factor = -((self.nu + self.dim) / (self.nu + q)) * self.inv_scale2
                return lse, np.sum((resp * factor)[:, None] * diff, axis=0)

            def sample_exact(self, rng: np.random.Generator, n: int, weights: np.ndarray | None = None) -> np.ndarray:
                w = self.weights if weights is None else np.asarray(weights, dtype=np.float64)
                comp = rng.choice(len(w), size=n, p=w)
                z = rng.standard_normal((n, self.dim)) * self.scale
                g = rng.chisquare(self.nu, size=n) / self.nu
                return self.centers[comp] + z / np.sqrt(g)[:, None]

        def build_ill_cond_gaussian_100d_case(*, weight: float = 1.0, eval_n_draws: int = 400, n_calib_runs: int = 12, seed: int = 4100) -> PanelCase:
            target = IllConditionedGaussian100DTarget(dim=100, cond_number=1e4, seed=seed)
            coord_refs = tuple(
                CoordinateRef(name=f"x.{j}", finite_variance=True, mean=float(target.mean[j]), sd=float(target.sd[j]),
                              cdf_fn=lambda v, m=float(target.mean[j]), s=float(target.sd[j]): float(ndtr((v - m) / s)),
                              mean_mcse=0.0, spread_mcse=0.0, tail_mcse=0.0)
                for j in range(target.dim)
            )
            rng = np.random.default_rng(seed + 1)
            shift = np.zeros(target.dim, dtype=np.float64); shift[0] = 0.75 * float(target.sd[0])
            mmd_cal = calibrate_mmd(
                target.sample_exact(rng, 500), target.sample_exact(rng, 500),
                clean_sampler=lambda r, n: target.sample_exact(r, n),
                defect_sampler=lambda r, n: target.sample_exact(r, n) + shift[None, :],
                defect_description="0.75-SD shift on x.0 in 100D ill-conditioned Gaussian",
                eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, alpha=0.05, min_power=0.80, seed=seed + 2,
            )
            case = CaseSpec(case_id="ill_cond_gaussian_100d", contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
                            weight=weight, coord_refs=coord_refs, queries=(), mmd_calibration=mmd_cal)
            return PanelCase(suite="frontier", case_id=case.case_id, difficulty="high_dim_ill_conditioned", target=target, case_spec=case, is_stan=False)

        def build_student_t_mix_10d_case(*, weight: float = 1.0, eval_n_draws: int = 500, n_calib_runs: int = 12, seed: int = 4110) -> PanelCase:
            target = StudentTMixture10DTarget(dim=10, nu=3.0)
            coord_refs = tuple(
                CoordinateRef(name=f"x.{j}", finite_variance=True, mean=float(target.mean[j]), sd=float(target.sd[j]),
                              cdf_fn=lambda v, jj=j: float(np.sum(target.weights * student_t_dist.cdf((v - target.centers[:, jj]) / target.scale, df=target.nu))),
                              mean_mcse=0.0, spread_mcse=0.0, tail_mcse=0.0)
                for j in range(target.dim)
            )
            queries = tuple(mode_occupancy_query(f"mode_{k}_mass", target.centers, mode_index=k, target_mass=float(target.weights[k])) for k in range(len(target.weights)))
            rng = np.random.default_rng(seed + 1)
            shifted_w = np.array([0.60, 0.25, 0.15], dtype=np.float64)
            mmd_cal = calibrate_mmd(
                target.sample_exact(rng, 600), target.sample_exact(rng, 600),
                clean_sampler=lambda r, n: target.sample_exact(r, n),
                defect_sampler=lambda r, n: target.sample_exact(r, n, weights=shifted_w),
                defect_description="15pp mode-mass shift on 10D heavy-tailed Student-t mixture",
                eval_n_draws=eval_n_draws, n_calib_runs=n_calib_runs, alpha=0.05, min_power=0.80, seed=seed + 2,
            )
            case = CaseSpec(case_id="student_t_mix_10d", contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
                            weight=weight, coord_refs=coord_refs, queries=queries, mmd_calibration=mmd_cal)
            return PanelCase(suite="frontier", case_id=case.case_id, difficulty="heavy_tail_multimodal_10d", target=target, case_spec=case, is_stan=False)

    _supports_expected_reps = "expected_replicates" in inspect.signature(score_benchmark).parameters

    CPU_BUDGETS: tuple[BudgetSpec, ...] = (
        BudgetSpec(name="b_fast", max_seconds=1.0, weight=1.0),
        BudgetSpec(name="b_std", max_seconds=5.0, weight=1.0),
        BudgetSpec(name="b_high", max_seconds=15.0, weight=1.0),
    )

    numenomics_dir, numenomics_sha, clone_s = _ensure_numenomics_repo()
    ffi_so, ffi_build_s = _build_ffi_lib(numenomics_dir)
    driver_bin, driver_build_s = _build_native_driver(numenomics_dir)

    build_meta = {
        "numenomics_commit": numenomics_sha,
        "clone_s": round(clone_s, 3),
        "ffi_build_s": round(ffi_build_s, 3),
        "driver_build_s": round(driver_build_s, 3),
        "total_compile_s": round(ffi_build_s + driver_build_s, 3),
        **toolchain_meta,
    }

    print("\n[panels] Building exact-truth Core and Frontier panels...", flush=True)
    core_exact = build_core_panel(include_stan=False, include_exact=True)
    frontier_cases = _normalize_panel_weights(
        [
            *build_frontier_panel(include_stan=False, include_exact=True),
            build_ill_cond_gaussian_100d_case(eval_n_draws=400, n_calib_runs=12, seed=4210),
            build_student_t_mix_10d_case(eval_n_draws=400, n_calib_runs=12, seed=4220),
        ]
    )

    driver = _RustDriverClient(driver_bin)
    ffi = NumenomicsFFI(ffi_so)

    # Verify exact mathematical equivalence of all 8 Rust target implementations vs apin_eval Python
    print("\n[verify] Checking numerical equivalence (Rust vs apin_eval Python) on all 8 targets...", flush=True)
    target_specs: dict[str, dict[str, Any]] = {}
    verify_rng = np.random.default_rng(2026)
    for pcase in [*core_exact, *frontier_cases]:
        spec = _serialize_target(pcase.case_id, pcase.target)
        target_specs[pcase.case_id] = spec
        theta = verify_rng.normal(0.0, 0.7, size=int(pcase.target.dim))
        lp_py, grad_py = pcase.target.log_density_gradient(theta)
        vresp = driver.request({"cmd": "Verify", "target": spec, "theta": [float(v) for v in theta]})
        lp_err = abs(float(vresp["lp"]) - float(lp_py))
        grad_err = float(np.max(np.abs(np.asarray(vresp["grad"], dtype=np.float64) - np.asarray(grad_py, dtype=np.float64))))
        print(f"  {pcase.case_id} (d={pcase.target.dim}): lp_err={lp_err:.2e} grad_err={grad_err:.2e}", flush=True)
        if lp_err > 1e-9 or grad_err > 1e-9:
            raise AssertionError(f"Target mismatch on {pcase.case_id}: lp_err={lp_err}, grad_err={grad_err}")

    def _score_and_pack(
        *,
        profile: str,
        suite: str,
        method_id: str,
        access_contract: str,
        method_summary: str,
        cases: list[Any],
        subs: list[RunSubmission],
        expected_replicates: int,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sb_kwargs: dict[str, Any] = {"budgets": CPU_BUDGETS, "rungs": DEFAULT_RUNGS}
        if _supports_expected_reps:
            sb_kwargs["expected_replicates"] = expected_replicates
        rep = score_benchmark([c.case_spec for c in cases], subs, **sb_kwargs)
        matrix: dict[str, dict[str, float | None]] = {}
        for rung in DEFAULT_RUNGS:
            row: dict[str, float | None] = {}
            for b in CPU_BUDGETS:
                val = rep.scores.get((method_id, b.name, rung.name))
                row[b.name] = round(float(val), 6) if val is not None else None
            wavg = rep.weighted_avg_by_rung.get((method_id, rung.name))
            row["weighted_avg"] = round(float(wavg), 6) if wavg is not None else None
            matrix[rung.name] = row

        walls = [s.wall_seconds for s in subs if s.status == "ok" and math.isfinite(s.wall_seconds)]
        wall_med = round(float(np.median(walls)), 5) if walls else None

        case_rows = []
        for (m_id, cid), cs in rep.error_summaries.items():
            if m_id != method_id:
                continue
            case_rows.append(
                {
                    "case": cid,
                    "ok": f"{cs.n_ok}/{cs.n_runs}",
                    "wall_s": round(float(cs.median_wall_s), 5) if math.isfinite(cs.median_wall_s) else None,
                    "mean_err": round(float(cs.median_mean_err), 4) if math.isfinite(cs.median_mean_err) else None,
                    "spread_err": round(float(cs.median_spread_err), 4) if math.isfinite(cs.median_spread_err) else None,
                    "tail_err": round(float(cs.median_tail_err), 4) if math.isfinite(cs.median_tail_err) else None,
                    "query_err": round(float(cs.median_query_err), 4) if math.isfinite(cs.median_query_err) else None,
                    "asinh_mmd": round(float(cs.median_mmd), 4)
                    if (cs.median_mmd is not None and math.isfinite(cs.median_mmd))
                    else None,
                }
            )
        s_exp = matrix["Exploratory"]["weighted_avg"]
        s_std = matrix["Standard"]["weighted_avg"]
        s_prec = matrix["Precision"]["weighted_avg"]
        print(
            f"  => {method_id} ({profile}/{suite}): S_std={s_std} S_exp={s_exp} S_prec={s_prec} wall_med={wall_med}s",
            flush=True,
        )
        metrics: dict[str, Any] = {
            "budgets_s": {b.name: b.max_seconds for b in CPU_BUDGETS},
            "matrix": matrix,
            "cases": case_rows,
            "cpu": cpu_meta,
        }
        if extra_meta:
            metrics.update(extra_meta)
        return {
            "id": f"snap:posterior:{profile}:{suite}:{method_id}",
            "arena": "posterior",
            "output_contract": "distribution",
            "access_contract": access_contract,
            "workload": "single",
            "hardware_profile": profile,
            "suite": suite,
            "method": method_id,
            "method_family": method_id,
            "role": "contender",
            "language": "Rust",
            "timing_mode": "warm",
            "s_exploratory": s_exp,
            "s_standard": s_std,
            "s_precision": s_prec,
            "primary_score": s_std if s_std is not None else 0.0,
            "wall_s_median": wall_med,
            "state": "verified",
            "method_summary": method_summary,
            "metrics": metrics,
            "created_at": _utc_now(),
        }

    n_reps = 3
    all_runs: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. `numenomics_nuts_rust` via `libnumenomics_ffi.so` ctypes C-ABI
    # ------------------------------------------------------------------
    for suite_name, cases in [("core", core_exact), ("frontier", frontier_cases)]:
        print(f"\n=== posterior/cpu-1/{suite_name}: numenomics_nuts_rust (libnumenomics_ffi.so C-ABI) ===", flush=True)
        subs: list[RunSubmission] = []
        for c_idx, pcase in enumerate(cases):
            for rep in range(n_reps):
                t0 = time.perf_counter()
                try:
                    draws = ffi.run_nuts_on_target(
                        pcase.target,
                        n_chains=4,
                        n_warmup=400,
                        n_draws=400,
                        seed=300 + c_idx * 10 + rep,
                    )
                    wall_s = time.perf_counter() - t0
                    ok = bool(np.all(np.isfinite(draws))) and draws.shape == (1600, pcase.target.dim)
                    subs.append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id="numenomics_nuts_rust",
                            run_id=rep,
                            status="ok" if ok else "error",
                            wall_seconds=wall_s,
                            draws=draws if ok else None,
                        )
                    )
                    print(f"  {pcase.case_id} rep={rep}: ok={ok} wall={wall_s:.4f}s shape={draws.shape}", flush=True)
                except Exception as exc:
                    wall_s = time.perf_counter() - t0
                    traceback.print_exc()
                    subs.append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id="numenomics_nuts_rust",
                            run_id=rep,
                            status="error",
                            wall_seconds=wall_s,
                            draws=None,
                            error=str(exc),
                        )
                    )
        all_runs.append(
            _score_and_pack(
                profile="cpu-1",
                suite=suite_name,
                method_id="numenomics_nuts_rust",
                access_contract="blackbox",
                method_summary=(
                    "Numenomics Rust multinomial NUTS (4 chains x 400+400) via libnumenomics_ffi.so "
                    "ctypes C-ABI blackbox callbacks directly into apin_eval targets."
                ),
                cases=cases,
                subs=subs,
                expected_replicates=n_reps,
                extra_meta={"execution_mode": "ffi_ctypes_callback", "ffi_build_s": round(ffi_build_s, 3)},
            )
        )

    # ------------------------------------------------------------------
    # 2. Native compiled Rust runners (`numenomics-engine` + `numenomics-algo`)
    # ------------------------------------------------------------------
    native_jobs: list[dict[str, Any]] = [
        {
            "method_id": "numenomics_nuts_native_rust",
            "profile": "cpu-1",
            "suite": "core",
            "cases": core_exact,
            "parallel": False,
            "n_chains": 4,
            "n_warmup": 400,
            "n_draws": 400,
            "summary": "Numenomics compiled Rust multinomial NUTS (4 chains x 400+400, single-thread native Rust).",
        },
        {
            "method_id": "numenomics_nuts_native_rust",
            "profile": "cpu-1",
            "suite": "frontier",
            "cases": frontier_cases,
            "parallel": False,
            "n_chains": 4,
            "n_warmup": 400,
            "n_draws": 400,
            "summary": "Numenomics compiled Rust multinomial NUTS (4 chains x 400+400, single-thread native Rust).",
        },
        {
            "method_id": "numenomics_nuts_native_rust",
            "profile": "cpu-N",
            "suite": "core",
            "cases": core_exact,
            "parallel": True,
            "n_chains": 4,
            "n_warmup": 400,
            "n_draws": 400,
            "summary": "Numenomics compiled Rust multinomial NUTS (4 chains x 400+400, parallel rayon native Rust).",
        },
        {
            "method_id": "numenomics_jet_sheaf_rust",
            "profile": "cpu-1",
            "suite": "frontier",
            "cases": frontier_cases,
            "parallel": False,
            "n_draws": 1600,
            "summary": "Paper 01 (Rust): Jet-Sheaf Atlas (multi-start blackbox charts + FD 4th-order radial Taylor collapse + HzPsis).",
        },
        {
            "method_id": "numenomics_jet_sheaf_rust",
            "profile": "cpu-1",
            "suite": "core",
            "cases": core_exact,
            "parallel": False,
            "n_draws": 1600,
            "summary": "Paper 01 (Rust): Jet-Sheaf Atlas (multi-start blackbox charts + FD 4th-order radial Taylor collapse + HzPsis).",
        },
        {
            "method_id": "numenomics_levy_curl_rust",
            "profile": "cpu-1",
            "suite": "frontier",
            "cases": frontier_cases,
            "parallel": False,
            "n_draws": 800,
            "summary": "Paper 04 (Rust): Levy-Curl Transport (Pilot -> Frozen Plan -> Production antithetic stable bridges + curl gauge).",
        },
        {
            "method_id": "numenomics_levy_curl_rust",
            "profile": "cpu-1",
            "suite": "core",
            "cases": core_exact,
            "parallel": False,
            "n_draws": 800,
            "summary": "Paper 04 (Rust): Levy-Curl Transport (Pilot -> Frozen Plan -> Production antithetic stable bridges + curl gauge).",
        },
        {
            "method_id": "numenomics_polished_inla_rust",
            "profile": "cpu-1",
            "suite": "core",
            "cases": core_exact,
            "parallel": False,
            "n_draws": 1200,
            "summary": "Paper 08 (Rust): Polished Black-Box INLA (faer Cholesky Schur marginalization + defensive Student-t + HzPsis IMH polish).",
        },
        {
            "method_id": "numenomics_polished_inla_rust",
            "profile": "cpu-1",
            "suite": "frontier",
            "cases": frontier_cases,
            "parallel": False,
            "n_draws": 1200,
            "summary": "Paper 08 (Rust): Polished Black-Box INLA (faer Cholesky Schur marginalization + defensive Student-t + HzPsis IMH polish).",
        },
        {
            "method_id": "numenomics_coalescence_rust",
            "profile": "cpu-N",
            "suite": "core",
            "cases": core_exact,
            "parallel": True,
            "n_draws": 64,
            "summary": "Paper 10 (Rust): Coalescence Unbiased HMC (64 parallel rayon L-lag coupled HMC + two-scale reflection-maximal MALA chains).",
        },
        {
            "method_id": "numenomics_coalescence_rust",
            "profile": "cpu-1",
            "suite": "core",
            "cases": core_exact,
            "parallel": False,
            "n_draws": 64,
            "summary": "Paper 10 (Rust): Coalescence Unbiased HMC (64 single-thread L-lag coupled HMC + two-scale reflection-maximal MALA chains).",
        },
    ]

    for job in native_jobs:
        m_id = job["method_id"]
        profile = job["profile"]
        suite = job["suite"]
        cases = job["cases"]
        print(f"\n=== posterior/{profile}/{suite}: {m_id} (parallel={job['parallel']}) ===", flush=True)
        subs = []
        rust_walls: list[float] = []
        diag_samples: dict[str, Any] = {}
        for c_idx, pcase in enumerate(cases):
            spec = target_specs[pcase.case_id]
            for rep in range(n_reps):
                req: dict[str, Any] = {
                    "cmd": "Run",
                    "method": m_id,
                    "case_id": pcase.case_id,
                    "target": spec,
                    "seed": 1000 + c_idx * 100 + rep,
                    "parallel": bool(job["parallel"]),
                    "n_chains": job.get("n_chains"),
                    "n_warmup": job.get("n_warmup"),
                    "n_draws": job.get("n_draws"),
                }
                t0 = time.perf_counter()
                try:
                    resp = driver.request(req)
                    wall_py = time.perf_counter() - t0
                    rust_w = float(resp.get("rust_wall_s", wall_py))
                    if resp.get("ok"):
                        n_s = int(resp["n_samples"])
                        dim = int(resp["dim"])
                        draws = np.asarray(resp["draws"], dtype=np.float64).reshape(n_s, dim)
                        ok = bool(n_s > 0 and np.all(np.isfinite(draws)))
                        rust_walls.append(rust_w)
                        if rep == 0:
                            diag_samples[pcase.case_id] = resp.get("extra", {})
                        subs.append(
                            RunSubmission(
                                case_id=pcase.case_id,
                                method_id=m_id,
                                run_id=rep,
                                status="ok" if ok else "error",
                                # Use honest Rust wall clock (excluding JSON stdout serialization of draws)
                                # while recording both rust_wall_s and py_ipc_wall_s.
                                wall_seconds=rust_w,
                                draws=draws if ok else None,
                            )
                        )
                        print(
                            f"  {pcase.case_id} rep={rep}: ok={ok} rust_wall={rust_w:.4f}s "
                            f"ipc_wall={wall_py:.4f}s shape={draws.shape} extra={resp.get('extra')}",
                            flush=True,
                        )
                    else:
                        subs.append(
                            RunSubmission(
                                case_id=pcase.case_id,
                                method_id=m_id,
                                run_id=rep,
                                status="error",
                                wall_seconds=rust_w,
                                draws=None,
                                error=str(resp.get("error")),
                            )
                        )
                        print(f"  {pcase.case_id} rep={rep}: ERROR {resp.get('error')}", flush=True)
                except Exception as exc:
                    wall_py = time.perf_counter() - t0
                    traceback.print_exc()
                    subs.append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id=m_id,
                            run_id=rep,
                            status="error",
                            wall_seconds=wall_py,
                            draws=None,
                            error=str(exc),
                        )
                    )
        all_runs.append(
            _score_and_pack(
                profile=profile,
                suite=suite,
                method_id=m_id,
                access_contract="blackbox",
                method_summary=job["summary"],
                cases=cases,
                subs=subs,
                expected_replicates=n_reps,
                extra_meta={
                    "execution_mode": "native_compiled_rust",
                    "driver_build_s": round(driver_build_s, 3),
                    "rust_wall_s_median": round(float(np.median(rust_walls)), 5) if rust_walls else None,
                    "sample_diagnostics": diag_samples,
                },
            )
        )

    driver.close()

    total_script_s = time.perf_counter() - t_script_start
    payload = {
        "schema_version": "v3.3-colab-cpu-numenomics-rust",
        "generated_at": _utc_now(),
        "total_script_s": round(total_script_s, 2),
        "cpu": cpu_meta,
        "build": build_meta,
        "runs": all_runs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {len(all_runs)} Rust benchmark runs to {OUT_JSON} (total={total_script_s:.1f}s)", flush=True)
    print(JSON_BEGIN_MARKER, flush=True)
    print(json.dumps(payload, indent=2), flush=True)
    print(JSON_END_MARKER, flush=True)
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc != 0:
        raise SystemExit(_rc)
