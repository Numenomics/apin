#!/usr/bin/env python3
"""Colab Job 2: Stan Forums 7-Arm Controlled Experiment + `apin` CPU Arenas.

Part A: 7-arm controlled experiment on unmodified `eight_schools_centered.stan`,
scored against `eight_schools_exact_ref.py`'s exact 1D-quadrature reference
P(tau < 1 | y) = 0.19990085, charging scouting + warmup + sampling.
Also writes `/content/demo_data.json` (or `DEMO_JSON`) for `render_demo_video.py`.

Part B: `apin` CPU Arenas (`posterior/cpu-1/core`, `posterior/cpu-1/frontier`,
`posterior/cpu-1/stan_core`, `evidence/cpu-1/core`, plus optional `opt_contender.py`,
`audit_contender.py`, and `pde_contender.py` if present in `contenders_cascade/`).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import inspect
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/work"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/out.json"))
DEMO_JSON = Path(os.environ.get("DEMO_JSON", "/content/demo_data.json"))
N_SEEDS = int(os.environ.get("N_SEEDS", "5"))
ES_MAX_EVALS = int(os.environ.get("ES_MAX_EVALS", "120000"))
INSTALL_STAN_DEPS = os.environ.get("INSTALL_STAN_DEPS", "0") == "1"

_HERE = Path(__file__).resolve()
_APIN_ROOT = WORK_DIR / "apin" if (WORK_DIR / "apin").is_dir() else _HERE.parents[2]
if str(_APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_APIN_ROOT))

from apin_eval.audit import (  # noqa: E402
    ALL_FAULT_FAMILIES,
    CALIBRATION_FAULT_FAMILIES,
    build_audit_dataset,
    build_audit_targets,
    evaluate_auditor,
)
from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission  # noqa: E402
from apin_eval.evidence import (  # noqa: E402
    DEFAULT_EVIDENCE_BUDGETS,
    DEFAULT_EVIDENCE_RUNGS,
    build_evidence_panel,
    run_evidence_method,
    score_evidence_benchmark,
)
from apin_eval.manifests import (  # noqa: E402
    OPTIMUM_V2_BUDGETS,
    OPTIMUM_V2_RUNGS,
    PDE_V2_BUDGETS,
    PDE_V2_RUNGS,
    build_ill_cond_gaussian_100d_case,
    build_optimum_v2_cases,
    build_student_t_mix_10d_case,
    make_coupled_hjb_lqg_16d,
)
from apin_eval.optimum import (  # noqa: E402
    build_optimum_panel,
    run_optimum_method,
    score_optimum_benchmark,
)
from apin_eval.panels import (  # noqa: E402
    CORE_STAN_MODELS,
    ExactMultimodal4DTarget,
    _normalize_panel_weights,
    build_core_panel,
    build_frontier_panel,
)
from apin_eval.pde_solution import (  # noqa: E402
    build_pde_panel,
    run_pde_method,
    score_pde_benchmark,
)
from apin_eval.scorer import score_benchmark  # noqa: E402

from contenders_cascade.runners.cascade_ffi import (  # noqa: E402
    MODE_DISABLE_FUNNEL_TRANSFORM,
    MODE_FORCE_NUTS,
    CascadeFFI,
    CascadeFFIError,
)
from contenders_cascade.runners.eight_schools_exact_ref import (  # noqa: E402
    EIGHT_SCHOOLS_SIGMA,
    EIGHT_SCHOOLS_Y,
    solve_eight_schools_exact,
)

CPU_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=1.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=5.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=15.0, weight=1.0),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cpu_meta() -> dict[str, Any]:
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def _resolve_lib_path() -> Path:
    env_path = os.environ.get("NUMENOMICS_FFI_LIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    candidates = [
        WORK_DIR / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        WORK_DIR / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
        WORK_DIR / "libnumenomics_ffi.so",
        _APIN_ROOT.parent / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        _APIN_ROOT.parent / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("libnumenomics_ffi.so not found; set NUMENOMICS_FFI_LIB")


def _maybe_install_stan_deps() -> None:
    if not INSTALL_STAN_DEPS:
        return
    for pkg in ("bridgestan", "cmdstanpy", "nutpie"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"[setup] installing {pkg}...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


# ---------------------------------------------------------------------------
# Eight Schools Oracles (BridgeStan if available, else exact Stan-equivalent)
# ---------------------------------------------------------------------------


class _EightSchoolsAnalyticOracle:
    """Exact unconstrained Stan-equivalent oracle for Eight Schools (centered or noncentered)."""

    def __init__(self, *, centered: bool) -> None:
        self.dim = 10
        self.centered = centered
        self.y = EIGHT_SCHOOLS_Y
        self.sigma = EIGHT_SCHOOLS_SIGMA
        self.inv_s2 = 1.0 / (self.sigma ** 2)

    def log_density_gradient(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        zeros = np.zeros(10, dtype=np.float64)
        if z.shape != (10,) or not np.all(np.isfinite(z)):
            return -math.inf, zeros

        mu = float(z[8])
        log_tau = float(z[9])

        # Reject extreme log_tau where exp(log_tau) or exp(-2 * log_tau) overflows/underflows
        # consistently for BOTH log-density and gradient (no silent clipping mismatch).
        if abs(log_tau) > 350.0:
            return -math.inf, zeros

        tau = math.exp(log_tau)
        inv_tau2 = math.exp(-2.0 * log_tau)
        if not (math.isfinite(tau) and tau > 0.0 and math.isfinite(inv_tau2) and inv_tau2 > 0.0):
            return -math.inf, zeros

        # half-Cauchy(0, 5) + log_tau Jacobian evaluated stably in log-scale
        u = 2.0 * log_tau - 2.0 * math.log(5.0)
        if u > 35.0:
            log1p_exp_u = u
            sig_u = 1.0
        elif u < -35.0:
            log1p_exp_u = math.exp(u)
            sig_u = math.exp(u)
        elif u >= 0.0:
            eu = math.exp(-u)
            log1p_exp_u = u + math.log1p(eu)
            sig_u = 1.0 / (1.0 + eu)
        else:
            eu = math.exp(u)
            log1p_exp_u = math.log1p(eu)
            sig_u = eu / (1.0 + eu)
        lp_tau = -log1p_exp_u + log_tau
        dlp_dlogtau_prior = 1.0 - 2.0 * sig_u

        # Normal(0, 5) prior on mu
        if abs(mu) > 1e150 or not np.all(np.abs(z[:8]) <= 1e150):
            return -math.inf, zeros
        try:
            lp_mu = -0.5 * (mu / 5.0) ** 2
            dlp_dmu_prior = -mu / 25.0

            grad = np.zeros(10, dtype=np.float64)
            if self.centered:
                theta = z[:8]
                diff_th = theta - mu
                sum_sq = float(np.sum(diff_th * diff_th))
                lp_th = -8.0 * log_tau - 0.5 * sum_sq * inv_tau2
                diff_y = self.y - theta
                lp_y = -0.5 * float(np.sum(diff_y * diff_y * self.inv_s2))

                grad[:8] = -diff_th * inv_tau2 + diff_y * self.inv_s2
                grad[8] = dlp_dmu_prior + float(np.sum(diff_th)) * inv_tau2
                grad[9] = dlp_dlogtau_prior - 8.0 + sum_sq * inv_tau2
                lp = lp_tau + lp_mu + lp_th + lp_y
                if not math.isfinite(lp) or not np.all(np.isfinite(grad)):
                    return -math.inf, zeros
                return lp, grad

            theta_trans = z[:8]
            theta = mu + tau * theta_trans
            lp_trans = -0.5 * float(np.sum(theta_trans * theta_trans))
            diff_y = self.y - theta
            lp_y = -0.5 * float(np.sum(diff_y * diff_y * self.inv_s2))

            lik_grad_theta = diff_y * self.inv_s2
            grad[:8] = -theta_trans + lik_grad_theta * tau
            grad[8] = dlp_dmu_prior + float(np.sum(lik_grad_theta))
            grad[9] = dlp_dlogtau_prior + float(np.sum(lik_grad_theta * theta_trans)) * tau
            lp = lp_tau + lp_mu + lp_trans + lp_y
            if not math.isfinite(lp) or not np.all(np.isfinite(grad)):
                return -math.inf, zeros
            return lp, grad
        except (OverflowError, FloatingPointError):
            return -math.inf, zeros

    def log_density(self, z: np.ndarray) -> float:
        lp, _ = self.log_density_gradient(z)
        return lp


class _BridgeStanOracle:
    """Wrapper around `bridgestan.StanModel` matching `CascadeFFI` oracle protocol."""

    def __init__(self, bs_model: Any, *, tmpdir: tempfile.TemporaryDirectory[str] | None = None) -> None:
        self._m = bs_model
        self._tmpdir = tmpdir
        self.dim = int(bs_model.param_unc_num())

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.ascontiguousarray(theta, dtype=np.float64)
        zeros = np.zeros(self.dim, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return -math.inf, zeros
        try:
            lp, grad = self._m.log_density_gradient(arr)
        except (RuntimeError, ValueError, FloatingPointError, OverflowError):
            return -math.inf, zeros
        lp_f = float(lp)
        g_arr = np.asarray(grad, dtype=np.float64)
        if not math.isfinite(lp_f) or not np.all(np.isfinite(g_arr)):
            return -math.inf, zeros
        return lp_f, g_arr

    def log_density(self, theta: np.ndarray) -> float:
        arr = np.ascontiguousarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return -math.inf
        try:
            lp_f = float(self._m.log_density(arr))
        except (RuntimeError, ValueError, FloatingPointError, OverflowError):
            return -math.inf
        return lp_f if math.isfinite(lp_f) else -math.inf


def _copy_stan_to_tempdir(
    stan_file: Path,
    data_file: Path | None = None,
    *,
    stack: contextlib.ExitStack | None = None,
) -> tuple[tempfile.TemporaryDirectory[str], Path, Path | None]:
    """Copy `.stan` (and optional `.json` data) into an isolated temp dir outside `models/`."""
    tmpdir = tempfile.TemporaryDirectory(prefix="apin_stan_build_")
    if stack is not None:
        stack.callback(tmpdir.cleanup)
    tmp_root = Path(tmpdir.name)
    tmp_stan = tmp_root / stan_file.name
    shutil.copy2(stan_file, tmp_stan)
    tmp_data: Path | None = None
    if data_file is not None:
        tmp_data = tmp_root / data_file.name
        shutil.copy2(data_file, tmp_data)
    return tmpdir, tmp_stan, tmp_data


def _load_eight_schools_oracle(
    *,
    centered: bool,
    stack: contextlib.ExitStack | None = None,
) -> tuple[Any, str, Any | None]:
    stan_name = "eight_schools_centered.stan" if centered else "eight_schools_noncentered.stan"
    stan_file = _APIN_ROOT / "models" / stan_name
    data_file = _APIN_ROOT / "data" / "eight_schools.json"
    tmpdir: tempfile.TemporaryDirectory[str] | None = None
    try:
        import bridgestan as bs  # type: ignore[import-not-found]

        tmpdir, tmp_stan, tmp_data = _copy_stan_to_tempdir(stan_file, data_file, stack=stack)
        m = bs.StanModel(str(tmp_stan), data=str(tmp_data))
        return _BridgeStanOracle(m, tmpdir=None if stack is not None else tmpdir), "bridgestan", m
    except Exception as exc:
        if tmpdir is not None and stack is None:
            tmpdir.cleanup()
        return _EightSchoolsAnalyticOracle(centered=centered), f"analytic_stan_equiv ({type(exc).__name__})", None


# ---------------------------------------------------------------------------
# Part A: Stan Forums 7-Arm Controlled Experiment
# ---------------------------------------------------------------------------


def _normalized_weights(n: int, log_weights: np.ndarray | None) -> np.ndarray:
    """Return normalized non-negative importance weights summing to 1."""
    if log_weights is None:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64)
    if lw.shape != (n,):
        raise ValueError(f"log_weights shape {lw.shape} does not match draw count {n}")
    fin = np.isfinite(lw)
    if not np.any(fin):
        raise ValueError("log_weights contains no finite values")
    max_lw = float(np.max(lw[fin]))
    w = np.zeros(n, dtype=np.float64)
    w[fin] = np.exp(lw[fin] - max_lw)
    total = float(np.sum(w))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("log_weights normalization produced non-positive total weight")
    return w / total


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    return [float(np.interp(q, cdf, v)) for q in qs]


def _extract_k_hat_from_summary(summary: dict[str, Any] | None) -> float | None:
    if not isinstance(summary, dict):
        return None
    diag = summary.get("diagnostics")
    if isinstance(diag, dict):
        tail = diag.get("tail_index")
        if isinstance(tail, dict):
            for k in ("Estimated", "estimated", "value", "k_hat"):
                if k in tail and tail[k] is not None and math.isfinite(float(tail[k])):
                    return float(tail[k])
        elif isinstance(tail, (int, float)) and math.isfinite(float(tail)):
            return float(tail)
        for k in ("k_hat_safe", "k_hat_gmr", "k_hat"):
            v = diag.get(k)
            if v is not None and math.isfinite(float(v)):
                return float(v)
    gate = summary.get("gate")
    if isinstance(gate, dict) and gate.get("k_hat") is not None and math.isfinite(float(gate["k_hat"])):
        return float(gate["k_hat"])
    return None


def _score_eight_schools_draws(
    draws: np.ndarray,
    ref: Any,
    *,
    centered: bool,
    wall_s: float,
    log_weights: np.ndarray | None = None,
    divergences: int | None = None,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    log_tau = draws[:, 9]
    tau = np.exp(log_tau)
    if centered:
        theta1 = draws[:, 0]
    else:
        theta1 = draws[:, 8] + tau * draws[:, 0]

    w = _normalized_weights(len(draws), log_weights)
    prob_tau_lt_1 = float(np.sum(w * (tau < 1.0)))
    mean_tau = float(np.sum(w * tau))
    sd_tau = float(math.sqrt(max(0.0, float(np.sum(w * ((tau - mean_tau) ** 2))))))
    tau_q10, tau_q50, tau_q90 = _weighted_quantiles(tau, w, (0.10, 0.50, 0.90))
    mean_theta1 = float(np.sum(w * theta1))
    sd_theta1 = float(math.sqrt(max(0.0, float(np.sum(w * ((theta1 - mean_theta1) ** 2))))))
    th1_q10, th1_q50, th1_q90 = _weighted_quantiles(theta1, w, (0.10, 0.50, 0.90))

    out: dict[str, Any] = {
        "prob_tau_lt_1": prob_tau_lt_1,
        "prob_tau_lt_1_err": abs(prob_tau_lt_1 - ref.prob_tau_lt_1),
        "mean_tau": mean_tau,
        "sd_tau": sd_tau,
        "tau_quantiles": {"q10": tau_q10, "q50": tau_q50, "q90": tau_q90},
        "mean_tau_err": abs(mean_tau - ref.mean_tau),
        "mean_theta1": mean_theta1,
        "sd_theta1": sd_theta1,
        "theta1_quantiles": {"q10": th1_q10, "q50": th1_q50, "q90": th1_q90},
        "mean_theta1_err": abs(mean_theta1 - ref.mean_theta1),
        "weighted": log_weights is not None,
        "wall_s": wall_s,
        "divergences": divergences,
    }
    if summary:
        out["route"] = summary.get("route")
        if summary.get("max_rhat") is not None:
            out["max_rhat"] = summary["max_rhat"]
        if summary.get("min_ess_bulk") is not None:
            out["min_ess_bulk"] = summary["min_ess_bulk"]
        if summary.get("ess_is") is not None:
            out["ess_is"] = summary["ess_is"]
        k_hat = _extract_k_hat_from_summary(summary)
        if k_hat is not None:
            out["k_hat"] = k_hat
        if summary.get("recovered_funnel") is not None:
            out["recovered_funnel"] = summary["recovered_funnel"]
    return out


def _aggregate_arm(arm_name: str, runs: list[dict[str, Any]], *, status: str = "ok", note: str = "") -> dict[str, Any]:
    if status != "ok" or not runs:
        return {
            "arm": arm_name,
            "status": status,
            "note": note,
            "n_seeds": 0,
            "runs": runs,
        }
    errs = [r["prob_tau_lt_1_err"] for r in runs]
    walls = [r["wall_s"] for r in runs]
    divs = [r["divergences"] for r in runs if r.get("divergences") is not None]
    return {
        "arm": arm_name,
        "status": "ok",
        "note": note,
        "n_seeds": len(runs),
        "prob_tau_lt_1_err_mean": float(np.mean(errs)),
        "prob_tau_lt_1_err_median": float(np.median(errs)),
        "prob_tau_lt_1_err_max": float(np.max(errs)),
        "mean_tau_err_median": float(np.median([r["mean_tau_err"] for r in runs])),
        "mean_theta1_err_median": float(np.median([r["mean_theta1_err"] for r in runs])),
        "wall_s_median": float(np.median(walls)),
        "divergences_median": float(np.median(divs)) if divs else None,
        "runs": runs,
    }


def _extract_funnel_params(summary: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    rf = summary.get("recovered_funnel")
    if not isinstance(rf, dict):
        return None, None, None
    alpha = rf.get("alpha", rf.get("alpha_hat"))
    c_k = rf.get("c_k", rf.get("c"))
    if isinstance(c_k, (list, tuple)) and c_k:
        c_k = c_k[0]
    w_mu = rf.get("w_j_mu", rf.get("w_mu"))
    if isinstance(w_mu, (list, tuple)) and w_mu:
        w_mu = w_mu[0]
    return (
        float(alpha) if alpha is not None else None,
        float(c_k) if c_k is not None else None,
        float(w_mu) if w_mu is not None else None,
    )


def run_part_a_eight_schools(ffi: CascadeFFI) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part A: Stan Forums 7-Arm Eight Schools Experiment ===", flush=True)
    ref = solve_eight_schools_exact()
    with contextlib.ExitStack() as stack:
        centered_oracle, c_backend, bs_centered = _load_eight_schools_oracle(centered=True, stack=stack)
        noncentered_oracle, nc_backend, _ = _load_eight_schools_oracle(centered=False, stack=stack)
        print(f"  Exact ref P(tau < 1 | y) = {ref.prob_tau_lt_1:.8f}", flush=True)
        print(f"  Centered backend: {c_backend} | Noncentered backend: {nc_backend}", flush=True)

        stan_centered_path = _APIN_ROOT / "models" / "eight_schools_centered.stan"
        data_path = _APIN_ROOT / "data" / "eight_schools.json"

        n_chains, n_warmup, n_draws = 4, 400, 500
        arms: list[dict[str, Any]] = []
        traj_nuts: dict[str, Any] | None = None
        traj_cascade: dict[str, Any] | None = None

        # Arms 1, 2, 3, 7 via CascadeFFI
        cascade_specs = [
            ("cascade_full", centered_oracle, True, 0),
            ("cascade_nuts_transform_on", centered_oracle, True, MODE_FORCE_NUTS),
            ("cascade_nuts_transform_off", centered_oracle, True, MODE_FORCE_NUTS | MODE_DISABLE_FUNNEL_TRANSFORM),
            ("nuts_hand_noncentered", noncentered_oracle, False, MODE_FORCE_NUTS | MODE_DISABLE_FUNNEL_TRANSFORM),
        ]
        for arm_name, oracle, is_centered, flags in cascade_specs:
            runs: list[dict[str, Any]] = []
            failures: list[dict[str, Any]] = []
            for s in range(N_SEEDS):
                t_rep = time.perf_counter()
                try:
                    res = ffi.run_cascade(
                        oracle,
                        n_chains=n_chains,
                        n_warmup=n_warmup,
                        n_draws=n_draws,
                        max_evals=ES_MAX_EVALS,
                        seed=1000 + s,
                        mode_flags=flags,
                    )
                except CascadeFFIError as exc:
                    failures.append(
                        {
                            "seed": 1000 + s,
                            "status": "budget_exhausted" if exc.budget_exceeded else "failed",
                            "status_code": exc.status_code,
                            "wall_s": time.perf_counter() - t_rep,
                            "error": str(exc),
                        }
                    )
                    continue
                divs = res.summary.get("n_divergent", res.summary.get("n_divergences", res.summary.get("divergences")))
                row = _score_eight_schools_draws(
                    res.draws,
                    ref,
                    centered=is_centered,
                    wall_s=res.wall_seconds,
                    log_weights=res.log_weights,
                    divergences=int(divs) if divs is not None else None,
                    summary=res.summary,
                )
                runs.append(row)
                if traj_nuts is None and arm_name == "cascade_nuts_transform_off":
                    traj_nuts = {
                        "theta1": res.draws[:, 0].tolist(),
                        "log_tau": res.draws[:, 9].tolist(),
                        "log_weights": res.log_weights.tolist() if res.log_weights is not None else None,
                        "divergences": None,
                        "n_divergent": int(divs) if divs is not None else None,
                        "route": str(res.summary.get("route", "")),
                        "max_rhat": res.summary.get("max_rhat"),
                        "min_ess_bulk": res.summary.get("min_ess_bulk"),
                        "ess_is": res.summary.get("ess_is"),
                        "k_hat": _extract_k_hat_from_summary(res.summary),
                    }
                if traj_cascade is None and arm_name == "cascade_full":
                    a_hat, c_k, w_jmu = _extract_funnel_params(res.summary)
                    traj_cascade = {
                        "theta1": res.draws[:, 0].tolist(),
                        "log_tau": res.draws[:, 9].tolist(),
                        "log_weights": res.log_weights.tolist() if res.log_weights is not None else None,
                        "divergences": None,
                        "n_divergent": int(divs) if divs is not None else None,
                        "route": str(res.summary.get("route", "")),
                        "max_rhat": res.summary.get("max_rhat"),
                        "min_ess_bulk": res.summary.get("min_ess_bulk"),
                        "ess_is": res.summary.get("ess_is"),
                        "k_hat": _extract_k_hat_from_summary(res.summary),
                        "alpha_hat": a_hat,
                        "c_k": c_k,
                        "w_j_mu": w_jmu,
                    }
            if runs:
                note = f"{len(failures)}/{N_SEEDS} replicates failed/exhausted" if failures else ""
                agg = _aggregate_arm(arm_name, runs, note=note)
                if failures:
                    agg["failures"] = failures
            else:
                all_budget = all(f.get("status") == "budget_exhausted" for f in failures)
                agg = _aggregate_arm(
                    arm_name,
                    [],
                    status="budget_exhausted" if all_budget else "failed",
                    note=f"0/{N_SEEDS} succeeded (first error: {failures[0]['error'] if failures else 'unknown'})",
                )
                agg["failures"] = failures
            arms.append(agg)
            if agg["status"] == "ok":
                print(
                    f"  {arm_name:<30} |err|_med={agg['prob_tau_lt_1_err_median']:.4f} wall={agg['wall_s_median']:.3f}s ({len(runs)}/{N_SEEDS})",
                    flush=True,
                )
            else:
                print(f"  {arm_name:<30} status={agg['status']} ({agg['note']})", flush=True)

        # Arm 4: cmdstan_centered (compiled in isolated temp dir, never under models/)
        try:
            import cmdstanpy  # type: ignore[import-not-found]

            _, tmp_stan_cmd, tmp_data_cmd = _copy_stan_to_tempdir(stan_centered_path, data_path, stack=stack)
            cmdstan_model = cmdstanpy.CmdStanModel(stan_file=str(tmp_stan_cmd))
            runs_cmd: list[dict[str, Any]] = []
            for s in range(N_SEEDS):
                t0 = time.perf_counter()
                fit = cmdstan_model.sample(
                    data=str(tmp_data_cmd),
                    chains=n_chains,
                    iter_warmup=n_warmup,
                    iter_sampling=n_draws,
                    seed=1000 + s,
                    show_progress=False,
                )
                wall_s = time.perf_counter() - t0
                th1 = fit.stan_variable("theta")[:, 0]
                tau = fit.stan_variable("tau")
                divs = int(np.sum(fit.method_variables()["divergent__"]))
                draws_mat = np.zeros((len(tau), 10), dtype=np.float64)
                draws_mat[:, 0] = th1
                draws_mat[:, 9] = np.log(np.maximum(tau, 1e-300))
                runs_cmd.append(
                    _score_eight_schools_draws(draws_mat, ref, centered=True, wall_s=wall_s, divergences=divs)
                )
            agg = _aggregate_arm("cmdstan_centered", runs_cmd)
        except Exception as exc:
            agg = _aggregate_arm("cmdstan_centered", [], status="skipped", note=f"{type(exc).__name__}: {exc}")
        arms.append(agg)
        print(f"  cmdstan_centered               status={agg['status']} {agg.get('note', '')[:60]}", flush=True)

        # Arms 5 & 6: nutpie_centered_default & nutpie_centered_transform_adapt
        nutpie_mod = None
        nutpie_compiled = None
        nutpie_err = ""
        try:
            import nutpie  # type: ignore[import-not-found]

            nutpie_mod = nutpie
            if bs_centered is not None and hasattr(nutpie, "from_stan_model"):
                nutpie_compiled = nutpie.from_stan_model(bs_centered)
            elif hasattr(nutpie, "compile_stan_model"):
                nutpie_compiled = nutpie.compile_stan_model(code=stan_centered_path.read_text()).with_data(
                    **json.loads(data_path.read_text())
                )
        except Exception as exc:
            nutpie_err = f"{type(exc).__name__}: {exc}"

        for arm_name, use_ta in (
            ("nutpie_centered_default", False),
            ("nutpie_centered_transform_adapt", True),
        ):
            if nutpie_mod is None or nutpie_compiled is None:
                agg = _aggregate_arm(arm_name, [], status="skipped", note=nutpie_err or "nutpie/bridgestan unavailable")
                arms.append(agg)
                print(f"  {arm_name:<30} status=skipped ({agg['note'][:50]})", flush=True)
                continue
            try:
                sig = inspect.signature(nutpie_mod.sample)
                kwargs: dict[str, Any] = {"chains": n_chains, "tune": n_warmup, "draws": n_draws}
                if use_ta:
                    if "adaptation" in sig.parameters:
                        kwargs["adaptation"] = "flow"
                    elif "transform_adapt" in sig.parameters:
                        kwargs["transform_adapt"] = True
                    else:
                        raise RuntimeError("nutpie.sample lacks adaptation='flow' / transform_adapt")
                runs_np: list[dict[str, Any]] = []
                failures_np: list[dict[str, Any]] = []
                for s in range(N_SEEDS):
                    t0 = time.perf_counter()
                    try:
                        tr = nutpie_mod.sample(nutpie_compiled, seed=1000 + s, **kwargs)
                        wall_s = time.perf_counter() - t0
                        post = tr.posterior
                        th1 = np.asarray(post["theta"]).reshape(-1, 8)[:, 0]
                        tau = np.asarray(post["tau"]).reshape(-1)
                        div_arr = np.asarray(tr.sample_stats["diverging"]).reshape(-1).astype(bool)
                        divs = int(np.sum(div_arr))
                        draws_mat = np.zeros((len(tau), 10), dtype=np.float64)
                        draws_mat[:, 0] = th1
                        draws_mat[:, 9] = np.log(np.maximum(tau, 1e-300))
                        runs_np.append(
                            _score_eight_schools_draws(draws_mat, ref, centered=True, wall_s=wall_s, divergences=divs)
                        )
                        if traj_nuts is None and arm_name == "nutpie_centered_default":
                            traj_nuts = {
                                "theta1": draws_mat[:, 0].tolist(),
                                "log_tau": draws_mat[:, 9].tolist(),
                                "log_weights": None,
                                "divergences": div_arr.tolist(),
                                "n_divergent": divs,
                                "route": "nutpie_centered_default",
                            }
                    except Exception as exc:
                        failures_np.append(
                            {
                                "seed": 1000 + s,
                                "wall_s": time.perf_counter() - t0,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                if runs_np:
                    note_np = f"{len(failures_np)}/{N_SEEDS} replicates failed" if failures_np else ""
                    agg = _aggregate_arm(arm_name, runs_np, note=note_np)
                    if failures_np:
                        agg["failures"] = failures_np
                else:
                    first_err = failures_np[0]["error"] if failures_np else "unknown"
                    agg = _aggregate_arm(arm_name, [], status="failed", note=f"0/{N_SEEDS} succeeded ({first_err})")
                    agg["failures"] = failures_np
            except Exception as exc:
                agg = _aggregate_arm(arm_name, [], status="skipped", note=f"{type(exc).__name__}: {exc}")
            arms.append(agg)
            print(f"  {arm_name:<30} status={agg['status']}", flush=True)

        # Separated multimodal demo trajectories for Scene 2
        mm_target = ExactMultimodal4DTarget()
        n_modes = int(len(mm_target.centers))
        mm_nuts = ffi.run_cascade(
            mm_target,
            n_chains=4,
            n_warmup=300,
            n_draws=400,
            max_evals=ES_MAX_EVALS,
            seed=42,
            mode_flags=MODE_FORCE_NUTS | MODE_DISABLE_FUNNEL_TRANSFORM,
        )
        mm_casc = ffi.run_cascade(
            mm_target,
            n_chains=4,
            n_warmup=300,
            n_draws=400,
            max_evals=ES_MAX_EVALS,
            seed=42,
            mode_flags=0,
        )

        def _count_modes(draws: np.ndarray, centers: np.ndarray) -> int:
            found = 0
            for c in centers:
                if np.any(np.linalg.norm(draws - c[None, :], axis=1) < 1.5):
                    found += 1
            return found

        demo_es = {
            "exact_prob_tau_lt_1": ref.prob_tau_lt_1,
            "nuts": traj_nuts,
            "cascade": traj_cascade,
        }
        demo_mm = {
            "title": f"{n_modes}-Mode Mixture (exact_multimodal_4d)",
            "n_modes": n_modes,
            "mode_centers": mm_target.centers[:, :2].tolist(),
            "mode_weights": np.exp(mm_target.log_weights).tolist(),
            "nuts": {
                "xy": mm_nuts.draws[:, :2].tolist(),
                "log_weights": mm_nuts.log_weights.tolist() if mm_nuts.log_weights is not None else None,
                "modes_found": _count_modes(mm_nuts.draws, mm_target.centers),
                "route": str(mm_nuts.summary.get("route", "")),
                "rhat": mm_nuts.summary.get("max_rhat"),
                "min_ess_bulk": mm_nuts.summary.get("min_ess_bulk"),
                "ess_is": mm_nuts.summary.get("ess_is"),
                "k_hat": _extract_k_hat_from_summary(mm_nuts.summary),
                "n_divergent": mm_nuts.summary.get("n_divergent"),
            },
            "cascade": {
                "xy": mm_casc.draws[:, :2].tolist(),
                "log_weights": mm_casc.log_weights.tolist() if mm_casc.log_weights is not None else None,
                "modes_found": _count_modes(mm_casc.draws, mm_target.centers),
                "route": str(mm_casc.summary.get("route", "")),
                "rhat": mm_casc.summary.get("max_rhat"),
                "min_ess_bulk": mm_casc.summary.get("min_ess_bulk"),
                "ess_is": mm_casc.summary.get("ess_is"),
                "k_hat": _extract_k_hat_from_summary(mm_casc.summary),
                "n_divergent": mm_casc.summary.get("n_divergent"),
            },
        }
        part_a_res = {
            "exact_ref": ref.to_summary_dict(),
            "n_seeds": N_SEEDS,
            "arms": arms,
        }
        return part_a_res, {"eight_schools": demo_es, "multimodal": demo_mm}


# ---------------------------------------------------------------------------
# Part B: `apin` CPU Arenas
# ---------------------------------------------------------------------------


def _run_posterior_suite(
    ffi: CascadeFFI,
    *,
    suite: str,
    cases: list[Any],
    n_reps: int = 3,
) -> dict[str, Any]:
    print(f"\n=== Part B: posterior/cpu-1/{suite} ({len(cases)} cases, {n_reps} reps) ===", flush=True)
    subs_by_budget: dict[str, list[RunSubmission]] = {b.name: [] for b in CPU_BUDGETS}
    all_ok_walls: list[float] = []
    for c_idx, pcase in enumerate(cases):
        for b in CPU_BUDGETS:
            for rep in range(n_reps):
                rng = np.random.default_rng(10_000 + c_idx * 100 + rep)
                t0 = time.perf_counter()
                try:
                    u_draws, lw = ffi.approximate(pcase.target, b, rng)
                    wall_s = time.perf_counter() - t0
                    if pcase.postprocess is not None:
                        draws, lw, lp_vals, counts = pcase.postprocess(u_draws, lw, {})
                    else:
                        draws, lp_vals, counts = u_draws, None, {}
                    status = "timeout" if wall_s > b.max_seconds else "ok"
                    if status == "ok":
                        all_ok_walls.append(wall_s)
                    subs_by_budget[b.name].append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id="numenomics_cascade",
                            run_id=rep,
                            wall_seconds=wall_s,
                            status=status,
                            draws=draws if status == "ok" else None,
                            log_weights=lw if status == "ok" else None,
                            lp=lp_vals,
                            oracle_counts=counts,
                        )
                    )
                except Exception as exc:
                    wall_s = time.perf_counter() - t0
                    subs_by_budget[b.name].append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id="numenomics_cascade",
                            run_id=rep,
                            wall_seconds=wall_s,
                            status="crash",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )

    # Score each budget separately (each budget has its own sampler config & unique run_id 0..n_reps-1)
    case_specs = [c.case_spec for c in cases]
    per_budget_reports: dict[str, Any] = {}
    for b in CPU_BUDGETS:
        per_budget_reports[b.name] = score_benchmark(
            case_specs,
            subs_by_budget[b.name],
            budgets=(b,),
            rungs=DEFAULT_RUNGS,
            expected_replicates=n_reps,
        )

    matrix: dict[str, dict[str, float | None]] = {}
    for rung in DEFAULT_RUNGS:
        row: dict[str, float | None] = {}
        num = 0.0
        den = 0.0
        for b in CPU_BUDGETS:
            val = per_budget_reports[b.name].scores.get(("numenomics_cascade", b.name, rung.name))
            row[b.name] = round(float(val), 6) if val is not None else None
            if val is not None:
                num += float(b.weight) * float(val)
                den += float(b.weight)
        row["weighted_avg"] = round(num / den, 6) if den > 0.0 else None
        matrix[rung.name] = row

    s_std = matrix["Standard"]["weighted_avg"]
    print(f"  => posterior/cpu-1/{suite}: S_std={s_std} wall_med={np.median(all_ok_walls) if all_ok_walls else None}", flush=True)
    return {
        "arena": "posterior",
        "suite": suite,
        "status": "ok",
        "s_exploratory": matrix["Exploratory"]["weighted_avg"],
        "s_standard": s_std,
        "s_precision": matrix["Precision"]["weighted_avg"],
        "wall_s_median": round(float(np.median(all_ok_walls)), 4) if all_ok_walls else None,
        "matrix": matrix,
    }


def _run_evidence_arena(ffi: CascadeFFI, n_reps: int = 5) -> dict[str, Any]:
    print(f"\n=== Part B: evidence/cpu-1/core ({n_reps} reps) ===", flush=True)
    cases = build_evidence_panel(include_consensus_case=False)
    subs = []
    for c_idx, case in enumerate(cases):
        for rep in range(n_reps):
            sub = run_evidence_method(
                case,
                "numenomics_cascade",
                ffi.estimate_evidence,
                run_id=rep,
                seed=20_000 + c_idx * 100 + rep,
            )
            subs.append(sub)
    card = score_evidence_benchmark(
        cases,
        subs,
        budgets=DEFAULT_EVIDENCE_BUDGETS,
        rungs=DEFAULT_EVIDENCE_RUNGS,
    )
    s_std = card.avg_s.get(("numenomics_cascade", "Standard"))
    s_exp = card.avg_s.get(("numenomics_cascade", "Exploratory"))
    s_prec = card.avg_s.get(("numenomics_cascade", "Precision"))
    print(f"  => evidence/cpu-1/core: S_std={s_std}", flush=True)
    return {
        "arena": "evidence",
        "suite": "core",
        "status": "ok",
        "s_exploratory": round(float(s_exp), 6) if s_exp is not None else None,
        "s_standard": round(float(s_std), 6) if s_std is not None else None,
        "s_precision": round(float(s_prec), 6) if s_prec is not None else None,
    }


def _run_optional_contenders() -> dict[str, Any]:
    optional: dict[str, Any] = {}
    cc_dir = _APIN_ROOT / "contenders_cascade"

    # Optimum v2
    if (cc_dir / "opt_contender.py").is_file():
        print("\n=== Part B (optional): optimum/cpu-1/nonconvex_certified ===", flush=True)
        from contenders_cascade.opt_contender import solve_cascade_opt  # noqa: E402

        v1_panel = build_optimum_panel()
        cert_box = [c for c in v1_panel if c.case_id == "certified_poly_box_4d"]
        opt_cases = (*build_optimum_v2_cases(), *cert_box)
        subs = []
        for case in opt_cases:
            subs.extend(run_optimum_method(case, "cascade_opt", solve_cascade_opt, n_replicates=3, seed=202606))
        card = score_optimum_benchmark(opt_cases, subs, budgets=OPTIMUM_V2_BUDGETS, rungs=OPTIMUM_V2_RUNGS)
        s_std = float(card.avg_s.get(("cascade_opt", "Standard"), 0.0))
        print(f"  => optimum S_std={s_std:.4f}", flush=True)
        optional["optimum"] = {
            "arena": "optimum",
            "suite": "nonconvex_certified",
            "s_exploratory": round(float(card.avg_s.get(("cascade_opt", "Exploratory"), 0.0)), 6),
            "s_standard": round(s_std, 6),
            "s_precision": round(float(card.avg_s.get(("cascade_opt", "Precision"), 0.0)), 6),
            "cert_violations": int(card.total_cert_violations_by_method.get("cascade_opt", 0)),
        }

    # Audit
    if (cc_dir / "audit_contender.py").is_file():
        print("\n=== Part B (optional): audit/cpu-1/diagnostics ===", flush=True)
        from contenders_cascade.audit_contender import CascadeAuditor  # noqa: E402

        targets = build_audit_targets()
        cal_cands, _, _ = build_audit_dataset(
            targets,
            n_clean=24,
            fault_families=CALIBRATION_FAULT_FAMILIES,
            faults_per_family_severity=1,
            n_draws=200,
            seed=20260301,
            split_prefix="cal",
        )
        eval_cands, eval_mix, eval_joint = build_audit_dataset(
            targets,
            n_clean=24,
            fault_families=ALL_FAULT_FAMILIES,
            faults_per_family_severity=2,
            n_draws=200,
            seed=20260302,
            split_prefix="eval",
        )
        aud = CascadeAuditor()
        rep = evaluate_auditor(
            aud,
            targets,
            cal_cands,
            eval_cands,
            eval_mix,
            eval_clean_joint_mixture=eval_joint,
            target_fpr=0.05,
            seed=20260303,
        )
        print(f"  => audit tpr_heldout={rep.tpr_heldout:.4f} fpr_ucb={rep.fpr_ucb_95:.4f}", flush=True)
        optional["audit"] = {
            "arena": "audit",
            "suite": "diagnostics",
            "tpr_seen": round(float(rep.tpr_seen), 6),
            "tpr_held_out": round(float(rep.tpr_heldout), 6),
            "fpr": round(float(rep.fpr), 6),
            "k_fp": int(rep.k_fp),
            "n_clean": int(rep.n_clean),
            "fpr_ucb_95": round(float(rep.fpr_ucb_95), 6),
            "primary_score": round(float(rep.tpr_heldout), 6),
        }

    # PDE v2
    if (cc_dir / "pde_contender.py").is_file():
        print("\n=== Part B (optional): pde/cpu-1/highd_forward ===", flush=True)
        from contenders_cascade.pde_contender import solve_cascade_pde  # noqa: E402

        v1_pde = build_pde_panel()
        pde_cases = (make_coupled_hjb_lqg_16d(), *[c for c in v1_pde if c.case_id != "hjb_lqg_16d"])
        subs = []
        for case in pde_cases:
            subs.extend(
                run_pde_method(
                    case, "cascade_pde", solve_cascade_pde, n_replicates=3, n_interior=48, n_boundary=16, seed=202660
                )
            )
        card = score_pde_benchmark(pde_cases, subs, budgets=PDE_V2_BUDGETS, rungs=PDE_V2_RUNGS)
        s_std = float(card.avg_s.get(("cascade_pde", "Standard"), 0.0))
        print(f"  => pde S_std={s_std:.4f}", flush=True)
        optional["pde"] = {
            "arena": "pde",
            "suite": "highd_forward",
            "s_exploratory": round(float(card.avg_s.get(("cascade_pde", "Exploratory"), 0.0)), 6),
            "s_standard": round(s_std, 6),
            "s_precision": round(float(card.avg_s.get(("cascade_pde", "Precision"), 0.0)), 6),
        }

    return optional


def main() -> int:
    t0 = time.perf_counter()
    _maybe_install_stan_deps()
    lib_path = _resolve_lib_path()
    ffi = CascadeFFI(lib_path)

    part_a, demo_parts = run_part_a_eight_schools(ffi)

    # Part B panels
    core_cases = build_core_panel(include_stan=False, include_exact=True)
    frontier_base = build_frontier_panel(include_stan=False, include_exact=True)
    frontier_cases = _normalize_panel_weights(
        [
            *frontier_base,
            build_ill_cond_gaussian_100d_case(eval_n_draws=400, n_calib_runs=12, seed=4210),
            build_student_t_mix_10d_case(eval_n_draws=400, n_calib_runs=12, seed=4220),
        ]
    )

    part_b: dict[str, Any] = {
        "posterior_core": _run_posterior_suite(ffi, suite="core", cases=core_cases, n_reps=3),
        "posterior_frontier": _run_posterior_suite(ffi, suite="frontier", cases=frontier_cases, n_reps=3),
    }

    try:
        stan_core_cases = build_core_panel(include_stan=True, stan_models=CORE_STAN_MODELS, include_exact=False)
        part_b["posterior_stan_core"] = _run_posterior_suite(ffi, suite="stan_core", cases=stan_core_cases, n_reps=3)
    except Exception as exc:
        print(f"\n=== Part B: posterior/cpu-1/stan_core SKIPPED ({type(exc).__name__}: {exc}) ===", flush=True)
        part_b["posterior_stan_core"] = {"arena": "posterior", "suite": "stan_core", "status": "skipped", "note": str(exc)}

    part_b["evidence_core"] = _run_evidence_arena(ffi, n_reps=5)
    part_b["optional_contenders"] = _run_optional_contenders()

    # Build demo_data.json scorecard (comparing measured Cascade scores against published v3_baseline.json SOTA)
    apin_arenas_rows = [
        {
            "arena": "posterior/core",
            "cascade_score": part_b["posterior_core"].get("s_standard"),
            "baseline_name": "nutpie",
            "baseline_score": 0.778,
            "notes": "(cpu-1 Standard)",
        },
        {
            "arena": "posterior/frontier",
            "cascade_score": part_b["posterior_frontier"].get("s_standard"),
            "baseline_name": "best prior",
            "baseline_score": 0.389,
            "notes": "(nutpie 0.148)",
        },
        {
            "arena": "evidence/core",
            "cascade_score": part_b["evidence_core"].get("s_standard"),
            "baseline_name": "def_is_bridge",
            "baseline_score": 0.933,
            "notes": "(cpu-1 Standard)",
        },
    ]
    _prior_sota = {
        "optimum": ("multistart_lbfgs", 0.333),
        "audit": ("nuts_mmd", 0.625),
        "pde": ("controlled_sde", 0.917),
    }
    for opt_key, opt_val in part_b["optional_contenders"].items():
        b_name, b_score = _prior_sota.get(opt_key, ("SOTA", 0.0))
        apin_arenas_rows.append(
            {
                "arena": f"{opt_key}/{opt_val.get('suite', '')}",
                "cascade_score": opt_val.get("s_standard", opt_val.get("primary_score")),
                "baseline_name": b_name,
                "baseline_score": b_score,
                "notes": "",
            }
        )

    es_table = [
        {
            "method": a["arm"],
            "prob_tau_lt_1_err": a.get("prob_tau_lt_1_err_median"),
            "divergences": a.get("divergences_median"),
            "wall_s": a.get("wall_s_median"),
        }
        for a in part_a["arms"]
    ]

    demo_payload = {
        **demo_parts,
        "scorecard": {
            "apin_arenas": apin_arenas_rows,
            "eight_schools_table": es_table,
        },
    }
    DEMO_JSON.parent.mkdir(parents=True, exist_ok=True)
    DEMO_JSON.write_text(json.dumps(demo_payload, indent=2), encoding="utf-8")

    out_payload = {
        "schema_version": "v1-colab-stan-and-apin-cpu",
        "generated_at": _utc_now(),
        "lib_path": str(lib_path),
        "cpu": _cpu_meta(),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "part_a_eight_schools": part_a,
        "part_b_apin_cpu": part_b,
        "demo_json_path": str(DEMO_JSON),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nWrote results to {OUT_JSON} and demo data to {DEMO_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
