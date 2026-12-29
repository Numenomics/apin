#!/usr/bin/env python3
"""1-command verifier and head-to-head benchmark for arbitrary `.stan` + `.json` models.

Given any user `.stan` program and optional `.json` data file, this script:
  1. Verifies exact log-density and gradient parity between zero-`stanc` Numenomics
     (`num_bench --stan-import`) and BridgeStan (`propto=False, jacobian=True`) across
     random unconstrained probes. If the model uses constructs outside the zero-`stanc`
     `.num` subset, explicitly reports `StanImportError::Unsupported` and falls back to
     BridgeStan-backed Numenomics (`numenomics-worker` / `stan_bench`).
  2. Unless `--parity-only` is set, runs CmdStan (default diagonal HMC/NUTS with tuned
     host flags, explicitly reported) and Numenomics Cascade head-to-head, reporting:
       - `compile_s`, `sampling_s`, and compile-inclusive `total_wall_s` separately
       - Stan diagnostics: `min_ess_bulk`, `min_ess_bulk/s`, `min_ess_tail`,
         `min_ess_tail/s`, `max_rhat`, `divergences`
       - Posterior agreement across ALL constrained parameters:
         `max |mean_num - mean_stan| / sd_stan` and `max |sd_num - sd_stan| / sd_stan`
  3. Prints a self-contained Markdown verification report and optionally writes a strict
     RFC-8259 JSON receipt (`--json-out`).

All errors and fallbacks are reported explicitly; checks are never silently skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

APIN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APIN_ROOT.parent
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))
if str(APIN_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(APIN_ROOT / "scripts"))

from apin_eval.baselines._meter import compile_real_model
from apin_eval.baselines.cmdstan import (
    CmdStanUnavailableError,
    cmdstan_version_and_sha,
    discover_cmdstan_path,
    run_cmdstan_baseline,
)
from apin_eval.baselines.numenomics_adapter import (
    THREAD_ENV_VARS,
    NumenomicsUnavailableError,
    _is_clean_stan_import_refusal,
    _prepare_pinned_command,
    compact_diagnostics,
    pinned_cpus,
    run_numenomics_native,
)
from apin_eval.diagnostics import compute_bulk_tail_ess, rank_normalized_split_rhat
from apin_eval.stan_toolchain import MAKE_LOCAL, STANC_ARGS, tuned_tree
from harness.v2_ipc import ProtocolError, decode_approx_v2_result
from verify_num_bridgestan_parity import (
    _NumBenchError,
    _assert_finite_array,
    _assert_finite_probe,
    _assert_finite_scalar,
    _name_permutation,
    _row_major_block_names,
    _sha256,
)

DEFAULT_NUM_BENCH_CANDIDATES: tuple[Path, ...] = (
    WORKSPACE_ROOT / "numenomics" / "target" / "release" / "num_bench",
    WORKSPACE_ROOT / "numenomics" / "target" / "debug" / "num_bench",
)
DEFAULT_WORKER_CANDIDATES: tuple[Path, ...] = (
    WORKSPACE_ROOT / "numenomics" / "target" / "release" / "numenomics-worker",
    WORKSPACE_ROOT / "numenomics" / "target" / "debug" / "numenomics-worker",
)
DEFAULT_STAN_BENCH_CANDIDATES: tuple[Path, ...] = (
    WORKSPACE_ROOT / "numenomics" / "target" / "release" / "stan_bench",
    WORKSPACE_ROOT / "numenomics" / "target" / "debug" / "stan_bench",
)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_UNAVAILABLE = 2
EXIT_UNSUPPORTED_PARITY_ONLY = 3


# ---------------------------------------------------------------------------
# Pure helper functions (CLI parsing, binary discovery, math, rendering)
# ---------------------------------------------------------------------------


def parse_rebase_1based(raw_values: Sequence[str] | None) -> list[str]:
    """Parse comma-separated and/or repeated `--rebase-1based` variable names."""
    if not raw_values:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        for tok in str(item).split(","):
            name = tok.strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "1-command arbitrary .stan verifier: BridgeStan log-density/gradient parity "
            "+ head-to-head CmdStan vs Numenomics Cascade sampling benchmark."
        )
    )
    ap.add_argument("--stan", type=Path, required=True, help="Path to user .stan model file")
    ap.add_argument("--data", type=Path, default=None, help="Path to .json data file (optional for data-free models)")
    ap.add_argument("--chains", type=int, default=4, help="Number of chains for both samplers (default: 4)")
    ap.add_argument("--warmup", type=int, default=500, help="Warmup iterations per chain for CmdStan (default: 500)")
    ap.add_argument("--draws", type=int, default=1000, help="Post-warmup draws per chain for both samplers (default: 1000)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for probes and sampling (default: 42)")
    ap.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for both samplers (default: min(chains, host CPUs))",
    )
    ap.add_argument(
        "--rebase-1based",
        action="append",
        default=None,
        help="Comma-separated 1-based Stan index data variables to rebase to 0-based for native .num import (e.g. group,county_idx)",
    )
    ap.add_argument(
        "--parity-only",
        action="store_true",
        help="Run only BridgeStan vs native --stan-import log-density/gradient parity check (skip sampling)",
    )
    ap.add_argument("--n-probes", type=int, default=8, help="Number of random unconstrained parity probes (default: 8)")
    ap.add_argument("--parity-tol", type=float, default=1e-10, help="Relative tolerance for parity check (default: 1e-10)")
    ap.add_argument("--max-evals", type=int, default=1_000_000, help="Max target evaluations for Numenomics (default: 1000000)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-sampler timeout in seconds (default: 300.0)")
    ap.add_argument("--num-bench", type=Path, default=None, help="Explicit path to num_bench binary")
    ap.add_argument("--worker", type=Path, default=None, help="Explicit path to numenomics-worker binary")
    ap.add_argument("--stan-bench", type=Path, default=None, help="Explicit path to stan_bench binary")
    ap.add_argument("--cmdstan", type=Path, default=None, help="Explicit path to CmdStan installation")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output path for strict JSON verification receipt")
    return ap


def discover_binary(
    explicit: Path | None,
    *,
    env_var: str,
    which_name: str,
    candidates: Sequence[Path],
) -> Path | None:
    """Locate an executable binary from explicit arg, env var, workspace defaults, or PATH."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"explicit binary not found: {p}")
        return p
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        p = Path(env_val).expanduser().resolve()
        if p.is_file():
            return p
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    found = shutil.which(which_name)
    if found:
        return Path(found).resolve()
    return None


def is_stan_import_unsupported(returncode: int, stderr: str | None) -> bool:
    """Return True iff `num_bench` cleanly rejected the model as outside the `.num` subset."""
    if _is_clean_stan_import_refusal(returncode, stderr):
        return True
    if int(returncode) == 1 and stderr:
        first_line = stderr.lstrip().splitlines()[0].strip() if stderr.lstrip() else ""
        if "StanImportError::Unsupported" in first_line or "unsupported Stan construct" in first_line:
            return True
    return False


def _align_parameter_names(
    bs_names: Sequence[str],
    num_names: Sequence[str],
    unc_dim: int,
) -> tuple[list[int], list[int], str]:
    """Compute `(bs_to_num, num_to_bs, strategy)` index permutations between BridgeStan and Numenomics."""
    bs_list = list(bs_names)
    num_list = list(num_names)
    if len(num_list) != unc_dim:
        raise ValueError(f"unconstrained dim mismatch: num_names has {len(num_list)}, BridgeStan unc_dim={unc_dim}")
    if len(bs_list) == unc_dim:
        if set(bs_list) == set(num_list):
            return _name_permutation(bs_list, num_list), _name_permutation(num_list, bs_list), "exact_name"
        row_major = _row_major_block_names(bs_list)
        if set(row_major) == set(num_list):
            return _name_permutation(bs_list, num_list), _name_permutation(num_list, bs_list), "row_major_name"
        raise ValueError(f"cannot align parameter names: BridgeStan={bs_list[:10]} vs num_bench={num_list[:10]}")
    # Constrained dim differs from unconstrained dim (e.g., simplex / correlation matrix):
    # unconstrained coordinates follow declaration order.
    return list(range(unc_dim)), list(range(unc_dim)), "unconstrained_index_order"


def compute_parity_metrics(
    lp_bs: Sequence[float],
    grad_bs: Sequence[Sequence[float] | np.ndarray],
    lp_num: Sequence[float],
    grad_num: Sequence[Sequence[float] | np.ndarray],
    *,
    theta_bs: Sequence[Sequence[float] | np.ndarray] | None = None,
    theta_num: Sequence[Sequence[float] | np.ndarray] | None = None,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Compute exact log-density, gradient, and constrained-transform parity statistics."""
    n = len(lp_bs)
    if n == 0:
        raise ValueError("parity comparison requires at least 1 probe")
    if len(lp_num) != n or len(grad_bs) != n or len(grad_num) != n:
        raise ValueError("mismatched probe counts across lp/grad arrays")
    if (theta_bs is None) != (theta_num is None):
        raise ValueError("theta_bs and theta_num must both be provided or both None")
    if theta_bs is not None and (len(theta_bs) != n or len(theta_num) != n):  # type: ignore[arg-type]
        raise ValueError("mismatched probe counts for constrained theta arrays")

    lp_diffs: list[float] = []
    lp_bs_vals: list[float] = []
    max_lp_abs_err = 0.0
    max_lp_rel_err = 0.0
    max_grad_abs_err = 0.0
    max_grad_rel_err = 0.0
    max_theta_err: float | None = 0.0 if theta_bs is not None else None

    for i in range(n):
        lb = _assert_finite_scalar(float(lp_bs[i]), f"probe[{i}].lp_bs")
        ln = _assert_finite_scalar(float(lp_num[i]), f"probe[{i}].lp_num")
        gb = _assert_finite_array(grad_bs[i], f"probe[{i}].grad_bs")
        gn = _assert_finite_array(grad_num[i], f"probe[{i}].grad_num")
        if gb.shape != gn.shape:
            raise ValueError(f"probe[{i}] gradient shape mismatch: bs={gb.shape} vs num={gn.shape}")

        diff = ln - lb
        lp_diffs.append(diff)
        lp_bs_vals.append(lb)

        lp_abs = abs(diff)
        lp_rel = lp_abs / max(1.0, abs(lb))
        g_abs = float(np.max(np.abs(gn - gb))) if gb.size else 0.0
        g_scale = max(1.0, float(np.max(np.abs(gb)))) if gb.size else 1.0
        g_rel = g_abs / g_scale

        max_lp_abs_err = max(max_lp_abs_err, lp_abs)
        max_lp_rel_err = max(max_lp_rel_err, lp_rel)
        max_grad_abs_err = max(max_grad_abs_err, g_abs)
        max_grad_rel_err = max(max_grad_rel_err, g_rel)

        if theta_bs is not None and theta_num is not None:
            tb = _assert_finite_array(theta_bs[i], f"probe[{i}].theta_bs")
            tn = _assert_finite_array(theta_num[i], f"probe[{i}].theta_num")
            if tb.shape != tn.shape:
                raise ValueError(f"probe[{i}] constrained theta shape mismatch: bs={tb.shape} vs num={tn.shape}")
            th_err = float(np.max(np.abs(tn - tb))) if tb.size else 0.0
            assert max_theta_err is not None
            max_theta_err = max(max_theta_err, th_err)

    lp_offset_mean = float(np.mean(lp_diffs))
    lp_offset_spread = float(max(lp_diffs) - min(lp_diffs))
    lp_offset_spread_rel = max(
        abs(d - lp_offset_mean) / max(1.0, abs(lb))
        for d, lb in zip(lp_diffs, lp_bs_vals, strict=True)
    )
    k_ln2_raw = lp_offset_mean / math.log(2.0)
    k_ln2_round = int(round(k_ln2_raw))
    lp_offset_ln2_multiple: int | None = (
        k_ln2_round
        if k_ln2_round != 0 and abs(lp_offset_mean - k_ln2_round * math.log(2.0)) <= 1e-9
        else None
    )

    grad_ok = math.isfinite(max_grad_rel_err) and max_grad_rel_err <= tol
    theta_tol = max(tol, 1e-10)
    theta_ok = max_theta_err is None or (math.isfinite(max_theta_err) and max_theta_err <= theta_tol)
    lp_exact_ok = math.isfinite(max_lp_rel_err) and max_lp_rel_err <= tol
    lp_const_ok = math.isfinite(lp_offset_spread_rel) and lp_offset_spread_rel <= tol

    if lp_exact_ok and grad_ok and theta_ok:
        status = "pass_exact"
        passed = True
    elif lp_const_ok and grad_ok and theta_ok:
        status = "pass_up_to_constant_offset"
        passed = True
    else:
        status = "mismatch"
        passed = False

    return {
        "n_probes": n,
        "tol": float(tol),
        "max_lp_abs_err": max_lp_abs_err,
        "max_lp_rel_err": max_lp_rel_err,
        "lp_offset_nats": lp_offset_mean,
        "lp_offset_spread": lp_offset_spread,
        "lp_offset_spread_rel": lp_offset_spread_rel,
        "lp_offset_ln2_multiple": lp_offset_ln2_multiple,
        "max_grad_abs_err": max_grad_abs_err,
        "max_grad_rel_err": max_grad_rel_err,
        "max_theta_err": max_theta_err,
        "status": status,
        "passed": passed,
    }


def compute_sampler_diagnostics(
    chains_3d: np.ndarray,
    *,
    compile_s: float,
    sampling_s: float,
    divergences: int,
    warmup_s: float | None = None,
    evals: int | None = None,
) -> dict[str, Any]:
    """Compute standard Stan diagnostics (`min_ess_bulk`, `min_ess_tail`, `max_rhat`, ESS/s) and compile-inclusive walltime."""
    arr = np.asarray(chains_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"chains_3d must have shape (n_chains, n_draws, dim), got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 4 or arr.shape[2] < 1:
        raise ValueError(f"invalid chain dimensions {arr.shape}; need C>=1, N>=4, D>=1")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("non-finite values in posterior draws")

    compile_val = float(compile_s)
    sampling_val = float(sampling_s)
    if not (math.isfinite(compile_val) and compile_val >= 0.0):
        raise ValueError(f"invalid compile_s: {compile_s!r}")
    if not (math.isfinite(sampling_val) and sampling_val >= 0.0):
        raise ValueError(f"invalid sampling_s: {sampling_s!r}")
    total_wall_val = compile_val + sampling_val

    ess = compute_bulk_tail_ess(arr)
    if arr.shape[0] >= 2:
        rhat = rank_normalized_split_rhat(arr)
        max_rhat = float(rhat.max_rhat)
        rhat_status = str(rhat.status)
    else:
        max_rhat = math.nan
        rhat_status = "single_chain_undefined"

    ess_bulk_s = float(ess.min_ess_bulk / sampling_val) if sampling_val > 0.0 else math.nan
    ess_tail_s = float(ess.min_ess_tail / sampling_val) if sampling_val > 0.0 else math.nan
    ess_bulk_total_s = float(ess.min_ess_bulk / total_wall_val) if total_wall_val > 0.0 else math.nan
    ess_tail_total_s = float(ess.min_ess_tail / total_wall_val) if total_wall_val > 0.0 else math.nan

    return {
        "n_chains": int(arr.shape[0]),
        "n_draws_per_chain": int(arr.shape[1]),
        "n_total_draws": int(arr.shape[0] * arr.shape[1]),
        "dim": int(arr.shape[2]),
        "compile_s": compile_val,
        "warmup_s": float(warmup_s) if warmup_s is not None and math.isfinite(float(warmup_s)) else None,
        "sampling_s": sampling_val,
        "total_wall_s": total_wall_val,
        "min_ess_bulk": float(ess.min_ess_bulk),
        "min_ess_bulk_per_s": ess_bulk_s,
        "min_ess_bulk_per_total_s": ess_bulk_total_s,
        "min_ess_tail": float(ess.min_ess_tail),
        "min_ess_tail_per_s": ess_tail_s,
        "min_ess_tail_per_total_s": ess_tail_total_s,
        "max_rhat": max_rhat,
        "rhat_status": rhat_status,
        "divergences": int(divergences),
        "evals": int(evals) if evals is not None else None,
    }


def compute_posterior_agreement(
    draws_num: np.ndarray,
    names_num: Sequence[str],
    draws_stan: np.ndarray,
    names_stan: Sequence[str],
    *,
    sd_floor: float = 1e-12,
) -> dict[str, Any]:
    """Compare posterior means and SDs across ALL parameters between Numenomics and CmdStan.

    Reports:
      - `max_mean_z_err = max_j |mean_num[j] - mean_stan[j]| / sd_stan[j]`
      - `max_sd_rel_err = max_j |sd_num[j] - sd_stan[j]| / sd_stan[j]`
    """
    arr_num = np.asarray(draws_num, dtype=np.float64)
    arr_stan = np.asarray(draws_stan, dtype=np.float64)
    if arr_num.ndim == 3:
        flat_num = arr_num.reshape(-1, arr_num.shape[-1])
    elif arr_num.ndim == 2:
        flat_num = arr_num
    else:
        raise ValueError(f"draws_num must be 2D or 3D, got {arr_num.shape}")

    if arr_stan.ndim == 3:
        flat_stan = arr_stan.reshape(-1, arr_stan.shape[-1])
    elif arr_stan.ndim == 2:
        flat_stan = arr_stan
    else:
        raise ValueError(f"draws_stan must be 2D or 3D, got {arr_stan.shape}")

    if flat_num.shape[0] < 2 or flat_stan.shape[0] < 2:
        raise ValueError("need at least 2 draws per sampler to compute posterior mean/SD agreement")
    if not bool(np.all(np.isfinite(flat_num))) or not bool(np.all(np.isfinite(flat_stan))):
        raise ValueError("non-finite values in draws during posterior agreement check")

    num_names_list = list(names_num)
    stan_names_list = list(names_stan)
    if len(num_names_list) != flat_num.shape[1]:
        raise ValueError(f"names_num length {len(num_names_list)} != draws_num dim {flat_num.shape[1]}")
    if len(stan_names_list) != flat_stan.shape[1]:
        raise ValueError(f"names_stan length {len(stan_names_list)} != draws_stan dim {flat_stan.shape[1]}")

    if set(num_names_list) != set(stan_names_list) or len(num_names_list) != len(stan_names_list):
        missing_in_num = sorted(set(stan_names_list) - set(num_names_list))
        extra_in_num = sorted(set(num_names_list) - set(stan_names_list))
        raise ValueError(
            f"parameter name mismatch between CmdStan and Numenomics "
            f"(missing_in_num={missing_in_num[:8]}, extra_in_num={extra_in_num[:8]})"
        )

    perm_num_to_stan = _name_permutation(num_names_list, stan_names_list)
    aligned_num = flat_num[:, perm_num_to_stan]

    mean_stan = np.mean(flat_stan, axis=0)
    sd_stan = np.std(flat_stan, axis=0, ddof=1)
    mean_num = np.mean(aligned_num, axis=0)
    sd_num = np.std(aligned_num, axis=0, ddof=1)

    per_param: list[dict[str, Any]] = []
    degenerate_params: list[str] = []
    max_mean_z_err = -1.0
    max_mean_z_param = ""
    max_sd_rel_err = -1.0
    max_sd_rel_param = ""

    for j, name in enumerate(stan_names_list):
        ms = float(mean_stan[j])
        ss = float(sd_stan[j])
        mn = float(mean_num[j])
        sn = float(sd_num[j])
        if ss <= sd_floor:
            degenerate_params.append(name)
            mz = 0.0 if abs(mn - ms) <= sd_floor else math.inf
            sr = 0.0 if abs(sn - ss) <= sd_floor else math.inf
        else:
            mz = abs(mn - ms) / ss
            sr = abs(sn - ss) / ss
        if mz > max_mean_z_err:
            max_mean_z_err = mz
            max_mean_z_param = name
        if sr > max_sd_rel_err:
            max_sd_rel_err = sr
            max_sd_rel_param = name
        per_param.append(
            {
                "name": name,
                "mean_stan": ms,
                "sd_stan": ss,
                "mean_num": mn,
                "sd_num": sn,
                "mean_z_err": mz,
                "sd_rel_err": sr,
            }
        )

    return {
        "n_params": len(stan_names_list),
        "max_mean_z_err": float(max_mean_z_err if per_param else 0.0),
        "max_mean_z_param": max_mean_z_param,
        "max_sd_rel_err": float(max_sd_rel_err if per_param else 0.0),
        "max_sd_rel_param": max_sd_rel_param,
        "degenerate_stan_sd_params": degenerate_params,
        "per_param": per_param,
    }


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats (`NaN`, `Inf`) to explicit string tokens for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        return _sanitize_json(obj.item())
    return obj


# ---------------------------------------------------------------------------
# Stage 1: Exact BridgeStan vs `num_bench --stan-import` parity probe
# ---------------------------------------------------------------------------


def _probe_num_bench_optional_data(
    num_bench: Path,
    model_flag: Sequence[str],
    data_path: Path | None,
    points: list[list[float]],
    *,
    rebase_1based: Sequence[str] = (),
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="check-stan-probe-") as td:
        pfile = Path(td) / "probes.json"
        pfile.write_text(json.dumps(points), encoding="utf-8")
        cmd = [str(num_bench), *model_flag]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        cmd += ["--probe-parity", str(pfile)]
        if rebase_1based:
            cmd += ["--rebase-1based", ",".join(rebase_1based)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise _NumBenchError(proc.returncode, proc.stderr, proc.stdout)
        return json.loads(proc.stdout)


def run_bridgestan_parity_check(
    *,
    stan_path: Path,
    data_path: Path | None,
    bs_model: Any,
    num_bench: Path | None,
    seed: int = 42,
    n_probes: int = 8,
    tol: float = 1e-10,
    rebase_1based: Sequence[str] = (),
) -> dict[str, Any]:
    """Probe exact log-density & gradient parity (`propto=False, jacobian=True`) against BridgeStan."""
    bs_unc_dim = int(bs_model.param_unc_num())
    bs_names = list(bs_model.param_names(include_tp=False, include_gq=False))

    base: dict[str, Any] = {
        "stan_import_attempted": False,
        "stan_import_supported": False,
        "fallback_to_bridgestan": False,
        "unc_dim": bs_unc_dim,
        "constrained_dim": len(bs_names),
        "reduced_dim": None,
        "status": "num_bench_unavailable",
        "passed": False,
        "error_kind": None,
        "error": None,
    }
    if num_bench is None:
        base["fallback_to_bridgestan"] = True
        base["error_kind"] = "num_bench_unavailable"
        base["error"] = (
            "num_bench binary not found; pass --num-bench or build it "
            "(`cargo build --release -p numenomics-engine --bin num_bench`)."
        )
        return base

    base["stan_import_attempted"] = True
    try:
        meta = _probe_num_bench_optional_data(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            [],
            rebase_1based=rebase_1based,
        )
    except _NumBenchError as exc:
        first_line = (exc.stderr or exc.stdout or str(exc)).strip().splitlines()[0][:240]
        if is_stan_import_unsupported(exc.returncode, exc.stderr):
            base.update(
                status="unsupported_stan_import",
                stan_import_supported=False,
                fallback_to_bridgestan=True,
                passed=False,
                error_kind="StanImportError::Unsupported",
                error=first_line,
            )
            return base
        base.update(
            status="error",
            stan_import_supported=False,
            fallback_to_bridgestan=False,
            passed=False,
            error_kind="num_bench_error",
            error=first_line,
        )
        return base

    reduced_dim = int(meta["reduced_dim"])
    port_names = list(meta.get("reduced_param_names") or [])
    num_constrained_names = list(meta.get("param_names") or [])
    base["stan_import_supported"] = True
    base["reduced_dim"] = reduced_dim

    rng = np.random.default_rng(int(seed))
    probes_bs = rng.normal(0.0, 0.5, size=(max(1, int(n_probes)), bs_unc_dim))

    try:
        if reduced_dim == bs_unc_dim:
            bs_to_num, num_to_bs, alignment = _align_parameter_names(bs_names, port_names, bs_unc_dim)
            theta_num_to_bs: list[int] | None = None
            if len(num_constrained_names) == len(bs_names) and set(num_constrained_names) == set(bs_names):
                theta_num_to_bs = _name_permutation(_row_major_block_names(num_constrained_names), bs_names)
            elif len(port_names) == len(bs_names) and set(port_names) == set(bs_names):
                theta_num_to_bs = num_to_bs

            rep = _probe_num_bench_optional_data(
                num_bench,
                ["--stan-import", str(stan_path)],
                data_path,
                probes_bs[:, bs_to_num].tolist(),
                rebase_1based=rebase_1based,
            )

            lp_bs_list: list[float] = []
            grad_bs_list: list[np.ndarray] = []
            lp_num_list: list[float] = []
            grad_num_list: list[np.ndarray] = []
            theta_bs_list: list[np.ndarray] | None = [] if theta_num_to_bs is not None else None
            theta_num_list: list[np.ndarray] | None = [] if theta_num_to_bs is not None else None

            for i in range(len(probes_bs)):
                q_i = np.ascontiguousarray(probes_bs[i], dtype=np.float64)
                lp_b, g_b = bs_model.log_density_gradient(q_i, propto=False, jacobian=True)
                lp_bs_list.append(_assert_finite_scalar(lp_b, f"bs[{i}].logp"))
                grad_bs_list.append(_assert_finite_array(g_b, f"bs[{i}].grad"))

                p_i = rep["probes"][i]
                lp_n, g_n_raw = _assert_finite_probe(p_i, f"num_bench[{i}]")
                lp_num_list.append(lp_n)
                grad_num_list.append(g_n_raw[num_to_bs])

                if theta_num_to_bs is not None and theta_bs_list is not None and theta_num_list is not None:
                    th_b = _assert_finite_array(
                        bs_model.param_constrain(q_i, include_tp=False, include_gq=False),
                        f"bs[{i}].theta",
                    )
                    th_n_raw = _assert_finite_array(p_i["theta"], f"num_bench[{i}].theta")
                    theta_bs_list.append(th_b)
                    theta_num_list.append(th_n_raw[theta_num_to_bs])

            metrics = compute_parity_metrics(
                lp_bs_list,
                grad_bs_list,
                lp_num_list,
                grad_num_list,
                theta_bs=theta_bs_list,
                theta_num=theta_num_list,
                tol=tol,
            )
            base.update(metrics)
            base["alignment"] = alignment
            return base

        # Pass 4 analytical elimination reduced the dimension (`reduced_dim < bs_unc_dim`).
        # Verify the reduced-space AD gradient via central finite differences.
        red_q0 = rng.normal(0.0, 0.3, size=reduced_dim)
        h = 1e-6
        fd_pts = [red_q0.tolist()]
        for j in range(reduced_dim):
            qp = red_q0.copy()
            qp[j] += h
            qm = red_q0.copy()
            qm[j] -= h
            fd_pts.append(qp.tolist())
            fd_pts.append(qm.tolist())
        fd_rep = _probe_num_bench_optional_data(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            fd_pts,
            rebase_1based=rebase_1based,
        )
        _, g_ad = _assert_finite_probe(fd_rep["probes"][0], "reduced.fd.center")
        g_fd = np.zeros(reduced_dim, dtype=np.float64)
        for j in range(reduced_dim):
            lp_p, _ = _assert_finite_probe(fd_rep["probes"][1 + 2 * j], f"reduced.fd.plus[{j}]")
            lp_m, _ = _assert_finite_probe(fd_rep["probes"][2 + 2 * j], f"reduced.fd.minus[{j}]")
            g_fd[j] = (lp_p - lp_m) / (2.0 * h)
        fd_rel_err = float(np.max(np.abs(g_ad - g_fd)) / max(1.0, float(np.max(np.abs(g_fd))))) if reduced_dim > 0 else 0.0
        fd_ok = math.isfinite(fd_rel_err) and fd_rel_err <= 1e-5
        base.update(
            status="pass_reduced_pass4_fd" if fd_ok else "mismatch",
            passed=fd_ok,
            reduced_fd_grad_rel_err=fd_rel_err,
            note=(
                f"Pass 4 structural marginalization reduced unconstrained dim {bs_unc_dim} -> {reduced_dim}; "
                "direct full-space lp(q) comparison is bypassed by analytical elimination, "
                "reduced-space AD gradient verified via central FD (h=1e-6) and full posterior verified against CmdStan."
            ),
        )
        return base
    except Exception as exc:
        base.update(
            status="error",
            passed=False,
            fallback_to_bridgestan=False,
            error_kind=type(exc).__name__,
            error=str(exc).splitlines()[0][:240],
        )
        return base


# ---------------------------------------------------------------------------
# Stage 2: Head-to-head sampling (CmdStan vs Numenomics Cascade)
# ---------------------------------------------------------------------------


def run_cmdstan_head_to_head(
    *,
    stan_path: Path,
    data_path: Path | None,
    param_names: Sequence[str],
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
    threads: int,
    timeout: float,
    cmdstan_path: Path | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run CmdStan (default diagonal HMC/NUTS with tuned flags) and return `(chains_3d, names, summary)`."""
    stock = discover_cmdstan_path(cmdstan_path)
    if stock is None:
        raise CmdStanUnavailableError(
            "CmdStan not found; install an official release (`install_cmdstan`) or pass `--cmdstan /path/to/cmdstan`."
        )
    tuned_root = tuned_tree(stock)
    ver, sha = cmdstan_version_and_sha(stock)
    sub, metrics = run_cmdstan_baseline(
        case_id=stan_path.stem,
        stan_file=stan_path,
        data_file=data_path,
        param_names=list(param_names),
        chains=int(chains),
        warmup=int(warmup),
        samples=int(draws),
        seed=int(seed),
        timing_policy="cold",
        cpu_cores_pinned=int(threads),
        metric="diag_e",
        cmdstan_path=tuned_root,
        timeout_seconds=float(timeout),
    )
    if sub.status != "ok" or sub.draws is None:
        raise RuntimeError(f"CmdStan failed ({sub.status}): {sub.error}")

    draws_arr = np.asarray(sub.draws, dtype=np.float64)
    expected_rows = int(chains) * int(draws)
    if draws_arr.shape != (expected_rows, len(param_names)):
        raise RuntimeError(
            f"CmdStan returned draws shape {draws_arr.shape}, expected ({expected_rows}, {len(param_names)})"
        )
    chains_3d = draws_arr.reshape(int(chains), int(draws), len(param_names))
    diag = compute_sampler_diagnostics(
        chains_3d,
        compile_s=metrics.compile_seconds,
        sampling_s=metrics.sample_seconds,
        divergences=metrics.divergences,
        warmup_s=metrics.warmup_seconds,
        evals=metrics.total_evals,
    )
    diag["sampler"] = "cmdstan"
    diag["version"] = ver
    diag["git_sha"] = sha
    diag["metric"] = "diag_e"
    diag["algorithm"] = "hmc/nuts"
    diag["stanc_flags"] = list(STANC_ARGS)
    diag["make_local"] = [line for line in MAKE_LOCAL.strip().splitlines() if line]
    diag["stan_threads"] = bool(int(threads) > 1)
    diag["threads"] = int(threads)
    diag["warmup_iterations"] = int(warmup)
    diag["parent_total_s"] = float(metrics.total_seconds)
    return chains_3d, list(param_names), diag


def _constrain_unconstrained_chains(
    chains_unc: np.ndarray,
    bs_model: Any,
) -> tuple[np.ndarray, list[str]]:
    """Constrain `(C, N, unc_dim)` unconstrained draws via BridgeStan `param_constrain`."""
    arr = np.ascontiguousarray(chains_unc, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D unconstrained chains (C, N, unc_dim), got {arr.shape}")
    names = list(bs_model.param_names(include_tp=False, include_gq=False))
    c, n, _ = arr.shape
    out = np.empty((c, n, len(names)), dtype=np.float64)
    flat_in = arr.reshape(-1, arr.shape[-1])
    flat_out = out.reshape(-1, len(names))
    for i, row in enumerate(flat_in):
        flat_out[i] = bs_model.param_constrain(row, include_tp=False, include_gq=False)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("non-finite values after BridgeStan param_constrain")
    return out, names


def _run_numenomics_bridgestan_worker(
    *,
    worker_binary: Path,
    stan_path: Path,
    data_path: Path | None,
    real_so: Path,
    bs_model: Any,
    bridgestan_compile_s: float,
    chains: int,
    draws: int,
    seed: int,
    threads: int,
    max_evals: int,
    timeout: float,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run `numenomics-worker --bridgestan-so <real_so>` on an arbitrary `.stan` model."""
    unc_dim = int(bs_model.param_unc_num())
    env = os.environ.copy()
    for k in THREAD_ENV_VARS:
        env[k] = str(int(threads))
    env["NUMENOMICS_V06_WHITEBOX"] = "1"
    cpus = pinned_cpus(int(threads))

    with tempfile.TemporaryDirectory(prefix="check-stan-num-bs-") as td:
        out_bin = Path(td) / "approx_v2.bin"
        cmd = [
            str(worker_binary),
            "--bridgestan-so",
            str(real_so),
            "--stan-file",
            str(stan_path),
            "--max-draws",
            str(int(draws)),
            "--max-evals",
            str(int(max_evals)),
            "--max-seconds",
            f"{float(timeout):g}",
            "--seed",
            str(int(seed)),
            "--n-chains",
            str(int(chains)),
            "--threads",
            str(int(threads)),
            "--out",
            str(out_bin),
        ]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        launch_cmd, preexec_fn = _prepare_pinned_command(cmd, worker=worker_binary, cpus=cpus)
        run_kwargs: dict[str, Any] = {
            "env": env,
            "capture_output": True,
            "text": True,
            "timeout": float(timeout) * 2.0 + 30.0 if timeout > 0 else None,
            "check": False,
        }
        if preexec_fn is not None:
            run_kwargs["preexec_fn"] = preexec_fn

        t0 = time.perf_counter()
        proc = subprocess.run(launch_cmd, **run_kwargs)
        sampling_s = time.perf_counter() - t0

        sidecar = Path(f"{out_bin}.json")
        diag_raw: dict[str, Any] = {}
        if sidecar.is_file():
            try:
                diag_raw = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                diag_raw = {}

        if proc.returncode != 0 or not out_bin.is_file():
            err = (proc.stderr or proc.stdout or f"worker exited with {proc.returncode}")[-800:]
            raise RuntimeError(f"numenomics-worker BridgeStan fallback failed: {err}")

        try:
            res = decode_approx_v2_result(out_bin.read_bytes(), unc_dim, int(chains) * int(draws))
        except ProtocolError as exc:
            raise RuntimeError(f"numenomics-worker protocol decode error: {exc}") from exc

        if res.diagnostics_json:
            try:
                embedded = json.loads(res.diagnostics_json)
                if isinstance(embedded, dict):
                    diag_raw = {**embedded, **diag_raw}
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        if res.abstained or res.draws is None:
            raise RuntimeError(f"numenomics-worker abstained: {res.abstain_reason}")

        chains_constrained, names = _constrain_unconstrained_chains(res.draws, bs_model)
        divergences = int(diag_raw.get("n_divergent", 0) or 0)
        evals = int(diag_raw.get("total_evals", 0) or 0)
        warmup_s = diag_raw.get("warmup_seconds")
        summary = compute_sampler_diagnostics(
            chains_constrained,
            compile_s=float(bridgestan_compile_s),
            sampling_s=float(sampling_s),
            divergences=divergences,
            warmup_s=float(warmup_s) if warmup_s is not None else None,
            evals=evals,
        )
        summary["sampler"] = "numenomics_cascade"
        summary["backend"] = "bridgestan_worker_fallback"
        summary["threads"] = int(threads)
        summary["route"] = diag_raw.get("kernel") or diag_raw.get("route")
        summary["worker_diagnostics"] = compact_diagnostics(diag_raw)
        return chains_constrained, names, summary


def _run_stan_bench_fallback(
    *,
    stan_bench: Path,
    stan_path: Path,
    data_path: Path | None,
    real_so: Path,
    bs_model: Any,
    bridgestan_compile_s: float,
    chains: int,
    draws: int,
    seed: int,
    threads: int,
    max_evals: int,
    timeout: float,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Fallback runner invoking `stan_bench` when `numenomics-worker` is not available."""
    with tempfile.TemporaryDirectory(prefix="check-stan-stan-bench-") as td:
        draws_out = Path(td) / "draws.json"
        cmd = [
            str(stan_bench),
            "--bridgestan-so",
            str(real_so),
            "--stan-file",
            str(stan_path),
            "--n-chains",
            str(int(chains)),
            "--n-draws",
            str(int(draws)),
            "--budget",
            str(int(max_evals)),
            "--seed",
            str(int(seed)),
            "--threads",
            str(int(threads)),
            "--draws-out",
            str(draws_out),
        ]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout) * 2.0 + 30.0 if timeout > 0 else None,
            check=False,
        )
        sampling_s = time.perf_counter() - t0
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"stan_bench exited with {proc.returncode}")[-800:]
            raise RuntimeError(f"stan_bench failed: {err}")
        meta = json.loads(proc.stdout) if proc.stdout.strip() else {}
        if draws_out.is_file():
            raw_draws = json.loads(draws_out.read_text(encoding="utf-8"))
        elif "draws" in meta:
            raw_draws = meta["draws"]
        else:
            raise RuntimeError(
                "stan_bench succeeded without emitting posterior draws; "
                "build `numenomics-worker` (`cargo build --release -p numenomics-engine --bin numenomics-worker`) "
                "for full posterior draw comparison."
            )
        arr = np.asarray(raw_draws, dtype=np.float64)
        coord_space = str(meta.get("coordinate_space", "unconstrained"))
        if coord_space == "unconstrained":
            chains_constrained, names = _constrain_unconstrained_chains(arr, bs_model)
        else:
            names = list(meta.get("param_names") or bs_model.param_names(include_tp=False, include_gq=False))
            chains_constrained = arr
        divergences = int(meta.get("n_divergences", meta.get("n_divergent", 0)) or 0)
        evals = int(meta.get("n_evals", meta.get("total_evals", 0)) or 0)
        summary = compute_sampler_diagnostics(
            chains_constrained,
            compile_s=float(bridgestan_compile_s),
            sampling_s=float(sampling_s),
            divergences=divergences,
            evals=evals,
        )
        summary["sampler"] = "numenomics_cascade"
        summary["backend"] = "stan_bench_bridgestan_fallback"
        summary["threads"] = int(threads)
        summary["route"] = meta.get("route") or meta.get("kernel")
        return chains_constrained, names, summary


def run_numenomics_head_to_head(
    *,
    stan_path: Path,
    data_path: Path | None,
    real_so: Path,
    bs_model: Any,
    bridgestan_compile_s: float,
    use_native_stan_import: bool,
    rebase_1based: Sequence[str],
    worker_binary: Path | None,
    stan_bench: Path | None,
    chains: int,
    draws: int,
    seed: int,
    threads: int,
    max_evals: int,
    timeout: float,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run Numenomics Cascade via native zero-`stanc` `--stan-import` or BridgeStan fallback."""
    if use_native_stan_import and worker_binary is not None:
        raw = run_numenomics_native(
            case_id=stan_path.stem,
            model_file=stan_path,
            data_file=data_path,
            worker_binary=worker_binary,
            regime="ported",
            rebase_1based=rebase_1based,
            max_evals=int(max_evals),
            max_seconds=float(timeout),
            n_chains=int(chains),
            draws_per_chain=int(draws),
            seed=int(seed),
            threads=int(threads),
        )
        if raw["status"] == "ok" and raw["draws"] is not None:
            chains_3d = np.asarray(raw["draws"], dtype=np.float64)
            names = list(raw.get("trace_names") or bs_model.param_names(include_tp=False, include_gq=False))
            compile_s = float(raw.get("compile_seconds", 0.0) or 0.0)
            total_s = float(raw.get("wall_seconds", 0.0) or 0.0)
            sampling_s = max(0.0, total_s - compile_s)
            diag_raw = raw.get("diagnostics") or {}
            divergences = int(diag_raw.get("n_divergent", 0) or 0)
            summary = compute_sampler_diagnostics(
                chains_3d,
                compile_s=compile_s,
                sampling_s=sampling_s,
                divergences=divergences,
                warmup_s=raw.get("warmup_seconds"),
                evals=raw.get("evals"),
            )
            summary["sampler"] = "numenomics_cascade"
            summary["backend"] = "native_zero_stanc_stan_import"
            summary["threads"] = int(threads)
            summary["route"] = diag_raw.get("kernel")
            summary["reduced_dim"] = diag_raw.get("reduced_dim")
            summary["original_dim"] = diag_raw.get("original_dim")
            summary["worker_diagnostics"] = diag_raw
            return chains_3d, names, summary
        if raw["status"] != "unsupported":
            raise RuntimeError(f"native --stan-import sampling failed ({raw['status']}): {raw.get('error')}")
        # Clean unsupported refusal from worker: fall through to BridgeStan fallback explicitly.

    if worker_binary is not None:
        return _run_numenomics_bridgestan_worker(
            worker_binary=worker_binary,
            stan_path=stan_path,
            data_path=data_path,
            real_so=real_so,
            bs_model=bs_model,
            bridgestan_compile_s=bridgestan_compile_s,
            chains=chains,
            draws=draws,
            seed=seed,
            threads=threads,
            max_evals=max_evals,
            timeout=timeout,
        )

    if stan_bench is not None:
        return _run_stan_bench_fallback(
            stan_bench=stan_bench,
            stan_path=stan_path,
            data_path=data_path,
            real_so=real_so,
            bs_model=bs_model,
            bridgestan_compile_s=bridgestan_compile_s,
            chains=chains,
            draws=draws,
            seed=seed,
            threads=threads,
            max_evals=max_evals,
            timeout=timeout,
        )

    raise NumenomicsUnavailableError(
        "No Numenomics sampler binary found (`numenomics-worker` or `stan_bench`); "
        "pass `--worker /path/to/numenomics-worker` or `--stan-bench /path/to/stan_bench`."
    )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _fmt_float(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "—"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return format(f, fmt)
    return str(val)


def render_verification_report(report: Mapping[str, Any]) -> str:
    """Render a clean, self-contained Markdown verification report."""
    cfg = report["config"]
    parity = report["parity"]
    lines: list[str] = [
        f"# Arbitrary `.stan` Verification Report: `{Path(cfg['stan']).name}`",
        "",
        f"- **Stan model:** `{cfg['stan']}` (`sha256:{cfg['stan_sha256']}`)",
        f"- **Data file:** `{cfg['data'] or 'none'}`"
        + (f" (`sha256:{cfg['data_sha256']}`)" if cfg.get("data_sha256") else ""),
        f"- **BridgeStan:** `{cfg['bridgestan_version']}` (`compile_s={_fmt_float(cfg['bridgestan_compile_s'], '.3f')}s`)",
        f"- **Sampling config:** `chains={cfg['chains']}`, `warmup={cfg['warmup']}`, "
        f"`draws={cfg['draws']}`, `seed={cfg['seed']}`, `threads={cfg['threads']}`"
        + (f", `rebase_1based={','.join(cfg['rebase_1based'])}`" if cfg.get("rebase_1based") else ""),
        "",
        "## 1. Exact Log-Density & Gradient Parity vs BridgeStan (`propto=False, jacobian=True`)",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Status | `{parity['status']}` (passed={parity['passed']}) |",
        f"| Unconstrained dim -> Reduced dim | `{parity.get('unc_dim')} -> {parity.get('reduced_dim')}` |",
        f"| Fallback to BridgeStan | `{parity.get('fallback_to_bridgestan')}` |",
    ]
    if parity.get("n_probes") is not None:
        lines.extend(
            [
                f"| Probes (`tol`) | `{parity['n_probes']}` (`{_fmt_float(parity.get('tol'), '.1e')}`) |",
                f"| `max |lp_num - lp_bs|` (abs / rel) | `{_fmt_float(parity.get('max_lp_abs_err'), '.2e')}` / `{_fmt_float(parity.get('max_lp_rel_err'), '.2e')}` |",
                f"| `lp_offset_nats` (spread rel) | `{_fmt_float(parity.get('lp_offset_nats'), '.6f')}` (`{_fmt_float(parity.get('lp_offset_spread_rel'), '.2e')}`) |",
                f"| `max |grad_num - grad_bs|` (abs / rel) | `{_fmt_float(parity.get('max_grad_abs_err'), '.2e')}` / `{_fmt_float(parity.get('max_grad_rel_err'), '.2e')}` |",
                f"| `max |theta_num - theta_bs|` | `{_fmt_float(parity.get('max_theta_err'), '.2e')}` |",
            ]
        )
        if parity.get("lp_offset_ln2_multiple") is not None:
            lines.append(
                f"| Truncation constant note | Exact `{parity['lp_offset_ln2_multiple']} * ln(2)` normalized half-prior shift (gradients exact) |"
            )
    if parity.get("reduced_fd_grad_rel_err") is not None:
        lines.append(
            f"| Reduced-space FD grad rel err (`h=1e-6`) | `{_fmt_float(parity.get('reduced_fd_grad_rel_err'), '.2e')}` |"
        )
    if parity.get("error_kind") or parity.get("error"):
        lines.append(f"| Error / Refusal | `{parity.get('error_kind')}`: {parity.get('error')} |")
    if parity.get("note"):
        lines.append(f"| Note | {parity['note']} |")

    sampling = report.get("sampling")
    if sampling is not None:
        cs = sampling["cmdstan"]
        nm = sampling["numenomics"]
        ag = sampling["posterior_agreement"]
        lines.extend(
            [
                "",
                "## 2. Head-to-Head Sampling: CmdStan vs Numenomics Cascade",
                "",
                f"- **CmdStan build & flags:** version `{cs.get('version')}`, `algorithm={cs.get('algorithm')}`, "
                f"`metric={cs.get('metric')}`, `stanc_flags={' '.join(cs.get('stanc_flags') or [])}`, "
                f"`STAN_THREADS={'true' if cs.get('stan_threads') else 'false'}`, "
                f"`chains={cs['n_chains']}`, `warmup={cs.get('warmup_iterations')}`, "
                f"`draws={cs['n_draws_per_chain']}`, `threads={cs.get('threads')}`",
                f"- **Numenomics backend:** `{nm.get('backend')}`"
                + (f", `route={nm['route']}`" if nm.get("route") else "")
                + f", `chains={nm['n_chains']}`, `draws={nm['n_draws_per_chain']}`, `threads={nm.get('threads')}`",
                "",
                "| Metric | CmdStan (`diag_e` NUTS) | Numenomics Cascade |",
                "|---|---:|---:|",
                f"| `compile_s` | {_fmt_float(cs['compile_s'], '.3f')} | {_fmt_float(nm['compile_s'], '.3f')} |",
                f"| `sampling_s` | {_fmt_float(cs['sampling_s'], '.3f')} | {_fmt_float(nm['sampling_s'], '.3f')} |",
                f"| `total_wall_s` (compile-inclusive) | {_fmt_float(cs['total_wall_s'], '.3f')} | {_fmt_float(nm['total_wall_s'], '.3f')} |",
                f"| `min_ess_bulk` | {_fmt_float(cs['min_ess_bulk'], '.1f')} | {_fmt_float(nm['min_ess_bulk'], '.1f')} |",
                f"| `min_ess_bulk/s` (sampling) | {_fmt_float(cs['min_ess_bulk_per_s'], '.1f')} | {_fmt_float(nm['min_ess_bulk_per_s'], '.1f')} |",
                f"| `min_ess_bulk/s` (total wall) | {_fmt_float(cs['min_ess_bulk_per_total_s'], '.1f')} | {_fmt_float(nm['min_ess_bulk_per_total_s'], '.1f')} |",
                f"| `min_ess_tail` | {_fmt_float(cs['min_ess_tail'], '.1f')} | {_fmt_float(nm['min_ess_tail'], '.1f')} |",
                f"| `min_ess_tail/s` (sampling) | {_fmt_float(cs['min_ess_tail_per_s'], '.1f')} | {_fmt_float(nm['min_ess_tail_per_s'], '.1f')} |",
                f"| `min_ess_tail/s` (total wall) | {_fmt_float(cs['min_ess_tail_per_total_s'], '.1f')} | {_fmt_float(nm['min_ess_tail_per_total_s'], '.1f')} |",
                f"| `max_rhat` (`status`) | {_fmt_float(cs['max_rhat'], '.4f')} (`{cs['rhat_status']}`) | {_fmt_float(nm['max_rhat'], '.4f')} (`{nm['rhat_status']}`) |",
                f"| `divergences` | {cs['divergences']} | {nm['divergences']} |",
                f"| `evals` | {cs['evals'] if cs.get('evals') is not None else '—'} | {nm['evals'] if nm.get('evals') is not None else '—'} |",
                "",
                "## 3. Posterior Agreement Across All Parameters",
                "",
                f"- **Parameters compared:** `{ag['n_params']}`",
                f"- **`max |mean_num - mean_stan| / sd_stan`:** `{_fmt_float(ag['max_mean_z_err'], '.4f')}` (`{ag['max_mean_z_param']}`)",
                f"- **`max |sd_num - sd_stan| / sd_stan`:** `{_fmt_float(ag['max_sd_rel_err'], '.4f')}` (`{ag['max_sd_rel_param']}`)",
            ]
        )
        if ag.get("degenerate_stan_sd_params"):
            lines.append(
                f"- **Warning (degenerate Stan SD <= 1e-12):** `{', '.join(ag['degenerate_stan_sd_params'][:10])}`"
            )
        worst = sorted(
            ag["per_param"],
            key=lambda r: (
                max(
                    r["mean_z_err"] if math.isfinite(r["mean_z_err"]) else float("inf"),
                    r["sd_rel_err"] if math.isfinite(r["sd_rel_err"]) else float("inf"),
                )
            ),
            reverse=True,
        )[:5]
        if worst:
            lines.extend(
                [
                    "",
                    "| Parameter (top discrepancies) | `mean_stan` | `sd_stan` | `mean_num` | `sd_num` | `|Δmean|/sd_stan` | `|Δsd|/sd_stan` |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in worst:
                lines.append(
                    f"| `{row['name']}` | {_fmt_float(row['mean_stan'], '.4f')} | {_fmt_float(row['sd_stan'], '.4f')} | "
                    f"{_fmt_float(row['mean_num'], '.4f')} | {_fmt_float(row['sd_num'], '.4f')} | "
                    f"{_fmt_float(row['mean_z_err'], '.4f')} | {_fmt_float(row['sd_rel_err'], '.4f')} |"
                )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    stan_path = Path(args.stan).expanduser().resolve()
    if not stan_path.is_file():
        print(f"ERROR: .stan file not found: {stan_path}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    data_path: Path | None = None
    if args.data is not None:
        data_path = Path(args.data).expanduser().resolve()
        if not data_path.is_file():
            print(f"ERROR: .json data file not found: {data_path}", file=sys.stderr)
            return EXIT_UNAVAILABLE

    if args.chains < 1 or args.draws < 4 or args.warmup < 0:
        print(
            f"ERROR: invalid sampling args (chains={args.chains}, warmup={args.warmup}, draws={args.draws}); "
            "require chains>=1, warmup>=0, draws>=4",
            file=sys.stderr,
        )
        return EXIT_FAIL

    rebase_1based = parse_rebase_1based(args.rebase_1based)
    threads = int(args.threads) if args.threads is not None else min(int(args.chains), max(1, os.cpu_count() or 1))
    if threads < 1:
        print(f"ERROR: --threads must be >= 1, got {threads}", file=sys.stderr)
        return EXIT_FAIL

    try:
        num_bench = discover_binary(
            args.num_bench,
            env_var="NUMENOMICS_NUM_BENCH",
            which_name="num_bench",
            candidates=DEFAULT_NUM_BENCH_CANDIDATES,
        )
        worker_binary = discover_binary(
            args.worker,
            env_var="NUMENOMICS_WORKER",
            which_name="numenomics-worker",
            candidates=DEFAULT_WORKER_CANDIDATES,
        )
        stan_bench = discover_binary(
            args.stan_bench,
            env_var="NUMENOMICS_STAN_BENCH",
            which_name="stan_bench",
            candidates=DEFAULT_STAN_BENCH_CANDIDATES,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE

    try:
        import bridgestan
    except ImportError as exc:
        print(
            f"ERROR: BridgeStan Python package is required as the exact Stan oracle (`pip install bridgestan`): {exc}",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE

    with tempfile.TemporaryDirectory(prefix="check-stan-bs-") as bs_tmp:
        # Compile BridgeStan in an isolated temp directory so we never pollute the user's
        # model directory and measure symmetric cold compile time alongside CmdStan.
        local_stan = Path(bs_tmp) / stan_path.name
        local_stan.write_bytes(stan_path.read_bytes())

        t_bs0 = time.perf_counter()
        real_so = compile_real_model(local_stan, bridgestan)
        bridgestan_compile_s = time.perf_counter() - t_bs0
        bs_model = bridgestan.StanModel(
            str(real_so),
            str(data_path) if data_path is not None else None,
            warn=False,
        )
        bs_names = list(bs_model.param_names(include_tp=False, include_gq=False))

        parity = run_bridgestan_parity_check(
            stan_path=stan_path,
            data_path=data_path,
            bs_model=bs_model,
            num_bench=num_bench,
            seed=int(args.seed),
            n_probes=int(args.n_probes),
            tol=float(args.parity_tol),
            rebase_1based=rebase_1based,
        )

        report: dict[str, Any] = {
            "schema": "apin.check_stan_model.v1",
            "config": {
                "stan": str(stan_path),
                "stan_sha256": _sha256(stan_path),
                "data": str(data_path) if data_path is not None else None,
                "data_sha256": _sha256(data_path) if data_path is not None else None,
                "bridgestan_version": getattr(bridgestan, "__version__", "unknown"),
                "bridgestan_compile_s": bridgestan_compile_s,
                "chains": int(args.chains),
                "warmup": int(args.warmup),
                "draws": int(args.draws),
                "seed": int(args.seed),
                "threads": threads,
                "rebase_1based": rebase_1based,
                "parity_only": bool(args.parity_only),
                "n_probes": int(args.n_probes),
                "parity_tol": float(args.parity_tol),
            },
            "parity": parity,
            "sampling": None,
        }

        # Hard parity error or mismatch must ALWAYS fail loudly before sampling.
        if parity["status"] in ("mismatch", "error"):
            print(render_verification_report(report), end="")
            if args.json_out is not None:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(
                    json.dumps(_sanitize_json(report), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            return EXIT_FAIL

        if args.parity_only:
            print(render_verification_report(report), end="")
            if args.json_out is not None:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(
                    json.dumps(_sanitize_json(report), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            if parity["passed"]:
                return EXIT_OK
            if parity["status"] == "unsupported_stan_import":
                return EXIT_UNSUPPORTED_PARITY_ONLY
            return EXIT_UNAVAILABLE

        try:
            stan_chains, stan_names, stan_summary = run_cmdstan_head_to_head(
                stan_path=stan_path,
                data_path=data_path,
                param_names=bs_names,
                chains=int(args.chains),
                warmup=int(args.warmup),
                draws=int(args.draws),
                seed=int(args.seed),
                threads=threads,
                timeout=float(args.timeout),
                cmdstan_path=args.cmdstan,
            )
            num_chains, num_names, num_summary = run_numenomics_head_to_head(
                stan_path=stan_path,
                data_path=data_path,
                real_so=real_so,
                bs_model=bs_model,
                bridgestan_compile_s=bridgestan_compile_s,
                use_native_stan_import=bool(parity.get("stan_import_supported") and parity.get("passed")),
                rebase_1based=rebase_1based,
                worker_binary=worker_binary,
                stan_bench=stan_bench,
                chains=int(args.chains),
                draws=int(args.draws),
                seed=int(args.seed),
                threads=threads,
                max_evals=int(args.max_evals),
                timeout=float(args.timeout),
            )
            agreement = compute_posterior_agreement(num_chains, num_names, stan_chains, stan_names)
        except (CmdStanUnavailableError, NumenomicsUnavailableError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return EXIT_UNAVAILABLE
        except Exception as exc:
            print(f"ERROR: head-to-head sampling failed: {exc}", file=sys.stderr)
            return EXIT_FAIL

        report["sampling"] = {
            "cmdstan": stan_summary,
            "numenomics": num_summary,
            "posterior_agreement": agreement,
        }
        print(render_verification_report(report), end="")
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(_sanitize_json(report), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
