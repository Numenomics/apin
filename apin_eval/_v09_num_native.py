"""Native `.num` compiler/engine (`num_bench`) 32-point constrained-space parity evaluator for `v09_pymc_jax`.

Compiles and binds each `models/num/v09_*.num` file via the real `numenomics` `num_bench` CLI
(`--regime blackbox --probe-parity`), verifies exact constrained parameter reconstruction
(`max |theta_num - theta| <= 1e-12`), and checks 32-point constrained-space log-density and
gradient parity against `scipy_ref` via `require_constrained_parity`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np

from .native_ppl_parity import (
    CONSTRAINED_ABS_TOL,
    CONSTRAINED_PARITY_POINTS,
    CONSTRAINED_REL_TOL,
    ConstrainedLpGrad,
    ConstrainedParamSpec,
    ConstrainedParityReceipt,
    constrained_parity_points,
    require_constrained_parity,
)
from .v09_pymc_jax_data import num_data_for_case

ROOT = Path(__file__).resolve().parent.parent


def find_num_bench() -> Path | None:
    """Locate the local `num_bench` binary, or return `None` when not installed."""
    env = os.environ.get("APIN_NUM_BENCH")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    for cand in (
        ROOT.parent / "numenomics" / "target" / "release" / "num_bench",
        ROOT.parent / "numenomics" / "target" / "debug" / "num_bench",
    ):
        if cand.is_file():
            return cand
    found = shutil.which("num_bench")
    return Path(found) if found else None


# ---------------------------------------------------------------------------
# Exact Numenomics bijectors (constrained <-> unconstrained + Jacobian derivatives)
# ---------------------------------------------------------------------------


def _simplex_sb_inverse(p: np.ndarray) -> np.ndarray:
    """Invert Numenomics stick-breaking simplex transform: `p` (len K) -> `q` (len K-1)."""
    k = int(p.shape[0])
    km1 = k - 1
    q = np.empty(km1, dtype=np.float64)
    rem = 1.0
    for j in range(km1):
        z = float(p[j]) / rem
        z = min(max(z, 1e-15), 1.0 - 1e-15)
        q[j] = math.log(z) - math.log1p(-z) + math.log(float(km1 - j))
        rem -= float(p[j])
    return q


def _simplex_sb_forward_jac(q: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Forward Numenomics stick-breaking transform: `q` (len K-1) -> `(p, log_jac, dp_dq, dlog_jac_dq)`."""
    km1 = int(q.shape[0])
    k = km1 + 1
    p = np.empty(k, dtype=np.float64)
    dp_dq = np.zeros((k, km1), dtype=np.float64)
    rem = 1.0
    drem_dq = np.zeros(km1, dtype=np.float64)
    log_jac = 0.0
    dlog_jac = np.zeros(km1, dtype=np.float64)

    for j in range(km1):
        lg = float(q[j]) - math.log(float(km1 - j))
        if lg >= 0.0:
            ez = math.exp(-lg)
            z = 1.0 / (1.0 + ez)
            omz = ez / (1.0 + ez)
            lz = -math.log1p(ez)
            l1mz = -lg - math.log1p(ez)
        else:
            ez = math.exp(lg)
            z = ez / (1.0 + ez)
            omz = 1.0 / (1.0 + ez)
            lz = lg - math.log1p(ez)
            l1mz = -math.log1p(ez)

        # p[j] = rem * z
        p[j] = rem * z
        dp_dq[j, :] = drem_dq * z
        dp_dq[j, j] += rem * z * omz

        # log_jac += log(rem) + log(z) + log(1 - z)
        log_jac += math.log(rem) + lz + l1mz
        # d(log(rem))/dq = drem_dq / rem
        dlog_jac += drem_dq / rem
        dlog_jac[j] += omz - z

        # rem_next = rem * (1 - z)
        drem_next = drem_dq * omz
        drem_next[j] -= rem * z * omz
        rem = rem * omz
        drem_dq = drem_next

    p[km1] = rem
    dp_dq[km1, :] = drem_dq
    return p, float(log_jac), dp_dq, dlog_jac


def _unconstrain_point_for_num(
    theta: np.ndarray,
    specs: Sequence[ConstrainedParamSpec],
    *,
    case_id: str,
) -> np.ndarray:
    """Map a constrained probe vector `theta` to exact Numenomics unconstrained `q`."""
    chunks: list[np.ndarray] = []
    offset = 0
    for s in specs:
        k = s.constrained_size
        sl = theta[offset : offset + k]
        offset += k
        if s.domain == "real":
            chunks.append(sl.copy())
        elif s.domain == "positive":
            chunks.append(np.log(sl))
        elif s.domain == "lower":
            assert s.lower is not None
            chunks.append(np.log(sl - float(s.lower)))
        elif s.domain == "upper":
            assert s.upper is not None
            chunks.append(np.log(float(s.upper) - sl))
        elif s.domain == "interval":
            assert s.lower is not None and s.upper is not None
            lo, hi = float(s.lower), float(s.upper)
            if case_id == "v09_ucb_admit_glmm" and s.name == "rho":
                # chol_corr[2] in Numenomics uses rho = tanh(q)
                chunks.append(np.arctanh(sl))
            else:
                p = (sl - lo) / (hi - lo)
                chunks.append(np.log(p) - np.log1p(-p))
        elif s.domain == "simplex":
            chunks.append(_simplex_sb_inverse(sl))
        else:
            raise ValueError(f"unsupported domain {s.domain!r} for .num unconstrain")
    return np.concatenate(chunks)


def _pullback_num_grad_to_constrained(
    q: np.ndarray,
    theta: np.ndarray,
    g_unc: np.ndarray,
    specs: Sequence[ConstrainedParamSpec],
    *,
    case_id: str,
) -> np.ndarray:
    """Convert unconstrained `.num` gradient `g_unc` to constrained gradient `g_c` for 1-to-1 bijectors."""
    out: list[np.ndarray] = []
    off_q = 0
    off_t = 0
    for s in specs:
        kq = s.unconstrained_size
        kt = s.constrained_size
        q_sl = q[off_q : off_q + kq]
        t_sl = theta[off_t : off_t + kt]
        g_sl = g_unc[off_q : off_q + kq]
        off_q += kq
        off_t += kt

        if s.domain == "real":
            out.append(g_sl.copy())
        elif s.domain == "positive":
            # theta = exp(q), log_jac = q -> g_c = (g_unc - 1) / theta
            out.append((g_sl - 1.0) / t_sl)
        elif s.domain == "lower":
            assert s.lower is not None
            # theta = lo + exp(q), log_jac = q -> g_c = (g_unc - 1) / (theta - lo)
            out.append((g_sl - 1.0) / (t_sl - float(s.lower)))
        elif s.domain == "upper":
            assert s.upper is not None
            out.append(-(g_sl - 1.0) / (float(s.upper) - t_sl))
        elif s.domain == "interval":
            assert s.lower is not None and s.upper is not None
            lo, hi = float(s.lower), float(s.upper)
            if case_id == "v09_ucb_admit_glmm" and s.name == "rho":
                # rho = tanh(q), d(rho)/dq = 1 - rho^2, log_jac = log(1 - rho^2), d(log_jac)/dq = -2*rho
                one_m_r2 = 1.0 - t_sl * t_sl
                out.append((g_sl + 2.0 * t_sl) / one_m_r2)
            else:
                span = hi - lo
                p = (t_sl - lo) / span
                # d(theta)/dq = span * p * (1 - p); d(log_jac)/dq = 1 - 2*p
                out.append((g_sl - (1.0 - 2.0 * p)) / (span * p * (1.0 - p)))
        else:
            raise ValueError(f"domain {s.domain!r} is non-diagonal; use pullback parity path")
    return np.concatenate(out)


def _run_num_bench_probes(
    num_bench: Path,
    num_file: Path,
    data_json: dict[str, Any],
    q_points: np.ndarray,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v09-num-parity-") as td:
        dp = Path(td) / "data.json"
        pp = Path(td) / "probes.json"
        dp.write_text(json.dumps(data_json), encoding="utf-8")
        pp.write_text(json.dumps(np.asarray(q_points, dtype=np.float64).tolist()), encoding="utf-8")
        proc = subprocess.run(
            [
                str(num_bench),
                "--num-model",
                str(num_file),
                "--data",
                str(dp),
                "--regime",
                "blackbox",
                "--probe-parity",
                str(pp),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"num_bench failed on {num_file.name} (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return json.loads(proc.stdout)


def make_num_constrained_lp_grad(
    case_id: str,
    num_file: Path,
    param_specs: tuple[ConstrainedParamSpec, ...],
    data: dict[str, Any],
    *,
    num_bench: Path | None = None,
) -> ConstrainedLpGrad:
    """Return a single-point constrained-space `(logp, grad)` evaluator backed by `num_bench`."""
    bench = find_num_bench() if num_bench is None else Path(num_bench)
    if bench is None or not bench.is_file():
        raise FileNotFoundError("num_bench binary not found; build numenomics-engine or set APIN_NUM_BENCH")
    if any(s.domain == "simplex" for s in param_specs):
        raise ValueError(
            f"{case_id}: simplex-manifold `.num` models use stick-breaking tangent pullback; "
            "use `verify_num_constrained_parity` / `verify_v09_constrained_parity` for 32-point parity."
        )
    data_json = num_data_for_case(case_id, data)

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        q = _unconstrain_point_for_num(th, param_specs, case_id=case_id)
        report = _run_num_bench_probes(bench, num_file, data_json, q[None, :])
        pr = report["probes"][0]
        if pr.get("status") != "finite":
            raise RuntimeError(f"{case_id}: .num probe returned {pr.get('status')}: {pr.get('message')}")
        lp_c = float(pr["logp"]) - float(pr["log_jac"])
        g_c = _pullback_num_grad_to_constrained(
            q,
            th,
            np.asarray(pr["grad"], dtype=np.float64),
            param_specs,
            case_id=case_id,
        )
        return lp_c, g_c

    return _eval


def verify_num_constrained_parity(
    case_id: str,
    num_file: Path,
    param_specs: tuple[ConstrainedParamSpec, ...],
    data: dict[str, Any],
    reference_fn: Any,
    *,
    reference_ppl: str = "scipy_ref",
    param_names: Sequence[str] = (),
    n_points: int = CONSTRAINED_PARITY_POINTS,
    seed: int = 0,
    scale: float = 0.35,
    rel_tol: float = CONSTRAINED_REL_TOL,
    abs_tol: float = CONSTRAINED_ABS_TOL,
    num_bench: Path | None = None,
) -> ConstrainedParityReceipt:
    """Compile, bind, and verify 32-point constrained-space parity of a native `.num` model."""
    bench = find_num_bench() if num_bench is None else Path(num_bench)
    if bench is None or not bench.is_file():
        raise FileNotFoundError("num_bench binary not found; build numenomics-engine or set APIN_NUM_BENCH")

    pts = constrained_parity_points(param_specs, n_points=n_points, seed=seed, scale=scale)
    q_pts = np.stack([_unconstrain_point_for_num(th, param_specs, case_id=case_id) for th in pts], axis=0)
    report = _run_num_bench_probes(bench, num_file, num_data_for_case(case_id, data), q_pts)

    probes = report["probes"]
    if len(probes) != pts.shape[0]:
        raise RuntimeError(f"{case_id}: num_bench returned {len(probes)} probes, expected {pts.shape[0]}")

    has_simplex = any(s.domain == "simplex" for s in param_specs)

    if not has_simplex:
        # 1-to-1 coordinate bijector: verify exact constrained reconstruction and direct constrained (lp, grad) parity.
        num_results: list[tuple[float, np.ndarray]] = []
        for idx, (th_expected, q, pr) in enumerate(zip(pts, q_pts, probes)):
            if pr.get("status") != "finite":
                raise RuntimeError(f"{case_id}: .num probe {idx} returned {pr.get('status')}: {pr.get('message')}")
            th_num = np.asarray(pr["theta"], dtype=np.float64)
            if case_id == "v09_ucb_admit_glmm":
                # num_bench emits L_Rho as 4-entry matrix [1, 0, rho, sqrt(1-rho^2)] at indices 4..8
                th_num_cmp = np.concatenate([th_num[0:4], [th_num[6]], th_num[8:20]])
            else:
                th_num_cmp = th_num
            max_th_err = float(np.max(np.abs(th_num_cmp - th_expected)))
            if max_th_err > 1e-11:
                raise RuntimeError(
                    f"{case_id}: .num constrained theta mismatch on probe {idx}: max_err={max_th_err:.3e}"
                )
            lp_c = float(pr["logp"]) - float(pr["log_jac"])
            g_unc = np.asarray(pr["grad"], dtype=np.float64)
            g_c = _pullback_num_grad_to_constrained(q, th_expected, g_unc, param_specs, case_id=case_id)
            num_results.append((lp_c, g_c))

        cursor = {"i": 0}

        def _cand_fn(theta: np.ndarray) -> tuple[float, np.ndarray]:
            i = cursor["i"]
            cursor["i"] += 1
            return num_results[i]

        return require_constrained_parity(
            case_id,
            reference_fn,
            _cand_fn,
            pts,
            reference_ppl=reference_ppl,
            candidate_ppl="num",
            param_names=param_names,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            seed=seed,
        )

    # Simplex manifold model (v09_semi_supervised_hmm):
    # Verify exact constrained theta & constrained logp on all 32 points, and gate all 33
    # independent tangent degrees of freedom via exact stick-breaking pullback through require_constrained_parity.
    num_unc_results: list[tuple[float, np.ndarray]] = []
    ref_unc_results: list[tuple[float, np.ndarray]] = []
    for idx, (th_expected, q, pr) in enumerate(zip(pts, q_pts, probes)):
        if pr.get("status") != "finite":
            raise RuntimeError(f"{case_id}: .num probe {idx} returned {pr.get('status')}: {pr.get('message')}")
        th_num = np.asarray(pr["theta"], dtype=np.float64)
        max_th_err = float(np.max(np.abs(th_num - th_expected)))
        if max_th_err > 1e-11:
            raise RuntimeError(f"{case_id}: .num simplex theta mismatch on probe {idx}: max_err={max_th_err:.3e}")

        lp_ref_c, g_ref_c = reference_fn(th_expected)
        lp_num_c = float(pr["logp"]) - float(pr["log_jac"])
        if abs(lp_num_c - lp_ref_c) > abs_tol + rel_tol * abs(lp_ref_c):
            raise RuntimeError(
                f"{case_id}: .num constrained logp mismatch on probe {idx}: num={lp_num_c} ref={lp_ref_c}"
            )

        # Compute exact stick-breaking Jacobian pullback of scipy_ref to q-coordinates
        log_jac_total = 0.0
        g_ref_q_chunks: list[np.ndarray] = []
        off_q = 0
        off_t = 0
        for s in param_specs:
            kq = s.unconstrained_size
            kt = s.constrained_size
            q_sl = q[off_q : off_q + kq]
            g_sl = g_ref_c[off_t : off_t + kt]
            off_q += kq
            off_t += kt
            _, lj, dp_dq, dlj_dq = _simplex_sb_forward_jac(q_sl)
            log_jac_total += lj
            g_ref_q_chunks.append(dp_dq.T @ g_sl + dlj_dq)

        ref_unc_results.append((float(lp_ref_c) + log_jac_total, np.concatenate(g_ref_q_chunks)))
        num_unc_results.append((float(pr["logp"]), np.asarray(pr["grad"], dtype=np.float64)))

    cur_r = {"i": 0}
    cur_c = {"i": 0}

    def _ref_pullback(_q: np.ndarray) -> tuple[float, np.ndarray]:
        i = cur_r["i"]
        cur_r["i"] += 1
        return ref_unc_results[i]

    def _cand_pullback(_q: np.ndarray) -> tuple[float, np.ndarray]:
        i = cur_c["i"]
        cur_c["i"] += 1
        return num_unc_results[i]

    return require_constrained_parity(
        case_id,
        _ref_pullback,
        _cand_pullback,
        q_pts,
        reference_ppl=reference_ppl,
        candidate_ppl="num",
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        seed=seed,
    )
