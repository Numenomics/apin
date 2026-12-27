#!/usr/bin/env python3
"""One-time differential parity verification between native `.num` (and zero-`stanc`
`--stan-import`) models and BridgeStan (`propto=False, jacobian=True`).

Verifies every model in the self-hosted native Cascade eval corpus:
  - 8 `posteriordb` shipped-reference models
  - 6 `frontier` `dev` models
  - Plus an audit of zero-`stanc` `--stan-import` coverage across all `.stan` models in `apin/models/`

Writes verified cryptographic/numerical parity receipts to `apin/models/num/parity_receipts.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

APIN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APIN_ROOT.parent
NUM_DIR = APIN_ROOT / "models" / "num"
DEFAULT_NUM_BENCH = WORKSPACE_ROOT / "numenomics" / "target" / "release" / "num_bench"

# Exact `C_trunc` half-prior shift (`+ln(2)` per positive scalar element whose Stan
# symmetric prior `normal(0, s)` / `cauchy(0, s)` was written as normalized `half_*`).
PDB_SPECS: list[dict[str, Any]] = [
    {
        "case_id": "pdb_eight_schools_centered",
        "model": "eight_schools_centered",
        "stan": APIN_ROOT / "models" / "eight_schools_centered.stan",
        "num": NUM_DIR / "eight_schools_centered.num",
        "data": APIN_ROOT / "models" / "data" / "eight_schools.json",
        "c_trunc_count": 1,  # tau ~ half_cauchy(5)
        "expected_reduced_dim": 2,
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_eight_schools_noncentered",
        "model": "eight_schools_noncentered",
        "stan": APIN_ROOT / "models" / "eight_schools_noncentered.stan",
        "num": NUM_DIR / "eight_schools_noncentered.num",
        "data": APIN_ROOT / "models" / "data" / "eight_schools.json",
        "c_trunc_count": 1,  # tau ~ half_cauchy(5)
        "expected_reduced_dim": 2,
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_blr",
        "model": "blr",
        "stan": APIN_ROOT / "models" / "blr.stan",
        "num": NUM_DIR / "blr.num",
        "data": APIN_ROOT / "models" / "data" / "sblrc.json",
        "c_trunc_count": 1,  # sigma ~ half_normal(10)
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_gp_regr",
        "model": "gp_regr",
        "stan": APIN_ROOT / "models" / "gp_regr.stan",
        "num": NUM_DIR / "gp_regr.num",
        "data": APIN_ROOT / "models" / "data" / "gp_pois_regr.json",
        "c_trunc_count": 2,  # alpha ~ half_normal(2), sigma ~ half_normal(1)
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_garch11",
        "model": "garch11",
        "stan": APIN_ROOT / "models" / "garch11.stan",
        "num": NUM_DIR / "garch11.num",
        "data": APIN_ROOT / "models" / "data" / "garch.json",
        "c_trunc_count": 0,  # improper flat priors
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_low_dim_gauss_mix",
        "model": "low_dim_gauss_mix",
        "stan": APIN_ROOT / "models" / "low_dim_gauss_mix.stan",
        "num": NUM_DIR / "low_dim_gauss_mix.num",
        "data": APIN_ROOT / "models" / "data" / "low_dim_gauss_mix.json",
        "c_trunc_count": 2,  # sigma[2] ~ half_normal(2)
        "ordered_slice": (0, 2),  # centered OrderedSoftplus (#260) vs Stan OrderedExp
        "check_native_fd": True,
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_arma11",
        "model": "arma11",
        "stan": APIN_ROOT / "models" / "arma11.stan",
        "num": NUM_DIR / "arma11.num",
        "data": APIN_ROOT / "models" / "data" / "arma.json",
        "c_trunc_count": 1,  # sigma ~ half_cauchy(2.5)
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_lotka_volterra",
        "model": "lotka_volterra",
        "stan": APIN_ROOT / "models" / "lotka_volterra.stan",
        "num": NUM_DIR / "lotka_volterra.num",
        "data": APIN_ROOT / "models" / "data" / "hudson_lynx_hare.json",
        "c_trunc_count": 0,  # normal_lpdf in potential matches Stan untruncated normal
        # Stan uses RK45 (rtol=1e-5, atol=1e-3, max_steps=500); native uses (1e-10, 1e-12, 100000).
        # We verify both ODE solver agreement vs Stan AND internal FD gradient parity < 1e-7.
        "tol": 5e-3,
        "check_native_fd": True,
    },
]

FRONTIER_SPECS: list[dict[str, Any]] = [
    {
        "case_id": name,
        "model": name,
        "stan": APIN_ROOT / "models" / "frontier" / name / "model.stan",
        "num": NUM_DIR / f"{name}.num",
        "data": APIN_ROOT / "models" / "frontier" / name / "data.json",
        "c_trunc_count": 0,
        "tol": 1e-10,
    }
    for name in (
        "exact_bimodal_2d",
        "exact_multimodal_4d",
        "exact_student_t_4d",
        "exact_funnel_10d",
        "ill_cond_gaussian_100d",
        "student_t_mix_10d",
    )
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class _NumBenchError(RuntimeError):
    def __init__(self, returncode: int, stderr: str, stdout: str) -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout
        super().__init__(f"num_bench failed ({returncode}): {stderr or stdout}")


def _probe_num_bench(
    num_bench: Path,
    model_flag: list[str],
    data_path: Path,
    points: list[list[float]],
    *,
    rebase_1based: list[str] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="parity-probe-") as td:
        pfile = Path(td) / "probes.json"
        pfile.write_text(json.dumps(points), encoding="utf-8")
        cmd = [
            str(num_bench),
            *model_flag,
            "--data",
            str(data_path),
            "--probe-parity",
            str(pfile),
        ]
        if rebase_1based:
            cmd += ["--rebase-1based", ",".join(rebase_1based)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise _NumBenchError(proc.returncode, proc.stderr, proc.stdout)
        return json.loads(proc.stdout)


def _name_permutation(src_names: list[str], dst_names: list[str]) -> list[int]:
    """Return `perm` such that `dst[i] == src[perm[i]]`."""
    idx = {n: i for i, n in enumerate(src_names)}
    if len(src_names) != len(dst_names):
        raise ValueError(f"dimension mismatch: src={src_names} vs dst={dst_names}")
    return [idx[n] for n in dst_names]


def _row_major_block_names(col_major_names: list[str]) -> list[str]:
    """Reorder multi-indexed parameter blocks (`base.i.j`) from Stan column-major to `num_bench` row-major."""
    out: list[str] = []
    i = 0
    n = len(col_major_names)
    while i < n:
        base = col_major_names[i].split(".", 1)[0]
        j = i + 1
        while j < n and col_major_names[j].split(".", 1)[0] == base:
            j += 1
        block = col_major_names[i:j]
        if len(block) > 1 and all("." in name for name in block):
            block = sorted(block, key=lambda name: tuple(int(part) for part in name.split(".")[1:]))
        out.extend(block)
        i = j
    return out


def _make_probes(case_id: str, dim: int, n_probes: int = 16) -> np.ndarray:
    digest = int(hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:12], 16)
    rng = np.random.default_rng(20261227 + (digest % 1_000_000_000))
    if case_id == "pdb_lotka_volterra":
        # Keep parameters in well-behaved positive Lotka-Volterra regime so Stan's 500-step
        # RK45 (rtol=1e-5) doesn't exceed max_num_steps on extreme random probes.
        base = np.array([math.log(0.55), math.log(0.028), math.log(0.84), math.log(0.026),
                         math.log(30.0), math.log(4.0), math.log(0.25), math.log(0.25)])
        return base[None, :] + rng.normal(0.0, 0.12, size=(n_probes, dim))
    if case_id == "pdb_garch11":
        return rng.normal(0.0, 0.5, size=(n_probes, dim))
    if case_id == "pdb_arma11":
        # Keep |phi|, |theta| moderate so ARMA recursion doesn't overflow over T=100.
        pts = rng.normal(0.0, 0.35, size=(n_probes, dim))
        return pts
    if case_id == "ill_cond_gaussian_100d":
        return rng.normal(0.0, 0.5, size=(n_probes, dim))
    if case_id in (
        "pdb_diamonds",
        "pdb_radon_variable_intercept_slope_noncentered",
        "radon_varying_slopes",
        "pdb_bym2_offset_only",
        "pdb_varying_intercepts",
        "pdb_stochastic_volatility",
        "pdb_roaches_zinb",
        "pdb_r2d2m2_multilevel",
        "pdb_gdsem_heteroscedastic",
        "pdb_mv_regression_lkj",
        "pdb_multinomial_hier",
    ) or case_id.startswith("friends_"):
        return rng.normal(0.0, 0.25, size=(n_probes, dim))
    return rng.normal(0.0, 0.6, size=(n_probes, dim))


def _assert_finite_scalar(val: float, label: str) -> float:
    v = float(val)
    if not math.isfinite(v):
        raise AssertionError(f"non-finite scalar {label}: {v!r}")
    return v


def _assert_finite_array(arr: Any, label: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size > 0 and not bool(np.all(np.isfinite(a))):
        raise AssertionError(f"non-finite array {label}: {a!r}")
    return a


def _assert_finite_probe(probe: dict[str, Any], label: str) -> tuple[float, np.ndarray]:
    if probe.get("status") != "finite" or probe.get("logp") is None or probe.get("grad") is None:
        raise AssertionError(f"{label}: returned {probe.get('status')}: {probe.get('message')}")
    lp = _assert_finite_scalar(probe["logp"], f"{label}.logp")
    grad = _assert_finite_array(probe["grad"], f"{label}.grad")
    return lp, grad


def _simplex_sb_to_ilr(u_sb: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact diffeomorphism T: stick-breaking (numenomics) -> forward-Helmert ILR (Stan 2.36+).

    Returns `(u_ilr, log_abs_det_J_T, J_T, grad_log_abs_det_J_T)` where
    `log p_num(u_sb) = log p_bs(T(u_sb)) + log|det J_T(u_sb)|`.
    """
    km1 = int(u_sb.shape[0])
    k = km1 + 1
    H = np.zeros((k, km1), dtype=np.float64)
    for j in range(km1):
        w_j = 1.0 / math.sqrt(float((j + 1) * (j + 2)))
        H[: j + 1, j] = w_j
        H[j + 1, j] = -float(j + 1) * w_j

    log_phi = np.zeros(k, dtype=np.float64)
    d_log_phi = np.zeros((k, km1), dtype=np.float64)
    log_rem = 0.0
    d_log_rem = np.zeros(km1, dtype=np.float64)
    jac_sb = 0.0
    d_jac_sb = np.zeros(km1, dtype=np.float64)
    for j in range(km1):
        lg = float(u_sb[j]) - math.log(float(km1 - j))
        # stable sigmoid z and 1-z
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
        log_phi[j] = log_rem + lz
        d_log_phi[j, :] = d_log_rem
        d_log_phi[j, j] += omz  # d(log z)/du_j = 1 - z

        jac_sb += log_rem + lz + l1mz
        d_jac_sb += d_log_rem
        d_jac_sb[j] += omz - z  # d(log z + log(1-z))/du_j = 1 - 2z

        log_rem += l1mz
        d_log_rem[j] -= z  # d(log(1-z))/du_j = -z

    log_phi[km1] = log_rem
    d_log_phi[km1, :] = d_log_rem

    u_ilr = H.T @ log_phi
    J_T = H.T @ d_log_phi  # (km1, km1)
    jac_ilr = 0.5 * math.log(float(k)) + float(np.sum(log_phi))
    d_jac_ilr = np.sum(d_log_phi, axis=0)
    return u_ilr, jac_sb - jac_ilr, J_T, d_jac_sb - d_jac_ilr


def _ordered_softplus_to_exp(u_sp: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact diffeomorphism T: centered OrderedSoftplus (numenomics #260) -> OrderedExp (Stan).

    Numenomics maps ``u -> x`` via ``c_0 = 0, c_j = c_{j-1} + softplus(u_j)``,
    ``x_j = u_0 - mean(c) + c_j``, with ``log|det J_num| = sum_{j>=1} log(sigmoid(u_j))``.
    Stan maps ``v -> x`` via ``x_0 = v_0, x_j = x_{j-1} + exp(v_j)``, with
    ``log|det J_bs| = sum_{j>=1} v_j``.

    Setting ``x_bs(T(u)) = x_num(u)`` gives ``v_0 = u_0 - sum_{j>=1} ((k - j) / k) * softplus(u_j)``
    and ``v_j = log(softplus(u_j))`` for ``j >= 1``.
    Returns ``(v_exp, log_abs_det_J_T, J_T, grad_log_abs_det_J_T)`` where
    ``log p_num(u) = log p_bs(T(u)) + log|det J_T(u)|``.
    """
    k = int(u_sp.shape[0])
    v_exp = np.zeros(k, dtype=np.float64)
    J_T = np.zeros((k, k), dtype=np.float64)
    d_log_det = np.zeros(k, dtype=np.float64)
    J_T[0, 0] = 1.0

    shift = 0.0
    log_det = 0.0
    for j in range(1, k):
        uj = float(u_sp[j])
        if uj >= 0.0:
            ez = math.exp(-uj)
            sp = uj + math.log1p(ez)
            sig = 1.0 / (1.0 + ez)
            om_sig = ez / (1.0 + ez)
            log_sig = -math.log1p(ez)
        else:
            ez = math.exp(uj)
            sp = math.log1p(ez)
            sig = ez / (1.0 + ez)
            om_sig = 1.0 / (1.0 + ez)
            log_sig = uj - math.log1p(ez)
        w = float(k - j) / float(k)
        shift += w * sp
        v_exp[j] = math.log(sp)
        J_T[0, j] = -w * sig
        J_T[j, j] = sig / sp
        log_det += log_sig - math.log(sp)
        d_log_det[j] = om_sig - sig / sp

    v_exp[0] = float(u_sp[0]) - shift
    return v_exp, log_det, J_T, d_log_det


def _map_to_bs_unconstrained(
    q_num: np.ndarray,
    simplex_slice: tuple[int, int] | None,
    ordered_slice: tuple[int, int] | None,
) -> tuple[np.ndarray, float, list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Map unconstrained coordinates in BridgeStan parameter order across differing bijectors."""
    q_bs = q_num.copy()
    log_det_total = 0.0
    transforms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    if simplex_slice is not None:
        s0, s1 = simplex_slice
        u_ilr, log_det_T, J_T, d_log_det_T = _simplex_sb_to_ilr(q_num[s0:s1])
        q_bs[s0:s1] = u_ilr
        log_det_total += log_det_T
        transforms.append((s0, s1, J_T, d_log_det_T))
    if ordered_slice is not None:
        o0, o1 = ordered_slice
        v_exp, log_det_T, J_T, d_log_det_T = _ordered_softplus_to_exp(q_num[o0:o1])
        q_bs[o0:o1] = v_exp
        log_det_total += log_det_T
        transforms.append((o0, o1, J_T, d_log_det_T))
    return q_bs, log_det_total, transforms


def _verify_one_model(
    spec: dict[str, Any],
    num_bench: Path,
    bridgestan: Any,
) -> dict[str, Any]:
    case_id = spec["case_id"]
    stan_path: Path = spec["stan"]
    num_path: Path = spec["num"]
    data_path: Path = spec["data"]
    num_data_path: Path = spec.get("num_data") or data_path
    rebase_1based: list[str] | None = spec.get("rebase_1based")
    identity_order: bool = bool(spec.get("identity_order", False))
    simplex_slice: tuple[int, int] | None = spec.get("simplex_slice")
    ordered_slice: tuple[int, int] | None = spec.get("ordered_slice")
    n_probes: int = int(spec.get("n_probes", 16))
    c_trunc = spec["c_trunc_count"] * math.log(2.0)
    tol = float(spec["tol"])

    t0 = time.perf_counter()
    bs = bridgestan.StanModel(str(stan_path), str(data_path), warn=False)
    bs_dim = int(bs.param_unc_num())
    bs_names = list(bs.param_names(include_tp=False, include_gq=False))

    probes_bs = _make_probes(case_id, bs_dim, n_probes=n_probes)

    # First query blackbox num_bench with 1 zero probe to inspect reduced_param_names & order.
    meta = _probe_num_bench(
        num_bench,
        ["--num-model", str(num_path), "--regime", "blackbox"],
        num_data_path,
        [[0.0] * bs_dim],
        rebase_1based=rebase_1based,
    )
    num_names = list(meta["reduced_param_names"])
    num_constrained_names = list(meta.get("param_names") or [])
    if identity_order:
        if len(num_names) != bs_dim:
            raise ValueError(f"{case_id}: unc_dim mismatch {len(num_names)} vs {bs_dim}")
        bs_to_num = list(range(bs_dim))
        num_to_bs = list(range(bs_dim))
    else:
        # perm[i] = index in bs_names corresponding to num_names[i]
        bs_to_num = _name_permutation(bs_names, num_names)
        num_to_bs = _name_permutation(num_names, bs_names)
    theta_num_to_bs: list[int] | None = None
    if len(num_constrained_names) == len(bs_names) and set(num_constrained_names) == set(bs_names):
        theta_num_to_bs = _name_permutation(_row_major_block_names(num_constrained_names), bs_names)
    elif len(num_names) == len(bs_names):
        theta_num_to_bs = num_to_bs

    probes_num = probes_bs[:, bs_to_num].tolist()
    bb_rep = _probe_num_bench(
        num_bench,
        ["--num-model", str(num_path), "--regime", "blackbox"],
        num_data_path,
        probes_num,
        rebase_1based=rebase_1based,
    )

    max_lp_rel_err = 0.0
    max_lp_abs_err = 0.0
    max_grad_rel_err = 0.0
    max_grad_abs_err = 0.0
    max_theta_err = 0.0

    for i in range(len(probes_bs)):
        q_num_i = np.ascontiguousarray(probes_bs[i], dtype=np.float64)
        q_bs, log_det_T, transforms = _map_to_bs_unconstrained(q_num_i, simplex_slice, ordered_slice)
        lp_bs_raw, grad_bs_raw = bs.log_density_gradient(q_bs, propto=False, jacobian=True)
        lp_bs = _assert_finite_scalar(lp_bs_raw + log_det_T, f"{case_id}[{i}].bs.logp")
        grad_bs = _assert_finite_array(grad_bs_raw, f"{case_id}[{i}].bs.grad")
        if transforms:
            grad_bs = grad_bs.copy()
            for s0, s1, J_T, d_log_det_T in transforms:
                grad_bs[s0:s1] = J_T.T @ grad_bs[s0:s1] + d_log_det_T
        theta_bs = _assert_finite_array(
            bs.param_constrain(q_bs, include_tp=False, include_gq=False),
            f"{case_id}[{i}].bs.theta",
        )

        p = bb_rep["probes"][i]
        lp_num_raw, grad_num_raw = _assert_finite_probe(p, f"{case_id}[{i}].bb")
        theta_num_raw = _assert_finite_array(p["theta"], f"{case_id}[{i}].bb.theta")

        lp_num = lp_num_raw - c_trunc
        grad_num_in_bs_order = grad_num_raw[num_to_bs]
        if theta_num_to_bs is None or len(theta_num_raw) != len(theta_bs):
            raise ValueError(
                f"{case_id}[{i}]: missing or mismatched constrained theta mapping "
                f"(num_theta={len(theta_num_raw)}, bs_theta={len(theta_bs)}, "
                f"mapped={theta_num_to_bs is not None})"
            )
        theta_num_in_bs_order = theta_num_raw[theta_num_to_bs]
        th_err = _assert_finite_scalar(
            float(np.max(np.abs(theta_num_in_bs_order - theta_bs))), f"{case_id}[{i}].th_err"
        )

        lp_abs = _assert_finite_scalar(abs(lp_num - lp_bs), f"{case_id}[{i}].lp_abs")
        lp_rel = _assert_finite_scalar(lp_abs / max(1.0, abs(lp_bs)), f"{case_id}[{i}].lp_rel")
        g_abs = _assert_finite_scalar(
            float(np.max(np.abs(grad_num_in_bs_order - grad_bs))), f"{case_id}[{i}].g_abs"
        )
        g_scale = max(1.0, float(np.max(np.abs(grad_bs))))
        g_rel = _assert_finite_scalar(g_abs / g_scale, f"{case_id}[{i}].g_rel")

        max_lp_abs_err = max(max_lp_abs_err, lp_abs)
        max_lp_rel_err = max(max_lp_rel_err, lp_rel)
        max_grad_abs_err = max(max_grad_abs_err, g_abs)
        max_grad_rel_err = max(max_grad_rel_err, g_rel)
        max_theta_err = max(max_theta_err, th_err)

    # Optional internal FD gradient check for ODE models where Stan RK45 uses loose tolerance.
    native_fd_max_rel_err = None
    if spec.get("check_native_fd"):
        q0 = np.asarray(probes_num[0], dtype=np.float64)
        h = 1e-6
        fd_pts = [q0.tolist()]
        for j in range(bs_dim):
            qp = q0.copy()
            qp[j] += h
            qm = q0.copy()
            qm[j] -= h
            fd_pts.append(qp.tolist())
            fd_pts.append(qm.tolist())
        fd_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "blackbox"],
            data_path,
            fd_pts,
        )
        _, g_ad = _assert_finite_probe(fd_rep["probes"][0], f"{case_id}.fd.center")
        g_fd = np.zeros(bs_dim)
        for j in range(bs_dim):
            lp_p, _ = _assert_finite_probe(fd_rep["probes"][1 + 2 * j], f"{case_id}.fd.plus[{j}]")
            lp_m, _ = _assert_finite_probe(fd_rep["probes"][2 + 2 * j], f"{case_id}.fd.minus[{j}]")
            g_fd[j] = _assert_finite_scalar((lp_p - lp_m) / (2.0 * h), f"{case_id}.fd[{j}]")
        native_fd_max_rel_err = _assert_finite_scalar(
            float(np.max(np.abs(g_ad - g_fd)) / max(1.0, float(np.max(np.abs(g_fd))))),
            f"{case_id}.fd.rel",
        )

    # Check Full Native (`optimize = 6`) vs Black-Box (`compile_black_box`) on BOTH logp AND grad!
    nat_meta = _probe_num_bench(
        num_bench,
        ["--num-model", str(num_path), "--regime", "native"],
        num_data_path,
        [],
        rebase_1based=rebase_1based,
    )
    nat_reduced_dim = int(nat_meta["reduced_dim"])
    expected_reduced_dim = spec.get("expected_reduced_dim")
    if expected_reduced_dim is not None and nat_reduced_dim != int(expected_reduced_dim):
        raise AssertionError(
            f"{case_id}: expected Pass-4 reduced_dim={expected_reduced_dim}, got {nat_reduced_dim} "
            f"(unc_dim={bs_dim})"
        )
    native_vs_bb_max_err = None
    native_grad_max_rel_err = None
    if nat_reduced_dim == bs_dim and nat_meta["reduced_param_names"] == num_names:
        nat_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            num_data_path,
            probes_num[:4],
            rebase_1based=rebase_1based,
        )
        lp_diffs = []
        grad_rels = []
        for i in range(4):
            lp_n, g_n = _assert_finite_probe(nat_rep["probes"][i], f"{case_id}[{i}].native")
            lp_b, g_b = _assert_finite_probe(bb_rep["probes"][i], f"{case_id}[{i}].bb_ref")
            lp_diffs.append(
                _assert_finite_scalar(abs(lp_n - lp_b) / max(1.0, abs(lp_b)), f"{case_id}[{i}].nat_lp")
            )
            grad_rels.append(
                _assert_finite_scalar(
                    float(np.max(np.abs(g_n - g_b))) / max(1.0, float(np.max(np.abs(g_b)))),
                    f"{case_id}[{i}].nat_grad",
                )
            )
        native_vs_bb_max_err = max(lp_diffs)
        native_grad_max_rel_err = max(grad_rels)
    elif case_id in ("pdb_eight_schools_centered", "pdb_eight_schools_noncentered"):
        # Verify Pass 4 exact analytical marginalization (BOTH value AND analytical gradient!):
        # Centered (theta ~ N(mu, tau), y ~ N(theta, sigma)) and noncentered (theta_trans ~ N(0, 1),
        # y ~ N(mu + tau * theta_trans, sigma)) share the exact 2D marginal y_g | mu, tau ~ N(mu, tau^2 + sigma_g^2).
        data_obj = json.loads(data_path.read_text(encoding="utf-8"))
        ys = np.asarray(data_obj["y"], dtype=np.float64)
        sigs = np.asarray(data_obj["sigma"], dtype=np.float64)
        n_names = list(nat_meta["reduced_param_names"])
        perm_canon_to_nat = _name_permutation(["mu", "tau"], n_names)
        perm_nat_to_canon = _name_permutation(n_names, ["mu", "tau"])
        canon_pts = [[0.5, 0.2], [-1.2, 1.1], [3.0, -2.5], [0.0, 0.0]]
        red_pts = [[pt[k] for k in perm_canon_to_nat] for pt in canon_pts]
        nat_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            data_path,
            red_pts,
        )
        errs = []
        g_errs = []
        for idx_p, (mu_v, log_tau) in enumerate(canon_pts):
            tau = math.exp(log_tau)
            lp_mu = -0.5 * math.log(2.0 * math.pi) - math.log(5.0) - 0.5 * (mu_v / 5.0) ** 2
            lp_tau = math.log(2.0) - math.log(math.pi) - math.log(5.0) - math.log1p((tau / 5.0) ** 2) + log_tau
            v_g = tau * tau + sigs * sigs
            lp_y = float(np.sum(-0.5 * np.log(2.0 * math.pi * v_g) - 0.5 * (ys - mu_v) ** 2 / v_g))
            exact = lp_mu + lp_tau + lp_y
            d_mu = -mu_v / 25.0 + float(np.sum((ys - mu_v) / v_g))
            d_tau = -2.0 * tau / (25.0 + tau * tau) + float(
                np.sum(tau * ((ys - mu_v) ** 2 / (v_g * v_g) - 1.0 / v_g))
            )
            d_log_tau = d_tau * tau + 1.0
            exact_g = np.array([d_mu, d_log_tau], dtype=np.float64)
            got_lp, got_g_raw = _assert_finite_probe(nat_rep["probes"][idx_p], f"{case_id}[{idx_p}].nat_2d")
            got_g = got_g_raw[perm_nat_to_canon]
            errs.append(_assert_finite_scalar(abs(got_lp - exact) / max(1.0, abs(exact)), f"{case_id}[{idx_p}].nat_2d_lp"))
            g_errs.append(
                _assert_finite_scalar(
                    float(np.max(np.abs(got_g - exact_g))) / max(1.0, float(np.max(np.abs(exact_g)))),
                    f"{case_id}[{idx_p}].nat_2d_grad",
                )
            )
        native_vs_bb_max_err = max(errs)
        native_grad_max_rel_err = max(g_errs)
    elif case_id == "pdb_radon_variable_intercept_slope_noncentered":
        # Verify Pass 4 exact analytical marginalization of 85 independent (alpha_raw, beta_raw) pairs (175D -> 5D):
        # y_j | sigma_y, sigma_alpha, sigma_beta, mu_alpha, mu_beta
        #     ~ N(mu_alpha + mu_beta * x_j, sigma_alpha^2 * 11^T + sigma_beta^2 * x_j x_j^T + sigma_y^2 * I_{n_j}),
        # plus central FD gradient verification on the 5D reduced posterior.
        data_obj = json.loads(data_path.read_text(encoding="utf-8"))
        x_all = np.asarray(data_obj["floor_measure"], dtype=np.float64)
        y_all = np.asarray(data_obj["log_radon"], dtype=np.float64)
        county_all = np.asarray(data_obj["county_idx"], dtype=np.int64)
        n_counties = int(data_obj["J"])
        county_slices = [
            (x_all[county_all == j], y_all[county_all == j])
            for j in range(1, n_counties + 1)
            if np.any(county_all == j)
        ]
        canon_order = ["sigma_y", "sigma_alpha", "sigma_beta", "mu_alpha", "mu_beta"]
        n_names = list(nat_meta["reduced_param_names"])
        perm_canon_to_nat = _name_permutation(canon_order, n_names)
        canon_pts = [
            [-0.3, -0.8, -0.5, 1.4, -0.6],
            [-0.1, -0.4, -0.9, 0.9, -0.2],
            [-0.6, -1.1, -0.3, 1.8, -1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        red_pts = [[pt[k] for k in perm_canon_to_nat] for pt in canon_pts]
        h_fd = 1e-6
        fd_pts = []
        for j in range(nat_reduced_dim):
            qp = list(red_pts[0]); qp[j] += h_fd
            qm = list(red_pts[0]); qm[j] -= h_fd
            fd_pts.append(qp)
            fd_pts.append(qm)
        nat_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            num_data_path,
            red_pts + fd_pts,
            rebase_1based=rebase_1based,
        )
        half_log_2pi = 0.5 * math.log(2.0 * math.pi)
        errs = []
        for idx_p, (lsig_y, lsig_a, lsig_b, mu_a, mu_b) in enumerate(canon_pts):
            sig_y = math.exp(lsig_y)
            sig_a = math.exp(lsig_a)
            sig_b = math.exp(lsig_b)
            # Priors: sigma_y, sigma_alpha, sigma_beta ~ half_normal(1); mu_alpha, mu_beta ~ normal(0, 10)
            lp_exact = (
                3.0 * (math.log(2.0) - half_log_2pi)
                - 0.5 * (sig_y * sig_y + sig_a * sig_a + sig_b * sig_b)
                + lsig_y + lsig_a + lsig_b
                - 2.0 * (half_log_2pi + math.log(10.0))
                - 0.5 * ((mu_a / 10.0) ** 2 + (mu_b / 10.0) ** 2)
            )
            sa2 = sig_a * sig_a
            sb2 = sig_b * sig_b
            sy2 = sig_y * sig_y
            for x_j, y_j in county_slices:
                n_j = len(y_j)
                r_j = y_j - (mu_a + mu_b * x_j)
                C_j = sa2 + sb2 * np.outer(x_j, x_j) + sy2 * np.eye(n_j)
                L_j = np.linalg.cholesky(C_j)
                w_j = np.linalg.solve(L_j, r_j)
                lp_exact += (
                    -n_j * half_log_2pi
                    - float(np.sum(np.log(np.diag(L_j))))
                    - 0.5 * float(np.sum(w_j * w_j))
                )
            got_lp, _ = _assert_finite_probe(nat_rep["probes"][idx_p], f"{case_id}[{idx_p}].nat_5d")
            errs.append(_assert_finite_scalar(abs(got_lp - lp_exact) / max(1.0, abs(lp_exact)), f"{case_id}[{idx_p}].nat_5d_lp"))
        _, g_ad = _assert_finite_probe(nat_rep["probes"][0], f"{case_id}.nat_5d_ad")
        g_fd = np.zeros(nat_reduced_dim, dtype=np.float64)
        for j in range(nat_reduced_dim):
            lp_p, _ = _assert_finite_probe(nat_rep["probes"][len(red_pts) + 2 * j], f"{case_id}.nat_5d_fdp[{j}]")
            lp_m, _ = _assert_finite_probe(nat_rep["probes"][len(red_pts) + 2 * j + 1], f"{case_id}.nat_5d_fdm[{j}]")
            g_fd[j] = (lp_p - lp_m) / (2.0 * h_fd)
        native_vs_bb_max_err = max(errs)
        native_grad_max_rel_err = _assert_finite_scalar(
            float(np.max(np.abs(g_ad - g_fd)) / max(1.0, float(np.max(np.abs(g_fd))))),
            f"{case_id}.nat_5d_grad_fd",
        )
    elif case_id == "radon_varying_slopes":
        # Verify Pass 4 exact analytical marginalization of 85 correlated group vectors (176D -> 6D):
        # y_g | mu, Sigma, sigma ~ N(X_g mu, X_g Sigma X_g^T + sigma^2 I_{n_g}), plus central FD grad check.
        data_obj = json.loads(data_path.read_text(encoding="utf-8"))
        X_all = np.asarray(data_obj["X"], dtype=np.float64)
        y_all = np.asarray(data_obj["y"], dtype=np.float64)
        grp_all = np.asarray(data_obj["group"], dtype=np.int64)
        n_groups = int(data_obj["Group"])
        group_slices = [(X_all[grp_all == g], y_all[grp_all == g]) for g in range(1, n_groups + 1)]
        red_pts = [
            [1.2, -0.5, -0.4, -0.8, 0.25, -0.3],
            [0.8, -0.9, -0.2, -0.5, -0.4, -0.2],
            [1.5, -0.2, -0.6, -1.0, 0.1, -0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        # Build central FD points around red_pts[0] to verify native 6D gradient too.
        h_fd = 1e-6
        fd_pts = []
        for j in range(nat_reduced_dim):
            qp = list(red_pts[0]); qp[j] += h_fd
            qm = list(red_pts[0]); qm[j] -= h_fd
            fd_pts.append(qp)
            fd_pts.append(qm)
        nat_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            num_data_path,
            red_pts + fd_pts,
            rebase_1based=rebase_1based,
        )
        half_log_2pi = 0.5 * math.log(2.0 * math.pi)
        errs = []
        for idx_p, pt in enumerate(red_pts):
            mu_v = np.array([pt[0], pt[1]], dtype=np.float64)
            lt0, lt1, y_om, lsig = pt[2], pt[3], pt[4], pt[5]
            t0_v, t1_v, sig_v = math.exp(lt0), math.exp(lt1), math.exp(lsig)
            rho = math.tanh(y_om)
            a_om = abs(y_om)
            lsech = -(a_om + math.log1p(math.exp(-2.0 * a_om)) - math.log(2.0))
            sech = math.exp(lsech)
            L_cov = np.array([[t0_v, 0.0], [t1_v * rho, t1_v * sech]], dtype=np.float64)
            Sigma = L_cov @ L_cov.T
            lp_exact = (
                -0.5 * float(np.sum((mu_v / 5.0) ** 2)) - 2.0 * (math.log(5.0) + half_log_2pi)
                - 0.5 * ((t0_v / 2.0) ** 2 + (t1_v / 2.0) ** 2) - 2.0 * (math.log(2.0) + half_log_2pi)
                + 2.0 * math.log(2.0) + lt0 + lt1
                + math.log(0.75) + 4.0 * lsech
                - 0.5 * (sig_v / 2.0) ** 2 - (math.log(2.0) + half_log_2pi) + math.log(2.0) + lsig
            )
            for X_g, y_g in group_slices:
                r_g = y_g - X_g @ mu_v
                C_g = X_g @ Sigma @ X_g.T + (sig_v * sig_v) * np.eye(len(y_g))
                L_g = np.linalg.cholesky(C_g)
                w_g = np.linalg.solve(L_g, r_g)
                lp_exact += (
                    -len(y_g) * half_log_2pi
                    - float(np.sum(np.log(np.diag(L_g))))
                    - 0.5 * float(np.sum(w_g * w_g))
                )
            got_lp, _ = _assert_finite_probe(nat_rep["probes"][idx_p], f"{case_id}[{idx_p}].nat_6d")
            errs.append(_assert_finite_scalar(abs(got_lp - lp_exact) / max(1.0, abs(lp_exact)), f"{case_id}[{idx_p}].nat_6d_lp"))
        _, g_ad = _assert_finite_probe(nat_rep["probes"][0], f"{case_id}.nat_6d_ad")
        g_fd = np.zeros(nat_reduced_dim, dtype=np.float64)
        for j in range(nat_reduced_dim):
            lp_p, _ = _assert_finite_probe(nat_rep["probes"][len(red_pts) + 2 * j], f"{case_id}.nat_6d_fdp[{j}]")
            lp_m, _ = _assert_finite_probe(nat_rep["probes"][len(red_pts) + 2 * j + 1], f"{case_id}.nat_6d_fdm[{j}]")
            g_fd[j] = (lp_p - lp_m) / (2.0 * h_fd)
        native_vs_bb_max_err = max(errs)
        native_grad_max_rel_err = _assert_finite_scalar(
            float(np.max(np.abs(g_ad - g_fd)) / max(1.0, float(np.max(np.abs(g_fd))))),
            f"{case_id}.nat_6d_grad_fd",
        )
    else:
        raise ValueError(
            f"{case_id}: native regime reduced dimension {bs_dim} -> {nat_reduced_dim} "
            "without an independent marginal-density oracle; add an explicit analytical check"
        )

    # Check Regime 2 (`--stan-import`) if supported (BOTH logp AND gradient!).
    # Only genuine `stan-import` rejection errors on the metadata probe may classify as
    # `"unsupported"`; any post-metadata probe failure, crash, or non-finite value is a
    # hard `"mismatch"` so it can never pass silently.
    ported_status = "unsupported"
    ported_error = None
    ported_reduced_dim = None
    ported_max_lp_rel_err = None
    ported_max_grad_rel_err = None
    port_meta = None
    try:
        port_meta = _probe_num_bench(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            [],
        )
    except _NumBenchError as exc:
        ported_error = str(exc).splitlines()[0][:200]
        is_clean_stan_import_rejection = (
            exc.returncode == 1
            and exc.stderr.lstrip().startswith("num_bench failed: stan-import failed: unsupported Stan construct")
        )
        if not is_clean_stan_import_rejection:
            ported_status = "mismatch"
    except Exception as exc:
        ported_status = "mismatch"
        ported_error = str(exc).splitlines()[0][:200]

    if port_meta is not None:
        try:
            ported_reduced_dim = int(port_meta["reduced_dim"])
            if ported_reduced_dim == bs_dim:
                p_names = list(port_meta["reduced_param_names"])
                if identity_order:
                    p_bs_to_num = list(range(bs_dim))
                    p_num_to_bs = list(range(bs_dim))
                else:
                    p_bs_to_num = _name_permutation(bs_names, p_names)
                    p_num_to_bs = _name_permutation(p_names, bs_names)
                p_rep = _probe_num_bench(
                    num_bench,
                    ["--stan-import", str(stan_path)],
                    data_path,
                    probes_bs[:4, p_bs_to_num].tolist(),
                    rebase_1based=rebase_1based,
                )
                p_errs = []
                p_g_errs = []
                for i in range(4):
                    q_num_i = np.ascontiguousarray(probes_bs[i], dtype=np.float64)
                    q_bs, log_det_T, transforms = _map_to_bs_unconstrained(q_num_i, simplex_slice, ordered_slice)
                    lp_bs_raw, grad_bs_raw = bs.log_density_gradient(
                        q_bs,
                        propto=False,
                        jacobian=True,
                    )
                    lp_bs = _assert_finite_scalar(lp_bs_raw + log_det_T, f"{case_id}[{i}].port_bs.logp")
                    grad_bs = _assert_finite_array(grad_bs_raw, f"{case_id}[{i}].port_bs.grad")
                    if transforms:
                        grad_bs = grad_bs.copy()
                        for s0, s1, J_T, d_log_det_T in transforms:
                            grad_bs[s0:s1] = J_T.T @ grad_bs[s0:s1] + d_log_det_T
                    lp_p_raw, grad_p_raw = _assert_finite_probe(p_rep["probes"][i], f"{case_id}[{i}].ported")
                    lp_p = lp_p_raw - c_trunc
                    grad_p = grad_p_raw[p_num_to_bs]
                    p_errs.append(
                        _assert_finite_scalar(abs(lp_p - lp_bs) / max(1.0, abs(lp_bs)), f"{case_id}[{i}].port_lp")
                    )
                    p_g_errs.append(
                        _assert_finite_scalar(
                            float(np.max(np.abs(grad_p - grad_bs))) / max(1.0, float(np.max(np.abs(grad_bs)))),
                            f"{case_id}[{i}].port_grad",
                        )
                    )
                ported_max_lp_rel_err = max(p_errs)
                ported_max_grad_rel_err = max(p_g_errs)
                ported_ok = (
                    math.isfinite(ported_max_lp_rel_err)
                    and math.isfinite(ported_max_grad_rel_err)
                    and ported_max_lp_rel_err <= tol
                    and ported_max_grad_rel_err <= tol
                )
                ported_status = "ok" if ported_ok else "mismatch"
            elif (
                case_id
                in (
                    "pdb_eight_schools_centered",
                    "pdb_eight_schools_noncentered",
                    "pdb_radon_variable_intercept_slope_noncentered",
                )
                and ported_reduced_dim == nat_reduced_dim
            ):
                # Verify ported reduced marginal matches native reduced marginal on BOTH logp AND grad!
                if ported_reduced_dim == 2:
                    red_pts = [[0.5, 0.2], [-1.2, 1.1]]
                else:
                    red_pts = [[-0.3, -0.8, -0.5, 1.4, -0.6], [-0.1, -0.4, -0.9, 0.9, -0.2]]
                nat_red = _probe_num_bench(
                    num_bench,
                    ["--num-model", str(num_path), "--regime", "native"],
                    num_data_path,
                    red_pts,
                    rebase_1based=rebase_1based,
                )
                p_names = list(port_meta["reduced_param_names"])
                n_names = list(nat_meta["reduced_param_names"])
                perm_n2p = _name_permutation(n_names, p_names)
                perm_p2n = _name_permutation(p_names, n_names)
                port_red = _probe_num_bench(
                    num_bench,
                    ["--stan-import", str(stan_path)],
                    data_path,
                    [[pt[k] for k in perm_n2p] for pt in red_pts],
                )
                p2_lp_errs = []
                p2_g_errs = []
                for i in range(len(red_pts)):
                    lp_p2, g_p2 = _assert_finite_probe(port_red["probes"][i], f"{case_id}[{i}].port_red")
                    lp_n2, g_n2 = _assert_finite_probe(nat_red["probes"][i], f"{case_id}[{i}].nat_red_ref")
                    p2_lp_errs.append(
                        _assert_finite_scalar(
                            abs(lp_p2 - lp_n2) / max(1.0, abs(lp_n2)), f"{case_id}[{i}].port_red_lp"
                        )
                    )
                    p2_g_errs.append(
                        _assert_finite_scalar(
                            float(np.max(np.abs(g_p2[perm_p2n] - g_n2))) / max(1.0, float(np.max(np.abs(g_n2)))),
                            f"{case_id}[{i}].port_red_grad",
                        )
                    )
                ported_max_lp_rel_err = max(p2_lp_errs)
                ported_max_grad_rel_err = max(p2_g_errs)
                ported_ok = (
                    math.isfinite(ported_max_lp_rel_err)
                    and math.isfinite(ported_max_grad_rel_err)
                    and ported_max_lp_rel_err <= 1e-12
                    and ported_max_grad_rel_err <= 1e-12
                )
                ported_status = "ok" if ported_ok else "mismatch"
            else:
                ported_status = "mismatch"
                ported_error = f"unverified reduced ported dim {ported_reduced_dim} != {bs_dim}"
        except Exception as exc:
            ported_status = "mismatch"
            ported_error = str(exc).splitlines()[0][:200]

    def _ok_bound(val: float | None, limit: float) -> bool:
        return val is None or (math.isfinite(val) and val <= limit)

    nat_grad_limit = (
        1e-6
        if nat_reduced_dim != bs_dim
        and case_id not in ("pdb_eight_schools_centered", "pdb_eight_schools_noncentered")
        else 1e-10
    )
    passed = (
        math.isfinite(max_lp_rel_err)
        and max_lp_rel_err <= tol
        and math.isfinite(max_grad_rel_err)
        and max_grad_rel_err <= tol
        and math.isfinite(max_theta_err)
        and max_theta_err <= 1e-11
        and _ok_bound(native_fd_max_rel_err, 1e-6)
        and native_vs_bb_max_err is not None
        and math.isfinite(native_vs_bb_max_err)
        and native_vs_bb_max_err <= 1e-10
        and native_grad_max_rel_err is not None
        and math.isfinite(native_grad_max_rel_err)
        and native_grad_max_rel_err <= nat_grad_limit
        and ported_status != "mismatch"
    )

    return {
        "case_id": case_id,
        "model": spec["model"],
        "stan_sha256": _sha256(stan_path),
        "num_sha256": _sha256(num_path),
        "data_sha256": _sha256(data_path),
        "unc_dim": bs_dim,
        "native_reduced_dim": nat_reduced_dim,
        "c_trunc_count": spec["c_trunc_count"],
        "c_trunc_nats": c_trunc,
        "tol": tol,
        "n_probes": len(probes_bs),
        "max_lp_abs_err": max_lp_abs_err,
        "max_lp_rel_err": max_lp_rel_err,
        "max_grad_abs_err": max_grad_abs_err,
        "max_grad_rel_err": max_grad_rel_err,
        "max_theta_err": max_theta_err,
        "native_fd_max_rel_err": native_fd_max_rel_err,
        "native_vs_bb_max_err": native_vs_bb_max_err,
        "native_grad_max_rel_err": native_grad_max_rel_err,
        "ported_status": ported_status,
        "ported_reduced_dim": ported_reduced_dim,
        "ported_max_lp_rel_err": ported_max_lp_rel_err,
        "ported_max_grad_rel_err": ported_max_grad_rel_err,
        "ported_error": ported_error,
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


_RADON_VARYING_SLOPES_STAN = """data {
  int<lower=1> Group;
  int<lower=1> K;
  int<lower=1> Obs;
  matrix[Obs, K] X;
  array[Obs] int<lower=1, upper=Group> group;
  vector[Obs] y;
}
parameters {
  vector[K] mu;
  vector<lower=0>[K] tau;
  cholesky_factor_corr[K] l_omega;
  real<lower=0> sigma;
  array[Group] vector[K] beta;
}
model {
  matrix[K, K] l_cov = diag_pre_multiply(tau, l_omega);
  target += normal_lpdf(mu | 0, 5);
  target += normal_lpdf(tau | 0, 2) + K * log2();
  target += lkj_corr_cholesky_lpdf(l_omega | 2);
  target += normal_lpdf(sigma | 0, 2) + log2();
  for (g in 1:Group) {
    target += multi_normal_cholesky_lpdf(beta[g] | mu, l_cov);
  }
  for (i in 1:Obs) {
    target += normal_lpdf(y[i] | dot_product(X[i], beta[group[i]]), sigma);
  }
}
"""

FRIENDS_V06_NUM_CASES: tuple[str, ...] = (
    "friends_hmm_regime",
    "friends_weibull_survival",
    "friends_meas_error_missing",
    "friends_mrp_crossed_logistic",
    "friends_horseshoe_sparse",
    "friends_dyadic_network",
)


def _write_if_changed(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _build_v08_extra_specs(cache_root: Path) -> list[dict[str, Any]]:
    """Build parity specs for the v0.8 promoted shipped models and 6 friends_v06 .num twins."""
    if str(APIN_ROOT) not in sys.path:
        sys.path.insert(0, str(APIN_ROOT))
    from apin_eval.friends_v06 import FRIENDS_V06_STAN_PROGRAMS, friends_v06_bundle_data, get_friends_v06_target
    from harness import models

    allm = models.load()
    specs: list[dict[str, Any]] = []

    # 1. diamonds (N=5000, K=25, D=26; Xc centered matching Stan transformed data)
    dia_data = allm["diamonds"].data_file(fetch=True)
    dia_obj = json.loads(dia_data.read_text(encoding="utf-8"))
    X_dia = np.asarray(dia_obj["X"], dtype=np.float64)
    Xc_dia = X_dia[:, 1:] - X_dia[:, 1:].mean(axis=0, keepdims=True)
    dia_num_data = cache_root / "diamonds_num_data.json"
    _write_if_changed(
        dia_num_data,
        json.dumps({"N": dia_obj["N"], "Kc": dia_obj["K"] - 1, "Xc": Xc_dia.tolist(), "Y": dia_obj["Y"]}),
    )
    specs.append(
        {
            "case_id": "pdb_diamonds",
            "model": "diamonds",
            "stan": APIN_ROOT / "models" / "diamonds.stan",
            "num": NUM_DIR / "diamonds.num",
            "data": dia_data,
            "num_data": dia_num_data,
            "c_trunc_count": 0,  # Stan subtracts student_t_lccdf(0|...) -> normalized half_student_t
            "tol": 1e-10,
            "n_probes": 8,
        }
    )

    # 2. radon_variable_intercept_slope_noncentered (N=919, J=85, D=175)
    radon_data = allm["radon_variable_intercept_slope_noncentered"].data_file(fetch=True)
    specs.append(
        {
            "case_id": "pdb_radon_variable_intercept_slope_noncentered",
            "model": "radon_variable_intercept_slope_noncentered",
            "stan": APIN_ROOT / "models" / "radon_variable_intercept_slope_noncentered.stan",
            "num": NUM_DIR / "radon_variable_intercept_slope_noncentered.num",
            "data": radon_data,
            "rebase_1based": ["county_idx"],
            "c_trunc_count": 3,  # sigma_y, sigma_alpha, sigma_beta ~ half_normal(1)
            "expected_reduced_dim": 5,
            "tol": 1e-10,
            "n_probes": 8,
        }
    )

    # 3. radon_varying_slopes (correlated LKJ, Group=85, K=2, Obs=919, D=176 -> Pass 4 reduces to 6D)
    radon_obj = json.loads(radon_data.read_text(encoding="utf-8"))
    X_rad = np.column_stack([np.ones(radon_obj["N"]), np.asarray(radon_obj["floor_measure"], dtype=np.float64)])
    rvs_stan = cache_root / "radon_varying_slopes.stan"
    rvs_data = cache_root / "radon_varying_slopes_data.json"
    _write_if_changed(rvs_stan, _RADON_VARYING_SLOPES_STAN)
    _write_if_changed(
        rvs_data,
        json.dumps(
            {
                "Group": radon_obj["J"],
                "K": 2,
                "Obs": radon_obj["N"],
                "X": X_rad.tolist(),
                "group": radon_obj["county_idx"],
                "y": radon_obj["log_radon"],
            }
        ),
    )
    specs.append(
        {
            "case_id": "radon_varying_slopes",
            "model": "radon_varying_slopes",
            "stan": rvs_stan,
            "num": NUM_DIR / "radon_varying_slopes.num",
            "data": rvs_data,
            "rebase_1based": ["group"],
            "identity_order": True,
            "c_trunc_count": 0,  # Stan twin adds K*log2() + log2() explicitly
            "expected_reduced_dim": 6,
            "tol": 1e-10,
            "n_probes": 8,
        }
    )

    # 4. bym2_offset_only (N=1921, N_edges=5461, D=3845)
    bym2_data = allm["bym2_offset_only"].data_file(fetch=True)
    specs.append(
        {
            "case_id": "pdb_bym2_offset_only",
            "model": "bym2_offset_only",
            "stan": APIN_ROOT / "models" / "bym2_offset_only.stan",
            "num": NUM_DIR / "bym2_offset_only.num",
            "data": bym2_data,
            "rebase_1based": ["node1", "node2"],
            "c_trunc_count": 1,  # sigma ~ half_normal(1)
            "tol": 1e-10,
            "n_probes": 8,
        }
    )

    # 5. Six friends_v06 native .num twins (non-identity salted affine (A, b, log|det A|) bundles
    #    so the `u = A @ z + b` transform and Jacobian are genuinely exercised against BridgeStan;
    #    7th model `friends_pk_ode_hier` awaits upstream general ODE lowering `numenomics#202`).
    for idx_f, cid in enumerate(FRIENDS_V06_NUM_CASES):
        t = get_friends_v06_target(cid)
        bdir = cache_root / cid
        stan_p = bdir / "model.stan"
        data_p = bdir / "data.json"
        rng_f = np.random.default_rng(20260850 + idx_f)
        q_mat, r_mat = np.linalg.qr(rng_f.standard_normal((t.dim, t.dim)))
        q_mat *= np.sign(np.diag(r_mat))[None, :]
        scales = np.exp(rng_f.uniform(math.log(0.75), math.log(1.30), size=t.dim))
        A_salted = q_mat * scales[None, :]
        b_salted = rng_f.uniform(-0.25, 0.25, size=t.dim)
        log_det_A = float(np.sum(np.log(scales)))
        _write_if_changed(stan_p, FRIENDS_V06_STAN_PROGRAMS[cid])
        _write_if_changed(
            data_p,
            json.dumps(friends_v06_bundle_data(cid, A_salted, b_salted, log_det_A, target=t)),
        )
        specs.append(
            {
                "case_id": cid,
                "model": cid,
                "stan": stan_p,
                "num": NUM_DIR / f"{cid}.num",
                "data": data_p,
                "c_trunc_count": 0,
                "tol": 1e-10,
                "n_probes": 8,
            }
        )

    # 6. Seven v0.8 Phase 2 orthogonal models
    phase2_defs: tuple[tuple[str, list[str], bool, tuple[int, int] | None], ...] = (
        ("varying_intercepts", ["group"], False, None),
        ("stochastic_volatility", [], False, None),
        ("roaches_zinb", ["building"], False, None),
        ("r2d2m2_multilevel", ["g1", "g2"], True, (3, 10)),
        ("gdsem_heteroscedastic", [], False, None),
        ("mv_regression_lkj", ["group"], True, None),
        ("multinomial_hier", ["group", "y"], True, None),
    )
    for model_name, rebase, id_ord, simp_slice in phase2_defs:
        specs.append(
            {
                "case_id": f"pdb_{model_name}",
                "model": model_name,
                "stan": APIN_ROOT / "models" / f"{model_name}.stan",
                "num": NUM_DIR / f"{model_name}.num",
                "data": APIN_ROOT / "models" / "data" / f"{model_name}.json",
                "rebase_1based": rebase or None,
                "identity_order": id_ord,
                "simplex_slice": simp_slice,
                "c_trunc_count": 0,
                "tol": 1e-10,
                "n_probes": 8,
            }
        )
    return specs


def _select_specs(all_specs: list[dict[str, Any]], only: list[str] | None) -> list[dict[str, Any]]:
    """Filter parity specs by case_id or model name, failing closed on unknown or empty selections."""
    if not only:
        return all_specs
    flat_only = [tok.strip() for raw in only for tok in raw.split(",") if tok.strip()]
    if not flat_only:
        raise ValueError(f"--only {only!r} selected 0 models")
    known_case_ids = {s["case_id"] for s in all_specs}
    known_models = {s["model"] for s in all_specs}
    known = known_case_ids | known_models
    unknown = [sel for sel in flat_only if sel not in known]
    if unknown:
        raise ValueError(
            f"unknown --only selector(s): {unknown}; valid case_ids/models include {sorted(known_case_ids)[:8]}..."
        )
    wanted = set(flat_only)
    selected = [s for s in all_specs if s["case_id"] in wanted or s["model"] in wanted]
    if not selected:
        raise ValueError(f"--only {only!r} selected 0 models")
    return selected


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Verify native .num models against BridgeStan FP64.")
    ap.add_argument("num_bench", nargs="?", default=str(DEFAULT_NUM_BENCH), help="path to num_bench binary")
    ap.add_argument("--only", nargs="+", default=None, help="restrict verification to specific case_id or model names")
    args = ap.parse_args()

    num_bench = Path(args.num_bench)
    if not num_bench.is_file():
        print(f"ERROR: num_bench not found at {num_bench}", file=sys.stderr)
        return 2

    import bridgestan  # One-time differential parity oracle only!

    receipts: list[dict[str, Any]] = []
    cache_root = APIN_ROOT / ".cache" / "parity_stan"
    cache_root.mkdir(parents=True, exist_ok=True)
    all_specs = PDB_SPECS + FRONTIER_SPECS + _build_v08_extra_specs(cache_root)
    try:
        selected_specs = _select_specs(all_specs, args.only)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Verifying {len(selected_specs)} native .num models against BridgeStan ({bridgestan.__version__})...", flush=True)
    for spec in selected_specs:
        r = _verify_one_model(spec, num_bench, bridgestan)
        receipts.append(r)
        status = "PASS" if r["passed"] else "FAIL"
        port = f"ported={r['ported_status']}"
        if r["ported_max_lp_rel_err"] is not None:
            port += f"(err={r['ported_max_lp_rel_err']:.2e})"
        print(
            f"  [{status}] {r['case_id']:<48} dim={r['unc_dim']}->{r['native_reduced_dim']} "
            f"lp_rel={r['max_lp_rel_err']:.2e} grad_rel={r['max_grad_rel_err']:.2e} "
            f"th={r['max_theta_err']:.2e} {port}",
            flush=True,
        )

    if args.only:
        n_passed = sum(1 for r in receipts if r["passed"])
        print(f"\nFiltered summary: {n_passed}/{len(receipts)} PASSED (receipt file not overwritten)")
        return 0 if n_passed == len(receipts) else 1

    # Audit zero-stanc stan-import coverage across ALL .stan files in apin/models/
    all_stan_files = sorted(
        list((APIN_ROOT / "models").glob("*.stan"))
        + list((APIN_ROOT / "models" / "frontier").glob("*/model.stan"))
    )
    pdb_ported_ok = sum(1 for r in receipts[: len(PDB_SPECS)] if r["ported_status"] == "ok")
    out_doc = {
        "bridgestan_version": getattr(bridgestan, "__version__", "unknown"),
        "n_models": len(receipts),
        "n_passed": sum(1 for r in receipts if r["passed"]),
        "pdb_ported_coverage": f"{pdb_ported_ok}/{len(PDB_SPECS)}",
        "total_stan_files_in_repo": len(all_stan_files),
        "receipts": receipts,
    }
    out_path = NUM_DIR / "parity_receipts.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote parity receipts to {out_path}")
    print(f"Summary: {out_doc['n_passed']}/{out_doc['n_models']} PASSED; Regime 2 PDB coverage = {out_doc['pdb_ported_coverage']}")
    return 0 if out_doc["n_passed"] == out_doc["n_models"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
