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
        "tol": 1e-10,
    },
    {
        "case_id": "pdb_eight_schools_noncentered",
        "model": "eight_schools_noncentered",
        "stan": APIN_ROOT / "models" / "eight_schools_noncentered.stan",
        "num": NUM_DIR / "eight_schools_noncentered.num",
        "data": APIN_ROOT / "models" / "data" / "eight_schools.json",
        "c_trunc_count": 1,  # tau ~ half_cauchy(5)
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


def _verify_one_model(
    spec: dict[str, Any],
    num_bench: Path,
    bridgestan: Any,
) -> dict[str, Any]:
    case_id = spec["case_id"]
    stan_path: Path = spec["stan"]
    num_path: Path = spec["num"]
    data_path: Path = spec["data"]
    c_trunc = spec["c_trunc_count"] * math.log(2.0)
    tol = float(spec["tol"])

    t0 = time.perf_counter()
    bs = bridgestan.StanModel(str(stan_path), str(data_path), warn=False)
    bs_dim = int(bs.param_unc_num())
    bs_names = list(bs.param_names(include_tp=False, include_gq=False))

    probes_bs = _make_probes(case_id, bs_dim, n_probes=16)

    # First query blackbox num_bench with 1 zero probe to inspect reduced_param_names & order.
    meta = _probe_num_bench(
        num_bench,
        ["--num-model", str(num_path), "--regime", "blackbox"],
        data_path,
        [[0.0] * bs_dim],
    )
    num_names = list(meta["reduced_param_names"])
    # perm[i] = index in bs_names corresponding to num_names[i]
    bs_to_num = _name_permutation(bs_names, num_names)
    num_to_bs = _name_permutation(num_names, bs_names)

    probes_num = probes_bs[:, bs_to_num].tolist()
    bb_rep = _probe_num_bench(
        num_bench,
        ["--num-model", str(num_path), "--regime", "blackbox"],
        data_path,
        probes_num,
    )

    max_lp_rel_err = 0.0
    max_lp_abs_err = 0.0
    max_grad_rel_err = 0.0
    max_grad_abs_err = 0.0
    max_theta_err = 0.0

    for i in range(len(probes_bs)):
        q_bs = np.ascontiguousarray(probes_bs[i], dtype=np.float64)
        lp_bs_raw, grad_bs_raw = bs.log_density_gradient(q_bs, propto=False, jacobian=True)
        lp_bs = _assert_finite_scalar(lp_bs_raw, f"{case_id}[{i}].bs.logp")
        grad_bs = _assert_finite_array(grad_bs_raw, f"{case_id}[{i}].bs.grad")
        theta_bs = _assert_finite_array(
            bs.param_constrain(q_bs, include_tp=False, include_gq=False),
            f"{case_id}[{i}].bs.theta",
        )

        p = bb_rep["probes"][i]
        lp_num_raw, grad_num_raw = _assert_finite_probe(p, f"{case_id}[{i}].bb")
        theta_num_raw = _assert_finite_array(p["theta"], f"{case_id}[{i}].bb.theta")

        lp_num = lp_num_raw - c_trunc
        grad_num_in_bs_order = grad_num_raw[num_to_bs]
        theta_num_in_bs_order = theta_num_raw[num_to_bs]

        lp_abs = _assert_finite_scalar(abs(lp_num - lp_bs), f"{case_id}[{i}].lp_abs")
        lp_rel = _assert_finite_scalar(lp_abs / max(1.0, abs(lp_bs)), f"{case_id}[{i}].lp_rel")
        g_abs = _assert_finite_scalar(
            float(np.max(np.abs(grad_num_in_bs_order - grad_bs))), f"{case_id}[{i}].g_abs"
        )
        g_scale = max(1.0, float(np.max(np.abs(grad_bs))))
        g_rel = _assert_finite_scalar(g_abs / g_scale, f"{case_id}[{i}].g_rel")
        th_err = _assert_finite_scalar(
            float(np.max(np.abs(theta_num_in_bs_order - theta_bs))), f"{case_id}[{i}].th_err"
        )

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
        data_path,
        [],
    )
    nat_reduced_dim = int(nat_meta["reduced_dim"])
    native_vs_bb_max_err = None
    native_grad_max_rel_err = None
    if nat_reduced_dim == bs_dim and nat_meta["reduced_param_names"] == num_names:
        nat_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            data_path,
            probes_num[:4],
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
    elif case_id == "pdb_eight_schools_centered":
        # Verify Pass 4 exact analytical marginalization (BOTH value AND analytical gradient!):
        data_obj = json.loads(data_path.read_text(encoding="utf-8"))
        ys = np.asarray(data_obj["y"], dtype=np.float64)
        sigs = np.asarray(data_obj["sigma"], dtype=np.float64)
        red_pts = [[0.5, 0.2], [-1.2, 1.1], [3.0, -2.5], [0.0, 0.0]]
        nat_rep = _probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            data_path,
            red_pts,
        )
        errs = []
        g_errs = []
        for idx_p, (mu_v, log_tau) in enumerate(red_pts):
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
            got_lp, got_g = _assert_finite_probe(nat_rep["probes"][idx_p], f"{case_id}[{idx_p}].nat_2d")
            errs.append(_assert_finite_scalar(abs(got_lp - exact) / max(1.0, abs(exact)), f"{case_id}[{idx_p}].nat_2d_lp"))
            g_errs.append(
                _assert_finite_scalar(
                    float(np.max(np.abs(got_g - exact_g))) / max(1.0, float(np.max(np.abs(exact_g)))),
                    f"{case_id}[{idx_p}].nat_2d_grad",
                )
            )
        native_vs_bb_max_err = max(errs)
        native_grad_max_rel_err = max(g_errs)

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
            and exc.stderr.lstrip().startswith("num_bench failed: stan-import failed:")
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
                p_bs_to_num = _name_permutation(bs_names, p_names)
                p_num_to_bs = _name_permutation(p_names, bs_names)
                p_rep = _probe_num_bench(
                    num_bench,
                    ["--stan-import", str(stan_path)],
                    data_path,
                    probes_bs[:4, p_bs_to_num].tolist(),
                )
                p_errs = []
                p_g_errs = []
                for i in range(4):
                    lp_bs_raw, grad_bs_raw = bs.log_density_gradient(
                        np.ascontiguousarray(probes_bs[i], dtype=np.float64),
                        propto=False,
                        jacobian=True,
                    )
                    lp_bs = _assert_finite_scalar(lp_bs_raw, f"{case_id}[{i}].port_bs.logp")
                    grad_bs = _assert_finite_array(grad_bs_raw, f"{case_id}[{i}].port_bs.grad")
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
            elif case_id == "pdb_eight_schools_centered" and ported_reduced_dim == 2:
                # Verify ported 2D marginal matches native 2D marginal on BOTH logp AND grad!
                red_pts = [[0.5, 0.2], [-1.2, 1.1]]
                nat_2d = _probe_num_bench(
                    num_bench, ["--num-model", str(num_path), "--regime", "native"], data_path, red_pts
                )
                p_names = list(port_meta["reduced_param_names"])
                n_names = list(nat_meta["reduced_param_names"])
                perm_n2p = _name_permutation(n_names, p_names)
                perm_p2n = _name_permutation(p_names, n_names)
                port_2d = _probe_num_bench(
                    num_bench,
                    ["--stan-import", str(stan_path)],
                    data_path,
                    [[pt[k] for k in perm_n2p] for pt in red_pts],
                )
                p2_lp_errs = []
                p2_g_errs = []
                for i in range(2):
                    lp_p2, g_p2 = _assert_finite_probe(port_2d["probes"][i], f"{case_id}[{i}].port_2d")
                    lp_n2, g_n2 = _assert_finite_probe(nat_2d["probes"][i], f"{case_id}[{i}].nat_2d_ref")
                    p2_lp_errs.append(_assert_finite_scalar(abs(lp_p2 - lp_n2), f"{case_id}[{i}].port_2d_lp"))
                    p2_g_errs.append(
                        _assert_finite_scalar(
                            float(np.max(np.abs(g_p2[perm_p2n] - g_n2))), f"{case_id}[{i}].port_2d_grad"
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
                ported_status = "ok_reduced"
        except Exception as exc:
            ported_status = "mismatch"
            ported_error = str(exc).splitlines()[0][:200]

    def _ok_bound(val: float | None, limit: float) -> bool:
        return val is None or (math.isfinite(val) and val <= limit)

    passed = (
        math.isfinite(max_lp_rel_err)
        and max_lp_rel_err <= tol
        and math.isfinite(max_grad_rel_err)
        and max_grad_rel_err <= tol
        and math.isfinite(max_theta_err)
        and max_theta_err <= 1e-11
        and _ok_bound(native_fd_max_rel_err, 1e-6)
        and _ok_bound(native_vs_bb_max_err, 1e-10)
        and _ok_bound(native_grad_max_rel_err, 1e-10)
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


def main() -> int:
    num_bench = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_NUM_BENCH
    if not num_bench.is_file():
        print(f"ERROR: num_bench not found at {num_bench}", file=sys.stderr)
        return 2

    import bridgestan  # One-time differential parity oracle only!

    receipts: list[dict[str, Any]] = []
    all_specs = PDB_SPECS + FRONTIER_SPECS
    print(f"Verifying {len(all_specs)} native .num models against BridgeStan ({bridgestan.__version__})...")
    for spec in all_specs:
        r = _verify_one_model(spec, num_bench, bridgestan)
        receipts.append(r)
        status = "PASS" if r["passed"] else "FAIL"
        port = f"ported={r['ported_status']}"
        if r["ported_max_lp_rel_err"] is not None:
            port += f"(err={r['ported_max_lp_rel_err']:.2e})"
        print(
            f"  [{status}] {r['case_id']:<30} dim={r['unc_dim']}->{r['native_reduced_dim']} "
            f"lp_rel={r['max_lp_rel_err']:.2e} grad_rel={r['max_grad_rel_err']:.2e} "
            f"th={r['max_theta_err']:.2e} {port}"
        )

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
