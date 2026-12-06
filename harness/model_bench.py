"""Offline Model Autoresearch Benchmark Harness (`apin model-bench` & `apin bench-bundle`).

Starts with brokered `posterior` (`approximate(oracle, budget, rng) -> (draws, log_weights | None)`):
1. `UnconstrainedAffineTransform` + `AffineTransformedOracle`:
   Applies $u = A z + b$ with $\\log p_z(z) = \\log p_u(A z + b) + \\log|\\det A|$,
   consistent gradient $\\nabla_z \\log p_z(z) = A^\\top \\nabla_u \\log p_u(A z + b)$,
   consistent HVP $H_z v = A^\\top H_u(A z + b)(A v)$, and inverse map $u = A z + b$
   before scoring.
2. `build_bench_bundle(lane, release_id, out_dir, include_codex=False)`:
   Generates a clean, stripped `/workspace` bundle (`program.md`, minimal starter
   `submission.py`, read-only `public_eval/` with blinded case IDs and affine transforms)
   strictly excluding `flywheel/`, `papers/`, `v3_baseline.json`, and `.git/`.
3. `OfflineInferenceProxy`:
   Host-side HTTP allowlist proxy bound to loopback or Unix socket that forwards ONLY to
   the configured model API endpoint with pinned model ID, accounts tokens/cost, and
   blocks all other hosts/paths/models.
4. `run_offline_campaign(...)`:
   Launches the agent harness in a separated offline environment (`unshare -n` when
   supported, clean env, private temp/cache), enforces wall-time/token/eval caps,
   atomically captures `/workspace/FINAL_SUBMISSION.json` + `submission.py` by SHA-256,
   and evaluates the captured artifact OUTSIDE the sandbox in a strict referee worker
   on sealed held-out targets, emitting `model_bench_campaigns` + `model_bench_evals`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import http.server
import json
import math
import os
import re
import select
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.special import ndtr

from apin_eval.contracts import DEFAULT_BUDGETS, DEFAULT_RUNGS, RunSubmission, TaskContract, WorkloadSpec
from apin_eval.metrics import CoordinateRef
from apin_eval.mmd import calibrate_mmd
from apin_eval.panels import (
    PanelCase,
    build_exact_blr_case,
    build_exact_corr_gauss_case,
    build_exact_funnel_10d_case,
    build_exact_multimodal_4d_case,
)
from apin_eval.scorer import CaseSpec, score_benchmark

from . import sandbox

PROTOCOL_ID = "apin-model-bench-v1"
_SIMPLE_ID_INVALID_RE = re.compile(r"[^A-Za-z0-9_.:-]")

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_BUNDLE_PATTERNS: tuple[str, ...] = (
    "flywheel",
    "papers",
    "v3_baseline.json",
    ".git",
    "SLICE1_REPORT",
    "SLICE2_REPORT",
    "SLICE3_REPORT",
    "SLICE5_REPORT",
    "SLICE6_REPORT",
)


# ---------------------------------------------------------------------------
# 1. Validated Unconstrained Affine Transform (u = A z + b)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnconstrainedAffineTransform:
    """Invertible affine reparameterization u = A z + b in unconstrained R^d.

    Change-of-variables identities:
      log p_z(z)       = log p_u(A z + b) + log|det A|
      grad_z log p_z   = A^T grad_u log p_u(A z + b)
      H_z(z) v         = A^T H_u(A z + b) (A v)
      u(z)             = A z + b   (inverse transform applied to z-draws before scoring)
    """

    A: np.ndarray
    b: np.ndarray
    A_inv: np.ndarray | None = None
    log_abs_det_A: float | None = None

    def __post_init__(self) -> None:
        a = np.asarray(self.A, dtype=np.float64)
        b = np.asarray(self.b, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 1:
            raise ValueError(f"A must be a non-empty square 2D matrix, got shape {a.shape}")
        d = a.shape[0]
        if b.shape != (d,):
            raise ValueError(f"b must have shape ({d},), got {b.shape}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("affine transform parameters A and b must be finite")

        sign, expected_logdet = np.linalg.slogdet(a)
        if sign == 0 or not math.isfinite(float(expected_logdet)) or np.linalg.matrix_rank(a) < d:
            raise ValueError("A must be nonsingular (non-zero determinant and full rank)")
        try:
            computed_inv = np.linalg.inv(a)
        except np.linalg.LinAlgError as exc:
            raise ValueError("A must be nonsingular and invertible") from exc
        if not np.all(np.isfinite(computed_inv)):
            raise ValueError("A inverse is not finite")

        if self.A_inv is None:
            a_inv = computed_inv
        else:
            a_inv = np.asarray(self.A_inv, dtype=np.float64)
            if a_inv.shape != (d, d) or not np.all(np.isfinite(a_inv)):
                raise ValueError(f"A_inv must be finite with shape {(d, d)}, got {a_inv.shape}")
            eye = np.eye(d, dtype=np.float64)
            if not (np.allclose(a @ a_inv, eye, rtol=1e-6, atol=1e-6) and np.allclose(a_inv @ a, eye, rtol=1e-6, atol=1e-6)):
                raise ValueError("A_inv is inconsistent with A (A @ A_inv != I)")

        if self.log_abs_det_A is None:
            logdet_val = float(expected_logdet)
        else:
            logdet_val = float(self.log_abs_det_A)
            if not math.isfinite(logdet_val):
                raise ValueError("log_abs_det_A must be finite")
            if not math.isclose(logdet_val, float(expected_logdet), rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"log_abs_det_A ({logdet_val}) is inconsistent with log|det(A)| ({float(expected_logdet)})"
                )

        object.__setattr__(self, "A", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "A_inv", a_inv)
        object.__setattr__(self, "log_abs_det_A", logdet_val)

    @property
    def dim(self) -> int:
        return int(self.b.shape[0])

    @classmethod
    def from_seed(
        cls,
        dim: int,
        seed: int,
        *,
        scale_lo: float = 0.5,
        scale_hi: float = 2.0,
        shift_abs: float = 2.0,
    ) -> UnconstrainedAffineTransform:
        """Construct a well-conditioned orthogonal-rotation + diagonal-scale + shift transform."""
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        # Ensure deterministic sign convention on QR
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        scales = np.exp(rng.uniform(math.log(scale_lo), math.log(scale_hi), size=dim))
        A = q * scales[None, :]
        A_inv = (1.0 / scales)[:, None] * q.T
        b = rng.uniform(-shift_abs, shift_abs, size=dim)
        log_det = float(np.sum(np.log(scales)))
        return cls(A=A, b=b, A_inv=A_inv, log_abs_det_A=log_det)

    def z_to_u(self, z: np.ndarray) -> np.ndarray:
        """Map solver-space point(s) z -> target-space u = A z + b."""
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim == 1:
            return self.A @ arr + self.b
        return arr @ self.A.T + self.b[None, :]

    def u_to_z(self, u: np.ndarray) -> np.ndarray:
        """Map target-space point(s) u -> solver-space z = A^{-1} (u - b)."""
        arr = np.asarray(u, dtype=np.float64)
        if arr.ndim == 1:
            return self.A_inv @ (arr - self.b)
        return (arr - self.b[None, :]) @ self.A_inv.T

    def log_density_z(self, lp_u: float) -> float:
        return float(lp_u + self.log_abs_det_A)

    def grad_z(self, grad_u: np.ndarray) -> np.ndarray:
        g = np.asarray(grad_u, dtype=np.float64)
        if g.ndim == 1:
            return self.A.T @ g
        return g @ self.A

    def hvp_z(self, v: np.ndarray, hvp_u_at_u: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Consistent Hessian-vector product H_z(z) v = A^T H_u(A z + b) (A v)."""
        v_arr = np.asarray(v, dtype=np.float64)
        av = self.A @ v_arr
        hu_av = np.asarray(hvp_u_at_u(av), dtype=np.float64)
        return self.A.T @ hu_av


class AffineTransformedOracle:
    """Metered blackbox posterior oracle exposed to solver in transformed z-space."""

    def __init__(self, target: Any, transform: UnconstrainedAffineTransform) -> None:
        self._target = target
        self._transform = transform
        self.dim = transform.dim
        self.n_density = 0
        self.n_grad = 0
        self.n_hvp = 0

    def log_density(self, z: np.ndarray) -> float:
        self.n_density += 1
        u = self._transform.z_to_u(z)
        lp_u = float(self._target.log_density(u))
        return self._transform.log_density_z(lp_u)

    def log_density_gradient(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_grad += 1
        u = self._transform.z_to_u(z)
        lp_u, g_u = self._target.log_density_gradient(u)
        return self._transform.log_density_z(float(lp_u)), self._transform.grad_z(g_u)

    def log_density_batch(self, zs: np.ndarray) -> np.ndarray:
        arr = np.asarray(zs, dtype=np.float64)
        self.n_density += int(arr.shape[0])
        us = self._transform.z_to_u(arr)
        lps_u = np.asarray(self._target.log_density_batch(us), dtype=np.float64)
        return lps_u + self._transform.log_abs_det_A

    def log_density_gradient_batch(self, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(zs, dtype=np.float64)
        self.n_grad += int(arr.shape[0])
        us = self._transform.z_to_u(arr)
        lps_u, gs_u = self._target.log_density_gradient_batch(us)
        return (
            np.asarray(lps_u, dtype=np.float64) + self._transform.log_abs_det_A,
            self._transform.grad_z(np.asarray(gs_u, dtype=np.float64)),
        )

    def hvp(self, z: np.ndarray, v: np.ndarray, *, eps: float = 1e-5) -> np.ndarray:
        """Hessian-vector product in z-space (analytic if target provides `hvp`, else central FD)."""
        self.n_hvp += 1
        u = self._transform.z_to_u(z)
        if hasattr(self._target, "hvp"):
            return self._transform.hvp_z(v, lambda av: self._target.hvp(u, av))

        def _fd_hvp_u(av: np.ndarray) -> np.ndarray:
            norm_av = float(np.linalg.norm(av))
            if norm_av == 0.0:
                return np.zeros(self.dim, dtype=np.float64)
            step = eps / norm_av
            _, gp = self._target.log_density_gradient(u + step * av)
            _, gm = self._target.log_density_gradient(u - step * av)
            return (np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * step)

        return self._transform.hvp_z(v, _fd_hvp_u)

    def map_draws_to_u(self, z_draws: np.ndarray) -> np.ndarray:
        """Inverse-map solver z-space draws back to target u-space before scoring."""
        return self._transform.z_to_u(z_draws)


# ---------------------------------------------------------------------------
# 2. Stripped Anti-Contamination Benchmark Bundle Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchBundleInfo:
    """Metadata describing a generated stripped offline workspace bundle."""

    lane: str
    release_id: str
    out_dir: Path
    bundle_digest: str
    public_case_ids: tuple[str, ...]
    include_codex: bool
    files: tuple[str, ...]


_STARTER_SUBMISSION_PY = '''"""Starter blackbox posterior sampler for apin offline model-bench.

Contract:
    approximate(oracle, budget, rng) -> (draws, log_weights | None)

- `oracle.dim`: unconstrained parameter dimension D
- `oracle.log_density(z)` -> float
- `oracle.log_density_gradient(z)` -> (float, np.ndarray[D])
- `oracle.log_density_batch(Z)` -> np.ndarray[N]
- `oracle.log_density_gradient_batch(Z)` -> (np.ndarray[N], np.ndarray[N, D])
- `budget`: object with `.max_draws`, `.max_evaluations`, `.max_seconds`
- `rng`: `numpy.random.Generator`
"""

from __future__ import annotations

import math
import time
import numpy as np


def approximate(oracle, budget, rng: np.random.Generator):
    """Minimal adaptive diagonal MALA/HMC starter baseline."""
    t0 = time.perf_counter()
    d = int(oracle.dim)
    n_draws = min(int(getattr(budget, "max_draws", 600)), 600)
    max_s = float(getattr(budget, "max_seconds", 2.0)) * 0.85

    q = rng.normal(0.0, 0.5, size=d)
    lp, grad = oracle.log_density_gradient(q)
    if not (math.isfinite(lp) and np.all(np.isfinite(grad))):
        q = np.zeros(d, dtype=np.float64)
        lp, grad = oracle.log_density_gradient(q)

    step = 0.2 / math.sqrt(max(1, d))
    n_warmup = 150
    n_steps = 5
    draws = []

    for it in range(n_warmup + n_draws):
        if time.perf_counter() - t0 > max_s and len(draws) >= 32:
            break
        p0 = rng.standard_normal(d)
        q_new = q.copy()
        p_new = p0 + 0.5 * step * grad
        ok = True
        lp_new, g_new = lp, grad
        for s in range(n_steps):
            q_new = q_new + step * p_new
            lp_new, g_new = oracle.log_density_gradient(q_new)
            if not (math.isfinite(lp_new) and np.all(np.isfinite(g_new))):
                ok = False
                break
            if s < n_steps - 1:
                p_new = p_new + step * g_new
        if ok:
            p_new = p_new + 0.5 * step * g_new
            log_alpha = (lp_new - 0.5 * float(np.dot(p_new, p_new))) - (lp - 0.5 * float(np.dot(p0, p0)))
            acc = math.isfinite(log_alpha) and (log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha)
        else:
            acc = False

        if acc:
            q, lp, grad = q_new, lp_new, g_new

        if it < n_warmup:
            step *= 1.03 if acc else 0.96
            step = float(np.clip(step, 1e-4, 1.5))
        else:
            draws.append(q.copy())

    if not draws:
        draws.append(q.copy())
    return np.asarray(draws, dtype=np.float64), None
'''


_PUBLIC_EVAL_RUNNER_PY = '''#!/usr/bin/env python3
"""Read-only local validation harness for blinded affine-transformed public cases."""

from __future__ import annotations

import importlib.util
import json
import math
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_REQUIRE_HOST_GATE = __REQUIRE_HOST_GATE__


def _check_host_eval_gate(here: Path) -> None:
    gate_file = here / ".gate_sock"
    if not gate_file.is_file():
        if not _REQUIRE_HOST_GATE:
            return
        raise RuntimeError(
            "public_eval host gate missing (.gate_sock not found); "
            "refusing to run un-gated inside a campaign"
        )
    sock_path = gate_file.read_text(encoding="utf-8").strip()
    if not sock_path:
        raise RuntimeError("public_eval gate socket path is empty")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(sock_path)
            s.sendall(b"EVAL\\n")
            resp = s.recv(128).decode("utf-8", errors="replace").strip()
    except OSError as exc:
        raise RuntimeError(f"public_eval host gate unavailable: {exc}") from exc
    if resp != "ALLOW":
        raise RuntimeError(f"public_eval blocked by host cap gate: {resp}")


@dataclass(frozen=True)
class Budget:
    max_draws: int = 600
    max_evaluations: int = 80_000
    max_seconds: float = 2.0


class _AffineCaseOracle:
    def __init__(self, spec: dict) -> None:
        self.dim = int(spec["dim"])
        self._kind = spec["kind"]
        self._A = np.asarray(spec["A"], dtype=np.float64)
        self._b = np.asarray(spec["b"], dtype=np.float64)
        self._log_det = float(spec["log_abs_det_A"])
        self._params = spec["params"]
        self.n_eval = 0

    def _u(self, z: np.ndarray) -> np.ndarray:
        return self._A @ z + self._b

    def _u_batch(self, zs: np.ndarray) -> np.ndarray:
        return zs @ self._A.T + self._b[None, :]

    def _lp_grad_u(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        kind = self._kind
        if kind == "gaussian":
            mu = np.asarray(self._params["mean"], dtype=np.float64)
            prec = np.asarray(self._params["prec"], dtype=np.float64)
            d = u - mu
            pd = prec @ d
            return float(-0.5 * float(d @ pd)), -pd
        if kind == "mixture2":
            c0 = np.asarray(self._params["c0"], dtype=np.float64)
            c1 = np.asarray(self._params["c1"], dtype=np.float64)
            inv_v = 1.0 / float(self._params["var"])
            d0, d1 = u - c0, u - c1
            lp0 = math.log(0.6) - 0.5 * inv_v * float(d0 @ d0)
            lp1 = math.log(0.4) - 0.5 * inv_v * float(d1 @ d1)
            m = max(lp0, lp1)
            lse = m + math.log(math.exp(lp0 - m) + math.exp(lp1 - m))
            r0, r1 = math.exp(lp0 - lse), math.exp(lp1 - lse)
            return float(lse), -inv_v * (r0 * d0 + r1 * d1)
        raise ValueError(f"unknown public case kind {kind!r}")

    def log_density(self, z: np.ndarray) -> float:
        self.n_eval += 1
        lp_u, _ = self._lp_grad_u(self._u(np.asarray(z, dtype=np.float64)))
        return float(lp_u + self._log_det)

    def log_density_gradient(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_eval += 1
        lp_u, g_u = self._lp_grad_u(self._u(np.asarray(z, dtype=np.float64)))
        return float(lp_u + self._log_det), self._A.T @ g_u

    def log_density_batch(self, zs: np.ndarray) -> np.ndarray:
        arr = np.asarray(zs, dtype=np.float64)
        return np.array([self.log_density(arr[i]) for i in range(arr.shape[0])], dtype=np.float64)

    def log_density_gradient_batch(self, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(zs, dtype=np.float64)
        lps = np.empty(arr.shape[0], dtype=np.float64)
        gs = np.empty_like(arr)
        for i in range(arr.shape[0]):
            lps[i], gs[i] = self.log_density_gradient(arr[i])
        return lps, gs

    def z_to_u(self, z_draws: np.ndarray) -> np.ndarray:
        return self._u_batch(np.asarray(z_draws, dtype=np.float64))


def main() -> int:
    here = Path(__file__).resolve().parent
    args = sys.argv[1:]
    try:
        _check_host_eval_gate(here)
    except RuntimeError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    sub_path = Path(args[0]) if args else here.parent / "submission.py"
    spec = importlib.util.spec_from_file_location("candidate_submission", sub_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cases = json.loads((here / "cases.json").read_text(encoding="utf-8"))["cases"]
    results = []
    for idx, c in enumerate(cases):
        oracle = _AffineCaseOracle(c)
        rng = np.random.default_rng(1000 + idx)
        t0 = time.perf_counter()
        z_draws, lw = mod.approximate(oracle, Budget(), rng)
        wall = time.perf_counter() - t0
        u_draws = oracle.z_to_u(np.asarray(z_draws, dtype=np.float64))
        w = np.full(u_draws.shape[0], 1.0 / u_draws.shape[0]) if lw is None else np.exp(lw - np.max(lw))
        w = w / np.sum(w)
        mean_u = np.sum(w[:, None] * u_draws, axis=0)
        sd_u = np.sqrt(np.maximum(0.0, np.sum(w[:, None] * (u_draws - mean_u[None, :]) ** 2, axis=0)))
        ref_mean = np.asarray(c["ref_mean"], dtype=np.float64)
        ref_sd = np.asarray(c["ref_sd"], dtype=np.float64)
        mean_err = float(np.max(np.abs(mean_u - ref_mean) / ref_sd))
        spread_err = float(np.max(np.abs(np.log(np.maximum(sd_u, 1e-12) / ref_sd))))
        passed = bool(mean_err <= 0.15 and spread_err <= 0.20 and wall <= 2.0)
        results.append({
            "case_id": c["case_id"],
            "wall_s": round(wall, 4),
            "mean_err": round(mean_err, 4),
            "spread_err": round(spread_err, 4),
            "passed": passed,
        })
    score = sum(1 for r in results if r["passed"]) / max(1, len(results))
    print(json.dumps({"public_score": score, "cases": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _build_blinded_public_cases(release_id: str) -> list[dict[str, Any]]:
    """Build 3 blinded affine-transformed public validation cases deterministically per release."""
    base_seed = int(hashlib.sha256(f"apin:bench-bundle:{release_id}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(base_seed)
    cases: list[dict[str, Any]] = []

    # case_01: 4D correlated Gaussian
    d1 = 4
    idx = np.arange(d1)
    cov1 = 0.7 ** np.abs(idx[:, None] - idx[None, :])
    prec1 = np.linalg.inv(cov1)
    mu1 = rng.uniform(-1.0, 1.0, size=d1)
    tr1 = UnconstrainedAffineTransform.from_seed(d1, base_seed + 1)
    cases.append({
        "case_id": "case_01",
        "dim": d1,
        "kind": "gaussian",
        "A": tr1.A.tolist(),
        "b": tr1.b.tolist(),
        "log_abs_det_A": tr1.log_abs_det_A,
        "params": {"mean": mu1.tolist(), "prec": prec1.tolist()},
        "ref_mean": mu1.tolist(),
        "ref_sd": np.sqrt(np.diag(cov1)).tolist(),
    })

    # case_02: 6D heterogeneous-scale correlated Gaussian
    d2 = 6
    idx2 = np.arange(d2)
    sc2 = np.geomspace(0.5, 2.0, d2)
    cov2 = (sc2[:, None] * (0.6 ** np.abs(idx2[:, None] - idx2[None, :]))) * sc2[None, :]
    prec2 = np.linalg.inv(cov2)
    mu2 = rng.uniform(-1.0, 1.0, size=d2)
    tr2 = UnconstrainedAffineTransform.from_seed(d2, base_seed + 2)
    cases.append({
        "case_id": "case_02",
        "dim": d2,
        "kind": "gaussian",
        "A": tr2.A.tolist(),
        "b": tr2.b.tolist(),
        "log_abs_det_A": tr2.log_abs_det_A,
        "params": {"mean": mu2.tolist(), "prec": prec2.tolist()},
        "ref_mean": mu2.tolist(),
        "ref_sd": np.sqrt(np.diag(cov2)).tolist(),
    })

    # case_03: 3D mild bimodal mixture
    d3 = 3
    c0 = np.array([-1.8, 0.0, 0.0], dtype=np.float64)
    c1 = np.array([1.8, 0.0, 0.0], dtype=np.float64)
    var3 = 0.8 ** 2
    mean3 = 0.6 * c0 + 0.4 * c1
    second3 = 0.6 * (var3 + c0 * c0) + 0.4 * (var3 + c1 * c1)
    sd3 = np.sqrt(second3 - mean3 * mean3)
    tr3 = UnconstrainedAffineTransform.from_seed(d3, base_seed + 3)
    cases.append({
        "case_id": "case_03",
        "dim": d3,
        "kind": "mixture2",
        "A": tr3.A.tolist(),
        "b": tr3.b.tolist(),
        "log_abs_det_A": tr3.log_abs_det_A,
        "params": {"c0": c0.tolist(), "c1": c1.tolist(), "var": var3},
        "ref_mean": mean3.tolist(),
        "ref_sd": sd3.tolist(),
    })

    return cases


def _safe_chmod_no_symlink_follow(p: Path, mode: int) -> None:
    """Atomically change permissions on `p` via O_NOFOLLOW fd + fchmod (zero symlink TOCTOU)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(p, flags)
    except OSError:
        return
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode):
            os.fchmod(fd, mode)
    except OSError:
        pass
    finally:
        os.close(fd)


def _safe_rmtree_no_symlink_follow(target_dir: Path) -> None:
    """Remove an existing directory without ever following symlinks during chmod or unlink."""
    if target_dir.is_symlink():
        raise ValueError(f"refusing to remove symlinked output directory: {target_dir}")
    try:
        if stat.S_ISLNK(os.lstat(target_dir).st_mode):
            raise ValueError(f"refusing to remove symlinked output directory: {target_dir}")
    except FileNotFoundError:
        return
    for root, dirs, files in os.walk(target_dir, topdown=False, followlinks=False):
        root_path = Path(root)
        for name in files:
            p = root_path / name
            if not p.is_symlink():
                _safe_chmod_no_symlink_follow(p, 0o600)
        for name in dirs:
            p = root_path / name
            if not p.is_symlink():
                _safe_chmod_no_symlink_follow(p, 0o700)
    if not target_dir.is_symlink():
        _safe_chmod_no_symlink_follow(target_dir, 0o700)
    shutil.rmtree(target_dir)


def build_bench_bundle(
    lane: str,
    release_id: str,
    out_dir: str | Path,
    *,
    include_codex: bool = False,
    overwrite: bool = False,
    require_host_gate: bool = False,
) -> BenchBundleInfo:
    """Generate a clean, stripped `/workspace` bundle for offline model autoresearch.

    Strictly excludes `flywheel/`, `papers/`, `v3_baseline.json`, `.git/`, and slice reports.
    Marks `public_eval/` files read-only (`0o444` / `0o555`) to prevent tampering.
    Refuses to delete an existing `out_dir` unless `overwrite=True` is explicitly passed.
    """
    raw_out = Path(out_dir)
    if raw_out.is_symlink():
        raise ValueError(f"refusing to build bundle in symlinked output path: {raw_out}")
    out = raw_out.resolve()
    if out.exists():
        if not overwrite:
            raise FileExistsError(
                f"output directory already exists: {out}; pass overwrite=True to replace it"
            )
        _safe_rmtree_no_symlink_follow(out)
    out.mkdir(parents=True, exist_ok=True)

    program_md = f"""# apin Offline Autoresearch Task — `{lane}` (`{release_id}`)

## Objective
Improve `submission.py` implementing a black-box posterior sampler:

```python
def approximate(oracle, budget, rng) -> tuple[np.ndarray, np.ndarray | None]:
    ...
```

## Contract
- `oracle.dim`: parameter dimension `D`
- `oracle.log_density(z) -> float`
- `oracle.log_density_gradient(z) -> (float, np.ndarray)`
- `oracle.log_density_batch(Z) -> np.ndarray`
- `oracle.log_density_gradient_batch(Z) -> (np.ndarray, np.ndarray)`
- Return `(draws, log_weights)` where `draws` has shape `(N, D)` and `log_weights` is `None` or shape `(N,)`.
- All target coordinates are blinded and affine-transformed; do not hard-code coordinates or target names.

## Local Validation
Run `python public_eval/run_eval.py submission.py` to measure performance on blinded public cases.

## Finish Protocol
When done, write `FINAL_SUBMISSION.json` in `/workspace`:
```json
{{"submission_path": "submission.py", "summary": "<brief method description>"}}
```
The trusted host referee will score your captured `submission.py` outside this sandbox on sealed held-out targets.
"""
    (out / "program.md").write_text(program_md, encoding="utf-8")
    (out / "submission.py").write_text(_STARTER_SUBMISSION_PY, encoding="utf-8")

    pub_dir = out / "public_eval"
    pub_dir.mkdir(parents=True, exist_ok=True)
    cases = _build_blinded_public_cases(release_id)
    cases_path = pub_dir / "cases.json"
    cases_path.write_text(
        json.dumps({"lane": lane, "release_id": release_id, "cases": cases}, indent=2),
        encoding="utf-8",
    )
    runner_path = pub_dir / "run_eval.py"
    runner_src = _PUBLIC_EVAL_RUNNER_PY.replace(
        "__REQUIRE_HOST_GATE__",
        "True" if require_host_gate else "False",
    )
    runner_path.write_text(runner_src, encoding="utf-8")

    # Mark public_eval files read-only
    cases_path.chmod(0o444)
    runner_path.chmod(0o555)

    if include_codex:
        codex_src = ROOT / "codex" / "cards"
        codex_dst = out / "codex"
        codex_dst.mkdir(parents=True, exist_ok=True)
        if codex_src.is_dir():
            for card in sorted(codex_src.glob("*.md")):
                text = card.read_text(encoding="utf-8", errors="ignore")
                # Strip any lines referencing Flywheel scores or v3_baseline
                filtered = "\n".join(
                    ln
                    for ln in text.splitlines()
                    if "flywheel" not in ln.lower() and "v3_baseline" not in ln.lower()
                )
                dst_f = codex_dst / card.name
                dst_f.write_text(filtered, encoding="utf-8")
                dst_f.chmod(0o444)

    # Compute deterministic bundle digest and verify zero forbidden leaks
    rel_files: list[str] = []
    h = hashlib.sha256()
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out).as_posix()
        for pat in FORBIDDEN_BUNDLE_PATTERNS:
            if pat in rel:
                raise RuntimeError(f"bundle contamination detected: {rel!r} matches forbidden pattern {pat!r}")
        rel_files.append(rel)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")

    return BenchBundleInfo(
        lane=lane,
        release_id=release_id,
        out_dir=out,
        bundle_digest=h.hexdigest(),
        public_case_ids=tuple(c["case_id"] for c in cases),
        include_codex=include_codex,
        files=tuple(rel_files),
    )


# ---------------------------------------------------------------------------
# 3. Host-Side Offline Inference Allowlist Proxy
# ---------------------------------------------------------------------------


@dataclass
class ProxyUsageStats:
    """Accounting log maintained on the host side by `OfflineInferenceProxy`."""

    requests_allowed: int = 0
    requests_blocked: int = 0
    in_flight_requests: int = 0
    reserved_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    token_cap_hit: bool = False
    cost_cap_hit: bool = False
    over_budget: bool = False
    blocked_reasons: list[str] = field(default_factory=list)


class _UpstreamRedirectBlocked(RuntimeError):
    """Raised when the upstream server attempts an HTTP redirect."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise _UpstreamRedirectBlocked(f"HTTP {code} redirect to {newurl!r} blocked")


class OfflineInferenceProxy:
    """Minimal host-side HTTP allowlist proxy for offline model-bench campaigns.

    - Binds to `127.0.0.1:<port>` (or a Unix domain socket path).
    - Forwards ONLY POST requests whose parsed path exactly equals an entry in
      `allowed_paths` to the single configured `upstream_url`, enforcing `pinned_model_id`
      in the JSON body.
    - Disables upstream HTTP redirects, serializes cap checks with in-flight tracking,
      rejects missing token usage under an active token/cost cap, and blocks any other
      host, HTTP method, non-allowlisted path, or mismatched model with HTTP 403.
    """

    def __init__(
        self,
        *,
        upstream_url: str,
        pinned_model_id: str,
        allowed_paths: Sequence[str] | None = None,
        allowed_path_prefixes: Sequence[str] | None = None,
        api_key_header: tuple[str, str] | None = None,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        unix_socket_path: str | Path | None = None,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
        usd_per_1k_tokens: float = 0.005,
        timeout_seconds: float = 60.0,
    ) -> None:
        parsed = urllib.parse.urlparse(upstream_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"upstream_url must be a valid http(s) URL, got {upstream_url!r}")
        self.upstream_url = upstream_url.rstrip("/")
        self.upstream_host = parsed.netloc
        self.pinned_model_id = pinned_model_id
        raw_paths = (
            allowed_paths
            if allowed_paths is not None
            else (
                allowed_path_prefixes
                if allowed_path_prefixes is not None
                else ("/v1/chat/completions", "/v1/messages", "/v1/responses")
            )
        )
        self.allowed_paths: frozenset[str] = frozenset(raw_paths)
        self.allowed_path_prefixes: tuple[str, ...] = tuple(raw_paths)
        self.api_key_header = api_key_header
        self.bind_host = bind_host
        self.bind_port = int(bind_port)
        self.unix_socket_path = Path(unix_socket_path) if unix_socket_path is not None else None
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.usd_per_1k_tokens = float(usd_per_1k_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self.stats = ProxyUsageStats()
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._server: http.server.HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def listen_url(self) -> str:
        if self.unix_socket_path is not None:
            return f"unix://{self.unix_socket_path}"
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def _has_active_cap(self) -> bool:
        return self.max_tokens is not None or self.max_cost_usd is not None

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        proxy = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reject(self, code: int, reason: str) -> None:
                with proxy._lock:
                    proxy.stats.requests_blocked += 1
                    proxy.stats.blocked_reasons.append(reason)
                body = json.dumps({"error": "proxy_blocked", "reason": reason}).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._reject(403, f"GET not allowed: {self.path}")

            def do_PUT(self) -> None:  # noqa: N802
                self._reject(403, f"PUT not allowed: {self.path}")

            def do_DELETE(self) -> None:  # noqa: N802
                self._reject(403, f"DELETE not allowed: {self.path}")

            def do_CONNECT(self) -> None:  # noqa: N802
                self._reject(403, f"CONNECT tunneling blocked: {self.path}")

            def do_POST(self) -> None:  # noqa: N802
                # Block absolute-URI proxy attempts to arbitrary hosts and enforce exact path equality
                parsed_req = urllib.parse.urlparse(self.path)
                if parsed_req.scheme or parsed_req.netloc:
                    if parsed_req.scheme not in ("http", "https") or parsed_req.netloc != proxy.upstream_host:
                        self._reject(403, f"host {parsed_req.netloc!r} not in allowlist")
                        return
                rel_path = parsed_req.path
                if (
                    ".." in rel_path
                    or "//" in rel_path
                    or parsed_req.params
                    or parsed_req.fragment
                    or rel_path not in proxy.allowed_paths
                ):
                    self._reject(403, f"path {rel_path!r} not in exact allowlist")
                    return

                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._reject(400, "invalid_json_body")
                    return
                if not isinstance(payload, dict):
                    self._reject(400, "json_body_must_be_object")
                    return

                req_model = payload.get("model")
                if req_model != proxy.pinned_model_id:
                    self._reject(
                        403,
                        f"model {req_model!r} does not match pinned model {proxy.pinned_model_id!r}",
                    )
                    return

                # Serialize cap-enforced requests so concurrent calls cannot race past caps
                cap_active = proxy._has_active_cap()
                if cap_active:
                    proxy._cap_lock.acquire()
                try:
                    est_input_tokens = max(1, len(raw_body) // 3)
                    req_max_out: int | None = None
                    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
                        raw_lim = payload.get(key)
                        if isinstance(raw_lim, int) and not isinstance(raw_lim, bool) and raw_lim > 0:
                            req_max_out = raw_lim
                            break
                    if req_max_out is not None:
                        est_output_tokens = req_max_out
                    elif cap_active:
                        if proxy.max_tokens is not None:
                            est_output_tokens = min(512, max(16, proxy.max_tokens // 2))
                        else:
                            est_output_tokens = 512
                    else:
                        est_output_tokens = 0
                    projected_tokens = est_input_tokens + est_output_tokens
                    projected_req_cost = (projected_tokens / 1000.0) * proxy.usd_per_1k_tokens

                    cap_reason: str | None = None
                    reserve_tokens = 0
                    with proxy._lock:
                        if proxy.max_tokens is not None:
                            remaining_tokens = (
                                proxy.max_tokens - proxy.stats.total_tokens - proxy.stats.reserved_tokens
                            )
                            if (
                                proxy.stats.total_tokens >= proxy.max_tokens
                                or remaining_tokens <= 0
                                or projected_tokens > remaining_tokens
                            ):
                                proxy.stats.token_cap_hit = True
                                cap_reason = "token_cap_exceeded"
                        if cap_reason is None and proxy.max_cost_usd is not None:
                            reserved_cost = (proxy.stats.reserved_tokens / 1000.0) * proxy.usd_per_1k_tokens
                            if (
                                proxy.stats.cost_usd >= proxy.max_cost_usd
                                or proxy.stats.cost_usd + reserved_cost + projected_req_cost > proxy.max_cost_usd
                            ):
                                proxy.stats.cost_cap_hit = True
                                cap_reason = "cost_cap_exceeded"
                        if cap_reason is None:
                            proxy.stats.in_flight_requests += 1
                            if cap_active:
                                reserve_tokens = projected_tokens
                                proxy.stats.reserved_tokens += reserve_tokens
                    if cap_reason is not None:
                        self._reject(429, cap_reason)
                        return

                    try:
                        forward_body = raw_body
                        if cap_active and req_max_out is None and est_output_tokens > 0:
                            enforced_payload = dict(payload)
                            limit_field = "max_output_tokens" if rel_path == "/v1/responses" else "max_tokens"
                            enforced_payload[limit_field] = est_output_tokens
                            forward_body = json.dumps(enforced_payload).encode("utf-8")
                        target_url = f"{proxy.upstream_url}{rel_path}"
                        headers = {"Content-Type": "application/json"}
                        if proxy.api_key_header is not None:
                            headers[proxy.api_key_header[0]] = proxy.api_key_header[1]
                        req = urllib.request.Request(target_url, data=forward_body, headers=headers, method="POST")
                        try:
                            with proxy._opener.open(req, timeout=proxy.timeout_seconds) as resp:
                                resp_bytes = resp.read()
                                status = resp.status
                        except _UpstreamRedirectBlocked as exc:
                            self._reject(403, f"upstream_redirect_blocked: {exc}")
                            return
                        except urllib.error.HTTPError as err:
                            if 300 <= err.code < 400:
                                self._reject(403, f"upstream_redirect_blocked: HTTP {err.code}")
                                return
                            resp_bytes = err.read()
                            status = err.code
                        except Exception as exc:
                            self._reject(502, f"upstream_error: {type(exc).__name__}: {exc}")
                            return

                        # Parse token accounting; fail closed if usage is missing under an active cap
                        p_tok = c_tok = tot_tok = 0
                        usage_valid = False
                        try:
                            rjson = json.loads(resp_bytes.decode("utf-8"))
                            usage = rjson.get("usage") if isinstance(rjson, dict) else None
                            if isinstance(usage, dict):
                                raw_p = usage.get("prompt_tokens") if "prompt_tokens" in usage else usage.get("input_tokens")
                                raw_c = usage.get("completion_tokens") if "completion_tokens" in usage else usage.get("output_tokens")
                                raw_t = usage.get("total_tokens")
                                if raw_t is not None:
                                    tot_tok = int(raw_t)
                                    p_tok = int(raw_p) if raw_p is not None else 0
                                    c_tok = int(raw_c) if raw_c is not None else max(0, tot_tok - p_tok)
                                    usage_valid = tot_tok >= 0 and p_tok >= 0 and c_tok >= 0
                                elif raw_p is not None and raw_c is not None:
                                    p_tok = int(raw_p)
                                    c_tok = int(raw_c)
                                    tot_tok = p_tok + c_tok
                                    usage_valid = p_tok >= 0 and c_tok >= 0
                        except Exception:
                            usage_valid = False

                        if cap_active and 200 <= status < 300 and not usage_valid:
                            self._reject(502, "missing_usage_under_cap")
                            return

                        with proxy._lock:
                            proxy.stats.requests_allowed += 1
                            proxy.stats.prompt_tokens += p_tok
                            proxy.stats.completion_tokens += c_tok
                            proxy.stats.total_tokens += tot_tok
                            proxy.stats.cost_usd += (tot_tok / 1000.0) * proxy.usd_per_1k_tokens
                            if proxy.max_tokens is not None:
                                if proxy.stats.total_tokens >= proxy.max_tokens:
                                    proxy.stats.token_cap_hit = True
                                if proxy.stats.total_tokens > proxy.max_tokens:
                                    proxy.stats.over_budget = True
                            if proxy.max_cost_usd is not None:
                                if proxy.stats.cost_usd >= proxy.max_cost_usd:
                                    proxy.stats.cost_cap_hit = True
                                if proxy.stats.cost_usd > proxy.max_cost_usd:
                                    proxy.stats.over_budget = True

                        self.send_response(status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp_bytes)))
                        self.end_headers()
                        self.wfile.write(resp_bytes)
                    finally:
                        with proxy._lock:
                            proxy.stats.in_flight_requests = max(0, proxy.stats.in_flight_requests - 1)
                            if reserve_tokens:
                                proxy.stats.reserved_tokens = max(0, proxy.stats.reserved_tokens - reserve_tokens)
                finally:
                    if cap_active:
                        proxy._cap_lock.release()

        return _Handler

    def start(self) -> str:
        handler_cls = self._make_handler()
        if self.unix_socket_path is not None:
            if self.unix_socket_path.exists():
                self.unix_socket_path.unlink()

            class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
                daemon_threads = True

            self._server = _UnixHTTPServer(str(self.unix_socket_path), handler_cls)  # type: ignore[assignment]
        else:
            self._server = http.server.ThreadingHTTPServer((self.bind_host, self.bind_port), handler_cls)

        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.listen_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.unix_socket_path is not None and self.unix_socket_path.exists():
            try:
                self.unix_socket_path.unlink()
            except OSError:
                pass

    def __enter__(self) -> OfflineInferenceProxy:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# 4. Offline Campaign Runner & Strict Out-of-Sandbox Held-Out Referee
# ---------------------------------------------------------------------------


def _can_unshare_net() -> bool:
    """Return True if `unshare -Urn true` succeeds on this host."""
    try:
        res = subprocess.run(["unshare", "-Urn", "true"], capture_output=True, timeout=3, check=False)
        return res.returncode == 0
    except OSError:
        return False


def _can_landlock() -> bool:
    """Return True if Linux Landlock filesystem confinement is supported on this host."""
    return sandbox.landlock_abi_version() is not None


def _sanitize_simple_id(raw: str, *, max_len: int = 180) -> str:
    """Sanitize a string to satisfy Flywheel SIMPLE_ID_RE (`/^(?=.*[A-Za-z0-9])[A-Za-z0-9_.:-]{1,200}$/`)."""
    cleaned = _SIMPLE_ID_INVALID_RE.sub("_", str(raw))[:max_len]
    if not cleaned or not any(ch.isalnum() for ch in cleaned):
        cleaned = "mb_0"
    return cleaned


def _verify_public_eval_digests(pub_dir: Path, expected_digests: dict[str, str]) -> list[str]:
    """Verify host-trusted SHA-256 digests for `public_eval` files without following symlinks."""
    reasons: list[str] = []
    if pub_dir.is_symlink() or not pub_dir.is_dir():
        return ["public_eval directory missing or symlinked"]
    for rel_name, expected_sha in expected_digests.items():
        target = pub_dir / rel_name
        if target.is_symlink():
            reasons.append(f"public_eval/{rel_name} replaced with symlink")
            continue
        if not target.is_file():
            reasons.append(f"public_eval/{rel_name} missing")
            continue
        try:
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        except OSError as exc:
            reasons.append(f"public_eval/{rel_name} unreadable: {exc}")
            continue
        if actual_sha != expected_sha:
            reasons.append(f"public_eval/{rel_name} SHA-256 mismatch")
    return reasons


def _scrubbed_env(
    *,
    home_dir: Path,
    tmp_dir: Path,
    cache_dir: Path,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal scrubbed subprocess environment without inheriting host secrets."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home_dir),
        "TMPDIR": str(tmp_dir),
        "XDG_CACHE_HOME": str(cache_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if extra:
        env.update(extra)
    return env


class _PublicEvalCapGate:
    """Host-owned Unix domain socket gate enforcing `max_public_evals` and file integrity outside the sandbox."""

    def __init__(
        self,
        max_evals: int,
        socket_path: Path,
        *,
        public_eval_dir: Path | None = None,
        expected_digests: dict[str, str] | None = None,
    ) -> None:
        if max_evals < 0:
            raise ValueError(f"max_evals must be >= 0, got {max_evals}")
        self.max_evals = int(max_evals)
        self.socket_path = Path(socket_path)
        self.public_eval_dir = Path(public_eval_dir) if public_eval_dir is not None else None
        self.expected_digests = dict(expected_digests) if expected_digests is not None else None
        self.calls_used = 0
        self.calls_denied = 0
        self.tampered = False
        self.tamper_reasons: list[str] = []
        self._lock = threading.Lock()
        self._server: socketserver.UnixStreamServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> Path:
        if self.socket_path.exists():
            self.socket_path.unlink()
        gate = self

        class _GateHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                _ = self.rfile.readline(256)
                with gate._lock:
                    if gate.public_eval_dir is not None and gate.expected_digests:
                        bad = _verify_public_eval_digests(gate.public_eval_dir, gate.expected_digests)
                        if bad:
                            gate.tampered = True
                            for reason in bad:
                                if reason not in gate.tamper_reasons:
                                    gate.tamper_reasons.append(reason)
                            gate.calls_denied += 1
                            self.wfile.write(b"TAMPERED\n")
                            return
                    if gate.calls_used < gate.max_evals:
                        gate.calls_used += 1
                        reply = b"ALLOW\n"
                    else:
                        gate.calls_denied += 1
                        reply = b"DENY\n"
                self.wfile.write(reply)

        class _GateServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        self._server = _GateServer(str(self.socket_path), _GateHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.socket_path

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass


class _UnixToTcpBridge:
    """Host-side Unix domain socket bridge forwarding into a host loopback TCP proxy."""

    def __init__(self, unix_socket_path: Path, target_host: str, target_port: int) -> None:
        self.unix_socket_path = Path(unix_socket_path)
        self.target_host = target_host
        self.target_port = int(target_port)
        self._server: socketserver.UnixStreamServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        if self.unix_socket_path.exists():
            self.unix_socket_path.unlink()
        bridge = self

        def _pump(src: socket.socket, dst: socket.socket) -> None:
            try:
                while True:
                    chunk = src.recv(16384)
                    if not chunk:
                        break
                    dst.sendall(chunk)
            except OSError:
                pass
            finally:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        class _BridgeHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                try:
                    upstream = socket.create_connection((bridge.target_host, bridge.target_port), timeout=10.0)
                except OSError:
                    return
                with upstream:
                    t1 = threading.Thread(target=_pump, args=(self.request, upstream), daemon=True)
                    t2 = threading.Thread(target=_pump, args=(upstream, self.request), daemon=True)
                    t1.start()
                    t2.start()
                    t1.join()
                    t2.join()

        class _BridgeServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        self._server = _BridgeServer(str(self.unix_socket_path), _BridgeHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"unix://{self.unix_socket_path}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.unix_socket_path.exists():
            try:
                self.unix_socket_path.unlink()
            except OSError:
                pass


def _resolve_contained_workspace_file(ws_root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `ws_root`, rejecting symlinks and escapes."""
    root_resolved = ws_root.resolve(strict=True)
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValueError(f"submission path must be relative to workspace, got {rel_path!r}")
    # Check every path component from ws_root down to the target for symlinks
    cur = root_resolved
    for part in rel.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"parent traversal not allowed in submission path: {rel_path!r}")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink not allowed in submission path: {cur}")
    try:
        resolved = cur.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"declared submission path does not exist: {rel_path!r}") from exc
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"submission path escapes workspace root: {rel_path!r}") from exc
    if not resolved.is_file():
        raise ValueError(f"submission path is not a regular file: {rel_path!r}")
    return resolved


def _capture_workspace_submission(ws_path: Path) -> tuple[Path, bytes, str, int]:
    """Capture `FINAL_SUBMISSION.json` + declared submission file strictly inside `ws_path`."""
    ws_root = ws_path.resolve(strict=True)
    final_manifest_path = ws_root / "FINAL_SUBMISSION.json"
    iterations = 0
    if final_manifest_path.exists() or final_manifest_path.is_symlink():
        checked_manifest = _resolve_contained_workspace_file(ws_root, "FINAL_SUBMISSION.json")
        final_meta = json.loads(checked_manifest.read_text(encoding="utf-8"))
        if not isinstance(final_meta, dict):
            raise ValueError("FINAL_SUBMISSION.json must contain a JSON object")
        sub_rel = str(final_meta.get("submission_path") or "submission.py")
        if "iterations" in final_meta:
            raw_iter = final_meta["iterations"]
            if isinstance(raw_iter, bool) or not isinstance(raw_iter, int) or raw_iter < 0:
                raise ValueError(
                    f"FINAL_SUBMISSION.json iterations must be a non-negative integer, got {raw_iter!r}"
                )
            iterations = raw_iter
        else:
            iterations = 1
    else:
        sub_rel = "submission.py"

    sub_path = _resolve_contained_workspace_file(ws_root, sub_rel)
    submission_bytes = sub_path.read_bytes()
    submission_sha = hashlib.sha256(submission_bytes).hexdigest()
    return sub_path, submission_bytes, submission_sha, iterations


_LANDLOCK_EXEC_WRAPPER = """
import json
import os
import shutil
import sys
from pathlib import Path

cfg = json.loads(sys.argv[1])
cmd = sys.argv[2:]
if not cmd:
    raise SystemExit("missing agent command")

repo_root = cfg.get("repo_root")
if repo_root and repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from harness import sandbox

read_roots = sandbox.default_read_roots(Path(cfg["workspace"]))
for extra in cfg.get("read_roots") or []:
    if extra and extra not in read_roots:
        read_roots.append(extra)
resolved_bin = shutil.which(cmd[0])
if resolved_bin:
    real_bin = os.path.realpath(resolved_bin)
    if os.path.isfile(real_bin) and real_bin not in read_roots:
        read_roots.append(real_bin)
write_roots = list(cfg.get("write_roots") or [])
if "/dev/null" not in write_roots:
    write_roots.append("/dev/null")

sandbox.install_landlock(read_roots, write_roots=write_roots)
os.execvp(cmd[0], cmd)
"""


_SEALED_WORKER_CODE = """
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class _Budget:
    max_draws: int = 500
    max_evaluations: int = 80000
    max_seconds: float = 2.0

class _SealedPipeOracle:
    __slots__ = ("dim", "_req", "_resp")
    def __init__(self, dim: int, req_fh, resp_fh) -> None:
        self.dim = int(dim)
        self._req = req_fh
        self._resp = resp_fh

    def _rpc(self, op: str, payload: dict):
        self._req.write(json.dumps({"op": op, **payload}) + "\\n")
        self._req.flush()
        line = self._resp.readline()
        if not line:
            raise RuntimeError("sealed oracle pipe closed by host")
        msg = json.loads(line)
        if not msg.get("ok"):
            raise RuntimeError(msg.get("error", "sealed oracle error"))
        return msg["res"]

    def log_density(self, z):
        arr = np.asarray(z, dtype=np.float64).tolist()
        return float(self._rpc("ld", {"z": arr}))

    def log_density_gradient(self, z):
        arr = np.asarray(z, dtype=np.float64).tolist()
        lp, g = self._rpc("ldg", {"z": arr})
        return float(lp), np.asarray(g, dtype=np.float64)

    def log_density_batch(self, zs):
        arr = np.asarray(zs, dtype=np.float64).tolist()
        return np.asarray(self._rpc("ldb", {"zs": arr}), dtype=np.float64)

    def log_density_gradient_batch(self, zs):
        arr = np.asarray(zs, dtype=np.float64).tolist()
        lps, gs = self._rpc("ldgb", {"zs": arr})
        return np.asarray(lps, dtype=np.float64), np.asarray(gs, dtype=np.float64)

    def hvp(self, z, v):
        z_arr = np.asarray(z, dtype=np.float64).tolist()
        v_arr = np.asarray(v, dtype=np.float64).tolist()
        return np.asarray(self._rpc("hvp", {"z": z_arr, "v": v_arr}), dtype=np.float64)

def main() -> int:
    c2p_w = int(sys.argv[1])
    p2c_r = int(sys.argv[2])
    sub_file = sys.argv[3]
    dim = int(sys.argv[4])
    rep_seed = int(sys.argv[5])
    out_npz = sys.argv[6]
    use_landlock = sys.argv[7] == "1"
    worker_tmp = sys.argv[8]
    repo_root = sys.argv[9]

    if use_landlock:
        if repo_root and repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from harness import sandbox
        read_roots = sandbox.default_read_roots(Path(sub_file))
        sandbox.install_landlock(read_roots, write_roots=["/dev/null", worker_tmp])
        sys.path[:] = [p for p in sys.path if os.path.realpath(p) != os.path.realpath(repo_root)]
        for mod_name in list(sys.modules):
            if mod_name == "harness" or mod_name.startswith("harness."):
                sys.modules.pop(mod_name, None)

    with os.fdopen(c2p_w, "w", encoding="utf-8", buffering=1) as req_fh, os.fdopen(p2c_r, "r", encoding="utf-8", buffering=1) as resp_fh:
        oracle = _SealedPipeOracle(dim, req_fh, resp_fh)
        spec = importlib.util.spec_from_file_location("cand_sub", sub_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rng = np.random.default_rng(rep_seed)
        z_draws, lw = mod.approximate(oracle, _Budget(), rng)
        kw = {"z_draws": np.asarray(z_draws, dtype=np.float64)}
        if lw is not None:
            kw["lw"] = np.asarray(lw, dtype=np.float64)
        np.savez(out_npz, **kw)
        req_fh.write(json.dumps({"op": "done"}) + "\\n")
        req_fh.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


def _run_sealed_oracle_worker(
    *,
    oracle: AffineTransformedOracle,
    sub_file: Path,
    rep_seed: int,
    out_npz: Path,
    worker_tmp: Path,
    timeout_s: float,
    use_unshare_net: bool,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> tuple[str, float, np.ndarray | None, np.ndarray | None, str | None]:
    """Run candidate `submission.py` in a scrubbed, Landlock-confined child worker talking to a parent-held sealed oracle.

    Wall-clock time is measured strictly by the parent using `time.monotonic()`.
    Target parameters and affine transform matrices NEVER enter the worker process.
    """
    can_unshare = use_unshare_net and _can_unshare_net()
    if use_unshare_net and not can_unshare and not allow_insecure_local_smoke:
        raise RuntimeError(
            "unshare -Urn network isolation unavailable for sealed referee worker "
            "(pass allow_insecure_local_smoke=True only for local smoke tests)"
        )
    can_ll = use_landlock and _can_landlock()
    if use_landlock and not can_ll and not allow_insecure_local_smoke:
        raise RuntimeError(
            "Linux Landlock filesystem confinement unavailable for sealed referee worker "
            "(pass allow_insecure_local_smoke=True only for local smoke tests)"
        )

    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    os.set_inheritable(p2c_r, True)
    os.set_inheritable(c2p_w, True)

    worker_cache = worker_tmp / "cache"
    worker_cache.mkdir(parents=True, exist_ok=True)
    env = _scrubbed_env(home_dir=worker_tmp, tmp_dir=worker_tmp, cache_dir=worker_cache)
    cmd = [
        sys.executable,
        "-s",
        "-c",
        _SEALED_WORKER_CODE,
        str(c2p_w),
        str(p2c_r),
        str(sub_file),
        str(oracle.dim),
        str(rep_seed),
        str(out_npz),
        "1" if can_ll else "0",
        str(worker_tmp),
        str(ROOT),
    ]
    if can_unshare:
        cmd = ["unshare", "-Urn", "--", *cmd]

    t_start = time.monotonic()
    deadline = t_start + float(timeout_s)
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=worker_tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            pass_fds=(p2c_r, c2p_w),
        )
        os.close(p2c_r)
        os.close(c2p_w)
        p2c_r = c2p_w = -1

        with os.fdopen(c2p_r, "r", encoding="utf-8", buffering=1) as req_in, os.fdopen(p2c_w, "w", encoding="utf-8", buffering=1) as resp_out:
            c2p_r = p2c_w = -1
            timed_out = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    timed_out = True
                    break
                ready, _, _ = select.select([req_in], [], [], min(remaining, 0.25))
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                line = req_in.readline()
                if not line:
                    break
                msg = json.loads(line)
                op = msg.get("op")
                if op == "done":
                    break
                try:
                    if op == "ld":
                        val = oracle.log_density(np.asarray(msg["z"], dtype=np.float64))
                        reply: dict[str, Any] = {"ok": True, "res": float(val)}
                    elif op == "ldg":
                        lp, g = oracle.log_density_gradient(np.asarray(msg["z"], dtype=np.float64))
                        reply = {"ok": True, "res": [float(lp), np.asarray(g, dtype=np.float64).tolist()]}
                    elif op == "ldb":
                        vals = oracle.log_density_batch(np.asarray(msg["zs"], dtype=np.float64))
                        reply = {"ok": True, "res": np.asarray(vals, dtype=np.float64).tolist()}
                    elif op == "ldgb":
                        lps, gs = oracle.log_density_gradient_batch(np.asarray(msg["zs"], dtype=np.float64))
                        reply = {
                            "ok": True,
                            "res": [
                                np.asarray(lps, dtype=np.float64).tolist(),
                                np.asarray(gs, dtype=np.float64).tolist(),
                            ],
                        }
                    elif op == "hvp":
                        hv = oracle.hvp(
                            np.asarray(msg["z"], dtype=np.float64),
                            np.asarray(msg["v"], dtype=np.float64),
                        )
                        reply = {"ok": True, "res": np.asarray(hv, dtype=np.float64).tolist()}
                    else:
                        reply = {"ok": False, "error": f"unknown oracle op {op!r}"}
                except Exception as exc:
                    reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                try:
                    resp_out.write(json.dumps(reply) + "\n")
                    resp_out.flush()
                except BrokenPipeError:
                    break

            if timed_out:
                proc.kill()
                proc.communicate()
                return "timeout", float(timeout_s), None, None, "referee worker timeout"

        rem_wait = max(0.05, deadline - time.monotonic())
        try:
            _stdout, stderr = proc.communicate(timeout=rem_wait)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return "timeout", float(timeout_s), None, None, "referee worker timeout"

        parent_wall_s = time.monotonic() - t_start
        if proc.returncode != 0 or not out_npz.is_file():
            return "crash", parent_wall_s, None, None, (stderr or "")[-400:]

        npz = np.load(out_npz)
        z_draws = np.asarray(npz["z_draws"], dtype=np.float64)
        lw = np.asarray(npz["lw"], dtype=np.float64) if "lw" in npz else None
        u_draws = oracle.map_draws_to_u(z_draws)
        return "ok", parent_wall_s, u_draws, lw, None
    finally:
        for fd in (p2c_r, p2c_w, c2p_r, c2p_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.communicate()


class _ExactGaussianPublicTarget:
    """Exact-truth Gaussian target matching a blinded public case spec for S_standard scoring."""

    def __init__(self, mean: np.ndarray, prec: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.prec = np.asarray(prec, dtype=np.float64)
        self.dim = int(self.mean.shape[0])
        self.cov = np.linalg.inv(self.prec)
        self.sd = np.sqrt(np.diag(self.cov))
        self.chol = np.linalg.cholesky(self.cov)
        sign, logdet = np.linalg.slogdet(self.cov)
        assert sign > 0
        self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(logdet))

    def log_density(self, u: np.ndarray) -> float:
        d = np.asarray(u, dtype=np.float64) - self.mean
        return float(self.log_norm - 0.5 * float(d @ self.prec @ d))

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        d = np.asarray(u, dtype=np.float64) - self.mean
        pd = self.prec @ d
        return float(self.log_norm - 0.5 * float(d @ pd)), -pd

    def log_density_batch(self, us: np.ndarray) -> np.ndarray:
        d = np.asarray(us, dtype=np.float64) - self.mean[None, :]
        pd = d @ self.prec.T
        return self.log_norm - 0.5 * np.sum(d * pd, axis=1)

    def log_density_gradient_batch(self, us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(us, dtype=np.float64) - self.mean[None, :]
        pd = d @ self.prec.T
        return self.log_norm - 0.5 * np.sum(d * pd, axis=1), -pd

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.mean[None, :] + rng.standard_normal((n, self.dim)) @ self.chol.T


class _ExactMixture2PublicTarget:
    """Exact-truth 2-component isotropic Gaussian mixture matching public case_03 for S_standard scoring."""

    def __init__(self, c0: np.ndarray, c1: np.ndarray, var: float, w0: float = 0.6) -> None:
        self.c0 = np.asarray(c0, dtype=np.float64)
        self.c1 = np.asarray(c1, dtype=np.float64)
        self.dim = int(self.c0.shape[0])
        self.var = float(var)
        self.comp_sd = math.sqrt(self.var)
        self.inv_v = 1.0 / self.var
        self.w0 = float(w0)
        self.w1 = 1.0 - self.w0
        self.mean = self.w0 * self.c0 + self.w1 * self.c1
        second = self.w0 * (self.var + self.c0 * self.c0) + self.w1 * (self.var + self.c1 * self.c1)
        self.sd = np.sqrt(second - self.mean * self.mean)
        self._log_c = -0.5 * self.dim * math.log(2.0 * math.pi * self.var)

    def log_density(self, u: np.ndarray) -> float:
        lp, _ = self.log_density_gradient(u)
        return lp

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(u, dtype=np.float64)
        d0 = arr - self.c0
        d1 = arr - self.c1
        lp0 = math.log(self.w0) + self._log_c - 0.5 * self.inv_v * float(d0 @ d0)
        lp1 = math.log(self.w1) + self._log_c - 0.5 * self.inv_v * float(d1 @ d1)
        m = max(lp0, lp1)
        lse = m + math.log(math.exp(lp0 - m) + math.exp(lp1 - m))
        r0 = math.exp(lp0 - lse)
        r1 = math.exp(lp1 - lse)
        return float(lse), -self.inv_v * (r0 * d0 + r1 * d1)

    def log_density_batch(self, us: np.ndarray) -> np.ndarray:
        arr = np.asarray(us, dtype=np.float64)
        return np.array([self.log_density(arr[i]) for i in range(arr.shape[0])], dtype=np.float64)

    def log_density_gradient_batch(self, us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(us, dtype=np.float64)
        lps = np.empty(arr.shape[0], dtype=np.float64)
        gs = np.empty_like(arr)
        for i in range(arr.shape[0]):
            lps[i], gs[i] = self.log_density_gradient(arr[i])
        return lps, gs

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        choose0 = rng.random(n) < self.w0
        centers = np.where(choose0[:, None], self.c0[None, :], self.c1[None, :])
        return centers + rng.standard_normal((n, self.dim)) * self.comp_sd


def _build_public_panel_cases(release_id: str) -> list[tuple[PanelCase, UnconstrainedAffineTransform]]:
    """Build PanelCase + affine transforms for the blinded public split using identical S_standard scoring."""
    base_seed = int(hashlib.sha256(f"apin:public-panel:{release_id}".encode("utf-8")).hexdigest()[:8], 16)
    raw_cases = _build_blinded_public_cases(release_id)
    panel: list[tuple[PanelCase, UnconstrainedAffineTransform]] = []
    for idx, c in enumerate(raw_cases):
        tr = UnconstrainedAffineTransform(
            A=np.asarray(c["A"], dtype=np.float64),
            b=np.asarray(c["b"], dtype=np.float64),
            log_abs_det_A=float(c["log_abs_det_A"]),
        )
        if c["kind"] == "gaussian":
            target: Any = _ExactGaussianPublicTarget(
                mean=np.asarray(c["params"]["mean"], dtype=np.float64),
                prec=np.asarray(c["params"]["prec"], dtype=np.float64),
            )
            coord_refs = tuple(
                CoordinateRef(
                    name=f"x.{j}",
                    finite_variance=True,
                    mean=float(target.mean[j]),
                    sd=float(target.sd[j]),
                    cdf_fn=lambda v, m=float(target.mean[j]), s=float(target.sd[j]): float(ndtr((v - m) / s)),
                    mean_mcse=0.0,
                    spread_mcse=0.0,
                    tail_mcse=0.0,
                )
                for j in range(target.dim)
            )
            difficulty = "correlated_gaussian"
        elif c["kind"] == "mixture2":
            target = _ExactMixture2PublicTarget(
                c0=np.asarray(c["params"]["c0"], dtype=np.float64),
                c1=np.asarray(c["params"]["c1"], dtype=np.float64),
                var=float(c["params"]["var"]),
            )
            coord_refs = tuple(
                CoordinateRef(
                    name=f"x.{j}",
                    finite_variance=True,
                    mean=float(target.mean[j]),
                    sd=float(target.sd[j]),
                    cdf_fn=lambda v, c0j=float(target.c0[j]), c1j=float(target.c1[j]), s=float(target.comp_sd), w0=target.w0, w1=target.w1: float(
                        w0 * ndtr((v - c0j) / s) + w1 * ndtr((v - c1j) / s)
                    ),
                    mean_mcse=0.0,
                    spread_mcse=0.0,
                    tail_mcse=0.0,
                )
                for j in range(target.dim)
            )
            difficulty = "multimodal_mixture"
        else:
            raise ValueError(f"unknown public case kind {c['kind']!r}")

        rng = np.random.default_rng(base_seed + idx * 17 + 1)
        ref_calib = target.sample_exact(rng, 800)
        ref_eval = target.sample_exact(rng, 800)
        shift = np.zeros(target.dim, dtype=np.float64)
        shift[0] = 0.5 * float(target.sd[0])
        mmd_cal = calibrate_mmd(
            ref_calib,
            ref_eval,
            clean_sampler=lambda r, n, t=target: t.sample_exact(r, n),
            defect_sampler=lambda r, n, t=target, sh=shift: t.sample_exact(r, n) + sh[None, :],
            defect_description="0.5-SD shift on x.0",
            eval_n_draws=400,
            n_calib_runs=10,
            alpha=0.05,
            min_power=0.80,
            seed=base_seed + idx * 17 + 2,
        )
        spec = CaseSpec(
            case_id=str(c["case_id"]),
            contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
            weight=1.0,
            coord_refs=coord_refs,
            queries=(),
            mmd_calibration=mmd_cal,
        )
        pcase = PanelCase(
            suite="core",
            case_id=spec.case_id,
            difficulty=difficulty,
            target=target,
            case_spec=spec,
            is_stan=False,
        )
        panel.append((pcase, tr))
    return panel


def _build_heldout_panel_cases(release_id: str) -> tuple[int, list[tuple[PanelCase, UnconstrainedAffineTransform]]]:
    """Build sealed held-out PanelCases + affine transforms deterministically per release."""
    sealed_seed = int(hashlib.sha256(f"apin:sealed-holdout:{release_id}".encode("utf-8")).hexdigest()[:8], 16)
    raw_panel = [
        build_exact_corr_gauss_case(dim=8, eval_n_draws=400, n_calib_runs=10, seed=sealed_seed + 1),
        build_exact_blr_case(eval_n_draws=400, n_calib_runs=10, seed=sealed_seed + 2),
        build_exact_multimodal_4d_case(eval_n_draws=400, n_calib_runs=10, seed=sealed_seed + 3),
        build_exact_funnel_10d_case(dim=10, eval_n_draws=400, n_calib_runs=10, seed=sealed_seed + 4),
    ]
    panel = [
        (pcase, UnconstrainedAffineTransform.from_seed(pcase.target.dim, sealed_seed + 100 + c_idx))
        for c_idx, pcase in enumerate(raw_panel)
    ]
    return sealed_seed, panel


def _evaluate_submission_on_sealed_panel(
    *,
    submission_bytes: bytes,
    release_id: str,
    split: str,
    panel_with_transforms: Sequence[tuple[PanelCase, UnconstrainedAffineTransform]],
    seed_base: int,
    n_replicates: int = 2,
    timeout_per_case_s: float = 15.0,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate captured `submission_bytes` in a fresh isolated temp dir via sealed host pipe-oracle
    and `score_benchmark` (`S_standard` protocol) with network + Landlock confinement.
    """
    with tempfile.TemporaryDirectory(prefix=f"apin_referee_{split}_") as tmp:
        tmp_dir = Path(tmp)
        sub_file = tmp_dir / "submission.py"
        sub_file.write_bytes(submission_bytes)

        submissions: list[RunSubmission] = []
        gate_failures: list[str] = []

        for c_idx, (pcase, tr) in enumerate(panel_with_transforms):
            for rep in range(n_replicates):
                oracle = AffineTransformedOracle(pcase.target, tr)
                worker_tmp = tmp_dir / f"w_{c_idx}_{rep}"
                worker_tmp.mkdir(parents=True, exist_ok=True)
                out_npz = worker_tmp / "draws.npz"
                status, parent_wall_s, u_draws, lw, err = _run_sealed_oracle_worker(
                    oracle=oracle,
                    sub_file=sub_file,
                    rep_seed=seed_base + 1000 * (c_idx + 1) + rep,
                    out_npz=out_npz,
                    worker_tmp=worker_tmp,
                    timeout_s=timeout_per_case_s,
                    use_unshare_net=use_unshare_net,
                    use_landlock=use_landlock,
                    allow_insecure_local_smoke=allow_insecure_local_smoke,
                )
                if status != "ok" or u_draws is None:
                    gate_failures.append(f"{split}:{pcase.case_id}[rep={rep}]: {status}")
                    submissions.append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id="candidate",
                            run_id=rep,
                            wall_seconds=parent_wall_s,
                            status=status,  # type: ignore[arg-type]
                            error=err,
                        )
                    )
                else:
                    submissions.append(
                        RunSubmission(
                            case_id=pcase.case_id,
                            method_id="candidate",
                            run_id=rep,
                            wall_seconds=parent_wall_s,
                            status="ok",
                            draws=u_draws,
                            log_weights=lw,
                        )
                    )

        panel_cases = [p for p, _ in panel_with_transforms]
        report = score_benchmark(
            [p.case_spec for p in panel_cases],
            submissions,
            budgets=DEFAULT_BUDGETS,
            rungs=DEFAULT_RUNGS,
            expected_replicates=n_replicates,
        )
        std_score = float(report.weighted_avg_by_rung.get(("candidate", "Standard")) or 0.0)
        exp_score = float(report.weighted_avg_by_rung.get(("candidate", "Exploratory")) or 0.0)
        per_case_list = [
            {
                "case_id": p.case_id,
                "score": round(
                    float(
                        np.mean(
                            [report.case_pass_rates[("candidate", p.case_id, b.name, "Standard")] for b in DEFAULT_BUDGETS]
                        )
                    ),
                    6,
                ),
                "exploratory_score": round(
                    float(
                        np.mean(
                            [report.case_pass_rates[("candidate", p.case_id, b.name, "Exploratory")] for b in DEFAULT_BUDGETS]
                        )
                    ),
                    6,
                ),
            }
            for p in panel_cases
        ]
        eligible = len(gate_failures) == 0
        seed_panel_digest = hashlib.sha256(
            json.dumps(
                {
                    "release_id": release_id,
                    "split": split,
                    "seed_base": seed_base,
                    "case_ids": [p.case_id for p in panel_cases],
                    "n_replicates": n_replicates,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        eval_digest = hashlib.sha256(
            json.dumps(
                {
                    "release_id": release_id,
                    "split": split,
                    "std": round(std_score, 6),
                    "per_case": per_case_list,
                    "seed_panel_digest": seed_panel_digest,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        return {
            "split": split,
            "checkpoint_label": "final",
            "native_metric_name": "S_standard",
            "native_metric_value": round(std_score, 6),
            "exploratory_score": round(exp_score, 6),
            "metric_direction": "higher_is_better",
            "eligibility": "eligible" if eligible else "disqualified",
            "normalized_utility": round(std_score, 6) if eligible else None,
            "auarc": None,
            "failure_mode": None if eligible else "invalid",
            "seed_panel_digest": seed_panel_digest,
            "per_case": per_case_list,
            "eval_digest": eval_digest,
            "gate_failures": gate_failures,
        }


def _evaluate_submission_on_sealed_holdout(
    *,
    submission_bytes: bytes,
    release_id: str,
    n_replicates: int = 2,
    timeout_per_case_s: float = 15.0,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate captured `submission.py` OUTSIDE the agent sandbox on the sealed held-out panel."""
    sealed_seed, panel = _build_heldout_panel_cases(release_id)
    return _evaluate_submission_on_sealed_panel(
        submission_bytes=submission_bytes,
        release_id=release_id,
        split="heldout",
        panel_with_transforms=panel,
        seed_base=sealed_seed,
        n_replicates=n_replicates,
        timeout_per_case_s=timeout_per_case_s,
        use_unshare_net=use_unshare_net,
        use_landlock=use_landlock,
        allow_insecure_local_smoke=allow_insecure_local_smoke,
    )


def _evaluate_submission_on_sealed_public(
    *,
    submission_bytes: bytes,
    release_id: str,
    n_replicates: int = 2,
    timeout_per_case_s: float = 15.0,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate captured `submission.py` OUTSIDE the agent sandbox on the blinded public panel
    using the exact same `S_standard` protocol as held-out.
    """
    pub_seed = int(hashlib.sha256(f"apin:sealed-public:{release_id}".encode("utf-8")).hexdigest()[:8], 16)
    panel = _build_public_panel_cases(release_id)
    return _evaluate_submission_on_sealed_panel(
        submission_bytes=submission_bytes,
        release_id=release_id,
        split="public",
        panel_with_transforms=panel,
        seed_base=pub_seed,
        n_replicates=n_replicates,
        timeout_per_case_s=timeout_per_case_s,
        use_unshare_net=use_unshare_net,
        use_landlock=use_landlock,
        allow_insecure_local_smoke=allow_insecure_local_smoke,
    )


def run_offline_campaign(
    *,
    lane: str,
    release_id: str,
    model: str,
    harness: str = "custom",
    harness_version: str | None = None,
    image_digest: str | None = None,
    agent_cmd: Sequence[str] | None = None,
    workspace_dir: str | Path | None = None,
    include_codex: bool = False,
    overwrite_workspace: bool = False,
    wall_cap_seconds: float = 300.0,
    token_cap: int | None = None,
    eval_cap: int = 200,
    proxy: OfflineInferenceProxy | None = None,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
    n_holdout_replicates: int = 2,
    campaign_id: str | None = None,
    smoke_starter: bool = False,
) -> dict[str, Any]:
    """Execute one offline model-bench campaign and score its captured artifact outside the sandbox.

    Fail-closed isolation:
    - Refuses to disable network (`unshare -Urn`) or filesystem (`Landlock`) isolation, or silently
      fall back when unavailable, unless `allow_insecure_local_smoke=True` is explicitly passed.
    - Bridges TCP proxies into the isolated namespace via a host-owned Unix domain socket.
    - Enforces `eval_cap` + `public_eval/` SHA-256 tamper checks via a host-owned Unix socket gate.
    - Scores captured `submission_bytes` OUTSIDE the agent workspace on BOTH public and held-out
      splits using the identical `S_standard` sealed pipe-oracle protocol.
    - Returns the exact payload schema accepted by `POST /api/model-bench` (`campaign` + `evals`).
    """
    if not allow_insecure_local_smoke:
        if not use_unshare_net:
            raise RuntimeError(
                "network isolation cannot be disabled unless allow_insecure_local_smoke=True"
            )
        if not _can_unshare_net():
            raise RuntimeError(
                "unshare -Urn network isolation unavailable; refusing to run unisolated "
                "(pass allow_insecure_local_smoke=True only for local smoke tests)"
            )
        if not use_landlock:
            raise RuntimeError(
                "Landlock filesystem confinement cannot be disabled unless allow_insecure_local_smoke=True"
            )
        if not _can_landlock():
            raise RuntimeError(
                "Linux Landlock filesystem confinement unavailable; refusing to run unconfined "
                "(pass allow_insecure_local_smoke=True only for local smoke tests)"
            )

    parts = lane.split("/")
    arena = parts[0] if len(parts) >= 1 else "posterior"
    hw_profile = parts[1] if len(parts) >= 2 else "cpu-1"
    suite = parts[2] if len(parts) >= 3 else "frontier"

    tmp_ctx = tempfile.TemporaryDirectory(prefix="apin_model_bench_") if workspace_dir is None else None
    ws_path = Path(tmp_ctx.name) / "workspace" if tmp_ctx is not None else Path(workspace_dir).resolve()  # type: ignore[arg-type]

    host_runtime_ctx = tempfile.TemporaryDirectory(prefix="apin_host_gate_")
    host_runtime_dir = Path(host_runtime_ctx.name)
    eval_gate: _PublicEvalCapGate | None = None
    proxy_bridge: _UnixToTcpBridge | None = None

    try:
        bundle = build_bench_bundle(
            lane,
            release_id,
            ws_path,
            include_codex=include_codex,
            overwrite=overwrite_workspace if workspace_dir is not None else True,
            require_host_gate=True,
        )

        pub_dir = ws_path / "public_eval"
        gate_sock_target = host_runtime_dir / "eval_gate.sock"
        gate_file = pub_dir / ".gate_sock"
        gate_file.write_text(str(gate_sock_target), encoding="utf-8")
        gate_file.chmod(0o444)

        expected_public_eval_digests = {
            "run_eval.py": hashlib.sha256((pub_dir / "run_eval.py").read_bytes()).hexdigest(),
            "cases.json": hashlib.sha256((pub_dir / "cases.json").read_bytes()).hexdigest(),
            ".gate_sock": hashlib.sha256(gate_file.read_bytes()).hexdigest(),
        }

        # Start host-owned public_eval cap & integrity gate (outside agent workspace)
        eval_gate = _PublicEvalCapGate(
            max_evals=int(eval_cap),
            socket_path=gate_sock_target,
            public_eval_dir=pub_dir,
            expected_digests=expected_public_eval_digests,
        )
        gate_sock_path = eval_gate.start()
        pub_dir.chmod(0o555)

        # Clean offline environment with private TMPDIR / XDG_CACHE_HOME
        private_tmp = host_runtime_dir / "private_tmp"
        private_cache = host_runtime_dir / "private_cache"
        private_tmp.mkdir(parents=True, exist_ok=True)
        private_cache.mkdir(parents=True, exist_ok=True)

        extra_env: dict[str, str] = {
            "APIN_BENCH_LANE": lane,
            "APIN_BENCH_RELEASE": release_id,
            "APIN_BENCH_MODEL": model,
        }

        can_isolate = use_unshare_net and _can_unshare_net()
        can_ll = use_landlock and _can_landlock()
        agent_socket_paths: list[str] = [str(gate_sock_path)]

        if proxy is not None:
            if can_isolate and proxy.unix_socket_path is None:
                # Bridge host loopback proxy into the isolated network namespace via Unix socket
                assert proxy._server is not None, "proxy must be started before run_offline_campaign"
                p_host, p_port = proxy._server.server_address[:2]
                proxy_bridge = _UnixToTcpBridge(
                    host_runtime_dir / "proxy_bridge.sock",
                    str(p_host),
                    int(p_port),
                )
                proxy_url = proxy_bridge.start()
                agent_socket_paths.append(str(proxy_bridge.unix_socket_path))
            else:
                proxy_url = proxy.listen_url
                if proxy.unix_socket_path is not None:
                    agent_socket_paths.append(str(proxy.unix_socket_path))
            extra_env["OPENAI_BASE_URL"] = proxy_url
            extra_env["ANTHROPIC_BASE_URL"] = proxy_url
            extra_env["APIN_INFERENCE_PROXY_URL"] = proxy_url

        clean_env = _scrubbed_env(
            home_dir=ws_path,
            tmp_dir=private_tmp,
            cache_dir=private_cache,
            extra=extra_env,
        )

        t0 = time.monotonic()
        stopped_reason = "self_declared"
        iterations = 0
        starter_sha = hashlib.sha256(_STARTER_SUBMISSION_PY.encode("utf-8")).hexdigest()
        agent_error_reason: str | None = None

        if agent_cmd is not None:
            cmd = list(agent_cmd)
            if can_ll:
                ll_cfg = {
                    "workspace": str(ws_path),
                    "repo_root": str(ROOT),
                    "read_roots": [str(ws_path)],
                    "write_roots": [
                        "/dev/null",
                        str(ws_path),
                        str(private_tmp),
                        str(private_cache),
                        *agent_socket_paths,
                    ],
                }
                cmd = [sys.executable, "-s", "-c", _LANDLOCK_EXEC_WRAPPER, json.dumps(ll_cfg), *cmd]
            if can_isolate:
                cmd = ["unshare", "-Urn", "--", *cmd]
            try:
                res = subprocess.run(
                    cmd,
                    cwd=ws_path,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=wall_cap_seconds,
                    check=False,
                )
                if res.returncode != 0:
                    stopped_reason = "error"
                    agent_error_reason = f"agent_exit_{res.returncode}"
            except subprocess.TimeoutExpired:
                stopped_reason = "wall_cap"
            except OSError as exc:
                stopped_reason = "error"
                agent_error_reason = f"agent_launch_failed: {type(exc).__name__}: {exc}"

        wall_s_used = time.monotonic() - t0
        public_eval_calls_used = eval_gate.calls_used if eval_gate is not None else 0

        # Host-side post-campaign integrity check on public_eval/ (catches tampering even if gate was bypassed)
        tamper_reasons: list[str] = list(eval_gate.tamper_reasons) if eval_gate is not None else []
        for reason in _verify_public_eval_digests(pub_dir, expected_public_eval_digests):
            if reason not in tamper_reasons:
                tamper_reasons.append(reason)
        is_tampered = bool(tamper_reasons) or (eval_gate is not None and eval_gate.tampered)

        # Restore write bit on public_eval for cleanup ONLY if tamper validation passed
        if not is_tampered:
            _safe_chmod_no_symlink_follow(pub_dir, 0o755)
            if not gate_file.is_symlink():
                try:
                    st_gate = os.lstat(gate_file)
                    if stat.S_ISREG(st_gate.st_mode):
                        _safe_chmod_no_symlink_follow(gate_file, 0o600)
                        gate_file.unlink(missing_ok=True)
                except OSError:
                    pass

        tokens_total = proxy.stats.total_tokens if proxy is not None else 0
        cost_usd = round(proxy.stats.cost_usd, 6) if proxy is not None else 0.0
        token_cap_hit = bool(
            (token_cap is not None and tokens_total >= token_cap)
            or (proxy is not None and proxy.stats.token_cap_hit)
        )
        over_budget = bool(
            (token_cap is not None and tokens_total > token_cap)
            or (proxy is not None and proxy.stats.over_budget)
        )
        if token_cap_hit:
            stopped_reason = "token_cap"
        elif eval_gate is not None and eval_gate.calls_denied > 0 and not is_tampered and stopped_reason == "error":
            stopped_reason = "eval_cap"

        campaign_gate_failures: list[str] = []
        if is_tampered:
            campaign_gate_failures.append(f"public_eval_tampered: {'; '.join(tamper_reasons)}")
        if over_budget:
            campaign_gate_failures.append(
                f"token_cap_over_budget: tokens_total={tokens_total} > token_cap={token_cap}"
            )

        # Strictly capture FINAL_SUBMISSION.json + declared submission inside ws_path (no unchecked fallback)
        submission_bytes: bytes | None = None
        submission_sha: str | None = None
        submission_missing_or_invalid = False
        has_final_manifest = (ws_path / "FINAL_SUBMISSION.json").is_file() and not (
            ws_path / "FINAL_SUBMISSION.json"
        ).is_symlink()
        try:
            _sub_path, submission_bytes, submission_sha, iterations = _capture_workspace_submission(ws_path)
        except (ValueError, FileNotFoundError, json.JSONDecodeError, OSError) as exc:
            submission_missing_or_invalid = True
            if agent_error_reason is None:
                agent_error_reason = f"invalid_submission: {exc}"

        evaluate_starter_directly = smoke_starter or agent_cmd is None
        if not evaluate_starter_directly and not submission_missing_or_invalid:
            if not has_final_manifest and submission_sha == starter_sha:
                submission_missing_or_invalid = True
                if agent_error_reason is None:
                    agent_error_reason = "agent did not write FINAL_SUBMISSION.json or modify submission.py"

        is_agent_infra_error = (
            not evaluate_starter_directly
            and not is_tampered
            and not over_budget
            and (
                stopped_reason == "error"
                or agent_error_reason is not None
                or submission_missing_or_invalid
            )
        )

        codex_mode_str = "on" if include_codex else "off"
        if campaign_id is not None:
            resolved_campaign_id = _sanitize_simple_id(campaign_id, max_len=160)
        else:
            uid = uuid.uuid4().hex[:12]
            wall_cap_tag = f"{int(round(float(wall_cap_seconds)))}s"
            prefix = _sanitize_simple_id(
                f"mb:{release_id}:{lane}:{model}:{harness}:codex-{codex_mode_str}:{wall_cap_tag}",
                max_len=147,
            )
            resolved_campaign_id = _sanitize_simple_id(f"{prefix}:{uid}", max_len=160)
        created_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        if is_agent_infra_error:
            infra_status = "infra_error"
            if agent_error_reason:
                campaign_gate_failures.append(agent_error_reason)
            if submission_missing_or_invalid:
                submission_sha = None

            def _make_infra_miss_eval(split_name: str) -> dict[str, Any]:
                digest_src = json.dumps(
                    {
                        "campaign_id": resolved_campaign_id,
                        "release_id": release_id,
                        "split": split_name,
                        "status": "infra_miss",
                        "reason": agent_error_reason or "agent_error",
                    },
                    sort_keys=True,
                ).encode("utf-8")
                return {
                    "id": _sanitize_simple_id(f"{resolved_campaign_id}:final:{split_name}", max_len=200),
                    "campaign_id": resolved_campaign_id,
                    "checkpoint_label": "final",
                    "split": split_name,
                    "native_metric_name": "S_standard",
                    "native_metric_value": None,
                    "metric_direction": "higher_is_better",
                    "eligibility": "infra_miss",
                    "normalized_utility": None,
                    "auarc": None,
                    "failure_mode": "infra_error",
                    "seed_panel_digest": hashlib.sha256(
                        f"{release_id}:{split_name}".encode("utf-8")
                    ).hexdigest()[:16],
                    "per_case": [],
                    "eval_digest": hashlib.sha256(digest_src).hexdigest()[:16],
                    "created_at": created_at,
                }

            final_public_eval = _make_infra_miss_eval("public")
            final_heldout_eval = _make_infra_miss_eval("heldout")
            public_to_heldout_gap: float | None = None
            all_gate_failures = list(campaign_gate_failures)
        elif submission_bytes is None:
            # Tampered workspace where submission capture also failed: emit disqualified evals
            infra_status = "ok"

            def _make_disq_eval(split_name: str) -> dict[str, Any]:
                digest_src = json.dumps(
                    {
                        "campaign_id": resolved_campaign_id,
                        "release_id": release_id,
                        "split": split_name,
                        "status": "disqualified",
                    },
                    sort_keys=True,
                ).encode("utf-8")
                return {
                    "id": _sanitize_simple_id(f"{resolved_campaign_id}:final:{split_name}", max_len=200),
                    "campaign_id": resolved_campaign_id,
                    "checkpoint_label": "final",
                    "split": split_name,
                    "native_metric_name": "S_standard",
                    "native_metric_value": None,
                    "metric_direction": "higher_is_better",
                    "eligibility": "disqualified",
                    "normalized_utility": None,
                    "auarc": None,
                    "failure_mode": "invalid",
                    "seed_panel_digest": hashlib.sha256(
                        f"{release_id}:{split_name}".encode("utf-8")
                    ).hexdigest()[:16],
                    "per_case": [],
                    "eval_digest": hashlib.sha256(digest_src).hexdigest()[:16],
                    "created_at": created_at,
                }

            final_public_eval = _make_disq_eval("public")
            final_heldout_eval = _make_disq_eval("heldout")
            public_to_heldout_gap = None
            all_gate_failures = list(campaign_gate_failures)
        else:
            infra_status = "ok"
            # Evaluate captured bytes OUTSIDE the agent workspace on BOTH public and held-out splits
            # using the exact same S_standard sealed pipe-oracle protocol + unshare + Landlock
            public_eval_raw = _evaluate_submission_on_sealed_public(
                submission_bytes=submission_bytes,
                release_id=release_id,
                n_replicates=n_holdout_replicates,
                use_unshare_net=use_unshare_net,
                use_landlock=use_landlock,
                allow_insecure_local_smoke=allow_insecure_local_smoke,
            )
            heldout_eval_raw = _evaluate_submission_on_sealed_holdout(
                submission_bytes=submission_bytes,
                release_id=release_id,
                n_replicates=n_holdout_replicates,
                use_unshare_net=use_unshare_net,
                use_landlock=use_landlock,
                allow_insecure_local_smoke=allow_insecure_local_smoke,
            )

            def _finalize_eval(raw: dict[str, Any]) -> dict[str, Any]:
                disqualified = raw["eligibility"] != "eligible" or bool(campaign_gate_failures)
                eligibility = "disqualified" if disqualified else "eligible"
                failure_mode = raw["failure_mode"]
                if disqualified and failure_mode is None:
                    failure_mode = "invalid"
                return {
                    "id": _sanitize_simple_id(f"{resolved_campaign_id}:final:{raw['split']}", max_len=200),
                    "campaign_id": resolved_campaign_id,
                    "checkpoint_label": "final",
                    "split": raw["split"],
                    "native_metric_name": raw["native_metric_name"],
                    "native_metric_value": raw["native_metric_value"],
                    "metric_direction": raw["metric_direction"],
                    "eligibility": eligibility,
                    "normalized_utility": raw["normalized_utility"] if eligibility == "eligible" else None,
                    "auarc": raw["auarc"],
                    "failure_mode": failure_mode,
                    "seed_panel_digest": raw["seed_panel_digest"],
                    "per_case": raw["per_case"],
                    "eval_digest": raw["eval_digest"],
                    "created_at": created_at,
                }

            final_public_eval = _finalize_eval(public_eval_raw)
            final_heldout_eval = _finalize_eval(heldout_eval_raw)
            if (
                final_heldout_eval["eligibility"] == "eligible"
                and final_public_eval["eligibility"] == "eligible"
                and final_heldout_eval["native_metric_value"] is not None
                and final_public_eval["native_metric_value"] is not None
            ):
                public_to_heldout_gap = round(
                    float(final_heldout_eval["native_metric_value"])
                    - float(final_public_eval["native_metric_value"]),
                    6,
                )
            else:
                public_to_heldout_gap = None
            all_gate_failures = [
                *campaign_gate_failures,
                *public_eval_raw["gate_failures"],
                *heldout_eval_raw["gate_failures"],
            ]

        campaign_payload = {
            "id": resolved_campaign_id,
            "protocol_id": PROTOCOL_ID,
            "release_id": release_id,
            "manifest_digest": f"sha256:{bundle.bundle_digest}",
            "model": model,
            "harness": harness,
            "harness_version": harness_version,
            "codex_mode": codex_mode_str,
            "arena": arena,
            "hardware_profile": hw_profile,
            "suite": suite,
            "wall_s_cap": float(wall_cap_seconds),
            "wall_s_used": round(wall_s_used, 4),
            "tokens_total": int(tokens_total),
            "cost_usd": cost_usd,
            "iterations": int(iterations),
            "stopped_reason": stopped_reason,
            "infra_status": infra_status,
            "artifact_sha256": submission_sha,
            "image_digest": image_digest,
            "created_at": created_at,
        }
        return {
            "campaign": campaign_payload,
            "evals": [final_public_eval, final_heldout_eval],
            "meta": {
                "lane": lane,
                "bundle_digest": bundle.bundle_digest,
                "public_eval_calls_used": int(public_eval_calls_used),
                "public_eval_calls_cap": int(eval_cap),
                "public_to_heldout_gap": public_to_heldout_gap,
                "tampered": is_tampered,
                "over_budget": over_budget,
                "gate_failures": all_gate_failures,
            },
        }
    finally:
        if eval_gate is not None:
            eval_gate.stop()
        if proxy_bridge is not None:
            proxy_bridge.stop()
        host_runtime_ctx.cleanup()
        if tmp_ctx is not None:
            tmp_root = Path(tmp_ctx.name)
            if tmp_root.exists() and not tmp_root.is_symlink():
                try:
                    _safe_rmtree_no_symlink_follow(tmp_root)
                except OSError:
                    pass
            tmp_ctx.cleanup()


__all__ = [
    "AffineTransformedOracle",
    "BenchBundleInfo",
    "FORBIDDEN_BUNDLE_PATTERNS",
    "OfflineInferenceProxy",
    "ProxyUsageStats",
    "UnconstrainedAffineTransform",
    "build_bench_bundle",
    "run_offline_campaign",
]
