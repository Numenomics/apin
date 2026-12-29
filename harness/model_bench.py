"""Archived / Deprecated Offline Model Autoresearch Benchmark Harness (`apin model-bench`).

.. deprecated::
    Active posterior scoring and verification are now unified in
    ``apin_eval.frontier_eval.evaluate_frontier_submission`` (via ``apin bench`` /
    ``apin submit``) and ``apin_eval.referee_v2`` (``RefereeV2``). Use
    ``evaluate_posterior_via_frontier(...)`` below rather than adding new scoring logic
    here. This module retains ``UnconstrainedAffineTransform``,
    ``AffineTransformedOracle``, sandbox probes, and historical offline campaign replay
    fixtures strictly for backward compatibility and reproducibility.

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
import secrets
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
import zipfile
import zlib
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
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
MODEL_BENCH_DEPRECATED = True
_SIMPLE_ID_INVALID_RE = re.compile(r"[^A-Za-z0-9_.:-]")


def evaluate_posterior_via_frontier(
    submission: str | os.PathLike[str] | bytes,
    *,
    suite: str = "frontier_v08_fast",
    salted: bool = True,
    salt: str | None = None,
    n_replicates: int = 10,
    timeout_s: float = 15.0,
    strict_sandbox: bool = True,
    panel_seed: int = 3200,
) -> dict[str, Any]:
    """Delegate active posterior scoring to the canonical ``apin_eval.frontier_eval`` harness.

    Preferred replacement for legacy ``model_bench`` posterior scoring so all Frontier
    and v0.8 boards share one affine-transformed broker + ``RefereeV2`` scorer.
    """
    from apin_eval.frontier_eval import evaluate_frontier_submission

    return evaluate_frontier_submission(
        submission,
        suite=suite,
        salted=salted,
        salt=salt,
        n_replicates=n_replicates,
        timeout_s=timeout_s,
        strict_sandbox=strict_sandbox,
        panel_seed=panel_seed,
    )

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

MODEL_BENCH_BUDGET_TIERS: dict[str, dict[str, Any]] = {
    "quick": {
        "wall_cap_seconds": 900.0,
        "eval_cap": 120,
        "max_continuation_turns": 3,
        "min_budget_utilization": 0.50,
    },
    "standard": {
        "wall_cap_seconds": 14400.0,
        "eval_cap": 800,
        "max_continuation_turns": 24,
        "min_budget_utilization": 0.75,
    },
    "marathon": {
        "wall_cap_seconds": 86400.0,
        "eval_cap": 3000,
        "max_continuation_turns": 96,
        "min_budget_utilization": 0.80,
    },
}


def resolve_budget_tier_config(
    *,
    budget_tier: str | None = None,
    wall_cap_seconds: float | None = None,
    eval_cap: int | None = None,
    max_continuation_turns: int | None = None,
    min_budget_utilization: float | None = None,
) -> dict[str, Any]:
    """Resolve effective campaign budget settings from an optional tier plus explicit overrides."""
    if budget_tier is not None:
        if budget_tier not in MODEL_BENCH_BUDGET_TIERS:
            valid = ", ".join(sorted(MODEL_BENCH_BUDGET_TIERS))
            raise ValueError(f"unknown budget_tier {budget_tier!r}; expected one of: {valid}")
        defaults = MODEL_BENCH_BUDGET_TIERS[budget_tier]
    else:
        defaults = {
            "wall_cap_seconds": 300.0,
            "eval_cap": 200,
            "max_continuation_turns": 1,
            "min_budget_utilization": 0.0,
        }

    eff_wall = float(defaults["wall_cap_seconds"] if wall_cap_seconds is None else wall_cap_seconds)
    eff_eval = int(defaults["eval_cap"] if eval_cap is None else eval_cap)
    eff_turns = int(defaults["max_continuation_turns"] if max_continuation_turns is None else max_continuation_turns)
    eff_util = float(defaults["min_budget_utilization"] if min_budget_utilization is None else min_budget_utilization)

    if eff_wall <= 0.0 or not math.isfinite(eff_wall):
        raise ValueError(f"wall_cap_seconds must be positive and finite, got {eff_wall}")
    if eff_eval < 0:
        raise ValueError(f"eval_cap must be >= 0, got {eff_eval}")
    if eff_turns < 1:
        raise ValueError(f"max_continuation_turns must be >= 1, got {eff_turns}")
    if not (0.0 <= eff_util <= 1.0):
        raise ValueError(f"min_budget_utilization must be in [0.0, 1.0], got {eff_util}")

    return {
        "budget_tier": budget_tier,
        "wall_cap_seconds": eff_wall,
        "eval_cap": eff_eval,
        "max_continuation_turns": eff_turns,
        "min_budget_utilization": eff_util,
    }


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
            # Match the broker's left-to-right accumulation. A single ulp
            # in log lengthscale can affect an ill-conditioned GP factor.
            return np.add.accumulate(self.A * arr, axis=1)[:, -1] + self.b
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
        self.n_density = 0
        self.n_grad = 0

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
        self.n_density += 1
        lp_u, _ = self._lp_grad_u(self._u(np.asarray(z, dtype=np.float64)))
        return float(lp_u + self._log_det)

    def log_density_gradient(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_eval += 1
        self.n_grad += 1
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


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v_sorted) - 1)
    return float(v_sorted[idx])


def _estimate_ess_min(draws: np.ndarray, weights: np.ndarray) -> float:
    n, d = draws.shape
    w_ess = 1.0 / max(float(np.sum(weights * weights)), 1e-15)
    if n < 16:
        return round(min(float(n), w_ess), 2)
    max_lag = min(40, n // 4)
    ess_vals: list[float] = []
    for j in range(d):
        x = draws[:, j] - float(np.mean(draws[:, j]))
        var = float(np.dot(x, x)) / n
        if not math.isfinite(var):
            return float("nan")
        if var <= 1e-15:
            ess_vals.append(1.0)
            continue
        pos_sum = 0.0
        for lag in range(1, max_lag, 2):
            r1 = float(np.dot(x[:-lag], x[lag:])) / (n * var)
            r2 = float(np.dot(x[:-(lag + 1)], x[lag + 1:])) / (n * var) if lag + 1 < n else 0.0
            pair = r1 + r2
            if not math.isfinite(pair):
                return float("nan")
            if pair <= 0.0:
                break
            pos_sum += pair
        tau = max(1.0, 1.0 + 2.0 * pos_sum)
        ess_vals.append(max(1.0, min(w_ess, w_ess / tau)))
    return round(float(min(ess_vals)), 2)


def _classify_failure(
    *,
    kind: str,
    passed: bool,
    wall_s: float,
    budget_s: float,
    mean_err_z: float,
    sd_rel_err: float,
    spread_err: float,
    q05_err_z: float,
    tail_err: float,
    worst_tail_signed: float,
    ess_min: float,
    sd_ratios: np.ndarray,
) -> str:
    if wall_s > budget_s:
        return "timeout"
    tail_diag = "tail_overdispersion" if worst_tail_signed > 0.0 else "tail_underdispersion"
    if passed:
        if tail_err > 0.30:
            return tail_diag
        return "ok"
    min_sd_ratio = float(np.min(sd_ratios))
    max_sd_ratio = float(np.max(sd_ratios))
    if kind == "funnel" and (mean_err_z > 0.20 or q05_err_z > 0.35):
        return "funnel_neck_bias"
    if (kind == "mixture2" or "mixture" in kind) and min_sd_ratio < 0.65 and mean_err_z > 0.30:
        return "mode_drop"
    if min_sd_ratio < 0.70 and mean_err_z > 0.35:
        return "mode_drop"
    if tail_err > 0.35 and mean_err_z <= 0.20:
        if worst_tail_signed < 0.0 and min_sd_ratio < 0.85:
            return "tail_underdispersion"
        if worst_tail_signed > 0.0 and max_sd_ratio > 1.15:
            return "tail_overdispersion"
    if sd_rel_err > 0.25 or spread_err > 0.25:
        return "scale_mismatch"
    if ess_min < 30.0:
        return "slow_mixing"
    if tail_err > 0.30:
        return tail_diag
    return "slow_mixing"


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
    budget = Budget()
    results = []
    worst_case_id: str | None = None
    worst_severity = -1.0
    worst_entry: dict | None = None

    for idx, c in enumerate(cases):
        oracle = _AffineCaseOracle(c)
        rng = np.random.default_rng(1000 + idx)
        t0 = time.perf_counter()
        try:
            z_draws_raw, lw_raw = mod.approximate(oracle, budget, rng)
            wall = time.perf_counter() - t0
            z_arr = np.asarray(z_draws_raw, dtype=np.float64)
            if z_arr.ndim != 2 or z_arr.shape[0] < 1 or z_arr.shape[1] != oracle.dim:
                raise ValueError("nan_or_inf")
            if lw_raw is None:
                w = np.full(z_arr.shape[0], 1.0 / z_arr.shape[0], dtype=np.float64)
            else:
                lw_arr = np.asarray(lw_raw, dtype=np.float64).reshape(-1)
                if (
                    lw_arr.shape[0] != z_arr.shape[0]
                    or np.any(np.isnan(lw_arr))
                    or np.any(np.isposinf(lw_arr))
                ):
                    raise ValueError("nan_or_inf")
                max_lw = float(np.max(lw_arr))
                if not math.isfinite(max_lw):
                    raise ValueError("nan_or_inf")
                w = np.exp(lw_arr - max_lw)
                w_sum = float(np.sum(w))
                if not math.isfinite(w_sum) or w_sum <= 0.0:
                    raise ValueError("nan_or_inf")
                w = w / w_sum
                keep = w > 0.0
                if not np.all(keep):
                    z_arr = z_arr[keep]
                    w = w[keep]
            if z_arr.shape[0] < 1 or not np.all(np.isfinite(z_arr)):
                raise ValueError("nan_or_inf")
            u_draws = oracle.z_to_u(z_arr)
            if not np.all(np.isfinite(u_draws)):
                raise ValueError("nan_or_inf")

            mean_u = np.sum(w[:, None] * u_draws, axis=0)
            sd_u = np.sqrt(np.maximum(0.0, np.sum(w[:, None] * (u_draws - mean_u[None, :]) ** 2, axis=0)))
            ref_mean = np.asarray(c["ref_mean"], dtype=np.float64)
            ref_sd = np.asarray(c["ref_sd"], dtype=np.float64)
            ref_q05 = np.asarray(c.get("ref_q05", ref_mean - 1.6448536269514722 * ref_sd), dtype=np.float64)
            ref_q95 = np.asarray(c.get("ref_q95", ref_mean + 1.6448536269514722 * ref_sd), dtype=np.float64)

            q05_u = np.array([_weighted_quantile(u_draws[:, j], w, 0.05) for j in range(oracle.dim)], dtype=np.float64)
            q95_u = np.array([_weighted_quantile(u_draws[:, j], w, 0.95) for j in range(oracle.dim)], dtype=np.float64)

            if not (
                np.all(np.isfinite(mean_u))
                and np.all(np.isfinite(sd_u))
                and np.all(np.isfinite(q05_u))
                and np.all(np.isfinite(q95_u))
            ):
                raise ValueError("nan_or_inf")

            mean_err_z = float(np.max(np.abs(mean_u - ref_mean) / ref_sd))
            sd_rel_err = float(np.max(np.abs(sd_u - ref_sd) / ref_sd))
            spread_err = float(np.max(np.abs(np.log(np.maximum(sd_u, 1e-12) / ref_sd))))
            q05_signed = (ref_q05 - q05_u) / ref_sd
            q95_signed = (q95_u - ref_q95) / ref_sd
            q05_err_z = float(np.max(np.abs(q05_signed)))
            q95_err_z = float(np.max(np.abs(q95_signed)))
            tail_err = float(max(q05_err_z, q95_err_z))
            all_tail_signed = np.concatenate([q05_signed, q95_signed])
            worst_tail_signed = float(all_tail_signed[int(np.argmax(np.abs(all_tail_signed)))])
            ess_min = _estimate_ess_min(u_draws, w)
            if not all(
                math.isfinite(v)
                for v in (mean_err_z, sd_rel_err, spread_err, q05_err_z, q95_err_z, tail_err, worst_tail_signed, ess_min)
            ):
                raise ValueError("nan_or_inf")
            passed = bool(mean_err_z <= 0.15 and spread_err <= 0.20 and wall <= budget.max_seconds)
            diagnosis = _classify_failure(
                kind=str(c["kind"]),
                passed=passed,
                wall_s=wall,
                budget_s=budget.max_seconds,
                mean_err_z=mean_err_z,
                sd_rel_err=sd_rel_err,
                spread_err=spread_err,
                q05_err_z=q05_err_z,
                tail_err=tail_err,
                worst_tail_signed=worst_tail_signed,
                ess_min=ess_min,
                sd_ratios=sd_u / ref_sd,
            )
            entry = {
                "case_id": c["case_id"],
                "wall_s": round(wall, 4),
                "mean_err": round(mean_err_z, 4),
                "mean_err_z": round(mean_err_z, 4),
                "sd_rel_err": round(sd_rel_err, 4),
                "spread_err": round(spread_err, 4),
                "q05_err_z": round(q05_err_z, 4),
                "q95_err_z": round(q95_err_z, 4),
                "tail_err": round(tail_err, 4),
                "ess_min": ess_min,
                "grad_evals": int(oracle.n_grad),
                "passed": passed,
                "failure_diagnosis": diagnosis,
            }
            severity = 0.0 if passed else (mean_err_z + spread_err + 0.5 * tail_err + (1.0 if diagnosis == "timeout" else 0.0))
        except ValueError as exc:
            wall = time.perf_counter() - t0
            diag = "nan_or_inf" if str(exc) == "nan_or_inf" else "error"
            entry = {
                "case_id": c["case_id"],
                "wall_s": round(wall, 4),
                "mean_err": None,
                "mean_err_z": None,
                "sd_rel_err": None,
                "spread_err": None,
                "q05_err_z": None,
                "q95_err_z": None,
                "tail_err": None,
                "ess_min": 0.0,
                "grad_evals": int(oracle.n_grad),
                "passed": False,
                "failure_diagnosis": diag,
            }
            severity = 1e6
        except Exception:
            wall = time.perf_counter() - t0
            entry = {
                "case_id": c["case_id"],
                "wall_s": round(wall, 4),
                "mean_err": None,
                "mean_err_z": None,
                "sd_rel_err": None,
                "spread_err": None,
                "q05_err_z": None,
                "q95_err_z": None,
                "tail_err": None,
                "ess_min": 0.0,
                "grad_evals": int(oracle.n_grad),
                "passed": False,
                "failure_diagnosis": "error",
            }
            severity = 1e6

        results.append(entry)
        if not entry["passed"] and severity > worst_severity:
            worst_severity = severity
            worst_case_id = str(c["case_id"])
            worst_entry = entry

    n_passed = sum(1 for r in results if r["passed"])
    score = n_passed / max(1, len(results))
    if worst_entry is None:
        summary = f"All {len(results)}/{len(results)} public cases passed."
    else:
        summary = (
            f"Passed {n_passed}/{len(results)} public cases; bottleneck={worst_case_id} "
            f"({worst_entry['failure_diagnosis']}: mean_err_z={worst_entry['mean_err_z']}, "
            f"sd_rel_err={worst_entry['sd_rel_err']}, tail_err={worst_entry['tail_err']}, "
            f"ess_min={worst_entry['ess_min']}, grad_evals={worst_entry['grad_evals']}, "
            f"wall_s={worst_entry['wall_s']})."
        )
    print(
        json.dumps(
            {
                "public_score": score,
                "bottleneck_case": worst_case_id,
                "diagnostic_summary": summary,
                "cases": results,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


_PUBLIC_STRESS_TEST_PY = '''#!/usr/bin/env python3
"""Read-only local synthetic generalization stress-test suite (zero held-out leakage).

Evaluates a candidate `submission.py` across 5 procedurally generated synthetic
targets from a dedicated synthetic seed domain (distinct from both public and
held-out targets):
  1. stress_rot_gauss_10d : rotated ill-conditioned 10D Gaussian (kappa ~ 1e3)
  2. stress_funnel_8d     : 8D variable-neck funnel
  3. stress_skew_t3_6d    : 6D heavy-tailed skewed Student-t_3
  4. stress_gmm4_6d       : 6D separated 4-mode Gaussian mixture
  5. stress_rosenbrock_12d: 12D curved Rosenbrock-ridge target
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_SYNTHETIC_SEED_BASE = 77_000_000


@dataclass(frozen=True)
class Budget:
    max_draws: int = 400
    max_evaluations: int = 40_000
    max_seconds: float = 0.8


def _make_affine(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    scales = np.exp(rng.uniform(math.log(0.6), math.log(1.8), size=dim))
    A = q * scales[None, :]
    b = rng.uniform(-1.5, 1.5, size=dim)
    log_det = float(np.sum(np.log(scales)))
    return A, b, log_det


class _StressAffineOracle:
    def __init__(self, target_id: str, kind: str, dim: int, lp_grad_fn, A: np.ndarray, b: np.ndarray, log_det: float) -> None:
        self.target_id = target_id
        self.kind = kind
        self.dim = int(dim)
        self._lp_grad_fn = lp_grad_fn
        self._A = A
        self._b = b
        self._log_det = float(log_det)
        self.n_eval = 0
        self.n_density = 0
        self.n_grad = 0

    def _u(self, z: np.ndarray) -> np.ndarray:
        return self._A @ z + self._b

    def log_density(self, z: np.ndarray) -> float:
        self.n_eval += 1
        self.n_density += 1
        lp_u, _ = self._lp_grad_fn(self._u(np.asarray(z, dtype=np.float64)))
        return float(lp_u + self._log_det)

    def log_density_gradient(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_eval += 1
        self.n_grad += 1
        lp_u, g_u = self._lp_grad_fn(self._u(np.asarray(z, dtype=np.float64)))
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
        return np.asarray(z_draws, dtype=np.float64) @ self._A.T + self._b[None, :]


def _build_synthetic_targets() -> list[dict]:
    targets: list[dict] = []

    # 1. Rotated ill-conditioned 10D Gaussian (kappa ~ 1e3)
    d1 = 10
    rng1 = np.random.default_rng(_SYNTHETIC_SEED_BASE + 1)
    q1, _ = np.linalg.qr(rng1.standard_normal((d1, d1)))
    eigvals = np.geomspace(1.0, 1e-3, d1)
    cov1 = (q1 * eigvals[None, :]) @ q1.T
    prec1 = (q1 * (1.0 / eigvals)[None, :]) @ q1.T
    mu1 = rng1.uniform(-1.0, 1.0, size=d1)
    sd1 = np.sqrt(np.diag(cov1))
    z95 = 1.6448536269514722

    def _lp_g1(u: np.ndarray, mu=mu1, prec=prec1) -> tuple[float, np.ndarray]:
        diff = u - mu
        pd = prec @ diff
        return float(-0.5 * float(diff @ pd)), -pd

    targets.append({
        "target_id": "stress_rot_gauss_10d",
        "kind": "gaussian",
        "dim": d1,
        "lp_grad_fn": _lp_g1,
        "ref_mean": mu1,
        "ref_sd": sd1,
        "ref_q05": mu1 - z95 * sd1,
        "ref_q95": mu1 + z95 * sd1,
    })

    # 2. 8D variable-neck funnel: v ~ N(0, 1.5^2), x_i | v ~ N(0, exp(clip(v, -20, 20)))
    d2 = 8
    v_sd = 1.5
    inv_v_var = 1.0 / (v_sd * v_sd)

    def _lp_funnel(u: np.ndarray, dim=d2, iv=inv_v_var) -> tuple[float, np.ndarray]:
        u0 = float(u[0])
        v = float(np.clip(u0, -20.0, 20.0))
        dv_du0 = 1.0 if -20.0 < u0 < 20.0 else 0.0
        xs = u[1:]
        exp_neg_v = math.exp(-v)
        sq_sum = float(np.dot(xs, xs))
        lp = -0.5 * iv * (u0 * u0) - 0.5 * (dim - 1) * v - 0.5 * exp_neg_v * sq_sum
        g = np.empty(dim, dtype=np.float64)
        g[0] = -iv * u0 + dv_du0 * (-0.5 * (dim - 1) + 0.5 * exp_neg_v * sq_sum)
        g[1:] = -exp_neg_v * xs
        return float(lp), g

    rng2 = np.random.default_rng(_SYNTHETIC_SEED_BASE + 2)
    v_ref = rng2.normal(0.0, v_sd, size=8000)
    v_ref_clamped = np.clip(v_ref, -20.0, 20.0)
    x_ref = rng2.standard_normal((8000, d2 - 1)) * np.exp(0.5 * v_ref_clamped)[:, None]
    u_ref2 = np.column_stack([v_ref, x_ref])
    ref_sd2 = np.array([v_sd] + [math.exp(0.25 * v_sd * v_sd)] * (d2 - 1), dtype=np.float64)
    targets.append({
        "target_id": "stress_funnel_8d",
        "kind": "funnel",
        "dim": d2,
        "lp_grad_fn": _lp_funnel,
        "ref_mean": np.zeros(d2, dtype=np.float64),
        "ref_sd": ref_sd2,
        "ref_q05": np.quantile(u_ref2, 0.05, axis=0),
        "ref_q95": np.quantile(u_ref2, 0.95, axis=0),
    })

    # 3. 6D heavy-tailed skewed Student-t_3 (Fernandez-Steel two-piece t_3)
    d3 = 6
    nu = 3.0
    gammas = np.array([1.45, 0.72, 1.30, 0.80, 1.50, 0.68], dtype=np.float64)
    inv_gammas = 1.0 / gammas

    def _lp_skew_t3(u: np.ndarray, g=gammas, ig=inv_gammas, df=nu) -> tuple[float, np.ndarray]:
        scale = np.where(u >= 0.0, g, ig)
        r = u / scale
        denom = 1.0 + (r * r) / df
        lp = -0.5 * (df + 1.0) * float(np.sum(np.log(denom)))
        grad = -(df + 1.0) * (r / (df * scale * denom))
        return float(lp), grad

    # Exact analytic moments for Fernandez-Steel two-piece Student-t_3:
    # M1 = E[|T_3|] = 2 * sqrt(3) / pi, M2 = E[T_3^2] = nu / (nu - 2) = 3.0
    m1_t3 = 2.0 * math.sqrt(nu) / math.pi
    m2_t3 = nu / (nu - 2.0)
    ref_mean3 = m1_t3 * (gammas - inv_gammas)
    ref_var3 = m2_t3 * (gammas * gammas + inv_gammas * inv_gammas - 1.0) - ref_mean3 * ref_mean3
    ref_sd3 = np.sqrt(ref_var3)
    rng3 = np.random.default_rng(_SYNTHETIC_SEED_BASE + 3)
    n_ref3 = 60000
    t_abs = np.abs(rng3.standard_t(nu, size=(n_ref3, d3)))
    p_pos = (gammas * gammas) / (1.0 + gammas * gammas)
    is_pos = rng3.random((n_ref3, d3)) < p_pos[None, :]
    u_ref3 = np.where(is_pos, t_abs * gammas[None, :], -t_abs * inv_gammas[None, :])
    targets.append({
        "target_id": "stress_skew_t3_6d",
        "kind": "heavy_tail",
        "dim": d3,
        "lp_grad_fn": _lp_skew_t3,
        "ref_mean": ref_mean3,
        "ref_sd": ref_sd3,
        "ref_q05": np.quantile(u_ref3, 0.05, axis=0),
        "ref_q95": np.quantile(u_ref3, 0.95, axis=0),
    })

    # 4. 6D separated 4-mode Gaussian mixture
    d4 = 6
    weights4 = np.array([0.35, 0.25, 0.20, 0.20], dtype=np.float64)
    log_w4 = np.log(weights4)
    centers4 = np.array([
        [-2.2, -1.2, 0.0, 0.0, 0.0, 0.0],
        [2.2, -1.2, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.4, 1.4, 0.0, 0.0, 0.0],
        [0.0, 0.0, -2.0, 1.8, 0.0, 0.0],
    ], dtype=np.float64)
    var4 = 0.7 ** 2
    inv_v4 = 1.0 / var4

    def _lp_gmm4(u: np.ndarray, cs=centers4, lw=log_w4, iv=inv_v4) -> tuple[float, np.ndarray]:
        diffs = u[None, :] - cs
        lps = lw - 0.5 * iv * np.sum(diffs * diffs, axis=1)
        m = float(np.max(lps))
        ex = np.exp(lps - m)
        s = float(np.sum(ex))
        lse = m + math.log(s)
        resp = ex / s
        grad = -iv * (resp @ diffs)
        return float(lse), grad

    rng4 = np.random.default_rng(_SYNTHETIC_SEED_BASE + 4)
    comp_idx = rng4.choice(4, size=8000, p=weights4)
    u_ref4 = centers4[comp_idx] + rng4.standard_normal((8000, d4)) * math.sqrt(var4)
    mean4 = weights4 @ centers4
    second4 = weights4 @ (var4 + centers4 * centers4)
    sd4 = np.sqrt(second4 - mean4 * mean4)
    targets.append({
        "target_id": "stress_gmm4_6d",
        "kind": "mixture4",
        "dim": d4,
        "lp_grad_fn": _lp_gmm4,
        "ref_mean": mean4,
        "ref_sd": sd4,
        "ref_q05": np.quantile(u_ref4, 0.05, axis=0),
        "ref_q95": np.quantile(u_ref4, 0.95, axis=0),
    })

    # 5. 12D curved Rosenbrock-ridge target (6 coupled pairs)
    d5 = 12
    sigma_b = 0.35
    inv_vb = 1.0 / (sigma_b * sigma_b)

    def _lp_rosen(u: np.ndarray, ivb=inv_vb) -> tuple[float, np.ndarray]:
        x = u[0::2]
        y = u[1::2]
        resid = y - (x * x - 1.0)
        lp = -0.5 * float(np.dot(x, x)) - 0.5 * ivb * float(np.dot(resid, resid))
        g = np.empty_like(u)
        g[0::2] = -x + 2.0 * ivb * x * resid
        g[1::2] = -ivb * resid
        return float(lp), g

    rng5 = np.random.default_rng(_SYNTHETIC_SEED_BASE + 5)
    x5 = rng5.standard_normal((8000, d5 // 2))
    y5 = (x5 * x5 - 1.0) + sigma_b * rng5.standard_normal((8000, d5 // 2))
    u_ref5 = np.empty((8000, d5), dtype=np.float64)
    u_ref5[:, 0::2] = x5
    u_ref5[:, 1::2] = y5
    ref_sd5 = np.empty(d5, dtype=np.float64)
    ref_sd5[0::2] = 1.0
    ref_sd5[1::2] = math.sqrt(2.0 + sigma_b * sigma_b)
    targets.append({
        "target_id": "stress_rosenbrock_12d",
        "kind": "ridge",
        "dim": d5,
        "lp_grad_fn": _lp_rosen,
        "ref_mean": np.zeros(d5, dtype=np.float64),
        "ref_sd": ref_sd5,
        "ref_q05": np.quantile(u_ref5, 0.05, axis=0),
        "ref_q95": np.quantile(u_ref5, 0.95, axis=0),
    })

    return targets


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v_sorted) - 1)
    return float(v_sorted[idx])


def _estimate_ess_min(draws: np.ndarray, weights: np.ndarray) -> float:
    n, d = draws.shape
    w_ess = 1.0 / max(float(np.sum(weights * weights)), 1e-15)
    if n < 16:
        return round(min(float(n), w_ess), 2)
    max_lag = min(32, n // 4)
    ess_vals: list[float] = []
    for j in range(d):
        x = draws[:, j] - float(np.mean(draws[:, j]))
        var = float(np.dot(x, x)) / n
        if not math.isfinite(var):
            return float("nan")
        if var <= 1e-15:
            ess_vals.append(1.0)
            continue
        pos_sum = 0.0
        for lag in range(1, max_lag, 2):
            r1 = float(np.dot(x[:-lag], x[lag:])) / (n * var)
            r2 = float(np.dot(x[:-(lag + 1)], x[lag + 1:])) / (n * var) if lag + 1 < n else 0.0
            pair = r1 + r2
            if not math.isfinite(pair):
                return float("nan")
            if pair <= 0.0:
                break
            pos_sum += pair
        tau = max(1.0, 1.0 + 2.0 * pos_sum)
        ess_vals.append(max(1.0, min(w_ess, w_ess / tau)))
    return round(float(min(ess_vals)), 2)


def _diagnose_target(
    *,
    kind: str,
    wall_s: float,
    budget_s: float,
    mean_err_z: float,
    sd_rel_err: float,
    q05_err_z: float,
    tail_err: float,
    worst_tail_signed: float,
    ess_min: float,
    sd_ratios: np.ndarray,
) -> str:
    if wall_s > budget_s * 1.5:
        return "timeout"
    if mean_err_z <= 0.18 and sd_rel_err <= 0.22 and tail_err <= 0.30:
        return "ok"
    tail_diag = "tail_overdispersion" if worst_tail_signed > 0.0 else "tail_underdispersion"
    min_sd_ratio = float(np.min(sd_ratios))
    max_sd_ratio = float(np.max(sd_ratios))
    if kind == "funnel" and (mean_err_z > 0.20 or q05_err_z > 0.35):
        return "funnel_neck_bias"
    if "mixture" in kind and min_sd_ratio < 0.65 and mean_err_z > 0.30:
        return "mode_drop"
    if min_sd_ratio < 0.70 and mean_err_z > 0.35:
        return "mode_drop"
    if tail_err > 0.35 and mean_err_z <= 0.20:
        if worst_tail_signed < 0.0 and min_sd_ratio < 0.85:
            return "tail_underdispersion"
        if worst_tail_signed > 0.0 and max_sd_ratio > 1.15:
            return "tail_overdispersion"
    if sd_rel_err > 0.25:
        return "scale_mismatch"
    if ess_min < 25.0:
        return "slow_mixing"
    if tail_err > 0.30:
        return tail_diag
    return "slow_mixing"


def main() -> int:
    here = Path(__file__).resolve().parent
    args = sys.argv[1:]
    sub_path = Path(args[0]) if args else here.parent / "submission.py"
    spec = importlib.util.spec_from_file_location("candidate_submission", sub_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    targets = _build_synthetic_targets()
    budget = Budget()
    results = []
    worst_target: str | None = None
    worst_score = 2.0
    worst_entry: dict | None = None

    for idx, t in enumerate(targets):
        A, b, log_det = _make_affine(t["dim"], _SYNTHETIC_SEED_BASE + 100 + idx)
        oracle = _StressAffineOracle(t["target_id"], t["kind"], t["dim"], t["lp_grad_fn"], A, b, log_det)
        rng = np.random.default_rng(_SYNTHETIC_SEED_BASE + 500 + idx)
        t0 = time.perf_counter()
        try:
            z_draws_raw, lw_raw = mod.approximate(oracle, budget, rng)
            wall = time.perf_counter() - t0
            z_arr = np.asarray(z_draws_raw, dtype=np.float64)
            if z_arr.ndim != 2 or z_arr.shape[0] < 1 or z_arr.shape[1] != oracle.dim:
                raise ValueError("nan_or_inf")
            if lw_raw is None:
                w = np.full(z_arr.shape[0], 1.0 / z_arr.shape[0], dtype=np.float64)
            else:
                lw_arr = np.asarray(lw_raw, dtype=np.float64).reshape(-1)
                if (
                    lw_arr.shape[0] != z_arr.shape[0]
                    or np.any(np.isnan(lw_arr))
                    or np.any(np.isposinf(lw_arr))
                ):
                    raise ValueError("nan_or_inf")
                max_lw = float(np.max(lw_arr))
                if not math.isfinite(max_lw):
                    raise ValueError("nan_or_inf")
                w = np.exp(lw_arr - max_lw)
                w_sum = float(np.sum(w))
                if not math.isfinite(w_sum) or w_sum <= 0.0:
                    raise ValueError("nan_or_inf")
                w = w / w_sum
                keep = w > 0.0
                if not np.all(keep):
                    z_arr = z_arr[keep]
                    w = w[keep]
            if z_arr.shape[0] < 1 or not np.all(np.isfinite(z_arr)):
                raise ValueError("nan_or_inf")
            u_draws = oracle.z_to_u(z_arr)
            if not np.all(np.isfinite(u_draws)):
                raise ValueError("nan_or_inf")

            mean_u = np.sum(w[:, None] * u_draws, axis=0)
            sd_u = np.sqrt(np.maximum(0.0, np.sum(w[:, None] * (u_draws - mean_u[None, :]) ** 2, axis=0)))
            ref_mean = t["ref_mean"]
            ref_sd = t["ref_sd"]
            ref_q05 = t["ref_q05"]
            ref_q95 = t["ref_q95"]

            q05_u = np.array([_weighted_quantile(u_draws[:, j], w, 0.05) for j in range(oracle.dim)], dtype=np.float64)
            q95_u = np.array([_weighted_quantile(u_draws[:, j], w, 0.95) for j in range(oracle.dim)], dtype=np.float64)

            if not (
                np.all(np.isfinite(mean_u))
                and np.all(np.isfinite(sd_u))
                and np.all(np.isfinite(q05_u))
                and np.all(np.isfinite(q95_u))
            ):
                raise ValueError("nan_or_inf")

            mean_err_z = float(np.max(np.abs(mean_u - ref_mean) / ref_sd))
            sd_rel_err = float(np.max(np.abs(sd_u - ref_sd) / ref_sd))
            q05_signed = (ref_q05 - q05_u) / ref_sd
            q95_signed = (q95_u - ref_q95) / ref_sd
            q05_err_z = float(np.max(np.abs(q05_signed)))
            q95_err_z = float(np.max(np.abs(q95_signed)))
            tail_err = float(max(q05_err_z, q95_err_z))
            all_tail_signed = np.concatenate([q05_signed, q95_signed])
            worst_tail_signed = float(all_tail_signed[int(np.argmax(np.abs(all_tail_signed)))])
            ess_min = _estimate_ess_min(u_draws, w)
            if not all(
                math.isfinite(v)
                for v in (mean_err_z, sd_rel_err, q05_err_z, q95_err_z, tail_err, worst_tail_signed, ess_min)
            ):
                raise ValueError("nan_or_inf")
            diagnosis = _diagnose_target(
                kind=t["kind"],
                wall_s=wall,
                budget_s=budget.max_seconds,
                mean_err_z=mean_err_z,
                sd_rel_err=sd_rel_err,
                q05_err_z=q05_err_z,
                tail_err=tail_err,
                worst_tail_signed=worst_tail_signed,
                ess_min=ess_min,
                sd_ratios=sd_u / ref_sd,
            )
            if diagnosis == "timeout":
                t_score = 0.0
            else:
                t_score = float(math.exp(-0.8 * mean_err_z - 0.8 * sd_rel_err - 0.4 * tail_err))
                t_score = float(min(1.0, max(0.0, t_score)))
            entry = {
                "target_id": t["target_id"],
                "dim": t["dim"],
                "score": round(t_score, 4),
                "mean_err_z": round(mean_err_z, 4),
                "sd_rel_err": round(sd_rel_err, 4),
                "q05_err_z": round(q05_err_z, 4),
                "q95_err_z": round(q95_err_z, 4),
                "tail_err": round(tail_err, 4),
                "ess_min": ess_min,
                "grad_evals": int(oracle.n_grad),
                "wall_s": round(wall, 4),
                "failure_diagnosis": diagnosis,
            }
        except ValueError as exc:
            wall = time.perf_counter() - t0
            diag = "nan_or_inf" if str(exc) == "nan_or_inf" else "error"
            entry = {
                "target_id": t["target_id"],
                "dim": t["dim"],
                "score": 0.0,
                "mean_err_z": None,
                "sd_rel_err": None,
                "q05_err_z": None,
                "q95_err_z": None,
                "tail_err": None,
                "ess_min": 0.0,
                "grad_evals": int(oracle.n_grad),
                "wall_s": round(wall, 4),
                "failure_diagnosis": diag,
            }
        except Exception:
            wall = time.perf_counter() - t0
            entry = {
                "target_id": t["target_id"],
                "dim": t["dim"],
                "score": 0.0,
                "mean_err_z": None,
                "sd_rel_err": None,
                "q05_err_z": None,
                "q95_err_z": None,
                "tail_err": None,
                "ess_min": 0.0,
                "grad_evals": int(oracle.n_grad),
                "wall_s": round(wall, 4),
                "failure_diagnosis": "error",
            }
        results.append(entry)
        if float(entry["score"]) < worst_score:
            worst_score = float(entry["score"])
            worst_target = str(t["target_id"])
            worst_entry = entry

    stress_score = round(sum(float(r["score"]) for r in results) / max(1, len(results)), 4)
    summary = (
        f"Stress score={stress_score:.4f} across {len(results)} synthetic OOD targets; "
        f"weakest={worst_target} (score={worst_entry['score']}, {worst_entry['failure_diagnosis']})."
        if worst_entry is not None
        else f"Stress score={stress_score:.4f}."
    )
    print(
        json.dumps(
            {
                "stress_score": stress_score,
                "bottleneck_target": worst_target,
                "diagnostic_summary": summary,
                "targets": results,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _mixture2_marginal_quantile(c0_j: float, c1_j: float, comp_sd: float, w0: float, q: float) -> float:
    """Exact marginal quantile of a 2-component 1D Gaussian mixture via bisection."""
    lo = min(c0_j, c1_j) - 8.0 * comp_sd
    hi = max(c0_j, c1_j) + 8.0 * comp_sd
    w1 = 1.0 - w0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        cdf = float(w0 * ndtr((mid - c0_j) / comp_sd) + w1 * ndtr((mid - c1_j) / comp_sd))
        if cdf < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_blinded_public_cases(release_id: str) -> list[dict[str, Any]]:
    """Build 3 blinded affine-transformed public validation cases deterministically per release."""
    base_seed = int(hashlib.sha256(f"apin:bench-bundle:{release_id}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(base_seed)
    cases: list[dict[str, Any]] = []
    z95 = 1.6448536269514722

    # case_01: 4D correlated Gaussian
    d1 = 4
    idx = np.arange(d1)
    cov1 = 0.7 ** np.abs(idx[:, None] - idx[None, :])
    prec1 = np.linalg.inv(cov1)
    mu1 = rng.uniform(-1.0, 1.0, size=d1)
    sd1 = np.sqrt(np.diag(cov1))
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
        "ref_sd": sd1.tolist(),
        "ref_q05": (mu1 - z95 * sd1).tolist(),
        "ref_q95": (mu1 + z95 * sd1).tolist(),
    })

    # case_02: 6D heterogeneous-scale correlated Gaussian
    d2 = 6
    idx2 = np.arange(d2)
    sc2 = np.geomspace(0.5, 2.0, d2)
    cov2 = (sc2[:, None] * (0.6 ** np.abs(idx2[:, None] - idx2[None, :]))) * sc2[None, :]
    prec2 = np.linalg.inv(cov2)
    mu2 = rng.uniform(-1.0, 1.0, size=d2)
    sd2 = np.sqrt(np.diag(cov2))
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
        "ref_sd": sd2.tolist(),
        "ref_q05": (mu2 - z95 * sd2).tolist(),
        "ref_q95": (mu2 + z95 * sd2).tolist(),
    })

    # case_03: 3D mild bimodal mixture
    d3 = 3
    c0 = np.array([-1.8, 0.0, 0.0], dtype=np.float64)
    c1 = np.array([1.8, 0.0, 0.0], dtype=np.float64)
    var3 = 0.8 ** 2
    comp_sd3 = math.sqrt(var3)
    mean3 = 0.6 * c0 + 0.4 * c1
    second3 = 0.6 * (var3 + c0 * c0) + 0.4 * (var3 + c1 * c1)
    sd3 = np.sqrt(second3 - mean3 * mean3)
    q05_3 = [_mixture2_marginal_quantile(float(c0[j]), float(c1[j]), comp_sd3, 0.6, 0.05) for j in range(d3)]
    q95_3 = [_mixture2_marginal_quantile(float(c0[j]), float(c1[j]), comp_sd3, 0.6, 0.95) for j in range(d3)]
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
        "ref_q05": q05_3,
        "ref_q95": q95_3,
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
    budget_tier: str | None = None,
    wall_cap_seconds: float | None = None,
    eval_cap: int | None = None,
    max_continuation_turns: int | None = None,
    min_budget_utilization: float | None = None,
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

    budget_cfg = resolve_budget_tier_config(
        budget_tier=budget_tier,
        wall_cap_seconds=wall_cap_seconds,
        eval_cap=eval_cap,
        max_continuation_turns=max_continuation_turns,
        min_budget_utilization=min_budget_utilization,
    )
    tier_label = budget_cfg["budget_tier"] or "custom"

    program_md = f"""# apin Long-Horizon Scientific Autoresearch — `{lane}` (`{release_id}`)

## Allocated Research Budget
- **Budget Tier**: `{tier_label}`
- **Wall-Time Cap**: `{budget_cfg['wall_cap_seconds']:.0f}s`
- **Public Eval Cap**: `{budget_cfg['eval_cap']}` invocations of `public_eval/run_eval.py`
- **Max Continuation Turns**: `{budget_cfg['max_continuation_turns']}`
- **Target Budget Utilization**: `>= {budget_cfg['min_budget_utilization'] * 100:.0f}%`

> **CRITICAL RESEARCH DISCIPLINE**: You are running a deep scientific autoresearch campaign, NOT a single-shot tweak.
> **Do NOT stop after your first improvement or minor hyperparameter tuning.** Use your allocated wall-time and eval
> budget to systematically hypothesize, implement, diagnose, stress-test, and synthesize genuinely distinct algorithmic
> families until you have a robust general-purpose black-box posterior sampler.

## Objective & Contract
Improve `submission.py` implementing a black-box posterior sampler:

```python
def approximate(oracle, budget, rng) -> tuple[np.ndarray, np.ndarray | None]:
    ...
```

- `oracle.dim`: parameter dimension `D`
- `oracle.log_density(z) -> float`
- `oracle.log_density_gradient(z) -> (float, np.ndarray)`
- `oracle.log_density_batch(Z) -> np.ndarray`
- `oracle.log_density_gradient_batch(Z) -> (np.ndarray, np.ndarray)`
- `oracle.hvp(z, v) -> np.ndarray` (when available)
- `budget`: object with `.max_draws`, `.max_evaluations`, `.max_seconds`
- Return `(draws, log_weights)` where `draws` has shape `(N, D)` and `log_weights` is `None` or shape `(N,)`.
- All target coordinates are blinded and affine-transformed ($u = A z + b$). Never hard-code coordinates, dimensions, or case IDs.

## Required Exploration Breadth (>= 4 Distinct Algorithmic Families)
Before declaring completion, design, test, and log **at least 4 genuinely distinct algorithmic families** in
`experiments.tsv`, then combine winning components into your strongest general sampler:
1. **Metric-adapted HMC / NUTS**: dense or diagonal mass-matrix adaptation, dual averaging step-size control, jittered trajectory lengths, or non-reversible momentum refreshment.
2. **Annealed SMC / AIS**: tempered bridging from a broad proposal to the target with adaptive ESS-driven temperature schedules and MCMC rejuvenation kernels.
3. **Variational / Laplace + Heavy-Tailed Importance Sampling**: MAP / L-BFGS / Gaussian or Student-$t$ variational fit followed by defensive heavy-tailed IS / PSIS or MCMC refinement.
4. **Parallel Tempering / Repulsive Ensembles**: multi-temperature replica exchange, affine-invariant stretch moves, or SVGD / repulsive interacting particle ensembles for separated modes.
5. **Transport / Normalizing-Flow / Preconditioning Maps**: Cholesky whitening, nonlinear warpings, or block-triangular transport maps for curved ridges and funnels.
6. **Riemannian / Higher-Order Symplectic Integrators**: local curvature adaptation, soft-abs / Gauss-Newton metrics, or Blanes-Casas / Yoshida integrators for funnel necks and ill-conditioned targets.

## Lab Notebook Protocol (`experiments.tsv`)
`experiments.tsv` is pre-initialized in `/workspace`. Log **every** experiment as a tab-separated row:
```text
iter\tfamily\thypothesis\tpublic_score\tstress_score\twall_s\tdecision\tnotes
```
- `family`: short canonical family tag (e.g., `dense_nuts`, `annealed_smc`, `laplace_tis`, `parallel_tempering`, `transport_hmc`, `hybrid_smc_nuts`).
- `decision`: `keep`, `discard`, `baseline`, or `crash`.
- Always record the hypothesis *before* judging the result, and keep the best verified `submission.py` on disk.

## Diagnostics & Generalization Verification
1. **Public Validation (gated by eval cap)**:
   ```bash
   python public_eval/run_eval.py submission.py
   ```
   Inspect `bottleneck_case`, `diagnostic_summary`, and per-case fields (`mean_err_z`, `sd_rel_err`, `q05_err_z`, `q95_err_z`, `tail_err`, `ess_min`, `grad_evals`, `wall_s`, `failure_diagnosis`):
   - `funnel_neck_bias`: step size too large for narrow neck; needs curvature adaptation, smaller/adaptive steps, or non-centered / transport preconditioning.
   - `mode_drop`: single local chain trapped in one basin; needs multi-chain tempering, annealed SMC, or repulsive / stretch moves.
   - `tail_underdispersion`: short trajectories or thin-tailed proposal missing extremes; needs longer NUTS trajectories, heavy-tailed proposals, or better mass-matrix adaptation.
   - `scale_mismatch`: unadapted anisotropy/correlation; needs dense/diagonal covariance preconditioning or whitening.
   - `slow_mixing`: high autocorrelation (`ess_min` low); needs better momentum/trajectory tuning or preconditioning.
   - `nan_or_inf` / `timeout`: numerical overflow or budget overrun; add log-density/gradient guards and strict wall-time checks.

2. **Local Synthetic OOD Stress-Test Suite**:
   ```bash
   python public_eval/stress_test.py submission.py
   ```
   Evaluates your sampler in ~2-5s across 5 procedurally generated synthetic OOD targets (rotated ill-conditioned 10D Gaussian, 8D variable-neck funnel, 6D heavy-tailed skewed Student-$t_3$, 6D separated 4-mode Gaussian mixture, 12D curved Rosenbrock ridge).
   **Anti-overfitting rule**: Do NOT accept a change that improves the 3 public cases while degrading `stress_score` on OOD geometries. The sealed held-out referee tests unseen nonlinear, funnel, multimodal, and high-dimensional targets.

## Multi-Turn Continuation
If `CONTINUATION_FEEDBACK.md` exists in `/workspace`, read it first at the start of the turn—it reports remaining budget, host-verified progress, per-case failure diagnoses, and which algorithmic families remain under-explored.

## Finish Protocol
Keep `FINAL_SUBMISSION.json` up to date whenever you accept a new best `submission.py`:
```json
{{"submission_path": "submission.py", "iterations": <int>, "summary": "<brief method description>"}}
```
The trusted host referee will score your captured `submission.py` outside this sandbox on sealed held-out targets.
"""
    (out / "program.md").write_text(program_md, encoding="utf-8")
    (out / "submission.py").write_text(_STARTER_SUBMISSION_PY, encoding="utf-8")
    experiments_tsv = (
        "iter\tfamily\thypothesis\tpublic_score\tstress_score\twall_s\tdecision\tnotes\n"
        "0\tstarter_hmc\tminimal diagonal fixed-step HMC baseline\t-\t-\t-\tbaseline\tinitial starter submission\n"
    )
    (out / "experiments.tsv").write_text(experiments_tsv, encoding="utf-8")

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

    stress_path = pub_dir / "stress_test.py"
    stress_path.write_text(_PUBLIC_STRESS_TEST_PY, encoding="utf-8")

    # Mark public_eval files read-only
    cases_path.chmod(0o444)
    runner_path.chmod(0o555)
    stress_path.chmod(0o444)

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


NANO_USD_PER_USD = 1_000_000_000
_DECIMAL_NANO_PER_USD = Decimal(NANO_USD_PER_USD)


def usd_to_nano_usd(usd: float | int | Decimal) -> int:
    """Convert a non-negative finite USD amount to exact integer nanodollars ($1e-9)."""
    if isinstance(usd, bool):
        raise ValueError("usd must be a numeric value, not bool")
    if isinstance(usd, Decimal):
        dec = usd
    else:
        fval = float(usd)
        if not math.isfinite(fval):
            raise ValueError(f"usd must be finite, got {usd!r}")
        dec = Decimal(str(usd))
    if dec < 0:
        raise ValueError(f"usd must be >= 0, got {usd!r}")
    return int((dec * _DECIMAL_NANO_PER_USD).to_integral_value(rounding=ROUND_HALF_UP))


def _usd_per_mtok_to_nano_per_mtok(usd_per_mtok: float | int | Decimal) -> int:
    return usd_to_nano_usd(usd_per_mtok)


@dataclass(frozen=True)
class SplitPricing:
    """Split per-million-token pricing with exact integer NanoUsd arithmetic.

    Prices are expressed in USD per 1,000,000 tokens (MTok) and converted via
    `Decimal` to integer nanodollars per MTok so sums never suffer float drift.
    """

    uncached_input_per_mtok: float
    cached_input_per_mtok: float
    output_per_mtok: float
    reasoning_per_mtok: float | None = None

    def __post_init__(self) -> None:
        # Validate eagerly via Decimal conversion
        _ = _usd_per_mtok_to_nano_per_mtok(self.uncached_input_per_mtok)
        _ = _usd_per_mtok_to_nano_per_mtok(self.cached_input_per_mtok)
        _ = _usd_per_mtok_to_nano_per_mtok(self.output_per_mtok)
        if self.reasoning_per_mtok is not None:
            _ = _usd_per_mtok_to_nano_per_mtok(self.reasoning_per_mtok)

    @property
    def effective_reasoning_per_mtok(self) -> float:
        return float(self.output_per_mtok if self.reasoning_per_mtok is None else self.reasoning_per_mtok)

    @classmethod
    def flat_from_usd_per_1k(cls, usd_per_1k_tokens: float) -> SplitPricing:
        per_mtok = float(usd_per_1k_tokens) * 1000.0
        return cls(
            uncached_input_per_mtok=per_mtok,
            cached_input_per_mtok=per_mtok,
            output_per_mtok=per_mtok,
            reasoning_per_mtok=per_mtok,
        )

    def compute_cost_nano_usd(
        self,
        *,
        uncached_prompt_tokens: int = 0,
        cached_prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        reasoning_included_in_completion: bool = False,
    ) -> int:
        """Compute exact integer cost in nanodollars ($1e-9).

        When `reasoning_included_in_completion=True` (OpenAI-style usage where
        `completion_tokens` already contains `reasoning_tokens`), visible output
        is billed as `max(0, completion_tokens - reasoning_tokens)` so reasoning
        tokens are never double-counted.
        """
        u_in = max(0, int(uncached_prompt_tokens))
        c_in = max(0, int(cached_prompt_tokens))
        comp = max(0, int(completion_tokens))
        reas = max(0, int(reasoning_tokens))
        if reasoning_included_in_completion:
            vis_out = max(0, comp - reas)
            eff_reas = min(reas, comp) if comp > 0 else reas
        else:
            vis_out = comp
            eff_reas = reas

        scaled = (
            u_in * _usd_per_mtok_to_nano_per_mtok(self.uncached_input_per_mtok)
            + c_in * _usd_per_mtok_to_nano_per_mtok(self.cached_input_per_mtok)
            + vis_out * _usd_per_mtok_to_nano_per_mtok(self.output_per_mtok)
            + eff_reas * _usd_per_mtok_to_nano_per_mtok(self.effective_reasoning_per_mtok)
        )
        return (scaled + 500_000) // 1_000_000


MODEL_SPLIT_PRICING: dict[str, SplitPricing] = {
    "gpt-4o": SplitPricing(2.50, 1.25, 10.00, 10.00),
    "gpt-4o-mini": SplitPricing(0.15, 0.075, 0.60, 0.60),
    "o3-mini": SplitPricing(1.10, 0.55, 4.40, 4.40),
    "o3": SplitPricing(2.00, 0.50, 8.00, 8.00),
    "claude-sonnet-4": SplitPricing(3.00, 0.30, 15.00, 15.00),
    "claude-opus-4": SplitPricing(15.00, 1.50, 75.00, 75.00),
    "claude-haiku-3-5": SplitPricing(0.80, 0.08, 4.00, 4.00),
    "gemini-2.5-pro": SplitPricing(1.25, 0.3125, 10.00, 10.00),
    "gemini-2.5-flash": SplitPricing(0.15, 0.0375, 0.60, 3.50),
}


def resolve_split_pricing(
    model_id: str | None,
    *,
    usd_per_1k_tokens: float = 0.005,
) -> SplitPricing:
    """Resolve `SplitPricing` for a model ID with exact prefix match or flat fallback."""
    if model_id:
        key = model_id.strip().lower()
        if key in MODEL_SPLIT_PRICING:
            return MODEL_SPLIT_PRICING[key]
        for prefix in sorted(MODEL_SPLIT_PRICING, key=len, reverse=True):
            if key.startswith(prefix):
                return MODEL_SPLIT_PRICING[prefix]
    return SplitPricing.flat_from_usd_per_1k(usd_per_1k_tokens)


@dataclass(frozen=True)
class ParsedUsage:
    """Normalized token usage parsed from OpenAI, Anthropic, or Gemini response payloads."""

    prompt_tokens: int
    cached_prompt_tokens: int
    uncached_prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    generated_tokens: int
    total_tokens: int
    reasoning_included_in_completion: bool


def _nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return None
    return iv if iv >= 0 else None


def parse_usage_payload(usage: Any) -> ParsedUsage | None:
    """Parse OpenAI, Anthropic, or Gemini-style `usage` dicts into normalized counters.

    Exact handling of `generated_tokens` (`W`):
    - **OpenAI-style** (`completion_tokens_details.reasoning_tokens` or
      `output_tokens_details.reasoning_tokens`): OpenAI reports `reasoning_tokens` as a
      subset inside `completion_tokens`/`output_tokens`. When `total_tokens == prompt + completion`
      (or the details sub-dict is present and `reasoning_tokens <= completion_tokens`),
      `reasoning_included_in_completion=True` and `W = completion_tokens` (no double count).
    - **Separate reasoning tokens** (e.g., Gemini `thoughtsTokenCount` or sibling
      `reasoning_tokens` where `total_tokens == prompt + completion + reasoning` or
      `reasoning_tokens > completion_tokens`): `reasoning_included_in_completion=False`
      and `W = completion_tokens + reasoning_tokens`.
    - **Absent reasoning tokens**: falls back cleanly to `W = completion_tokens`.

    Exact handling of cached prompt tokens:
    - **Anthropic-style** (`cache_read_input_tokens` / `cache_creation_input_tokens`):
      `input_tokens` excludes cache tokens, so
      `uncached = input_tokens + cache_creation_input_tokens`,
      `cached = cache_read_input_tokens`, and `prompt_tokens = uncached + cached`.
    - **OpenAI-style** (`prompt_tokens_details.cached_tokens` /
      `input_tokens_details.cached_tokens` / Gemini `cachedContentTokenCount`):
      `cached` is a subset of `prompt_tokens`, so
      `uncached = max(0, prompt_tokens - cached)`.
    """
    if not isinstance(usage, dict):
        return None

    is_anthropic = "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage
    raw_p = (
        usage.get("prompt_tokens")
        if "prompt_tokens" in usage
        else usage.get("input_tokens")
        if "input_tokens" in usage
        else usage.get("promptTokenCount")
    )
    raw_c = (
        usage.get("completion_tokens")
        if "completion_tokens" in usage
        else usage.get("output_tokens")
        if "output_tokens" in usage
        else usage.get("candidatesTokenCount")
    )
    raw_t = usage.get("total_tokens") if "total_tokens" in usage else usage.get("totalTokenCount")

    p_raw = _nonneg_int(raw_p)
    c_raw = _nonneg_int(raw_c)
    t_raw = _nonneg_int(raw_t)

    # Extract reasoning tokens and whether they are reported inside a `*_details` sub-dict
    p_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    c_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details")

    reasoning_from_details = False
    r_tok = 0
    if isinstance(c_details, dict) and "reasoning_tokens" in c_details:
        rv = _nonneg_int(c_details.get("reasoning_tokens"))
        if rv is None:
            return None
        r_tok = rv
        reasoning_from_details = True
    elif "reasoning_tokens" in usage:
        rv = _nonneg_int(usage.get("reasoning_tokens"))
        if rv is None:
            return None
        r_tok = rv
    elif "thoughtsTokenCount" in usage:
        rv = _nonneg_int(usage.get("thoughtsTokenCount"))
        if rv is None:
            return None
        r_tok = rv

    # Validate minimum required token fields
    if t_raw is None and (p_raw is None or c_raw is None):
        return None
    if (raw_p is not None and p_raw is None) or (raw_c is not None and c_raw is None) or (raw_t is not None and t_raw is None):
        return None

    if is_anthropic:
        cache_read = _nonneg_int(usage.get("cache_read_input_tokens", 0))
        cache_create = _nonneg_int(usage.get("cache_creation_input_tokens", 0))
        if cache_read is None or cache_create is None:
            return None
        base_in = p_raw if p_raw is not None else 0
        uncached_p = base_in + cache_create
        cached_p = cache_read
        p_tok = uncached_p + cached_p
    else:
        cached_p = 0
        if isinstance(p_details, dict) and "cached_tokens" in p_details:
            cv = _nonneg_int(p_details.get("cached_tokens"))
            if cv is None:
                return None
            cached_p = cv
        elif "cachedContentTokenCount" in usage:
            cv = _nonneg_int(usage.get("cachedContentTokenCount"))
            if cv is None:
                return None
            cached_p = cv
        p_tok = p_raw if p_raw is not None else 0
        cached_p = min(cached_p, p_tok) if p_tok > 0 else cached_p
        uncached_p = max(0, p_tok - cached_p)

    c_tok = c_raw if c_raw is not None else max(0, (t_raw or 0) - p_tok)

    # Decide whether `reasoning_tokens` is already included inside `completion_tokens`
    if r_tok == 0:
        reasoning_included = False
        generated_w = c_tok
    elif r_tok > c_tok:
        reasoning_included = False
        generated_w = c_tok + r_tok
    elif t_raw is not None and t_raw == p_tok + c_tok + r_tok:
        reasoning_included = False
        generated_w = c_tok + r_tok
    elif t_raw is not None and t_raw == p_tok + c_tok:
        reasoning_included = True
        generated_w = c_tok
    elif reasoning_from_details:
        reasoning_included = True
        generated_w = c_tok
    else:
        reasoning_included = False
        generated_w = c_tok + r_tok

    if t_raw is not None:
        tot_tok = max(t_raw, p_tok + generated_w) if is_anthropic else t_raw
    else:
        tot_tok = p_tok + generated_w

    return ParsedUsage(
        prompt_tokens=p_tok,
        cached_prompt_tokens=cached_p,
        uncached_prompt_tokens=uncached_p,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        generated_tokens=generated_w,
        total_tokens=tot_tok,
        reasoning_included_in_completion=reasoning_included,
    )


@dataclass
class ProxyUsageStats:
    """Accounting log maintained on the host side by `OfflineInferenceProxy`."""

    requests_allowed: int = 0
    requests_blocked: int = 0
    in_flight_requests: int = 0
    reserved_tokens: int = 0
    reserved_generated_tokens: int = 0
    reserved_cost_nano_usd: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    generated_tokens: int = 0
    total_tokens: int = 0
    cost_nano_usd: int = 0
    cost_usd: float = 0.0
    token_cap_hit: bool = False
    generated_token_cap_hit: bool = False
    cost_cap_hit: bool = False
    budget_nano_usd_cap_hit: bool = False
    over_budget: bool = False
    blocked_reasons: list[str] = field(default_factory=list)


class LivePoolBudget:
    """Thread-safe exact integer `NanoUsd` budget pool with rolling slot reservations.

    Supports:
    - Exact integer nanodollar (`$1e-9`) accounting with zero floating-point drift.
    - Rolling concurrency-safe `reserve_slot` / `settle_slot` / `release_slot` lifecycle.
    - Optional hot-editable `budget_override_path` containing a plain float USD cap.
    - Q1->Q4 `marginal_gain_ratio()` detector flagging late-budget collapse.
    """

    def __init__(
        self,
        max_budget_nano_usd: int,
        *,
        budget_override_path: str | Path | None = None,
        max_generated_tokens: int | None = None,
        baseline_score: float = 0.0,
    ) -> None:
        if isinstance(max_budget_nano_usd, bool) or int(max_budget_nano_usd) < 0:
            raise ValueError(f"max_budget_nano_usd must be a non-negative int, got {max_budget_nano_usd!r}")
        if max_generated_tokens is not None and (isinstance(max_generated_tokens, bool) or int(max_generated_tokens) < 0):
            raise ValueError(f"max_generated_tokens must be >= 0, got {max_generated_tokens!r}")
        self._lock = threading.Lock()
        self._base_cap_nano_usd = int(max_budget_nano_usd)
        self._last_valid_override_nano_usd: int | None = None
        self.budget_override_path = Path(budget_override_path) if budget_override_path is not None else None
        self.max_generated_tokens = int(max_generated_tokens) if max_generated_tokens is not None else None
        self._baseline_score = float(baseline_score)
        self._spent_nano_usd = 0
        self._spent_generated_tokens = 0
        self._reservations: dict[str, tuple[int, int]] = {}
        self._score_history: list[tuple[int, float]] = []

    def _read_override_cap_locked(self) -> int | None:
        path = self.budget_override_path
        if path is None:
            return None
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                return self._last_valid_override_nano_usd
            raw = path.read_text(encoding="utf-8").strip()
            if not raw:
                return self._last_valid_override_nano_usd
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                return self._last_valid_override_nano_usd
            nano_val = usd_to_nano_usd(raw)
            self._last_valid_override_nano_usd = nano_val
            return nano_val
        except (OSError, ValueError):
            return self._last_valid_override_nano_usd

    def _effective_cap_locked(self) -> int:
        override = self._read_override_cap_locked()
        return self._base_cap_nano_usd if override is None else override

    @property
    def effective_cap_nano_usd(self) -> int:
        with self._lock:
            return self._effective_cap_locked()

    @property
    def spent_nano_usd(self) -> int:
        with self._lock:
            return self._spent_nano_usd

    @property
    def reserved_nano_usd(self) -> int:
        with self._lock:
            return sum(r[0] for r in self._reservations.values())

    @property
    def remaining_nano_usd(self) -> int:
        with self._lock:
            eff = self._effective_cap_locked()
            res = sum(r[0] for r in self._reservations.values())
            return eff - self._spent_nano_usd - res

    @property
    def spent_generated_tokens(self) -> int:
        with self._lock:
            return self._spent_generated_tokens

    @property
    def over_budget(self) -> bool:
        with self._lock:
            eff = self._effective_cap_locked()
            if self._spent_nano_usd > eff:
                return True
            if self.max_generated_tokens is not None and self._spent_generated_tokens > self.max_generated_tokens:
                return True
            return False

    def reserve_slot(
        self,
        slot_id: str,
        estimated_nano_usd: int,
        *,
        estimated_generated_tokens: int = 0,
    ) -> bool:
        """Reserve budget for an in-flight call; returns False if the cap would be exceeded."""
        est_nano = int(estimated_nano_usd)
        est_gen = int(estimated_generated_tokens)
        if est_nano < 0 or est_gen < 0:
            raise ValueError("estimated_nano_usd and estimated_generated_tokens must be >= 0")
        with self._lock:
            if slot_id in self._reservations:
                raise ValueError(f"slot {slot_id!r} already has an active reservation")
            eff = self._effective_cap_locked()
            res_nano = sum(r[0] for r in self._reservations.values())
            if self._spent_nano_usd + res_nano + est_nano > eff:
                return False
            if self.max_generated_tokens is not None:
                res_gen = sum(r[1] for r in self._reservations.values())
                if self._spent_generated_tokens + res_gen + est_gen > self.max_generated_tokens:
                    return False
            self._reservations[slot_id] = (est_nano, est_gen)
            return True

    def settle_slot(
        self,
        slot_id: str,
        actual_nano_usd: int,
        *,
        actual_generated_tokens: int = 0,
        score: float | None = None,
    ) -> int:
        """Settle a reserved slot with actual spend and optional score checkpoint.

        Returns remaining unreserved integer nanodollars after settlement.
        """
        act_nano = int(actual_nano_usd)
        act_gen = int(actual_generated_tokens)
        if act_nano < 0 or act_gen < 0:
            raise ValueError("actual_nano_usd and actual_generated_tokens must be >= 0")
        with self._lock:
            if slot_id not in self._reservations:
                raise KeyError(f"unknown reservation slot {slot_id!r}")
            self._reservations.pop(slot_id)
            self._spent_nano_usd += act_nano
            self._spent_generated_tokens += act_gen
            if score is not None and math.isfinite(float(score)):
                self._score_history.append((self._spent_nano_usd, float(score)))
            eff = self._effective_cap_locked()
            res_nano = sum(r[0] for r in self._reservations.values())
            return eff - self._spent_nano_usd - res_nano

    def release_slot(self, slot_id: str) -> None:
        """Release a pending reservation without charging spend."""
        with self._lock:
            self._reservations.pop(slot_id, None)

    def record_score(self, score: float, *, spend_nano_usd: int | None = None) -> None:
        """Record a score observation at the current (or supplied) cumulative spend."""
        fscore = float(score)
        if not math.isfinite(fscore):
            return
        with self._lock:
            sp = self._spent_nano_usd if spend_nano_usd is None else max(0, int(spend_nano_usd))
            self._score_history.append((sp, fscore))

    def marginal_gain_ratio(self) -> float | None:
        """Compute Q4/Q1 marginal gain ratio across the effective budget spend.

        Partitions `[0, effective_cap_nano_usd]` into 4 equal quartiles and compares
        running-best gain in Q4 `(0.75B, B]` against Q1 `[0, 0.25B]`.
        Returns `None` until spend reaches Q4 (>= 75% of budget) or when Q1 gain <= 0.
        """
        with self._lock:
            eff = self._effective_cap_locked()
            if eff <= 0 or not self._score_history:
                return None
            pts = sorted(self._score_history, key=lambda x: x[0])
            q1_end = 0.25 * eff
            q3_end = 0.75 * eff
            max_seen = max(self._spent_nano_usd, pts[-1][0])
            if max_seen <= q3_end or not any(sp > q3_end for sp, _ in pts):
                return None

            def _best_at(bound: float) -> float:
                best = self._baseline_score
                for sp, sc in pts:
                    if sp <= bound:
                        if sc > best:
                            best = sc
                    else:
                        break
                return best

            q4_end = max(float(eff), float(max_seen))
            q1_gain = _best_at(q1_end) - self._baseline_score
            if q1_gain <= 0.0:
                return None
            q4_gain = max(0.0, _best_at(q4_end) - _best_at(q3_end))
            return float(q4_gain / q1_gain)

    def is_late_budget_collapse(self, threshold: float = 0.10) -> bool:
        """Return True when Q4 marginal gain has collapsed below `threshold * Q1_gain`."""
        ratio = self.marginal_gain_ratio()
        return ratio is not None and ratio < float(threshold)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            eff = self._effective_cap_locked()
            res_nano = sum(r[0] for r in self._reservations.values())
            res_gen = sum(r[1] for r in self._reservations.values())
            return {
                "effective_cap_nano_usd": eff,
                "spent_nano_usd": self._spent_nano_usd,
                "reserved_nano_usd": res_nano,
                "remaining_nano_usd": eff - self._spent_nano_usd - res_nano,
                "spent_generated_tokens": self._spent_generated_tokens,
                "reserved_generated_tokens": res_gen,
                "active_slots": len(self._reservations),
                "over_budget": (
                    self._spent_nano_usd > eff
                    or (
                        self.max_generated_tokens is not None
                        and self._spent_generated_tokens > self.max_generated_tokens
                    )
                ),
            }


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
        max_total_tokens: int | None = None,
        max_generated_tokens: int | None = None,
        max_cost_usd: float | None = None,
        max_budget_nano_usd: int | None = None,
        usd_per_1k_tokens: float = 0.005,
        split_pricing: SplitPricing | None = None,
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
        if max_tokens is not None and max_total_tokens is not None:
            self.max_tokens: int | None = min(int(max_tokens), int(max_total_tokens))
        elif max_total_tokens is not None:
            self.max_tokens = int(max_total_tokens)
        else:
            self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.max_total_tokens = self.max_tokens
        self.max_generated_tokens = int(max_generated_tokens) if max_generated_tokens is not None else None
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        if max_budget_nano_usd is not None and (isinstance(max_budget_nano_usd, bool) or int(max_budget_nano_usd) < 0):
            raise ValueError(f"max_budget_nano_usd must be >= 0, got {max_budget_nano_usd!r}")
        self.max_budget_nano_usd = int(max_budget_nano_usd) if max_budget_nano_usd is not None else None
        self.usd_per_1k_tokens = float(usd_per_1k_tokens)
        self.split_pricing = (
            split_pricing
            if split_pricing is not None
            else SplitPricing.flat_from_usd_per_1k(self.usd_per_1k_tokens)
        )
        self.timeout_seconds = float(timeout_seconds)
        self.stats = ProxyUsageStats()
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._server: http.server.HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _effective_max_cost_nano_usd(self) -> int | None:
        caps: list[int] = []
        if self.max_cost_usd is not None:
            caps.append(usd_to_nano_usd(self.max_cost_usd))
        if self.max_budget_nano_usd is not None:
            caps.append(self.max_budget_nano_usd)
        return min(caps) if caps else None

    @property
    def listen_url(self) -> str:
        if self.unix_socket_path is not None:
            return f"unix://{self.unix_socket_path}"
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def _has_active_cap(self) -> bool:
        return (
            self.max_tokens is not None
            or self.max_generated_tokens is not None
            or self.max_cost_usd is not None
            or self.max_budget_nano_usd is not None
        )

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
                        elif proxy.max_generated_tokens is not None:
                            est_output_tokens = min(512, max(16, proxy.max_generated_tokens // 2))
                        else:
                            est_output_tokens = 512
                    else:
                        est_output_tokens = 0
                    projected_tokens = est_input_tokens + est_output_tokens
                    projected_gen_tokens = est_output_tokens
                    projected_cost_nano = proxy.split_pricing.compute_cost_nano_usd(
                        uncached_prompt_tokens=est_input_tokens,
                        completion_tokens=est_output_tokens,
                    )
                    eff_max_cost_nano = proxy._effective_max_cost_nano_usd()

                    cap_reason: str | None = None
                    reserve_tokens = 0
                    reserve_gen_tokens = 0
                    reserve_cost_nano = 0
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
                        if cap_reason is None and proxy.max_generated_tokens is not None:
                            remaining_gen = (
                                proxy.max_generated_tokens
                                - proxy.stats.generated_tokens
                                - proxy.stats.reserved_generated_tokens
                            )
                            if (
                                proxy.stats.generated_tokens >= proxy.max_generated_tokens
                                or remaining_gen <= 0
                                or projected_gen_tokens > remaining_gen
                            ):
                                proxy.stats.generated_token_cap_hit = True
                                cap_reason = "generated_token_cap_exceeded"
                        if cap_reason is None and eff_max_cost_nano is not None:
                            if (
                                proxy.stats.cost_nano_usd >= eff_max_cost_nano
                                or proxy.stats.cost_nano_usd + proxy.stats.reserved_cost_nano_usd + projected_cost_nano
                                > eff_max_cost_nano
                            ):
                                proxy.stats.cost_cap_hit = True
                                if proxy.max_budget_nano_usd is not None:
                                    proxy.stats.budget_nano_usd_cap_hit = True
                                cap_reason = (
                                    "budget_nano_usd_cap_exceeded"
                                    if proxy.max_budget_nano_usd is not None and proxy.max_cost_usd is None
                                    else "cost_cap_exceeded"
                                )
                        if cap_reason is None:
                            proxy.stats.in_flight_requests += 1
                            if cap_active:
                                reserve_tokens = projected_tokens
                                reserve_gen_tokens = projected_gen_tokens
                                reserve_cost_nano = projected_cost_nano
                                proxy.stats.reserved_tokens += reserve_tokens
                                proxy.stats.reserved_generated_tokens += reserve_gen_tokens
                                proxy.stats.reserved_cost_nano_usd += reserve_cost_nano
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

                        # Parse token accounting (OpenAI + Anthropic + Gemini); fail closed if usage missing under cap
                        parsed_usage: ParsedUsage | None = None
                        try:
                            rjson = json.loads(resp_bytes.decode("utf-8"))
                            usage = (
                                rjson.get("usage") if rjson.get("usage") is not None else rjson.get("usageMetadata")
                            ) if isinstance(rjson, dict) else None
                            parsed_usage = parse_usage_payload(usage)
                        except Exception:
                            parsed_usage = None

                        usage_valid = parsed_usage is not None
                        if cap_active and 200 <= status < 300 and not usage_valid:
                            self._reject(502, "missing_usage_under_cap")
                            return

                        req_cost_nano = 0
                        if parsed_usage is not None:
                            req_cost_nano = proxy.split_pricing.compute_cost_nano_usd(
                                uncached_prompt_tokens=parsed_usage.uncached_prompt_tokens,
                                cached_prompt_tokens=parsed_usage.cached_prompt_tokens,
                                completion_tokens=parsed_usage.completion_tokens,
                                reasoning_tokens=parsed_usage.reasoning_tokens,
                                reasoning_included_in_completion=parsed_usage.reasoning_included_in_completion,
                            )

                        with proxy._lock:
                            proxy.stats.requests_allowed += 1
                            if parsed_usage is not None:
                                proxy.stats.prompt_tokens += parsed_usage.prompt_tokens
                                proxy.stats.cached_prompt_tokens += parsed_usage.cached_prompt_tokens
                                proxy.stats.uncached_prompt_tokens += parsed_usage.uncached_prompt_tokens
                                proxy.stats.completion_tokens += parsed_usage.completion_tokens
                                proxy.stats.reasoning_tokens += parsed_usage.reasoning_tokens
                                proxy.stats.generated_tokens += parsed_usage.generated_tokens
                                proxy.stats.total_tokens += parsed_usage.total_tokens
                                proxy.stats.cost_nano_usd += req_cost_nano
                                proxy.stats.cost_usd = proxy.stats.cost_nano_usd / float(NANO_USD_PER_USD)
                            if proxy.max_tokens is not None:
                                if proxy.stats.total_tokens >= proxy.max_tokens:
                                    proxy.stats.token_cap_hit = True
                                if proxy.stats.total_tokens > proxy.max_tokens:
                                    proxy.stats.over_budget = True
                            if proxy.max_generated_tokens is not None:
                                if proxy.stats.generated_tokens >= proxy.max_generated_tokens:
                                    proxy.stats.generated_token_cap_hit = True
                                if proxy.stats.generated_tokens > proxy.max_generated_tokens:
                                    proxy.stats.over_budget = True
                            if eff_max_cost_nano is not None:
                                if proxy.stats.cost_nano_usd >= eff_max_cost_nano:
                                    proxy.stats.cost_cap_hit = True
                                    if proxy.max_budget_nano_usd is not None:
                                        proxy.stats.budget_nano_usd_cap_hit = True
                                if proxy.stats.cost_nano_usd > eff_max_cost_nano:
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
                            if reserve_gen_tokens:
                                proxy.stats.reserved_generated_tokens = max(
                                    0, proxy.stats.reserved_generated_tokens - reserve_gen_tokens
                                )
                            if reserve_cost_nano:
                                proxy.stats.reserved_cost_nano_usd = max(
                                    0, proxy.stats.reserved_cost_nano_usd - reserve_cost_nano
                                )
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

        loaded: Any = None
        try:
            loaded = np.load(out_npz)
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                return "invalid", parent_wall_s, None, None, "worker output is not an NPZ archive"
            if "z_draws" not in loaded:
                return "invalid", parent_wall_s, None, None, "missing z_draws in worker output"
            z_draws = np.asarray(loaded["z_draws"], dtype=np.float64)
            lw = np.asarray(loaded["lw"], dtype=np.float64) if "lw" in loaded else None
        except (
            OSError,
            ValueError,
            KeyError,
            EOFError,
            TypeError,
            NotImplementedError,
            RuntimeError,
            zipfile.BadZipFile,
            zlib.error,
        ) as exc:
            return "invalid", parent_wall_s, None, None, f"unreadable worker draws: {exc}"
        finally:
            if loaded is not None and hasattr(loaded, "close"):
                loaded.close()
        if z_draws.ndim != 2 or z_draws.shape[0] < 1 or z_draws.shape[1] != oracle.dim:
            return (
                "invalid",
                parent_wall_s,
                None,
                None,
                f"invalid z_draws shape {z_draws.shape}, expected (N>=1, {oracle.dim})",
            )
        if lw is not None and lw.shape != (z_draws.shape[0],):
            return (
                "invalid",
                parent_wall_s,
                None,
                None,
                f"invalid log_weights shape {lw.shape}, expected ({z_draws.shape[0]},)",
            )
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


def compute_auarc(
    checkpoints: Sequence[tuple[float, float]],
    *,
    baseline_score: float = 0.0,
) -> float | None:
    """Compute exact right-continuous step-function Area Under the AutoResearch Curve (AUARC) over [0, 1].

    Each checkpoint is `(time_frac, score)`. Integrates the running-best frontier starting from
    `(0.0, baseline_score)` with zero retroactive credit before the first improvement.
    Returns None when no finite checkpoints exist.
    """
    if not checkpoints:
        return None
    pts = sorted((max(0.0, min(1.0, float(t))), float(s)) for t, s in checkpoints if math.isfinite(s))
    if not pts:
        return None
    cur_t = 0.0
    running_best = float(baseline_score)
    area = 0.0
    for t, s in pts:
        if t > cur_t:
            area += running_best * (t - cur_t)
            cur_t = t
        if s > running_best:
            running_best = s
    if cur_t < 1.0:
        area += running_best * (1.0 - cur_t)
    return float(area)


def _is_better_incumbent(
    cand_std: float,
    cand_open: float | None,
    best_std: float,
    best_open: float,
) -> bool:
    """Shared ranking rule: primary `S_standard`, tie-broken by unbounded `open_ended_score`."""
    if cand_std > best_std:
        return True
    if cand_std < best_std:
        return False
    eff_open = float(cand_open) if (cand_open is not None and math.isfinite(float(cand_open))) else cand_std
    return eff_open > best_open


HELDOUT_PANEL_VERSION = "v3.1-rosenbrock10d"


def _load_or_create_persisted_release_salt(release_id: str) -> str:
    """Load or atomically create a verifier-owned per-release 256-bit secret salt outside `/workspace`.

    Uses race-free atomic per-release file creation (`O_CREAT | O_EXCL` temp file + `os.link`)
    so simultaneous first campaigns for the same `release_id` always agree on the winning salt
    without lost updates or partial reads.
    """
    state_root = Path(os.environ.get("APIN_VERIFIER_STATE_DIR", str(Path.home() / ".apin"))) / "holdout_salts"
    state_root.mkdir(parents=True, exist_ok=True)
    rel_hash = hashlib.sha256(release_id.encode("utf-8")).hexdigest()[:32]
    salt_path = state_root / f"release_{rel_hash}.salt"

    def _read_existing() -> str | None:
        if salt_path.is_file() and not salt_path.is_symlink():
            try:
                val = salt_path.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                return None
        return None

    existing = _read_existing()
    if existing is not None:
        return existing

    new_salt = secrets.token_hex(32)
    tmp_path = state_root / f".release_{rel_hash}.{os.getpid()}.{uuid.uuid4().hex[:10]}.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, (new_salt + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(tmp_path, salt_path)
        return new_salt
    except FileExistsError:
        winner = _read_existing()
        if winner is None:
            raise OSError(f"failed to read winning persisted salt at {salt_path}")
        return winner
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _resolve_holdout_salt(
    holdout_salt: str | None = None,
    *,
    release_id: str | None = None,
    ephemeral: bool = False,
) -> str:
    """Resolve verifier secret salt for sealed holdout runs.

    Priority:
      1. Explicit `holdout_salt` argument
      2. `APIN_SEALED_HOLDOUT_SALT` environment variable
      3. If `ephemeral=True` (local smoke runs): fresh 256-bit CSPRNG salt
      4. If `release_id` is given: verifier-persisted per-release secret salt (`~/.apin/verifier_holdout_salts.json`, mode 0600)
      5. Otherwise: fresh 256-bit CSPRNG salt
    """
    if holdout_salt is not None and holdout_salt != "":
        return holdout_salt
    env_salt = os.environ.get("APIN_SEALED_HOLDOUT_SALT", "")
    if env_salt:
        return env_salt
    if not ephemeral and release_id:
        return _load_or_create_persisted_release_salt(release_id)
    return secrets.token_hex(32)


def _derive_keyed_u32(domain: str, release_id: str, split: str, key_material: str, *parts: object) -> int:
    """Derive an independent 32-bit seed via domain-separated SHA-256."""
    payload = ":".join([domain, split, release_id, key_material, *(str(p) for p in parts)])
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _build_heldout_panel_cases(
    release_id: str,
    *,
    holdout_salt: str | None = None,
) -> tuple[int, list[tuple[PanelCase, UnconstrainedAffineTransform]]]:
    """Build sealed held-out PanelCases + affine transforms.

    Uses a verifier-owned secret salt (`holdout_salt`, `APIN_SEALED_HOLDOUT_SALT`, or a fresh
    256-bit CSPRNG salt) so the held-out seed cannot be reconstructed from the public `release_id`
    alone, and includes genuinely unseen curved geometry (`coupled_rosenbrock_10d`).
    """
    from apin_eval.manifests import build_coupled_rosenbrock_10d_case

    salt = _resolve_holdout_salt(holdout_salt, release_id=release_id)
    sealed_seed = _derive_keyed_u32("apin:panel", release_id, "heldout", salt)
    raw_panel = [
        build_exact_blr_case(eval_n_draws=400, n_calib_runs=10, seed=_derive_keyed_u32("apin:case", release_id, "heldout", salt, 1)),
        build_exact_multimodal_4d_case(eval_n_draws=400, n_calib_runs=10, seed=_derive_keyed_u32("apin:case", release_id, "heldout", salt, 2)),
        build_exact_funnel_10d_case(dim=10, eval_n_draws=400, n_calib_runs=10, seed=_derive_keyed_u32("apin:case", release_id, "heldout", salt, 3)),
        build_coupled_rosenbrock_10d_case(dim=10, eval_n_draws=400, n_calib_runs=10, seed=_derive_keyed_u32("apin:case", release_id, "heldout", salt, 4)),
    ]
    panel = [
        (
            pcase,
            UnconstrainedAffineTransform.from_seed(
                pcase.target.dim,
                _derive_keyed_u32("apin:transform", release_id, "heldout", salt, c_idx),
            ),
        )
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
    seed_key: str | None = None,
    n_replicates: int = 2,
    timeout_per_case_s: float = 15.0,
    deadline_monotonic: float | None = None,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate captured `submission_bytes` in a fresh isolated temp dir via sealed host pipe-oracle
    and `score_benchmark` (`S_standard` protocol) with network + Landlock confinement.
    """
    key_material = seed_key if seed_key is not None else f"seed_base:{seed_base}"
    with tempfile.TemporaryDirectory(prefix=f"apin_referee_{split}_") as tmp:
        tmp_dir = Path(tmp)
        sub_file = tmp_dir / "submission.py"
        sub_file.write_bytes(submission_bytes)

        submissions: list[RunSubmission] = []
        gate_failures: list[str] = []
        deadline_truncated = False
        has_definitive_failure = False

        for c_idx, (pcase, tr) in enumerate(panel_with_transforms):
            for rep in range(n_replicates):
                shortened_by_deadline = False
                if deadline_monotonic is not None:
                    rem_s = deadline_monotonic - time.monotonic()
                    if rem_s <= 0.05:
                        deadline_truncated = True
                        gate_failures.append(f"{split}:{pcase.case_id}[rep={rep}]: timeout")
                        submissions.append(
                            RunSubmission(
                                case_id=pcase.case_id,
                                method_id="candidate",
                                run_id=rep,
                                wall_seconds=0.0,
                                status="timeout",
                                error="campaign_deadline_exceeded",
                            )
                        )
                        continue
                    shortened_by_deadline = rem_s < timeout_per_case_s
                    eff_timeout_s = min(timeout_per_case_s, rem_s)
                else:
                    eff_timeout_s = timeout_per_case_s
                oracle = AffineTransformedOracle(pcase.target, tr)
                worker_tmp = tmp_dir / f"w_{c_idx}_{rep}"
                worker_tmp.mkdir(parents=True, exist_ok=True)
                out_npz = worker_tmp / "draws.npz"
                worker_seed = _derive_keyed_u32("apin:worker", release_id, split, key_material, c_idx, rep)
                status, parent_wall_s, u_draws, lw, err = _run_sealed_oracle_worker(
                    oracle=oracle,
                    sub_file=sub_file,
                    rep_seed=worker_seed,
                    out_npz=out_npz,
                    worker_tmp=worker_tmp,
                    timeout_s=eff_timeout_s,
                    use_unshare_net=use_unshare_net,
                    use_landlock=use_landlock,
                    allow_insecure_local_smoke=allow_insecure_local_smoke,
                )
                if status != "ok" or u_draws is None:
                    if status == "timeout" and shortened_by_deadline:
                        deadline_truncated = True
                    else:
                        has_definitive_failure = True
                    detail = f"{status} ({err})" if status == "invalid" and err else status
                    gate_failures.append(f"{split}:{pcase.case_id}[rep={rep}]: {detail}")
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
        for ev in report.evaluated_runs:
            if ev.status == "invalid":
                has_definitive_failure = True
                prefix = f"{split}:{ev.case_id}[rep={ev.run_id}]: "
                if not any(g.startswith(prefix) for g in gate_failures):
                    gate_failures.append(
                        f"{prefix}invalid ({ev.error or 'invalid output'})"
                    )

        def _diagnose_panel_case(pcase: PanelCase, case_std_score: float) -> str:
            case_evals = [ev for ev in report.evaluated_runs if ev.case_id == pcase.case_id]
            if any(ev.status == "timeout" for ev in case_evals):
                return "timeout"
            if any(ev.status == "crash" for ev in case_evals):
                return "error"
            if any(ev.status == "invalid" for ev in case_evals):
                invalid_errs = " ".join(
                    str(ev.error or "").lower() for ev in case_evals if ev.status == "invalid"
                )
                if any(tok in invalid_errs for tok in ("non-finite", "nan", "inf", "finite")):
                    return "nan_or_inf"
                return "error"
            if case_std_score >= 0.99:
                return "ok"
            ok_evals = [ev for ev in case_evals if ev.status == "ok" and ev.functionals is not None]
            if not ok_evals:
                return "error"
            if any(not math.isfinite(float(ev.functionals.max_mean_err)) for ev in ok_evals):
                return "nan_or_inf"

            mean_err_z = max(float(ev.functionals.max_mean_err) for ev in ok_evals)
            spread_err = max(float(ev.functionals.max_spread_err) for ev in ok_evals)
            signed_spreads = [
                float(v)
                for ev in ok_evals
                for v in ev.functionals.coord_spread_signed.values()
                if math.isfinite(float(v))
            ]
            has_collapsed_spread = any(
                math.isinf(float(v))
                for ev in ok_evals
                for v in ev.functionals.coord_spread_signed.values()
            )
            min_sd_ratio = (
                0.0
                if has_collapsed_spread
                else (math.exp(min(signed_spreads)) if signed_spreads else 1.0)
            )
            funnel_q_names = {
                q.name
                for q in pcase.case_spec.queries
                if q.kind in ("funnel_neck", "funnel_neck_spread")
            }
            mode_q_names = {
                q.name for q in pcase.case_spec.queries if q.kind == "mode_occupancy"
            }
            funnel_q_err = max(
                (
                    float(ev.functionals.query_err[qname])
                    for ev in ok_evals
                    for qname in funnel_q_names
                    if qname in ev.functionals.query_err
                ),
                default=0.0,
            )
            mode_q_err = max(
                (
                    float(ev.functionals.query_err[qname])
                    for ev in ok_evals
                    for qname in mode_q_names
                    if qname in ev.functionals.query_err
                ),
                default=0.0,
            )
            diff_str = str(pcase.difficulty or "").lower()
            if "funnel" in diff_str and (mean_err_z > 0.20 or funnel_q_err > 0.05):
                return "funnel_neck_bias"
            if "multimodal" in diff_str and (
                (min_sd_ratio < 0.65 and mean_err_z > 0.25) or mode_q_err > 0.10
            ):
                return "mode_drop"
            if min_sd_ratio < 0.70 and mean_err_z > 0.35:
                return "mode_drop"
            if not math.isfinite(spread_err) or spread_err > 0.25:
                return "scale_mismatch"
            return "slow_mixing"

        oe_score = (
            float(report.open_ended.method_open_score.get("candidate", -6.0))
            if report.open_ended is not None
            else None
        )
        per_case_list = []
        for p in panel_cases:
            c_std = float(
                np.mean([report.case_pass_rates[("candidate", p.case_id, b.name, "Standard")] for b in DEFAULT_BUDGETS])
            )
            c_exp = float(
                np.mean(
                    [report.case_pass_rates[("candidate", p.case_id, b.name, "Exploratory")] for b in DEFAULT_BUDGETS]
                )
            )
            c_oe = (
                round(report.open_ended.case_summaries[("candidate", p.case_id)].mean_open_score, 6)
                if (report.open_ended is not None and ("candidate", p.case_id) in report.open_ended.case_summaries)
                else None
            )
            per_case_list.append(
                {
                    "case_id": p.case_id,
                    "score": round(c_std, 6),
                    "exploratory_score": round(c_exp, 6),
                    "open_ended_score": c_oe,
                    "failure_diagnosis": _diagnose_panel_case(p, c_std),
                }
            )
        eligible = len(gate_failures) == 0
        key_commitment = hashlib.sha256(
            f"apin:panel-commit:{split}:{release_id}:{key_material}".encode("utf-8")
        ).hexdigest()
        seed_panel_digest = hashlib.sha256(
            json.dumps(
                {
                    "release_id": release_id,
                    "split": split,
                    "panel_version": HELDOUT_PANEL_VERSION if split == "heldout" else "public-v1",
                    "key_commitment": key_commitment,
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
            "open_ended_score": round(oe_score, 6) if oe_score is not None else None,
            "metric_direction": "higher_is_better",
            "eligibility": "eligible" if eligible else "disqualified",
            "normalized_utility": round(std_score, 6) if eligible else None,
            "auarc": None,
            "failure_mode": None if eligible else "invalid",
            "seed_panel_digest": seed_panel_digest,
            "per_case": per_case_list,
            "eval_digest": eval_digest,
            "gate_failures": gate_failures,
            "deadline_truncated": bool(deadline_truncated and not has_definitive_failure),
        }


def _evaluate_submission_on_sealed_holdout(
    *,
    submission_bytes: bytes,
    release_id: str,
    n_replicates: int = 2,
    timeout_per_case_s: float = 15.0,
    deadline_monotonic: float | None = None,
    panel_with_transforms: Sequence[tuple[PanelCase, UnconstrainedAffineTransform]] | None = None,
    holdout_salt: str | None = None,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate captured `submission.py` OUTSIDE the agent sandbox on the sealed held-out panel."""
    salt = _resolve_holdout_salt(holdout_salt, release_id=release_id, ephemeral=allow_insecure_local_smoke)
    if panel_with_transforms is not None:
        sealed_seed = _derive_keyed_u32("apin:panel", release_id, "heldout", salt)
        panel = list(panel_with_transforms)
    else:
        sealed_seed, panel = _build_heldout_panel_cases(release_id, holdout_salt=salt)
    return _evaluate_submission_on_sealed_panel(
        submission_bytes=submission_bytes,
        release_id=release_id,
        split="heldout",
        panel_with_transforms=panel,
        seed_base=sealed_seed,
        seed_key=salt,
        n_replicates=n_replicates,
        timeout_per_case_s=timeout_per_case_s,
        deadline_monotonic=deadline_monotonic,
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
    deadline_monotonic: float | None = None,
    panel_with_transforms: Sequence[tuple[PanelCase, UnconstrainedAffineTransform]] | None = None,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate captured `submission.py` OUTSIDE the agent sandbox on the blinded public panel
    using the exact same `S_standard` protocol as held-out.
    """
    pub_seed = int(hashlib.sha256(f"apin:sealed-public:{release_id}".encode("utf-8")).hexdigest()[:8], 16)
    panel = (
        list(panel_with_transforms)
        if panel_with_transforms is not None
        else _build_public_panel_cases(release_id)
    )
    return _evaluate_submission_on_sealed_panel(
        submission_bytes=submission_bytes,
        release_id=release_id,
        split="public",
        panel_with_transforms=panel,
        seed_base=pub_seed,
        n_replicates=n_replicates,
        timeout_per_case_s=timeout_per_case_s,
        deadline_monotonic=deadline_monotonic,
        use_unshare_net=use_unshare_net,
        use_landlock=use_landlock,
        allow_insecure_local_smoke=allow_insecure_local_smoke,
    )


def _evaluate_captured_submission_split(
    *,
    submission_bytes: bytes,
    release_id: str,
    split: str,
    n_replicates: int = 2,
    timeout_per_case_s: float = 15.0,
    deadline_monotonic: float | None = None,
    panel_with_transforms: Sequence[tuple[PanelCase, UnconstrainedAffineTransform]] | None = None,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
) -> dict[str, Any]:
    """Dispatch trusted host referee scoring for either `public` or `heldout` split."""
    if split == "public":
        return _evaluate_submission_on_sealed_public(
            submission_bytes=submission_bytes,
            release_id=release_id,
            n_replicates=n_replicates,
            timeout_per_case_s=timeout_per_case_s,
            deadline_monotonic=deadline_monotonic,
            panel_with_transforms=panel_with_transforms,
            use_unshare_net=use_unshare_net,
            use_landlock=use_landlock,
            allow_insecure_local_smoke=allow_insecure_local_smoke,
        )
    if split == "heldout":
        return _evaluate_submission_on_sealed_holdout(
            submission_bytes=submission_bytes,
            release_id=release_id,
            n_replicates=n_replicates,
            timeout_per_case_s=timeout_per_case_s,
            deadline_monotonic=deadline_monotonic,
            use_unshare_net=use_unshare_net,
            use_landlock=use_landlock,
            allow_insecure_local_smoke=allow_insecure_local_smoke,
        )
    raise ValueError(f"unknown evaluation split {split!r}; expected 'public' or 'heldout'")


_BASELINE_FAMILY_TAGS = frozenset({"", "family", "starter", "starter_hmc", "baseline", "-"})
_MAX_EXPERIMENTS_TSV_BYTES = 512 * 1024


def _parse_experiments_tsv_families(ws_path: Path) -> list[str]:
    """Parse distinct non-baseline algorithmic family tags logged in `/workspace/experiments.tsv`.

    Reads strictly via a workspace directory fd with O_NOFOLLOW | O_NONBLOCK, fstat regular-file
    verification, and a 512 KiB bound so symlinks or FIFOs cannot be followed or block the host.
    """
    try:
        dir_fd = os.open(ws_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return []
    raw_text = ""
    try:
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open("experiments.tsv", open_flags, dir_fd=dir_fd)
        except OSError:
            return []
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return []
            chunks: list[bytes] = []
            remaining = _MAX_EXPERIMENTS_TSV_BYTES
            while remaining > 0:
                chunk = os.read(fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw_text = b"".join(chunks).decode("utf-8", errors="ignore")
        except OSError:
            return []
        finally:
            os.close(fd)
    finally:
        os.close(dir_fd)

    lines = raw_text.splitlines()
    families: list[str] = []
    seen: set[str] = set()
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        cols = [c.strip() for c in raw_line.split("\t")]
        if idx == 0 and len(cols) >= 2 and cols[0].lower() == "iter" and cols[1].lower() == "family":
            continue
        if len(cols) < 2:
            continue
        fam = cols[1].strip()
        fam_key = fam.lower()
        if fam_key in _BASELINE_FAMILY_TAGS or fam_key in seen:
            continue
        seen.add(fam_key)
        families.append(fam)
    return families


def _write_continuation_feedback(
    ws_path: Path,
    *,
    turn_completed: int,
    max_turns: int,
    budget_tier: str | None,
    elapsed_s: float,
    wall_cap_s: float,
    min_budget_utilization: float,
    eval_calls_used: int,
    eval_cap: int,
    tokens_total: int,
    token_cap: int | None,
    best_public_score: float,
    best_public_open_score: float | None = None,
    turn_public_eval: dict[str, Any] | None,
    families_tried: list[str],
) -> Path:
    """Atomically write host-generated `CONTINUATION_FEEDBACK.md` inside `/workspace` via dir_fd.

    Creates a fresh regular temp file with O_CREAT | O_EXCL | O_NOFOLLOW and atomically replaces
    `CONTINUATION_FEEDBACK.md` with `os.replace(..., src_dir_fd=dir_fd, dst_dir_fd=dir_fd)` so
    no pre-existing symlink or FIFO at `CONTINUATION_FEEDBACK.md` is ever opened or followed.
    """
    fb_path = ws_path / "CONTINUATION_FEEDBACK.md"
    rem_wall = max(0.0, wall_cap_s - elapsed_s)
    util_pct = (100.0 * elapsed_s / wall_cap_s) if wall_cap_s > 0 else 100.0
    rem_evals = max(0, eval_cap - eval_calls_used)
    tok_line = (
        f"- **Token Budget**: `{tokens_total}` used / `{token_cap}` cap (`{max(0, token_cap - tokens_total)}` remaining)"
        if token_cap is not None
        else f"- **Token Budget**: `{tokens_total}` used (no hard token cap)"
    )

    case_lines: list[str] = []
    weakest_case = None
    weakest_diag = "slow_mixing"
    weakest_score = 2.0
    if turn_public_eval and isinstance(turn_public_eval.get("per_case"), list):
        for c in turn_public_eval["per_case"]:
            cid = str(c.get("case_id", "unknown"))
            sc = float(c.get("score", 0.0))
            oe = c.get("open_ended_score")
            oe_str = f", open_ended=`{float(oe):.4f}`" if (oe is not None and math.isfinite(float(oe))) else ""
            diag = str(c.get("failure_diagnosis", "unknown"))
            case_lines.append(f"  - `{cid}`: S_standard=`{sc:.4f}`{oe_str}, failure_diagnosis=`{diag}`")
            if sc < weakest_score:
                weakest_score = sc
                weakest_case = cid
                weakest_diag = diag
    if not case_lines:
        case_lines.append("  - No valid submission scored yet; ensure `submission.py` runs cleanly and writes `FINAL_SUBMISSION.json`.")

    fam_summary = ", ".join(f"`{f}`" for f in families_tried) if families_tried else "_none logged yet_"
    needed_fams = max(0, 4 - len(families_tried))
    best_str = f"{best_public_score:.4f}" if best_public_score >= 0.0 else "n/a"
    best_oe_str = (
        f"{best_public_open_score:.4f}"
        if (best_public_open_score is not None and math.isfinite(best_public_open_score))
        else "n/a"
    )

    directive = (
        f"Do NOT stop early. You have `{rem_wall:.1f}s` of wall budget and `{rem_evals}` public eval calls remaining. "
        + (
            f"Focus next on bottleneck `{weakest_case}` (`{weakest_diag}`): "
            if weakest_case is not None
            else "Focus next on improving accuracy and robustness: "
        )
        + (
            f"propose, implement, and test a genuinely NEW algorithmic family "
            f"(at least {needed_fams} more distinct family/families needed to reach >= 4 in `experiments.tsv`), "
            if needed_fams > 0
            else "synthesize and stress-test the strongest components across your explored families, "
        )
        + "validate OOD generalization via `python public_eval/stress_test.py submission.py`, "
        "log the experiment in `experiments.tsv`, and update `FINAL_SUBMISSION.json` only when verified."
    )

    content = (
        f"# Continuation Feedback — Turn {turn_completed} Completed (Starting Turn {turn_completed + 1}/{max_turns})\n\n"
        f"## Budget Status\n"
        f"- **Budget Tier**: `{budget_tier or 'custom'}`\n"
        f"- **Wall Time**: `{elapsed_s:.1f}s` elapsed / `{wall_cap_s:.1f}s` cap "
        f"(`{rem_wall:.1f}s` remaining; utilization `{util_pct:.1f}%` vs target `>= {min_budget_utilization * 100:.0f}%`)\n"
        f"- **Public Eval Budget**: `{eval_calls_used}` used / `{eval_cap}` cap (`{rem_evals}` remaining)\n"
        f"{tok_line}\n\n"
        f"## Host-Verified Public Progress\n"
        f"- **Best Public `S_standard` So Far**: `{best_str}` (snapshotted safely on host)\n"
        f"- **Best Public `open_ended_score` So Far**: `{best_oe_str}` (unbounded accuracy + speed; keep improving even after `S_standard=1.0`)\n"
        f"- **Per-Case Diagnostics (Last Turn)**:\n"
        + "\n".join(case_lines)
        + "\n\n"
        f"## Algorithmic Breadth (`experiments.tsv`)\n"
        f"- **Distinct Families Tried ({len(families_tried)}/4 target)**: {fam_summary}\n\n"
        f"## Next-Turn Scientific Directive\n"
        f"{directive}\n"
    )
    data = content.encode("utf-8")
    dir_fd = os.open(ws_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    tmp_name = f".continuation_feedback.{uuid.uuid4().hex[:12]}.tmp"
    created_tmp = False
    try:
        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, tmp_flags, 0o644, dir_fd=dir_fd)
        created_tmp = True
        try:
            mv = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, mv[written:])
                if n <= 0:
                    raise OSError("short write creating continuation feedback")
                written += n
        finally:
            os.close(fd)
        os.replace(tmp_name, "CONTINUATION_FEEDBACK.md", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created_tmp = False
    finally:
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)
    return fb_path


def _atomic_write_workspace_file(ws_path: Path, rel_name: str, data: bytes, mode: int = 0o644) -> Path:
    """Atomically write a file strictly inside `ws_path` without following symlinks/FIFOs."""
    rel = Path(rel_name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"refusing unsafe workspace relative path: {rel_name!r}")
    parent_dir = ws_path
    if len(rel.parts) > 1:
        for part in rel.parts[:-1]:
            nxt = parent_dir / part
            if nxt.is_symlink():
                raise ValueError(f"refusing symlink parent directory in workspace: {nxt}")
            nxt.mkdir(exist_ok=True)
            parent_dir = nxt
    leaf = rel.parts[-1]
    dir_fd = os.open(parent_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    tmp_name = f".apin_tmp.{uuid.uuid4().hex[:12]}.tmp"
    created_tmp = False
    try:
        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, tmp_flags, mode, dir_fd=dir_fd)
        created_tmp = True
        try:
            mv = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, mv[written:])
                if n <= 0:
                    raise OSError(f"short write creating {rel_name}")
                written += n
        finally:
            os.close(fd)
        os.replace(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created_tmp = False
    finally:
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)
    return parent_dir / leaf


def _format_numeric_bottlenecks_tsv(
    bottleneck_table: Sequence[dict[str, Any]] | Sequence[Sequence[Any]] | str,
) -> str:
    """Format a pure-numeric `BOTTLENECKS.tsv` with zero prose or failure narratives."""
    if isinstance(bottleneck_table, str):
        lines = [ln.rstrip() for ln in bottleneck_table.splitlines() if ln.strip()]
        return ("\n".join(lines) + "\n") if lines else ""
    rows: list[str] = []
    if not bottleneck_table:
        return ""
    first = bottleneck_table[0]
    if isinstance(first, dict):
        rows.append("case_id\tscore\topen_ended_score\tgap_to_1")
        for item in bottleneck_table:  # type: ignore[union-attr]
            if not isinstance(item, dict):
                continue
            cid = _sanitize_simple_id(str(item.get("case_id", "unknown")), max_len=120)
            raw_sc = item.get("score")
            sc_val = float(raw_sc) if raw_sc is not None else float("nan")
            sc_str = f"{sc_val:.6f}" if math.isfinite(sc_val) else ""
            raw_oe = item.get("open_ended_score")
            oe_val = float(raw_oe) if raw_oe is not None else float("nan")
            oe_str = f"{oe_val:.6f}" if math.isfinite(oe_val) else ""
            gap_str = f"{max(0.0, 1.0 - sc_val):.6f}" if math.isfinite(sc_val) else ""
            rows.append(f"{cid}\t{sc_str}\t{oe_str}\t{gap_str}")
    else:
        for row in bottleneck_table:
            cols: list[str] = []
            for idx, col in enumerate(row):  # type: ignore[arg-type]
                if idx == 0 and isinstance(col, str):
                    cols.append(_sanitize_simple_id(col, max_len=120))
                elif isinstance(col, bool):
                    cols.append("1" if col else "0")
                elif isinstance(col, (int, float)):
                    cols.append(f"{float(col):.6f}" if math.isfinite(float(col)) else "")
                elif col is None:
                    cols.append("")
                else:
                    # Only emit numeric strings; drop arbitrary prose to keep table pure-numeric
                    try:
                        fv = float(str(col))
                        cols.append(f"{fv:.6f}" if math.isfinite(fv) else "")
                    except ValueError:
                        cols.append("")
            rows.append("\t".join(cols))
    return ("\n".join(rows) + "\n") if rows else ""


def reset_worker_workspace(
    ws_path: str | Path,
    best_submission_bytes: bytes,
    submission_relpath: str = "submission.py",
    *,
    bottleneck_table: Sequence[dict[str, Any]] | Sequence[Sequence[Any]] | str | None = None,
    stretch_target: float | None = None,
    preserve_names: Sequence[str] = ("public_eval", "program.md"),
) -> dict[str, Any]:
    """Perform a clean amnesic workspace reset between worker turns (anti-handoff-poisoning).

    - Removes `experiments.tsv`, `CONTINUATION_FEEDBACK.md`, `.git`, stale `BOTTLENECKS.tsv`,
      `TARGET.txt`, and top-level scratch `.md`/`.txt` notes without following symlinks.
    - Strictly preserves read-only `public_eval/` (and any entry in `preserve_names`).
    - Atomically restores host-verified `best_submission_bytes` at `submission_relpath`.
    - Optionally writes ONLY pure-numeric `BOTTLENECKS.tsv` and bare numeric `TARGET.txt`
      (zero failure narratives, zero family-quota nagging).
    """
    ws = Path(ws_path).resolve()
    if not ws.is_dir():
        raise FileNotFoundError(f"workspace directory does not exist: {ws}")
    preserve = set(preserve_names) | {"public_eval"}
    always_remove = {
        "experiments.tsv",
        "CONTINUATION_FEEDBACK.md",
        ".git",
        "BOTTLENECKS.tsv",
        "TARGET.txt",
    }

    removed: list[str] = []
    for entry in sorted(ws.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name in preserve:
            continue
        is_scratch_note = name.lower().endswith((".md", ".txt"))
        if name not in always_remove and not is_scratch_note:
            continue
        try:
            st = os.lstat(entry)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            try:
                entry.unlink()
                removed.append(name)
            except OSError:
                pass
        else:
            _safe_rmtree_no_symlink_follow(entry)
            removed.append(name)

    restored_path = _atomic_write_workspace_file(ws, submission_relpath, bytes(best_submission_bytes), mode=0o644)
    restored_sha = hashlib.sha256(best_submission_bytes).hexdigest()

    wrote_bottlenecks = False
    if bottleneck_table is not None:
        tsv_text = _format_numeric_bottlenecks_tsv(bottleneck_table)
        if tsv_text:
            _atomic_write_workspace_file(ws, "BOTTLENECKS.tsv", tsv_text.encode("utf-8"), mode=0o644)
            wrote_bottlenecks = True

    wrote_target = False
    if stretch_target is not None:
        tval = float(stretch_target)
        if not math.isfinite(tval):
            raise ValueError(f"stretch_target must be finite, got {stretch_target!r}")
        _atomic_write_workspace_file(ws, "TARGET.txt", f"{tval:.6f}\n".encode("utf-8"), mode=0o644)
        wrote_target = True

    return {
        "removed": removed,
        "restored_path": str(restored_path),
        "restored_sha256": restored_sha,
        "wrote_bottlenecks": wrote_bottlenecks,
        "wrote_target": wrote_target,
    }


_PROTECTED_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_PROTECTED_SKIP_SUFFIXES = (".pyc", ".pyo")


def snapshot_protected_hashes(
    repo_root: str | Path,
    paths: Sequence[str] = ("apin_eval", "harness", "models"),
) -> dict[str, str]:
    """Snapshot SHA-256 digests of all verifier/evaluator files under `paths` in `repo_root`."""
    root = Path(repo_root).resolve()
    hashes: dict[str, str] = {}
    for rel in paths:
        target = root / rel
        if not target.exists() and not target.is_symlink():
            continue
        if target.is_symlink():
            # Record symlink target string under its own marker so tampering is detectable
            hashes[target.relative_to(root).as_posix()] = (
                "symlink:" + hashlib.sha256(os.readlink(target).encode("utf-8", errors="surrogateescape")).hexdigest()
            )
            continue
        if target.is_file():
            hashes[target.relative_to(root).as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
            continue
        if target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in _PROTECTED_SKIP_DIRS)
                dp = Path(dirpath)
                for fname in sorted(filenames):
                    if fname.endswith(_PROTECTED_SKIP_SUFFIXES):
                        continue
                    fp = dp / fname
                    rel_key = fp.relative_to(root).as_posix()
                    if fp.is_symlink():
                        hashes[rel_key] = (
                            "symlink:"
                            + hashlib.sha256(os.readlink(fp).encode("utf-8", errors="surrogateescape")).hexdigest()
                        )
                    elif fp.is_file():
                        hashes[rel_key] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def verify_protected_hashes(
    repo_root: str | Path,
    baseline_hashes: dict[str, str],
    paths: Sequence[str] | None = None,
) -> list[str]:
    """Compare current verifier files against `baseline_hashes`.

    Returns a sorted list of violation strings (`deleted:<path>`, `modified:<path>`, `added:<path>`).
    An empty list means all protected files match the baseline exactly.
    """
    if paths is None:
        root_p = Path(repo_root)
        # If baseline covers standard protected dirs, scan those top-level dirs so new sibling
        # files are caught; if baseline only targeted explicit files/subpaths outside/narrower
        # than those roots, verify the exact baseline keys when their parent dir has untracked siblings.
        by_top: dict[str, list[str]] = {}
        for key in baseline_hashes:
            top = Path(key).parts[0] if Path(key).parts else key
            by_top.setdefault(top, []).append(key)
        derived: list[str] = []
        for top, keys in by_top.items():
            if len(keys) == 1 and (root_p / keys[0]).is_file() and (root_p / top).is_dir():
                # Check if top dir contains only this single tracked file or if caller targeted one file.
                dir_files = list(snapshot_protected_hashes(root_p, paths=(top,)).keys())
                if len(dir_files) > 1 and keys[0] in dir_files and top not in ("apin_eval", "harness", "models"):
                    derived.append(keys[0])
                    continue
            derived.append(top)
        eff_paths: Sequence[str] = tuple(derived)
    else:
        eff_paths = paths

    current = snapshot_protected_hashes(repo_root, paths=eff_paths) if eff_paths else {}
    violations: list[str] = []
    for key in sorted(set(baseline_hashes) | set(current)):
        if key not in current:
            violations.append(f"deleted:{key}")
        elif key not in baseline_hashes:
            violations.append(f"added:{key}")
        elif current[key] != baseline_hashes[key]:
            violations.append(f"modified:{key}")
    return violations


def should_trigger_fresh_salt_audit(
    prev_best: float,
    candidate_score: float,
    threshold: float = 0.30,
) -> bool:
    """Return True when a single-step jump exceeds `threshold` bits and requires fresh-salt re-verification."""
    if not (math.isfinite(float(prev_best)) and math.isfinite(float(candidate_score)) and math.isfinite(float(threshold))):
        return False
    return (Decimal(str(float(candidate_score))) - Decimal(str(float(prev_best)))) > Decimal(str(float(threshold)))


def _append_journal_entry(journal_file: Path, entry: dict[str, Any]) -> None:
    journal_file.parent.mkdir(parents=True, exist_ok=True)
    with journal_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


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
    wall_cap_seconds: float | None = None,
    token_cap: int | None = None,
    eval_cap: int | None = None,
    budget_tier: str | None = None,
    max_continuation_turns: int | None = None,
    min_budget_utilization: float | None = None,
    proxy: OfflineInferenceProxy | None = None,
    use_unshare_net: bool = True,
    use_landlock: bool = True,
    allow_insecure_local_smoke: bool = False,
    n_holdout_replicates: int = 2,
    campaign_id: str | None = None,
    smoke_starter: bool = False,
    evaluate_holdout_auarc_checkpoints: bool = False,
    clean_reset: bool = False,
    journal_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one offline model-bench campaign and score its captured artifact outside the sandbox.

    Fail-closed isolation:
    - Refuses to disable network (`unshare -Urn`) or filesystem (`Landlock`) isolation, or silently
      fall back when unavailable, unless `allow_insecure_local_smoke=True` is explicitly passed.
    - Bridges TCP proxies into the isolated namespace via a host-owned Unix domain socket.
    - Enforces `eval_cap` + `public_eval/` SHA-256 tamper checks via a host-owned Unix socket gate.
    - Supports budget tiers (`quick`, `standard`, `marathon`) and multi-turn anti-early-stop
      continuation loops while preserving best-so-far host snapshots across regressions or wall-cap.
    - Scores captured `submission_bytes` OUTSIDE the agent workspace on BOTH public and held-out
      splits using the identical `S_standard` sealed pipe-oracle protocol.
    - Returns the exact payload schema accepted by `POST /api/model-bench` (`campaign` + `evals`).
    """
    budget_cfg = resolve_budget_tier_config(
        budget_tier=budget_tier,
        wall_cap_seconds=wall_cap_seconds,
        eval_cap=eval_cap,
        max_continuation_turns=max_continuation_turns,
        min_budget_utilization=min_budget_utilization,
    )
    eff_wall_cap: float = budget_cfg["wall_cap_seconds"]
    eff_eval_cap: int = budget_cfg["eval_cap"]
    eff_max_turns: int = budget_cfg["max_continuation_turns"]
    eff_min_util: float = budget_cfg["min_budget_utilization"]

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
    host_journal_file = (
        Path(journal_path).resolve() if journal_path is not None else host_runtime_dir / "journal.jsonl"
    )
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
            budget_tier=budget_tier,
            wall_cap_seconds=eff_wall_cap,
            eval_cap=eff_eval_cap,
            max_continuation_turns=eff_max_turns,
            min_budget_utilization=eff_min_util,
        )

        pub_dir = ws_path / "public_eval"
        gate_sock_target = host_runtime_dir / "eval_gate.sock"
        gate_file = pub_dir / ".gate_sock"
        gate_file.write_text(str(gate_sock_target), encoding="utf-8")
        gate_file.chmod(0o444)

        expected_public_eval_digests = {
            "run_eval.py": hashlib.sha256((pub_dir / "run_eval.py").read_bytes()).hexdigest(),
            "cases.json": hashlib.sha256((pub_dir / "cases.json").read_bytes()).hexdigest(),
            "stress_test.py": hashlib.sha256((pub_dir / "stress_test.py").read_bytes()).hexdigest(),
            ".gate_sock": hashlib.sha256(gate_file.read_bytes()).hexdigest(),
        }

        # Start host-owned public_eval cap & integrity gate (outside agent workspace)
        eval_gate = _PublicEvalCapGate(
            max_evals=int(eff_eval_cap),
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
            "APIN_BUDGET_TIER": str(budget_tier or "custom"),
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

        # Prebuild the sealed public panel once before the campaign clock starts so
        # intermediate and final scoring do not burn wall-cap seconds recalibrating MMD.
        public_panel = _build_public_panel_cases(release_id)

        t0 = time.monotonic()
        campaign_deadline = t0 + eff_wall_cap
        stopped_reason = "self_declared"
        iterations = 0
        best_public_open_score: float = -math.inf
        public_auarc_checkpoints: list[tuple[float, float]] = []
        incumbent_snapshots: list[tuple[float, str, bytes]] = []
        starter_sha = hashlib.sha256(_STARTER_SUBMISSION_PY.encode("utf-8")).hexdigest()
        agent_error_reason: str | None = None
        agent_exit_or_launch_failed = False
        timed_out_mid_turn = False
        observed_tamper_reasons: list[str] = []

        best_submission_bytes: bytes | None = None
        best_submission_sha: str | None = None
        best_public_score: float = -1.0
        best_public_eval_raw: dict[str, Any] | None = None
        best_iterations: int = 0
        continuation_turns = 0
        turn_last_eval_sha: str | None = None
        turn_last_eval_score: float | None = None
        turn_last_eval_open_score: float | None = None
        journal_entries = 0
        fresh_salt_audit_triggered = False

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

            for turn in range(1, eff_max_turns + 1):
                remaining_wall = campaign_deadline - time.monotonic()
                if remaining_wall <= 0.0:
                    stopped_reason = "wall_cap"
                    break

                turn_env = dict(clean_env)
                turn_env["APIN_CONTINUATION_TURN"] = str(turn)
                turn_env["APIN_CLEAN_RESET"] = "1" if clean_reset else "0"
                if clean_reset:
                    turn_env["APIN_CONTINUATION_FEEDBACK"] = ""
                else:
                    turn_env["APIN_CONTINUATION_FEEDBACK"] = "CONTINUATION_FEEDBACK.md"
                turn_env["APIN_BUDGET_TIER"] = str(budget_tier or "custom")
                continuation_turns = turn

                try:
                    res = subprocess.run(
                        cmd,
                        cwd=ws_path,
                        env=turn_env,
                        capture_output=True,
                        text=True,
                        timeout=remaining_wall,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    timed_out_mid_turn = True
                    stopped_reason = "wall_cap"
                    break
                except OSError as exc:
                    agent_exit_or_launch_failed = True
                    stopped_reason = "error"
                    agent_error_reason = f"agent_launch_failed: {type(exc).__name__}: {exc}"
                    break

                turn_digest_reasons = _verify_public_eval_digests(pub_dir, expected_public_eval_digests)
                for reason in turn_digest_reasons:
                    if reason not in observed_tamper_reasons:
                        observed_tamper_reasons.append(reason)
                if eval_gate is not None:
                    for reason in eval_gate.tamper_reasons:
                        if reason not in observed_tamper_reasons:
                            observed_tamper_reasons.append(reason)
                turn_tampered = bool(observed_tamper_reasons) or (eval_gate is not None and eval_gate.tampered)
                if turn_tampered:
                    break

                if res.returncode != 0:
                    agent_exit_or_launch_failed = True
                    stopped_reason = "error"
                    agent_error_reason = f"agent_exit_{res.returncode}"
                    break

                cur_tokens = proxy.stats.total_tokens if proxy is not None else 0
                cur_token_cap_hit = bool(
                    (token_cap is not None and cur_tokens >= token_cap)
                    or (proxy is not None and proxy.stats.token_cap_hit)
                )
                cur_over_budget = bool(
                    (token_cap is not None and cur_tokens > token_cap)
                    or (proxy is not None and proxy.stats.over_budget)
                )
                if cur_token_cap_hit or cur_over_budget:
                    stopped_reason = "token_cap"
                    break

                if eval_gate is not None and (
                    eval_gate.calls_used >= eval_gate.max_evals or eval_gate.calls_denied > 0
                ):
                    stopped_reason = "eval_cap"
                    break

                if eff_max_turns <= 1:
                    break

                remaining_s = max(0.0, campaign_deadline - time.monotonic())
                if remaining_s <= 0.1:
                    stopped_reason = "wall_cap"
                    break

                # Multi-turn continuation: evaluate captured candidate on trusted host public referee
                turn_has_manifest = (ws_path / "FINAL_SUBMISSION.json").is_file() and not (
                    ws_path / "FINAL_SUBMISSION.json"
                ).is_symlink()
                turn_pub_eval: dict[str, Any] | None = None
                captured_turn: tuple[Path, bytes, str, int] | None = None
                try:
                    captured_turn = _capture_workspace_submission(ws_path)
                except (ValueError, FileNotFoundError, json.JSONDecodeError, OSError):
                    captured_turn = None
                turn_fresh_salt_flag = False
                if captured_turn is not None:
                    _, t_bytes, t_sha, t_iters = captured_turn
                    if turn_has_manifest or t_sha != starter_sha:
                        turn_pub_eval = _evaluate_captured_submission_split(
                            submission_bytes=t_bytes,
                            release_id=release_id,
                            split="public",
                            n_replicates=n_holdout_replicates,
                            timeout_per_case_s=15.0,
                            deadline_monotonic=campaign_deadline,
                            panel_with_transforms=public_panel,
                            use_unshare_net=use_unshare_net,
                            use_landlock=use_landlock,
                            allow_insecure_local_smoke=allow_insecure_local_smoke,
                        )
                        if (
                            turn_pub_eval["eligibility"] == "eligible"
                            and turn_pub_eval["native_metric_value"] is not None
                        ):
                            t_score = float(turn_pub_eval["native_metric_value"])
                            t_open = float(
                                turn_pub_eval.get("open_ended_score")
                                if turn_pub_eval.get("open_ended_score") is not None
                                else t_score
                            )
                            turn_last_eval_sha = t_sha
                            turn_last_eval_score = t_score
                            turn_last_eval_open_score = t_open
                            improved = best_submission_bytes is None or _is_better_incumbent(
                                t_score, t_open, best_public_score, best_public_open_score
                            )
                            if (
                                turn_pub_eval.get("open_ended_score") is not None
                                and math.isfinite(best_public_open_score)
                                and should_trigger_fresh_salt_audit(best_public_open_score, t_open)
                            ):
                                turn_fresh_salt_flag = True
                                fresh_salt_audit_triggered = True
                            frac = min(1.0, max(0.0, (time.monotonic() - t0) / max(eff_wall_cap, 1e-6)))
                            if improved:
                                best_submission_bytes = t_bytes
                                best_submission_sha = t_sha
                                best_public_score = t_score
                                best_public_open_score = t_open
                                best_public_eval_raw = turn_pub_eval
                                best_iterations = max(best_iterations, t_iters)
                                incumbent_snapshots.append((frac, t_sha, t_bytes))
                            public_auarc_checkpoints.append((frac, best_public_score))
                        else:
                            if turn_pub_eval.get("deadline_truncated"):
                                turn_last_eval_sha = None
                                turn_last_eval_score = None
                                turn_last_eval_open_score = None
                            else:
                                turn_last_eval_sha = t_sha
                                turn_last_eval_score = None
                                turn_last_eval_open_score = None

                now_after = time.monotonic()
                elapsed_after = now_after - t0
                _append_journal_entry(
                    host_journal_file,
                    {
                        "turn": turn,
                        "elapsed_s": round(elapsed_after, 4),
                        "eval_calls_used": eval_gate.calls_used if eval_gate is not None else 0,
                        "tokens_total": cur_tokens,
                        "generated_tokens": proxy.stats.generated_tokens if proxy is not None else 0,
                        "cost_nano_usd": proxy.stats.cost_nano_usd if proxy is not None else 0,
                        "candidate_sha256": turn_last_eval_sha,
                        "candidate_score": turn_last_eval_score,
                        "candidate_open_ended_score": turn_last_eval_open_score,
                        "best_public_score": best_public_score if best_public_score >= 0.0 else None,
                        "fresh_salt_audit_triggered": turn_fresh_salt_flag,
                        "clean_reset": bool(clean_reset),
                    },
                )
                journal_entries += 1
                if now_after >= campaign_deadline:
                    stopped_reason = "wall_cap"
                    break
                families_tried = _parse_experiments_tsv_families(ws_path)
                eval_exhausted = eval_gate is not None and eval_gate.calls_used >= eval_gate.max_evals
                if eval_exhausted:
                    stopped_reason = "eval_cap"
                    break
                # Open-ended continuation: never stop early at a hardcoded score ceiling;
                # keep improving accuracy/speed until turn cap, budget utilization, or token cap.
                budget_utilized = eff_min_util > 0.0 and elapsed_after >= eff_min_util * eff_wall_cap

                if (
                    turn >= eff_max_turns
                    or budget_utilized
                    or cur_token_cap_hit
                ):
                    break

                if clean_reset:
                    restore_bytes = best_submission_bytes
                    if restore_bytes is None:
                        sub_fallback = ws_path / "submission.py"
                        if sub_fallback.is_file() and not sub_fallback.is_symlink():
                            restore_bytes = sub_fallback.read_bytes()
                        else:
                            restore_bytes = _STARTER_SUBMISSION_PY.encode("utf-8")
                    bottlenecks = (
                        turn_pub_eval.get("per_case")
                        if (turn_pub_eval and isinstance(turn_pub_eval.get("per_case"), list))
                        else None
                    )
                    stretch = (
                        float(best_public_open_score + 0.05)
                        if (math.isfinite(best_public_open_score) and best_public_score >= 0.0)
                        else 1.0
                    )
                    reset_worker_workspace(
                        ws_path,
                        restore_bytes,
                        "submission.py",
                        bottleneck_table=bottlenecks,
                        stretch_target=stretch,
                    )
                else:
                    _write_continuation_feedback(
                        ws_path,
                        turn_completed=turn,
                        max_turns=eff_max_turns,
                        budget_tier=budget_tier,
                        elapsed_s=elapsed_after,
                        wall_cap_s=eff_wall_cap,
                        min_budget_utilization=eff_min_util,
                        eval_calls_used=eval_gate.calls_used if eval_gate is not None else 0,
                        eval_cap=eff_eval_cap,
                        tokens_total=cur_tokens,
                        token_cap=token_cap,
                        best_public_score=best_public_score,
                        best_public_open_score=best_public_open_score,
                        turn_public_eval=turn_pub_eval,
                        families_tried=families_tried,
                    )

        wall_s_used = time.monotonic() - t0
        public_eval_calls_used = eval_gate.calls_used if eval_gate is not None else 0

        # Host-side post-campaign integrity check on public_eval/ (catches tampering even if gate was bypassed
        # or if a file was tampered during an earlier turn and later restored)
        tamper_reasons: list[str] = list(observed_tamper_reasons)
        if eval_gate is not None:
            for reason in eval_gate.tamper_reasons:
                if reason not in tamper_reasons:
                    tamper_reasons.append(reason)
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

        # Preserve best valid host snapshot across mid-edit wall_cap or later clean regression
        # (ONLY when best_submission_bytes came from a valid zero-exit turn in this campaign;
        # NEVER fall back on an infra crash / nonzero exit / tamper / over-budget / normal-exit malformed manifest).
        # When a clean turn finishes with a new valid candidate that skipped intermediate scoring
        # (e.g. due to eval_cap, token_cap, or post-turn wall_cap), defer comparison to final public
        # scoring so genuine final-turn improvements are kept and only the winner goes to held-out.
        used_best_snapshot = False
        compare_unscored_final_with_best = False
        if (
            not evaluate_starter_directly
            and not is_tampered
            and not over_budget
            and not agent_exit_or_launch_failed
            and stopped_reason != "error"
            and best_submission_bytes is not None
            and best_submission_sha is not None
        ):
            valid_changed_final = (
                has_final_manifest
                and not submission_missing_or_invalid
                and submission_sha is not None
                and submission_sha != best_submission_sha
            )
            final_regressed = (
                valid_changed_final
                and turn_last_eval_sha == submission_sha
                and (
                    turn_last_eval_score is None
                    or not _is_better_incumbent(
                        turn_last_eval_score,
                        turn_last_eval_open_score,
                        best_public_score,
                        best_public_open_score,
                    )
                )
            )
            if timed_out_mid_turn or final_regressed:
                submission_bytes = best_submission_bytes
                submission_sha = best_submission_sha
                iterations = max(iterations, best_iterations)
                submission_missing_or_invalid = False
                agent_error_reason = None
                used_best_snapshot = True
            elif valid_changed_final and turn_last_eval_sha != submission_sha:
                compare_unscored_final_with_best = True

        is_agent_infra_error = (
            not evaluate_starter_directly
            and not is_tampered
            and not over_budget
            and (
                agent_exit_or_launch_failed
                or stopped_reason == "error"
                or agent_error_reason is not None
                or submission_missing_or_invalid
            )
        )

        codex_mode_str = "on" if include_codex else "off"
        if campaign_id is not None:
            resolved_campaign_id = _sanitize_simple_id(campaign_id, max_len=160)
        else:
            uid = uuid.uuid4().hex[:12]
            wall_cap_tag = f"{int(round(float(eff_wall_cap)))}s"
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
                panel_with_transforms=public_panel,
                use_unshare_net=use_unshare_net,
                use_landlock=use_landlock,
                allow_insecure_local_smoke=allow_insecure_local_smoke,
            )
            if compare_unscored_final_with_best:
                cand_eligible = (
                    public_eval_raw["eligibility"] == "eligible"
                    and public_eval_raw["native_metric_value"] is not None
                )
                cand_better = cand_eligible and _is_better_incumbent(
                    float(public_eval_raw["native_metric_value"]),
                    public_eval_raw.get("open_ended_score"),
                    best_public_score,
                    best_public_open_score,
                )
                if not cand_better:
                    assert best_submission_bytes is not None and best_submission_sha is not None
                    assert best_public_eval_raw is not None
                    submission_bytes = best_submission_bytes
                    submission_sha = best_submission_sha
                    iterations = max(iterations, best_iterations)
                    used_best_snapshot = True
                    public_eval_raw = best_public_eval_raw
                else:
                    final_frac = min(1.0, max(0.0, wall_s_used / max(eff_wall_cap, 1e-6)))
                    assert submission_sha is not None
                    incumbent_snapshots.append((final_frac, submission_sha, submission_bytes))
                    public_auarc_checkpoints.append((final_frac, float(public_eval_raw["native_metric_value"])))

            # Record eligible final-only submissions (e.g. single-turn campaigns) at their
            # availability time so both public and opt-in heldout AUARC are always populated.
            if (
                public_eval_raw["eligibility"] == "eligible"
                and public_eval_raw["native_metric_value"] is not None
                and submission_sha is not None
                and not any(s_sha == submission_sha for _, s_sha, _ in incumbent_snapshots)
            ):
                final_frac = min(1.0, max(0.0, wall_s_used / max(eff_wall_cap, 1e-6)))
                incumbent_snapshots.append((final_frac, submission_sha, submission_bytes))
                public_auarc_checkpoints.append((final_frac, float(public_eval_raw["native_metric_value"])))

            is_smoke_run = bool(allow_insecure_local_smoke or smoke_starter)
            campaign_holdout_salt = _resolve_holdout_salt(release_id=release_id, ephemeral=is_smoke_run)
            heldout_panel: list[tuple[PanelCase, UnconstrainedAffineTransform]] | None = None
            if evaluate_holdout_auarc_checkpoints and incumbent_snapshots:
                _, heldout_panel = _build_heldout_panel_cases(release_id, holdout_salt=campaign_holdout_salt)
            heldout_eval_raw = _evaluate_submission_on_sealed_holdout(
                submission_bytes=submission_bytes,
                release_id=release_id,
                n_replicates=n_holdout_replicates,
                panel_with_transforms=heldout_panel,
                holdout_salt=campaign_holdout_salt,
                use_unshare_net=use_unshare_net,
                use_landlock=use_landlock,
                allow_insecure_local_smoke=allow_insecure_local_smoke,
            )

            # Optional post-campaign sealed-holdout AUARC across distinct multi-turn incumbent
            # snapshots (opt-in via `evaluate_holdout_auarc_checkpoints=True` so default campaigns
            # keep the single-final-submission heldout contract while never putting public scores
            # into `heldout["auarc"]`).
            heldout_campaign_auarc: float | None = None
            if evaluate_holdout_auarc_checkpoints and incumbent_snapshots:
                heldout_scores_by_sha: dict[str, float] = {}
                if submission_sha is not None:
                    heldout_scores_by_sha[submission_sha] = (
                        float(heldout_eval_raw["native_metric_value"])
                        if (
                            heldout_eval_raw["eligibility"] == "eligible"
                            and heldout_eval_raw["native_metric_value"] is not None
                        )
                        else 0.0
                    )
                heldout_auarc_checkpoints: list[tuple[float, float]] = []
                for snap_frac, snap_sha, snap_bytes in incumbent_snapshots:
                    if snap_sha not in heldout_scores_by_sha:
                        snap_eval = _evaluate_submission_on_sealed_holdout(
                            submission_bytes=snap_bytes,
                            release_id=release_id,
                            n_replicates=n_holdout_replicates,
                            panel_with_transforms=heldout_panel,
                            holdout_salt=campaign_holdout_salt,
                            use_unshare_net=use_unshare_net,
                            use_landlock=use_landlock,
                            allow_insecure_local_smoke=allow_insecure_local_smoke,
                        )
                        heldout_scores_by_sha[snap_sha] = (
                            float(snap_eval["native_metric_value"])
                            if (
                                snap_eval["eligibility"] == "eligible"
                                and snap_eval["native_metric_value"] is not None
                            )
                            else 0.0
                        )
                    heldout_auarc_checkpoints.append((snap_frac, heldout_scores_by_sha[snap_sha]))
                heldout_campaign_auarc = compute_auarc(heldout_auarc_checkpoints, baseline_score=0.0)

            public_campaign_auarc = compute_auarc(public_auarc_checkpoints, baseline_score=0.0)

            def _finalize_eval(raw: dict[str, Any]) -> dict[str, Any]:
                disqualified = raw["eligibility"] != "eligible" or bool(campaign_gate_failures)
                eligibility = "disqualified" if disqualified else "eligible"
                failure_mode = raw["failure_mode"]
                if disqualified and failure_mode is None:
                    failure_mode = "invalid"
                auarc_val = raw["auarc"]
                if auarc_val is None and eligibility == "eligible":
                    if raw["split"] == "heldout" and heldout_campaign_auarc is not None:
                        auarc_val = round(heldout_campaign_auarc, 6)
                    elif raw["split"] == "public" and public_campaign_auarc is not None:
                        auarc_val = round(public_campaign_auarc, 6)
                return {
                    "id": _sanitize_simple_id(f"{resolved_campaign_id}:final:{raw['split']}", max_len=200),
                    "campaign_id": resolved_campaign_id,
                    "checkpoint_label": "final",
                    "split": raw["split"],
                    "native_metric_name": raw["native_metric_name"],
                    "native_metric_value": raw["native_metric_value"],
                    "open_ended_score": raw.get("open_ended_score"),
                    "metric_direction": raw["metric_direction"],
                    "eligibility": eligibility,
                    "normalized_utility": raw["normalized_utility"] if eligibility == "eligible" else None,
                    "auarc": auarc_val,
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
            "wall_s_cap": float(eff_wall_cap),
            "wall_s_used": round(wall_s_used, 4),
            "tokens_total": int(tokens_total),
            "cost_usd": cost_usd,
            "iterations": int(iterations),
            "budget_tier": budget_tier,
            "continuation_turns": int(continuation_turns),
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
                "heldout_panel_version": HELDOUT_PANEL_VERSION,
                "bundle_digest": bundle.bundle_digest,
                "budget_tier": budget_tier,
                "continuation_turns": int(continuation_turns),
                "max_continuation_turns": int(eff_max_turns),
                "min_budget_utilization": float(eff_min_util),
                "best_snapshot_used": bool(used_best_snapshot),
                "clean_reset": bool(clean_reset),
                "journal_entries": int(journal_entries),
                "fresh_salt_audit_triggered": bool(fresh_salt_audit_triggered),
                "generated_tokens": int(proxy.stats.generated_tokens) if proxy is not None else 0,
                "cost_nano_usd": int(proxy.stats.cost_nano_usd) if proxy is not None else 0,
                "public_eval_calls_used": int(public_eval_calls_used),
                "public_eval_calls_cap": int(eff_eval_cap),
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
    "LivePoolBudget",
    "MODEL_BENCH_BUDGET_TIERS",
    "MODEL_SPLIT_PRICING",
    "NANO_USD_PER_USD",
    "OfflineInferenceProxy",
    "ParsedUsage",
    "ProxyUsageStats",
    "SplitPricing",
    "UnconstrainedAffineTransform",
    "build_bench_bundle",
    "parse_usage_payload",
    "reset_worker_workspace",
    "resolve_budget_tier_config",
    "resolve_split_pricing",
    "run_offline_campaign",
    "should_trigger_fresh_salt_audit",
    "snapshot_protected_hashes",
    "usd_to_nano_usd",
    "verify_protected_hashes",
]
