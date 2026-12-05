"""SciML ODE/PDE Frontier Suite & Multi-Fidelity Oracles for apin v3 (Slice 5).

Provides 5 scientific ODE/PDE Bayesian inference targets with:
1. Pure NumPy/SciPy FP64 implementations (default CI/CPU path, zero JAX dependency).
2. Lazy JAX + Diffrax FP64 implementations (`jax_enable_x64=True`, `throw=False`,
   double-`jnp.where` safe failure handling returning `-inf` with exact `0.0` gradients,
   and real `sol.stats["num_steps"]` telemetry).
3. Real end-to-end wall-time metering for multi-fidelity targets via
   `MeteredMultiFidelityOracle` (`Access.MULTIFIDELITY`).

Targets:
- `stiff_robertson`: 4D stiff Robertson chemical kinetics (10^7 timescale gap).
- `stiff_fhn_neuron`: 5D stiff FitzHugh-Nagumo relaxation oscillator (multimodal phase-slip basins).
- `darcy_1d_nested`: d in {32, 128, 512} steady-state 1D elliptic Darcy PDE (O(d) tridiagonal).
- `darcy_2d_mf`: 25D transient 2D Darcy PDE via Method of Lines across 8x8, 16x16, 32x32 grids.
- `robertson_mf`: 4D 3-level stiff ODE hierarchy (loose Kvaerno3 / mid Kvaerno3 / tight Kvaerno5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.integrate import BDF, RK45
from scipy.linalg import solve_banded

from .contracts import Access, MeteredMultiFidelityOracle, TaskContract


def _integrate_with_step_cap(
    solver_cls: type[BDF] | type[RK45],
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t_obs: np.ndarray,
    y0: np.ndarray,
    *,
    rtol: float,
    atol: float,
    max_steps: int,
    jac: Callable[[float, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, bool, int]:
    """Step a SciPy ODE solver while enforcing `max_steps` during integration."""
    t_end = float(t_obs[-1])
    out = np.zeros((t_obs.size, y0.size), dtype=np.float64)
    kwargs: dict[str, Any] = {"rtol": rtol, "atol": atol}
    if jac is not None:
        kwargs["jac"] = jac
    try:
        solver = solver_cls(rhs, 0.0, y0, t_end, **kwargs)
    except Exception:
        return out, False, 0

    obs_idx = 0
    while obs_idx < t_obs.size and t_obs[obs_idx] <= 0.0:
        out[obs_idx] = y0
        obs_idx += 1

    num_steps = 0
    while solver.status == "running":
        if num_steps >= max_steps:
            return out, False, num_steps
        t_prev = float(solver.t)
        try:
            msg = solver.step()
        except Exception:
            return out, False, num_steps
        num_steps += 1
        if msg is not None or solver.status == "failed":
            return out, False, num_steps
        t_cur = float(solver.t)
        if obs_idx < t_obs.size and t_obs[obs_idx] <= t_cur:
            interp = solver.dense_output()
            while obs_idx < t_obs.size and t_obs[obs_idx] <= t_cur:
                val = interp(float(t_obs[obs_idx]))
                if not np.all(np.isfinite(val)):
                    return out, False, num_steps
                out[obs_idx] = val
                obs_idx += 1
        if t_cur <= t_prev:
            return out, False, num_steps

    ok = solver.status == "finished" and obs_idx == t_obs.size and bool(np.all(np.isfinite(out)))
    return out, ok, num_steps


def _standard_normal_log_prior(theta: np.ndarray) -> float:
    t = np.asarray(theta, dtype=np.float64)
    return -0.5 * float(np.dot(t, t)) - 0.5 * t.size * math.log(2.0 * math.pi)


def _finite_diff_grad(
    fn: Callable[[np.ndarray], float],
    theta: np.ndarray,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray]:
    x = np.asarray(theta, dtype=np.float64)
    f0 = float(fn(x))
    if not math.isfinite(f0):
        return float("-inf"), np.zeros_like(x)
    grad = np.zeros_like(x)
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = eps
        fp = float(fn(x + dx))
        fm = float(fn(x - dx))
        if math.isfinite(fp) and math.isfinite(fm):
            grad[i] = (fp - fm) / (2.0 * eps)
        else:
            grad[i] = 0.0
    return f0, grad


# ---------------------------------------------------------------------------
# Target 1: 4D Stiff Robertson Chemical Kinetics
# ---------------------------------------------------------------------------


class StiffRobertsonTarget:
    """4D stiff Robertson chemical kinetics ODE (10^7 timescale gap).

    System:
        y1' = -k1 * y1 + k3 * y2 * y3
        y2' =  k1 * y1 - k2 * y2^2 - k3 * y2 * y3
        y3' =  k2 * y2^2
    with y(0) = (1, 0, 0), true rates (k1=0.04, k2=3e7, k3=1e4), and
    unconstrained parameters theta = [log(k1/k1*), log(k2/k2*), log(k3/k3*), log(sigma/sigma*)].
    """

    K_BASE = np.array([0.04, 3.0e7, 1.0e4], dtype=np.float64)
    SPECIES_SCALE = np.array([1.0, 1.0e3, 1.0], dtype=np.float64)
    SIGMA_BASE = 0.03

    def __init__(
        self,
        *,
        rtol: float = 1e-7,
        atol: float = 1e-9,
        max_steps: int = 4096,
        seed: int = 20260501,
    ) -> None:
        self.case_id = "stiff_robertson"
        self.dim = 4
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.contract = TaskContract(output="distribution", access=Access.BLACKBOX)
        self.t_obs = np.geomspace(1e-3, 1e2, 12).astype(np.float64)
        self.y0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.theta_true = np.zeros(4, dtype=np.float64)

        ys_clean, ok, _ = self._solve_scipy(
            self.theta_true, rtol=1e-10, atol=1e-12, max_steps=max(self.max_steps, 4096)
        )
        if not ok:
            raise RuntimeError("Failed to generate reference trajectory for stiff_robertson")
        rng = np.random.default_rng(self.seed)
        self.y_obs_scaled = ys_clean * self.SPECIES_SCALE[None, :] + rng.normal(
            0.0, self.SIGMA_BASE, size=ys_clean.shape
        )

    @classmethod
    def _unpack_rates(cls, theta: np.ndarray) -> tuple[float, float, float, float]:
        t = np.asarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(t)) or float(np.max(np.abs(t))) > 25.0:
            return float("nan"), float("nan"), float("nan"), float("nan")
        k1 = float(cls.K_BASE[0] * math.exp(float(t[0])))
        k2 = float(cls.K_BASE[1] * math.exp(float(t[1])))
        k3 = float(cls.K_BASE[2] * math.exp(float(t[2])))
        sigma = float(cls.SIGMA_BASE * math.exp(float(t[3])))
        return k1, k2, k3, sigma

    def _solve_scipy(
        self,
        theta: np.ndarray,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int | None = None,
    ) -> tuple[np.ndarray, bool, int]:
        k1, k2, k3, _ = self._unpack_rates(theta)
        if not (math.isfinite(k1) and math.isfinite(k2) and math.isfinite(k3)):
            return np.zeros((self.t_obs.size, 3), dtype=np.float64), False, 0

        r_tol = self.rtol if rtol is None else float(rtol)
        a_tol = self.atol if atol is None else float(atol)
        step_cap = self.max_steps if max_steps is None else int(max_steps)

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            y1, y2, y3 = y[0], y[1], y[2]
            dy1 = -k1 * y1 + k3 * y2 * y3
            dy2 = k1 * y1 - k2 * y2 * y2 - k3 * y2 * y3
            dy3 = k2 * y2 * y2
            return np.array([dy1, dy2, dy3], dtype=np.float64)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            _, y2, y3 = y[0], y[1], y[2]
            return np.array(
                [
                    [-k1, k3 * y3, k3 * y2],
                    [k1, -2.0 * k2 * y2 - k3 * y3, -k3 * y2],
                    [0.0, 2.0 * k2 * y2, 0.0],
                ],
                dtype=np.float64,
            )

        return _integrate_with_step_cap(
            BDF,
            rhs,
            self.t_obs,
            self.y0,
            rtol=r_tol,
            atol=a_tol,
            max_steps=step_cap,
            jac=jac,
        )

    def log_prob_and_steps(
        self,
        theta: np.ndarray,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int | None = None,
    ) -> tuple[float, int]:
        t = np.asarray(theta, dtype=np.float64)
        _, _, _, sigma = self._unpack_rates(t)
        if not math.isfinite(sigma) or sigma <= 0.0:
            return float("-inf"), 0
        ys, ok, num_steps = self._solve_scipy(t, rtol=rtol, atol=atol, max_steps=max_steps)
        if not ok:
            return float("-inf"), num_steps
        resid = (ys * self.SPECIES_SCALE[None, :] - self.y_obs_scaled) / sigma
        n_elem = resid.size
        ll = -0.5 * float(np.sum(resid * resid)) - n_elem * (
            math.log(sigma) + 0.5 * math.log(2.0 * math.pi)
        )
        lp = ll + _standard_normal_log_prior(t)
        return (lp if math.isfinite(lp) else float("-inf")), num_steps

    def log_density(self, theta: np.ndarray) -> float:
        lp, _ = self.log_prob_and_steps(theta)
        return lp

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return _finite_diff_grad(self.log_density, theta, eps=1e-5)

    def probe_points(self) -> list[np.ndarray]:
        return [
            np.zeros(4, dtype=np.float64),
            np.array([0.25, -0.35, 0.2, 0.1], dtype=np.float64),
            np.array([-0.4, 0.5, -0.3, -0.2], dtype=np.float64),
        ]


# ---------------------------------------------------------------------------
# Target 2: 5D Stiff FitzHugh-Nagumo Relaxation Oscillator
# ---------------------------------------------------------------------------


class StiffFHNNeuronTarget:
    """5D stiff FitzHugh-Nagumo relaxation oscillator with multimodal phase-slip basins.

    System:
        dv/dt = (v - v^3 / 3 - w + I) / eps
        dw/dt = v + a - b * w
    with small eps ~ 0.02 creating fast spikes and slow recovery.
    """

    SIGMA_OBS = 0.20

    def __init__(
        self,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        max_steps: int = 8192,
        seed: int = 20260502,
    ) -> None:
        self.case_id = "stiff_fhn_neuron"
        self.dim = 5
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.contract = TaskContract(output="distribution", access=Access.BLACKBOX)
        self.t_obs = np.linspace(1.0, 10.0, 12).astype(np.float64)
        self.w0 = -0.5
        self.theta_true = np.zeros(5, dtype=np.float64)

        v_clean, ok, _ = self._solve_scipy(
            self.theta_true, rtol=1e-9, atol=1e-11, max_steps=32768
        )
        if not ok:
            raise RuntimeError("Failed to generate reference trajectory for stiff_fhn_neuron")
        rng = np.random.default_rng(self.seed)
        self.v_obs = v_clean + rng.normal(0.0, self.SIGMA_OBS, size=v_clean.shape)

    @staticmethod
    def _unpack_params(theta: np.ndarray) -> tuple[float, float, float, float, float]:
        t = np.asarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(t)) or float(np.max(np.abs(t))) > 15.0:
            return (float("nan"),) * 5
        a = 0.7 + 0.15 * float(t[0])
        b = 0.8 + 0.15 * float(t[1])
        curr = 0.5 + 0.20 * float(t[2])
        eps = 0.02 * math.exp(0.45 * float(t[3]))
        v0 = -1.0 + 0.40 * float(t[4])
        return a, b, curr, eps, v0

    def _solve_scipy(
        self,
        theta: np.ndarray,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int | None = None,
    ) -> tuple[np.ndarray, bool, int]:
        a, b, curr, eps, v0 = self._unpack_params(theta)
        if not (math.isfinite(eps) and eps > 0.0):
            return np.zeros(self.t_obs.size, dtype=np.float64), False, 0

        r_tol = self.rtol if rtol is None else float(rtol)
        a_tol = self.atol if atol is None else float(atol)
        step_cap = self.max_steps if max_steps is None else int(max_steps)
        inv_eps = 1.0 / eps

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            v, w = y[0], y[1]
            dv = inv_eps * (v - (v * v * v) / 3.0 - w + curr)
            dw = v + a - b * w
            return np.array([dv, dw], dtype=np.float64)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            v = y[0]
            return np.array(
                [
                    [inv_eps * (1.0 - v * v), -inv_eps],
                    [1.0, -b],
                ],
                dtype=np.float64,
            )

        ys, ok, num_steps = _integrate_with_step_cap(
            BDF,
            rhs,
            self.t_obs,
            np.array([v0, self.w0], dtype=np.float64),
            rtol=r_tol,
            atol=a_tol,
            max_steps=step_cap,
            jac=jac,
        )
        if not ok:
            return np.zeros(self.t_obs.size, dtype=np.float64), False, num_steps
        return ys[:, 0], True, num_steps

    def log_prob_and_steps(
        self,
        theta: np.ndarray,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int | None = None,
    ) -> tuple[float, int]:
        t = np.asarray(theta, dtype=np.float64)
        v_eval, ok, num_steps = self._solve_scipy(t, rtol=rtol, atol=atol, max_steps=max_steps)
        if not ok:
            return float("-inf"), num_steps
        resid = (v_eval - self.v_obs) / self.SIGMA_OBS
        ll = -0.5 * float(np.sum(resid * resid)) - resid.size * (
            math.log(self.SIGMA_OBS) + 0.5 * math.log(2.0 * math.pi)
        )
        lp = ll + _standard_normal_log_prior(t)
        return (lp if math.isfinite(lp) else float("-inf")), num_steps

    def log_density(self, theta: np.ndarray) -> float:
        lp, _ = self.log_prob_and_steps(theta)
        return lp

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return _finite_diff_grad(self.log_density, theta, eps=1e-5)

    def probe_points(self) -> list[np.ndarray]:
        return [
            np.zeros(5, dtype=np.float64),
            np.array([0.2, -0.15, 0.3, -0.25, 0.1], dtype=np.float64),
            np.array([-0.2, 0.3, -0.2, 0.4, -0.25], dtype=np.float64),
        ]


# ---------------------------------------------------------------------------
# Target 3: 1D Nested Steady-State Elliptic Darcy Flow PDE (d in {32, 128, 512})
# ---------------------------------------------------------------------------


def _build_1d_linear_interp_matrix(x_grid: np.ndarray, x_sensors: np.ndarray) -> np.ndarray:
    """Linear interpolation operator from interior grid (with 0 Dirichlet BCs) to sensors."""
    d = x_grid.size
    h = 1.0 / (d + 1)
    M = np.zeros((x_sensors.size, d), dtype=np.float64)
    for row, xs in enumerate(x_sensors):
        pos = xs / h - 1.0  # interior node i is at (i + 1) * h
        i0 = int(math.floor(pos))
        w1 = pos - i0
        w0 = 1.0 - w1
        if 0 <= i0 < d:
            M[row, i0] += w0
        if 0 <= i0 + 1 < d:
            M[row, i0 + 1] += w1
    return M


class Darcy1DNestedTarget:
    """1D steady-state elliptic Darcy PDE with nested sine-basis Gaussian prior.

    PDE on x in [0, 1] with u(0) = u(1) = 0:
        -d/dx (kappa(x; theta) du/dx) = 1.0
    Log-permeability expanded in a resolution-independent sine KL basis:
        log kappa(x; theta) = sum_{k=1}^d (tau0 / (k * pi)^alpha) * theta_k * sqrt(2) * sin(k * pi * x)
    with whitened prior theta ~ N(0, I_d). Solved in O(d) via banded tridiagonal solve.
    """

    TAU0 = 1.8
    ALPHA = 1.5
    SIGMA_OBS = 0.005
    N_TRUE_MODES = 12
    SENSOR_LOCS = np.linspace(0.08, 0.92, 16).astype(np.float64)

    def __init__(self, *, dim: int = 32, seed: int = 20260503) -> None:
        if dim < 8:
            raise ValueError(f"darcy_1d_nested requires dim >= 8, got {dim}")
        self.dim = int(dim)
        self.case_id = f"darcy_1d_nested_{self.dim}"
        self.seed = int(seed)
        self.contract = TaskContract(output="distribution", access=Access.BLACKBOX)

        self.h = 1.0 / (self.dim + 1)
        self.x_interior = (np.arange(1, self.dim + 1, dtype=np.float64)) * self.h
        self.x_faces = (np.arange(0, self.dim + 1, dtype=np.float64) + 0.5) * self.h
        self.rhs = np.ones(self.dim, dtype=np.float64)

        k_idx = np.arange(1, self.dim + 1, dtype=np.float64)
        self.mode_scales = self.TAU0 / ((k_idx * math.pi) ** self.ALPHA)
        # Basis matrix at cell faces: shape (dim + 1, dim)
        self.face_basis = (
            math.sqrt(2.0)
            * np.sin(np.outer(self.x_faces, k_idx * math.pi))
            * self.mode_scales[None, :]
        )
        self.interp_mat = _build_1d_linear_interp_matrix(self.x_interior, self.SENSOR_LOCS)

        # Shared continuous ground truth generated on a fine d=1024 grid
        self.theta_true_modes, self.y_obs = self._generate_shared_observations(self.seed)

    @classmethod
    def _solve_tridiag_numpy(
        cls, face_basis: np.ndarray, h: float, theta: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        log_k = face_basis @ theta
        if not np.all(np.isfinite(log_k)) or float(np.max(np.abs(log_k))) > 40.0:
            raise FloatingPointError("log permeability overflow")
        kappa = np.exp(log_k)
        inv_h2 = 1.0 / (h * h)
        d_main = (kappa[:-1] + kappa[1:]) * inv_h2
        off = -kappa[1:-1] * inv_h2
        ab = np.zeros((3, theta.size), dtype=np.float64)
        ab[0, 1:] = off
        ab[1, :] = d_main
        ab[2, :-1] = off
        rhs = np.ones(theta.size, dtype=np.float64)
        u = solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=False)
        return u, kappa, ab

    @classmethod
    def _generate_shared_observations(cls, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        theta_modes = rng.standard_normal(cls.N_TRUE_MODES)
        d_ref = 1024
        h_ref = 1.0 / (d_ref + 1)
        x_int = np.arange(1, d_ref + 1, dtype=np.float64) * h_ref
        x_faces = (np.arange(0, d_ref + 1, dtype=np.float64) + 0.5) * h_ref
        k_idx = np.arange(1, d_ref + 1, dtype=np.float64)
        scales = cls.TAU0 / ((k_idx * math.pi) ** cls.ALPHA)
        face_basis = math.sqrt(2.0) * np.sin(np.outer(x_faces, k_idx * math.pi)) * scales[None, :]
        theta_ref = np.zeros(d_ref, dtype=np.float64)
        theta_ref[: cls.N_TRUE_MODES] = theta_modes
        u_ref, _, _ = cls._solve_tridiag_numpy(face_basis, h_ref, theta_ref)
        M_ref = _build_1d_linear_interp_matrix(x_int, cls.SENSOR_LOCS)
        y_clean = M_ref @ u_ref
        y_obs = y_clean + rng.normal(0.0, cls.SIGMA_OBS, size=y_clean.shape)
        return theta_modes, y_obs

    def embed_modes(self, modes: np.ndarray) -> np.ndarray:
        """Embed low-frequency mode vector into this resolution's parameter space."""
        out = np.zeros(self.dim, dtype=np.float64)
        n = min(self.dim, modes.size)
        out[:n] = modes[:n]
        return out

    def solve_field(self, theta: np.ndarray) -> np.ndarray:
        t = np.asarray(theta, dtype=np.float64)
        u, _, _ = self._solve_tridiag_numpy(self.face_basis, self.h, t)
        return u

    def sensor_predictions(self, theta: np.ndarray) -> np.ndarray:
        return self.interp_mat @ self.solve_field(theta)

    def log_likelihood(self, theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(t)):
            return float("-inf")
        try:
            u, _, _ = self._solve_tridiag_numpy(self.face_basis, self.h, t)
        except Exception:
            return float("-inf")
        if not np.all(np.isfinite(u)):
            return float("-inf")
        pred = self.interp_mat @ u
        resid = (pred - self.y_obs) / self.SIGMA_OBS
        ll = -0.5 * float(np.sum(resid * resid)) - resid.size * (
            math.log(self.SIGMA_OBS) + 0.5 * math.log(2.0 * math.pi)
        )
        return ll if math.isfinite(ll) else float("-inf")

    def log_density(self, theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        ll = self.log_likelihood(t)
        if not math.isfinite(ll):
            return float("-inf")
        return ll + _standard_normal_log_prior(t)

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact O(d) adjoint gradient of log_density via a second banded solve."""
        t = np.asarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(t)):
            return float("-inf"), np.zeros_like(t)
        try:
            u, kappa, ab = self._solve_tridiag_numpy(self.face_basis, self.h, t)
        except Exception:
            return float("-inf"), np.zeros_like(t)
        if not np.all(np.isfinite(u)):
            return float("-inf"), np.zeros_like(t)

        pred = self.interp_mat @ u
        resid = (pred - self.y_obs) / self.SIGMA_OBS
        ll = -0.5 * float(np.sum(resid * resid)) - resid.size * (
            math.log(self.SIGMA_OBS) + 0.5 * math.log(2.0 * math.pi)
        )
        lp = ll + _standard_normal_log_prior(t)

        # Adjoint: A^T lam = d(ll)/du = -M^T resid / sigma
        d_ll_du = -(self.interp_mat.T @ resid) / self.SIGMA_OBS
        lam = solve_banded((1, 1), ab, d_ll_du, overwrite_ab=False, overwrite_b=False)

        # d(ll)/d(log kappa_face) = -lam^T (dA/d(log kappa_face)) u
        u_pad = np.concatenate(([0.0], u, [0.0]))
        lam_pad = np.concatenate(([0.0], lam, [0.0]))
        du_face = u_pad[1:] - u_pad[:-1]
        dlam_face = lam_pad[1:] - lam_pad[:-1]
        inv_h2 = 1.0 / (self.h * self.h)
        # Since u^T A lam = inv_h2 * sum_f kappa_f * (du_f) * (dlam_f)
        d_ll_dlogk = -(kappa * inv_h2 * du_face * dlam_face)
        grad_ll = self.face_basis.T @ d_ll_dlogk
        grad = grad_ll - t
        if not (math.isfinite(lp) and np.all(np.isfinite(grad))):
            return float("-inf"), np.zeros_like(t)
        return lp, grad

    def probe_points(self) -> list[np.ndarray]:
        rng = np.random.default_rng(self.seed + 77)
        p1 = self.embed_modes(self.theta_true_modes)
        p2 = rng.normal(0.0, 0.5, size=self.dim)
        return [np.zeros(self.dim, dtype=np.float64), p1, p2]


# ---------------------------------------------------------------------------
# Target 4: 25D Transient 2D Darcy PDE (Multi-Fidelity: 8x8, 16x16, 32x32)
# ---------------------------------------------------------------------------


def _build_2d_bilinear_interp_matrix(n_grid: int, sensor_coords: np.ndarray) -> np.ndarray:
    """Bilinear interpolation from (n_grid x n_grid) interior grid with 0 BCs to sensors."""
    h = 1.0 / (n_grid + 1)
    M = np.zeros((sensor_coords.shape[0], n_grid * n_grid), dtype=np.float64)
    for row, (xs, ys) in enumerate(sensor_coords):
        px = xs / h - 1.0
        py = ys / h - 1.0
        ix = int(math.floor(px))
        iy = int(math.floor(py))
        wx1 = px - ix
        wx0 = 1.0 - wx1
        wy1 = py - iy
        wy0 = 1.0 - wy1
        for dx, wx in ((0, wx0), (1, wx1)):
            for dy, wy in ((0, wy0), (1, wy1)):
                gx, gy = ix + dx, iy + dy
                if 0 <= gx < n_grid and 0 <= gy < n_grid:
                    M[row, gx * n_grid + gy] += wx * wy
    return M


@dataclass
class _Darcy2DGridLevel:
    n_grid: int
    h: float
    kx_basis: np.ndarray  # ((n_grid + 1) * n_grid, 25)
    ky_basis: np.ndarray  # (n_grid * (n_grid + 1), 25)
    forcing: np.ndarray   # (n_grid, n_grid)
    interp_mat: np.ndarray  # (n_sensors, n_grid * n_grid)


class Darcy2DMultiFidelityTarget:
    """25D transient 2D Darcy PDE via Method of Lines across 8x8, 16x16, 32x32 grids.

    PDE on [0, 1]^2 with u|_{\\partial\\Omega} = 0, u(x, y, 0) = 0:
        du/dt = div(kappa(x, y; theta) grad u) + f(x, y),   t in [0, T]
    with 25D whitened 5x5 sine-basis KL expansion of log kappa(x, y; theta).
    """

    N_MODES_1D = 5
    TAU0 = 0.45
    ALPHA = 1.5
    SIGMA_OBS = 0.004
    GRID_SIZES = (8, 16, 32)
    T_OBS = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)

    def __init__(
        self,
        *,
        rtol: float = 1e-4,
        atol: float = 1e-6,
        max_steps: int = 4096,
        seed: int = 20260504,
    ) -> None:
        self.case_id = "darcy_2d_mf"
        self.dim = self.N_MODES_1D * self.N_MODES_1D
        self.n_levels = len(self.GRID_SIZES)
        self.level_labels = tuple(f"{n}x{n}" for n in self.GRID_SIZES)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.contract = TaskContract(output="distribution", access=Access.MULTIFIDELITY)

        s1 = np.array([0.25, 0.50, 0.75], dtype=np.float64)
        sx, sy = np.meshgrid(s1, s1, indexing="ij")
        self.sensor_coords = np.column_stack([sx.ravel(), sy.ravel()])
        self.levels = tuple(self._build_level(n) for n in self.GRID_SIZES)

        rng = np.random.default_rng(self.seed)
        self.theta_true = rng.normal(0.0, 0.7, size=self.dim)
        preds_clean, ok, _ = self._solve_level_scipy(
            self.theta_true, level=self.n_levels - 1, max_steps=max(self.max_steps, 4096)
        )
        if not ok:
            raise RuntimeError("Failed to generate reference data for darcy_2d_mf")
        self.y_obs = preds_clean + rng.normal(0.0, self.SIGMA_OBS, size=preds_clean.shape)

    def _eval_2d_basis(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        cols: list[np.ndarray] = []
        for m in range(1, self.N_MODES_1D + 1):
            sm = np.sin(m * math.pi * xs)
            for n in range(1, self.N_MODES_1D + 1):
                scale = self.TAU0 / ((m * m + n * n) ** (0.5 * self.ALPHA))
                cols.append(2.0 * scale * sm * np.sin(n * math.pi * ys))
        return np.column_stack(cols).astype(np.float64)

    def _build_level(self, n_grid: int) -> _Darcy2DGridLevel:
        h = 1.0 / (n_grid + 1)
        xc = np.arange(1, n_grid + 1, dtype=np.float64) * h
        xf = (np.arange(0, n_grid + 1, dtype=np.float64) + 0.5) * h

        # x-faces: (n_grid + 1, n_grid)
        xx_f, yy_c = np.meshgrid(xf, xc, indexing="ij")
        kx_basis = self._eval_2d_basis(xx_f.ravel(), yy_c.ravel())

        # y-faces: (n_grid, n_grid + 1)
        xx_c, yy_f = np.meshgrid(xc, xf, indexing="ij")
        ky_basis = self._eval_2d_basis(xx_c.ravel(), yy_f.ravel())

        # forcing at cell centers: (n_grid, n_grid)
        gx, gy = np.meshgrid(xc, xc, indexing="ij")
        forcing = 4.0 * np.sin(math.pi * gx) * np.sin(math.pi * gy)

        interp_mat = _build_2d_bilinear_interp_matrix(n_grid, self.sensor_coords)
        return _Darcy2DGridLevel(
            n_grid=n_grid,
            h=h,
            kx_basis=kx_basis,
            ky_basis=ky_basis,
            forcing=forcing,
            interp_mat=interp_mat,
        )

    def _resolve_level(self, level: int) -> int:
        idx = self.n_levels + level if level < 0 else level
        if not (0 <= idx < self.n_levels):
            raise ValueError(f"level {level} out of range for {self.n_levels} levels")
        return idx

    def _solve_level_scipy(
        self,
        theta: np.ndarray,
        *,
        level: int = -1,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int | None = None,
    ) -> tuple[np.ndarray, bool, int]:
        idx = self._resolve_level(level)
        lvl = self.levels[idx]
        t = np.asarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(t)) or float(np.max(np.abs(t))) > 12.0:
            return np.zeros((self.T_OBS.size, self.sensor_coords.shape[0]), dtype=np.float64), False, 0

        log_kx = lvl.kx_basis @ t
        log_ky = lvl.ky_basis @ t
        if float(np.max(np.abs(log_kx))) > 15.0 or float(np.max(np.abs(log_ky))) > 15.0:
            return np.zeros((self.T_OBS.size, self.sensor_coords.shape[0]), dtype=np.float64), False, 0

        n = lvl.n_grid
        kx = np.exp(log_kx).reshape(n + 1, n)
        ky = np.exp(log_ky).reshape(n, n + 1)
        inv_h2 = 1.0 / (lvl.h * lvl.h)
        forcing = lvl.forcing

        def rhs(_t: float, u_flat: np.ndarray) -> np.ndarray:
            u = u_flat.reshape(n, n)
            u_pad_x = np.zeros((n + 2, n), dtype=np.float64)
            u_pad_x[1:-1, :] = u
            fx = kx * (u_pad_x[1:, :] - u_pad_x[:-1, :])

            u_pad_y = np.zeros((n, n + 2), dtype=np.float64)
            u_pad_y[:, 1:-1] = u
            fy = ky * (u_pad_y[:, 1:] - u_pad_y[:, :-1])

            du = (fx[1:, :] - fx[:-1, :] + fy[:, 1:] - fy[:, :-1]) * inv_h2 + forcing
            return du.ravel()

        r_tol = self.rtol if rtol is None else float(rtol)
        a_tol = self.atol if atol is None else float(atol)
        step_cap = self.max_steps if max_steps is None else int(max_steps)

        u_obs, ok, num_steps = _integrate_with_step_cap(
            RK45,
            rhs,
            self.T_OBS,
            np.zeros(n * n, dtype=np.float64),
            rtol=r_tol,
            atol=a_tol,
            max_steps=step_cap,
        )
        if not ok:
            return np.zeros((self.T_OBS.size, self.sensor_coords.shape[0]), dtype=np.float64), False, num_steps

        preds = u_obs @ lvl.interp_mat.T
        if not np.all(np.isfinite(preds)):
            return np.zeros((self.T_OBS.size, self.sensor_coords.shape[0]), dtype=np.float64), False, num_steps
        return preds, True, num_steps

    def log_prob_and_steps(self, theta: np.ndarray, level: int = -1) -> tuple[float, int]:
        t = np.asarray(theta, dtype=np.float64)
        preds, ok, num_steps = self._solve_level_scipy(t, level=level)
        if not ok:
            return float("-inf"), num_steps
        resid = (preds - self.y_obs) / self.SIGMA_OBS
        ll = -0.5 * float(np.sum(resid * resid)) - resid.size * (
            math.log(self.SIGMA_OBS) + 0.5 * math.log(2.0 * math.pi)
        )
        lp = ll + _standard_normal_log_prior(t)
        return (lp if math.isfinite(lp) else float("-inf")), num_steps

    def log_likelihood(self, theta: np.ndarray, level: int = -1) -> float:
        t = np.asarray(theta, dtype=np.float64)
        preds, ok, _ = self._solve_level_scipy(t, level=level)
        if not ok:
            return float("-inf")
        resid = (preds - self.y_obs) / self.SIGMA_OBS
        ll = -0.5 * float(np.sum(resid * resid)) - resid.size * (
            math.log(self.SIGMA_OBS) + 0.5 * math.log(2.0 * math.pi)
        )
        return ll if math.isfinite(ll) else float("-inf")

    def log_density(self, theta: np.ndarray, level: int = -1) -> float:
        lp, _ = self.log_prob_and_steps(theta, level=level)
        return lp

    def log_density_gradient(self, theta: np.ndarray, level: int = -1) -> tuple[float, np.ndarray]:
        return _finite_diff_grad(lambda x: self.log_density(x, level=level), theta, eps=1e-5)

    def make_oracle(self) -> MeteredMultiFidelityOracle:
        return MeteredMultiFidelityOracle(self)

    def probe_points(self) -> list[np.ndarray]:
        return [
            np.zeros(self.dim, dtype=np.float64),
            self.theta_true.copy(),
            0.5 * self.theta_true,
        ]


# ---------------------------------------------------------------------------
# Target 5: 4D 3-Level Stiff Robertson Multi-Fidelity Hierarchy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobertsonFidelitySpec:
    label: str
    jax_solver: str  # "Kvaerno3" or "Kvaerno5"
    rtol: float
    atol: float


class RobertsonMultiFidelityTarget:
    """4D 3-level stiff ODE hierarchy for multi-fidelity delayed acceptance.

    Levels:
    - Level 0: loose Kvaerno3 (rtol=1e-2, atol=1e-4) / SciPy BDF mirror
    - Level 1: mid Kvaerno3   (rtol=1e-4, atol=1e-6) / SciPy BDF mirror
    - Level 2: tight Kvaerno5 (rtol=1e-7, atol=1e-9) / SciPy BDF mirror
    """

    LEVEL_SPECS: tuple[RobertsonFidelitySpec, ...] = (
        RobertsonFidelitySpec("kvaerno3_loose", "Kvaerno3", rtol=1e-2, atol=1e-6),
        RobertsonFidelitySpec("kvaerno3_mid", "Kvaerno3", rtol=1e-4, atol=1e-8),
        RobertsonFidelitySpec("kvaerno5_tight", "Kvaerno5", rtol=1e-7, atol=1e-9),
    )

    def __init__(self, *, seed: int = 20260501, max_steps: int = 4096) -> None:
        self.base = StiffRobertsonTarget(rtol=1e-7, atol=1e-9, max_steps=max_steps, seed=seed)
        self.case_id = "robertson_mf"
        self.dim = self.base.dim
        self.n_levels = len(self.LEVEL_SPECS)
        self.level_labels = tuple(s.label for s in self.LEVEL_SPECS)
        self.contract = TaskContract(output="distribution", access=Access.MULTIFIDELITY)

    def _resolve_level(self, level: int) -> int:
        idx = self.n_levels + level if level < 0 else level
        if not (0 <= idx < self.n_levels):
            raise ValueError(f"level {level} out of range for {self.n_levels} levels")
        return idx

    def log_prob_and_steps(self, theta: np.ndarray, level: int = -1) -> tuple[float, int]:
        spec = self.LEVEL_SPECS[self._resolve_level(level)]
        return self.base.log_prob_and_steps(theta, rtol=spec.rtol, atol=spec.atol)

    def log_density(self, theta: np.ndarray, level: int = -1) -> float:
        lp, _ = self.log_prob_and_steps(theta, level=level)
        return lp

    def log_density_gradient(self, theta: np.ndarray, level: int = -1) -> tuple[float, np.ndarray]:
        return _finite_diff_grad(lambda x: self.log_density(x, level=level), theta, eps=1e-5)

    def make_oracle(self) -> MeteredMultiFidelityOracle:
        return MeteredMultiFidelityOracle(self)

    def probe_points(self) -> list[np.ndarray]:
        return self.base.probe_points()


# ---------------------------------------------------------------------------
# Lazy JAX + Diffrax FP64 Implementations & Parity Verification
# ---------------------------------------------------------------------------


@dataclass
class JaxSciMLTargetBundle:
    """Lazy JAX + Diffrax FP64 callable bundle for a SciML target."""

    case_id: str
    dim: int
    log_prob_and_steps: Callable[[Any], tuple[Any, Any]]
    log_density: Callable[[Any], Any]
    value_and_grad: Callable[[Any], tuple[Any, Any]]
    level_log_prob_and_steps: tuple[Callable[[Any], tuple[Any, Any]], ...] = ()


def _require_jax_fp64() -> tuple[Any, Any, Any]:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    if not jax.config.jax_enable_x64:
        raise RuntimeError("JAX FP64 (jax_enable_x64) must be enabled for SciML targets")
    import diffrax

    return jax, jnp, diffrax


def _wrap_safe_scalar_log_density(
    jax: Any,
    jnp: Any,
    eval_fn: Callable[[Any], tuple[Any, Any]],
) -> Callable[[Any], Any]:
    """Wrap `(lp_safe, ok)` with a custom VJP guaranteeing `-inf` value and exact `0.0` grads on failure.

    Combines with double-`jnp.where` inside `eval_fn` so failed ODE solves (e.g. max_steps
    exhaustion or non-finite trajectories) never leak NaN into reverse-mode gradients.
    """

    @jax.custom_vjp
    def _safe_lp(theta: Any) -> Any:
        lp_safe, ok = eval_fn(theta)
        return jnp.where(ok, lp_safe, -jnp.inf)

    def _fwd(theta: Any) -> tuple[Any, tuple[Any, Any]]:
        lp_safe, ok = eval_fn(theta)
        out = jnp.where(ok, lp_safe, -jnp.inf)
        return out, (theta, ok)

    def _bwd(res: tuple[Any, Any], g: Any) -> tuple[Any]:
        theta, ok = res
        _, vjp_fn = jax.vjp(lambda x: eval_fn(x)[0], theta)
        (raw_grad,) = vjp_fn(jnp.where(ok, g, jnp.asarray(0.0, dtype=jnp.float64)))
        grad_ok = ok & jnp.all(jnp.isfinite(raw_grad))
        safe_grad = jnp.where(grad_ok, raw_grad, jnp.zeros_like(raw_grad))
        return (safe_grad,)

    _safe_lp.defvjp(_fwd, _bwd)
    return _safe_lp


def make_jax_sciml_target(
    target: (
        StiffRobertsonTarget
        | StiffFHNNeuronTarget
        | Darcy1DNestedTarget
        | Darcy2DMultiFidelityTarget
        | RobertsonMultiFidelityTarget
    ),
    *,
    max_steps_override: int | None = None,
) -> JaxSciMLTargetBundle:
    """Build lazy JAX + Diffrax FP64 closures for any Slice 5 SciML target."""
    jax, jnp, diffrax = _require_jax_fp64()

    def _jax_std_normal_prior(theta: Any) -> Any:
        return -0.5 * jnp.sum(theta * theta) - 0.5 * theta.shape[0] * math.log(2.0 * math.pi)

    if isinstance(target, StiffRobertsonTarget):
        return _make_jax_robertson(
            jax,
            jnp,
            diffrax,
            target,
            solver_name="Kvaerno5",
            rtol=target.rtol,
            atol=target.atol,
            max_steps=target.max_steps if max_steps_override is None else int(max_steps_override),
            prior_fn=_jax_std_normal_prior,
        )

    if isinstance(target, StiffFHNNeuronTarget):
        t_obs = jnp.asarray(target.t_obs, dtype=jnp.float64)
        v_obs = jnp.asarray(target.v_obs, dtype=jnp.float64)
        sigma = jnp.asarray(target.SIGMA_OBS, dtype=jnp.float64)
        w0 = jnp.asarray(target.w0, dtype=jnp.float64)
        max_steps = target.max_steps if max_steps_override is None else int(max_steps_override)
        solver = diffrax.Kvaerno5()
        stepsize_controller = diffrax.PIDController(rtol=target.rtol, atol=target.atol)
        saveat = diffrax.SaveAt(ts=t_obs)

        def _fhn_rhs(_t: Any, y: Any, args: Any) -> Any:
            a, b, curr, inv_eps = args
            v, w = y[0], y[1]
            dv = inv_eps * (v - (v * v * v) / 3.0 - w + curr)
            dw = v + a - b * w
            return jnp.stack([dv, dw])

        term = diffrax.ODETerm(_fhn_rhs)

        def _eval_fhn(theta: Any) -> tuple[Any, Any, Any]:
            th = jnp.asarray(theta, dtype=jnp.float64)
            in_bounds = jnp.all(jnp.isfinite(th)) & (jnp.max(jnp.abs(th)) <= 15.0)
            th_safe = jnp.where(in_bounds, th, jnp.zeros_like(th))
            a = 0.7 + 0.15 * th_safe[0]
            b = 0.8 + 0.15 * th_safe[1]
            curr = 0.5 + 0.20 * th_safe[2]
            eps = 0.02 * jnp.exp(0.45 * th_safe[3])
            v0 = -1.0 + 0.40 * th_safe[4]
            y0 = jnp.stack([v0, w0])
            sol = diffrax.diffeqsolve(
                term,
                solver,
                t0=0.0,
                t1=float(target.t_obs[-1]),
                dt0=1e-4,
                y0=y0,
                args=(a, b, curr, 1.0 / eps),
                saveat=saveat,
                stepsize_controller=stepsize_controller,
                max_steps=max_steps,
                throw=False,
            )
            num_steps = sol.stats["num_steps"]
            v_eval = sol.ys[:, 0]
            ok = in_bounds & (sol.result == diffrax.RESULTS.successful) & jnp.all(jnp.isfinite(v_eval))
            safe_v = jnp.where(ok, v_eval, jnp.zeros_like(v_eval))
            resid = (safe_v - v_obs) / sigma
            ll = -0.5 * jnp.sum(resid * resid) - v_obs.shape[0] * (
                jnp.log(sigma) + 0.5 * math.log(2.0 * math.pi)
            )
            lp_safe = ll + _jax_std_normal_prior(th_safe)
            return lp_safe, ok, num_steps

        log_density = _wrap_safe_scalar_log_density(
            jax, jnp, lambda th: _eval_fhn(th)[:2]
        )

        def log_prob_and_steps(theta: Any) -> tuple[Any, Any]:
            lp_safe, ok, num_steps = _eval_fhn(theta)
            return jnp.where(ok, lp_safe, -jnp.inf), num_steps

        return JaxSciMLTargetBundle(
            case_id=target.case_id,
            dim=target.dim,
            log_prob_and_steps=log_prob_and_steps,
            log_density=log_density,
            value_and_grad=jax.value_and_grad(log_density),
        )

    if isinstance(target, Darcy1DNestedTarget):
        face_basis = jnp.asarray(target.face_basis, dtype=jnp.float64)
        interp_mat = jnp.asarray(target.interp_mat, dtype=jnp.float64)
        y_obs = jnp.asarray(target.y_obs, dtype=jnp.float64)
        rhs = jnp.ones((target.dim, 1), dtype=jnp.float64)
        inv_h2 = jnp.asarray(1.0 / (target.h * target.h), dtype=jnp.float64)
        sigma = jnp.asarray(target.SIGMA_OBS, dtype=jnp.float64)
        zero_pad = jnp.zeros((1,), dtype=jnp.float64)

        def _eval_darcy1d(theta: Any) -> tuple[Any, Any]:
            th = jnp.asarray(theta, dtype=jnp.float64)
            log_k = face_basis @ th
            ok_in = jnp.all(jnp.isfinite(th)) & jnp.all(jnp.isfinite(log_k)) & (jnp.max(jnp.abs(log_k)) <= 40.0)
            safe_log_k = jnp.where(ok_in, log_k, jnp.zeros_like(log_k))
            kappa = jnp.exp(safe_log_k)
            d_main = (kappa[:-1] + kappa[1:]) * inv_h2
            off = -kappa[1:-1] * inv_h2
            dl = jnp.concatenate([zero_pad, off])
            du = jnp.concatenate([off, zero_pad])
            u = jax.lax.linalg.tridiagonal_solve(dl, d_main, du, rhs)[:, 0]
            ok = ok_in & jnp.all(jnp.isfinite(u))
            safe_u = jnp.where(ok, u, jnp.zeros_like(u))
            pred = interp_mat @ safe_u
            resid = (pred - y_obs) / sigma
            ll = -0.5 * jnp.sum(resid * resid) - y_obs.shape[0] * (
                jnp.log(sigma) + 0.5 * math.log(2.0 * math.pi)
            )
            lp_safe = ll + _jax_std_normal_prior(jnp.where(ok_in, th, jnp.zeros_like(th)))
            return lp_safe, ok

        log_density = _wrap_safe_scalar_log_density(jax, jnp, _eval_darcy1d)

        def log_prob_and_steps(theta: Any) -> tuple[Any, Any]:
            lp_safe, ok = _eval_darcy1d(theta)
            return jnp.where(ok, lp_safe, -jnp.inf), jnp.asarray(1, dtype=jnp.int32)

        return JaxSciMLTargetBundle(
            case_id=target.case_id,
            dim=target.dim,
            log_prob_and_steps=log_prob_and_steps,
            log_density=log_density,
            value_and_grad=jax.value_and_grad(log_density),
        )

    if isinstance(target, Darcy2DMultiFidelityTarget):
        t_obs = jnp.asarray(target.T_OBS, dtype=jnp.float64)
        y_obs = jnp.asarray(target.y_obs, dtype=jnp.float64)
        sigma = jnp.asarray(target.SIGMA_OBS, dtype=jnp.float64)
        max_steps = target.max_steps if max_steps_override is None else int(max_steps_override)
        solver = diffrax.Tsit5()
        stepsize_controller = diffrax.PIDController(rtol=target.rtol, atol=target.atol)
        saveat = diffrax.SaveAt(ts=t_obs)

        def _make_level_fns(lvl: _Darcy2DGridLevel) -> tuple[Callable[[Any], tuple[Any, Any]], Callable[[Any], Any]]:
            n = lvl.n_grid
            inv_h2 = jnp.asarray(1.0 / (lvl.h * lvl.h), dtype=jnp.float64)
            kx_basis = jnp.asarray(lvl.kx_basis, dtype=jnp.float64)
            ky_basis = jnp.asarray(lvl.ky_basis, dtype=jnp.float64)
            forcing = jnp.asarray(lvl.forcing, dtype=jnp.float64)
            interp_mat = jnp.asarray(lvl.interp_mat, dtype=jnp.float64)
            u0 = jnp.zeros((n, n), dtype=jnp.float64)

            def _rhs(_t: Any, u: Any, args: Any) -> Any:
                kx, ky = args
                u_px = jnp.pad(u, ((1, 1), (0, 0)))
                fx = kx * (u_px[1:, :] - u_px[:-1, :])
                u_py = jnp.pad(u, ((0, 0), (1, 1)))
                fy = ky * (u_py[:, 1:] - u_py[:, :-1])
                return (fx[1:, :] - fx[:-1, :] + fy[:, 1:] - fy[:, :-1]) * inv_h2 + forcing

            term = diffrax.ODETerm(_rhs)

            def _eval_lvl(theta: Any) -> tuple[Any, Any, Any]:
                th = jnp.asarray(theta, dtype=jnp.float64)
                in_bounds = jnp.all(jnp.isfinite(th)) & (jnp.max(jnp.abs(th)) <= 12.0)
                th_safe = jnp.where(in_bounds, th, jnp.zeros_like(th))
                log_kx = kx_basis @ th_safe
                log_ky = ky_basis @ th_safe
                ok_k = in_bounds & (jnp.max(jnp.abs(log_kx)) <= 15.0) & (jnp.max(jnp.abs(log_ky)) <= 15.0)
                kx = jnp.exp(jnp.where(ok_k, log_kx, jnp.zeros_like(log_kx))).reshape((n + 1, n))
                ky = jnp.exp(jnp.where(ok_k, log_ky, jnp.zeros_like(log_ky))).reshape((n, n + 1))
                sol = diffrax.diffeqsolve(
                    term,
                    solver,
                    t0=0.0,
                    t1=float(target.T_OBS[-1]),
                    dt0=min(1e-3, 0.2 * lvl.h * lvl.h),
                    y0=u0,
                    args=(kx, ky),
                    saveat=saveat,
                    stepsize_controller=stepsize_controller,
                    max_steps=max_steps,
                    throw=False,
                )
                num_steps = sol.stats["num_steps"]
                ok = ok_k & (sol.result == diffrax.RESULTS.successful) & jnp.all(jnp.isfinite(sol.ys))
                safe_ys = jnp.where(ok, sol.ys, jnp.zeros_like(sol.ys))
                u_flat = safe_ys.reshape((t_obs.shape[0], n * n))
                preds = u_flat @ interp_mat.T
                resid = (preds - y_obs) / sigma
                ll = -0.5 * jnp.sum(resid * resid) - y_obs.size * (
                    jnp.log(sigma) + 0.5 * math.log(2.0 * math.pi)
                )
                lp_safe = ll + _jax_std_normal_prior(th_safe)
                return lp_safe, ok, num_steps

            lp_fn = _wrap_safe_scalar_log_density(jax, jnp, lambda th: _eval_lvl(th)[:2])

            def lp_steps(theta: Any) -> tuple[Any, Any]:
                lp_safe, ok, num_steps = _eval_lvl(theta)
                return jnp.where(ok, lp_safe, -jnp.inf), num_steps

            return lp_steps, lp_fn

        lvl_pairs = [_make_level_fns(lvl) for lvl in target.levels]
        fine_lp_steps, fine_lp = lvl_pairs[-1]
        return JaxSciMLTargetBundle(
            case_id=target.case_id,
            dim=target.dim,
            log_prob_and_steps=fine_lp_steps,
            log_density=fine_lp,
            value_and_grad=jax.value_and_grad(fine_lp),
            level_log_prob_and_steps=tuple(p[0] for p in lvl_pairs),
        )

    if isinstance(target, RobertsonMultiFidelityTarget):
        bundles = [
            _make_jax_robertson(
                jax,
                jnp,
                diffrax,
                target.base,
                solver_name=spec.jax_solver,
                rtol=spec.rtol,
                atol=spec.atol,
                max_steps=target.base.max_steps if max_steps_override is None else int(max_steps_override),
                prior_fn=_jax_std_normal_prior,
            )
            for spec in target.LEVEL_SPECS
        ]
        fine = bundles[-1]
        return JaxSciMLTargetBundle(
            case_id=target.case_id,
            dim=target.dim,
            log_prob_and_steps=fine.log_prob_and_steps,
            log_density=fine.log_density,
            value_and_grad=fine.value_and_grad,
            level_log_prob_and_steps=tuple(b.log_prob_and_steps for b in bundles),
        )

    raise TypeError(f"unsupported SciML target type: {type(target)!r}")


def _make_jax_robertson(
    jax: Any,
    jnp: Any,
    diffrax: Any,
    target: StiffRobertsonTarget,
    *,
    solver_name: str,
    rtol: float,
    atol: float,
    max_steps: int,
    prior_fn: Callable[[Any], Any],
) -> JaxSciMLTargetBundle:
    t_obs = jnp.asarray(target.t_obs, dtype=jnp.float64)
    y_obs_scaled = jnp.asarray(target.y_obs_scaled, dtype=jnp.float64)
    y0 = jnp.asarray(target.y0, dtype=jnp.float64)
    k_base = jnp.asarray(target.K_BASE, dtype=jnp.float64)
    species_scale = jnp.asarray(target.SPECIES_SCALE, dtype=jnp.float64)
    sigma_base = jnp.asarray(target.SIGMA_BASE, dtype=jnp.float64)

    solver = diffrax.Kvaerno5() if solver_name == "Kvaerno5" else diffrax.Kvaerno3()
    stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
    saveat = diffrax.SaveAt(ts=t_obs)

    def _rob_rhs(_t: Any, y: Any, args: Any) -> Any:
        k1, k2, k3 = args
        y1, y2, y3 = y[0], y[1], y[2]
        dy1 = -k1 * y1 + k3 * y2 * y3
        dy2 = k1 * y1 - k2 * y2 * y2 - k3 * y2 * y3
        dy3 = k2 * y2 * y2
        return jnp.stack([dy1, dy2, dy3])

    term = diffrax.ODETerm(_rob_rhs)

    def _eval_rob(theta: Any) -> tuple[Any, Any, Any]:
        th = jnp.asarray(theta, dtype=jnp.float64)
        in_bounds = jnp.all(jnp.isfinite(th)) & (jnp.max(jnp.abs(th)) <= 25.0)
        th_safe = jnp.where(in_bounds, th, jnp.zeros_like(th))
        k1 = k_base[0] * jnp.exp(th_safe[0])
        k2 = k_base[1] * jnp.exp(th_safe[1])
        k3 = k_base[2] * jnp.exp(th_safe[2])
        sigma = sigma_base * jnp.exp(th_safe[3])
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=0.0,
            t1=float(target.t_obs[-1]),
            dt0=1e-6,
            y0=y0,
            args=(k1, k2, k3),
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            max_steps=max_steps,
            throw=False,
        )
        num_steps = sol.stats["num_steps"]
        ok = in_bounds & (sol.result == diffrax.RESULTS.successful) & jnp.all(jnp.isfinite(sol.ys))
        safe_ys = jnp.where(ok, sol.ys, jnp.zeros_like(sol.ys))
        resid = (safe_ys * species_scale[None, :] - y_obs_scaled) / sigma
        ll = -0.5 * jnp.sum(resid * resid) - y_obs_scaled.size * (
            jnp.log(sigma) + 0.5 * math.log(2.0 * math.pi)
        )
        lp_safe = ll + prior_fn(th_safe)
        return lp_safe, ok, num_steps

    log_density = _wrap_safe_scalar_log_density(jax, jnp, lambda th: _eval_rob(th)[:2])

    def log_prob_and_steps(theta: Any) -> tuple[Any, Any]:
        lp_safe, ok, num_steps = _eval_rob(theta)
        return jnp.where(ok, lp_safe, -jnp.inf), num_steps

    return JaxSciMLTargetBundle(
        case_id=target.case_id,
        dim=target.dim,
        log_prob_and_steps=log_prob_and_steps,
        log_density=log_density,
        value_and_grad=jax.value_and_grad(log_density),
    )


@dataclass(frozen=True)
class SciMLParityPoint:
    case_id: str
    level_label: str
    max_abs_lp_diff: float
    max_abs_delta_lp_diff: float
    tolerance: float
    passed: bool
    jax_steps: tuple[int, ...]
    scipy_steps: tuple[int, ...]


def check_sciml_jax_scipy_parity(
    targets: tuple[Any, ...] | None = None,
) -> list[SciMLParityPoint]:
    """Verify JAX+Diffrax FP64 vs. SciPy FP64 log-density values and differences across all targets."""
    jax, jnp, _ = _require_jax_fp64()
    if targets is None:
        targets = (
            StiffRobertsonTarget(),
            StiffFHNNeuronTarget(),
            Darcy1DNestedTarget(dim=32),
            Darcy1DNestedTarget(dim=128),
            Darcy1DNestedTarget(dim=512),
            Darcy2DMultiFidelityTarget(),
            RobertsonMultiFidelityTarget(),
        )

    reports: list[SciMLParityPoint] = []
    for target in targets:
        bundle = make_jax_sciml_target(target)
        probes = target.probe_points()

        if isinstance(target, (Darcy2DMultiFidelityTarget, RobertsonMultiFidelityTarget)):
            for lvl_idx, label in enumerate(target.level_labels):
                jax_fn = jax.jit(bundle.level_log_prob_and_steps[lvl_idx])
                j_lps: list[float] = []
                s_lps: list[float] = []
                j_steps: list[int] = []
                s_steps: list[int] = []
                for p in probes:
                    j_lp, j_st = jax_fn(jnp.asarray(p, dtype=jnp.float64))
                    s_lp, s_st = target.log_prob_and_steps(p, level=lvl_idx)
                    j_lps.append(float(j_lp))
                    s_lps.append(float(s_lp))
                    j_steps.append(int(j_st))
                    s_steps.append(int(s_st))
                # Loose coarse ODE tolerances naturally differ more between Kvaerno3 and BDF
                tol = (
                    2e-1
                    if (isinstance(target, RobertsonMultiFidelityTarget) and lvl_idx == 0)
                    else (
                        5e-2
                        if (isinstance(target, RobertsonMultiFidelityTarget) and lvl_idx == 1)
                        else (2e-2 if isinstance(target, Darcy2DMultiFidelityTarget) else 5e-3)
                    )
                )
                all_finite = all(math.isfinite(v) for v in j_lps) and all(
                    math.isfinite(v) for v in s_lps
                )
                if all_finite:
                    abs_diff = max(abs(a - b) for a, b in zip(j_lps, s_lps))
                    delta_diff = max(
                        abs((j_lps[i] - j_lps[0]) - (s_lps[i] - s_lps[0]))
                        for i in range(1, len(probes))
                    )
                else:
                    abs_diff = float("inf")
                    delta_diff = float("inf")
                reports.append(
                    SciMLParityPoint(
                        case_id=target.case_id,
                        level_label=label,
                        max_abs_lp_diff=abs_diff,
                        max_abs_delta_lp_diff=delta_diff,
                        tolerance=tol,
                        passed=all_finite and abs_diff <= tol and delta_diff <= tol,
                        jax_steps=tuple(j_steps),
                        scipy_steps=tuple(s_steps),
                    )
                )
        else:
            jax_fn = jax.jit(bundle.log_prob_and_steps)
            j_lps = []
            s_lps = []
            j_steps = []
            s_steps = []
            for p in probes:
                j_lp, j_st = jax_fn(jnp.asarray(p, dtype=jnp.float64))
                if hasattr(target, "log_prob_and_steps"):
                    s_lp, s_st = target.log_prob_and_steps(p)
                else:
                    s_lp, s_st = target.log_density(p), 1
                j_lps.append(float(j_lp))
                s_lps.append(float(s_lp))
                j_steps.append(int(j_st))
                s_steps.append(int(s_st))
            # For 1D elliptic Darcy, tridiagonal condition number scales as O(d^2),
            # so Thomas vs LAPACK dgbsv FP64 rounding scales as O(d^2 * eps_mach / sigma^2).
            tol = (
                max(1e-10, 5e-15 * (target.dim ** 2))
                if isinstance(target, Darcy1DNestedTarget)
                else 1e-2
            )
            all_finite = all(math.isfinite(v) for v in j_lps) and all(
                math.isfinite(v) for v in s_lps
            )
            if all_finite:
                abs_diff = max(abs(a - b) for a, b in zip(j_lps, s_lps))
                delta_diff = max(
                    abs((j_lps[i] - j_lps[0]) - (s_lps[i] - s_lps[0]))
                    for i in range(1, len(probes))
                )
            else:
                abs_diff = float("inf")
                delta_diff = float("inf")
            reports.append(
                SciMLParityPoint(
                    case_id=target.case_id,
                    level_label="fine",
                    max_abs_lp_diff=abs_diff,
                    max_abs_delta_lp_diff=delta_diff,
                    tolerance=tol,
                    passed=all_finite and abs_diff <= tol and delta_diff <= tol,
                    jax_steps=tuple(j_steps),
                    scipy_steps=tuple(s_steps),
                )
            )
    return reports


def build_sciml_frontier_suite() -> dict[str, Any]:
    """Instantiate the full 5-family SciML ODE/PDE Frontier suite."""
    return {
        "stiff_robertson": StiffRobertsonTarget(),
        "stiff_fhn_neuron": StiffFHNNeuronTarget(),
        "darcy_1d_nested_32": Darcy1DNestedTarget(dim=32),
        "darcy_1d_nested_128": Darcy1DNestedTarget(dim=128),
        "darcy_1d_nested_512": Darcy1DNestedTarget(dim=512),
        "darcy_2d_mf": Darcy2DMultiFidelityTarget(),
        "robertson_mf": RobertsonMultiFidelityTarget(),
    }
