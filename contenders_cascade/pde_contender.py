"""Cascade `pde` contender: structure probes + closed-form propagators + QMC Feynman-Kac fallback.

Entry point: `solve_cascade_pde(oracle, rng) -> evaluator(x, t)`, the `PDEMethodFn`
signature consumed by `apin_eval.pde_solution.run_pde_method`.

The solver reads only the published operator (`oracle.kind`, `oracle.pde_params`,
`oracle.dim`, `oracle.t_horizon`, `oracle.boundary_time`, the domain box) and the
boundary data through `oracle.boundary_value`. It never reads a case id.

Dispatch is decided by probes of the boundary data, not by case identity:

* **Quadratic probe.** A central-difference stencil at domain scale recovers the
  constant, gradient and full dense Hessian of the boundary function; a held-out
  check at random points decides whether the boundary is quadratic to rounding.
* **HJB** `-u_t - nu Lap u + kappa |grad u|^2 = 0`: a quadratic terminal cost gives the
  matrix Riccati solution in closed form in the Hessian eigenbasis (dense cross-terms
  handled by the rotation). Otherwise: Cole-Hopf with scrambled-Sobol antithetic QMC.
* **Fokker-Planck (log density)** for `dX = -A (X - mu) dt + Sigma^{1/2} dW`: a quadratic
  initial log-density stays Gaussian; mean and covariance follow the Lyapunov flow,
  evaluated from an eigendecomposition of A (Van Loan `expm` fallback when A is not
  diagonalizable). Otherwise: reverse-map QMC Feynman-Kac.
* **Black-Scholes-type linear parabolic** `u = e^{-r tau} E[g(x + tau b + sqrt(tau) L Z)]`:
  an active-subspace probe of g. If g is a verified ridge function `phi(w^T x)`, the
  expectation is a 1-D Gaussian integral computed on one shared fine grid. Otherwise:
  Sobol QMC with antithetics and a fitted linear-payoff control variate.
"""

from __future__ import annotations

import ctypes
import json
import math
import weakref
from typing import Any, Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import qmc

from contenders_cascade import _native

__all__ = ["solve_cascade_pde"]

Evaluator = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Boundary probes
# ---------------------------------------------------------------------------


class _Quadratic:
    """g(x) = c + b.x + 0.5 x^T H x, fitted by a domain-scale central-difference stencil."""

    def __init__(self, c: float, b: np.ndarray, hess: np.ndarray, rel_resid: float) -> None:
        self.c = c
        self.b = b
        self.hess = hess
        self.rel_resid = rel_resid

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.c + x @ self.b + 0.5 * np.einsum("ni,ij,nj->n", x, self.hess, x)


def _probe_quadratic(oracle: Any, rng: np.random.Generator) -> _Quadratic:
    lo = np.asarray(oracle.domain_lo, dtype=np.float64)
    hi = np.asarray(oracle.domain_hi, dtype=np.float64)
    d = lo.size
    x0 = 0.5 * (lo + hi)
    h = 0.25 * (hi - lo)
    eye = np.eye(d)
    iu, ju = np.triu_indices(d, 1)
    pts = [x0[None, :], x0 + h * eye, x0 - h * eye]
    sh_i = h[iu][:, None] * eye[iu]
    sh_j = h[ju][:, None] * eye[ju]
    pts += [x0 + sh_i + sh_j, x0 + sh_i - sh_j, x0 - sh_i + sh_j, x0 - sh_i - sh_j]
    # held-out verification points
    n_chk = 16
    x_chk = lo + rng.random((n_chk, d)) * (hi - lo)
    pts.append(x_chk)
    vals = oracle.boundary_value(np.vstack(pts))
    f0 = float(vals[0])
    fp = vals[1 : 1 + d]
    fm = vals[1 + d : 1 + 2 * d]
    k = 1 + 2 * d
    npair = iu.size
    fpp, fpm, fmp, fmm = (vals[k + q * npair : k + (q + 1) * npair] for q in range(4))
    g_chk = vals[k + 4 * npair :]
    grad0 = (fp - fm) / (2.0 * h)
    hess = np.zeros((d, d))
    hess[np.diag_indices(d)] = (fp - 2.0 * f0 + fm) / (h * h)
    off = (fpp - fpm - fmp + fmm) / (4.0 * h[iu] * h[ju])
    hess[iu, ju] = off
    hess[ju, iu] = off
    # translate the model from x0-centred to absolute coordinates
    b = grad0 - hess @ x0
    c = f0 - grad0 @ x0 + 0.5 * x0 @ hess @ x0
    quad = _Quadratic(c, b, hess, 0.0)
    pred = quad(x_chk)
    scale = max(float(np.max(np.abs(g_chk))), float(np.max(np.abs(vals[: 1 + 2 * d]))), 1e-300)
    quad.rel_resid = float(np.max(np.abs(pred - g_chk))) / scale
    return quad


def _is_quadratic(q: _Quadratic) -> bool:
    return q.rel_resid <= 1e-9


def _tau_of(oracle: Any, t: np.ndarray) -> np.ndarray:
    """Time distance from the boundary slice, clipped to the horizon."""
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    if float(oracle.boundary_time) == 0.0:
        return np.clip(t, 0.0, oracle.t_horizon)
    return np.clip(float(oracle.boundary_time) - t, 0.0, oracle.t_horizon)


def _sobol_normals(d: int, n: int, rng: np.random.Generator) -> np.ndarray:
    m = int(math.ceil(math.log2(max(2, n))))
    u = qmc.Sobol(d, scramble=True, seed=rng).random_base2(m)[:n]
    return ndtri(np.clip(u, 1e-12, 1.0 - 1e-12))


# ---------------------------------------------------------------------------
# HJB: -u_t - nu Lap u + kappa |grad u|^2 = 0, u(., T) = g
# ---------------------------------------------------------------------------


_KAPPA_HEAT = 1e-12  # |kappa| below this: the HJB operator is the heat equation


def _log1p_over_x(x: np.ndarray) -> np.ndarray:
    """log(1 + x) / x, continuous at x = 0 (value 1) and accurate for tiny |x|."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-6
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 - 0.5 * x + x * x / 3.0, np.log1p(safe) / safe)


def _hjb(oracle: Any, rng: np.random.Generator) -> Evaluator:
    params = oracle.pde_params
    nu = float(params.get("diffusion_coeff", 1.0))
    kappa = float(params.get("quad_grad_coeff", 1.0))
    heat = abs(kappa) < _KAPPA_HEAT  # kappa -> 0: u = E[g(x + sqrt(2 nu tau) Z)] exactly
    quad = _probe_quadratic(oracle, rng)
    if _is_quadratic(quad):
        h_eig, vecs = np.linalg.eigh(0.5 * (quad.hess + quad.hess.T))
        b_rot = vecs.T @ quad.b
        c0 = quad.c

        def eval_riccati(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            x = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tau = _tau_of(oracle, t_eval)[:, None]
            y = x @ vecs
            if heat:
                # heat-equation limit: u = g(x) + nu tau tr(H)
                terms = 0.5 * h_eig * y * y + b_rot * y + nu * tau * h_eig[None, :]
                return c0 + np.sum(terms, axis=1)
            xk = 2.0 * kappa * tau * h_eig[None, :]
            a = 1.0 + xk
            terms = 0.5 * h_eig * y * y / a + b_rot * y / a - kappa * tau * b_rot * b_rot / a
            # (nu / (2 kappa)) log(a) == nu tau h * log1p(xk) / xk, stable as kappa -> 0
            terms += nu * tau * h_eig[None, :] * _log1p_over_x(xk)
            return c0 + np.sum(terms, axis=1)

        return eval_riccati

    # Non-quadratic terminal cost: Cole-Hopf u = -(nu/kappa) log E exp(-(kappa/nu) g(x + sqrt(2 nu tau) Z)).
    d = oracle.dim
    z_half = _sobol_normals(d, 1024, rng)
    z = np.vstack([z_half, -z_half])

    def eval_cole_hopf(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        tau = _tau_of(oracle, t_eval)
        out = np.empty(len(x))
        for i in range(len(x)):
            if tau[i] <= 1e-14:
                out[i] = float(oracle.boundary_value(x[i : i + 1])[0])
                continue
            pts = x[i] + math.sqrt(2.0 * nu * tau[i]) * z
            oracle.record_sde_paths(len(pts))
            gv = oracle.boundary_value(pts)
            if heat:
                out[i] = float(np.mean(gv))
            else:
                out[i] = -(nu / kappa) * (float(logsumexp(-(kappa / nu) * gv)) - math.log(len(pts)))
        return out

    return eval_cole_hopf


# ---------------------------------------------------------------------------
# Fokker-Planck log-density for dX = -A (X - mu) dt + Sigma^{1/2} dW
# ---------------------------------------------------------------------------


class _OUPropagator:
    """exp(-A t) and C(t) = int_0^t exp(-A s) Sigma exp(-A^T s) ds for many t at once."""

    def __init__(self, a_mat: np.ndarray, sigma: np.ndarray) -> None:
        self.a = a_mat
        self.sigma = sigma
        lam, v = np.linalg.eig(a_mat)
        self.ok = bool(np.linalg.cond(v) < 1e8)
        if self.ok:
            v_inv = np.linalg.inv(v)
            self.lam = lam
            self.v = v
            self.v_inv = v_inv
            self.s_rot = v_inv @ sigma @ v_inv.conj().T
            self.lsum = lam[:, None] + lam.conj()[None, :]

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if self.ok:
            e = np.exp(-self.lam * t)
            ea = (self.v * e) @ self.v_inv
            ls = self.lsum
            small = np.abs(ls * t) < 1e-10
            fac = np.where(small, t, -np.expm1(-ls * t) / np.where(small, 1.0, ls))
            cov = self.v @ (self.s_rot * fac) @ self.v.conj().T
            return ea.real, 0.5 * (cov.real + cov.real.T)
        d = self.a.shape[0]
        blk = np.zeros((2 * d, 2 * d))
        blk[:d, :d] = -self.a
        blk[:d, d:] = self.sigma
        blk[d:, d:] = self.a.T
        e = expm(blk * t)
        ea = e[:d, :d]
        cov = e[:d, d:] @ ea.T
        return ea, 0.5 * (cov + cov.T)


def _fokker_planck(oracle: Any, rng: np.random.Generator) -> Evaluator:
    params = oracle.pde_params
    a_mat = np.asarray(params["A"], dtype=np.float64)
    sigma = np.asarray(params["Sigma"], dtype=np.float64)
    mu = np.asarray(params["mu"], dtype=np.float64)
    d = oracle.dim
    prop = _OUPropagator(a_mat, sigma)
    quad = _probe_quadratic(oracle, rng)
    neg_h = -0.5 * (quad.hess + quad.hess.T)
    gaussian = _is_quadratic(quad) and bool(np.all(np.linalg.eigvalsh(neg_h) > 0.0))
    if gaussian:
        p0 = np.linalg.inv(neg_h)
        m0 = p0 @ quad.b
        # log p0 = K - 0.5 (x - m0)^T P0^{-1} (x - m0);  log total mass = K + 0.5 log det(2 pi P0)
        k_const = quad.c + 0.5 * float(m0 @ neg_h @ m0)
        _, ld0 = np.linalg.slogdet(2.0 * math.pi * p0)
        log_mass = k_const + 0.5 * ld0

        def eval_gauss(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            x = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tau = _tau_of(oracle, t_eval)
            uniq, inv = np.unique(tau, return_inverse=True)
            out = np.empty(len(x))
            # one propagation + Cholesky factorization per distinct time, shared by its points
            for k, tk in enumerate(uniq):
                rows = np.flatnonzero(inv == k)
                ea, c_t = prop.at(float(tk))
                cov_k = ea @ p0 @ ea.T + c_t
                fac = cho_factor(cov_k, lower=True, check_finite=False)
                diff = x[rows] - (mu + ea @ (m0 - mu))
                sol = cho_solve(fac, diff.T, check_finite=False).T
                ld = d * math.log(2.0 * math.pi) + 2.0 * float(np.sum(np.log(np.diag(fac[0]))))
                out[rows] = log_mass - 0.5 * ld - 0.5 * np.sum(diff * sol, axis=1)
            return out

        return eval_gauss

    # General initial density: p(x, t) = det(e^{A t}) E_z[p0(e^{A t}(x - mu - L_t z) + mu)].
    z_half = _sobol_normals(d, 1024, rng)
    z = np.vstack([z_half, -z_half])
    tr_a = float(np.trace(a_mat))
    eye_d = np.eye(d)
    shift_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def shifts(tk: float) -> tuple[np.ndarray, np.ndarray]:
        """(z L_t^T e^{-A t}^T, e^{-A t}^-T) per distinct time, reused across points and calls."""
        hit = shift_cache.get(tk)
        if hit is None:
            ea, c_t = prop.at(tk)
            chol = np.linalg.cholesky(c_t + 1e-14 * eye_d)
            e_inv_t = np.linalg.inv(ea).T
            hit = ((z @ chol.T) @ e_inv_t, e_inv_t)
            if len(shift_cache) < 256:
                shift_cache[tk] = hit
        return hit

    def eval_fk(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        tau = _tau_of(oracle, t_eval)
        out = np.empty(len(x))
        for i in range(len(x)):
            if tau[i] <= 1e-14:
                out[i] = float(oracle.boundary_value(x[i : i + 1])[0])
                continue
            zs, e_inv_t = shifts(float(tau[i]))
            y = (x[i] - mu) @ e_inv_t - zs + mu
            oracle.record_sde_paths(len(y))
            lp0 = oracle.boundary_value(y)
            out[i] = tr_a * tau[i] + float(logsumexp(lp0)) - math.log(len(y))
        return out

    return eval_fk


# ---------------------------------------------------------------------------
# Linear parabolic (Black-Scholes type): u = e^{-r tau} E[g(x + tau b + sqrt(tau) L Z)]
# ---------------------------------------------------------------------------


def _ridge_direction(oracle: Any, rng: np.random.Generator, centre_lo: np.ndarray, centre_hi: np.ndarray) -> np.ndarray | None:
    """Return w if g(x) = phi(w.x) on the probed region (verified), else None."""
    d = oracle.dim
    n_probe = 6
    pts = centre_lo + rng.random((n_probe, d)) * (centre_hi - centre_lo)
    eps = 1e-5 * float(np.max(centre_hi - centre_lo))
    eye = np.eye(d)
    stencil = np.concatenate([pts[:, None, :] + eps * eye[None], pts[:, None, :] - eps * eye[None]], axis=1)
    vals = oracle.boundary_value(stencil.reshape(-1, d)).reshape(n_probe, 2 * d)
    grads = (vals[:, :d] - vals[:, d:]) / (2.0 * eps)
    _, svals, vt = np.linalg.svd(grads, full_matrices=False)
    if svals[0] <= 0.0 or (svals.size > 1 and svals[1] > 1e-6 * svals[0]):
        return None
    w = vt[0]
    # verification: moving orthogonally to w must not change g
    n_chk = 12
    base = centre_lo + rng.random((n_chk, d)) * (centre_hi - centre_lo)
    pert = rng.standard_normal((n_chk, d))
    pert -= np.outer(pert @ w, w)
    pert *= (0.5 * float(np.linalg.norm(centre_hi - centre_lo)) / np.linalg.norm(pert, axis=1))[:, None]
    gv = oracle.boundary_value(np.vstack([base, base + pert]))
    scale = max(float(np.max(np.abs(gv))), 1e-300)
    if float(np.max(np.abs(gv[:n_chk] - gv[n_chk:]))) > 1e-10 * scale:
        return None
    return w


def _linear_parabolic(oracle: Any, rng: np.random.Generator) -> Evaluator:
    params = oracle.pde_params
    r = float(params.get("r", 0.0))
    drift = np.asarray(params.get("drift", np.zeros(oracle.dim)), dtype=np.float64)
    cov = np.asarray(params["cov"], dtype=np.float64)
    d = oracle.dim
    lo = np.asarray(oracle.domain_lo, dtype=np.float64)
    hi = np.asarray(oracle.domain_hi, dtype=np.float64)
    t_h = float(oracle.t_horizon)
    # region the expectation integrates over: domain widened by drift and ~6 sd
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0) * t_h)
    reach_lo = lo + np.minimum(0.0, t_h * drift) - 6.0 * sd
    reach_hi = hi + np.maximum(0.0, t_h * drift) + 6.0 * sd
    w = _ridge_direction(oracle, rng, reach_lo, reach_hi)

    if w is not None:
        w_drift = float(w @ drift)
        w_var = float(w @ cov @ w)
        s_min = float(np.sum(np.minimum(w * lo, w * hi)))
        s_max = float(np.sum(np.maximum(w * lo, w * hi)))
        pad = 10.0 * math.sqrt(max(w_var * t_h, 0.0)) + abs(w_drift) * t_h
        grid = np.linspace(s_min - pad, s_max + pad, 2001)
        # phi(s) = g(s w): the ridge profile, tabulated once. These are deterministic
        # boundary evaluations (metered by `boundary_value`); the Gaussian integral over
        # them is analytic, so no SDE paths are simulated or charged.
        phi = oracle.boundary_value(np.outer(grid, w))
        ds = grid[1] - grid[0]
        # piecewise-linear profile coefficients: fixed once phi is tabulated
        slope = np.diff(phi) / ds
        icpt = phi[:-1] - slope * grid[:-1]

        def eval_ridge(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
            x = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
            tau = _tau_of(oracle, t_eval)
            s0 = x @ w
            out = np.empty(len(x))
            at_bdry = tau <= 1e-14
            if np.any(at_bdry):
                out[at_bdry] = oracle.boundary_value(x[at_bdry])
            idx = np.flatnonzero(~at_bdry)
            if idx.size:
                m = s0[idx] + tau[idx] * w_drift
                s = np.sqrt(tau[idx] * w_var)
                # Gaussian expectation on the shared grid: CDF-difference (cell-exact) weights
                # for a piecewise-linear phi, which keeps kinks second-order accurate.
                zg = (grid[None, :] - m[:, None]) / s[:, None]
                cdf = ndtr(zg)
                pdf = np.exp(-0.5 * zg * zg) * (1.0 / math.sqrt(2.0 * math.pi))
                # integral of phi_lin * pdf over each cell, closed form for linear phi
                mom0 = np.diff(cdf, axis=1)
                mom1 = m[:, None] * mom0 - s[:, None] * np.diff(pdf, axis=1)
                ev = np.sum(icpt[None, :] * mom0 + slope[None, :] * mom1, axis=1)
                out[idx] = np.exp(-r * tau[idx]) * ev
            return out

        return eval_ridge

    # General payoff: Sobol QMC + antithetics + fitted linear control variate.
    chol = np.linalg.cholesky(0.5 * (cov + cov.T) + 1e-14 * np.eye(d))
    z_half = _sobol_normals(d, 2048, rng)
    z = np.vstack([z_half, -z_half])
    # Gaussian increments and the control-variate least-squares projector do not depend on
    # the evaluation point: factor once (pinv == lstsq's minimum-norm solution operator).
    dz = z @ chol.T
    cv_pinv = np.linalg.pinv(dz - dz.mean(axis=0))

    def eval_qmc(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x_eval, dtype=np.float64))
        tau = _tau_of(oracle, t_eval)
        out = np.empty(len(x))
        for i in range(len(x)):
            if tau[i] <= 1e-14:
                out[i] = float(oracle.boundary_value(x[i : i + 1])[0])
                continue
            xt = x[i] + tau[i] * drift + math.sqrt(tau[i]) * dz
            oracle.record_sde_paths(len(xt))
            gv = oracle.boundary_value(xt)
            # control variate: linear functional of the Gaussian increment (known mean 0)
            beta = cv_pinv @ (gv - gv.mean())
            out[i] = math.exp(-r * tau[i]) * float(np.mean(gv - dz @ beta))
        return out

    return eval_qmc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Native Rust path (`numenomics_pde_fit[_batch]` / `numenomics_pde_eval_batch`)
# ---------------------------------------------------------------------------

_RUST_KIND = {"hjb": "hjb", "fokker_planck_log": "fokker_planck", "black_scholes": "black_scholes"}
# published coefficient name (lower-cased) -> `PdeParams` field; anything else is not an
# operator coefficient (e.g. a strike) and stays out of the spec
_RUST_PARAMS = ("diffusion_coeff", "quad_grad_coeff", "a", "sigma", "mu", "r", "drift", "cov")
_RUST_N_QMC = 1024  # half-count of antithetic nodes (Rust doubles it for Black-Scholes)
_RUST_QMC_METHODS = {"cole_hopf_qmc": 2, "feynman_kac_qmc": 2, "qmc_control_variate": 4}  # paths / n_qmc


class _BoundaryCallback:
    """`NumenomicsPdeBoundaryFn` around `oracle.boundary_value` (one point per call).

    `-inf` (zero density, e.g. a compactly supported Fokker-Planck initial log-density) is
    passed through unchanged. A domain error, NaN or `+inf` returns 1 (Rust sees NaN). Any other exception,
    including `BaseException`, is stored, later calls return 2 at once, and `reraise`
    raises it after the native call returns."""

    def __init__(self, oracle: Any) -> None:
        self.oracle = oracle
        self.error: BaseException | None = None
        self.fn = _native.PDE_BOUNDARY_FN(self._call)

    def _call(self, x: Any, dim: int, out_val: Any, _ctx: Any) -> int:
        if self.error is not None:
            return 2
        try:
            v = float(np.asarray(self.oracle.boundary_value(np.ctypeslib.as_array(x, shape=(1, dim)).copy())).reshape(-1)[0])
            if math.isnan(v) or v == math.inf:
                return 1
            out_val[0] = v  # -inf (zero density) is a valid log-boundary value
            return 0
        except (ValueError, ArithmeticError):
            return 1
        except BaseException as exc:  # noqa: BLE001 - re-raised by `reraise` after the native call
            self.error = exc
            return 2

    def reraise(self) -> None:
        if self.error is not None:
            err, self.error = self.error, None
            raise err


class _BoundaryBatchCallback(_BoundaryCallback):
    """`NumenomicsPdeBoundaryBatchFn` around `oracle.boundary_value` (one call per Rust batch).

    `-inf` (zero density) is passed through; NaN and `+inf` are written as NaN and the batch
    still returns 0. A domain error on the
    whole batch falls back to one call per point (NaN for the offending points). Any other
    exception, including `BaseException`, is stored and returns 2 (Rust then fills NaN), and
    `reraise` raises it after the native call returns."""

    def __init__(self, oracle: Any) -> None:
        self.oracle = oracle
        self.error = None
        self.fn = _native.PDE_BOUNDARY_BATCH_FN(self._call_batch)

    def _call_batch(self, xs: Any, n: int, dim: int, out_vals: Any, _ctx: Any) -> int:
        if self.error is not None:
            return 2
        if n == 0:
            return 0
        try:
            x = np.ctypeslib.as_array(xs, shape=(n, dim)).copy()
            try:
                v = self._eval(x)
            except (ValueError, ArithmeticError):
                v = np.full(n, np.nan)
                for i in range(n):
                    try:
                        v[i] = self._eval(x[i : i + 1])[0]
                    except (ValueError, ArithmeticError):
                        pass
            np.ctypeslib.as_array(out_vals, shape=(n,))[:] = np.where(np.isnan(v) | (v == np.inf), np.nan, v)
            return 0
        except BaseException as exc:  # noqa: BLE001 - re-raised by `reraise` after the native call
            self.error = exc
            return 2

    def _eval(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.oracle.boundary_value(x), dtype=np.float64).reshape(x.shape[0])


def _rust_spec(oracle: Any, rng: np.random.Generator) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key, val in oracle.pde_params.items():
        name = str(key).lower()
        if name in _RUST_PARAMS:
            arr = np.asarray(val, dtype=np.float64)
            params[name] = float(arr) if arr.ndim == 0 else arr.reshape(-1).tolist()
    return {
        "kind": _RUST_KIND[oracle.kind],
        "dim": int(oracle.dim),
        "domain_lo": np.asarray(oracle.domain_lo, dtype=np.float64).tolist(),
        "domain_hi": np.asarray(oracle.domain_hi, dtype=np.float64).tolist(),
        "t_horizon": float(oracle.t_horizon),
        "boundary_time": float(oracle.boundary_time),
        "params": params,
        "seed": int(rng.integers(0, 2**63 - 1)),
        "n_qmc": _RUST_N_QMC,
    }


def _free_solver(lib: ctypes.CDLL, handle: ctypes.c_void_p, _keepalive: _BoundaryCallback) -> None:
    """Finalizer: frees the solver; holding the callback here keeps it alive until then."""
    if handle.value:
        lib.numenomics_pde_solver_free(handle)
        handle.value = None


def _rust_pde(lib: ctypes.CDLL, oracle: Any, rng: np.random.Generator) -> Evaluator:
    # batched boundary callback (one Python crossing per Rust batch) when the library exports it
    batched = _native.has_symbol(lib, "numenomics_pde_fit_batch")
    cb = _BoundaryBatchCallback(oracle) if batched else _BoundaryCallback(oracle)
    handle = ctypes.c_void_p()
    summary_ptr = ctypes.c_void_p()
    try:
        _native.call(
            lib, "numenomics_pde_fit_batch" if batched else "numenomics_pde_fit",
            json.dumps(_rust_spec(oracle, rng)).encode(), cb.fn, None,
            ctypes.byref(handle), ctypes.byref(summary_ptr),
        )
        summary = json.loads(_native.take_string(lib, summary_ptr) or "{}")
        cb.reraise()
    except BaseException:
        _free_solver(lib, handle, cb)
        raise
    d = int(oracle.dim)
    paths_per_point = _RUST_QMC_METHODS.get(str(summary.get("method")), 0) * _RUST_N_QMC

    def evaluator(x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(np.atleast_2d(np.asarray(x_eval, dtype=np.float64)).reshape(-1, d))
        n = x.shape[0]
        t = np.ascontiguousarray(np.broadcast_to(np.asarray(t_eval, dtype=np.float64).reshape(-1), (n,)))
        out = np.empty(n, dtype=np.float64)
        if n == 0:
            return out
        dp = ctypes.POINTER(ctypes.c_double)
        _native.call(
            lib, "numenomics_pde_eval_batch", handle,
            x.ctypes.data_as(dp), t.ctypes.data_as(dp), n, out.ctypes.data_as(dp),
        )
        cb.reraise()
        if paths_per_point:
            # QMC Feynman-Kac paths simulated inside Rust are charged like the NumPy path's
            oracle.record_sde_paths(paths_per_point * int(np.count_nonzero(_tau_of(oracle, t) > 1e-14)))
        return out

    evaluator.native_summary = summary  # type: ignore[attr-defined]
    # The solver calls `cb.fn` during evaluation: the finalizer owns both and frees the
    # handle only once `evaluator` is collected, so the callback never dies first.
    weakref.finalize(evaluator, _free_solver, lib, handle, cb)
    return evaluator


def solve_cascade_pde(oracle: Any, rng: np.random.Generator) -> Evaluator:
    """Dispatch on the published operator kind; structure is detected by boundary probes.

    Runs the Rust `CascadePdeSolver` through `libnumenomics_ffi.so` when it exports the PDE
    symbols (``NUMENOMICS_NATIVE_PDE=auto|rust``), else the NumPy implementation below."""
    if oracle.kind in _RUST_KIND:
        lib = _native.native_lib("pde")
        if lib is not None:
            return _rust_pde(lib, oracle, rng)
    kind = oracle.kind
    if kind == "hjb":
        return _hjb(oracle, rng)
    if kind == "fokker_planck_log":
        return _fokker_planck(oracle, rng)
    if kind == "black_scholes":
        return _linear_parabolic(oracle, rng)
    raise ValueError(f"unsupported PDE operator kind {kind!r}")
