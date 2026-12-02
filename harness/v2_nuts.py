"""Stan-grade fixed multinomial NUTS transition kernels for v2 component lanes (C1 Warmup, C3 Transport)
and randomized multi-point transport diffeomorphism verification.

Fixes two structural flaws in the v1 `harness/judge.py` fixed kernels:
  1. `judge.a1_transition` and `judge.make_a4_transition` use fixed path length (`L = 2.0`)
     plain HMC instead of dynamic-trajectory NUTS, causing even strong metrics and Stan's own
     warmup reference to struggle on multiscale real posteriors (`real_gate.json`).
  2. `judge.run_a4_adapt` checks transport invertibility and finite-difference Jacobians at only
     3 probe points from hardcoded `np.random.default_rng(1337)`. Here `validate_transport_randomized`
     probes `n_probes >= 32` points drawn from a caller-supplied hidden RNG (spanning both bulk
     and tail radii plus optional chain states), catching local Jacobian mismatches and domain bugs.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.linalg import solve_triangular

from . import judge, logdensity
from .logdensity import ContractError

MAX_TREE_DEPTH = 10
MAX_DELTA_H = 1000.0


class _Point:
    __slots__ = ("q", "p", "lp", "g", "theta")

    def __init__(self, q: np.ndarray, p: np.ndarray, lp: float, g: np.ndarray, theta: np.ndarray | None = None):
        self.q = q
        self.p = p
        self.lp = lp
        self.g = g
        self.theta = theta


def _finite(lp: float, g: np.ndarray) -> bool:
    return math.isfinite(lp) and bool(np.all(np.isfinite(g)))


def _log_sum_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _uturn_ok(p_sharp_minus: np.ndarray, p_sharp_plus: np.ndarray, rho: np.ndarray) -> bool:
    return float(np.dot(p_sharp_plus, rho)) > 0.0 and float(np.dot(p_sharp_minus, rho)) > 0.0


def _metric_ops(tuning: dict[str, Any], rng: np.random.Generator):
    """Return `(sample_p, apply_inv_m, kinetic)` for diagonal, dense Cholesky, or low-rank+diagonal metric."""
    p0, apply_inv_m, kinetic = judge._sample_momentum_and_apply(tuning, rng)
    return p0, apply_inv_m, kinetic


def _run_nuts(
    q0: np.ndarray,
    lp0: float,
    g0: np.ndarray,
    p0: np.ndarray,
    eps: float,
    eval_fn: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray | None]],
    apply_inv_m: Callable[[np.ndarray], np.ndarray],
    kinetic: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    *,
    theta0: np.ndarray | None = None,
    max_depth: int = MAX_TREE_DEPTH,
) -> _Point:
    """Stan 2.37 multinomial NUTS with generalized U-turn checks and biased progressive sampling."""
    z0 = _Point(q0, p0, lp0, g0, theta0)
    h0 = -lp0 + kinetic(p0)
    if not math.isfinite(h0):
        return z0

    def hamiltonian(pt: _Point) -> float:
        if not _finite(pt.lp, pt.g):
            return math.inf
        h = -pt.lp + kinetic(pt.p)
        return math.inf if math.isnan(h) else h

    def leapfrog(pt: _Point, step: float) -> _Point:
        p = pt.p + 0.5 * step * pt.g
        q = pt.q + step * apply_inv_m(p)
        if not np.all(np.isfinite(q)):
            return _Point(q, p, -math.inf, np.full_like(q, math.nan), None)
        lp, g, th = eval_fn(q)
        if _finite(lp, g):
            p = p + 0.5 * step * g
        return _Point(q, p, lp, g, th)

    cur_z = z0

    def build_tree(depth: int, sign: float):
        nonlocal cur_z
        if depth == 0:
            cur_z = leapfrog(cur_z, sign * eps)
            h = hamiltonian(cur_z)
            divergent = (h - h0) > MAX_DELTA_H or not math.isfinite(h)
            lsw = (h0 - h) if math.isfinite(h) else -math.inf
            ps = apply_inv_m(cur_z.p) if not divergent else np.zeros_like(cur_z.p)
            return (not divergent, cur_z, ps, ps, cur_z.p.copy(), cur_z.p, cur_z.p, lsw)

        ok, z_prop, ps_beg, ps_init_end, rho_init, p_beg, p_init_end, lsw_init = build_tree(depth - 1, sign)
        if not ok:
            return False, None, None, None, None, None, None, -math.inf
        ok, z_prop_final, ps_final_beg, ps_end, rho_final, p_final_beg, p_end, lsw_final = build_tree(depth - 1, sign)
        if not ok:
            return False, None, None, None, None, None, None, -math.inf

        lsw_sub = _log_sum_exp(lsw_init, lsw_final)
        if lsw_final > lsw_sub or rng.uniform() < math.exp(lsw_final - lsw_sub):
            z_prop = z_prop_final

        rho_sub = rho_init + rho_final
        persist = _uturn_ok(ps_beg, ps_end, rho_sub)
        persist = persist and _uturn_ok(ps_beg, ps_final_beg, rho_init + p_final_beg)
        persist = persist and _uturn_ok(ps_init_end, ps_end, rho_final + p_init_end)
        return persist, z_prop, ps_beg, ps_end, rho_sub, p_beg, p_end, lsw_sub

    z_fwd = z0
    z_bck = z0
    z_sample = z0
    ps0 = apply_inv_m(z0.p)
    p_fwd_fwd = p_fwd_bck = p_bck_fwd = p_bck_bck = z0.p
    ps_fwd_fwd = ps_fwd_bck = ps_bck_fwd = ps_bck_bck = ps0
    rho = z0.p.copy()
    lsw = 0.0

    for depth in range(max_depth):
        forward = bool(rng.uniform() > 0.5)
        if forward:
            cur_z = z_fwd
            rho_bck = rho
            p_bck_fwd, ps_bck_fwd = p_fwd_fwd, ps_fwd_fwd
            ok, z_prop, ps_fwd_bck, ps_fwd_fwd, rho_fwd, p_fwd_bck, p_fwd_fwd, lsw_sub = build_tree(depth, 1.0)
            z_fwd = cur_z
        else:
            cur_z = z_bck
            rho_fwd = rho
            p_fwd_bck, ps_fwd_bck = p_bck_bck, ps_bck_bck
            ok, z_prop, ps_bck_fwd, ps_bck_bck, rho_bck, p_bck_fwd, p_bck_bck, lsw_sub = build_tree(depth, -1.0)
            z_bck = cur_z
        if not ok:
            break
        if lsw_sub > lsw or rng.uniform() < math.exp(lsw_sub - lsw):
            z_sample = z_prop
        lsw = _log_sum_exp(lsw, lsw_sub)
        rho = rho_bck + rho_fwd
        persist = _uturn_ok(ps_bck_bck, ps_fwd_fwd, rho)
        persist = persist and _uturn_ok(ps_bck_bck, ps_fwd_bck, rho_bck + p_fwd_bck)
        persist = persist and _uturn_ok(ps_bck_fwd, ps_fwd_fwd, rho_fwd + p_bck_fwd)
        if not persist:
            break
    return z_sample


def nuts_metric_transition(
    tuning: dict[str, Any],
    chain: logdensity.Chain,
    oracle: logdensity.Oracle,
    rng: np.random.Generator,
    *,
    max_depth: int = MAX_TREE_DEPTH,
) -> tuple[np.ndarray, None]:
    """Fixed Stan-grade multinomial NUTS transition for Warmup/Preconditioning (C1 / ex-A1).

    Supports diagonal (`inv_m`), dense Cholesky (`inv_m_chol`), and low-rank+diagonal
    (`inv_m_diag`, `low_rank_u`, `low_rank_eigs`) metrics validated by `judge.validate_a1_metric_tuning`.
    """
    x = np.asarray(chain.position, dtype=np.float64)
    lp, g = oracle.log_density_gradient(x)
    g = np.asarray(g, dtype=np.float64)
    if not _finite(float(lp), g):
        return x, None
    eps = float(tuning["eps"])
    p0, apply_inv_m, kinetic = _metric_ops(tuning, rng)

    def eval_fn(q: np.ndarray) -> tuple[float, np.ndarray, None]:
        lpi, gi = oracle.log_density_gradient(q)
        return float(lpi), np.asarray(gi, dtype=np.float64), None

    chosen = _run_nuts(x, float(lp), g, p0, eps, eval_fn, apply_inv_m, kinetic, rng, max_depth=max_depth)
    return chosen.q, None


def validate_transport_randomized(
    mod: Any,
    transport_tuning: Any,
    dim: int,
    rng: np.random.Generator,
    *,
    n_probes: int = 32,
    extra_points: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify diffeomorphic transport invertibility, log|det J|, and pullback_grad at >=32 random points.

    Replaces `judge.validate_a4_transport`'s hardcoded seed 1337 / 3-probe check with a
    caller-supplied hidden RNG spanning bulk (sd=0.7) and tail (sd=2.2) radii plus any
    supplied chain states (`extra_points` in theta-space).
    """
    if not isinstance(transport_tuning, dict):
        raise ContractError(f"Transport tuning must be a dict, got {type(transport_tuning).__name__}")
    if "eps" not in transport_tuning:
        raise ContractError("Transport tuning must include positive finite 'eps'")
    eps = float(transport_tuning["eps"])
    if not math.isfinite(eps) or not (judge.A1_EPS_MIN <= eps <= judge.A1_EPS_MAX):
        raise ContractError(f"Transport 'eps' must be finite in [{judge.A1_EPS_MIN}, {judge.A1_EPS_MAX}], got {eps!r}")

    n_total = max(8, int(n_probes))
    n_bulk = (3 * n_total) // 4
    n_tail = n_total - n_bulk
    probe_zs: list[np.ndarray] = [
        *[rng.normal(0.0, 0.7, size=dim) for _ in range(n_bulk)],
        *[rng.normal(0.0, 2.2, size=dim) for _ in range(n_tail)],
    ]
    if extra_points is not None:
        pts = np.asarray(extra_points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[None, :]
        for row in pts:
            if row.shape == (dim,) and np.all(np.isfinite(row)):
                z_pt = np.asarray(mod.inverse(transport_tuning, row), dtype=np.float64)
                if z_pt.shape != (dim,) or not np.all(np.isfinite(z_pt)):
                    raise ContractError("Transport inverse() returned non-finite output on chain state")
                probe_zs.append(z_pt)

    h_fd = 1e-6
    for idx, z in enumerate(probe_zs):
        theta, ldj = mod.forward(transport_tuning, z)
        theta = np.asarray(theta, dtype=np.float64)
        ldj = float(ldj)
        if theta.shape != (dim,) or not np.all(np.isfinite(theta)) or not math.isfinite(ldj):
            raise ContractError(f"Transport forward() invalid at probe {idx}")
        z_back = np.asarray(mod.inverse(transport_tuning, theta), dtype=np.float64)
        if z_back.shape != (dim,) or not np.all(np.isfinite(z_back)):
            raise ContractError(f"Transport inverse() invalid at probe {idx}")
        if float(np.max(np.abs(z_back - z))) > 1e-6 * (1.0 + float(np.max(np.abs(z)))):
            raise ContractError(
                f"Transport inverse(forward(z)) round-trip failed at probe {idx}: "
                f"max_err={float(np.max(np.abs(z_back - z))):.3e}"
            )
        theta_back, _ = mod.forward(transport_tuning, z_back)
        if float(np.max(np.abs(np.asarray(theta_back, dtype=np.float64) - theta))) > 1e-6 * (1.0 + float(np.max(np.abs(theta)))):
            raise ContractError(f"Transport forward(inverse(theta)) round-trip failed at probe {idx}")

        # Full finite-difference Jacobian on first 8 probes (bulk + tail + chain), directional JVP on remaining
        # so d=20..100 verification stays fast while still checking every probe rigorously.
        if idx < 8 or dim <= 12:
            jac = np.empty((dim, dim), dtype=np.float64)
            dldj_fd = np.empty(dim, dtype=np.float64)
            for j in range(dim):
                zp = z.copy()
                zm = z.copy()
                zp[j] += h_fd
                zm[j] -= h_fd
                tp, lp = mod.forward(transport_tuning, zp)
                tm, lm = mod.forward(transport_tuning, zm)
                jac[:, j] = (np.asarray(tp, dtype=np.float64) - np.asarray(tm, dtype=np.float64)) / (2.0 * h_fd)
                dldj_fd[j] = (float(lp) - float(lm)) / (2.0 * h_fd)
            sign, ldj_fd = np.linalg.slogdet(jac)
            if sign == 0 or not math.isfinite(float(ldj_fd)):
                raise ContractError(f"Transport Jacobian singular at probe {idx}")
            if abs(ldj - float(ldj_fd)) > 1e-4 * (1.0 + abs(float(ldj_fd))):
                raise ContractError(
                    f"Transport log|det J| mismatch at probe {idx}: got {ldj:.6f}, fd {float(ldj_fd):.6f}"
                )
            v = rng.standard_normal(dim)
            pb = np.asarray(mod.pullback_grad(transport_tuning, z, v), dtype=np.float64)
            pb_fd = jac.T @ v + dldj_fd
            if pb.shape != (dim,) or not np.all(np.isfinite(pb)):
                raise ContractError(f"Transport pullback_grad invalid at probe {idx}")
            err_pb = float(np.max(np.abs(pb - pb_fd)))
            scale_pb = 1.0 + float(np.max(np.abs(pb_fd)))
            if err_pb > 2e-3 * scale_pb:
                raise ContractError(
                    f"Transport pullback_grad mismatch at probe {idx}: max_err={err_pb:.3e} (scale {scale_pb:.3e})"
                )
        else:
            # Directional derivative check: u^T (J^T v + grad ldj) == d/dt [v^T T(z+tu) + ldj(z+tu)]
            u = rng.standard_normal(dim)
            u /= max(float(np.linalg.norm(u)), 1e-12)
            v = rng.standard_normal(dim)
            tp, lp = mod.forward(transport_tuning, z + h_fd * u)
            tm, lm = mod.forward(transport_tuning, z - h_fd * u)
            dir_fd = (float(np.dot(v, np.asarray(tp, dtype=np.float64) - np.asarray(tm, dtype=np.float64)))
                      + (float(lp) - float(lm))) / (2.0 * h_fd)
            pb = np.asarray(mod.pullback_grad(transport_tuning, z, v), dtype=np.float64)
            if pb.shape != (dim,) or not np.all(np.isfinite(pb)):
                raise ContractError(f"Transport pullback_grad invalid at probe {idx}")
            dir_an = float(np.dot(u, pb))
            scale = 1.0 + abs(dir_fd)
            if abs(dir_an - dir_fd) > 2e-3 * scale:
                raise ContractError(
                    f"Transport directional pullback mismatch at probe {idx}: "
                    f"got {dir_an:.6f}, fd {dir_fd:.6f}"
                )

    return dict(transport_tuning)


def make_nuts_transport_transition(mod: Any, *, max_depth: int = MAX_TREE_DEPTH) -> Callable:
    """Fixed Stan-grade unit-mass multinomial NUTS in latent z-space for Transport (C3 / ex-A4)."""

    def nuts_transport_transition(
        tuning: dict[str, Any],
        chain: logdensity.Chain,
        oracle: logdensity.Oracle,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, None]:
        x = np.asarray(chain.position, dtype=np.float64)
        z0 = np.asarray(mod.inverse(tuning, x), dtype=np.float64)
        if not np.all(np.isfinite(z0)):
            return x, None
        theta0_raw, ldj0 = mod.forward(tuning, z0)
        theta0 = np.asarray(theta0_raw, dtype=np.float64)
        lp_th0, g_th0 = oracle.log_density_gradient(theta0)
        g_th0 = np.asarray(g_th0, dtype=np.float64)
        if not (math.isfinite(float(lp_th0)) and math.isfinite(float(ldj0)) and np.all(np.isfinite(g_th0))):
            return x, None
        lp_z0 = float(lp_th0) + float(ldj0)
        g_z0 = np.asarray(mod.pullback_grad(tuning, z0, g_th0), dtype=np.float64)
        if not np.all(np.isfinite(g_z0)):
            return x, None

        eps = float(tuning["eps"])
        p0 = rng.standard_normal(z0.size)

        def eval_z(z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray | None]:
            th_raw, ldj = mod.forward(tuning, z)
            th = np.asarray(th_raw, dtype=np.float64)
            if not (np.all(np.isfinite(th)) and math.isfinite(float(ldj))):
                return -math.inf, np.full_like(z, math.nan), None
            lp_th, g_th = oracle.log_density_gradient(th)
            g_th = np.asarray(g_th, dtype=np.float64)
            if not (math.isfinite(float(lp_th)) and np.all(np.isfinite(g_th))):
                return -math.inf, np.full_like(z, math.nan), None
            gz = np.asarray(mod.pullback_grad(tuning, z, g_th), dtype=np.float64)
            if not np.all(np.isfinite(gz)):
                return -math.inf, np.full_like(z, math.nan), None
            return float(lp_th) + float(ldj), gz, th

        chosen = _run_nuts(
            z0, lp_z0, g_z0, p0, eps, eval_z,
            apply_inv_m=lambda p: p,
            kinetic=lambda p: 0.5 * float(np.dot(p, p)),
            rng=rng,
            theta0=theta0,
            max_depth=max_depth,
        )
        if chosen.theta is None or not np.all(np.isfinite(chosen.theta)):
            return x, None
        return chosen.theta, None

    return nuts_transport_transition
