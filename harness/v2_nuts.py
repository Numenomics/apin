"""Stan-grade fixed multinomial NUTS transition kernels for v2 component lanes (C1 Warmup, C3 Transport)
and randomized multi-point transport diffeomorphism verification.

Two design points:
  1. Dynamic-trajectory multinomial NUTS (not fixed-path-length HMC), so a good metric or
     transport is not held back by a poorly chosen trajectory length on multiscale posteriors.
  2. `validate_transport_randomized` probes `n_probes >= 32` points drawn from a caller-supplied
     hidden RNG (bulk and tail radii plus visited chain states), catching local Jacobian
     mismatches and domain bugs that a few fixed probe points miss.

It also owns the C1 metric contract (`validate_metric_tuning`, `EPS_MIN`/`EPS_MAX`) and the exact
momentum draw p ~ N(0, M) for each metric kind (`sample_momentum_and_apply`).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.linalg import solve_triangular

from . import logdensity
from .logdensity import ContractError

MAX_TREE_DEPTH = 10
MAX_DELTA_H = 1000.0
EPS_MIN = 1e-8  # step sizes a metric or transport may declare
EPS_MAX = 10.0


def validate_metric_tuning(metric_tuning: Any, dim: int) -> dict[str, Any]:
    """Validate and normalize a C1 `metric_tuning` (returned by `adapt_metric()`): diagonal,
    dense Cholesky or low-rank + diagonal, with `eps` in [EPS_MIN, EPS_MAX]."""
    if not isinstance(metric_tuning, dict):
        raise ContractError(f"C1 metric_tuning must be a dict, got {type(metric_tuning).__name__}")
    if "eps" not in metric_tuning:
        raise ContractError("C1 metric_tuning must include positive finite 'eps'")
    eps = float(metric_tuning["eps"])
    if not math.isfinite(eps) or not (EPS_MIN <= eps <= EPS_MAX):
        raise ContractError(f"C1 'eps' must be finite in [{EPS_MIN}, {EPS_MAX}], got {eps!r}")

    has_diag = "inv_m" in metric_tuning
    has_chol = "inv_m_chol" in metric_tuning
    has_lr = "inv_m_diag" in metric_tuning
    modes = int(has_diag) + int(has_chol) + int(has_lr)
    if modes != 1:
        raise ContractError(
            "C1 metric_tuning must specify exactly one of: "
            "'inv_m' (diagonal), 'inv_m_chol' (dense Cholesky), or 'inv_m_diag' (+ optional low-rank)"
        )

    out: dict[str, Any] = {"eps": eps}
    if has_diag:
        inv_m = np.asarray(metric_tuning["inv_m"], dtype=np.float64)
        if inv_m.shape != (dim,) or not np.all(np.isfinite(inv_m)) or not np.all(inv_m > 0.0):
            raise ContractError(f"C1 'inv_m' must be strictly positive finite shape ({dim},)")
        out["kind"] = "diag"
        out["inv_m"] = inv_m
    elif has_chol:
        chol = np.asarray(metric_tuning["inv_m_chol"], dtype=np.float64)
        if chol.shape != (dim, dim) or not np.all(np.isfinite(chol)):
            raise ContractError(f"C1 'inv_m_chol' must be finite shape ({dim}, {dim})")
        if not np.allclose(np.triu(chol, k=1), 0.0, atol=1e-10):
            raise ContractError("C1 'inv_m_chol' must be lower-triangular")
        if not np.all(np.diag(chol) > 0.0):
            raise ContractError("C1 'inv_m_chol' must have strictly positive diagonal")
        out["kind"] = "chol"
        out["inv_m_chol"] = np.tril(chol)
    else:
        inv_d = np.asarray(metric_tuning["inv_m_diag"], dtype=np.float64)
        if inv_d.shape != (dim,) or not np.all(np.isfinite(inv_d)) or not np.all(inv_d > 0.0):
            raise ContractError(f"C1 'inv_m_diag' must be strictly positive finite shape ({dim},)")
        u = metric_tuning.get("low_rank_u")
        eigs = metric_tuning.get("low_rank_eigs")
        if (u is None) != (eigs is None):
            raise ContractError("C1 low-rank metric requires both 'low_rank_u' and 'low_rank_eigs'")
        if u is None:
            out["kind"] = "diag"
            out["inv_m"] = inv_d
        else:
            u_arr = np.asarray(u, dtype=np.float64)
            e_arr = np.asarray(eigs, dtype=np.float64)
            if u_arr.ndim != 2 or u_arr.shape[0] != dim or u_arr.shape[1] < 1 or u_arr.shape[1] > dim:
                raise ContractError(f"C1 'low_rank_u' must have shape ({dim}, k) with 1 <= k <= {dim}")
            if e_arr.shape != (u_arr.shape[1],) or not np.all(np.isfinite(e_arr)) or not np.all(e_arr > 0.0):
                raise ContractError("C1 'low_rank_eigs' must be strictly positive finite shape (k,)")
            if not np.all(np.isfinite(u_arr)):
                raise ContractError("C1 'low_rank_u' must be finite")
            gram = u_arr.T @ u_arr
            if not np.allclose(gram, np.eye(u_arr.shape[1]), atol=1e-5, rtol=1e-5):
                raise ContractError("C1 'low_rank_u' columns must be orthonormal (U^T U = I)")
            out["kind"] = "low_rank"
            out["inv_m_diag"] = inv_d
            out["low_rank_u"] = u_arr
            out["low_rank_eigs"] = e_arr
    return out


def sample_momentum_and_apply(tuning: dict[str, Any], rng: np.random.Generator):
    """Return (p, apply_inv_m, kinetic) for exact p ~ N(0, M) and v = M^{-1} p."""
    kind = tuning["kind"]
    if kind == "diag":
        inv_m = tuning["inv_m"]
        p = rng.standard_normal(inv_m.size) / np.sqrt(inv_m)

        def apply_inv_m(mom: np.ndarray) -> np.ndarray:
            return inv_m * mom

        def kinetic(mom: np.ndarray) -> float:
            return 0.5 * float(np.sum(inv_m * mom * mom))

        return p, apply_inv_m, kinetic

    if kind == "chol":
        chol = tuning["inv_m_chol"]
        z = rng.standard_normal(chol.shape[0])
        # M^{-1} = L L^T => L^T p = z gives Cov(p) = (L L^T)^{-1} = M
        p = solve_triangular(chol, z, lower=True, trans="T")

        def apply_inv_m(mom: np.ndarray) -> np.ndarray:
            return chol @ (chol.T @ mom)

        def kinetic(mom: np.ndarray) -> float:
            w = chol.T @ mom
            return 0.5 * float(w @ w)

        return p, apply_inv_m, kinetic

    # low_rank: M^{-1} = D^{1/2} (I + U diag(eigs - 1) U^T) D^{1/2}
    inv_d = tuning["inv_m_diag"]
    sqrt_d = np.sqrt(inv_d)
    u = tuning["low_rank_u"]
    eigs = tuning["low_rank_eigs"]
    z = rng.standard_normal(inv_d.size)
    inv_sqrt_delta = (1.0 / np.sqrt(eigs)) - 1.0
    p = (z + u @ (inv_sqrt_delta * (u.T @ z))) / sqrt_d
    eig_delta = eigs - 1.0

    def apply_inv_m(mom: np.ndarray) -> np.ndarray:
        w = sqrt_d * mom
        return sqrt_d * (w + u @ (eig_delta * (u.T @ w)))

    def kinetic(mom: np.ndarray) -> float:
        return 0.5 * float(mom @ apply_inv_m(mom))

    return p, apply_inv_m, kinetic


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
    """Return `(sample_p, apply_inv_m, kinetic)` for diagonal, dense Cholesky, or low-rank+diagonal metric.

    Low rank: M^{-1} = D^{1/2} (P + U diag(eigs) U^T) D^{1/2} with P = I - U U^T. the plain form,
    I + U diag(eigs - 1) U^T (sample_momentum_and_apply), cancels catastrophically when an eigenvalue is far below 1 (the
    kinetic energy can go negative); this one is a sum of squares. The momentum draw is sample_momentum_and_apply's
    (same random numbers), whose covariance is M for an orthonormal U (validate_metric enforces it)."""
    p0, apply_inv_m, kinetic = sample_momentum_and_apply(tuning, rng)
    if "low_rank_u" not in tuning:
        return p0, apply_inv_m, kinetic
    sqrt_d = np.sqrt(np.asarray(tuning["inv_m_diag"], dtype=np.float64))
    u = np.asarray(tuning["low_rank_u"], dtype=np.float64)
    eigs = np.asarray(tuning["low_rank_eigs"], dtype=np.float64)

    def apply_stable(mom: np.ndarray) -> np.ndarray:
        w = sqrt_d * mom
        c = u.T @ w
        return sqrt_d * ((w - u @ c) + u @ (eigs * c))

    def kinetic_stable(mom: np.ndarray) -> float:
        w = sqrt_d * mom
        c = u.T @ w
        r = w - u @ c
        return 0.5 * (float(r @ r) + float(np.sum(eigs * c * c)))

    return p0, apply_stable, kinetic_stable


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
    (`inv_m_diag`, `low_rank_u`, `low_rank_eigs`) metrics validated by `validate_metric_tuning`.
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


MIN_TRANSPORT_PROBES = 32
FULL_FD_PER_STRATUM = 3  # full finite-difference Jacobians per stratum when dim > FULL_FD_ALL_DIM
FULL_FD_ALL_DIM = 12  # at or below this dimension every probe gets the full Jacobian check
MAX_EXTRA_PER_STRATUM = 16
BULK_SD = 0.7
TAIL_SD = 2.2
FD_STEP = 1e-6


class TransportProbeReport(dict):
    """What `probe_transport` checked: probe counts per stratum and full-Jacobian checks per stratum."""


def _as_points(raw: Any, dim: int, what: str) -> np.ndarray:
    pts = np.asarray(raw, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"{what} must have shape (n, {dim}), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{what} must be finite")
    return pts


def _pick(rows: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    if rows.shape[0] <= k:
        return rows
    return rows[np.sort(rng.choice(rows.shape[0], size=k, replace=False))]


def _vec(raw: Any, dim: int, what: str, idx: int) -> np.ndarray:
    try:
        v = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Transport {what} is not numeric at probe {idx}: {exc}") from exc
    if v.shape != (dim,) or not np.all(np.isfinite(v)):
        raise ContractError(f"Transport {what} is non-finite or has the wrong shape at probe {idx}")
    return v


def _scalar(raw: Any, what: str, idx: int) -> float:
    try:
        x = float(raw)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Transport {what} is not a number at probe {idx}: {exc}") from exc
    if not math.isfinite(x):
        raise ContractError(f"Transport {what} is non-finite at probe {idx}")
    return x


def probe_transport(
    mod: Any,
    transport_tuning: Any,
    dim: int,
    rng: np.random.Generator,
    *,
    n_probes: int = MIN_TRANSPORT_PROBES,
    extra_z_points: np.ndarray | None = None,
    extra_theta_points: np.ndarray | None = None,
    full_per_stratum: int = FULL_FD_PER_STRATUM,
    max_extra_per_stratum: int = MAX_EXTRA_PER_STRATUM,
) -> TransportProbeReport:
    """Check a transport's invertibility, log|det J| and pullback_grad at parent-chosen points.

    The caller owns `rng` (a hidden stream the submission never sees). Strata:
      - "bulk": 3/4 of `n_probes` latent points z ~ N(0, 0.7^2 I);
      - "tail": the rest, z ~ N(0, 2.2^2 I);
      - "visited_z": `extra_z_points`, latent states (accepted chain states are latent z);
      - "visited_theta": `extra_theta_points`, target-space states mapped to z by `inverse`.
    The extra strata keep at most `max_extra_per_stratum` rows each, chosen by `rng`.

    Every probe gets round trips z -> theta -> z -> theta. For dim <= 12 every probe also gets the
    full finite-difference Jacobian (log|det J| and pullback_grad against J^T v + grad log|det J|).
    Above that, the full check runs on `full_per_stratum` probes drawn by `rng` from EACH stratum
    (bulk, tail and visited states alike), and the others get a directional derivative check.
    A non-finite operand anywhere (forward, inverse, finite-difference points, log-det values,
    pullback) is a ContractError."""
    if int(n_probes) < MIN_TRANSPORT_PROBES:
        raise ValueError(f"n_probes must be >= {MIN_TRANSPORT_PROBES}, got {n_probes}")
    if not isinstance(transport_tuning, dict):
        raise ContractError(f"Transport tuning must be a dict, got {type(transport_tuning).__name__}")
    if "eps" not in transport_tuning:
        raise ContractError("Transport tuning must include positive finite 'eps'")
    try:
        eps = float(transport_tuning["eps"])
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Transport 'eps' is not a number: {exc}") from exc
    if not math.isfinite(eps) or not (EPS_MIN <= eps <= EPS_MAX):
        raise ContractError(f"Transport 'eps' must be finite in [{EPS_MIN}, {EPS_MAX}], got {eps!r}")

    n_total = int(n_probes)
    n_bulk = (3 * n_total) // 4
    strata: list[tuple[str, np.ndarray]] = [
        ("bulk", rng.normal(0.0, BULK_SD, size=(n_bulk, dim))),
        ("tail", rng.normal(0.0, TAIL_SD, size=(n_total - n_bulk, dim))),
    ]
    if extra_z_points is not None:
        strata.append(("visited_z", _pick(_as_points(extra_z_points, dim, "extra_z_points"), max_extra_per_stratum, rng)))
    if extra_theta_points is not None:
        th_pts = _pick(_as_points(extra_theta_points, dim, "extra_theta_points"), max_extra_per_stratum, rng)
        zs = np.empty_like(th_pts)
        for i, row in enumerate(th_pts):
            zs[i] = _vec(mod.inverse(transport_tuning, row), dim, "inverse() of a visited theta", i)
            # The supplied theta itself must come back: inverse may not swap in another valid point.
            back = _vec(mod.forward(transport_tuning, zs[i])[0], dim, "forward(inverse(visited theta))", i)
            if float(np.max(np.abs(back - row))) > 1e-6 * (1.0 + float(np.max(np.abs(row)))):
                raise ContractError(f"Transport forward(inverse(theta)) does not return visited theta {i}")
        strata.append(("visited_theta", zs))

    report = TransportProbeReport(n_probes=0, strata={}, full_checks={}, directional_checks=0)
    idx = 0
    for name, pts in strata:
        n = pts.shape[0]
        if dim <= FULL_FD_ALL_DIM:
            full = set(range(n))
        else:
            full = set(rng.choice(n, size=min(full_per_stratum, n), replace=False).tolist()) if n else set()
        report["strata"][name] = int(n)
        report["full_checks"][name] = len(full)
        for k in range(n):
            _check_probe(mod, transport_tuning, dim, pts[k], idx, k in full, rng)
            report["n_probes"] += 1
            if k not in full:
                report["directional_checks"] += 1
            idx += 1
    return report


def _check_probe(mod: Any, t: Any, dim: int, z: np.ndarray, idx: int, full: bool, rng: np.random.Generator) -> None:
    th_raw, ldj_raw = mod.forward(t, z)
    theta = _vec(th_raw, dim, "forward() theta", idx)
    ldj = _scalar(ldj_raw, "forward() log|det J|", idx)
    z_back = _vec(mod.inverse(t, theta), dim, "inverse(forward(z))", idx)
    if float(np.max(np.abs(z_back - z))) > 1e-6 * (1.0 + float(np.max(np.abs(z)))):
        raise ContractError(f"Transport inverse(forward(z)) round-trip failed at probe {idx}: "
                            f"max_err={float(np.max(np.abs(z_back - z))):.3e}")
    th_back_raw, ldj_back_raw = mod.forward(t, z_back)
    theta_back = _vec(th_back_raw, dim, "forward(inverse(theta))", idx)
    _scalar(ldj_back_raw, "forward(inverse(theta)) log|det J|", idx)
    if float(np.max(np.abs(theta_back - theta))) > 1e-6 * (1.0 + float(np.max(np.abs(theta)))):
        raise ContractError(f"Transport forward(inverse(theta)) round-trip failed at probe {idx}")

    h = FD_STEP
    if full:
        jac = np.empty((dim, dim), dtype=np.float64)
        dldj_fd = np.empty(dim, dtype=np.float64)
        for j in range(dim):
            zp = z.copy()
            zm = z.copy()
            zp[j] += h
            zm[j] -= h
            tp_raw, lp_raw = mod.forward(t, zp)
            tm_raw, lm_raw = mod.forward(t, zm)
            tp = _vec(tp_raw, dim, "finite-difference theta_plus", idx)
            tm = _vec(tm_raw, dim, "finite-difference theta_minus", idx)
            lp = _scalar(lp_raw, "finite-difference log|det J| (plus)", idx)
            lm = _scalar(lm_raw, "finite-difference log|det J| (minus)", idx)
            jac[:, j] = (tp - tm) / (2.0 * h)
            dldj_fd[j] = (lp - lm) / (2.0 * h)
        if not np.all(np.isfinite(jac)) or not np.all(np.isfinite(dldj_fd)):
            raise ContractError(f"Transport finite-difference Jacobian is non-finite at probe {idx}")
        sign, ldj_fd = np.linalg.slogdet(jac)
        if sign == 0 or not math.isfinite(float(ldj_fd)):
            raise ContractError(f"Transport Jacobian singular at probe {idx}")
        if abs(ldj - float(ldj_fd)) > 1e-4 * (1.0 + abs(float(ldj_fd))):
            raise ContractError(f"Transport log|det J| mismatch at probe {idx}: got {ldj:.6f}, fd {float(ldj_fd):.6f}")
        v = rng.standard_normal(dim)
        pb = _vec(mod.pullback_grad(t, z, v), dim, "pullback_grad", idx)
        pb_fd = jac.T @ v + dldj_fd
        err_pb = float(np.max(np.abs(pb - pb_fd)))
        scale_pb = 1.0 + float(np.max(np.abs(pb_fd)))
        if err_pb > 2e-3 * scale_pb:
            raise ContractError(f"Transport pullback_grad mismatch at probe {idx}: max_err={err_pb:.3e} (scale {scale_pb:.3e})")
        return
    # Directional derivative: u^T (J^T v + grad ldj) == d/dt [v^T T(z + t u) + ldj(z + t u)]
    u = rng.standard_normal(dim)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = rng.standard_normal(dim)
    tp_raw, lp_raw = mod.forward(t, z + h * u)
    tm_raw, lm_raw = mod.forward(t, z - h * u)
    tp = _vec(tp_raw, dim, "finite-difference theta_plus", idx)
    tm = _vec(tm_raw, dim, "finite-difference theta_minus", idx)
    lp = _scalar(lp_raw, "finite-difference log|det J| (plus)", idx)
    lm = _scalar(lm_raw, "finite-difference log|det J| (minus)", idx)
    dir_fd = (float(np.dot(v, tp - tm)) + (lp - lm)) / (2.0 * h)
    pb = _vec(mod.pullback_grad(t, z, v), dim, "pullback_grad", idx)
    dir_an = float(np.dot(u, pb))
    if not math.isfinite(dir_fd) or abs(dir_an - dir_fd) > 2e-3 * (1.0 + abs(dir_fd)):
        raise ContractError(f"Transport directional pullback mismatch at probe {idx}: got {dir_an:.6f}, fd {dir_fd:.6f}")


def validate_transport_randomized(
    mod: Any,
    transport_tuning: Any,
    dim: int,
    rng: np.random.Generator,
    *,
    n_probes: int = MIN_TRANSPORT_PROBES,
    extra_z_points: np.ndarray | None = None,
    extra_theta_points: np.ndarray | None = None,
) -> dict[str, Any]:
    """`probe_transport` and return the tuning as a dict (ContractError on any defect)."""
    probe_transport(mod, transport_tuning, dim, rng, n_probes=n_probes, extra_z_points=extra_z_points,
                    extra_theta_points=extra_theta_points)
    return dict(transport_tuning)


# ---------------------------------------------------------------------------
# Gradient-cached chains for the parent (lanes C1 and C3)
# ---------------------------------------------------------------------------

def nuts_metric_chain(tuning: dict[str, Any], x0: np.ndarray, lp0: float, g0: np.ndarray, oracle: Any,
                      rng: np.random.Generator, n_draws: int, max_depth: int) -> np.ndarray:
    """`n_draws` Stan multinomial NUTS transitions under a validated metric (`validate_metric_tuning`)
    from a point whose log density and gradient the caller already holds.

    The gradient of the current point is carried from one transition to the next, so a draw costs
    at most 2**max_depth - 1 evaluations (stan_warmup.sampling_schedule plans with that)."""
    q, lp, g = np.asarray(x0, dtype=np.float64), float(lp0), np.asarray(g0, dtype=np.float64)
    if not _finite(lp, g):
        raise ContractError("the starting point has a non-finite log density or gradient")
    eps = float(tuning["eps"])

    def eval_fn(x: np.ndarray) -> tuple[float, np.ndarray, None]:
        lpi, gi = oracle.log_density_gradient(x)
        return float(lpi), np.asarray(gi, dtype=np.float64), None

    out = np.empty((int(n_draws), q.size), dtype=np.float64)
    for i in range(int(n_draws)):
        p0, apply_inv_m, kinetic = _metric_ops(tuning, rng)
        pt = _run_nuts(q, lp, g, p0, eps, eval_fn, apply_inv_m, kinetic, rng, max_depth=max_depth)
        q, lp, g = pt.q, float(pt.lp), pt.g
        out[i] = q
    return out


def nuts_transport_chain(mod: Any, tuning: dict[str, Any], z0: np.ndarray, oracle: Any, rng: np.random.Generator,
                         n_draws: int, max_depth: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Unit-mass multinomial NUTS in latent z space through `mod` (forward / pullback_grad).

    Charges one gradient for z0, then at most 2**max_depth - 1 per draw (the current point's
    gradient is carried). Returns (theta draws, accepted z states, their latent log densities,
    their latent gradients): the parent re-derives the last three in a fresh transform worker."""
    z = np.asarray(z0, dtype=np.float64)
    th_raw, ldj = mod.forward(tuning, z)
    th = np.asarray(th_raw, dtype=np.float64)
    if th.shape != z.shape or not np.all(np.isfinite(th)) or not math.isfinite(float(ldj)):
        raise ContractError("forward(z0) is not a finite point")
    lp_th, g_th = oracle.log_density_gradient(th)
    g_th = np.asarray(g_th, dtype=np.float64)
    if not _finite(float(lp_th), g_th):
        raise ContractError("z0 maps to a point with a non-finite log density or gradient")
    gz = np.asarray(mod.pullback_grad(tuning, z, g_th), dtype=np.float64)
    if gz.shape != z.shape or not np.all(np.isfinite(gz)):
        raise ContractError("pullback_grad at z0 is not finite")
    lp = float(lp_th) + float(ldj)
    eps = float(tuning["eps"])

    def eval_z(zz: np.ndarray) -> tuple[float, np.ndarray, np.ndarray | None]:
        t_raw, l = mod.forward(tuning, zz)
        t = np.asarray(t_raw, dtype=np.float64)
        if t.shape != zz.shape or not (np.all(np.isfinite(t)) and math.isfinite(float(l))):
            return -math.inf, np.full_like(zz, math.nan), None
        lpt, gt = oracle.log_density_gradient(t)
        gt = np.asarray(gt, dtype=np.float64)
        if not _finite(float(lpt), gt):
            return -math.inf, np.full_like(zz, math.nan), None
        gzz = np.asarray(mod.pullback_grad(tuning, zz, gt), dtype=np.float64)
        if gzz.shape != zz.shape or not np.all(np.isfinite(gzz)):
            return -math.inf, np.full_like(zz, math.nan), None
        return float(lpt) + float(l), gzz, t

    n = int(n_draws)
    thetas = np.empty((n, z.size), dtype=np.float64)
    zs = np.empty((n, z.size), dtype=np.float64)
    lps = np.empty(n, dtype=np.float64)
    gzs = np.empty((n, z.size), dtype=np.float64)
    for i in range(n):
        p0 = rng.standard_normal(z.size)
        pt = _run_nuts(z, lp, gz, p0, eps, eval_z, apply_inv_m=lambda p: p,
                       kinetic=lambda p: 0.5 * float(np.dot(p, p)), rng=rng, theta0=th, max_depth=max_depth)
        z, lp, gz, th = pt.q, float(pt.lp), pt.g, pt.theta
        thetas[i] = th
        zs[i] = z
        lps[i] = lp
        gzs[i] = gz
    return thetas, zs, lps, gzs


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
