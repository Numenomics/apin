"""Seven practitioner & BNN targets for the Friends Benchmark (`applied` split).

Exact Python / NumPy mirrors of the 7 models in `numenomics/benchmarks/friends_benchmark/`:
1. `friends_few_group_j4` (`FewGroupMultilevel`, dim=6, Grade A exact quadrature + conditional Gaussian)
2. `friends_ordinal_j5_k4` (`MultilevelOrdinal`, dim=17, Grade B)
3. `friends_hmetad_sdt` (`HmetadCrossedSdt`, dim=22, Grade B)
4. `friends_gp_lengthscale_funnel` (`GpLengthscaleFunnel`, dim=27, Grade A 3D quadrature + exact GP posterior)
5. `friends_bnn_xor_moons` (`Bnn2LayerMoons`, dim=28, Grade B, predictive space 40D)
6. `friends_breast_cancer_bnn` (`BreastCancerBnn`, dim=259, Grade B, predictive space 40D)
7. `friends_digits_bnn` (`DigitsBnn`, dim=612, Grade B, predictive space 40D)

Every unconstrained log-density is C-infinity smooth everywhere (no hard box cutoffs, exact
`log_Phi_exact` + `log_Phi_diff_exact` for SDT, exact `log1m_exp` for cumulative logit) and
includes full normalizing constants matching Stan (`propto=False`) and `_jax_lane.py` to FP64
precision.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp, ndtr

from .friends_data import (
    DetRng,
    load_breast_cancer_standardized,
    load_digits_standardized,
)

ROOT = Path(__file__).resolve().parent.parent
FRIENDS_REF_DIR = ROOT / "models" / "reference" / "friends"

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)
LOG_PHI_SWITCH = -30.0
NEG_LOG_2 = -math.log(2.0)

FRIENDS_CASE_IDS: tuple[str, ...] = (
    "friends_few_group_j4",
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_gp_lengthscale_funnel",
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
)
FRIENDS_GRADE_A_CASE_IDS: tuple[str, ...] = (
    "friends_few_group_j4",
    "friends_gp_lengthscale_funnel",
)
FRIENDS_GRADE_B_CASE_IDS: tuple[str, ...] = (
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
)
FRIENDS_BNN_CASE_IDS: tuple[str, ...] = (
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
)


# ---------------------------------------------------------------------------
# Shared smooth numerical primitives (exact twins of Stan & JAX)
# ---------------------------------------------------------------------------


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0.0
    z = np.exp(np.where(pos, -x, x))
    return np.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))


def _softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def _log1m_exp_scalar(x: float) -> float:
    """`log(1 - exp(x))` for `x < 0`."""
    if x > NEG_LOG_2:
        return math.log(-math.expm1(x))
    return math.log1p(-math.exp(x))


def _log1m_exp_val_grad(x: float) -> tuple[float, float]:
    """`(log(1 - exp(x)), d/dx log(1 - exp(x)))` for `x < 0`."""
    val = _log1m_exp_scalar(x)
    # d/dx log(1 - exp(x)) = -exp(x) / (1 - exp(x)) = exp(x) / expm1(x)
    ex = math.exp(x)
    grad = ex / math.expm1(x)
    return val, grad


def _log_normal_val_grad(x: float, mu: float, sigma: float) -> tuple[float, float]:
    inv_s2 = 1.0 / (sigma * sigma)
    r = x - mu
    lp = -0.5 * r * r * inv_s2 - math.log(sigma) - HALF_LOG_2PI
    return lp, -r * inv_s2


def _log_half_normal_logscale_val_grad(log_s: float, sigma: float) -> tuple[float, float]:
    """`log p(log_s)` for `s = exp(log_s) ~ HalfNormal(0, sigma)` including Jacobian `+ log_s`."""
    s = math.exp(log_s)
    inv_s2 = 1.0 / (sigma * sigma)
    lp = -0.5 * s * s * inv_s2 - math.log(sigma) - HALF_LOG_2PI + LOG_2 + log_s
    grad = -s * s * inv_s2 + 1.0
    return lp, grad


def log_phi_exact_scalar(x: float) -> tuple[float, float]:
    """`(log Phi(x), d/dx log Phi(x))`, exact twin of Stan `log_Phi_exact`."""
    if x > LOG_PHI_SWITCH:
        cdf = float(ndtr(x))
        pdf = math.exp(-0.5 * x * x - HALF_LOG_2PI)
        return math.log(cdf), pdf / cdf
    x2 = x * x
    inv2 = 1.0 / x2
    inv4 = inv2 * inv2
    inv6 = inv4 * inv2
    inv8 = inv4 * inv4
    poly = -inv2 + 3.0 * inv4 - 15.0 * inv6 + 105.0 * inv8
    dpoly_dx = (2.0 * inv2 - 12.0 * inv4 + 90.0 * inv6 - 840.0 * inv8) / x
    val = -0.5 * x2 - math.log(-x) - HALF_LOG_2PI + math.log1p(poly)
    grad = -x - 1.0 / x + dpoly_dx / (1.0 + poly)
    return val, grad


def log_phi_diff_exact_scalar(a: float, b: float) -> tuple[float, float, float]:
    """`(log(Phi(b) - Phi(a)), d/da, d/db)` for `b > a`, exact twin of Stan `log_Phi_diff_exact`."""
    if a + b <= 0.0:
        l_lo, g_lo = log_phi_exact_scalar(a)
        l_hi, g_hi = log_phi_exact_scalar(b)
        d = l_lo - l_hi
        l1m, dl1m = _log1m_exp_val_grad(d)
        val = l_hi + l1m
        da = dl1m * g_lo
        db = (1.0 - dl1m) * g_hi
        return val, da, db
    l_lo, g_lo = log_phi_exact_scalar(-b)
    l_hi, g_hi = log_phi_exact_scalar(-a)
    d = l_lo - l_hi
    l1m, dl1m = _log1m_exp_val_grad(d)
    val = l_hi + l1m
    da = -(1.0 - dl1m) * g_hi
    db = -dl1m * g_lo
    return val, da, db


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error matching `nn_baselines.rs::expected_calibration_error`."""
    c = np.clip(np.asarray(conf, dtype=np.float64), 0.0, 1.0)
    ok = np.asarray(correct, dtype=np.float64)
    n = len(c)
    if n == 0:
        return math.nan
    bins = np.minimum(np.floor(c * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(ok[mask])) - float(np.mean(c[mask])))
    return float(ece)


# ---------------------------------------------------------------------------
# 1. FewGroupMultilevel (`friends_few_group_j4`, dim = 6, Grade A)
# ---------------------------------------------------------------------------


class FewGroupMultilevel:
    """Few-group multilevel normal model (`J=4`, `n_j={2, 5, 15, 40}`, `dim=6`)."""

    case_id: str = "friends_few_group_j4"
    dim: int = 6

    def __init__(self) -> None:
        self.J: int = 4
        self.n_j: np.ndarray = np.array([2.0, 5.0, 15.0, 40.0], dtype=np.float64)
        self.y_bar: np.ndarray = np.array([1.10, 0.25, 0.72, 0.41], dtype=np.float64)
        self.sigma_y: float = 1.0
        self.sigma_mu: float = 2.0
        self.sigma_tau: float = 1.0
        self._quad_cache: tuple[np.ndarray, np.ndarray, float] | None = None

    def export_data(self) -> dict[str, Any]:
        return {
            "J": self.J,
            "n_j": self.n_j.tolist(),
            "y_bar": self.y_bar.tolist(),
            "sigma_y": float(self.sigma_y),
            "sigma_mu": float(self.sigma_mu),
            "sigma_tau": float(self.sigma_tau),
        }

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (6,):
            raise ValueError(f"expected shape (6,), got {x.shape}")
        grad = np.zeros(6, dtype=np.float64)
        mu = float(x[0])
        log_tau = float(x[1])
        theta = x[2:]

        lp_mu, g_mu = _log_normal_val_grad(mu, 0.0, self.sigma_mu)
        lp_tau, g_lt = _log_half_normal_logscale_val_grad(log_tau, self.sigma_tau)
        lp = lp_mu + lp_tau
        grad[0] += g_mu
        grad[1] += g_lt

        inv_tau2 = math.exp(-2.0 * log_tau)
        diff = theta - mu
        diff2 = diff * diff
        lp += -0.5 * float(np.sum(diff2)) * inv_tau2 - self.J * (log_tau + HALF_LOG_2PI)
        g_th_hier = -diff * inv_tau2
        grad[2:] += g_th_hier
        grad[0] -= float(np.sum(g_th_hier))
        grad[1] += float(np.sum(diff2)) * inv_tau2 - float(self.J)

        inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y)
        r = theta - self.y_bar
        lp += -0.5 * float(np.sum(self.n_j * r * r)) * inv_sy2
        grad[2:] += -self.n_j * r * inv_sy2
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        mu = arr[:, 0]
        log_tau = arr[:, 1]
        theta = arr[:, 2:]
        tau = np.exp(log_tau)
        inv_tau2 = np.exp(-2.0 * log_tau)
        inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y)

        lp_mu = -0.5 * (mu / self.sigma_mu) ** 2 - math.log(self.sigma_mu) - HALF_LOG_2PI
        lp_tau = -0.5 * (tau / self.sigma_tau) ** 2 - math.log(self.sigma_tau) - HALF_LOG_2PI + LOG_2 + log_tau
        diff = theta - mu[:, None]
        lp_hier = -0.5 * np.sum(diff * diff, axis=1) * inv_tau2 - self.J * (log_tau + HALF_LOG_2PI)
        r = theta - self.y_bar[None, :]
        lp_lik = -0.5 * np.sum(self.n_j[None, :] * r * r, axis=1) * inv_sy2
        return lp_mu + lp_tau + lp_hier + lp_lik

    def _build_quadrature(self, n_grid: int = 4096) -> tuple[np.ndarray, np.ndarray, float]:
        if self._quad_cache is not None and len(self._quad_cache[0]) == n_grid:
            return self._quad_cache
        lo, hi = -14.0, 4.0
        h = (hi - lo) / float(n_grid)
        lt = lo + (np.arange(n_grid, dtype=np.float64) + 0.5) * h
        tau = np.exp(lt)
        tau2 = tau * tau
        sy2 = self.sigma_y * self.sigma_y
        inv_smu2 = 1.0 / (self.sigma_mu * self.sigma_mu)

        vj = tau2[:, None] + (sy2 / self.n_j)[None, :]  # (G, 4)
        lam = 1.0 / vj
        prec_mu = inv_smu2 + np.sum(lam, axis=1)
        var_mu = 1.0 / prec_mu
        sum_lam_y = np.sum(lam * self.y_bar[None, :], axis=1)
        sum_lam_y2 = np.sum(lam * (self.y_bar * self.y_bar)[None, :], axis=1)
        mean_mu = var_mu * sum_lam_y
        sum_log_v = np.sum(np.log(vj), axis=1)

        lp_tau = -0.5 * (tau / self.sigma_tau) ** 2
        log_w = lp_tau + lt + 0.5 * np.log(var_mu) - 0.5 * sum_log_v - 0.5 * (sum_lam_y2 - mean_mu * mean_mu * prec_mu)
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w /= float(np.sum(w))
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        self._quad_cache = (lt, cdf, h)
        return self._quad_cache

    def exact_moments(self, n_grid: int = 2000) -> tuple[np.ndarray, np.ndarray]:
        """Exact 1D quadrature moments matching `FewGroupMultilevel::exact_moments()` in `models.rs`."""
        lo, hi = -14.0, 4.0
        h = (hi - lo) / float(n_grid)
        lt = lo + (np.arange(n_grid, dtype=np.float64) + 0.5) * h
        tau = np.exp(lt)
        tau2 = tau * tau
        sy2 = self.sigma_y * self.sigma_y
        inv_smu2 = 1.0 / (self.sigma_mu * self.sigma_mu)

        s2_j = sy2 / self.n_j
        vj = tau2[:, None] + s2_j[None, :]
        lam = 1.0 / vj
        prec_mu = inv_smu2 + np.sum(lam, axis=1)
        var_mu = 1.0 / prec_mu
        mean_mu = var_mu * np.sum(lam * self.y_bar[None, :], axis=1)
        sum_lam_y2 = np.sum(lam * (self.y_bar * self.y_bar)[None, :], axis=1)
        sum_log_v = np.sum(np.log(vj), axis=1)

        log_w = -0.5 * (tau / self.sigma_tau) ** 2 + lt + 0.5 * np.log(var_mu) - 0.5 * sum_log_v - 0.5 * (sum_lam_y2 - mean_mu * mean_mu * prec_mu)
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w /= float(np.sum(w))

        a = s2_j[None, :] / vj
        b = (tau2[:, None] / vj) * self.y_bar[None, :]
        v_th = (tau2[:, None] * s2_j[None, :]) / vj

        mean = np.zeros(6, dtype=np.float64)
        m2 = np.zeros(6, dtype=np.float64)
        mean[0] = float(np.sum(w * mean_mu))
        m2[0] = float(np.sum(w * (mean_mu * mean_mu + var_mu)))
        mean[1] = float(np.sum(w * lt))
        m2[1] = float(np.sum(w * lt * lt))
        th_m = a * mean_mu[:, None] + b
        th_v = a * a * var_mu[:, None] + v_th
        mean[2:] = np.sum(w[:, None] * th_m, axis=0)
        m2[2:] = np.sum(w[:, None] * (th_m * th_m + th_v), axis=0)
        sd = np.sqrt(np.maximum(m2 - mean * mean, 0.0))
        return mean, sd

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Grade-A exact sampler: 4096-pt marginal quadrature on `log_tau` + exact Gaussian conditionals."""
        n = int(n)
        lt_grid, cdf, h = self._build_quadrature(4096)
        idx = np.searchsorted(cdf, rng.random(n), side="right")
        idx = np.minimum(idx, len(lt_grid) - 1)
        lt = lt_grid[idx] + rng.uniform(-0.5 * h, 0.5 * h, size=n)

        tau2 = np.exp(2.0 * lt)
        sy2 = self.sigma_y * self.sigma_y
        s2_j = sy2 / self.n_j
        inv_smu2 = 1.0 / (self.sigma_mu * self.sigma_mu)

        vj = tau2[:, None] + s2_j[None, :]
        lam = 1.0 / vj
        var_mu = 1.0 / (inv_smu2 + np.sum(lam, axis=1))
        mean_mu = var_mu * np.sum(lam * self.y_bar[None, :], axis=1)
        mu = mean_mu + np.sqrt(var_mu) * rng.standard_normal(n)

        a = s2_j[None, :] / vj
        b = (tau2[:, None] / vj) * self.y_bar[None, :]
        v_th = (tau2[:, None] * s2_j[None, :]) / vj
        theta = a * mu[:, None] + b + np.sqrt(v_th) * rng.standard_normal((n, self.J))

        out = np.empty((n, 6), dtype=np.float64)
        out[:, 0] = mu
        out[:, 1] = lt
        out[:, 2:] = theta
        return out


# ---------------------------------------------------------------------------
# 2. MultilevelOrdinal (`friends_ordinal_j5_k4`, dim = 17, Grade B)
# ---------------------------------------------------------------------------


class MultilevelOrdinal:
    """Crossed multilevel cumulative-logit ordinal regression (`J=5, M=6, K=4, dim=17`)."""

    case_id: str = "friends_ordinal_j5_k4"
    dim: int = 17

    def __init__(self) -> None:
        self.n_subj: int = 5
        self.n_item: int = 6
        self.n_cat: int = 4
        rng = DetRng(2026_02)
        true_k = (-1.2, 0.1, 1.4)
        true_u = (-0.8, -0.3, 0.1, 0.4, 0.9)
        true_v = (-0.5, -0.2, 0.0, 0.2, 0.3, 0.6)
        true_beta = 0.7

        subj_idx: list[int] = []
        item_idx: list[int] = []
        x_cov: list[float] = []
        y: list[int] = []
        for s in range(self.n_subj):
            for m in range(self.n_item):
                for _rep in range(3):
                    x = rng.normal()
                    eta = true_u[s] + true_v[m] + true_beta * x
                    u = rng.next_f64()
                    cat = 3
                    for k in range(3):
                        if u < _sigmoid_scalar(true_k[k] - eta):
                            cat = k
                            break
                    subj_idx.append(s)
                    item_idx.append(m)
                    x_cov.append(x)
                    y.append(cat)

        self.subj_idx: np.ndarray = np.array(subj_idx, dtype=np.int64)
        self.item_idx: np.ndarray = np.array(item_idx, dtype=np.int64)
        self.x_cov: np.ndarray = np.array(x_cov, dtype=np.float64)
        self.y: np.ndarray = np.array(y, dtype=np.int64)

    def export_data(self) -> dict[str, Any]:
        return {
            "N": int(len(self.y)),
            "n_subj": self.n_subj,
            "n_item": self.n_item,
            "n_cat": self.n_cat,
            "subj_idx": (self.subj_idx + 1).tolist(),  # 1-based for Stan
            "item_idx": (self.item_idx + 1).tolist(),  # 1-based for Stan
            "x_cov": self.x_cov.tolist(),
            "y": self.y.tolist(),  # 0..3 matching Rust/JAX
        }

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim, dtype=np.float64)

        k1 = float(x[0])
        d2 = float(x[1])
        d3 = float(x[2])
        e2 = math.exp(d2)
        e3 = math.exp(d3)
        k2 = k1 + e2
        k3 = k2 + e3
        kappas = (k1, k2, k3)

        # Ordered transform Jacobian
        lp = d2 + d3
        grad[1] += 1.0
        grad[2] += 1.0

        # Cutpoint priors kappa_c ~ N(0, 2.5^2)
        g_k = [0.0, 0.0, 0.0]
        for c in range(3):
            lc, gc = _log_normal_val_grad(kappas[c], 0.0, 2.5)
            lp += lc
            g_k[c] += gc

        # Slope beta ~ N(0, 2.0^2)
        beta = float(x[3])
        lb, gb = _log_normal_val_grad(beta, 0.0, 2.0)
        lp += lb
        grad[3] += gb

        # Subject random effects
        log_tu = float(x[4])
        lp_tu, g_ltu = _log_half_normal_logscale_val_grad(log_tu, 1.0)
        lp += lp_tu
        grad[4] += g_ltu
        inv_tu2 = math.exp(-2.0 * log_tu)
        u_eff = x[5 : 5 + self.n_subj]
        lp += -0.5 * float(np.sum(u_eff * u_eff)) * inv_tu2 - self.n_subj * (log_tu + HALF_LOG_2PI)
        grad[5 : 5 + self.n_subj] += -u_eff * inv_tu2
        grad[4] += float(np.sum(u_eff * u_eff)) * inv_tu2 - float(self.n_subj)

        # Item random effects
        tv_idx = 5 + self.n_subj
        log_tv = float(x[tv_idx])
        lp_tv, g_ltv = _log_half_normal_logscale_val_grad(log_tv, 1.0)
        lp += lp_tv
        grad[tv_idx] += g_ltv
        inv_tv2 = math.exp(-2.0 * log_tv)
        v_eff = x[tv_idx + 1 :]
        lp += -0.5 * float(np.sum(v_eff * v_eff)) * inv_tv2 - self.n_item * (log_tv + HALF_LOG_2PI)
        grad[tv_idx + 1 :] += -v_eff * inv_tv2
        grad[tv_idx] += float(np.sum(v_eff * v_eff)) * inv_tv2 - float(self.n_item)

        # Precompute log(1 - exp(-e2)) and log(1 - exp(-e3)) and their derivatives w.r.t. e2, e3
        l1m_e2, dl1m_e2 = _log1m_exp_val_grad(-e2)
        l1m_e3, dl1m_e3 = _log1m_exp_val_grad(-e3)
        g_e2_gap = 0.0
        g_e3_gap = 0.0

        # Cumulative logit likelihood using exact identity:
        #   log(sigma(zu) - sigma(zl)) = -softplus(-zu) - softplus(zl) + log1m_exp(-(zu - zl))
        for i in range(len(self.y)):
            s = int(self.subj_idx[i])
            m = int(self.item_idx[i])
            xi = float(self.x_cov[i])
            eta = float(x[5 + s] + x[tv_idx + 1 + m] + beta * xi)
            cat = int(self.y[i])
            if cat == 0:
                z = k1 - eta
                p = _sigmoid_scalar(z)
                lp += -float(_softplus(-z))
                dp_dz = 1.0 - p
                g_k[0] += dp_dz
                g_eta = -dp_dz
            elif cat == 3:
                z = k3 - eta
                p = _sigmoid_scalar(z)
                lp += -float(_softplus(z))
                d_dz = -p
                g_k[2] += d_dz
                g_eta = -d_dz
            elif cat == 1:
                zu = k2 - eta
                zl = k1 - eta
                pu = _sigmoid_scalar(zu)
                pl = _sigmoid_scalar(zl)
                lp += -float(_softplus(-zu)) - float(_softplus(zl)) + l1m_e2
                g_zu = 1.0 - pu
                g_zl = -pl
                g_k[1] += g_zu
                g_k[0] += g_zl
                g_e2_gap += -dl1m_e2
                g_eta = -(g_zu + g_zl)
            else:
                zu = k3 - eta
                zl = k2 - eta
                pu = _sigmoid_scalar(zu)
                pl = _sigmoid_scalar(zl)
                lp += -float(_softplus(-zu)) - float(_softplus(zl)) + l1m_e3
                g_zu = 1.0 - pu
                g_zl = -pl
                g_k[2] += g_zu
                g_k[1] += g_zl
                g_e3_gap += -dl1m_e3
                g_eta = -(g_zu + g_zl)

            grad[5 + s] += g_eta
            grad[tv_idx + 1 + m] += g_eta
            grad[3] += g_eta * xi

        # Chain rule from [k1, k2, k3] and gaps [e2, e3] back to [k1, d2, d3]
        grad[0] += g_k[0] + g_k[1] + g_k[2]
        grad[1] += (g_k[1] + g_k[2] + g_e2_gap) * e2
        grad[2] += (g_k[2] + g_e3_gap) * e3
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. HmetadCrossedSdt (`friends_hmetad_sdt`, dim = 22, Grade B)
# ---------------------------------------------------------------------------


class HmetadCrossedSdt:
    """Hierarchical meta-d' crossed SDT confidence-rating model (`4` subjects, `dim=22`)."""

    case_id: str = "friends_hmetad_sdt"
    dim: int = 22

    def __init__(self) -> None:
        self.n_subj: int = 4
        true_d = (0.25, 1.1, 1.5, 1.9)
        true_c = (-0.1, 0.2, -0.15, 0.05)
        true_log_m = (-0.2, 0.1, 0.0, 0.25)
        rng = DetRng(2026_03)

        counts = np.zeros((4, 2, 2, 3), dtype=np.float64)
        for s in range(4):
            dp = true_d[s]
            c = true_c[s]
            md = dp * math.exp(true_log_m[s])
            c20 = (c - 1.1, c - 0.5)
            c21 = (c + 0.5, c + 1.1)
            for stim in range(2):
                sign = 0.5 if stim == 1 else -0.5
                p_r1 = 1.0 - float(ndtr(c - sign * dp))
                p_r0 = 1.0 - p_r1
                mu2 = sign * md
                den0 = max(float(ndtr(c - mu2)), 1e-12)
                den1 = max(1.0 - float(ndtr(c - mu2)), 1e-12)
                p0 = (
                    float(ndtr(c20[0] - mu2)) / den0,
                    (float(ndtr(c20[1] - mu2)) - float(ndtr(c20[0] - mu2))) / den0,
                    (float(ndtr(c - mu2)) - float(ndtr(c20[1] - mu2))) / den0,
                )
                p1 = (
                    (float(ndtr(c21[0] - mu2)) - float(ndtr(c - mu2))) / den1,
                    (float(ndtr(c21[1] - mu2)) - float(ndtr(c21[0] - mu2))) / den1,
                    (1.0 - float(ndtr(c21[1] - mu2))) / den1,
                )
                probs = (
                    p_r0 * p0[0],
                    p_r0 * p0[1],
                    p_r0 * p0[2],
                    p_r1 * p1[0],
                    p_r1 * p1[1],
                    p_r1 * p1[2],
                )
                for _ in range(80):
                    u = rng.next_f64()
                    acc = 0.0
                    chosen = 5
                    for k in range(6):
                        acc += probs[k]
                        if u < acc:
                            chosen = k
                            break
                    counts[s, stim, chosen // 3, chosen % 3] += 1.0

        self.counts: np.ndarray = counts

    def export_data(self) -> dict[str, Any]:
        # Flatten counts into (4, 2, 2, 3) nested list for JSON / Stan array[4, 2, 2, 3] real
        return {
            "n_subj": self.n_subj,
            "counts": self.counts.tolist(),
        }

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim, dtype=np.float64)
        lp = 0.0

        # Hyperpriors on locations
        l, g = _log_normal_val_grad(float(x[0]), 1.0, 2.0)
        lp += l
        grad[0] += g
        l, g = _log_normal_val_grad(float(x[2]), 0.0, 1.5)
        lp += l
        grad[2] += g
        l, g = _log_normal_val_grad(float(x[4]), 0.0, 1.0)
        lp += l
        grad[4] += g

        # Hyperpriors on log-scales (HalfNormal(0, 1) + Jacobian)
        log_td, log_tc, log_tm = float(x[1]), float(x[3]), float(x[5])
        l, g = _log_half_normal_logscale_val_grad(log_td, 1.0)
        lp += l
        grad[1] += g
        l, g = _log_half_normal_logscale_val_grad(log_tc, 1.0)
        lp += l
        grad[3] += g
        l, g = _log_half_normal_logscale_val_grad(log_tm, 1.0)
        lp += l
        grad[5] += g

        # Confidence threshold log-increments ~ N(-0.5, 1.0^2)
        e01 = math.exp(float(x[18]))
        e00 = math.exp(float(x[19]))
        e10 = math.exp(float(x[20]))
        e11 = math.exp(float(x[21]))
        for i in range(18, 22):
            l, g = _log_normal_val_grad(float(x[i]), -0.5, 1.0)
            lp += l
            grad[i] += g

        inv_td2 = math.exp(-2.0 * log_td)
        inv_tc2 = math.exp(-2.0 * log_tc)
        inv_tm2 = math.exp(-2.0 * log_tm)

        for s in range(self.n_subj):
            dp = float(x[6 + s])
            c = float(x[10 + s])
            lm = float(x[14 + s])

            # Hierarchical normal priors
            dd = dp - float(x[0])
            lp += -0.5 * dd * dd * inv_td2 - log_td - HALF_LOG_2PI
            grad[6 + s] += -dd * inv_td2
            grad[0] += dd * inv_td2
            grad[1] += dd * dd * inv_td2 - 1.0

            dc = c - float(x[2])
            lp += -0.5 * dc * dc * inv_tc2 - log_tc - HALF_LOG_2PI
            grad[10 + s] += -dc * inv_tc2
            grad[2] += dc * inv_tc2
            grad[3] += dc * dc * inv_tc2 - 1.0

            dm = lm - float(x[4])
            lp += -0.5 * dm * dm * inv_tm2 - log_tm - HALF_LOG_2PI
            grad[14 + s] += -dm * inv_tm2
            grad[4] += dm * inv_tm2
            grad[5] += dm * dm * inv_tm2 - 1.0

            em = math.exp(lm)
            md = dp * em
            c20_1 = c - e01
            c20_0 = c20_1 - e00
            c21_0 = c + e10
            c21_1 = c21_0 + e11

            for stim in range(2):
                sign = 0.5 if stim == 1 else -0.5

                # Type 1: z1 = c - sign * dp
                z1 = c - sign * dp
                lp_r0, g_r0 = log_phi_exact_scalar(z1)
                lp_r1, g_r1_neg = log_phi_exact_scalar(-z1)
                n_r0 = float(np.sum(self.counts[s, stim, 0]))
                n_r1 = float(np.sum(self.counts[s, stim, 1]))
                lp += n_r0 * lp_r0 + n_r1 * lp_r1
                g_z1 = n_r0 * g_r0 - n_r1 * g_r1_neg
                grad[10 + s] += g_z1
                grad[6 + s] -= sign * g_z1

                # Type 2: mu2 = sign * md
                mu2 = sign * md
                zc = c - mu2
                z00 = c20_0 - mu2
                z01 = c20_1 - mu2
                z10 = c21_0 - mu2
                z11 = c21_1 - mu2

                lden0, g_den0_zc = log_phi_exact_scalar(zc)
                lden1, g_den1_negzc = log_phi_exact_scalar(-zc)

                g_mu2 = 0.0
                g_c_t2 = 0.0
                g_c20_0 = 0.0
                g_c20_1 = 0.0
                g_c21_0 = 0.0
                g_c21_1 = 0.0

                # R = 0 cells: (-inf, z00], (z00, z01], (z01, zc]
                cnt00 = float(self.counts[s, stim, 0, 0])
                cnt01 = float(self.counts[s, stim, 0, 1])
                cnt02 = float(self.counts[s, stim, 0, 2])
                if n_r0 > 0.0:
                    lp -= n_r0 * lden0
                    g_c_t2 -= n_r0 * g_den0_zc
                    g_mu2 += n_r0 * g_den0_zc
                if cnt00 > 0.0:
                    lv, gv = log_phi_exact_scalar(z00)
                    lp += cnt00 * lv
                    g_c20_0 += cnt00 * gv
                    g_mu2 -= cnt00 * gv
                if cnt01 > 0.0:
                    lv, ga, gb = log_phi_diff_exact_scalar(z00, z01)
                    lp += cnt01 * lv
                    g_c20_0 += cnt01 * ga
                    g_c20_1 += cnt01 * gb
                    g_mu2 -= cnt01 * (ga + gb)
                if cnt02 > 0.0:
                    lv, ga, gb = log_phi_diff_exact_scalar(z01, zc)
                    lp += cnt02 * lv
                    g_c20_1 += cnt02 * ga
                    g_c_t2 += cnt02 * gb
                    g_mu2 -= cnt02 * (ga + gb)

                # R = 1 cells: (zc, z10], (z10, z11], (z11, inf)
                cnt10 = float(self.counts[s, stim, 1, 0])
                cnt11 = float(self.counts[s, stim, 1, 1])
                cnt12 = float(self.counts[s, stim, 1, 2])
                if n_r1 > 0.0:
                    lp -= n_r1 * lden1
                    g_c_t2 += n_r1 * g_den1_negzc
                    g_mu2 -= n_r1 * g_den1_negzc
                if cnt10 > 0.0:
                    lv, ga, gb = log_phi_diff_exact_scalar(zc, z10)
                    lp += cnt10 * lv
                    g_c_t2 += cnt10 * ga
                    g_c21_0 += cnt10 * gb
                    g_mu2 -= cnt10 * (ga + gb)
                if cnt11 > 0.0:
                    lv, ga, gb = log_phi_diff_exact_scalar(z10, z11)
                    lp += cnt11 * lv
                    g_c21_0 += cnt11 * ga
                    g_c21_1 += cnt11 * gb
                    g_mu2 -= cnt11 * (ga + gb)
                if cnt12 > 0.0:
                    lv, gv_neg = log_phi_exact_scalar(-z11)
                    lp += cnt12 * lv
                    g_c21_1 -= cnt12 * gv_neg
                    g_mu2 += cnt12 * gv_neg

                # Chain rule back to c_s, e01, e00, e10, e11, dp_s, lm_s
                grad[10 + s] += g_c_t2 + g_c20_0 + g_c20_1 + g_c21_0 + g_c21_1
                grad[18] -= (g_c20_0 + g_c20_1) * e01
                grad[19] -= g_c20_0 * e00
                grad[20] += (g_c21_0 + g_c21_1) * e10
                grad[21] += g_c21_1 * e11
                grad[6 + s] += g_mu2 * sign * em
                grad[14 + s] += g_mu2 * sign * dp * em

        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. GpLengthscaleFunnel (`friends_gp_lengthscale_funnel`, dim = 27, Grade A)
# ---------------------------------------------------------------------------


class GpLengthscaleFunnel:
    """Uncollapsed 1D squared-exponential GP (`N=24, dim=27`, Grade A 3D quadrature + exact conditional)."""

    case_id: str = "friends_gp_lengthscale_funnel"
    dim: int = 27

    def __init__(self) -> None:
        self.N: int = 24
        rng = DetRng(2026_04)
        x_obs = np.empty(self.N, dtype=np.float64)
        y_obs = np.empty(self.N, dtype=np.float64)
        for i in range(self.N):
            x = -3.0 + 6.0 * float(i) / float(self.N - 1)
            f = 1.2 * math.sin(1.5 * x) + 0.4 * x
            y = f + 0.25 * rng.normal()
            x_obs[i] = x
            y_obs[i] = y
        self.x_obs: np.ndarray = x_obs
        self.y_obs: np.ndarray = y_obs
        self.sq_dist: np.ndarray = (x_obs[:, None] - x_obs[None, :]) ** 2
        self._grid_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]] | None = None

    def export_data(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "x_obs": self.x_obs.tolist(),
            "y_obs": self.y_obs.tolist(),
            "sq_dist": self.sq_dist.tolist(),
        }

    def collapsed_log_density(self, log_alpha: float, log_ell: float, log_sigma: float) -> float:
        """Exact collapsed marginal `log p(log_alpha, log_ell, log_sigma, y)`."""
        lp_a, _ = _log_half_normal_logscale_val_grad(log_alpha, 2.0)
        lp_l, _ = _log_normal_val_grad(log_ell, 0.0, 0.7)
        lp_s, _ = _log_half_normal_logscale_val_grad(log_sigma, 1.0)
        alpha2 = math.exp(2.0 * log_alpha)
        inv_2l2 = 0.5 * math.exp(-2.0 * log_ell)
        sigma2 = math.exp(2.0 * log_sigma)
        R = np.exp(-self.sq_dist * inv_2l2)
        R[np.diag_indices(self.N)] += 1e-6
        K_tot = alpha2 * R
        K_tot[np.diag_indices(self.N)] += sigma2
        L = np.linalg.cholesky(K_tot)
        w = np.linalg.solve(L, self.y_obs)
        log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
        return float(lp_a + lp_l + lp_s - 0.5 * log_det - 0.5 * float(np.dot(w, w)) - self.N * HALF_LOG_2PI)

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim, dtype=np.float64)

        log_alpha = float(x[0])
        log_ell = float(x[1])
        log_sigma = float(x[2])
        z = x[3:]

        lp_a, g_la = _log_half_normal_logscale_val_grad(log_alpha, 2.0)
        lp_l, g_ll = _log_normal_val_grad(log_ell, 0.0, 0.7)
        lp_s, g_ls = _log_half_normal_logscale_val_grad(log_sigma, 1.0)
        lp = lp_a + lp_l + lp_s
        grad[0] += g_la
        grad[1] += g_ll
        grad[2] += g_ls

        alpha = math.exp(log_alpha)
        inv_ell2 = math.exp(-2.0 * log_ell)
        # Fix the order of the rank-one updates and use scalar libm exp,
        # since LAPACK blocking and vector exp vary by host. The 1e-6
        # nugget makes lengthscale gradients sensitive to one-ulp changes.
        R_signal = np.array([math.exp(-0.5 * d * inv_ell2) for d in self.sq_dist.flat]).reshape(self.N, self.N)
        L_R = R_signal.copy()
        L_R[np.diag_indices(self.N)] += 1e-6
        # Forward derivative with respect to the sole kernel parameter log(ell).
        dL = R_signal * (self.sq_dist * inv_ell2)
        for j in range(self.N):
            L_R[j, j] = math.sqrt(L_R[j, j])
            dL[j, j] = 0.5 * dL[j, j] / L_R[j, j]
            col, dcol = L_R[j + 1 :, j], dL[j + 1 :, j]
            col /= L_R[j, j]
            dcol -= col * dL[j, j]
            dcol /= L_R[j, j]
            L_R[j + 1 :, j + 1 :] -= np.outer(col, col)
            update = np.outer(dcol, col)
            dL[j + 1 :, j + 1 :] -= update + update.T
        L_R = np.tril(L_R)

        # z ~ N(0, I_N), f = alpha * (L_R @ z)
        lp += -0.5 * float(np.dot(z, z)) - self.N * HALF_LOG_2PI
        grad[3:] += -z
        f = alpha * (L_R @ z)

        # y ~ N(f, sigma^2)
        inv_s2 = math.exp(-2.0 * log_sigma)
        r = self.y_obs - f
        lp += -0.5 * float(np.dot(r, r)) * inv_s2 - self.N * (log_sigma + HALF_LOG_2PI)
        g_f = r * inv_s2
        grad[0] += float(np.dot(g_f, f))
        grad[2] += float(np.dot(r, r)) * inv_s2 - float(self.N)
        grad[3:] += alpha * (L_R.T @ g_f)

        grad[1] += alpha * float(g_f @ (np.tril(dL) @ z))
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)

    def _build_3d_grid(
        self,
        n_alpha: int = 36,
        n_ell: int = 40,
        n_sigma: int = 36,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
        """Lazily build the 36x40x36 (= 51,840 pt) collapsed 3D quadrature table in ~20 ms."""
        if self._grid_cache is not None:
            return self._grid_cache

        a_lo, a_hi = -1.8, 2.2
        l_lo, l_hi = -1.6, 1.6
        s_lo, s_hi = -3.0, 0.6
        ha = (a_hi - a_lo) / float(n_alpha)
        hl = (l_hi - l_lo) / float(n_ell)
        hs = (s_hi - s_lo) / float(n_sigma)

        la_grid = a_lo + (np.arange(n_alpha, dtype=np.float64) + 0.5) * ha
        ll_grid = l_lo + (np.arange(n_ell, dtype=np.float64) + 0.5) * hl
        ls_grid = s_lo + (np.arange(n_sigma, dtype=np.float64) + 0.5) * hs

        # Eigendecompose R(ell) for each of the 40 lengthscales: K + sigma^2 I = alpha^2 R + (sigma^2 + 1e-6) I
        eigvals = np.empty((n_ell, self.N), dtype=np.float64)
        qty2 = np.empty((n_ell, self.N), dtype=np.float64)
        for j, ll in enumerate(ll_grid):
            R = np.exp(-0.5 * self.sq_dist * math.exp(-2.0 * float(ll)))
            w, Q = np.linalg.eigh(R)
            eigvals[j] = np.maximum(w, 0.0)
            proj = Q.T @ self.y_obs
            qty2[j] = proj * proj

        a2 = np.exp(2.0 * la_grid)[:, None, None, None]  # (A, 1, 1, 1)
        s2 = np.exp(2.0 * ls_grid)[None, None, :, None]  # (1, 1, S, 1)
        d = a2 * (eigvals[None, :, None, :] + 1e-6) + s2  # (A, L, S, N)

        log_det = np.sum(np.log(d), axis=-1)  # (A, L, S)
        quad = np.sum(qty2[None, :, None, :] / d, axis=-1)  # (A, L, S)

        lp_a = -0.5 * (np.exp(la_grid) / 2.0) ** 2 + la_grid
        lp_l = -0.5 * (ll_grid / 0.7) ** 2
        lp_s = -0.5 * (np.exp(ls_grid) / 1.0) ** 2 + ls_grid

        lw_flat = (
            lp_a[:, None, None]
            + lp_l[None, :, None]
            + lp_s[None, None, :]
            - 0.5 * log_det
            - 0.5 * quad
        ).reshape(-1)
        w = np.exp(lw_flat - float(np.max(lw_flat)))
        w /= float(np.sum(w))
        cdf = np.cumsum(w)
        cdf[-1] = 1.0

        self._grid_cache = (la_grid, ll_grid, ls_grid, lw_flat, cdf, (ha, hl, hs))
        return self._grid_cache

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Grade-A exact/quadrature sampler: 3D collapsed grid + within-cell SIR + exact 24D GP conditional."""
        n = int(n)
        la_grid, ll_grid, ls_grid, lw_flat, cdf, (ha, hl, hs) = self._build_3d_grid()
        n_ell = len(ll_grid)
        n_sigma = len(ls_grid)
        eye = np.eye(self.N, dtype=np.float64)

        # Oversample 2x from the 3D piecewise-constant cell proposal and SIR with exact collapsed marginal
        # (>93% ESS, removing within-cell uniform-jitter smearing cleanly).
        m = max(2 * n, n + 64)
        flat = np.minimum(np.searchsorted(cdf, rng.random(m), side="right"), len(cdf) - 1)
        ia = flat // (n_ell * n_sigma)
        rem = flat % (n_ell * n_sigma)
        il = rem // n_sigma
        isig = rem % n_sigma

        la_p = la_grid[ia] + rng.uniform(-0.5 * ha, 0.5 * ha, size=m)
        ll_p = ll_grid[il] + rng.uniform(-0.5 * hl, 0.5 * hl, size=m)
        ls_p = ls_grid[isig] + rng.uniform(-0.5 * hs, 0.5 * hs, size=m)

        R_p = np.exp(-0.5 * self.sq_dist[None, :, :] * np.exp(-2.0 * ll_p)[:, None, None]) + 1e-6 * eye[None, :, :]
        K_tot = (
            np.exp(2.0 * la_p)[:, None, None] * R_p
            + np.exp(2.0 * ls_p)[:, None, None] * eye[None, :, :]
        )
        L_tot = np.linalg.cholesky(K_tot)
        log_det = 2.0 * np.sum(np.log(np.diagonal(L_tot, axis1=-2, axis2=-1)), axis=-1)
        y_sol = np.linalg.solve(L_tot, np.broadcast_to(self.y_obs[None, :, None], (m, self.N, 1)))[:, :, 0]
        lp_jit = (
            -0.5 * (np.exp(la_p) / 2.0) ** 2
            + la_p
            - 0.5 * (ll_p / 0.7) ** 2
            - 0.5 * np.exp(2.0 * ls_p)
            + ls_p
            - 0.5 * log_det
            - 0.5 * np.sum(y_sol * y_sol, axis=-1)
        )
        lw_sir = lp_jit - lw_flat[flat]
        lw_sir -= float(np.max(lw_sir))
        w_sir = np.exp(lw_sir)
        w_sir /= float(np.sum(w_sir))
        cdf_sir = np.cumsum(w_sir)
        cdf_sir[-1] = 1.0
        pick = np.minimum(np.searchsorted(cdf_sir, rng.random(n), side="right"), m - 1)
        la, ll, ls = la_p[pick], ll_p[pick], ls_p[pick]

        # Vectorized batched Cholesky of R(ell) + 1e-6 * I and exact conditional z | y, K, sigma:
        #   L_K = alpha * cholesky(R + 1e-6 * I)
        #   P_z = I + sigma^{-2} L_K^T L_K  (min eig >= 1, always well-conditioned)
        #   z ~ N(P_z^{-1} (sigma^{-2} L_K^T y), P_z^{-1})
        inv_2l2 = 0.5 * np.exp(-2.0 * ll)  # (n,)
        inv_s2 = np.exp(-2.0 * ls)  # (n,)

        R_sel = np.exp(-self.sq_dist[None, :, :] * inv_2l2[:, None, None]) + 1e-6 * eye[None, :, :]
        L_K = np.exp(la)[:, None, None] * np.linalg.cholesky(R_sel)  # (n, N, N)

        LtL = np.matmul(np.swapaxes(L_K, -1, -2), L_K)
        P_z = eye[None, :, :] + inv_s2[:, None, None] * LtL
        C_z = np.linalg.cholesky(P_z)  # (n, N, N)

        Lty = np.einsum("nji,j->ni", L_K, self.y_obs) * inv_s2[:, None]
        v = np.linalg.solve(C_z, Lty[:, :, None])[:, :, 0]
        eps = rng.standard_normal((n, self.N))
        z = np.linalg.solve(np.swapaxes(C_z, -1, -2), (v + eps)[:, :, None])[:, :, 0]

        out = np.empty((n, self.dim), dtype=np.float64)
        out[:, 0] = la
        out[:, 1] = ll
        out[:, 2] = ls
        out[:, 3:] = z
        return out


# ---------------------------------------------------------------------------
# 5. Bnn2LayerMoons (`friends_bnn_xor_moons`, dim = 28, Grade B)
# ---------------------------------------------------------------------------


class Bnn2LayerMoons:
    """2 -> 6 -> 1 tanh BNN on synthetic two-moons (`N_train=60, N_test=40, dim=28`)."""

    case_id: str = "friends_bnn_xor_moons"
    dim: int = 28
    HIDDEN: int = 6
    D_IN: int = 2
    PRED_N: int = 40
    is_bnn: bool = True

    def __init__(self) -> None:
        rng = DetRng(2026_05)

        def _make_moons(n: int) -> tuple[np.ndarray, np.ndarray]:
            xs = np.empty((n, 2), dtype=np.float64)
            ys = np.empty(n, dtype=np.float64)
            for i in range(n):
                c = i % 2
                t = math.pi * rng.next_f64()
                if c == 0:
                    x1, x2 = math.cos(t), math.sin(t)
                else:
                    x1, x2 = 1.0 - math.cos(t), 0.5 - math.sin(t)
                xs[i, 0] = x1 + 0.15 * rng.normal()
                xs[i, 1] = x2 + 0.15 * rng.normal()
                ys[i] = float(c)
            return xs, ys

        self.x_train, self.y_train = _make_moons(60)
        self.x_test, self.y_test = _make_moons(40)

    def export_data(self) -> dict[str, Any]:
        return {
            "N_train": int(len(self.y_train)),
            "D_in": self.D_IN,
            "H": self.HIDDEN,
            "X_train": self.x_train.tolist(),
            "y_train": self.y_train.astype(np.int64).tolist(),
        }

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim, dtype=np.float64)

        W1 = x[0:12].reshape(self.HIDDEN, self.D_IN)
        b1 = x[12:18]
        W2 = x[18:24]
        b2 = float(x[24])
        ls_w1, ls_b1, ls_w2 = float(x[25]), float(x[26]), float(x[27])

        lp1, g1 = _log_half_normal_logscale_val_grad(ls_w1, 1.5)
        lp2, g2 = _log_half_normal_logscale_val_grad(ls_b1, 1.5)
        lp3, g3 = _log_half_normal_logscale_val_grad(ls_w2, 1.5)
        lp = lp1 + lp2 + lp3
        grad[25] += g1
        grad[26] += g2
        grad[27] += g3

        inv_sw1 = math.exp(-2.0 * ls_w1)
        inv_sb1 = math.exp(-2.0 * ls_b1)
        inv_sw2 = math.exp(-2.0 * ls_w2)

        w1_sq = float(np.sum(W1 * W1))
        b1_sq = float(np.sum(b1 * b1))
        w2_sq = float(np.sum(W2 * W2))

        lp += -0.5 * w1_sq * inv_sw1 - 12.0 * (ls_w1 + HALF_LOG_2PI)
        lp += -0.5 * b1_sq * inv_sb1 - 6.0 * (ls_b1 + HALF_LOG_2PI)
        lp += -0.5 * w2_sq * inv_sw2 - 6.0 * (ls_w2 + HALF_LOG_2PI)

        grad[0:12] += (-W1 * inv_sw1).reshape(-1)
        grad[25] += w1_sq * inv_sw1 - 12.0
        grad[12:18] += -b1 * inv_sb1
        grad[26] += b1_sq * inv_sb1 - 6.0
        grad[18:24] += -W2 * inv_sw2
        grad[27] += w2_sq * inv_sw2 - 6.0

        lb2, gb2 = _log_normal_val_grad(b2, 0.0, 2.0)
        lp += lb2
        grad[24] += gb2

        # Forward + backward over training data
        act = np.tanh(self.x_train @ W1.T + b1[None, :])  # (60, 6)
        logits = act @ W2 + b2  # (60,)
        lp += float(np.sum(-_softplus((1.0 - 2.0 * self.y_train) * logits)))

        g_logit = self.y_train - _sigmoid(logits)  # (60,)
        grad[24] += float(np.sum(g_logit))
        grad[18:24] += g_logit @ act
        g_z = (g_logit[:, None] * W2[None, :]) * (1.0 - act * act)  # (60, 6)
        grad[12:18] += np.sum(g_z, axis=0)
        grad[0:12] += (g_z.T @ self.x_train).reshape(-1)
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)

    def forward_logits_batch(self, u_draws: np.ndarray, x_pts: np.ndarray | None = None) -> np.ndarray:
        pts = self.x_test if x_pts is None else np.asarray(x_pts, dtype=np.float64)
        arr = np.asarray(u_draws, dtype=np.float64)
        lead = arr.shape[:-1]
        flat = arr.reshape(-1, self.dim)
        W1 = flat[:, 0:12].reshape(-1, self.HIDDEN, self.D_IN)
        b1 = flat[:, 12:18]
        W2 = flat[:, 18:24]
        b2 = flat[:, 24]
        # (M, N_pts, H)
        z1 = np.einsum("nd,mhd->mnh", pts, W1) + b1[:, None, :]
        act = np.tanh(z1)
        logits = np.einsum("mnh,mh->mn", act, W2) + b2[:, None]
        return logits.reshape(*lead, len(pts))

    def forward_functional(self, u_draws: np.ndarray) -> np.ndarray:
        """`(..., 40)` held-out test logits on first 40 test points, invariant to `B_6`."""
        return self.forward_logits_batch(u_draws, self.x_test[: self.PRED_N])

    def forward_predictive(self, u_draws: np.ndarray) -> np.ndarray:
        """`(..., 40)` held-out test probabilities `sigmoid(logit(x_test))`, invariant to `B_6`."""
        return _sigmoid(self.forward_functional(u_draws))

    def null_predictive_baselines(self) -> dict[str, float]:
        """Held-out uniform NLL/Brier (`log(2)`, `0.25`) and majority-class hard-guess null ECE."""
        y = self.y_test
        maj = 1.0 if float(np.mean(self.y_train)) >= 0.5 else 0.0
        null_ece = expected_calibration_error(np.ones(len(y), dtype=np.float64), (y > 0.5) == (maj > 0.5))
        return {
            "null_mean_nll": math.log(2.0),
            "null_brier": float(np.mean((y - 0.5) ** 2)),
            "null_ece": null_ece,
        }

    def predictive_summary(self, u_draws: np.ndarray, *, wall_seconds: float | None = None) -> dict[str, float]:
        arr = np.asarray(u_draws, dtype=np.float64).reshape(-1, self.dim)
        if len(arr) == 0:
            empty = {"elpd": -math.inf, "mean_nll": math.inf, "brier": 1.0, "accuracy": 0.0, "accuracy_pct": 0.0, "ece": 1.0}
            return _attach_predictive_efficiency(empty, self.null_predictive_baselines(), wall_seconds)
        logits = self.forward_logits_batch(arr, self.x_test)  # (M, 40)
        probs = _sigmoid(logits)
        y = self.y_test  # (40,)
        y_sign = np.where(y > 0.5, 1.0, -1.0)
        log_p_y = -_softplus(-y_sign[None, :] * logits)  # (M, 40)
        lppd = logsumexp(log_p_y, axis=0) - math.log(len(arr))
        elpd = float(np.sum(lppd))
        p_mean = np.mean(probs, axis=0)
        brier = float(np.mean((y - p_mean) ** 2))
        pred_1 = p_mean >= 0.5
        true_1 = y > 0.5
        correct = pred_1 == true_1
        acc = float(np.mean(correct))
        conf = np.where(pred_1, p_mean, 1.0 - p_mean)
        ece = expected_calibration_error(conf, correct)
        out = {
            "elpd": elpd,
            "mean_nll": float(-elpd / len(y)),
            "brier": brier,
            "accuracy": acc,
            "accuracy_pct": 100.0 * acc,
            "ece": ece,
        }
        return _attach_predictive_efficiency(out, self.null_predictive_baselines(), wall_seconds)


# ---------------------------------------------------------------------------
# 6. BreastCancerBnn (`friends_breast_cancer_bnn`, dim = 259, Grade B)
# ---------------------------------------------------------------------------


class BreastCancerBnn:
    """UCI Breast Cancer Wisconsin `30 -> 8 -> 1` tanh BNN (`N_train=455, N_test=114, dim=259`)."""

    case_id: str = "friends_breast_cancer_bnn"
    D_IN: int = 30
    HIDDEN: int = 8
    OFF_B1: int = 240
    OFF_W2: int = 248
    OFF_B2: int = 256
    IDX_LOG_TAU1: int = 257
    IDX_LOG_TAU2: int = 258
    dim: int = 259
    PRED_N: int = 40
    is_bnn: bool = True

    def __init__(self) -> None:
        self.x_train, self.y_train, self.x_test, self.y_test = load_breast_cancer_standardized()

    def export_data(self) -> dict[str, Any]:
        return {
            "N_train": int(len(self.y_train)),
            "D_in": self.D_IN,
            "H": self.HIDDEN,
            "X_train": self.x_train.tolist(),
            "y_train": self.y_train.astype(np.int64).tolist(),
        }

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim, dtype=np.float64)

        W1 = x[: self.OFF_B1].reshape(self.HIDDEN, self.D_IN)
        b1 = x[self.OFF_B1 : self.OFF_W2]
        W2 = x[self.OFF_W2 : self.OFF_B2]
        b2 = float(x[self.OFF_B2])
        lt1 = float(x[self.IDX_LOG_TAU1])
        lt2 = float(x[self.IDX_LOG_TAU2])

        lp_lt1, g_lt1 = _log_normal_val_grad(lt1, 0.0, 1.0)
        lp_lt2, g_lt2 = _log_normal_val_grad(lt2, 0.0, 1.0)
        lp = lp_lt1 + lp_lt2
        grad[self.IDX_LOG_TAU1] += g_lt1
        grad[self.IDX_LOG_TAU2] += g_lt2

        inv_t1_sq = math.exp(-2.0 * lt1)
        inv_t2_sq = math.exp(-2.0 * lt2)

        w1_sq = float(np.sum(W1 * W1))
        w2_sq = float(np.sum(W2 * W2))
        lp += -0.5 * w1_sq * inv_t1_sq - float(self.OFF_B1) * (lt1 + HALF_LOG_2PI)
        lp += -0.5 * w2_sq * inv_t2_sq - float(self.HIDDEN) * (lt2 + HALF_LOG_2PI)

        grad[: self.OFF_B1] += (-W1 * inv_t1_sq).reshape(-1)
        grad[self.IDX_LOG_TAU1] += w1_sq * inv_t1_sq - float(self.OFF_B1)
        grad[self.OFF_W2 : self.OFF_B2] += -W2 * inv_t2_sq
        grad[self.IDX_LOG_TAU2] += w2_sq * inv_t2_sq - float(self.HIDDEN)

        # b1, b2 ~ N(0, 2^2)
        inv_b2 = 0.25
        lp += -0.5 * float(np.sum(b1 * b1)) * inv_b2 - float(self.HIDDEN) * (LOG_2 + HALF_LOG_2PI)
        grad[self.OFF_B1 : self.OFF_W2] += -b1 * inv_b2
        lb2, gb2 = _log_normal_val_grad(b2, 0.0, 2.0)
        lp += lb2
        grad[self.OFF_B2] += gb2

        # Forward + backward over training data
        act = np.tanh(self.x_train @ W1.T + b1[None, :])  # (455, 8)
        logits = act @ W2 + b2  # (455,)
        lp += float(np.sum(-_softplus((1.0 - 2.0 * self.y_train) * logits)))

        g_logit = self.y_train - _sigmoid(logits)
        grad[self.OFF_B2] += float(np.sum(g_logit))
        grad[self.OFF_W2 : self.OFF_B2] += g_logit @ act
        g_z = (g_logit[:, None] * W2[None, :]) * (1.0 - act * act)
        grad[self.OFF_B1 : self.OFF_W2] += np.sum(g_z, axis=0)
        grad[: self.OFF_B1] += (g_z.T @ self.x_train).reshape(-1)
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)

    def forward_logits_batch(self, u_draws: np.ndarray, x_pts: np.ndarray | None = None) -> np.ndarray:
        pts = self.x_test if x_pts is None else np.asarray(x_pts, dtype=np.float64)
        arr = np.asarray(u_draws, dtype=np.float64)
        lead = arr.shape[:-1]
        flat = arr.reshape(-1, self.dim)
        W1 = flat[:, : self.OFF_B1].reshape(-1, self.HIDDEN, self.D_IN)
        b1 = flat[:, self.OFF_B1 : self.OFF_W2]
        W2 = flat[:, self.OFF_W2 : self.OFF_B2]
        b2 = flat[:, self.OFF_B2]
        act = np.tanh(np.einsum("nd,mhd->mnh", pts, W1) + b1[:, None, :])
        logits = np.einsum("mnh,mh->mn", act, W2) + b2[:, None]
        return logits.reshape(*lead, len(pts))

    def forward_functional(self, u_draws: np.ndarray) -> np.ndarray:
        """`(..., 40)` held-out test logits on first 40 test points, invariant to `B_8`."""
        return self.forward_logits_batch(u_draws, self.x_test[: self.PRED_N])

    def forward_predictive(self, u_draws: np.ndarray) -> np.ndarray:
        """`(..., 40)` held-out test probabilities on first 40 test points, invariant to `B_8`."""
        return _sigmoid(self.forward_functional(u_draws))

    def null_predictive_baselines(self) -> dict[str, float]:
        """Held-out uniform NLL/Brier (`log(2)`, `0.25`) and majority-class hard-guess null ECE."""
        y = self.y_test
        maj = 1.0 if float(np.mean(self.y_train)) >= 0.5 else 0.0
        null_ece = expected_calibration_error(np.ones(len(y), dtype=np.float64), (y > 0.5) == (maj > 0.5))
        return {
            "null_mean_nll": math.log(2.0),
            "null_brier": float(np.mean((y - 0.5) ** 2)),
            "null_ece": null_ece,
        }

    def predictive_summary(self, u_draws: np.ndarray, *, wall_seconds: float | None = None) -> dict[str, float]:
        arr = np.asarray(u_draws, dtype=np.float64).reshape(-1, self.dim)
        if len(arr) == 0:
            empty = {"elpd": -math.inf, "mean_nll": math.inf, "brier": 1.0, "accuracy": 0.0, "accuracy_pct": 0.0, "ece": 1.0}
            return _attach_predictive_efficiency(empty, self.null_predictive_baselines(), wall_seconds)
        logits = self.forward_logits_batch(arr, self.x_test)  # (M, 114)
        probs = _sigmoid(logits)
        y = self.y_test
        y_sign = np.where(y > 0.5, 1.0, -1.0)
        log_p_y = -_softplus(-y_sign[None, :] * logits)
        lppd = logsumexp(log_p_y, axis=0) - math.log(len(arr))
        elpd = float(np.sum(lppd))
        p_mean = np.mean(probs, axis=0)
        brier = float(np.mean((y - p_mean) ** 2))
        pred_1 = p_mean >= 0.5
        true_1 = y > 0.5
        correct = pred_1 == true_1
        acc = float(np.mean(correct))
        conf = np.where(pred_1, p_mean, 1.0 - p_mean)
        ece = expected_calibration_error(conf, correct)
        out = {
            "elpd": elpd,
            "mean_nll": float(-elpd / len(y)),
            "brier": brier,
            "accuracy": acc,
            "accuracy_pct": 100.0 * acc,
            "ece": ece,
        }
        return _attach_predictive_efficiency(out, self.null_predictive_baselines(), wall_seconds)


# ---------------------------------------------------------------------------
# 7. DigitsBnn (`friends_digits_bnn`, dim = 612, Grade B)
# ---------------------------------------------------------------------------


class DigitsBnn:
    """UCI Optdigits 8x8 `64 -> 8 -> 10` tanh softmax BNN (`N_train=500, N_test=300, dim=612`)."""

    case_id: str = "friends_digits_bnn"
    D_IN: int = 64
    HIDDEN: int = 8
    N_CLASSES: int = 10
    OFF_B1: int = 512
    OFF_W2: int = 520
    OFF_B2: int = 600
    IDX_LOG_TAU1: int = 610
    IDX_LOG_TAU2: int = 611
    dim: int = 612
    PRED_N: int = 40
    is_bnn: bool = True

    def __init__(self) -> None:
        self.x_train, self.y_train, self.x_test, self.y_test = load_digits_standardized()

    def export_data(self) -> dict[str, Any]:
        return {
            "N_train": int(len(self.y_train)),
            "D_in": self.D_IN,
            "H": self.HIDDEN,
            "C": self.N_CLASSES,
            "X_train": self.x_train.tolist(),
            "y_train": (self.y_train + 1).tolist(),  # 1-based class index for Stan
        }

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim, dtype=np.float64)

        W1 = x[: self.OFF_B1].reshape(self.HIDDEN, self.D_IN)
        b1 = x[self.OFF_B1 : self.OFF_W2]
        W2 = x[self.OFF_W2 : self.OFF_B2].reshape(self.N_CLASSES, self.HIDDEN)
        b2 = x[self.OFF_B2 : self.IDX_LOG_TAU1]
        lt1 = float(x[self.IDX_LOG_TAU1])
        lt2 = float(x[self.IDX_LOG_TAU2])

        lp_lt1, g_lt1 = _log_normal_val_grad(lt1, 0.0, 1.0)
        lp_lt2, g_lt2 = _log_normal_val_grad(lt2, 0.0, 1.0)
        lp = lp_lt1 + lp_lt2
        grad[self.IDX_LOG_TAU1] += g_lt1
        grad[self.IDX_LOG_TAU2] += g_lt2

        inv_t1_sq = math.exp(-2.0 * lt1)
        inv_t2_sq = math.exp(-2.0 * lt2)
        w1_sq = float(np.sum(W1 * W1))
        w2_sq = float(np.sum(W2 * W2))

        lp += -0.5 * w1_sq * inv_t1_sq - float(self.OFF_B1) * (lt1 + HALF_LOG_2PI)
        lp += -0.5 * w2_sq * inv_t2_sq - float(self.N_CLASSES * self.HIDDEN) * (lt2 + HALF_LOG_2PI)
        grad[: self.OFF_B1] += (-W1 * inv_t1_sq).reshape(-1)
        grad[self.IDX_LOG_TAU1] += w1_sq * inv_t1_sq - float(self.OFF_B1)
        grad[self.OFF_W2 : self.OFF_B2] += (-W2 * inv_t2_sq).reshape(-1)
        grad[self.IDX_LOG_TAU2] += w2_sq * inv_t2_sq - float(self.N_CLASSES * self.HIDDEN)

        # b1 (8) and b2 (10) ~ N(0, 2^2)
        inv_b2 = 0.25
        lp += -0.5 * float(np.sum(b1 * b1)) * inv_b2 - float(self.HIDDEN) * (LOG_2 + HALF_LOG_2PI)
        lp += -0.5 * float(np.sum(b2 * b2)) * inv_b2 - float(self.N_CLASSES) * (LOG_2 + HALF_LOG_2PI)
        grad[self.OFF_B1 : self.OFF_W2] += -b1 * inv_b2
        grad[self.OFF_B2 : self.IDX_LOG_TAU1] += -b2 * inv_b2

        # Forward + backward over training data
        act = np.tanh(self.x_train @ W1.T + b1[None, :])  # (500, 8)
        logits = act @ W2.T + b2[None, :]  # (500, 10)
        lse = logsumexp(logits, axis=1)
        n_tr = len(self.y_train)
        idx = np.arange(n_tr)
        lp += float(np.sum(logits[idx, self.y_train] - lse))

        probs = np.exp(logits - lse[:, None])
        g_logits = -probs
        g_logits[idx, self.y_train] += 1.0  # (500, 10)

        grad[self.OFF_B2 : self.IDX_LOG_TAU1] += np.sum(g_logits, axis=0)
        grad[self.OFF_W2 : self.OFF_B2] += (g_logits.T @ act).reshape(-1)
        g_a = g_logits @ W2  # (500, 8)
        g_z = g_a * (1.0 - act * act)
        grad[self.OFF_B1 : self.OFF_W2] += np.sum(g_z, axis=0)
        grad[: self.OFF_B1] += (g_z.T @ self.x_train).reshape(-1)
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)

    def forward_logits_batch(self, u_draws: np.ndarray, x_pts: np.ndarray | None = None) -> np.ndarray:
        pts = self.x_test if x_pts is None else np.asarray(x_pts, dtype=np.float64)
        arr = np.asarray(u_draws, dtype=np.float64)
        lead = arr.shape[:-1]
        flat = arr.reshape(-1, self.dim)
        W1 = flat[:, : self.OFF_B1].reshape(-1, self.HIDDEN, self.D_IN)
        b1 = flat[:, self.OFF_B1 : self.OFF_W2]
        W2 = flat[:, self.OFF_W2 : self.OFF_B2].reshape(-1, self.N_CLASSES, self.HIDDEN)
        b2 = flat[:, self.OFF_B2 : self.IDX_LOG_TAU1]
        act = np.tanh(np.einsum("nd,mhd->mnh", pts, W1) + b1[:, None, :])  # (M, N_pts, H)
        logits = np.einsum("mnh,mch->mnc", act, W2) + b2[:, None, :]  # (M, N_pts, C)
        return logits.reshape(*lead, len(pts), self.N_CLASSES)

    def forward_functional(self, u_draws: np.ndarray) -> np.ndarray:
        """`(..., 40)` true-class log predictive probabilities `log p(y_test[i] | x_test[i], u)`, invariant to `B_8`."""
        logits = self.forward_logits_batch(u_draws, self.x_test[: self.PRED_N])  # (..., 40, 10)
        lse = logsumexp(logits, axis=-1)  # (..., 40)
        y40 = self.y_test[: self.PRED_N]
        idx = np.arange(self.PRED_N)
        true_logits = logits[..., idx, y40]
        return true_logits - lse

    def forward_predictive(self, u_draws: np.ndarray) -> np.ndarray:
        """`(..., 40)` true-class predictive probabilities `p(y_test[i] | x_test[i], u)` on first 40 test points."""
        return np.exp(self.forward_functional(u_draws))

    def null_predictive_baselines(self) -> dict[str, float]:
        """Held-out uniform NLL/Brier (`log(10)`, `0.9`) and majority-class hard-guess null ECE."""
        y = self.y_test
        counts = np.bincount(self.y_train, minlength=self.N_CLASSES)
        maj = int(np.argmax(counts))
        null_ece = expected_calibration_error(np.ones(len(y), dtype=np.float64), y == maj)
        return {
            "null_mean_nll": math.log(float(self.N_CLASSES)),
            "null_brier": float(1.0 - 1.0 / float(self.N_CLASSES)),
            "null_ece": null_ece,
        }

    def predictive_summary(self, u_draws: np.ndarray, *, wall_seconds: float | None = None) -> dict[str, float]:
        arr = np.asarray(u_draws, dtype=np.float64).reshape(-1, self.dim)
        if len(arr) == 0:
            empty = {"elpd": -math.inf, "mean_nll": math.inf, "brier": 1.0, "accuracy": 0.0, "accuracy_pct": 0.0, "ece": 1.0}
            return _attach_predictive_efficiency(empty, self.null_predictive_baselines(), wall_seconds)
        logits = self.forward_logits_batch(arr, self.x_test)  # (M, 300, 10)
        lse = logsumexp(logits, axis=-1)  # (M, 300)
        y = self.y_test  # (300,)
        idx = np.arange(len(y))
        log_p_y = logits[:, idx, y] - lse  # (M, 300)
        lppd = logsumexp(log_p_y, axis=0) - math.log(len(arr))
        elpd = float(np.sum(lppd))

        probs = np.exp(logits - lse[:, :, None])  # (M, 300, 10)
        mean_probs = np.mean(probs, axis=0)  # (300, 10)
        onehot = np.zeros_like(mean_probs)
        onehot[idx, y] = 1.0
        brier = float(np.mean(np.sum((mean_probs - onehot) ** 2, axis=1)))

        best_c = np.argmax(mean_probs, axis=1)
        best_p = mean_probs[idx, best_c]
        correct = best_c == y
        acc = float(np.mean(correct))
        ece = expected_calibration_error(best_p, correct)
        out = {
            "elpd": elpd,
            "mean_nll": float(-elpd / len(y)),
            "brier": brier,
            "accuracy": acc,
            "accuracy_pct": 100.0 * acc,
            "ece": ece,
        }
        return _attach_predictive_efficiency(out, self.null_predictive_baselines(), wall_seconds)


# ---------------------------------------------------------------------------
# Target factory, predictive mapping & Grade-B split-half reference helpers
# ---------------------------------------------------------------------------

_TARGET_CLASSES: dict[str, type] = {
    "friends_few_group_j4": FewGroupMultilevel,
    "friends_ordinal_j5_k4": MultilevelOrdinal,
    "friends_hmetad_sdt": HmetadCrossedSdt,
    "friends_gp_lengthscale_funnel": GpLengthscaleFunnel,
    "friends_bnn_xor_moons": Bnn2LayerMoons,
    "friends_breast_cancer_bnn": BreastCancerBnn,
    "friends_digits_bnn": DigitsBnn,
}
_TARGET_CACHE: dict[str, Any] = {}


def get_friends_target(case_id: str) -> Any:
    """Return the cached canonical Friends target instance for `case_id`."""
    if case_id not in _TARGET_CLASSES:
        from .bnn_suite import get_bnn_target, is_bnn_suite_case
        from .friends_v06 import get_friends_v06_target, is_friends_v06_case

        if is_friends_v06_case(case_id):
            return get_friends_v06_target(case_id)
        if is_bnn_suite_case(case_id):
            return get_bnn_target(case_id)
        raise ValueError(f"unknown Friends case {case_id!r}; expected one of {FRIENDS_CASE_IDS}")
    if case_id not in _TARGET_CACHE:
        _TARGET_CACHE[case_id] = _TARGET_CLASSES[case_id]()
    return _TARGET_CACHE[case_id]


def is_friends_case(case_id: str) -> bool:
    return case_id in _TARGET_CLASSES


def is_friends_bnn(case_id: str) -> bool:
    """Whether draws are scored by what the network predicts, not by its weights."""
    from .bnn_suite import is_bnn_suite_case

    return case_id in FRIENDS_BNN_CASE_IDS or is_bnn_suite_case(case_id)


def has_reference_pool(case_id: str) -> bool:
    """Whether the referee compares with a stored pool of reference draws, not with exact ones."""
    from .bnn_suite import is_bnn_suite_case
    from .friends_v06 import is_friends_v06_case

    return case_id in FRIENDS_GRADE_B_CASE_IDS or is_friends_v06_case(case_id) or is_bnn_suite_case(case_id)


def _attach_predictive_efficiency(
    summary: dict[str, float],
    baselines: dict[str, float],
    wall_seconds: float | None,
) -> dict[str, float]:
    """Attach per-second NLL/ECE gain and time-weighted cost metrics when `wall_seconds > 0`."""
    if wall_seconds is None:
        return summary
    ws = float(wall_seconds)
    if not (math.isfinite(ws) and ws > 0.0):
        return summary
    summary["nll_gain_per_s"] = float((baselines["null_mean_nll"] - summary["mean_nll"]) / ws)
    summary["ece_gain_per_s"] = float((baselines["null_ece"] - summary["ece"]) / ws)
    summary["nll_x_wall_s"] = float(summary["mean_nll"] * ws)
    summary["ece_x_wall_s"] = float(summary["ece"] * ws)
    return summary


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _collapse_diag_clean(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        present = [bool(x) for x in val if x is not None]
        return all(present) if present else None
    return None


def functional_bnn_score_summary(cell: Mapping[str, Any], *, case_id: str) -> dict[str, Any]:
    """Extract Option-C functional BNN metrics from a collected cell or single scored row."""
    if not is_friends_bnn(case_id):
        raise ValueError(f"expected a Friends BNN case_id, got {case_id!r}")
    bias = cell.get("bias_ess")
    func_bess = _finite_float(bias.get("bias_ess")) if isinstance(bias, Mapping) else _finite_float(cell.get("functional_bias_ess"))
    wall_s = _finite_float(cell.get("median_wall_s"))
    if wall_s is None:
        wall_s = _finite_float(cell.get("wall_s"))
    if wall_s is None:
        wall_s = _finite_float(cell.get("wall_seconds"))
    func_bess_per_s = float(func_bess / wall_s) if (func_bess is not None and wall_s is not None and wall_s > 0.0) else None

    func_rhat = _finite_float(cell.get("median_functional_max_rhat"))
    if func_rhat is None:
        func_rhat = _finite_float(cell.get("functional_max_rhat"))
    weight_rhat = _finite_float(cell.get("median_weight_max_rhat"))
    if weight_rhat is None:
        weight_rhat = _finite_float(cell.get("weight_max_rhat"))

    func_clean = _collapse_diag_clean(cell.get("seed_functional_diag_clean"))
    if func_clean is None:
        func_clean = _collapse_diag_clean(cell.get("functional_diag_clean"))
    weight_clean = _collapse_diag_clean(cell.get("seed_weight_diag_clean"))
    if weight_clean is None:
        weight_clean = _collapse_diag_clean(cell.get("weight_diag_clean"))

    ps: Mapping[str, Any] = {}
    if isinstance(cell.get("predictive_summary"), Mapping):
        ps = cell["predictive_summary"]
    elif isinstance(cell.get("diagnostics"), Mapping) and isinstance(cell["diagnostics"].get("predictive_summary"), Mapping):
        ps = cell["diagnostics"]["predictive_summary"]

    mean_nll = _finite_float(ps.get("mean_nll"))
    ece = _finite_float(ps.get("ece"))
    nll_gain_per_s = _finite_float(ps.get("nll_gain_per_s"))
    ece_gain_per_s = _finite_float(ps.get("ece_gain_per_s"))
    if (nll_gain_per_s is None or ece_gain_per_s is None) and wall_s is not None and wall_s > 0.0:
        base = get_friends_target(case_id).null_predictive_baselines()
        if nll_gain_per_s is None and mean_nll is not None:
            nll_gain_per_s = float((base["null_mean_nll"] - mean_nll) / wall_s)
        if ece_gain_per_s is None and ece is not None:
            ece_gain_per_s = float((base["null_ece"] - ece) / wall_s)

    return {
        "functional_bias_ess": func_bess,
        "functional_bias_ess_per_s": func_bess_per_s,
        "functional_max_rhat": func_rhat,
        "functional_diag_clean": func_clean,
        "weight_max_rhat": weight_rhat,
        "weight_diag_clean": weight_clean,
        "mean_nll": mean_nll,
        "ece": ece,
        "nll_gain_per_s": nll_gain_per_s,
        "ece_gain_per_s": ece_gain_per_s,
        "wall_s": wall_s,
    }


def friends_ref_space_draws(case_id: str, u_draws: np.ndarray, target: Any | None = None) -> np.ndarray:
    """Map draws into the RefereeV2 scoring space (`forward_predictive` for BNNs, identity otherwise)."""
    t = get_friends_target(case_id) if target is None else target
    arr = np.asarray(u_draws, dtype=np.float64)
    if is_friends_bnn(case_id):
        return t.forward_predictive(arr)
    return arr


def dataset_fingerprint(case_id: str) -> str:
    """Deterministic SHA-256[:16] fingerprint of the canonical dataset for `case_id`."""
    import json

    t = get_friends_target(case_id)
    payload = json.dumps(t.export_data(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def verify_split_half_agreement(
    pool_a: np.ndarray,
    pool_b: np.ndarray,
    *,
    alpha: float = 0.01,
    chains: np.ndarray | None = None,
) -> dict[str, Any]:
    """Benjamini-Hochberg split-half check on coordinate means & log-SDs between independent halves."""
    from scipy.special import erfc

    a = np.asarray(pool_a, dtype=np.float64)
    b = np.asarray(pool_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"pool_a {a.shape} and pool_b {b.shape} must be 2D with equal D")
    na, nb = len(a), len(b)
    if chains is not None:
        ch = np.asarray(chains, dtype=np.float64)
        if ch.ndim != 3 or ch.shape[2] != a.shape[1] or ch.shape[0] < 2:
            raise ValueError(f"chains {ch.shape} must be 3D (C>=2, N, {a.shape[1]})")
        half = ch.shape[0] // 2
        ch_a, ch_b = ch[:half], ch[half:]
        n_c = ch_a.shape[1]
        bs = 128 if n_c >= 512 else max(8, n_c // 4)
        nb_a = n_c // bs
        nb_b = ch_b.shape[1] // bs
        if nb_a >= 1 and nb_b >= 1 and ch_a.shape[0] * nb_a >= 2 and ch_b.shape[0] * nb_b >= 2:
            ba = ch_a[:, : nb_a * bs, :].reshape(-1, bs, ch.shape[2])
            bb = ch_b[:, : nb_b * bs, :].reshape(-1, bs, ch.shape[2])
            se_mean_a = ba.mean(axis=1).std(axis=0, ddof=1) / math.sqrt(len(ba))
            se_mean_b = bb.mean(axis=1).std(axis=0, ddof=1) / math.sqrt(len(bb))
            se_mean = np.sqrt(se_mean_a**2 + se_mean_b**2)

            va = np.maximum(np.var(a, axis=0, ddof=1), 1e-30)
            vb = np.maximum(np.var(b, axis=0, ddof=1), 1e-30)
            if_a = ((ba - a.mean(axis=0)) ** 2).mean(axis=1) / (2.0 * va)
            if_b = ((bb - b.mean(axis=0)) ** 2).mean(axis=1) / (2.0 * vb)
            se_lsd_a = if_a.std(axis=0, ddof=1) / math.sqrt(len(ba))
            se_lsd_b = if_b.std(axis=0, ddof=1) / math.sqrt(len(bb))
            se_lsd = np.sqrt(se_lsd_a**2 + se_lsd_b**2)
        else:
            chains = None
    if chains is None:
        va = np.maximum(np.var(a, axis=0, ddof=1), 0.0)
        vb = np.maximum(np.var(b, axis=0, ddof=1), 0.0)
        se_mean = np.sqrt(va / na + vb / nb)
        if_a = ((a - a.mean(axis=0)) ** 2) / (2.0 * np.maximum(va, 1e-30))
        if_b = ((b - b.mean(axis=0)) ** 2) / (2.0 * np.maximum(vb, 1e-30))
        se_lsd = np.sqrt(np.var(if_a, axis=0, ddof=1) / na + np.var(if_b, axis=0, ddof=1) / nb)

    z_mean = np.where(se_mean > 1e-15, np.abs(a.mean(axis=0) - b.mean(axis=0)) / np.where(se_mean > 1e-15, se_mean, 1.0), 0.0)
    sd_a = np.std(a, axis=0, ddof=1)
    sd_b = np.std(b, axis=0, ddof=1)
    valid_sd = (sd_a > 1e-15) & (sd_b > 1e-15) & (se_lsd > 1e-15)
    z_lsd = np.where(valid_sd, np.abs(np.log(np.where(valid_sd, sd_a, 1.0) / np.where(valid_sd, sd_b, 1.0))) / np.where(valid_sd, se_lsd, 1.0), 0.0)
    z = np.concatenate([z_mean, z_lsd])
    pvals = erfc(z / math.sqrt(2.0))
    order = np.argsort(pvals)
    m = len(pvals)
    thresholds = alpha * (np.arange(1, m + 1) / float(m))
    rejected = pvals[order] <= thresholds
    n_disputed = int(np.max(np.nonzero(rejected)[0]) + 1) if np.any(rejected) else 0
    return {
        "n_dims": a.shape[1],
        "max_z": float(np.max(z)) if m else 0.0,
        "max_mean_z": float(np.max(z_mean)) if len(z_mean) else 0.0,
        "max_log_sd_z": float(np.max(z_lsd)) if len(z_lsd) else 0.0,
        "n_disputed": n_disputed,
        "agreed": n_disputed == 0,
    }


def load_friends_reference_pool(
    case_id: str,
    ref_dir: Path | str | None = None,
) -> dict[str, np.ndarray] | None:
    """Load verified split-half `(pool_a, pool_b, chains)` from `models/reference/friends/<case_id>.npz`."""
    from scipy.special import expit

    root = FRIENDS_REF_DIR if ref_dir is None else Path(ref_dir)
    path = root / f"{case_id}.npz"
    if not path.is_file():
        return None
    with np.load(path) as npz:
        if "chains_logit" in npz:
            chains = np.asarray(expit(np.asarray(npz["chains_logit"], dtype=np.float64)), dtype=np.float64)
        else:
            chains = np.asarray(npz["chains"], dtype=np.float64)
        if "pool_a" in npz and "pool_b" in npz:
            pool_a = np.asarray(npz["pool_a"], dtype=np.float64)
            pool_b = np.asarray(npz["pool_b"], dtype=np.float64)
        else:
            half = max(1, chains.shape[0] // 2)
            pool_a = chains[:half].reshape(-1, chains.shape[-1])
            pool_b = chains[half:].reshape(-1, chains.shape[-1])
        summary: dict[str, Any] | None = None
        if "ref_mean" in npz and "mean_mcse" in npz:
            summary = {
                "mean": np.asarray(npz["ref_mean"], dtype=np.float64),
                "sd": np.asarray(npz["ref_sd"], dtype=np.float64),
                "q05": np.asarray(npz["ref_q05"], dtype=np.float64),
                "q95": np.asarray(npz["ref_q95"], dtype=np.float64),
                "ref_corr": np.asarray(npz["ref_corr"], dtype=np.float64),
                "mean_mcse": np.asarray(npz["mean_mcse"], dtype=np.float64),
                "spread_mcse": np.asarray(npz["spread_mcse"], dtype=np.float64),
                "tail_mcse": np.asarray(npz["tail_mcse"], dtype=np.float64),
                "corr_mcse": float(npz["corr_mcse"]),
            }
    out: dict[str, Any] = {"pool_a": pool_a, "pool_b": pool_b, "chains": chains}
    with np.load(path) as npz:
        if "calib_mean" in npz and "calib_cov" in npz:
            out["calib_mean"] = np.asarray(npz["calib_mean"], dtype=np.float64)
            out["calib_cov"] = np.asarray(npz["calib_cov"], dtype=np.float64)
        if all(k in npz for k in ("asinh_medians", "asinh_scales", "asinh_center", "asinh_cov")):
            stats: dict[str, np.ndarray] = {
                "medians": np.asarray(npz["asinh_medians"], dtype=np.float64),
                "scales": np.asarray(npz["asinh_scales"], dtype=np.float64),
                "center": np.asarray(npz["asinh_center"], dtype=np.float64),
                "cov": np.asarray(npz["asinh_cov"], dtype=np.float64),
            }
            if "asinh_is_constant" in npz:
                stats["is_constant"] = np.asarray(npz["asinh_is_constant"], dtype=bool)
            if "asinh_radial_thr" in npz:
                stats["radial_thr"] = np.asarray(npz["asinh_radial_thr"], dtype=np.float64)
            out["asinh_stats"] = stats
        if any(k in npz for k in ("lin_corr", "lin_cov", "lin_whitener")):
            lin_stats: dict[str, np.ndarray] = {}
            if "lin_scale" in npz:
                lin_stats["scale"] = np.asarray(npz["lin_scale"], dtype=np.float64)
            elif "asinh_scales" in npz:
                lin_stats["scale"] = np.asarray(npz["asinh_scales"], dtype=np.float64)
            if "lin_corr" in npz:
                lin_stats["corr"] = np.asarray(npz["lin_corr"], dtype=np.float64)
            if "lin_cov" in npz:
                lin_stats["cov"] = np.asarray(npz["lin_cov"], dtype=np.float64)
            if "lin_whitener" in npz:
                lin_stats["whitener"] = np.asarray(npz["lin_whitener"], dtype=np.float64)
            if "lin_radial_thr" in npz:
                lin_stats["radial_thr"] = np.asarray(npz["lin_radial_thr"], dtype=np.float64)
            out["lin_stats"] = lin_stats
    if summary is not None:
        out["summary"] = summary
    return out


def build_friends_reference_pool(
    case_id: str,
    out_path: Path | str | None = None,
    *,
    backend: str = "auto",
    n_chains: int = 8,
    num_warmup: int = 1000,
    num_samples: int = 500,
    thin: int = 1,
    seed: int = 2026,
    dtype: Any = np.float32,
) -> Path:
    """Build and freeze a compact (<150 KB) split-half reference pool `.npz` for a Friends case.

    For Grade-A cases (`sample_exact`), draws exact split halves directly.
    For Grade-B cases, runs multi-chain NUTS via NumPyro (`backend="numpyro"`) or BlackJAX
    (`backend="blackjax"`), or `backend="auto"` (tries NumPyro then BlackJAX), maps BNN draws
    into permutation/sign-invariant 40D predictive space, checks split-half agreement, and
    writes compressed `(pool_a, pool_b, chains)`.
    """
    t = get_friends_target(case_id)
    out = (FRIENDS_REF_DIR / f"{case_id}.npz") if out_path is None else Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    c_chains = max(2, int(n_chains) + (int(n_chains) % 2))  # even chain count for exact split halves

    if case_id in FRIENDS_GRADE_A_CASE_IDS and backend in ("auto", "exact"):
        rng = np.random.default_rng(seed)
        draws = t.sample_exact(rng, c_chains * int(num_samples)).reshape(c_chains, int(num_samples), t.dim)
    else:
        from .baselines import _jax_lane
        from .friends_stan import friends_bundle_data

        data = friends_bundle_data(case_id, np.eye(t.dim), np.zeros(t.dim), 0.0, target=t)
        chosen = backend
        if chosen == "auto":
            if _jax_lane.is_available("numpyro"):
                chosen = "numpyro"
            elif _jax_lane.is_available("blackjax"):
                chosen = "blackjax"
            else:
                raise RuntimeError(
                    f"building Grade-B reference pool for {case_id!r} requires `numpyro` or `blackjax` (JAX)"
                )
        jax = _jax_lane.import_optional("jax")
        jnp = _jax_lane.import_optional("jax.numpy")
        jax.config.update("jax_enable_x64", True)
        logp = _jax_lane.jax_bundle_logp(case_id, data, jnp=jnp)

        if chosen == "numpyro":
            numpyro = _jax_lane.import_optional("numpyro")
            import numpyro.distributions as dist
            from numpyro.infer import MCMC, NUTS

            def _model() -> None:
                z = numpyro.sample("z", dist.ImproperUniform(dist.constraints.real, (), event_shape=(t.dim,)))
                numpyro.factor("logp", logp(z))

            kernel = NUTS(_model)
            mcmc = MCMC(
                kernel,
                num_warmup=int(num_warmup),
                num_samples=int(num_samples) * int(thin),
                num_chains=c_chains,
                chain_method="vectorized",
                progress_bar=False,
            )
            mcmc.run(jax.random.PRNGKey(int(seed)))
            draws = np.asarray(mcmc.get_samples(group_by_chain=True)["z"], dtype=np.float64)[:, :: int(thin), :]
        elif chosen == "blackjax":
            blackjax = _jax_lane.import_optional("blackjax")
            keys = jax.random.split(jax.random.PRNGKey(int(seed)), c_chains)

            def _run_chain(key: Any) -> Any:
                k_init, k_warm, k_samp = jax.random.split(key, 3)
                init_pos = 0.1 * jax.random.normal(k_init, (t.dim,), dtype=jnp.float64)
                warmup = blackjax.window_adaptation(blackjax.nuts, logp)
                (state, params), _ = warmup.run(k_warm, init_pos, num_steps=int(num_warmup))
                kernel = blackjax.nuts(logp, **params).step

                def _step(st: Any, k: Any) -> tuple[Any, Any]:
                    st, _ = kernel(k, st)
                    return st, st.position

                _, samples = jax.lax.scan(_step, state, jax.random.split(k_samp, int(num_samples) * int(thin)))
                return samples[:: int(thin)]

            draws = np.asarray(jax.vmap(_run_chain)(keys), dtype=np.float64)
        else:
            raise ValueError(f"unknown backend {backend!r}; expected 'auto', 'exact', 'numpyro', or 'blackjax'")

    scored_chains = friends_ref_space_draws(case_id, draws, target=t)
    half = c_chains // 2
    pool_a = scored_chains[:half].reshape(-1, scored_chains.shape[-1])
    pool_b = scored_chains[half:].reshape(-1, scored_chains.shape[-1])
    check = verify_split_half_agreement(pool_a, pool_b, chains=scored_chains)
    if not check["agreed"]:
        raise RuntimeError(
            f"split-half agreement failed for {case_id!r}: max_z={check['max_z']:.2f}, "
            f"n_disputed={check['n_disputed']}"
        )
    if is_friends_bnn(case_id):
        from scipy.special import logit

        clipped = np.clip(scored_chains, 1e-15, 1.0 - 1e-15)
        np.savez_compressed(
            out,
            chains_logit=logit(clipped).astype(dtype),
            split_half_max_z=np.array(check["max_z"], dtype=np.float64),
            split_half_n_disputed=np.array(check["n_disputed"], dtype=np.int64),
        )
    else:
        np.savez_compressed(
            out,
            chains=scored_chains.astype(dtype),
            split_half_max_z=np.array(check["max_z"], dtype=np.float64),
            split_half_n_disputed=np.array(check["n_disputed"], dtype=np.int64),
        )
    return out


def build_friends_reference_pools(
    case_ids: Sequence[str] | None = None,
    out_dir: Path | str | None = None,
    **kwargs: Any,
) -> dict[str, Path]:
    """Build split-half reference pools for multiple Friends cases (default: all 5 Grade-B cases)."""
    ids = FRIENDS_GRADE_B_CASE_IDS if case_ids is None else tuple(case_ids)
    root = FRIENDS_REF_DIR if out_dir is None else Path(out_dir)
    return {cid: build_friends_reference_pool(cid, root / f"{cid}.npz", **kwargs) for cid in ids}


def load_or_bootstrap_friends_referee(
    case_id: str,
    n_draws: int,
    secret: Any,
    *,
    seed: int = 17,
    n_null: int = 200,
    ref_dir: Path | str | None = None,
    allow_bootstrap: bool = False,
    shared_reference: bool = True,
    bootstrap_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Build `RefereeV2` for a Friends target: exact for Grade-A, verified split-half pool for Grade-B."""
    from .referee_v2 import RefereeV2, block_bootstrap_sampler, build_exact_referee

    t = get_friends_target(case_id)
    if case_id in FRIENDS_GRADE_A_CASE_IDS:
        return build_exact_referee(case_id, t, int(n_draws), secret, seed=seed, n_null=n_null, shared_reference=shared_reference)

    pool = load_friends_reference_pool(case_id, ref_dir=ref_dir)
    if pool is None:
        if not allow_bootstrap:
            root = FRIENDS_REF_DIR if ref_dir is None else Path(ref_dir)
            raise FileNotFoundError(
                f"Friends Grade-B reference pool not found at {root / f'{case_id}.npz'}. "
                f"Generate it with `build_friends_reference_pool({case_id!r})`."
            )
        root = FRIENDS_REF_DIR if ref_dir is None else Path(ref_dir)
        build_friends_reference_pool(case_id, root / f"{case_id}.npz", **(bootstrap_kwargs or {}))
        pool = load_friends_reference_pool(case_id, ref_dir=ref_dir)
        assert pool is not None

    chains = pool["chains"]
    d = int(chains.shape[-1])
    calib_asinh_stats = pool.get("asinh_stats")
    calib_lin_stats = pool.get("lin_stats")
    has_full_calib_stats = (calib_asinh_stats is not None) and (calib_lin_stats is not None)
    ref_thresh: np.ndarray | None = None
    shrink_cov = False
    if shared_reference:
        half = max(1, len(chains) // 2)
        a_chains = chains[:half]
        ref_eval = pool["pool_b"]
        if has_full_calib_stats:
            ref_calib = pool["pool_a"]
            null_chains = a_chains if len(a_chains) >= 2 else chains
        elif len(a_chains) >= 4:
            a_mid = len(a_chains) // 2
            ref_calib = a_chains[:a_mid].reshape(-1, d)
            null_chains = a_chains[a_mid:]
            null_flat = null_chains.reshape(-1, d)
            if null_flat.shape[0] >= 16:
                ref_thresh = null_flat
            shrink_cov = (ref_calib.shape[0] < d + 2) or (ref_calib.shape[0] < 10 * d)
        else:
            ref_calib = pool["pool_a"]
            null_chains = chains
            ref_thresh = ref_eval
            shrink_cov = (ref_calib.shape[0] < d + 2) or (ref_calib.shape[0] < 10 * d)
    else:
        # Block mode reserves pool_b (chains[half:]) for disjoint risk pairs.
        # Keep ref_calib, ref_eval, and null_chains inside pool_a, and split chains
        # so null_chains is evaluated OUT-OF-SAMPLE relative to both ref_calib and ref_eval.
        half = max(1, len(chains) // 2)
        a_chains = chains[:half]
        if has_full_calib_stats:
            # Both asinh_cov and lin_corr were precomputed from the full pre-thinning pool_a,
            # eliminating Marchenko-Pastur and Hotelling leverage distortion in both whiteners.
            ref_calib = pool["pool_a"]
            if len(a_chains) >= 4:
                a_mid = len(a_chains) // 2
                cand_eval = a_chains[:a_mid].reshape(-1, d)
                cand_null = a_chains[a_mid:]
                if cand_eval.shape[0] >= 64 and cand_null.shape[0] >= 2:
                    ref_eval = cand_eval
                    null_chains = cand_null
                else:
                    ref_eval = pool["pool_a"]
                    null_chains = a_chains
            else:
                ref_eval = pool["pool_a"]
                null_chains = a_chains
        elif len(a_chains) >= 6:
            # Disjoint 3-way split (calib, eval, null) so neither whitener nor radial thresholds
            # have in-sample Hotelling leverage on ref_eval or null_chains.
            n_calib = max(2, len(a_chains) // 3)
            rest = a_chains[n_calib:]
            mid = len(rest) // 2
            c_part = a_chains[:n_calib].reshape(-1, d)
            e_part = rest[:mid].reshape(-1, d)
            n_part = rest[mid:]
            if e_part.shape[0] >= 64 and n_part.shape[0] >= 2:
                ref_calib = c_part
                ref_eval = e_part
                null_chains = n_part
                ref_thresh = n_part.reshape(-1, d)
            else:
                a_mid = len(a_chains) // 2
                ref_calib = a_chains[:a_mid].reshape(-1, d)
                ref_eval = ref_calib
                null_chains = a_chains[a_mid:]
            shrink_cov = (ref_calib.shape[0] < d + 2) or (ref_calib.shape[0] < 10 * d)
        elif len(a_chains) >= 4:
            a_mid = len(a_chains) // 2
            ref_calib = a_chains[:a_mid].reshape(-1, d)
            ref_eval = ref_calib
            null_chains = a_chains[a_mid:]
            shrink_cov = (ref_calib.shape[0] < d + 2) or (ref_calib.shape[0] < 10 * d)
        else:
            ref_calib = pool["pool_a"]
            ref_eval = pool["pool_a"]
            null_chains = a_chains
            shrink_cov = (ref_calib.shape[0] < d + 2) or (ref_calib.shape[0] < 10 * d)

    return RefereeV2.build(
        case_id=case_id,
        n_draws=int(n_draws),
        ref_calib=ref_calib,
        ref_eval=ref_eval,
        ref_thresh=ref_thresh,
        shared_reference=shared_reference,
        null_sampler=block_bootstrap_sampler(null_chains),
        secret=secret,
        n_null=n_null,
        null_seed=seed + 1,
        calib_asinh_stats=calib_asinh_stats,
        calib_lin_stats=calib_lin_stats,
        shrink_cov=shrink_cov,
    )


__all__ = [
    "FRIENDS_BNN_CASE_IDS",
    "FRIENDS_CASE_IDS",
    "FRIENDS_GRADE_A_CASE_IDS",
    "FRIENDS_GRADE_B_CASE_IDS",
    "FRIENDS_REF_DIR",
    "Bnn2LayerMoons",
    "BreastCancerBnn",
    "DigitsBnn",
    "FewGroupMultilevel",
    "GpLengthscaleFunnel",
    "HmetadCrossedSdt",
    "MultilevelOrdinal",
    "build_friends_reference_pool",
    "build_friends_reference_pools",
    "dataset_fingerprint",
    "expected_calibration_error",
    "friends_ref_space_draws",
    "functional_bnn_score_summary",
    "get_friends_target",
    "has_reference_pool",
    "is_friends_bnn",
    "is_friends_case",
    "load_friends_reference_pool",
    "load_or_bootstrap_friends_referee",
    "log_phi_diff_exact_scalar",
    "log_phi_exact_scalar",
    "verify_split_half_agreement",
]
