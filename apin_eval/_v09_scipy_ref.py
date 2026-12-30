"""Exact analytical NumPy/SciPy constrained `(logp, grad)` oracles for all 13 `v09_pymc_jax` models.

Zero optional dependencies (pure NumPy + SciPy FP64). Every model returns exact constrained-space
joint log-density (prior + likelihood, no unconstrained Jacobian) and exact analytical gradient,
matching JAX/NumPyro/PyMC autodiff to machine precision (`~1e-13`).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import digamma, gammaln, ive, log_ndtr, logsumexp

from .native_ppl_parity import ConstrainedLpGrad

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)
LOG_3_4 = math.log(0.75)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_3 = math.sqrt(3.0)
FLOAT64_TINY = float(np.finfo(np.float64).tiny)


# ---------------------------------------------------------------------------
# Primitive exact log-density + derivative helpers
# ---------------------------------------------------------------------------


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _normal_lp_grad(x: np.ndarray | float, mu: np.ndarray | float, sigma: np.ndarray | float) -> tuple[float, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    ma = np.asarray(mu, dtype=np.float64)
    sa = np.asarray(sigma, dtype=np.float64)
    z = (xa - ma) / sa
    lp = float(np.sum(-0.5 * z * z - np.log(sa) - HALF_LOG_2PI))
    gx = -(xa - ma) / (sa * sa)
    return lp, np.asarray(gx, dtype=np.float64)


def _half_normal_lp_grad(x: np.ndarray | float, sigma: np.ndarray | float) -> tuple[float, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    sa = np.asarray(sigma, dtype=np.float64)
    lp = float(np.sum(LOG_2 - 0.5 * (xa / sa) ** 2 - np.log(sa) - HALF_LOG_2PI))
    gx = -xa / (sa * sa)
    return lp, np.asarray(gx, dtype=np.float64)


def _lognormal_lp_grad(x: float, mu: float, sigma: float) -> tuple[float, float]:
    lx = math.log(x)
    z = (lx - mu) / sigma
    lp = -lx - math.log(sigma) - HALF_LOG_2PI - 0.5 * z * z
    gx = (-1.0 - (lx - mu) / (sigma * sigma)) / x
    return float(lp), float(gx)


def _gamma_lp_grad(x: np.ndarray | float, alpha: float, beta: float) -> tuple[float, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    lp = float(np.sum(alpha * math.log(beta) - math.lgamma(alpha) + (alpha - 1.0) * np.log(xa) - beta * xa))
    gx = (alpha - 1.0) / xa - beta
    return lp, np.asarray(gx, dtype=np.float64)


def _beta_lp_grad_x(x: np.ndarray | float, a: np.ndarray | float, b: np.ndarray | float) -> tuple[float, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    ba = np.asarray(b, dtype=np.float64)
    lp = float(np.sum(gammaln(aa + ba) - gammaln(aa) - gammaln(ba) + (aa - 1.0) * np.log(xa) + (ba - 1.0) * np.log1p(-xa)))
    gx = (aa - 1.0) / xa - (ba - 1.0) / (1.0 - xa)
    return lp, np.asarray(gx, dtype=np.float64)


def _laplace_lp_grad(x: np.ndarray, mu: float, scale: float) -> tuple[float, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    diff = xa - mu
    lp = float(np.sum(-math.log(2.0 * scale) - np.abs(diff) / scale))
    gx = -np.sign(diff) / scale
    return lp, gx


def _exponential_lp_grad(x: float, rate: float) -> tuple[float, float]:
    return float(math.log(rate) - rate * x), float(-rate)


def _pareto_lp_grad(x: float, scale: float, alpha: float) -> tuple[float, float]:
    lp = math.log(alpha) + alpha * math.log(scale) - (alpha + 1.0) * math.log(x)
    gx = -(alpha + 1.0) / x
    return float(lp), float(gx)


# ---------------------------------------------------------------------------
# 1. PyMC-Marketing MMM (D=15)
# ---------------------------------------------------------------------------


def make_mmm_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    y_s = np.asarray(data["y_s"], dtype=np.float64)
    x_sc = np.asarray(data["x_sc"], dtype=np.float64)  # (T, 2)
    C = np.asarray(data["C"], dtype=np.float64)  # (T, 3)
    F = np.asarray(data["F"], dtype=np.float64)  # (T, 4)
    prior_sigma = np.asarray(data["prior_sigma"], dtype=np.float64)  # (2,)
    T = int(data["T"])
    l_max = int(data["l_max"])
    # Precompute causal lagged channel matrices X_lag[c]: shape (T, l_max) where X_lag[c, t, l] = x_sc[t-l, c] (0 if t < l)
    X_lag = np.zeros((2, T, l_max), dtype=np.float64)
    for c in range(2):
        for lag in range(l_max):
            X_lag[c, lag:, lag] = x_sc[: T - lag, c]
    lags = np.arange(l_max, dtype=np.float64)

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        intercept = float(th[0])
        alpha = th[1:3]
        lam = th[3:5]
        beta = th[5:7]
        gamma_c = th[7:10]
        gamma_f = th[10:14]
        sigma = float(th[14])

        g = np.zeros(15, dtype=np.float64)
        lp = 0.0

        # Priors
        v, dv = _normal_lp_grad(intercept, 0.5, 0.2)
        lp += v
        g[0] += float(dv)

        v, dv = _beta_lp_grad_x(alpha, 1.0, 3.0)
        lp += v
        g[1:3] += dv

        v, dv = _gamma_lp_grad(lam, 3.0, 1.0)
        lp += v
        g[3:5] += dv

        v, dv = _half_normal_lp_grad(beta, prior_sigma)
        lp += v
        g[5:7] += dv

        v, dv = _normal_lp_grad(gamma_c, 0.0, 0.05)
        lp += v
        g[7:10] += dv

        v, dv = _laplace_lp_grad(gamma_f, 0.0, 0.2)
        lp += v
        g[10:14] += dv

        v, dv = _half_normal_lp_grad(sigma, 6.0)
        lp += v
        g[14] += float(dv)

        # Deterministic transforms: geometric adstock + logistic saturation
        a = np.empty((T, 2), dtype=np.float64)
        da_dalpha = np.empty((T, 2), dtype=np.float64)
        m = np.empty((T, 2), dtype=np.float64)
        th_half = np.empty((T, 2), dtype=np.float64)
        sech2_half = np.empty((T, 2), dtype=np.float64)
        for c in range(2):
            w = alpha[c] ** lags
            dw = np.zeros(l_max, dtype=np.float64)
            dw[1:] = lags[1:] * (alpha[c] ** (lags[1:] - 1.0))
            a[:, c] = X_lag[c] @ w
            da_dalpha[:, c] = X_lag[c] @ dw
            z = 0.5 * lam[c] * a[:, c]
            th_val = np.tanh(z)
            th_half[:, c] = th_val
            sech2_half[:, c] = 1.0 - th_val * th_val
            m[:, c] = beta[c] * th_val

        mu = intercept + m[:, 0] + m[:, 1] + C @ gamma_c + F @ gamma_f
        resid = y_s - mu
        inv_sig2 = 1.0 / (sigma * sigma)
        lp += float(-0.5 * np.dot(resid, resid) * inv_sig2 - T * (math.log(sigma) + HALF_LOG_2PI))

        # Likelihood gradients
        d_mu = resid * inv_sig2
        g[0] += float(np.sum(d_mu))
        g[7:10] += C.T @ d_mu
        g[10:14] += F.T @ d_mu
        g[14] += float(np.dot(resid, resid) / (sigma * sigma * sigma) - T / sigma)
        for c in range(2):
            g[5 + c] += float(np.dot(d_mu, th_half[:, c]))
            dm_d_la = 0.5 * beta[c] * sech2_half[:, c]
            g[3 + c] += float(np.dot(d_mu, dm_d_la * a[:, c]))
            g[1 + c] += float(np.dot(d_mu, dm_d_la * lam[c] * da_dalpha[:, c]))

        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 2. USA Daily Births HSGP (`GP-Births` Model 3, D=70)
# ---------------------------------------------------------------------------


def make_births_hsgp_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    y = np.asarray(data["y"], dtype=np.float64)
    dow = np.asarray(data["dow"], dtype=np.int64)
    N = int(data["N"])
    omega_trend = np.asarray(data["omega_trend"], dtype=np.float64)  # (20,)
    phi_trend = np.asarray(data["phi_trend"], dtype=np.float64)  # (N, 20)
    phi_cos = np.asarray(data["phi_cos"], dtype=np.float64)  # (N, 20)
    phi_sin = np.asarray(data["phi_sin"], dtype=np.float64)  # (N, 19)
    ls_trend_mu = float(data["ls_trend_mu"])
    ls_year_mu = float(data["ls_year_mu"])
    m_per = int(data["m_periodic"])
    J = np.arange(m_per, dtype=np.float64)
    c_per = np.where(J > 0, 2.0, 1.0)
    dow_masks = [dow == k for k in range(1, 7)]

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        amp_tr = float(th[0])
        ls_tr = float(th[1])
        b_tr = th[2:22]
        amp_yr = float(th[22])
        ls_yr = float(th[23])
        b_cos = th[24:44]
        b_sin = th[44:63]
        b_dow_nm = th[63:69]
        sigma = float(th[69])

        g = np.zeros(70, dtype=np.float64)
        lp = 0.0

        # Priors
        v, dv = _half_normal_lp_grad(amp_tr, 1.0)
        lp += v
        g[0] += float(dv)

        v, dv = _lognormal_lp_grad(ls_tr, ls_trend_mu, 1.0)
        lp += v
        g[1] += dv

        v, dv = _normal_lp_grad(b_tr, 0.0, 1.0)
        lp += v
        g[2:22] += dv

        v, dv = _half_normal_lp_grad(amp_yr, 1.0)
        lp += v
        g[22] += float(dv)

        v, dv = _lognormal_lp_grad(ls_yr, ls_year_mu, 1.0)
        lp += v
        g[23] += dv

        v, dv = _normal_lp_grad(b_cos, 0.0, 1.0)
        lp += v
        g[24:44] += dv

        v, dv = _normal_lp_grad(b_sin, 0.0, 1.0)
        lp += v
        g[44:63] += dv

        v, dv = _normal_lp_grad(b_dow_nm, 0.0, 1.0)
        lp += v
        g[63:69] += dv

        v, dv = _half_normal_lp_grad(sigma, 0.5)
        lp += v
        g[69] += float(dv)

        # Trend HSGP: variance = amp_tr, psd = amp_tr * sqrt(2*pi) * ls_tr * exp(-0.5 * ls_tr^2 * omega^2)
        S_tr = SQRT_2PI * ls_tr * np.exp(-0.5 * (ls_tr * omega_trend) ** 2)
        psd_tr = amp_tr * S_tr
        s_tr = np.sqrt(psd_tr)
        f_tr = phi_trend @ (s_tr * b_tr)

        # Yearly Periodic HSGP (PyMC >= 6.5.0 exact convention):
        # a = 1 / (4 * ls_yr^2), q2 = c_j * ive(j, a), s_yr = amp_yr * sqrt(max(q2, float64.tiny))
        a = 1.0 / (4.0 * ls_yr * ls_yr)
        iv_j = ive(J, a)
        q2_raw = c_per * iv_j
        active = q2_raw > FLOAT64_TINY
        q2 = np.maximum(q2_raw, FLOAT64_TINY)
        sqrt_q2 = np.sqrt(q2)
        s_yr = amp_yr * sqrt_q2
        f_yr = phi_cos @ (s_yr * b_cos) + phi_sin @ (s_yr[1:] * b_sin)

        b_dow = np.concatenate([[0.0], b_dow_nm])
        mu = f_tr + f_yr + b_dow[dow]
        resid = y - mu
        inv_sig2 = 1.0 / (sigma * sigma)
        lp += float(-0.5 * np.dot(resid, resid) * inv_sig2 - N * (math.log(sigma) + HALF_LOG_2PI))

        d_mu = resid * inv_sig2
        g[69] += float(np.dot(resid, resid) / (sigma * sigma * sigma) - N / sigma)

        # Trend grads
        p_tr = phi_trend.T @ d_mu  # (20,)
        g[2:22] += p_tr * s_tr
        ds_tr_damp = 0.5 * s_tr / amp_tr
        ds_tr_dls = 0.5 * s_tr * (1.0 / ls_tr - ls_tr * (omega_trend ** 2))
        g[0] += float(np.dot(p_tr * b_tr, ds_tr_damp))
        g[1] += float(np.dot(p_tr * b_tr, ds_tr_dls))

        # Periodic grads
        p_cos = phi_cos.T @ d_mu  # (20,)
        p_sin = phi_sin.T @ d_mu  # (19,)
        g[24:44] += p_cos * s_yr
        g[44:63] += p_sin * s_yr[1:]
        d_s_yr = p_cos * b_cos
        d_s_yr[1:] += p_sin * b_sin
        g[22] += float(np.dot(d_s_yr, sqrt_q2))

        # d(ive(j, a))/da: exact recurrence for moderate a; exact zero-cancellation Hankel derivative for a > 2000
        if a <= 2000.0:
            dive_da = 0.5 * (ive(np.abs(J - 1.0), a) + ive(J + 1.0, a)) - iv_j
        else:
            mu = 4.0 * J * J
            inv_8a = 1.0 / (8.0 * a)
            term = np.ones_like(J)
            d_acc = -0.5 * term / a
            for m in range(1, 9):
                odd = float(2 * m - 1)
                term = -term * (mu - odd * odd) * (inv_8a / float(m))
                d_acc = d_acc - (float(m) + 0.5) * term / a
            dive_da = d_acc / math.sqrt(2.0 * math.pi * a)
        dq2_da = np.where(active, c_per * dive_da, 0.0)
        da_dls = -0.5 / (ls_yr * ls_yr * ls_yr)
        ds_yr_dls = amp_yr * (0.5 / sqrt_q2) * dq2_da * da_dls
        g[23] += float(np.dot(d_s_yr, ds_yr_dls))

        # Day-of-week grads
        for k in range(6):
            g[63 + k] += float(np.sum(d_mu[dow_masks[k]]))

        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 3. Six Nations Rugby Hierarchical Poisson (D=16)
# ---------------------------------------------------------------------------


def make_six_nations_rugby_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    T = int(data["T"])
    home_idx = np.asarray(data["home_idx"], dtype=np.int64)
    away_idx = np.asarray(data["away_idx"], dtype=np.int64)
    home_score = np.asarray(data["home_score"], dtype=np.float64)
    away_score = np.asarray(data["away_score"], dtype=np.float64)
    const_pois = float(-np.sum(gammaln(home_score + 1.0)) - np.sum(gammaln(away_score + 1.0)))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        home = float(th[0])
        sd_att = float(th[1])
        sd_def = float(th[2])
        intercept = float(th[3])
        atts_star = th[4 : 4 + T]
        defs_star = th[4 + T : 4 + 2 * T]

        g = np.zeros(4 + 2 * T, dtype=np.float64)
        lp = 0.0

        v, dv = _normal_lp_grad(home, 0.0, 1.0)
        lp += v
        g[0] += float(dv)

        v, dv = _half_normal_lp_grad(sd_att, 2.0)
        lp += v
        g[1] += float(dv)

        v, dv = _half_normal_lp_grad(sd_def, 2.0)
        lp += v
        g[2] += float(dv)

        v, dv = _normal_lp_grad(intercept, 3.0, 1.0)
        lp += v
        g[3] += float(dv)

        # Centered hierarchical priors
        lp += float(-0.5 * np.sum(atts_star ** 2) / (sd_att ** 2) - T * (math.log(sd_att) + HALF_LOG_2PI))
        g[4 : 4 + T] += -atts_star / (sd_att ** 2)
        g[1] += float(np.sum(atts_star ** 2) / (sd_att ** 3) - T / sd_att)

        lp += float(-0.5 * np.sum(defs_star ** 2) / (sd_def ** 2) - T * (math.log(sd_def) + HALF_LOG_2PI))
        g[4 + T : 4 + 2 * T] += -defs_star / (sd_def ** 2)
        g[2] += float(np.sum(defs_star ** 2) / (sd_def ** 3) - T / sd_def)

        atts = atts_star - float(np.mean(atts_star))
        defs = defs_star - float(np.mean(defs_star))
        eta_h = intercept + home + atts[home_idx] + defs[away_idx]
        eta_a = intercept + atts[away_idx] + defs[home_idx]
        rate_h = np.exp(eta_h)
        rate_a = np.exp(eta_a)
        lp += float(np.sum(home_score * eta_h - rate_h) + np.sum(away_score * eta_a - rate_a)) + const_pois

        d_eh = home_score - rate_h
        d_ea = away_score - rate_a
        g[0] += float(np.sum(d_eh))
        g[3] += float(np.sum(d_eh) + np.sum(d_ea))

        d_atts = np.zeros(T, dtype=np.float64)
        d_defs = np.zeros(T, dtype=np.float64)
        np.add.at(d_atts, home_idx, d_eh)
        np.add.at(d_atts, away_idx, d_ea)
        np.add.at(d_defs, away_idx, d_eh)
        np.add.at(d_defs, home_idx, d_ea)

        # Jacobian of centering x -> x - mean(x) is I - (1/T) 1 1^T
        g[4 : 4 + T] += d_atts - float(np.mean(d_atts))
        g[4 + T : 4 + 2 * T] += d_defs - float(np.mean(d_defs))
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 4. Coal Mining Disasters Changepoint (Marginalized, D=2)
# ---------------------------------------------------------------------------


def make_coal_mining_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    T = int(data["T"])
    n_early = np.asarray(data["n_early"], dtype=np.float64)
    n_late = np.asarray(data["n_late"], dtype=np.float64)
    sum_y_early = np.asarray(data["sum_y_early"], dtype=np.float64)
    sum_y_late = np.asarray(data["sum_y_late"], dtype=np.float64)
    obs_counts = np.asarray(data["obs_counts"], dtype=np.float64)
    const_pois = float(-np.sum(gammaln(obs_counts + 1.0)))
    log_prior_s = -math.log(float(T))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        r_e = float(th[0])
        r_l = float(th[1])
        lp_e, g_e = _exponential_lp_grad(r_e, 1.0)
        lp_l, g_l = _exponential_lp_grad(r_l, 1.0)

        log_r_e = math.log(r_e)
        log_r_l = math.log(r_l)
        ll_s = log_prior_s + sum_y_early * log_r_e - n_early * r_e + sum_y_late * log_r_l - n_late * r_l + const_pois
        ll = float(logsumexp(ll_s))
        w = np.exp(ll_s - ll)

        dll_dre = float(np.dot(w, sum_y_early / r_e - n_early))
        dll_drl = float(np.dot(w, sum_y_late / r_l - n_late))
        return float(lp_e + lp_l + ll), np.array([g_e + dll_dre, g_l + dll_drl], dtype=np.float64)

    return _eval


# ---------------------------------------------------------------------------
# 5. German Credit Sparse Logistic (`inference_gym`, D=51)
# ---------------------------------------------------------------------------


def make_german_credit_sparse_logistic_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    X = np.asarray(data["X"], dtype=np.float64)  # (N, 25)
    y = np.asarray(data["y"], dtype=np.float64)  # (N,)
    P = int(X.shape[1])

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        g_scale = float(th[0])
        loc_scales = th[1 : 1 + P]
        u_w = th[1 + P : 1 + 2 * P]

        g = np.zeros(1 + 2 * P, dtype=np.float64)
        lp = 0.0

        v, dv = _gamma_lp_grad(g_scale, 0.5, 0.5)
        lp += v
        g[0] += float(dv)

        v, dv = _gamma_lp_grad(loc_scales, 0.5, 0.5)
        lp += v
        g[1 : 1 + P] += dv

        v, dv = _normal_lp_grad(u_w, 0.0, 1.0)
        lp += v
        g[1 + P : 1 + 2 * P] += dv

        w = u_w * loc_scales * g_scale
        eta = X @ w
        lp += float(np.sum(y * eta - _softplus(eta)))

        d_w = X.T @ (y - _sigmoid(eta))
        g[0] += float(np.dot(d_w, u_w * loc_scales))
        g[1 : 1 + P] += d_w * u_w * g_scale
        g[1 + P : 1 + 2 * P] += d_w * loc_scales * g_scale
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 6. Efron–Morris Baseball (`partially_pooled`, D=20)
# ---------------------------------------------------------------------------


def make_efron_morris_baseball_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    at_bats = np.asarray(data["at_bats"], dtype=np.float64)
    hits = np.asarray(data["hits"], dtype=np.float64)
    N = int(data["N"])
    const_bin = float(np.sum(gammaln(at_bats + 1.0) - gammaln(hits + 1.0) - gammaln(at_bats - hits + 1.0)))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        m = float(th[0])
        kappa = float(th[1])
        phi = th[2 : 2 + N]

        g = np.zeros(2 + N, dtype=np.float64)
        lp = 0.0

        # m ~ Uniform(0, 1): lp=0, g=0
        v_k, g_k = _pareto_lp_grad(kappa, 1.0, 1.5)
        lp += v_k
        g[1] += g_k

        a = m * kappa
        b = (1.0 - m) * kappa
        log_phi = np.log(phi)
        log_1m_phi = np.log1p(-phi)
        lp += float(N * (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)) + (a - 1.0) * np.sum(log_phi) + (b - 1.0) * np.sum(log_1m_phi))

        psi_ab = float(digamma(a + b))
        psi_a = float(digamma(a))
        psi_b = float(digamma(b))
        d_a = N * (psi_ab - psi_a) + float(np.sum(log_phi))
        d_b = N * (psi_ab - psi_b) + float(np.sum(log_1m_phi))
        g[0] += kappa * (d_a - d_b)
        g[1] += m * d_a + (1.0 - m) * d_b
        g[2 : 2 + N] += (a - 1.0) / phi - (b - 1.0) / (1.0 - phi)

        # Binomial likelihood
        lp += float(np.sum(hits * log_phi + (at_bats - hits) * log_1m_phi)) + const_bin
        g[2 : 2 + N] += hits / phi - (at_bats - hits) / (1.0 - phi)
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 7. UC Berkeley Admissions GLMM (`LKJCholesky`, D=17)
# ---------------------------------------------------------------------------


def make_ucb_admit_glmm_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    dept = np.asarray(data["dept"], dtype=np.int64)
    male = np.asarray(data["male"], dtype=np.float64)
    apps = np.asarray(data["applications"], dtype=np.float64)
    admit = np.asarray(data["admit"], dtype=np.float64)
    n_dept = int(data["n_dept"])
    const_bin = float(np.sum(gammaln(apps + 1.0) - gammaln(admit + 1.0) - gammaln(apps - admit + 1.0)))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        v_mu = th[0:2]
        sigma = th[2:4]
        rho = float(th[4])
        z = th[5:17].reshape(n_dept, 2)

        g = np.zeros(17, dtype=np.float64)
        lp = 0.0

        v, dv = _normal_lp_grad(v_mu[0], 0.0, 4.0)
        lp += v
        g[0] += float(dv)

        v, dv = _normal_lp_grad(v_mu[1], 0.0, 1.0)
        lp += v
        g[1] += float(dv)

        v, dv = _half_normal_lp_grad(sigma, 1.0)
        lp += v
        g[2:4] += dv

        # LKJCholesky(dim=2, eta=2.0): p(rho) = (3/4)*(1 - rho^2)
        one_m_r2 = 1.0 - rho * rho
        lp += LOG_3_4 + math.log(one_m_r2)
        g[4] += -2.0 * rho / one_m_r2

        v, dv = _normal_lp_grad(z, 0.0, 1.0)
        lp += v
        g[5:17] += dv.reshape(-1)

        L11 = math.sqrt(one_m_r2)
        # scale_tril = [[s0, 0], [s1*rho, s1*L11]]
        # v[:, 0] = s0 * z[:, 0]
        # v[:, 1] = s1 * (rho * z[:, 0] + L11 * z[:, 1])
        v0 = sigma[0] * z[:, 0]
        v1 = sigma[1] * (rho * z[:, 0] + L11 * z[:, 1])
        logits = v_mu[0] + v0[dept] + (v_mu[1] + v1[dept]) * male
        lp += float(np.sum(admit * logits - apps * _softplus(logits))) + const_bin

        d_logit = admit - apps * _sigmoid(logits)
        g[0] += float(np.sum(d_logit))
        g[1] += float(np.dot(d_logit, male))

        d_v0 = np.zeros(n_dept, dtype=np.float64)
        d_v1 = np.zeros(n_dept, dtype=np.float64)
        np.add.at(d_v0, dept, d_logit)
        np.add.at(d_v1, dept, d_logit * male)

        g[2] += float(np.dot(d_v0, z[:, 0]))
        g[3] += float(np.dot(d_v1, rho * z[:, 0] + L11 * z[:, 1]))
        g[4] += float(sigma[1] * np.dot(d_v1, z[:, 0] - (rho / L11) * z[:, 1]))

        dz = np.empty_like(z)
        dz[:, 0] = d_v0 * sigma[0] + d_v1 * sigma[1] * rho
        dz[:, 1] = d_v1 * sigma[1] * L11
        g[5:17] += dz.reshape(-1)
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 8. NumPyro `semi_supervised_hmm` (D=33 unconstrained / 39 constrained ambient)
# ---------------------------------------------------------------------------


def make_semi_supervised_hmm_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    K = int(data["K"])
    V = int(data["V"])
    sup_cats = np.asarray(data["sup_cats"], dtype=np.int64)
    sup_words = np.asarray(data["sup_words"], dtype=np.int64)
    unsup_words = np.asarray(data["unsup_words"], dtype=np.int64)
    trans_alpha = np.asarray(data["trans_alpha"], dtype=np.float64)
    emit_alpha = np.asarray(data["emit_alpha"], dtype=np.float64)
    N_unsup = int(unsup_words.shape[0])

    # Precompute supervised transition & emission counts
    trans_counts = np.zeros((K, K), dtype=np.float64)
    np.add.at(trans_counts, (sup_cats[:-1], sup_cats[1:]), 1.0)
    emit_counts = np.zeros((K, V), dtype=np.float64)
    np.add.at(emit_counts, (sup_cats, sup_words), 1.0)

    dir_trans_const = float(K * (gammaln(np.sum(trans_alpha)) - np.sum(gammaln(trans_alpha))))
    dir_emit_const = float(K * (gammaln(np.sum(emit_alpha)) - np.sum(gammaln(emit_alpha))))
    log_pi0 = -math.log(float(K))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        T_mat = th[: K * K].reshape(K, K)
        E_mat = th[K * K : K * K + K * V].reshape(K, V)
        logT = np.log(T_mat)
        logE = np.log(E_mat)

        # Priors + supervised likelihood
        lp = (
            dir_trans_const
            + dir_emit_const
            + float(np.sum((trans_alpha[None, :] - 1.0) * logT))
            + float(np.sum((emit_alpha[None, :] - 1.0) * logE))
            + float(np.sum(trans_counts * logT))
            + float(np.sum(emit_counts * logE))
        )
        gT = ((trans_alpha[None, :] - 1.0) + trans_counts) / T_mat
        gE = ((emit_alpha[None, :] - 1.0) + emit_counts) / E_mat

        # Forward pass for unsupervised sequence
        alpha = np.empty((N_unsup, K), dtype=np.float64)
        alpha[0] = log_pi0 + logE[:, unsup_words[0]]
        for t in range(1, N_unsup):
            # alpha[t, j] = logE[j, w_t] + logsumexp_i(alpha[t-1, i] + logT[i, j])
            alpha[t] = logE[:, unsup_words[t]] + logsumexp(alpha[t - 1, :, None] + logT, axis=0)
        ll_unsup = float(logsumexp(alpha[N_unsup - 1]))
        lp += ll_unsup

        # Backward pass for exact analytical gradients
        beta = np.zeros((N_unsup, K), dtype=np.float64)
        for t in range(N_unsup - 2, -1, -1):
            beta[t] = logsumexp(logT + logE[:, unsup_words[t + 1]][None, :] + beta[t + 1][None, :], axis=1)

        gamma = np.exp(alpha + beta - ll_unsup)  # (N_unsup, K)
        # Accumulate emission gradients
        unsup_emit_post = np.zeros((K, V), dtype=np.float64)
        for k in range(K):
            np.add.at(unsup_emit_post[k], unsup_words, gamma[:, k])
        gE += unsup_emit_post / E_mat

        # Accumulate transition gradients
        unsup_trans_post = np.zeros((K, K), dtype=np.float64)
        for t in range(N_unsup - 1):
            log_xi = alpha[t, :, None] + logT + logE[:, unsup_words[t + 1]][None, :] + beta[t + 1][None, :] - ll_unsup
            unsup_trans_post += np.exp(log_xi)
        gT += unsup_trans_post / T_mat

        return float(lp), np.concatenate([gT.reshape(-1), gE.reshape(-1)])

    return _eval


# ---------------------------------------------------------------------------
# 9. BrownianMotionUnknownScalesMissingMiddle (D=32)
# ---------------------------------------------------------------------------


def make_brownian_motion_missing_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    T = int(data["T"])
    obs_idx = np.asarray(data["obs_indices"], dtype=np.int64)
    obs_val = np.asarray(data["obs_values"], dtype=np.float64)
    N_obs = int(obs_idx.shape[0])

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        s_in = float(th[0])
        s_obs = float(th[1])
        locs = th[2 : 2 + T]

        g = np.zeros(2 + T, dtype=np.float64)
        lp = 0.0

        v, dv = _lognormal_lp_grad(s_in, 0.0, 2.0)
        lp += v
        g[0] += dv

        v, dv = _lognormal_lp_grad(s_obs, 0.0, 2.0)
        lp += v
        g[1] += dv

        # Innovations: locs[0] ~ N(0, s_in), locs[t] ~ N(locs[t-1], s_in)
        diffs = np.empty(T, dtype=np.float64)
        diffs[0] = locs[0]
        diffs[1:] = locs[1:] - locs[:-1]
        inv_in2 = 1.0 / (s_in * s_in)
        lp += float(-0.5 * np.dot(diffs, diffs) * inv_in2 - T * (math.log(s_in) + HALF_LOG_2PI))
        g[0] += float(np.dot(diffs, diffs) / (s_in ** 3) - T / s_in)
        d_diff = -diffs * inv_in2
        g[2 : 2 + T] += d_diff
        g[2 : 2 + T - 1] -= d_diff[1:]

        # Observations
        resid = obs_val - locs[obs_idx]
        inv_obs2 = 1.0 / (s_obs * s_obs)
        lp += float(-0.5 * np.dot(resid, resid) * inv_obs2 - N_obs * (math.log(s_obs) + HALF_LOG_2PI))
        g[1] += float(np.dot(resid, resid) / (s_obs ** 3) - N_obs / s_obs)
        g[2 + obs_idx] += resid * inv_obs2
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 10. ConvectionLorenzBridgeUnknownScales (D=92)
# ---------------------------------------------------------------------------


def make_lorenz_bridge_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    T = int(data["T"])
    h = float(data["step_size"])
    sqrt_h = math.sqrt(h)
    obs_idx = np.asarray(data["obs_indices"], dtype=np.int64)
    obs_y = np.asarray(data["obs_y"], dtype=np.float64)
    N_obs = int(obs_idx.shape[0])

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        s_in = float(th[0])
        s_obs = float(th[1])
        lat = th[2 : 2 + 3 * T].reshape(T, 3)

        g = np.zeros(2 + 3 * T, dtype=np.float64)
        g_lat = np.zeros((T, 3), dtype=np.float64)
        lp = 0.0

        v, dv = _lognormal_lp_grad(s_in, -1.0, 1.0)
        lp += v
        g[0] += dv

        v, dv = _lognormal_lp_grad(s_obs, -1.0, 1.0)
        lp += v
        g[1] += dv

        # Initial state lat[0] ~ N(0, 1)
        v, dv = _normal_lp_grad(lat[0], 0.0, 1.0)
        lp += v
        g_lat[0] += dv

        # Euler-Maruyama transitions for t = 1..T-1
        prev = lat[:-1]  # (T-1, 3)
        x = prev[:, 0]
        y_v = prev[:, 1]
        z_v = prev[:, 2]
        drift = np.column_stack([10.0 * (y_v - x), x * (28.0 - z_v) - y_v, x * y_v - (8.0 / 3.0) * z_v])
        mean_next = prev + h * drift
        diff = lat[1:] - mean_next
        step_sd = sqrt_h * s_in
        inv_sd2 = 1.0 / (step_sd * step_sd)
        n_trans = 3 * (T - 1)
        ss_diff = float(np.sum(diff * diff))
        lp += float(-0.5 * ss_diff * inv_sd2 - n_trans * (math.log(step_sd) + HALF_LOG_2PI))
        g[0] += float(ss_diff / (h * s_in ** 3) - n_trans / s_in)

        # d(lp)/d(lat[1:]) = -diff * inv_sd2; d(lp)/d(mean_next) = +diff * inv_sd2
        d_m = diff * inv_sd2
        g_lat[1:] -= d_m
        # Pull back through mean_next = prev + h * drift(prev)
        dm0, dm1, dm2 = d_m[:, 0], d_m[:, 1], d_m[:, 2]
        g_lat[:-1, 0] += dm0 * (1.0 - 10.0 * h) + dm1 * (h * (28.0 - z_v)) + dm2 * (h * y_v)
        g_lat[:-1, 1] += dm0 * (10.0 * h) + dm1 * (1.0 - h) + dm2 * (h * x)
        g_lat[:-1, 2] += dm1 * (-h * x) + dm2 * (1.0 - (8.0 / 3.0) * h)

        # Observations on lat[obs_idx, 0]
        resid = obs_y - lat[obs_idx, 0]
        inv_obs2 = 1.0 / (s_obs * s_obs)
        lp += float(-0.5 * np.dot(resid, resid) * inv_obs2 - N_obs * (math.log(s_obs) + HALF_LOG_2PI))
        g[1] += float(np.dot(resid, resid) / (s_obs ** 3) - N_obs / s_obs)
        g_lat[obs_idx, 0] += resid * inv_obs2

        g[2 : 2 + 3 * T] = g_lat.reshape(-1)
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 11. SyntheticItemResponseTheory (1PL Rasch, D=501)
# ---------------------------------------------------------------------------


def make_synthetic_irt_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    n_s = int(data["num_students"])
    n_q = int(data["num_questions"])
    s_ids = np.asarray(data["student_ids"], dtype=np.int64)
    q_ids = np.asarray(data["question_ids"], dtype=np.int64)
    correct = np.asarray(data["correct"], dtype=np.float64)

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        mean_ab = float(th[0])
        stud_ab = th[1 : 1 + n_s]
        q_diff = th[1 + n_s : 1 + n_s + n_q]

        g = np.zeros(1 + n_s + n_q, dtype=np.float64)
        lp = 0.0

        v, dv = _normal_lp_grad(mean_ab, 0.75, 1.0)
        lp += v
        g[0] += float(dv)

        v, dv = _normal_lp_grad(stud_ab, 0.0, 1.0)
        lp += v
        g[1 : 1 + n_s] += dv

        v, dv = _normal_lp_grad(q_diff, 0.0, 1.0)
        lp += v
        g[1 + n_s : 1 + n_s + n_q] += dv

        logits = stud_ab[s_ids] - q_diff[q_ids] + mean_ab
        lp += float(np.sum(correct * logits - _softplus(logits)))

        d_logit = correct - _sigmoid(logits)
        g[0] += float(np.sum(d_logit))
        np.add.at(g[1 : 1 + n_s], s_ids, d_logit)
        np.add.at(g[1 + n_s : 1 + n_s + n_q], q_ids, -d_logit)
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 12. SyntheticLogGaussianCoxProcess (2D Matérn-3/2, D=102, float64)
# ---------------------------------------------------------------------------


def make_synthetic_lgcp_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    N = int(data["N"])
    dist_mat = np.asarray(data["dist_mat"], dtype=np.float64)
    log_extents = np.asarray(data["log_extents"], dtype=np.float64)
    counts = np.asarray(data["counts"], dtype=np.float64)
    mean_log_int = float(data["mean_log_intensity"])
    eye_N = np.eye(N, dtype=np.float64)
    const_pois = float(-np.sum(gammaln(counts + 1.0)))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        amp = float(th[0])
        ls = float(th[1])
        log_int = th[2 : 2 + N]

        g = np.zeros(2 + N, dtype=np.float64)
        lp = 0.0

        v, dv = _lognormal_lp_grad(amp, -1.0, 0.5)
        lp += v
        g[0] += dv

        v, dv = _lognormal_lp_grad(ls, -1.0, 1.0)
        lp += v
        g[1] += dv

        # Matérn-3/2 with +0.001 shift and 1e-6 jitter
        a = amp + 0.001
        ell = ls + 0.001
        u = SQRT_3 * dist_mat / ell
        exp_neg_u = np.exp(-u)
        k_base = (1.0 + u) * exp_neg_u
        K = (a * a) * k_base + 1e-6 * eye_N

        c_fac, lower = cho_factor(K, lower=True, check_finite=False)
        r = log_int - mean_log_int
        alpha = cho_solve((c_fac, lower), r, check_finite=False)
        logdet_half = float(np.sum(np.log(np.diag(c_fac))))
        lp += float(-0.5 * np.dot(r, alpha) - logdet_half - N * HALF_LOG_2PI)

        g[2 : 2 + N] += -alpha
        K_inv = cho_solve((c_fac, lower), eye_N, check_finite=False)
        d_K = 0.5 * (np.outer(alpha, alpha) - K_inv)
        dK_damp = 2.0 * a * k_base
        # d((1+u)*exp(-u))/du = -u*exp(-u), du/dell = -u/ell -> product = (u^2 / ell) * exp(-u)
        dK_dls = (a * a) * (u * u / ell) * exp_neg_u
        g[0] += float(np.sum(d_K * dK_damp))
        g[1] += float(np.sum(d_K * dK_dls))

        # Poisson likelihood
        log_rate = log_extents + log_int
        rate = np.exp(log_rate)
        lp += float(np.sum(counts * log_rate - rate)) + const_pois
        g[2 : 2 + N] += counts - rate
        return float(lp), g

    return _eval


# ---------------------------------------------------------------------------
# 13. GermanCreditNumericProbitRegression (D=25)
# ---------------------------------------------------------------------------


def make_german_credit_probit_ref(data: dict[str, Any]) -> ConstrainedLpGrad:
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = np.asarray(theta, dtype=np.float64).reshape(-1)
        lp_p, g_p = _normal_lp_grad(w, 0.0, 1.0)
        eta = X @ w
        log_phi_pos = log_ndtr(eta)
        log_phi_neg = log_ndtr(-eta)
        ll = float(np.sum(y * log_phi_pos + (1.0 - y) * log_phi_neg))

        # Stable inverse Mills ratio: phi(z)/Phi(z) = exp(-0.5*z^2 - 0.5*log(2*pi) - log_ndtr(z))
        log_pdf = -0.5 * eta * eta - HALF_LOG_2PI
        imr_pos = np.exp(log_pdf - log_phi_pos)
        imr_neg = np.exp(log_pdf - log_phi_neg)
        d_eta = y * imr_pos - (1.0 - y) * imr_neg
        return float(lp_p + ll), g_p + (X.T @ d_eta)

    return _eval


SCIPY_REF_BUILDERS: dict[str, Callable[[dict[str, Any]], ConstrainedLpGrad]] = {
    "v09_pymc_mmm": make_mmm_ref,
    "v09_births_hsgp": make_births_hsgp_ref,
    "v09_six_nations_rugby": make_six_nations_rugby_ref,
    "v09_coal_mining_disasters": make_coal_mining_ref,
    "v09_german_credit_sparse_logistic": make_german_credit_sparse_logistic_ref,
    "v09_efron_morris_baseball": make_efron_morris_baseball_ref,
    "v09_ucb_admit_glmm": make_ucb_admit_glmm_ref,
    "v09_semi_supervised_hmm": make_semi_supervised_hmm_ref,
    "v09_brownian_motion_missing": make_brownian_motion_missing_ref,
    "v09_lorenz_bridge": make_lorenz_bridge_ref,
    "v09_synthetic_irt": make_synthetic_irt_ref,
    "v09_synthetic_lgcp": make_synthetic_lgcp_ref,
    "v09_german_credit_probit": make_german_credit_probit_ref,
}
