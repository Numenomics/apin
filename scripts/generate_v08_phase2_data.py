#!/usr/bin/env python3
"""Generate deterministic, MIT-clean simulated datasets for the 7 v0.8 Phase 2 orthogonal models.

Writes compact JSON files into `apin/models/data/<model>.json` and prints their SHA-256 digests
and summary statistics for `models/manifest.json` and `models/data/SOURCES.md`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "models" / "data"


def _round_list(arr: np.ndarray, digits: int = 6) -> Any:
    return np.round(np.asarray(arr, dtype=np.float64), digits).tolist()


def gen_varying_intercepts() -> dict[str, Any]:
    """Stan Discourse 42259 style: N=2000, J=50, K=5 hierarchical logistic regression."""
    rng = np.random.default_rng(20260801)
    N, J, K = 2000, 50, 5
    # Realistic slightly unbalanced group sizes (10..80 obs/group)
    raw_w = rng.lognormal(0.0, 0.45, size=J)
    probs = raw_w / raw_w.sum()
    group = rng.choice(np.arange(1, J + 1), size=N, p=probs)
    X = rng.normal(0.0, 1.0, size=(N, K))
    mu_alpha = -0.3
    sigma_alpha = 0.85
    alpha = mu_alpha + sigma_alpha * rng.normal(0.0, 1.0, size=J)
    beta = np.array([0.75, -0.55, 0.40, -0.25, 0.15])
    eta = alpha[group - 1] + X @ beta
    p = 1.0 / (1.0 + np.exp(-eta))
    y = rng.binomial(1, p).astype(int)
    return {
        "N": N,
        "J": J,
        "K": K,
        "group": group.tolist(),
        "X": _round_list(X),
        "y": y.tolist(),
    }


def gen_stochastic_volatility() -> dict[str, Any]:
    """Stan User's Guide / BW §6 latent AR(1) stochastic volatility (T=200)."""
    rng = np.random.default_rng(20260802)
    T = 200
    mu = -1.0
    phi = 0.92
    sigma = 0.25
    h = np.zeros(T, dtype=np.float64)
    h[0] = mu + rng.normal(0.0, sigma / np.sqrt(1.0 - phi * phi))
    for t in range(1, T):
        h[t] = mu + phi * (h[t - 1] - mu) + rng.normal(0.0, sigma)
    y = rng.normal(0.0, np.exp(0.5 * h))
    return {"T": T, "y": _round_list(y)}


def gen_roaches_zinb() -> dict[str, Any]:
    """ROS Ch. 15 roaches-like overdispersed count data with structural zero inflation (N=262, B=20)."""
    rng = np.random.default_rng(20260803)
    N, K, B = 262, 3, 20
    roach100 = rng.gamma(shape=0.8, scale=0.6, size=N)
    treatment = rng.binomial(1, 0.58, size=N).astype(np.float64)
    senior = rng.binomial(1, 0.30, size=N).astype(np.float64)
    X = np.column_stack([roach100, treatment, senior])
    exposure2 = rng.uniform(0.5, 2.0, size=N)
    log_exposure = np.log(exposure2)
    building = rng.integers(1, B + 1, size=N)
    u_b = rng.normal(0.0, 0.55, size=B)
    alpha = 2.4
    beta = np.array([1.15, -0.65, -0.40])
    phi = 1.4
    alpha_zi = -1.1
    beta_zi_trt = 0.85
    eta = alpha + X @ beta + u_b[building - 1] + log_exposure
    mu = np.exp(eta)
    p_zi = 1.0 / (1.0 + np.exp(-(alpha_zi + beta_zi_trt * treatment)))
    is_struct_zero = rng.binomial(1, p_zi)
    # NegBin2(mu, phi): gamma-Poisson mixture with shape=phi, rate=phi/mu
    lam = rng.gamma(shape=phi, scale=mu / phi)
    y_nb = rng.poisson(lam)
    y = np.where(is_struct_zero == 1, 0, y_nb).astype(int)
    return {
        "N": N,
        "K": K,
        "B": B,
        "X": _round_list(X),
        "log_exposure": _round_list(log_exposure),
        "building": building.tolist(),
        "y": y.tolist(),
    }


def gen_r2d2m2_multilevel() -> dict[str, Any]:
    """Aguilar & Bürkner (arXiv:2208.07132) R2D2M2 crossed multilevel regression (N=400, K=6, J1=20, J2=15)."""
    rng = np.random.default_rng(20260804)
    N, K, J1, J2 = 400, 6, 20, 15
    M = K + 2
    X = rng.normal(0.0, 1.0, size=(N, K))
    g1 = rng.integers(1, J1 + 1, size=N)
    g2 = rng.integers(1, J2 + 1, size=N)
    intercept = 0.5
    sigma = 0.9
    beta_true = np.array([0.85, -0.60, 0.45, 0.0, 0.0, -0.20])
    u1 = rng.normal(0.0, 0.65, size=J1)
    u2 = rng.normal(0.0, 0.45, size=J2)
    y = intercept + X @ beta_true + u1[g1 - 1] + u2[g2 - 1] + rng.normal(0.0, sigma, size=N)
    return {
        "N": N,
        "K": K,
        "J1": J1,
        "J2": J2,
        "M": M,
        "X": _round_list(X),
        "g1": g1.tolist(),
        "g2": g2.tolist(),
        "y": _round_list(y),
        "r2_a": 2.0,
        "r2_b": 2.0,
        "dir_alpha": [1.0] * M,
    }


def gen_gdsem_heteroscedastic() -> dict[str, Any]:
    """Fazio & Bürkner (arXiv:2404.14124) Gaussian Distributional SEM with latent heteroscedasticity."""
    rng = np.random.default_rng(20260805)
    N, Px, Py = 100, 3, 3
    nu_x = np.array([0.2, -0.1, 0.3])
    lambda_x = np.array([0.95, 1.10, 0.85])
    sigma_x = np.array([0.45, 0.50, 0.55])
    nu_y = np.array([0.0, 0.30, 0.60])
    lambda_y = np.array([1.0, 0.90, 1.15])
    sigma_y = np.array([0.45, 0.50, 0.48])
    gamma0, gamma1 = 0.15, 0.70
    delta0, delta1 = -0.35, 0.45
    xi = rng.normal(0.0, 1.0, size=N)
    eta = (gamma0 + gamma1 * xi) + np.exp(delta0 + delta1 * xi) * rng.normal(0.0, 1.0, size=N)
    X = nu_x[None, :] + xi[:, None] * lambda_x[None, :] + rng.normal(0.0, sigma_x[None, :], size=(N, Px))
    Y = nu_y[None, :] + eta[:, None] * lambda_y[None, :] + rng.normal(0.0, sigma_y[None, :], size=(N, Py))
    return {
        "N": N,
        "Px": Px,
        "Py": Py,
        "X": _round_list(X),
        "Y": _round_list(Y),
    }


def gen_mv_regression_lkj() -> dict[str, Any]:
    """SR2 Ch. 14 / brms mvbind(y1, y2, y3) multivariate hierarchical LKJ regression (N=300, J=25, K=3, M=3)."""
    rng = np.random.default_rng(20260806)
    N, J, K, M = 300, 25, 3, 3
    X = rng.normal(0.0, 1.0, size=(N, K))
    group = rng.integers(1, J + 1, size=N)
    alpha = np.array([0.5, -0.3, 1.0])
    beta = np.array(
        [
            [0.8, -0.4, 0.5],
            [-0.5, 0.7, 0.2],
            [0.3, 0.4, -0.6],
        ]
    )
    R_u = np.array([[1.0, 0.55, -0.35], [0.55, 1.0, -0.25], [-0.35, -0.25, 1.0]])
    tau_u = np.array([0.70, 0.55, 0.65])
    L_cov_u = np.diag(tau_u) @ np.linalg.cholesky(R_u)
    u = (L_cov_u @ rng.normal(0.0, 1.0, size=(M, J))).T

    R_y = np.array([[1.0, 0.45, 0.30], [0.45, 1.0, -0.40], [0.30, -0.40, 1.0]])
    sigma_y = np.array([0.80, 0.65, 0.75])
    L_cov_y = np.diag(sigma_y) @ np.linalg.cholesky(R_y)
    eps = (L_cov_y @ rng.normal(0.0, 1.0, size=(M, N))).T
    Y = alpha[None, :] + X @ beta + u[group - 1] + eps
    return {
        "N": N,
        "J": J,
        "K": K,
        "M": M,
        "X": _round_list(X),
        "group": group.tolist(),
        "Y": _round_list(Y),
    }


def gen_multinomial_hier() -> dict[str, Any]:
    """SR2 Ch. 11 hierarchical unordered categorical_logit / softmax choice (N=600, J=20, P=3, K=4)."""
    rng = np.random.default_rng(20260807)
    N, J, P, K = 600, 20, 3, 4
    X = rng.normal(0.0, 1.0, size=(N, P))
    group = rng.integers(1, J + 1, size=N)
    mu_a = np.array([0.3, -0.2, 0.1])
    tau_a = np.array([0.65, 0.55, 0.75])
    a = mu_a[None, :] + tau_a[None, :] * rng.normal(0.0, 1.0, size=(J, K - 1))
    beta = np.array(
        [
            [0.8, -0.5, 0.2],
            [-0.4, 0.7, 0.6],
            [0.3, 0.2, -0.7],
        ]
    )
    logits = np.zeros((N, K), dtype=np.float64)
    logits[:, 1:] = a[group - 1] + X @ beta
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([int(rng.choice(K, p=probs[i])) + 1 for i in range(N)], dtype=int)
    return {
        "N": N,
        "J": J,
        "P": P,
        "K": K,
        "X": _round_list(X),
        "group": group.tolist(),
        "y": y.tolist(),
    }


GENERATORS = {
    "varying_intercepts": gen_varying_intercepts,
    "stochastic_volatility": gen_stochastic_volatility,
    "roaches_zinb": gen_roaches_zinb,
    "r2d2m2_multilevel": gen_r2d2m2_multilevel,
    "gdsem_heteroscedastic": gen_gdsem_heteroscedastic,
    "mv_regression_lkj": gen_mv_regression_lkj,
    "multinomial_hier": gen_multinomial_hier,
}


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in GENERATORS.items():
        data = fn()
        out = DATA_DIR / f"{name}.json"
        blob = json.dumps(data, separators=(",", ":")) + "\n"
        out.write_text(blob, encoding="utf-8")
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        extra = ""
        if name == "roaches_zinb":
            y = np.asarray(data["y"])
            extra = f" zero_frac={float((y == 0).mean()):.3f} max_y={int(y.max())}"
        elif name == "varying_intercepts":
            y = np.asarray(data["y"])
            extra = f" pos_frac={float(y.mean()):.3f}"
        elif name == "multinomial_hier":
            y = np.asarray(data["y"])
            counts = [int((y == k).sum()) for k in range(1, data["K"] + 1)]
            extra = f" class_counts={counts}"
        print(f"{name:<24} bytes={out.stat().st_size:>7,} sha256={digest}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
