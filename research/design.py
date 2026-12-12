"""Known-law posterior problems. Only the evaluator sees the inverse reference map."""

import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri, stdtr

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / "protocol.json").read_text())
Y = np.array([28, 8, -3, 7, -1, 1, 18, 12])
SIGMA = np.array([15, 10, 16, 11, 9, 11, 10, 18])


def schools():
    # mu ~ N(0,100), theta_i | mu ~ N(mu,25), y_i | theta_i ~ N(theta_i, sigma_i²).
    a = np.eye(9)
    a[1:, 0] = -1
    h = a.T @ np.diag([0.01] + [0.04] * 8) @ a + np.diag(np.r_[0, SIGMA**-2.0])
    return np.linalg.solve(h, np.r_[0, Y / SIGMA**2]), np.linalg.cholesky(h).T


def cases(seed):
    rng = np.random.default_rng(seed)
    for name, (kind, d) in DESIGN["cases"].items():
        center = rng.normal(size=d)
        rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
        transform = rotation
        if name in ("correlated", "ill_conditioned"):
            transform = np.geomspace(1, 100 if d == 100 else 8, d)[:, None] * rotation
        if name.startswith("stretched_"):
            transform = np.geomspace(1, 4, d)[:, None] * rotation
            center *= 3
        if name == "shifted_modes":
            center *= 4
        if kind == 5:
            center, transform = schools()
        if "funnel" in name:
            center, transform = np.zeros(d), np.eye(d)
        yield (
            name,
            {
                "d": d,
                "kind": kind,
                "center": center.tolist(),
                "transform": transform.tolist(),
                "weight": 0.18 if name == "shifted_modes" else 0.3,
            },
        )


def independent(data, seed, n):
    rng = np.random.default_rng(seed)
    d, kind = data["d"], data["kind"]
    z = rng.normal(size=(n, d))
    if kind == 1:
        z *= np.sqrt(5 / rng.chisquare(5, (n, 1)))
    elif kind == 2:
        z[:, 0] += np.where(rng.random(n) < data["weight"], -4, 4)
    elif kind == 3:
        z[:, 0] *= 3
        z[:, 1:] *= np.exp(z[:, :1] / 2)
    elif kind == 4:
        z[:, 1] += 0.8 * (z[:, 0] ** 2 - 1)
    return data["center"] + np.linalg.solve(data["transform"], z.T).T


def metrics(data, x):
    """Measure departures from the independent standard normal reference coordinates."""
    if x.shape != (DESIGN["draws"], data["d"]) or not np.isfinite(x).all():
        raise ValueError("wrong shape or nonfinite draws")
    z = (x - data["center"]) @ np.asarray(data["transform"]).T
    mode = 0.0
    if data["kind"] == 1:
        # Conditional Student distribution given preceding coordinates.
        k = np.arange(data["d"])
        ss = np.cumsum(z * z, axis=1) - z * z
        u = stdtr(5 + k, z * np.sqrt((5 + k) / (5 + ss)))
        z = ndtri(np.clip(u, 1e-14, 1 - 1e-14))
    elif data["kind"] == 2:
        p = data["weight"]
        mode = abs(np.mean(z[:, 0] < 0) - (p * ndtr(4) + (1 - p) * ndtr(-4)))
        u = p * ndtr(z[:, 0] + 4) + (1 - p) * ndtr(z[:, 0] - 4)
        z[:, 0] = ndtri(np.clip(u, 1e-14, 1 - 1e-14))
    elif data["kind"] == 3:
        z[:, 1:] *= np.exp(-z[:, :1] / 2)
        z[:, 0] /= 3
    elif data["kind"] == 4:
        z[:, 1] -= 0.8 * (z[:, 0] ** 2 - 1)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite reference map")
    cov = np.cov(z.T)
    np.fill_diagonal(cov, 0.0)
    error = {
        "mean": np.max(abs(z.mean(axis=0))),
        "scale": np.max(abs(z.std(axis=0, ddof=1) - 1)),
        "tail": max(
            np.max(abs(np.mean(sign * z > 1.5, axis=0) - ndtr(-1.5)))
            for sign in (-1, 1)
        ),
        "cross": np.max(abs(cov)),
        "mode": mode,
    }
    return {k: float(v) for k, v in error.items()}
