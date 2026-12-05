"""Procedurally parameterized hidden / high-dimensional holdout stress targets.

Driven by a verifier-only seed (`APIN_HOLDOUT_SEED` or explicit `seed` argument) so
autonomous agents cannot overfit to a fixed set of visible Stan targets. Every target
exposes exact `log_density_gradient(x)`, exact `exact_draws(n, rng)` (for exact-draw
invariance and moment calibration), and analytic ground-truth mean/std summaries.

Covers regimes underrepresented in small PosterioriDB panels:
  - High-dimensional rotated anisotropic Gaussian (D = 100..1000)
  - High-dimensional hierarchical Neal's funnel (D = 50..200)
  - Heavy-tailed multivariate Student-t (nu in [3.5, 5.0])
  - Separated multimodal Gaussian mixture in medium/high D
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import gammaln, logsumexp


@dataclass(frozen=True)
class HoldoutTargetSpec:
    name: str
    family: str
    dim: int
    seed: int
    params: dict[str, Any]


class HoldoutTarget:
    """Base interface compatible with apin oracle/invariance targets."""

    name: str
    family: str
    dim: int

    def log_density(self, x: np.ndarray) -> float:
        lp, _ = self.log_density_gradient(x)
        return lp

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        raise NotImplementedError

    def exact_draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def reference_moments(self) -> dict[str, np.ndarray]:
        raise NotImplementedError


def _random_householder_orth(dim: int, rng: np.random.Generator, n_reflections: int = 8) -> np.ndarray:
    """Fast O(dim^2) orthogonal matrix via a product of random Householder reflections."""
    # Store reflection vectors v_k (unit norm) so applying Q or Q^T is O(k * dim)!
    vecs = []
    for _ in range(min(n_reflections, dim)):
        v = rng.standard_normal(dim)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            vecs.append(v / nrm)
    return np.stack(vecs) if vecs else np.zeros((0, dim), dtype=np.float64)


def _apply_orth(vecs: np.ndarray, x: np.ndarray, *, transpose: bool = False) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).copy()
    seq = vecs[::-1] if transpose else vecs
    for v in seq:
        y = y - 2.0 * np.dot(y, v) * v
    return y


class HighDimAnisotropicGaussian(HoldoutTarget):
    """Rotated anisotropic N(mu, Q diag(scales^2) Q^T) supporting D >= 1000 in O(k*D) per grad."""

    def __init__(self, dim: int, *, cond: float = 1e4, seed: int = 0):
        self.dim = int(dim)
        self.family = "high_dim_gaussian"
        self.name = f"holdout_hd_gauss_d{self.dim}"
        rng = np.random.default_rng(seed)
        self.mu = rng.normal(0.0, 0.5, size=self.dim)
        self.scales = np.geomspace(1.0, math.sqrt(float(cond)), self.dim)
        self.inv_var = 1.0 / (self.scales * self.scales)
        self._vecs = _random_householder_orth(self.dim, rng, n_reflections=10)
        self._log_norm = -0.5 * self.dim * math.log(2.0 * math.pi) - float(np.sum(np.log(self.scales)))

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        dx = np.asarray(x, dtype=np.float64) - self.mu
        z = _apply_orth(self._vecs, dx, transpose=True)
        lp = self._log_norm - 0.5 * float(np.sum(z * z * self.inv_var))
        grad_z = -z * self.inv_var
        grad = _apply_orth(self._vecs, grad_z, transpose=False)
        return lp, grad

    def exact_draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((n, self.dim)) * self.scales[None, :]
        # Apply Householder reflections in batch
        y = z.copy()
        for v in self._vecs:
            y -= 2.0 * np.outer(y @ v, v)
        return y + self.mu[None, :]

    def reference_moments(self) -> dict[str, np.ndarray]:
        # Exact marginal variance diag(Q diag(s^2) Q^T) computed via fast basis probe
        var = np.zeros(self.dim, dtype=np.float64)
        for j in range(self.dim):
            e = np.zeros(self.dim, dtype=np.float64)
            e[j] = 1.0
            qte = _apply_orth(self._vecs, e, transpose=True)
            var[j] = float(np.sum((qte * self.scales) ** 2))
        return {"mean": self.mu.copy(), "sd": np.sqrt(var)}


class HighDimFunnel(HoldoutTarget):
    """Neal's hierarchical funnel in D dimensions: v ~ N(mu_v, sigma_v^2), x_i | v ~ N(0, exp(v))."""

    def __init__(self, dim: int = 50, *, sigma_v: float | None = None, mu_v: float | None = None, seed: int = 0):
        if dim < 2:
            raise ValueError("HighDimFunnel requires dim >= 2")
        self.dim = int(dim)
        rng = np.random.default_rng(seed)
        self.sigma_v = float(sigma_v) if sigma_v is not None else float(rng.uniform(1.6, 2.4))
        self.mu_v = float(mu_v) if mu_v is not None else float(rng.uniform(-0.4, 0.4))
        self.family = "high_dim_funnel"
        self.name = f"holdout_funnel_d{self.dim}"
        self._seed = int(seed)

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64)
        v = float(arr[0])
        u = arr[1:]
        m = self.dim - 1
        sv2 = self.sigma_v * self.sigma_v
        if v < -40.0 or v > 40.0:
            return float("-inf"), np.full(self.dim, np.nan)
        dv = v - self.mu_v
        inv_exp_v = math.exp(-v)
        u2 = float(np.dot(u, u))
        lp = (
            -0.5 * (dv * dv) / sv2
            - math.log(self.sigma_v)
            - 0.5 * m * v
            - 0.5 * u2 * inv_exp_v
            - 0.5 * self.dim * math.log(2.0 * math.pi)
        )
        grad = np.empty(self.dim, dtype=np.float64)
        grad[0] = -dv / sv2 - 0.5 * m + 0.5 * u2 * inv_exp_v
        grad[1:] = -u * inv_exp_v
        return float(lp), grad

    def exact_draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        v = rng.normal(self.mu_v, self.sigma_v, size=(n, 1))
        u = rng.standard_normal((n, self.dim - 1)) * np.exp(0.5 * v)
        return np.hstack([v, u])

    def reference_moments(self) -> dict[str, np.ndarray]:
        mean = np.zeros(self.dim, dtype=np.float64)
        mean[0] = self.mu_v
        sd = np.empty(self.dim, dtype=np.float64)
        sd[0] = self.sigma_v
        # E[u_i^2] = E[exp(v)] = exp(mu_v + 0.5 * sigma_v^2)
        sd[1:] = math.exp(0.5 * self.mu_v + 0.25 * self.sigma_v * self.sigma_v)
        return {"mean": mean, "sd": sd}


class HeavyTailStudentT(HoldoutTarget):
    """Heavy-tailed multivariate Student-t(nu, mu, diag(scales^2))."""

    def __init__(self, dim: int = 20, *, nu: float = 4.0, seed: int = 0):
        if nu <= 2.0:
            raise ValueError("HeavyTailStudentT requires nu > 2 for finite variance")
        self.dim = int(dim)
        self.nu = float(nu)
        self.family = "heavy_tail_student_t"
        self.name = f"holdout_student_t_d{self.dim}_nu{self.nu:g}"
        rng = np.random.default_rng(seed)
        self.mu = rng.normal(0.0, 0.5, size=self.dim)
        self.scales = np.geomspace(0.5, 5.0, self.dim)
        self.inv_var = 1.0 / (self.scales * self.scales)
        self._log_norm = (
            float(gammaln(0.5 * (self.nu + self.dim)) - gammaln(0.5 * self.nu))
            - 0.5 * self.dim * math.log(self.nu * math.pi)
            - float(np.sum(np.log(self.scales)))
        )

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        dx = np.asarray(x, dtype=np.float64) - self.mu
        q = float(np.sum(dx * dx * self.inv_var))
        denom = self.nu + q
        lp = self._log_norm - 0.5 * (self.nu + self.dim) * math.log(1.0 + q / self.nu)
        grad = -(self.nu + self.dim) * (dx * self.inv_var) / denom
        return float(lp), grad

    def exact_draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        g = rng.chisquare(self.nu, size=(n, 1))
        z = rng.standard_normal((n, self.dim)) * self.scales[None, :]
        return self.mu[None, :] + z / np.sqrt(g / self.nu)

    def reference_moments(self) -> dict[str, np.ndarray]:
        factor = math.sqrt(self.nu / (self.nu - 2.0))
        return {"mean": self.mu.copy(), "sd": self.scales * factor}


class SeparatedMultimodalMixture(HoldoutTarget):
    """K-component separated Gaussian mixture in D dimensions with exact moments and draws."""

    def __init__(self, dim: int = 12, *, n_modes: int = 3, separation: float = 5.5, seed: int = 0):
        self.dim = int(dim)
        self.n_modes = int(n_modes)
        self.family = "separated_multimodal"
        self.name = f"holdout_mix_d{self.dim}_k{self.n_modes}"
        rng = np.random.default_rng(seed)
        raw_w = rng.uniform(0.6, 1.4, size=self.n_modes)
        self.weights = raw_w / np.sum(raw_w)
        self.log_weights = np.log(self.weights)
        # Place mode centers along random unit directions scaled by separation
        dirs = rng.standard_normal((self.n_modes, self.dim))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self.centers = dirs * float(separation)
        self.mode_sd = rng.uniform(0.7, 1.3, size=self.n_modes)

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64)
        diffs = arr[None, :] - self.centers  # (K, D)
        inv_v = 1.0 / (self.mode_sd * self.mode_sd)
        sq = np.sum(diffs * diffs, axis=1)
        log_comp = (
            self.log_weights
            - 0.5 * self.dim * np.log(2.0 * math.pi * self.mode_sd * self.mode_sd)
            - 0.5 * sq * inv_v
        )
        lp = float(logsumexp(log_comp))
        resp = np.exp(log_comp - lp)  # (K,)
        grad = -np.sum((resp * inv_v)[:, None] * diffs, axis=0)
        return lp, grad

    def exact_draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(self.n_modes, size=n, p=self.weights)
        noise = rng.standard_normal((n, self.dim)) * self.mode_sd[idx, None]
        return self.centers[idx] + noise

    def reference_moments(self) -> dict[str, np.ndarray]:
        mean = np.sum(self.weights[:, None] * self.centers, axis=0)
        second = np.sum(
            self.weights[:, None] * (self.centers * self.centers + (self.mode_sd * self.mode_sd)[:, None]),
            axis=0,
        )
        var = np.maximum(0.0, second - mean * mean)
        return {"mean": mean, "sd": np.sqrt(var)}


def resolve_holdout_seed(seed: int | None = None) -> int:
    """Resolve rotating holdout seed from explicit argument or verifier-only env var."""
    if seed is not None:
        return int(seed)
    raw = os.environ.get("APIN_HOLDOUT_SEED")
    if raw is not None and raw.strip():
        return int(raw.strip())
    raise ValueError("No holdout seed provided (pass seed=... or set APIN_HOLDOUT_SEED on verifier)")


def generate_holdout_suite(seed: int | None = None, *, high_dim: int = 200) -> list[HoldoutTarget]:
    """Generate a rotating procedural holdout suite keyed by `seed`."""
    s = resolve_holdout_seed(seed)
    rng = np.random.default_rng(s)
    sub_seeds = [int(x) for x in rng.integers(1, 2**31 - 1, size=4)]
    return [
        HighDimAnisotropicGaussian(dim=int(high_dim), cond=1e4, seed=sub_seeds[0]),
        HighDimFunnel(dim=max(10, min(64, int(high_dim // 4))), seed=sub_seeds[1]),
        HeavyTailStudentT(dim=max(10, min(40, int(high_dim // 5))), nu=4.0, seed=sub_seeds[2]),
        SeparatedMultimodalMixture(dim=max(8, min(24, int(high_dim // 10))), n_modes=3, separation=5.0, seed=sub_seeds[3]),
    ]
