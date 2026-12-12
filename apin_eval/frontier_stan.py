"""Stan bundles (`model.stan` + `data.json`) for the six canonical analytic Frontier targets.

Each bundle samples `z` in a reparameterized space. The target density lives on
`u = A * z + b` and the Jacobian enters as data:

    vector[D] u = A * z + b;
    target += log p(u) + log_abs_det_A;

so `log p_z(z) = log p_u(A z + b) + log|det A|`. Canonical bundles use `A = I`, `b = 0`.
`materialize_salted_frontier_bundle` writes the same program with an HMAC-salted affine map
`A = Q diag(s)`, `b` and its `log_abs_det_A`. Neither the salt nor any reference draw is written
to the bundle directory; the host keeps the returned `SaltedBundleReceipt` (with `salt_id`, a
public hash of the salt) to map submitted `z` draws back to `u`.

`bundle_log_density` is a NumPy mirror of every Stan program, used to check that `data.json`
reproduces the analytic target exactly without needing a Stan toolchain.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import gammaln, logsumexp

ROOT = Path(__file__).resolve().parent.parent
FRONTIER_STAN_DIR = ROOT / "models" / "frontier"
FRONTIER_PANEL_SEED = 3200
FRONTIER_STAN_CASE_IDS: tuple[str, ...] = (
    "exact_bimodal_2d",
    "exact_multimodal_4d",
    "exact_student_t_4d",
    "exact_funnel_10d",
    "ill_cond_gaussian_100d",
    "student_t_mix_10d",
)

_HEADER = """  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
"""
_PARAMS = """parameters {
  vector[D] z;
}
"""

_GAUSS_MIX = (
    "// Shared-covariance Gaussian mixture on u = A * z + b.\n"
    "data {\n" + _HEADER + """  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  cov_matrix[D] Sigma;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_normal_lpdf(u | mu[k], Sigma);
  }
  target += log_sum_exp(lps) + log_abs_det_A;
}
"""
)

_STUDENT_T = (
    "// Multivariate Student-t on u = A * z + b.\n"
    "data {\n" + _HEADER + """  real<lower=0> nu;
  vector[D] mu;
  cov_matrix[D] Sigma;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  target += multi_student_t_lpdf(u | nu, mu, Sigma) + log_abs_det_A;
}
"""
)

_FUNNEL = (
    "// Neal's funnel on u = A * z + b: u[1] ~ N(0, v_sd), u[2:D] | u[1] ~ N(0, exp(u[1] / 2)).\n"
    "data {\n" + _HEADER + """  real<lower=0> v_sd;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  target += normal_lpdf(u[1] | 0, v_sd) + normal_lpdf(u[2:D] | 0, exp(0.5 * u[1])) + log_abs_det_A;
}
"""
)

_GAUSS = (
    "// Ill-conditioned Gaussian on u = A * z + b (Cholesky factor of the covariance as data).\n"
    "data {\n" + _HEADER + """  vector[D] mu;
  cholesky_factor_cov[D] L;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  target += multi_normal_cholesky_lpdf(u | mu, L) + log_abs_det_A;
}
"""
)

_T_MIX = (
    "// Mixture of multivariate Student-t components on u = A * z + b.\n"
    "data {\n" + _HEADER + """  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  real<lower=0> nu;
  cov_matrix[D] Sigma;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_student_t_lpdf(u | nu, mu[k], Sigma);
  }
  target += log_sum_exp(lps) + log_abs_det_A;
}
"""
)

STAN_PROGRAMS: dict[str, str] = {
    "exact_bimodal_2d": _GAUSS_MIX,
    "exact_multimodal_4d": _GAUSS_MIX,
    "exact_student_t_4d": _STUDENT_T,
    "exact_funnel_10d": _FUNNEL,
    "ill_cond_gaussian_100d": _GAUSS,
    "student_t_mix_10d": _T_MIX,
}


def _canonical_target(case_id: str, panel_seed: int = FRONTIER_PANEL_SEED) -> Any:
    """The analytic target object exactly as the canonical Frontier panel constructs it."""
    from .manifests import IllConditionedGaussian100DTarget, StudentTMixture10DTarget
    from .panels import ExactFunnel10DTarget, ExactHeavyTailStudentT, ExactMultimodal4DTarget
    from .slice0 import ExactBimodalTarget

    if case_id == "exact_bimodal_2d":
        return ExactBimodalTarget()
    if case_id == "exact_multimodal_4d":
        return ExactMultimodal4DTarget()
    if case_id == "exact_student_t_4d":
        return ExactHeavyTailStudentT(dim=4, nu=1.5)
    if case_id == "exact_funnel_10d":
        return ExactFunnel10DTarget(dim=10, v_sd=3.0)
    if case_id == "ill_cond_gaussian_100d":
        return IllConditionedGaussian100DTarget(dim=100, cond_number=1e4, seed=panel_seed + 40)
    if case_id == "student_t_mix_10d":
        return StudentTMixture10DTarget(dim=10, nu=3.0)
    raise ValueError(f"unknown Frontier case {case_id!r}; expected one of {FRONTIER_STAN_CASE_IDS}")


def target_data(case_id: str, target: Any | None = None) -> dict[str, Any]:
    """Target-specific Stan data (without the affine block)."""
    t = _canonical_target(case_id) if target is None else target
    d = int(t.dim)
    if case_id == "exact_bimodal_2d":
        return {"K": 2, "mu": t.centers.tolist(), "log_w": [math.log(0.5)] * 2, "Sigma": np.asarray(t.cov).tolist()}
    if case_id == "exact_multimodal_4d":
        return {"K": 3, "mu": t.centers.tolist(), "log_w": t.log_weights.tolist(), "Sigma": (t.var * np.eye(d)).tolist()}
    if case_id == "exact_student_t_4d":
        return {"nu": float(t.nu), "mu": [0.0] * d, "Sigma": np.asarray(t.scale_mat).tolist()}
    if case_id == "exact_funnel_10d":
        return {"v_sd": float(t.v_sd)}
    if case_id == "ill_cond_gaussian_100d":
        return {"mu": t.mean.tolist(), "L": np.asarray(t.chol).tolist()}
    if case_id == "student_t_mix_10d":
        return {
            "K": 3,
            "mu": t.centers.tolist(),
            "log_w": t.log_weights.tolist(),
            "nu": float(t.nu),
            "Sigma": ((t.scale**2) * np.eye(d)).tolist(),
        }
    raise ValueError(f"unknown Frontier case {case_id!r}")


def bundle_data(case_id: str, A: np.ndarray, b: np.ndarray, log_abs_det_A: float, *, target: Any | None = None) -> dict[str, Any]:
    t = _canonical_target(case_id) if target is None else target
    d = int(t.dim)
    a = np.asarray(A, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if a.shape != (d, d) or bb.shape != (d,):
        raise ValueError(f"A {a.shape} / b {bb.shape} do not match D={d}")
    return {"D": d, "A": a.tolist(), "b": bb.tolist(), "log_abs_det_A": float(log_abs_det_A), **target_data(case_id, t)}


def _write_bundle(out_dir: Path, case_id: str, data: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.stan").write_text(STAN_PROGRAMS[case_id], encoding="utf-8")
    (out_dir / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return out_dir


def materialize_frontier_bundles(out_root: Path | str = FRONTIER_STAN_DIR) -> dict[str, Path]:
    """Write canonical (`A = I`, `b = 0`) bundles for all six cases under `out_root/<case_id>/`."""
    root = Path(out_root)
    out: dict[str, Path] = {}
    for cid in FRONTIER_STAN_CASE_IDS:
        t = _canonical_target(cid)
        d = int(t.dim)
        out[cid] = _write_bundle(root / cid, cid, bundle_data(cid, np.eye(d), np.zeros(d), 0.0, target=t))
    return out


def salt_id(salt: str | bytes) -> str:
    """Public 16-hex identifier of a salt (safe to log and to write next to results)."""
    raw = salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)
    return hashlib.sha256(b"apin:frontier-salt-id:" + raw).hexdigest()[:16]


def salted_affine(case_id: str, dim: int, salt: str | bytes, block_seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    """HMAC-SHA256 salted affine `(A = Q diag(s), b, log|det A|)` for one `(case, block)`."""
    raw = salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)
    if len(raw) < 16:
        raise ValueError("salt must be at least 16 bytes")
    digest = hmac.new(raw, f"apin:frontier-stan:{case_id}:{int(block_seed)}".encode("utf-8"), hashlib.sha256).digest()
    rng = np.random.default_rng(np.random.SeedSequence(int.from_bytes(digest, "little")))
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q *= np.sign(np.diag(r))[None, :]
    scales = np.exp(rng.uniform(math.log(0.5), math.log(2.0), size=dim))
    A = q * scales[None, :]
    b = rng.uniform(-2.0, 2.0, size=dim)
    return A, b, float(np.sum(np.log(scales)))


@dataclass(frozen=True)
class SaltedBundleReceipt:
    """Host-side record of one salted bundle. Holds no salt and no reference draws."""

    case_id: str
    block_seed: int
    salt_id: str
    out_dir: Path
    A: np.ndarray
    b: np.ndarray
    log_abs_det_A: float

    def z_to_u(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        return arr @ self.A.T + self.b[None, :] if arr.ndim == 2 else self.A @ arr + self.b


def materialize_salted_frontier_bundle(case_id: str, salt: str | bytes, block_seed: int, out_dir: Path | str) -> SaltedBundleReceipt:
    """Write `model.stan` + salted `data.json` to `out_dir`; never the salt or reference draws."""
    t = _canonical_target(case_id)
    d = int(t.dim)
    A, b, logdet = salted_affine(case_id, d, salt, block_seed)
    out = _write_bundle(Path(out_dir), case_id, bundle_data(case_id, A, b, logdet, target=t))
    return SaltedBundleReceipt(case_id, int(block_seed), salt_id(salt), out, A, b, logdet)


def load_bundle(bundle_dir: Path | str) -> tuple[str, dict[str, Any]]:
    p = Path(bundle_dir)
    return (p / "model.stan").read_text(encoding="utf-8"), json.loads((p / "data.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# NumPy mirror of the Stan programs
# ---------------------------------------------------------------------------


def _mvn_logpdf(u: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    chol = np.linalg.cholesky(sigma)
    diff = np.linalg.solve(chol, (u - mu[None, :]).T).T
    d = u.shape[1]
    return -0.5 * np.sum(diff * diff, axis=1) - np.sum(np.log(np.diag(chol))) - 0.5 * d * math.log(2.0 * math.pi)


def _mvt_logpdf(u: np.ndarray, nu: float, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    chol = np.linalg.cholesky(sigma)
    diff = np.linalg.solve(chol, (u - mu[None, :]).T).T
    d = u.shape[1]
    q = np.sum(diff * diff, axis=1)
    return (
        float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu))
        - 0.5 * d * math.log(nu * math.pi)
        - np.sum(np.log(np.diag(chol)))
        - 0.5 * (nu + d) * np.log1p(q / nu)
    )


def _lp_u(case_id: str, data: dict[str, Any], u: np.ndarray) -> np.ndarray:
    if case_id in ("exact_bimodal_2d", "exact_multimodal_4d"):
        mu, lw, sig = np.asarray(data["mu"]), np.asarray(data["log_w"]), np.asarray(data["Sigma"])
        return logsumexp(np.column_stack([lw[k] + _mvn_logpdf(u, mu[k], sig) for k in range(int(data["K"]))]), axis=1)
    if case_id == "exact_student_t_4d":
        return _mvt_logpdf(u, float(data["nu"]), np.asarray(data["mu"]), np.asarray(data["Sigma"]))
    if case_id == "exact_funnel_10d":
        v = u[:, 0]
        v_sd = float(data["v_sd"])
        lp_v = -0.5 * (v / v_sd) ** 2 - math.log(v_sd) - 0.5 * math.log(2.0 * math.pi)
        s = np.exp(0.5 * v)
        x = u[:, 1:]
        lp_x = np.sum(-0.5 * (x / s[:, None]) ** 2, axis=1) - x.shape[1] * (0.5 * v + 0.5 * math.log(2.0 * math.pi))
        return lp_v + lp_x
    if case_id == "ill_cond_gaussian_100d":
        L = np.asarray(data["L"])
        return _mvn_logpdf(u, np.asarray(data["mu"]), L @ L.T)
    if case_id == "student_t_mix_10d":
        mu, lw, sig = np.asarray(data["mu"]), np.asarray(data["log_w"]), np.asarray(data["Sigma"])
        nu = float(data["nu"])
        return logsumexp(np.column_stack([lw[k] + _mvt_logpdf(u, nu, mu[k], sig) for k in range(int(data["K"]))]), axis=1)
    raise ValueError(f"unknown Frontier case {case_id!r}")


def bundle_log_density(case_id: str, data: dict[str, Any], z: np.ndarray) -> np.ndarray:
    """`log p_u(A z + b) + log_abs_det_A` exactly as the Stan program computes it (batched)."""
    zz = np.atleast_2d(np.asarray(z, dtype=np.float64))
    A, b = np.asarray(data["A"]), np.asarray(data["b"])
    u = zz @ A.T + b[None, :]
    return _lp_u(case_id, data, u) + float(data["log_abs_det_A"])


def bundle_log_density_fn(case_id: str, data: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda z: bundle_log_density(case_id, data, z)


__all__ = [
    "FRONTIER_PANEL_SEED",
    "FRONTIER_STAN_CASE_IDS",
    "FRONTIER_STAN_DIR",
    "STAN_PROGRAMS",
    "SaltedBundleReceipt",
    "bundle_data",
    "bundle_log_density",
    "bundle_log_density_fn",
    "load_bundle",
    "materialize_frontier_bundles",
    "materialize_salted_frontier_bundle",
    "salt_id",
    "salted_affine",
    "target_data",
]
