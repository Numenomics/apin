"""Stan bundles (`model.stan` + `data.json`) for the analytic Frontier targets of every split.

Three disjoint Grade-A splits (`apin_eval/split_registry.json` keeps their families apart):

- `dev` (`FRONTIER_DEV_CASE_IDS`): the six canonical Frontier cases; checked in under
  `models/frontier/` and the only split the Generalist board (`panels.FRONTIER_CASE_IDS`) uses.
- `val` (`FRONTIER_VAL_CASE_IDS`) and `holdout` (`FRONTIER_HOLDOUT_CASE_IDS`): three cases each,
  never checked in. Their bundles are generated (salted) at run time from closed-form targets in
  `apin_eval.panels`; their constants come from each target's `export_data()`.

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
FRONTIER_DEV_CASE_IDS: tuple[str, ...] = (
    "exact_bimodal_2d",
    "exact_multimodal_4d",
    "exact_student_t_4d",
    "exact_funnel_10d",
    "ill_cond_gaussian_100d",
    "student_t_mix_10d",
)
FRONTIER_VAL_CASE_IDS: tuple[str, ...] = (
    "val_rotated_multidriver_funnel_16d",
    "val_twisted_banana_12d",
    "val_logistic_tail_bimodal_8d",
)
FRONTIER_HOLDOUT_CASE_IDS: tuple[str, ...] = (
    "holdout_crossed_hierarchy_20d",
    "holdout_skew_anisotropic_64d",
    "holdout_laplace_multimodal_10d",
)
FRONTIER_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "dev": FRONTIER_DEV_CASE_IDS,
    "val": FRONTIER_VAL_CASE_IDS,
    "holdout": FRONTIER_HOLDOUT_CASE_IDS,
}
FRONTIER_STAN_CASE_IDS: tuple[str, ...] = FRONTIER_DEV_CASE_IDS + FRONTIER_VAL_CASE_IDS + FRONTIER_HOLDOUT_CASE_IDS
_SPLIT_OF: dict[str, str] = {c: s for s, ids in FRONTIER_BY_SPLIT.items() for c in ids}


def split_of_case(case_id: str) -> str:
    """`dev`, `val` or `holdout` for a Frontier Stan case."""
    try:
        return _SPLIT_OF[case_id]
    except KeyError:
        raise ValueError(f"unknown Frontier case {case_id!r}; expected one of {FRONTIER_STAN_CASE_IDS}") from None


def cases_for_split(split: str) -> tuple[str, ...]:
    if split not in FRONTIER_BY_SPLIT:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(FRONTIER_BY_SPLIT)}")
    return FRONTIER_BY_SPLIT[split]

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

_MULTIDRIVER = (
    "// Two rotated funnels on u = A * z + b; w = Q' u: w[1], w[2] drivers, w[3:9] | w[1], w[10:16] | w[2].\n"
    "data {\n" + _HEADER + """  real<lower=0> sigma_t;
  matrix[D, D] Qval;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[D] w = Qval' * u;
  target += normal_lpdf(w[1] | 0, sigma_t) + normal_lpdf(w[2] | 0, sigma_t)
            + normal_lpdf(w[3:9] | 0, exp(0.5 * w[1])) + normal_lpdf(w[10:16] | 0, exp(0.5 * w[2]))
            + log_abs_det_A;
}
"""
)

_BANANA = (
    "// Rotated Rosenbrock/Haario banana on u = A * z + b; w = Q' u (banana_b is the twist, b the affine shift).\n"
    "data {\n" + _HEADER + """  real<lower=0> s1;
  real<lower=0> s2;
  real banana_b;
  vector[D - 2] s_rest;
  matrix[D, D] Qval;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[D] w = Qval' * u;
  target += normal_lpdf(w[1] | 0, s1) + normal_lpdf(w[2] | banana_b * (square(w[1]) - square(s1)), s2)
            + normal_lpdf(w[3:D] | 0, s_rest) + log_abs_det_A;
}
"""
)

_LOGISTIC_MIX = (
    "// Product-logistic mixture on u = A * z + b; w = Q' u.\n"
    "data {\n" + _HEADER + """  int<lower=1> K;
  matrix[K, D] mu;
  vector[K] log_w;
  vector<lower=0>[D] s;
  vector[D] log_s;
  matrix[D, D] Qval;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[D] w = Qval' * u;
  vector[K] lps;
  for (k in 1:K) {
    vector[D] t = (w - mu[k]') ./ s;
    lps[k] = log_w[k] - sum(log_s) + sum(-t - 2 * log1p_exp(-t));
  }
  target += log_sum_exp(lps) + log_abs_det_A;
}
"""
)

_CROSSED = (
    "// Crossed scale hierarchy on u = A * z + b; w = Q' u: drivers v = w[1:NV], effects w[NV+1:D] ~ N(0, exp(Lambda v)).\n"
    "data {\n" + _HEADER + """  int<lower=1> NV;
  int<lower=1> NE;
  vector<lower=0>[NV] sigma_v;
  matrix[NE, NV] Lambda;
  matrix[D, D] Qval;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[D] w = Qval' * u;
  vector[NV] v = w[1:NV];
  vector[NE] eta = Lambda * v;
  target += normal_lpdf(v | 0, sigma_v) + normal_lpdf(w[(NV + 1):D] | 0, exp(0.5 * eta)) + log_abs_det_A;
}
"""
)

# `log Phi(x)` with an exact autodiff gradient: `std_normal_lcdf`'s hand-coded derivative is a
# rational approximation (~1e-5 relative), which fails the 1e-7 JAX parity gate. Below x = -30 an
# 8th-order asymptotic series keeps the value finite (truncation error ~1e-12 at the switch).
LOG_PHI_SWITCH = -30.0
_SKEW = (
    "// Azzalini skew-normal on u = A * z + b: 2 phi(y) Phi(alpha' y) / |L|, y = Linv * u.\n"
    """functions {
  real log_Phi_exact(real x) {
    if (x > -30) {
      return log(Phi(x));
    }
    real x2 = square(x);
    return -0.5 * x2 - log(-x) - 0.5 * log(2 * pi())
           + log1p(-1 / x2 + 3 / square(x2) - 15 / (x2 * square(x2)) + 105 / square(square(x2)));
  }
}
"""
    "data {\n" + _HEADER + """  vector[D] alpha;
  matrix[D, D] Linv;
  real logdet_L;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[D] y = Linv * u;
  target += log2() + std_normal_lpdf(y) - logdet_L + log_Phi_exact(dot_product(alpha, y)) + log_abs_det_A;
}
"""
)

_BETA_LOGIT_MIX = (
    "// Logit-Beta (generalized logistic) product mixture on u = A * z + b; w = Q' u. C-infinity, no cusp.\n"
    "data {\n" + _HEADER + """  int<lower=1> K;
  matrix[K, D] mu;
  vector[K] log_w;
  vector<lower=0>[D] s;
  vector<lower=0>[D] p_shape;
  vector<lower=0>[D] q_shape;
  vector[D] const_j;
  matrix[D, D] Qval;
}
""" + _PARAMS + """model {
  vector[D] u = A * z + b;
  vector[D] w = Qval' * u;
  vector[K] lps;
  for (k in 1:K) {
    vector[D] t = (w - mu[k]') ./ s;
    lps[k] = log_w[k] + sum(const_j - p_shape .* log1p_exp(-t) - q_shape .* log1p_exp(t));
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
    "val_rotated_multidriver_funnel_16d": _MULTIDRIVER,
    "val_twisted_banana_12d": _BANANA,
    "val_logistic_tail_bimodal_8d": _LOGISTIC_MIX,
    "holdout_crossed_hierarchy_20d": _CROSSED,
    "holdout_skew_anisotropic_64d": _SKEW,
    "holdout_laplace_multimodal_10d": _BETA_LOGIT_MIX,
}
STAN_SOURCES = STAN_PROGRAMS


def _canonical_target(case_id: str, panel_seed: int = FRONTIER_PANEL_SEED) -> Any:
    """The analytic target object exactly as the canonical Frontier panel constructs it."""
    from .manifests import IllConditionedGaussian100DTarget, StudentTMixture10DTarget
    from .panels import (
        BetaLogitMultimodal10DTarget,
        CrossedHierarchy20DTarget,
        ExactFunnel10DTarget,
        ExactHeavyTailStudentT,
        ExactMultimodal4DTarget,
        LogisticBimodal8DTarget,
        RotatedBanana12DTarget,
        RotatedMultiDriverFunnel16DTarget,
        SkewNormal64DTarget,
    )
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
    split_targets = {
        "val_rotated_multidriver_funnel_16d": RotatedMultiDriverFunnel16DTarget,
        "val_twisted_banana_12d": RotatedBanana12DTarget,
        "val_logistic_tail_bimodal_8d": LogisticBimodal8DTarget,
        "holdout_crossed_hierarchy_20d": CrossedHierarchy20DTarget,
        "holdout_skew_anisotropic_64d": SkewNormal64DTarget,
        "holdout_laplace_multimodal_10d": BetaLogitMultimodal10DTarget,
    }
    if case_id in split_targets:
        return split_targets[case_id]()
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
    if case_id in FRONTIER_VAL_CASE_IDS + FRONTIER_HOLDOUT_CASE_IDS:
        return dict(t.export_data())  # single source of truth: panel == Stan == JAX constants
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


def materialize_frontier_bundles(out_root: Path | str = FRONTIER_STAN_DIR, *, split: str | None = "dev") -> dict[str, Path]:
    """Write canonical (`A = I`, `b = 0`) bundles for one split (`None`: all) under `out_root/<case_id>/`.

    The default stays `dev`: only the six dev bundles are checked in under `models/frontier/`.
    """
    root = Path(out_root)
    out: dict[str, Path] = {}
    for cid in FRONTIER_STAN_CASE_IDS if split is None else cases_for_split(split):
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


def _softplus(t: np.ndarray) -> np.ndarray:
    return np.maximum(t, 0.0) + np.log1p(np.exp(-np.abs(t)))


def log_phi_piecewise(x: np.ndarray) -> np.ndarray:
    """NumPy twin of the Stan `log_Phi_exact` function in the skew-normal bundle."""
    from scipy.special import ndtr

    x = np.asarray(x, dtype=np.float64)
    big = x > LOG_PHI_SWITCH
    xb = np.where(big, x, 0.0)
    xs = np.where(big, LOG_PHI_SWITCH - 1.0, x)
    x2 = xs * xs
    tail = -0.5 * x2 - np.log(-xs) - 0.5 * math.log(2.0 * math.pi) + np.log1p(-1 / x2 + 3 / x2**2 - 15 / x2**3 + 105 / x2**4)
    with np.errstate(divide="ignore"):
        return np.where(big, np.log(ndtr(xb)), tail)


def _lp_u_split(case_id: str, data: dict[str, Any], u: np.ndarray) -> np.ndarray:
    """NumPy mirror of the val / holdout Stan programs (row-form `w = u Q`)."""
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    d = u.shape[1]
    if case_id == "holdout_skew_anisotropic_64d":
        y = u @ np.asarray(data["Linv"]).T
        return math.log(2.0) - d * half_log_2pi - 0.5 * np.sum(y * y, axis=1) - float(data["logdet_L"]) + log_phi_piecewise(y @ np.asarray(data["alpha"]))
    w = u @ np.asarray(data["Qval"])
    if case_id == "val_rotated_multidriver_funnel_16d":
        st = float(data["sigma_t"])
        lp = np.zeros(len(w))
        for k, (lo, hi) in enumerate(((2, 9), (9, 16))):
            t = w[:, k]
            lp += -0.5 * (t / st) ** 2 - math.log(st) - half_log_2pi
            lp += -(hi - lo) * (half_log_2pi + 0.5 * t) - 0.5 * np.exp(-t) * np.sum(w[:, lo:hi] ** 2, axis=1)
        return lp
    if case_id == "val_twisted_banana_12d":
        s1, s2, bb = float(data["s1"]), float(data["s2"]), float(data["banana_b"])
        sr = np.asarray(data["s_rest"])
        r = w[:, 1] - bb * (w[:, 0] ** 2 - s1**2)
        return (
            -math.log(s1) - math.log(s2) - float(np.sum(np.log(sr))) - d * half_log_2pi
            - 0.5 * (w[:, 0] / s1) ** 2 - 0.5 * (r / s2) ** 2 - 0.5 * np.sum((w[:, 2:] / sr) ** 2, axis=1)
        )
    if case_id == "val_logistic_tail_bimodal_8d":
        t = (w[:, None, :] - np.asarray(data["mu"])[None]) / np.asarray(data["s"])[None, None, :]
        lps = np.asarray(data["log_w"])[None, :] - float(np.sum(data["log_s"])) + np.sum(-t - 2.0 * _softplus(-t), axis=2)
        return logsumexp(lps, axis=1)
    if case_id == "holdout_crossed_hierarchy_20d":
        nv = int(data["NV"])
        sv = np.asarray(data["sigma_v"])
        v, eff = w[:, :nv], w[:, nv:]
        eta = v @ np.asarray(data["Lambda"]).T
        return (
            -float(np.sum(np.log(sv))) - d * half_log_2pi - 0.5 * np.sum((v / sv) ** 2, axis=1)
            - 0.5 * np.sum(eta, axis=1) - 0.5 * np.sum(np.exp(-eta) * eff**2, axis=1)
        )
    if case_id == "holdout_laplace_multimodal_10d":
        t = (w[:, None, :] - np.asarray(data["mu"])[None]) / np.asarray(data["s"])[None, None, :]
        p, q = np.asarray(data["p_shape"]), np.asarray(data["q_shape"])
        lps = np.asarray(data["log_w"])[None, :] + np.sum(np.asarray(data["const_j"]) - p * _softplus(-t) - q * _softplus(t), axis=2)
        return logsumexp(lps, axis=1)
    raise ValueError(f"unknown Frontier case {case_id!r}")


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
    if case_id in _SPLIT_OF:
        return _lp_u_split(case_id, data, u)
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
    "FRONTIER_BY_SPLIT",
    "FRONTIER_DEV_CASE_IDS",
    "FRONTIER_HOLDOUT_CASE_IDS",
    "FRONTIER_PANEL_SEED",
    "FRONTIER_STAN_CASE_IDS",
    "FRONTIER_STAN_DIR",
    "FRONTIER_VAL_CASE_IDS",
    "STAN_PROGRAMS",
    "STAN_SOURCES",
    "SaltedBundleReceipt",
    "bundle_data",
    "bundle_log_density",
    "bundle_log_density_fn",
    "cases_for_split",
    "load_bundle",
    "log_phi_piecewise",
    "materialize_frontier_bundles",
    "materialize_salted_frontier_bundle",
    "salt_id",
    "salted_affine",
    "split_of_case",
    "target_data",
]
