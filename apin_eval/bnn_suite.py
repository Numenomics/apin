"""Bayesian-neural-network regression tasks from two MCMC-for-BNN papers.

- Wiese et al. (2023), "Towards Efficient MCMC Sampling in Bayesian Neural Networks by
  Exploiting Symmetry" (arXiv 2304.02902): 9 datasets x 2 tanh networks. `f1` has one hidden
  layer of 3 units, `f2` three hidden layers of 16. `y ~ N(f(x), sigma)`, weights `~ N(0, 1)`,
  `sigma ~ HalfNormal(1)` (a prior on the standard deviation, as in the authors' code; the
  paper's text puts it on the variance).
- Izmailov et al. (2021), "What Are Bayesian Neural Network Posteriors Really Like?"
  (arXiv 2104.14421): UCI regression with one hidden layer of 50 ReLU units and two outputs
  `(mean, softplus^-1(sd))`, weights `~ N(0, 1/10)`.

Everything a task needs is behind `get_bnn_target(case_id)`: NumPy log density and gradient,
the predictive map, its equioutput symmetries, and scores. Stan and JAX versions of the same
density come from `materialize_salted_bnn_bundle` and `bnn_jax_lp_u`.

Splits are ours (fixed, hash-ordered), so scores are not split-identical to either paper.
Not included: Boston housing (withdrawn by its maintainers for a racist feature), naval
(11,934 rows), and the CIFAR/IMDB networks, which took 512 TPUs.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bnn_metrics import gaussian_scores
from .frontier_stan import SaltedBundleReceipt, salt_id, salted_affine

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "models" / "bnn" / "regression_data.npz"
DATA_SHA256 = "c42eccf338894738d22251c17974e1a8a33faa224e282f7e771aa7b5dece923d"
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

WIESE_DATASETS: tuple[str, ...] = (
    "sinusoidal", "izmailov", "regression2d", "airfoil", "concrete", "diabetes", "energy", "forest_fire", "yacht",
)
IZMAILOV_DATASETS: tuple[str, ...] = ("concrete", "energy", "yacht")


@dataclass(frozen=True)
class Architecture:
    hidden: tuple[int, ...]
    activation: str  # "tanh" | "relu"
    heteroscedastic: bool
    prior_var: float
    test_fraction: float


ARCHITECTURES: dict[str, Architecture] = {
    "tanh3": Architecture((3,), "tanh", False, 1.0, 0.2),
    "tanh16x3": Architecture((16, 16, 16), "tanh", False, 1.0, 0.2),
    "relu50": Architecture((50,), "relu", True, 0.1, 0.1),
}

BNN_SMALL_CASE_IDS: tuple[str, ...] = tuple(f"bnn_{d}_tanh3" for d in WIESE_DATASETS)
BNN_DEEP_CASE_IDS: tuple[str, ...] = tuple(f"bnn_{d}_tanh16x3" for d in WIESE_DATASETS)
BNN_WIDE_CASE_IDS: tuple[str, ...] = tuple(f"bnn_{d}_relu50" for d in IZMAILOV_DATASETS)
BNN_CASE_IDS: tuple[str, ...] = BNN_SMALL_CASE_IDS + BNN_DEEP_CASE_IDS + BNN_WIDE_CASE_IDS
# Split `applied_bnn`: the cases with a certified reference (`scripts/build_bnn_references.py`). For the
# others, independent tempered runs disagree on the evidence, so they have predictive scores only.
BNN_REFERENCED_CASE_IDS: tuple[str, ...] = ("bnn_sinusoidal_tanh3", "bnn_forest_fire_tanh3", "bnn_diabetes_tanh3")


@functools.cache
def _raw_data() -> dict[str, np.ndarray]:
    blob = DATA_PATH.read_bytes()
    got = hashlib.sha256(blob).hexdigest()
    if got != DATA_SHA256:
        raise ValueError(f"{DATA_PATH} has sha256 {got}, expected {DATA_SHA256}")
    with np.load(DATA_PATH) as npz:
        return {k: np.asarray(npz[k], dtype=np.float64) for k in npz.files}


def load_dataset(name: str, test_fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(x_train, y_train, x_test, y_test)`, standardised by the training rows only."""
    raw = _raw_data()[name].copy()
    if name == "forest_fire":
        raw[:, -1] = np.log1p(raw[:, -1])  # burned area, as in Wiese et al.
    n = len(raw)
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"{name}:{i}".encode()).digest())
    n_test = n - int((1.0 - test_fraction) * n)
    train, test = raw[order[n_test:]], raw[order[:n_test]]
    mean, sd = train.mean(axis=0), train.std(axis=0)
    train, test = (train - mean) / sd, (test - mean) / sd
    return train[:, :-1], train[:, -1], test[:, :-1], test[:, -1]


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


class MlpRegressionPosterior:
    """Posterior over the weights of one MLP. `u = (W_1, b_1, ..., W_L, b_L[, log sigma])`, `W` row-major `(out, in)`."""

    PRED_N = 40
    is_bnn = True

    def __init__(self, case_id: str) -> None:
        dataset, arch = case_id.removeprefix("bnn_").rsplit("_", 1)
        self.case_id = case_id
        self.arch = ARCHITECTURES[arch]
        self.x_train, self.y_train, self.x_test, self.y_test = load_dataset(dataset, self.arch.test_fraction)
        n_out = 2 if self.arch.heteroscedastic else 1
        self.widths = (self.x_train.shape[1], *self.arch.hidden, n_out)
        self.layers: list[tuple[slice, slice, int, int]] = []
        at = 0
        for n_in, n_o in zip(self.widths[:-1], self.widths[1:]):
            self.layers.append((slice(at, at + n_o * n_in), slice(at + n_o * n_in, at + n_o * (n_in + 1)), n_o, n_in))
            at += n_o * (n_in + 1)
        self.n_weights = at
        self.dim = at + (0 if self.arch.heteroscedastic else 1)

    # -- density ---------------------------------------------------------------------------

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(u, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        grad = np.zeros(self.dim)
        w, var = x[: self.n_weights], self.arch.prior_var
        lp = -0.5 * float(w @ w) / var - self.n_weights * (HALF_LOG_2PI + 0.5 * math.log(var))
        grad[: self.n_weights] = -w / var

        acts, h = [self.x_train], self.x_train
        for k, (ws, bs, n_o, n_i) in enumerate(self.layers):
            h = h @ x[ws].reshape(n_o, n_i).T + x[bs]
            if k + 1 < len(self.layers):
                h = np.tanh(h) if self.arch.activation == "tanh" else np.maximum(h, 0.0)
                acts.append(h)
        resid = self.y_train - h[:, 0]
        g = np.empty_like(h)
        if self.arch.heteroscedastic:
            sd = _softplus(h[:, 1])
            lp += float(np.sum(-0.5 * (resid / sd) ** 2 - np.log(sd))) - len(resid) * HALF_LOG_2PI
            g[:, 0] = resid / sd**2
            g[:, 1] = (resid**2 / sd**3 - 1.0 / sd) * np.exp(-np.logaddexp(0.0, -h[:, 1]))
        else:
            ls = float(x[-1])
            prec, sse = math.exp(-2.0 * ls), float(resid @ resid)
            lp += -0.5 * sse * prec - len(resid) * (ls + HALF_LOG_2PI)
            lp += math.log(2.0) - HALF_LOG_2PI - 0.5 * math.exp(2.0 * ls) + ls
            grad[-1] = sse * prec - len(resid) - math.exp(2.0 * ls) + 1.0
            g[:, 0] = resid * prec
        for k in range(len(self.layers) - 1, -1, -1):
            ws, bs, n_o, n_i = self.layers[k]
            grad[ws] += (g.T @ acts[k]).reshape(-1)
            grad[bs] += g.sum(axis=0)
            if k:
                a = acts[k]
                g = (g @ x[ws].reshape(n_o, n_i)) * (1.0 - a * a if self.arch.activation == "tanh" else a > 0.0)
        return float(lp), grad

    def log_density(self, u: np.ndarray) -> float:
        return self.log_density_gradient(u)[0]

    # -- predictive map --------------------------------------------------------------------

    def forward(self, u_draws: np.ndarray, x_pts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Predictive `(mean, sd)`, each `(..., n_pts)`, for draws `(..., dim)`."""
        pts = self.x_test if x_pts is None else np.asarray(x_pts, dtype=np.float64)
        arr = np.asarray(u_draws, dtype=np.float64)
        flat = arr.reshape(-1, self.dim)
        h = np.broadcast_to(pts, (len(flat), *pts.shape))
        for k, (ws, bs, n_o, n_i) in enumerate(self.layers):
            h = h @ flat[:, ws].reshape(-1, n_o, n_i).transpose(0, 2, 1) + flat[:, None, bs]
            if k + 1 < len(self.layers):
                h = np.tanh(h) if self.arch.activation == "tanh" else np.maximum(h, 0.0)
        mu = h[..., 0]
        sd = _softplus(h[..., 1]) if self.arch.heteroscedastic else np.broadcast_to(np.exp(flat[:, -1:]), mu.shape)
        shape = (*arr.shape[:-1], len(pts))
        return mu.reshape(shape), sd.reshape(shape)

    def forward_functional(self, u_draws: np.ndarray) -> np.ndarray:
        """Predictive means at the first (up to) 40 test points and the log noise scale (its mean over the
        points if the network predicts it). Equal for equioutput weights."""
        mu, sd = self.forward(u_draws, self.x_test[: self.PRED_N])
        return np.concatenate([mu, np.log(sd).mean(axis=-1, keepdims=True)], axis=-1)

    # The referee scores this space; for regression it needs no further transform.
    forward_predictive = forward_functional

    def predictive_summary(self, u_draws: np.ndarray, *, wall_seconds: float | None = None) -> dict[str, float]:
        from .friends_targets import _attach_predictive_efficiency

        arr = np.asarray(u_draws, dtype=np.float64).reshape(-1, self.dim)
        if not len(arr):
            empty = {"elpd": -math.inf, "mean_nll": math.inf, "rmse": math.inf, "ece": 1.0, "coverage90": 0.0}
            return _attach_predictive_efficiency(empty, self.null_predictive_baselines(), wall_seconds)
        out = gaussian_scores(self.y_test, *self.forward(arr))
        return _attach_predictive_efficiency(out, self.null_predictive_baselines(), wall_seconds)

    def null_predictive_baselines(self) -> dict[str, float]:
        """`N(0, 1)`: the training marginal in standardised units."""
        one = np.zeros((1, len(self.y_test)))
        s = gaussian_scores(self.y_test, one, one + 1.0)
        return {"null_mean_nll": s["mean_nll"], "null_rmse": s["rmse"], "null_ece": s["ece"]}

    # -- symmetry --------------------------------------------------------------------------

    @property
    def log_symmetry_order(self) -> float:
        """Log size of the equioutput group: `prod M_l! 2^M_l` for tanh, `prod M_l!` for ReLU."""
        per_unit = math.log(2.0) if self.arch.activation == "tanh" else 0.0
        return sum(math.lgamma(m + 1) + m * per_unit for m in self.arch.hidden)

    def random_symmetry(self, u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """`u` moved by a random element of the equioutput group (same density, same function)."""
        out = np.array(u, dtype=np.float64)
        for k, m in enumerate(self.arch.hidden):
            perm = rng.permutation(m)
            sign = rng.choice([-1.0, 1.0], size=m) if self.arch.activation == "tanh" else np.ones(m)
            ws, bs, n_o, n_i = self.layers[k]
            vs, _, v_o, v_i = self.layers[k + 1]
            out[ws] = (out[ws].reshape(n_o, n_i)[perm] * sign[:, None]).reshape(-1)
            out[bs] = out[bs][perm] * sign
            out[vs] = (out[vs].reshape(v_o, v_i)[:, perm] * sign).reshape(-1)
        return out

    def export_data(self) -> dict[str, Any]:
        return {
            "N_train": len(self.y_train),
            "D_in": self.widths[0],
            **{f"H{k + 1}": m for k, m in enumerate(self.arch.hidden)},
            "prior_sd": math.sqrt(self.arch.prior_var),
            "X_train": self.x_train.tolist(),
            "y_train": self.y_train.tolist(),
        }


# -- Stan ----------------------------------------------------------------------------------


def bnn_stan_program(arch: Architecture) -> str:
    """The textbook Stan program for one architecture on `u = A * z + b`."""
    depth = len(arch.hidden)
    hs = [f"H{k + 1}" for k in range(depth)]
    n_out = 2 if arch.heteroscedastic else 1
    sizes = list(zip(["D_in", *hs], [*hs, str(n_out)]))
    decl, fwd, prior, at, h = [], [], [], "0", "X_train"
    for k, (n_i, n_o) in enumerate(sizes, 1):
        last = k == len(sizes)
        decl.append(f"  int o{k} = {at};")
        prior.append(f"  target += normal_lpdf(w{k} | 0.0, prior_sd) + normal_lpdf(b{k} | 0.0, prior_sd);")
        if last and n_out == 1:
            fwd += [
                f"  vector[{n_i}] w{k} = u[(o{k} + 1):(o{k} + {n_i})];",
                f"  real b{k} = u[o{k} + {n_i} + 1];",
                f"  vector[N_train] mu = {h} * w{k} + b{k};",
            ]
            at = f"o{k} + {n_i} + 1"
            continue
        fwd += [
            f"  vector[{n_o} * {n_i}] w{k} = u[(o{k} + 1):(o{k} + {n_o} * {n_i})];",
            f"  vector[{n_o}] b{k} = u[(o{k} + {n_o} * {n_i} + 1):(o{k} + {n_o} * {n_i} + {n_o})];",
            f"  matrix[{n_i}, {n_o}] W{k}_T = to_matrix(w{k}, {n_i}, {n_o});",
        ]
        eta = f"{h} * W{k}_T + rep_matrix(b{k}', N_train)"
        if last:
            fwd.append(f"  matrix[N_train, {n_o}] out = {eta};")
        else:
            act = f"tanh({eta})" if arch.activation == "tanh" else f"fmax({eta}, 0.0)"
            fwd.append(f"  matrix[N_train, {n_o}] h{k} = {act};")
            h = f"h{k}"
        at = f"o{k} + {n_o} * {n_i} + {n_o}"
    if arch.heteroscedastic:
        like = ["  target += normal_lpdf(y_train | out[, 1], log1p_exp(out[, 2]));"]
    else:
        fwd.append(f"  real log_sigma = u[{at} + 1];")
        like = [
            "  target += normal_lpdf(exp(log_sigma) | 0.0, 1.0) + log(2.0) + log_sigma;",
            "  target += normal_lpdf(y_train | mu, exp(log_sigma));",
        ]
    noise = "softplus noise head" if arch.heteroscedastic else "homoscedastic noise"
    widths = " -> ".join(["D_in", *map(str, arch.hidden), str(n_out)])
    return "\n".join(
        [
            f"// BNN regression: {widths} {arch.activation} MLP, {noise}, on u = A * z + b.",
            "data {",
            "  int<lower=1> D;",
            "  matrix[D, D] A;",
            "  vector[D] b;",
            "  real log_abs_det_A;",
            "  int<lower=1> N_train;",
            "  int<lower=1> D_in;",
            *[f"  int<lower=1> {m};" for m in hs],
            "  real<lower=0> prior_sd;",
            "  matrix[N_train, D_in] X_train;",
            "  vector[N_train] y_train;",
            "}",
            "parameters {",
            "  vector[D] z;",
            "}",
            "model {",
            "  vector[D] u = A * z + b;",
            *decl,
            *fwd,
            *prior,
            *like,
            "  target += log_abs_det_A;",
            "}",
            "",
        ]
    )


# -- JAX -----------------------------------------------------------------------------------


def bnn_jax_lp_u(case_id: str, data: dict[str, Any], jnp: Any) -> Callable[[Any], Any]:
    """`log p(u)` in JAX, up to nothing: same constants as the NumPy and Stan versions."""
    t = get_bnn_target(case_id)
    x_train, y_train = jnp.asarray(data["X_train"]), jnp.asarray(data["y_train"])
    n, var = len(data["y_train"]), t.arch.prior_var

    def lp_u(u: Any) -> Any:
        w = u[: t.n_weights]
        lp = -0.5 * jnp.sum(w * w) / var - t.n_weights * (HALF_LOG_2PI + 0.5 * math.log(var))
        h = x_train
        for k, (ws, bs, n_o, n_i) in enumerate(t.layers):
            h = h @ u[ws].reshape(n_o, n_i).T + u[bs]
            if k + 1 < len(t.layers):
                h = jnp.tanh(h) if t.arch.activation == "tanh" else jnp.maximum(h, 0.0)
        resid = y_train - h[:, 0]
        if t.arch.heteroscedastic:
            sd = jnp.logaddexp(0.0, h[:, 1])
            return lp + jnp.sum(-0.5 * (resid / sd) ** 2 - jnp.log(sd)) - n * HALF_LOG_2PI
        ls = u[-1]
        lp += math.log(2.0) - HALF_LOG_2PI - 0.5 * jnp.exp(2.0 * ls) + ls
        return lp - 0.5 * jnp.sum(resid**2) * jnp.exp(-2.0 * ls) - n * (ls + HALF_LOG_2PI)

    return lp_u


# -- registry ------------------------------------------------------------------------------


@functools.cache
def get_bnn_target(case_id: str) -> MlpRegressionPosterior:
    if case_id not in BNN_CASE_IDS:
        raise ValueError(f"unknown BNN case {case_id!r}; expected one of {BNN_CASE_IDS}")
    return MlpRegressionPosterior(case_id)


def is_bnn_suite_case(case_id: str) -> bool:
    return case_id in BNN_CASE_IDS


def bnn_bundle_data(case_id: str, a: np.ndarray, b: np.ndarray, log_abs_det: float) -> dict[str, Any]:
    t = get_bnn_target(case_id)
    return {"D": t.dim, "A": np.asarray(a).tolist(), "b": np.asarray(b).tolist(), "log_abs_det_A": float(log_abs_det), **t.export_data()}


def bnn_bundle_log_density(case_id: str, data: dict[str, Any], z: np.ndarray) -> np.ndarray:
    """`log p_u(A z + b) + log_abs_det_A`, the NumPy twin of the bundle."""
    t = get_bnn_target(case_id)
    u = np.atleast_2d(np.asarray(z, dtype=np.float64)) @ np.asarray(data["A"]).T + np.asarray(data["b"])
    return np.array([t.log_density(row) for row in u]) + float(data["log_abs_det_A"])


def materialize_salted_bnn_bundle(case_id: str, salt: str | bytes, block_seed: int, out_dir: Path | str) -> SaltedBundleReceipt:
    t = get_bnn_target(case_id)
    a, b, logdet = salted_affine(case_id, t.dim, salt, block_seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.stan").write_text(bnn_stan_program(t.arch), encoding="utf-8")
    (out / "data.json").write_text(json.dumps(bnn_bundle_data(case_id, a, b, logdet), separators=(",", ":")) + "\n", encoding="utf-8")
    return SaltedBundleReceipt(case_id, int(block_seed), salt_id(salt), out, a, b, logdet)
