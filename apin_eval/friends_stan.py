"""Salted Stan bundles (`model.stan` + `data.json`) for the 7 Friends Benchmark targets (`applied` split).

Reuses `salted_affine`, `SaltedBundleReceipt`, and `salt_id` from `apin_eval.frontier_stan`, so
every Friends case materializes `(model.stan, data.json)` with:

    vector[D] u = A * z + b;
    target += log p_u(u) + log_abs_det_A;

Every Stan program is C-infinity smooth everywhere and matches both `apin_eval.friends_targets`
(NumPy) and `apin_eval.baselines._jax_lane.jax_bundle_logp` (JAX FP64) to machine precision with
`propto=False`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .friends_targets import FRIENDS_CASE_IDS, get_friends_target
from .frontier_stan import (
    SaltedBundleReceipt,
    load_bundle,
    salt_id,
    salted_affine,
)

ROOT = Path(__file__).resolve().parent.parent
FRIENDS_STAN_DIR = ROOT / "models" / "friends"

_HEADER = """  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
"""
_PARAMS = """parameters {
  vector[D] z;
}
"""

_FEW_GROUP = (
    "// Friends Benchmark: Few-group multilevel normal (J=4, dim=6) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> J;
  vector<lower=0>[J] n_j;
  vector[J] y_bar;
  real<lower=0> sigma_y;
  real<lower=0> sigma_mu;
  real<lower=0> sigma_tau;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real mu = u[1];
  real log_tau = u[2];
  vector[J] theta = u[3:(2 + J)];
  real tau = exp(log_tau);
  real inv_tau2 = exp(-2.0 * log_tau);
  real half_log_2pi = 0.5 * log(2.0 * pi());
  vector[J] diff = theta - mu;
  target += normal_lpdf(mu | 0.0, sigma_mu)
          + normal_lpdf(tau | 0.0, sigma_tau) + log2() + log_tau
          - 0.5 * dot_self(diff) * inv_tau2 - J * (log_tau + half_log_2pi)
          - 0.5 * dot_product(n_j, square(theta - y_bar)) / square(sigma_y)
          + log_abs_det_A;
}
"""
)

_ORDINAL = (
    "// Friends Benchmark: Crossed multilevel cumulative-logit ordinal (J=5, M=6, K=4, dim=17) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N;
  int<lower=1> n_subj;
  int<lower=1> n_item;
  int<lower=2> n_cat;
  array[N] int<lower=1, upper=n_subj> subj_idx;
  array[N] int<lower=1, upper=n_item> item_idx;
  vector[N] x_cov;
  array[N] int<lower=0, upper=n_cat - 1> y;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real k1 = u[1];
  real d2 = u[2];
  real d3 = u[3];
  real e2 = exp(d2);
  real e3 = exp(d3);
  real k2 = k1 + e2;
  real k3 = k2 + e3;
  real beta = u[4];
  real log_tu = u[5];
  vector[n_subj] u_eff = u[6:(5 + n_subj)];
  real log_tv = u[6 + n_subj];
  vector[n_item] v_eff = u[(7 + n_subj):(6 + n_subj + n_item)];

  real tu = exp(log_tu);
  real inv_tu2 = exp(-2.0 * log_tu);
  real tv = exp(log_tv);
  real inv_tv2 = exp(-2.0 * log_tv);

  target += d2 + d3
          + normal_lpdf(k1 | 0.0, 2.5) + normal_lpdf(k2 | 0.0, 2.5) + normal_lpdf(k3 | 0.0, 2.5)
          + normal_lpdf(beta | 0.0, 2.0)
          + normal_lpdf(tu | 0.0, 1.0) + log2() + log_tu
          - 0.5 * dot_self(u_eff) * inv_tu2 - n_subj * (log_tu + half_log_2pi)
          + normal_lpdf(tv | 0.0, 1.0) + log2() + log_tv
          - 0.5 * dot_self(v_eff) * inv_tv2 - n_item * (log_tv + half_log_2pi);

  real l1m_e2 = log1m_exp(-e2);
  real l1m_e3 = log1m_exp(-e3);
  for (i in 1:N) {
    real eta = u_eff[subj_idx[i]] + v_eff[item_idx[i]] + beta * x_cov[i];
    int cat = y[i];
    if (cat == 0) {
      target += -log1p_exp(-(k1 - eta));
    } else if (cat == n_cat - 1) {
      target += -log1p_exp(k3 - eta);
    } else if (cat == 1) {
      target += -log1p_exp(-(k2 - eta)) - log1p_exp(k1 - eta) + l1m_e2;
    } else {
      target += -log1p_exp(-(k3 - eta)) - log1p_exp(k2 - eta) + l1m_e3;
    }
  }
  target += log_abs_det_A;
}
"""
)

_HMETAD = (
    "// Friends Benchmark: Hierarchical meta-d' crossed SDT (4 subjects, dim=22) on u = A * z + b.\n"
    """functions {
  real log_Phi_exact(real x) {
    if (x > -30) {
      return log(Phi(x));
    }
    real x2 = square(x);
    return -0.5 * x2 - log(-x) - 0.5 * log(2 * pi())
           + log1p(-1 / x2 + 3 / square(x2) - 15 / (x2 * square(x2)) + 105 / square(square(x2)));
  }
  real log_Phi_diff_exact(real a, real b) {
    real lo = (a + b <= 0) ? a : -b;
    real hi = (a + b <= 0) ? b : -a;
    real l_lo = log_Phi_exact(lo);
    real l_hi = log_Phi_exact(hi);
    return l_hi + log1m_exp(l_lo - l_hi);
  }
}
"""
    "data {\n"
    + _HEADER
    + """  int<lower=1> n_subj;
  array[n_subj, 2, 2, 3] real<lower=0> counts;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real mu_d = u[1];
  real log_td = u[2];
  real mu_c = u[3];
  real log_tc = u[4];
  real mu_lm = u[5];
  real log_tm = u[6];
  real td = exp(log_td);
  real tc = exp(log_tc);
  real tm = exp(log_tm);
  real inv_td2 = exp(-2.0 * log_td);
  real inv_tc2 = exp(-2.0 * log_tc);
  real inv_tm2 = exp(-2.0 * log_tm);

  target += normal_lpdf(mu_d | 1.0, 2.0)
          + normal_lpdf(mu_c | 0.0, 1.5)
          + normal_lpdf(mu_lm | 0.0, 1.0)
          + normal_lpdf(td | 0.0, 1.0) + log2() + log_td
          + normal_lpdf(tc | 0.0, 1.0) + log2() + log_tc
          + normal_lpdf(tm | 0.0, 1.0) + log2() + log_tm
          + normal_lpdf(u[19:22] | -0.5, 1.0);

  real e01 = exp(u[19]);
  real e00 = exp(u[20]);
  real e10 = exp(u[21]);
  real e11 = exp(u[22]);

  for (s in 1:n_subj) {
    real dp = u[6 + s];
    real c = u[10 + s];
    real lm = u[14 + s];
    target += -0.5 * square(dp - mu_d) * inv_td2 - log_td - half_log_2pi
            - 0.5 * square(c - mu_c) * inv_tc2 - log_tc - half_log_2pi
            - 0.5 * square(lm - mu_lm) * inv_tm2 - log_tm - half_log_2pi;

    real md = dp * exp(lm);
    real c20_1 = c - e01;
    real c20_0 = c20_1 - e00;
    real c21_0 = c + e10;
    real c21_1 = c21_0 + e11;

    for (stim in 1:2) {
      real sgn = (stim == 2) ? 0.5 : -0.5;
      real z1 = c - sgn * dp;
      real n_r0 = counts[s, stim, 1, 1] + counts[s, stim, 1, 2] + counts[s, stim, 1, 3];
      real n_r1 = counts[s, stim, 2, 1] + counts[s, stim, 2, 2] + counts[s, stim, 2, 3];
      target += n_r0 * log_Phi_exact(z1) + n_r1 * log_Phi_exact(-z1);

      real mu2 = sgn * md;
      real zc = c - mu2;
      real z00 = c20_0 - mu2;
      real z01 = c20_1 - mu2;
      real z10 = c21_0 - mu2;
      real z11 = c21_1 - mu2;

      if (n_r0 > 0) target += -n_r0 * log_Phi_exact(zc);
      if (counts[s, stim, 1, 1] > 0) target += counts[s, stim, 1, 1] * log_Phi_exact(z00);
      if (counts[s, stim, 1, 2] > 0) target += counts[s, stim, 1, 2] * log_Phi_diff_exact(z00, z01);
      if (counts[s, stim, 1, 3] > 0) target += counts[s, stim, 1, 3] * log_Phi_diff_exact(z01, zc);

      if (n_r1 > 0) target += -n_r1 * log_Phi_exact(-zc);
      if (counts[s, stim, 2, 1] > 0) target += counts[s, stim, 2, 1] * log_Phi_diff_exact(zc, z10);
      if (counts[s, stim, 2, 2] > 0) target += counts[s, stim, 2, 2] * log_Phi_diff_exact(z10, z11);
      if (counts[s, stim, 2, 3] > 0) target += counts[s, stim, 2, 3] * log_Phi_exact(-z11);
    }
  }
  target += log_abs_det_A;
}
"""
)

_GP_FUNNEL = (
    "// Friends Benchmark: Uncollapsed 1D squared-exponential GP (N=24, dim=27) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N;
  vector[N] x_obs;
  vector[N] y_obs;
  matrix[N, N] sq_dist;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real log_alpha = u[1];
  real log_ell = u[2];
  real log_sigma = u[3];
  vector[N] z_gp = u[4:(3 + N)];

  real alpha = exp(log_alpha);
  real sigma = exp(log_sigma);
  real inv_ell2 = exp(-2.0 * log_ell);
  real inv_s2 = exp(-2.0 * log_sigma);

  // Scale-invariant nugget K = alpha^2 * (R + 1e-6 * I) so cond(R + 1e-6 * I) <= 2.4e7 for all log_alpha.
  matrix[N, N] R = exp(-0.5 * sq_dist * inv_ell2);
  for (i in 1:N) {
    R[i, i] += 1e-6;
  }
  matrix[N, N] L_R = cholesky_decompose(R);
  vector[N] f = alpha * (L_R * z_gp);
  vector[N] r = y_obs - f;

  target += normal_lpdf(alpha | 0.0, 2.0) + log2() + log_alpha
          + normal_lpdf(log_ell | 0.0, 0.7)
          + normal_lpdf(sigma | 0.0, 1.0) + log2() + log_sigma
          + std_normal_lpdf(z_gp)
          - 0.5 * dot_self(r) * inv_s2 - N * (log_sigma + half_log_2pi)
          + log_abs_det_A;
}
"""
)

_BNN_MOONS = (
    "// Friends Benchmark: 2 -> 6 -> 1 tanh BNN on synthetic two-moons (dim=28) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N_train;
  int<lower=1> D_in;
  int<lower=1> H;
  matrix[N_train, D_in] X_train;
  array[N_train] int<lower=0, upper=1> y_train;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  int n_w1 = H * D_in;
  vector[n_w1] w1_vec = u[1:n_w1];
  vector[H] b1 = u[(n_w1 + 1):(n_w1 + H)];
  vector[H] w2 = u[(n_w1 + H + 1):(n_w1 + 2 * H)];
  real b2 = u[n_w1 + 2 * H + 1];
  real ls_w1 = u[n_w1 + 2 * H + 2];
  real ls_b1 = u[n_w1 + 2 * H + 3];
  real ls_w2 = u[n_w1 + 2 * H + 4];

  real sw1 = exp(ls_w1);
  real sb1 = exp(ls_b1);
  real sw2 = exp(ls_w2);

  matrix[D_in, H] W1_T = to_matrix(w1_vec, D_in, H);
  matrix[N_train, H] act = tanh(X_train * W1_T + rep_matrix(b1', N_train));
  vector[N_train] logits = act * w2 + b2;

  target += normal_lpdf(sw1 | 0.0, 1.5) + log2() + ls_w1
          + normal_lpdf(sb1 | 0.0, 1.5) + log2() + ls_b1
          + normal_lpdf(sw2 | 0.0, 1.5) + log2() + ls_w2
          - 0.5 * dot_self(w1_vec) * exp(-2.0 * ls_w1) - n_w1 * (ls_w1 + half_log_2pi)
          - 0.5 * dot_self(b1) * exp(-2.0 * ls_b1) - H * (ls_b1 + half_log_2pi)
          - 0.5 * dot_self(w2) * exp(-2.0 * ls_w2) - H * (ls_w2 + half_log_2pi)
          + normal_lpdf(b2 | 0.0, 2.0)
          + bernoulli_logit_lpmf(y_train | logits)
          + log_abs_det_A;
}
"""
)

_BNN_BREAST_CANCER = (
    "// Friends Benchmark: UCI Breast Cancer 30 -> 8 -> 1 tanh BNN (dim=259) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N_train;
  int<lower=1> D_in;
  int<lower=1> H;
  matrix[N_train, D_in] X_train;
  array[N_train] int<lower=0, upper=1> y_train;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  int n_w1 = H * D_in;
  vector[n_w1] w1_vec = u[1:n_w1];
  vector[H] b1 = u[(n_w1 + 1):(n_w1 + H)];
  vector[H] w2 = u[(n_w1 + H + 1):(n_w1 + 2 * H)];
  real b2 = u[n_w1 + 2 * H + 1];
  real lt1 = u[n_w1 + 2 * H + 2];
  real lt2 = u[n_w1 + 2 * H + 3];

  matrix[D_in, H] W1_T = to_matrix(w1_vec, D_in, H);
  matrix[N_train, H] act = tanh(X_train * W1_T + rep_matrix(b1', N_train));
  vector[N_train] logits = act * w2 + b2;

  target += std_normal_lpdf(lt1) + std_normal_lpdf(lt2)
          - 0.5 * dot_self(w1_vec) * exp(-2.0 * lt1) - n_w1 * (lt1 + half_log_2pi)
          + normal_lpdf(b1 | 0.0, 2.0)
          - 0.5 * dot_self(w2) * exp(-2.0 * lt2) - H * (lt2 + half_log_2pi)
          + normal_lpdf(b2 | 0.0, 2.0)
          + bernoulli_logit_lpmf(y_train | logits)
          + log_abs_det_A;
}
"""
)

_BNN_DIGITS = (
    "// Friends Benchmark: UCI Optdigits 64 -> 8 -> 10 tanh softmax BNN (dim=612) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N_train;
  int<lower=1> D_in;
  int<lower=1> H;
  int<lower=2> C;
  matrix[N_train, D_in] X_train;
  array[N_train] int<lower=1, upper=C> y_train;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  int n_w1 = H * D_in;
  int n_w2 = C * H;
  vector[n_w1] w1_vec = u[1:n_w1];
  vector[H] b1 = u[(n_w1 + 1):(n_w1 + H)];
  vector[n_w2] w2_vec = u[(n_w1 + H + 1):(n_w1 + H + n_w2)];
  vector[C] b2 = u[(n_w1 + H + n_w2 + 1):(n_w1 + H + n_w2 + C)];
  real lt1 = u[n_w1 + H + n_w2 + C + 1];
  real lt2 = u[n_w1 + H + n_w2 + C + 2];

  matrix[D_in, H] W1_T = to_matrix(w1_vec, D_in, H);
  matrix[H, C] W2_T = to_matrix(w2_vec, H, C);
  matrix[N_train, H] act = tanh(X_train * W1_T + rep_matrix(b1', N_train));
  matrix[N_train, C] logits = act * W2_T + rep_matrix(b2', N_train);

  target += std_normal_lpdf(lt1) + std_normal_lpdf(lt2)
          - 0.5 * dot_self(w1_vec) * exp(-2.0 * lt1) - n_w1 * (lt1 + half_log_2pi)
          + normal_lpdf(b1 | 0.0, 2.0)
          - 0.5 * dot_self(w2_vec) * exp(-2.0 * lt2) - n_w2 * (lt2 + half_log_2pi)
          + normal_lpdf(b2 | 0.0, 2.0);
  for (i in 1:N_train) {
    target += logits[i, y_train[i]] - log_sum_exp(logits[i]);
  }
  target += log_abs_det_A;
}
"""
)

FRIENDS_STAN_PROGRAMS: dict[str, str] = {
    "friends_few_group_j4": _FEW_GROUP,
    "friends_ordinal_j5_k4": _ORDINAL,
    "friends_hmetad_sdt": _HMETAD,
    "friends_gp_lengthscale_funnel": _GP_FUNNEL,
    "friends_bnn_xor_moons": _BNN_MOONS,
    "friends_breast_cancer_bnn": _BNN_BREAST_CANCER,
    "friends_digits_bnn": _BNN_DIGITS,
}


def friends_bundle_data(
    case_id: str,
    A: np.ndarray,
    b: np.ndarray,
    log_abs_det_A: float,
    *,
    target: Any | None = None,
) -> dict[str, Any]:
    """Assemble full Stan `data.json` dict for one Friends case with affine `(A, b, log|det A|)`."""
    t = get_friends_target(case_id) if target is None else target
    d = int(t.dim)
    a = np.asarray(A, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if a.shape != (d, d) or bb.shape != (d,):
        raise ValueError(f"A {a.shape} / b {bb.shape} do not match D={d}")
    return {
        "D": d,
        "A": a.tolist(),
        "b": bb.tolist(),
        "log_abs_det_A": float(log_abs_det_A),
        **t.export_data(),
    }


def _write_friends_bundle(out_dir: Path, case_id: str, data: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.stan").write_text(FRIENDS_STAN_PROGRAMS[case_id], encoding="utf-8")
    (out_dir / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return out_dir


def materialize_friends_bundles(out_root: Path | str = FRIENDS_STAN_DIR) -> dict[str, Path]:
    """Write canonical (`A = I`, `b = 0`) Stan bundles for all 7 Friends cases."""
    root = Path(out_root)
    out: dict[str, Path] = {}
    for cid in FRIENDS_CASE_IDS:
        t = get_friends_target(cid)
        d = int(t.dim)
        out[cid] = _write_friends_bundle(root / cid, cid, friends_bundle_data(cid, np.eye(d), np.zeros(d), 0.0, target=t))
    return out


def materialize_salted_friends_bundle(
    case_id: str,
    salt: str | bytes,
    block_seed: int,
    out_dir: Path | str,
) -> SaltedBundleReceipt:
    """Write `model.stan` + salted `data.json` for one Friends case; never the salt or references."""
    t = get_friends_target(case_id)
    d = int(t.dim)
    A, b, logdet = salted_affine(case_id, d, salt, block_seed)
    out = _write_friends_bundle(Path(out_dir), case_id, friends_bundle_data(case_id, A, b, logdet, target=t))
    return SaltedBundleReceipt(case_id, int(block_seed), salt_id(salt), out, A, b, logdet)


def friends_bundle_log_density(case_id: str, data: dict[str, Any], z: np.ndarray) -> np.ndarray:
    """`log p_u(A z + b) + log_abs_det_A` for one Friends bundle (batched NumPy mirror)."""
    zz = np.atleast_2d(np.asarray(z, dtype=np.float64))
    A = np.asarray(data["A"], dtype=np.float64)
    b = np.asarray(data["b"], dtype=np.float64)
    u = zz @ A.T + b[None, :]
    t = get_friends_target(case_id)
    return t.log_density_batch(u) + float(data["log_abs_det_A"])


def friends_bundle_log_density_fn(case_id: str, data: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda z: friends_bundle_log_density(case_id, data, z)


__all__ = [
    "FRIENDS_CASE_IDS",
    "FRIENDS_STAN_DIR",
    "FRIENDS_STAN_PROGRAMS",
    "SaltedBundleReceipt",
    "friends_bundle_data",
    "friends_bundle_log_density",
    "friends_bundle_log_density_fn",
    "load_bundle",
    "materialize_friends_bundles",
    "materialize_salted_friends_bundle",
    "salt_id",
    "salted_affine",
]
