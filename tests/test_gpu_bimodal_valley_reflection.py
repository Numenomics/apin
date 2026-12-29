"""CPU unit tests for Research Track 2 GPU bimodal fix:
- Valley-first mode discovery (`l_inf <= 0.05` + directional barrier check)
- Bridged-mixture alternating frozen affine reflection kernel matching
  Lean-proved `FrozenReflection.Charts.bridged_mixture_invariant`.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pytest

from apin_eval.gpu_targets import (
    GPUHierarchicalRegressionTarget,
    GPUHighDBimodalTarget,
    GPULogisticRegressionTarget,
)
from scripts import colab_bench_gpu_t4 as g4


class _NumPyTargetOracle:
    """Pure-NumPy batched value-and-grad oracle matching `_FlatOracle` on CPU."""

    def __init__(self, target: Any) -> None:
        self.target = target
        self.calls = 0
        self.rows = 0

    def __call__(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        n = int(X_arr.shape[0])
        lps = np.empty(n, dtype=np.float64)
        gs = np.empty_like(X_arr)
        for i in range(n):
            lps[i], gs[i] = self.target.log_density_gradient(X_arr[i])
        self.calls += 1
        self.rows += n
        return lps, gs


class _WeightedBimodalGaussianTarget:
    """Correlated D-dimensional weighted bimodal Gaussian mixture for CPU tests."""

    def __init__(
        self,
        *,
        dim: int,
        w0: float = 0.5,
        rho: float = 0.6,
        mode_shift: float = 3.5,
    ) -> None:
        self.dim = int(dim)
        self.w0 = float(w0)
        self.w1 = 1.0 - self.w0
        self.log_w0 = math.log(self.w0)
        self.log_w1 = math.log(self.w1)
        idx = np.arange(self.dim)
        self.cov = float(rho) ** np.abs(idx[:, None] - idx[None, :])
        self.prec = np.linalg.inv(self.cov)
        self.chol = np.linalg.cholesky(self.cov)
        sign, logdet = np.linalg.slogdet(self.cov)
        assert sign > 0
        self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(logdet))
        center = np.zeros(self.dim, dtype=np.float64)
        k = min(4, self.dim)
        center[:k] = float(mode_shift) / math.sqrt(k)
        self.center = center
        self.centers = np.stack([-center, center], axis=0)

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        xv = np.asarray(x, dtype=np.float64)
        d0 = xv - self.centers[0]
        d1 = xv - self.centers[1]
        pd0 = self.prec @ d0
        pd1 = self.prec @ d1
        lp0 = self.log_w0 + self.log_norm - 0.5 * float(d0 @ pd0)
        lp1 = self.log_w1 + self.log_norm - 0.5 * float(d1 @ pd1)
        m = max(lp0, lp1)
        lse = m + math.log(math.exp(lp0 - m) + math.exp(lp1 - m))
        p0 = math.exp(lp0 - lse)
        p1 = math.exp(lp1 - lse)
        return lse, -(p0 * pd0 + p1 * pd1)

    def batch_oracle(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        d0 = X_arr - self.centers[0][None, :]
        d1 = X_arr - self.centers[1][None, :]
        pd0 = d0 @ self.prec
        pd1 = d1 @ self.prec
        lp0 = self.log_w0 + self.log_norm - 0.5 * np.sum(d0 * pd0, axis=1)
        lp1 = self.log_w1 + self.log_norm - 0.5 * np.sum(d1 * pd1, axis=1)
        lse = np.logaddexp(lp0, lp1)
        p0 = np.exp(lp0 - lse)[:, None]
        p1 = np.exp(lp1 - lse)[:, None]
        return lse, -(p0 * pd0 + p1 * pd1)


def _run_m1a_lbfgs(oracle: Any, dim: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.random.Generator]:
    """Run the exact M1a multi-start damped L-BFGS routine from `colab_bench_gpu_t4`."""
    D = int(dim)
    K = g4._NUME_K_STARTS
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    half = rng.standard_normal((K // 2, D))
    scales = np.array([0.5, 1.0, 2.0, 4.0, 0.25, 1.5, 3.0, 0.75])[: K // 2]
    n_lbfgs = g4._NUME_LBFGS_ITERS
    if D > 64:
        scales *= math.sqrt(64.0 / D)
        n_lbfgs = min(64, n_lbfgs + (D - 64) // 16)
    X = np.concatenate([half * scales[:, None], -half * scales[:, None]], axis=0)
    X[0] = 0.0
    if D > 64:
        X[1] = 0.05 * half[1]
        np.clip(X, -4.0, 4.0, out=X)
    lp0, g0 = oracle(X)
    F = -lp0
    GF = -g0
    Xh = X.copy()
    Sh: list[list[np.ndarray]] = [[] for _ in range(K)]
    Yh: list[list[np.ndarray]] = [[] for _ in range(K)]
    active = np.isfinite(F)
    alphas = np.asarray(g4._NUME_LADDER)
    for _ in range(n_lbfgs):
        for i_chk in np.flatnonzero(active):
            if float(np.max(np.abs(GF[i_chk]))) < 1e-6:
                active[i_chk] = False
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        P = np.empty((idx.size, D))
        for jj, i in enumerate(idx):
            p = g4._numenomics_two_loop_dir(GF[i], Sh[i], Yh[i])
            if (not np.all(np.isfinite(p))) or float(p @ GF[i]) >= 0.0:
                Sh[i].clear()
                Yh[i].clear()
                p = -GF[i] / max(1.0, float(np.linalg.norm(GF[i])))
            P[jj] = p
        trials = Xh[idx][:, None, :] + alphas[None, :, None] * P[:, None, :]
        lpt, gt = oracle(trials.reshape(-1, D))
        Ft = -lpt.reshape(idx.size, len(alphas))
        Gt = -gt.reshape(idx.size, len(alphas), D)
        slope = np.einsum("jd,jd->j", P, GF[idx])
        armijo = Ft <= F[idx][:, None] + 1e-4 * alphas[None, :] * slope[:, None]
        cand = np.where(armijo & np.isfinite(Ft), Ft, np.inf)
        best = np.argmin(cand, axis=1)
        for jj, i in enumerate(idx):
            a = int(best[jj])
            if not np.isfinite(cand[jj, a]):
                if Sh[i]:
                    Sh[i].clear()
                    Yh[i].clear()
                else:
                    active[i] = False
                continue
            x_new = trials[jj, a]
            s_vec = x_new - Xh[i]
            y_vec = Gt[jj, a] - GF[i]
            sy = float(s_vec @ y_vec)
            if sy > 1e-10 * (float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec)) + 1e-300):
                Sh[i].append(s_vec)
                Yh[i].append(y_vec)
                if len(Sh[i]) > 10:
                    Sh[i].pop(0)
                    Yh[i].pop(0)
            Xh[i], F[i], GF[i] = x_new, Ft[jj, a], Gt[jj, a]
    return Xh, -F, GF, rng


# ---------------------------------------------------------------------------
# 1. Valley-first mode discovery tests (8/8 64D bimodal + single-mode collapse)
# ---------------------------------------------------------------------------


def test_valley_first_separates_all_8_of_8_64d_bimodal_seeds() -> None:
    """8/8 official benchmark seeds on `gpu_highd_bimodal_64d` separate cleanly,
    whereas the legacy RMS<=1.25 filter erroneously merges >=5/8 seeds."""
    tgt = GPUHighDBimodalTarget(dim=64)
    oracle = _NumPyTargetOracle(tgt)

    legacy_separated = 0
    valley_separated = 0
    for rep in range(8):
        seed = 7200 + rep  # exact GPU T4 benchmark seed schedule for c_idx=2
        Xh, lp_end, GF, rng = _run_m1a_lbfgs(oracle, tgt.dim, seed)
        best_i = int(np.argmax(lp_end))
        s_ref = g4._numenomics_rademacher_scale(oracle, Xh[best_i], rng)

        # Reproduce legacy RMS <= 1.25 pre-filter
        legacy_cands: list[int] = []
        lp_max = float(np.max(lp_end))
        for i in np.argsort(-lp_end):
            if lp_end[i] < lp_max - 30.0:
                continue
            if not any(float(np.sqrt(np.mean(((Xh[i] - Xh[j]) / s_ref) ** 2))) <= 1.25 for j in legacy_cands):
                legacy_cands.append(int(i))
            if len(legacy_cands) >= 6:
                break
        legacy_keep = g4._numenomics_separated_modes(oracle, Xh, lp_end, legacy_cands)
        if len(legacy_keep) == 2:
            legacy_separated += 1

        # New valley-first mode selector (`l_inf <= 0.05` + directional valley barrier)
        keep = g4._numenomics_select_modes(oracle, Xh, lp_end, s_ref, GF=GF)
        assert len(keep) == 2, f"seed {seed}: expected 2 separated modes, got {len(keep)}"
        found = Xh[keep]
        # Verify both analytical centers (-center and +center) are recovered accurately
        d_to_0 = np.min(np.linalg.norm(found - tgt.centers[0][None, :], axis=1))
        d_to_1 = np.min(np.linalg.norm(found - tgt.centers[1][None, :], axis=1))
        assert d_to_0 < 1e-4 and d_to_1 < 1e-4, f"seed {seed}: mode error ({d_to_0}, {d_to_1})"
        valley_separated += 1

    assert valley_separated == 8
    assert legacy_separated <= 3, f"expected legacy RMS filter to merge >=5/8 seeds, got {8 - legacy_separated}/8 merged"


def test_valley_first_collapses_single_mode_duplicates_and_unimodal_targets() -> None:
    """Duplicate draws around a single 64D mode (both tiny l_inf<=0.05 and noisy
    multi-SD draws) and unimodal GPU targets must all collapse cleanly to 1 mode."""
    D = 64
    rng = np.random.default_rng(2026)
    idx = np.arange(D)
    cov = 0.6 ** np.abs(idx[:, None] - idx[None, :])
    prec = np.linalg.inv(cov)
    mu = np.linspace(-0.5, 0.5, D)

    def unimodal_oracle(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = np.asarray(X, dtype=np.float64) - mu[None, :]
        pdiff = diff @ prec
        lp = -0.5 * np.sum(diff * pdiff, axis=1)
        return lp, -pdiff

    s_ref = 1.0 / np.sqrt(np.diag(prec))
    # Mix exact mode, tiny l_inf <= 0.05 jitter, and larger 0.2..1.5 SD perturbations
    starts = [mu.copy()]
    for scale in (1e-5, 0.02, 0.04, 0.15, 0.4, 0.8, 1.5):
        for _ in range(2):
            starts.append(mu + scale * s_ref * rng.standard_normal(D))
    Xh = np.stack(starts, axis=0)
    lp_end, g_end = unimodal_oracle(Xh)
    keep = g4._numenomics_select_modes(unimodal_oracle, Xh, lp_end, s_ref, GF=-g_end)
    assert len(keep) == 1
    assert keep[0] == 0

    # Also verify unimodal GPU smoke targets (logistic + hierarchical) stay B=1
    for tgt in (
        GPULogisticRegressionTarget(n_obs=4000, dim=16),
        GPUHierarchicalRegressionTarget(n_groups=40, n_obs=1000, n_features=4),
    ):
        oracle = _NumPyTargetOracle(tgt)
        Xh_t, lp_t, GF_t, rng_t = _run_m1a_lbfgs(oracle, tgt.dim, seed=7000)
        best_i = int(np.argmax(lp_t))
        s_t = g4._numenomics_rademacher_scale(oracle, Xh_t[best_i], rng_t)
        keep_t = g4._numenomics_select_modes(oracle, Xh_t, lp_t, s_t, GF=GF_t)
        assert len(keep_t) == 1, f"{tgt.case_id} unexpectedly split into {len(keep_t)} modes"


def test_valley_first_does_not_starve_minority_mode_behind_jittered_duplicates() -> None:
    """Even when >6 noisy starts sit around the taller mode (30/70 weights) with
    l_inf > 0.05 and higher lp than the shorter mode, valley-first retains both modes."""
    tgt = _WeightedBimodalGaussianTarget(dim=64, w0=0.70, rho=0.6, mode_shift=3.5)
    rng = np.random.default_rng(99)
    s_ref = 1.0 / np.sqrt(np.diag(tgt.prec))

    # 8 perturbed draws around mode 0 (l_inf ~ 0.1..0.3, all still higher lp than mode 1)
    # followed by 2 draws around mode 1.
    starts = [tgt.centers[0].copy()]
    for _ in range(8):
        starts.append(tgt.centers[0] + 0.08 * s_ref * rng.standard_normal(tgt.dim))
    starts.append(tgt.centers[1].copy())
    starts.append(tgt.centers[1] + 0.01 * s_ref * rng.standard_normal(tgt.dim))
    Xh = np.stack(starts, axis=0)
    lp_end, g_end = tgt.batch_oracle(Xh)

    keep = g4._numenomics_select_modes(tgt.batch_oracle, Xh, lp_end, s_ref, GF=-g_end)
    assert len(keep) == 2
    found = Xh[keep]
    assert np.min(np.linalg.norm(found - tgt.centers[0][None, :], axis=1)) < 1e-6
    assert np.min(np.linalg.norm(found - tgt.centers[1][None, :], axis=1)) < 1e-6


# ---------------------------------------------------------------------------
# 2. Frozen affine reflection involution, unit Jacobian, and exact detailed balance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["point", "hyperplane"])
@pytest.mark.parametrize("dim", [2, 8, 64])
def test_frozen_affine_reflection_involution_and_unit_jacobian(kind: str, dim: int) -> None:
    """Verify ||T(T(x)) - x|| < 1e-13, symmetry T_{a,b} == T_{b,a}, exact mode
    swapping T(mu_a) == mu_b, and exact unit Jacobian |det J_T| == 1 to < 1e-13."""
    rng = np.random.default_rng(1000 + dim + (0 if kind == "point" else 500))
    mu_a = rng.normal(0.0, 2.0, size=dim)
    mu_b = rng.normal(0.0, 2.0, size=dim)
    X = rng.normal(0.0, 3.0, size=(32, dim))

    Y = g4._frozen_affine_reflection(X, mu_a, mu_b, kind=kind)
    X_back = g4._frozen_affine_reflection(Y, mu_a, mu_b, kind=kind)
    inv_err = float(np.max(np.linalg.norm(X_back - X, axis=1)))
    assert inv_err < 1e-13, f"{kind} dim={dim}: involution error {inv_err}"

    # Symmetry T_{a,b}(x) == T_{b,a}(x)
    Y_swap = g4._frozen_affine_reflection(X, mu_b, mu_a, kind=kind)
    assert float(np.max(np.abs(Y - Y_swap))) < 1e-13

    # Exact mode center mapping mu_a <-> mu_b
    assert float(np.linalg.norm(g4._frozen_affine_reflection(mu_a, mu_a, mu_b, kind=kind) - mu_b)) < 1e-13
    assert float(np.linalg.norm(g4._frozen_affine_reflection(mu_b, mu_a, mu_b, kind=kind) - mu_a)) < 1e-13

    # Exact Jacobian J_T via unit basis vectors: T(x0 + e_j) - T(x0) (exact for affine maps!)
    x0 = X[0]
    y0 = g4._frozen_affine_reflection(x0, mu_a, mu_b, kind=kind)
    I_d = np.eye(dim, dtype=np.float64)
    J = g4._frozen_affine_reflection(x0[None, :] + I_d, mu_a, mu_b, kind=kind) - y0[None, :]
    J = J.T  # columns are dT/dx_j
    orth_err = float(np.max(np.abs(J.T @ J - I_d)))
    assert orth_err < 1e-13, f"{kind} dim={dim}: orthogonality error {orth_err}"
    det_j = float(np.linalg.det(J))
    assert abs(abs(det_j) - 1.0) < 1e-13, f"{kind} dim={dim}: |det J|={abs(det_j)}"
    expected_det = (-1.0) ** dim if kind == "point" else -1.0
    assert abs(det_j - expected_det) < 1e-13

    # Degenerate equal-center guard: still finite exact involution with |det J| = 1
    y_deg = g4._frozen_affine_reflection(x0, mu_a, mu_a, kind=kind)
    x_deg_back = g4._frozen_affine_reflection(y_deg, mu_a, mu_a, kind=kind)
    assert np.all(np.isfinite(y_deg))
    assert float(np.linalg.norm(x_deg_back - x0)) < 1e-13


@pytest.mark.parametrize("kind", ["point", "hyperplane"])
@pytest.mark.parametrize(
    "r_weights",
    [
        np.array([0.04, 0.17, 0.29, 0.50]),  # B=3 asymmetric r_1 != r_2 != r_3 + bridge none
        np.array([0.11, 0.23, 0.66]),        # B=2 asymmetric r_1 != r_2 + bridge none
    ],
)
@pytest.mark.parametrize("beta", [0.0, 0.15, 0.35, 0.72, 1.0])
def test_bridged_mixture_exact_detailed_balance(
    kind: str,
    r_weights: np.ndarray,
    beta: float,
) -> None:
    """Verify exact detailed balance `pi(a,x) K((a,x)->(b,y)) == pi(b,y) K((b,y)->(a,x))`
    to `< 1e-13` matching `FrozenReflection.Charts.bridged_mixture_invariant`."""
    n_ch = int(r_weights.size)
    B = n_ch - 1
    D = 6
    rng = np.random.default_rng(4242 + B * 17)

    # Build distinct DPLR charts with distinct centers, scales, and low-rank factors
    charts: list[dict[str, Any]] = []
    for c in range(n_ch):
        mu_c = rng.normal(0.0, 1.5, size=D)
        s_c = rng.uniform(0.4, 1.8, size=D)
        # Orthonormal rank-2 factor per mode chart
        A = rng.standard_normal((D, 2))
        U_c, _ = np.linalg.qr(A)
        lam_c = rng.uniform(0.3, 3.5, size=2)
        charts.append({"mu": mu_c, "s": s_c, "U": U_c, "lam": lam_c})

    mu_all, s_all, U_all, lam_all, harm_const, r_all, log_rmode_minus_r = g4._pack_chart_tables(
        charts, r_weights, D
    )
    r_active = r_all[:n_ch]
    r_mode = float(np.sum(r_active[1:]))

    # Verify `_pack_chart_tables` stores exact log(R_mode - r_a) for a=1..B and 0.0 for bridge 0
    assert log_rmode_minus_r[0] == 0.0
    for a in range(1, n_ch):
        assert abs(log_rmode_minus_r[a] - math.log(r_mode - r_active[a])) < 1e-15

    # Verify proposal kernel Q over Option (Fin B)
    Q = g4._bridged_mixture_proposal_matrix(r_active)
    assert Q[0, 0] == 1.0
    assert np.all(Q[0, 1:] == 0.0)
    assert np.all(Q[1:, 0] == 0.0)
    assert np.all(np.diag(Q)[1:] == 0.0)
    assert np.max(np.abs(np.sum(Q, axis=1) - 1.0)) < 1e-15
    for a in range(1, n_ch):
        for b in range(1, n_ch):
            if b != a:
                assert abs(Q[a, b] - r_active[b] / (r_mode - r_active[a])) < 1e-15

    # Non-trivial asymmetric target log-density (3-component correlated mixture)
    tgt_mus = rng.normal(0.0, 1.2, size=(3, D))
    tgt_ws = np.array([0.2, 0.35, 0.45])
    tgt_scales = np.array([0.8, 1.2, 0.9])

    def log_p(x: np.ndarray) -> float:
        lps = [
            math.log(tgt_ws[k]) - 0.5 * float(np.sum(((x - tgt_mus[k]) / tgt_scales[k]) ** 2))
            for k in range(3)
        ]
        m = max(lps)
        return m + math.log(sum(math.exp(v - m) for v in lps))

    def log_pi(c: int, x: np.ndarray) -> float:
        hc = float(g4._bridged_mixture_harm_logpdf(x, c, mu_all, s_all, U_all, lam_all, harm_const))
        return math.log(r_active[c]) + beta * log_p(x) + (1.0 - beta) * hc

    max_abs_res = 0.0
    max_rel_res = 0.0
    xs = rng.normal(0.0, 1.5, size=(12, D))
    for x in xs:
        # Check bridge self-loop (0, x) <-> (0, x) and every pair (a, b) with a != b
        for a in range(n_ch):
            for b in range(n_ch):
                if a == 0 or b == 0:
                    # Bridge chart never jumps to/from mode charts
                    if a != b:
                        assert Q[a, b] == 0.0 and Q[b, a] == 0.0
                    continue
                if a == b:
                    continue
                y = g4._frozen_affine_reflection(x, mu_all[a], mu_all[b], kind=kind)
                # Confirm exact involution y -> x
                x_back = g4._frozen_affine_reflection(y, mu_all[b], mu_all[a], kind=kind)
                assert float(np.linalg.norm(x_back - x)) < 1e-13

                lp_x, lp_y = log_p(x), log_p(y)
                hx = float(g4._bridged_mixture_harm_logpdf(x, a, mu_all, s_all, U_all, lam_all, harm_const))
                hy = float(g4._bridged_mixture_harm_logpdf(y, b, mu_all, s_all, U_all, lam_all, harm_const))
                log_acc_ab = float(
                    g4._bridged_mixture_log_accept(lp_x, lp_y, hx, hy, r_active[a], r_active[b], r_mode, beta)
                )
                log_acc_ba = float(
                    g4._bridged_mixture_log_accept(lp_y, lp_x, hy, hx, r_active[b], r_active[a], r_mode, beta)
                )
                # Verify exact antisymmetry of log-acceptance
                assert abs(log_acc_ab + log_acc_ba) < 1e-13

                # Scale by common shift so pi values stay O(1) without underflow
                lpi_ax = log_pi(a, x)
                lpi_by = log_pi(b, y)
                shift = max(lpi_ax, lpi_by)
                pi_ax = math.exp(lpi_ax - shift)
                pi_by = math.exp(lpi_by - shift)
                k_ab = Q[a, b] * min(1.0, math.exp(min(log_acc_ab, 0.0)))
                k_ba = Q[b, a] * min(1.0, math.exp(min(log_acc_ba, 0.0)))
                lhs = pi_ax * k_ab
                rhs = pi_by * k_ba
                diff = abs(lhs - rhs)
                rel = diff / max(lhs, rhs, 1e-300)
                max_abs_res = max(max_abs_res, diff)
                max_rel_res = max(max_rel_res, rel)

    assert max_abs_res < 1e-13, f"detailed balance abs residual {max_abs_res}"
    assert max_rel_res < 1e-13, f"detailed balance rel residual {max_rel_res}"


def test_alternating_reflection_exact_invariance_and_bridge_self_loop() -> None:
    """Verify exact discrete invariance `pi @ (P_point @ P_hyper) == pi` on the
    B=2 finite reflection orbit AND exact bridge chart 0 self-loop in the NumPy step."""
    D = 4
    r_weights = np.array([0.08, 0.27, 0.65])
    rng = np.random.default_rng(77)
    charts = [
        {"mu": np.zeros(D), "s": np.full(D, 2.5), "U": np.zeros((D, 0)), "lam": np.zeros(0)},
        {"mu": np.array([-2.0, 0.5, 0.0, 0.0]), "s": np.array([0.8, 1.1, 0.9, 1.0]), "U": np.zeros((D, 0)), "lam": np.zeros(0)},
        {"mu": np.array([2.0, -0.5, 0.0, 0.0]), "s": np.array([1.2, 0.7, 1.0, 0.9]), "U": np.zeros((D, 0)), "lam": np.zeros(0)},
    ]
    mu_all, s_all, U_all, lam_all, harm_const, r_all, _ = g4._pack_chart_tables(charts, r_weights, D)
    r_active = r_all[:3]
    r_mode = float(r_active[1] + r_active[2])

    tgt = _WeightedBimodalGaussianTarget(dim=D, w0=0.35, rho=0.5, mode_shift=2.5)
    beta = 0.42
    x0 = rng.normal(0.0, 1.0, size=D)

    # For B=2, point and hyperplane reflections commute up to generating a 4-point
    # spatial orbit {x0, T_pt(x0), T_hh(x0), T_hh(T_pt(x0))} x {0, 1, 2} = 12 states!
    x_pt = g4._frozen_affine_reflection(x0, mu_all[1], mu_all[2], kind="point")
    x_hh = g4._frozen_affine_reflection(x0, mu_all[1], mu_all[2], kind="hyperplane")
    x_ph = g4._frozen_affine_reflection(x_pt, mu_all[1], mu_all[2], kind="hyperplane")
    x_hp = g4._frozen_affine_reflection(x_hh, mu_all[1], mu_all[2], kind="point")
    assert float(np.linalg.norm(x_ph - x_hp)) < 1e-13
    orbit_x = [x0, x_pt, x_hh, x_ph]
    # Index maps for point and hyperplane reflection on orbit_x
    pt_map = {0: 1, 1: 0, 2: 3, 3: 2}
    hh_map = {0: 2, 2: 0, 1: 3, 3: 1}

    states = [(c, ix) for c in range(3) for ix in range(4)]
    state_idx = {st: idx for idx, st in enumerate(states)}
    n_st = len(states)
    log_pi = np.empty(n_st, dtype=np.float64)
    for idx, (c, ix) in enumerate(states):
        lp_v, _ = tgt.log_density_gradient(orbit_x[ix])
        hv = float(g4._bridged_mixture_harm_logpdf(orbit_x[ix], c, mu_all, s_all, U_all, lam_all, harm_const))
        log_pi[idx] = math.log(r_active[c]) + beta * lp_v + (1.0 - beta) * hv
    pi = np.exp(log_pi - np.max(log_pi))
    pi /= np.sum(pi)

    def build_kernel(kind: str, x_map: dict[int, int]) -> np.ndarray:
        P = np.zeros((n_st, n_st), dtype=np.float64)
        for i, (a, ix) in enumerate(states):
            if a == 0:
                P[i, i] = 1.0
                continue
            b = 3 - a
            iy = x_map[ix]
            j = state_idx[(b, iy)]
            lp_x, _ = tgt.log_density_gradient(orbit_x[ix])
            lp_y, _ = tgt.log_density_gradient(orbit_x[iy])
            hx = float(g4._bridged_mixture_harm_logpdf(orbit_x[ix], a, mu_all, s_all, U_all, lam_all, harm_const))
            hy = float(g4._bridged_mixture_harm_logpdf(orbit_x[iy], b, mu_all, s_all, U_all, lam_all, harm_const))
            la = float(g4._bridged_mixture_log_accept(lp_x, lp_y, hx, hy, r_active[a], r_active[b], r_mode, beta))
            alpha = min(1.0, math.exp(min(la, 0.0)))
            P[i, j] = alpha
            P[i, i] = 1.0 - alpha
        return P

    P_pt = build_kernel("point", pt_map)
    P_hh = build_kernel("hyperplane", hh_map)
    assert float(np.max(np.abs(pi @ P_pt - pi))) < 1e-13
    assert float(np.max(np.abs(pi @ P_hh - pi))) < 1e-13
    assert float(np.max(np.abs(pi @ (P_pt @ P_hh) - pi))) < 1e-13

    # Verify Monte Carlo step preserves exact bridge self-loop q(0, 0) = 1
    C = 48
    chart = np.array([0] * 16 + [1] * 16 + [2] * 16, dtype=np.int32)
    theta = mu_all[chart] + 0.5 * rng.standard_normal((C, D))
    lp, g = tgt.batch_oracle(theta)
    for parity in (0, 1):
        th_n, lp_n, _, ch_n, acc = g4._bridged_mixture_reflection_step_np(
            theta, lp, g, chart, beta, mu_all, s_all, U_all, lam_all, harm_const, r_all, parity, tgt.batch_oracle, rng
        )
        # Bridge chains (chart == 0) NEVER move or leave chart 0
        assert not np.any(acc[chart == 0])
        assert np.all(ch_n[chart == 0] == 0)
        assert np.array_equal(th_n[chart == 0], theta[chart == 0])
        assert np.array_equal(lp_n[chart == 0], lp[chart == 0])
        # Mode chains NEVER land on bridge chart 0
        assert np.all(ch_n[chart > 0] > 0)


# ---------------------------------------------------------------------------
# 3. Synthetic 2D and 64D bimodal mode-mass recovery (30/70 and 50/50)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 64])
@pytest.mark.parametrize("w0_true", [0.30, 0.50])
def test_bimodal_sampling_recovers_exact_mode_weights(dim: int, w0_true: float) -> None:
    """Alternating frozen affine reflection jumps + local within-mode MH recover
    exact 30/70 and 50/50 mode masses on 2D and 64D correlated bimodal targets."""
    tgt = _WeightedBimodalGaussianTarget(dim=dim, w0=w0_true, rho=0.6, mode_shift=3.5)
    rng = np.random.default_rng(20260 + dim * 10 + int(round(100 * w0_true)))

    charts = [
        {
            "mu": np.zeros(dim, dtype=np.float64),
            "s": np.full(dim, 2.5, dtype=np.float64),
            "U": np.zeros((dim, 0), dtype=np.float64),
            "lam": np.zeros(0, dtype=np.float64),
        },
        {
            "mu": tgt.centers[0].copy(),
            "s": np.ones(dim, dtype=np.float64),
            "U": np.zeros((dim, 0), dtype=np.float64),
            "lam": np.zeros(0, dtype=np.float64),
        },
        {
            "mu": tgt.centers[1].copy(),
            "s": np.ones(dim, dtype=np.float64),
            "U": np.zeros((dim, 0), dtype=np.float64),
            "lam": np.zeros(0, dtype=np.float64),
        },
    ]
    w0_bridge = 0.04
    r_host = np.array([w0_bridge, 0.5 * (1.0 - w0_bridge), 0.5 * (1.0 - w0_bridge)], dtype=np.float64)
    mu_all, s_all, U_all, lam_all, harm_const, r_all, _ = g4._pack_chart_tables(charts, r_host, dim)

    # Cold chains on mode charts 1 and 2 (initialized deliberately skewed 80/20 to prove real mixing!)
    C = 128
    chart = np.where(np.arange(C) < int(0.8 * C), 1, 2).astype(np.int32)
    theta = mu_all[chart] + rng.standard_normal((C, dim)) @ tgt.chol.T
    lp, grad = tgt.batch_oracle(theta)

    n_burn = 60
    n_prod = 240
    step_scale = 0.4 / math.sqrt(dim)
    occ0_samples: list[float] = []
    mean_x0_samples: list[float] = []
    acc_even = 0
    acc_odd = 0
    n_even = 0
    n_odd = 0

    for it in range(n_burn + n_prod):
        # Local preconditioned RWMH step within mode
        prop = theta + step_scale * (rng.standard_normal((C, dim)) @ tgt.chol.T)
        lp_p, g_p = tgt.batch_oracle(prop)
        acc_loc = np.log(np.maximum(rng.random(C), 1e-300)) < (lp_p - lp)
        theta = np.where(acc_loc[:, None], prop, theta)
        lp = np.where(acc_loc, lp_p, lp)
        grad = np.where(acc_loc[:, None], g_p, grad)

        # Alternating frozen affine reflection jump (even: point, odd: hyperplane)
        theta, lp, grad, chart, acc_j = g4._bridged_mixture_reflection_step_np(
            theta,
            lp,
            grad,
            chart,
            1.0,
            mu_all,
            s_all,
            U_all,
            lam_all,
            harm_const,
            r_all,
            it,
            tgt.batch_oracle,
            rng,
            n_ch=3,
        )
        if (it & 1) == 0:
            acc_even += int(np.sum(acc_j))
            n_even += C
        else:
            acc_odd += int(np.sum(acc_j))
            n_odd += C

        if it >= n_burn:
            d0 = np.sum((theta - tgt.centers[0][None, :]) ** 2, axis=1)
            d1 = np.sum((theta - tgt.centers[1][None, :]) ** 2, axis=1)
            occ0_samples.append(float(np.mean(d0 < d1)))
            mean_x0_samples.append(float(np.mean(theta[:, 0])))

    est_w0 = float(np.mean(occ0_samples))
    est_mean_x0 = float(np.mean(mean_x0_samples))
    true_mean_x0 = w0_true * float(tgt.centers[0][0]) + (1.0 - w0_true) * float(tgt.centers[1][0])
    even_rate = acc_even / max(n_even, 1)
    odd_rate = acc_odd / max(n_odd, 1)

    assert abs(est_w0 - w0_true) < 0.025, f"dim={dim} w0={w0_true}: estimated {est_w0:.4f}"
    assert abs(est_mean_x0 - true_mean_x0) < 0.12, (
        f"dim={dim} w0={w0_true}: mean x[0]={est_mean_x0:.4f} vs true {true_mean_x0:.4f}"
    )
    assert even_rate > 0.45, f"dim={dim} w0={w0_true}: low point-reflection acc {even_rate:.3f}"
    assert odd_rate > 0.35, f"dim={dim} w0={w0_true}: low hyperplane-reflection acc {odd_rate:.3f}"


def test_colab_bench_gpu_t4_keeps_jax_lazy() -> None:
    """All valley-first and reflection helpers run purely on CPU NumPy without importing JAX."""
    assert "jax" not in sys.modules
