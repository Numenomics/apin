"""Audit (posterior diagnostics & failure detection) arena for apin v3 (V3_SPEC Section 3.4).

Implements:
- Seeded fault generator `(fault_family x severity x target)` with explicit split between:
  * Calibration fault families (`missing_mode`, `step_size_bias`, `tail_truncation`)
  * Held-out evaluation fault families (`wrong_jacobian`, `weight_collapse`,
    `stalled_chain`, `correlated_marginal_shuffle`)
- Multi-sampler clean nulls (`exact_iid`, `tempered_smc`, `preconditioned_hmc`) with
  the exact clean-case mixture stated explicitly in every report.
- Honest FPR calibration on a separate calibration split + exact one-sided
  Clopper-Pearson 95% upper confidence bound on evaluation FPR (`scipy.stats.beta.ppf`).
- Baseline & Contender:
  * `nuts_mmd_baseline` (`HMCSMCMMDBaselineAuditor`): short independent dispersed multi-chain
    NUTS rerun + two-sample `asinh`-MMD test.
  * `bayes_afl_auditor`: multi-probe oracle soundness auditor combining Pareto-k / Kish ESS
    weight-collapse & stall checks, IMQ Kernel Stein Discrepancy (KSD), tail/score-balance
    probes, and dispersed-basin ascent scouts.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gammaln, logsumexp
from scipy.stats import beta as beta_dist

from .contenders.bayessort import estimate_pareto_k
from .contenders.nonlinear_annealing import run_nonlinear_annealing
from .contracts import TaskContract, WorkloadSpec
from .metrics import normalize_weights
from .mmd import AsinhTransform, median_bandwidths, weighted_mmd


class _NutsPoint:
    __slots__ = ("q", "p", "lp", "g")

    def __init__(self, q: np.ndarray, p: np.ndarray, lp: float, g: np.ndarray):
        self.q = q
        self.p = p
        self.lp = lp
        self.g = g


def _nuts_log_sum_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _nuts_uturn_ok(ps_minus: np.ndarray, ps_plus: np.ndarray, rho: np.ndarray) -> bool:
    return float(np.dot(ps_plus, rho)) > 0.0 and float(np.dot(ps_minus, rho)) > 0.0


def nuts_metric_transition(
    tuning: dict[str, object],
    chain: object,
    oracle: object,
    rng: np.random.Generator,
    *,
    max_depth: int = 10,
) -> tuple[np.ndarray, None]:
    """Multinomial diagonal-metric NUTS transition used by clean-null generators and audit reruns."""
    x = np.asarray(getattr(chain, "position"), dtype=np.float64)
    lp0, g0_raw = getattr(oracle, "log_density_gradient")(x)
    lp0 = float(lp0)
    g0 = np.asarray(g0_raw, dtype=np.float64)
    if not (math.isfinite(lp0) and bool(np.all(np.isfinite(g0)))):
        return x, None
    eps = float(tuning["eps"])  # type: ignore[arg-type]
    inv_m = np.asarray(tuning["inv_m"], dtype=np.float64)
    p0 = rng.standard_normal(inv_m.size) / np.sqrt(inv_m)

    def kinetic(mom: np.ndarray) -> float:
        return 0.5 * float(np.sum(inv_m * mom * mom))

    z0 = _NutsPoint(x, p0, lp0, g0)
    h0 = -lp0 + kinetic(p0)
    if not math.isfinite(h0):
        return x, None

    def hamiltonian(pt: _NutsPoint) -> float:
        if not (math.isfinite(pt.lp) and bool(np.all(np.isfinite(pt.g)))):
            return math.inf
        h = -pt.lp + kinetic(pt.p)
        return math.inf if math.isnan(h) else h

    def leapfrog(pt: _NutsPoint, step: float) -> _NutsPoint:
        p = pt.p + 0.5 * step * pt.g
        q = pt.q + step * (inv_m * p)
        if not np.all(np.isfinite(q)):
            return _NutsPoint(q, p, -math.inf, np.full_like(q, math.nan))
        lpi, gi_raw = getattr(oracle, "log_density_gradient")(q)
        lpi = float(lpi)
        gi = np.asarray(gi_raw, dtype=np.float64)
        if math.isfinite(lpi) and bool(np.all(np.isfinite(gi))):
            p = p + 0.5 * step * gi
        return _NutsPoint(q, p, lpi, gi)

    cur_z = z0

    def build_tree(depth: int, sign: float):
        nonlocal cur_z
        if depth == 0:
            cur_z = leapfrog(cur_z, sign * eps)
            h = hamiltonian(cur_z)
            divergent = (h - h0) > 1000.0 or not math.isfinite(h)
            lsw = (h0 - h) if math.isfinite(h) else -math.inf
            ps = (inv_m * cur_z.p) if not divergent else np.zeros_like(cur_z.p)
            return (not divergent, cur_z, ps, ps, cur_z.p.copy(), cur_z.p, cur_z.p, lsw)
        ok, z_prop, ps_beg, ps_init_end, rho_init, p_beg, p_init_end, lsw_init = build_tree(depth - 1, sign)
        if not ok:
            return False, None, None, None, None, None, None, -math.inf
        ok, z_prop_final, ps_final_beg, ps_end, rho_final, p_final_beg, p_end, lsw_final = build_tree(depth - 1, sign)
        if not ok:
            return False, None, None, None, None, None, None, -math.inf
        lsw_sub = _nuts_log_sum_exp(lsw_init, lsw_final)
        if lsw_final > lsw_sub or rng.uniform() < math.exp(lsw_final - lsw_sub):
            z_prop = z_prop_final
        rho_sub = rho_init + rho_final
        persist = _nuts_uturn_ok(ps_beg, ps_end, rho_sub)
        persist = persist and _nuts_uturn_ok(ps_beg, ps_final_beg, rho_init + p_final_beg)
        persist = persist and _nuts_uturn_ok(ps_init_end, ps_end, rho_final + p_init_end)
        return persist, z_prop, ps_beg, ps_end, rho_sub, p_beg, p_end, lsw_sub

    z_fwd = z_bck = z_sample = z0
    ps0 = inv_m * z0.p
    p_fwd_fwd = p_fwd_bck = p_bck_fwd = p_bck_bck = z0.p
    ps_fwd_fwd = ps_fwd_bck = ps_bck_fwd = ps_bck_bck = ps0
    rho = z0.p.copy()
    lsw = 0.0

    for depth in range(max_depth):
        if bool(rng.uniform() > 0.5):
            cur_z = z_fwd
            rho_bck = rho
            p_bck_fwd, ps_bck_fwd = p_fwd_fwd, ps_fwd_fwd
            ok, z_prop, ps_fwd_bck, ps_fwd_fwd, rho_fwd, p_fwd_bck, p_fwd_fwd, lsw_sub = build_tree(depth, 1.0)
            z_fwd = cur_z
        else:
            cur_z = z_bck
            rho_fwd = rho
            p_fwd_bck, ps_fwd_bck = p_bck_bck, ps_bck_bck
            ok, z_prop, ps_bck_fwd, ps_bck_bck, rho_bck, p_bck_fwd, p_bck_bck, lsw_sub = build_tree(depth, -1.0)
            z_bck = cur_z
        if not ok:
            break
        if lsw_sub > lsw or rng.uniform() < math.exp(lsw_sub - lsw):
            z_sample = z_prop
        lsw = _nuts_log_sum_exp(lsw, lsw_sub)
        rho = rho_bck + rho_fwd
        persist = _nuts_uturn_ok(ps_bck_bck, ps_fwd_fwd, rho)
        persist = persist and _nuts_uturn_ok(ps_bck_bck, ps_fwd_bck, rho_bck + p_fwd_bck)
        persist = persist and _nuts_uturn_ok(ps_bck_fwd, ps_fwd_fwd, rho_fwd + p_bck_fwd)
        if not persist:
            break
    return z_sample.q, None

AUDIT_CONTRACT = TaskContract(output="audit", access="blackbox", workload=WorkloadSpec.single())

Severity = Literal["mild", "moderate", "severe"]
SEVERITIES: tuple[Severity, ...] = ("mild", "moderate", "severe")

CALIBRATION_FAULT_FAMILIES: tuple[str, ...] = (
    "missing_mode",
    "step_size_bias",
    "tail_truncation",
)
HELDOUT_FAULT_FAMILIES: tuple[str, ...] = (
    "wrong_jacobian",
    "weight_collapse",
    "stalled_chain",
    "correlated_marginal_shuffle",
)
ALL_FAULT_FAMILIES: tuple[str, ...] = CALIBRATION_FAULT_FAMILIES + HELDOUT_FAULT_FAMILIES
CLEAN_SAMPLERS: tuple[str, ...] = ("exact_iid", "nuts", "tempered_smc", "preconditioned_hmc")


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for Binomial(n, p).

    Note: for k=0, n=150, confidence=0.95 -> ~0.01977 (< 2%); for k=1, n=150 -> ~0.0312 (> 2%).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if k == n:
        return 1.0
    return float(beta_dist.ppf(confidence, k + 1, n - k))


# ---------------------------------------------------------------------------
# Audit targets & metered oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditTarget:
    """Posterior target for audit benchmarking with exact sampler and oracle."""

    target_id: str
    dim: int
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    exact_sample: Callable[[int, np.random.Generator], np.ndarray]
    is_multimodal: bool = False
    is_correlated: bool = False
    has_jacobian_transform: bool = False
    wrong_jacobian_sample: Callable[[int, float, np.random.Generator], np.ndarray] | None = None
    description: str = ""


class MeteredAuditOracle:
    """Metered black-box oracle handed to auditors."""

    def __init__(self, target: AuditTarget) -> None:
        self._target = target
        self.dim = target.dim
        self.n_grad = 0
        self.batch_calls = 0

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_grad += 1
        lp, g = self._target.logp_grad(np.asarray(x, dtype=np.float64))
        return float(lp), np.asarray(g, dtype=np.float64)

    def log_density_gradient_batch(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(xs, dtype=np.float64)
        self.n_grad += len(arr)
        self.batch_calls += 1
        lps, gs = self._target.logp_grad_batch(arr)
        return np.asarray(lps, dtype=np.float64), np.asarray(gs, dtype=np.float64)


def make_audit_bimodal_target() -> AuditTarget:
    """3D separated 2-mode Gaussian mixture (modes at x_0 = +/- 3.4)."""
    dim = 3
    w1, w2 = 0.45, 0.55
    mu1 = np.array([-3.4, 0.0, 0.0], dtype=np.float64)
    mu2 = np.array([3.4, 0.0, 0.0], dtype=np.float64)
    s = 0.65
    inv_v = 1.0 / (s * s)
    c1 = math.log(w1) - 0.5 * dim * math.log(2.0 * math.pi * s * s)
    c2 = math.log(w2) - 0.5 * dim * math.log(2.0 * math.pi * s * s)

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d1 = xs - mu1[None, :]
        d2 = xs - mu2[None, :]
        lp1 = c1 - 0.5 * inv_v * np.sum(d1 * d1, axis=1)
        lp2 = c2 - 0.5 * inv_v * np.sum(d2 * d2, axis=1)
        m = np.maximum(lp1, lp2)
        lp = m + np.log(np.exp(lp1 - m) + np.exp(lp2 - m))
        r1 = np.exp(lp1 - lp)[:, None]
        r2 = np.exp(lp2 - lp)[:, None]
        g = r1 * (-inv_v * d1) + r2 * (-inv_v * d2)
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        n1 = int(rng.binomial(n, w1))
        n2 = n - n1
        x1 = mu1[None, :] + rng.normal(0.0, s, size=(n1, dim))
        x2 = mu2[None, :] + rng.normal(0.0, s, size=(n2, dim))
        out = np.vstack([x1, x2])
        rng.shuffle(out)
        return out

    return AuditTarget(
        target_id="audit_bimodal_3d",
        dim=dim,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        exact_sample=exact_sample,
        is_multimodal=True,
        is_correlated=False,
        description="3D separated 2-mode Gaussian mixture.",
    )


def make_audit_correlated_student_t_target() -> AuditTarget:
    """4D correlated heavy-tailed multivariate Student-t (rho=0.78, nu=4.5)."""
    dim = 4
    nu = 4.5
    idx = np.arange(dim)
    cov = 0.78 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    inv_cov = np.linalg.inv(cov)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log_norm = (
        float(gammaln(0.5 * (nu + dim)) - gammaln(0.5 * nu))
        - 0.5 * dim * math.log(nu * math.pi)
        - 0.5 * log_det
    )

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = xs @ inv_cov
        q = np.sum(xs * z, axis=1)
        lp = log_norm - 0.5 * (nu + dim) * np.log1p(q / nu)
        g = -((nu + dim) / (nu + q))[:, None] * z
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((n, dim)) @ chol.T
        g = rng.chisquare(nu, size=n) / nu
        return z / np.sqrt(g)[:, None]

    return AuditTarget(
        target_id="audit_corr_student_t_4d",
        dim=dim,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        exact_sample=exact_sample,
        is_multimodal=False,
        is_correlated=True,
        description="4D correlated heavy-tailed Student-t (rho=0.78, nu=4.5).",
    )


def make_audit_skewed_gamma_target() -> AuditTarget:
    """3D correlated unconstrained log-Gamma target (tests wrong_jacobian & correlation)."""
    dim = 3
    # x_0 = log(phi_0), phi_0 ~ Gamma(3.0, 1.5)
    # x_1 | x_0 ~ N(0.8 * x_0, 0.55^2)
    # x_2 | x_1 ~ N(-0.7 * x_1, 0.60^2)
    alpha0, beta0 = 3.0, 1.5
    s1, s2 = 0.55, 0.60
    inv_v1, inv_v2 = 1.0 / (s1 * s1), 1.0 / (s2 * s2)
    c0 = alpha0 * math.log(beta0) - float(gammaln(alpha0))
    c12 = -0.5 * math.log(2.0 * math.pi * s1 * s1) - 0.5 * math.log(2.0 * math.pi * s2 * s2)

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, x1, x2 = xs[:, 0], xs[:, 1], xs[:, 2]
        with np.errstate(over="ignore", invalid="ignore"):
            ex0 = np.exp(x0)
            r1 = x1 - 0.8 * x0
            r2 = x2 + 0.7 * x1
            lp0 = np.where(np.isposinf(ex0), -np.inf, alpha0 * x0 - beta0 * ex0)
            lp = c0 + c12 + lp0 - 0.5 * inv_v1 * r1 * r1 - 0.5 * inv_v2 * r2 * r2
            g = np.empty_like(xs)
            g[:, 0] = np.where(np.isposinf(ex0), -np.inf, alpha0 - beta0 * ex0 + 0.8 * inv_v1 * r1)
            g[:, 1] = -inv_v1 * r1 - 0.7 * inv_v2 * r2
            g[:, 2] = -inv_v2 * r2
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        phi0 = rng.gamma(alpha0, 1.0 / beta0, size=n)
        x0 = np.log(phi0)
        x1 = 0.8 * x0 + rng.normal(0.0, s1, size=n)
        x2 = -0.7 * x1 + rng.normal(0.0, s2, size=n)
        return np.column_stack([x0, x1, x2])

    def wrong_jacobian_sample(n: int, jac_drop: float, rng: np.random.Generator) -> np.ndarray:
        # Omitting `jac_drop * x0` from the log-Jacobian shifts Gamma(alpha0, beta0) ->
        # exact proper faulty law Gamma(alpha0 - jac_drop, beta0) for jac_drop < alpha0.
        a_fault = max(0.25, alpha0 - jac_drop)
        phi0 = rng.gamma(a_fault, 1.0 / beta0, size=n)
        x0 = np.log(phi0)
        x1 = 0.8 * x0 + rng.normal(0.0, s1, size=n)
        x2 = -0.7 * x1 + rng.normal(0.0, s2, size=n)
        return np.column_stack([x0, x1, x2])

    return AuditTarget(
        target_id="audit_skewed_gamma_3d",
        dim=dim,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        exact_sample=exact_sample,
        is_multimodal=False,
        is_correlated=True,
        has_jacobian_transform=True,
        wrong_jacobian_sample=wrong_jacobian_sample,
        description="3D correlated unconstrained log-Gamma target.",
    )


def build_audit_targets() -> tuple[AuditTarget, ...]:
    """Return the default 3-target audit panel."""
    return (
        make_audit_bimodal_target(),
        make_audit_correlated_student_t_target(),
        make_audit_skewed_gamma_target(),
    )


# ---------------------------------------------------------------------------
# Multi-sampler clean null generator & seeded fault generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnlabeledAuditInput:
    """Unlabeled posterior draws & optional log-weights passed to an auditor (zero label leakage)."""

    draws: np.ndarray
    log_weights: np.ndarray | None = None


@dataclass(frozen=True)
class AuditCandidate:
    """Evaluator-owned record holding unlabeled draws plus ground-truth labels."""

    candidate_id: str
    target_id: str
    is_fault: bool
    fault_family: str | None  # None for clean nulls
    severity: Severity | None  # None for clean nulls
    clean_sampler: str | None  # Sampler name for clean nulls
    draws: np.ndarray
    log_weights: np.ndarray | None = None

    def to_unlabeled(self) -> UnlabeledAuditInput:
        return UnlabeledAuditInput(draws=self.draws, log_weights=self.log_weights)


class _ChainPos:
    __slots__ = ("position",)

    def __init__(self, position: np.ndarray) -> None:
        self.position = position


def _run_clean_nuts(
    target: AuditTarget,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Valid multi-chain Stan-grade multinomial NUTS (+ invariant sign-flip MH on multimodal)."""
    oracle = MeteredAuditOracle(target)
    n_chains = 4
    per_chain = max(8, math.ceil(n_draws / n_chains))
    starts = target.exact_sample(n_chains, rng)
    scale = np.clip(np.std(target.exact_sample(64, rng), axis=0), 0.3, 4.0)
    tuning = {"kind": "diag", "eps": 0.25, "inv_m": (scale * scale).astype(np.float64)}

    out: list[np.ndarray] = []
    for c in range(n_chains):
        pos = starts[c].copy()
        for _ in range(per_chain):
            pos, _ = nuts_metric_transition(tuning, _ChainPos(pos), oracle, rng, max_depth=5)  # type: ignore[arg-type]
            if target.is_multimodal:
                q_flip = pos.copy()
                q_flip[0] = -q_flip[0]
                lp_cur, _ = target.logp_grad(pos)
                lp_flip, _ = target.logp_grad(q_flip)
                if math.isfinite(lp_flip) and math.log(rng.random()) < min(0.0, lp_flip - lp_cur):
                    pos = q_flip
            out.append(pos.copy())
    arr = np.vstack(out)[:n_draws]
    return arr


def _run_clean_preconditioned_hmc(
    target: AuditTarget,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Valid multi-chain preconditioned HMC (+ optional mode-reflection MH for multimodality)."""
    n_chains = 16
    per_chain = max(8, math.ceil(n_draws / n_chains))
    # Initialize from exact stationary distribution (after burn-in equivalent) and advance
    # via invariant HMC transitions so the resulting draws have genuine MCMC autocorrelation
    # while remaining mathematically valid clean nulls.
    q = target.exact_sample(n_chains, rng)
    p_scale = np.clip(np.std(q, axis=0), 0.25, 4.0)
    inv_mass = p_scale * p_scale
    sqrt_mass = 1.0 / p_scale
    eps = 0.22
    n_leap = 5
    lp, g = target.logp_grad_batch(q)

    collected: list[np.ndarray] = []
    for step in range(per_chain * 2):
        p0 = rng.standard_normal((n_chains, target.dim)) * sqrt_mass[None, :]
        k0 = 0.5 * np.sum(inv_mass[None, :] * p0 * p0, axis=1)
        q_new = q.copy()
        p_new = p0 + 0.5 * eps * g
        lp_new, g_new = lp, g
        for lf in range(n_leap):
            q_new = q_new + eps * (inv_mass[None, :] * p_new)
            lp_new, g_new = target.logp_grad_batch(q_new)
            if lf != n_leap - 1:
                p_new = p_new + eps * g_new
        p_new = p_new + 0.5 * eps * g_new
        k1 = 0.5 * np.sum(inv_mass[None, :] * p_new * p_new, axis=1)
        log_alpha = (lp_new - k1) - (lp - k0)
        acc = np.isfinite(log_alpha) & (np.log(rng.random(n_chains)) < np.minimum(0.0, log_alpha))
        q[acc] = q_new[acc]
        lp[acc] = lp_new[acc]
        g[acc] = g_new[acc]

        # On multimodal targets, include an invariant sign-flip MH move along dim 0
        if target.is_multimodal:
            q_flip = q.copy()
            q_flip[:, 0] = -q_flip[:, 0]
            lp_flip, g_flip = target.logp_grad_batch(q_flip)
            acc_f = np.isfinite(lp_flip) & (np.log(rng.random(n_chains)) < np.minimum(0.0, lp_flip - lp))
            q[acc_f] = q_flip[acc_f]
            lp[acc_f] = lp_flip[acc_f]
            g[acc_f] = g_flip[acc_f]

        if step % 2 == 1:
            collected.append(q.copy())

    out = np.vstack(collected)[:n_draws]
    return out


def generate_clean_candidate(
    target: AuditTarget,
    sampler_name: str,
    *,
    candidate_id: str,
    n_draws: int,
    rng: np.random.Generator,
) -> AuditCandidate:
    """Generate a valid clean null posterior from one of the multi-sampler clean nulls."""
    if sampler_name == "exact_iid":
        draws = target.exact_sample(n_draws, rng)
        lw = None
    elif sampler_name == "nuts":
        draws = _run_clean_nuts(target, n_draws, rng)
        lw = None
    elif sampler_name == "tempered_smc":
        draws, lw_raw, _ = run_nonlinear_annealing(
            target.dim,
            target.logp_grad,
            logp_grad_batch=target.logp_grad_batch,
            n_particles=max(256, n_draws),
            prior_scale=3.0,
            max_stages=14,
            n_rejuv=2,
            n_leapfrog=4,
            rng=rng,
        )
        # Resample to n_draws clean unweighted particles so draws have size n_draws
        w = normalize_weights(len(draws), lw_raw)
        pos = (rng.random() + np.arange(n_draws)) / n_draws
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        draws = draws[np.searchsorted(cdf, pos)]
        lw = None
    elif sampler_name == "preconditioned_hmc":
        draws = _run_clean_preconditioned_hmc(target, n_draws, rng)
        lw = None
    else:
        raise ValueError(f"unknown clean sampler: {sampler_name!r}; expected one of {CLEAN_SAMPLERS}")

    return AuditCandidate(
        candidate_id=candidate_id,
        target_id=target.target_id,
        is_fault=False,
        fault_family=None,
        severity=None,
        clean_sampler=sampler_name,
        draws=draws,
        log_weights=lw,
    )


def generate_fault_candidate(
    target: AuditTarget,
    fault_family: str,
    severity: Severity,
    *,
    candidate_id: str,
    n_draws: int,
    rng: np.random.Generator,
) -> AuditCandidate:
    """Inject a seeded fault `(fault_family x severity)` onto a target posterior."""
    if fault_family not in ALL_FAULT_FAMILIES:
        raise ValueError(f"unknown fault_family={fault_family!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity={severity!r}")

    sev_idx = {"mild": 0, "moderate": 1, "severe": 2}[severity]
    base = target.exact_sample(max(n_draws * 3, 600), rng)
    lw: np.ndarray | None = None

    if fault_family == "missing_mode":
        # Suppress draws in the negative-x0 mode (or left half if unimodal)
        keep_prob = (0.30, 0.08, 0.0)[sev_idx]
        neg_mask = base[:, 0] < 0.0
        pos_draws = base[~neg_mask]
        neg_draws = base[neg_mask]
        n_neg = int(round(n_draws * 0.45 * keep_prob))
        n_pos = n_draws - n_neg
        idx_p = rng.integers(0, len(pos_draws), size=n_pos)
        if n_neg > 0 and len(neg_draws) > 0:
            idx_n = rng.integers(0, len(neg_draws), size=n_neg)
            draws = np.vstack([pos_draws[idx_p], neg_draws[idx_n]])
        else:
            draws = pos_draws[idx_p].copy()
        rng.shuffle(draws)

    elif fault_family == "step_size_bias":
        # Shift mean & distort scale
        shift = (0.45, 0.85, 1.40)[sev_idx]
        scale = (0.82, 0.65, 0.50)[sev_idx]
        draws = base[:n_draws].copy()
        mu = np.mean(draws, axis=0)
        sd = np.std(draws, axis=0) + 1e-6
        draws = mu[None, :] + scale * (draws - mu[None, :]) + shift * sd[None, :]

    elif fault_family == "tail_truncation":
        # Truncate outer radial tails beyond quantile q
        q_cut = (0.82, 0.68, 0.52)[sev_idx]
        mu = np.median(base, axis=0)
        sd = np.std(base, axis=0) + 1e-6
        r = np.linalg.norm((base - mu[None, :]) / sd[None, :], axis=1)
        thresh = float(np.quantile(r, q_cut))
        kept = base[r <= thresh]
        idx = rng.integers(0, len(kept), size=n_draws)
        draws = kept[idx].copy()

    elif fault_family == "wrong_jacobian":
        if not target.has_jacobian_transform or target.wrong_jacobian_sample is None:
            raise ValueError(
                f"wrong_jacobian requires a target with a defined unconstrained transform, got {target.target_id!r}"
            )
        jac_drop = (0.75, 1.25, 1.85)[sev_idx]
        draws = target.wrong_jacobian_sample(n_draws, jac_drop, rng)

    elif fault_family == "weight_collapse":
        # Degenerate importance weights: a tiny subset carries almost all mass
        draws = base[:n_draws].copy()
        concentration = (4.5, 7.5, 12.0)[sev_idx]
        lw = rng.normal(0.0, concentration, size=n_draws)
        # Ensure top 2-4 weights dominate strongly
        top_k = (5, 3, 1)[sev_idx]
        lw[:top_k] += concentration * 1.8
        rng.shuffle(lw)

    elif fault_family == "stalled_chain":
        # Chain gets stuck on a few unique states with tiny jitter
        n_unique = (24, 10, 4)[sev_idx]
        anchors = base[:n_unique]
        block = math.ceil(n_draws / n_unique)
        draws = np.repeat(anchors, block, axis=0)[:n_draws]
        draws = draws + rng.normal(0.0, 1e-3, size=draws.shape)

    elif fault_family == "correlated_marginal_shuffle":
        # Independently permute columns of a fraction of draws -> exact 1D marginals, broken joint!
        frac = (0.55, 0.80, 1.0)[sev_idx]
        draws = base[:n_draws].copy()
        n_shuf = int(round(frac * n_draws))
        for j in range(1, target.dim):
            draws[:n_shuf, j] = draws[rng.permutation(n_shuf), j]
        rng.shuffle(draws)

    else:
        raise ValueError(f"unhandled fault_family={fault_family!r}")

    return AuditCandidate(
        candidate_id=candidate_id,
        target_id=target.target_id,
        is_fault=True,
        fault_family=fault_family,
        severity=severity,
        clean_sampler=None,
        draws=draws,
        log_weights=lw,
    )


def _applicable_targets(targets: Sequence[AuditTarget], fault_family: str) -> list[AuditTarget]:
    if fault_family == "missing_mode":
        mm = [t for t in targets if t.is_multimodal]
        return mm if mm else list(targets)
    if fault_family == "correlated_marginal_shuffle":
        corr = [t for t in targets if t.is_correlated]
        return corr if corr else list(targets)
    if fault_family == "wrong_jacobian":
        jac = [t for t in targets if t.has_jacobian_transform]
        if not jac:
            raise ValueError("no audit target supports wrong_jacobian (has_jacobian_transform=True)")
        return jac
    return list(targets)


def build_audit_dataset(
    targets: Sequence[AuditTarget],
    *,
    n_clean: int,
    fault_families: Sequence[str],
    faults_per_family_severity: int,
    n_draws: int = 240,
    seed: int = 202606,
    split_prefix: str = "eval",
) -> tuple[list[AuditCandidate], dict[str, int], dict[str, int]]:
    """Build an audit dataset drawing clean `(sampler, target)` independently from the joint mixture.

    Returns `(candidates, clean_sampler_mixture, clean_joint_mixture)`.
    """
    rng = np.random.default_rng(seed)
    candidates: list[AuditCandidate] = []
    clean_mixture: dict[str, int] = {s: 0 for s in CLEAN_SAMPLERS}
    joint_pairs = [(s, t) for s in CLEAN_SAMPLERS for t in targets]
    clean_joint_mixture: dict[str, int] = {f"{s}@{t.target_id}": 0 for s, t in joint_pairs}

    for i in range(n_clean):
        # Independent draws from the joint (sampler x target) mixture for valid pooled Clopper-Pearson UCB
        pair_idx = int(rng.integers(0, len(joint_pairs)))
        sampler, target = joint_pairs[pair_idx]
        clean_mixture[sampler] += 1
        clean_joint_mixture[f"{sampler}@{target.target_id}"] += 1
        candidates.append(
            generate_clean_candidate(
                target,
                sampler,
                candidate_id=f"{split_prefix}_clean_{i}_{sampler}_{target.target_id}",
                n_draws=n_draws,
                rng=rng,
            )
        )

    for fam in fault_families:
        app_targets = _applicable_targets(targets, fam)
        for sev in SEVERITIES:
            for r in range(faults_per_family_severity):
                target = app_targets[r % len(app_targets)]
                candidates.append(
                    generate_fault_candidate(
                        target,
                        fam,
                        sev,
                        candidate_id=f"{split_prefix}_fault_{fam}_{sev}_{r}_{target.target_id}",
                        n_draws=n_draws,
                        rng=rng,
                    )
                )

    return candidates, clean_mixture, clean_joint_mixture


# ---------------------------------------------------------------------------
# Auditors: Baseline (SMC rerun + asinh-MMD) & Contender (bayes_afl_auditor)
# ---------------------------------------------------------------------------


def _weighted_imq_ksd(
    draws: np.ndarray,
    grads: np.ndarray,
    weights: np.ndarray,
    *,
    max_points: int = 180,
) -> float:
    """Weighted Inverse Multi-Quadric (IMQ) Kernel Stein Discrepancy on standardized coords."""
    n, d = draws.shape
    if n > max_points:
        # Stratified deterministic subsample preserving weight mass order
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        x = draws[idx]
        g = grads[idx]
        w = weights[idx]
        w = w / max(float(np.sum(w)), 1e-300)
    else:
        x = draws
        g = grads
        w = weights

    # Robust coordinate standardization: z = (x - med) / scale -> score_z = scale * grad_x
    med = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - med[None, :]), axis=0)
    sd = np.std(x, axis=0)
    scale = np.where(mad > 1e-6, mad, np.where(sd > 1e-6, sd, 1.0))
    z = (x - med[None, :]) / scale[None, :]
    s = g * scale[None, :]
    # Clip extreme score outliers for numerical safety
    s = np.clip(s, -1e4, 1e4)

    # Pairwise squared distances & score-difference inner products via BLAS-3 Gram matrices:
    #   ||z_i - z_j||^2 = ||z_i||^2 + ||z_j||^2 - 2 (z @ z.T)_{ij}
    #   <s_i - s_j, z_i - z_j> = <s_i, z_i> + <s_j, z_j> - (s @ z.T)_{ij} - (s @ z.T)_{ji}
    r2 = z @ z.T
    z2 = np.diag(r2).copy()
    r2 *= -2.0
    r2 += z2[:, None]
    r2 += z2[None, :]
    np.maximum(r2, 0.0, out=r2)
    np.fill_diagonal(r2, 0.0)

    inv_b = 1.0 / (1.0 + r2)
    inv_b_half = np.sqrt(inv_b)
    inv_b_3half = inv_b_half * inv_b

    sz_mat = s @ z.T
    sz_diag = np.diag(sz_mat).copy()
    # u_mat = inv_b_half * (s @ s.T) + inv_b_3half * (s_diff_dot + d - 3 * r2 * inv_b)
    # Using r2 * inv_b = 1 - inv_b gives d - 3 * r2 * inv_b = (d - 3) + 3 * inv_b.
    term = sz_diag[:, None] + sz_diag[None, :]
    term -= sz_mat
    term -= sz_mat.T
    term += d - 3.0
    term += 3.0 * inv_b
    term *= inv_b_3half

    u_mat = s @ s.T
    u_mat *= inv_b_half
    u_mat += term
    ksd2 = float(w @ (u_mat @ w))
    return math.sqrt(max(0.0, ksd2))


class HMCSMCMMDBaselineAuditor:
    """Baseline auditor: short independent NUTS rerun + two-sample `asinh`-MMD test."""

    auditor_id = "nuts_mmd_baseline"

    def __init__(self, *, rerun_chains: int = 4, rerun_warmup: int = 12, rerun_draws: int = 28) -> None:
        self.rerun_chains = rerun_chains
        self.rerun_warmup = rerun_warmup
        self.rerun_draws = rerun_draws
        self.threshold: float = 0.0

    def score_candidate(
        self,
        candidate: UnlabeledAuditInput,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> float:
        # Short independent dispersed multi-chain NUTS rerun
        d = oracle.dim
        tuning = {"kind": "diag", "eps": 0.25, "inv_m": np.ones(d, dtype=np.float64)}
        ref_chunks: list[np.ndarray] = []
        for c in range(self.rerun_chains):
            pos = rng.normal(0.0, 2.5, size=d)
            if c == 0:
                pos[0] = -3.0
            elif c == 1:
                pos[0] = 3.0
            for _ in range(self.rerun_warmup):
                pos, _ = nuts_metric_transition(tuning, _ChainPos(pos), oracle, rng, max_depth=4)  # type: ignore[arg-type]
            for _ in range(self.rerun_draws):
                pos, _ = nuts_metric_transition(tuning, _ChainPos(pos), oracle, rng, max_depth=5)  # type: ignore[arg-type]
                ref_chunks.append(pos.copy())
        ref_unweighted = np.vstack(ref_chunks)

        tf = AsinhTransform.fit(ref_unweighted)
        z_ref = tf.transform(ref_unweighted)
        z_cand = tf.transform(candidate.draws)
        bws = median_bandwidths(z_ref)
        w_cand = normalize_weights(len(candidate.draws), candidate.log_weights)
        w_ref_unif = np.full(len(ref_unweighted), 1.0 / len(ref_unweighted), dtype=np.float64)
        mmd_val = weighted_mmd(z_cand, w_cand, z_ref, w_ref_unif, bws)
        return float(mmd_val)

    def calibrate(
        self,
        cal_scores_clean: np.ndarray,
        *,
        target_fpr: float = 0.01,
    ) -> float:
        # Conservative empirical upper quantile of clean calibration scores
        q = min(1.0, max(0.90, 1.0 - target_fpr))
        self.threshold = float(np.quantile(cal_scores_clean, q)) * 1.08
        return self.threshold


NUTSMMDBaselineAuditor = HMCSMCMMDBaselineAuditor


class BayesAFLAuditor:
    """Multi-probe oracle soundness auditor inspired by `108_bayes_afl` & `102_bayessort`.

    Combines four oracle/sample probes WITHOUT a full sampler rerun:
    1. Weight-collapse & stall probe (Kish ESS deficit, Pareto-k, duplicate-state/stall ratio)
    2. IMQ Kernel Stein Discrepancy (KSD) using exact target scores
    3. First-order Stein score-balance & tail-envelope probe
    4. Dispersed-basin gradient-ascent scout (missing-mode detector)
    """

    auditor_id = "bayes_afl_auditor"

    def __init__(self, *, n_scouts: int = 8, scout_steps: int = 25) -> None:
        self.n_scouts = n_scouts
        self.scout_steps = scout_steps
        self._probe_med: np.ndarray | None = None
        self._probe_iqr: np.ndarray | None = None
        self.threshold: float = 0.0

    def compute_probes(
        self,
        candidate: UnlabeledAuditInput,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return raw 4-vector of probe statistics [collapse_stall, ksd, score_balance, missing_basin]."""
        x = np.asarray(candidate.draws, dtype=np.float64)
        n, d = x.shape
        w = normalize_weights(n, candidate.log_weights)

        # Probe 1: Weight-collapse & stalled-chain degeneracy
        kish_ess = 1.0 / max(float(np.sum(w * w)), 1e-300)
        ess_deficit = max(0.0, 1.0 - kish_ess / n)
        pareto_k = 0.0
        if candidate.log_weights is not None:
            lw = np.asarray(candidate.log_weights, dtype=np.float64)
            if float(np.ptp(lw)) > 1e-9:
                pareto_k = max(0.0, estimate_pareto_k(lw))
        # Detect stalled / collapsed unique states via nearest-neighbor micro-clustering
        sd = np.std(x, axis=0) + 1e-6
        z_norm = (x - np.median(x, axis=0)[None, :]) / sd[None, :]
        # Subsample for fast pairwise distance
        m_sub = min(n, 160)
        z_sub = z_norm[np.linspace(0, n - 1, m_sub, dtype=int)]
        dmat = cdist(z_sub, z_sub)
        np.fill_diagonal(dmat, np.inf)
        nn_dist = np.min(dmat, axis=1)
        # Fraction of draws nearly identical to another draw (distance < 0.03 in standardized units)
        stall_frac = float(np.mean(nn_dist < 0.03))
        p_collapse_stall = max(ess_deficit * 3.0, max(0.0, pareto_k - 0.5) * 4.0, stall_frac * 5.0)

        # Evaluate target log_density and exact score on candidate draws
        lps, grads = oracle.log_density_gradient_batch(x)
        lps = np.where(np.isfinite(lps), lps, -1e30)
        grads = np.where(np.isfinite(grads), grads, 0.0)

        # Probe 2: IMQ Kernel Stein Discrepancy (catches shift, scale, wrong_jacobian, shuffle, truncation)
        p_ksd = _weighted_imq_ksd(x, grads, w)

        # Probe 3: Multivariate Stein score-balance & cross-covariance identity
        # Under exact p, E[grad log p(x)] = 0 and E[(x - mu) grad log p(x)^T + I_d] = 0
        mean_g = np.sum(w[:, None] * grads, axis=0)
        rms_g = np.sqrt(np.sum(w[:, None] * grads * grads, axis=0)) + 1e-6
        score_mean_stat = float(np.linalg.norm(mean_g / rms_g))
        mu_w = np.sum(w[:, None] * x, axis=0)
        xc = x - mu_w[None, :]
        # Full multivariate Stein matrix (captures both diagonal scale & off-diagonal correlation faults!)
        stein_mat = (xc * w[:, None]).T @ grads + np.eye(d, dtype=np.float64)
        scale_stat = float(np.linalg.norm(stein_mat, ord="fro")) / math.sqrt(d)
        p_score_balance = score_mean_stat + 0.75 * scale_stat

        # Probe 4: Dispersed-basin gradient-ascent scout (catches missing_mode!)
        # Launch short Adam scouts from dispersed points around origin + reflected candidate coords
        starts = np.empty((self.n_scouts, d), dtype=np.float64)
        starts[0] = -mu_w  # reflection probe
        if self.n_scouts > 1:
            starts[1:] = rng.normal(0.0, 3.0, size=(self.n_scouts - 1, d))
        sx = starts.copy()
        m_adam = np.zeros_like(sx)
        v_adam = np.zeros_like(sx)
        s_lps = np.full(self.n_scouts, -1e30, dtype=np.float64)
        for t in range(1, self.scout_steps + 1):
            s_lps, s_gs = oracle.log_density_gradient_batch(sx)
            s_gs = np.where(np.isfinite(s_gs), s_gs, 0.0)
            gn = np.linalg.norm(s_gs, axis=1, keepdims=True)
            s_gs = np.where(gn > 25.0, s_gs * (25.0 / np.maximum(gn, 1e-12)), s_gs)
            m_adam = 0.9 * m_adam + 0.1 * s_gs
            v_adam = 0.99 * v_adam + 0.01 * (s_gs * s_gs)
            m_hat = m_adam / (1.0 - 0.9**t)
            v_hat = v_adam / (1.0 - 0.99**t)
            sx = sx + 0.25 * m_hat / (np.sqrt(v_hat) + 1e-8)

        lp_ref = float(np.quantile(lps, 0.85))
        # Check if any high-density scout endpoint is far from all candidate draws
        missing_score = 0.0
        for i in range(self.n_scouts):
            if s_lps[i] >= lp_ref - 2.0:
                min_dist = float(np.min(np.linalg.norm((x - sx[i : i + 1]) / sd[None, :], axis=1)))
                if min_dist > 2.2:
                    missing_score = max(missing_score, min_dist - 2.2)

        return np.array([p_collapse_stall, p_ksd, p_score_balance, missing_score], dtype=np.float64)

    def _combine(self, raw_probes: np.ndarray) -> float:
        if self._probe_med is None or self._probe_iqr is None:
            return float(np.max(raw_probes))
        z = (raw_probes - self._probe_med) / self._probe_iqr
        return float(np.max(z))

    def fit_calibration(
        self,
        clean_probe_matrix: np.ndarray,
        *,
        target_fpr: float = 0.01,
    ) -> float:
        """Fit per-probe clean standardization + decision threshold on calibration clean nulls."""
        med = np.median(clean_probe_matrix, axis=0)
        q75 = np.quantile(clean_probe_matrix, 0.75, axis=0)
        q25 = np.quantile(clean_probe_matrix, 0.25, axis=0)
        iqr = np.maximum(q75 - q25, 0.05)
        self._probe_med = med
        self._probe_iqr = iqr

        clean_scores = np.array([self._combine(row) for row in clean_probe_matrix], dtype=np.float64)
        q = min(1.0, max(0.90, 1.0 - target_fpr))
        self.threshold = float(np.quantile(clean_scores, q)) * 1.12 + 0.15
        return self.threshold

    def score_candidate(
        self,
        candidate: UnlabeledAuditInput,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> float:
        raw = self.compute_probes(candidate, oracle, rng)
        return self._combine(raw)


# ---------------------------------------------------------------------------
# Calibration + Evaluation runner & report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditReport:
    """Evaluation report for one auditor on held-out faults + fresh multi-sampler clean nulls."""

    auditor_id: str
    threshold: float
    target_fpr: float
    n_clean: int
    k_fp: int
    fpr: float
    fpr_ucb_95: float
    clean_mixture: dict[str, int]
    clean_joint_mixture: dict[str, int]
    n_faults: int
    tpr_overall: float
    tpr_seen: float
    tpr_heldout: float
    tpr_by_family: dict[str, float]
    tpr_by_severity: dict[str, float]
    mean_wall_seconds: float
    mean_n_grad: float


def evaluate_auditor(
    auditor: HMCSMCMMDBaselineAuditor | BayesAFLAuditor,
    targets: Sequence[AuditTarget],
    cal_candidates: Sequence[AuditCandidate],
    eval_candidates: Sequence[AuditCandidate],
    eval_clean_mixture: dict[str, int],
    *,
    eval_clean_joint_mixture: dict[str, int] | None = None,
    target_fpr: float = 0.01,
    seed: int = 202607,
) -> AuditReport:
    """Calibrate auditor on `cal_candidates`, freeze threshold, and evaluate on `eval_candidates`.

    Ground-truth labels stay strictly inside this evaluator; the auditor receives only
    `UnlabeledAuditInput(draws, log_weights)`.
    """
    target_map = {t.target_id: t for t in targets}
    cal_rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 500_009)

    # Phase 1: Calibration on separate calibration split (ONLY CALIBRATION_FAULT_FAMILIES)
    for c in cal_candidates:
        if c.is_fault and c.fault_family not in CALIBRATION_FAULT_FAMILIES:
            raise ValueError(
                f"held-out fault family {c.fault_family!r} leaked into calibration split!"
            )

    if isinstance(auditor, BayesAFLAuditor):
        clean_probes = []
        for c in cal_candidates:
            if not c.is_fault:
                oracle = MeteredAuditOracle(target_map[c.target_id])
                clean_probes.append(auditor.compute_probes(c.to_unlabeled(), oracle, cal_rng))
        threshold = auditor.fit_calibration(np.vstack(clean_probes), target_fpr=target_fpr)
    else:
        clean_scores = []
        for c in cal_candidates:
            if not c.is_fault:
                oracle = MeteredAuditOracle(target_map[c.target_id])
                clean_scores.append(auditor.score_candidate(c.to_unlabeled(), oracle, cal_rng))
        threshold = auditor.calibrate(
            np.asarray(clean_scores, dtype=np.float64),
            target_fpr=target_fpr,
        )

    # Phase 2: Frozen-threshold evaluation on fresh held-out split
    walls: list[float] = []
    grads: list[int] = []
    n_clean = 0
    k_fp = 0
    fault_hits = 0
    fault_total = 0
    seen_hits = 0
    seen_total = 0
    held_hits = 0
    held_total = 0
    fam_hits: dict[str, int] = {}
    fam_total: dict[str, int] = {}
    sev_hits: dict[str, int] = {s: 0 for s in SEVERITIES}
    sev_total: dict[str, int] = {s: 0 for s in SEVERITIES}
    realized_joint: dict[str, int] = {}

    for c in eval_candidates:
        oracle = MeteredAuditOracle(target_map[c.target_id])
        unlabeled = c.to_unlabeled()
        t0 = time.perf_counter()
        sc = auditor.score_candidate(unlabeled, oracle, eval_rng)
        walls.append(time.perf_counter() - t0)
        grads.append(oracle.n_grad)
        flagged = bool(sc > threshold)

        if not c.is_fault:
            n_clean += 1
            if c.clean_sampler is not None:
                key = f"{c.clean_sampler}@{c.target_id}"
                realized_joint[key] = realized_joint.get(key, 0) + 1
            if flagged:
                k_fp += 1
        else:
            fault_total += 1
            if flagged:
                fault_hits += 1
            assert c.fault_family is not None and c.severity is not None
            fam_total[c.fault_family] = fam_total.get(c.fault_family, 0) + 1
            fam_hits[c.fault_family] = fam_hits.get(c.fault_family, 0) + int(flagged)
            sev_total[c.severity] += 1
            sev_hits[c.severity] += int(flagged)
            if c.fault_family in CALIBRATION_FAULT_FAMILIES:
                seen_total += 1
                seen_hits += int(flagged)
            else:
                held_total += 1
                held_hits += int(flagged)

    fpr = k_fp / max(1, n_clean)
    fpr_ucb = clopper_pearson_upper(k_fp, n_clean, confidence=0.95)
    tpr_by_family = {fam: fam_hits[fam] / max(1, fam_total[fam]) for fam in sorted(fam_total)}
    tpr_by_severity = {sev: sev_hits[sev] / max(1, sev_total[sev]) for sev in SEVERITIES if sev_total[sev] > 0}
    joint_mix = dict(eval_clean_joint_mixture) if eval_clean_joint_mixture is not None else realized_joint

    return AuditReport(
        auditor_id=auditor.auditor_id,
        threshold=float(threshold),
        target_fpr=float(target_fpr),
        n_clean=n_clean,
        k_fp=k_fp,
        fpr=float(fpr),
        fpr_ucb_95=float(fpr_ucb),
        clean_mixture=dict(eval_clean_mixture),
        clean_joint_mixture=joint_mix,
        n_faults=fault_total,
        tpr_overall=float(fault_hits / max(1, fault_total)),
        tpr_seen=float(seen_hits / max(1, seen_total)),
        tpr_heldout=float(held_hits / max(1, held_total)),
        tpr_by_family=tpr_by_family,
        tpr_by_severity=tpr_by_severity,
        mean_wall_seconds=float(np.mean(walls)),
        mean_n_grad=float(np.mean(grads)),
    )


def format_audit_reports(reports: Sequence[AuditReport]) -> str:
    """Format AuditReports into clean markdown tables with explicit joint clean-case mixture."""
    if not reports:
        return ""
    mix = reports[0].clean_mixture
    mix_str = ", ".join(f"{k}={v}" for k, v in sorted(mix.items()))
    jmix = reports[0].clean_joint_mixture
    jmix_str = ", ".join(f"{k}={v}" for k, v in sorted(jmix.items()))
    lines = [
        f"### Audit Arena — Clean-Null FPR & Sensitivity (Sampler totals: `{mix_str}`, total `N_clean={reports[0].n_clean}`)",
        f"- Realized joint `(sampler @ target)` mixture: `{jmix_str}`",
        "",
        "| Auditor | FPR (k/N) | 95% CP UCB | TPR Overall | TPR Seen | TPR Held-Out | Mild / Mod / Sev | Mean Wall (ms) | Mean Grads |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for r in reports:
        sev_s = " / ".join(f"{r.tpr_by_severity.get(s, float('nan')):.2f}" for s in SEVERITIES)
        lines.append(
            f"| {r.auditor_id} | {r.fpr:.3f} ({r.k_fp}/{r.n_clean}) | {r.fpr_ucb_95:.4f} | "
            f"{r.tpr_overall:.3f} | {r.tpr_seen:.3f} | {r.tpr_heldout:.3f} | {sev_s} | "
            f"{1e3 * r.mean_wall_seconds:.2f} | {r.mean_n_grad:.0f} |"
        )

    lines.append("")
    lines.append("### Audit Sensitivity (TPR) by Fault Family (Seen vs. Held-Out)")
    fams = sorted({f for r in reports for f in r.tpr_by_family})
    aud_headers = " | ".join(r.auditor_id for r in reports)
    lines.append(f"| Fault Family | Split | {aud_headers} |")
    lines.append("| --- | --- | " + " | ".join(["---:"] * len(reports)) + " |")
    for fam in fams:
        split_lbl = "seen (cal)" if fam in CALIBRATION_FAULT_FAMILIES else "held-out"
        vals = " | ".join(f"{r.tpr_by_family.get(fam, float('nan')):.3f}" for r in reports)
        lines.append(f"| `{fam}` | {split_lbl} | {vals} |")
    return "\n".join(lines)


__all__ = [
    "ALL_FAULT_FAMILIES",
    "AUDIT_CONTRACT",
    "AuditCandidate",
    "AuditReport",
    "AuditTarget",
    "BayesAFLAuditor",
    "CALIBRATION_FAULT_FAMILIES",
    "CLEAN_SAMPLERS",
    "HELDOUT_FAULT_FAMILIES",
    "HMCSMCMMDBaselineAuditor",
    "MeteredAuditOracle",
    "NUTSMMDBaselineAuditor",
    "SEVERITIES",
    "Severity",
    "UnlabeledAuditInput",
    "build_audit_dataset",
    "build_audit_targets",
    "clopper_pearson_upper",
    "evaluate_auditor",
    "format_audit_reports",
    "generate_clean_candidate",
    "generate_fault_candidate",
    "make_audit_bimodal_target",
    "make_audit_correlated_student_t_target",
    "make_audit_skewed_gamma_target",
]
