"""Evidence (`log Z`) benchmark arena for apin v3 (V3_SPEC Section 3.4).

Implements:
- Strictly normalized targets (`propto=False, jacobian=True` on unconstrained coordinates)
  with exact analytical `log Z`.
- Independent cross-algorithm consensus check helper (never split-half of one algorithm).
- Per-run reliability S(b, r) against fixed accuracy rungs (1.0, 0.2, 0.05 nats) +
  replicate RMSE vs. budget.
- Baselines, contenders, and mandatory negative control:
  * Laplace evidence
  * Defensive mixture IS + Meng-Wong bridge sampling
  * Tempered SMC (`nonlinear_annealing` log-Z path)
  * Negative control (additive-constant-shifted / missing-mode estimator)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from .contracts import BudgetSpec, RunStatus, TaskContract, WorkloadSpec

EVIDENCE_CONTRACT = TaskContract(output="evidence", access="blackbox", workload=WorkloadSpec.single())


@dataclass(frozen=True)
class EvidenceRung:
    """Fixed accuracy rung for marginal likelihood |log_Z_hat - log_Z*| (in nats)."""

    name: str
    max_abs_err: float

    def __post_init__(self) -> None:
        if self.max_abs_err <= 0.0 or not math.isfinite(self.max_abs_err):
            raise ValueError(f"max_abs_err must be positive finite, got {self.max_abs_err}")


DEFAULT_EVIDENCE_RUNGS: tuple[EvidenceRung, ...] = (
    EvidenceRung(name="Exploratory", max_abs_err=1.0),
    EvidenceRung(name="Standard", max_abs_err=0.2),
    EvidenceRung(name="Precision", max_abs_err=0.05),
)

DEFAULT_EVIDENCE_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.15, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=0.75, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=3.0, weight=1.0),
)


@dataclass(frozen=True)
class EvidenceCase:
    """Normalized target on unconstrained coordinates with analytical or consensus log Z."""

    case_id: str
    dim: int
    true_log_z: float
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    propto: bool = False
    jacobian: bool = True
    weight: float = 1.0
    reference_source: str = "analytical"
    reference_mcse: float = 0.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.propto:
            raise ValueError("evidence targets must be fully normalized (propto=False)")
        if not self.jacobian:
            raise ValueError("evidence targets must include unconstrained Jacobian (jacobian=True)")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if not math.isfinite(self.true_log_z):
            raise ValueError(f"true_log_z must be finite, got {self.true_log_z}")
        if self.weight <= 0.0 or not math.isfinite(self.weight):
            raise ValueError(f"weight must be positive finite, got {self.weight}")
        if self.reference_source not in ("analytical", "cross_algorithm_consensus"):
            raise ValueError(f"invalid reference_source={self.reference_source!r}")
        if self.reference_mcse < 0.0 or not math.isfinite(self.reference_mcse):
            raise ValueError(f"reference_mcse must be non-negative finite, got {self.reference_mcse}")
        if self.reference_source == "cross_algorithm_consensus" and self.reference_mcse <= 0.0:
            raise ValueError("cross_algorithm_consensus case must publish positive reference_mcse")


class MeteredEvidenceOracle:
    """Parent-owned metered oracle for evidence estimation."""

    def __init__(self, case: EvidenceCase) -> None:
        self._case = case
        self.dim = case.dim
        self.n_grad = 0
        self.batch_calls = 0

    def log_density_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_grad += 1
        lp, g = self._case.logp_grad(np.asarray(x, dtype=np.float64))
        return float(lp), np.asarray(g, dtype=np.float64)

    def log_density_gradient_batch(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(xs, dtype=np.float64)
        self.n_grad += len(arr)
        self.batch_calls += 1
        if self._case.logp_grad_batch is not None:
            lps, gs = self._case.logp_grad_batch(arr)
            return np.asarray(lps, dtype=np.float64), np.asarray(gs, dtype=np.float64)
        lps = np.empty(len(arr), dtype=np.float64)
        gs = np.empty_like(arr)
        for i in range(len(arr)):
            lps[i], gs[i] = self._case.logp_grad(arr[i])
        return lps, gs

    @property
    def counts(self) -> dict[str, int]:
        return {"n_grad": self.n_grad, "batch_calls": self.batch_calls}


@dataclass(frozen=True)
class EvidenceSubmission:
    """Single independent evidence run result."""

    case_id: str
    method_id: str
    run_id: int
    wall_seconds: float
    log_z_hat: float
    mcse: float | None = None
    status: RunStatus = "ok"
    oracle_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class EvidenceConsensusReport:
    """Cross-algorithm consensus verification between two independent algorithms."""

    case_id: str
    method_a: str
    method_b: str
    log_z_a: float
    mcse_a: float
    log_z_b: float
    mcse_b: float
    abs_diff: float
    combined_mcse: float
    z_score: float
    z_crit: float
    agreed: bool
    pooled_log_z: float
    pooled_mcse: float


def check_evidence_consensus(
    case_id: str,
    method_a: str,
    log_z_a: float,
    mcse_a: float,
    method_b: str,
    log_z_b: float,
    mcse_b: float,
    *,
    z_crit: float = 3.0,
) -> EvidenceConsensusReport:
    """Verify two distinct independent algorithms agree within stated MCSE.

    Never accepts split-half runs of the same algorithm (`method_a == method_b`).
    """
    if method_a.strip() == method_b.strip():
        raise ValueError(
            f"consensus requires two distinct independent algorithms, got {method_a!r} twice"
        )
    if not (math.isfinite(log_z_a) and math.isfinite(log_z_b)):
        raise ValueError("log_z estimates must be finite")
    if not (mcse_a > 0.0 and math.isfinite(mcse_a) and mcse_b > 0.0 and math.isfinite(mcse_b)):
        raise ValueError("both mcse_a and mcse_b must be positive finite")
    if not (z_crit > 0.0 and math.isfinite(z_crit)):
        raise ValueError("z_crit must be positive finite")

    abs_diff = abs(log_z_a - log_z_b)
    combined_mcse = math.hypot(mcse_a, mcse_b)
    z_score = abs_diff / combined_mcse
    agreed = z_score <= z_crit

    inv_va = 1.0 / (mcse_a * mcse_a)
    inv_vb = 1.0 / (mcse_b * mcse_b)
    pooled_log_z = (inv_va * log_z_a + inv_vb * log_z_b) / (inv_va + inv_vb)
    pooled_mcse = math.sqrt(1.0 / (inv_va + inv_vb))

    return EvidenceConsensusReport(
        case_id=case_id,
        method_a=method_a,
        method_b=method_b,
        log_z_a=float(log_z_a),
        mcse_a=float(mcse_a),
        log_z_b=float(log_z_b),
        mcse_b=float(mcse_b),
        abs_diff=float(abs_diff),
        combined_mcse=float(combined_mcse),
        z_score=float(z_score),
        z_crit=float(z_crit),
        agreed=agreed,
        pooled_log_z=float(pooled_log_z),
        pooled_mcse=float(pooled_mcse),
    )


# ---------------------------------------------------------------------------
# Analytical normalized evidence cases (propto=False, jacobian=True)
# ---------------------------------------------------------------------------


def make_conjugate_blr_case(dim: int = 6, n_obs: int = 40, seed: int = 101) -> EvidenceCase:
    """Conjugate Bayesian linear regression with exact marginal likelihood log p(y)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_obs, dim))
    theta_true = rng.normal(0.0, 0.7, size=dim)
    sigma = 0.8
    tau = 1.5
    y = X @ theta_true + rng.normal(0.0, sigma, size=n_obs)

    # Exact marginal y ~ N(0, sigma^2 I + tau^2 X X^T)
    cov_y = (sigma * sigma) * np.eye(n_obs) + (tau * tau) * (X @ X.T)
    chol_y = np.linalg.cholesky(cov_y)
    alpha_y = np.linalg.solve(chol_y, y)
    log_det_y = 2.0 * float(np.sum(np.log(np.diag(chol_y))))
    true_log_z = -0.5 * (n_obs * math.log(2.0 * math.pi) + log_det_y + float(alpha_y @ alpha_y))

    inv_s2 = 1.0 / (sigma * sigma)
    inv_t2 = 1.0 / (tau * tau)
    c_prior = -0.5 * dim * math.log(2.0 * math.pi * tau * tau)
    c_lik = -0.5 * n_obs * math.log(2.0 * math.pi * sigma * sigma)
    c_total = c_prior + c_lik

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        resid = y[None, :] - xs @ X.T  # (N, n_obs)
        lp = c_total - 0.5 * inv_t2 * np.sum(xs * xs, axis=1) - 0.5 * inv_s2 * np.sum(resid * resid, axis=1)
        g = -inv_t2 * xs + inv_s2 * (resid @ X)
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    return EvidenceCase(
        case_id=f"conjugate_blr_{dim}d",
        dim=dim,
        true_log_z=true_log_z,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        propto=False,
        jacobian=True,
        description="Conjugate Bayesian linear regression with exact marginal likelihood.",
    )


def make_separated_gmm_case(dim: int = 4, true_log_z: float = 1.75) -> EvidenceCase:
    """Separated 2-mode Gaussian mixture with exact log Z (single-mode Laplace misses mass)."""
    w1, w2 = 0.35, 0.65
    mu1 = np.zeros(dim, dtype=np.float64)
    mu2 = np.zeros(dim, dtype=np.float64)
    mu1[0] = -3.8
    mu2[0] = 3.8
    s1 = 0.65
    s2 = 0.75
    log_c1 = true_log_z + math.log(w1) - 0.5 * dim * math.log(2.0 * math.pi * s1 * s1)
    log_c2 = true_log_z + math.log(w2) - 0.5 * dim * math.log(2.0 * math.pi * s2 * s2)
    inv_v1 = 1.0 / (s1 * s1)
    inv_v2 = 1.0 / (s2 * s2)

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d1 = xs - mu1[None, :]
        d2 = xs - mu2[None, :]
        lp1 = log_c1 - 0.5 * inv_v1 * np.sum(d1 * d1, axis=1)
        lp2 = log_c2 - 0.5 * inv_v2 * np.sum(d2 * d2, axis=1)
        m = np.maximum(lp1, lp2)
        lp = m + np.log(np.exp(lp1 - m) + np.exp(lp2 - m))
        r1 = np.exp(lp1 - lp)[:, None]
        r2 = np.exp(lp2 - lp)[:, None]
        g = r1 * (-inv_v1 * d1) + r2 * (-inv_v2 * d2)
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    return EvidenceCase(
        case_id=f"separated_gmm_{dim}d",
        dim=dim,
        true_log_z=true_log_z,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        propto=False,
        jacobian=True,
        description="Separated asymmetric 2-mode Gaussian mixture with exact log Z.",
    )


def make_student_t_case(dim: int = 5, nu: float = 3.5, true_log_z: float = -3.25) -> EvidenceCase:
    """Correlated heavy-tailed multivariate Student-t with exact log Z."""
    idx = np.arange(dim)
    cov = 0.6 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    inv_cov = np.linalg.inv(cov)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    mu = np.linspace(-0.5, 0.5, dim)
    log_norm = (
        true_log_z
        + float(gammaln(0.5 * (nu + dim)) - gammaln(0.5 * nu))
        - 0.5 * dim * math.log(nu * math.pi)
        - 0.5 * log_det
    )

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = xs - mu[None, :]
        z = diff @ inv_cov
        q = np.sum(diff * z, axis=1)
        lp = log_norm - 0.5 * (nu + dim) * np.log1p(q / nu)
        g = -((nu + dim) / (nu + q))[:, None] * z
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    return EvidenceCase(
        case_id=f"student_t_{dim}d",
        dim=dim,
        true_log_z=true_log_z,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        propto=False,
        jacobian=True,
        description="Correlated heavy-tailed multivariate Student-t (nu=3.5) with exact log Z.",
    )


def make_coupled_rosenbrock_case(true_log_z: float = 0.85) -> EvidenceCase:
    """Exact 4D coupled Rosenbrock-banana via autoregressive conditionals (exact log Z)."""
    s0, s1 = 1.3, 0.35
    s2, s3 = 1.1, 0.40
    b1, b2 = 0.65, 0.55
    c_norm = (
        true_log_z
        - 0.5 * (
            math.log(2.0 * math.pi * s0 * s0)
            + math.log(2.0 * math.pi * s1 * s1)
            + math.log(2.0 * math.pi * s2 * s2)
            + math.log(2.0 * math.pi * s3 * s3)
        )
    )
    inv_v0, inv_v1, inv_v2, inv_v3 = 1.0 / s0**2, 1.0 / s1**2, 1.0 / s2**2, 1.0 / s3**2

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, x1, x2, x3 = xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3]
        r1 = x1 - b1 * (x0 * x0 - s0 * s0)
        r3 = x3 - b2 * (x2 * x2 - s2 * s2)
        lp = c_norm - 0.5 * (inv_v0 * x0 * x0 + inv_v1 * r1 * r1 + inv_v2 * x2 * x2 + inv_v3 * r3 * r3)
        g = np.empty_like(xs)
        g[:, 0] = -inv_v0 * x0 + inv_v1 * r1 * (2.0 * b1 * x0)
        g[:, 1] = -inv_v1 * r1
        g[:, 2] = -inv_v2 * x2 + inv_v3 * r3 * (2.0 * b2 * x2)
        g[:, 3] = -inv_v3 * r3
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    return EvidenceCase(
        case_id="coupled_rosenbrock_4d",
        dim=4,
        true_log_z=true_log_z,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        propto=False,
        jacobian=True,
        description="Exact 4D coupled Rosenbrock-banana with exact analytical normalizing constant.",
    )


def make_log_gamma_jacobian_case(true_log_z: float = -1.40) -> EvidenceCase:
    """3D positive-constrained Gamma variables in unconstrained log space with exact Jacobian."""
    alphas = np.array([2.5, 4.0, 6.0], dtype=np.float64)
    betas = np.array([1.2, 2.0, 1.5], dtype=np.float64)
    # phi_j ~ Gamma(alpha_j, beta_j), x_j = log(phi_j), |dphi/dx| = exp(x_j)
    # log p(x) = sum_j [alpha_j log(beta_j) - lgamma(alpha_j) + alpha_j x_j - beta_j exp(x_j)]
    c_norm = true_log_z + float(np.sum(alphas * np.log(betas) - gammaln(alphas)))

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(over="ignore", invalid="ignore"):
            ex = np.exp(xs)
            term = alphas[None, :] * xs - betas[None, :] * ex
            # For x -> +inf, exp(x) = +inf so alpha*x - beta*exp(x) = -inf (exact finite-mass tail).
            term = np.where(np.isposinf(ex), -np.inf, term)
            lp = c_norm + np.sum(term, axis=1)
            g = alphas[None, :] - betas[None, :] * ex
            g = np.where(np.isposinf(ex), -np.inf, g)
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    return EvidenceCase(
        case_id="log_gamma_jacobian_3d",
        dim=3,
        true_log_z=true_log_z,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        propto=False,
        jacobian=True,
        description="3D unconstrained log-Gamma target verifying exact Jacobian normalization.",
    )


def build_consensus_evidence_case(
    case_id: str,
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    consensus: EvidenceConsensusReport,
    *,
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    weight: float = 1.0,
    description: str = "",
) -> EvidenceCase:
    """Qualify a non-analytical normalized target via independent cross-algorithm consensus."""
    if consensus.case_id != case_id:
        raise ValueError(
            f"consensus report case_id={consensus.case_id!r} does not match target case_id={case_id!r}"
        )
    if not consensus.agreed:
        raise ValueError(
            f"cannot qualify case {case_id!r}: independent consensus failed "
            f"(z={consensus.z_score:.2f} > {consensus.z_crit:.2f})"
        )
    return EvidenceCase(
        case_id=case_id,
        dim=dim,
        true_log_z=consensus.pooled_log_z,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
        propto=False,
        jacobian=True,
        weight=weight,
        reference_source="cross_algorithm_consensus",
        reference_mcse=consensus.pooled_mcse,
        description=description
        or f"Cross-algorithm verified ({consensus.method_a} vs {consensus.method_b}, mcse={consensus.pooled_mcse:.4f}).",
    )


def make_logistic_regression_consensus_case(
    dim: int = 3,
    n_obs: int = 32,
    seed: int = 109,
    *,
    n_cert_runs: int = 4,
) -> tuple[EvidenceCase, EvidenceConsensusReport]:
    """Non-analytical Bayesian logistic regression qualified by independent SMC + Bridge consensus."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.9, size=(n_obs, dim))
    theta_true = rng.normal(0.0, 0.7, size=dim)
    logits_true = X @ theta_true
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    y = rng.binomial(1, probs_true).astype(np.float64)

    tau = 1.5
    inv_t2 = 1.0 / (tau * tau)
    c_prior = -0.5 * dim * math.log(2.0 * math.pi * tau * tau)

    def logp_grad_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eta = xs @ X.T  # (N, n_obs)
        # Stable log-likelihood: y*eta - log(1 + exp(eta))
        log_lik = np.sum(y[None, :] * eta - np.logaddexp(0.0, eta), axis=1)
        lp = c_prior - 0.5 * inv_t2 * np.sum(xs * xs, axis=1) + log_lik
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        g = -inv_t2 * xs + (y[None, :] - sig) @ X
        return lp, g

    def logp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = logp_grad_batch(x[None, :])
        return float(lp[0]), g[0]

    # Certify reference log Z via two distinct independent algorithms (Bridge + Tempered SMC)
    probe_case = EvidenceCase(
        case_id=f"logistic_consensus_{dim}d",
        dim=dim,
        true_log_z=0.0,
        logp_grad=logp_grad,
        logp_grad_batch=logp_grad_batch,
    )
    smc_vals: list[float] = []
    bridge_vals: list[float] = []
    for r in range(n_cert_runs):
        o_smc = MeteredEvidenceOracle(probe_case)
        lz_s, _ = estimate_tempered_smc_evidence(o_smc, np.random.default_rng(seed * 100 + r), n_particles=600)
        smc_vals.append(lz_s)
        o_br = MeteredEvidenceOracle(probe_case)
        lz_b, _ = estimate_defensive_is_bridge_evidence(
            o_br, np.random.default_rng(seed * 100 + 50 + r), n_samples=2000
        )
        bridge_vals.append(lz_b)

    se_s = max(1e-3, float(np.std(smc_vals, ddof=1) / math.sqrt(len(smc_vals))))
    se_b = max(1e-3, float(np.std(bridge_vals, ddof=1) / math.sqrt(len(bridge_vals))))
    cons = check_evidence_consensus(
        probe_case.case_id,
        "tempered_smc",
        float(np.mean(smc_vals)),
        se_s,
        "defensive_is_bridge",
        float(np.mean(bridge_vals)),
        se_b,
    )
    certified_case = build_consensus_evidence_case(
        probe_case.case_id,
        dim,
        logp_grad,
        cons,
        logp_grad_batch=logp_grad_batch,
        description=(
            f"{dim}D Bayesian logistic regression (non-analytical; certified by independent "
            f"tempered_smc vs defensive_is_bridge consensus, pooled MCSE={cons.pooled_mcse:.4f})."
        ),
    )
    return certified_case, cons


def build_evidence_panel(*, include_consensus_case: bool = False) -> tuple[EvidenceCase, ...]:
    """Return the default 5-case analytical evidence panel (optionally +1 consensus-certified case)."""
    base: list[EvidenceCase] = [
        make_conjugate_blr_case(),
        make_separated_gmm_case(),
        make_student_t_case(),
        make_coupled_rosenbrock_case(),
        make_log_gamma_jacobian_case(),
    ]
    if include_consensus_case:
        cert_case, _ = make_logistic_regression_consensus_case()
        base.append(cert_case)
    return tuple(base)


# ---------------------------------------------------------------------------
# Evidence estimators (baselines, contenders, negative control)
# ---------------------------------------------------------------------------


def estimate_laplace_evidence(
    oracle: MeteredEvidenceOracle,
    rng: np.random.Generator,
    *,
    n_starts: int = 3,
    fd_eps: float = 1e-4,
) -> tuple[float, float | None]:
    """Laplace approximation around the best local mode found by L-BFGS-B."""
    d = oracle.dim

    def neg_lp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = oracle.log_density_gradient(x)
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            return 1e30, np.zeros(d, dtype=np.float64)
        return -lp, -g

    best_x = np.zeros(d, dtype=np.float64)
    best_lp = -math.inf
    starts = [np.zeros(d, dtype=np.float64)] + [
        rng.normal(0.0, 2.0, size=d) for _ in range(max(0, n_starts - 1))
    ]
    for x0 in starts:
        res = minimize(neg_lp_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 80})
        lp_cand = -float(res.fun)
        if math.isfinite(lp_cand) and lp_cand > best_lp:
            best_lp = lp_cand
            best_x = np.asarray(res.x, dtype=np.float64)

    # Central finite-difference Hessian of -log p at best_x
    neg_hess = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        ej = np.zeros(d, dtype=np.float64)
        ej[j] = fd_eps
        _, gp = oracle.log_density_gradient(best_x + ej)
        _, gm = oracle.log_density_gradient(best_x - ej)
        neg_hess[:, j] = -(gp - gm) / (2.0 * fd_eps)
    neg_hess = 0.5 * (neg_hess + neg_hess.T)
    eigvals = np.linalg.eigvalsh(neg_hess)
    eigvals = np.maximum(eigvals, 1e-6)
    log_det = float(np.sum(np.log(eigvals)))
    log_z_hat = best_lp + 0.5 * d * math.log(2.0 * math.pi) - 0.5 * log_det
    return float(log_z_hat), None


def _mvt_logpdf_full(x: np.ndarray, mu: np.ndarray, cov: np.ndarray, nu: float) -> np.ndarray:
    d = mu.size
    chol = np.linalg.cholesky(cov)
    diff = x - mu[None, :]
    sol = np.linalg.solve(chol, diff.T)
    q = np.sum(sol * sol, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    if not math.isfinite(nu):
        return -0.5 * (d * math.log(2.0 * math.pi) + log_det + q)
    c = float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu)) - 0.5 * d * math.log(nu * math.pi) - 0.5 * log_det
    return c - 0.5 * (nu + d) * np.log1p(q / nu)


def _sample_mvt_full(rng: np.random.Generator, n: int, mu: np.ndarray, cov: np.ndarray, nu: float) -> np.ndarray:
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, mu.size)) @ chol.T
    if not math.isfinite(nu):
        return mu[None, :] + z
    g = rng.chisquare(nu, size=n) / nu
    return mu[None, :] + z / np.sqrt(g)[:, None]


def estimate_defensive_is_bridge_evidence(
    oracle: MeteredEvidenceOracle,
    rng: np.random.Generator,
    *,
    n_samples: int = 1600,
    n_starts: int = 6,
) -> tuple[float, float]:
    """Multi-mode defensive Student-t mixture IS + Meng-Wong bridge refinement."""
    d = oracle.dim

    def neg_lp_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = oracle.log_density_gradient(x)
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            return 1e30, np.zeros(d, dtype=np.float64)
        return -lp, -g

    starts = [np.zeros(d, dtype=np.float64)] + [
        rng.normal(0.0, 2.5, size=d) for _ in range(max(0, n_starts - 1))
    ]
    modes: list[tuple[float, np.ndarray]] = []
    for x0 in starts:
        res = minimize(neg_lp_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
        x_hat = np.asarray(res.x, dtype=np.float64)
        lp_hat = -float(res.fun)
        if not (math.isfinite(lp_hat) and np.all(np.isfinite(x_hat))):
            continue
        if all(np.linalg.norm(x_hat - m[1]) > 0.75 for m in modes):
            modes.append((lp_hat, x_hat))
    if not modes:
        modes = [(0.0, np.zeros(d, dtype=np.float64))]
    modes.sort(key=lambda t: t[0], reverse=True)
    modes = modes[:3]

    # Build defensive Student-t mixture components around discovered modes + broad component
    comps: list[tuple[np.ndarray, np.ndarray, float]] = []
    for _, mu in modes:
        neg_hess = np.zeros((d, d), dtype=np.float64)
        eps = 1e-4
        for j in range(d):
            ej = np.zeros(d, dtype=np.float64)
            ej[j] = eps
            _, gp = oracle.log_density_gradient(mu + ej)
            _, gm = oracle.log_density_gradient(mu - ej)
            neg_hess[:, j] = -(gp - gm) / (2.0 * eps)
        neg_hess = 0.5 * (neg_hess + neg_hess.T)
        eigvals, eigvecs = np.linalg.eigh(neg_hess)
        eigvals = np.clip(eigvals, 0.05, 1e4)
        cov = (eigvecs * (1.25 / eigvals)) @ eigvecs.T + 1e-4 * np.eye(d)
        comps.append((mu, cov, 4.0))
    # Broad defensive component
    comps.append((np.zeros(d, dtype=np.float64), 9.0 * np.eye(d), 3.0))

    n_comp = len(comps)
    comp_w = np.full(n_comp, 0.85 / max(1, n_comp - 1), dtype=np.float64)
    comp_w[-1] = 0.15
    comp_w /= np.sum(comp_w)
    log_comp_w = np.log(comp_w)

    counts = rng.multinomial(n_samples, comp_w)
    chunks = [
        _sample_mvt_full(rng, int(c), mu, cov, nu)
        for c, (mu, cov, nu) in zip(counts, comps)
        if c > 0
    ]
    xs = np.vstack(chunks)
    lps, _ = oracle.log_density_gradient_batch(xs)
    lps = np.where(np.isfinite(lps), lps, -1e30)

    log_q_mat = np.column_stack(
        [log_comp_w[k] + _mvt_logpdf_full(xs, mu, cov, nu) for k, (mu, cov, nu) in enumerate(comps)]
    )
    log_q = logsumexp(log_q_mat, axis=1)
    log_ratios = lps - log_q
    log_z_is = float(logsumexp(log_ratios) - math.log(len(log_ratios)))

    # Self-normalized SIR draw set from target + Meng-Wong bridge fixed-point refinement
    w_is = np.exp(log_ratios - float(logsumexp(log_ratios)))
    n_post = n_samples // 2
    positions = (rng.random() + np.arange(n_post)) / n_post
    cdf = np.cumsum(w_is)
    cdf[-1] = 1.0
    post_idx = np.searchsorted(cdf, positions)
    l_post = log_ratios[post_idx]
    l_prop = log_ratios

    log_r = log_z_is
    s1 = len(l_post) / (len(l_post) + len(l_prop))
    s2 = len(l_prop) / (len(l_post) + len(l_prop))
    for _ in range(30):
        # log(num) = log mean over prop of exp(l_prop) / (s1 exp(l_prop) + s2 exp(log_r))
        denom_prop = np.logaddexp(math.log(s1) + l_prop, math.log(s2) + log_r)
        num = float(logsumexp(l_prop - denom_prop) - math.log(len(l_prop)))
        denom_post = np.logaddexp(math.log(s1) + l_post, math.log(s2) + log_r)
        den = float(logsumexp(-denom_post) - math.log(len(l_post)))
        log_r_new = num - den
        if abs(log_r_new - log_r) < 1e-8:
            log_r = log_r_new
            break
        log_r = log_r_new

    # Delta-method MCSE from importance weights
    ratios_scaled = np.exp(log_ratios - log_z_is)
    var_rel = float(np.var(ratios_scaled, ddof=1)) / len(ratios_scaled)
    mcse = max(1e-4, math.sqrt(max(var_rel, 1e-10)))
    return float(log_r), float(mcse)


def estimate_tempered_smc_evidence(
    oracle: MeteredEvidenceOracle,
    rng: np.random.Generator,
    *,
    n_particles: int = 512,
    prior_scale: float = 3.0,
    target_ess_ratio: float = 0.78,
    max_stages: int = 20,
    n_rejuv: int = 2,
    n_leapfrog: int = 4,
    step_size: float = 0.35,
) -> tuple[float, float]:
    """Tempered SMC (`nonlinear_annealing` log-Z path) with incremental log-Z accumulation."""
    d = oracle.dim
    inv_prior_var = 1.0 / (prior_scale * prior_scale)
    log_prior_norm = -0.5 * d * math.log(2.0 * math.pi * prior_scale * prior_scale)

    def _prior_lp(xs: np.ndarray) -> np.ndarray:
        return log_prior_norm - 0.5 * inv_prior_var * np.sum(xs * xs, axis=1)

    def _eval_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lps, gs = oracle.log_density_gradient_batch(xs)
        lps = np.where(np.isfinite(lps), lps, -1e30)
        gs = np.where(np.isfinite(gs), gs, 0.0)
        return lps, gs

    particles = rng.normal(0.0, prior_scale, size=(n_particles, d))
    log_w = np.full(n_particles, -math.log(n_particles), dtype=np.float64)
    target_lps, target_grads = _eval_batch(particles)

    beta = 0.0
    stage = 0
    eps = step_size
    log_z_acc = 0.0
    var_log_z_acc = 0.0

    while beta < 1.0 and stage < max_stages:
        stage += 1
        prior_lps = _prior_lp(particles)
        delta_lp = target_lps - prior_lps

        if stage == max_stages:
            beta_next = 1.0
        else:
            lo, hi = beta, 1.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                lw_cand = log_w + (mid - beta) * delta_lp
                lw_norm = lw_cand - float(logsumexp(lw_cand))
                ess_cand = 1.0 / float(np.sum(np.exp(2.0 * lw_norm)))
                if ess_cand >= target_ess_ratio * n_particles:
                    lo = mid
                else:
                    hi = mid
            min_step = (1.0 - beta) / max(1, (max_stages - stage + 1))
            beta_next = 1.0 if (1.0 - lo) < 2e-3 else max(lo, beta + 0.35 * min_step)
            beta_next = min(beta_next, 1.0)

        inc_lw = (beta_next - beta) * delta_lp
        lw_unnorm = log_w + inc_lw
        # Incremental log(Z_t / Z_{t-1}) = log sum_i w_i^{(t-1)} exp(inc_lw_i)
        log_z_step = float(logsumexp(lw_unnorm))
        log_z_acc += log_z_step
        log_w = lw_unnorm - log_z_step
        beta = beta_next

        w = np.exp(log_w)
        ess = 1.0 / float(np.sum(w * w))
        # Approximate per-step variance of log Z increment
        var_log_z_acc += max(0.0, (1.0 / max(ess, 1.0)) - (1.0 / n_particles))

        if ess < 0.85 * n_particles and beta < 1.0:
            positions = (rng.random() + np.arange(n_particles)) / n_particles
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            idx = np.searchsorted(cdf, positions)
            particles = particles[idx].copy()
            target_lps = target_lps[idx].copy()
            target_grads = target_grads[idx].copy()
            log_w = np.full(n_particles, -math.log(n_particles), dtype=np.float64)

        if beta < 1.0:
            p_var = np.var(particles, axis=0)
            inv_mass = np.clip(p_var, 0.04, 25.0)
            sqrt_mass = 1.0 / np.sqrt(inv_mass)

            acc_total = 0
            for _ in range(n_rejuv):
                p0 = rng.standard_normal((n_particles, d)) * sqrt_mass[None, :]
                k0 = 0.5 * np.sum(inv_mass[None, :] * p0 * p0, axis=1)
                plp0 = _prior_lp(particles)
                lp_cur = beta * target_lps + (1.0 - beta) * plp0
                g_cur = beta * target_grads - (1.0 - beta) * inv_prior_var * particles

                q_new = particles.copy()
                p_new = p0 + 0.5 * eps * g_cur
                t_lps_new = target_lps
                t_gs_new = target_grads
                for step in range(n_leapfrog):
                    q_new = q_new + eps * (inv_mass[None, :] * p_new)
                    t_lps_new, t_gs_new = _eval_batch(q_new)
                    g_new = beta * t_gs_new - (1.0 - beta) * inv_prior_var * q_new
                    if step != n_leapfrog - 1:
                        p_new = p_new + eps * g_new
                p_new = p_new + 0.5 * eps * g_new

                plp1 = _prior_lp(q_new)
                lp_new = beta * t_lps_new + (1.0 - beta) * plp1
                k1 = 0.5 * np.sum(inv_mass[None, :] * p_new * p_new, axis=1)
                log_alpha = (lp_new - k1) - (lp_cur - k0)
                accept = np.isfinite(log_alpha) & (
                    np.log(rng.random(n_particles)) < np.minimum(0.0, log_alpha)
                )
                particles[accept] = q_new[accept]
                target_lps[accept] = t_lps_new[accept]
                target_grads[accept] = t_gs_new[accept]
                acc_total += int(np.sum(accept))

            acc_rate = acc_total / max(1, n_particles * n_rejuv)
            eps = float(np.clip(eps * math.exp(0.35 * (acc_rate - 0.65)), 0.02, 1.0))

    mcse = max(1e-3, math.sqrt(max(var_log_z_acc, 1.0 / n_particles)))
    return float(log_z_acc), float(mcse)


def estimate_negative_control_shifted_evidence(
    oracle: MeteredEvidenceOracle,
    rng: np.random.Generator,
    *,
    additive_shift: float = 2.5,
) -> tuple[float, float | None]:
    """Negative control: Laplace evidence shifted by a bogus additive constant (+2.5 nats)."""
    log_z, _ = estimate_laplace_evidence(oracle, rng, n_starts=1)
    return float(log_z + additive_shift), None


EvidenceMethodFn = Callable[[MeteredEvidenceOracle, np.random.Generator], tuple[float, float | None]]


def run_evidence_method(
    case: EvidenceCase,
    method_id: str,
    method_fn: EvidenceMethodFn,
    *,
    run_id: int,
    seed: int,
) -> EvidenceSubmission:
    """Execute one independent evidence run under the metered oracle."""
    oracle = MeteredEvidenceOracle(case)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    try:
        log_z_hat, mcse = method_fn(oracle, rng)
        wall = time.perf_counter() - t0
        if not math.isfinite(log_z_hat):
            return EvidenceSubmission(
                case_id=case.case_id,
                method_id=method_id,
                run_id=run_id,
                wall_seconds=wall,
                log_z_hat=float("nan"),
                mcse=mcse,
                status="invalid",
                oracle_counts=oracle.counts,
                error="non-finite log_z_hat",
            )
        return EvidenceSubmission(
            case_id=case.case_id,
            method_id=method_id,
            run_id=run_id,
            wall_seconds=wall,
            log_z_hat=float(log_z_hat),
            mcse=mcse,
            status="ok",
            oracle_counts=oracle.counts,
        )
    except Exception as exc:
        wall = time.perf_counter() - t0
        return EvidenceSubmission(
            case_id=case.case_id,
            method_id=method_id,
            run_id=run_id,
            wall_seconds=wall,
            log_z_hat=float("nan"),
            status="crash",
            oracle_counts=oracle.counts,
            error=f"{type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------------------
# Scoring: S(b, r) + replicate RMSE vs. budget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceCaseSummary:
    method_id: str
    case_id: str
    n_runs: int
    n_ok: int
    true_log_z: float
    reference_source: str
    reference_mcse: float
    mean_log_z_hat: float
    rmse: float
    median_abs_err: float
    p90_abs_err: float
    per_run_abs_errors: tuple[float, ...]
    rmse_by_budget: dict[str, float]
    completed_by_budget: dict[str, int]
    median_wall_s: float
    mean_n_grad: float


@dataclass(frozen=True)
class EvidenceScorecard:
    budgets: tuple[BudgetSpec, ...]
    rungs: tuple[EvidenceRung, ...]
    methods: tuple[str, ...]
    s_table: dict[tuple[str, str, str], float]  # (method_id, rung_name, budget_name) -> S(b, r)
    avg_s: dict[tuple[str, str], float]  # (method_id, rung_name) -> weighted avg S(b, r)
    case_summaries: tuple[EvidenceCaseSummary, ...]
    excluded_case_rungs: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)


def score_evidence_benchmark(
    cases: Sequence[EvidenceCase],
    submissions: Sequence[EvidenceSubmission],
    *,
    budgets: Sequence[BudgetSpec] = DEFAULT_EVIDENCE_BUDGETS,
    rungs: Sequence[EvidenceRung] = DEFAULT_EVIDENCE_RUNGS,
) -> EvidenceScorecard:
    """Compute per-run reliability S(b, r), per-run errors, and replicate RMSE by budget."""
    case_map = {c.case_id: c for c in cases}
    if sum(c.weight for c in cases) <= 0.0:
        raise ValueError("total case weight must be positive")

    methods = tuple(dict.fromkeys(s.method_id for s in submissions))
    by_mc: dict[tuple[str, str], list[EvidenceSubmission]] = {}
    for sub in submissions:
        if sub.case_id not in case_map:
            raise ValueError(f"submission references unknown case_id={sub.case_id!r}")
        by_mc.setdefault((sub.method_id, sub.case_id), []).append(sub)

    # Reference-resolution discipline: exclude (case, rung) for ALL methods if 4*mcse > max_abs_err
    excluded: list[tuple[str, str, str]] = []
    eligible_cases_by_rung: dict[str, list[EvidenceCase]] = {}
    for r in rungs:
        elig = []
        for c in cases:
            if c.reference_mcse > 0.0 and 4.0 * c.reference_mcse > r.max_abs_err:
                excluded.append(
                    (c.case_id, r.name, f"4*reference_mcse={4.0 * c.reference_mcse:.4f} > {r.max_abs_err:g}")
                )
            else:
                elig.append(c)
        eligible_cases_by_rung[r.name] = elig

    s_table: dict[tuple[str, str, str], float] = {}
    avg_s: dict[tuple[str, str], float] = {}
    b_weight_sum = sum(b.weight for b in budgets)

    for m in methods:
        for r in rungs:
            elig_cases = eligible_cases_by_rung[r.name]
            elig_w = sum(c.weight for c in elig_cases)
            weighted_sum = 0.0
            for b in budgets:
                if elig_w <= 0.0:
                    s_table[(m, r.name, b.name)] = float("nan")
                    continue
                score = 0.0
                for c in elig_cases:
                    runs = by_mc.get((m, c.case_id), [])
                    if not runs:
                        continue
                    passes = sum(
                        1
                        for s in runs
                        if s.status == "ok"
                        and math.isfinite(s.log_z_hat)
                        and s.wall_seconds <= b.max_seconds
                        and abs(s.log_z_hat - c.true_log_z) <= r.max_abs_err
                    )
                    score += (c.weight / elig_w) * (passes / len(runs))
                s_table[(m, r.name, b.name)] = float(score)
                weighted_sum += b.weight * score
            avg_s[(m, r.name)] = float(weighted_sum / b_weight_sum) if elig_w > 0.0 else float("nan")

    summaries: list[EvidenceCaseSummary] = []
    for m in methods:
        for c in cases:
            runs = by_mc.get((m, c.case_id), [])
            ok_runs = [s for s in runs if s.status == "ok" and math.isfinite(s.log_z_hat)]
            per_run_errs = tuple(
                float(abs(s.log_z_hat - c.true_log_z))
                if (s.status == "ok" and math.isfinite(s.log_z_hat))
                else float("inf")
                for s in runs
            )
            if ok_runs:
                hats = np.array([s.log_z_hat for s in ok_runs], dtype=np.float64)
                errs = np.abs(hats - c.true_log_z)
                rmse = float(np.sqrt(np.mean((hats - c.true_log_z) ** 2)))
                med_err = float(np.median(errs))
                p90_err = float(np.quantile(errs, 0.90))
                mean_hat = float(np.mean(hats))
            else:
                rmse = med_err = p90_err = mean_hat = float("nan")

            rmse_by_b: dict[str, float] = {}
            completed_by_b: dict[str, int] = {}
            for b in budgets:
                b_ok = [s for s in ok_runs if s.wall_seconds <= b.max_seconds]
                completed_by_b[b.name] = len(b_ok)
                if b_ok:
                    b_hats = np.array([s.log_z_hat for s in b_ok], dtype=np.float64)
                    rmse_by_b[b.name] = float(np.sqrt(np.mean((b_hats - c.true_log_z) ** 2)))
                else:
                    rmse_by_b[b.name] = float("nan")

            walls = np.array([s.wall_seconds for s in runs], dtype=np.float64) if runs else np.array([float("nan")])
            grads = np.array([s.oracle_counts.get("n_grad", 0) for s in runs], dtype=np.float64) if runs else np.array([0.0])
            summaries.append(
                EvidenceCaseSummary(
                    method_id=m,
                    case_id=c.case_id,
                    n_runs=len(runs),
                    n_ok=len(ok_runs),
                    true_log_z=c.true_log_z,
                    reference_source=c.reference_source,
                    reference_mcse=c.reference_mcse,
                    mean_log_z_hat=mean_hat,
                    rmse=rmse,
                    median_abs_err=med_err,
                    p90_abs_err=p90_err,
                    per_run_abs_errors=per_run_errs,
                    rmse_by_budget=rmse_by_b,
                    completed_by_budget=completed_by_b,
                    median_wall_s=float(np.median(walls)),
                    mean_n_grad=float(np.mean(grads)),
                )
            )

    return EvidenceScorecard(
        budgets=tuple(budgets),
        rungs=tuple(rungs),
        methods=methods,
        s_table=s_table,
        avg_s=avg_s,
        case_summaries=tuple(summaries),
        excluded_case_rungs=tuple(excluded),
    )


def format_evidence_scorecard(card: EvidenceScorecard) -> str:
    """Format an EvidenceScorecard into clean markdown tables."""
    lines = ["### Evidence S(b, r) Per-Run Reliability Table"]
    b_headers = " | ".join(f"{b.name} ({b.max_seconds:g}s)" for b in card.budgets)
    lines.append(f"| Method | Rung (nats) | {b_headers} | Weighted Avg |")
    lines.append("| --- | --- | " + " | ".join(["---:"] * len(card.budgets)) + " | ---: |")
    for r in card.rungs:
        for m in card.methods:
            vals = " | ".join(f"{card.s_table[(m, r.name, b.name)]:.3f}" for b in card.budgets)
            lines.append(f"| {m} | {r.name} (≤{r.max_abs_err:g}) | {vals} | {card.avg_s[(m, r.name)]:.3f} |")

    lines.append("")
    lines.append("### Evidence Replicate RMSE vs. Budget & Wall Time by Case")
    b_rmse_hdr = " | ".join(f"RMSE @ {b.name} (ok/N)" for b in card.budgets)
    lines.append(
        f"| Method | Case | Ref Source | True log Z | Mean Hat | Med Abs Err | p90 Abs Err | {b_rmse_hdr} | Med Wall (s) | Mean Grads |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | "
        + " | ".join(["---:"] * len(card.budgets))
        + " | ---: | ---: |"
    )
    for s in card.case_summaries:
        ref_lbl = "analytical" if s.reference_source == "analytical" else f"consensus (±{s.reference_mcse:.3f})"
        b_rmse_vals = " | ".join(
            f"{s.rmse_by_budget[b.name]:.4f} ({s.completed_by_budget[b.name]}/{s.n_runs})"
            if math.isfinite(s.rmse_by_budget[b.name])
            else f"n/a (0/{s.n_runs})"
            for b in card.budgets
        )
        lines.append(
            f"| {s.method_id} | {s.case_id} | {ref_lbl} | {s.true_log_z:.3f} | "
            f"{s.mean_log_z_hat:.3f} | {s.median_abs_err:.4f} | "
            f"{s.p90_abs_err:.4f} | {b_rmse_vals} | {s.median_wall_s:.4f} | {s.mean_n_grad:.0f} |"
        )
    if card.excluded_case_rungs:
        lines.append("")
        lines.append(
            "Excluded `(case, rung)` due to reference resolution: "
            + ", ".join(f"`({cid}, {rname})`: {reason}" for cid, rname, reason in card.excluded_case_rungs)
        )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_EVIDENCE_BUDGETS",
    "DEFAULT_EVIDENCE_RUNGS",
    "EVIDENCE_CONTRACT",
    "EvidenceCase",
    "EvidenceCaseSummary",
    "EvidenceConsensusReport",
    "EvidenceMethodFn",
    "EvidenceRung",
    "EvidenceScorecard",
    "EvidenceSubmission",
    "MeteredEvidenceOracle",
    "build_consensus_evidence_case",
    "build_evidence_panel",
    "check_evidence_consensus",
    "estimate_defensive_is_bridge_evidence",
    "estimate_laplace_evidence",
    "estimate_negative_control_shifted_evidence",
    "estimate_tempered_smc_evidence",
    "format_evidence_scorecard",
    "make_conjugate_blr_case",
    "make_coupled_rosenbrock_case",
    "make_log_gamma_jacobian_case",
    "make_logistic_regression_consensus_case",
    "make_separated_gmm_case",
    "make_student_t_case",
    "run_evidence_method",
    "score_evidence_benchmark",
]
