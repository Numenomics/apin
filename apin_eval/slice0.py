"""Slice 0 end-to-end acceptance proof: exact bimodal + real Stan posterior + contrasting solvers.

Implements V3_SPEC Section 5 (Slice 0):
- Case 1 (`exact_bimodal_2d`): exact separated 2D Gaussian mixture with analytical truth,
  exact mode weights, independent asinh-MMD calibration (material defect = 10pp mode shift).
- Case 2 (`eight_schools_noncentered`): real shipped Stan posterior via BridgeStan +
  shipped reference in `models/reference/eight_schools_noncentered.json`.
- Contrasting solvers:
  1. `tempered_smc`: tempered SMC with HMC rejuvenation (solves both Case 1 & Case 2).
  2. `single_chain_hmc`: single-chain HMC (trapped in one mode on Case 1; solves Case 2).
  3. `mode_hopping_pathological`: returns a different single mode on each run of Case 1
     (pooled draws look accurate, while per-run S(b, r) == 0.000).
"""

from __future__ import annotations

import math
import time
import zipfile
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.special import logsumexp, ndtr

from .contracts import (
    DEFAULT_BUDGETS,
    DEFAULT_RUNGS,
    BudgetSpec,
    RungSpec,
    RunSubmission,
    TaskContract,
    WorkloadSpec,
)
from .metrics import (
    CoordinateRef,
    FunctionalErrors,
    coord_refs_from_stan_reference,
    evaluate_functionals,
    mode_occupancy_query,
)
from .mmd import MMDCalibration, calibrate_mmd
from .scorer import CaseSpec, ScorecardReport, compare_methods_paired, evaluate_run, format_scorecard, score_benchmark


# ---------------------------------------------------------------------------
# Case 1: Exact separated bimodal 2D Gaussian mixture
# ---------------------------------------------------------------------------

BIMODAL_CENTERS = np.array([[-4.0, -4.0], [4.0, 4.0]], dtype=np.float64)
BIMODAL_COV = np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float64)
BIMODAL_COV_INV = np.linalg.inv(BIMODAL_COV)
BIMODAL_CHOL = np.linalg.cholesky(BIMODAL_COV)
BIMODAL_LOG_NORM = -0.5 * (2.0 * math.log(2.0 * math.pi) + math.log(float(np.linalg.det(BIMODAL_COV))))


class ExactBimodalTarget:
    """Exact separated 2D Gaussian mixture oracle: 0.5 N([-4,-4], Sigma) + 0.5 N([4,4], Sigma)."""

    dim: int = 2
    centers: np.ndarray = BIMODAL_CENTERS
    cov: np.ndarray = BIMODAL_COV

    def log_density(self, theta: np.ndarray) -> float:
        x = np.asarray(theta, dtype=np.float64)
        d0 = x - BIMODAL_CENTERS[0]
        d1 = x - BIMODAL_CENTERS[1]
        lp0 = BIMODAL_LOG_NORM - 0.5 * float(d0 @ BIMODAL_COV_INV @ d0)
        lp1 = BIMODAL_LOG_NORM - 0.5 * float(d1 @ BIMODAL_COV_INV @ d1)
        return float(logsumexp([lp0, lp1]) - math.log(2.0))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        d0 = x - BIMODAL_CENTERS[0]
        d1 = x - BIMODAL_CENTERS[1]
        g0 = -(BIMODAL_COV_INV @ d0)
        g1 = -(BIMODAL_COV_INV @ d1)
        lp0 = BIMODAL_LOG_NORM - 0.5 * float(d0 @ BIMODAL_COV_INV @ d0)
        lp1 = BIMODAL_LOG_NORM - 0.5 * float(d1 @ BIMODAL_COV_INV @ d1)
        lse = float(logsumexp([lp0, lp1]))
        w0 = math.exp(lp0 - lse)
        w1 = math.exp(lp1 - lse)
        return lse - math.log(2.0), w0 * g0 + w1 * g1

    def log_density_batch(self, thetas: np.ndarray) -> np.ndarray:
        x = np.asarray(thetas, dtype=np.float64)
        d0 = x - BIMODAL_CENTERS[0]
        d1 = x - BIMODAL_CENTERS[1]
        lp0 = BIMODAL_LOG_NORM - 0.5 * np.einsum("ni,ij,nj->n", d0, BIMODAL_COV_INV, d0)
        lp1 = BIMODAL_LOG_NORM - 0.5 * np.einsum("ni,ij,nj->n", d1, BIMODAL_COV_INV, d1)
        return np.logaddexp(lp0, lp1) - math.log(2.0)

    def log_density_gradient_batch(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(thetas, dtype=np.float64)
        d0 = x - BIMODAL_CENTERS[0]
        d1 = x - BIMODAL_CENTERS[1]
        g0 = -(d0 @ BIMODAL_COV_INV.T)
        g1 = -(d1 @ BIMODAL_COV_INV.T)
        lp0 = BIMODAL_LOG_NORM - 0.5 * np.einsum("ni,ij,nj->n", d0, BIMODAL_COV_INV, d0)
        lp1 = BIMODAL_LOG_NORM - 0.5 * np.einsum("ni,ij,nj->n", d1, BIMODAL_COV_INV, d1)
        lse = np.logaddexp(lp0, lp1)
        w0 = np.exp(lp0 - lse)[:, None]
        w1 = np.exp(lp1 - lse)[:, None]
        return lse - math.log(2.0), w0 * g0 + w1 * g1

    @staticmethod
    def sample_exact(rng: np.random.Generator, n: int, p0: float = 0.5) -> np.ndarray:
        comp = rng.random(n) >= p0
        z = rng.standard_normal((n, 2)) @ BIMODAL_CHOL.T
        return z + BIMODAL_CENTERS[comp.astype(int)]

    @staticmethod
    def sample_single_mode(rng: np.random.Generator, n: int, mode_index: int) -> np.ndarray:
        z = rng.standard_normal((n, 2)) @ BIMODAL_CHOL.T
        return z + BIMODAL_CENTERS[mode_index % 2]


def build_exact_bimodal_case(
    *,
    weight: float = 0.5,
    eval_n_draws: int = 1000,
    n_calib_runs: int = 64,
    seed: int = 2026,
) -> tuple[ExactBimodalTarget, CaseSpec]:
    """Build Case 1: exact bimodal 2D Gaussian mixture with analytical truth and calibrated MMD."""
    target = ExactBimodalTarget()
    # Marginal distribution of each coordinate is 0.5 N(-4, 1) + 0.5 N(+4, 1):
    # E[x] = 0, Var[x] = 0.5*(1 + 16) + 0.5*(1 + 16) = 17.
    true_sd = math.sqrt(17.0)

    def marginal_cdf(v: float) -> float:
        return 0.5 * float(ndtr(v + 4.0)) + 0.5 * float(ndtr(v - 4.0))

    coord_refs = tuple(
        CoordinateRef(
            name=f"x.{j}",
            finite_variance=True,
            mean=0.0,
            sd=true_sd,
            cdf_fn=marginal_cdf,
            mean_mcse=0.0,
            spread_mcse=0.0,
            tail_mcse=0.0,
        )
        for j in range(2)
    )
    queries = (
        mode_occupancy_query("mode_0_mass", BIMODAL_CENTERS, mode_index=0, target_mass=0.5, mcse=0.0),
        mode_occupancy_query("mode_1_mass", BIMODAL_CENTERS, mode_index=1, target_mass=0.5, mcse=0.0),
    )

    rng = np.random.default_rng(seed)
    ref_calib = ExactBimodalTarget.sample_exact(rng, 2000, p0=0.5)
    ref_eval = ExactBimodalTarget.sample_exact(rng, 2000, p0=0.5)
    mmd_cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        clean_sampler=lambda r, n: ExactBimodalTarget.sample_exact(r, n, p0=0.5),
        defect_sampler=lambda r, n: ExactBimodalTarget.sample_exact(r, n, p0=0.60),
        defect_description="10pp mode-mass shift (0.60/0.40 instead of 0.50/0.50)",
        eval_n_draws=eval_n_draws,
        n_calib_runs=n_calib_runs,
        alpha=0.01,
        min_power=0.80,
        seed=seed + 1,
    )

    # Exact-mixture Spearman rank correlation (200k-draw verified: 0.75 + 0.25 * (6/pi)*arcsin(0.15) - overlap)
    ref_corr = np.array([[1.0, 0.821109], [0.821109, 1.0]], dtype=np.float64)
    case = CaseSpec(
        case_id="exact_bimodal_2d",
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=coord_refs,
        queries=queries,
        mmd_calibration=mmd_cal,
        ref_corr=ref_corr,
        corr_mcse=0.001,
    )
    return target, case


# ---------------------------------------------------------------------------
# Case 2: Real Stan posterior (eight_schools_noncentered)
# ---------------------------------------------------------------------------


def _load_posteriordb_draws(model_name: str, names: Sequence[str]) -> dict[str, np.ndarray] | None:
    """Load raw posteriordb reference draws if the submodule zip is present locally."""
    from harness import models as models_mod
    from harness import reference

    try:
        model = models_mod.load()[model_name]
        ref_name = reference.posteriordb_name(model)
        if not ref_name:
            return None
        zip_path = reference.PDB / "reference_posteriors" / "draws" / "draws" / f"{ref_name}.json.zip"
        if not zip_path.is_file():
            return None
        with zipfile.ZipFile(zip_path) as zf:
            chains = __import__("json").loads(zf.read(f"{ref_name}.json"))
        draws = {reference.stan_name(v): np.column_stack([c[v] for c in chains]) for v in chains[0]}
        if all(n in draws for n in names):
            return {n: draws[n] for n in names}
    except Exception:
        return None
    return None


def build_stan_case(
    model_name: str = "eight_schools_noncentered",
    *,
    weight: float = 0.5,
    eval_n_draws: int = 800,
    n_calib_runs: int = 24,
    seed: int = 2027,
) -> tuple[Any, CaseSpec]:
    """Build Case 2: real shipped Stan posterior via BridgeStan + shipped reference."""
    from harness.stan_targets import load_stan_target

    stan_target = load_stan_target(model_name)
    raw = _load_posteriordb_draws(model_name, stan_target.ref.names)
    coord_refs, queries = coord_refs_from_stan_reference(stan_target.ref, raw_draws=raw)

    mmd_cal: MMDCalibration | None = None
    if raw is not None:
        # Split reference draws by chains into independent calibration and evaluation halves.
        # Each raw[name] has shape (n_draws_per_chain, n_chains).
        first_arr = raw[stan_target.ref.names[0]]
        n_chains = first_arr.shape[1]
        half = max(1, n_chains // 2)
        calib_mat = np.column_stack([raw[n][:, :half].ravel() for n in stan_target.ref.names])
        eval_mat = np.column_stack([raw[n][:, half:].ravel() for n in stan_target.ref.names])
        rng_split = np.random.default_rng(seed)
        # Subsample eval_mat to 2000 for fast O(N^2) MMD scoring while preserving independence.
        if len(eval_mat) > 1000:
            eval_idx = rng_split.choice(len(eval_mat), size=1000, replace=False)
            eval_sub = eval_mat[eval_idx]
        else:
            eval_sub = eval_mat

        # Predeclared material defect: 0.5-SD shift in hierarchical scale parameter (last coord, e.g. tau)
        shift_vec = np.zeros(len(stan_target.ref.names), dtype=np.float64)
        shift_vec[-1] = 0.5 * float(stan_target.ref.scale[-1])

        def _clean(r: np.random.Generator, n: int) -> np.ndarray:
            idx = r.choice(len(calib_mat), size=n, replace=True)
            return calib_mat[idx]

        def _defect(r: np.random.Generator, n: int) -> np.ndarray:
            idx = r.choice(len(calib_mat), size=n, replace=True)
            return calib_mat[idx] + shift_vec[None, :]

        mmd_cal = calibrate_mmd(
            calib_mat,
            eval_sub,
            clean_sampler=_clean,
            defect_sampler=_defect,
            defect_description=f"0.5-SD location shift on {stan_target.ref.names[-1]}",
            eval_n_draws=eval_n_draws,
            n_calib_runs=n_calib_runs,
            alpha=0.05,
            min_power=0.80,
            seed=seed + 1,
            force_diagnostic_only=True,
            calibration_note="IID reference resampling does not verify power for correlated HMC or weighted SMC outputs",
        )

    ref = stan_target.ref

    def offsets(half):
        result = {}
        for i, cr in enumerate(coord_refs):
            mean, square, lo, hi = half[i]
            scale = ref.stats["sd1"][i]
            result[f"mean:{cr.name}"] = (mean - ref.stats["m1"][i]) / scale
            if square > mean ** 2:
                result[f"spread:{cr.name}"] = math.log(math.sqrt(square - mean ** 2) / scale)
            result[f"tail_q05:{cr.name}"] = lo - .05
            result[f"tail_q95:{cr.name}"] = hi - .95
        if ref.has_lp:
            i = ref.series.index("lp__")
            result["query:lp__mean"] = (half[i, 0] - ref.stats["m1"][i]) / ref.stats["sd1"][i]
        return result

    halves = None
    if ref.halves:
        a, b = map(offsets, ref.halves["mean"])
        # Rounded second moments can lose the variance of a nearly constant series.
        halves = ({k: v for k, v in a.items() if k in b}, {k: v for k, v in b.items() if k in a})

    case = CaseSpec(
        case_id=model_name,
        ref_halves=halves,
        contract=TaskContract(output="distribution", access="blackbox", workload=WorkloadSpec.single()),
        weight=weight,
        coord_refs=tuple(coord_refs),
        queries=tuple(queries),
        mmd_calibration=mmd_cal,
    )
    return stan_target, case


# ---------------------------------------------------------------------------
# Contrasting Solvers (Blackbox Oracle Protocol)
# ---------------------------------------------------------------------------


def _hmc_step(
    q: np.ndarray,
    lp: float,
    grad: np.ndarray,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    step_size: float,
    n_leapfrog: int,
    rng: np.random.Generator,
    inv_mass: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray, bool, int]:
    """One standard HMC leapfrog transition."""
    d = len(q)
    if inv_mass is None:
        p0 = rng.standard_normal(d)
        kinetic0 = 0.5 * float(p0 @ p0)
    else:
        p0 = rng.standard_normal(d) / np.sqrt(inv_mass)
        kinetic0 = 0.5 * float(np.sum(inv_mass * p0 * p0))

    q_new = q.copy()
    p_new = p0 + 0.5 * step_size * grad
    evals = 0
    for step in range(n_leapfrog):
        q_new = q_new + step_size * (p_new if inv_mass is None else inv_mass * p_new)
        lp_new, g_new = logp_grad(q_new)
        evals += 1
        if not (math.isfinite(lp_new) and np.all(np.isfinite(g_new))):
            return q, lp, grad, False, evals
        if step != n_leapfrog - 1:
            p_new = p_new + step_size * g_new
    p_new = p_new + 0.5 * step_size * g_new

    kinetic1 = 0.5 * float(p_new @ p_new if inv_mass is None else np.sum(inv_mass * p_new * p_new))
    log_alpha = (lp_new - kinetic1) - (lp - kinetic0)
    if math.isfinite(log_alpha) and math.log(rng.random()) < min(0.0, log_alpha):
        return q_new, lp_new, g_new, True, evals
    return q, lp, grad, False, evals


def run_single_chain_hmc(
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    n_warmup: int = 250,
    n_draws: int = 800,
    step_size: float = 0.25,
    n_leapfrog: int = 6,
    init_scale: float = 1.5,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, int]]:
    """Single-chain HMC with dual-style step-size adaptation in warmup."""
    q = rng.normal(0.0, init_scale, size=dim)
    lp, g = logp_grad(q)
    n_grad = 1
    init_tries = 0
    while not (math.isfinite(lp) and np.all(np.isfinite(g))):
        init_tries += 1
        if init_tries >= 100:
            raise ValueError("oracle returned non-finite log_density/gradient on 100 consecutive init draws")
        q = rng.normal(0.0, 0.5, size=dim)
        lp, g = logp_grad(q)
        n_grad += 1

    eps = step_size
    inv_mass: np.ndarray | None = None
    warmup_draws = np.empty((n_warmup, dim), dtype=np.float64)
    half_w = n_warmup // 2
    for t in range(n_warmup):
        eps_t = eps * float(rng.uniform(0.8, 1.2))
        q, lp, g, acc, ev = _hmc_step(q, lp, g, logp_grad, eps_t, n_leapfrog, rng, inv_mass=inv_mass)
        n_grad += ev
        warmup_draws[t] = q
        rate = 0.08 / math.sqrt(t + 4.0)
        eps = float(np.clip(eps * math.exp(rate * ((1.0 if acc else 0.0) - 0.70)), 0.02, 0.8))
        if t == half_w and half_w >= 40:
            var = np.var(warmup_draws[half_w // 4 : t + 1], axis=0)
            inv_mass = np.clip(var, 0.05, 20.0)

    draws = np.empty((n_draws, dim), dtype=np.float64)
    for i in range(n_draws):
        eps_i = eps * float(rng.uniform(0.8, 1.2))
        q, lp, g, _, ev = _hmc_step(q, lp, g, logp_grad, eps_i, n_leapfrog, rng, inv_mass=inv_mass)
        n_grad += ev
        draws[i] = q

    return draws, None, {"n_grad": n_grad, "n_density": 0}


def run_tempered_smc(
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    n_particles: int = 600,
    n_temps: int = 8,
    n_rejuv: int = 3,
    prior_sd: float = 3.0,
    step_size: float = 0.35,
    n_leapfrog: int = 4,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Tempered SMC (annealing from N(0, prior_sd^2 I) to target with HMC rejuvenation).

    Uses batched oracle evaluations when `logp_grad_batch` is supplied; otherwise calls
    scalar `logp_grad` row by row. Returns (particles, log_weights, oracle_counts).
    """
    inv_prior_var = 1.0 / (prior_sd * prior_sd)
    particles = rng.normal(0.0, prior_sd, size=(n_particles, dim))
    log_w = np.zeros(n_particles, dtype=np.float64)
    n_grad = 0
    batch_calls = 0

    def _eval_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal n_grad, batch_calls
        n_grad += len(xs)
        if logp_grad_batch is not None:
            batch_calls += 1
            lps, gs = logp_grad_batch(xs)
            lps = np.where(np.isfinite(lps), lps, -1e30)
            gs = np.where(np.isfinite(gs), gs, 0.0)
            return lps, gs
        lps = np.empty(len(xs), dtype=np.float64)
        gs = np.empty_like(xs)
        for idx in range(len(xs)):
            lp_i, g_i = logp_grad(xs[idx])
            if math.isfinite(lp_i) and np.all(np.isfinite(g_i)):
                lps[idx] = lp_i
                gs[idx] = g_i
            else:
                lps[idx] = -1e30
                gs[idx] = 0.0
        return lps, gs

    target_lps, target_grads = _eval_batch(particles)
    betas = np.linspace(0.0, 1.0, n_temps + 1) ** 1.5
    eps = step_size

    for t in range(1, len(betas)):
        db = float(betas[t] - betas[t - 1])
        beta = float(betas[t])
        prior_lps = -0.5 * inv_prior_var * np.sum(particles * particles, axis=1)
        log_w += db * (target_lps - prior_lps)
        log_w -= float(logsumexp(log_w))

        # Systematic resampling whenever ESS drops below 0.65 * N
        w = np.exp(log_w)
        ess = 1.0 / float(np.sum(w * w))
        if ess < 0.65 * n_particles:
            u = (rng.random() + np.arange(n_particles)) / n_particles
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            idx = np.searchsorted(cdf, u)
            particles = particles[idx].copy()
            target_lps = target_lps[idx].copy()
            target_grads = target_grads[idx].copy()
            log_w = np.zeros(n_particles, dtype=np.float64)

        # Vectorized tempered HMC rejuvenation across all particles
        acc_count = 0
        for _ in range(n_rejuv):
            p0 = rng.standard_normal((n_particles, dim))
            k0 = 0.5 * np.sum(p0 * p0, axis=1)
            prior_lp0 = -0.5 * inv_prior_var * np.sum(particles * particles, axis=1)
            lp_cur = beta * target_lps + (1.0 - beta) * prior_lp0
            g_cur = beta * target_grads - (1.0 - beta) * inv_prior_var * particles

            q_new = particles.copy()
            p_new = p0 + 0.5 * eps * g_cur
            t_lps_new = target_lps
            t_gs_new = target_grads
            for step in range(n_leapfrog):
                q_new = q_new + eps * p_new
                t_lps_new, t_gs_new = _eval_batch(q_new)
                g_new = beta * t_gs_new - (1.0 - beta) * inv_prior_var * q_new
                if step != n_leapfrog - 1:
                    p_new = p_new + eps * g_new
            p_new = p_new + 0.5 * eps * g_new

            prior_lp1 = -0.5 * inv_prior_var * np.sum(q_new * q_new, axis=1)
            lp_new = beta * t_lps_new + (1.0 - beta) * prior_lp1
            k1 = 0.5 * np.sum(p_new * p_new, axis=1)
            log_alpha = (lp_new - k1) - (lp_cur - k0)
            accept = np.isfinite(log_alpha) & (np.log(rng.random(n_particles)) < np.minimum(0.0, log_alpha))
            particles[accept] = q_new[accept]
            target_lps[accept] = t_lps_new[accept]
            target_grads[accept] = t_gs_new[accept]
            acc_count += int(np.sum(accept))

        acc_rate = acc_count / max(1, n_particles * n_rejuv)
        eps = float(np.clip(eps * math.exp(0.3 * (acc_rate - 0.65)), 0.03, 1.2))

    return particles, log_w, {"n_grad": n_grad, "n_density": 0, "batch_calls": batch_calls}


# ---------------------------------------------------------------------------
# Mandatory Killer Acceptance Test: Pooled vs Per-Run Reliability
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PooledVsPerRunProof:
    """Demonstrates that a mode-hopping solver looks perfect when pooled but scores 0.0 per-run."""

    n_runs: int
    pooled_functionals: FunctionalErrors
    pooled_mmd: float
    pooled_passes_standard: bool
    pooled_passes_precision: bool
    per_run_scores: dict[tuple[str, str], float]


def demonstrate_pooled_vs_per_run(
    case: CaseSpec,
    *,
    n_runs: int = 8,
    n_draws_per_run: int = 1000,
    budgets: Sequence[BudgetSpec] = DEFAULT_BUDGETS,
    rungs: Sequence[RungSpec] = DEFAULT_RUNGS,
    seed: int = 123,
) -> tuple[list[RunSubmission], PooledVsPerRunProof]:
    """Run the pathological mode-hopping solver and compare pooled vs per-run scores."""
    if n_runs % 2 != 0:
        raise ValueError("n_runs should be even so pooled draws have exact 50/50 mode balance")
    rng = np.random.default_rng(seed)
    submissions: list[RunSubmission] = []
    pooled_chunks: list[np.ndarray] = []

    for r in range(n_runs):
        t0 = time.perf_counter()
        draws = ExactBimodalTarget.sample_single_mode(rng, n_draws_per_run, mode_index=r % 2)
        wall = time.perf_counter() - t0
        pooled_chunks.append(draws)
        submissions.append(
            RunSubmission(
                case_id=case.case_id,
                method_id="mode_hopping_pathological",
                run_id=r,
                wall_seconds=wall,
                status="ok",
                draws=draws,
            )
        )

    pooled_draws = np.vstack(pooled_chunks)
    pooled_sub = RunSubmission(
        case_id=case.case_id,
        method_id="mode_hopping_pathological_pooled",
        run_id=0,
        wall_seconds=0.0,
        status="ok",
        draws=pooled_draws,
    )
    pooled_budget = (BudgetSpec("_pooled", 1.0, 1.0),)
    pooled_ev = evaluate_run(case, pooled_sub, pooled_budget, rungs)
    assert pooled_ev.functionals is not None
    pooled_funcs = pooled_ev.functionals
    pooled_mmd = float(pooled_ev.mmd) if pooled_ev.mmd is not None else 0.0

    report = score_benchmark([case], submissions, budgets=budgets, rungs=rungs)
    per_run_scores = {
        (b.name, r.name): float(report.scores[("mode_hopping_pathological", b.name, r.name)] or 0.0)
        for b in budgets
        for r in rungs
    }

    proof = PooledVsPerRunProof(
        n_runs=n_runs,
        pooled_functionals=pooled_funcs,
        pooled_mmd=pooled_mmd,
        pooled_passes_standard=bool(pooled_ev.passes.get(("_pooled", "Standard"), False)),
        pooled_passes_precision=bool(pooled_ev.passes.get(("_pooled", "Precision"), False)),
        per_run_scores=per_run_scores,
    )
    return submissions, proof


def run_invocation_safe(
    case_id: str,
    method_id: str,
    run_id: int,
    invoke: Callable[[], tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]],
    *,
    max_seconds: float | None = None,
) -> RunSubmission:
    """Execute one solver invocation, turning crash/timeout/OOM/invalid output into a failed RunSubmission."""
    t0 = time.perf_counter()
    try:
        draws, log_weights, lp, counts = invoke()
        wall = time.perf_counter() - t0
        if max_seconds is not None and wall > max_seconds:
            return RunSubmission(
                case_id=case_id,
                method_id=method_id,
                run_id=run_id,
                wall_seconds=wall,
                status="timeout",
                error=f"exceeded max_seconds={max_seconds:g}s (wall={wall:.3f}s)",
            )
        return RunSubmission(
            case_id=case_id,
            method_id=method_id,
            run_id=run_id,
            wall_seconds=wall,
            status="ok",
            draws=draws,
            log_weights=log_weights,
            lp=lp,
            oracle_counts=counts,
        )
    except MemoryError as exc:
        return RunSubmission(
            case_id=case_id, method_id=method_id, run_id=run_id,
            wall_seconds=time.perf_counter() - t0, status="oom", error=str(exc) or "MemoryError",
        )
    except TimeoutError as exc:
        return RunSubmission(
            case_id=case_id, method_id=method_id, run_id=run_id,
            wall_seconds=time.perf_counter() - t0, status="timeout", error=str(exc) or "TimeoutError",
        )
    except ValueError as exc:
        return RunSubmission(
            case_id=case_id, method_id=method_id, run_id=run_id,
            wall_seconds=time.perf_counter() - t0, status="invalid", error=str(exc),
        )
    except Exception as exc:
        status = "invalid" if type(exc).__name__ == "ContractError" else "crash"
        return RunSubmission(
            case_id=case_id, method_id=method_id, run_id=run_id,
            wall_seconds=time.perf_counter() - t0, status=status, error=f"{type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------------------
# End-to-End Slice 0 Runner
# ---------------------------------------------------------------------------


def run_slice0(
    *,
    include_stan: bool = True,
    n_runs: int = 6,
    budgets: Sequence[BudgetSpec] = DEFAULT_BUDGETS,
    rungs: Sequence[RungSpec] = DEFAULT_RUNGS,
    seed: int = 42,
) -> tuple[ScorecardReport, PooledVsPerRunProof]:
    """Run the full Slice 0 benchmark (Case 1 + Case 2, 2 contrasting solvers + pathological)."""
    bimodal_target, bimodal_case = build_exact_bimodal_case(
        weight=0.5 if include_stan else 1.0,
        eval_n_draws=1000,
        seed=seed,
    )
    cases: list[CaseSpec] = [bimodal_case]
    submissions: list[RunSubmission] = []

    # 1. Pathological mode-hopping solver on Case 1
    path_subs, proof = demonstrate_pooled_vs_per_run(
        bimodal_case,
        n_runs=n_runs,
        n_draws_per_run=1000,
        budgets=budgets,
        rungs=rungs,
        seed=seed + 100,
    )
    submissions.extend(path_subs)

    # 2. Contrasting solvers on Case 1 (exact_bimodal_2d)
    for r in range(n_runs):
        rng_smc = np.random.default_rng(seed + 1000 + r)
        submissions.append(
            run_invocation_safe(
                bimodal_case.case_id,
                "tempered_smc",
                r,
                lambda _rng=rng_smc: (
                    lambda d, lw, c: (d, lw, None, c)
                )(
                    *run_tempered_smc(
                        bimodal_target.dim,
                        bimodal_target.log_density_gradient,
                        logp_grad_batch=bimodal_target.log_density_gradient_batch,
                        n_particles=1000,
                        n_temps=8,
                        n_rejuv=3,
                        prior_sd=4.0,
                        step_size=0.45,
                        n_leapfrog=4,
                        rng=_rng,
                    )
                ),
            )
        )

        rng_hmc = np.random.default_rng(seed + 2000 + r)
        submissions.append(
            run_invocation_safe(
                bimodal_case.case_id,
                "single_chain_hmc",
                r,
                lambda _rng=rng_hmc: (
                    lambda d, lw, c: (d, lw, None, c)
                )(
                    *run_single_chain_hmc(
                        bimodal_target.dim,
                        bimodal_target.log_density_gradient,
                        n_warmup=200,
                        n_draws=1000,
                        step_size=0.30,
                        n_leapfrog=5,
                        init_scale=4.0,
                        rng=_rng,
                    )
                ),
            )
        )

    # 3. Case 2: Real Stan posterior (eight_schools_noncentered)
    if include_stan:
        stan_target, stan_case = build_stan_case("eight_schools_noncentered", weight=0.5, eval_n_draws=800, seed=seed + 10)
        cases.append(stan_case)
        sampler_target = stan_target.sampling_target()
        stan_lg = lambda th: sampler_target.log_density_gradient(th, propto=False, jacobian=True)  # noqa: E731

        def _postprocess_stan(u_draws: np.ndarray, lw: np.ndarray | None, counts: dict[str, int]):
            c_map = stan_target.constrain_draws(u_draws, names=stan_target.ref.names)
            c_mat = np.column_stack([c_map[n] for n in stan_target.ref.names])
            lp_vals = stan_target.scoring_lp(u_draws)
            return c_mat, lw, lp_vals, counts

        for r in range(n_runs):
            rng_smc = np.random.default_rng(seed + 3000 + r)
            submissions.append(
                run_invocation_safe(
                    stan_case.case_id,
                    "tempered_smc",
                    r,
                    lambda _rng=rng_smc: _postprocess_stan(
                        *run_tempered_smc(
                            stan_target.dim,
                            stan_lg,
                            n_particles=600,
                            n_temps=6,
                            n_rejuv=2,
                            prior_sd=2.0,
                            step_size=0.35,
                            n_leapfrog=4,
                            rng=_rng,
                        )
                    ),
                )
            )

            rng_hmc = np.random.default_rng(seed + 4000 + r)
            submissions.append(
                run_invocation_safe(
                    stan_case.case_id,
                    "single_chain_hmc",
                    r,
                    lambda _rng=rng_hmc: _postprocess_stan(
                        *run_single_chain_hmc(
                            stan_target.dim,
                            stan_lg,
                            n_warmup=400,
                            n_draws=1200,
                            step_size=0.30,
                            n_leapfrog=8,
                            init_scale=1.0,
                            rng=_rng,
                        )
                    ),
                )
            )

    report = score_benchmark(cases, submissions, budgets=budgets, rungs=rungs)
    return report, proof


def main() -> None:
    report, proof = run_slice0(include_stan=True, n_runs=6)
    print(format_scorecard(report))
    print()
    print("### Mandatory Killer Acceptance Test: Mode-Hopping Solver (Pooled vs Per-Run)")
    pf = proof.pooled_functionals
    print(
        f"Pooled across {proof.n_runs} runs: mean_err={pf.max_mean_err:.4f}, "
        f"spread_err={pf.max_spread_err:.4f}, tail_err={pf.max_tail_err:.4f}, "
        f"query_err={pf.max_query_err:.4f}, mmd={proof.pooled_mmd:.4f} "
        f"(passes Standard={proof.pooled_passes_standard}, Precision={proof.pooled_passes_precision})"
    )
    print("Per-run S(b, r):", {f"{b}/{r}": round(v, 3) for (b, r), v in proof.per_run_scores.items()})
    print()
    print("### Paired Comparison: tempered_smc vs single_chain_hmc (joint shared-reference uncertainty)")
    for cell in compare_methods_paired(report, "tempered_smc", "single_chain_hmc"):
        print(
            f"  {cell.budget:6s} | {cell.rung:11s} | "
            f"A={cell.score_a:.3f} B={cell.score_b:.3f} delta={cell.delta:+.3f} "
            f"(run_se={cell.run_se:.3f}, ref_se={cell.ref_se:.3f}, total_se={cell.total_se:.3f})"
        )


if __name__ == "__main__":
    main()
