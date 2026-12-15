"""Defensive importance sampling and short resample-move bridges in Euclidean coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gammaln, logsumexp


def _clusters(pilot):
    """Fixed-seed k-means++ starts, with a spherical classification BIC for K."""
    n, d = pilot.shape
    rng = np.random.default_rng(128)
    best = math.inf
    labels = np.zeros(n, dtype=int)
    for k in range(1, min(4, n // 4) + 1):
        for _ in range(1 if k == 1 else 3):
            centers = [pilot[rng.integers(n)]]
            while len(centers) < k:
                dist = cdist(pilot, centers, "sqeuclidean").min(1)
                if dist.sum() == 0:
                    return labels
                centers.append(pilot[rng.choice(n, p=dist / dist.sum())])
            previous = None
            for _ in range(15):
                distances = cdist(pilot, centers, "sqeuclidean")
                idx = distances.argmin(1)
                counts = np.bincount(idx, minlength=k)
                if counts.min() == 0 or np.array_equal(idx, previous):
                    break
                centers = [pilot[idx == j].mean(0) for j in range(k)]
                previous = idx
            if counts.min() < 4:
                continue
            variance = max(distances.min(1).mean() / d, 1e-12)
            bic = n * d * math.log(variance) - 2 * counts @ np.log(counts / n) + k * (d + 1) * math.log(n)
            if bic < best:
                best, labels = bic, idx
    return labels


class _StudentMixture:
    """Local metrics for MALA and a heavier-tailed normalized independence proposal."""

    def __init__(self, pilot, df):
        labels = _clusters(pilot)
        n, d = pilot.shape
        self.df = df
        clusters = [pilot[labels == k] for k in np.unique(labels)]
        self.centers = np.array([points.mean(0) for points in clusters])
        covs = []
        for points, center in zip(clusters, self.centers, strict=True):
            diff = points - center
            cov = diff.T @ diff / max(len(points) - 1, 1)
            shrink = max(0.05, d / (d + len(points)))
            covs.append((1 - shrink) * cov + shrink * np.diag(cov.diagonal()) + 1e-5 * np.eye(d))
        self.chol = np.linalg.cholesky(covs)

        # The broad component has independent axes scaled by within-mode
        # dispersion. No proposal uses a covariance spanning distinct modes.
        broad = 3 * np.sqrt(np.maximum(np.mean(covs, axis=0).diagonal(), 0.25))
        self.locations = np.vstack((self.centers, np.median(pilot, axis=0)))
        self.scales = np.concatenate((1.25 * self.chol, np.diag(broad)[None]))
        self.inv_scales = np.linalg.inv(self.scales)
        self.probs = np.r_[0.9 * np.array(list(map(len, clusters))) / n, 0.1]
        self.constants = (
            np.log(self.probs)
            + gammaln((df + d) / 2)
            - gammaln(df / 2)
            - 0.5 * d * math.log(df * math.pi)
            - np.log(self.scales.diagonal(axis1=1, axis2=2)).sum(1)
        )

    def sample(self, n, rng):
        k = rng.choice(len(self.probs), n, p=self.probs)
        noise = rng.normal(size=(n, self.centers.shape[1])) / np.sqrt(
            rng.chisquare(self.df, (n, 1)) / self.df
        )
        return self.locations[k] + np.einsum("nij,nj->ni", self.scales[k], noise)

    def logpdf(self, z):
        terms = []
        for mu, inv, c in zip(self.locations, self.inv_scales, self.constants, strict=True):
            white = (z - mu) @ inv.T
            terms.append(c - 0.5 * (self.df + z.shape[1]) * np.log1p(np.sum(white**2, 1) / self.df))
        return logsumexp(terms, axis=0)


class _LocalMala:
    """Langevin transitions with fixed pilot-derived metrics and step scaling."""

    def __init__(self, student, gradient, pilot, *, refine=False):
        self.centers = student.centers
        self.gradient = gradient
        self.chol = student.chol.copy()
        if refine:
            # Refine curvature in pilot-whitened coordinates using only the
            # disjoint pilot sample so retained chains remain time-homogeneous.
            nearest = cdist(pilot, self.centers, "sqeuclidean").argmin(1)
            for k, chol in enumerate(self.chol):
                local = pilot[nearest == k]
                if not len(local):
                    continue
                center = local.mean(0)
                offset = 1e-4 * chol.T
                precision = (gradient(center - offset) - gradient(center + offset)) @ chol / 2e-4
                if np.isfinite(precision).all():
                    eig, vec = np.linalg.eigh((precision + precision.T) / 2)
                    # Absolute curvature handles non-concave directions.
                    self.chol[k] = (chol @ vec) / np.sqrt(np.maximum(np.abs(eig), 1e-3))
        self.inv_chol = np.linalg.inv(self.chol)
        self.logdet = np.linalg.slogdet(self.chol)[1]
        k_p = cdist(pilot, self.centers, "sqeuclidean").argmin(1)
        raw_white = np.einsum("nji,nj->ni", self.chol[k_p], self.gradient(pilot))
        raw_norm = np.linalg.norm(raw_white, axis=1)
        finite_norm = raw_norm[np.isfinite(raw_norm)]
        self.pilot_norm = float(np.median(finite_norm)) if len(finite_norm) else 1.0

    def step_size(self, dim, beta, scale):
        norm_beta = min(20.0, beta * self.pilot_norm)
        return float(scale * min(0.7, math.sqrt(dim) / max(1.0, norm_beta)))

    def metric(self, z, gradient):
        k = cdist(z, self.centers, "sqeuclidean").argmin(1)
        white_grad = np.einsum("nji,nj->ni", self.chol[k], gradient)
        # Bound drift in proposal standard deviations in very stiff directions.
        norm = np.linalg.norm(white_grad, axis=1)
        white_grad *= np.minimum(1, 20 / np.maximum(norm, 1e-12))[:, None]
        drift = np.einsum("nij,nj->ni", self.chol[k], white_grad)
        return k, drift

    def propose(self, x, beta, step, rng):
        k, drift = self.metric(x, beta * self.gradient(x))
        noise = rng.normal(size=x.shape)
        y = x + 0.5 * step**2 * drift + step * np.einsum("nij,nj->ni", self.chol[k], noise)
        # Recompute the nearest cluster, drift and determinant at the reverse endpoint
        # using the exact same pilot-frozen scalar step in both directions.
        j, back = self.metric(y, beta * self.gradient(y))
        reverse = np.einsum("nij,nj->ni", self.inv_chol[j], (x - y - 0.5 * step**2 * back) / step)
        correction = self.logdet[k] - self.logdet[j] + 0.5 * np.sum(noise**2 - reverse**2, axis=1)
        return y, correction


def _weights(log_ratio, delta):
    log_w = delta * log_ratio
    w = np.exp(log_w - logsumexp(log_w))
    return w, 1 / (w @ w)


def _resample(w, n, rng):
    cdf = np.cumsum(w)
    cdf[-1] = 1
    return np.searchsorted(cdf, (np.arange(n) + rng.random()) / n, side="right")


def _next_beta(log_ratio, beta):
    # Every intermediate stage resamples to equal weights, so the ESS of
    # incremental weights is the conditional ESS of the next bridge.
    goal = 0.60 * len(log_ratio)
    if _weights(log_ratio, 1 - beta)[1] >= goal:
        return 1.0
    lo, hi = beta, 1.0
    for _ in range(26):
        mid = (lo + hi) / 2
        if _weights(log_ratio, mid - beta)[1] < goal:
            hi = mid
        else:
            lo = mid
    return hi


@dataclass
class _Particles:
    z: np.ndarray
    target: np.ndarray
    proposal: np.ndarray

    @property
    def ratio(self):
        return self.target - self.proposal

    def take(self, idx):
        return _Particles(self.z[idx], self.target[idx], self.proposal[idx])


def tempered_resample(z, bij, log_q, oracle, n_draws, rng, lam, df, max_stages):
    """Return n_draws in theta space. The pilot is disjoint from the IS sample."""
    n_safe = min(len(z) - 1, max(1, round(lam * len(z))))
    lam = n_safe / len(z)
    # Some samplers emit draws grouped by mixture component.
    z = rng.permutation(z)
    pilot = z[-n_safe:]
    init_pool = z[:-n_safe]
    student = _StudentMixture(pilot, df)

    def evaluate(points, beta=0.0):
        theta = bij.inverse(points)
        jac, _, _ = bij.inverse_geometry(points)
        target = np.asarray(oracle.log_joint(theta), dtype=float).reshape(len(points)) + jac
        proposal = np.zeros_like(target)
        if beta < 1:
            q = np.asarray(log_q(theta), dtype=float).reshape(len(points)) + jac
            proposal = np.logaddexp(math.log1p(-lam) + q, math.log(lam) + student.logpdf(points))
        target[~np.isfinite(target) | ~np.isfinite(proposal)] = -np.inf
        return _Particles(points, target, proposal)

    state = evaluate(np.vstack((init_pool, student.sample(n_safe, rng))))
    valid = np.isfinite(state.ratio)
    if not valid.any():
        raise ValueError("no finite oracle importance weights")
    if not valid.all():
        state = state.take(valid)
    w, ess = _weights(state.ratio, 1)
    if ess >= 0.45 * n_draws:
        return bij.inverse(state.z[_resample(w, n_draws, rng)])

    def gradient(points):
        theta = bij.inverse(points)
        _, diag, grad_jac = bij.inverse_geometry(points)
        if getattr(oracle, "gradient_batch", None) is not None:
            grad = oracle.gradient_batch(theta)
        else:
            grad = np.array([oracle.log_density_gradient(row)[1] for row in theta])
        return np.nan_to_num(grad * diag + grad_jac, nan=0.0, posinf=0.0, neginf=0.0)

    def pilot_target_logp(points):
        theta = bij.inverse(points)
        jac, _, _ = bij.inverse_geometry(points)
        lp = np.array([float(oracle.log_density_gradient(row)[0]) for row in theta], dtype=float) + jac
        lp[~np.isfinite(lp)] = -np.inf
        return lp

    def freeze_pilot_step(local_mala, init_scale, warmup_sweeps=2):
        p_z = pilot[: min(len(pilot), 16)].copy()
        p_t = pilot_target_logp(p_z)
        scale = float(init_scale)
        dim = p_z.shape[1]
        for _ in range(warmup_sweeps):
            step = local_mala.step_size(dim, 1.0, scale)
            cand_z, corr = local_mala.propose(p_z, 1.0, step, rng)
            cand_t = pilot_target_logp(cand_z)
            log_acc = (cand_t - p_t) + corr
            acc = np.isfinite(cand_t) & (np.log(rng.random(len(p_z))) < log_acc)
            scale = float(np.clip(scale * math.exp(float(acc.mean()) - 0.574), 0.02, 2.0))
            p_z[acc] = cand_z[acc]
            p_t[acc] = cand_t[acc]
        return local_mala.step_size(dim, 1.0, scale)

    def disjoint_fallback_init():
        if len(init_pool) >= n_draws:
            return init_pool[:n_draws].copy()
        extra = student.sample(n_draws - len(init_pool), rng)
        return np.vstack((init_pool, extra))

    def run_exact_target_mala(init_z, sweeps):
        local_mala = _LocalMala(student, gradient, pilot, refine=False)
        frozen_step = freeze_pilot_step(local_mala, min(0.85, 1.6 / math.sqrt(init_z.shape[1])))
        cur = _Particles(
            init_z.copy(),
            evaluate(init_z, beta=1.0).target,
            np.zeros(len(init_z)),
        )
        for _ in range(sweeps):
            prop_z, corr = local_mala.propose(cur.z, 1.0, frozen_step, rng)
            cand_t = evaluate(prop_z, beta=1.0).target
            log_acc = (cand_t - cur.target) + corr
            acc = np.isfinite(cand_t) & (np.log(rng.random(len(init_z))) < log_acc)
            cur.z[acc] = prop_z[acc]
            cur.target[acc] = cand_t[acc]
        return bij.inverse(cur.z)

    dim = z.shape[1]
    beta = 0.0
    base_scale = min(1.0, 2 / math.sqrt(dim))
    mala = _LocalMala(student, gradient, pilot, refine=False)
    population = min(len(state.z), max(2 * n_draws, 256))
    ancestors = np.arange(len(state.z))
    min_final_ess = max(10.0, 0.10 * n_draws)
    for stage in range(max_stages):
        is_last = stage == max_stages - 1
        if is_last and max_stages > 1:
            _, full_ess = _weights(state.ratio, 1.0 - beta)
            if full_ess < min_final_ess:
                # Bridge cannot reach beta = 1 without catastrophic ancestor collapse (e.g. 64D or
                # K!-mode permutation symmetry). Refine disjoint proposal draws directly via
                # zero-resampling MH-corrected local MALA with a pilot-frozen step size.
                return run_exact_target_mala(disjoint_fallback_init(), sweeps=8)
            next_beta = 1.0
        else:
            next_beta = 1.0 if is_last else _next_beta(state.ratio, beta)
        w, stage_ess = _weights(state.ratio, next_beta - beta)
        count = n_draws if next_beta == 1 else population
        picks = _resample(w, count, rng)
        state = state.take(picks)
        ancestors = ancestors[picks]
        beta = next_beta
        if max_stages > 1 and beta == 1.0 and len(np.unique(ancestors)) < max(8, round(0.15 * n_draws)):
            return run_exact_target_mala(disjoint_fallback_init(), sweeps=8)
        # A forced last increment can leave only a handful of ancestors.
        # Extra final moves cost no further neural proposal evaluations.
        depleted = beta == 1 and stage_ess < 0.1 * count
        if depleted:
            stage_mala = _LocalMala(student, gradient, pilot, refine=True)
            frozen_step = freeze_pilot_step(stage_mala, 1.0)
        else:
            stage_mala = mala
            frozen_step = stage_mala.step_size(dim, beta, base_scale)

        for sweep in range(8 if depleted else 1):
            # Only the target score is available. The MH correction uses
            # the full bridge density including q in both directions with
            # a pilot-frozen scalar step size and stationary jump anchors.
            anchor = np.zeros(count, dtype=bool)
            jump = np.zeros(count, dtype=bool)
            if sweep == 0:
                u = rng.random(count)
                if count >= 64:
                    anchor = u < 0.25
                    jump = (u >= 0.25) & (u < 0.45)
                else:
                    jump = u < 0.25
            local = ~(anchor | jump)
            moving = ~anchor
            if not moving.any():
                continue
            proposed = np.empty((moving.sum(), dim), dtype=state.z.dtype)
            correction = np.empty(moving.sum())
            local_in_moving = local[moving]
            jump_in_moving = jump[moving]
            if local.any():
                proposed[local_in_moving], correction[local_in_moving] = stage_mala.propose(
                    state.z[local], beta, frozen_step, rng
                )
            if jump.any():
                # Condition the independence kernel on stationary anchors (or the
                # disjoint pilot) so forward and reverse proposals match identically.
                anchors = state.z[anchor]
                jumps = _StudentMixture(anchors, df) if len(anchors) >= 16 else student
                proposed[jump_in_moving] = jumps.sample(jump.sum(), rng)
                correction[jump_in_moving] = (
                    jumps.logpdf(state.z[jump]) - jumps.logpdf(proposed[jump_in_moving])
                )
            candidate = evaluate(proposed, beta)
            idx_mov = np.flatnonzero(moving)
            log_accept = (
                beta * (candidate.target - state.target[idx_mov])
                + (1 - beta) * (candidate.proposal - state.proposal[idx_mov])
                + correction
            )
            accept = np.log(rng.random(len(idx_mov))) < log_accept
            acc_idx = idx_mov[accept]
            state.z[acc_idx] = candidate.z[accept]
            state.target[acc_idx] = candidate.target[accept]
            state.proposal[acc_idx] = candidate.proposal[accept]
        if beta == 1:
            break
    return bij.inverse(state.z)
