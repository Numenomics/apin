"""Scientific simulators for the opt-in Prism frontier panel."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solveh_banded
from scipy.special import expit

from .prism_eval import ParamBound, StructuredFamily
from .sbi import GenerativeFamily, ObservationOracle

_LOG_2PI = math.log(2 * math.pi)


def _standard_normal_logpdf(x):
    return -0.5 * (x.shape[-1] * _LOG_2PI + np.sum(x * x, axis=-1))


def porous_darcy() -> StructuredFamily:
    """Cell-centred finite volumes, zero boundary pressure and two source/sink pairs."""
    side = 16
    cells = np.arange(side**2).reshape(side, side)
    coord = (np.arange(side) + 0.5) / side
    # Cosine eigenfunctions of a Neumann Laplacian covariance (Matérn spectrum).
    modes = sorted(np.ndindex(side, side), key=lambda ij: ij[0] ** 2 + ij[1] ** 2)[:32]
    cosines = np.cos(np.pi * np.outer(np.arange(side), coord))
    cosines[1:] *= math.sqrt(2)
    basis = np.stack([np.outer(cosines[i], cosines[j]).ravel() for i, j in modes])
    scale = np.array([(1 + (i * i + j * j) / 4) ** -1.25 for i, j in modes])
    basis *= (0.9 * scale / np.linalg.norm(scale))[:, None]
    sources = np.zeros((side**2, 2))
    sources[cells[8, [2, 13]], 0] = [1, -1]
    sources[cells[[2, 13], 8], 1] = [1, -1]
    sensors = cells[1::2, 1::2].ravel()
    boundary = np.zeros_like(cells)
    boundary[[0, -1], :] += 1
    boundary[:, [0, -1]] += 1

    def simulate(theta, rng):
        x = np.atleast_2d(theta)
        perm = np.exp(x @ basis + rng.normal(0, 0.16, (len(x), side**2)))
        # Store only the lower band. Harmonic face permeabilities conserve
        # normal flux. Dirichlet faces are half a cell from their centres.
        band = np.zeros((len(x), side + 1, side**2))
        band[:, 0] = 2 * boundary.ravel() * perm
        for offset, left in ((1, cells[:, :-1].ravel()), (side, cells[:-1].ravel())):
            right = left + offset
            face = 2 / (1 / perm[:, left] + 1 / perm[:, right])
            band[:, 0, left] += face
            band[:, 0, right] += face
            band[:, offset, left] = -face
        pressure = np.stack(
            [solveh_banded(b, sources, lower=True, check_finite=False)[sensors] for b in band]
        )
        pressure += rng.normal(0, 0.008, pressure.shape)
        return pressure.reshape(*theta.shape[:-1], 128)

    base = GenerativeFamily(
        "frontier_porous_darcy_32d",
        32,
        128,
        "simulator",
        lambda n, rng: rng.standard_normal((n, 32)),
        simulate,
        prior_log_density=lambda x: float(_standard_normal_logpdf(x)),
        prior_full_support=True,
        description="2D Darcy pressure tomography with unresolved fine-scale permeability.",
    )
    return StructuredFamily(base, (ParamBound(),) * 32, split="frontier")


def hierarchical_ddm() -> StructuredFamily:
    """Two standardized traits per subject influence speed and response caution."""
    loc = np.array([1.6, 0.3, -1.1, -3.0])
    sd = np.array([0.8, 0.3, 0.3, 0.7])
    bounds = (ParamBound(),) * 4 + (ParamBound("bounded", -2.5, -0.5),) * 4 + (ParamBound(),) * 16
    default_n = 224

    def prior(n, rng):
        return np.column_stack(
            (
                rng.normal(loc, sd, (n, 4)),
                rng.uniform(-2.5, -0.5, (n, 4)),
                rng.standard_normal((n, 16)),
            )
        )

    def log_prior(x):
        if not np.all((-2.5 < x[4:8]) & (x[4:8] < -0.5)):
            return -math.inf
        return float(
            _standard_normal_logpdf((x[:4] - loc) / sd)
            - np.log(sd).sum()
            - 4 * math.log(2)
            + _standard_normal_logpdf(x[8:])
        )

    def simulate_set(theta, n, rng):
        x = np.atleast_2d(theta)
        # Shared latent traits induce correlated random effects across outcomes.
        traits = x[:, 8:].reshape(-1, 8, 2)
        effects = traits @ np.array([[1.0, 0.0, -0.6, -0.8], [0.0, 1.0, 0.8, -0.6]])
        params = x[:, None, :4] + np.exp(x[:, None, 4:8]) * effects
        subject = rng.integers(8, size=(len(x), n))
        speed, caution, delay, lapse = params[np.arange(len(x))[:, None], subject].reshape(-1, 4).T
        coherence = rng.choice([-1.0, -0.5, -0.15, 0.15, 0.5, 1.0], len(speed))
        drift = speed * coherence
        half_width = 0.2 + 0.9 * expit(caution)
        start = 0.1 + 0.6 * expit(delay)
        deadline, dt = 1.8, 0.005
        evidence = np.zeros_like(speed)
        rt = np.full_like(speed, deadline)
        choice = np.zeros_like(speed)
        contaminant = rng.random(len(rt)) < expit(lapse)
        rt[contaminant] = rng.uniform(0.08, 2.4, contaminant.sum())
        choice[contaminant] = rng.choice([-1.0, 1.0], contaminant.sum())
        active = np.flatnonzero(~contaminant)
        # Vectorize short Brownian paths over all still-active trials.
        for step in range(0, math.ceil(deadline / dt), 32):
            if not len(active):
                break
            increments = drift[active, None] * dt + math.sqrt(dt) * rng.standard_normal((len(active), 32))
            paths = evidence[active, None] + np.cumsum(increments, axis=1)
            crossed = np.abs(paths) >= half_width[active, None]
            hit = crossed.any(axis=1)
            first = crossed[hit].argmax(axis=1)
            done = active[hit]
            rt[done] = start[done] + (step + first + 1) * dt
            choice[done] = np.sign(paths[hit, first])
            evidence[active] = paths[:, -1]
            active = active[~hit & (start[active] + (step + 32) * dt < deadline)]
        censored = rt >= deadline
        choice[censored] = 0  # No response was observed.
        rows = np.column_stack(
            (2 * subject.ravel() / 7 - 1, coherence, choice, np.minimum(rt, deadline), censored)
        )
        return rows.reshape(*theta.shape[:-1], n, 5)

    def simulate(theta, rng):
        return simulate_set(theta, default_n, rng).reshape(*theta.shape[:-1], default_n * 5)

    base = GenerativeFamily(
        "frontier_hierarchical_ddm_24d",
        24,
        default_n * 5,
        "simulator",
        prior,
        simulate,
        prior_log_density=log_prior,
        description="Eight-subject drift diffusion with lapses and right-censored first-passage times.",
    )
    return StructuredFamily(base, bounds, "exchangeable_set", 5, "frontier", (128, 320), simulate_set)


def inverse_design():
    """Fixed forward operator and stationary correlated sensor covariance."""
    rng = np.random.default_rng(1741)
    left = np.linalg.qr(rng.standard_normal((128, 64)))[0]
    right = np.linalg.qr(rng.standard_normal((64, 64)))[0]
    forward = (left * np.geomspace(1, 1e-3, 64)) @ right.T
    lag = np.abs(np.subtract.outer(np.arange(128), np.arange(128)))
    return forward, 0.12**2 * 0.65**lag


def ill_posed_inverse() -> StructuredFamily:
    forward, noise = inverse_design()
    chol = np.linalg.cholesky(noise)
    design = np.linalg.solve(chol, forward)
    precision = np.eye(64) + design.T @ design
    posterior_chol = np.linalg.cholesky(np.linalg.inv(precision))
    normalizer = -64 * _LOG_2PI - np.log(chol.diagonal()).sum()

    def simulate(theta, rng):
        return theta @ forward.T + rng.standard_normal((*theta.shape[:-1], 128)) @ chol.T

    def reference(y, n, rng):
        mean = np.linalg.solve(precision, design.T @ np.linalg.solve(chol, y))
        return mean + rng.standard_normal((n, 64)) @ posterior_chol.T

    def make_oracle(y):
        whitened = np.linalg.solve(chol, y)

        def joint(x):
            residual = whitened - x @ design.T
            return _standard_normal_logpdf(x) + normalizer - 0.5 * np.sum(residual**2, axis=-1)

        def grad(x):
            residual = whitened - design @ x
            return float(
                _standard_normal_logpdf(x) + normalizer - 0.5 * residual @ residual
            ), design.T @ residual - x

        def gradient_batch(x):
            return (whitened - x @ design.T) @ design - x

        return ObservationOracle(64, grad, joint, gradient_batch)

    base = GenerativeFamily(
        "frontier_ill_posed_inverse_64d",
        64,
        128,
        "whitebox",
        lambda n, rng: rng.standard_normal((n, 64)),
        simulate,
        prior_log_density=lambda x: float(_standard_normal_logpdf(x)),
        make_oracle=make_oracle,
        prior_full_support=True,
        description="Ill-conditioned linear inverse problem with correlated sensors.",
    )
    return StructuredFamily(base, (ParamBound(),) * 64, split="frontier", reference_posterior=reference)


def damped_spectral() -> StructuredFamily:
    """Four exchangeable (cosine, sine, frequency, damping) tuples and four AR(1) channels."""
    t = np.arange(64) / 16
    phase = np.arange(4) * (np.pi / 2)
    rho = 0.65
    innovation = math.sqrt(1 - rho**2)
    lo, hi = np.array([2.0, 0.08]), np.array([18.0, 1.2])
    bounds = (
        ParamBound(),
        ParamBound(),
        ParamBound("bounded", lo[0], hi[0]),
        ParamBound("bounded", lo[1], hi[1]),
    ) * 4 + (ParamBound(),) * 8
    gaussian_idx = np.r_[np.arange(16).reshape(4, 4)[:, :2].ravel(), 16:24]
    mean = np.repeat([0.0, 0.0, -1.4], [8, 4, 4])
    sd = np.repeat([0.65, 0.4, 0.25], [8, 4, 4])
    prior_const = -np.log(sd).sum() - 4 * np.log(hi - lo).sum()
    likelihood_const = -128 * _LOG_2PI - 4 * 63 * math.log(innovation)

    def prior(n, rng):
        x = np.empty((n, 24))
        x[:, gaussian_idx] = rng.normal(mean, sd, (n, 16))
        x[:, :16].reshape(n, 4, 4)[:, :, 2:] = rng.uniform(lo, hi, (n, 4, 2))
        return x

    def log_prior(x):
        pars = x[..., :16].reshape(*x.shape[:-1], 4, 4)[..., 2:]
        valid = np.all((pars > lo) & (pars < hi), axis=(-1, -2))
        lp = prior_const + _standard_normal_logpdf((x[..., gaussian_idx] - mean) / sd)
        return np.where(valid, lp, -np.inf)

    # Real part of (c - i s) exp[(-gamma + i omega)t + i phase].
    rotation = np.exp(1j * phase)

    def harmonics(x):
        c, s, omega, gamma = np.moveaxis(x[..., :16].reshape(*x.shape[:-1], 4, 4), -1, 0)
        wave = np.exp((1j * omega - gamma)[..., None] * t)
        return wave, (c - 1j * s)[..., None] * wave

    def signal(x, components):
        return (components.sum(axis=-2)[..., None] * rotation).real + x[..., None, 16:20]

    def simulate(theta, rng):
        mu = signal(theta, harmonics(theta)[1])
        noise = rng.standard_normal(mu.shape)
        for j in range(1, 64):
            noise[..., j, :] = rho * noise[..., j - 1, :] + innovation * noise[..., j, :]
        return (mu + noise * np.exp(theta[..., None, 20:])).reshape(*theta.shape[:-1], 256)

    def make_oracle(y):
        obs = np.asarray(y).reshape(64, 4)

        def evaluate(x, gradient=False):
            wave, components = harmonics(x)
            residual = obs - signal(x, components)
            scale = np.exp(-x[..., None, 20:])
            white = residual.copy()
            white[..., 1:, :] = (residual[..., 1:, :] - rho * residual[..., :-1, :]) / innovation
            white *= scale
            ss = np.sum(white**2, axis=-2)
            lp = log_prior(x) + likelihood_const - (64 * x[..., 20:] + 0.5 * ss).sum(-1)
            if not gradient:
                return lp
            # Apply the transpose of the AR whitening filter to the innovations.
            score = white * scale
            score[..., 1:, :] /= innovation
            score[..., :-1, :] -= rho * score[..., 1:, :]
            g = np.empty_like(x)
            projection = score @ rotation
            amplitude = np.einsum("...kt,...t->...k", wave, projection)
            derivative = np.einsum("...kt,...t->...k", components * t, projection)
            g[..., :16] = np.stack(
                (amplitude.real, amplitude.imag, -derivative.imag, -derivative.real), -1
            ).reshape(*x.shape[:-1], 16)
            g[..., 16:20] = score.sum(-2)
            g[..., 20:] = ss - 64
            g[..., gaussian_idx] -= (x[..., gaussian_idx] - mean) / sd**2
            return lp, g

        def joint(x):
            x = np.atleast_2d(x)
            valid = np.isfinite(log_prior(x))
            lp = np.full(len(x), -np.inf)
            lp[valid] = evaluate(x[valid])
            return lp

        def grad(x):
            if not np.isfinite(log_prior(x)):
                return -math.inf, np.zeros(24)
            lp, gradient = evaluate(x, True)
            return float(lp), gradient

        return ObservationOracle(24, grad, joint, lambda x: evaluate(x, True)[1])

    base = GenerativeFamily(
        "frontier_damped_spectral_24d",
        24,
        256,
        "whitebox",
        prior,
        simulate,
        prior_log_density=lambda x: float(log_prior(x)),
        make_oracle=make_oracle,
        description="Phase-shifted damped spectral mixtures with stationary channel-wise AR(1) noise.",
    )
    return StructuredFamily(base, bounds, "sequence_1d", 4, "frontier")
