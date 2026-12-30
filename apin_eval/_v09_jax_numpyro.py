"""Native JAX/BlackJAX (`(logprior, loglik, sample_prior)`) and idiomatic NumPyro backends for `v09_pymc_jax`.

Imports `jax` and `numpyro` lazily so pure NumPy/SciPy environments remain dependency-free.
Every model supports:
- 32-point constrained-space `(logp, grad)` parity in FP64 (`jax_enable_x64=True`).
- Explicit `(logprior, loglik, sample_prior)` split in unconstrained space so `blackjax_smc`
  uses true `"prior_to_posterior"` tempering automatically.
- Idiomatic NumPyro generative specification (`numpyro.sample` / `numpyro.factor`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np

from .baselines._jax_lane import PriorLikelihoodSpec, import_optional
from .native_ppl_parity import ConstrainedLpGrad, ConstrainedParamSpec

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)
LOG_3_4 = math.log(0.75)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_3 = math.sqrt(3.0)
FLOAT64_TINY = float(np.finfo(np.float64).tiny)


def _ensure_jax_x64() -> tuple[Any, Any, Any]:
    jax = import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = import_optional("jax.numpy")
    jsp = import_optional("jax.scipy.special")
    return jax, jnp, jsp


# ---------------------------------------------------------------------------
# Generic ConstrainedParamSpec <-> Unconstrained Bijector in JAX FP64
# ---------------------------------------------------------------------------


def _constrain_specs_jax(
    u: Any, specs: Sequence[ConstrainedParamSpec], jnp: Any, jax: Any
) -> tuple[Any, Any]:
    """Map unconstrained `u` (shape `(D,)`) -> `(theta, log_abs_det_J)`."""
    chunks: list[Any] = []
    log_det = jnp.asarray(0.0, dtype=jnp.float64)
    offset = 0
    for s in specs:
        k = s.unconstrained_size
        sl = u[offset : offset + k]
        offset += k
        if s.domain == "real":
            chunks.append(sl)
        elif s.domain == "positive":
            chunks.append(jnp.exp(sl))
            log_det = log_det + jnp.sum(sl)
        elif s.domain == "lower":
            assert s.lower is not None
            chunks.append(float(s.lower) + jnp.exp(sl))
            log_det = log_det + jnp.sum(sl)
        elif s.domain == "upper":
            assert s.upper is not None
            chunks.append(float(s.upper) - jnp.exp(sl))
            log_det = log_det + jnp.sum(sl)
        elif s.domain == "interval":
            assert s.lower is not None and s.upper is not None
            lo = float(s.lower)
            hi = float(s.upper)
            span = hi - lo
            sig = jax.nn.sigmoid(sl)
            chunks.append(lo + span * sig)
            # log(span * sig * (1 - sig)) = log(span) - softplus(-sl) - softplus(sl)
            log_det = log_det + jnp.sum(math.log(span) - jax.nn.softplus(-sl) - jax.nn.softplus(sl))
        elif s.domain == "simplex":
            logits = jnp.concatenate([sl, jnp.zeros((1,), dtype=jnp.float64)])
            log_p = jax.nn.log_softmax(logits)
            chunks.append(jnp.exp(log_p))
            log_det = log_det + jnp.sum(log_p)
        else:
            raise ValueError(f"unsupported domain for JAX bijector: {s.domain!r}")
    return jnp.concatenate(chunks), log_det


def _unconstrain_specs_jax(
    theta: Any, specs: Sequence[ConstrainedParamSpec], jnp: Any
) -> Any:
    """Inverse map constrained `theta` -> unconstrained `u` (shape `(D,)`)."""
    chunks: list[Any] = []
    offset = 0
    eps = 1e-12
    for s in specs:
        k = s.constrained_size
        sl = theta[offset : offset + k]
        offset += k
        if s.domain == "real":
            chunks.append(sl)
        elif s.domain == "positive":
            chunks.append(jnp.log(jnp.maximum(sl, eps)))
        elif s.domain == "lower":
            assert s.lower is not None
            chunks.append(jnp.log(jnp.maximum(sl - float(s.lower), eps)))
        elif s.domain == "upper":
            assert s.upper is not None
            chunks.append(jnp.log(jnp.maximum(float(s.upper) - sl, eps)))
        elif s.domain == "interval":
            assert s.lower is not None and s.upper is not None
            lo = float(s.lower)
            span = float(s.upper) - lo
            p = jnp.clip((sl - lo) / span, eps, 1.0 - eps)
            chunks.append(jnp.log(p) - jnp.log1p(-p))
        elif s.domain == "simplex":
            p = jnp.clip(sl, eps, 1.0)
            p = p / jnp.sum(p)
            chunks.append(jnp.log(p[:-1]) - jnp.log(p[-1]))
        else:
            raise ValueError(f"unsupported domain for JAX unconstrain: {s.domain!r}")
    return jnp.concatenate(chunks)


# ---------------------------------------------------------------------------
# Pure JAX FP64 distribution & special-function primitives
# ---------------------------------------------------------------------------


def _jax_ive_int(J: Any, a: Any, jnp: Any, jsp: Any, n_terms: int = 100) -> Any:
    """Exact exponentially scaled modified Bessel I_j(a) = exp(-a) I_j(a) for integer j >= 0, a > 0."""
    J_col = jnp.asarray(J, dtype=jnp.float64)[:, None]
    k_row = jnp.arange(n_terms, dtype=jnp.float64)[None, :]
    log_half_a = jnp.log(0.5 * a)
    log_terms = -a + (J_col + 2.0 * k_row) * log_half_a - jsp.gammaln(k_row + 1.0) - jsp.gammaln(J_col + k_row + 1.0)
    return jnp.sum(jnp.exp(log_terms), axis=1)


def _lp_normal(x: Any, mu: Any, sigma: Any, jnp: Any) -> Any:
    z = (x - mu) / sigma
    return jnp.sum(-0.5 * z * z - jnp.log(sigma) - HALF_LOG_2PI)


def _lp_half_normal(x: Any, sigma: Any, jnp: Any) -> Any:
    return jnp.sum(LOG_2 - 0.5 * (x / sigma) ** 2 - jnp.log(sigma) - HALF_LOG_2PI)


def _lp_lognormal(x: Any, mu: float, sigma: float, jnp: Any) -> Any:
    lx = jnp.log(x)
    z = (lx - mu) / sigma
    return jnp.sum(-lx - math.log(sigma) - HALF_LOG_2PI - 0.5 * z * z)


def _lp_gamma(x: Any, alpha: float, beta: float, jnp: Any) -> Any:
    return jnp.sum(alpha * math.log(beta) - math.lgamma(alpha) + (alpha - 1.0) * jnp.log(x) - beta * x)


def _lp_beta(x: Any, a: Any, b: Any, jnp: Any, jsp: Any) -> Any:
    return jnp.sum(
        jsp.gammaln(a + b) - jsp.gammaln(a) - jsp.gammaln(b) + (a - 1.0) * jnp.log(x) + (b - 1.0) * jnp.log1p(-x)
    )


def _lp_laplace(x: Any, mu: float, scale: float, jnp: Any) -> Any:
    return jnp.sum(-math.log(2.0 * scale) - jnp.abs(x - mu) / scale)


def _lp_exponential(x: Any, rate: float, jnp: Any) -> Any:
    return jnp.sum(math.log(rate) - rate * x)


def _lp_pareto(x: Any, scale: float, alpha: float, jnp: Any) -> Any:
    return jnp.sum(math.log(alpha) + alpha * math.log(scale) - (alpha + 1.0) * jnp.log(x))


def _lp_dirichlet(p: Any, alpha: Any, jnp: Any, jsp: Any) -> Any:
    # Supports 1D (K,) or 2D (M, K)
    return jnp.sum(
        jsp.gammaln(jnp.sum(alpha, axis=-1))
        - jnp.sum(jsp.gammaln(alpha), axis=-1)
        + jnp.sum((alpha - 1.0) * jnp.log(p), axis=-1)
    )


# ---------------------------------------------------------------------------
# V09JaxTarget wrapper exposing prior_to_posterior tempering + constrained parity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V09UnconstrainedJaxTarget:
    """Callable unconstrained logp target exposing `.logprior`, `.loglik`, `.sample_prior` for `blackjax_smc`."""

    case_id: str
    dim: int
    logprior: Callable[[Any], Any]
    loglik: Callable[[Any], Any]
    sample_prior: Callable[[Any, int], Any]

    def __call__(self, u: Any) -> Any:
        return self.logprior(u) + self.loglik(u)

    def prior_likelihood_spec(self) -> PriorLikelihoodSpec:
        return PriorLikelihoodSpec(
            logprior_fn=self.logprior,
            loglik_fn=self.loglik,
            sample_prior_fn=self.sample_prior,
        )


@dataclass(frozen=True)
class V09JaxTarget:
    """Complete JAX/BlackJAX target in both constrained and unconstrained coordinates."""

    case_id: str
    dim: int
    param_specs: tuple[ConstrainedParamSpec, ...]
    logprior_constrained: Callable[[Any], Any]
    loglik_constrained: Callable[[Any], Any]
    sample_prior_constrained: Callable[[Any, int], Any]

    def logp_constrained(self, theta: Any) -> Any:
        return self.logprior_constrained(theta) + self.loglik_constrained(theta)

    def constrained_lp_grad(self) -> ConstrainedLpGrad:
        jax, jnp, _ = _ensure_jax_x64()
        vg = jax.jit(jax.value_and_grad(self.logp_constrained))

        def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
            lp, g = vg(jnp.asarray(theta, dtype=jnp.float64))
            return float(lp), np.asarray(g, dtype=np.float64)

        return _eval

    def unconstrained_target(self) -> V09UnconstrainedJaxTarget:
        jax, jnp, _ = _ensure_jax_x64()
        specs = self.param_specs
        lp_c = self.logprior_constrained
        ll_c = self.loglik_constrained
        sp_c = self.sample_prior_constrained

        def _logprior_u(u: Any) -> Any:
            th, ldj = _constrain_specs_jax(jnp.asarray(u, dtype=jnp.float64), specs, jnp, jax)
            return lp_c(th) + ldj

        def _loglik_u(u: Any) -> Any:
            th, _ = _constrain_specs_jax(jnp.asarray(u, dtype=jnp.float64), specs, jnp, jax)
            return ll_c(th)

        def _sample_prior_u(key: Any, n: int) -> Any:
            draws_c = sp_c(key, int(n))
            return jax.vmap(lambda th: _unconstrain_specs_jax(th, specs, jnp))(draws_c)

        return V09UnconstrainedJaxTarget(
            case_id=self.case_id,
            dim=self.dim,
            logprior=_logprior_u,
            loglik=_loglik_u,
            sample_prior=_sample_prior_u,
        )

    def prior_likelihood_spec(self) -> PriorLikelihoodSpec:
        return self.unconstrained_target().prior_likelihood_spec()


# ---------------------------------------------------------------------------
# Per-model JAX/BlackJAX builders (all 13 models)
# ---------------------------------------------------------------------------


def _build_jax_mmm(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    T = int(data["T"])
    l_max = int(data["l_max"])
    y_s = jnp.asarray(data["y_s"], dtype=jnp.float64)
    x_sc = np.asarray(data["x_sc"], dtype=np.float64)
    C = jnp.asarray(data["C"], dtype=jnp.float64)
    F = jnp.asarray(data["F"], dtype=jnp.float64)
    prior_sigma = jnp.asarray(data["prior_sigma"], dtype=jnp.float64)
    X_lag = np.zeros((2, T, l_max), dtype=np.float64)
    for c in range(2):
        for lag in range(l_max):
            X_lag[c, lag:, lag] = x_sc[: T - lag, c]
    X_lag_j = jnp.asarray(X_lag, dtype=jnp.float64)
    lags = jnp.arange(l_max, dtype=jnp.float64)

    def logprior(th: Any) -> Any:
        return (
            _lp_normal(th[0], 0.5, 0.2, jnp)
            + _lp_beta(th[1:3], 1.0, 3.0, jnp, jsp)
            + _lp_gamma(th[3:5], 3.0, 1.0, jnp)
            + _lp_half_normal(th[5:7], prior_sigma, jnp)
            + _lp_normal(th[7:10], 0.0, 0.05, jnp)
            + _lp_laplace(th[10:14], 0.0, 0.2, jnp)
            + _lp_half_normal(th[14], 6.0, jnp)
        )

    def loglik(th: Any) -> Any:
        intercept = th[0]
        alpha = th[1:3]
        lam = th[3:5]
        beta = th[5:7]
        gamma_c = th[7:10]
        gamma_f = th[10:14]
        sigma = th[14]
        w0 = alpha[0] ** lags
        w1 = alpha[1] ** lags
        a0 = X_lag_j[0] @ w0
        a1 = X_lag_j[1] @ w1
        m0 = beta[0] * jnp.tanh(0.5 * lam[0] * a0)
        m1 = beta[1] * jnp.tanh(0.5 * lam[1] * a1)
        mu = intercept + m0 + m1 + C @ gamma_c + F @ gamma_f
        return _lp_normal(y_s, mu, sigma, jnp)

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 7)
        intercept = 0.5 + 0.2 * jax.random.normal(ks[0], (n, 1), dtype=jnp.float64)
        alpha = jax.random.beta(ks[1], 1.0, 3.0, shape=(n, 2), dtype=jnp.float64)
        lam = jax.random.gamma(ks[2], 3.0, shape=(n, 2), dtype=jnp.float64)
        beta = jnp.abs(jax.random.normal(ks[3], (n, 2), dtype=jnp.float64)) * prior_sigma[None, :]
        gamma_c = 0.05 * jax.random.normal(ks[4], (n, 3), dtype=jnp.float64)
        gamma_f = 0.2 * jax.random.laplace(ks[5], shape=(n, 4), dtype=jnp.float64)
        sigma = 6.0 * jnp.abs(jax.random.normal(ks[6], (n, 1), dtype=jnp.float64))
        return jnp.concatenate([intercept, alpha, lam, beta, gamma_c, gamma_f, sigma], axis=1)

    return V09JaxTarget("v09_pymc_mmm", 15, specs, logprior, loglik, sample_prior)


def _build_jax_births_hsgp(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    y = jnp.asarray(data["y"], dtype=jnp.float64)
    dow = jnp.asarray(data["dow"], dtype=jnp.int64)
    omega_tr = jnp.asarray(data["omega_trend"], dtype=jnp.float64)
    phi_tr = jnp.asarray(data["phi_trend"], dtype=jnp.float64)
    phi_cos = jnp.asarray(data["phi_cos"], dtype=jnp.float64)
    phi_sin = jnp.asarray(data["phi_sin"], dtype=jnp.float64)
    ls_tr_mu = float(data["ls_trend_mu"])
    ls_yr_mu = float(data["ls_year_mu"])
    J = jnp.arange(int(data["m_periodic"]), dtype=jnp.float64)
    c_per = jnp.where(J > 0, 2.0, 1.0)

    def logprior(th: Any) -> Any:
        return (
            _lp_half_normal(th[0], 1.0, jnp)
            + _lp_lognormal(th[1], ls_tr_mu, 1.0, jnp)
            + _lp_normal(th[2:22], 0.0, 1.0, jnp)
            + _lp_half_normal(th[22], 1.0, jnp)
            + _lp_lognormal(th[23], ls_yr_mu, 1.0, jnp)
            + _lp_normal(th[24:44], 0.0, 1.0, jnp)
            + _lp_normal(th[44:63], 0.0, 1.0, jnp)
            + _lp_normal(th[63:69], 0.0, 1.0, jnp)
            + _lp_half_normal(th[69], 0.5, jnp)
        )

    def loglik(th: Any) -> Any:
        amp_tr, ls_tr = th[0], th[1]
        b_tr = th[2:22]
        amp_yr, ls_yr = th[22], th[23]
        b_cos = th[24:44]
        b_sin = th[44:63]
        b_dow = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), th[63:69]])
        sigma = th[69]

        s_tr = jnp.sqrt(amp_tr * SQRT_2PI * ls_tr * jnp.exp(-0.5 * (ls_tr * omega_tr) ** 2))
        f_tr = phi_tr @ (s_tr * b_tr)

        a = 1.0 / (4.0 * ls_yr * ls_yr)
        q2 = jnp.maximum(c_per * _jax_ive_int(J, a, jnp, jsp), FLOAT64_TINY)
        s_yr = amp_yr * jnp.sqrt(q2)
        f_yr = phi_cos @ (s_yr * b_cos) + phi_sin @ (s_yr[1:] * b_sin)
        mu = f_tr + f_yr + b_dow[dow]
        return _lp_normal(y, mu, sigma, jnp)

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 6)
        amp_tr = jnp.abs(jax.random.normal(ks[0], (n, 1), dtype=jnp.float64))
        ls_tr = jnp.exp(ls_tr_mu + jax.random.normal(ks[1], (n, 1), dtype=jnp.float64))
        b_tr = jax.random.normal(ks[2], (n, 20), dtype=jnp.float64)
        amp_yr = jnp.abs(jax.random.normal(ks[3], (n, 1), dtype=jnp.float64))
        ls_yr = jnp.exp(ls_yr_mu + jax.random.normal(ks[4], (n, 1), dtype=jnp.float64))
        rest = jax.random.normal(ks[5], (n, 46), dtype=jnp.float64)
        b_per_dow = rest[:, :45]
        sigma = 0.5 * jnp.abs(rest[:, 45:46])
        return jnp.concatenate([amp_tr, ls_tr, b_tr, amp_yr, ls_yr, b_per_dow, sigma], axis=1)

    return V09JaxTarget("v09_births_hsgp", 70, specs, logprior, loglik, sample_prior)


def _build_jax_rugby(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    T = int(data["T"])
    home_idx = jnp.asarray(data["home_idx"], dtype=jnp.int64)
    away_idx = jnp.asarray(data["away_idx"], dtype=jnp.int64)
    home_score = jnp.asarray(data["home_score"], dtype=jnp.float64)
    away_score = jnp.asarray(data["away_score"], dtype=jnp.float64)
    const_pois = float(-np.sum(np.asarray(jsp.gammaln(home_score + 1.0))) - np.sum(np.asarray(jsp.gammaln(away_score + 1.0))))

    def logprior(th: Any) -> Any:
        home, sd_att, sd_def, intercept = th[0], th[1], th[2], th[3]
        atts_star = th[4 : 4 + T]
        defs_star = th[4 + T : 4 + 2 * T]
        return (
            _lp_normal(home, 0.0, 1.0, jnp)
            + _lp_half_normal(sd_att, 2.0, jnp)
            + _lp_half_normal(sd_def, 2.0, jnp)
            + _lp_normal(intercept, 3.0, 1.0, jnp)
            + _lp_normal(atts_star, 0.0, sd_att, jnp)
            + _lp_normal(defs_star, 0.0, sd_def, jnp)
        )

    def loglik(th: Any) -> Any:
        home, intercept = th[0], th[3]
        atts_star = th[4 : 4 + T]
        defs_star = th[4 + T : 4 + 2 * T]
        atts = atts_star - jnp.mean(atts_star)
        defs = defs_star - jnp.mean(defs_star)
        eta_h = intercept + home + atts[home_idx] + defs[away_idx]
        eta_a = intercept + atts[away_idx] + defs[home_idx]
        return jnp.sum(home_score * eta_h - jnp.exp(eta_h)) + jnp.sum(away_score * eta_a - jnp.exp(eta_a)) + const_pois

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 6)
        home = jax.random.normal(ks[0], (n, 1), dtype=jnp.float64)
        sd_att = 2.0 * jnp.abs(jax.random.normal(ks[1], (n, 1), dtype=jnp.float64))
        sd_def = 2.0 * jnp.abs(jax.random.normal(ks[2], (n, 1), dtype=jnp.float64))
        intercept = 3.0 + jax.random.normal(ks[3], (n, 1), dtype=jnp.float64)
        atts_star = jax.random.normal(ks[4], (n, T), dtype=jnp.float64) * sd_att
        defs_star = jax.random.normal(ks[5], (n, T), dtype=jnp.float64) * sd_def
        return jnp.concatenate([home, sd_att, sd_def, intercept, atts_star, defs_star], axis=1)

    return V09JaxTarget("v09_six_nations_rugby", 16, specs, logprior, loglik, sample_prior)


def _build_jax_coal(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    T = int(data["T"])
    n_early = jnp.asarray(data["n_early"], dtype=jnp.float64)
    n_late = jnp.asarray(data["n_late"], dtype=jnp.float64)
    sum_y_early = jnp.asarray(data["sum_y_early"], dtype=jnp.float64)
    sum_y_late = jnp.asarray(data["sum_y_late"], dtype=jnp.float64)
    obs_counts = jnp.asarray(data["obs_counts"], dtype=jnp.float64)
    const_pois = float(-np.sum(np.asarray(jsp.gammaln(obs_counts + 1.0))))
    log_prior_s = -math.log(float(T))

    def logprior(th: Any) -> Any:
        return _lp_exponential(th[0], 1.0, jnp) + _lp_exponential(th[1], 1.0, jnp)

    def loglik(th: Any) -> Any:
        r_e, r_l = th[0], th[1]
        ll_s = log_prior_s + sum_y_early * jnp.log(r_e) - n_early * r_e + sum_y_late * jnp.log(r_l) - n_late * r_l + const_pois
        return jsp.logsumexp(ll_s)

    def sample_prior(key: Any, n: int) -> Any:
        return jax.random.exponential(key, shape=(n, 2), dtype=jnp.float64)

    return V09JaxTarget("v09_coal_mining_disasters", 2, specs, logprior, loglik, sample_prior)


def _build_jax_german_sparse_logistic(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, _ = _ensure_jax_x64()
    X = jnp.asarray(data["X"], dtype=jnp.float64)
    y = jnp.asarray(data["y"], dtype=jnp.float64)
    P = int(data["P"])

    def logprior(th: Any) -> Any:
        return (
            _lp_gamma(th[0], 0.5, 0.5, jnp)
            + _lp_gamma(th[1 : 1 + P], 0.5, 0.5, jnp)
            + _lp_normal(th[1 + P : 1 + 2 * P], 0.0, 1.0, jnp)
        )

    def loglik(th: Any) -> Any:
        w = th[1 + P : 1 + 2 * P] * th[1 : 1 + P] * th[0]
        eta = X @ w
        return jnp.sum(y * eta - jax.nn.softplus(eta))

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 3)
        g_scale = jax.random.gamma(ks[0], 0.5, shape=(n, 1), dtype=jnp.float64) / 0.5
        loc_scales = jax.random.gamma(ks[1], 0.5, shape=(n, P), dtype=jnp.float64) / 0.5
        u_w = jax.random.normal(ks[2], shape=(n, P), dtype=jnp.float64)
        return jnp.concatenate([g_scale, loc_scales, u_w], axis=1)

    return V09JaxTarget("v09_german_credit_sparse_logistic", 51, specs, logprior, loglik, sample_prior)


def _build_jax_baseball(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    N = int(data["N"])
    at_bats = jnp.asarray(data["at_bats"], dtype=jnp.float64)
    hits = jnp.asarray(data["hits"], dtype=jnp.float64)
    const_bin = float(
        np.sum(np.asarray(jsp.gammaln(at_bats + 1.0) - jsp.gammaln(hits + 1.0) - jsp.gammaln(at_bats - hits + 1.0)))
    )

    def logprior(th: Any) -> Any:
        m, kappa = th[0], th[1]
        phi = th[2 : 2 + N]
        return _lp_pareto(kappa, 1.0, 1.5, jnp) + _lp_beta(phi, m * kappa, (1.0 - m) * kappa, jnp, jsp)

    def loglik(th: Any) -> Any:
        phi = th[2 : 2 + N]
        return jnp.sum(hits * jnp.log(phi) + (at_bats - hits) * jnp.log1p(-phi)) + const_bin

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 3)
        m = jax.random.uniform(ks[0], shape=(n, 1), dtype=jnp.float64, minval=1e-4, maxval=1.0 - 1e-4)
        u_par = jax.random.uniform(ks[1], shape=(n, 1), dtype=jnp.float64, minval=1e-6, maxval=1.0)
        kappa = u_par ** (-1.0 / 1.5)
        phi = jax.random.beta(ks[2], m * kappa, (1.0 - m) * kappa, shape=(n, N), dtype=jnp.float64)
        return jnp.concatenate([m, kappa, phi], axis=1)

    return V09JaxTarget("v09_efron_morris_baseball", 20, specs, logprior, loglik, sample_prior)


def _build_jax_ucb_admit(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    dept = jnp.asarray(data["dept"], dtype=jnp.int64)
    male = jnp.asarray(data["male"], dtype=jnp.float64)
    apps = jnp.asarray(data["applications"], dtype=jnp.float64)
    admit = jnp.asarray(data["admit"], dtype=jnp.float64)
    n_dept = int(data["n_dept"])
    const_bin = float(
        np.sum(np.asarray(jsp.gammaln(apps + 1.0) - jsp.gammaln(admit + 1.0) - jsp.gammaln(apps - admit + 1.0)))
    )

    def logprior(th: Any) -> Any:
        v_mu = th[0:2]
        sigma = th[2:4]
        rho = th[4]
        z = th[5:17]
        return (
            _lp_normal(v_mu[0], 0.0, 4.0, jnp)
            + _lp_normal(v_mu[1], 0.0, 1.0, jnp)
            + _lp_half_normal(sigma, 1.0, jnp)
            + (LOG_3_4 + jnp.log1p(-rho * rho))
            + _lp_normal(z, 0.0, 1.0, jnp)
        )

    def loglik(th: Any) -> Any:
        v_mu = th[0:2]
        sigma = th[2:4]
        rho = th[4]
        z = th[5:17].reshape(n_dept, 2)
        L11 = jnp.sqrt(1.0 - rho * rho)
        v0 = sigma[0] * z[:, 0]
        v1 = sigma[1] * (rho * z[:, 0] + L11 * z[:, 1])
        logits = v_mu[0] + v0[dept] + (v_mu[1] + v1[dept]) * male
        return jnp.sum(admit * logits - apps * jax.nn.softplus(logits)) + const_bin

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 5)
        v_mu0 = 4.0 * jax.random.normal(ks[0], (n, 1), dtype=jnp.float64)
        v_mu1 = jax.random.normal(ks[1], (n, 1), dtype=jnp.float64)
        sigma = jnp.abs(jax.random.normal(ks[2], (n, 2), dtype=jnp.float64))
        rho = 2.0 * jax.random.beta(ks[3], 2.0, 2.0, shape=(n, 1), dtype=jnp.float64) - 1.0
        z = jax.random.normal(ks[4], (n, 12), dtype=jnp.float64)
        return jnp.concatenate([v_mu0, v_mu1, sigma, rho, z], axis=1)

    return V09JaxTarget("v09_ucb_admit_glmm", 17, specs, logprior, loglik, sample_prior)


def _build_jax_semi_supervised_hmm(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    K = int(data["K"])
    V = int(data["V"])
    sup_cats = jnp.asarray(data["sup_cats"], dtype=jnp.int64)
    sup_words = jnp.asarray(data["sup_words"], dtype=jnp.int64)
    unsup_words = jnp.asarray(data["unsup_words"], dtype=jnp.int64)
    trans_alpha = jnp.asarray(data["trans_alpha"], dtype=jnp.float64)
    emit_alpha = jnp.asarray(data["emit_alpha"], dtype=jnp.float64)
    log_pi0 = -math.log(float(K))

    def logprior(th: Any) -> Any:
        T_mat = th[: K * K].reshape(K, K)
        E_mat = th[K * K : K * K + K * V].reshape(K, V)
        return _lp_dirichlet(T_mat, jnp.broadcast_to(trans_alpha, (K, K)), jnp, jsp) + _lp_dirichlet(
            E_mat, jnp.broadcast_to(emit_alpha, (K, V)), jnp, jsp
        )

    def loglik(th: Any) -> Any:
        T_mat = th[: K * K].reshape(K, K)
        E_mat = th[K * K : K * K + K * V].reshape(K, V)
        logT = jnp.log(T_mat)
        logE = jnp.log(E_mat)
        ll_sup = jnp.sum(logT[sup_cats[:-1], sup_cats[1:]]) + jnp.sum(logE[sup_cats, sup_words])

        init_alpha = log_pi0 + logE[:, unsup_words[0]]

        def _step(prev_alpha: Any, w_t: Any) -> tuple[Any, None]:
            nxt = logE[:, w_t] + jsp.logsumexp(prev_alpha[:, None] + logT, axis=0)
            return nxt, None

        final_alpha, _ = jax.lax.scan(_step, init_alpha, unsup_words[1:])
        return ll_sup + jsp.logsumexp(final_alpha)

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 2)
        T_s = jax.random.dirichlet(ks[0], trans_alpha, shape=(n, K)).astype(jnp.float64).reshape(n, K * K)
        E_s = jax.random.dirichlet(ks[1], emit_alpha, shape=(n, K)).astype(jnp.float64).reshape(n, K * V)
        return jnp.concatenate([T_s, E_s], axis=1)

    return V09JaxTarget("v09_semi_supervised_hmm", 33, specs, logprior, loglik, sample_prior)


def _build_jax_brownian(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, _ = _ensure_jax_x64()
    T = int(data["T"])
    obs_idx = jnp.asarray(data["obs_indices"], dtype=jnp.int64)
    obs_val = jnp.asarray(data["obs_values"], dtype=jnp.float64)

    def logprior(th: Any) -> Any:
        s_in, s_obs = th[0], th[1]
        locs = th[2 : 2 + T]
        diffs = jnp.concatenate([locs[:1], locs[1:] - locs[:-1]])
        return _lp_lognormal(s_in, 0.0, 2.0, jnp) + _lp_lognormal(s_obs, 0.0, 2.0, jnp) + _lp_normal(diffs, 0.0, s_in, jnp)

    def loglik(th: Any) -> Any:
        s_obs = th[1]
        locs = th[2 : 2 + T]
        return _lp_normal(obs_val, locs[obs_idx], s_obs, jnp)

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 3)
        s_in = jnp.exp(2.0 * jax.random.normal(ks[0], (n, 1), dtype=jnp.float64))
        s_obs = jnp.exp(2.0 * jax.random.normal(ks[1], (n, 1), dtype=jnp.float64))
        eps = jax.random.normal(ks[2], (n, T), dtype=jnp.float64) * s_in
        locs = jnp.cumsum(eps, axis=1)
        return jnp.concatenate([s_in, s_obs, locs], axis=1)

    return V09JaxTarget("v09_brownian_motion_missing", 32, specs, logprior, loglik, sample_prior)


def _build_jax_lorenz(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, _ = _ensure_jax_x64()
    T = int(data["T"])
    h = float(data["step_size"])
    sqrt_h = math.sqrt(h)
    obs_idx = jnp.asarray(data["obs_indices"], dtype=jnp.int64)
    obs_y = jnp.asarray(data["obs_y"], dtype=jnp.float64)

    def logprior(th: Any) -> Any:
        s_in, s_obs = th[0], th[1]
        lat = th[2 : 2 + 3 * T].reshape(T, 3)
        prev = lat[:-1]
        x, y_v, z_v = prev[:, 0], prev[:, 1], prev[:, 2]
        drift = jnp.stack([10.0 * (y_v - x), x * (28.0 - z_v) - y_v, x * y_v - (8.0 / 3.0) * z_v], axis=1)
        mean_next = prev + h * drift
        return (
            _lp_lognormal(s_in, -1.0, 1.0, jnp)
            + _lp_lognormal(s_obs, -1.0, 1.0, jnp)
            + _lp_normal(lat[0], 0.0, 1.0, jnp)
            + _lp_normal(lat[1:], mean_next, sqrt_h * s_in, jnp)
        )

    def loglik(th: Any) -> Any:
        s_obs = th[1]
        lat = th[2 : 2 + 3 * T].reshape(T, 3)
        return _lp_normal(obs_y, lat[obs_idx, 0], s_obs, jnp)

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 4)
        s_in = jnp.exp(-1.0 + jax.random.normal(ks[0], (n, 1), dtype=jnp.float64))
        s_obs = jnp.exp(-1.0 + jax.random.normal(ks[1], (n, 1), dtype=jnp.float64))
        lat0 = jax.random.normal(ks[2], (n, 3), dtype=jnp.float64)
        eps = jax.random.normal(ks[3], (T - 1, n, 3), dtype=jnp.float64)

        def _step(prev: Any, e_t: Any) -> tuple[Any, Any]:
            x, y_v, z_v = prev[:, 0], prev[:, 1], prev[:, 2]
            drift = jnp.stack([10.0 * (y_v - x), x * (28.0 - z_v) - y_v, x * y_v - (8.0 / 3.0) * z_v], axis=1)
            nxt = prev + h * drift + sqrt_h * s_in * e_t
            return nxt, nxt

        _, rest = jax.lax.scan(_step, lat0, eps)  # (T-1, n, 3)
        lat = jnp.concatenate([lat0[:, None, :], jnp.swapaxes(rest, 0, 1)], axis=1).reshape(n, 3 * T)
        return jnp.concatenate([s_in, s_obs, lat], axis=1)

    return V09JaxTarget("v09_lorenz_bridge", 92, specs, logprior, loglik, sample_prior)


def _build_jax_irt(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, _ = _ensure_jax_x64()
    n_s = int(data["num_students"])
    n_q = int(data["num_questions"])
    s_ids = jnp.asarray(data["student_ids"], dtype=jnp.int64)
    q_ids = jnp.asarray(data["question_ids"], dtype=jnp.int64)
    correct = jnp.asarray(data["correct"], dtype=jnp.float64)

    def logprior(th: Any) -> Any:
        return (
            _lp_normal(th[0], 0.75, 1.0, jnp)
            + _lp_normal(th[1 : 1 + n_s], 0.0, 1.0, jnp)
            + _lp_normal(th[1 + n_s : 1 + n_s + n_q], 0.0, 1.0, jnp)
        )

    def loglik(th: Any) -> Any:
        mean_ab = th[0]
        stud_ab = th[1 : 1 + n_s]
        q_diff = th[1 + n_s : 1 + n_s + n_q]
        logits = stud_ab[s_ids] - q_diff[q_ids] + mean_ab
        return jnp.sum(correct * logits - jax.nn.softplus(logits))

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 2)
        mean_ab = 0.75 + jax.random.normal(ks[0], (n, 1), dtype=jnp.float64)
        rest = jax.random.normal(ks[1], (n, n_s + n_q), dtype=jnp.float64)
        return jnp.concatenate([mean_ab, rest], axis=1)

    return V09JaxTarget("v09_synthetic_irt", 501, specs, logprior, loglik, sample_prior)


def _build_jax_lgcp(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    N = int(data["N"])
    dist_mat = jnp.asarray(data["dist_mat"], dtype=jnp.float64)
    log_extents = jnp.asarray(data["log_extents"], dtype=jnp.float64)
    counts = jnp.asarray(data["counts"], dtype=jnp.float64)
    mean_log_int = float(data["mean_log_intensity"])
    eye_N = jnp.eye(N, dtype=jnp.float64)
    const_pois = float(-np.sum(np.asarray(jsp.gammaln(counts + 1.0))))

    def _cov(amp: Any, ls: Any) -> Any:
        a = amp + 0.001
        ell = ls + 0.001
        u = SQRT_3 * dist_mat / ell
        return (a * a) * (1.0 + u) * jnp.exp(-u) + 1e-6 * eye_N

    def logprior(th: Any) -> Any:
        amp, ls = th[0], th[1]
        log_int = th[2 : 2 + N]
        K = _cov(amp, ls)
        L = jnp.linalg.cholesky(K)
        r = log_int - mean_log_int
        y_sol = jax.scipy.linalg.solve_triangular(L, r, lower=True)
        lp_gp = -0.5 * jnp.dot(y_sol, y_sol) - jnp.sum(jnp.log(jnp.diag(L))) - N * HALF_LOG_2PI
        return _lp_lognormal(amp, -1.0, 0.5, jnp) + _lp_lognormal(ls, -1.0, 1.0, jnp) + lp_gp

    def loglik(th: Any) -> Any:
        log_int = th[2 : 2 + N]
        log_rate = log_extents + log_int
        return jnp.sum(counts * log_rate - jnp.exp(log_rate)) + const_pois

    def sample_prior(key: Any, n: int) -> Any:
        ks = jax.random.split(key, 3)
        amp = jnp.exp(-1.0 + 0.5 * jax.random.normal(ks[0], (n,), dtype=jnp.float64))
        ls = jnp.exp(-1.0 + 1.0 * jax.random.normal(ks[1], (n,), dtype=jnp.float64))
        z = jax.random.normal(ks[2], (n, N), dtype=jnp.float64)

        def _one(a_i: Any, l_i: Any, z_i: Any) -> Any:
            L = jnp.linalg.cholesky(_cov(a_i, l_i))
            return mean_log_int + L @ z_i

        log_int = jax.vmap(_one)(amp, ls, z)
        return jnp.concatenate([amp[:, None], ls[:, None], log_int], axis=1)

    return V09JaxTarget("v09_synthetic_lgcp", 102, specs, logprior, loglik, sample_prior)


def _build_jax_german_probit(data: dict[str, Any], specs: tuple[ConstrainedParamSpec, ...]) -> V09JaxTarget:
    jax, jnp, jsp = _ensure_jax_x64()
    X = jnp.asarray(data["X"], dtype=jnp.float64)
    y = jnp.asarray(data["y"], dtype=jnp.float64)
    P = int(data["P"])

    def logprior(th: Any) -> Any:
        return _lp_normal(th, 0.0, 1.0, jnp)

    def loglik(th: Any) -> Any:
        eta = X @ th
        return jnp.sum(y * jsp.log_ndtr(eta) + (1.0 - y) * jsp.log_ndtr(-eta))

    def sample_prior(key: Any, n: int) -> Any:
        return jax.random.normal(key, (n, P), dtype=jnp.float64)

    return V09JaxTarget("v09_german_credit_probit", 25, specs, logprior, loglik, sample_prior)


JAX_TARGET_BUILDERS: dict[str, Callable[[dict[str, Any], tuple[ConstrainedParamSpec, ...]], V09JaxTarget]] = {
    "v09_pymc_mmm": _build_jax_mmm,
    "v09_births_hsgp": _build_jax_births_hsgp,
    "v09_six_nations_rugby": _build_jax_rugby,
    "v09_coal_mining_disasters": _build_jax_coal,
    "v09_german_credit_sparse_logistic": _build_jax_german_sparse_logistic,
    "v09_efron_morris_baseball": _build_jax_baseball,
    "v09_ucb_admit_glmm": _build_jax_ucb_admit,
    "v09_semi_supervised_hmm": _build_jax_semi_supervised_hmm,
    "v09_brownian_motion_missing": _build_jax_brownian,
    "v09_lorenz_bridge": _build_jax_lorenz,
    "v09_synthetic_irt": _build_jax_irt,
    "v09_synthetic_lgcp": _build_jax_lgcp,
    "v09_german_credit_probit": _build_jax_german_probit,
}


# ---------------------------------------------------------------------------
# Native Idiomatic NumPyro Models + Constrained-Space Parity Evaluator
# ---------------------------------------------------------------------------


def _numpyro_log_joint_from_model(
    model_fn: Callable[[], None],
    unpack_fn: Callable[[Any], dict[str, Any]],
) -> ConstrainedLpGrad:
    jax, jnp, _ = _ensure_jax_x64()
    numpyro = import_optional("numpyro")
    handlers = numpyro.handlers

    def _lp(theta: Any) -> Any:
        subs = unpack_fn(theta)
        tr = handlers.trace(handlers.substitute(model_fn, data=subs)).get_trace()
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for site in tr.values():
            if site["type"] == "sample":
                total = total + jnp.sum(site["fn"].log_prob(site["value"]))
        return total

    vg = jax.jit(jax.value_and_grad(_lp))

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = vg(jnp.asarray(theta, dtype=jnp.float64))
        return float(lp), np.asarray(g, dtype=np.float64)

    return _eval


def build_numpyro_model_and_unpacker(case_id: str, data: dict[str, Any]) -> tuple[Callable[[], None], Callable[[Any], dict[str, Any]]]:
    """Return idiomatic `(numpyro_model_fn, constrained_theta_to_site_dict)` for `case_id`."""
    jax, jnp, jsp = _ensure_jax_x64()
    numpyro = import_optional("numpyro")
    dist = import_optional("numpyro.distributions")

    if case_id == "v09_pymc_mmm":
        T = int(data["T"])
        l_max = int(data["l_max"])
        y_s = jnp.asarray(data["y_s"], dtype=jnp.float64)
        x_sc = np.asarray(data["x_sc"], dtype=np.float64)
        C = jnp.asarray(data["C"], dtype=jnp.float64)
        F = jnp.asarray(data["F"], dtype=jnp.float64)
        prior_sigma = jnp.asarray(data["prior_sigma"], dtype=jnp.float64)
        X_lag = np.zeros((2, T, l_max), dtype=np.float64)
        for c in range(2):
            for lag in range(l_max):
                X_lag[c, lag:, lag] = x_sc[: T - lag, c]
        X_lag_j = jnp.asarray(X_lag, dtype=jnp.float64)
        lags = jnp.arange(l_max, dtype=jnp.float64)

        def model() -> None:
            intercept = numpyro.sample("intercept", dist.Normal(0.5, 0.2))
            alpha = numpyro.sample("adstock_alpha", dist.Beta(jnp.ones(2), jnp.full(2, 3.0)))
            lam = numpyro.sample("saturation_lam", dist.Gamma(jnp.full(2, 3.0), jnp.ones(2)))
            beta = numpyro.sample("saturation_beta", dist.HalfNormal(prior_sigma))
            gamma_c = numpyro.sample("gamma_control", dist.Normal(jnp.zeros(3), 0.05))
            gamma_f = numpyro.sample("gamma_fourier", dist.Laplace(jnp.zeros(4), 0.2))
            sigma = numpyro.sample("sigma", dist.HalfNormal(6.0))
            a0 = X_lag_j[0] @ (alpha[0] ** lags)
            a1 = X_lag_j[1] @ (alpha[1] ** lags)
            m0 = beta[0] * jnp.tanh(0.5 * lam[0] * a0)
            m1 = beta[1] * jnp.tanh(0.5 * lam[1] * a1)
            mu = intercept + m0 + m1 + C @ gamma_c + F @ gamma_f
            numpyro.sample("y", dist.Normal(mu, sigma), obs=y_s)

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "intercept": th[0],
                "adstock_alpha": th[1:3],
                "saturation_lam": th[3:5],
                "saturation_beta": th[5:7],
                "gamma_control": th[7:10],
                "gamma_fourier": th[10:14],
                "sigma": th[14],
            }

        return model, unpack

    if case_id == "v09_births_hsgp":
        y = jnp.asarray(data["y"], dtype=jnp.float64)
        dow = jnp.asarray(data["dow"], dtype=jnp.int64)
        omega_tr = jnp.asarray(data["omega_trend"], dtype=jnp.float64)
        phi_tr = jnp.asarray(data["phi_trend"], dtype=jnp.float64)
        phi_cos = jnp.asarray(data["phi_cos"], dtype=jnp.float64)
        phi_sin = jnp.asarray(data["phi_sin"], dtype=jnp.float64)
        ls_tr_mu = float(data["ls_trend_mu"])
        ls_yr_mu = float(data["ls_year_mu"])
        J = jnp.arange(int(data["m_periodic"]), dtype=jnp.float64)
        c_per = jnp.where(J > 0, 2.0, 1.0)

        def model() -> None:
            amp_tr = numpyro.sample("amplitude_trend", dist.HalfNormal(1.0))
            ls_tr = numpyro.sample("ls_trend", dist.LogNormal(ls_tr_mu, 1.0))
            b_tr = numpyro.sample("beta_trend", dist.Normal(jnp.zeros(20), 1.0))
            amp_yr = numpyro.sample("amplitude_year_periodic", dist.HalfNormal(1.0))
            ls_yr = numpyro.sample("ls_year_periodic", dist.LogNormal(ls_yr_mu, 1.0))
            b_cos = numpyro.sample("beta_year_cos", dist.Normal(jnp.zeros(20), 1.0))
            b_sin = numpyro.sample("beta_year_sin", dist.Normal(jnp.zeros(19), 1.0))
            b_dow_nm = numpyro.sample("b_dow_no_monday", dist.Normal(jnp.zeros(6), 1.0))
            sigma = numpyro.sample("sigma", dist.HalfNormal(0.5))

            s_tr = jnp.sqrt(amp_tr * SQRT_2PI * ls_tr * jnp.exp(-0.5 * (ls_tr * omega_tr) ** 2))
            f_tr = phi_tr @ (s_tr * b_tr)
            a = 1.0 / (4.0 * ls_yr * ls_yr)
            q2 = jnp.maximum(c_per * _jax_ive_int(J, a, jnp, jsp), FLOAT64_TINY)
            s_yr = amp_yr * jnp.sqrt(q2)
            f_yr = phi_cos @ (s_yr * b_cos) + phi_sin @ (s_yr[1:] * b_sin)
            b_dow = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), b_dow_nm])
            numpyro.sample("y", dist.Normal(f_tr + f_yr + b_dow[dow], sigma), obs=y)

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "amplitude_trend": th[0],
                "ls_trend": th[1],
                "beta_trend": th[2:22],
                "amplitude_year_periodic": th[22],
                "ls_year_periodic": th[23],
                "beta_year_cos": th[24:44],
                "beta_year_sin": th[44:63],
                "b_dow_no_monday": th[63:69],
                "sigma": th[69],
            }

        return model, unpack

    if case_id == "v09_six_nations_rugby":
        T = int(data["T"])
        home_idx = jnp.asarray(data["home_idx"], dtype=jnp.int64)
        away_idx = jnp.asarray(data["away_idx"], dtype=jnp.int64)
        home_score = jnp.asarray(data["home_score"], dtype=jnp.float64)
        away_score = jnp.asarray(data["away_score"], dtype=jnp.float64)

        def model() -> None:
            home = numpyro.sample("home", dist.Normal(0.0, 1.0))
            sd_att = numpyro.sample("sd_att", dist.HalfNormal(2.0))
            sd_def = numpyro.sample("sd_def", dist.HalfNormal(2.0))
            intercept = numpyro.sample("intercept", dist.Normal(3.0, 1.0))
            atts_star = numpyro.sample("atts_star", dist.Normal(jnp.zeros(T), sd_att))
            defs_star = numpyro.sample("defs_star", dist.Normal(jnp.zeros(T), sd_def))
            atts = atts_star - jnp.mean(atts_star)
            defs = defs_star - jnp.mean(defs_star)
            numpyro.sample("home_points", dist.Poisson(jnp.exp(intercept + home + atts[home_idx] + defs[away_idx])), obs=home_score)
            numpyro.sample("away_points", dist.Poisson(jnp.exp(intercept + atts[away_idx] + defs[home_idx])), obs=away_score)

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "home": th[0],
                "sd_att": th[1],
                "sd_def": th[2],
                "intercept": th[3],
                "atts_star": th[4 : 4 + T],
                "defs_star": th[4 + T : 4 + 2 * T],
            }

        return model, unpack

    if case_id == "v09_coal_mining_disasters":
        T = int(data["T"])
        n_early = jnp.asarray(data["n_early"], dtype=jnp.float64)
        n_late = jnp.asarray(data["n_late"], dtype=jnp.float64)
        sum_y_early = jnp.asarray(data["sum_y_early"], dtype=jnp.float64)
        sum_y_late = jnp.asarray(data["sum_y_late"], dtype=jnp.float64)
        obs_counts = jnp.asarray(data["obs_counts"], dtype=jnp.float64)
        const_pois = float(-np.sum(np.asarray(jsp.gammaln(obs_counts + 1.0))))
        log_prior_s = -math.log(float(T))

        def model() -> None:
            r_e = numpyro.sample("early_rate", dist.Exponential(1.0))
            r_l = numpyro.sample("late_rate", dist.Exponential(1.0))
            ll_s = log_prior_s + sum_y_early * jnp.log(r_e) - n_early * r_e + sum_y_late * jnp.log(r_l) - n_late * r_l + const_pois
            numpyro.factor("marginal_disasters", jsp.logsumexp(ll_s))

        def unpack(th: Any) -> dict[str, Any]:
            return {"early_rate": th[0], "late_rate": th[1]}

        return model, unpack

    if case_id == "v09_german_credit_sparse_logistic":
        X = jnp.asarray(data["X"], dtype=jnp.float64)
        y = jnp.asarray(data["y"], dtype=jnp.float64)
        P = int(data["P"])

        def model() -> None:
            g_scale = numpyro.sample("global_scale", dist.Gamma(0.5, 0.5))
            loc_scales = numpyro.sample("local_scales", dist.Gamma(jnp.full(P, 0.5), jnp.full(P, 0.5)))
            u_w = numpyro.sample("unscaled_weights", dist.Normal(jnp.zeros(P), 1.0))
            w = u_w * loc_scales * g_scale
            numpyro.sample("y", dist.Bernoulli(logits=X @ w), obs=y)

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "global_scale": th[0],
                "local_scales": th[1 : 1 + P],
                "unscaled_weights": th[1 + P : 1 + 2 * P],
            }

        return model, unpack

    if case_id == "v09_efron_morris_baseball":
        N = int(data["N"])
        at_bats = jnp.asarray(data["at_bats"], dtype=jnp.float64)
        hits = jnp.asarray(data["hits"], dtype=jnp.float64)

        def model() -> None:
            m = numpyro.sample("m", dist.Uniform(0.0, 1.0))
            kappa = numpyro.sample("kappa", dist.Pareto(1.0, 1.5))
            phi = numpyro.sample("phi", dist.Beta(jnp.full(N, m * kappa), jnp.full(N, (1.0 - m) * kappa)))
            numpyro.sample("hits", dist.Binomial(total_count=at_bats, probs=phi), obs=hits)

        def unpack(th: Any) -> dict[str, Any]:
            return {"m": th[0], "kappa": th[1], "phi": th[2 : 2 + N]}

        return model, unpack

    if case_id == "v09_ucb_admit_glmm":
        dept = jnp.asarray(data["dept"], dtype=jnp.int64)
        male = jnp.asarray(data["male"], dtype=jnp.float64)
        apps = jnp.asarray(data["applications"], dtype=jnp.float64)
        admit = jnp.asarray(data["admit"], dtype=jnp.float64)
        n_dept = int(data["n_dept"])

        def model() -> None:
            v_mu0 = numpyro.sample("v_mu0", dist.Normal(0.0, 4.0))
            v_mu1 = numpyro.sample("v_mu1", dist.Normal(0.0, 1.0))
            sigma = numpyro.sample("sigma", dist.HalfNormal(jnp.ones(2)))
            L_Rho = numpyro.sample("L_Rho", dist.LKJCholesky(2, concentration=2.0))
            z = numpyro.sample("z", dist.Normal(jnp.zeros((n_dept, 2)), 1.0))
            scale_tril = jnp.diag(sigma) @ L_Rho
            v = (scale_tril @ z.T).T
            logits = v_mu0 + v[dept, 0] + (v_mu1 + v[dept, 1]) * male
            numpyro.sample("admit", dist.Binomial(total_count=apps, logits=logits), obs=admit)

        def unpack(th: Any) -> dict[str, Any]:
            rho = th[4]
            L_Rho = jnp.array([[1.0, 0.0], [rho, jnp.sqrt(1.0 - rho * rho)]], dtype=jnp.float64)
            return {
                "v_mu0": th[0],
                "v_mu1": th[1],
                "sigma": th[2:4],
                "L_Rho": L_Rho,
                "z": th[5:17].reshape(n_dept, 2),
            }

        return model, unpack

    if case_id == "v09_semi_supervised_hmm":
        K = int(data["K"])
        V = int(data["V"])
        sup_cats = jnp.asarray(data["sup_cats"], dtype=jnp.int64)
        sup_words = jnp.asarray(data["sup_words"], dtype=jnp.int64)
        unsup_words = jnp.asarray(data["unsup_words"], dtype=jnp.int64)
        trans_alpha = jnp.asarray(data["trans_alpha"], dtype=jnp.float64)
        emit_alpha = jnp.asarray(data["emit_alpha"], dtype=jnp.float64)
        log_pi0 = -math.log(float(K))

        def model() -> None:
            T_mat = numpyro.sample("transition_prob", dist.Dirichlet(jnp.broadcast_to(trans_alpha, (K, K))))
            E_mat = numpyro.sample("emission_prob", dist.Dirichlet(jnp.broadcast_to(emit_alpha, (K, V))))
            numpyro.sample("sup_trans", dist.Categorical(probs=T_mat[sup_cats[:-1]]), obs=sup_cats[1:])
            numpyro.sample("sup_emit", dist.Categorical(probs=E_mat[sup_cats]), obs=sup_words)
            logT = jnp.log(T_mat)
            logE = jnp.log(E_mat)
            init_alpha = log_pi0 + logE[:, unsup_words[0]]

            def _step(prev_alpha: Any, w_t: Any) -> tuple[Any, None]:
                return logE[:, w_t] + jsp.logsumexp(prev_alpha[:, None] + logT, axis=0), None

            final_alpha, _ = jax.lax.scan(_step, init_alpha, unsup_words[1:])
            numpyro.factor("unsup_forward", jsp.logsumexp(final_alpha))

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "transition_prob": th[: K * K].reshape(K, K),
                "emission_prob": th[K * K : K * K + K * V].reshape(K, V),
            }

        return model, unpack

    if case_id == "v09_brownian_motion_missing":
        T = int(data["T"])
        obs_idx = jnp.asarray(data["obs_indices"], dtype=jnp.int64)
        obs_val = jnp.asarray(data["obs_values"], dtype=jnp.float64)

        def model() -> None:
            s_in = numpyro.sample("innovation_noise_scale", dist.LogNormal(0.0, 2.0))
            s_obs = numpyro.sample("observation_noise_scale", dist.LogNormal(0.0, 2.0))
            locs = numpyro.sample("locs", dist.Normal(jnp.zeros(T), s_in))
            # Correct shifted AR(1) prior: adjust locs[1:] from N(0, s_in) to N(locs[:-1], s_in)
            numpyro.factor(
                "random_walk_shift",
                jnp.sum(dist.Normal(locs[:-1], s_in).log_prob(locs[1:]) - dist.Normal(0.0, s_in).log_prob(locs[1:])),
            )
            numpyro.sample("obs", dist.Normal(locs[obs_idx], s_obs), obs=obs_val)

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "innovation_noise_scale": th[0],
                "observation_noise_scale": th[1],
                "locs": th[2 : 2 + T],
            }

        return model, unpack

    if case_id == "v09_lorenz_bridge":
        T = int(data["T"])
        h = float(data["step_size"])
        sqrt_h = math.sqrt(h)
        obs_idx = jnp.asarray(data["obs_indices"], dtype=jnp.int64)
        obs_y = jnp.asarray(data["obs_y"], dtype=jnp.float64)

        def model() -> None:
            s_in = numpyro.sample("innovation_scale", dist.LogNormal(-1.0, 1.0))
            s_obs = numpyro.sample("observation_scale", dist.LogNormal(-1.0, 1.0))
            lat0 = numpyro.sample("latents_0", dist.Normal(jnp.zeros(3), 1.0))
            lat_rest = numpyro.sample("latents_rest", dist.Normal(jnp.zeros((T - 1, 3)), 1.0))
            lat = jnp.concatenate([lat0[None, :], lat_rest], axis=0)
            prev = lat[:-1]
            x, y_v, z_v = prev[:, 0], prev[:, 1], prev[:, 2]
            drift = jnp.stack([10.0 * (y_v - x), x * (28.0 - z_v) - y_v, x * y_v - (8.0 / 3.0) * z_v], axis=1)
            mean_next = prev + h * drift
            numpyro.factor(
                "lorenz_transitions",
                jnp.sum(dist.Normal(mean_next, sqrt_h * s_in).log_prob(lat_rest) - dist.Normal(0.0, 1.0).log_prob(lat_rest)),
            )
            numpyro.sample("obs", dist.Normal(lat[obs_idx, 0], s_obs), obs=obs_y)

        def unpack(th: Any) -> dict[str, Any]:
            lat = th[2 : 2 + 3 * T].reshape(T, 3)
            return {
                "innovation_scale": th[0],
                "observation_scale": th[1],
                "latents_0": lat[0],
                "latents_rest": lat[1:],
            }

        return model, unpack

    if case_id == "v09_synthetic_irt":
        n_s = int(data["num_students"])
        n_q = int(data["num_questions"])
        s_ids = jnp.asarray(data["student_ids"], dtype=jnp.int64)
        q_ids = jnp.asarray(data["question_ids"], dtype=jnp.int64)
        correct = jnp.asarray(data["correct"], dtype=jnp.float64)

        def model() -> None:
            mean_ab = numpyro.sample("mean_student_ability", dist.Normal(0.75, 1.0))
            stud_ab = numpyro.sample("centered_student_ability", dist.Normal(jnp.zeros(n_s), 1.0))
            q_diff = numpyro.sample("question_difficulty", dist.Normal(jnp.zeros(n_q), 1.0))
            logits = stud_ab[s_ids] - q_diff[q_ids] + mean_ab
            numpyro.sample("correct", dist.Bernoulli(logits=logits), obs=correct)

        def unpack(th: Any) -> dict[str, Any]:
            return {
                "mean_student_ability": th[0],
                "centered_student_ability": th[1 : 1 + n_s],
                "question_difficulty": th[1 + n_s : 1 + n_s + n_q],
            }

        return model, unpack

    if case_id == "v09_synthetic_lgcp":
        N = int(data["N"])
        dist_mat = jnp.asarray(data["dist_mat"], dtype=jnp.float64)
        log_extents = jnp.asarray(data["log_extents"], dtype=jnp.float64)
        counts = jnp.asarray(data["counts"], dtype=jnp.float64)
        mean_log_int = float(data["mean_log_intensity"])
        eye_N = jnp.eye(N, dtype=jnp.float64)

        def model() -> None:
            amp = numpyro.sample("amplitude", dist.LogNormal(-1.0, 0.5))
            ls = numpyro.sample("length_scale", dist.LogNormal(-1.0, 1.0))
            a = amp + 0.001
            ell = ls + 0.001
            u = SQRT_3 * dist_mat / ell
            K = (a * a) * (1.0 + u) * jnp.exp(-u) + 1e-6 * eye_N
            L = jnp.linalg.cholesky(K)
            log_int = numpyro.sample("log_intensity", dist.MultivariateNormal(jnp.full(N, mean_log_int), scale_tril=L))
            numpyro.sample("counts", dist.Poisson(jnp.exp(log_extents + log_int)), obs=counts)

        def unpack(th: Any) -> dict[str, Any]:
            return {"amplitude": th[0], "length_scale": th[1], "log_intensity": th[2 : 2 + N]}

        return model, unpack

    if case_id == "v09_german_credit_probit":
        X = jnp.asarray(data["X"], dtype=jnp.float64)
        y = jnp.asarray(data["y"], dtype=jnp.float64)
        P = int(data["P"])

        def model() -> None:
            w = numpyro.sample("weights", dist.Normal(jnp.zeros(P), 1.0))
            eta = X @ w
            numpyro.factor("probit_obs", jnp.sum(y * jsp.log_ndtr(eta) + (1.0 - y) * jsp.log_ndtr(-eta)))

        def unpack(th: Any) -> dict[str, Any]:
            return {"weights": th}

        return model, unpack

    raise KeyError(f"unknown v09_pymc_jax model {case_id!r}")


def make_numpyro_constrained_lp_grad(case_id: str, data: dict[str, Any]) -> ConstrainedLpGrad:
    model_fn, unpack_fn = build_numpyro_model_and_unpacker(case_id, data)
    return _numpyro_log_joint_from_model(model_fn, unpack_fn)
