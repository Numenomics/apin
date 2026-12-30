"""Native idiomatic PyMC (>= 6.5.0) models and constrained-space parity evaluators for `v09_pymc_jax`.

Imports `pymc` and `pytensor` lazily so pure NumPy/SciPy CI runs require zero optional packages.
Every model builds an idiomatic `pm.Model()` (using `pm.gp.HSGP`, `pm.gp.HSGPPeriodic`,
`pm.LKJCholeskyCov`, `pm.Dirichlet`, `pm.Pareto`, `pm.MvNormal`, `pm.math.invprobit`, etc.)
and exposes an exact constrained-space `(logp, grad)` evaluator via PyMC's `compile_logp` /
`compile_dlogp` with `jacobian=False`.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .baselines._jax_lane import import_optional
from .native_ppl_parity import ConstrainedLpGrad

SQRT_3 = math.sqrt(3.0)


def build_pymc_model(
    case_id: str,
    data: dict[str, Any],
    *,
    constrained: bool = False,
) -> tuple[Any, Callable[[np.ndarray], dict[str, Any]]]:
    """Build an idiomatic PyMC `pm.Model()` and constrained-vector-to-point-dict mapper.

    When `constrained=True`, every free RV uses `default_transform=None` so `model.compile_logp(jacobian=False)`
    and `model.compile_dlogp(jacobian=False)` evaluate directly in constrained parameter space.
    """
    pm = import_optional("pymc")
    pt = import_optional("pytensor.tensor")
    pytensor = import_optional("pytensor")
    kw: dict[str, Any] = {"default_transform": None} if constrained else {}

    if case_id == "v09_pymc_mmm":
        T = int(data["T"])
        l_max = int(data["l_max"])
        y_s = np.asarray(data["y_s"], dtype=np.float64)
        x_sc = np.asarray(data["x_sc"], dtype=np.float64)
        C = np.asarray(data["C"], dtype=np.float64)
        F = np.asarray(data["F"], dtype=np.float64)
        prior_sigma = np.asarray(data["prior_sigma"], dtype=np.float64)
        X_lag = np.zeros((2, T, l_max), dtype=np.float64)
        for c in range(2):
            for lag in range(l_max):
                X_lag[c, lag:, lag] = x_sc[: T - lag, c]
        lags = np.arange(l_max, dtype=np.float64)

        with pm.Model(
            coords={
                "T": range(T),
                "C_ch": range(2),
                "K_ctrl": range(int(C.shape[1])),
                "K_four": range(int(F.shape[1])),
                "L": range(l_max),
            }
        ) as model:
            X_lag_0_d = pm.Data("X_lag_0", X_lag[0], dims=("T", "L"))
            X_lag_1_d = pm.Data("X_lag_1", X_lag[1], dims=("T", "L"))
            C_d = pm.Data("C", C, dims=("T", "K_ctrl"))
            F_d = pm.Data("F", F, dims=("T", "K_four"))
            lags_d = pm.Data("lags", lags, dims="L")
            prior_sigma_d = pm.Data("prior_sigma", prior_sigma, dims="C_ch")
            intercept = pm.Normal("intercept", mu=0.5, sigma=0.2, **kw)
            alpha = pm.Beta("adstock_alpha", alpha=1.0, beta=3.0, dims="C_ch", **kw)
            lam = pm.Gamma("saturation_lam", alpha=3.0, beta=1.0, dims="C_ch", **kw)
            beta = pm.HalfNormal("saturation_beta", sigma=prior_sigma_d, dims="C_ch", **kw)
            gamma_c = pm.Normal("gamma_control", mu=0.0, sigma=0.05, dims="K_ctrl", **kw)
            gamma_f = pm.Laplace("gamma_fourier", mu=0.0, b=0.2, dims="K_four", **kw)
            sigma = pm.HalfNormal("sigma", sigma=6.0, **kw)

            a0 = pt.dot(X_lag_0_d, alpha[0] ** lags_d)
            a1 = pt.dot(X_lag_1_d, alpha[1] ** lags_d)
            m0 = beta[0] * pt.tanh(0.5 * lam[0] * a0)
            m1 = beta[1] * pt.tanh(0.5 * lam[1] * a1)
            mu = intercept + m0 + m1 + pt.dot(C_d, gamma_c) + pt.dot(F_d, gamma_f)
            pm.Normal("y", mu=mu, sigma=sigma, observed=y_s, dims="T")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "intercept": float(th[0]),
                "adstock_alpha": th[1:3],
                "saturation_lam": th[3:5],
                "saturation_beta": th[5:7],
                "gamma_control": th[7:10],
                "gamma_fourier": th[10:14],
                "sigma": float(th[14]),
            }

        return model, to_point

    if case_id == "v09_births_hsgp":
        x_col = np.asarray(data["x"], dtype=np.float64)[:, None]
        y = np.asarray(data["y"], dtype=np.float64)
        dow = np.asarray(data["dow"], dtype=np.int64)
        ls_tr_mu = float(data["ls_trend_mu"])
        ls_yr_mu = float(data["ls_year_mu"])
        m_tr = int(data["m_trend"])
        c_tr = float(data["c_trend"])
        m_per = int(data["m_periodic"])
        period = float(data["period"])

        with pm.Model(
            coords={
                "N": range(len(y)),
                "M_tr": range(m_tr),
                "M_per": range(m_per),
                "M_sin": range(m_per - 1),
                "Dow": range(6),
            }
        ) as model:
            amp_tr = pm.HalfNormal("amplitude_trend", sigma=1.0, **kw)
            ls_tr = pm.LogNormal("ls_trend", mu=ls_tr_mu, sigma=1.0, **kw)
            cov_tr = amp_tr * pm.gp.cov.ExpQuad(1, ls=ls_tr)
            gp_tr = pm.gp.HSGP(m=[m_tr], c=c_tr, cov_func=cov_tr)
            phi_tr, sqrt_psd_tr = gp_tr.prior_linearized(X=x_col)
            b_tr = pm.Normal("beta_trend", mu=0.0, sigma=1.0, dims="M_tr", **kw)
            f_tr = pt.dot(phi_tr, sqrt_psd_tr * b_tr)

            amp_yr = pm.HalfNormal("amplitude_year_periodic", sigma=1.0, **kw)
            ls_yr = pm.LogNormal("ls_year_periodic", mu=ls_yr_mu, sigma=1.0, **kw)
            cov_yr = pm.gp.cov.Periodic(1, period=period, ls=ls_yr)
            gp_yr = pm.gp.HSGPPeriodic(m=m_per, scale=amp_yr, cov_func=cov_yr)
            (phi_cos, phi_sin), psd_yr = gp_yr.prior_linearized(X=x_col)
            b_cos = pm.Normal("beta_year_cos", mu=0.0, sigma=1.0, dims="M_per", **kw)
            b_sin = pm.Normal("beta_year_sin", mu=0.0, sigma=1.0, dims="M_sin", **kw)
            f_yr = pt.dot(phi_cos, psd_yr * b_cos) + pt.dot(phi_sin[:, 1:], psd_yr[1:] * b_sin)

            b_dow_nm = pm.Normal("b_dow_no_monday", mu=0.0, sigma=1.0, dims="Dow", **kw)
            b_dow = pt.concatenate([pt.zeros(1), b_dow_nm])
            sigma = pm.HalfNormal("sigma", sigma=0.5, **kw)
            pm.Normal("y", mu=f_tr + f_yr + b_dow[dow], sigma=sigma, observed=y, dims="N")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "amplitude_trend": float(th[0]),
                "ls_trend": float(th[1]),
                "beta_trend": th[2:22],
                "amplitude_year_periodic": float(th[22]),
                "ls_year_periodic": float(th[23]),
                "beta_year_cos": th[24:44],
                "beta_year_sin": th[44:63],
                "b_dow_no_monday": th[63:69],
                "sigma": float(th[69]),
            }

        return model, to_point

    if case_id == "v09_six_nations_rugby":
        T = int(data["T"])
        home_idx = np.asarray(data["home_idx"], dtype=np.int64)
        away_idx = np.asarray(data["away_idx"], dtype=np.int64)
        home_score = np.asarray(data["home_score"], dtype=np.int64)
        away_score = np.asarray(data["away_score"], dtype=np.int64)

        with pm.Model(coords={"T": range(T), "N": range(len(home_score))}) as model:
            home_idx_d = pm.Data("home_idx", home_idx, dims="N")
            away_idx_d = pm.Data("away_idx", away_idx, dims="N")
            home = pm.Normal("home", mu=0.0, sigma=1.0, **kw)
            sd_att = pm.HalfNormal("sd_att", sigma=2.0, **kw)
            sd_def = pm.HalfNormal("sd_def", sigma=2.0, **kw)
            intercept = pm.Normal("intercept", mu=3.0, sigma=1.0, **kw)
            atts_star = pm.Normal("atts_star", mu=0.0, sigma=sd_att, dims="T", **kw)
            defs_star = pm.Normal("defs_star", mu=0.0, sigma=sd_def, dims="T", **kw)
            atts = atts_star - pt.mean(atts_star)
            defs = defs_star - pt.mean(defs_star)
            pm.Poisson("home_points", mu=pt.exp(intercept + home + atts[home_idx_d] + defs[away_idx_d]), observed=home_score, dims="N")
            pm.Poisson("away_points", mu=pt.exp(intercept + atts[away_idx_d] + defs[home_idx_d]), observed=away_score, dims="N")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "home": float(th[0]),
                "sd_att": float(th[1]),
                "sd_def": float(th[2]),
                "intercept": float(th[3]),
                "atts_star": th[4 : 4 + T],
                "defs_star": th[4 + T : 4 + 2 * T],
            }

        return model, to_point

    if case_id == "v09_coal_mining_disasters":
        T = int(data["T"])
        n_early = np.asarray(data["n_early"], dtype=np.float64)
        n_late = np.asarray(data["n_late"], dtype=np.float64)
        sum_y_early = np.asarray(data["sum_y_early"], dtype=np.float64)
        sum_y_late = np.asarray(data["sum_y_late"], dtype=np.float64)
        obs_counts = np.asarray(data["obs_counts"], dtype=np.float64)
        from scipy.special import gammaln

        const_pois = float(-np.sum(gammaln(obs_counts + 1.0)))
        log_prior_s = -math.log(float(T))

        with pm.Model() as model:
            r_e = pm.Exponential("early_rate", lam=1.0, **kw)
            r_l = pm.Exponential("late_rate", lam=1.0, **kw)
            ll_s = log_prior_s + sum_y_early * pt.log(r_e) - n_early * r_e + sum_y_late * pt.log(r_l) - n_late * r_l + const_pois
            pm.Potential("marginal_disasters", pm.math.logsumexp(ll_s))

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {"early_rate": float(th[0]), "late_rate": float(th[1])}

        return model, to_point

    if case_id == "v09_german_credit_sparse_logistic":
        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.int64)
        P = int(data["P"])

        with pm.Model(coords={"N": range(len(y)), "P": range(P)}) as model:
            X_d = pm.Data("X", X, dims=("N", "P"))
            g_scale = pm.Gamma("global_scale", alpha=0.5, beta=0.5, **kw)
            loc_scales = pm.Gamma("local_scales", alpha=0.5, beta=0.5, dims="P", **kw)
            u_w = pm.Normal("unscaled_weights", mu=0.0, sigma=1.0, dims="P", **kw)
            w = u_w * loc_scales * g_scale
            pm.Bernoulli("y", logit_p=pt.dot(X_d, w), observed=y, dims="N")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "global_scale": float(th[0]),
                "local_scales": th[1 : 1 + P],
                "unscaled_weights": th[1 + P : 1 + 2 * P],
            }

        return model, to_point

    if case_id == "v09_efron_morris_baseball":
        N = int(data["N"])
        at_bats = np.asarray(data["at_bats"], dtype=np.int64)
        hits = np.asarray(data["hits"], dtype=np.int64)

        with pm.Model(coords={"N": range(N)}) as model:
            at_bats_d = pm.Data("at_bats", at_bats, dims="N")
            m = pm.Uniform("m", lower=0.0, upper=1.0, **kw)
            kappa = pm.Pareto("kappa", alpha=1.5, m=1.0, **kw)
            phi = pm.Beta("phi", alpha=m * kappa, beta=(1.0 - m) * kappa, dims="N", **kw)
            pm.Binomial("hits", n=at_bats_d, p=phi, observed=hits, dims="N")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {"m": float(th[0]), "kappa": float(th[1]), "phi": th[2 : 2 + N]}

        return model, to_point

    if case_id == "v09_ucb_admit_glmm":
        dept = np.asarray(data["dept"], dtype=np.int64)
        male = np.asarray(data["male"], dtype=np.float64)
        apps = np.asarray(data["applications"], dtype=np.int64)
        admit = np.asarray(data["admit"], dtype=np.int64)
        n_dept = int(data["n_dept"])

        with pm.Model() as model:
            v_mu0 = pm.Normal("v_mu0", mu=0.0, sigma=4.0, **kw)
            v_mu1 = pm.Normal("v_mu1", mu=0.0, sigma=1.0, **kw)
            chol, _, _ = pm.LKJCholeskyCov(
                "chol",
                n=2,
                eta=2.0,
                sd_dist=pm.HalfNormal.dist(1.0),
                compute_corr=True,
                **kw,
            )
            z = pm.Normal("z", mu=0.0, sigma=1.0, shape=(n_dept, 2), **kw)
            v = pt.dot(chol, z.T).T
            logits = v_mu0 + v[dept, 0] + (v_mu1 + v[dept, 1]) * male
            pm.Binomial("admit", n=apps, logit_p=logits, observed=admit)

        def to_point(th: np.ndarray) -> dict[str, Any]:
            s0, s1, rho = float(th[2]), float(th[3]), float(th[4])
            packed = np.array([s0, s1 * rho, s1 * math.sqrt(1.0 - rho * rho)], dtype=np.float64)
            return {
                "v_mu0": float(th[0]),
                "v_mu1": float(th[1]),
                "chol": packed,
                "z": th[5:17].reshape(n_dept, 2),
            }

        return model, to_point

    if case_id == "v09_semi_supervised_hmm":
        K = int(data["K"])
        V = int(data["V"])
        sup_cats = np.asarray(data["sup_cats"], dtype=np.int64)
        sup_words = np.asarray(data["sup_words"], dtype=np.int64)
        unsup_words = np.asarray(data["unsup_words"], dtype=np.int64)
        trans_alpha = np.asarray(data["trans_alpha"], dtype=np.float64)
        emit_alpha = np.asarray(data["emit_alpha"], dtype=np.float64)
        log_pi0 = -math.log(float(K))

        with pm.Model() as model:
            T_mat = pm.Dirichlet("transition_prob", a=np.broadcast_to(trans_alpha, (K, K)), **kw)
            E_mat = pm.Dirichlet("emission_prob", a=np.broadcast_to(emit_alpha, (K, V)), **kw)
            pm.Categorical("sup_trans", p=T_mat[sup_cats[:-1]], observed=sup_cats[1:])
            pm.Categorical("sup_emit", p=E_mat[sup_cats], observed=sup_words)

            logT = pt.log(T_mat)
            logE = pt.log(E_mat)
            init_alpha = log_pi0 + logE[:, unsup_words[0]]
            unsup_tail = pt.as_tensor_variable(unsup_words[1:])

            def _step(w_t: Any, prev_alpha: Any, lT: Any, lE: Any) -> Any:
                return lE[:, w_t] + pm.math.logsumexp(prev_alpha[:, None] + lT, axis=0)

            try:
                alphas = pytensor.scan(
                    fn=_step,
                    sequences=[unsup_tail],
                    outputs_info=[init_alpha],
                    non_sequences=[logT, logE],
                    return_updates=False,
                )
            except TypeError:
                alphas, _ = pytensor.scan(
                    fn=_step,
                    sequences=[unsup_tail],
                    outputs_info=[init_alpha],
                    non_sequences=[logT, logE],
                )
            pm.Potential("unsup_forward", pm.math.logsumexp(alphas[-1]))

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "transition_prob": th[: K * K].reshape(K, K),
                "emission_prob": th[K * K : K * K + K * V].reshape(K, V),
            }

        return model, to_point

    if case_id == "v09_brownian_motion_missing":
        T = int(data["T"])
        obs_idx = np.asarray(data["obs_indices"], dtype=np.int64)
        obs_val = np.asarray(data["obs_values"], dtype=np.float64)

        with pm.Model() as model:
            s_in = pm.LogNormal("innovation_noise_scale", mu=0.0, sigma=2.0, **kw)
            s_obs = pm.LogNormal("observation_noise_scale", mu=0.0, sigma=2.0, **kw)
            locs = pm.Normal("locs", mu=0.0, sigma=s_in, shape=T, **kw)
            pm.Potential(
                "random_walk_shift",
                pt.sum(
                    pm.logp(pm.Normal.dist(mu=locs[:-1], sigma=s_in), locs[1:])
                    - pm.logp(pm.Normal.dist(mu=0.0, sigma=s_in), locs[1:])
                ),
            )
            pm.Normal("obs", mu=locs[obs_idx], sigma=s_obs, observed=obs_val)

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "innovation_noise_scale": float(th[0]),
                "observation_noise_scale": float(th[1]),
                "locs": th[2 : 2 + T],
            }

        return model, to_point

    if case_id == "v09_lorenz_bridge":
        T = int(data["T"])
        h = float(data["step_size"])
        sqrt_h = math.sqrt(h)
        obs_idx = np.asarray(data["obs_indices"], dtype=np.int64)
        obs_y = np.asarray(data["obs_y"], dtype=np.float64)

        with pm.Model() as model:
            s_in = pm.LogNormal("innovation_scale", mu=-1.0, sigma=1.0, **kw)
            s_obs = pm.LogNormal("observation_scale", mu=-1.0, sigma=1.0, **kw)
            lat = pm.Normal("latents", mu=0.0, sigma=1.0, shape=(T, 3), **kw)
            prev = lat[:-1]
            x, y_v, z_v = prev[:, 0], prev[:, 1], prev[:, 2]
            drift = pt.stack([10.0 * (y_v - x), x * (28.0 - z_v) - y_v, x * y_v - (8.0 / 3.0) * z_v], axis=1)
            mean_next = prev + h * drift
            pm.Potential(
                "lorenz_transitions",
                pt.sum(
                    pm.logp(pm.Normal.dist(mu=mean_next, sigma=sqrt_h * s_in), lat[1:])
                    - pm.logp(pm.Normal.dist(mu=0.0, sigma=1.0), lat[1:])
                ),
            )
            pm.Normal("obs", mu=lat[obs_idx, 0], sigma=s_obs, observed=obs_y)

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "innovation_scale": float(th[0]),
                "observation_scale": float(th[1]),
                "latents": th[2 : 2 + 3 * T].reshape(T, 3),
            }

        return model, to_point

    if case_id == "v09_synthetic_irt":
        n_s = int(data["num_students"])
        n_q = int(data["num_questions"])
        s_ids = np.asarray(data["student_ids"], dtype=np.int64)
        q_ids = np.asarray(data["question_ids"], dtype=np.int64)
        correct = np.asarray(data["correct"], dtype=np.int64)

        with pm.Model(coords={"S": range(n_s), "Q": range(n_q), "N": range(len(correct))}) as model:
            s_ids_d = pm.Data("student_ids", s_ids, dims="N")
            q_ids_d = pm.Data("question_ids", q_ids, dims="N")
            mean_ab = pm.Normal("mean_student_ability", mu=0.75, sigma=1.0, **kw)
            stud_ab = pm.Normal("centered_student_ability", mu=0.0, sigma=1.0, dims="S", **kw)
            q_diff = pm.Normal("question_difficulty", mu=0.0, sigma=1.0, dims="Q", **kw)
            logits = stud_ab[s_ids_d] - q_diff[q_ids_d] + mean_ab
            pm.Bernoulli("correct", logit_p=logits, observed=correct, dims="N")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "mean_student_ability": float(th[0]),
                "centered_student_ability": th[1 : 1 + n_s],
                "question_difficulty": th[1 + n_s : 1 + n_s + n_q],
            }

        return model, to_point

    if case_id == "v09_synthetic_lgcp":
        N = int(data["N"])
        dist_mat = np.asarray(data["dist_mat"], dtype=np.float64)
        log_extents = np.asarray(data["log_extents"], dtype=np.float64)
        counts = np.asarray(data["counts"], dtype=np.int64)
        mean_log_int = float(data["mean_log_intensity"])
        eye_N = np.eye(N, dtype=np.float64)

        with pm.Model(coords={"N": range(N)}) as model:
            dist_mat_d = pm.Data("dist_mat", dist_mat, dims=("N", "N"))
            log_extents_d = pm.Data("log_extents", log_extents, dims="N")
            eye_N_d = pm.Data("eye_N", eye_N, dims=("N", "N"))
            amp = pm.LogNormal("amplitude", mu=-1.0, sigma=0.5, **kw)
            ls = pm.LogNormal("length_scale", mu=-1.0, sigma=1.0, **kw)
            a = amp + 0.001
            ell = ls + 0.001
            u = SQRT_3 * dist_mat_d / ell
            K = (a * a) * (1.0 + u) * pt.exp(-u) + 1e-6 * eye_N_d
            L = pt.linalg.cholesky(K)
            log_int = pm.MvNormal("log_intensity", mu=np.full(N, mean_log_int), chol=L, dims="N", **kw)
            pm.Poisson("counts", mu=pt.exp(log_extents_d + log_int), observed=counts, dims="N")

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {
                "amplitude": float(th[0]),
                "length_scale": float(th[1]),
                "log_intensity": th[2 : 2 + N],
            }

        return model, to_point

    if case_id == "v09_german_credit_probit":
        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64)
        P = int(data["P"])

        with pm.Model() as model:
            w = pm.Normal("weights", mu=0.0, sigma=1.0, shape=P, **kw)
            eta = pt.dot(X, w)
            # Numerically stable log_ndtr via erfcx/log_erfc: log(Phi(z)) = log(0.5 * erfc(-z / sqrt(2)))
            # Use PyMC's Normal logcdf directly for full tail stability.
            std_norm = pm.Normal.dist(mu=0.0, sigma=1.0)
            pm.Potential("probit_obs", pt.sum(y * pm.logcdf(std_norm, eta) + (1.0 - y) * pm.logcdf(std_norm, -eta)))

        def to_point(th: np.ndarray) -> dict[str, Any]:
            return {"weights": th}

        return model, to_point

    raise KeyError(f"unknown v09_pymc_jax model {case_id!r}")


def make_pymc_constrained_lp_grad(case_id: str, data: dict[str, Any]) -> ConstrainedLpGrad:
    """Compile exact constrained-space `(logp, grad)` from the idiomatic PyMC model."""
    model, to_point = build_pymc_model(case_id, data, constrained=True)
    lp_fn = model.compile_logp(jacobian=False)
    dlp_fn = model.compile_dlogp(jacobian=False)

    if case_id == "v09_ucb_admit_glmm":
        # Pull back PyMC's idiomatic packed LKJCholeskyCov (c00, c10, c11) to (sigma0, sigma1, rho):
        #   c = (s0, s1*rho, s1*L11), |det d(c)/d(s0, s1, rho)| = s1 / L11
        #   log p(s0, s1, rho) = log p_chol(c) + log(s1) - log(L11)
        def _eval_ucb(theta: np.ndarray) -> tuple[float, np.ndarray]:
            th = np.asarray(theta, dtype=np.float64).reshape(-1)
            pt_dict = to_point(th)
            s1 = float(th[3])
            rho = float(th[4])
            L11 = math.sqrt(1.0 - rho * rho)
            lp_raw = float(lp_fn(pt_dict))
            g_raw = np.asarray(dlp_fn(pt_dict), dtype=np.float64).reshape(-1)
            # PyMC free_RVs order: v_mu0 (1), v_mu1 (1), chol (3), z (12) -> total 17
            gc0, gc1, gc2 = float(g_raw[2]), float(g_raw[3]), float(g_raw[4])
            lp = lp_raw + math.log(s1) - math.log(L11)
            g = np.empty(17, dtype=np.float64)
            g[0] = g_raw[0]
            g[1] = g_raw[1]
            g[2] = gc0
            g[3] = gc1 * rho + gc2 * L11 + (1.0 / s1)
            g[4] = gc1 * s1 - gc2 * (s1 * rho / L11) + (rho / (1.0 - rho * rho))
            g[5:17] = g_raw[5:17]
            return lp, g

        return _eval_ucb

    def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        pt_dict = to_point(th)
        lp = float(lp_fn(pt_dict))
        g = np.asarray(dlp_fn(pt_dict), dtype=np.float64).reshape(-1)
        return lp, g

    return _eval
