"""Dense-whitened ensemble MALA, multi-leapfrog HMC, Student-t jumps, and slice sweeps."""

from __future__ import annotations

import time
from math import lgamma, pi

import numpy as np


def _chol_psd(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    d = sym.shape[0]
    try:
        w, v = np.linalg.eigh(sym)
    except np.linalg.LinAlgError:
        return np.eye(d)
    pos = w[w > 0]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    lo = med * 1e-8 if med > 0 else 1e-8
    w_clipped = np.clip(w, lo, max(lo, med * 1e6))
    reg = (v * w_clipped) @ v.T
    try:
        return np.linalg.cholesky(reg + 1e-10 * np.eye(d) * med)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(reg + 1e-6 * np.eye(d))


class _OracleWrap:
    def __init__(self, oracle, max_evals: int) -> None:
        self.oracle = oracle
        self.evals = 0
        self.max_evals = int(0.92 * max_evals)

    def grad_batch(self, x: np.ndarray):
        n = x.shape[0]
        if self.evals + n > self.max_evals:
            return None, None
        self.evals += n
        try:
            lp, g = self.oracle.log_density_gradient_batch(np.ascontiguousarray(x, dtype=np.float64))
        except Exception:
            return None, None
        lp = np.asarray(lp, dtype=np.float64)
        g = np.asarray(g, dtype=np.float64)
        bad = ~np.isfinite(lp) | ~np.all(np.isfinite(g), axis=1)
        if np.any(bad):
            lp = np.where(bad, -1e300, lp)
            g = np.where(bad[:, None], 0.0, g)
        return lp, g

    def lp_batch(self, x: np.ndarray):
        n = x.shape[0]
        if self.evals + n > self.max_evals:
            return None
        self.evals += n
        try:
            lp = np.asarray(
                self.oracle.log_density_batch(np.ascontiguousarray(x, dtype=np.float64)),
                dtype=np.float64,
            )
        except Exception:
            return None
        return np.where(np.isfinite(lp), lp, -1e300)


class _StudentTMixture:
    def __init__(self, mus: np.ndarray, chols: list[np.ndarray], weights: list[float], nu: float = 5.0) -> None:
        self.mus = mus
        self.chols = chols
        w = np.asarray(weights, dtype=np.float64)
        self.w = w / np.sum(w)
        self.logw = np.log(self.w)
        self.nu = float(nu)
        self.k = len(mus)
        self.d = int(mus[0].shape[0])
        base = lgamma((self.nu + self.d) / 2.0) - lgamma(self.nu / 2.0) - 0.5 * self.d * np.log(self.nu * pi)
        self.logc = np.array([base - float(np.sum(np.log(np.diag(chol)))) for chol in chols], dtype=np.float64)

    def logpdf_grad(self, x: np.ndarray):
        n, d, nu = x.shape[0], self.d, self.nu
        comps_lp = np.empty((n, self.k), dtype=np.float64)
        grads = np.empty((n, self.k, d), dtype=np.float64)
        for k in range(self.k):
            diff = x - self.mus[k]
            y = np.linalg.solve(self.chols[k], diff.T).T
            q = np.sum(y * y, axis=1)
            comps_lp[:, k] = self.logc[k] + self.logw[k] - 0.5 * (nu + d) * np.log1p(q / nu)
            coeff = -(nu + d) / (nu + q)
            gy = y * coeff[:, None]
            grads[:, k] = np.linalg.solve(self.chols[k].T, gy.T).T
        m = np.max(comps_lp, axis=1, keepdims=True)
        ex = np.exp(comps_lp - m)
        s = np.sum(ex, axis=1, keepdims=True)
        logp = m[:, 0] + np.log(s[:, 0])
        resp = ex / s
        grad = np.sum(grads * resp[:, :, None], axis=1)
        return logp, grad

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.choice(self.k, size=n, p=self.w)
        out = np.empty((n, self.d), dtype=np.float64)
        for k in range(self.k):
            sel = idx == k
            c = int(np.sum(sel))
            if c == 0:
                continue
            z = rng.standard_normal((c, self.d))
            chi = rng.chisquare(self.nu, size=c)
            scale = np.clip(np.sqrt(self.nu / np.maximum(chi, 1e-12)), 0.05, 25.0)
            out[sel] = self.mus[k] + (self.chols[k] @ (z * scale[:, None]).T).T
        return out


def _find_modes(ow: _OracleWrap, rng: np.random.Generator, d: int, deadline: float):
    m_starts = 24 if d <= 30 else 16
    starts = [np.zeros(d), rng.standard_normal(d) * 0.5, rng.standard_normal(d) * 2.0]
    for s in (0.5, 1.0, 3.0):
        for _ in range((m_starts - 3) // 3):
            starts.append(rng.standard_normal(d) * s)
    x = np.array(starts[:m_starts], dtype=np.float64)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    lp, g = ow.grad_batch(x)
    if g is None:
        return x[:1], np.zeros(1)
    niter = 25 if d <= 30 else 20
    for it in range(1, niter + 1):
        if time.monotonic() > deadline or ow.evals > ow.max_evals * 0.25:
            break
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        gc = np.clip(g, -50.0, 50.0)
        gc = np.where(gn > 100.0, gc * 100.0 / np.maximum(gn, 1e-12), gc)
        m = 0.9 * m + 0.1 * gc
        v = 0.999 * v + 0.001 * (gc * gc)
        mh = m / (1.0 - 0.9**it)
        vh = v / (1.0 - 0.999**it)
        step = 0.15 * mh / (np.sqrt(vh) + 1e-8)
        sn = np.linalg.norm(step, axis=1, keepdims=True)
        step = np.where(sn > 1.0, step / np.maximum(sn, 1e-12), step)
        x_next = x + step
        lp_new, g_new = ow.grad_batch(x_next)
        if g_new is None:
            break
        x, lp, g = x_next, lp_new, g_new
    order = np.argsort(-lp)
    cand = x[order]
    modes = [cand[0]]
    mode_lp = [lp[order[0]]]
    for i in range(1, len(cand)):
        if len(modes) >= 4:
            break
        if min(float(np.linalg.norm(cand[i] - mm)) for mm in modes) > 2.0:
            modes.append(cand[i])
            mode_lp.append(lp[order[i]])
    return np.array(modes, dtype=np.float64), np.array(mode_lp, dtype=np.float64)


def _hmc_sweep(
    ow: _OracleWrap,
    x: np.ndarray,
    lp: np.ndarray,
    g: np.ndarray,
    rng: np.random.Generator,
    deadline: float,
    step0: float,
    mu: np.ndarray,
    chol: np.ndarray,
):
    n, d = x.shape
    x_cur, lp_cur, g_cur = x.copy(), lp.copy(), g.copy()
    step = step0
    if time.monotonic() > deadline:
        return x_cur, lp_cur, g_cur, 0.0, step
    l_steps = int(rng.integers(5, 11))
    y0 = np.linalg.solve(chol, (x_cur - mu).T).T
    gy0 = (chol.T @ g_cur.T).T
    mom0 = rng.standard_normal((n, d))
    y = y0.copy()
    mom = mom0 + 0.5 * step * gy0
    for li in range(l_steps):
        y = y + step * mom
        x_new = mu + (chol @ y.T).T
        lp_new, g_new = ow.grad_batch(x_new)
        if g_new is None:
            return x_cur, lp_cur, g_cur, 0.0, step
        gy_new = (chol.T @ g_new.T).T
        if li < l_steps - 1:
            mom = mom + step * gy_new
        else:
            mom = mom + 0.5 * step * gy_new
            h0 = -lp_cur + 0.5 * np.sum(mom0 * mom0, axis=1)
            h1 = -lp_new + 0.5 * np.sum(mom * mom, axis=1)
            loga = h0 - h1
            acc = (
                (np.log(rng.uniform(size=n)) < loga)
                & np.isfinite(lp_new)
                & (lp_new > -1e200)
                & np.all(np.isfinite(y), axis=1)
                & (np.max(np.abs(y), axis=1) < 1e6)
            )
            x_cur[acc] = x_new[acc]
            lp_cur[acc] = lp_new[acc]
            g_cur[acc] = g_new[acc]
            ar = float(np.mean(acc))
            if ar > 0.85:
                step *= 1.3
            elif ar > 0.75:
                step *= 1.1
            elif ar < 0.4:
                step *= 0.6
            elif ar < 0.6:
                step *= 0.8
            return x_cur, lp_cur, g_cur, ar, float(np.clip(step, 0.005, 1.0))
    return x_cur, lp_cur, g_cur, 0.0, step


def _slice_sweep(
    ow: _OracleWrap,
    x: np.ndarray,
    lp: np.ndarray,
    rng: np.random.Generator,
    mu: np.ndarray,
    chol: np.ndarray,
    deadline: float,
    width: float = 2.0,
):
    n, d = x.shape
    y = np.linalg.solve(chol, (x - mu).T).T
    x_cur = x.copy()
    if time.monotonic() > deadline or ow.evals > ow.max_evals * 0.97:
        return x, lp, None
    u = rng.standard_normal((n, d))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    level = lp + np.log(np.maximum(rng.uniform(size=n), 1e-300))
    w = np.full(n, width)
    t0 = -w * rng.uniform(size=n)
    t1 = t0 + w
    for side in (0, 1):
        for _ in range(4):
            t_end = t0 if side == 0 else t1
            x_end = mu + (chol @ (y + u * t_end[:, None]).T).T
            lp_end = ow.lp_batch(x_end)
            if lp_end is None:
                break
            above = lp_end > level
            if not np.any(above):
                break
            if side == 0:
                t0 = np.where(above, t0 - w, t0)
            else:
                t1 = np.where(above, t1 + w, t1)
            if time.monotonic() > deadline:
                break
    accepted = np.zeros(n, dtype=bool)
    t_acc = np.zeros(n, dtype=np.float64)
    for _ in range(25):
        act = ~accepted
        if not np.any(act):
            break
        idx = np.where(act)[0]
        t = rng.uniform(size=len(idx)) * (t1[idx] - t0[idx]) + t0[idx]
        x_try = mu + (chol @ (y[idx] + u[idx] * t[:, None]).T).T
        lp_try = ow.lp_batch(x_try)
        if lp_try is None:
            break
        ok = lp_try > level[idx]
        acc_idx = idx[ok]
        t_acc[acc_idx] = t[ok]
        accepted[acc_idx] = True
        bad = idx[~ok]
        tb = t[~ok]
        left = tb < 0.0
        t0[bad[left]] = tb[left]
        t1[bad[~left]] = tb[~left]
        if time.monotonic() > deadline:
            break
    if np.any(accepted):
        y[accepted] = y[accepted] + u[accepted] * t_acc[accepted][:, None]
        x_cur[accepted] = mu + (chol @ y[accepted].T).T
    lp_new, g_new = ow.grad_batch(x_cur)
    if g_new is None:
        return x, lp, None
    return x_cur, lp_new, g_new


def _mala_sweep(
    ow: _OracleWrap,
    x: np.ndarray,
    lp: np.ndarray,
    g: np.ndarray,
    rng: np.random.Generator,
    mu: np.ndarray,
    chol: np.ndarray,
    h: float,
):
    y = np.linalg.solve(chol, (x - mu).T).T
    gy = (chol.T @ g.T).T
    mf = y + 0.5 * h * h * gy
    yn = mf + h * rng.standard_normal(y.shape)
    xn = mu + (chol @ yn.T).T
    lp_n, g_n = ow.grad_batch(xn)
    if g_n is None:
        return x, lp, g, 0.0
    gyn = (chol.T @ g_n.T).T
    mb = yn + 0.5 * h * h * gyn
    lqf = -0.5 * np.sum(((yn - mf) / h) ** 2, axis=1)
    lqb = -0.5 * np.sum(((y - mb) / h) ** 2, axis=1)
    loga = np.where(np.isfinite(lp_n), lp_n - lp + lqb - lqf, -np.inf)
    acc = (np.log(rng.uniform(size=x.shape[0])) < loga) & (lp_n > -1e200)
    x_new, lp_new, g_new = x.copy(), lp.copy(), g.copy()
    x_new[acc] = xn[acc]
    lp_new[acc] = lp_n[acc]
    g_new[acc] = g_n[acc]
    return x_new, lp_new, g_new, float(np.mean(acc))


def approximate(oracle, budget, rng: np.random.Generator):
    t_start = time.monotonic()
    max_seconds = float(getattr(budget, "max_seconds", 15.0))
    if not max_seconds > 0:
        max_seconds = float("inf")
    max_draws = int(getattr(budget, "max_draws", 8000))
    max_evals = (int(getattr(budget, "max_evaluations", 0)) or 100_000)
    soft_deadline = t_start + 0.85 * max_seconds
    d = int(oracle.dim)
    ow = _OracleWrap(oracle, max_evals)

    try:
        modes, _ = _find_modes(ow, rng, d, min(soft_deadline, t_start + 0.10 * max_seconds))
    except Exception:
        modes = np.zeros((1, d), dtype=np.float64)

    nch = 24 if d <= 6 else (16 if d <= 30 else (14 if d <= 60 else 12))
    x = np.empty((nch, d), dtype=np.float64)
    for i in range(nch):
        if i % 2 == 0:
            x[i] = (2.0 if i % 4 == 0 else 0.7) * rng.standard_normal(d)
        else:
            base = modes[i % len(modes)]
            x[i] = base + (0.5 if i % 3 else 2.0) * rng.standard_normal(d)

    lp, g = ow.grad_batch(x)
    if g is None:
        return np.zeros((2, d), dtype=np.float64), None

    metric_mu = np.median(x, axis=0)
    cov_prev = np.cov(x.T) if nch > d else np.diag(np.var(x, axis=0) + 0.1)
    cov_prev = 0.5 * (cov_prev + cov_prev.T) + 0.05 * np.eye(d)
    metric_chol = _chol_psd(cov_prev)
    step = 0.2
    h_mala = 0.35

    for wi, (frac, ecap) in enumerate(((0.16, 0.15), (0.28, 0.28), (0.40, 0.40))):
        wdead = min(soft_deadline, t_start + frac * max_seconds)
        pooled = []
        itw = 0
        while time.monotonic() < wdead and ow.evals < ow.max_evals * ecap:
            itw += 1
            x, lp, g, ar = _mala_sweep(ow, x, lp, g, rng, metric_mu, metric_chol, h_mala)
            if g is None:
                break
            h_mala = float(np.clip(h_mala * np.exp((ar - 0.57) / np.sqrt(itw + wi * 50)), 0.005, 1.5))
            if itw % 3 == 0:
                pooled.append(x.copy())
        if len(pooled) >= 5:
            p_arr = np.concatenate(pooled[len(pooled) // 2 :] or pooled, axis=0)
            mm = np.median(p_arr, axis=0)
            cc = p_arr - mm
            sc = np.median(np.abs(cc), axis=0) * 1.4826 + 1e-6
            cc = np.clip(cc, -6.0 * sc, 6.0 * sc)
            covp = (cc.T @ cc) / max(len(p_arr) - 1, 1)
            covp = 0.85 * covp + 0.15 * np.diag(np.diag(covp) + 1e-8)
            cov_new = 0.5 * covp + 0.5 * cov_prev
            cov_prev = 0.5 * (cov_new + cov_new.T) + 1e-8 * np.eye(d)
            metric_chol = _chol_psd(cov_prev)
            metric_mu = mm

    nu_p = 7.0
    cov_prop = cov_prev * 1.69 * (nu_p - 2.0) / nu_p
    prop = _StudentTMixture(np.array([metric_mu]), [_chol_psd(cov_prop)], [1.0], nu=nu_p)

    samples = []
    sweep = 0
    while time.monotonic() < soft_deadline and ow.evals < ow.max_evals * 0.98:
        sweep += 1
        x, lp, g, ar = _mala_sweep(ow, x, lp, g, rng, metric_mu, metric_chol, h_mala)
        if g is None:
            break
        h_mala = float(np.clip(h_mala * np.exp((ar - 0.57) / np.sqrt(sweep + 200)), 0.005, 1.5))
        samples.append(x.copy())
        if sweep % 5 == 0:
            y_prop = prop.sample(rng, nch)
            lp_y, g_y = ow.grad_batch(y_prop)
            if g_y is not None:
                lq_y, _ = prop.logpdf_grad(y_prop)
                lq_x, _ = prop.logpdf_grad(x)
                loga = np.where(np.isfinite(lp_y), lp_y - lp + lq_x - lq_y, -np.inf)
                acc = (np.log(rng.uniform(size=nch)) < loga) & (lp_y > -1e200)
                x[acc] = y_prop[acc]
                lp[acc] = lp_y[acc]
                g[acc] = g_y[acc]
                samples.append(x.copy())
        if sweep % 10 == 0:
            x, lp, g, _, step = _hmc_sweep(ow, x, lp, g, rng, soft_deadline, step, metric_mu, metric_chol)
            if g is None:
                break
            samples.append(x.copy())
        if sweep % 40 == 0:
            xs, lps, gs = _slice_sweep(ow, x, lp, rng, metric_mu, metric_chol, soft_deadline, width=2.0)
            if gs is not None:
                x, lp, g = xs, lps, gs
                samples.append(x.copy())

    if not samples:
        samples = [x]
    draws = np.concatenate(samples, axis=0)
    if len(draws) > max_draws:
        keep = np.linspace(0, len(draws) - 1, max_draws).astype(int)
        draws = draws[keep]
    draws = np.asarray(draws, dtype=np.float64)
    draws = np.where(np.isfinite(draws), draws, 0.0)
    med = np.median(draws, axis=0)
    mad = np.median(np.abs(draws - med), axis=0) * 1.4826
    lim = np.maximum(200.0 * mad, 50.0 * (mad + 1.0))
    draws = np.clip(draws, med - lim, med + lim)
    return draws, None
