"""Annealed Adaptive Rényi Divergence VI with Real NVP normalizing flows.

Faithful implementation of Algorithm 1 from:
  Daniel Andrade, "Annealed Adaptive Rényi Divergence for High-dimensional
  Variational Inference" (arXiv:2612.19714, 2026).

Key algorithmic components:
- Real NVP normalizing flow with alternating binary masks, 1-hidden-layer MLPs,
  zero-initialized output heads (so q_eta = q_0 at t = 0), smooth log-scale
  bounding, and optional isotropic Gaussian or heavy-tailed Student-t base q_0.
- Scaled Rényi divergence path-gradient estimator (PathG_alpha): gradients flow
  strictly through the sample path theta = f_eta(z) while holding q_eta's
  parameters detached in the log-density integrand, yielding zero variance at
  q_eta = p_* and continuous interpolation between RKL (alpha=0) and FKL (alpha=1).
- Fixed geometric beta annealing schedule beta_i = beta_0^(1 - i / m) with
  stage transitions evaluated before each step so that a full final interval of
  `stage_interval` steps is guaranteed to train at beta = 1.0, paired with
  ESS-bisection adaptation of alpha in [0, 1] and Adam moment resets at every
  stage transition.
- Optional post-training frozen-flow importance correction (`"none"` for raw VI,
  `"snis"` for self-normalized importance sampling, `"imh"` for independence
  Metropolis-Hastings).

Configuration presets:
- `"budget_matched"` (default for `approximate()` and `run_ada_renyi_nf()`):
  8 Real NVP layers, batch size 64, lr 1e-3, compressed `t_int` auto-scaled to
  the evaluation budget (~10 stages, capped at 1000).
- `"paper"` (arXiv:2612.19714 Section 6):
  16 Real NVP layers, batch size 256, lr 1e-4, `t_int=1000`.

PyTorch (`torch`) is an optional dependency and is imported lazily so importing
this module or `apin_eval.contenders` succeeds in non-torch environments.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

requires = ["grad"]

PRESETS: dict[str, dict[str, Any]] = {
    "budget_matched": {
        "n_layers": 8,
        "batch_size": 64,
        "hidden_dim": 40,
        "base_var": 10.0,
        "lr": 1e-3,
        "tau": 0.1,
        "t_int": None,
    },
    "paper": {
        "n_layers": 16,
        "batch_size": 256,
        "hidden_dim": 40,
        "base_var": 10.0,
        "lr": 1e-4,
        "tau": 0.1,
        "t_int": 1000,
    },
}

_FLOW_CLASSES_CACHE: tuple[type, type] | None = None


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "ada_renyi_nf requires PyTorch (`torch`), which is an optional dependency "
            "not declared in apin's core dependencies. Install it with `pip install torch`."
        ) from exc
    return torch


def _to_numpy_1d(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def _logsumexp_np(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(a - m))))


def _log_ess_from_log_w(log_w: Any, alpha: float) -> float:
    """Compute log(ESS(alpha)) = 2 * logsumexp(alpha * lw) - logsumexp(2 * alpha * lw)."""
    lw = _to_numpy_1d(log_w)
    if lw.size == 0:
        return float("-inf")
    if alpha <= 0.0:
        return math.log(float(lw.size))
    a_lw = alpha * lw
    lse1 = _logsumexp_np(a_lw)
    lse2 = _logsumexp_np(2.0 * a_lw)
    return 2.0 * lse1 - lse2


def _bisect_beta0_impl(
    log_p: Any,
    log_q0: Any,
    tau: float = 0.1,
    n_iter: int = 50,
    min_beta: float = 1e-12,
) -> tuple[float, bool]:
    """Return `(beta0, ess_met)` for Algorithm 1, line 4."""
    lp = _to_numpy_1d(log_p)
    lq0 = _to_numpy_1d(log_q0)
    valid = np.isfinite(lp) & np.isfinite(lq0)
    lp = lp[valid]
    lq0 = lq0[valid]
    if lp.size < 2:
        return float(min_beta), False

    n = float(lp.size)
    target_log_ess = math.log(max(tau * n, 1.0))
    delta = lp - lq0
    if _log_ess_from_log_w(delta, 1.0) >= target_log_ess:
        return 1.0, True
    if _log_ess_from_log_w(min_beta * delta, 1.0) < target_log_ess:
        return float(min_beta), False

    lo = math.log(min_beta)
    hi = 0.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if _log_ess_from_log_w(math.exp(mid) * delta, 1.0) >= target_log_ess:
            lo = mid
        else:
            hi = mid
    return float(math.exp(lo)), True


def bisect_beta0(
    log_p: Any,
    log_q0: Any,
    tau: float = 0.1,
    n_iter: int = 50,
    min_beta: float = 1e-12,
) -> float:
    """Find largest beta0 in [min_beta, 1] with ESS(alpha=1, beta0) / n >= tau (Algorithm 1, line 4)."""
    beta0, _ = _bisect_beta0_impl(log_p, log_q0, tau=tau, n_iter=n_iter, min_beta=min_beta)
    return beta0


def bisect_alpha(
    log_w_beta: Any,
    tau: float = 0.1,
    n_iter: int = 40,
) -> float:
    """Find largest alpha in [0, 1] with ESS(alpha, beta) / n >= tau (Algorithm 1, line 15)."""
    lw = _to_numpy_1d(log_w_beta)
    lw = lw[np.isfinite(lw)]
    if lw.size < 2:
        return 0.0
    n = float(lw.size)
    target_log_ess = math.log(max(tau * n, 1.0))
    if _log_ess_from_log_w(lw, 1.0) >= target_log_ess:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if _log_ess_from_log_w(lw, mid) >= target_log_ess:
            lo = mid
        else:
            hi = mid
    return float(lo)


def _sample_base_np(
    rng: np.random.Generator,
    n: int,
    dim: int,
    base_std: float,
    base_dist: str,
    base_df: float,
) -> np.ndarray:
    z = rng.normal(0.0, base_std, size=(n, dim))
    if base_dist == "student_t":
        chi2 = rng.chisquare(base_df, size=(n, 1))
        z = z / np.sqrt(chi2 / base_df)
    return z


def _get_flow_classes() -> tuple[type, type]:
    """Lazily construct and cache PyTorch Real NVP classes."""
    global _FLOW_CLASSES_CACHE
    if _FLOW_CLASSES_CACHE is not None:
        return _FLOW_CLASSES_CACHE

    torch = _require_torch()
    nn = torch.nn
    F = torch.nn.functional

    class _AffineCoupling(nn.Module):
        """Single Real NVP affine coupling layer with smooth log-scale bounding."""

        def __init__(
            self,
            dim: int,
            mask: Any,
            hidden_dim: int = 40,
            scale_bound: float = 2.5,
            generator: Any = None,
        ) -> None:
            super().__init__()
            self.register_buffer("mask", mask)
            self.scale_bound = float(scale_bound)
            # Allocate parameters directly so initialization never touches global torch RNG.
            self.w1 = nn.Parameter(torch.empty((hidden_dim, dim), dtype=torch.float64))
            self.b1 = nn.Parameter(torch.empty((hidden_dim,), dtype=torch.float64))
            self.w2 = nn.Parameter(torch.zeros((2 * dim, hidden_dim), dtype=torch.float64))
            self.b2 = nn.Parameter(torch.zeros((2 * dim,), dtype=torch.float64))
            with torch.no_grad():
                bound = 1.0 / math.sqrt(max(dim, 1))
                self.w1.uniform_(-bound, bound, generator=generator)
                self.b1.uniform_(-bound, bound, generator=generator)

        def _st(self, x_masked: Any, detached_params: bool = False) -> tuple[Any, Any]:
            if detached_params:
                w1, b1 = self.w1.detach(), self.b1.detach()
                w2, b2 = self.w2.detach(), self.b2.detach()
            else:
                w1, b1 = self.w1, self.b1
                w2, b2 = self.w2, self.b2
            h = F.silu(F.linear(x_masked, w1, b1))
            out = F.linear(h, w2, b2)
            raw_s, t = out.chunk(2, dim=-1)
            s = self.scale_bound * torch.tanh(raw_s / self.scale_bound)
            inv_mask = 1.0 - self.mask
            return s * inv_mask, t * inv_mask

        def forward(self, z: Any) -> tuple[Any, Any]:
            z_m = z * self.mask
            s, t = self._st(z_m, detached_params=False)
            x = z_m + (1.0 - self.mask) * (z * torch.exp(s) + t)
            log_det = s.sum(dim=-1)
            return x, log_det

        def inverse_detached(self, x: Any) -> tuple[Any, Any]:
            """Inverse pass with detached layer parameters (gradients flow only through x)."""
            x_m = x * self.mask
            s, t = self._st(x_m, detached_params=True)
            z = x_m + (1.0 - self.mask) * ((x - t) * torch.exp(-s))
            log_det_inv = -s.sum(dim=-1)
            return z, log_det_inv

    class RealNVPFlow(nn.Module):
        """Real NVP normalizing flow supporting exact detached-parameter path gradients."""

        def __init__(
            self,
            dim: int,
            n_layers: int = 16,
            hidden_dim: int = 40,
            base_var: float = 10.0,
            scale_bound: float = 2.5,
            base_dist: str = "gaussian",
            base_df: float = 3.0,
            generator: Any = None,
        ) -> None:
            super().__init__()
            if base_dist not in ("gaussian", "student_t"):
                raise ValueError(f"Unsupported base_dist={base_dist!r}; expected 'gaussian' or 'student_t'.")
            if base_dist == "student_t" and base_df <= 0.0:
                raise ValueError(f"base_df must be > 0 for student_t base, got {base_df}.")

            self.dim = int(dim)
            self.base_var = float(base_var)
            self.base_std = math.sqrt(self.base_var)
            self.base_dist = str(base_dist)
            self.base_df = float(base_df)
            if self.base_dist == "gaussian":
                self.log_q0_const = -0.5 * self.dim * math.log(2.0 * math.pi * self.base_var)
            else:
                nu = self.base_df
                self.log_q0_const = (
                    math.lgamma(0.5 * (nu + self.dim))
                    - math.lgamma(0.5 * nu)
                    - 0.5 * self.dim * math.log(nu * math.pi * self.base_var)
                )

            self.layers = nn.ModuleList()
            if self.dim == 1:
                # 1D fallback: learnable affine map (coupling masks degenerate in 1D).
                self.log_scale_1d = nn.Parameter(torch.zeros(1, dtype=torch.float64))
                self.shift_1d = nn.Parameter(torch.zeros(1, dtype=torch.float64))
            else:
                self.log_scale_1d = None
                self.shift_1d = None
                for i in range(n_layers):
                    mask = torch.zeros(self.dim, dtype=torch.float64)
                    mask[i % 2 :: 2] = 1.0
                    self.layers.append(
                        _AffineCoupling(
                            self.dim,
                            mask,
                            hidden_dim=hidden_dim,
                            scale_bound=scale_bound,
                            generator=generator,
                        )
                    )

        def log_q0(self, x: Any) -> Any:
            sq = torch.sum(x * x, dim=-1)
            if self.base_dist == "gaussian":
                return self.log_q0_const - 0.5 * sq / self.base_var
            nu = self.base_df
            return self.log_q0_const - 0.5 * (nu + self.dim) * torch.log1p(sq / (nu * self.base_var))

        def forward(self, z: Any) -> tuple[Any, Any]:
            if self.dim == 1:
                s = 2.5 * torch.tanh(self.log_scale_1d / 2.5)
                x = z * torch.exp(s) + self.shift_1d
                return x, s.expand(z.shape[0])
            x = z
            log_det = torch.zeros(z.shape[0], dtype=torch.float64, device=z.device)
            for layer in self.layers:
                x, ld = layer(x)
                log_det = log_det + ld
            return x, log_det

        def log_prob_detached_params(self, x: Any) -> Any:
            """Compute log q_eta(x) with eta detached so d/dx is exact and d/d(eta_explicit) = 0."""
            if self.dim == 1:
                s = 2.5 * torch.tanh(self.log_scale_1d.detach() / 2.5)
                t = self.shift_1d.detach()
                z = (x - t) * torch.exp(-s)
                return self.log_q0(z) - s
            z = x
            log_det_inv = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
            for layer in reversed(self.layers):
                z, ld_inv = layer.inverse_detached(z)
                log_det_inv = log_det_inv + ld_inv
            return self.log_q0(z) + log_det_inv

    _FLOW_CLASSES_CACHE = (_AffineCoupling, RealNVPFlow)
    return _FLOW_CLASSES_CACHE


def __getattr__(name: str) -> Any:
    if name == "RealNVPFlow":
        return _get_flow_classes()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _make_oracle_autograd(
    torch: Any,
    eval_batch_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Any:
    class _OracleLogP(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, theta: Any) -> tuple[Any, Any]:
            xs = theta.detach().cpu().numpy()
            lps, gs, valid = eval_batch_fn(xs)
            lp_t = torch.from_numpy(np.asarray(lps, dtype=np.float64)).to(theta.device)
            g_t = torch.from_numpy(np.asarray(gs, dtype=np.float64)).to(theta.device)
            valid_t = torch.from_numpy(np.asarray(valid, dtype=np.bool_)).to(theta.device)
            ctx.save_for_backward(g_t)
            ctx.mark_non_differentiable(valid_t)
            return lp_t, valid_t

        @staticmethod
        def backward(ctx: Any, grad_output: Any, _grad_valid: Any) -> Any:
            (g_t,) = ctx.saved_tensors
            return grad_output.unsqueeze(-1) * g_t

    return _OracleLogP


def run_ada_renyi_nf(
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    logp_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    logp: Callable[[np.ndarray], float] | None = None,
    logp_batch: Callable[[np.ndarray], np.ndarray] | None = None,
    n_draws: int = 1000,
    max_evals: int = 60_000,
    max_seconds: float = 20.0,
    preset: str = "budget_matched",
    batch_size: int | None = None,
    n_layers: int | None = None,
    hidden_dim: int | None = None,
    base_var: float | None = None,
    lr: float | None = None,
    tau: float | None = None,
    t_int: int | None = None,
    base_dist: str = "gaussian",
    base_df: float = 3.0,
    correction: str = "none",
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Run Annealed Adaptive Rényi Divergence VI (arXiv:2612.19714, Algorithm 1).

    Presets:
      - `"budget_matched"` (default): 8 layers, batch_size=64, lr=1e-3, compressed `t_int`.
      - `"paper"`: 16 layers, batch_size=256, lr=1e-4, `t_int=1000` (arXiv:2612.19714 Section 6).

    Explicit kwargs (`batch_size`, `n_layers`, `hidden_dim`, `base_var`, `lr`, `tau`, `t_int`)
    override the selected preset.

    Correction modes:
      - `"none"` (default): direct i.i.d. draws from frozen q_eta, `log_weights=None`.
      - `"snis"`: reserve `min(n_draws, max_evals // 5)` evals for frozen-flow SNIS,
        returning `(draws, log_weights)` with exact `log_p - log_q`.
      - `"imh"`: reserve up to `n_draws` evals (within `max_evals`) for a frozen-flow
        independence Metropolis-Hastings chain, returning `(draws, None)` and
        recording `imh_accept_rate` in `diagnostics`.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset={preset!r}; expected one of {tuple(PRESETS)}.")
    if correction not in ("none", "snis", "imh"):
        raise ValueError(f"Unknown correction={correction!r}; expected 'none', 'snis', or 'imh'.")
    if base_dist not in ("gaussian", "student_t"):
        raise ValueError(f"Unknown base_dist={base_dist!r}; expected 'gaussian' or 'student_t'.")
    if base_dist == "student_t" and base_df <= 0.0:
        raise ValueError(f"base_df must be > 0 for student_t base, got {base_df}.")

    torch = _require_torch()
    _, RealNVPFlowCls = _get_flow_classes()

    cfg = PRESETS[preset]
    resolved_batch_size = int(cfg["batch_size"] if batch_size is None else batch_size)
    resolved_n_layers = int(cfg["n_layers"] if n_layers is None else n_layers)
    resolved_hidden_dim = int(cfg["hidden_dim"] if hidden_dim is None else hidden_dim)
    resolved_base_var = float(cfg["base_var"] if base_var is None else base_var)
    resolved_lr = float(cfg["lr"] if lr is None else lr)
    resolved_tau = float(cfg["tau"] if tau is None else tau)
    resolved_t_int = cfg["t_int"] if t_int is None else int(t_int)

    t0 = time.perf_counter()
    max_evals_int = max(0, int(max_evals))
    n_draws_int = max(1, int(n_draws))

    # Isolated local PyTorch RNG for flow initialization (never mutates global torch RNG).
    seed = int(rng.integers(0, 2**31 - 1))
    torch_gen = torch.Generator()
    torch_gen.manual_seed(seed)

    # Budget split between VI training and optional post-training importance/IMH correction.
    if correction == "snis":
        post_evals = min(n_draws_int, max_evals_int // 5)
    elif correction == "imh":
        post_evals = min(n_draws_int, max_evals_int // 2)
    else:
        post_evals = 0
    train_evals = max_evals_int - post_evals

    n_grad = 0
    n_density = 0
    batch_calls = 0
    n_invalid_evals = 0
    n_skipped_batches = 0

    def _eval_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal n_grad, batch_calls, n_invalid_evals
        n_req = len(xs)
        if n_grad + n_density + n_req > max_evals_int:
            raise RuntimeError("Oracle budget exceeded")
        # Reserve budget strictly BEFORE calling the oracle.
        n_grad += n_req
        if logp_grad_batch is not None:
            batch_calls += 1
            lps_raw, gs_raw = logp_grad_batch(xs)
            lps = np.asarray(lps_raw, dtype=np.float64).reshape(-1)
            gs = np.asarray(gs_raw, dtype=np.float64).reshape(n_req, dim)
            valid = np.isfinite(lps) & np.all(np.isfinite(gs), axis=1)
        else:
            lps = np.empty(n_req, dtype=np.float64)
            gs = np.empty((n_req, dim), dtype=np.float64)
            valid = np.zeros(n_req, dtype=np.bool_)
            for i in range(n_req):
                lp_i, g_i = logp_grad(xs[i])
                g_arr = np.asarray(g_i, dtype=np.float64)
                if math.isfinite(float(lp_i)) and np.all(np.isfinite(g_arr)):
                    lps[i] = float(lp_i)
                    gs[i] = g_arr
                    valid[i] = True
                else:
                    lps[i] = 0.0
                    gs[i] = 0.0
                    valid[i] = False

        n_bad = int(np.sum(~valid))
        if n_bad > 0:
            n_invalid_evals += n_bad
            lps = lps.copy()
            gs = gs.copy()
            lps[~valid] = 0.0
            gs[~valid] = 0.0
        return lps, gs, valid

    def _eval_density_batch(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate target log-density only (prefers density-only oracle; ignores gradient validity)."""
        nonlocal n_grad, n_density, batch_calls, n_invalid_evals
        n_req = len(xs)
        if n_grad + n_density + n_req > max_evals_int:
            raise RuntimeError("Oracle budget exceeded")
        if logp_batch is not None:
            n_density += n_req
            batch_calls += 1
            lps = np.asarray(logp_batch(xs), dtype=np.float64).reshape(-1)
            valid = np.isfinite(lps)
        elif logp is not None:
            n_density += n_req
            lps = np.empty(n_req, dtype=np.float64)
            valid = np.zeros(n_req, dtype=np.bool_)
            for i in range(n_req):
                lp_i = float(logp(xs[i]))
                if math.isfinite(lp_i):
                    lps[i] = lp_i
                    valid[i] = True
                else:
                    lps[i] = 0.0
                    valid[i] = False
        elif logp_grad_batch is not None:
            n_grad += n_req
            batch_calls += 1
            lps_raw, _ = logp_grad_batch(xs)
            lps = np.asarray(lps_raw, dtype=np.float64).reshape(-1)
            valid = np.isfinite(lps)
        else:
            n_grad += n_req
            lps = np.empty(n_req, dtype=np.float64)
            valid = np.zeros(n_req, dtype=np.bool_)
            for i in range(n_req):
                lp_i, _ = logp_grad(xs[i])
                lp_f = float(lp_i)
                if math.isfinite(lp_f):
                    lps[i] = lp_f
                    valid[i] = True
                else:
                    lps[i] = 0.0
                    valid[i] = False

        n_bad = int(np.sum(~valid))
        if n_bad > 0:
            n_invalid_evals += n_bad
            lps = lps.copy()
            lps[~valid] = 0.0
        return lps, valid

    flow = RealNVPFlowCls(
        dim=dim,
        n_layers=resolved_n_layers,
        hidden_dim=resolved_hidden_dim,
        base_var=resolved_base_var,
        base_dist=base_dist,
        base_df=base_df,
        generator=torch_gen,
    )
    oracle_fn = _make_oracle_autograd(torch, _eval_batch)
    optimizer = torch.optim.Adam(flow.parameters(), lr=resolved_lr)

    # Determine batch size and training horizon cleanly, including tiny/zero budgets.
    if train_evals < 2:
        n_batch = 0
        do_init_bisect = False
        t_max = 0
    elif train_evals < 4:
        # Too small for both an init batch and a training step; run 1 direct step at beta=1.
        n_batch = train_evals
        do_init_bisect = False
        t_max = 1
    else:
        n_batch = max(2, resolved_batch_size)
        if train_evals < 2 * n_batch:
            n_batch = max(2, train_evals // 4)
        n_batch = min(n_batch, train_evals // 2)
        do_init_bisect = True
        t_max = max(1, (train_evals - n_batch) // n_batch)

    if t_max == 0:
        stage_interval = 1
        n_stages = 0
    else:
        if resolved_t_int is None:
            stage_interval = max(1, min(1000, t_max // 10))
        else:
            stage_interval = max(1, int(resolved_t_int))
        # Matches verified Rust `anneal_stage` saturating-sub formula:
        # guarantees a full final interval of >= stage_interval steps at beta = 1.0
        # whenever t_max >= 2 * stage_interval, and trains directly at beta = 1.0
        # when t_max < 2 * stage_interval (n_stages == 0).
        n_stages = max(0, t_max // stage_interval - 1)

    # Reserve a time margin for post-training correction when requested.
    train_deadline = max_seconds * (0.85 if correction != "none" else 0.90)
    corr_deadline = max_seconds * 0.95

    # Line 4: Initial beta_0 via ESS bisection at q_eta = q_0.
    beta0 = 1.0
    beta0_ess_met = False
    if do_init_bisect and (time.perf_counter() - t0 < train_deadline) and (n_grad + n_density + n_batch <= train_evals):
        z_init_np = _sample_base_np(rng, n_batch, dim, flow.base_std, base_dist, base_df)
        z_init = torch.from_numpy(z_init_np)
        with torch.no_grad():
            lp_init, _, valid_init = _eval_batch(z_init_np)
            lq0_init_np = flow.log_q0(z_init).cpu().numpy()
            if int(np.sum(valid_init)) >= 2:
                beta0, beta0_ess_met = _bisect_beta0_impl(
                    lp_init[valid_init],
                    lq0_init_np[valid_init],
                    tau=resolved_tau,
                    min_beta=1e-12,
                )
            else:
                beta0 = 1e-12
                beta0_ess_met = False

    current_stage = 0
    beta = 1.0 if n_stages == 0 else beta0
    alpha = 1.0
    alphas_seen: list[float] = []
    last_ess_ratio: float | None = None
    batches_attempted = 0
    optimizer_steps_done = 0
    terminal_beta_steps = 0
    last_beta_used: float | None = None

    prev_valid_lp_t: Any = None
    prev_valid_lq0_t: Any = None
    prev_valid_lqp_t: Any = None

    for t in range(t_max):
        if time.perf_counter() - t0 >= train_deadline:
            break
        if n_grad + n_density + n_batch > train_evals:
            break

        # Determine annealing stage BEFORE the step so the final full interval trains at beta = 1.0.
        stage_idx = 0 if n_stages == 0 else min(n_stages, t // stage_interval)
        if stage_idx > current_stage:
            current_stage = stage_idx
            beta = 1.0 if stage_idx >= n_stages else float(beta0 ** (1.0 - stage_idx / n_stages))
            if prev_valid_lp_t is not None and int(prev_valid_lp_t.numel()) >= 2:
                log_w_next = (
                    (1.0 - beta) * prev_valid_lq0_t
                    + beta * prev_valid_lp_t
                    - prev_valid_lqp_t
                ).cpu().numpy()
                alpha = bisect_alpha(log_w_next, tau=resolved_tau)
            optimizer.state.clear()

        z_np = _sample_base_np(rng, n_batch, dim, flow.base_std, base_dist, base_df)
        z = torch.from_numpy(z_np)
        optimizer.zero_grad()

        theta, _ = flow(z)
        log_p, valid_oracle = oracle_fn.apply(theta)
        log_q0 = flow.log_q0(theta)
        log_q_path = flow.log_prob_detached_params(theta)

        valid_mask = valid_oracle & torch.isfinite(log_q0) & torch.isfinite(log_q_path)
        n_valid = int(valid_mask.sum().item())

        batches_attempted += 1
        alphas_seen.append(alpha)

        if n_valid == 0:
            n_skipped_batches += 1
            continue

        log_p_v = log_p[valid_mask]
        log_q0_v = log_q0[valid_mask]
        log_q_path_v = log_q_path[valid_mask]
        log_p_star_v = (1.0 - beta) * log_q0_v + beta * log_p_v
        log_w_valid = log_p_star_v - log_q_path_v

        # Self-normalized importance weights r_k(alpha) over valid entries only (detached).
        with torch.no_grad():
            if alpha <= 0.0:
                r_w = torch.full((n_valid,), 1.0 / n_valid, dtype=torch.float64)
                step_ess_ratio = 1.0
            else:
                r_w = torch.softmax(alpha * log_w_valid.detach(), dim=0)
                step_ess_ratio = 1.0 / float(torch.sum(r_w * r_w).item()) / float(n_valid)

            prev_valid_lp_t = log_p_v.detach()
            prev_valid_lq0_t = log_q0_v.detach()
            prev_valid_lqp_t = log_q_path_v.detach()

        loss = -torch.sum(r_w * log_w_valid)
        if not torch.isfinite(loss):
            n_skipped_batches += 1
            continue

        loss.backward()
        grads_finite = all(
            torch.all(torch.isfinite(p.grad)).item()
            for p in flow.parameters()
            if p.grad is not None
        )
        if not grads_finite:
            optimizer.zero_grad()
            n_skipped_batches += 1
            continue

        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=10.0)
        param_backup = [p.detach().clone() for p in flow.parameters()]
        optimizer.step()
        params_finite = all(torch.all(torch.isfinite(p)).item() for p in flow.parameters())
        if not params_finite:
            with torch.no_grad():
                for p, old in zip(flow.parameters(), param_backup):
                    p.copy_(old)
            optimizer.state.clear()
            n_skipped_batches += 1
            continue

        optimizer_steps_done += 1
        last_ess_ratio = step_ess_ratio
        last_beta_used = beta
        if beta >= 1.0:
            terminal_beta_steps += 1

    # Post-training draw generation & optional frozen-flow correction.
    log_weights_out: np.ndarray | None = None
    imh_accept_rate: float | None = None
    snis_ess_ratio: float | None = None
    correction_failed = False

    if correction == "none":
        with torch.no_grad():
            z_out_np = _sample_base_np(rng, n_draws_int, dim, flow.base_std, base_dist, base_df)
            z_out = torch.from_numpy(z_out_np)
            draws_t, _ = flow(z_out)
            draws = draws_t.cpu().numpy()
    elif correction == "snis":
        n_snis = min(post_evals, max(0, max_evals_int - n_grad - n_density))
        chunk_size = max(1, min(n_snis, max(64, resolved_batch_size))) if n_snis > 0 else 1
        draws_chunks: list[np.ndarray] = []
        lw_chunks: list[np.ndarray] = []
        n_done = 0
        while n_done < n_snis:
            if time.perf_counter() - t0 >= corr_deadline:
                break
            k_chunk = min(chunk_size, n_snis - n_done)
            with torch.no_grad():
                z_chunk_np = _sample_base_np(rng, k_chunk, dim, flow.base_std, base_dist, base_df)
                z_chunk = torch.from_numpy(z_chunk_np)
                draws_t, log_det_t = flow(z_chunk)
                log_q_np = (flow.log_q0(z_chunk) - log_det_t).cpu().numpy()
                draws_chunk = draws_t.cpu().numpy()
            lp_chunk, valid_chunk = _eval_density_batch(draws_chunk)
            lw_chunk = np.where(valid_chunk & np.isfinite(log_q_np), lp_chunk - log_q_np, -np.inf)
            draws_chunks.append(draws_chunk)
            lw_chunks.append(lw_chunk)
            n_done += k_chunk

        if n_done == 0:
            correction_failed = True
            snis_ess_ratio = 0.0
            with torch.no_grad():
                z_out_np = _sample_base_np(rng, n_draws_int, dim, flow.base_std, base_dist, base_df)
                draws_t, _ = flow(torch.from_numpy(z_out_np))
                draws = draws_t.cpu().numpy()
        else:
            draws = np.concatenate(draws_chunks, axis=0)
            lw = np.concatenate(lw_chunks, axis=0)
            log_weights_out = lw
            valid_lw = lw[np.isfinite(lw)]
            if valid_lw.size > 0:
                snis_ess_ratio = math.exp(_log_ess_from_log_w(valid_lw, 1.0)) / float(n_done)
            else:
                snis_ess_ratio = 0.0
                correction_failed = True
    else:  # correction == "imh"
        n_imh = min(post_evals, max(0, max_evals_int - n_grad - n_density))
        chunk_size = max(1, min(n_imh, max(64, resolved_batch_size))) if n_imh > 0 else 1
        prop_chunks: list[np.ndarray] = []
        lw_chunks_imh: list[np.ndarray] = []
        n_done = 0
        while n_done < n_imh:
            if time.perf_counter() - t0 >= corr_deadline:
                break
            k_chunk = min(chunk_size, n_imh - n_done)
            with torch.no_grad():
                z_chunk_np = _sample_base_np(rng, k_chunk, dim, flow.base_std, base_dist, base_df)
                z_chunk = torch.from_numpy(z_chunk_np)
                prop_t, log_det_t = flow(z_chunk)
                log_q_prop = (flow.log_q0(z_chunk) - log_det_t).cpu().numpy()
                prop_chunk = prop_t.cpu().numpy()
            lp_chunk, valid_chunk = _eval_density_batch(prop_chunk)
            lw_chunk = np.where(valid_chunk & np.isfinite(log_q_prop), lp_chunk - log_q_prop, -np.inf)
            prop_chunks.append(prop_chunk)
            lw_chunks_imh.append(lw_chunk)
            n_done += k_chunk

        if n_done == 0:
            correction_failed = True
            imh_accept_rate = 0.0
            with torch.no_grad():
                z_out_np = _sample_base_np(rng, n_draws_int, dim, flow.base_std, base_dist, base_df)
                draws_t, _ = flow(torch.from_numpy(z_out_np))
                draws = draws_t.cpu().numpy()
        else:
            prop_np = np.concatenate(prop_chunks, axis=0)
            lw_prop = np.concatenate(lw_chunks_imh, axis=0)
            valid_indices = np.flatnonzero(np.isfinite(lw_prop))
            if valid_indices.size == 0:
                correction_failed = True
                imh_accept_rate = 0.0
                draws = prop_np
            else:
                # Start strictly after the first valid proposal; never replay earlier
                # invalid draws or compare the initial proposal against itself.
                start_idx = int(valid_indices[0])
                curr_x = prop_np[start_idx].copy()
                curr_lw = float(lw_prop[start_idx])
                n_chain = n_done - start_idx
                chain = np.empty((n_chain, dim), dtype=np.float64)
                chain[0] = curr_x
                n_accept = 0
                n_transitions = n_chain - 1
                if n_transitions < 1:
                    correction_failed = True
                    imh_accept_rate = 0.0
                else:
                    log_u = np.log(rng.uniform(0.0, 1.0, size=n_transitions))
                    for step in range(n_transitions):
                        k = start_idx + 1 + step
                        cand_lw = float(lw_prop[k])
                        if math.isfinite(cand_lw) and log_u[step] < (cand_lw - curr_lw):
                            curr_x = prop_np[k].copy()
                            curr_lw = cand_lw
                            n_accept += 1
                        chain[step + 1] = curr_x
                    imh_accept_rate = float(n_accept) / float(n_transitions)
                draws = chain

    reached_beta_one = bool(terminal_beta_steps > 0)
    if correction_failed:
        status = "failed_correction"
    elif optimizer_steps_done == 0:
        status = "failed_training"
    elif not reached_beta_one:
        status = "incomplete_anneal"
    else:
        status = "ok"

    diagnostics: dict[str, Any] = {
        "status": status,
        "preset": preset,
        "base_dist": base_dist,
        "base_df": base_df if base_dist == "student_t" else None,
        "correction": correction,
        "n_grad": n_grad,
        "n_density": n_density,
        "batch_calls": batch_calls,
        "n_invalid_evals": n_invalid_evals,
        "n_skipped_batches": n_skipped_batches,
        "beta_0": beta0,
        "beta0_ess_met": beta0_ess_met,
        "final_beta": beta,
        "last_beta_used": last_beta_used,
        "terminal_beta_steps": terminal_beta_steps,
        "reached_beta_one": reached_beta_one,
        "final_alpha": alpha,
        "mean_alpha": float(np.mean(alphas_seen)) if alphas_seen else alpha,
        "final_ess_ratio": last_ess_ratio,
        "batches_attempted": batches_attempted,
        "optimizer_steps_done": optimizer_steps_done,
        "steps_done": batches_attempted,
        "t_max": t_max,
        "t_int": stage_interval,
        "n_stages": n_stages,
        "imh_accept_rate": imh_accept_rate,
        "snis_ess_ratio": snis_ess_ratio,
    }
    return draws, log_weights_out, diagnostics


def approximate(
    oracle: Any,
    budget: Any,
    rng: np.random.Generator,
    *,
    preset: str = "budget_matched",
    correction: str = "none",
    base_dist: str = "gaussian",
    base_df: float = 3.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """apin worker entrypoint for `apin-broker` / `v3_worker`."""
    n_draws = int(getattr(budget, "max_draws", 1000))
    max_evals = int(getattr(budget, "max_evaluations", 60_000))
    max_seconds = float(getattr(budget, "max_seconds", 20.0))
    batch_fn = getattr(oracle, "log_density_gradient_batch", None)
    logp_fn = getattr(oracle, "log_density", None)
    logp_batch_fn = getattr(oracle, "log_density_batch", None)
    draws, lw, diag = run_ada_renyi_nf(
        oracle.dim,
        oracle.log_density_gradient,
        logp_grad_batch=batch_fn,
        logp=logp_fn,
        logp_batch=logp_batch_fn,
        n_draws=n_draws,
        max_evals=max_evals,
        max_seconds=max_seconds,
        preset=preset,
        correction=correction,
        base_dist=base_dist,
        base_df=base_df,
        rng=rng,
    )
    if diag["status"] in ("failed_training", "failed_correction") or not np.all(np.isfinite(draws)):
        raise RuntimeError(
            f"ada_renyi_nf failed with status={diag['status']!r} "
            f"(optimizer_steps_done={diag['optimizer_steps_done']}, "
            f"n_invalid_evals={diag['n_invalid_evals']}, "
            f"correction={diag['correction']!r})"
        )
    return draws, lw
