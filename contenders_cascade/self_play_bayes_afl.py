"""Upgraded Paper 03 Bayes-AFL: self-play hardening harness (CASCADE_DESIGN.md §2 item 2).

Reuses the constructive pushforward-diffeomorphism ASTs, red-hygiene checks, structured
mutations, and the exact-truth metric from `papers/03-bayes-afl/code/python/bayes_afl.py`
by import only (Paper 03 is never edited). It adds the three Council-mandated upgrades:

1. Independent, strictly stronger oracle gate.
   A program enters any pool only if `IndependentOracle` (its own multi-start L-BFGS,
   Laplace mixture proposal, adaptive tempered SMC with independent-MH + fixed-chart RWM
   mutations; it calls no Paper 03 solver and no code of the solver under test) reaches
   e_true <= TAU_ORC = 0.15 against exact i.i.d. draws. Failures are scored at
   TAU_ERR = 0.25 > TAU_ORC, so every counted failure sits on a target a different,
   independent algorithm provably solved with margin.
2. Overdispersed initialization.
   `overdispersed_inits` is the only init path used by the harness's MCMC arms and is
   exported for plugged solvers, so R_hat compares chains that started wider than the
   posterior.
3. Silence-preserving delta shrinking.
   `silence_preserving_ddmin` (Zeller ddmin over warps, then mixture components, then
   intensity shrinking) accepts a candidate only if it stays hygienic, stays
   oracle-certified, and reproduces a SILENT failure (diag_clean and e_true >= 0.25) on
   2 independent replicate seeds that differ from the discovery seed.

Self-play: Gen-1 -> Gen-2 -> Gen-3 fuzz a Development Fuzzing Pool; between generations
`harden_fn(gen, solver_fn, findings)` returns the next solver (the identity by default;
for the Rust FFI wrapper the hardening happens out of band). Confirmed minimal failures
from earlier generations are replayed as a regression corpus. A Sequestered Final Test
Panel, built from an independent SeedSequence only AFTER hardening ends and screened
for hash-disjointness from everything the dev loop saw, is evaluated exactly ONCE.

Solver protocol (plug any sampler, e.g. the Rust `Numenomics Cascade` FFI):
    solver_fn(oracle, rng) -> (draws, log_weights, diag_clean, route_name, timed_out)
`oracle.eval_batch(x)` returns `(log_prob (N,), grad (N, d))`; `oracle.dim`;
`oracle.calls`. `log_weights` may be None (equal weights). Route names in
`REFUSAL_ROUTES` (or `draws is None`) count as refusals; names in `ESCALATION_ROUTES`
count as escalations.

Run the end-to-end self-test:  python contenders_cascade/self_play_bayes_afl.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

_APIN_ROOT = Path(__file__).resolve().parents[1]
_PAPERS_ROOT = Path(os.environ.get("PAPERS_ROOT", _APIN_ROOT.parent / "papers"))
_P03 = _PAPERS_ROOT / "03-bayes-afl" / "code" / "python"
if str(_P03) not in sys.path:
    sys.path.insert(0, str(_P03))

import bayes_afl as afl  # noqa: E402
from bayes_afl import (  # noqa: E402,F401  (re-exported AST vocabulary)
    CorrelatedLogisticSkewBlock,
    FunnelWarp,
    LocalGlobalHorseshoeWarp,
    MeteredOracle,
    MixBase,
    OrthogonalMix,
    PartiallyCenteredGroupFunnel,
    PlanarPinch,
    PushforwardProgram,
    RosenbrockShear,
    SinhArcsinh,
    check_grammar_bounds,
    check_red_hygiene,
    evaluate_against_exact,
    program_to_dict,
)

TAU_ORC = 0.15
TAU_ERR = 0.25
assert TAU_ORC < TAU_ERR

REFUSAL_ROUTES = frozenset({"refuse", "refusal", "refused", "abstain"})
ESCALATION_ROUTES = frozenset(
    {
        "smc",
        "tempered_smc",
        "temperedsmc",
        "mcmc",
        "nuts",
        "hmc",
        "flattened_nuts",
        "flattenednuts",
        "escalate",
        "escalated",
    }
)

SolverOutput = tuple[np.ndarray | None, np.ndarray | None, bool | None, str, bool]
SolverFn = Callable[[MeteredOracle, np.random.Generator], SolverOutput]
HardenFn = Callable[[int, SolverFn, list[dict[str, Any]]], SolverFn]


# ---------------------------------------------------------------------------
# Oracle access for the solver under test
# ---------------------------------------------------------------------------


class OracleBudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetedOracle(MeteredOracle):
    """Paper 03 `MeteredOracle` + hard evaluation budget (exceeding it == timeout)."""

    max_evals: int = 2_000_000

    def eval_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.calls + len(x2) > self.max_evals:
            raise OracleBudgetExceeded(f"oracle budget {self.max_evals} exceeded")
        return super().eval_batch(x2)


def program_key(prog: PushforwardProgram) -> str:
    """Hash ONLY the density-defining canonical AST (excluding `name`)."""
    ast = dict(program_to_dict(prog))
    ast.pop("name", None)
    blob = json.dumps(ast, sort_keys=True, default=float)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def describe_program(prog: PushforwardProgram) -> dict[str, Any]:
    return {
        "key": program_key(prog),
        "signature": prog.signature(),
        "dim": prog.dim,
        "n_components": prog.base.n_components,
        "ast_nodes": prog.ast_node_count(),
        "warp_intensity": round(prog.warp_intensity(), 4),
        "ast": program_to_dict(prog),
    }


# ---------------------------------------------------------------------------
# Upgrade 2: overdispersed initialization (shared by every MCMC arm)
# ---------------------------------------------------------------------------


def overdispersed_inits(rng: np.random.Generator, n: int, dim: int, scale: float = 3.0, df: float = 4.0) -> np.ndarray:
    """Heavy-tailed (Student-t, df=4) inits with scale 3: wider than any grammar-valid posterior
    bulk (base means |mu| <= 6, scales <= 5 before warps), so between-chain variance is honest."""
    z = rng.standard_normal((n, dim))
    return scale * z / np.sqrt(rng.chisquare(df, size=(n, 1)) / df)


# ---------------------------------------------------------------------------
# Upgrade 1: independent, strictly stronger oracle
# ---------------------------------------------------------------------------


class _DefensiveMixture:
    """log q for ``sum_k w_k t_df(mu_k, L_k L_k^T) + w_b N(mu_b, L_b L_b^T)``.

    Normalizing constants and inverse Cholesky factors are computed once; every call is
    one stacked ``(K, n, d)`` product instead of ``K + 1`` LU solves."""

    def __init__(self, mus: np.ndarray, chols: list[np.ndarray], w_chart: float, df: float,
                 broad_mu: np.ndarray, broad_chol: np.ndarray, w_broad: float) -> None:
        d = mus.shape[1]
        eye = np.eye(d)
        self.mus = mus
        self.df = df
        self.inv_t = np.stack([solve_triangular(c, eye, lower=True, check_finite=False).T for c in chols])
        c_t = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi)
        self.c_k = np.array([math.log(w_chart) + c_t - float(np.sum(np.log(np.diag(c)))) for c in chols])
        self.broad_mu = broad_mu
        self.broad_inv_t = solve_triangular(broad_chol, eye, lower=True, check_finite=False).T
        self.c_b = math.log(w_broad) - 0.5 * d * math.log(2 * math.pi) - float(np.sum(np.log(np.diag(broad_chol))))
        self.d = d

    def __call__(self, x: np.ndarray) -> np.ndarray:
        u = (x[None, :, :] - self.mus[:, None, :]) @ self.inv_t  # (K, n, d)
        r2 = np.sum(u * u, axis=2)
        terms = self.c_k[:, None] - 0.5 * (self.df + self.d) * np.log1p(r2 / self.df)
        ub = (x - self.broad_mu) @ self.broad_inv_t
        tb = self.c_b - 0.5 * np.sum(ub * ub, axis=1)
        return logsumexp(np.vstack([terms, tb[None, :]]), axis=0)


@dataclass
class IndependentOracle:
    """High-budget reference solver used ONLY to certify solvability (never shares code
    with the solver under test, nor with Paper 03's solvers)."""

    n_starts: int = 24
    n_particles: int = 2000
    cess: float = 0.7
    n_mut: int = 8
    max_temps: int = 120
    start_scale: float = 3.0
    tau_orc: float = TAU_ORC
    _cache: dict[str, tuple[bool, float]] = field(default_factory=dict)

    def solve(self, program: PushforwardProgram, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        d = program.dim
        fn = program.log_prob_and_grad_batch

        def lp1(x: np.ndarray) -> float:
            v = float(fn(x[None, :])[0][0])
            return v if np.isfinite(v) else -1e300

        def neg(x: np.ndarray) -> tuple[float, np.ndarray]:
            lp, g = fn(x[None, :])
            if not np.isfinite(lp[0]):
                return 1e300, np.zeros(d)
            return -float(lp[0]), -np.nan_to_num(g[0])

        # 1. multi-start L-BFGS-B from overdispersed starts
        modes, vals = [], []
        for x0 in overdispersed_inits(rng, self.n_starts, d, scale=self.start_scale):
            r = minimize(neg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
            if np.all(np.isfinite(r.x)) and r.fun < 1e299:
                modes.append(r.x)
                vals.append(-r.fun)
        if not modes:
            raise FloatingPointError("oracle found no finite mode")
        order = np.argsort(vals)[::-1]
        # 2. FD Hessians + Mahalanobis dedupe
        charts: list[tuple[np.ndarray, np.ndarray]] = []
        for i in order:
            m = modes[i]
            h = 1e-4 * (1.0 + np.abs(m))
            E = np.diag(h)
            _, gp = fn(m[None, :] + E)
            _, gm = fn(m[None, :] - E)
            H = -(gp - gm) / (2.0 * h[:, None])
            H = 0.5 * (H + H.T)
            lam, V = np.linalg.eigh(H)
            lam = np.clip(lam, 1e-2, 1e6)
            cov = (V / lam) @ V.T
            dup = False
            for mu_c, cov_c in charts:
                diff = m - mu_c
                if float(diff @ np.linalg.solve(cov_c, diff)) < 9.0:
                    dup = True
                    break
            if not dup:
                charts.append((m, cov))
            if len(charts) >= 8:
                break
        # 3. defensive proposal: t_4 per chart (cov x 2.25) + broad Gaussian over all charts
        mus = np.array([c[0] for c in charts])
        chols = [np.linalg.cholesky(2.25 * c[1] + 1e-10 * np.eye(d)) for c in charts]
        spread = np.cov(mus.T).reshape(d, d) if len(charts) > 1 else np.zeros((d, d))
        broad_cov = 4.0 * (spread + np.mean([c[1] for c in charts], axis=0)) + 1e-6 * np.eye(d)
        broad_chol = np.linalg.cholesky(broad_cov)
        broad_mu = mus.mean(axis=0)
        K = len(charts)
        w_chart = 0.75 / K

        logq = _DefensiveMixture(mus, chols, w_chart, 4.0, broad_mu, broad_chol, 0.25)

        def sample_q(n: int) -> np.ndarray:
            which = rng.choice(K + 1, size=n, p=[w_chart] * K + [0.25])
            out = np.empty((n, d))
            for k in range(K + 1):
                m = which == k
                nk = int(m.sum())
                if nk == 0:
                    continue
                z = rng.standard_normal((nk, d))
                if k < K:
                    z = z / np.sqrt(rng.chisquare(4.0, size=(nk, 1)) / 4.0)
                    out[m] = mus[k] + z @ chols[k].T
                else:
                    out[m] = broad_mu + z @ broad_chol.T
            return out

        def lp_batch(x: np.ndarray) -> np.ndarray:
            v = fn(x)[0]
            return np.where(np.isfinite(v), v, -np.inf)

        # 4. adaptive tempered SMC  pi_b ~ q^(1-b) p^b
        N = self.n_particles
        x = sample_q(N)
        lp, lq = lp_batch(x), logq(x)
        beta = 0.0
        rw_scale = np.full(K, 2.38 / math.sqrt(d))
        for _ in range(self.max_temps):
            delta = np.where(np.isfinite(lp), lp - lq, -np.inf)
            # -inf rows carry zero weight at every positive increment: the bisection only
            # needs the finite ones (N stays the full population size)
            delta_f = delta[np.isfinite(delta)]

            def cess_of(db: float, delta_f: np.ndarray = delta_f) -> float:
                if delta_f.size == 0:
                    return math.nan  # zero mass: never meets the CESS target (as before)
                a = db * delta_f
                a = a - np.max(a)
                w = np.exp(a)
                return float(w.sum() ** 2 / (N * np.sum(w * w)))

            if cess_of(1.0 - beta) >= self.cess:
                nb = 1.0
            else:
                lo, hi = 0.0, 1.0 - beta
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if cess_of(mid) >= self.cess else (lo, mid)
                    if hi - lo <= 1e-12:
                        break
                nb = beta + max(lo, 1e-5)
            a = (nb - beta) * delta
            w = np.exp(a - logsumexp(a))
            idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(N)) / N), N - 1)
            x, lp, lq = x[idx], lp[idx], lq[idx]
            beta = nb
            for _m in range(self.n_mut):
                # (a) independent MH from q (pi_b-invariant; jumps between basins)
                y = sample_q(N)
                lpy, lqy = lp_batch(y), logq(y)
                log_a = ((1 - beta) * lqy + beta * lpy - lqy) - ((1 - beta) * lq + beta * lp - lq)
                acc = np.log(rng.random(N)) < np.where(np.isfinite(log_a), log_a, -np.inf)
                x[acc], lp[acc], lq[acc] = y[acc], lpy[acc], lqy[acc]
                # (b) RWM with a FIXED chart covariance chosen uniformly (state-independent)
                k = int(rng.integers(K))
                y = x + rw_scale[k] * rng.standard_normal((N, d)) @ chols[k].T / 1.5
                lpy, lqy = lp_batch(y), logq(y)
                log_a = ((1 - beta) * lqy + beta * lpy) - ((1 - beta) * lq + beta * lp)
                acc = np.log(rng.random(N)) < np.where(np.isfinite(log_a), log_a, -np.inf)
                x[acc], lp[acc], lq[acc] = y[acc], lpy[acc], lqy[acc]
                rw_scale[k] *= math.exp(float(np.mean(acc)) - 0.3)
            if beta >= 1.0:
                break
        return x

    def certify(self, program: PushforwardProgram, seed: int) -> tuple[bool, float]:
        key = program_key(program)
        if key not in self._cache:
            try:
                draws = self.solve(program, seed)
                e = float(evaluate_against_exact(program, draws, np.zeros(len(draws)), seed=seed)["e_true"])
            except Exception:
                e = float("inf")
            self._cache[key] = (bool(e <= self.tau_orc), e)
        return self._cache[key]


# ---------------------------------------------------------------------------
# Running and classifying one solver execution
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    outcome: str  # strict_pass | false_alarm | flagged_fail | false_pass | unassessed_pass | unassessed_fail | refusal | timeout | crash
    e_true: float
    diag_clean: bool | None
    route: str
    escalated: bool
    evals: int
    wall_s: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "e_true": None if not np.isfinite(self.e_true) else round(self.e_true, 4),
            "diag_clean": self.diag_clean,
            "route": self.route,
            "escalated": self.escalated,
            "evals": self.evals,
            "wall_s": round(self.wall_s, 3),
            "error": self.error,
        }


def run_solver(
    solver_fn: SolverFn,
    program: PushforwardProgram,
    seed: int,
    *,
    max_evals: int = 2_000_000,
    max_seconds: float = 60.0,
    tau_err: float = TAU_ERR,
) -> RunRecord:
    oracle = BudgetedOracle(dim=program.dim, fn=program.log_prob_and_grad_batch, max_evals=max_evals)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    try:
        draws, log_w, clean, route, timed_out = solver_fn(oracle, rng)
    except OracleBudgetExceeded as exc:
        return RunRecord("timeout", math.inf, False, "budget", False, oracle.calls, time.perf_counter() - t0, str(exc))
    except Exception as exc:  # a crash is reported, never silently dropped
        return RunRecord("crash", math.inf, False, "crash", False, oracle.calls, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}")
    wall = time.perf_counter() - t0
    route = str(route)
    escalated = route.lower() in ESCALATION_ROUTES or route.lower().startswith("escalat")
    clean_opt: bool | None = None if clean is None else bool(clean)
    if timed_out or wall > max_seconds:
        return RunRecord("timeout", math.inf, clean_opt, route, escalated, oracle.calls, wall)
    if draws is None or route.lower() in REFUSAL_ROUTES:
        return RunRecord("refusal", math.inf, clean_opt, route, escalated, oracle.calls, wall)
    try:
        draws = np.asarray(draws, dtype=np.float64)
    except Exception as exc:
        return RunRecord("crash", math.inf, False, route, escalated, oracle.calls, wall, f"invalid_draws: {exc}")
    if draws.ndim != 2 or draws.shape[0] == 0 or draws.shape[1] != program.dim or not np.all(np.isfinite(draws)):
        return RunRecord(
            "crash",
            math.inf,
            False,
            route,
            escalated,
            oracle.calls,
            wall,
            f"invalid_draws: expected non-empty finite (N, {program.dim}) array, got shape={draws.shape}",
        )
    if log_w is None:
        lw = np.zeros(draws.shape[0], dtype=np.float64)
    else:
        try:
            lw = np.asarray(log_w, dtype=np.float64)
        except Exception as exc:
            return RunRecord("crash", math.inf, False, route, escalated, oracle.calls, wall, f"invalid_weights: {exc}")
        if (
            lw.ndim != 1
            or lw.shape[0] != draws.shape[0]
            or np.any(np.isnan(lw))
            or np.any(np.isposinf(lw))
            or not np.any(np.isfinite(lw))
        ):
            return RunRecord(
                "crash",
                math.inf,
                False,
                route,
                escalated,
                oracle.calls,
                wall,
                f"invalid_weights: expected 1D aligned weights of length {draws.shape[0]} with finite entries, got shape={lw.shape}",
            )
        fin_mask = np.isfinite(lw)
        if not np.all(fin_mask):
            draws = draws[fin_mask]
            lw = lw[fin_mask]
    if draws.shape[0] < 2:
        return RunRecord(
            "crash",
            math.inf,
            False,
            route,
            escalated,
            oracle.calls,
            wall,
            f"insufficient_positive_weight_draws: expected >= 2 finite-weight draws, got {draws.shape[0]}",
        )
    e = float(evaluate_against_exact(program, draws, lw, seed=seed % (2**31))["e_true"])
    high = (not np.isfinite(e)) or e >= tau_err
    if clean_opt is None:
        outcome = "unassessed_fail" if high else "unassessed_pass"
    else:
        outcome = {
            (True, False): "strict_pass",
            (False, False): "false_alarm",
            (False, True): "flagged_fail",
            (True, True): "false_pass",
        }[(clean_opt, high)]
    return RunRecord(outcome, e, clean_opt, route, escalated, oracle.calls, wall)


# ---------------------------------------------------------------------------
# Upgrade 3: silence-preserving delta shrinking (verified on 2 replicate seeds)
# ---------------------------------------------------------------------------


class SilenceTester:
    """Memoized predicate: hygienic AND oracle-certified AND silent failure on every replicate seed."""

    def __init__(self, solver_fn: SolverFn, oracle: IndependentOracle, replicate_seeds: Sequence[int],
                 oracle_seed: int, hygiene_seed: int, run_kw: dict[str, Any],
                 seen_keys: set[str] | None = None) -> None:
        self.solver_fn = solver_fn
        self.oracle = oracle
        self.seeds = tuple(int(s) for s in replicate_seeds)
        self.oracle_seed = oracle_seed
        self.hygiene_seed = hygiene_seed
        self.run_kw = run_kw
        self.seen_keys = seen_keys
        self.cache: dict[str, tuple[bool, list[RunRecord], float]] = {}
        self.tests = 0

    def __call__(self, prog: PushforwardProgram) -> bool:
        return self.evaluate(prog)[0]

    def evaluate(self, prog: PushforwardProgram) -> tuple[bool, list[RunRecord], float]:
        key = program_key(prog)
        if self.seen_keys is not None:
            self.seen_keys.add(key)
        if key in self.cache:
            return self.cache[key]
        self.tests += 1
        ok_b, _ = check_grammar_bounds(prog)
        res: tuple[bool, list[RunRecord], float]
        if not ok_b:
            res = (False, [], math.inf)
        else:
            ok_h, _, _ = check_red_hygiene(prog, np.random.default_rng(self.hygiene_seed))
            if not ok_h:
                res = (False, [], math.inf)
            else:
                ok_o, e_o = self.oracle.certify(prog, self.oracle_seed)
                if not ok_o:
                    res = (False, [], e_o)
                else:
                    recs = []
                    silent = True
                    for s in self.seeds:  # short-circuit: both replicates must stay silent
                        r = run_solver(self.solver_fn, prog, s, **self.run_kw)
                        recs.append(r)
                        if r.outcome != "false_pass":
                            silent = False
                            break
                    res = (silent, recs, e_o)
        self.cache[key] = res
        return res


def _ddmin(items: list[Any], test: Callable[[list[Any]], bool]) -> list[Any]:
    """Zeller ddmin over an ordered list; `test(subset)` is True while the failure persists."""
    if len(items) >= 1 and test([]):
        return []
    n = 2
    while len(items) >= 2:
        size = math.ceil(len(items) / n)
        chunks = [items[i : i + size] for i in range(0, len(items), size)]
        reduced = False
        for c in chunks:
            if len(c) < len(items) and test(c):
                items, n, reduced = c, 2, True
                break
        if not reduced:
            for i in range(len(chunks)):
                comp = [x for j, ch in enumerate(chunks) if j != i for x in ch]
                if len(comp) < len(items) and test(comp):
                    items, n, reduced = comp, max(n - 1, 2), True
                    break
        if not reduced:
            if n >= len(items):
                break
            n = min(len(items), 2 * n)
    return items


def silence_preserving_ddmin(program: PushforwardProgram, tester: SilenceTester) -> tuple[PushforwardProgram, dict[str, Any]]:
    """Shrink a confirmed silent failure while every accepted step re-verifies silence on 2 seeds."""
    cur = program
    steps: list[str] = []
    # 1. ddmin over the warp list (order preserved)
    warps = _ddmin(list(cur.warps), lambda ws: tester(replace(cur, warps=tuple(ws))))
    if len(warps) < len(cur.warps):
        steps.append(f"warps {len(cur.warps)}->{len(warps)}")
        cur = replace(cur, warps=tuple(warps))
    # 2. drop mixture components (renormalized weights)
    b = cur.base
    if b.n_components > 1:
        def with_comps(idx: list[int]) -> PushforwardProgram:
            w = b.weights[idx] / b.weights[idx].sum()
            nb = MixBase(kind=b.kind, weights=w, means=b.means[idx], scales=b.scales[idx], df=b.df)
            return replace(cur, base=nb)

        comps = _ddmin(list(range(b.n_components)), lambda idx: bool(idx) and tester(with_comps(list(idx))))
        if comps and len(comps) < b.n_components:
            steps.append(f"components {b.n_components}->{len(comps)}")
            cur = with_comps(comps)
    # 3. intensity shrinking toward identity (global, then per warp), until no progress
    for _round in range(4):
        progress = False
        for factor in (0.5, 0.75):
            cand = replace(cur, warps=tuple(afl._shrink_warp_toward_identity(w, factor) for w in cur.warps))
            if cur.warps and tester(cand):
                cur, progress = cand, True
                steps.append(f"all warps x{factor}")
                break
        for i in range(len(cur.warps)):
            ws = list(cur.warps)
            ws[i] = afl._shrink_warp_toward_identity(ws[i], 0.5)
            cand = replace(cur, warps=tuple(ws))
            if tester(cand):
                cur, progress = cand, True
                steps.append(f"warp[{i}] x0.5")
        if not progress:
            break
    ok, recs, e_o = tester.evaluate(cur)
    if not ok:  # defensive: the original is confirmed silent by construction
        cur = program
        ok, recs, e_o = tester.evaluate(cur)
    return cur, {
        "steps": steps,
        "tests": tester.tests,
        "verified_silent_on_seeds": list(tester.seeds) if ok else [],
        "replicates": [r.to_dict() for r in recs],
        "oracle_e_true": round(e_o, 4) if np.isfinite(e_o) else None,
        "nodes_before": program.ast_node_count(),
        "nodes_after": cur.ast_node_count(),
    }


# ---------------------------------------------------------------------------
# Self-play generations, dev pool, sequestered panel, ledger
# ---------------------------------------------------------------------------


@dataclass
class SelfPlayConfig:
    dim: int = 4
    n_generations: int = 3
    execs_per_generation: int = 24
    n_seed_programs: int = 6
    final_panel_size: int = 16
    include_hierarchical: bool = True
    dev_seed: int = 20261207
    panel_seed: int = 77_000_003  # independent entropy; panel is never built before the end
    max_evals: int = 2_000_000
    max_seconds: float = 60.0
    max_findings_per_generation: int = 4
    tau_err: float = TAU_ERR


_COUNT_KEYS = (
    "strict_pass",
    "false_alarm",
    "flagged_fail",
    "false_pass",
    "unassessed_pass",
    "unassessed_fail",
    "refusal",
    "timeout",
    "crash",
)


def _empty_counts() -> dict[str, int]:
    c = {k: 0 for k in _COUNT_KEYS}
    c.update(escalations=0, silent_failures=0, unconfirmed_false_passes=0, executions=0)
    return c


def _summarize(counts: dict[str, int]) -> dict[str, Any]:
    n = max(counts["executions"], 1)
    return {
        "executions": counts["executions"],
        "silent_failures": counts["silent_failures"],
        "false_passes": counts["false_pass"],
        "unconfirmed_false_passes": counts["unconfirmed_false_passes"],
        "escalations": counts["escalations"],
        "refusals": counts["refusal"],
        "timeouts": counts["timeout"],
        "crashes": counts["crash"],
        "strict_passes": counts["strict_pass"],
        "false_alarms": counts["false_alarm"],
        "flagged_fails": counts["flagged_fail"],
        "unassessed_passes": counts["unassessed_pass"],
        "unassessed_fails": counts["unassessed_fail"],
        "rates": {
            "silent_failure": round(counts["silent_failures"] / n, 4),
            "false_pass": round(counts["false_pass"] / n, 4),
            "escalation": round(counts["escalations"] / n, 4),
            "refusal": round(counts["refusal"] / n, 4),
            "timeout": round(counts["timeout"] / n, 4),
        },
    }


class SelfPlayHarness:
    """Gen-1 -> Gen-2 -> Gen-3 self-play on a dev pool, then ONE sequestered panel evaluation."""

    def __init__(self, solver_fn: SolverFn, *, harden_fn: HardenFn | None = None,
                 config: SelfPlayConfig | None = None, oracle: IndependentOracle | None = None,
                 log: Callable[[str], None] = print) -> None:
        self.solver_fn = solver_fn
        self.harden_fn = harden_fn or (lambda gen, fn, findings: fn)
        self.cfg = config or SelfPlayConfig()
        self.oracle = oracle or IndependentOracle()
        self.log = log
        root = np.random.SeedSequence(self.cfg.dev_seed)
        self._dev_ss, self._confirm_ss, self._oracle_ss = root.spawn(3)
        self._seen_keys: set[str] = set()
        self._panel_done = False
        self.regression_corpus: list[PushforwardProgram] = []
        self.ledger: dict[str, Any] = {
            "schema": "bayes-afl-selfplay/v1",
            "tau_orc": self.oracle.tau_orc,
            "tau_err": self.cfg.tau_err,
            "replicate_seeds_per_finding": 2,
            "config": {k: v for k, v in vars(self.cfg).items()},
            "generations": [],
            "final_panel": None,
        }

    # -- helpers -------------------------------------------------------------
    def _run_kw(self) -> dict[str, Any]:
        return {"max_evals": self.cfg.max_evals, "max_seconds": self.cfg.max_seconds, "tau_err": self.cfg.tau_err}

    def _oracle_seed(self, prog: PushforwardProgram) -> int:
        return int(int(program_key(prog), 16) % (2**31)) ^ int(self._oracle_ss.generate_state(1)[0] % (2**31))

    def _admit(self, prog: PushforwardProgram, rng: np.random.Generator) -> tuple[bool, str, float]:
        ok_b, why = check_grammar_bounds(prog)
        if not ok_b:
            return False, f"grammar:{why}", math.inf
        ok_h, why, _ = check_red_hygiene(prog, rng)
        if not ok_h:
            return False, f"hygiene:{why}", math.inf
        ok_o, e_o = self.oracle.certify(prog, self._oracle_seed(prog))
        return (ok_o, "ok" if ok_o else "oracle_uncertified", e_o)

    def _branch(self, prog: PushforwardProgram, rec: RunRecord) -> tuple[Any, ...]:
        return (rec.route, rec.diag_clean, rec.outcome, prog.base.kind, prog.base.n_components > 1, prog.primary_warp_name())

    def _initial_pool(self, rng: np.random.Generator) -> list[PushforwardProgram]:
        d = self.cfg.dim
        progs = afl.make_initial_seeds(rng, dim=d) + afl.make_redteam_seeds(rng, dim=d)
        if self.cfg.include_hierarchical and d >= 4:
            progs += afl.make_hierarchical_seeds(rng, dim=d)
        i = 0
        while len(progs) < self.cfg.n_seed_programs + 4:
            progs.append(afl.random_program(rng, 1000 + i, dim=d, include_hierarchical=self.cfg.include_hierarchical))
            i += 1
        return progs

    def _confirm_and_shrink(self, solver_fn: SolverFn, prog: PushforwardProgram, disc_rec: RunRecord,
                            gen: int, idx: int) -> dict[str, Any] | None:
        ss = np.random.SeedSequence(entropy=self._confirm_ss.entropy, spawn_key=(gen, idx))
        reps = [int(s % (2**31)) for s in ss.generate_state(2)]
        tester = SilenceTester(solver_fn, self.oracle, reps, self._oracle_seed(prog), hygiene_seed=reps[0] ^ 0x5EED,
                               run_kw=self._run_kw(), seen_keys=self._seen_keys)
        ok, recs, e_o = tester.evaluate(prog)
        if not ok:
            return None
        shrunk, info = silence_preserving_ddmin(prog, tester)
        self._seen_keys.add(program_key(shrunk))
        return {
            "generation": gen,
            "discovery": disc_rec.to_dict(),
            "replicate_seeds": reps,
            "original": describe_program(prog),
            "minimal": describe_program(shrunk),
            "shrink": info,
        }

    def _execute(self, solver_fn: SolverFn, prog: PushforwardProgram, seed: int, counts: dict[str, int]) -> RunRecord:
        rec = run_solver(solver_fn, prog, seed, **self._run_kw())
        counts["executions"] += 1
        counts[rec.outcome] += 1
        counts["escalations"] += int(rec.escalated)
        return rec

    # -- generations ---------------------------------------------------------
    def run_generation(self, gen: int, solver_fn: SolverFn) -> dict[str, Any]:
        cfg = self.cfg
        rng = np.random.default_rng(np.random.SeedSequence(entropy=self._dev_ss.entropy, spawn_key=(gen,)))
        t0 = time.perf_counter()
        counts = _empty_counts()
        rejected: dict[str, int] = {}
        regression = []
        # (a) regression replay of earlier minimal failures with the hardened solver
        for prog in self.regression_corpus:
            rec = run_solver(solver_fn, prog, int(rng.integers(2**31)), **self._run_kw())
            regression.append({"key": program_key(prog), **rec.to_dict(), "fixed": rec.outcome != "false_pass"})
        # (b) seed corpus (dev pool), oracle-gated
        corpus: list[dict[str, Any]] = []
        branch_hits: dict[tuple[Any, ...], int] = {}
        sig_hits: dict[str, int] = {}
        findings: list[dict[str, Any]] = []
        candidates = self._initial_pool(rng) + list(self.regression_corpus)

        def consider(prog: PushforwardProgram) -> None:
            key = program_key(prog)
            self._seen_keys.add(key)
            ok, why, e_o = self._admit(prog, rng)
            if not ok:
                rejected[why.split(":")[0]] = rejected.get(why.split(":")[0], 0) + 1
                return
            seed = int(rng.integers(2**31))
            rec = self._execute(solver_fn, prog, seed, counts)
            br = self._branch(prog, rec)
            new_branch = br not in branch_hits
            branch_hits[br] = branch_hits.get(br, 0) + 1
            sig_hits[prog.signature()] = sig_hits.get(prog.signature(), 0) + 1
            margin = max(rec.e_true - 0.10, 0.0) * (1.0 if rec.diag_clean is True else 0.2) if np.isfinite(rec.e_true) else 0.0
            entry = {"program": prog, "branch": br, "fitness": margin, "silent_margin": margin, "oracle_ok": True}
            if new_branch or rec.outcome == "false_pass" or len(corpus) < cfg.n_seed_programs:
                corpus.append(entry)
            if rec.outcome == "false_pass":
                if len(findings) < cfg.max_findings_per_generation and key not in {f["original"]["key"] for f in findings}:
                    f = self._confirm_and_shrink(solver_fn, prog, rec, gen, len(findings))
                    if f is None:
                        counts["unconfirmed_false_passes"] += 1
                    else:
                        counts["silent_failures"] += 1
                        findings.append(f)
                        self.log(f"  [gen {gen}] confirmed silent failure {f['original']['signature']} "
                                 f"-> minimal {f['minimal']['signature']} ({f['shrink']['nodes_before']}->{f['shrink']['nodes_after']} nodes)")

        for p in candidates:
            consider(p)
        # (c) energy-scheduled mutation fuzzing
        for i in range(cfg.execs_per_generation):
            if not corpus:
                break
            energies = np.array([afl.corpus_seed_energy(e, branch_hits, sig_hits) for e in corpus])
            parent = corpus[int(rng.choice(len(corpus), p=energies / energies.sum()))]["program"]
            child = afl.mutate_program(parent, rng, idx=gen * 10_000 + i, include_hierarchical=cfg.include_hierarchical)
            consider(child)
        for f in findings:
            self.regression_corpus.append(afl.program_from_dict(f["minimal"]["ast"]))
        out = {
            "generation": gen,
            "pool": "development",
            "wall_s": round(time.perf_counter() - t0, 2),
            **_summarize(counts),
            "rejected_before_execution": rejected,
            "coverage_branches": len(branch_hits),
            "regression_replay": regression,
            "findings": findings,
        }
        self.log(f"[gen {gen}] execs={counts['executions']} silent={counts['silent_failures']} "
                 f"false_pass={counts['false_pass']} esc={counts['escalations']} refusals={counts['refusal']} "
                 f"timeouts={counts['timeout']} rejected={rejected} branches={len(branch_hits)} "
                 f"regressions_fixed={sum(r['fixed'] for r in regression)}/{len(regression)}")
        return out

    # -- sequestered final panel --------------------------------------------
    def _build_final_panel(self) -> list[tuple[PushforwardProgram, float]]:
        """Built only now, from independent entropy, screened against every dev-pool key."""
        rng = np.random.default_rng(np.random.SeedSequence(self.cfg.panel_seed))
        panel: list[tuple[PushforwardProgram, float]] = []
        panel_seen: set[str] = set()
        tries = 0
        while len(panel) < self.cfg.final_panel_size and tries < 20 * self.cfg.final_panel_size:
            tries += 1
            r = rng.random()
            if r < 0.6:
                prog = afl.random_program(rng, 90_000 + tries, dim=self.cfg.dim, include_hierarchical=self.cfg.include_hierarchical)
            else:
                base = (afl.make_initial_seeds(rng, dim=self.cfg.dim) + afl.make_redteam_seeds(rng, dim=self.cfg.dim))[int(rng.integers(4))]
                prog = afl.mutate_program(base, rng, idx=95_000 + tries, include_hierarchical=self.cfg.include_hierarchical)
            key = program_key(prog)
            if key in self._seen_keys or key in panel_seen:
                continue
            ok, _, e_o = self._admit(prog, rng)
            if ok:
                panel_seen.add(key)
                panel.append((prog, e_o))
        return panel

    def evaluate_final_panel(self, solver_fn: SolverFn) -> dict[str, Any]:
        if self._panel_done:
            raise RuntimeError("sequestered final panel may be evaluated exactly once")
        self._panel_done = True
        t0 = time.perf_counter()
        panel = self._build_final_panel()
        counts = _empty_counts()
        rows = []
        rng = np.random.default_rng(np.random.SeedSequence(self.cfg.panel_seed).spawn(1)[0])
        for i, (prog, e_o) in enumerate(panel):
            rec = self._execute(solver_fn, prog, int(rng.integers(2**31)), counts)
            row = {"program": describe_program(prog) | {"ast": None}, "oracle_e_true": round(e_o, 4), **rec.to_dict()}
            if rec.outcome == "false_pass":
                ss = np.random.SeedSequence(entropy=self.cfg.panel_seed, spawn_key=(999, i))
                reps = [int(s % (2**31)) for s in ss.generate_state(2)]
                rr = [run_solver(solver_fn, prog, s, **self._run_kw()) for s in reps]
                confirmed = all(r.outcome == "false_pass" for r in rr)
                counts["silent_failures" if confirmed else "unconfirmed_false_passes"] += 1
                row["replicates"] = [r.to_dict() for r in rr]
                row["confirmed_silent"] = confirmed
                if confirmed:
                    row["program"]["ast"] = program_to_dict(prog)
            rows.append(row)
        return {
            "pool": "sequestered_final_panel",
            "evaluated_once": True,
            "panel_size": len(panel),
            "panel_seed": self.cfg.panel_seed,
            "disjoint_from_dev_keys": True,
            "wall_s": round(time.perf_counter() - t0, 2),
            **_summarize(counts),
            "rows": rows,
        }

    def run(self) -> dict[str, Any]:
        solver = self.solver_fn
        for gen in range(1, self.cfg.n_generations + 1):
            if gen > 1:
                prev = self.ledger["generations"][-1]["findings"]
                solver = self.harden_fn(gen, solver, prev)
            self.ledger["generations"].append(self.run_generation(gen, solver))
        self.ledger["final_panel"] = self.evaluate_final_panel(solver)
        fp = self.ledger["final_panel"]
        self.log(f"[final panel] n={fp['panel_size']} silent={fp['silent_failures']} false_pass={fp['false_passes']} "
                 f"esc={fp['escalations']} refusals={fp['refusals']} timeouts={fp['timeouts']}")
        return self.ledger


# ---------------------------------------------------------------------------
# Lightweight baseline solvers for the self-test (naive Laplace IS family)
# ---------------------------------------------------------------------------


def _adam_ascent(oracle: MeteredOracle, x: np.ndarray, steps: int, lr: float) -> np.ndarray:
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, steps + 1):
        _, g = oracle.eval_batch(x)
        g = np.nan_to_num(g)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        x = x + lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return x


def _diag_laplace(oracle: MeteredOracle, mode: np.ndarray) -> np.ndarray:
    d = len(mode)
    h = 1e-4 * (1 + np.abs(mode))
    _, gp = oracle.eval_batch(mode[None, :] + np.diag(h))
    _, gm = oracle.eval_batch(mode[None, :] - np.diag(h))
    curv = -np.diag((gp - gm) / (2 * h[:, None]))
    return 1.0 / np.sqrt(np.clip(curv, 1e-2, 1e6))


def make_laplace_is_solver(n_starts: int = 1, khat_max: float = 0.7, df: float | None = None,
                           escalate: bool = False, n_draws: int = 1000) -> SolverFn:
    """Naive Laplace IS (Gen-1: one start at 0, Gaussian diagonal, lenient k_hat <= 0.7).
    Hardened variants add overdispersed multi-start mode mixtures, Student-t tails, a strict
    k_hat gate and escalation to an overdispersed-init HMC arm."""

    def solver(oracle: MeteredOracle, rng: np.random.Generator) -> SolverOutput:
        d = oracle.dim
        x0 = np.zeros((1, d)) if n_starts == 1 else overdispersed_inits(rng, n_starts, d)
        xs = _adam_ascent(oracle, x0, 200, 0.08)
        lps, _ = oracle.eval_batch(xs)
        modes: list[np.ndarray] = []
        for i in np.argsort(-lps):
            if np.isfinite(lps[i]) and all(np.linalg.norm(xs[i] - m) > 0.5 for m in modes):
                modes.append(xs[i])
        sds = [_diag_laplace(oracle, m) for m in modes]
        K = len(modes)
        comp = rng.integers(K, size=n_draws)
        z = rng.standard_normal((n_draws, d))
        if df is not None:
            z = z / np.sqrt(rng.chisquare(df, size=(n_draws, 1)) / df)
        draws = np.array([modes[c] for c in comp]) + z * np.array([sds[c] for c in comp])
        terms = []
        for m, s in zip(modes, sds):
            u = (draws - m) / s
            if df is None:
                lq = -0.5 * np.sum(u * u, 1) - np.sum(np.log(s)) - 0.5 * d * math.log(2 * math.pi)
            else:
                lq = np.sum(gammaln(0.5 * (df + 1)) - gammaln(0.5 * df) - 0.5 * math.log(df * math.pi)
                            - np.log(s) - 0.5 * (df + 1) * np.log1p(u * u / df), axis=1)
            terms.append(lq - math.log(K))
        lp, _ = oracle.eval_batch(draws)
        lw = np.where(np.isfinite(lp), lp - logsumexp(np.stack(terms), axis=0), -np.inf)
        khat = float(afl.pareto_khat(lw))
        if khat <= khat_max:
            return draws, lw, True, "is", False
        if escalate:
            return overdispersed_hmc_solver(oracle, rng)
        return draws, lw, False, "is", False

    return solver


def overdispersed_hmc_solver(oracle: MeteredOracle, rng: np.random.Generator, n_chains: int = 4,
                             n_warmup: int = 300, n_samples: int = 300, n_leap: int = 12) -> SolverOutput:
    """Escalation arm: diagonal-adapted HMC, chains initialized overdispersed (upgrade 2)."""
    d = oracle.dim
    q = overdispersed_inits(rng, n_chains, d)
    lp, g = oracle.eval_batch(q)
    eps = np.full(n_chains, 0.1)
    inv_m = np.ones(d)
    out = np.empty((n_chains, n_samples, d))
    for it in range(n_warmup + n_samples):
        p = rng.standard_normal((n_chains, d)) / np.sqrt(inv_m)
        qn, pn, gn = q.copy(), p + 0.5 * eps[:, None] * g, g
        for _ in range(n_leap):
            qn = qn + eps[:, None] * inv_m * pn
            lpn, gn = oracle.eval_batch(qn)
            gn = np.nan_to_num(gn)
            pn = pn + eps[:, None] * gn
        pn = pn - 0.5 * eps[:, None] * gn
        dH = (-lpn + 0.5 * np.sum(pn * pn * inv_m, 1)) - (-lp + 0.5 * np.sum(p * p * inv_m, 1))
        acc_p = np.exp(np.minimum(0.0, -np.where(np.isfinite(dH), dH, np.inf)))
        acc = rng.random(n_chains) < acc_p
        q[acc], lp[acc], g[acc] = qn[acc], lpn[acc], gn[acc]
        if it < n_warmup:
            eps *= np.exp(0.5 * (acc_p - 0.75))
            if it == n_warmup // 2:
                inv_m = np.clip(np.var(q, axis=0), 1e-3, 1e3)
        else:
            out[:, it - n_warmup] = q
    rhat = float(afl.rank_split_rhat(out))
    return out.reshape(-1, d), None, bool(np.isfinite(rhat) and rhat <= 1.05), "mcmc", False


def baseline_harden_fn(gen: int, solver_fn: SolverFn, findings: list[dict[str, Any]]) -> SolverFn:
    """Self-test hardening schedule: Gen-2 = overdispersed multi-start Gaussian mixture IS;
    Gen-3 = + Student-t(5) tails, strict k_hat <= 0.5, escalation to overdispersed HMC."""
    if gen == 2:
        return make_laplace_is_solver(n_starts=8, khat_max=0.7)
    return make_laplace_is_solver(n_starts=8, khat_max=0.5, df=5.0, escalate=True)


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def self_test(out_path: str | None, *, execs: int = 14, panel: int = 8, dim: int = 4) -> dict[str, Any]:
    cfg = SelfPlayConfig(dim=dim, execs_per_generation=execs, final_panel_size=panel, n_seed_programs=4,
                         max_findings_per_generation=2)
    harness = SelfPlayHarness(make_laplace_is_solver(), harden_fn=baseline_harden_fn, config=cfg,
                              oracle=IndependentOracle(n_particles=1500, n_mut=6, n_starts=16))
    t0 = time.perf_counter()
    ledger = harness.run()
    ledger["self_test_wall_s"] = round(time.perf_counter() - t0, 1)
    # End-to-end invariants of the three upgrades
    assert ledger["tau_orc"] == 0.15 and ledger["tau_err"] == 0.25
    for g in ledger["generations"]:
        for f in g["findings"]:
            assert len(f["shrink"]["verified_silent_on_seeds"]) == 2, "minimal AST not verified on 2 seeds"
            assert all(r["outcome"] == "false_pass" and r["e_true"] >= 0.25 and r["diag_clean"]
                       for r in f["shrink"]["replicates"])
            assert f["shrink"]["oracle_e_true"] is not None and f["shrink"]["oracle_e_true"] <= 0.15
            assert f["discovery"]["outcome"] == "false_pass"
            assert set(f["replicate_seeds"]).isdisjoint({None})
    try:
        harness.evaluate_final_panel(harness.solver_fn)
        raise AssertionError("final panel evaluated twice")
    except RuntimeError:
        pass
    if out_path:
        Path(out_path).write_text(json.dumps(ledger, indent=2, default=_jsonable))
    return ledger


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bayes-AFL self-play hardening harness")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None, help="JSON ledger path")
    ap.add_argument("--execs", type=int, default=14)
    ap.add_argument("--panel", type=int, default=8)
    ap.add_argument("--dim", type=int, default=4)
    a = ap.parse_args(argv)
    if not a.self_test:
        ap.error("library module: import SelfPlayHarness, or run --self-test")
    ledger = self_test(a.out, execs=a.execs, panel=a.panel, dim=a.dim)
    print(json.dumps({
        "generations": [{k: g[k] for k in ("generation", "executions", "silent_failures", "false_passes",
                                           "unconfirmed_false_passes", "escalations", "refusals", "timeouts",
                                           "rejected_before_execution", "coverage_branches", "wall_s")}
                        | {"regressions_fixed": f"{sum(r['fixed'] for r in g['regression_replay'])}/{len(g['regression_replay'])}",
                           "minimal_asts": [f["minimal"]["signature"] for f in g["findings"]]}
                        for g in ledger["generations"]],
        "final_panel": {k: ledger["final_panel"][k] for k in ("panel_size", "evaluated_once", "silent_failures", "false_passes",
                                                               "unconfirmed_false_passes", "escalations", "refusals", "timeouts", "strict_passes",
                                                               "flagged_fails", "false_alarms")},
        "wall_s": ledger["self_test_wall_s"],
    }, indent=1, default=_jsonable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
