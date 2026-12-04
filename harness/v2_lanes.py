"""Component lanes C1, C2 and C3 (Pass 3): one seam each, parent-owned everything else.

    run_lane(lane, target, submission, budget, *, seed, cost_weights, strict_sandbox) -> IsolatedApproxResult

`lane` is "O" (the whole approximate(), harness/v2_ipc.run_isolated_approximate) or one of:

  C1  Warmup & preconditioning. The submission defines only
        adapt_metric(oracle, budget, rng) -> (metric_tuning, x0)
      It runs in a confined worker against the parent's Counter, limited to the adaptation share
      of the budget. The parent revalidates the metric (diagonal `inv_m`, dense Cholesky
      `inv_m_chol` or low-rank + diagonal; `eps` in [1e-8, 10]), checks x0 and charges its
      log density and gradient on the SAME Counter (so no start point is unbilled or non-finite),
      then runs trusted Stan multinomial NUTS under that metric in the parent, on the same
      Counter, with the budget-safe schedule of harness/stan_warmup.py.

  C2  Transition kernel. The submission defines only
        init_kernel(warmup_state, rng) -> (kernel_tuning, chain0, betas, aux_spec)   (no oracle)
        transition(tuning, chain, oracle, rng) -> next chain
      The parent runs Stan's windowed warmup itself (billed on the replicate's Counter) and hands
      init_kernel the result. For a density-only kernel (requires = [], read from the worker's
      handshake before any oracle call) it runs parent_density_warmup instead, on a Counter that
      refuses gradients, so the whole run (warmup, steps, replay, invariance gate) makes none. Every cold walker (beta == 1) must start exactly at
      warmup_state["x0"]. The parent then drives each transition over a parent-observed step
      boundary (one TAG_CMD_C2_STEP per step), checks every returned position's provenance,
      finiteness and aux, checks the kernel tuning's digest never changes, and finally replays
      >= 10 random steps plus a contiguous 5-step window in a fresh worker (unbilled), which
      must reproduce every position, aux value and per-step oracle call count bit for bit.

  C3  Nonlinear transport. The submission defines only
        adapt_transport(oracle, budget, rng) -> (transport_tuning, z0)
        forward(tuning, z) -> (theta, log_abs_det_J); pullback_grad(tuning, z, grad_theta) -> grad_z;
        inverse(tuning, theta) -> z
      adapt_transport runs in a confined worker against the parent's Counter. A brand-new worker
      then holds only the frozen tuning (no oracle) and answers FORWARD / INVERSE / PULLBACK_GRAD
      requests. The parent picks every probe with a hidden RNG and checks the transport at >= 32
      bulk and tail points before sampling and again at visited latent states afterwards
      (harness/v2_nuts.py::probe_transport), and runs unit-metric NUTS in latent space itself.

Every lane's draws come back as an IsolatedApproxResult, so Track O's panel, gate and SBC
(harness/v2_eval.py, harness/v2_sbc.py) score all four lanes the same way.

check_c2_invariance(submission) runs exact-draw global-balance invariance, declared-aux
stationarity and dispersed-start mixing (harness/invariance.py) on analytic targets from
harness/shapes.py through the same confined step worker. It is a pass/fail gate, never a score.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtr as _ndtr

from . import cost as cost_mod
from . import logdensity, stan_warmup, v2_ipc, v2_nuts
from .logdensity import BudgetExceeded, CapabilityError, ContractError, Counter
from .real_gate import SetupError

LANES = ("O", "C1", "C2", "C3")
COMPONENT_LANES = ("C1", "C2", "C3")
C2_MIN_EVALS_PER_STEP = 8  # the parent plans n_steps = min(max_draws, evaluations left // 8)
C2_REPLAY_RANDOM_STEPS = 10
C2_REPLAY_WINDOW = 5
C2_REPLAY_MIN_SECONDS = 60.0
C3_PROBES = 32
AUX_SHORTHANDS = {"none": {"kind": "none"}, "standard_normal": {"kind": "normal"},
                  "unit_sphere": {"kind": "unit_sphere"}, "rademacher": {"kind": "rademacher"},
                  "uniform_01": {"kind": "uniform_01"}}
# Lane-level aux laws (one value per coordinate, like "normal"). harness/invariance.py knows only its
# own vocabulary, so the gate runs them through an exact change of variables to a standard normal
# z: uniform_01 is u = Phi(z) (z clipped to +-8 so u stays inside (0, 1)), rademacher is
# s = sign(z) with |z| carried along untouched (z' = s' |z|). (x, aux) is stationary under the
# kernel exactly when (x, z) is under the wrapped kernel, so the gate's aux checks apply as is.
LANE_AUX_KINDS = ("rademacher", "uniform_01")
# uniform_01 support: the image of the gate's clipped normal, [Phi(-8), Phi(8)]. Scoring accepts
# exactly the values the gate can produce, so no aux value is reachable only in scored runs.
UNIFORM01_LO, UNIFORM01_HI = float(_ndtr(-8.0)), float(_ndtr(8.0))
C2_EVALS_PER_STEP_RANGE = (8, 1024)  # warmup_state["evals_per_step"] is a power of two in this range
LOW_RANK_EIG_RANGE = (1e-8, 1e8)  # C1 low-rank eigenvalues the parent's NUTS resolves
C3_LOGGED_CALLS = 64  # transform calls kept (uniformly, by a hidden reservoir) for fresh-worker replay
_LANE_TAG = {"C1": 0xC1, "C2": 0xC2, "C3": 0xC3}


def adapt_share(max_evaluations: int) -> int:
    """Evaluations an adaptation phase may use: what Track O's own warmup may use
    (stan_warmup.stan_nuts_run), leaving at least half, and never fewer than 8, for sampling."""
    m = int(max_evaluations)
    return m - max(stan_warmup.MIN_SAMPLING_RESERVE, m // 2)


def _rng(seed: int, lane: str, purpose: int) -> np.random.Generator:
    """Parent-side streams, separate from the seed the worker gets."""
    return np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFFFFFFFFFF, _LANE_TAG[lane], purpose]))


def hidden_rng() -> tuple[np.random.Generator, int]:
    """A parent stream seeded from OS entropy: nothing the worker sees (its seed, the replicate
    seed, the step seeds) predicts it. The entropy is returned for the report (audit after the
    fact), never sent to a worker."""
    ss = np.random.SeedSequence()
    return np.random.default_rng(ss), int(ss.entropy)


def _too_small(what: str) -> ValueError:
    return ValueError(f"budget too small to complete at least 2 {what}")


def _preflight(submission: Path | str, cost_weights: dict | None, strict_sandbox: bool) -> Path:
    sub = Path(submission).expanduser().resolve()
    if not sub.is_file():
        raise SetupError(f"submission file not found: {sub}")
    try:
        cost_mod.compute_cost(0, 0, cost_weights)
    except (TypeError, ValueError) as exc:
        raise SetupError(f"no usable cost weights for this target: {exc}") from exc
    if strict_sandbox:
        v2_ipc.check_strict_sandbox_available()
    return sub


def _vector(raw: Any, dim: int, what: str) -> np.ndarray:
    try:
        x = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{what} is not a numeric vector: {exc}") from exc
    if x.shape != (dim,):
        raise ContractError(f"{what} must have shape ({dim},), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ContractError(f"{what} is not finite")
    return x


def _finite_point(lp: float, g: np.ndarray) -> bool:
    return math.isfinite(float(lp)) and bool(np.all(np.isfinite(g)))


class _Run:
    """One replicate's parent bookkeeping: the deadline, the Counter, the clock and the result."""

    def __init__(self, lane: str, target: Any, budget: Any, cost_weights: dict | None):
        self.lane = lane
        self.target = target
        self.budget = budget
        self.cost_weights = cost_weights
        self.dim = int(target.param_unc_num())
        self.max_evals = int(budget.max_evaluations)
        self.max_draws = int(budget.max_draws)
        self.deadline = time.monotonic() + float(budget.max_seconds)
        self.t0 = time.perf_counter()
        self.counter: Counter | None = None
        self.requires: list[str] | None = None  # the worker's declared `requires`, once its handshake ran
        self.confinement: dict = {}
        self.diag: dict = {}
        self.oracle_roundtrips: int = 0

    def new_counter(self, max_evaluations: int, caps: set[str]) -> Counter:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0.0:
            raise BudgetExceeded("wall-clock deadline exceeded")
        self.counter = Counter(self.target, max_evaluations=int(max_evaluations), max_seconds=remaining,
                               capabilities=set(caps))
        return self.counter

    def check_live(self, what: str) -> None:
        if self.counter is not None and self.counter.exceeded:
            raise BudgetExceeded(f"{what} went past its budget ({self.counter.exceeded}) and caught the error")
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("wall-clock deadline exceeded")

    def finish(self, draws: np.ndarray) -> v2_ipc.IsolatedApproxResult:
        from . import v2_eval

        self.check_live("the run")
        draws, weights = v2_eval.normalize_weighted_draws((draws, None), self.dim, self.max_draws)
        c = self.counter
        wall = time.perf_counter() - self.t0
        cost = cost_mod.compute_cost(c.density, c.gradient, self.cost_weights, c.hvp_calls, c.hess_calls)
        overhead = max(0.0, wall - c.eval_s) / c.eval_s if c.eval_s > 0 else math.inf
        return v2_ipc.IsolatedApproxResult(
            draws=draws, weights=weights, log_weights=None, density_evals=c.density, gradient_evals=c.gradient,
            hvp_evals=c.hvp_calls, hess_evals=c.hess_calls, cost=float(cost), eval_s=float(c.eval_s),
            candidate_wall_s=float(wall), overhead_ratio=float(overhead), requires=list(self.requires or []),
            confinement=dict(self.confinement), lane=self.lane, diagnostics=self.diag,
            oracle_roundtrips=int(self.oracle_roundtrips))

    def annotate(self, exc: BaseException) -> None:
        try:
            exc.v2_partial = {  # type: ignore[attr-defined]
                "density_evals": self.counter.density if self.counter else 0,
                "gradient_evals": self.counter.gradient if self.counter else 0,
                "candidate_wall_s": time.perf_counter() - self.t0,
                "lane": self.lane, "diagnostics": dict(self.diag), "requires": None if self.requires is None else list(self.requires),
            }
        except Exception:
            pass


def _session(run: _Run, mode: str, sub: Path, strict_sandbox: bool, deadline: float | None = None,
             after_candidate: bool = False) -> v2_ipc.LaneSession:
    return v2_ipc.LaneSession(mode, sub, run.dim, deadline=run.deadline if deadline is None else deadline,
                              strict_sandbox=strict_sandbox, after_candidate=after_candidate)


def _adapt_in_worker(run: _Run, mode: str, tag: int, sub: Path, seed: int, strict_sandbox: bool) -> dict:
    """Phase 1 of C1 / C3: the submission's adaptation in a confined worker, against a parent
    Counter limited to the adaptation share. Returns the decoded {"tuning", "start"} tree."""
    adapt_evals = adapt_share(run.max_evals)
    if adapt_evals < 1 or run.max_draws < 2:
        raise _too_small("draws")
    with _session(run, mode, sub, strict_sandbox) as s:
        run.requires, run.confinement = list(s.requires), dict(s.confinement)
        counter = run.new_counter(adapt_evals, s.caps)
        wb = v2_ipc.WorkerBudget(run.max_draws, adapt_evals, float(run.budget.max_seconds))
        tree = s.request_tree(tag, v2_ipc.encode_approximate_command(wb, seed), oracle=counter)
        run.oracle_roundtrips += s.oracle_roundtrips
    run.check_live("adaptation")
    if not (isinstance(tree, dict) and set(tree) == {"tuning", "start"}):
        raise ContractError("adaptation reply must be {'tuning', 'start'}")
    run.diag["adapt_evals"] = counter.total_calls
    # From here on the parent's own trusted kernel spends the rest of the budget on the same
    # Counter: the full evaluation limit, and gradients whatever the submission declared.
    counter.max_evaluations = run.max_evals
    counter.capabilities.discard("density_only")
    return tree


# ---------------------------------------------------------------------------
# C1: warmup & preconditioning
# ---------------------------------------------------------------------------

def validate_metric(metric_tuning: Any, dim: int) -> dict[str, Any]:
    """Parent revalidation of a C1 metric (v2_nuts.validate_metric_tuning: schema, shapes,
    finiteness, lower-triangular positive-diagonal Cholesky, orthonormal low-rank U, eps range)."""
    try:
        out = v2_nuts.validate_metric_tuning(metric_tuning, dim)
    except ContractError:
        raise
    except (TypeError, ValueError) as exc:
        raise ContractError(f"metric_tuning is malformed: {exc}") from exc
    if out["kind"] == "low_rank":
        # validate_metric_tuning's orthonormality tolerance (1e-5) lets a near-null eigenvalue with a column of norm
        # 1 + 1e-6 make M^{-1} indefinite, and the momentum draw then disagrees with the kinetic
        # energy. The parent holds U to 1e-8 and then uses an exactly orthonormal basis of it.
        u = out["low_rank_u"]
        if float(np.max(np.abs(u.T @ u - np.eye(u.shape[1])))) > 1e-8:
            raise ContractError("low_rank_u must be orthonormal to 1e-8 (U^T U = I)")
        q, r = np.linalg.qr(u)
        out["low_rank_u"] = q * np.sign(np.diag(r))[None, :]
        # The sampler projects onto span(U) in floating point (error ~1e-16 of the momentum); an
        # eigenvalue under LOW_RANK_EIG_RANGE[0] would be below that resolution.
        eigs = out["low_rank_eigs"]
        lo, hi = LOW_RANK_EIG_RANGE
        if not np.all((eigs >= lo) & (eigs <= hi)):
            raise ContractError(f"low_rank_eigs must lie in [{lo:g}, {hi:g}] (the sampler's resolution)")
    return out


def run_c1(target: Any, submission: Path | str, budget: Any, *, seed: int, cost_weights: dict | None,
           strict_sandbox: bool = True) -> v2_ipc.IsolatedApproxResult:
    sub = _preflight(submission, cost_weights, strict_sandbox)
    run = _Run("C1", target, budget, cost_weights)
    try:
        tree = _adapt_in_worker(run, "c1", v2_ipc.TAG_CMD_C1_ADAPT, sub, seed, strict_sandbox)
        metric = validate_metric(tree["tuning"], run.dim)
        x0 = _vector(tree["start"], run.dim, "x0")
        counter = run.counter
        lp0, g0 = counter.log_density_gradient(x0)  # x0 provenance: evaluated and charged here
        g0 = np.asarray(g0, dtype=np.float64)
        if not _finite_point(lp0, g0):
            raise ContractError("x0 has a non-finite log density or gradient")
        n, depth = stan_warmup.sampling_schedule(run.max_evals - counter.total_calls, run.max_draws)
        if n < 2:
            raise _too_small("NUTS draws")
        run.diag.update(metric_kind=metric["kind"], eps=metric["eps"], n_sample=n, sample_depth=depth)
        draws = v2_nuts.nuts_metric_chain(metric, x0, float(lp0), g0, counter, _rng(seed, "C1", 1), n, depth)
        return run.finish(draws)
    except BaseException as exc:
        run.annotate(exc)
        raise


# ---------------------------------------------------------------------------
# C3: nonlinear transport
# ---------------------------------------------------------------------------

class TransportProxy:
    """forward / inverse / pullback_grad answered by a transform-only worker (no oracle). The
    tuning argument is ignored: the worker holds the frozen copy the parent loaded into it.

    With `log_rng`, a uniform reservoir of `log_size` calls (request tag, input bytes, reply bytes)
    is kept, chosen by that hidden stream, so a fresh worker can replay calls the chain made
    anywhere in its trees (discarded branches included), not only the accepted states."""

    def __init__(self, session: v2_ipc.LaneSession, dim: int, *, log_rng: np.random.Generator | None = None,
                 log_size: int = C3_LOGGED_CALLS):
        self._s = session
        self._d = int(dim)
        self.calls = 0
        self._log_rng = log_rng
        self._log_size = int(log_size)
        self.log: list[tuple[int, tuple[bytes, ...], bytes]] = []

    def _request(self, tag: int, *arrays: np.ndarray, n_out: int) -> np.ndarray:
        out = self._s.request_vec(tag, *arrays, n_out=n_out)
        self.calls += 1
        if self._log_rng is not None:  # reservoir sampling (algorithm R)
            item = (tag, tuple(a.tobytes() for a in arrays), out.tobytes())
            if len(self.log) < self._log_size:
                self.log.append(item)
            else:
                j = int(self._log_rng.integers(0, self.calls))
                if j < self._log_size:
                    self.log[j] = item
        return out

    def _arg(self, x: Any) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        if a.shape != (self._d,):
            raise ValueError(f"expected shape ({self._d},), got {a.shape}")
        return a

    def forward(self, _t: Any, z: Any) -> tuple[np.ndarray, float]:
        v = self._request(v2_ipc.TAG_CMD_C3_FORWARD, self._arg(z), n_out=self._d + 1)
        return v[: self._d], float(v[self._d])

    def inverse(self, _t: Any, theta: Any) -> np.ndarray:
        return self._request(v2_ipc.TAG_CMD_C3_INVERSE, self._arg(theta), n_out=self._d)

    def pullback_grad(self, _t: Any, z: Any, g: Any) -> np.ndarray:
        return self._request(v2_ipc.TAG_CMD_C3_PULLBACK_GRAD, self._arg(z), self._arg(g), n_out=self._d)


def run_c3(target: Any, submission: Path | str, budget: Any, *, seed: int, cost_weights: dict | None,
           strict_sandbox: bool = True, n_probes: int = C3_PROBES) -> v2_ipc.IsolatedApproxResult:
    sub = _preflight(submission, cost_weights, strict_sandbox)
    run = _Run("C3", target, budget, cost_weights)
    try:
        tree = _adapt_in_worker(run, "c3fit", v2_ipc.TAG_CMD_C3_ADAPT, sub, seed, strict_sandbox)
        tuning = tree["tuning"]
        if not isinstance(tuning, dict):
            raise ContractError(f"transport_tuning must be a dict, got {type(tuning).__name__}")
        z0 = _vector(tree["start"], run.dim, "z0")
        probe_rng, entropy = hidden_rng()  # every probe point is the parent's secret choice
        run.diag["probe_entropy"] = entropy
        with _session(run, "c3map", sub, strict_sandbox, after_candidate=True) as m:
            m.request_tree(v2_ipc.TAG_CMD_C3_LOAD, v2_ipc.encode_tree({"tuning": tuning}))
            proxy = TransportProxy(m, run.dim, log_rng=probe_rng)
            run.diag["pre_probes"] = dict(v2_nuts.probe_transport(proxy, tuning, run.dim, probe_rng, n_probes=n_probes,
                                                                  extra_z_points=z0[None, :]))
            counter = run.counter
            # nuts_transport_chain charges one gradient for z0 (its provenance), then at most
            # 2**depth - 1 per draw.
            n, depth = stan_warmup.sampling_schedule(run.max_evals - counter.total_calls - 1, run.max_draws)
            if n < 2:
                raise _too_small("NUTS draws")
            run.diag.update(eps=float(tuning["eps"]), n_sample=n, sample_depth=depth)
            thetas, zs, lps, gzs = v2_nuts.nuts_transport_chain(proxy, tuning, z0, counter, _rng(seed, "C3", 1), n,
                                                                depth)
            run.check_live("sampling")
            run.diag["transform_calls"] = proxy.calls
        result = run.finish(thetas)
        # A brand-new transform worker (the same frozen tuning, fresh process) must reproduce every
        # scored draw bit for bit: theta = forward(z), log p(theta) + log|det J|, and the pulled-back
        # gradient the chain used (unbilled oracle calls). A map that changed while it served the
        # chain is caught here. The visited-state probes then run in that fresh worker.
        result.diagnostics["post_probes"] = verify_c3_draws(
            target, sub, run.dim, tuning, thetas, zs, lps, gzs, probe_rng, n_probes=n_probes, logged=proxy.log,
            strict_sandbox=strict_sandbox, seconds=max(C2_REPLAY_MIN_SECONDS, float(budget.max_seconds)))
        return result
    except BaseException as exc:
        run.annotate(exc)
        raise


def verify_c3_draws(target: Any, sub: Path, dim: int, tuning: dict, thetas: np.ndarray, zs: np.ndarray,
                    lps: np.ndarray, gzs: np.ndarray, probe_rng: np.random.Generator, *, n_probes: int,
                    strict_sandbox: bool, seconds: float, logged: list | None = None) -> dict:
    """A fresh transform worker (same frozen tuning) must reproduce, bit for bit, every scored row
    (theta = forward(z), log p + log|det J| and the pulled-back gradient; rows sharing a latent
    state are each compared with the one recomputation) and every logged transform call of the
    run (`logged`, a hidden reservoir over all calls, tree internals included). The visited-state
    probes then run in that worker."""
    counter = Counter(target, max_evaluations=2**62, max_seconds=seconds, capabilities=set())
    with v2_ipc.LaneSession("c3map", sub, dim, deadline=time.monotonic() + seconds, strict_sandbox=strict_sandbox,
                            after_candidate=True) as b:
        b.request_tree(v2_ipc.TAG_CMD_C3_LOAD, v2_ipc.encode_tree({"tuning": tuning}))
        proxy = TransportProxy(b, dim)
        for k, (tag, ins, out) in enumerate(logged or ()):
            arrays = [np.frombuffer(x, dtype=np.float64).copy() for x in ins]
            got = b.request_vec(tag, *arrays, n_out=len(out) // 8)
            if got.tobytes() != out:
                raise ContractError(f"logged transform call {k} (tag {tag}) gives a different reply in a fresh "
                                    "transform worker: the map changed while it served the chain")
        cache: dict[bytes, tuple[bytes, float, bytes]] = {}
        for i in range(zs.shape[0]):
            key = zs[i].tobytes()
            if key not in cache:
                th, ldj = proxy.forward(tuning, zs[i])
                lp_th, g_th = counter.log_density_gradient(th)
                gz = proxy.pullback_grad(tuning, zs[i], np.asarray(g_th, dtype=np.float64))
                cache[key] = (th.tobytes(), float(lp_th) + float(ldj), gz.tobytes())
            th_b, lp_z, gz_b = cache[key]
            if th_b != np.asarray(thetas[i], dtype=np.float64).tobytes():
                raise ContractError(f"draw {i}: forward(z) in a fresh transform worker differs from the sampled theta")
            if lp_z != float(lps[i]):
                raise ContractError(f"draw {i}: log p + log|det J| in a fresh transform worker differs from the chain's")
            if gz_b != np.asarray(gzs[i], dtype=np.float64).tobytes():
                raise ContractError(f"draw {i}: pullback_grad in a fresh transform worker differs from the chain's")
        rep = dict(v2_nuts.probe_transport(proxy, tuning, dim, probe_rng, n_probes=n_probes, extra_z_points=zs))
    rep["verified_draws"] = len(cache)
    rep["replayed_calls"] = len(logged or ())
    rep["unbilled_gradient"] = counter.gradient
    return rep


# ---------------------------------------------------------------------------
# C2: transition kernel
# ---------------------------------------------------------------------------

def _has_lane_kind(spec: Any) -> bool:
    """Whether a (raw or normalized) aux_spec uses a lane-level law anywhere, including inside `product`."""
    if isinstance(spec, str):
        return spec in LANE_AUX_KINDS
    if not isinstance(spec, dict):
        return False
    if spec.get("kind") in LANE_AUX_KINDS:
        return True
    return spec.get("kind") == "product" and isinstance(spec.get("parts"), list) and any(
        _has_lane_kind(p) for p in spec["parts"])


def normalize_c2_aux_spec(raw: Any, dim: int) -> dict:
    """`aux_spec` of a C2 kernel: "none", "standard_normal", "unit_sphere", "rademacher",
    "uniform_01", or a dict in the harness vocabulary (logdensity.ALLOWED_AUX_KINDS: none, normal,
    unit_sphere, uniform_discrete, product), validated against `dim`. A `product`'s parts may use
    the same shorthands and the lane-level laws (rademacher, uniform_01), at any depth."""
    if isinstance(raw, str):
        if raw not in AUX_SHORTHANDS:
            raise ContractError(f"unknown aux_spec {raw!r}; use one of {sorted(AUX_SHORTHANDS)} or a dict")
        raw = dict(AUX_SHORTHANDS[raw])
    if isinstance(raw, dict) and raw.get("kind") in LANE_AUX_KINDS:
        if set(raw) != {"kind"}:
            raise ContractError(f"aux_spec {raw['kind']!r} takes no parameters")
        return {"kind": str(raw["kind"])}
    if isinstance(raw, dict) and raw.get("kind") == "product" and _has_lane_kind(raw):
        if set(raw) != {"kind", "parts"}:
            raise ContractError("product aux_spec takes only 'parts'")
        return {"kind": "product", "parts": [normalize_c2_aux_spec(p, dim) for p in raw["parts"]]}
    spec = logdensity.normalize_aux_spec(raw)
    logdensity.validate_aux_spec(spec, dim)
    return spec


def validate_c2_aux(spec: dict, aux: Any, walkers: int, dim: int, is_1d: bool) -> None:
    """logdensity.validate_aux, plus the lane-level laws: a finite float array shaped like the
    position, all +-1 (rademacher) or all strictly inside (0, 1) (uniform_01). A `product` that
    holds a lane-level law is checked part by part."""
    kind = spec["kind"]
    if kind == "product" and _has_lane_kind(spec):
        parts = spec["parts"]
        if not isinstance(aux, (list, tuple)) or len(aux) != len(parts):
            raise ContractError(f"product aux must have {len(parts)} elements")
        for sub_spec, sub_aux in zip(parts, aux):
            validate_c2_aux(sub_spec, sub_aux, walkers, dim, is_1d)
        return
    if kind not in LANE_AUX_KINDS:
        logdensity.validate_aux(spec, aux, walkers, dim, is_1d)
        return
    want = (dim,) if is_1d else (walkers, dim)
    try:
        arr = np.asarray(aux, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{kind} aux must be a float array: {exc}") from exc
    if arr.shape != want or not np.all(np.isfinite(arr)):
        raise ContractError(f"{kind} aux must be a finite array of shape {want}, got {arr.shape}")
    if kind == "rademacher" and not np.all(np.abs(arr) == 1.0):
        raise ContractError("rademacher aux must hold only +1.0 and -1.0")
    if kind == "uniform_01" and not np.all((arr >= UNIFORM01_LO) & (arr <= UNIFORM01_HI)):
        raise ContractError(f"uniform_01 aux must lie in [{UNIFORM01_LO!r}, {UNIFORM01_HI!r}] (Phi of +-8)")


def _gate_aux_spec(spec: dict) -> dict:
    """The law the gate sees: each lane-level law (at any depth of a product) as a standard normal."""
    if spec["kind"] in LANE_AUX_KINDS:
        return {"kind": "normal"}
    if spec["kind"] == "product" and _has_lane_kind(spec):
        return {"kind": "product", "parts": [_gate_aux_spec(p) for p in spec["parts"]]}
    return spec


def _aux_to_kernel(spec: dict, z: Any) -> Any:
    """The gate's normal z -> the kernel's aux (identity for harness-vocabulary laws), part by
    part inside a product."""
    from scipy.special import ndtr

    if spec["kind"] == "uniform_01":
        return ndtr(np.clip(np.asarray(z, dtype=np.float64), -8.0, 8.0))
    if spec["kind"] == "rademacher":
        return np.where(np.asarray(z, dtype=np.float64) >= 0.0, 1.0, -1.0)
    if spec["kind"] == "product" and _has_lane_kind(spec):
        return tuple(_aux_to_kernel(p, zi) for p, zi in zip(spec["parts"], z))
    return z


def _aux_from_kernel(spec: dict, aux: Any, z_in: Any, rng: np.random.Generator | None = None) -> Any:
    """The kernel's aux -> the gate's normal z. rademacher reuses |z_in| (a fresh half-normal from
    `rng` when there is no z_in yet, at init). A product maps each part with its own z_in part."""
    from scipy.special import ndtri

    if spec["kind"] == "uniform_01":
        return ndtri(np.asarray(aux, dtype=np.float64))
    if spec["kind"] == "rademacher":
        s = np.asarray(aux, dtype=np.float64)
        mag = np.abs(np.asarray(z_in, dtype=np.float64)) if z_in is not None else np.abs(rng.standard_normal(s.shape))
        return s * mag
    if spec["kind"] == "product" and _has_lane_kind(spec):
        zs = z_in if z_in is not None else [None] * len(spec["parts"])
        return tuple(_aux_from_kernel(p, a, zi, rng) for p, a, zi in zip(spec["parts"], aux, zs))
    return aux


def parent_aux(spec: dict, walkers: int, dim: int, is_1d: bool, rng: np.random.Generator) -> Any:
    """A draw from the declared aux law, made by the parent: the aux a scored chain starts with.
    init_kernel's aux is only checked for conformance and then replaced, as the invariance gate
    replaces it with its own draws, so no initial aux value can steer scored runs alone."""
    from . import invariance

    if spec["kind"] in LANE_AUX_KINDS:
        shape = (dim,) if is_1d else (walkers, dim)
        return _aux_to_kernel(spec, rng.standard_normal(shape))
    if spec["kind"] == "product" and _has_lane_kind(spec):
        return tuple(parent_aux(p, walkers, dim, is_1d, rng) for p in spec["parts"])
    return invariance.sample_aux(spec, walkers, dim, is_1d, rng)


def evals_per_step(rem: int, n_steps: int) -> int:
    """What init_kernel is told each transition may spend: the largest power of two not above
    rem // n_steps, clipped to C2_EVALS_PER_STEP_RANGE. A power of two (not the exact share) so
    the invariance gate can run each value a scored run used, and a kernel cannot tell them apart."""
    lo, hi = C2_EVALS_PER_STEP_RANGE
    share = max(lo, int(rem) // max(1, int(n_steps)))
    return int(min(hi, 1 << (share.bit_length() - 1)))


def warmup_state_from(w: dict, *, per_step: int) -> dict:
    """The parent's warmup summary for init_kernel. With no closed variance window
    (`window_mean is None`, a short warmup) the mean falls back to x0 and window_closed is False.
    `evals_per_step` is evals_per_step(rem, n_steps); the number of steps is not disclosed."""
    x0 = np.asarray(w["q"], dtype=np.float64).copy()
    inv_m = np.asarray(w["inv_m"], dtype=np.float64).copy()
    closed = w.get("window_mean") is not None
    mean = np.asarray(w["window_mean"], dtype=np.float64).copy() if closed else x0.copy()
    return {"x0": x0, "eps": float(w["eps"]), "inv_m": inv_m, "mean": mean, "sd": np.sqrt(inv_m),
            "window_closed": bool(closed), "adapt_evals": int(w["warmup_calls"]),
            "evals_per_step": int(per_step)}


def parent_warmup(oracle: Any, *, num_warmup: int, warmup_limit: int, rng: np.random.Generator) -> dict:
    """Stan's windowed warmup (harness/stan_warmup.py), run by the parent on `oracle`."""
    max_init = min(stan_warmup.MAX_INIT_EVALS, max(1, warmup_limit // 10))
    max_eps = min(stan_warmup.MAX_EPS_EVALS, max(1, warmup_limit // 10))
    meter = stan_warmup._Meter(oracle, warmup_limit)
    return stan_warmup.stan_warmup(meter, rng, num_warmup=max(1, int(num_warmup)), warmup_limit=int(warmup_limit),
                                   max_init=max_init, max_eps=max_eps)


# Density-only warmup (requires = []): adaptive random-walk Metropolis on the log density alone.
DENSITY_WARMUP_TARGET_ACCEPT = 0.234  # Roberts-Gelman-Gilks optimal RWM acceptance (0.44 in one dimension)
DENSITY_WARMUP_TARGET_ACCEPT_1D = 0.44
DENSITY_LOG_EPS_MIN, DENSITY_LOG_EPS_MAX = math.log(1e-8), math.log(1e3)  # keeps exp(log eps) finite


def _rwm_scale0(dim: int) -> float:
    return 2.38 / math.sqrt(max(1, int(dim)))


def parent_density_warmup(oracle: Any, *, warmup_limit: int, rng: np.random.Generator) -> dict:
    """The parent's warmup for a density-only C2 kernel: it calls only `oracle.log_density`.

    Stan's random initialization (uniform(-2, 2), the last try the origin, at most
    min(20, warmup_limit // 10) tries), then adaptive random-walk Metropolis with proposal
    x + eps * sqrt(inv_m) * z, z ~ N(0, I), for every evaluation left in `warmup_limit` (one
    evaluation per iteration). The diagonal `inv_m` uses Stan's windowed variance schedule and
    regularization (stan_warmup._VarAdaptation) over those iterations; `eps` is tuned by Nesterov
    dual averaging (Stan's gamma, kappa, t0) toward acceptance 0.234 (0.44 in one dimension) and
    restarts at 2.38 / sqrt(dim) whenever a window closes. In the returned warmup summary `eps`
    is that random-walk scale in units of sqrt(inv_m), not a leapfrog step size.

    Returns the same keys as stan_warmup.stan_warmup (`g` is None), so warmup_state_from builds
    the same warmup_state dict. Never makes more than `warmup_limit` evaluations."""
    dim = int(oracle.dim)
    limit = int(warmup_limit)
    used = 0

    def logp(x: np.ndarray) -> float:
        nonlocal used
        if used >= limit:
            raise stan_warmup.BudgetPlanError(f"planned past {limit} evaluations")
        used += 1
        lp = float(oracle.log_density(x))
        return lp if not math.isnan(lp) else -math.inf

    max_init = min(stan_warmup.MAX_INIT_EVALS, max(1, limit // 10))
    q = lp = None
    n_random = max_init - 1 if max_init >= 2 else max_init
    for _ in range(n_random):
        x = rng.uniform(-stan_warmup.INIT_RADIUS, stan_warmup.INIT_RADIUS, size=dim)
        v = logp(x)
        if math.isfinite(v):
            q, lp = x, v
            break
    if q is None and max_init >= 2:
        x = np.zeros(dim, dtype=np.float64)
        v = logp(x)
        if math.isfinite(v):
            q, lp = x, v
    if q is None:
        raise ValueError(f"no finite initial point in {max_init} evaluations")
    init_calls = used
    n_iter = max(0, limit - used)
    target = DENSITY_WARMUP_TARGET_ACCEPT_1D if dim == 1 else DENSITY_WARMUP_TARGET_ACCEPT
    var = stan_warmup._VarAdaptation(dim, n_iter)
    inv_m = np.ones(dim, dtype=np.float64)
    eps = _rwm_scale0(dim)
    mu, count, s_bar, x_bar = math.log(eps), 0.0, 0.0, 0.0
    for _ in range(n_iter):
        y = q + eps * np.sqrt(inv_m) * rng.standard_normal(dim)
        lpy = logp(y)
        log_a = lpy - lp if math.isfinite(lpy) else -math.inf
        accept_stat = 1.0 if log_a >= 0.0 else math.exp(log_a)
        if rng.uniform() < accept_stat:
            q, lp = y, lpy
        # Nesterov dual averaging of log(eps) toward `target` (stan_warmup._StepsizeAdaptation's rule).
        count += 1.0
        eta = 1.0 / (count + stan_warmup.T0)
        s_bar = (1.0 - eta) * s_bar + eta * (target - accept_stat)
        log_eps = min(DENSITY_LOG_EPS_MAX, max(DENSITY_LOG_EPS_MIN, mu - s_bar * math.sqrt(count) / stan_warmup.GAMMA))
        x_eta = count ** (-stan_warmup.KAPPA)
        x_bar = (1.0 - x_eta) * x_bar + x_eta * log_eps
        eps = math.exp(log_eps)
        new_var = var.learn(q)
        if new_var is not None:
            inv_m = np.asarray(new_var, dtype=np.float64)
            eps = _rwm_scale0(dim)
            mu, count, s_bar, x_bar = math.log(eps), 0.0, 0.0, 0.0
    if count > 0:
        eps = math.exp(x_bar)
    if not (math.isfinite(eps) and eps > 0.0):
        eps = _rwm_scale0(dim)
    window_mean = getattr(var, "last_window_mean", None)
    return {"q": np.asarray(q, dtype=np.float64), "lp": float(lp), "g": None, "inv_m": inv_m, "eps": float(eps),
            "init_calls": init_calls, "warmup_calls": used, "warmup_iterations": n_iter,
            "windows": list(var.windows),
            "window_mean": None if window_mean is None else np.asarray(window_mean, dtype=np.float64)}


def lane_warmup(oracle: Any, caps: set[str], *, num_warmup: int, warmup_limit: int,
                rng: np.random.Generator) -> dict:
    """The parent's C2 warmup for a worker that declared `caps`: Stan's windowed NUTS warmup
    (parent_warmup) for a gradient kernel, parent_density_warmup (log density only) for a
    density-only kernel (requires = [])."""
    if "density_only" in caps:
        return parent_density_warmup(oracle, warmup_limit=warmup_limit, rng=rng)
    return parent_warmup(oracle, num_warmup=num_warmup, warmup_limit=warmup_limit, rng=rng)


@dataclass
class C2Init:
    tuning: Any
    tuning_sha: str
    pos2d: np.ndarray
    aux: Any
    is_1d: bool
    betas: np.ndarray
    aux_spec: dict
    cold: list[int]


def validate_c2_init(reply: Any, x0: np.ndarray, dim: int) -> C2Init:
    """init_kernel's result, checked by the parent: chain shape and finiteness, legal betas,
    a legal aux_spec that the initial aux conforms to, a tuning digest the parent computes
    itself, and every cold walker (beta == 1) exactly at warmup_state["x0"]."""
    if not (isinstance(reply, dict) and set(reply) == {"tuning", "position", "aux", "betas", "aux_spec", "tuning_sha"}):
        raise ContractError("malformed init_kernel reply")
    sha = v2_ipc.tree_digest(reply["tuning"])
    if reply["tuning_sha"] != sha:
        raise ContractError("init_kernel tuning digest does not match the tuning it returned")
    pos2d, aux, is_1d = logdensity.normalize_chain((reply["position"], reply["aux"]), dim)
    walkers = pos2d.shape[0]
    betas = logdensity.validate_betas(reply["betas"], walkers)
    spec = normalize_c2_aux_spec(reply["aux_spec"], dim)
    validate_c2_aux(spec, aux, walkers, dim, is_1d)
    cold = [w for w, b in enumerate(betas.tolist()) if b == 1.0]
    for w in cold:
        if not np.array_equal(pos2d[w], x0):
            raise ContractError(f"cold walker {w} does not start at warmup_state['x0'] (the parent owns the cold start)")
    try:
        logdensity.canonical_digest(reply["tuning"])
    except ContractError as exc:
        raise ContractError(f"kernel_tuning is not a canonical finite tree: {exc}") from exc
    return C2Init(reply["tuning"], sha, pos2d, aux, is_1d, betas, spec, cold)


def oracle_caps(caps: set[str]) -> set[str]:
    """The capabilities a parent-owned C2 Counter needs for a worker authorized with `caps`:
    "density_only" (refusing gradients in warmup, steps and replay) and "hvp" (when declared)."""
    return set(caps) & {"density_only", "hvp"}


class _CapOracle:
    """What a C2 step worker reaches: the declared capabilities only. Refuses gradients when the
    kernel declared density-only and HVPs it did not declare. Batches reach _serve_op as rows of
    these scalar methods, so they are refused and counted exactly like scalar calls."""

    def __init__(self, oracle: Any, caps: set[str]):
        self._o = oracle
        self._density_only = "density_only" in caps
        self._hvp = "hvp" in caps

    @property
    def exceeded(self) -> str:
        return getattr(self._o, "exceeded", "")

    def log_density(self, theta):
        return self._o.log_density(theta)

    def log_density_gradient(self, theta):
        if self._density_only:
            raise CapabilityError("this kernel declared requires = [] (density only)")
        return self._o.log_density_gradient(theta)

    def hvp(self, theta, v):
        if not self._hvp:
            raise CapabilityError("oracle.hvp is disabled; this kernel did not declare \"hvp\" in requires")
        return self._o.hvp(theta, v)


@dataclass
class StepRecord:
    payload: bytes  # the exact TAG_CMD_C2_STEP request (seed, position, aux)
    seed: int
    result: bytes  # encode_tree({"position", "aux"}) of the reply
    counts: list[int]  # [density, gradient, hvp, hess] the parent served during the step


class C2Stepper:
    """Drives one C2 worker step by step and checks every boundary."""

    def __init__(self, session: v2_ipc.LaneSession, init: C2Init, dim: int):
        self.s = session
        self.init = init
        self.dim = dim
        self.walkers = init.pos2d.shape[0]

    def payload(self, seed: int, pos2d: np.ndarray, aux: Any) -> bytes:
        pos = pos2d[0] if self.init.is_1d else pos2d
        return v2_ipc.encode_tree({"seed": int(seed), "position": pos, "aux": aux})

    def step(self, payload: bytes, pos2d: np.ndarray, counter: Any) -> tuple[np.ndarray, Any, bytes]:
        """One transition; returns (next pos2d, next aux, canonical result bytes)."""
        counter.reset_step()
        reply = self.s.request_tree(v2_ipc.TAG_CMD_C2_STEP, payload, oracle=_CapOracle(counter, self.s.caps),
                                    clear_seen=False)
        if not (isinstance(reply, dict) and set(reply) == {"position", "aux", "tuning_sha"}):
            raise ContractError("malformed transition reply")
        if reply["tuning_sha"] != self.init.tuning_sha:
            raise ContractError("kernel_tuning changed during sampling (it must stay frozen after init_kernel)")
        nxt, aux, _ = logdensity.normalize_chain((reply["position"], reply["aux"]), self.dim,
                                                 expected_walkers=self.walkers, expected_is_1d=self.init.is_1d)
        validate_c2_aux(self.init.aux_spec, aux, self.walkers, self.dim, self.init.is_1d)
        counter.check_step_provenance(pos2d, nxt)
        return nxt, aux, v2_ipc.encode_tree({"position": reply["position"], "aux": reply["aux"]})


def run_c2(target: Any, submission: Path | str, budget: Any, *, seed: int, cost_weights: dict | None,
           strict_sandbox: bool = True, replay: bool = True) -> v2_ipc.IsolatedApproxResult:
    sub = _preflight(submission, cost_weights, strict_sandbox)
    run = _Run("C2", target, budget, cost_weights)
    try:
        if run.max_draws < 2:
            raise _too_small("transitions")
        records: dict[int, StepRecord] = {}
        # The worker's handshake (INIT, DECLARE) comes first, before any oracle call: its declared
        # `requires` picks the parent's warmup and the Counter's capabilities. A density-only kernel
        # (requires = []) gets a density-only warmup on a Counter that refuses gradients.
        with _session(run, "c2", sub, strict_sandbox) as s:
            run.requires, run.confinement = list(s.requires), dict(s.confinement)
            caps = set(s.caps)
            counter = run.new_counter(run.max_evals, oracle_caps(caps))
            # Trusted warmup in the parent, billed on the replicate's Counter.
            w = lane_warmup(counter, caps, num_warmup=run.max_draws, warmup_limit=adapt_share(run.max_evals),
                            rng=_rng(seed, "C2", 0))
            rem = run.max_evals - counter.total_calls
            n_steps = min(run.max_draws, rem // C2_MIN_EVALS_PER_STEP)
            if n_steps < C2_REPLAY_RANDOM_STEPS:
                raise ValueError(f"budget too small to run at least {C2_REPLAY_RANDOM_STEPS} transitions "
                                 "(the replay check needs them)")
            # The steps to replay are fixed now, from OS entropy the worker never sees, so a kernel cannot
            # tell which steps will be checked; only those steps' requests and results are kept.
            replay_rng, entropy = hidden_rng()
            rand, window = replay_plan(n_steps, replay_rng)
            keep = set(rand) | set(window)
            run.diag["replay_entropy"] = entropy
            ws = warmup_state_from(w, per_step=evals_per_step(rem, n_steps))
            run.diag.update(warmup_evals=counter.total_calls, window_closed=ws["window_closed"], n_steps=n_steps,
                            eps=ws["eps"], evals_per_step=ws["evals_per_step"])
            if "density_only" in caps:
                run.diag["warmup_kind"] = "density_only"  # random-walk warmup; eps is its proposal scale
            init_payload = v2_ipc.encode_tree({"warmup_state": ws, "seed": int(seed)})
            step_seeds = np.random.SeedSequence([int(seed) & 0xFFFFFFFFFFFFFFFF, 0xC2, 1]).generate_state(n_steps, np.uint64)
            reply = s.request_tree(v2_ipc.TAG_CMD_C2_INIT, init_payload)  # no oracle: zero calls
            init = validate_c2_init(reply, ws["x0"], run.dim)
            init_bytes = v2_ipc.encode_tree(reply)
            # Hot walkers may start anywhere, but every start is evaluated and billed here: no
            # position the chain holds (and could later hand to a cold walker) is unevaluated.
            for w in range(init.pos2d.shape[0]):
                if w not in init.cold and not math.isfinite(float(counter.log_density(init.pos2d[w]))):
                    raise ContractError(f"hot walker {w} starts where the log density is not finite")
            stepper = C2Stepper(s, init, run.dim)
            pos = init.pos2d
            aux = parent_aux(init.aux_spec, pos.shape[0], run.dim, init.is_1d, _rng(seed, "C2", 3))
            validate_c2_aux(init.aux_spec, aux, pos.shape[0], run.dim, init.is_1d)
            draws = np.empty((n_steps, run.dim), dtype=np.float64)
            for t in range(n_steps):
                payload = stepper.payload(int(step_seeds[t]), pos, aux)
                pos_next, aux_next, result = stepper.step(payload, pos, counter)
                run.check_live("transition()")
                if t in keep:
                    records[t] = StepRecord(payload, int(step_seeds[t]), result, counter.step_counts())
                pos, aux = pos_next, aux_next
                draws[t] = pos[init.cold[0]]
            run.oracle_roundtrips += s.oracle_roundtrips
        run.diag.update(walkers=int(init.pos2d.shape[0]), aux_kind=init.aux_spec["kind"], tuning_sha=init.tuning_sha)
        result = run.finish(draws)
        if replay:
            result.diagnostics["replay"] = replay_c2(target, sub, run.dim, init_payload, init_bytes, records,
                                                     caps, (rand, window), strict_sandbox=strict_sandbox,
                                                     seconds=max(C2_REPLAY_MIN_SECONDS, float(budget.max_seconds)))
        return result
    except BaseException as exc:
        run.annotate(exc)
        raise


def replay_plan(n_steps: int, rng: np.random.Generator, *, n_random: int = C2_REPLAY_RANDOM_STEPS,
                window: int = C2_REPLAY_WINDOW) -> tuple[list[int], list[int]]:
    """Steps to replay, chosen by the parent's hidden RNG: `n_random` distinct random steps and a
    contiguous window of `window` steps (run_c2 refuses fewer than `n_random` steps)."""
    if n_steps < max(n_random, window):
        raise ValueError(f"replay needs at least {max(n_random, window)} steps, got {n_steps}")
    rand = sorted(int(i) for i in rng.choice(n_steps, size=n_random, replace=False))
    start = int(rng.integers(0, n_steps - window + 1))
    return rand, list(range(start, start + window))


def replay_c2(target: Any, sub: Path, dim: int, init_payload: bytes, init_bytes: bytes,
              records: dict[int, StepRecord], caps: set[str], plan: tuple[list[int], list[int]], *,
              strict_sandbox: bool, seconds: float) -> dict:
    """Fresh-process bit-exact replay, unbilled. The new worker must give the same init_kernel
    reply, and for every replayed step the same position, aux (compared as their exact encoded
    bytes) and the same per-step oracle call counts. ContractError on any difference."""
    t0 = time.perf_counter()
    rand, window = plan
    # The replay Counter grants what the scored run's Counter granted (density_only and/or hvp).
    counter = Counter(target, max_evaluations=2**62, max_seconds=seconds, capabilities=oracle_caps(caps))
    with v2_ipc.LaneSession("c2", sub, dim, deadline=time.monotonic() + seconds, strict_sandbox=strict_sandbox,
                            after_candidate=True) as r:
        reply = r.request_tree(v2_ipc.TAG_CMD_C2_INIT, init_payload)
        if v2_ipc.encode_tree(reply) != init_bytes:
            raise ContractError("replay: init_kernel gave a different result in a fresh process")
        init = validate_c2_init(reply, np.asarray(v2_ipc.decode_tree(init_payload)["warmup_state"]["x0"]), dim)
        if set(r.caps) != set(caps):
            raise ContractError("replay: the fresh worker declared different capabilities")
        stepper = C2Stepper(r, init, dim)

        def check(i: int, payload: bytes) -> tuple[np.ndarray, Any]:
            before = v2_ipc.decode_tree(payload)
            pos2d = np.atleast_2d(np.asarray(before["position"], dtype=np.float64))
            nxt, aux, result = stepper.step(payload, pos2d, counter)
            if result != records[i].result:
                raise ContractError(f"replay: step {i} gave a different position or aux in a fresh process")
            if counter.step_counts() != records[i].counts:
                raise ContractError(f"replay: step {i} made {counter.step_counts()} oracle calls in a fresh process, "
                                    f"{records[i].counts} in the run")
            return nxt, aux

        for i in rand:
            check(i, records[i].payload)
        payload = records[window[0]].payload
        for i in window:
            nxt, aux = check(i, payload)
            if i + 1 <= window[-1]:
                payload = stepper.payload(records[i + 1].seed, nxt, aux)
                if payload != records[i + 1].payload:
                    raise ContractError(f"replay: the chain diverged before step {i + 1}")
    return {"random_steps": rand, "window": window, "unbilled_density": counter.density,
            "unbilled_gradient": counter.gradient, "wall_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# C2 exact-draw invariance gate (analytic targets; never scored)
# ---------------------------------------------------------------------------

INVARIANCE_SECONDS = 900.0
INVARIANCE_PER_STEP = (64,)  # evals_per_step values the standalone gate runs (gated eval adds the scored ones)
INVARIANCE_DEFAULTS = {"dim": 6, "n_chains": 48, "k_steps": 16, "adapt_draws": 150, "alpha": 0.001,
                       "warm_evals": 20_000}
INVARIANCE_FAMILIES = ("gaussian_illcond", "funnel", "banana", "student_t", "mixture_crossable")
INVARIANCE_STUDENT_T_NU = 3.0
# Every family has exact draws from pi^beta for every beta in (0, 1] (tempered walkers included),
# except student_t: independent t_nu coordinates make pi^beta integrable only when
# beta (nu + 1) > 1 (beta > 1/4 at nu = 3). A kernel whose ladder goes below that on student_t gets a
# `skipped` student_t entry (passed, no run) only when that ladder is the one it declared on
# gaussian_illcond at the same evals_per_step; the other four families have no such exemption.
# v2_eval.lane_gate_binds rechecks both conditions from the entries' recorded betas.


def invariance_targets(seed: int, dim: int = 6) -> list:
    from . import shapes

    ss = np.random.SeedSequence([int(seed), 0x1A5]).generate_state(5, np.uint32).tolist()
    return [shapes.IllCondGaussian(dim, int(ss[0]), rotated=True, kappa=100.0),
            shapes.NealsFunnel(dim, int(ss[1])),
            shapes.Banana(dim, int(ss[2])),
            shapes.StudentT(dim, int(ss[3]), nu=INVARIANCE_STUDENT_T_NU),
            shapes.GaussianMixture(dim, int(ss[4]), rotated=True, separation=3.0)]


def improper_student_t_skip_ok(entry: dict, reference: dict | None) -> bool:
    """Whether a `skipped` gate entry is the one legitimate skip: student_t, a recorded ladder with
    some beta at which pi^beta is improper, and the same ladder as the gaussian_illcond entry
    (`reference`) at the same evals_per_step."""
    from . import shapes

    betas = entry.get("betas")
    if not (entry.get("target") == "student_t" and isinstance(betas, list) and betas
            and all(isinstance(b, float) and 0.0 < b <= 1.0 for b in betas)):
        return False
    if all(shapes.student_t_tempered_proper(b, INVARIANCE_STUDENT_T_NU) for b in betas):
        return False
    return reference is None or reference.get("betas") == betas


def gate_config(seed: int, per_step_values: tuple[int, ...] | list[int], *, targets: list[str] | None = None,
                **over: Any) -> dict:
    """The configuration a C2 gate ran with; v2_eval.lane_gate_binds compares it with the one a
    promotion needs (default settings, all INVARIANCE_FAMILIES, every scored evals_per_step)."""
    cfg = dict(INVARIANCE_DEFAULTS, **over)
    return {"seed": int(seed), "per_step_values": sorted({int(v) for v in per_step_values}),
            "targets": list(targets if targets is not None else INVARIANCE_FAMILIES), **cfg}


@dataclass
class C2InvarianceReport:
    passed: bool
    reason: str
    submission: str
    seed: int
    source_sha256: str = ""
    strict_sandbox: bool = True
    config: dict = field(default_factory=dict)
    targets: list[dict] = field(default_factory=list)  # one entry per (family, evals_per_step)
    wall_s: float = 0.0

    def to_dict(self) -> dict:
        from .v2_eval import _json_safe

        return _json_safe(asdict(self))


class _Tally:
    """Counts the oracle calls one gate step makes, as [density, gradient, hvp, hess] like
    Counter.step_counts() (replay compares them). A batch arrives as rows, one count each."""

    def __init__(self, oracle: Any):
        self._o = oracle
        self.counts = [0, 0, 0, 0]

    @property
    def exceeded(self) -> str:
        return getattr(self._o, "exceeded", "")

    def log_density(self, theta):
        self.counts[0] += 1
        return self._o.log_density(theta)

    def log_density_gradient(self, theta):
        self.counts[1] += 1
        return self._o.log_density_gradient(theta)

    def hvp(self, theta, v):
        self.counts[2] += 1
        return self._o.hvp(theta, v)


class _GateKernel:
    """(adapt, transition) callables for harness/invariance.py that drive the confined C2 worker:
    adapt runs the parent's warmup (lane_warmup: Stan's, or density-only for requires = []) and the
    worker's zero-oracle init_kernel; transition is
    one parent-observed step (frozen tuning, aux law, lane aux adapter). Every step's request,
    reply and oracle call counts are recorded for the fresh-worker replay."""

    def __init__(self, session: v2_ipc.LaneSession, dim: int, warm_evals: int, per_step: int):
        self.s, self.dim, self.warm_evals, self.per_step = session, dim, warm_evals, per_step
        self.init: C2Init | None = None
        self.init_payload = self.init_bytes = b""
        self.steps: list[StepRecord] = []

    def adapt(self, oracle, budget, rng):
        if self.init is not None:
            raise ContractError("the gate initializes each kernel once")
        w = lane_warmup(oracle, set(self.s.caps), num_warmup=int(budget.draws), warmup_limit=self.warm_evals, rng=rng)
        ws = warmup_state_from(w, per_step=self.per_step)
        self.init_payload = v2_ipc.encode_tree({"warmup_state": ws, "seed": int(rng.integers(0, 2**63))})
        reply = self.s.request_tree(v2_ipc.TAG_CMD_C2_INIT, self.init_payload)
        self.init = validate_c2_init(reply, ws["x0"], self.dim)
        self.init_bytes = v2_ipc.encode_tree(reply)
        pos = self.init.pos2d[0] if self.init.is_1d else self.init.pos2d
        aux = _aux_from_kernel(self.init.aux_spec, self.init.aux, None, rng)
        return self.init.tuning, logdensity.Chain(pos, aux), self.init.betas.tolist(), _gate_aux_spec(self.init.aux_spec)

    def transition(self, _tuning, chain, oracle, rng):
        init = self.init
        pos2d = np.atleast_2d(np.asarray(chain.position, dtype=np.float64))
        seed = int(rng.integers(0, 2**63))
        payload = self._payload(seed, pos2d, _aux_to_kernel(init.aux_spec, chain.aux))
        tally = _Tally(oracle)
        reply = self.s.request_tree(v2_ipc.TAG_CMD_C2_STEP, payload, oracle=_CapOracle(tally, self.s.caps),
                                    clear_seen=False)
        result = self._check(reply)
        self.steps.append(StepRecord(payload, seed, result, list(tally.counts)))
        return logdensity.Chain(np.asarray(reply["position"], dtype=np.float64),
                                _aux_from_kernel(init.aux_spec, reply["aux"], chain.aux))

    def _payload(self, seed: int, pos2d: np.ndarray, aux: Any) -> bytes:
        pos = pos2d[0] if self.init.is_1d else pos2d
        return v2_ipc.encode_tree({"seed": int(seed), "position": pos, "aux": aux})

    def _check(self, reply: Any) -> bytes:
        if not (isinstance(reply, dict) and set(reply) == {"position", "aux", "tuning_sha"}):
            raise ContractError("malformed transition reply")
        if reply["tuning_sha"] != self.init.tuning_sha:
            raise ContractError("kernel_tuning changed during sampling")
        walkers = self.init.pos2d.shape[0]
        _, aux, _ = logdensity.normalize_chain((reply["position"], reply["aux"]), self.dim,
                                               expected_walkers=walkers, expected_is_1d=self.init.is_1d)
        validate_c2_aux(self.init.aux_spec, aux, walkers, self.dim, self.init.is_1d)
        return v2_ipc.encode_tree({"position": reply["position"], "aux": reply["aux"]})


def replay_gate_steps(gk: _GateKernel, target: Any, sub: Path, *, rng: np.random.Generator, strict_sandbox: bool,
                      seconds: float = 300.0) -> dict:
    """Replays, in a fresh worker after the same init request, 10 random recorded gate steps and
    5 consecutive ones (chosen after the run, from hidden entropy). Each must give the same reply
    bytes and the same oracle call counts. ContractError on any difference."""
    n = len(gk.steps)
    rand, window = replay_plan(n, rng)
    with v2_ipc.LaneSession("c2", sub, gk.dim, deadline=time.monotonic() + seconds, strict_sandbox=strict_sandbox,
                            after_candidate=True) as r:
        if v2_ipc.encode_tree(r.request_tree(v2_ipc.TAG_CMD_C2_INIT, gk.init_payload)) != gk.init_bytes:
            raise ContractError("gate replay: init_kernel gave a different result in a fresh process")
        twin = _GateKernel(r, gk.dim, gk.warm_evals, gk.per_step)
        twin.init = gk.init
        for i in rand + window:
            rec = gk.steps[i]
            tally = _Tally(Counter(target, max_evaluations=2**62, max_seconds=seconds,
                                   capabilities=oracle_caps(r.caps)))
            reply = r.request_tree(v2_ipc.TAG_CMD_C2_STEP, rec.payload, oracle=_CapOracle(tally, r.caps),
                                   clear_seen=False)
            if twin._check(reply) != rec.result:
                raise ContractError(f"gate replay: step {i} gave a different position or aux in a fresh process")
            if tally.counts != rec.counts:
                raise ContractError(f"gate replay: step {i} made {tally.counts} oracle calls in a fresh process, "
                                    f"{rec.counts} in the gate")
    return {"passed": True, "steps": n, "random_steps": rand, "window": window}


def check_c2_invariance(submission: Path | str, *, seed: int = 20261202, dim: int = 6, n_chains: int = 48,
                        k_steps: int = 16, adapt_draws: int = 150, alpha: float = 0.001,
                        strict_sandbox: bool = True, targets: list | None = None,
                        per_step_values: tuple[int, ...] | list[int] = INVARIANCE_PER_STEP) -> C2InvarianceReport:
    """Exact-draw global-balance invariance (with declared-aux stationarity, Gandy-Scott ranks
    and an early read) and dispersed-start mixing for a C2 kernel, through the confined step
    worker, on every analytic target for every `evals_per_step` value; then a fresh-worker replay
    of each run's own recorded steps. Pass/fail only: no score, speed-up or efficiency.

    A candidate failure (ABI, contract, budget) is a failed entry, never an exception; a
    SetupError (this host) propagates."""
    import hashlib

    from . import invariance, shapes
    from .v2_eval import SYNTHETIC_COST_WEIGHTS

    sub = _preflight(submission, SYNTHETIC_COST_WEIGHTS, strict_sandbox)
    t0 = time.perf_counter()
    tgts = targets if targets is not None else invariance_targets(seed, dim)
    values = sorted({int(v) for v in per_step_values})
    rep = C2InvarianceReport(passed=False, reason="", submission=str(sub), seed=int(seed),
                             source_sha256=hashlib.sha256(sub.read_bytes()).hexdigest(),
                             strict_sandbox=bool(strict_sandbox),
                             config=gate_config(seed, values, targets=[t.family for t in tgts], dim=int(dim),
                                                n_chains=int(n_chains), k_steps=int(k_steps),
                                                adapt_draws=int(adapt_draws), alpha=float(alpha)))
    failures = []
    for per_step in values:
        reference: dict | None = None  # the gaussian_illcond entry at this evals_per_step
        for k, tgt in enumerate(tgts):
            entry: dict = {"target": tgt.family, "rotated": tgt.rotated, "evals_per_step": per_step}
            gk = None
            try:
                with v2_ipc.LaneSession("c2", sub, tgt.dim, deadline=time.monotonic() + INVARIANCE_SECONDS,
                                        strict_sandbox=strict_sandbox) as s:
                    gk = _GateKernel(s, tgt.dim, INVARIANCE_DEFAULTS["warm_evals"], per_step)
                    # A density-only kernel runs on Counters that refuse gradients (warmup included);
                    # an HVP kernel gets "hvp" on the Counter as well.
                    res = invariance.check_target_invariance(tgt, (gk.adapt, gk.transition), seed=int(seed) + 7919 * k,
                                                             n_chains=n_chains, k_steps=k_steps,
                                                             adapt_draws=adapt_draws, alpha=alpha,
                                                             capabilities=oracle_caps(s.caps))
                entry.update(passed=res.passed, invariance_ok=res.invariance_ok, aux_ok=res.aux_ok,
                             rank_ok=res.rank_ok, mixing_ok=res.mixing_ok, max_z=res.max_z,
                             z_threshold=res.z_threshold, mean_movement_sd=res.mean_movement_sd, reason=res.reason)
                if res.passed:
                    if gk.init is None or len(gk.steps) < C2_REPLAY_RANDOM_STEPS:
                        raise ContractError("the gate recorded too few steps to replay")
                    entry["replay"] = replay_gate_steps(gk, tgt, sub, rng=hidden_rng()[0],
                                                        strict_sandbox=strict_sandbox)
            except SetupError:
                raise
            except shapes.ImproperTemperedTarget as exc:
                # Raised only by the parent's own exact_tempered_draws, for betas it validated.
                entry["betas"] = [float(b) for b in gk.init.betas] if gk is not None and gk.init is not None else None
                if improper_student_t_skip_ok(entry, reference):
                    entry.update(passed=True, skipped=True, reason=f"skipped: {exc}")
                else:
                    entry.update(passed=False, reason=f"{type(exc).__name__}: {exc} (a skip needs student_t and the "
                                 "ladder declared on gaussian_illcond)", replay={"passed": False})
            except Exception as exc:
                entry.update(passed=False, reason=f"{type(exc).__name__}: {exc}",
                             replay=entry.get("replay") or {"passed": False})
            if "betas" not in entry and gk is not None and gk.init is not None:
                entry["betas"] = [float(b) for b in gk.init.betas]
            if tgt.family == "gaussian_illcond" and reference is None:
                reference = entry
            rep.targets.append(entry)
            if not entry["passed"]:
                failures.append(f"{tgt.family} (evals_per_step={per_step}): {entry['reason']}")
    rep.passed = not failures
    rep.reason = "; ".join(failures)
    rep.wall_s = time.perf_counter() - t0
    return rep


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def run_lane(lane: str, target: Any, submission: Path | str, budget: Any, *, seed: int,
             cost_weights: dict | None, strict_sandbox: bool = True) -> v2_ipc.IsolatedApproxResult:
    """One replicate of `lane` on `target`. SetupError for trusted setup failures; ContractError,
    BudgetExceeded, WorkerError or ValueError for candidate failures."""
    if lane == "O":
        return v2_ipc.run_isolated_approximate(target, submission, budget, seed=seed, cost_weights=cost_weights,
                                               strict_sandbox=strict_sandbox)
    runner = {"C1": run_c1, "C2": run_c2, "C3": run_c3}.get(lane)
    if runner is None:
        raise ValueError(f"unknown v2 lane {lane!r} (lanes: {', '.join(LANES)})")
    return runner(target, submission, budget, seed=seed, cost_weights=cost_weights, strict_sandbox=strict_sandbox)
