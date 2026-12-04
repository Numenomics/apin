"""Priced Hessian-vector products (`oracle.hvp`) and batched oracle calls in every lane.

Default run: finite-difference parity of every analytic HVP (SBC families, invariance shapes), the
parent's oracle server on a socket pair, and short isolated runs of lanes O, C1 and C2 that
declare `hvp` and use batches. `-m slow`: HVP parity on real BridgeStan models."""

from __future__ import annotations

import math
import socket
import struct
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from harness import cost, logdensity, shapes, v2_eval, v2_ipc, v2_lanes, v2_sbc
from harness.logdensity import BudgetExceeded, CapabilityError, ContractError, Counter
from harness.v2_ipc import WorkerError

W = v2_eval.SYNTHETIC_COST_WEIGHTS
BUDGET = v2_eval.ApproxBudget(max_draws=300, max_evaluations=5000, max_seconds=60.0)


def _sub(tmp_path: Path, body: str, name: str = "sub.py") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return p


class HGauss:
    """A correlated Gaussian with an exact Hessian-vector product; counts every target call."""

    def __init__(self, dim: int = 4, seed: int = 3):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(dim, dim))
        self.prec = np.linalg.inv(a @ a.T / dim + np.diag(np.linspace(0.5, 2.0, dim)))
        self.mu = rng.normal(size=dim)
        self.dim = dim
        self.calls = {"density": 0, "gradient": 0, "hvp": 0}

    def param_unc_num(self) -> int:
        return self.dim

    def log_density(self, x, propto=False, jacobian=True):
        self.calls["density"] += 1
        d = np.asarray(x) - self.mu
        return float(-0.5 * d @ self.prec @ d)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        self.calls["gradient"] += 1
        d = np.asarray(x) - self.mu
        return float(-0.5 * d @ self.prec @ d), -(self.prec @ d)

    def log_density_hessian_vector_product(self, x, v, propto=False, jacobian=True):
        self.calls["hvp"] += 1
        d = np.asarray(x) - self.mu
        return float(-0.5 * d @ self.prec @ d), -(self.prec @ np.asarray(v))


def _fd_hvp(target, x, v, h=1e-5):
    gp = np.asarray(target.log_density_gradient(x + h * v)[1])
    gm = np.asarray(target.log_density_gradient(x - h * v)[1])
    return (gp - gm) / (2.0 * h)


def _close(hv, ref, tol=1e-6):
    return float(np.max(np.abs(hv - ref))) <= tol * (1.0 + float(np.max(np.abs(ref))))


# ---------------------------------------------------------------------------
# 1. Analytic HVPs: finite-difference parity and safe handling of bad inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", sorted(v2_sbc.FAMILIES))
def test_sbc_family_hvp_matches_finite_differences(family):
    rng = np.random.default_rng(11)
    for index in range(4):
        t = v2_sbc.simulate_instance(family, "hvp-test", 7, index)
        for _ in range(3):
            x = t.theta_true + 0.3 * rng.standard_normal(t.dim)
            v = rng.standard_normal(t.dim)
            lp, hv = t.log_density_hessian_vector_product(x, v)
            assert lp == t.log_density(x)
            assert hv.shape == (t.dim,) and _close(hv, _fd_hvp(t, x, v))
    bad = np.full(t.dim, np.nan)
    lp, hv = t.log_density_hessian_vector_product(bad, np.ones(t.dim))
    assert lp == -math.inf and np.all(np.isnan(hv))
    lp, hv = t.log_density_hessian_vector_product(np.full(t.dim, 1e7), np.ones(t.dim))
    assert lp == -math.inf and np.all(np.isnan(hv))
    lp, hv = t.log_density_hessian_vector_product(t.theta_true, np.full(t.dim, np.inf))
    assert math.isfinite(lp) and np.all(np.isnan(hv))


@pytest.mark.parametrize("target", shapes.make_suite(5, dim=6, include_multimodal=True),
                         ids=lambda t: f"{t.family}-{'rot' if t.rotated else 'axis'}")
def test_shape_hvp_matches_finite_differences(target):
    rng = np.random.default_rng(13)
    for x in target.exact_draws(4, rng):
        v = rng.standard_normal(target.dim)
        lp, hv = target.log_density_hessian_vector_product(x, v)
        assert lp == target.log_density(x)
        assert _close(hv, _fd_hvp(target, x, v))
    lp, hv = target.log_density_hessian_vector_product(np.full(target.dim, np.nan), np.ones(target.dim))
    assert lp == -math.inf and np.all(np.isnan(hv))


def test_shape_hvp_scales_with_the_affine_wrapper_and_rejects_out_of_support():
    rng = np.random.default_rng(2)
    t = shapes.Banana(5, 9, rotated=True, scale_stress=3.0)
    x = t.exact_draws(1, rng)[0]
    v = rng.standard_normal(5)
    assert _close(t.log_density_hessian_vector_product(x, v)[1], _fd_hvp(t, x, v))
    funnel = shapes.NealsFunnel(4, 1)
    out = funnel.from_latent(np.array([50.0, 0.0, 0.0, 0.0]))
    lp, hv = funnel.log_density_hessian_vector_product(out, np.ones(4))
    assert lp == -math.inf and np.all(np.isnan(hv))


# ---------------------------------------------------------------------------
# 2. Capabilities and prices
# ---------------------------------------------------------------------------

def test_requires_authorizes_grad_and_hvp_and_refuses_hess():
    assert v2_ipc.ALLOWED_REQUIRES == ("grad", "hvp")
    assert v2_ipc.authorize_requires([]) == {"density_only"}
    assert v2_ipc.authorize_requires(["grad"]) == set()
    assert v2_ipc.authorize_requires(["grad", "hvp"]) == {"hvp"}
    assert v2_ipc.authorize_requires(["hvp"]) == {"density_only", "hvp"}
    for bad in (["hess"], ["grad", "hess"], ["hvp", "hvp"]):
        with pytest.raises(ContractError):
            v2_ipc.authorize_requires(bad)
    assert v2_lanes.oracle_caps({"density_only", "hvp"}) == {"density_only", "hvp"}
    assert v2_lanes.oracle_caps({"density_only"}) == {"density_only"}
    assert v2_lanes.oracle_caps({"hvp"}) == {"hvp"}
    assert v2_lanes.oracle_caps(set()) == set()


def test_synthetic_weights_price_hvp():
    assert W["r_hvp"] == 4.0
    assert cost.compute_cost(3, 2, W, hvp=5) == 3 + 2.0 * 2 + 4.0 * 5


def test_every_panel_model_prices_hvp():
    import json

    from harness.models import ROOT

    gate = json.loads((ROOT / "autoresearch" / "real_gate.json").read_text())
    table = cost.load()
    for name in gate["required"] + gate["reported"]:
        w = cost.weights_for(name, table)
        assert w.get("r_hvp", 0.0) >= 1.0, f"{name} has no frozen r_hvp"
        assert cost.compute_cost(1, 1, w, hvp=1) > 0


# ---------------------------------------------------------------------------
# 3. The parent's oracle server: billing, batching and errors (socket pair, no worker)
# ---------------------------------------------------------------------------

def _serve(counter, tag: int, payload: bytes, dim: int):
    a, b = socket.socketpair()
    try:
        v2_ipc._serve_op(a, tag, payload, counter, dim, time.monotonic() + 30.0)
        return v2_ipc._recv_frame(b, time.monotonic() + 5.0)
    finally:
        a.close()
        b.close()


def _rows(n: int, dim: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, dim))


def test_hvp_frame_round_trip_bills_one_hvp():
    t = HGauss(3)
    c = Counter(t, max_evaluations=100, max_seconds=30.0, capabilities={"hvp"})
    x, v = _rows(1, 3)[0], np.array([1.0, -2.0, 0.5])
    tag, out = _serve(c, v2_ipc.TAG_OP_HVP, x.tobytes() + v.tobytes(), 3)
    assert tag == v2_ipc.TAG_VAL_HVP and len(out) == 4 * 8
    vals = np.frombuffer(out, dtype="<f8")
    lp, hv = t.log_density_hessian_vector_product(x, v)
    assert vals[0] == lp and vals[1:].tobytes() == hv.tobytes()
    assert (c.density, c.gradient, c.hvp_calls) == (0, 0, 1)
    with pytest.raises(ContractError, match="hvp call"):
        _serve(c, v2_ipc.TAG_OP_HVP, x.tobytes(), 3)


def test_undeclared_hvp_and_any_hess_are_capability_errors():
    t = HGauss(3)
    c = Counter(t, max_evaluations=100, max_seconds=30.0, capabilities=set())
    x = np.zeros(3)
    tag, msg = _serve(c, v2_ipc.TAG_OP_HVP, x.tobytes() + x.tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_CAP and b"hvp" in msg
    tag, _ = _serve(c, v2_ipc.TAG_OP_HESS, x.tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_CAP
    assert c.total_calls == 0 and t.calls["hvp"] == 0
    # In C2 the declared capabilities are enforced by _CapOracle even when the Counter has "hvp".
    c2 = Counter(t, max_evaluations=100, max_seconds=30.0, capabilities={"hvp"})
    tag, _ = _serve(v2_lanes._CapOracle(c2, set()), v2_ipc.TAG_OP_HVP, x.tobytes() + x.tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_CAP and c2.hvp_calls == 0


def test_batches_match_scalar_calls_bit_for_bit_and_bill_every_row():
    t = HGauss(4)
    c = Counter(t, max_evaluations=1000, max_seconds=30.0, capabilities=set())
    rows = _rows(9, 4)
    tag, out = _serve(c, v2_ipc.TAG_OP_DENSITY_BATCH, rows.tobytes(), 4)
    assert tag == v2_ipc.TAG_VAL_DENSITY_BATCH and c.density == 9
    lps = np.frombuffer(out, dtype="<f8")
    assert lps.tobytes() == np.array([c.log_density(r) for r in rows]).tobytes()
    tag, out = _serve(c, v2_ipc.TAG_OP_GRAD_BATCH, rows.tobytes(), 4)
    assert tag == v2_ipc.TAG_VAL_GRAD_BATCH and c.gradient == 9 and len(out) == 9 * 5 * 8
    vals = np.frombuffer(out, dtype="<f8")
    pairs = [c.log_density_gradient(r) for r in rows]
    assert vals[:9].tobytes() == np.array([p[0] for p in pairs]).tobytes()
    assert vals[9:].reshape(9, 4).tobytes() == np.array([p[1] for p in pairs]).tobytes()
    assert (c.density, c.gradient) == (18, 18)
    assert cost.compute_cost(c.density, c.gradient, W) == 18 + 2.0 * 18


def test_batch_validation_never_bills_a_bad_request():
    c = Counter(HGauss(3), max_evaluations=1000, max_seconds=30.0, capabilities=set())
    bad = _rows(3, 3)
    bad[1, 2] = np.nan
    tag, msg = _serve(c, v2_ipc.TAG_OP_DENSITY_BATCH, bad.tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_VALUE and b"finite" in msg and c.total_calls == 0
    for payload in (b"", _rows(2, 3).tobytes()[:-8]):
        with pytest.raises(ContractError, match="batched oracle call"):
            _serve(c, v2_ipc.TAG_OP_GRAD_BATCH, payload, 3)
    c1 = Counter(HGauss(1), max_evaluations=10**6, max_seconds=30.0, capabilities=set())
    with pytest.raises(ContractError, match="rows"):
        _serve(c1, v2_ipc.TAG_OP_DENSITY_BATCH, np.zeros(v2_ipc.MAX_BATCH_ROWS + 1).tobytes(), 1)
    assert c.total_calls == 0 and c1.total_calls == 0


def test_budget_exceeded_mid_batch_aborts_and_stays_sticky():
    t = HGauss(3)
    c = Counter(t, max_evaluations=5, max_seconds=30.0, capabilities=set())
    tag, msg = _serve(c, v2_ipc.TAG_OP_DENSITY_BATCH, _rows(10, 3).tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_BUDGET and b"evaluations" in msg
    assert c.density == 5 and t.calls["density"] == 5 and c.exceeded
    tag, _ = _serve(c, v2_ipc.TAG_OP_DENSITY, np.zeros(3).tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_BUDGET and c.density == 5


def test_density_only_refuses_a_gradient_batch_before_any_row():
    c = Counter(HGauss(3), max_evaluations=100, max_seconds=30.0, capabilities={"density_only"})
    tag, _ = _serve(c, v2_ipc.TAG_OP_GRAD_BATCH, _rows(4, 3).tobytes(), 3)
    assert tag == v2_ipc.TAG_ERR_CAP and c.total_calls == 0
    tag, _ = _serve(c, v2_ipc.TAG_OP_DENSITY_BATCH, _rows(4, 3).tobytes(), 3)
    assert tag == v2_ipc.TAG_VAL_DENSITY_BATCH and c.density == 4


def test_c2_tally_counts_batches_as_rows_and_hvp_separately():
    t = HGauss(3)
    c = Counter(t, max_evaluations=1000, max_seconds=30.0, capabilities={"hvp"})
    c.reset_step()
    tally = v2_lanes._Tally(c.oracle())
    capped = v2_lanes._CapOracle(tally, {"hvp"})
    _serve(capped, v2_ipc.TAG_OP_DENSITY_BATCH, _rows(6, 3).tobytes(), 3)
    _serve(capped, v2_ipc.TAG_OP_GRAD_BATCH, _rows(2, 3).tobytes(), 3)
    _serve(capped, v2_ipc.TAG_OP_HVP, np.zeros(6).tobytes(), 3)
    assert tally.counts == [6, 2, 1, 0] == c.step_counts()


def test_in_process_oracle_batches_are_scalar_calls():
    t = HGauss(3)
    c = Counter(t, max_evaluations=1000, max_seconds=30.0, capabilities=set())
    o = c.oracle()
    rows = _rows(5, 3)
    assert o.log_density_batch(rows).tobytes() == np.array([t.log_density(r) for r in rows]).tobytes()
    lps, grads = o.log_density_gradient_batch(rows)
    assert lps.shape == (5,) and grads.shape == (5, 3)
    assert (c.density, c.gradient) == (5, 5)
    with pytest.raises(ValueError):
        o.log_density_batch(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        o.log_density_batch(np.full((2, 3), np.inf))
    dense = Counter(t, max_evaluations=1000, max_seconds=30.0, capabilities={"density_only"})
    with pytest.raises(CapabilityError):
        dense.oracle().log_density_gradient_batch(rows)
    small = Counter(t, max_evaluations=3, max_seconds=30.0, capabilities=set())
    with pytest.raises(BudgetExceeded):
        small.log_density_batch(rows)
    assert small.density == 3 and small.exceeded


# ---------------------------------------------------------------------------
# 4. Confined workers: lanes O, C1, C2
# ---------------------------------------------------------------------------

O_HVP = """
import numpy as np
requires = ["grad", "hvp"]

def approximate(oracle, budget, rng):
    x = np.zeros(oracle.dim)
    v = np.arange(oracle.dim, dtype=float) + 1.0
    lp, hv = oracle.hvp(x, v)
    lp2, hv2 = oracle.hvp(x + 0.5, v)
    g = oracle.log_density_gradient(x)[1]
    out = np.zeros((4, oracle.dim))
    out[0], out[1], out[2, 0], out[3] = hv, hv2, lp, g
    return out, None
"""


def test_track_o_declared_hvp_is_served_and_billed_at_r_hvp(tmp_path):
    t = HGauss(4)
    res = v2_ipc.run_isolated_approximate(t, _sub(tmp_path, O_HVP), BUDGET, seed=1, cost_weights=W)
    v = np.arange(4, dtype=float) + 1.0
    assert res.draws[0].tobytes() == t.log_density_hessian_vector_product(np.zeros(4), v)[1].tobytes()
    assert (res.density_evals, res.gradient_evals, res.hvp_evals, res.hess_evals) == (0, 1, 2, 0)
    assert res.cost == pytest.approx(2.0 * 1 + 4.0 * 2)
    assert res.requires == ["grad", "hvp"]
    # A model without a frozen r_hvp cannot price the run: never a default weight.
    with pytest.raises(ValueError, match="r_hvp"):
        v2_ipc.run_isolated_approximate(HGauss(4), _sub(tmp_path, O_HVP, "b.py"), BUDGET, seed=1,
                                        cost_weights={"r_grad": 2.0})


O_UNDECLARED = """
import numpy as np
requires = REQ

def approximate(oracle, budget, rng):
    flags = []
    for call in (lambda: oracle.hvp(np.zeros(oracle.dim), np.ones(oracle.dim)),
                 lambda: oracle.hess(np.zeros(oracle.dim)),
                 lambda: oracle.log_density_gradient(np.zeros(oracle.dim))):
        try:
            call()
            flags.append(0.0)
        except Exception as exc:
            flags.append(1.0 if type(exc).__name__ == "RemoteCapabilityError" else 0.5)
    out = np.zeros((3, oracle.dim))
    out[:, 0] = flags
    return out, None
"""


def test_track_o_refuses_undeclared_hvp_and_every_hess(tmp_path):
    t = HGauss(3)
    res = v2_ipc.run_isolated_approximate(t, _sub(tmp_path, O_UNDECLARED.replace("REQ", '["grad"]')), BUDGET,
                                          seed=1, cost_weights=W)
    assert res.draws[:, 0].tolist() == [1.0, 1.0, 0.0] and res.hvp_evals == 0 and t.calls["hvp"] == 0
    # ["hvp"] alone: HVPs work, gradients stay refused.
    res = v2_ipc.run_isolated_approximate(t, _sub(tmp_path, O_UNDECLARED.replace("REQ", '["hvp"]'), "h.py"), BUDGET,
                                          seed=1, cost_weights=W)
    assert res.draws[:, 0].tolist() == [0.0, 1.0, 1.0] and res.hvp_evals == 1 and res.gradient_evals == 0
    with pytest.raises(ContractError, match="'hess' is not permitted"):
        v2_ipc.run_isolated_approximate(t, _sub(tmp_path, O_UNDECLARED.replace("REQ", '["grad", "hess"]'), "x.py"),
                                        BUDGET, seed=1, cost_weights=W)


O_BATCH = """
import numpy as np
requires = REQ

def approximate(oracle, budget, rng):
    X = rng.standard_normal((7, oracle.dim))
    lps = oracle.log_density_batch(X)
    same = lps.shape == (7,) and lps.tobytes() == np.array([oracle.log_density(r) for r in X]).tobytes()
    grad_ok = 0.0
    try:
        lb, gb = oracle.log_density_gradient_batch(X)
        pairs = [oracle.log_density_gradient(r) for r in X]
        grad_ok = float(gb.shape == (7, oracle.dim) and lb.tobytes() == np.array([p[0] for p in pairs]).tobytes()
                        and gb.tobytes() == np.array([p[1] for p in pairs]).tobytes())
    except Exception as exc:
        grad_ok = -1.0 if type(exc).__name__ == "RemoteCapabilityError" else -2.0
    errs = []
    for bad in (np.zeros((0, oracle.dim)), np.zeros(oracle.dim), np.full((2, oracle.dim), np.nan),
                np.zeros((2, oracle.dim + 1))):
        try:
            oracle.log_density_batch(bad)
            errs.append(0.0)
        except ValueError:
            errs.append(1.0)
    out = np.zeros((3, oracle.dim))
    out[0, 0], out[1, 0] = float(same), grad_ok
    out[2, :4] = errs
    return out, None
"""


def test_track_o_batches_are_bit_identical_to_scalar_calls_and_billed_per_row(tmp_path):
    t = HGauss(4)
    res = v2_ipc.run_isolated_approximate(t, _sub(tmp_path, O_BATCH.replace("REQ", '["grad"]')), BUDGET, seed=2,
                                          cost_weights=W)
    assert res.draws[0, 0] == 1.0 and res.draws[1, 0] == 1.0 and res.draws[2].tolist() == [1.0] * 4
    assert (res.density_evals, res.gradient_evals) == (14, 14) == (t.calls["density"], t.calls["gradient"])
    assert res.cost == pytest.approx(14 + 2.0 * 14)
    # density only: the density batch works, the gradient batch is a capability error
    t2 = HGauss(4)
    res = v2_ipc.run_isolated_approximate(t2, _sub(tmp_path, O_BATCH.replace("REQ", "[]"), "d.py"), BUDGET, seed=2,
                                          cost_weights=W)
    assert res.draws[0, 0] == 1.0 and res.draws[1, 0] == -1.0
    assert (res.density_evals, res.gradient_evals, t2.calls["gradient"]) == (14, 0, 0)


def test_track_o_budget_overrun_inside_a_batch_is_the_candidates_failure(tmp_path):
    greedy = """
    import numpy as np
    def approximate(oracle, budget, rng):
        try:
            oracle.log_density_batch(np.zeros((10, oracle.dim)))
        except Exception:
            pass
        return np.zeros((2, oracle.dim)) + np.arange(2)[:, None], None
    """
    t = HGauss(3)
    small = v2_eval.ApproxBudget(max_draws=10, max_evaluations=5, max_seconds=30.0)
    with pytest.raises(BudgetExceeded, match="caught the error") as info:
        v2_ipc.run_isolated_approximate(t, _sub(tmp_path, greedy), small, seed=1, cost_weights=W)
    assert info.value.v2_partial["density_evals"] == 5 and t.calls["density"] == 5


C1_HVP = """
import numpy as np
requires = ["grad", "hvp"]

def adapt_metric(oracle, budget, rng):
    x0 = np.zeros(oracle.dim)
    lps, grads = oracle.log_density_gradient_batch(rng.standard_normal((4, oracle.dim)))
    _, hv = oracle.hvp(x0, np.ones(oracle.dim))
    return {"eps": 0.5, "inv_m": np.ones(oracle.dim)}, x0
"""


def test_c1_adaptation_can_use_hvp_and_batches(tmp_path):
    res = v2_lanes.run_c1(HGauss(3), _sub(tmp_path, C1_HVP), BUDGET, seed=3, cost_weights=W)
    assert res.hvp_evals == 1 and res.diagnostics["adapt_evals"] == 5
    assert res.cost == pytest.approx(res.density_evals + 2.0 * res.gradient_evals + 4.0 * res.hvp_evals)


C2_HVP = """
import numpy as np
requires = REQ

def init_kernel(warmup_state, rng):
    x0 = np.asarray(warmup_state["x0"], dtype=float)
    return {"s": 0.3}, (x0.copy(), None), [1.0], "none"

def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=float)
    prop = x + tuning["s"] * rng.standard_normal(x.shape)
    lp0, lp1 = oracle.log_density_batch(np.stack([x, prop]))
    oracle.hvp(x, np.ones(x.shape))
    return (prop if np.log(rng.uniform()) < lp1 - lp0 else x), None
"""


def test_c2_kernel_with_batches_and_hvp_replays_bit_for_bit(tmp_path):
    res = v2_lanes.run_c2(HGauss(3), _sub(tmp_path, C2_HVP.replace("REQ", '["grad", "hvp"]')), BUDGET, seed=4,
                          cost_weights=W)
    n = res.diagnostics["n_steps"]
    assert res.hvp_evals == n and res.density_evals == 2 * n
    replay = res.diagnostics["replay"]
    assert replay["unbilled_density"] == 2 * 15
    assert res.cost == pytest.approx(res.density_evals + 2.0 * res.gradient_evals + 4.0 * res.hvp_evals)


def test_c2_kernel_without_declared_hvp_is_refused(tmp_path):
    with pytest.raises(WorkerError, match="hvp"):
        v2_lanes.run_c2(HGauss(3), _sub(tmp_path, C2_HVP.replace("REQ", '["grad"]')), BUDGET, seed=4,
                        cost_weights=W)


def test_c2_invariance_gate_serves_hvp_and_batches(tmp_path):
    sub = _sub(tmp_path, C2_HVP.replace("REQ", '["grad", "hvp"]'))
    tgt = shapes.IllCondGaussian(3, 5, rotated=True, kappa=4.0)
    rep = v2_lanes.check_c2_invariance(sub, dim=3, n_chains=16, k_steps=12, adapt_draws=60, targets=[tgt])
    entry = rep.targets[0]
    assert "CapabilityError" not in entry["reason"]
    assert entry["passed"], entry["reason"]
    assert entry["replay"]["passed"] is True


# ---------------------------------------------------------------------------
# 5. Real BridgeStan models (slow)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("name", ["blr", "eight_schools_noncentered"])
def test_bridgestan_hvp_matches_finite_differences_and_is_billed(name):
    from harness import v2_targets

    target = v2_targets.load_stan_target(name)
    st = target.sampling_target()
    assert target.cost_weights.get("r_hvp", 0.0) >= 1.0
    rng = np.random.default_rng(5)
    for _ in range(4):
        x = 0.5 * rng.standard_normal(st.param_unc_num())
        v = rng.standard_normal(st.param_unc_num())
        lp, hv = st.log_density_hessian_vector_product(x, v)
        assert lp == st.log_density(x)
        assert _close(hv, _fd_hvp(st, x, v), tol=1e-5)
    c = Counter(st, max_evaluations=10, max_seconds=60.0, capabilities={"hvp"})
    lp, hv = c.hvp(x, v)
    assert c.hvp_calls == 1 and hv.tobytes() == st.log_density_hessian_vector_product(x, v)[1].tobytes()
    assert cost.compute_cost(0, 0, target.cost_weights, hvp=1) == target.cost_weights["r_hvp"]
