"""Tests for the Slice 2 adapt/transition kernel ABI, canonical tuning, aux_spec, per-step
provenance, frozen-kernel replay, capability gating, and subprocess isolation."""

import math
from pathlib import Path

import numpy as np
import pytest

from harness import logdensity
from harness.logdensity import (
    BudgetExceeded,
    CapabilityError,
    ContractError,
    Counter,
    check_imports,
)

EXAMPLES = Path(__file__).parent.parent / "examples" / "samplers"


class FakeModel:
    """Standard normal in 3D that rejects x[0] > 5, supporting grad/hvp/hess."""

    def param_unc_num(self):
        return 3

    def log_density(self, x, propto, jacobian):
        if x[0] > 5:
            raise RuntimeError("normal_lpdf: domain error")
        return -0.5 * float(x @ x)

    def log_density_gradient(self, x, propto, jacobian):
        return self.log_density(x, propto, jacobian), -np.asarray(x, dtype=float)

    def log_density_hessian_vector_product(self, x, v, propto, jacobian):
        return self.log_density(x, propto, jacobian), -np.asarray(v, dtype=float)

    def log_density_hessian(self, x, propto, jacobian):
        lp, g = self.log_density_gradient(x, propto, jacobian)
        return lp, g, -np.eye(3, dtype=float)


def _stay_adapt(oracle, budget, rng):
    x0 = rng.uniform(-1.0, 1.0, size=oracle.dim)
    oracle.log_density(x0)
    return {"step": 0.1, "scale": np.ones(oracle.dim)}, (x0, None), [1.0], "none"


def _stay_transition(tuning, chain, oracle, rng):
    return chain.position, None


def test_counter_counts_and_enforces_budget():
    c = Counter(FakeModel(), max_evaluations=5, max_seconds=60)
    for _ in range(3):
        c.log_density(np.zeros(3))
    c.log_density_gradient(np.ones(3))
    lp, g = c.log_density_gradient(np.ones(3))
    assert (c.density, c.gradient) == (3, 2)
    assert lp == -1.5 and np.array_equal(g, -np.ones(3))
    with pytest.raises(BudgetExceeded):
        c.log_density(np.zeros(3))
    assert c.exceeded and c.total_calls == 5


def test_oracle_capabilities_block_unpriced_hvp_and_hess():
    c = Counter(FakeModel(), max_evaluations=20, max_seconds=60)
    o = c.oracle()
    assert o.block_shape is None
    with pytest.raises(CapabilityError):
        o.hvp(np.zeros(3), np.ones(3))
    with pytest.raises(CapabilityError):
        o.hess(np.zeros(3))

    c2 = Counter(FakeModel(), max_evaluations=20, max_seconds=60,
                 capabilities={"hvp", "hess", "block_shape"}, block_shape=((3,),))
    o2 = c2.oracle()
    assert o2.block_shape == ((3,),)
    lp, hv = o2.hvp(np.zeros(3), np.ones(3))
    assert lp == 0.0 and np.array_equal(hv, -np.ones(3))
    lp, g, h = o2.hess(np.zeros(3))
    assert lp == 0.0 and np.array_equal(h, -np.eye(3))
    assert (c2.hvp_calls, c2.hess_calls) == (1, 1)


def test_oracle_exposes_no_counter_or_model():
    c = Counter(FakeModel(), max_evaluations=20, max_seconds=60)
    o = c.oracle()
    for name in ("log_density", "log_density_gradient", "hvp", "hess"):
        f = getattr(o, name)
        assert not any(hasattr(f, a) for a in ("__self__", "model", "counter", "budget", "step_seen"))
    with pytest.raises(AttributeError):
        o.dim = 99


def test_rejected_point_is_charged_and_not_recorded():
    c = Counter(FakeModel(), max_evaluations=10, max_seconds=60)
    bad = np.array([6.0, 0.0, 0.0])
    assert c.log_density(bad) == -math.inf
    lp, g = c.log_density_gradient(bad)
    assert lp == -math.inf and np.all(np.isnan(g))
    assert c.density + c.gradient == 2 and len(c.step_seen) == 0


def test_import_lint_and_examples():
    for src in (
        "import os",
        "from subprocess import run",
        "from . import helper",
        "eval('1')",
        "open('x')",
        "locals()",
        "dir()",
        "setattr(x, 'a', 1)",
        "x.__globals__",
        "x.__subclasses__()",
        "getattr(x, '__globals__')",
        "getattr(x, name)",
    ):
        with pytest.raises(ImportError):
            check_imports(src)
    # Non-dunder constant getattr (e.g. getattr(budget, 'draws', 100)) remains allowed
    check_imports("getattr(budget, 'draws', 100)\n")
    # Oversized submission rejected
    with pytest.raises(ImportError, match="exceeding cap"):
        check_imports("# " + ("a" * (logdensity.MAX_SOURCE_BYTES + 10)))
    for f in EXAMPLES.glob("*.py"):
        check_imports(f.read_text())


def test_invalid_betas_and_aux_rejected():
    with pytest.raises(ContractError, match="beta must equal 1.0"):
        logdensity.validate_betas([0.5], walkers=1)
    with pytest.raises(ContractError, match="unit norm"):
        logdensity.validate_aux({"kind": "unit_sphere", "dim": 3}, np.array([2.0, 0.0, 0.0]), walkers=1, dim=3,
                                is_1d=True)

    # Review 2 #3: validate numerical parameters in normal/unit_sphere/uniform_discrete aux_spec
    for bad_spec in (
        {"kind": "normal", "diag": [-1.0, 1.0, 1.0]},
        {"kind": "normal", "diag": [1.0, 1.0]},  # wrong shape
        {"kind": "normal", "cov": np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])},  # non-SPD
        {"kind": "normal", "cov": np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])},  # asymmetric
        {"kind": "normal", "diag": [1.0, 1.0, 1.0], "cov": np.eye(3)},  # both diag and cov
        {"kind": "normal", "mean": [1.0, 2.0]},  # wrong shape
        {"kind": "unit_sphere", "dim": 1},
        {"kind": "uniform_discrete", "k": True},
    ):
        with pytest.raises(ContractError):
            logdensity.validate_aux_spec(bad_spec, dim=3)
