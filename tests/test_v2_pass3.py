"""Pass 3 tests: component lanes C1, C2, C3, the shared fresh-data checks and the release fingerprint.

Default run: unit tests and short isolated runs on synthetic targets. `-m slow`: real BridgeStan
`blr` runs of every lane's start.py through `apin v2 eval --lane <L>`, full 3-family SBC for each
lane's baseline and the GHMC positive control, and the full C2 invariance gate."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from harness import logdensity, stan_warmup, v2_eval, v2_fingerprint, v2_ipc, v2_lanes, v2_nuts, v2_panel, v2_sbc
from harness.logdensity import BudgetExceeded, ContractError
from harness.models import ROOT
from harness.v2_ipc import WorkerError

LANES_DIR = ROOT / "autoresearch" / "lanes"
CONTROLS = ROOT / "examples" / "v2_controls"
W = v2_eval.SYNTHETIC_COST_WEIGHTS
BUDGET = v2_eval.ApproxBudget(max_draws=300, max_evaluations=5000, max_seconds=60.0)
SMALL_SBC = v2_eval.ApproxBudget(max_draws=200, max_evaluations=2400, max_seconds=60.0)


def _start(lane: str) -> Path:
    return LANES_DIR / lane / "start.py"


def _sub(tmp_path: Path, body: str, name: str = "sub.py") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return p


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"t_{path.parent.name}_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Gauss:
    """A correlated Gaussian target with call counting (the parent's view of every evaluation)."""

    def __init__(self, dim: int = 4, seed: int = 3, limit: float | None = None):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(dim, dim))
        self.cov = a @ a.T / dim + np.diag(np.linspace(0.5, 2.0, dim))
        self.prec = np.linalg.inv(self.cov)
        self.mu = rng.normal(size=dim)
        self.dim = dim
        self.limit = limit
        self.calls = 0

    def param_unc_num(self) -> int:
        return self.dim

    def _ok(self, x) -> bool:
        return self.limit is None or float(x[0]) < self.limit

    def log_density(self, x, propto=False, jacobian=True):
        self.calls += 1
        if not self._ok(x):
            return -math.inf
        d = np.asarray(x) - self.mu
        return float(-0.5 * d @ self.prec @ d)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        self.calls += 1
        d = np.asarray(x) - self.mu
        if not self._ok(x):
            return -math.inf, np.full(self.dim, math.nan)
        return float(-0.5 * d @ self.prec @ d), -(self.prec @ d)


def _core(text: str) -> str:
    a = text.index("from __future__ import annotations")
    marker = "# ---- end of the shared Stan warmup core"
    b = text.index("----\n", text.index(marker) + len(marker)) + len("----\n")
    return text[a:b]


# ---------------------------------------------------------------------------
# 0. Shared plumbing: lane files, tree codec, warmup refactor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lane", ["C1", "C2", "C3"])
def test_lane_files_are_self_contained_and_share_the_audited_warmup_core(lane):
    start = _start(lane).read_text()
    assert (LANES_DIR / lane / "submission.py").read_text() == start
    assert _core(start) == _core((ROOT / "harness" / "stan_warmup.py").read_text())
    logdensity.check_imports(start)
    assert (LANES_DIR / lane / "program.md").is_file()
    for ctl in ("c2_nonreversible_ghmc.py", "c2_broken_ula.py", "c3_tail_defect.py"):
        logdensity.check_imports((CONTROLS / ctl).read_text())


def test_tree_codec_round_trips_exactly_and_refuses_unsafe_values():
    tree = {"eps": 0.1 + 0.2, "neg0": -0.0, "nan": math.nan, "inf": -math.inf, "ints": np.arange(3),
            "m": np.eye(2, dtype=np.float32), "b": np.array([True, False]), "nested": [(1, "a"), {"k": None}],
            "s": np.float64(1e-300)}
    enc = v2_ipc.encode_tree(tree)
    dec = v2_ipc.decode_tree(enc)
    assert v2_ipc.encode_tree(dec) == enc  # idempotent: digests agree on both sides
    assert dec["eps"] == 0.1 + 0.2 and math.copysign(1.0, dec["neg0"]) < 0 and math.isnan(dec["nan"])
    assert dec["m"].dtype == np.float64 and dec["ints"].dtype == np.int64 and dec["nested"][0] == [1, "a"]
    for bad in ({1: 2}, {"__nd__": 1}, object(), np.array(["x"]), np.array([1 + 2j])):
        with pytest.raises(v2_ipc.TreeError):
            v2_ipc.encode_tree(bad)
    for raw in (b'{"__nd__":"<f8","shape":[2],"b64":"AAAA"}', b'{"__nd__":"<c16","shape":[],"b64":""}',
                b"not json", b'{"__nd__":"<f8","shape":[1],"b64":"AAAAAAAAAAA=","x":1}'):
        with pytest.raises(v2_ipc.TreeError):
            v2_ipc.decode_tree(raw)


def test_warmup_refactor_keeps_track_o_draws_and_reports_the_window_mean():
    t = Gauss(4)
    w = v2_lanes.parent_warmup(t, num_warmup=200, warmup_limit=2000, rng=np.random.default_rng(1))
    assert w["window_mean"] is not None and w["windows"] and w["warmup_calls"] <= 2000
    short = v2_lanes.parent_warmup(Gauss(4), num_warmup=15, warmup_limit=2000, rng=np.random.default_rng(1))
    assert short["window_mean"] is None and short["windows"] == []  # under 20 iterations: no window


# ---------------------------------------------------------------------------
# 1. Lane C1
# ---------------------------------------------------------------------------

def test_c1_metric_revalidation_accepts_three_kinds_and_rejects_defects():
    d = 3
    ok = v2_lanes.validate_metric({"eps": 0.5, "inv_m": np.ones(d)}, d)
    assert ok["kind"] == "diag"
    chol = np.array([[1.0, 0, 0], [0.2, 0.9, 0], [0.1, -0.3, 1.1]])
    assert v2_lanes.validate_metric({"eps": 0.5, "inv_m_chol": chol}, d)["kind"] == "chol"
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(d, 2)))
    lr = {"eps": 0.5, "inv_m_diag": np.ones(d), "low_rank_u": q, "low_rank_eigs": np.array([2.0, 0.5])}
    assert v2_lanes.validate_metric(lr, d)["kind"] == "low_rank"
    bad = [
        {"eps": 0.5, "inv_m_diag": np.ones(d), "low_rank_u": q * 1.1, "low_rank_eigs": np.array([2.0, 0.5])},  # not orthonormal
        {"eps": 0.5, "inv_m_chol": chol.T},  # upper triangular
        {"eps": 0.5, "inv_m_chol": chol * np.array([1, -1, 1])},  # negative diagonal
        {"eps": 0.5, "inv_m": np.array([1.0, np.nan, 1.0])},
        {"eps": 0.5, "inv_m": np.array([1.0, 0.0, 1.0])},
        {"eps": 11.0, "inv_m": np.ones(d)},
        {"eps": 0.5, "inv_m": np.ones(d), "inv_m_chol": chol},  # two kinds
        {"eps": "x", "inv_m": np.ones(d)},
        [0.5],
    ]
    for m in bad:
        with pytest.raises(ContractError):
            v2_lanes.validate_metric(m, d)


C1_ZERO = """
import numpy as np
requires = ["grad"]
def adapt_metric(oracle, budget, rng):
    return {"eps": 0.4, "inv_m": np.ones(oracle.dim)}, np.zeros(oracle.dim) + XSTART
"""


def test_c1_charges_x0_and_samples_in_the_parent_on_the_same_counter(tmp_path):
    t = Gauss(4)
    res = v2_lanes.run_c1(t, _sub(tmp_path, C1_ZERO.replace("XSTART", "0.0")), BUDGET, seed=5, cost_weights=W)
    assert res.diagnostics["adapt_evals"] == 0  # the submission called nothing
    n, depth = stan_warmup.sampling_schedule(BUDGET.max_evaluations - 1, BUDGET.max_draws)
    assert res.n_draws == n and res.diagnostics["sample_depth"] == depth
    assert res.gradient_evals == t.calls <= BUDGET.max_evaluations  # every call billed, x0 included
    assert res.gradient_evals >= 1 + n
    assert res.lane == "C1" and res.cost == 2.0 * res.gradient_evals


def test_c1_rejects_a_nonfinite_or_out_of_support_x0(tmp_path):
    with pytest.raises(ContractError, match="x0"):
        v2_lanes.run_c1(Gauss(4), _sub(tmp_path, C1_ZERO.replace("XSTART", "np.nan")), BUDGET, seed=5, cost_weights=W)
    t = Gauss(4, limit=1.0)  # log density is -inf where x[0] >= 1
    with pytest.raises(ContractError, match="non-finite log density"):
        v2_lanes.run_c1(t, _sub(tmp_path, C1_ZERO.replace("XSTART", "5.0"), "b.py"), BUDGET, seed=5, cost_weights=W)
    assert t.calls == 1  # the parent evaluated (and billed) x0 before refusing it


def test_c1_abi_forbids_other_seams(tmp_path):
    both = C1_ZERO.replace("XSTART", "0.0") + "\ndef transition(t, c, o, r):\n    return c\n"
    with pytest.raises(WorkerError, match="forbids"):
        v2_lanes.run_c1(Gauss(4), _sub(tmp_path, both), BUDGET, seed=1, cost_weights=W)
    approx = "import numpy as np\ndef approximate(o, b, r):\n    return np.zeros((2, o.dim)), None\n"
    with pytest.raises(WorkerError, match="adapt_metric"):
        v2_lanes.run_c1(Gauss(4), _sub(tmp_path, approx, "a.py"), BUDGET, seed=1, cost_weights=W)


def test_c1_adaptation_share_is_enforced_even_when_swallowed(tmp_path):
    greedy = """
    import numpy as np
    def adapt_metric(oracle, budget, rng):
        for _ in range(10 ** 6):
            try:
                oracle.log_density(np.zeros(oracle.dim))
            except Exception:
                break
        return {"eps": 0.4, "inv_m": np.ones(oracle.dim)}, np.zeros(oracle.dim)
    """
    with pytest.raises(BudgetExceeded, match="caught the error"):
        v2_lanes.run_c1(Gauss(4), _sub(tmp_path, greedy), BUDGET, seed=1, cost_weights=W)


def test_c1_baseline_adapt_metric_is_the_parent_warmup():
    c1 = _load(_start("C1"))

    class O:
        def __init__(self, t):
            self.t, self.dim = t, t.dim

        def log_density_gradient(self, x):
            return self.t.log_density_gradient(x)

    b = v2_ipc.WorkerBudget(300, 2000, 30.0)
    metric, x0 = c1.adapt_metric(O(Gauss(4)), b, np.random.default_rng(9))
    w = v2_lanes.parent_warmup(Gauss(4), num_warmup=300, warmup_limit=2000, rng=np.random.default_rng(9))
    assert metric["eps"] == w["eps"] and np.array_equal(metric["inv_m"], w["inv_m"]) and np.array_equal(x0, w["q"])


def _moments(res):
    return res.draws.mean(0), res.draws.std(0)


def test_component_baselines_agree_with_track_o_on_a_synthetic_target():
    """Lane-local baseline parity: C1, C2 and C3 start.py against O/start.py on one Gaussian."""
    t = Gauss(4, seed=7)
    b = v2_eval.ApproxBudget(max_draws=800, max_evaluations=20000, max_seconds=120.0)
    sd_true = np.sqrt(np.diag(t.cov))
    for lane in ("O", "C1", "C2", "C3"):
        res = v2_lanes.run_lane(lane, t, _start(lane), b, seed=21, cost_weights=W)
        m, s = _moments(res)
        assert res.lane == lane and res.n_draws >= 400
        assert np.all(np.abs(m - t.mu) / sd_true < 0.35), (lane, m, t.mu)
        assert np.all(np.abs(s / sd_true - 1.0) < 0.3), (lane, s, sd_true)


# ---------------------------------------------------------------------------
# 2. Lane C2
# ---------------------------------------------------------------------------

def test_c2_warmup_state_window_mean_none_fallback():
    w = {"q": np.array([1.0, 2.0]), "inv_m": np.array([4.0, 9.0]), "eps": 0.3, "window_mean": None, "warmup_calls": 17}
    ws = v2_lanes.warmup_state_from(w, per_step=v2_lanes.evals_per_step(100, 10))
    assert ws["window_closed"] is False and np.array_equal(ws["mean"], ws["x0"]) and ws["mean"] is not ws["x0"]
    assert np.array_equal(ws["sd"], [2.0, 3.0]) and ws["adapt_evals"] == 17
    assert ws["evals_per_step"] == 8 and "sampling" not in ws
    assert [v2_lanes.evals_per_step(r, 1000) for r in (5000, 84000, 10**6, 10**8)] == [8, 64, 512, 1024]
    w["window_mean"] = np.array([0.5, 0.5])
    ws = v2_lanes.warmup_state_from(w, per_step=8)
    assert ws["window_closed"] is True and np.array_equal(ws["mean"], [0.5, 0.5])


def test_c2_run_with_a_short_warmup_uses_the_fallback(tmp_path):
    # max_draws 15 -> fewer than 20 warmup iterations: no variance window closes
    res = v2_lanes.run_c2(Gauss(3), _start("C2"), v2_eval.ApproxBudget(15, 3000, 60.0), seed=3, cost_weights=W)
    assert res.diagnostics["window_closed"] is False and res.n_draws == 15


def test_c2_init_has_no_oracle_access(tmp_path):
    """A request without an oracle refuses any oracle frame: init_kernel's request is one."""
    sub = _sub(tmp_path, C1_ZERO.replace("XSTART", "0.0").replace("return {", "oracle.log_density(np.zeros(oracle.dim)); return {"))
    import time

    with v2_ipc.LaneSession("c1", sub, 4, deadline=time.monotonic() + 30) as s:
        with pytest.raises(ContractError, match="no oracle access"):
            s.request_tree(v2_ipc.TAG_CMD_C1_ADAPT, v2_ipc.encode_approximate_command(BUDGET, 1))


GOOD_C2 = """
import numpy as np
requires = ["grad"]
def init_kernel(warmup_state, rng):
    x0 = np.asarray(warmup_state["x0"], dtype=float)
    return {"eps": float(warmup_state["eps"]), "inv_m": warmup_state["inv_m"]}, (START, AUX0), BETAS, SPEC
def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=float)
    prop = x + 0.3 * rng.standard_normal(x.shape)
    if x.ndim == 1:
        lp0, lp1 = oracle.log_density(x), oracle.log_density(prop)
        return (prop if np.log(rng.uniform()) < lp1 - lp0 else x), chain.aux
    out = x.copy()
    for w in range(x.shape[0]):
        if np.log(rng.uniform()) < oracle.log_density(prop[w]) - oracle.log_density(x[w]):
            out[w] = prop[w]
    return out, chain.aux
"""


def _c2(tmp_path, start="x0.copy()", aux0="None", betas="[1.0]", spec='"none"', extra="", name="k.py"):
    body = GOOD_C2.replace("START", start).replace("AUX0", aux0).replace("BETAS", betas).replace("SPEC", spec)
    return _sub(tmp_path, body + textwrap.dedent(extra), name)


def test_c2_parent_owns_the_cold_start(tmp_path):
    with pytest.raises(ContractError, match="cold walker 0"):
        v2_lanes.run_c2(Gauss(3), _c2(tmp_path, start="x0 + 1e-9"), BUDGET, seed=1, cost_weights=W)
    # A hot walker may start anywhere; the cold one must sit at x0.
    with pytest.raises(ContractError, match="cold walker 1"):
        v2_lanes.run_c2(Gauss(3), _c2(tmp_path, start="np.stack([x0, x0 + 1.0])", betas="[0.5, 1.0]", name="h.py"),
                        BUDGET, seed=1, cost_weights=W)
    res = v2_lanes.run_c2(Gauss(3), _c2(tmp_path, start="np.stack([x0 + 1.0, x0])", betas="[0.5, 1.0]", name="ok.py"),
                          BUDGET, seed=1, cost_weights=W)
    assert res.diagnostics["walkers"] == 2


def test_c2_validates_betas_and_aux_spec(tmp_path):
    for i, kw in enumerate([{"betas": "[0.5]"}, {"betas": "[1.5]"}, {"spec": '"rademacher"'},
                            {"spec": '"standard_normal"'},  # aux None does not conform to a normal law
                            {"spec": '"standard_normal"', "aux0": "np.zeros(5)"}]):
        with pytest.raises(ContractError):
            v2_lanes.run_c2(Gauss(3), _c2(tmp_path, name=f"b{i}.py", **kw), BUDGET, seed=1, cost_weights=W)
    res = v2_lanes.run_c2(Gauss(3), _c2(tmp_path, spec='"standard_normal"', aux0="np.zeros(3)", name="ok.py"),
                          BUDGET, seed=1, cost_weights=W)
    assert res.diagnostics["aux_kind"] == "normal"


def test_c2_step_boundary_and_fresh_process_replay(tmp_path):
    t = Gauss(3)
    res = v2_lanes.run_c2(t, _c2(tmp_path), BUDGET, seed=4, cost_weights=W)
    d = res.diagnostics
    rem = BUDGET.max_evaluations - d["warmup_evals"]
    assert d["n_steps"] == min(BUDGET.max_draws, rem // v2_lanes.C2_MIN_EVALS_PER_STEP) == res.n_draws
    r = d["replay"]
    assert len(r["random_steps"]) == 10 and len(r["window"]) == 5
    assert r["window"] == list(range(r["window"][0], r["window"][0] + 5))
    assert r["unbilled_density"] == 2 * 15  # 10 + 5 replayed steps, two density calls each
    assert res.density_evals == d["warmup_evals"] * 0 + 2 * res.n_draws  # warmup uses gradients only
    assert res.density_evals + res.gradient_evals <= BUDGET.max_evaluations


@pytest.mark.parametrize("extra,match", [
    # hidden module state: the output depends on how many steps this process has run
    ("""
    _n = [0]
    _t = transition
    def transition(tuning, chain, oracle, rng):
        _n[0] += 1  # the step's randomness depends on how many steps this process has run
        return _t(tuning, chain, oracle, np.random.default_rng(_n[0]))
    """, "replay: step .* different position"),
    # hidden state that changes the number of oracle calls only
    ("""
    _n = [0]
    _t = transition
    def transition(tuning, chain, oracle, rng):
        _n[0] += 1
        if _n[0] > 40:
            oracle.log_density(np.asarray(chain.position))
        return _t(tuning, chain, oracle, rng)
    """, "oracle calls"),
    # the tuning is not frozen
    ("""
    _t = transition
    def transition(tuning, chain, oracle, rng):
        tuning["eps"] = tuning["eps"] * 1.0001
        return _t(tuning, chain, oracle, rng)
    """, "kernel_tuning changed"),
    # a new position that was never evaluated
    ("""
    def transition(tuning, chain, oracle, rng):
        x = np.asarray(chain.position, dtype=float)
        oracle.log_density(x)
        return x + 1e-3, None
    """, "neither in chain.position nor evaluated"),
])
def test_c2_boundary_checks_catch_stateful_mutating_and_unbilled_kernels(tmp_path, extra, match):
    with pytest.raises(ContractError, match=match):
        v2_lanes.run_c2(Gauss(3), _c2(tmp_path, extra=extra), BUDGET, seed=4, cost_weights=W)


def test_c2_kernel_overrun_is_its_failure(tmp_path):
    hungry = """
    _t = transition
    def transition(tuning, chain, oracle, rng):
        for _ in range(20):
            oracle.log_density(np.asarray(chain.position))
        return _t(tuning, chain, oracle, rng)
    """
    with pytest.raises(BudgetExceeded):
        v2_lanes.run_c2(Gauss(3), _c2(tmp_path, extra=hungry), BUDGET, seed=4, cost_weights=W)


def test_c2_abi_forbids_other_seams(tmp_path):
    with pytest.raises(WorkerError, match="forbids"):
        v2_lanes.run_c2(Gauss(3), _c2(tmp_path, extra="\ndef adapt_metric(o, b, r):\n    pass\n"), BUDGET, seed=1,
                        cost_weights=W)


def test_c2_invariance_passes_baseline_and_ghmc_and_fails_broken_ula():
    """Reduced gate (two targets, fewer chains) so the default suite stays fast; `-m slow` runs
    the full five-target gate."""
    tg = v2_lanes.invariance_targets(20261202)
    kw = dict(targets=[tg[0], tg[1]], n_chains=32, k_steps=10)
    base = v2_lanes.check_c2_invariance(_start("C2"), **kw)
    assert base.passed and base.config["targets"] == ["gaussian_illcond", "funnel"] and base.source_sha256
    assert all(e["replay"]["passed"] and len(e["replay"]["window"]) == 5 for e in base.targets)
    ghmc = v2_lanes.check_c2_invariance(CONTROLS / "c2_nonreversible_ghmc.py", **kw)
    assert ghmc.passed, ghmc.reason
    ula = v2_lanes.check_c2_invariance(CONTROLS / "c2_broken_ula.py", **kw)
    assert not ula.passed and "invariance rejected" in ula.reason


# ---------------------------------------------------------------------------
# 3. Lane C3
# ---------------------------------------------------------------------------

class Affine:
    def __init__(self, defect=None):
        self.defect = defect

    def forward(self, t, z):
        z = np.asarray(z, dtype=float)
        ldj = float(np.sum(np.log(t["scale"])))
        if self.defect is not None:
            ldj += self.defect(z)
        return t["loc"] + t["scale"] * z, ldj

    @staticmethod
    def inverse(t, th):
        return (np.asarray(th, dtype=float) - t["loc"]) / t["scale"]

    @staticmethod
    def pullback_grad(t, z, g):
        return t["scale"] * np.asarray(g, dtype=float)


def _tuning(d):
    return {"eps": 0.3, "loc": np.linspace(-1, 1, d), "scale": np.linspace(0.5, 2.0, d)}


def test_probe_count_floor_and_strata():
    t = _tuning(4)
    with pytest.raises(ValueError, match=">= 32"):
        v2_nuts.probe_transport(Affine(), t, 4, np.random.default_rng(0), n_probes=31)
    t16 = _tuning(16)
    rep = v2_nuts.probe_transport(Affine(), t16, 16, np.random.default_rng(0), n_probes=32,
                                  extra_z_points=np.zeros((40, 16)), extra_theta_points=t16["loc"][None, :].repeat(3, 0))
    assert rep["strata"] == {"bulk": 24, "tail": 8, "visited_z": 16, "visited_theta": 3}
    assert all(rep["full_checks"][k] == v2_nuts.FULL_FD_PER_STRATUM for k in ("bulk", "tail", "visited_z"))
    assert rep["full_checks"]["visited_theta"] == 3
    rep = v2_nuts.probe_transport(Affine(), _tuning(4), 4, np.random.default_rng(0))
    assert rep["directional_checks"] == 0  # dim <= 12: every probe gets the full Jacobian


def test_high_dim_tail_defect_is_caught_by_stratified_full_jacobians():
    """d > 12: a log|det J| offset outside max|z| > 4 is invisible to bulk probes and to the
    directional check (a constant offset has no gradient). The old validator checked full
    Jacobians on the first 8 (bulk) probes only; the tail stratum now gets them too."""
    d = 16
    bad = Affine(defect=lambda z: 0.3 if float(np.max(np.abs(z))) > 4.0 else 0.0)
    caught = 0
    for s in range(10):
        try:
            v2_nuts.probe_transport(bad, _tuning(d), d, np.random.default_rng(s))
        except ContractError as exc:
            assert "log|det J| mismatch" in str(exc)
            caught += 1
    assert caught >= 8
    # with only bulk-like probes (the old behaviour) the defect is never seen
    rng = np.random.default_rng(0)
    for _ in range(24):
        z = rng.normal(0, 0.7, d)
        assert bad.defect(z) == 0.0


def test_visited_state_defect_needs_the_visited_stratum():
    d = 6
    c = np.full(d, 1.6)
    bad = Affine(defect=lambda z: 0.25 if float(np.linalg.norm(np.asarray(z) - c)) < 0.3 else 0.0)
    v2_nuts.probe_transport(bad, _tuning(d), d, np.random.default_rng(3))  # random probes miss it
    with pytest.raises(ContractError, match="log\\|det J\\| mismatch"):
        v2_nuts.probe_transport(bad, _tuning(d), d, np.random.default_rng(3), extra_z_points=c[None, :])
    # the same state given in theta space is mapped by inverse() first
    theta_c = Affine().forward(_tuning(d), c)[0]
    with pytest.raises(ContractError):
        v2_nuts.probe_transport(bad, _tuning(d), d, np.random.default_rng(3), extra_theta_points=theta_c[None, :])
    # extra_z_points are latent: passing theta_c as z is a different point and is fine
    v2_nuts.probe_transport(bad, _tuning(d), d, np.random.default_rng(3), extra_z_points=theta_c[None, :] * 0 + 5.0)


def test_nonfinite_finite_difference_operands_are_rejected():
    class NanPlus(Affine):
        def forward(self, t, z):
            th, ldj = super().forward(t, z)
            if abs(float(z[0]) - round(float(z[0]), 3)) > 0 and abs(float(z[0]) * 1e6 % 1.0) > 0.5:
                pass
            return th, ldj

    class NanOffGrid(Affine):
        def __init__(self, what):
            super().__init__()
            self.what = what
            self.base: set = set()

        def forward(self, t, z):
            th, ldj = super().forward(t, z)
            key = np.asarray(z).tobytes()
            if self.base and key not in self.base:  # a finite-difference point
                if self.what == "theta":
                    th = th.copy()
                    th[0] = math.nan
                else:
                    ldj = math.inf
            return th, ldj

    for what, msg in (("theta", "theta_plus|theta_minus"), ("ldj", "log\\|det J\\|")):
        m = NanOffGrid(what)
        rng = np.random.default_rng(0)
        pts = rng.normal(0, 0.7, (24, 4))
        # every probe point and its round trips are "base"; anything else is a perturbed point
        for p in pts:
            m.base.add(np.asarray(p, dtype=float).tobytes())
            m.base.add(Affine.inverse(_tuning(4), Affine().forward(_tuning(4), p)[0]).tobytes())
        with pytest.raises(ContractError, match=msg):
            v2_nuts.probe_transport(m, _tuning(4), 4, np.random.default_rng(0))


def test_c3_transform_worker_holds_only_the_frozen_tuning(tmp_path):
    import time

    t = _tuning(3)
    with v2_ipc.LaneSession("c3map", _start("C3"), 3, deadline=time.monotonic() + 30) as m:
        with pytest.raises(WorkerError, match="before the tuning"):
            m.request_vec(v2_ipc.TAG_CMD_C3_FORWARD, np.zeros(3), n_out=4)
        m.request_tree(v2_ipc.TAG_CMD_C3_LOAD, v2_ipc.encode_tree({"tuning": t}))
        proxy = v2_lanes.TransportProxy(m, 3)
        z = np.array([0.3, -1.0, 2.0])
        th, ldj = proxy.forward(None, z)
        assert np.array_equal(th, t["loc"] + t["scale"] * z) and ldj == float(np.sum(np.log(t["scale"])))
        assert np.allclose(proxy.inverse(None, th), z)
        assert np.array_equal(proxy.pullback_grad(None, z, np.ones(3)), t["scale"])
        # no adaptation and no oracle in this worker
        with pytest.raises(WorkerError, match="not part of worker mode"):
            m.request_tree(v2_ipc.TAG_CMD_C3_ADAPT, v2_ipc.encode_approximate_command(BUDGET, 1))


def test_c3_baseline_runs_and_tail_defect_control_is_rejected():
    t = Gauss(4)
    res = v2_lanes.run_c3(t, _start("C3"), BUDGET, seed=2, cost_weights=W)
    post = res.diagnostics["post_probes"]
    # billed calls, plus the fresh worker's unbilled re-evaluation of every accepted draw
    assert res.lane == "C3" and res.n_draws >= 2 and res.gradient_evals + post["unbilled_gradient"] == t.calls
    assert post["verified_draws"] == len({th.tobytes() for th in res.draws})  # an affine map is one-to-one
    assert res.diagnostics["pre_probes"]["n_probes"] >= 33 and res.diagnostics["post_probes"]["strata"]["visited_z"] > 0
    with pytest.raises(ContractError, match="log\\|det J\\| mismatch"):
        v2_lanes.run_c3(Gauss(4), CONTROLS / "c3_tail_defect.py", BUDGET, seed=2, cost_weights=W)


def test_c3_abi_forbids_other_seams(tmp_path):
    src = _start("C3").read_text() + "\n\ndef init_kernel(w, r):\n    pass\n"
    with pytest.raises(WorkerError, match="forbids"):
        v2_lanes.run_c3(Gauss(3), _sub(tmp_path, src), BUDGET, seed=1, cost_weights=W)


# ---------------------------------------------------------------------------
# 4. Fresh-data parity: the same SBC for every lane
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lane", ["C1", "C2", "C3"])
def test_component_lane_runs_the_same_sbc_datasets(lane):
    rep = v2_sbc.run_sbc(_start(lane), n_per_family=3, budget=SMALL_SBC, lane=lane)
    assert rep.failure is None, rep.reason
    assert rep.lane == lane and rep.n_tests == len(v2_sbc.FAMILIES) * len(v2_sbc.QUANTITIES) * 2
    assert all(f["n_completed"] == 3 for f in rep.families.values())


def test_sbc_binding_includes_the_lane():
    rep = v2_eval.V2EvalReport(outcome="passed", submission="x", panel_seed=1, reps=3, budget={}, targets=[],
                               source_sha256="ab", panel={"panel_version": "p", "sbc_datasets_per_family": 2}, lane="C2")
    s = {"passed": True, "failure": None, "strict_sandbox": True, "source_sha256": "ab", "panel_version": "p",
         "panel_seed": 1, "n_datasets_per_family": 2, "budget": v2_eval._budget_dict(v2_sbc.SBC_BUDGET),
         "alpha": v2_sbc.SBC_ALPHA, "n_tests": len(v2_sbc.FAMILIES) * len(v2_sbc.QUANTITIES) * 2,
         "families": {f: {"n_completed": 2, "quantities": {q: {} for q in v2_sbc.QUANTITIES}} for f in v2_sbc.FAMILIES}}
    rep.sbc = dict(s, lane="C2")
    assert v2_eval.sbc_binds(rep)
    rep.sbc = dict(s, lane="O")
    assert not v2_eval.sbc_binds(rep)


def test_unknown_lane_is_refused():
    with pytest.raises(ValueError):
        v2_lanes.run_lane("C9", Gauss(2), _start("C1"), BUDGET, seed=1, cost_weights=W)
    with pytest.raises(ValueError):
        v2_sbc.run_sbc(_start("C1"), lane="A1")


def test_cli_argument_errors_have_no_verdict():
    r = subprocess.run([sys.executable, "-m", "harness.cli", "v2", "eval", "--lane", "C9", "--submission", "x.py"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run([sys.executable, "-m", "harness.cli", "autoresearch", "screen", "--lane", "C2", "--dim", "3"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "unrecognized arguments: --dim" in r.stderr


# ---------------------------------------------------------------------------
# 5. Release fingerprint
# ---------------------------------------------------------------------------

def _fp_root(tmp_path: Path, panel) -> Path:
    from harness import models as models_mod

    root = tmp_path / "root"
    (root / "harness").mkdir(parents=True)
    for m in v2_fingerprint.CODE_MODULES:
        shutil.copy(ROOT / "harness" / f"{m}.py", root / "harness")
    for lane in v2_fingerprint.BASELINE_LANES:
        (root / "autoresearch" / "lanes" / lane).mkdir(parents=True)
        shutil.copy(_start(lane), root / "autoresearch" / "lanes" / lane / "start.py")
    (root / "models" / "reference" / "halves").mkdir(parents=True)
    (root / "data").mkdir()
    for f in ("costs.json", "manifest.json"):
        shutil.copy(ROOT / "models" / f, root / "models" / f)
    man = models_mod.load()
    for name in panel.models:
        m = man[name]
        shutil.copy(m.stan_file, root / "models")
        for sub in ("", "halves/"):
            src = ROOT / "models" / "reference" / sub / f"{name}.json"
            if src.is_file():
                shutil.copy(src, root / "models" / "reference" / sub)
        if m.data_shipped:
            shutil.copy(ROOT / "data" / f"{m.data_name}.json", root / "data")
    return root


def test_release_fingerprint_tracks_every_verdict_input_but_not_the_machine(tmp_path):
    panel = v2_panel.PanelSpec("v2-panel-cal-1", 11, required_models=("blr",), reported_models=())
    root = _fp_root(tmp_path, panel)
    bs = {"package": "2.9.0"}

    def fp(p=panel, **kw):
        return v2_fingerprint.release_fingerprint(p, root=root, bridgestan=kw.pop("bridgestan", bs), **kw)

    base = fp()
    assert base["digest"] == fp(machine={"hostname": "other", "wall_time_baselines": {"blr": 9.9}})["digest"]
    assert set(base["components"]["code"]) == set(v2_fingerprint.CODE_MODULES)

    def changed(path: Path) -> bool:
        old = path.read_bytes()
        path.write_bytes(old + b"\n# edit\n" if path.suffix in (".py", ".stan") else old.replace(b"}", b' ,"x":1}', 1) if path.suffix == ".json" else old + b" ")
        try:
            return fp()["digest"] != base["digest"]
        finally:
            path.write_bytes(old)

    for rel in ("models/blr.stan", "data/sblrc.json", "models/reference/blr.json", "models/reference/halves/blr.json",
                "models/costs.json", "autoresearch/lanes/C2/start.py", "autoresearch/lanes/O/start.py",
                "harness/v2_lanes.py", "harness/v2_ipc.py", "harness/stan_warmup.py", "harness/invariance.py"):
        assert (root / rel).is_file(), rel
        assert changed(root / rel), rel
    assert fp(v2_panel.PanelSpec("v2-panel-cal-1", 12, required_models=("blr",), reported_models=()))["digest"] != base["digest"]
    assert fp(bridgestan={"package": "2.9.1"})["digest"] != base["digest"]


def test_cost_price_change_changes_the_fingerprint(tmp_path):
    panel = v2_panel.PanelSpec("v2-panel-cal-1", 11, required_models=("blr",), reported_models=())
    root = _fp_root(tmp_path, panel)
    a = v2_fingerprint.release_fingerprint(panel, root=root, bridgestan={})["digest"]
    costs = json.loads((root / "models" / "costs.json").read_text())
    key = next(iter(costs))
    blob = json.dumps(costs[key])
    costs[key] = json.loads(blob.replace("1", "2", 1)) if "1" in blob else {"changed": True}
    (root / "models" / "costs.json").write_text(json.dumps(costs))
    assert v2_fingerprint.release_fingerprint(panel, root=root, bridgestan={})["digest"] != a


# ---------------------------------------------------------------------------
# 5b. Review fixes: frozen draws, hidden choices, fresh-worker checks, gates and limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim,seed,max_evals,max_draws", [
    (5, 1, 4000, 200),
    (8, 2, 800, 100),
    (3, 3, 60, 20),
    (6, 4, 30000, 500),
])
def test_stan_warmup_extraction_keeps_track_o_draws_bit_for_bit(dim, seed, max_evals, max_draws):
    """Splitting stan_warmup out of stan_nuts_run keeps Track O deterministic and bit-for-bit
    identical to autoresearch/lanes/O/start.py across CPU/BLAS implementations."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("apin_o_start_parity", ROOT / "autoresearch" / "lanes" / "O" / "start.py")
    o_start = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o_start)

    class _O:
        def __init__(self, t):
            self.t, self.dim, self.n = t, t.param_unc_num(), 0

        def log_density_gradient(self, x):
            self.n += 1
            return self.t.log_density_gradient(x)

    tgt = v2_eval.PriorSimulatedLogisticTarget(dim, seed)
    budget = v2_eval.ApproxBudget(max_draws, max_evals, 60.0)
    o1, o2, o3 = _O(tgt), _O(tgt), _O(tgt)
    r1 = stan_warmup.stan_nuts_run(o1, budget, np.random.default_rng(seed))
    r2 = stan_warmup.stan_nuts_run(o2, budget, np.random.default_rng(seed))
    draws_o, lw_o = o_start.approximate(o3, budget, np.random.default_rng(seed))
    assert lw_o is None
    assert np.array_equal(r1["draws"], r2["draws"])
    assert np.array_equal(r1["draws"], draws_o)
    assert o1.n == o2.n == o3.n <= max_evals
    assert r1["eps"] == r2["eps"] and r1["warmup_calls"] == r2["warmup_calls"] > 0


def test_c1_low_rank_needs_orthonormality_to_1e_8_and_is_reorthonormalized():
    d = 4
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(d, 2)))
    near = q.copy()
    near[:, 0] *= 1 + 1e-6  # within judge's 1e-5 tolerance, outside the lane's 1e-8
    m = {"eps": 0.5, "inv_m_diag": np.ones(d), "low_rank_u": near, "low_rank_eigs": np.array([1e-6, 0.5])}
    with pytest.raises(ContractError, match="1e-8"):
        v2_lanes.validate_metric(m, d)
    ok = v2_lanes.validate_metric(dict(m, low_rank_u=q + 1e-10), d)
    u = ok["low_rank_u"]
    assert np.max(np.abs(u.T @ u - np.eye(2))) < 1e-14 and np.allclose(u, q, atol=1e-9)


def test_c2_replay_plan_is_fixed_and_needs_ten_steps():
    with pytest.raises(ValueError):
        v2_lanes.replay_plan(9, np.random.default_rng(0))
    rand, window = v2_lanes.replay_plan(30, np.random.default_rng(0))
    assert len(set(rand)) == 10 and window == list(range(window[0], window[0] + 5)) and window[-1] < 30
    a, b = v2_lanes.hidden_rng(), v2_lanes.hidden_rng()
    assert a[1] != b[1]  # OS entropy: no two runs (and no seed) share the replay choice


def test_c2_refuses_a_run_too_short_to_replay(tmp_path):
    with pytest.raises(ValueError, match="at least 10 transitions"):
        v2_lanes.run_c2(Gauss(3), _c2(tmp_path), v2_eval.ApproxBudget(9, 5000, 60.0), seed=1, cost_weights=W)


def test_c2_hot_walker_starts_are_evaluated_and_billed(tmp_path):
    sub = _c2(tmp_path, start="np.stack([x0 + 1e6, x0])", betas="[0.5, 1.0]")
    with pytest.raises(ContractError, match="hot walker 0"):
        v2_lanes.run_c2(Gauss(3, limit=1e3), sub, BUDGET, seed=1, cost_weights=W)


def test_c3_round_trip_must_return_the_visited_theta():
    class Swap(Affine):
        @staticmethod
        def inverse(t, th):  # a valid latent point, but not the preimage of th
            return np.zeros_like(np.asarray(th, dtype=float))

    t = _tuning(4)
    th = Affine().forward(t, np.full(4, 0.5))[0]
    with pytest.raises(ContractError, match="does not return visited theta"):
        v2_nuts.probe_transport(Swap(), t, 4, np.random.default_rng(0), extra_theta_points=th[None, :])


def test_c3_a_map_that_changes_while_serving_the_chain_fails_fresh_verification(tmp_path):
    drift = """

_n = [0]
_fwd, _inv = forward, inverse


def forward(transport_tuning, z):
    _n[0] += 1
    th, ldj = _fwd(transport_tuning, z)
    return (th + 1e-9 if _n[0] > 50 else th), ldj


def inverse(transport_tuning, theta):
    return _inv(transport_tuning, np.asarray(theta, dtype=np.float64) - (1e-9 if _n[0] > 50 else 0.0))
"""
    sub = _sub(tmp_path, _start("C3").read_text() + drift)
    with pytest.raises(ContractError, match="fresh transform worker"):
        v2_lanes.run_c3(Gauss(4), sub, BUDGET, seed=2, cost_weights=W)


def _c2_report(gate, per_step=(64,), sha="ab", seed=1):
    recs = [v2_eval.ReplicateRecord(rep_id=i, seed=i, requested_budget={}, stratum="fixed",
                                    diagnostics={"evals_per_step": v}) for i, v in enumerate(per_step)]
    t = v2_eval.TargetEvalReport(model="m", status="passed_0.1sd_gate", reason="", setup_wall_s=0.0, cost_weights=W,
                                 functional_names=[], replicate_errors=[], ref_mcse_sd=[], disputed=[],
                                 below_reference_resolution=[], per_replicate=recs, positive_sd=[])
    return v2_eval.V2EvalReport(outcome="passed", submission="x", panel_seed=seed, reps=3, budget={}, targets=[t],
                                lane="C2", lane_gate=gate, source_sha256=sha)


def _good_gate(values=(64,), seed=1, sha="ab"):
    replay = {"passed": True, "steps": 480, "random_steps": list(range(10)), "window": [3, 4, 5, 6, 7]}
    return {"passed": True, "strict_sandbox": True, "source_sha256": sha,
            "config": v2_lanes.gate_config(seed, values),
            "targets": [{"target": f, "evals_per_step": v, "passed": True, "replay": dict(replay)}
                        for v in values for f in v2_lanes.INVARIANCE_FAMILIES]}


def test_c2_promotion_needs_the_kernel_gate():
    good = _good_gate()
    assert v2_eval.lane_gate_binds(_c2_report(good))
    assert not v2_eval.lane_gate_binds(_c2_report(None))
    bad = [
        dict(good, source_sha256="other"),  # another submission's gate
        dict(good, strict_sandbox=False),
        dict(good, config=v2_lanes.gate_config(2, (64,))),  # another seed
        dict(good, config=dict(good["config"], n_chains=8)),  # weaker settings
        dict(good, targets=good["targets"][:1]),  # one family
        dict(good, targets=[dict(e, replay={"passed": True, "random_steps": [1], "window": [1]}) for e in good["targets"]]),
        *[dict(good, targets=[dict(e, replay=dict(e["replay"], **bad)) for e in good["targets"]]) for bad in (
            {"random_steps": list(range(-10, 0))},  # out of range
            {"window": [0, 0, 0, 0, 0]},  # not consecutive
            {"random_steps": list(range(475, 485))},  # past the recorded steps
            {"steps": None},
            {"random_steps": [float(i) for i in range(10)]},
        )],
        dict(good, targets=[dict(e, replay={"passed": False}) for e in good["targets"]]),
    ]
    for g in bad:
        assert not v2_eval.lane_gate_binds(_c2_report(g))
    # the gate must cover every evals_per_step a scored replicate used
    assert not v2_eval.lane_gate_binds(_c2_report(good, per_step=(64, 128)))
    assert v2_eval.lane_gate_binds(_c2_report(_good_gate((64, 128)), per_step=(64, 128)))
    assert v2_eval.lane_gate_binds(v2_eval.V2EvalReport(outcome="passed", submission="x", panel_seed=1, reps=3,
                                                        budget={}, targets=[], lane="C1"))
    assert v2_eval.panel_outcome([], "gated", True, False) == ("kernel_failed", "kernel gate failed")
    assert v2_eval.panel_outcome([], "gated", True, True)[0] == "passed"


def test_pairing_needs_one_lane_and_promotion_needs_the_lane_start():
    import hashlib

    a = _c2_report(None)
    b = _c2_report(None)
    b.lane = "O"
    with pytest.raises(ValueError, match="different lanes"):
        v2_eval.check_pairing(b, a)
    a.source_sha256 = "x"
    assert not v2_eval.baseline_is_lane_start(a)
    a.source_sha256 = hashlib.sha256(_start("C2").read_bytes()).hexdigest()
    assert v2_eval.baseline_is_lane_start(a)
    b.source_sha256 = a.source_sha256  # C2's start is not O's
    assert not v2_eval.baseline_is_lane_start(b)


def test_low_rank_metric_is_resolved_or_refused():
    u = np.array([[0.6], [0.8]])
    m = {"eps": 0.5, "inv_m_diag": np.ones(2), "low_rank_u": u}
    for eig in (1e-20, 1e-9, 1e9):  # below the sampler's resolution (or absurdly large): refused
        with pytest.raises(ContractError, match="low_rank_eigs"):
            v2_lanes.validate_metric(dict(m, low_rank_eigs=np.array([eig])), 2)
    lo = v2_lanes.LOW_RANK_EIG_RANGE[0]
    t = v2_lanes.validate_metric(dict(m, low_rank_eigs=np.array([lo])), 2)
    _, apply_inv_m, kinetic = v2_nuts._metric_ops(t, np.random.default_rng(0))
    col, perp = t["low_rank_u"][:, 0], np.array([0.8, -0.6])
    for scale in (1.0, 1e3, 1e8):
        # velocity and kinetic energy along the low-rank axis carry the eigenvalue to 1e-6 relative
        assert np.linalg.norm(apply_inv_m(scale * col)) == pytest.approx(lo * scale, rel=1e-6)
        assert kinetic(scale * col) == pytest.approx(0.5 * lo * scale**2, rel=1e-6)
        assert kinetic(scale * perp) == pytest.approx(0.5 * scale**2, rel=1e-12)


def test_c3_every_row_is_compared_even_when_latent_states_repeat():
    import time

    t = Gauss(3)
    tuning = _tuning(3)
    z = np.array([0.2, -0.4, 1.0])
    with v2_ipc.LaneSession("c3map", _start("C3"), 3, deadline=time.monotonic() + 30) as m:
        m.request_tree(v2_ipc.TAG_CMD_C3_LOAD, v2_ipc.encode_tree({"tuning": tuning}))
        proxy = v2_lanes.TransportProxy(m, 3)
        th, ldj = proxy.forward(None, z)
        lp, g = t.log_density_gradient(th)
        gz = proxy.pullback_grad(None, z, g)
    thetas, zs = np.stack([th, th]), np.stack([z, z])
    lps, gzs = np.array([lp + ldj, lp + ldj]), np.stack([gz, gz])
    kw = dict(n_probes=32, strict_sandbox=True, seconds=60.0)
    rep = v2_lanes.verify_c3_draws(t, _start("C3"), 3, tuning, thetas, zs, lps, gzs, np.random.default_rng(0), **kw)
    assert rep["verified_draws"] == 1
    bad = thetas.copy()
    bad[1, 0] += 1e-12  # same z, a different scored theta in the second row
    with pytest.raises(ContractError, match="draw 1"):
        v2_lanes.verify_c3_draws(t, _start("C3"), 3, tuning, bad, zs, lps, gzs, np.random.default_rng(0), **kw)


def test_c3_logged_calls_catch_a_map_that_drifts_inside_trees(tmp_path):
    """A map whose replies drift after many calls: the fresh worker replays the hidden reservoir of
    logged calls (drawn from every call of the run, tree internals included) first and catches it."""
    drift = """

_n = [0]
_fwd = forward


def forward(transport_tuning, z):
    _n[0] += 1
    th, ldj = _fwd(transport_tuning, z)
    return th, (ldj + 1e-12 if _n[0] > 300 else ldj)
"""
    with pytest.raises(ContractError, match="logged transform call"):
        v2_lanes.run_c3(Gauss(4), _sub(tmp_path, _start("C3").read_text() + drift), BUDGET, seed=2, cost_weights=W)


def test_c3_transform_worker_gives_each_call_a_fresh_tuning(tmp_path):
    import time

    mutating = _start("C3").read_text() + """

_fwd = forward


def forward(transport_tuning, z):
    out = _fwd(transport_tuning, z)
    transport_tuning["loc"] = transport_tuning["loc"] + 1.0  # carried over only if the worker kept the object
    return out
"""
    t = _tuning(3)
    with v2_ipc.LaneSession("c3map", _sub(tmp_path, mutating), 3, deadline=time.monotonic() + 30) as m:
        m.request_tree(v2_ipc.TAG_CMD_C3_LOAD, v2_ipc.encode_tree({"tuning": t}))
        proxy = v2_lanes.TransportProxy(m, 3)
        a = proxy.forward(None, np.zeros(3))[0]
        b = proxy.forward(None, np.zeros(3))[0]
    assert np.array_equal(a, b) and np.array_equal(a, t["loc"])


def test_lane_aux_laws_validate_and_run(tmp_path):
    spec = v2_lanes.normalize_c2_aux_spec("rademacher", 3)
    v2_lanes.validate_c2_aux(spec, np.array([1.0, -1.0, 1.0]), 1, 3, True)
    for bad in (np.array([1.0, 0.0, 1.0]), np.ones(2), None):
        with pytest.raises(ContractError):
            v2_lanes.validate_c2_aux(spec, bad, 1, 3, True)
    spec = v2_lanes.normalize_c2_aux_spec({"kind": "uniform_01"}, 3)
    v2_lanes.validate_c2_aux(spec, np.full(3, 0.5), 1, 3, True)
    v2_lanes.validate_c2_aux(spec, np.array([v2_lanes.UNIFORM01_LO, 0.5, v2_lanes.UNIFORM01_HI]), 1, 3, True)
    # only values the gate's clipped normal can produce: no aux reachable in scored runs alone
    for bad in (np.array([0.5, 1.0, 0.5]), np.array([0.0, 0.5, 0.5]), np.array([1e-20, 0.5, 0.5]),
                np.array([0.5, 0.5, np.nextafter(1.0, 0.0)])):
        with pytest.raises(ContractError):
            v2_lanes.validate_c2_aux(spec, bad, 1, 3, True)
    with pytest.raises(ContractError):
        v2_lanes.normalize_c2_aux_spec({"kind": "uniform_01", "lo": 0}, 3)
    # the gate's change of variables is a bijection (uniform_01) / keeps |z| (rademacher)
    z = np.random.default_rng(0).normal(size=5)
    u = v2_lanes._aux_to_kernel({"kind": "uniform_01"}, z)
    assert np.allclose(v2_lanes._aux_from_kernel({"kind": "uniform_01"}, u, None), z)
    s_ = v2_lanes._aux_to_kernel({"kind": "rademacher"}, z)
    assert np.array_equal(v2_lanes._aux_from_kernel({"kind": "rademacher"}, s_, z), z)
    res = v2_lanes.run_c2(Gauss(3), _c2(tmp_path, spec='"uniform_01"', aux0="np.full(3, 0.5)", name="u.py"),
                          BUDGET, seed=1, cost_weights=W)
    assert res.diagnostics["aux_kind"] == "uniform_01"


def test_scored_chains_start_from_a_parent_aux_draw(tmp_path):
    """init_kernel's aux is checked and then replaced by a parent draw from the declared law, as the
    gate replaces it: a marker value in it never reaches a scored transition."""
    marker = """
    _t = transition
    def transition(tuning, chain, oracle, rng):
        if np.any(np.asarray(chain.aux) == 0.25):
            raise RuntimeError("the init marker reached a scored step")
        x, _ = _t(tuning, chain, oracle, rng)
        return x, chain.aux
    """
    sub = _c2(tmp_path, spec='"uniform_01"', aux0="np.full(3, 0.25)", extra=marker)
    v2_lanes.run_c2(Gauss(3), sub, BUDGET, seed=1, cost_weights=W)
    a = v2_lanes.parent_aux({"kind": "normal"}, 2, 3, False, np.random.default_rng(0))
    assert a.shape == (2, 3)


AUX_KERNEL = """
import numpy as np
requires = ["grad"]
def init_kernel(warmup_state, rng):
    x0 = np.asarray(warmup_state["x0"], dtype=float)
    return {"eps": float(warmup_state["eps"])}, (x0.copy(), INIT), [1.0], SPEC
def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=float)
    prop = x + 0.5 * tuning["eps"] * rng.standard_normal(x.shape)
    out = prop if np.log(rng.uniform()) < oracle.log_density(prop) - oracle.log_density(x) else x
    return out, NEXT
"""


@pytest.mark.parametrize("spec,init,nxt,ok", [
    ("rademacher", "np.ones(x0.size)", "rng.choice([-1.0, 1.0], size=x.shape)", True),
    ("uniform_01", "np.full(x0.size, 0.5)", "rng.uniform(1e-12, 1.0, size=x.shape)", True),
    ("uniform_01", "np.full(x0.size, 0.5)", "np.full(x.shape, 0.5)", False),  # aux not refreshed
    ("rademacher", "np.ones(x0.size)", "np.ones(x.shape)", False),
])
def test_lane_aux_laws_go_through_the_invariance_gate(tmp_path, spec, init, nxt, ok):
    body = AUX_KERNEL.replace("SPEC", repr(spec)).replace("INIT", init).replace("NEXT", nxt)
    tg = v2_lanes.invariance_targets(20261202)
    r = v2_lanes.check_c2_invariance(_sub(tmp_path, body), targets=[tg[0]], n_chains=32, k_steps=10)
    assert r.passed == ok, r.reason
    if ok:
        assert r.targets[0]["replay"]["passed"] and len(r.targets[0]["replay"]["random_steps"]) == 10


def test_gate_records_candidate_failures_instead_of_raising(tmp_path):
    sub = _c2(tmp_path, extra="\ndef adapt_metric(o, b, r):\n    pass\n")
    tg = v2_lanes.invariance_targets(20261202)
    r = v2_lanes.check_c2_invariance(sub, targets=[tg[0]], n_chains=32, k_steps=10)
    assert not r.passed and "forbids" in r.reason and r.targets[0]["replay"]["passed"] is False


def test_late_worker_timeout_is_a_budget_failure_not_setup(tmp_path):
    import time

    from harness.real_gate import SetupError

    with pytest.raises(SetupError):
        v2_ipc.LaneSession("c1", _start("C1"), 3, deadline=time.monotonic() - 1).open()
    with pytest.raises(BudgetExceeded):
        v2_ipc.LaneSession("c1", _start("C1"), 3, deadline=time.monotonic() - 1, after_candidate=True).open()


def test_lane_tree_frames_share_one_limit_both_ways():
    import time

    for tag in (v2_ipc.TAG_RESP_TREE, v2_ipc.TAG_CMD_C2_STEP, v2_ipc.TAG_CMD_C2_INIT, v2_ipc.TAG_CMD_C3_LOAD):
        assert v2_ipc._TAG_LIMITS[tag] == v2_ipc.LANE_TREE_BYTES
    with v2_ipc.LaneSession("c2", _start("C2"), 3, deadline=time.monotonic() + 30) as s:
        with pytest.raises(ContractError, match="frame limit"):
            s.request(v2_ipc.TAG_CMD_C2_STEP, b"x" * (v2_ipc.LANE_TREE_BYTES + 1), expect=v2_ipc.TAG_RESP_TREE)


def test_a_cached_data_file_must_match_its_pin(monkeypatch):
    import dataclasses

    from harness import v2_targets
    from harness.real_gate import SetupError

    real = v2_targets.models_mod.load()
    fake = dict(real)
    fake["blr"] = dataclasses.replace(real["blr"], data_sha256="0" * 64)
    monkeypatch.setattr(v2_targets.models_mod, "load", lambda: fake)
    with pytest.raises(SetupError, match="pinned"):
        v2_targets.load_stan_target("blr")


def test_fingerprint_hashes_the_bridgestan_sources(tmp_path):
    tree = tmp_path / "bs"
    (tree / "src").mkdir(parents=True)
    (tree / "Makefile").write_text("all:\n")
    (tree / "src" / "bridgestan.cpp").write_text("int x;\n")
    (tree / "src" / "bridgestan.o").write_bytes(b"\0")
    a = v2_fingerprint.tree_identity(tree)
    assert "src/bridgestan.cpp" in a and "src/bridgestan.o" not in a
    (tree / "src" / "bridgestan.o").write_bytes(b"\1")  # a build product does not change the identity
    assert v2_fingerprint.tree_identity(tree) == a
    (tree / "src" / "bridgestan.cpp").write_text("int y;\n")
    b = v2_fingerprint.tree_identity(tree)
    assert b != a
    (tree / "bin").mkdir()
    (tree / "bin" / "stanc").write_bytes(b"stanc-1")  # the compiler front end is a build input
    c = v2_fingerprint.tree_identity(tree)
    assert c != b
    (tree / "make").mkdir()
    (tree / "make" / "local").write_text("CXXFLAGS += -O0\n")
    assert v2_fingerprint.tree_identity(tree) != c


def test_model_library_cache_checks_its_provenance_and_keys_on_build_inputs(tmp_path):
    from harness import stan_library

    root = tmp_path / "bs"
    (root / "bin").mkdir(parents=True)
    (root / "Makefile").write_text("%_model.so:\n\techo lib > $@\n\techo x >> builds.log\n")
    (root / "bin" / "stanc").write_bytes(b"v1")
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; }\n")
    builds = lambda: len((root / "builds.log").read_text().splitlines())  # noqa: E731
    so = stan_library.build(root, stan, tmp_path / "build")
    assert stan_library.build(root, stan, tmp_path / "build") == so and builds() == 1  # cache hit
    so.write_bytes(b"tampered")  # a library that no longer matches its provenance is rebuilt
    assert stan_library.build(root, stan, tmp_path / "build") == so and builds() == 2
    assert so.read_bytes() == b"lib\n"
    (root / "bin" / "stanc").write_bytes(b"v2")  # an in-place stanc update is a new library
    assert stan_library.build(root, stan, tmp_path / "build") != so and builds() == 3


# ---------------------------------------------------------------------------
# 6. Slow: real BridgeStan, full SBC, full invariance gate
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("lane", ["C1", "C2", "C3"])
def test_real_blr_diagnostic_through_the_cli(lane, tmp_path):
    out = tmp_path / f"{lane}.json"
    r = subprocess.run(["uv", "run", "apin", "v2", "eval", "--lane", lane, "--submission", str(_start(lane)),
                        "--models", "blr", "--reps", "2", "--json-out", str(out)], cwd=ROOT, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.loads(out.read_text())
    assert rep["lane"] == lane and rep["outcome"] == "diagnostic_only"
    t = rep["targets"][0]
    assert t["model"] == "blr" and t["n_functionals"] == 52 and len(t["replicate_errors"]) == 2
    for rec in t["per_replicate"]:
        assert rec["error"] is None and rec["max_abs_err_sd"] < 0.5 and rec["diagnostics"]


@pytest.mark.slow
@pytest.mark.parametrize("lane,path", [("C1", _start("C1")), ("C2", _start("C2")), ("C3", _start("C3")),
                                       ("C2", CONTROLS / "c2_nonreversible_ghmc.py")])
def test_full_three_family_sbc(lane, path):
    rep = v2_sbc.run_sbc(path, n_per_family=12, lane=lane)
    assert rep.passed, rep.reason


@pytest.mark.slow
def test_full_c2_invariance_gate():
    assert v2_lanes.check_c2_invariance(_start("C2")).passed
    ghmc = v2_lanes.check_c2_invariance(CONTROLS / "c2_nonreversible_ghmc.py")
    assert ghmc.passed, ghmc.reason
    assert not v2_lanes.check_c2_invariance(CONTROLS / "c2_broken_ula.py").passed


# ---------------------------------------------------------------------------
# Lane aux laws inside `product`, tempered ladders and the improper student_t skip
# ---------------------------------------------------------------------------

PRODUCT_SPEC = {"kind": "product", "parts": [{"kind": "rademacher"}, "standard_normal",
                                             {"kind": "product", "parts": ["uniform_01", "none"]}]}


def test_lane_aux_laws_nest_inside_product(tmp_path):
    spec = v2_lanes.normalize_c2_aux_spec(PRODUCT_SPEC, 3)
    assert spec == {"kind": "product", "parts": [{"kind": "rademacher"}, {"kind": "normal"},
                                                 {"kind": "product", "parts": [{"kind": "uniform_01"},
                                                                               {"kind": "none"}]}]}
    good = (np.array([1.0, -1.0, 1.0]), np.zeros(3), [np.full(3, 0.5), None])
    v2_lanes.validate_c2_aux(spec, good, 1, 3, True)
    v2_lanes.validate_c2_aux(spec, list(good), 1, 3, True)  # the parent's decoded aux is a list
    for bad in ((np.array([1.0, 0.5, 1.0]), np.zeros(3), [np.full(3, 0.5), None]),
                (np.ones(3), np.zeros(3), [np.full(3, 1.0), None]),
                (np.ones(3), np.zeros(3)),
                (np.ones(3), np.full(3, np.nan), [np.full(3, 0.5), None])):
        with pytest.raises(ContractError):
            v2_lanes.validate_c2_aux(spec, bad, 1, 3, True)
    for bad_spec in ({"kind": "product", "parts": [{"kind": "rademacher", "p": 0.5}]},
                     {"kind": "product", "parts": [{"kind": "rademacher"}], "extra": 1},
                     {"kind": "product", "parts": ["rademacher", "bogus"]}):
        with pytest.raises(ContractError):
            v2_lanes.normalize_c2_aux_spec(bad_spec, 3)
    # a product without lane laws is still the harness's own (unchanged behaviour)
    plain = {"kind": "product", "parts": [{"kind": "normal"}, {"kind": "uniform_discrete", "k": 3}]}
    assert v2_lanes.normalize_c2_aux_spec(plain, 3) == plain and v2_lanes._gate_aux_spec(plain) == plain
    # the gate sees each lane law as a standard normal, through an exact per-part change of variables
    assert v2_lanes._gate_aux_spec(spec) == {"kind": "product", "parts": [
        {"kind": "normal"}, {"kind": "normal"}, {"kind": "product", "parts": [{"kind": "normal"}, {"kind": "none"}]}]}
    rng = np.random.default_rng(0)
    z = (rng.normal(size=3), rng.normal(size=3), (rng.normal(size=3), None))
    k = v2_lanes._aux_to_kernel(spec, z)
    v2_lanes.validate_c2_aux(spec, k, 1, 3, True)
    back = v2_lanes._aux_from_kernel(spec, k, z)
    assert np.array_equal(back[0], z[0]) and np.array_equal(back[1], z[1])
    assert np.allclose(back[2][0], z[2][0]) and back[2][1] is None
    init = v2_lanes._aux_from_kernel(spec, good, None, rng)  # init: fresh half-normal magnitudes
    assert np.array_equal(np.sign(init[0]), good[0])
    a = v2_lanes.parent_aux(spec, 2, 3, False, rng)
    v2_lanes.validate_c2_aux(spec, a, 2, 3, False)
    assert a[0].shape == (2, 3) and a[1].shape == (2, 3)
    # a scored run with a product(rademacher, normal) aux
    res = v2_lanes.run_c2(Gauss(3), CONTROLS / "c2_lifted_guided_walk.py", BUDGET, seed=1, cost_weights=W)
    assert res.diagnostics["aux_kind"] == "product"


def _skip_gate(ladder_g=(1.0, 0.2), ladder_t=(1.0, 0.2)):
    g = _good_gate()
    for e in g["targets"]:
        e["betas"] = list(ladder_t if e["target"] == "student_t" else ladder_g)
        if e["target"] == "student_t":
            e.pop("replay")
            e.update(skipped=True)
    return g


def test_lane_gate_binds_only_a_legitimate_student_t_skip():
    assert "mixture_crossable" in v2_lanes.INVARIANCE_FAMILIES
    assert v2_eval.lane_gate_binds(_c2_report(_skip_gate()))
    bad = [
        _skip_gate(ladder_t=(1.0, 0.5)),  # proper: student_t had to run
        _skip_gate(ladder_g=(1.0, 0.5)),  # a ladder chosen for student_t alone
        _skip_gate(ladder_t=(1.0, 0.25), ladder_g=(1.0, 0.2)),
    ]
    g = _skip_gate()
    for e in g["targets"]:
        if e["target"] == "banana":
            e.pop("replay")
            e.update(skipped=True)  # only student_t may skip
    bad.append(g)
    g = _skip_gate()
    for e in g["targets"]:
        if e["target"] == "student_t":
            e["betas"] = [1, 0.2]  # not floats
    bad.append(g)
    g = _skip_gate()
    g["targets"] = [e for e in g["targets"] if e["target"] != "gaussian_illcond"]
    bad.append(g)
    for g in bad:
        assert not v2_eval.lane_gate_binds(_c2_report(g))
    ok = v2_lanes.improper_student_t_skip_ok
    assert ok({"target": "student_t", "betas": [1.0, 0.25]}, None)
    assert not ok({"target": "student_t", "betas": [1.0, 0.3]}, None)
    assert not ok({"target": "funnel", "betas": [1.0, 0.1]}, None)


def _gate(sub, families, **kw):
    tg = {t.family: t for t in v2_lanes.invariance_targets(20261202)}
    return v2_lanes.check_c2_invariance(sub, targets=[tg[f] for f in families], n_chains=32, k_steps=10, **kw)


def test_tempered_replica_exchange_passes_tempered_families_and_a_broken_swap_fails(tmp_path):
    src = (CONTROLS / "c2_tempered_replica_exchange.py").read_text()
    # the families that previously had no tempered draws, plus the multimodal one (all five: -m slow)
    r = _gate(CONTROLS / "c2_tempered_replica_exchange.py", ["funnel", "banana", "mixture_crossable"])
    assert r.passed, r.reason
    assert all(e["betas"] == [1.0, 0.6, 0.35] and e["replay"]["passed"] and not e.get("skipped") for e in r.targets)
    # the swap acceptance with the wrong sign favours the hot walker's low-density states
    broken = _sub(tmp_path, src.replace("(lp[w + 1] - lp[w])", "(lp[w] - lp[w + 1])"), "broken.py")
    rb = _gate(broken, ["gaussian_illcond"])
    assert not rb.passed and "invariance rejected" in rb.reason


def test_improper_student_t_ladder_is_skipped_only_with_the_same_ladder(tmp_path):
    src = (CONTROLS / "c2_tempered_replica_exchange.py").read_text()
    low = _sub(tmp_path, src.replace("LADDER = [1.0, 0.6, 0.35]", "LADDER = [1.0, 0.5, 0.2]"), "low.py")
    r = _gate(low, ["gaussian_illcond", "student_t"])
    assert r.passed, r.reason
    t = r.targets[1]
    assert t["target"] == "student_t" and t["skipped"] and t["passed"] and t["betas"] == [1.0, 0.5, 0.2]
    # (a ladder that changes on student_t alone is refused: see test_lane_gate_binds_only_a_legitimate_student_t_skip)


def test_product_rademacher_normal_kernel_passes_and_a_stuck_velocity_fails(tmp_path):
    r = _gate(CONTROLS / "c2_lifted_guided_walk.py", ["gaussian_illcond", "banana"])
    assert r.passed, r.reason
    assert all(e["aux_ok"] and e["replay"]["passed"] for e in r.targets)
    src = (CONTROLS / "c2_lifted_guided_walk.py").read_text()
    # a velocity reset to +1 every step: its law is no longer U{-1, +1}
    stuck = _sub(tmp_path, src.replace("return prop, (s, u)", "return prop, (np.ones(x.size), u)")
                 .replace("return x, (-s, u)", "return x, (np.ones(x.size), u)"), "stuck.py")
    rs = _gate(stuck, ["gaussian_illcond"])
    assert not rs.passed
