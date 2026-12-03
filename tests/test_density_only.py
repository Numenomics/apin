"""Density-only (`requires = []`) evaluation: the gradient-free baselines of lanes O and C2, the
density-only C2 parent warmup (zero gradient calls end to end), the capability tier on reports
and the pairing of density-only submissions with start_density_only.py only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import logdensity, real_gate, v2_eval, v2_fingerprint, v2_lanes
from harness.logdensity import CapabilityError, ContractError, Counter
from harness.models import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v2_pass3 import Gauss  # noqa: E402
from v2_fakes import fake_report  # noqa: E402

W = v2_eval.SYNTHETIC_COST_WEIGHTS
LANES = ROOT / "autoresearch" / "lanes"
O_DENS = LANES / "O" / "start_density_only.py"
C2_DENS = LANES / "C2" / "start_density_only.py"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"t_dens_{path.parent.name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class NoGradGauss(Gauss):
    """A Gauss whose gradient is never allowed: every call is counted and fails the test."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.grad_calls = 0
        self.density_calls = 0

    def log_density(self, x, propto=False, jacobian=True):
        self.density_calls += 1
        return super().log_density(x, propto, jacobian)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        self.grad_calls += 1
        raise AssertionError("a density-only run asked for a gradient")


class DensityOracle:
    """In-process oracle that counts density calls and refuses gradients (Counter(density_only))."""

    def __init__(self, target):
        self.target = target
        self.dim = target.dim
        self.calls = 0

    def log_density(self, x):
        self.calls += 1
        return self.target.log_density(np.asarray(x))

    def log_density_gradient(self, x):
        raise CapabilityError("density only")


# ---------------------------------------------------------------------------
# The baseline files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", [O_DENS, C2_DENS])
def test_density_only_baselines_are_self_contained_and_declare_no_gradient(path):
    logdensity.check_imports(path.read_text())
    assert _load(path).requires == []
    assert v2_eval.declared_requires(path) == []
    assert v2_eval.declared_requires(LANES / path.parent.name / "start.py") == ["grad"]


@pytest.mark.parametrize("budget", [(2, 20), (5, 40), (50, 200), (300, 1000), (1000, 1500)])
def test_o_density_only_baseline_respects_tight_budgets(budget):
    draws_max, evals = budget
    mod = _load(O_DENS)
    oracle = DensityOracle(Gauss(3))
    b = SimpleNamespace(max_draws=draws_max, max_evaluations=evals, max_seconds=60.0)
    draws, w = mod.approximate(oracle, b, np.random.default_rng(1))
    assert w is None and 2 <= draws.shape[0] <= draws_max and draws.shape[1] == 3
    assert oracle.calls <= evals and np.all(np.isfinite(draws))


def test_o_density_only_baseline_refuses_a_budget_without_two_draws():
    mod = _load(O_DENS)
    for b in (SimpleNamespace(max_draws=1, max_evaluations=1000, max_seconds=1.0),
              SimpleNamespace(max_draws=10, max_evaluations=5, max_seconds=1.0)):
        with pytest.raises(ValueError, match="budget too small"):
            mod.approximate(DensityOracle(Gauss(3)), b, np.random.default_rng(0))


def test_o_density_only_baseline_mixes_on_a_correlated_gaussian():
    mod = _load(O_DENS)
    t = Gauss(4, seed=5)
    oracle = DensityOracle(t)
    out = mod.rwm_run(oracle, SimpleNamespace(max_draws=2000, max_evaluations=60_000, max_seconds=60.0),
                      np.random.default_rng(2))
    d = out["draws"]
    sd = np.sqrt(np.diag(t.cov))
    assert oracle.calls <= 60_000 and out["windows"] >= 3
    assert 0.1 < out["mean_accept"] < 0.5
    assert np.all(np.abs(d.mean(0) - t.mu) / sd < 0.25), (d.mean(0), t.mu)
    assert np.all(np.abs(d.std(0) / sd - 1.0) < 0.25), d.std(0) / sd


# ---------------------------------------------------------------------------
# The density-only C2 parent warmup and run_c2
# ---------------------------------------------------------------------------

def test_parent_density_warmup_uses_only_log_density_within_its_limit():
    t = NoGradGauss(3)
    c = Counter(t, max_evaluations=10**6, max_seconds=60.0, capabilities={"density_only"})
    w = v2_lanes.parent_density_warmup(c, warmup_limit=3000, rng=np.random.default_rng(4))
    assert t.grad_calls == 0 and c.gradient == 0 and c.density == w["warmup_calls"] <= 3000
    ws = v2_lanes.warmup_state_from(w, per_step=16)
    assert set(ws) == {"x0", "eps", "inv_m", "mean", "sd", "window_closed", "adapt_evals", "evals_per_step"}
    assert ws["window_closed"] and ws["eps"] > 0 and np.all(ws["inv_m"] > 0)
    # The adapted variances are near the target's (a long last window).
    assert np.all(np.abs(np.log(ws["inv_m"] / np.diag(t.cov))) < 0.7), (ws["inv_m"], np.diag(t.cov))
    # A tiny limit still gives a valid state (no window, x0 from the initialization).
    w = v2_lanes.parent_density_warmup(c, warmup_limit=5, rng=np.random.default_rng(4))
    assert w["warmup_calls"] <= 5 and w["window_mean"] is None


def test_lane_warmup_picks_by_capabilities():
    t = Gauss(3)
    c = Counter(t, max_evaluations=10**6, max_seconds=60.0)
    g = v2_lanes.lane_warmup(c, set(), num_warmup=50, warmup_limit=500, rng=np.random.default_rng(1))
    assert c.gradient > 0 and g["g"] is not None
    c2 = Counter(t, max_evaluations=10**6, max_seconds=60.0, capabilities={"density_only"})
    d = v2_lanes.lane_warmup(c2, {"density_only"}, num_warmup=50, warmup_limit=500, rng=np.random.default_rng(1))
    assert c2.gradient == 0 and d["g"] is None


def test_run_c2_density_only_kernel_makes_zero_gradient_calls_end_to_end():
    t = NoGradGauss(3)
    res = v2_lanes.run_c2(t, C2_DENS, v2_eval.ApproxBudget(60, 3000, 600.0), seed=7, cost_weights=W)
    assert t.grad_calls == 0 and res.gradient_evals == 0 and res.density_evals <= 3000
    assert res.requires == [] and res.diagnostics["warmup_kind"] == "density_only"
    rep = res.diagnostics["replay"]
    assert rep["unbilled_gradient"] == 0 and rep["unbilled_density"] > 0
    assert res.n_draws == 60 and np.all(np.isfinite(res.draws))


def test_run_c2_density_only_gives_no_gradient_even_to_a_kernel_that_asks(tmp_path):
    sub = tmp_path / "greedy.py"
    sub.write_text(C2_DENS.read_text().replace(
        "    lp = float(oracle.log_density(q))\n",
        "    lp = float(oracle.log_density(q))\n    oracle.log_density_gradient(q)\n", 1))
    t = NoGradGauss(3)
    with pytest.raises(Exception, match="density"):
        v2_lanes.run_c2(t, sub, v2_eval.ApproxBudget(30, 2000, 600.0), seed=1, cost_weights=W, replay=False)
    assert t.grad_calls == 0


def test_run_c2_grad_kernel_warmup_is_unchanged():
    """A gradient kernel still gets Stan's warmup, the same numbers as before the handshake moved
    first (the warmup stream is _rng(seed, "C2", 0)), and identical draws on a rerun."""
    seed, b = 3, v2_eval.ApproxBudget(40, 4000, 600.0)
    res = v2_lanes.run_c2(Gauss(3), LANES / "C2" / "start.py", b, seed=seed, cost_weights=W, replay=False)
    c = Counter(Gauss(3), max_evaluations=b.max_evaluations, max_seconds=600.0)
    w = v2_lanes.parent_warmup(c, num_warmup=b.max_draws, warmup_limit=v2_lanes.adapt_share(b.max_evaluations),
                               rng=v2_lanes._rng(seed, "C2", 0))
    assert res.diagnostics["eps"] == w["eps"] and res.diagnostics["warmup_evals"] == w["warmup_calls"]
    assert "warmup_kind" not in res.diagnostics and res.gradient_evals > 0 and res.requires == ["grad"]
    again = v2_lanes.run_c2(Gauss(3), LANES / "C2" / "start.py", b, seed=seed, cost_weights=W, replay=False)
    assert np.array_equal(res.draws, again.draws)


def test_c2_density_only_baseline_passes_the_invariance_gate_without_gradients(monkeypatch):
    """Every oracle the gate builds is a Counter; none is asked for a gradient (the analytic shapes
    compute their log density through their own gradient code, so the count is taken at the oracle)."""
    grads = [0]
    real = Counter.log_density_gradient

    def counting(self, theta):
        grads[0] += 1
        return real(self, theta)

    monkeypatch.setattr(Counter, "log_density_gradient", counting)
    rep = v2_lanes.check_c2_invariance(C2_DENS, targets=v2_lanes.invariance_targets(20261202, 4),
                                       n_chains=32, k_steps=10)
    assert rep.passed, rep.reason
    assert grads[0] == 0
    assert all(e["replay"]["passed"] for e in rep.targets)
    # The same gate on the gradient baseline does ask for gradients (the counter works).
    base = v2_lanes.check_c2_invariance(LANES / "C2" / "start.py", targets=v2_lanes.invariance_targets(20261202, 4)[:1],
                                        n_chains=16, k_steps=10)
    assert grads[0] > 0 and base.targets


# ---------------------------------------------------------------------------
# Tiers on reports and pairing
# ---------------------------------------------------------------------------

def test_capability_tier_and_requires_agreement():
    assert v2_eval.capability_tier([], "O") == "density_only"
    assert v2_eval.capability_tier([], "C2") == "density_only"
    assert v2_eval.capability_tier([], "C1") == "grad"  # the parent's NUTS uses gradients
    assert v2_eval.capability_tier(["grad"], "O") == "grad"
    assert v2_eval.capability_tier(None, "O") == "grad"
    recs = [v2_eval.ReplicateRecord(rep_id=i, seed=i, requested_budget={}, requires=r)
            for i, r in enumerate([[], [], None])]
    assert v2_eval.requires_from_records(recs) == []
    recs.append(v2_eval.ReplicateRecord(rep_id=9, seed=9, requested_budget={}, requires=["grad"]))
    with pytest.raises(ContractError, match="different `requires`"):
        v2_eval.requires_from_records(recs)
    assert v2_eval.requires_from_records([]) is None


def test_declared_requires_reads_the_file_statically(tmp_path):
    p = tmp_path / "s.py"
    for text, want in (("requires = []\n", []), ("requires = ('grad',)\n", ["grad"]), ("x = 1\n", ["grad"]),
                       ("requires = make()\n", None), ("requires: list = []\n", [])):
        p.write_text(text)
        assert v2_eval.declared_requires(p) == want, text


def test_pairing_density_only_candidate_with_the_density_only_baseline():
    panel = real_gate.official_panel()
    dens_sha = hashlib.sha256(O_DENS.read_bytes()).hexdigest()
    grad_sha = hashlib.sha256((LANES / "O" / "start.py").read_bytes()).hexdigest()
    base_d = fake_report("O", panel, 100.0, sha=dens_sha, requires=[])
    base_g = fake_report("O", panel, 100.0, sha=grad_sha, requires=["grad"])
    cand_d = fake_report("O", panel, 50.0, sha="c" * 64, requires=[])
    cand_g = fake_report("O", panel, 50.0, sha="d" * 64, requires=["grad"])
    assert base_d.capability_tier == "density_only" and base_g.capability_tier == "grad"
    # Matching tiers pair, and each start file is the lane start of its own tier.
    assert v2_eval.baseline_is_lane_start(base_d, candidate=cand_d)
    assert v2_eval.baseline_is_lane_start(base_g, candidate=cand_g)
    assert v2_eval.baseline_is_lane_start(base_g)  # no candidate: unchanged behavior
    cmp = v2_eval.compare_paired_reports(base_d, cand_d, n_boot=0)
    assert cmp.raw_speedup == pytest.approx(2.0)
    # Mismatched tiers are refused, in both directions.
    for b, c in ((base_g, cand_d), (base_d, cand_g)):
        with pytest.raises(ValueError, match="capability tiers"):
            v2_eval.check_pairing(b, c)
        with pytest.raises(ValueError, match="capability tiers"):
            v2_eval.compare_paired_reports(b, c, n_boot=0)
        assert not v2_eval.baseline_is_lane_start(b, candidate=c)
    # A density-only report whose source is start.py is not a density-only lane start.
    fake = fake_report("O", panel, 100.0, sha=grad_sha, requires=[])
    assert not v2_eval.baseline_is_lane_start(fake)
    # Reports round-trip their tier.
    again = v2_eval.report_from_dict(json.loads(json.dumps(base_d.to_dict())))
    assert again.requires == [] and v2_eval.report_tier(again) == "density_only"


def test_start_files_yardsticks_and_fingerprint_cover_density_only_baselines():
    assert real_gate.start_file("O") == LANES / "O" / "start.py"
    assert real_gate.start_file("O", density_only=True) == O_DENS
    assert real_gate.start_file("C2", density_only=True) == C2_DENS
    assert real_gate.yardstick_file("C2", density_only=True).name == "yardstick_density_only.json"
    gate = real_gate.load()
    assert real_gate.yardstick_id(gate) == gate["yardstick"]
    assert real_gate.yardstick_id(gate, "density_only") == gate["yardstick"] + ".density_only"
    h = v2_fingerprint.baseline_hashes()
    assert h["O:density_only"] == hashlib.sha256(O_DENS.read_bytes()).hexdigest()
    assert h["C2:density_only"] == hashlib.sha256(C2_DENS.read_bytes()).hexdigest()
    assert "C1:density_only" not in h and h["O"] == hashlib.sha256((LANES / "O" / "start.py").read_bytes()).hexdigest()


def test_density_only_baseline_report_uses_its_own_file_record_and_cache(monkeypatch, tmp_path):
    panel = real_gate.official_panel()
    dens_sha = hashlib.sha256(O_DENS.read_bytes()).hexdigest()
    calls = []

    def evaluate(path, lane, pn, **kw):
        calls.append(Path(path).name)
        req = [] if Path(path).name == "start_density_only.py" else ["grad"]
        return fake_report(lane, pn, 100.0, sha=hashlib.sha256(Path(path).read_bytes()).hexdigest(), requires=req)

    monkeypatch.setattr(real_gate, "evaluate", evaluate)
    kw = dict(digest="ab" * 32, cache_dir=tmp_path / "cache", use_queue=False)
    rep, src = real_gate.baseline_report("O", panel, density_only=True, frozen=tmp_path / "none.json", **kw)
    assert src == "live" and calls == ["start_density_only.py"] and rep.source_sha256 == dens_sha
    cached = list((tmp_path / "cache").glob("*.json"))
    assert len(cached) == 1 and cached[0].name.startswith("O-density_only-")
    assert json.loads(cached[0].read_text())["role"] == "start_density_only"
    rep, src = real_gate.baseline_report("O", panel, density_only=True, frozen=tmp_path / "none.json", **kw)
    assert src == "cached" and len(calls) == 1
    # The gradient baseline never reads the density-only cache.
    rep, src = real_gate.baseline_report("O", panel, frozen=tmp_path / "none.json", **kw)
    assert src == "live" and calls[-1] == "start.py" and v2_eval.report_tier(rep) == "grad"
    # A frozen density-only record binds only as the density-only baseline.
    frozen = tmp_path / "yardstick_density_only.json"
    frozen.write_text(cached[0].read_text())
    rep, src = real_gate.baseline_report("O", panel, density_only=True, frozen=frozen, cache_dir=None,
                                         digest="ab" * 32, use_queue=False)
    assert src == "frozen"
    n = len(calls)
    rep, src = real_gate.baseline_report("O", panel, frozen=frozen, cache_dir=None, digest="ab" * 32,
                                         use_queue=False)
    assert src == "live" and len(calls) == n + 1


def test_gate_run_pairs_a_density_only_submission_with_start_density_only(monkeypatch, tmp_path):
    from v2_fakes import bind_everything

    bind_everything(monkeypatch)
    seen = []

    def fake_baseline(lane, panel, **kw):
        seen.append(kw.get("density_only", False))
        req = [] if kw.get("density_only") else ["grad"]
        return fake_report(lane, panel, 100.0, sha="b" * 64, requires=req), "frozen"

    def fake_evaluate(sub, lane, panel, **kw):
        return fake_report(lane, panel, 50.0, sha="c" * 64, requires=v2_eval.declared_requires(sub))

    monkeypatch.setattr(real_gate, "baseline_report", fake_baseline)
    monkeypatch.setattr(real_gate, "evaluate", fake_evaluate)
    monkeypatch.setattr(real_gate, "release_digest", lambda panel: "ef" * 32)
    gate = real_gate.load()
    for lane in ("O", "C2"):
        sub = tmp_path / f"{lane}.py"
        sub.write_text(C2_DENS.read_text() if lane == "C2" else O_DENS.read_text())
        res = real_gate.run(sub, lane, work_dir=tmp_path / lane, use_queue=False, log=lambda *_: None)
        assert seen[-1] is True and res["capability_tier"] == "density_only"
        assert res["yardstick"] == gate["yardstick"] + ".density_only" and res["passed"]
    sub = tmp_path / "grad.py"
    sub.write_text((LANES / "O" / "start.py").read_text())
    res = real_gate.run(sub, "O", work_dir=tmp_path / "g", use_queue=False, log=lambda *_: None)
    assert seen[-1] is False and res["capability_tier"] == "grad" and res["yardstick"] == gate["yardstick"]
    # A C1 file that declares requires = [] stays on start.py (the parent's NUTS uses gradients).
    sub = tmp_path / "c1.py"
    sub.write_text("requires = []\ndef adapt_metric(o, b, rng):\n    return {}\n")
    res = real_gate.run(sub, "C1", work_dir=tmp_path / "c1", use_queue=False, log=lambda *_: None)
    assert seen[-1] is False and res["capability_tier"] == "grad"


def test_gate_run_corrects_a_baseline_when_the_handshake_disagrees_with_the_file(monkeypatch, tmp_path):
    from v2_fakes import bind_everything

    bind_everything(monkeypatch)
    seen = []

    def fake_baseline(lane, panel, **kw):
        seen.append(bool(kw.get("density_only")))
        return fake_report(lane, panel, 100.0, sha="b" * 64, requires=[] if kw.get("density_only") else ["grad"]), "frozen"

    monkeypatch.setattr(real_gate, "baseline_report", fake_baseline)
    monkeypatch.setattr(real_gate, "evaluate",
                        lambda sub, lane, panel, **kw: fake_report(lane, panel, 50.0, sha="c" * 64, requires=[]))
    monkeypatch.setattr(real_gate, "release_digest", lambda panel: "ef" * 32)
    sub = tmp_path / "dyn.py"
    sub.write_text("requires = list()\ndef approximate(o, b, r):\n    pass\n")  # not readable statically
    res = real_gate.run(sub, "O", work_dir=tmp_path / "w", use_queue=False, log=lambda *_: None)
    assert seen == [False, True] and res["capability_tier"] == "density_only"


def test_hvp_only_is_not_classified_as_density_only():
    assert v2_eval.capability_tier([], "O") == "density_only"
    assert v2_eval.capability_tier([], "C2") == "density_only"
    assert v2_eval.capability_tier(["hvp"], "O") == "grad"
    assert v2_eval.capability_tier(["hvp"], "C2") == "grad"
    assert v2_eval.capability_tier(["grad", "hvp"], "O") == "grad"
