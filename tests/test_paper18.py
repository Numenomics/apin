"""Finite-sample identities and protocol checks for the split-reference bake-off."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from apin_eval import eval_orchestrator as co
from apin_eval.baselines._meter import _trace_phase_costs
from apin_eval.baselines.cmdstan import _parse_cmdstan_csv
from apin_eval.gpu_targets import GPUHierarchicalRegressionTarget, GPULogisticRegressionTarget
from apin_eval.referee_v2 import (
    RefereeV2,
    block_split_reference_risk,
    paired_block_risk_contrast,
    raw_importance_split_reference_risk,
    run_diagnostics,
)
from eval.scripts import export_v05_apin_release as export


def test_theorem_one_signed_products_and_ordered_pairs():
    q = np.array([[0., 1], [1., 3], [2., 4]])
    a = np.array([[-2., 0], [1., 2], [1., 3]])
    b = np.array([[2., 3], [1., 1], [0., 2]])
    risk = block_split_reference_risk(q, a, b, [1, 2], 1000)
    np.testing.assert_allclose(risk["mse_hat"], [-2 / 3, 2 / 3])
    np.testing.assert_allclose(risk["bias_ess_f"], [1000, 3])
    np.testing.assert_allclose(risk["var_hat"], q.var(axis=0, ddof=1))
    pairs = [(q[i] - a[i]) * (q[j] - b[j]) for i in range(3) for j in range(3) if i != j]
    np.testing.assert_allclose(risk["b2_hat"], np.mean(pairs, axis=0))
    assert risk["mean_std_risk"] == pytest.approx(-1 / 6)
    assert risk["worst_bias_share"] == pytest.approx(risk["b2_hat"][1] / (2 / 3))


def test_selection_uses_other_blocks_only_and_averages_before_inversion():
    q = np.array([[1., 4], [2., 2]])
    r = block_split_reference_risk(q, q * 0, q * 0, [1, 1], 100)
    # Block 1 is tied so block 0 uses index 0. Block 1 uses index 1.
    assert r["debiased_worst_risk"] == 2.5
    assert r["debiased_worst_risk_se"] == pytest.approx(1.5)
    assert r["debiased_bias_ess"] == 0.4
    one = block_split_reference_risk([[0]], [[-1]], [[1]], [1], 50)
    assert one["mse_hat"][0] == -1 and one["bias_ess"] == 50
    assert "debiased_bias_ess" not in one


def test_theorem_two_shared_reference_floor_and_paired_interval():
    # Exhaust the law of two independent centered Rademacher halves. For Q=0
    # the shared-reference variance floor stays at one regardless of replication.
    estimates = []
    for a, b in product((-1, 1), repeat=2):
        zero = np.zeros((8, 1))
        estimates.append(block_split_reference_risk(zero, a + zero, b + zero, [1], 10)["mse_hat"][0])
    assert np.var(estimates) == 1
    q, p, a, b = np.random.default_rng(42).normal(size=(4, 8, 4))
    var = np.arange(1, 5)
    d = paired_block_risk_contrast(q, p, a, b, var)
    diff = (((q - a) * (q - b) - (p - a) * (p - b)) / var).mean(axis=1)
    assert d["mean_diff"] == pytest.approx(diff.mean())
    assert d["se"] == pytest.approx(diff.std(ddof=1) / np.sqrt(8))
    assert d["ci95_low"] == pytest.approx(diff.mean() - 2.36462425 * d["se"])
    assert d["ci95_high"] == pytest.approx(diff.mean() + 2.36462425 * d["se"])
    for key in ("mean_diff", "se", "ci95_low", "ci95_high"):
        assert paired_block_risk_contrast(q, q, a, b, var)["cross_fitted_worst"][key] == 0
    assert paired_block_risk_contrast([[0]], [[1]], [[0]], [[0]], [1])["mean_diff"] == -1


def test_theorem_three_raw_weight_scale_and_variance():
    # Uniform proposal on {0, 1}, raw weights 1 and 3. Z=2, mu=3/4, variance=3/16.
    for shift in (0, np.log(2)):
        rows = [raw_importance_split_reference_risk(
            [0.25], np.full((10, 1), a), np.full(10, np.log(1 + 2*a)),
            np.full((10, 1), b), np.full(10, np.log(1 + 2*b)), shift)
            for a, b in product((0, 1), repeat=2)]
        scale = np.exp(-2 * shift) * 4
        assert np.mean([r["mse_hat"] for r in rows]) == pytest.approx(scale * 0.25)
        assert np.mean([r["var_hat"] for r in rows]) == pytest.approx(scale * 3 / 16)
        assert all(r["audit_a"]["pareto_k"] == r["audit_b"]["pareto_k"] == 0 for r in rows)


@pytest.mark.parametrize("target", [
    GPULogisticRegressionTarget(n_obs=150, dim=3),
    GPUHierarchicalRegressionTarget(n_obs=180, n_features=2, n_groups=6),
])
def test_raw_gpu_proposals_and_scoring(target, monkeypatch):
    from apin_eval.contracts import RunSubmission
    from scripts import colab_bench_gpu_t4 as gpu

    monkeypatch.setattr(gpu, "_BIAS_ESS_N_NULL", 20)
    x, w, c = target._draw_is_raw(n_draws=100, rng=np.random.default_rng(2))
    y, v, d = target._draw_is_raw(n_draws=100, rng=np.random.default_rng(3))
    assert c == d and np.isfinite(c)
    assert not np.array_equal(x, y) and not np.array_equal(w, v)
    assert x.shape == (100, target.dim)
    ref = gpu._get_case_referee(target.case_id, target, {})
    subs = [RunSubmission(target.case_id, "peer", i, 1., draws=z) for i, z in enumerate([x, y])]
    cache = {}
    out = gpu._gpu_block_scores(ref, target, subs, cache)
    assert len(cache) == 4 and len(out["reference_audit"]) == 2
    assert np.isfinite(out["debiased_bias_ess"])
    assert out == gpu._gpu_block_scores(ref, target, subs[::-1], cache)


def test_disjoint_pool_segments_and_exact_block_seeding():
    ref = SimpleNamespace(case_id="toy", transform=SimpleNamespace(transform=lambda x: x),
                          functionals=SimpleNamespace(means=lambda x, _: x.mean(axis=0)))
    a, b = RefereeV2.block_references(ref, 8, pool_b=np.arange(48)[:, None])
    np.testing.assert_array_equal(a.ravel(), np.arange(1, 48, 6))
    np.testing.assert_array_equal(b.ravel(), np.arange(4, 48, 6))
    with pytest.raises(ValueError):
        RefereeV2.block_references(ref, 8, pool_b=np.arange(15)[:, None])

    def exact(rng, n):
        assert n == 8000
        return rng.normal(size=(n, 1))

    def pairs(plan):
        return np.stack(RefereeV2.block_references(ref, 8, secret=co.bench_secret(plan), sample_exact=exact))

    assert np.unique(pairs("one")).size == 16
    np.testing.assert_array_equal(pairs("one"), pairs("one"))
    assert not np.array_equal(pairs("one"), pairs("two"))


@pytest.fixture(scope="module")
def bakeoff(tmp_path_factory):
    plan = co.make_plan(["exact_bimodal_2d"], ["numenomics", "peer", "absent"], n_draws=128,
                        n_seeds=8, base_seed=400, n_null=20, budget=co.sota_bakeoff_budget(1))

    def runner(cell, *_):
        if cell.method == "absent":
            return {"status": "unavailable"}
        x = np.random.default_rng(cell.seed).normal(size=(2, 64, 2))
        return dict(status="ok", draws=x, wall_seconds=4, warmup_seconds=2, sampling_seconds=1,
                    compile_seconds=3, jit_seconds=1, warmup_evals=cell.seed, sampling_evals=20,
                    divergences=1, evals=cell.seed + 20,
                    log_weights=np.linspace(0, 1, 128) if cell.method == "peer" else None)

    res = co.run_worker({**plan, "shard": 0}, tmp_path_factory.mktemp("bakeoff"),
                        method_runner=runner, probe=lambda: 1., pairs=[(0, None)])
    return plan, res


def test_eight_blocks_export_seed_alignment_and_measured_medians(bakeoff):
    plan, res = bakeoff
    doc = co.collect(plan, [{**res, "rows": res["rows"][::-1]}])
    co.assert_no_runtime_failures(doc)
    [target] = export.cpu_targets(doc, "cpu-1/dev", "test")
    assert set(target["methods"]) == {"numenomics", "peer"}
    hero, peer = (target["methods"][key] for key in ("numenomics", "peer"))
    assert hero["seeds"]["diag_clean"] == [False] * 8
    assert len(peer["seeds"]["pareto_k"]) == len(peer["seeds"]["kish_ess"]) == 8
    assert peer["apin"]["paired_risk"]["n_blocks"] == 8
    for field in ("mean_std_risk", "debiased_bias_ess", "bias_ess", "worst_bias_share"):
        assert field in peer["apin"]
    for field, value in dict(compile_s=3, jit_s=1, warmup_s=2, sampling_s=1,
                             warmup_evals=403.5, sampling_evals=20).items():
        assert hero["apin"][field] == value
    assert hero["apin"]["bias_ess"] > 0
    assert len(co.dump_run(doc)) < co.RUN_JSON_MAX_BYTES
    export.serialize(target)


@pytest.mark.parametrize("bad", ["crash", "invalid", "timeout", "abstain", "missing", "unavailable"])
def test_assert_no_runtime_failures(bakeoff, bad):
    plan, res = bakeoff
    rows = list(res["rows"])
    idx = next(i for i, r in enumerate(rows) if r["method"] == "numenomics" and r["status"] == "ok")
    if bad == "missing":
        rows.pop(idx)
    else:
        rows[idx] = {**rows[idx], "status": bad}
    with pytest.raises(ValueError):
        co.collect(plan, [{**res, "rows": rows}])
    legacy = {**plan, "budget": {}}
    with pytest.raises(ValueError):
        co.collect(legacy, [{**res, "rows": rows}], require_complete=True)
    doc = co.collect(plan, [res])
    if bad == "missing":
        doc["cells"].pop(idx)
    else:
        doc["cells"][idx][1] = bad
    with pytest.raises(ValueError):
        export.assert_no_runtime_failures(doc)


def test_phase_metadata(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("lp__,n_leapfrog__,z\n1,7,0\n1,3,1\n# Elapsed Time: 0.25 seconds (Warm-up)\n"
                 "#               0.5 seconds (Sampling)\n")
    costs = {}
    *_, total = _parse_cmdstan_csv([p], warmup_rows_per_file=1, phase_costs=costs)
    assert total == 10
    assert costs == dict(warmup_seconds=.25, sampling_seconds=.5, warmup_evals=7, sampling_evals=3)
    trace = SimpleNamespace(warmup_sample_stats={"n_steps": [[3, 4]], "perf_counter_diff": [[.125, .125]]},
                            sample_stats={"n_steps": [[1, 2]], "perf_counter_diff": [[.25, .25]]})
    assert _trace_phase_costs(trace) == costs


def test_diagnostics_are_independent_of_accuracy_and_execution():
    x = np.random.default_rng(42).normal(size=(4, 500, 2))
    ok = run_diagnostics(x)
    assert ok["diag_clean"] is True
    assert isinstance(ok["min_ess_bulk"], float) and ok["min_ess_bulk"] > 500.0
    assert isinstance(ok["min_ess_tail"], float) and ok["min_ess_tail"] > 500.0
    div = run_diagnostics(x, divergences=1)
    assert div["diag_clean"] is False
    assert div["max_rhat"] == ok["max_rhat"]
    assert div["min_ess_bulk"] == ok["min_ess_bulk"]
    assert div["min_ess_tail"] == ok["min_ess_tail"]
    single = run_diagnostics(x[:1])
    assert single["diag_clean"] is None
    assert single.get("min_ess_bulk") is None and single.get("min_ess_tail") is None
    short = run_diagnostics(x[:, :3])
    assert short["diag_clean"] is False
    assert short["max_rhat"] is None and short["min_ess_bulk"] is None and short["min_ess_tail"] is None
    unweighted = run_diagnostics(x, np.zeros(2000))
    assert unweighted["diag_clean"] is None
    assert unweighted.get("min_ess_bulk") is None and unweighted.get("min_ess_tail") is None
    const = run_diagnostics(x * 0)
    assert const["diag_clean"] is False
    assert const["min_ess_bulk"] == 0.0 and const["min_ess_tail"] == 0.0
    collapsed = run_diagnostics(None, np.r_[0., np.full(1999, -np.inf)])
    assert collapsed == {"converged": False, "diag_clean": False, "pareto_k": None, "kish_ess": 1.0}
    # Incremental SMC tempering weights have small Pareto k-hat by construction of adaptive
    # target_ess=0.5, so they must never certify diag_clean via PSIS k-hat.
    inc_lw = np.random.default_rng(11).normal(0.0, 0.25, size=2000)
    assert run_diagnostics(None, inc_lw)["diag_clean"] is True  # global IS path still certifies
    inc_diag = run_diagnostics(x[:1], inc_lw, incremental_weights=True)
    assert inc_diag == {"converged": None, "diag_clean": None}
    assert run_diagnostics(x, inc_lw, incremental_weights=True) == {"converged": None, "diag_clean": None}


def test_collect_records_seed_and_median_ess(monkeypatch):
    plan = co.make_plan(["exact_bimodal_2d"], ["peer"], n_seeds=3, n_draws=200, n_null=20)
    rng = np.random.default_rng(7)
    ref = SimpleNamespace(calibration_var=np.ones(64), functionals=SimpleNamespace(groups=["test"] * 64))
    monkeypatch.setattr(co.RefereeCache, "get", lambda self, cid: ref)
    monkeypatch.setattr(co.RefereeCache, "block_references", lambda self, cid: rng.normal(size=(2, 3, 64)))
    bulks = [100.5, 250.25, 180.0]
    tails = [80.0, 140.5, 120.75]
    rows = [
        dict(
            **cell,
            verdict=dict(status="ok", rung=None, n_rung=0, n_rel=0, reliability="silent_fail"),
            status="ok",
            wall_seconds=1.0,
            evals=1000,
            diag_clean=True,
            max_rhat=1.01,
            min_ess_bulk=bulks[i],
            min_ess_tail=tails[i],
            divergences=0,
            functional_means=rng.random(64).tolist(),
        )
        for i, cell in enumerate(plan["cells"])
    ]
    doc = co.collect(plan, [dict(plan_id=plan["plan_id"], shard=0, rows=rows, calibration={"before_s": 0.05, "after_s": 0.05, "drift": 0.0})], block_split_ref=True)
    pc = doc["per_case"]["exact_bimodal_2d"]["peer"]
    assert pc["seed_min_ess_bulk"] == bulks
    assert pc["median_min_ess_bulk"] == 180.0
    assert pc["seed_min_ess_tail"] == tails
    assert pc["median_min_ess_tail"] == 120.75


def test_default_schedule_and_opt_in_block_scoring(bakeoff):
    plan = co.make_plan(["exact_bimodal_2d"], ["numenomics"], budget={"package_defaults": True})
    assert plan["n_draws"] == 4000 and plan["n_seeds"] == 8
    for field in ("max_evaluations", "max_seconds", "peer_max_evals", "peer_timeout_seconds"):
        assert plan["budget"][field] == 0
    plan, shard = bakeoff
    doc = co.collect({**plan, "budget": {}}, [shard], block_split_ref=True)
    assert doc["per_case"]["exact_bimodal_2d"]["peer"]["paired_risk_vs_numenomics"]["n_blocks"] == 8


def test_full_applied_eight_block_size_and_export(monkeypatch):
    plan = co.plan_for_split("applied", ["numenomics", *co.PEER_METHODS], budget=co.sota_bakeoff_budget(1))
    rng = np.random.default_rng(42)
    ref = SimpleNamespace(calibration_var=np.ones(64), functionals=SimpleNamespace(groups=["test"] * 64))
    monkeypatch.setattr(co.RefereeCache, "get", lambda self, cid: ref)
    monkeypatch.setattr(co.RefereeCache, "block_references", lambda self, cid: rng.normal(size=(2, 8, 64)))
    rows = [dict(**cell, verdict=dict(status="ok", rung=None, n_rung=0, n_rel=0, reliability="silent_fail"),
                 status="ok", wall_seconds=1.5, evals=1000, compile_seconds=1, warmup_evals=400, sampling_evals=600,
                 warmup_seconds=.5, sampling_seconds=1, diag_clean=True, max_rhat=1.01, divergences=0,
                 functional_means=rng.random(64).tolist()) for cell in plan["cells"]]
    doc = co.collect(plan, [dict(plan_id=plan["plan_id"], shard=0, rows=rows, calibration={"before_s": 0.05, "after_s": 0.05, "drift": 0.0})])
    n_methods = len(plan["methods"])
    assert len(doc["cells"]) == 8 * 7 * n_methods
    assert len(co.dump_run(doc)) < co.RUN_JSON_MAX_BYTES
    applied = export.friends_block(doc, "test")
    assert len(applied["classical"]) == 4 * n_methods and len(applied["bnn_posterior"]) == 3 * n_methods
