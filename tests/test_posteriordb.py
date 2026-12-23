"""Constrained posteriordb scoring, including the offline CPU benchmark paths."""
from types import SimpleNamespace

import numpy as np
import pytest

from apin_eval import colab_orchestrator as co
from apin_eval.baselines import cmdstan, cmdstan_pathfinder_adapter as pathfinder
from apin_eval.posteriordb_targets import PDB_CASE_IDS, PDB_SPLITS, get_posteriordb_target


@pytest.mark.parametrize("cid", PDB_CASE_IDS)
def test_whole_chain_pairs_and_block_means(cid):
    target = get_posteriordb_target(cid)
    assert target.chains.shape == (10, 1000, len(target.param_names))
    ref = SimpleNamespace(
        transform=SimpleNamespace(transform=lambda x: x),
        functionals=SimpleNamespace(means=lambda x, w: x.mean(axis=0)),
    )
    left, right = target.block_references(ref, 8)
    for i in range(8):
        a, b = target.halves(i)
        assert a.shape == b.shape == (5, 1000, len(target.param_names))
        assert sorted(target.partition(i).ravel()) == list(range(10))
        np.testing.assert_allclose(left[i], np.vstack(a).mean(axis=0))
        np.testing.assert_allclose(right[i], np.vstack(b).mean(axis=0))
    assert not np.array_equal(left[0], left[1])


@pytest.mark.slow
@pytest.mark.parametrize("cid", PDB_CASE_IDS)
def test_real_stan_transform(cid):
    t = get_posteriordb_target(cid)
    bs = t.stan.bs
    x = np.zeros((2, 3, t.dim))
    out = t.constrain(x)
    assert out.shape == (2, 3, len(t.param_names))
    base = bs.param_constrain(x[0, 0])
    trace = np.broadcast_to(base, (2, 3, len(base)))
    np.testing.assert_allclose(t.trace_draws(trace, bs.param_names(), bs), out)
    assert np.isfinite(out).all()
    if cid == "pdb_eight_schools_noncentered":
        x[..., :8] = 2.
        x[..., 8:] = [1., np.log(3.)]
        np.testing.assert_allclose(t.constrain(x)[0, 0], [7.] * 8 + [1., 3.])
        x[..., -1] = 1000.
        with pytest.raises(ValueError):
            t.constrain(x)


@pytest.mark.parametrize("split,threads", [("posteriordb", 1), ("posteriordb_holdout", 4)])
def test_cmdstan_csv_scored_once(split, threads, tmp_path, monkeypatch):
    cases = PDB_SPLITS[split]
    assert co.resolve_split_cases((), split) == (cases, split)
    with pytest.raises(ValueError, match="mixed-split"):
        co.make_plan(["pdb_blr", "pdb_arma11"], ["nutpie"])
    cid = cases[1]
    target = get_posteriordb_target(cid)
    stan = ["cmdstan_diag_e", "cmdstan_dense_e", "cmdstan_pathfinder"]
    plan = co.make_plan([cid], stan, n_seeds=2, n_draws=400, n_null=20, budget={"threads": threads})
    assert plan["split"] == split and plan["budget"]["block_split_ref"]
    rows = target.chains[0, :400]
    path = tmp_path / "trace.csv"
    header = ",".join(["lp__", "theta_trans.1", *reversed(target.param_names), "gq"])
    np.savetxt(path, np.column_stack([np.ones((400, 2)), rows[:, ::-1], np.zeros(400)]),
               delimiter=",", header=header, comments="")

    def read_trace(*, param_names, **kw):
        assert tuple(param_names) == target.param_names
        if "metric" in kw:
            values = cmdstan._parse_cmdstan_csv([path], param_names)[0]
        else:
            values = pathfinder.parse_pathfinder_csv(path.read_text(), param_names)[0]
        np.testing.assert_allclose(values, rows)
        return SimpleNamespace(status="ok", draws=values, oracle_counts={}, error=None, wall_seconds=.1), None

    monkeypatch.setattr(co, "_precompiled_cmdstan", lambda *a, **k: (path, .1))
    monkeypatch.setattr(cmdstan, "run_cmdstan_baseline", read_trace)
    monkeypatch.setattr(pathfinder, "run_cmdstan_pathfinder", read_trace)
    monkeypatch.setattr(co, "_precompiled_real_so", lambda *a: pytest.fail("double transform"))
    shard = co.run_worker(plan, tmp_path, probe=lambda: 1.)
    run = co.collect(plan, [shard], require_complete=True)
    assert run["hardware_profile"] == f"cpu-{threads}"
    for method, cell in run["per_case"][cid].items():
        assert cell["status"] == {"ok": 2}
        assert cell["bias_ess"]["debiased_bias_ess"] > 0


@pytest.mark.parametrize("cid", PDB_CASE_IDS)
def test_posteriordb_jax_numpy_backend_finite(cid, tmp_path):
    import json
    from apin_eval.baselines import _jax_lane

    target = get_posteriordb_target(cid)
    bundle = target.materialize(tmp_path / cid)
    data = json.loads((bundle.out_dir / "data.json").read_text())
    fn = _jax_lane.jax_bundle_logp(cid, data, jnp=np)
    pts, _, _ = _jax_lane.case_parity_spec(cid, target.dim, seed=0)
    vals = np.array([float(fn(p)) for p in pts[:4]], dtype=np.float64)
    assert np.isfinite(vals).all()


def test_complete_eight_block_release_and_board_projections(tmp_path, monkeypatch):
    """Exercise publication without depending on the next machine benchmark."""
    import json
    from eval.scripts import export_v05_apin_release as release
    from scripts import export_v3_site_data as site

    for source in site.COLAB_DIR.glob("*.json"):
        if not source.name.startswith(("sota_bakeoff_cpu", "sota_bakeoff_friends", "sota_bakeoff_bnn", "bnn_protocol")):
            (tmp_path / source.name).symlink_to(source)
    with pytest.raises(ValueError, match="missing posteriordb"):
        list(release.cpu_file_specs(tmp_path, require_complete=True))

    for split, name, lane in (*release.CPU_FILE_SPECS, (*release.FRIENDS, None), (*release.BNN_STUDY, None)):
        cases, _ = co.resolve_split_cases((), split)
        methods = ["numenomics", "nutpie", "numpyro"]
        plan = co.make_plan(cases, methods, n_seeds=8, block_split_ref=True, budget=co.sota_bakeoff_budget(1 if lane else 4))
        cells = []
        for c in plan["cells"]:
            missing = split in PDB_SPLITS and c["method"] == "numpyro"
            cells.append([c["cell_id"], "unavailable" if missing else "ok", None, 0, .1, 200, 0])
        ok = {"n": 8, "status": {"ok": 8}, "rungs": {"none": 8}, "median_n_rel": 0,
              "median_wall_s": .1, "median_evals": 200, "open_score": .2,
              "bias_ess": {"bias_ess": 123., "debiased_bias_ess": 250.}}
        per_case = {cid: {m: {"n": 8, "status": {"unavailable": 8}}
                          if split in PDB_SPLITS and m == "numpyro" else ok for m in methods}
                    for cid in cases}
        doc = dict(plan, schema=release.RUN_SCHEMA, hardware_profile=lane or "cpu-4",
                   cells=cells, cells_columns=release.CELLS_COLUMNS, per_case=per_case,
                   quarantine_policy="excluded", shards=[])
        (tmp_path / name).write_text(json.dumps(doc))

    with pytest.raises(ValueError, match="missing BNN protocol"):
        release.build_release(tmp_path, require_complete=True)
    (tmp_path / release.BNN_PROTOCOL_FILE).write_text(json.dumps({"schema": release.BNN_PROTOCOL_SCHEMA, "rows": []}))
    exported = release.build_release(tmp_path, require_complete=True)["paper_evals"]
    assert exported["n_ood_targets"] == 4
    for lane in ["cpu-1", "cpu-4"]:
        for split, ids in PDB_SPLITS.items():
            targets = [t for t in exported["targets"] if t["suite"] == f"{lane}/{split}"]
            assert {t["target"] for t in targets} == set(ids)
            assert all(t["locked_ood"] == split.endswith("_holdout") for t in targets)
            assert all(set(t["methods"]) == {"numenomics", "nutpie"} for t in targets)
    monkeypatch.setattr(site, "COLAB_DIR", tmp_path)
    output = site.build_v3_baseline_payload(keep_full_metrics=True)
    for lane, size in [("cpu-1", 20), ("cpu-N", 27)]:
        boards = {r["suite"]: r for r in output["runs"] if r["hardware_profile"] == lane and r["method"] == "nutpie"}
        assert boards["frontier"]["n_cases"] == size
        assert boards["frontier_posteriordb"]["n_cases"] == 6
        assert boards["frontier_posteriordb_holdout"]["n_cases"] == 2
        assert {k for k in boards if k.startswith("frontier_pdb_")} == {
            "frontier_" + cid for cid in PDB_SPLITS["posteriordb"]}


def test_challenge_uses_each_replicates_chain_split():
    from apin_eval.metrics import weighted_spearman_corr
    from apin_eval.panels import build_frontier_board_panel

    case, = build_frontier_board_panel("frontier_pdb_eight_schools_noncentered")
    assert case.case_spec.for_run(0) is case.case_spec
    for block in (0, 1, 2):
        spec = case.case_spec.for_run(block)
        a, b = map(np.vstack, case.target.halves(block))
        assert tuple(c.name for c in spec.coord_refs) == case.target.param_names
        np.testing.assert_allclose([c.mean for c in spec.coord_refs], a.mean(axis=0))
        np.testing.assert_allclose(spec.ref_corr, weighted_spearman_corr(a))
        assert spec.mmd_calibration is not None
        left, right = spec.ref_halves
        assert left["mean:tau"] == pytest.approx(0)
        assert right["mean:tau"] == pytest.approx((b[:, -1].mean() - a[:, -1].mean()) / a[:, -1].std())
