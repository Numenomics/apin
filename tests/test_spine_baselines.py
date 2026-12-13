"""Baseline lanes: meter ABI wrapper, JAX parity gate (NumPy stand-ins), Pathfinder CSV parsing."""

from __future__ import annotations

import ctypes
import json

import numpy as np
import pytest

from apin_eval.baselines import _jax_lane, _meter
from apin_eval.baselines.cmdstan_pathfinder_adapter import PATHFINDER_NUM_PATHS, parse_pathfinder_csv
from apin_eval.frontier_stan import bundle_log_density, materialize_salted_frontier_bundle


def test_meter_counts_struct_mirrors_rust_abi() -> None:
    assert ctypes.sizeof(_meter.ApinMeterCounts) == 8 * 8
    assert _meter.COUNT_FIELDS == (
        "log_density",
        "log_density_gradient",
        "log_density_hessian",
        "log_density_hvp",
        "param_constrain",
        "param_unconstrain",
        "nan_inf_rejects",
        "budget_rejects",
    )
    env = _meter.envelope("/tmp/real.so", {"D": 2})
    assert set(env) == {_meter.ENVELOPE_SO_KEY, _meter.ENVELOPE_DATA_KEY}
    assert json.loads(_meter.envelope_json("/tmp/real.so", {"D": 2}))[_meter.ENVELOPE_DATA_KEY] == {"D": 2}


def test_meter_missing_library_is_a_clean_error(tmp_path) -> None:
    assert not _meter.meter_available(tmp_path / "nope.so")
    with pytest.raises(_meter.MeterUnavailableError):
        _meter.ApinMeter(tmp_path / "nope.so")


@pytest.mark.skipif(not _meter.meter_available(), reason="libapin_meter.so not built")
def test_meter_library_loads_and_counts_reset() -> None:
    m = _meter.ApinMeter()
    m.reset_counts()
    assert set(m.counts()) == set(_meter.COUNT_FIELDS) and all(v == 0 for v in m.counts().values())
    m.set_budget(10)


def _numpy_lp_grad(case_id: str, data: dict, eps: float = 0.0):
    def f(x: np.ndarray) -> tuple[float, np.ndarray]:
        d = x.size
        h = 1e-6
        pts = np.vstack([x + h * np.eye(d), x - h * np.eye(d), x[None]])
        v = bundle_log_density(case_id, data, pts)
        return float(v[-1]) * (1.0 + eps), (v[:d] - v[d : 2 * d]) / (2 * h)

    return f


def test_parity_gate_passes_identical_and_blocks_perturbed(tmp_path) -> None:
    rec = materialize_salted_frontier_bundle("exact_student_t_4d", "parity-gate-test-salt-01", 0, tmp_path / "b")
    data = json.loads((rec.out_dir / "data.json").read_text())
    pts = _jax_lane.parity_points(4, seed=1)
    assert pts.shape == (_jax_lane.PARITY_POINTS, 4) == (32, 4)
    ref = _numpy_lp_grad("exact_student_t_4d", data)
    rep = _jax_lane.require_parity(ref, ref, pts)
    assert rep.passed and rep.max_lp_err == 0.0
    with pytest.raises(_jax_lane.ParityGateError):
        _jax_lane.require_parity(ref, _numpy_lp_grad("exact_student_t_4d", data, eps=1e-6), pts)
    bad = _jax_lane.check_parity(ref, lambda x: (float("nan"), np.zeros(4)), pts)
    assert not bad.passed and bad.to_json()["passed"] is False


def test_meter_exports_the_23_symbol_bridgestan_abi() -> None:
    import re

    src = (_meter.ROOT / "crates" / "apin-meter" / "src" / "lib.rs").read_text(encoding="utf-8")
    syms = set(re.findall(r"pub (?:static|(?:unsafe )?extern \"C\" fn) (bs_\w+)", src))
    abi = syms - {"bs_log_density_hvp"}  # legacy alias of bs_log_density_hessian_vector_product
    assert len(abi) == 23 and {"bs_set_print_callback", "bs_param_initialize", "bs_major_version"} <= abi
    assert "23-symbol" in (_meter.__doc__ or "")


def test_jax_bundle_logp_numpy_backend_matches_mirror(tmp_path) -> None:
    from apin_eval.frontier_stan import FRONTIER_STAN_CASE_IDS

    for cid in FRONTIER_STAN_CASE_IDS:
        rec = materialize_salted_frontier_bundle(cid, "jax-lane-test-salt-0001", 2, tmp_path / cid)
        data = json.loads((rec.out_dir / "data.json").read_text())
        f = _jax_lane.jax_bundle_logp(cid, data, np)
        pts = _jax_lane.parity_points(int(data["D"]), seed=3)
        want = bundle_log_density(cid, data, pts)
        got = np.array([float(f(p)) for p in pts])
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-9)


def test_jax_lane_timing_split() -> None:
    t = _jax_lane.LaneTiming(jit_s=1.5, sampling_s=2.0)
    assert t.total_s == 3.5


def test_pathfinder_csv_parse() -> None:
    text = "# comment\n# more\nlp_approx__,lp__,z.1,z.2\n-1.0,-2.0,0.5,1.5\n-1.1,-2.1,0.6,1.6\n#done\n"
    draws, names, lp = parse_pathfinder_csv(text)
    assert names == ["z.1", "z.2"] and draws.shape == (2, 2)
    np.testing.assert_allclose(draws[1], [0.6, 1.6])
    np.testing.assert_allclose(lp, [-2.0, -2.1])
    d2, n2, _ = parse_pathfinder_csv(text, ["z.2"])
    assert n2 == ["z.2"] and d2.shape == (2, 1)
    with pytest.raises(ValueError):
        parse_pathfinder_csv("# only comments\n")
    assert PATHFINDER_NUM_PATHS == 8
