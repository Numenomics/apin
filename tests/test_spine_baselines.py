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


def test_parse_cmdstan_csv_counts_warmup_and_sample_leapfrogs_and_strips_warmup_draws(tmp_path) -> None:
    from apin_eval.baselines.cmdstan import _parse_cmdstan_csv

    # Two chain files, each with 2 warmup rows (with warmup divergences!) and 3 sampling rows.
    c1 = tmp_path / "draws_1.csv"
    c1.write_text(
        "# CmdStan chain 1\n"
        "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,z.1,z.2\n"
        "-10.0,0.5,0.1,3,7,1,11.0,99.0,99.0\n"
        "-9.0,0.6,0.1,3,15,1,10.0,88.0,88.0\n"
        "# Adaptation terminated\n"
        "-2.0,0.9,0.2,2,3,0,2.5,0.1,0.2\n"
        "-2.1,0.8,0.2,3,7,1,2.6,0.3,0.4\n"
        "-1.9,0.95,0.2,2,5,0,2.4,0.5,0.6\n",
        encoding="utf-8",
    )
    c2 = tmp_path / "draws_2.csv"
    c2.write_text(
        "# CmdStan chain 2\n"
        "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,z.1,z.2\n"
        "-12.0,0.4,0.1,4,31,1,13.0,77.0,77.0\n"
        "-8.0,0.7,0.1,3,9,0,9.0,66.0,66.0\n"
        "# Adaptation terminated\n"
        "-2.2,0.9,0.2,2,3,0,2.7,1.1,1.2\n"
        "-2.3,0.85,0.2,2,7,0,2.8,1.3,1.4\n"
        "-2.4,0.92,0.2,3,11,0,2.9,1.5,1.6\n",
        encoding="utf-8",
    )

    draws, lp, divergences, total_leapfrogs = _parse_cmdstan_csv(
        [c1, c2],
        warmup_rows_per_file=2,
        expected_chains=2,
        expected_samples_per_file=3,
    )
    assert draws.shape == (6, 2)
    np.testing.assert_allclose(draws[0], [0.1, 0.2])
    np.testing.assert_allclose(draws[-1], [1.5, 1.6])
    assert lp is not None and lp.shape == (6,)
    # Warmup divergences (3 total) must NOT leak into post-warmup divergences (1 total).
    assert divergences == 1
    # Total leapfrog evals must include BOTH warmup (7+15+31+9 = 62) and sampling (3+7+5+3+7+11 = 36).
    assert total_leapfrogs == 98

    with pytest.raises(RuntimeError, match="chain CSV files"):
        _parse_cmdstan_csv([c1], warmup_rows_per_file=2, expected_chains=2, expected_samples_per_file=3)
    with pytest.raises(RuntimeError, match="post-warmup rows"):
        _parse_cmdstan_csv([c1, c2], warmup_rows_per_file=2, expected_chains=2, expected_samples_per_file=4)
    c_bad = tmp_path / "draws_bad.csv"
    c_bad.write_text("lp__,z.1\n-1.0,0.1,999.0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="malformed row"):
        _parse_cmdstan_csv([c_bad])

    # Backwards-compatible default (warmup_rows_per_file=0) keeps all rows.
    draws_all, _, div_all, lf_all = _parse_cmdstan_csv([c1])
    assert draws_all.shape == (5, 2) and div_all == 3 and lf_all == 37


def test_jax_bundle_logp_enables_x64_before_importing_jnp(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _FakeConfig:
        def update(self, key: str, value: bool) -> None:
            events.append(f"config:{key}={value}")

    class _FakeJax:
        config = _FakeConfig()

    def _fake_import_optional(name: str):
        events.append(f"import:{name}")
        if name == "jax":
            return _FakeJax()
        if name == "jax.numpy":
            return np
        raise AssertionError(f"unexpected import_optional({name!r})")

    monkeypatch.setattr(_jax_lane, "import_optional", _fake_import_optional)
    rec = materialize_salted_frontier_bundle("val_rotated_multidriver_funnel_16d", "x64-cold-start-salt", 0, tmp_path / "b")
    data = json.loads((rec.out_dir / "data.json").read_text())
    f = _jax_lane.jax_bundle_logp("val_rotated_multidriver_funnel_16d", data)
    assert events == ["import:jax", "config:jax_enable_x64=True", "import:jax.numpy"]
    pt = np.zeros(int(data["D"]), dtype=np.float64)
    assert np.isfinite(float(f(pt)))


def test_nutpie_metered_run_preserves_counts_on_exception_and_timeout(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from apin_eval.baselines import nutpie_adapter

    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")

    class _FakeMeter:
        def __init__(self, path=None) -> None:
            self.path = path

        def counts(self) -> dict[str, int]:
            return {"log_density": 12, "log_density_gradient": 345, "budget_rejects": 0}

    def _boom_crash(*args, **kwargs):
        raise RuntimeError("boom")

    def _boom_timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(_meter, "ApinMeter", _FakeMeter)
    monkeypatch.setattr(_meter, "run_metered_stan_peer", _boom_crash)
    r_crash = nutpie_adapter.run_nutpie_metered_stan(
        case_id="c",
        stan_file=stan,
        nutpie_module=SimpleNamespace(__version__="0.0-test"),
    )
    assert r_crash.submission.status == "crash"
    assert r_crash.oracle_counts["log_density_gradient"] == 345
    assert r_crash.submission.oracle_counts["log_density_gradient"] == 345

    monkeypatch.setattr(_meter, "run_metered_stan_peer", _boom_timeout)
    r_to = nutpie_adapter.run_nutpie_metered_stan(
        case_id="c",
        stan_file=stan,
        nutpie_module=SimpleNamespace(__version__="0.0-test"),
    )
    assert r_to.submission.status == "timeout"
    assert r_to.oracle_counts["log_density_gradient"] == 345
    assert r_to.submission.oracle_counts["log_density_gradient"] == 345
