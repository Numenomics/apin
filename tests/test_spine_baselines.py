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
    r_shims = {"bs_log_density_hessian_R", "bs_log_density_hessian_vector_product_R"}
    abi = syms - {"bs_log_density_hvp"} - r_shims  # legacy alias + R shims
    assert len(abi) == 23 and {"bs_set_print_callback", "bs_param_initialize", "bs_major_version"} <= abi
    assert r_shims <= syms
    assert "23-symbol" in (_meter.__doc__ or "")


def test_meter_grad_equiv_helpers_and_backward_compatibility() -> None:
    assert _meter.HVP_GRAD_EQUIV_COST == 2
    assert _meter.grad_equiv_evals(None) == 0
    assert _meter.total_metered_evals({}) == 0

    # Legacy snapshot without HVP / Hessian / extra ledger fields defaults missing keys to 0.
    legacy = {"log_density": 5, "log_density_gradient": 11}
    assert _meter.grad_equiv_evals(legacy) == 11
    assert _meter.total_metered_evals(legacy) == 16

    # HVP alone needs no model dimension.
    hvp_only = {"log_density": 2, "log_density_gradient": 3, "log_density_hvp": 4}
    assert _meter.grad_equiv_evals(hvp_only) == 3 + 4 * 2
    assert _meter.total_metered_evals(hvp_only) == 2 + 3 + 4 * 2

    # Full Hessian converts using dim * 2 when hessian_grad_equiv is absent.
    with_hess = {"log_density": 1, "log_density_gradient": 2, "log_density_hvp": 3, "log_density_hessian": 2}
    assert _meter.grad_equiv_evals(with_hess, dim=5) == 2 + 3 * 2 + 2 * 5 * 2
    assert _meter.total_metered_evals(with_hess, dim=5) == 1 + 2 + 3 * 2 + 2 * 5 * 2
    with pytest.raises(ValueError, match="dim is required"):
        _meter.grad_equiv_evals(with_hess)

    # Recorded hessian_grad_equiv handles multi-model ledgers without requiring dim.
    with_hess_ledger = {**with_hess, "hessian_grad_equiv": 14}
    assert _meter.grad_equiv_evals(with_hess_ledger) == 2 + 3 * 2 + 14
    assert _meter.total_metered_evals(with_hess_ledger) == 1 + 2 + 3 * 2 + 14

    # Explicit ledger totals take precedence when already recorded by libapin_meter.so.
    explicit = {**with_hess, "grad_equiv_evals": 99, "total_evals": 100}
    assert _meter.grad_equiv_evals(explicit) == 99
    assert _meter.total_metered_evals(explicit) == 100


@pytest.mark.skipif(not _meter.meter_available(), reason="libapin_meter.so not built")
def test_meter_library_hvp_and_hessian_metering_and_budget(tmp_path) -> None:
    import shutil
    import subprocess

    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("C compiler not available")

    mock_c = tmp_path / "mock_bs.c"
    mock_so = tmp_path / "libmock_bs.so"
    mock_c.write_text(
        r"""
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
int bs_major_version = 2, bs_minor_version = 9, bs_patch_version = 0;
void* bs_model_construct(const char* d, unsigned int s, char** e) { (void)d; (void)s; (void)e; return calloc(1, 8); }
void bs_model_destruct(void* m) { free(m); }
void bs_free_error_msg(char* e) { free(e); }
const char* bs_name(const void* m) { (void)m; return "mock_quad"; }
const char* bs_model_info(const void* m) { (void)m; return "STAN_THREADS=true"; }
int bs_param_unc_num(const void* m) { (void)m; return 3; }
int bs_param_num(const void* m, bool tp, bool gq) { (void)m; (void)tp; (void)gq; return 3; }
const char* bs_param_names(const void* m, bool tp, bool gq) { (void)m; (void)tp; (void)gq; return "x.1,x.2,x.3"; }
const char* bs_param_unc_names(const void* m) { (void)m; return "x.1,x.2,x.3"; }
int bs_log_density(const void* m, bool p, bool j, const double* t, double* lp, char** e) {
    (void)m; (void)p; (void)j; (void)e;
    *lp = -0.5 * (t[0]*t[0] + 2.0*t[1]*t[1] + 3.0*t[2]*t[2]);
    return 0;
}
int bs_log_density_gradient(const void* m, bool p, bool j, const double* t, double* lp, double* g, char** e) {
    (void)m; (void)p; (void)j; (void)e;
    *lp = -0.5 * (t[0]*t[0] + 2.0*t[1]*t[1] + 3.0*t[2]*t[2]);
    g[0] = -t[0]; g[1] = -2.0*t[1]; g[2] = -3.0*t[2];
    return 0;
}
int bs_log_density_hessian(const void* m, bool p, bool j, const double* t, double* lp, double* g, double* h, char** e) {
    (void)m; (void)p; (void)j; (void)e;
    *lp = -0.5 * (t[0]*t[0] + 2.0*t[1]*t[1] + 3.0*t[2]*t[2]);
    g[0] = -t[0]; g[1] = -2.0*t[1]; g[2] = -3.0*t[2];
    memset(h, 0, 9 * sizeof(double));
    h[0] = -1.0; h[4] = -2.0; h[8] = -3.0;
    return 0;
}
int bs_log_density_hessian_vector_product(const void* m, bool p, bool j, const double* t, const double* v, double* lp, double* hvp, char** e) {
    (void)m; (void)p; (void)j; (void)e;
    *lp = -0.5 * (t[0]*t[0] + 2.0*t[1]*t[1] + 3.0*t[2]*t[2]);
    hvp[0] = -v[0]; hvp[1] = -2.0*v[1]; hvp[2] = -3.0*v[2];
    return 0;
}
int bs_param_constrain(const void* m, bool tp, bool gq, const double* u, double* c, void* r, char** e) {
    (void)m; (void)tp; (void)gq; (void)r; (void)e; memcpy(c, u, 3 * sizeof(double)); return 0;
}
int bs_param_unconstrain(const void* m, const double* c, double* u, char** e) {
    (void)m; (void)e; memcpy(u, c, 3 * sizeof(double)); return 0;
}
int bs_param_unconstrain_json(const void* m, const char* js, double* u, char** e) {
    (void)m; (void)js; (void)e; u[0] = u[1] = u[2] = 0.0; return 0;
}
void* bs_rng_construct(unsigned int s, char** e) { (void)s; (void)e; return calloc(1, 8); }
void bs_rng_destruct(void* r) { free(r); }
""",
        encoding="utf-8",
    )
    subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", str(mock_so), str(mock_c)], check=True)

    m = _meter.ApinMeter()
    m.configure(mock_so, max_evals=10)
    m.reset_counts()
    lib = m.lib
    lib.bs_model_construct.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_char_p)]
    lib.bs_model_construct.restype = ctypes.c_void_p
    lib.bs_model_destruct.argtypes = [ctypes.c_void_p]
    lib.bs_free_error_msg.argtypes = [ctypes.c_void_p]
    lib.bs_log_density_hessian_vector_product.argtypes = [
        ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bs_log_density_hessian_vector_product.restype = ctypes.c_int
    lib.bs_log_density_hessian_vector_product_R.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bs_log_density_hessian_R.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]

    err = ctypes.c_char_p()
    model = lib.bs_model_construct(None, 7, ctypes.byref(err))
    assert model and not err.value
    try:
        theta = (ctypes.c_double * 3)(1.0, 2.0, -1.0)
        vec = (ctypes.c_double * 3)(2.0, -1.0, 3.0)
        lp = ctypes.c_double()
        grad = (ctypes.c_double * 3)()
        hess = (ctypes.c_double * 9)()
        hvp = (ctypes.c_double * 3)()
        eptr = ctypes.c_void_p()
        eptr2 = ctypes.c_void_p()
        rc_out = ctypes.c_int(-1)
        m_ptr = ctypes.c_void_p(model)
        p_flag = ctypes.c_int(1)
        j_flag = ctypes.c_int(1)

        # Call 1: Hessian_R on dim=3 -> cost = 2 * 3 = 6 evals.
        lib.bs_log_density_hessian_R(
            ctypes.byref(m_ptr), ctypes.byref(p_flag), ctypes.byref(j_flag),
            theta, ctypes.byref(lp), grad, hess,
            ctypes.byref(rc_out), ctypes.byref(eptr), ctypes.byref(eptr2),
        )
        assert rc_out.value == 0 and not eptr.value and not eptr2.value
        assert lp.value == pytest.approx(-6.0)
        np.testing.assert_allclose(list(grad), [-1.0, -4.0, 3.0])
        np.testing.assert_allclose(list(hess), [-1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, -3.0])

        # Call 2: HVP -> cost = 2 (total = 8).
        rc = lib.bs_log_density_hessian_vector_product(
            model, True, True, theta, vec, ctypes.byref(lp), hvp, ctypes.byref(eptr),
        )
        assert rc == 0 and not eptr.value
        np.testing.assert_allclose(list(hvp), [-2.0, 2.0, -9.0])

        # Call 3: HVP_R -> cost = 2 (total = 10 == budget).
        lib.bs_log_density_hessian_vector_product_R(
            ctypes.byref(m_ptr), ctypes.byref(p_flag), ctypes.byref(j_flag),
            theta, vec, ctypes.byref(lp), hvp,
            ctypes.byref(rc_out), ctypes.byref(eptr), ctypes.byref(eptr2),
        )
        assert rc_out.value == 0 and not eptr.value and not eptr2.value
        np.testing.assert_allclose(list(hvp), [-2.0, 2.0, -9.0])

        # Call 4: HVP_R exceeds budget=10 -> rejected cleanly.
        lib.bs_log_density_hessian_vector_product_R(
            ctypes.byref(m_ptr), ctypes.byref(p_flag), ctypes.byref(j_flag),
            theta, vec, ctypes.byref(lp), hvp,
            ctypes.byref(rc_out), ctypes.byref(eptr), ctypes.byref(eptr2),
        )
        assert rc_out.value == 1 and eptr.value and eptr2.value == eptr.value
        lib.bs_free_error_msg(eptr)

        raw = m.counts()
        assert raw["log_density_hessian"] == 1
        assert raw["log_density_hvp"] == 2
        assert raw["budget_rejects"] == 1

        led = m.ledger()
        assert led["hessian_grad_equiv"] == 6
        assert led["grad_equiv_evals"] == 10
        assert led["total_evals"] == 10
        assert _meter.grad_equiv_evals(led) == 10
        assert _meter.total_metered_evals(led) == 10
        assert _meter.grad_equiv_evals(raw, dim=3) == 10
    finally:
        lib.bs_model_destruct(model)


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


def _make_fake_posterior(arrays: dict[str, np.ndarray]):
    class _FakeDataArray:
        def __init__(self, values: np.ndarray) -> None:
            self.values = values
            self.ndim = values.ndim
            self.shape = values.shape

    class _FakePosterior:
        def __init__(self, mapping: dict[str, np.ndarray]) -> None:
            self._map = {k: _FakeDataArray(v) for k, v in mapping.items()}
            self.data_vars = tuple(mapping.keys())

        def __contains__(self, key: str) -> bool:
            return key in self._map

        def __iter__(self):
            return iter(self.data_vars)

        def __getitem__(self, key: str) -> _FakeDataArray:
            return self._map[key]

    return _FakePosterior(arrays)


def test_peer_draws_nd_parameter_names_and_exact_element_alignment() -> None:
    """Verify 0D scalar, 1D (incl. length-1), non-square 2D, and 3D parameter names & values."""
    from types import SimpleNamespace

    c, n = 2, 3
    chain_draw_base = (np.arange(c)[:, None] * 10000 + np.arange(n)[None, :] * 1000).astype(np.float64)

    scalar = chain_draw_base + 5.0  # shape (2, 3)
    vec1 = (chain_draw_base + 7.0)[..., None]  # shape (2, 3, 1) -> must emit "v1.1", not "v1"
    vec3 = np.stack([chain_draw_base + 20.0 + (i + 1) for i in range(3)], axis=-1)  # (2, 3, 3)

    # Non-square 2x3 matrix stored in Fortran order to verify C-order flattening matches ndindex.
    mat23 = np.empty((c, n, 2, 3), dtype=np.float64)
    for i in range(2):
        for j in range(3):
            mat23[:, :, i, j] = chain_draw_base + 100.0 + 10.0 * (i + 1) + (j + 1)
    mat23_f = np.asfortranarray(mat23)

    # Non-square 2x3x4 3D array.
    arr234 = np.empty((c, n, 2, 3, 4), dtype=np.float64)
    for i in range(2):
        for j in range(3):
            for k in range(4):
                arr234[:, :, i, j, k] = chain_draw_base + 1000.0 + 100.0 * (i + 1) + 10.0 * (j + 1) + (k + 1)

    post = _make_fake_posterior(
        {
            "sigma": scalar,
            "v1": vec1,
            "v3": vec3,
            "beta": mat23_f,
            "arr": arr234,
        }
    )
    stats = {"diverging": SimpleNamespace(values=np.array([[0, 1, 0], [0, 0, 1]]))}
    draws, names, div = _meter._peer_draws(SimpleNamespace(posterior=post, sample_stats=stats))

    assert div == 2
    assert draws.shape == (c, n, 1 + 1 + 3 + 6 + 24)
    assert len(names) == draws.shape[2]
    assert names[:11] == (
        "sigma",
        "v1.1",
        "v3.1",
        "v3.2",
        "v3.3",
        "beta.1.1",
        "beta.1.2",
        "beta.1.3",
        "beta.2.1",
        "beta.2.2",
        "beta.2.3",
    )
    assert names[11] == "arr.1.1.1"
    assert names[-1] == "arr.2.3.4"

    col = {name: idx for idx, name in enumerate(names)}
    np.testing.assert_array_equal(draws[:, :, col["sigma"]], scalar)
    np.testing.assert_array_equal(draws[:, :, col["v1.1"]], vec1[:, :, 0])
    for i in range(3):
        np.testing.assert_array_equal(draws[:, :, col[f"v3.{i + 1}"]], vec3[:, :, i])
    for i in range(2):
        for j in range(3):
            np.testing.assert_array_equal(
                draws[:, :, col[f"beta.{i + 1}.{j + 1}"]],
                chain_draw_base + 100.0 + 10.0 * (i + 1) + (j + 1),
            )
    for i in range(2):
        for j in range(3):
            for k in range(4):
                np.testing.assert_array_equal(
                    draws[:, :, col[f"arr.{i + 1}.{j + 1}.{k + 1}"]],
                    chain_draw_base + 1000.0 + 100.0 * (i + 1) + 10.0 * (j + 1) + (k + 1),
                )


def test_peer_draws_matches_posteriordb_trace_draws_for_2d_models() -> None:
    """Synthetic nutpie traces for `pdb_multinomial_hier` and `pdb_mv_regression_lkj` align via `trace_draws`."""
    from types import SimpleNamespace

    from apin_eval.posteriordb_targets import get_posteriordb_target

    c, n = 2, 4
    specs = {
        "pdb_multinomial_hier": {
            "mu_a": (3,),
            "tau_a": (3,),
            "z_a": (20, 3),
            "beta": (3, 3),
            "a": (20, 3),
        },
        "pdb_mv_regression_lkj": {
            "alpha": (3,),
            "beta": (3, 3),
            "tau_u": (3,),
            "L_u": (3, 3),
            "z_u": (25, 3),
            "sigma_y": (3,),
            "L_y": (3, 3),
            "L_cov_u": (3, 3),
            "u": (25, 3),
        },
    }

    for cid, var_shapes in specs.items():
        target = get_posteriordb_target(cid)
        expected_val: dict[str, float] = {}
        arrays: dict[str, np.ndarray] = {}
        code = 1.0
        for var, shape in var_shapes.items():
            arr = np.empty((c, n, *shape), dtype=np.float64)
            for idx in np.ndindex(*shape):
                dotted = f"{var}." + ".".join(str(i + 1) for i in idx)
                expected_val[dotted] = code
                arr[(slice(None), slice(None), *idx)] = code
                code += 1.0
            arrays[var] = arr

        draws, names, div = _meter._peer_draws(SimpleNamespace(posterior=_make_fake_posterior(arrays), sample_stats=None))
        assert div is None
        assert all(p in names for p in target.param_names)

        mapped = target.trace_draws(draws, names, bs=None)
        assert mapped.shape == (c, n, len(target.param_names))
        for j, pname in enumerate(target.param_names):
            np.testing.assert_array_equal(mapped[:, :, j], np.full((c, n), expected_val[pname], dtype=np.float64))


def test_nutpie_and_walnutpie_extract_draws_select_nd_param_names() -> None:
    """`nutpie_adapter._extract_draws_from_trace` and `walnutpie_adapter._extract_walnutpie_draws` support dotted ND names."""
    from types import SimpleNamespace

    from apin_eval.baselines import nutpie_adapter, walnutpie_adapter

    c, n = 2, 3
    scalar = np.arange(c * n, dtype=np.float64).reshape(c, n) + 1.0
    vec1 = (np.arange(c * n, dtype=np.float64).reshape(c, n) + 50.0)[..., None]
    mat23 = np.empty((c, n, 2, 3), dtype=np.float64)
    for i in range(2):
        for j in range(3):
            mat23[:, :, i, j] = 100.0 * (i + 1) + 10.0 * (j + 1) + np.arange(c * n, dtype=np.float64).reshape(c, n)

    trace = SimpleNamespace(posterior=_make_fake_posterior({"sigma": scalar, "v1": vec1, "beta": mat23}))
    requested = ["beta.2.1", "beta.1.3", "v1.1", "sigma"]
    expected = np.column_stack(
        [
            mat23[:, :, 1, 0].reshape(-1),
            mat23[:, :, 0, 2].reshape(-1),
            vec1[:, :, 0].reshape(-1),
            scalar.reshape(-1),
        ]
    )

    np.testing.assert_array_equal(
        nutpie_adapter._extract_draws_from_trace(trace, dim=len(requested), param_names=requested),
        expected,
    )
    np.testing.assert_array_equal(
        walnutpie_adapter._extract_walnutpie_draws(trace, dim=len(requested), param_names=requested),
        expected,
    )
    # Legacy single-element (C, N, 1) variable selected by bare name still resolves cleanly.
    np.testing.assert_array_equal(
        nutpie_adapter._extract_draws_from_trace(trace, dim=1, param_names=["v1"]),
        vec1.reshape(-1, 1),
    )
    with pytest.raises(KeyError, match="beta.9.9"):
        nutpie_adapter._extract_draws_from_trace(trace, dim=1, param_names=["beta.9.9"])
