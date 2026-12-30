"""Comprehensive test suite for the `v09_pymc_jax` 13-Model Cross-PPL Community Eval Split.

Verifies:
1. Split registry registration, complete provenance & license audit (zero unlicensed
   external dataset references), zero family leakage, canonical Rugby team ordering,
   mandatory SHA-256 fetch/cache verification, and exact model-specific data invariants.
2. Native `.num` model files exist for all 13 models, compile/bind with `num_bench`, and
   pass 32-point constrained-space parity against `scipy_ref` when `num_bench` is available.
3. Exact analytical gradients of the pure-SciPy reference oracles (runs offline in CI with
   zero optional PPL dependencies).
4. 32-point constrained-space parity (`require_constrained_parity`) across all locally
   installed native PPL backends (`num`, `jax_blackjax`, `numpyro`, `pymc_nutpie`)
   for all 13 models, plus large-argument `HSGPPeriodic` `ive(j, a)` tail parity at `ls = 0.01`
   (`a = 2500`).
5. Explicit unbiased `(logprior, loglik, sample_prior)` factorization (64 particles + prior
   moment/quantile checks) and `blackjax_smc` `"prior_to_posterior"` tempering resolution
   for all 13 models.
"""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np
import pytest

from apin_eval import v09_pymc_jax_data as v09_data
from apin_eval.baselines import _jax_lane, blackjax_smc_adapter
from apin_eval.native_ppl_parity import (
    CONSTRAINED_PARITY_POINTS,
    NATIVE_PPL_TRACK,
    constrained_parity_points,
)
from apin_eval.split_registry import SPLITS, assert_zero_leakage, load_split_registry
from apin_eval.v09_pymc_jax import (
    V09_CASE_IDS,
    V09_MODEL_SPECS,
    V09_PYMC_JAX_SPLIT,
    available_v09_backends,
    build_jax_target,
    constrained_lp_grad_for_backend,
    get_v09_spec,
    reference_constrained_lp_grad,
    verify_v09_constrained_parity,
)

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_LICENSES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "CC-BY-4.0",
        "Public-Domain-US-NVSS",
        "CRAN-Unlimited",
    }
)
ALLOWED_ECOSYSTEMS = frozenset({"pymc", "numpyro", "blackjax_inference_gym"})
EXPECTED_DIMS: dict[str, int] = {
    "v09_pymc_mmm": 15,
    "v09_births_hsgp": 70,
    "v09_six_nations_rugby": 16,
    "v09_coal_mining_disasters": 2,
    "v09_german_credit_sparse_logistic": 51,
    "v09_efron_morris_baseball": 20,
    "v09_ucb_admit_glmm": 17,
    "v09_semi_supervised_hmm": 33,
    "v09_brownian_motion_missing": 32,
    "v09_lorenz_bridge": 92,
    "v09_synthetic_irt": 501,
    "v09_synthetic_lgcp": 102,
    "v09_german_credit_probit": 25,
}


# ---------------------------------------------------------------------------
# 1. Split registration, provenance metadata, SHA-256 & license audit
# ---------------------------------------------------------------------------


def test_v09_split_registration_and_zero_leakage() -> None:
    assert V09_PYMC_JAX_SPLIT in SPLITS
    assert len(V09_MODEL_SPECS) == 13
    assert set(V09_CASE_IDS) == set(EXPECTED_DIMS)

    reg = load_split_registry()
    assert_zero_leakage(reg)
    registered_v09 = reg.targets(V09_PYMC_JAX_SPLIT)
    assert registered_v09 == V09_CASE_IDS

    for other_split in SPLITS:
        if other_split != V09_PYMC_JAX_SPLIT:
            reg.check_no_leakage(registered_v09, reg.targets(other_split))

    for spec in V09_MODEL_SPECS:
        entry = reg.get(spec.case_id)
        assert entry.split == V09_PYMC_JAX_SPLIT
        assert entry.bench == "public"
        assert entry.family_key == spec.family_key
        assert entry.license == spec.code_license
        assert entry.data_license == spec.data_license
        assert entry.upstream_url == spec.upstream_url
        assert entry.source_ecosystem == spec.source_ecosystem
        assert entry.dim == spec.dim == EXPECTED_DIMS[spec.case_id]
        assert entry.track == spec.track == NATIVE_PPL_TRACK
        assert entry.reference_source == spec.reference_source
        assert spec.code_license in ALLOWED_LICENSES
        assert spec.data_license in ALLOWED_LICENSES
        assert spec.source_ecosystem in ALLOWED_ECOSYSTEMS
        assert spec.upstream_url.startswith("https://")
        assert spec.data_source_url.startswith("https://")


def test_v09_zero_unlicensed_dataset_repo_references() -> None:
    """Guarantee zero references to the unlicensed upstream dataset repository across all v09 files."""
    forbidden = "pyro-ppl/" + "datasets"
    files_to_scan = [
        ROOT / "apin_eval" / "split_registry.json",
        ROOT / "apin_eval" / "v09_pymc_jax.py",
        ROOT / "apin_eval" / "v09_pymc_jax_data.py",
        ROOT / "apin_eval" / "_v09_scipy_ref.py",
        ROOT / "apin_eval" / "_v09_jax_numpyro.py",
        ROOT / "apin_eval" / "_v09_pymc.py",
        ROOT / "apin_eval" / "_v09_num_native.py",
        *(spec.num_file for spec in V09_MODEL_SPECS),
    ]
    for path in files_to_scan:
        assert path.is_file(), f"missing expected file: {path}"
        text = path.read_text(encoding="utf-8")
        assert forbidden not in text, f"unlicensed dataset repo reference found in {path}"


def test_v09_native_num_files_exist_and_declare_models() -> None:
    for spec in V09_MODEL_SPECS:
        p = spec.num_file
        assert p.is_file(), f"missing native .num file for {spec.case_id}: {p}"
        src = p.read_text(encoding="utf-8")
        assert f"model {spec.case_id}" in src, f"{p} missing `model {spec.case_id}` declaration"


def test_v09_fetch_enforces_sha256_on_cache_and_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pinned SHA-256 enforcement rejects corrupted cache and bad downloads before writing."""
    assert len(v09_data.UPSTREAM_DATASET_SHA256) == 4
    for name, digest in v09_data.UPSTREAM_DATASET_SHA256.items():
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), name

    good_bytes = b"date,value\n2020-01-01,42\n"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    bad_bytes = b"date,value\n2020-01-01,999\n"

    # 1) Invalid / missing expected_sha256 rejected loudly.
    with pytest.raises(ValueError, match="64-char"):
        v09_data._fetch_cached_bytes("https://example.invalid/x.csv", "x.csv", expected_sha256="", cache_dir=tmp_path)

    # 2) Mismatched downloaded bytes rejected WITHOUT writing cache or leaving temp files.
    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(v09_data, "urlopen", lambda url, timeout=30: _FakeResp(bad_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch for downloaded"):
        v09_data._fetch_cached_bytes(
            "https://example.invalid/x.csv",
            "x.csv",
            expected_sha256=good_sha,
            cache_dir=tmp_path,
        )
    assert not (tmp_path / "x.csv").exists()
    assert list(tmp_path.glob("*")) == []

    # 3) Verified download succeeds and writes cache atomically.
    monkeypatch.setattr(v09_data, "urlopen", lambda url, timeout=30: _FakeResp(good_bytes))
    got = v09_data._fetch_cached_bytes(
        "https://example.invalid/x.csv",
        "x.csv",
        expected_sha256=good_sha,
        cache_dir=tmp_path,
    )
    assert got == good_bytes
    assert (tmp_path / "x.csv").read_bytes() == good_bytes

    # 4) Subsequent read uses cache (without calling urlopen) and rejects tampered cache!
    def _no_network(*_a, **_kw):
        raise AssertionError("should not hit network when valid cache exists")

    monkeypatch.setattr(v09_data, "urlopen", _no_network)
    assert (
        v09_data._fetch_cached_bytes(
            "https://example.invalid/x.csv",
            "x.csv",
            expected_sha256=good_sha,
            cache_dir=tmp_path,
        )
        == good_bytes
    )

    # Tamper cached file -> must raise ValueError on cache read!
    (tmp_path / "x.csv").write_bytes(bad_bytes)
    with pytest.raises(ValueError, match="SHA-256 mismatch for cached"):
        v09_data._fetch_cached_bytes(
            "https://example.invalid/x.csv",
            "x.csv",
            expected_sha256=good_sha,
            cache_dir=tmp_path,
        )


def test_v09_rugby_canonical_team_ordering_offline_and_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Embedded and fetched Six Nations Rugby loaders must share identical canonical team ordering."""
    d_off = v09_data.load_six_nations_rugby_data(fetch=False)
    assert d_off["teams"] == ("England", "France", "Ireland", "Italy", "Scotland", "Wales")
    assert d_off["teams"] == tuple(sorted(d_off["teams"]))

    csv_lines = [",home_team,away_team,home_score,away_score,year"]
    for idx, (hi, ai, hs, as_) in enumerate(
        zip(d_off["home_idx"], d_off["away_idx"], d_off["home_score"], d_off["away_score"])
    ):
        csv_lines.append(f"{idx},{d_off['teams'][hi]},{d_off['teams'][ai]},{hs},{as_},2014")
    raw_csv = ("\n".join(csv_lines) + "\n").encode("utf-8")
    sha_csv = hashlib.sha256(raw_csv).hexdigest()
    (tmp_path / "rugby.csv").write_bytes(raw_csv)

    d_fetch = v09_data.load_six_nations_rugby_data(fetch=True, cache_dir=tmp_path, expected_sha256=sha_csv)
    assert d_fetch["teams"] == d_off["teams"]
    assert np.array_equal(d_fetch["home_idx"], d_off["home_idx"])
    assert np.array_equal(d_fetch["away_idx"], d_off["away_idx"])
    assert np.array_equal(d_fetch["home_score"], d_off["home_score"])
    assert np.array_equal(d_fetch["away_score"], d_off["away_score"])


def test_v09_exact_data_invariants_offline() -> None:
    # 1. MMM (includes X_lag_0, X_lag_1 for .num binding)
    d_mmm = get_v09_spec("v09_pymc_mmm").load_data()
    assert d_mmm["T"] == 179 and d_mmm["l_max"] == 8
    assert d_mmm["X_lag_0"].shape == (179, 8) and d_mmm["X_lag_1"].shape == (179, 8)
    assert d_mmm["C"].shape == (179, 3) and d_mmm["F"].shape == (179, 4)
    assert math.isclose(float(np.sum(d_mmm["prior_sigma"])), 2.0, rel_tol=1e-12)

    # 2. Births HSGP
    d_births = get_v09_spec("v09_births_hsgp").load_data()
    assert d_births["N"] == 7305
    assert d_births["phi_trend"].shape == (7305, 20)
    assert d_births["phi_cos"].shape == (7305, 20)
    assert d_births["phi_sin"].shape == (7305, 19)

    # 3. Rugby
    d_rugby = get_v09_spec("v09_six_nations_rugby").load_data()
    assert d_rugby["N"] == 60 and d_rugby["T"] == 6

    # 4. Coal Mining Disasters: exact 2 NaN entries at 0-based indices 39 & 83 -> 109 observed + const_pois
    d_coal = get_v09_spec("v09_coal_mining_disasters").load_data()
    assert d_coal["T"] == 111
    assert d_coal["missing_indices"] == (39, 83)
    assert d_coal["N_obs"] == 109
    assert math.isfinite(d_coal["const_pois"])
    assert np.isnan(d_coal["raw_counts"][39]) and np.isnan(d_coal["raw_counts"][83])

    # 5 & 13. German Credit
    d_gc = get_v09_spec("v09_german_credit_sparse_logistic").load_data()
    assert d_gc["N"] == 1000 and d_gc["P"] == 25 and d_gc["X"].shape == (1000, 25)
    assert np.allclose(d_gc["X"][:, :24].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(d_gc["X"][:, :24].std(axis=0, ddof=0), 1.0, atol=1e-12)
    assert np.all(d_gc["X"][:, 24] == 1.0)
    assert set(np.unique(d_gc["y"]).tolist()).issubset({0.0, 1.0})

    # 6. Efron-Morris Baseball (MIT pymc-examples mirror)
    spec_bb = get_v09_spec("v09_efron_morris_baseball")
    assert "pymc-examples/main/examples/data/efron-morris-75-data.tsv" in spec_bb.data_source_url
    d_bb = spec_bb.load_data()
    assert d_bb["N"] == 18 and np.all(d_bb["at_bats"] == 45)

    # 7. UC Berkeley Admissions
    d_ucb = get_v09_spec("v09_ucb_admit_glmm").load_data()
    assert d_ucb["N"] == 12
    assert int(np.sum(d_ucb["applications"])) == 4526
    assert int(np.sum(d_ucb["admit"])) == 1755

    # 8. Semi-supervised HMM (clean swap over European Dipper)
    d_hmm = get_v09_spec("v09_semi_supervised_hmm").load_data()
    assert (d_hmm["K"], d_hmm["V"], d_hmm["N_sup"], d_hmm["N_unsup"]) == (3, 10, 100, 500)

    # 9 & 10. Missing middle [10:20]
    d_bm = get_v09_spec("v09_brownian_motion_missing").load_data()
    assert d_bm["T"] == 30 and d_bm["N_obs"] == 20 and np.all(np.isnan(d_bm["observed_locs"][10:20]))
    d_lor = get_v09_spec("v09_lorenz_bridge").load_data()
    assert d_lor["T"] == 30 and d_lor["N_obs"] == 20 and math.isclose(d_lor["step_size"], 0.02)

    # 11. Synthetic IRT
    d_irt = get_v09_spec("v09_synthetic_irt").load_data()
    assert (d_irt["num_students"], d_irt["num_questions"], d_irt["N"]) == (400, 100, 30012)

    # 12. Synthetic LGCP (float64)
    d_lgcp = get_v09_spec("v09_synthetic_lgcp").load_data()
    assert d_lgcp["N"] == 100 and d_lgcp["coords"].dtype == np.float64 and np.all(d_lgcp["counts"] >= 1.0)

    # All 13 models produce complete JSON-serializable `.num` payloads
    for cid in V09_CASE_IDS:
        nd = v09_data.num_data_for_case(cid, get_v09_spec(cid).load_data())
        assert isinstance(nd, dict) and len(nd) >= 2


# ---------------------------------------------------------------------------
# 2. Pure-SciPy exact analytical reference gradient check (runs in minimal CI)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", V09_CASE_IDS)
def test_v09_scipy_reference_analytic_gradients_match_finite_diff(case_id: str) -> None:
    """Verify exact analytical gradients in pure NumPy/SciPy against central finite differences."""
    spec = get_v09_spec(case_id)
    ref_fn = reference_constrained_lp_grad(case_id)
    pts = constrained_parity_points(spec.param_specs, n_points=CONSTRAINED_PARITY_POINTS, seed=7, scale=0.35)
    assert pts.shape == (CONSTRAINED_PARITY_POINTS, spec.constrained_dim)

    for p in pts:
        lp, g = ref_fn(p)
        assert math.isfinite(lp) and g.shape == (spec.constrained_dim,) and np.all(np.isfinite(g))

    x0 = pts[0]
    _, g_ana = ref_fn(x0)
    dim_c = spec.constrained_dim
    indices = list(range(dim_c)) if dim_c <= 110 else [0, 1, 2, 10, 50, 150, 300, 400, 401, 450, 500]
    eps = 1e-6
    for idx in indices:
        e = np.zeros(dim_c, dtype=np.float64)
        e[idx] = eps
        lp_p, _ = ref_fn(x0 + e)
        lp_m, _ = ref_fn(x0 - e)
        g_fd = (lp_p - lp_m) / (2.0 * eps)
        assert abs(g_ana[idx] - g_fd) <= 1e-5 + 1e-5 * abs(g_ana[idx]), (
            f"{case_id} coord {idx}: analytic={g_ana[idx]:.10g} vs fd={g_fd:.10g}"
        )


# ---------------------------------------------------------------------------
# 3. 32-point constrained-space parity across all locally installed PPL backends
# ---------------------------------------------------------------------------


_INSTALLED_BACKENDS = available_v09_backends()


@pytest.mark.skipif("num" not in _INSTALLED_BACKENDS, reason="num_bench binary not installed")
@pytest.mark.parametrize("case_id", V09_CASE_IDS)
def test_v09_32pt_constrained_parity_num(case_id: str) -> None:
    """Compile, bind, and verify 32-point constrained-space parity of native `.num` vs `scipy_ref`."""
    receipts = verify_v09_constrained_parity(case_id, backends=("num",))
    rec = receipts["num"]
    assert rec.passed and rec.n_points == 32
    assert rec.status == "pass_exact"


@pytest.mark.skipif("jax_blackjax" not in _INSTALLED_BACKENDS, reason="jax not installed")
@pytest.mark.parametrize("case_id", V09_CASE_IDS)
def test_v09_32pt_constrained_parity_jax_blackjax(case_id: str) -> None:
    receipts = verify_v09_constrained_parity(case_id, backends=("jax_blackjax",))
    rec = receipts["jax_blackjax"]
    assert rec.passed and rec.n_points == 32
    assert rec.status == "pass_exact"


@pytest.mark.skipif("numpyro" not in _INSTALLED_BACKENDS, reason="numpyro not installed")
@pytest.mark.parametrize("case_id", V09_CASE_IDS)
def test_v09_32pt_constrained_parity_numpyro(case_id: str) -> None:
    receipts = verify_v09_constrained_parity(case_id, backends=("numpyro",))
    rec = receipts["numpyro"]
    assert rec.passed and rec.n_points == 32
    assert rec.status == "pass_exact"


@pytest.mark.skipif("pymc_nutpie" not in _INSTALLED_BACKENDS, reason="pymc/pytensor not installed")
@pytest.mark.parametrize("case_id", V09_CASE_IDS)
def test_v09_32pt_constrained_parity_pymc(case_id: str) -> None:
    receipts = verify_v09_constrained_parity(case_id, backends=("pymc_nutpie",))
    rec = receipts["pymc_nutpie"]
    assert rec.passed and rec.n_points == 32
    assert rec.status == "pass_exact"


@pytest.mark.skipif(
    not ({"numpyro", "pymc_nutpie"}.issubset(_INSTALLED_BACKENDS)),
    reason="both numpyro and pymc required for direct cross-PPL parity",
)
@pytest.mark.parametrize(
    "case_id",
    ("v09_pymc_mmm", "v09_births_hsgp", "v09_coal_mining_disasters", "v09_ucb_admit_glmm", "v09_semi_supervised_hmm"),
)
def test_v09_direct_numpyro_vs_pymc_constrained_parity(case_id: str) -> None:
    """Direct cross-PPL 32-point parity between idiomatic NumPyro and idiomatic PyMC models."""
    receipts = verify_v09_constrained_parity(
        case_id,
        reference_backend="numpyro",
        backends=("pymc_nutpie",),
    )
    assert receipts["pymc_nutpie"].passed


@pytest.mark.skipif("jax_blackjax" not in _INSTALLED_BACKENDS, reason="jax not installed")
def test_v09_births_hsgp_large_argument_ive_tail_parity() -> None:
    """Verify HSGPPeriodic `ive(j, a)` and full model grad stay exact at branch ties `a == 30.0`, `a == 2000.0`, and far tails."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.special as jsp
    from scipy.special import ive as scipy_ive
    from apin_eval._v09_jax_numpyro import _jax_ive_int

    J = np.arange(20, dtype=np.float64)
    # Include exact branch ties 30.0 and 2000.0 where minimum/clip would halve derivatives!
    for a_val in (1e-4, 1.0, 29.9, 30.0, 30.1, 250.0, 2000.0, 2500.0, 1e5, 1e6):
        ref = scipy_ive(J, a_val)
        got = np.asarray(_jax_ive_int(J, a_val, jnp, jsp))
        val_rel = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)))
        assert val_rel <= 1e-11, f"ive({a_val}) value rel_err={val_rel:.3e}"

        if a_val <= 2000.0:
            d_ref = 0.5 * (scipy_ive(np.abs(J - 1.0), a_val) + scipy_ive(J + 1.0, a_val)) - ref
        else:
            # Zero-cancellation analytic derivative of Hankel expansion (avoids 6-digit cancellation in ive(j-1)+ive(j+1)-2*ive(j))
            mu = 4.0 * J * J
            inv_8a = 1.0 / (8.0 * a_val)
            term = np.ones_like(J)
            d_acc = -0.5 * term / a_val
            for m in range(1, 9):
                odd = float(2 * m - 1)
                term = -term * (mu - odd * odd) * (inv_8a / float(m))
                d_acc = d_acc - (float(m) + 0.5) * term / a_val
            d_ref = d_acc / math.sqrt(2.0 * math.pi * a_val)
        d_got = np.asarray(jax.jacfwd(lambda x: _jax_ive_int(J, x, jnp, jsp))(a_val))
        grad_rel = float(np.max(np.abs(d_got - d_ref) / np.maximum(np.abs(d_ref), 1e-300)))
        assert grad_rel <= 1e-10, f"ive({a_val}) grad rel_err={grad_rel:.3e}"

    # Full 70D v09_births_hsgp model check at exact branch ties a = 30.0, a = 2000.0, and large a = 2500.0 & 1e6
    spec = get_v09_spec("v09_births_hsgp")
    data = spec.load_data()
    base_th = constrained_parity_points(spec.param_specs, n_points=CONSTRAINED_PARITY_POINTS, seed=11, scale=0.25)[0]
    ref_fn = reference_constrained_lp_grad("v09_births_hsgp", data)
    backends_to_check = [b for b in ("jax_blackjax", "numpyro", "num") if b in _INSTALLED_BACKENDS]
    backend_fns = {b: constrained_lp_grad_for_backend("v09_births_hsgp", b, data) for b in backends_to_check}

    for ls_val in (math.sqrt(1.0 / 120.0), math.sqrt(1.0 / 8000.0), 0.01, 5e-4):
        th = base_th.copy()
        th[23] = ls_val  # a = 1 / (4 * ls^2) -> 30.0, 2000.0, 2500.0, 1e6
        lp_ref, g_ref = ref_fn(th)
        for backend, fn in backend_fns.items():
            lp_b, g_b = fn(th)
            assert abs(lp_b - lp_ref) <= 1e-10 + 1e-9 * abs(lp_ref), f"{backend} ls={ls_val}: lp {lp_b} vs {lp_ref}"
            g_err = np.abs(g_b - g_ref)
            assert bool(np.all(g_err <= 1e-9 + 1e-9 * np.abs(g_ref))), (
                f"{backend} ls={ls_val}: max_grad_err={np.max(g_err):.3e} "
                f"(ls_yr grad got={g_b[23]:.10g} ref={g_ref[23]:.10g})"
            )


@pytest.mark.skipif("num" not in _INSTALLED_BACKENDS, reason="num_bench binary not installed")
def test_v09_num_backend_dispatch_and_reference_ppl_provenance() -> None:
    """Verify `constrained_lp_grad_for_backend(..., 'num')` and custom `reference_backend` receipts."""
    spec = get_v09_spec("v09_coal_mining_disasters")
    data = spec.load_data()
    th = constrained_parity_points(spec.param_specs, n_points=CONSTRAINED_PARITY_POINTS, seed=3, scale=0.3)[0]
    lp_ref, g_ref = constrained_lp_grad_for_backend("v09_coal_mining_disasters", "scipy_ref", data)(th)
    lp_num, g_num = constrained_lp_grad_for_backend("v09_coal_mining_disasters", "num", data)(th)
    assert abs(lp_num - lp_ref) <= 1e-10 + 1e-9 * abs(lp_ref)
    assert np.allclose(g_num, g_ref, rtol=1e-9, atol=1e-10)

    if "numpyro" in _INSTALLED_BACKENDS:
        rec = verify_v09_constrained_parity(
            "v09_coal_mining_disasters",
            reference_backend="numpyro",
            backends=("num",),
            data=data,
        )["num"]
        assert rec.passed and rec.reference_ppl == "numpyro" and rec.candidate_ppl == "num"


# ---------------------------------------------------------------------------
# 4. Unbiased prior-to-posterior SMC tempering (`logprior`, `loglik`, `sample_prior`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif("jax_blackjax" not in _INSTALLED_BACKENDS, reason="jax not installed")
@pytest.mark.parametrize("case_id", V09_CASE_IDS)
def test_v09_prior_to_posterior_smc_tempering_contract(case_id: str) -> None:
    import jax

    jax.config.update("jax_enable_x64", True)
    spec = get_v09_spec(case_id)
    data = spec.load_data()
    target = build_jax_target(case_id, data)
    unc = target.unconstrained_target()
    ref_fn = reference_constrained_lp_grad(case_id, data)

    # 1) blackjax_smc resolves directly to "prior_to_posterior" from target attributes AND jax_bundle_prior_spec.
    mode, lp_fn, ll_fn, sp_fn = blackjax_smc_adapter._resolve_tempering_spec(unc)
    assert mode == "prior_to_posterior"
    assert lp_fn is not None and ll_fn is not None and sp_fn is not None

    bundle_spec = _jax_lane.jax_bundle_prior_spec(case_id, data)
    assert bundle_spec is not None
    mode2, _, _, _ = blackjax_smc_adapter._resolve_tempering_spec(unc, prior_spec=bundle_spec)
    assert mode2 == "prior_to_posterior"

    # 2) Verify ALL 64 sampled particles have finite u, finite logprior/loglik/logp, exact sum,
    # and match scipy_ref + log_det_J in constrained space whenever constrained coords stay interior.
    n_particles = 64
    draws = np.asarray(sp_fn(jax.random.PRNGKey(42), n_particles), dtype=np.float64)
    assert draws.shape == (n_particles, spec.dim)
    assert np.all(np.isfinite(draws))

    v_lp = np.asarray(jax.vmap(lp_fn)(draws), dtype=np.float64)
    v_ll = np.asarray(jax.vmap(ll_fn)(draws), dtype=np.float64)
    v_tot = np.asarray(jax.vmap(unc)(draws), dtype=np.float64)
    assert np.all(np.isfinite(v_lp)), f"{case_id}: non-finite logprior on prior particles"
    assert np.all(np.isfinite(v_ll)), f"{case_id}: non-finite loglik on prior particles"
    assert np.all(np.isfinite(v_tot)), f"{case_id}: non-finite logp on prior particles"
    assert np.all(np.abs((v_lp + v_ll) - v_tot) <= 1e-10 + 1e-11 * np.abs(v_tot))

    # Cross-check against scipy_ref + log_abs_det_J on strictly interior constrained particles
    n_checked_ref = 0
    for i in range(n_particles):
        th_i, ldj_i = unc.constrain_fn(draws[i])
        th_np = np.asarray(th_i, dtype=np.float64)
        ldj_f = float(ldj_i)
        if not (np.all(np.isfinite(th_np)) and math.isfinite(ldj_f)):
            continue
        # Skip particles where float64 constrained value hits exact boundary (0/1) for extreme alpha=0.1 draws
        if case_id in ("v09_semi_supervised_hmm", "v09_efron_morris_baseball") and (
            np.any(th_np <= 1e-300) or (case_id == "v09_efron_morris_baseball" and np.any(th_np[2:] >= 1.0 - 1e-15))
        ):
            continue
        lp_ref_c, _ = ref_fn(th_np)
        if math.isfinite(lp_ref_c):
            expected_tot = lp_ref_c + ldj_f
            assert abs(v_tot[i] - expected_tot) <= 1e-9 + 1e-9 * abs(expected_tot)
            n_checked_ref += 1
    assert n_checked_ref >= 16, f"{case_id}: expected >=16 interior particles cross-checked vs scipy_ref, got {n_checked_ref}"


@pytest.mark.skipif("jax_blackjax" not in _INSTALLED_BACKENDS, reason="jax not installed")
def test_v09_unbiased_smc_prior_moments_and_quantiles() -> None:
    """Confirm zero clipping / zero artificial truncation on small-alpha Dirichlet, Uniform, and Pareto priors."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    # 1) HMM Dirichlet(alpha=0.1) emissions: unbiased mean 1/10 AND unclipped extreme log-probs (< -30)
    hmm_unc = build_jax_target("v09_semi_supervised_hmm").unconstrained_target()
    u_hmm = np.asarray(hmm_unc.sample_prior(jax.random.PRNGKey(101), 4096), dtype=np.float64)
    assert np.all(np.isfinite(u_hmm))
    # Emission block starts at index 6 (3 rows x 9 unconstrained logits)
    u_emit = u_hmm[:, 6:].reshape(4096, 3, 9)
    logits = np.concatenate([u_emit, np.zeros((4096, 3, 1))], axis=-1)
    log_p = logits - np.max(logits, axis=-1, keepdims=True)
    log_p = log_p - np.log(np.sum(np.exp(log_p), axis=-1, keepdims=True))
    p = np.exp(log_p)
    # Must NOT be artificially clipped at log(1e-12) ~= -27.63!
    assert float(np.min(log_p)) < -40.0, f"expected unclipped Dirichlet(0.1) tails (< -40), got {np.min(log_p)}"
    assert np.allclose(p.mean(axis=(0, 1)), 0.1, atol=0.015)

    # 2) Baseball Uniform(0, 1) m and Pareto(scale=1.0, alpha=1.5) kappa: exact quantiles & untruncated tails
    bb_unc = build_jax_target("v09_efron_morris_baseball").unconstrained_target()
    u_bb = np.asarray(bb_unc.sample_prior(jax.random.PRNGKey(202), 8192), dtype=np.float64)
    assert np.all(np.isfinite(u_bb))
    m_draws = np.asarray(jax.nn.sigmoid(jnp.asarray(u_bb[:, 0])), dtype=np.float64)
    k_draws = 1.0 + np.exp(u_bb[:, 1])
    assert abs(float(np.mean(m_draws)) - 0.5) < 0.015
    assert abs(float(np.std(m_draws)) - (1.0 / math.sqrt(12.0))) < 0.015
    # Exact Pareto(1.0, 1.5) median = 2^(1/1.5), 90th pct = 10^(1/1.5), and heavy right tail > 30
    assert abs(float(np.median(k_draws)) - (2.0 ** (1.0 / 1.5))) < 0.06
    assert abs(float(np.quantile(k_draws, 0.90)) - (10.0 ** (1.0 / 1.5))) < 0.25
    assert float(np.max(k_draws)) > 30.0
