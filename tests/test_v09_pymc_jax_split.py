"""Comprehensive test suite for the `v09_pymc_jax` 13-Model Cross-PPL Community Eval Split.

Verifies:
1. Split registry registration, complete provenance & license audit (zero unlicensed
   external dataset references), zero family leakage, and exact model-specific data invariants.
2. Native `.num` model files exist for all 13 models.
3. Exact analytical gradients of the pure-SciPy reference oracles (runs offline in CI with
   zero optional PPL dependencies).
4. 32-point constrained-space parity (`require_constrained_parity`) across all locally
   installed native PPL backends (`scipy_ref`, `jax_blackjax`, `numpyro`, `pymc_nutpie`)
   for all 13 models.
5. Explicit `(logprior, loglik, sample_prior)` factorization and `blackjax_smc`
   `"prior_to_posterior"` tempering resolution for all 13 models.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from apin_eval.baselines import _jax_lane, blackjax_smc_adapter
from apin_eval.native_ppl_parity import (
    CONSTRAINED_PARITY_POINTS,
    NATIVE_PPL_TRACK,
    constrained_parity_points,
    require_constrained_parity,
)
from apin_eval.split_registry import SPLITS, assert_zero_leakage, load_split_registry
from apin_eval.v09_pymc_jax import (
    V09_CASE_IDS,
    V09_MODEL_SPECS,
    V09_PYMC_JAX_SPLIT,
    available_v09_backends,
    build_jax_target,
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
# 1. Split registration, provenance metadata & license audit
# ---------------------------------------------------------------------------


def test_v09_split_registration_and_zero_leakage() -> None:
    assert V09_PYMC_JAX_SPLIT in SPLITS
    assert len(V09_MODEL_SPECS) == 13
    assert set(V09_CASE_IDS) == set(EXPECTED_DIMS)

    reg = load_split_registry()
    assert_zero_leakage(reg)
    registered_v09 = reg.targets(V09_PYMC_JAX_SPLIT)
    assert registered_v09 == V09_CASE_IDS

    # Zero family leakage against all other splits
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


def test_v09_zero_unlicensed_pyro_datasets_references() -> None:
    """Guarantee zero references to the unlicensed `pyro-ppl/datasets` repo across all v09 files."""
    files_to_scan = [
        ROOT / "apin_eval" / "split_registry.json",
        ROOT / "apin_eval" / "v09_pymc_jax.py",
        ROOT / "apin_eval" / "v09_pymc_jax_data.py",
        ROOT / "apin_eval" / "_v09_scipy_ref.py",
        ROOT / "apin_eval" / "_v09_jax_numpyro.py",
        ROOT / "apin_eval" / "_v09_pymc.py",
        *(spec.num_file for spec in V09_MODEL_SPECS),
    ]
    for path in files_to_scan:
        assert path.is_file(), f"missing expected file: {path}"
        text = path.read_text(encoding="utf-8")
        assert "pyro-ppl/datasets" not in text, f"unlicensed pyro-ppl/datasets reference found in {path}"


def test_v09_native_num_files_exist_and_declare_models() -> None:
    for spec in V09_MODEL_SPECS:
        p = spec.num_file
        assert p.is_file(), f"missing native .num file for {spec.case_id}: {p}"
        src = p.read_text(encoding="utf-8")
        assert f"model {spec.case_id}" in src, f"{p} missing `model {spec.case_id}` declaration"


def test_v09_exact_data_invariants_offline() -> None:
    # 1. MMM
    d_mmm = get_v09_spec("v09_pymc_mmm").load_data()
    assert d_mmm["T"] == 179 and d_mmm["l_max"] == 8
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

    # 4. Coal Mining Disasters: exact 2 NaN entries at 0-based indices 39 & 83 -> 109 observed
    d_coal = get_v09_spec("v09_coal_mining_disasters").load_data()
    assert d_coal["T"] == 111
    assert d_coal["missing_indices"] == (39, 83)
    assert d_coal["N_obs"] == 109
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

    # Spot-check all 32 points for finiteness + exact analytic vs central-FD on first point
    for p in pts:
        lp, g = ref_fn(p)
        assert math.isfinite(lp) and g.shape == (spec.constrained_dim,) and np.all(np.isfinite(g))

    x0 = pts[0]
    _, g_ana = ref_fn(x0)
    # Check all coordinates (sample up to 48 coords for 501D IRT to keep CI sub-second)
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


# ---------------------------------------------------------------------------
# 4. Prior-to-posterior SMC tempering (`logprior`, `loglik`, `sample_prior`)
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

    # 1) blackjax_smc resolves directly to "prior_to_posterior" from target attributes AND jax_bundle_prior_spec.
    mode, lp_fn, ll_fn, sp_fn = blackjax_smc_adapter._resolve_tempering_spec(unc)
    assert mode == "prior_to_posterior"
    assert lp_fn is not None and ll_fn is not None and sp_fn is not None

    bundle_spec = _jax_lane.jax_bundle_prior_spec(case_id, data)
    assert bundle_spec is not None
    mode2, _, _, _ = blackjax_smc_adapter._resolve_tempering_spec(unc, prior_spec=bundle_spec)
    assert mode2 == "prior_to_posterior"

    # 2) Prior samples have exact unconstrained shape (n, D) and finite logprior/loglik/logp.
    draws = np.asarray(sp_fn(jax.random.PRNGKey(42), 8), dtype=np.float64)
    assert draws.shape == (8, spec.dim)
    assert np.all(np.isfinite(draws))

    u0 = draws[0]
    lp_val = float(lp_fn(u0))
    ll_val = float(ll_fn(u0))
    tot_val = float(unc(u0))
    assert math.isfinite(lp_val) and math.isfinite(ll_val) and math.isfinite(tot_val)
    assert abs((lp_val + ll_val) - tot_val) <= 1e-11 + 1e-12 * abs(tot_val)
