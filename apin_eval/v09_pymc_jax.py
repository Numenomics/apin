"""`v09_pymc_jax` 13-Model Cross-PPL Community Evaluation Split.

Defines the 13 license-audited community models drawn from PyMC / PyMC-Marketing, NumPyro,
and BlackJAX / TFP `inference_gym`, complete with:
- Full SPDX/public-domain code & dataset provenance metadata (zero unlicensed dataset repos).
- `ConstrainedParamSpec` schemas for Track 1 32-point constrained-space parity verification.
- Exact analytical NumPy/SciPy reference oracles (zero optional dependencies for CI).
- Native idiomatic JAX/BlackJAX (`(logprior, loglik, sample_prior)` for `"prior_to_posterior"`
  SMC tempering), NumPyro, PyMC (>= 6.5.0), and `.num` model specifications.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from ._v09_jax_numpyro import (
    JAX_TARGET_BUILDERS,
    V09JaxTarget,
    V09UnconstrainedJaxTarget,
    build_numpyro_model_and_unpacker,
    make_numpyro_constrained_lp_grad,
)
from ._v09_num_native import find_num_bench, make_num_constrained_lp_grad, verify_num_constrained_parity
from ._v09_pymc import build_pymc_model as _build_pymc_model_impl
from ._v09_pymc import make_pymc_constrained_lp_grad
from ._v09_scipy_ref import SCIPY_REF_BUILDERS
from .baselines._jax_lane import PriorLikelihoodSpec, is_available
from .native_ppl_parity import (
    CONSTRAINED_ABS_TOL,
    CONSTRAINED_PARITY_POINTS,
    CONSTRAINED_REL_TOL,
    NATIVE_PPL_TRACK,
    ConstrainedLpGrad,
    ConstrainedParamSpec,
    ConstrainedParityReceipt,
    constrained_parity_points,
    require_constrained_parity,
)
from .v09_pymc_jax_data import (
    BASEBALL_TSV_URL,
    BIRTHS_USA_URL,
    MMM_EXAMPLE_URL,
    RUGBY_CSV_URL,
    UCI_GERMAN_CREDIT_URL,
    load_births_hsgp_data,
    load_brownian_motion_missing_data,
    load_coal_mining_disasters_data,
    load_efron_morris_baseball_data,
    load_german_credit_data,
    load_lorenz_bridge_data,
    load_mmm_data,
    load_semi_supervised_hmm_data,
    load_six_nations_rugby_data,
    load_synthetic_irt_data,
    load_synthetic_lgcp_data,
    load_ucb_admit_data,
)

ROOT = Path(__file__).resolve().parent.parent
V09_PYMC_JAX_SPLIT = "v09_pymc_jax"
DEFAULT_V09_REF_DIR = Path(
    os.environ.get("APIN_V09_REF_DIR", str(Path.home() / ".cache" / "apin" / "v09_references"))
)
REPO_V09_REF_DIR = ROOT / "models" / "reference" / "v09"
SourceEcosystem = Literal["pymc", "numpyro", "blackjax_inference_gym"]
V09Backend = Literal["scipy_ref", "num", "jax_blackjax", "numpyro", "pymc_nutpie"]


@dataclass(frozen=True)
class V09ModelSpec:
    """Canonical specification, provenance, and schema for one `v09_pymc_jax` community model."""

    case_id: str
    display_name: str
    family_key: str
    source_ecosystem: SourceEcosystem
    code_license: str
    data_license: str
    upstream_url: str
    data_source_url: str
    dim: int
    param_specs: tuple[ConstrainedParamSpec, ...]
    reference_source: str
    has_tfp_ground_truth: bool
    num_path: str
    load_data: Callable[..., dict[str, Any]]
    track: str = NATIVE_PPL_TRACK
    track2_compatible: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        unc_dim = sum(s.unconstrained_size for s in self.param_specs)
        if unc_dim != self.dim:
            raise ValueError(
                f"{self.case_id}: declared dim={self.dim} != sum(param_specs.unconstrained_size)={unc_dim}"
            )

    @property
    def constrained_dim(self) -> int:
        return sum(s.constrained_size for s in self.param_specs)

    @property
    def unconstrained_dim(self) -> int:
        return self.dim

    @property
    def param_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for s in self.param_specs:
            k = s.constrained_size
            if k == 1:
                names.append(s.name)
            else:
                names.extend(f"{s.name}[{i}]" for i in range(k))
        return tuple(names)

    @property
    def num_file(self) -> Path:
        return ROOT / self.num_path


V09_MODEL_SPECS: tuple[V09ModelSpec, ...] = (
    V09ModelSpec(
        case_id="v09_pymc_mmm",
        display_name="PyMC-Marketing MMM (mmm_quickstart)",
        family_key="v09_pymc_marketing_mmm",
        source_ecosystem="pymc",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/pymc-labs/pymc-marketing/blob/main/docs/source/notebooks/mmm/mmm_quickstart.ipynb",
        data_source_url=MMM_EXAMPLE_URL,
        dim=15,
        param_specs=(
            ConstrainedParamSpec("intercept", "real", 1),
            ConstrainedParamSpec("adstock_alpha", "interval", 2, lower=0.0, upper=1.0),
            ConstrainedParamSpec("saturation_lam", "positive", 2),
            ConstrainedParamSpec("saturation_beta", "positive", 2),
            ConstrainedParamSpec("gamma_control", "real", 3),
            ConstrainedParamSpec("gamma_fourier", "real", 4),
            ConstrainedParamSpec("sigma", "positive", 1),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_pymc_mmm.num",
        load_data=load_mmm_data,
        notes="Frozen mmm_quickstart prior set; l_max=8, normalize=False, ConvMode.After; T=179.",
    ),
    V09ModelSpec(
        case_id="v09_births_hsgp",
        display_name="USA Daily Births HSGP (GP-Births Model 3)",
        family_key="v09_nvss_births_hsgp",
        source_ecosystem="pymc",
        code_license="MIT",
        data_license="Public-Domain-US-NVSS",
        upstream_url="https://github.com/pymc-devs/pymc-examples/blob/main/examples/gaussian_processes/GP-Births.myst.md",
        data_source_url=BIRTHS_USA_URL,
        dim=70,
        param_specs=(
            ConstrainedParamSpec("amplitude_trend", "positive", 1),
            ConstrainedParamSpec("ls_trend", "positive", 1),
            ConstrainedParamSpec("beta_trend", "real", 20),
            ConstrainedParamSpec("amplitude_year_periodic", "positive", 1),
            ConstrainedParamSpec("ls_year_periodic", "positive", 1),
            ConstrainedParamSpec("beta_year_cos", "real", 20),
            ConstrainedParamSpec("beta_year_sin", "real", 19),
            ConstrainedParamSpec("b_dow_no_monday", "real", 6),
            ConstrainedParamSpec("sigma", "positive", 1),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_births_hsgp.num",
        load_data=load_births_hsgp_data,
        notes="NVSS fetch-only with SHA-256 + offline deterministic fallback (N=7,305); matches PyMC >= 6.5.0 HSGPPeriodic.",
    ),
    V09ModelSpec(
        case_id="v09_six_nations_rugby",
        display_name="Six Nations Rugby Hierarchical Poisson",
        family_key="v09_six_nations_rugby_poisson",
        source_ecosystem="pymc",
        code_license="MIT",
        data_license="MIT",
        upstream_url="https://github.com/pymc-devs/pymc-examples/blob/main/examples/case_studies/rugby_analytics.ipynb",
        data_source_url=RUGBY_CSV_URL,
        dim=16,
        param_specs=(
            ConstrainedParamSpec("home", "real", 1),
            ConstrainedParamSpec("sd_att", "positive", 1),
            ConstrainedParamSpec("sd_def", "positive", 1),
            ConstrainedParamSpec("intercept", "real", 1),
            ConstrainedParamSpec("atts_star", "real", 6),
            ConstrainedParamSpec("defs_star", "real", 6),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_six_nations_rugby.num",
        load_data=load_six_nations_rugby_data,
        notes="6 teams, 60 matches; centered hierarchical attack/defense with soft sum-to-zero centering.",
    ),
    V09ModelSpec(
        case_id="v09_coal_mining_disasters",
        display_name="Coal Mining Disasters Changepoint (Marginalized)",
        family_key="v09_coal_mining_changepoint",
        source_ecosystem="pymc",
        code_license="MIT",
        data_license="CRAN-Unlimited",
        upstream_url="https://github.com/pymc-devs/pymc-examples/blob/main/examples/howto/marginalizing-models.ipynb",
        data_source_url="https://cran.r-project.org/package=boot",
        dim=2,
        param_specs=(
            ConstrainedParamSpec("early_rate", "positive", 1),
            ConstrainedParamSpec("late_rate", "positive", 1),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_coal_mining_disasters.num",
        load_data=load_coal_mining_disasters_data,
        notes="Exact 111-year Jarrett (1979) table with 2 NaN entries at 0-based indices 39 and 83 (109 observed).",
    ),
    V09ModelSpec(
        case_id="v09_german_credit_sparse_logistic",
        display_name="German Credit Sparse Logistic (Stacked Funnel)",
        family_key="v09_german_credit_sparse_logistic",
        source_ecosystem="blackjax_inference_gym",
        code_license="Apache-2.0",
        data_license="CC-BY-4.0",
        upstream_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/targets/sparse_logistic_regression.py",
        data_source_url=UCI_GERMAN_CREDIT_URL,
        dim=51,
        param_specs=(
            ConstrainedParamSpec("global_scale", "positive", 1),
            ConstrainedParamSpec("local_scales", "positive", 25),
            ConstrainedParamSpec("unscaled_weights", "real", 25),
        ),
        reference_source="tfp_inference_gym_ground_truth",
        has_tfp_ground_truth=True,
        num_path="models/num/v09_german_credit_sparse_logistic.num",
        load_data=load_german_credit_data,
        notes="TFP inference_gym GermanCreditNumericSparseLogisticRegression; ddof=0 standardization + bias; labels=1-tfds_label.",
    ),
    V09ModelSpec(
        case_id="v09_efron_morris_baseball",
        display_name="Efron-Morris Baseball (Partially Pooled Beta-Binomial)",
        family_key="v09_efron_morris_baseball",
        source_ecosystem="numpyro",
        code_license="Apache-2.0",
        data_license="MIT",
        upstream_url="https://github.com/pyro-ppl/numpyro/blob/master/examples/baseball.py",
        data_source_url=BASEBALL_TSV_URL,
        dim=20,
        param_specs=(
            ConstrainedParamSpec("m", "interval", 1, lower=0.0, upper=1.0),
            ConstrainedParamSpec("kappa", "lower", 1, lower=1.0),
            ConstrainedParamSpec("phi", "interval", 18, lower=0.0, upper=1.0),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_efron_morris_baseball.num",
        load_data=load_efron_morris_baseball_data,
        notes="18-player Efron & Morris (1975) table sourced via MIT pymc-examples mirror.",
    ),
    V09ModelSpec(
        case_id="v09_ucb_admit_glmm",
        display_name="UC Berkeley Admissions GLMM (LKJCholesky)",
        family_key="v09_ucb_admit_glmm",
        source_ecosystem="numpyro",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/pyro-ppl/numpyro/blob/master/examples/ucbadmit.py",
        data_source_url="https://github.com/pyro-ppl/numpyro/blob/master/examples/ucbadmit.py",
        dim=17,
        param_specs=(
            ConstrainedParamSpec("v_mu", "real", 2),
            ConstrainedParamSpec("sigma", "positive", 2),
            ConstrainedParamSpec("rho", "interval", 1, lower=-1.0, upper=1.0),
            ConstrainedParamSpec("z", "real", 12),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_ucb_admit_glmm.num",
        load_data=load_ucb_admit_data,
        notes="12-cell Bickel et al. (1975) table embedded from Apache-2.0 NumPyro ucbadmit.py; 2x2 LKJCholesky(eta=2).",
    ),
    V09ModelSpec(
        case_id="v09_semi_supervised_hmm",
        display_name="NumPyro Semi-Supervised HMM (Forward Algorithm)",
        family_key="v09_numpyro_semi_supervised_hmm",
        source_ecosystem="numpyro",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/pyro-ppl/numpyro/blob/master/examples/hmm.py",
        data_source_url="https://github.com/pyro-ppl/numpyro/blob/master/examples/hmm.py",
        dim=33,
        param_specs=(
            ConstrainedParamSpec("transition_prob_0", "simplex", 3),
            ConstrainedParamSpec("transition_prob_1", "simplex", 3),
            ConstrainedParamSpec("transition_prob_2", "simplex", 3),
            ConstrainedParamSpec("emission_prob_0", "simplex", 10),
            ConstrainedParamSpec("emission_prob_1", "simplex", 10),
            ConstrainedParamSpec("emission_prob_2", "simplex", 10),
        ),
        reference_source="long_chain_mcmc",
        has_tfp_ground_truth=False,
        num_path="models/num/v09_semi_supervised_hmm.num",
        load_data=load_semi_supervised_hmm_data,
        notes="1st-party Apache-2.0 synthetic swap over unlicensed European Dipper; K=3, V=10, N_sup=100, N_unsup=500.",
    ),
    V09ModelSpec(
        case_id="v09_brownian_motion_missing",
        display_name="BrownianMotionUnknownScalesMissingMiddle",
        family_key="v09_tfp_brownian_motion_missing",
        source_ecosystem="blackjax_inference_gym",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/targets/brownian_motion.py",
        data_source_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/internal/datasets/brownian_motion_missing_middle_observations.py",
        dim=32,
        param_specs=(
            ConstrainedParamSpec("innovation_noise_scale", "positive", 1),
            ConstrainedParamSpec("observation_noise_scale", "positive", 1),
            ConstrainedParamSpec("locs", "real", 30),
        ),
        reference_source="tfp_inference_gym_ground_truth",
        has_tfp_ground_truth=True,
        num_path="models/num/v09_brownian_motion_missing.num",
        load_data=load_brownian_motion_missing_data,
        notes="TFP inference_gym; T=30 with middle [10:20] missing; constrained parity handles Softplus vs Exp bijectors.",
    ),
    V09ModelSpec(
        case_id="v09_lorenz_bridge",
        display_name="ConvectionLorenzBridgeUnknownScales",
        family_key="v09_tfp_lorenz_bridge",
        source_ecosystem="blackjax_inference_gym",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/targets/lorenz_system.py",
        data_source_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/internal/datasets/convection_lorenz_bridge.py",
        dim=92,
        param_specs=(
            ConstrainedParamSpec("innovation_scale", "positive", 1),
            ConstrainedParamSpec("observation_scale", "positive", 1),
            ConstrainedParamSpec("latents", "real", 90),
        ),
        reference_source="tfp_inference_gym_ground_truth",
        has_tfp_ground_truth=True,
        num_path="models/num/v09_lorenz_bridge.num",
        load_data=load_lorenz_bridge_data,
        notes="TFP inference_gym Euler-Maruyama Lorenz-63 bridge; T=30, h=0.02, middle [10:20] missing.",
    ),
    V09ModelSpec(
        case_id="v09_synthetic_irt",
        display_name="SyntheticItemResponseTheory (1PL Rasch)",
        family_key="v09_tfp_synthetic_irt",
        source_ecosystem="blackjax_inference_gym",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/targets/item_response_theory.py",
        data_source_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/internal/datasets/synthetic_item_response_theory.py",
        dim=501,
        param_specs=(
            ConstrainedParamSpec("mean_student_ability", "real", 1),
            ConstrainedParamSpec("centered_student_ability", "real", 400),
            ConstrainedParamSpec("question_difficulty", "real", 100),
        ),
        reference_source="tfp_inference_gym_ground_truth",
        has_tfp_ground_truth=True,
        num_path="models/num/v09_synthetic_irt.num",
        load_data=load_synthetic_irt_data,
        notes="TFP inference_gym 1PL Rasch IRT; 400 students x 100 questions, N=30,012 observed triples.",
    ),
    V09ModelSpec(
        case_id="v09_synthetic_lgcp",
        display_name="SyntheticLogGaussianCoxProcess (2D Matern-3/2)",
        family_key="v09_tfp_synthetic_lgcp",
        source_ecosystem="blackjax_inference_gym",
        code_license="Apache-2.0",
        data_license="Apache-2.0",
        upstream_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/targets/log_gaussian_cox_process.py",
        data_source_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/internal/datasets/synthetic_log_gaussian_cox_process.py",
        dim=102,
        param_specs=(
            ConstrainedParamSpec("amplitude", "positive", 1),
            ConstrainedParamSpec("length_scale", "positive", 1),
            ConstrainedParamSpec("log_intensity", "real", 100),
        ),
        reference_source="tfp_inference_gym_ground_truth",
        has_tfp_ground_truth=True,
        num_path="models/num/v09_synthetic_lgcp.num",
        load_data=load_synthetic_lgcp_data,
        notes="TFP inference_gym float64 10x10 grid Matern-3/2 with +0.001 kernel shift and 1e-6 diagonal jitter.",
    ),
    V09ModelSpec(
        case_id="v09_german_credit_probit",
        display_name="GermanCreditNumericProbitRegression",
        family_key="v09_german_credit_probit",
        source_ecosystem="blackjax_inference_gym",
        code_license="Apache-2.0",
        data_license="CC-BY-4.0",
        upstream_url="https://github.com/tensorflow/probability/blob/main/spinoffs/inference_gym/inference_gym/targets/probit_regression.py",
        data_source_url=UCI_GERMAN_CREDIT_URL,
        dim=25,
        param_specs=(ConstrainedParamSpec("weights", "real", 25),),
        reference_source="tfp_inference_gym_ground_truth",
        has_tfp_ground_truth=True,
        num_path="models/num/v09_german_credit_probit.num",
        load_data=load_german_credit_data,
        notes="Clean swap over discontinuous SyntheticPlasmaSpectroscopy; smooth Probit link with TFP ground_truth.",
    ),
)

V09_CASE_IDS: tuple[str, ...] = tuple(s.case_id for s in V09_MODEL_SPECS)
V09_MODELS_BY_ID: dict[str, V09ModelSpec] = {s.case_id: s for s in V09_MODEL_SPECS}


def get_v09_spec(case_id: str) -> V09ModelSpec:
    try:
        return V09_MODELS_BY_ID[case_id]
    except KeyError:
        raise KeyError(f"unknown v09_pymc_jax case_id {case_id!r}") from None


def available_v09_backends() -> tuple[V09Backend, ...]:
    """Return all locally installed native PPL backends for `v09_pymc_jax`."""
    found: list[V09Backend] = ["scipy_ref"]
    if find_num_bench() is not None:
        found.append("num")
    if is_available("jax"):
        found.append("jax_blackjax")
        if is_available("numpyro"):
            found.append("numpyro")
    if is_available("pymc") and is_available("pytensor"):
        found.append("pymc_nutpie")
    return tuple(found)


def reference_constrained_lp_grad(case_id: str, data: dict[str, Any] | None = None) -> ConstrainedLpGrad:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    return SCIPY_REF_BUILDERS[case_id](d)


def build_jax_target(case_id: str, data: dict[str, Any] | None = None) -> V09JaxTarget:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    return JAX_TARGET_BUILDERS[case_id](d, spec.param_specs)


def jax_constrained_lp_grad(case_id: str, data: dict[str, Any] | None = None) -> ConstrainedLpGrad:
    return build_jax_target(case_id, data).constrained_lp_grad()


def v09_prior_likelihood_spec(case_id: str, data: dict[str, Any] | None = None) -> PriorLikelihoodSpec:
    """Return explicit `(logprior, loglik, sample_prior)` spec for `blackjax_smc` prior-to-posterior tempering."""
    return build_jax_target(case_id, data).prior_likelihood_spec()


def build_numpyro_model(case_id: str, data: dict[str, Any] | None = None) -> Callable[[], None]:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    model_fn, _ = build_numpyro_model_and_unpacker(case_id, d)
    return model_fn


def numpyro_constrained_lp_grad(case_id: str, data: dict[str, Any] | None = None) -> ConstrainedLpGrad:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    return make_numpyro_constrained_lp_grad(case_id, d)


def build_pymc_model(case_id: str, data: dict[str, Any] | None = None, *, constrained: bool = False) -> Any:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    model, _ = _build_pymc_model_impl(case_id, d, constrained=constrained)
    return model


def pymc_constrained_lp_grad(case_id: str, data: dict[str, Any] | None = None) -> ConstrainedLpGrad:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    return make_pymc_constrained_lp_grad(case_id, d)


def num_constrained_lp_grad(case_id: str, data: dict[str, Any] | None = None) -> ConstrainedLpGrad:
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    return make_num_constrained_lp_grad(case_id, spec.num_file, spec.param_specs, d)


def constrained_lp_grad_for_backend(
    case_id: str,
    backend: V09Backend,
    data: dict[str, Any] | None = None,
) -> ConstrainedLpGrad:
    if backend == "scipy_ref":
        return reference_constrained_lp_grad(case_id, data)
    if backend == "num":
        return num_constrained_lp_grad(case_id, data)
    if backend == "jax_blackjax":
        return jax_constrained_lp_grad(case_id, data)
    if backend == "numpyro":
        return numpyro_constrained_lp_grad(case_id, data)
    if backend == "pymc_nutpie":
        return pymc_constrained_lp_grad(case_id, data)
    raise ValueError(f"unsupported v09 backend {backend!r}")


def verify_v09_constrained_parity(
    case_id: str,
    *,
    backends: Sequence[V09Backend] | None = None,
    reference_backend: V09Backend = "scipy_ref",
    data: dict[str, Any] | None = None,
    n_points: int = CONSTRAINED_PARITY_POINTS,
    seed: int = 0,
    scale: float = 0.35,
    rel_tol: float = CONSTRAINED_REL_TOL,
    abs_tol: float = CONSTRAINED_ABS_TOL,
) -> dict[str, ConstrainedParityReceipt]:
    """Run 32-point constrained-space parity across every candidate backend vs `reference_backend`."""
    spec = get_v09_spec(case_id)
    d = spec.load_data() if data is None else data
    pts = constrained_parity_points(spec.param_specs, n_points=n_points, seed=seed, scale=scale)
    ref_fn = constrained_lp_grad_for_backend(case_id, reference_backend, d)
    cand_backends = tuple(available_v09_backends() if backends is None else backends)
    receipts: dict[str, ConstrainedParityReceipt] = {}
    for b in cand_backends:
        if b == reference_backend:
            continue
        if b == "num":
            receipts[b] = verify_num_constrained_parity(
                case_id,
                spec.num_file,
                spec.param_specs,
                d,
                ref_fn,
                reference_ppl=reference_backend,
                param_names=spec.param_names,
                n_points=n_points,
                seed=seed,
                scale=scale,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            continue
        cand_fn = constrained_lp_grad_for_backend(case_id, b, d)
        receipts[b] = require_constrained_parity(
            case_id,
            ref_fn,
            cand_fn,
            pts,
            reference_ppl=reference_backend,
            candidate_ppl=b,
            param_names=spec.param_names,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            seed=seed,
        )
    return receipts


def pack_v09_posterior_draws(case_id: str, posterior: Any) -> np.ndarray:
    """Pack constrained draws from a PyMC/ArviZ `posterior` or NumPyro sample dict into `(C, N, D)`.

    Aligns every variable to `V09ModelSpec.param_specs` order (including unpacking PyMC's
    `chol` or NumPyro's `(sigma, L_Rho)` for `v09_ucb_admit_glmm` into `(sigma0, sigma1, rho)`,
    and concatenating NumPyro's `(latents_0, latents_rest)` for `v09_lorenz_bridge`).
    """
    spec = get_v09_spec(case_id)

    def _get(name: str) -> np.ndarray | None:
        if posterior is None:
            return None
        if hasattr(posterior, "data_vars") and name in posterior.data_vars:
            return np.asarray(posterior[name].values, dtype=np.float64)
        if isinstance(posterior, Mapping) and name in posterior:
            raw = posterior[name]
            return np.asarray(getattr(raw, "values", raw), dtype=np.float64)
        if hasattr(posterior, "__contains__") and name in posterior:
            raw = posterior[name]
            return np.asarray(getattr(raw, "values", raw), dtype=np.float64)
        return None

    # Infer (C, N) from the first available site and validate allowed posterior keys.
    first_arr: np.ndarray | None = None
    keys = [str(k) for k in (list(posterior.data_vars) if hasattr(posterior, "data_vars") else list(posterior.keys()))]
    allowed_keys = _allowed_v09_posterior_keys(case_id)
    unknown_keys = sorted(set(keys) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"{case_id}: unexpected posterior parameter key(s) {unknown_keys}; allowed={sorted(allowed_keys)}")
    for k in keys:
        a = _get(k)
        if a is not None and a.ndim >= 2:
            first_arr = a
            break
    if first_arr is None:
        raise ValueError(f"{case_id}: posterior contains no (chain, draw, ...) variables")
    n_chains, n_draws = int(first_arr.shape[0]), int(first_arr.shape[1])

    # Pre-extract special compound sites for models with idiomatic backend reparameterizations.
    derived: dict[str, np.ndarray] = {}
    if case_id == "v09_ucb_admit_glmm":
        v_mu0 = _get("v_mu0")
        v_mu1 = _get("v_mu1")
        if _get("v_mu") is None and v_mu0 is not None and v_mu1 is not None:
            derived["v_mu"] = np.stack([v_mu0, v_mu1], axis=-1)
        chol = _get("chol")
        chol_stds = _get("chol_stds")
        chol_corr = _get("chol_corr")
        sigma_vec = _get("sigma")
        l_rho = _get("L_Rho")
        if chol_stds is not None and chol_corr is not None:
            derived["sigma"] = chol_stds
            derived["rho"] = chol_corr[..., 1, 0]
        elif chol is not None:
            c_flat = chol.reshape(n_chains, n_draws, -1)
            if c_flat.shape[-1] == 3:
                s0 = c_flat[..., 0]
                c10 = c_flat[..., 1]
                c11 = c_flat[..., 2]
                s1 = np.sqrt(c10 * c10 + c11 * c11)
                derived["sigma"] = np.stack([s0, s1], axis=-1)
                derived["rho"] = np.where(s1 > 0.0, c10 / s1, 0.0)
            elif c_flat.shape[-1] == 4:
                s0 = c_flat[..., 0]
                c10 = c_flat[..., 2]
                c11 = c_flat[..., 3]
                s1 = np.sqrt(c10 * c10 + c11 * c11)
                derived["sigma"] = np.stack([s0, s1], axis=-1)
                derived["rho"] = np.where(s1 > 0.0, c10 / s1, 0.0)
            else:
                raise ValueError(f"{case_id}: chol must have 3 or 4 trailing entries, got {chol.shape}")
        elif sigma_vec is not None and l_rho is not None:
            if l_rho.ndim != 4 or l_rho.shape[2:] != (2, 2):
                raise ValueError(f"{case_id}: L_Rho must have trailing shape (2, 2), got {l_rho.shape}")
            derived["sigma"] = sigma_vec
            derived["rho"] = l_rho[..., 1, 0]
        z_arr = _get("z")
        if z_arr is not None:
            if z_arr.ndim != 4 or z_arr.shape[2:] != (6, 2):
                raise ValueError(f"{case_id}: z must have exact trailing shape (6, 2), got {z_arr.shape}")
    elif case_id == "v09_semi_supervised_hmm":
        t_mat = _get("transition_prob")
        e_mat = _get("emission_prob")
        if t_mat is not None:
            if t_mat.ndim != 4 or t_mat.shape[2:] != (3, 3):
                raise ValueError(f"{case_id}: transition_prob must have exact trailing shape (3, 3), got {t_mat.shape}")
            for k in range(3):
                derived[f"transition_prob_{k}"] = t_mat[:, :, k, :]
        if e_mat is not None:
            if e_mat.ndim != 4 or e_mat.shape[2:] != (3, 10):
                raise ValueError(f"{case_id}: emission_prob must have exact trailing shape (3, 10), got {e_mat.shape}")
            for k in range(3):
                derived[f"emission_prob_{k}"] = e_mat[:, :, k, :]
    elif case_id == "v09_lorenz_bridge":
        lat = _get("latents")
        if lat is not None:
            if lat.ndim != 4 or lat.shape[2:] != (30, 3):
                raise ValueError(f"{case_id}: latents must have exact trailing shape (30, 3), got {lat.shape}")
        else:
            lat0 = _get("latents_0")
            lat_rest = _get("latents_rest")
            if lat0 is not None and lat_rest is not None:
                if lat0.ndim != 3 or lat0.shape[2:] != (3,) or lat_rest.ndim != 4 or lat_rest.shape[2:] != (29, 3):
                    raise ValueError(
                        f"{case_id}: latents_0/latents_rest shapes {lat0.shape} / {lat_rest.shape} invalid (expected (*, 3) and (*, 29, 3))"
                    )
                derived["latents"] = np.concatenate([lat0[:, :, None, :], lat_rest], axis=2)

    parts: list[np.ndarray] = []
    for pspec in spec.param_specs:
        arr = derived.get(pspec.name)
        if arr is None:
            arr = _get(pspec.name)
        if arr is None:
            raise KeyError(f"{case_id}: missing constrained parameter {pspec.name!r} in posterior keys {keys}")
        arr_np = np.asarray(arr, dtype=np.float64)
        if arr_np.ndim < 2 or arr_np.shape[:2] != (n_chains, n_draws):
            raise ValueError(
                f"{case_id}: parameter {pspec.name!r} leading shape {arr_np.shape[:2]} != {(n_chains, n_draws)}"
            )
        trailing = arr_np.shape[2:]
        if pspec.constrained_size == 1:
            if trailing not in ((), (1,)):
                raise ValueError(f"{case_id}: scalar parameter {pspec.name!r} has invalid trailing shape {trailing}")
        elif not (
            (case_id == "v09_lorenz_bridge" and pspec.name == "latents" and trailing == (30, 3))
            or (case_id == "v09_ucb_admit_glmm" and pspec.name == "z" and trailing == (6, 2))
            or (trailing == (pspec.constrained_size,))
        ):
            raise ValueError(
                f"{case_id}: parameter {pspec.name!r} has invalid trailing shape {trailing}"
            )
        flat = arr_np.reshape(n_chains, n_draws, -1)
        if flat.shape[-1] != pspec.constrained_size:
            raise ValueError(
                f"{case_id}: parameter {pspec.name!r} has size {flat.shape[-1]}, expected {pspec.constrained_size}"
            )
        parts.append(flat)
    out = np.concatenate(parts, axis=2)
    if out.shape != (n_chains, n_draws, spec.constrained_dim):
        raise ValueError(f"{case_id}: packed draws shape {out.shape} != {(n_chains, n_draws, spec.constrained_dim)}")
    return out


_V09_EXTRA_ALLOWED_POSTERIOR_KEYS: dict[str, frozenset[str]] = {
    "v09_ucb_admit_glmm": frozenset(
        {"v_mu0", "v_mu1", "L_Rho", "chol", "chol_stds", "chol_corr", "chol_cholesky-cov-packed__"}
    ),
    "v09_semi_supervised_hmm": frozenset({"transition_prob", "emission_prob"}),
    "v09_lorenz_bridge": frozenset({"latents_0", "latents_rest"}),
}


def _allowed_v09_posterior_keys(case_id: str) -> set[str]:
    spec = get_v09_spec(case_id)
    allowed = {pspec.name for pspec in spec.param_specs}
    allowed.update(_V09_EXTRA_ALLOWED_POSTERIOR_KEYS.get(case_id, ()))
    return allowed


_DOTTED_NAME_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\.([0-9]+(?:\.[0-9]+)*))?$")

_V09_EXPLICIT_NATIVE_SHAPES: dict[str, dict[str, tuple[int, ...]]] = {
    "v09_lorenz_bridge": {
        "innovation_scale": (),
        "observation_scale": (),
        "latents": (30, 3),
    },
    "v09_semi_supervised_hmm": {
        "transition_prob": (3, 3),
        "emission_prob": (3, 10),
    },
    "v09_ucb_admit_glmm": {
        "v_mu0": (),
        "v_mu1": (),
        "sigma": (2,),
        "L_Rho": (2, 2),
        "z": (6, 2),
    },
}


def _expected_v09_native_shapes(case_id: str) -> dict[str, tuple[int, ...]]:
    """Return the exact expected native `.num` variable names and tensor shapes for `case_id`."""
    spec = get_v09_spec(case_id)
    if case_id in _V09_EXPLICIT_NATIVE_SHAPES:
        return dict(_V09_EXPLICIT_NATIVE_SHAPES[case_id])
    return {
        pspec.name: (() if pspec.constrained_size == 1 else (pspec.constrained_size,))
        for pspec in spec.param_specs
    }


def repack_v09_native_draws(
    case_id: str,
    draws: np.ndarray,
    trace_names: Sequence[str] | None,
) -> np.ndarray:
    """Repack native `.num` worker draws into canonical `v09_pymc_jax` row-major constrained order.

    Native `numenomics-worker` emits 2D matrices in Stan 1-based dotted **column-major** order
    (`var.1.1, var.2.1, ..., var.r.1, var.1.2, ...`) and emits 4 `L_Rho` entries on
    `v09_ucb_admit_glmm` where canonical order has 1 `rho` (`L_Rho.2.1`). Validates the complete
    expected native variable set and exact per-variable tensor shapes (rejecting transposed
    matrices, extra/unknown variables, extra rows/cols, and missing coordinates).
    """
    spec = get_v09_spec(case_id)
    if not trace_names:
        raise ValueError(f"{case_id}: native .num draws require non-empty `trace_names` for canonical repacking")
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"{case_id}: expected 2D or 3D draws array, got shape {arr.shape}")
    n_chains, n_draws, n_cols = arr.shape
    names = [str(n) for n in trace_names]
    if len(names) != n_cols:
        raise ValueError(
            f"{case_id}: trace_names length {len(names)} != draws trailing dim {n_cols}"
        )

    # Group columns by base variable name and 1-based multi-index.
    grouped: dict[str, dict[tuple[int, ...], int]] = {}
    for col_i, raw_name in enumerate(names):
        m = _DOTTED_NAME_RE.match(raw_name.strip())
        if not m:
            raise ValueError(f"{case_id}: unparseable native trace column name {raw_name!r}")
        base, idx_str = m.group(1), m.group(2)
        idx_tuple = tuple(int(p) for p in idx_str.split(".")) if idx_str else ()
        bucket = grouped.setdefault(base, {})
        if idx_tuple in bucket:
            raise ValueError(f"{case_id}: duplicate native trace column {raw_name!r}")
        bucket[idx_tuple] = col_i

    expected_shapes = _expected_v09_native_shapes(case_id)
    actual_vars = set(grouped.keys())
    expected_vars = set(expected_shapes.keys())
    if actual_vars != expected_vars:
        extra_vars = sorted(actual_vars - expected_vars)
        missing_vars = sorted(expected_vars - actual_vars)
        raise ValueError(
            f"{case_id}: native trace variable set mismatch (extra={extra_vars}, missing={missing_vars})"
        )

    posterior: dict[str, np.ndarray] = {}
    for base, exp_shape in expected_shapes.items():
        idx_map = grouped[base]
        expected_keys = {()} if not exp_shape else {tuple(i + 1 for i in idx) for idx in np.ndindex(*exp_shape)}
        actual_keys = set(idx_map.keys())
        if actual_keys != expected_keys:
            ranks = {len(k) for k in actual_keys}
            inferred_shape = (
                tuple(max(k[ax] for k in actual_keys) for ax in range(next(iter(ranks))))
                if len(ranks) == 1 and next(iter(ranks)) > 0
                else ()
            )
            raise ValueError(
                f"{case_id}: native variable {base!r} coordinate mismatch: got {len(actual_keys)} coords "
                f"(inferred shape {inferred_shape}), expected exact shape {exp_shape} ({len(expected_keys)} coords)"
            )
        if not exp_shape:
            posterior[base] = arr[:, :, idx_map[()]]
            continue
        tensor = np.empty((n_chains, n_draws, *exp_shape), dtype=np.float64)
        for multi_0 in np.ndindex(*exp_shape):
            key_1 = tuple(i + 1 for i in multi_0)
            tensor[(slice(None), slice(None), *multi_0)] = arr[:, :, idx_map[key_1]]
        posterior[base] = tensor

    packed = pack_v09_posterior_draws(case_id, posterior)
    if packed.shape != (n_chains, n_draws, spec.constrained_dim):
        raise ValueError(
            f"{case_id}: repacked native draws shape {packed.shape} != {(n_chains, n_draws, spec.constrained_dim)}"
        )
    return packed


def _validate_v09_pool_halves(label: Any, pool_a: np.ndarray, pool_b: np.ndarray, dim: int) -> None:
    if (
        pool_a.ndim != 2
        or pool_b.ndim != 2
        or pool_a.shape[0] == 0
        or pool_b.shape[0] == 0
        or pool_a.shape[1] != dim
        or pool_b.shape[1] != dim
    ):
        raise ValueError(
            f"{label}: reference pool halves must be non-empty 2D arrays of dim {dim}, "
            f"got pool_a={pool_a.shape}, pool_b={pool_b.shape}"
        )
    if pool_a.shape == pool_b.shape and np.array_equal(pool_a, pool_b):
        raise ValueError(f"{label}: pool_a and pool_b must be disjoint (identical/aliased reference halves rejected)")


def load_v09_reference_pool(
    case_id: str,
    ref_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Load a verified constrained-space split-half reference pool `<case_id>.npz` for `v09_pymc_jax`."""
    spec = get_v09_spec(case_id)
    candidates: list[Path] = []
    if ref_dir is not None:
        candidates.append(Path(ref_dir).expanduser())
    else:
        env_dir = (os.environ.get("APIN_V09_REF_DIR") or "").strip()
        if env_dir:
            candidates.append(Path(env_dir).expanduser())
        candidates.append(DEFAULT_V09_REF_DIR)
        candidates.append(REPO_V09_REF_DIR)

    path: Path | None = None
    for root in candidates:
        cand = root / f"{case_id}.npz"
        if cand.is_file():
            path = cand
            break
    if path is None:
        return None

    with np.load(path) as npz:
        if "chains" in npz:
            chains = np.asarray(npz["chains"], dtype=np.float64)
        elif "draws" in npz:
            chains = np.asarray(npz["draws"], dtype=np.float64)
        else:
            raise ValueError(f"{path}: v09 reference pool must contain `chains` or `draws`")
        if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[1] < 2 or chains.shape[-1] != spec.constrained_dim:
            raise ValueError(
                f"{path}: expected multi-chain reference pool shape (C>=2, N>=2, {spec.constrained_dim}), got {chains.shape}"
            )
        if "pool_a" in npz and "pool_b" in npz:
            pool_a = np.asarray(npz["pool_a"], dtype=np.float64)
            pool_b = np.asarray(npz["pool_b"], dtype=np.float64)
        else:
            half = chains.shape[0] // 2
            pool_a = chains[:half].reshape(-1, chains.shape[-1])
            pool_b = chains[half:].reshape(-1, chains.shape[-1])
        _validate_v09_pool_halves(path, pool_a, pool_b, spec.constrained_dim)
        out: dict[str, Any] = {"pool_a": pool_a, "pool_b": pool_b, "chains": chains}
        if all(k in npz for k in ("asinh_medians", "asinh_scales", "asinh_center", "asinh_cov")):
            stats: dict[str, np.ndarray] = {
                "medians": np.asarray(npz["asinh_medians"], dtype=np.float64),
                "scales": np.asarray(npz["asinh_scales"], dtype=np.float64),
                "center": np.asarray(npz["asinh_center"], dtype=np.float64),
                "cov": np.asarray(npz["asinh_cov"], dtype=np.float64),
            }
            if "asinh_is_constant" in npz:
                stats["is_constant"] = np.asarray(npz["asinh_is_constant"], dtype=bool)
            if "asinh_radial_thr" in npz:
                stats["radial_thr"] = np.asarray(npz["asinh_radial_thr"], dtype=np.float64)
            out["asinh_stats"] = stats
        if any(k in npz for k in ("lin_corr", "lin_cov", "lin_whitener")):
            lin_stats: dict[str, np.ndarray] = {}
            for k_src, k_dst in (
                ("lin_scale", "scale"),
                ("lin_corr", "corr"),
                ("lin_cov", "cov"),
                ("lin_whitener", "whitener"),
                ("lin_radial_thr", "radial_thr"),
            ):
                if k_src in npz:
                    lin_stats[k_dst] = np.asarray(npz[k_src], dtype=np.float64)
            out["lin_stats"] = lin_stats
    return out


def build_v09_referee_from_pool(
    case_id: str,
    pool: Mapping[str, Any],
    n_draws: int,
    secret: Any,
    *,
    seed: int = 17,
    n_null: int = 200,
    shared_reference: bool = True,
) -> Any:
    """Build a constrained-space `RefereeV2` from a split-half `v09_pymc_jax` reference pool."""
    from .referee_v2 import RefereeV2, block_bootstrap_sampler

    spec = get_v09_spec(case_id)
    chains = np.asarray(pool["chains"], dtype=np.float64)
    if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[1] < 2 or chains.shape[-1] != spec.constrained_dim:
        raise ValueError(
            f"{case_id}: reference pool requires multi-chain shape (C>=2, N>=2, {spec.constrained_dim}), got {chains.shape}"
        )
    d = int(chains.shape[-1])
    half = chains.shape[0] // 2
    a_chains = chains[:half]
    ref_thresh: np.ndarray | None = None
    pool_a = np.asarray(pool["pool_a"], dtype=np.float64)
    pool_b = np.asarray(pool["pool_b"], dtype=np.float64)
    _validate_v09_pool_halves(case_id, pool_a, pool_b, spec.constrained_dim)
    if shared_reference:
        ref_calib = pool_a
        ref_eval = pool_b
        null_chains = a_chains if len(a_chains) >= 2 else chains
    else:
        if len(a_chains) >= 2:
            a_mid = len(a_chains) // 2
            ref_calib = a_chains[:a_mid].reshape(-1, d)
            null_chains = a_chains[a_mid:]
            ref_eval = null_chains.reshape(-1, d)
        else:
            ref_calib = pool_a
            ref_eval = ref_calib
            null_chains = a_chains
    shrink_cov = (ref_calib.shape[0] < d + 2) or (ref_calib.shape[0] < 10 * d)
    return RefereeV2.build(
        case_id=case_id,
        n_draws=int(n_draws),
        ref_calib=ref_calib,
        ref_eval=ref_eval,
        ref_thresh=ref_thresh,
        shared_reference=shared_reference,
        null_sampler=block_bootstrap_sampler(null_chains),
        secret=secret,
        n_null=int(n_null),
        null_seed=int(seed) + 1,
        calib_asinh_stats=pool.get("asinh_stats"),
        calib_lin_stats=pool.get("lin_stats"),
        shrink_cov=shrink_cov,
    )


def load_v09_referee(
    case_id: str,
    n_draws: int,
    secret: Any,
    *,
    seed: int = 17,
    n_null: int = 200,
    ref_dir: Path | str | None = None,
    shared_reference: bool = True,
) -> Any:
    """Load constrained-space `RefereeV2` for a `v09_pymc_jax` case from its verified reference pool."""
    pool = load_v09_reference_pool(case_id, ref_dir=ref_dir)
    if pool is None:
        search_root = Path(ref_dir) if ref_dir is not None else DEFAULT_V09_REF_DIR
        raise FileNotFoundError(
            f"v09_pymc_jax reference pool not found for {case_id!r} "
            f"(checked {search_root / f'{case_id}.npz'} and {REPO_V09_REF_DIR / f'{case_id}.npz'}). "
            f"Place a verified split-half `.npz` reference pool in `APIN_V09_REF_DIR` or pass `v09_ref_dir`."
        )
    return build_v09_referee_from_pool(
        case_id,
        pool,
        int(n_draws),
        secret,
        seed=seed,
        n_null=n_null,
        shared_reference=shared_reference,
    )


__all__ = [
    "DEFAULT_V09_REF_DIR",
    "REPO_V09_REF_DIR",
    "SourceEcosystem",
    "V09Backend",
    "V09JaxTarget",
    "V09ModelSpec",
    "V09UnconstrainedJaxTarget",
    "V09_CASE_IDS",
    "V09_MODELS_BY_ID",
    "V09_MODEL_SPECS",
    "V09_PYMC_JAX_SPLIT",
    "available_v09_backends",
    "build_jax_target",
    "build_numpyro_model",
    "build_pymc_model",
    "build_v09_referee_from_pool",
    "constrained_lp_grad_for_backend",
    "find_num_bench",
    "get_v09_spec",
    "jax_constrained_lp_grad",
    "load_v09_referee",
    "load_v09_reference_pool",
    "num_constrained_lp_grad",
    "numpyro_constrained_lp_grad",
    "pack_v09_posterior_draws",
    "pymc_constrained_lp_grad",
    "reference_constrained_lp_grad",
    "repack_v09_native_draws",
    "v09_prior_likelihood_spec",
    "verify_num_constrained_parity",
    "verify_v09_constrained_parity",
]
