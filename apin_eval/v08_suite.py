"""Canonical v0.8 active headline suite registry, retirements, and promotions.

Keeps legacy v0.7.2 splits (`dev`, `val`, `holdout`, `applied`, `applied_v06`,
`applied_bnn`, `posteriordb`, `posteriordb_holdout`) intact so archived release exports
(`eval/scripts/export_v05_apin_release.py --check`) and unit/smoke tests stay green,
while defining the pruned and refreshed v0.8 headline boards:

- **9 retired targets** (redundant / saturated on active headline boards; kept for
  unit/smoke tests and historical v0.7.2 archives):
    `exact_bimodal_2d`, `friends_few_group_j4`, `pdb_blr`, `pdb_arma11`, `pdb_gp_regr`,
    `friends_bnn_xor_moons`, `friends_digits_bnn`, `bnn_sinusoidal_tanh3`,
    `bnn_forest_fire_tanh3`.
- **2 retained BNNs** (`v08_bnn`):
    `bnn_diabetes_tanh3` (regression) + `friends_breast_cancer_bnn` (259D classification).
- **3 promoted shipped models** (Grade B split-half verified references + JAX FP64 + `.num`):
    `pdb_diamonds` (replaces `pdb_blr`),
    `pdb_radon_variable_intercept_slope_noncentered` (N=919, J=85, D=175 independent slopes with
    matching 175D `models/num/radon_variable_intercept_slope_noncentered.num`; distinct from the
    separate 176D correlated-LKJ showcase `models/num/radon_varying_slopes.num`),
    `pdb_bym2_offset_only` (3845D spatial ICAR + soft zero-sum, scored on its canonical 43D
    global-hyperparameter + 20-tract `theta`/`phi` subspace).

**Target-count & lane reconciliation (canonical single source of truth):**
- `V08_PUBLIC_CASE_IDS` (**30 targets**): `v08_dev` (5) + `v08_applied` (3) + `v08_applied_v06` (7)
  + `v08_bnn` (2) + `v08_posteriordb` (6) + `v08_orthogonal` (7, **public** on `frontier_v08`;
  historically tagged `transfer_ood: true` in `v0.8.0.json`, NOT a sealed holdout).
- `V08_SEALED_HOLDOUT_CASE_IDS` (**8 targets**): `v08_val` (3) + `v08_holdout` (3)
  + `v08_posteriordb_holdout` (2: `pdb_lotka_volterra`, `pdb_radon_variable_intercept_slope_noncentered`).
- `V08_ALL_ACTIVE_CASE_IDS` (**38 targets**): 30 public + 8 sealed holdouts (official `frontier_v08` /
  `v08_frontier` verification panel).
- `V08_SNAPSHOT_CASE_IDS` (**32 targets**): 30 public + 2 `v08_posteriordb_holdout` targets exported in
  the `v0.8.0` `cpu-N` (`cpu-4`) release snapshot (`flywheel/public/data/boards/posterior__cpu-N__frontier_v08.json`).
- `V08_FAST_PUBLIC_CASE_IDS` (**27 targets**, `frontier_v08_fast`): 1-core tractable fast subset
  excluding `V08_FAST_EXCLUDED_CASE_IDS` (`pdb_bym2_offset_only`, `friends_breast_cancer_bnn`,
  `friends_pk_ode_hier`) where black-box `v0.8.0.json` walltimes reached ~11s / 47–205s / 16–32s;
  on `frontier_v08` (`cpu-N`), 30s-cap eligibility on heavy BNN/ODE models is piloted/verified before
  locking hard caps.
"""

from __future__ import annotations

from dataclasses import dataclass

from .friends_v06 import FRIENDS_V06_CASE_IDS
from .frontier_stan import FRONTIER_HOLDOUT_CASE_IDS, FRONTIER_VAL_CASE_IDS

V08_RETIRED_TARGETS: dict[str, str] = {
    "exact_bimodal_2d": "saturated 2D synthetic bimodal; covered by exact_multimodal_4d and student_t_mix_10d",
    "friends_few_group_j4": "redundant small 6D multilevel normal; superseded by radon and friends_v06",
    "pdb_blr": "trivial 6D linear regression; replaced by pdb_diamonds (N=5000, K=25, normal_id_glm)",
    "pdb_arma11": "low-D pathological non-invertible ARMA(1,1); superseded by pdb_garch11 and Phase 2 stochastic_volatility",
    "pdb_gp_regr": "saturated 3D GP; covered by friends_gp_lengthscale_funnel (27D)",
    "friends_bnn_xor_moons": "pruned BNN (keeping 2 BNNs: bnn_diabetes_tanh3 + friends_breast_cancer_bnn)",
    "friends_digits_bnn": "pruned BNN (keeping 2 BNNs: bnn_diabetes_tanh3 + friends_breast_cancer_bnn)",
    "bnn_sinusoidal_tanh3": "pruned BNN (keeping 2 BNNs: bnn_diabetes_tanh3 + friends_breast_cancer_bnn)",
    "bnn_forest_fire_tanh3": "pruned BNN (keeping 2 BNNs: bnn_diabetes_tanh3 + friends_breast_cancer_bnn)",
}
V08_RETIRED_CASE_IDS: tuple[str, ...] = tuple(V08_RETIRED_TARGETS)

V08_PROMOTED_PDB_CASE_IDS: tuple[str, ...] = (
    "pdb_diamonds",
    "pdb_radon_variable_intercept_slope_noncentered",
    "pdb_bym2_offset_only",
)

V08_ORTHOGONAL_CASE_IDS: tuple[str, ...] = (
    "pdb_varying_intercepts",
    "pdb_stochastic_volatility",
    "pdb_roaches_zinb",
    "pdb_r2d2m2_multilevel",
    "pdb_gdsem_heteroscedastic",
    "pdb_mv_regression_lkj",
    "pdb_multinomial_hier",
)

V08_DEV_CASE_IDS: tuple[str, ...] = (
    "exact_multimodal_4d",
    "exact_student_t_4d",
    "exact_funnel_10d",
    "ill_cond_gaussian_100d",
    "student_t_mix_10d",
)
V08_VAL_CASE_IDS: tuple[str, ...] = FRONTIER_VAL_CASE_IDS
V08_HOLDOUT_CASE_IDS: tuple[str, ...] = FRONTIER_HOLDOUT_CASE_IDS

V08_APPLIED_CASE_IDS: tuple[str, ...] = (
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_gp_lengthscale_funnel",
)
V08_APPLIED_V06_CASE_IDS: tuple[str, ...] = FRIENDS_V06_CASE_IDS
V08_BNN_CASE_IDS: tuple[str, ...] = (
    "bnn_diabetes_tanh3",
    "friends_breast_cancer_bnn",
)

V08_PDB_PUBLIC_CASE_IDS: tuple[str, ...] = (
    "pdb_eight_schools_centered",
    "pdb_eight_schools_noncentered",
    "pdb_garch11",
    "pdb_low_dim_gauss_mix",
    "pdb_diamonds",
    "pdb_bym2_offset_only",
)
V08_PDB_HOLDOUT_CASE_IDS: tuple[str, ...] = (
    "pdb_lotka_volterra",
    "pdb_radon_variable_intercept_slope_noncentered",
)

V08_HEADLINE_SPLITS: dict[str, tuple[str, ...]] = {
    "v08_dev": V08_DEV_CASE_IDS,
    "v08_val": V08_VAL_CASE_IDS,
    "v08_holdout": V08_HOLDOUT_CASE_IDS,
    "v08_applied": V08_APPLIED_CASE_IDS,
    "v08_applied_v06": V08_APPLIED_V06_CASE_IDS,
    "v08_bnn": V08_BNN_CASE_IDS,
    "v08_posteriordb": V08_PDB_PUBLIC_CASE_IDS,
    "v08_posteriordb_holdout": V08_PDB_HOLDOUT_CASE_IDS,
    "v08_orthogonal": V08_ORTHOGONAL_CASE_IDS,
}

V08_PUBLIC_CASE_IDS: tuple[str, ...] = (
    V08_DEV_CASE_IDS
    + V08_APPLIED_CASE_IDS
    + V08_APPLIED_V06_CASE_IDS
    + V08_BNN_CASE_IDS
    + V08_PDB_PUBLIC_CASE_IDS
    + V08_ORTHOGONAL_CASE_IDS
)
V08_SEALED_HOLDOUT_CASE_IDS: tuple[str, ...] = (
    V08_VAL_CASE_IDS
    + V08_HOLDOUT_CASE_IDS
    + V08_PDB_HOLDOUT_CASE_IDS
)
V08_ALL_ACTIVE_CASE_IDS: tuple[str, ...] = V08_PUBLIC_CASE_IDS + V08_SEALED_HOLDOUT_CASE_IDS

# Reconciles the 32-target v0.8.0 cpu-N release snapshot (30 public + 2 posteriordb holdout)
# with the 30-public / 38-total autoresearch panel (`V08_PUBLIC_CASE_IDS` + `V08_SEALED_HOLDOUT_CASE_IDS`).
V08_SNAPSHOT_CASE_IDS: tuple[str, ...] = V08_PUBLIC_CASE_IDS + V08_PDB_HOLDOUT_CASE_IDS

# 1-core tractable fast v0.8 suite (`frontier_v08_fast`): excludes heavy BNN/ODE/spatial targets
# where v0.8.0 black-box walltimes reached ~11s (`pdb_bym2_offset_only`), 16–32s
# (`friends_pk_ode_hier`), and 47–205s (`friends_breast_cancer_bnn`).
V08_FAST_EXCLUDED_CASE_IDS: tuple[str, ...] = (
    "pdb_bym2_offset_only",
    "friends_breast_cancer_bnn",
    "friends_pk_ode_hier",
)
V08_FAST_PUBLIC_CASE_IDS: tuple[str, ...] = tuple(
    cid for cid in V08_PUBLIC_CASE_IDS if cid not in V08_FAST_EXCLUDED_CASE_IDS
)

# Canonical lane budgets (note: on `frontier_v08` / `cpu-N`, 30s-cap eligibility on heavy
# BNN/ODE models is piloted and verified before locking hard per-target caps).
V08_BUDGET_DEFAULTS: dict[str, object] = {
    "hardware_profile": "cpu-N",
    "threads": 4,
    "max_seconds": 30.0,
    "max_evaluations": 200_000,
    "heavy_cap_policy": "piloted_before_lock",
}
V08_FAST_BUDGET_DEFAULTS: dict[str, object] = {
    "hardware_profile": "cpu-1",
    "threads": 1,
    "max_seconds": 15.0,
    "max_evaluations": 100_000,
    "excluded_case_ids": V08_FAST_EXCLUDED_CASE_IDS,
}

V08_CASE_NICHES: dict[str, tuple[str, ...]] = {
    "exact_multimodal_4d": ("multimodal",),
    "exact_student_t_4d": ("heavy_tail",),
    "exact_funnel_10d": ("funnel",),
    "ill_cond_gaussian_100d": ("stiff_high_d",),
    "student_t_mix_10d": ("multimodal", "heavy_tail"),
    "friends_ordinal_j5_k4": ("glmm_non_gaussian",),
    "friends_hmetad_sdt": ("glmm_non_gaussian",),
    "friends_gp_lengthscale_funnel": ("funnel",),
    "friends_horseshoe_sparse": ("funnel", "stiff_high_d"),
    "friends_pk_ode_hier": ("funnel", "stiff_high_d"),
    "friends_meas_error_missing": ("stiff_high_d",),
    "friends_dyadic_network": ("glmm_non_gaussian", "stiff_high_d"),
    "friends_weibull_survival": ("glmm_non_gaussian",),
    "friends_mrp_crossed_logistic": ("glmm_non_gaussian",),
    "friends_hmm_regime": ("multimodal", "glmm_non_gaussian"),
    "bnn_diabetes_tanh3": ("glmm_non_gaussian",),
    "friends_breast_cancer_bnn": ("glmm_non_gaussian", "stiff_high_d"),
    "pdb_eight_schools_centered": ("funnel",),
    "pdb_eight_schools_noncentered": ("funnel",),
    "pdb_garch11": ("heavy_tail",),
    "pdb_low_dim_gauss_mix": ("multimodal",),
    "pdb_diamonds": ("stiff_high_d",),
    "pdb_bym2_offset_only": ("stiff_high_d",),
    "pdb_varying_intercepts": ("glmm_non_gaussian",),
    "pdb_stochastic_volatility": ("funnel", "stiff_high_d"),
    "pdb_roaches_zinb": ("glmm_non_gaussian", "heavy_tail"),
    "pdb_r2d2m2_multilevel": ("funnel", "glmm_non_gaussian"),
    "pdb_gdsem_heteroscedastic": ("funnel", "stiff_high_d"),
    "pdb_mv_regression_lkj": ("stiff_high_d",),
    "pdb_multinomial_hier": ("glmm_non_gaussian",),
}


@dataclass(frozen=True)
class V08BoardSpec:
    """One active v0.8 headline board."""

    suite: str
    label: str
    case_ids: tuple[str, ...]
    glyph: str
    is_generalist: bool = False


V08_HEADLINE_BOARDS: tuple[V08BoardSpec, ...] = (
    # Canonical #135 flagship & split boards (`frontier_v08` / `frontier_v08_*`)
    V08BoardSpec("frontier_v08", "Cascade v0.8.0 General Posterior Headline (30 public / 38 sealed)", V08_PUBLIC_CASE_IDS, "generalist", True),
    V08BoardSpec("frontier_v08_fast", "Cascade v0.8.0 Fast 1-Core Headline (27 tractable public)", V08_FAST_PUBLIC_CASE_IDS, "generalist", True),
    V08BoardSpec("frontier_v08_dev", "v0.8 Structural Dev (5D–100D)", V08_DEV_CASE_IDS, "multimodal"),
    V08BoardSpec("frontier_v08_applied", "v0.8 Applied Classical (Ordinal / SDT / GP)", V08_APPLIED_CASE_IDS, "ordinal"),
    V08BoardSpec("frontier_v08_applied_v06", "v0.8 Textbook Compute-Bound (7 models)", V08_APPLIED_V06_CASE_IDS, "funnel"),
    V08BoardSpec("frontier_v08_bnn", "v0.8 Bayesian Neural Networks (2 models)", V08_BNN_CASE_IDS, "bnn"),
    V08BoardSpec("frontier_v08_posteriordb", "v0.8 PosteriorDB Public (6 models)", V08_PDB_PUBLIC_CASE_IDS, "hierarchical"),
    V08BoardSpec("frontier_v08_orthogonal", "v0.8 Orthogonal Corpus (7 models)", V08_ORTHOGONAL_CASE_IDS, "multivariate"),
    # Backwards-compatible `v08_*` aliases
    V08BoardSpec("v08_dev", "v0.8 Structural Dev (5D–100D)", V08_DEV_CASE_IDS, "multimodal"),
    V08BoardSpec("v08_applied", "v0.8 Applied Classical (Ordinal / SDT / GP)", V08_APPLIED_CASE_IDS, "ordinal"),
    V08BoardSpec("v08_applied_v06", "v0.8 Textbook Compute-Bound (7 models)", V08_APPLIED_V06_CASE_IDS, "funnel"),
    V08BoardSpec("v08_bnn", "v0.8 Bayesian Neural Networks (2 models)", V08_BNN_CASE_IDS, "bnn"),
    V08BoardSpec("v08_posteriordb", "v0.8 PosteriorDB Public (6 models)", V08_PDB_PUBLIC_CASE_IDS, "hierarchical"),
    V08BoardSpec("v08_orthogonal", "v0.8 Orthogonal Corpus (7 models)", V08_ORTHOGONAL_CASE_IDS, "multivariate"),
    V08BoardSpec("v08_frontier", "v0.8 General Posterior Headline", V08_PUBLIC_CASE_IDS, "generalist", True),
)


def is_retired_in_v08(case_id: str) -> bool:
    """Return True if `case_id` was pruned from active v0.8 headline boards."""
    return case_id in V08_RETIRED_TARGETS or f"pdb_{case_id}" in V08_RETIRED_TARGETS


__all__ = [
    "V08BoardSpec",
    "V08_ALL_ACTIVE_CASE_IDS",
    "V08_APPLIED_CASE_IDS",
    "V08_APPLIED_V06_CASE_IDS",
    "V08_BNN_CASE_IDS",
    "V08_BUDGET_DEFAULTS",
    "V08_CASE_NICHES",
    "V08_DEV_CASE_IDS",
    "V08_FAST_BUDGET_DEFAULTS",
    "V08_FAST_EXCLUDED_CASE_IDS",
    "V08_FAST_PUBLIC_CASE_IDS",
    "V08_HEADLINE_BOARDS",
    "V08_HEADLINE_SPLITS",
    "V08_HOLDOUT_CASE_IDS",
    "V08_ORTHOGONAL_CASE_IDS",
    "V08_PDB_HOLDOUT_CASE_IDS",
    "V08_PDB_PUBLIC_CASE_IDS",
    "V08_PROMOTED_PDB_CASE_IDS",
    "V08_PUBLIC_CASE_IDS",
    "V08_RETIRED_CASE_IDS",
    "V08_RETIRED_TARGETS",
    "V08_SEALED_HOLDOUT_CASE_IDS",
    "V08_SNAPSHOT_CASE_IDS",
    "V08_VAL_CASE_IDS",
    "is_retired_in_v08",
]
