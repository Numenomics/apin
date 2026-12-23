"""Ported contrasting `harlequin` contenders behind apin's black-box oracle contract.

1. `bayessort` (from `102_bayessort`): multi-start mode scout -> Laplace/Student-t IS
   with Pareto-k / tail-envelope / basin audit -> tempered SMC / HMC escalation.
2. `pathfinder_warp` (from `04_beating_pathfinder`): multi-path L-BFGS-B + Student-t/warped
   defensive mixture importance sampling (fast exploratory contender).
3. `nonlinear_annealing` (from `06_nonlinear_annealing`): ESS-adaptive nonlinear-schedule
   tempered SMC with preconditioned HMC rejuvenation (Frontier multimodal contender).
4. `ada_renyi_nf` (from arXiv:2612.19714): Annealed Adaptive Rényi Divergence VI with
   Real NVP normalizing flows (lazy PyTorch import; safe to import without `torch`).
"""

from .ada_renyi_nf import run_ada_renyi_nf
from .bayessort import run_bayessort
from .nonlinear_annealing import run_nonlinear_annealing
from .pathfinder_warp import run_pathfinder_warp
from .sciml_contenders import (
    SciMLSamplerResult,
    StragglerBiasReport,
    demonstrate_straggler_survivorship_bias,
    run_euclidean_hmc_fine,
    run_multifidelity_delayed_acceptance,
    run_pcn_function_space,
)

__all__ = [
    "SciMLSamplerResult",
    "StragglerBiasReport",
    "demonstrate_straggler_survivorship_bias",
    "run_ada_renyi_nf",
    "run_bayessort",
    "run_euclidean_hmc_fine",
    "run_multifidelity_delayed_acceptance",
    "run_nonlinear_annealing",
    "run_pathfinder_warp",
    "run_pcn_function_space",
]
