"""Ported contrasting `harlequin` contenders behind apin's black-box oracle contract.

1. `bayessort` (from `102_bayessort`): multi-start mode scout -> Laplace/Student-t IS
   with Pareto-k / tail-envelope / basin audit -> tempered SMC / HMC escalation.
2. `pathfinder_warp` (from `04_beating_pathfinder`): multi-path L-BFGS-B + Student-t/warped
   defensive mixture importance sampling (fast exploratory contender).
3. `nonlinear_annealing` (from `06_nonlinear_annealing`): ESS-adaptive nonlinear-schedule
   tempered SMC with preconditioned HMC rejuvenation (Frontier multimodal contender).
"""

from .bayessort import run_bayessort
from .nonlinear_annealing import run_nonlinear_annealing
from .pathfinder_warp import run_pathfinder_warp

__all__ = [
    "run_bayessort",
    "run_nonlinear_annealing",
    "run_pathfinder_warp",
]
