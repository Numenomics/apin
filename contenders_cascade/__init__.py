"""Numenomics Cascade sibling arena contenders (CASCADE_DESIGN.md §2 item 3).

Standalone contenders that plug into the unmodified `apin_eval` referees:

- `opt_contender.solve_cascade_opt`        -> `optimum` arena (`run_optimum_method`)
- `audit_contender.CascadeAuditor`         -> `audit` arena (`evaluate_auditor`)
- `pde_contender.solve_cascade_pde`        -> `pde` arena (`run_pde_method`)
- `sbi_contender.CascadeRepeatedSolver`    -> `sbi` / `amortized` arenas (`meter_training`)
- `prism_contender.PrismContender`         -> `sbi` / `amortized` arenas (`Prism` sibling sampler)

None of them reads a case id, a dimension table, or a budget table. Each one only
uses what the referee's metered oracle publishes.
"""

from __future__ import annotations

__all__ = [
    "CascadeAuditor",
    "CascadeRepeatedSolver",
    "PrismContender",
    "solve_cascade_opt",
    "solve_cascade_pde",
]


def __getattr__(name: str):  # lazy imports keep each contender independent
    if name == "solve_cascade_opt":
        from .opt_contender import solve_cascade_opt

        return solve_cascade_opt
    if name == "CascadeAuditor":
        from .audit_contender import CascadeAuditor

        return CascadeAuditor
    if name == "solve_cascade_pde":
        from .pde_contender import solve_cascade_pde

        return solve_cascade_pde
    if name == "CascadeRepeatedSolver":
        from .sbi_contender import CascadeRepeatedSolver

        return CascadeRepeatedSolver
    if name == "PrismContender":
        from .prism_contender import PrismContender

        return PrismContender
    raise AttributeError(name)
