"""Benchmark runner & Stan-showcase scaffolding for Numenomics Cascade."""

from .cascade_ffi import (
    MODE_DISABLE_FUNNEL_TRANSFORM,
    MODE_FORCE_NUTS,
    MODE_REQUEST_EVIDENCE,
    CascadeFFI,
    CascadeRunResult,
    approximate,
    estimate_evidence,
)

__all__ = [
    "CascadeFFI",
    "CascadeRunResult",
    "MODE_DISABLE_FUNNEL_TRANSFORM",
    "MODE_FORCE_NUTS",
    "MODE_REQUEST_EVIDENCE",
    "approximate",
    "estimate_evidence",
]
