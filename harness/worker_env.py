"""Sanitized allowlisted environment for untrusted submission worker processes.

Never copy the parent `os.environ` wholesale into candidate child processes: the host
shell often holds `APIN_FLYWHEEL_TOKEN`, LLM API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`ZAI_API_KEY`), or orchestration tokens (`T3_ACP_MCP_AUTHORIZATION`). Even when Landlock
and seccomp block network egress, secrets must never enter untrusted worker memory.
"""

from __future__ import annotations

import os
from typing import Mapping

# Minimal allowlist of non-secret runtime environment variables required by Python/BLAS/NumPy.
ALLOWED_PASSTHROUGH_KEYS: frozenset[str] = frozenset({
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "VIRTUAL_ENV",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "PYTHONUTF8",
    "PYTHONNOUSERSITE",
    "APIN_SANDBOX",
    "TMPDIR",
    "TEMP",
    "TMP",
})

SINGLE_THREAD_BLAS_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def sanitized_worker_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal, secret-free single-threaded environment dict for worker subprocesses."""
    src = os.environ if base_env is None else base_env
    out: dict[str, str] = {}
    for key in ALLOWED_PASSTHROUGH_KEYS:
        val = src.get(key)
        if val is not None:
            out[key] = str(val)
    # Prevent user-site packages from leaking into isolated workers.
    out.setdefault("PYTHONNOUSERSITE", "1")
    out.update(SINGLE_THREAD_BLAS_ENV)
    if extra:
        for k, v in extra.items():
            out[str(k)] = str(v)
    return out
