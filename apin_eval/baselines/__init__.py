"""Protocol-tagged peer baseline adapters (`cmdstan`, `stanli`, `nutpie`, `walnutpie`, `bayesflow`, `sbi`).

Every adapter records explicit apples-to-apples protocol metadata:
- `access_contract`: strictly `"blackbox"`, `"whitebox"`, or `"simulator"`
- `timing_policy`: `"cold"` (parent clock started BEFORE subprocess launch / import) or `"warm"`
- `package_version` and/or `git_sha` (exact submodule commit for vendored forks)
- `cpu_cores_pinned`: integer core count (`1` for `cpu-1`, `N` for `cpu-N`)
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..contracts import AccessContract

TimingPolicy = Literal["cold", "warm"]

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BaselineProtocolMetadata:
    """Apples-to-apples protocol provenance attached to every peer baseline run."""

    adapter: str
    access_contract: AccessContract
    timing_policy: TimingPolicy
    package_version: str
    git_sha: str | None
    cpu_cores_pinned: int
    hardware_profile: str
    parent_clock_used: bool = True
    extra: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.timing_policy not in ("cold", "warm"):
            raise ValueError(f"timing_policy must be 'cold' or 'warm', got {self.timing_policy!r}")
        if self.cpu_cores_pinned < 1:
            raise ValueError(f"cpu_cores_pinned must be >= 1, got {self.cpu_cores_pinned}")

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "adapter": self.adapter,
            "access_contract": self.access_contract,
            "timing_policy": self.timing_policy,
            "package_version": self.package_version,
            "git_sha": self.git_sha,
            "cpu_cores_pinned": self.cpu_cores_pinned,
            "hardware_profile": self.hardware_profile,
            "parent_clock_used": self.parent_clock_used,
        }
        if self.extra:
            d["extra"] = dict(self.extra)
        return d


def read_git_sha(repo_dir: Path) -> str | None:
    """Return the exact HEAD commit SHA for a git repository/submodule, or None."""
    if not repo_dir.exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = res.stdout.strip()
        return sha if res.returncode == 0 and len(sha) >= 7 else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_pin_env(cpu_cores_pinned: int, *, stan_threads: bool = False) -> dict[str, str]:
    """Return thread-pinning environment variables for deterministic cpu-1 / cpu-N runs."""
    n = str(max(1, int(cpu_cores_pinned)))
    env = {
        "OMP_NUM_THREADS": n,
        "OPENBLAS_NUM_THREADS": n,
        "MKL_NUM_THREADS": n,
        "RAYON_NUM_THREADS": n,
        "NUMEXPR_NUM_THREADS": n,
    }
    if stan_threads:
        env["STAN_NUM_THREADS"] = n
    return env


from .bayesflow_adapter import (
    BayesFlowArchitecture,
    BayesFlowBaselineAdapter,
    BayesFlowInferenceResult,
    BayesFlowUnavailableError,
    is_bayesflow_available,
)
from .sbi_npe_adapter import (
    SBIMethodKind,
    SBINPEBaselineAdapter,
    SBINPEInferenceResult,
    SBIUnavailableError,
    is_sbi_available,
)

__all__ = [
    "BaselineProtocolMetadata",
    "BayesFlowArchitecture",
    "BayesFlowBaselineAdapter",
    "BayesFlowInferenceResult",
    "BayesFlowUnavailableError",
    "ROOT",
    "SBIMethodKind",
    "SBINPEBaselineAdapter",
    "SBINPEInferenceResult",
    "SBIUnavailableError",
    "TimingPolicy",
    "cpu_pin_env",
    "is_bayesflow_available",
    "is_sbi_available",
    "read_git_sha",
]
