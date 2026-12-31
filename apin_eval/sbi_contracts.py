"""Shared statistical capability, hardware hygiene, thread-pinning, and simulation-budget contracts for SBI/Amortized evals.

Enforces the Wave 0 measurement-lock invariants across `apin_eval.prism_eval`, `apin_eval.sbi`,
and peer baseline adapters (`bayesflow`, `sbi`, `sbijax`):
1. **Capability separation (`NormalizedPosterior` vs `PosteriorSampler`):**
   Only bijective or analytically normalized estimators may emit arbitrary-point `log_q` densities
   or enter exact IS / oracle polishing / EM log-score stacking. Sample-only generators (Flow
   Matching, Diffusion, Stable Consistency, unconstrained MeanFlow/iMF, NPSE, Simformer, ABC) are
   strictly tagged `posterior_sampler` and rejected fail-closed if they emit `log_q` or are wrapped
   by an exact-density oracle polisher.
2. **Hardware profile honesty & CPU thread pinning:**
   Never pools or mislabels hardware profiles (e.g., never tags RTX 5090 or CPU runs as `gpu-T4`).
   Enforces explicit thread pinning (`OMP`/`OPENBLAS`/`MKL`/`RAYON`/`XLA_FLAGS`/`torch.set_num_threads`)
   for reproducible `cpu-1` and `cpu-N` lanes.
3. **Strict simulation-budget ledger:**
   Accounts for every simulator draw consumed across train, validation, model selection, HPO,
   conformal calibration, OOD thresholding, sequential rounds, rejected calls, and low-fidelity pilots.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Literal

PosteriorCapability = Literal["normalized_posterior", "posterior_sampler"]
VALID_CAPABILITIES: tuple[PosteriorCapability, ...] = (
    "normalized_posterior",
    "posterior_sampler",
)

HardwareProfile = Literal["cpu-1", "cpu-N", "gpu-T4", "gpu-L4", "gpu-5090"]


def method_capability(
    method: Any,
    *,
    has_oracle: bool = False,
) -> PosteriorCapability | None:
    """Return declared `PosteriorCapability` for a method, or `None` for untagged test probes."""
    fn = getattr(method, "effective_capability", None)
    if callable(fn):
        cap = fn(has_oracle=has_oracle)
        if cap not in VALID_CAPABILITIES:
            raise ValueError(f"invalid capability {cap!r} from {getattr(method, 'method_id', type(method).__name__)}")
        return cap
    cap = getattr(method, "capability", None)
    if cap is not None:
        if cap not in VALID_CAPABILITIES:
            raise ValueError(f"invalid capability {cap!r} on {getattr(method, 'method_id', type(method).__name__)}")
        return cap
    return None


def assert_normalized_posterior_eligible(
    method: Any,
    *,
    action: str = "exact density scoring / oracle polishing",
    has_oracle: bool = False,
) -> None:
    """Fail closed if a sample-only method is passed where a `normalized_posterior` is required."""
    cap = method_capability(method, has_oracle=has_oracle)
    if cap == "posterior_sampler":
        mid = getattr(method, "method_id", type(method).__name__)
        raise TypeError(
            f"method {mid!r} declares capability='posterior_sampler' and cannot enter {action}; "
            "only bijective / analytically normalized estimators ('normalized_posterior') are eligible"
        )


def enforce_capability_output(
    capability: PosteriorCapability | None,
    output: Any,
    *,
    method_id: str = "",
) -> Any:
    """Fail closed if a `posterior_sampler` emits `log_q_fn` or `log_q_batch`."""
    if capability == "posterior_sampler":
        has_lq = getattr(output, "log_q_fn", None) is not None or getattr(output, "log_q_batch", None) is not None
        if has_lq:
            raise ValueError(
                f"method {method_id!r} declared capability='posterior_sampler' but emitted log_q_fn/log_q_batch; "
                "sample-only generators (e.g. FlowMatching, Diffusion, Consistency, unconstrained MeanFlow, "
                "NPSE, Simformer) must leave log_q=None"
            )
    return output


def resolve_hardware_profile(
    hardware_used: str,
    *,
    cpu_cores_pinned: int = 1,
    gpu_name: str | None = None,
    override: str | None = None,
) -> str:
    """Return an honest hardware profile tag (`cpu-1`, `cpu-N`, `gpu-T4`, `gpu-L4`, `gpu-5090`, ...).

    Never tags a CPU run as `gpu-*` or an RTX 5090 run as `gpu-T4`.
    """
    hw = (hardware_used or "cpu").strip().lower()
    is_gpu = hw in ("cuda", "gpu", "rocm", "mps") or hw.startswith("gpu-")
    if override is not None:
        ov = override.strip()
        if not is_gpu and ov.lower().startswith("gpu"):
            raise ValueError(f"cannot label a CPU run ({hardware_used!r}) with GPU hardware_profile={ov!r}")
        if is_gpu and ov.lower().startswith("cpu"):
            raise ValueError(f"cannot label a GPU run ({hardware_used!r}) with CPU hardware_profile={ov!r}")
        return ov

    if not is_gpu:
        cores = max(1, int(cpu_cores_pinned))
        return "cpu-1" if cores == 1 else f"cpu-{cores}"

    name = (gpu_name or "").strip().lower()
    if not name:
        name = _detect_gpu_name().lower()
    if "5090" in name:
        return "gpu-5090"
    if "4090" in name:
        return "gpu-4090"
    if "a100" in name:
        return "gpu-A100"
    if "h100" in name:
        return "gpu-H100"
    if "l4" in name:
        return "gpu-L4"
    if "t4" in name:
        return "gpu-T4"
    return "gpu-unknown"


def _detect_gpu_name() -> str:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            get_name = getattr(cuda, "get_device_name", None)
            if callable(get_name):
                try:
                    return str(get_name(0))
                except Exception:
                    pass
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        devices_fn = getattr(jax_mod, "devices", None)
        if callable(devices_fn):
            try:
                devs = devices_fn("gpu")
                if devs:
                    return str(getattr(devs[0], "device_kind", ""))
            except Exception:
                pass
    return ""


def pin_sbi_threads(
    cpu_cores_pinned: int,
    *,
    set_xla: bool = True,
    set_torch: bool = True,
) -> dict[str, str]:
    """Pin BLAS/OpenMP/Rayon/XLA/PyTorch CPU thread counts for deterministic CPU-vs-CPU lanes."""
    n = max(1, int(cpu_cores_pinned))
    n_str = str(n)
    applied: dict[str, str] = {
        "OMP_NUM_THREADS": n_str,
        "OPENBLAS_NUM_THREADS": n_str,
        "MKL_NUM_THREADS": n_str,
        "RAYON_NUM_THREADS": n_str,
        "NUMEXPR_NUM_THREADS": n_str,
    }
    for k, v in applied.items():
        os.environ[k] = v

    if set_xla and n == 1:
        xla_existing = os.environ.get("XLA_FLAGS", "").strip()
        flags = xla_existing.split() if xla_existing else []
        if "--xla_cpu_multi_thread_eigen=false" not in flags:
            flags.append("--xla_cpu_multi_thread_eigen=false")
        if not any(f.startswith("intra_op_parallelism_threads=") for f in flags):
            flags.append("intra_op_parallelism_threads=1")
        xla_val = " ".join(flags)
        os.environ["XLA_FLAGS"] = xla_val
        applied["XLA_FLAGS"] = xla_val

    if set_torch:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            set_fn = getattr(torch_mod, "set_num_threads", None)
            if callable(set_fn):
                try:
                    set_fn(n)
                except Exception:
                    pass
    return applied


@dataclass(frozen=True)
class SimulationBudgetLedger:
    """Complete accounting of every simulation call consumed by a method."""

    train: int = 0
    val: int = 0
    selection: int = 0
    hpo: int = 0
    calibration: int = 0
    ood: int = 0
    sequential: int = 0
    rejected: int = 0
    low_fidelity: int = 0
    low_fidelity_cost_ratio: float = 0.0

    def __post_init__(self) -> None:
        for field_name in (
            "train",
            "val",
            "selection",
            "hpo",
            "calibration",
            "ood",
            "sequential",
            "rejected",
            "low_fidelity",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"SimulationBudgetLedger.{field_name} must be a non-negative int, got {val!r}")
        if self.low_fidelity_cost_ratio < 0.0:
            raise ValueError(f"low_fidelity_cost_ratio must be >= 0, got {self.low_fidelity_cost_ratio}")

    @property
    def total_simulations(self) -> int:
        """Total high-fidelity simulation draws consumed (train + val + sel + hpo + cal + ood + seq + rejected)."""
        return (
            self.train
            + self.val
            + self.selection
            + self.hpo
            + self.calibration
            + self.ood
            + self.sequential
            + self.rejected
        )

    @property
    def effective_simulations(self) -> float:
        """Total cost-equivalent simulations including weighted low-fidelity draws."""
        return float(self.total_simulations) + float(self.low_fidelity) * float(self.low_fidelity_cost_ratio)

    def to_dict(self) -> dict[str, int | float]:
        return {
            "train": self.train,
            "val": self.val,
            "selection": self.selection,
            "hpo": self.hpo,
            "calibration": self.calibration,
            "ood": self.ood,
            "sequential": self.sequential,
            "rejected": self.rejected,
            "low_fidelity": self.low_fidelity,
            "low_fidelity_cost_ratio": float(self.low_fidelity_cost_ratio),
            "total_simulations": self.total_simulations,
            "effective_simulations": self.effective_simulations,
        }

    def validate_fixed_bank(self, expected_n_sim: int) -> None:
        if self.total_simulations != int(expected_n_sim):
            raise ValueError(
                f"SimulationBudgetLedger total_simulations={self.total_simulations} "
                f"!= bank n_sim={expected_n_sim}"
            )


__all__ = [
    "HardwareProfile",
    "PosteriorCapability",
    "SimulationBudgetLedger",
    "VALID_CAPABILITIES",
    "assert_normalized_posterior_eligible",
    "enforce_capability_output",
    "method_capability",
    "pin_sbi_threads",
    "resolve_hardware_profile",
]
