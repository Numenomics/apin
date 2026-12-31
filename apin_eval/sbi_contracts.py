"""Shared statistical capability, hardware hygiene, thread-pinning, and simulation-budget contracts for SBI/Amortized evals.

Enforces the Wave 0 measurement-lock invariants across `apin_eval.prism_eval`, `apin_eval.sbi`,
and peer baseline adapters (`bayesflow`, `sbi`):
1. **Capability separation (`NormalizedPosterior` vs `PosteriorSampler`):**
   Only bijective or analytically normalized estimators may emit arbitrary-point `log_q` densities
   or enter exact IS / oracle polishing / EM log-score stacking. Sample-only generators (Flow
   Matching, Diffusion, Stable Consistency, unconstrained MeanFlow/iMF, NPSE, Simformer, ABC) are
   strictly tagged `posterior_sampler` and rejected fail-closed if they emit `log_q` or are wrapped
   by an exact-density oracle polisher.
2. **Hardware profile honesty & CPU thread pinning:**
   Never pools or mislabels hardware profiles (rejects overrides contradicting detected hardware,
   uses whole-token GPU matching so L40S != L4 and T400 != T4, reports unpinned CPU core count
   honestly instead of defaulting to `cpu-1`). Updates `XLA_FLAGS` cleanly for both `n == 1` and
   `n > 1` without leaving stale single-thread flags behind.
3. **Strict simulation-budget ledger:**
   Accounts for every simulator draw consumed across train, validation, model selection, HPO,
   conformal calibration, OOD thresholding, sequential rounds, rejected calls, and low-fidelity pilots.
"""

from __future__ import annotations

import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Literal

PosteriorCapability = Literal["normalized_posterior", "posterior_sampler"]
VALID_CAPABILITIES: tuple[PosteriorCapability, ...] = (
    "normalized_posterior",
    "posterior_sampler",
)

HardwareProfile = Literal["cpu-1", "cpu-N", "gpu-T4", "gpu-L4", "gpu-5090"]

_GPU_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brtx\s*5090\b|\b5090\b", re.IGNORECASE), "gpu-5090"),
    (re.compile(r"\brtx\s*4090\b|\b4090\b", re.IGNORECASE), "gpu-4090"),
    (re.compile(r"\bh100\b", re.IGNORECASE), "gpu-H100"),
    (re.compile(r"\ba100\b", re.IGNORECASE), "gpu-A100"),
    (re.compile(r"\bl40s\b", re.IGNORECASE), "gpu-L40S"),
    (re.compile(r"\bl40\b", re.IGNORECASE), "gpu-L40"),
    (re.compile(r"\bl4\b", re.IGNORECASE), "gpu-L4"),
    (re.compile(r"\bt4\b", re.IGNORECASE), "gpu-T4"),
)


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


def infer_effective_cpu_cores(cpu_cores_pinned: int | None = None) -> int:
    """Return pinned CPU thread count, or active thread env / host core count when unpinned."""
    if cpu_cores_pinned is not None:
        return max(1, int(cpu_cores_pinned))
    for var in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        raw = os.environ.get(var, "").strip()
        if raw.isdigit() and int(raw) >= 1:
            return int(raw)
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if aff >= 1:
                return aff
        except OSError:
            pass
    return max(1, int(os.cpu_count() or 1))


def resolve_hardware_profile(
    hardware_used: str,
    *,
    cpu_cores_pinned: int | None = None,
    gpu_name: str | None = None,
    override: str | None = None,
) -> str:
    """Return an honest hardware profile tag (`cpu-1`, `cpu-N`, `gpu-T4`, `gpu-L4`, `gpu-5090`, ...).

    Rejects overrides that contradict the detected device class, detected GPU model, or
    pinned CPU thread count.
    """
    hw = (hardware_used or "cpu").strip().lower()
    is_gpu = hw in ("cuda", "gpu", "rocm", "mps") or hw.startswith("gpu-")

    if not is_gpu:
        cores = infer_effective_cpu_cores(cpu_cores_pinned)
        detected = f"cpu-{cores}"
        if override is not None:
            ov = override.strip()
            if not ov.lower().startswith("cpu-"):
                raise ValueError(f"cannot label a CPU run ({hardware_used!r}) with hardware_profile={ov!r}")
            suffix = ov.split("-", 1)[1]
            if suffix.isdigit() and int(suffix) != cores:
                raise ValueError(
                    f"hardware_profile override {ov!r} contradicts detected CPU cores ({detected!r})"
                )
            return ov
        return detected

    name = (gpu_name or "").strip() or _detect_gpu_name()
    detected_gpu = "gpu-unknown"
    for pattern, tag in _GPU_TOKEN_PATTERNS:
        if pattern.search(name):
            detected_gpu = tag
            break

    if override is not None:
        ov = override.strip()
        if not ov.lower().startswith("gpu-"):
            raise ValueError(f"cannot label a GPU run ({hardware_used!r}) with hardware_profile={ov!r}")
        if detected_gpu != "gpu-unknown" and ov.lower() != detected_gpu.lower():
            raise ValueError(
                f"hardware_profile override {ov!r} contradicts detected GPU {name!r} ({detected_gpu!r})"
            )
        return ov
    return detected_gpu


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
    enforce_affinity: bool = False,
) -> dict[str, str]:
    """Pin BLAS/OpenMP/Rayon/XLA/PyTorch CPU thread counts cleanly for `cpu-1` / `cpu-N` lanes.

    Replaces any prior XLA CPU thread flags so switching between `n=1` and `n>1` never leaves
    stale single-thread flags behind. Optionally restricts Linux process CPU affinity when
    `enforce_affinity=True`.
    """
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

    if set_xla:
        xla_existing = os.environ.get("XLA_FLAGS", "").strip()
        flags = [
            f
            for f in (xla_existing.split() if xla_existing else [])
            if not f.startswith("--xla_cpu_multi_thread_eigen=")
            and not f.startswith("intra_op_parallelism_threads=")
        ]
        if n == 1:
            flags.extend(["--xla_cpu_multi_thread_eigen=false", "intra_op_parallelism_threads=1"])
        else:
            flags.extend(["--xla_cpu_multi_thread_eigen=true", f"intra_op_parallelism_threads={n}"])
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

    if enforce_affinity and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        try:
            avail = sorted(os.sched_getaffinity(0))
            if len(avail) > n:
                os.sched_setaffinity(0, set(avail[:n]))
        except OSError:
            pass
    return applied


@contextmanager
def track_jax_compile_seconds() -> Iterator[list[float]]:
    """Accumulate JAX/XLA compilation time (seconds) inside a block via `jax.monitoring` when loaded."""
    total = [0.0]
    jax_mod = sys.modules.get("jax")
    monitoring = getattr(jax_mod, "monitoring", None) if jax_mod is not None else None
    reg = getattr(monitoring, "register_event_duration_secs_listener", None) if monitoring is not None else None
    unreg = getattr(monitoring, "unregister_event_duration_secs_listener", None) if monitoring is not None else None
    if not callable(reg):
        yield total
        return

    def _listener(event: str, duration_secs: float, **kwargs: Any) -> None:
        if "compile" in str(event).lower():
            total[0] += max(0.0, float(duration_secs))

    try:
        reg(_listener)
    except Exception:
        yield total
        return
    try:
        yield total
    finally:
        if callable(unreg):
            try:
                unreg(_listener)
            except Exception:
                pass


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
        if not math.isfinite(self.low_fidelity_cost_ratio) or self.low_fidelity_cost_ratio < 0.0:
            raise ValueError(f"low_fidelity_cost_ratio must be finite and >= 0, got {self.low_fidelity_cost_ratio}")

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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulationBudgetLedger":
        return cls(
            train=int(data.get("train", 0)),
            val=int(data.get("val", 0)),
            selection=int(data.get("selection", 0)),
            hpo=int(data.get("hpo", 0)),
            calibration=int(data.get("calibration", 0)),
            ood=int(data.get("ood", 0)),
            sequential=int(data.get("sequential", 0)),
            rejected=int(data.get("rejected", 0)),
            low_fidelity=int(data.get("low_fidelity", 0)),
            low_fidelity_cost_ratio=float(data.get("low_fidelity_cost_ratio", 0.0)),
        )


__all__ = [
    "HardwareProfile",
    "PosteriorCapability",
    "SimulationBudgetLedger",
    "VALID_CAPABILITIES",
    "assert_normalized_posterior_eligible",
    "enforce_capability_output",
    "infer_effective_cpu_cores",
    "method_capability",
    "pin_sbi_threads",
    "resolve_hardware_profile",
    "track_jax_compile_seconds",
]
