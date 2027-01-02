"""GPU-focused SBI & Amortized Bayesian Inference benchmark lane (`gpu-5090`, `gpu-T4`, ...).

Provides:
1. GPU environment & adapter probing (NVIDIA/WSL2/Vulkan/PyTorch CUDA/JAX GPU) with strict
   hardware-profile validation via `apin_eval.sbi_contracts.resolve_hardware_profile`.
2. Per-method isolated peak VRAM telemetry (`GpuMemoryMonitor`: PyTorch CUDA peak allocation,
   JAX device `peak_bytes_in_use`, and optional `nvidia-smi` device-level polling).
3. Locked high-budget GPU benchmark presets (`gpu_smoke`, `gpu_core`, `gpu_sealed`,
   `gpu_frontier_scale`; legacy `*_5090` aliases resolve to the hardware-neutral names while the
   active device is recorded in `hardware_profile` metadata) with automatic `evidence_tier`
   downgrade on CLI overrides.
4. Per-method isolated execution over identical frozen simulation/test banks, preserving strict
   `NormalizedPosterior` vs `PosteriorSampler` capability separation and fail-closed GPU checks.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from apin_eval.contenders.prism_contender import PrismContender
from apin_eval.prism_eval import (
    BayesFlowPeerMethod,
    FrozenBankAbcBaseline,
    OraclePolishedMethodWrapper,
    SbiPeerMethod,
    StructuredFamily,
    _release_method_memory,
    build_prism_frontier_amortized_families,
    build_prism_frontier_sbi_families,
    build_prism_sbi_panel,
    build_shared_simulation_bank,
    build_shared_test_bank,
    evaluate_frozen_banks,
)
from apin_eval.sbi import PriorOnlyNegativeControl
from apin_eval.sbi_contracts import (
    PosteriorCapability,
    method_capability,
    resolve_hardware_profile,
)
from apin_eval.sbi_tracks import (
    EvidenceTier,
    make_discrete_xor_interaction_structured,
    make_nested_hierarchical_normal_structured,
)

# Methods expected to run natively on CPU (or CPU-inference after GPU training) even in a GPU lane.
CPU_ELIGIBLE_METHOD_IDS: frozenset[str] = frozenset(
    {
        "prior_only_control",
        "frozen_bank_abc",
        "prism",
        "prism_raw",
    }
)


@dataclass(frozen=True)
class GpuSbiPreset:
    """Locked GPU SBI benchmark preset specification."""

    name: str
    evidence_tier: EvidenceTier
    families: tuple[StructuredFamily, ...]
    budgets: tuple[int, ...]
    n_eval: int
    n_draws: int
    n_ref_cases: int
    seeds: int
    description: str


@dataclass(frozen=True)
class GpuEnvironmentReport:
    """Detected GPU/Vulkan/WSL2/framework telemetry for an SBI GPU benchmark run."""

    platform: str
    python: str
    wsl2_detected: bool
    dxg_device_present: bool
    nvidia_smi_available: bool
    gpu_name: str | None
    driver_version: str | None
    total_vram_mb: float | None
    cuda_compute_capability: str | None
    torch_cuda_available: bool
    jax_gpu_available: bool
    vulkan_icd_detected: bool
    vulkan_icd_files: tuple[str, ...]
    vulkan_wsl2_dozen_detected: bool
    hardware_used: str
    hardware_profile: str
    sm_120_tf32_advisory: bool
    t4_bf16_advisory: bool
    packages: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["vulkan_icd_files"] = list(self.vulkan_icd_files)
        return d


@dataclass(frozen=True)
class GpuMemorySnapshot:
    """Per-method and process-scoped GPU VRAM telemetry (all values in MiB, or None if unavailable)."""

    peak_vram_torch_allocated_mb: float | None = None
    peak_vram_torch_reserved_mb: float | None = None
    process_cumulative_jax_vram_mb: float | None = None
    nvidia_smi_baseline_mb: float | None = None
    nvidia_smi_peak_mb: float | None = None
    nvidia_smi_delta_mb: float | None = None

    @property
    def peak_vram_mb(self) -> float | None:
        """Best per-method peak VRAM estimate (MiB).

        Uses per-method PyTorch CUDA peak allocation when positive (> 0 MiB); otherwise uses the
        per-method `nvidia-smi` device delta (covering JAX and Rust Vulkan/wgpu contenders without
        being shadowed by an idle 0.0 MiB PyTorch counter or cumulative process-lifetime JAX peaks).
        """
        if (
            self.peak_vram_torch_allocated_mb is not None
            and math.isfinite(self.peak_vram_torch_allocated_mb)
            and self.peak_vram_torch_allocated_mb > 0.0
        ):
            return self.peak_vram_torch_allocated_mb
        if self.nvidia_smi_delta_mb is not None and math.isfinite(self.nvidia_smi_delta_mb):
            return self.nvidia_smi_delta_mb
        return None

    def to_dict(self) -> dict[str, float | None]:
        d = asdict(self)
        d["peak_vram_mb"] = self.peak_vram_mb
        return d


def _select_smi_row(rows: Sequence[list[str]]) -> list[str]:
    """Select the active GPU row, honoring the first numeric index in `CUDA_VISIBLE_DEVICES`."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first_tok = vis.split(",", 1)[0].strip()
        if first_tok.isdigit():
            idx = int(first_tok)
            if 0 <= idx < len(rows):
                return rows[idx]
    return rows[0]


def _is_positive_gpu_hardware(hardware_used: Any) -> bool:
    hw = str(hardware_used or "").strip().lower()
    return hw in {"cuda", "gpu", "rocm", "mps"} or hw.startswith("gpu-")


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in {"n/a", "[n/a]", "none", "unknown"}:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _query_nvidia_smi(
    fields: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout_s: float = 2.0,
) -> list[list[str]] | None:
    exe = shutil.which("nvidia-smi") if runner is subprocess.run else "nvidia-smi"
    if not exe:
        return None
    try:
        proc = runner(
            [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    rows: list[list[str]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts:
            rows.append(parts)
    return rows or None


def _detect_wsl2() -> tuple[bool, bool]:
    dxg = Path("/dev/dxg").exists()
    try:
        proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        if "microsoft" in proc_ver or "wsl" in proc_ver:
            return True, dxg
    except OSError:
        pass
    return dxg or Path("/usr/lib/wsl/lib/libcuda.so").exists(), dxg


def _detect_vulkan_icds() -> tuple[str, ...]:
    icds: list[str] = []
    for root in (
        Path("/usr/share/vulkan/icd.d"),
        Path("/etc/vulkan/icd.d"),
        Path("/usr/local/share/vulkan/icd.d"),
    ):
        if root.is_dir():
            for p in sorted(root.glob("*.json")):
                icds.append(str(p))
    env_icd = os.environ.get("VK_ICD_FILENAMES", "").strip()
    if env_icd:
        for tok in env_icd.split(":"):
            if tok and tok not in icds:
                icds.append(tok)
    return tuple(icds)


def probe_gpu_sbi_environment(
    *,
    hardware_profile_override: str | None = None,
    cpu_cores_pinned: int = 1,
    smi_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> GpuEnvironmentReport:
    """Probe local GPU, Vulkan, WSL2, PyTorch CUDA, and JAX GPU availability without side effects."""
    from importlib.metadata import PackageNotFoundError, version

    packages: dict[str, str | None] = {}
    for pkg in ("bayesflow", "keras", "sbi", "torch", "jax", "numpy", "scipy"):
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            packages[pkg] = None

    wsl2, dxg_present = _detect_wsl2()
    vulkan_icds = _detect_vulkan_icds()
    vulkan_dozen = any("dzn" in p.lower() or "dozen" in p.lower() for p in vulkan_icds)

    smi_rows = _query_nvidia_smi("name,driver_version,memory.total,compute_cap", runner=smi_runner)
    gpu_name: str | None = None
    driver_version: str | None = None
    total_vram_mb: float | None = None
    compute_cap: str | None = None
    if smi_rows:
        row = _select_smi_row(smi_rows)
        gpu_name = row[0] if len(row) > 0 and row[0] else None
        driver_version = row[1] if len(row) > 1 and row[1] else None
        total_vram_mb = _parse_float(row[2]) if len(row) > 2 else None
        compute_cap = row[3] if len(row) > 3 and row[3] and "n/a" not in row[3].lower() else None

    torch_cuda = False
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and packages.get("torch") is not None:
        try:
            torch_mod = importlib.import_module("torch")
        except Exception:
            torch_mod = None
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)):
            try:
                torch_cuda = bool(cuda.is_available())
                if torch_cuda:
                    if not gpu_name and callable(getattr(cuda, "get_device_name", None)):
                        gpu_name = str(cuda.get_device_name(0))
                    if not compute_cap and callable(getattr(cuda, "get_device_capability", None)):
                        maj, min_ = cuda.get_device_capability(0)
                        compute_cap = f"{maj}.{min_}"
            except Exception:
                torch_cuda = False

    jax_gpu = False
    jax_mod = sys.modules.get("jax")
    prev_xla_prealloc: str | None = None
    injected_xla_prealloc = False
    if jax_mod is None and packages.get("jax") is not None:
        prev_xla_prealloc = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
        if prev_xla_prealloc is None:
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            injected_xla_prealloc = True
    try:
        if jax_mod is None and packages.get("jax") is not None:
            try:
                jax_mod = importlib.import_module("jax")
            except Exception:
                jax_mod = None
        if jax_mod is not None:
            try:
                jax_gpu = jax_mod.default_backend() == "gpu"
                if jax_gpu and not gpu_name:
                    devs = jax_mod.devices("gpu")
                    if devs:
                        gpu_name = str(getattr(devs[0], "device_kind", "")) or None
            except Exception:
                jax_gpu = False
    finally:
        if injected_xla_prealloc:
            if prev_xla_prealloc is None:
                os.environ.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
            else:
                os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = prev_xla_prealloc

    has_gpu = bool(smi_rows or torch_cuda or jax_gpu)
    hardware_used = "cuda" if has_gpu else "cpu"
    hw_profile = resolve_hardware_profile(
        hardware_used,
        cpu_cores_pinned=cpu_cores_pinned,
        gpu_name=gpu_name,
        override=hardware_profile_override,
    )

    cap_str = (compute_cap or "").strip()
    name_low = (gpu_name or "").lower()
    sm_120_advisory = cap_str.startswith("12.") or "5090" in name_low or "blackwell" in name_low
    t4_bf16_advisory = cap_str == "7.5" or hw_profile == "gpu-T4"

    return GpuEnvironmentReport(
        platform=platform.platform(),
        python=platform.python_version(),
        wsl2_detected=wsl2,
        dxg_device_present=dxg_present,
        nvidia_smi_available=smi_rows is not None,
        gpu_name=gpu_name,
        driver_version=driver_version,
        total_vram_mb=total_vram_mb,
        cuda_compute_capability=compute_cap,
        torch_cuda_available=torch_cuda,
        jax_gpu_available=jax_gpu,
        vulkan_icd_detected=bool(vulkan_icds),
        vulkan_icd_files=vulkan_icds,
        vulkan_wsl2_dozen_detected=vulkan_dozen,
        hardware_used=hardware_used,
        hardware_profile=hw_profile,
        sm_120_tf32_advisory=sm_120_advisory,
        t4_bf16_advisory=t4_bf16_advisory,
        packages=packages,
    )


class GpuMemoryMonitor:
    """Context manager measuring per-method peak VRAM across PyTorch, JAX, and `nvidia-smi`."""

    def __init__(
        self,
        *,
        poll_interval_s: float = 0.25,
        enable_nvidia_smi_poll: bool = True,
        smi_query_fn: Callable[[], float | None] | None = None,
    ) -> None:
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.enable_nvidia_smi_poll = bool(enable_nvidia_smi_poll)
        self._smi_query_fn = smi_query_fn or self._default_smi_used_mb
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._baseline_mb: float | None = None
        self._peak_smi_mb: float | None = None
        self.snapshot: GpuMemorySnapshot = GpuMemorySnapshot()

    @staticmethod
    def _default_smi_used_mb() -> float | None:
        rows = _query_nvidia_smi("memory.used", timeout_s=1.0)
        if not rows:
            return None
        row = _select_smi_row(rows)
        return _parse_float(row[0]) if row else None

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            val = self._smi_query_fn()
            if val is not None and math.isfinite(val):
                with self._lock:
                    if not self._stop.is_set() and (
                        self._peak_smi_mb is None or val > self._peak_smi_mb
                    ):
                        self._peak_smi_mb = val

    def __enter__(self) -> GpuMemoryMonitor:
        torch_mod = sys.modules.get("torch")
        if (
            torch_mod is not None
            and getattr(torch_mod, "cuda", None) is not None
            and torch_mod.cuda.is_available()
        ):
            try:
                torch_mod.cuda.synchronize()
                torch_mod.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        if self.enable_nvidia_smi_poll:
            base = self._smi_query_fn()
            if base is not None and math.isfinite(base):
                self._baseline_mb = base
                self._peak_smi_mb = base
                self._stop.clear()
                self._thread = threading.Thread(target=self._poll_loop, daemon=True)
                self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(1.0, 2.0 * self.poll_interval_s))
            self._thread = None
            final_val = self._smi_query_fn()
            if final_val is not None and math.isfinite(final_val):
                with self._lock:
                    if self._peak_smi_mb is None or final_val > self._peak_smi_mb:
                        self._peak_smi_mb = final_val

        with self._lock:
            baseline_mb = self._baseline_mb
            peak_smi_mb = self._peak_smi_mb

        torch_alloc_mb: float | None = None
        torch_res_mb: float | None = None
        torch_mod = sys.modules.get("torch")
        if (
            torch_mod is not None
            and getattr(torch_mod, "cuda", None) is not None
            and torch_mod.cuda.is_available()
        ):
            try:
                torch_mod.cuda.synchronize()
                torch_alloc_mb = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                torch_res_mb = float(torch_mod.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            except Exception:
                pass

        jax_peak_mb: float | None = None
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None:
            try:
                if jax_mod.default_backend() == "gpu":
                    devs = jax_mod.devices("gpu")
                    if devs and hasattr(devs[0], "memory_stats"):
                        stats = devs[0].memory_stats()
                        if isinstance(stats, Mapping):
                            peak_b = stats.get("peak_bytes_in_use")
                            if peak_b is not None and math.isfinite(float(peak_b)):
                                jax_peak_mb = float(peak_b) / (1024.0 * 1024.0)
            except Exception:
                pass

        delta_mb: float | None = None
        if baseline_mb is not None and peak_smi_mb is not None:
            delta_mb = max(0.0, peak_smi_mb - baseline_mb)

        self.snapshot = GpuMemorySnapshot(
            peak_vram_torch_allocated_mb=torch_alloc_mb,
            peak_vram_torch_reserved_mb=torch_res_mb,
            process_cumulative_jax_vram_mb=jax_peak_mb,
            nvidia_smi_baseline_mb=baseline_mb,
            nvidia_smi_peak_mb=peak_smi_mb,
            nvidia_smi_delta_mb=delta_mb,
        )


GPU_SBI_PRESET_NAMES: tuple[str, ...] = (
    "gpu_smoke",
    "gpu_core",
    "gpu_sealed",
    "gpu_frontier_scale",
)

GPU_SBI_PRESET_ALIASES: dict[str, str] = {
    "gpu_core_5090": "gpu_core",
    "gpu_sealed_5090": "gpu_sealed",
}


def build_gpu_sbi_preset(name: str) -> GpuSbiPreset:
    """Return a locked hardware-neutral GPU SBI benchmark preset.

    Canonical preset names are `gpu_smoke`, `gpu_core`, `gpu_sealed`, and
    `gpu_frontier_scale`. Legacy `gpu_core_5090` and `gpu_sealed_5090` aliases
    resolve to `gpu_core` and `gpu_sealed`, with the actual GPU recorded in
    `hardware_profile` metadata.
    """
    canonical = GPU_SBI_PRESET_ALIASES.get(name, name)
    dev_by_id = {sf.family_id: sf for sf in build_prism_sbi_panel(split="dev")}
    frontier_by_id = {
        sf.family_id: sf
        for sf in (*build_prism_frontier_sbi_families(), *build_prism_frontier_amortized_families())
    }
    nested_task = make_nested_hierarchical_normal_structured()
    xor_task = make_discrete_xor_interaction_structured()

    if canonical == "gpu_smoke":
        return GpuSbiPreset(
            name="gpu_smoke",
            evidence_tier="fast_dev",
            families=(dev_by_id["slcp"], dev_by_id["ddm_varn"]),
            budgets=(2000,),
            n_eval=16,
            n_draws=256,
            n_ref_cases=6,
            seeds=1,
            description="Fast 2-task GPU lane sanity check (slcp + ddm_varn at N=2k).",
        )
    if canonical == "gpu_core":
        return GpuSbiPreset(
            name="gpu_core",
            evidence_tier="dev_regression",
            families=(
                dev_by_id["ddm_varn"],
                dev_by_id["slcp"],
                dev_by_id["slcp_distractors"],
                xor_task,
                nested_task,
                frontier_by_id["frontier_hierarchical_ddm_24d"],
                frontier_by_id["frontier_damped_spectral_24d"],
            ),
            budgets=(10000, 20000, 50000),
            n_eval=40,
            n_draws=512,
            n_ref_cases=10,
            seeds=3,
            description="High-budget (10k-50k) GPU core comparison across signature set, multimodal, hierarchical, and spectral tasks.",
        )
    if canonical == "gpu_sealed":
        return GpuSbiPreset(
            name="gpu_sealed",
            evidence_tier="sealed_promotion",
            families=tuple(build_prism_sbi_panel(split="holdout")),
            budgets=(10000, 20000, 50000),
            n_eval=40,
            n_draws=512,
            n_ref_cases=10,
            seeds=3,
            description="Sealed holdout GPU promotion panel (5 holdout families, N=10k-50k, 3 seeds).",
        )
    if canonical == "gpu_frontier_scale":
        return GpuSbiPreset(
            name="gpu_frontier_scale",
            evidence_tier="scale_stress",
            families=(
                nested_task,
                frontier_by_id["frontier_hierarchical_ddm_24d"],
                frontier_by_id["frontier_damped_spectral_24d"],
                frontier_by_id["frontier_porous_darcy_32d"],
                frontier_by_id["frontier_ill_posed_inverse_64d"],
            ),
            budgets=(10000, 50000),
            n_eval=40,
            n_draws=512,
            n_ref_cases=10,
            seeds=2,
            description="High-dimensional (24D-64D) frontier GPU scaling panel.",
        )
    raise ValueError(
        f"unknown GPU SBI preset {name!r}; expected one of: "
        f"{', '.join(GPU_SBI_PRESET_NAMES)}"
    )


def build_gpu_sbi_methods(
    selection: str,
    *,
    has_oracle: bool = False,
    cpu_threads: int = 1,
    hardware_profile: str | None = None,
    sbi_device: str | None = None,
) -> list[Any]:
    """Build GPU SBI contender roster preserving NormalizedPosterior vs PosteriorSampler tags."""
    cpu_prof = hardware_profile if (hardware_profile and hardware_profile.startswith("cpu-")) else None
    peer_prof = hardware_profile

    core: list[Any] = [
        PriorOnlyNegativeControl(),
        FrozenBankAbcBaseline(),
        PrismContender(
            polish_with_oracle=has_oracle,
            cpu_cores_pinned=cpu_threads,
            hardware_profile=cpu_prof,
        ),
    ]
    if has_oracle:
        raw = PrismContender(
            polish_with_oracle=False,
            cpu_cores_pinned=cpu_threads,
            hardware_profile=cpu_prof,
        )
        raw.method_id = "prism_raw"
        core.append(raw)

    peer_kw = {"cpu_cores_pinned": cpu_threads, "hardware_profile": peer_prof}
    peers: list[Any] = [
        *(BayesFlowPeerMethod(architecture=k, **peer_kw) for k in BayesFlowPeerMethod.architectures),
        *(
            SbiPeerMethod(method_kind=k, device=sbi_device, **peer_kw)
            for k in ("npe", "fmpe", "npse", "simformer")
        ),
    ]
    methods = core + peers
    if has_oracle:
        methods.extend(
            OraclePolishedMethodWrapper(m)
            for m in peers
            if m.method_id in {"bf_coupling_affine", "bf_coupling_spline", "sbi_npe_nsf"}
        )

    if selection == "all":
        return methods
    if selection == "gpu_flagship":
        wanted = {
            "prior_only_control",
            "prism",
            "bf_coupling_affine",
            "bf_coupling_spline",
            "bf_flow_matching",
            "bf_meanflow",
            "sbi_npe_nsf",
            "sbi_fmpe",
        }
        return [m for m in methods if m.method_id in wanted]
    if selection == "fast_core":
        return core
    wanted = {tok.strip() for tok in selection.split(",") if tok.strip()}
    known = {m.method_id for m in methods}
    unknown = sorted(wanted - known)
    if unknown:
        raise ValueError(f"unknown GPU SBI methods: {unknown}")
    return [m for m in methods if m.method_id in wanted]


def run_gpu_sbi_benchmark(
    preset: GpuSbiPreset,
    *,
    methods_factory: Callable[[StructuredFamily], Sequence[Any]],
    budgets: Sequence[int] | None = None,
    seeds: int | None = None,
    base_seed: int = 20261231,
    n_eval: int | None = None,
    n_draws: int | None = None,
    n_ref_cases: int | None = None,
    require_gpu: bool = True,
    clear_jax_caches: bool = True,
    enable_nvidia_smi_poll: bool = True,
    preset_overridden: bool = False,
    env_report: GpuEnvironmentReport | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute a GPU SBI benchmark with per-method VRAM isolation and strict GPU enforcement."""
    env = env_report or probe_gpu_sbi_environment()
    if require_gpu and env.hardware_used == "cpu":
        raise RuntimeError(
            "require_gpu=True but no GPU runtime was detected "
            "(pass allow_cpu_smoke / require_gpu=False only for CPU CI smoke tests)"
        )

    overridden = bool(preset_overridden) or any(
        x is not None for x in (budgets, seeds, n_eval, n_draws, n_ref_cases)
    )
    eff_budgets = tuple(dict.fromkeys(int(b) for b in (budgets if budgets is not None else preset.budgets)))
    eff_seeds = int(seeds if seeds is not None else preset.seeds)
    eff_n_eval = int(n_eval if n_eval is not None else preset.n_eval)
    eff_n_draws = int(n_draws if n_draws is not None else preset.n_draws)
    eff_n_ref = int(n_ref_cases if n_ref_cases is not None else preset.n_ref_cases)
    evidence_tier: EvidenceTier = "custom_override" if overridden else preset.evidence_tier

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for seed_idx in range(eff_seeds):
        seed = int(base_seed + seed_idx)
        for budget in eff_budgets:
            for sf in preset.families:
                t_bank0 = time.perf_counter()
                bank = build_shared_simulation_bank(sf, budget, seed=seed)
                t_sim_bank_s = time.perf_counter() - t_bank0

                t_test0 = time.perf_counter()
                test = build_shared_test_bank(
                    sf,
                    eff_n_eval,
                    eff_n_draws,
                    seed=seed + 100_000,
                    n_ref_cases=eff_n_ref,
                )
                t_sim_test_s = time.perf_counter() - t_test0

                selected_methods = list(methods_factory(sf))
                for method in selected_methods:
                    _release_method_memory(clear_jax_compilations=clear_jax_caches)
                    method_rows: list[dict[str, Any]] = []
                    method_errs: list[dict[str, Any]] = []

                    def _capture_err(mid: str, scen: str, exc: Exception, **details: Any) -> None:
                        custom_status = getattr(exc, "status", None)
                        err_rec = {
                            "method_id": mid,
                            "family_id": sf.family_id,
                            "scenario": scen,
                            "seed": seed,
                            "n_sim": budget,
                            "status": custom_status if custom_status is not None else f"error:{type(exc).__name__}: {exc}",
                            "phase": details.get("phase"),
                            "elapsed_s": details.get("elapsed_s"),
                            "hardware_used": details.get("hardware_used", "unknown"),
                        }
                        if custom_status is not None:
                            err_rec["error_detail"] = str(exc)
                        method_errs.append(err_rec)

                    with GpuMemoryMonitor(enable_nvidia_smi_poll=enable_nvidia_smi_poll) as mem:
                        _reports, res_rows = evaluate_frozen_banks(
                            sf,
                            [method],
                            bank,
                            [test],
                            n_draws=eff_n_draws,
                            seed=seed,
                            on_error=_capture_err,
                            clear_jax_compilations=clear_jax_caches,
                        )

                    vram = mem.snapshot.to_dict()
                    for r in res_rows:
                        rec = asdict(r)
                        if (
                            require_gpu
                            and rec["method_id"] not in CPU_ELIGIBLE_METHOD_IDS
                            and not _is_positive_gpu_hardware(rec.get("hardware_used"))
                        ):
                            raise RuntimeError(
                                f"method {rec['method_id']!r} lacked positive GPU execution evidence "
                                f"(hardware_used={rec.get('hardware_used')!r}) under require_gpu=True "
                                f"on family {sf.family_id!r}"
                            )
                        rec["t_sim_bank_s"] = t_sim_bank_s
                        rec["t_sim_test_s"] = t_sim_test_s
                        rec["vram"] = vram
                        rec["peak_vram_mb"] = vram["peak_vram_mb"]
                        rec["peak_rss_mb"] = (
                            rec.get("method_peak_rss_mb")
                            if rec.get("method_peak_rss_mb") is not None
                            else rec.get("process_peak_rss_mb")
                        )
                        rec["compile_s"] = rec.get("t_jit_infer_s")
                        rec["adapter_name"] = env.gpu_name if rec.get("hardware_used") != "cpu" else "cpu"
                        rec["driver_info"] = env.driver_version if rec.get("hardware_used") != "cpu" else None
                        rec["precision_mode"] = (
                            "f64_cpu"
                            if rec.get("hardware_used") == "cpu"
                            else ("f32_gpu" if rec["method_id"] not in CPU_ELIGIBLE_METHOD_IDS else "f64_cpu")
                        )
                        rec["declared_capability"] = method_capability(
                            method, has_oracle=sf.base.has_log_density
                        )
                        method_rows.append(rec)

                    for rec in method_rows:
                        rows.append(rec)
                        if on_row is not None:
                            on_row(rec)
                    for err_rec in method_errs:
                        err_rec["vram"] = vram
                        errors.append(err_rec)
                        if on_row is not None:
                            on_row(err_rec)

                    _release_method_memory(clear_jax_compilations=clear_jax_caches)

    return {
        "schema_version": "prism.sbi_gpu_lane.v1",
        "preset": preset.name,
        "hardware_profile": env.hardware_profile,
        "evidence_tier": evidence_tier,
        "preset_overridden": overridden,
        "environment": env.to_dict(),
        "config": {
            "budgets": list(eff_budgets),
            "seeds": eff_seeds,
            "base_seed": base_seed,
            "n_eval": eff_n_eval,
            "n_draws": eff_n_draws,
            "n_ref_cases": eff_n_ref,
            "require_gpu": require_gpu,
            "clear_jax_caches": clear_jax_caches,
        },
        "generated_at_epoch": time.time(),
        "rows": rows,
        "errors": errors,
        "summary": summarize_gpu_sbi_results(rows),
    }


def summarize_gpu_sbi_results(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize GPU SBI rows with strict separation between NormalizedPosterior and PosteriorSampler."""
    by_cap: dict[str, list[Mapping[str, Any]]] = {
        "normalized_posterior": [],
        "posterior_sampler": [],
    }
    for r in rows:
        cap = r.get("capability")
        if cap == "normalized_posterior":
            by_cap["normalized_posterior"].append(r)
        elif cap == "posterior_sampler":
            by_cap["posterior_sampler"].append(r)

    def _agg(bucket: Sequence[Mapping[str, Any]], *, include_log_q: bool) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, int, str, str], list[Mapping[str, Any]]] = {}
        for r in bucket:
            key = (
                str(r["family_id"]),
                int(r["n_sim"]),
                str(r.get("hardware_profile") or r.get("hardware_used") or "unknown"),
                str(r["method_id"]),
            )
            grouped.setdefault(key, []).append(r)

        def _mean_finite(
            items: Sequence[Mapping[str, Any]], *field_names: str
        ) -> float | None:
            vals: list[float] = []
            for x in items:
                val: float | None = None
                for fname in field_names:
                    raw = x.get(fname)
                    if raw is not None:
                        fval = float(raw)
                        if math.isfinite(fval):
                            val = fval
                            break
                if val is not None:
                    vals.append(val)
            return (sum(vals) / len(vals)) if vals else None

        out: list[dict[str, Any]] = []
        for (fam, n_sim, hw_prof, mid), grp in sorted(grouped.items()):
            train_s = _mean_finite(grp, "train_wall_s", "t_train_s")
            entry: dict[str, Any] = {
                "family_id": fam,
                "n_sim": n_sim,
                "hardware_profile": hw_prof,
                "method_id": mid,
                "n_runs": len(grp),
                "mean_energy_score": _mean_finite(grp, "mean_energy_score"),
                "es_skill": _mean_finite(grp, "es_skill"),
                "ref_mlp_c2st_mean": _mean_finite(grp, "ref_mlp_c2st_mean"),
                "tarp_ks_p": _mean_finite(grp, "tarp_ks_p"),
                "train_wall_s": train_s,
                "t_train_s": train_s,
                "t_jit_infer_s": _mean_finite(grp, "t_jit_infer_s"),
                "batch_infer_ms_per_obs": _mean_finite(grp, "batch_infer_ms_per_obs"),
                "single_obs_b1_ms": _mean_finite(grp, "single_obs_b1_ms"),
                "total_wall_k1000_s": _mean_finite(grp, "total_wall_k1000_s"),
                "peak_vram_mb": _mean_finite(grp, "peak_vram_mb"),
                "artifact_bytes": _mean_finite(grp, "artifact_bytes"),
            }
            if include_log_q:
                entry["mean_heldout_log_q"] = _mean_finite(grp, "mean_heldout_log_q")
            else:
                entry["mean_heldout_log_q"] = None
            out.append(entry)
        return out

    return {
        "normalized_posterior": _agg(by_cap["normalized_posterior"], include_log_q=True),
        "posterior_sampler": _agg(by_cap["posterior_sampler"], include_log_q=False),
    }


def write_gpu_sbi_report(payload: Mapping[str, Any], output_path: str | Path) -> Path:
    """Atomically serialize a GPU SBI benchmark report with strict `allow_nan=False`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out.parent,
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
        os.replace(tmp_path, out)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out
