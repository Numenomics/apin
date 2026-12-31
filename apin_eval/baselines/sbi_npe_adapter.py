"""Protocol-tagged `sbi` (PyTorch NPE / FMPE / NPSE / Simformer) peer baseline adapter.

Unified with `apin_eval.prism_eval.SbiPeerMethod` and `apin_eval.sbi_contracts`:
- Supports `npe`, `fmpe`, `npse`, and `simformer`.
- Enforces `NormalizedPosterior` (`npe`) vs `PosteriorSampler` (`fmpe`/`npse`/`simformer`).
- Enforces CPU thread pinning (`torch.set_num_threads` + BLAS env) and honest hardware profiles.
- Records `train_budget_s` compliance (pre-train check; `sbi.train` lacks a mid-epoch
  wall-clock callback) and emits a `SimulationBudgetLedger`.
"""

from __future__ import annotations

import importlib
import inspect
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..sbi import (
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    RepeatedInferenceOutput,
    RepeatedMethod,
)
from ..sbi_contracts import (
    PosteriorCapability,
    SimulationBudgetLedger,
    pin_sbi_threads,
    resolve_hardware_profile,
)
from . import BaselineProtocolMetadata, TimingPolicy

SBIMethodKind = Literal["npe", "fmpe", "npse", "simformer"]


class SBIUnavailableError(RuntimeError):
    """Raised when `sbi` or `torch` is not installed in the current Python environment."""


def is_sbi_available() -> bool:
    """Return True if both `sbi` and `torch` can be imported in this environment."""
    try:
        importlib.import_module("torch")
        importlib.import_module("sbi")
        return True
    except Exception:
        return False


def _import_sbi_and_torch() -> tuple[Any, Any]:
    try:
        torch = importlib.import_module("torch")
        sbi = importlib.import_module("sbi")
        return sbi, torch
    except ImportError as exc:
        raise SBIUnavailableError(
            "optional peer baseline `sbi` (and `torch`) is not installed; install with `pip install sbi torch`"
        ) from exc


@dataclass(frozen=True)
class SBINPEInferenceResult:
    """Metered posterior draws and protocol metadata for one `sbi` observation."""

    draws: np.ndarray
    infer_wall_s: float
    protocol: BaselineProtocolMetadata

    def to_inference_output(self) -> RepeatedInferenceOutput:
        return RepeatedInferenceOutput(draws=self.draws, log_weights=None, log_q_fn=None)


class SBINPEBaselineAdapter:
    """Metered two-phase `sbi` (PyTorch NPE / FMPE / NPSE / Simformer) adapter."""

    def __init__(
        self,
        *,
        method_kind: SBIMethodKind = "npe",
        density_estimator: str = "nsf",
        method_id: str | None = None,
        max_num_epochs: int | None = None,
        training_batch_size: int = 200,
        device: str | None = None,
        hardware_profile: str | None = None,
        timing_policy: TimingPolicy = "cold",
        cpu_cores_pinned: int = 1,
        sbi_module: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        if method_kind not in ("npe", "fmpe", "npse", "simformer"):
            raise ValueError(f"method_kind must be 'npe', 'fmpe', 'npse', or 'simformer', got {method_kind!r}")
        self.method_kind: SBIMethodKind = method_kind
        self.density_estimator = str(density_estimator)
        self.method_id = method_id or (
            f"sbi_{method_kind}_{density_estimator}" if method_kind == "npe" else f"sbi_{method_kind}"
        )
        self.max_num_epochs = max(1, int(max_num_epochs)) if max_num_epochs is not None else None
        self.training_batch_size = max(16, int(training_batch_size))
        self.device = device
        self.hardware_profile = hardware_profile
        self.timing_policy: TimingPolicy = timing_policy
        self.cpu_cores_pinned = max(1, int(cpu_cores_pinned))
        self._sbi_module = sbi_module
        self._torch_module = torch_module
        self.capability: PosteriorCapability = (
            "normalized_posterior" if method_kind == "npe" else "posterior_sampler"
        )

    def _build_protocol(
        self,
        *,
        package_version: str,
        backend: str,
        hardware_profile: str,
        n_sim: int,
        train_wall_s: float,
        train_budget_s: float,
        infer_wall_s: float | None = None,
    ) -> BaselineProtocolMetadata:
        extra: list[tuple[str, str]] = [
            ("backend", backend),
            ("method_kind", self.method_kind),
            ("capability", self.capability),
            ("density_estimator", self.density_estimator),
            ("n_sim", str(int(n_sim))),
            ("train_wall_s", f"{float(train_wall_s):.6f}"),
            ("train_budget_s", f"{float(train_budget_s):.6f}"),
            ("within_train_budget", str(train_wall_s <= train_budget_s).lower()),
        ]
        if infer_wall_s is not None:
            extra.append(("infer_wall_s", f"{float(infer_wall_s):.6f}"))
        return BaselineProtocolMetadata(
            adapter="sbi",
            access_contract="simulator",
            timing_policy=self.timing_policy,
            package_version=package_version,
            git_sha=None,
            cpu_cores_pinned=self.cpu_cores_pinned,
            hardware_profile=hardware_profile,
            parent_clock_used=True,
            extra=tuple(extra),
        )

    def _resolve_inference_cls(self, sbi: Any) -> Any:
        inf_mod = getattr(sbi, "inference", None)
        if inf_mod is None:
            inf_mod = importlib.import_module("sbi.inference")
        if self.method_kind == "simformer":
            cls = getattr(inf_mod, "FlowMatchingSimformer", None) or getattr(inf_mod, "Simformer", None)
            if cls is None:
                raise RuntimeError("sbi.inference.Simformer / FlowMatchingSimformer is unavailable")
            return cls
        if self.method_kind == "fmpe":
            cls = getattr(inf_mod, "FMPE", None)
            if cls is None:
                raise RuntimeError("sbi.inference.FMPE is not available in this `sbi` version")
            return cls
        if self.method_kind == "npse":
            cls = getattr(inf_mod, "NPSE", None)
            if cls is None:
                raise RuntimeError("sbi.inference.NPSE is not available in this `sbi` version")
            return cls
        cls = getattr(inf_mod, "NPE", None) or getattr(inf_mod, "SNPE", None)
        if cls is None:
            raise RuntimeError("sbi.inference.NPE / SNPE is not available in this `sbi` version")
        return cls

    def train(
        self,
        family: GenerativeFamily,
        train_budget_s: float,
        n_sim: int,
        rng: np.random.Generator,
    ) -> FrozenArtifact:
        """Simulate `n_sim` pairs and train `sbi` under the parent wall clock."""
        if train_budget_s <= 0 or not np.isfinite(train_budget_s):
            raise ValueError(f"train_budget_s must be positive finite, got {train_budget_s}")
        if n_sim < 64:
            raise ValueError(f"n_sim must be >= 64, got {n_sim}")

        t0 = time.perf_counter()
        if self._sbi_module is not None and self._torch_module is not None:
            sbi, torch = self._sbi_module, self._torch_module
        else:
            sbi, torch = _import_sbi_and_torch()

        pkg_ver = str(getattr(sbi, "__version__", "unknown"))
        if self.device is not None:
            dev = self.device
        else:
            cuda_mod = getattr(torch, "cuda", None)
            has_cuda = bool(
                cuda_mod is not None
                and callable(getattr(cuda_mod, "is_available", None))
                and cuda_mod.is_available()
            )
            dev = "cuda" if has_cuda else "cpu"
        hw_used = "cuda" if dev.startswith("cuda") else "cpu"
        if hw_used == "cpu":
            pin_sbi_threads(self.cpu_cores_pinned, set_xla=False, set_torch=False)
            set_thr = getattr(torch, "set_num_threads", None)
            if callable(set_thr):
                set_thr(self.cpu_cores_pinned)
        hw_profile = (
            self.hardware_profile
            if (self.hardware_profile is not None and self._sbi_module is not None)
            else resolve_hardware_profile(
                hw_used, cpu_cores_pinned=self.cpu_cores_pinned, override=self.hardware_profile
            )
        )
        backend = f"torch:{dev}"

        thetas = np.asarray(family.sample_prior(int(n_sim), rng), dtype=np.float32)
        ys = np.asarray(family.simulate(thetas, rng), dtype=np.float32)

        inf_cls = self._resolve_inference_cls(sbi)
        init_kwargs: dict[str, Any] = {"device": dev}
        if self.method_kind == "npe":
            init_kwargs["density_estimator"] = self.density_estimator
        elif self.method_kind == "simformer":
            d = int(family.theta_dim)
            init_kwargs["posterior_latent_idx"] = list(range(d))
            init_kwargs["posterior_observed_idx"] = list(range(d, d + int(family.obs_dim)))
        inference = inf_cls(**init_kwargs)

        th_t = torch.as_tensor(thetas, dtype=torch.float32)
        y_t = torch.as_tensor(ys, dtype=torch.float32)
        if self.method_kind == "simformer":
            joint = np.column_stack((thetas, ys))
            inference = inference.append_simulations(torch.as_tensor(joint, dtype=torch.float32))
        else:
            inference = inference.append_simulations(th_t, y_t)

        train_kw: dict[str, Any] = {
            "training_batch_size": min(self.training_batch_size, int(n_sim)),
            "show_train_summary": False,
        }
        if self.max_num_epochs is not None:
            train_kw["max_num_epochs"] = self.max_num_epochs
        # Honor `train_budget_s` via `max_num_epochs` cap when `sbi.train` accepts `max_num_epochs`
        # and remaining wall budget is already tight after simulation.
        remaining_s = float(train_budget_s) - (time.perf_counter() - t0)
        if remaining_s <= 0.0:
            train_kw["max_num_epochs"] = 1
        try:
            train_params = inspect.signature(inference.train).parameters
            if not any(p.kind == p.VAR_KEYWORD for p in train_params.values()):
                train_kw = {k: v for k, v in train_kw.items() if k in train_params}
        except (TypeError, ValueError):
            pass

        density_estimator = inference.train(**train_kw)
        posterior = inference.build_posterior(density_estimator)
        train_wall_s = time.perf_counter() - t0

        n_val = max(1, int(round(0.1 * int(n_sim))))
        ledger = SimulationBudgetLedger(train=max(0, int(n_sim) - n_val), val=min(n_val, int(n_sim)))
        protocol = self._build_protocol(
            package_version=pkg_ver,
            backend=backend,
            hardware_profile=hw_profile,
            n_sim=int(n_sim),
            train_wall_s=train_wall_s,
            train_budget_s=float(train_budget_s),
        )
        return FrozenArtifact(
            method_id=self.method_id,
            family_id=family.family_id,
            provenance="trained_under_meter",
            train_wall_seconds=float(train_wall_s),
            train_simulations=int(n_sim),
            payload={
                "posterior": posterior,
                "torch": torch,
                "protocol": protocol,
                "package_version": pkg_ver,
                "backend": backend,
                "hardware_used": hw_used,
                "hardware_profile": hw_profile,
                "cpu_cores_pinned": self.cpu_cores_pinned,
                "budget_ledger": ledger.to_dict(),
                "n_sim": int(n_sim),
                "train_wall_s": float(train_wall_s),
                "train_budget_s": float(train_budget_s),
                "theta_dim": int(family.theta_dim),
            },
        )

    def infer(
        self,
        artifact: FrozenArtifact,
        y_obs: np.ndarray,
        n_draws: int,
        rng: np.random.Generator,
    ) -> SBINPEInferenceResult:
        """Sample `n_draws` posterior draws for one observation `y_obs`, metering `T_infer`."""
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1, got {n_draws}")
        payload = artifact.payload
        posterior = payload["posterior"]
        torch = payload["torch"]
        theta_dim = int(payload["theta_dim"])
        x_t = torch.as_tensor(np.asarray(y_obs, dtype=np.float32), dtype=torch.float32)

        t0 = time.perf_counter()
        raw = posterior.sample((int(n_draws),), x=x_t, show_progress_bars=False)
        infer_wall_s = time.perf_counter() - t0

        if hasattr(raw, "detach"):
            draws = np.asarray(raw.detach().cpu().numpy(), dtype=np.float64)
        else:
            draws = np.asarray(raw, dtype=np.float64)
        draws = draws.reshape(int(n_draws), theta_dim)

        protocol = self._build_protocol(
            package_version=str(payload["package_version"]),
            backend=str(payload["backend"]),
            hardware_profile=str(payload["hardware_profile"]),
            n_sim=int(payload["n_sim"]),
            train_wall_s=float(payload["train_wall_s"]),
            train_budget_s=float(payload.get("train_budget_s", 120.0)),
            infer_wall_s=infer_wall_s,
        )
        return SBINPEInferenceResult(draws=draws, infer_wall_s=float(infer_wall_s), protocol=protocol)

    def as_repeated_method(self, *, train_budget_s: float = 120.0) -> RepeatedMethod:
        """Return a `RepeatedMethod`-compatible wrapper for `evaluate_sbi_family`."""
        adapter = self

        class _WrappedSBIMethod:
            method_id = adapter.method_id
            capability = adapter.capability

            def train(
                self,
                family: GenerativeFamily,
                train_budget: int,
                rng: np.random.Generator,
            ) -> tuple[Any, int]:
                art = adapter.train(family, train_budget_s=train_budget_s, n_sim=int(train_budget), rng=rng)
                return art.payload, art.train_simulations

            def infer(
                self,
                artifact: FrozenArtifact,
                family: GenerativeFamily,
                y_obs: np.ndarray,
                oracle: ObservationOracle | None,
                infer_budget: int,
                rng: np.random.Generator,
            ) -> RepeatedInferenceOutput:
                n_draws = max(64, min(int(infer_budget), 512))
                res = adapter.infer(artifact, y_obs, n_draws=n_draws, rng=rng)
                return res.to_inference_output()

        return _WrappedSBIMethod()


__all__ = [
    "SBINPEBaselineAdapter",
    "SBINPEInferenceResult",
    "SBIMethodKind",
    "SBIUnavailableError",
    "is_sbi_available",
]
