"""Protocol-tagged BayesFlow 2.x peer baseline adapter (Keras 3 + JAX backend).

Unified with `apin_eval.prism_eval.BayesFlowPeerMethod` and `apin_eval.sbi_contracts`:
- Supports all 6 BayesFlow 2.1 architectures (`coupling_flow`/`coupling_affine`,
  `coupling_spline`, `flow_matching`, `diffusion`, `consistency`, `meanflow`).
- Enforces strict `NormalizedPosterior` (coupling flows) vs `PosteriorSampler`
  (free-form / few-step generators, including non-invertible MeanFlow) capability separation.
- Uses 90/10 validation split + architecture-fair early stopping (higher patience & warmup
  epochs for noisy 1-draw MC free-form/consistency losses).
- Separates one-time XLA JIT warmup (`t_jit_infer_s`) from steady-state `infer_wall_s`.
- Enforces honest hardware profile resolution + CPU thread pinning + `SimulationBudgetLedger`.
"""

from __future__ import annotations

import importlib
import inspect
import os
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

BayesFlowArchitecture = Literal[
    "coupling_flow",
    "coupling_affine",
    "coupling_spline",
    "flow_matching",
    "diffusion",
    "consistency",
    "meanflow",
]

_NORMALIZED_ARCHS = frozenset({"coupling_flow", "coupling_affine", "coupling_spline"})
_ARCH_CLASS_MAP: dict[str, str] = {
    "coupling_flow": "CouplingFlow",
    "coupling_affine": "CouplingFlow",
    "coupling_spline": "CouplingFlow",
    "flow_matching": "FlowMatching",
    "diffusion": "DiffusionModel",
    "consistency": "StableConsistencyModel",
    "meanflow": "MeanFlow",
}


class BayesFlowUnavailableError(RuntimeError):
    """Raised when `bayesflow` (2.0+) is not installed in the current Python environment."""


def is_bayesflow_available() -> bool:
    """Return True if `bayesflow` can be imported in this environment."""
    try:
        os.environ.setdefault("KERAS_BACKEND", "jax")
        importlib.import_module("bayesflow")
        return True
    except Exception:
        return False


def _import_bayesflow() -> Any:
    os.environ.setdefault("KERAS_BACKEND", "jax")
    try:
        return importlib.import_module("bayesflow")
    except ImportError as exc:
        raise BayesFlowUnavailableError(
            "optional peer baseline `bayesflow` is not installed; install with `pip install bayesflow keras jax`"
        ) from exc


def _detect_keras_backend() -> str:
    try:
        keras = importlib.import_module("keras")
        backend_fn = getattr(keras.backend, "backend", None)
        if callable(backend_fn):
            return str(backend_fn())
    except Exception:
        pass
    return os.environ.get("KERAS_BACKEND", "jax")


def _detect_jax_hardware() -> str:
    try:
        jax = importlib.import_module("jax")
        return "cuda" if jax.default_backend() == "gpu" else "cpu"
    except Exception:
        return "cpu"


@dataclass(frozen=True)
class BayesFlowInferenceResult:
    """Metered posterior draws and protocol metadata for one BayesFlow 2.x observation."""

    draws: np.ndarray
    infer_wall_s: float
    protocol: BaselineProtocolMetadata
    t_jit_infer_s: float = 0.0

    def to_inference_output(self) -> RepeatedInferenceOutput:
        return RepeatedInferenceOutput(draws=self.draws, log_weights=None, log_q_fn=None)


class BayesFlowBaselineAdapter:
    """Metered two-phase BayesFlow 2.x adapter (`access_contract="simulator"`)."""

    def __init__(
        self,
        *,
        architecture: BayesFlowArchitecture = "coupling_flow",
        method_id: str | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        hardware_profile: str | None = None,
        timing_policy: TimingPolicy = "cold",
        cpu_cores_pinned: int = 1,
        use_summary_network: bool = False,
        summary_kind: Literal["deepset", "set_transformer", "time_series"] = "set_transformer",
        summary_dim: int | None = None,
        bayesflow_module: Any | None = None,
    ) -> None:
        if architecture not in _ARCH_CLASS_MAP:
            raise ValueError(f"unsupported BayesFlow architecture {architecture!r}")
        self.architecture: BayesFlowArchitecture = architecture
        self.method_id = method_id or f"bayesflow2_{architecture}"
        is_freeform = architecture not in _NORMALIZED_ARCHS
        is_fewstep = architecture in {"consistency", "meanflow"}
        self.epochs = max(1, int(epochs)) if epochs is not None else (200 if is_fewstep else 150)
        self.batch_size = max(16, int(batch_size)) if batch_size is not None else (64 if is_freeform else 32)
        self.hardware_profile = hardware_profile
        self.timing_policy: TimingPolicy = timing_policy
        self.cpu_cores_pinned = max(1, int(cpu_cores_pinned))
        self.use_summary_network = bool(use_summary_network)
        self.summary_kind = summary_kind
        self.summary_dim = summary_dim
        self._bayesflow_module = bayesflow_module
        self.capability: PosteriorCapability = (
            "normalized_posterior" if architecture in _NORMALIZED_ARCHS else "posterior_sampler"
        )

    def _build_protocol(
        self,
        *,
        package_version: str,
        backend: str,
        hardware_profile: str,
        n_sim: int,
        train_wall_s: float,
        infer_wall_s: float | None = None,
        t_jit_infer_s: float = 0.0,
    ) -> BaselineProtocolMetadata:
        extra: list[tuple[str, str]] = [
            ("backend", backend),
            ("architecture", self.architecture),
            ("capability", self.capability),
            ("n_sim", str(int(n_sim))),
            ("train_wall_s", f"{float(train_wall_s):.6f}"),
            ("t_jit_infer_s", f"{float(t_jit_infer_s):.6f}"),
        ]
        if infer_wall_s is not None:
            extra.append(("infer_wall_s", f"{float(infer_wall_s):.6f}"))
        return BaselineProtocolMetadata(
            adapter="bayesflow",
            access_contract="simulator",
            timing_policy=self.timing_policy,
            package_version=package_version,
            git_sha=None,
            cpu_cores_pinned=self.cpu_cores_pinned,
            hardware_profile=hardware_profile,
            parent_clock_used=True,
            extra=tuple(extra),
        )

    def _build_workflow(self, bf: Any, family: GenerativeFamily) -> Any:
        cls_name = _ARCH_CLASS_MAP[self.architecture]
        cls = getattr(bf.networks, cls_name, None)
        if cls is None and hasattr(bf, "experimental"):
            cls = getattr(bf.experimental, cls_name, None)
        if cls is None:
            raise RuntimeError(f"BayesFlow network {cls_name!r} is unavailable in this bayesflow build")
        inf_net = cls(transform="spline") if self.architecture == "coupling_spline" else cls()

        summary_net = None
        if self.use_summary_network:
            s_dim = int(self.summary_dim or max(4, min(family.obs_dim, family.theta_dim * 2)))
            if self.summary_kind == "time_series" and hasattr(bf.networks, "TimeSeriesNetwork"):
                summary_net = bf.networks.TimeSeriesNetwork()
            elif self.summary_kind == "set_transformer" and hasattr(bf.networks, "SetTransformer"):
                summary_net = bf.networks.SetTransformer()
            elif hasattr(bf.networks, "DeepSet"):
                summary_net = bf.networks.DeepSet(summary_dim=s_dim)

        kwargs: dict[str, Any] = {
            "inference_network": inf_net,
            "inference_variables": ["theta"],
            "inference_conditions": ["y"],
        }
        if summary_net is not None:
            kwargs["summary_network"] = summary_net
        return bf.workflows.BasicWorkflow(**kwargs)

    def train(
        self,
        family: GenerativeFamily,
        train_budget_s: float,
        n_sim: int,
        rng: np.random.Generator,
    ) -> FrozenArtifact:
        """Simulate `n_sim` pairs and train BayesFlow 2.x under the parent wall clock."""
        if train_budget_s <= 0 or not np.isfinite(train_budget_s):
            raise ValueError(f"train_budget_s must be positive finite, got {train_budget_s}")
        if n_sim < 64:
            raise ValueError(f"n_sim must be >= 64, got {n_sim}")

        pin_sbi_threads(self.cpu_cores_pinned, set_xla=True, set_torch=False)
        t0 = time.perf_counter()
        bf = self._bayesflow_module if self._bayesflow_module is not None else _import_bayesflow()
        pkg_ver = str(getattr(bf, "__version__", "unknown"))
        backend = _detect_keras_backend()
        hw_used = _detect_jax_hardware() if self._bayesflow_module is None else "cpu"
        hw_profile = (
            self.hardware_profile
            if (self.hardware_profile is not None and self._bayesflow_module is not None)
            else resolve_hardware_profile(
                hw_used, cpu_cores_pinned=self.cpu_cores_pinned, override=self.hardware_profile
            )
        )

        thetas = np.asarray(family.sample_prior(int(n_sim), rng), dtype=np.float32)
        ys = np.asarray(family.simulate(thetas, rng), dtype=np.float32)
        split = max(1, int(0.9 * int(n_sim)))
        ledger = SimulationBudgetLedger(train=split, val=int(n_sim) - split)

        workflow = self._build_workflow(bf, family)
        fit_sig = None
        try:
            fit_sig = inspect.signature(workflow.fit_offline).parameters
        except (TypeError, ValueError):
            fit_sig = None
        supports_val = fit_sig is None or "validation_data" in fit_sig or any(
            p.kind == p.VAR_KEYWORD for p in fit_sig.values()
        )
        fit_kwargs: dict[str, Any] = {
            "data": {"theta": thetas[:split], "y": ys[:split]} if supports_val and split < int(n_sim) else {"theta": thetas, "y": ys},
            "epochs": self.epochs,
            "batch_size": min(self.batch_size, split),
            "verbose": 0,
        }
        if supports_val and split < int(n_sim):
            fit_kwargs["validation_data"] = {"theta": thetas[split:], "y": ys[split:]}

        try:
            keras = importlib.import_module("keras")

            class _WallBudgetCallback(keras.callbacks.Callback):
                def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
                    if (time.perf_counter() - t0) >= float(train_budget_s):
                        self.model.stop_training = True

            cbs: list[Any] = [_WallBudgetCallback()]
            if supports_val and split < int(n_sim) and hasattr(keras.callbacks, "EarlyStopping"):
                patience = 15 if self.architecture in _NORMALIZED_ARCHS else (50 if self.architecture in {"consistency", "meanflow"} else 40)
                es_kw: dict[str, Any] = {"monitor": "val_loss", "patience": patience, "restore_best_weights": True}
                if self.architecture not in _NORMALIZED_ARCHS:
                    es_kw["start_from_epoch"] = 40 if self.architecture in {"consistency", "meanflow"} else 25
                try:
                    cbs.insert(0, keras.callbacks.EarlyStopping(**es_kw))
                except TypeError:
                    es_kw.pop("start_from_epoch", None)
                    cbs.insert(0, keras.callbacks.EarlyStopping(**es_kw))
            fit_kwargs["callbacks"] = cbs
        except Exception:
            pass

        try:
            workflow.fit_offline(**fit_kwargs)
        except TypeError:
            fit_kwargs.pop("callbacks", None)
            fit_kwargs.pop("validation_data", None)
            fit_kwargs["data"] = {"theta": thetas, "y": ys}
            ledger = SimulationBudgetLedger(train=int(n_sim), val=0)
            workflow.fit_offline(**fit_kwargs)

        train_wall_s = time.perf_counter() - t0
        protocol = self._build_protocol(
            package_version=pkg_ver,
            backend=backend,
            hardware_profile=hw_profile,
            n_sim=int(n_sim),
            train_wall_s=train_wall_s,
        )
        return FrozenArtifact(
            method_id=self.method_id,
            family_id=family.family_id,
            provenance="trained_under_meter",
            train_wall_seconds=float(train_wall_s),
            train_simulations=int(n_sim),
            payload={
                "workflow": workflow,
                "protocol": protocol,
                "package_version": pkg_ver,
                "backend": backend,
                "hardware_used": hw_used,
                "hardware_profile": hw_profile,
                "cpu_cores_pinned": self.cpu_cores_pinned,
                "budget_ledger": ledger.to_dict(),
                "n_sim": int(n_sim),
                "train_wall_s": float(train_wall_s),
                "theta_dim": int(family.theta_dim),
                "warmed_shapes": set(),
            },
        )

    def infer(
        self,
        artifact: FrozenArtifact,
        y_obs: np.ndarray,
        n_draws: int,
        rng: np.random.Generator,
        *,
        isolate_jit: bool = False,
    ) -> BayesFlowInferenceResult:
        """Sample `n_draws` posterior draws for one observation `y_obs`, metering `T_infer`."""
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1, got {n_draws}")
        payload = artifact.payload
        workflow = payload["workflow"]
        theta_dim = int(payload["theta_dim"])
        y_arr = np.asarray(y_obs, dtype=np.float32).reshape(1, -1)

        t_jit = 0.0
        shape_key = (y_arr.shape, int(n_draws))
        warmed = payload.setdefault("warmed_shapes", set())
        if isolate_jit and shape_key not in warmed:
            tw0 = time.perf_counter()
            _ = workflow.sample(conditions={"y": y_arr}, num_samples=int(n_draws))
            t_jit = time.perf_counter() - tw0
            warmed.add(shape_key)

        t0 = time.perf_counter()
        raw = workflow.sample(conditions={"y": y_arr}, num_samples=int(n_draws))
        infer_wall_s = time.perf_counter() - t0

        if isinstance(raw, dict):
            arr = np.asarray(raw["theta"], dtype=np.float64)
        else:
            arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 3:
            draws = arr[0]
        else:
            draws = arr.reshape(int(n_draws), theta_dim)

        protocol = self._build_protocol(
            package_version=str(payload["package_version"]),
            backend=str(payload["backend"]),
            hardware_profile=str(payload["hardware_profile"]),
            n_sim=int(payload["n_sim"]),
            train_wall_s=float(payload["train_wall_s"]),
            infer_wall_s=infer_wall_s,
            t_jit_infer_s=t_jit,
        )
        return BayesFlowInferenceResult(
            draws=draws,
            infer_wall_s=float(infer_wall_s),
            protocol=protocol,
            t_jit_infer_s=float(t_jit),
        )

    def as_repeated_method(self, *, train_budget_s: float = 120.0) -> RepeatedMethod:
        """Return a `RepeatedMethod`-compatible wrapper for `evaluate_sbi_family`."""
        adapter = self

        class _WrappedBayesFlowMethod:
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

        return _WrappedBayesFlowMethod()


__all__ = [
    "BayesFlowArchitecture",
    "BayesFlowBaselineAdapter",
    "BayesFlowInferenceResult",
    "BayesFlowUnavailableError",
    "is_bayesflow_available",
]
