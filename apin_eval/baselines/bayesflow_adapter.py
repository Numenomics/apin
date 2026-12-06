"""Protocol-tagged BayesFlow 2.0 peer baseline adapter (Keras 3 + JAX backend).

Wraps BayesFlow 2.0 (`import bayesflow as bf`) Coupling Flow / Flow Matching inference
networks (with optional summary network) behind `apin`'s metered two-phase SBI lifecycle:
- `train(family, train_budget_s, n_sim, rng)` -> `FrozenArtifact`
  (explicitly metering `T_train` and `n_sim`, `provenance="trained_under_meter"`)
- `infer(artifact, y_obs, n_draws, rng)` -> `BayesFlowInferenceResult`
  (explicitly metering `T_infer` per observation)

Records full `BaselineProtocolMetadata` (`access_contract="simulator"`, `package_version`,
`backend`, `n_sim`, `train_wall_s`, `infer_wall_s`).
Provides graceful `is_bayesflow_available()` detection so local CPU test runs skip cleanly
when `bayesflow` is not installed while GPU/Colab T4 runs execute natively.
"""

from __future__ import annotations

import importlib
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
from . import BaselineProtocolMetadata, TimingPolicy

BayesFlowArchitecture = Literal["coupling_flow", "flow_matching"]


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


@dataclass(frozen=True)
class BayesFlowInferenceResult:
    """Metered posterior draws and protocol metadata for one BayesFlow 2.0 observation."""

    draws: np.ndarray
    infer_wall_s: float
    protocol: BaselineProtocolMetadata

    def to_inference_output(self) -> RepeatedInferenceOutput:
        return RepeatedInferenceOutput(draws=self.draws, log_weights=None, log_q_fn=None)


class BayesFlowBaselineAdapter:
    """Metered two-phase BayesFlow 2.0 adapter (`access_contract="simulator"`)."""

    def __init__(
        self,
        *,
        architecture: BayesFlowArchitecture = "coupling_flow",
        method_id: str | None = None,
        epochs: int = 40,
        batch_size: int = 128,
        hardware_profile: str = "gpu-T4",
        timing_policy: TimingPolicy = "cold",
        cpu_cores_pinned: int = 1,
        use_summary_network: bool = False,
        summary_dim: int | None = None,
        bayesflow_module: Any | None = None,
    ) -> None:
        if architecture not in ("coupling_flow", "flow_matching"):
            raise ValueError(f"architecture must be 'coupling_flow' or 'flow_matching', got {architecture!r}")
        self.architecture: BayesFlowArchitecture = architecture
        self.method_id = method_id or f"bayesflow2_{architecture}"
        self.epochs = max(1, int(epochs))
        self.batch_size = max(16, int(batch_size))
        self.hardware_profile = hardware_profile
        self.timing_policy: TimingPolicy = timing_policy
        self.cpu_cores_pinned = max(1, int(cpu_cores_pinned))
        self.use_summary_network = bool(use_summary_network)
        self.summary_dim = summary_dim
        self._bayesflow_module = bayesflow_module

    def _build_protocol(
        self,
        *,
        package_version: str,
        backend: str,
        n_sim: int,
        train_wall_s: float,
        infer_wall_s: float | None = None,
    ) -> BaselineProtocolMetadata:
        extra: list[tuple[str, str]] = [
            ("backend", backend),
            ("architecture", self.architecture),
            ("n_sim", str(int(n_sim))),
            ("train_wall_s", f"{float(train_wall_s):.6f}"),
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
            hardware_profile=self.hardware_profile,
            parent_clock_used=True,
            extra=tuple(extra),
        )

    def _build_workflow(self, bf: Any, family: GenerativeFamily) -> Any:
        if self.architecture == "flow_matching":
            inf_net = bf.networks.FlowMatching()
        else:
            inf_net = bf.networks.CouplingFlow()

        summary_net = None
        if self.use_summary_network and hasattr(bf.networks, "DeepSet"):
            s_dim = int(self.summary_dim or max(4, min(family.obs_dim, family.theta_dim * 2)))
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
        """Simulate `n_sim` pairs and train BayesFlow 2.0 under the parent wall clock."""
        if train_budget_s <= 0 or not np.isfinite(train_budget_s):
            raise ValueError(f"train_budget_s must be positive finite, got {train_budget_s}")
        if n_sim < 64:
            raise ValueError(f"n_sim must be >= 64, got {n_sim}")

        t0 = time.perf_counter()
        bf = self._bayesflow_module if self._bayesflow_module is not None else _import_bayesflow()
        pkg_ver = str(getattr(bf, "__version__", "unknown"))
        backend = _detect_keras_backend()

        thetas = np.asarray(family.sample_prior(int(n_sim), rng), dtype=np.float32)
        ys = np.asarray(family.simulate(thetas, rng), dtype=np.float32)

        workflow = self._build_workflow(bf, family)
        fit_kwargs: dict[str, Any] = {
            "data": {"theta": thetas, "y": ys},
            "epochs": self.epochs,
            "batch_size": min(self.batch_size, int(n_sim)),
            "verbose": 0,
        }

        # Attach wall-time budget early stopping callback when Keras is available
        try:
            keras = importlib.import_module("keras")

            class _WallBudgetCallback(keras.callbacks.Callback):
                def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
                    if (time.perf_counter() - t0) >= float(train_budget_s):
                        self.model.stop_training = True

            fit_kwargs["callbacks"] = [_WallBudgetCallback()]
        except Exception:
            pass

        try:
            workflow.fit_offline(**fit_kwargs)
        except TypeError:
            fit_kwargs.pop("callbacks", None)
            workflow.fit_offline(**fit_kwargs)

        train_wall_s = time.perf_counter() - t0
        protocol = self._build_protocol(
            package_version=pkg_ver,
            backend=backend,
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
                "n_sim": int(n_sim),
                "train_wall_s": float(train_wall_s),
                "theta_dim": int(family.theta_dim),
            },
        )

    def infer(
        self,
        artifact: FrozenArtifact,
        y_obs: np.ndarray,
        n_draws: int,
        rng: np.random.Generator,
    ) -> BayesFlowInferenceResult:
        """Sample `n_draws` posterior draws for one observation `y_obs`, metering `T_infer`."""
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1, got {n_draws}")
        payload = artifact.payload
        workflow = payload["workflow"]
        theta_dim = int(payload["theta_dim"])
        y_arr = np.asarray(y_obs, dtype=np.float32).reshape(1, -1)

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
            n_sim=int(payload["n_sim"]),
            train_wall_s=float(payload["train_wall_s"]),
            infer_wall_s=infer_wall_s,
        )
        return BayesFlowInferenceResult(draws=draws, infer_wall_s=float(infer_wall_s), protocol=protocol)

    def as_repeated_method(self, *, train_budget_s: float = 120.0) -> RepeatedMethod:
        """Return a `RepeatedMethod`-compatible wrapper for `evaluate_sbi_family`."""
        adapter = self

        class _WrappedBayesFlowMethod:
            method_id = adapter.method_id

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
