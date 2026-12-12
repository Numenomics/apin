"""Zero-secret remote verify runner: `bundle -> draws.bin + manifest.json`.

Runs on the untrusted/remote side (for example a Colab VM). It receives only a Stan bundle
(`model.stan`, `data.json`) and a submission file. It never receives a salt, a token or
reference draws, and it refuses to start when its environment carries secret-like variables.

Backends for the density oracle:

- `broker` (default when available): BridgeStan-compiled `model.stan` served by the OS-confining
  Rust `apin-broker` (`apin_eval.broker.run_python_submission_via_broker`).
- `bridgestan`: in-process BridgeStan model, metered by `MeteredOracle`.
- `mirror`: NumPy mirror of the six Frontier bundles (`apin_eval.frontier_stan`) with central
  finite-difference gradients. For tests and toolchain-free development only.

Output (in `out_dir`): `draws.bin` (`<f8`, chain-major `(C, N, D)` in the sampled `z` space),
optional `log_weights.bin`, and `manifest.json` (no secrets; hashes identify inputs).

    python -m harness.verify_runner --bundle DIR --submission FILE --out DIR [--backend mirror]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import verify_policy
from . import v2_ipc as ipc

RUNNER_VERSION = "apin-verify-runner-v1"
MANIFEST_SCHEMA = "apin.verify_run.v1"
# `strict`: broker worker under Landlock + seccomp + netns (fails closed where unavailable).
# `process`: separate worker process + broker-held oracle and budget, no Landlock. For
# air-gapped VMs without Landlock (Colab): nothing secret is on the VM, and the oracle and
# budget still live in the broker process.
SANDBOX_MODES: tuple[str, ...] = ("strict", "process")


class RunnerBudget(NamedTuple):
    max_draws: int
    max_evaluations: int
    max_seconds: float
    n_chains: int = 1


class BudgetExceeded(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundle_digest(bundle_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ("model.stan", "data.json"):
        h.update(name.encode())
        h.update((Path(bundle_dir) / name).read_bytes())
    return h.hexdigest()


class MeteredOracle:
    """Budget-metered density oracle over a `(z,) -> (lp, grad)` function."""

    def __init__(self, dim: int, lp: Callable[[np.ndarray], float], lp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]], max_evaluations: int) -> None:
        self.dim = int(dim)
        self._lp = lp
        self._lp_grad = lp_grad
        self.max_evaluations = int(max_evaluations)
        self.n_density = 0
        self.n_grad = 0

    @property
    def n_evals(self) -> int:
        return self.n_density + self.n_grad

    def _charge(self, k: int, grad: bool) -> None:
        if self.n_evals + k > self.max_evaluations:
            raise BudgetExceeded(f"evaluation budget {self.max_evaluations} exhausted")
        if grad:
            self.n_grad += k
        else:
            self.n_density += k

    def _check(self, theta: Any) -> np.ndarray:
        x = np.asarray(theta, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        return x

    def log_density(self, theta: Any) -> float:
        x = self._check(theta)
        self._charge(1, False)
        return float(self._lp(x))

    def log_density_gradient(self, theta: Any) -> tuple[float, np.ndarray]:
        x = self._check(theta)
        self._charge(1, True)
        lp, g = self._lp_grad(x)
        return float(lp), np.asarray(g, dtype=np.float64)

    def log_density_batch(self, thetas: Any) -> np.ndarray:
        x = np.asarray(thetas, dtype=np.float64)
        return np.array([self.log_density(row) for row in x])

    def log_density_gradient_batch(self, thetas: Any) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(thetas, dtype=np.float64)
        out = [self.log_density_gradient(row) for row in x]
        return np.array([o[0] for o in out]), np.vstack([o[1] for o in out]) if out else np.zeros((0, self.dim))


def bridgestan_oracle(bundle_dir: Path, max_evaluations: int) -> MeteredOracle:
    import bridgestan

    so = bridgestan.compile_model(str(Path(bundle_dir) / "model.stan"))
    model = bridgestan.StanModel(str(so), str(Path(bundle_dir) / "data.json"), warn=False)
    dim = int(model.param_unc_num())

    def lp(z: np.ndarray) -> float:
        return float(model.log_density(z, propto=False, jacobian=True))

    def lp_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = model.log_density_gradient(z, propto=False, jacobian=True)
        return float(v), np.asarray(g)

    return MeteredOracle(dim, lp, lp_grad, max_evaluations)


def _load_submission(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_apin_verify_submission", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load submission from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class RunnerOutcome:
    status: str
    draws: np.ndarray | None
    log_weights: np.ndarray | None
    abstained: bool
    abstain_reason: str | None
    diagnostics: Any
    wall_seconds: float
    oracle_counts: dict[str, int]
    error: str | None = None


def _normalize_output(raw: Any, dim: int, max_draws: int) -> tuple[np.ndarray | None, np.ndarray | None, bool, str | None, Any]:
    """Validate a submission's return value through the v2 wire codec (same rules as the broker)."""
    tag, payload = ipc.encode_submission_output(raw, version=2, dim=dim)
    res = ipc.decode_result_frame(tag, payload, dim, max_draws)
    return res.draws, res.log_weights, res.abstained, res.abstain_reason, res.diagnostics()


def run_in_process(oracle: MeteredOracle, submission: Path, budget: RunnerBudget, seed: int) -> RunnerOutcome:
    mod = _load_submission(submission)
    fn = getattr(mod, "approximate", None)
    if not callable(fn):
        raise ValueError("submission must define callable approximate(oracle, budget, rng)")
    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter()
    try:
        raw = fn(oracle, budget, rng)
    except ipc.Abstain as ab:
        raw = {"abstain": True, "reason": ab.reason, "diagnostics": ab.diagnostics}
    except BudgetExceeded as exc:
        return RunnerOutcome("invalid", None, None, False, None, None, time.perf_counter() - t0, _counts(oracle), f"budget_exceeded: {exc}")
    wall = time.perf_counter() - t0
    try:
        draws, lw, abstained, reason, diag = _normalize_output(raw, oracle.dim, budget.max_draws)
    except (ipc.ProtocolError, ValueError, TypeError) as exc:
        return RunnerOutcome("invalid", None, None, False, None, None, wall, _counts(oracle), str(exc))
    status = "timeout" if wall > budget.max_seconds else ("abstain" if abstained else "ok")
    return RunnerOutcome(status, draws, lw, abstained, reason, diag, wall, _counts(oracle))


def run_via_broker(bundle_dir: Path, submission: Path, budget: RunnerBudget, seed: int, *, worker_cpu: int | None = None, broker_cpu: int | None = None, sandbox: str = "strict") -> RunnerOutcome:
    import bridgestan

    from apin_eval.broker import run_python_submission_via_broker

    so = bridgestan.compile_model(str(Path(bundle_dir) / "model.stan"))
    res = run_python_submission_via_broker(
        submission,
        so_path=so,
        data_path=Path(bundle_dir) / "data.json",
        max_draws=budget.max_draws,
        max_evaluations=budget.max_evaluations,
        max_seconds=budget.max_seconds,
        seed=seed,
        protocol_v2=True,
        n_chains=budget.n_chains,
        worker_cpu=worker_cpu,
        broker_cpu=broker_cpu,
        strict_sandbox=sandbox == "strict",
    )
    return RunnerOutcome(
        "abstain" if res.abstained else res.status,
        res.draws_chains,
        res.log_weights,
        res.abstained,
        res.abstain_reason,
        res.diagnostics,
        res.wall_seconds,
        {"n_density": res.n_density, "n_grad": res.n_grad, "n_hvp": res.n_hvp, "oracle_roundtrips": res.oracle_roundtrips},
        res.error,
    )


def _counts(oracle: MeteredOracle) -> dict[str, int]:
    return {"n_density": oracle.n_density, "n_grad": oracle.n_grad}


def run_bundle(
    bundle_dir: Path | str,
    submission: Path | str,
    out_dir: Path | str,
    *,
    case_id: str,
    budget: RunnerBudget,
    seed: int,
    backend: str = "mirror",
    env: dict[str, str] | None = None,
    worker_cpu: int | None = None,
    broker_cpu: int | None = None,
    sandbox: str = "strict",
) -> dict[str, Any]:
    """Run one submission on one bundle and write `draws.bin` + `manifest.json`."""
    if sandbox not in SANDBOX_MODES:
        raise ValueError(f"sandbox must be one of {SANDBOX_MODES}, got {sandbox!r}")
    verify_policy.assert_env_scrubbed(os.environ if env is None else env)
    bdir, sub, out = Path(bundle_dir), Path(submission), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if backend == "broker":
        outcome = run_via_broker(bdir, sub, budget, seed, worker_cpu=worker_cpu, broker_cpu=broker_cpu, sandbox=sandbox)
    else:
        oracle = mirror_oracle_for(bdir, case_id, budget.max_evaluations) if backend == "mirror" else bridgestan_oracle(bdir, budget.max_evaluations)
        try:
            outcome = run_in_process(oracle, sub, budget, seed)
        except Exception as exc:  # submission crash: record, never propagate secrets
            outcome = RunnerOutcome("crash", None, None, False, None, None, 0.0, _counts(oracle), f"{type(exc).__name__}: {exc}")
    c = n = d = 0
    if outcome.draws is not None:
        x = np.asarray(outcome.draws, dtype=np.float64)
        x = x[None] if x.ndim == 2 else x
        c, n, d = x.shape
        (out / "draws.bin").write_bytes(np.ascontiguousarray(x, dtype="<f8").tobytes())
    if outcome.log_weights is not None:
        (out / "log_weights.bin").write_bytes(np.ascontiguousarray(outcome.log_weights, dtype="<f8").tobytes())
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "runner_version": RUNNER_VERSION,
        "case_id": case_id,
        "bundle_sha256": bundle_digest(bdir),
        "submission_sha256": sha256_file(sub),
        "backend": backend,
        "sandbox": sandbox if backend == "broker" else "in-process",
        "seed": int(seed),
        "budget": budget._asdict(),
        "status": outcome.status,
        "error": (outcome.error or "")[:2000] or None,
        "n_chains": c,
        "draws_per_chain": n,
        "dim": d,
        "has_log_weights": outcome.log_weights is not None,
        "abstained": outcome.abstained,
        "abstain_reason": outcome.abstain_reason,
        "diagnostics": outcome.diagnostics,
        "wall_seconds": float(outcome.wall_seconds),
        "oracle_counts": outcome.oracle_counts,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n", encoding="utf-8")
    return manifest


def mirror_oracle_for(bundle_dir: Path, case_id: str, max_evaluations: int) -> MeteredOracle:
    from apin_eval.frontier_stan import bundle_log_density

    data = json.loads((Path(bundle_dir) / "data.json").read_text(encoding="utf-8"))
    dim = int(data["D"])

    def lp(z: np.ndarray) -> float:
        v = float(bundle_log_density(case_id, data, z[None, :])[0])
        return v if math.isfinite(v) else -math.inf

    def lp_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        h = 1e-5 * np.maximum(1.0, np.abs(z))
        pts = np.vstack([z[None, :] + np.diag(h), z[None, :] - np.diag(h), z[None, :]])
        vals = bundle_log_density(case_id, data, pts)
        return float(vals[-1]), (vals[:dim] - vals[dim : 2 * dim]) / (2.0 * h)

    return MeteredOracle(dim, lp, lp_grad, max_evaluations)


def read_run(out_dir: Path | str) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Host-side reader: `(manifest, draws (C, N, D) or None, log_weights or None)`."""
    out = Path(out_dir)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    draws = lw = None
    if (out / "draws.bin").is_file() and man.get("n_chains", 0) > 0:
        draws = np.frombuffer((out / "draws.bin").read_bytes(), dtype="<f8").astype(np.float64).reshape(man["n_chains"], man["draws_per_chain"], man["dim"])
    if man.get("has_log_weights") and (out / "log_weights.bin").is_file():
        lw = np.frombuffer((out / "log_weights.bin").read_bytes(), dtype="<f8").astype(np.float64)
    return man, draws, lw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.verify_runner")
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--backend", choices=("broker", "bridgestan", "mirror"), default="broker")
    ap.add_argument("--max-draws", type=int, default=4000)
    ap.add_argument("--max-evals", type=int, default=100_000)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--n-chains", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker-cpu", type=int, default=None)
    ap.add_argument("--broker-cpu", type=int, default=None)
    ap.add_argument("--sandbox", choices=SANDBOX_MODES, default="strict", help="broker worker confinement (default: strict)")
    a = ap.parse_args(argv)
    try:
        verify_policy.assert_env_scrubbed(os.environ)
    except verify_policy.PolicyViolation as exc:
        print(f"refusing to run: {exc}", file=sys.stderr)
        return 3
    man = run_bundle(
        a.bundle,
        a.submission,
        a.out,
        case_id=a.case_id,
        budget=RunnerBudget(a.max_draws, a.max_evals, a.max_seconds, a.n_chains),
        seed=a.seed,
        backend=a.backend,
        worker_cpu=a.worker_cpu,
        broker_cpu=a.broker_cpu,
        sandbox=a.sandbox,
    )
    print(json.dumps({k: man[k] for k in ("case_id", "status", "n_chains", "draws_per_chain", "dim", "wall_seconds")}))
    return 0 if man["status"] in ("ok", "abstain") else 1


if __name__ == "__main__":
    raise SystemExit(main())
