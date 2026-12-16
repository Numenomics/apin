"""Python bridge for the Rust `apin-broker` hot-loop oracle server and native workers.

Drives `crates/apin-broker` (direct BridgeStan C ABI + `cpu-1` / `cpu-N` parallel batching)
and supports launching both:
- OS-confined Python workers (`apin_eval.v3_worker`, NO `ALLOWED_IMPORTS` AST blocking)
- Native compiled executables (e.g. `apin-native-example` Rust HMC worker)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class BrokerResult:
    status: str
    error: str | None
    dim: int
    n_draws: int
    draws: np.ndarray | None
    log_weights: np.ndarray | None
    n_density: int
    n_grad: int
    n_hvp: int
    batch_calls: int
    oracle_roundtrips: int
    wall_seconds: float
    eval_seconds: float
    parallel_mode: str
    requires: list[str] = field(default_factory=list)
    budget_exceeded: bool = False
    n_chains: int = 1
    draws_per_chain: int = 0
    abstained: bool = False
    abstain_reason: str | None = None
    diagnostics_json: str | None = None

    @property
    def draws_chains(self) -> np.ndarray | None:
        """Chain-major `(C, N, D)` view of `draws` (one chain for v1 results)."""
        if self.draws is None:
            return None
        c = max(1, int(self.n_chains))
        return self.draws.reshape(c, -1, self.dim)

    @property
    def diagnostics(self) -> dict[str, Any] | None:
        return None if self.diagnostics_json is None else json.loads(self.diagnostics_json)

    @property
    def oracle_counts(self) -> dict[str, int]:
        return {
            "n_density": self.n_density,
            "n_grad": self.n_grad,
            "n_hvp": self.n_hvp,
            "batch_calls": self.batch_calls,
            "oracle_roundtrips": self.oracle_roundtrips,
        }


_CACHED_CARGO_TARGET_DIR: Path | None = None


def _cargo_target_dir() -> Path:
    """Resolve Cargo's effective target directory (honoring CARGO_TARGET_DIR and ~/.cargo/config.toml)."""
    env_dir = (os.environ.get("CARGO_TARGET_DIR") or "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        return p if p.is_absolute() else (ROOT / p)
    global _CACHED_CARGO_TARGET_DIR
    if _CACHED_CARGO_TARGET_DIR is not None:
        return _CACHED_CARGO_TARGET_DIR
    resolved = ROOT / "target"
    try:
        meta = subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if meta.returncode == 0 and meta.stdout:
            td = (json.loads(meta.stdout).get("target_directory") or "").strip()
            if td:
                resolved = Path(td)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    _CACHED_CARGO_TARGET_DIR = resolved
    return resolved


def _sources_mtime() -> float:
    files = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", *ROOT.glob("crates/*/Cargo.toml"), *ROOT.glob("crates/*/src/**/*.rs")]
    return max((f.stat().st_mtime for f in files if f.is_file()), default=0.0)


def _find_binary(name: str, *, build_if_missing: bool = True, release: bool = True) -> Path:
    """Locate a workspace binary, (re)building it when missing or older than the crate sources."""
    profile = "release" if release else "debug"
    other_profile = "debug" if release else "release"
    target_dir = _cargo_target_dir()
    search_roots = [target_dir] if target_dir == (ROOT / "target") else [target_dir, ROOT / "target"]
    cand = target_dir / profile / name
    if not build_if_missing:
        for tdir in search_roots:
            for prof in (profile, other_profile):
                c = tdir / prof / name
                if c.is_file():
                    return c
        raise FileNotFoundError(
            f"{name} binary not found at {cand}; build with `cargo build --release --workspace`"
        )
    mtime = _sources_mtime()
    for tdir in search_roots:
        c = tdir / profile / name
        if c.is_file() and c.stat().st_mtime >= mtime:
            return c
    cmd = ["cargo", "build", "--workspace"]
    if release:
        cmd.append("--release")
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:  # no cargo on this host: use the prebuilt binary if there is one
        for tdir in search_roots:
            c = tdir / profile / name
            if c.is_file():
                return c
        raise
    for tdir in search_roots:
        c = tdir / profile / name
        if res.returncode == 0 and c.is_file():
            return c
    raise RuntimeError(f"failed to build {name}:\n{res.stderr[-2000:]}")


def broker_binary(*, build_if_missing: bool = True, release: bool = True) -> Path:
    return _find_binary("apin-broker", build_if_missing=build_if_missing, release=release)


def native_example_binary(*, build_if_missing: bool = True, release: bool = True) -> Path:
    return _find_binary("apin-native-example", build_if_missing=build_if_missing, release=release)


def run_broker_worker(
    *,
    worker_cmd: Sequence[str],
    so_path: Path | str | None = None,
    data_path: Path | str | None = None,
    synthetic: str | None = None,
    affine_json: Path | str | None = None,
    target_json: Path | str | None = None,
    workers: int = 1,
    max_draws: int = 2000,
    max_evaluations: int = 100_000,
    max_seconds: float = 30.0,
    seed: int = 42,
    require_confinement: bool = True,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    pin_cpus: bool = False,
    build_if_missing: bool = True,
    protocol_v2: bool = False,
    n_chains: int = 1,
    worker_cpu: int | None = None,
    broker_cpu: int | None = None,
) -> BrokerResult:
    """Run any worker (Python or native executable) under `apin-broker`.

    `protocol_v2=True` sends `TAG_CMD_APPROXIMATE_V2` (`--protocol-v2`): the worker may return
    `(C, N, D)` multi-chain draws, abstain with a reason, and attach diagnostics JSON.
    `worker_cpu` / `broker_cpu` pin the worker process and the broker's oracle thread to two
    sibling logical CPUs (`--worker-cpu`, `--broker-cpu`); they replace `pin_cpus` affinity.

    `affine_json` (`{"A", "b", "log_abs_det_A"}`) wraps the target in the reparameterization
    u = A z + b; `target_json` supplies parameters a built-in target cannot derive itself
    (`ill_cond_gaussian_100d`). The broker reads both before spawning; the worker never sees them.
    """
    if (so_path is None) == (synthetic is None):
        raise ValueError("must provide exactly one of `so_path` or `synthetic`")

    bin_path = broker_binary(build_if_missing=build_if_missing)
    with tempfile.TemporaryDirectory(prefix="apin_broker_") as tmp:
        out_dir = Path(tmp)
        cmd: list[str] = [str(bin_path), "run"]
        if so_path is not None:
            cmd.extend(["--so", str(Path(so_path).resolve())])
            if data_path is not None:
                cmd.extend(["--data", str(Path(data_path).resolve())])
        else:
            cmd.extend(["--synthetic", str(synthetic)])
            if target_json is not None:
                cmd.extend(["--target-json", str(Path(target_json).resolve())])
        if affine_json is not None:
            cmd.extend(["--affine-json", str(Path(affine_json).resolve())])

        cmd.extend(
            [
                "--workers",
                str(int(workers)),
                "--max-draws",
                str(int(max_draws)),
                "--max-evals",
                str(int(max_evaluations)),
                "--max-seconds",
                str(float(max_seconds)),
                "--seed",
                str(int(seed) & 0xFFFFFFFFFFFFFFFF),
                *(["--protocol-v2"] if protocol_v2 else []),
                *(["--n-chains", str(int(n_chains))] if int(n_chains) != 1 else []),
                *(["--worker-cpu", str(int(worker_cpu))] if worker_cpu is not None else []),
                *(["--broker-cpu", str(int(broker_cpu))] if broker_cpu is not None else []),
                "--require-confinement",
                "1" if require_confinement else "0",
                "--cwd",
                str(Path(cwd).resolve() if cwd is not None else ROOT),
                "--out-dir",
                str(out_dir),
                "--",
                *[str(a) for a in worker_cmd],
            ]
        )

        if int(n_chains) < 1:
            raise ValueError("n_chains must be >= 1")
        if int(n_chains) != 1 and not protocol_v2:
            raise ValueError("n_chains > 1 needs protocol_v2=True")
        preexec = None
        if pin_cpus and (worker_cpu is not None or broker_cpu is not None):
            raise ValueError("use either pin_cpus or worker_cpu/broker_cpu, not both")
        if pin_cpus:
            if not hasattr(os, "sched_setaffinity"):
                raise RuntimeError("CPU affinity pinning requested (pin_cpus=True) but os.sched_setaffinity is unavailable")
            avail = sorted(os.sched_getaffinity(0))
            need = max(1, int(workers))
            if len(avail) < need:
                raise RuntimeError(
                    f"requested cpu-{need} affinity pinning, but only {len(avail)} CPUs are available in affinity mask"
                )
            cpu_subset = set(avail[:need])
            preexec = lambda _s=cpu_subset: os.sched_setaffinity(0, _s)  # noqa: E731

        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            preexec_fn=preexec,
            capture_output=True,
            text=True,
            timeout=max_seconds + 15.0 if math.isfinite(max_seconds) and max_seconds > 0 else None,
        )
        res_json = out_dir / "result.json"
        if not res_json.is_file():
            raise RuntimeError(
                f"apin-broker failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        meta = json.loads(res_json.read_text(encoding="utf-8"))
        dim = int(meta["dim"])
        n_draws = int(meta["n_draws"])

        draws: np.ndarray | None = None
        draws_path = out_dir / "draws.bin"
        if draws_path.is_file() and n_draws > 0 and not meta.get("abstained", False):
            draws = np.frombuffer(draws_path.read_bytes(), dtype="<f8").reshape(n_draws, dim).astype(
                np.float64, copy=True
            )

        log_weights: np.ndarray | None = None
        lw_path = out_dir / "log_weights.bin"
        if lw_path.is_file() and meta.get("has_log_weights"):
            log_weights = np.frombuffer(lw_path.read_bytes(), dtype="<f8").astype(np.float64, copy=True)

        return BrokerResult(
            status=str(meta["status"]),
            error=meta.get("error"),
            dim=dim,
            n_draws=n_draws,
            draws=draws,
            log_weights=log_weights,
            n_density=int(meta["n_density"]),
            n_grad=int(meta["n_grad"]),
            n_hvp=int(meta["n_hvp"]),
            batch_calls=int(meta["batch_calls"]),
            oracle_roundtrips=int(meta["oracle_roundtrips"]),
            wall_seconds=float(meta["wall_seconds"]),
            eval_seconds=float(meta["eval_seconds"]),
            parallel_mode=str(meta["parallel_mode"]),
            requires=list(meta.get("requires", [])),
            budget_exceeded=bool(meta.get("budget_exceeded", False)),
            n_chains=int(meta.get("n_chains", 1) or 1),
            draws_per_chain=int(meta.get("draws_per_chain", n_draws) or 0),
            abstained=bool(meta.get("abstained", False)),
            abstain_reason=meta.get("abstain_reason"),
            diagnostics_json=meta.get("diagnostics_json"),
        )


def run_python_submission_via_broker(
    submission_path: Path | str,
    *,
    so_path: Path | str | None = None,
    data_path: Path | str | None = None,
    synthetic: str | None = None,
    affine_json: Path | str | None = None,
    target_json: Path | str | None = None,
    workers: int = 1,
    max_draws: int = 2000,
    max_evaluations: int = 100_000,
    max_seconds: float = 30.0,
    seed: int = 42,
    strict_sandbox: bool = True,
    pin_cpus: bool = False,
    protocol_v2: bool = False,
    n_chains: int = 1,
    worker_cpu: int | None = None,
    broker_cpu: int | None = None,
) -> BrokerResult:
    """Run a Python submission under `apin-broker` with OS confinement and NO AST import blocking."""
    sub = Path(submission_path).resolve()
    worker_script = (Path(__file__).resolve().parent / "v3_worker.py").resolve()
    # Launch v3_worker.py directly (not `-m apin_eval.v3_worker`) so apin_eval/__init__.py
    # does not import NumPy/OpenBLAS threads before `unshare(CLONE_NEWUSER)` runs.
    worker_cmd = [
        sys.executable,
        str(worker_script),
        "{fd}",
        "1" if strict_sandbox else "0",
        "{dim}",
        str(sub),
    ]
    from harness import worker_env

    return run_broker_worker(
        worker_cmd=worker_cmd,
        so_path=so_path,
        data_path=data_path,
        synthetic=synthetic,
        affine_json=affine_json,
        target_json=target_json,
        workers=workers,
        max_draws=max_draws,
        max_evaluations=max_evaluations,
        max_seconds=max_seconds,
        seed=seed,
        require_confinement=strict_sandbox,
        env=worker_env.sanitized_worker_env(),
        pin_cpus=pin_cpus,
        protocol_v2=protocol_v2,
        n_chains=n_chains,
        worker_cpu=worker_cpu,
        broker_cpu=broker_cpu,
    )


def run_native_executable_via_broker(
    executable_path: Path | str,
    extra_args: Sequence[str] = ("{fd}", "{dim}"),
    *,
    so_path: Path | str | None = None,
    data_path: Path | str | None = None,
    synthetic: str | None = None,
    affine_json: Path | str | None = None,
    target_json: Path | str | None = None,
    workers: int = 1,
    max_draws: int = 800,
    max_evaluations: int = 20_000,
    max_seconds: float = 30.0,
    seed: int = 42,
    strict_sandbox: bool = True,
    pin_cpus: bool = False,
    protocol_v2: bool = False,
    n_chains: int = 1,
    worker_cpu: int | None = None,
    broker_cpu: int | None = None,
) -> BrokerResult:
    """Run any native compiled binary under `apin-broker` via the trusted OS-confinement launcher."""
    from harness import worker_env

    exe = Path(executable_path).resolve()
    launcher = (Path(__file__).resolve().parent / "v3_worker.py").resolve()
    worker_cmd = [
        sys.executable,
        str(launcher),
        "--exec",
        "{fd}",
        "1" if strict_sandbox else "0",
        "{dim}",
        str(exe),
        *[str(a) for a in extra_args],
    ]
    return run_broker_worker(
        worker_cmd=worker_cmd,
        so_path=so_path,
        data_path=data_path,
        synthetic=synthetic,
        affine_json=affine_json,
        target_json=target_json,
        workers=workers,
        max_draws=max_draws,
        max_evaluations=max_evaluations,
        max_seconds=max_seconds,
        seed=seed,
        require_confinement=strict_sandbox,
        env=worker_env.sanitized_worker_env(),
        pin_cpus=pin_cpus,
        protocol_v2=protocol_v2,
        n_chains=n_chains,
        worker_cpu=worker_cpu,
        broker_cpu=broker_cpu,
    )


def run_native_rust_example_via_broker(
    *,
    so_path: Path | str | None = None,
    data_path: Path | str | None = None,
    synthetic: str | None = None,
    workers: int = 1,
    max_draws: int = 800,
    max_evaluations: int = 20_000,
    max_seconds: float = 30.0,
    seed: int = 42,
    strict_sandbox: bool = True,
    pin_cpus: bool = False,
) -> BrokerResult:
    """Run the shipped native Rust HMC worker (`apin-native-example`) under OS confinement."""
    exe = native_example_binary(build_if_missing=True)
    return run_native_executable_via_broker(
        exe,
        ("{fd}", "{dim}"),
        so_path=so_path,
        data_path=data_path,
        synthetic=synthetic,
        workers=workers,
        max_draws=max_draws,
        max_evaluations=max_evaluations,
        max_seconds=max_seconds,
        seed=seed,
        strict_sandbox=strict_sandbox,
        pin_cpus=pin_cpus,
    )


def bench_bridgestan_parallel(
    so_path: Path | str,
    data_path: Path | str | None = None,
    *,
    workers: int = 8,
    batch_size: int = 256,
    iters: int = 50,
    check_parity: bool = True,
) -> dict[str, Any]:
    """Run `apin-broker bench` on a real BridgeStan `.so` to measure cpu-1 vs cpu-N speedup & bit-exact parity."""
    bin_path = broker_binary(build_if_missing=True)
    cmd = [
        str(bin_path),
        "bench",
        "--so",
        str(Path(so_path).resolve()),
        "--workers",
        str(int(workers)),
        "--batch-size",
        str(int(batch_size)),
        "--iters",
        str(int(iters)),
    ]
    if data_path is not None:
        cmd.extend(["--data", str(Path(data_path).resolve())])
    if check_parity:
        cmd.append("--check-parity")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


__all__ = [
    "BrokerResult",
    "bench_bridgestan_parallel",
    "broker_binary",
    "native_example_binary",
    "run_broker_worker",
    "run_native_executable_via_broker",
    "run_native_rust_example_via_broker",
    "run_python_submission_via_broker",
]
