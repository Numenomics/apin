"""Persistent NDJSON client & `PFNSolver` adapters for the pure-Rust `pfn_v2_worker` engine.

Protocol: `numenomics.pfn_v2_worker.v1` (line-delimited JSON over stdin/stdout).
- Continuously drains worker stderr into a bounded ring buffer (zero pipe deadlock).
- Guards both stdin writes and stdout reads under `timeout_s` and synchronizes lifecycle
  and weight-cache checks atomically under a single re-entrant lock.
- Supports persistent session-cached `log_prob_posterior` and `log_prob_predictive` batch calls
  so `check_density_normalization` evaluates 1024-2048 points in a single IPC round-trip.
- Losslessly decodes strict-JSON non-finite float string markers (`"-inf"`, `"inf"`, `"nan"`).
- Exposes three zero-leakage contenders implementing `BasePFNSolver`:
  - `RustPFNV2TrackASolver`: Track-A `H123H7_H6b` (`normalized_posterior`, loads `FrozenPfnV2` weights)
  - `RustPFNV2TrackBSolver`: Track-B `H4H6a` (`normalized_posterior`, zero pretrained weights)
  - `RustPFNV2MartingaleSolver`: Track-A + Track-B `H5` (`posterior_sampler`, zero pretrained weights)
"""

from __future__ import annotations

import atexit
import collections
import json
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import (
    BasePFNSolver,
    PosteriorEstimate,
    PosteriorTask,
    PredictiveEstimate,
    PredictiveTask,
)

WORKER_PROTOCOL_VERSION = "numenomics.pfn_v2_worker.v1"


def _git_common_sibling_worker() -> Path | None:
    apin_root = Path(__file__).resolve().parents[2]
    dot_git = apin_root / ".git"
    if dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (apin_root / gitdir).resolve()
                for parent in gitdir.parents:
                    cand = parent / "numenomics" / "target" / "release" / "examples" / "pfn_v2_worker"
                    if cand.is_file():
                        return cand
        except OSError:
            return None
    return None


def resolve_pfn_v2_worker_bin() -> Path:
    """Locate the compiled Rust `pfn_v2_worker` binary without hardcoded user paths."""
    env = os.environ.get("NUMENOMICS_PFN_V2_WORKER")
    if env:
        return Path(env).expanduser().resolve()
    which = shutil.which("pfn_v2_worker")
    if which:
        return Path(which).resolve()
    sibling = (
        Path(__file__).resolve().parents[3]
        / "numenomics"
        / "target"
        / "release"
        / "examples"
        / "pfn_v2_worker"
    )
    if sibling.is_file():
        return sibling
    cwd_cand = Path.cwd() / "numenomics" / "target" / "release" / "examples" / "pfn_v2_worker"
    if cwd_cand.is_file():
        return cwd_cand
    wt_cand = _git_common_sibling_worker()
    if wt_cand is not None:
        return wt_cand
    return sibling


def has_pfn_v2_worker_bin() -> bool:
    return resolve_pfn_v2_worker_bin().is_file()


def _parse_json_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("-inf", "-infinity"):
            return float("-inf")
        if s in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if s == "nan":
            return float("nan")
        return float(s)
    if val is None:
        return float("nan")
    raise TypeError(f"cannot parse float marker from {val!r}")


def _parse_float_array(seq: Sequence[Any]) -> np.ndarray:
    return np.array([_parse_json_float(v) for v in seq], dtype=np.float64)


def _parse_draws_2d(raw: Any) -> np.ndarray:
    if not isinstance(raw, list) or not raw:
        raise ValueError("worker returned empty or non-list draws")
    return np.array(
        [[_parse_json_float(v) for v in row] for row in raw],
        dtype=np.float64,
    )


class RustPFNV2WorkerClient:
    """Thread-safe persistent NDJSON client wrapping the Rust `pfn_v2_worker` subprocess."""

    def __init__(
        self,
        command: Sequence[str] | Path | str | None = None,
        *,
        timeout_s: float = 120.0,
    ) -> None:
        if command is None:
            cmd = [str(resolve_pfn_v2_worker_bin())]
        elif isinstance(command, (str, Path)):
            cmd = [str(command)]
        else:
            cmd = [str(x) for x in command]
        self._cmd = cmd
        self._timeout_s = float(timeout_s)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_ring: collections.deque[str] = collections.deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._session_counter = 0
        self._loaded_weights: dict[str, str] = {}
        atexit.register(self.close)

    def _stderr_tail(self) -> str:
        text = "".join(self._stderr_ring).strip()
        return text[-500:] if len(text) > 500 else text

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._close_locked()
        exe = Path(self._cmd[0])
        if not exe.is_file() and shutil.which(self._cmd[0]) is None:
            raise FileNotFoundError(
                f"pfn_v2_worker binary not found at {self._cmd[0]!r}; "
                "set NUMENOMICS_PFN_V2_WORKER or build `cargo build --release --example pfn_v2_worker`"
            )
        proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._proc = proc
        self._loaded_weights.clear()
        self._stderr_ring.clear()

        def _drain_stderr(pipe: Any, ring: collections.deque[str]) -> None:
            try:
                for line in pipe:
                    ring.append(line[:256])
            except Exception:
                pass

        t = threading.Thread(
            target=_drain_stderr, args=(proc.stderr, self._stderr_ring), daemon=True
        )
        t.start()
        self._stderr_thread = t
        return proc

    def next_session_id(self, prefix: str = "s") -> str:
        with self._lock:
            self._session_counter += 1
            return f"{prefix}_{self._session_counter}"

    def _request_locked(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        line = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
        proc = self._ensure_started_locked()
        assert proc.stdin is not None and proc.stdout is not None

        resp_box: list[str | None] = [None]
        err_box: list[BaseException | None] = [None]

        def _exchange() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(line)
                proc.stdin.flush()
                resp_box[0] = proc.stdout.readline()
            except BaseException as exc:
                err_box[0] = exc

        io_thread = threading.Thread(target=_exchange, daemon=True)
        io_thread.start()
        io_thread.join(timeout=self._timeout_s)
        if io_thread.is_alive():
            self._close_locked(io_thread=io_thread)
            tail = self._stderr_tail()
            raise RuntimeError(
                f"pfn_v2_worker timed out after {self._timeout_s:.1f}s on op={payload.get('op')!r}"
                + (f"; stderr={tail!r}" if tail else "")
            )
        if err_box[0] is not None:
            exc = err_box[0]
            self._close_locked()
            tail = self._stderr_tail()
            raise RuntimeError(
                f"pfn_v2_worker I/O error on op={payload.get('op')!r}: {exc}"
                + (f"; stderr={tail!r}" if tail else "")
            ) from exc

        raw = resp_box[0]
        if not raw:
            rc = proc.poll()
            self._close_locked()
            tail = self._stderr_tail()
            raise RuntimeError(
                f"pfn_v2_worker exited unexpectedly (rc={rc}) on op={payload.get('op')!r}"
                + (f": {tail}" if tail else "")
            )

        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise RuntimeError(f"pfn_v2_worker returned non-dict response: {raw[:200]}")
        if not obj.get("ok", False):
            raise RuntimeError(f"pfn_v2_worker error on op={payload.get('op')!r}: {obj.get('error')}")
        return obj

    def request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Send one strict-JSON NDJSON request and return the parsed response dict."""
        with self._lock:
            return self._request_locked(payload)

    def ping(self) -> dict[str, Any]:
        return self.request({"op": "ping"})

    def ensure_weights_loaded(self, family_id: str, weights_path: Path | str) -> dict[str, Any] | None:
        """Atomically verify worker liveness and ensure `weights_path` is loaded in the active process."""
        resolved = str(Path(weights_path).expanduser().resolve())
        with self._lock:
            self._ensure_started_locked()
            if self._loaded_weights.get(family_id) == resolved:
                return None
            resp = self._request_locked(
                {"op": "load_weights", "family_id": family_id, "weights_path": resolved}
            )
            self._loaded_weights[family_id] = resolved
            return resp

    def _close_locked(self, *, io_thread: threading.Thread | None = None) -> None:
        proc = self._proc
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stderr_thread = None
        self._loaded_weights.clear()
        if proc is None:
            return
        # Terminate and reap the child process BEFORE closing pipes so any blocked
        # reader/writer thread immediately receives EOF/EPIPE instead of deadlocking
        # on CPython's TextIOWrapper buffer lock.
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        if io_thread is not None and io_thread.is_alive():
            io_thread.join(timeout=1.0)
        if stderr_thread is not None and stderr_thread.is_alive():
            stderr_thread.join(timeout=1.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def __enter__(self) -> RustPFNV2WorkerClient:
        with self._lock:
            self._ensure_started_locked()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class RustPFNV2TrackASolver(BasePFNSolver):
    """Pure-Rust Track-A (`H123H7_H6b`) normalized posterior contender via `pfn_v2_worker`."""

    method_id = "NumenomicsPFNV2_TrackA"
    capability = "normalized_posterior"
    access_contract = "pretrained_foundation"
    supports_param = True
    supports_log_prob = True
    supports_loop_budget = True
    supports_missing_mask = True
    supports_ood_score = True

    def __init__(
        self,
        *,
        weights_dir: Path | str | None = None,
        weights_map: Mapping[str, Path | str] | None = None,
        worker_command: Sequence[str] | Path | str | None = None,
        client: RustPFNV2WorkerClient | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._weights_dir = Path(weights_dir).expanduser().resolve() if weights_dir is not None else None
        self._weights_map = {str(k): Path(v).expanduser().resolve() for k, v in (weights_map or {}).items()}
        self._owns_client = client is None
        self._client = client if client is not None else RustPFNV2WorkerClient(worker_command, timeout_s=timeout_s)

    def _resolve_weights_path(self, family_id: str) -> Path | None:
        if family_id in self._weights_map:
            p = self._weights_map[family_id]
            return p if p.is_file() else None
        if self._weights_dir is not None:
            for name in (
                f"{family_id}.frozen_pfn_v2.json",
                f"{family_id}.frozen_pfn.v2.json",
                f"{family_id}.json",
            ):
                cand = self._weights_dir / name
                if cand.is_file():
                    return cand
        return None

    def prepare(self, family_id: str, train_tasks: Sequence[Any], *, seed: int) -> dict[str, Any]:
        # Frozen Rust weights are pre-exported; verify weight availability & preload into worker.
        wpath = self._resolve_weights_path(family_id)
        if wpath is None:
            return {"train_tasks": 0, "train_wall_s": 0.0, "weights_loaded": False}
        self._client.ensure_weights_loaded(family_id, wpath)
        return {"train_tasks": 0, "train_wall_s": 0.0, "weights_loaded": True}

    def infer_posterior(
        self,
        task: PosteriorTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PosteriorEstimate:
        ctx = task.visible_context()
        wpath = self._resolve_weights_path(ctx.family_id)
        if wpath is None:
            raise NotImplementedError(f"no FrozenPfnV2 weights found for family {ctx.family_id!r}")
        self._client.ensure_weights_loaded(ctx.family_id, wpath)
        sid = self._client.next_session_id("ta")
        resp = self._client.request(
            {
                "op": "infer_posterior",
                "mode": "frozen_flow",
                "family_id": ctx.family_id,
                "context_x": ctx.context_x.tolist(),
                "context_y": ctx.context_y.tolist(),
                "theta_dim": int(ctx.theta_dim),
                "context_mask": None if ctx.context_mask is None else ctx.context_mask.tolist(),
                "group_ids": None if ctx.group_ids is None else ctx.group_ids.tolist(),
                "n_draws": int(n_draws),
                "seed": int(rng.integers(2**31)),
                "loop_budget": None if loop_budget is None else int(loop_budget),
                "session_id": sid,
            }
        )
        resp_cap = resp.get("capability")
        if resp_cap != self.capability:
            raise ValueError(f"worker capability {resp_cap!r} != expected {self.capability!r}")
        draws = _parse_draws_2d(resp["draws"])
        ood_raw = resp.get("ood_score")
        ood = None if ood_raw is None else _parse_json_float(ood_raw)
        if ood is not None and not math.isfinite(ood):
            ood = None
        resids_raw = resp.get("loop_residuals")
        loop_resids: tuple[float, ...] | None = None
        if resids_raw:
            parsed_r = [_parse_json_float(v) for v in resids_raw]
            loop_resids = tuple(v for v in parsed_r if math.isfinite(v)) or None
        meta = dict(resp.get("metadata") or {})
        meta["method_id"] = self.method_id

        def _log_q_fn(pts: np.ndarray, session_id: str = sid) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
            r_lp = self._client.request(
                {"op": "log_prob_posterior", "session_id": session_id, "points": arr.tolist()}
            )
            return _parse_float_array(r_lp["log_q"])

        return PosteriorEstimate(
            draws=draws,
            capability="normalized_posterior",
            log_q_fn=_log_q_fn,
            ood_score=ood,
            loop_residuals=loop_resids,
            metadata=meta,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class RustPFNV2TrackBSolver(BasePFNSolver):
    """Pure-Rust Track-B (`H4H6a` LoFi-Schur + BIC-gated Born-Rule FTT) zero-asymmetry contender."""

    method_id = "NumenomicsPFNV2_TrackB"
    capability = "normalized_posterior"
    access_contract = "amortized_in_context"
    supports_raw_ppd = True
    supports_log_prob = True
    supports_missing_mask = True
    supports_ood_score = True

    def __init__(
        self,
        *,
        worker_command: Sequence[str] | Path | str | None = None,
        client: RustPFNV2WorkerClient | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else RustPFNV2WorkerClient(worker_command, timeout_s=timeout_s)

    def infer_predictive(
        self,
        task: PredictiveTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PredictiveEstimate:
        req = task.visible_request()
        sid = self._client.next_session_id("tb")
        resp = self._client.request(
            {
                "op": "infer_predictive",
                "mode": "lofi_ftt",
                "x_ctx": req.x_ctx.tolist(),
                "y_ctx": req.y_ctx.tolist(),
                "x_query": req.x_query.tolist(),
                "x_ctx_mask": None if req.x_ctx_mask is None else req.x_ctx_mask.tolist(),
                "x_query_mask": None if req.x_query_mask is None else req.x_query_mask.tolist(),
                "n_draws": int(n_draws),
                "seed": int(rng.integers(2**31)),
                "session_id": sid,
            }
        )
        resp_cap = resp.get("capability")
        if resp_cap != self.capability:
            raise ValueError(f"worker capability {resp_cap!r} != expected {self.capability!r}")
        draws = _parse_draws_2d(resp["draws"])
        ood_raw = resp.get("ood_score")
        ood = None if ood_raw is None else _parse_json_float(ood_raw)
        if ood is not None and not math.isfinite(ood):
            ood = None
        meta = dict(resp.get("metadata") or {})
        meta["method_id"] = self.method_id
        m_q = req.n_queries

        # Cache full marginal vector when evaluated at y_query_true to avoid m sequential IPC calls.
        # Protocol contract: `log_prob_predictive(marginal=true)` returns coordinate-wise 1D
        # marginal log densities p_j(y_j) independent of other coordinates in y_points.
        marg_cache: dict[tuple[float, ...], np.ndarray] = {}

        def _joint_batch_fn(pts: np.ndarray, session_id: str = sid) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
            r_lp = self._client.request(
                {
                    "op": "log_prob_predictive",
                    "session_id": session_id,
                    "y_points": arr.tolist(),
                    "marginal": False,
                }
            )
            return _parse_float_array(r_lp["joint_log_p"])

        def _joint_fn(y: np.ndarray, session_id: str = sid) -> float:
            y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
            key = tuple(float(v) for v in y_arr)
            val = float(_joint_batch_fn(y_arr[None, :], session_id=session_id)[0])
            if key not in marg_cache:
                r_m = self._client.request(
                    {
                        "op": "log_prob_predictive",
                        "session_id": session_id,
                        "y_points": [y_arr.tolist()],
                        "marginal": True,
                    }
                )
                marg_cache[key] = _parse_float_array(r_m["marginal_log_p"][0])
            return val

        def _marginal_fn(j: int, yj: float, session_id: str = sid) -> float:
            for key, cached in marg_cache.items():
                if len(key) == m_q and math.isclose(key[j], float(yj), rel_tol=0.0, abs_tol=1e-12):
                    return float(cached[j])
            probe = [0.0] * m_q
            probe[j] = float(yj)
            r_m = self._client.request(
                {
                    "op": "log_prob_predictive",
                    "session_id": session_id,
                    "y_points": [probe],
                    "marginal": True,
                }
            )
            return float(_parse_float_array(r_m["marginal_log_p"][0])[j])

        return PredictiveEstimate(
            draws=draws,
            capability="normalized_posterior",
            joint_log_prob_fn=_joint_fn,
            marginal_log_prob_fn=_marginal_fn,
            ood_score=ood,
            metadata=meta,
            joint_log_prob_batch_fn=_joint_batch_fn,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class RustPFNV2MartingaleSolver(BasePFNSolver):
    """Pure-Rust prior-free `H5` Bagged Antithetic Martingale Posterior contender (`posterior_sampler`)."""

    method_id = "NumenomicsPFNV2_Martingale"
    capability = "posterior_sampler"
    access_contract = "amortized_in_context"
    supports_param = True
    supports_raw_ppd = True

    def __init__(
        self,
        *,
        worker_command: Sequence[str] | Path | str | None = None,
        client: RustPFNV2WorkerClient | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else RustPFNV2WorkerClient(worker_command, timeout_s=timeout_s)

    def infer_posterior(
        self,
        task: PosteriorTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PosteriorEstimate:
        ctx = task.visible_context()
        resp = self._client.request(
            {
                "op": "infer_posterior",
                "mode": "martingale",
                "family_id": ctx.family_id,
                "context_x": ctx.context_x.tolist(),
                "context_y": ctx.context_y.tolist(),
                "theta_dim": int(ctx.theta_dim),
                "context_mask": None if ctx.context_mask is None else ctx.context_mask.tolist(),
                "group_ids": None if ctx.group_ids is None else ctx.group_ids.tolist(),
                "n_draws": int(n_draws),
                "seed": int(rng.integers(2**31)),
                "loop_budget": None if loop_budget is None else int(loop_budget),
                "session_id": self._client.next_session_id("ma"),
            }
        )
        resp_cap = resp.get("capability")
        if resp_cap != self.capability:
            raise ValueError(f"worker capability {resp_cap!r} != expected {self.capability!r}")
        draws = _parse_draws_2d(resp["draws"])
        meta = dict(resp.get("metadata") or {})
        meta["method_id"] = self.method_id
        return PosteriorEstimate(
            draws=draws,
            capability="posterior_sampler",
            metadata=meta,
        )

    def infer_predictive(
        self,
        task: PredictiveTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PredictiveEstimate:
        req = task.visible_request()
        resp = self._client.request(
            {
                "op": "infer_predictive",
                "mode": "martingale",
                "x_ctx": req.x_ctx.tolist(),
                "y_ctx": req.y_ctx.tolist(),
                "x_query": req.x_query.tolist(),
                "x_ctx_mask": None if req.x_ctx_mask is None else req.x_ctx_mask.tolist(),
                "x_query_mask": None if req.x_query_mask is None else req.x_query_mask.tolist(),
                "n_draws": int(n_draws),
                "seed": int(rng.integers(2**31)),
                "session_id": self._client.next_session_id("mb"),
            }
        )
        resp_cap = resp.get("capability")
        if resp_cap != self.capability:
            raise ValueError(f"worker capability {resp_cap!r} != expected {self.capability!r}")
        draws = _parse_draws_2d(resp["draws"])
        meta = dict(resp.get("metadata") or {})
        meta["method_id"] = self.method_id
        return PredictiveEstimate(
            draws=draws,
            capability="posterior_sampler",
            metadata=meta,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
