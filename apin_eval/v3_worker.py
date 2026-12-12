"""OS-confined Python worker for apin v3 (NO AST `ALLOWED_IMPORTS` blocking).

Per V3_SPEC Section 4.1:
- OS confinement (private user/PID/IPC/net namespaces + Landlock + seccomp) +
  parent-owned metered oracle is the sole security boundary on CPU.
- Confinement runs BEFORE importing NumPy/SciPy so the process is strictly
  single-threaded when calling `unshare(CLONE_NEWUSER | CLONE_NEWPID | ...)`.
- After confinement, Landlock blocks reading the `apin` repo (`harness/` etc.);
  this worker is therefore 100% self-contained for the wire protocol.
- Python submissions may freely import `numpy`, `scipy`, `jax`, `torch`, etc.

Protocol: v1 (`TAG_CMD_APPROXIMATE`, `(draws, log_weights)` reply) and v2
(`TAG_CMD_APPROXIMATE_V2`: `(C, N, D)` multi-chain draws, honest abstention via
`raise Abstain(reason)` or `{"abstain": True, "reason": ...}`, and a `diagnostics` JSON blob).
The codec lives in `harness/v2_ipc.py` (stdlib-only at import time).

Usage:
    python apin_eval/v3_worker.py <fd> <strict:0|1> <dim> <submission_path>
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import struct
import sys
import traceback
from pathlib import Path
from typing import Any, NamedTuple

# Ensure repo root is on sys.path ONLY before confinement (to import harness.ns & harness.sandbox).
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from harness import ns, sandbox
from harness import v2_ipc as ipc

_HDR = ipc.FRAME_HDR
_APPROX_CMD = ipc.APPROX_CMD
_APPROX_HDR = ipc.APPROX_HDR

TAG_HANDSHAKE_READY = ipc.TAG_HANDSHAKE_READY
TAG_WORKER_CONFINED = ipc.TAG_WORKER_CONFINED
TAG_CMD_QUIT = ipc.TAG_CMD_QUIT
TAG_CMD_APPROXIMATE = ipc.TAG_CMD_APPROXIMATE
TAG_CMD_APPROXIMATE_V2 = ipc.TAG_CMD_APPROXIMATE_V2
TAG_OP_DENSITY = ipc.TAG_OP_DENSITY
TAG_OP_GRAD = ipc.TAG_OP_GRAD
TAG_OP_HVP = ipc.TAG_OP_HVP
TAG_OP_DENSITY_BATCH = ipc.TAG_OP_DENSITY_BATCH
TAG_OP_GRAD_BATCH = ipc.TAG_OP_GRAD_BATCH
TAG_VAL_DENSITY = ipc.TAG_VAL_DENSITY
TAG_VAL_GRAD = ipc.TAG_VAL_GRAD
TAG_VAL_HVP = ipc.TAG_VAL_HVP
TAG_VAL_DENSITY_BATCH = ipc.TAG_VAL_DENSITY_BATCH
TAG_VAL_GRAD_BATCH = ipc.TAG_VAL_GRAD_BATCH
TAG_RESP_ERR = ipc.TAG_RESP_ERR
TAG_RESP_SETUP_ERR = ipc.TAG_RESP_SETUP_ERR
TAG_RESP_APPROX_BIN = ipc.TAG_RESP_APPROX_BIN
TAG_RESP_APPROX_V2_BIN = ipc.TAG_RESP_APPROX_V2_BIN
TAG_ERR_BUDGET = ipc.TAG_ERR_BUDGET
TAG_ERR_CAP = ipc.TAG_ERR_CAP
TAG_ERR_VALUE = ipc.TAG_ERR_VALUE
TAG_ERR_RUNTIME = ipc.TAG_ERR_RUNTIME
Abstain = ipc.Abstain


class WorkerBudget(NamedTuple):
    max_draws: int
    max_evaluations: int
    max_seconds: float
    n_chains: int = 1


class BrokerOracleError(RuntimeError):
    """Raised when the parent broker returns an oracle error frame."""


class BrokerBudgetExceeded(BrokerOracleError):
    """Raised when the parent broker returns TAG_ERR_BUDGET."""


class BrokerCapabilityError(BrokerOracleError):
    """Raised when the parent broker returns TAG_ERR_CAP."""


def _send_frame(sock: socket.socket, tag: int, payload: bytes) -> None:
    sock.sendall(_HDR.pack(tag, len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if k == 0:
            raise EOFError(f"peer closed after {got} of {n} bytes")
        got += k
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    hdr = _recv_exact(sock, _HDR.size)
    tag, length = _HDR.unpack(hdr)
    payload = _recv_exact(sock, length) if length else b""
    return tag, payload


def _decode_approx_cmd(payload: bytes, tag: int = TAG_CMD_APPROXIMATE) -> tuple[WorkerBudget, int]:
    cmd = ipc.decode_approx_cmd(tag, payload)
    return WorkerBudget(cmd.max_draws, cmd.max_evaluations, cmd.max_seconds, max(1, cmd.n_chains)), cmd.seed


def _encode_approx_result(raw: Any, np: Any) -> bytes:
    f64 = np.dtype("<f8")
    if not (isinstance(raw, tuple) and len(raw) == 2):
        raise ValueError(f"approximate() must return (draws, log_weights or None), got {type(raw).__name__}")
    draws_raw, lw_raw = raw
    draws = np.ascontiguousarray(np.asarray(draws_raw, dtype=np.float64), dtype=f64)
    if draws.ndim != 2:
        raise ValueError(f"draws must be 2D (n_draws, dim), got shape {draws.shape}")
    n, dim = draws.shape
    parts = [_APPROX_HDR.pack(n, dim, 0 if lw_raw is None else 1), draws.tobytes()]
    if lw_raw is not None:
        lw = np.ascontiguousarray(np.asarray(lw_raw, dtype=np.float64), dtype=f64)
        if lw.shape != (n,):
            raise ValueError(f"log_weights must have shape ({n},), got {lw.shape}")
        parts.append(lw.tobytes())
    return b"".join(parts)


class V3RemoteOracle:
    """Black-box metered oracle speaking directly to `apin-broker` over AF_UNIX."""

    def __init__(self, sock: socket.socket, dim: int, np: Any) -> None:
        self._sock = sock
        self.dim = int(dim)
        self._np = np
        self._f64 = np.dtype("<f8")

    def _call(self, op_tag: int, payload: bytes, expected_tag: int) -> bytes:
        _send_frame(self._sock, op_tag, payload)
        tag, resp = _recv_frame(self._sock)
        if tag == expected_tag:
            return resp
        msg = resp.decode("utf-8", errors="replace")
        if tag == TAG_ERR_BUDGET:
            raise BrokerBudgetExceeded(msg)
        if tag == TAG_ERR_CAP:
            raise BrokerCapabilityError(msg)
        if tag == TAG_ERR_VALUE:
            raise ValueError(msg)
        if tag == TAG_ERR_RUNTIME:
            raise BrokerOracleError(msg)
        raise BrokerOracleError(f"unexpected oracle reply tag {tag}: {msg}")

    def log_density(self, theta: Any) -> float:
        x = self._np.ascontiguousarray(self._np.asarray(theta, dtype=self._np.float64), dtype=self._f64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        resp = self._call(TAG_OP_DENSITY, x.tobytes(), TAG_VAL_DENSITY)
        return float(struct.unpack("<d", resp)[0])

    def log_density_gradient(self, theta: Any) -> tuple[float, Any]:
        x = self._np.ascontiguousarray(self._np.asarray(theta, dtype=self._np.float64), dtype=self._f64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        resp = self._call(TAG_OP_GRAD, x.tobytes(), TAG_VAL_GRAD)
        lp = float(struct.unpack_from("<d", resp, 0)[0])
        grad = self._np.frombuffer(resp, dtype=self._f64, count=self.dim, offset=8).astype(self._np.float64, copy=True)
        return lp, grad

    def hvp(self, theta: Any, v: Any) -> tuple[float, Any]:
        x = self._np.ascontiguousarray(self._np.asarray(theta, dtype=self._np.float64), dtype=self._f64)
        w = self._np.ascontiguousarray(self._np.asarray(v, dtype=self._np.float64), dtype=self._f64)
        if x.shape != (self.dim,) or w.shape != (self.dim,):
            raise ValueError(f"expected shapes ({self.dim},), got {x.shape} and {w.shape}")
        resp = self._call(TAG_OP_HVP, x.tobytes() + w.tobytes(), TAG_VAL_HVP)
        lp = float(struct.unpack_from("<d", resp, 0)[0])
        hv = self._np.frombuffer(resp, dtype=self._f64, count=self.dim, offset=8).astype(self._np.float64, copy=True)
        return lp, hv

    def log_density_batch(self, thetas: Any) -> Any:
        x = self._np.ascontiguousarray(self._np.asarray(thetas, dtype=self._np.float64), dtype=self._f64)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected shape (B, {self.dim}), got {x.shape}")
        resp = self._call(TAG_OP_DENSITY_BATCH, x.tobytes(), TAG_VAL_DENSITY_BATCH)
        return self._np.frombuffer(resp, dtype=self._f64, count=x.shape[0]).astype(self._np.float64, copy=True)

    def log_density_gradient_batch(self, thetas: Any) -> tuple[Any, Any]:
        x = self._np.ascontiguousarray(self._np.asarray(thetas, dtype=self._np.float64), dtype=self._f64)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected shape (B, {self.dim}), got {x.shape}")
        n = x.shape[0]
        resp = self._call(TAG_OP_GRAD_BATCH, x.tobytes(), TAG_VAL_GRAD_BATCH)
        lps = self._np.frombuffer(resp, dtype=self._f64, count=n, offset=0).astype(self._np.float64, copy=True)
        grads = (
            self._np.frombuffer(resp, dtype=self._f64, count=n * self.dim, offset=n * 8)
            .reshape(n, self.dim)
            .astype(self._np.float64, copy=True)
        )
        return lps, grads


def _load_submission(path: Path) -> Any:
    """Load submission module directly — NO AST ALLOWED_IMPORTS restriction."""
    spec = importlib.util.spec_from_file_location("_apin_v3_submission", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load submission from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_apin_v3_submission"] = mod
    spec.loader.exec_module(mod)
    return mod


def _confine(sub_path: Path, sock: socket.socket, strict: bool) -> dict[str, Any]:
    if not strict:
        return {"active": False, "mode": "unconfined"}
    # Must happen BEFORE importing numpy/scipy so unshare(CLONE_NEWUSER) runs single-threaded.
    ns.enter_private_namespaces(holder_closes=(sock,))
    rep = sandbox.confine_worker(sub_path, mode="strict")
    ns.install_worker_guard()
    ns.limit_file_size()
    ns.limit_address_space()
    return {
        "active": bool(rep.get("active") is True and os.getpid() == 1),
        "pid_namespace": os.getpid() == 1,
        "landlock_abi": rep.get("landlock_abi"),
        "network_guard": bool(rep.get("network_guard")),
    }


def _run_confined_native(args: list[str]) -> None:
    """Trusted OS-confinement launcher for native compiled executables (Rust/C++/Julia).

    Enters private namespaces, installs strict Landlock + seccomp + rlimits, sends
    `TAG_WORKER_CONFINED` from trusted code, then `execv`s the native binary with
    the inherited socket FD and `APIN_PRECONFINED=1`.
    """
    if len(args) < 4:
        raise SystemExit(
            "usage: python apin_eval/v3_worker.py --exec <fd> <strict:0|1> <dim> <native_binary> [args...]"
        )
    fd = int(args[0])
    strict = args[1] == "1"
    native_bin = Path(args[3]).resolve()
    extra_args = args[4:]

    sock = socket.socket(fileno=fd)
    try:
        conf_report = _confine(native_bin, sock, strict)
        conf_report["native"] = True
        _send_frame(sock, TAG_WORKER_CONFINED, json.dumps(conf_report).encode("utf-8"))
    except BaseException as exc:
        _send_frame(sock, TAG_RESP_SETUP_ERR, f"{type(exc).__name__}: {exc}".encode("utf-8"))
        sock.close()
        return

    # Hand the open socket FD to the confined native binary across execv.
    raw_fd = sock.detach()
    os.set_inheritable(raw_fd, True)
    env = dict(os.environ)
    env["APIN_PRECONFINED"] = "1"
    os.execve(str(native_bin), [str(native_bin), *extra_args], env)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--exec":
        _run_confined_native(args[1:])
        return
    if len(args) < 4:
        raise SystemExit("usage: python apin_eval/v3_worker.py <fd> <strict:0|1> <dim> <submission_path>")
    fd = int(args[0])
    strict = args[1] == "1"
    dim = int(args[2])
    sub_path = Path(args[3]).resolve()

    sock = socket.socket(fileno=fd)

    try:
        conf_report = _confine(sub_path, sock, strict)
        _send_frame(sock, TAG_WORKER_CONFINED, json.dumps(conf_report).encode("utf-8"))
    except BaseException as exc:
        _send_frame(sock, TAG_RESP_SETUP_ERR, f"{type(exc).__name__}: {exc}".encode("utf-8"))
        sock.close()
        return

    # Safe to import numpy/scipy AFTER strict Landlock + seccomp confinement is active!
    import numpy as np

    try:
        mod = _load_submission(sub_path)
        approx_fn = getattr(mod, "approximate", None)
        if not callable(approx_fn):
            raise ValueError("submission must define callable approximate(oracle, budget, rng)")
        requires = list(getattr(mod, "requires", ["grad"]))
        _send_frame(sock, TAG_HANDSHAKE_READY, json.dumps({"requires": requires}).encode("utf-8"))
    except BaseException as exc:
        _send_frame(sock, TAG_RESP_ERR, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}".encode("utf-8"))
        sock.close()
        return

    try:
        tag, payload = _recv_frame(sock)
        if tag not in (TAG_CMD_APPROXIMATE, TAG_CMD_APPROXIMATE_V2):
            raise ValueError(f"expected TAG_CMD_APPROXIMATE or TAG_CMD_APPROXIMATE_V2, got {tag}")
        version = 2 if tag == TAG_CMD_APPROXIMATE_V2 else 1
        budget, seed = _decode_approx_cmd(payload, tag)
        oracle = V3RemoteOracle(sock, dim, np)
        rng = np.random.default_rng(seed)
        try:
            raw_out = approx_fn(oracle, budget, rng)
        except Abstain as ab:
            if version == 1:
                raise
            raw_out = {"abstain": True, "reason": ab.reason, "diagnostics": ab.diagnostics}
        if version == 1 and isinstance(raw_out, tuple):
            out_tag, bin_payload = TAG_RESP_APPROX_BIN, _encode_approx_result(raw_out, np)
        else:
            out_tag, bin_payload = ipc.encode_submission_output(raw_out, version=version, dim=dim)
        _send_frame(sock, out_tag, bin_payload)
        try:
            qtag, _ = _recv_frame(sock)
            _ = qtag == TAG_CMD_QUIT
        except Exception:
            pass
    except BaseException as exc:
        try:
            _send_frame(sock, TAG_RESP_ERR, f"{type(exc).__name__}: {exc}".encode("utf-8"))
        except Exception:
            pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()
