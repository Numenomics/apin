"""Isolated worker for Track O: one confined child process per replicate, one parent-owned oracle.

    check_strict_sandbox_available() -> dict     SetupError unless strict Landlock + seccomp work here
    run_isolated_approximate(target, path, budget, seed=..., cost_weights=...) -> IsolatedApproxResult

The parent owns the target, the `Counter`, the budget, the clock, the cost weights and the
verdict. The child holds only a socket, a remote oracle, a three-field budget and the submission.
When this file runs as the worker (`python -m harness.v2_ipc`), it imports the standard library,
NumPy, `harness.sandbox` and `harness.worker_env` only: never bridgestan, `shapes`, `reference` or
`logdensity` (which holds `Counter`). Parent-only modules are imported inside parent functions.

Wire protocol (both directions): frames of `<BI` (tag uint8, length uint32) + payload, at most
MAX_FRAME_BYTES. The parent checks the length before it reads the payload.

    INIT       child confines itself (strict: sandbox.confine_worker(path, mode="strict")) before
               it imports the submission, then sends TAG_WORKER_CONFINED. A failure before that
               frame is TAG_RESP_SETUP_ERR, which the parent turns into SetupError. After that
               frame the parent never reads anything as a setup error.
    DECLARE    child loads the submission, checks `approximate(oracle, budget, rng)`, reads
               `requires` (default ["grad"]) and sends TAG_HANDSHAKE_READY {"requires": [...]}.
    AUTHORIZE  parent rejects any oracle frame before READY (no target call is made) and a second
               READY; validates `requires` against ALLOWED_REQUIRES ([] -> density_only,
               ["grad"] -> gradients, "hvp" adds Hessian-vector products; "hess" is unpriced and
               refused); builds the Counter; sends TAG_CMD_APPROXIMATE with exactly
               (max_draws, max_evaluations, max_seconds, seed).
    RUNNING    parent serves the oracle ops below (TAG_ERR_CAP for a gradient under density_only,
               an HVP not declared in `requires`, and every Hessian call). The child ends with
               TAG_RESP_APPROX_BIN or TAG_RESP_ERR.
    DECODE     parent checks the `<III` header (n_draws, dim, has_log_weights) and the exact byte
               length before it decodes, normalizes the weights once, checks the sticky
               `counter.exceeded`, and prices the run with the parent's cost weights.

Oracle ops (little-endian float64 payloads; d = dim, B = rows in a batch):

    TAG_OP_DENSITY        theta (d)          -> TAG_VAL_DENSITY        lp (1)
    TAG_OP_GRAD           theta (d)          -> TAG_VAL_GRAD           lp (1) + grad (d)
    TAG_OP_HVP            theta (d) + v (d)  -> TAG_VAL_HVP            lp (1) + H v (d)
    TAG_OP_DENSITY_BATCH  thetas (B * d)     -> TAG_VAL_DENSITY_BATCH  lps (B)
    TAG_OP_GRAD_BATCH     thetas (B * d)     -> TAG_VAL_GRAD_BATCH     lps (B) + grads (B * d)

A batch is billed exactly like B scalar calls: the parent evaluates it row by row through the
same Counter methods, so every row is charged, checked against max_evaluations and the deadline,
and recorded for C2 provenance. The first row that hits BudgetExceeded or CapabilityError ends
the batch with that error frame (the rows before it stay billed; `counter.exceeded` is sticky).
A batch has 1 <= B <= MAX_BATCH_ROWS finite rows and at most MAX_CONTROL_FRAME_BYTES of request.

One absolute monotonic deadline (`time.monotonic() + budget.max_seconds`) covers the handshake,
every partial socket read and write, the whole run and the response. A worker that is not done
by then is stopped, its whole process group killed and the direct child reaped.
"""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import ns, sandbox, worker_env

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------

TAG_HANDSHAKE_READY = 2
TAG_WORKER_CONFINED = 3
TAG_CMD_QUIT = 5
TAG_CMD_APPROXIMATE = 6

TAG_OP_DENSITY = 10
TAG_OP_GRAD = 11
TAG_OP_HVP = 12
TAG_OP_HESS = 13
TAG_OP_DENSITY_BATCH = 14
TAG_OP_GRAD_BATCH = 15
ORACLE_OPS = (TAG_OP_DENSITY, TAG_OP_GRAD, TAG_OP_HVP, TAG_OP_HESS, TAG_OP_DENSITY_BATCH, TAG_OP_GRAD_BATCH)

TAG_VAL_DENSITY = 20
TAG_VAL_GRAD = 21
TAG_VAL_HVP = 22
TAG_VAL_DENSITY_BATCH = 24
TAG_VAL_GRAD_BATCH = 25

TAG_RESP_ERR = 31
TAG_RESP_SETUP_ERR = 32
TAG_RESP_APPROX_BIN = 33
TAG_RESP_TREE = 34  # a lane result as a tree (encode_tree)
TAG_RESP_VEC = 35  # a C3 transform result: raw little-endian float64

# Component lanes (Pass 3). One command per seam; the parent observes every boundary.
TAG_CMD_C1_ADAPT = 7  # adapt_metric(oracle, budget, rng) -> (metric_tuning, x0)
TAG_CMD_C3_ADAPT = 8  # adapt_transport(oracle, budget, rng) -> (transport_tuning, z0)
TAG_CMD_C2_INIT = 50  # init_kernel(warmup_state, rng), no oracle -> (tuning, chain0, betas, aux_spec)
TAG_CMD_C2_STEP = 51  # transition(tuning, chain, oracle, rng) -> next chain
TAG_CMD_C3_LOAD = 52  # hand a frozen transport_tuning to a transform-only worker
TAG_CMD_C3_FORWARD = 53  # z -> (theta, log|det J|)
TAG_CMD_C3_INVERSE = 54  # theta -> z
TAG_CMD_C3_PULLBACK_GRAD = 55  # (z, grad_theta) -> grad_z

TAG_ERR_BUDGET = 40
TAG_ERR_CAP = 41
TAG_ERR_VALUE = 42
TAG_ERR_RUNTIME = 43

MAX_FRAME_BYTES = 64 * 1024 * 1024
MAX_MESSAGE_CHARS = 4000
_HDR = struct.Struct("<BI")
_APPROX_CMD = struct.Struct("<QQdQ")  # max_draws, max_evaluations, max_seconds, seed
_APPROX_HDR = struct.Struct("<III")  # n_draws, dim, has_log_weights
_F64 = np.dtype("<f8")

# Capabilities a submission may declare (each priced in models/costs.json: r_grad, r_hvp), and
# every capability name the protocol knows. "hess" is known but unpriced, so it is refused.
ALLOWED_REQUIRES = ("grad", "hvp")
KNOWN_REQUIRES = ("grad", "hvp", "hess")
# Rows in one batched oracle call. The request is also bounded by MAX_CONTROL_FRAME_BYTES.
MAX_BATCH_ROWS = 16384
REAP_GRACE_S = 0.5
KILL_GRACE_S = 0.05


class WorkerBudget(NamedTuple):
    """Everything the worker learns about its budget. Never a cost weight."""

    max_draws: int
    max_evaluations: int
    max_seconds: float


class WorkerError(RuntimeError):
    """The submission raised, or failed to load, inside the worker (a candidate failure)."""


class _WireError(Exception):
    pass


class _PeerClosed(_WireError):
    pass


class _FrameTooLarge(_WireError):
    pass


class _DeadlineHit(_WireError):
    pass


class _Truncated(_WireError):
    """The peer closed in the middle of a frame (a malformed frame, never a clean close)."""


def __getattr__(name: str):
    # Parent-side names, resolved lazily so the worker never imports logdensity or real_gate.
    if name in ("BudgetExceeded", "CapabilityError", "ContractError", "Counter"):
        from . import logdensity

        return getattr(logdensity, name)
    if name == "SetupError":
        from .real_gate import SetupError

        return SetupError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise _DeadlineHit("wall-clock deadline exceeded")
    return remaining


def _send_all(sock: socket.socket, data: bytes, deadline: float | None) -> None:
    """Write all of `data`; every partial write is bounded by the same absolute deadline."""
    view = memoryview(data)
    off = 0
    while off < len(view):
        sock.settimeout(_remaining(deadline))
        try:
            n = sock.send(view[off:])
        except socket.timeout as exc:
            raise _DeadlineHit("wall-clock deadline exceeded") from exc
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise _PeerClosed(str(exc)) from exc
        off += n


def _recv_exact(sock: socket.socket, n: int, deadline: float | None) -> bytearray:
    """Read exactly n bytes; before every recv() the time left to the deadline is recomputed."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        sock.settimeout(_remaining(deadline))
        try:
            k = sock.recv_into(view[got:], min(n - got, 1 << 20))
        except socket.timeout as exc:
            raise _DeadlineHit("wall-clock deadline exceeded") from exc
        except ConnectionResetError as exc:
            raise _PeerClosed(str(exc)) from exc
        if k == 0:
            raise _PeerClosed(f"peer closed the connection after {got} of {n} bytes")
        got += k
    return buf


def _send_frame(sock: socket.socket, tag: int, payload: bytes, deadline: float | None) -> None:
    if len(payload) > MAX_FRAME_BYTES:
        raise _FrameTooLarge(f"frame of {len(payload)} bytes exceeds {MAX_FRAME_BYTES}")
    _send_all(sock, _HDR.pack(tag, len(payload)) + payload, deadline)


# Frames other than the result (and the parent's own commands) are small: a worker cannot make
# the parent hold megabytes of handshake, error text or oracle requests.
MAX_CONTROL_FRAME_BYTES = 1024 * 1024
# Lane trees (C2 chain states and step results, C3 tunings) are bounded by one shared limit in both
# directions, so a worker cannot send a state the parent would refuse to send back (the C2 step
# loop echoes the chain), and a tree never asks for more than LANE_TREE_BYTES of memory per frame.
LANE_TREE_BYTES = 16 * 1024 * 1024
# A batched gradient reply carries B * (1 + d) values for a request of B * d (at most
# MAX_CONTROL_FRAME_BYTES), so it is at most twice the control limit.
_TAG_LIMITS = {TAG_RESP_APPROX_BIN: MAX_FRAME_BYTES, TAG_RESP_TREE: LANE_TREE_BYTES,
               TAG_CMD_C2_INIT: LANE_TREE_BYTES, TAG_CMD_C2_STEP: LANE_TREE_BYTES,
               TAG_CMD_C3_LOAD: LANE_TREE_BYTES, TAG_VAL_GRAD_BATCH: 2 * MAX_CONTROL_FRAME_BYTES}


def _recv_frame(sock: socket.socket, deadline: float | None, max_bytes: int = MAX_FRAME_BYTES) -> tuple[int, bytes]:
    """One frame. A close before its first byte is _PeerClosed; a close inside it is _Truncated.
    The length limit depends on the tag: MAX_FRAME_BYTES for a result, MAX_CONTROL_FRAME_BYTES
    otherwise (oracle requests take 8 bytes per coordinate: room for 131072 dimensions)."""
    try:
        first = _recv_exact(sock, 1, deadline)
    except _PeerClosed:
        raise
    try:
        rest = _recv_exact(sock, _HDR.size - 1, deadline)
        tag, length = _HDR.unpack(bytes(first + rest))
        max_bytes = min(max_bytes, _TAG_LIMITS.get(tag, MAX_CONTROL_FRAME_BYTES))
        if length > max_bytes:  # checked before a single payload byte is allocated or read
            raise _FrameTooLarge(f"frame tag {tag} announces {length} bytes, over the {max_bytes}-byte limit")
        return tag, bytes(_recv_exact(sock, length, deadline)) if length else b""
    except _PeerClosed as exc:
        raise _Truncated(f"truncated frame: {exc}") from exc


def recv_frame(sock: socket.socket, deadline: float) -> tuple[int, bytes]:
    """Parent-side frame read: BudgetExceeded at the deadline, ContractError on a bad frame.
    A clean close between frames raises EOFError; a close inside a frame is a ContractError."""
    from .logdensity import BudgetExceeded, ContractError

    try:
        return _recv_frame(sock, deadline)
    except _DeadlineHit as exc:
        raise BudgetExceeded("wall-clock deadline exceeded") from exc
    except (_FrameTooLarge, _Truncated) as exc:
        raise ContractError(str(exc)) from exc
    except _PeerClosed as exc:
        raise EOFError(f"worker closed the connection: {exc}") from exc


def send_frame(sock: socket.socket, tag: int, payload: bytes, deadline: float) -> None:
    """Parent-side frame write under the same deadline contract as recv_frame."""
    from .logdensity import BudgetExceeded, ContractError

    try:
        _send_frame(sock, tag, payload, deadline)
    except _DeadlineHit as exc:
        raise BudgetExceeded("wall-clock deadline exceeded") from exc
    except _FrameTooLarge as exc:
        raise ContractError(str(exc)) from exc
    except _PeerClosed as exc:
        raise EOFError(f"worker closed the connection: {exc}") from exc


def encode_approximate_command(budget: Any, seed: int) -> bytes:
    """TAG_CMD_APPROXIMATE payload: exactly (max_draws, max_evaluations, max_seconds, seed)."""
    return _APPROX_CMD.pack(int(budget.max_draws), int(budget.max_evaluations), float(budget.max_seconds),
                            int(seed) & 0xFFFFFFFFFFFFFFFF)


def decode_approximate_command(payload: bytes) -> tuple[WorkerBudget, int]:
    if len(payload) != _APPROX_CMD.size:
        raise ValueError(f"approximate command must be {_APPROX_CMD.size} bytes, got {len(payload)}")
    max_draws, max_evals, max_seconds, seed = _APPROX_CMD.unpack(payload)
    return WorkerBudget(int(max_draws), int(max_evals), float(max_seconds)), int(seed)


def encode_approx_result(raw: Any) -> bytes:
    """Worker side: `(draws, log_weights | None)` -> TAG_RESP_APPROX_BIN payload. The pair is the
    ABI (autoresearch/lanes/O/program.md); anything else is the candidate's error."""
    if not (isinstance(raw, tuple) and len(raw) == 2):
        raise ValueError(f"approximate() must return (draws, log_weights or None), got {type(raw).__name__}")
    draws_raw, lw_raw = raw
    draws = np.ascontiguousarray(np.asarray(draws_raw, dtype=np.float64), dtype=_F64)
    if draws.ndim != 2:
        raise ValueError(f"draws must be a 2D array (n_draws, dim), got shape {draws.shape}")
    n, dim = draws.shape
    if n >= 2**32 or dim >= 2**32:
        raise ValueError("draws are too large to send")
    parts = [_APPROX_HDR.pack(n, dim, 0 if lw_raw is None else 1), draws.tobytes()]
    if lw_raw is not None:
        lw = np.ascontiguousarray(np.asarray(lw_raw, dtype=np.float64), dtype=_F64)
        if lw.shape != (n,):
            raise ValueError(f"log_weights must have shape ({n},), got {lw.shape}")
        parts.append(lw.tobytes())
    return b"".join(parts)


def decode_approx_result(payload: bytes, dim: int, max_draws: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Parent side: check header and exact length before decoding any array."""
    from .logdensity import ContractError

    if len(payload) < _APPROX_HDR.size:
        raise ContractError(f"approximate() result frame is {len(payload)} bytes, shorter than its header")
    n, got_dim, has_lw = _APPROX_HDR.unpack_from(payload, 0)
    if has_lw not in (0, 1):
        raise ContractError(f"has_log_weights must be 0 or 1, got {has_lw}")
    if got_dim != dim:
        raise ContractError(f"draws have dim {got_dim}, the target has {dim}")
    if not 2 <= n <= max_draws:
        raise ContractError(f"draw count N={n} outside [2, {max_draws}]")
    expected = _APPROX_HDR.size + n * dim * 8 + (n * 8 if has_lw else 0)
    if len(payload) != expected:
        raise ContractError(f"approximate() result frame is {len(payload)} bytes, expected {expected}")
    draws = np.frombuffer(payload, dtype=_F64, count=n * dim, offset=_APPROX_HDR.size).reshape(n, dim)
    draws = draws.astype(np.float64, copy=True)
    lw = None
    if has_lw:
        lw = np.frombuffer(payload, dtype=_F64, count=n, offset=_APPROX_HDR.size + n * dim * 8)
        lw = lw.astype(np.float64, copy=True)
    return draws, lw


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def _err_payload(exc: BaseException) -> bytes:
    return _json_bytes({"kind": type(exc).__name__, "message": str(exc)[:MAX_MESSAGE_CHARS]})


def _parse_err(payload: bytes) -> str:
    try:
        d = json.loads(payload.decode("utf-8"))
        return f"{d.get('kind', 'Error')}: {str(d.get('message', ''))[:MAX_MESSAGE_CHARS]}"
    except Exception:
        return payload[:MAX_MESSAGE_CHARS].decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Tree codec (component lanes): tunings, chain states and warmup states on the wire
# ---------------------------------------------------------------------------
#
# JSON with sorted keys; ndarrays become {"__nd__": dtype, "shape": [...], "b64": raw bytes} with
# dtype one of <f8, <i8, |b1 (other numeric arrays are converted; anything else is refused).
# Floats keep their exact value (repr round-trips; NaN and infinities are allowed on the wire and
# checked by whoever reads them). Tuples become lists. encode(decode(x)) == x byte for byte, so a
# digest of the encoding is the same on both sides.

_ND_KEY = "__nd__"
_ND_DTYPES = {"<f8": np.dtype("<f8"), "<i8": np.dtype("<i8"), "|b1": np.dtype("|b1")}


class TreeError(ValueError):
    """A value that cannot cross the wire as a tree."""


def _to_plain(obj: Any, depth: int = 0) -> Any:
    import base64

    if depth > 64:
        raise TreeError("tree is nested more than 64 levels deep")
    if obj is None or type(obj) in (bool, str, int, float):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        kind = obj.dtype.kind
        if kind == "f":
            arr = np.ascontiguousarray(obj, dtype="<f8")
        elif kind in "iu":
            if obj.size and kind == "u" and int(obj.max()) >= 2**63:
                raise TreeError("unsigned array values do not fit int64")
            arr = np.ascontiguousarray(obj, dtype="<i8")
        elif kind == "b":
            arr = np.ascontiguousarray(obj, dtype="|b1")
        else:
            raise TreeError(f"arrays of dtype {obj.dtype} cannot cross the wire")
        return {_ND_KEY: arr.dtype.str, "shape": list(arr.shape), "b64": base64.b64encode(arr.tobytes()).decode("ascii")}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v, depth + 1) for v in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if type(k) is not str:
                raise TreeError(f"dict keys must be str, got {type(k).__name__}")
            if k == _ND_KEY:
                raise TreeError(f"dict key {_ND_KEY!r} is reserved")
            out[k] = _to_plain(v, depth + 1)
        return out
    raise TreeError(f"values of type {type(obj).__name__} cannot cross the wire")


def encode_tree(obj: Any) -> bytes:
    try:
        return json.dumps(_to_plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=True).encode("utf-8")
    except RecursionError as exc:
        raise TreeError("tree is nested too deeply") from exc


def _nd_hook(d: dict) -> Any:
    import base64
    import binascii

    if _ND_KEY not in d:
        return d
    if set(d) != {_ND_KEY, "shape", "b64"}:
        raise TreeError(f"array node has keys {sorted(d)}")
    dt = _ND_DTYPES.get(d[_ND_KEY]) if isinstance(d[_ND_KEY], str) else None
    shape = d["shape"]
    if dt is None or not isinstance(shape, list) or not all(type(x) is int and x >= 0 for x in shape):
        raise TreeError("malformed array node")
    if not isinstance(d["b64"], str):
        raise TreeError("malformed array node")
    try:
        raw = base64.b64decode(d["b64"].encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise TreeError(f"array bytes are not base64: {exc}") from exc
    n = 1
    for x in shape:
        n *= x
    if len(raw) != n * dt.itemsize:
        raise TreeError(f"array node has {len(raw)} bytes for shape {shape}")
    return np.frombuffer(raw, dtype=dt).reshape(shape).copy()


def decode_tree(payload: bytes) -> Any:
    try:
        return json.loads(payload.decode("utf-8"), object_hook=_nd_hook)
    except TreeError:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise TreeError(f"unreadable tree: {type(exc).__name__}: {exc}") from exc


def tree_digest(obj: Any) -> str:
    import hashlib

    return hashlib.sha256(encode_tree(obj)).hexdigest()


class Chain(NamedTuple):
    """The Markov state lane C2's transition() receives: position (d,) or (walkers, d), and aux."""

    position: Any
    aux: Any = None


# ---------------------------------------------------------------------------
# Strict sandbox preflight (parent, trusted)
# ---------------------------------------------------------------------------

_PREFLIGHT_CODE = "from harness import v2_ipc; v2_ipc._preflight_probe_main()"
_preflight: dict | None = None


# Every confined worker (and the legacy screen supervisor) runs as init of private user, PID, IPC
# and network namespaces; see harness/ns.py.
enter_private_pid_namespace = ns.enter_private_namespaces


def _preflight_probe_main() -> None:
    """The preflight child: the same namespace, confinement and process guard as a worker."""
    try:
        enter_private_pid_namespace()
        r = sandbox.confine_worker(Path(sandbox.__file__), mode="strict")
        _install_session_guard()
        ns.limit_file_size()
        ns.limit_address_space()
        out = {"active": r.get("active") is True and os.getpid() == 1, "landlock_abi": r.get("landlock_abi"),
               "network_guard": r.get("network_guard"), "pid_namespace": os.getpid() == 1}
    except BaseException as exc:
        out = {"active": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out), flush=True)


def _probe_strict_sandbox() -> dict:
    """Run the worker's isolation (PID namespace, strict confinement, process guard) in a
    throwaway child and report what it installed."""
    try:
        r = subprocess.run([ns.python_executable(), "-c", _PREFLIGHT_CODE], cwd=ROOT, env=worker_env.sanitized_worker_env(),
                           capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"active": False, "error": f"{type(exc).__name__}: {exc}"}
    if r.returncode != 0:
        return {"active": False, "error": (r.stderr or "")[-1500:]}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"active": False, "error": f"unreadable probe output: {r.stdout[-500:]!r}"}


def check_strict_sandbox_available() -> dict:
    """SetupError unless strict Landlock + seccomp confinement activates on this host (cached once)."""
    global _preflight
    from .real_gate import SetupError

    if _preflight is None:
        _preflight = _probe_strict_sandbox()
    if _preflight.get("active") is not True:
        raise SetupError("strict worker confinement (Landlock + seccomp) is unavailable on this host: "
                         f"{_preflight.get('error') or _preflight}")
    return dict(_preflight)


# ---------------------------------------------------------------------------
# Process lifecycle (parent)
# ---------------------------------------------------------------------------

def _worker_command(fd: int, mode: str, strict: bool, dim: int, submission: Path, lane: str | None) -> list[str]:
    return [ns.python_executable(), "-m", "harness.v2_ipc", str(fd), mode, "1" if strict else "0", str(int(dim)),
            str(submission), lane or ""]


def _spawn_worker(mode: str, strict: bool, dim: int, submission: Path, lane: str | None):
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    err_file = tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(
            _worker_command(child_sock.fileno(), mode, strict, dim, submission, lane),
            cwd=ROOT,
            env=worker_env.sanitized_worker_env(),
            pass_fds=(child_sock.fileno(),),
            close_fds=True,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err_file,
        )
    except BaseException:
        parent_sock.close()
        err_file.close()
        raise
    finally:
        child_sock.close()
    return proc, parent_sock, err_file


def _leader_exited(pid: int) -> bool:
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True


def _proc_is_own_namespace() -> bool:
    """True when /proc shows pids as this process sees them (it does not inside a nested PID
    namespace that kept the host's /proc mount, where its pids and group ids mean other processes)."""
    try:
        return os.readlink("/proc/self") == str(os.getpid())
    except OSError:
        return False


def _group_members(pgid: int) -> list[int]:
    """Processes (zombies included) whose process group is `pgid`, from /proc.

    Empty when /proc belongs to another PID namespace: its ids would name other processes. That
    happens only inside a supervisor namespace, where the strict worker is itself the init of a
    nested namespace, so killing the worker's group (holder and init) kills its descendants."""
    out = []
    if not _proc_is_own_namespace():
        return out
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fh:
                fields = fh.read().rsplit(b")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid:  # zombies count: cleanup is done only when they are reaped
            out.append(int(name))
    return out


def reap_process_group(proc: subprocess.Popen, grace_s: float = REAP_GRACE_S, settle_s: float = 2.0) -> list[int]:
    """Kill every process in the worker's group, reap the direct child, and return any group
    member still alive after `settle_s` (empty on success). Bounded in time.

    The leader is not reaped until the group has been signalled: an unreaped (zombie) leader keeps
    its pid, and so the group id, from being reused, so killpg cannot hit an unrelated group. A
    strict worker cannot leave the group (setsid/setpgid are denied by `_install_session_guard`)."""
    pgid = proc.pid
    end = time.monotonic() + max(0.0, grace_s)
    while time.monotonic() < end and not _leader_exited(proc.pid):
        time.sleep(0.005)
    for sig, pause in ((signal.SIGTERM, KILL_GRACE_S), (signal.SIGKILL, 0.0)):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            break
        if pause:
            time.sleep(pause)
    end = time.monotonic() + settle_s
    while not _leader_exited(proc.pid) and time.monotonic() < end:
        time.sleep(0.005)
    if not _leader_exited(proc.pid):
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        end = time.monotonic() + settle_s
        while not _leader_exited(proc.pid) and time.monotonic() < end:
            time.sleep(0.005)
    # The leader is still unreaped (a zombie at most), so its pid, and the group id, cannot have
    # been reused: the sweep below cannot reach an unrelated group.
    end = time.monotonic() + settle_s
    # Signal through the pinned group, never by member pid: a member that exits between the
    # scan and the kill could have its pid reused. The scan only observes who is left.
    left = [p for p in _group_members(pgid) if p != proc.pid]
    while left and time.monotonic() < end:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        time.sleep(0.01)
        left = [p for p in _group_members(pgid) if p != proc.pid]
    try:
        proc.wait(timeout=settle_s)
    except subprocess.TimeoutExpired:
        left.append(proc.pid)
    return left


def _close_worker(proc: subprocess.Popen, sock: socket.socket, err_file, graceful: bool = True) -> tuple[str, list[int]]:
    """Bounded cleanup on every exit path; returns the tail of the worker's stderr and any
    process of the worker's group still present afterwards (empty on success)."""
    try:
        if not _leader_exited(proc.pid):
            _send_frame(sock, TAG_CMD_QUIT, b"", time.monotonic() + 0.2)
    except (_WireError, OSError):
        pass
    try:
        sock.close()
    except OSError:
        pass
    # A worker that failed or ran out of time gets no grace period: its group is killed at once.
    survivors = reap_process_group(proc, grace_s=REAP_GRACE_S if graceful else 0.0)
    try:
        err_file.seek(0, os.SEEK_END)
        size = err_file.tell()
        err_file.seek(max(0, size - 2000))
        return err_file.read().decode("utf-8", errors="replace"), survivors
    except OSError:
        return "", survivors
    finally:
        err_file.close()


# ---------------------------------------------------------------------------
# Parent: authorize, serve, decode
# ---------------------------------------------------------------------------

@dataclass
class IsolatedApproxResult:
    draws: np.ndarray  # (N, dim) unconstrained draws
    weights: np.ndarray  # (N,) normalized; -inf log weights are exact zeros
    log_weights: np.ndarray | None
    density_evals: int
    gradient_evals: int
    hvp_evals: int
    hess_evals: int
    cost: float  # density + r_grad * gradient (+ priced hvp/hess), parent cost weights
    eval_s: float  # time inside the target
    candidate_wall_s: float  # spawn to decoded response
    overhead_ratio: float  # (candidate_wall_s - eval_s) / eval_s
    requires: list[str] = field(default_factory=list)
    confinement: dict = field(default_factory=dict)
    lane: str = "O"
    diagnostics: dict = field(default_factory=dict)  # lane-specific parent observations
    oracle_roundtrips: int = 0  # IPC oracle frames served (1 per scalar or batch request)

    @property
    def n_draws(self) -> int:
        return int(self.draws.shape[0])


def read_source_bounded(path: Path) -> str:
    """A submission's source, never holding more than the cap (+1 byte, to see an excess).
    ImportError over the cap, UnicodeDecodeError on bad UTF-8: both are the candidate's."""
    from .logdensity import MAX_SOURCE_BYTES
    from .real_gate import SetupError

    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_SOURCE_BYTES + 1)
    except OSError as exc:  # the file cannot be read here: no verdict on its contents
        raise SetupError(f"cannot read the submission {path}: {exc}") from exc
    if len(raw) > MAX_SOURCE_BYTES:
        raise ImportError(f"submission exceeds the {MAX_SOURCE_BYTES}-byte source cap")
    return raw.decode("utf-8")


def snapshot_source(path: Path, dest_dir: Path) -> tuple[Path, str]:
    """Copy a submission's bytes (at most the source cap + 1) into `dest_dir` under the same name,
    and return the copy and its SHA-256. Every run of one evaluation uses that copy, so a report
    describes one version of the file even if it is edited meanwhile. An I/O error is a SetupError;
    bad contents are left for the lint to report against the candidate."""
    import hashlib
    from .logdensity import MAX_SOURCE_BYTES
    from .real_gate import SetupError

    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_SOURCE_BYTES + 1)
        dest = Path(dest_dir) / Path(path).name
        dest.write_bytes(raw)
    except OSError as exc:
        raise SetupError(f"cannot snapshot the submission {path}: {exc}") from exc
    return dest, hashlib.sha256(raw).hexdigest()


def authorize_requires(requires: Any, allowed: tuple[str, ...] = ALLOWED_REQUIRES) -> set[str]:
    """Counter capabilities for a declared `requires`: [] -> {"density_only"}, ["grad"] -> set(),
    ["grad", "hvp"] -> {"hvp"}, ["hvp"] -> {"density_only", "hvp"}. A capability the Counter is
    not given is refused at call time (TAG_ERR_CAP)."""
    from .logdensity import ContractError

    if not isinstance(requires, list) or not all(isinstance(x, str) for x in requires):
        raise ContractError(f"`requires` must be a list of strings, got {requires!r}")
    req = set(requires)
    if len(req) != len(requires):
        raise ContractError(f"`requires` lists a capability twice: {requires!r}")
    unknown = sorted(req - set(KNOWN_REQUIRES))
    if unknown:
        raise ContractError(f"unknown capability {unknown[0]!r} in `requires`")
    refused = sorted(req - set(allowed))
    if refused:
        raise ContractError(f"capability {refused[0]!r} is not permitted here (allowed: {list(allowed)})")
    caps = set() if "grad" in req else {"density_only"}
    if "hvp" in req:
        caps.add("hvp")
    return caps


def _batch_rows(payload: bytes, dim: int) -> np.ndarray:
    """(B, dim) rows of a batched oracle request. ContractError for a malformed frame (the worker's
    RemoteOracle never sends one); ValueError for non-finite rows (answered TAG_ERR_VALUE)."""
    from .logdensity import ContractError

    row = dim * 8
    if row <= 0 or not payload or len(payload) % row:
        raise ContractError(f"batched oracle call with {len(payload)} bytes; expected a positive multiple of {row}")
    n = len(payload) // row
    if n > MAX_BATCH_ROWS:
        raise ContractError(f"batched oracle call with {n} rows; at most {MAX_BATCH_ROWS} are allowed")
    rows = np.frombuffer(payload, dtype=_F64).astype(np.float64, copy=True).reshape(n, dim)
    if not np.all(np.isfinite(rows)):
        raise ValueError("every row of a batched oracle call must be finite")
    return rows


def _check_deadline(deadline: float) -> None:
    from .logdensity import BudgetExceeded

    # A native BridgeStan call cannot be interrupted by a socket timeout, so the deadline is
    # rechecked right after every synchronous oracle call (and after every row of a batch).
    if time.monotonic() >= deadline:
        raise BudgetExceeded("wall-clock deadline exceeded")


def _serve_op(sock: socket.socket, tag: int, payload: bytes, counter, dim: int, deadline: float, *,
              clear_seen: bool = True) -> None:
    """Answer one oracle frame from `counter` (a Counter, or any object with its scalar methods:
    log_density, log_density_gradient and, for HVP, hvp). A batch is evaluated row by row through
    those scalar methods, so it is billed, budgeted and recorded exactly like B scalar calls.
    `clear_seen=False` keeps the Counter's per-step record of evaluated points (lane C2 checks
    each transition's provenance against it; the caller resets it before every step)."""
    from .logdensity import BudgetExceeded, CapabilityError, ContractError

    if tag in (TAG_OP_DENSITY, TAG_OP_GRAD, TAG_OP_HESS):
        if len(payload) != dim * 8:
            raise ContractError(f"oracle call with {len(payload)} bytes; expected {dim * 8}")
    elif tag == TAG_OP_HVP:
        if len(payload) != 2 * dim * 8:
            raise ContractError(f"hvp call with {len(payload)} bytes; expected {2 * dim * 8}")
    elif tag not in (TAG_OP_DENSITY_BATCH, TAG_OP_GRAD_BATCH):
        raise ContractError(f"unknown oracle op {tag}")
    try:
        if tag == TAG_OP_DENSITY:
            theta = np.frombuffer(payload, dtype=_F64).astype(np.float64, copy=True)
            lp = counter.log_density(theta)
            reply = (TAG_VAL_DENSITY, struct.pack("<d", float(lp)))
        elif tag == TAG_OP_GRAD:
            theta = np.frombuffer(payload, dtype=_F64).astype(np.float64, copy=True)
            lp, g = counter.log_density_gradient(theta)
            reply = (TAG_VAL_GRAD, struct.pack("<d", float(lp)) + _vec_bytes(g, dim, "gradient"))
        elif tag == TAG_OP_HVP:
            both = np.frombuffer(payload, dtype=_F64).astype(np.float64, copy=True)
            hvp = getattr(counter, "hvp", None)
            if hvp is None:
                raise CapabilityError("oracle.hvp is not available here")
            lp, hv = hvp(both[:dim], both[dim:])
            reply = (TAG_VAL_HVP, struct.pack("<d", float(lp)) + _vec_bytes(hv, dim, "hvp"))
        elif tag == TAG_OP_HESS:
            reply = (TAG_ERR_CAP, b"oracle.hess is not priced and not available")
        else:
            rows = _batch_rows(payload, dim)
            lps = np.empty(rows.shape[0], dtype=_F64)
            if tag == TAG_OP_DENSITY_BATCH:
                for i, row in enumerate(rows):
                    lps[i] = float(counter.log_density(row))
                    _check_deadline(deadline)
                reply = (TAG_VAL_DENSITY_BATCH, lps.tobytes())
            else:
                grads = np.empty(rows.shape, dtype=_F64)
                for i, row in enumerate(rows):
                    lp, g = counter.log_density_gradient(row)
                    lps[i] = float(lp)
                    grads[i] = np.frombuffer(_vec_bytes(g, dim, "gradient"), dtype=_F64)
                    _check_deadline(deadline)
                reply = (TAG_VAL_GRAD_BATCH, lps.tobytes() + grads.tobytes())
    except BudgetExceeded as exc:
        if time.monotonic() >= deadline:  # past the run's deadline: the run ends here
            raise
        reply = (TAG_ERR_BUDGET, str(exc).encode("utf-8"))
    except CapabilityError as exc:
        reply = (TAG_ERR_CAP, str(exc).encode("utf-8"))
    except ContractError:
        raise
    except ValueError as exc:
        reply = (TAG_ERR_VALUE, str(exc).encode("utf-8"))
    except Exception as exc:  # the target itself misbehaved; tell the worker, keep the count
        reply = (TAG_ERR_RUNTIME, f"{type(exc).__name__}: {exc}".encode("utf-8"))
    finally:
        # Counter records each finite point for the transition-provenance check, which Track O
        # does not use; without this the evaluator would keep every point of the run.
        if clear_seen and hasattr(counter, "step_seen"):
            counter.step_seen.clear()
    _check_deadline(deadline)
    send_frame(sock, reply[0], reply[1], deadline)


def _vec_bytes(raw: Any, dim: int, what: str) -> bytes:
    v = np.ascontiguousarray(np.asarray(raw, dtype=np.float64), dtype=_F64)
    if v.shape != (dim,):
        raise RuntimeError(f"the target returned a {what} of shape {v.shape}, expected ({dim},)")
    return v.tobytes()


def _handshake(sock: socket.socket, deadline: float, strict_sandbox: bool, confinement: dict, *,
               after_candidate: bool = False) -> list:
    """INIT and DECLARE, parent side. Fills `confinement` (the worker's report) in place, so a
    caller that catches an exception can still tell whether confinement had been reached, and
    returns the declared `requires` list. No oracle frame is served before READY.

    `after_candidate` marks a later worker of a run whose candidate code already spent the clock
    (a replay or verification worker): a deadline there is the candidate's BudgetExceeded, not a
    host too slow to confine a worker (SetupError)."""
    from .logdensity import BudgetExceeded, ContractError
    from .real_gate import SetupError

    while True:
        try:
            tag, payload = recv_frame(sock, deadline)
        except EOFError as exc:
            if not confinement:
                raise SetupError(f"worker exited before confinement: {exc}") from exc
            raise ContractError(f"worker exited while loading the submission: {exc}") from exc
        except BudgetExceeded as exc:
            if not confinement and not after_candidate:  # no candidate code has run: host too slow
                raise SetupError(f"--max-seconds ran out before the worker was confined ({exc}); "
                                 "raise the time budget") from exc
            raise
        if tag == TAG_RESP_SETUP_ERR:
            if confinement:
                raise ContractError("worker sent a setup error after confinement")
            raise SetupError(f"worker setup failed: {_parse_err(payload)}")
        if tag == TAG_WORKER_CONFINED:
            if confinement:
                raise ContractError("worker announced confinement twice")
            try:
                report = dict(json.loads(payload.decode("utf-8"))) or {"mode": "?"}
            except (ValueError, TypeError) as exc:
                raise SetupError(f"unreadable confinement report: {exc}") from exc
            confinement.update(report)
            if strict_sandbox and (confinement.get("active") is not True
                                   or confinement.get("pid_namespace") is not True):
                raise SetupError(f"worker reports strict isolation inactive: {confinement}")
            continue
        if tag in ORACLE_OPS:
            raise ContractError("oracle call before the handshake was authorized")
        if not confinement:
            raise ContractError(f"unexpected frame tag {tag} before confinement")
        if tag == TAG_RESP_ERR:
            raise WorkerError(f"submission failed to load: {_parse_err(payload)}")
        if tag == TAG_HANDSHAKE_READY:
            break
        raise ContractError(f"unexpected frame tag {tag} during the handshake")
    try:
        declared = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ContractError(f"unreadable handshake: {exc}") from exc
    if not isinstance(declared, dict) or set(declared) != {"requires"}:
        raise ContractError(f"handshake must be exactly {{'requires': [...]}}, got {declared!r}")
    return declared["requires"]


def _run_isolated(target: Any, submission_path: Path | str, budget: Any, *, seed: int,
                  cost_weights: dict[str, float] | None, strict_sandbox: bool, mode: str, lane: str | None,
                  allowed_requires: tuple[str, ...]) -> IsolatedApproxResult:
    from . import cost as cost_mod
    from . import logdensity, v2_eval
    from .logdensity import BudgetExceeded, ContractError, Counter
    from .real_gate import SetupError

    sub = Path(submission_path).expanduser().resolve()
    if not sub.is_file():
        raise SetupError(f"submission file not found: {sub}")
    try:
        cost_mod.compute_cost(0, 0, cost_weights)
    except (TypeError, ValueError) as exc:
        raise SetupError(f"no usable cost weights for this target: {exc}") from exc
    if strict_sandbox:
        check_strict_sandbox_available()
    try:
        logdensity.check_imports(read_source_bounded(sub))
    except (ImportError, SyntaxError, UnicodeDecodeError) as exc:
        raise ContractError(f"submission lint: {exc}") from exc

    dim = int(target.param_unc_num())
    deadline = time.monotonic() + float(budget.max_seconds)
    t0 = time.perf_counter()
    try:
        proc, sock, err_file = _spawn_worker(mode, strict_sandbox, dim, sub, lane)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SetupError(f"cannot start the worker process: {type(exc).__name__}: {exc}") from exc
    counter = None
    confinement: dict = {}
    closed = False
    survivors: list[int] = []
    try:
        # INIT, DECLARE and AUTHORIZE: no oracle frame is served before READY.
        requires = _handshake(sock, deadline, strict_sandbox, confinement)
        caps = authorize_requires(requires, allowed_requires)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise BudgetExceeded("wall-clock deadline exceeded")
        counter = Counter(target, max_evaluations=int(budget.max_evaluations), max_seconds=remaining,
                          capabilities=caps)
        send_frame(sock, TAG_CMD_APPROXIMATE, encode_approximate_command(budget, seed), deadline)

        # RUNNING
        oracle_roundtrips = 0
        while True:
            try:
                tag, payload = recv_frame(sock, deadline)
            except EOFError as exc:
                raise ContractError(f"worker exited during approximate(): {exc}") from exc
            if tag in ORACLE_OPS:
                oracle_roundtrips += 1
                _serve_op(sock, tag, payload, counter, dim, deadline)
                continue
            if tag == TAG_RESP_APPROX_BIN:
                break
            if tag == TAG_RESP_ERR:
                raise WorkerError(f"approximate() raised {_parse_err(payload)}")
            if tag == TAG_HANDSHAKE_READY:
                raise ContractError("duplicate handshake")
            if tag == TAG_RESP_SETUP_ERR:
                raise ContractError("worker sent a setup error after the handshake")
            raise ContractError(f"unexpected frame tag {tag} while running")
        if time.monotonic() >= deadline:
            raise BudgetExceeded("wall-clock deadline exceeded")

        # DECODE
        draws, lw = decode_approx_result(payload, dim, int(budget.max_draws))
        draws, weights = v2_eval.normalize_weighted_draws((draws, lw), dim, int(budget.max_draws))
        if time.monotonic() >= deadline:  # acceptance happens only inside the deadline
            raise BudgetExceeded("wall-clock deadline exceeded")
        if counter.exceeded:
            raise BudgetExceeded(f"approximate() went past its budget ({counter.exceeded}) and caught the error")
        wall = time.perf_counter() - t0
        cost = cost_mod.compute_cost(counter.density, counter.gradient, cost_weights,
                                     counter.hvp_calls, counter.hess_calls)
        overhead = max(0.0, wall - counter.eval_s) / counter.eval_s if counter.eval_s > 0 else math.inf
        result = IsolatedApproxResult(
            draws=draws, weights=weights, log_weights=lw, density_evals=counter.density,
            gradient_evals=counter.gradient, hvp_evals=counter.hvp_calls, hess_evals=counter.hess_calls,
            cost=float(cost), eval_s=float(counter.eval_s), candidate_wall_s=float(wall),
            overhead_ratio=float(overhead), requires=list(requires), confinement=confinement,
            oracle_roundtrips=int(oracle_roundtrips),
        )
    except BaseException as exc:
        closed = True
        stderr_tail, _ = _close_worker(proc, sock, err_file, graceful=False)
        try:  # partial diagnostics for the report; the exception itself decides the verdict
            exc.v2_partial = {  # type: ignore[attr-defined]
                "density_evals": counter.density if counter else 0,
                "gradient_evals": counter.gradient if counter else 0,
                "candidate_wall_s": time.perf_counter() - t0,
                "stderr_tail": stderr_tail[-1000:],
            }
        except Exception:
            pass
        raise
    finally:
        if not closed:
            _, survivors = _close_worker(proc, sock, err_file)
    if survivors:  # a result is accepted only after the worker's processes are all gone
        raise ContractError(f"worker processes {survivors} survived cleanup")
    return result


def run_isolated_approximate(target: Any, submission_path: Path | str, budget: Any, *, seed: int,
                             cost_weights: dict[str, float] | None, strict_sandbox: bool = True,
                             allowed_requires: tuple[str, ...] = ALLOWED_REQUIRES) -> IsolatedApproxResult:
    """Run `approximate(oracle, budget, rng)` from `submission_path` in a confined worker.

    `target` has `param_unc_num()`, `log_density(x, propto, jacobian)` and
    `log_density_gradient(x, propto, jacobian)`; the parent Counter calls it with
    propto=False, jacobian=True. Raises SetupError for trusted setup failures (no candidate
    verdict) and ContractError, BudgetExceeded or WorkerError for candidate failures."""
    return _run_isolated(target, submission_path, budget, seed=seed, cost_weights=cost_weights,
                         strict_sandbox=strict_sandbox, mode="approx", lane=None, allowed_requires=allowed_requires)


# ---------------------------------------------------------------------------
# Component lanes (Pass 3): one confined worker per seam, parent-observed boundaries
# ---------------------------------------------------------------------------

# Worker modes and the entry points each loads. "c3fit" runs adapt_transport against the parent's
# oracle; "c3map" is a brand-new worker holding only the frozen transport tuning, with no oracle.
LANE_ENTRY_POINTS = {
    "c1": ("adapt_metric",),
    "c2": ("init_kernel", "transition"),
    "c3fit": ("adapt_transport", "forward", "pullback_grad", "inverse"),
    "c3map": ("adapt_transport", "forward", "pullback_grad", "inverse"),
}
LANE_FORBIDDEN = {
    "c1": ("approximate", "adapt", "transition", "init_kernel", "adapt_transport"),
    "c2": ("approximate", "adapt", "adapt_metric", "adapt_transport"),
    "c3fit": ("approximate", "adapt", "transition", "adapt_metric", "init_kernel"),
    "c3map": ("approximate", "adapt", "transition", "adapt_metric", "init_kernel"),
}
LANE_MODES = tuple(LANE_ENTRY_POINTS)


class LaneSession:
    """Parent side of one confined component-lane worker.

        with LaneSession("c2", path, dim, deadline=...) as s:
            tree = s.request_tree(TAG_CMD_C2_INIT, encode_tree(...))            # no oracle access
            tree = s.request_tree(TAG_CMD_C2_STEP, encode_tree(...), oracle=counter)

    Opening lints the file, spawns the worker (strict confinement, sanitized environment, private
    namespaces), runs INIT and DECLARE, and authorizes `requires` (`caps` is what a parent Counter
    for this worker may grant). Every request carries the session's absolute deadline. An oracle
    frame is answered only when the request passed an `oracle`; otherwise it is a ContractError
    (C2 init and every C3 transform request have no oracle access). Closing reaps the worker's
    whole process group; a survivor is a ContractError."""

    def __init__(self, mode: str, submission: Path | str, dim: int, *, deadline: float, strict_sandbox: bool = True,
                 allowed_requires: tuple[str, ...] = ALLOWED_REQUIRES, after_candidate: bool = False):
        if mode not in LANE_MODES:
            raise ValueError(f"unknown lane worker mode {mode!r}")
        self.mode = mode
        self.submission = Path(submission).expanduser().resolve()
        self.dim = int(dim)
        self.deadline = float(deadline)
        self.strict_sandbox = bool(strict_sandbox)
        self.allowed_requires = allowed_requires
        self.after_candidate = bool(after_candidate)
        self.requires: list[str] = []
        self.caps: set[str] = set()
        self.confinement: dict = {}
        self.stderr_tail = ""
        self._proc = self._sock = self._err = None
        self.requests = 0
        self.oracle_roundtrips = 0

    def open(self) -> "LaneSession":
        from . import logdensity
        from .logdensity import ContractError
        from .real_gate import SetupError

        if not self.submission.is_file():
            raise SetupError(f"submission file not found: {self.submission}")
        if self.strict_sandbox:
            check_strict_sandbox_available()
        try:
            logdensity.check_imports(read_source_bounded(self.submission))
        except (ImportError, SyntaxError, UnicodeDecodeError) as exc:
            raise ContractError(f"submission lint: {exc}") from exc
        try:
            self._proc, self._sock, self._err = _spawn_worker(self.mode, self.strict_sandbox, self.dim,
                                                              self.submission, None)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise SetupError(f"cannot start the worker process: {type(exc).__name__}: {exc}") from exc
        try:
            self.requires = _handshake(self._sock, self.deadline, self.strict_sandbox, self.confinement,
                                       after_candidate=self.after_candidate)
            self.caps = authorize_requires(self.requires, self.allowed_requires)
        except BaseException:
            self.close(graceful=False)
            raise
        return self

    def __enter__(self) -> "LaneSession":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        survivors = self.close(graceful=exc_type is None)
        if survivors and exc_type is None:
            from .logdensity import ContractError

            raise ContractError(f"worker processes {survivors} survived cleanup")

    def close(self, graceful: bool = True) -> list[int]:
        if self._proc is None:
            return []
        proc, sock, err = self._proc, self._sock, self._err
        self._proc = self._sock = self._err = None
        self.stderr_tail, survivors = _close_worker(proc, sock, err, graceful=graceful)
        return survivors

    def request(self, tag: int, payload: bytes, *, expect: int, oracle: Any = None, clear_seen: bool = True) -> bytes:
        """Send one command and serve oracle frames (only with `oracle`) until the `expect` reply."""
        from .logdensity import BudgetExceeded, ContractError

        if self._sock is None:
            raise RuntimeError("the lane session is not open")
        limit = _TAG_LIMITS.get(tag, MAX_CONTROL_FRAME_BYTES)
        if len(payload) > limit:  # the worker would refuse it: the chain state outgrew the frame limit
            raise ContractError(f"{self.mode} request of {len(payload)} bytes exceeds the {limit}-byte frame limit")
        self.requests += 1
        send_frame(self._sock, tag, payload, self.deadline)
        while True:
            try:
                rtag, rp = recv_frame(self._sock, self.deadline)
            except EOFError as exc:
                raise ContractError(f"worker exited during a {self.mode} request: {exc}") from exc
            if rtag in ORACLE_OPS:
                if oracle is None:
                    raise ContractError(f"oracle call during a {self.mode} request that has no oracle access")
                self.oracle_roundtrips += 1
                _serve_op(self._sock, rtag, rp, oracle, self.dim, self.deadline, clear_seen=clear_seen)
                continue
            if rtag == expect:
                if time.monotonic() >= self.deadline:
                    raise BudgetExceeded("wall-clock deadline exceeded")
                return rp
            if rtag == TAG_RESP_ERR:
                exceeded = getattr(oracle, "exceeded", "") if oracle is not None else ""
                if exceeded:  # the error follows a budget overrun the parent already recorded
                    raise BudgetExceeded(f"{self.mode} worker went past its budget ({exceeded}): {_parse_err(rp)}")
                raise WorkerError(f"{self.mode} worker raised {_parse_err(rp)}")
            if rtag == TAG_HANDSHAKE_READY:
                raise ContractError("duplicate handshake")
            if rtag == TAG_RESP_SETUP_ERR:
                raise ContractError("worker sent a setup error after the handshake")
            raise ContractError(f"unexpected frame tag {rtag} from a {self.mode} worker")

    def request_tree(self, tag: int, payload: bytes, *, oracle: Any = None, clear_seen: bool = True) -> Any:
        from .logdensity import ContractError

        raw = self.request(tag, payload, expect=TAG_RESP_TREE, oracle=oracle, clear_seen=clear_seen)
        try:
            return decode_tree(raw)
        except TreeError as exc:
            raise ContractError(f"unreadable {self.mode} reply: {exc}") from exc

    def request_vec(self, tag: int, *arrays: np.ndarray, n_out: int) -> np.ndarray:
        """A C3 transform: raw float64 in, exactly `n_out` raw float64 out. No oracle access."""
        from .logdensity import ContractError

        payload = b"".join(np.ascontiguousarray(np.asarray(a, dtype=np.float64), dtype=_F64).tobytes() for a in arrays)
        raw = self.request(tag, payload, expect=TAG_RESP_VEC)
        if len(raw) != n_out * 8:
            raise ContractError(f"{self.mode} transform reply has {len(raw)} bytes, expected {n_out * 8}")
        return np.frombuffer(raw, dtype=_F64).astype(np.float64, copy=True)


# ---------------------------------------------------------------------------
# Worker (child)
# ---------------------------------------------------------------------------

class RemoteBudgetExceeded(RuntimeError):
    pass


class RemoteCapabilityError(RuntimeError):
    pass


class RemoteOracle:
    """The worker's oracle: `dim` and the callables that forward to the parent's Counter.

        log_density(theta) -> lp
        log_density_gradient(theta) -> (lp, grad)
        hvp(theta, v) -> (lp, H v)                         only with "hvp" in `requires`
        log_density_batch(thetas) -> lps                   thetas (B, dim) -> (B,)
        log_density_gradient_batch(thetas) -> (lps, grads) (B,) and (B, dim)
        hess(theta)                                        always refused (unpriced)

    A batch is billed as B calls of its scalar op; its rows must be finite."""

    __slots__ = ("block_shape", "dim", "hess", "hvp", "log_density", "log_density_batch", "log_density_gradient",
                 "log_density_gradient_batch")

    def __init__(self, sock: socket.socket, dim: int):
        d = int(dim)

        def vec(theta, what: str) -> np.ndarray:
            x = np.ascontiguousarray(np.asarray(theta, dtype=np.float64), dtype=_F64)
            if x.shape != (d,):
                raise ValueError(f"{what} must have shape ({d},), got {x.shape}")
            return x

        def rows(thetas) -> np.ndarray:
            x = np.ascontiguousarray(np.asarray(thetas, dtype=np.float64), dtype=_F64)
            if x.ndim != 2 or x.shape[1] != d or x.shape[0] < 1:
                raise ValueError(f"thetas must have shape (B >= 1, {d}), got {x.shape}")
            if x.shape[0] > MAX_BATCH_ROWS or x.nbytes > MAX_CONTROL_FRAME_BYTES:
                raise ValueError(f"a batch holds at most {MAX_BATCH_ROWS} rows and {MAX_CONTROL_FRAME_BYTES} bytes, "
                                 f"got {x.shape[0]} rows")
            if not np.all(np.isfinite(x)):
                raise ValueError("every row of a batch must be finite")
            return x

        def call(tag: int, payload: bytes, expect: int, n_out: int) -> bytes:
            _send_frame(sock, tag, payload, None)
            rtag, out = _recv_frame(sock, None)
            if rtag != expect:
                msg = out.decode("utf-8", errors="replace")
                if rtag == TAG_ERR_BUDGET:
                    raise RemoteBudgetExceeded(msg)
                if rtag == TAG_ERR_CAP:
                    raise RemoteCapabilityError(msg)
                if rtag == TAG_ERR_VALUE:
                    raise ValueError(msg)
                if rtag == TAG_ERR_RUNTIME:
                    raise RuntimeError(msg)
                raise RuntimeError(f"unexpected oracle reply tag {rtag}")
            if len(out) != n_out * 8:
                raise RuntimeError(f"oracle reply has {len(out)} bytes, expected {n_out * 8}")
            return out

        def log_density(theta) -> float:
            return struct.unpack("<d", call(TAG_OP_DENSITY, vec(theta, "theta").tobytes(), TAG_VAL_DENSITY, 1))[0]

        def log_density_gradient(theta) -> tuple[float, np.ndarray]:
            out = call(TAG_OP_GRAD, vec(theta, "theta").tobytes(), TAG_VAL_GRAD, 1 + d)
            return struct.unpack_from("<d", out, 0)[0], np.frombuffer(out, dtype=_F64, offset=8).copy()

        def hvp(theta, v) -> tuple[float, np.ndarray]:
            payload = vec(theta, "theta").tobytes() + vec(v, "v").tobytes()
            out = call(TAG_OP_HVP, payload, TAG_VAL_HVP, 1 + d)
            return struct.unpack_from("<d", out, 0)[0], np.frombuffer(out, dtype=_F64, offset=8).copy()

        def log_density_batch(thetas) -> np.ndarray:
            x = rows(thetas)
            return np.frombuffer(call(TAG_OP_DENSITY_BATCH, x.tobytes(), TAG_VAL_DENSITY_BATCH, x.shape[0]),
                                 dtype=_F64).copy()

        def log_density_gradient_batch(thetas) -> tuple[np.ndarray, np.ndarray]:
            x = rows(thetas)
            b = x.shape[0]
            out = np.frombuffer(call(TAG_OP_GRAD_BATCH, x.tobytes(), TAG_VAL_GRAD_BATCH, b * (1 + d)), dtype=_F64)
            return out[:b].copy(), out[b:].reshape(b, d).copy()

        def hess(theta):
            call(TAG_OP_HESS, vec(theta, "theta").tobytes(), -1, 0)
            raise RemoteCapabilityError("hess is not available")

        for k, v in (("dim", d), ("block_shape", None), ("log_density", log_density),
                     ("log_density_gradient", log_density_gradient), ("hvp", hvp), ("hess", hess),
                     ("log_density_batch", log_density_batch),
                     ("log_density_gradient_batch", log_density_gradient_batch)):
            object.__setattr__(self, k, v)

    def __setattr__(self, name, value):
        raise AttributeError("oracle is immutable")


def _load_approximate(sub: Path) -> tuple[Any, list]:
    import importlib.util

    name = "apin_v2_submission"
    spec = importlib.util.spec_from_file_location(name, sub)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {sub}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    fn = getattr(mod, "approximate", None)
    if not callable(fn):
        raise AttributeError(f"{sub.name} must define approximate(oracle, budget, rng)")
    requires = getattr(mod, "requires", ["grad"])
    if isinstance(requires, tuple):
        requires = list(requires)
    if not isinstance(requires, list) or not all(isinstance(x, str) for x in requires):
        raise TypeError(f"`requires` must be a list of strings, got {requires!r}")
    return fn, list(requires)


def _load_module(sub: Path):
    import importlib.util

    name = "apin_v2_submission"
    spec = importlib.util.spec_from_file_location(name, sub)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {sub}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_requires(mod) -> list:
    requires = getattr(mod, "requires", ["grad"])
    if isinstance(requires, tuple):
        requires = list(requires)
    if not isinstance(requires, list) or not all(isinstance(x, str) for x in requires):
        raise TypeError(f"`requires` must be a list of strings, got {requires!r}")
    return list(requires)


def _load_lane(sub: Path, mode: str):
    """Load a component-lane file and check its narrow ABI: every entry point of `mode` is a
    callable, and no entry point of another seam is defined."""
    mod = _load_module(sub)
    missing = [n for n in LANE_ENTRY_POINTS[mode] if not callable(getattr(mod, n, None))]
    if missing:
        raise AttributeError(f"{sub.name} must define {', '.join(missing)}")
    extra = [n for n in LANE_FORBIDDEN[mode] if hasattr(mod, n)]
    if extra:
        raise AttributeError(f"{sub.name} defines {', '.join(extra)}, which this lane forbids "
                             f"(the lane's only entry points are {', '.join(LANE_ENTRY_POINTS[mode])})")
    return mod, _read_requires(mod)


def _chain_parts(raw: Any, what: str) -> tuple[np.ndarray, Any]:
    if hasattr(raw, "position") and hasattr(raw, "aux"):
        pos, aux = raw.position, raw.aux
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        pos, aux = raw
    else:
        raise ValueError(f"{what} must be a Chain(position, aux) or a (position, aux) pair")
    return np.asarray(pos, dtype=np.float64), aux


def _vec_in(payload: bytes, n: int) -> np.ndarray:
    if len(payload) != n * 8:
        raise ValueError(f"transform request has {len(payload)} bytes, expected {n * 8}")
    return np.frombuffer(payload, dtype=_F64).astype(np.float64, copy=True)


def _vec_out(raw: Any, dim: int, what: str) -> bytes:
    v = np.ascontiguousarray(np.asarray(raw, dtype=np.float64), dtype=_F64)
    if v.shape != (dim,):
        raise ValueError(f"{what} must have shape ({dim},), got {v.shape}")
    return v.tobytes()


def _lane_command(sock: socket.socket, mode: str, mod, dim: int, tag: int, payload: bytes, state: dict) -> tuple[int, bytes]:
    if tag in (TAG_CMD_C1_ADAPT, TAG_CMD_C3_ADAPT):
        if (tag == TAG_CMD_C1_ADAPT) != (mode == "c1") or mode == "c3map":
            raise RuntimeError(f"command {tag} is not part of worker mode {mode}")
        budget, seed = decode_approximate_command(payload)
        fn = mod.adapt_metric if mode == "c1" else mod.adapt_transport
        raw = fn(RemoteOracle(sock, dim), budget, np.random.default_rng(seed))
        if not (isinstance(raw, tuple) and len(raw) == 2):
            raise ValueError(f"{fn.__name__}() must return a 2-tuple (tuning, start point)")
        return TAG_RESP_TREE, encode_tree({"tuning": raw[0], "start": raw[1]})
    if mode == "c2" and tag == TAG_CMD_C2_INIT:
        req = decode_tree(payload)
        # init_kernel gets the warmup state and a generator: no oracle object exists in this call.
        raw = mod.init_kernel(req["warmup_state"], np.random.default_rng(int(req["seed"])))
        if not (isinstance(raw, tuple) and len(raw) == 4):
            raise ValueError("init_kernel() must return (kernel_tuning, chain0, betas, aux_spec)")
        tuning, chain0, betas, aux_spec = raw
        pos, aux = _chain_parts(chain0, "chain0")
        state["tuning"] = tuning
        return TAG_RESP_TREE, encode_tree({"tuning": tuning, "position": pos, "aux": aux, "betas": betas,
                                           "aux_spec": aux_spec, "tuning_sha": tree_digest(tuning)})
    if mode == "c2" and tag == TAG_CMD_C2_STEP:
        if "tuning" not in state:
            raise RuntimeError("transition requested before init_kernel")
        req = decode_tree(payload)
        chain = Chain(np.asarray(req["position"], dtype=np.float64), req["aux"])
        nxt = mod.transition(state["tuning"], chain, RemoteOracle(sock, dim), np.random.default_rng(int(req["seed"])))
        pos, aux = _chain_parts(nxt, "transition() result")
        return TAG_RESP_TREE, encode_tree({"position": pos, "aux": aux, "tuning_sha": tree_digest(state["tuning"])})
    if mode == "c3map":
        if tag == TAG_CMD_C3_LOAD:
            state["tuning"] = encode_tree(decode_tree(payload)["tuning"])
            return TAG_RESP_TREE, encode_tree({})
        if "tuning" not in state:
            raise RuntimeError("transform requested before the tuning was loaded")
        t = decode_tree(state["tuning"])  # a fresh copy per call: mutating it carries nothing over
        if tag == TAG_CMD_C3_FORWARD:
            th, ldj = mod.forward(t, _vec_in(payload, dim))
            return TAG_RESP_VEC, _vec_out(th, dim, "forward() theta") + struct.pack("<d", float(ldj))
        if tag == TAG_CMD_C3_INVERSE:
            return TAG_RESP_VEC, _vec_out(mod.inverse(t, _vec_in(payload, dim)), dim, "inverse() z")
        if tag == TAG_CMD_C3_PULLBACK_GRAD:
            zg = _vec_in(payload, 2 * dim)
            return TAG_RESP_VEC, _vec_out(mod.pullback_grad(t, zg[:dim], zg[dim:]), dim, "pullback_grad() grad_z")
    raise RuntimeError(f"command {tag} is not part of worker mode {mode}")


def _lane_loop(sock: socket.socket, mode: str, mod, dim: int) -> int:
    state: dict = {}
    while True:
        tag, payload = _recv_frame(sock, None)
        if tag == TAG_CMD_QUIT:
            return 0
        try:
            rtag, out = _lane_command(sock, mode, mod, dim, tag, payload, state)
            if len(out) > MAX_FRAME_BYTES:
                raise ValueError(f"reply is {len(out)} bytes, over the {MAX_FRAME_BYTES}-byte frame limit")
        except _WireError:
            raise
        except BaseException as exc:
            _send_frame(sock, TAG_RESP_ERR, _err_payload(exc), None)
            continue
        _send_frame(sock, rtag, out, None)


def _install_session_guard() -> None:
    """seccomp: deny setsid/setpgid, new sockets, io_uring and file-metadata changes (harness/ns.py)."""
    ns.install_worker_guard()


def _worker_main(argv: list[str]) -> int:
    fd, mode, strict, dim, sub, _lane = int(argv[0]), argv[1], argv[2] == "1", int(argv[3]), Path(argv[4]), argv[5] or None
    sock = socket.socket(fileno=fd)
    try:
        # INIT: everything before the confinement report is infrastructure, so a failure here is a
        # setup error. The submission has not been imported yet.
        try:
            if mode != "approx" and mode not in LANE_MODES:
                raise ValueError(f"unknown worker mode {mode!r}")
            if strict:
                enter_private_pid_namespace(holder_closes=(sock,))
                res = sandbox.confine_worker(sub, mode="strict")
                if res.get("active") is not True:
                    raise RuntimeError(f"strict confinement inactive: {res}")
                _install_session_guard()
                ns.limit_file_size()
                ns.limit_address_space()
            else:
                res = {"mode": "off", "active": False}
            report = {"mode": res.get("mode"), "active": res.get("active") is True, "pid_namespace": os.getpid() == 1,
                      "landlock_abi": res.get("landlock_abi"), "network_guard": bool(res.get("network_guard"))}
        except BaseException as exc:
            _send_frame(sock, TAG_RESP_SETUP_ERR, _err_payload(exc), None)
            return 3
        _send_frame(sock, TAG_WORKER_CONFINED, _json_bytes(report), None)

        # DECLARE: from here on nothing is a setup error.
        try:
            if mode in LANE_MODES:
                lane_mod, requires = _load_lane(sub, mode)
            else:
                approx_fn, requires = _load_approximate(sub)
        except BaseException as exc:
            _send_frame(sock, TAG_RESP_ERR, _err_payload(exc), None)
            return 1
        _send_frame(sock, TAG_HANDSHAKE_READY, _json_bytes({"requires": requires}), None)
        if mode in LANE_MODES:
            return _lane_loop(sock, mode, lane_mod, dim)

        tag, payload = _recv_frame(sock, None)
        if tag != TAG_CMD_APPROXIMATE:
            return 0
        budget, seed = decode_approximate_command(payload)
        oracle = RemoteOracle(sock, dim)
        rng = np.random.default_rng(seed)
        try:
            out = encode_approx_result(approx_fn(oracle, budget, rng))
            if len(out) > MAX_FRAME_BYTES:
                raise ValueError(f"approximate() result is {len(out)} bytes, over the {MAX_FRAME_BYTES}-byte frame limit")
        except BaseException as exc:
            _send_frame(sock, TAG_RESP_ERR, _err_payload(exc), None)
        else:
            _send_frame(sock, TAG_RESP_APPROX_BIN, out, None)
        while True:  # wait for quit so the parent decides when the worker ends
            tag, _ = _recv_frame(sock, None)
            if tag == TAG_CMD_QUIT:
                return 0
    except _WireError:
        return 4
    finally:
        try:
            sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(_worker_main(sys.argv[1:]))
