"""Python codec for the `apin-broker` framed AF_UNIX protocol (v1 and v2).

Mirrors `crates/apin-broker/src/protocol.rs` byte for byte. Every frame is
`<BI` (tag, little-endian u32 payload length) followed by the payload.

v1 approximate command (`TAG_CMD_APPROXIMATE = 6`):  `<QQdQ`
    max_draws, max_evaluations, max_seconds, seed
v1 result (`TAG_RESP_APPROX_BIN = 33`): `<III` n, dim, has_log_weights + draws + [log_weights]

v2 approximate command (`TAG_CMD_APPROXIMATE_V2 = 7`): `<QQdQII`
    max_draws, max_evaluations, max_seconds, seed, n_chains, flags
v2 result (`TAG_RESP_APPROX_V2_BIN = 34`): `<IIII` n_chains, draws_per_chain, dim, flags, then
    - non-abstain: chain-major `(C, N, D)` f64 draws, `[C*N]` f64 log-weights when
      `APPROX_V2_FLAG_HAS_LOG_WEIGHTS`, then `u32 len + UTF-8` diagnostics JSON when
      `APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON`;
    - abstain (`APPROX_V2_FLAG_ABSTAIN`, `C = N = 0`): `u32 len + UTF-8` reason, then optional
      diagnostics JSON.

This module imports only the standard library at import time (NumPy is imported lazily), so the
OS-confined worker can load it before confinement.
"""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass, field
from typing import Any

TAG_HANDSHAKE_READY = 2
TAG_WORKER_CONFINED = 3
TAG_CMD_QUIT = 5
TAG_CMD_APPROXIMATE = 6
TAG_CMD_APPROXIMATE_V2 = 7

TAG_OP_DENSITY = 10
TAG_OP_GRAD = 11
TAG_OP_HVP = 12
TAG_OP_HESS = 13
TAG_OP_DENSITY_BATCH = 14
TAG_OP_GRAD_BATCH = 15

TAG_VAL_DENSITY = 20
TAG_VAL_GRAD = 21
TAG_VAL_HVP = 22
TAG_VAL_DENSITY_BATCH = 24
TAG_VAL_GRAD_BATCH = 25

TAG_RESP_ERR = 31
TAG_RESP_SETUP_ERR = 32
TAG_RESP_APPROX_BIN = 33
TAG_RESP_APPROX_V2_BIN = 34

APPROX_V2_FLAG_HAS_LOG_WEIGHTS = 1 << 0
APPROX_V2_FLAG_ABSTAIN = 1 << 1
APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON = 1 << 2
APPROX_V2_ALL_FLAGS = APPROX_V2_FLAG_HAS_LOG_WEIGHTS | APPROX_V2_FLAG_ABSTAIN | APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON

MAX_ABSTAIN_REASON_BYTES = 65536
MAX_DIAGNOSTICS_JSON_BYTES = 262144

TAG_ERR_BUDGET = 40
TAG_ERR_CAP = 41
TAG_ERR_VALUE = 42
TAG_ERR_RUNTIME = 43

MAX_FRAME_BYTES = 64 * 1024 * 1024
MAX_CONTROL_FRAME_BYTES = 1024 * 1024
MAX_BATCH_ROWS = 16384

FRAME_HDR = struct.Struct("<BI")
APPROX_CMD = struct.Struct("<QQdQ")
APPROX_CMD_V2 = struct.Struct("<QQdQII")
APPROX_HDR = struct.Struct("<III")
APPROX_V2_HDR = struct.Struct("<IIII")
_U32 = struct.Struct("<I")

ORACLE_OP_TAGS = frozenset(
    {TAG_OP_DENSITY, TAG_OP_GRAD, TAG_OP_HVP, TAG_OP_HESS, TAG_OP_DENSITY_BATCH, TAG_OP_GRAD_BATCH}
)


class ProtocolError(ValueError):
    """Malformed or out-of-contract frame."""


def is_oracle_op(tag: int) -> bool:
    return tag in ORACLE_OP_TAGS


def tag_limit(tag: int) -> int:
    # Mirrors `crates/apin-broker/src/protocol.rs::tag_limit`: batch frames carry rows x dim doubles
    # and share the data-frame cap, so high-dimensional targets can batch.
    if tag in (TAG_RESP_APPROX_BIN, TAG_RESP_APPROX_V2_BIN):
        return MAX_FRAME_BYTES
    if tag in (TAG_OP_DENSITY_BATCH, TAG_OP_GRAD_BATCH, TAG_VAL_DENSITY_BATCH, TAG_VAL_GRAD_BATCH):
        return MAX_FRAME_BYTES
    return MAX_CONTROL_FRAME_BYTES


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------


def encode_frame(tag: int, payload: bytes) -> bytes:
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame of {len(payload)} bytes exceeds {MAX_FRAME_BYTES}")
    return FRAME_HDR.pack(tag, len(payload)) + payload


def send_frame(sock: socket.socket, tag: int, payload: bytes) -> None:
    sock.sendall(encode_frame(tag, payload))


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if k == 0:
            raise EOFError(f"peer closed after {got} of {n} bytes")
        got += k
    return bytes(buf)


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    tag, length = FRAME_HDR.unpack(recv_exact(sock, FRAME_HDR.size))
    limit = tag_limit(tag)
    if length > limit:
        raise ProtocolError(f"frame tag {tag} announces {length} bytes, over {limit}-byte limit")
    return tag, (recv_exact(sock, length) if length else b"")


def decode_frame(buf: bytes) -> tuple[int, bytes]:
    """Decode exactly one frame from `buf` (for tests and offline replay)."""
    if len(buf) < FRAME_HDR.size:
        raise ProtocolError("truncated frame header")
    tag, length = FRAME_HDR.unpack_from(buf, 0)
    if length > tag_limit(tag):
        raise ProtocolError(f"frame tag {tag} announces {length} bytes, over {tag_limit(tag)}-byte limit")
    if len(buf) != FRAME_HDR.size + length:
        raise ProtocolError(f"frame is {len(buf)} bytes, expected {FRAME_HDR.size + length}")
    return tag, buf[FRAME_HDR.size :]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApproxCmd:
    max_draws: int
    max_evaluations: int
    max_seconds: float
    seed: int
    n_chains: int = 1
    flags: int = 0
    version: int = 1


def encode_approx_cmd(max_draws: int, max_evaluations: int, max_seconds: float, seed: int) -> bytes:
    return APPROX_CMD.pack(int(max_draws), int(max_evaluations), float(max_seconds), int(seed) & 0xFFFFFFFFFFFFFFFF)


def encode_approx_cmd_v2(
    max_draws: int, max_evaluations: int, max_seconds: float, seed: int, n_chains: int = 1, flags: int = 0
) -> bytes:
    return APPROX_CMD_V2.pack(
        int(max_draws), int(max_evaluations), float(max_seconds), int(seed) & 0xFFFFFFFFFFFFFFFF, int(n_chains), int(flags)
    )


def decode_approx_cmd(tag: int, payload: bytes) -> ApproxCmd:
    """Decode either command version, selected by `tag`."""
    if tag == TAG_CMD_APPROXIMATE:
        if len(payload) != APPROX_CMD.size:
            raise ProtocolError(f"approximate command must be {APPROX_CMD.size} bytes, got {len(payload)}")
        md, me, ms, seed = APPROX_CMD.unpack(payload)
        return ApproxCmd(int(md), int(me), float(ms), int(seed))
    if tag == TAG_CMD_APPROXIMATE_V2:
        if len(payload) != APPROX_CMD_V2.size:
            raise ProtocolError(f"approx v2 command is {len(payload)} bytes, expected {APPROX_CMD_V2.size}")
        md, me, ms, seed, nc, flags = APPROX_CMD_V2.unpack(payload)
        return ApproxCmd(int(md), int(me), float(ms), int(seed), int(nc), int(flags), 2)
    raise ProtocolError(f"expected TAG_CMD_APPROXIMATE(_V2), got tag {tag}")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApproxResult:
    """Decoded approximate result. `draws` is `(C, N, D)`; `None` when abstained."""

    n_chains: int
    draws_per_chain: int
    dim: int
    draws: Any = field(default=None, repr=False)
    log_weights: Any = field(default=None, repr=False)
    abstained: bool = False
    abstain_reason: str | None = None
    diagnostics_json: str | None = None
    version: int = 2

    @property
    def n_draws(self) -> int:
        return self.n_chains * self.draws_per_chain

    def flat_draws(self) -> Any:
        return None if self.draws is None else self.draws.reshape(-1, self.dim)

    def diagnostics(self) -> dict[str, Any] | None:
        return None if self.diagnostics_json is None else json.loads(self.diagnostics_json)


def _np() -> Any:
    import numpy as np

    return np


def _check_finite_lw(lw: Any) -> None:
    np = _np()
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        raise ProtocolError("log_weights contain NaN or +inf")
    if not np.any(np.isfinite(lw)):
        raise ProtocolError("log_weights have no finite entries")


def encode_approx_result(draws: Any, log_weights: Any | None = None) -> bytes:
    """v1 `TAG_RESP_APPROX_BIN` payload from `(N, D)` draws."""
    np = _np()
    x = np.ascontiguousarray(np.asarray(draws, dtype=np.float64), dtype="<f8")
    if x.ndim != 2:
        raise ProtocolError(f"draws must be 2D (n_draws, dim), got shape {x.shape}")
    n, dim = x.shape
    parts = [APPROX_HDR.pack(n, dim, 0 if log_weights is None else 1), x.tobytes()]
    if log_weights is not None:
        lw = np.ascontiguousarray(np.asarray(log_weights, dtype=np.float64), dtype="<f8")
        if lw.shape != (n,):
            raise ProtocolError(f"log_weights must have shape ({n},), got {lw.shape}")
        parts.append(lw.tobytes())
    return b"".join(parts)


def decode_approx_result(payload: bytes, dim: int, max_draws: int) -> ApproxResult:
    """v1 decoder with the exact validation of `protocol.rs::decode_approx_result`."""
    np = _np()
    if len(payload) < APPROX_HDR.size:
        raise ProtocolError(f"result frame is {len(payload)} bytes, shorter than 12-byte header")
    n, got_dim, has_lw = APPROX_HDR.unpack_from(payload, 0)
    if has_lw not in (0, 1):
        raise ProtocolError(f"has_log_weights must be 0 or 1, got {has_lw}")
    if got_dim != dim:
        raise ProtocolError(f"draws have dim {got_dim}, target has {dim}")
    if n < 2 or n > max_draws:
        raise ProtocolError(f"draw count N={n} outside [2, {max_draws}]")
    nbytes = n * dim * 8
    expected = APPROX_HDR.size + nbytes + (n * 8 if has_lw else 0)
    if len(payload) != expected:
        raise ProtocolError(f"result frame is {len(payload)} bytes, expected {expected}")
    draws = np.frombuffer(payload, dtype="<f8", count=n * dim, offset=APPROX_HDR.size).astype(np.float64).reshape(1, n, dim)
    if not np.all(np.isfinite(draws)):
        raise ProtocolError("draws contain non-finite value")
    lw = None
    if has_lw:
        lw = np.frombuffer(payload, dtype="<f8", count=n, offset=APPROX_HDR.size + nbytes).astype(np.float64)
        _check_finite_lw(lw)
    return ApproxResult(1, n, dim, draws, lw, version=1)


def _len_prefixed(text: str, max_len: int, label: str) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) > max_len:
        raise ProtocolError(f"{label} length {len(raw)} exceeds {max_len}")
    return _U32.pack(len(raw)) + raw


def _read_len_prefixed(payload: bytes, off: int, max_len: int, label: str) -> tuple[str, int]:
    if off + 4 > len(payload):
        raise ProtocolError(f"{label}: truncated u32 at offset {off} of {len(payload)}")
    (n,) = _U32.unpack_from(payload, off)
    off += 4
    if n > max_len:
        raise ProtocolError(f"{label} length {n} exceeds {max_len}")
    if off + n > len(payload):
        raise ProtocolError(f"{label}: truncated payload (need {off + n}, have {len(payload)})")
    try:
        return payload[off : off + n].decode("utf-8"), off + n
    except UnicodeDecodeError as exc:
        raise ProtocolError(f"{label} is not valid UTF-8: {exc}") from exc


def _diag_text(diagnostics: Any | None) -> str | None:
    if diagnostics is None:
        return None
    return diagnostics if isinstance(diagnostics, str) else json.dumps(diagnostics, separators=(",", ":"), allow_nan=False)


def encode_approx_v2_result(draws: Any, log_weights: Any | None = None, diagnostics: Any | None = None) -> bytes:
    """Non-abstain v2 payload from `(C, N, D)` (or `(N, D)` = one chain) draws."""
    np = _np()
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, :, :]
    if x.ndim != 3:
        raise ProtocolError(f"draws must be (C, N, D) or (N, D), got {x.shape}")
    c, n, d = x.shape
    if c == 0 or n == 0:
        raise ProtocolError("n_chains and draws_per_chain must be >= 1 for non-abstain v2 result")
    flags = 0
    parts = [b"", np.ascontiguousarray(x, dtype="<f8").tobytes()]
    if log_weights is not None:
        lw = np.ascontiguousarray(np.asarray(log_weights, dtype=np.float64).reshape(-1), dtype="<f8")
        if lw.shape != (c * n,):
            raise ProtocolError(f"log_weights length {lw.size} != total_draws {c * n}")
        flags |= APPROX_V2_FLAG_HAS_LOG_WEIGHTS
        parts.append(lw.tobytes())
    diag = _diag_text(diagnostics)
    if diag is not None:
        flags |= APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON
        parts.append(_len_prefixed(diag, MAX_DIAGNOSTICS_JSON_BYTES, "diagnostics_json"))
    parts[0] = APPROX_V2_HDR.pack(c, n, d, flags)
    return b"".join(parts)


def encode_approx_v2_abstain(reason: str, diagnostics: Any | None = None, *, dim: int = 0) -> bytes:
    """Honest-abstention v2 payload (`C = N = 0`, reason, optional diagnostics)."""
    flags = APPROX_V2_FLAG_ABSTAIN
    diag = _diag_text(diagnostics)
    tail = b""
    if diag is not None:
        flags |= APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON
        tail = _len_prefixed(diag, MAX_DIAGNOSTICS_JSON_BYTES, "diagnostics_json")
    return APPROX_V2_HDR.pack(0, 0, int(dim), flags) + _len_prefixed(str(reason), MAX_ABSTAIN_REASON_BYTES, "abstain_reason") + tail


def decode_approx_v2_result(payload: bytes, dim: int, max_draws: int) -> ApproxResult:
    """v2 decoder with the exact validation of `protocol.rs::decode_approx_v2_result`."""
    np = _np()
    if len(payload) < APPROX_V2_HDR.size:
        raise ProtocolError(f"v2 result frame is {len(payload)} bytes, shorter than 16-byte header")
    c, n, got_dim, flags = APPROX_V2_HDR.unpack_from(payload, 0)
    if flags & ~APPROX_V2_ALL_FLAGS:
        raise ProtocolError(f"unknown v2 result flags: 0x{flags:x}")
    off = APPROX_V2_HDR.size
    if flags & APPROX_V2_FLAG_ABSTAIN:
        if flags & APPROX_V2_FLAG_HAS_LOG_WEIGHTS:
            raise ProtocolError("abstain v2 result cannot set APPROX_V2_FLAG_HAS_LOG_WEIGHTS")
        if c != 0 or n != 0:
            raise ProtocolError(f"abstain v2 result must have n_chains=0 and draws_per_chain=0, got ({c}, {n})")
        if got_dim not in (0, dim):
            raise ProtocolError(f"abstain v2 result has dim {got_dim}, expected 0 or {dim}")
        reason, off = _read_len_prefixed(payload, off, MAX_ABSTAIN_REASON_BYTES, "abstain_reason")
        diag = None
        if flags & APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON:
            diag, off = _read_len_prefixed(payload, off, MAX_DIAGNOSTICS_JSON_BYTES, "diagnostics_json")
        if off != len(payload):
            raise ProtocolError(f"abstain v2 result frame is {len(payload)} bytes, expected {off}")
        return ApproxResult(0, 0, dim, None, None, True, reason, diag)
    if c < 1 or n < 1:
        raise ProtocolError(f"v2 result requires n_chains >= 1 and draws_per_chain >= 1, got ({c}, {n})")
    if got_dim != dim:
        raise ProtocolError(f"draws have dim {got_dim}, target has {dim}")
    total = c * n
    if total < 2 or total > max_draws:
        raise ProtocolError(f"total draw count C*N={total} outside [2, {max_draws}]")
    nbytes = total * dim * 8
    if off + nbytes > len(payload):
        raise ProtocolError(f"v2 result frame truncated in draws: need {off + nbytes}, have {len(payload)}")
    draws = np.frombuffer(payload, dtype="<f8", count=total * dim, offset=off).astype(np.float64).reshape(c, n, dim)
    if not np.all(np.isfinite(draws)):
        raise ProtocolError("draws contain non-finite value")
    off += nbytes
    lw = None
    if flags & APPROX_V2_FLAG_HAS_LOG_WEIGHTS:
        if off + total * 8 > len(payload):
            raise ProtocolError(f"v2 result frame truncated in log_weights: need {off + total * 8}, have {len(payload)}")
        lw = np.frombuffer(payload, dtype="<f8", count=total, offset=off).astype(np.float64)
        _check_finite_lw(lw)
        off += total * 8
    diag = None
    if flags & APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON:
        diag, off = _read_len_prefixed(payload, off, MAX_DIAGNOSTICS_JSON_BYTES, "diagnostics_json")
    if off != len(payload):
        raise ProtocolError(f"v2 result frame is {len(payload)} bytes, expected {off}")
    return ApproxResult(c, n, dim, draws, lw, False, None, diag)


def decode_result_frame(tag: int, payload: bytes, dim: int, max_draws: int) -> ApproxResult:
    if tag == TAG_RESP_APPROX_BIN:
        return decode_approx_result(payload, dim, max_draws)
    if tag == TAG_RESP_APPROX_V2_BIN:
        return decode_approx_v2_result(payload, dim, max_draws)
    raise ProtocolError(f"expected an approximate result frame, got tag {tag}")


# ---------------------------------------------------------------------------
# Submission return values -> result frame
# ---------------------------------------------------------------------------


class Abstain(Exception):  # noqa: N818 - submission-facing name
    """Raise from `approximate()` to abstain honestly (v2 protocol only)."""

    def __init__(self, reason: str, diagnostics: Any | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.diagnostics = diagnostics


def encode_submission_output(raw: Any, *, version: int, dim: int) -> tuple[int, bytes]:
    """Turn a submission's `approximate()` return value into `(tag, payload)`.

    Accepted shapes: `(draws, log_weights)` or a mapping with `draws`, `log_weights`,
    `diagnostics`, `abstain` and `reason`. v1 accepts only non-abstaining 2D draws.
    """
    if isinstance(raw, dict):
        draws = raw.get("draws")
        lw = raw.get("log_weights")
        diag = raw.get("diagnostics")
        abstain = bool(raw.get("abstain", False))
        reason = str(raw.get("reason", "abstained"))
    elif isinstance(raw, tuple) and len(raw) == 2:
        draws, lw = raw
        diag, abstain, reason = None, False, ""
    else:
        raise ProtocolError(f"approximate() must return (draws, log_weights or None) or a dict, got {type(raw).__name__}")
    if version == 1:
        if abstain or diag is not None:
            raise ProtocolError("abstain and diagnostics need the v2 protocol (--protocol-v2)")
        np = _np()
        x = np.asarray(draws, dtype=np.float64)
        if x.ndim == 3:
            x = x.reshape(-1, x.shape[-1])
        return TAG_RESP_APPROX_BIN, encode_approx_result(x, lw)
    if abstain:
        return TAG_RESP_APPROX_V2_BIN, encode_approx_v2_abstain(reason, diag)
    return TAG_RESP_APPROX_V2_BIN, encode_approx_v2_result(draws, lw, diag)


__all__ = [name for name in dir() if name.isupper() or name in {
    "Abstain",
    "ApproxCmd",
    "ApproxResult",
    "ProtocolError",
    "decode_approx_cmd",
    "decode_approx_result",
    "decode_approx_v2_result",
    "decode_frame",
    "decode_result_frame",
    "encode_approx_cmd",
    "encode_approx_cmd_v2",
    "encode_approx_result",
    "encode_approx_v2_abstain",
    "encode_approx_v2_result",
    "encode_frame",
    "encode_submission_output",
    "is_oracle_op",
    "recv_exact",
    "recv_frame",
    "send_frame",
    "tag_limit",
}]
