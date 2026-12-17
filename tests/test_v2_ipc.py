"""`harness.v2_ipc`: byte-level mirror of `crates/apin-broker/src/protocol.rs` (v1 + v2)."""

from __future__ import annotations

import re
import socket
import struct
from pathlib import Path

import numpy as np
import pytest

from harness import v2_ipc as ipc

PROTOCOL_RS = Path(__file__).resolve().parent.parent / "crates" / "apin-broker" / "src" / "protocol.rs"


def _rust_consts() -> dict[str, int]:
    out: dict[str, int] = {}
    text = PROTOCOL_RS.read_text(encoding="utf-8")
    for name, expr in re.findall(r"pub const ([A-Z0-9_]+): (?:u8|u32|usize) =\s*([^;]+);", text):
        expr = " ".join(expr.split())
        try:
            out[name] = int(eval(expr, {"__builtins__": {}}, dict(out)))  # noqa: S307 - integer literals/shifts from our own crate
        except Exception:
            continue
    return out


@pytest.mark.skipif(not PROTOCOL_RS.is_file(), reason="broker crate not present")
def test_constants_match_protocol_rs() -> None:
    rust = _rust_consts()
    assert len(rust) >= 30
    for name, value in rust.items():
        assert getattr(ipc, name) == value, name


def test_struct_layouts() -> None:
    assert ipc.FRAME_HDR.size == 5
    assert ipc.APPROX_CMD.size == 32
    assert ipc.APPROX_CMD_V2.size == 40
    assert ipc.APPROX_HDR.size == 12
    assert ipc.APPROX_V2_HDR.size == 16


def test_frame_roundtrip_and_limits() -> None:
    buf = ipc.encode_frame(ipc.TAG_OP_DENSITY, b"abc")
    assert buf[:5] == struct.pack("<BI", ipc.TAG_OP_DENSITY, 3)
    assert ipc.decode_frame(buf) == (ipc.TAG_OP_DENSITY, b"abc")
    with pytest.raises(ipc.ProtocolError):
        ipc.decode_frame(buf[:-1])
    big = struct.pack("<BI", ipc.TAG_OP_DENSITY, ipc.MAX_CONTROL_FRAME_BYTES + 1)
    with pytest.raises(ipc.ProtocolError, match="limit"):
        ipc.decode_frame(big)
    for batch_tag in (ipc.TAG_OP_DENSITY_BATCH, ipc.TAG_OP_GRAD_BATCH, ipc.TAG_VAL_DENSITY_BATCH, ipc.TAG_VAL_GRAD_BATCH):
        assert ipc.tag_limit(batch_tag) == ipc.MAX_FRAME_BYTES
    assert ipc.tag_limit(ipc.TAG_RESP_APPROX_V2_BIN) == ipc.MAX_FRAME_BYTES
    assert ipc.is_oracle_op(ipc.TAG_OP_GRAD_BATCH) and not ipc.is_oracle_op(ipc.TAG_CMD_APPROXIMATE)


def test_socket_send_recv() -> None:
    a, b = socket.socketpair()
    try:
        ipc.send_frame(a, ipc.TAG_CMD_APPROXIMATE_V2, ipc.encode_approx_cmd_v2(100, 1000, 2.5, 7, 4, 0))
        tag, payload = ipc.recv_frame(b)
    finally:
        a.close()
        b.close()
    cmd = ipc.decode_approx_cmd(tag, payload)
    assert (cmd.max_draws, cmd.max_evaluations, cmd.max_seconds, cmd.seed, cmd.n_chains, cmd.version) == (100, 1000, 2.5, 7, 4, 2)


def test_v1_command_compat() -> None:
    cmd = ipc.decode_approx_cmd(ipc.TAG_CMD_APPROXIMATE, ipc.encode_approx_cmd(10, 20, 1.0, 3))
    assert cmd.version == 1 and cmd.n_chains == 1
    with pytest.raises(ipc.ProtocolError):
        ipc.decode_approx_cmd(ipc.TAG_CMD_APPROXIMATE, ipc.encode_approx_cmd_v2(10, 20, 1.0, 3))
    with pytest.raises(ipc.ProtocolError):
        ipc.decode_approx_cmd(ipc.TAG_OP_DENSITY, b"")


def test_v1_result_roundtrip_is_one_chain() -> None:
    x = np.arange(12, dtype=float).reshape(6, 2)
    lw = np.linspace(-1, 0, 6)
    r = ipc.decode_approx_result(ipc.encode_approx_result(x, lw), 2, 100)
    assert r.version == 1 and r.draws.shape == (1, 6, 2) and r.n_draws == 6
    np.testing.assert_array_equal(r.flat_draws(), x)
    np.testing.assert_array_equal(r.log_weights, lw)
    with pytest.raises(ipc.ProtocolError, match="dim"):
        ipc.decode_approx_result(ipc.encode_approx_result(x), 3, 100)
    with pytest.raises(ipc.ProtocolError, match="outside"):
        ipc.decode_approx_result(ipc.encode_approx_result(x), 2, 5)


def test_v2_result_roundtrip_chains_weights_diagnostics() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 5, 4))
    lw = rng.standard_normal(15)
    diag = {"rhat": 1.01, "divergences": 0}
    payload = ipc.encode_approx_v2_result(x, lw, diag)
    c, n, d, flags = ipc.APPROX_V2_HDR.unpack_from(payload, 0)
    assert (c, n, d) == (3, 5, 4)
    assert flags == ipc.APPROX_V2_FLAG_HAS_LOG_WEIGHTS | ipc.APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON
    r = ipc.decode_result_frame(ipc.TAG_RESP_APPROX_V2_BIN, payload, 4, 15)
    np.testing.assert_array_equal(r.draws, x)
    np.testing.assert_array_equal(r.log_weights, lw)
    assert r.diagnostics() == diag and not r.abstained
    with pytest.raises(ipc.ProtocolError, match="outside"):
        ipc.decode_approx_v2_result(payload, 4, 14)
    with pytest.raises(ipc.ProtocolError, match="expected"):
        ipc.decode_approx_v2_result(payload + b"\0", 4, 15)


def test_v2_abstain_roundtrip_and_validation() -> None:
    payload = ipc.encode_approx_v2_abstain("multimodal; cannot certify", {"modes_found": 3}, dim=2)
    r = ipc.decode_approx_v2_result(payload, 2, 100)
    assert r.abstained and r.draws is None and r.abstain_reason == "multimodal; cannot certify"
    assert r.diagnostics() == {"modes_found": 3}
    bad = bytearray(payload)
    struct.pack_into("<IIII", bad, 0, 0, 0, 2, ipc.APPROX_V2_FLAG_ABSTAIN | ipc.APPROX_V2_FLAG_HAS_LOG_WEIGHTS)
    with pytest.raises(ipc.ProtocolError, match="LOG_WEIGHTS"):
        ipc.decode_approx_v2_result(bytes(bad), 2, 100)
    struct.pack_into("<IIII", bad, 0, 1, 0, 2, ipc.APPROX_V2_FLAG_ABSTAIN | ipc.APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON)
    with pytest.raises(ipc.ProtocolError, match="n_chains=0"):
        ipc.decode_approx_v2_result(bytes(bad), 2, 100)
    with pytest.raises(ipc.ProtocolError, match="exceeds"):
        ipc.encode_approx_v2_abstain("x" * (ipc.MAX_ABSTAIN_REASON_BYTES + 1))
    with pytest.raises(ipc.ProtocolError, match="exceeds"):
        ipc.encode_approx_v2_result(np.zeros((1, 2, 1)), diagnostics="y" * (ipc.MAX_DIAGNOSTICS_JSON_BYTES + 1))


def test_v2_rejects_unknown_flags_and_bad_values() -> None:
    payload = bytearray(ipc.encode_approx_v2_result(np.zeros((1, 3, 2))))
    struct.pack_into("<I", payload, 12, 1 << 7)
    with pytest.raises(ipc.ProtocolError, match="unknown"):
        ipc.decode_approx_v2_result(bytes(payload), 2, 10)
    nan = ipc.encode_approx_v2_result(np.array([[[0.0, np.nan], [1.0, 2.0]]]))
    with pytest.raises(ipc.ProtocolError, match="non-finite"):
        ipc.decode_approx_v2_result(nan, 2, 10)
    with pytest.raises(ipc.ProtocolError, match="NaN"):
        ipc.decode_approx_v2_result(ipc.encode_approx_v2_result(np.zeros((1, 2, 1)), [0.0, np.nan]), 1, 10)
    with pytest.raises(ipc.ProtocolError, match="no finite"):
        ipc.decode_approx_v2_result(ipc.encode_approx_v2_result(np.zeros((1, 2, 1)), [-np.inf, -np.inf]), 1, 10)
    with pytest.raises(ipc.ProtocolError, match="utf-8|UTF-8"):
        p = ipc.APPROX_V2_HDR.pack(0, 0, 0, ipc.APPROX_V2_FLAG_ABSTAIN) + struct.pack("<I", 2) + b"\xff\xfe"
        ipc.decode_approx_v2_result(p, 1, 10)


def test_submission_output_shapes() -> None:
    x = np.ones((4, 2))
    tag, p = ipc.encode_submission_output((x, None), version=1, dim=2)
    assert tag == ipc.TAG_RESP_APPROX_BIN
    tag, p = ipc.encode_submission_output({"draws": x.reshape(2, 2, 2), "diagnostics": {"a": 1}}, version=2, dim=2)
    r = ipc.decode_result_frame(tag, p, 2, 10)
    assert tag == ipc.TAG_RESP_APPROX_V2_BIN and r.n_chains == 2 and r.diagnostics() == {"a": 1}
    tag, p = ipc.encode_submission_output({"abstain": True, "reason": "budget too small"}, version=2, dim=2)
    assert ipc.decode_result_frame(tag, p, 2, 10).abstain_reason == "budget too small"
    with pytest.raises(ipc.ProtocolError, match="v2"):
        ipc.encode_submission_output({"abstain": True}, version=1, dim=2)
    with pytest.raises(ipc.ProtocolError):
        ipc.encode_submission_output([x], version=2, dim=2)
    ab = ipc.Abstain("why", {"k": 1})
    assert ab.reason == "why" and ab.diagnostics == {"k": 1}
