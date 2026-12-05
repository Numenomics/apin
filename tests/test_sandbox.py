"""Tests for Linux Landlock + seccomp-BPF worker confinement (`harness/sandbox.py`)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from harness import sandbox

ROOT = Path(__file__).parent.parent


def _linux_sandbox_available() -> bool:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        return False
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from harness import sandbox; "
            "r = sandbox.confine_worker(Path(sandbox.__file__), mode='strict'); assert r['active']",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


def test_ci_linux_requires_strict_sandbox() -> None:
    """Linux CI enables unprivileged user namespaces; strict sandbox must never silently skip there."""
    if os.environ.get("CI") and platform.system() == "Linux":
        res = sandbox.probe_strict_sandbox()
        assert res.get("active") is True, f"strict sandbox must be active in Linux CI: {res}"


@pytest.mark.skipif(not _linux_sandbox_available(), reason="Landlock + seccomp not available on this host")
def test_strict_sandbox_preflight_probe_succeeds() -> None:
    """`probe_strict_sandbox()` confirms Landlock + seccomp confinement activates cleanly."""
    res = sandbox.probe_strict_sandbox()
    assert res.get("active") is True, f"strict sandbox probe did not activate: {res}"


@pytest.mark.skipif(not _linux_sandbox_available(), reason="Landlock + seccomp not available on this host")
def test_sandbox_allows_own_source_and_blocks_secret_read_write_and_network(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed.py"
    allowed.write_text("VALUE = 42\n", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_FLAG", encoding="utf-8")
    target = tmp_path / "pwn.txt"

    # 1. Reading the explicitly permitted source file succeeds under strict confinement.
    ok_read = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from harness import sandbox; "
            f"p = Path({str(allowed)!r}); "
            "r = sandbox.confine_worker(p, mode='strict'); assert r['active']; "
            "assert 'VALUE = 42' in p.read_text(encoding='utf-8')",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert ok_read.returncode == 0, ok_read.stderr

    # 2. Reading any sibling file outside the permitted source is blocked by Landlock.
    bad_read = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from harness import sandbox; "
            f"sandbox.confine_worker(Path({str(allowed)!r}), mode='strict'); "
            f"print(Path({str(secret)!r}).read_text(encoding='utf-8'))",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert bad_read.returncode != 0
    assert "TOP_SECRET_FLAG" not in bad_read.stdout
    assert "TOP_SECRET_FLAG" not in bad_read.stderr

    # 3. Writing a file is blocked by Landlock.
    bad_write = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from harness import sandbox; "
            f"sandbox.confine_worker(Path({str(allowed)!r}), mode='strict'); "
            f"Path({str(target)!r}).write_text('pwn', encoding='utf-8')",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert bad_write.returncode != 0
    assert not target.exists()

    # 4. IPv4 / IPv6 network socket creation is blocked by seccomp-BPF.
    net_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import socket; from pathlib import Path; from harness import sandbox; "
            f"sandbox.confine_worker(Path({str(allowed)!r}), mode='strict'); "
            "socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert net_probe.returncode != 0
    assert "Operation not permitted" in net_probe.stderr or "Permission" in net_probe.stderr
