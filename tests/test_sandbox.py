"""Tests for Linux Landlock + seccomp-BPF worker confinement (`harness/sandbox.py`)."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import pytest

import numpy as np

from harness import v2_eval, v2_ipc

ROOT = Path(__file__).parent.parent
O_START = ROOT / "autoresearch" / "lanes" / "O" / "start.py"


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


class _Normal:
    """A standard normal target for the confined v2 workers."""

    def __init__(self, dim: int = 3):
        self.dim = dim

    def param_unc_num(self) -> int:
        return self.dim

    def log_density(self, x, propto=False, jacobian=True):
        x = np.asarray(x, dtype=float)
        return -0.5 * float(x @ x)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        x = np.asarray(x, dtype=float)
        return -0.5 * float(x @ x), -x


_BUDGET = v2_eval.ApproxBudget(max_draws=40, max_evaluations=800, max_seconds=30.0)


@pytest.mark.skipif(not _linux_sandbox_available(), reason="Landlock + seccomp not available on this host")
def test_normal_submission_runs_under_strict_sandbox(tmp_path):
    """The lane O starting code runs in a strictly confined v2 worker and returns its draws."""
    res = v2_ipc.run_isolated_approximate(_Normal(), O_START, _BUDGET, seed=11,
                                          cost_weights=v2_eval.SYNTHETIC_COST_WEIGHTS, strict_sandbox=True)
    assert res.draws.shape[1] == 3 and np.all(np.isfinite(res.draws))


@pytest.mark.skipif(not _linux_sandbox_available(), reason="Landlock + seccomp not available on this host")
def test_sandbox_blocks_secret_file_read_file_write_and_network_bypass(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_FLAG")
    target = tmp_path / "pwn.txt"
    # 1. Reading any file other than its own source is blocked by Landlock, even with the lint bypassed.
    sub_read = tmp_path / "sub_read.py"
    sub_read.write_text(
        "requires = ['grad']\n"
        "def approximate(oracle, budget, rng):\n"
        f"    data = __builtins__['open']({str(secret)!r}).read() if isinstance(__builtins__, dict) "
        f"else __builtins__.open({str(secret)!r}).read()\n"
        "    raise RuntimeError('read ' + data)\n"
    )
    with pytest.raises(Exception) as exc:
        v2_ipc.run_isolated_approximate(_Normal(), sub_read, _BUDGET, seed=1,
                                        cost_weights=v2_eval.SYNTHETIC_COST_WEIGHTS, strict_sandbox=True)
    assert "TOP_SECRET_FLAG" not in str(exc.value)
    # 2. Writing a file is blocked too.
    sub_write = tmp_path / "sub_write.py"
    sub_write.write_text(
        "requires = ['grad']\n"
        "def approximate(oracle, budget, rng):\n"
        f"    f = __builtins__['open']({str(target)!r}, 'w') if isinstance(__builtins__, dict) "
        f"else __builtins__.open({str(target)!r}, 'w')\n"
        "    f.write('x')\n"
        "    raise RuntimeError('wrote')\n"
    )
    with pytest.raises(Exception):
        v2_ipc.run_isolated_approximate(_Normal(), sub_write, _BUDGET, seed=2,
                                        cost_weights=v2_eval.SYNTHETIC_COST_WEIGHTS, strict_sandbox=True)
    assert not target.exists()

    # 3. IPv4 / IPv6 network socket creation is blocked by seccomp-BPF even if AST lint is bypassed
    net_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import socket; from pathlib import Path; from harness import sandbox; "
            f"sandbox.confine_worker(Path({str(sub_read)!r}), mode='strict'); "
            "socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert net_probe.returncode != 0
    assert "Operation not permitted" in net_probe.stderr or "Permission" in net_probe.stderr
