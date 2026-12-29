from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from apin_eval.baselines import numenomics_adapter as na


def _write_smt_sysfs(root: Path, groups: list[tuple[int, ...]], *, use_dash_ranges: bool = False) -> None:
    """Populate a fake Linux `/sys/devices/system/cpu` tree with `thread_siblings_list` files."""
    for group in groups:
        if use_dash_ranges and len(group) == 2 and group[1] == group[0] + 1:
            text = f"{group[0]}-{group[1]}\n"
        else:
            text = ",".join(str(c) for c in group) + "\n"
        for cpu in group:
            topo = root / f"cpu{cpu}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "thread_siblings_list").write_text(text, encoding="utf-8")


def test_pinned_cpus_adjacent_smt_pairs(tmp_path: Path) -> None:
    # Ryzen-style adjacent SMT pairs: (0,1), (2,3), (4,5), (6,7)
    _write_smt_sysfs(tmp_path, [(0, 1), (2, 3), (4, 5), (6, 7)], use_dash_ranges=True)
    allowed = list(range(8))

    assert na.pinned_cpus(1, allowed=allowed, sys_cpu=tmp_path) == [0]
    assert na.pinned_cpus(4, allowed=allowed, sys_cpu=tmp_path) == [0, 2, 4, 6]
    # Filling sibling SMT threads only when n_threads > n_physical_cores
    assert na.pinned_cpus(5, allowed=allowed, sys_cpu=tmp_path) == [0, 2, 4, 6, 1]
    assert na.pinned_cpus(6, allowed=allowed, sys_cpu=tmp_path) == [0, 2, 4, 6, 1, 3]
    assert na.pinned_cpus(8, allowed=allowed, sys_cpu=tmp_path) == [0, 2, 4, 6, 1, 3, 5, 7]
    assert na.pinned_cpus(12, allowed=allowed, sys_cpu=tmp_path) == [0, 2, 4, 6, 1, 3, 5, 7]

    # Starting on primary CPU of core 1
    assert na.pinned_cpus(4, first_cpu=2, allowed=allowed, sys_cpu=tmp_path) == [2, 4, 6, 0]
    # Starting on sibling CPU of core 1: still starts at 3 and avoids sibling 2 until needed
    assert na.pinned_cpus(4, first_cpu=3, allowed=allowed, sys_cpu=tmp_path) == [3, 4, 6, 0]
    assert na.pinned_cpus(5, first_cpu=3, allowed=allowed, sys_cpu=tmp_path) == [3, 4, 6, 0, 2]


def test_pinned_cpus_interleaved_smt_pairs(tmp_path: Path) -> None:
    # Interleaved SMT pairs: (0,4), (1,5), (2,6), (3,7)
    _write_smt_sysfs(tmp_path, [(0, 4), (1, 5), (2, 6), (3, 7)])
    allowed = list(range(8))

    assert na.pinned_cpus(4, allowed=allowed, sys_cpu=tmp_path) == [0, 1, 2, 3]
    assert na.pinned_cpus(6, allowed=allowed, sys_cpu=tmp_path) == [0, 1, 2, 3, 4, 5]
    assert na.pinned_cpus(4, first_cpu=5, allowed=allowed, sys_cpu=tmp_path) == [5, 2, 3, 0]
    assert na.pinned_cpus(5, first_cpu=5, allowed=allowed, sys_cpu=tmp_path) == [5, 2, 3, 0, 1]


def test_pinned_cpus_respects_sched_getaffinity_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_smt_sysfs(tmp_path, [(0, 1), (2, 3), (4, 5), (6, 7)])
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {1, 2, 3, 5, 6}, raising=False)

    # 4 physical cores represented: {1}, {2,3}, {5}, {6}
    assert na.pinned_cpus(4, sys_cpu=tmp_path) == [1, 2, 5, 6]
    assert na.pinned_cpus(5, sys_cpu=tmp_path) == [1, 2, 5, 6, 3]
    assert na.pinned_cpus(3, first_cpu=3, sys_cpu=tmp_path) == [3, 5, 6]


def test_pinned_cpus_fallback_without_sysfs_or_affinity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "does-not-exist"
    assert na.pinned_cpus(4, allowed=[0, 1, 2, 3, 4, 5], sys_cpu=missing) == [0, 1, 2, 3]
    assert na.pinned_cpus(3, first_cpu=4, allowed=[0, 1, 2, 3, 4, 5], sys_cpu=missing) == [4, 5, 0]
    assert na.pinned_cpus(4, allowed=[], sys_cpu=missing) == []

    # Malformed sysfs file falls back cleanly
    bad_topo = tmp_path / "bad_sysfs" / "cpu0" / "topology"
    bad_topo.mkdir(parents=True)
    (bad_topo / "thread_siblings_list").write_text("not-a-cpu-list\n", encoding="utf-8")
    assert na.pinned_cpus(2, allowed=[0, 1, 2], sys_cpu=tmp_path / "bad_sysfs") == [0, 1]

    # Non-Linux fallback without os.sched_getaffinity
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert na.pinned_cpus(3, sys_cpu=missing) == [0, 1, 2]


def test_worker_supports_cpu_affinity_probe_is_cached_and_invalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    na._WORKER_CPU_AFFINITY_CACHE.clear()
    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")

    probe_calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        probe_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "Usage: numenomics-worker [--cpu-affinity <CSV>]\n", "")

    monkeypatch.setattr(na.subprocess, "run", fake_run)

    assert na._worker_supports_cpu_affinity(worker) is True
    assert na._worker_supports_cpu_affinity(worker) is True
    assert len(probe_calls) == 1
    assert probe_calls[0] == [str(worker), "--help"]

    # Updating the binary invalidates the (path, mtime_ns, size) cache entry
    worker.write_text("#!/bin/sh\n# rebuilt without flag\n", encoding="utf-8")
    monkeypatch.setattr(
        na.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "Usage: numenomics-worker [--threads <N>]\n", ""),
    )
    assert na._worker_supports_cpu_affinity(worker) is False


def test_prepare_pinned_command_prefers_worker_flag_then_taskset_then_preexec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    na._WORKER_CPU_AFFINITY_CACHE.clear()
    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    base_cmd = [str(worker), "--threads", "4"]

    # 1. Preferred: worker supports --cpu-affinity -> no taskset, no preexec_fn
    monkeypatch.setattr(na, "_worker_supports_cpu_affinity", lambda _w: True)
    monkeypatch.setattr(na.shutil, "which", lambda _name: "/usr/bin/taskset")
    monkeypatch.setattr(na.sys, "platform", "linux")
    cmd, preexec = na._prepare_pinned_command(base_cmd, worker=worker, cpus=[0, 2, 4, 6])
    assert cmd == [str(worker), "--threads", "4", "--cpu-affinity", "0,2,4,6"]
    assert preexec is None

    # 2. Fallback: worker lacks --cpu-affinity, Linux taskset present -> taskset -c, no preexec_fn
    monkeypatch.setattr(na, "_worker_supports_cpu_affinity", lambda _w: False)
    cmd, preexec = na._prepare_pinned_command(base_cmd, worker=worker, cpus=[0, 2, 4, 6])
    assert cmd == ["/usr/bin/taskset", "-c", "0,2,4,6", str(worker), "--threads", "4"]
    assert preexec is None

    # 3. Last resort: neither --cpu-affinity nor taskset -> preexec_fn calls sched_setaffinity
    monkeypatch.setattr(na.shutil, "which", lambda _name: None)
    recorded_affinity: list[tuple[int, set[int]]] = []
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda pid, mask: recorded_affinity.append((pid, set(mask))),
        raising=False,
    )
    cmd, preexec = na._prepare_pinned_command(base_cmd, worker=worker, cpus=[0, 2, 4, 6])
    assert cmd == base_cmd
    assert callable(preexec)
    preexec()
    assert recorded_affinity == [(0, {0, 2, 4, 6})]

    # Empty cpus -> no pinning wrapper and no preexec_fn
    cmd, preexec = na._prepare_pinned_command(base_cmd, worker=worker, cpus=[])
    assert cmd == base_cmd
    assert preexec is None


@pytest.mark.parametrize("supports_flag", [True, False])
def test_run_numenomics_metered_stan_avoids_preexec_fn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supports_flag: bool
) -> None:
    na._WORKER_CPU_AFFINITY_CACHE.clear()
    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    meter = tmp_path / "libapin_meter.so"
    meter.write_bytes(b"")
    real_so = tmp_path / "real.so"
    real_so.write_bytes(b"")
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    data = tmp_path / "data.json"
    data.write_text('{"D": 1}', encoding="utf-8")

    monkeypatch.setattr(na, "pinned_cpus", lambda threads, first_cpu=None: [0, 2, 4, 6][:threads])
    monkeypatch.setattr(na.sys, "platform", "linux")
    monkeypatch.setattr(na.shutil, "which", lambda _name: "/usr/bin/taskset")

    captured: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if len(cmd) == 2 and cmd[1] == "--help":
            out = "  --cpu-affinity <CSV>\n" if supports_flag else "  --threads <N>\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        captured.append((list(cmd), dict(kw)))
        return subprocess.CompletedProcess(cmd, 1, "", "mock stop")

    monkeypatch.setattr(na.subprocess, "run", fake_run)

    res = na.run_numenomics_metered_stan(
        case_id="mock_case",
        stan_file=stan,
        data_file=data,
        worker_binary=worker,
        meter_so=meter,
        real_so=real_so,
        threads=4,
    )
    assert res["status"] == "crash"
    assert len(captured) == 1
    cmd, kw = captured[0]
    assert "preexec_fn" not in kw
    if supports_flag:
        assert cmd[0] == str(worker)
        idx = cmd.index("--cpu-affinity")
        assert cmd[idx + 1] == "0,2,4,6"
    else:
        assert cmd[:3] == ["/usr/bin/taskset", "-c", "0,2,4,6"]
        assert cmd[3] == str(worker)
        assert "--cpu-affinity" not in cmd


@pytest.mark.parametrize("supports_flag", [True, False])
def test_run_numenomics_native_avoids_preexec_fn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supports_flag: bool
) -> None:
    na._WORKER_CPU_AFFINITY_CACHE.clear()
    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")

    monkeypatch.setattr(na, "pinned_cpus", lambda threads, first_cpu=None: [0, 2, 4, 6][:threads])
    monkeypatch.setattr(na.sys, "platform", "linux")
    monkeypatch.setattr(na.shutil, "which", lambda _name: "/usr/bin/taskset")

    captured: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if len(cmd) == 2 and cmd[1] == "--help":
            out = "  --cpu-affinity <CSV>\n" if supports_flag else "  --threads <N>\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        captured.append((list(cmd), dict(kw)))
        return subprocess.CompletedProcess(cmd, 1, "", "mock stop")

    monkeypatch.setattr(na.subprocess, "run", fake_run)

    res = na.run_numenomics_native(
        case_id="mock_case",
        model_file=stan,
        data_file=None,
        worker_binary=worker,
        regime="ported",
        threads=4,
    )
    assert res["status"] == "crash"
    assert len(captured) == 1
    cmd, kw = captured[0]
    assert "preexec_fn" not in kw
    if supports_flag:
        assert cmd[0] == str(worker)
        idx = cmd.index("--cpu-affinity")
        assert cmd[idx + 1] == "0,2,4,6"
    else:
        assert cmd[:3] == ["/usr/bin/taskset", "-c", "0,2,4,6"]
        assert cmd[3] == str(worker)
        assert "--cpu-affinity" not in cmd
