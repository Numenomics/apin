"""Unit tests for anti-thermal-bias telemetry, balanced ordering, calibration warmup, and eval hygiene."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import eval_orchestrator as co
from apin_eval import thermal_telemetry as tt
from apin_eval.baselines import _jax_lane, blackjax_smc_adapter, numpyro_adapter
from apin_eval.frontier_stan import _canonical_target


# ---------------------------------------------------------------------------
# 1. Williams balanced cyclic contender ordering
# ---------------------------------------------------------------------------


def test_balanced_peer_order_williams_symmetry_even_and_odd() -> None:
    # Even peer count: across m consecutive seeds, every peer visits every position exactly once.
    for m in (2, 4, 6, 8):
        peers = [f"p{i}" for i in range(m)]
        for model_idx in (0, 1, 3):
            pos_counts = {p: Counter() for p in peers}
            for seed in range(m):
                ordered = tt.balanced_peer_order(peers, model_idx, seed)
                assert [pos for pos, _ in ordered] == list(range(m))
                names = [name for _, name in ordered]
                assert len(names) == m and set(names) == set(peers)
                for pos, name in ordered:
                    pos_counts[name][pos] += 1
            for p in peers:
                assert dict(pos_counts[p]) == {pos: 1 for pos in range(m)}

    # Odd peer count: across 2*m consecutive seeds, every peer visits every position exactly twice,
    # and every peer sees both immediate neighbors equally (predecessor carryover cancels).
    for m in (3, 5):
        peers = [f"p{i}" for i in range(m)]
        pos_counts = {p: Counter() for p in peers}
        pred_counts = {p: Counter() for p in peers}
        for seed in range(2 * m):
            ordered = tt.balanced_peer_order(peers, model_idx=2, seed=seed)
            assert [pos for pos, _ in ordered] == list(range(m))
            names = [name for _, name in ordered]
            assert set(names) == set(peers)
            for pos, name in ordered:
                pos_counts[name][pos] += 1
                if pos > 0:
                    pred_counts[name][names[pos - 1]] += 1
        for p in peers:
            assert dict(pos_counts[p]) == {pos: 2 for pos in range(m)}
        # Every peer's forward neighbor and backward neighbor precede it equally.
        for idx, p in enumerate(peers):
            prev_neighbor = peers[(idx - 1) % m]
            next_neighbor = peers[(idx + 1) % m]
            assert pred_counts[p][prev_neighbor] == pred_counts[p][next_neighbor] > 0


def test_balanced_peer_order_odd_seed_reverses_direction() -> None:
    peers = ["a", "b", "c", "d"]
    even = [p for _, p in tt.balanced_peer_order(peers, model_idx=0, seed=0)]
    odd = [p for _, p in tt.balanced_peer_order(peers, model_idx=0, seed=1)]
    assert even == ["a", "b", "c", "d"]  # s=0, step=+1
    assert odd == ["b", "a", "d", "c"]   # s=1, step=-1 (reversed cyclic traversal)

    with pytest.raises(ValueError, match="non-empty"):
        tt.balanced_peer_order([], 0, 0)


def test_make_plan_balanced_peer_order_flag() -> None:
    methods = ["m0", "m1", "m2", "m3"]
    plan_bal = co.make_plan(("exact_bimodal_2d",), methods, n_seeds=4, balanced_peer_order=True)
    # Seed 1 (block 1) should traverse backward starting at s=(0+1)%4=1 -> m1, m0, m3, m2
    b1_bal = [c["method"] for c in sorted((c for c in plan_bal["cells"] if c["block"] == 1), key=lambda c: c["order"])]
    assert b1_bal == ["m1", "m0", "m3", "m2"]

    plan_lat = co.make_plan(("exact_bimodal_2d",), methods, n_seeds=4, balanced_peer_order=False)
    b1_lat = [c["method"] for c in sorted((c for c in plan_lat["cells"] if c["block"] == 1), key=lambda c: c["order"])]
    assert b1_lat == ["m1", "m2", "m3", "m0"]


# ---------------------------------------------------------------------------
# 2. ThermalMonitor mocked sysfs & graceful degradation
# ---------------------------------------------------------------------------


def _build_mock_sysfs(
    sys_root: Path,
    *,
    cpu_freqs_khz: dict[int, int],
    hwmon_temp_driver: str = "k10temp",
    tctl_mc: int = 62_500,
    ppt_uw: int | None = 28_500_000,
    acpitz_mc: int | None = 44_000,
    throttle_count: int | None = None,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    sys_cpu = sys_root / "devices" / "system" / "cpu"
    for cpu, khz in cpu_freqs_khz.items():
        cpufreq = sys_cpu / f"cpu{cpu}" / "cpufreq"
        cpufreq.mkdir(parents=True, exist_ok=True)
        fp = cpufreq / "scaling_cur_freq"
        fp.write_text(f"{khz}\n", encoding="utf-8")
        paths[f"freq_{cpu}"] = fp
        (cpufreq / "scaling_driver").write_text("amd-pstate-epp\n", encoding="utf-8")
        (cpufreq / "scaling_governor").write_text("performance\n", encoding="utf-8")
        (cpufreq / "energy_performance_preference").write_text("performance\n", encoding="utf-8")

    boost_dir = sys_cpu / "cpufreq"
    boost_dir.mkdir(parents=True, exist_ok=True)
    (boost_dir / "boost").write_text("1\n", encoding="utf-8")

    hw0 = sys_root / "class" / "hwmon" / "hwmon0"
    hw0.mkdir(parents=True, exist_ok=True)
    (hw0 / "name").write_text(f"{hwmon_temp_driver}\n", encoding="utf-8")
    tctl_path = hw0 / "temp1_input"
    tctl_path.write_text(f"{tctl_mc}\n", encoding="utf-8")
    paths["tctl"] = tctl_path

    if ppt_uw is not None:
        hw1 = sys_root / "class" / "hwmon" / "hwmon1"
        hw1.mkdir(parents=True, exist_ok=True)
        (hw1 / "name").write_text("amdgpu\n", encoding="utf-8")
        ppt_path = hw1 / "power1_input"
        ppt_path.write_text(f"{ppt_uw}\n", encoding="utf-8")
        paths["ppt"] = ppt_path

    if acpitz_mc is not None:
        tz0 = sys_root / "class" / "thermal" / "thermal_zone0"
        tz0.mkdir(parents=True, exist_ok=True)
        (tz0 / "type").write_text("acpitz\n", encoding="utf-8")
        acp_path = tz0 / "temp"
        acp_path.write_text(f"{acpitz_mc}\n", encoding="utf-8")
        paths["acpitz"] = acp_path

    if throttle_count is not None:
        first_cpu = min(cpu_freqs_khz)
        tt_dir = sys_cpu / f"cpu{first_cpu}" / "thermal_throttle"
        tt_dir.mkdir(parents=True, exist_ok=True)
        tc_path = tt_dir / "package_throttle_count"
        tc_path.write_text(f"{throttle_count}\n", encoding="utf-8")
        paths["throttle"] = tc_path

    return paths


def test_thermal_monitor_reads_mocked_amd_and_intel_sysfs(tmp_path: Path) -> None:
    sys_amd = tmp_path / "sys_amd"
    paths = _build_mock_sysfs(
        sys_amd,
        cpu_freqs_khz={0: 4_200_000, 2: 4_000_000},
        hwmon_temp_driver="k10temp",
        tctl_mc=64_000,
        ppt_uw=30_000_000,
        acpitz_mc=45_000,
        throttle_count=None,  # AMD has no Intel package_throttle_count
    )
    with tt.ThermalMonitor([0, 2], interval_s=0.05, sys_root=sys_amd) as mon:
        time.sleep(0.08)
        paths["freq_0"].write_text("3800000\n", encoding="utf-8")
        paths["freq_2"].write_text("3800000\n", encoding="utf-8")
        paths["tctl"].write_text("72500\n", encoding="utf-8")
        paths["ppt"].write_text("34000000\n", encoding="utf-8")
        time.sleep(0.08)

    s = mon.summary()
    assert s["n_samples"] >= 3
    assert s["freq_mhz_start"] == pytest.approx(4100.0)
    assert s["freq_mhz_end"] == pytest.approx(3800.0)
    assert s["freq_mhz_min"] == pytest.approx(3800.0)
    assert 3800.0 <= s["freq_mhz_mean"] <= 4100.0
    assert s["pkg_temp_c_start"] == pytest.approx(64.0)
    assert s["pkg_temp_c_max"] == pytest.approx(72.5)
    assert 64.0 <= s["pkg_temp_c_mean"] <= 72.5
    assert 30.0 <= s["ppt_w_mean"] <= 34.0
    assert s["acpitz_c_start"] == pytest.approx(45.0)
    assert s["thermal_throttle_delta"] is None
    assert s["host_clock_policy"] == {
        "scaling_driver": "amd-pstate-epp",
        "scaling_governor": "performance",
        "energy_performance_preference": "performance",
        "boost": 1,
    }

    # Intel fallback (`coretemp` + `package_throttle_count` delta)
    sys_intel = tmp_path / "sys_intel"
    intel_paths = _build_mock_sysfs(
        sys_intel,
        cpu_freqs_khz={0: 3_500_000},
        hwmon_temp_driver="coretemp",
        tctl_mc=58_000,
        ppt_uw=None,
        acpitz_mc=None,
        throttle_count=10,
    )
    with tt.ThermalMonitor([0], interval_s=0.05, sys_root=sys_intel) as mon_i:
        intel_paths["throttle"].write_text("13\n", encoding="utf-8")
    si = mon_i.summary()
    assert si["pkg_temp_c_start"] == pytest.approx(58.0)
    assert si["ppt_w_mean"] is None
    assert si["acpitz_c_start"] is None
    assert si["thermal_throttle_delta"] == 3


def test_thermal_monitor_graceful_degradation_when_sysfs_missing(tmp_path: Path) -> None:
    empty_sys = tmp_path / "nonexistent_sys"
    with tt.ThermalMonitor([0, 1], interval_s=0.05, sys_root=empty_sys) as mon:
        pass
    s = mon.summary()
    assert s["n_samples"] == 0
    for key in (
        "freq_mhz_mean",
        "freq_mhz_min",
        "freq_mhz_start",
        "freq_mhz_end",
        "pkg_temp_c_start",
        "pkg_temp_c_mean",
        "pkg_temp_c_max",
        "ppt_w_mean",
        "acpitz_c_start",
        "thermal_throttle_delta",
    ):
        assert s[key] is None
    assert s["host_clock_policy"] == {
        "scaling_driver": None,
        "scaling_governor": None,
        "energy_performance_preference": None,
        "boost": None,
    }


def test_steady_state_prewarm_zero_skips_and_short_runs(tmp_path: Path) -> None:
    sys_mock = tmp_path / "sys_pw"
    _build_mock_sysfs(sys_mock, cpu_freqs_khz={0: 4_000_000}, tctl_mc=60_000)

    skipped = tt.run_steady_state_prewarm([0], seconds=0.0, sys_root=sys_mock)
    assert skipped["skipped"] is True
    assert skipped["elapsed_s"] == 0.0
    assert skipped["pkg_temp_c_start"] == pytest.approx(60.0)
    assert skipped["freq_mhz_start"] == pytest.approx(4000.0)

    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    ran = tt.run_steady_state_prewarm([allowed_cpu], seconds=0.1, sys_root=sys_mock)
    assert ran["skipped"] is False
    assert ran["elapsed_s"] >= 0.08
    assert ran["cpu_ids"] == [allowed_cpu]


def test_steady_state_prewarm_raises_when_child_worker_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingProc:
        exitcode = 1

        def start(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            pass

        def is_alive(self) -> bool:
            return False

        def terminate(self) -> None:
            pass

    monkeypatch.setattr(
        tt.multiprocessing,
        "get_context",
        lambda name: SimpleNamespace(Process=lambda target, args: FailingProc()),
    )
    with pytest.raises(RuntimeError, match="prewarm burn worker"):
        tt.run_steady_state_prewarm([0], seconds=1.0, sys_root=tmp_path / "no_sys")


def test_main_file_is_spawnable_and_parse_cpu_ids_arg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_script = tmp_path / "script.py"
    real_script.write_text("pass\n", encoding="utf-8")

    monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace(__file__=str(real_script)))
    assert tt._main_file_is_spawnable() is True

    for fake_main in (
        SimpleNamespace(),
        SimpleNamespace(__file__=None),
        SimpleNamespace(__file__=""),
        SimpleNamespace(__file__="<stdin>"),
        SimpleNamespace(__file__="<string>"),
        SimpleNamespace(__file__=str(tmp_path / "does_not_exist.py")),
    ):
        monkeypatch.setitem(sys.modules, "__main__", fake_main)
        assert tt._main_file_is_spawnable() is False

    assert tt._parse_cpu_ids_arg(None) is None
    assert tt._parse_cpu_ids_arg("0,2,4,6") == [0, 2, 4, 6]
    assert tt._parse_cpu_ids_arg("0-2,6,2") == [0, 1, 2, 6]
    for bad_cpus in ("", "  ", ",", "0,,2", "0,", ",0", "3-1", "-1", "a-b", "0-1-2", "foo"):
        with pytest.raises(ValueError):
            tt._parse_cpu_ids_arg(bad_cpus)


def test_steady_state_prewarm_cli_and_api_reject_malformed_args(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sys_mock = tmp_path / "no_sys"

    # CLI rejects malformed --cpus and non-finite / negative --seconds with non-zero exit code.
    bad_cli_invocations = [
        ["--cpus", "", "--seconds", "0", "--sys-root", str(sys_mock)],
        ["--cpus", ",", "--seconds", "0", "--sys-root", str(sys_mock)],
        ["--cpus", "0,,2", "--seconds", "0", "--sys-root", str(sys_mock)],
        ["--cpus", "3-1", "--seconds", "0", "--sys-root", str(sys_mock)],
        ["--cpus", "-1", "--seconds", "0", "--sys-root", str(sys_mock)],
        ["--cpus", "a-b", "--seconds", "0", "--sys-root", str(sys_mock)],
        ["--cpus", "0", "--seconds", "nan", "--sys-root", str(sys_mock)],
        ["--cpus", "0", "--seconds", "inf", "--sys-root", str(sys_mock)],
        ["--cpus", "0", "--seconds", "-inf", "--sys-root", str(sys_mock)],
        ["--cpus", "0", "--seconds", "-1", "--sys-root", str(sys_mock)],
    ]
    for argv in bad_cli_invocations:
        with pytest.raises(SystemExit) as exc_info:
            tt.main(argv)
        assert exc_info.value.code != 0
        _ = capsys.readouterr()

    # Python API also rejects negative/non-finite seconds and empty/negative explicit cpu_ids.
    for bad_sec in (float("nan"), float("inf"), float("-inf"), -0.5, -1.0):
        with pytest.raises(ValueError, match="finite non-negative"):
            tt.run_steady_state_prewarm([0], seconds=bad_sec, sys_root=sys_mock)
    with pytest.raises(ValueError, match="empty"):
        tt.run_steady_state_prewarm([], seconds=0.0, sys_root=sys_mock)
    with pytest.raises(ValueError, match="negative CPU id"):
        tt.run_steady_state_prewarm([-1], seconds=0.0, sys_root=sys_mock)


def test_steady_state_prewarm_recursion_guard_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace(__file__="<stdin>"))
    monkeypatch.setenv(tt._PREWARM_SUBPROCESS_ENV_GUARD, "1")

    popen_called = False

    def fail_if_popen(*args: Any, **kwargs: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("subprocess.Popen must not be called when recursion guard is set")

    monkeypatch.setattr(tt.subprocess, "Popen", fail_if_popen)

    with pytest.raises(RuntimeError, match="already inside delegated subprocess"):
        tt.run_steady_state_prewarm([0], seconds=0.1, sys_root=tmp_path / "no_sys")
    with pytest.raises(RuntimeError, match="refusing recursive"):
        tt._run_steady_state_prewarm_subprocess((0,), 0.1, sys_root=tmp_path / "no_sys")
    assert popen_called is False


def test_steady_state_prewarm_subprocess_timeout_and_interrupt_kill_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_popen = subprocess.Popen
    seen_start_new_session: list[bool] = []
    seen_env_guards: list[str | None] = []

    def _wait_for_pid_file(path: Path, deadline_s: float = 5.0) -> int:
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            if path.is_file():
                text = path.read_text(encoding="utf-8").strip()
                if text.isdigit():
                    return int(text)
            time.sleep(0.02)
        raise AssertionError(f"grandchild PID file {path} was not written in time")

    def _pid_is_gone(pid: int, deadline_s: float = 2.0) -> bool:
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.02)
        return False

    # 1. Timeout path: child spawns a SIGTERM-ignoring grandchild in the same process group.
    #    Bounded wait must time out, SIGTERM/SIGKILL the entire process group, reap child, and raise RuntimeError.
    gc_pid_timeout = tmp_path / "gc_timeout.pid"
    sleeper_script = (
        "import pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "gc = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
        f"pathlib.Path({str(gc_pid_timeout)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    spawned_procs: list[subprocess.Popen[str]] = []

    def fake_popen_timeout(cmd: Any, **kwargs: Any) -> subprocess.Popen[str]:
        seen_start_new_session.append(bool(kwargs.get("start_new_session")))
        seen_env_guards.append((kwargs.get("env") or {}).get(tt._PREWARM_SUBPROCESS_ENV_GUARD))
        proc = real_popen([sys.executable, "-c", sleeper_script], **kwargs)
        spawned_procs.append(proc)
        _wait_for_pid_file(gc_pid_timeout)
        return proc

    monkeypatch.setattr(tt.subprocess, "Popen", fake_popen_timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        tt._run_steady_state_prewarm_subprocess(
            (0,), 0.1, sys_root=tmp_path / "no_sys", timeout_s=0.15
        )
    assert seen_start_new_session == [True]
    assert seen_env_guards == ["1"]
    assert spawned_procs[-1].poll() is not None
    assert _pid_is_gone(int(gc_pid_timeout.read_text(encoding="utf-8").strip()))

    # 2. Interruption path (KeyboardInterrupt during communicate): entire process group including
    #    grandchild must be terminated and KeyboardInterrupt re-raised cleanly.
    gc_pid_interrupt = tmp_path / "gc_interrupt.pid"
    sleeper_interrupt = (
        "import pathlib, signal, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
        f"pathlib.Path({str(gc_pid_interrupt)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    interrupt_procs: list[subprocess.Popen[str]] = []

    def fake_popen_interrupt(cmd: Any, **kwargs: Any) -> subprocess.Popen[str]:
        seen_start_new_session.append(bool(kwargs.get("start_new_session")))
        proc = real_popen([sys.executable, "-c", sleeper_interrupt], **kwargs)
        interrupt_procs.append(proc)
        _wait_for_pid_file(gc_pid_interrupt)

        def raise_kb(*_a: Any, **_kw: Any) -> tuple[str, str]:
            raise KeyboardInterrupt("simulated ctrl-c")

        proc.communicate = raise_kb  # type: ignore[method-assign]
        return proc

    monkeypatch.setattr(tt.subprocess, "Popen", fake_popen_interrupt)
    with pytest.raises(KeyboardInterrupt, match="simulated ctrl-c"):
        tt._run_steady_state_prewarm_subprocess(
            (0,), 0.1, sys_root=tmp_path / "no_sys", timeout_s=5.0
        )
    assert seen_start_new_session == [True, True]
    assert interrupt_procs[-1].poll() is not None
    assert _pid_is_gone(int(gc_pid_interrupt.read_text(encoding="utf-8").strip()))


def test_steady_state_prewarm_cli_python_c_and_stdin_heredoc(tmp_path: Path) -> None:
    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    sys_mock = tmp_path / "sys_cli"
    _build_mock_sysfs(sys_mock, cpu_freqs_khz={allowed_cpu: 4_000_000}, tctl_mc=62_500)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(ROOT)

    # 1. Direct CLI invocation: `python -m apin_eval.thermal_telemetry --cpus ... --seconds 0.2`
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "apin_eval.thermal_telemetry",
            "--cpus",
            str(allowed_cpu),
            "--seconds",
            "0.2",
            "--sys-root",
            str(sys_mock),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr or cli_proc.stdout
    cli_doc = json.loads(cli_proc.stdout)
    assert cli_doc["skipped"] is False
    assert cli_doc["cpu_ids"] == [allowed_cpu]
    assert cli_doc["elapsed_s"] >= 0.15
    assert cli_doc["pkg_temp_c_start"] == pytest.approx(62.5)
    assert cli_doc["freq_mhz_start"] == pytest.approx(4000.0)

    # 2. `python -c` invocation (__main__ has no __file__) delegates cleanly via subprocess.
    code = (
        "import json; "
        "from apin_eval.thermal_telemetry import run_steady_state_prewarm; "
        f"res = run_steady_state_prewarm([{allowed_cpu}], seconds=0.2, sys_root={str(sys_mock)!r}); "
        "print(json.dumps(res))"
    )
    dash_c_proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),  # intentionally outside repo root to verify PYTHONPATH propagation
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dash_c_proc.returncode == 0, dash_c_proc.stderr or dash_c_proc.stdout
    dash_c_doc = json.loads(dash_c_proc.stdout)
    assert dash_c_doc["skipped"] is False
    assert dash_c_doc["cpu_ids"] == [allowed_cpu]
    assert dash_c_doc["elapsed_s"] >= 0.15
    assert dash_c_doc["pkg_temp_c_start"] == pytest.approx(62.5)

    # 3. Heredoc / stdin invocation (`python -`, where __main__.__file__ == '<stdin>').
    stdin_script = (
        "import json, sys\n"
        "assert getattr(sys.modules['__main__'], '__file__', None) == '<stdin>'\n"
        "from apin_eval.thermal_telemetry import run_steady_state_prewarm\n"
        f"res = run_steady_state_prewarm([{allowed_cpu}], seconds=0.2, sys_root={str(sys_mock)!r})\n"
        "print(json.dumps(res))\n"
    )
    stdin_proc = subprocess.run(
        [sys.executable, "-"],
        input=stdin_script,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert stdin_proc.returncode == 0, stdin_proc.stderr or stdin_proc.stdout
    stdin_doc = json.loads(stdin_proc.stdout)
    assert stdin_doc["skipped"] is False
    assert stdin_doc["cpu_ids"] == [allowed_cpu]
    assert stdin_doc["elapsed_s"] >= 0.15
    assert stdin_doc["freq_mhz_start"] == pytest.approx(4000.0)


# ---------------------------------------------------------------------------
# 3. Fail-closed compute_thermal_audit & worker/collect integration
# ---------------------------------------------------------------------------


def _make_row(method: str, freq_mhz: float | None, temp_c: float | None, throttle: int | None = None) -> dict[str, Any]:
    return {
        "method": method,
        "status": "ok",
        "thermal": {
            "freq_mhz_mean": freq_mhz,
            "pkg_temp_c_start": temp_c,
            "pkg_temp_c_mean": temp_c,
            "pkg_temp_c_max": (temp_c + 2.0) if temp_c is not None else None,
            "ppt_w_mean": 28.0 if freq_mhz is not None else None,
            "thermal_throttle_delta": throttle,
            "n_samples": 3 if (freq_mhz is not None or temp_c is not None) else 0,
        },
    }


def test_compute_thermal_audit_pass_no_sensors_and_fail_closed() -> None:
    # 1. No sensors -> trivial pass with skipped_no_sensors=True
    no_sensor_rows = [_make_row("m0", None, None), _make_row("m1", None, None)]
    audit_empty = tt.compute_thermal_audit(no_sensor_rows)
    assert audit_empty["passed"] is True
    assert audit_empty["skipped_no_sensors"] is True
    assert audit_empty["max_freq_spread_pct"] is None
    assert audit_empty["max_temp_spread_c"] is None
    assert audit_empty["worst_pairwise_freq_ratio"] is None
    assert audit_empty["freq_p_value"] is None

    # 2. Balanced pass case (<= 2.0% freq spread, <= 3.0 C temp spread)
    good_rows = [
        *(_make_row("cascade", 4000.0 + i * 5.0, 68.0 + i * 0.2) for i in range(6)),
        *(_make_row("nutpie", 4020.0 + i * 5.0, 69.0 + i * 0.2) for i in range(6)),
        *(_make_row("cmdstan", 3985.0 + i * 5.0, 67.5 + i * 0.2) for i in range(6)),
    ]
    audit_ok = tt.compute_thermal_audit(good_rows, max_freq_spread_pct=2.0, max_temp_spread_c=3.0)
    assert audit_ok["passed"] is True
    assert audit_ok["skipped_no_sensors"] is False
    assert audit_ok["reason"] == "ok"
    assert audit_ok["max_freq_spread_pct"] <= 2.0
    assert audit_ok["max_temp_spread_c"] <= 3.0
    assert 1.0 <= audit_ok["worst_pairwise_freq_ratio"] <= 1.02
    assert audit_ok["freq_p_value"] is not None and 0.0 <= audit_ok["freq_p_value"] <= 1.0
    assert audit_ok["throttle_events"] == 0
    assert set(audit_ok["per_method"]) == {"cascade", "nutpie", "cmdstan"}

    # 3. Fail-closed rejection on > 2.0% clock bias
    clock_bias_rows = [
        *(_make_row("cascade", 4150.0 + i, 68.0) for i in range(6)),
        *(_make_row("nutpie", 3950.0 + i, 68.2) for i in range(6)),  # ~5.06% spread > 2.0%
    ]
    audit_freq_fail = tt.compute_thermal_audit(clock_bias_rows, max_freq_spread_pct=2.0, max_temp_spread_c=3.0)
    assert audit_freq_fail["passed"] is False
    assert audit_freq_fail["skipped_no_sensors"] is False
    assert audit_freq_fail["max_freq_spread_pct"] > 2.0
    assert audit_freq_fail["worst_pairwise_freq_ratio"] > 1.02
    assert audit_freq_fail["freq_p_value"] is not None and audit_freq_fail["freq_p_value"] < 0.05
    assert "freq spread" in audit_freq_fail["reason"]

    # 4. Fail-closed rejection on > 3.0 C temperature bias
    temp_bias_rows = [
        *(_make_row("cascade", 4000.0, 62.0 + i * 0.1) for i in range(5)),
        *(_make_row("nutpie", 4010.0, 66.5 + i * 0.1, throttle=0) for i in range(5)),  # 4.5 C > 3.0 C
    ]
    audit_temp_fail = tt.compute_thermal_audit(temp_bias_rows, max_freq_spread_pct=2.0, max_temp_spread_c=3.0)
    assert audit_temp_fail["passed"] is False
    assert audit_temp_fail["max_temp_spread_c"] > 3.0
    assert audit_temp_fail["throttle_events"] == 0
    assert "temp spread" in audit_temp_fail["reason"]


def test_compute_thermal_audit_fail_closed_edge_cases() -> None:
    # Case 1: One method has sensors and another has none -> FAIL CLOSED
    asym_none = [
        *(_make_row("cascade", 4000.0, 65.0) for _ in range(3)),
        *(_make_row("nutpie", None, None) for _ in range(3)),
    ]
    r1 = tt.compute_thermal_audit(asym_none)
    assert r1["passed"] is False and r1["skipped_no_sensors"] is False
    assert "incomplete" in r1["reason"]

    # Case 2: One method has only freq and another has only temp -> FAIL CLOSED
    disjoint_sensors = [
        *(_make_row("cascade", 4000.0, None) for _ in range(3)),
        *(_make_row("nutpie", None, 65.0) for _ in range(3)),
    ]
    r2 = tt.compute_thermal_audit(disjoint_sensors)
    assert r2["passed"] is False and r2["skipped_no_sensors"] is False
    assert "incomplete frequency" in r2["reason"] and "incomplete temperature" in r2["reason"]

    # Case 3: All-NaN freq or temp on a method -> FAIL CLOSED
    all_nan = [
        *(_make_row("cascade", 4000.0, 65.0) for _ in range(3)),
        *(_make_row("nutpie", float("nan"), 65.0) for _ in range(3)),
    ]
    r3 = tt.compute_thermal_audit(all_nan)
    assert r3["passed"] is False and r3["skipped_no_sensors"] is False
    assert "non-finite" in r3["reason"]

    # Case 4: Partial coverage (only 1/5 ok rows have telemetry) -> FAIL CLOSED
    partial = [
        _make_row("cascade", 4000.0, 65.0),
        *(_make_row("cascade", None, None) for _ in range(4)),
        *(_make_row("nutpie", 4000.0, 65.0) for _ in range(5)),
    ]
    r4 = tt.compute_thermal_audit(partial)
    assert r4["passed"] is False and r4["skipped_no_sensors"] is False
    assert "1/5" in r4["reason"]

    # Case 5: Hardware throttle events > 0 even with 0% freq spread & 0C temp spread -> FAIL CLOSED
    throttled = [
        *(_make_row("cascade", 4000.0, 65.0, throttle=0) for _ in range(3)),
        *(_make_row("nutpie", 4000.0, 65.0, throttle=5) for _ in range(3)),
    ]
    r5 = tt.compute_thermal_audit(throttled)
    assert r5["passed"] is False and r5["skipped_no_sensors"] is False
    assert r5["throttle_events"] == 15
    assert "throttle" in r5["reason"]

    # Provenance markdown header embeds thermal_audit status
    from scripts.run_friends_v06_bakeoff import _format_provenance_header

    hdr = _format_provenance_header({"split": "v08_dev", "thermal_audit": r5}, cascade_label="cascade_v08")
    assert "thermal_audit:" in hdr and "FAIL" in hdr and "throttle_events=`15`" in hdr


def test_run_worker_and_collect_record_thermal_telemetry_and_write_audit(tmp_path: Path) -> None:
    sys_mock = tmp_path / "sys_worker"
    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    _build_mock_sysfs(sys_mock, cpu_freqs_khz={allowed_cpu: 4_050_000}, tctl_mc=65_000, ppt_uw=29_000_000)

    plan = co.make_plan(("exact_bimodal_2d",), ["good", "peer"], n_seeds=2, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def _runner(cell: co.Cell, sdoc: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        data = json.loads((bundle_dir / "data.json").read_text())
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        rng = np.random.default_rng(100 + cell.seed)
        u = _canonical_target(cell.case_id).sample_exact(rng, sdoc["n_draws"])
        z = np.linalg.solve(a, (u - b).T).T
        return {"status": "ok", "draws": z[None], "wall_seconds": 0.02, "evals": 100}

    sr = co.run_worker(
        shard,
        tmp_path / "w",
        method_runner=_runner,
        probe=lambda: 0.05,
        pairs=[(allowed_cpu, None)],
        thermal_sys_root=sys_mock,
    )
    assert len(sr["rows"]) == 4
    for row in sr["rows"]:
        assert "order_pos" in row and row["order_pos"] == row["order"]
        assert isinstance(row["utc_start"], str) and row["utc_start"].endswith("Z")
        assert isinstance(row["utc_end"], str) and row["utc_end"].endswith("Z")
        assert row["thermal"]["freq_mhz_mean"] == pytest.approx(4050.0)
        assert row["thermal"]["pkg_temp_c_start"] == pytest.approx(65.0)

    audit_file = tmp_path / "out" / "thermal_audit.json"
    doc = co.collect(plan, [sr], thermal_audit_path=audit_file)
    assert "thermal_audit" in doc
    assert doc["thermal_audit"]["passed"] is True
    assert doc["thermal_audit"]["skipped_no_sensors"] is False
    assert audit_file.is_file()
    written = json.loads(audit_file.read_text(encoding="utf-8"))
    assert written == doc["thermal_audit"]


def test_run_worker_stapm_idle_gap_triggers_mini_burn_only_when_prewarm_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    plan = co.make_plan(("exact_bimodal_2d",), ["m0", "m1", "m2"], n_seeds=1, n_draws=100, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    prewarm_calls: list[tuple[list[int], float]] = []

    def fake_prewarm(cpu_ids, seconds=60.0, *, sys_root="/sys"):
        prewarm_calls.append((list(cpu_ids), float(seconds)))
        return {
            "skipped": False,
            "seconds": float(seconds),
            "elapsed_s": 0.0,
            "cpu_ids": list(cpu_ids),
            "pkg_temp_c_start": 65.0,
            "pkg_temp_c_end": 70.0,
            "freq_mhz_start": 4000.0,
            "freq_mhz_end": 3950.0,
            "host_clock_policy": {},
        }

    monkeypatch.setattr(tt, "run_steady_state_prewarm", fake_prewarm)

    # Simulate monotonic clock:
    # cell 0 ends at t=100.0; before cell 1 t=103.0 (3s gap <= 8s -> NO mini-burn);
    # cell 1 ends at t=104.0; before cell 2 t=115.0 (11s gap > 8s -> 10s mini-burn!);
    # cell 2 ends at t=116.0.
    clock_ticks = iter([100.0, 103.0, 104.0, 115.0, 116.0])
    monkeypatch.setattr(co.time, "monotonic", lambda: next(clock_ticks))

    def fast_runner(cell: co.Cell, sdoc: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        return {"status": "unavailable", "error": "mock"}

    co.run_worker(
        shard,
        tmp_path / "w_on",
        method_runner=fast_runner,
        probe=lambda: 0.05,
        pairs=[(allowed_cpu, None)],
        prewarm_seconds=60.0,
        thermal_sys_root=tmp_path / "no_sys",
    )
    assert prewarm_calls == [([allowed_cpu], 60.0), ([allowed_cpu], 10.0)]

    # When prewarm_seconds <= 0, even a >8s idle gap must NOT trigger any prewarm/mini-burn.
    prewarm_calls.clear()
    clock_ticks_off = iter([100.0, 120.0, 121.0, 150.0, 151.0])
    monkeypatch.setattr(co.time, "monotonic", lambda: next(clock_ticks_off))
    co.run_worker(
        shard,
        tmp_path / "w_off",
        method_runner=fast_runner,
        probe=lambda: 0.05,
        pairs=[(allowed_cpu, None)],
        prewarm_seconds=0.0,
        thermal_sys_root=tmp_path / "no_sys",
    )
    assert prewarm_calls == []


# ---------------------------------------------------------------------------
# 4. calibration_probe warmup stability & JAX_COMPILATION_CACHE_DIR propagation
# ---------------------------------------------------------------------------


def test_calibration_probe_pins_and_warms_up_stably(monkeypatch: pytest.MonkeyPatch) -> None:
    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    seen_pins: list[set[int]] = []
    real_pin = co.pinned_to

    class RecordingPin(real_pin):
        def __enter__(self):
            seen_pins.append(set(self.cpus))
            return super().__enter__()

    monkeypatch.setattr(co, "pinned_to", RecordingPin)
    t0 = time.perf_counter()
    val = co.calibration_probe(reps=2, inner=10, warmup_seconds=0.25, cpu_id=allowed_cpu)
    elapsed = time.perf_counter() - t0
    assert elapsed >= 0.25
    assert np.isfinite(val) and val > 0.0
    assert seen_pins == [{allowed_cpu}]


def test_calibration_probe_primes_scipy_openblas_under_threadpool_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scipy.linalg
    import scipy.stats
    import threadpoolctl

    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    monkeypatch.setattr(co, "_CALIBRATION_RUNTIME_PRIMED", False)

    active_limits: list[int] = []
    limit_calls: list[int] = []
    prime_events: list[tuple[str, list[int]]] = []

    real_tp_limits = threadpoolctl.threadpool_limits

    class RecordingLimits:
        def __init__(self, limits: int = 1, **kw: Any) -> None:
            self.limits = int(limits)
            self._inner = real_tp_limits(limits=limits, **kw)

        def __enter__(self) -> Any:
            limit_calls.append(self.limits)
            active_limits.append(self.limits)
            return self._inner.__enter__()

        def __exit__(self, *exc: Any) -> Any:
            active_limits.pop()
            return self._inner.__exit__(*exc)

    real_scipy_chol = scipy.linalg.cholesky
    real_norm_cdf = scipy.stats.norm.cdf

    def rec_scipy_chol(*args: Any, **kwargs: Any) -> Any:
        prime_events.append(("scipy.linalg.cholesky", list(active_limits)))
        return real_scipy_chol(*args, **kwargs)

    def rec_norm_cdf(*args: Any, **kwargs: Any) -> Any:
        prime_events.append(("scipy.stats.norm.cdf", list(active_limits)))
        return real_norm_cdf(*args, **kwargs)

    monkeypatch.setattr(threadpoolctl, "threadpool_limits", RecordingLimits)
    monkeypatch.setattr(scipy.linalg, "cholesky", rec_scipy_chol)
    monkeypatch.setattr(scipy.stats.norm, "cdf", rec_norm_cdf)

    v1 = co.calibration_probe(reps=1, inner=2, warmup_seconds=0.0, cpu_id=allowed_cpu)
    assert np.isfinite(v1) and v1 > 0.0
    # First call primes SciPy under threadpool_limits(1), then enters threadpool_limits(1) for probe timing.
    assert prime_events == [
        ("scipy.linalg.cholesky", [1]),
        ("scipy.stats.norm.cdf", [1]),
    ]
    assert limit_calls == [1, 1]
    assert co._CALIBRATION_RUNTIME_PRIMED is True

    # Second call skips one-time SciPy prime while still enforcing threadpool_limits(1) during the probe.
    v2 = co.calibration_probe(reps=1, inner=2, warmup_seconds=0.0, cpu_id=allowed_cpu)
    assert np.isfinite(v2) and v2 > 0.0
    assert len(prime_events) == 2
    assert limit_calls == [1, 1, 1]

    # Fresh interpreter check: scipy stays lazy on import, then calibration_probe loads scipy.linalg & scipy.stats.
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, apin_eval.eval_orchestrator as co; "
                "assert 'scipy.linalg' not in sys.modules and 'scipy.stats' not in sys.modules; "
                "val = co.calibration_probe(reps=1, inner=2, warmup_seconds=0.0); "
                "assert val > 0; "
                "assert 'scipy.linalg' in sys.modules and 'scipy.stats' in sys.modules"
            ),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_run_worker_primes_referees_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0

    plan_pub = co.make_plan(
        ("exact_bimodal_2d", "exact_student_t_4d"),
        ["m0", "m1"],
        n_seeds=1,
        n_draws=80,
        n_null=20,
    )
    shard_pub = {
        **{k: v for k, v in plan_pub.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan_pub, 0)],
    }
    pub_events: list[str] = []
    real_ref_get = co.RefereeCache.get

    def tracking_ref_get(self: co.RefereeCache, case_id: str) -> Any:
        was_cached = case_id in self._refs
        pub_events.append(f"{'ref_hit' if was_cached else 'ref_prime'}:{case_id}")
        return real_ref_get(self, case_id)

    monkeypatch.setattr(co.RefereeCache, "get", tracking_ref_get)

    probe_idx = {"n": 0}

    def pub_probe() -> float:
        probe_idx["n"] += 1
        pub_events.append("probe:before" if probe_idx["n"] == 1 else "probe:after")
        return 0.05

    def pub_runner(cell: co.Cell, _sdoc: Any, _bdir: Path, _cpus: Any) -> dict[str, Any]:
        pub_events.append(f"runner:{cell.case_id}:{cell.method}")
        return {"status": "unavailable", "error": "mock"}

    co.run_worker(
        shard_pub,
        tmp_path / "w_pub",
        method_runner=pub_runner,
        probe=pub_probe,
        pairs=[(allowed_cpu, None)],
        thermal_sys_root=tmp_path / "no_sys",
    )
    before_pos = pub_events.index("probe:before")
    after_pos = pub_events.index("probe:after")
    assert pub_events[:before_pos] == [
        "ref_prime:exact_bimodal_2d",
        "ref_prime:exact_student_t_4d",
    ]
    # No cold referee construction happens between `probe:before` and `probe:after`.
    assert not any(ev.startswith("ref_prime:") for ev in pub_events[before_pos:after_pos])
    assert after_pos == len(pub_events) - 1


def test_isolated_peer_jax_cache_dir_is_strictly_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_envs: list[dict[str, str]] = []

    class FakeProc:
        pid = 99999
        returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    def fake_popen(cmd, *, cwd, env, stdout, stderr, text, start_new_session):
        seen_envs.append(dict(env))
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps({"status": "ok", "wall_seconds": 0.1, "evals": 10}))
        np.save(out_dir / "draws.npy", np.zeros((1, 4, 2)))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    stan = tmp_path / "m.stan"
    data = tmp_path / "d.json"
    so = tmp_path / "m.so"
    for p in (stan, data, so):
        p.write_text("{}")
    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "numpyro", 0)
    cb = co.CellBudget(
        n_draws=4, n_chains=1, threads=1, draws_per_chain=4,
        max_evals=100, max_seconds=10.0, warmup=10, seed=1, cpus=(0,),
    )

    # 1. Explicit opt-in JAX_COMPILATION_CACHE_DIR is propagated and created.
    custom_cache = tmp_path / "custom-jax-cache"
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(custom_cache))
    out1 = co._run_isolated_inproc_peer("numpyro", cell, cb, stan, data, so, 0.0)
    assert out1["status"] == "ok"
    assert Path(seen_envs[-1]["JAX_COMPILATION_CACHE_DIR"]).resolve() == custom_cache.resolve()
    assert custom_cache.is_dir()

    # 2. When unset, JAX_COMPILATION_CACHE_DIR stays unset and does NOT pollute $HOME.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    out2 = co._run_isolated_inproc_peer("numpyro", cell, cb, stan, data, so, 0.0)
    assert out2["status"] == "ok"
    assert "JAX_COMPILATION_CACHE_DIR" not in seen_envs[-1]
    assert not (fake_home / ".cache").exists()


def test_jax_adapters_single_compile_and_no_persistent_parity_cache() -> None:
    compile_calls = {"count": 0}

    class FakeLowered:
        def compile(self):
            compile_calls["count"] += 1
            return lambda x: (0.0, np.zeros_like(x))

    class FakeJitted:
        def lower(self, x):
            return FakeLowered()

    fake_jax = SimpleNamespace(
        __version__="0.4.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        jit=lambda fn: FakeJitted(),
        value_and_grad=lambda fn: fn,
    )

    # Single compile via jax_lp_grad records compile_seconds without re-compiling.
    cand = _jax_lane.jax_lp_grad(lambda x: 0.0, fake_jax)
    assert cand.compile_seconds() is None
    lp, g = cand(np.zeros(3))
    assert lp == 0.0 and g.shape == (3,)
    assert compile_calls["count"] == 1
    assert cand.compile_seconds() is not None and cand.compile_seconds() >= 0.0
    # Second call reuses the compiled function.
    cand(np.ones(3))
    assert compile_calls["count"] == 1

    # Persistent cross-run parity cache is removed so parity is always verified live.
    assert not hasattr(_jax_lane, "load_cached_parity")
    assert not hasattr(numpyro_adapter, "load_cached_parity")
    assert not hasattr(blackjax_smc_adapter, "load_cached_parity")


# ---------------------------------------------------------------------------
# 5. Upfront parallel Stan/BridgeStan precompile script
# ---------------------------------------------------------------------------


def test_precompile_stan_cache_collect_and_cmdstan_cache_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    script_path = ROOT / "scripts" / "precompile_stan_cache.py"
    spec = importlib.util.spec_from_file_location("_precompile_stan_cache", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    pack = tmp_path / "pack"
    pack.mkdir()
    m1 = pack / "a.stan"
    m2 = pack / "b.stan"
    m3 = pack / "dup_a.stan"
    m1.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    m2.write_text("parameters { real y; } model { y ~ std_normal(); }\n", encoding="utf-8")
    m3.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")

    programs = mod.collect_stan_programs(pack_dir=pack, temp_dir=tmp_path / "t")
    # Deduplicated by content sha256: a.stan and dup_a.stan collapse into 1 program.
    assert len(programs) == 2

    # Fake stock CmdStan tree + fake make runner to verify parallel cache format compatibility.
    stock = tmp_path / "cmdstan-fake"
    (stock / "make").mkdir(parents=True)
    (stock / "makefile").write_text("all:\n", encoding="utf-8")
    cache_dir = tmp_path / "stan-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    make_calls: list[list[str]] = []

    def fake_run_pg(cmd, *, env=None, timeout=None):
        make_calls.append(list(cmd))
        # When building a model exe (not `build`), touch the target executable.
        if "build" not in cmd:
            target = Path(cmd[3])
            target.write_bytes(b"#!/bin/sh\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    from apin_eval.baselines import cmdstan as cs_mod

    monkeypatch.setattr(cs_mod, "run_process_group", fake_run_pg)

    res1 = mod.precompile_cmdstan_targets(
        programs, cache_dir=cache_dir, stock=stock, stan_threads=True, jobs=2
    )
    assert len(res1) == 2
    assert all(r["status"] == "built" for r in res1)
    # Toolchain prewarm `make ... -j2 build STAN_THREADS=true` ran first.
    assert any("build" in c and "-j2" in c and "STAN_THREADS=true" in c for c in make_calls)

    # Second call hits cache 100% with zero new make calls.
    n_calls_before = len(make_calls)
    res2 = mod.precompile_cmdstan_targets(
        programs, cache_dir=cache_dir, stock=stock, stan_threads=True, jobs=2
    )
    assert len(res2) == 2
    assert all(r["status"] == "cached" for r in res2)
    assert len(make_calls) == n_calls_before

    # Verify cache entry path matches eval_orchestrator._build_stan_once format.
    from apin_eval.stan_toolchain import build_id

    sha20 = hashlib.sha256(m1.read_bytes()).hexdigest()[:20]
    expected_meta = cache_dir / f"cmdstan_threads_{sha20}_{build_id(stock)}.meta.json"
    assert expected_meta.is_file()
    meta_doc = json.loads(expected_meta.read_text(encoding="utf-8"))
    assert Path(meta_doc["path"]).is_file()
    assert isinstance(meta_doc["compile_s"], float) and meta_doc["compile_s"] >= 0.0


@pytest.mark.parametrize("split_name", ["v08_dev", "v08_applied", "v08_bnn", "v08_public"])
def test_precompile_stan_cache_dry_run_on_salted_splits(
    split_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    script_path = ROOT / "scripts" / "precompile_stan_cache.py"
    spec = importlib.util.spec_from_file_location("_precompile_stan_cache_dry", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    assert len(mod._PRECOMPILE_SALT) >= 16
    cache_dir = tmp_path / "stan-cache"
    summary_json = tmp_path / f"summary_{split_name}.json"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    rc = mod.main([
        "--splits", split_name,
        "--cache-dir", str(cache_dir),
        "--cmdstan-mode", "none",
        "--skip-bridgestan",
        "--dry-run",
        "--summary-json", str(summary_json),
    ])
    assert rc == 0
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["n_programs"] >= 2
    assert summary["n_errors"] == 0
