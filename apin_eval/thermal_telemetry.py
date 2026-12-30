"""Zero-sudo Linux sysfs thermal & frequency telemetry, pre-warm, Williams balancing, and fail-closed audit.

Provides four self-contained primitives for thermal-fairness hygiene during CPU benchmark sweeps:

1. Dynamic Linux sysfs sensor discovery & 1 Hz background `ThermalMonitor` context manager
   (active physical-core `scaling_cur_freq`, `k10temp`/`zenpower`/`coretemp` `Tctl`,
   `amdgpu` `PPT` power, `acpitz` chassis temp, optional Intel `package_throttle_count`,
   and host clock policy). Degrades gracefully with null fields on VMs/containers/macOS.
2. `run_steady_state_prewarm(cpu_ids, seconds=60.0)`: multi-process pinned FP64 burn across
   the active physical cores to bring cooling and boost clocks to steady state before timing.
3. `balanced_peer_order(peers, model_idx, seed)`: Williams-style balanced cyclic contender
   ordering (cyclic shift `(model_idx + seed) % len(peers)`, reversed traversal on odd seeds)
   that cancels both linear position drift and immediate predecessor thermal carryover.
4. `compute_thermal_audit(rows, max_freq_spread_pct=2.0, max_temp_spread_c=3.0)`: fail-closed
   cross-contender clock & temperature equity audit with Kruskal-Wallis p-value.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")

_TEMP_HWMON_PRIORITY: tuple[str, ...] = ("k10temp", "zenpower", "coretemp")
_NON_APPLICABLE_STATUSES: frozenset[str] = frozenset(("unavailable", "unsupported"))


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _read_float(path: Path | None) -> float | None:
    if path is None:
        return None
    raw = _read_text(path)
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _read_int(path: Path | None) -> int | None:
    if path is None:
        return None
    raw = _read_text(path)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _normalize_cpu_ids(cpu_ids: Sequence[int] | None) -> tuple[int, ...]:
    if cpu_ids is not None:
        raw_list = list(cpu_ids)
        cleaned_list: list[int] = []
        for c in raw_list:
            if isinstance(c, bool):
                raise ValueError(f"invalid CPU id {c!r}")
            ci = int(c)
            if ci < 0:
                raise ValueError(f"invalid negative CPU id {ci!r}")
            cleaned_list.append(ci)
        cleaned = sorted(set(cleaned_list))
        return tuple(cleaned) if cleaned else (0,)
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = sorted(os.sched_getaffinity(0))
            if aff:
                return tuple(aff)
        except OSError:
            pass
    return (0,)


@dataclass(frozen=True)
class SensorPaths:
    """Resolved Linux sysfs sensor paths for one monitoring target."""

    cpu_ids: tuple[int, ...]
    freq_paths: tuple[Path, ...]
    pkg_temp_path: Path | None
    pkg_temp_driver: str | None
    ppt_power_path: Path | None
    acpitz_temp_path: Path | None
    throttle_count_path: Path | None

    @property
    def has_any_sensor(self) -> bool:
        return bool(
            self.freq_paths
            or self.pkg_temp_path is not None
            or self.ppt_power_path is not None
            or self.acpitz_temp_path is not None
            or self.throttle_count_path is not None
        )


def discover_sensors(
    cpu_ids: Sequence[int] | None = None,
    *,
    sys_root: Path | str = "/sys",
) -> SensorPaths:
    """Dynamically locate Linux sysfs frequency, temperature, power, and throttle sensors."""
    root = Path(sys_root)
    cpus = _normalize_cpu_ids(cpu_ids)
    sys_cpu = root / "devices" / "system" / "cpu"

    freq_paths: list[Path] = []
    for c in cpus:
        p = sys_cpu / f"cpu{c}" / "cpufreq" / "scaling_cur_freq"
        if p.is_file():
            freq_paths.append(p)

    # Scan hwmon for CPU die temperature (`k10temp` > `zenpower` > `coretemp`) and APU PPT (`amdgpu`).
    hwmon_root = root / "class" / "hwmon"
    temp_candidates: dict[str, Path] = {}
    ppt_power_path: Path | None = None
    if hwmon_root.is_dir():
        try:
            hwmon_dirs = sorted(hwmon_root.glob("hwmon*"))
        except OSError:
            hwmon_dirs = []
        for hw in hwmon_dirs:
            name = _read_text(hw / "name")
            if not name:
                continue
            if name in _TEMP_HWMON_PRIORITY and name not in temp_candidates:
                t_in = hw / "temp1_input"
                if t_in.is_file():
                    temp_candidates[name] = t_in
            if name == "amdgpu" and ppt_power_path is None:
                for p_name in ("power1_input", "power1_average"):
                    p_in = hw / p_name
                    if p_in.is_file():
                        ppt_power_path = p_in
                        break

    pkg_temp_path: Path | None = None
    pkg_temp_driver: str | None = None
    for driver in _TEMP_HWMON_PRIORITY:
        if driver in temp_candidates:
            pkg_temp_driver = driver
            pkg_temp_path = temp_candidates[driver]
            break

    # Scan thermal zones for chassis/heatsink `acpitz`.
    acpitz_temp_path: Path | None = None
    thermal_root = root / "class" / "thermal"
    if thermal_root.is_dir():
        try:
            zones = sorted(thermal_root.glob("thermal_zone*"))
        except OSError:
            zones = []
        for tz in zones:
            tz_type = _read_text(tz / "type")
            if tz_type == "acpitz":
                t_file = tz / "temp"
                if t_file.is_file():
                    acpitz_temp_path = t_file
                    break

    # Optional Intel package throttle counter (gracefully None on AMD / VMs).
    throttle_count_path: Path | None = None
    for c in (*cpus, 0):
        tc = sys_cpu / f"cpu{c}" / "thermal_throttle" / "package_throttle_count"
        if tc.is_file():
            throttle_count_path = tc
            break

    return SensorPaths(
        cpu_ids=cpus,
        freq_paths=tuple(freq_paths),
        pkg_temp_path=pkg_temp_path,
        pkg_temp_driver=pkg_temp_driver,
        ppt_power_path=ppt_power_path,
        acpitz_temp_path=acpitz_temp_path,
        throttle_count_path=throttle_count_path,
    )


def read_host_clock_policy(
    cpu_ids: Sequence[int] | None = None,
    *,
    sys_root: Path | str = "/sys",
) -> dict[str, Any]:
    """Snapshot host cpufreq policy (`scaling_driver`, `scaling_governor`, EPP, `boost`)."""
    root = Path(sys_root)
    cpus = _normalize_cpu_ids(cpu_ids)
    sys_cpu = root / "devices" / "system" / "cpu"

    driver: str | None = None
    governor: str | None = None
    epp: str | None = None
    for c in (*cpus, 0):
        cpufreq_dir = sys_cpu / f"cpu{c}" / "cpufreq"
        if cpufreq_dir.is_dir():
            if driver is None:
                driver = _read_text(cpufreq_dir / "scaling_driver")
            if governor is None:
                governor = _read_text(cpufreq_dir / "scaling_governor")
            if epp is None:
                epp = _read_text(cpufreq_dir / "energy_performance_preference")
            if driver is not None or governor is not None or epp is not None:
                break

    boost_raw = _read_text(sys_cpu / "cpufreq" / "boost")
    boost: int | str | None
    if boost_raw is None:
        boost = None
    elif boost_raw.isdigit():
        boost = int(boost_raw)
    else:
        boost = boost_raw

    return {
        "scaling_driver": driver,
        "scaling_governor": governor,
        "energy_performance_preference": epp,
        "boost": boost,
    }


def read_thermal_snapshot(sensors: SensorPaths) -> dict[str, Any]:
    """Take one instantaneous reading of all discovered sensors."""
    freqs_mhz: list[float] = []
    for fp in sensors.freq_paths:
        khz = _read_float(fp)
        if khz is not None and khz > 0.0:
            freqs_mhz.append(khz / 1000.0)
    freq_mhz = float(sum(freqs_mhz) / len(freqs_mhz)) if freqs_mhz else None

    raw_pkg = _read_float(sensors.pkg_temp_path)
    pkg_temp_c = (raw_pkg / 1000.0) if raw_pkg is not None else None

    raw_ppt = _read_float(sensors.ppt_power_path)
    ppt_w = (raw_ppt / 1_000_000.0) if raw_ppt is not None else None

    raw_acpitz = _read_float(sensors.acpitz_temp_path)
    acpitz_c = (raw_acpitz / 1000.0) if raw_acpitz is not None else None

    throttle_count = _read_int(sensors.throttle_count_path)

    has_any = any(v is not None for v in (freq_mhz, pkg_temp_c, ppt_w, acpitz_c, throttle_count))
    return {
        "freq_mhz": freq_mhz,
        "pkg_temp_c": pkg_temp_c,
        "ppt_w": ppt_w,
        "acpitz_c": acpitz_c,
        "throttle_count": throttle_count,
        "has_any": has_any,
    }


class ThermalMonitor:
    """Background 1 Hz thermal & clock-frequency sampler context manager.

    Samples on the active `cpu_ids` at entry, every `interval_s` seconds in a daemon thread,
    and at exit. Gracefully yields `None` fields and `n_samples=0` when sysfs sensors are absent.
    """

    def __init__(
        self,
        cpu_ids: Sequence[int] | None = None,
        *,
        interval_s: float = 1.0,
        sys_root: Path | str = "/sys",
    ) -> None:
        self.cpu_ids = _normalize_cpu_ids(cpu_ids)
        self.interval_s = max(0.05, float(interval_s))
        self.sys_root = Path(sys_root)
        self._sensors: SensorPaths | None = None
        self._policy: dict[str, Any] = {}
        self._samples: list[dict[str, Any]] = []
        self._start_sample: dict[str, Any] | None = None
        self._end_sample: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.result: dict[str, Any] | None = None

    def _poll_loop(self) -> None:
        assert self._sensors is not None
        while not self._stop.wait(self.interval_s):
            snap = read_thermal_snapshot(self._sensors)
            if snap["has_any"]:
                with self._lock:
                    self._samples.append(snap)

    def __enter__(self) -> "ThermalMonitor":
        self._sensors = discover_sensors(self.cpu_ids, sys_root=self.sys_root)
        self._policy = read_host_clock_policy(self._sensors.cpu_ids, sys_root=self.sys_root)
        self._samples = []
        self._stop.clear()
        self.result = None
        start_snap = read_thermal_snapshot(self._sensors)
        self._start_sample = start_snap
        if start_snap["has_any"]:
            self._samples.append(start_snap)
        if self._sensors.has_any_sensor:
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="apin-thermal-monitor",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._sensors is not None:
            end_snap = read_thermal_snapshot(self._sensors)
            self._end_sample = end_snap
            if end_snap["has_any"]:
                with self._lock:
                    self._samples.append(end_snap)
        self.result = self._build_summary()

    def _build_summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)

        freqs = [float(s["freq_mhz"]) for s in samples if s["freq_mhz"] is not None]
        temps = [float(s["pkg_temp_c"]) for s in samples if s["pkg_temp_c"] is not None]
        ppts = [float(s["ppt_w"]) for s in samples if s["ppt_w"] is not None]

        start_s = self._start_sample or {}
        end_s = self._end_sample or (samples[-1] if samples else {})

        tc_start = start_s.get("throttle_count")
        tc_end = end_s.get("throttle_count")
        throttle_delta = (
            int(tc_end) - int(tc_start)
            if tc_start is not None and tc_end is not None
            else None
        )

        return {
            "freq_mhz_mean": round(float(sum(freqs) / len(freqs)), 3) if freqs else None,
            "freq_mhz_min": round(float(min(freqs)), 3) if freqs else None,
            "freq_mhz_start": round(float(start_s["freq_mhz"]), 3) if start_s.get("freq_mhz") is not None else None,
            "freq_mhz_end": round(float(end_s["freq_mhz"]), 3) if end_s.get("freq_mhz") is not None else None,
            "pkg_temp_c_start": round(float(start_s["pkg_temp_c"]), 3) if start_s.get("pkg_temp_c") is not None else None,
            "pkg_temp_c_mean": round(float(sum(temps) / len(temps)), 3) if temps else None,
            "pkg_temp_c_max": round(float(max(temps)), 3) if temps else None,
            "ppt_w_mean": round(float(sum(ppts) / len(ppts)), 3) if ppts else None,
            "acpitz_c_start": round(float(start_s["acpitz_c"]), 3) if start_s.get("acpitz_c") is not None else None,
            "thermal_throttle_delta": throttle_delta,
            "n_samples": len(samples),
            "host_clock_policy": dict(self._policy),
        }

    def summary(self) -> dict[str, Any]:
        """Return the compact telemetry dictionary (safe before or after `__exit__`)."""
        return dict(self.result) if self.result is not None else self._build_summary()


def _fp64_burn_worker(cpu_id: int, duration_s: float) -> None:
    """Single-core pinned FP64 burn loop used by `run_steady_state_prewarm`."""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = "1"
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(cpu_id)})
        except OSError:
            pass
    from contextlib import nullcontext

    try:
        from threadpoolctl import threadpool_limits

        ctx = threadpool_limits(limits=1)
    except Exception:
        ctx = nullcontext()

    with ctx:
        rng = np.random.default_rng(10_007 + int(cpu_id))
        a = rng.standard_normal((192, 192))
        b = rng.standard_normal((192, 192))
        x = rng.standard_normal(65_536)
        deadline = time.monotonic() + max(0.0, float(duration_s))
        acc = 0.0
        while time.monotonic() < deadline:
            c = a @ b
            acc += float(c[0, 0]) + float(np.sum(np.log1p(np.exp(-np.abs(x)))))
            a = c * (1.0 / (1.0 + abs(acc) * 1e-12))


_PREWARM_SUBPROCESS_ENV_GUARD = "_APIN_PREWARM_SUBPROCESS"


def _main_file_is_spawnable() -> bool:
    """Return True when ``__main__.__file__`` points to a real file usable by ``spawn``."""
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None) if main_mod is not None else None
    if not isinstance(main_file, str) or not main_file:
        return False
    if main_file.startswith("<") and main_file.endswith(">"):
        return False
    return Path(main_file).is_file()


def _parse_cpu_ids_arg(raw: str | None) -> list[int] | None:
    """Parse a comma-separated CPU list/range string (e.g. ``'0,2,4,6'`` or ``'0-3'``).

    Returns ``None`` only when ``raw is None`` (flag omitted). Explicitly empty, comma-only,
    negative, or malformed values raise ``ValueError`` instead of silently falling back to all CPUs.
    """
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError("invalid --cpus value: empty CPU list")
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"invalid --cpus value {raw!r}: empty entry")
        if "-" in tok:
            if tok.startswith("-"):
                raise ValueError(f"invalid CPU id {tok!r}")
            bounds = tok.split("-")
            if len(bounds) != 2:
                raise ValueError(f"invalid CPU range {tok!r}")
            lo_s, hi_s = bounds[0].strip(), bounds[1].strip()
            if not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"invalid CPU range {tok!r}")
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"invalid CPU range {tok!r}")
            out.extend(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"invalid CPU id {tok!r}")
            out.append(int(tok))
    return sorted(set(out))


def _validate_prewarm_seconds(seconds: float) -> float:
    """Validate that prewarm duration is finite and non-negative."""
    if isinstance(seconds, bool):
        raise ValueError(f"seconds must be a finite non-negative number, got {seconds!r}")
    try:
        secs = float(seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seconds must be a finite non-negative number, got {seconds!r}") from exc
    if not math.isfinite(secs) or secs < 0.0:
        raise ValueError(f"seconds must be a finite non-negative number, got {seconds!r}")
    return secs


def _run_steady_state_prewarm_subprocess(
    cpus: tuple[int, ...],
    seconds: float,
    *,
    sys_root: Path | str = "/sys",
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Delegate prewarm to ``python -m apin_eval.thermal_telemetry`` when ``__main__`` cannot spawn."""
    if os.environ.get(_PREWARM_SUBPROCESS_ENV_GUARD) == "1":
        raise RuntimeError(
            "refusing recursive steady-state prewarm subprocess delegation; __main__ is not spawnable"
        )
    effective_timeout = max(30.0, float(seconds) + 30.0) if timeout_s is None else float(timeout_s)
    if not math.isfinite(effective_timeout) or effective_timeout <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")

    repo_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if repo_root not in parts:
        env["PYTHONPATH"] = os.pathsep.join([repo_root, *parts])
    env[_PREWARM_SUBPROCESS_ENV_GUARD] = "1"

    cmd = [
        sys.executable,
        "-m",
        "apin_eval.thermal_telemetry",
        "--cpus",
        ",".join(str(c) for c in cpus),
        "--seconds",
        repr(float(seconds)),
        "--sys-root",
        str(sys_root),
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    def _terminate_process_group() -> None:
        if hasattr(os, "killpg"):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                if proc.poll() is None:
                    proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                if proc.poll() is None:
                    proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        else:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    prev_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(signum: int, frame: Any) -> None:
            _terminate_process_group()
            raise SystemExit(128 + signum)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True

    try:
        stdout, stderr = proc.communicate(timeout=effective_timeout)
    except subprocess.TimeoutExpired as exc:
        _terminate_process_group()
        raise RuntimeError(
            f"steady-state prewarm subprocess timed out after {effective_timeout:.1f}s"
        ) from exc
    except BaseException:
        _terminate_process_group()
        raise
    finally:
        if proc.poll() is None:
            _terminate_process_group()
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)

    if proc.returncode != 0:
        detail = ((stderr or "") + "\n" + (stdout or "")).strip()[-400:]
        raise RuntimeError(
            f"steady-state prewarm subprocess failed (exit={proc.returncode}): {detail}"
        )

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        detail = ((stderr or "") + "\n" + (stdout or "")).strip()[-400:]
        raise RuntimeError(
            f"steady-state prewarm subprocess returned invalid JSON: {exc}: {detail}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"steady-state prewarm subprocess returned non-object JSON: {type(payload).__name__}"
        )
    return payload


def run_steady_state_prewarm(
    cpu_ids: Sequence[int] | None,
    seconds: float = 60.0,
    *,
    sys_root: Path | str = "/sys",
) -> dict[str, Any]:
    """Run a multi-process pinned FP64 burn across `cpu_ids` to reach thermal steady state.

    Early-exits immediately without spawning processes when `seconds == 0`.
    Rejects negative or non-finite `seconds` and empty/negative explicit `cpu_ids`.
    When invoked from a non-file ``__main__`` (such as ``python -c`` or a ``<stdin>``
    heredoc where ``multiprocessing`` ``spawn`` cannot re-execute ``__main__``),
    transparently delegates to ``python -m apin_eval.thermal_telemetry`` and parses its
    JSON output.
    Returns start/end `pkg_temp_c` (`Tctl`) and `freq_mhz` readings alongside elapsed time.
    """
    if cpu_ids is not None and len(cpu_ids) == 0:
        raise ValueError("cpu_ids must not be empty when explicitly provided")
    cpus = _normalize_cpu_ids(cpu_ids)
    secs = _validate_prewarm_seconds(seconds)

    if secs == 0.0:
        sensors = discover_sensors(cpus, sys_root=sys_root)
        policy = read_host_clock_policy(cpus, sys_root=sys_root)
        start_snap = read_thermal_snapshot(sensors)
        return {
            "skipped": True,
            "seconds": 0.0,
            "elapsed_s": 0.0,
            "cpu_ids": list(cpus),
            "pkg_temp_c_start": round(float(start_snap["pkg_temp_c"]), 3) if start_snap["pkg_temp_c"] is not None else None,
            "pkg_temp_c_end": round(float(start_snap["pkg_temp_c"]), 3) if start_snap["pkg_temp_c"] is not None else None,
            "freq_mhz_start": round(float(start_snap["freq_mhz"]), 3) if start_snap["freq_mhz"] is not None else None,
            "freq_mhz_end": round(float(start_snap["freq_mhz"]), 3) if start_snap["freq_mhz"] is not None else None,
            "host_clock_policy": policy,
        }

    if not _main_file_is_spawnable():
        if os.environ.get(_PREWARM_SUBPROCESS_ENV_GUARD) == "1":
            raise RuntimeError(
                "steady-state prewarm cannot spawn workers: already inside delegated subprocess "
                "with non-spawnable __main__"
            )
        return _run_steady_state_prewarm_subprocess(cpus, secs, sys_root=sys_root)

    sensors = discover_sensors(cpus, sys_root=sys_root)
    policy = read_host_clock_policy(cpus, sys_root=sys_root)
    start_snap = read_thermal_snapshot(sensors)

    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    procs = [(c, ctx.Process(target=_fp64_burn_worker, args=(c, secs))) for c in cpus]

    def _terminate_children() -> None:
        for _, p in procs:
            if p.is_alive():
                p.terminate()
        for _, p in procs:
            p.join(timeout=2.0)
            if p.is_alive() and hasattr(p, "kill"):
                p.kill()
                p.join(timeout=1.0)

    prev_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(signum: int, frame: Any) -> None:
            _terminate_children()
            raise SystemExit(128 + signum)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True

    try:
        for _, p in procs:
            p.start()
        for _, p in procs:
            p.join()
    except BaseException:
        _terminate_children()
        raise
    finally:
        _terminate_children()
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)

    failed = [(c, p.exitcode) for c, p in procs if p.exitcode != 0]
    if failed:
        detail = ", ".join(f"cpu{c}:exit={code}" for c, code in failed)
        raise RuntimeError(f"steady-state prewarm burn worker(s) failed: {detail}")

    elapsed_s = time.monotonic() - t0
    end_snap = read_thermal_snapshot(sensors)

    return {
        "skipped": False,
        "seconds": secs,
        "elapsed_s": round(elapsed_s, 3),
        "cpu_ids": list(cpus),
        "pkg_temp_c_start": round(float(start_snap["pkg_temp_c"]), 3) if start_snap["pkg_temp_c"] is not None else None,
        "pkg_temp_c_end": round(float(end_snap["pkg_temp_c"]), 3) if end_snap["pkg_temp_c"] is not None else None,
        "freq_mhz_start": round(float(start_snap["freq_mhz"]), 3) if start_snap["freq_mhz"] is not None else None,
        "freq_mhz_end": round(float(end_snap["freq_mhz"]), 3) if end_snap["freq_mhz"] is not None else None,
        "host_clock_policy": policy,
    }


def balanced_peer_order(
    peers: Sequence[T],
    model_idx: int,
    seed: int,
) -> list[tuple[int, T]]:
    """Williams-style balanced cyclic ordering for contenders in a `(model_idx, seed)` block.

    Applies cyclic shift `s = (model_idx + seed) % len(peers)` and traverses forward (`+1`) on
    even seeds and backward (`-1`) on odd seeds, returning `[(order_pos, peer), ...]`.
    Cancels both linear position drift (every peer visits every position equally across seeds)
    and immediate predecessor thermal carryover (both neighbors precede each peer equally).
    """
    n = len(peers)
    if n < 1:
        raise ValueError("peers must be non-empty")
    s = (int(model_idx) + int(seed)) % n
    step = -1 if (int(seed) % 2 == 1) else 1
    return [(pos, peers[(s + step * pos) % n]) for pos in range(n)]


def _kruskal_p_value(groups: Sequence[Sequence[float]]) -> float | None:
    """Compute Kruskal-Wallis p-value across contender frequency groups (with all-equal guard)."""
    valid = [np.asarray(g, dtype=np.float64) for g in groups if len(g) > 0]
    if len(valid) < 2 or sum(len(g) for g in valid) < 2:
        return None
    pooled = np.concatenate(valid)
    if not np.all(np.isfinite(pooled)):
        return None
    if float(np.ptp(pooled)) == 0.0:
        return 1.0
    try:
        from scipy.stats import kruskal

        _, pval = kruskal(*valid)
        p = float(pval)
        return p if math.isfinite(p) else None
    except Exception:
        # Pure-NumPy permutation fallback on range of group medians when SciPy is unavailable.
        obs_meds = [float(np.median(g)) for g in valid]
        obs_spread = max(obs_meds) - min(obs_meds)
        sizes = [len(g) for g in valid]
        rng = np.random.default_rng(0x5EED_7E4)
        n_perm = 2000
        ge = 0
        for _ in range(n_perm):
            perm = rng.permutation(pooled)
            meds: list[float] = []
            idx = 0
            for sz in sizes:
                meds.append(float(np.median(perm[idx : idx + sz])))
                idx += sz
            if (max(meds) - min(meds)) >= obs_spread - 1e-12:
                ge += 1
        return float((ge + 1) / (n_perm + 1))


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def compute_thermal_audit(
    rows: Sequence[Mapping[str, Any]],
    max_freq_spread_pct: float = 2.0,
    max_temp_spread_c: float = 3.0,
) -> dict[str, Any]:
    """Fail-closed thermal & frequency equity audit across contenders in a collected run.

    Groups timed ``ok`` cells by ``method``, computes per-method medians of ``freq_mhz_mean``
    and ``pkg_temp_c_start``, checks ``max_freq_spread_pct`` and ``max_temp_spread_c`` against
    limits, and computes Kruskal-Wallis ``freq_p_value`` across contenders.

    Sets ``skipped_no_sensors=True`` ONLY when zero timed ``ok`` rows report any sensor
    telemetry. Whenever ANY telemetry is present on the host, fails closed (``passed=False``)
    if:
      - any method has missing/partial coverage (<100% of its ``ok`` cells have valid finite
        frequency or temperature when that sensor class is present on the host),
      - any method has non-finite (NaN/inf) or non-positive frequency / non-finite temperature,
      - one method reports only frequency while another reports only temperature,
      - any hardware ``throttle_events > 0`` occurred, OR
      - ``max_freq_spread_pct`` or ``max_temp_spread_c`` exceeds its threshold.
    """
    freq_limit = float(max_freq_spread_pct)
    temp_limit = float(max_temp_spread_c)

    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        status = str(r.get("status", "ok") or "ok")
        if status != "ok":
            continue
        method = str(r.get("method") or "unknown")
        by_method[method].append(r)

    per_method: dict[str, dict[str, Any]] = {}
    freq_groups: list[list[float]] = []
    freq_medians: dict[str, float] = {}
    temp_medians: dict[str, float] = {}
    total_throttle_events = 0
    any_sensor_telemetry = False
    any_freq_seen = False
    any_temp_seen = False
    invalid_telemetry_methods: list[str] = []
    method_valid_counts: dict[str, tuple[int, int, int]] = {}  # method -> (n_ok, n_valid_freq, n_valid_temp)

    for method in sorted(by_method):
        m_rows = by_method[method]
        freqs: list[float] = []
        temps_start: list[float] = []
        temps_mean: list[float] = []
        temps_max: list[float] = []
        ppts: list[float] = []
        m_throttles = 0
        has_invalid_value = False

        for r in m_rows:
            t = r.get("thermal") if isinstance(r.get("thermal"), Mapping) else r

            raw_fm = t.get("freq_mhz_mean")
            if raw_fm is not None:
                any_sensor_telemetry = True
                any_freq_seen = True
                fm = _finite_float(raw_fm)
                if fm is not None and fm > 0.0:
                    freqs.append(fm)
                else:
                    has_invalid_value = True

            raw_ts = t.get("pkg_temp_c_start")
            if raw_ts is not None:
                any_sensor_telemetry = True
                any_temp_seen = True
                ts = _finite_float(raw_ts)
                if ts is not None:
                    temps_start.append(ts)
                else:
                    has_invalid_value = True

            raw_tm = t.get("pkg_temp_c_mean")
            if raw_tm is not None:
                any_sensor_telemetry = True
                tm = _finite_float(raw_tm)
                if tm is not None:
                    temps_mean.append(tm)
                else:
                    has_invalid_value = True

            raw_tmax = t.get("pkg_temp_c_max")
            if raw_tmax is not None:
                any_sensor_telemetry = True
                tmax = _finite_float(raw_tmax)
                if tmax is not None:
                    temps_max.append(tmax)
                else:
                    has_invalid_value = True

            raw_pw = t.get("ppt_w_mean")
            if raw_pw is not None:
                any_sensor_telemetry = True
                pw = _finite_float(raw_pw)
                if pw is not None:
                    ppts.append(pw)
                else:
                    has_invalid_value = True

            if t.get("acpitz_c_start") is not None:
                any_sensor_telemetry = True
            raw_n_samples = t.get("n_samples")
            if isinstance(raw_n_samples, (int, float)) and not isinstance(raw_n_samples, bool) and raw_n_samples > 0:
                any_sensor_telemetry = True

            td = t.get("thermal_throttle_delta")
            if td is not None:
                any_sensor_telemetry = True
                if isinstance(td, (int, float)) and not isinstance(td, bool) and math.isfinite(float(td)) and int(td) >= 0:
                    m_throttles += int(td)
                else:
                    has_invalid_value = True

        if has_invalid_value:
            invalid_telemetry_methods.append(method)

        med_freq = float(np.median(freqs)) if freqs else None
        med_temp_start = float(np.median(temps_start)) if temps_start else None
        med_temp_mean = float(np.median(temps_mean)) if temps_mean else None
        max_temp = float(max(temps_max)) if temps_max else None
        med_ppt = float(np.median(ppts)) if ppts else None
        total_throttle_events += m_throttles
        method_valid_counts[method] = (len(m_rows), len(freqs), len(temps_start))

        if med_freq is not None:
            freq_medians[method] = med_freq
            freq_groups.append(freqs)
        if med_temp_start is not None:
            temp_medians[method] = med_temp_start

        per_method[method] = {
            "n_cells": len(m_rows),
            "n_freq_samples": len(freqs),
            "n_temp_samples": len(temps_start),
            "median_freq_mhz": round(med_freq, 3) if med_freq is not None else None,
            "median_pkg_temp_c_start": round(med_temp_start, 3) if med_temp_start is not None else None,
            "median_pkg_temp_c_mean": round(med_temp_mean, 3) if med_temp_mean is not None else None,
            "max_pkg_temp_c": round(max_temp, 3) if max_temp is not None else None,
            "median_ppt_w": round(med_ppt, 3) if med_ppt is not None else None,
            "throttle_events": int(m_throttles),
        }

    if not any_sensor_telemetry:
        return {
            "passed": True,
            "skipped_no_sensors": True,
            "reason": "no host thermal/frequency telemetry samples collected",
            "max_freq_spread_pct": None,
            "max_temp_spread_c": None,
            "worst_pairwise_freq_ratio": None,
            "freq_p_value": None,
            "per_method": per_method,
            "throttle_events": 0,
            "thresholds": {
                "max_freq_spread_pct": freq_limit,
                "max_temp_spread_c": temp_limit,
            },
        }

    worst_ratio: float | None = None
    freq_spread_pct: float | None = None
    if len(freq_medians) >= 2:
        min_f = min(freq_medians.values())
        max_f = max(freq_medians.values())
        if min_f > 0.0:
            worst_ratio = max_f / min_f
            freq_spread_pct = 100.0 * (max_f - min_f) / min_f
        else:
            worst_ratio = math.inf
            freq_spread_pct = math.inf
    elif len(freq_medians) == 1:
        worst_ratio = 1.0
        freq_spread_pct = 0.0

    temp_spread_c: float | None = None
    if len(temp_medians) >= 2:
        temp_spread_c = max(temp_medians.values()) - min(temp_medians.values())
    elif len(temp_medians) == 1:
        temp_spread_c = 0.0

    freq_p_value = _kruskal_p_value(freq_groups)

    failures: list[str] = []
    if invalid_telemetry_methods:
        failures.append(
            f"non-finite or invalid thermal/frequency readings on method(s): {', '.join(invalid_telemetry_methods)}"
        )
    if not any_freq_seen and not any_temp_seen:
        failures.append("host sensors present without valid frequency or temperature telemetry")
    for method, (n_ok, n_f, n_t) in method_valid_counts.items():
        if any_freq_seen and n_f < n_ok:
            failures.append(f"incomplete frequency telemetry on {method!r}: {n_f}/{n_ok} ok cells")
        if any_temp_seen and n_t < n_ok:
            failures.append(f"incomplete temperature telemetry on {method!r}: {n_t}/{n_ok} ok cells")
    if total_throttle_events > 0:
        failures.append(f"detected {total_throttle_events} hardware thermal throttle event(s)")
    if freq_spread_pct is not None and (not math.isfinite(freq_spread_pct) or freq_spread_pct > freq_limit):
        failures.append(
            f"freq spread {freq_spread_pct:.3f}% exceeds limit {freq_limit:.3f}%"
        )
    if temp_spread_c is not None and (not math.isfinite(temp_spread_c) or temp_spread_c > temp_limit):
        failures.append(
            f"temp spread {temp_spread_c:.3f}C exceeds limit {temp_limit:.3f}C"
        )

    passed = len(failures) == 0
    reason = "ok" if passed else "; ".join(failures)

    return {
        "passed": passed,
        "skipped_no_sensors": False,
        "reason": reason,
        "max_freq_spread_pct": None if freq_spread_pct is None else (round(freq_spread_pct, 4) if math.isfinite(freq_spread_pct) else freq_spread_pct),
        "max_temp_spread_c": None if temp_spread_c is None else (round(temp_spread_c, 4) if math.isfinite(temp_spread_c) else temp_spread_c),
        "worst_pairwise_freq_ratio": None if worst_ratio is None else (round(worst_ratio, 6) if math.isfinite(worst_ratio) else worst_ratio),
        "freq_p_value": freq_p_value,
        "per_method": per_method,
        "throttle_events": int(total_throttle_events),
        "thresholds": {
            "max_freq_spread_pct": freq_limit,
            "max_temp_spread_c": temp_limit,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m apin_eval.thermal_telemetry`` steady-state prewarm."""
    parser = argparse.ArgumentParser(
        prog="python -m apin_eval.thermal_telemetry",
        description="Run a multi-process pinned FP64 steady-state thermal prewarm and print JSON summary.",
    )
    parser.add_argument(
        "--cpus",
        type=str,
        default=None,
        help="Comma-separated CPU IDs or ranges to pin burn workers to (e.g. '0,2,4,6' or '0-3').",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=60.0,
        help="Prewarm burn duration in seconds (default: 60.0; 0 skips burn).",
    )
    parser.add_argument(
        "--sys-root",
        type=str,
        default="/sys",
        help="Linux sysfs root directory for thermal/frequency telemetry (default: /sys).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        cpu_ids = _parse_cpu_ids_arg(args.cpus)
        secs = _validate_prewarm_seconds(args.seconds)
    except ValueError as exc:
        parser.error(str(exc))
    summary = run_steady_state_prewarm(cpu_ids, seconds=secs, sys_root=args.sys_root)
    print(json.dumps(summary, sort_keys=True))
    return 0


__all__ = [
    "SensorPaths",
    "ThermalMonitor",
    "balanced_peer_order",
    "compute_thermal_audit",
    "discover_sensors",
    "main",
    "read_host_clock_policy",
    "read_thermal_snapshot",
    "run_steady_state_prewarm",
]


if __name__ == "__main__":
    raise SystemExit(main())
