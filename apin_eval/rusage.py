"""Per-process peak RSS (`max_rss_mb`) measurement helpers via POSIX `wait4` / `getrusage`.

- On Linux, `rusage.ru_maxrss` is reported in kilobytes (KiB) -> `ru_maxrss / 1024.0` MiB.
- On macOS (`darwin`), `rusage.ru_maxrss` is reported in bytes -> `ru_maxrss / (1024.0 * 1024.0)` MiB.

`run_with_rusage` runs a subprocess in an optional process group, drains `stdout`/`stderr` without
pipe deadlocks, enforces wall-clock timeouts (killing the whole process group on expiry), and reaps
the child with `os.wait4` so peak resident set size is attributed strictly to that child process.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None  # type: ignore[assignment]

_REAL_POPEN = subprocess.Popen


def ru_maxrss_to_mb(ru_maxrss: int | float | None) -> float | None:
    """Convert platform-native `rusage.ru_maxrss` to MiB, or `None` if unavailable/non-positive."""
    if ru_maxrss is None or isinstance(ru_maxrss, bool):
        return None
    val = float(ru_maxrss)
    if not math.isfinite(val) or val <= 0.0:
        return None
    mb = val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0
    return round(mb, 3)


def valid_rss_mb(value: Any) -> float | None:
    """Normalize an optional `max_rss_mb` value to a finite positive float (3 dp), else `None`."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return round(val, 3)


def current_process_max_rss_mb(*, include_children: bool = False) -> float | None:
    """Return peak RSS in MiB for the current process (optionally including reaped children).

    Defaults to `include_children=False` so callers in shared host processes never attribute
    prior unrelated child processes' peak RSS to a single run; isolated one-shot worker children
    may pass `include_children=True`.
    """
    if resource is None:
        return None
    try:
        raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if include_children:
            child_raw = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            raw = max(raw, child_raw)
        return ru_maxrss_to_mb(raw)
    except (OSError, ValueError):
        return None


class CompletedProcessWithRusage(subprocess.CompletedProcess[str]):
    """`subprocess.CompletedProcess[str]` carrying child peak RSS (`max_rss_mb`) from `wait4`."""

    def __init__(
        self,
        args: Any,
        returncode: int,
        stdout: str | None = None,
        stderr: str | None = None,
        *,
        max_rss_mb: float | None = None,
    ) -> None:
        super().__init__(args, returncode, stdout, stderr)
        self.max_rss_mb: float | None = valid_rss_mb(max_rss_mb)


def _decode_wait_status(status: int) -> int:
    if hasattr(os, "waitstatus_to_exitcode"):
        return int(os.waitstatus_to_exitcode(status))
    if os.WIFEXITED(status):
        return int(os.WEXITSTATUS(status))
    if os.WIFSIGNALED(status):
        return -int(os.WTERMSIG(status))
    return int(status)


def _kill_proc(proc: subprocess.Popen[Any], *, process_group: bool) -> None:
    if process_group and hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    except OSError:
        pass


def wait_popen_with_rusage(
    proc: subprocess.Popen[str],
    *,
    timeout: float | None = None,
    process_group: bool = True,
) -> tuple[str, str, int, float | None]:
    """Drain stdout/stderr of `proc`, enforce `timeout`, and reap via `os.wait4` for `max_rss_mb`.

    Falls back gracefully to `proc.communicate()` on non-POSIX platforms or mocked `Popen` objects.
    """
    eff_timeout = timeout if (timeout is not None and timeout > 0.0 and math.isfinite(timeout)) else None
    if not isinstance(proc, _REAL_POPEN) or not hasattr(os, "wait4"):
        try:
            stdout, stderr = proc.communicate(timeout=eff_timeout)
        except subprocess.TimeoutExpired:
            _kill_proc(proc, process_group=process_group)
            try:
                proc.communicate(timeout=5.0)
            except Exception:
                proc.wait()
            raise
        rc = 0 if proc.returncode is None else int(proc.returncode)
        return stdout or "", stderr or "", rc, None

    out_buf: list[str] = []
    err_buf: list[str] = []

    def _drain(stream: Any, target: list[str]) -> None:
        if stream is None:
            return
        try:
            data = stream.read()
            if data:
                target.append(data)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    wait_result: dict[str, Any] = {
        "done": False,
        "returncode": None,
        "max_rss_mb": None,
        "error": None,
    }

    def _reap() -> None:
        while True:
            try:
                _, status, rusage = os.wait4(proc.pid, 0)
                rc = _decode_wait_status(status)
                proc.returncode = rc
                wait_result["returncode"] = rc
                wait_result["max_rss_mb"] = ru_maxrss_to_mb(getattr(rusage, "ru_maxrss", None))
                wait_result["done"] = True
                return
            except InterruptedError:
                continue
            except ChildProcessError as exc:
                if proc.returncode is not None:
                    wait_result["returncode"] = int(proc.returncode)
                else:
                    wait_result["error"] = exc
                wait_result["done"] = True
                return
            except BaseException as exc:
                wait_result["error"] = exc
                wait_result["done"] = True
                return

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf), daemon=True)
    t_wait = threading.Thread(target=_reap, daemon=True)
    t_out.start()
    t_err.start()
    t_wait.start()

    try:
        t_wait.join(timeout=eff_timeout)
        if t_wait.is_alive():
            _kill_proc(proc, process_group=process_group)
            t_wait.join(timeout=5.0)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            exc = subprocess.TimeoutExpired(
                proc.args,
                eff_timeout if eff_timeout is not None else 0.0,
                output="".join(out_buf),
                stderr="".join(err_buf),
            )
            exc.max_rss_mb = wait_result["max_rss_mb"]  # type: ignore[attr-defined]
            raise exc

        if wait_result["error"] is not None:
            _kill_proc(proc, process_group=process_group)
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            raise wait_result["error"]

        # Reaped: finish draining pipe buffers cleanly (bounded grace in case a grandchild held an fd).
        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)
        if wait_result["returncode"] is None:
            raise RuntimeError(f"subprocess {proc.pid} finished without a valid return code")
        return "".join(out_buf), "".join(err_buf), int(wait_result["returncode"]), wait_result["max_rss_mb"]
    finally:
        if proc.returncode is None:
            _kill_proc(proc, process_group=process_group)
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def run_with_rusage(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout: float | None = None,
    start_new_session: bool = True,
    preexec_fn: Callable[[], Any] | None = None,
) -> CompletedProcessWithRusage:
    """Execute `cmd` and return `CompletedProcessWithRusage` including child peak `max_rss_mb`."""
    popen_kw: dict[str, Any] = {
        "env": dict(env) if env is not None else None,
        "cwd": str(cwd) if cwd is not None else None,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "start_new_session": start_new_session,
    }
    if preexec_fn is not None:
        popen_kw["preexec_fn"] = preexec_fn
    proc = subprocess.Popen(list(cmd), **popen_kw)
    stdout, stderr, rc, max_rss_mb = wait_popen_with_rusage(
        proc, timeout=timeout, process_group=start_new_session
    )
    return CompletedProcessWithRusage(proc.args, rc, stdout, stderr, max_rss_mb=max_rss_mb)


__all__ = [
    "CompletedProcessWithRusage",
    "current_process_max_rss_mb",
    "ru_maxrss_to_mb",
    "run_with_rusage",
    "valid_rss_mb",
    "wait_popen_with_rusage",
]
