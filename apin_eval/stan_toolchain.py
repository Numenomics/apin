"""Host-tuned Stan builds: every Stan-compiled sampler runs code optimized for this CPU.

Stock CmdStan and BridgeStan compile models for generic x86-64 and with stanc `--O0`. Samplers
that ship or JIT their own kernels (XLA, Stanli, Cascade) use AVX2/FMA, so stock flags handicap
the Stan peers by up to 1.9x. `tuned_tree` derives a private copy of a stock install whose
`make/local` sets the flags, and never touches the stock install.

The flags live in the tree rather than on the `make` command line because CmdStan and BridgeStan
cache objects (`main*.o`, `bridgestan*.o`, precompiled headers) inside it. Mixing objects built with
and without AVX changes Eigen's alignment across one binary.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import platform
import shutil
from pathlib import Path

STANC_ARGS: tuple[str, ...] = ("--O1",)
MAKE_LOCAL = f"CXXFLAGS_OPTIM=-march=native\nPRECOMPILED_HEADERS=false\nSTANCFLAGS+={' '.join(STANC_ARGS)}\n"

_SKIP = shutil.ignore_patterns(".git", "*.gch", "main*.o", "bridgestan*.o")


def _host_isa() -> str:
    """CPU model and feature flags: `-march=native` output is only valid on the same kind of CPU."""
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return f"{platform.machine()} {platform.processor()}"
    return "\n".join(next((ln for ln in lines if ln.startswith(k)), "") for k in ("model name", "flags"))


def build_id(stock: Path) -> str:
    """Identity of the binaries a tuned copy of `stock` produces; belongs in every build-cache key."""
    text = "\0".join((str(Path(stock).resolve()), MAKE_LOCAL, _host_isa()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def tuned_tree(stock: Path) -> Path:
    """Tuned copy of the CmdStan or BridgeStan install `stock`, created once per user and host."""
    stock = Path(stock).resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "apin" / "stan-toolchains"
    cache.mkdir(parents=True, exist_ok=True)
    tree = cache / f"{stock.name}-{build_id(stock)}"
    with (tree.parent / f"{tree.name}.lock").open("w", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not tree.is_dir():
            partial = tree.with_name(f"{tree.name}.partial")
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(stock, partial, symlinks=True, ignore=_SKIP)
            local = partial / "make" / "local"
            local.parent.mkdir(exist_ok=True)
            previous = local.read_text(encoding="utf-8") if local.is_file() else ""
            local.write_text(f"{previous.rstrip()}\n{MAKE_LOCAL}".lstrip(), encoding="utf-8")
            partial.rename(tree)
    return tree


__all__ = ["MAKE_LOCAL", "STANC_ARGS", "build_id", "tuned_tree"]
