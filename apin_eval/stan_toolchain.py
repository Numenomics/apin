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

CXX_OPTIM_LEVEL: str = "3"
CXX_OPTIM_FLAGS: str = "-march=native"
STANC_ARGS: tuple[str, ...] = ("--O1",)
MAKE_LOCAL = (
    f"O={CXX_OPTIM_LEVEL}\n"
    f"CXXFLAGS_OPTIM={CXX_OPTIM_FLAGS}\n"
    "PRECOMPILED_HEADERS=false\n"
    f"STANCFLAGS+={' '.join(STANC_ARGS)}\n"
)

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


def is_tuned_tree(path: Path) -> bool:
    """Return True if `path/make/local` already contains the full host-tuned `MAKE_LOCAL` block."""
    local = Path(path) / "make" / "local"
    if not local.is_file():
        return False
    try:
        text = local.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    lines = {ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")}
    return all(req in lines for req in (ln.strip() for ln in MAKE_LOCAL.splitlines() if ln.strip()))


def audit_stan_build_flags(tree: Path) -> dict[str, object]:
    """Inspect a CmdStan or BridgeStan tree's `make/local` for `--O1`, `O=3`, and `-march=native`."""
    local = Path(tree) / "make" / "local"
    text = local.read_text(encoding="utf-8", errors="ignore") if local.is_file() else ""
    active_lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]

    def _rhs_tokens(line: str) -> list[str]:
        if "=" not in line:
            return []
        return line.split("=", 1)[1].split()

    def _lhs_name(line: str) -> str:
        if "=" not in line:
            return ""
        return line.split("=", 1)[0].rstrip(":+? ").strip()

    has_stanc_o1 = any(
        _lhs_name(ln) == "STANCFLAGS" and "--O1" in _rhs_tokens(ln)
        for ln in active_lines
    )
    has_cxx_o3 = any(
        (_lhs_name(ln) == "O" and _rhs_tokens(ln) == [CXX_OPTIM_LEVEL])
        or (_lhs_name(ln).startswith("CXXFLAGS") and "-O3" in _rhs_tokens(ln))
        for ln in active_lines
    )
    has_march_native = any(
        _lhs_name(ln).startswith("CXXFLAGS") and CXX_OPTIM_FLAGS in _rhs_tokens(ln)
        for ln in active_lines
    )
    return {
        "tree": str(Path(tree).resolve()),
        "make_local_exists": local.is_file(),
        "stanc_o1": has_stanc_o1,
        "cxx_o3": has_cxx_o3,
        "march_native": has_march_native,
        "ok": bool(has_stanc_o1 and has_cxx_o3 and has_march_native),
        "active_lines": active_lines,
    }


def tuned_tree(stock: Path) -> Path:
    """Tuned copy of the CmdStan or BridgeStan install `stock`, created once per user and host."""
    stock = Path(stock).resolve()
    if is_tuned_tree(stock):
        return stock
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


__all__ = [
    "CXX_OPTIM_FLAGS",
    "CXX_OPTIM_LEVEL",
    "MAKE_LOCAL",
    "STANC_ARGS",
    "audit_stan_build_flags",
    "build_id",
    "is_tuned_tree",
    "tuned_tree",
]
