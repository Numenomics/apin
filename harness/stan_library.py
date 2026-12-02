"""Build a Stan model into a BridgeStan shared library, cached by source and tree.

Used by the walnutpie and logdensity adapters. The BridgeStan source tree is
the first of: an explicit path, $BRIDGESTAN, and the tree the `bridgestan`
Python package keeps for its own version (it downloads that tree on first
use). bridgestan.compile_model caches by path only and can hand back a stale
library, so this calls BridgeStan's makefile directly with its own cache key.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def tree(path: str | os.PathLike | None = None, fallback_to_package: bool = True) -> Path:
    raw = path or os.environ.get("BRIDGESTAN")
    if raw:
        root = Path(raw).expanduser().resolve()
    elif fallback_to_package:
        from bridgestan.compile import get_bridgestan_path

        root = Path(get_bridgestan_path()).resolve()
    else:
        raise RuntimeError("no BridgeStan tree: pass --opt bridgestan=PATH or set BRIDGESTAN")
    if not (root / "Makefile").is_file():
        raise RuntimeError(f"{root} is not a BridgeStan source tree")
    return root


def make_jobs() -> int:
    """Parallel make jobs: $APIN_MAKE_JOBS when set to a positive integer, else min(2, cores).

    The default stays at two jobs at most so a Stan build does not starve other agents on a
    small shared host."""
    raw = os.environ.get("APIN_MAKE_JOBS", "").strip()
    if raw:
        try:
            jobs = int(raw)
        except ValueError:
            raise RuntimeError(f"APIN_MAKE_JOBS must be a positive integer, got {raw!r}") from None
        if jobs < 1:
            raise RuntimeError(f"APIN_MAKE_JOBS must be a positive integer, got {raw!r}")
        return jobs
    return max(1, min(2, os.cpu_count() or 1))


_SOURCE_SUFFIXES = (".cpp", ".h", ".hpp")
# Build inputs outside src/ that change a compiled model: the compiler front end and the make
# configuration the BridgeStan Makefile includes (paths relative to the tree).
_BUILD_FILES = ("Makefile", "make/local", "bin/stanc",
                "stan/src/stan/version.hpp", "stan/lib/stan_math/stan/math/version.hpp",
                "stan/lib/stan_math/make/compiler_flags", "stan/lib/stan_math/make/libraries",
                "stan/lib/stan_math/make/dependencies", "stan/lib/stan_math/make/standalone")


def _sha(f: Path) -> str | None:
    try:
        return hashlib.sha256(Path(f).read_bytes()).hexdigest()
    except OSError:
        return None


def tree_identity(root: Path) -> dict:
    """SHA-256 of a BridgeStan tree's build inputs: the Makefile and make configuration
    (make/local, Stan Math's compiler_flags, libraries, dependencies, standalone), the stanc
    binary, every source under src/ (not build products) and the Stan and Stan Math version
    headers, keyed by path relative to the tree (never the tree's own path). A missing file is
    None, so adding one changes the identity too."""
    root = Path(root)
    files = {rel: _sha(root / rel) for rel in _BUILD_FILES}
    src = root / "src"
    if src.is_dir():
        for f in sorted(src.rglob("*")):
            if f.is_file() and f.suffix in _SOURCE_SUFFIXES:
                files[f.relative_to(root).as_posix()] = _sha(f)
    return files


def compiler_identity() -> str:
    """The first line of `$CXX --version` (g++ when CXX is unset): the C++ compiler that builds models."""
    cxx = os.environ.get("CXX") or "g++"
    try:
        r = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=30)
        line = (r.stdout or r.stderr).splitlines()[0].strip() if (r.stdout or r.stderr) else ""
        return f"{cxx}: {line}" if r.returncode == 0 else f"{cxx}: exit {r.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{cxx}: unavailable ({type(exc).__name__})"


def build_identity(root: Path) -> dict:
    """What a model library is built from, besides its .stan file: tree_identity plus the compiler."""
    return {"tree": tree_identity(root), "compiler": compiler_identity()}


def build(root: Path, stan_file: Path, build_dir: Path, make_args: list[str] | None = None) -> Path:
    """Return <build_dir>/bs-<model>-<key>/<model>_model.so, building it if needed.

    The key covers the model source, the tree's path, build_identity (tree inputs including stanc
    and the make configuration, and the compiler: an in-place update is a new key, so a stale
    library is never reused) and the make arguments. Every build writes provenance.json (the key
    material's digest and the library's SHA-256); a cached library is used only when both still
    match, otherwise it is rebuilt."""
    import json

    src = stan_file.read_bytes()
    make_args = list(make_args or [])
    ident = json.dumps(build_identity(root), sort_keys=True).encode()
    material = hashlib.sha256(b"\0".join([src, str(root).encode(), ident, " ".join(make_args).encode()])).hexdigest()
    bdir = (build_dir / f"bs-{stan_file.stem}-{material[:16]}").resolve()
    so = bdir / f"{stan_file.stem}_model.so"
    prov = bdir / "provenance.json"
    if so.is_file():
        try:
            rec = json.loads(prov.read_text())
            if rec.get("material") == material and rec.get("so_sha256") == _sha(so):
                return so
        except (OSError, ValueError, AttributeError):
            pass
        so.unlink(missing_ok=True)  # no or stale provenance: rebuild rather than trust the file
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / stan_file.name).write_bytes(src)
    r = subprocess.run(["make", "-C", str(root), *make_args, str(so)], capture_output=True, text=True,
                       env={**os.environ, "MAKEFLAGS": f"-j{make_jobs()}"})
    if r.returncode != 0 or not so.is_file():
        raise RuntimeError(f"BridgeStan build failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    prov.write_text(json.dumps({"material": material, "so_sha256": _sha(so)}, sort_keys=True))
    return so
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / stan_file.name).write_bytes(src)
    r = subprocess.run(["make", "-C", str(root), *make_args, str(so)], capture_output=True, text=True,
                       env={**os.environ, "MAKEFLAGS": f"-j{make_jobs()}"})
    if r.returncode != 0 or not so.is_file():
        raise RuntimeError(f"BridgeStan build failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return so
