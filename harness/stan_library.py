"""Build a Stan model into a BridgeStan shared library, cached by source and tree.

Used by the v2 Stan targets, the reference and cost builders and the walnutpie adapter.
`library()` is the entry point: it resolves an explicit library, a prebuilt directory
($APIN_PREBUILT_DIR, for offline verifiers) or a cached build. The BridgeStan source tree is
the first of: an explicit path, $BRIDGESTAN, and the tree the `bridgestan`
Python package keeps for its own version (it downloads that tree on first
use). bridgestan.compile_model caches by path only and can hand back a stale
library, so this calls BridgeStan's makefile directly with its own cache key.
"""

from __future__ import annotations

import hashlib
import os
import re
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


# ---------------------------------------------------------------------------
# Prebuilt libraries (offline verifiers)
# ---------------------------------------------------------------------------

PREBUILT_ENV = "APIN_PREBUILT_DIR"
PREBUILT_MANIFEST = "manifest.json"
PREBUILT_SCHEMA = 1


def resolve_prebuilt_dir(explicit: str | os.PathLike | None = None) -> Path | None:
    """The prebuilt library directory: `explicit`, else $APIN_PREBUILT_DIR, else None."""
    raw = explicit if explicit is not None else os.environ.get(PREBUILT_ENV, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


_SHA256 = re.compile(r"[0-9a-f]{64}")
# Shared libraries a BridgeStan model library needs at load time besides the C/C++ runtime
# (readelf -d: NEEDED). BridgeStan links each model against Stan Math's TBB with a RUNPATH into
# its own source tree, which an offline verifier image does not have, so write_prebuilt ships
# the TBB runtime beside the models and library() loads it first.
RUNTIME_LIBS = ("libtbb.so.2",)
TBB_DIR = Path("stan") / "lib" / "stan_math" / "lib" / "tbb"


def prebuilt_manifest(directory: Path) -> dict:
    """<directory>/manifest.json, checked: {"schema": 1, "bridgestan": {...non-empty identity},
    "runtime": {lib: sha256}, "models": {stem: {"file", "stan_sha256", "so_sha256"}}}, with every
    SHA-256 a 64-hex digest and every runtime library of RUNTIME_LIBS present. RuntimeError when
    it is missing or malformed: a library without recorded provenance is never loaded."""
    import json

    path = Path(directory) / PREBUILT_MANIFEST
    try:
        man = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"prebuilt library manifest unreadable at {path}: {exc}") from exc
    if not isinstance(man, dict) or man.get("schema") != PREBUILT_SCHEMA or not isinstance(man.get("models"), dict):
        raise RuntimeError(f"{path} is not a schema-{PREBUILT_SCHEMA} prebuilt library manifest")
    ident = man.get("bridgestan")
    if not isinstance(ident, dict) or not ident.get("package") or not isinstance(ident.get("tree"), dict):
        raise RuntimeError(f"{path} records no BridgeStan identity (package and source tree) for its libraries")
    runtime = man.get("runtime")
    if (not isinstance(runtime, dict) or set(runtime) != set(RUNTIME_LIBS)
            or not all(isinstance(v, str) and _SHA256.fullmatch(v) for v in runtime.values())):
        raise RuntimeError(f"{path} must record the SHA-256 of each runtime library {list(RUNTIME_LIBS)}")
    for stem, entry in man["models"].items():
        if (not isinstance(entry, dict) or entry.get("file") != f"{stem}_model.so"
                or not all(isinstance(entry.get(k), str) and _SHA256.fullmatch(entry[k])
                           for k in ("stan_sha256", "so_sha256"))):
            raise RuntimeError(f"{path}: model {stem!r} lacks its file name or a valid stan/so SHA-256")
    return man


_LOADED_RUNTIME: dict[str, tuple[str, object]] = {}  # path -> (sha256, handle)


def _load_runtime(pdir: Path, man: dict) -> None:
    """dlopen each runtime library of the prebuilt directory (RTLD_GLOBAL), after checking its
    SHA-256, so a model library's NEEDED entries resolve without its build tree's RUNPATH."""
    import ctypes

    for name, want in sorted(man["runtime"].items()):
        lib = pdir / name
        key = str(lib)
        got = _sha(lib)  # checked on every call, also for a library this process already loaded
        if got is None:
            raise RuntimeError(f"prebuilt runtime library {lib} is missing or unreadable")
        if got != want:
            raise RuntimeError(f"prebuilt runtime library {lib} does not match its manifest SHA-256")
        if key in _LOADED_RUNTIME:
            if _LOADED_RUNTIME[key][0] != got:
                raise RuntimeError(f"prebuilt runtime library {lib} changed after this process loaded it")
            continue
        try:
            _LOADED_RUNTIME[key] = (got, ctypes.CDLL(key, mode=ctypes.RTLD_GLOBAL))
        except OSError as exc:
            raise RuntimeError(f"cannot load prebuilt runtime library {lib}: {exc}") from exc


def library(stan_file: Path, build_dir: Path, *, so_path: str | os.PathLike | None = None,
            prebuilt_dir: str | os.PathLike | None = None, bridgestan_root: str | os.PathLike | None = None) -> Path:
    """The shared library of `stan_file`, resolved in this order:

      1. `so_path`: that file, as given (it must exist);
      2. a prebuilt directory (`prebuilt_dir`, else $APIN_PREBUILT_DIR): <dir>/<model>_model.so,
         checked against <dir>/manifest.json (the .stan file's SHA-256 and the library's own), with
         the directory's runtime libraries (RUNTIME_LIBS: TBB) checked and loaded first. This
         path never calls `tree()`, make or a compiler, so an offline verifier container needs no
         BridgeStan source tree. A missing or stale library is an error, never a silent rebuild;
      3. otherwise `build(tree(bridgestan_root), stan_file, build_dir)`.
    """
    stan_file = Path(stan_file)
    if so_path is not None:
        so = Path(so_path).expanduser().resolve()
        if not so.is_file():
            raise RuntimeError(f"no shared library at {so}")
        return so
    pdir = resolve_prebuilt_dir(prebuilt_dir)
    if pdir is not None:
        so = pdir / f"{stan_file.stem}_model.so"
        man = prebuilt_manifest(pdir)
        entry = man["models"].get(stan_file.stem)
        if not so.is_file() or not isinstance(entry, dict):
            raise RuntimeError(f"no prebuilt library for {stan_file.stem} in {pdir} ({PREBUILT_ENV})")
        stan_sha = _sha(stan_file)
        if stan_sha is None:
            raise RuntimeError(f"cannot read {stan_file} to check it against the prebuilt manifest")
        if entry["stan_sha256"] != stan_sha:
            raise RuntimeError(f"prebuilt {so.name} was built from another {stan_file.name}; rebuild the image")
        if entry["so_sha256"] != _sha(so):
            raise RuntimeError(f"prebuilt {so.name} does not match its manifest SHA-256")
        _load_runtime(pdir, man)
        return so
    return build(tree(bridgestan_root), stan_file, Path(build_dir))


def write_prebuilt(stan_files: list[Path], out_dir: Path, build_dir: Path, *, identity: dict,
                   bridgestan_root: str | os.PathLike | None = None) -> dict:
    """Build every model into `out_dir` as <model>_model.so, copy the runtime libraries
    (RUNTIME_LIBS) beside them and write the manifest (see `library`).
    `identity` (v2_fingerprint.bridgestan_identity() on the build host) is recorded so a verifier
    that loads only the prebuilt libraries reports the same release fingerprint."""
    import json
    import shutil

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = tree(bridgestan_root)
    models = {}
    for stan in sorted({Path(f) for f in stan_files}):
        so = build(root, stan, Path(build_dir))
        dest = out_dir / f"{stan.stem}_model.so"
        shutil.copy2(so, dest)
        models[stan.stem] = {"file": dest.name, "stan_sha256": _sha(stan), "so_sha256": _sha(dest)}
    runtime = {}
    for name in RUNTIME_LIBS:
        src = (Path(root) / TBB_DIR / name).resolve()
        if not src.is_file():
            raise RuntimeError(f"BridgeStan runtime library {name} not found under {Path(root) / TBB_DIR}")
        shutil.copyfile(src, out_dir / name)
        runtime[name] = _sha(out_dir / name)
    man = {"schema": PREBUILT_SCHEMA, "bridgestan": identity, "runtime": runtime, "models": models}
    (out_dir / PREBUILT_MANIFEST).write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man
