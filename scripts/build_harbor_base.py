#!/usr/bin/env python3
"""Stage a sealed build context for the Harbor v2 base image, prebuild its Stan models, build it.

The base image holds only what the four Harbor v2 tasks (lanes O, C1, C2, C3) need to run
`apin autoresearch eval` and the verifier offline:

  - the harness package, `pyproject.toml`, `uv.lock`, `LICENSE`, `codex/`;
  - `autoresearch/RULINGS.md` and `autoresearch/real_gate.json` (the release: panel, reps, seed);
  - every posterior lane's documents and starting code (`program.md`, `NEGATIVE_MEMORY.md`,
    `start.py`, a frozen `yardstick.json` when there is one), with `submission.py` = `start.py`;
  - for the panel models only (real_gate.json `required` + `reported`): the `.stan` file (and a
    reference `.stan`, if any), the reference summary `models/reference/<m>.json` and its halves
    file `models/reference/halves/<m>.json`, plus `models/manifest.json` and `models/costs.json`.
    No other file under `models/` (no draws, no other models);
  - the data of the panel models, and only data that data/SOURCES.md marks `shipped` (data/ holds
    only those). A panel model whose data is fetch-only is refused: the image never carries or
    downloads a data set apin does not redistribute;
  - this script, which harbor/base.Dockerfile's builder stage runs (`--prebuild-only`) to compile
    the panel models into BridgeStan libraries inside the image's own toolchain
    (harness/stan_library.py::write_prebuilt: a manifest records each `.stan` SHA-256, each
    library's SHA-256 and the builder's BridgeStan identity). The final image keeps only the
    libraries, at /opt/apin/prebuilt, and sets APIN_PREBUILT_DIR, so the agent and the verifier
    load them without a BridgeStan source tree, a compiler or network.

Everything else stays out: evolved lane submissions, runs, tests, results, harbor/ (the verifier
with its hidden seed and frozen scores), lane S, upstream/ and .git.

    uv run python scripts/build_harbor_base.py                 # stage + build the base image
    uv run python scripts/build_harbor_base.py --tasks         # also build the 4 task images
    uv run python scripts/build_harbor_base.py --stage-only --context build/harbor-context
    uv run python scripts/build_harbor_base.py --prebuild-only DIR   # only write prebuilt libraries (builder stage)
    APIN_PREBUILT_DIR=DIR uv run python scripts/build_harbor_base.py --smoke-prebuilt   # load each one (final stage)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASKS_DIR = ROOT / "harbor" / "tasks"
BASE_DOCKERFILE = ROOT / "harbor" / "base.Dockerfile"

RELEASE = "bench-v2.0.0"
BASE_IMAGE = "apin-harbor-base"

# Copied verbatim (files or whole directories), relative to the repository root.
ALLOWLIST = (
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    "harness",
    "codex",
    "autoresearch/RULINGS.md",
    "autoresearch/real_gate.json",
    "data/SOURCES.md",
    "scripts/build_harbor_base.py",
)
POSTERIOR_LANES = ("O", "C1", "C2", "C3")
# Copied for every posterior lane: its documents, its starting code and any frozen yardsticks.
LANE_FILES = ("program.md", "NEGATIVE_MEMORY.md", "start.py", "start_density_only.py",
              "yardstick.json", "yardstick_density_only.json")
MODEL_META = ("manifest.json", "costs.json")
# Never copied, even from inside an allowlisted directory.
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "runs", "archive", "incumbent.py", ".DS_Store")


def task_configs() -> dict[str, dict]:
    """Parsed task.toml of every Harbor task, keyed by task directory name."""
    return {p.parent.name: tomllib.loads(p.read_text()) for p in sorted(TASKS_DIR.glob("*/task.toml"))}


def task_lanes() -> list[str]:
    """Lanes that have a benchmark task (each at most once, posterior lanes only)."""
    lanes = [cfg["metadata"]["lane"] for cfg in task_configs().values()]
    if len(set(lanes)) != len(lanes):
        raise SystemExit("two tasks claim the same lane")
    bad = [lane for lane in lanes if lane not in POSTERIOR_LANES]
    if bad:
        raise SystemExit(f"Harbor tasks exist only for the posterior lanes {POSTERIOR_LANES}, not {bad}")
    return sorted(lanes)


def panel_models() -> list[str]:
    from harness import real_gate

    gate = real_gate.load()
    return list(gate["required"]) + list(gate["reported"])


def shipped_datasets(sources: Path = ROOT / "data" / "SOURCES.md") -> set[str]:
    """Data set names that data/SOURCES.md marks `shipped` (its table's last column)."""
    out = set()
    for line in sources.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[-1] == "shipped" and re.fullmatch(r"[A-Za-z0-9_]+", cells[0]):
            out.add(cells[0])
    return out


def model_files(names: list[str]) -> list[str]:
    """The repository-relative files of the panel models the image needs, with the data policy
    checked: every data file must be shipped (data/SOURCES.md) and present under data/."""
    from harness import models as models_mod

    manifest = models_mod.load()
    shipped = shipped_datasets()
    rel: list[str] = [f"models/{f}" for f in MODEL_META]
    for name in names:
        m = manifest.get(name)
        if m is None:
            raise SystemExit(f"panel model {name} is not in models/manifest.json")
        if not m.data_shipped or m.data_name not in shipped:
            raise SystemExit(f"panel model {name}: its data set {m.data_name} is fetch-only (data/SOURCES.md); "
                             "the Harbor image never carries a data set apin does not redistribute")
        rel += [f"models/{name}.stan", f"models/reference/{name}.json", f"models/reference/halves/{name}.json",
                f"data/{m.data_name}.json"]
        if m.reference_stan:
            rel.append(f"models/{m.reference_stan}")
    missing = [r for r in rel if not (ROOT / r).is_file()]
    if missing:
        raise SystemExit(f"missing files for the Harbor image: {', '.join(missing)}")
    return sorted(set(rel))


def prebuild(out_dir: Path, names: list[str], build_dir: Path = ROOT / "build") -> dict:
    """Write <out_dir>/<model>_model.so for every panel model and its manifest."""
    from harness import models as models_mod, stan_library, v2_fingerprint

    manifest = models_mod.load()
    stan = {manifest[n].stan_file for n in names}
    ident = v2_fingerprint.bridgestan_identity() if stan_library.resolve_prebuilt_dir() is None else None
    if ident is None:
        raise SystemExit("unset APIN_PREBUILT_DIR before prebuilding: the libraries must be built from a source tree")
    return stan_library.write_prebuilt(sorted(stan), out_dir, build_dir, identity=ident)


def smoke_prebuilt(names: list[str]) -> dict[str, int]:
    """Load every panel model from $APIN_PREBUILT_DIR only (library(): manifest-checked library and
    runtime) with its data and evaluate its log density once. The final image runs this, without a
    BridgeStan source tree, so an image whose libraries cannot load is never built."""
    import bridgestan
    import numpy as np

    from harness import models as models_mod, stan_library

    if stan_library.resolve_prebuilt_dir() is None:
        raise SystemExit(f"set {stan_library.PREBUILT_ENV} to smoke-test prebuilt libraries")
    manifest = models_mod.load()
    out = {}
    for name in names:
        m = manifest[name]
        lib = stan_library.library(m.stan_file, ROOT / "build")
        bs = bridgestan.StanModel(str(lib), str(m.data_file(fetch=False)), warn=False, capture_stan_prints=True)
        dim = bs.param_unc_num()
        lp = bs.log_density(np.zeros(dim), propto=True, jacobian=True)
        if not np.isfinite(lp):
            raise SystemExit(f"prebuilt {name}: log density at 0 is {lp}")
        out[name] = dim
    return out


def stage(dest: Path) -> Path:
    """Write a clean build context to `dest` (replaced if it exists) and return it."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for rel in ALLOWLIST:
        src = ROOT / rel
        if src.is_dir():
            shutil.copytree(src, dest / rel, ignore=IGNORE)
        else:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
    names = panel_models()
    for rel in model_files(names):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest / rel)
    for lane in POSTERIOR_LANES:
        lane_src = ROOT / "autoresearch" / "lanes" / lane
        lane_dst = dest / "autoresearch" / "lanes" / lane
        lane_dst.mkdir(parents=True)
        for name in LANE_FILES:
            if (lane_src / name).is_file():
                shutil.copy2(lane_src / name, lane_dst / name)
        shutil.copy2(lane_src / "start.py", lane_dst / "submission.py")
    shutil.copy2(BASE_DOCKERFILE, dest / "Dockerfile")
    return dest


def _docker(*args: str) -> None:
    print("+ docker", " ".join(args), flush=True)
    subprocess.run(["docker", *args], check=True)


def build_base(context: Path) -> str:
    tag = f"{BASE_IMAGE}:{RELEASE}"
    _docker("build", "--build-arg", f"APIN_BENCH_RELEASE={RELEASE}", "-t", tag, "-t", f"{BASE_IMAGE}:latest",
            str(context))
    return tag


def build_tasks() -> list[str]:
    tags = []
    for name in task_configs():
        tag = f"apin-harbor-task-{name}:{RELEASE}"
        _docker("build", "-t", tag, str(TASKS_DIR / name / "environment"))
        tags.append(tag)
    return tags


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--context", type=Path, default=ROOT / "build" / "harbor-context",
                    help="where to stage the build context (default: build/harbor-context)")
    ap.add_argument("--stage-only", action="store_true", help="stage the context, do not build")
    ap.add_argument("--prebuild-only", type=Path, metavar="DIR", help="only write the prebuilt libraries to DIR")
    ap.add_argument("--smoke-prebuilt", action="store_true",
                    help="load every panel model from $APIN_PREBUILT_DIR only and evaluate it once")
    ap.add_argument("--tasks", action="store_true", help=f"also build every task image as apin-harbor-task-<task>:{RELEASE}")
    a = ap.parse_args(argv)
    if a.prebuild_only:
        man = prebuild(a.prebuild_only, panel_models())
        print(json.dumps({"prebuilt": sorted(man["models"]), "dir": str(a.prebuild_only)}))
        return 0
    if a.smoke_prebuilt:
        print(json.dumps({"loaded": smoke_prebuilt(panel_models())}))
        return 0
    task_lanes()
    ctx = stage(a.context)
    print(f"staged {sum(1 for p in ctx.rglob('*') if p.is_file())} files in {ctx}")
    if a.stage_only:
        return 0
    print(f"built {build_base(ctx)}")
    if a.tasks:
        for tag in build_tasks():
            print(f"built {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
