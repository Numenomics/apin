"""The v2 release fingerprint: one digest over everything a v2 pass/fail verdict depends on.

    release_fingerprint(panel, ...) -> {"digest": hex, "components": {...}, "machine": {...}}

`components` (hashed, in canonical JSON) holds:
  - code: SHA-256 of every module whose bytes can change a v2 verdict: the worker, sandbox and
    namespaces (v2_ipc, ns, worker_env, sandbox), the oracle and lint (logdensity), the kernels
    and warmup (stan_warmup, v2_nuts, with the C1 metric checks), targets and scoring (v2_targets,
    v2_panel, v2_eval, v2_sbc, reference, gate, cost, models, stan_library), the lanes
    (v2_lanes), the C2 invariance suite (shapes, invariance) and this module;
  - models: for every panel model, the .stan file (and a separate reference .stan, if any), the
    data (the SHA-256 of the file the evaluator actually loads, shipped or cached, next to the
    manifest's pin; v2_targets refuses a file that does not match its pin), the reference summary
    and its halves file, and its entry in the manifest;
  - costs: models/costs.json (the per-model gradient prices);
  - bridgestan: the Python package version, the C++ compiler's version line, and, from the
    source tree the models are built with, stan_library.tree_identity: the Makefile and make
    configuration, the stanc binary, every source under src/ (not build products) and the Stan and
    Stan Math version headers (never the tree's path, which is machine-specific). The same
    identity keys the model library cache (stan_library.build), whose provenance file is checked
    on every cache hit;
  - panel: PanelSpec.to_dict() plus the SBC families, budget and alpha;
  - baselines: SHA-256 of each lane's starting code (autoresearch/lanes/<lane>/start.py, and
    start_density_only.py where a lane has a density-only baseline);
  - numerics: numpy and scipy versions.

`machine` is reported but never hashed: host name, CPU count, platform, Python build, and any
wall-time baselines the caller measured. Wall time differs between hosts; a verdict's inputs do
not, so two hosts running the same release get the same digest.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

CODE_MODULES = ("v2_ipc", "ns", "worker_env", "sandbox", "logdensity", "stan_warmup", "v2_nuts",
                "v2_targets", "v2_panel", "v2_eval", "v2_sbc", "v2_lanes", "v2_fingerprint", "reference", "gate",
                "cost", "models", "stan_library", "shapes", "invariance")
BASELINE_LANES = ("O", "C1", "C2", "C3")
FINGERPRINT_VERSION = "v2-release-fingerprint-3"


def _sha_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def code_hashes(root: Path = ROOT) -> dict[str, str | None]:
    return {m: _sha_file(root / "harness" / f"{m}.py") for m in CODE_MODULES}


def model_hashes(names: list[str] | tuple[str, ...], root: Path = ROOT) -> dict[str, dict]:
    from dataclasses import asdict

    from . import models as models_mod

    manifest = models_mod.load()
    out: dict[str, dict] = {}
    for name in names:
        m = manifest.get(name)
        if m is None:
            out[name] = {"missing": True}
            continue
        stan = root / "models" / f"{m.name}.stan"
        ref_stan = root / "models" / m.reference_stan if m.reference_stan else None
        if m.data_shipped:
            path = root / "data" / f"{m.data_name}.json"
        else:
            path = models_mod.cache_dir() / f"{m.data_name}.json"
        data = {"shipped": bool(m.data_shipped), "pinned": m.data_sha256, "file": _sha_file(path)}
        out[name] = {
            "stan": _sha_file(stan),
            "reference_stan": _sha_file(ref_stan) if ref_stan else None,
            "data": data,
            "reference": _sha_file(root / "models" / "reference" / f"{name}.json"),
            "halves": _sha_file(root / "models" / "reference" / "halves" / f"{name}.json"),
            "manifest_entry": json.loads(json.dumps(asdict(m), sort_keys=True, default=str)),
        }
    return out


def tree_identity(tree: Path) -> dict:
    """stan_library.tree_identity: the same digest set also keys the model library cache, so the
    libraries a run loads were built from the tree this fingerprint names."""
    from . import stan_library

    return stan_library.tree_identity(tree)


def bridgestan_identity() -> dict:
    """The BridgeStan version and its source tree's identity (tree_identity), never its path.

    With prebuilt libraries ($APIN_PREBUILT_DIR, offline verifiers) it is the identity the build
    host recorded in the prebuilt manifest (stan_library.write_prebuilt), so a verifier that has no
    source tree or compiler reports the digest of the release it was built from."""
    from . import stan_library

    pdir = stan_library.resolve_prebuilt_dir()
    if pdir is not None:
        try:
            ident = stan_library.prebuilt_manifest(pdir).get("bridgestan")
        except RuntimeError as exc:
            return {"prebuilt": f"unavailable ({exc})"}
        return dict(ident) if isinstance(ident, dict) else {"prebuilt": "no recorded identity"}
    out: dict[str, Any] = {}
    try:
        from importlib.metadata import version

        out["package"] = version("bridgestan")
    except Exception as exc:  # no package: the identity says so, and the digest changes with it
        out["package"] = f"unavailable ({type(exc).__name__})"
    try:
        out["tree"] = tree_identity(stan_library.tree())
        out["compiler"] = stan_library.compiler_identity()
    except Exception as exc:
        out["tree"] = f"unavailable ({type(exc).__name__})"
    return out


def panel_dict(panel: Any) -> dict:
    from . import v2_eval, v2_sbc

    d = dict(panel.to_dict())
    d.setdefault("sbc_families", list(v2_sbc.FAMILIES))
    d.setdefault("sbc_budget", v2_eval._budget_dict(v2_sbc.SBC_BUDGET))
    d.setdefault("sbc_alpha", v2_sbc.SBC_ALPHA)
    d.setdefault("sbc_quantities", list(v2_sbc.QUANTITIES))
    return d


def baseline_hashes(root: Path = ROOT, lanes: tuple[str, ...] = BASELINE_LANES) -> dict[str, str | None]:
    """SHA-256 of each lane's start.py, and (key "<lane>:density_only") of its gradient-free
    start_density_only.py where the lane has one."""
    out: dict[str, str | None] = {}
    for lane in lanes:
        d = root / "autoresearch" / "lanes" / lane
        out[lane] = _sha_file(d / "start.py")
        dens = d / "start_density_only.py"
        if dens.is_file():
            out[f"{lane}:density_only"] = _sha_file(dens)
    return out


def numerics() -> dict:
    import numpy
    import scipy

    return {"numpy": numpy.__version__, "scipy": scipy.__version__}


def machine_fingerprint() -> dict[str, Any]:
    """The host's hardware and toolchain, recorded beside wall-clock results (`apin score --track
    L2`, the systems lane S). Never part of a release fingerprint."""
    from datetime import datetime, timezone

    import numpy
    import scipy

    cpu_model = platform.processor() or ""
    cpuinfo = Path("/proc/cpuinfo")
    if not cpu_model and cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": cpu_model or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def machine_profile(wall_time_baselines: dict | None = None) -> dict:
    """Machine-specific facts, reported beside the fingerprint and never hashed into it."""
    return {"hostname": platform.node(), "cpu_count": os.cpu_count(), "platform": platform.platform(),
            "python": sys.version.split()[0], "wall_time_baselines": dict(wall_time_baselines or {})}


def release_fingerprint(panel: Any, *, root: Path = ROOT, bridgestan: dict | None = None,
                        machine: dict | None = None) -> dict:
    """The release fingerprint of `panel` (a v2_panel.PanelSpec) on this checkout.

    `bridgestan` overrides the detected identity (tests); `machine` is reported as given (or
    from machine_profile()) and is not part of the digest."""
    components = {
        "version": FINGERPRINT_VERSION,
        "code": code_hashes(root),
        "models": model_hashes(list(panel.models), root),
        "costs": _sha_file(root / "models" / "costs.json"),
        "manifest": _sha_file(root / "models" / "manifest.json"),
        "bridgestan": bridgestan if bridgestan is not None else bridgestan_identity(),
        "panel": panel_dict(panel),
        "baselines": baseline_hashes(root),
        "numerics": numerics(),
    }
    digest = hashlib.sha256(_canonical(components)).hexdigest()
    return {"digest": digest, "short": digest[:16], "components": components,
            "machine": machine if machine is not None else machine_profile()}
