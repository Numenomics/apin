"""Single-command environment & toolchain diagnostic (`apin doctor`)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from .. import flywheel, models, sandbox, stan_library


def collect_diagnostics(*, root: Path, offline: bool = False) -> dict[str, Any]:
    """Run non-destructive environment, toolchain, sandbox, Flywheel, and manifest checks."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, *, severity: str = "error") -> None:
        status = "ok" if ok else ("warn" if severity == "warn" else "fail")
        checks.append({"name": name, "ok": ok, "status": status, "detail": detail})

    # 1. Python & numeric stack
    import numpy
    import scipy

    add(
        "python_numerics",
        sys.version_info >= (3, 12),
        f"Python {platform.python_version()}, NumPy {numpy.__version__}, SciPy {scipy.__version__}",
    )

    for tool in ("rustc", "cargo"):
        path = shutil.which(tool)
        add(tool, path is not None, path or f"{tool} missing from PATH (required to build apin-broker)")

    # 2. C++ compiler & BridgeStan (read-only probe; never triggers network download)
    cxx = shutil.which(os.environ.get("CXX") or "g++") or shutil.which("clang++")
    make_bin = shutil.which("make")
    prebuilt = stan_library.resolve_prebuilt_dir()
    if prebuilt is not None:
        try:
            manifest = stan_library.prebuilt_manifest(prebuilt)
            runtime_libs = manifest.get("runtime") or {}
            missing_rt = [lib for lib in runtime_libs if not (prebuilt / lib).is_file()]
            pb_models = manifest.get("models") or {}
            missing_so = [
                m for m, info in pb_models.items()
                if not (prebuilt / str((info or {}).get("file") or "")).is_file()
            ]
            if missing_rt or missing_so or not pb_models:
                parts = []
                if missing_rt:
                    parts.append(f"missing runtime libs: {', '.join(missing_rt)}")
                if missing_so:
                    parts.append(f"missing prebuilt models: {', '.join(missing_so)}")
                if not pb_models:
                    parts.append("manifest lists 0 models")
                add("bridgestan_runtime", False, f"incomplete APIN_PREBUILT_DIR ({prebuilt}): {'; '.join(parts)}")
            else:
                add("bridgestan_runtime", True, f"prebuilt libraries at {prebuilt} ({len(pb_models)} models)")
        except Exception as exc:
            add("bridgestan_runtime", False, f"invalid APIN_PREBUILT_DIR ({prebuilt}): {exc}")
    else:
        from importlib.metadata import PackageNotFoundError, version as pkg_version

        try:
            bs_ver = pkg_version("bridgestan")
        except PackageNotFoundError:
            bs_ver = None
        candidates: list[Path] = []
        if os.environ.get("BRIDGESTAN"):
            candidates.append(Path(os.environ["BRIDGESTAN"]).expanduser())
        if bs_ver:
            candidates.append(Path.home() / ".bridgestan" / f"bridgestan-{bs_ver}")
        found_tree = next((p.resolve() for p in candidates if (p / "Makefile").is_file()), None)
        toolchain_ok = cxx is not None and make_bin is not None
        if found_tree is not None and toolchain_ok:
            add(
                "bridgestan_runtime",
                True,
                f"tree={found_tree}, cxx={cxx}, make={make_bin}",
            )
        elif bs_ver is not None and toolchain_ok:
            add(
                "bridgestan_runtime",
                False,
                f"bridgestan {bs_ver} not cached yet (downloads on first model build); cxx={cxx}, make={make_bin}",
                severity="warn",
            )
        else:
            add(
                "bridgestan_runtime",
                False,
                f"bridgestan={bs_ver or 'MISSING'}, cxx={cxx or 'MISSING'}, make={make_bin or 'MISSING'}",
                severity="warn",
            )

    # 3. OS-level worker confinement (Landlock + seccomp)
    mode = sandbox.sandbox_mode()
    is_linux = sys.platform.startswith("linux")
    add(
        "worker_sandbox",
        is_linux and mode != "off",
        f"platform={sys.platform}, APIN_SANDBOX={mode}",
        severity="warn",
    )

    # 4. Model manifest & shipped data integrity
    try:
        manifest = models.load()
        missing_stan = [m.name for m in manifest.values() if not (root / "models" / f"{m.name}.stan").is_file()]
        add(
            "model_manifest",
            len(missing_stan) == 0,
            f"{len(manifest)} models loaded" + (f"; missing .stan: {missing_stan}" if missing_stan else ""),
        )
    except Exception as exc:
        add("model_manifest", False, f"manifest error: {exc}")

    # 5. Flywheel identity & reachability
    token = flywheel._resolve_token()
    ident = flywheel.read_identity(token) if token else {}
    detected_handle, detected_source = flywheel.detect_default_handle()
    url = flywheel.read_url()
    if token:
        handle_label = ident.get("handle") or (f"{detected_handle} (detected via {detected_source})" if detected_handle else "(unknown)")
        add("flywheel_identity", True, f"handle={handle_label}, token_path={flywheel.token_path()}, url={url}")
    else:
        hint = f"detected GitHub handle `{detected_handle}` via {detected_source}; " if detected_handle else ""
        add(
            "flywheel_identity",
            False,
            f"not registered ({hint}run `uv run apin register`); url={url}",
            severity="warn",
        )

    if not offline:
        try:
            health = flywheel.get_health(url=url, timeout=5.0)
            rel_id = (health or {}).get("release_id") if isinstance(health, dict) else None
            api_ver = (health or {}).get("api_version") if isinstance(health, dict) else None
            add(
                "flywheel_health",
                bool(health),
                f"reachable ({url}), api={api_ver or 'unknown'}, release={rel_id or 'unknown'}",
                severity="warn",
            )
        except Exception as exc:
            add("flywheel_health", False, f"unreachable ({url}): {exc}", severity="warn")

    failed = [c for c in checks if c["status"] == "fail"]
    warns = [c for c in checks if c["status"] == "warn"]
    return {
        "ok": len(failed) == 0,
        "failed": len(failed),
        "warnings": len(warns),
        "checks": checks,
    }


def cmd_doctor(a: argparse.Namespace, *, root: Path) -> int:
    diag = collect_diagnostics(root=root, offline=bool(getattr(a, "offline", False)))
    if getattr(a, "json_output", False):
        print(json.dumps(diag, indent=2))
        return 0 if diag["ok"] else 1
    for c in diag["checks"]:
        tag = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[c["status"]]
        print(f"[{tag}] {c['name']:20s} {c['detail']}")
    print(
        f"\nDoctor summary: {'READY' if diag['ok'] else 'NEEDS ATTENTION'} "
        f"(failed={diag['failed']}, warnings={diag['warnings']})"
    )
    return 0 if diag["ok"] else 1
