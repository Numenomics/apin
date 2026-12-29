#!/usr/bin/env python3
"""Upfront parallel Stan / BridgeStan build-cache precompiler.

Pre-builds host-tuned CmdStan executables and BridgeStan `.so` shared libraries into
`~/.cache/apin/stan-build-cache` (recording each cold `compile_s` in the exact
`<kind>_<sha20>_<build_id>.meta.json` format consumed by `apin_eval.eval_orchestrator`)
BEFORE timed benchmark shards begin, so zero C++ compilations run mid-sweep.

Safety for parallel `make -j`:
- Shared CmdStan runtime objects (`main*.o`, TBB, Sundials) are built once up-front via
  `make -C <tuned_tree> -j<jobs> build [STAN_THREADS=true]` under lock before per-model
  executables fan out.
- Shared BridgeStan runtime objects (`bridgestan*.o`, TBB, Sundials) are warmed by compiling
  the first cache-miss model serially under lock before remaining models fan out in parallel.

Usage:
    uv run python scripts/precompile_stan_cache.py \\
        --splits v08_dev v08_applied v08_applied_v06 v08_bnn v08_posteriordb v08_orthogonal \\
        --jobs 4
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import eval_orchestrator as co
from apin_eval.stan_toolchain import STANC_ARGS, build_id, tuned_tree

# >= 16 bytes required by frontier_stan / friends_stan / bnn_suite salted bundle materializers.
_PRECOMPILE_SALT = "precompile-v081-stan-cache-salt"


@dataclass(frozen=True)
class StanProgramSpec:
    """One deduplicated Stan program to precompile."""

    label: str
    stan_path: Path
    src_bytes: bytes
    src_sha20: str


def _parse_csv_args(values: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    for raw in values or ():
        for part in str(raw).split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def resolve_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Resolve the shared Stan build cache directory (defaults to `~/.cache/apin/stan-build-cache`)."""
    if cache_dir is not None:
        d = Path(cache_dir).expanduser().resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d
    for env_key in ("APIN_STAN_BUILD_CACHE", "APIN_SHARED_STAN_CACHE"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw and raw.lower() not in {"0", "false", "off", "none"}:
            d = Path(raw).expanduser().resolve()
            d.mkdir(parents=True, exist_ok=True)
            return d
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    d = (base / "apin" / "stan-build-cache").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_requested_cases(
    splits: Sequence[str] | None = None,
    cases: Sequence[str] | None = None,
) -> list[str]:
    """Expand `--splits` and `--cases` (including convenience v08 aliases) into deduplicated case IDs."""
    from apin_eval.v08_suite import (
        V08_ALL_ACTIVE_CASE_IDS,
        V08_FAST_PUBLIC_CASE_IDS,
        V08_PUBLIC_CASE_IDS,
        V08_SNAPSHOT_CASE_IDS,
    )

    split_aliases: dict[str, tuple[str, ...]] = {
        "v08_public": V08_PUBLIC_CASE_IDS,
        "frontier_v08": V08_PUBLIC_CASE_IDS,
        "v08_fast": V08_FAST_PUBLIC_CASE_IDS,
        "frontier_v08_fast": V08_FAST_PUBLIC_CASE_IDS,
        "v08_snapshot": V08_SNAPSHOT_CASE_IDS,
        "v08_all": V08_ALL_ACTIVE_CASE_IDS,
    }
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(cids: Sequence[str]) -> None:
        for cid in cids:
            if cid not in seen:
                seen.add(cid)
                ordered.append(cid)

    for sp in _parse_csv_args(splits):
        if sp in split_aliases:
            _add(split_aliases[sp])
        else:
            cids, _ = co.resolve_split_cases((), sp)
            _add(cids)

    for cid in _parse_csv_args(cases):
        cids, _ = co.resolve_split_cases((cid,), None)
        _add(cids)

    return ordered


def _materialize_case_stan(case_id: str, out_dir: Path) -> Path:
    """Materialize one Stan bundle for `case_id` into `out_dir` and return its `model.stan` path."""
    from apin_eval.bnn_suite import is_bnn_suite_case, materialize_salted_bnn_bundle
    from apin_eval.friends_stan import materialize_salted_friends_bundle
    from apin_eval.friends_targets import is_friends_case
    from apin_eval.friends_v06 import is_friends_v06_case, materialize_salted_friends_v06_bundle
    from apin_eval.frontier_stan import materialize_salted_frontier_bundle
    from apin_eval.posteriordb_targets import ALL_PDB_CASE_IDS, get_posteriordb_target

    case_dir = out_dir / case_id
    if case_id in ALL_PDB_CASE_IDS:
        rec = get_posteriordb_target(case_id).materialize(case_dir)
    elif is_friends_v06_case(case_id):
        rec = materialize_salted_friends_v06_bundle(case_id, _PRECOMPILE_SALT, 0, case_dir)
    elif is_bnn_suite_case(case_id):
        rec = materialize_salted_bnn_bundle(case_id, _PRECOMPILE_SALT, 0, case_dir)
    elif is_friends_case(case_id):
        rec = materialize_salted_friends_bundle(case_id, _PRECOMPILE_SALT, 0, case_dir)
    else:
        rec = materialize_salted_frontier_bundle(case_id, _PRECOMPILE_SALT, 0, case_dir)
    return rec.out_dir / "model.stan"


def collect_stan_programs(
    *,
    splits: Sequence[str] | None = None,
    cases: Sequence[str] | None = None,
    pack_dir: Path | str | None = None,
    temp_dir: Path,
) -> list[StanProgramSpec]:
    """Collect and content-deduplicate all Stan programs from splits, cases, and/or `--pack-dir`."""
    programs: list[StanProgramSpec] = []
    seen_sha: set[str] = set()

    def _register(label: str, stan_path: Path) -> None:
        src = stan_path.read_bytes()
        sha20 = hashlib.sha256(src).hexdigest()[:20]
        if sha20 in seen_sha:
            return
        seen_sha.add(sha20)
        programs.append(StanProgramSpec(label=label, stan_path=stan_path, src_bytes=src, src_sha20=sha20))

    case_ids = resolve_requested_cases(splits=splits, cases=cases)
    for cid in case_ids:
        stan_path = _materialize_case_stan(cid, temp_dir)
        _register(cid, stan_path)

    if pack_dir is not None:
        root = Path(pack_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"--pack-dir does not exist or is not a directory: {root}")
        for stan_path in sorted(root.rglob("*.stan")):
            if stan_path.is_file():
                rel = str(stan_path.relative_to(root))
                _register(rel, stan_path)

    return programs


def cache_entry_paths(
    cache_dir: Path,
    kind: str,
    src_sha20: str,
    toolchain_bid: str,
) -> tuple[Path, Path]:
    """Exact `(program_stan_path, meta_json_path)` used by `eval_orchestrator._build_stan_once`."""
    stem = f"{kind}_{src_sha20}_{toolchain_bid}"
    return cache_dir / f"{stem}.stan", cache_dir / f"{stem}.meta.json"


def read_cache_hit(meta_file: Path) -> tuple[bool, Path | None, float | None]:
    """Return `(is_hit, artifact_path, compile_s)` for an existing `.meta.json` cache entry."""
    if not meta_file.is_file():
        return False, None, None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        art = Path(meta["path"])
        if art.is_file():
            return True, art, float(meta["compile_s"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False, None, None


def _write_cache_meta_atomic(meta_file: Path, artifact: Path, compile_s: float) -> None:
    tmp = meta_file.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps({"path": str(artifact), "compile_s": float(compile_s)}), encoding="utf-8")
    tmp.replace(meta_file)


def precompile_cmdstan_targets(
    programs: Sequence[StanProgramSpec],
    *,
    cache_dir: Path,
    stock: Path,
    stan_threads: bool,
    jobs: int,
    timeout: float = 1200.0,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Precompile CmdStan executables into `cache_dir` safely in parallel."""
    from apin_eval.baselines.cmdstan import run_process_group

    kind = "cmdstan_threads" if stan_threads else "cmdstan"
    bid = build_id(stock)
    results: list[dict[str, Any]] = []
    misses: list[tuple[StanProgramSpec, Path, Path]] = []

    for spec in programs:
        prog_path, meta_path = cache_entry_paths(cache_dir, kind, spec.src_sha20, bid)
        hit, art, comp_s = read_cache_hit(meta_path)
        if hit and art is not None:
            results.append({
                "kind": kind,
                "label": spec.label,
                "status": "cached",
                "path": str(art),
                "compile_s": comp_s,
            })
        else:
            misses.append((spec, prog_path, meta_path))

    if not misses or dry_run:
        for spec, prog_path, _ in misses:
            results.append({
                "kind": kind,
                "label": spec.label,
                "status": "would_build",
                "path": str(prog_path.with_suffix("")),
                "compile_s": None,
            })
        return results

    tuned = tuned_tree(stock)
    eff_jobs = max(1, int(jobs))

    # Build shared CmdStan runtime objects (`main*.o`, TBB, Sundials) once under lock so
    # subsequent per-model `make` invocations never race on shared toolchain objects.
    with (cache_dir / f"{kind}_make.lock").open("w", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        warm_cmd = ["make", "-C", str(tuned), f"-j{eff_jobs}", "build"]
        if stan_threads:
            warm_cmd.append("STAN_THREADS=true")
        warm_res = run_process_group(warm_cmd, timeout=max(300.0, float(timeout)))
        if warm_res.returncode != 0:
            raise RuntimeError(f"CmdStan toolchain prewarm (`make build`) failed: {warm_res.stderr[-800:]}")

    def _build_one(item: tuple[StanProgramSpec, Path, Path]) -> dict[str, Any]:
        spec, prog_path, meta_path = item
        kind_lock_path = cache_dir / f"{kind}_make.lock"
        model_lock_path = prog_path.with_suffix(".lock")
        kind_lock_mode = fcntl.LOCK_EX if eff_jobs == 1 else fcntl.LOCK_SH
        with kind_lock_path.open("w", encoding="utf-8") as klk, model_lock_path.open("w", encoding="utf-8") as mlk:
            fcntl.flock(klk.fileno(), kind_lock_mode)
            fcntl.flock(mlk.fileno(), fcntl.LOCK_EX)
            hit, art, comp_s = read_cache_hit(meta_path)
            if hit and art is not None:
                return {"kind": kind, "label": spec.label, "status": "cached", "path": str(art), "compile_s": comp_s}
            prog_path.write_bytes(spec.src_bytes)
            exe = prog_path.with_suffix("")
            cmd = ["make", "-C", str(tuned), str(exe)]
            if stan_threads:
                cmd.append("STAN_THREADS=true")
            t0 = time.perf_counter()
            res = run_process_group(cmd, timeout=float(timeout))
            compile_s = time.perf_counter() - t0
            if res.returncode != 0 or not exe.is_file():
                return {
                    "kind": kind,
                    "label": spec.label,
                    "status": "error",
                    "error": f"CmdStan build failed: {res.stderr[-600:]}",
                    "compile_s": round(compile_s, 3),
                }
            _write_cache_meta_atomic(meta_path, exe, compile_s)
            return {
                "kind": kind,
                "label": spec.label,
                "status": "built",
                "path": str(exe),
                "compile_s": round(compile_s, 3),
            }

    if eff_jobs == 1 or len(misses) == 1:
        for item in misses:
            results.append(_build_one(item))
    else:
        with ThreadPoolExecutor(max_workers=min(eff_jobs, len(misses))) as pool:
            futs = [pool.submit(_build_one, item) for item in misses]
            for fut in as_completed(futs):
                results.append(fut.result())

    return results


def precompile_bridgestan_targets(
    programs: Sequence[StanProgramSpec],
    *,
    cache_dir: Path,
    jobs: int,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Precompile BridgeStan `.so` models (`STAN_THREADS=true`) into `cache_dir` safely in parallel."""
    import bridgestan

    kind = "bridgestan"
    stock = Path(bridgestan.compile.get_bridgestan_path())
    bid = build_id(stock)
    results: list[dict[str, Any]] = []
    misses: list[tuple[StanProgramSpec, Path, Path]] = []

    for spec in programs:
        prog_path, meta_path = cache_entry_paths(cache_dir, kind, spec.src_sha20, bid)
        hit, art, comp_s = read_cache_hit(meta_path)
        if hit and art is not None:
            results.append({
                "kind": kind,
                "label": spec.label,
                "status": "cached",
                "path": str(art),
                "compile_s": comp_s,
            })
        else:
            misses.append((spec, prog_path, meta_path))

    if not misses or dry_run:
        for spec, prog_path, _ in misses:
            results.append({
                "kind": kind,
                "label": spec.label,
                "status": "would_build",
                "path": str(prog_path.with_name(f"{prog_path.stem}_model.so")),
                "compile_s": None,
            })
        return results

    tuned = tuned_tree(stock)
    eff_jobs = max(1, int(jobs))
    previous_bs = os.environ.get("BRIDGESTAN")
    os.environ["BRIDGESTAN"] = str(tuned)
    try:
        def _build_one(
            item: tuple[StanProgramSpec, Path, Path],
            *,
            make_jobs: int = 1,
            lock_already_held: bool = False,
        ) -> dict[str, Any]:
            spec, prog_path, meta_path = item
            from contextlib import ExitStack

            with ExitStack() as stack:
                if not lock_already_held:
                    klk = stack.enter_context((cache_dir / f"{kind}_make.lock").open("w", encoding="utf-8"))
                    fcntl.flock(klk.fileno(), fcntl.LOCK_EX if eff_jobs == 1 else fcntl.LOCK_SH)
                mlk = stack.enter_context(prog_path.with_suffix(".lock").open("w", encoding="utf-8"))
                fcntl.flock(mlk.fileno(), fcntl.LOCK_EX)
                hit, art, comp_s = read_cache_hit(meta_path)
                if hit and art is not None:
                    return {"kind": kind, "label": spec.label, "status": "cached", "path": str(art), "compile_s": comp_s}
                prog_path.write_bytes(spec.src_bytes)
                make_args = ["STAN_THREADS=true"]
                if make_jobs > 1:
                    make_args.append(f"-j{make_jobs}")
                t0 = time.perf_counter()
                try:
                    so = Path(
                        bridgestan.compile_model(
                            str(prog_path.resolve()),
                            make_args=make_args,
                            stanc_args=list(STANC_ARGS),
                        )
                    ).resolve()
                    compile_s = time.perf_counter() - t0
                except Exception as exc:
                    compile_s = time.perf_counter() - t0
                    return {
                        "kind": kind,
                        "label": spec.label,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}"[:600],
                        "compile_s": round(compile_s, 3),
                    }
                _write_cache_meta_atomic(meta_path, so, compile_s)
                return {
                    "kind": kind,
                    "label": spec.label,
                    "status": "built",
                    "path": str(so),
                    "compile_s": round(compile_s, 3),
                }

        # Build the first missing model serially under lock (using `-j<eff_jobs>` for shared
        # toolchain objects like `bridgestan.o`, TBB, and Sundials) before fanning out.
        with (cache_dir / f"{kind}_make.lock").open("w", encoding="utf-8") as lk:
            fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
            results.append(_build_one(misses[0], make_jobs=eff_jobs, lock_already_held=True))

        remaining = misses[1:]
        if remaining:
            if eff_jobs == 1 or len(remaining) == 1:
                for item in remaining:
                    results.append(_build_one(item))
            else:
                with ThreadPoolExecutor(max_workers=min(eff_jobs, len(remaining))) as pool:
                    futs = [pool.submit(_build_one, item) for item in remaining]
                    for fut in as_completed(futs):
                        results.append(fut.result())
    finally:
        if previous_bs is None:
            os.environ.pop("BRIDGESTAN", None)
        else:
            os.environ["BRIDGESTAN"] = previous_bs

    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Upfront parallel precompiler for CmdStan executables and BridgeStan .so models."
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=[],
        help="Benchmark split names (e.g. v08_dev v08_applied v08_posteriordb v08_public).",
    )
    ap.add_argument(
        "--cases",
        nargs="+",
        default=[],
        help="Explicit benchmark case IDs to precompile.",
    )
    ap.add_argument(
        "--pack-dir",
        type=Path,
        default=None,
        help="Optional directory containing .stan files to precompile recursively.",
    )
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Parallel build concurrency (default: 1 for uncontended cold compile_s timings).",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override Stan build cache directory (default: ~/.cache/apin/stan-build-cache).",
    )
    ap.add_argument(
        "--cmdstan-mode",
        choices=("threads", "serial", "both", "none"),
        default="threads",
        help="Which CmdStan executable mode(s) to prebuild (default: threads).",
    )
    ap.add_argument(
        "--cmdstan-path",
        type=Path,
        default=None,
        help="Optional explicit path to stock CmdStan installation.",
    )
    ap.add_argument(
        "--skip-bridgestan",
        action="store_true",
        help="Skip BridgeStan .so precompilation.",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=1200.0,
        help="Per-model CmdStan compile timeout seconds (default: 1200).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="List resolved programs and cache hit/miss status without compiling.",
    )
    ap.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write machine-readable precompile summary JSON.",
    )
    args = ap.parse_args(argv)

    if not args.splits and not args.cases and args.pack_dir is None:
        ap.error("provide at least one of --splits, --cases, or --pack-dir")

    cache_dir = resolve_cache_dir(args.cache_dir)
    all_results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="apin_precompile_") as tmp:
        programs = collect_stan_programs(
            splits=args.splits,
            cases=args.cases,
            pack_dir=args.pack_dir,
            temp_dir=Path(tmp),
        )
        print(
            f"Precompile plan: {len(programs)} unique Stan program(s) -> {cache_dir} (jobs={args.jobs})",
            flush=True,
        )

        if not args.skip_bridgestan:
            try:
                bs_res = precompile_bridgestan_targets(
                    programs,
                    cache_dir=cache_dir,
                    jobs=args.jobs,
                    dry_run=args.dry_run,
                )
                all_results.extend(bs_res)
            except ImportError as exc:
                print(f"[warn] skipping BridgeStan (not installed): {exc}", file=sys.stderr, flush=True)

        if args.cmdstan_mode != "none":
            from apin_eval.baselines.cmdstan import discover_cmdstan_path

            stock_cs = discover_cmdstan_path(args.cmdstan_path)
            if stock_cs is None:
                print("[warn] skipping CmdStan (no installation discovered)", file=sys.stderr, flush=True)
            else:
                modes = (
                    (True, False)
                    if args.cmdstan_mode == "both"
                    else ((True,) if args.cmdstan_mode == "threads" else (False,))
                )
                for stan_threads in modes:
                    cs_res = precompile_cmdstan_targets(
                        programs,
                        cache_dir=cache_dir,
                        stock=stock_cs,
                        stan_threads=stan_threads,
                        jobs=args.jobs,
                        timeout=args.timeout,
                        dry_run=args.dry_run,
                    )
                    all_results.extend(cs_res)

    elapsed_s = round(time.perf_counter() - t0, 3)
    errors = [r for r in all_results if r.get("status") == "error"]
    built = [r for r in all_results if r.get("status") == "built"]
    cached = [r for r in all_results if r.get("status") == "cached"]
    summary = {
        "cache_dir": str(cache_dir),
        "n_programs": len(programs),
        "n_built": len(built),
        "n_cached": len(cached),
        "n_errors": len(errors),
        "elapsed_s": elapsed_s,
        "results": all_results,
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Precompile finished in {elapsed_s}s: built={len(built)}, cached={len(cached)}, errors={len(errors)}",
        flush=True,
    )
    for err in errors:
        print(f"  ERROR [{err['kind']}] {err['label']}: {err.get('error')}", file=sys.stderr, flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
