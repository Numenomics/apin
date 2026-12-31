"""Plan, shard, run and collect paired benchmark cells across Colab (or local) workers.

A *plan* is a deterministic list of cells `(case_id, seed, method)`. Cells are grouped into
blocks `(case_id, seed)`; every method of a block runs on the same salted bundle, the same VM
and in a Latin-square rotated order, so paired method comparisons cancel VM speed and
within-shard order effects. A shard holds whole blocks.

Workers pin the sampler and the density broker to the two hyperthreads of one physical core
(`cpu_pairs`) so concurrent cells on a VM do not share cores. Each shard runs a fixed
calibration probe before and after its cells; a drift of more than 5% quarantines the shard
(its cells still appear in `run.json`, but they are excluded from rankings).

Colab sessions are always stopped by name (`colab stop -s <session>`); `--all` is never built.

Bench scoring uses a *public* bench salt and referee key derived from the plan id. Bench
results are reproducible but not sealed; sealed scoring is `harness.verify_driver`.

A plan covers exactly one structural, applied or posteriordb split. `make_plan` refuses mixed-split case lists, so tuning (`dev`)
and held-out evaluation never share a run.

Fairness. Every peer gets the same `budget["n_chains"]` (default 4) and `budget["threads"]`
(default 1: `cpu-1`; N > 1: `cpu-N`). Each method cell runs pinned to `threads` cores, so peers
with their own thread pools (walnutpie, JAX) get the same compute as the rest. Model compilation
(BridgeStan `.so`, CmdStan binary) happens once per bundle before the clock starts and is
reported as `compile_seconds`, never charged to `wall_seconds`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .posteriordb_targets import ALL_PDB_CASE_IDS, PDB_CASE_IDS, PDB_SPLITS, StanBundle, get_posteriordb_target
from .stan_toolchain import MAKE_LOCAL

PLAN_SCHEMA = "apin.run_plan.v1"
SHARD_RESULT_SCHEMA = "apin.shard_result.v1"
RUN_SCHEMA = "apin.run.v1"
DRIFT_LIMIT = 0.05
RUN_JSON_MAX_BYTES = 400_000
DEFAULT_COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
BASELINE_METHODS: tuple[str, ...] = ("nutpie", "nutpie_low_rank", "walnutpie", "pathfinder", "numpyro", "blackjax_nuts", "blackjax_smc")
PEER_METHODS: tuple[str, ...] = (
    "nutpie",
    "nutpie_low_rank",
    "walnutpie",
    "cmdstan_diag_e",
    "cmdstan_dense_e",
    "pathfinder",
    "numpyro",
    "blackjax_nuts",
    "blackjax_smc",
    "stanli",
    "turing_nuts",
)
# Track 1 native-PPL peers (zero Stan / BridgeStan requirement) plus legacy explicit-only peers.
_TRACK1_PEERS: tuple[str, ...] = ("pymc_nutpie", "pymc_nutpie_low_rank")
_LEGACY_CPU_PEERS: tuple[str, ...] = ("cmdstan_pathfinder",)
# Only these adapters pass peer_max_evals to the BridgeStan meter.
_CAPPED_PEERS = frozenset({"nutpie", "nutpie_low_rank", "walnutpie"})
# Base NUTS peers that support strictly self-diagnostic Reactive Practitioner Retry (`<base>_retry`).
_RETRY_BASE_METHODS = frozenset({
    "cmdstan_diag_e",
    "cmdstan_dense_e",
    "nutpie",
    "nutpie_low_rank",
    "numpyro",
    "blackjax_nuts",
    "pymc_nutpie",
    "pymc_nutpie_low_rank",
    "turing_nuts",
})
RETRY_DEFAULT_MAX_SECONDS = 600.0
RETRY_MIN_REMAINING_SECONDS = 15.0


def _retry_base_method(m: str) -> str | None:
    if m.endswith("_retry"):
        base = m[:-6]
        if base in _RETRY_BASE_METHODS:
            return base
    return None
DEFAULT_N_CHAINS = 4
DEFAULT_SOTA_N_DRAWS = 4000
DEFAULT_THREADS = 1
DEFAULT_WARMUP = 1000
DEFAULT_PEER_MAX_EVALS = 0
DEFAULT_PEER_TIMEOUT_SECONDS = 300.0
DEFAULT_BUDGET: dict[str, Any] = {
    "max_evaluations": 200_000,
    "max_seconds": 60.0,
    "n_chains": DEFAULT_N_CHAINS,
    "threads": DEFAULT_THREADS,
    "warmup": DEFAULT_WARMUP,
    "peer_max_evals": DEFAULT_PEER_MAX_EVALS,
    "peer_timeout_seconds": DEFAULT_PEER_TIMEOUT_SECONDS,
}
_COLLECTED_BUDGET_KEYS: tuple[str, ...] = (
    "max_evaluations",
    "max_seconds",
    "n_chains",
    "threads",
    "warmup",
    "peer_max_evals",
    "peer_timeout_seconds",
    "package_defaults",
    "nutpie_package_defaults",
    "block_split_ref",
)


def sota_bakeoff_budget(
    threads: int,
    *,
    max_evaluations: int = 0,
    max_seconds: float = 0.0,
    package_defaults: bool = True,
) -> dict[str, Any]:
    """Unconstrained SOTA bake-off schedule: native package defaults, metered calls, no mid-run kills.

    Setting `max_evaluations=0`, `max_seconds=0.0`, and `package_defaults=True` runs Cascade on its
    default `4 x 1,000` uncapped schedule and every external peer on its own built-in package
    defaults while passively metering exact evaluation counts and wall time.
    """
    out: dict[str, Any] = {
        **DEFAULT_BUDGET,
        "threads": threads,
        "max_evaluations": max_evaluations,
        "max_seconds": max_seconds,
        "peer_max_evals": 0,
        "peer_timeout_seconds": max_seconds,
    }
    if package_defaults:
        out["package_defaults"] = True
    return out


# ---------------------------------------------------------------------------
# Colab session commands (stop by name only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColabSession:
    """Argv builders for one named Colab session. Never stops other sessions."""

    name: str
    config: Path | None = None
    binary: Path = DEFAULT_COLAB_BIN

    def __post_init__(self) -> None:
        if not self.name or self.name.startswith("-") or any(c.isspace() for c in self.name):
            raise ValueError(f"invalid Colab session name {self.name!r}")

    def _base(self) -> list[str]:
        return [str(self.binary)] + (["--config", str(self.config)] if self.config else [])

    def new_cmd(self, *, high_mem: bool = True) -> list[str]:
        return self._base() + ["new", "-s", self.name] + (["--high-mem"] if high_mem else [])

    def exec_cmd(self, file: Path | str, *, timeout: float = 900.0) -> list[str]:
        return self._base() + ["exec", "-s", self.name, "--timeout", f"{float(timeout):g}", "-f", str(file)]

    def upload_cmd(self, local: Path | str, remote: str) -> list[str]:
        return self._base() + ["upload", "-s", self.name, str(local), remote]

    def download_cmd(self, remote: str, local: Path | str) -> list[str]:
        return self._base() + ["download", "-s", self.name, remote, str(local)]

    def stop_cmd(self) -> list[str]:
        cmd = self._base() + ["stop", "-s", self.name]
        assert "--all" not in cmd
        return cmd


def stop_session_cmd(session: str, *, config: Path | str | None = None, binary: Path | str = DEFAULT_COLAB_BIN) -> list[str]:
    """`colab [--config C] stop -s <session>`; the only stop command this module builds."""
    return ColabSession(session, Path(config) if config else None, Path(binary)).stop_cmd()


_COLAB_BLOCK_RE = re.compile(
    r"(Outcome\.DENYLISTED|\bDENYLISTED\b|\"outcome\"\s*:\s*5|\boutcome:\s*5\b|\bHTTP\s*(?:503|412)\b|\bstatus(?:_code)?[=:\s]+(?:503|412)\b)",
    re.IGNORECASE,
)


class ColabAssignmentBlockedError(RuntimeError):
    """Raised when Colab rejects VM assignment (503/412/DENYLISTED); callers must not tight-loop retry."""


def run_cmd(
    cmd: Sequence[str],
    *,
    timeout: float | None = None,
    check: bool = True,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if "--all" in cmd:
        raise ValueError("refusing to run a Colab command with --all")
    run_env = dict(os.environ if env is None else env)
    # Prevent colab-cli internal retry storms on HTTP 503/412, which trigger
    # account-level Outcome.DENYLISTED (outcome: 5) bans.
    run_env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
    proc = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, check=False, env=run_env)
    if proc.returncode != 0:
        combined = f"{proc.stderr}\n{proc.stdout}"
        if "new" in cmd and _COLAB_BLOCK_RE.search(combined):
            raise ColabAssignmentBlockedError(
                f"Colab VM assignment blocked ({cmd!r}); stop and do not retry in a loop: {combined.strip()[-400:]}"
            )
        if check:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    return proc


# ---------------------------------------------------------------------------
# Plan / shard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    cell_id: str
    block: int
    case_id: str
    seed: int
    method: str
    order: int  # position of the method inside its block (Latin-square rotation)

    def to_json(self) -> dict[str, Any]:
        return {"cell_id": self.cell_id, "block": self.block, "case_id": self.case_id, "seed": self.seed, "method": self.method, "order": self.order}


def latin_square_orders(n_methods: int, n_blocks: int) -> list[list[int]]:
    """Method order per block: cyclic Latin-square rows, so each method holds each slot equally."""
    if n_methods < 1:
        raise ValueError("need at least one method")
    return [[(b + j) % n_methods for j in range(n_methods)] for b in range(n_blocks)]


def make_plan(
    case_ids: Sequence[str],
    methods: Sequence[str],
    *,
    n_seeds: int | None = None,
    n_draws: int | None = None,
    n_shards: int = 1,
    base_seed: int = 0,
    backend: str = "mirror",
    budget: Mapping[str, Any] | None = None,
    n_null: int = 200,
    sandbox: str = "strict",
    split: str | None = None,
    block_split_ref: bool = False,
    session_id: str | None = None,
    pack_dir: Path | str | None = None,
    release_batch_id: str | None = None,
    numenomics_git_sha: str | None = None,
    balanced_peer_order: bool = True,
) -> dict[str, Any]:
    """Deterministic plan: blocks `(case, seed)` x methods in Latin-square order, sharded by block.

    The plan covers exactly one split. With `split=None` it is inferred from `case_ids` (which
    must then all belong to one split); with `split` given, empty `case_ids` means every case of
    that split. `budget` gets explicit `n_chains` / `threads` (defaults 4 / 1) so every cell of the
    plan, and every peer, runs under the same numbers.

    Private holdout packs are strictly opt-in: when `pack_dir` is provided or a `private_*` split /
    `priv_*` case is requested with `APIN_PRIVATE_HOLDOUT_DIR` set, the pack is loaded and validated
    fail-closed without ever pooling primary and salted splits or mixing public and private targets.
    `plan_id` is computed from `manifest_sha256` (never from the local filesystem `pack_dir`).
    """
    if len(set(methods)) != len(methods) or not methods:
        raise ValueError("methods must be non-empty and unique")
    defaults = (budget or {}).get("package_defaults")
    if n_seeds is None:
        n_seeds = 8 if defaults else 1
    if n_draws is None:
        n_draws = DEFAULT_SOTA_N_DRAWS if defaults else 1000
    if n_seeds < 1 or n_shards < 1:
        raise ValueError("n_seeds and n_shards must be >= 1")
    private_pack_hash_meta: dict[str, Any] | None = None
    private_pack_dir_str: str | None = None
    wants_private = (
        pack_dir is not None
        or (isinstance(split, str) and split.startswith("private_"))
        or any(str(c).startswith("priv_") for c in case_ids)
    )
    if wants_private:
        from .private_pack import PrivatePackError, load_private_pack

        pack = load_private_pack(pack_dir)
        if pack is None:
            raise PrivatePackError(
                "private holdout split/cases requested but neither --pack-dir nor "
                "APIN_PRIVATE_HOLDOUT_DIR is configured"
            )
        if split is not None and not split.startswith("private_"):
            raise PrivatePackError(
                f"cannot combine --pack-dir with public split {split!r}; private and public splits never mix"
            )
        if any(not str(c).startswith("priv_") for c in case_ids):
            raise PrivatePackError(
                f"cannot mix public and private case_ids in one plan: {list(case_ids)}"
            )
        case_ids, split = pack.resolve_cases(case_ids, split)
        private_pack_hash_meta = {
            "pack_id": pack.pack_id,
            "pack_version": pack.pack_version,
            "manifest_sha256": pack.manifest_sha256,
            "salted": bool(pack.salted_split is not None and split == pack.salted_split),
        }
        private_pack_dir_str = str(pack.pack_dir)
    else:
        case_ids, split = resolve_split_cases(case_ids, split)
    bud = {**DEFAULT_BUDGET, **dict(budget or {})}
    is_pdb_split = bool(case_ids) and all(c in ALL_PDB_CASE_IDS for c in case_ids)
    is_private_split = private_pack_hash_meta is not None
    if (is_pdb_split or is_private_split) and backend == "mirror":
        backend = "broker"
    if block_split_ref or is_pdb_split or is_private_split:
        bud["block_split_ref"] = True
    if bud.get("package_defaults"):
        raw_bud = budget or {}
        eff_peer_to = max(0.0, float(raw_bud.get("peer_timeout_seconds") or raw_bud.get("max_seconds") or 0.0))
        bud.update(max_evaluations=0, peer_max_evals=0, max_seconds=0.0, peer_timeout_seconds=eff_peer_to)
    if int(bud["n_chains"]) < 1 or int(bud["threads"]) < 1:
        raise ValueError(f"budget n_chains and threads must be >= 1, got {bud['n_chains']} / {bud['threads']}")
    if int(bud["peer_max_evals"]) > 0:
        known_peers = set((*PEER_METHODS, *_TRACK1_PEERS, *_LEGACY_CPU_PEERS))
        uncapped = sorted(
            m
            for m in methods
            if ((_retry_base_method(m) or m) in known_peers) and ((_retry_base_method(m) or m) not in _CAPPED_PEERS)
        )
        if uncapped:
            raise ValueError(
                f"peer_max_evals cannot be enforced for {', '.join(uncapped)}. "
                "Use peer_max_evals=0 for fixed-draw peers or restrict peers to nutpie and walnutpie."
            )
    blocks = [(c, int(base_seed) + s) for s in range(int(n_seeds)) for c in case_ids]
    cells: list[Cell] = []
    if balanced_peer_order and len(methods) > 1:
        from .thermal_telemetry import balanced_peer_order as _balanced_peer_order

        case_idx_map = {c: idx for idx, c in enumerate(case_ids)}
        method_idx_map = {m: idx for idx, m in enumerate(methods)}
        for bi, (cid, seed) in enumerate(blocks):
            for pos, m in _balanced_peer_order(methods, case_idx_map[cid], seed):
                mi = method_idx_map[m]
                cells.append(Cell(f"b{bi:04d}-m{mi}", bi, cid, seed, m, pos))
    else:
        orders = latin_square_orders(len(methods), len(blocks))
        for bi, ((cid, seed), order) in enumerate(zip(blocks, orders, strict=True)):
            for pos, mi in enumerate(order):
                m = methods[mi]
                cells.append(Cell(f"b{bi:04d}-m{mi}", bi, cid, seed, m, pos))
    body: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "split": split,
        "case_ids": list(case_ids),
        "methods": list(methods),
        "n_seeds": int(n_seeds),
        "n_draws": int(n_draws),
        "n_shards": int(n_shards),
        "base_seed": int(base_seed),
        "backend": backend,
        "sandbox": sandbox,
        "budget": bud,
        "n_null": int(n_null),
        "cells": [c.to_json() for c in cells],
        "shards": {str(s): [b for b in range(len(blocks)) if b % n_shards == s] for s in range(n_shards)},
    }
    if private_pack_hash_meta is not None:
        # Hash ONLY portable manifest metadata (manifest_sha256, never local pack_dir) into plan_id.
        body["private_pack"] = dict(private_pack_hash_meta)
    if release_batch_id is not None:
        if not isinstance(release_batch_id, str) or not release_batch_id.strip():
            raise ValueError("release_batch_id must be a non-empty string when provided")
        body["release_batch_id"] = release_batch_id.strip()
    if numenomics_git_sha is not None:
        from .provenance import _normalize_git_sha

        body["numenomics_git_sha"] = _normalize_git_sha(numenomics_git_sha)
    body["plan_id"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    # Shared batch/session identifier across all shards of this plan; derived deterministically
    # from `plan_id` when omitted so `make_plan` remains reproducible unless overridden.
    body["session_id"] = str(session_id).strip() if session_id else f"plan-{body['plan_id']}"
    if private_pack_dir_str is not None:
        body["private_pack"]["pack_dir"] = private_pack_dir_str
    return body


def resolve_split_cases(case_ids: Sequence[str], split: str | None) -> tuple[tuple[str, ...], str]:
    """Validate a single-split case list (zero leakage); return `(case_ids, split)`."""
    from .bnn_suite import BNN_REFERENCED_CASE_IDS
    from .friends_targets import FRIENDS_CASE_IDS
    from .friends_v06 import FRIENDS_V06_CASE_IDS
    from .frontier_stan import FRONTIER_BY_SPLIT
    from .v08_suite import V08_HEADLINE_SPLITS
    from .v09_pymc_jax import V09_CASE_IDS, V09_PYMC_JAX_SPLIT

    legacy_cases_by_split: dict[str, tuple[str, ...]] = {
        **FRONTIER_BY_SPLIT,
        "applied": FRIENDS_CASE_IDS,
        "applied_v06": FRIENDS_V06_CASE_IDS,
        "applied_bnn": BNN_REFERENCED_CASE_IDS,
        V09_PYMC_JAX_SPLIT: V09_CASE_IDS,
        **PDB_SPLITS,
    }
    cases_by_split: dict[str, tuple[str, ...]] = {
        **legacy_cases_by_split,
        **V08_HEADLINE_SPLITS,
    }
    # Legacy cases infer their legacy split when split=None; promoted v0.8-only cases infer their v08 split.
    all_cases: dict[str, str] = {}
    for name, ids in legacy_cases_by_split.items():
        for cid in ids:
            all_cases[cid] = name
    for name, ids in V08_HEADLINE_SPLITS.items():
        for cid in ids:
            all_cases.setdefault(cid, name)

    cases = tuple(case_ids)
    dupes = sorted({c for c in cases if cases.count(c) > 1})
    if dupes:
        raise ValueError(f"duplicate case_ids in plan: {dupes}")
    unknown = [c for c in cases if c not in all_cases]
    if unknown:
        raise ValueError(f"unknown benchmark cases {unknown}")
    if split is None:
        if not cases:
            raise ValueError("case_ids is empty; pass a split or explicit case_ids")
        splits = sorted({all_cases[c] for c in cases})
        if len(splits) != 1:
            raise ValueError(f"mixed-split plan {splits}: different splits must never share a run (zero leakage)")
        return cases, splits[0]
    if split not in cases_by_split:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(cases_by_split)}")
    if not cases:
        return cases_by_split[split], split
    allowed = set(cases_by_split[split])
    foreign = [c for c in cases if c not in allowed]
    if foreign:
        raise ValueError(f"cases {foreign} are not in split {split!r} (they are {[all_cases[c] for c in foreign]})")
    return cases, split


def plan_for_split(split: str, methods: Sequence[str], **kw: Any) -> dict[str, Any]:
    """`make_plan` over every case of one split."""
    return make_plan((), methods, split=split, **kw)


def hardware_profile(threads: int) -> str:
    return "cpu-1" if int(threads) <= 1 else f"cpu-{int(threads)}"


def shard_cells(plan: Mapping[str, Any], shard: int) -> list[Cell]:
    blocks = set(plan["shards"][str(int(shard))])
    cells = [Cell(**c) for c in plan["cells"] if c["block"] in blocks]
    return sorted(cells, key=lambda c: (c.block, c.order))


def write_shard(plan: Mapping[str, Any], shard: int, out: Path | str) -> Path:
    """Shard file: the plan header plus only this shard's cells (what a worker uploads)."""
    p = Path(out)
    hdr = {k: v for k, v in plan.items() if k not in ("cells", "shards")}
    p.write_text(json.dumps({**hdr, "shard": int(shard), "cells": [c.to_json() for c in shard_cells(plan, shard)]}, indent=1) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# CPU pinning and calibration drift
# ---------------------------------------------------------------------------


def _parse_cpu_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def cpu_pairs(sys_cpu: Path | str = "/sys/devices/system/cpu", allowed: Sequence[int] | None = None) -> list[tuple[int, int | None]]:
    """`(worker_cpu, broker_cpu)` pairs, one per physical core, hyperthread siblings together.

    Without SMT the remaining CPUs are paired with each other; an odd one out gets `None`.
    """
    root = Path(sys_cpu)
    cpus = sorted(allowed if allowed is not None else (os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)))
    allowed_set = set(cpus)
    seen: set[int] = set()
    pairs: list[tuple[int, int | None]] = []
    singles: list[int] = []
    for cpu in cpus:
        if cpu in seen:
            continue
        f = root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        sib = [c for c in (_parse_cpu_list(f.read_text()) if f.is_file() else [cpu]) if c in allowed_set and c not in seen]
        if cpu not in sib:
            sib = [cpu, *sib]
        seen.update(sib)
        if len(sib) >= 2:
            pairs.append((sib[0], sib[1]))
        else:
            singles.append(cpu)
    for i in range(0, len(singles) - 1, 2):
        pairs.append((singles[i], singles[i + 1]))
    if len(singles) % 2:
        pairs.append((singles[-1], None))
    return pairs


_CALIBRATION_RUNTIME_PRIMED = False


def _prime_calibration_runtime() -> bool:
    """One-time SciPy/OpenBLAS import and single-threaded warm-up before calibration timing.

    Importing SciPy mid-shard (e.g. via ``RefereeCache.get``) loads SciPy's bundled
    OpenBLAS shared library and mutates in-process BLAS/glibc state, which can shift
    ``calibration_probe`` by >5% between ``before`` and ``after`` even on a flat-clock
    host. Priming SciPy once before the warm-up timer ensures both probes see identical
    loaded-library state.
    """
    global _CALIBRATION_RUNTIME_PRIMED
    if _CALIBRATION_RUNTIME_PRIMED:
        return False
    from contextlib import nullcontext

    try:
        import scipy.linalg
        import scipy.stats
    except ImportError:
        _CALIBRATION_RUNTIME_PRIMED = True
        return False

    try:
        from threadpoolctl import threadpool_limits

        tp_ctx: Any = threadpool_limits(limits=1)
    except Exception:
        tp_ctx = nullcontext()

    with tp_ctx:
        spd = np.eye(8, dtype=np.float64) * 2.0
        scipy.linalg.cholesky(spd, lower=True, check_finite=False)
        float(scipy.stats.norm.cdf(0.0))
    _CALIBRATION_RUNTIME_PRIMED = True
    return True


def calibration_probe(
    reps: int = 9,
    inner: int = 160,
    *,
    warmup_seconds: float = 1.2,
    cpu_id: int | None = None,
) -> float:
    """Minimum seconds over `reps` of a fixed single-threaded workload (~60 ms), after warm-up.

    Pins execution to `cpu_id` (or the first active physical core from `cpu_pairs()`),
    primes SciPy/OpenBLAS once before timing, caps BLAS/OpenMP threadpools to 1 thread
    (via `threadpoolctl` when available), and runs a ~1.2 s warmup loop before recording
    timings so cold P-state wakeups or mid-shard OpenBLAS loads do not trigger spurious
    >5% drift quarantines on `shard_000`.
    """
    from contextlib import nullcontext

    target_cpu: int | None = int(cpu_id) if cpu_id is not None else None
    if target_cpu is None and hasattr(os, "sched_getaffinity"):
        pairs = cpu_pairs()
        if pairs:
            target_cpu = int(pairs[0][0])
    pin_ctx = pinned_to([target_cpu]) if target_cpu is not None else nullcontext()

    with pin_ctx:
        _prime_calibration_runtime()
        try:
            from threadpoolctl import threadpool_limits

            tp_ctx: Any = threadpool_limits(limits=1)
        except Exception:
            tp_ctx = nullcontext()

        with tp_ctx:
            rng = np.random.default_rng(1234)
            a = rng.standard_normal((160, 160))
            spd = a @ a.T + 160 * np.eye(160)
            x = rng.standard_normal(1_000_000)

            def _once() -> float:
                t0 = time.perf_counter()
                for _ in range(int(inner)):
                    np.linalg.cholesky(spd)
                float(np.sum(np.log1p(np.exp(-np.abs(x)))))
                return time.perf_counter() - t0

            warm_s = max(0.0, float(warmup_seconds)) if math.isfinite(float(warmup_seconds)) else 0.0
            warm_deadline = time.perf_counter() + warm_s
            _once()
            _once()
            while time.perf_counter() < warm_deadline:
                _once()
            return float(min(_once() for _ in range(int(reps))))


def calibration_drift(before: float, after: float) -> float:
    if not (before > 0 and math.isfinite(before) and math.isfinite(after)):
        return math.inf
    return abs(after / before - 1.0)


# ---------------------------------------------------------------------------
# Bench bundles and scoring (public bench salt: reproducible, not sealed)
# ---------------------------------------------------------------------------


def bench_salt(plan_id: str) -> str:
    return hashlib.sha256(f"apin-bench-salt:{plan_id}".encode()).hexdigest()


def bench_secret(plan_id: str) -> Any:
    from .referee_v2 import RefereeSecret

    return RefereeSecret(hashlib.sha256(f"apin-bench-referee:{plan_id}".encode()).digest())


def _uses_block_references(plan):
    budget = plan.get("budget", {})
    return bool(plan.get("block_split_ref") or budget.get("package_defaults") or budget.get("block_split_ref"))


def _load_verified_private_pack(plan: Mapping[str, Any]) -> Any:
    """Load the external private pack for ``plan`` and enforce ``manifest_sha256`` parity."""
    from .private_pack import PrivatePackError, load_private_pack

    raw_meta = plan.get("private_pack") if isinstance(plan, Mapping) else None
    pdir = raw_meta.get("pack_dir") if isinstance(raw_meta, Mapping) else None
    pack = load_private_pack(pdir)
    if pack is None:
        raise PrivatePackError(
            "private holdout target requires --pack-dir or APIN_PRIVATE_HOLDOUT_DIR"
        )
    expected_sha = raw_meta.get("manifest_sha256") if isinstance(raw_meta, Mapping) else None
    if expected_sha is not None and pack.manifest_sha256 != expected_sha:
        raise PrivatePackError(
            f"private pack manifest_sha256 mismatch: plan expects {expected_sha!r}, "
            f"worker loaded {pack.manifest_sha256!r} from {pack.pack_dir}"
        )
    return pack


def _resolve_stan_target(case_id: str, plan: Mapping[str, Any] | None = None) -> Any:
    """Return constrained Stan target metadata (`PosteriorDBTarget` or `PrivateHoldoutPosteriorTarget`), else None."""
    if case_id in ALL_PDB_CASE_IDS:
        return get_posteriordb_target(case_id)
    if case_id.startswith("priv_"):
        pack = _load_verified_private_pack(plan or {})
        return pack.get_target(case_id).load_reference_target()
    return None


class RefereeCache:
    """One exact Referee v2 per case (null calibration is the expensive part)."""

    def __init__(self, plan: Mapping[str, Any], *, n_null: int | None = None) -> None:
        self.plan = plan
        self.n_null = int(plan["n_null"] if n_null is None else n_null)
        self._refs: dict[str, Any] = {}
        self._private_pack: Any = None
        self._private_targets: dict[str, Any] = {}

    def _get_private_pack(self) -> Any:
        if self._private_pack is None:
            self._private_pack = _load_verified_private_pack(self.plan)
        return self._private_pack

    def _get_private_target(self, case_id: str) -> Any:
        if case_id not in self._private_targets:
            pack = self._get_private_pack()
            self._private_targets[case_id] = pack.get_target(case_id).load_reference_target()
        return self._private_targets[case_id]

    def get(self, case_id: str) -> Any:
        if case_id not in self._refs:
            from .friends_targets import has_reference_pool, is_friends_case, load_or_bootstrap_friends_referee

            if case_id.startswith("priv_"):
                self._refs[case_id] = self._get_private_target(case_id).referee(
                    int(self.plan["n_draws"]), bench_secret(self.plan["plan_id"]), self.n_null,
                )
            elif case_id in ALL_PDB_CASE_IDS:
                self._refs[case_id] = get_posteriordb_target(case_id).referee(
                    int(self.plan["n_draws"]), bench_secret(self.plan["plan_id"]), self.n_null,
                )
            elif case_id.startswith("v09_"):
                from .v09_pymc_jax import load_v09_referee

                self._refs[case_id] = load_v09_referee(
                    case_id,
                    int(self.plan["n_draws"]),
                    bench_secret(self.plan["plan_id"]),
                    seed=17,
                    n_null=self.n_null,
                    ref_dir=self.plan.get("v09_ref_dir"),
                    shared_reference=not _uses_block_references(self.plan),
                )
            elif is_friends_case(case_id) or has_reference_pool(case_id):
                self._refs[case_id] = load_or_bootstrap_friends_referee(
                    case_id,
                    int(self.plan["n_draws"]),
                    bench_secret(self.plan["plan_id"]),
                    seed=17,
                    n_null=self.n_null,
                    ref_dir=self.plan.get("friends_ref_dir"),
                    shared_reference=not _uses_block_references(self.plan),
                )
            else:
                from .frontier_stan import _canonical_target
                from .referee_v2 import build_exact_referee

                self._refs[case_id] = build_exact_referee(
                    case_id, _canonical_target(case_id), int(self.plan["n_draws"]), bench_secret(self.plan["plan_id"]),
                    seed=17, n_null=self.n_null, shared_reference=not _uses_block_references(self.plan),
                )
        return self._refs[case_id]

    def block_references(self, cid):
        from .friends_targets import get_friends_target, has_reference_pool, is_friends_case, load_friends_reference_pool
        from .frontier_stan import _canonical_target

        ref = self.get(cid)
        n = self.plan["n_seeds"]
        if cid.startswith("priv_"):
            return self._get_private_target(cid).block_references(ref, n)
        if cid in ALL_PDB_CASE_IDS:
            return get_posteriordb_target(cid).block_references(ref, n)
        if cid.startswith("v09_"):
            from .v09_pymc_jax import load_v09_reference_pool

            pool = load_v09_reference_pool(cid, ref_dir=self.plan.get("v09_ref_dir"))
            if pool is None:
                raise FileNotFoundError(
                    f"{cid}: no v09_pymc_jax reference pool found (set APIN_V09_REF_DIR or plan['v09_ref_dir'])"
                )
            return ref.block_references(n, pool_b=pool["pool_b"])
        if has_reference_pool(cid):
            pool = load_friends_reference_pool(cid, ref_dir=self.plan.get("friends_ref_dir"))
            return ref.block_references(n, pool_b=pool["pool_b"])
        target = get_friends_target(cid) if is_friends_case(cid) else _canonical_target(cid)
        return ref.block_references(n, secret=bench_secret(self.plan["plan_id"]), sample_exact=target.sample_exact)


MethodRunner = Callable[[Cell, Mapping[str, Any], Path, tuple[int, int | None]], dict[str, Any]]


_NON_APPLICABLE_STATUSES = frozenset(("unavailable", "unsupported"))


def _unavailable(exc: BaseException) -> dict[str, Any]:
    return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:500]}


@dataclass(frozen=True)
class V09Bundle:
    """Lightweight Track 1 `v09_pymc_jax` bundle (zero `.stan` file / zero BridgeStan `.so`)."""

    case_id: str
    out_dir: Path
    data_file: Path
    num_data_file: Path
    num_file: Path
    dim: int
    constrained_dim: int
    param_names: tuple[str, ...]

    def z_to_u(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)


def _json_data_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    return _json_default(o)


def _materialize_v09_bundle(case_id: str, out_dir: Path) -> V09Bundle:
    from .v09_pymc_jax import get_v09_spec
    from .v09_pymc_jax_data import num_data_for_case

    spec = get_v09_spec(case_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = spec.load_data()
    data_file = out / "data.json"
    data_file.write_text(json.dumps(data, default=_json_data_default), encoding="utf-8")
    num_data = num_data_for_case(case_id, data)
    num_data_file = out / "num_data.json"
    num_data_file.write_text(json.dumps(num_data, default=_json_data_default), encoding="utf-8")
    return V09Bundle(
        case_id=case_id,
        out_dir=out,
        data_file=data_file,
        num_data_file=num_data_file,
        num_file=spec.num_file,
        dim=spec.unconstrained_dim,
        constrained_dim=spec.constrained_dim,
        param_names=spec.param_names,
    )


def run_method_cell(cell: Cell, plan: Mapping[str, Any], bundle_dir: Path, cpus: tuple[int, int | None]) -> dict[str, Any]:
    """Run one method on one bundle. Returns `status`, `draws` (z space, `(C, N, D)`), timings, counts."""
    n = int(plan["n_draws"])
    budget = plan["budget"]
    stan_file, data_file = bundle_dir / "model.stan", bundle_dir / "data.json"
    m = cell.method
    if m.startswith("submission:"):
        # Submissions always run in a scrubbed subprocess: no host secrets, pinned threads.
        from harness.verify_driver import run_local_scrubbed
        from harness.verify_runner import read_run

        out = Path(tempfile.mkdtemp(prefix="apin-cell-"))
        man = run_local_scrubbed(
            bundle_dir,
            Path(dict(plan.get("submission_paths") or {}).get(m, m.split(":", 1)[1])),
            out,
            case_id=cell.case_id,
            seed=cell.seed,
            n_draws=n,
            max_evals=int(budget["max_evaluations"]),
            max_seconds=float(budget["max_seconds"]),
            backend=str(plan.get("backend", "mirror")),
            n_chains=int(budget.get("n_chains", 1)),
            worker_cpu=cpus[0],
            broker_cpu=cpus[1],
            sandbox=str(plan.get("sandbox", "strict")),
        )
        _, draws, lw = read_run(out)
        return {
            "status": man["status"],
            "draws": draws,
            "log_weights": lw,
            "abstain": man["abstained"],
            "abstain_reason": man["abstain_reason"],
            "wall_seconds": man["wall_seconds"],
            "evals": sum(int(v) for k, v in man["oracle_counts"].items() if k in ("n_density", "n_grad")),
            "error": man["error"],
        }
    cb = CellBudget.from_plan(plan, cell, cpus)
    if m.startswith("native:"):
        from .broker import run_native_executable_via_broker

        exe = Path(m.split(":", 1)[1])
        try:
            real_so, _ = _precompiled_real_so(stan_file)  # STAN_THREADS=true: safe for the broker
            r = run_native_executable_via_broker(
                exe,
                extra_args=("{fd}", "{dim}"),
                so_path=real_so,
                data_path=data_file,
                workers=1,
                max_draws=cb.draws_per_chain,
                max_evaluations=cb.max_evals,
                max_seconds=cb.max_seconds,
                seed=cb.seed,
                strict_sandbox=False,
                protocol_v2=True,
                n_chains=cb.n_chains,
                worker_cpu=cpus[0],
                broker_cpu=cpus[1],
            )
            return {
                "status": r.status,
                "draws": r.draws_chains,
                "log_weights": r.log_weights,
                "wall_seconds": r.wall_seconds,
                "evals": int(r.n_density + r.n_grad),
                "error": r.error,
                "abstain": r.abstained,
                "abstain_reason": r.abstain_reason,
            }
        except (ImportError, ModuleNotFoundError) as exc:
            return _unavailable(exc)
        except Exception as exc:
            if type(exc).__name__.endswith("UnavailableError"):
                return _unavailable(exc)
            return {"status": "crash", "error": f"{type(exc).__name__}: {exc}"[:500]}
    if not is_peer_method(m):
        raise ValueError(
            f"unknown method {m!r}; expected submission:<path>, native:<path>, numenomics[:<worker>], "
            f"bridgestan:<worker>, or one of {sorted(set(PEER_METHODS) | set(_TRACK1_PEERS) | set(_LEGACY_CPU_PEERS))}"
        )
    try:
        with pinned_to(cb.cpus):
            out = _run_peer(m, cell, cb, stan_file, data_file, plan=plan)
    except (ImportError, ModuleNotFoundError) as exc:
        return _unavailable(exc)
    except Exception as exc:
        if type(exc).__name__.endswith("UnavailableError"):
            return _unavailable(exc)
        return {"status": "crash", "error": f"{type(exc).__name__}: {exc}"[:500]}
    if out.get("status") == "unavailable":
        return {"status": "unavailable", "error": str(out.get("error") or "")[:500]}
    out.setdefault("n_chains", cb.n_chains)
    out.setdefault("threads", cb.threads)
    return out


@dataclass(frozen=True)
class CellBudget:
    """The per-cell numbers every peer gets: same chains, same draws, same cores, same seed."""

    n_draws: int
    n_chains: int
    threads: int
    draws_per_chain: int
    max_evals: int
    max_seconds: float
    warmup: int
    seed: int
    cpus: tuple[int, ...]
    peer_max_evals: int = DEFAULT_PEER_MAX_EVALS
    peer_timeout_seconds: float = DEFAULT_PEER_TIMEOUT_SECONDS
    package_defaults: bool = False
    nutpie_package_defaults: bool = False
    numenomics_worker: str | None = None
    numenomics_config: str | None = None

    @classmethod
    def from_plan(cls, plan: Mapping[str, Any], cell: Cell, cpus: tuple[int, int | None]) -> "CellBudget":
        from .baselines.numenomics_adapter import pinned_cpus

        budget = plan["budget"]
        n = int(plan["n_draws"])
        n_chains = max(1, int(budget.get("n_chains", DEFAULT_N_CHAINS)))
        threads = max(1, int(budget.get("threads", DEFAULT_THREADS)))
        return cls(
            n_draws=n,
            n_chains=n_chains,
            threads=threads,
            draws_per_chain=max(2, n // n_chains),
            max_evals=int(budget["max_evaluations"]),
            max_seconds=float(budget["max_seconds"]),
            warmup=int(budget.get("warmup", DEFAULT_WARMUP)),
            seed=int(cell.seed) + 1,
            cpus=tuple(pinned_cpus(threads, first_cpu=cpus[0])),
            peer_max_evals=int(budget.get("peer_max_evals", DEFAULT_PEER_MAX_EVALS)),
            peer_timeout_seconds=float(budget.get("peer_timeout_seconds", DEFAULT_PEER_TIMEOUT_SECONDS)),
            package_defaults=bool(budget.get("package_defaults", False)),
            nutpie_package_defaults=bool(budget.get("nutpie_package_defaults", False)),
            numenomics_worker=budget.get("numenomics_worker"),
            numenomics_config=budget.get("numenomics_config"),
        )

    @property
    def hardware_profile(self) -> str:
        return hardware_profile(self.threads)


_NUMENOMICS_PREFIXES: tuple[str, ...] = (
    "numenomics:",
    "numenomics_whitebox:",
    "numenomics_blackbox:",
    "bridgestan:",
)
_NUMENOMICS_EXACT: frozenset[str] = frozenset({
    "numenomics",
    "numenomics_whitebox",
    "numenomics_blackbox",
})


def _is_numenomics_method(m: str) -> bool:
    return m in _NUMENOMICS_EXACT or m.startswith(_NUMENOMICS_PREFIXES)


def _numenomics_mode(m: str) -> bool | None:
    """Return True for explicit whitebox, False for explicit blackbox, None for env default."""
    base = m.split(":", 1)[0]
    if base == "numenomics_whitebox":
        return True
    if base == "numenomics_blackbox":
        return False
    return None


def is_peer_method(m: str) -> bool:
    return (
        m in PEER_METHODS
        or m in _TRACK1_PEERS
        or m in _LEGACY_CPU_PEERS
        or _retry_base_method(m) is not None
        or _is_numenomics_method(m)
    )


class pinned_to:
    """Context manager: pin this process (and children it spawns) to `cpus`, restore on exit."""

    def __init__(self, cpus: Sequence[int]) -> None:
        self.cpus = set(int(c) for c in cpus)
        self._saved: set[int] | None = None

    def __enter__(self) -> "pinned_to":
        if self.cpus and hasattr(os, "sched_setaffinity"):
            self._saved = set(os.sched_getaffinity(0))
            os.sched_setaffinity(0, self.cpus)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._saved is not None:
            os.sched_setaffinity(0, self._saved)


_COMPILE_CACHE: dict[tuple[str, str], tuple[Path, float]] = {}


def _shared_stan_cache_dir() -> Path | None:
    raw = os.environ.get("APIN_STAN_BUILD_CACHE")
    if raw is None:
        raw = os.environ.get("APIN_SHARED_STAN_CACHE")
    if raw is not None:
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in {"0", "false", "off", "none"}:
            return None
        d = Path(cleaned).expanduser().resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d
    # Keep unit tests hermetic unless a cache path is explicitly requested.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    d = (base / "apin" / "stan-build-cache").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stan_build_dir(stan_file: Path) -> Path:
    """Shared build cache, or the bundle's own directory when the cache is off."""
    return _shared_stan_cache_dir() or Path(stan_file).resolve().parent


def _build_stan_once(
    kind: str, stan_file: Path, stock: Path, build: Callable[[Path], Path]
) -> tuple[Path, float]:
    """Build one Stan program once per toolchain and host; `(artifact, build seconds)`.

    Every seed block has its own bundle dir but the same program (salts live in `data.json`), so the
    key is the program text plus the toolchain identity. `build(program)` runs under a lock because
    concurrent `make` runs share objects inside the toolchain tree.
    """
    import fcntl

    from .stan_toolchain import build_id

    src = Path(stan_file).read_bytes()
    key = (kind, hashlib.sha256(src).hexdigest()[:20], build_id(stock))
    hit = _COMPILE_CACHE.get(key)
    if hit is not None and hit[0].is_file():
        return hit
    root = _stan_build_dir(stan_file)
    stem = "_".join(key)
    program, meta_file = root / f"{stem}.stan", root / f"{stem}.meta.json"
    with (root / f"{kind}_make.lock").open("w", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else None
        if meta is None or not Path(meta["path"]).is_file():
            program.write_bytes(src)
            t0 = time.perf_counter()
            artifact = build(program)
            meta = {"path": str(artifact), "compile_s": time.perf_counter() - t0}
            meta_file.write_text(json.dumps(meta), encoding="utf-8")
    _COMPILE_CACHE[key] = (Path(meta["path"]), float(meta["compile_s"]))
    return _COMPILE_CACHE[key]


def _precompiled_real_so(stan_file: Path) -> tuple[Path, float]:
    """Tuned BridgeStan model `.so` (STAN_THREADS=true); `(path, build seconds)`."""
    import bridgestan

    from .baselines._meter import compile_real_model

    return _build_stan_once("bridgestan", stan_file, Path(bridgestan.compile.get_bridgestan_path()), compile_real_model)


def _precompiled_cmdstan(stan_file: Path, *, stan_threads: bool) -> tuple[Path, float]:
    """Tuned CmdStan executable, built outside the timed window; `(path, build seconds)`."""
    from .baselines.cmdstan import CmdStanUnavailableError, discover_cmdstan_path, run_process_group
    from .stan_toolchain import tuned_tree

    stock = discover_cmdstan_path()
    if stock is None:
        raise CmdStanUnavailableError("CmdStan not found; install an official release (`install_cmdstan`) or set `$CMDSTAN`.")

    def make(program: Path) -> Path:
        exe = program.with_suffix("")
        res = run_process_group(
            ["make", "-C", str(tuned_tree(stock)), str(exe)] + (["STAN_THREADS=true"] if stan_threads else []), timeout=1200
        )
        if res.returncode != 0 or not exe.is_file():
            raise RuntimeError(f"CmdStan build failed: {res.stderr[-800:]}")
        return exe

    return _build_stan_once("cmdstan_threads" if stan_threads else "cmdstan", stan_file, stock, make)


def _configure_jax_threads(threads: int, n_chains: int | None = None) -> None:
    """Force CPU backend & configure XLA CPU host devices before JAX initializes on CPU lanes.

    On `cpu-N` (`threads > 1`), expose `min(n_chains, threads)` (or `threads` when `n_chains` is
    unspecified) XLA host devices so `pmap` / `chain_method="parallel"` execute independent chains
    across physical cores without lockstep tree-depth padding or `threads x threads` BLAS/Eigen
    oversubscription.
    """
    from .baselines._jax_lane import configure_jax_cpu_env

    configure_jax_cpu_env(threads=threads, n_chains=n_chains)


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate an isolated peer subprocess and its entire process group."""
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()
    else:
        proc.kill()
    try:
        proc.communicate(timeout=5.0)
    except Exception:
        proc.wait()


def _exec_inproc_peer_request(req: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one library-backed peer (`nutpie`, `walnutpie`, `pymc_nutpie`, `stanli`, `numpyro`, `blackjax_*`) inside the child."""
    m = str(req["method"])
    case_id = str(req["case_id"])
    cell_seed = int(req["cell_seed"])
    raw_stan = req.get("stan_file")
    stan_file = Path(raw_stan) if raw_stan else None
    raw_data = req.get("data_file")
    data_file = Path(raw_data) if raw_data else None
    raw_so = req.get("real_so")
    real_so = Path(raw_so) if raw_so else None
    n_draws = int(req["n_draws"])
    n_chains = int(req["n_chains"])
    threads = int(req["threads"])
    draws_per_chain = int(req["draws_per_chain"])
    warmup = int(req["warmup"])
    seed = int(req["seed"])
    peer_max_evals = int(req["peer_max_evals"])
    package_defaults = bool(req.get("package_defaults", False))
    req_target_accept = float(req["target_accept"]) if req.get("target_accept") is not None else None
    req_max_treedepth = int(req["max_treedepth"]) if req.get("max_treedepth") is not None else None
    req_init_radius = float(req["init_radius"]) if req.get("init_radius") is not None else None

    if m in ("pymc_nutpie", "pymc_nutpie_low_rank"):
        from .baselines.nutpie_adapter import run_pymc_nutpie

        data = json.loads(data_file.read_text(encoding="utf-8")) if (data_file is not None and data_file.is_file()) else None
        use_nutpie_defaults = bool(req.get("nutpie_package_defaults", False))
        return run_pymc_nutpie(
            case_id=case_id,
            data=data,
            chains=None if use_nutpie_defaults else n_chains,
            tune=None if use_nutpie_defaults else warmup,
            draws=None if use_nutpie_defaults else draws_per_chain,
            seed=seed,
            run_id=cell_seed,
            cpu_cores_pinned=threads,
            low_rank=(m == "pymc_nutpie_low_rank"),
            target_accept=req_target_accept,
            maxdepth=req_max_treedepth,
            init_radius=req_init_radius,
        )

    if m in _CAPPED_PEERS:
        from .baselines import nutpie_adapter, walnutpie_adapter

        is_nutpie_family = m in ("nutpie", "nutpie_low_rank")
        fn = nutpie_adapter.run_nutpie_metered_stan if is_nutpie_family else walnutpie_adapter.run_walnutpie_metered_stan
        if is_nutpie_family:
            # Match the standard practitioner schedule (4 x (1,000 warmup + 1,000 draws))
            # across nutpie, CmdStan, Stanli, and NumPyro; nutpie's upstream default is
            # 6 x (400 + 1,000), which is only used if `nutpie_package_defaults=True`.
            use_nutpie_defaults = bool(req.get("nutpie_package_defaults", False))
            peer_chains = None if use_nutpie_defaults else n_chains
            peer_draws = None if use_nutpie_defaults else draws_per_chain
            peer_tune = None if use_nutpie_defaults else warmup
        else:
            # WALNUTS matches n_chains x draws_per_chain post-warmup while keeping its native
            # adaptive warmup (50..1,000) under `package_defaults=True`.
            peer_chains = n_chains
            peer_draws = draws_per_chain
            peer_tune = None if package_defaults else warmup
        extra_call_kw: dict[str, Any] = {}
        if is_nutpie_family:
            extra_call_kw.update(
                low_rank=(m == "nutpie_low_rank"),
                target_accept=req_target_accept,
                maxdepth=req_max_treedepth,
                init_radius=req_init_radius,
            )
        r = fn(
            case_id=case_id,
            stan_file=stan_file,
            data_file=data_file,
            real_so=real_so,
            max_evals=peer_max_evals,
            chains=peer_chains,
            draws=peer_draws,
            tune=peer_tune,
            seed=seed,
            run_id=cell_seed,
            cpu_cores_pinned=threads,
            **extra_call_kw,
        )
        from .baselines._meter import total_metered_evals

        sub = r.submission
        grad_evals = int(r.oracle_counts.get("log_density_gradient", 0))
        density_evals = int(r.oracle_counts.get("log_density", 0))
        hvp_evals = int(r.oracle_counts.get("log_density_hvp", 0))
        hessian_evals = int(r.oracle_counts.get("log_density_hessian", 0))
        evals = total_metered_evals(r.oracle_counts)
        out_peer: dict[str, Any] = {
            "status": sub.status,
            "draws": r.draws_chains,
            **_phase_costs(r),
            "setup_compile_seconds": float(r.compile_seconds),
            "wall_seconds": sub.wall_seconds,
            "evals": evals,
            "grad_evals": grad_evals,
            "density_evals": density_evals,
            "divergences": int(r.divergences) if getattr(r, "divergences", None) is not None else None,
            "evals_source": "meter",
            "error": sub.error,
        }
        if getattr(r, "max_treedepth_hits", None) is not None:
            out_peer["max_treedepth_hits"] = int(r.max_treedepth_hits)
        if getattr(r, "max_treedepth_pct", None) is not None:
            out_peer["max_treedepth_pct"] = float(r.max_treedepth_pct)
        if hvp_evals > 0:
            out_peer["hvp_evals"] = hvp_evals
        if hessian_evals > 0:
            out_peer["hessian_evals"] = hessian_evals
        if r.draws_chains is not None and np.asarray(r.draws_chains).ndim == 3:
            out_peer["n_chains"] = int(np.asarray(r.draws_chains).shape[0])
            if bool(req.get("is_stan_target")) or case_id in ALL_PDB_CASE_IDS or case_id.startswith("priv_"):
                out_peer["trace_names"] = list(r.param_names)
        return out_peer

    if m == "stanli":
        from .baselines.stanli import run_stanli_baseline

        is_stan_target = bool(req.get("is_stan_target")) or case_id in ALL_PDB_CASE_IDS or case_id.startswith("priv_")
        req_param_names = req.get("param_names")
        if req_param_names is not None:
            param_names: tuple[str, ...] | None = tuple(str(n) for n in req_param_names)
        elif is_stan_target:
            stan_t = _resolve_stan_target(case_id, req.get("plan_private_pack_ctx"))
            param_names = stan_t.param_names if stan_t is not None else None
        else:
            param_names = None
        sub, metrics = run_stanli_baseline(
            case_id=case_id,
            stan_file=stan_file,
            data_file=data_file,
            param_names=param_names,
            run_id=cell_seed,
            method_id=m,
            chains=4 if package_defaults else n_chains,
            warmup=1000 if package_defaults else warmup,
            samples=1000 if package_defaults else draws_per_chain,
            seed=seed,
            timing_policy="warm",
            cpu_cores_pinned=threads,
        )
        return {
            "status": sub.status,
            "draws": None if sub.draws is None else sub.draws.reshape(metrics.n_chains, -1, sub.draws.shape[-1]),
            "constrained": bool(is_stan_target),
            "wall_seconds": sub.wall_seconds,
            "compile_seconds": metrics.compile_seconds,
            "total_seconds": metrics.total_seconds,
            **_phase_costs(metrics),
            "evals": metrics.total_evals,
            "grad_evals": metrics.total_evals,
            "density_evals": 0,
            "divergences": metrics.divergences,
            "evals_source": "sampler_steps",
            "error": sub.error,
            **(
                {"max_treedepth_hits": int(metrics.max_treedepth_hits)}
                if getattr(metrics, "max_treedepth_hits", None) is not None
                else {}
            ),
            **(
                {"max_treedepth_pct": float(metrics.max_treedepth_pct)}
                if getattr(metrics, "max_treedepth_pct", None) is not None
                else {}
            ),
            **(
                {"max_rss_mb": float(metrics.max_rss_mb)}
                if getattr(metrics, "max_rss_mb", None) is not None
                else {}
            ),
        }

    if m in ("numpyro", "blackjax_smc", "blackjax_nuts"):
        try:
            _configure_jax_threads(threads, n_chains=n_chains)
        except TypeError:
            _configure_jax_threads(threads)
        from .baselines import _jax_lane

        is_v09 = case_id.startswith("v09_")
        data = json.loads(data_file.read_text(encoding="utf-8")) if (data_file is not None and data_file.is_file()) else {}
        constrain_draws_fn: Any | None = None
        if is_v09 and real_so is None:
            from .v09_pymc_jax import build_numpyro_model, get_v09_spec

            spec = get_v09_spec(case_id)
            if not data:
                data = spec.load_data()
            ref = None
            if m == "numpyro":
                from .baselines.numpyro_adapter import run_numpyro_nuts

                native_model = build_numpyro_model(case_id, data)
                r = run_numpyro_nuts(
                    case_id=case_id,
                    model=native_model,
                    dim=spec.constrained_dim,
                    num_warmup=warmup,
                    num_samples=draws_per_chain,
                    num_chains=n_chains,
                    seed=seed,
                    run_id=cell_seed,
                    cpu_cores_pinned=threads,
                    target_accept_prob=0.8 if req_target_accept is None else req_target_accept,
                    max_tree_depth=10 if req_max_treedepth is None else req_max_treedepth,
                    init_radius=2.0 if req_init_radius is None else req_init_radius,
                )
            else:
                u_target = _jax_lane.jax_bundle_logp(case_id, data)
                constrain_draws_fn = getattr(u_target, "constrain_fn", None)
                dim = int(getattr(u_target, "dim", spec.unconstrained_dim))
                if m == "blackjax_nuts":
                    from .baselines.blackjax_nuts_adapter import run_blackjax_nuts

                    r = run_blackjax_nuts(
                        case_id=case_id,
                        logp=u_target,
                        dim=dim,
                        reference_lp_grad=None,
                        num_warmup=None if package_defaults else warmup,
                        num_samples=draws_per_chain,
                        num_chains=n_chains,
                        seed=seed,
                        run_id=cell_seed,
                        cpu_cores_pinned=threads,
                        target_accept_prob=0.8 if req_target_accept is None else req_target_accept,
                        max_tree_depth=10 if req_max_treedepth is None else req_max_treedepth,
                        init_radius=2.0 if req_init_radius is None else req_init_radius,
                    )
                else:
                    from .baselines.blackjax_smc_adapter import run_blackjax_smc

                    smc_kw: dict[str, Any] = {
                        "case_id": case_id,
                        "logp": u_target,
                        "dim": dim,
                        "reference_lp_grad": None,
                        "seed": seed,
                        "run_id": cell_seed,
                        "cpu_cores_pinned": threads,
                    }
                    if not package_defaults:
                        smc_kw["num_chains"] = n_chains
                        smc_kw["n_particles"] = draws_per_chain
                    prior_spec_fn = getattr(_jax_lane, "jax_bundle_prior_spec", None)
                    if callable(prior_spec_fn):
                        prior_spec = prior_spec_fn(case_id, data)
                        if prior_spec is not None:
                            smc_kw["prior_spec"] = prior_spec
                    r = run_blackjax_smc(**smc_kw)
        else:
            import bridgestan

            assert real_so is not None and data_file is not None
            model = bridgestan.StanModel(str(real_so), str(data_file), warn=False)
            logp = _jax_lane.jax_bundle_logp(case_id, data)
            ref = _jax_lane.bridgestan_lp_grad(model)
            dim = int(model.param_unc_num())
            if m == "numpyro":
                from .baselines.numpyro_adapter import run_numpyro_nuts

                r = run_numpyro_nuts(
                    case_id=case_id,
                    logp=logp,
                    dim=dim,
                    reference_lp_grad=ref,
                    num_warmup=warmup,
                    num_samples=draws_per_chain,
                    num_chains=n_chains,
                    seed=seed,
                    run_id=cell_seed,
                    cpu_cores_pinned=threads,
                    target_accept_prob=0.8 if req_target_accept is None else req_target_accept,
                    max_tree_depth=10 if req_max_treedepth is None else req_max_treedepth,
                    init_radius=2.0 if req_init_radius is None else req_init_radius,
                )
            elif m == "blackjax_nuts":
                from .baselines.blackjax_nuts_adapter import run_blackjax_nuts

                r = run_blackjax_nuts(
                    case_id=case_id,
                    logp=logp,
                    dim=dim,
                    reference_lp_grad=ref,
                    num_warmup=None if package_defaults else warmup,
                    num_samples=draws_per_chain,
                    num_chains=n_chains,
                    seed=seed,
                    run_id=cell_seed,
                    cpu_cores_pinned=threads,
                    target_accept_prob=0.8 if req_target_accept is None else req_target_accept,
                    max_tree_depth=10 if req_max_treedepth is None else req_max_treedepth,
                    init_radius=2.0 if req_init_radius is None else req_init_radius,
                )
            else:
                from .baselines.blackjax_smc_adapter import run_blackjax_smc

                smc_kw = {
                    "case_id": case_id,
                    "logp": logp,
                    "dim": dim,
                    "reference_lp_grad": ref,
                    "seed": seed,
                    "run_id": cell_seed,
                    "cpu_cores_pinned": threads,
                }
                if not package_defaults:
                    smc_kw["num_chains"] = n_chains
                    smc_kw["n_particles"] = draws_per_chain
                prior_spec_fn = getattr(_jax_lane, "jax_bundle_prior_spec", None)
                if callable(prior_spec_fn):
                    prior_spec = prior_spec_fn(case_id, data)
                    if prior_spec is not None:
                        smc_kw["prior_spec"] = prior_spec
                r = run_blackjax_smc(**smc_kw)
        sub = r.submission
        draws_chains = r.draws_chains
        if draws_chains is not None and constrain_draws_fn is not None:
            arr_u = np.asarray(draws_chains, dtype=np.float64)
            c_sh = arr_u.shape[:-1]
            flat_u = arr_u.reshape(-1, arr_u.shape[-1])
            mapped_rows = [np.asarray(constrain_draws_fn(u_row)[0], dtype=np.float64) for u_row in flat_u]
            draws_chains = np.stack(mapped_rows, axis=0).reshape(*c_sh, -1)
        counts = sub.oracle_counts or {}
        grad_evals = int(counts.get("log_density_gradient", 0))
        density_evals = int(counts.get("log_density", 0))
        evals = grad_evals + density_evals
        proto_extra = dict(getattr(r.protocol, "extra", ()) or ())
        jax_diag: dict[str, Any] = {}
        jax_dev_cnt = getattr(r, "jax_device_count", None)
        jax_exec_mode = getattr(r, "jax_execution_mode", None)
        tempering_mode = getattr(r, "tempering_mode", None)
        if jax_dev_cnt is not None:
            jax_diag["jax_device_count"] = int(jax_dev_cnt)
        if jax_exec_mode is not None:
            jax_diag["jax_execution_mode"] = str(jax_exec_mode)
        if "jax_pmap_fallback" in proto_extra:
            jax_diag["jax_pmap_fallback"] = proto_extra["jax_pmap_fallback"] == "true"
        if tempering_mode is not None:
            jax_diag["tempering_mode"] = str(tempering_mode)
        out: dict[str, Any] = {
            "status": sub.status,
            "draws": draws_chains,
            **({"constrained": True} if (is_v09 and real_so is None) else {}),
            "log_weights": sub.log_weights,
            "incremental_weights": m == "blackjax_smc",
            "wall_seconds": sub.wall_seconds,
            "compile_seconds": float(r.timing.jit_s),
            "jit_seconds": float(r.timing.jit_s),
            "total_seconds": float(r.timing.jit_s + sub.wall_seconds),
            **_phase_costs(r),
            "evals": evals,
            "grad_evals": grad_evals,
            "density_evals": density_evals,
            "divergences": int(r.divergences) if getattr(r, "divergences", None) is not None else None,
            "error": sub.error,
        }
        if getattr(r, "max_treedepth_hits", None) is not None:
            out["max_treedepth_hits"] = int(r.max_treedepth_hits)
        if getattr(r, "max_treedepth_pct", None) is not None:
            out["max_treedepth_pct"] = float(r.max_treedepth_pct)
        if jax_dev_cnt is not None:
            out["jax_device_count"] = int(jax_dev_cnt)
        if jax_exec_mode is not None:
            out["jax_execution_mode"] = str(jax_exec_mode)
        if tempering_mode is not None:
            out["tempering_mode"] = str(tempering_mode)
        if jax_diag:
            out["diagnostics"] = jax_diag
        if evals > 0:
            # Independent-chain pmap / lax.map executes exact per-chain NUTS trees with no
            # masked SIMD lockstep padding across chains.
            out["evals_source"] = "sampler_steps"
        return out
    raise ValueError(f"unknown isolated peer method {m!r}")


def _run_peer_cell_cli(req_file: Path, out_dir: Path) -> int:
    """Child entrypoint for `peer-cell`: execute request and write `result.json` (+ `.npy` arrays)."""
    from .rusage import current_process_max_rss_mb, valid_rss_mb

    req = json.loads(req_file.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw = _exec_inproc_peer_request(req)
    except (ImportError, ModuleNotFoundError) as exc:
        raw = _unavailable(exc)
    except Exception as exc:
        if type(exc).__name__.endswith("UnavailableError"):
            raw = _unavailable(exc)
        else:
            raw = {"status": "crash", "error": f"{type(exc).__name__}: {exc}"[:500]}

    proc_rss = current_process_max_rss_mb(include_children=True)
    prev_rss = valid_rss_mb(raw.get("max_rss_mb"))
    if proc_rss is not None:
        raw["max_rss_mb"] = max(proc_rss, prev_rss) if prev_rss is not None else proc_rss

    draws = raw.pop("draws", None)
    log_weights = raw.pop("log_weights", None)
    if draws is not None:
        np.save(out_dir / "draws.npy", np.asarray(draws, dtype=np.float64))
    if log_weights is not None:
        np.save(out_dir / "log_weights.npy", np.asarray(log_weights, dtype=np.float64))
    (out_dir / "result.json").write_bytes(dump_run(raw))
    return 0


def _run_isolated_inproc_peer(
    m: str,
    cell: Cell,
    cb: CellBudget,
    stan_file: Path | None,
    data_file: Path | None,
    real_so: Path | None,
    compile_s: float,
    *,
    cmd_override: Sequence[str] | None = None,
    stan_target: Any = None,
    plan_private_pack: Mapping[str, Any] | None = None,
    target_accept: float | None = None,
    max_treedepth: int | None = None,
    init_radius: float | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run an in-process baseline in a child process group so parent OS timeout kills stalled native code."""
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{py_path}" if py_path else str(repo_root)
    env["RAYON_NUM_THREADS"] = str(max(1, int(cb.threads)))
    env["STAN_NUM_THREADS"] = str(max(1, int(cb.threads)))
    # Multi-chain peers (nutpie, walnutpie, stanli, JAX) parallelize across chains; always keep
    # per-chain BLAS/OpenMP single-threaded to avoid N x nproc oversubscription on cpu-N.
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    if m in ("numpyro", "blackjax_smc", "blackjax_nuts"):
        from .baselines._jax_lane import configure_jax_cpu_env

        configure_jax_cpu_env(env, threads=cb.threads, n_chains=cb.n_chains)
    # JAX_COMPILATION_CACHE_DIR is strictly opt-in: propagate and create only when explicitly set.
    jax_cache_raw = (env.get("JAX_COMPILATION_CACHE_DIR") or "").strip()
    if jax_cache_raw:
        jax_cache_path = Path(jax_cache_raw).expanduser().resolve()
        env["JAX_COMPILATION_CACHE_DIR"] = str(jax_cache_path)
        try:
            jax_cache_path.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    else:
        env.pop("JAX_COMPILATION_CACHE_DIR", None)
    timeout_s = float(cb.peer_timeout_seconds)
    use_timeout = timeout_s > 0.0 and math.isfinite(timeout_s)

    with tempfile.TemporaryDirectory(prefix="apin_peer_") as tmp:
        tmp_dir = Path(tmp)
        req_file = tmp_dir / "request.json"
        out_dir = tmp_dir / "out"
        req_file.write_text(
            json.dumps(
                {
                    "method": m,
                    "case_id": cell.case_id,
                    "cell_seed": int(cell.seed),
                    "stan_file": str(Path(stan_file).resolve()) if stan_file is not None else None,
                    "data_file": str(Path(data_file).resolve()) if data_file is not None else None,
                    "real_so": str(Path(real_so).resolve()) if real_so is not None else None,
                    "n_draws": int(cb.n_draws),
                    "n_chains": int(cb.n_chains),
                    "threads": int(cb.threads),
                    "draws_per_chain": int(cb.draws_per_chain),
                    "warmup": int(cb.warmup),
                    "seed": int(cb.seed),
                    "peer_max_evals": int(cb.peer_max_evals),
                    "package_defaults": bool(cb.package_defaults),
                    "nutpie_package_defaults": bool(cb.nutpie_package_defaults),
                    "is_stan_target": bool(stan_target is not None or cell.case_id in ALL_PDB_CASE_IDS or cell.case_id.startswith("priv_")),
                    "param_names": list(stan_target.param_names) if stan_target is not None else None,
                    "plan_private_pack_ctx": {"private_pack": dict(plan_private_pack)} if plan_private_pack else None,
                    "target_accept": target_accept,
                    "max_treedepth": max_treedepth,
                    "init_radius": init_radius,
                }
            ),
            encoding="utf-8",
        )
        cmd = list(cmd_override) if cmd_override is not None else [
            sys.executable,
            "-m",
            "apin_eval.eval_orchestrator",
            "peer-cell",
            str(req_file),
            str(out_dir),
        ]
        t0 = time.perf_counter()
        eff_timeout_s = timeout_s if use_timeout else None
        if deadline is not None:
            rem_launch = deadline - float(clock())
            if rem_launch <= 0.0:
                return {
                    "status": "timeout",
                    "draws": None,
                    "wall_seconds": 0.0,
                    "compile_seconds": compile_s,
                    "total_seconds": float(compile_s),
                    "evals": 0,
                    "divergences": None,
                    "error": f"peer {m} deadline exhausted before subprocess launch",
                }
            eff_timeout_s = min(eff_timeout_s, rem_launch) if eff_timeout_s is not None else rem_launch
        from .rusage import valid_rss_mb, wait_popen_with_rusage

        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        wait_rss_mb: float | None = None
        try:
            stdout, stderr, returncode, wait_rss_mb = wait_popen_with_rusage(
                proc, timeout=eff_timeout_s, process_group=True
            )
        except subprocess.TimeoutExpired as exc:
            timeout_rss = valid_rss_mb(getattr(exc, "max_rss_mb", None))
            wall_s = time.perf_counter() - t0
            return {
                "status": "timeout",
                "draws": None,
                "wall_seconds": wall_s,
                "compile_seconds": compile_s,
                "total_seconds": float(compile_s) + wall_s,
                "evals": 0,
                "divergences": None,
                **({"max_rss_mb": timeout_rss} if timeout_rss is not None else {}),
                "error": f"peer {m} timed out after {(eff_timeout_s or timeout_s):.1f}s",
            }
        elapsed_s = time.perf_counter() - t0
        res_file = out_dir / "result.json"
        if not res_file.is_file():
            tail = ((stderr or "") + "\n" + (stdout or "")).strip()[-400:]
            return {
                "status": "crash",
                "draws": None,
                "wall_seconds": elapsed_s,
                "compile_seconds": compile_s,
                "evals": 0,
                "divergences": None,
                **({"max_rss_mb": wait_rss_mb} if wait_rss_mb is not None else {}),
                "error": f"peer subprocess exited with code {returncode}: {tail}",
            }
        out: dict[str, Any] = json.loads(res_file.read_text(encoding="utf-8"))
        child_rss = valid_rss_mb(out.get("max_rss_mb"))
        rss_candidates = [v for v in (child_rss, valid_rss_mb(wait_rss_mb)) if v is not None]
        if rss_candidates:
            out["max_rss_mb"] = max(rss_candidates)
        out["draws"] = np.load(out_dir / "draws.npy") if (out_dir / "draws.npy").is_file() else None
        if (out_dir / "log_weights.npy").is_file():
            out["log_weights"] = np.load(out_dir / "log_weights.npy")
        setup_compile_s = float(out.pop("setup_compile_seconds", 0.0) or 0.0)
        if out.get("compile_seconds") is None:
            out["compile_seconds"] = float(compile_s) + setup_compile_s
        wall_s = float(out.get("wall_seconds") or 0.0)
        if out.get("total_seconds") is None and out.get("status") not in _NON_APPLICABLE_STATUSES:
            # `wall_s` is strictly non-overlapping sampling wall time; `total = compile + wall`.
            out["total_seconds"] = float(out["compile_seconds"]) + wall_s
        if (eff_timeout_s is not None and max(elapsed_s, wall_s) > eff_timeout_s) or (
            deadline is not None and float(clock()) > deadline
        ):
            out["status"] = "timeout"
            out["draws"] = None
            out["divergences"] = None
            out["error"] = f"elapsed {max(elapsed_s, wall_s):.1f}s exceeded timeout {(eff_timeout_s or timeout_s):.1f}s"
        return out


def _file_sha256(path: Path | str | None) -> str | None:
    """Return lowercase SHA-256 hex digest for an existing regular file, else None."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_worker_binary(spec: str | Path | None) -> Path | None:
    """Resolve a numenomics/bridgestan method spec or binary path to a concrete file if present."""
    if not spec:
        return None
    raw = str(spec).strip()
    if not raw:
        return None
    if raw.startswith(_NUMENOMICS_PREFIXES):
        raw = raw.split(":", 1)[1].strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p.resolve()
    found = shutil.which(raw)
    return Path(found).resolve() if found else None


def _git_head_sha(repo_dir: Path) -> str | None:
    """Return HEAD commit SHA (suffixed `-dirty` if working tree has changes), or None."""
    if not repo_dir.is_dir():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = res.stdout.strip()
    if res.returncode != 0 or len(sha) < 7:
        return None
    try:
        st = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0 and st.stdout.strip():
            sha = f"{sha}-dirty"
    except (OSError, subprocess.SubprocessError):
        pass
    return sha


def _resolve_numenomics_git_sha(worker_path: Path | None = None) -> str | None:
    """Resolve the numenomics git commit SHA from env override, worker repo, or sibling repo."""
    for env_key in ("APIN_NUMENOMICS_GIT_SHA", "NUMENOMICS_GIT_SHA"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    apin_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    env_repo = (os.environ.get("NUMENOMICS_REPO") or "").strip()
    if env_repo:
        candidates.append(Path(env_repo))
    if worker_path is not None:
        wp = worker_path.resolve()
        for parent in wp.parents:
            if parent == apin_root:
                break
            if (parent / ".git").exists():
                candidates.append(parent)
                break
    sibling = apin_root.parent / "numenomics"
    candidates.append(sibling)
    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen or resolved == apin_root:
            continue
        seen.add(resolved)
        sha = _git_head_sha(resolved)
        if sha:
            return sha
    return None


def _extract_worker_provenance(
    methods: Sequence[str],
    budget: Mapping[str, Any] | None = None,
    *,
    rows: Sequence[Mapping[str, Any]] = (),
    shards: Sequence[Mapping[str, Any]] = (),
) -> tuple[str | None, str | None]:
    """Return (numenomics_git_sha, worker_sha256) from shard/row provenance or local worker/repo."""
    git_sha: str | None = None
    worker_sha: str | None = None
    for sr in shards:
        prov = sr.get("provenance") if isinstance(sr, Mapping) else None
        if isinstance(prov, Mapping):
            if git_sha is None and prov.get("numenomics_git_sha"):
                git_sha = str(prov["numenomics_git_sha"])
            if worker_sha is None and prov.get("worker_sha256"):
                worker_sha = str(prov["worker_sha256"])
    for r in rows:
        if git_sha is None and r.get("numenomics_git_sha"):
            git_sha = str(r["numenomics_git_sha"])
        if worker_sha is None and r.get("worker_sha256"):
            worker_sha = str(r["worker_sha256"])
    worker_path: Path | None = None
    for m in methods:
        if _is_numenomics_method(m):
            spec = m if ":" in m else ((budget or {}).get("numenomics_worker") or "numenomics-worker")
            worker_path = _resolve_worker_binary(spec)
            if worker_path is not None:
                break
    if worker_sha is None and worker_path is not None:
        worker_sha = _file_sha256(worker_path)
    if git_sha is None and (
        worker_path is not None
        or any(_is_numenomics_method(m) for m in methods)
    ):
        git_sha = _resolve_numenomics_git_sha(worker_path)
    return git_sha, worker_sha


_INIT_RADIUS_SUPPORTED_BASES = frozenset({
    "cmdstan_diag_e",
    "cmdstan_dense_e",
    "numpyro",
    "blackjax_nuts",
})


def _self_max_rhat(draws: Any) -> float | None:
    """Compute own split max-R-hat strictly from an attempt's draws (zero reference access).

    Returns `float("inf")` (NEVER `None`) when multi-chain draws produce a non-finite R-hat
    (e.g. stuck/distinct constant chains), so non-finite R-hat is never mistaken for passing.
    """
    if draws is None:
        return None
    try:
        arr = np.asarray(draws, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[1] < 4 or arr.size == 0 or not np.isfinite(arr).all():
        return None
    from .diagnostics import rank_normalized_split_rhat

    rh = float(rank_normalized_split_rhat(arr).max_rhat)
    return rh if math.isfinite(rh) else float("inf")


def _run_reactive_retry_peer(
    base_method: str,
    cell: Cell,
    cb: CellBudget,
    stan_file: Path,
    data_file: Path,
    *,
    plan: Mapping[str, Any] | None = None,
    attempt_runner: Callable[..., dict[str, Any]] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run strictly self-diagnostic Reactive Practitioner Retry (`<base>_retry`) on a NUTS peer.

    Inspects ONLY each attempt's own diagnostics (`status`, `wall_seconds`, `divergences`,
    `max_treedepth_pct`, own split `max_rhat` computed on that attempt's draws) — ZERO access
    to `RefereeCache` or ground truth.

    Ladder:
    - Attempt 0: documented defaults (`target_accept=0.80, max_treedepth=10, init_radius=default`).
    - Fast crash (`status in ('crash', 'error')` with `wall_s < 5.0`): retry with `init_radius=0.5`
      only for peers that genuinely support tighter init (`cmdstan_*`, `numpyro`, `blackjax_nuts`);
      for `nutpie*` / `pymc_nutpie*`, mark unsupported and do not repeat an identical seeded attempt.
    - Max-treedepth saturation (`max_treedepth_pct >= 5.0` and explicit `divs == 0`):
      retry with `target_accept=0.80, max_treedepth=12`.
    - Divergences (`divergences > 0`) or non-convergence (`max_rhat > 1.05` or non-finite `inf`):
      retry with `target_accept=0.95, max_treedepth=10`, then if still `divergences > 0` or
      non-converged, escalate to `target_accept=0.99, max_treedepth=12`.
    - Enforces BOTH a monotonic wall-clock deadline (`clock() + total_budget_s`, covering compile,
      subprocess launch, and teardown overhead) and remaining `peer_max_evals` across attempts.
    - Exact timing identities: `attempt.total_wall_s == attempt.setup_s + attempt.wall_s`,
      `cumulative_wall_s == sum(attempt.total_wall_s)`, `single_final_wall_s == final.total_wall_s`.
    """
    using_default_runner = attempt_runner is None
    runner = attempt_runner if attempt_runner is not None else _run_peer
    if cb.peer_timeout_seconds > 0.0 and math.isfinite(cb.peer_timeout_seconds):
        total_budget_s = float(cb.peer_timeout_seconds)
    elif cb.max_seconds > 0.0 and math.isfinite(cb.max_seconds):
        total_budget_s = float(cb.max_seconds)
    else:
        total_budget_s = float(RETRY_DEFAULT_MAX_SECONDS)

    total_eval_budget = int(cb.peer_max_evals) if int(cb.peer_max_evals) > 0 else 0
    start_mono = float(clock())
    deadline = start_mono + total_budget_s

    # Active knobs: Attempt 0 uses package defaults (None overrides -> 0.80 / 10 / default).
    cur_ta: float | None = None
    cur_td: int | None = None
    cur_init: float | None = None
    tried_configs: set[tuple[float, int, float | None]] = set()
    retry_history: list[dict[str, Any]] = []
    cumulative_setup_s = 0.0
    cumulative_sample_wall_s = 0.0
    cumulative_wall_s = 0.0
    all_evals_present = True
    cumulative_evals = 0
    accepted: dict[str, Any] | None = None
    accepted_total_wall_s = 0.0
    accepted_sample_wall_s = 0.0
    last_raw: dict[str, Any] | None = None
    last_total_wall_s = 0.0
    last_sample_wall_s = 0.0
    budget_exhausted_before_attempt = False

    for attempt_idx in range(5):
        eff_ta = 0.80 if cur_ta is None else float(cur_ta)
        eff_td = 10 if cur_td is None else int(cur_td)
        cfg_key = (round(eff_ta, 4), eff_td, None if cur_init is None else round(float(cur_init), 4))
        if cfg_key in tried_configs:
            break
        tried_configs.add(cfg_key)

        mono_remaining_s = deadline - float(clock())
        reported_remaining_s = total_budget_s - cumulative_wall_s
        remaining_s = min(mono_remaining_s, reported_remaining_s)
        if remaining_s <= 0.0 or (attempt_idx > 0 and remaining_s < RETRY_MIN_REMAINING_SECONDS):
            if retry_history:
                retry_history[-1]["stop_reason"] = "budget_exhausted"
            else:
                budget_exhausted_before_attempt = True
            break

        remaining_peer_evals = 0
        if total_eval_budget > 0:
            if attempt_idx > 0 and (not all_evals_present or cumulative_evals >= total_eval_budget):
                if retry_history:
                    retry_history[-1]["stop_reason"] = "eval_budget_exhausted"
                break
            remaining_peer_evals = max(1, total_eval_budget - cumulative_evals)

        attempt_cb = replace(
            cb,
            peer_timeout_seconds=remaining_s,
            peer_max_evals=remaining_peer_evals if total_eval_budget > 0 else cb.peer_max_evals,
        )
        run_kw: dict[str, Any] = {
            "plan": plan,
            "target_accept": cur_ta,
            "max_treedepth": cur_td,
            "init_radius": cur_init,
        }
        if using_default_runner:
            run_kw["charge_cached_compile"] = (attempt_idx == 0)
            run_kw["deadline"] = deadline
            run_kw["clock"] = clock
        raw = runner(
            base_method,
            cell,
            attempt_cb,
            stan_file,
            data_file,
            **run_kw,
        )
        status = str(raw.get("status", "crash"))
        setup_s = float(raw.get("compile_seconds") or 0.0)
        if not math.isfinite(setup_s) or setup_s < 0.0:
            setup_s = 0.0
        wall_s = float(raw.get("wall_seconds") or 0.0)
        if not math.isfinite(wall_s) or wall_s < 0.0:
            wall_s = 0.0
        total_wall_s = setup_s + wall_s
        cumulative_setup_s += setup_s
        cumulative_sample_wall_s += wall_s
        cumulative_wall_s = float(cumulative_setup_s) + float(cumulative_sample_wall_s)

        raw_ev = raw.get("evals")
        if raw_ev is None:
            all_evals_present = False
        else:
            cumulative_evals += int(raw_ev)

        divs_raw = raw.get("divergences")
        divs = int(divs_raw) if isinstance(divs_raw, (int, float)) and not isinstance(divs_raw, bool) and math.isfinite(divs_raw) else None
        td_pct_raw = raw.get("max_treedepth_pct")
        td_pct = float(td_pct_raw) if isinstance(td_pct_raw, (int, float)) and not isinstance(td_pct_raw, bool) and math.isfinite(td_pct_raw) else None
        rhat = _self_max_rhat(raw.get("draws")) if status == "ok" else None
        rhat_ok = (rhat is not None) and math.isfinite(rhat) and (rhat <= 1.05)
        rhat_bad = (rhat is not None) and ((not math.isfinite(rhat)) or (rhat > 1.05))

        hist_entry: dict[str, Any] = {
            "attempt": attempt_idx,
            "target_accept": eff_ta,
            "max_treedepth": eff_td,
            "init_radius": cur_init,
            "status": status,
            "setup_s": setup_s,
            "wall_s": wall_s,
            "total_wall_s": total_wall_s,
            "divergences": divs,
            "max_treedepth_pct": None if td_pct is None else round(td_pct, 4),
            "max_rhat": None if rhat is None else (round(rhat, 4) if math.isfinite(rhat) else "inf"),
        }
        retry_history.append(hist_entry)

        now_mono = float(clock())
        over_wall_budget = (
            (now_mono > deadline)
            or ((now_mono - start_mono) > total_budget_s)
            or (cumulative_wall_s > total_budget_s)
        )
        if over_wall_budget and status not in _NON_APPLICABLE_STATUSES:
            hist_entry["trigger"] = "budget_exhausted"
            hist_entry["stop_reason"] = "budget_exhausted"
            last_raw = {
                **raw,
                "status": "timeout",
                "draws": None,
                "divergences": None,
                "error": raw.get("error") or f"retry monotonic budget exceeded ({total_budget_s:.1f}s)",
            }
            last_total_wall_s = total_wall_s
            last_sample_wall_s = wall_s
            break

        last_raw = raw
        last_total_wall_s = total_wall_s
        last_sample_wall_s = wall_s
        if status == "ok":
            accepted = raw
            accepted_total_wall_s = total_wall_s
            accepted_sample_wall_s = wall_s

        if status in _NON_APPLICABLE_STATUSES:
            hist_entry["trigger"] = "unavailable"
            break
        if status == "timeout":
            hist_entry["trigger"] = "timeout"
            break

        # Clean convergence on this attempt -> done!
        # Require finite R-hat <= 1.05 (never treat inf/nan/missing R-hat as passing!).
        if (
            status == "ok"
            and divs == 0
            and (td_pct is None or td_pct < 5.0)
            and rhat_ok
        ):
            hist_entry["trigger"] = "clean_pass"
            break

        # Fast init crash (< 5.0s) -> retry once with tighter init_radius=0.5 only when supported.
        if status in ("crash", "error"):
            if wall_s < 5.0 and cur_init is None:
                if base_method in _INIT_RADIUS_SUPPORTED_BASES:
                    hist_entry["trigger"] = "fast_crash_init_0.5"
                    cur_init = 0.5
                    continue
                hist_entry["trigger"] = "fast_crash_init_unsupported"
                hist_entry["unsupported_reason"] = (
                    f"{base_method} does not support tighter init_radius retry; refusing identical rerun"
                )
                break
            hist_entry["trigger"] = "crash_stop"
            break

        # Saturation with explicitly known zero divergences -> raise max_treedepth to 12 at 0.80.
        if (
            td_pct is not None
            and td_pct >= 5.0
            and divs is not None
            and divs == 0
            and eff_td < 12
            and eff_ta <= 0.80
        ):
            hist_entry["trigger"] = "treedepth_saturation_0.80_12"
            cur_ta = 0.80
            cur_td = 12
            continue

        # Divergences or elevated/non-finite R-hat -> 0.95/10 -> 0.99/12 escalation ladder.
        has_div_or_rhat = (divs is not None and divs > 0) or rhat_bad
        if has_div_or_rhat:
            if eff_ta < 0.95:
                hist_entry["trigger"] = "escalate_0.95_10"
                cur_ta = 0.95
                cur_td = 10
                continue
            if eff_ta < 0.99 or eff_td < 12:
                hist_entry["trigger"] = "escalate_0.99_12"
                cur_ta = 0.99
                cur_td = 12
                continue
        hist_entry["trigger"] = "ladder_exhausted"
        break

    if accepted is not None:
        final = dict(accepted)
    elif last_raw is not None:
        final = dict(last_raw)
    elif budget_exhausted_before_attempt:
        final = {
            "status": "timeout",
            "draws": None,
            "divergences": None,
            "error": f"retry budget exhausted before attempt 0 ({total_budget_s:.1f}s)",
        }
    else:
        final = {"status": "crash", "draws": None, "divergences": None, "error": "retry produced no attempts"}
    single_final_wall_s = accepted_total_wall_s if accepted is not None else last_total_wall_s
    single_final_sample_wall_s = accepted_sample_wall_s if accepted is not None else last_sample_wall_s
    if final.get("status") not in _NON_APPLICABLE_STATUSES:
        compile_s_tot = float(cumulative_setup_s)
        wall_s_tot = float(cumulative_sample_wall_s)
        cumulative_wall_s = compile_s_tot + wall_s_tot
        final["compile_seconds"] = compile_s_tot
        final["wall_seconds"] = wall_s_tot
        final["sample_seconds"] = wall_s_tot
        final["total_seconds"] = cumulative_wall_s
        final["evals"] = int(cumulative_evals) if all_evals_present else None
        diag = dict(final.get("diagnostics") or {}) if isinstance(final.get("diagnostics"), Mapping) else {}
        diag.update(
            single_final_wall_s=float(single_final_wall_s),
            single_final_sample_wall_s=float(single_final_sample_wall_s),
            cumulative_setup_s=compile_s_tot,
            cumulative_wall_s=cumulative_wall_s,
            n_attempts=len(retry_history),
            retry_history=retry_history,
        )
        final["diagnostics"] = diag
    return final


def _run_peer(
    m: str,
    cell: Cell,
    cb: CellBudget,
    stan_file: Path,
    data_file: Path,
    *,
    plan: Mapping[str, Any] | None = None,
    target_accept: float | None = None,
    max_treedepth: int | None = None,
    init_radius: float | None = None,
    charge_cached_compile: bool = True,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    retry_base = _retry_base_method(m)
    if retry_base is not None:
        return _run_reactive_retry_peer(retry_base, cell, cb, stan_file, data_file, plan=plan)
    pdb = _resolve_stan_target(cell.case_id, plan)
    plan_private_pack = plan.get("private_pack") if isinstance(plan, Mapping) and isinstance(plan.get("private_pack"), Mapping) else None
    if cell.case_id.startswith("v09_"):
        from .v09_pymc_jax import get_v09_spec, repack_v09_native_draws
        from .v09_pymc_jax_data import num_data_for_case

        spec = get_v09_spec(cell.case_id)
        if _is_numenomics_method(m):
            from .baselines.numenomics_adapter import run_numenomics_native

            worker = m.split(":", 1)[1] if ":" in m else (cb.numenomics_worker or "numenomics-worker")
            worker_path = _resolve_worker_binary(worker)
            num_data_path = data_file.parent / "num_data.json"
            if not num_data_path.is_file():
                raw_data = json.loads(data_file.read_text(encoding="utf-8")) if data_file.is_file() else spec.load_data()
                num_data_path.parent.mkdir(parents=True, exist_ok=True)
                num_data_path.write_text(
                    json.dumps(num_data_for_case(cell.case_id, raw_data), default=_json_data_default),
                    encoding="utf-8",
                )
            out = run_numenomics_native(
                case_id=cell.case_id,
                model_file=spec.num_file,
                data_file=num_data_path,
                worker_binary=worker,
                regime="blackbox" if _numenomics_mode(m) is False else "native",
                max_evals=cb.max_evals,
                max_seconds=cb.max_seconds,
                n_chains=cb.n_chains,
                draws_per_chain=cb.draws_per_chain,
                seed=cb.seed,
                threads=cb.threads,
                worker_cpu=cb.cpus[0] if cb.cpus else None,
                config_file=cb.numenomics_config,
            )
            if out.get("status") == "ok" and out.get("draws") is not None:
                out["draws"] = repack_v09_native_draws(cell.case_id, out["draws"], out.get("trace_names"))
                out.pop("trace_names", None)
            out["constrained"] = True
            out["worker_sha256"] = _file_sha256(worker_path)
            out["numenomics_git_sha"] = _resolve_numenomics_git_sha(worker_path)
            diag_raw = out.get("diagnostics")
            if isinstance(diag_raw, Mapping) and diag_raw.get("n_divergent") is not None:
                out["divergences"] = int(diag_raw["n_divergent"])
            return out
        if m in ("pymc_nutpie", "pymc_nutpie_low_rank", "numpyro", "blackjax_nuts", "blackjax_smc"):
            return _run_isolated_inproc_peer(
                m,
                cell,
                cb,
                None,
                data_file if data_file.is_file() else None,
                None,
                0.0,
                stan_target=None,
                plan_private_pack=plan_private_pack,
                target_accept=target_accept,
                max_treedepth=max_treedepth,
                init_radius=init_radius,
                deadline=deadline,
                clock=clock,
            )
        return {
            "status": "unavailable",
            "error": f"{m} requires a Stan model (not applicable to Track 1 {cell.case_id})",
        }
    if m in ("pymc_nutpie", "pymc_nutpie_low_rank"):
        return {
            "status": "unavailable",
            "error": f"{m} requires a PyMC model (no PyMC model registered for {cell.case_id})",
        }
    if cell.case_id == "pdb_arma11" and m == "blackjax_smc":
        return {
            "status": "unavailable",
            "error": "BlackJAX adaptive tempered SMC (prior_scale=5.0) stalls at lambda=0 on unconstrained non-invertible ARMA(1,1)",
        }
    if _is_numenomics_method(m):
        from .baselines.numenomics_adapter import run_numenomics_metered_stan

        worker = m.split(":", 1)[1] if ":" in m else (cb.numenomics_worker or "numenomics-worker")
        worker_path = _resolve_worker_binary(worker)
        real_so, compile_s = _precompiled_real_so(stan_file)
        out = run_numenomics_metered_stan(
            case_id=cell.case_id,
            stan_file=stan_file,
            data_file=data_file,
            worker_binary=worker,
            real_so=real_so,
            max_evals=cb.max_evals,
            max_seconds=cb.max_seconds,
            n_chains=cb.n_chains,
            draws_per_chain=cb.draws_per_chain,
            seed=cb.seed,
            threads=cb.threads,
            worker_cpu=cb.cpus[0] if cb.cpus else None,
            config_file=cb.numenomics_config,
            whitebox=_numenomics_mode(m),
            dim=int(pdb.dim) if pdb is not None else None,
        )
        diag_raw = out.get("diagnostics")
        ir_compile_s = (
            float(diag_raw["compile_s"])
            if isinstance(diag_raw, Mapping)
            and isinstance(diag_raw.get("compile_s"), (int, float))
            and not isinstance(diag_raw.get("compile_s"), bool)
            and math.isfinite(float(diag_raw["compile_s"]))
            else 0.0
        )
        out["compile_seconds"] = float(compile_s) + ir_compile_s
        out["total_seconds"] = float(compile_s) + float(out.get("wall_seconds") or 0.0)
        out["worker_sha256"] = _file_sha256(worker_path)
        out["numenomics_git_sha"] = _resolve_numenomics_git_sha(worker_path)
        if isinstance(diag_raw, Mapping) and diag_raw.get("n_divergent") is not None:
            out["divergences"] = int(diag_raw["n_divergent"])
        return out
    if m == "stanli":
        # Stanli compiles the model itself; the child reports that as `compile_seconds`.
        return _run_isolated_inproc_peer(
            m, cell, cb, stan_file, data_file, stan_file, 0.0,
            stan_target=pdb, plan_private_pack=plan_private_pack,
        )
    if m in ("nutpie", "nutpie_low_rank", "walnutpie", "numpyro", "blackjax_smc", "blackjax_nuts"):
        real_so, compile_s = _precompiled_real_so(stan_file)
        eff_compile_s = compile_s if charge_cached_compile else 0.0
        eff_cb = cb
        if deadline is not None:
            rem_after_compile = deadline - float(clock())
            if rem_after_compile <= 0.0:
                return {
                    "status": "timeout",
                    "draws": None,
                    "wall_seconds": 0.0,
                    "compile_seconds": float(eff_compile_s),
                    "total_seconds": float(eff_compile_s),
                    "evals": 0,
                    "divergences": None,
                    "error": f"peer {m} deadline exhausted during compile",
                }
            bound_to = min(cb.peer_timeout_seconds, rem_after_compile) if cb.peer_timeout_seconds > 0 else rem_after_compile
            eff_cb = replace(cb, peer_timeout_seconds=bound_to)
        return _run_isolated_inproc_peer(
            m, cell, eff_cb, stan_file, data_file, real_so, eff_compile_s,
            stan_target=pdb, plan_private_pack=plan_private_pack,
            target_accept=target_accept,
            max_treedepth=max_treedepth,
            init_radius=init_radius,
            deadline=deadline,
            clock=clock,
        )
    if m == "turing_nuts":
        from .baselines.turing_adapter import (
            TuringUnavailableError,
            check_turing_prerequisites,
            run_turing_metered_stan,
        )

        # Fail fast BEFORE expensive BridgeStan compilation when Julia/AdvancedHMC is unavailable.
        pr = check_turing_prerequisites()
        if not pr.available or not pr.julia_bin:
            raise TuringUnavailableError(pr.reason or "Turing.jl / AdvancedHMC prerequisites not met")

        real_so, so_compile_s = _precompiled_real_so(stan_file)
        eff_so_compile_s = so_compile_s if charge_cached_compile else 0.0
        eff_timeout = cb.peer_timeout_seconds
        if deadline is not None:
            rem_after_compile = deadline - float(clock())
            if rem_after_compile <= 0.0:
                return {
                    "status": "timeout",
                    "draws": None,
                    "wall_seconds": 0.0,
                    "compile_seconds": float(eff_so_compile_s),
                    "total_seconds": float(eff_so_compile_s),
                    "evals": 0,
                    "divergences": None,
                    "error": "peer turing_nuts deadline exhausted during compile",
                }
            eff_timeout = min(eff_timeout, rem_after_compile) if eff_timeout > 0 else rem_after_compile
        out_t = run_turing_metered_stan(
            case_id=cell.case_id,
            stan_file=stan_file,
            data_file=data_file,
            real_so=real_so,
            max_evals=cb.peer_max_evals,
            chains=4 if cb.package_defaults else cb.n_chains,
            warmup=1000 if cb.package_defaults else cb.warmup,
            draws=1000 if cb.package_defaults else cb.draws_per_chain,
            seed=cb.seed,
            run_id=cell.seed,
            cpu_cores_pinned=cb.threads,
            target_accept=target_accept,
            max_treedepth=max_treedepth,
            init_radius=init_radius,
            timeout_seconds=eff_timeout,
            cpu_affinity=cb.cpus,
        )
        jit_c = float(out_t.get("compile_seconds") or 0.0)
        out_t["compile_seconds"] = float(eff_so_compile_s + jit_c)
        out_t["total_seconds"] = float(out_t["compile_seconds"] + float(out_t.get("wall_seconds") or 0.0))
        return out_t
    if m in ("pathfinder", "cmdstan_pathfinder"):
        from .baselines.cmdstan_pathfinder_adapter import run_cmdstan_pathfinder

        exe, compile_s = _precompiled_cmdstan(stan_file, stan_threads=cb.threads > 1)
        sub, pf_metrics = run_cmdstan_pathfinder(
            case_id=cell.case_id,
            stan_file=stan_file,
            data_file=data_file,
            param_names=pdb.param_names if pdb else None,
            num_paths=None if cb.package_defaults else 4,
            num_draws=None if cb.package_defaults else cb.n_draws,
            seed=cb.seed,
            run_id=cell.seed,
            cpu_cores_pinned=cb.threads,
            prebuilt_binary=exe,
            timing_policy="warm",
            timeout_seconds=cb.peer_timeout_seconds,
        )
        pf_s = getattr(pf_metrics, "pathfinder_seconds", None)
        pf_rss = getattr(pf_metrics, "max_rss_mb", None)
        return {
            "status": sub.status,
            "constrained": bool(pdb),
            "draws": None if sub.draws is None else sub.draws[None],
            "wall_seconds": sub.wall_seconds,
            "compile_seconds": compile_s,
            **({"sampling_seconds": float(pf_s)} if pf_s is not None else {}),
            **({"max_rss_mb": float(pf_rss)} if pf_rss is not None else {}),
            "total_seconds": float(compile_s + sub.wall_seconds),
            "evals": 0,
            "error": sub.error,
        }
    if m in ("cmdstan_diag_e", "cmdstan_dense_e"):
        from .baselines.cmdstan import run_cmdstan_baseline

        exe, compile_s = _precompiled_cmdstan(stan_file, stan_threads=cb.threads > 1)
        if not charge_cached_compile:
            compile_s = 0.0
        eff_timeout = cb.peer_timeout_seconds
        if deadline is not None:
            rem_after_compile = deadline - float(clock())
            if rem_after_compile <= 0.0:
                return {
                    "status": "timeout",
                    "draws": None,
                    "wall_seconds": 0.0,
                    "compile_seconds": float(compile_s),
                    "total_seconds": float(compile_s),
                    "evals": None,
                    "divergences": None,
                    "error": f"peer {m} deadline exhausted during compile",
                }
            eff_timeout = min(eff_timeout, rem_after_compile) if eff_timeout > 0 else rem_after_compile
        eff_chains = 4 if cb.package_defaults else cb.n_chains
        sub, _metrics = run_cmdstan_baseline(
            case_id=cell.case_id,
            stan_file=stan_file,
            data_file=data_file,
            run_id=cell.seed,
            method_id=m,
            param_names=pdb.param_names if pdb else None,
            chains=eff_chains,
            warmup=None if cb.package_defaults else cb.warmup,
            samples=None if cb.package_defaults else cb.draws_per_chain,
            seed=cb.seed,
            metric="dense_e" if m == "cmdstan_dense_e" else "diag_e",
            adapt_delta=target_accept,
            max_treedepth=max_treedepth,
            init_radius=init_radius,
            cpu_cores_pinned=cb.threads,  # num_threads = total TBB pool shared by all chains, never * chains
            prebuilt_binary=exe,
            timing_policy="warm",  # wall = sampling only; the one-off build is compile_seconds
            timeout_seconds=eff_timeout,
        )
        draws = None
        if sub.draws is not None:
            arr = np.asarray(sub.draws, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] % eff_chains == 0:
                draws = arr.reshape(eff_chains, arr.shape[0] // eff_chains, arr.shape[1])
            else:
                draws = arr[None] if arr.ndim == 2 else arr
        total_evals = getattr(_metrics, "total_evals", None)
        if total_evals is None and sub.oracle_counts and "log_density_gradient" in sub.oracle_counts:
            total_evals = sub.oracle_counts["log_density_gradient"]
        evals_scope = getattr(_metrics, "evals_scope", None) or (
            "warmup_and_sampling" if total_evals is not None else "sampling_only"
        )
        sampling_lf = getattr(_metrics, "sampling_leapfrog_evals", None)
        out_cs: dict[str, Any] = {
            "status": sub.status,
            "draws": draws,
            "constrained": bool(pdb),
            "wall_seconds": sub.wall_seconds,
            "compile_seconds": compile_s,
            "total_seconds": float(compile_s + sub.wall_seconds),
            "evals": int(total_evals) if total_evals is not None else None,
            "grad_evals": int(total_evals) if total_evals is not None else None,
            "density_evals": 0,
            "divergences": int(_metrics.divergences) if getattr(_metrics, "divergences", None) is not None else None,
            "evals_source": "cmdstan_leapfrog_csv",
            "evals_scope": evals_scope,
            **_phase_costs(_metrics),
            "error": sub.error,
        }
        if sampling_lf is not None:
            out_cs["sampling_leapfrog_evals"] = int(sampling_lf)
        if getattr(_metrics, "max_treedepth_hits", None) is not None:
            out_cs["max_treedepth_hits"] = int(_metrics.max_treedepth_hits)
        if getattr(_metrics, "max_treedepth_pct", None) is not None:
            out_cs["max_treedepth_pct"] = float(_metrics.max_treedepth_pct)
        if getattr(_metrics, "max_rss_mb", None) is not None:
            out_cs["max_rss_mb"] = float(_metrics.max_rss_mb)
        return out_cs
    raise ValueError(f"unknown peer method {m!r}")


_PHASE_FIELDS = ("warmup_seconds", "sampling_seconds", "warmup_evals", "sampling_evals")


def _phase_costs(result):
    return {key: getattr(result, key) for key in _PHASE_FIELDS if getattr(result, key, None) is not None}


_EFFICIENCY_FIELDS = ("ess_bulk_per_s", "ess_tail_per_s", "ess_bulk_per_1k_evals", "evals_per_draw")


def _efficiency(row: Mapping[str, Any], *, n_draws: int) -> dict[str, float]:
    """The rates sampler benchmarks quote, per run, before any median is taken."""
    out: dict[str, float] = {}
    wall, bulk, tail = row["wall_seconds"], row.get("min_ess_bulk"), row.get("min_ess_tail")
    for name, ess in (("ess_bulk_per_s", bulk), ("ess_tail_per_s", tail)):
        if ess is not None and wall > 0:
            out[name] = ess / wall
    # Not `grad_evals`: the meter misses the gradients white-box Cascade takes on its own density.
    if bulk is not None and (row.get("evals") or 0) > 0:
        out["ess_bulk_per_1k_evals"] = 1000.0 * bulk / row["evals"]
    if row.get("sampling_evals") and n_draws > 0:
        out["evals_per_draw"] = row["sampling_evals"] / n_draws
    return out


def score_cell(
    raw: Mapping[str, Any],
    receipt: Any,
    referee: Any,
    *,
    allow_over_cap: bool = False,
    method: str | None = None,
) -> dict[str, Any]:
    """Compact scored row: z draws mapped to the target space, then Referee v2."""
    draws = raw.get("draws")
    status = str(raw.get("status", "crash"))
    raw_evals = raw.get("evals")
    row: dict[str, Any] = {
        "status": status,
        "wall_seconds": float(raw.get("wall_seconds") or 0.0),
        "evals": None if (raw_evals is None and "evals" in raw) else int(raw_evals or 0),
        "error": (raw.get("error") or None) and str(raw["error"])[:200],
    }
    for key in _PHASE_FIELDS:
        value = raw.get(key, (raw.get("diagnostics") or {}).get(key))
        if value is not None:
            row[key] = value
    row["diag_clean"] = None
    if raw.get("jit_seconds") is not None:
        row["jit_seconds"] = float(raw["jit_seconds"])
    if raw.get("compile_seconds") is not None:
        row["compile_seconds"] = float(raw["compile_seconds"])
    if raw.get("compile_seconds_scope"):
        row["compile_seconds_scope"] = str(raw["compile_seconds_scope"])
    sample_sec = raw.get("sample_seconds", row.get("sampling_seconds"))
    if sample_sec is not None:
        row["sample_seconds"] = float(sample_sec)
    if raw.get("total_seconds") is not None:
        row["total_seconds"] = float(raw["total_seconds"])
    elif raw.get("compile_seconds") is not None and status not in _NON_APPLICABLE_STATUSES:
        row["total_seconds"] = float(row["compile_seconds"]) + float(row["wall_seconds"])
    if raw.get("evals_source"):
        row["evals_source"] = str(raw["evals_source"])
    if raw.get("evals_scope"):
        row["evals_scope"] = str(raw["evals_scope"])
    if raw.get("sampling_leapfrog_evals") is not None:
        row["sampling_leapfrog_evals"] = int(raw["sampling_leapfrog_evals"])
    if raw.get("access_contract"):
        row["access_contract"] = str(raw["access_contract"])
    if raw.get("worker_reported_evals") is not None:
        row["worker_reported_evals"] = int(raw["worker_reported_evals"])
    if raw.get("meter_evals_diff") is not None:
        row["meter_evals_diff"] = int(raw["meter_evals_diff"])
    if raw.get("grad_evals") is not None:
        row["grad_evals"] = int(raw["grad_evals"])
    if raw.get("density_evals") is not None:
        row["density_evals"] = int(raw["density_evals"])
    if raw.get("divergences") is not None:
        row["divergences"] = int(raw["divergences"])
    if raw.get("max_treedepth_hits") is not None:
        row["max_treedepth_hits"] = int(raw["max_treedepth_hits"])
    if raw.get("max_treedepth_pct") is not None:
        row["max_treedepth_pct"] = float(raw["max_treedepth_pct"])
    from .rusage import valid_rss_mb

    rss_val = valid_rss_mb(raw.get("max_rss_mb"))
    if rss_val is not None:
        row["max_rss_mb"] = rss_val
    if raw.get("numenomics_git_sha"):
        row["numenomics_git_sha"] = str(raw["numenomics_git_sha"])
    if raw.get("engine_sha"):
        row["engine_sha"] = str(raw["engine_sha"])
    if raw.get("worker_sha256"):
        row["worker_sha256"] = str(raw["worker_sha256"])
    if raw.get("jax_device_count") is not None:
        row["jax_device_count"] = int(raw["jax_device_count"])
    if raw.get("jax_execution_mode"):
        row["jax_execution_mode"] = str(raw["jax_execution_mode"])
    if raw.get("tempering_mode"):
        row["tempering_mode"] = str(raw["tempering_mode"])
    if raw.get("diagnostics"):
        from .baselines.numenomics_adapter import compact_diagnostics

        row["diagnostics"] = compact_diagnostics(raw["diagnostics"])
        if "divergences" not in row and isinstance(row["diagnostics"], Mapping) and row["diagnostics"].get("n_divergent") is not None:
            row["divergences"] = int(row["diagnostics"]["n_divergent"])
    if status in _NON_APPLICABLE_STATUSES:
        row.update(verdict=None, functional_means=None)
        return row
    abstain = bool(raw.get("abstain", False)) or status == "abstain"
    u = None
    if draws is not None and not abstain and status == "ok":
        # Check parameter draws before a BNN transform can hide infinities.
        try:
            x = np.asarray(draws, dtype=np.float64)
            if x.ndim not in (2, 3) or not x.size:
                raise ValueError("empty, malformed or non-finite draws")
            has_trace_cols = isinstance(receipt, StanBundle) and "trace_names" in raw
            if not has_trace_cols and not np.isfinite(x).all():
                raise ValueError("empty, malformed or non-finite draws")
            if isinstance(receipt, StanBundle):
                if receipt.case_id.startswith("priv_"):
                    pdb = raw.get("_private_target")
                    if pdb is None:
                        raise ValueError(f"{receipt.case_id}: missing private pack target reference")
                else:
                    pdb = get_posteriordb_target(receipt.case_id)
                if raw.get("constrained"):
                    mapped = x  # CmdStan CSV already selected the reference columns.
                elif "trace_names" in raw:
                    needs_bs = not all(n in raw["trace_names"] for n in pdb.param_names)
                    mapped = pdb.trace_draws(x, raw["trace_names"], receipt.bs if needs_bs else None)
                    if not np.isfinite(mapped).all():
                        raise ValueError("empty, malformed or non-finite draws")
                else:
                    mapped = pdb.constrain(x, receipt.bs)
            elif isinstance(receipt, V09Bundle):
                if raw.get("trace_names") is not None:
                    from .v09_pymc_jax import repack_v09_native_draws

                    mapped = repack_v09_native_draws(receipt.case_id, x, raw["trace_names"])
                else:
                    mapped = x if raw.get("constrained") else receipt.z_to_u(x.reshape(-1, x.shape[-1])).reshape(x.shape)
                if mapped.shape[-1] != receipt.constrained_dim:
                    raise ValueError(
                        f"{receipt.case_id}: draws dim {mapped.shape[-1]} != canonical constrained_dim {receipt.constrained_dim}"
                    )
            else:
                mapped = x if raw.get("constrained") else receipt.z_to_u(x.reshape(-1, x.shape[-1])).reshape(x.shape)
            if not np.isfinite(mapped).all():
                raise ValueError("non-finite transformed draws")
            u = mapped
        except (KeyError, TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            row["error"] = str(exc)[:200]
    bnn_scored = None
    if u is not None:
        from .friends_targets import get_friends_target, is_friends_bnn

        if is_friends_bnn(receipt.case_id):
            t = get_friends_target(receipt.case_id)
            scored = t.forward_predictive(u)
            bnn_scored = scored
            v = referee.evaluate_run(scored, raw.get("log_weights"), allow_over_cap=allow_over_cap)
            if v.status == "ok":
                row["diagnostics"] = {
                    **(row.get("diagnostics") or {}),
                    "predictive_summary": t.predictive_summary(u, wall_seconds=row.get("wall_seconds")),
                }
        else:
            v = referee.evaluate_run(u, raw.get("log_weights"), allow_over_cap=allow_over_cap)
    else:
        reason = raw.get("abstain_reason") or row["error"] or ("run returned no draws" if status == "ok" else status)
        v = referee.evaluate_run(None, None, abstain=abstain, abstain_reason=reason, run_status=status)
    if v.status == "ok":
        from .referee_v2 import judge_run, run_diagnostics

        inc_w = bool(raw.get("incremental_weights", False))
        m_name = str(method or raw.get("method") or "")
        # Require divergence counts for all HMC/NUTS/WALNUTS backends so missing divergences
        # never produce `diag_clean=True`. For `walnutpie` (whose API structurally omits
        # divergences), `divergences=None` yields `diag_clean=None` (unknown/n/a) when
        # converged and `diag_clean=False` when R-hat fails, alongside `divs_unreported=True`.
        req_div = (
            m_name in {"cmdstan", "cmdstan_diag_e", "cmdstan_dense_e", "stanli", "nutpie", "pymc_nutpie", "walnutpie", "numpyro", "blackjax_nuts", "turing_nuts"}
            or m_name.startswith(("cmdstan", "stanli", "nutpie", "pymc_nutpie", "walnutpie", "numpyro", "blackjax_nuts", "turing_nuts"))
            or _is_numenomics_method(m_name)
        )
        if bnn_scored is not None:
            func_diag = run_diagnostics(
                bnn_scored, raw.get("log_weights"), row.get("divergences"), incremental_weights=inc_w, require_divergences=req_div
            )
            weight_diag = run_diagnostics(
                u, raw.get("log_weights"), row.get("divergences"), incremental_weights=inc_w, require_divergences=req_div
            )
            row["functional_max_rhat"] = func_diag.get("max_rhat")
            row["functional_diag_clean"] = func_diag.get("diag_clean")
            row["weight_max_rhat"] = weight_diag.get("max_rhat")
            row["weight_diag_clean"] = weight_diag.get("diag_clean")
            row.update(func_diag)
        else:
            row.update(
                run_diagnostics(u, raw.get("log_weights"), row.get("divergences"), incremental_weights=inc_w, require_divergences=req_div)
            )
        v = judge_run(v, row)
        row.update(_efficiency(row, n_draws=int(np.prod(np.shape(u)[:-1]))))
    # Keep execution status separate from diagnostic accuracy.
    if status == "ok":
        row["status"] = v.status
        if v.status == "invalid":
            row["error"] = v.reason
    from .diagnostics import compute_time_to_400_min_ess

    t400_warm, t400_cold = compute_time_to_400_min_ess(
        min_ess_bulk=row.get("min_ess_bulk"),
        min_ess_tail=row.get("min_ess_tail"),
        wall_seconds=row.get("wall_seconds"),
        sampling_seconds=row.get("sampling_seconds", row.get("sample_seconds")),
        warmup_seconds=row.get("warmup_seconds"),
        compile_seconds=row.get("compile_seconds"),
        total_seconds=row.get("total_seconds"),
        converged=row.get("converged"),
        max_rhat=row.get("max_rhat"),
        status=row["status"],
    )
    row["time_to_400_min_ess_warm_s"] = t400_warm
    row["time_to_400_min_ess_cold_s"] = t400_cold
    row["verdict"] = {"status": v.status, "rung": v.rung, "n_rung": v.n_rung, "n_rel": v.n_rel, "reliability": v.reliability}
    row["functional_means"] = None if v.functional_means is None else [float(f) for f in v.functional_means]
    row["_verdict"] = v
    return row


def run_worker(
    shard_doc: Mapping[str, Any],
    work_dir: Path | str,
    *,
    method_runner: MethodRunner = run_method_cell,
    probe: Callable[[], float] = calibration_probe,
    pairs: Sequence[tuple[int, int | None]] | None = None,
    session_id: str | None = None,
    prewarm_seconds: float = 0.0,
    thermal_sys_root: Path | str = "/sys",
) -> dict[str, Any]:
    """Execute one shard's cells in order and score them. Returns the shard-result document."""
    from .baselines.numenomics_adapter import pinned_cpus
    from .bnn_suite import is_bnn_suite_case, materialize_salted_bnn_bundle
    from .friends_stan import materialize_salted_friends_bundle
    from .friends_targets import is_friends_case
    from .friends_v06 import is_friends_v06_case, materialize_salted_friends_v06_bundle
    from .frontier_stan import materialize_salted_frontier_bundle
    from .thermal_telemetry import ThermalMonitor, run_steady_state_prewarm

    from datetime import datetime, timezone

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    sid = (
        str(session_id).strip()
        if session_id
        else (str(shard_doc["session_id"]).strip() if shard_doc.get("session_id") else f"plan-{shard_doc['plan_id']}")
    )
    cpus = list(pairs) if pairs is not None else cpu_pairs()
    pair = cpus[0] if cpus else (0, None)
    threads = max(1, int((shard_doc.get("budget") or {}).get("threads", DEFAULT_THREADS)))
    active_cpus = pinned_cpus(threads, first_cpu=pair[0]) or [pair[0]]
    prewarm_summary: dict[str, Any] | None = None
    if float(prewarm_seconds) > 0.0:
        prewarm_summary = run_steady_state_prewarm(
            active_cpus, seconds=float(prewarm_seconds), sys_root=thermal_sys_root
        )
    salt = bench_salt(shard_doc["plan_id"])
    refs = RefereeCache(shard_doc)

    # Anti-P0-1: for private holdout plans, verify pack manifest_sha256 and atomically record
    # the pre-run evaluation ledger entry BEFORE started_at / calibration / sampling begins.
    is_private_shard = bool(shard_doc.get("private_pack")) or any(
        str(d.get("case_id", "")).startswith("priv_") for d in shard_doc.get("cells") or ()
    )
    pre_ledger_rec = None
    pre_git_sha: str | None = None
    pre_worker_sha: str | None = None
    if is_private_shard:
        from .provenance import ProvenanceError, ensure_eval_ledger_entry

        pack = refs._get_private_pack()
        raw_bid = shard_doc.get("release_batch_id") or (
            shard_doc.get("provenance").get("release_batch_id")
            if isinstance(shard_doc.get("provenance"), Mapping)
            else None
        )
        if not isinstance(raw_bid, str) or not raw_bid.strip():
            raise ProvenanceError("private holdout shard missing required release_batch_id before sampling")
        pre_git_sha, pre_worker_sha = _extract_worker_provenance(
            shard_doc.get("methods") or (),
            shard_doc.get("budget"),
            shards=(shard_doc,),
        )
        if pre_git_sha is None and shard_doc.get("numenomics_git_sha"):
            pre_git_sha = str(shard_doc["numenomics_git_sha"])
        if not pre_git_sha:
            raise ProvenanceError(
                "private holdout shard missing required numenomics_git_sha before pre-run ledger append"
            )
        pre_ledger_rec = ensure_eval_ledger_entry(
            pack.pack_dir,
            {
                "release_batch_id": raw_bid.strip(),
                "numenomics_git_sha": pre_git_sha,
                "split": str(shard_doc.get("split") or pack.primary_split),
                "plan_id": str(shard_doc["plan_id"]),
                "pack_id": pack.pack_id,
                "manifest_sha256": pack.manifest_sha256,
                "shard": int(shard_doc.get("shard", 0)),
                "phase": "pre_run",
            },
        )

    started_at = datetime.now(timezone.utc).isoformat()

    # Prime per-case referees BEFORE the initial calibration probe (and strictly AFTER
    # private pre-run ledger recording above) so one-time SciPy/OpenBLAS loading and
    # reference setup cannot shift `before` vs `after` calibration timings.
    for cid in dict.fromkeys(str(d["case_id"]) for d in shard_doc["cells"]):
        refs.get(cid)

    with pinned_to([pair[0]]):
        before = probe()
    rows: list[dict[str, Any]] = []
    receipts: dict[int | str, Any] = {}
    last_cell_end_monotonic: float | None = None
    for c in (Cell(**d) for d in shard_doc["cells"]):
        # Original posteriordb / private pack / v09_pymc_jax models are identical across seeds.
        key = c.case_id if (c.case_id in ALL_PDB_CASE_IDS or c.case_id.startswith(("priv_", "v09_"))) else c.block
        if key not in receipts:
            if c.case_id.startswith("v09_"):
                receipts[key] = _materialize_v09_bundle(c.case_id, wd / c.case_id)
            elif c.case_id.startswith("priv_"):
                receipts[key] = refs._get_private_target(c.case_id).materialize(wd / c.case_id)
            elif c.case_id in ALL_PDB_CASE_IDS:
                receipts[key] = get_posteriordb_target(c.case_id).materialize(wd / c.case_id)
            elif is_friends_v06_case(c.case_id):
                receipts[key] = materialize_salted_friends_v06_bundle(c.case_id, salt, c.block, wd / f"block{c.block:04d}")
            elif is_bnn_suite_case(c.case_id):
                receipts[key] = materialize_salted_bnn_bundle(c.case_id, salt, c.block, wd / f"block{c.block:04d}")
            elif is_friends_case(c.case_id):
                receipts[key] = materialize_salted_friends_bundle(c.case_id, salt, c.block, wd / f"block{c.block:04d}")
            else:
                receipts[key] = materialize_salted_frontier_bundle(c.case_id, salt, c.block, wd / f"block{c.block:04d}")
        rec = receipts[key]
        if float(prewarm_seconds) > 0.0 and last_cell_end_monotonic is not None and (time.monotonic() - last_cell_end_monotonic) > 8.0:
            run_steady_state_prewarm(active_cpus, seconds=10.0, sys_root=thermal_sys_root)
        utc_start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with ThermalMonitor(active_cpus, interval_s=1.0, sys_root=thermal_sys_root) as tmon:
            raw = method_runner(c, shard_doc, rec.out_dir, pair)
        last_cell_end_monotonic = time.monotonic()
        utc_end = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        thermal_summary = raw.get("thermal") if isinstance(raw.get("thermal"), Mapping) else tmon.summary()
        ts_utc = str(raw.get("timestamp_utc") or utc_end)
        row_sid = str(raw.get("session_id") or sid)
        row_sha = raw.get("engine_sha") or raw.get("numenomics_git_sha")
        if c.case_id.startswith("priv_") and isinstance(raw, Mapping):
            raw = {**raw, "_private_target": refs._get_private_target(c.case_id)}
        allow_over = bool((shard_doc.get("budget") or {}).get("package_defaults", False))
        row = score_cell(raw, rec, refs.get(c.case_id), allow_over_cap=allow_over, method=c.method)
        row.pop("_verdict", None)
        rows.append({
            "cell_id": c.cell_id,
            "block": c.block,
            "case_id": c.case_id,
            "seed": c.seed,
            "method": c.method,
            "order": c.order,
            "order_pos": c.order,
            "utc_start": utc_start,
            "utc_end": utc_end,
            "thermal": dict(thermal_summary),
            "session_id": row_sid,
            "timestamp_utc": ts_utc,
            **({"engine_sha": str(row_sha)} if row_sha else {}),
            **row,
        })
    with pinned_to([pair[0]]):
        after = probe()
    completed_at = datetime.now(timezone.utc).isoformat()
    drift = calibration_drift(before, after)
    numenomics_git_sha, worker_sha256 = _extract_worker_provenance(
        shard_doc.get("methods") or (),
        shard_doc.get("budget"),
        rows=rows,
    )
    if numenomics_git_sha is None and pre_git_sha is not None:
        numenomics_git_sha = pre_git_sha
    if worker_sha256 is None and pre_worker_sha is not None:
        worker_sha256 = pre_worker_sha
    if numenomics_git_sha:
        for r in rows:
            if not r.get("engine_sha") and _is_numenomics_method(str(r.get("method") or "")):
                r["engine_sha"] = numenomics_git_sha
    provenance_block: dict[str, Any] = {
        "numenomics_git_sha": numenomics_git_sha,
        "worker_sha256": worker_sha256,
        "started_at": started_at,
        "completed_at": completed_at,
    }
    if shard_doc.get("release_batch_id"):
        provenance_block["release_batch_id"] = str(shard_doc["release_batch_id"])
    if pre_ledger_rec is not None:
        provenance_block["prior_private_eval_count"] = pre_ledger_rec.prior_private_eval_count
        provenance_block["ledger_entry_sha256"] = pre_ledger_rec.entry_sha256
    return {
        "schema": SHARD_RESULT_SCHEMA,
        "plan_id": shard_doc["plan_id"],
        "shard": int(shard_doc.get("shard", 0)),
        "session_id": sid,
        "cpu_pair": list(pair),
        "calibration": {"before_s": before, "after_s": after, "drift": drift, "limit": DRIFT_LIMIT},
        "quarantined": bool(drift > DRIFT_LIMIT),
        **({"prewarm": prewarm_summary} if prewarm_summary is not None else {}),
        "runtime": _runtime_meta(),
        "provenance": provenance_block,
        "stan_build": MAKE_LOCAL.split(),
        "rows": rows,
    }


def _discover_sysfs_cpus(sys_cpu: Path) -> list[int]:
    """Return sorted host logical CPU indices present under `sys_cpu` (unfiltered by affinity)."""
    if not sys_cpu.is_dir():
        return []
    cpus: list[int] = []
    try:
        for entry in sys_cpu.iterdir():
            name = entry.name
            if name.startswith("cpu") and name[3:].isdigit() and entry.is_dir():
                cpus.append(int(name[3:]))
    except OSError:
        return []
    return sorted(cpus)


def _count_sysfs_physical_cores(cpus: Sequence[int], sys_cpu: Path) -> int | None:
    """Count distinct physical cores covering `cpus` from Linux sysfs topology (without pairing singles)."""
    cpu_list = sorted(set(int(c) for c in cpus))
    if not cpu_list or not sys_cpu.is_dir():
        return None
    core_keys: set[tuple[str, str]] = set()
    all_have_core_id = True
    for c in cpu_list:
        topo = sys_cpu / f"cpu{c}" / "topology"
        core_file = topo / "core_id"
        if not core_file.is_file():
            all_have_core_id = False
            break
        try:
            core_id = core_file.read_text(encoding="utf-8").strip()
            pkg_file = topo / "physical_package_id"
            pkg_id = pkg_file.read_text(encoding="utf-8").strip() if pkg_file.is_file() else "0"
        except OSError:
            all_have_core_id = False
            break
        core_keys.add((pkg_id, core_id))
    if all_have_core_id and core_keys:
        return len(core_keys)

    cpu_set = set(cpu_list)
    sibling_groups: set[frozenset[int]] = set()
    all_have_siblings = True
    for c in cpu_list:
        sib_file = sys_cpu / f"cpu{c}" / "topology" / "thread_siblings_list"
        if not sib_file.is_file():
            all_have_siblings = False
            break
        try:
            sibs = _parse_cpu_list(sib_file.read_text(encoding="utf-8"))
        except OSError:
            all_have_siblings = False
            break
        group = frozenset(s for s in sibs if s in cpu_set) or frozenset((c,))
        sibling_groups.add(group)
    if all_have_siblings and sibling_groups:
        return len(sibling_groups)
    return None


def _parse_proc_cpuinfo(cpuinfo_path: Path) -> tuple[str | None, int, dict[int, tuple[str, str]], dict[str, int]]:
    """Parse `/proc/cpuinfo` into `(cpu_model, n_processors, proc_to_core, pkg_cpu_cores)`."""
    cpu_model: str | None = None
    n_processors = 0
    proc_core_map: dict[int, tuple[str, str]] = {}
    pkg_cpu_cores: dict[str, int] = {}
    try:
        text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, 0, {}, {}

    cur: dict[str, str] = {}

    def _flush(stanza: dict[str, str]) -> None:
        nonlocal cpu_model, n_processors
        if not stanza:
            return
        if cpu_model is None and stanza.get("model name"):
            cpu_model = stanza["model name"]
        proc_raw = stanza.get("processor")
        if proc_raw is not None and proc_raw.isdigit():
            n_processors += 1
            pkg_id = stanza.get("physical id", "0")
            if "core id" in stanza:
                proc_core_map[int(proc_raw)] = (pkg_id, stanza["core id"])
            if "cpu cores" in stanza and stanza["cpu cores"].isdigit():
                pkg_cpu_cores[pkg_id] = int(stanza["cpu cores"])

    for line in text.splitlines():
        if not line.strip():
            _flush(cur)
            cur = {}
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip().lower()
            val = v.strip()
            if key == "processor" and cur:
                _flush(cur)
                cur = {}
            cur[key] = val
    _flush(cur)
    return cpu_model, n_processors, proc_core_map, pkg_cpu_cores


def _runtime_meta(
    *,
    sys_cpu: Path | str = "/sys/devices/system/cpu",
    cpuinfo_path: Path | str = "/proc/cpuinfo",
    allowed_cpus: Sequence[int] | None = None,
    host_cpu_count: int | None = None,
) -> dict[str, Any]:
    """Capture host CPU specs and pinned-shard CPU affinity unambiguously.

    Distinguishes full-machine topology (`cpu_count`, `host_physical_cores`, and legacy alias
    `physical_cores`) from this worker's CPU affinity (`assigned_logical_cpus`,
    `assigned_physical_cores`), avoiding the pinned-shard bug where `len(cpu_pairs())` reported
    the shard's 2 cores alongside a 12-core host CPU model.
    """
    import platform

    sys_root = Path(sys_cpu)
    info_path = Path(cpuinfo_path)
    default_sys = sys_root == Path("/sys/devices/system/cpu")
    default_info = info_path == Path("/proc/cpuinfo")

    cpu_model, info_procs, proc_core_map, pkg_cpu_cores = _parse_proc_cpuinfo(info_path)
    all_sysfs_cpus = _discover_sysfs_cpus(sys_root)

    if host_cpu_count is not None:
        host_logical_cpus: int | None = int(host_cpu_count)
    elif not default_sys and all_sysfs_cpus:
        host_logical_cpus = len(all_sysfs_cpus)
    elif not default_info and info_procs > 0:
        host_logical_cpus = info_procs
    else:
        host_logical_cpus = os.cpu_count()

    host_physical_cores: int | None = None
    if all_sysfs_cpus:
        host_physical_cores = _count_sysfs_physical_cores(all_sysfs_cpus, sys_root)
    if host_physical_cores is None and proc_core_map:
        host_physical_cores = len(set(proc_core_map.values()))
    if host_physical_cores is None and pkg_cpu_cores:
        host_physical_cores = sum(pkg_cpu_cores.values())
    if host_physical_cores is None:
        host_physical_cores = host_logical_cpus

    if allowed_cpus is not None:
        assigned_cpus = sorted(set(int(c) for c in allowed_cpus))
    elif hasattr(os, "sched_getaffinity"):
        assigned_cpus = sorted(os.sched_getaffinity(0))
    else:
        assigned_cpus = list(range(host_logical_cpus or 1))

    assigned_logical_cpus = len(assigned_cpus)
    assigned_physical_cores = _count_sysfs_physical_cores(assigned_cpus, sys_root)
    if assigned_physical_cores is None and assigned_cpus and all(c in proc_core_map for c in assigned_cpus):
        assigned_physical_cores = len({proc_core_map[c] for c in assigned_cpus})
    if assigned_physical_cores is None:
        if host_physical_cores is not None and host_logical_cpus and assigned_logical_cpus == host_logical_cpus:
            assigned_physical_cores = host_physical_cores
        elif host_physical_cores is not None:
            assigned_physical_cores = min(assigned_logical_cpus, host_physical_cores)
        else:
            assigned_physical_cores = assigned_logical_cpus
    if host_physical_cores is not None and assigned_physical_cores is not None:
        assigned_physical_cores = min(assigned_physical_cores, host_physical_cores)

    meta: dict[str, Any] = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": host_logical_cpus,
        "host_physical_cores": host_physical_cores,
        "physical_cores": host_physical_cores,
        "assigned_logical_cpus": assigned_logical_cpus,
        "assigned_physical_cores": assigned_physical_cores,
        "numpy": np.__version__,
    }
    if cpu_model:
        meta["cpu_model"] = cpu_model
    return meta


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------


def _rmst_for(rows: Sequence[Mapping[str, Any]], tau: float, *, min_n_rung: int = 250) -> float:
    """Time to a run that reaches the rung and that its own diagnostics do not flag."""
    from .referee_v2 import kaplan_meier_rmst

    def reached(r: Mapping[str, Any]) -> bool:
        v = r.get("verdict")
        return bool(v and v["reliability"] != "flagged" and int(v["n_rung"]) >= min_n_rung)

    times = [min(float(r["wall_seconds"]), tau) if reached(r) else tau for r in rows]
    events = [reached(r) and r["wall_seconds"] <= tau for r in rows]
    return kaplan_meier_rmst(times, events, tau)


def _verdict_from_row(row: Mapping[str, Any], n_draws: int) -> Any:
    from .referee_v2 import RunVerdict

    v = row["verdict"]
    fm = row.get("functional_means")
    return RunVerdict(
        v["status"] if "status" in v else ("ok" if fm is not None else "abstain"),
        n_draws,
        {},
        {},
        int(v["n_rung"]),
        int(v["n_rel"]),
        v["rung"],
        v["reliability"],
        None,
        None if fm is None else np.asarray(fm, dtype=np.float64),
    )


def _shard_is_quarantined(sr: Mapping[str, Any], *, drift_limit: float = DRIFT_LIMIT) -> bool:
    """Determine shard quarantine strictly from both flag and measured calibration drift.

    Fails closed (`True`) whenever calibration evidence is missing/incomplete (requiring both
    finite positive `before_s` and `after_s`), when recorded `calibration.drift` is negative,
    non-finite, or exceeds `limit`, or when recomputed `calibration_drift(before_s, after_s)`
    exceeds `limit`.
    """
    if bool(sr.get("quarantined")):
        return True
    cal = sr.get("calibration")
    if not isinstance(cal, Mapping):
        return True
    raw_lim = cal.get("limit")
    eff_limit = (
        min(float(drift_limit), float(raw_lim))
        if isinstance(raw_lim, (int, float))
        and not isinstance(raw_lim, bool)
        and math.isfinite(float(raw_lim))
        and float(raw_lim) > 0.0
        else float(drift_limit)
    )
    raw_drift = cal.get("drift")
    if raw_drift is not None:
        if (
            not isinstance(raw_drift, (int, float))
            or isinstance(raw_drift, bool)
            or not math.isfinite(float(raw_drift))
            or float(raw_drift) < 0.0
            or float(raw_drift) > eff_limit
        ):
            return True
    before = cal.get("before_s")
    after = cal.get("after_s")
    if not (
        isinstance(before, (int, float))
        and not isinstance(before, bool)
        and math.isfinite(float(before))
        and float(before) > 0.0
        and isinstance(after, (int, float))
        and not isinstance(after, bool)
        and math.isfinite(float(after))
        and float(after) > 0.0
    ):
        return True
    recomputed = calibration_drift(float(before), float(after))
    if not math.isfinite(recomputed) or recomputed > eff_limit:
        return True
    return False


def verify_quarantine_integrity(doc: Mapping[str, Any], *, drift_limit: float | None = None) -> None:
    """Verify `quarantined_shards` and `quarantine_policy` match shard calibration drift."""
    policy = doc.get("quarantine_policy")
    if policy not in ("excluded", "included"):
        raise ValueError(f"invalid quarantine_policy {policy!r}; expected 'excluded' or 'included'")
    raw_limit = doc.get("drift_limit")
    eff_limit = (
        float(drift_limit)
        if drift_limit is not None
        else (
            float(raw_limit)
            if isinstance(raw_limit, (int, float)) and not isinstance(raw_limit, bool) and math.isfinite(float(raw_limit)) and float(raw_limit) > 0.0
            else DRIFT_LIMIT
        )
    )
    recorded = {int(s) for s in (doc.get("quarantined_shards") or ())}
    required: set[int] = set()
    for sr in doc.get("shards") or ():
        if isinstance(sr, Mapping) and "shard" in sr and _shard_is_quarantined(sr, drift_limit=eff_limit):
            required.add(int(sr["shard"]))
    missing_q = sorted(required - recorded)
    if missing_q:
        raise ValueError(
            f"calibration drift exceeds limit ({eff_limit}) on shards {missing_q}, "
            f"but quarantined_shards={sorted(recorded)} omits them"
        )
    # If all shards are quarantined and policy is 'excluded', per_case must not retain unquarantined results.
    shards = [sr for sr in (doc.get("shards") or ()) if isinstance(sr, Mapping) and "shard" in sr]
    if shards and len(recorded) >= len(shards) and policy == "excluded" and doc.get("per_case"):
        raise ValueError("all shards are quarantined under quarantine_policy='excluded', but per_case is non-empty")


def assert_no_runtime_failures(doc: Mapping[str, Any], *, allow_peer_failures: bool = False) -> None:
    """Require every scheduled seed, or a wholly inapplicable method/target pair.

    When `allow_peer_failures=True`, genuine runtime failures (`crash`, `timeout`, `abstain`,
    `invalid`) on external peer methods are permitted as long as all cells were executed and
    Cascade/hero methods have complete `ok` coverage. Always verifies quarantine integrity.
    """
    verify_quarantine_integrity(doc)
    if doc.get("quarantined_shards"):
        raise ValueError(
            f"quarantined shards {doc['quarantined_shards']}: drift-quarantined runs fail completeness check"
        )
    n = int(doc["n_seeds"])
    cases, methods = doc["case_ids"], doc["methods"]
    expected = {f"b{b:04d}-m{m}" for b in range(n * len(cases)) for m in range(len(methods))}
    cells = doc.get("cells") or []
    if (n < 1 or not expected or doc.get("n_missing") or doc.get("missing_cells")
            or doc.get("n_cells_planned", len(expected)) != len(expected)
            or doc.get("n_cells_collected", len(cells)) != len(cells)
            or len(cells) != len(expected) or {r[0] for r in cells} != expected):
        raise ValueError("incomplete evaluation: missing or duplicate seed cells")
    statuses = {row[0]: row[1] for row in cells}
    method_by_cell = {
        f"b{b * len(cases) + ci:04d}-m{mi}": method
        for b in range(n)
        for ci in range(len(cases))
        for mi, method in enumerate(methods)
    }
    for row in cells:
        st = row[1]
        if st in ("ok", *_NON_APPLICABLE_STATUSES):
            continue
        if allow_peer_failures and not _is_numenomics_method(method_by_cell.get(row[0], "")):
            continue
        raise ValueError(f"{row[0]}: runtime failure {st}, fix and rerun")
    for ci, cid in enumerate(cases):
        for mi, method in enumerate(methods):
            agg = doc.get("per_case", {}).get(cid, {}).get(method, {})
            counts = agg.get("status")
            actual = Counter(statuses[f"b{b * len(cases) + ci:04d}-m{mi}"] for b in range(n))
            is_peer_allowed = allow_peer_failures and not _is_numenomics_method(method)
            if is_peer_allowed:
                # Non-applicable statuses (unavailable/unsupported) must still be all-or-nothing.
                non_app_n = sum(actual.get(s, 0) for s in _NON_APPLICABLE_STATUSES)
                if non_app_n not in (0, n) or counts != actual or agg.get("n", n) != n:
                    raise ValueError(f"{cid}/{method}: incomplete or inconsistent seeds {counts}")
            elif counts != actual or len(actual) != 1 or agg.get("n", n) != n:
                raise ValueError(f"{cid}/{method}: incomplete or failed seeds {counts}")


def _score_blocks(plan, refs, groups, per_case):
    from .referee_v2 import aggregate_reliability, block_split_reference_risk, paired_block_risk_contrast

    for cid, methods in per_case.items():
        available = [m for m in methods if methods[m]["status"].get("ok")]
        if not available:
            continue
        ref = refs.get(cid)
        a, b = refs.block_references(cid)
        var = ref.calibration_var
        runs = {}
        for m in available:
            avail_rows = [r for r in groups[cid, m] if r["status"] not in _NON_APPLICABLE_STATUSES]
            rows = sorted(
                (
                    r
                    for r in avail_rows
                    if r["status"] == "ok"
                    and r.get("functional_means") is not None
                    and np.all(np.isfinite(r["functional_means"]))
                ),
                key=lambda r: r["seed"],
            )
            if not rows:
                continue
            indices = np.array([r["seed"] - plan["base_seed"] for r in rows])
            q = np.stack([r["functional_means"] for r in rows])
            risk = block_split_reference_risk(q, a[indices], b[indices], var, plan["n_draws"])
            scores = risk["bias_ess_f"]
            cell = methods[m]
            block_bess = 1 / np.maximum(risk["block_std_risk"].max(axis=1), 1 / plan["n_draws"])
            by_seed = {int(r["seed"]): float(v) for r, v in zip(rows, block_bess)}
            cell["seed_bias_ess"] = [by_seed.get(seed) for seed in sorted(int(r["seed"]) for r in avail_rows)]
            # Prevent survivor bias (COMPETITOR_FAIRNESS_PROTOCOL §2.3): never publish a
            # surviving-subset aggregate bias_ess or paired contrast when any seed failed.
            expected_n = int(plan.get("n_seeds") or len(avail_rows))
            if len(rows) < len(avail_rows) or len(rows) < expected_n:
                cell["bias_ess"] = None
                continue
            runs[m] = (indices, q)
            cell["reliability"] = aggregate_reliability([cell["reliability"]], risk["bias_ess"])
            cell["bias_ess"] = {
                "bias_ess": risk["bias_ess"], "bias_ess_median": float(np.median(scores)),
                "worst_group": ref.functionals.groups[int(np.argmin(scores))], "reliability": cell["reliability"],
                **{k: risk[k] for k in ("debiased_bias_ess", "mean_std_risk", "worst_bias_share",
                                        "debiased_worst_risk", "debiased_worst_risk_se") if k in risk},
            }
        hero = next((m for m in runs if _is_numenomics_method(m)), None)
        if hero:
            qi, q = runs[hero]
            for m, (pi, p) in runs.items():
                if m == hero:
                    continue
                shared, iq, ip = np.intersect1d(qi, pi, return_indices=True)
                if len(shared):
                    methods[m]["paired_risk_vs_numenomics"] = paired_block_risk_contrast(
                        q[iq], p[ip], a[shared], b[shared], var)


def collect(
    plan: Mapping[str, Any],
    shard_results: Sequence[Mapping[str, Any]],
    *,
    include_quarantined: bool = False,
    max_bytes: int | None = RUN_JSON_MAX_BYTES,
    require_complete: bool = False,
    block_split_ref: bool = False,
    allow_peer_failures: bool | None = None,
    enforce_release_batch: bool | None = None,
    max_window_hours: float = 48.0,
    shard_dir: Path | str | None = None,
    seal_shards: bool = False,
    expected_shard_files: Sequence[Path | str] | None = None,
    thermal_audit_path: Path | str | None = None,
) -> dict[str, Any]:
    """Merge shard results into a compact `run.json` document (including all block evidence).

    Cells of drift-quarantined shards are listed but excluded from aggregates and rankings unless
    `include_quarantined` (recorded in the document as `quarantine_policy`). Shard quarantine is
    always enforced from calibration drift as well as the shard flag, and per-row provenance
    (`session_id`, `engine_sha`, `timestamp_utc`) is preserved in `cell_provenance`.

    For private holdout plans, ALL 4 provenance checks are enforced automatically and cannot be
    bypassed: complete planned shard/cell coverage, single-session/single-SHA/`worker_sha256`
    release batch validation, pre-run eval ledger verification, and write-once raw-shard seal
    verification (`max_drift <= 0.15`), attaching a combined ``release_provenance`` receipt.
    """
    from .referee_v2 import N_SECRET_FUNCTIONALS, aggregate_reliability, rung_ladder

    is_private_plan = bool(plan.get("private_pack")) or any(
        str(c).startswith("priv_") for c in plan.get("case_ids") or ()
    )
    if is_private_plan and enforce_release_batch is False:
        from .provenance import ProvenanceError

        raise ProvenanceError("cannot disable release-batch provenance enforcement on private holdout plans")
    do_enforce_batch = True if is_private_plan else bool(enforce_release_batch)

    batch_report_dict: dict[str, Any] | None = None
    release_provenance_receipt: dict[str, Any] | None = None
    if do_enforce_batch:
        from .provenance import (
            ProvenanceError,
            build_release_provenance_receipt,
            compute_raw_shard_checksums,
            find_eval_ledger_entry,
            validate_release_batch,
            verify_raw_shard_checksums,
        )

        expected_shards = list(range(int(plan.get("n_shards", len(shard_results))))) if is_private_plan else None
        batch_report = validate_release_batch(
            shard_results,
            max_window_hours=max_window_hours,
            expected_methods=plan.get("methods"),
            expected_shards=expected_shards,
            require_multi_peer=len(plan.get("methods") or ()) >= 2,
            require_worker_sha256=True,
        )
        batch_report_dict = batch_report.to_dict()

        if is_private_plan:
            pack = _load_verified_private_pack(plan)
            if shard_dir is None:
                raise ProvenanceError(
                    "private holdout collect() requires shard_dir with sealed raw_shard_checksums.json"
                )
            checksum_manifest = (
                compute_raw_shard_checksums(shard_dir, expected_files=expected_shard_files)
                if seal_shards
                else verify_raw_shard_checksums(shard_dir, expected_files=expected_shard_files)
            )
            sealed_by_shard_idx: dict[int, Path] = {}
            for fname, entry in checksum_manifest.files.items():
                if entry.shard is not None:
                    sealed_by_shard_idx[entry.shard] = checksum_manifest.checksums_path.parent / fname
            collected_shard_indices = {int(sr["shard"]) for sr in shard_results if sr.get("shard") is not None}
            if set(sealed_by_shard_idx) != collected_shard_indices:
                raise ProvenanceError(
                    f"collected shard indices {sorted(collected_shard_indices)} != "
                    f"sealed raw_shard_checksums indices {sorted(sealed_by_shard_idx)}"
                )
            # Minor tightening 1: verify in-memory shard payloads match the sealed files byte/payload-for-payload.
            for sr in shard_results:
                sidx = int(sr["shard"])
                sealed_path = sealed_by_shard_idx[sidx]
                sealed_doc = json.loads(sealed_path.read_text(encoding="utf-8"))
                if json.dumps(sr, sort_keys=True, separators=(",", ":"), default=_json_default) != json.dumps(
                    sealed_doc, sort_keys=True, separators=(",", ":"), default=_json_default
                ):
                    raise ProvenanceError(
                        f"in-memory shard {sidx} payload does not match sealed shard file {sealed_path.name}"
                    )

            # Blocker 2: verify every shard carries matching ledger_entry_sha256 and recorded_at <= batch_start!
            shard_ledger_shas: set[str] = set()
            for idx, sr in enumerate(shard_results):
                prov = sr.get("provenance") if isinstance(sr.get("provenance"), Mapping) else {}
                lsha = prov.get("ledger_entry_sha256")
                if not isinstance(lsha, str) or not lsha.strip():
                    raise ProvenanceError(f"private shard[{idx}] missing provenance.ledger_entry_sha256")
                shard_ledger_shas.add(lsha.strip().lower())
            if len(shard_ledger_shas) != 1:
                raise ProvenanceError(
                    f"mixed provenance.ledger_entry_sha256 across shards: {sorted(shard_ledger_shas)}"
                )
            ledger_sha = next(iter(shard_ledger_shas))
            ledger_record = find_eval_ledger_entry(
                pack.pack_dir,
                release_batch_id=batch_report.release_batch_id,
                numenomics_git_sha=batch_report.numenomics_git_sha,
                split=plan.get("split"),
                plan_id=str(plan["plan_id"]),
                manifest_sha256=pack.manifest_sha256,
                ledger_entry_sha256=ledger_sha,
                batch_start_at=batch_report.window_start,
            )
            release_provenance_receipt = build_release_provenance_receipt(
                ledger_record=ledger_record,
                batch_report=batch_report,
                checksum_manifest=checksum_manifest,
                pack_summary=pack.summary_dict(),
                pack_dir=pack.pack_dir,
            )

    for sr in shard_results:
        if sr.get("plan_id") != plan["plan_id"]:
            raise ValueError(f"shard result for plan {sr.get('plan_id')} does not match plan {plan['plan_id']}")
    strict = require_complete or is_private_plan or bool(plan["budget"].get("package_defaults", False))
    if is_private_plan and allow_peer_failures is True:
        from .provenance import ProvenanceError

        raise ProvenanceError("cannot permit peer failures on private holdout plans")
    permit_peer_failures = (
        (not (require_complete or is_private_plan))
        if allow_peer_failures is None
        else bool(allow_peer_failures)
    )
    block_split_ref = block_split_ref or _uses_block_references(plan)
    planned = {c["cell_id"]: c for c in plan["cells"]}
    rows: list[dict[str, Any]] = []
    quarantined_shards: list[int] = []
    shard_summaries: list[dict[str, Any]] = []
    for sr in shard_results:
        is_q = _shard_is_quarantined(sr)
        if is_q:
            quarantined_shards.append(int(sr["shard"]))
        sr_sid = sr.get("session_id")
        sr_sha = (sr.get("provenance") or {}).get("numenomics_git_sha") if isinstance(sr.get("provenance"), Mapping) else None
        shard_entry: dict[str, Any] = {
            "shard": sr["shard"],
            "calibration": sr["calibration"],
            "quarantined": is_q,
            "cpu_pair": sr.get("cpu_pair"),
            "runtime": sr.get("runtime"),
            "stan_build": sr.get("stan_build"),
        }
        if sr_sid:
            shard_entry["session_id"] = str(sr_sid)
        shard_summaries.append(shard_entry)
        for r in sr["rows"]:
            row_copy: dict[str, Any] = {**r, "quarantined": is_q}
            if not row_copy.get("session_id") and sr_sid:
                row_copy["session_id"] = str(sr_sid)
            if not row_copy.get("engine_sha"):
                inferred_sha = r.get("numenomics_git_sha") or (
                    sr_sha if _is_numenomics_method(str(r.get("method") or "")) else None
                )
                if inferred_sha:
                    row_copy["engine_sha"] = str(inferred_sha)
            rows.append(row_copy)
    seen = Counter(r["cell_id"] for r in rows)
    dupes = sorted(k for k, v in seen.items() if v > 1)
    if dupes:
        raise ValueError(f"duplicate cells across shards: {dupes[:5]}")
    missing = sorted(planned.keys() - set(seen))
    if strict:
        if missing:
            raise ValueError(f"missing seed cells: {missing[:5]}")
        for r in rows:
            expected = planned.get(r["cell_id"])
            if not expected or any(r[k] != expected[k] for k in ("case_id", "method", "seed")):
                raise ValueError(f"seed cell does not match plan: {r['cell_id']}")
            if r["status"] in _NON_APPLICABLE_STATUSES:
                continue
            if permit_peer_failures and not _is_numenomics_method(str(r["method"])):
                continue
            if (r["status"] != "ok" or (r.get("verdict") or {}).get("status") != "ok"
                    or np.shape(r.get("functional_means")) != (N_SECRET_FUNCTIONALS,) or not np.isfinite(r["functional_means"]).all()):
                raise ValueError(f"{r['cell_id']}: runtime failure or invalid draws ({r['status']}), fix and rerun")
    raw_tau = float(plan["budget"].get("max_seconds", DEFAULT_BUDGET["max_seconds"]))
    if raw_tau > 0.0 and math.isfinite(raw_tau):
        tau = raw_tau
    else:
        obs_walls = [
            float(r["wall_seconds"])
            for r in rows
            if (include_quarantined or not r["quarantined"])
            and isinstance(r.get("wall_seconds"), (int, float))
            and math.isfinite(float(r["wall_seconds"]))
            and float(r["wall_seconds"]) > 0.0
        ]
        tau = max(obs_walls) if obs_walls else 1.0
    _, _, std_rung, prec_rung = rung_ladder(int(plan["n_draws"]))
    # Rungs were already scored by the workers. Only the frozen functional basis is needed here.
    refs = RefereeCache({**plan, "block_split_ref": block_split_ref}, n_null=20)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if include_quarantined or not r["quarantined"]:
            groups[(r["case_id"], r["method"])].append(r)
    per_cell: dict[str, Any] = {}
    for (cid, m), rs in sorted(groups.items()):
        status = Counter(r["status"] for r in rs)
        avail = [r for r in rs if r["status"] not in _NON_APPLICABLE_STATUSES]
        if not avail:
            per_cell.setdefault(cid, {})[m] = {"n": len(rs), "status": dict(status), "reliability": None}
            continue
        rels = [
            r["verdict"]["reliability"]
            for r in avail
            if isinstance(r.get("verdict"), Mapping) and r["verdict"].get("reliability") is not None
        ]
        rel = aggregate_reliability(rels) if rels else "abstain"
        bias = None
        if not block_split_ref:
            verdict_rows = [_verdict_from_row(r, int(plan["n_draws"])) for r in avail if isinstance(r.get("verdict"), Mapping)]
            if verdict_rows:
                rep = refs.get(cid).bias_ess(verdict_rows)
                bias = {"bias_ess": rep.bias_ess, "bias_ess_median": rep.bias_ess_median, "worst_group": rep.worst_group, "reliability": rep.reliability}
                rel = aggregate_reliability([rel, rep.reliability])
        rung_counts = Counter(((r.get("verdict") or {}).get("rung") or "none") for r in avail)
        eval_vals = [int(r["evals"]) for r in avail if r.get("evals") is not None and int(r["evals"]) > 0]
        wall_vals = [
            float(r["wall_seconds"])
            for r in avail
            if isinstance(r.get("wall_seconds"), (int, float)) and math.isfinite(float(r["wall_seconds"]))
        ]
        n_rel_vals = [int((r.get("verdict") or {}).get("n_rel") or 0) for r in avail]
        per_cell.setdefault(cid, {})[m] = {
            "n": len(rs),
            "status": dict(status),
            "reliability": rel,
            "rungs": dict(rung_counts),
            "median_n_rel": float(np.median(n_rel_vals)) if n_rel_vals else 0.0,
            "median_wall_s": float(np.median(wall_vals)) if wall_vals else 0.0,
            "median_evals": float(np.median(eval_vals)) if eval_vals else None,
            "rmst_s": _rmst_for(avail, tau, min_n_rung=std_rung),
            "rmst_precision_s": _rmst_for(avail, tau, min_n_rung=prec_rung),
            "bias_ess": bias,
        }
        avail_sorted = sorted(avail, key=lambda r: int(r["seed"]))
        cell = per_cell[cid][m]
        cell["seed_reliability"] = [
            (r.get("verdict") or {}).get("reliability") or "abstain"
            for r in avail_sorted
        ]
        if block_split_ref or any(r.get("diag_clean") is not None or r.get("divs_unreported") is True for r in avail_sorted):
            cell["seed_rung"] = [((r.get("verdict") or {}).get("rung") or "none") for r in avail_sorted]
            cell["seed_diag_clean"] = [r.get("diag_clean") for r in avail_sorted]
        for field in ("pareto_k", "kish_ess"):
            if any(field in r for r in avail_sorted):
                cell["seed_" + field] = [r.get(field) for r in avail_sorted]
        for field in (*_PHASE_FIELDS, "jit_seconds"):
            values = [r[field] for r in avail if r.get(field) is not None]
            if values:
                cell["median_" + field.replace("_seconds", "_s")] = float(np.median(values))
        sample_vals = [
            float(r["sample_seconds"] if r.get("sample_seconds") is not None else r["sampling_seconds"])
            for r in avail
            if r.get("sample_seconds") is not None or r.get("sampling_seconds") is not None
        ]
        if sample_vals:
            cell["median_sample_s"] = float(np.median(sample_vals))
        total_vals = [float(r["total_seconds"]) for r in avail if r.get("total_seconds") is not None]
        if total_vals:
            cell["median_total_s"] = float(np.median(total_vals))
        seed_divs = [int(r["divergences"]) if r.get("divergences") is not None else None for r in avail_sorted]
        if any(v is not None for v in seed_divs):
            per_cell[cid][m]["seed_divs"] = seed_divs
            per_cell[cid][m]["median_divs"] = float(np.median([v for v in seed_divs if v is not None]))
        elif any(r.get("divs_unreported") is True for r in avail_sorted):
            per_cell[cid][m]["divs_unreported"] = True
        seed_td_hits = [int(r["max_treedepth_hits"]) if r.get("max_treedepth_hits") is not None else None for r in avail_sorted]
        if any(v is not None for v in seed_td_hits):
            per_cell[cid][m]["seed_max_treedepth_hits"] = seed_td_hits
            per_cell[cid][m]["median_max_treedepth_hits"] = float(np.median([v for v in seed_td_hits if v is not None]))
        seed_td_pct = [float(r["max_treedepth_pct"]) if r.get("max_treedepth_pct") is not None else None for r in avail_sorted]
        if any(v is not None for v in seed_td_pct):
            per_cell[cid][m]["seed_max_treedepth_pct"] = seed_td_pct
            per_cell[cid][m]["median_max_treedepth_pct"] = float(np.median([v for v in seed_td_pct if v is not None]))
        seed_rhat = [float(r["max_rhat"]) if r.get("max_rhat") is not None else None for r in avail_sorted]
        if any(v is not None for v in seed_rhat):
            per_cell[cid][m]["seed_max_rhat"] = seed_rhat
            per_cell[cid][m]["median_max_rhat"] = float(np.median([v for v in seed_rhat if v is not None]))
        for field in ("min_ess_bulk", "min_ess_tail", "functional_max_rhat", "weight_max_rhat", *_EFFICIENCY_FIELDS):
            vals = [float(r[field]) if r.get(field) is not None else None for r in avail_sorted]
            if any(v is not None for v in vals):
                per_cell[cid][m][f"seed_{field}"] = vals
                per_cell[cid][m][f"median_{field}"] = float(np.median([v for v in vals if v is not None]))
        if any("converged" in r for r in avail_sorted):
            per_cell[cid][m]["seed_converged"] = [r.get("converged") for r in avail_sorted]
        rss_vals = [float(r["max_rss_mb"]) if r.get("max_rss_mb") is not None else None for r in avail_sorted]
        if any(v is not None for v in rss_vals):
            fin_rss = [v for v in rss_vals if v is not None]
            per_cell[cid][m]["seed_max_rss_mb"] = rss_vals
            per_cell[cid][m]["median_max_rss_mb"] = round(float(np.median(fin_rss)), 3)
            per_cell[cid][m]["max_rss_mb"] = round(float(max(fin_rss)), 3)
        for t_field in ("time_to_400_min_ess_warm_s", "time_to_400_min_ess_cold_s"):
            if any(t_field in r for r in avail_sorted):
                t_vals = [float(r[t_field]) if r.get(t_field) is not None else None for r in avail_sorted]
                per_cell[cid][m][f"seed_{t_field}"] = t_vals
                # Anti-survivor-bias: require all available seeds to converge with positive ESS.
                if t_vals and all(v is not None for v in t_vals):
                    per_cell[cid][m][t_field] = round(float(np.median(t_vals)), 6)  # type: ignore[arg-type]
                else:
                    per_cell[cid][m][t_field] = None
        for field in ("functional_diag_clean", "weight_diag_clean"):
            if any(r.get(field) is not None for r in avail_sorted):
                per_cell[cid][m][f"seed_{field}"] = [r.get(field) for r in avail_sorted]
        sources = sorted({str(r["evals_source"]) for r in avail if r.get("evals_source")})
        if len(sources) == 1:
            per_cell[cid][m]["evals_source"] = sources[0]
        elif len(sources) > 1:
            per_cell[cid][m]["evals_source"] = "+".join(sources)
        scopes = sorted({str(r["evals_scope"]) for r in avail if r.get("evals_scope")})
        if len(scopes) == 1:
            per_cell[cid][m]["evals_scope"] = scopes[0]
        elif len(scopes) > 1:
            per_cell[cid][m]["evals_scope"] = "+".join(scopes)
        samp_lf_vals = [int(r["sampling_leapfrog_evals"]) for r in avail if r.get("sampling_leapfrog_evals") is not None]
        if samp_lf_vals:
            per_cell[cid][m]["median_sampling_leapfrog_evals"] = float(np.median(samp_lf_vals))
        grad_vals = [int(r["grad_evals"]) for r in avail if int(r.get("grad_evals") or 0) > 0]
        if grad_vals:
            per_cell[cid][m]["median_grad_evals"] = float(np.median(grad_vals))
        dens_vals = [int(r["density_evals"]) for r in avail if int(r.get("density_evals") or 0) > 0]
        if dens_vals:
            per_cell[cid][m]["median_density_evals"] = float(np.median(dens_vals))
        routing = routing_summary(avail)
        if routing:
            per_cell[cid][m]["routing"] = routing
        diag_summary = diagnostics_summary(avail)
        if diag_summary:
            per_cell[cid][m]["diagnostics"] = diag_summary
            if diag_summary.get("access_contract"):
                per_cell[cid][m]["access_contract"] = diag_summary["access_contract"]
        ac_vals = sorted({str(r["access_contract"]) for r in avail if r.get("access_contract")})
        if ac_vals and "access_contract" not in per_cell[cid][m]:
            per_cell[cid][m]["access_contract"] = ac_vals[0] if len(ac_vals) == 1 else "+".join(ac_vals)
        wr_vals = [int(r["worker_reported_evals"]) for r in avail if r.get("worker_reported_evals") is not None]
        if wr_vals:
            per_cell[cid][m]["median_worker_reported_evals"] = float(np.median(wr_vals))
        md_vals = [int(r["meter_evals_diff"]) for r in avail if r.get("meter_evals_diff") is not None]
        if md_vals:
            per_cell[cid][m]["median_meter_evals_diff"] = float(np.median(md_vals))
        preds = [
            r["diagnostics"]["predictive_summary"] for r in avail
            if r["status"] == "ok" and isinstance((r.get("diagnostics") or {}).get("predictive_summary"), Mapping)
        ]
        if preds and len(preds) == len(rs):
            # A surviving seed cannot stand in for a timeout or non-finite score.
            per_cell[cid][m]["predictive_summary"] = {
                k: float(np.median([p[k] for p in preds]))
                for k in (
                    "elpd",
                    "mean_nll",
                    "brier",
                    "accuracy",
                    "ece",
                    "rmse",
                    "coverage90",
                    "nll_gain_per_s",
                    "ece_gain_per_s",
                    "nll_x_wall_s",
                    "ece_x_wall_s",
                )
                if all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k]) for p in preds)
            }
        compile_s = [float(r["compile_seconds"]) for r in avail if r.get("compile_seconds") is not None]
        if compile_s:
            per_cell[cid][m]["median_compile_s"] = float(np.median(compile_s))
    if block_split_ref:
        _score_blocks(plan, refs, groups, per_cell)
    from .diagnostics import RHAT_CONVERGENCE_THRESHOLD, compute_time_to_400_bias_ess
    from .friends_targets import functional_bnn_score_summary, is_friends_bnn
    from .open_ended import suite_cell_open_score

    def _bias_ess_seed_convergence_gate(cell_rows: Sequence[Mapping[str, Any]], expected_n: int) -> tuple[bool, float | None]:
        """Require EVERY seed to be `ok` with positive convergence evidence (no missing/divergent/non-finite R-hat or failed Pareto-k)."""
        if not cell_rows or len(cell_rows) < expected_n:
            return False, None
        has_any_conv = any(r.get("converged") is not None for r in cell_rows)
        has_any_rhat = any("max_rhat" in r for r in cell_rows)
        has_any_pareto = any("pareto_k" in r for r in cell_rows)
        if not (has_any_conv or has_any_rhat or has_any_pareto):
            return False, None
        worst_rhat: float | None = None
        for r in cell_rows:
            if r.get("status") != "ok":
                return False, None
            conv = r.get("converged")
            if conv is False:
                return False, None
            if has_any_conv and conv is not True:
                return False, None
            has_seed_evidence = conv is True
            if has_any_rhat:
                rh = r.get("max_rhat")
                if (
                    rh is None
                    or isinstance(rh, bool)
                    or not isinstance(rh, (int, float))
                    or not math.isfinite(float(rh))
                    or float(rh) > RHAT_CONVERGENCE_THRESHOLD
                ):
                    return False, None
                worst_rhat = float(rh) if worst_rhat is None else max(worst_rhat, float(rh))
                has_seed_evidence = True
            if has_any_pareto:
                pk = r.get("pareto_k")
                if (
                    pk is None
                    or isinstance(pk, bool)
                    or not isinstance(pk, (int, float))
                    or not math.isfinite(float(pk))
                    or float(pk) > 0.5
                ):
                    return False, None
                has_seed_evidence = True
            if not has_seed_evidence:
                return False, None
        return True, worst_rhat

    rankings = {}
    for cid, ms in per_cell.items():
        for m_name, cell in ms.items():
            if sum(cell["status"].get(s, 0) for s in _NON_APPLICABLE_STATUSES) != cell["n"]:
                b_obj = cell.get("bias_ess")
                b_val = b_obj.get("bias_ess") if isinstance(b_obj, Mapping) else None
                cell_avail = [r for r in groups[(cid, m_name)] if r["status"] not in _NON_APPLICABLE_STATUSES]
                expected_n = max(int(cell["n"]), int(plan.get("n_seeds") or 0))
                all_seeds_ok = cell.get("status") == {"ok": cell["n"]} and len(cell_avail) >= expected_n
                seeds_converged, worst_rhat = _bias_ess_seed_convergence_gate(cell_avail, expected_n)
                cell["time_to_400_bias_ess_s"] = compute_time_to_400_bias_ess(
                    bias_ess=b_val,
                    wall_seconds=cell.get("median_wall_s"),
                    sampling_seconds=cell.get("median_sampling_s", cell.get("median_sample_s")),
                    converged=seeds_converged,
                    max_rhat=worst_rhat,
                    status="ok" if all_seeds_ok else "failed",
                )
                if is_friends_bnn(cid):
                    cell["functional_bnn"] = functional_bnn_score_summary(cell, case_id=cid)
                cell["open_score"] = suite_cell_open_score(cell)
        scored = {m: v["bias_ess"]["bias_ess"] for m, v in ms.items()
                  if v.get("bias_ess") and v["status"] == {"ok": v["n"]}}
        rankings[cid] = sorted(scored, key=scored.get, reverse=True)
    numenomics_git_sha, worker_sha256 = _extract_worker_provenance(
        plan.get("methods") or (),
        plan.get("budget"),
        rows=rows,
        shards=shard_results,
    )
    cell_provenance: dict[str, dict[str, Any]] = {}
    for r in rows:
        prov: dict[str, Any] = {}
        for pkey in ("session_id", "engine_sha", "timestamp_utc"):
            if r.get(pkey) is not None:
                prov[pkey] = str(r[pkey])
        if prov:
            cell_provenance[str(r["cell_id"])] = prov
    doc: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "plan_id": plan["plan_id"],
        **({"session_id": str(plan["session_id"])} if plan.get("session_id") else {}),
        "split": plan.get("split"),
        "hardware_profile": hardware_profile(int(plan["budget"].get("threads", DEFAULT_THREADS))),
        "numenomics_git_sha": numenomics_git_sha,
        "worker_sha256": worker_sha256,
        "budget": {k: plan["budget"][k] for k in _COLLECTED_BUDGET_KEYS if k in plan["budget"]},
        "n_draws": plan["n_draws"],
        "n_seeds": plan.get("n_seeds"),
        "methods": plan["methods"],
        "case_ids": plan["case_ids"],
        "n_cells_planned": len(planned),
        "n_cells_collected": len(rows),
        "missing_cells": missing[:50],
        "n_missing": len(missing),
        "quarantined_shards": sorted(quarantined_shards),
        "quarantine_policy": "included" if include_quarantined else "excluded",
        "drift_limit": DRIFT_LIMIT,
        "shards": shard_summaries,
        "per_case": per_cell,
        "rankings": rankings,
        "cells": [
            [
                r["cell_id"],
                r["status"],
                (r.get("verdict") or {}).get("rung"),
                (r.get("verdict") or {}).get("n_rel"),
                round(float(r["wall_seconds"]), 4) if isinstance(r.get("wall_seconds"), (int, float)) and math.isfinite(float(r["wall_seconds"])) else 0.0,
                int(r["evals"]) if r.get("evals") is not None else None,
                int(r["quarantined"]),
            ]
            for r in rows
        ],
        "cells_columns": ["cell_id", "status", "rung", "n_rel", "wall_s", "evals", "quarantined"],
    }
    if cell_provenance:
        doc["cell_provenance"] = cell_provenance
    active_rows = [r for r in rows if include_quarantined or not r["quarantined"]]
    if active_rows:
        from .thermal_telemetry import compute_thermal_audit

        thermal_audit = compute_thermal_audit(active_rows)
        if not thermal_audit.get("skipped_no_sensors"):
            doc["thermal_audit"] = thermal_audit
            if thermal_audit_path is not None:
                audit_p = Path(thermal_audit_path)
                audit_p.parent.mkdir(parents=True, exist_ok=True)
                audit_p.write_text(
                    json.dumps(thermal_audit, indent=2, default=_json_default) + "\n",
                    encoding="utf-8",
                )
    if block_split_ref:
        doc["budget"]["block_split_ref"] = True
    if plan.get("private_pack"):
        pp = plan["private_pack"]
        doc["private_pack"] = {
            k: pp[k]
            for k in ("pack_id", "pack_version", "manifest_sha256", "salted")
            if k in pp
        }
    if batch_report_dict is not None:
        doc["release_batch"] = batch_report_dict
    if release_provenance_receipt is not None:
        doc["release_provenance"] = release_provenance_receipt
    result = enforce_size(doc, limit=max_bytes) if max_bytes is not None else doc
    verify_quarantine_integrity(result)
    if strict:
        assert_no_runtime_failures(result, allow_peer_failures=permit_peer_failures)
    return result


def diagnostics_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Compact auditable per-cell/per-case summary of Cascade v0.6 white-box & meter fields."""
    diags = [r["diagnostics"] for r in rows if isinstance(r.get("diagnostics"), Mapping)]
    if not diags and not any(r.get("access_contract") or r.get("meter_evals_diff") is not None for r in rows):
        return None
    out: dict[str, Any] = {}
    for key in ("cascade_version", "output_contract", "access_contract", "evals_source"):
        vals = sorted({str(d[key]) for d in diags if d.get(key) is not None})
        if not vals and key in ("access_contract", "evals_source"):
            vals = sorted({str(r[key]) for r in rows if r.get(key) is not None})
        if vals:
            out[key] = vals[0] if len(vals) == 1 else "+".join(vals)
    wb_vals = [d["whitebox_active"] for d in diags if isinstance(d.get("whitebox_active"), bool)]
    if wb_vals:
        out["whitebox_active"] = all(wb_vals) if all(wb_vals) or not any(wb_vals) else "mixed"
    for key in ("whitebox_lift_level",):
        vals = sorted({str(d[key]) for d in diags if d.get(key) is not None})
        if vals:
            out[key] = vals[0] if len(vals) == 1 else "+".join(vals)
    for key in (
        "whitebox_affine_peeled",
        "whitebox_funnel_edges",
        "whitebox_schur_eliminated",
        "worker_reported_evals",
        "meter_evals_diff",
    ):
        nums = [
            float(d[key]) for d in diags
            if isinstance(d.get(key), (int, float)) and not isinstance(d.get(key), bool) and math.isfinite(float(d[key]))
        ]
        if not nums and key in ("worker_reported_evals", "meter_evals_diff"):
            nums = [
                float(r[key]) for r in rows
                if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool) and math.isfinite(float(r[key]))
            ]
        if nums:
            med = float(np.median(nums))
            out[key] = int(med) if med.is_integer() else round(med, 3)
    return out or None


def routing_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Stage-A routing summary over the `diagnostics` of a method's rows (numenomics only)."""
    diags = [r["diagnostics"] for r in rows if r.get("diagnostics") and "kernel" in r["diagnostics"]]
    if not diags:
        return None

    def med(key: str) -> float | None:
        vals = [float(d[key]) for d in diags if isinstance(d.get(key), (int, float))]
        return float(np.median(vals)) if vals else None

    return {
        "n": len(diags),
        "kernel": dict(Counter(str(d.get("kernel")) for d in diags)),
        "cgtt_declined_at_stage0": sum(bool(d.get("cgtt_declined_at_stage0")) for d in diags),
        "median_cgtt_rank": med("cgtt_rank"),
        "median_harmonic_rank": med("harmonic_rank"),
        "median_thin": med("thin"),
        "median_warmup_evals": med("warmup_evals"),
        "median_total_evals": med("total_evals"),
    }


def enforce_size(doc: dict[str, Any], limit: int = RUN_JSON_MAX_BYTES) -> dict[str, Any]:
    """Drop per-cell rows, then shard runtime detail, until the document fits under `limit` bytes."""
    if len(dump_run(doc)) <= limit:
        return doc
    doc = {**doc, "cells": [], "cells_truncated": True}
    if len(dump_run(doc)) <= limit:
        return doc
    doc["shards"] = [{"shard": s["shard"], "calibration": s["calibration"]} for s in doc["shards"]]
    if len(dump_run(doc)) > limit:
        raise ValueError(f"run.json would exceed {limit} bytes even without per-cell rows")
    return doc


def dump_run(doc: Mapping[str, Any]) -> bytes:
    return (json.dumps(doc, separators=(",", ":"), default=_json_default) + "\n").encode("utf-8")


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(type(o).__name__)


# ---------------------------------------------------------------------------
# Remote (Colab) shard execution
# ---------------------------------------------------------------------------


REMOTE_ROOT = "/content/apin_run"
# `colab upload` does not create parent directories: uploads land flat in /content and the
# kernel moves them into REMOTE_ROOT.
REMOTE_UPLOAD_PREFIX = "/content/apin_run_"


def remote_worker_source(shard_name: str, out_name: str, submissions: Sequence[str] = ()) -> str:
    """Kernel source for `colab exec`: unpack, run one shard with a scrubbed env, pack the result.

    The source is linted by `harness.verify_policy` (no Drive, no userdata, no secret env names).
    """
    return (
        "import os, shutil, subprocess, sys\n"
        f"root = {REMOTE_ROOT!r}\n"
        "os.makedirs(root, exist_ok=True)\n"
        f"shutil.move({REMOTE_UPLOAD_PREFIX + shard_name!r}, root + '/{shard_name}')\n"
        + "".join(f"shutil.move({REMOTE_UPLOAD_PREFIX + n!r}, root + '/{n}')\n" for n in submissions)
        +
        f"subprocess.run(['tar', 'xzf', {REMOTE_UPLOAD_PREFIX + 'apin.tgz'!r}, '-C', root], check=True)\n"
        "from importlib import import_module\n"
        "sys.path.insert(0, root + '/apin')\n"
        "env = import_module('harness.verify_policy').scrubbed_env(threads=1)\n"
        "env['PYTHONPATH'] = root + '/apin'\n"
        f"cmd = [sys.executable, '-m', 'apin_eval.eval_orchestrator', 'worker', root + '/{shard_name}', '--out', root + '/{out_name}', '--work', root + '/work']\n"
        "p = subprocess.run(cmd, env=env, cwd=root + '/apin', capture_output=True, text=True)\n"
        "print(p.stdout[-4000:]); print(p.stderr[-4000:], file=sys.stderr)\n"
        "print('WORKER_EXIT', p.returncode)\n"
        f"shutil.copy(root + '/{out_name}', {REMOTE_UPLOAD_PREFIX + out_name!r})\n"
    )


@dataclass
class RemoteShardRun:
    session: ColabSession
    shard_file: Path
    apin_tgz: Path
    result_path: Path
    commands: list[list[str]] = field(default_factory=list)


def run_shard_on_colab(session: ColabSession, shard_file: Path, apin_tgz: Path, result_path: Path, *, timeout: float = 900.0, create: bool = True, dry_run: bool = False) -> RemoteShardRun:
    """Create the session, run one shard, download its result and always stop the named session."""
    from harness.verify_policy import require_clean_source

    run = RemoteShardRun(session, shard_file, apin_tgz, result_path)
    doc = json.loads(Path(shard_file).read_text(encoding="utf-8"))
    local_subs = sorted({c["method"] for c in doc["cells"] if c["method"].startswith("submission:")})
    sub_names = [f"submission_{i:02d}.py" for i in range(len(local_subs))]
    if local_subs:  # the VM sees submissions at REMOTE_ROOT/<name>; method ids stay unchanged
        doc["submission_paths"] = {m: f"{REMOTE_ROOT}/{n}" for m, n in zip(local_subs, sub_names, strict=True)}
        shard_file = Path(tempfile.mkdtemp(prefix="apin-shard-")) / Path(shard_file).name
        shard_file.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    src = remote_worker_source(shard_file.name, "shard_result.json", sub_names)
    require_clean_source(src, label="remote worker source")
    src_file = Path(tempfile.mkdtemp(prefix="apin-colab-")) / "worker_exec.py"
    src_file.write_text(src, encoding="utf-8")
    steps = ([session.new_cmd()] if create else []) + [
        session.upload_cmd(apin_tgz, f"{REMOTE_UPLOAD_PREFIX}apin.tgz"),
        session.upload_cmd(shard_file, f"{REMOTE_UPLOAD_PREFIX}{shard_file.name}"),
        *(session.upload_cmd(m.split(":", 1)[1], f"{REMOTE_UPLOAD_PREFIX}{n}") for m, n in zip(local_subs, sub_names, strict=True)),
        session.exec_cmd(src_file, timeout=timeout),
        session.download_cmd(f"{REMOTE_UPLOAD_PREFIX}shard_result.json", result_path),
    ]
    run.commands = steps + [session.stop_cmd()]
    if dry_run:
        return run
    try:
        for cmd in steps:
            run_cmd(cmd, timeout=timeout + 120)
    finally:
        run_cmd(session.stop_cmd(), timeout=120, check=False)
    return run


SPINE_PACK: tuple[str, ...] = ("apin_eval", "harness", "models", "scripts", "tests", "pyproject.toml", "conftest.py")
RUNNER_PACK: tuple[str, ...] = ("apin_eval", "harness", "pyproject.toml")


def pack_apin(apin_root: Path | str, out: Path | str, *, keep: Sequence[str] = SPINE_PACK) -> Path:
    """Tarball of the Python spine (no target/, no .git, no caches, no secrets files)."""
    import tarfile

    root = Path(apin_root).resolve()
    skip_parts = {"__pycache__", ".pytest_cache", "target", ".git", "node_modules"}

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = set(Path(ti.name).parts)
        if parts & skip_parts or Path(ti.name).name in (".env", "credentials.json"):
            return None
        return ti

    out = Path(out)
    with tarfile.open(out, "w:gz") as tf:
        for k in keep:
            p = root / k
            if p.exists():
                tf.add(p, arcname=f"apin/{k}", filter=_filter)
    return out


# ---------------------------------------------------------------------------
# CLI (also used by remote/isolated workers: `python -m apin_eval.eval_orchestrator worker ...`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m apin_eval.eval_orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker", help="run one shard file and write a shard result")
    w.add_argument("shard_file", type=Path)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "apin-worker")
    w.add_argument("--prewarm-seconds", type=float, default=0.0, help="steady-state FP64 pre-warm seconds before timing (default 0.0)")
    pc = sub.add_parser("peer-cell", help="internal: run one isolated in-process peer cell")
    pc.add_argument("request_file", type=Path)
    pc.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "peer-cell":
        return _run_peer_cell_cli(a.request_file, a.out_dir)
    if a.cmd == "worker":
        from harness.verify_policy import PolicyViolation, assert_env_scrubbed

        try:
            assert_env_scrubbed(os.environ)
        except PolicyViolation as exc:
            print(f"refusing to run: {exc}")
            return 3
        doc = json.loads(a.shard_file.read_text(encoding="utf-8"))
        res = run_worker(doc, a.work, prewarm_seconds=float(a.prewarm_seconds))
        a.out.write_bytes(dump_run(res))
        print(json.dumps({"shard": res["shard"], "rows": len(res["rows"]), "drift": res["calibration"]["drift"], "quarantined": res["quarantined"]}))
        return 0
    return 2


def shell_join(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


__all__ = [
    "BASELINE_METHODS",
    "DEFAULT_BUDGET",
    "DRIFT_LIMIT",
    "PEER_METHODS",
    "RUN_JSON_MAX_BYTES",
    "Cell",
    "CellBudget",
    "ColabAssignmentBlockedError",
    "ColabSession",
    "RefereeCache",
    "assert_no_runtime_failures",
    "DEFAULT_SOTA_N_DRAWS",
    "bench_salt",
    "bench_secret",
    "calibration_drift",
    "calibration_probe",
    "collect",
    "cpu_pairs",
    "dump_run",
    "enforce_size",
    "hardware_profile",
    "is_peer_method",
    "latin_square_orders",
    "make_plan",
    "pack_apin",
    "pinned_to",
    "plan_for_split",
    "remote_worker_source",
    "resolve_split_cases",
    "routing_summary",
    "run_cmd",
    "run_method_cell",
    "run_shard_on_colab",
    "run_worker",
    "score_cell",
    "shard_cells",
    "shell_join",
    "sota_bakeoff_budget",
    "stop_session_cmd",
    "verify_quarantine_integrity",
    "write_shard",
]


if __name__ == "__main__":
    raise SystemExit(main())
