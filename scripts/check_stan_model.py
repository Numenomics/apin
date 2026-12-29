#!/usr/bin/env python3
"""1-command verifier and head-to-head benchmark for arbitrary `.stan` + `.json` models.

Given any user `.stan` program and optional `.json` data file, this script:
  1. Verifies exact log-density and gradient parity between zero-`stanc` Numenomics
     (`num_bench --stan-import`) and BridgeStan (`propto=False, jacobian=True`) across
     random unconstrained probes (handling `matrix`, `simplex`, `ordered`, and extra
     generated quantities cleanly). If the model uses constructs outside the zero-`stanc`
     `.num` subset, explicitly reports `StanImportError::Unsupported` and falls back to
     BridgeStan-backed Numenomics (`numenomics-worker` / `stan_bench`). If Pass 4 reduces
     dimension and unreduced `--regime blackbox` probing is unavailable, fails closed as
     `not_verified_reduced` rather than falsely claiming parity.
  2. Unless `--parity-only` is set, runs CmdStan (default diagonal HMC/NUTS with tuned
     host flags, pre-warmed shared toolchain, `save_warmup=0`, and identical CPU pinning
     and timeout limits) and Numenomics Cascade head-to-head, reporting:
       - `compile_s`, `sampling_s` (incl. warmup for both samplers, incl. constraining),
         and compile-inclusive `total_wall_s` separately
       - Stan diagnostics: `min_ess_bulk`, `min_ess_bulk/s`, `min_ess_tail`,
         `min_ess_tail/s`, `max_rhat`, `divergences` (excluding structural zero-variance
         constants such as Cholesky `L.1.1`/`L.1.2` and listing them explicitly)
       - Posterior agreement across ALL constrained parameters:
         `max |mean_num - mean_stan| / sd_stan`, MC-error-normalized
         `max |mean_num - mean_stan| / sqrt(mcse_num^2 + mcse_stan^2)`, and
         `max |sd_num - sd_stan| / sd_stan`
       - Explicit pass/fail verdict with distinct non-zero exit codes on parity failure,
         unchecked parity, or posterior/diagnostic disagreement.
  3. Prints a self-contained Markdown verification report and optionally writes a strict
     RFC-8259 JSON receipt (`--json-out`).

All errors, unchecked states, and fallbacks are reported explicitly; checks are never
silently skipped or passed without verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

APIN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APIN_ROOT.parent
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))
if str(APIN_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(APIN_ROOT / "scripts"))

from apin_eval.baselines._meter import compile_real_model
from apin_eval.baselines.cmdstan import (
    CmdStanUnavailableError,
    cmdstan_version_and_sha,
    discover_cmdstan_path,
    run_cmdstan_baseline,
    run_process_group,
)
from apin_eval.baselines.numenomics_adapter import (
    THREAD_ENV_VARS,
    NumenomicsUnavailableError,
    _is_clean_stan_import_refusal,
    _prepare_pinned_command,
    compact_diagnostics,
    pinned_cpus,
    run_numenomics_native,
)
from apin_eval.diagnostics import compute_bulk_tail_ess, rank_normalized_split_rhat
from apin_eval.stan_toolchain import MAKE_LOCAL, STANC_ARGS, tuned_tree
from harness.v2_ipc import ProtocolError, decode_approx_v2_result
from verify_num_bridgestan_parity import (
    _NumBenchError,
    _assert_finite_array,
    _assert_finite_probe,
    _assert_finite_scalar,
    _name_permutation,
    _ordered_softplus_to_exp,
    _row_major_block_names,
    _sha256,
    _simplex_sb_to_ilr,
)

DEFAULT_NUM_BENCH_CANDIDATES: tuple[Path, ...] = (
    WORKSPACE_ROOT / "numenomics" / "target" / "release" / "num_bench",
    WORKSPACE_ROOT / "numenomics" / "target" / "debug" / "num_bench",
)
DEFAULT_WORKER_CANDIDATES: tuple[Path, ...] = (
    WORKSPACE_ROOT / "numenomics" / "target" / "release" / "numenomics-worker",
    WORKSPACE_ROOT / "numenomics" / "target" / "debug" / "numenomics-worker",
)
DEFAULT_STAN_BENCH_CANDIDATES: tuple[Path, ...] = (
    WORKSPACE_ROOT / "numenomics" / "target" / "release" / "stan_bench",
    WORKSPACE_ROOT / "numenomics" / "target" / "debug" / "stan_bench",
)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_UNAVAILABLE = 2
EXIT_UNSUPPORTED_PARITY_ONLY = 3
EXIT_AGREEMENT_FAIL = 4

_STRICT_UNSUPPORTED_PREFIXES: tuple[str, ...] = (
    "stan-import failed: unsupported Stan construct",
    "numenomics-worker: stan-import failed: unsupported Stan construct",
    "numenomics-worker failed: stan-import failed: unsupported Stan construct",
    "num_bench failed: stan-import failed: unsupported Stan construct",
    "StanImportError::Unsupported",
    "num_bench failed: StanImportError::Unsupported",
    "numenomics-worker failed: StanImportError::Unsupported",
)


# ---------------------------------------------------------------------------
# Pure helper functions (CLI parsing, Stan param inspection, math, rendering)
# ---------------------------------------------------------------------------


def parse_rebase_1based(raw_values: Sequence[str] | None) -> list[str]:
    """Parse comma-separated and/or repeated `--rebase-1based` variable names."""
    if not raw_values:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        for tok in str(item).split(","):
            name = tok.strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "1-command arbitrary .stan verifier: BridgeStan log-density/gradient parity "
            "+ head-to-head CmdStan vs Numenomics Cascade sampling benchmark."
        )
    )
    ap.add_argument("--stan", type=Path, required=True, help="Path to user .stan model file")
    ap.add_argument("--data", type=Path, default=None, help="Path to .json data file (optional for data-free models)")
    ap.add_argument("--chains", type=int, default=4, help="Number of chains for both samplers (default: 4)")
    ap.add_argument("--warmup", type=int, default=500, help="Warmup iterations per chain for CmdStan (default: 500)")
    ap.add_argument("--draws", type=int, default=1000, help="Post-warmup draws per chain for both samplers (default: 1000)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for probes and sampling (default: 42)")
    ap.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for both samplers (default: min(chains, host CPUs))",
    )
    ap.add_argument(
        "--rebase-1based",
        action="append",
        default=None,
        help="Comma-separated 1-based Stan index data variables to rebase to 0-based for native .num import (e.g. group,county_idx)",
    )
    ap.add_argument(
        "--parity-only",
        action="store_true",
        help="Run only BridgeStan vs native --stan-import log-density/gradient parity check (skip sampling)",
    )
    ap.add_argument(
        "--n-probes",
        type=int,
        default=8,
        help="Number of random unconstrained parity probes (must be >= 2; default: 8)",
    )
    ap.add_argument("--parity-tol", type=float, default=1e-10, help="Relative tolerance for parity check (default: 1e-10)")
    ap.add_argument(
        "--mean-z-thresh",
        type=float,
        default=5.0,
        help="MC-error-normalized mean agreement threshold |dmean|/sqrt(mcse_num^2+mcse_stan^2) (default: 5.0)",
    )
    ap.add_argument(
        "--sd-rel-thresh",
        type=float,
        default=0.15,
        help="Baseline relative SD agreement threshold |sd_num-sd_stan|/sd_stan (default: 0.15)",
    )
    ap.add_argument(
        "--rhat-thresh",
        type=float,
        default=1.05,
        help="Maximum acceptable split-Rhat for both samplers (default: 1.05)",
    )
    ap.add_argument(
        "--max-divergences",
        type=int,
        default=0,
        help="Maximum acceptable post-warmup divergences per sampler (default: 0)",
    )
    ap.add_argument("--max-evals", type=int, default=1_000_000, help="Max target evaluations for Numenomics (default: 1000000)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-sampler timeout in seconds (default: 300.0)")
    ap.add_argument("--num-bench", type=Path, default=None, help="Explicit path to num_bench binary")
    ap.add_argument("--worker", type=Path, default=None, help="Explicit path to numenomics-worker binary")
    ap.add_argument("--stan-bench", type=Path, default=None, help="Explicit path to stan_bench binary")
    ap.add_argument("--cmdstan", type=Path, default=None, help="Explicit path to CmdStan installation")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output path for strict JSON verification receipt")
    return ap


def discover_binary(
    explicit: Path | None,
    *,
    env_var: str,
    which_name: str,
    candidates: Sequence[Path],
) -> Path | None:
    """Locate an executable binary from explicit arg, env var, workspace defaults, or PATH."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"explicit binary not found: {p}")
        return p
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        p = Path(env_val).expanduser().resolve()
        if p.is_file():
            return p
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    found = shutil.which(which_name)
    if found:
        return Path(found).resolve()
    return None


def is_stan_import_unsupported(returncode: int, stderr: str | None) -> bool:
    """Return True iff `num_bench` cleanly rejected the model via a strict unsupported prefix."""
    if _is_clean_stan_import_refusal(returncode, stderr):
        return True
    if int(returncode) != 1 or not stderr:
        return False
    lines = stderr.lstrip().splitlines()
    first_line = lines[0].strip() if lines else ""
    return first_line.startswith(_STRICT_UNSUPPORTED_PREFIXES)


def _strip_stan_comments(source: str) -> str:
    """Remove `/* ... */`, `// ...`, and legacy `# ...` comments from Stan source."""
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"(//|#).*?$", "", no_block, flags=re.MULTILINE)


def _strip_angle_constraints(stmt: str) -> str:
    """Remove `<...>` Stan type constraints (handling nested brackets cleanly)."""
    out: list[str] = []
    depth = 0
    for ch in stmt:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


@dataclass(frozen=True)
class StanParamSpec:
    """Parsed Stan parameter declaration kind and outer array rank."""

    kind: str
    array_ndim: int = 0


def _count_bracket_dims(bracket_expr: str) -> int:
    """Count top-level comma-separated dimensions inside `[...]`."""
    depth = 0
    commas = 0
    for ch in bracket_expr:
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            commas += 1
    return 1 + commas if bracket_expr.strip() else 0


def parse_stan_parameter_specs(stan_source: str) -> dict[str, StanParamSpec]:
    """Parse `parameters { ... }` declarations into `{param_name: StanParamSpec(kind, array_ndim)}`."""
    clean = _strip_stan_comments(stan_source)
    match = re.search(r"\bparameters\s*\{", clean)
    if not match:
        return {}
    start = match.end()
    depth = 1
    pos = start
    while pos < len(clean) and depth > 0:
        if clean[pos] == "{":
            depth += 1
        elif clean[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return {}
    body = clean[start : pos - 1]
    specs: dict[str, StanParamSpec] = {}
    for raw_stmt in body.split(";"):
        stmt = _strip_angle_constraints(raw_stmt).strip()
        if not stmt:
            continue
        array_ndim = 0
        # Count modern `array[d1, d2, ...]` wrapper(s) before `<type>[dims] <name>[legacy_dims]`
        while True:
            arr_m = re.match(r"^array\s*\[([^\]]*)\]\s*", stmt)
            if not arr_m:
                break
            array_ndim += _count_bracket_dims(arr_m.group(1))
            stmt = stmt[arr_m.end() :].strip()
        m = re.match(
            r"^([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s+([A-Za-z_]\w*)\s*(?:\[([^\]]*)\])?$",
            stmt,
        )
        if m:
            if m.group(3):
                array_ndim += _count_bracket_dims(m.group(3))
            specs[m.group(2)] = StanParamSpec(kind=m.group(1), array_ndim=array_ndim)
    return specs


def parse_stan_parameter_kinds(stan_source: str) -> dict[str, str]:
    """Parse `parameters { ... }` declarations into `{param_name: stan_type_keyword}`."""
    return {name: spec.kind for name, spec in parse_stan_parameter_specs(stan_source).items()}


def _bs_unconstrained_block_names(
    base: str,
    bs_shape: tuple[int, ...],
    spec: StanParamSpec | None,
) -> list[str]:
    """Return dotted parameter names in BridgeStan's exact unconstrained `q` storage order.

    Stan's `deserializer` reads outer `array[...]` dimensions in row-major order (contiguous per
    array element), inner `matrix[R, C]` in column-major order, and `vector`/`row_vector`/`real`
    in row-major order. Thus `array[2] vector[3]` is row-major in unconstrained `q` (even though
    `param_names()` / `param_constrain()` emit it column-major), while `matrix[2, 3]` is
    column-major in both unconstrained `q` and `param_constrain()`.
    """
    if not bs_shape:
        return [base]
    kind = spec.kind if spec is not None else ""
    array_ndim = min(spec.array_ndim, len(bs_shape)) if spec is not None else 0
    array_shape = bs_shape[:array_ndim]
    elem_shape = bs_shape[array_ndim:]

    coords: list[tuple[int, ...]] = []
    outer_iter = list(np.ndindex(*array_shape)) if array_shape else [()]
    for arr_idx in outer_iter:
        if kind == "matrix" and len(elem_shape) == 2:
            for col in range(elem_shape[1]):
                for row in range(elem_shape[0]):
                    coords.append((*arr_idx, row, col))
        elif elem_shape:
            for elem_idx in np.ndindex(*elem_shape):
                coords.append((*arr_idx, *elem_idx))
        else:
            coords.append(arr_idx)
    return [f"{base}." + ".".join(str(int(c) + 1) for c in t) for t in coords]


def _group_param_blocks(names: Sequence[str]) -> list[tuple[str, list[str], list[int]]]:
    """Group parameter names into contiguous blocks `(base_name, block_names, original_indices)`."""
    blocks: list[tuple[str, list[str], list[int]]] = []
    i = 0
    n = len(names)
    while i < n:
        base = names[i].split(".", 1)[0]
        j = i + 1
        while j < n and names[j].split(".", 1)[0] == base:
            j += 1
        blocks.append((base, list(names[i:j]), list(range(i, j))))
        i = j
    return blocks


def _infer_bs_block_shape(base: str, block_names: Sequence[str]) -> tuple[int, ...]:
    """Infer 1-based Stan shape tuple from BridgeStan parameter names for one variable block."""
    if len(block_names) == 1 and block_names[0] == base:
        return ()
    parsed: list[tuple[int, ...]] = []
    for name in block_names:
        parts = name.split(".")[1:]
        if not parts or not all(p.isdigit() for p in parts):
            return (len(block_names),)
        parsed.append(tuple(int(p) for p in parts))
    ndim = len(parsed[0])
    if any(len(t) != ndim for t in parsed):
        return (len(block_names),)
    return tuple(max(t[k] for t in parsed) for k in range(ndim))


def canonicalize_num_param_names(
    num_names: Sequence[str],
    bs_names: Sequence[str],
) -> list[str]:
    """Map row-major flat `num_bench` matrix/array names (`B.1..B.6`) to BridgeStan dotted names (`B.1.1..B.2.3`)."""
    bs_blocks_by_base: dict[str, tuple[list[str], tuple[int, ...]]] = {}
    for base, b_names, _ in _group_param_blocks(bs_names):
        bs_blocks_by_base[base] = (b_names, _infer_bs_block_shape(base, b_names))

    out = list(num_names)
    for base, n_names, idxs in _group_param_blocks(num_names):
        if base not in bs_blocks_by_base:
            continue
        bs_block, shape = bs_blocks_by_base[base]
        if len(n_names) != len(bs_block) or set(n_names) == set(bs_block):
            continue
        if len(shape) < 2 or int(math.prod(shape)) != len(n_names):
            continue
        # Check if `n_names` uses flat 1D indices `base.<k>` (1-based or 0-based)
        flat_indices: list[int] = []
        valid_flat = True
        for nm in n_names:
            parts = nm.split(".")
            if len(parts) == 2 and parts[0] == base and parts[1].isdigit():
                flat_indices.append(int(parts[1]))
            else:
                valid_flat = False
                break
        if not valid_flat:
            continue
        min_k, max_k = min(flat_indices), max(flat_indices)
        if min_k == 1 and max_k == len(n_names):
            offset = 1
        elif min_k == 0 and max_k == len(n_names) - 1:
            offset = 0
        else:
            continue
        for pos, k in zip(idxs, flat_indices, strict=True):
            multi = np.unravel_index(k - offset, shape, order="C")
            out[pos] = f"{base}." + ".".join(str(int(c) + 1) for c in multi)
    return out


def align_unconstrained_and_transforms(
    bs_names: Sequence[str],
    num_unc_names: Sequence[str],
    unc_dim: int,
    stan_param_specs: Mapping[str, StanParamSpec | str],
) -> tuple[list[int], list[int], list[tuple[int, int]], list[tuple[int, int]], str]:
    """Build `(bs_to_num, num_to_bs, simplex_slices, ordered_slices, strategy)` for parity probing.

    Supports:
      - Scalar, vector, `matrix[R, C]` (col-major in BridgeStan `q`, row-major in `num_bench`),
        `array[M] vector[K]` / `array[M] row_vector[K]` / `array[M, K] real` (row-major in both
        BridgeStan `q` and `num_bench`, even though BridgeStan `param_names()` lists col-major),
        and `array[M] matrix[R, C]`
      - `simplex[K]` (and arrays of simplexes) mapped via stick-breaking -> Helmert ILR
      - `ordered[K]` (and arrays of ordered vectors) mapped via OrderedSoftplus -> OrderedExp
      - Reordered parameter blocks between Stan and `num_bench`
    """
    bs_list = list(bs_names)
    num_list = list(num_unc_names)
    if len(num_list) != unc_dim:
        raise ValueError(f"unconstrained dim mismatch: num_names has {len(num_list)}, BridgeStan unc_dim={unc_dim}")

    canon_num = canonicalize_num_param_names(num_list, bs_list)
    bs_blocks = _group_param_blocks(bs_list)
    num_blocks_list = _group_param_blocks(canon_num)
    num_blocks_by_base: dict[str, tuple[list[str], list[int]]] = {}
    for base, b_names, b_idxs in num_blocks_list:
        if base in num_blocks_by_base:
            # Non-contiguous blocks with the same base name: fall back cleanly below.
            num_blocks_by_base = {}
            break
        num_blocks_by_base[base] = (b_names, b_idxs)

    simplex_slices: list[tuple[int, int]] = []
    ordered_slices: list[tuple[int, int]] = []

    if num_blocks_by_base and all(base in num_blocks_by_base for base, _, _ in bs_blocks):
        bs_to_num_map: list[int] = []
        cursor = 0
        for base, bs_b_names, _ in bs_blocks:
            n_b_names, n_b_idxs = num_blocks_by_base[base]
            u_len = len(n_b_names)
            shape = _infer_bs_block_shape(base, bs_b_names)
            raw_spec = stan_param_specs.get(base)
            spec = (
                raw_spec
                if isinstance(raw_spec, StanParamSpec)
                else (StanParamSpec(kind=raw_spec, array_ndim=0) if isinstance(raw_spec, str) else None)
            )
            kind = spec.kind if spec is not None else ""

            if u_len == len(bs_b_names) and set(n_b_names) == set(bs_b_names):
                # Use BridgeStan's exact unconstrained `q` storage order for this block
                # (handles `matrix[R, C]` col-major vs `array[M] vector[K]` row-major).
                if spec is not None and len(shape) >= 2:
                    bs_unc_order = _bs_unconstrained_block_names(base, shape, spec)
                else:
                    bs_unc_order = bs_b_names
                # `num_bench` stores multi-indexed unconstrained blocks in row-major order even
                # if its labels are emitted in column-major order.
                n_b_row_major = _row_major_block_names(n_b_names) if len(shape) >= 2 else n_b_names
                if set(n_b_row_major) == set(bs_unc_order):
                    local_perm = _name_permutation(n_b_row_major, bs_unc_order)
                    bs_to_num_map.extend(n_b_idxs[p] for p in local_perm)
                else:
                    local_perm = _name_permutation(n_b_names, bs_b_names)
                    bs_to_num_map.extend(n_b_idxs[p] for p in local_perm)
            else:
                bs_to_num_map.extend(n_b_idxs)

            if kind == "simplex" and shape:
                k = shape[-1]
                n_items = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
                if k >= 2 and u_len == n_items * (k - 1):
                    for m in range(n_items):
                        simplex_slices.append((cursor + m * (k - 1), cursor + (m + 1) * (k - 1)))
            elif kind == "ordered" and shape:
                k = shape[-1]
                n_items = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
                if k >= 2 and u_len == n_items * k:
                    for m in range(n_items):
                        ordered_slices.append((cursor + m * k, cursor + (m + 1) * k))
            cursor += u_len

        if cursor == unc_dim and len(bs_to_num_map) == unc_dim and len(set(bs_to_num_map)) == unc_dim:
            num_to_bs = list(bs_to_num_map)
            bs_to_num = [0] * unc_dim
            for bs_i, num_i in enumerate(num_to_bs):
                bs_to_num[num_i] = bs_i
            strategy = "block_name_with_transforms" if (simplex_slices or ordered_slices) else "block_name"
            return bs_to_num, num_to_bs, simplex_slices, ordered_slices, strategy

    if len(bs_list) == unc_dim:
        if set(bs_list) == set(canon_num):
            bs_to_num = _name_permutation(bs_list, canon_num)
            num_to_bs = _name_permutation(canon_num, bs_list)
            return bs_to_num, num_to_bs, simplex_slices, ordered_slices, "canonical_name"
        raise ValueError(f"cannot align parameter names: BridgeStan={bs_list[:10]} vs num_bench={num_list[:10]}")

    return list(range(unc_dim)), list(range(unc_dim)), simplex_slices, ordered_slices, "unconstrained_index_order"


def _map_to_bs_unconstrained_multi(
    q_num_in_bs_order: np.ndarray,
    simplex_slices: Sequence[tuple[int, int]],
    ordered_slices: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, float, list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Map unconstrained coordinates across any number of `simplex` and `ordered` parameter slices."""
    q_bs = q_num_in_bs_order.copy()
    log_det_total = 0.0
    transforms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for s0, s1 in simplex_slices:
        u_ilr, log_det_T, J_T, d_log_det_T = _simplex_sb_to_ilr(q_num_in_bs_order[s0:s1])
        q_bs[s0:s1] = u_ilr
        log_det_total += log_det_T
        transforms.append((s0, s1, J_T, d_log_det_T))
    for o0, o1 in ordered_slices:
        v_exp, log_det_T, J_T, d_log_det_T = _ordered_softplus_to_exp(q_num_in_bs_order[o0:o1])
        q_bs[o0:o1] = v_exp
        log_det_total += log_det_T
        transforms.append((o0, o1, J_T, d_log_det_T))
    return q_bs, log_det_total, transforms


def project_constrained_draws_to_bs_names(
    draws: np.ndarray,
    num_names: Sequence[str],
    bs_names: Sequence[str],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Canonicalize matrix names and project `(C, N, D_num)` draws onto BridgeStan parameter names.

    Ignores extra generated quantities / transformed parameters (e.g. `log_lik.*`) that are
    absent from `bs_names`, and fails loudly if any required `bs_names` parameter is missing.
    Returns `(projected_draws, list(bs_names), ignored_extra_names)`.
    """
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D draws (C, N, D), got {arr.shape}")
    canon = canonicalize_num_param_names(num_names, bs_names)
    if len(canon) != arr.shape[-1]:
        raise ValueError(f"trace_names length {len(canon)} != draws dim {arr.shape[-1]}")
    idx = {nm: i for i, nm in enumerate(canon)}
    bs_list = list(bs_names)
    missing = [nm for nm in bs_list if nm not in idx]
    if missing:
        raise ValueError(
            f"missing required Stan parameter(s) in Numenomics draws: {missing[:10]} "
            f"(available={canon[:10]})"
        )
    bs_set = set(bs_list)
    ignored = [nm for nm in canon if nm not in bs_set]
    perm = [idx[nm] for nm in bs_list]
    return arr[:, :, perm], bs_list, ignored


def compute_parity_metrics(
    lp_bs: Sequence[float],
    grad_bs: Sequence[Sequence[float] | np.ndarray],
    lp_num: Sequence[float],
    grad_num: Sequence[Sequence[float] | np.ndarray],
    *,
    theta_bs: Sequence[Sequence[float] | np.ndarray] | None = None,
    theta_num: Sequence[Sequence[float] | np.ndarray] | None = None,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Compute exact log-density, gradient, and constrained-transform parity statistics."""
    n = len(lp_bs)
    if n < 2:
        raise ValueError("parity comparison requires at least 2 probes to check constant-offset spread")
    if len(lp_num) != n or len(grad_bs) != n or len(grad_num) != n:
        raise ValueError("mismatched probe counts across lp/grad arrays")
    if (theta_bs is None) != (theta_num is None):
        raise ValueError("theta_bs and theta_num must both be provided or both None")
    if theta_bs is not None and (len(theta_bs) != n or len(theta_num) != n):  # type: ignore[arg-type]
        raise ValueError("mismatched probe counts for constrained theta arrays")

    lp_diffs: list[float] = []
    lp_bs_vals: list[float] = []
    max_lp_abs_err = 0.0
    max_lp_rel_err = 0.0
    max_grad_abs_err = 0.0
    max_grad_rel_err = 0.0
    max_theta_err: float | None = 0.0 if theta_bs is not None else None

    for i in range(n):
        lb = _assert_finite_scalar(float(lp_bs[i]), f"probe[{i}].lp_bs")
        ln = _assert_finite_scalar(float(lp_num[i]), f"probe[{i}].lp_num")
        gb = _assert_finite_array(grad_bs[i], f"probe[{i}].grad_bs")
        gn = _assert_finite_array(grad_num[i], f"probe[{i}].grad_num")
        if gb.shape != gn.shape:
            raise ValueError(f"probe[{i}] gradient shape mismatch: bs={gb.shape} vs num={gn.shape}")

        diff = ln - lb
        lp_diffs.append(diff)
        lp_bs_vals.append(lb)

        lp_abs = abs(diff)
        lp_rel = lp_abs / max(1.0, abs(lb))
        g_abs = float(np.max(np.abs(gn - gb))) if gb.size else 0.0
        g_scale = max(1.0, float(np.max(np.abs(gb)))) if gb.size else 1.0
        g_rel = g_abs / g_scale

        max_lp_abs_err = max(max_lp_abs_err, lp_abs)
        max_lp_rel_err = max(max_lp_rel_err, lp_rel)
        max_grad_abs_err = max(max_grad_abs_err, g_abs)
        max_grad_rel_err = max(max_grad_rel_err, g_rel)

        if theta_bs is not None and theta_num is not None:
            tb = _assert_finite_array(theta_bs[i], f"probe[{i}].theta_bs")
            tn = _assert_finite_array(theta_num[i], f"probe[{i}].theta_num")
            if tb.shape != tn.shape:
                raise ValueError(f"probe[{i}] constrained theta shape mismatch: bs={tb.shape} vs num={tn.shape}")
            th_err = float(np.max(np.abs(tn - tb))) if tb.size else 0.0
            assert max_theta_err is not None
            max_theta_err = max(max_theta_err, th_err)

    lp_offset_mean = float(np.mean(lp_diffs))
    lp_offset_spread = float(max(lp_diffs) - min(lp_diffs))
    lp_offset_spread_rel = max(
        abs(d - lp_offset_mean) / max(1.0, abs(lb))
        for d, lb in zip(lp_diffs, lp_bs_vals, strict=True)
    )
    k_ln2_raw = lp_offset_mean / math.log(2.0)
    k_ln2_round = int(round(k_ln2_raw))
    lp_offset_ln2_multiple: int | None = (
        k_ln2_round
        if k_ln2_round != 0 and abs(lp_offset_mean - k_ln2_round * math.log(2.0)) <= 1e-9
        else None
    )

    grad_ok = math.isfinite(max_grad_rel_err) and max_grad_rel_err <= tol
    theta_tol = max(tol, 1e-10)
    theta_ok = max_theta_err is None or (math.isfinite(max_theta_err) and max_theta_err <= theta_tol)
    lp_exact_ok = math.isfinite(max_lp_rel_err) and max_lp_rel_err <= tol
    lp_const_ok = math.isfinite(lp_offset_spread_rel) and lp_offset_spread_rel <= tol

    if lp_exact_ok and grad_ok and theta_ok:
        status = "pass_exact"
        passed = True
    elif lp_const_ok and grad_ok and theta_ok:
        status = "pass_up_to_constant_offset"
        passed = True
    else:
        status = "mismatch"
        passed = False

    return {
        "n_probes": n,
        "tol": float(tol),
        "max_lp_abs_err": max_lp_abs_err,
        "max_lp_rel_err": max_lp_rel_err,
        "lp_offset_nats": lp_offset_mean,
        "lp_offset_spread": lp_offset_spread,
        "lp_offset_spread_rel": lp_offset_spread_rel,
        "lp_offset_ln2_multiple": lp_offset_ln2_multiple,
        "max_grad_abs_err": max_grad_abs_err,
        "max_grad_rel_err": max_grad_rel_err,
        "max_theta_err": max_theta_err,
        "status": status,
        "passed": passed,
    }


def find_joint_structural_constants(
    draws_num: np.ndarray,
    names_num: Sequence[str],
    draws_stan: np.ndarray,
    names_stan: Sequence[str],
    *,
    sd_floor: float = 1e-12,
) -> list[str]:
    """Return ONLY parameters that are constant with identical value in BOTH samplers.

    A parameter frozen in only one sampler (e.g., stuck chain/sampler at 0.0 while the other
    samples N(0, 1)) is NEVER classified as a structural constant.
    """
    arr_num = np.asarray(draws_num, dtype=np.float64)
    arr_stan = np.asarray(draws_stan, dtype=np.float64)
    flat_num = arr_num.reshape(-1, arr_num.shape[-1])
    flat_stan = arr_stan.reshape(-1, arr_stan.shape[-1])
    stan_list = list(names_stan)
    canon_num = canonicalize_num_param_names(names_num, stan_list)
    num_idx = {nm: i for i, nm in enumerate(canon_num)}
    out: list[str] = []
    for j, name in enumerate(stan_list):
        if name not in num_idx:
            continue
        col_s = flat_stan[:, j]
        col_n = flat_num[:, num_idx[name]]
        if not (bool(np.all(np.isfinite(col_s))) and bool(np.all(np.isfinite(col_n)))):
            continue
        ss = float(np.std(col_s, ddof=1)) if col_s.size >= 2 else 0.0
        sn = float(np.std(col_n, ddof=1)) if col_n.size >= 2 else 0.0
        if ss <= sd_floor and sn <= sd_floor and abs(float(np.mean(col_n)) - float(np.mean(col_s))) <= sd_floor:
            out.append(name)
    return out


def compute_sampler_diagnostics(
    chains_3d: np.ndarray,
    *,
    compile_s: float,
    sampling_s: float,
    divergences: int,
    warmup_s: float | None = None,
    evals: int | None = None,
    sampling_evals: int | None = None,
    total_evals: int | None = None,
    param_names: Sequence[str] | None = None,
    structural_constants: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute standard Stan diagnostics (`min_ess_bulk`, `min_ess_tail`, `max_rhat`, ESS/s) and compile-inclusive walltime.

    When `structural_constants` is explicitly provided (head-to-head mode), ONLY those jointly
    verified constant parameters are excluded from `min_ess_bulk`, `min_ess_tail`, and `max_rhat`
    so a parameter frozen in only one sampler is NEVER masked. Distinct stuck chains are NEVER
    excluded (they yield `rhat=inf`).
    """
    arr = np.asarray(chains_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"chains_3d must have shape (n_chains, n_draws, dim), got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 4 or arr.shape[2] < 1:
        raise ValueError(f"invalid chain dimensions {arr.shape}; need C>=1, N>=4, D>=1")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("non-finite values in posterior draws")

    compile_val = float(compile_s)
    sampling_val = float(sampling_s)
    if not (math.isfinite(compile_val) and compile_val >= 0.0):
        raise ValueError(f"invalid compile_s: {compile_s!r}")
    if not (math.isfinite(sampling_val) and sampling_val >= 0.0):
        raise ValueError(f"invalid sampling_s: {sampling_s!r}")
    total_wall_val = compile_val + sampling_val

    dim = arr.shape[2]
    names = list(param_names) if param_names is not None else [f"param[{j}]" for j in range(dim)]
    if len(names) != dim:
        raise ValueError(f"param_names length {len(names)} != chains dim {dim}")

    if structural_constants is not None:
        allowed_const = set(structural_constants)
        const_indices = [
            j
            for j in range(dim)
            if names[j] in allowed_const and bool(np.all(arr[:, :, j] == arr[0, 0, j]))
        ]
    else:
        const_indices = [j for j in range(dim) if bool(np.all(arr[:, :, j] == arr[0, 0, j]))]
    varying_indices = [j for j in range(dim) if j not in const_indices]

    if varying_indices and const_indices:
        eval_arr = arr[:, :, varying_indices]
        excluded_constants = [names[j] for j in const_indices]
    else:
        # Either no constants, or EVERY parameter is constant (totally stuck sampler -> must fail!)
        eval_arr = arr
        excluded_constants = []

    ess = compute_bulk_tail_ess(eval_arr)
    if eval_arr.shape[0] >= 2:
        rhat = rank_normalized_split_rhat(eval_arr)
        max_rhat = float(rhat.max_rhat)
        rhat_status = str(rhat.status)
    else:
        max_rhat = math.nan
        rhat_status = "single_chain_undefined"

    ess_bulk_s = float(ess.min_ess_bulk / sampling_val) if sampling_val > 0.0 else math.nan
    ess_tail_s = float(ess.min_ess_tail / sampling_val) if sampling_val > 0.0 else math.nan
    ess_bulk_total_s = float(ess.min_ess_bulk / total_wall_val) if total_wall_val > 0.0 else math.nan
    ess_tail_total_s = float(ess.min_ess_tail / total_wall_val) if total_wall_val > 0.0 else math.nan

    eff_total_evals = int(total_evals) if total_evals is not None else (int(evals) if evals is not None else None)
    eff_sampling_evals = int(sampling_evals) if sampling_evals is not None else None

    return {
        "n_chains": int(arr.shape[0]),
        "n_draws_per_chain": int(arr.shape[1]),
        "n_total_draws": int(arr.shape[0] * arr.shape[1]),
        "dim": int(dim),
        "n_varying_params": int(len(varying_indices)),
        "excluded_constant_params": excluded_constants,
        "compile_s": compile_val,
        "warmup_s": float(warmup_s) if warmup_s is not None and math.isfinite(float(warmup_s)) else None,
        "sampling_s": sampling_val,
        "total_wall_s": total_wall_val,
        "min_ess_bulk": float(ess.min_ess_bulk),
        "min_ess_bulk_per_s": ess_bulk_s,
        "min_ess_bulk_per_total_s": ess_bulk_total_s,
        "min_ess_tail": float(ess.min_ess_tail),
        "min_ess_tail_per_s": ess_tail_s,
        "min_ess_tail_per_total_s": ess_tail_total_s,
        "max_rhat": max_rhat,
        "rhat_status": rhat_status,
        "divergences": int(divergences),
        "evals": eff_total_evals if eff_total_evals is not None else eff_sampling_evals,
        "sampling_evals": eff_sampling_evals,
        "total_evals": eff_total_evals,
    }


def reconcile_head_to_head_diagnostics(
    *,
    stan_chains: np.ndarray,
    stan_names: Sequence[str],
    stan_summary: dict[str, Any],
    num_chains: np.ndarray,
    num_names: Sequence[str],
    num_summary: dict[str, Any],
    sd_floor: float = 1e-12,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Recompute CmdStan and Numenomics ESS/R-hat excluding ONLY joint structural constants."""
    joint_consts = find_joint_structural_constants(
        num_chains, num_names, stan_chains, stan_names, sd_floor=sd_floor
    )
    cs_upd = compute_sampler_diagnostics(
        stan_chains,
        compile_s=float(stan_summary["compile_s"]),
        sampling_s=float(stan_summary["sampling_s"]),
        divergences=int(stan_summary["divergences"]),
        warmup_s=stan_summary.get("warmup_s"),
        sampling_evals=stan_summary.get("sampling_evals"),
        total_evals=stan_summary.get("total_evals"),
        param_names=stan_names,
        structural_constants=joint_consts,
    )
    nm_upd = compute_sampler_diagnostics(
        num_chains,
        compile_s=float(num_summary["compile_s"]),
        sampling_s=float(num_summary["sampling_s"]),
        divergences=int(num_summary["divergences"]),
        warmup_s=num_summary.get("warmup_s"),
        sampling_evals=num_summary.get("sampling_evals"),
        total_evals=num_summary.get("total_evals"),
        param_names=num_names,
        structural_constants=joint_consts,
    )
    return {**stan_summary, **cs_upd}, {**num_summary, **nm_upd}, joint_consts


def compute_posterior_agreement(
    draws_num: np.ndarray,
    names_num: Sequence[str],
    draws_stan: np.ndarray,
    names_stan: Sequence[str],
    *,
    sd_floor: float = 1e-12,
    ignore_extra_num_params: bool = False,
) -> dict[str, Any]:
    """Compare posterior means, SDs, and MC-error-normalized discrepancies across ALL parameters.

    Reports:
      - `max_mean_z_err = max_j |mean_num[j] - mean_stan[j]| / sd_stan[j]`
      - `max_mean_mcse_z = max_j |mean_num[j] - mean_stan[j]| / sqrt(mcse_num[j]^2 + mcse_stan[j]^2)`
      - `max_sd_rel_err = max_j |sd_num[j] - sd_stan[j]| / sd_stan[j]`
    """
    arr_num = np.asarray(draws_num, dtype=np.float64)
    arr_stan = np.asarray(draws_stan, dtype=np.float64)
    if arr_num.ndim == 3:
        chains_num_3d = arr_num
        flat_num = arr_num.reshape(-1, arr_num.shape[-1])
    elif arr_num.ndim == 2:
        chains_num_3d = arr_num[None, :, :]
        flat_num = arr_num
    else:
        raise ValueError(f"draws_num must be 2D or 3D, got {arr_num.shape}")

    if arr_stan.ndim == 3:
        chains_stan_3d = arr_stan
        flat_stan = arr_stan.reshape(-1, arr_stan.shape[-1])
    elif arr_stan.ndim == 2:
        chains_stan_3d = arr_stan[None, :, :]
        flat_stan = arr_stan
    else:
        raise ValueError(f"draws_stan must be 2D or 3D, got {arr_stan.shape}")

    if flat_num.shape[0] < 2 or flat_stan.shape[0] < 2:
        raise ValueError("need at least 2 draws per sampler to compute posterior mean/SD agreement")
    if not bool(np.all(np.isfinite(flat_num))) or not bool(np.all(np.isfinite(flat_stan))):
        raise ValueError("non-finite values in draws during posterior agreement check")

    stan_names_list = list(names_stan)
    num_names_canon = canonicalize_num_param_names(names_num, stan_names_list)
    if len(num_names_canon) != flat_num.shape[1]:
        raise ValueError(f"names_num length {len(num_names_canon)} != draws_num dim {flat_num.shape[1]}")
    if len(stan_names_list) != flat_stan.shape[1]:
        raise ValueError(f"names_stan length {len(stan_names_list)} != draws_stan dim {flat_stan.shape[1]}")

    missing_in_num = sorted(set(stan_names_list) - set(num_names_canon))
    extra_in_num = sorted(set(num_names_canon) - set(stan_names_list))
    if missing_in_num or (extra_in_num and not ignore_extra_num_params):
        raise ValueError(
            f"parameter name mismatch between CmdStan and Numenomics "
            f"(missing_in_num={missing_in_num[:8]}, extra_in_num={extra_in_num[:8]})"
        )

    num_idx = {nm: i for i, nm in enumerate(num_names_canon)}
    perm_num_to_stan = [num_idx[nm] for nm in stan_names_list]
    aligned_num_flat = flat_num[:, perm_num_to_stan]
    aligned_num_3d = chains_num_3d[:, :, perm_num_to_stan]

    mean_stan = np.mean(flat_stan, axis=0)
    sd_stan = np.std(flat_stan, axis=0, ddof=1)
    mean_num = np.mean(aligned_num_flat, axis=0)
    sd_num = np.std(aligned_num_flat, axis=0, ddof=1)

    if chains_stan_3d.shape[1] >= 4:
        ess_stan_vec = compute_bulk_tail_ess(chains_stan_3d).ess_bulk
    else:
        ess_stan_vec = np.full(len(stan_names_list), float(flat_stan.shape[0]), dtype=np.float64)
    if aligned_num_3d.shape[1] >= 4:
        ess_num_vec = compute_bulk_tail_ess(aligned_num_3d).ess_bulk
    else:
        ess_num_vec = np.full(len(stan_names_list), float(aligned_num_flat.shape[0]), dtype=np.float64)

    per_param: list[dict[str, Any]] = []
    structural_constants: list[str] = []
    frozen_in_one_sampler: list[str] = []
    degenerate_params: list[str] = []
    max_mean_z_err = 0.0
    max_mean_z_param = ""
    max_mean_mcse_z = 0.0
    max_mean_mcse_z_param = ""
    max_sd_rel_err = 0.0
    max_sd_rel_param = ""

    for j, name in enumerate(stan_names_list):
        ms = float(mean_stan[j])
        ss = float(sd_stan[j])
        mn = float(mean_num[j])
        sn = float(sd_num[j])
        es = float(ess_stan_vec[j])
        en = float(ess_num_vec[j])

        stan_const = ss <= sd_floor
        num_const = sn <= sd_floor
        is_structural_const = stan_const and num_const and abs(mn - ms) <= sd_floor
        is_frozen_mismatch = (stan_const != num_const) or (stan_const and num_const and abs(mn - ms) > sd_floor)
        if is_structural_const:
            structural_constants.append(name)
            mz = 0.0
            mcse_z = 0.0
            sr = 0.0
            mcse_s = 0.0
            mcse_n = 0.0
            combined_sd_se = 0.0
        elif stan_const:
            degenerate_params.append(name)
            frozen_in_one_sampler.append(name)
            mz = math.inf
            mcse_z = math.inf
            sr = math.inf
            mcse_s = 0.0
            mcse_n = sn / math.sqrt(max(1.0, en)) if sn > 0 else 0.0
            combined_sd_se = 0.0
        else:
            if num_const:
                frozen_in_one_sampler.append(name)
            mz = abs(mn - ms) / ss
            sr = abs(sn - ss) / ss
            eff_es = max(1.0, es)
            eff_en = max(1.0, en)
            mcse_s = ss / math.sqrt(eff_es)
            mcse_n = sn / math.sqrt(eff_en)
            comb_mcse = math.hypot(mcse_s, mcse_n)
            mcse_z = abs(mn - ms) / comb_mcse if comb_mcse > 0.0 else (0.0 if abs(mn - ms) == 0.0 else math.inf)
            combined_sd_se = math.sqrt(1.0 / (2.0 * eff_es) + 1.0 / (2.0 * eff_en))

        if mz > max_mean_z_err or not max_mean_z_param:
            max_mean_z_err = mz
            max_mean_z_param = name
        if mcse_z > max_mean_mcse_z or not max_mean_mcse_z_param:
            max_mean_mcse_z = mcse_z
            max_mean_mcse_z_param = name
        if sr > max_sd_rel_err or not max_sd_rel_param:
            max_sd_rel_err = sr
            max_sd_rel_param = name

        per_param.append(
            {
                "name": name,
                "structural_constant": is_structural_const,
                "frozen_in_one_sampler": is_frozen_mismatch,
                "mean_stan": ms,
                "sd_stan": ss,
                "ess_bulk_stan": es,
                "mcse_stan": mcse_s,
                "mean_num": mn,
                "sd_num": sn,
                "ess_bulk_num": en,
                "mcse_num": mcse_n,
                "mean_z_err": mz,
                "mean_mcse_z": mcse_z,
                "sd_rel_err": sr,
                "combined_sd_se": combined_sd_se,
            }
        )

    return {
        "n_params": len(stan_names_list),
        "n_varying_params": len(stan_names_list) - len(structural_constants),
        "structural_constant_params": structural_constants,
        "frozen_in_one_sampler_params": frozen_in_one_sampler,
        "ignored_extra_num_params": extra_in_num if ignore_extra_num_params else [],
        "max_mean_z_err": float(max_mean_z_err),
        "max_mean_z_param": max_mean_z_param,
        "max_mean_mcse_z": float(max_mean_mcse_z),
        "max_mean_mcse_z_param": max_mean_mcse_z_param,
        "max_sd_rel_err": float(max_sd_rel_err),
        "max_sd_rel_param": max_sd_rel_param,
        "degenerate_stan_sd_params": degenerate_params,
        "per_param": per_param,
    }


def evaluate_sampling_verdict(
    *,
    cmdstan_summary: Mapping[str, Any],
    numenomics_summary: Mapping[str, Any],
    agreement: Mapping[str, Any],
    parity: Mapping[str, Any],
    mean_mcse_z_thresh: float = 5.0,
    sd_rel_thresh: float = 0.15,
    sd_rel_cap: float = 0.50,
    rhat_thresh: float = 1.05,
    max_divergences: int = 0,
) -> dict[str, Any]:
    """Evaluate MC-error-aware agreement, sampler diagnostics, and parity gates."""
    parity_status = str(parity.get("status", "unknown"))
    num_backend = str(numenomics_summary.get("backend", ""))
    parity_checked_ok = parity_status in ("pass_exact", "pass_up_to_constant_offset") or (
        parity_status == "unsupported_stan_import"
        and num_backend in ("bridgestan_worker_fallback", "stan_bench_bridgestan_fallback")
    )

    sampling_reasons: list[str] = []
    parity_reasons: list[str] = []
    if not parity_checked_ok:
        parity_reasons.append(f"parity_unchecked_or_failed:{parity_status}")

    for label, summ in (("cmdstan", cmdstan_summary), ("numenomics", numenomics_summary)):
        rh = summ.get("max_rhat")
        rh_st = str(summ.get("rhat_status", "unknown"))
        if rh_st != "ok" or not isinstance(rh, (int, float)) or not math.isfinite(float(rh)) or float(rh) > rhat_thresh:
            sampling_reasons.append(f"{label}_rhat_failed(max_rhat={rh},status={rh_st},thresh={rhat_thresh})")
        divs = int(summ.get("divergences", 0) or 0)
        if divs > int(max_divergences):
            sampling_reasons.append(f"{label}_divergences={divs}>{int(max_divergences)}")

    if agreement.get("frozen_in_one_sampler_params"):
        sampling_reasons.append(
            f"frozen_in_one_sampler:{','.join(agreement['frozen_in_one_sampler_params'][:5])}"
        )
    if agreement.get("degenerate_stan_sd_params"):
        sampling_reasons.append(
            f"degenerate_stan_sd_disagreement:{','.join(agreement['degenerate_stan_sd_params'][:5])}"
        )

    eff_sd_cap = max(float(sd_rel_thresh), float(sd_rel_cap))
    worst_mean_fail: str | None = None
    worst_sd_fail: str | None = None
    for row in agreement.get("per_param", []):
        if row.get("structural_constant"):
            continue
        mz = float(row["mean_mcse_z"])
        if not math.isfinite(mz) or mz > float(mean_mcse_z_thresh):
            if worst_mean_fail is None:
                worst_mean_fail = f"{row['name']}(mcse_z={mz:.2f}>{mean_mcse_z_thresh:g})"
        sr = float(row["sd_rel_err"])
        # Cap the ESS-scaled SD tolerance so very low ESS can never accept a 100% SD error.
        sd_tol = min(eff_sd_cap, max(float(sd_rel_thresh), float(mean_mcse_z_thresh) * float(row.get("combined_sd_se", 0.0))))
        if not math.isfinite(sr) or sr > sd_tol:
            if worst_sd_fail is None:
                worst_sd_fail = f"{row['name']}(sd_rel={sr:.3f}>{sd_tol:.3f})"

    if worst_mean_fail is not None:
        sampling_reasons.append(f"mean_disagreement:{worst_mean_fail}")
    if worst_sd_fail is not None:
        sampling_reasons.append(f"sd_disagreement:{worst_sd_fail}")

    sampling_passed = len(sampling_reasons) == 0
    all_reasons = [*parity_reasons, *sampling_reasons]
    passed = parity_checked_ok and sampling_passed

    if passed:
        exit_code = EXIT_OK
    elif not sampling_passed:
        exit_code = EXIT_AGREEMENT_FAIL
    elif parity_status == "num_bench_unavailable":
        exit_code = EXIT_UNAVAILABLE
    else:
        exit_code = EXIT_FAIL

    return {
        "passed": passed,
        "parity_checked_ok": parity_checked_ok,
        "sampling_passed": sampling_passed,
        "exit_code": exit_code,
        "thresholds": {
            "mean_mcse_z_thresh": float(mean_mcse_z_thresh),
            "sd_rel_thresh": float(sd_rel_thresh),
            "sd_rel_cap": eff_sd_cap,
            "rhat_thresh": float(rhat_thresh),
            "max_divergences": int(max_divergences),
        },
        "reasons": all_reasons,
    }


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats (`NaN`, `Inf`) to explicit string tokens for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        return _sanitize_json(obj.item())
    return obj


# ---------------------------------------------------------------------------
# Stage 1: Exact BridgeStan vs `num_bench --stan-import` parity probe
# ---------------------------------------------------------------------------


def _probe_num_bench_optional_data(
    num_bench: Path,
    model_flag: Sequence[str],
    data_path: Path | None,
    points: list[list[float]],
    *,
    rebase_1based: Sequence[str] = (),
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="check-stan-probe-") as td:
        pfile = Path(td) / "probes.json"
        pfile.write_text(json.dumps(points), encoding="utf-8")
        cmd = [str(num_bench), *model_flag]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        cmd += ["--probe-parity", str(pfile)]
        if rebase_1based:
            cmd += ["--rebase-1based", ",".join(rebase_1based)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise _NumBenchError(proc.returncode, proc.stderr, proc.stdout)
        return json.loads(proc.stdout)


def _probe_full_dim_against_bridgestan(
    *,
    num_bench: Path,
    model_flag: Sequence[str],
    data_path: Path | None,
    bs_model: Any,
    bs_names: Sequence[str],
    bs_unc_dim: int,
    port_names: Sequence[str],
    num_constrained_names: Sequence[str],
    stan_param_specs: Mapping[str, StanParamSpec | str],
    probes_bs: np.ndarray,
    tol: float,
    rebase_1based: Sequence[str],
) -> dict[str, Any]:
    """Compare full-dimensional `num_bench` probes directly against BridgeStan (`propto=False, jacobian=True`)."""
    bs_to_num, num_to_bs, simplex_slices, ordered_slices, alignment = align_unconstrained_and_transforms(
        bs_names,
        port_names,
        bs_unc_dim,
        stan_param_specs,
    )
    bs_list = list(bs_names)
    theta_num_to_bs: list[int] | None = None
    if num_constrained_names:
        # Real `num_bench` labels `param_names` in Stan column-major order while emitting `theta`
        # values in row-major order (and flat `B.1..B.6` blocks canonicalize to row-major as well).
        # Applying `_row_major_block_names` aligns both forms accurately to BridgeStan's `bs_names`.
        row_major_theta = _row_major_block_names(canonicalize_num_param_names(num_constrained_names, bs_list))
        if all(nm in row_major_theta for nm in bs_list):
            idx_t = {nm: i for i, nm in enumerate(row_major_theta)}
            theta_num_to_bs = [idx_t[nm] for nm in bs_list]
    elif len(port_names) == len(bs_list):
        row_major_port = _row_major_block_names(canonicalize_num_param_names(port_names, bs_list))
        if set(row_major_port) == set(bs_list):
            theta_num_to_bs = _name_permutation(row_major_port, bs_list)

    rep = _probe_num_bench_optional_data(
        num_bench,
        model_flag,
        data_path,
        probes_bs[:, bs_to_num].tolist(),
        rebase_1based=rebase_1based,
    )

    lp_bs_list: list[float] = []
    grad_bs_list: list[np.ndarray] = []
    lp_num_list: list[float] = []
    grad_num_list: list[np.ndarray] = []
    theta_bs_list: list[np.ndarray] | None = [] if theta_num_to_bs is not None else None
    theta_num_list: list[np.ndarray] | None = [] if theta_num_to_bs is not None else None

    for i in range(len(probes_bs)):
        q_num_i = np.ascontiguousarray(probes_bs[i], dtype=np.float64)
        q_bs, log_det_T, transforms = _map_to_bs_unconstrained_multi(q_num_i, simplex_slices, ordered_slices)
        lp_b_raw, g_b_raw = bs_model.log_density_gradient(q_bs, propto=False, jacobian=True)
        lp_b = _assert_finite_scalar(float(lp_b_raw) + log_det_T, f"bs[{i}].logp")
        g_b = _assert_finite_array(g_b_raw, f"bs[{i}].grad")
        if transforms:
            g_b = g_b.copy()
            for s0, s1, J_T, d_log_det_T in transforms:
                g_b[s0:s1] = J_T.T @ g_b[s0:s1] + d_log_det_T

        lp_bs_list.append(lp_b)
        grad_bs_list.append(g_b)

        p_i = rep["probes"][i]
        lp_n, g_n_raw = _assert_finite_probe(p_i, f"num_bench[{i}]")
        lp_num_list.append(lp_n)
        grad_num_list.append(g_n_raw[num_to_bs])

        if theta_num_to_bs is not None and theta_bs_list is not None and theta_num_list is not None:
            th_b = _assert_finite_array(
                bs_model.param_constrain(q_bs, include_tp=False, include_gq=False),
                f"bs[{i}].theta",
            )
            th_n_raw = _assert_finite_array(p_i["theta"], f"num_bench[{i}].theta")
            theta_bs_list.append(th_b)
            theta_num_list.append(th_n_raw[theta_num_to_bs])

    metrics = compute_parity_metrics(
        lp_bs_list,
        grad_bs_list,
        lp_num_list,
        grad_num_list,
        theta_bs=theta_bs_list,
        theta_num=theta_num_list,
        tol=tol,
    )
    metrics["alignment"] = alignment
    if simplex_slices:
        metrics["simplex_slices"] = [list(s) for s in simplex_slices]
    if ordered_slices:
        metrics["ordered_slices"] = [list(s) for s in ordered_slices]
    return metrics


def run_bridgestan_parity_check(
    *,
    stan_path: Path,
    data_path: Path | None,
    bs_model: Any,
    num_bench: Path | None,
    seed: int = 42,
    n_probes: int = 8,
    tol: float = 1e-10,
    rebase_1based: Sequence[str] = (),
) -> dict[str, Any]:
    """Probe exact log-density & gradient parity (`propto=False, jacobian=True`) against BridgeStan."""
    bs_unc_dim = int(bs_model.param_unc_num())
    bs_names = list(bs_model.param_names(include_tp=False, include_gq=False))
    stan_param_specs = parse_stan_parameter_specs(stan_path.read_text(encoding="utf-8", errors="ignore"))

    base: dict[str, Any] = {
        "stan_import_attempted": False,
        "stan_import_supported": False,
        "fallback_to_bridgestan": False,
        "unc_dim": bs_unc_dim,
        "constrained_dim": len(bs_names),
        "reduced_dim": None,
        "status": "num_bench_unavailable",
        "passed": False,
        "error_kind": None,
        "error": None,
    }
    if num_bench is None:
        base["fallback_to_bridgestan"] = True
        base["error_kind"] = "num_bench_unavailable"
        base["error"] = (
            "num_bench binary not found; pass --num-bench or build it "
            "(`cargo build --release -p numenomics-engine --bin num_bench`)."
        )
        return base

    base["stan_import_attempted"] = True
    try:
        meta = _probe_num_bench_optional_data(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            [],
            rebase_1based=rebase_1based,
        )
    except _NumBenchError as exc:
        first_line = (exc.stderr or exc.stdout or str(exc)).strip().splitlines()[0][:240]
        if is_stan_import_unsupported(exc.returncode, exc.stderr):
            base.update(
                status="unsupported_stan_import",
                stan_import_supported=False,
                fallback_to_bridgestan=True,
                passed=False,
                error_kind="StanImportError::Unsupported",
                error=first_line,
            )
            return base
        base.update(
            status="error",
            stan_import_supported=False,
            fallback_to_bridgestan=False,
            passed=False,
            error_kind="num_bench_error",
            error=first_line,
        )
        return base

    reduced_dim = int(meta["reduced_dim"])
    port_names = list(meta.get("reduced_param_names") or [])
    num_constrained_names = list(meta.get("param_names") or [])
    base["stan_import_supported"] = True
    base["reduced_dim"] = reduced_dim

    rng = np.random.default_rng(int(seed))
    probes_bs = rng.normal(0.0, 0.5, size=(max(2, int(n_probes)), bs_unc_dim))

    try:
        if reduced_dim == bs_unc_dim:
            metrics = _probe_full_dim_against_bridgestan(
                num_bench=num_bench,
                model_flag=["--stan-import", str(stan_path)],
                data_path=data_path,
                bs_model=bs_model,
                bs_names=bs_names,
                bs_unc_dim=bs_unc_dim,
                port_names=port_names,
                num_constrained_names=num_constrained_names,
                stan_param_specs=stan_param_specs,
                probes_bs=probes_bs,
                tol=tol,
                rebase_1based=rebase_1based,
            )
            base.update(metrics)
            return base

        # Pass 4 analytical elimination reduced the dimension (`reduced_dim < bs_unc_dim`).
        # Run internal central-FD gradient check on the reduced space first.
        red_q0 = rng.normal(0.0, 0.3, size=reduced_dim)
        h = 1e-6
        fd_pts = [red_q0.tolist()]
        for j in range(reduced_dim):
            qp = red_q0.copy()
            qp[j] += h
            qm = red_q0.copy()
            qm[j] -= h
            fd_pts.append(qp.tolist())
            fd_pts.append(qm.tolist())
        fd_rep = _probe_num_bench_optional_data(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            fd_pts,
            rebase_1based=rebase_1based,
        )
        _, g_ad = _assert_finite_probe(fd_rep["probes"][0], "reduced.fd.center")
        g_fd = np.zeros(reduced_dim, dtype=np.float64)
        for j in range(reduced_dim):
            lp_p, _ = _assert_finite_probe(fd_rep["probes"][1 + 2 * j], f"reduced.fd.plus[{j}]")
            lp_m, _ = _assert_finite_probe(fd_rep["probes"][2 + 2 * j], f"reduced.fd.minus[{j}]")
            g_fd[j] = (lp_p - lp_m) / (2.0 * h)
        fd_rel_err = (
            float(np.max(np.abs(g_ad - g_fd)) / max(1.0, float(np.max(np.abs(g_fd))))) if reduced_dim > 0 else 0.0
        )
        fd_ok = math.isfinite(fd_rel_err) and fd_rel_err <= 1e-5
        base["reduced_fd_grad_rel_err"] = fd_rel_err
        if not fd_ok:
            base.update(
                status="mismatch",
                passed=False,
                error_kind="reduced_fd_grad_mismatch",
                error=f"Pass-4 reduced-space AD gradient failed central FD check (rel_err={fd_rel_err:.2e} > 1e-5)",
            )
            return base

        # Attempt unreduced `--regime blackbox` probing so BridgeStan log-density/gradient parity
        # is directly verified against the Stan oracle even when Pass 4 collapses dimensions.
        bb_meta: dict[str, Any] | None = None
        try:
            bb_meta = _probe_num_bench_optional_data(
                num_bench,
                ["--stan-import", str(stan_path), "--regime", "blackbox"],
                data_path,
                [],
                rebase_1based=rebase_1based,
            )
        except _NumBenchError:
            bb_meta = None

        if bb_meta is not None and int(bb_meta.get("reduced_dim", -1)) == bs_unc_dim:
            metrics = _probe_full_dim_against_bridgestan(
                num_bench=num_bench,
                model_flag=["--stan-import", str(stan_path), "--regime", "blackbox"],
                data_path=data_path,
                bs_model=bs_model,
                bs_names=bs_names,
                bs_unc_dim=bs_unc_dim,
                port_names=list(bb_meta.get("reduced_param_names") or []),
                num_constrained_names=list(bb_meta.get("param_names") or []),
                stan_param_specs=stan_param_specs,
                probes_bs=probes_bs,
                tol=tol,
                rebase_1based=rebase_1based,
            )
            base.update(metrics)
            base["unreduced_blackbox_checked"] = True
            base["note"] = (
                f"Pass 4 reduced dim {bs_unc_dim} -> {reduced_dim}; unreduced `--regime blackbox` "
                f"density/gradient verified directly against BridgeStan AND reduced-space AD gradient "
                f"verified via central FD (rel_err={fd_rel_err:.2e})."
            )
            return base

        # Fail closed (B1): NEVER report `passed=True` without an independent BridgeStan oracle check!
        base.update(
            status="not_verified_reduced",
            passed=False,
            unreduced_blackbox_checked=False,
            error_kind="unverified_pass4_reduction",
            error=(
                f"Pass 4 reduced unconstrained dim {bs_unc_dim} -> {reduced_dim} and unreduced "
                "`--regime blackbox` probing is unavailable; direct BridgeStan log-density parity "
                f"was NOT verified (internal reduced-space FD grad rel_err={fd_rel_err:.2e})."
            ),
        )
        return base
    except Exception as exc:
        base.update(
            status="error",
            passed=False,
            fallback_to_bridgestan=False,
            error_kind=type(exc).__name__,
            error=str(exc).splitlines()[0][:240],
        )
        return base


# ---------------------------------------------------------------------------
# Stage 2: Head-to-head sampling (CmdStan vs Numenomics Cascade)
# ---------------------------------------------------------------------------


def _prewarm_cmdstan_toolchain(
    tuned_root: Path,
    *,
    stan_threads: bool,
    threads: int,
    timeout: float,
) -> float:
    """Build shared CmdStan runtime objects (`main*.o`, TBB, Sundials) before timing user model compilation."""
    t0 = time.perf_counter()
    cmd = ["make", "-C", str(tuned_root), f"-j{max(1, int(threads))}", "build"]
    if stan_threads:
        cmd.append("STAN_THREADS=true")
    res = run_process_group(cmd, timeout=max(300.0, float(timeout)))
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"CmdStan toolchain pre-warm (`make build`) failed: {res.stderr[-800:]}")
    return elapsed


def run_cmdstan_head_to_head(
    *,
    stan_path: Path,
    data_path: Path | None,
    param_names: Sequence[str],
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
    threads: int,
    timeout: float,
    cpus: Sequence[int] | None = None,
    cmdstan_path: Path | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run CmdStan (default diagonal HMC/NUTS with tuned flags) and return `(chains_3d, names, summary)`."""
    stock = discover_cmdstan_path(cmdstan_path)
    if stock is None:
        raise CmdStanUnavailableError(
            "CmdStan not found; install an official release (`install_cmdstan`) or pass `--cmdstan /path/to/cmdstan`."
        )
    tuned_root = tuned_tree(stock)
    ver, sha = cmdstan_version_and_sha(stock)
    stan_threads = int(threads) > 1
    prewarm_s = _prewarm_cmdstan_toolchain(
        tuned_root,
        stan_threads=stan_threads,
        threads=int(threads),
        timeout=float(timeout),
    )

    sub, metrics = run_cmdstan_baseline(
        case_id=stan_path.stem,
        stan_file=stan_path,
        data_file=data_path,
        param_names=list(param_names),
        chains=int(chains),
        warmup=int(warmup),
        samples=int(draws),
        seed=int(seed),
        timing_policy="cold",
        cpu_cores_pinned=int(threads),
        metric="diag_e",
        cmdstan_path=tuned_root,
        timeout_seconds=float(timeout),
        save_warmup=False,
        cpu_affinity=cpus,
    )
    if sub.status != "ok" or sub.draws is None:
        raise RuntimeError(f"CmdStan failed ({sub.status}): {sub.error}")

    draws_arr = np.asarray(sub.draws, dtype=np.float64)
    expected_rows = int(chains) * int(draws)
    if draws_arr.shape != (expected_rows, len(param_names)):
        raise RuntimeError(
            f"CmdStan returned draws shape {draws_arr.shape}, expected ({expected_rows}, {len(param_names)})"
        )
    chains_3d = draws_arr.reshape(int(chains), int(draws), len(param_names))
    sampling_evals = (
        metrics.sampling_leapfrog_evals
        if getattr(metrics, "sampling_leapfrog_evals", None) is not None
        else (
            metrics.sampling_evals
            if getattr(metrics, "sampling_evals", None) is not None
            else metrics.total_evals
        )
    )
    diag = compute_sampler_diagnostics(
        chains_3d,
        compile_s=metrics.compile_seconds,
        sampling_s=metrics.sample_seconds,
        divergences=metrics.divergences,
        warmup_s=metrics.warmup_seconds,
        sampling_evals=sampling_evals,
        total_evals=None,  # save_warmup=0: CmdStan CSV records post-warmup leapfrogs only
        param_names=param_names,
    )
    diag["sampler"] = "cmdstan"
    diag["version"] = ver
    diag["git_sha"] = sha
    diag["metric"] = "diag_e"
    diag["algorithm"] = "hmc/nuts"
    diag["stanc_flags"] = list(STANC_ARGS)
    diag["make_local"] = [line for line in MAKE_LOCAL.strip().splitlines() if line]
    diag["save_warmup"] = False
    diag["stan_threads"] = stan_threads
    diag["threads"] = int(threads)
    diag["pinned_cpus"] = [int(c) for c in cpus] if cpus else []
    diag["toolchain_prewarm_s"] = float(prewarm_s)
    diag["warmup_iterations"] = int(warmup)
    diag["parent_total_s"] = float(metrics.total_seconds)
    return chains_3d, list(param_names), diag


def _constrain_unconstrained_chains(
    chains_unc: np.ndarray,
    bs_model: Any,
) -> tuple[np.ndarray, list[str]]:
    """Constrain `(C, N, unc_dim)` unconstrained draws via BridgeStan `param_constrain`."""
    arr = np.ascontiguousarray(chains_unc, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D unconstrained chains (C, N, unc_dim), got {arr.shape}")
    names = list(bs_model.param_names(include_tp=False, include_gq=False))
    c, n, _ = arr.shape
    out = np.empty((c, n, len(names)), dtype=np.float64)
    flat_in = arr.reshape(-1, arr.shape[-1])
    flat_out = out.reshape(-1, len(names))
    for i, row in enumerate(flat_in):
        flat_out[i] = bs_model.param_constrain(row, include_tp=False, include_gq=False)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("non-finite values after BridgeStan param_constrain")
    return out, names


def _run_numenomics_bridgestan_worker(
    *,
    worker_binary: Path,
    stan_path: Path,
    data_path: Path | None,
    real_so: Path,
    bs_model: Any,
    bridgestan_compile_s: float,
    chains: int,
    draws: int,
    seed: int,
    threads: int,
    cpus: Sequence[int],
    max_evals: int,
    timeout: float,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run `numenomics-worker --bridgestan-so <real_so>` on an arbitrary `.stan` model."""
    unc_dim = int(bs_model.param_unc_num())
    env = os.environ.copy()
    for k in THREAD_ENV_VARS:
        env[k] = str(int(threads))
    env["NUMENOMICS_V06_WHITEBOX"] = "1"

    with tempfile.TemporaryDirectory(prefix="check-stan-num-bs-") as td:
        out_bin = Path(td) / "approx_v2.bin"
        cmd = [
            str(worker_binary),
            "--bridgestan-so",
            str(real_so),
            "--stan-file",
            str(stan_path),
            "--max-draws",
            str(int(draws)),
            "--max-evals",
            str(int(max_evals)),
            "--max-seconds",
            f"{float(timeout):g}",
            "--seed",
            str(int(seed)),
            "--n-chains",
            str(int(chains)),
            "--threads",
            str(int(threads)),
            "--out",
            str(out_bin),
        ]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        launch_cmd, preexec_fn = _prepare_pinned_command(cmd, worker=worker_binary, cpus=cpus)
        run_kwargs: dict[str, Any] = {
            "env": env,
            "capture_output": True,
            "text": True,
            "timeout": float(timeout) if float(timeout) > 0.0 else None,
            "check": False,
        }
        if preexec_fn is not None:
            run_kwargs["preexec_fn"] = preexec_fn

        t0 = time.perf_counter()
        proc = subprocess.run(launch_cmd, **run_kwargs)

        sidecar = Path(f"{out_bin}.json")
        diag_raw: dict[str, Any] = {}
        if sidecar.is_file():
            try:
                diag_raw = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                diag_raw = {}

        if proc.returncode != 0 or not out_bin.is_file():
            err = (proc.stderr or proc.stdout or f"worker exited with {proc.returncode}")[-800:]
            raise RuntimeError(f"numenomics-worker BridgeStan fallback failed: {err}")

        try:
            res = decode_approx_v2_result(out_bin.read_bytes(), unc_dim, int(chains) * int(draws))
        except ProtocolError as exc:
            raise RuntimeError(f"numenomics-worker protocol decode error: {exc}") from exc

        if res.diagnostics_json:
            try:
                embedded = json.loads(res.diagnostics_json)
                if isinstance(embedded, dict):
                    diag_raw = {**embedded, **diag_raw}
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        if res.abstained or res.draws is None:
            raise RuntimeError(f"numenomics-worker abstained: {res.abstain_reason}")

        # S4: include parameter constraining time in `sampling_s` so it matches CmdStan fairly.
        chains_constrained, names = _constrain_unconstrained_chains(res.draws, bs_model)
        sampling_s = time.perf_counter() - t0

        divergences = int(diag_raw.get("n_divergent", 0) or 0)
        evals = int(diag_raw.get("total_evals", 0) or 0)
        samp_evals = diag_raw.get("sampling_evals")
        warmup_s = diag_raw.get("warmup_seconds")
        summary = compute_sampler_diagnostics(
            chains_constrained,
            compile_s=float(bridgestan_compile_s),
            sampling_s=float(sampling_s),
            divergences=divergences,
            warmup_s=float(warmup_s) if warmup_s is not None else None,
            sampling_evals=int(samp_evals) if samp_evals is not None else None,
            total_evals=evals,
            param_names=names,
        )
        summary["sampler"] = "numenomics_cascade"
        summary["backend"] = "bridgestan_worker_fallback"
        summary["threads"] = int(threads)
        summary["pinned_cpus"] = [int(c) for c in cpus]
        summary["route"] = diag_raw.get("kernel") or diag_raw.get("route")
        summary["worker_diagnostics"] = compact_diagnostics(diag_raw)
        return chains_constrained, names, summary


def _run_stan_bench_fallback(
    *,
    stan_bench: Path,
    stan_path: Path,
    data_path: Path | None,
    real_so: Path,
    bs_model: Any,
    bridgestan_compile_s: float,
    chains: int,
    draws: int,
    seed: int,
    threads: int,
    cpus: Sequence[int],
    max_evals: int,
    timeout: float,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Fallback runner invoking `stan_bench` when `numenomics-worker` is not available."""
    with tempfile.TemporaryDirectory(prefix="check-stan-stan-bench-") as td:
        draws_out = Path(td) / "draws.json"
        cmd = [
            str(stan_bench),
            "--bridgestan-so",
            str(real_so),
            "--stan-file",
            str(stan_path),
            "--n-chains",
            str(int(chains)),
            "--n-draws",
            str(int(draws)),
            "--budget",
            str(int(max_evals)),
            "--seed",
            str(int(seed)),
            "--threads",
            str(int(threads)),
            "--draws-out",
            str(draws_out),
        ]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        launch_cmd = cmd
        if cpus and sys.platform.startswith("linux"):
            taskset = shutil.which("taskset")
            if taskset:
                launch_cmd = [taskset, "-c", ",".join(str(int(c)) for c in cpus), *cmd]

        t0 = time.perf_counter()
        proc = subprocess.run(
            launch_cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout) if float(timeout) > 0.0 else None,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"stan_bench exited with {proc.returncode}")[-800:]
            raise RuntimeError(f"stan_bench failed: {err}")
        meta = json.loads(proc.stdout) if proc.stdout.strip() else {}
        if draws_out.is_file():
            raw_draws = json.loads(draws_out.read_text(encoding="utf-8"))
        elif "draws" in meta:
            raw_draws = meta["draws"]
        else:
            raise RuntimeError(
                "stan_bench succeeded without emitting posterior draws; "
                "build `numenomics-worker` (`cargo build --release -p numenomics-engine --bin numenomics-worker`) "
                "for full posterior draw comparison."
            )
        arr = np.asarray(raw_draws, dtype=np.float64)
        coord_space = str(meta.get("coordinate_space", "unconstrained"))
        bs_names = list(bs_model.param_names(include_tp=False, include_gq=False))
        if coord_space == "unconstrained":
            chains_constrained, names = _constrain_unconstrained_chains(arr, bs_model)
        else:
            raw_names = list(meta.get("param_names") or bs_names)
            chains_constrained, names, _ = project_constrained_draws_to_bs_names(arr, raw_names, bs_names)
        # S4: include constraining time in `sampling_s`.
        sampling_s = time.perf_counter() - t0

        divergences = int(meta.get("n_divergences", meta.get("n_divergent", 0)) or 0)
        evals = int(meta.get("n_evals", meta.get("total_evals", 0)) or 0)
        samp_evals = meta.get("sampling_evals")
        warmup_s = meta.get("warmup_seconds", meta.get("warmup_s"))
        summary = compute_sampler_diagnostics(
            chains_constrained,
            compile_s=float(bridgestan_compile_s),
            sampling_s=float(sampling_s),
            divergences=divergences,
            warmup_s=float(warmup_s) if warmup_s is not None else None,
            sampling_evals=int(samp_evals) if samp_evals is not None else None,
            total_evals=evals,
            param_names=names,
        )
        summary["sampler"] = "numenomics_cascade"
        summary["backend"] = "stan_bench_bridgestan_fallback"
        summary["threads"] = int(threads)
        summary["pinned_cpus"] = [int(c) for c in cpus]
        summary["route"] = meta.get("route") or meta.get("kernel")
        return chains_constrained, names, summary


def run_numenomics_head_to_head(
    *,
    stan_path: Path,
    data_path: Path | None,
    real_so: Path,
    bs_model: Any,
    bridgestan_compile_s: float,
    use_native_stan_import: bool,
    rebase_1based: Sequence[str],
    worker_binary: Path | None,
    stan_bench: Path | None,
    chains: int,
    draws: int,
    seed: int,
    threads: int,
    cpus: Sequence[int],
    max_evals: int,
    timeout: float,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run Numenomics Cascade via native zero-`stanc` `--stan-import` or BridgeStan fallback."""
    bs_names = list(bs_model.param_names(include_tp=False, include_gq=False))
    if use_native_stan_import and worker_binary is not None:
        raw = run_numenomics_native(
            case_id=stan_path.stem,
            model_file=stan_path,
            data_file=data_path,
            worker_binary=worker_binary,
            regime="ported",
            rebase_1based=rebase_1based,
            max_evals=int(max_evals),
            max_seconds=float(timeout),
            n_chains=int(chains),
            draws_per_chain=int(draws),
            seed=int(seed),
            threads=int(threads),
            worker_cpu=int(cpus[0]) if cpus else None,
            subprocess_timeout=float(timeout),
        )
        if raw["status"] == "ok" and raw["draws"] is not None:
            raw_chains = np.asarray(raw["draws"], dtype=np.float64)
            raw_names = list(raw.get("trace_names") or bs_names)
            # B3: canonicalize matrix names and restrict native draws to BridgeStan parameter names
            # (ignoring extra generated quantities such as `log_lik.*` that BridgeStan excludes).
            chains_3d, names, ignored_extra = project_constrained_draws_to_bs_names(
                raw_chains, raw_names, bs_names
            )
            compile_s = float(raw.get("compile_seconds", 0.0) or 0.0)
            total_s = float(raw.get("wall_seconds", 0.0) or 0.0)
            sampling_s = max(0.0, total_s - compile_s)
            diag_raw = raw.get("diagnostics") or {}
            divergences = int(diag_raw.get("n_divergent", 0) or 0)
            samp_evals = raw.get("sampling_evals", diag_raw.get("sampling_evals"))
            summary = compute_sampler_diagnostics(
                chains_3d,
                compile_s=compile_s,
                sampling_s=sampling_s,
                divergences=divergences,
                warmup_s=raw.get("warmup_seconds"),
                sampling_evals=int(samp_evals) if samp_evals is not None else None,
                total_evals=raw.get("evals"),
                param_names=names,
            )
            summary["sampler"] = "numenomics_cascade"
            summary["backend"] = "native_zero_stanc_stan_import"
            summary["threads"] = int(threads)
            summary["pinned_cpus"] = [int(c) for c in cpus]
            summary["route"] = diag_raw.get("kernel")
            summary["reduced_dim"] = diag_raw.get("reduced_dim")
            summary["original_dim"] = diag_raw.get("original_dim")
            summary["ignored_extra_params"] = ignored_extra
            summary["worker_diagnostics"] = diag_raw
            return chains_3d, names, summary
        if raw["status"] != "unsupported":
            raise RuntimeError(f"native --stan-import sampling failed ({raw['status']}): {raw.get('error')}")

    if worker_binary is not None:
        return _run_numenomics_bridgestan_worker(
            worker_binary=worker_binary,
            stan_path=stan_path,
            data_path=data_path,
            real_so=real_so,
            bs_model=bs_model,
            bridgestan_compile_s=bridgestan_compile_s,
            chains=chains,
            draws=draws,
            seed=seed,
            threads=threads,
            cpus=cpus,
            max_evals=max_evals,
            timeout=timeout,
        )

    if stan_bench is not None:
        return _run_stan_bench_fallback(
            stan_bench=stan_bench,
            stan_path=stan_path,
            data_path=data_path,
            real_so=real_so,
            bs_model=bs_model,
            bridgestan_compile_s=bridgestan_compile_s,
            chains=chains,
            draws=draws,
            seed=seed,
            threads=threads,
            cpus=cpus,
            max_evals=max_evals,
            timeout=timeout,
        )

    raise NumenomicsUnavailableError(
        "No Numenomics sampler binary found (`numenomics-worker` or `stan_bench`); "
        "pass `--worker /path/to/numenomics-worker` or `--stan-bench /path/to/stan_bench`."
    )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _fmt_float(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "—"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return format(f, fmt)
    return str(val)


def render_verification_report(report: Mapping[str, Any]) -> str:
    """Render a clean, self-contained Markdown verification report."""
    cfg = report["config"]
    parity = report["parity"]
    lines: list[str] = [
        f"# Arbitrary `.stan` Verification Report: `{Path(cfg['stan']).name}`",
        "",
        f"- **Stan model:** `{cfg['stan']}` (`sha256:{cfg['stan_sha256']}`)",
        f"- **Data file:** `{cfg['data'] or 'none'}`"
        + (f" (`sha256:{cfg['data_sha256']}`)" if cfg.get("data_sha256") else ""),
        f"- **BridgeStan:** `{cfg['bridgestan_version']}` (`compile_s={_fmt_float(cfg['bridgestan_compile_s'], '.3f')}s`)",
        f"- **Sampling config:** `chains={cfg['chains']}`, `warmup={cfg['warmup']}` (CmdStan), "
        f"`draws={cfg['draws']}`, `seed={cfg['seed']}`, `threads={cfg['threads']}`"
        + (f", `pinned_cpus={cfg['pinned_cpus']}`" if cfg.get("pinned_cpus") else "")
        + (f", `rebase_1based={','.join(cfg['rebase_1based'])}`" if cfg.get("rebase_1based") else ""),
        "",
        "## 1. Exact Log-Density & Gradient Parity vs BridgeStan (`propto=False, jacobian=True`)",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Status | `{parity['status']}` (passed={parity['passed']}) |",
        f"| Unconstrained dim -> Reduced dim | `{parity.get('unc_dim')} -> {parity.get('reduced_dim')}` |",
        f"| Fallback to BridgeStan | `{parity.get('fallback_to_bridgestan')}` |",
    ]
    if parity.get("n_probes") is not None:
        lines.extend(
            [
                f"| Probes (`tol`) | `{parity['n_probes']}` (`{_fmt_float(parity.get('tol'), '.1e')}`) |",
                f"| `max |lp_num - lp_bs|` (abs / rel) | `{_fmt_float(parity.get('max_lp_abs_err'), '.2e')}` / `{_fmt_float(parity.get('max_lp_rel_err'), '.2e')}` |",
                f"| `lp_offset_nats` (spread rel) | `{_fmt_float(parity.get('lp_offset_nats'), '.6f')}` (`{_fmt_float(parity.get('lp_offset_spread_rel'), '.2e')}`) |",
                f"| `max |grad_num - grad_bs|` (abs / rel) | `{_fmt_float(parity.get('max_grad_abs_err'), '.2e')}` / `{_fmt_float(parity.get('max_grad_rel_err'), '.2e')}` |",
                f"| `max |theta_num - theta_bs|` | `{_fmt_float(parity.get('max_theta_err'), '.2e')}` |",
            ]
        )
        if parity.get("lp_offset_ln2_multiple") is not None:
            lines.append(
                f"| Truncation constant note | Exact `{parity['lp_offset_ln2_multiple']} * ln(2)` normalized half-prior shift (gradients exact) |"
            )
    if parity.get("reduced_fd_grad_rel_err") is not None:
        lines.append(
            f"| Reduced-space FD grad rel err (`h=1e-6`) | `{_fmt_float(parity.get('reduced_fd_grad_rel_err'), '.2e')}` |"
        )
    if parity.get("error_kind") or parity.get("error"):
        lines.append(f"| Error / Refusal | `{parity.get('error_kind')}`: {parity.get('error')} |")
    if parity.get("note"):
        lines.append(f"| Note | {parity['note']} |")

    sampling = report.get("sampling")
    if sampling is not None:
        cs = sampling["cmdstan"]
        nm = sampling["numenomics"]
        ag = sampling["posterior_agreement"]
        verdict = sampling.get("verdict")
        make_local_str = ", ".join(cs.get("make_local") or [])
        lines.extend(
            [
                "",
                "## 2. Head-to-Head Sampling: CmdStan vs Numenomics Cascade",
                "",
                f"- **CmdStan build & flags:** version `{cs.get('version')}`, `algorithm={cs.get('algorithm')}`, "
                f"`metric={cs.get('metric')}`, `stanc_flags={' '.join(cs.get('stanc_flags') or [])}`, "
                f"`make_local=[{make_local_str}]`, `save_warmup={0 if cs.get('save_warmup') is False else 1}`, "
                f"`STAN_THREADS={'true' if cs.get('stan_threads') else 'false'}`, "
                f"`chains={cs['n_chains']}`, `warmup={cs.get('warmup_iterations')}`, "
                f"`draws={cs['n_draws_per_chain']}`, `threads={cs.get('threads')}`, "
                f"`toolchain_prewarm_s={_fmt_float(cs.get('toolchain_prewarm_s'), '.3f')}s` (excluded from `compile_s`; note `PRECOMPILED_HEADERS=false` adds ~5–15s to per-model C++ compile time vs a PCH-enabled CmdStan build)",
                f"- **Numenomics backend:** `{nm.get('backend')}`"
                + (f", `route={nm['route']}`" if nm.get("route") else "")
                + f", `chains={nm['n_chains']}`, `draws={nm['n_draws_per_chain']}`, `threads={nm.get('threads')}`",
                "- **Timing convention:** `sampling_s` includes warmup and parameter constraining for BOTH samplers; `total_wall_s = compile_s + sampling_s`.",
                "",
                "| Metric | CmdStan (`diag_e` NUTS) | Numenomics Cascade |",
                "|---|---:|---:|",
                f"| `compile_s` | {_fmt_float(cs['compile_s'], '.3f')} | {_fmt_float(nm['compile_s'], '.3f')} |",
                f"| `warmup_s` (subset of `sampling_s`) | {_fmt_float(cs.get('warmup_s'), '.3f')} | {_fmt_float(nm.get('warmup_s'), '.3f')} |",
                f"| `sampling_s` (incl. warmup) | {_fmt_float(cs['sampling_s'], '.3f')} | {_fmt_float(nm['sampling_s'], '.3f')} |",
                f"| `total_wall_s` (compile-inclusive) | {_fmt_float(cs['total_wall_s'], '.3f')} | {_fmt_float(nm['total_wall_s'], '.3f')} |",
                f"| `min_ess_bulk` | {_fmt_float(cs['min_ess_bulk'], '.1f')} | {_fmt_float(nm['min_ess_bulk'], '.1f')} |",
                f"| `min_ess_bulk/s` (sampling) | {_fmt_float(cs['min_ess_bulk_per_s'], '.1f')} | {_fmt_float(nm['min_ess_bulk_per_s'], '.1f')} |",
                f"| `min_ess_bulk/s` (total wall) | {_fmt_float(cs['min_ess_bulk_per_total_s'], '.1f')} | {_fmt_float(nm['min_ess_bulk_per_total_s'], '.1f')} |",
                f"| `min_ess_tail` | {_fmt_float(cs['min_ess_tail'], '.1f')} | {_fmt_float(nm['min_ess_tail'], '.1f')} |",
                f"| `min_ess_tail/s` (sampling) | {_fmt_float(cs['min_ess_tail_per_s'], '.1f')} | {_fmt_float(nm['min_ess_tail_per_s'], '.1f')} |",
                f"| `min_ess_tail/s` (total wall) | {_fmt_float(cs['min_ess_tail_per_total_s'], '.1f')} | {_fmt_float(nm['min_ess_tail_per_total_s'], '.1f')} |",
                f"| `max_rhat` (`status`) | {_fmt_float(cs['max_rhat'], '.4f')} (`{cs['rhat_status']}`) | {_fmt_float(nm['max_rhat'], '.4f')} (`{nm['rhat_status']}`) |",
                f"| `divergences` | {cs['divergences']} | {nm['divergences']} |",
                f"| `sampling_evals` (post-warmup) | {cs['sampling_evals'] if cs.get('sampling_evals') is not None else '—'} | {nm['sampling_evals'] if nm.get('sampling_evals') is not None else '—'} |",
                f"| `total_evals` (incl. warmup) | {'— (save_warmup=0)' if cs.get('total_evals') is None else cs['total_evals']} | {nm['total_evals'] if nm.get('total_evals') is not None else '—'} |",
            ]
        )
        cs_const = cs.get("excluded_constant_params") or []
        nm_const = nm.get("excluded_constant_params") or []
        if cs_const or nm_const:
            lines.append("")
            if cs_const:
                lines.append(f"- **CmdStan excluded structural constants (zero variance):** `{', '.join(cs_const[:16])}`")
            if nm_const:
                lines.append(f"- **Numenomics excluded structural constants (zero variance):** `{', '.join(nm_const[:16])}`")
        if nm.get("ignored_extra_params"):
            extra = nm["ignored_extra_params"]
            lines.append(
                f"- **Ignored non-parameter quantities (e.g. `generated quantities`):** `{len(extra)}` (`{', '.join(extra[:8])}`)"
            )

        lines.extend(
            [
                "",
                "## 3. Posterior Agreement Across All Parameters",
                "",
                f"- **Parameters compared:** `{ag['n_params']}` (`{ag.get('n_varying_params', ag['n_params'])}` varying)",
                f"- **`max |mean_num - mean_stan| / sd_stan`:** `{_fmt_float(ag['max_mean_z_err'], '.4f')}` (`{ag['max_mean_z_param']}`)",
                f"- **`max |mean_num - mean_stan| / sqrt(mcse_num^2 + mcse_stan^2)`:** `{_fmt_float(ag.get('max_mean_mcse_z'), '.4f')}` (`{ag.get('max_mean_mcse_z_param')}`)",
                f"- **`max |sd_num - sd_stan| / sd_stan`:** `{_fmt_float(ag['max_sd_rel_err'], '.4f')}` (`{ag['max_sd_rel_param']}`)",
            ]
        )
        if ag.get("structural_constant_params"):
            lines.append(
                f"- **Structural constant parameters (excluded from MCSE division):** `{', '.join(ag['structural_constant_params'][:16])}`"
            )
        if ag.get("degenerate_stan_sd_params"):
            lines.append(
                f"- **Warning (degenerate Stan SD <= 1e-12 with disagreement):** `{', '.join(ag['degenerate_stan_sd_params'][:10])}`"
            )
        if verdict is not None:
            status_word = "PASS" if verdict["passed"] else "FAIL"
            reason_str = "; ".join(verdict["reasons"]) if verdict["reasons"] else "all gates passed"
            lines.append(f"- **Overall Verdict:** **`{status_word}`** (`exit_code={verdict['exit_code']}`; {reason_str})")

        worst = sorted(
            ag["per_param"],
            key=lambda r: (
                max(
                    r["mean_z_err"] if math.isfinite(r["mean_z_err"]) else float("inf"),
                    r["sd_rel_err"] if math.isfinite(r["sd_rel_err"]) else float("inf"),
                )
            ),
            reverse=True,
        )[:5]
        if worst:
            lines.extend(
                [
                    "",
                    "| Parameter (top discrepancies) | `mean_stan` | `sd_stan` | `mean_num` | `sd_num` | `|Δmean|/sd_stan` | `|Δmean|/mcse` | `|Δsd|/sd_stan` |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in worst:
                lines.append(
                    f"| `{row['name']}` | {_fmt_float(row['mean_stan'], '.4f')} | {_fmt_float(row['sd_stan'], '.4f')} | "
                    f"{_fmt_float(row['mean_num'], '.4f')} | {_fmt_float(row['sd_num'], '.4f')} | "
                    f"{_fmt_float(row['mean_z_err'], '.4f')} | {_fmt_float(row.get('mean_mcse_z'), '.2f')} | "
                    f"{_fmt_float(row['sd_rel_err'], '.4f')} |"
                )
    return "\n".join(lines) + "\n"


def _write_json_out(path: Path | None, report: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    stan_path = Path(args.stan).expanduser().resolve()
    if not stan_path.is_file():
        print(f"ERROR: .stan file not found: {stan_path}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    data_path: Path | None = None
    if args.data is not None:
        data_path = Path(args.data).expanduser().resolve()
        if not data_path.is_file():
            print(f"ERROR: .json data file not found: {data_path}", file=sys.stderr)
            return EXIT_UNAVAILABLE

    if args.chains < 2 or args.draws < 4 or args.warmup < 0:
        print(
            f"ERROR: invalid sampling args (chains={args.chains}, warmup={args.warmup}, draws={args.draws}); "
            "require chains>=2 (for split-Rhat), warmup>=0, draws>=4",
            file=sys.stderr,
        )
        return EXIT_FAIL
    if args.n_probes < 2:
        print(f"ERROR: --n-probes must be >= 2 (got {args.n_probes})", file=sys.stderr)
        return EXIT_FAIL

    rebase_1based = parse_rebase_1based(args.rebase_1based)
    threads = int(args.threads) if args.threads is not None else min(int(args.chains), max(1, os.cpu_count() or 1))
    if threads < 1:
        print(f"ERROR: --threads must be >= 1, got {threads}", file=sys.stderr)
        return EXIT_FAIL
    cpus = pinned_cpus(threads)

    try:
        num_bench = discover_binary(
            args.num_bench,
            env_var="NUMENOMICS_NUM_BENCH",
            which_name="num_bench",
            candidates=DEFAULT_NUM_BENCH_CANDIDATES,
        )
        worker_binary = discover_binary(
            args.worker,
            env_var="NUMENOMICS_WORKER",
            which_name="numenomics-worker",
            candidates=DEFAULT_WORKER_CANDIDATES,
        )
        stan_bench = discover_binary(
            args.stan_bench,
            env_var="NUMENOMICS_STAN_BENCH",
            which_name="stan_bench",
            candidates=DEFAULT_STAN_BENCH_CANDIDATES,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE

    try:
        import bridgestan
    except ImportError as exc:
        print(
            f"ERROR: BridgeStan Python package is required as the exact Stan oracle (`pip install bridgestan`): {exc}",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE

    with tempfile.TemporaryDirectory(prefix="check-stan-bs-") as bs_tmp:
        # Compile BridgeStan in an isolated temp directory so we never pollute the user's
        # model directory and measure symmetric cold compile time alongside CmdStan.
        local_stan = Path(bs_tmp) / stan_path.name
        local_stan.write_bytes(stan_path.read_bytes())

        t_bs0 = time.perf_counter()
        real_so = compile_real_model(local_stan, bridgestan)
        bridgestan_compile_s = time.perf_counter() - t_bs0
        bs_model = bridgestan.StanModel(
            str(real_so),
            str(data_path) if data_path is not None else None,
            warn=False,
        )
        bs_names = list(bs_model.param_names(include_tp=False, include_gq=False))

        parity = run_bridgestan_parity_check(
            stan_path=stan_path,
            data_path=data_path,
            bs_model=bs_model,
            num_bench=num_bench,
            seed=int(args.seed),
            n_probes=int(args.n_probes),
            tol=float(args.parity_tol),
            rebase_1based=rebase_1based,
        )

        report: dict[str, Any] = {
            "schema": "apin.check_stan_model.v1",
            "config": {
                "stan": str(stan_path),
                "stan_sha256": _sha256(stan_path),
                "data": str(data_path) if data_path is not None else None,
                "data_sha256": _sha256(data_path) if data_path is not None else None,
                "bridgestan_version": getattr(bridgestan, "__version__", "unknown"),
                "bridgestan_compile_s": bridgestan_compile_s,
                "chains": int(args.chains),
                "warmup": int(args.warmup),
                "draws": int(args.draws),
                "seed": int(args.seed),
                "threads": threads,
                "pinned_cpus": cpus,
                "rebase_1based": rebase_1based,
                "parity_only": bool(args.parity_only),
                "n_probes": int(args.n_probes),
                "parity_tol": float(args.parity_tol),
            },
            "parity": parity,
            "sampling": None,
        }

        # Hard parity error or mismatch must ALWAYS fail loudly before sampling.
        if parity["status"] in ("mismatch", "error"):
            print(render_verification_report(report), end="")
            _write_json_out(args.json_out, report)
            return EXIT_FAIL

        if args.parity_only:
            print(render_verification_report(report), end="")
            _write_json_out(args.json_out, report)
            if parity["passed"]:
                return EXIT_OK
            if parity["status"] == "unsupported_stan_import":
                return EXIT_UNSUPPORTED_PARITY_ONLY
            if parity["status"] == "not_verified_reduced":
                return EXIT_FAIL
            return EXIT_UNAVAILABLE

        try:
            stan_chains, stan_names, stan_summary = run_cmdstan_head_to_head(
                stan_path=stan_path,
                data_path=data_path,
                param_names=bs_names,
                chains=int(args.chains),
                warmup=int(args.warmup),
                draws=int(args.draws),
                seed=int(args.seed),
                threads=threads,
                timeout=float(args.timeout),
                cpus=cpus,
                cmdstan_path=args.cmdstan,
            )
            num_chains, num_names, num_summary = run_numenomics_head_to_head(
                stan_path=stan_path,
                data_path=data_path,
                real_so=real_so,
                bs_model=bs_model,
                bridgestan_compile_s=bridgestan_compile_s,
                use_native_stan_import=bool(parity.get("stan_import_supported") and parity.get("passed")),
                rebase_1based=rebase_1based,
                worker_binary=worker_binary,
                stan_bench=stan_bench,
                chains=int(args.chains),
                draws=int(args.draws),
                seed=int(args.seed),
                threads=threads,
                cpus=cpus,
                max_evals=int(args.max_evals),
                timeout=float(args.timeout),
            )
            stan_summary, num_summary, _joint_consts = reconcile_head_to_head_diagnostics(
                stan_chains=stan_chains,
                stan_names=stan_names,
                stan_summary=stan_summary,
                num_chains=num_chains,
                num_names=num_names,
                num_summary=num_summary,
            )
            agreement = compute_posterior_agreement(num_chains, num_names, stan_chains, stan_names)
            verdict = evaluate_sampling_verdict(
                cmdstan_summary=stan_summary,
                numenomics_summary=num_summary,
                agreement=agreement,
                parity=parity,
                mean_mcse_z_thresh=float(args.mean_z_thresh),
                sd_rel_thresh=float(args.sd_rel_thresh),
                rhat_thresh=float(args.rhat_thresh),
                max_divergences=int(args.max_divergences),
            )
        except (CmdStanUnavailableError, NumenomicsUnavailableError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return EXIT_UNAVAILABLE
        except Exception as exc:
            print(f"ERROR: head-to-head sampling failed: {exc}", file=sys.stderr)
            return EXIT_FAIL

        report["sampling"] = {
            "cmdstan": stan_summary,
            "numenomics": num_summary,
            "posterior_agreement": agreement,
            "verdict": verdict,
        }
        print(render_verification_report(report), end="")
        _write_json_out(args.json_out, report)
        return int(verdict["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
