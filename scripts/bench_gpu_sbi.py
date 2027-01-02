#!/usr/bin/env python3
"""GPU-focused SBI & Amortized Bayesian Inference benchmark runner (`gpu-5090`, `gpu-T4`, ...)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("KERAS_BACKEND", "jax")

APIN_ROOT = Path(__file__).resolve().parents[1]
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

from apin_eval.sbi_contracts import pin_sbi_threads


def _preparse_cpu_threads(argv: list[str] | None) -> int | None:
    raw = sys.argv[1:] if argv is None else list(argv)
    for i, tok in enumerate(raw):
        if tok == "--cpu-threads" and i + 1 < len(raw) and raw[i + 1].isdigit():
            return max(1, int(raw[i + 1]))
        if tok.startswith("--cpu-threads="):
            val = tok.split("=", 1)[1]
            if val.isdigit():
                return max(1, int(val))
    return None


if __name__ == "__main__":
    if _pre_t := _preparse_cpu_threads(None):
        pin_sbi_threads(_pre_t, set_xla=True, set_torch=False, enforce_affinity=False)

from apin_eval.sbi_gpu_lane import (
    GPU_SBI_PRESET_ALIASES,
    GPU_SBI_PRESET_NAMES,
    build_gpu_sbi_methods,
    build_gpu_sbi_preset,
    probe_gpu_sbi_environment,
    run_gpu_sbi_benchmark,
    write_gpu_sbi_report,
)


def _parse_int_csv(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    vals = [int(s.strip()) for s in raw.split(",") if s.strip()]
    if not vals or min(vals) < 1:
        raise ValueError("budgets must be positive integers")
    return vals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=(*GPU_SBI_PRESET_NAMES, *GPU_SBI_PRESET_ALIASES),
        default="gpu_smoke",
        help=(
            "Locked hardware-neutral GPU SBI benchmark preset "
            f"({', '.join(GPU_SBI_PRESET_NAMES)}; legacy *_5090 aliases accepted)"
        ),
    )
    parser.add_argument(
        "--methods",
        default="gpu_flagship",
        help="gpu_flagship, all, fast_core, or comma-separated method IDs",
    )
    parser.add_argument("--budgets", default=None, help="Optional comma-separated simulation budgets (downgrades tier)")
    parser.add_argument("--families", default="", help="Optional comma-separated subset of preset families")
    parser.add_argument("--seeds", type=int, default=None, help="Optional seed count override")
    parser.add_argument("--seed", type=int, default=20261231, help="Base RNG seed")
    parser.add_argument("--n-eval", type=int, default=None, help="Optional held-out observation count")
    parser.add_argument("--n-draws", type=int, default=None, help="Optional posterior draws per observation")
    parser.add_argument("--n-ref-cases", type=int, default=None, help="Optional reference-posterior cases")
    parser.add_argument("--cpu-threads", type=int, default=1, help="CPU threads for CPU-eligible methods (e.g. Prism CPU inference)")
    parser.add_argument("--hardware-profile", default=None, help="Explicit hardware profile override (validated against probe)")
    parser.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help="Permit running on a CPU-only host for CI smoke testing (disables fail-closed GPU check)",
    )
    parser.add_argument(
        "--no-clear-jax-caches",
        action="store_true",
        help="Keep warm JAX compilation caches across methods/tasks (default clears between methods)",
    )
    parser.add_argument("--probe-only", action="store_true", help="Print GPU SBI environment probe JSON and exit")
    parser.add_argument("--output", default="/tmp/prism_sbi_gpu_benchmark.json")
    args = parser.parse_args(argv)

    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be >= 1")

    env = probe_gpu_sbi_environment(
        hardware_profile_override=args.hardware_profile,
        cpu_cores_pinned=args.cpu_threads,
    )
    if args.probe_only:
        print(json.dumps(env.to_dict(), indent=2, allow_nan=False))
        return 0

    preset = build_gpu_sbi_preset(args.preset)
    family_filter = {s.strip() for s in args.families.split(",") if s.strip()}
    if family_filter:
        known = {sf.family_id for sf in preset.families}
        missing = sorted(family_filter - known)
        if missing:
            parser.error(f"unknown families for preset {args.preset!r}: {missing}")
        preset = type(preset)(
            name=preset.name,
            evidence_tier="custom_override",
            families=tuple(sf for sf in preset.families if sf.family_id in family_filter),
            budgets=preset.budgets,
            n_eval=preset.n_eval,
            n_draws=preset.n_draws,
            n_ref_cases=preset.n_ref_cases,
            seeds=preset.seeds,
            description=preset.description,
        )

    budgets = _parse_int_csv(args.budgets)
    require_gpu = not args.allow_cpu_smoke
    sbi_dev = "cuda" if require_gpu else None

    def _make_methods(sf):
        return build_gpu_sbi_methods(
            args.methods,
            has_oracle=sf.base.has_log_density,
            cpu_threads=args.cpu_threads,
            hardware_profile=args.hardware_profile,
            sbi_device=sbi_dev,
        )

    payload = run_gpu_sbi_benchmark(
        preset,
        methods_factory=_make_methods,
        budgets=budgets,
        seeds=args.seeds,
        base_seed=args.seed,
        n_eval=args.n_eval,
        n_draws=args.n_draws,
        n_ref_cases=args.n_ref_cases,
        require_gpu=require_gpu,
        clear_jax_caches=not args.no_clear_jax_caches,
        enable_nvidia_smi_poll=env.nvidia_smi_available,
        preset_overridden=bool(family_filter),
        env_report=env,
        on_row=lambda rec: print(json.dumps(rec, allow_nan=False), flush=True),
    )
    out = write_gpu_sbi_report(payload, args.output)
    print(f"Wrote GPU SBI benchmark report to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
