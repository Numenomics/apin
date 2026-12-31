#!/usr/bin/env python3
"""Colab lighthouse runner. Default to development tasks, opt in to locked holdouts."""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("KERAS_BACKEND", "jax")

APIN_ROOT = Path(__file__).resolve().parents[1]
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

# Pin BLAS/OpenMP/Rayon/XLA threads BEFORE importing NumPy/SciPy/JAX/Torch.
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


from apin_eval.sbi_contracts import pin_sbi_threads

# When invoked as a CLI script, always pin CPU threads (defaulting to 1) BEFORE importing
# NumPy/SciPy/JAX/Torch so OpenBLAS/XLA initialize with the declared thread count.
if __name__ == "__main__":
    pin_sbi_threads(_preparse_cpu_threads(None) or 1, set_xla=True, set_torch=False, enforce_affinity=True)
elif _pre_threads := _preparse_cpu_threads(None):
    pin_sbi_threads(_pre_threads, set_xla=True, set_torch=False, enforce_affinity=True)

from apin_eval.prism_eval import (
    BayesFlowPeerMethod,
    FrozenBankAbcBaseline,
    OraclePolishedMethodWrapper,
    RepairedAegisJaxMethod,
    SbiPeerMethod,
    build_prism_amortized_panel,
    build_prism_frontier_amortized_families,
    build_prism_frontier_sbi_families,
    build_prism_sbi_panel,
    build_robustness_test_banks,
    build_shared_simulation_bank,
    build_shared_test_bank,
    evaluate_frozen_banks,
    make_exchangeable_normal_varn_structured,
)
from apin_eval.sbi import AmortizedNPESolver, PriorOnlyNegativeControl
from apin_eval.sbi_tracks import (
    PriorModelControl,
    SummaryLogisticModelClassifier,
    build_funnel_stage,
    evaluate_model_comparison_task,
    make_mc_ar1_vs_ar2,
    make_mc_gauss_vs_student_t,
)
from apin_eval.contenders.prism_contender import PrismContender
from apin_eval.contenders.sbi_contender import CascadeRepeatedSolver


def _methods(oracle, selection, *, cpu_threads: int = 1, hardware_profile: str | None = None):
    npe = AmortizedNPESolver()
    core = [
        PriorOnlyNegativeControl(),
        FrozenBankAbcBaseline(),
        npe,
        CascadeRepeatedSolver(),
        PrismContender(
            polish_with_oracle=oracle,
            cpu_cores_pinned=cpu_threads,
            hardware_profile=hardware_profile if (hardware_profile and hardware_profile.startswith("cpu")) else None,
        ),
    ]
    if oracle:
        raw = PrismContender(
            polish_with_oracle=False,
            cpu_cores_pinned=cpu_threads,
            hardware_profile=hardware_profile if (hardware_profile and hardware_profile.startswith("cpu")) else None,
        )
        raw.method_id = "prism_raw"
        core.extend([raw, OraclePolishedMethodWrapper(npe)])
    if selection == "fast_core":
        return core
    peer_kw = {"cpu_cores_pinned": cpu_threads, "hardware_profile": hardware_profile}
    peers = [
        RepairedAegisJaxMethod(**peer_kw),
        *(BayesFlowPeerMethod(architecture=k, **peer_kw) for k in BayesFlowPeerMethod.architectures),
        *(SbiPeerMethod(method_kind=k, **peer_kw) for k in ("npe", "fmpe", "npse", "simformer")),
    ]
    methods = core + peers
    if oracle:
        methods.extend(
            OraclePolishedMethodWrapper(m)
            for m in peers
            if m.method_id
            in {"aegis_repaired_static_mask", "bf_coupling_affine", "bf_coupling_spline", "sbi_npe_nsf"}
        )
    if selection == "all":
        return methods
    return [m for m in methods if m.method_id in _csv(selection)]


def _csv(value):
    return {s.strip() for s in value.split(",") if s.strip()}


@contextmanager
def _deadline(seconds):
    """Optional POSIX wall limit per fit or test scenario, checked at Python signal boundaries."""
    if not seconds:
        yield
        return

    def expire(*_):
        raise TimeoutError(f"exceeded {seconds:g}s wall budget")

    old = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _environment():
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "prism_backend": os.environ.get("NUMENOMICS_PRISM_BACKEND", "auto"),
    }
    for package in ("bayesflow", "keras", "sbi", "torch", "jax", "numpy", "scipy"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    return info


def _resolve_methods(oracle, selection, *, cpu_threads: int = 1, hardware_profile: str | None = None):
    if cpu_threads == 1 and hardware_profile is None:
        return _methods(oracle, selection)
    return _methods(oracle, selection, cpu_threads=cpu_threads, hardware_profile=hardware_profile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2, 3, 4, 5),
        default=None,
        help="5-stage compute funnel preset (1=fast_dev, 2=dev_regression, 3=sealed_promotion, 4=scale_stress, 5=publication)",
    )
    parser.add_argument(
        "--panel",
        "--split",
        choices=("dev", "holdout", "all", "frontier", "full"),
        default="dev",
        help="all includes dev and holdout, full also includes frontier",
    )
    parser.add_argument("--methods", default="all", help="all, fast_core or comma-separated method IDs")
    parser.add_argument("--budgets", default=None, help="comma-separated simulation budgets (default 1000,5000 or stage preset)")
    parser.add_argument("--tracks", default="sbi,amortized", help="sbi,amortized,robustness")
    parser.add_argument("--families", default="")
    parser.add_argument("--seeds", type=int, default=None, help="number of consecutive seeds")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--n-eval", type=int, default=None)
    parser.add_argument("--n-draws", type=int, default=None)
    parser.add_argument("--n-ref-cases", type=int, default=None)
    parser.add_argument(
        "--timeout-s", type=float, default=0, help="optional wall limit per fit or evaluation"
    )
    parser.add_argument(
        "--cpu-threads", type=int, default=1, help="pinned CPU threads for deterministic cpu-1 / cpu-N lanes"
    )
    parser.add_argument(
        "--hardware-profile",
        default=None,
        help="explicit hardware profile override (e.g. cpu-1, cpu-6, gpu-T4, gpu-5090); auto-detected if omitted",
    )
    parser.add_argument("--output", default="/tmp/prism_sbi_benchmark.json")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be >= 1")
    pin_sbi_threads(args.cpu_threads, set_xla=True, set_torch=False, enforce_affinity=True)
    stage_spec = build_funnel_stage(args.stage) if args.stage is not None else None
    stage_overridden = False
    if stage_spec is not None:
        if any(
            x is not None
            for x in (args.budgets, args.seeds, args.n_eval, args.n_draws, args.n_ref_cases)
        ) or bool(_csv(args.families)):
            stage_overridden = True
    if args.budgets is None:
        args.budgets = ",".join(str(b) for b in (stage_spec.budgets if stage_spec else (1000, 5000)))
    if args.seeds is None:
        args.seeds = stage_spec.seeds if stage_spec else 1
    if args.n_eval is None:
        args.n_eval = stage_spec.n_eval if stage_spec else 40
    if args.n_draws is None:
        args.n_draws = stage_spec.n_draws if stage_spec else 256
    if args.n_ref_cases is None:
        args.n_ref_cases = stage_spec.n_ref_cases if stage_spec else 10
    budgets = list(dict.fromkeys(int(s) for s in args.budgets.split(",")))
    if min(*budgets, args.seeds, args.n_eval, args.n_draws) < 1 or args.n_ref_cases < 0 or args.timeout_s < 0:
        parser.error("budgets, seeds, observations and draws must be positive")
    tracks = _csv(args.tracks)
    if not tracks or tracks - {"sbi", "amortized", "robustness", "model_comparison"}:
        parser.error("unknown or empty track selection")
    known = {m.method_id for m in _resolve_methods(True, "all", cpu_threads=args.cpu_threads)}
    if args.methods not in {"all", "fast_core"} and _csv(args.methods) - known:
        parser.error(f"unknown methods {sorted(_csv(args.methods) - known)}")
    families = _csv(args.families)
    panel = []
    if stage_spec is not None:
        for sf in stage_spec.families:
            if sf.base.has_log_density and "amortized" in tracks:
                panel.append(sf)
            elif (not sf.base.has_log_density) and (tracks & {"sbi", "robustness"}):
                panel.append(sf)
        if len(panel) < len(stage_spec.families):
            stage_overridden = True
    else:
        if args.panel != "frontier":
            split = "all" if args.panel == "full" else args.panel
            if tracks & {"sbi", "robustness"}:
                panel.extend(build_prism_sbi_panel(split=split))
            if split != "holdout":
                if "amortized" in tracks:
                    panel.extend(build_prism_amortized_panel())
                if "robustness" in tracks:
                    panel.append(make_exchangeable_normal_varn_structured())
        if args.panel in {"frontier", "full"}:
            if tracks & {"sbi", "robustness"}:
                panel.extend(build_prism_frontier_sbi_families())
            if "amortized" in tracks:
                panel.extend(build_prism_frontier_amortized_families())
    if families - {s.family_id for s in panel}:
        parser.error("selected family unavailable for these tracks and split")
    if stage_spec is not None:
        evidence_tier = "custom_override" if stage_overridden else stage_spec.evidence_tier
    else:
        evidence_tier = "sealed_promotion" if args.panel == "holdout" else "dev_regression"
    output = Path(args.output)
    output.parent.mkdir(exist_ok=True, parents=True)
    payload = {
        "schema_version": "prism.sbi_bench.v2",
        "evidence_tier": evidence_tier,
        "stage": stage_spec.stage if stage_spec else None,
        "stage_overridden": stage_overridden,
        "hardware": _environment(),
        "config": vars(args),
        "generated_at_epoch": time.time(),
        "track_a_sbi": [],
        "track_c_amortized": [],
        "track_d_robustness": [],
        "track_e_model_comparison": [],
    }

    def record(row):
        track = "track_c_amortized" if sf.base.has_log_density else "track_a_sbi"
        if row["scenario"] != "in_distribution":
            track = "track_d_robustness"
        payload[track].append(row)
        tmp = output.with_name(output.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
        tmp.replace(output)
        print(json.dumps(row), flush=True)

    def error(method, scenario, exc, *, phase, elapsed_s, hardware_used):
        record(
            {
                "method_id": method,
                "scenario": scenario,
                "seed": seed,
                "n_sim": budget,
                "family_id": sf.family_id,
                "split": sf.split,
                "status": f"error:{type(exc).__name__}: {exc}",
                "phase": phase,
                "elapsed_s": elapsed_s,
                "hardware_used": hardware_used,
            }
        )

    for sf in panel:
        if families and sf.family_id not in families:
            continue
        oracle = sf.base.has_log_density
        methods = _resolve_methods(
            oracle,
            args.methods,
            cpu_threads=args.cpu_threads,
            hardware_profile=args.hardware_profile,
        )
        if not methods:
            continue
        for seed in range(args.seed, args.seed + args.seeds):
            settings = (sf, args.n_eval, args.n_draws, args.n_ref_cases, seed)
            tests = []
            if oracle or ("sbi" in tracks and sf.family_id != "exchangeable_normal_varn"):
                tests.append(build_shared_test_bank(*settings))
            if "robustness" in tracks and not oracle:
                tests.extend(build_robustness_test_banks(*settings))
            for budget in budgets:
                bank = build_shared_simulation_bank(sf, budget, seed)
                evaluate_frozen_banks(
                    sf,
                    methods,
                    bank,
                    tests,
                    args.n_draws,
                    seed,
                    on_error=error,
                    on_result=lambda row: record(asdict(row)),
                    cell_guard=partial(_deadline, args.timeout_s),
                )
    run_mc = bool((stage_spec is not None and stage_spec.include_model_comparison) or ("model_comparison" in tracks))
    if run_mc:
        mc_methods = [PriorModelControl(), SummaryLogisticModelClassifier()]
        mc_train = min(max(budgets), 2000)
        mc_eval = max(args.n_eval, 100)
        for seed in range(args.seed, args.seed + args.seeds):
            for task in (make_mc_gauss_vs_student_t(), make_mc_ar1_vs_ar2()):
                for rep in evaluate_model_comparison_task(task, mc_methods, n_train=mc_train, n_eval=mc_eval, seed=seed):
                    row = asdict(rep)
                    payload["track_e_model_comparison"].append(row)
                    tmp = output.with_name(output.name + ".tmp")
                    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
                    tmp.replace(output)
                    print(json.dumps(row), flush=True)

    if not any(
        payload[k]
        for k in ("track_a_sbi", "track_c_amortized", "track_d_robustness", "track_e_model_comparison")
    ):
        parser.error("no cells selected")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
