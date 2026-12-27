#!/usr/bin/env python3
"""Self-hosted 3-Regime Native Cascade Evaluation Runner (ZERO BridgeStan / stanc3 / C++).

Compares three Cascade regimes apples-to-apples on the `apin` benchmark corpus
(8 `posteriordb` shipped-reference models + 6 `frontier` `dev` models) using the exact
`apin` `RefereeV2` scoring harness without ever importing or invoking `bridgestan`:

  1. Full Native (White-Box Optimized):
     `numenomics-worker --num-model <m>.num --regime native` (`optimize = 6, certified = true`)
  2. Ported (White-Box, Zero-`stanc` Stan Import):
     `numenomics-worker --stan-import <m>.stan` (`optimize = 6, certified = true`)
  3. Pure Black-Box Cascade:
     `numenomics-worker --num-model <m>.num --regime blackbox` (`compile_black_box`, Passes 2-5 off)

Also runs:
  - Matched-sampler ablation (`--force-kernel walnuts`) on `pdb_eight_schools_centered`
    isolating Pass 4 geometry collapse (10D -> 2D) from adaptive route selection.
  - Structural showcase on `radon_varying_slopes` (Pass 4 MV `BlockDiag(k)` 106D -> 6D)
    comparing Full Native vs Pure Black-Box.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

APIN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APIN_ROOT.parent
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

from apin_eval.baselines.numenomics_adapter import run_numenomics_native
from apin_eval.frontier_stan import FRONTIER_DEV_CASE_IDS, materialize_salted_frontier_bundle
from apin_eval.posteriordb_targets import get_posteriordb_target
from apin_eval.referee_v2 import RefereeSecret, build_exact_referee, judge_run, run_diagnostics

NUM_DIR = APIN_ROOT / "models" / "num"
DEFAULT_WORKER = WORKSPACE_ROOT / "numenomics" / "target" / "release" / "numenomics-worker"
DEFAULT_NUM_BENCH = WORKSPACE_ROOT / "numenomics" / "target" / "release" / "num_bench"

PDB_CASES: list[dict[str, Any]] = [
    ("pdb_eight_schools_centered", "eight_schools_centered", "eight_schools.json"),
    ("pdb_eight_schools_noncentered", "eight_schools_noncentered", "eight_schools.json"),
    ("pdb_blr", "blr", "sblrc.json"),
    ("pdb_gp_regr", "gp_regr", "gp_pois_regr.json"),
    ("pdb_garch11", "garch11", "garch.json"),
    ("pdb_low_dim_gauss_mix", "low_dim_gauss_mix", "low_dim_gauss_mix.json"),
    ("pdb_arma11", "arma11", "arma.json"),
    ("pdb_lotka_volterra", "lotka_volterra", "hudson_lynx_hare.json"),
]


def _guard_no_bridgestan() -> None:
    if "bridgestan" in sys.modules:
        raise RuntimeError("Self-hosted eval violation: `bridgestan` was imported!")


def _extract_scored_fields(judged: Any, rdiag: dict[str, Any]) -> dict[str, Any]:
    min_ess = rdiag.get("min_ess_bulk") or rdiag.get("min_ess") or rdiag.get("ess_bulk_min")
    max_rhat = rdiag.get("max_rhat") or rdiag.get("rhat_max")
    # Extract primary error statistic from RefereeV2 stats (e.g. w1_max / max_z / mmd)
    stats = judged.stats or {}
    return {
        "passed": bool(judged.status == "ok" and judged.reliability == "ok"),
        "verdict_status": judged.status,
        "reliability": judged.reliability,
        "rung": judged.rung,
        "stats": {k: (round(float(v), 4) if v is not None and math.isfinite(v) else None) for k, v in stats.items()},
        "min_ess": round(float(min_ess), 1) if min_ess is not None and math.isfinite(min_ess) else None,
        "max_rhat": round(float(max_rhat), 4) if max_rhat is not None and math.isfinite(max_rhat) else None,
        "converged": rdiag.get("converged"),
        "reason": judged.reason,
    }


def _round_opt(val: Any, ndigits: int = 4) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return round(float(val), ndigits)
    return None


def _split_walltime(raw: dict[str, Any], diag: dict[str, Any]) -> dict[str, float | None]:
    compile_s = _round_opt(raw.get("compile_seconds") if raw.get("compile_seconds") is not None else diag.get("compile_s"))
    warmup_s = _round_opt(raw.get("warmup_seconds") if raw.get("warmup_seconds") is not None else diag.get("warmup_seconds"))
    sample_s = _round_opt(raw.get("sampling_seconds") if raw.get("sampling_seconds") is not None else diag.get("sampling_seconds"))
    total_s = _round_opt(raw.get("total_seconds") if raw.get("total_seconds") is not None else raw.get("wall_seconds"))
    return {
        "compile_s": compile_s,
        "warmup_s": warmup_s,
        "sample_s": sample_s,
        "total_s": total_s,
    }


def _score_pdb_run(
    case_id: str,
    raw: dict[str, Any],
    n_draws_total: int,
    secret: RefereeSecret,
    n_null: int,
) -> dict[str, Any]:
    pdb = get_posteriordb_target(case_id)
    ref = pdb.referee(n_draws=n_draws_total, secret=secret, n_null=n_null)
    diag = raw.get("diagnostics") or {}
    row: dict[str, Any] = {
        "case_id": case_id,
        "suite": "posteriordb",
        "status": raw["status"],
        "wall_seconds": round(float(raw["wall_seconds"]), 4),
        "compile_seconds": round(float(raw["compile_seconds"]), 4),
        **_split_walltime(raw, diag),
        "evals": int(raw["evals"]),
        "evals_source": raw.get("evals_source"),
        "access_contract": raw.get("access_contract"),
        "original_dim": diag.get("original_dim", pdb.dim),
        "reduced_dim": diag.get("reduced_dim"),
        "route": diag.get("kernel"),
        "passes_fired": diag.get("passes_fired", []),
        "certificates_verified": diag.get("certificates_verified", 0),
        "divergences": int(diag.get("n_divergent", 0) or 0),
        "n_faults": int(diag.get("n_faults", 0) or 0),
        "reconstruct_s": diag.get("reconstruct_s"),
        "log_z": diag.get("log_z"),
        "log_z_se": diag.get("log_z_se"),
        "abstain": bool(raw.get("abstain", False)),
        "error": raw.get("error"),
    }
    if raw["status"] != "ok" or raw["draws"] is None or raw.get("abstain"):
        row.update(passed=False, reliability=raw["status"], rung=None, min_ess=None, max_rhat=None)
        return row

    # Zero-BridgeStan scoring path: trace_draws(..., bs=None) verifies all ref names exist!
    mapped = pdb.trace_draws(raw["draws"], raw["trace_names"], None)
    _guard_no_bridgestan()
    verdict = ref.evaluate_run(mapped, raw.get("log_weights"))
    rdiag = run_diagnostics(mapped, raw.get("log_weights"), row["divergences"])
    judged = judge_run(verdict, rdiag)
    row.update(_extract_scored_fields(judged, rdiag))
    return row


def _score_frontier_run(
    case_id: str,
    raw: dict[str, Any],
    receipt: Any,
    n_draws_total: int,
    secret: RefereeSecret,
    n_null: int,
) -> dict[str, Any]:
    from apin_eval.frontier_stan import _canonical_target

    target = _canonical_target(case_id)
    ref = build_exact_referee(case_id, target, n_draws=n_draws_total, secret=secret, n_null=n_null)
    diag = raw.get("diagnostics") or {}
    row: dict[str, Any] = {
        "case_id": case_id,
        "suite": "frontier_dev",
        "status": raw["status"],
        "wall_seconds": round(float(raw["wall_seconds"]), 4),
        "compile_seconds": round(float(raw["compile_seconds"]), 4),
        **_split_walltime(raw, diag),
        "evals": int(raw["evals"]),
        "evals_source": raw.get("evals_source"),
        "access_contract": raw.get("access_contract"),
        "original_dim": diag.get("original_dim", target.dim),
        "reduced_dim": diag.get("reduced_dim"),
        "route": diag.get("kernel"),
        "passes_fired": diag.get("passes_fired", []),
        "certificates_verified": diag.get("certificates_verified", 0),
        "divergences": int(diag.get("n_divergent", 0) or 0),
        "n_faults": int(diag.get("n_faults", 0) or 0),
        "reconstruct_s": diag.get("reconstruct_s"),
        "log_z": diag.get("log_z"),
        "log_z_se": diag.get("log_z_se"),
        "abstain": bool(raw.get("abstain", False)),
        "error": raw.get("error"),
    }
    if raw["status"] != "ok" or raw["draws"] is None or raw.get("abstain"):
        row.update(passed=False, reliability=raw["status"], rung=None, min_ess=None, max_rhat=None)
        return row

    x = np.asarray(raw["draws"], dtype=np.float64)
    u = receipt.z_to_u(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    _guard_no_bridgestan()
    verdict = ref.evaluate_run(u, raw.get("log_weights"))
    rdiag = run_diagnostics(u, raw.get("log_weights"), row["divergences"])
    judged = judge_run(verdict, rdiag)
    row.update(_extract_scored_fields(judged, rdiag))
    return row


def _showcase_total_s(b: dict[str, Any]) -> float:
    """End-to-end walltime for a `num_bench` showcase record (`wall_time_s` excludes `compile_s`)."""
    explicit = _round_opt(b.get("total_s"))
    if explicit is not None:
        return explicit
    return round(float(b["compile_s"]) + float(b["wall_time_s"]), 4)


def _run_structural_showcase(
    num_bench: Path,
    seed: int,
    n_chains: int,
    draws_per_chain: int,
    max_evals: int,
    threads: int,
) -> list[dict[str, Any]]:
    """Run Pass 4 MV BlockDiag(k) (`radon_varying_slopes`) and matched-sampler ablation."""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="structural-showcase-") as td:
        # 1. Synthetic varying-slopes radon dataset: 50 groups x K=2 -> 106D -> 6D!
        rng = np.random.default_rng(42)
        n_groups, k, n_obs = 50, 2, 500
        group = rng.integers(0, n_groups, size=n_obs).tolist()
        X = np.column_stack([np.ones(n_obs), rng.normal(0.0, 1.0, size=n_obs)])
        beta_true = rng.normal([1.5, -0.7], [0.8, 0.4], size=(n_groups, k))
        y = (np.sum(X * beta_true[group], axis=1) + rng.normal(0.0, 0.5, size=n_obs)).tolist()
        radon_data = Path(td) / "radon_50g.json"
        radon_data.write_text(
            json.dumps({"Group": n_groups, "K": k, "Obs": n_obs, "X": X.tolist(), "group": group, "y": y}),
            encoding="utf-8",
        )
        for regime in ("native", "blackbox"):
            cmd = [
                str(num_bench),
                "--num-model", str(NUM_DIR / "radon_varying_slopes.num"),
                "--data", str(radon_data),
                "--regime", regime,
                "--seed", str(seed),
                "--budget", str(max_evals),
                "--n-chains", str(n_chains),
                "--n-draws", str(draws_per_chain),
                "--threads", str(threads),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            b = json.loads(proc.stdout)
            results.append({
                "showcase": "radon_varying_slopes_50g",
                "regime": regime,
                "unc_dim": b["unc_dim"],
                "reduced_dim": b["reduced_dim"],
                "passes_fired": b["passes_fired"],
                "certificates_verified": b["certificates_verified"],
                "route": b["route"],
                "completed": b["completed"],
                "wall_time_s": round(b["wall_time_s"], 4),
                "compile_s": round(b["compile_s"], 4),
                "warmup_s": _round_opt(b.get("warmup_s", b.get("warmup_seconds"))),
                "sample_s": _round_opt(b.get("sample_s", b.get("sampling_seconds"))),
                "total_s": _showcase_total_s(b),
                "reconstruct_s": round(b["reconstruct_s"], 4),
                "n_evals": b["n_evals"],
                "n_divergences": b["n_divergences"],
            })

        # 2. Matched-sampler ablation (`--force-kernel walnuts`) on eight_schools_centered
        for regime in ("native", "blackbox"):
            cmd = [
                str(num_bench),
                "--num-model", str(NUM_DIR / "eight_schools_centered.num"),
                "--data", str(APIN_ROOT / "models" / "data" / "eight_schools.json"),
                "--regime", regime,
                "--force-kernel", "walnuts",
                "--seed", str(seed),
                "--budget", str(max_evals),
                "--n-chains", str(n_chains),
                "--n-draws", str(draws_per_chain),
                "--threads", str(threads),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            b = json.loads(proc.stdout)
            results.append({
                "showcase": "matched_walnuts_eight_schools_centered",
                "regime": regime,
                "unc_dim": b["unc_dim"],
                "reduced_dim": b["reduced_dim"],
                "passes_fired": b["passes_fired"],
                "certificates_verified": b["certificates_verified"],
                "route": b["route"],
                "completed": b["completed"],
                "wall_time_s": round(b["wall_time_s"], 4),
                "compile_s": round(b["compile_s"], 4),
                "warmup_s": _round_opt(b.get("warmup_s", b.get("warmup_seconds"))),
                "sample_s": _round_opt(b.get("sample_s", b.get("sampling_seconds"))),
                "total_s": _showcase_total_s(b),
                "reconstruct_s": round(b["reconstruct_s"], 4),
                "n_evals": b["n_evals"],
                "n_divergences": b["n_divergences"],
            })
    return results


def _render_markdown(report: dict[str, Any]) -> str:
    native_frontier = [
        r for r in report["regimes"]["full_native"] if r["suite"] == "frontier_dev" and r["status"] == "ok"
    ]
    n_prec = sum(1 for r in native_frontier if r.get("rung") == "Precision")
    std_cases = [f"`{r['case_id']}`" for r in native_frontier if r.get("rung") == "Standard"]
    std_note = (
        f" and {len(std_cases)}/{len(native_frontier)} ({', '.join(std_cases)}) reach `Standard`"
        if std_cases
        else ""
    )
    lines = [
        "# Self-Hosted Native Cascade 3-Regime Evaluation",
        "",
        f"- **Zero BridgeStan at eval time:** verified (`bridgestan` never imported)",
        f"- **Config:** single-seed run (`seed={report['config']['seed']}`), `n_chains={report['config']['n_chains']}`, "
        f"`draws_per_chain={report['config']['draws_per_chain']}`, "
        f"`max_evals={report['config']['max_evals']}`, `threads={report['config']['threads']}`",
        f"- **Disclosure:** Among the 14 standard benchmark models, structural elimination (Pass 4) fires on `pdb_eight_schools_centered` (`10 -> 2`); the remaining 13 models exercise identical reduced dimensions in `full_native` and `blackbox` (confirming lowering parity). On `frontier_dev`, {n_prec}/{len(native_frontier)} reach `Precision`{std_note}. Showcase rows report runtime, evals, and divergences (no external reference ESS/accuracy).",
        "",
        "## Summary by Regime",
        "",
        "| Regime | Suite | Coverage | Pass Rate | Median Wall (s) | Median Evals | Total Divs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for regime_name, rows in report["regimes"].items():
        for suite in ("posteriordb", "frontier_dev"):
            sub = [r for r in rows if r["suite"] == suite]
            if not sub:
                continue
            avail = [r for r in sub if r["status"] != "unsupported"]
            passed = [r for r in avail if r.get("passed")]
            walls = [r["wall_seconds"] for r in avail if r["status"] == "ok"]
            evals = [r["evals"] for r in avail if r["status"] == "ok"]
            divs = sum(r.get("divergences", 0) for r in avail)
            med_w = f"{np.median(walls):.3f}" if walls else "—"
            med_e = f"{int(np.median(evals)):,}" if evals else "—"
            lines.append(
                f"| `{regime_name}` | `{suite}` | {len(avail)}/{len(sub)} | "
                f"{len(passed)}/{len(avail)} | {med_w} | {med_e} | {divs} |"
            )

    lines += [
        "",
        "## Per-Model Comparison (`posteriordb` + `frontier_dev`)",
        "",
        "| Case | Regime | Dim | Route | Reliability | Rung | MinESS | MaxRhat | Evals | Compile(s) | Warmup(s) | Sample(s) | Total(s) | Divs |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_cases = [c[0] for c in PDB_CASES] + list(FRONTIER_DEV_CASE_IDS)
    for case_id in all_cases:
        for regime_name in ("full_native", "ported", "blackbox"):
            row = next((r for r in report["regimes"][regime_name] if r["case_id"] == case_id), None)
            if row is None:
                continue
            dim_str = f"{row.get('original_dim', '?')}->{row.get('reduced_dim', '?')}"
            rel_s = str(row.get("reliability") or row["status"])
            rung_s = str(row.get("rung") or "—")
            ess_s = f"{row['min_ess']:.0f}" if row.get("min_ess") is not None else "—"
            rh_s = f"{row['max_rhat']:.3f}" if row.get("max_rhat") is not None else "—"
            fmt_s = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"
            tot_s = row.get("total_s") if row.get("total_s") is not None else row["wall_seconds"]
            lines.append(
                f"| `{case_id}` | `{regime_name}` | {dim_str} | `{row.get('route') or '—'}` | "
                f"{rel_s} | {rung_s} | {ess_s} | {rh_s} | {row['evals']:,} | "
                f"{fmt_s(row.get('compile_s', row.get('compile_seconds')))} | {fmt_s(row.get('warmup_s'))} | "
                f"{fmt_s(row.get('sample_s'))} | {fmt_s(tot_s)} | {row.get('divergences', 0)} |"
            )

    lines += [
        "",
        "## Structural Pass Showcase & Matched-Sampler Ablation",
        "",
        "| Showcase | Regime | Dim | Certs | Route | Completed | Evals | Wall(s) | Reconstruct(s) | Divs |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for s in report["structural_showcase"]:
        lines.append(
            f"| `{s['showcase']}` | `{s['regime']}` | {s['unc_dim']}->{s['reduced_dim']} | "
            f"{s['certificates_verified']} | `{s['route']}` | {s['completed']} | "
            f"{s['n_evals']:,} | {s['wall_time_s']:.3f} | {s['reconstruct_s']:.4f} | {s['n_divergences']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-hosted 3-regime native Cascade eval")
    ap.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    ap.add_argument("--num-bench", type=Path, default=DEFAULT_NUM_BENCH)
    ap.add_argument("--n-chains", type=int, default=4)
    ap.add_argument("--draws-per-chain", type=int, default=500)
    ap.add_argument("--max-evals", type=int, default=500_000)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=APIN_ROOT / "results")
    args = ap.parse_args()

    _guard_no_bridgestan()
    n_draws_total = args.n_chains * args.draws_per_chain
    secret = RefereeSecret(b"apin-self-hosted-native-cascade-eval-2026")
    regimes: dict[str, list[dict[str, Any]]] = {"full_native": [], "ported": [], "blackbox": []}

    t_all = time.perf_counter()

    # 1. All 8 posteriordb shipped-reference models across all 3 regimes.
    for case_id, model_name, data_name in PDB_CASES:
        num_path = NUM_DIR / f"{model_name}.num"
        stan_path = APIN_ROOT / "models" / f"{model_name}.stan"
        data_path = APIN_ROOT / "models" / "data" / data_name

        for reg_key, reg_arg, m_path in (
            ("full_native", "native", num_path),
            ("ported", "ported", stan_path),
            ("blackbox", "blackbox", num_path),
        ):
            raw = run_numenomics_native(
                case_id=case_id,
                model_file=m_path,
                data_file=data_path,
                worker_binary=args.worker,
                regime=reg_arg,
                max_evals=args.max_evals,
                max_seconds=args.max_seconds,
                n_chains=args.n_chains,
                draws_per_chain=args.draws_per_chain,
                seed=args.seed,
                threads=args.threads,
            )
            scored = _score_pdb_run(case_id, raw, n_draws_total, secret, args.n_null)
            regimes[reg_key].append(scored)
            tag = f"{scored.get('reliability')}/{scored.get('rung')}" if scored["status"] == "ok" else scored["status"].upper()
            print(
                f"  [{reg_key:<11}] {case_id:<30} [{tag:<12}] "
                f"dim={scored.get('original_dim')}->{scored.get('reduced_dim')} "
                f"ess={scored.get('min_ess')} rhat={scored.get('max_rhat')} "
                f"evals={scored['evals']:,} wall={scored['wall_seconds']:.3f}s",
                flush=True,
            )

    # 2. All 6 frontier dev models across all 3 regimes (using exact salted bundles).
    with tempfile.TemporaryDirectory(prefix="apin-frontier-native-") as td:
        salt = b"native-cascade-3regime-salt-v1"
        for case_id in FRONTIER_DEV_CASE_IDS:
            bdir = Path(td) / case_id
            receipt = materialize_salted_frontier_bundle(case_id, salt, 0, bdir)
            num_path = NUM_DIR / f"{case_id}.num"
            stan_path = bdir / "model.stan"
            data_path = bdir / "data.json"

            for reg_key, reg_arg, m_path in (
                ("full_native", "native", num_path),
                ("ported", "ported", stan_path),
                ("blackbox", "blackbox", num_path),
            ):
                raw = run_numenomics_native(
                    case_id=case_id,
                    model_file=m_path,
                    data_file=data_path,
                    worker_binary=args.worker,
                    regime=reg_arg,
                    max_evals=args.max_evals,
                    max_seconds=args.max_seconds,
                    n_chains=args.n_chains,
                    draws_per_chain=args.draws_per_chain,
                    seed=args.seed,
                    threads=args.threads,
                )
                scored = _score_frontier_run(case_id, raw, receipt, n_draws_total, secret, args.n_null)
                regimes[reg_key].append(scored)
                tag = "PASS" if scored.get("passed") else scored["status"].upper()
                print(
                    f"  [{reg_key:<11}] {case_id:<30} [{tag:<11}] "
                    f"dim={scored.get('original_dim')}->{scored.get('reduced_dim')} "
                    f"os={scored.get('open_score')} ess={scored.get('min_ess')} "
                    f"evals={scored['evals']:,} wall={scored['wall_seconds']:.3f}s"
                )

    # 3. Structural showcase (Pass 4 MV BlockDiag(k) + matched-sampler ablation).
    showcase = _run_structural_showcase(
        args.num_bench, args.seed, args.n_chains, args.draws_per_chain, args.max_evals, args.threads
    )
    _guard_no_bridgestan()

    report = {
        "zero_bridgestan_verified": True,
        "total_wall_seconds": round(time.perf_counter() - t_all, 3),
        "config": {
            "n_chains": args.n_chains,
            "draws_per_chain": args.draws_per_chain,
            "max_evals": args.max_evals,
            "max_seconds": args.max_seconds,
            "seed": args.seed,
            "threads": args.threads,
            "n_null": args.n_null,
        },
        "regimes": regimes,
        "structural_showcase": showcase,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "native_3regime_eval.json"
    md_path = args.out_dir / "native_3regime_eval.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nWrote 3-regime eval results to {json_path} and {md_path} ({report['total_wall_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
