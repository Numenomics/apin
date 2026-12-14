#!/usr/bin/env python3
"""Colab-ready standalone benchmark runner for apin peer baselines & paper-method contenders.

Designed to work as a true single-file script on a fresh Google Colab VM:
  - Parses all CLI flags using stdlib ONLY before importing `apin_eval`, so
    `python3 run_colab_baselines.py --help` works outside any repo checkout.
  - Supports automatic Colab bootstrap (`--bootstrap-repo`, `--bootstrap-branch`,
    `--bootstrap-dir`, `--papers-tar`, `--papers-repo`) into `/content/apin_work`.
  - Runs ACTUAL v2 suite targets & budgets from `apin_eval.manifests` when
    `--suite core_v2` or `--suite frontier_v2` is requested, and NEVER attaches
    a `v2` manifest digest to partial or legacy v1 scores.

Usage:
    python3 run_colab_baselines.py --help
    python3 run_colab_baselines.py --list
    python3 run_colab_baselines.py --mode baselines --baselines stanli,nutpie --profile cpu-1 --suite core_v2 --out-json out.json
    python3 run_colab_baselines.py --mode papers --papers 01,04,08,14 --profile cpu-1 --out-json papers_cpu.json
    python3 run_colab_baselines.py --mode papers --papers 02,11,12 --gpu T4 --out-json papers_t4.json
    python3 run_colab_baselines.py --bootstrap-repo https://github.com/Numenomics/apin.git --bootstrap-branch main --list
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BOOTSTRAP_REPO = "https://github.com/Numenomics/apin.git"
DEFAULT_BOOTSTRAP_DIR = Path("/content/apin_work")


def _detect_local_apin_root() -> Path | None:
    """Return the local `apin` repository root if running inside a checkout, else None."""
    script_path = Path(__file__).resolve()
    for parent in (script_path.parent, *script_path.parents):
        if (parent / "apin_eval" / "__init__.py").is_file():
            return parent
    cwd = Path.cwd().resolve()
    if (cwd / "apin_eval" / "__init__.py").is_file():
        return cwd
    return None


def _ensure_apin_importable(
    *,
    bootstrap_repo: str | None = None,
    bootstrap_branch: str | None = None,
    bootstrap_dir: Path = DEFAULT_BOOTSTRAP_DIR,
    papers_tar: Path | None = None,
    papers_repo: str | None = None,
    papers_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Ensure `apin_eval` is importable and return `(apin_root, papers_root)`.

    If `apin_eval` is not already importable from a local checkout or installed environment,
    bootstraps by cloning `bootstrap_repo` into `bootstrap_dir/apin` and installing deps.
    """
    local_root = _detect_local_apin_root()
    if local_root is not None and str(local_root) not in sys.path:
        sys.path.insert(0, str(local_root))

    apin_root: Path | None = local_root
    if importlib.util.find_spec("apin_eval") is None:
        repo_url = bootstrap_repo or DEFAULT_BOOTSTRAP_REPO
        work_dir = Path(bootstrap_dir).expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        clone_dir = work_dir / "apin"
        if not (clone_dir / "apin_eval" / "__init__.py").is_file():
            cmd = ["git", "clone", "--depth", "1"]
            if bootstrap_branch:
                cmd.extend(["--branch", bootstrap_branch])
            cmd.extend([repo_url, str(clone_dir)])
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"failed to clone apin repo {repo_url!r}: {res.stderr.strip()}")
            # Install Python dependencies into current environment
            pip_res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-e", str(clone_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if pip_res.returncode != 0:
                raise RuntimeError(f"failed to install apin dependencies: {pip_res.stderr.strip()}")
        if str(clone_dir) not in sys.path:
            sys.path.insert(0, str(clone_dir))
        apin_root = clone_dir
    elif apin_root is None:
        spec = importlib.util.find_spec("apin_eval")
        assert spec is not None and spec.origin is not None
        apin_root = Path(spec.origin).resolve().parents[1]

    # Resolve or bootstrap papers directory
    resolved_papers: Path
    if papers_dir is not None:
        resolved_papers = Path(papers_dir).expanduser().resolve()
    elif papers_tar is not None:
        tar_path = Path(papers_tar).expanduser().resolve()
        if not tar_path.is_file():
            raise FileNotFoundError(f"--papers-tar not found: {tar_path}")
        dest = Path(bootstrap_dir).expanduser().resolve() / "papers"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(path=dest, filter="data")
        resolved_papers = dest / "papers" if (dest / "papers").is_dir() else dest
    elif papers_repo is not None:
        dest = Path(bootstrap_dir).expanduser().resolve() / "papers"
        if not dest.is_dir():
            res = subprocess.run(
                ["git", "clone", "--depth", "1", papers_repo, str(dest)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"failed to clone papers repo {papers_repo!r}: {res.stderr.strip()}")
        resolved_papers = dest
    else:
        resolved_papers = apin_root.parent / "papers"

    return apin_root, resolved_papers


@dataclass(frozen=True)
class PaperContenderSpec:
    """Registry entry for a runnable paper method under its true access & compute contract."""

    paper_num: str
    slug: str
    method_id: str
    arena: str
    suite: str
    access_contract: str
    requires_gpu: bool
    hardware_profile: str
    script_candidates: tuple[str, ...]
    summary: str


PAPER_CONTENDERS: tuple[PaperContenderSpec, ...] = (
    PaperContenderSpec(
        paper_num="01",
        slug="01-jet-sheaf-atlas",
        method_id="jet_sheaf_atlas",
        arena="posterior",
        suite="frontier_v2",
        access_contract="whitebox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py", "src/run.py"),
        summary="4th-order jax.jet radial Taylor-mode collapse + Cech-nerve sheaf-glued local atlas.",
    ),
    PaperContenderSpec(
        paper_num="02",
        slug="02-spatial-jit-km",
        method_id="spatial_jit_km_hmc",
        arena="posterior",
        suite="gpu",
        access_contract="whitebox",
        requires_gpu=True,
        hardware_profile="gpu-T4",
        script_candidates=("bench_gpu.py", "run_experiments.py", "experiments/run_all.py"),
        summary="Reversible Spatial-JIT Krylov-Magnus + bf16-force / fp64-state HMC.",
    ),
    PaperContenderSpec(
        paper_num="03",
        slug="03-bayes-afl",
        method_id="bayessort_gen3",
        arena="audit",
        suite="diagnostics",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Coverage-guided adversarial fuzzing (Bayes-AFL) + BayesSort Gen-3.",
    ),
    PaperContenderSpec(
        paper_num="04",
        slug="04-levy-curl-transport",
        method_id="levy_curl_transport",
        arena="posterior",
        suite="frontier_v2",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Subordinated (alpha/2)-stable Levy bridges + skew-symmetric curl gauges + WFR birth-death.",
    ),
    PaperContenderSpec(
        paper_num="05",
        slug="05-crown-os-star",
        method_id="crown_os_star",
        arena="evidence",
        suite="core",
        access_contract="whitebox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="CROWN backward linear bound propagation over jaxpr producing certified evidence enclosures.",
    ),
    PaperContenderSpec(
        paper_num="06",
        slug="06-fep-model-graph",
        method_id="fep_model_graph",
        arena="evidence",
        suite="core",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="FEP cycle-closure perturbation graphs + 3-tier edge router (IS/BAR/SMC) + Graph Laplacian GLS.",
    ),
    PaperContenderSpec(
        paper_num="07",
        slug="07-compiler-reparam-hmc",
        method_id="compiler_reparam_hmc",
        arena="posterior",
        suite="frontier_v2",
        access_contract="whitebox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="White-box jaxpr compiler-pass reparameterization + triangular flattening bijection.",
    ),
    PaperContenderSpec(
        paper_num="08",
        slug="08-polished-blackbox-inla",
        method_id="polished_blackbox_inla",
        arena="posterior",
        suite="core_v2",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Automatic latent-block Schur marginalization + defensive Student-t quadrature + PSIS polish.",
    ),
    PaperContenderSpec(
        paper_num="09",
        slug="09-stein-sos-moments",
        method_id="stein_sos_moments",
        arena="optimum",
        suite="optimum_v2",
        access_contract="whitebox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Stein-constrained Lasserre Moment-SOS SDP hierarchy + a posteriori SOS dual certificates.",
    ),
    PaperContenderSpec(
        paper_num="10",
        slug="10-coalescence-unbiased-hmc",
        method_id="coalescence_unbiased_hmc",
        arena="posterior",
        suite="frontier_v2",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-N",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Pilot-conditioned frozen whitening + two-scale reflection-maximal MALA + Glynn-Rhee.",
    ),
    PaperContenderSpec(
        paper_num="11",
        slug="11-speculative-parallel-hmc",
        method_id="speculative_parallel_hmc",
        arena="posterior",
        suite="gpu",
        access_contract="whitebox",
        requires_gpu=True,
        hardware_profile="gpu-T4",
        script_candidates=("bench_colab_gpu.py", "run_experiments.py"),
        summary="Speculative parallel-in-time exact HMC + lossless draw archiving on T4 GPU.",
    ),
    PaperContenderSpec(
        paper_num="12",
        slug="12-aegis-amortized-exact",
        method_id="aegis_amortized_exact",
        arena="amortized",
        suite="core",
        access_contract="whitebox",
        requires_gpu=True,
        hardware_profile="gpu-T4",
        script_candidates=("bench_gpu_exp1.py", "run_experiments.py"),
        summary="Prior-disentangled, self-healing amortized Bayesian inference + Program-Conditioned PFN.",
    ),
    PaperContenderSpec(
        paper_num="13",
        slug="13-single-pass-genbayes",
        method_id="single_pass_genbayes",
        arena="posterior",
        suite="core_v2",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Single-pass calibrated generalized Bayes via MBAR path-sandwich bridges.",
    ),
    PaperContenderSpec(
        paper_num="14",
        slug="14-psis-hurwitz-concentration",
        method_id="psis_hurwitz_auditor",
        arena="audit",
        suite="diagnostics",
        access_contract="blackbox",
        requires_gpu=False,
        hardware_profile="cpu-1",
        script_candidates=("run_experiments.py", "bench.py"),
        summary="Hurwitz-zeta phase transitions & second-order debiased PSIS (k_hat_2nd, k_hat_safe).",
    ),
)

PAPER_BY_NUM: dict[str, PaperContenderSpec] = {p.paper_num: p for p in PAPER_CONTENDERS}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_gpu_name() -> str | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except OSError:
        pass
    return None


def _discover_paper_script(spec: PaperContenderSpec, papers_root: Path) -> Path | None:
    pdir = papers_root / spec.slug
    if not pdir.is_dir():
        return None
    for rel in spec.script_candidates:
        cand = pdir / rel
        if cand.is_file():
            return cand
    for pattern in ("bench*.py", "run*.py"):
        matches = sorted(pdir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _build_suite_panel_and_budgets(suite: str) -> tuple[list[Any], tuple[Any, ...], Any | None]:
    """Build the EXACT panel cases and budgets matching `suite` (never mixing v1 & v2)."""
    from apin_eval.contracts import DEFAULT_BUDGETS
    from apin_eval.manifests import (
        V2_MANIFESTS,
        build_core_v2_panel,
        build_frontier_v2_panel,
        get_v2_manifest,
    )
    from apin_eval.panels import build_core_panel, build_frontier_panel

    if suite == "core_v2":
        manifest = get_v2_manifest("core_v2")
        panel = build_core_v2_panel(include_stan=True)
        return panel, manifest.budgets, manifest
    if suite == "frontier_v2":
        manifest = get_v2_manifest("frontier_v2")
        panel = build_frontier_v2_panel(include_stiff_ode=True)
        return panel, manifest.budgets, manifest
    if suite in V2_MANIFESTS:
        raise ValueError(f"posterior baseline runner does not execute non-posterior v2 suite {suite!r}")
    if "core" in suite:
        return build_core_panel(include_stan=False, include_exact=True), DEFAULT_BUDGETS, None
    return build_frontier_panel(include_stan=False, include_exact=True), DEFAULT_BUDGETS, None


def run_peer_baselines(
    *,
    baselines: list[str],
    profile: str,
    suite: str,
    timing_policy: str,
    replicates: int,
    cores: int,
    apin_root: Path,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Run selected peer baselines and return Flywheel-compatible submission payloads.

    Uses the actual v2 targets & budgets from `manifests.py` for `core_v2` / `frontier_v2`,
    and ONLY attaches `manifest_digest` when every case in the manifest was actually scored
    under the manifest's budgets (never attaching a v2 digest to partial or v1 scores).
    """
    from apin_eval.baselines.cmdstan import is_cmdstan_available, run_cmdstan_baseline
    from apin_eval.baselines.nutpie_adapter import is_nutpie_available, run_nutpie_blackbox
    from apin_eval.baselines.stanli import is_stanli_available, run_stanli_baseline
    from apin_eval.baselines.walnutpie_adapter import is_walnutpie_available, run_walnutpie_baseline
    from apin_eval.contracts import DEFAULT_RUNGS
    from apin_eval.manifests import V2_MANIFESTS, get_v2_manifest
    from apin_eval.scorer import score_benchmark

    manifest = get_v2_manifest(suite) if suite in V2_MANIFESTS else None
    manifest_case_ids = tuple(c.case_id for c in manifest.cases) if manifest is not None else ()
    payloads: list[dict[str, Any]] = []

    availability = {
        "cmdstan": is_cmdstan_available(),
        "stanli": is_stanli_available(),
        "nutpie": is_nutpie_available(),
        "walnutpie": is_walnutpie_available(),
    }

    # Build actual panel & budgets only when executing (dry_run stays fast & lightweight)
    panel: list[Any] = []
    budgets: tuple[Any, ...] = ()
    if not dry_run and any(availability.get(b, False) for b in baselines):
        panel, budgets, manifest = _build_suite_panel_and_budgets(suite)
        manifest_case_ids = tuple(c.case_id for c in manifest.cases) if manifest is not None else ()

    for bname in baselines:
        avail = availability.get(bname, False)
        access = "blackbox" if bname in ("nutpie", "walnutpie") else "whitebox"
        if dry_run or not avail:
            payloads.append(
                {
                    "id": f"colab:{bname}:{profile}:{suite}:{timing_policy}",
                    "arena": "posterior",
                    "hardware_profile": profile,
                    "suite": suite,
                    "method": f"{bname}_{timing_policy}",
                    "method_family": bname,
                    "role": "baseline",
                    "access_contract": access,
                    "timing_mode": timing_policy,
                    "state": "planned" if dry_run else "skipped_unavailable",
                    "primary_score": None,
                    "manifest_digest": manifest.manifest_digest if (dry_run and manifest is not None) else None,
                    "manifest_case_ids": list(manifest_case_ids),
                    "protocol": {
                        "adapter": bname,
                        "available": avail,
                        "cpu_cores_pinned": cores,
                        "replicates": replicates,
                    },
                    "created_at": _utc_now(),
                }
            )
            continue

        subs = []
        protocols = []
        executed_case_ids: list[str] = []

        for pcase in panel:
            if bname in ("nutpie", "walnutpie"):
                if getattr(pcase, "is_stan", False) or not hasattr(pcase.target, "log_density_gradient"):
                    continue
                executed_case_ids.append(pcase.case_id)
                for rep in range(replicates):
                    if bname == "nutpie":
                        sub, met = run_nutpie_blackbox(
                            case_id=pcase.case_id,
                            dim=pcase.target.dim,
                            logp_grad=pcase.target.log_density_gradient,
                            run_id=rep,
                            method_id=f"nutpie_nuts_{timing_policy}",
                            seed=100 + rep,
                            timing_policy=timing_policy,  # type: ignore[arg-type]
                            cpu_cores_pinned=cores,
                        )
                    else:
                        sub, met = run_walnutpie_baseline(
                            case_id=pcase.case_id,
                            dim=pcase.target.dim,
                            access_contract="blackbox",
                            logp_grad=pcase.target.log_density_gradient,
                            run_id=rep,
                            method_id=f"walnutpie_{timing_policy}",
                            seed=100 + rep,
                            timing_policy=timing_policy,  # type: ignore[arg-type]
                            cpu_cores_pinned=cores,
                        )
                    subs.append(sub)
                    protocols.append(met.protocol.to_dict())
            else:
                # cmdstan / stanli run on Stan cases in the actual suite panel
                if not getattr(pcase, "is_stan", False):
                    continue
                stan_file = apin_root / "models" / f"{pcase.case_id}.stan"
                data_file = apin_root / "models" / "data" / f"{pcase.case_id}.json"
                if not stan_file.is_file():
                    continue
                executed_case_ids.append(pcase.case_id)
                for rep in range(replicates):
                    if bname == "cmdstan":
                        sub, met = run_cmdstan_baseline(
                            case_id=pcase.case_id,
                            stan_file=stan_file,
                            data_file=data_file if data_file.is_file() else None,
                            run_id=rep,
                            timing_policy=timing_policy,  # type: ignore[arg-type]
                            cpu_cores_pinned=cores,
                            seed=100 + rep,
                        )
                        subs.append(sub)
                        protocols.append(met.protocol.to_dict())
                    elif bname == "stanli":
                        sub, met = run_stanli_baseline(
                            case_id=pcase.case_id,
                            stan_file=stan_file,
                            data_file=data_file if data_file.is_file() else None,
                            run_id=rep,
                            timing_policy=timing_policy,  # type: ignore[arg-type]
                            cpu_cores_pinned=cores,
                            cold_subprocess=(timing_policy == "cold"),
                            seed=100 + rep,
                        )
                        subs.append(sub)
                        if met.protocol is not None:
                            protocols.append(met.protocol.to_dict())

        executed_cases = [p for p in panel if p.case_id in set(executed_case_ids)]
        full_manifest_match = bool(
            manifest is not None
            and set(executed_case_ids) == set(manifest_case_ids)
            and tuple(budgets) == tuple(manifest.budgets)
        )

        score_val = None
        if subs and executed_cases:
            rep_obj = score_benchmark(
                [p.case_spec for p in executed_cases],
                subs,
                budgets=budgets,
                rungs=DEFAULT_RUNGS,
                expected_replicates=replicates,
            )
            m_id = subs[0].method_id
            score_val = rep_obj.weighted_avg_by_rung.get((m_id, "Standard"))

        payloads.append(
            {
                "id": f"colab:{bname}:{profile}:{suite}:{timing_policy}",
                "arena": "posterior",
                "hardware_profile": profile,
                "suite": suite,
                "method": subs[0].method_id if subs else f"{bname}_{timing_policy}",
                "method_family": bname,
                "role": "baseline",
                "access_contract": access,
                "timing_mode": timing_policy,
                "state": "verified" if (score_val is not None and full_manifest_match) else ("partial" if score_val is not None else "recorded"),
                "primary_score": round(float(score_val), 6) if score_val is not None else None,
                "manifest_digest": manifest.manifest_digest if full_manifest_match else None,
                "panel_coverage": "full" if full_manifest_match else "partial",
                "executed_case_ids": executed_case_ids,
                "manifest_case_ids": list(manifest_case_ids),
                "protocol": protocols[0] if protocols else {"adapter": bname, "cpu_cores_pinned": cores},
                "created_at": _utc_now(),
            }
        )

    return payloads


def run_paper_contenders(
    *,
    paper_nums: list[str],
    gpu_flag: str | None,
    papers_root: Path,
    timeout_seconds: float = 600.0,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Run paper method contenders under their true access contracts and GPU/CPU gates."""
    detected_gpu = _detect_gpu_name()
    payloads: list[dict[str, Any]] = []

    for num in paper_nums:
        key = num.zfill(2)
        if key not in PAPER_BY_NUM:
            raise KeyError(f"unknown paper number {num!r}; expected 01..14")
        spec = PAPER_BY_NUM[key]
        script = _discover_paper_script(spec, papers_root)

        if spec.requires_gpu and not gpu_flag:
            payloads.append(
                {
                    "id": f"paper:{spec.paper_num}:{spec.method_id}",
                    "arena": spec.arena,
                    "hardware_profile": spec.hardware_profile,
                    "suite": spec.suite,
                    "method": spec.method_id,
                    "role": "contender",
                    "access_contract": spec.access_contract,
                    "state": "skipped_requires_gpu_flag",
                    "note": f"Paper {spec.paper_num} requires `--gpu T4`.",
                    "script": str(script) if script else None,
                    "created_at": _utc_now(),
                }
            )
            continue

        if dry_run or script is None:
            payloads.append(
                {
                    "id": f"paper:{spec.paper_num}:{spec.method_id}",
                    "arena": spec.arena,
                    "hardware_profile": f"gpu-{gpu_flag}" if (spec.requires_gpu and gpu_flag) else spec.hardware_profile,
                    "suite": spec.suite,
                    "method": spec.method_id,
                    "role": "contender",
                    "access_contract": spec.access_contract,
                    "state": "planned" if dry_run else "skipped_no_script",
                    "script": str(script) if script else None,
                    "gpu_detected": detected_gpu,
                    "method_summary": spec.summary,
                    "created_at": _utc_now(),
                }
            )
            continue

        t0 = time.monotonic()
        env = os.environ.copy()
        if not spec.requires_gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["JAX_PLATFORMS"] = "cpu"
        try:
            res = subprocess.run(
                [sys.executable, str(script)],
                cwd=script.parent,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            wall_s = time.monotonic() - t0
            ok = res.returncode == 0
            payloads.append(
                {
                    "id": f"paper:{spec.paper_num}:{spec.method_id}",
                    "arena": spec.arena,
                    "hardware_profile": f"gpu-{gpu_flag}" if (spec.requires_gpu and gpu_flag) else spec.hardware_profile,
                    "suite": spec.suite,
                    "method": spec.method_id,
                    "role": "contender",
                    "access_contract": spec.access_contract,
                    "state": "verified" if ok else "failed",
                    "wall_seconds": round(wall_s, 4),
                    "returncode": res.returncode,
                    "script": str(script),
                    "gpu_detected": detected_gpu if spec.requires_gpu else None,
                    "method_summary": spec.summary,
                    "stderr_tail": res.stderr[-400:] if not ok else "",
                    "created_at": _utc_now(),
                }
            )
        except subprocess.TimeoutExpired:
            payloads.append(
                {
                    "id": f"paper:{spec.paper_num}:{spec.method_id}",
                    "arena": spec.arena,
                    "hardware_profile": f"gpu-{gpu_flag}" if (spec.requires_gpu and gpu_flag) else spec.hardware_profile,
                    "suite": spec.suite,
                    "method": spec.method_id,
                    "role": "contender",
                    "access_contract": spec.access_contract,
                    "state": "timeout",
                    "wall_seconds": float(timeout_seconds),
                    "script": str(script),
                    "method_summary": spec.summary,
                    "created_at": _utc_now(),
                }
            )

    return payloads


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab-ready standalone apin peer baseline & paper contender runner.")
    ap.add_argument("--list", action="store_true", help="list available peer baselines, v2 manifests, and paper contenders")
    ap.add_argument("--mode", choices=("baselines", "papers", "both"), default="baselines")
    ap.add_argument("--baselines", default="cmdstan,stanli,nutpie,walnutpie", help="comma-separated peer baselines")
    ap.add_argument("--papers", default="01,04,08,14", help="comma-separated paper numbers (01..14)")
    ap.add_argument("--profile", choices=("cpu-1", "cpu-N", "gpu-T4"), default="cpu-1")
    ap.add_argument("--suite", default="core_v2", help="suite id (default: core_v2)")
    ap.add_argument("--timing", choices=("cold", "warm"), default="cold")
    ap.add_argument("--cores", type=int, default=1, help="pinned CPU core count (default: 1 for cpu-1)")
    ap.add_argument("--replicates", type=int, default=3, help="independent replicates per case")
    ap.add_argument("--gpu", default=None, help="explicit GPU target, e.g. T4 (required for Papers 02/11/12)")
    ap.add_argument("--dry-run", action="store_true", help="emit planned Flywheel payloads without executing heavy runs")
    ap.add_argument("--out-json", type=Path, default=None, help="write Flywheel JSON snapshot bundle to path")
    # Standalone Colab bootstrap options
    ap.add_argument(
        "--bootstrap-repo",
        default=None,
        help=f"git URL to clone when apin_eval is not importable (default: {DEFAULT_BOOTSTRAP_REPO})",
    )
    ap.add_argument("--bootstrap-branch", default=None, help="git branch/ref to clone during Colab bootstrap")
    ap.add_argument(
        "--bootstrap-dir",
        type=Path,
        default=DEFAULT_BOOTSTRAP_DIR,
        help=f"working directory for Colab bootstrap (default: {DEFAULT_BOOTSTRAP_DIR})",
    )
    ap.add_argument("--papers-tar", type=Path, default=None, help="optional tar archive of papers/ to extract")
    ap.add_argument("--papers-repo", default=None, help="optional git URL for papers/ repository")
    ap.add_argument("--papers-dir", type=Path, default=None, help="explicit path to local papers/ directory")
    return ap


def main(argv: list[str] | None = None) -> int:
    # Parse CLI arguments BEFORE importing apin_eval so --help works standalone anywhere.
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    apin_root, papers_root = _ensure_apin_importable(
        bootstrap_repo=args.bootstrap_repo,
        bootstrap_branch=args.bootstrap_branch,
        bootstrap_dir=args.bootstrap_dir,
        papers_tar=args.papers_tar,
        papers_repo=args.papers_repo,
        papers_dir=args.papers_dir,
    )

    if args.list:
        from apin_eval.baselines.cmdstan import is_cmdstan_available
        from apin_eval.baselines.nutpie_adapter import is_nutpie_available
        from apin_eval.baselines.stanli import is_stanli_available
        from apin_eval.baselines.walnutpie_adapter import is_walnutpie_available
        from apin_eval.manifests import V2_MANIFESTS

        summary = {
            "v2_manifests": {k: v.manifest_digest for k, v in V2_MANIFESTS.items()},
            "peer_baselines": {
                "cmdstan": is_cmdstan_available(),
                "stanli": is_stanli_available(),
                "nutpie": is_nutpie_available(),
                "walnutpie": is_walnutpie_available(),
            },
            "paper_contenders": [
                {
                    "paper": p.paper_num,
                    "method_id": p.method_id,
                    "arena": p.arena,
                    "suite": p.suite,
                    "access_contract": p.access_contract,
                    "requires_gpu": p.requires_gpu,
                    "script_found": _discover_paper_script(p, papers_root) is not None,
                }
                for p in PAPER_CONTENDERS
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    cores = args.cores if args.profile != "cpu-1" else 1
    results: list[dict[str, Any]] = []

    if args.mode in ("baselines", "both"):
        b_list = [b.strip() for b in args.baselines.split(",") if b.strip()]
        results.extend(
            run_peer_baselines(
                baselines=b_list,
                profile=args.profile,
                suite=args.suite,
                timing_policy=args.timing,
                replicates=args.replicates,
                cores=cores,
                apin_root=apin_root,
                dry_run=args.dry_run,
            )
        )

    if args.mode in ("papers", "both"):
        p_list = [p.strip() for p in args.papers.split(",") if p.strip()]
        results.extend(
            run_paper_contenders(
                paper_nums=p_list,
                gpu_flag=args.gpu,
                papers_root=papers_root,
                dry_run=args.dry_run,
            )
        )

    bundle = {
        "schema_version": "v3.2-colab-runner",
        "generated_at": _utc_now(),
        "runs": results,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(json.dumps(bundle, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
