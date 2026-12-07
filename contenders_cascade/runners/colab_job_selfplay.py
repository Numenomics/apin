#!/usr/bin/env python3
"""Colab Job 1: Bayes-AFL Self-Play Hardening & Sequestered Panel Evaluation for Rust CascadeFFI.

Runs `self_play_bayes_afl.py` against `libnumenomics_ffi.so::numenomics_run_cascade` across
3 generations on the development AST fuzzing pool (`n_iters=18`, `dims=(3, 5, 8)`), prints
any discovered & shrunk minimal silent failures, and runs the ONE final evaluation on the
sequestered held-out AST panel (`n_final=12`), writing the full JSON ledger to `OUT_JSON`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/work"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/out.json"))

_HERE = Path(__file__).resolve()
_APIN_ROOT = WORK_DIR / "apin" if (WORK_DIR / "apin").is_dir() else _HERE.parents[2]
_PAPERS_ROOT = WORK_DIR / "papers" if (WORK_DIR / "papers").is_dir() else _APIN_ROOT.parent / "papers"
os.environ.setdefault("PAPERS_ROOT", str(_PAPERS_ROOT))

for p in (str(_APIN_ROOT), str(_APIN_ROOT / "contenders_cascade")):
    if p not in sys.path:
        sys.path.insert(0, p)

from contenders_cascade.runners.cascade_ffi import (  # noqa: E402
    NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PLAN_VALIDATION,
    CascadeFFI,
    CascadeFFIError,
)
from contenders_cascade.self_play_bayes_afl import (  # noqa: E402
    BudgetedOracle,
    IndependentOracle,
    OracleBudgetExceeded,
    SelfPlayConfig,
    SelfPlayHarness,
    SolverFn,
    SolverOutput,
)

DIMS: tuple[int, ...] = tuple(
    int(x) for x in os.environ.get("SELFPLAY_DIMS", "3,5,8").split(",") if x.strip()
)
N_ITERS: int = int(os.environ.get("SELFPLAY_N_ITERS", "18"))
N_FINAL: int = int(os.environ.get("SELFPLAY_N_FINAL", "12"))
N_GENERATIONS: int = int(os.environ.get("SELFPLAY_N_GENS", "3"))


def _resolve_lib_path() -> Path:
    env_path = os.environ.get("NUMENOMICS_FFI_LIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    candidates = [
        WORK_DIR / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        WORK_DIR / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
        WORK_DIR / "libnumenomics_ffi.so",
        _APIN_ROOT.parent / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        _APIN_ROOT.parent / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "libnumenomics_ffi.so not found; set NUMENOMICS_FFI_LIB or place it under WORK_DIR/numenomics/target/release/"
    )


class _BudgetedOracleAdapter:
    """Adapt Paper 03 `BudgetedOracle` to `CascadeFFI` 1D `(val, grad)` contract."""

    def __init__(self, oracle: BudgetedOracle) -> None:
        self._oracle = oracle
        self.dim = int(oracle.dim)
        self.budget_exceeded = False

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(theta, dtype=np.float64).reshape(1, self.dim)
        try:
            lp, grad = self._oracle.eval_batch(arr)
        except OracleBudgetExceeded:
            self.budget_exceeded = True
            raise
        return float(lp[0]), np.asarray(grad[0], dtype=np.float64)

    def log_density(self, theta: np.ndarray) -> float:
        val, _ = self.log_density_gradient(theta)
        return val


_NATIVE_ROUTE_MAP: dict[str, str] = {
    "tier0defensiveis": "tier0_defensive_is",
    "tier0_defensive_is": "tier0_defensive_is",
    "tier1radialjetpou": "tier1_radial_jet_pou",
    "tier1_radial_jet_pou": "tier1_radial_jet_pou",
    "temperedsmc": "tempered_smc",
    "tempered_smc": "tempered_smc",
    "flattenednuts": "flattened_nuts",
    "flattened_nuts": "flattened_nuts",
}

_REFUSAL_STATUS_CODES = frozenset({NUMENOMICS_ERR_PLAN_VALIDATION, NUMENOMICS_ERR_ORACLE_EVAL})


def normalize_native_route(raw_route: Any) -> str:
    """Map native Rust `CascadeRoute` variant names to harness route taxonomy."""
    s = str(raw_route or "").strip()
    if not s:
        return "cascade"
    return _NATIVE_ROUTE_MAP.get(s.lower(), s.lower())


def _extract_k_hat(diag: dict[str, Any]) -> float | None:
    """Extract numeric Pareto k-hat from native `ImportanceDiagnostics`."""
    tail = diag.get("tail_index")
    if isinstance(tail, dict):
        for key in ("Estimated", "estimated", "value", "k_hat"):
            if key in tail and tail[key] is not None:
                val = float(tail[key])
                return val if math.isfinite(val) else None
    elif isinstance(tail, (int, float)):
        val = float(tail)
        return val if math.isfinite(val) else None
    for key in ("k_hat_safe", "k_hat_gmr", "k_hat"):
        raw = diag.get(key)
        if raw is not None:
            val = float(raw)
            if math.isfinite(val):
                return val
    return None


def compute_diag_clean(summary: dict[str, Any], diagnostics: dict[str, Any] | None, route: str) -> bool | None:
    """Compute `diag_clean` honestly from native production diagnostics (`None` if unavailable)."""
    diag = diagnostics if isinstance(diagnostics, dict) else summary.get("diagnostics")
    if not isinstance(diag, dict) or not diag:
        return None

    # ChainDraws (`FlattenedNuts`) diagnostics
    if "split_rank_rhat" in diag or "n_divergent" in diag:
        rhats = diag.get("split_rank_rhat")
        ess_bulk = diag.get("ess_bulk")
        n_div = diag.get("n_divergent")
        if not isinstance(rhats, list) or not rhats or n_div is None:
            return None
        if any(x is None for x in rhats):
            return None
        rhat_vals = [float(x) for x in rhats]
        if not all(math.isfinite(x) for x in rhat_vals):
            return False
        if max(rhat_vals) > 1.05:
            return False
        if int(n_div) > 0:
            return False
        if isinstance(ess_bulk, list) and ess_bulk:
            if any(x is None for x in ess_bulk):
                return None
            ess_vals = [float(x) for x in ess_bulk]
            if not all(math.isfinite(x) for x in ess_vals) or min(ess_vals) < 100.0:
                return False
        return True

    # WeightedParticles (`Tier0DefensiveIS`, `Tier1RadialJetPoU`, `TemperedSmc`) diagnostics
    if "ess_is" in diag or "quality" in diag or "tail_index" in diag:
        ess_is_raw = diag.get("ess_is")
        quality = diag.get("quality")
        k_hat = _extract_k_hat(diag)
        if ess_is_raw is None or (quality is None and k_hat is None):
            return None
        ess_is = float(ess_is_raw)
        if not math.isfinite(ess_is) or ess_is < 50.0:
            return False
        if quality is not None and str(quality) != "Good":
            return False
        if k_hat is not None and k_hat >= 0.7:
            return False
        gate = summary.get("gate")
        if route == "tier0_defensive_is" and isinstance(gate, dict):
            if gate.get("shell_flagged") is True or gate.get("tier0_passed") is False:
                return False
        return True

    return None


def make_cascade_solver(
    ffi: CascadeFFI,
    *,
    n_chains: int = 4,
    n_warmup: int = 300,
    n_draws: int = 400,
) -> SolverFn:
    """Wrap `CascadeFFI.run_cascade` into `self_play_bayes_afl.SolverFn`."""

    def solver(oracle: BudgetedOracle, rng: np.random.Generator) -> SolverOutput:
        adapter = _BudgetedOracleAdapter(oracle)
        seed = int(rng.integers(0, (1 << 63) - 1))
        try:
            res = ffi.run_cascade(
                adapter,
                n_chains=n_chains,
                n_warmup=n_warmup,
                n_draws=n_draws,
                max_evals=int(oracle.max_evals),
                seed=seed,
            )
        except OracleBudgetExceeded:
            return None, None, None, "timeout", True
        except CascadeFFIError as exc:
            if adapter.budget_exceeded or exc.budget_exceeded:
                return None, None, None, "timeout", True
            if exc.status_code in _REFUSAL_STATUS_CODES:
                return None, None, None, "refuse", False
            raise

        summary = res.summary or {}
        if adapter.budget_exceeded or summary.get("eval_cap_exceeded"):
            return None, None, None, "timeout", True

        route = normalize_native_route(summary.get("route"))
        diag_clean = compute_diag_clean(summary, res.diagnostics, route)
        return res.draws, res.log_weights, diag_clean, route, False

    return solver


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def _print_summary(ledgers_by_dim: dict[int, dict[str, Any]]) -> None:
    print("\n" + "=" * 86)
    print("BAYES-AFL SELF-PLAY HARDENING SUMMARY (Rust CascadeFFI)")
    print("=" * 86)
    hdr = f"{'dim':>4}  {'stage':<14}  {'execs':>5}  {'silent':>6}  {'false_p':>7}  {'esc':>4}  {'refuse':>6}  {'timeout':>7}  {'wall_s':>7}"
    print(hdr)
    print("-" * len(hdr))
    for dim, ledger in ledgers_by_dim.items():
        for g in ledger["generations"]:
            print(
                f"{dim:>4}  {'gen-' + str(g['generation']):<14}  "
                f"{g['executions']:>5}  {g['silent_failures']:>6}  {g['false_passes']:>7}  "
                f"{g['escalations']:>4}  {g['refusals']:>6}  {g['timeouts']:>7}  {g['wall_s']:>7.2f}"
            )
        fp = ledger["final_panel"]
        print(
            f"{dim:>4}  {'final_panel':<14}  "
            f"{fp['panel_size']:>5}  {fp['silent_failures']:>6}  {fp['false_passes']:>7}  "
            f"{fp['escalations']:>4}  {fp['refusals']:>6}  {fp['timeouts']:>7}  {fp['wall_s']:>7.2f}"
        )

    print("\n--- Discovered & Shrunk Minimal Silent Failures ---")
    any_found = False
    for dim, ledger in ledgers_by_dim.items():
        for g in ledger["generations"]:
            for f in g.get("findings", []):
                any_found = True
                orig = f.get("original", {})
                mini = f.get("minimal", {})
                sh = f.get("shrink", {})
                disc = f.get("discovery", {})
                print(
                    f"  [dim={dim} gen={g['generation']}] sig={mini.get('signature')} "
                    f"nodes={orig.get('ast_nodes')}->{mini.get('ast_nodes')} "
                    f"disc_e={disc.get('e_true')} oracle_e={sh.get('oracle_e_true')} "
                    f"route={disc.get('route')} seeds={sh.get('verified_silent_on_seeds')}"
                )
        fp = ledger["final_panel"]
        for row in fp.get("rows", []):
            if row.get("confirmed_silent"):
                any_found = True
                prog = row.get("program", {})
                print(
                    f"  [dim={dim} FINAL_PANEL] sig={prog.get('signature')} "
                    f"e_true={row.get('e_true')} oracle_e={row.get('oracle_e_true')} "
                    f"route={row.get('route')}"
                )
    if not any_found:
        print("  None (0 confirmed silent failures across all dev generations and final panel).")
    print("=" * 86 + "\n", flush=True)


def main() -> int:
    t_start = time.perf_counter()
    lib_path = _resolve_lib_path()
    ffi = CascadeFFI(lib_path)
    solver_fn = make_cascade_solver(ffi)

    ledgers_by_dim: dict[int, dict[str, Any]] = {}
    for idx, dim in enumerate(DIMS):
        print(f"\n>>> Running Bayes-AFL Self-Play (dim={dim}, gens={N_GENERATIONS}, n_iters={N_ITERS}, n_final={N_FINAL})", flush=True)
        cfg = SelfPlayConfig(
            dim=dim,
            n_generations=N_GENERATIONS,
            execs_per_generation=N_ITERS,
            final_panel_size=N_FINAL,
            dev_seed=20261207 + idx * 101,
            panel_seed=77_000_003 + idx * 101,
        )
        oracle = IndependentOracle(n_particles=1500, n_mut=6, n_starts=16)
        harness = SelfPlayHarness(solver_fn, config=cfg, oracle=oracle)
        ledgers_by_dim[dim] = harness.run()

    _print_summary(ledgers_by_dim)

    payload = {
        "schema_version": "v1-colab-selfplay",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lib_path": str(lib_path),
        "work_dir": str(WORK_DIR),
        "cpu": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "config": {
            "dims": list(DIMS),
            "n_generations": N_GENERATIONS,
            "n_iters": N_ITERS,
            "n_final": N_FINAL,
        },
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "ledgers_by_dim": {str(k): v for k, v in ledgers_by_dim.items()},
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=_jsonable), encoding="utf-8")
    print(f"Wrote self-play ledger to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
