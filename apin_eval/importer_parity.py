"""Cross-PPL & White-Box Importer Parity CI Gate (`import-stan`, `import-pymc`, `import-numpyro`).

Guarantees zero model drift and continuously verifies all three Numenomics white-box importers
across:
1. Public Stan evaluation corpus (`models/num/*.num` paired with `.stan` + data):
   - `native .num ≡ BridgeStan` (`propto=False, jacobian=True`, `log_density` + `gradient` <= `1e-10`,
     with explicit `c_trunc_nats = c_trunc_count * ln(2)` accounting — zero silent fudge).
   - `import-stan(.stan)` -> compiled `.num` ≡ `BridgeStan` AND ≡ `native .num`.
2. `v09_pymc_jax` 13-model cross-PPL community split:
   - `native .num ≡ PyMC ≡ NumPyro ≡ JAX ≡ scipy_ref` (32-point constrained-space parity).
   - `import-pymc(PyMC)` and `import-numpyro(NumPyro)` -> compiled `.num` ≡ `scipy_ref` AND
     ≡ `native .num` to `1e-10` where supported.

Every currently unsupported importer construct is tracked explicitly in
`apin_eval/expected_importer_gaps.json` with a **bidirectional ratchet**:
- CI fails if any passing model regresses (unexpected refusal, error, or parity mismatch).
- CI fails if any tracked gap now passes (forcing the ratchet to tighten).
- CI fails if any tracked gap fails with a mismatched error signature or numerical mismatch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_GAPS_PATH = ROOT / "apin_eval" / "expected_importer_gaps.json"
STAN_PARITY_RECEIPTS_PATH = ROOT / "models" / "num" / "parity_receipts.json"

EXPECTED_GAPS_SCHEMA = "apin.expected_importer_gaps.v1"
PARITY_REPORT_SCHEMA = "apin.cross_ppl_importer_parity_report.v1"

DEFAULT_PARITY_TOL = 1e-10
VALID_IMPORTERS: tuple[str, ...] = ("import-stan", "import-pymc", "import-numpyro")
VALID_CORPORA: tuple[str, ...] = ("stan", "v09_pymc_jax")

ImporterName = Literal["import-stan", "import-pymc", "import-numpyro"]
CorpusName = Literal["stan", "v09_pymc_jax"]
CheckStatus = Literal["pass", "unsupported", "mismatch", "error", "skipped"]


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedImporterGap:
    """One explicitly tracked, ratcheted white-box importer gap."""

    importer: str
    corpus: str
    case_id: str
    category: str
    reason: str
    error_pattern: str
    tracking_ref: str = ""

    def key(self) -> tuple[str, str]:
        return (self.importer, self.case_id)

    def matches_error(self, error_text: str | None) -> bool:
        if not error_text:
            return False
        return self.error_pattern.lower() in error_text.lower()

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, doc: Mapping[str, Any]) -> ExpectedImporterGap:
        return cls(
            importer=str(doc["importer"]),
            corpus=str(doc["corpus"]),
            case_id=str(doc["case_id"]),
            category=str(doc["category"]),
            reason=str(doc["reason"]),
            error_pattern=str(doc["error_pattern"]),
            tracking_ref=str(doc.get("tracking_ref") or ""),
        )


@dataclass(frozen=True)
class ImporterCheckRow:
    """Verification outcome for one `(importer, case_id)` pair."""

    importer: str
    corpus: str
    case_id: str
    status: CheckStatus
    max_lp_rel_err: float | None = None
    max_grad_rel_err: float | None = None
    max_native_lp_rel_err: float | None = None
    max_native_grad_rel_err: float | None = None
    n_points: int = 0
    tol: float = DEFAULT_PARITY_TOL
    error: str | None = None
    elapsed_s: float = 0.0
    source: str = "live"

    def to_json(self) -> dict[str, Any]:
        return {
            "importer": self.importer,
            "corpus": self.corpus,
            "case_id": self.case_id,
            "status": self.status,
            "max_lp_rel_err": self.max_lp_rel_err,
            "max_grad_rel_err": self.max_grad_rel_err,
            "max_native_lp_rel_err": self.max_native_lp_rel_err,
            "max_native_grad_rel_err": self.max_native_grad_rel_err,
            "n_points": int(self.n_points),
            "tol": float(self.tol),
            "error": self.error,
            "elapsed_s": round(float(self.elapsed_s), 4),
            "source": self.source,
        }


@dataclass(frozen=True)
class BackendParityRow:
    """Verification outcome for a native/reference PPL backend vs its oracle."""

    corpus: str
    case_id: str
    backend: str
    reference: str
    passed: bool
    status: str
    max_lp_rel_err: float | None = None
    max_grad_rel_err: float | None = None
    max_theta_err: float | None = None
    c_trunc_nats: float = 0.0
    n_points: int = 0
    tol: float = DEFAULT_PARITY_TOL
    error: str | None = None
    source: str = "live"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RatchetViolation:
    """One bidirectional ratchet failure."""

    kind: Literal[
        "unexpected_failure",
        "stale_gap_now_passes",
        "parity_mismatch",
        "gap_error_mismatch",
        "missing_gap_evaluation",
    ]
    importer: str
    case_id: str
    message: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImporterParityReport:
    """Aggregated Cross-PPL & Importer Parity CI Gate report."""

    mode: str
    schema: str = PARITY_REPORT_SCHEMA
    available_tools: dict[str, Any] = field(default_factory=dict)
    manifest_problems: list[str] = field(default_factory=list)
    receipt_problems: list[str] = field(default_factory=list)
    backend_rows: list[BackendParityRow] = field(default_factory=list)
    importer_rows: list[ImporterCheckRow] = field(default_factory=list)
    ratchet_violations: list[RatchetViolation] = field(default_factory=list)
    expected_gaps: list[ExpectedImporterGap] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            not self.manifest_problems
            and not self.receipt_problems
            and not self.ratchet_violations
            and all(r.passed for r in self.backend_rows)
        )

    def importer_summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for imp in VALID_IMPORTERS:
            rows = [r for r in self.importer_rows if r.importer == imp]
            gaps = [g for g in self.expected_gaps if g.importer == imp]
            out[imp] = {
                "evaluated": len(rows),
                "pass": sum(1 for r in rows if r.status == "pass"),
                "unsupported": sum(1 for r in rows if r.status == "unsupported"),
                "mismatch": sum(1 for r in rows if r.status == "mismatch"),
                "error": sum(1 for r in rows if r.status == "error"),
                "tracked_gaps": len(gaps),
            }
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mode": self.mode,
            "passed": self.passed,
            "available_tools": dict(self.available_tools),
            "importer_summary": self.importer_summary(),
            "manifest_problems": list(self.manifest_problems),
            "receipt_problems": list(self.receipt_problems),
            "ratchet_violations": [v.to_json() for v in self.ratchet_violations],
            "backend_rows": [r.to_json() for r in self.backend_rows],
            "importer_rows": [r.to_json() for r in self.importer_rows],
            "expected_gap_count": len(self.expected_gaps),
        }

    def to_markdown(self) -> str:
        lines: list[str] = [
            "## Cross-PPL & White-Box Importer Parity Gate",
            "",
            f"- **Status:** {'PASS' if self.passed else 'FAIL'} (`mode={self.mode}`)",
            f"- **Tools:** {', '.join(f'`{k}={v}`' for k, v in sorted(self.available_tools.items())) or 'none'}",
            f"- **Manifest problems:** {len(self.manifest_problems)}",
            f"- **Receipt drift problems:** {len(self.receipt_problems)}",
            f"- **Ratchet violations:** {len(self.ratchet_violations)}",
            "",
            "### Importer Scorecard",
            "",
            "| Importer | Evaluated | Pass | Tracked Unsupported | Mismatch | Error | Manifest Gaps |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        summary = self.importer_summary()
        for imp in VALID_IMPORTERS:
            s = summary[imp]
            lines.append(
                f"| `{imp}` | {s['evaluated']} | {s['pass']} | {s['unsupported']} | "
                f"{s['mismatch']} | {s['error']} | {s['tracked_gaps']} |"
            )

        if self.backend_rows:
            lines.extend(
                [
                    "",
                    "### Backend Parity Summary",
                    "",
                    "| Corpus | Backend | Reference | Checked | Passed | Worst `lp_rel` | Worst `grad_rel` |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: |",
                ]
            )
            grouped: dict[tuple[str, str, str], list[BackendParityRow]] = {}
            for row in self.backend_rows:
                grouped.setdefault((row.corpus, row.backend, row.reference), []).append(row)
            for (corpus, backend, ref), grp in sorted(grouped.items()):
                lp_vals = [r.max_lp_rel_err for r in grp if r.max_lp_rel_err is not None and math.isfinite(r.max_lp_rel_err)]
                g_vals = [r.max_grad_rel_err for r in grp if r.max_grad_rel_err is not None and math.isfinite(r.max_grad_rel_err)]
                w_lp = f"{max(lp_vals):.2e}" if lp_vals else "n/a"
                w_g = f"{max(g_vals):.2e}" if g_vals else "n/a"
                lines.append(
                    f"| `{corpus}` | `{backend}` | `{ref}` | {len(grp)} | "
                    f"{sum(1 for r in grp if r.passed)} | {w_lp} | {w_g} |"
                )

        if self.manifest_problems or self.receipt_problems or self.ratchet_violations:
            lines.extend(["", "### Failures"])
            for p in self.manifest_problems:
                lines.append(f"- **Manifest:** {p}")
            for p in self.receipt_problems:
                lines.append(f"- **Receipt drift:** {p}")
            for v in self.ratchet_violations:
                lines.append(f"- **Ratchet ({v.kind})** `{v.importer}` / `{v.case_id}`: {v.message}")

        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Gap manifest loading & schema validation
# ---------------------------------------------------------------------------


def load_expected_importer_gaps(path: str | Path = EXPECTED_GAPS_PATH) -> tuple[dict[str, Any], list[ExpectedImporterGap]]:
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    gaps = [ExpectedImporterGap.from_json(item) for item in doc.get("gaps", ())]
    return doc, gaps


def _stan_corpus_case_ids(receipts_path: Path = STAN_PARITY_RECEIPTS_PATH) -> set[str]:
    if not receipts_path.is_file():
        return set()
    doc = json.loads(receipts_path.read_text(encoding="utf-8"))
    return {str(r["case_id"]) for r in doc.get("receipts", ())}


def validate_expected_importer_gaps(
    doc: Mapping[str, Any],
    gaps: Sequence[ExpectedImporterGap],
    *,
    stan_case_ids: set[str] | None = None,
    v09_case_ids: set[str] | None = None,
) -> list[str]:
    """Validate schema, uniqueness, canonical ordering, and corpus membership of the gap manifest."""
    problems: list[str] = []
    if doc.get("schema") != EXPECTED_GAPS_SCHEMA:
        problems.append(f"invalid schema {doc.get('schema')!r}; expected {EXPECTED_GAPS_SCHEMA!r}")
    if tuple(doc.get("importers") or ()) != VALID_IMPORTERS:
        problems.append(f"importers list must equal {list(VALID_IMPORTERS)!r}, got {doc.get('importers')!r}")

    if stan_case_ids is None:
        stan_case_ids = _stan_corpus_case_ids()
    if v09_case_ids is None:
        from .v09_pymc_jax import V09_CASE_IDS

        v09_case_ids = set(V09_CASE_IDS)

    importer_order = {imp: idx for idx, imp in enumerate(VALID_IMPORTERS)}
    seen: set[tuple[str, str]] = set()
    prev_sort_key: tuple[int, str] | None = None

    for i, gap in enumerate(gaps):
        if gap.importer not in importer_order:
            problems.append(f"gap[{i}]: invalid importer {gap.importer!r}")
            continue
        if gap.corpus not in VALID_CORPORA:
            problems.append(f"gap[{i}] ({gap.importer}/{gap.case_id}): invalid corpus {gap.corpus!r}")
        if gap.importer == "import-stan" and gap.corpus != "stan":
            problems.append(f"gap[{i}] ({gap.case_id}): import-stan must use corpus 'stan'")
        if gap.importer in ("import-pymc", "import-numpyro") and gap.corpus != "v09_pymc_jax":
            problems.append(f"gap[{i}] ({gap.case_id}): {gap.importer} must use corpus 'v09_pymc_jax'")
        if gap.corpus == "stan" and stan_case_ids and gap.case_id not in stan_case_ids:
            problems.append(f"gap[{i}]: unknown stan case_id {gap.case_id!r}")
        if gap.corpus == "v09_pymc_jax" and v09_case_ids and gap.case_id not in v09_case_ids:
            problems.append(f"gap[{i}]: unknown v09_pymc_jax case_id {gap.case_id!r}")
        if not gap.category.strip():
            problems.append(f"gap[{i}] ({gap.importer}/{gap.case_id}): empty category")
        if not gap.reason.strip():
            problems.append(f"gap[{i}] ({gap.importer}/{gap.case_id}): empty reason")
        if not gap.error_pattern.strip():
            problems.append(f"gap[{i}] ({gap.importer}/{gap.case_id}): empty error_pattern")
        k = gap.key()
        if k in seen:
            problems.append(f"duplicate gap entry for {k!r}")
        seen.add(k)
        sort_key = (importer_order[gap.importer], gap.case_id)
        if prev_sort_key is not None and sort_key < prev_sort_key:
            problems.append(
                f"gap manifest not canonically sorted by (importer, case_id) at {k!r}"
            )
        prev_sort_key = sort_key

    return problems


# ---------------------------------------------------------------------------
# Bidirectional ratchet engine
# ---------------------------------------------------------------------------


def evaluate_importer_ratchet(
    rows: Sequence[ImporterCheckRow],
    expected_gaps: Sequence[ExpectedImporterGap],
    *,
    full_corpus_importers: Sequence[str] = (),
) -> list[RatchetViolation]:
    """Enforce the strict bidirectional ratchet over evaluated importer rows.

    Rules:
    1. `status == "mismatch"` is ALWAYS a hard `parity_mismatch` violation (even if listed in
       expected_gaps — an importer may only fail cleanly as `unsupported`, never emit wrong math).
    2. `status == "pass"` while listed in `expected_gaps` is a `stale_gap_now_passes` violation
       (tighten the ratchet by removing the resolved gap from `expected_importer_gaps.json`).
    3. `status in ("unsupported", "error")` while NOT listed in `expected_gaps` is an
       `unexpected_failure` violation (regression on a previously passing model).
    4. `status in ("unsupported", "error")` while listed in `expected_gaps`:
       - Must be a clean `unsupported` refusal (not an unexpected `error`/crash), AND
       - Its error text must match `gap.error_pattern` (else `gap_error_mismatch`).
    5. For any importer listed in `full_corpus_importers`, every manifest gap for that importer
       must have been evaluated (else `missing_gap_evaluation`).
    """
    gap_map: dict[tuple[str, str], ExpectedImporterGap] = {g.key(): g for g in expected_gaps}
    violations: list[RatchetViolation] = []
    seen_keys: set[tuple[str, str]] = set()

    for row in rows:
        if row.status == "skipped":
            continue
        k = (row.importer, row.case_id)
        seen_keys.add(k)
        gap = gap_map.get(k)

        if row.status == "mismatch":
            violations.append(
                RatchetViolation(
                    kind="parity_mismatch",
                    importer=row.importer,
                    case_id=row.case_id,
                    message=(
                        f"importer emitted .num that failed parity (lp_rel={row.max_lp_rel_err}, "
                        f"grad_rel={row.max_grad_rel_err}, error={row.error!r})"
                    ),
                )
            )
            continue

        if row.status == "pass":
            if gap is not None:
                violations.append(
                    RatchetViolation(
                        kind="stale_gap_now_passes",
                        importer=row.importer,
                        case_id=row.case_id,
                        message=(
                            f"tracked gap ({gap.category}) now PASSES parity "
                            f"(lp_rel={row.max_lp_rel_err}, grad_rel={row.max_grad_rel_err}); "
                            "remove it from apin_eval/expected_importer_gaps.json to tighten the ratchet!"
                        ),
                    )
                )
            continue

        # status is "unsupported" or "error"
        if gap is None:
            violations.append(
                RatchetViolation(
                    kind="unexpected_failure",
                    importer=row.importer,
                    case_id=row.case_id,
                    message=(
                        f"passing model regressed with status={row.status!r}: {row.error or 'no error text'}"
                    ),
                )
            )
        elif row.status != "unsupported":
            violations.append(
                RatchetViolation(
                    kind="gap_error_mismatch",
                    importer=row.importer,
                    case_id=row.case_id,
                    message=(
                        f"tracked gap ({gap.category}) crashed with status={row.status!r} instead of clean "
                        f"unsupported refusal: {row.error!r}"
                    ),
                )
            )
        elif not gap.matches_error(row.error):
            violations.append(
                RatchetViolation(
                    kind="gap_error_mismatch",
                    importer=row.importer,
                    case_id=row.case_id,
                    message=(
                        f"tracked gap ({gap.category}) refused with unexpected error {row.error!r}; "
                        f"expected substring {gap.error_pattern!r}"
                    ),
                )
            )

    for imp in full_corpus_importers:
        for gap in expected_gaps:
            if gap.importer == imp and gap.key() not in seen_keys:
                violations.append(
                    RatchetViolation(
                        kind="missing_gap_evaluation",
                        importer=gap.importer,
                        case_id=gap.case_id,
                        message="tracked gap was not evaluated during full-corpus run",
                    )
                )

    return violations


# ---------------------------------------------------------------------------
# Offline Stan receipt & v09 zero-drift verification
# ---------------------------------------------------------------------------


def _sha256_prefix16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _stan_file_paths_for_receipt(receipt: Mapping[str, Any], root: Path = ROOT) -> tuple[Path | None, Path | None, Path | None]:
    """Resolve checked-in `.stan`, `.num`, and shipped `.json` data paths for a receipt."""
    case_id = str(receipt["case_id"])
    model = str(receipt["model"])
    num_path = root / "models" / "num" / f"{model}.num"
    if not num_path.is_file():
        num_path = None

    stan_path: Path | None = None
    cand_stan = root / "models" / f"{model}.stan"
    cand_frontier_stan = root / "models" / "frontier" / model / "model.stan"
    if cand_stan.is_file():
        stan_path = cand_stan
    elif cand_frontier_stan.is_file():
        stan_path = cand_frontier_stan

    data_path: Path | None = None
    cand_frontier_data = root / "models" / "frontier" / model / "data.json"
    if cand_frontier_data.is_file():
        data_path = cand_frontier_data
    else:
        manifest_path = root / "models" / "manifest.json"
        if manifest_path.is_file():
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            for e in entries:
                if e.get("model") == model and e.get("data_shipped"):
                    dp = root / "models" / "data" / f"{e['data']}.json"
                    if dp.is_file():
                        data_path = dp
                    break
    return stan_path, num_path, data_path


def verify_stan_receipts_integrity(
    *,
    receipts_path: Path = STAN_PARITY_RECEIPTS_PATH,
    expected_gaps: Sequence[ExpectedImporterGap],
    root: Path = ROOT,
    tol: float = DEFAULT_PARITY_TOL,
) -> tuple[list[str], list[BackendParityRow], list[ImporterCheckRow]]:
    """Verify zero model drift in `models/num/parity_receipts.json` and build offline Stan rows."""
    problems: list[str] = []
    backend_rows: list[BackendParityRow] = []
    importer_rows: list[ImporterCheckRow] = []

    if not receipts_path.is_file():
        return [f"missing Stan parity receipts file: {receipts_path}"], backend_rows, importer_rows

    doc = json.loads(receipts_path.read_text(encoding="utf-8"))
    receipts = doc.get("receipts") or []
    if not receipts:
        return [f"empty receipts list in {receipts_path}"], backend_rows, importer_rows

    if int(doc.get("n_models", -1)) != len(receipts):
        problems.append(f"parity_receipts.json n_models={doc.get('n_models')} != len(receipts)={len(receipts)}")
    if int(doc.get("n_passed", -1)) != len(receipts):
        problems.append(f"parity_receipts.json n_passed={doc.get('n_passed')} != {len(receipts)}")

    for r in receipts:
        cid = str(r["case_id"])
        r_tol = float(r.get("tol", tol))
        if r_tol > tol:
            problems.append(f"{cid}: receipt tolerance {r_tol:.2e} exceeds CI gate {tol:.2e}")

        # Verify exact c_trunc_nats accounting (zero silent fudge!)
        c_count = int(r.get("c_trunc_count", 0))
        c_nats = float(r.get("c_trunc_nats", 0.0))
        expected_nats = c_count * math.log(2.0)
        if not math.isclose(c_nats, expected_nats, rel_tol=0.0, abs_tol=1e-12):
            problems.append(
                f"{cid}: c_trunc_nats={c_nats!r} != c_trunc_count({c_count}) * ln(2) ({expected_nats!r})"
            )

        lp_rel = float(r["max_lp_rel_err"])
        g_rel = float(r["max_grad_rel_err"])
        th_err = float(r["max_theta_err"])
        passed = (
            bool(r.get("passed"))
            and math.isfinite(lp_rel)
            and lp_rel <= tol
            and math.isfinite(g_rel)
            and g_rel <= tol
            and math.isfinite(th_err)
            and th_err <= 1e-11
        )
        if not passed:
            problems.append(
                f"{cid}: receipt parity check failed (passed={r.get('passed')}, "
                f"lp_rel={lp_rel:.3e}, grad_rel={g_rel:.3e}, theta={th_err:.3e})"
            )

        # Verify cryptographic SHA-256 prefixes against checked-in files on disk (zero drift!)
        stan_p, num_p, data_p = _stan_file_paths_for_receipt(r, root=root)
        if num_p is None:
            problems.append(f"{cid}: missing checked-in native .num file models/num/{r['model']}.num")
        elif _sha256_prefix16(num_p) != str(r.get("num_sha256")):
            problems.append(
                f"{cid}: native .num SHA-256 drift ({num_p.name}: disk={_sha256_prefix16(num_p)} "
                f"!= receipt={r.get('num_sha256')}); re-run verify_num_bridgestan_parity.py"
            )
        if stan_p is not None and _sha256_prefix16(stan_p) != str(r.get("stan_sha256")):
            problems.append(
                f"{cid}: .stan SHA-256 drift ({stan_p.name}: disk={_sha256_prefix16(stan_p)} "
                f"!= receipt={r.get('stan_sha256')}); re-run verify_num_bridgestan_parity.py"
            )
        if data_p is not None and _sha256_prefix16(data_p) != str(r.get("data_sha256")):
            problems.append(
                f"{cid}: data JSON SHA-256 drift ({data_p.name}: disk={_sha256_prefix16(data_p)} "
                f"!= receipt={r.get('data_sha256')}); re-run verify_num_bridgestan_parity.py"
            )

        backend_rows.append(
            BackendParityRow(
                corpus="stan",
                case_id=cid,
                backend="num_native",
                reference="bridgestan",
                passed=passed,
                status="pass_exact" if passed else "mismatch",
                max_lp_rel_err=lp_rel,
                max_grad_rel_err=g_rel,
                max_theta_err=th_err,
                c_trunc_nats=c_nats,
                n_points=int(r.get("n_probes", 0)),
                tol=tol,
                source="receipt",
            )
        )

        p_status_raw = str(r.get("ported_status") or "unsupported")
        p_lp = r.get("ported_max_lp_rel_err")
        p_g = r.get("ported_max_grad_rel_err")
        p_err = r.get("ported_error")
        if p_status_raw == "ok":
            p_ok = (
                p_lp is not None
                and p_g is not None
                and math.isfinite(float(p_lp))
                and math.isfinite(float(p_g))
                and float(p_lp) <= tol
                and float(p_g) <= tol
            )
            imp_status: CheckStatus = "pass" if p_ok else "mismatch"
        elif p_status_raw == "unsupported":
            imp_status = "unsupported"
        else:
            imp_status = "mismatch"

        importer_rows.append(
            ImporterCheckRow(
                importer="import-stan",
                corpus="stan",
                case_id=cid,
                status=imp_status,
                max_lp_rel_err=float(p_lp) if p_lp is not None else None,
                max_grad_rel_err=float(p_g) if p_g is not None else None,
                n_points=4 if imp_status == "pass" else 0,
                tol=tol,
                error=str(p_err) if p_err is not None else None,
                source="receipt",
            )
        )

    return problems, backend_rows, importer_rows


# ---------------------------------------------------------------------------
# Tool discovery (`num_bench`, `numenomics` Python bindings, optional PPLs)
# ---------------------------------------------------------------------------


def discover_numenomics_py_bindings(extra_path: str | Path | None = None) -> dict[str, Any] | None:
    """Locate `numenomics` Python importer callables (`from_pymc`, `from_numpyro`, `export_num`).

    Checks:
    1. Already-importable `numenomics` package with `from_pymc` and `from_numpyro`.
    2. Explicit `extra_path` or `APIN_NUMENOMICS_PY_PATH` env var.
    3. Sibling workspace `../numenomics/bindings/numenomics-py` (read-only import).
    """
    candidates: list[Path | None] = [None]
    if extra_path is not None:
        candidates.append(Path(extra_path))
    env_p = (os.environ.get("APIN_NUMENOMICS_PY_PATH") or "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(ROOT.parent / "numenomics" / "bindings" / "numenomics-py")

    for cand in candidates:
        added = False
        if cand is not None:
            if not (cand / "numenomics" / "import_pymc.py").is_file():
                continue
            cand_str = str(cand.resolve())
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
                added = True
        try:
            mod = importlib.import_module("numenomics")
            if all(hasattr(mod, attr) for attr in ("from_pymc", "from_numpyro", "export_num")):
                return {
                    "from_pymc": getattr(mod, "from_pymc"),
                    "from_numpyro": getattr(mod, "from_numpyro"),
                    "export_num": getattr(mod, "export_num"),
                    "unsupported_numpyro_error": getattr(mod, "UnsupportedNumPyroModelError", NotImplementedError),
                    "path": getattr(mod, "__file__", str(cand or "installed")),
                }
            # Namespace package shadowing (e.g. directory named `numenomics` without bindings): retry next candidate.
            if added:
                sys.modules.pop("numenomics", None)
        except Exception:
            if added:
                sys.modules.pop("numenomics", None)
    return None


def _is_module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def detect_available_tools(
    *,
    num_bench: Path | None = None,
    numenomics_py_path: Path | None = None,
) -> dict[str, Any]:
    from ._v09_num_native import find_num_bench

    bench = find_num_bench() if num_bench is None else (Path(num_bench) if Path(num_bench).is_file() else None)
    bindings = discover_numenomics_py_bindings(numenomics_py_path)
    return {
        "num_bench": str(bench) if bench is not None else None,
        "bridgestan": _is_module_available("bridgestan"),
        "pymc": _is_module_available("pymc") and _is_module_available("pytensor"),
        "jax": _is_module_available("jax"),
        "numpyro": _is_module_available("jax") and _is_module_available("numpyro"),
        "numenomics_py": bindings["path"] if bindings is not None else None,
    }


# ---------------------------------------------------------------------------
# Live Stan corpus verification (`native .num ≡ import-stan(.stan) ≡ BridgeStan`)
# ---------------------------------------------------------------------------


def _load_verify_stan_module() -> Any:
    script_path = ROOT / "scripts" / "verify_num_bridgestan_parity.py"
    spec = importlib.util.spec_from_file_location("_verify_num_bridgestan_parity", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_clean_stan_import_refusal(stderr: str) -> bool:
    first = (stderr or "").lstrip().splitlines()[0].strip() if (stderr or "").strip() else ""
    return first.startswith(
        (
            "num_bench failed: stan-import failed: unsupported Stan construct",
            "stan-import failed: unsupported Stan construct",
        )
    )


def _probe_import_stan_vs_native(
    spec: Mapping[str, Any],
    num_bench: Path,
    vp_mod: Any,
    *,
    tol: float = DEFAULT_PARITY_TOL,
) -> ImporterCheckRow:
    """Fast live check of `import-stan(.stan)` vs `native .num` via `num_bench` (zero BridgeStan compile)."""
    t0 = time.perf_counter()
    cid = str(spec["case_id"])
    stan_path: Path = spec["stan"]
    num_path: Path = spec["num"]
    data_path: Path = spec["data"]
    num_data_path: Path = spec.get("num_data") or data_path
    rebase_1based: list[str] | None = spec.get("rebase_1based")

    try:
        port_meta = vp_mod._probe_num_bench(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            [],
            rebase_1based=rebase_1based,
        )
    except vp_mod._NumBenchError as exc:
        first_line = str(exc).splitlines()[0][:240]
        if exc.returncode == 1 and _is_clean_stan_import_refusal(exc.stderr):
            return ImporterCheckRow(
                importer="import-stan",
                corpus="stan",
                case_id=cid,
                status="unsupported",
                tol=tol,
                error=first_line,
                elapsed_s=time.perf_counter() - t0,
            )
        return ImporterCheckRow(
            importer="import-stan",
            corpus="stan",
            case_id=cid,
            status="error",
            tol=tol,
            error=first_line,
            elapsed_s=time.perf_counter() - t0,
        )
    except Exception as exc:
        return ImporterCheckRow(
            importer="import-stan",
            corpus="stan",
            case_id=cid,
            status="error",
            tol=tol,
            error=str(exc).splitlines()[0][:240],
            elapsed_s=time.perf_counter() - t0,
        )

    try:
        nat_meta = vp_mod._probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            num_data_path,
            [],
            rebase_1based=rebase_1based,
        )
        p_dim = int(port_meta["reduced_dim"])
        n_dim = int(nat_meta["reduced_dim"])
        if p_dim != n_dim:
            return ImporterCheckRow(
                importer="import-stan",
                corpus="stan",
                case_id=cid,
                status="mismatch",
                tol=tol,
                error=f"reduced_dim mismatch: import-stan={p_dim} vs native={n_dim}",
                elapsed_s=time.perf_counter() - t0,
            )
        p_names = list(port_meta["reduced_param_names"])
        n_names = list(nat_meta["reduced_param_names"])
        if bool(spec.get("identity_order", False)):
            perm_n2p = list(range(n_dim))
            perm_p2n = list(range(n_dim))
        else:
            perm_n2p = vp_mod._name_permutation(n_names, p_names)
            perm_p2n = vp_mod._name_permutation(p_names, n_names)

        n_probes = min(8, int(spec.get("n_probes", 8)))
        pts_nat = vp_mod._make_probes(cid, n_dim, n_probes=n_probes)
        pts_port = pts_nat[:, perm_n2p]

        nat_rep = vp_mod._probe_num_bench(
            num_bench,
            ["--num-model", str(num_path), "--regime", "native"],
            num_data_path,
            pts_nat.tolist(),
            rebase_1based=rebase_1based,
        )
        port_rep = vp_mod._probe_num_bench(
            num_bench,
            ["--stan-import", str(stan_path)],
            data_path,
            pts_port.tolist(),
            rebase_1based=rebase_1based,
        )
        lp_errs: list[float] = []
        g_errs: list[float] = []
        for i in range(n_probes):
            lp_n, g_n = vp_mod._assert_finite_probe(nat_rep["probes"][i], f"{cid}[{i}].native")
            lp_p, g_p_raw = vp_mod._assert_finite_probe(port_rep["probes"][i], f"{cid}[{i}].ported")
            g_p = g_p_raw[perm_p2n]
            lp_errs.append(abs(lp_p - lp_n) / max(1.0, abs(lp_n)))
            g_errs.append(float(np.max(np.abs(g_p - g_n))) / max(1.0, float(np.max(np.abs(g_n)))))

        max_lp = max(lp_errs)
        max_g = max(g_errs)
        ok = math.isfinite(max_lp) and math.isfinite(max_g) and max_lp <= tol and max_g <= tol
        return ImporterCheckRow(
            importer="import-stan",
            corpus="stan",
            case_id=cid,
            status="pass" if ok else "mismatch",
            max_lp_rel_err=max_lp,
            max_grad_rel_err=max_g,
            max_native_lp_rel_err=max_lp,
            max_native_grad_rel_err=max_g,
            n_points=n_probes,
            tol=tol,
            error=None if ok else f"native parity mismatch: lp_rel={max_lp:.3e}, grad_rel={max_g:.3e}",
            elapsed_s=time.perf_counter() - t0,
        )
    except Exception as exc:
        return ImporterCheckRow(
            importer="import-stan",
            corpus="stan",
            case_id=cid,
            status="mismatch",
            tol=tol,
            error=str(exc).splitlines()[0][:240],
            elapsed_s=time.perf_counter() - t0,
        )


def run_stan_corpus_parity(
    *,
    num_bench: Path,
    only: Sequence[str] | None = None,
    use_bridgestan: bool = True,
    tol: float = DEFAULT_PARITY_TOL,
) -> tuple[list[BackendParityRow], list[ImporterCheckRow]]:
    """Run live Stan corpus parity: `native .num ≡ import-stan(.stan) ≡ BridgeStan`."""
    vp_mod = _load_verify_stan_module()
    cache_root = ROOT / ".cache" / "parity_stan"
    cache_root.mkdir(parents=True, exist_ok=True)
    all_specs = vp_mod.PDB_SPECS + vp_mod.FRONTIER_SPECS + vp_mod._build_v08_extra_specs(cache_root)
    specs = vp_mod._select_specs(all_specs, list(only) if only else None)

    backend_rows: list[BackendParityRow] = []
    importer_rows: list[ImporterCheckRow] = []

    if use_bridgestan:
        import bridgestan

        for spec in specs:
            r = vp_mod._verify_one_model(spec, num_bench, bridgestan)
            cid = str(r["case_id"])
            native_ok = (
                bool(r["passed"])
                and float(r["max_lp_rel_err"]) <= tol
                and float(r["max_grad_rel_err"]) <= tol
                and float(r["max_theta_err"]) <= 1e-11
            )
            backend_rows.append(
                BackendParityRow(
                    corpus="stan",
                    case_id=cid,
                    backend="num_native",
                    reference="bridgestan",
                    passed=native_ok,
                    status="pass_exact" if native_ok else "mismatch",
                    max_lp_rel_err=float(r["max_lp_rel_err"]),
                    max_grad_rel_err=float(r["max_grad_rel_err"]),
                    max_theta_err=float(r["max_theta_err"]),
                    c_trunc_nats=float(r["c_trunc_nats"]),
                    n_points=int(r["n_probes"]),
                    tol=tol,
                )
            )
            # Also directly cross-check import-stan vs native .num when ported_status == "ok".
            p_status_raw = str(r["ported_status"])
            if p_status_raw == "ok":
                nat_cross = _probe_import_stan_vs_native(spec, num_bench, vp_mod, tol=tol)
                bs_lp = float(r["ported_max_lp_rel_err"])
                bs_g = float(r["ported_max_grad_rel_err"])
                both_ok = (
                    bs_lp <= tol
                    and bs_g <= tol
                    and nat_cross.status == "pass"
                )
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-stan",
                        corpus="stan",
                        case_id=cid,
                        status="pass" if both_ok else "mismatch",
                        max_lp_rel_err=bs_lp,
                        max_grad_rel_err=bs_g,
                        max_native_lp_rel_err=nat_cross.max_native_lp_rel_err,
                        max_native_grad_rel_err=nat_cross.max_native_grad_rel_err,
                        n_points=4,
                        tol=tol,
                        error=None if both_ok else (nat_cross.error or f"BridgeStan err lp={bs_lp:.2e} g={bs_g:.2e}"),
                        elapsed_s=float(r["elapsed_s"]),
                    )
                )
            elif p_status_raw == "unsupported":
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-stan",
                        corpus="stan",
                        case_id=cid,
                        status="unsupported",
                        tol=tol,
                        error=r.get("ported_error"),
                        elapsed_s=float(r["elapsed_s"]),
                    )
                )
            else:
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-stan",
                        corpus="stan",
                        case_id=cid,
                        status="mismatch",
                        max_lp_rel_err=r.get("ported_max_lp_rel_err"),
                        max_grad_rel_err=r.get("ported_max_grad_rel_err"),
                        tol=tol,
                        error=r.get("ported_error") or "import-stan mismatch",
                        elapsed_s=float(r["elapsed_s"]),
                    )
                )
    else:
        for spec in specs:
            importer_rows.append(_probe_import_stan_vs_native(spec, num_bench, vp_mod, tol=tol))

    return backend_rows, importer_rows


# ---------------------------------------------------------------------------
# Live `v09_pymc_jax` Cross-PPL & Importer Parity (`import-pymc`, `import-numpyro`)
# ---------------------------------------------------------------------------


def flatten_importer_extracted_data(extracted_data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Flatten `ModelBuilder.extracted_data` into top-level JSON bindings expected by `num_bench`."""
    out: dict[str, Any] = {}
    if not extracted_data:
        return out
    for key, value in extracted_data.items():
        if key == "dims" and isinstance(value, Mapping):
            for dim_k, dim_v in value.items():
                out[str(dim_k)] = int(dim_v)
            continue
        if hasattr(value, "tolist"):
            out[str(key)] = value.tolist()
        else:
            out[str(key)] = value
    return out


def _unconstrained_names_for_specs(
    param_specs: Sequence[Any],
    param_names_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Build canonical 1-based dotted unconstrained names matching `num_bench` layout."""
    names: list[str] = []
    name_map = dict(param_names_map or {})
    for s in param_specs:
        base = name_map.get(s.name, s.name)
        k = int(s.unconstrained_size)
        if k == 1:
            names.append(base)
        else:
            names.extend(f"{base}.{i + 1}" for i in range(k))
    return names


def _permute_unconstrained_names(src_names: Sequence[str], dst_names: Sequence[str]) -> tuple[list[int], list[int]]:
    if len(src_names) != len(dst_names):
        raise ValueError(f"unconstrained dim mismatch: canonical={len(src_names)} vs imported={len(dst_names)}")
    if list(src_names) == list(dst_names):
        ident = list(range(len(src_names)))
        return ident, ident
    src_idx = {n: i for i, n in enumerate(src_names)}
    dst_idx = {n: i for i, n in enumerate(dst_names)}
    if set(src_idx) != set(dst_idx):
        raise ValueError(f"parameter name set mismatch: canonical={sorted(src_idx)} vs imported={sorted(dst_idx)}")
    src_to_dst = [src_idx[n] for n in dst_names]
    dst_to_src = [dst_idx[n] for n in src_names]
    return src_to_dst, dst_to_src


def evaluate_imported_v09_num_parity(
    case_id: str,
    importer_name: str,
    num_source: str,
    data_json: Mapping[str, Any],
    *,
    num_bench: Path | None = None,
    param_names_map: Mapping[str, str] | None = None,
    n_points: int = 32,
    seed: int = 0,
    scale: float = 0.35,
    tol: float = DEFAULT_PARITY_TOL,
    probe_fn: Callable[[Path, dict[str, Any], np.ndarray], dict[str, Any]] | None = None,
    check_native: bool = True,
) -> ImporterCheckRow:
    """Compile an imported `.num` string and verify 32-point constrained parity vs `scipy_ref` and `native .num`."""
    from ._v09_num_native import (
        _pullback_num_grad_to_constrained,
        _run_num_bench_probes,
        _unconstrain_point_for_num,
        find_num_bench,
    )
    from .native_ppl_parity import check_constrained_parity, constrained_parity_points
    from .v09_pymc_jax import get_v09_spec, reference_constrained_lp_grad
    from .v09_pymc_jax_data import num_data_for_case

    t0 = time.perf_counter()
    spec = get_v09_spec(case_id)
    if any(s.domain == "simplex" for s in spec.param_specs):
        return ImporterCheckRow(
            importer=importer_name,
            corpus="v09_pymc_jax",
            case_id=case_id,
            status="mismatch",
            tol=tol,
            error="simplex tangent pullback not yet wired for imported v09 models",
            elapsed_s=time.perf_counter() - t0,
        )

    bench = find_num_bench() if num_bench is None else Path(num_bench)
    if probe_fn is None and (bench is None or not bench.is_file()):
        raise FileNotFoundError("num_bench binary not found")

    def _probe(nf: Path, djson: dict[str, Any], q_arr: np.ndarray) -> dict[str, Any]:
        if probe_fn is not None:
            return probe_fn(nf, djson, q_arr)
        assert bench is not None
        return _run_num_bench_probes(bench, nf, djson, q_arr)

    d = spec.load_data()
    ref_fn = reference_constrained_lp_grad(case_id, d)
    pts = constrained_parity_points(spec.param_specs, n_points=n_points, seed=seed, scale=scale)
    q_canon = np.stack([_unconstrain_point_for_num(th, spec.param_specs, case_id=case_id) for th in pts], axis=0)
    canon_names = _unconstrained_names_for_specs(spec.param_specs, param_names_map)

    try:
        with tempfile.TemporaryDirectory(prefix=f"{importer_name}-{case_id}-") as td:
            nf = Path(td) / f"{case_id}.num"
            nf.write_text(num_source, encoding="utf-8")
            meta = _probe(nf, dict(data_json), np.empty((0, 0), dtype=np.float64))
            imp_names = list(meta.get("reduced_param_names") or canon_names)
            canon_to_imp, imp_to_canon = _permute_unconstrained_names(canon_names, imp_names)
            q_imp = q_canon[:, canon_to_imp]
            rep = _probe(nf, dict(data_json), q_imp)
    except Exception as exc:
        return ImporterCheckRow(
            importer=importer_name,
            corpus="v09_pymc_jax",
            case_id=case_id,
            status="mismatch",
            tol=tol,
            error=f"imported .num compile/probe failed: {str(exc).splitlines()[0][:200]}",
            elapsed_s=time.perf_counter() - t0,
        )

    probes = rep.get("probes") or []
    if len(probes) != pts.shape[0]:
        return ImporterCheckRow(
            importer=importer_name,
            corpus="v09_pymc_jax",
            case_id=case_id,
            status="mismatch",
            tol=tol,
            error=f"probe count mismatch: got {len(probes)}, expected {pts.shape[0]}",
            elapsed_s=time.perf_counter() - t0,
        )

    imp_results: list[tuple[float, np.ndarray]] = []
    for idx, (th_expected, q_c, pr) in enumerate(zip(pts, q_canon, probes)):
        if pr.get("status") != "finite":
            return ImporterCheckRow(
                importer=importer_name,
                corpus="v09_pymc_jax",
                case_id=case_id,
                status="mismatch",
                tol=tol,
                error=f"probe {idx} non-finite: {pr.get('status')}: {pr.get('message')}",
                elapsed_s=time.perf_counter() - t0,
            )
        lp_c = float(pr["logp"]) - float(pr["log_jac"])
        g_unc_imp = np.asarray(pr["grad"], dtype=np.float64)
        g_unc_canon = g_unc_imp[imp_to_canon]
        g_c = _pullback_num_grad_to_constrained(q_c, th_expected, g_unc_canon, spec.param_specs, case_id=case_id)
        imp_results.append((lp_c, g_c))

    cur = {"i": 0}

    def _cand_fn(_th: np.ndarray) -> tuple[float, np.ndarray]:
        i = cur["i"]
        cur["i"] += 1
        return imp_results[i]

    ref_rec = check_constrained_parity(
        case_id,
        ref_fn,
        _cand_fn,
        pts,
        reference_ppl="scipy_ref",
        candidate_ppl=importer_name,
        param_names=spec.param_names,
        rel_tol=tol,
        abs_tol=tol,
        allow_constant_offset=False,
        seed=seed,
    )

    nat_lp_err: float | None = None
    nat_g_err: float | None = None
    nat_ok = True
    if check_native and bench is not None and bench.is_file() and probe_fn is None:
        nat_rep = _run_num_bench_probes(bench, spec.num_file, num_data_for_case(case_id, d), q_canon)
        nat_results: list[tuple[float, np.ndarray]] = []
        for th_expected, q_c, pr in zip(pts, q_canon, nat_rep["probes"]):
            lp_n = float(pr["logp"]) - float(pr["log_jac"])
            g_n = _pullback_num_grad_to_constrained(
                q_c, th_expected, np.asarray(pr["grad"], dtype=np.float64), spec.param_specs, case_id=case_id
            )
            nat_results.append((lp_n, g_n))
        cur_n = {"i": 0}
        cur_c = {"i": 0}

        def _nat_fn(_th: np.ndarray) -> tuple[float, np.ndarray]:
            i = cur_n["i"]
            cur_n["i"] += 1
            return nat_results[i]

        def _imp_fn2(_th: np.ndarray) -> tuple[float, np.ndarray]:
            i = cur_c["i"]
            cur_c["i"] += 1
            return imp_results[i]

        nat_rec = check_constrained_parity(
            case_id,
            _nat_fn,
            _imp_fn2,
            pts,
            reference_ppl="num_native",
            candidate_ppl=importer_name,
            param_names=spec.param_names,
            rel_tol=tol,
            abs_tol=tol,
            allow_constant_offset=False,
            seed=seed,
        )
        nat_lp_err = nat_rec.max_lp_rel_err
        nat_g_err = nat_rec.max_grad_rel_err
        nat_ok = nat_rec.passed

    ok = ref_rec.passed and nat_ok
    err_msg = None
    if not ok:
        err_msg = (
            f"parity mismatch (vs scipy_ref: lp_rel={ref_rec.max_lp_rel_err:.3e}, "
            f"grad_rel={ref_rec.max_grad_rel_err:.3e}; vs native: lp_rel={nat_lp_err}, grad_rel={nat_g_err})"
        )
    return ImporterCheckRow(
        importer=importer_name,
        corpus="v09_pymc_jax",
        case_id=case_id,
        status="pass" if ok else "mismatch",
        max_lp_rel_err=ref_rec.max_lp_rel_err,
        max_grad_rel_err=ref_rec.max_grad_rel_err,
        max_native_lp_rel_err=nat_lp_err,
        max_native_grad_rel_err=nat_g_err,
        n_points=pts.shape[0],
        tol=tol,
        error=err_msg,
        elapsed_s=time.perf_counter() - t0,
    )


def verify_v09_offline_integrity(
    *,
    case_ids: Sequence[str] | None = None,
) -> list[BackendParityRow]:
    """Fast pure-SciPy integrity check for `v09_pymc_jax` (runs with zero optional dependencies)."""
    from .native_ppl_parity import constrained_parity_points
    from .v09_pymc_jax import V09_CASE_IDS, get_v09_spec, reference_constrained_lp_grad

    rows: list[BackendParityRow] = []
    targets = tuple(case_ids) if case_ids else V09_CASE_IDS
    for cid in targets:
        spec = get_v09_spec(cid)
        if not spec.num_file.is_file() or f"model {cid}" not in spec.num_file.read_text(encoding="utf-8"):
            rows.append(
                BackendParityRow(
                    corpus="v09_pymc_jax",
                    case_id=cid,
                    backend="scipy_ref",
                    reference="finite_diff",
                    passed=False,
                    status="missing_num_file",
                    error=f"missing or invalid native .num file {spec.num_file}",
                    source="offline",
                )
            )
            continue
        ref_fn = reference_constrained_lp_grad(cid)
        pts = constrained_parity_points(spec.param_specs, n_points=4, seed=7, scale=0.35)
        x0 = pts[0]
        lp0, g_ana = ref_fn(x0)
        finite_ok = math.isfinite(lp0) and bool(np.all(np.isfinite(g_ana)))
        # Spot-check 4 coordinates with central finite differences for fast CI sanity.
        dim_c = spec.constrained_dim
        indices = sorted({0, dim_c // 3, (2 * dim_c) // 3, dim_c - 1})
        eps = 1e-6
        max_fd_rel = 0.0
        for idx in indices:
            e = np.zeros(dim_c, dtype=np.float64)
            e[idx] = eps
            lp_p, _ = ref_fn(x0 + e)
            lp_m, _ = ref_fn(x0 - e)
            g_fd = (lp_p - lp_m) / (2.0 * eps)
            rel = abs(float(g_ana[idx]) - g_fd) / max(1.0, abs(float(g_ana[idx])))
            max_fd_rel = max(max_fd_rel, rel)
        ok = finite_ok and math.isfinite(max_fd_rel) and max_fd_rel <= 1e-5
        rows.append(
            BackendParityRow(
                corpus="v09_pymc_jax",
                case_id=cid,
                backend="scipy_ref",
                reference="finite_diff",
                passed=ok,
                status="pass_exact" if ok else "mismatch",
                max_lp_rel_err=0.0 if ok else math.inf,
                max_grad_rel_err=max_fd_rel,
                n_points=len(indices),
                tol=1e-5,
                source="offline",
            )
        )
    return rows


def run_v09_cross_ppl_and_importer_parity(
    *,
    case_ids: Sequence[str] | None = None,
    num_bench: Path | None = None,
    numenomics_py_path: Path | None = None,
    run_backends: bool = True,
    run_importers: bool = True,
    importers: Sequence[str] | None = None,
    tol: float = DEFAULT_PARITY_TOL,
    import_pymc_fn: Callable[[Any, str], tuple[str, dict[str, Any], Mapping[str, str] | None]] | None = None,
    import_numpyro_fn: Callable[[Callable[..., Any], str], tuple[str, dict[str, Any], Mapping[str, str] | None]] | None = None,
    probe_fn: Callable[[Path, dict[str, Any], np.ndarray], dict[str, Any]] | None = None,
) -> tuple[list[BackendParityRow], list[ImporterCheckRow], list[str]]:
    """Run live `v09_pymc_jax` cross-PPL parity + `import-pymc` / `import-numpyro` verification."""
    from ._v09_num_native import find_num_bench
    from .native_ppl_parity import CONSTRAINED_ABS_TOL, CONSTRAINED_REL_TOL
    from .v09_pymc_jax import (
        V09_CASE_IDS,
        available_v09_backends,
        build_numpyro_model,
        build_pymc_model,
        get_v09_spec,
        verify_v09_constrained_parity,
    )

    targets = tuple(case_ids) if case_ids else V09_CASE_IDS
    bench = find_num_bench() if num_bench is None else (Path(num_bench) if Path(num_bench).is_file() else None)
    bindings = discover_numenomics_py_bindings(numenomics_py_path)

    backend_rows: list[BackendParityRow] = []
    importer_rows: list[ImporterCheckRow] = []
    evaluated_full_importers: list[str] = []

    if run_backends:
        backends = [b for b in available_v09_backends() if b != "scipy_ref"]
        if bench is not None and "num" not in backends:
            backends.insert(0, "num")
        for cid in targets:
            spec = get_v09_spec(cid)
            d = spec.load_data()
            for b in backends:
                try:
                    if b == "num":
                        from ._v09_num_native import verify_num_constrained_parity
                        from .v09_pymc_jax import reference_constrained_lp_grad

                        rec = verify_num_constrained_parity(
                            cid,
                            spec.num_file,
                            spec.param_specs,
                            d,
                            reference_constrained_lp_grad(cid, d),
                            reference_ppl="scipy_ref",
                            param_names=spec.param_names,
                            rel_tol=CONSTRAINED_REL_TOL,
                            abs_tol=CONSTRAINED_ABS_TOL,
                            num_bench=bench,
                        )
                    else:
                        rec = verify_v09_constrained_parity(
                            cid,
                            backends=(b,),
                            reference_backend="scipy_ref",
                            data=d,
                            rel_tol=CONSTRAINED_REL_TOL,
                            abs_tol=CONSTRAINED_ABS_TOL,
                        )[b]
                    backend_rows.append(
                        BackendParityRow(
                            corpus="v09_pymc_jax",
                            case_id=cid,
                            backend=b,
                            reference="scipy_ref",
                            passed=rec.passed,
                            status=rec.status,
                            max_lp_rel_err=rec.max_lp_rel_err,
                            max_grad_rel_err=rec.max_grad_rel_err,
                            n_points=rec.n_points,
                            tol=CONSTRAINED_REL_TOL,
                        )
                    )
                except Exception as exc:
                    backend_rows.append(
                        BackendParityRow(
                            corpus="v09_pymc_jax",
                            case_id=cid,
                            backend=b,
                            reference="scipy_ref",
                            passed=False,
                            status="error",
                            error=str(exc).splitlines()[0][:240],
                            tol=CONSTRAINED_REL_TOL,
                        )
                    )

    if not run_importers:
        return backend_rows, importer_rows, evaluated_full_importers

    can_probe = probe_fn is not None or (bench is not None and bench.is_file())
    wanted_importers = set(importers) if importers is not None else {"import-pymc", "import-numpyro"}

    # 1. import-pymc
    if (
        "import-pymc" in wanted_importers
        and can_probe
        and (import_pymc_fn is not None or (bindings is not None and _is_module_available("pymc") and _is_module_available("pytensor")))
    ):
        if case_ids is None:
            evaluated_full_importers.append("import-pymc")
        for cid in targets:
            t0 = time.perf_counter()
            try:
                if import_pymc_fn is not None:
                    num_src, extracted, pmap = import_pymc_fn(None, cid)
                else:
                    assert bindings is not None
                    pm_model = build_pymc_model(cid, constrained=False)
                    builder = bindings["from_pymc"](pm_model, name=cid)
                    num_src = bindings["export_num"](builder)
                    extracted = flatten_importer_extracted_data(getattr(builder, "extracted_data", None))
                    pmap = getattr(builder, "param_names_map", None)
            except (NotImplementedError, ValueError) as exc:
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-pymc",
                        corpus="v09_pymc_jax",
                        case_id=cid,
                        status="unsupported",
                        tol=tol,
                        error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}",
                        elapsed_s=time.perf_counter() - t0,
                    )
                )
                continue
            except Exception as exc:
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-pymc",
                        corpus="v09_pymc_jax",
                        case_id=cid,
                        status="error",
                        tol=tol,
                        error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}",
                        elapsed_s=time.perf_counter() - t0,
                    )
                )
                continue

            row = evaluate_imported_v09_num_parity(
                cid,
                "import-pymc",
                num_src,
                extracted,
                num_bench=bench,
                param_names_map=pmap,
                tol=tol,
                probe_fn=probe_fn,
            )
            importer_rows.append(row)

    # 2. import-numpyro
    if (
        "import-numpyro" in wanted_importers
        and can_probe
        and (import_numpyro_fn is not None or (bindings is not None and _is_module_available("jax") and _is_module_available("numpyro")))
    ):
        if case_ids is None:
            evaluated_full_importers.append("import-numpyro")
        unsup_cls = bindings["unsupported_numpyro_error"] if bindings is not None else NotImplementedError
        for cid in targets:
            t0 = time.perf_counter()
            try:
                if import_numpyro_fn is not None:
                    num_src, extracted, pmap = import_numpyro_fn(lambda: None, cid)
                else:
                    assert bindings is not None
                    np_model = build_numpyro_model(cid)
                    builder = bindings["from_numpyro"](np_model)
                    num_src = bindings["export_num"](builder)
                    extracted = flatten_importer_extracted_data(getattr(builder, "extracted_data", None))
                    pmap = getattr(builder, "param_names_map", None)
            except (unsup_cls, NotImplementedError) as exc:
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-numpyro",
                        corpus="v09_pymc_jax",
                        case_id=cid,
                        status="unsupported",
                        tol=tol,
                        error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}",
                        elapsed_s=time.perf_counter() - t0,
                    )
                )
                continue
            except Exception as exc:
                importer_rows.append(
                    ImporterCheckRow(
                        importer="import-numpyro",
                        corpus="v09_pymc_jax",
                        case_id=cid,
                        status="error",
                        tol=tol,
                        error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}",
                        elapsed_s=time.perf_counter() - t0,
                    )
                )
                continue

            row = evaluate_imported_v09_num_parity(
                cid,
                "import-numpyro",
                num_src,
                extracted,
                num_bench=bench,
                param_names_map=pmap,
                tol=tol,
                probe_fn=probe_fn,
            )
            importer_rows.append(row)

    return backend_rows, importer_rows, evaluated_full_importers


# ---------------------------------------------------------------------------
# High-level CI gate entrypoint
# ---------------------------------------------------------------------------


def run_parity_ci_gate(
    *,
    mode: Literal["offline", "live", "auto"] = "auto",
    include_stan: bool = True,
    include_v09: bool = True,
    use_bridgestan: bool = False,
    only: Sequence[str] | None = None,
    num_bench: Path | None = None,
    numenomics_py_path: Path | None = None,
    gaps_path: Path = EXPECTED_GAPS_PATH,
    receipts_path: Path = STAN_PARITY_RECEIPTS_PATH,
    tol: float = DEFAULT_PARITY_TOL,
) -> ImporterParityReport:
    """Run the full Cross-PPL & Importer Parity CI Gate and return a structured report."""
    doc, expected_gaps = load_expected_importer_gaps(gaps_path)
    tools = detect_available_tools(num_bench=num_bench, numenomics_py_path=numenomics_py_path)
    bench_path = Path(tools["num_bench"]) if tools["num_bench"] else None

    report = ImporterParityReport(
        mode=mode,
        available_tools=tools,
        expected_gaps=expected_gaps,
    )
    report.manifest_problems.extend(validate_expected_importer_gaps(doc, expected_gaps))

    full_importers: list[str] = []

    if include_stan:
        r_probs, r_backend, r_imp = verify_stan_receipts_integrity(
            receipts_path=receipts_path,
            expected_gaps=expected_gaps,
            tol=tol,
        )
        report.receipt_problems.extend(r_probs)

        run_live_stan = mode == "live" or (mode == "auto" and bench_path is not None)
        if run_live_stan:
            if bench_path is None:
                report.receipt_problems.append("live Stan parity requested but `num_bench` binary was not found")
            else:
                live_b, live_i = run_stan_corpus_parity(
                    num_bench=bench_path,
                    only=only,
                    use_bridgestan=use_bridgestan and bool(tools["bridgestan"]),
                    tol=tol,
                )
                report.backend_rows.extend(live_b if live_b else r_backend)
                report.importer_rows.extend(live_i)
                if not only:
                    full_importers.append("import-stan")
        else:
            report.backend_rows.extend(r_backend)
            report.importer_rows.extend(r_imp)
            if not only:
                full_importers.append("import-stan")

    if include_v09:
        v09_only: list[str] | None = None
        if only:
            from .v09_pymc_jax import V09_CASE_IDS

            v09_only = [c for c in only if c in V09_CASE_IDS]
        if not only or v09_only:
            report.backend_rows.extend(verify_v09_offline_integrity(case_ids=v09_only))
            run_live_v09 = mode == "live" or (
                mode == "auto"
                and (
                    bench_path is not None
                    or bool(tools["jax"])
                    or bool(tools["pymc"])
                )
            )
            if run_live_v09:
                v_b, v_i, v_full = run_v09_cross_ppl_and_importer_parity(
                    case_ids=v09_only,
                    num_bench=bench_path,
                    numenomics_py_path=numenomics_py_path,
                    run_backends=True,
                    run_importers=True,
                    tol=tol,
                )
                report.backend_rows.extend(v_b)
                report.importer_rows.extend(v_i)
                full_importers.extend(v_full)

    report.ratchet_violations.extend(
        evaluate_importer_ratchet(
            report.importer_rows,
            expected_gaps,
            full_corpus_importers=full_importers,
        )
    )
    return report


__all__ = [
    "DEFAULT_PARITY_TOL",
    "EXPECTED_GAPS_PATH",
    "EXPECTED_GAPS_SCHEMA",
    "PARITY_REPORT_SCHEMA",
    "STAN_PARITY_RECEIPTS_PATH",
    "VALID_CORPORA",
    "VALID_IMPORTERS",
    "BackendParityRow",
    "CheckStatus",
    "CorpusName",
    "ExpectedImporterGap",
    "ImporterCheckRow",
    "ImporterName",
    "ImporterParityReport",
    "RatchetViolation",
    "detect_available_tools",
    "discover_numenomics_py_bindings",
    "evaluate_imported_v09_num_parity",
    "evaluate_importer_ratchet",
    "flatten_importer_extracted_data",
    "load_expected_importer_gaps",
    "run_parity_ci_gate",
    "run_stan_corpus_parity",
    "run_v09_cross_ppl_and_importer_parity",
    "validate_expected_importer_gaps",
    "verify_stan_receipts_integrity",
    "verify_v09_offline_integrity",
]
