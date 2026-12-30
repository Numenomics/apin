"""Track 1 (End-to-End Native Idiomatic PPLs) 32-point constrained-space parity receipt helper.

In Track 1 (`.num`, PyMC+nutpie, NumPyro, BlackJAX), each framework uses its own idiomatic
unconstrained bijectors, so unconstrained Jacobians are not directly comparable coordinate-wise.
Every idiomatic PPL implementation of the same Bayesian model must instead match the reference
joint log-density and gradient in **constrained parameter space** on at least 32 pairwise-distinct
deterministic interior points:

    |(lp_cand(theta) - c) - lp_ref(theta)| <= abs_tol + rel_tol * |lp_ref(theta)|
    |grad_cand_j(theta) - grad_ref_j(theta)| <= abs_tol + rel_tol * |grad_ref_j(theta)|  (all j)

with default tolerances `rel_tol = 1e-9` and `abs_tol = 1e-10`, where `c` is a single additive
normalizing/truncation constant shared across all points (zero when `allow_constant_offset=False`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

NATIVE_PPL_TRACK = "track1_native_idiomatic_ppl"
NATIVE_PPL_BACKENDS: tuple[str, ...] = ("num", "pymc_nutpie", "numpyro", "blackjax")
CONSTRAINED_PARITY_POINTS = 32
CONSTRAINED_REL_TOL = 1e-9
CONSTRAINED_ABS_TOL = 1e-10
CONSTRAINED_PARITY_SCHEMA = "apin.constrained_parity_receipts.v1"

ConstrainedLpGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]
ParityStatus = Literal["pass_exact", "pass_up_to_constant_offset", "mismatch"]
ParamDomain = Literal[
    "real",
    "positive",
    "lower",
    "upper",
    "interval",
    "simplex",
    "ordered",
    "cholesky_corr",
]


class ConstrainedParityError(RuntimeError):
    """Raised when a native idiomatic PPL fails the 32-point constrained-space parity gate."""


@dataclass(frozen=True)
class ConstrainedParamSpec:
    """Domain specification for generating strictly interior constrained-space probe coordinates.

    For `"cholesky_corr"`, `size` is the correlation matrix order `K >= 2`; `unconstrained_size`
    is `K * (K - 1) // 2` and `constrain()` returns the flattened row-major `K * K` lower-triangular
    unit-row-norm Cholesky correlation factor `L` (`L_{ii} > 0`, `||L_{i,:}||_2 = 1`, `L_{ij} = 0`
    for `j > i`, SPD `L L^T` with unit diagonal).
    """

    name: str
    domain: ParamDomain = "real"
    size: int = 1
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        if int(self.size) < 1:
            raise ValueError(f"{self.name}: size must be >= 1, got {self.size}")
        if self.domain in ("simplex", "ordered", "cholesky_corr") and int(self.size) < 2:
            raise ValueError(f"{self.name}: {self.domain} requires size >= 2, got {self.size}")
        if self.domain == "lower" and self.lower is None:
            raise ValueError(f"{self.name}: lower domain requires `lower` bound")
        if self.domain == "upper" and self.upper is None:
            raise ValueError(f"{self.name}: upper domain requires `upper` bound")
        if self.domain == "interval":
            if self.lower is None or self.upper is None or not (self.lower < self.upper):
                raise ValueError(f"{self.name}: interval domain requires finite lower < upper")

    @property
    def unconstrained_size(self) -> int:
        if self.domain == "simplex":
            return int(self.size) - 1
        if self.domain == "cholesky_corr":
            k = int(self.size)
            return k * (k - 1) // 2
        return int(self.size)

    @property
    def constrained_size(self) -> int:
        if self.domain == "cholesky_corr":
            k = int(self.size)
            return k * k
        return int(self.size)

    def constrain(self, u: np.ndarray) -> np.ndarray:
        """Map an unconstrained slice `u` to a strictly interior constrained vector."""
        u = np.asarray(u, dtype=np.float64).reshape(-1)
        if u.shape[0] != self.unconstrained_size:
            raise ValueError(
                f"{self.name}: expected {self.unconstrained_size} unconstrained values, got {u.shape[0]}"
            )
        if self.domain == "real":
            return u.copy()
        if self.domain == "positive":
            return np.exp(u)
        if self.domain == "lower":
            assert self.lower is not None
            return float(self.lower) + np.exp(u)
        if self.domain == "upper":
            assert self.upper is not None
            return float(self.upper) - np.exp(u)
        if self.domain == "interval":
            assert self.lower is not None and self.upper is not None
            sig = 1.0 / (1.0 + np.exp(-np.clip(u, -40.0, 40.0)))
            return float(self.lower) + (float(self.upper) - float(self.lower)) * sig
        if self.domain == "simplex":
            logits = np.concatenate([u, np.zeros(1, dtype=np.float64)])
            logits = logits - float(np.max(logits))
            ex = np.exp(logits)
            return ex / float(np.sum(ex))
        if self.domain == "ordered":
            out = np.empty(int(self.size), dtype=np.float64)
            out[0] = u[0]
            if int(self.size) > 1:
                out[1:] = u[0] + np.cumsum(np.exp(u[1:]))
            return out
        if self.domain == "cholesky_corr":
            k = int(self.size)
            mat = np.zeros((k, k), dtype=np.float64)
            mat[0, 0] = 1.0
            pos = 0
            for i in range(1, k):
                rem = 1.0
                for j in range(i):
                    x = float(u[pos])
                    pos += 1
                    h = math.hypot(1.0, x)
                    z = x / h
                    s = 1.0 / h
                    mat[i, j] = z * rem
                    rem *= s
                mat[i, i] = rem
            return mat.reshape(-1)
        raise ValueError(f"unsupported parameter domain {self.domain!r}")


def _unconstrained_probes(
    dim: int,
    *,
    n_points: int = CONSTRAINED_PARITY_POINTS,
    seed: int = 0,
    scale: float = 0.5,
    center: np.ndarray | None = None,
) -> np.ndarray:
    n = int(n_points)
    d = int(dim)
    if n < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    if d < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xC0457A1D]))
    g = rng.standard_normal((n, d))
    half = n // 2
    if d == 1:
        # In 1D a sphere shell collapses to {+/-r}; use deterministic stratified outer-tail
        # probes so all `n_points` remain strictly pairwise distinct.
        n_tail = n - half
        if n_tail > 0:
            radii = np.linspace(1.0, 2.5, n_tail, dtype=np.float64)
            signs = np.where((np.arange(n_tail) % 2) == 0, 1.0, -1.0)
            g[half:, 0] = signs * radii
    elif half < n:
        norms = np.linalg.norm(g[half:], axis=1, keepdims=True) / math.sqrt(d)
        g[half:] *= 1.5 / np.maximum(norms, 1e-12)
    g *= float(scale)
    if center is not None:
        c = np.asarray(center, dtype=np.float64).reshape(d)
        g = g + c[None, :]
    return np.asarray(g, dtype=np.float64)


def constrained_parity_points(
    target: int | Sequence[ConstrainedParamSpec],
    *,
    n_points: int = CONSTRAINED_PARITY_POINTS,
    seed: int = 0,
    scale: float = 0.5,
    center: np.ndarray | None = None,
    constrain_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Generate `n_points` (default 32) deterministic interior constrained-space probes.

    `target` may be either an integer dimension (optionally paired with `constrain_fn`) or a
    sequence of `ConstrainedParamSpec` entries describing each parameter's constrained domain.
    """
    if isinstance(target, int):
        u_pts = _unconstrained_probes(target, n_points=n_points, seed=seed, scale=scale, center=center)
        if constrain_fn is None:
            return u_pts
        return np.stack([np.asarray(constrain_fn(u), dtype=np.float64).reshape(-1) for u in u_pts], axis=0)

    specs = tuple(target)
    if not specs:
        raise ValueError("constrained_parity_points requires at least one ConstrainedParamSpec")
    u_dim = sum(s.unconstrained_size for s in specs)
    u_pts = _unconstrained_probes(u_dim, n_points=n_points, seed=seed, scale=scale, center=center)
    if constrain_fn is not None:
        return np.stack([np.asarray(constrain_fn(u), dtype=np.float64).reshape(-1) for u in u_pts], axis=0)

    rows: list[np.ndarray] = []
    for u in u_pts:
        chunks: list[np.ndarray] = []
        offset = 0
        for s in specs:
            k = s.unconstrained_size
            chunks.append(s.constrain(u[offset : offset + k]))
            offset += k
        rows.append(np.concatenate(chunks))
    return np.stack(rows, axis=0)


@dataclass(frozen=True)
class ConstrainedParityReceipt:
    """Auditable 32-point constrained-space log-density and gradient parity receipt."""

    case_id: str
    reference_ppl: str
    candidate_ppl: str
    n_points: int
    seed: int
    rel_tol: float
    abs_tol: float
    allow_constant_offset: bool
    lp_offset_nats: float
    lp_offset_spread: float
    max_lp_abs_err: float
    max_lp_rel_err: float
    raw_max_lp_abs_err: float
    raw_max_lp_rel_err: float
    max_grad_abs_err: float
    max_grad_rel_err: float
    status: ParityStatus
    passed: bool
    param_names: tuple[str, ...] = ()
    track: str = NATIVE_PPL_TRACK
    coordinate_space: str = "constrained"
    reference_sha256: str | None = None
    candidate_sha256: str | None = None
    data_sha256: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "coordinate_space": self.coordinate_space,
            "case_id": self.case_id,
            "reference_ppl": self.reference_ppl,
            "candidate_ppl": self.candidate_ppl,
            "param_names": list(self.param_names),
            "n_points": int(self.n_points),
            "seed": int(self.seed),
            "rel_tol": float(self.rel_tol),
            "abs_tol": float(self.abs_tol),
            "allow_constant_offset": bool(self.allow_constant_offset),
            "lp_offset_nats": float(self.lp_offset_nats),
            "lp_offset_spread": float(self.lp_offset_spread),
            "max_lp_abs_err": float(self.max_lp_abs_err),
            "max_lp_rel_err": float(self.max_lp_rel_err),
            "raw_max_lp_abs_err": float(self.raw_max_lp_abs_err),
            "raw_max_lp_rel_err": float(self.raw_max_lp_rel_err),
            "max_grad_abs_err": float(self.max_grad_abs_err),
            "max_grad_rel_err": float(self.max_grad_rel_err),
            "status": self.status,
            "passed": bool(self.passed),
            "reference_sha256": self.reference_sha256,
            "candidate_sha256": self.candidate_sha256,
            "data_sha256": self.data_sha256,
        }

    @classmethod
    def from_json(cls, doc: Mapping[str, Any]) -> ConstrainedParityReceipt:
        return cls(
            case_id=str(doc["case_id"]),
            reference_ppl=str(doc["reference_ppl"]),
            candidate_ppl=str(doc["candidate_ppl"]),
            n_points=int(doc["n_points"]),
            seed=int(doc.get("seed", 0)),
            rel_tol=float(doc["rel_tol"]),
            abs_tol=float(doc["abs_tol"]),
            allow_constant_offset=bool(doc.get("allow_constant_offset", True)),
            lp_offset_nats=float(doc["lp_offset_nats"]),
            lp_offset_spread=float(doc["lp_offset_spread"]),
            max_lp_abs_err=float(doc["max_lp_abs_err"]),
            max_lp_rel_err=float(doc["max_lp_rel_err"]),
            raw_max_lp_abs_err=float(doc["raw_max_lp_abs_err"]),
            raw_max_lp_rel_err=float(doc["raw_max_lp_rel_err"]),
            max_grad_abs_err=float(doc["max_grad_abs_err"]),
            max_grad_rel_err=float(doc["max_grad_rel_err"]),
            status=doc["status"],
            passed=bool(doc["passed"]),
            param_names=tuple(str(n) for n in doc.get("param_names", ())),
            track=str(doc.get("track", NATIVE_PPL_TRACK)),
            coordinate_space=str(doc.get("coordinate_space", "constrained")),
            reference_sha256=doc.get("reference_sha256"),
            candidate_sha256=doc.get("candidate_sha256"),
            data_sha256=doc.get("data_sha256"),
        )


def _within_tol(err: float, ref_scale: float, *, rel_tol: float, abs_tol: float) -> bool:
    if not (math.isfinite(err) and math.isfinite(ref_scale)):
        return False
    return err <= float(abs_tol) + float(rel_tol) * abs(float(ref_scale))


def _assert_distinct_points(pts: np.ndarray, *, dup_tol: float = 1e-12) -> None:
    """Reject duplicate or near-duplicate probe points so all parity probes carry independent signal."""
    n = int(pts.shape[0])
    if n <= 1:
        return
    if n <= 512:
        pair_linf = np.max(np.abs(pts[:, None, :] - pts[None, :, :]), axis=2)
        np.fill_diagonal(pair_linf, math.inf)
        if float(np.min(pair_linf)) <= dup_tol:
            raise ValueError("constrained parity points must be pairwise distinct (duplicate probes detected)")
    else:
        rounded = np.round(pts / max(dup_tol, 1e-15))
        if np.unique(rounded, axis=0).shape[0] != n:
            raise ValueError("constrained parity points must be pairwise distinct (duplicate probes detected)")


def check_constrained_parity(
    case_id: str,
    reference: ConstrainedLpGrad,
    candidate: ConstrainedLpGrad,
    points: np.ndarray,
    *,
    reference_ppl: str = "reference",
    candidate_ppl: str = "candidate",
    param_names: Sequence[str] = (),
    rel_tol: float = CONSTRAINED_REL_TOL,
    abs_tol: float = CONSTRAINED_ABS_TOL,
    allow_constant_offset: bool = True,
    min_points: int = CONSTRAINED_PARITY_POINTS,
    seed: int = 0,
    reference_sha256: str | None = None,
    candidate_sha256: str | None = None,
    data_sha256: str | None = None,
) -> ConstrainedParityReceipt:
    """Verify constrained-space log-density + componentwise gradient parity across >=32 distinct points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 1:
        raise ValueError(f"points must be a 2D array (n_points, dim), got shape {pts.shape}")
    n = int(pts.shape[0])
    if int(min_points) < CONSTRAINED_PARITY_POINTS:
        raise ValueError(
            f"min_points must be >= {CONSTRAINED_PARITY_POINTS}, got {min_points}"
        )
    min_n = int(min_points)
    if n < min_n:
        raise ValueError(f"constrained parity requires at least {min_n} points, got {n}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("constrained parity points must all be finite")
    _assert_distinct_points(pts)
    if rel_tol < 0.0 or abs_tol < 0.0 or not (math.isfinite(rel_tol) and math.isfinite(abs_tol)):
        raise ValueError(f"tolerances must be non-negative finite floats, got rel={rel_tol}, abs={abs_tol}")

    names = tuple(str(p) for p in param_names)
    if names and len(names) != pts.shape[1]:
        raise ValueError(f"param_names length {len(names)} != points dim {pts.shape[1]}")

    def _fail_receipt() -> ConstrainedParityReceipt:
        return ConstrainedParityReceipt(
            case_id=str(case_id),
            reference_ppl=str(reference_ppl),
            candidate_ppl=str(candidate_ppl),
            n_points=n,
            seed=int(seed),
            rel_tol=float(rel_tol),
            abs_tol=float(abs_tol),
            allow_constant_offset=bool(allow_constant_offset),
            lp_offset_nats=math.nan,
            lp_offset_spread=math.inf,
            max_lp_abs_err=math.inf,
            max_lp_rel_err=math.inf,
            raw_max_lp_abs_err=math.inf,
            raw_max_lp_rel_err=math.inf,
            max_grad_abs_err=math.inf,
            max_grad_rel_err=math.inf,
            status="mismatch",
            passed=False,
            param_names=names,
            reference_sha256=reference_sha256,
            candidate_sha256=candidate_sha256,
            data_sha256=data_sha256,
        )

    lp_refs = np.empty(n, dtype=np.float64)
    diffs = np.empty(n, dtype=np.float64)
    raw_lp_ok = True
    grad_ok = True
    raw_max_lp_abs = 0.0
    raw_max_lp_rel = 0.0
    max_grad_abs = 0.0
    max_grad_rel = 0.0

    for i, theta in enumerate(pts):
        lp_r_raw, g_r_raw = reference(theta)
        lp_c_raw, g_c_raw = candidate(theta)
        lp_r = float(lp_r_raw)
        lp_c = float(lp_c_raw)
        g_r = np.asarray(g_r_raw, dtype=np.float64).reshape(-1)
        g_c = np.asarray(g_c_raw, dtype=np.float64).reshape(-1)
        if (
            not (math.isfinite(lp_r) and math.isfinite(lp_c))
            or g_r.shape != (pts.shape[1],)
            or g_c.shape != (pts.shape[1],)
            or not (np.all(np.isfinite(g_r)) and np.all(np.isfinite(g_c)))
        ):
            return _fail_receipt()

        lp_refs[i] = lp_r
        diff = lp_c - lp_r
        diffs[i] = diff

        raw_abs = abs(diff)
        raw_rel = raw_abs / max(1.0, abs(lp_r))
        raw_max_lp_abs = max(raw_max_lp_abs, raw_abs)
        raw_max_lp_rel = max(raw_max_lp_rel, raw_rel)
        if not _within_tol(raw_abs, abs(lp_r), rel_tol=rel_tol, abs_tol=abs_tol):
            raw_lp_ok = False

        g_diff = np.abs(g_c - g_r)
        g_abs = float(np.max(g_diff))
        g_rel = float(np.max(g_diff / np.maximum(1.0, np.abs(g_r))))
        max_grad_abs = max(max_grad_abs, g_abs)
        max_grad_rel = max(max_grad_rel, g_rel)
        if not bool(np.all(g_diff <= float(abs_tol) + float(rel_tol) * np.abs(g_r))):
            grad_ok = False

    offset = float(np.median(diffs))
    spread = float(np.max(diffs) - np.min(diffs))

    adj_lp_ok = True
    adj_max_lp_abs = 0.0
    adj_max_lp_rel = 0.0
    for i in range(n):
        adj_abs = abs(float(diffs[i]) - offset)
        adj_rel = adj_abs / max(1.0, abs(float(lp_refs[i])))
        adj_max_lp_abs = max(adj_max_lp_abs, adj_abs)
        adj_max_lp_rel = max(adj_max_lp_rel, adj_rel)
        if not _within_tol(adj_abs, abs(float(lp_refs[i])), rel_tol=rel_tol, abs_tol=abs_tol):
            adj_lp_ok = False

    if raw_lp_ok and grad_ok:
        status: ParityStatus = "pass_exact"
        passed = True
        reported_offset = 0.0
        max_lp_abs = raw_max_lp_abs
        max_lp_rel = raw_max_lp_rel
    elif allow_constant_offset and adj_lp_ok and grad_ok:
        status = "pass_up_to_constant_offset"
        passed = True
        reported_offset = offset
        max_lp_abs = adj_max_lp_abs
        max_lp_rel = adj_max_lp_rel
    else:
        status = "mismatch"
        passed = False
        if allow_constant_offset:
            reported_offset = offset
            max_lp_abs = adj_max_lp_abs
            max_lp_rel = adj_max_lp_rel
        else:
            reported_offset = 0.0
            max_lp_abs = raw_max_lp_abs
            max_lp_rel = raw_max_lp_rel

    return ConstrainedParityReceipt(
        case_id=str(case_id),
        reference_ppl=str(reference_ppl),
        candidate_ppl=str(candidate_ppl),
        n_points=n,
        seed=int(seed),
        rel_tol=float(rel_tol),
        abs_tol=float(abs_tol),
        allow_constant_offset=bool(allow_constant_offset),
        lp_offset_nats=reported_offset,
        lp_offset_spread=spread,
        max_lp_abs_err=max_lp_abs,
        max_lp_rel_err=max_lp_rel,
        raw_max_lp_abs_err=raw_max_lp_abs,
        raw_max_lp_rel_err=raw_max_lp_rel,
        max_grad_abs_err=max_grad_abs,
        max_grad_rel_err=max_grad_rel,
        status=status,
        passed=passed,
        param_names=names,
        reference_sha256=reference_sha256,
        candidate_sha256=candidate_sha256,
        data_sha256=data_sha256,
    )


def require_constrained_parity(
    case_id: str,
    reference: ConstrainedLpGrad,
    candidate: ConstrainedLpGrad,
    points: np.ndarray,
    **kwargs: Any,
) -> ConstrainedParityReceipt:
    """Gate two native PPL implementations on constrained-space parity; raise on mismatch."""
    receipt = check_constrained_parity(case_id, reference, candidate, points, **kwargs)
    if not receipt.passed:
        raise ConstrainedParityError(
            f"{receipt.case_id} ({receipt.candidate_ppl} vs {receipt.reference_ppl}) constrained parity "
            f"failed on {receipt.n_points} points: lp_abs={receipt.max_lp_abs_err:.3e}, "
            f"lp_rel={receipt.max_lp_rel_err:.3e}, grad_abs={receipt.max_grad_abs_err:.3e}, "
            f"grad_rel={receipt.max_grad_rel_err:.3e} (rel_tol={receipt.rel_tol:.0e}, abs_tol={receipt.abs_tol:.0e})"
        )
    return receipt


def dump_constrained_parity_receipts(
    receipts: Sequence[ConstrainedParityReceipt],
    path: str | Path,
    *,
    split_id: str | None = None,
) -> dict[str, Any]:
    """Write Track 1 constrained-space parity receipts to a canonical JSON manifest."""
    doc: dict[str, Any] = {
        "schema": CONSTRAINED_PARITY_SCHEMA,
        "track": NATIVE_PPL_TRACK,
        "split_id": split_id,
        "n_receipts": len(receipts),
        "n_passed": sum(1 for r in receipts if r.passed),
        "all_passed": all(r.passed for r in receipts),
        "receipts": [r.to_json() for r in receipts],
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def load_constrained_parity_receipts(path: str | Path) -> tuple[dict[str, Any], list[ConstrainedParityReceipt]]:
    """Read and validate a Track 1 constrained-space parity receipts manifest."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != CONSTRAINED_PARITY_SCHEMA:
        raise ValueError(f"unsupported constrained parity schema {doc.get('schema')!r}")
    receipts = [ConstrainedParityReceipt.from_json(r) for r in doc.get("receipts", ())]
    return doc, receipts


__all__ = [
    "CONSTRAINED_ABS_TOL",
    "CONSTRAINED_PARITY_POINTS",
    "CONSTRAINED_PARITY_SCHEMA",
    "CONSTRAINED_REL_TOL",
    "NATIVE_PPL_BACKENDS",
    "NATIVE_PPL_TRACK",
    "ConstrainedLpGrad",
    "ConstrainedParamSpec",
    "ConstrainedParityError",
    "ConstrainedParityReceipt",
    "ParamDomain",
    "ParityStatus",
    "check_constrained_parity",
    "constrained_parity_points",
    "dump_constrained_parity_receipts",
    "load_constrained_parity_receipts",
    "require_constrained_parity",
]
