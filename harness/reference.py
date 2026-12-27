"""Reference posteriors for apin v3: summary loader, split-half certification, and builder.

A reference is a JSON file `models/reference/<model>.json` with split-half estimates
under `models/reference/halves/<model>.json`.

`summarise(draws, ...)` builds a Reference from `(draws, chains)` arrays using
Vehtari et al. (2021) split-chain FFT MCSE; `from_posteriordb(model)` summarises
posteriordb reference draws (plus BridgeStan `lp__`); `write(ref)` persists both
JSON files under `models/reference/`.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .models import ROOT, Model

REF_DIR = ROOT / "models" / "reference"
PDB = ROOT / "upstream" / "posteriordb" / "posterior_database"
FUNCTIONS = ("mean", "square", "below_q05", "below_q95")
SERIES_STATS = (
    "loc",
    "scale",
    "m1",
    "sd1",
    "mcse1",
    "m2",
    "sd2",
    "mcse2",
    "q05",
    "q95",
    "p05",
    "p95",
    "mcse_p05",
    "mcse_p95",
)
MAX_BYTES = 1_000_000
LP = "lp__"
LP_CONVENTION = "BridgeStan log_density(propto=True, jacobian=True) on the benchmark model, as CmdStan's lp__"
EXACT = 1e-6
SPLIT_Z = 5.0

# Parameters omitted by posteriordb draws that BridgeStan needs to evaluate lp__.
DERIVED = {
    "eight_schools_noncentered": lambda d: {
        f"theta_trans.{k}": (d[f"theta.{k}"] - d["mu"]) / d["tau"] for k in range(1, 9)
    },
}


def _round(v, digits: int = 7) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    return np.array([float(f"{x:.{digits}g}") for x in a.ravel().tolist()], dtype=float).reshape(a.shape)


def _nextn(n: int) -> int:
    k = n
    while True:
        r = k
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return k
        k += 1


def _split_chains(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    if n <= 1:
        return x
    half = n / 2
    return np.concatenate([x[: math.floor(half)], x[math.ceil(half + 1) - 1 :]], axis=1)


def _autocovariance(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    varx = np.var(x, axis=0, ddof=1)
    m = _nextn(n)
    yc = np.zeros((2 * m, x.shape[1]))
    yc[:n] = x - x.mean(axis=0)
    ac = np.fft.ifft(np.abs(np.fft.fft(yc, axis=0)) ** 2, axis=0).real[:n]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ac / ac[0] * varx * (n - 1) / n
    out[:, varx == 0] = 0.0
    return out


def _ess_split(x: np.ndarray) -> float:
    """Split-chain Geyer initial-positive-sequence ESS (Vehtari et al. 2021)."""
    x = np.asarray(x, dtype=float)
    if (not np.all(np.isfinite(x))) or abs(np.max(x) - np.min(x)) < np.finfo(float).eps:
        return math.nan
    s = _split_chains(x)
    niter, nchains = s.shape
    if niter < 3:
        return math.nan
    acov = _autocovariance(s)
    am = np.concatenate([[math.nan], acov.mean(axis=1)])
    mean_var = am[1] * niter / (niter - 1)
    var_plus = mean_var * (niter - 1) / niter
    if nchains > 1:
        var_plus += np.var(s.mean(axis=0), ddof=1)
    rho = np.zeros(niter + 3)
    t = 0
    rho_even = 1.0
    rho[1] = rho_even
    rho_odd = 1 - (mean_var - am[2]) / var_plus
    rho[2] = rho_odd
    while t < niter - 5 and not math.isnan(rho_even + rho_odd) and rho_even + rho_odd > 0:
        t += 2
        rho_even = 1 - (mean_var - am[t + 1]) / var_plus
        rho_odd = 1 - (mean_var - am[t + 2]) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
    max_t = t
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    t = 0
    while t <= max_t - 4:
        t += 2
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2
            rho[t + 2] = rho[t + 1]
    ess = nchains * niter
    head = rho[1] if max_t == 0 else rho[1 : max_t + 1].sum()
    tau = max(-1 + 2 * head + rho[max_t + 1], 1 / math.log10(ess))
    return float(ess / tau)


def _mcse(f: np.ndarray) -> float:
    if np.ptp(f) == 0:
        return 0.0
    e = _ess_split(f)
    return float(np.std(f, ddof=1) / math.sqrt(e)) if math.isfinite(e) and e > 0 else math.nan


@dataclass
class Reference:
    model: str
    source: str
    names: list[str]
    loc: np.ndarray
    scale: np.ndarray
    directions: np.ndarray
    series: list[str]
    stats: dict[str, np.ndarray]
    constants: dict[str, float] = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    halves: dict = field(default_factory=dict)

    @property
    def has_lp(self) -> bool:
        return LP in self.series

    def standardise(self, draws: dict[str, np.ndarray]) -> np.ndarray:
        """The series of a run: (len(series), draws, chains)."""
        z = np.stack([
            (np.asarray(draws[n], dtype=float) - self.loc[i]) / self.scale[i]
            for i, n in enumerate(self.names)
        ])
        rows = [z]
        if len(self.directions):
            raw = np.einsum("kd,dnc->knc", self.directions, z)
            k = len(self.names)
            rows.append(
                (raw - self.stats["loc"][k : k + len(raw), None, None])
                / self.stats["scale"][k : k + len(raw), None, None]
            )
        if self.has_lp:
            rows.append(((np.asarray(draws[LP], dtype=float) - self.stats["loc"][-1]) / self.stats["scale"][-1])[None])
        return np.concatenate(rows)

    def targets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference mean, SD and MCSE of every function: three (len(series), len(FUNCTIONS)) arrays."""
        st = self.stats
        mean = np.column_stack([st["m1"], st["m2"], st["p05"], st["p95"]])
        sd = np.column_stack([
            st["sd1"],
            st["sd2"],
            np.sqrt(st["p05"] * (1 - st["p05"])),
            np.sqrt(st["p95"] * (1 - st["p95"])),
        ])
        mcse = np.column_stack([st["mcse1"], st["mcse2"], st["mcse_p05"], st["mcse_p95"]])
        return mean, sd, mcse

    def functions(self, s: np.ndarray, i: int) -> list[np.ndarray]:
        return [s, s * s, (s <= self.stats["q05"][i]).astype(float), (s <= self.stats["q95"][i]).astype(float)]

    def to_json(self) -> str:
        def r(v, digits: int = 7) -> list[float]:
            return [float(x) for x in _round(v, digits).ravel()]

        return json.dumps(
            {
                "model": self.model,
                "source": self.source,
                "meta": self.meta,
                "names": self.names,
                "constants": self.constants,
                "calibration": self.calibration,
                "series": self.series,
                "loc": r(self.loc),
                "scale": r(self.scale),
                "directions": [r(u, 4) for u in self.directions],
                **{k: r(self.stats[k]) for k in SERIES_STATS},
            },
            separators=(",", ":"),
        )

    def halves_json(self) -> str:
        return json.dumps(
            {
                k: [[[float(x) for x in row] for row in _round(h, 4)] for h in self.halves[k]]
                for k in ("mean", "mcse")
            },
            separators=(",", ":"),
        )


def _directions(z: np.ndarray) -> np.ndarray:
    d = len(z)
    if d < 2:
        return np.zeros((0, d))
    flat = z.reshape(d, -1)
    _, vec = np.linalg.eigh(np.corrcoef(flat))
    k = d if d <= 20 else (10 if d <= 500 else 4)
    pick = list(range(d)) if k == d else list(range(k)) + list(range(d - k, d))
    u = vec[:, pick[::-1]].T
    u *= np.sign(u[np.arange(len(u)), np.abs(u).argmax(axis=1)])[:, None]
    return _round(u, 4)


def _halves(n_chains: int, n_draws: int) -> tuple[slice, slice, int]:
    if n_chains >= 2:
        h = n_chains // 2
        return slice(0, h), slice(h, None), 2
    h = n_draws // 2
    return slice(0, h), slice(h, None), 1


def _direction_and_eval_splits(n_chains: int, n_draws: int) -> tuple[slice, slice, slice, int]:
    """Split `(dir_slice, first_half, second_half, axis)`.

    When `n_chains >= 12`, reserve a disjoint pilot slice of chains for estimating the PCA
    correlation directions so both evaluation halves (`first_half`, `second_half`) are strictly
    out-of-sample with respect to `directions`. This eliminates Marchenko-Pastur in-sample
    eigenvalue inflation on high-dimensional models (e.g. D=175 radon, D=3845 bym2).
    """
    if n_chains >= 12:
        n_pilot = max(2, (n_chains // 5) & ~1)
        rem = n_chains - n_pilot
        h = rem // 2
        return slice(0, n_pilot), slice(n_pilot, n_pilot + h), slice(n_pilot + h, n_pilot + 2 * h), 2
    first, second, axis = _halves(n_chains, n_draws)
    return first, first, second, axis


def _series_stats(s: np.ndarray, loc: float, scale: float) -> dict[str, float]:
    q05, q95 = (float(v) for v in _round(np.quantile(s, [0.05, 0.95])))
    out = {"loc": loc, "scale": scale}
    for tag, f in (("1", s), ("2", s * s)):
        out["m" + tag] = float(f.mean())
        out["sd" + tag] = float(f.std(ddof=1))
        out["mcse" + tag] = _mcse(f)
    for tag, q in (("05", q05), ("95", q95)):
        ind = (s <= q).astype(float)
        out["p" + tag] = float(ind.mean())
        out["mcse_p" + tag] = _mcse(ind)
    out["q05"], out["q95"] = q05, q95
    return out


def _estimates(s: np.ndarray, q05: float, q95: float) -> tuple[list[float], list[float]]:
    fs = [s, s * s, (s <= q05).astype(float), (s <= q95).astype(float)]
    return [float(f.mean()) for f in fs], [_mcse(f) for f in fs]


def _calibration(ref: Reference, draws: dict[str, np.ndarray], lp: np.ndarray | None, most: int = 2000) -> dict:
    full = {**{n: draws[n] for n in ref.names}, **({LP: lp} if lp is not None else {})}
    s = ref.standardise(full)
    flat = s.reshape(len(s), -1)
    keep = np.unique(np.linspace(0, flat.shape[1] - 1, min(most, flat.shape[1])).astype(int))
    flat = flat[:, keep]
    _, sd, _ = ref.targets()
    cols = []
    for i in range(len(flat)):
        for j, f in enumerate(ref.functions(flat[i], i)):
            if sd[i, j] > 0 and np.ptp(f) > 0:
                cols.append(((f - f.mean()) / f.std()).astype(np.float32))
    fmat = np.array(cols).T
    g = (fmat @ fmat.T).astype(float)
    n = len(g)
    tr = float(((g * g).sum() - (np.diag(g) ** 2).sum()) / (n * (n - 1)))
    return {"functions": int(fmat.shape[1]), "trC2": float(f"{tr:.6g}")}


def summarise(
    draws: dict[str, np.ndarray],
    lp: np.ndarray | None = None,
    model: str = "",
    source: str = "",
    meta: dict | None = None,
) -> Reference:
    """Build a Reference summary + split-half diagnostics from `(draws, chains)` arrays."""
    names, constants = [], {}
    for name, x in draws.items():
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"reference draws of {name} are not all finite")
        if np.ptp(x) == 0:
            constants[name] = float(x.flat[0])
        else:
            names.append(name)
    x = np.stack([np.asarray(draws[n], dtype=float) for n in names])
    loc = _round(x.mean(axis=(1, 2)))
    scale = _round(x.std(axis=(1, 2), ddof=1))
    z = (x - loc[:, None, None]) / scale[:, None, None]
    dir_slice, first, second, axis = _direction_and_eval_splits(z.shape[2], z.shape[1])
    pick = (lambda a, h: a[:, :, h]) if axis == 2 else (lambda a, h: a[:, h, :])
    directions = _directions(pick(z, dir_slice))
    rows, halves = [], []
    for i in range(len(names)):
        rows.append(_series_stats(z[i], float(loc[i]), float(scale[i])))
        halves.append((pick(z[i : i + 1], first)[0], pick(z[i : i + 1], second)[0]))
    series = list(names)
    if len(directions):
        proj = [np.einsum("kd,dnc->knc", directions, pick(z, h)) for h in (first, second)]
        for k, p in enumerate(proj[1]):
            if dir_slice != first:
                # Both halves are out-of-sample w.r.t. `directions`: center/scale on combined eval halves.
                both = np.concatenate([proj[0][k], p], axis=1 if axis == 2 else 0)
                ploc, pscale = (float(v) for v in _round([both.mean(), both.std(ddof=1)]))
                rows.append(_series_stats((both - ploc) / pscale, ploc, pscale))
            else:
                ploc, pscale = (float(v) for v in _round([p.mean(), p.std(ddof=1)]))
                rows.append(_series_stats((p - ploc) / pscale, ploc, pscale))
            halves.append(((proj[0][k] - ploc) / pscale, (p - ploc) / pscale))
            series.append(f"proj.{k + 1}")
    if lp is not None:
        lp = np.asarray(lp, dtype=float)
        lloc, lscale = (float(v) for v in _round([lp.mean(), lp.std(ddof=1)]))
        s = (lp - lloc) / lscale
        rows.append(_series_stats(s, lloc, lscale))
        halves.append((pick(s[None], first)[0], pick(s[None], second)[0]))
        series.append(LP)
    stats = {k: _round([r[k] for r in rows]) for k in SERIES_STATS}
    est = [[_estimates(h, stats["q05"][i], stats["q95"][i]) for h in pair] for i, pair in enumerate(halves)]
    half = {k: np.array([[e[h][n] for e in est] for h in (0, 1)]) for n, k in enumerate(("mean", "mcse"))}
    ref = Reference(model, source, names, loc, scale, directions, series, stats, constants, {}, meta or {}, half)
    ref.calibration = _calibration(ref, draws, lp)
    return ref


def path(name: str) -> Path:
    return REF_DIR / f"{name}.json"


def halves_path(name: str) -> Path:
    return REF_DIR / "halves" / f"{name}.json"


def load(name: str) -> Reference | None:
    p = path(name)
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    a = lambda v: np.array(v, dtype=float)  # noqa: E731
    h = halves_path(name)
    halves = {k: a(v) for k, v in json.loads(h.read_text(encoding="utf-8")).items()} if h.is_file() else {}
    return Reference(
        d["model"],
        d["source"],
        d["names"],
        a(d["loc"]),
        a(d["scale"]),
        a(d["directions"]).reshape(len(d["directions"]), len(d["names"])),
        d["series"],
        {k: a(d[k]) for k in SERIES_STATS},
        d["constants"],
        d["calibration"],
        d["meta"],
        halves,
    )


def write(ref: Reference) -> Path:
    """Write `ref` and its split halves to `models/reference/`; refuse files over MAX_BYTES."""
    validate_reference(ref)
    texts = {path(ref.model): ref.to_json(), halves_path(ref.model): ref.halves_json()}
    for p, text in texts.items():
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise RuntimeError(f"{ref.model}: {p.name} would be {len(text.encode('utf-8'))} bytes, over the 1 MB limit")
    for p, text in texts.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    return path(ref.model)


DISPUTE_ALPHA = 0.01
DISPUTE_METHODS = ("bh", "bonferroni")


def split_half_pvalues(ref: Reference) -> np.ndarray:
    """Two-sided normal p-values of the split-half differences, one per (series, FUNCTIONS) cell.

    The difference of two independent half estimates has standard error
    `sqrt(mcse_0^2 + mcse_1^2)`. Cells whose combined SE is zero get p = 0 when the halves differ
    by more than `EXACT` (relative), else p = 1.
    """
    m = np.asarray(ref.halves["mean"], dtype=float)
    s = np.asarray(ref.halves["mcse"], dtype=float)
    diff = np.abs(m[0] - m[1])
    se = np.sqrt(np.square(s[0]) + np.square(s[1]))
    exact_slack = EXACT * np.maximum(1.0, np.abs(m).max(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, diff / np.where(se > 0, se, 1.0), 0.0)
    p = np.vectorize(math.erfc, otypes=[float])(z / math.sqrt(2.0))
    return np.where(se > 0, p, np.where(diff > exact_slack, 0.0, 1.0))


def disputed(ref: Reference, *, alpha: float = DISPUTE_ALPHA, method: str = "bh") -> np.ndarray:
    """(len(series), len(FUNCTIONS)) True where the two halves of the reference disagree.

    Each cell is tested with a two-sided z-test on the combined standard error
    `sqrt(mcse_0^2 + mcse_1^2)`, and the family of all (series x FUNCTIONS) cells is controlled
    at level `alpha`: Benjamini-Hochberg false discovery rate (`method="bh"`, default) or
    Bonferroni family-wise error (`method="bonferroni"`).
    """
    if method not in DISPUTE_METHODS:
        raise ValueError(f"method must be one of {DISPUTE_METHODS}, got {method!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    target, _, _ = ref.targets()
    if not ref.halves:
        return np.ones(target.shape, dtype=bool)
    p = split_half_pvalues(ref)
    flat = p.ravel()
    m_tests = flat.size
    if m_tests == 0:
        return np.zeros(p.shape, dtype=bool)
    if method == "bonferroni":
        return p <= alpha / m_tests
    order = np.argsort(flat, kind="stable")
    ranked = flat[order]
    below = ranked <= alpha * np.arange(1, m_tests + 1) / m_tests
    reject = np.zeros(m_tests, dtype=bool)
    if np.any(below):
        k = int(np.max(np.flatnonzero(below)))
        reject[order[: k + 1]] = True
    return reject.reshape(p.shape)


def check_halves_present(ref: Reference, model_name: str) -> None:
    """Refuse a halves file that exists on disk but loaded empty."""
    if not ref.halves and halves_path(model_name).is_file():
        raise ValueError(f"halves file {halves_path(model_name)} is present but empty")


def validate_reference(ref: Reference) -> None:
    """Raise ValueError unless every number scoring uses from `ref` is usable."""
    d, n = len(ref.names), len(ref.series)
    loc, scale = np.asarray(ref.loc, dtype=float), np.asarray(ref.scale, dtype=float)
    if loc.ndim != 1 or scale.ndim != 1 or len(loc) < d or len(scale) < d:
        raise ValueError(f"loc/scale have shapes {loc.shape}/{scale.shape}, need at least ({d},)")
    if not (np.all(np.isfinite(loc[:d])) and np.all(np.isfinite(scale[:d])) and np.all(scale[:d] > 0)):
        raise ValueError("variable loc must be finite and scale finite and > 0")
    dirs = np.asarray(ref.directions, dtype=float)
    k = len(dirs)
    if k and (dirs.ndim != 2 or dirs.shape[1] != d or not np.all(np.isfinite(dirs))):
        raise ValueError(f"directions must be a finite (K, {d}) array, got {dirs.shape}")
    expected = list(ref.names) + [f"proj.{i + 1}" for i in range(k)] + ([LP] if ref.has_lp else [])
    if list(ref.series) != expected:
        raise ValueError(f"series are not names, proj.1..proj.{k}, lp__ in that order")
    st = {}
    for key in SERIES_STATS:
        v = np.asarray(ref.stats.get(key), dtype=float)
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError(f"stat {key!r} must be a finite ({n},) array")
        st[key] = v
    if not np.all(st["scale"][d:] > 0):
        raise ValueError("projection and lp__ scales must be > 0")
    for key in ("sd1", "sd2", "mcse1", "mcse2", "mcse_p05", "mcse_p95"):
        if np.any(st[key] < 0):
            raise ValueError(f"stat {key!r} has negative entries")
    for key in ("p05", "p95"):
        if np.any((st[key] < 0) | (st[key] > 1)):
            raise ValueError(f"stat {key!r} must lie in [0, 1]")
    for name, v in (ref.constants or {}).items():
        if not math.isfinite(float(v)):
            raise ValueError(f"constant {name!r} is not finite")
    if ref.halves:
        if set(ref.halves) != {"mean", "mcse"}:
            raise ValueError(f"halves must hold exactly mean and mcse, got {sorted(ref.halves)}")
        for key in ("mean", "mcse"):
            h = np.asarray(ref.halves[key], dtype=float)
            if h.shape != (2, n, len(FUNCTIONS)) or not np.all(np.isfinite(h)):
                raise ValueError(f"halves[{key!r}] must be a finite (2, {n}, {len(FUNCTIONS)}) array")
        if np.any(np.asarray(ref.halves["mcse"], dtype=float) < 0):
            raise ValueError("halves['mcse'] has negative entries")


def stan_name(pdb_name: str) -> str:
    """posteriordb's `theta[1]`, `L[2,1]` -> the CSV style `theta.1`, `L.2.1`."""
    return re.sub(r"\[([^\]]*)\]", lambda m: "." + m.group(1).replace(",", "."), pdb_name).replace(" ", "")


def posteriordb_name(model: Model) -> str | None:
    """Name of posteriordb's reference posterior for this model, or None."""
    info = PDB / "posteriors" / f"{model.posterior}.json"
    if not info.is_file():
        raise FileNotFoundError(f"{info} missing; run `git submodule update --init upstream/posteriordb`")
    return json.loads(info.read_text(encoding="utf-8")).get("reference_posterior_name")


def log_density(model: Model, draws: dict[str, np.ndarray], build_dir: Path = ROOT / "build") -> np.ndarray:
    """Evaluate BridgeStan `log_density(propto=True, jacobian=True)` at each constrained draw."""
    import bridgestan

    from . import stan_library

    lib = stan_library.library(model.stan_file, build_dir)
    sm = bridgestan.StanModel(str(lib), str(model.data_file()), warn=False, capture_stan_prints=True)
    full = {**draws, **(DERIVED[model.name](draws) if model.name in DERIVED else {})}
    names = list(sm.param_names())
    missing = [n for n in names if n not in full]
    if missing:
        raise KeyError(f"{model.name}: the reference draws lack {missing[:5]}, needed for lp__")
    x = np.stack([np.asarray(full[n], dtype=float) for n in names], axis=-1)
    out = np.empty(x.shape[:2])
    for i, j in np.ndindex(out.shape):
        if not np.all(np.isfinite(x[i, j])):
            raise ValueError(f"non-finite draw at ({i}, {j})")
        out[i, j] = sm.log_density(sm.param_unconstrain(x[i, j]), propto=True, jacobian=True)
    return out


def from_posteriordb(model: Model, build_dir: Path = ROOT / "build") -> Reference:
    """Summarise posteriordb's shipped reference draws for `model` into a `Reference`."""
    ref_name = posteriordb_name(model)
    if not ref_name:
        raise LookupError(f"posteriordb has no reference posterior for {model.posterior}")
    with zipfile.ZipFile(PDB / "reference_posteriors" / "draws" / "draws" / f"{ref_name}.json.zip") as z:
        chains = json.loads(z.read(f"{ref_name}.json"))
    draws = {stan_name(v): np.column_stack([c[v] for c in chains]) for v in chains[0]}
    info = json.loads((PDB / "reference_posteriors" / "draws" / "info" / f"{ref_name}.info.json").read_text(encoding="utf-8"))
    meta = {
        "posteriordb_reference": ref_name,
        "inference": info.get("inference"),
        "draws": int(next(iter(draws.values())).size),
        "chains": len(chains),
        "lp": LP_CONVENTION,
    }
    return summarise(draws, log_density(model, draws, build_dir), model.name, "posteriordb", meta)


def build_posteriordb(model: Model, build_dir: Path = ROOT / "build", log=print) -> Path:
    """Regenerate `models/reference/<model>.json` and its split halves from posteriordb."""
    if model.reference != "posteriordb":
        raise ValueError(
            f"{model.name}: reference source is {model.reference!r} "
            "(for local references, sample long chains and call `reference.summarise()` + `reference.write()`)"
        )
    ref = from_posteriordb(model, build_dir=build_dir)
    out = write(ref)
    log(
        f"{model.name}: {len(ref.names)} variables, {len(ref.series)} series, "
        f"{out.stat().st_size} bytes from posteriordb -> {out.relative_to(ROOT)}"
    )
    return out
