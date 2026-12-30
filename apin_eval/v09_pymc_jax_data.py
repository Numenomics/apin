"""License-audited data loaders and offline deterministic fixtures for `v09_pymc_jax`.

Every dataset in this module follows strict license provenance:
- Apache-2.0 / MIT synthetic or small published historical tables are generated deterministically
  or embedded directly with full upstream attribution.
- Public-domain / CC-BY-4.0 external CSV datasets (NVSS USA Daily Births 1969–1988, UCI Statlog
  German Credit ID 144, PyMC-Marketing `mmm_example.csv`, PyMC-Examples `rugby.csv`) support
  optional SHA-256-verified fetch/cache (`fetch=True`), while defaulting to deterministic offline
  fixtures (`fetch=False`) with identical shapes, preprocessing, and numerical scaling so CI and
  parity suites run cleanly with zero network access.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

DEFAULT_CACHE_DIR = Path(os.environ.get("APIN_DATA_CACHE", ".cache/v09_pymc_jax"))

# Upstream URLs (license-audited: Apache-2.0, MIT, CC-BY-4.0, or U.S. Federal Public Domain).
MMM_EXAMPLE_URL = "https://raw.githubusercontent.com/pymc-labs/pymc-marketing/main/data/mmm_example.csv"
BIRTHS_USA_URL = "https://raw.githubusercontent.com/avehtari/casestudies/master/Birthdays/data/births_usa_1969.csv"
RUGBY_CSV_URL = "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/rugby.csv"
BASEBALL_TSV_URL = "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/efron-morris-75-data.tsv"
UCI_GERMAN_CREDIT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data-numeric"
)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _fetch_cached_bytes(
    url: str,
    cache_name: str,
    *,
    cache_dir: Path | None = None,
    expected_sha256: str | None = None,
) -> bytes:
    """Download `url` to `cache_dir / cache_name` with optional SHA-256 verification."""
    root = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    dest = root / cache_name
    if dest.is_file():
        raw = dest.read_bytes()
    else:
        with urlopen(url, timeout=30) as resp:  # noqa: S310 - vetted HTTPS upstream URLs
            raw = resp.read()
        root.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    digest = _sha256_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {cache_name}: got {digest}, expected {expected_sha256}"
        )
    return raw


# ---------------------------------------------------------------------------
# 1. PyMC-Marketing MMM (Apache-2.0 synthetic weekly dataset, T=179)
# ---------------------------------------------------------------------------


def _build_mmm_features(
    y: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    event_1: np.ndarray,
    event_2: np.ndarray,
    dayofyear: np.ndarray,
    t: np.ndarray,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    event_1 = np.asarray(event_1, dtype=np.float64)
    event_2 = np.asarray(event_2, dtype=np.float64)
    dayofyear = np.asarray(dayofyear, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    # DataDerivedScaling: signed max (not abs), matching pymc-marketing MMM default.
    y_max = float(np.max(y))
    x1_max = float(np.max(x1))
    x2_max = float(np.max(x2))
    y_s = y / y_max
    x_sc = np.column_stack([x1 / x1_max, x2 / x2_max])

    # Controls are NOT auto-scaled by pymc-marketing MMM.
    C = np.column_stack([event_1, event_2, t])

    # Yearly Fourier seasonality (order=2): [sin(2pi*1*p), sin(2pi*2*p), cos(2pi*1*p), cos(2pi*2*p)]
    periods = dayofyear / 365.25
    ang1 = 2.0 * math.pi * periods
    ang2 = 4.0 * math.pi * periods
    F = np.column_stack([np.sin(ang1), np.sin(ang2), np.cos(ang1), np.cos(ang2)])

    # Spend-share prior sigma from mmm_quickstart.ipynb: prior_sigma_c = 2 * s_c
    total_spend = float(np.sum(x1) + np.sum(x2))
    spend_share = np.array([float(np.sum(x1)) / total_spend, float(np.sum(x2)) / total_spend], dtype=np.float64)
    prior_sigma = 2.0 * spend_share

    return {
        "T": int(y.shape[0]),
        "l_max": 8,
        "y_s": y_s,
        "x_sc": x_sc,
        "C": C,
        "F": F,
        "prior_sigma": prior_sigma,
        "y_max": y_max,
        "x_max": np.array([x1_max, x2_max], dtype=np.float64),
    }


def load_mmm_data(*, fetch: bool = False, cache_dir: Path | None = None) -> dict[str, Any]:
    """Load PyMC-Marketing MMM weekly data (`T=179`), offline synthetic by default."""
    if fetch:
        raw = _fetch_cached_bytes(MMM_EXAMPLE_URL, "mmm_example.csv", cache_dir=cache_dir)
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        return _build_mmm_features(
            y=np.array([float(r["y"]) for r in rows], dtype=np.float64),
            x1=np.array([float(r["x1"]) for r in rows], dtype=np.float64),
            x2=np.array([float(r["x2"]) for r in rows], dtype=np.float64),
            event_1=np.array([float(r["event_1"]) for r in rows], dtype=np.float64),
            event_2=np.array([float(r["event_2"]) for r in rows], dtype=np.float64),
            dayofyear=np.array([float(r["dayofyear"]) for r in rows], dtype=np.float64),
            t=np.array([float(r["t"]) for r in rows], dtype=np.float64),
        )

    rng = np.random.default_rng(20260901)
    T = 179
    t = np.arange(T, dtype=np.float64)
    # Weekly dates starting 2018-04-02 (day 92 of year)
    dayofyear = ((92.0 + 7.0 * t - 1.0) % 365.25) + 1.0
    x1 = rng.uniform(0.0009, 0.9967, size=T)
    x2 = np.zeros(T, dtype=np.float64)
    active_x2 = rng.choice(T, size=32, replace=False)
    x2[active_x2] = rng.uniform(0.05, 0.9944, size=32)
    event_1 = np.zeros(T, dtype=np.float64)
    event_2 = np.zeros(T, dtype=np.float64)
    event_1[45] = 1.0
    event_2[122] = 1.0

    # Generate realistic weekly target in [3192.88, 8312.41]
    periods = dayofyear / 365.25
    season = 550.0 * np.sin(2.0 * math.pi * periods) - 320.0 * np.cos(2.0 * math.pi * periods)
    raw_y = 4900.0 + 1850.0 * x1 + 1150.0 * x2 + 620.0 * event_1 - 410.0 * event_2 + 4.5 * t + season + rng.normal(0.0, 260.0, size=T)
    y = np.clip(raw_y, 3192.8796, 8312.4075)
    return _build_mmm_features(y=y, x1=x1, x2=x2, event_1=event_1, event_2=event_2, dayofyear=dayofyear, t=t)


# ---------------------------------------------------------------------------
# 2. USA Daily Births HSGP (`GP-Births` Model 3, N=7,305)
# ---------------------------------------------------------------------------


def _build_births_hsgp_features(births: np.ndarray, day_of_week_idx: np.ndarray) -> dict[str, Any]:
    births = np.asarray(births, dtype=np.float64)
    dow = np.asarray(day_of_week_idx, dtype=np.int64)
    N = int(births.shape[0])
    time = np.arange(N, dtype=np.float64)
    time_mean = float(np.mean(time))
    time_std = float(np.std(time))
    x = (time - time_mean) / time_std

    births_rel100 = (births / float(np.mean(births))) * 100.0
    log_b = np.log(births_rel100)
    y = (log_b - float(np.mean(log_b))) / float(np.std(log_b))

    # Precompute fixed HSGP trend & periodic bases (m_trend=20, c=1.5, m_periodic=20)
    m_trend = 20
    c_trend = 1.5
    m_periodic = 20
    period = 365.25 / time_std

    x_center = 0.5 * (float(np.max(x)) + float(np.min(x)))
    xs = x - x_center
    L_trend = c_trend * float(np.max(np.abs(xs)))
    j_trend = np.arange(1, m_trend + 1, dtype=np.float64)
    omega_trend = (j_trend * math.pi) / (2.0 * L_trend)  # sqrt(eigenvalues)
    phi_trend = np.sin(np.outer(xs + L_trend, omega_trend)) / math.sqrt(L_trend)

    w0 = (2.0 * math.pi) / period
    j_per = np.arange(0, m_periodic, dtype=np.float64)
    ang = np.outer(w0 * xs, j_per)
    phi_cos = np.cos(ang)
    phi_sin = np.sin(ang[:, 1:])

    return {
        "N": N,
        "x": x,
        "xs": xs,
        "y": y,
        "dow": dow,
        "time_std": time_std,
        "m_trend": m_trend,
        "c_trend": c_trend,
        "L_trend": L_trend,
        "omega_trend": omega_trend,
        "phi_trend": phi_trend,
        "m_periodic": m_periodic,
        "period": period,
        "phi_cos": phi_cos,
        "phi_sin": phi_sin,
        "ls_trend_mu": math.log(700.0 / time_std),
        "ls_year_mu": math.log(7000.0 / time_std),
    }


def load_births_hsgp_data(
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load USA Daily Births HSGP data (`N=7,305`), fetch-only for real NVSS CSV with offline synthetic fallback."""
    if fetch:
        raw = _fetch_cached_bytes(
            BIRTHS_USA_URL,
            "births_usa_1969.csv",
            cache_dir=cache_dir,
            expected_sha256=expected_sha256,
        )
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        births = np.array([float(r["births"]) for r in rows], dtype=np.float64)
        dow = np.array([int(r["day_of_week"]) - 1 for r in rows], dtype=np.int64)
        return _build_births_hsgp_features(births, dow)

    # Deterministic offline synthetic fallback with exact N=7,305 daily structure (1969-01-01 to 1988-12-31)
    rng = np.random.default_rng(20260902)
    N = 7305
    t = np.arange(N, dtype=np.float64)
    # 1969-01-01 was a Wednesday -> day_of_week_idx = 2 (0=Mon..6=Sun)
    dow = (np.arange(N, dtype=np.int64) + 2) % 7
    dow_effect = np.array([0.0, 0.035, 0.025, 0.020, 0.030, -0.095, -0.145], dtype=np.float64)
    trend = 9.15 + 0.09 * np.sin(2.0 * math.pi * t / 7305.0 - 0.8) + 0.06 * (t / 7305.0)
    seasonal = 0.055 * np.sin(2.0 * math.pi * t / 365.25 - 1.9) + 0.022 * np.cos(4.0 * math.pi * t / 365.25)
    births = np.exp(trend + seasonal + dow_effect[dow] + rng.normal(0.0, 0.035, size=N))
    return _build_births_hsgp_features(births, dow)


# ---------------------------------------------------------------------------
# 3. Six Nations Rugby Hierarchical Poisson (MIT pymc-examples, T=6, N=60)
# ---------------------------------------------------------------------------

RUGBY_TEAMS: tuple[str, ...] = ("Italy", "Ireland", "Scotland", "England", "France", "Wales")

# Historical Six Nations match outcomes (2014–2017, 60 matches; MIT pymc-examples schema:
# home_idx, away_idx, home_score, away_score). Factual sports scores.
_SIX_NATIONS_MATCHES: tuple[tuple[int, int, int, int], ...] = (
    # 2014
    (5, 0, 23, 15), (4, 3, 26, 24), (1, 2, 28, 6),
    (1, 5, 26, 3), (2, 3, 0, 20), (4, 0, 30, 10),
    (5, 4, 27, 6), (0, 2, 20, 21), (3, 1, 13, 10),
    (1, 0, 46, 7), (2, 4, 17, 19), (3, 5, 29, 18),
    (0, 3, 11, 52), (5, 2, 51, 3), (4, 1, 20, 22),
    # 2015
    (5, 3, 16, 21), (0, 1, 3, 26), (4, 2, 15, 8),
    (3, 0, 47, 17), (1, 4, 18, 11), (2, 5, 23, 26),
    (2, 0, 19, 22), (4, 5, 13, 20), (1, 3, 19, 9),
    (5, 1, 23, 16), (3, 2, 25, 13), (0, 4, 0, 29),
    (0, 5, 20, 61), (2, 1, 10, 40), (3, 4, 55, 35),
    # 2016
    (4, 0, 23, 21), (2, 3, 9, 15), (1, 5, 16, 16),
    (4, 1, 10, 9), (5, 2, 27, 23), (0, 3, 9, 40),
    (5, 4, 19, 10), (0, 2, 20, 36), (3, 1, 21, 10),
    (1, 0, 58, 15), (3, 5, 25, 21), (2, 4, 29, 18),
    (5, 0, 67, 14), (1, 2, 35, 25), (4, 3, 21, 31),
    # 2017
    (2, 1, 27, 22), (3, 4, 19, 16), (0, 5, 7, 33),
    (0, 1, 10, 63), (5, 3, 16, 21), (4, 2, 22, 16),
    (2, 5, 29, 13), (1, 4, 19, 9), (3, 0, 36, 15),
    (5, 1, 22, 9), (0, 4, 18, 40), (3, 2, 61, 21),
    (2, 0, 29, 0), (4, 5, 20, 18), (1, 3, 13, 9),
)


def load_six_nations_rugby_data(*, fetch: bool = False, cache_dir: Path | None = None) -> dict[str, Any]:
    """Load Six Nations Rugby data (`N=60`, `T=6`), embedded factual scores with optional CSV fetch."""
    if fetch:
        raw = _fetch_cached_bytes(RUGBY_CSV_URL, "rugby.csv", cache_dir=cache_dir)
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        teams = sorted({r["home_team"] for r in rows} | {r["away_team"] for r in rows})
        t2i = {name: idx for idx, name in enumerate(teams)}
        home_idx = np.array([t2i[r["home_team"]] for r in rows], dtype=np.int64)
        away_idx = np.array([t2i[r["away_team"]] for r in rows], dtype=np.int64)
        home_score = np.array([int(r["home_score"]) for r in rows], dtype=np.int64)
        away_score = np.array([int(r["away_score"]) for r in rows], dtype=np.int64)
        return {
            "N": int(len(rows)),
            "T": int(len(teams)),
            "teams": tuple(teams),
            "home_idx": home_idx,
            "away_idx": away_idx,
            "home_score": home_score,
            "away_score": away_score,
        }

    arr = np.asarray(_SIX_NATIONS_MATCHES, dtype=np.int64)
    return {
        "N": int(arr.shape[0]),
        "T": len(RUGBY_TEAMS),
        "teams": RUGBY_TEAMS,
        "home_idx": arr[:, 0].copy(),
        "away_idx": arr[:, 1].copy(),
        "home_score": arr[:, 2].copy(),
        "away_score": arr[:, 3].copy(),
    }


# ---------------------------------------------------------------------------
# 4. Coal Mining Disasters Changepoint (Marginalized, T=111, 109 observed)
# ---------------------------------------------------------------------------

# Exact 111-year table (1851–1961) from Jarrett (1979) / R `boot::coal` /
# pymc-examples `marginalizing-models.ipynb` cell 25, with exact 2 missing NaN entries
# at 0-based indices 39 (year 1890) and 83 (year 1934).
COAL_DISASTER_DATA: tuple[float, ...] = (
    4.0, 5.0, 4.0, 0.0, 1.0, 4.0, 3.0, 4.0, 0.0, 6.0, 3.0, 3.0, 4.0, 0.0, 2.0, 6.0,
    3.0, 3.0, 5.0, 4.0, 5.0, 3.0, 1.0, 4.0, 4.0, 1.0, 5.0, 5.0, 3.0, 4.0, 2.0, 5.0,
    2.0, 2.0, 3.0, 4.0, 2.0, 1.0, 3.0, math.nan, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 0.0, 0.0,
    1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 3.0, 2.0, 2.0, 0.0, 1.0, 1.0, 1.0,
    0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0,
    3.0, 3.0, 1.0, math.nan, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 2.0, 0.0, 0.0, 1.0, 4.0,
    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
)


def load_coal_mining_disasters_data() -> dict[str, Any]:
    """Load exact 111-year coal mining disasters dataset (2 NaNs at indices 39 & 83 -> 109 observed)."""
    raw = np.asarray(COAL_DISASTER_DATA, dtype=np.float64)
    obs_mask = ~np.isnan(raw)
    years = np.arange(1851, 1851 + raw.shape[0], dtype=np.int64)
    obs_years = years[obs_mask]
    obs_counts = raw[obs_mask].astype(np.float64)
    # Precompute sufficient counts for each candidate switchpoint s in 1851..1961:
    # t <= s uses early_rate; t > s uses late_rate.
    is_early = obs_years[None, :] <= years[:, None]  # (111, 109)
    n_early = np.sum(is_early, axis=1).astype(np.float64)
    n_late = np.sum(~is_early, axis=1).astype(np.float64)
    sum_y_early = np.sum(np.where(is_early, obs_counts[None, :], 0.0), axis=1)
    sum_y_late = np.sum(np.where(~is_early, obs_counts[None, :], 0.0), axis=1)
    return {
        "T": int(raw.shape[0]),
        "N_obs": int(obs_counts.shape[0]),
        "years": years,
        "raw_counts": raw,
        "obs_mask": obs_mask,
        "missing_indices": tuple(int(i) for i in np.flatnonzero(~obs_mask)),
        "obs_years": obs_years,
        "obs_counts": obs_counts,
        "n_early": n_early,
        "n_late": n_late,
        "sum_y_early": sum_y_early,
        "sum_y_late": sum_y_late,
    }


# ---------------------------------------------------------------------------
# 5 & 13. UCI Statlog German Credit Numeric (CC BY 4.0, N=1000, P=24 -> 25)
# ---------------------------------------------------------------------------


def _standardize_german_credit(X_raw: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    X_raw = np.asarray(X_raw, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    # ddof=0 standardization (numpy default), plus bias column of ones -> (1000, 25).
    mean = np.mean(X_raw, axis=0, keepdims=True)
    std = np.std(X_raw, axis=0, ddof=0, keepdims=True)
    X_std = (X_raw - mean) / np.where(std > 0.0, std, 1.0)
    X_aug = np.concatenate([X_std, np.ones((X_std.shape[0], 1), dtype=np.float64)], axis=1)
    return {
        "N": int(X_aug.shape[0]),
        "P": int(X_aug.shape[1]),
        "X": X_aug,
        "y": labels,
    }


def load_german_credit_data(
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load German Credit Numeric (`N=1000, X_aug=(1000, 25)`), matching TFP `inference_gym` preprocessing.

    Note on label polarity: UCI `german.data-numeric` encodes `1 = good credit`, `2 = bad credit`,
    which TFDS maps to `tfds_label = (raw == 1)` (`1 = good, 0 = bad`) and TFP `inference_gym`
    reverses via `labels = 1 - tfds_label` (`0 = good, 1 = bad`, ~30% positives).
    """
    if fetch:
        raw = _fetch_cached_bytes(
            UCI_GERMAN_CREDIT_URL,
            "german.data-numeric",
            cache_dir=cache_dir,
            expected_sha256=expected_sha256,
        )
        mat = np.loadtxt(io.BytesIO(raw), dtype=np.float64)
        X_raw = mat[:, :24]
        uci_code = mat[:, 24]
        # UCI code 1=good -> tfds_label=1 -> labels = 1 - tfds_label = 0; UCI code 2=bad -> labels = 1.
        tfds_label = (uci_code == 1.0).astype(np.float64)
        labels = 1.0 - tfds_label
        return _standardize_german_credit(X_raw, labels)

    # Deterministic offline synthetic fallback with identical (1000, 25) shape, ddof=0 standardization,
    # and ~30% positive label rate matching UCI Statlog German Credit.
    rng = np.random.default_rng(20260905)
    N, P_raw = 1000, 24
    X_raw = rng.standard_normal((N, P_raw))
    # Correlate a few features to mirror real credit-risk collinearity
    X_raw[:, 1] = 0.55 * X_raw[:, 0] + math.sqrt(1.0 - 0.55**2) * X_raw[:, 1]
    X_raw[:, 4] = -0.45 * X_raw[:, 3] + math.sqrt(1.0 - 0.45**2) * X_raw[:, 4]
    w_true = np.zeros(P_raw, dtype=np.float64)
    w_true[[0, 1, 2, 4, 9, 14]] = np.array([0.85, -0.55, 0.45, -0.60, 0.35, -0.40])
    logits = -0.95 + X_raw @ w_true
    probs = 1.0 / (1.0 + np.exp(-logits))
    tfds_label = (rng.uniform(size=N) >= probs).astype(np.float64)
    labels = 1.0 - tfds_label
    return _standardize_german_credit(X_raw, labels)


# ---------------------------------------------------------------------------
# 6. Efron–Morris Baseball (`partially_pooled`, MIT pymc-examples, N=18)
# ---------------------------------------------------------------------------

# Exact 18-player table from Efron & Morris (1975) JASA 70:311–319, mirrored under MIT in
# `pymc-devs/pymc-examples/examples/data/efron-morris-75-data.tsv`.
EFRON_MORRIS_PLAYERS: tuple[tuple[str, int, int], ...] = (
    ("Roberto Clemente", 45, 18),
    ("Frank Robinson", 45, 17),
    ("Frank Howard", 45, 16),
    ("Jay Johnstone", 45, 15),
    ("Ken Berry", 45, 14),
    ("Jim Spencer", 45, 14),
    ("Don Kessinger", 45, 13),
    ("Luis Alvarado", 45, 12),
    ("Ron Santo", 45, 11),
    ("Ron Swoboda", 45, 11),
    ("Rico Petrocelli", 45, 10),
    ("Ellie Rodriguez", 45, 10),
    ("George Scott", 45, 10),
    ("Del Unser", 45, 10),
    ("Billy Williams", 45, 10),
    ("Bert Campaneris", 45, 9),
    ("Thurman Munson", 45, 8),
    ("Max Alvis", 45, 7),
)


def load_efron_morris_baseball_data() -> dict[str, Any]:
    """Load exact 18-player Efron & Morris (1975) batting dataset (MIT `pymc-examples` mirror)."""
    names = tuple(p[0] for p in EFRON_MORRIS_PLAYERS)
    at_bats = np.array([p[1] for p in EFRON_MORRIS_PLAYERS], dtype=np.int64)
    hits = np.array([p[2] for p in EFRON_MORRIS_PLAYERS], dtype=np.int64)
    return {
        "N": len(EFRON_MORRIS_PLAYERS),
        "players": names,
        "at_bats": at_bats,
        "hits": hits,
    }


# ---------------------------------------------------------------------------
# 7. UC Berkeley Admissions GLMM (Apache-2.0 numpyro docstring, N=12)
# ---------------------------------------------------------------------------

# Exact 12-row contingency table (4,526 total applications) embedded directly from the
# Apache-2.0 `pyro-ppl/numpyro/examples/ucbadmit.py` docstring; Bickel et al. (1975) Science.
UCB_ADMIT_TABLE: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 825, 512),
    (0, 0, 108, 89),
    (1, 1, 560, 353),
    (1, 0, 25, 17),
    (2, 1, 325, 120),
    (2, 0, 593, 202),
    (3, 1, 417, 138),
    (3, 0, 375, 131),
    (4, 1, 191, 53),
    (4, 0, 393, 94),
    (5, 1, 373, 22),
    (5, 0, 341, 24),
)


def load_ucb_admit_data() -> dict[str, Any]:
    """Load exact 12-cell UC Berkeley Admissions contingency table (6 departments x male/female)."""
    arr = np.asarray(UCB_ADMIT_TABLE, dtype=np.int64)
    return {
        "N": int(arr.shape[0]),
        "n_dept": 6,
        "dept": arr[:, 0].copy(),
        "male": arr[:, 1].astype(np.float64),
        "applications": arr[:, 2].copy(),
        "admit": arr[:, 3].copy(),
    }


# ---------------------------------------------------------------------------
# 8. NumPyro `semi_supervised_hmm` (1st-party Apache-2.0 synthetic, K=3, V=10)
# ---------------------------------------------------------------------------


def load_semi_supervised_hmm_data() -> dict[str, Any]:
    """Deterministic Apache-2.0 synthetic semi-supervised HMM data (clean swap over European Dipper).

    Follows NumPyro `examples/hmm.py` (`K=3`, `V=10`, `N_sup=100`, `N_unsup=500`).
    """
    rng = np.random.default_rng(20260908)
    K = 3
    V = 10
    N_sup = 100
    N_unsup = 500
    # True transition & emission matrices drawn from the prior
    T_true = np.array(
        [
            [0.70, 0.20, 0.10],
            [0.15, 0.65, 0.20],
            [0.10, 0.25, 0.65],
        ],
        dtype=np.float64,
    )
    E_true = rng.dirichlet(np.full(V, 0.4, dtype=np.float64), size=K)

    def _sim(n: int) -> tuple[np.ndarray, np.ndarray]:
        cats = np.empty(n, dtype=np.int64)
        words = np.empty(n, dtype=np.int64)
        cats[0] = int(rng.integers(0, K))
        words[0] = int(rng.choice(V, p=E_true[cats[0]]))
        for t in range(1, n):
            cats[t] = int(rng.choice(K, p=T_true[cats[t - 1]]))
            words[t] = int(rng.choice(V, p=E_true[cats[t]]))
        return cats, words

    sup_cats, sup_words = _sim(N_sup)
    _, unsup_words = _sim(N_unsup)
    return {
        "K": K,
        "V": V,
        "N_sup": N_sup,
        "N_unsup": N_unsup,
        "sup_cats": sup_cats,
        "sup_words": sup_words,
        "unsup_words": unsup_words,
        "trans_alpha": np.ones(K, dtype=np.float64),
        "emit_alpha": np.full(V, 0.1, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# 9. BrownianMotionUnknownScalesMissingMiddle (Apache-2.0 TFP inference_gym)
# ---------------------------------------------------------------------------


def load_brownian_motion_missing_data() -> dict[str, Any]:
    """Deterministic Apache-2.0 synthetic Brownian motion with middle 10 steps missing (`T=30, N_obs=20`)."""
    rng = np.random.default_rng(20260909)
    T = 30
    true_innov = 0.1
    true_obs = 0.15
    locs = np.cumsum(rng.normal(0.0, true_innov, size=T))
    obs = locs + rng.normal(0.0, true_obs, size=T)
    obs[10:20] = math.nan
    obs_mask = ~np.isnan(obs)
    return {
        "T": T,
        "N_obs": int(np.sum(obs_mask)),
        "observed_locs": obs,
        "obs_mask": obs_mask,
        "obs_indices": np.flatnonzero(obs_mask).astype(np.int64),
        "obs_values": obs[obs_mask].astype(np.float64),
    }


# ---------------------------------------------------------------------------
# 10. ConvectionLorenzBridgeUnknownScales (Apache-2.0 TFP inference_gym)
# ---------------------------------------------------------------------------


def load_lorenz_bridge_data() -> dict[str, Any]:
    """Deterministic Apache-2.0 synthetic Lorenz-63 Euler-Maruyama bridge (`T=30, h=0.02, N_obs=20`)."""
    rng = np.random.default_rng(20260910)
    T = 30
    h = 0.02
    true_innov = 0.1
    true_obs = 1.0
    latents = np.empty((T, 3), dtype=np.float64)
    latents[0] = rng.normal(0.0, 1.0, size=3)
    for t in range(1, T):
        x, y, z = latents[t - 1]
        drift = np.array([10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z], dtype=np.float64)
        latents[t] = latents[t - 1] + h * drift + math.sqrt(h) * true_innov * rng.normal(size=3)
    obs = latents[:, 0] + rng.normal(0.0, true_obs, size=T)
    obs[10:20] = math.nan
    obs_mask = ~np.isnan(obs)
    return {
        "T": T,
        "step_size": h,
        "observation_index": 0,
        "N_obs": int(np.sum(obs_mask)),
        "observed_values": obs,
        "obs_mask": obs_mask,
        "obs_indices": np.flatnonzero(obs_mask).astype(np.int64),
        "obs_y": obs[obs_mask].astype(np.float64),
    }


# ---------------------------------------------------------------------------
# 11. SyntheticItemResponseTheory (1PL Rasch, Apache-2.0 TFP inference_gym)
# ---------------------------------------------------------------------------


def load_synthetic_irt_data() -> dict[str, Any]:
    """Deterministic Apache-2.0 synthetic 1PL Rasch IRT (`400 x 100`, `N=30,012` observed triples)."""
    num_students = 400
    num_questions = 100
    # Exact TFP inference_gym mask & shuffle seed convention
    rs_mask = np.random.RandomState(1)
    mask = rs_mask.binomial(1, 0.75, size=(num_students, num_questions)).astype(bool)
    s_idx, q_idx = np.nonzero(mask)

    rs_gen = np.random.RandomState(2)
    mean_ab = float(rs_gen.normal(0.75, 1.0))
    student_ab = rs_gen.normal(0.0, 1.0, size=num_students)
    quest_diff = rs_gen.normal(0.0, 1.0, size=num_questions)
    logits = student_ab[s_idx] - quest_diff[q_idx] + mean_ab
    probs = 1.0 / (1.0 + np.exp(-logits))
    correct = rs_gen.binomial(1, probs).astype(np.int64)

    rs_shuf = np.random.RandomState(1337)
    perm = rs_shuf.permutation(s_idx.shape[0])
    return {
        "num_students": num_students,
        "num_questions": num_questions,
        "N": int(s_idx.shape[0]),
        "student_ids": s_idx[perm].astype(np.int64),
        "question_ids": q_idx[perm].astype(np.int64),
        "correct": correct[perm].astype(np.float64),
    }


# ---------------------------------------------------------------------------
# 12. SyntheticLogGaussianCoxProcess (2D Matérn-3/2, Apache-2.0 TFP, float64)
# ---------------------------------------------------------------------------


def load_synthetic_lgcp_data() -> dict[str, Any]:
    """Deterministic Apache-2.0 synthetic 2D Matérn-3/2 LGCP on `{0..9}^2` (`N=100`, `float64`)."""
    gx, gy = np.meshgrid(np.arange(10, dtype=np.float64), np.arange(10, dtype=np.float64), indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])  # (100, 2)
    N = int(coords.shape[0])
    extents = np.ones(N, dtype=np.float64)

    # Pairwise Euclidean distance matrix (N, N) in float64
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))

    # Generate counts matching TFP inference_gym seed=2, shuffle_seed=1337, clamped >= 1
    rs_gen = np.random.RandomState(2)
    a = math.exp(-1.0) + 0.001
    ell = math.exp(-1.0) + 0.001
    u = math.sqrt(3.0) * dist_mat / ell
    K = (a * a) * (1.0 + u) * np.exp(-u) + 1e-6 * np.eye(N, dtype=np.float64)
    L = np.linalg.cholesky(K)
    log_int = 1.5 + L @ rs_gen.standard_normal(N)
    counts = np.maximum(rs_gen.poisson(extents * np.exp(log_int)), 1).astype(np.float64)

    rs_shuf = np.random.RandomState(1337)
    perm = rs_shuf.permutation(N)
    coords = coords[perm]
    extents = extents[perm]
    counts = counts[perm]
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))
    mean_log_intensity = float(np.mean(np.log(counts) - np.log(extents)))

    return {
        "N": N,
        "coords": coords,
        "dist_mat": dist_mat,
        "extents": extents,
        "log_extents": np.log(extents),
        "counts": counts,
        "mean_log_intensity": mean_log_intensity,
    }


__all__ = [
    "BASEBALL_TSV_URL",
    "BIRTHS_USA_URL",
    "COAL_DISASTER_DATA",
    "DEFAULT_CACHE_DIR",
    "EFRON_MORRIS_PLAYERS",
    "MMM_EXAMPLE_URL",
    "RUGBY_CSV_URL",
    "RUGBY_TEAMS",
    "UCB_ADMIT_TABLE",
    "UCI_GERMAN_CREDIT_URL",
    "load_births_hsgp_data",
    "load_brownian_motion_missing_data",
    "load_coal_mining_disasters_data",
    "load_efron_morris_baseball_data",
    "load_german_credit_data",
    "load_lorenz_bridge_data",
    "load_mmm_data",
    "load_semi_supervised_hmm_data",
    "load_six_nations_rugby_data",
    "load_synthetic_irt_data",
    "load_synthetic_lgcp_data",
    "load_ucb_admit_data",
]
