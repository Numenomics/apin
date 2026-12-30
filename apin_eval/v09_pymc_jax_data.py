"""License-audited data loaders and offline deterministic fixtures for `v09_pymc_jax`.

Every dataset in this module follows strict license provenance:
- Apache-2.0 / MIT synthetic or small published historical tables are generated deterministically
  or embedded directly with full upstream attribution.
- Public-domain / CC-BY-4.0 / Apache-2.0 / MIT external CSV datasets (NVSS USA Daily Births
  1969–1988, UCI Statlog German Credit ID 144, PyMC-Marketing `mmm_example.csv`, PyMC-Examples
  `rugby.csv`) support mandatory SHA-256-verified fetch/cache (`fetch=True`), verifying digests on
  both cached files and freshly downloaded bytes before atomic cache writes. Offline mode
  (`fetch=False`, default) returns deterministic fixtures with identical shapes, preprocessing,
  and numerical scaling so CI and parity suites run cleanly with zero network access.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
from scipy.special import gammaln

DEFAULT_CACHE_DIR = Path(os.environ.get("APIN_DATA_CACHE", ".cache/v09_pymc_jax"))

# Upstream URLs (license-audited: Apache-2.0, MIT, CC-BY-4.0, or U.S. Federal Public Domain).
MMM_EXAMPLE_URL = "https://raw.githubusercontent.com/pymc-labs/pymc-marketing/main/data/mmm_example.csv"
BIRTHS_USA_URL = "https://raw.githubusercontent.com/avehtari/casestudies/master/Birthdays/data/births_usa_1969.csv"
RUGBY_CSV_URL = "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/rugby.csv"
BASEBALL_TSV_URL = "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/efron-morris-75-data.tsv"
UCI_GERMAN_CREDIT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data-numeric"
)

# Pinned canonical upstream SHA-256 digests (mandatory verification on cache read & download).
MMM_EXAMPLE_SHA256 = "320d299569b989c37facac5bda6a4ee2d661cb12e158ac5d80689c8cc3d37955"
BIRTHS_USA_SHA256 = "12fc497f86f5dcd801583639f5cdb8823c766713edb6ba713aea444a4e7e2e91"
RUGBY_CSV_SHA256 = "ae39089834d478735755a858b78d076e6f9225617964d95831df3bc4e89ed8b1"
UCI_GERMAN_CREDIT_SHA256 = "2752b044394958ab6dd193a0b56ca0f0b3a2d8bc7cb8c008e35a5e84bbec02f8"

UPSTREAM_DATASET_SHA256: dict[str, str] = {
    "mmm_example.csv": MMM_EXAMPLE_SHA256,
    "births_usa_1969.csv": BIRTHS_USA_SHA256,
    "rugby.csv": RUGBY_CSV_SHA256,
    "german.data-numeric": UCI_GERMAN_CREDIT_SHA256,
}


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _validate_sha256_hex(digest: str, label: str) -> str:
    clean = str(digest).strip().lower()
    if len(clean) != 64 or any(c not in "0123456789abcdef" for c in clean):
        raise ValueError(f"{label}: expected a 64-char lowercase hex SHA-256 digest, got {digest!r}")
    return clean


def _fetch_cached_bytes(
    url: str,
    cache_name: str,
    *,
    expected_sha256: str,
    cache_dir: Path | None = None,
) -> bytes:
    """Download or read cached `url` with mandatory SHA-256 verification before return or write.

    - Cached files are verified before being returned; corrupted cache raises `ValueError`.
    - Freshly downloaded bytes are verified BEFORE touching the cache directory; mismatches
      raise `ValueError` without creating or modifying `cache_dir / cache_name`.
    - Verified downloads are written atomically via temp file + `os.replace`.
    """
    pinned = _validate_sha256_hex(expected_sha256, cache_name)
    root = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    dest = root / cache_name
    if dest.is_file():
        raw = dest.read_bytes()
        digest = _sha256_bytes(raw)
        if digest != pinned:
            raise ValueError(
                f"SHA-256 mismatch for cached {cache_name}: got {digest}, expected {pinned}"
            )
        return raw

    with urlopen(url, timeout=30) as resp:  # noqa: S310 - vetted HTTPS upstream URLs
        raw = resp.read()
    digest = _sha256_bytes(raw)
    if digest != pinned:
        raise ValueError(
            f"SHA-256 mismatch for downloaded {cache_name}: got {digest}, expected {pinned}"
        )

    root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_name}.", suffix=".tmp", dir=str(root))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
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

    T = int(y.shape[0])
    l_max = 8

    # DataDerivedScaling: signed max (not abs), matching pymc-marketing MMM default.
    y_max = float(np.max(y))
    x1_max = float(np.max(x1))
    x2_max = float(np.max(x2))
    y_s = y / y_max
    x_sc = np.column_stack([x1 / x1_max, x2 / x2_max])

    # Causal lagged design matrices for geometric adstock (l_max=8, normalize=False, ConvMode.After)
    X_lag_0 = np.zeros((T, l_max), dtype=np.float64)
    X_lag_1 = np.zeros((T, l_max), dtype=np.float64)
    for lag in range(l_max):
        X_lag_0[lag:, lag] = x_sc[: T - lag, 0]
        X_lag_1[lag:, lag] = x_sc[: T - lag, 1]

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
        "T": T,
        "l_max": l_max,
        "y_s": y_s,
        "x_sc": x_sc,
        "X_lag_0": X_lag_0,
        "X_lag_1": X_lag_1,
        "C": C,
        "F": F,
        "prior_sigma": prior_sigma,
        "y_max": y_max,
        "x_max": np.array([x1_max, x2_max], dtype=np.float64),
    }


def load_mmm_data(
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    expected_sha256: str = MMM_EXAMPLE_SHA256,
) -> dict[str, Any]:
    """Load PyMC-Marketing MMM weekly data (`T=179`), offline synthetic by default."""
    if fetch:
        raw = _fetch_cached_bytes(
            MMM_EXAMPLE_URL,
            "mmm_example.csv",
            expected_sha256=expected_sha256,
            cache_dir=cache_dir,
        )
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
    dayofyear = ((92.0 + 7.0 * t - 1.0) % 365.25) + 1.0
    x1 = rng.uniform(0.0009, 0.9967, size=T)
    x2 = np.zeros(T, dtype=np.float64)
    active_x2 = rng.choice(T, size=32, replace=False)
    x2[active_x2] = rng.uniform(0.05, 0.9944, size=32)
    event_1 = np.zeros(T, dtype=np.float64)
    event_2 = np.zeros(T, dtype=np.float64)
    event_1[45] = 1.0
    event_2[122] = 1.0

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

    m_trend = 20
    c_trend = 1.5
    m_periodic = 20
    period = 365.25 / time_std

    x_center = 0.5 * (float(np.max(x)) + float(np.min(x)))
    xs = x - x_center
    L_trend = c_trend * float(np.max(np.abs(xs)))
    j_trend = np.arange(1, m_trend + 1, dtype=np.float64)
    omega_trend = (j_trend * math.pi) / (2.0 * L_trend)
    phi_trend = np.sin(np.outer(xs + L_trend, omega_trend)) / math.sqrt(L_trend)

    w0 = (2.0 * math.pi) / period
    j_per = np.arange(0, m_periodic, dtype=np.float64)
    ang = np.outer(w0 * xs, j_per)
    phi_cos = np.cos(ang)
    phi_sin = np.sin(ang[:, 1:])

    # Precomputed constants for exact two-branch ive(j, a) in native .num:
    # - a <= 30: 70-term exact positive power series
    # - a > 30 : 64-point localized midpoint quadrature on u = sqrt(a) * theta in [0, min(pi*sqrt(a), 9.5)]
    n_k = 70
    k_idx = np.arange(n_k, dtype=np.float64)
    j_col = j_per[:, None]
    k_row = k_idx[None, :]
    ive_exp_jk = j_col + 2.0 * k_row  # (20, 70)
    ive_lgamma_jk = gammaln(k_row + 1.0) + gammaln(j_col + k_row + 1.0)  # (20, 70)
    n_q = 64
    q_mid = (np.arange(n_q, dtype=np.float64) + 0.5) / float(n_q)  # (64,) in (0, 1)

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
        "j_per": j_per,
        "c_per": np.where(j_per > 0, 2.0, 1.0),
        "ive_exp_jk": ive_exp_jk,
        "ive_lgamma_jk": ive_lgamma_jk,
        "q_mid": q_mid,
    }


def load_births_hsgp_data(
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    expected_sha256: str = BIRTHS_USA_SHA256,
) -> dict[str, Any]:
    """Load USA Daily Births HSGP data (`N=7,305`), fetch-only for real NVSS CSV with offline synthetic fallback."""
    if fetch:
        raw = _fetch_cached_bytes(
            BIRTHS_USA_URL,
            "births_usa_1969.csv",
            expected_sha256=expected_sha256,
            cache_dir=cache_dir,
        )
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        births = np.array([float(r["births"]) for r in rows], dtype=np.float64)
        dow = np.array([int(r["day_of_week"]) - 1 for r in rows], dtype=np.int64)
        return _build_births_hsgp_features(births, dow)

    rng = np.random.default_rng(20260902)
    N = 7305
    t = np.arange(N, dtype=np.float64)
    dow = (np.arange(N, dtype=np.int64) + 2) % 7
    dow_effect = np.array([0.0, 0.035, 0.025, 0.020, 0.030, -0.095, -0.145], dtype=np.float64)
    trend = 9.15 + 0.09 * np.sin(2.0 * math.pi * t / 7305.0 - 0.8) + 0.06 * (t / 7305.0)
    seasonal = 0.055 * np.sin(2.0 * math.pi * t / 365.25 - 1.9) + 0.022 * np.cos(4.0 * math.pi * t / 365.25)
    births = np.exp(trend + seasonal + dow_effect[dow] + rng.normal(0.0, 0.035, size=N))
    return _build_births_hsgp_features(births, dow)


# ---------------------------------------------------------------------------
# 3. Six Nations Rugby Hierarchical Poisson (MIT pymc-examples, T=6, N=60)
# ---------------------------------------------------------------------------

# Canonical lexicographic team order matching both embedded and fetched `rugby.csv`.
RUGBY_TEAMS: tuple[str, ...] = ("England", "France", "Ireland", "Italy", "Scotland", "Wales")
_RUGBY_TEAM_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(RUGBY_TEAMS)}

# Historical Six Nations match outcomes (2014–2017, 60 matches; MIT pymc-examples schema:
# home_idx, away_idx, home_score, away_score) indexed in canonical RUGBY_TEAMS order:
# 0=England, 1=France, 2=Ireland, 3=Italy, 4=Scotland, 5=Wales.
_SIX_NATIONS_MATCHES: tuple[tuple[int, int, int, int], ...] = (
    # 2014
    (5, 3, 23, 15), (1, 0, 26, 24), (2, 4, 28, 6),
    (2, 5, 26, 3), (4, 0, 0, 20), (1, 3, 30, 10),
    (5, 1, 27, 6), (3, 4, 20, 21), (0, 2, 13, 10),
    (2, 3, 46, 7), (4, 1, 17, 19), (0, 5, 29, 18),
    (3, 0, 11, 52), (5, 4, 51, 3), (1, 2, 20, 22),
    # 2015
    (5, 0, 16, 21), (3, 2, 3, 26), (1, 4, 15, 8),
    (0, 3, 47, 17), (2, 1, 18, 11), (4, 5, 23, 26),
    (4, 3, 19, 22), (1, 5, 13, 20), (2, 0, 19, 9),
    (5, 2, 23, 16), (0, 4, 25, 13), (3, 1, 0, 29),
    (3, 5, 20, 61), (4, 2, 10, 40), (0, 1, 55, 35),
    # 2016
    (1, 3, 23, 21), (4, 0, 9, 15), (2, 5, 16, 16),
    (1, 2, 10, 9), (5, 4, 27, 23), (3, 0, 9, 40),
    (5, 1, 19, 10), (3, 4, 20, 36), (0, 2, 21, 10),
    (2, 3, 58, 15), (0, 5, 25, 21), (4, 1, 29, 18),
    (5, 3, 67, 14), (2, 4, 35, 25), (1, 0, 21, 31),
    # 2017
    (4, 2, 27, 22), (0, 1, 19, 16), (3, 5, 7, 33),
    (3, 2, 10, 63), (5, 0, 16, 21), (1, 4, 22, 16),
    (4, 5, 29, 13), (2, 1, 19, 9), (0, 3, 36, 15),
    (5, 2, 22, 9), (3, 1, 18, 40), (0, 4, 61, 21),
    (4, 3, 29, 0), (1, 5, 20, 18), (2, 0, 13, 9),
)


def load_six_nations_rugby_data(
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    expected_sha256: str = RUGBY_CSV_SHA256,
) -> dict[str, Any]:
    """Load Six Nations Rugby data (`N=60`, `T=6`) with identical canonical team ordering offline & fetched."""
    if fetch:
        raw = _fetch_cached_bytes(
            RUGBY_CSV_URL,
            "rugby.csv",
            expected_sha256=expected_sha256,
            cache_dir=cache_dir,
        )
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        teams = tuple(sorted({r["home_team"] for r in rows} | {r["away_team"] for r in rows}))
        if teams != RUGBY_TEAMS:
            raise ValueError(f"unexpected Six Nations teams in rugby.csv: {teams!r} != {RUGBY_TEAMS!r}")
        home_idx = np.array([_RUGBY_TEAM_TO_IDX[r["home_team"]] for r in rows], dtype=np.int64)
        away_idx = np.array([_RUGBY_TEAM_TO_IDX[r["away_team"]] for r in rows], dtype=np.int64)
        home_score = np.array([int(r["home_score"]) for r in rows], dtype=np.int64)
        away_score = np.array([int(r["away_score"]) for r in rows], dtype=np.int64)
        return {
            "N": int(len(rows)),
            "T": len(RUGBY_TEAMS),
            "teams": RUGBY_TEAMS,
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
    is_early = obs_years[None, :] <= years[:, None]
    n_early = np.sum(is_early, axis=1).astype(np.float64)
    n_late = np.sum(~is_early, axis=1).astype(np.float64)
    sum_y_early = np.sum(np.where(is_early, obs_counts[None, :], 0.0), axis=1)
    sum_y_late = np.sum(np.where(~is_early, obs_counts[None, :], 0.0), axis=1)
    const_pois = float(-np.sum(gammaln(obs_counts + 1.0)))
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
        "const_pois": const_pois,
    }


# ---------------------------------------------------------------------------
# 5 & 13. UCI Statlog German Credit Numeric (CC BY 4.0, N=1000, P=24 -> 25)
# ---------------------------------------------------------------------------


def _standardize_german_credit(X_raw: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    X_raw = np.asarray(X_raw, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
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
    expected_sha256: str = UCI_GERMAN_CREDIT_SHA256,
) -> dict[str, Any]:
    """Load German Credit Numeric (`N=1000, X_aug=(1000, 25)`), matching TFP `inference_gym` preprocessing."""
    if fetch:
        raw = _fetch_cached_bytes(
            UCI_GERMAN_CREDIT_URL,
            "german.data-numeric",
            expected_sha256=expected_sha256,
            cache_dir=cache_dir,
        )
        mat = np.loadtxt(io.BytesIO(raw), dtype=np.float64)
        X_raw = mat[:, :24]
        uci_code = mat[:, 24]
        tfds_label = (uci_code == 1.0).astype(np.float64)
        labels = 1.0 - tfds_label
        return _standardize_german_credit(X_raw, labels)

    rng = np.random.default_rng(20260905)
    N, P_raw = 1000, 24
    X_raw = rng.standard_normal((N, P_raw))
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
    """Deterministic Apache-2.0 synthetic semi-supervised HMM data (clean swap over European Dipper)."""
    rng = np.random.default_rng(20260908)
    K = 3
    V = 10
    N_sup = 100
    N_unsup = 500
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
        "N_sup_m1": N_sup - 1,
        "N_unsup": N_unsup,
        "sup_cats": sup_cats,
        "sup_cats_prev": sup_cats[:-1].copy(),
        "sup_cats_next": sup_cats[1:].copy(),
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
        "Tm1": T - 1,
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
        "Tm1": T - 1,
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
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N = int(coords.shape[0])
    extents = np.ones(N, dtype=np.float64)

    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))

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


# ---------------------------------------------------------------------------
# JSON-serializable data payload builder for native `.num` binding
# ---------------------------------------------------------------------------


def num_data_for_case(case_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """Return the exact JSON-serializable data dict required to bind `models/num/{case_id}.num`."""
    if case_id == "v09_pymc_mmm":
        return {
            "T": int(data["T"]),
            "L": int(data["l_max"]),
            "C_ch": 2,
            "K_ctrl": 3,
            "K_four": 4,
            "y_s": np.asarray(data["y_s"], dtype=np.float64).tolist(),
            "X_lag_0": np.asarray(data["X_lag_0"], dtype=np.float64).tolist(),
            "X_lag_1": np.asarray(data["X_lag_1"], dtype=np.float64).tolist(),
            "C": np.asarray(data["C"], dtype=np.float64).tolist(),
            "F": np.asarray(data["F"], dtype=np.float64).tolist(),
            "prior_sigma": np.asarray(data["prior_sigma"], dtype=np.float64).tolist(),
        }
    if case_id == "v09_births_hsgp":
        return {
            "N": int(data["N"]),
            "M_tr": int(data["m_trend"]),
            "M_per": int(data["m_periodic"]),
            "M_sin": int(data["m_periodic"]) - 1,
            "D_dow": 7,
            "D_nm": 6,
            "K_ser": int(np.asarray(data["ive_exp_jk"]).shape[1]),
            "Q_pts": int(np.asarray(data["q_mid"]).shape[0]),
            "y": np.asarray(data["y"], dtype=np.float64).tolist(),
            "dow": np.asarray(data["dow"], dtype=np.int64).tolist(),
            "omega_trend": np.asarray(data["omega_trend"], dtype=np.float64).tolist(),
            "phi_trend": np.asarray(data["phi_trend"], dtype=np.float64).tolist(),
            "phi_cos": np.asarray(data["phi_cos"], dtype=np.float64).tolist(),
            "phi_sin": np.asarray(data["phi_sin"], dtype=np.float64).tolist(),
            "ls_trend_mu": float(data["ls_trend_mu"]),
            "ls_year_mu": float(data["ls_year_mu"]),
            "j_per": np.asarray(data["j_per"], dtype=np.float64).tolist(),
            "c_per": np.asarray(data["c_per"], dtype=np.float64).tolist(),
            "ive_exp_jk": np.asarray(data["ive_exp_jk"], dtype=np.float64).tolist(),
            "ive_lgamma_jk": np.asarray(data["ive_lgamma_jk"], dtype=np.float64).tolist(),
            "q_mid": np.asarray(data["q_mid"], dtype=np.float64).tolist(),
        }
    if case_id == "v09_six_nations_rugby":
        return {
            "N": int(data["N"]),
            "T": int(data["T"]),
            "home_idx": np.asarray(data["home_idx"], dtype=np.int64).tolist(),
            "away_idx": np.asarray(data["away_idx"], dtype=np.int64).tolist(),
            "home_score": np.asarray(data["home_score"], dtype=np.int64).tolist(),
            "away_score": np.asarray(data["away_score"], dtype=np.int64).tolist(),
        }
    if case_id == "v09_coal_mining_disasters":
        return {
            "T": int(data["T"]),
            "n_early": np.asarray(data["n_early"], dtype=np.float64).tolist(),
            "n_late": np.asarray(data["n_late"], dtype=np.float64).tolist(),
            "sum_y_early": np.asarray(data["sum_y_early"], dtype=np.float64).tolist(),
            "sum_y_late": np.asarray(data["sum_y_late"], dtype=np.float64).tolist(),
            "const_pois": float(data["const_pois"]),
        }
    if case_id == "v09_german_credit_sparse_logistic":
        return {
            "N": int(data["N"]),
            "P": int(data["P"]),
            "X": np.asarray(data["X"], dtype=np.float64).tolist(),
            "y": np.asarray(data["y"], dtype=np.int64).tolist(),
        }
    if case_id == "v09_efron_morris_baseball":
        return {
            "N": int(data["N"]),
            "at_bats": np.asarray(data["at_bats"], dtype=np.int64).tolist(),
            "hits": np.asarray(data["hits"], dtype=np.int64).tolist(),
        }
    if case_id == "v09_ucb_admit_glmm":
        return {
            "N": int(data["N"]),
            "D_dept": int(data["n_dept"]),
            "M": 2,
            "dept": np.asarray(data["dept"], dtype=np.int64).tolist(),
            "male": np.asarray(data["male"], dtype=np.float64).tolist(),
            "applications": np.asarray(data["applications"], dtype=np.int64).tolist(),
            "admit": np.asarray(data["admit"], dtype=np.int64).tolist(),
        }
    if case_id == "v09_semi_supervised_hmm":
        return {
            "N_sup": int(data["N_sup"]),
            "N_sup_m1": int(data["N_sup"]) - 1,
            "N_unsup": int(data["N_unsup"]),
            "K": int(data["K"]),
            "K_prev": int(data["K"]),
            "V": int(data["V"]),
            "sup_cats": np.asarray(data["sup_cats"], dtype=np.int64).tolist(),
            "sup_cats_prev": np.asarray(data["sup_cats"][:-1], dtype=np.int64).tolist(),
            "sup_cats_next": np.asarray(data["sup_cats"][1:], dtype=np.int64).tolist(),
            "sup_words": np.asarray(data["sup_words"], dtype=np.int64).tolist(),
            "unsup_words": np.asarray(data["unsup_words"], dtype=np.int64).tolist(),
            "trans_alpha": np.asarray(data["trans_alpha"], dtype=np.float64).tolist(),
            "emit_alpha": np.asarray(data["emit_alpha"], dtype=np.float64).tolist(),
        }
    if case_id == "v09_brownian_motion_missing":
        return {
            "T": int(data["T"]),
            "N_obs": int(data["N_obs"]),
            "obs_indices": np.asarray(data["obs_indices"], dtype=np.int64).tolist(),
            "obs_values": np.asarray(data["obs_values"], dtype=np.float64).tolist(),
        }
    if case_id == "v09_lorenz_bridge":
        return {
            "T": int(data["T"]),
            "S": 3,
            "N_obs": int(data["N_obs"]),
            "step_size": float(data["step_size"]),
            "obs_indices": np.asarray(data["obs_indices"], dtype=np.int64).tolist(),
            "obs_y": np.asarray(data["obs_y"], dtype=np.float64).tolist(),
        }
    if case_id == "v09_synthetic_irt":
        return {
            "N": int(data["N"]),
            "S": int(data["num_students"]),
            "Q": int(data["num_questions"]),
            "student_ids": np.asarray(data["student_ids"], dtype=np.int64).tolist(),
            "question_ids": np.asarray(data["question_ids"], dtype=np.int64).tolist(),
            "correct": np.asarray(data["correct"], dtype=np.int64).tolist(),
        }
    if case_id == "v09_synthetic_lgcp":
        return {
            "N": int(data["N"]),
            "CoordDim": 2,
            "coords": np.asarray(data["coords"], dtype=np.float64).tolist(),
            "log_extents": np.asarray(data["log_extents"], dtype=np.float64).tolist(),
            "counts": np.asarray(data["counts"], dtype=np.int64).tolist(),
            "mean_log_intensity": float(data["mean_log_intensity"]),
        }
    if case_id == "v09_german_credit_probit":
        return {
            "N": int(data["N"]),
            "P": int(data["P"]),
            "X": np.asarray(data["X"], dtype=np.float64).tolist(),
            "y": np.asarray(data["y"], dtype=np.float64).tolist(),
        }
    raise KeyError(f"unknown v09_pymc_jax case_id {case_id!r}")


__all__ = [
    "BASEBALL_TSV_URL",
    "BIRTHS_USA_SHA256",
    "BIRTHS_USA_URL",
    "COAL_DISASTER_DATA",
    "DEFAULT_CACHE_DIR",
    "EFRON_MORRIS_PLAYERS",
    "MMM_EXAMPLE_SHA256",
    "MMM_EXAMPLE_URL",
    "RUGBY_CSV_SHA256",
    "RUGBY_CSV_URL",
    "RUGBY_TEAMS",
    "UCB_ADMIT_TABLE",
    "UCI_GERMAN_CREDIT_SHA256",
    "UCI_GERMAN_CREDIT_URL",
    "UPSTREAM_DATASET_SHA256",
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
    "num_data_for_case",
]
