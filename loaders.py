"""Data layer: month-end prices, macro series, valuations and asset returns.

Tried in this order:
1. Your CSVs in data/ (most robust)
   - data/prices.csv      : date + one column per sector name and "Nifty 50" (daily or monthly closes)
   - data/macro_india.csv : date + official macro columns (see config.py)
   - data/valuations.csv  : date + "<Sector> PE" columns (optional)
2. Yahoo Finance via yfinance (needs internet; cached to data/cache_*.csv)
3. Demo mode: synthetic data so the tool runs anywhere. NEVER report demo numbers.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import config

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = HERE  # CSV files sit next to the code


def _path(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def to_month_end(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_index().resample("ME").last()


def _yf_download(tickers: dict, start: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(list(tickers.values()), start=start, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data (no internet, or symbols changed)")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close.rename(columns={v: k for k, v in tickers.items()})
    keep = [k for k in tickers if k in close.columns and close[k].notna().any()]
    missing = sorted(set(tickers) - set(keep))
    if missing:
        print(f"[data] warning: no data for {missing}")
    return close[keep]


# ----------------------------------------------------------------------------- loaders
def load_prices(start: str | None = None) -> tuple[pd.DataFrame, str]:
    start = start or config.DEFAULTS["start"]
    names = list(config.SECTORS) + list(config.BENCHMARK)
    if os.path.exists(_path("prices.csv")):
        df = pd.read_csv(_path("prices.csv"), parse_dates=[0], index_col=0)
        return to_month_end(df[[c for c in names if c in df.columns]]).loc[start:], "csv"
    try:
        df = _yf_download({**config.SECTORS, **config.BENCHMARK}, start)
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(_path("cache_prices.csv"))
        return to_month_end(df), "yahoo"
    except Exception as e:  # noqa: BLE001
        print(f"[data] Yahoo download failed: {e}")
        if os.path.exists(_path("cache_prices.csv")):
            df = pd.read_csv(_path("cache_prices.csv"), parse_dates=[0], index_col=0)
            return to_month_end(df).loc[start:], "yahoo-cache"
    return None, "none"


def load_macro(start: str | None = None) -> tuple[pd.DataFrame, str]:
    start = start or config.DEFAULTS["start"]
    parts, label = [], []
    if os.path.exists(_path("macro_india.csv")):
        off = pd.read_csv(_path("macro_india.csv"), parse_dates=["date"], index_col="date")
        parts.append(to_month_end(off.apply(pd.to_numeric, errors="coerce")))
        label.append("csv")
    have = set(parts[0].columns) if parts else set()
    want = {k: v for k, v in config.MARKET_MACRO.items() if k not in have}
    if have:   # a local macro file is the single source of truth: no extra downloads,
        want = {}  # so the web app shows exactly the series used in the report
    try:
        if not want:
            raise RuntimeError("all market series already in CSV")
        mk = _yf_download(want, start)
        os.makedirs(DATA_DIR, exist_ok=True)
        mk.to_csv(_path("cache_macro.csv"))
        parts.append(to_month_end(mk))
        label.append("yahoo")
    except Exception as e:  # noqa: BLE001
        print(f"[data] Yahoo macro download skipped/failed: {e}")
        if want and os.path.exists(_path("cache_macro.csv")):
            parts.append(to_month_end(pd.read_csv(_path("cache_macro.csv"), parse_dates=[0], index_col=0)))
            label.append("yahoo-cache")
    if not parts:
        return None, "none"
    macro = pd.concat(parts, axis=1).sort_index().loc[start:]
    return macro.ffill(limit=2), "+".join(label)


def load_valuations(start: str | None = None) -> pd.DataFrame | None:
    if not os.path.exists(_path("valuations.csv")):
        return None
    v = pd.read_csv(_path("valuations.csv"), parse_dates=[0], index_col=0)
    v.columns = [c.replace(" PE", "") for c in v.columns]
    return to_month_end(v).loc[start or config.DEFAULTS["start"]:]


def load_all(start: str | None = None, demo: bool = False):
    """Returns dict(prices, macro, valuations, source). Falls back to demo data."""
    if not demo:
        prices, ps = load_prices(start)
        macro, ms = load_macro(start)
        if prices is not None and macro is not None:
            return dict(prices=prices, macro=macro, valuations=load_valuations(start),
                        source=f"prices: {ps} | macro: {ms}", demo=False)
    p, m, v = demo_data(start or config.DEFAULTS["start"])
    return dict(prices=p, macro=m, valuations=v, source="demo (synthetic)", demo=True)


# ----------------------------------------------------------------------------- transforms
def macro_shocks(macro: pd.DataFrame) -> pd.DataFrame:
    """Monthly macro shocks, shifted so row t holds only what was public at the end of month t."""
    out = {}
    for col in macro.columns:
        s = macro[col].astype(float)
        how = config.MACRO_TRANSFORM.get(col, "diff")
        if how == "logret":
            ch = np.log(s).diff()
        elif how == "level":
            ch = s
        else:
            ch = s.diff()
        out[col] = ch.shift(config.PUBLICATION_LAG.get(col, 0))
    return pd.DataFrame(out)


def asset_returns(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns for every investable asset: sectors, Gold, G-Sec, Cash (+ Nifty 50 for reference)."""
    r = prices.pct_change()
    idx = r.index
    m = macro.reindex(idx).ffill()
    if "gold_usd" in m and "usd_inr" in m:
        r["Gold"] = (m["gold_usd"] * m["usd_inr"]).pct_change()
    if "gsec_10y" in m:
        y = m["gsec_10y"] / 100
        r["G-Sec"] = y.shift(1) / 12 - config.GSEC_DURATION * y.diff()
    cash = m["repo_rate"] / 1200 if "repo_rate" in m else pd.Series(0.005, index=idx)
    r["Cash"] = cash.shift(1)        # rate known at the start of the month
    return r


# ----------------------------------------------------------------------------- demo
def demo_data(start: str = "2012-01-01", seed: int = 7):
    """Synthetic prices, macro and valuations with built-in, KNOWN relationships.

    Some relationships are tradable (lagged), some only contemporaneous, some absent, so the
    factor research has something to find and something to reject. All numbers are fake.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, "2026-10-31", freq="ME")
    n = len(idx)

    def ar1(phi, sd, x0=0.0):
        x = np.zeros(n)
        x[0] = x0
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.normal(0, sd)
        return x

    def mr(level, phi, shocks):   # mean-reverting level driven by persistent shocks
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + shocks[t]
        return level + x

    cpi = mr(5.0, 0.97, ar1(0.5, 0.25))
    wpi = mr(3.0, 0.95, ar1(0.6, 0.6))
    repo = np.round(np.clip(6.5 + 0.5 * (cpi - 5) + np.cumsum(rng.normal(0, 0.06, n)), 4, 8) * 4) / 4
    gsec = np.clip(repo + 0.9 + ar1(0.85, 0.12), 5, 9.5)
    iip = 4 + ar1(0.7, 1.8)
    vix = np.clip(16 + ar1(0.8, 2.5), 10, 45)
    inr = 60 * np.exp(np.cumsum(rng.normal(0.002, 0.012, n)))
    brent = 70 * np.exp(np.cumsum(ar1(0.2, 0.08)))
    gold = 1300 * np.exp(np.cumsum(rng.normal(0.004, 0.035, n)))
    us10 = mr(2.5, 0.98, rng.normal(0, 0.18, n))
    fii = ar1(0.4, 12000)
    rain = np.where(np.isin(idx.month, [6, 7, 8, 9]), rng.normal(0, 12, n), 0.0)
    macro = pd.DataFrame(dict(cpi_yoy=cpi, wpi_yoy=wpi, repo_rate=repo, gsec_10y=gsec, iip_yoy=iip,
                              fii_net_cr=fii, rain_dev_pct=rain, india_vix=vix, usd_inr=inr,
                              brent=brent, gold_usd=gold, us_10y=us10), index=idx)
    sh = macro_shocks(macro).fillna(0.0)
    z = (sh - sh.mean()) / sh.std()

    sectors = list(config.SECTORS)
    beta_mkt = dict(zip(sectors, [1.15, 0.8, 0.6, 1.0, 0.65, 1.3, 0.95, 1.5, 1.05, 1.4]))
    # contemporaneous sensitivities (explain but cannot be traded)
    same = {"Bank": {"repo_rate": -0.010, "fii_net_cr": 0.006}, "IT": {"usd_inr": 0.012},
            "FMCG": {"wpi_yoy": -0.006}, "Auto": {"brent": -0.006}, "Pharma": {"usd_inr": 0.008},
            "Metal": {"brent": 0.010, "iip_yoy": 0.006}, "Energy": {"brent": 0.008},
            "Realty": {"repo_rate": -0.012}, "Infra": {"iip_yoy": 0.005}, "PSU Bank": {"fii_net_cr": 0.008}}
    # lagged sensitivities (tradable, deliberately small)
    lagged = {"Realty": {"gsec_10y": -0.006}, "FMCG": {"rain_dev_pct": 0.005},
              "Auto": {"rain_dev_pct": 0.004}, "Metal": {"wpi_yoy": 0.004}, "Bank": {"gsec_10y": -0.003}}
    mkt = rng.normal(0.009, 0.045, n) - 0.008 * z["india_vix"].values + 0.004 * z["fii_net_cr"].values
    drift = {s: ar1(0.85, 0.003) for s in sectors}          # persistent sector drift -> momentum works
    rets = {}
    for s in sectors:
        r = beta_mkt[s] * mkt + drift[s] + rng.normal(0, 0.035, n)
        for k, b in same.get(s, {}).items():
            r += b * z[k].values
        for k, b in lagged.get(s, {}).items():
            r += b * np.r_[0, z[k].values[:-1]]
        rets[s] = r
    rets = pd.DataFrame(rets, index=idx)
    rets["Nifty 50"] = mkt + rng.normal(0, 0.006, n)
    prices = 1000 * (1 + rets).cumprod()

    # valuations: P/E mean-reverts and is high after strong runs (so cheap sectors do slightly better)
    val = {}
    for s in sectors:
        cum = rets[s].rolling(24, min_periods=1).sum()
        val[s] = 22 * np.exp(0.8 * (cum - cum.mean()) + ar1(0.9, 0.03))
    return prices, macro, pd.DataFrame(val, index=idx)
