"""Factor library, factor research (the "factor hunt") and the return forecast.

Every factor is a DataFrame (month-end date x sector) of scores known at that month-end.
Higher score = expected to outperform the Nifty 50 next month.

Research question per factor: does today's score predict next month's relative return?
Measured with the information coefficient (IC): the rank correlation, across sectors, between
the score at t and the relative return in t+1 (Grinold and Kahn).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from loaders import macro_shocks

# Human-readable catalogue: family, economic rationale
CATALOGUE = {
    "momentum_12_1": ("Price", "Winners keep winning for months (Jegadeesh-Titman; industry momentum: Moskowitz-Grinblatt)"),
    "reversal_1m": ("Price", "Last month's extreme moves partly reverse (liquidity, overreaction)"),
    "trend_10m": ("Price", "Price above its 10-month average signals an uptrend (time-series momentum)"),
    "low_vol": ("Risk", "Calmer sectors earn better risk-adjusted returns (low-volatility anomaly)"),
    "valuation": ("Valuation", "Sectors cheap vs their own P/E history tend to mean-revert upward"),
}
MACRO_RATIONALE = {
    "cpi_yoy": "Inflation surprises hit margins and demand unevenly across sectors",
    "wpi_yoy": "Input-cost (wholesale) inflation squeezes processors, helps producers",
    "repo_rate": "Policy rate moves change funding costs and credit demand",
    "gsec_10y": "Long yields drive discount rates and bank treasury gains/losses",
    "iip_yoy": "Industrial activity drives cyclicals (metals, infra, capital goods)",
    "fii_net_cr": "Foreign flows concentrate in large financials and liquid names",
    "rain_dev_pct": "Monsoon drives rural demand (FMCG, autos, fertilisers)",
    "india_vix": "Risk-off episodes favour defensives",
    "usd_inr": "Weaker rupee helps exporters (IT, pharma), hurts importers",
    "brent": "Crude helps upstream energy, hurts autos, paints, aviation",
    "gold_usd": "Gold proxies global risk appetite and inflation hedging",
    "us_10y": "US yields drive foreign flows and global valuations",
}


# ----------------------------------------------------------------------------- helpers
def zscore_xs(df: pd.DataFrame) -> pd.DataFrame:
    z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)
    return z.clip(-3, 3)


def ols_nw(y: np.ndarray, X: np.ndarray, lags: int = 3):
    """OLS with Newey-West (HAC) standard errors. X includes a constant column."""
    mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
    y, X = y[mask], X[mask]
    n, k = X.shape
    if n <= k + 5:
        return None
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    S = (X * u[:, None]).T @ (X * u[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * u[L:, None]).T @ (X[:-L] * u[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    r2 = 1 - (u @ u) / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return dict(beta=b, se=se, t=b / np.where(se == 0, np.nan, se), r2=r2, n=n)


# ----------------------------------------------------------------------------- factor library
def rolling_beta_t(rel: pd.DataFrame, shock: pd.Series, window: int, min_obs: int = 36):
    """Rolling beta (per 1-sd shock) and its t-stat for every sector, using data up to each month."""
    sh = shock.reindex(rel.index)
    beta = pd.DataFrame(index=rel.index, columns=rel.columns, dtype=float)
    tst = beta.copy()
    xs = sh.values
    for i in range(min_obs, len(rel) + 1):
        lo = max(0, i - window)
        x = xs[lo:i]
        for j, s in enumerate(rel.columns):
            y = rel[s].values[lo:i]
            m = ~(np.isnan(x) | np.isnan(y))
            n = m.sum()
            if n < min_obs or np.nanstd(x[m]) == 0:
                continue
            xm, ym = x[m] - x[m].mean(), y[m] - y[m].mean()
            b = (xm @ ym) / (xm @ xm)
            resid = ym - b * xm
            se = np.sqrt((resid @ resid) / (n - 2) / (xm @ xm))
            beta.iloc[i - 1, j] = b * x[m].std()
            tst.iloc[i - 1, j] = b / se if se > 0 else np.nan
    return beta, tst


def mapped_sectors(var: str, sectors: list[str]) -> list[str]:
    m = config.SECTOR_FACTOR_MAP.get(var, "all")
    return list(sectors) if m == "all" else [s for s in m if s in sectors]


def macro_factor(rel: pd.DataFrame, shock: pd.Series, window: int, var: str = "", trend: int = 3,
                 min_obs: int = 36, use_map: bool = True) -> pd.DataFrame:
    """Sector's rolling beta to a macro shock x the shock's recent standardised trend.

    'If inflation has been rising and FMCG historically falls when inflation rises, score FMCG low.'
    Two-part test: a sector is scored only if (1) the sector-factor map says the link makes economic
    sense and (2) its own recent history shows the link (|t| > MAP_T_MIN). Other sectors score 0 (neutral).
    """
    beta, tst = rolling_beta_t(rel, shock, window, min_obs)
    sh = shock.reindex(rel.index)
    tr = sh.rolling(trend).mean() / sh.expanding(min_periods=24).std().replace(0, np.nan)
    score = beta.mul(tr, axis=0)
    if use_map:
        allowed = mapped_sectors(var, list(rel.columns))
        keep = (tst.abs() > config.MAP_T_MIN)
        for s in rel.columns:
            if s not in allowed:
                keep[s] = False
        ok_rows = score.notna().any(axis=1)
        score = score.where(keep, 0.0).where(ok_rows)
    return score


def link_table(rel: pd.DataFrame, macro: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full-sample evidence for the heatmap: t-stat of each sector's same-month beta on each macro shock,
    and whether the pair is in the sector-factor map."""
    sh = macro_shocks(macro).reindex(rel.index)
    cols = [c for c in sh.columns if sh[c].notna().sum() >= 48 and sh[c].std() > 0]
    t = pd.DataFrame(index=rel.columns, columns=cols, dtype=float)
    for c in cols:
        for s in rel.columns:
            d = pd.concat([rel[s], sh[c]], axis=1).dropna()
            res = ols_nw(d.iloc[:, 0].values, np.column_stack([np.ones(len(d)), d.iloc[:, 1].values]), lags=3)
            if res:
                t.loc[s, c] = res["t"][1]
    mapped = pd.DataFrame({c: [s in mapped_sectors(c, list(rel.columns)) for s in rel.columns] for c in cols},
                          index=rel.columns)
    return t, mapped


def build_factors(prices: pd.DataFrame, macro: pd.DataFrame, valuations: pd.DataFrame | None = None,
                  bench: str = "Nifty 50", beta_window: int | None = None,
                  use_map: bool = True) -> dict[str, pd.DataFrame]:
    beta_window = beta_window or config.DEFAULTS["beta_window"]
    sectors = [c for c in config.SECTORS if c in prices.columns]
    r = prices[sectors].pct_change()
    rel = r.sub(prices[bench].pct_change(), axis=0)
    f = {
        "momentum_12_1": ((1 + r).rolling(11).apply(np.prod, raw=True) - 1).shift(1),
        "reversal_1m": -r,
        "trend_10m": prices[sectors] / prices[sectors].rolling(10).mean() - 1,
        "low_vol": -r.rolling(12).std(),
    }
    if valuations is not None:
        v = valuations.reindex(prices.index)[[s for s in sectors if s in valuations.columns]]
        f["valuation"] = -(v - v.rolling(60, min_periods=36).mean()) / v.rolling(60, min_periods=36).std()
    sh = macro_shocks(macro).reindex(rel.index)
    for col in sh.columns:
        if use_map and not mapped_sectors(col, sectors):
            continue                      # no sector is mapped to this variable
        if sh[col].notna().sum() >= 48 and sh[col].std() > 0:
            f[f"macro_{col}"] = macro_factor(rel, sh[col], beta_window, var=col, use_map=use_map)
    return f


def describe(name: str) -> tuple[str, str]:
    if name.startswith("macro_"):
        k = name[6:]
        return "Macro", MACRO_RATIONALE.get(k, f"Sector sensitivity to {k}")
    return CATALOGUE.get(name, ("Other", ""))


# ----------------------------------------------------------------------------- research
def relative_returns(prices: pd.DataFrame, bench: str = "Nifty 50") -> pd.DataFrame:
    sectors = [c for c in config.SECTORS if c in prices.columns]
    r = prices[sectors].pct_change()
    return r.sub(prices[bench].pct_change(), axis=0)


def ic_series(score: pd.DataFrame, rel: pd.DataFrame) -> pd.Series:
    """IC_t = Spearman rank correlation across sectors between score(t) and relative return(t+1).
    Stored at date t+1 (the date it becomes known)."""
    nxt = rel.shift(-1)
    s_rank = score.rank(axis=1)
    n_rank = nxt.reindex(score.index).rank(axis=1)
    ic = s_rank.corrwith(n_rank, axis=1, method="pearson")
    ok = score.notna().sum(axis=1) >= 5
    return ic.where(ok).shift(1)


def _quantile_spread(score: pd.DataFrame, rel: pd.DataFrame, k: int = 3) -> pd.Series:
    """Next-month return of the top-k minus bottom-k sectors by score (stored at t+1)."""
    nxt = rel.shift(-1)
    out = {}
    for d in score.index:
        s = score.loc[d].dropna()
        if len(s) < 2 * k or d not in nxt.index:
            continue
        out[d] = nxt.loc[d, s.nlargest(k).index].mean() - nxt.loc[d, s.nsmallest(k).index].mean()
    return pd.Series(out).shift(1)


def screen(factors: dict[str, pd.DataFrame], rel: pd.DataFrame, is_end: str | None = None,
           cost_bps: float = 20, t_hurdle: float = 2.0) -> pd.DataFrame:
    """The factor hunt: in-sample vs out-of-sample IC and long-short spread for every factor."""
    is_end = pd.Timestamp(is_end or config.DEFAULTS["is_end"])
    rows = []
    for name, sc in factors.items():
        ic = ic_series(sc, rel).dropna()
        sp = _quantile_spread(sc, rel).dropna()
        to = (zscore_xs(sc).diff().abs().mean(axis=1) / 4).mean()  # rough turnover proxy
        sp_net = sp - 2 * to * cost_bps / 1e4
        fam, why = describe(name)
        row = {"Factor": name, "Family": fam, "Rationale": why}
        for lab, sl in [("IS", ic.index <= is_end), ("OOS", ic.index > is_end)]:
            x = ic[sl]
            row[f"{lab} mean IC"] = x.mean() if len(x) else np.nan
            row[f"{lab} IC t"] = x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 6 and x.std() > 0 else np.nan
            row[f"{lab} months"] = len(x)
        for lab, sl in [("IS", sp_net.index <= is_end), ("OOS", sp_net.index > is_end)]:
            x = sp_net[sl]
            row[f"{lab} spread %/yr"] = 1200 * x.mean() if len(x) else np.nan
        passed = (row["IS IC t"] or 0) > t_hurdle and (row["OOS mean IC"] or 0) > 0
        row["Verdict"] = "Pass" if passed else ("Watch" if (row["IS IC t"] or 0) > 1 else "Fail")
        rows.append(row)
    return pd.DataFrame(rows).set_index("Factor").sort_values("IS IC t", ascending=False)


# ----------------------------------------------------------------------------- forecast
def factor_weights(factors: dict[str, pd.DataFrame], rel: pd.DataFrame, window: int | None = None,
                   allowed: list[str] | None = None) -> pd.DataFrame:
    """Each factor's weight at each date = its trailing mean IC, shrunk and floored at zero.

    Only past ICs are used, so factors earn weight by working and lose it when they stop.
    """
    window = window or config.DEFAULTS["ic_window"]
    out = {}
    for name, sc in factors.items():
        if allowed is not None and name not in allowed:
            continue
        ic = ic_series(sc, rel)
        m = ic.rolling(window, min_periods=24).mean()
        n = ic.rolling(window, min_periods=24).count()
        out[name] = (m * n / (n + 12)).clip(lower=0)   # shrink toward zero when history is short
    return pd.DataFrame(out)


def forecast_alpha(factors: dict[str, pd.DataFrame], weights: pd.DataFrame, rel: pd.DataFrame,
                   cap: float | None = None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Grinold's rule: alpha = IC x volatility x score, summed over factors.

    Returns (alpha: date x sector, monthly expected return vs Nifty 50; contributions per factor).
    """
    cap = cap or config.DEFAULTS["alpha_cap"]
    vol = rel.rolling(36, min_periods=24).std()
    total, contrib = None, {}
    for name in weights.columns:
        sc = factors[name].astype(float)
        if name.startswith("macro_"):   # unmapped sectors are 0 = neutral: scale, don't demean
            z = sc.div(sc.abs().replace(0, np.nan).mean(axis=1), axis=0).clip(-3, 3).reindex(rel.index)
        else:
            z = zscore_xs(sc).reindex(rel.index)
        c = z.mul(weights[name].reindex(rel.index), axis=0) * vol
        contrib[name] = c
        total = c.fillna(0) if total is None else total.add(c.fillna(0))
    if total is None:
        return pd.DataFrame(0.0, index=rel.index, columns=rel.columns), {}
    return total.clip(-cap, cap), contrib
