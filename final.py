"""Final, simplified study.

Four portfolios, all rebalanced monthly from the same data:
  1. Nifty 50                      - passive equity benchmark
  2. Fixed mix                     - 60% equity (equal across 10 sectors), 25% G-Sec, 10% gold, 5% cash
  3. Faber trend rule              - fixed mix, but each asset is held only while its price is above its
                                     10-month moving average; otherwise that slice goes to cash (Faber, 2007)
  4. Factor-tilted mix (ours)      - fixed mix, with the 60% equity tilted towards sectors with the best
                                     combined score on six factors

Attribution: (2) - (1) = gain from diversification; (4) - (2) = gain from the factor tilts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config, factors as fx, optimize as opt
from loaders import asset_returns

FINAL_FACTORS = ["momentum_12_1", "low_vol", "macro_gsec_10y", "macro_repo_rate",
                 "macro_usd_inr", "macro_brent", "macro_cpi_yoy"]
PORTFOLIOS = ["Nifty 50", "Fixed mix", "Faber trend rule", "Factor-tilted mix"]


class FinalStudy:
    def __init__(self, prices, macro, *, tilt_strength=0.5, risk_cap=0.12, band=0.02, cost_bps=20,
                 start="2018-01-01", use_map=True, factor_list=None):
        self.prices, self.macro = prices, macro
        self.k, self.cap, self.band, self.cost = tilt_strength, risk_cap, band, cost_bps / 1e4
        self.start = pd.Timestamp(start)
        self.sectors = [s for s in config.SECTORS if s in prices.columns]
        self.rets = asset_returns(prices, macro)
        self.risky = self.sectors + [a for a in config.DIVERSIFIERS if a in self.rets and self.rets[a].notna().sum() > 36]
        self.assets = self.risky + [config.CASH]
        self.ref = opt.reference_weights(self.assets, self.sectors)
        self.rel = fx.relative_returns(prices)
        allf = fx.build_factors(prices, macro, None, use_map=use_map)
        want = factor_list or FINAL_FACTORS
        # use the 10-year yield if available, otherwise the repo rate (not both)
        if "macro_gsec_10y" in allf and "macro_repo_rate" in want and "macro_gsec_10y" in want:
            want = [f for f in want if f != "macro_repo_rate"]
        self.factors = {k: v for k, v in allf.items() if k in want}
        self.fweights = fx.factor_weights(self.factors, self.rel)
        self.score = self._composite()
        # price index for every risky asset (for the trend rule)
        self.level = (1 + self.rets[self.risky].fillna(0)).cumprod()

    # ------------------------------------------------------------------ signals
    def _composite(self) -> pd.DataFrame:
        """Composite sector score = IC-weighted average of factor z-scores (0 when no factor has worked)."""
        tot = pd.DataFrame(0.0, index=self.rel.index, columns=self.sectors)
        wsum = pd.Series(0.0, index=self.rel.index)
        for name, sc in self.factors.items():
            sc = sc.astype(float)
            if name.startswith("macro_"):
                z = sc.div(sc.abs().replace(0, np.nan).mean(axis=1), axis=0).clip(-3, 3)
            else:
                z = fx.zscore_xs(sc)
            w = self.fweights[name].reindex(self.rel.index).fillna(0)
            tot = tot.add(z.reindex(self.rel.index).fillna(0).mul(w, axis=0), fill_value=0)
            wsum = wsum + w
        return tot.div(wsum.replace(0, np.nan), axis=0).fillna(0.0).clip(-3, 3)

    # ------------------------------------------------------------------ target weights
    def _risk_cap(self, w: pd.Series, d) -> pd.Series:
        if not self.cap:
            return w
        hist = self.rets.loc[:d, self.risky].tail(60).dropna()
        if len(hist) < 36:
            return w
        cov = opt.ledoit_wolf(hist)
        v = opt.port_vol(w, cov)
        if v > self.cap:
            w = w.copy()
            w[self.risky] *= self.cap / v
            w[config.CASH] = 1 - w[self.risky].sum()
        return w

    def target(self, name: str, d) -> pd.Series:
        w = self.ref.copy()
        if name == "Faber trend rule":
            lvl = self.level.loc[:d]
            above = lvl.iloc[-1] > lvl.tail(10).mean()
            off = [a for a in self.risky if not above.get(a, True)]
            w[config.CASH] += w[off].sum()
            w[off] = 0.0
        elif name == "Factor-tilted mix":
            eq = w[self.sectors].sum()
            z = self.score.loc[d, self.sectors] if d in self.score.index else pd.Series(0.0, index=self.sectors)
            raw = (1 + self.k * z).clip(lower=0)
            sw = opt.cap_weights(raw.copy(), config.LIMITS["sector"] / eq) if raw.sum() > 0 else raw
            w[self.sectors] = sw / sw.sum() * eq
        return self._risk_cap(w, d)

    # ------------------------------------------------------------------ backtest
    def run(self) -> dict:
        dates = [d for d in self.rets.index if d >= self.start][:-1]
        out, weights, turn = {}, {}, {}
        for name in PORTFOLIOS[1:]:
            cur, rows, wr, tr = None, {}, {}, {}
            for d in dates:
                nxt = self.rets.index[self.rets.index.get_loc(d) + 1]
                tgt = self.target(name, d)
                if cur is None or (tgt - cur).abs().max() > self.band:
                    trade = tgt
                else:
                    trade = cur
                to = 0.0 if cur is None else float((trade - cur).abs().sum())
                r = self.rets.loc[nxt, self.assets].fillna(0)
                rows[nxt] = float(trade @ r) - to * self.cost
                wr[d], tr[nxt] = trade, to
                g = trade * (1 + r)
                cur = g / g.sum()
            out[name], weights[name], turn[name] = pd.Series(rows), pd.DataFrame(wr).T, pd.Series(tr)
        b = self.prices["Nifty 50"].pct_change()
        out = {"Nifty 50": b.loc[out["Fixed mix"].index], **out}
        return dict(returns=pd.DataFrame(out)[PORTFOLIOS], weights=weights, turnover=turn)


# ----------------------------------------------------------------------------- reporting helpers
def summary(rets: pd.DataFrame, rf: pd.Series, turnover: dict | None = None) -> pd.DataFrame:
    rows = {}
    bench = rets["Nifty 50"]
    for c in rets:
        r = rets[c].dropna()
        n = len(r)
        ex = r - rf.reindex(r.index).fillna(0)
        vol = r.std() * np.sqrt(12)
        eq = (1 + r).cumprod()
        row = {"Annual return %": 100 * (eq.iloc[-1] ** (12 / n) - 1), "Volatility %": 100 * vol,
               "Sharpe": ex.mean() * 12 / vol, "Max drawdown %": 100 * (eq / eq.cummax() - 1).min(),
               "Worst month %": 100 * r.min(),
               "Beats Nifty, % of months": 100 * (r > bench.reindex(r.index)).mean() if c != "Nifty 50" else np.nan}
        if turnover and c in turnover:
            row["Turnover x/yr"] = turnover[c].mean() * 12
        rows[c] = row
    return pd.DataFrame(rows).T


def attribution(tab: pd.DataFrame) -> pd.DataFrame:
    a = pd.DataFrame({
        "Diversification (Fixed mix - Nifty 50)": tab.loc["Fixed mix"] - tab.loc["Nifty 50"],
        "Simple trend rule (Faber - Fixed mix)": tab.loc["Faber trend rule"] - tab.loc["Fixed mix"],
        "Factor tilts (Tilted - Fixed mix)": tab.loc["Factor-tilted mix"] - tab.loc["Fixed mix"],
    }).T
    return a[["Annual return %", "Volatility %", "Sharpe", "Max drawdown %"]]
