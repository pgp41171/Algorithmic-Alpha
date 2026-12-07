"""The portfolio engine: new data -> factor forecasts -> Black-Litterman -> optimal portfolio -> rebalance call.

`Engine.recommend()` gives this month's recommendation; `Engine.backtest()` replays the same
monthly loop over history, using only data available at each month-end.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config, factors as fx, optimize as opt
from loaders import asset_returns

METHODS = ["Black-Litterman (factor views)", "Mean-variance (historical means)", "Minimum variance",
           "Risk parity", "Equal weight", "Reference mix"]
RULES = ["cost-aware", "monthly", "quarterly"]


@dataclass
class Settings:
    target_vol: float = config.DEFAULTS["target_vol"]
    cost_bps: float = config.DEFAULTS["cost_bps"]
    threshold_bps: float = config.DEFAULTS["trade_threshold_bps"]
    view_confidence: float = config.DEFAULTS["view_confidence"]
    tau: float = config.DEFAULTS["tau"]
    cov_window: int = config.DEFAULTS["cov_window"]
    ic_window: int = config.DEFAULTS["ic_window"]
    allowed_factors: list | None = None        # None = all factors, weighted by their rolling IC
    use_map: bool = True                       # apply the sector-factor map + t-stat test to macro factors
    extra: dict = field(default_factory=dict)


class Engine:
    def __init__(self, prices: pd.DataFrame, macro: pd.DataFrame, valuations: pd.DataFrame | None = None,
                 settings: Settings | None = None, bench: str = "Nifty 50"):
        self.s = settings or Settings()
        self.bench = bench
        self.prices, self.macro = prices, macro
        self.sectors = [c for c in config.SECTORS if c in prices.columns]
        self.rets = asset_returns(prices, macro)
        self.risky_all = self.sectors + [a for a in config.DIVERSIFIERS if a in self.rets]
        self.rel = fx.relative_returns(prices, bench)
        self.factors = fx.build_factors(prices, macro, valuations, bench, use_map=self.s.use_map)
        self.fweights = fx.factor_weights(self.factors, self.rel, self.s.ic_window, self.s.allowed_factors)
        self.alpha, self.contrib = fx.forecast_alpha(self.factors, self.fweights, self.rel)

    # ------------------------------------------------------------------ one month
    def inputs(self, d: pd.Timestamp):
        hist = self.rets.loc[:d, self.risky_all].tail(self.s.cov_window)
        risky = [a for a in self.risky_all if hist[a].notna().sum() >= 36]
        cov = opt.ledoit_wolf(hist[risky].dropna())
        cash = float(self.rets[config.CASH].shift(-1).get(d, np.nan))
        if np.isnan(cash):
            cash = float(self.rets[config.CASH].loc[:d].dropna().iloc[-1])
        return risky, cov, cash

    def target(self, d: pd.Timestamp, method: str, w_now: pd.Series | None = None):
        risky, cov, cash = self.inputs(d)
        w_ref = opt.reference_weights(risky + [config.CASH], self.sectors)
        tv = self.s.target_vol
        mu = None
        if method.startswith("Black-Litterman"):
            views = self.alpha.loc[d].reindex(self.sectors) if d in self.alpha.index else pd.Series(dtype=float)
            mu, _, _ = opt.black_litterman(cov, w_ref.drop(config.CASH), views, tau=self.s.tau,
                                           confidence=self.s.view_confidence)
            w = opt.optimise(mu, cov, tv, w_now, self.s.cost_bps, cash)
        elif method.startswith("Mean-variance"):
            hist = self.rets.loc[:d, risky].tail(self.s.cov_window)
            mu = hist.mean() - cash
            w = opt.optimise(mu, cov, tv, w_now, self.s.cost_bps, cash)
        elif method == "Minimum variance":
            w = opt.scale_to_vol(opt.min_variance(cov), cov, tv)
        elif method == "Risk parity":
            w = opt.scale_to_vol(opt.risk_parity(cov), cov, tv)
        elif method == "Equal weight":
            w = opt.scale_to_vol(pd.Series(1 / len(risky), index=risky), cov, tv)
        else:
            w = w_ref
        if mu is None:  # implied returns for reporting
            mu, _, _ = opt.black_litterman(cov, w_ref.drop(config.CASH), pd.Series(dtype=float))
        return w.reindex(risky + [config.CASH]).fillna(0), mu, cov, cash

    # ------------------------------------------------------------------ this month
    def recommend(self, w_now: pd.Series | None = None, method: str = METHODS[0]) -> dict:
        d = self.alpha.dropna(how="all").index[-1]
        risky, cov, cash = self.inputs(d)
        if w_now is None:
            w_now = opt.reference_weights(risky + [config.CASH], self.sectors)
        w_new, mu, cov, cash = self.target(d, method, w_now)
        dec = opt.rebalance_decision(w_now, w_new, mu, cov, cash, self.s.target_vol,
                                     self.s.cost_bps, self.s.threshold_bps)
        return dict(date=d, w_now=w_now.reindex(w_new.index).fillna(0), w_new=w_new, mu=mu, cov=cov,
                    cash=cash, decision=dec)

    # ------------------------------------------------------------------ history
    def backtest(self, method: str = METHODS[0], rule: str = "cost-aware", start: str | None = None) -> dict:
        start = pd.Timestamp(start or config.DEFAULTS["eval_start"])
        dates = [d for d in self.rets.index if d >= start][:-1]
        w_cur = None
        rows, wrows = [], []
        for i, d in enumerate(dates):
            nxt = self.rets.index[self.rets.index.get_loc(d) + 1]
            w_tgt, mu, cov, cash = self.target(d, method, w_cur)
            assets = w_tgt.index
            prev = w_cur.reindex(assets).fillna(0) if w_cur is not None else pd.Series(0.0, index=assets)
            if w_cur is None:
                trade = True
            elif rule == "monthly":
                trade = True
            elif rule == "quarterly":
                trade = d.month in (3, 6, 9, 12)
            elif not method.startswith(("Black", "Mean")):   # no forecast: rebalance on 5pp drift
                trade = bool((w_tgt - prev).abs().max() > 0.05)
            else:
                trade = opt.rebalance_decision(prev, w_tgt, mu, cov, cash, self.s.target_vol,
                                               self.s.cost_bps, self.s.threshold_bps)["trade"]
            w = w_tgt if trade else prev
            turnover = float((w - prev).abs().sum()) if w_cur is not None else 0.0
            r = self.rets.loc[nxt, list(assets)].fillna(0)
            gross = float(w @ r)
            net = gross - turnover * self.s.cost_bps / 1e4
            rows.append(dict(date=nxt, net=net, gross=gross, turnover=turnover, traded=trade,
                             exp_ret=opt.port_ret(w, mu, cash) / 12, ex_ante_vol=opt.port_vol(w, cov)))
            wrows.append(w.rename(d))
            grown = w * (1 + r)
            w_cur = grown / grown.sum()
        res = pd.DataFrame(rows).set_index("date")
        return dict(returns=res, weights=pd.DataFrame(wrows).fillna(0))

    def benchmark(self, start: str | None = None) -> pd.Series:
        start = pd.Timestamp(start or config.DEFAULTS["eval_start"])
        b = self.prices[self.bench].pct_change()
        return b[b.index > start]

    def realised_ic(self) -> pd.Series:
        """Live check of the forecast: rank correlation of alpha(t) with relative return(t+1)."""
        return fx.ic_series(self.alpha.where(self.alpha != 0), self.rel)


# ----------------------------------------------------------------------------- metrics
def drawdown(r: pd.Series) -> pd.Series:
    eq = (1 + r.fillna(0)).cumprod()
    return eq / eq.cummax() - 1


def metrics(r: pd.Series, bench: pd.Series | None = None, rf: pd.Series | float = 0.0) -> dict:
    r = r.dropna()
    n = len(r)
    if n < 12:
        return {}
    rf_m = rf.reindex(r.index).fillna(0) if isinstance(rf, pd.Series) else rf
    ex = r - rf_m
    vol = r.std() * np.sqrt(12)
    down = ex[ex < 0].std() * np.sqrt(12)
    out = {"CAGR %": 100 * ((1 + r).prod() ** (12 / n) - 1), "Vol %": 100 * vol,
           "Sharpe": ex.mean() * 12 / vol if vol else np.nan,
           "Sortino": ex.mean() * 12 / down if down else np.nan,
           "Max DD %": 100 * drawdown(r).min(), "Months": n}
    if bench is not None:
        act = r - bench.reindex(r.index)
        te = act.std() * np.sqrt(12)
        out.update({"Tracking err %": 100 * te, "Info ratio": act.mean() * 12 / te if te else np.nan})
    return out


def compare(series: dict, bench: pd.Series, rf=0.0) -> pd.DataFrame:
    idx = None
    for s in series.values():
        idx = s.dropna().index if idx is None else idx.intersection(s.dropna().index)
    return pd.DataFrame({k: metrics(v.loc[idx], bench, rf) for k, v in series.items()}).T.round(2)
