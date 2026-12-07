"""Algorithmic Alpha: monthly portfolio tool for Indian sectors, gold and government bonds.

Run:  streamlit run app.py
Update data/prices.csv and data/macro_india.csv each month (see README), then reopen the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config, factors as fx, optimize as opt
from loaders import load_all
from final import FinalStudy, PORTFOLIOS, summary, attribution

st.set_page_config(page_title="Algorithmic Alpha", layout="wide")
COL = {"Nifty 50": "#6b7280", "Fixed mix": "#1f4e79", "Faber trend rule": "#c27c0e", "Factor-tilted mix": "#2a9d8f"}
LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))


@st.cache_data(show_spinner="Loading data...")
def get_data(demo: bool):
    return load_all(demo=demo)


@st.cache_resource(show_spinner="Scoring factors and replaying 2018 to today (about a minute)...")
def get_study(demo: bool, tilt: float, cap: float, band: float, cost: float, use_map: bool, start: str):
    D = get_data(demo)
    S = FinalStudy(D["prices"], D["macro"], tilt_strength=tilt, risk_cap=cap, band=band, cost_bps=cost,
                   start=start, use_map=use_map)
    return S, S.run()


@st.cache_data(show_spinner="Measuring sector-macro links...")
def get_links(key, _S):
    return fx.link_table(_S.rel, _S.macro)


with st.sidebar:
    st.header("Settings")
    cap = st.slider("Risk budget (max annual volatility)", 0.06, 0.20, 0.12, 0.01, format="%.2f")
    tilt = st.slider("Tilt strength (factor-tilted mix)", 0.0, 1.5, 0.5, 0.25,
                     help="0 = no tilts (same as fixed mix). 0.5 = a sector one standard deviation above average gets 1.5x its weight.")
    band = st.slider("Rebalance only if a weight drifts by more than (pp)", 0.0, 5.0, 2.0, 0.5) / 100
    cost = st.number_input("Trading cost (bps per unit turnover)", 0, 100, 20, 5)
    use_map = st.toggle("Apply sector-factor map", value=True)
    start = st.text_input("Backtest start", "2018-01-01")
    demo = st.toggle("Demo data (synthetic)", value=False)
    D = get_data(demo)
    st.caption(f"Data: {D['source']}  \n{D['prices'].index[0]:%b %Y} to {D['prices'].index[-1]:%b %Y}")
    if st.button("Reload data"):
        get_data.clear(); get_study.clear(); st.rerun()

S, R = get_study(demo, float(tilt), float(cap), float(band), float(cost), bool(use_map), start)
key = f"{demo}|{tilt}|{cap}|{band}|{cost}|{use_map}|{start}"
if D["demo"]:
    st.warning("DEMO MODE: synthetic data. Use it to learn the tool; never report these numbers.")

st.title("Algorithmic Alpha")
st.caption("Monthly, rules-based allocation across 10 NSE sectors, gold, G-Secs and cash · a person approves every trade")
t1, t2, t3, t4 = st.tabs(["1 · This month", "2 · Factor research", "3 · Backtest", "4 · Advanced: Black-Litterman"])

# ============================================================================= THIS MONTH
with t1:
    last = S.rets.index[-1]
    c = st.columns([1, 1, 2])
    pf = c[0].selectbox("Portfolio", PORTFOLIOS[1:], index=0)
    c[1].metric("Signals as of", f"{last:%d %b %Y}")
    tgt = S.target(pf, last)
    prev = R["weights"][pf].iloc[-1]
    r_last = S.rets.loc[last, S.assets].fillna(0)
    drift = prev * (1 + r_last); drift = drift / drift.sum()
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**What you hold now (%)**")
        st.caption("Defaults to last month's portfolio after market moves. Edit to match your holdings.")
        held = st.data_editor(pd.DataFrame({"Held %": (drift * 100).round(1)}), height=440, width="stretch")["Held %"]
        held = (held.clip(lower=0) / held.clip(lower=0).sum()).reindex(S.assets).fillna(0)
    trades = pd.DataFrame({"Held %": held * 100, "Target %": tgt * 100})
    trades["Trade %"] = trades["Target %"] - trades["Held %"]
    max_drift = trades["Trade %"].abs().max()
    hist = S.rets.loc[:last, S.risky].tail(60).dropna()
    cov = opt.ledoit_wolf(hist)
    with right:
        if max_drift > band * 100:
            st.success(f"**Rebalance.** Largest gap to target is {max_drift:.1f} pp (threshold {band*100:.1f} pp). "
                       f"Estimated cost: {trades['Trade %'].abs().sum() / 100 * cost:.1f} bps of portfolio value.")
        else:
            st.info(f"**Hold.** All weights are within {band*100:.1f} pp of target.")
        k = st.columns(3)
        k[0].metric("Risk now (est.)", f"{opt.port_vol(held, cov):.1%}")
        k[1].metric("Risk at target (est.)", f"{opt.port_vol(tgt, cov):.1%}", f"budget {cap:.0%}", delta_color="off")
        dd = ((1 + R["returns"][pf]).cumprod()); dd_now = dd.iloc[-1] / dd.max() - 1
        k[2].metric(f"{pf}: drawdown now", f"{dd_now:.1%}")
        fig = go.Figure([go.Bar(y=trades.index, x=trades[c_], name=c_, orientation="h",
                                marker_color=("#9ca3af" if c_ == "Held %" else COL[pf])) for c_ in ["Held %", "Target %"]])
        fig.update_layout(barmode="group", height=420, title="Held vs target (%)", **LAYOUT)
        st.plotly_chart(fig, width="stretch")
    st.dataframe(trades.round(2).sort_values("Trade %"), width="stretch")
    st.download_button("Download trade list (CSV)", trades.round(2).to_csv(), f"trades_{last:%Y%m}.csv")
    alerts = []
    if opt.port_vol(held, cov) > cap * 1.15:
        alerts.append(("error", f"Current risk {opt.port_vol(held, cov):.1%} is more than 15% above the {cap:.0%} budget."))
    if dd_now < -0.10:
        alerts.append(("warning", f"{pf} is {dd_now:.1%} below its peak."))
    fw = S.fweights.iloc[-1].fillna(0)
    if pf == "Factor-tilted mix" and fw.sum() == 0:
        alerts.append(("info", "No factor currently has a positive track record, so the tilted mix equals the fixed mix this month."))
    if pf == "Faber trend rule":
        off = [a for a in S.risky if tgt.get(a, 0) == 0]
        if off:
            alerts.append(("info", f"Below their 10-month average (held in cash): {', '.join(off)}"))
    for kind, msg in alerts:
        getattr(st, kind)(msg)
    if pf == "Factor-tilted mix":
        sc = S.score.iloc[-1].sort_values()
        f2 = go.Figure(go.Bar(x=sc.values, y=sc.index, orientation="h", marker_color=["#2a9d8f" if v > 0 else "#c0504d" for v in sc]))
        f2.update_layout(height=340, title="Composite sector score this month", **LAYOUT)
        st.plotly_chart(f2, width="stretch")
        st.caption("Factor weights now (trailing IC): " + ", ".join(f"{k} {v:.3f}" for k, v in fw.items()))

# ============================================================================= FACTOR RESEARCH
with t2:
    st.subheader("Do macro variables move sectors, and can it be traded?")
    lt, lm = get_links(key, S)
    txt = lt.round(1).astype(str).where(~lm, lt.round(1).astype(str) + " ●")
    hm = go.Figure(go.Heatmap(z=lt.values, x=list(lt.columns), y=list(lt.index), text=txt.values, texttemplate="%{text}",
                              colorscale="RdBu", zmid=0, zmin=-5, zmax=5, colorbar=dict(title="t-stat")))
    hm.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(hm, width="stretch")
    st.caption("Same-month t-statistics (Newey-West). ● = link allowed by the sector-factor map in config.py.")
    scr = fx.screen(S.factors, S.rel, cost_bps=cost)
    st.markdown("**Next-month predictive power (information coefficient)**: in-sample to 2019, out-of-sample after")
    st.dataframe(scr[["Family", "Verdict", "IS mean IC", "IS IC t", "IS months", "OOS mean IC", "OOS IC t", "OOS months", "Rationale"]].round(3), width="stretch")
    fsel = st.selectbox("Cumulative IC for factor", list(S.factors))
    ic = fx.ic_series(S.factors[fsel], S.rel).dropna()
    f3 = go.Figure(go.Scatter(x=ic.index, y=ic.cumsum(), line=dict(color="#1f4e79")))
    f3.add_vline(x=pd.Timestamp("2019-12-31"), line_dash="dash", line_color="#999")
    f3.update_layout(height=300, title="Rising line = factor keeps predicting", **LAYOUT)
    st.plotly_chart(f3, width="stretch")
    st.markdown("**Sector-factor map**")
    st.dataframe(pd.DataFrame({k: [", ".join(v) if isinstance(v, list) else v] for k, v in config.SECTOR_FACTOR_MAP.items()}, index=["Sectors"]).T, width="stretch")

# ============================================================================= BACKTEST
with t3:
    rets = R["returns"]
    tab = summary(rets, S.rets["Cash"], R["turnover"])
    st.subheader(f"Four portfolios, {rets.index[0]:%b %Y} – {rets.index[-1]:%b %Y}, net of {cost} bps costs")
    st.dataframe(tab.round(2), width="stretch")
    eq = (1 + rets.fillna(0)).cumprod()
    f4 = go.Figure([go.Scatter(x=eq.index, y=eq[c_], name=c_, line=dict(color=COL[c_], width=3 if c_ == "Factor-tilted mix" else 1.8)) for c_ in eq])
    f4.update_layout(height=380, title="Growth of ₹1", **LAYOUT)
    st.plotly_chart(f4, width="stretch")
    a, b = st.columns(2)
    dd = eq / eq.cummax() - 1
    f5 = go.Figure([go.Scatter(x=dd.index, y=dd[c_] * 100, name=c_, line=dict(color=COL[c_])) for c_ in dd])
    f5.update_layout(height=320, title="Drawdown (%)", **LAYOUT)
    a.plotly_chart(f5, width="stretch")
    att = attribution(tab)
    b.markdown("**Where the improvement came from**")
    b.dataframe(att.round(2), width="stretch")
    wsel = st.selectbox("Allocation over time for", PORTFOLIOS[1:], index=2)
    f6 = px.area(R["weights"][wsel] * 100, title=f"{wsel}: weights (%)")
    f6.update_layout(height=340, **LAYOUT)
    st.plotly_chart(f6, width="stretch")
    st.download_button("Download monthly returns (CSV)", rets.to_csv(), "backtest_returns.csv")

# ============================================================================= ADVANCED
with t4:
    st.subheader("Black-Litterman optimiser (extension)")
    st.caption("Blends the long-term 60/25/10/5 mix with factor forecasts in proportion to their reliability, then picks "
               "the highest expected return at your risk budget. Built at half-term; see Appendix A of the report.")
    if st.button("Run Black-Litterman recommendation"):
        from engine import Engine, Settings
        with st.spinner("Building forecasts..."):
            eng = Engine(D["prices"], D["macro"], None, Settings(target_vol=cap, cost_bps=cost))
            rec = eng.recommend(held, "Black-Litterman (factor views)")
        dec = rec["decision"]
        (st.success if dec["trade"] else st.info)(f"{'Rebalance' if dec['trade'] else 'Hold'}: {dec['reason']} "
                                                   f"(gain {dec['gain_bps']:.1f} bps/month vs cost {dec['cost_bps']:.1f} bps)")
        st.dataframe(pd.DataFrame({"Current %": rec["w_now"] * 100, "BL target %": rec["w_new"] * 100,
                                   "Expected return % (BL)": (rec["mu"].reindex(rec["w_new"].index) + rec["cash"]).fillna(rec["cash"]) * 1200}).round(2),
                     width="stretch")
