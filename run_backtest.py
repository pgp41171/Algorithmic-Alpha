"""Command line: factor research table + method comparison, saved to data/results/ for the paper.

    python -m algo_alpha.run_backtest            # your data (CSV / Yahoo); falls back to demo
    python -m algo_alpha.run_backtest --demo     # synthetic data
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

import factors as fx
from loaders import DATA_DIR, load_all
from engine import METHODS, RULES, Engine, Settings, compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--target-vol", type=float, default=0.12)
    ap.add_argument("--cost-bps", type=float, default=20)
    a = ap.parse_args()

    D = load_all(demo=a.demo)
    print(f"Data: {D['source']}  ({D['prices'].index[0]:%Y-%m} to {D['prices'].index[-1]:%Y-%m})")
    if D["demo"]:
        print("!! DEMO DATA: synthetic numbers, do not report !!")
    eng = Engine(D["prices"], D["macro"], D["valuations"], Settings(target_vol=a.target_vol, cost_bps=a.cost_bps))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    scr = fx.screen(eng.factors, eng.rel, cost_bps=a.cost_bps)
    print("\nFACTOR RESEARCH (IC = rank correlation of score with next-month relative return)")
    print(scr.drop(columns=["Rationale"]).round(3).to_string())

    series, turn = {}, {}
    for m in METHODS:
        res = eng.backtest(m, "cost-aware")
        series[m] = res["returns"]["net"]
        turn[m] = res["returns"]["turnover"].mean() * 12
    for rule in ["monthly", "quarterly"]:
        res = eng.backtest(METHODS[0], rule)
        series[f"BL, {rule} rebalance"] = res["returns"]["net"]
        turn[f"BL, {rule} rebalance"] = res["returns"]["turnover"].mean() * 12
    bench = eng.benchmark()
    series["Nifty 50"] = bench
    rf = eng.rets["Cash"]
    table = compare(series, bench, rf)
    table["Turnover x/yr"] = pd.Series(turn).round(2)
    print(f"\nPORTFOLIO METHODS at {a.target_vol:.0%} target vol, {a.cost_bps:.0f} bps costs")
    print(table.to_string())

    out = os.path.join(DATA_DIR, "results")
    os.makedirs(out, exist_ok=True)
    tag = "demo" if D["demo"] else "real"
    scr.to_csv(os.path.join(out, f"factor_research_{tag}.csv"))
    table.to_csv(os.path.join(out, f"method_comparison_{tag}.csv"))
    pd.DataFrame(series).to_csv(os.path.join(out, f"monthly_returns_{tag}.csv"))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
