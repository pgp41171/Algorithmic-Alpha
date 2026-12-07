# Algorithmic Alpha: monthly portfolio tool

Monthly, rules-based allocation across 10 NSE sector indices, gold, 10-year G-Secs and cash.
Each month: new data -> factor scores -> target weights for the chosen portfolio (fixed mix, Faber trend rule or
factor-tilted mix) within a risk budget -> "rebalance or hold" with the trades and their cost.
A person approves every trade; nothing is executed. Companion to the CIS report "Algorithmic Alpha" (PGP41171).

## Setup (once)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py                         # dashboard
python run_backtest.py            # factor research + method comparison -> results/
python run_backtest.py --demo     # same on synthetic data
```

## Dashboard tabs
1. **This month**: pick a portfolio (fixed mix, Faber trend rule or factor-tilted mix) and risk budget; enter what you hold; see target weights, trades, cost and alerts. A person approves; nothing is executed.
2. **Factor research**: heatmap of sector-macro links, each factor's in-sample and out-of-sample IC with a verdict, and the sector-factor map.
3. **Backtest**: the four portfolios (Nifty 50, fixed mix, trend rule, tilted mix) replayed from 2018 with any settings.
4. **Advanced: Black-Litterman**: the half-term optimiser as an extension.

## Monthly update
Add the new month's closing values to `prices.csv` (10 sectors + Nifty 50) and `macro_india.csv`
(usd_inr, brent, gold_usd, gsec_10y, repo_rate; cpi_yoy if available), upload both files to the GitHub repo,
and the web app refreshes. `build_data.py` rebuilds both files from fresh Investing.com downloads.

## Data (CSV files sit in the same folder as app.py)
| File | Columns | Source |
|---|---|---|
| `prices.csv` (optional; else Yahoo) | date, Bank, IT, FMCG, Auto, Pharma, Metal, Energy, Realty, Infra, PSU Bank, Nifty 50 | niftyindices.com historical data (Total Return Index preferred) |
| `macro_india.csv` | date, cpi_yoy, wpi_yoy, repo_rate, gsec_10y, iip_yoy, fii_net_cr, rain_dev_pct (any subset; extra columns become factors) | MOSPI, Office of Economic Adviser, RBI DBIE, NSDL, IMD |
| `valuations.csv` (optional) | date, "Bank PE", "IT PE", ... | niftyindices.com (index P/E history) |
| automatic | India VIX, USD/INR, Brent, gold, US 10y | Yahoo Finance |

`gsec_10y` is needed for the G-Sec asset and `repo_rate` for the cash return. Without data files and internet the
tool falls back to synthetic demo data and shows a banner. Never report demo numbers.

## How it works (code map)
- `config.py`: universe, reference mix (60/25/10/5), weight limits, data series, publication lags, defaults
- `data.py`: loading, month-end alignment, macro shocks, gold-in-rupees, G-Sec returns from yields, demo data
- `factors.py`: factor library (price, risk, valuation, one macro factor per series), IC research, IC-weighted alpha (Grinold)
- `optimize.py`: Ledoit-Wolf covariance, Black-Litterman, target-volatility optimiser with cost penalty, frontier, rebalance decision
- `engine.py`: monthly loop (`recommend`, `backtest`), metrics

## Look-ahead guardrails
Weights chosen at the end of month t earn month t+1 returns; macro series are lagged by their release delay
(CPI 1 month, IIP 2); factor weights use only past ICs; covariance uses the trailing 60 months.
