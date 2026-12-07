"""Central configuration: universe, data series, factor library and engine defaults.

Yahoo Finance symbols for NSE indices occasionally change; if a download fails,
check the symbol on finance.yahoo.com or drop a CSV into data/ instead (see data.py).
"""

# ----------------------------------------------------------------------------- universe
# Equity sleeve: NSE sectoral indices (tradable through sector ETFs / index funds)
SECTORS = {
    "Bank": "^NSEBANK",
    "IT": "^CNXIT",
    "FMCG": "^CNXFMCG",
    "Auto": "^CNXAUTO",
    "Pharma": "^CNXPHARMA",
    "Metal": "^CNXMETAL",
    "Energy": "^CNXENERGY",
    "Realty": "^CNXREALTY",
    "Infra": "^CNXINFRA",
    "PSU Bank": "^CNXPSUBANK",
}
BENCHMARK = {"Nifty 50": "^NSEI"}

# Diversifiers, built in data.py:
#   Gold  = international gold (GC=F) converted to rupees (INR=X)  -> proxy for gold ETFs
#   G-Sec = return of a 10-year government bond from its yield: y/12 - duration * change in y
#   Cash  = repo rate / 12  -> proxy for a liquid fund
DIVERSIFIERS = ["Gold", "G-Sec"]
CASH = "Cash"
GSEC_DURATION = 7.0

# Long-term "reference" mix the engine tilts around (Black-Litterman prior).
# Equity weight is split equally across sectors.
REFERENCE_MIX = {"equity": 0.60, "G-Sec": 0.25, "Gold": 0.10, "Cash": 0.05}

# Weight limits per asset
LIMITS = {"sector": 0.25, "Gold": 0.20, "G-Sec": 0.60, "Cash": 1.00}

# ----------------------------------------------------------------------------- data series
MARKET_MACRO = {
    "india_vix": "^INDIAVIX",
    "usd_inr": "INR=X",
    "brent": "BZ=F",
    "gold_usd": "GC=F",
    "us_10y": "^TNX",
}

# Official series live in data/macro_india.csv (monthly), columns (any subset; extra columns
# automatically become macro factors):
#   date, cpi_yoy, wpi_yoy, repo_rate, gsec_10y, iip_yoy, fii_net_cr, rain_dev_pct
# Sources: MOSPI (CPI, IIP), Office of Economic Adviser (WPI), RBI DBIE (repo, 10y G-Sec yield),
# NSDL (FII net investment, Rs crore), IMD (monsoon rainfall % deviation from normal).
OFFICIAL_MACRO_FILE = "data/macro_india.csv"

# Optional: data/valuations.csv with columns "<Sector> PE" (monthly P/E per sector index,
# from niftyindices.com) -> enables the valuation factor.
VALUATION_FILE = "data/valuations.csv"

# Months between the end of the data month and when it is public
PUBLICATION_LAG = {"cpi_yoy": 1, "wpi_yoy": 1, "iip_yoy": 2, "fii_net_cr": 0, "rain_dev_pct": 0,
                   "repo_rate": 0, "gsec_10y": 0, "india_vix": 0, "usd_inr": 0, "brent": 0,
                   "gold_usd": 0, "us_10y": 0}

# How a macro series becomes a monthly shock: "diff" (change in level), "logret" (log change),
# "level" (already a flow, e.g. FII net buying in the month)
MACRO_TRANSFORM = {"cpi_yoy": "diff", "wpi_yoy": "diff", "iip_yoy": "diff", "repo_rate": "diff",
                   "gsec_10y": "diff", "us_10y": "diff", "india_vix": "diff", "usd_inr": "logret",
                   "brent": "logret", "gold_usd": "logret", "fii_net_cr": "level", "rain_dev_pct": "level"}

# ----------------------------------------------------------------------------- sector-factor map
# Which macro factors are allowed to move which sectors (economic reasoning first).
# "all" = applies to every sector. Edit freely; the Factor research tab shows the evidence.
SECTOR_FACTOR_MAP = {
    "cpi_yoy":      ["FMCG", "Auto", "Bank"],
    "wpi_yoy":      ["FMCG", "Auto", "Metal", "Infra"],
    "repo_rate":    ["Bank", "PSU Bank", "Realty", "Auto"],
    "gsec_10y":     ["Bank", "PSU Bank", "Realty", "Infra"],
    "iip_yoy":      ["Metal", "Infra", "Auto", "Energy"],
    "fii_net_cr":   ["Bank", "IT", "PSU Bank"],
    "rain_dev_pct": ["FMCG", "Auto"],
    "usd_inr":      ["IT", "Pharma", "Metal", "Energy"],
    "brent":        ["Energy", "Auto", "FMCG"],
    "us_10y":       ["IT", "Bank"],
    "india_vix":    "all",
    "gold_usd":     [],
}
# Second test: the sector's own history must also show the link (|t-stat of beta| above this)
MAP_T_MIN = 2.0

# ----------------------------------------------------------------------------- engine
DEFAULTS = dict(
    start="2012-01-01",
    eval_start="2018-01-01",   # backtest start (needs ~5y burn-in for betas and factor ICs)
    is_end="2019-12-31",       # factor research: in-sample up to here, out-of-sample after
    target_vol=0.12,           # annualised risk budget
    cov_window=60,             # months of returns for the covariance matrix
    ic_window=36,              # months of history to weight each factor by its recent IC
    beta_window=60,
    tau=0.05,                  # Black-Litterman prior uncertainty
    view_confidence=1.0,       # >1 = trust factor views more
    ref_sharpe=0.35,           # Sharpe ratio implied for the reference mix (sets risk aversion)
    alpha_cap=0.02,            # max |monthly alpha| per sector
    cost_bps=20,               # one-way cost per unit turnover
    trade_threshold_bps=5,     # trade only if expected monthly gain beats cost by this much
    dd_alert=-0.10,
)
