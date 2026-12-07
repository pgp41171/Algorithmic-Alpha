"""Clean the raw downloads into prices.csv and macro_india.csv (month-end)."""
import glob, pandas as pd, numpy as np
R = "raw/"
def inv(pattern):
    f = glob.glob(R + pattern)[0]
    d = pd.read_csv(f)
    d["Date"] = pd.to_datetime(d["Date"], format="%d-%m-%Y") + pd.offsets.MonthEnd(0)
    s = pd.to_numeric(d["Price"].astype(str).str.replace(",", ""), errors="coerce")
    return pd.Series(s.values, index=d["Date"]).sort_index()
names = {"Nifty 50": "*Nifty_50_*", "Bank": "*Nifty_Bank_*", "IT": "*Nifty_IT_*", "FMCG": "*Nifty_FMCG_*",
         "Auto": "*Nifty_Auto_*", "Pharma": "*Nifty_Pharma_*", "Metal": "*Nifty_Metal_*", "Energy": "*Nifty_Energy_*",
         "Realty": "*Nifty_Realty_*", "Infra": "*Nifty_Infrastructure_*", "PSU Bank": "*Nifty_PSU_Bank_*"}
P = pd.DataFrame({k: inv(v) for k, v in names.items()})
P = P.loc[:"2026-11-30"]                      # drop the partial December 2026 row
full = [c for c in P if P[c].notna().sum() >= 170]
print("full-history series:", full); print("dropped (short history):", [c for c in P if c not in full])
P[full].to_csv("prices.csv", index_label="date")

M = pd.DataFrame({"usd_inr": inv("*USD_INR*"), "brent": inv("*Brent*"), "gold_usd": inv("*Gold*"),
                  "gsec_10y": inv("*10-Year_Bond*")}).loc[:"2026-11-30"]
cpi = pd.read_excel(glob.glob(R + "*INDCPALTT01IXNBM*")[0], sheet_name="Monthly")
cpi = pd.Series(cpi.iloc[:, 1].values, index=pd.to_datetime(cpi.iloc[:, 0]) + pd.offsets.MonthEnd(0))
M["cpi_yoy"] = (cpi / cpi.shift(12) - 1) * 100
# repo: RBI Table 43 (to Dec 2024) + MPC decisions 2025-26
rows = []
for sh in ["T_43(I)", "T_43(II)"]:
    t = pd.read_excel(glob.glob(R + "*43T_*")[0], sheet_name=sh, header=None).iloc[6:, [1, 3]]
    t.columns = ["date", "repo"]
    t = t[pd.to_datetime(t["date"], errors="coerce").notna()]
    t = t[pd.to_numeric(t["repo"], errors="coerce").notna()]
    rows.append(t)
rep = pd.concat(rows)
rep = pd.Series(pd.to_numeric(rep["repo"]).values, index=pd.to_datetime(rep["date"]))
extra = {"2025-02-07": 6.25, "2025-04-09": 6.00, "2025-06-06": 5.50, "2025-12-05": 5.25, "2026-10-07": 5.50}
rep = pd.concat([rep, pd.Series(extra).rename(index=pd.to_datetime)]).sort_index()
rep = rep[~rep.index.duplicated(keep="last")]
daily = rep.reindex(pd.date_range("2007-01-01", "2026-11-30", freq="D")).ffill()
M["repo_rate"] = daily.resample("ME").last().reindex(M.index)
M = M.loc["2012-01-31":]
M.index.name = "date"
M.to_csv("macro_india.csv")
print(M.describe().round(2).T[["count", "min", "max"]])
print(M.tail(3)); print(P[full].tail(2))
