"""Risk model, Black-Litterman expected returns, optimiser and rebalancing decision."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config


# ----------------------------------------------------------------------------- risk model
def ledoit_wolf(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled identity matrix."""
    X = returns.dropna().values
    n, p = X.shape
    X = X - X.mean(axis=0)
    S = X.T @ X / n
    mu = np.trace(S) / p
    F = mu * np.eye(p)
    d2 = ((S - F) ** 2).sum()
    b2 = sum(((np.outer(x, x) - S) ** 2).sum() for x in X) / n ** 2
    delta = min(b2, d2) / d2 if d2 > 0 else 1.0
    return pd.DataFrame(delta * F + (1 - delta) * S, index=returns.columns, columns=returns.columns)


# ----------------------------------------------------------------------------- reference & prior
def reference_weights(assets: list[str], sectors: list[str]) -> pd.Series:
    mix = config.REFERENCE_MIX
    w = pd.Series(0.0, index=assets)
    secs = [s for s in sectors if s in assets]
    if secs:
        w[secs] = mix["equity"] / len(secs)
    for a in ["G-Sec", "Gold", "Cash"]:
        if a in assets:
            w[a] = mix.get(a, 0.0)
    return w / w.sum()


def black_litterman(cov: pd.DataFrame, w_ref: pd.Series, views: pd.Series, view_vol: pd.Series | None = None,
                    tau: float | None = None, confidence: float | None = None,
                    ref_sharpe: float | None = None) -> tuple[pd.Series, pd.Series, float]:
    """Black-Litterman posterior expected EXCESS returns (monthly) for risky assets.

    Prior   : Pi = delta * Sigma * w_ref (returns that make the reference mix optimal)
    Views   : absolute view on each sector = Pi_i + alpha_i (our factor forecast)
    Omega   : diag(tau * P Sigma P') / confidence   (He-Litterman default)
    Returns (posterior mu, prior Pi, delta).
    """
    tau = tau or config.DEFAULTS["tau"]
    confidence = confidence or config.DEFAULTS["view_confidence"]
    ref_sharpe = ref_sharpe or config.DEFAULTS["ref_sharpe"]
    A = list(cov.index)
    S = cov.values
    w = w_ref.reindex(A).fillna(0).values
    ref_vol = np.sqrt(w @ S @ w)
    delta = (ref_sharpe / np.sqrt(12)) / ref_vol if ref_vol > 0 else 2.5
    pi = delta * S @ w
    v = views.dropna()
    v = v[[a for a in v.index if a in A]]
    if v.empty:
        return pd.Series(pi, index=A), pd.Series(pi, index=A), delta
    P = np.zeros((len(v), len(A)))
    for i, a in enumerate(v.index):
        P[i, A.index(a)] = 1
    Q = P @ pi + v.values
    tS = tau * S
    Omega = np.diag(np.diag(P @ tS @ P.T)) / confidence
    inv_tS = np.linalg.pinv(tS)
    M = np.linalg.pinv(inv_tS + P.T @ np.linalg.pinv(Omega) @ P)
    mu = M @ (inv_tS @ pi + P.T @ np.linalg.pinv(Omega) @ Q)
    return pd.Series(mu, index=A), pd.Series(pi, index=A), delta


# ----------------------------------------------------------------------------- optimiser
def bounds_for(assets: list[str]) -> list[tuple[float, float]]:
    L = config.LIMITS
    return [(0.0, L.get(a, L["sector"])) for a in assets]


def optimise(mu: pd.Series, cov: pd.DataFrame, target_vol: float, w_now: pd.Series | None = None,
             cost_bps: float = 0.0, cash_rate: float = 0.0) -> pd.Series:
    """Maximise expected return - trading cost, s.t. annualised vol <= target, long-only, limits.

    mu: monthly expected EXCESS returns of risky assets. Cash is added with zero risk.
    """
    risky = list(cov.index)
    assets = risky + [config.CASH]
    n = len(assets)
    m = np.r_[mu.reindex(risky).values + cash_rate, cash_rate]
    S = np.zeros((n, n))
    S[:-1, :-1] = cov.values
    w0 = (w_now.reindex(assets).fillna(0).values if w_now is not None else np.r_[np.ones(n - 1) / (n - 1) * 0.5, 0.5])
    c = cost_bps / 1e4
    var_cap = (target_vol ** 2) / 12

    def obj(w):
        return -(m @ w) + c * np.sum(np.sqrt((w - w0) ** 2 + 1e-10))

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "ineq", "fun": lambda w: var_cap - w @ S @ w}]
    bnds = bounds_for(assets)
    best = None
    for start in [w0, np.r_[np.zeros(n - 1), 1.0], np.ones(n) / n]:
        x0 = np.clip(start, [b[0] for b in bnds], [b[1] for b in bnds])
        x0 = x0 / x0.sum()
        res = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-10})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    w = best.x if best is not None else np.r_[np.zeros(n - 1), 1.0]
    w = np.clip(w, 0, None)
    return pd.Series(w / w.sum(), index=assets)


def min_variance(cov: pd.DataFrame) -> pd.Series:
    risky = list(cov.index)
    n = len(risky)
    S = cov.values
    res = minimize(lambda w: w @ S @ w, np.ones(n) / n, method="SLSQP", bounds=bounds_for(risky),
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return pd.Series(np.clip(res.x, 0, None) / np.clip(res.x, 0, None).sum(), index=risky)


def risk_parity(cov: pd.DataFrame) -> pd.Series:
    """Equal risk contribution (Maillard, Roncalli, Teiletche 2010)."""
    S = cov.values
    n = len(S)

    def obj(w):
        rc = w * (S @ w)
        return ((rc - rc.mean()) ** 2).sum() * 1e6

    res = minimize(obj, np.ones(n) / n, method="SLSQP", bounds=[(1e-4, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return pd.Series(res.x / res.x.sum(), index=cov.index)


def scale_to_vol(w_risky: pd.Series, cov: pd.DataFrame, target_vol: float) -> pd.Series:
    """Scale a fully-invested risky portfolio down with cash so its vol <= target."""
    v = np.sqrt(w_risky.values @ cov.reindex(index=w_risky.index, columns=w_risky.index).values @ w_risky.values * 12)
    k = min(1.0, target_vol / v) if v > 0 else 1.0
    out = w_risky * k
    out[config.CASH] = 1 - out.sum()
    return out


def frontier(mu: pd.Series, cov: pd.DataFrame, cash_rate: float, vols=None) -> pd.DataFrame:
    vols = vols if vols is not None else np.arange(0.02, 0.26, 0.01)
    rows = []
    for v in vols:
        w = optimise(mu, cov, v, None, 0.0, cash_rate)
        rows.append(dict(vol=port_vol(w, cov), ret=port_ret(w, mu, cash_rate)))
    return pd.DataFrame(rows).drop_duplicates()


def port_vol(w: pd.Series, cov: pd.DataFrame) -> float:
    r = [a for a in cov.index if a in w.index]
    x = w.reindex(r).fillna(0).values
    return float(np.sqrt(x @ cov.loc[r, r].values @ x * 12))


def port_ret(w: pd.Series, mu: pd.Series, cash_rate: float) -> float:
    """Annualised expected return (simple x12)."""
    r = [a for a in mu.index if a in w.index]
    exc = float(w.reindex(r).fillna(0) @ mu.reindex(r))
    return 12 * (exc + cash_rate)


# ----------------------------------------------------------------------------- rebalance decision
def rebalance_decision(w_now: pd.Series, w_new: pd.Series, mu: pd.Series, cov: pd.DataFrame,
                       cash_rate: float, target_vol: float, cost_bps: float,
                       threshold_bps: float) -> dict:
    """Trade only if the expected monthly gain beats cost + threshold, or if risk is out of budget."""
    assets = w_new.index
    w_now = w_now.reindex(assets).fillna(0)
    turnover = float((w_new - w_now).abs().sum())
    cost = turnover * cost_bps / 1e4
    gain = (port_ret(w_new, mu, cash_rate) - port_ret(w_now, mu, cash_rate)) / 12
    vol_now = port_vol(w_now, cov)
    risk_breach = vol_now > target_vol * 1.15
    trade = risk_breach or (gain - cost) * 1e4 > threshold_bps
    reason = ("Risk above budget" if risk_breach else
              "Expected gain beats cost" if trade else "Gain too small to pay for trading")
    return dict(trade=bool(trade), reason=reason, turnover=turnover, cost_bps=cost * 1e4,
                gain_bps=gain * 1e4, net_bps=(gain - cost) * 1e4, vol_now=vol_now,
                vol_new=port_vol(w_new, cov))


def cap_weights(w: pd.Series, cap: float) -> pd.Series:
    """Normalise non-negative weights to sum to 1 with no weight above `cap` (excess spread pro rata)."""
    w = w.clip(lower=0).astype(float)
    if w.sum() == 0:
        return w
    w = w / w.sum()
    if cap * (w > 0).sum() < 1:
        return (w > 0) / (w > 0).sum()
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w > 0)
        w[under] += excess * w[under] / w[under].sum()
    return w
