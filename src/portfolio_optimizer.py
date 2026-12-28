"""ML-tilted Mean-Variance Portfolio Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import RISK_PROFILES, SECTOR_MAP


@dataclass
class PortfolioAllocation:
    """Optimized portfolio output."""

    risk_profile: str
    total_capital: float
    invested_capital: float
    cash_reserve: float
    expected_annual_return: float
    expected_annual_volatility: float
    expected_sharpe_ratio: float
    holdings_df: pd.DataFrame
    sector_weights: Dict[str, float]


def optimize_portfolio(
    ohlcv_df: pd.DataFrame,
    latest_signals_df: pd.DataFrame,
    capital: float = 100_000.0,
    risk_profile: str = "moderate",
    max_weight_override: Optional[float] = None,
    signal_threshold_override: Optional[float] = None,
    lookback_days: int = 180,
) -> PortfolioAllocation:
    """Optimize portfolio weights using ML signal alpha + Mean-Variance Optimization."""
    profile_key = risk_profile.lower()
    if profile_key not in RISK_PROFILES:
        profile_key = "moderate"
    cfg = RISK_PROFILES[profile_key]

    max_weight = max_weight_override if max_weight_override is not None else cfg["max_weight"]
    risk_aversion = cfg["risk_aversion"]
    signal_threshold = (
        signal_threshold_override
        if signal_threshold_override is not None
        else cfg["signal_threshold"]
    )
    cash_buffer = cfg["target_cash_buffer"]

    # Pivot daily returns
    prices = ohlcv_df.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    prices = prices.tail(lookback_days).dropna(axis=1, how="any")
    returns = prices.pct_change().dropna()

    # Align with ML signals
    sig_map = dict(zip(latest_signals_df["Ticker"], latest_signals_df["pred_prob"]))
    latest_prices = prices.iloc[-1].to_dict()

    # Filter to tickers that meet minimum ML signal threshold (or top 20 if too few pass)
    eligible = [t for t in prices.columns if sig_map.get(t, 0.5) >= signal_threshold]
    if len(eligible) < 10:
        ranked = sorted(prices.columns, key=lambda t: sig_map.get(t, 0.5), reverse=True)
        eligible = ranked[:15]

    sub_ret = returns[eligible]
    n = len(eligible)

    # Historical annualized mean & regularized covariance (Ledoit-Wolf style shrinkage)
    hist_mu = sub_ret.mean().values * 252.0
    ml_probs = np.array([sig_map.get(t, 0.5) for t in eligible])
    # ML alpha tilt: map prob [0.4, 0.7] -> [-0.08, +0.16] annualized tilt
    ml_tilt = (ml_probs - 0.50) * 0.80
    expected_mu = 0.55 * hist_mu + 0.45 * ml_tilt

    sample_cov = sub_ret.cov().values * 252.0
    diag_cov = np.diag(np.diag(sample_cov))
    cov_matrix = 0.85 * sample_cov + 0.15 * diag_cov

    target_invested_weight = 1.0 - cash_buffer
    eff_max_weight = max(max_weight, target_invested_weight / max(n, 1) + 0.02)

    def objective(w: np.ndarray) -> float:
        port_ret = float(np.dot(w, expected_mu))
        port_var = float(np.dot(w.T, np.dot(cov_matrix, w)))
        return -(port_ret - 0.5 * risk_aversion * port_var)

    w0 = np.full(n, target_invested_weight / n)
    bounds = tuple((0.0, eff_max_weight) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - target_invested_weight},)

    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = res.x if res.success else w0
    weights = np.where(weights < 0.002, 0.0, weights)
    if weights.sum() > 0:
        weights = weights * (target_invested_weight / weights.sum())

    port_ret = float(np.dot(weights, expected_mu))
    port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
    sharpe = (port_ret - 0.04) / (port_vol + 1e-9)

    rows = []
    for ticker, w, prob in zip(eligible, weights, ml_probs):
        if w <= 0.001:
            continue
        price = float(latest_prices.get(ticker, 100.0))
        alloc_usd = capital * float(w)
        shares = round(alloc_usd / price, 2)
        rows.append(
            {
                "Ticker": ticker,
                "Sector": SECTOR_MAP.get(ticker, "Other"),
                "Weight": round(float(w), 4),
                "Weight_Pct": round(float(w) * 100.0, 2),
                "Allocation_USD": round(alloc_usd, 2),
                "Latest_Price": round(price, 2),
                "Shares": shares,
                "ML_Confidence": round(float(prob), 4),
                "Signal": "BUY" if prob >= 0.53 else "HOLD",
            }
        )

    holdings_df = (
        pd.DataFrame(rows)
        .sort_values("Weight", ascending=False)
        .reset_index(drop=True)
    )

    sector_weights: Dict[str, float] = {}
    if not holdings_df.empty:
        sec_grp = holdings_df.groupby("Sector")["Weight_Pct"].sum().sort_values(ascending=False)
        sector_weights = {str(k): round(float(v), 2) for k, v in sec_grp.items()}

    invested_cap = round(float(holdings_df["Allocation_USD"].sum()), 2) if not holdings_df.empty else 0.0
    cash_res = round(capital - invested_cap, 2)

    return PortfolioAllocation(
        risk_profile=profile_key,
        total_capital=capital,
        invested_capital=invested_cap,
        cash_reserve=cash_res,
        expected_annual_return=round(port_ret, 4),
        expected_annual_volatility=round(port_vol, 4),
        expected_sharpe_ratio=round(sharpe, 3),
        holdings_df=holdings_df,
        sector_weights=sector_weights,
    )
