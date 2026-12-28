"""Feature engineering combining Technical (OHLCV) and Fundamental ratios."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

FEATURE_COLUMNS: List[str] = [
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "vol_20d",
    "vol_60d",
    "risk_adj_mom_20",
    "risk_adj_mom_60",
    "sma_ratio_20",
    "sma_ratio_50",
    "rsi_14",
    "macd_hist",
    "bb_position",
    "volume_ratio_20",
    "PE_Ratio",
    "PB_Ratio",
    "ROE",
    "Profit_Margin",
    "Debt_to_Equity",
    "Revenue_Growth",
    "Dividend_Yield",
    "Beta",
]


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(window=window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(
    ohlcv_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    horizon_days: int = 5,
    lookback_short: int = 20,
    lookback_long: int = 50,
) -> Tuple[pd.DataFrame, List[str]]:
    """Compute technical + fundamental features and forward return targets.

    Args:
        ohlcv_df: Long-format DataFrame with Date, Ticker, Open, High, Low, Close, Volume.
        fundamentals_df: Per-ticker fundamental ratios.
        horizon_days: Forward return prediction horizon in trading days.
        lookback_short: Short moving average window.
        lookback_long: Long moving average window.

    Returns:
        (feature_df, feature_columns)
    """
    df = ohlcv_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    enriched = []
    for ticker, grp in df.groupby("Ticker", sort=False):
        g = grp.copy()
        close = g["Close"]
        daily_ret = close.pct_change()

        g["ret_1d"] = daily_ret
        g["ret_5d"] = close.pct_change(5)
        g["ret_20d"] = close.pct_change(20)
        g["ret_60d"] = close.pct_change(60)

        g["vol_20d"] = daily_ret.rolling(20).std() * np.sqrt(252)
        g["vol_60d"] = daily_ret.rolling(60).std() * np.sqrt(252)
        g["risk_adj_mom_20"] = g["ret_20d"] / (g["vol_20d"] + 1e-6)
        g["risk_adj_mom_60"] = g["ret_60d"] / (g["vol_60d"] + 1e-6)

        sma_short = close.rolling(lookback_short).mean()
        sma_long = close.rolling(lookback_long).mean()
        g["sma_ratio_20"] = (close / sma_short) - 1.0
        g["sma_ratio_50"] = (close / sma_long) - 1.0

        g["rsi_14"] = _compute_rsi(close, 14)

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        g["macd_hist"] = (macd - macd_signal) / close

        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std().replace(0.0, np.nan)
        g["bb_position"] = (close - bb_mid) / (2.0 * bb_std)

        vol_ma20 = g["Volume"].rolling(20).mean().replace(0.0, np.nan)
        g["volume_ratio_20"] = g["Volume"] / vol_ma20

        # Target: forward horizon return & binary up/down label
        g["fwd_return"] = close.shift(-horizon_days) / close - 1.0
        g["target"] = (g["fwd_return"] > 0.0).astype(int)
        enriched.append(g)

    feat_df = pd.concat(enriched, ignore_index=True)

    # Cross-sectional outperformance target: beat the daily median forward return
    date_median = feat_df.groupby("Date")["fwd_return"].transform("median")
    feat_df["target"] = (feat_df["fwd_return"] > date_median).astype(int)

    # Merge fundamental ratios
    fund_cols = [
        "Ticker",
        "Sector",
        "PE_Ratio",
        "PB_Ratio",
        "ROE",
        "Profit_Margin",
        "Debt_to_Equity",
        "Revenue_Growth",
        "Dividend_Yield",
        "Market_Cap",
        "Beta",
    ]
    avail_fund_cols = [c for c in fund_cols if c in fundamentals_df.columns]
    feat_df = feat_df.merge(fundamentals_df[avail_fund_cols], on="Ticker", how="left")

    # Clean infinities and NaNs
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan)
    model_cols = [c for c in FEATURE_COLUMNS if c in feat_df.columns]
    feat_df = feat_df.dropna(subset=model_cols + ["fwd_return"]).reset_index(drop=True)

    return feat_df, model_cols
