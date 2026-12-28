"""Data ingestion for Top 50 companies: OHLCV & Fundamental Financials.

Supports:
1. Local CSV cache (zero-cloud / offline-ready).
2. Live Yahoo Finance (yfinance) download.
3. Optional Alpha Vantage enrichment when ALPHA_VANTAGE_API_KEY is supplied.
4. Deterministic realistic fallback generator if network is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DATA_DIR, SECTOR_MAP, TOP_50_TICKERS, CloudConfig

logger = logging.getLogger(__name__)

OHLCV_CACHE = DATA_DIR / "ohlcv_top50.csv"
FUNDAMENTALS_CACHE = DATA_DIR / "fundamentals_top50.csv"


def _generate_synthetic_ohlcv(
    tickers: List[str],
    days: int = 756,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic correlated OHLCV data for offline/sandbox execution."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)

    # Market + sector factor model so cross-asset correlations are realistic
    market_factor = rng.normal(0.00045, 0.0105, size=days)
    sectors = sorted(set(SECTOR_MAP.values()))
    sector_factors = {
        s: rng.normal(0.0001, 0.006, size=days) for s in sectors
    }

    frames = []
    for idx, ticker in enumerate(tickers):
        sector = SECTOR_MAP.get(ticker, "Technology")
        beta = 0.75 + 0.65 * ((idx % 7) / 6.0)
        alpha = rng.normal(0.00015, 0.00015)
        idio = rng.normal(0.0, 0.011, size=days)
        ret = alpha + beta * market_factor + 0.45 * sector_factors[sector] + idio
        ret = np.clip(ret, -0.12, 0.12)

        base_price = 60.0 + (idx * 17.3) % 380.0
        close = base_price * np.cumprod(1.0 + ret)
        intraday_vol = rng.uniform(0.004, 0.018, size=days)
        open_p = close * (1.0 + rng.normal(0.0, 0.003, size=days))
        high = np.maximum(open_p, close) * (1.0 + intraday_vol)
        low = np.minimum(open_p, close) * (1.0 - intraday_vol)
        volume = rng.integers(2_000_000, 45_000_000, size=days).astype(float)

        df_t = pd.DataFrame(
            {
                "Date": dates,
                "Ticker": ticker,
                "Open": np.round(open_p, 2),
                "High": np.round(high, 2),
                "Low": np.round(low, 2),
                "Close": np.round(close, 2),
                "Volume": volume,
            }
        )
        frames.append(df_t)

    return pd.concat(frames, ignore_index=True)


def _generate_synthetic_fundamentals(
    tickers: List[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic fundamental ratios for the Top 50 companies."""
    rng = np.random.default_rng(seed + 1)
    rows = []
    for idx, ticker in enumerate(tickers):
        sector = SECTOR_MAP.get(ticker, "Technology")
        is_tech = sector in {"Technology", "Communication Services"}
        pe = rng.uniform(20.0, 48.0) if is_tech else rng.uniform(12.0, 28.0)
        pb = rng.uniform(3.5, 16.0) if is_tech else rng.uniform(1.5, 6.5)
        roe = rng.uniform(0.14, 0.48) if is_tech else rng.uniform(0.09, 0.28)
        margin = rng.uniform(0.15, 0.36) if is_tech else rng.uniform(0.07, 0.22)
        dte = rng.uniform(15.0, 110.0)
        rev_g = rng.uniform(0.06, 0.28) if is_tech else rng.uniform(0.02, 0.14)
        div_y = rng.uniform(0.0, 0.015) if is_tech else rng.uniform(0.012, 0.042)
        mkt_cap = rng.uniform(120e9, 3200e9) * (1.0 / (1.0 + 0.03 * idx))

        rows.append(
            {
                "Ticker": ticker,
                "Sector": sector,
                "PE_Ratio": round(pe, 2),
                "PB_Ratio": round(pb, 2),
                "ROE": round(roe, 4),
                "Profit_Margin": round(margin, 4),
                "Debt_to_Equity": round(dte, 2),
                "Revenue_Growth": round(rev_g, 4),
                "Dividend_Yield": round(div_y, 4),
                "Market_Cap": round(mkt_cap, 0),
                "Beta": round(rng.uniform(0.75, 1.45), 2),
            }
        )
    return pd.DataFrame(rows)


def fetch_alpha_vantage_overview(ticker: str, api_key: str) -> Optional[Dict]:
    """Optional Alpha Vantage company overview fetch when key is provided."""
    import requests

    url = (
        f"https://www.alphavantage.co/query?function=OVERVIEW"
        f"&symbol={ticker}&apikey={api_key}"
    )
    try:
        resp = requests.get(url, timeout=8)
        data = resp.json()
        if "Symbol" in data:
            return {
                "PE_Ratio": float(data.get("PERatio") or 20.0),
                "PB_Ratio": float(data.get("PriceToBookRatio") or 3.0),
                "ROE": float(data.get("ReturnOnEquityTTM") or 0.15),
                "Profit_Margin": float(data.get("ProfitMargin") or 0.12),
                "Revenue_Growth": float(data.get("QuarterlyRevenueGrowthYOY") or 0.05),
                "Dividend_Yield": float(data.get("DividendYield") or 0.01),
                "Beta": float(data.get("Beta") or 1.0),
            }
    except Exception as exc:
        logger.debug("Alpha Vantage fallback for %s: %s", ticker, exc)
    return None


def load_market_data(
    tickers: Optional[List[str]] = None,
    period: str = "3y",
    use_cache: bool = True,
    force_refresh: bool = False,
    cloud_config: Optional[CloudConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load OHLCV and Fundamental datasets for the Top 50 companies.

    Returns:
        (ohlcv_df, fundamentals_df, data_source_label)
    """
    tickers = tickers or TOP_50_TICKERS
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if use_cache and not force_refresh and OHLCV_CACHE.exists() and FUNDAMENTALS_CACHE.exists():
        ohlcv = pd.read_csv(OHLCV_CACHE, parse_dates=["Date"])
        fundamentals = pd.read_csv(FUNDAMENTALS_CACHE)
        if set(tickers).issubset(set(ohlcv["Ticker"].unique())):
            return (
                ohlcv[ohlcv["Ticker"].isin(tickers)].copy(),
                fundamentals[fundamentals["Ticker"].isin(tickers)].copy(),
                "Local Cache (CSV)",
            )

    # Attempt live Yahoo Finance download
    source_label = "Yahoo Finance (yfinance)"
    ohlcv_df: Optional[pd.DataFrame] = None
    fund_df: Optional[pd.DataFrame] = None

    try:
        import yfinance as yf

        raw = yf.download(
            tickers=tickers,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if raw is not None and not raw.empty:
            frames = []
            for t in tickers:
                try:
                    sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub.dropna(subset=["Close"]).reset_index()
                    if sub.empty:
                        continue
                    sub["Ticker"] = t
                    sub = sub[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]]
                    frames.append(sub)
                except KeyError:
                    continue
            if len(frames) >= max(5, len(tickers) // 2):
                ohlcv_df = pd.concat(frames, ignore_index=True)
    except Exception as exc:
        logger.warning("Yahoo Finance OHLCV download failed (%s); using synthetic fallback.", exc)

    if ohlcv_df is None or ohlcv_df.empty:
        ohlcv_df = _generate_synthetic_ohlcv(tickers)
        source_label = "Simulated Market Data (Offline Fallback)"

    # Fundamentals: try yfinance info in parallel, optionally Alpha Vantage, else synthetic
    if source_label.startswith("Yahoo"):
        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            import yfinance as yf

            def _fetch_one(t: str) -> Dict:
                info = {}
                try:
                    info = yf.Ticker(t).fast_info if False else (yf.Ticker(t).info or {})
                except Exception:
                    info = {}

                if cloud_config and cloud_config.has_alpha_vantage and not info:
                    av = fetch_alpha_vantage_overview(t, cloud_config.alpha_vantage_api_key or "")
                    if av:
                        info = av

                return {
                    "Ticker": t,
                    "Sector": info.get("sector") or SECTOR_MAP.get(t, "Technology"),
                    "PE_Ratio": float(info.get("trailingPE") or info.get("PE_Ratio") or 22.0),
                    "PB_Ratio": float(info.get("priceToBook") or info.get("PB_Ratio") or 4.5),
                    "ROE": float(info.get("returnOnEquity") or info.get("ROE") or 0.18),
                    "Profit_Margin": float(info.get("profitMargins") or info.get("Profit_Margin") or 0.16),
                    "Debt_to_Equity": float(info.get("debtToEquity") or 55.0),
                    "Revenue_Growth": float(info.get("revenueGrowth") or info.get("Revenue_Growth") or 0.08),
                    "Dividend_Yield": float(info.get("dividendYield") or info.get("Dividend_Yield") or 0.012),
                    "Market_Cap": float(info.get("marketCap") or 250e9),
                    "Beta": float(info.get("beta") or info.get("Beta") or 1.05),
                }

            rows = []
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures = {pool.submit(_fetch_one, t): t for t in tickers}
                for fut in as_completed(futures):
                    rows.append(fut.result())
            # Preserve ticker order
            order = {t: i for i, t in enumerate(tickers)}
            rows.sort(key=lambda r: order.get(r["Ticker"], 999))
            fund_df = pd.DataFrame(rows)
        except Exception as exc:
            logger.warning("Fundamentals fetch failed (%s); using synthetic fundamentals.", exc)

    if fund_df is None or fund_df.empty:
        fund_df = _generate_synthetic_fundamentals(tickers)

    # Save cache for fast, zero-cloud subsequent runs
    ohlcv_df.to_csv(OHLCV_CACHE, index=False)
    fund_df.to_csv(FUNDAMENTALS_CACHE, index=False)

    return ohlcv_df, fund_df, source_label
