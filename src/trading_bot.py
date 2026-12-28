"""High-level Robo-Advisor Trading Bot orchestrating ML, Optimization, and Execution."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from src.backtester import BacktestResult, generate_all_plots, run_backtest
from src.config import OUTPUTS_DIR, TOP_50_TICKERS, CloudConfig
from src.data_loader import load_market_data
from src.features import build_features
from src.models import ModelComparisonResult, train_and_compare_models
from src.portfolio_optimizer import PortfolioAllocation, optimize_portfolio


class RoboAdvisorBot:
    """End-to-end ML Algorithmic Trading & Portfolio Optimization Bot.

    Runs 100% locally with zero cloud keys required, and optionally integrates
    Alpha Vantage, AWS Lex, Google Dialogflow, or LLMs when keys are provided.
    """

    def __init__(self, cloud_config: Optional[CloudConfig] = None) -> None:
        self.cloud_config = cloud_config or CloudConfig()
        self.ohlcv_df: Optional[pd.DataFrame] = None
        self.fundamentals_df: Optional[pd.DataFrame] = None
        self.data_source: str = "Not Loaded"
        self.feat_df: Optional[pd.DataFrame] = None
        self.feature_cols: List[str] = []
        self.model_result: Optional[ModelComparisonResult] = None
        self.backtest_result: Optional[BacktestResult] = None
        self.latest_allocation: Optional[PortfolioAllocation] = None
        self.trade_ledger: List[Dict[str, Any]] = []

    def initialize(
        self,
        tickers: Optional[List[str]] = None,
        force_refresh: bool = False,
        horizon_days: int = 20,
        optimize_hyperparams: bool = True,
    ) -> Dict[str, Any]:
        """Load Top-50 data, engineer features, train/compare ML models, and backtest."""
        tickers = tickers or TOP_50_TICKERS
        self.ohlcv_df, self.fundamentals_df, self.data_source = load_market_data(
            tickers=tickers,
            force_refresh=force_refresh,
            cloud_config=self.cloud_config,
        )
        self.feat_df, self.feature_cols = build_features(
            self.ohlcv_df,
            self.fundamentals_df,
            horizon_days=horizon_days,
        )
        self.model_result = train_and_compare_models(
            self.feat_df,
            self.feature_cols,
            optimize_best=optimize_hyperparams,
        )
        self.backtest_result = run_backtest(
            self.ohlcv_df,
            self.model_result.test_predictions,
            rebalance_freq=horizon_days,
        )
        return {
            "data_source": self.data_source,
            "tickers_loaded": int(self.ohlcv_df["Ticker"].nunique()),
            "rows_ohlcv": len(self.ohlcv_df),
            "best_model": self.model_result.best_model_name,
            "tuned_params": self.model_result.tuned_params,
        }

    def get_latest_signals(self) -> pd.DataFrame:
        """Return latest-date ML trading signals for all tracked companies."""
        if self.model_result is None:
            raise RuntimeError("Bot is not initialized. Call initialize() first.")
        preds = self.model_result.test_predictions
        latest_dt = preds["Date"].max()
        latest = preds[preds["Date"] == latest_dt].sort_values(
            "pred_prob", ascending=False
        )
        return latest.reset_index(drop=True)

    def recommend_portfolio(
        self,
        capital: float = 100_000.0,
        risk_profile: str = "moderate",
        max_weight: Optional[float] = None,
        signal_threshold: Optional[float] = None,
        save_plots: bool = True,
    ) -> PortfolioAllocation:
        """Generate an optimized portfolio and optionally export PNG charts."""
        if self.ohlcv_df is None or self.model_result is None or self.backtest_result is None:
            self.initialize()

        latest_signals = self.get_latest_signals()
        allocation = optimize_portfolio(
            ohlcv_df=self.ohlcv_df,
            latest_signals_df=latest_signals,
            capital=capital,
            risk_profile=risk_profile,
            max_weight_override=max_weight,
            signal_threshold_override=signal_threshold,
        )
        self.latest_allocation = allocation

        if save_plots:
            generate_all_plots(
                backtest_result=self.backtest_result,
                metrics_df=self.model_result.metrics_df,
                allocation=allocation,
                output_dir=OUTPUTS_DIR,
            )
        return allocation

    def execute_paper_trades(
        self, allocation: Optional[PortfolioAllocation] = None
    ) -> List[Dict[str, Any]]:
        """Simulate trade execution for an optimized portfolio and record orders."""
        alloc = allocation or self.latest_allocation
        if alloc is None:
            alloc = self.recommend_portfolio()

        ts = datetime.now(timezone.utc).isoformat()
        orders: List[Dict[str, Any]] = []
        for _, row in alloc.holdings_df.iterrows():
            order = {
                "timestamp": ts,
                "ticker": row["Ticker"],
                "side": "BUY",
                "shares": float(row["Shares"]),
                "limit_price": float(row["Latest_Price"]),
                "notional_usd": float(row["Allocation_USD"]),
                "ml_confidence": float(row["ML_Confidence"]),
                "status": "FILLED (PAPER)",
            }
            orders.append(order)
            self.trade_ledger.append(order)
        return orders
