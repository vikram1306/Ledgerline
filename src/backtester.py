"""Walk-forward backtester and publication-quality PNG plot generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR
from src.portfolio_optimizer import PortfolioAllocation


@dataclass
class BacktestResult:
    """Backtest performance summary and daily equity curves."""

    curves_df: pd.DataFrame
    summary_df: pd.DataFrame
    plot_paths: Dict[str, str]


def _performance_metrics(daily_returns: pd.Series, name: str) -> Dict[str, float | str]:
    cum = (1.0 + daily_returns).cumprod()
    total_ret = float(cum.iloc[-1] - 1.0)
    n_days = max(len(daily_returns), 1)
    ann_ret = float((1.0 + total_ret) ** (252.0 / n_days) - 1.0)
    ann_vol = float(daily_returns.std() * np.sqrt(252.0))
    sharpe = (ann_ret - 0.04) / (ann_vol + 1e-9)

    downside = daily_returns[daily_returns < 0]
    downside_vol = float(downside.std() * np.sqrt(252.0)) if len(downside) > 1 else ann_vol
    sortino = (ann_ret - 0.04) / (downside_vol + 1e-9)

    rolling_max = cum.cummax()
    drawdown = (cum / rolling_max) - 1.0
    max_dd = float(drawdown.min())
    win_rate = float((daily_returns > 0).mean())

    return {
        "Strategy": name,
        "Cumulative_Return_Pct": round(total_ret * 100.0, 2),
        "Annualized_Return_Pct": round(ann_ret * 100.0, 2),
        "Annualized_Volatility_Pct": round(ann_vol * 100.0, 2),
        "Sharpe_Ratio": round(sharpe, 3),
        "Sortino_Ratio": round(sortino, 3),
        "Max_Drawdown_Pct": round(max_dd * 100.0, 2),
        "Daily_Win_Rate_Pct": round(win_rate * 100.0, 2),
    }


def run_backtest(
    ohlcv_df: pd.DataFrame,
    test_predictions: pd.DataFrame,
    rebalance_freq: int = 5,
    top_k: int = 15,
    transaction_cost_bps: float = 5.0,
) -> BacktestResult:
    """Backtest ML-ranked dynamic portfolio vs Equal-Weight Top 50 vs Momentum Baseline."""
    prices = ohlcv_df.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    prices.index = pd.to_datetime(prices.index)
    daily_rets = prices.pct_change().fillna(0.0)

    preds = test_predictions.copy()
    preds["Date"] = pd.to_datetime(preds["Date"])
    test_dates = sorted(preds["Date"].unique())
    daily_rets = daily_rets.loc[daily_rets.index.isin(test_dates)]

    prob_matrix = preds.pivot(index="Date", columns="Ticker", values="pred_prob").reindex(
        daily_rets.index
    ).ffill().fillna(0.5)

    # 1. ML Strategy: rebalance every `rebalance_freq` days into top_k ML-confidence stocks
    # weighted by ML conviction * inverse volatility (risk-adjusted allocation)
    rolling_vol = daily_rets.rolling(20).std().bfill().fillna(0.02)
    ml_weights = pd.DataFrame(0.0, index=daily_rets.index, columns=daily_rets.columns)
    current_w = np.zeros(len(daily_rets.columns))
    tx_cost_series = pd.Series(0.0, index=daily_rets.index)

    for i, dt in enumerate(daily_rets.index):
        if i % rebalance_freq == 0:
            probs = prob_matrix.loc[dt].reindex(daily_rets.columns).fillna(0.5).values
            vols = rolling_vol.loc[dt].reindex(daily_rets.columns).fillna(0.02).values
            top_indices = np.argsort(probs)[-top_k:]
            new_w = np.zeros_like(probs)
            conviction = np.maximum(probs[top_indices] - 0.45, 0.01)
            inv_vol = 1.0 / np.maximum(vols[top_indices], 0.005)
            scores = conviction * inv_vol
            new_w[top_indices] = scores / scores.sum()

            turnover = np.abs(new_w - current_w).sum()
            tx_cost_series.iloc[i] = turnover * (transaction_cost_bps / 10_000.0)
            current_w = new_w
        ml_weights.loc[dt] = current_w

    ml_daily_ret = (ml_weights * daily_rets).sum(axis=1) - tx_cost_series

    # 2. Equal-Weight Top 50 Benchmark (Actual Market Proxy)
    eq_daily_ret = daily_rets.mean(axis=1)

    # 3. Rule-Based 20-Day Momentum Baseline
    mom_20 = prices.pct_change(20).reindex(daily_rets.index).fillna(0.0)
    mom_weights = pd.DataFrame(0.0, index=daily_rets.index, columns=daily_rets.columns)
    cur_mw = np.zeros(len(daily_rets.columns))
    for i, dt in enumerate(daily_rets.index):
        if i % rebalance_freq == 0:
            m_vals = mom_20.loc[dt].reindex(daily_rets.columns).fillna(0.0).values
            top_idx = np.argsort(m_vals)[-top_k:]
            nw = np.zeros_like(m_vals)
            nw[top_idx] = 1.0 / top_k
            cur_mw = nw
        mom_weights.loc[dt] = cur_mw
    mom_daily_ret = (mom_weights * daily_rets).sum(axis=1)

    curves_df = pd.DataFrame(
        {
            "Date": daily_rets.index,
            "ML_Strategy": (1.0 + ml_daily_ret).cumprod().values,
            "Equal_Weight_Top50": (1.0 + eq_daily_ret).cumprod().values,
            "Momentum_Baseline": (1.0 + mom_daily_ret).cumprod().values,
        }
    )

    summary_df = pd.DataFrame(
        [
            _performance_metrics(ml_daily_ret, "ML-Optimized Strategy"),
            _performance_metrics(eq_daily_ret, "Actual Equal-Weight Top 50"),
            _performance_metrics(mom_daily_ret, "Momentum Rule Baseline"),
        ]
    )

    return BacktestResult(curves_df=curves_df, summary_df=summary_df, plot_paths={})


def generate_all_plots(
    backtest_result: BacktestResult,
    metrics_df: pd.DataFrame,
    allocation: PortfolioAllocation,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, str]:
    """Save cumulative return, model comparison, and portfolio allocation PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")
    paths: Dict[str, str] = {}

    # 1. Cumulative Returns & Drawdown Comparison
    curves = backtest_result.curves_df.copy()
    curves["Date"] = pd.to_datetime(curves["Date"])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax1.plot(
        curves["Date"],
        (curves["ML_Strategy"] - 1.0) * 100.0,
        label="ML-Optimized Strategy",
        color="#1f77b4",
        linewidth=2.4,
    )
    ax1.plot(
        curves["Date"],
        (curves["Equal_Weight_Top50"] - 1.0) * 100.0,
        label="Actual Top-50 Equal Weight",
        color="#2ca02c",
        linewidth=2.0,
        linestyle="--",
    )
    ax1.plot(
        curves["Date"],
        (curves["Momentum_Baseline"] - 1.0) * 100.0,
        label="Momentum Rule Baseline",
        color="#ff7f0e",
        linewidth=1.8,
        linestyle=":",
    )
    ax1.set_title(
        "Cumulative Returns: ML Algorithmic Strategy vs. Actual Top-50 Benchmark",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_ylabel("Cumulative Return (%)", fontsize=11)
    ax1.legend(loc="upper left", frameon=True)

    ml_dd = (curves["ML_Strategy"] / curves["ML_Strategy"].cummax() - 1.0) * 100.0
    eq_dd = (curves["Equal_Weight_Top50"] / curves["Equal_Weight_Top50"].cummax() - 1.0) * 100.0
    ax2.fill_between(curves["Date"], ml_dd, 0, color="#1f77b4", alpha=0.35, label="ML Drawdown")
    ax2.plot(curves["Date"], eq_dd, color="#2ca02c", linewidth=1.2, linestyle="--", label="Top-50 Drawdown")
    ax2.set_ylabel("Drawdown (%)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    cum_path = output_dir / "cumulative_returns_comparison.png"
    fig.savefig(cum_path, dpi=180)
    plt.close(fig)
    paths["cumulative_returns"] = str(cum_path)

    # 2. ML Model Comparison Chart
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(metrics_df))
    w = 0.25
    ax.bar(x - w, metrics_df["Accuracy"], width=w, label="Accuracy", color="#4c72b0")
    ax.bar(x, metrics_df["ROC_AUC"], width=w, label="ROC-AUC", color="#55a868")
    ax.bar(x + w, metrics_df["F1_Score"], width=w, label="F1 Score", color="#c44e52")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("ML Model Performance Comparison (Out-of-Sample)", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    model_path = output_dir / "model_comparison.png"
    fig.savefig(model_path, dpi=180)
    plt.close(fig)
    paths["model_comparison"] = str(model_path)

    # 3. Portfolio Allocation & Sector Breakdown
    if not allocation.holdings_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        top_h = allocation.holdings_df.head(12).iloc[::-1]
        ax1.barh(top_h["Ticker"], top_h["Weight_Pct"], color="#1f77b4")
        ax1.set_xlabel("Portfolio Weight (%)", fontsize=11)
        ax1.set_title(
            f"Top Holdings ({allocation.risk_profile.title()} Portfolio)",
            fontsize=12,
            fontweight="bold",
        )

        sec_labels = list(allocation.sector_weights.keys())
        sec_vals = list(allocation.sector_weights.values())
        ax2.pie(
            sec_vals,
            labels=sec_labels,
            autopct="%1.1f%%",
            startangle=140,
            textprops={"fontsize": 9},
        )
        ax2.set_title("Sector Allocation", fontsize=12, fontweight="bold")

        fig.tight_layout()
        alloc_path = output_dir / "portfolio_allocation.png"
        fig.savefig(alloc_path, dpi=180)
        plt.close(fig)
        paths["portfolio_allocation"] = str(alloc_path)

    backtest_result.plot_paths = paths
    return paths
