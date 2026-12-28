"""Dual-Mode AI Financial Advisor Chatbot.

Runs 100% locally out-of-the-box (Zero-Cloud NLP + intent/entity engine)
and optionally integrates AWS Lex V2, Google Dialogflow, or OpenAI/Gemini
when the user supplies credentials.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from src.config import TOP_50_TICKERS, CloudConfig
from src.trading_bot import RoboAdvisorBot


@dataclass
class ChatResponse:
    """Structured chatbot reply."""

    intent: str
    backend: str
    message: str
    data: Optional[Dict[str, Any]] = None


class FinancialAdvisorChatbot:
    """Conversational interface for trading insights and portfolio optimization."""

    def __init__(
        self,
        bot: RoboAdvisorBot,
        cloud_config: Optional[CloudConfig] = None,
    ) -> None:
        self.bot = bot
        self.cloud_config = cloud_config or bot.cloud_config

    def _extract_capital(self, text: str, default: float = 100_000.0) -> float:
        m = re.search(r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([kKmM]?)", text)
        if not m:
            return default
        val = float(m.group(1).replace(",", ""))
        suffix = m.group(2).lower()
        if suffix == "k":
            val *= 1_000.0
        elif suffix == "m":
            val *= 1_000_000.0
        return max(val, 1_000.0) if val >= 100 else default

    def _extract_risk(self, text: str, default: str = "moderate") -> str:
        low = text.lower()
        for r in ("conservative", "moderate", "aggressive"):
            if r in low:
                return r
        if "low risk" in low or "safe" in low:
            return "conservative"
        if "high risk" in low or "growth" in low:
            return "aggressive"
        return default

    def _extract_ticker(self, text: str) -> Optional[str]:
        tokens = re.findall(r"\b[A-Z]{1,5}(?:-[A-Z])?\b", text.upper())
        for tok in tokens:
            if tok in TOP_50_TICKERS:
                return tok
        return None

    def _classify_intent(self, text: str) -> str:
        low = text.lower()
        if any(k in low for k in ("help", "what can you do", "commands")):
            return "Help"
        if any(k in low for k in ("execute", "place order", "buy portfolio", "trade now")):
            return "ExecuteTrades"
        if any(k in low for k in ("optimize", "allocate", "build portfolio", "recommend portfolio", "invest")):
            return "OptimizePortfolio"
        if any(k in low for k in ("model", "accuracy", "auc", "compare", "gradient", "random forest")):
            return "CompareModels"
        if any(k in low for k in ("backtest", "performance", "sharpe", "return", "drawdown")):
            return "PortfolioPerformance"
        if any(k in low for k in ("fundamental", "pe ", "p/e", "roe", "valuation", "ratio")):
            return "StockFundamentals"
        if any(k in low for k in ("signal", "top pick", "buy", "sell", "predict", "outlook")):
            return "GetTradingSignal"
        return "Help"

    def _try_aws_lex(self, user_message: str, session_id: str) -> Optional[str]:
        if not self.cloud_config.has_aws_lex:
            return None
        try:
            import boto3  # type: ignore

            client = boto3.client(
                "lexv2-runtime",
                region_name=self.cloud_config.aws_region,
                aws_access_key_id=self.cloud_config.aws_access_key_id,
                aws_secret_access_key=self.cloud_config.aws_secret_access_key,
            )
            resp = client.recognize_text(
                botId=self.cloud_config.aws_lex_bot_id,
                botAliasId=self.cloud_config.aws_lex_bot_alias_id,
                localeId=self.cloud_config.aws_lex_locale_id,
                sessionId=session_id,
                text=user_message,
            )
            intent_name = resp.get("sessionState", {}).get("intent", {}).get("name")
            return intent_name
        except Exception:
            return None

    def _try_dialogflow(self, user_message: str, session_id: str) -> Optional[str]:
        if not self.cloud_config.has_dialogflow:
            return None
        try:
            from google.cloud import dialogflow_v2 as dialogflow  # type: ignore

            client = dialogflow.SessionsClient()
            session = client.session_path(self.cloud_config.dialogflow_project_id, session_id)
            text_input = dialogflow.TextInput(
                text=user_message, language_code=self.cloud_config.dialogflow_language_code
            )
            query_input = dialogflow.QueryInput(text=text_input)
            resp = client.detect_intent(request={"session": session, "query_input": query_input})
            return resp.query_result.intent.display_name
        except Exception:
            return None

    def reply(self, user_message: str, session_id: str = "local-session") -> ChatResponse:
        """Process a user query and return a grounded financial advisor response."""
        if self.bot.model_result is None:
            self.bot.initialize()

        backend = "Local Financial NLP (Zero-Cloud)"
        intent = None

        lex_intent = self._try_aws_lex(user_message, session_id)
        if lex_intent:
            intent = lex_intent
            backend = "AWS Lex V2 + Local ML Engine"
        else:
            df_intent = self._try_dialogflow(user_message, session_id)
            if df_intent:
                intent = df_intent
                backend = "Google Dialogflow + Local ML Engine"

        if not intent:
            intent = self._classify_intent(user_message)

        return self._fulfill_intent(intent, user_message, backend)

    def _fulfill_intent(self, intent: str, user_message: str, backend: str) -> ChatResponse:
        if intent == "OptimizePortfolio":
            capital = self._extract_capital(user_message, default=100_000.0)
            risk = self._extract_risk(user_message, default="moderate")
            alloc = self.bot.recommend_portfolio(capital=capital, risk_profile=risk, save_plots=False)
            top5 = alloc.holdings_df.head(5)
            lines = [
                f"**Optimized {risk.title()} Portfolio for ${capital:,.0f}**",
                f"- Expected Annual Return: **{alloc.expected_annual_return * 100:.2f}%** | "
                f"Volatility: **{alloc.expected_annual_volatility * 100:.2f}%** | "
                f"Sharpe: **{alloc.expected_sharpe_ratio:.2f}**",
                f"- Cash Reserve: **${alloc.cash_reserve:,.2f}** | Active Positions: **{len(alloc.holdings_df)}**",
                "",
                "**Top 5 Allocations:**",
            ]
            for _, r in top5.iterrows():
                lines.append(
                    f"- **{r['Ticker']}** ({r['Sector']}): {r['Weight_Pct']:.1f}% "
                    f"(${r['Allocation_USD']:,.0f}, ~{r['Shares']} sh @ ${r['Latest_Price']:.2f}, "
                    f"ML Prob: {r['ML_Confidence']:.2%})"
                )
            return ChatResponse(
                intent=intent,
                backend=backend,
                message="\n".join(lines),
                data={"risk_profile": risk, "capital": capital},
            )

        if intent == "GetTradingSignal":
            ticker = self._extract_ticker(user_message)
            signals = self.bot.get_latest_signals()
            if ticker:
                row = signals[signals["Ticker"] == ticker]
                if not row.empty:
                    r = row.iloc[0]
                    msg = (
                        f"**{ticker} ML Trading Signal**: **{r['pred_signal']}** "
                        f"(Upward Probability: **{r['pred_prob']:.2%}**, Latest Close: **${r['Close']:.2f}**)."
                    )
                    return ChatResponse(intent=intent, backend=backend, message=msg, data={"ticker": ticker})

            top_buys = signals.head(5)
            lines = ["**Top 5 ML Buy Signals (5-Day Horizon):**"]
            for _, r in top_buys.iterrows():
                lines.append(
                    f"- **{r['Ticker']}**: {r['pred_signal']} (Confidence: {r['pred_prob']:.2%}, Close: ${r['Close']:.2f})"
                )
            return ChatResponse(intent=intent, backend=backend, message="\n".join(lines))

        if intent == "CompareModels":
            mdf = self.bot.model_result.metrics_df
            lines = [f"**ML Model Comparison (Best: {self.bot.model_result.best_model_name})**"]
            for _, r in mdf.iterrows():
                lines.append(
                    f"- **{r['Model']}**: ROC-AUC={r['ROC_AUC']:.4f}, "
                    f"Accuracy={r['Accuracy']:.4f}, F1={r['F1_Score']:.4f}, "
                    f"Signal Sharpe={r['Signal_Sharpe']:.2f}"
                )
            return ChatResponse(intent=intent, backend=backend, message="\n".join(lines))

        if intent == "PortfolioPerformance":
            sdf = self.bot.backtest_result.summary_df
            lines = ["**Out-of-Sample Backtest Performance Comparison:**"]
            for _, r in sdf.iterrows():
                lines.append(
                    f"- **{r['Strategy']}**: Cumulative={r['Cumulative_Return_Pct']:.2f}%, "
                    f"Ann. Return={r['Annualized_Return_Pct']:.2f}%, "
                    f"Sharpe={r['Sharpe_Ratio']:.2f}, Max Drawdown={r['Max_Drawdown_Pct']:.2f}%"
                )
            return ChatResponse(intent=intent, backend=backend, message="\n".join(lines))

        if intent == "StockFundamentals":
            ticker = self._extract_ticker(user_message) or "AAPL"
            fdf = self.bot.fundamentals_df
            row = fdf[fdf["Ticker"] == ticker]
            if row.empty:
                return ChatResponse(intent=intent, backend=backend, message=f"No fundamental data found for {ticker}.")
            r = row.iloc[0]
            msg = (
                f"**{ticker} Fundamentals ({r['Sector']})**:\n"
                f"- P/E Ratio: **{r['PE_Ratio']:.2f}** | P/B Ratio: **{r['PB_Ratio']:.2f}**\n"
                f"- ROE: **{r['ROE'] * 100:.1f}%** | Profit Margin: **{r['Profit_Margin'] * 100:.1f}%**\n"
                f"- Revenue Growth: **{r['Revenue_Growth'] * 100:.1f}%** | Debt/Equity: **{r['Debt_to_Equity']:.1f}**"
            )
            return ChatResponse(intent=intent, backend=backend, message=msg)

        if intent == "ExecuteTrades":
            orders = self.bot.execute_paper_trades()
            total = sum(o["notional_usd"] for o in orders)
            msg = (
                f"Executed **{len(orders)} paper-trading orders** totaling **${total:,.2f}** "
                f"for the latest optimized portfolio."
            )
            return ChatResponse(intent=intent, backend=backend, message=msg, data={"orders_count": len(orders)})

        help_msg = (
            "I am your **AI Robo-Advisor**. Ask me things like:\n"
            "- *\"Optimize a moderate portfolio for $100,000\"*\n"
            "- *\"What are the top ML trading signals today?\"* or *\"Signal for NVDA\"*\n"
            "- *\"Compare the ML models\"*\n"
            "- *\"Show backtest performance and Sharpe ratio\"*\n"
            "- *\"Show fundamentals for AAPL\"*\n"
            "- *\"Execute paper trades\"*"
        )
        return ChatResponse(intent="Help", backend=backend, message=help_msg)
