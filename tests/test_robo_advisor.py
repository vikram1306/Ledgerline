"""Automated unit & integration tests (runs 100% locally with zero cloud keys)."""

from __future__ import annotations

import json
import unittest

from cloud.aws_lambda.lambda_function import lambda_handler
from cloud.gcp_cloud_function.main import handle_payload
from src.chatbot import FinancialAdvisorChatbot
from src.config import TOP_50_TICKERS, CloudConfig
from src.trading_bot import RoboAdvisorBot


class TestRoboAdvisorSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bot = RoboAdvisorBot(cloud_config=CloudConfig())
        cls.init_info = cls.bot.initialize(optimize_hyperparams=False)

    def test_top_50_universe_loaded(self) -> None:
        self.assertEqual(len(TOP_50_TICKERS), 50)
        self.assertGreaterEqual(self.init_info["tickers_loaded"], 45)
        self.assertFalse(self.bot.ohlcv_df.empty)
        self.assertFalse(self.bot.fundamentals_df.empty)

    def test_ml_models_compared(self) -> None:
        mdf = self.bot.model_result.metrics_df
        self.assertEqual(len(mdf), 4)
        self.assertIn("ROC_AUC", mdf.columns)
        self.assertTrue((mdf["ROC_AUC"] > 0.40).all())

    def test_portfolio_optimization_constraints(self) -> None:
        alloc = self.bot.recommend_portfolio(
            capital=100_000.0, risk_profile="moderate", save_plots=False
        )
        self.assertFalse(alloc.holdings_df.empty)
        total_w = alloc.holdings_df["Weight"].sum()
        self.assertAlmostEqual(total_w, 0.95, places=1)
        self.assertAlmostEqual(alloc.invested_capital + alloc.cash_reserve, 100_000.0, delta=10.0)

    def test_local_chatbot_intents(self) -> None:
        chatbot = FinancialAdvisorChatbot(self.bot)
        r1 = chatbot.reply("Optimize an aggressive portfolio for $50,000")
        self.assertEqual(r1.intent, "OptimizePortfolio")
        self.assertIn("Local Financial NLP", r1.backend)

        r2 = chatbot.reply("Compare ML models")
        self.assertEqual(r2.intent, "CompareModels")

        r3 = chatbot.reply("Show fundamentals for AAPL")
        self.assertEqual(r3.intent, "StockFundamentals")

    def test_serverless_handlers_locally(self) -> None:
        aws_resp = lambda_handler({"action": "optimize", "capital": 80000, "risk_profile": "conservative"})
        self.assertEqual(aws_resp["statusCode"], 200)
        body = json.loads(aws_resp["body"])
        self.assertEqual(body["risk_profile"], "conservative")

        gcp_resp = handle_payload({"queryResult": {"queryText": "Show backtest performance"}})
        self.assertIn("fulfillmentText", gcp_resp)


if __name__ == "__main__":
    unittest.main()
