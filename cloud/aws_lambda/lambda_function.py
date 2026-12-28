"""AWS Lambda Handler for Robo-Advisor Trading & Lex V2 Fulfillment.

Supports:
1. API Gateway HTTP/REST requests (optimize, signals, backtest, execute).
2. AWS Lex V2 fulfillment webhook events.
3. Local execution via `python cloud/aws_lambda/lambda_function.py` (no AWS account needed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import FinancialAdvisorChatbot
from src.trading_bot import RoboAdvisorBot

_BOT_INSTANCE: RoboAdvisorBot | None = None


def _get_bot() -> RoboAdvisorBot:
    global _BOT_INSTANCE
    if _BOT_INSTANCE is None:
        _BOT_INSTANCE = RoboAdvisorBot()
        _BOT_INSTANCE.initialize(optimize_hyperparams=False)
    return _BOT_INSTANCE


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """AWS Lambda entrypoint."""
    bot = _get_bot()

    # 1. AWS Lex V2 Fulfillment Event
    if "sessionState" in event and "interpretations" in event:
        intent_name = event["sessionState"]["intent"]["name"]
        input_text = event.get("inputTranscript", intent_name)
        chatbot = FinancialAdvisorChatbot(bot)
        resp = chatbot.reply(input_text)
        return {
            "sessionState": {
                "dialogAction": {"type": "Close"},
                "intent": {"name": intent_name, "state": "Fulfilled"},
            },
            "messages": [{"contentType": "PlainText", "content": resp.message}],
        }

    # 2. API Gateway / Direct JSON Event
    body = event.get("body", event)
    if isinstance(body, str):
        body = json.loads(body) if body else {}

    action = body.get("action", "optimize")
    if action == "optimize":
        capital = float(body.get("capital", 100_000.0))
        risk_profile = str(body.get("risk_profile", "moderate"))
        alloc = bot.recommend_portfolio(capital=capital, risk_profile=risk_profile, save_plots=False)
        payload = {
            "risk_profile": alloc.risk_profile,
            "total_capital": alloc.total_capital,
            "expected_annual_return": alloc.expected_annual_return,
            "expected_annual_volatility": alloc.expected_annual_volatility,
            "expected_sharpe_ratio": alloc.expected_sharpe_ratio,
            "holdings": alloc.holdings_df.head(15).to_dict(orient="records"),
        }
    elif action == "execute":
        orders = bot.execute_paper_trades()
        payload = {"orders_executed": len(orders), "orders": orders[:15]}
    elif action == "chat":
        msg = str(body.get("message", "help"))
        resp = FinancialAdvisorChatbot(bot).reply(msg)
        payload = {"intent": resp.intent, "backend": resp.backend, "reply": resp.message}
    else:
        payload = {
            "best_model": bot.model_result.best_model_name,
            "backtest_summary": bot.backtest_result.summary_df.to_dict(orient="records"),
        }

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


if __name__ == "__main__":
    sample_event = {"action": "optimize", "capital": 150000, "risk_profile": "aggressive"}
    print(json.dumps(json.loads(lambda_handler(sample_event)["body"]), indent=2))
