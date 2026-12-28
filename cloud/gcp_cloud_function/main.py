"""Google Cloud Functions HTTP Handler for Robo-Advisor & Dialogflow Webhook.

Runs locally via `python cloud/gcp_cloud_function/main.py` without GCP credentials.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import FinancialAdvisorChatbot
from src.trading_bot import RoboAdvisorBot

_BOT: RoboAdvisorBot | None = None


def _get_bot() -> RoboAdvisorBot:
    global _BOT
    if _BOT is None:
        _BOT = RoboAdvisorBot()
        _BOT.initialize(optimize_hyperparams=False)
    return _BOT


def handle_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Process either a Dialogflow webhook payload or a direct JSON API request."""
    bot = _get_bot()

    # Dialogflow ES / CX webhook format
    if "queryResult" in payload:
        query_text = payload["queryResult"].get("queryText", "help")
        resp = FinancialAdvisorChatbot(bot).reply(query_text)
        return {
            "fulfillmentText": resp.message,
            "fulfillmentMessages": [{"text": {"text": [resp.message]}}],
        }

    action = payload.get("action", "optimize")
    if action == "optimize":
        alloc = bot.recommend_portfolio(
            capital=float(payload.get("capital", 100_000.0)),
            risk_profile=str(payload.get("risk_profile", "moderate")),
            save_plots=False,
        )
        return {
            "risk_profile": alloc.risk_profile,
            "expected_sharpe_ratio": alloc.expected_sharpe_ratio,
            "holdings": alloc.holdings_df.head(15).to_dict(orient="records"),
        }
    if action == "chat":
        resp = FinancialAdvisorChatbot(bot).reply(str(payload.get("message", "help")))
        return {"intent": resp.intent, "reply": resp.message}

    return {"backtest": bot.backtest_result.summary_df.to_dict(orient="records")}


def robo_advisor_http(request: Any) -> Tuple[str, int, Dict[str, str]]:
    """Google Cloud Functions HTTP entrypoint."""
    payload = request.get_json(silent=True) or {}
    result = handle_payload(payload)
    return json.dumps(result), 200, {"Content-Type": "application/json"}


if __name__ == "__main__":
    df_webhook = {"queryResult": {"queryText": "Optimize a conservative portfolio for $75,000"}}
    print(json.dumps(handle_payload(df_webhook), indent=2))
