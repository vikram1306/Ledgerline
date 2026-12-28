"""Command-Line Interface for the ML Robo-Advisor Trading System.

Runs 100% locally without any cloud keys, or optionally prompts for keys
when `--ask-keys` is passed.
"""

from __future__ import annotations

import argparse
import getpass

from src.chatbot import FinancialAdvisorChatbot
from src.config import CloudConfig
from src.trading_bot import RoboAdvisorBot


def prompt_optional_keys() -> CloudConfig:
    """Interactively prompt the user for optional cloud/API keys (press Enter to skip)."""
    print("\n--- Optional Cloud & API Key Setup (press Enter to skip & run locally) ---")
    cfg = CloudConfig()
    cfg.alpha_vantage_api_key = getpass.getpass("Alpha Vantage API Key (optional): ").strip() or cfg.alpha_vantage_api_key
    cfg.aws_access_key_id = getpass.getpass("AWS Access Key ID (optional): ").strip() or cfg.aws_access_key_id
    if cfg.aws_access_key_id:
        cfg.aws_secret_access_key = getpass.getpass("AWS Secret Access Key: ").strip() or cfg.aws_secret_access_key
        cfg.aws_lex_bot_id = input("AWS Lex Bot ID: ").strip() or cfg.aws_lex_bot_id
        cfg.aws_lex_bot_alias_id = input("AWS Lex Bot Alias ID: ").strip() or cfg.aws_lex_bot_alias_id
    cfg.dialogflow_project_id = input("Google Dialogflow Project ID (optional): ").strip() or cfg.dialogflow_project_id
    print(f"Mode Summary: {cfg.mode_summary()}\n")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Robo-Advisor ML Trading CLI")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Investment capital in USD")
    parser.add_argument("--risk", choices=["conservative", "moderate", "aggressive"], default="moderate")
    parser.add_argument("--chat", action="store_true", help="Launch interactive advisor chatbot")
    parser.add_argument("--ask-keys", action="store_true", help="Prompt for optional AWS/GCP/AlphaVantage keys")
    parser.add_argument("--execute", action="store_true", help="Simulate paper trade execution")
    parser.add_argument("--refresh", action="store_true", help="Force refresh market data from Yahoo Finance")
    args = parser.parse_args()

    cloud_cfg = prompt_optional_keys() if args.ask_keys else CloudConfig()
    bot = RoboAdvisorBot(cloud_config=cloud_cfg)
    init_info = bot.initialize(force_refresh=args.refresh)

    print(f"\n[Initialized] Source={init_info['data_source']} | Tickers={init_info['tickers_loaded']} | Best Model={init_info['best_model']}")
    print("\n=== ML Model Comparison ===")
    print(bot.model_result.metrics_df.to_string(index=False))

    print("\n=== Backtest Performance ===")
    print(bot.backtest_result.summary_df.to_string(index=False))

    alloc = bot.recommend_portfolio(capital=args.capital, risk_profile=args.risk, save_plots=True)
    print(f"\n=== Optimized {args.risk.title()} Portfolio (${args.capital:,.0f}) ===")
    print(
        f"Expected Return: {alloc.expected_annual_return*100:.2f}% | "
        f"Volatility: {alloc.expected_annual_volatility*100:.2f}% | "
        f"Sharpe: {alloc.expected_sharpe_ratio:.2f} | "
        f"Cash Reserve: ${alloc.cash_reserve:,.2f}"
    )
    print(alloc.holdings_df.head(15).to_string(index=False))
    print(f"\nSaved plots: {bot.backtest_result.plot_paths}")

    if args.execute:
        orders = bot.execute_paper_trades(alloc)
        print(f"\nExecuted {len(orders)} paper-trading orders.")

    if args.chat:
        chatbot = FinancialAdvisorChatbot(bot, cloud_cfg)
        print("\n=== AI Robo-Advisor Chat (type 'exit' to quit) ===")
        while True:
            user_in = input("You: ").strip()
            if user_in.lower() in {"exit", "quit", "q"}:
                break
            resp = chatbot.reply(user_in)
            print(f"\nAdvisor [{resp.backend}]:\n{resp.message}\n")


if __name__ == "__main__":
    main()
