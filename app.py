"""Ledgerline's interactive portfolio research dashboard."""

from __future__ import annotations

import json
from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

from cloud.aws_lambda.lambda_function import lambda_handler
from src.chatbot import FinancialAdvisorChatbot
from src.config import CloudConfig
from src.trading_bot import RoboAdvisorBot

st.set_page_config(page_title="Ledgerline", page_icon="◆", layout="wide")

st.markdown(
    """
<style>
.block-container {max-width:90rem;padding-top:3.5rem}
[data-testid="stMetric"] {border-top:3px solid #234dc1;background:white;padding:14px}
[data-testid="stMetricValue"] {font-size:clamp(1.3rem,2vw,2rem)}
.mast {border-block:2px solid #162342;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;padding:12px 0}
.mast strong {font: bold 44px Georgia;letter-spacing:-2px}
.mast span {font: bold 12px monospace;letter-spacing:2px;color:#234dc1}
</style>
<div class="mast"><strong>Ledgerline</strong><span>MARKET RESEARCH / US 50</span></div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Portfolio settings")
    capital = st.number_input("Starting capital (USD)", min_value=1000.0, value=100_000.0, step=5000.0)
    risk_profile = st.selectbox("Risk profile", ["conservative", "moderate", "aggressive"], index=1, format_func=str.title)
    rebalance_horizon = st.selectbox("Prediction horizon", [5, 10, 20], format_func=lambda days: f"{days} trading days")

    with st.expander("Allocation controls"):
        max_weight = st.slider("Target position cap (%)", 4, 30, 12) / 100
        signal_threshold = st.slider("Minimum buy probability (%)", 45, 65, 52) / 100

    with st.expander("Data and integrations"):
        cloud_enabled = st.toggle("Enable optional integrations")
        cloud_config = CloudConfig()
        if cloud_enabled:
            cloud_config.alpha_vantage_api_key = st.text_input(
                "Alpha Vantage API key", type="password", value=cloud_config.alpha_vantage_api_key or ""
            ) or None
            cloud_config.aws_access_key_id = st.text_input(
                "AWS access key ID", type="password", value=cloud_config.aws_access_key_id or ""
            ) or None
            cloud_config.aws_secret_access_key = st.text_input(
                "AWS secret access key", type="password", value=cloud_config.aws_secret_access_key or ""
            ) or None
            cloud_config.aws_lex_bot_id = st.text_input("Lex bot ID", value=cloud_config.aws_lex_bot_id or "") or None
            cloud_config.aws_lex_bot_alias_id = st.text_input("Lex alias ID", value=cloud_config.aws_lex_bot_alias_id or "") or None
            cloud_config.dialogflow_project_id = st.text_input(
                "Dialogflow project ID", value=cloud_config.dialogflow_project_id or ""
            ) or None
            st.caption("Dialogflow uses the service account configured in your environment.")
        else:
            cloud_config = replace(
                cloud_config, alpha_vantage_api_key=None, aws_access_key_id=None,
                aws_secret_access_key=None, dialogflow_project_id=None,
                openai_api_key=None, gemini_api_key=None,
            )
        refresh = st.button("Refresh data and retrain", width="stretch")
    st.caption("Research and simulated trades only.")


def get_bot() -> RoboAdvisorBot:
    """Keep the trained model and paper-trading ledger in this browser session."""
    previous_bot = st.session_state.get("bot")
    training_settings = (rebalance_horizon, cloud_config.alpha_vantage_api_key)
    if previous_bot is None or refresh or st.session_state.training_settings != training_settings:
        with st.spinner("Training models and running the backtest…"):
            bot = RoboAdvisorBot(cloud_config)
            bot.initialize(horizon_days=rebalance_horizon, force_refresh=refresh)
        if previous_bot is not None:
            bot.trade_ledger = previous_bot.trade_ledger
        st.session_state.bot = bot
        st.session_state.training_settings = training_settings

    bot = st.session_state.bot
    bot.cloud_config = cloud_config
    return bot


def cumulative_chart(curves: pd.DataFrame) -> alt.Chart:
    returns = curves.rename(columns={
        "ML_Strategy": "ML strategy",
        "Equal_Weight_Top50": "Equal-weight benchmark",
        "Momentum_Baseline": "Momentum baseline",
    }).melt("Date", var_name="Strategy", value_name="Growth")
    returns["Return"] = returns["Growth"] - 1
    return alt.Chart(returns).mark_line(strokeWidth=2.5).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Return:Q", title="Cumulative return", axis=alt.Axis(format=".0%")),
        color=alt.Color(
            "Strategy:N",
            scale=alt.Scale(
                domain=["ML strategy", "Equal-weight benchmark", "Momentum baseline"],
                range=["#234dc1", "#bd5116", "#008375"],
            ),
            legend=alt.Legend(orient="bottom", title=None, columns=1),
        ),
        tooltip=[alt.Tooltip("Date:T", format="%b %d, %Y"), "Strategy:N", alt.Tooltip("Return:Q", format=".2%")],
    ).properties(height=310).interactive(bind_y=False)


bot = get_bot()
allocation = bot.recommend_portfolio(
    capital=capital, risk_profile=risk_profile, max_weight=max_weight,
    signal_threshold=signal_threshold, save_plots=False,
)
st.caption(f"Data: {bot.data_source}  ·  Best model: {bot.model_result.best_model_name}  ·  Horizon: {rebalance_horizon} trading days")

section = st.sidebar.radio("Research desk", ["Allocation", "Model rankings", "Strategy test", "Ask the desk", "Event simulator"])

if section == "Allocation":
    st.subheader("Portfolio overview")
    metrics = [
        ("Invested capital", f"${allocation.invested_capital:,.0f}"),
        ("Expected annual return", f"{allocation.expected_annual_return:.2%}"),
        ("Expected annual volatility", f"{allocation.expected_annual_volatility:.2%}"),
        ("Expected Sharpe ratio", f"{allocation.expected_sharpe_ratio:.2f}"),
    ]
    for column, (label, value) in zip(st.columns(4), metrics):
        column.metric(label, value)

    st.progress(min(1.0, max(0.0, allocation.invested_capital / capital)), text=f"{allocation.invested_capital / capital:.1%} of starting capital invested")
    performance, exposure = st.columns([3, 2], gap="large")
    with performance:
        with st.container(border=True):
            st.subheader("Strategy performance")
            st.caption("Cumulative returns over the model’s test period.")
            st.altair_chart(cumulative_chart(bot.backtest_result.curves_df), width="stretch")
    with exposure:
        with st.container(border=True):
            st.subheader("Sector exposure")
            st.caption(f"{len(allocation.holdings_df)} positions · ${allocation.cash_reserve:,.0f} cash reserve")
            sectors = pd.DataFrame(allocation.sector_weights.items(), columns=["Sector", "Weight"])
            if not sectors.empty:
                sectors["Weight"] /= 100
                chart = alt.Chart(sectors).mark_bar(color="#234dc1", cornerRadiusEnd=4).encode(
                    x=alt.X("Weight:Q", title="Share of starting capital", axis=alt.Axis(format=".0%")),
                    y=alt.Y("Sector:N", title=None, sort="-x", axis=alt.Axis(labelLimit=160)),
                    tooltip=["Sector:N", alt.Tooltip("Weight:Q", format=".2%")],
                ).properties(height=310)
                st.altair_chart(chart, width="stretch")

    st.subheader("Holdings")
    holdings = allocation.holdings_df.drop(columns="Weight_Pct")
    st.dataframe(
        holdings, hide_index=True, width="stretch",
        column_config={
            "Weight": st.column_config.NumberColumn("Weight", format="percent"),
            "Allocation_USD": st.column_config.NumberColumn("Allocation", format="dollar"),
            "Latest_Price": st.column_config.NumberColumn("Price", format="dollar"),
            "ML_Confidence": st.column_config.NumberColumn("ML confidence", format="percent"),
        },
    )
    download, trade = st.columns(2)
    download.download_button(
        "Download holdings CSV", allocation.holdings_df.to_csv(index=False).encode("utf-8"),
        file_name="ledgerline-holdings.csv", mime="text/csv",
    )
    if trade.button("Simulate paper trades", type="primary", disabled=holdings.empty):
        orders = bot.execute_paper_trades(allocation)
        st.success(f"Simulated {len(orders)} orders.")
    if bot.trade_ledger:
        with st.expander(f"Paper-trade ledger ({len(bot.trade_ledger)} orders)"):
            st.dataframe(bot.trade_ledger, hide_index=True, width="stretch")

if section == "Model rankings":
    st.subheader("Model comparison")
    st.caption("Classifier scores on the time-ordered test set.")
    model = bot.model_result
    model_chart = alt.Chart(model.metrics_df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("ROC_AUC:Q", title="ROC AUC", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Model:N", title=None, sort="-x"),
        color=alt.condition(
            alt.datum.Model == model.best_model_name, alt.value("#234dc1"), alt.value("#8293B4"),
        ),
        tooltip=["Model:N", alt.Tooltip("ROC_AUC:Q", title="ROC AUC", format=".4f")],
    ).properties(height=150)
    st.altair_chart(model_chart, width="stretch")
    st.dataframe(model.metrics_df, hide_index=True, width="stretch")
    if model.tuned_params:
        with st.expander(f"Tuned parameters · {model.best_model_name}"):
            st.json(model.tuned_params)

if section == "Strategy test":
    st.subheader("Backtest")
    st.caption("The ML strategy is compared with an equal-weight benchmark and a momentum baseline.")
    st.altair_chart(cumulative_chart(bot.backtest_result.curves_df), width="stretch")
    st.dataframe(
        bot.backtest_result.summary_df.rename(columns=lambda name: name.replace("_Pct", " (%)").replace("_", " ")),
        hide_index=True, width="stretch",
    )

if section == "Ask the desk":
    st.subheader("Advisor chat")
    st.caption(f"Backend: {cloud_config.mode_summary()['chatbot']}")
    history = st.session_state.setdefault("chat_history", [
        {"role": "assistant", "content": "Ask me about portfolio allocation, ML signals, model scores, or stock fundamentals."},
    ])
    with st.container(height=360, border=True):
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    if prompt := st.chat_input("Try: Show me the top ML signals"):
        with st.spinner("Preparing a reply…"):
            response = FinancialAdvisorChatbot(bot, cloud_config).reply(prompt)
        history.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"{response.message}\n\n*{response.backend} · {response.intent}*"},
        ])
        st.rerun()

if section == "Event simulator":
    st.subheader("Lambda simulator")
    st.caption("Send a JSON event to the AWS Lambda handler on this machine.")
    sample = json.dumps({"action": "optimize", "capital": capital, "risk_profile": risk_profile}, indent=2)
    payload = st.text_area("Event payload", value=sample, height=160)
    if st.button("Invoke handler", type="primary"):
        try:
            event = json.loads(payload)
            if not isinstance(event, dict):
                raise ValueError("Enter a JSON object.")
            result = lambda_handler(event)
            st.json(json.loads(result["body"]) if "body" in result else result)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            st.error(f"Invalid event: {error}")
