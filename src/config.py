"""Configuration, Top-50 S&P 500 universe, and optional cloud key management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

load_dotenv(BASE_DIR / ".env")

# Top 50 US Large-Cap Companies (S&P 500 leaders across sectors)
TOP_50_TICKERS: List[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "BRK-B", "TSLA", "AVGO", "JPM",
    "LLY", "V", "UNH", "XOM", "MA",
    "COST", "JNJ", "PG", "HD", "ORCL",
    "NFLX", "BAC", "ABBV", "CRM", "CVX",
    "KO", "MRK", "PEP", "WMT", "AMD",
    "TMO", "ADBE", "CSCO", "ACN", "MCD",
    "LIN", "ABT", "WFC", "DHR", "QCOM",
    "TXN", "INTU", "PM", "AMAT", "GE",
    "CAT", "IBM", "DIS", "VZ", "PFE",
]

SECTOR_MAP: Dict[str, str] = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "AVGO": "Technology", "ORCL": "Technology", "CRM": "Technology",
    "AMD": "Technology", "ADBE": "Technology", "CSCO": "Technology",
    "ACN": "Technology", "QCOM": "Technology", "TXN": "Technology",
    "INTU": "Technology", "AMAT": "Technology", "IBM": "Technology",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "GOOGL": "Communication Services", "META": "Communication Services",
    "NFLX": "Communication Services", "DIS": "Communication Services",
    "VZ": "Communication Services",
    "BRK-B": "Financials", "JPM": "Financials", "V": "Financials",
    "MA": "Financials", "BAC": "Financials", "WFC": "Financials",
    "LLY": "Healthcare", "UNH": "Healthcare", "JNJ": "Healthcare",
    "ABBV": "Healthcare", "MRK": "Healthcare", "TMO": "Healthcare",
    "ABT": "Healthcare", "DHR": "Healthcare", "PFE": "Healthcare",
    "COST": "Consumer Staples", "PG": "Consumer Staples",
    "KO": "Consumer Staples", "PEP": "Consumer Staples",
    "WMT": "Consumer Staples", "PM": "Consumer Staples",
    "XOM": "Energy", "CVX": "Energy",
    "LIN": "Materials",
    "GE": "Industrials", "CAT": "Industrials",
}

RISK_PROFILES: Dict[str, Dict[str, float]] = {
    "conservative": {
        "max_weight": 0.08,
        "risk_aversion": 3.0,
        "signal_threshold": 0.56,
        "target_cash_buffer": 0.15,
    },
    "moderate": {
        "max_weight": 0.12,
        "risk_aversion": 1.5,
        "signal_threshold": 0.52,
        "target_cash_buffer": 0.05,
    },
    "aggressive": {
        "max_weight": 0.20,
        "risk_aversion": 0.6,
        "signal_threshold": 0.50,
        "target_cash_buffer": 0.00,
    },
}


@dataclass
class CloudConfig:
    """Optional cloud & API credentials.

    The system runs 100% locally when all fields are None/empty.
    """

    alpha_vantage_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("ALPHA_VANTAGE_API_KEY") or None
    )
    aws_access_key_id: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID") or None
    )
    aws_secret_access_key: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY") or None
    )
    aws_region: str = field(
        default_factory=lambda: os.getenv("AWS_REGION") or "us-east-1"
    )
    aws_lex_bot_id: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_LEX_BOT_ID") or None
    )
    aws_lex_bot_alias_id: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_LEX_BOT_ALIAS_ID") or None
    )
    aws_lex_locale_id: str = field(
        default_factory=lambda: os.getenv("AWS_LEX_LOCALE_ID") or "en_US"
    )
    dialogflow_project_id: Optional[str] = field(
        default_factory=lambda: os.getenv("DIALOGFLOW_PROJECT_ID") or None
    )
    dialogflow_language_code: str = field(
        default_factory=lambda: os.getenv("DIALOGFLOW_LANGUAGE_CODE") or "en"
    )
    google_application_credentials: Optional[str] = field(
        default_factory=lambda: os.getenv("GOOGLE_APPLICATION_CREDENTIALS") or None
    )
    openai_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None
    )
    gemini_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or None
    )

    @property
    def has_aws_lex(self) -> bool:
        return bool(
            self.aws_access_key_id
            and self.aws_secret_access_key
            and self.aws_lex_bot_id
            and self.aws_lex_bot_alias_id
        )

    @property
    def has_dialogflow(self) -> bool:
        return bool(
            self.dialogflow_project_id and self.google_application_credentials
        )

    @property
    def has_alpha_vantage(self) -> bool:
        return bool(self.alpha_vantage_api_key)

    @property
    def has_llm(self) -> bool:
        return bool(self.openai_api_key or self.gemini_api_key)

    def mode_summary(self) -> Dict[str, str]:
        return {
            "market_data": "Alpha Vantage + Yahoo Finance" if self.has_alpha_vantage else "Yahoo Finance / Local Cache",
            "chatbot": (
                "AWS Lex V2"
                if self.has_aws_lex
                else ("Google Dialogflow" if self.has_dialogflow else "Local Financial NLP (Zero-Cloud)")
            ),
            "llm_enhancer": (
                "OpenAI" if self.openai_api_key else ("Gemini" if self.gemini_api_key else "Disabled (Local)")
            ),
        }
