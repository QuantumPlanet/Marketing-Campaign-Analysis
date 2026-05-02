"""Centralised filesystem paths.

All other modules MUST import paths from here instead of hard-coding strings.
The repository is expected to be laid out as:

    <repo_root>/
        keyword_extraction/
        topic_classification/
        sentiment_analysis/
        aspect_based_sentiment/
        trend_prediction/
        dashboard/                <- this package

Which makes ``REPO_ROOT = dashboard/..``.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:
    pass

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = PACKAGE_ROOT.parent

DATA_DIR: Path = PACKAGE_ROOT / "data"
DOCS_DIR: Path = PACKAGE_ROOT / "docs"
SCRIPTS_DIR: Path = PACKAGE_ROOT / "scripts"

SOCIAL_POSTS_PARQUET: Path = DATA_DIR / "social_posts.parquet"
SOCIAL_POSTS_ENRICHED_PARQUET: Path = DATA_DIR / "social_posts_enriched.parquet"
TREND_COMBINATIONS_CSV: Path = DATA_DIR / "trend_combinations.csv"
TREND_SUMMARY_JSON: Path = DATA_DIR / "trend_summary.json"

TEAMMATE_TREND_DIR: Path = REPO_ROOT / "trend_prediction"
TEAMMATE_TOPIC_DIR: Path = REPO_ROOT / "topic_classification"
TEAMMATE_SENTIMENT_DIR: Path = REPO_ROOT / "sentiment_analysis"
TEAMMATE_ABSA_DIR: Path = REPO_ROOT / "aspect_based_sentiment"
TEAMMATE_KEYWORD_DIR: Path = REPO_ROOT / "keyword_extraction"

TEAMMATE_WANG_DIR: Path = TEAMMATE_TREND_DIR
TEAMMATE_LIU_DIR: Path = TEAMMATE_TOPIC_DIR
TEAMMATE_XU_DIR: Path = TEAMMATE_SENTIMENT_DIR
TEAMMATE_CHAN_DIR: Path = TEAMMATE_ABSA_DIR
TEAMMATE_FAN_DIR: Path = TEAMMATE_KEYWORD_DIR


def _env_path(var: str, default: Path) -> Path:
    """Return an absolute Path either from env var (relative or absolute) or fall back."""

    raw = os.environ.get(var)
    if not raw:
        return default
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / raw
    return candidate


MAIN_DATASET_XLSX: Path = _env_path(
    "MAIN_DATASET_XLSX", TEAMMATE_TREND_DIR / "Social Media Engagement Dataset.xlsx"
)
TREND_REPORT_TXT: Path = _env_path(
    "TREND_REPORT_TXT", TEAMMATE_TREND_DIR / "predictive_analysis_report.txt"
)

ABSA_MODEL_BIN: Path = TEAMMATE_ABSA_DIR / "best_absa_model.bin"
TOPIC_MODEL_JOBLIB: Path = TEAMMATE_TOPIC_DIR / "models" / "best_topic_model.joblib"
SENTIMENT_TRANSFORMER_DIR: Path = (
    TEAMMATE_SENTIMENT_DIR / "artifacts" / "transformer_sentiment_model"
)


KEYWORD_API_URL: str = os.environ.get("KEYWORD_API_URL", "http://127.0.0.1:8001")
TOPIC_API_URL: str = os.environ.get("TOPIC_API_URL", "http://127.0.0.1:8002")
SENTIMENT_API_URL: str = os.environ.get("SENTIMENT_API_URL", "http://127.0.0.1:8003")
ABSA_API_URL: str = os.environ.get("ABSA_API_URL", "http://127.0.0.1:8004")


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
