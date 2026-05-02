"""Load Wang Yining's social media engagement dataset (xlsx) into a canonical parquet.

Input : <repo>/trend_prediction - Wang Yining/Social Media Engagement Dataset.xlsx
Output: <repo>/dashboard/data/social_posts.parquet

The dataset has 26 columns (discovered from brand_name.ipynb). We apply lightweight
standardisation only:

- coerce `timestamp` to pandas datetime
- normalise a handful of string columns (strip, lower-case copies for filters)
- enforce numeric dtypes on engagement counters
- drop rows where `timestamp` is not parseable (should not happen in the provided file)
- add convenience columns: `date`, `year_month`, `week_start`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dashboard.logger import get_logger
from dashboard.paths import (
    MAIN_DATASET_XLSX,
    SOCIAL_POSTS_PARQUET,
    ensure_data_dir,
)

LOG = get_logger(__name__)

EXPECTED_COLUMNS: list[str] = [
    "timestamp",
    "day_of_week",
    "platform",
    "location",
    "language",
    "text_content",
    "hashtags",
    "mentions",
    "keywords",
    "topic_category",
    "sentiment_score",
    "sentiment_label",
    "emotion_type",
    "toxicity_score",
    "likes_count",
    "shares_count",
    "comments_count",
    "impressions",
    "engagement_rate",
    "brand_name",
    "product_name",
    "campaign_name",
    "campaign_phase",
    "user_past_sentiment_avg",
    "user_engagement_growth",
    "buzz_change_rate",
]

STRING_COLUMNS: list[str] = [
    "day_of_week",
    "platform",
    "location",
    "language",
    "text_content",
    "hashtags",
    "mentions",
    "keywords",
    "topic_category",
    "sentiment_label",
    "emotion_type",
    "brand_name",
    "product_name",
    "campaign_name",
    "campaign_phase",
]

NUMERIC_COLUMNS: list[str] = [
    "sentiment_score",
    "toxicity_score",
    "likes_count",
    "shares_count",
    "comments_count",
    "impressions",
    "engagement_rate",
    "user_past_sentiment_avg",
    "user_engagement_growth",
    "buzz_change_rate",
]


def _validate_schema(frame: pd.DataFrame) -> None:
    """Fail fast if the xlsx has drifted from the expected schema."""

    missing = [col for col in EXPECTED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}. "
            f"Found columns: {list(frame.columns)}"
        )


def _standardise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    before = len(frame)
    frame = frame.dropna(subset=["timestamp"]).reset_index(drop=True)
    dropped = before - len(frame)
    if dropped:
        LOG.warning("Dropped %d rows with unparseable timestamp", dropped)

    for col in STRING_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].fillna("").astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)

    frame["date"] = frame["timestamp"].dt.date.astype("datetime64[ns]")
    frame["year_month"] = frame["timestamp"].dt.to_period("M").astype(str)
    frame["week_start"] = (
        frame["timestamp"] - pd.to_timedelta(frame["timestamp"].dt.weekday, unit="d")
    ).dt.normalize()

    return frame


def load_posts(xlsx_path: Path | None = None, output: Path | None = None) -> Path:
    """End-to-end ETL; returns the parquet path that was written."""

    src = Path(xlsx_path) if xlsx_path else MAIN_DATASET_XLSX
    dst = Path(output) if output else SOCIAL_POSTS_PARQUET
    ensure_data_dir()

    if not src.exists():
        raise FileNotFoundError(
            f"Source xlsx not found at {src}. Check that Wang Yining's file is in place."
        )

    LOG.info("Loading xlsx from %s (size=%.2f MB)", src, src.stat().st_size / 1e6)

    try:
        frame = pd.read_excel(src, engine="openpyxl")
    except Exception as exc:
        LOG.error("Failed to read xlsx %s: %s", src, exc, exc_info=True)
        raise

    LOG.info("Raw shape: %s | columns=%d", frame.shape, len(frame.columns))
    _validate_schema(frame)

    frame = _standardise(frame)

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(dst, index=False)
    except Exception as exc:
        LOG.error("Failed to write parquet %s: %s", dst, exc, exc_info=True)
        raise

    LOG.info(
        "Saved %d rows to %s | brands=%d products=%d campaigns=%d platforms=%d",
        len(frame),
        dst,
        frame["brand_name"].replace("", pd.NA).dropna().nunique(),
        frame["product_name"].replace("", pd.NA).dropna().nunique(),
        frame["campaign_name"].replace("", pd.NA).dropna().nunique(),
        frame["platform"].replace("", pd.NA).dropna().nunique(),
    )
    return dst


def _smoke_test(parquet_path: Path) -> None:
    """Light validation that the parquet looks sane."""

    frame = pd.read_parquet(parquet_path)
    assert len(frame) >= 1000, f"Unexpectedly small dataset: {len(frame)} rows"
    for col in EXPECTED_COLUMNS:
        assert col in frame.columns, f"Column {col} missing after ETL"
    assert frame["timestamp"].notna().all(), "Timestamp nulls after standardisation"
    LOG.info("Smoke test passed (%d rows).", len(frame))


def main() -> None:
    parser = argparse.ArgumentParser(description="ETL xlsx -> parquet for dashboard")
    parser.add_argument("--input", type=Path, default=None, help="Override input xlsx")
    parser.add_argument("--output", type=Path, default=None, help="Override output parquet")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip post-write validation")
    args = parser.parse_args()

    out = load_posts(args.input, args.output)
    if not args.skip_smoke:
        _smoke_test(out)


if __name__ == "__main__":
    main()
