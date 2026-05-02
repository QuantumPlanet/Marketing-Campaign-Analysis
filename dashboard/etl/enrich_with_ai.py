"""Offline enrichment: add AI-predicted columns to social_posts.parquet.

Calls three running API services for each row in the dataset:
  - Sentiment API (Xu Zhiyao :8003)  → ai_sentiment_label, ai_pos/neg/neu_score
  - Topic API    (Liu Yujia :8002)   → ai_topic, ai_topic_conf
  - Keyword API  (Fan Zeyu :8001)    → ai_keywords_top5 (TF-IDF)

ABSA is NOT applied here because it requires per-row aspect selection; use the
dashboard's Product Aspect page for on-demand ABSA instead.

Run strategy:
  python -m dashboard.etl.enrich_with_ai --sample 1000
  # validates the pipeline, then confirm before full run:
  python -m dashboard.etl.enrich_with_ai

The script is resumable: it checks for an existing enriched parquet and only
processes rows that do NOT yet have ai_sentiment_label filled in.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from dashboard.dashboard.components.api_clients import (
    classify_topic,
    extract_keywords,
    predict_sentiment,
)
from dashboard.logger import get_logger
from dashboard.paths import (
    SOCIAL_POSTS_ENRICHED_PARQUET,
    SOCIAL_POSTS_PARQUET,
    ensure_data_dir,
)

LOG = get_logger(__name__)

AI_COLUMNS = [
    "ai_sentiment_label",
    "ai_pos_score",
    "ai_neg_score",
    "ai_neu_score",
    "ai_referral_score",
    "ai_community_score",
    "ai_discussion_score",
    "ai_topic",
    "ai_topic_conf",
    "ai_keywords_top5",
]

BATCH_SIZE = 50


def _enrich_row(row: pd.Series) -> dict:
    text = str(row.get("text_content", ""))
    hashtags = str(row.get("hashtags", ""))
    mentions = str(row.get("mentions", ""))
    keywords = str(row.get("keywords", ""))
    likes = float(row.get("likes_count", 0))
    shares = float(row.get("shares_count", 0))
    comments = float(row.get("comments_count", 0))
    impressions = float(row.get("impressions", 0))
    engagement = float(row.get("engagement_rate", 0))

    sent = predict_sentiment(
        text_content=text,
        hashtags=hashtags,
        mentions=mentions,
        keywords=keywords,
        likes_count=likes,
        shares_count=shares,
        comments_count=comments,
        impressions=impressions,
        engagement_rate=engagement,
    )
    topic = classify_topic(text)
    kw = extract_keywords(text, top_n=5, methods=["tfidf"])

    kw_raw = kw.get("tfidf", [])
    if kw_raw and isinstance(kw_raw[0], (list, tuple)):
        kw_str = ",".join(item[0] for item in kw_raw[:5])
    elif kw_raw and isinstance(kw_raw[0], dict):
        kw_str = ",".join(item.get("keyword", "") for item in kw_raw[:5])
    else:
        kw_str = ",".join(str(k) for k in kw_raw[:5])

    return {
        "ai_sentiment_label": sent.get("sentiment_label", ""),
        "ai_pos_score": sent.get("positive_score", 0.0),
        "ai_neg_score": sent.get("negative_score", 0.0),
        "ai_neu_score": sent.get("neutral_score", 0.0),
        "ai_referral_score": sent.get("referral_score", 0.0),
        "ai_community_score": sent.get("community_score", 0.0),
        "ai_discussion_score": sent.get("discussion_score", 0.0),
        "ai_topic": topic.get("label", ""),
        "ai_topic_conf": topic.get("confidence", 0.0),
        "ai_keywords_top5": kw_str,
    }


def enrich(sample: int | None = None) -> Path:
    ensure_data_dir()

    if SOCIAL_POSTS_ENRICHED_PARQUET.exists():
        df = pd.read_parquet(SOCIAL_POSTS_ENRICHED_PARQUET)
        LOG.info("Resuming enrichment: loaded existing enriched parquet (%d rows)", len(df))
    else:
        df = pd.read_parquet(SOCIAL_POSTS_PARQUET)
        for col in AI_COLUMNS:
            df[col] = None
        LOG.info("Starting fresh enrichment: %d rows to process", len(df))

    pending_mask = df["ai_sentiment_label"].isna()
    if sample:
        pending_mask = pending_mask & (df.index < pending_mask.cumsum().searchsorted(sample + 1))

    pending_idx = df.index[pending_mask].tolist()
    total = len(pending_idx)
    LOG.info("Rows pending enrichment: %d", total)
    if total == 0:
        LOG.info("Nothing to do — all rows already enriched.")
        return SOCIAL_POSTS_ENRICHED_PARQUET

    errors = 0
    for i, idx in enumerate(pending_idx):
        try:
            result = _enrich_row(df.loc[idx])
            for col, val in result.items():
                df.at[idx, col] = val
        except Exception as exc:
            LOG.error("Row %d enrichment failed: %s", idx, exc, exc_info=True)
            errors += 1

        if (i + 1) % BATCH_SIZE == 0 or (i + 1) == total:
            df.to_parquet(SOCIAL_POSTS_ENRICHED_PARQUET, index=False)
            LOG.info(
                "Progress: %d/%d (%.1f%%) | errors=%d | checkpoint saved",
                i + 1, total, (i + 1) / total * 100, errors,
            )

        time.sleep(0.05)

    LOG.info("Enrichment complete. %d rows processed, %d errors.", total, errors)
    return SOCIAL_POSTS_ENRICHED_PARQUET


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich social_posts with AI predictions")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Process only this many rows (for validation). Omit for full dataset.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt for full-dataset run.",
    )
    args = parser.parse_args()

    if args.sample is None and not args.yes:
        df_total = len(pd.read_parquet(SOCIAL_POSTS_PARQUET))
        print(f"\nAbout to enrich ALL {df_total:,} rows.")
        print("This will call the Sentiment, Topic, and Keyword APIs once per row.")
        print("Estimated time (assuming APIs are up): ~30 minutes on local machine.")
        confirm = input("Type 'yes' to proceed, anything else to abort: ").strip().lower()
        if confirm != "yes":
            print("Aborted.")
            return

    enrich(sample=args.sample)


if __name__ == "__main__":
    main()
