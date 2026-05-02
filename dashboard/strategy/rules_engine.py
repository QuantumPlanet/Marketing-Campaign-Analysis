"""Rule-based Marketing Strategy Plan generator.

Reads:
  - trend_combinations.csv       (Wang Yining's precomputed risk/opportunity)
  - social_posts_enriched.parquet or social_posts.parquet (fallback)

Produces a structured Markdown report containing:
  1. Executive Summary
  2. Top 5 High-Opportunity Combinations
  3. Top 5 High-Risk Combinations
  4. Platform Budget Allocation Recommendation
  5. Campaign Phase Timing Recommendation
  6. Brand-Level Sentiment Snapshot
  7. Actionable Recommendations

The report is returned as a string and also optionally saved to disk.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from dashboard.logger import get_logger
from dashboard.paths import (
    SOCIAL_POSTS_ENRICHED_PARQUET,
    SOCIAL_POSTS_PARQUET,
    TREND_COMBINATIONS_CSV,
    TREND_SUMMARY_JSON,
)

LOG = get_logger(__name__)


def _load_combinations(path: Optional[Path] = None) -> pd.DataFrame:
    p = path or TREND_COMBINATIONS_CSV
    if not p.exists():
        raise FileNotFoundError(f"trend_combinations.csv not found at {p}")
    return pd.read_csv(p)


def _load_posts(path: Optional[Path] = None) -> pd.DataFrame:
    candidates = [path, SOCIAL_POSTS_ENRICHED_PARQUET, SOCIAL_POSTS_PARQUET]
    for p in candidates:
        if p is not None and Path(p).exists():
            LOG.info("Loading posts from %s", p)
            return pd.read_parquet(p)
    raise FileNotFoundError("Neither enriched nor base social_posts.parquet found.")


def _top_n_by_volume(df: pd.DataFrame, category: str, n: int) -> pd.DataFrame:
    return (
        df[df["category"] == category]
        .sort_values("combined_volume", ascending=False)
        .head(n)[["brand", "product", "platform", "campaign",
                   "brand_sentiment", "product_sentiment", "campaign_sentiment", "combined_volume"]]
        .reset_index(drop=True)
    )


def _platform_share(df_posts: pd.DataFrame) -> pd.DataFrame:
    vol = df_posts.groupby("platform").size().reset_index(name="post_volume")
    sentiment_mean = df_posts.groupby("platform")["sentiment_score"].mean().reset_index(name="avg_sentiment")
    merged = vol.merge(sentiment_mean, on="platform")
    total = merged["post_volume"].sum() or 1
    merged["share_pct"] = (merged["post_volume"] / total * 100).round(1)
    merged["recommended_budget_pct"] = (
        merged["share_pct"] * (1 + merged["avg_sentiment"].clip(-1, 1))
    )
    total_recommended = merged["recommended_budget_pct"].sum() or 1
    merged["recommended_budget_pct"] = (merged["recommended_budget_pct"] / total_recommended * 100).round(1)
    return merged.sort_values("recommended_budget_pct", ascending=False)


def _campaign_phase_timing(df_posts: pd.DataFrame) -> pd.DataFrame:
    phase_agg = (
        df_posts.groupby("campaign_phase")
        .agg(
            avg_engagement=("engagement_rate", "mean"),
            avg_sentiment=("sentiment_score", "mean"),
            post_count=("text_content", "count"),
        )
        .round(4)
        .reset_index()
        .sort_values("avg_engagement", ascending=False)
    )
    return phase_agg


def _brand_snapshot(df_posts: pd.DataFrame) -> pd.DataFrame:
    brand_agg = (
        df_posts.groupby("brand_name")
        .agg(
            posts=("text_content", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_engagement=("engagement_rate", "mean"),
        )
        .round(4)
        .reset_index()
        .sort_values("avg_sentiment", ascending=False)
    )
    return brand_agg


def _df_to_md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, separator] + rows)


def generate_strategy_plan(
    combo_path: Optional[Path] = None,
    posts_path: Optional[Path] = None,
    top_n: int = 5,
) -> str:
    """Generate and return the full Markdown strategy report."""

    LOG.info("Generating strategy plan (top_n=%d)", top_n)

    df_combo = _load_combinations(combo_path)
    df_posts = _load_posts(posts_path)

    top_opp = _top_n_by_volume(df_combo, "HIGH_OPPORTUNITY", top_n)
    top_risk = _top_n_by_volume(df_combo, "HIGH_RISK", top_n)
    platform_df = _platform_share(df_posts)
    phase_df = _campaign_phase_timing(df_posts)
    brand_df = _brand_snapshot(df_posts)

    total_posts = len(df_posts)
    avg_sentiment = df_posts["sentiment_score"].mean()
    pos_rate = (df_posts["sentiment_label"].str.lower() == "positive").sum() / total_posts * 100

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    report_lines = [
        f"# Marketing Campaign Strategy Plan",
        f"*Generated: {generated_at} | Based on {total_posts:,} social media posts*",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total posts analysed:** {total_posts:,}",
        f"- **Average sentiment score:** {avg_sentiment:.3f} ({'Positive' if avg_sentiment > 0 else 'Negative' if avg_sentiment < 0 else 'Neutral'})",
        f"- **Positive post rate:** {pos_rate:.1f}%",
        f"- **High-opportunity combinations identified:** {len(df_combo[df_combo['category'] == 'HIGH_OPPORTUNITY']):,}",
        f"- **High-risk combinations identified:** {len(df_combo[df_combo['category'] == 'HIGH_RISK']):,}",
        "",
        "---",
        "",
        f"## 2. Top {top_n} High-Opportunity Combinations",
        "",
        "*These brand × product × platform × campaign combinations show the highest combined volume with positive sentiment signals. Prioritise investment here.*",
        "",
        _df_to_md_table(top_opp),
        "",
        "---",
        "",
        f"## 3. Top {top_n} High-Risk Combinations",
        "",
        "*These combinations have high volume but negative or mixed sentiment signals. Monitor closely and consider reputation management actions.*",
        "",
        _df_to_md_table(top_risk),
        "",
        "---",
        "",
        "## 4. Platform Budget Allocation Recommendation",
        "",
        "*Budget recommendation is weighted by post volume × sentiment uplift factor.*",
        "",
        _df_to_md_table(platform_df[["platform", "post_volume", "share_pct", "avg_sentiment", "recommended_budget_pct"]]),
        "",
        "---",
        "",
        "## 5. Campaign Phase Timing",
        "",
        "*Phases ranked by average engagement rate.*",
        "",
        _df_to_md_table(phase_df),
        "",
        "> **Recommendation:** Allocate the largest content budget to the phase with the highest `avg_engagement`. "
        "Schedule promotions 2–3 weeks before the peak phase to build momentum.",
        "",
        "---",
        "",
        "## 6. Brand Sentiment Snapshot",
        "",
        _df_to_md_table(brand_df),
        "",
        "---",
        "",
        "## 7. Actionable Recommendations",
        "",
        "1. **Double down on high-opportunity platforms**: Focus creative budgets on platforms with "
        f"the highest `recommended_budget_pct` ({platform_df.iloc[0]['platform']} leads at "
        f"{platform_df.iloc[0]['recommended_budget_pct']}%).",
        f"2. **Protect brand reputation for high-risk entries**: The top risk combination is "
        f"**{top_risk.iloc[0]['brand']} / {top_risk.iloc[0]['product']}** on "
        f"**{top_risk.iloc[0]['platform']}** during **{top_risk.iloc[0]['campaign']}**. "
        "Activate crisis response playbook and increase community management staffing.",
        f"3. **Amplify top opportunity**: {top_opp.iloc[0]['brand']} running "
        f"**{top_opp.iloc[0]['campaign']}** on {top_opp.iloc[0]['platform']} shows the highest "
        "volume with positive sentiment — consider scaling ad spend by 20–30%.",
        "4. **Optimise campaign phase mix**: Invest more in the highest-engagement phase; "
        "consolidate low-engagement phases into supporting awareness activities only.",
        "5. **Continuous monitoring**: Re-run this report weekly to track sentiment drift. "
        "Set alerts if any brand's `avg_sentiment` drops below –0.05.",
        "",
        "---",
        "*This report was generated automatically by the Objective 6 rules engine.*",
    ]

    return "\n".join(report_lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate strategy plan markdown")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    report = generate_strategy_plan(top_n=args.top_n)

    if args.output:
        args.output.write_text(report, encoding="utf-8")
        LOG.info("Report written to %s", args.output)
    else:
        print(report)


if __name__ == "__main__":
    main()
