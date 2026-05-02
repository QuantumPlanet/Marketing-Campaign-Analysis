"""Tool schemas and handlers for the DeepSeek chatbot.

Five tools are registered:

  1. analyze_text          — run all 4 APIs on arbitrary text
  2. get_brand_trend        — query the social_posts parquet for a brand's trend metrics
  3. get_top_combinations   — top N risk or opportunity combos from trend_combinations.csv
  4. compare_products_aspect — compare multiple products on a specific aspect via ABSA
  5. suggest_strategy       — generate / summarise the strategy plan

TOOL_SCHEMAS is the list[dict] in OpenAI function-calling format.
TOOL_HANDLERS is a dict {name: callable} used by deepseek_client._dispatch_tool().
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from dashboard.dashboard.components.api_clients import (
    absa_batch,
    classify_topic,
    extract_keywords,
    predict_sentiment,
)
from dashboard.dashboard.components.data_loader import (
    load_posts,
    load_trend_combinations,
)
from dashboard.logger import get_logger
from dashboard.strategy.rules_engine import generate_strategy_plan

LOG = get_logger(__name__)


def _analyze_text(text: str, aspect: str = "quality") -> dict[str, Any]:
    """Run keyword, topic, sentiment, and ABSA on the given text.

    Returns a combined dict of all model outputs.
    """

    import concurrent.futures

    results: dict[str, Any] = {}

    def _kw():
        return extract_keywords(text, top_n=10)

    def _topic():
        return classify_topic(text)

    def _sent():
        return predict_sentiment(text)

    def _absa():
        return absa_batch([{"review": text, "aspect": aspect}])

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            "keywords": executor.submit(_kw),
            "topic": executor.submit(_topic),
            "sentiment": executor.submit(_sent),
            "absa": executor.submit(_absa),
        }
        for key, fut in futures.items():
            try:
                results[key] = fut.result()
            except Exception as exc:
                LOG.warning("Tool analyze_text sub-call %s failed: %s", key, exc)
                results[key] = {"error": str(exc)}

    return results


def _get_brand_trend(brand: str, metric: str = "post_volume", period: str = "monthly") -> dict[str, Any]:
    """Query the dataset for a specific brand's trend over time.

    Args:
        brand:  Exact brand name (e.g. "Apple", "Nike"). Case-insensitive match attempted.
        metric: One of 'post_volume', 'avg_sentiment', 'avg_engagement'.
        period: One of 'weekly' or 'monthly'.
    """

    df = load_posts()
    brand_col = df["brand_name"]
    mask = brand_col.str.lower() == brand.lower()
    if not mask.any():
        close = brand_col.str.lower().str.contains(brand.lower(), na=False)
        if close.any():
            actual = brand_col[close].iloc[0]
            mask = brand_col.str.lower() == actual.lower()
            LOG.info("Brand fuzzy-matched '%s' -> '%s'", brand, actual)
        else:
            return {"error": f"Brand '{brand}' not found in dataset.", "available_brands": df["brand_name"].unique().tolist()}

    df_brand = df[mask]
    time_col = "year_month" if period == "monthly" else "week_start"

    if metric == "post_volume":
        series = df_brand.groupby(time_col).size().reset_index(name="value")
    elif metric == "avg_sentiment":
        series = df_brand.groupby(time_col)["sentiment_score"].mean().reset_index(name="value")
    elif metric == "avg_engagement":
        series = df_brand.groupby(time_col)["engagement_rate"].mean().reset_index(name="value")
    else:
        return {"error": f"Unknown metric '{metric}'. Choose from: post_volume, avg_sentiment, avg_engagement."}

    series[time_col] = series[time_col].astype(str)
    return {
        "brand": brand,
        "metric": metric,
        "period": period,
        "total_posts": int(len(df_brand)),
        "trend": series.rename(columns={time_col: "period"}).to_dict(orient="records"),
    }


def _get_top_combinations(
    category: str = "HIGH_OPPORTUNITY",
    brand: str = "",
    platform: str = "",
    top_n: int = 10,
) -> dict[str, Any]:
    """Retrieve top N risk or opportunity combinations from the trend report.

    Args:
        category: 'HIGH_OPPORTUNITY' or 'HIGH_RISK'.
        brand:    Optional filter by brand name.
        platform: Optional filter by platform name.
        top_n:    Number of results to return (max 50).
    """

    df = load_trend_combinations()
    valid_cats = {"HIGH_OPPORTUNITY", "HIGH_RISK"}
    cat = category.upper()
    if cat not in valid_cats:
        return {"error": f"category must be one of {valid_cats}"}

    filtered = df[df["category"] == cat]
    if brand:
        b_mask = filtered["brand"].str.lower().str.contains(brand.lower(), na=False)
        filtered = filtered[b_mask]
    if platform:
        p_mask = filtered["platform"].str.lower().str.contains(platform.lower(), na=False)
        filtered = filtered[p_mask]

    result = (
        filtered
        .sort_values("combined_volume", ascending=False)
        .head(min(top_n, 50))
        [["brand", "product", "platform", "campaign", "brand_sentiment",
          "product_sentiment", "campaign_sentiment", "combined_volume"]]
        .to_dict(orient="records")
    )
    return {
        "category": cat,
        "filters": {"brand": brand, "platform": platform},
        "count": len(result),
        "combinations": result,
    }


def _compare_products_aspect(
    products: list[str],
    aspect: str,
    n_samples: int = 10,
) -> dict[str, Any]:
    """Compare multiple products on a given aspect using ABSA.

    Args:
        products:  List of product names (e.g. ["iPhone 15", "Galaxy S24"]).
        aspect:    Aspect to analyse (e.g. "battery", "camera", "price").
        n_samples: Number of reviews to sample per product.
    """

    df = load_posts()
    results: list[dict] = []

    for product in products[:5]:
        mask = df["product_name"].str.lower().str.contains(product.lower(), na=False)
        df_p = df[mask]
        if df_p.empty:
            results.append({"product": product, "error": "No posts found."})
            continue
        sample = df_p["text_content"].dropna().sample(min(n_samples, len(df_p))).tolist()
        records = [{"review": r, "aspect": aspect} for r in sample]
        absa_results = absa_batch(records)
        res_df = pd.DataFrame(absa_results)
        results.append({
            "product": product,
            "aspect": aspect,
            "n_reviews": len(res_df),
            "sentiment_dist": res_df["sentiment"].value_counts().to_dict() if "sentiment" in res_df else {},
            "avg_positive": float(res_df["prob_positive"].mean()) if "prob_positive" in res_df else 0.0,
            "avg_neutral": float(res_df["prob_neutral"].mean()) if "prob_neutral" in res_df else 0.0,
            "avg_negative": float(res_df["prob_negative"].mean()) if "prob_negative" in res_df else 0.0,
        })

    return {"aspect": aspect, "results": results}


def _suggest_strategy(top_n: int = 5) -> dict[str, Any]:
    """Generate a concise strategy plan summary.

    Args:
        top_n: Number of top combinations to include per section.
    """

    try:
        report = generate_strategy_plan(top_n=top_n)
        lines = report.split("\n")
        preview_lines = lines[:60]
        return {
            "status": "ok",
            "summary_preview": "\n".join(preview_lines),
            "full_report_available": True,
            "note": "Visit the Strategy Plan page in the dashboard for the full downloadable report.",
        }
    except Exception as exc:
        LOG.error("_suggest_strategy failed: %s", exc, exc_info=True)
        return {"error": str(exc)}


TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "analyze_text",
            "description": "Analyse any free-form text using all 4 AI models: keyword extraction, topic classification, 6-dimension sentiment analysis, and aspect-based sentiment analysis (ABSA).",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to analyse."},
                    "aspect": {"type": "string", "description": "The product aspect for ABSA (e.g. 'battery', 'camera', 'price'). Defaults to 'quality'."},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_brand_trend",
            "description": "Retrieve time-series trend data for a specific brand from the 12,000-post social media dataset. Returns post volume, sentiment, or engagement rate broken down by week or month.",
            "parameters": {
                "type": "object",
                "properties": {
                    "brand": {"type": "string", "description": "Brand name, e.g. 'Apple', 'Nike', 'Toyota'."},
                    "metric": {
                        "type": "string",
                        "enum": ["post_volume", "avg_sentiment", "avg_engagement"],
                        "description": "Metric to retrieve. Defaults to 'post_volume'.",
                    },
                    "period": {
                        "type": "string",
                        "enum": ["weekly", "monthly"],
                        "description": "Aggregation period. Defaults to 'monthly'.",
                    },
                },
                "required": ["brand"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_combinations",
            "description": "Retrieve the top-N high-risk or high-opportunity brand×product×platform×campaign combinations from Wang Yining's trend prediction model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["HIGH_OPPORTUNITY", "HIGH_RISK"],
                        "description": "Whether to retrieve opportunities or risks.",
                    },
                    "brand": {"type": "string", "description": "Optional: filter by brand name."},
                    "platform": {"type": "string", "description": "Optional: filter by platform (Instagram, Twitter, Reddit, YouTube, Facebook)."},
                    "top_n": {"type": "integer", "description": "Number of results to return. Default 10, max 50."},
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_products_aspect",
            "description": "Compare multiple products on a specific aspect (e.g. 'battery', 'camera', 'price') using Chan Jinhong's DistilBERT ABSA model. Returns aspect-level sentiment breakdown for each product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "products": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of product names to compare (max 5).",
                    },
                    "aspect": {"type": "string", "description": "The aspect to analyse across all products."},
                    "n_samples": {"type": "integer", "description": "Number of sample reviews per product. Default 10."},
                },
                "required": ["products", "aspect"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_strategy",
            "description": "Generate a marketing strategy plan based on the full dataset, including top opportunities, top risks, platform budget recommendations, and campaign timing guidance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {"type": "integer", "description": "Number of top combinations per section. Default 5."},
                },
                "required": [],
            },
        },
    },
]

TOOL_HANDLERS: dict[str, Any] = {
    "analyze_text": _analyze_text,
    "get_brand_trend": _get_brand_trend,
    "get_top_combinations": _get_top_combinations,
    "compare_products_aspect": _compare_products_aspect,
    "suggest_strategy": _suggest_strategy,
}
