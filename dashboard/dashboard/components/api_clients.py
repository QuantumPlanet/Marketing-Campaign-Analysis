"""HTTP clients for the four teammate FastAPI services.

Each client:
- Has a 10s connect / 30s read timeout (configurable via env vars).
- Retries up to 2 times on transient errors (connect, 5xx) via tenacity.
- Falls back to a sensible "offline" response if the service is unreachable, so
  dashboard pages degrade gracefully rather than crashing.

Endpoints:
  8001 POST /extract          { text, top_n, methods }  → keywords per method
  8002 POST /classify_topic   { text }                  → { label, confidence, top3 }
  8003 POST /predict          { text_content, ... }     → sentiment scores (6 dims)
  8004 POST /absa_predict     { review, aspect }        → { sentiment, probs }
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from dashboard.logger import get_logger
from dashboard.paths import (
    ABSA_API_URL,
    KEYWORD_API_URL,
    SENTIMENT_API_URL,
    TOPIC_API_URL,
)

LOG = get_logger(__name__)

_CONNECT_TIMEOUT = float(os.environ.get("API_CONNECT_TIMEOUT", "10"))
_READ_TIMEOUT = float(os.environ.get("API_READ_TIMEOUT", "30"))
_TIMEOUT = httpx.Timeout(_CONNECT_TIMEOUT, read=_READ_TIMEOUT)


def _make_client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=_TIMEOUT)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500:
        return True
    return False


@retry(
    retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
    stop=stop_after_attempt(3),
    wait=wait_fixed(1),
    reraise=True,
)
def _post(client: httpx.Client, path: str, payload: dict, service_name: str) -> dict:
    LOG.debug("POST %s%s payload=%s", client.base_url, path, payload)
    resp = client.post(path, json=payload)
    resp.raise_for_status()
    return resp.json()


def extract_keywords(
    text: str,
    top_n: int = 10,
    methods: list[str] | None = None,
) -> dict[str, Any]:
    """Call Fan Zeyu's keyword extraction service.

    Falls back to {"tfidf": [], "textrank": [], "keybert": [], "error": "..."} on failure.
    """

    if methods is None:
        methods = ["tfidf", "textrank", "keybert"]
    try:
        with _make_client(KEYWORD_API_URL) as client:
            return _post(
                client,
                "/extract",
                {"text": text, "top_n": top_n, "methods": methods},
                "KeywordAPI",
            )
    except Exception as exc:
        LOG.warning("KeywordAPI unreachable (%s): %s", KEYWORD_API_URL, exc)
        return {m: [] for m in methods} | {"error": str(exc)}


def classify_topic(text: str) -> dict[str, Any]:
    """Call Liu Yujia's topic classification service.

    Falls back to {"label": "unknown", "confidence": 0.0, "top3": [], "error": "..."}.
    """

    try:
        with _make_client(TOPIC_API_URL) as client:
            return _post(client, "/classify_topic", {"text": text}, "TopicAPI")
    except Exception as exc:
        LOG.warning("TopicAPI unreachable (%s): %s", TOPIC_API_URL, exc)
        return {"label": "unknown", "confidence": 0.0, "top3": [], "error": str(exc)}


def predict_sentiment(
    text_content: str,
    hashtags: str = "",
    mentions: str = "",
    keywords: str = "",
    likes_count: float = 0.0,
    shares_count: float = 0.0,
    comments_count: float = 0.0,
    impressions: float = 0.0,
    engagement_rate: float = 0.0,
    user_engagement_growth: float = 0.0,
) -> dict[str, Any]:
    """Call Xu Zhiyao's sentiment analysis service.

    Falls back to zeroed-out response with error field.
    """

    payload = {
        "text_content": text_content,
        "hashtags": hashtags,
        "mentions": mentions,
        "keywords": keywords,
        "likes_count": likes_count,
        "shares_count": shares_count,
        "comments_count": comments_count,
        "impressions": impressions,
        "engagement_rate": engagement_rate,
        "user_engagement_growth": user_engagement_growth,
    }
    try:
        with _make_client(SENTIMENT_API_URL) as client:
            return _post(client, "/predict", payload, "SentimentAPI")
    except Exception as exc:
        LOG.warning("SentimentAPI unreachable (%s): %s", SENTIMENT_API_URL, exc)
        return {
            "sentiment_label": "unknown",
            "positive_score": 0.0,
            "negative_score": 0.0,
            "neutral_score": 0.0,
            "referral_score": 0.0,
            "community_score": 0.0,
            "discussion_score": 0.0,
            "error": str(exc),
        }


def absa_predict(review: str, aspect: str) -> dict[str, Any]:
    """Call our ABSA wrapper (Chan Jinhong's DistilBERT).

    Falls back to {"sentiment": "unknown", "error": "..."} on failure.
    """

    try:
        with _make_client(ABSA_API_URL) as client:
            return _post(client, "/absa_predict", {"review": review, "aspect": aspect}, "ABSAAPI")
    except Exception as exc:
        LOG.warning("ABSA API unreachable (%s): %s", ABSA_API_URL, exc)
        return {
            "sentiment": "unknown",
            "prob_negative": 0.0,
            "prob_neutral": 0.0,
            "prob_positive": 0.0,
            "error": str(exc),
        }


def absa_batch(records: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Batch-call ABSA endpoint. `records` is list of {"review": ..., "aspect": ...}."""

    try:
        with _make_client(ABSA_API_URL) as client:
            return _post(client, "/absa_batch", {"records": records}, "ABSAAPI")
    except Exception as exc:
        LOG.warning("ABSA batch API unreachable: %s", exc)
        return [
            {
                "review": r.get("review", ""),
                "aspect": r.get("aspect", ""),
                "sentiment": "unknown",
                "prob_negative": 0.0,
                "prob_neutral": 0.0,
                "prob_positive": 0.0,
                "error": str(exc),
            }
            for r in records
        ]


def get_absa_aspects() -> list[str]:
    """Fetch the list of known aspects from the ABSA service (for UI auto-complete)."""

    try:
        with _make_client(ABSA_API_URL) as client:
            resp = client.get("/aspects")
            resp.raise_for_status()
            return resp.json().get("aspects", [])
    except Exception as exc:
        LOG.warning("Could not fetch ABSA aspects: %s", exc)
        return []


def health_check_all() -> dict[str, dict]:
    """Probe /health on all four services. Returns dict keyed by service name."""

    services = {
        "keyword": KEYWORD_API_URL,
        "topic": TOPIC_API_URL,
        "sentiment": SENTIMENT_API_URL,
        "absa": ABSA_API_URL,
    }
    results: dict[str, dict] = {}
    for name, url in services.items():
        try:
            with httpx.Client(base_url=url, timeout=5) as client:
                resp = client.get("/health")
                results[name] = {"status": "ok", "code": resp.status_code, "body": resp.json()}
        except Exception as exc:
            results[name] = {"status": "unreachable", "error": str(exc)}
    return results
