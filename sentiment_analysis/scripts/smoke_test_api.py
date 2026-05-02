from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from api.main import app


def main() -> None:
    client = TestClient(app)
    payload = {
        "text_content": "I absolutely love this product. Best purchase ever and I would recommend it to friends.",
        "hashtags": "#MustHave",
        "mentions": "@BrandSupport",
        "keywords": "quality, reliable",
        "likes_count": 120,
        "shares_count": 35,
        "comments_count": 12,
        "impressions": 2400,
        "engagement_rate": 0.12,
        "user_engagement_growth": 0.08,
    }

    health = client.get("/health")
    assert health.status_code == 200, health.text

    predict = client.post("/predict", json=payload)
    assert predict.status_code == 200, predict.text
    result = predict.json()
    assert result["predicted_label"] in {"Positive", "Negative", "Neutral"}
    assert abs(result["positive_score"] + result["negative_score"] + result["neutral_score"] - 1.0) < 1e-6

    batch = client.post(
        "/batch_predict",
        json={
            "records": [
                payload,
                {**payload, "text_content": "Not worth the money. I would not recommend it."},
            ]
        },
    )
    assert batch.status_code == 200, batch.text
    assert len(batch.json()) == 2

    blank = client.post("/predict", json={**payload, "text_content": "   "})
    assert blank.status_code == 422, blank.text

    negative = client.post("/predict", json={**payload, "likes_count": -1})
    assert negative.status_code == 422, negative.text

    print("API smoke test passed.")


if __name__ == "__main__":
    main()
