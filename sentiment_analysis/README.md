# Social Media Sentiment API

Three-class sentiment service (Positive / Negative / Neutral) for social-media posts, served via FastAPI. The production model is a fine-tuned `cardiffnlp/twitter-roberta-base-sentiment-latest`.

> Team members only need to **start the API and call it**. See `reports/social_media_sentiment_report.md` for the modeling details.

---

## 1. One-time setup

```powershell
conda create --name sentiment-transformer python=3.10 -y
conda activate sentiment-transformer
cd C:\Users\Windows11\Desktop\7102GroupProject
pip install -r requirements.txt
pip install -r requirements-transformer.txt
```

Make sure `artifacts/transformer_sentiment_model/` exists and contains `model.safetensors`, `tokenizer.json`, `inference_config.json`, and `score_model.joblib`. If it does not, ask the repo owner for the trained artifact or run `python scripts/train_transformer_sentiment.py`.

---

## 2. Start the API

```powershell
conda activate sentiment-transformer
cd C:\Users\Windows11\Desktop\7102GroupProject
$env:PYTHONPATH = "src"
$env:MODEL_ARTIFACT_PATH = "$PWD\artifacts\transformer_sentiment_model"
uvicorn api.main:app --reload
```

When you see `Application startup complete`, the service is up at **http://127.0.0.1:8000**.

- Interactive docs: http://127.0.0.1:8000/docs
- Health check:     http://127.0.0.1:8000/health

---

## 3. Endpoints

| Method | Path              | Body                                           |
| ------ | ----------------- | ---------------------------------------------- |
| GET    | `/health`         | —                                              |
| POST   | `/predict`        | one `PredictionRequest`                        |
| POST   | `/batch_predict`  | `{ "records": [PredictionRequest, ...] }`     |

### Request schema

```json
{
  "text_content": "string (required, non-empty)",
  "hashtags": "string",
  "mentions": "string",
  "keywords": "string",
  "likes_count": 0,
  "shares_count": 0,
  "comments_count": 0,
  "impressions": 0,
  "engagement_rate": 0.0,
  "user_engagement_growth": 0.0
}
```

### Response schema

```json
{
  "predicted_label": "Positive | Negative | Neutral",
  "positive_score": 0.0,
  "negative_score": 0.0,
  "neutral_score": 0.0,
  "referral_score": 0.0,
  "community_score": 0.0,
  "discussion_score": 0.0,
  "model_name": "string",
  "model_version": "string"
}
```

All `*_score` values are floats in `[0, 1]`. Empty `text_content` returns HTTP 422; negative engagement counters also return 422.

---

## 4. Call the API

### PowerShell

```powershell
$body = @{
    text_content           = "Absolutely love this product! Best purchase ever."
    hashtags               = "#MustHave"
    mentions               = "@BrandSupport"
    keywords               = "quality, reliable"
    likes_count            = 120
    shares_count           = 35
    comments_count         = 12
    impressions            = 2400
    engagement_rate        = 0.12
    user_engagement_growth = 0.08
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

### Python

```python
import requests

payload = {
    "text_content": "Absolutely love this product! Best purchase ever.",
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

response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=30)
response.raise_for_status()
print(response.json())
```

### curl

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text_content": "Absolutely love this product!", "likes_count": 120}'
```

### Swagger UI

Open http://127.0.0.1:8000/docs, expand `/predict`, click **Try it out**, paste the JSON, click **Execute**.

---

## 5. Verify everything works

Run the two built-in tests from a second PowerShell window while the API is running:

```powershell
conda activate sentiment-transformer
cd C:\Users\Windows11\Desktop\7102GroupProject
$env:PYTHONPATH = "src"

python scripts/smoke_test_api.py                                   # basic assertions
powershell -ExecutionPolicy Bypass -File scripts\bulk_test_api.ps1 # 25-case accuracy sweep
```

The bulk script prints a table with expected vs predicted labels plus overall accuracy.

---

## 6. Common issues

| Symptom | Fix |
| --- | --- |
| `PYTHONPATH=src : 无法将...识别为 cmdlet` | Use `$env:PYTHONPATH = "src"` (PowerShell syntax, not bash) |
| `ModuleNotFoundError: sentiment_service` | Forgot to set `$env:PYTHONPATH = "src"` before `uvicorn` |
| API returns 503 / first request slow | First call downloads weights from Hugging Face Hub once; retry |
| Port 8000 already in use | Start with `uvicorn api.main:app --port 8080` and adjust the URL |
