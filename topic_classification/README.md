# Topic Classification Project

This repository provides an end-to-end topic classification workflow for marketing campaign analysis:

- text cleaning and weak supervision labeling
- multi-model training and benchmarking (Logistic Regression / Linear SVC / Multinomial NB / Hybrid Dictionary+LogReg)
- automatic best-model selection and persistence
- FastAPI inference service
- visualization and per-class sample preview

## 1) Category Scheme (6 classes)

1. `Needs & Suggestions`
2. `Approval & Liking`
3. `Dissatisfaction & Complaints`
4. `Consultation`
5. `Billing`
6. `Irrelevant`

## 2) Install Dependencies

```powershell
pip install -r requirements.txt
```

## 3) Start API

```powershell
uvicorn api.main:app --reload
```

Docs: `http://127.0.0.1:8000/docs`

Public API (minimal surface):

- `GET /health` — process up and model file present
- `POST /classify_topic` — classify one message (JSON body: `{"text":"..."}`)

Classification is **POST + JSON** only. Use **`/docs`** for integration testing.

### Request body

```json
{
  "text": "I really like the dress I received. It makes me look great!"
}
```

### Response body

```json
{
  "text": "I really like the dress I received. It makes me look great!",
  "predicted_topic": "Approval & Liking",
  "confidence_score": 0.95,
  "version": "3.0.0"
}
```

## Python
```python
import requests

payload = {
    "text": "This dress is very comfortable and soft. Great quality for the price.",
    "top_n": 5
}

response = requests.post("http://127.0.0.1:8000/classify_topic", json=payload)
print(response.json())
```