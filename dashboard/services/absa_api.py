"""FastAPI wrapper for Chan Jinhong's DistilBERT Aspect-Based Sentiment Analysis model.

Exposes:

  GET  /health      - liveness + model/device info
  GET  /aspects     - list of aspects observed in training data (for UI auto-complete)
  POST /absa_predict - {"review": "...", "aspect": "..."} -> {sentiment, probs}
  POST /absa_batch   - {"records":[{review,aspect}]}      -> list of predictions

Launch:

  uvicorn dashboard.services.absa_api:app --host 127.0.0.1 --port 8004

Design notes:

- We keep Chan Jinhong's teammate code untouched; the DistilBertForABSA class is
  re-declared here for self-containment (same architecture). The fine-tuned
  state_dict (`best_absa_model.bin`) is loaded at startup.
- Tokenizer `distilbert-base-uncased` is fetched from Hugging Face Hub on first run
  and cached locally afterwards.
- The training dataset (amazon_cleaned.csv) is used to derive the list of known aspects.
- Runs on CUDA if available, falls back to CPU.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import DistilBertModel, DistilBertTokenizer

from dashboard.logger import get_logger
from dashboard.paths import ABSA_MODEL_BIN, TEAMMATE_CHAN_DIR

LOG = get_logger(__name__)

CLASS_NAMES: list[str] = ["Negative", "Neutral", "Positive"]
MAX_LEN: int = 256
TOKENIZER_NAME: str = "distilbert-base-uncased"
TRAIN_CSV: Path = TEAMMATE_CHAN_DIR / "amazon_cleaned.csv"


class DistilBertForABSA(nn.Module):
    """Mirror of Chan Jinhong's architecture. Must match training definition."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained(TOKENIZER_NAME)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.distilbert.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = output[0][:, 0]
        return self.classifier(self.dropout(pooled))


class ABSARequest(BaseModel):
    review: str = Field(..., min_length=1, description="Free-text review body.")
    aspect: str = Field(..., min_length=1, description="Aspect / feature to score.")


class ABSAResponse(BaseModel):
    review: str
    aspect: str
    sentiment: str
    prob_negative: float
    prob_neutral: float
    prob_positive: float
    model_version: str


class ABSABatchRequest(BaseModel):
    records: list[ABSARequest] = Field(..., min_length=1, max_length=64)


class AspectsResponse(BaseModel):
    total: int
    aspects: list[str]


_state: dict[str, Any] = {"model": None, "tokenizer": None, "device": None, "loaded_at": None}
_state_lock: Lock = Lock()


def _resolve_device() -> torch.device:
    override = os.environ.get("TORCH_DEVICE", "").strip().lower()
    if override == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available() and override != "cpu":
        return torch.device("cuda")
    return torch.device("cpu")


def _load_model() -> None:
    if _state.get("model") is not None:
        return
    with _state_lock:
        if _state.get("model") is not None:
            return
        if not ABSA_MODEL_BIN.exists():
            raise FileNotFoundError(
                f"ABSA weights not found at {ABSA_MODEL_BIN}. "
                "Ensure Chan Jinhong's best_absa_model.bin is in place."
            )
        device = _resolve_device()
        LOG.info("Loading DistilBERT tokenizer=%s", TOKENIZER_NAME)
        tokenizer = DistilBertTokenizer.from_pretrained(TOKENIZER_NAME)

        LOG.info("Instantiating DistilBertForABSA on %s", device)
        model = DistilBertForABSA(num_classes=len(CLASS_NAMES))
        LOG.info("Loading fine-tuned weights from %s", ABSA_MODEL_BIN)
        state_dict = torch.load(ABSA_MODEL_BIN, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        _state.update(
            {
                "model": model,
                "tokenizer": tokenizer,
                "device": device,
                "loaded_at": time.time(),
            }
        )
        LOG.info("ABSA model ready (device=%s).", device)


@lru_cache(maxsize=1)
def _known_aspects() -> list[str]:
    if not TRAIN_CSV.exists():
        LOG.warning("Aspect catalogue not found at %s; returning empty list.", TRAIN_CSV)
        return []
    try:
        frame = pd.read_csv(TRAIN_CSV, usecols=["aspect"])
    except Exception as exc:
        LOG.error("Failed to read aspect catalogue %s: %s", TRAIN_CSV, exc, exc_info=True)
        return []
    aspects = (
        frame["aspect"].astype(str).str.strip().replace("", pd.NA).dropna().unique().tolist()
    )
    aspects.sort()
    LOG.info("Loaded %d unique aspects from %s", len(aspects), TRAIN_CSV)
    return aspects


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load_model()
    except Exception as exc:
        LOG.error("ABSA model load failed during startup: %s", exc, exc_info=True)
    _known_aspects()
    yield


app = FastAPI(
    title="ABSA (DistilBERT) API",
    version="1.0.0",
    description="Aspect-Based Sentiment Analysis for product reviews.",
    lifespan=lifespan,
)


def _predict(reviews: list[str], aspects: list[str]) -> list[dict[str, Any]]:
    if _state["model"] is None:
        _load_model()
    model = _state["model"]
    tokenizer = _state["tokenizer"]
    device = _state["device"]

    encoding = tokenizer(
        reviews,
        aspects,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    results: list[dict[str, Any]] = []
    for review, aspect, row in zip(reviews, aspects, probs):
        idx = int(row.argmax())
        results.append(
            {
                "review": review,
                "aspect": aspect,
                "sentiment": CLASS_NAMES[idx],
                "prob_negative": float(row[0]),
                "prob_neutral": float(row[1]),
                "prob_positive": float(row[2]),
                "model_version": "distilbert-absa-1.0",
            }
        )
    return results


@app.get("/health", summary="Liveness probe", tags=["System"])
def health() -> dict[str, Any]:
    return {
        "status": "ok" if _state["model"] is not None else "initialising",
        "device": str(_state["device"]) if _state["device"] else None,
        "model_file": str(ABSA_MODEL_BIN),
        "model_file_exists": ABSA_MODEL_BIN.exists(),
        "loaded_at": _state["loaded_at"],
        "known_aspects": len(_known_aspects()),
    }


@app.get("/aspects", response_model=AspectsResponse, summary="List known aspects", tags=["Metadata"])
def aspects(limit: int = 500) -> AspectsResponse:
    items = _known_aspects()
    return AspectsResponse(total=len(items), aspects=items[:limit])


@app.post("/absa_predict", response_model=ABSAResponse, summary="Predict aspect sentiment", tags=["Prediction"])
def absa_predict(payload: ABSARequest) -> ABSAResponse:
    try:
        result = _predict([payload.review], [payload.aspect])[0]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        LOG.error(
            "ABSA inference failed (review_len=%d, aspect=%r): %s",
            len(payload.review),
            payload.aspect,
            exc,
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc
    return ABSAResponse(**result)


@app.post("/absa_batch", response_model=list[ABSAResponse], summary="Batch predict", tags=["Prediction"])
def absa_batch(payload: ABSABatchRequest) -> list[ABSAResponse]:
    try:
        reviews = [item.review for item in payload.records]
        aspects_ = [item.aspect for item in payload.records]
        results = _predict(reviews, aspects_)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        LOG.error(
            "ABSA batch inference failed (n=%d): %s",
            len(payload.records),
            exc,
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc
    return [ABSAResponse(**r) for r in results]
