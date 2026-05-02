from __future__ import annotations

import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sentiment_service.predictor import load_model_package, model_artifact_path, predict_records


class PredictionRequest(BaseModel):
    text_content: str = Field(..., min_length=1)
    hashtags: str = ""
    mentions: str = ""
    keywords: str = ""
    likes_count: float = Field(0.0, ge=0.0)
    shares_count: float = Field(0.0, ge=0.0)
    comments_count: float = Field(0.0, ge=0.0)
    impressions: float = Field(0.0, ge=0.0)
    engagement_rate: float = Field(0.0, ge=0.0)
    user_engagement_growth: float = 0.0


class PredictionResponse(BaseModel):
    predicted_label: str
    positive_score: float
    negative_score: float
    neutral_score: float
    referral_score: float
    community_score: float
    discussion_score: float
    model_name: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    records: List[PredictionRequest] = Field(..., min_length=1)


app = FastAPI(
    title="Social Media Sentiment Service",
    version="1.0.0",
    description="Lightweight sentiment classification and derived business scoring service.",
)


def _artifact_path() -> str:
    return os.getenv("MODEL_ARTIFACT_PATH", str(model_artifact_path()))


@app.get("/health")
def health() -> dict[str, str]:
    package = load_model_package(_artifact_path())
    return {
        "status": "ok",
        "model_name": package["model_name"],
        "model_version": package["model_version"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    if not payload.text_content.strip():
        raise HTTPException(status_code=422, detail="text_content must not be blank.")
    payload_data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    result = predict_records([payload_data], _artifact_path())[0]
    return PredictionResponse(**result)


@app.post("/batch_predict", response_model=List[PredictionResponse])
def batch_predict(payload: BatchPredictionRequest) -> List[PredictionResponse]:
    records = [item.model_dump() if hasattr(item, "model_dump") else item.dict() for item in payload.records]
    if any(not record["text_content"].strip() for record in records):
        raise HTTPException(status_code=422, detail="text_content must not be blank.")
    return [PredictionResponse(**item) for item in predict_records(records, _artifact_path())]
