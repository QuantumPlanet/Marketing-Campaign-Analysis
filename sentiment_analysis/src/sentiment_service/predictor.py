from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .constants import TRAINING_LABELS, project_root
from .scoring import probabilities_to_api_scores
from .text_utils import combine_text_fields, combine_text_fields_for_transformer
from .training import score_samples

TRANSFORMER_PREPROCESSING_TAGS = {"transformer_v1"}


def model_artifact_path() -> Path:
    return project_root() / "artifacts" / "sentiment_model.joblib"


@lru_cache(maxsize=1)
def load_model_package(model_path: str | None = None) -> dict[str, Any]:
    target = Path(model_path) if model_path else model_artifact_path()
    if target.is_dir():
        return load_transformer_package(target)
    return joblib.load(target)


def transformer_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_transformer_package(target: Path) -> dict[str, Any]:
    config = json.loads((target / "inference_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(target)
    model = AutoModelForSequenceClassification.from_pretrained(target)
    device = transformer_device()
    model.to(device)
    model.eval()
    score_model = joblib.load(target / "score_model.joblib")
    return {
        "artifact_type": "transformer",
        "model_name": config["model_name"],
        "model_version": config["model_version"],
        "class_order": config.get("class_order", list(TRAINING_LABELS)),
        "max_length": config.get("max_length", 192),
        "preprocessing": config.get("preprocessing", "legacy"),
        "tokenizer": tokenizer,
        "classifier": model,
        "device": device,
        "score_model": score_model,
    }


def build_prediction_frame(
    records: list[dict[str, Any]],
    preprocessing: str = "legacy",
) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    for field in (
        "text_content",
        "hashtags",
        "mentions",
        "keywords",
        "likes_count",
        "shares_count",
        "comments_count",
        "impressions",
        "engagement_rate",
        "user_engagement_growth",
    ):
        if field not in frame:
            frame[field] = "" if field in {"text_content", "hashtags", "mentions", "keywords"} else 0.0
    if preprocessing in TRANSFORMER_PREPROCESSING_TAGS:
        frame["combined_text"] = combine_text_fields_for_transformer(frame)
    else:
        frame["combined_text"] = combine_text_fields(frame)
    return frame


def score_transformer_samples(model_package: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    tokenizer = model_package["tokenizer"]
    model = model_package["classifier"]
    device = model_package["device"]
    encoded = tokenizer(
        frame["combined_text"].astype(str).tolist(),
        truncation=True,
        padding=True,
        max_length=model_package["max_length"],
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities_tensor = torch.softmax(logits, dim=-1).cpu()
    probabilities = pd.DataFrame(
        probabilities_tensor.numpy(),
        columns=model_package["class_order"],
        index=frame.index,
    )
    aux_scores = model_package["score_model"].score_frame(frame, probabilities)
    score_columns = probabilities_to_api_scores(probabilities)
    result = pd.DataFrame(score_columns, index=frame.index)
    result["predicted_label"] = probabilities.idxmax(axis=1)
    return pd.concat([result, aux_scores], axis=1)


def predict_records(records: list[dict[str, Any]], model_path: str | None = None) -> list[dict[str, Any]]:
    model_package = load_model_package(model_path)
    preprocessing = model_package.get("preprocessing", "legacy")
    frame = build_prediction_frame(records, preprocessing=preprocessing)
    if model_package.get("artifact_type") == "transformer":
        scored = score_transformer_samples(model_package, frame)
    else:
        scored = score_samples(model_package, frame)
    response = []
    for _, row in scored.iterrows():
        response.append(
            {
                "predicted_label": row["predicted_label"],
                "positive_score": float(row["positive_score"]),
                "negative_score": float(row["negative_score"]),
                "neutral_score": float(row["neutral_score"]),
                "referral_score": float(row["referral_score"]),
                "community_score": float(row["community_score"]),
                "discussion_score": float(row["discussion_score"]),
                "model_name": model_package["model_name"],
                "model_version": model_package["model_version"],
            }
        )
    return response
