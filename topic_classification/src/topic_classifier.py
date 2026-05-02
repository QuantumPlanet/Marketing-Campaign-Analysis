import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import MIN_TEXT_LENGTH, MODEL_ARTIFACT_PATH, MODEL_METADATA_PATH
from src.data_preprocessing import clean_text, dictionary_label_with_score

_model_instance = None
_model_metadata = None


def load_trained_model():
    global _model_instance
    if _model_instance is None:
        if not MODEL_ARTIFACT_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_ARTIFACT_PATH}. Run `python -m src.model_comparison` first."
            )
        _model_instance = joblib.load(MODEL_ARTIFACT_PATH)
    return _model_instance


def load_model_metadata() -> dict[str, Any]:
    global _model_metadata
    if _model_metadata is None:
        if MODEL_METADATA_PATH.exists():
            _model_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        else:
            _model_metadata = {}
    return _model_metadata


def classify_topic(text: str) -> dict[str, Any]:
    normalized_text = clean_text(text)
    if len(normalized_text) < MIN_TEXT_LENGTH:
        return {"topic": "Irrelevant", "confidence": 1.0}

    model_artifact = load_trained_model()
    dictionary_applied = False
    if isinstance(model_artifact, dict) and model_artifact.get("artifact_type") == "hybrid_dictionary_logreg":
        rule_label, rule_score = dictionary_label_with_score(normalized_text)
        min_score = int(model_artifact.get("dictionary_min_score", 2))
        fallback_model = model_artifact["fallback_model"]
        if rule_label != "Irrelevant" and rule_score >= min_score:
            prediction = rule_label
            confidence = min(0.99, 0.65 + 0.1 * rule_score)
            dictionary_applied = True
        else:
            prediction = fallback_model.predict([normalized_text])[0]
            model_artifact = fallback_model
            confidence = None
    else:
        prediction = model_artifact.predict([normalized_text])[0]
        confidence = None

    if not dictionary_applied and hasattr(model_artifact, "predict_proba"):
        probas = model_artifact.predict_proba([normalized_text])[0]
        confidence = float(np.max(probas))
    elif not dictionary_applied and hasattr(model_artifact, "decision_function"):
        scores = model_artifact.decision_function([normalized_text])
        score_array = np.array(scores[0], dtype=float)
        score_array = score_array - np.max(score_array)
        softmax_scores = np.exp(score_array) / np.sum(np.exp(score_array))
        confidence = float(np.max(softmax_scores))

    return {
        "topic": prediction,
        "confidence": round(confidence, 4) if confidence is not None else None,
    }


def model_info() -> dict[str, Any]:
    metadata = load_model_metadata()
    return {
        "model_exists": Path(MODEL_ARTIFACT_PATH).exists(),
        "metadata": metadata,
    }