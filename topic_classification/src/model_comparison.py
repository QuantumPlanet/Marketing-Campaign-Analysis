import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    LABEL_COLUMN,
    MAX_FEATURES,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    NGRAM_RANGE,
    RANDOM_STATE,
    TEST_SIZE,
    TOPIC_LABELS,
    TRAIN_RESULT_PATH,
)
from src.data_preprocessing import dictionary_label_with_score, load_and_prepare_training_data


def build_candidate_models() -> Dict[str, Pipeline]:
    base_tfidf = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE, min_df=2)
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", base_tfidf),
                ("clf", LogisticRegression(max_iter=700, random_state=RANDOM_STATE, class_weight="balanced")),
            ]
        ),
        "linear_svc": Pipeline(
            [("tfidf", base_tfidf), ("clf", LinearSVC(random_state=RANDOM_STATE, class_weight="balanced"))]
        ),
        "multinomial_nb": Pipeline([("tfidf", base_tfidf), ("clf", MultinomialNB())]),
    }


def _evaluate_candidates(x_text: pd.Series, y: pd.Series):
    x_train, x_test, y_train, y_test = train_test_split(
        x_text,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    results: List[dict] = []
    trained_models: Dict[str, object] = {}
    for model_name, model in build_candidate_models().items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        metrics = {
            "model_name": model_name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
            "weighted_f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        }
        results.append(metrics)
        trained_models[model_name] = model

    # Hybrid model: dictionary rules + logistic regression fallback.
    logistic_model = trained_models["logistic_regression"]
    hybrid_pred = []
    for text in x_test.tolist():
        dict_label, dict_score = dictionary_label_with_score(text)
        if dict_label != "Irrelevant" and dict_score >= 2:
            hybrid_pred.append(dict_label)
        else:
            hybrid_pred.append(logistic_model.predict([text])[0])
    hybrid_metrics = {
        "model_name": "hybrid_dictionary_logreg",
        "accuracy": round(accuracy_score(y_test, hybrid_pred), 4),
        "macro_f1": round(f1_score(y_test, hybrid_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_test, hybrid_pred, average="weighted"), 4),
    }
    results.append(hybrid_metrics)
    trained_models["hybrid_dictionary_logreg"] = {
        "artifact_type": "hybrid_dictionary_logreg",
        "fallback_model": logistic_model,
        "dictionary_min_score": 2,
    }

    return results, trained_models, x_train, x_test


def train_compare_and_save_best_from_dataframe(df: pd.DataFrame, metadata_extra: dict | None = None) -> pd.DataFrame:
    results, trained_models, x_train, x_test = _evaluate_candidates(df["clean_text"], df[LABEL_COLUMN])

    result_df = pd.DataFrame(results).sort_values(by="macro_f1", ascending=False).reset_index(drop=True)
    best_model_name = result_df.iloc[0]["model_name"]
    best_model = trained_models[best_model_name]

    TRAIN_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(TRAIN_RESULT_PATH, index=False)
    joblib.dump(best_model, MODEL_ARTIFACT_PATH)

    metadata = {
        "best_model_name": best_model_name,
        "trained_at": datetime.now(UTC).isoformat(),
        "topic_labels": TOPIC_LABELS,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "metrics": result_df.to_dict(orient="records"),
    }
    if metadata_extra:
        metadata.update(metadata_extra)
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result_df


def train_compare_and_save_best(data_path: Path | None = None) -> pd.DataFrame:
    df = load_and_prepare_training_data(data_path=data_path)
    x_text = df["clean_text"]
    y = df[LABEL_COLUMN]
    results, trained_models, x_train, x_test = _evaluate_candidates(x_text, y)

    result_df = pd.DataFrame(results).sort_values(by="macro_f1", ascending=False).reset_index(drop=True)
    best_model_name = result_df.iloc[0]["model_name"]
    best_model = trained_models[best_model_name]

    TRAIN_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(TRAIN_RESULT_PATH, index=False)
    joblib.dump(best_model, MODEL_ARTIFACT_PATH)

    metadata = {
        "best_model_name": best_model_name,
        "trained_at": datetime.now(UTC).isoformat(),
        "topic_labels": TOPIC_LABELS,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "metrics": result_df.to_dict(orient="records"),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result_df


if __name__ == "__main__":
    benchmark_df = train_compare_and_save_best()
    print(benchmark_df)