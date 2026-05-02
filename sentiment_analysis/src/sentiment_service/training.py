from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .constants import MODEL_VERSION, TRAINING_LABELS
from .hybrid import HybridSentimentClassifier, lexicon_signal_from_text
from .scoring import AuxiliaryScoreModel, fit_auxiliary_score_model, probabilities_to_api_scores
from .text_utils import combine_text_fields


@dataclass
class DatasetBundle:
    train_frame: pd.DataFrame
    valid_frame: pd.DataFrame
    test_frame: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series
    raw_train_frame: pd.DataFrame
    raw_valid_frame: pd.DataFrame


@dataclass
class ModelEvaluation:
    model_name: str
    validation_accuracy: float
    validation_macro_f1: float
    validation_weighted_f1: float
    test_accuracy: float
    test_macro_f1: float
    test_weighted_f1: float
    validation_report: dict[str, Any]
    test_report: dict[str, Any]
    validation_confusion_matrix: list[list[int]]
    test_confusion_matrix: list[list[int]]
    inference_ms_per_sample: float
    manual_suite_accuracy: float


def load_dataset(data_path: Path) -> pd.DataFrame:
    frame = pd.read_excel(data_path)
    frame["combined_text"] = combine_text_fields(frame)
    return frame


def split_dataset(frame: pd.DataFrame, random_state: int = 42) -> DatasetBundle:
    target = frame["sentiment_label"].astype(str)
    train_frame, temp_frame, y_train, y_temp = train_test_split(
        frame,
        target,
        test_size=0.30,
        random_state=random_state,
        stratify=target,
    )
    valid_frame, test_frame, y_valid, y_test = train_test_split(
        temp_frame,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )
    cleaned_train_frame = clean_training_split(train_frame)
    cleaned_valid_frame = clean_training_split(valid_frame)
    return DatasetBundle(
        train_frame=cleaned_train_frame.reset_index(drop=True),
        valid_frame=cleaned_valid_frame.reset_index(drop=True),
        test_frame=test_frame.reset_index(drop=True),
        y_train=cleaned_train_frame["sentiment_label"].reset_index(drop=True),
        y_valid=cleaned_valid_frame["sentiment_label"].reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        raw_train_frame=train_frame.reset_index(drop=True),
        raw_valid_frame=valid_frame.reset_index(drop=True),
    )


def score_confidence_label(score: float) -> str | None:
    if score >= 0.45:
        return "Positive"
    if score <= -0.45:
        return "Negative"
    if abs(score) <= 0.12:
        return "Neutral"
    return None


def clean_training_split(frame: pd.DataFrame) -> pd.DataFrame:
    kept_rows: list[pd.Series] = []
    for _, row in frame.iterrows():
        label = str(row["sentiment_label"])
        score_label = score_confidence_label(float(row["sentiment_score"]))
        rule_label, rule_strength, _ = lexicon_signal_from_text(str(row["combined_text"]))

        matches = 0
        if score_label == label:
            matches += 1
        if rule_label == label and rule_strength >= 1.4:
            matches += 1

        strong_conflict = rule_label is not None and rule_label != label and rule_strength >= 2.0
        if label == "Neutral" and score_label == "Neutral":
            matches += 1
        if label == "Neutral" and rule_label in {"Positive", "Negative"} and rule_strength >= 2.0:
            strong_conflict = True

        if matches >= 1 and not strong_conflict:
            kept_rows.append(row)

    cleaned = pd.DataFrame(kept_rows).copy()
    if cleaned.empty:
        return frame.copy()
    return cleaned


def build_models() -> dict[str, Pipeline]:
    def build_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            min_df=3,
            sublinear_tf=True,
        )

    calibrated_kwargs = {"cv": 3}
    try:
        calibrated = CalibratedClassifierCV(
            estimator=LinearSVC(),
            **calibrated_kwargs,
        )
    except TypeError:
        calibrated = CalibratedClassifierCV(
            base_estimator=LinearSVC(),
            **calibrated_kwargs,
        )

    return {
        "multinomial_nb": Pipeline(
            [("tfidf", build_vectorizer()), ("classifier", MultinomialNB())]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        multi_class="multinomial",
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "hybrid_logistic_regression": HybridSentimentClassifier(
            base_estimator=Pipeline(
                [
                    ("tfidf", build_vectorizer()),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1500,
                            multi_class="multinomial",
                            solver="lbfgs",
                            C=1.5,
                        ),
                    ),
                ]
            )
        ),
        "linear_svc_calibrated": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("classifier", calibrated),
            ]
        ),
    }


def _evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float, float, dict[str, Any], list[list[int]]]:
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=list(TRAINING_LABELS)).tolist()
    return accuracy, macro_f1, weighted_f1, report, matrix


def _measure_latency(model: Pipeline, samples: pd.Series) -> float:
    text_samples = samples.iloc[: min(len(samples), 200)]
    start = time.perf_counter()
    for sample in text_samples:
        model.predict_proba([sample])
    elapsed = time.perf_counter() - start
    return (elapsed / max(len(text_samples), 1)) * 1000.0


def manual_semantic_suite() -> list[tuple[str, str]]:
    return [
        ("Positive", "I am really happy with this phone. Battery life is great and I will buy again."),
        ("Positive", "It is a good watch, I will recommend it to my friends."),
        ("Positive", "Absolutely love this smartwatch. Best purchase ever and highly recommend it."),
        ("Negative", "Terrible product. Not worth the money. I would not recommend it."),
        ("Negative", "Awful quality and very disappointing. Never again."),
        ("Neutral", "The design looks fine but I need more time before deciding."),
        ("Neutral", "I just started using it and I am still testing it."),
    ]


def _manual_suite_accuracy(model: Any) -> float:
    cases = manual_semantic_suite()
    texts = [text for _, text in cases]
    expected = [label for label, _ in cases]
    predicted = model.predict(pd.Series(texts))
    return accuracy_score(expected, predicted)


def train_and_compare(bundle: DatasetBundle) -> tuple[str, Pipeline, list[ModelEvaluation]]:
    evaluations: list[ModelEvaluation] = []
    best_name = ""
    best_model: Pipeline | None = None
    best_score = -1.0

    for model_name, pipeline in build_models().items():
        pipeline.fit(bundle.train_frame["combined_text"], bundle.y_train)
        valid_pred = pipeline.predict(bundle.valid_frame["combined_text"])
        test_pred = pipeline.predict(bundle.test_frame["combined_text"])
        val_acc, val_macro_f1, val_weighted_f1, val_report, val_matrix = _evaluate_predictions(bundle.y_valid, valid_pred)
        test_acc, test_macro_f1, test_weighted_f1, test_report, test_matrix = _evaluate_predictions(bundle.y_test, test_pred)
        latency = _measure_latency(pipeline, bundle.valid_frame["combined_text"])
        evaluation = ModelEvaluation(
            model_name=model_name,
            validation_accuracy=val_acc,
            validation_macro_f1=val_macro_f1,
            validation_weighted_f1=val_weighted_f1,
            test_accuracy=test_acc,
            test_macro_f1=test_macro_f1,
            test_weighted_f1=test_weighted_f1,
            validation_report=val_report,
            test_report=test_report,
            validation_confusion_matrix=val_matrix,
            test_confusion_matrix=test_matrix,
            inference_ms_per_sample=latency,
            manual_suite_accuracy=_manual_suite_accuracy(pipeline),
        )
        evaluations.append(evaluation)

        if best_model is None:
            best_name = model_name
            best_model = pipeline
            best_score = val_macro_f1
            continue

        best_eval = next(item for item in evaluations if item.model_name == best_name)
        current_tuple = (
            round(evaluation.manual_suite_accuracy, 6),
            round(val_macro_f1, 6),
            round(-latency, 6),
        )
        best_tuple = (
            round(best_eval.manual_suite_accuracy, 6),
            round(best_eval.validation_macro_f1, 6),
            round(-best_eval.inference_ms_per_sample, 6),
        )
        if current_tuple > best_tuple:
            best_name = model_name
            best_model = pipeline
            best_score = val_macro_f1

    assert best_model is not None
    return best_name, best_model, evaluations


def create_model_package(
    model_name: str,
    classifier: Pipeline,
    score_model: AuxiliaryScoreModel,
    dataset_bundle: DatasetBundle,
) -> dict[str, Any]:
    class_order = list(classifier.classes_)
    train_distribution = dataset_bundle.y_train.value_counts(normalize=True).to_dict()
    return {
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "classifier": classifier,
        "score_model": score_model,
        "class_order": class_order,
        "train_distribution": train_distribution,
        "text_fields": ["text_content", "hashtags", "mentions", "keywords"],
    }


def evaluation_summary(evaluations: list[ModelEvaluation]) -> list[dict[str, Any]]:
    return [asdict(item) for item in evaluations]


def save_training_outputs(
    model_package: dict[str, Any],
    evaluations: list[ModelEvaluation],
    output_dir: Path,
    dataset_bundle: DatasetBundle,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "sentiment_model.joblib"
    metrics_path = output_dir / "model_comparison.json"
    dataset_path = output_dir / "dataset_summary.json"
    joblib.dump(model_package, model_path)
    metrics_path.write_text(json.dumps(evaluation_summary(evaluations), indent=2), encoding="utf-8")

    dataset_summary = {
        "raw_train_size": len(dataset_bundle.raw_train_frame),
        "clean_train_size": len(dataset_bundle.train_frame),
        "raw_validation_size": len(dataset_bundle.raw_valid_frame),
        "clean_validation_size": len(dataset_bundle.valid_frame),
        "test_size": len(dataset_bundle.test_frame),
        "train_distribution": dataset_bundle.y_train.value_counts().to_dict(),
        "validation_distribution": dataset_bundle.y_valid.value_counts().to_dict(),
        "test_distribution": dataset_bundle.y_test.value_counts().to_dict(),
        "text_length": dataset_bundle.train_frame["text_content"].astype(str).str.len().describe().to_dict(),
        "sentiment_score_by_label": dataset_bundle.train_frame.groupby("sentiment_label")["sentiment_score"].mean().to_dict(),
    }
    dataset_path.write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")
    return {
        "model": model_path,
        "metrics": metrics_path,
        "dataset_summary": dataset_path,
    }


def score_samples(model_package: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    probabilities = pd.DataFrame(
        model_package["classifier"].predict_proba(frame["combined_text"]),
        columns=model_package["class_order"],
        index=frame.index,
    )
    score_columns = probabilities_to_api_scores(probabilities)
    aux_scores = model_package["score_model"].score_frame(frame, probabilities)
    predictions = model_package["classifier"].predict(frame["combined_text"])
    result = pd.DataFrame(score_columns, index=frame.index)
    result["predicted_label"] = predictions
    return pd.concat([result, aux_scores], axis=1)
