from __future__ import annotations

import json
from pathlib import Path

from sentiment_service.constants import dataset_path, project_root
from sentiment_service.scoring import fit_auxiliary_score_model
from sentiment_service.training import (
    create_model_package,
    load_dataset,
    save_training_outputs,
    score_samples,
    split_dataset,
    train_and_compare,
)


def build_report(frame, bundle, evaluations, best_name, model_package, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking = sorted(evaluations, key=lambda item: item.validation_macro_f1, reverse=True)
    best_eval = next(item for item in evaluations if item.model_name == best_name)
    sample_columns = [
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
        "combined_text",
    ]
    sample_predictions = score_samples(model_package, frame.loc[:2, sample_columns]).drop(columns=["predicted_label"])
    example_rows = [
        "| positive_score | negative_score | neutral_score | referral_score | community_score | discussion_score |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sample_predictions.round(4).itertuples(index=False):
        example_rows.append(
            f"| {row.positive_score:.4f} | {row.negative_score:.4f} | {row.neutral_score:.4f} | "
            f"{row.referral_score:.4f} | {row.community_score:.4f} | {row.discussion_score:.4f} |"
        )
    comparison_rows = [
        "| Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Latency (ms/sample) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in ranking:
        comparison_rows.append(
            f"| {item.model_name} | {item.validation_accuracy:.4f} | {item.validation_macro_f1:.4f} | "
            f"{item.test_accuracy:.4f} | {item.test_macro_f1:.4f} | {item.inference_ms_per_sample:.4f} |"
        )
    semantic_rows = [
        "| Model | Manual semantic suite accuracy |",
        "| --- | ---: |",
    ]
    for item in ranking:
        semantic_rows.append(f"| {item.model_name} | {item.manual_suite_accuracy:.4f} |")

    report_path = output_dir / "social_media_sentiment_report.md"
    report = f"""# Social Media Sentiment Classification Report

## Problem Definition

This project builds a lightweight sentiment classification service on top of `Social Media Engagement Dataset.xlsx`. The supervised target is `sentiment_label` with three classes: Positive, Negative, and Neutral. The continuous `sentiment_score` is used only for quality checks and interpretation, not as a model feature.

## Data Overview

- Total records: {len(frame)}
- Raw train / cleaned train / raw validation / cleaned validation / test: {len(bundle.raw_train_frame)} / {len(bundle.train_frame)} / {len(bundle.raw_valid_frame)} / {len(bundle.valid_frame)} / {len(bundle.test_frame)}
- Training label distribution: {bundle.y_train.value_counts().to_dict()}
- Average `sentiment_score` by label: {frame.groupby("sentiment_label")["sentiment_score"].mean().round(4).to_dict()}
- Mean text length: {frame["text_content"].astype(str).str.len().mean():.2f}

## Modeling Workflow

- Text features use `text_content + hashtags + mentions + keywords`.
- Cleaning is limited to lower-casing, whitespace normalization, and removing the `#/@` symbols while preserving the tokens.
- Leakage columns such as `sentiment_score`, `sentiment_label`, and `emotion_type` are excluded from model input.
- Before training, only high-confidence labels are kept. Samples with weak score support or strong rule conflicts are dropped from train and validation splits instead of being forced into training.
- All models share the same TF-IDF setup: unigram + bigram, `max_features=15000`, `min_df=3`, `sublinear_tf=True`.

## Model Comparison

{chr(10).join(comparison_rows)}

## Manual Semantic Regression Suite

{chr(10).join(semantic_rows)}

Selected production model: `{best_name}` because it best balanced validation quality with manual semantic stability, achieving a manual suite accuracy of `{best_eval.manual_suite_accuracy:.4f}`.

## Derived Business Scores

- `positive_score`, `negative_score`, and `neutral_score` come directly from model probabilities.
- `referral_score` is an engineered score based on positive probability, negative probability, and recommendation intent phrases.
- `community_score` is an engineered influence score based on normalized impressions, shares, likes, mention count, and engagement growth.
- `discussion_score` is an engineered engagement score based on normalized comments, engagement rate, shares, and question intent.
- These three business scores are not supervised learning targets and should be interpreted as deterministic scoring layers on top of the classifier.

## Example Predictions

{chr(10).join(example_rows)}

## API Contract

- `GET /health`
- `POST /predict`
- `POST /batch_predict`

All score outputs are returned as `[0,1]` floats. Empty text is rejected. Negative engagement counters are rejected at request validation time.
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main() -> None:
    root = project_root()
    data_path = dataset_path()
    output_dir = root / "artifacts"

    frame = load_dataset(data_path)
    bundle = split_dataset(frame)
    best_name, best_model, evaluations = train_and_compare(bundle)
    score_model = fit_auxiliary_score_model(bundle.train_frame)
    model_package = create_model_package(best_name, best_model, score_model, bundle)
    paths = save_training_outputs(model_package, evaluations, output_dir, bundle)
    report_path = build_report(frame, bundle, evaluations, best_name, model_package, root / "reports")

    summary = {
        "best_model": best_name,
        "artifacts": {key: str(value) for key, value in paths.items()},
        "report": str(report_path),
        "validation_macro_f1": {
            item.model_name: round(item.validation_macro_f1, 4) for item in evaluations
        },
        "test_macro_f1": {
            item.model_name: round(item.test_macro_f1, 4) for item in evaluations
        },
        "manual_suite_accuracy": {
            item.model_name: round(item.manual_suite_accuracy, 4) for item in evaluations
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
