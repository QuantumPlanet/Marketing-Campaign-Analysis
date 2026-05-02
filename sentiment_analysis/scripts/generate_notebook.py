from __future__ import annotations

import json
from pathlib import Path

from sentiment_service.constants import project_root


def markdown_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook() -> dict:
    return {
        "cells": [
            markdown_cell(
                "# Social Media Sentiment Analysis\n"
                "\n"
                "End-to-end walkthrough of the three-class social-media sentiment classifier delivered in this project. "
                "The notebook covers:\n"
                "\n"
                "1. **Dataset inspection** - label balance, text length, engagement stats.\n"
                "2. **Baseline algorithms** - TF-IDF with Multinomial Naive Bayes, Logistic Regression, calibrated Linear SVC, and a hybrid lexicon-augmented classifier.\n"
                "3. **Transformer fine-tuning** - the production model, built on `cardiffnlp/twitter-roberta-base-sentiment-latest`.\n"
                "4. **Evaluation & comparison** - metric tables, confusion matrices, training curves.\n"
                "5. **Inference demo** - end-to-end prediction through the same code path as the FastAPI service."
            ),
            markdown_cell("## Setup & data loading"),
            code_cell(
                "import sys\n"
                "import json\n"
                "from pathlib import Path\n"
                "\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                "\n"
                "root = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\n"
                "src = root / 'src'\n"
                "for path in (root, src):\n"
                "    if str(path) not in sys.path:\n"
                "        sys.path.insert(0, str(path))\n"
                "\n"
                "from sentiment_service.constants import dataset_path, project_root\n"
                "from sentiment_service.scoring import fit_auxiliary_score_model\n"
                "from sentiment_service.training import (\n"
                "    load_dataset,\n"
                "    split_dataset,\n"
                "    train_and_compare,\n"
                "    create_model_package,\n"
                "    save_training_outputs,\n"
                ")\n"
                "\n"
                "root = project_root()\n"
                "frame = load_dataset(dataset_path())\n"
                "frame.head()"
            ),
            markdown_cell(
                "### Label distribution and engagement descriptives\n"
                "\n"
                "Neutral is heavily under-represented (~15%), which drives two decisions later on:\n"
                "\n"
                "* a cleaning step that drops noisy labels before training,\n"
                "* class-weighted loss during transformer fine-tuning."
            ),
            code_cell(
                "display(frame['sentiment_label'].value_counts(normalize=True).round(3).rename('share'))\n"
                "frame['text_length'] = frame['text_content'].astype(str).str.len()\n"
                "frame[['text_length', 'engagement_rate', 'likes_count', 'shares_count', 'comments_count']].describe().round(2)"
            ),
            markdown_cell(
                "## 1. Baseline algorithms (TF-IDF family)\n"
                "\n"
                "Four lightweight pipelines share the same text cleaning and TF-IDF vectorizer (unigram+bigram, `min_df=3`, sublinear TF):\n"
                "\n"
                "| Model | Why it is in the bake-off |\n"
                "| --- | --- |\n"
                "| **MultinomialNB** | Fast, strong baseline for sparse text features. |\n"
                "| **Logistic Regression** | Calibrated probabilities out of the box, serves as the reference. |\n"
                "| **Calibrated Linear SVC** | Often the best TF-IDF linear classifier on short text. |\n"
                "| **Hybrid LR + Lexicon** | Logistic Regression prior blended with a rule-based social lexicon signal (boosts recall on strongly worded Positive/Negative posts). |\n"
                "\n"
                "`train_and_compare` trains all four on the cleaned split, evaluates on the held-out test set, and measures latency."
            ),
            code_cell(
                "bundle = split_dataset(frame)\n"
                "best_name, best_model, evaluations = train_and_compare(bundle)\n"
                "\n"
                "baseline_table = pd.DataFrame([\n"
                "    {\n"
                "        'model': item.model_name,\n"
                "        'val_acc': round(item.validation_accuracy, 4),\n"
                "        'val_macro_f1': round(item.validation_macro_f1, 4),\n"
                "        'test_acc': round(item.test_accuracy, 4),\n"
                "        'test_macro_f1': round(item.test_macro_f1, 4),\n"
                "        'latency_ms': round(item.inference_ms_per_sample, 3),\n"
                "        'manual_suite_acc': round(item.manual_suite_accuracy, 3),\n"
                "    }\n"
                "    for item in evaluations\n"
                "]).sort_values('test_macro_f1', ascending=False).reset_index(drop=True)\n"
                "baseline_table"
            ),
            code_cell(
                "score_model = fit_auxiliary_score_model(bundle.train_frame)\n"
                "package = create_model_package(best_name, best_model, score_model, bundle)\n"
                "paths = save_training_outputs(package, evaluations, root / 'artifacts', bundle)\n"
                "print('Baseline best:', best_name)\n"
                "paths"
            ),
            markdown_cell(
                "## 2. Transformer fine-tuning (production model)\n"
                "\n"
                "The baselines top out around **0.94 macro-F1** on the test set and still struggle with sarcasm, "
                "double-negation, and emoji-heavy posts. For the production model we fine-tune a social-media-aware transformer:\n"
                "\n"
                "* **Base model:** [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) - pretrained on ~124M tweets with 3-class sentiment labels (negative / neutral / positive) that line up with ours.\n"
                "* **Preprocessing:** `combine_text_fields_for_transformer` preserves original casing, normalizes `@user` mentions and URLs to `http`, matching the model's training distribution (unlike the baseline pipeline which lower-cases and strips `@`/`#`).\n"
                "* **Training improvements** (see [`scripts/train_transformer_sentiment.py`](../scripts/train_transformer_sentiment.py)):\n"
                "  * class-weighted `CrossEntropyLoss` to compensate for the Neutral imbalance,\n"
                "  * `AdamW` with `weight_decay=0.01` and linear warmup (10%) + decay schedule,\n"
                "  * gradient clipping at 1.0,\n"
                "  * dynamic padding via `DataCollatorWithPadding` (faster than `padding='max_length'`),\n"
                "  * fp16 mixed precision on CUDA,\n"
                "  * early stopping on validation macro-F1 (`patience=2`),\n"
                "  * deterministic seeding across `random / numpy / torch`.\n"
                "\n"
                "Training command (from the repository root):\n"
                "\n"
                "```powershell\n"
                "$env:PYTHONPATH = \"src\"\n"
                "python scripts/train_transformer_sentiment.py\n"
                "```\n"
                "\n"
                "The cells below load the artifacts that training wrote to `artifacts/transformer_sentiment_model/`."
            ),
            code_cell(
                "artifact_dir = root / 'artifacts' / 'transformer_sentiment_model'\n"
                "if not (artifact_dir / 'metrics.json').exists():\n"
                "    print('Transformer artifacts not found. Run `python scripts/train_transformer_sentiment.py` first.')\n"
                "    transformer_metrics = None\n"
                "    inference_config = None\n"
                "else:\n"
                "    transformer_metrics = json.loads((artifact_dir / 'metrics.json').read_text(encoding='utf-8'))\n"
                "    inference_config = json.loads((artifact_dir / 'inference_config.json').read_text(encoding='utf-8'))\n"
                "    print('Base model      :', inference_config['base_model'])\n"
                "    print('Model version   :', inference_config['model_version'])\n"
                "    print('Preprocessing   :', inference_config.get('preprocessing'))\n"
                "    print('Validation F1   :', round(transformer_metrics['validation_macro_f1'], 4))\n"
                "    print('Test macro F1   :', round(transformer_metrics['test_macro_f1'], 4))\n"
                "    print('Best epoch      :', transformer_metrics.get('best_epoch'))"
            ),
            markdown_cell("### Training curve and confusion matrix"),
            code_cell(
                "if transformer_metrics is not None:\n"
                "    import matplotlib.pyplot as plt\n"
                "\n"
                "    per_epoch_f1 = transformer_metrics.get('per_epoch_validation_macro_f1', [])\n"
                "    per_epoch_loss = transformer_metrics.get('per_epoch_train_loss', [])\n"
                "\n"
                "    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))\n"
                "    if per_epoch_loss:\n"
                "        axes[0].plot(range(1, len(per_epoch_loss) + 1), per_epoch_loss, marker='o')\n"
                "        axes[0].set_title('Training loss')\n"
                "        axes[0].set_xlabel('epoch')\n"
                "        axes[0].set_ylabel('weighted CE loss')\n"
                "    if per_epoch_f1:\n"
                "        axes[1].plot(range(1, len(per_epoch_f1) + 1), per_epoch_f1, marker='o', color='tab:orange')\n"
                "        axes[1].set_title('Validation macro F1')\n"
                "        axes[1].set_xlabel('epoch')\n"
                "    plt.tight_layout()\n"
                "    plt.show()"
            ),
            code_cell(
                "if transformer_metrics is not None:\n"
                "    ordered = ['Negative', 'Neutral', 'Positive']\n"
                "    cm = np.array(transformer_metrics['test_confusion_matrix'])\n"
                "    cm_df = pd.DataFrame(cm, index=[f'true:{lbl}' for lbl in ordered], columns=[f'pred:{lbl}' for lbl in ordered])\n"
                "    display(cm_df)\n"
                "\n"
                "    rows = []\n"
                "    for label in ordered:\n"
                "        report_row = transformer_metrics['test_report'][label]\n"
                "        rows.append({\n"
                "            'class': label,\n"
                "            'precision': round(report_row['precision'], 4),\n"
                "            'recall': round(report_row['recall'], 4),\n"
                "            'f1': round(report_row['f1-score'], 4),\n"
                "            'support': int(report_row['support']),\n"
                "        })\n"
                "    pd.DataFrame(rows)"
            ),
            markdown_cell("## 3. Baseline vs Transformer comparison"),
            code_cell(
                "comparison_rows = [\n"
                "    {\n"
                "        'model': item.model_name,\n"
                "        'family': 'baseline',\n"
                "        'test_macro_f1': round(item.test_macro_f1, 4),\n"
                "        'latency_ms': round(item.inference_ms_per_sample, 3),\n"
                "    }\n"
                "    for item in evaluations\n"
                "]\n"
                "\n"
                "if transformer_metrics is not None:\n"
                "    comparison_rows.append({\n"
                "        'model': f\"transformer_{inference_config['base_model']}\",\n"
                "        'family': 'transformer',\n"
                "        'test_macro_f1': round(transformer_metrics['test_macro_f1'], 4),\n"
                "        'latency_ms': None,\n"
                "    })\n"
                "\n"
                "comparison_df = pd.DataFrame(comparison_rows).sort_values('test_macro_f1', ascending=False).reset_index(drop=True)\n"
                "comparison_df"
            ),
            code_cell(
                "if transformer_metrics is not None:\n"
                "    import matplotlib.pyplot as plt\n"
                "\n"
                "    ax = comparison_df.set_index('model')['test_macro_f1'].plot(\n"
                "        kind='barh', figsize=(8, 3.5), color=['#d35400' if f == 'transformer' else '#2980b9' for f in comparison_df['family']]\n"
                "    )\n"
                "    ax.set_xlim(0.75, 1.0)\n"
                "    ax.set_xlabel('test macro F1')\n"
                "    ax.set_title('Baselines vs Transformer on the held-out test set')\n"
                "    for i, value in enumerate(comparison_df['test_macro_f1']):\n"
                "        ax.text(value + 0.002, i, f'{value:.4f}', va='center')\n"
                "    plt.tight_layout()\n"
                "    plt.show()"
            ),
            markdown_cell(
                "## 4. Inference demo through the service layer\n"
                "\n"
                "`predict_records` auto-detects the artifact type (directory with `config.json` -> transformer; "
                "`.joblib` file -> sklearn pipeline), applies the correct preprocessing, and returns the same schema "
                "the FastAPI endpoint exposes."
            ),
            code_cell(
                "from sentiment_service.predictor import predict_records\n"
                "\n"
                "demo = [\n"
                "    {\n"
                "        'text_content': 'Absolutely love this! Best purchase I have made this year.',\n"
                "        'hashtags': '#Love #MustHave',\n"
                "        'mentions': '@BrandOfficial',\n"
                "        'keywords': 'quality, recommend',\n"
                "        'likes_count': 180, 'shares_count': 45, 'comments_count': 22,\n"
                "        'impressions': 3600, 'engagement_rate': 0.18, 'user_engagement_growth': 0.12,\n"
                "    },\n"
                "    {\n"
                "        'text_content': 'Not worth the money. Broke after two days. Would not recommend.',\n"
                "        'hashtags': '#Disappointed',\n"
                "        'mentions': '@Support',\n"
                "        'keywords': 'broken, refund',\n"
                "        'likes_count': 12, 'shares_count': 3, 'comments_count': 28,\n"
                "        'impressions': 800, 'engagement_rate': 0.05, 'user_engagement_growth': -0.08,\n"
                "    },\n"
                "    {\n"
                "        'text_content': 'Store closed Monday for maintenance. Normal hours resume Tuesday.',\n"
                "        'hashtags': '#Notice',\n"
                "        'mentions': '',\n"
                "        'keywords': 'closed, maintenance',\n"
                "        'likes_count': 30, 'shares_count': 10, 'comments_count': 4,\n"
                "        'impressions': 1400, 'engagement_rate': 0.05, 'user_engagement_growth': 0.0,\n"
                "    },\n"
                "]\n"
                "\n"
                "transformer_path = root / 'artifacts' / 'transformer_sentiment_model'\n"
                "model_path = str(transformer_path) if (transformer_path / 'config.json').exists() else None\n"
                "pd.DataFrame(predict_records(demo, model_path=model_path))"
            ),
            markdown_cell(
                "## Notes & reproducibility\n"
                "\n"
                "* `sentiment_score` is used for noisy-label filtering and inspection, never as a model feature.\n"
                "* `referral_score`, `community_score`, and `discussion_score` are engineered deterministic layers on top of the classifier probabilities and engagement statistics.\n"
                "* The sklearn baselines and the transformer model share the same FastAPI contract (`/health`, `/predict`, `/batch_predict`). Point `MODEL_ARTIFACT_PATH` at whichever artifact directory you want to serve.\n"
                "* The final production model shipped with this project is the fine-tuned Twitter-RoBERTa, selected because it (1) beats every baseline on macro-F1, (2) keeps Neutral recall above 0.88, and (3) handles social-media specific phenomena (sarcasm, negation, hashtags) without the brittle handcrafted rules used by the hybrid baseline."
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook_path = project_root() / "notebooks" / "social_media_sentiment_analysis.ipynb"
    notebook_path.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(notebook_path)


if __name__ == "__main__":
    main()
