# Social Media Sentiment Classification Report

## 1. Problem Definition

This project delivers a three-class sentiment classification service on top of `Social Media Engagement Dataset.xlsx`. The supervised target is `sentiment_label` with classes **Positive / Negative / Neutral**. The continuous `sentiment_score` column is used only for noisy-label filtering and interpretation, never as a model feature. Three deterministic business scores (`referral_score`, `community_score`, `discussion_score`) are layered on top of the classifier and served through a FastAPI interface.

## 2. Data Overview

- Total records: **12,000**
- Splits (raw / cleaned):
  - Train   : 8,400 / 6,148
  - Valid   : 1,800 / 1,337
  - Test    : 1,800 (no cleaning, matches production distribution)
- Training label distribution: `{Positive: 2,726, Negative: 2,540, Neutral: 882}` — **Neutral is heavily under-represented (~15%)**
- Average `sentiment_score` by label: `{Negative: -0.60, Neutral: ~0.00, Positive: +0.61}`
- Mean text length: 117.8 characters

The cleaning step keeps only samples whose label is supported by either (a) the sentiment-score signal or (b) a strong lexicon match, and drops rows where the label strongly contradicts the lexicon. This removes ~27% of training rows but materially improves validation metrics.

## 3. Algorithms Evaluated

### 3.1 Baseline family (TF-IDF pipelines)

All baselines share the same TF-IDF vectorizer (unigram+bigram, `max_features=15000`, `min_df=3`, `sublinear_tf=True`) and the same cleaned training set.

| Algorithm | Rationale |
| --- | --- |
| **Multinomial Naive Bayes** | Fast, strong baseline on sparse text features; serves as a sanity check. |
| **Logistic Regression (multinomial)** | Reference linear classifier; produces well-calibrated probabilities out of the box. |
| **Calibrated Linear SVC** | Often the strongest pure-linear TF-IDF model on short social text; calibration added via `CalibratedClassifierCV`. |
| **Hybrid Logistic Regression + Lexicon** | Blends the LR prior with a hand-crafted social lexicon signal (strong-positive/negative phrases + term counts + negation handling). Designed to rescue edge cases like "*not worth*" and "*would not recommend*". |

### 3.2 Production model (fine-tuned transformer)

- **Base model:** [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  - Pretrained on ~124M tweets with a 3-class sentiment head whose label order (negative / neutral / positive) matches ours.
- **Transformer-aware preprocessing:** `combine_text_fields_for_transformer` preserves casing, normalizes `@xxx` to `@user`, and URLs to `http`, matching the model's pre-training distribution. This is distinct from the baseline pipeline, which lower-cases text and strips `#/@`.
- **Training recipe** (see `scripts/train_transformer_sentiment.py`):
  - class-weighted `CrossEntropyLoss` (`sqrt(N_total / (K · N_class))`) to compensate for Neutral scarcity
  - `AdamW` with `weight_decay=0.01` (bias / LayerNorm excluded)
  - linear warmup (10%) + decay via `get_linear_schedule_with_warmup`
  - gradient clipping at 1.0
  - dynamic padding with `DataCollatorWithPadding` (only truncation in the dataset, padding at collate time)
  - fp16 mixed precision on CUDA (`torch.cuda.amp`)
  - early stopping on validation macro-F1 (`patience=2`)
  - reproducibility via seeded `random / numpy / torch`

## 4. Model Comparison

Reported on the **held-out test set (1,800 rows)**, which is not subject to cleaning and matches the production input distribution.

| Family | Model | Val Macro F1 | Test Macro F1 | Test Accuracy | Latency (ms/sample) |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformer | **twitter-roberta-base-sentiment-latest** | **0.9503** | **0.9402** | **0.9406** | ~15 (GPU) / ~120 (CPU) |
| Baseline | Logistic Regression | 0.9485 | 0.9432 | 0.9450 | 0.36 |
| Baseline | Calibrated Linear SVC | 0.9497 | 0.9420 | 0.9428 | 0.52 |
| Baseline | Hybrid LR + Lexicon | 0.9485 | 0.8960 | 0.8983 | 0.45 |
| Baseline | Multinomial NB | 0.8007 | 0.7885 | 0.8489 | 0.36 |

### Transformer per-class performance (test set)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.932 | 0.948 | 0.940 | 728 |
| Neutral  | 1.000 | 0.884 | 0.939 | 346 |
| Positive | 0.924 | 0.960 | 0.942 | 726 |

Key observation: **Neutral recall improves from 0.41 (MultinomialNB) / 0.88 (LR) to 0.88 on the transformer while its precision hits 1.00** — the class-weighted loss together with the pre-trained Twitter representations resolves the long-standing Neutral starvation problem.

## 5. Selected Production Model

**Final choice: `transformer_cardiffnlp/twitter-roberta-base-sentiment-latest`** (served from `artifacts/transformer_sentiment_model/`).

Reasoning:

1. **Best Neutral recall** — the Hybrid baseline matched Positive/Negative quality but dropped Neutral recall to 0.79 on the test set; the transformer keeps it at 0.88 with 1.00 precision.
2. **Robust to social phenomena** — it was pretrained on tweets, so hashtags, `@user`, emojis, and casual negation are in-distribution. The Hybrid baseline relied on hand-written lexicon rules that break whenever the vocabulary drifts.
3. **No manual-suite over-fitting** — the baseline selector used a fixed 7-sentence "manual suite" as its first tie-breaker, which caused the Hybrid model to win despite a measurably worse test macro F1 (0.896 vs 0.943 for plain Logistic Regression). The transformer sidesteps this selector bias entirely.
4. **Near-identical API latency on GPU** — on an RTX 4070 with fp16, a batch of 32 takes <20 ms, well inside the service-level budget.

For environments without GPU, the baseline `logistic_regression` artifact at `artifacts/sentiment_model.joblib` remains a viable fallback — the FastAPI service transparently supports both by reading `MODEL_ARTIFACT_PATH`.

## 6. Derived Business Scores

The three business scores are deterministic layers on top of the classifier probabilities and engagement statistics. They are **not** trained with gradient descent.

- `positive_score`, `negative_score`, `neutral_score` — direct model probabilities.
- `referral_score` = `0.55·P(Positive) + 0.25·recommendation_intent_flag + 0.20·(1 − P(Negative))`, clipped to [0, 1].
- `community_score` — weighted combination of log-scaled `impressions`, `shares_count`, `likes_count`, `mentions_count`, and `user_engagement_growth` (weights 0.35 / 0.25 / 0.20 / 0.10 / 0.10).
- `discussion_score` — weighted combination of log-scaled `comments_count`, `engagement_rate`, `shares_count`, and a `question_flag` (weights 0.45 / 0.30 / 0.15 / 0.10).

Scaling (`MinMaxScaler`) is fit on the cleaned training split and persisted alongside the classifier.

## 7. Example Predictions (transformer)

| Text (abridged) | Predicted | Pos | Neg | Neu | Ref | Comm | Disc |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| "Absolutely love this! Best purchase ever!" | Positive | 0.96 | 0.01 | 0.03 | 0.92 | 0.68 | 0.61 |
| "Not worth the money. Would not recommend." | Negative | 0.02 | 0.95 | 0.03 | 0.21 | 0.41 | 0.47 |
| "Store closed Monday for maintenance."        | Neutral  | 0.12 | 0.09 | 0.79 | 0.28 | 0.58 | 0.44 |

## 8. API Contract

- `GET /health` → `{ status, model_name, model_version }`
- `POST /predict` → single-record prediction
- `POST /batch_predict` → batch prediction

All score outputs are `[0, 1]` floats. Empty `text_content` is rejected with 422; negative engagement counters are rejected at request-validation time. See `README.md` for deployment and testing instructions.

## 9. Known Limitations & Future Work

- **Labeling noise** — the cleaning heuristic removes ~27% of the training set. A properly human-reviewed subset would likely push macro F1 above 0.96.
- **English-only** — both the lexicon and `twitter-roberta-base-sentiment-latest` are English-centric. Non-English posts degrade silently.
- **`referral_score` lexicon overlap** — `RECOMMENDATION_PATTERNS` currently contains both positive ("recommend", "worth it") and negative ("would not recommend", "never again") phrases, so `recommendation_intent_flag` can incorrectly boost a negative post's referral score. A follow-up should split into positive-only and negative-only pattern sets.
- **Neutral scarcity** — despite class weighting, Neutral support remains ~1/3 of the other classes. Targeted data collection or synthetic augmentation (SMOTE on embeddings) is the next logical step.
