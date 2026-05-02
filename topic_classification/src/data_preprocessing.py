import re
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    DEFAULT_DATA_PATH,
    LABEL_ANALYSIS_PATH,
    LABEL_COLUMN,
    MAX_TRAIN_ROWS,
    MIN_TEXT_LENGTH,
    RULE_BASED_KEYWORDS,
    TEXT_COLUMN,
    TOPIC_LABELS,
    RANDOM_STATE,
)


def clean_text(text: str) -> str:
    """Normalize social-media texts for training."""
    text = re.sub(r"@\w+", " ", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s#&']", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def infer_label_rule_based(text: str) -> str:
    """Generate weak labels using six-category rules."""
    label, _ = dictionary_label_with_score(text)
    return label


def dictionary_label_with_score(text: str) -> tuple[str, int]:
    """Return dictionary label and rule score for hybrid modeling."""
    hit_counter: Counter[str] = Counter()
    normalized = text.lower().strip()

    for label, keywords in RULE_BASED_KEYWORDS.items():
        for keyword in keywords:
            if keyword in normalized:
                hit_counter[label] += 1

    # Intent heuristics
    if "?" in normalized or re.search(r"\b(how|what|why|where|when|can|could|is there)\b", normalized):
        hit_counter["Consultation"] += 1
    if re.search(r"\b(should|could|maybe|wish|recommend|suggest)\b", normalized):
        hit_counter["Needs & Suggestions"] += 2
    if re.search(r"\b(thanks|thank you|awesome|great|love|perfect)\b", normalized):
        hit_counter["Approval & Liking"] += 2
    if re.search(r"\b(hate|terrible|awful|worst|not working|broken|error|fail)\b", normalized):
        hit_counter["Dissatisfaction & Complaints"] += 2
    if re.search(r"\b(bill|billing|charge|charged|refund|payment|invoice|fee|price|cost)\b", normalized):
        hit_counter["Billing"] += 2
    if re.search(r"\b(balance|amount|money|debit|credit|wallet|transaction)\b", normalized):
        hit_counter["Billing"] += 2
    if re.search(r"\b(need|i need|we need|require|please add)\b", normalized):
        hit_counter["Needs & Suggestions"] += 2

    # Complaint-like rhetorical questions such as "???", "why??", "seriously??"
    question_mark_count = normalized.count("?")
    if question_mark_count >= 3 and re.search(r"\b(why|seriously|again|still|worst|fail|error|problem)\b", normalized):
        hit_counter["Dissatisfaction & Complaints"] += 3

    if hit_counter:
        ranked = hit_counter.most_common()
        best_label, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0

        # Too ambiguous -> mark as Irrelevant for manual review.
        if best_score <= 1 and second_score >= 1:
            return "Irrelevant", best_score

        if best_label == "Consultation" and best_score < 2:
            return "Irrelevant", best_score

        return best_label, best_score

    # Conservative fallback rules.
    if re.search(r"\b(need|want|please add|feature|should)\b", normalized):
        return "Needs & Suggestions", 1
    if re.search(r"\b(help|support|question|can you)\b", normalized) or "?" in normalized:
        return "Consultation", 1
    if re.search(r"\b(good|great|love|thanks)\b", normalized):
        return "Approval & Liking", 1
    if re.search(r"\b(bad|hate|angry|issue|problem|error)\b", normalized):
        return "Dissatisfaction & Complaints", 1
    if re.search(r"\b(bill|charge|refund|payment|invoice)\b", normalized):
        return "Billing", 1
    return "Irrelevant", 0


def load_and_prepare_training_data(
    data_path: Optional[Path] = None,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> pd.DataFrame:
    """Load data, clean text, and ensure a label column is available."""
    final_path = Path(data_path or DEFAULT_DATA_PATH)
    if not final_path.exists():
        raise FileNotFoundError(f"Data file not found: {final_path}")

    df = pd.read_csv(final_path)
    if text_column not in df.columns:
        raise ValueError(f"Missing text column '{text_column}' in dataset: {final_path}")

    # TWCS contains both customer and brand replies. We mainly train on customer messages.
    if "inbound" in df.columns:
        normalized_inbound = df["inbound"].astype(str).str.lower()
        df = df[normalized_inbound.isin(["true", "1"])].copy()

    if len(df) > MAX_TRAIN_ROWS:
        df = df.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE).copy()

    df[text_column] = df[text_column].astype(str)
    df["clean_text"] = df[text_column].apply(clean_text)
    df = df[df["clean_text"].str.len() >= MIN_TEXT_LENGTH].copy()

    if label_column in df.columns:
        df[label_column] = df[label_column].astype(str)
        df[label_column] = df[label_column].where(df[label_column].isin(TOPIC_LABELS), "Irrelevant")
    else:
        df[label_column] = df["clean_text"].apply(infer_label_rule_based)

    label_stats = df[label_column].value_counts().rename_axis("label").reset_index(name="count")
    LABEL_ANALYSIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    label_stats.to_csv(LABEL_ANALYSIS_PATH, index=False)

    return df[[text_column, "clean_text", label_column]]