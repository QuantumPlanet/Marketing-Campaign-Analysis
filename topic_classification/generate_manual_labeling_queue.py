import argparse
import re
from pathlib import Path

import pandas as pd

from src.config import LABEL_COLUMN, RANDOM_STATE, TEXT_COLUMN
from src.data_preprocessing import dictionary_label_with_score, load_and_prepare_training_data
from src.topic_classifier import classify_topic


def _focus_priority_score(
    text: str,
    clean_text: str,
    predicted_topic: str,
    confidence: float,
    dict_label: str,
    dict_score: int,
) -> float:
    """Higher = more valuable for manual review (likely errors or hard cases)."""
    conf = float(confidence) if confidence is not None else 0.0
    score = 1.0 - min(conf, 1.0)
    if dict_label != "Irrelevant" and dict_score >= 2 and predicted_topic != dict_label:
        score += 2.5
    if predicted_topic == "Irrelevant" and dict_label != "Irrelevant" and dict_score >= 1:
        score += 1.5
    low = clean_text
    if "???" in text or "???" in low:
        score += 1.2
    qm = low.count("?")
    if qm >= 2 and re.search(r"\b(why|how|what|when|where|fix|work|error|help)\b", low):
        score += 0.8
    if re.search(r"\b(need|i need|we need|require|please add|suggest|should we)\b", low):
        score += 0.7
    if re.search(r"\b(balance|amount|money|refund|charge|charged|payment|billed|invoice|fee|deducted)\b", low):
        score += 0.9
    if re.search(r"\b(worst|hate|terrible|suck|broken|not working|unacceptable|disappointed|frustrat)\b", low):
        score += 0.5
    return score


def _build_rows(pool_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in pool_df.iterrows():
        prediction = classify_topic(row[TEXT_COLUMN])
        dict_label, dict_score = dictionary_label_with_score(row["clean_text"])
        records.append(
            {
                "text": row[TEXT_COLUMN],
                "weak_label": row[LABEL_COLUMN],
                "predicted_topic": prediction["topic"],
                "confidence": prediction["confidence"],
                "dict_label": dict_label,
                "dict_score": dict_score,
                "human_label": "",
                "notes": "",
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a CSV queue for human labeling. Use --mode focus to prioritize hard cases."
    )
    parser.add_argument(
        "--mode",
        choices=("full", "focus"),
        default="full",
        help="full: broad review queue; focus: prioritize likely errors and ambiguous texts",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Max rows in output (default: 1500 for full, 500 for focus)",
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=None,
        help="Random sample size before scoring (default: 12000 full, 20000 focus)",
    )
    args = parser.parse_args()

    default_rows = 500 if args.mode == "focus" else 1500
    default_pool = 20000 if args.mode == "focus" else 12000
    max_rows = args.rows if args.rows is not None else default_rows
    df = load_and_prepare_training_data()
    pool_size = min(args.pool if args.pool is not None else default_pool, len(df))
    pool_df = df.sample(n=pool_size, random_state=RANDOM_STATE).copy()

    queue_df = _build_rows(pool_df)
    queue_df["confidence"] = queue_df["confidence"].fillna(0.0)

    if args.mode == "focus":
        clean_list = pool_df["clean_text"].tolist()
        texts_list = pool_df[TEXT_COLUMN].tolist()
        scores: list[float] = []
        for i in range(len(queue_df)):
            row = queue_df.iloc[i]
            clean_text = clean_list[i] if i < len(clean_list) else ""
            text = texts_list[i] if i < len(texts_list) else str(row["text"])
            scores.append(
                _focus_priority_score(
                    str(text),
                    str(clean_text),
                    str(row["predicted_topic"]),
                    float(row["confidence"]),
                    str(row["dict_label"]),
                    int(row["dict_score"]),
                )
            )
        queue_df["focus_score"] = scores
        queue_df = queue_df.sort_values(by="focus_score", ascending=False).head(max_rows)
    else:
        queue_df = queue_df.sort_values(
            by=["predicted_topic", "confidence", "dict_score"], ascending=[True, True, True]
        ).head(max_rows)

    out_name = "manual_labeling_queue_focus.csv" if args.mode == "focus" else "manual_labeling_queue.csv"
    out_path = Path("results") / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    queue_df = queue_df.reset_index(drop=True)
    queue_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved labeling queue: {out_path.resolve()}")
    print(f"Mode: {args.mode}  Rows: {len(queue_df)}")


if __name__ == "__main__":
    main()
