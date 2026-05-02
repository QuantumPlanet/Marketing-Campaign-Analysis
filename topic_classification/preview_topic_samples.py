from pathlib import Path

import pandas as pd

from src.config import LABEL_COLUMN, RANDOM_STATE, TEXT_COLUMN, TOPIC_LABELS
from src.data_preprocessing import load_and_prepare_training_data


def build_preview(samples_per_topic: int = 30) -> pd.DataFrame:
    df = load_and_prepare_training_data()
    rows = []
    for topic in TOPIC_LABELS:
        topic_df = df[df[LABEL_COLUMN] == topic]
        if topic_df.empty:
            continue
        sample_df = topic_df.sample(n=min(samples_per_topic, len(topic_df)), random_state=RANDOM_STATE)
        for _, row in sample_df.iterrows():
            rows.append({"topic": topic, "text": row[TEXT_COLUMN]})
    return pd.DataFrame(rows)


def print_preview(preview_df: pd.DataFrame) -> None:
    print("=" * 90)
    print("TOPIC SAMPLE PREVIEW (30 texts per topic)")
    print("=" * 90)
    for topic, group in preview_df.groupby("topic", sort=False):
        print(f"\n[{topic}]")
        for idx, text in enumerate(group["text"].tolist(), start=1):
            clean_line = " ".join(str(text).split())
            safe_line = clean_line.encode("ascii", errors="ignore").decode("ascii")
            print(f"{idx:2d}. {safe_line[:180]}")


def main() -> None:
    preview_df = build_preview(samples_per_topic=30)
    output_path = Path("results/topic_preview_30_per_class.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print_preview(preview_df)
    print(f"\nSaved preview file: {output_path.resolve()}")


if __name__ == "__main__":
    main()
