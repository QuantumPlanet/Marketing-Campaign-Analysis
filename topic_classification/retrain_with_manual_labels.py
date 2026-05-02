import argparse
from pathlib import Path

import pandas as pd

from src.config import LABEL_COLUMN, TEXT_COLUMN, TOPIC_LABELS
from src.data_preprocessing import clean_text, load_and_prepare_training_data
from src.model_comparison import train_compare_and_save_best_from_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain with human labels from a labeling-queue CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/manual_labeling_queue.csv"),
        help="Path to CSV with columns text, human_label (from generate_manual_labeling_queue.py)",
    )
    args = parser.parse_args()
    manual_path = args.input
    if not manual_path.exists():
        raise FileNotFoundError(
            f"Missing file: {manual_path}. Run generate_manual_labeling_queue.py first, "
            "or pass --input results/manual_labeling_queue_focus.csv"
        )

    base_df = load_and_prepare_training_data()
    manual_df = pd.read_csv(manual_path)
    if "human_label" not in manual_df.columns:
        raise ValueError("manual_labeling_queue.csv must contain a 'human_label' column.")

    reviewed_df = manual_df[manual_df["human_label"].astype(str).str.strip() != ""].copy()
    reviewed_df["human_label"] = reviewed_df["human_label"].astype(str).str.strip()
    reviewed_df = reviewed_df[reviewed_df["human_label"].isin(TOPIC_LABELS)]
    if reviewed_df.empty:
        raise ValueError("No valid human labels found. Fill the 'human_label' column before retraining.")

    reviewed_df["clean_text"] = reviewed_df["text"].astype(str).apply(clean_text)
    human_labeled = reviewed_df.rename(columns={"text": TEXT_COLUMN, "human_label": LABEL_COLUMN})[
        [TEXT_COLUMN, "clean_text", LABEL_COLUMN]
    ]

    # Up-weight human labels by duplication for better supervision impact.
    boosted_human = pd.concat([human_labeled] * 3, ignore_index=True)
    train_df = pd.concat([base_df, boosted_human], ignore_index=True)

    metrics_df = train_compare_and_save_best_from_dataframe(
        train_df,
        metadata_extra={
            "manual_label_rows": int(len(human_labeled)),
            "manual_boost_factor": 3,
            "training_mode": "weak_plus_human",
            "manual_label_source": str(manual_path.resolve()),
        },
    )

    out_path = Path("results/model_benchmark_with_manual.csv")
    metrics_df.to_csv(out_path, index=False)
    print(f"Saved benchmark: {out_path.resolve()}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
