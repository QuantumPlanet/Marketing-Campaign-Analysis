from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = ROOT / "results" / "figures"


def plot_label_distribution() -> Path:
    label_path = RESULTS_DIR / "label_distribution.csv"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing file: {label_path}. Run training first.")

    df = pd.read_csv(label_path).sort_values("count", ascending=False)
    plt.figure(figsize=(11, 6))
    sns.barplot(data=df, x="count", y="label", hue="label", palette="Blues_d", legend=False)
    plt.title("Topic Label Distribution")
    plt.xlabel("Count")
    plt.ylabel("Topic")
    plt.tight_layout()

    output_path = OUTPUT_DIR / "label_distribution.png"
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_topic_share_pie() -> Path:
    label_path = RESULTS_DIR / "label_distribution.csv"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing file: {label_path}. Run training first.")

    df = pd.read_csv(label_path).sort_values("count", ascending=False)
    plt.figure(figsize=(9, 9))
    plt.pie(
        df["count"],
        labels=df["label"],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.8,
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    plt.title("Topic Share of All Themes")
    plt.tight_layout()

    output_path = OUTPUT_DIR / "topic_share_pie.png"
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path


def plot_model_benchmark() -> Path:
    benchmark_path = RESULTS_DIR / "model_benchmark.csv"
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Missing file: {benchmark_path}. Run training first.")

    df = pd.read_csv(benchmark_path)
    metric_cols = ["accuracy", "macro_f1", "weighted_f1"]
    melt_df = df.melt(id_vars=["model_name"], value_vars=metric_cols, var_name="metric", value_name="score")

    plt.figure(figsize=(10, 6))
    sns.barplot(data=melt_df, x="model_name", y="score", hue="metric")
    plt.title("Model Benchmark Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1.0)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "model_benchmark.png"
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    label_fig = plot_label_distribution()
    pie_fig = plot_topic_share_pie()
    benchmark_fig = plot_model_benchmark()
    print("Saved figures:")
    print(f"- {label_fig}")
    print(f"- {pie_fig}")
    print(f"- {benchmark_fig}")


if __name__ == "__main__":
    sns.set_theme(style="whitegrid")
    main()
