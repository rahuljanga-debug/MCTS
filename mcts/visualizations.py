"""
Generate evaluation visualizations from saved experimental results.
"""

import json

from pathlib import Path

import matplotlib.pyplot as plt

import pandas as pd


OUTPUT_DIR = Path("final_research_outputs")

EVALUATION_DIR = OUTPUT_DIR / "evaluation"

VISUAL_DIR = OUTPUT_DIR / "visualizations"

VISUAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def load_metrics():

    path = EVALUATION_DIR / "evaluation_metrics.json"

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def plot_dev_vs_test():

    results = load_metrics()

    dev = results["development_metrics"]

    test = results["test_metrics"]

    metrics = [
        "macro_f1",
        "micro_f1",
        "macro_precision",
        "macro_recall"
    ]

    dev_values = [
        dev[metric] for metric in metrics
    ]

    test_values = [
        test[metric] for metric in metrics
    ]

    x = range(len(metrics))

    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        [i - width / 2 for i in x],
        dev_values,
        width,
        label="Development"
    )

    plt.bar(
        [i + width / 2 for i in x],
        test_values,
        width,
        label="Test"
    )

    plt.xticks(
        list(x),
        metrics,
        rotation=15
    )

    plt.ylabel("Score")

    plt.title(
        "Development and Test Performance"
    )

    plt.ylim(0, 1)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "development_vs_test.png",
        dpi=300
    )

    plt.close()


def plot_per_genre():

    report_path = (
        EVALUATION_DIR /
        "test_classification_report.csv"
    )

    df = pd.read_csv(report_path, index_col=0)

    # Remove aggregate metric rows.
    aggregate_rows = [
        "micro avg",
        "macro avg",
        "weighted avg",
        "samples avg"
    ]

    df = df.drop(
        labels=[
            row for row in aggregate_rows
            if row in df.index
        ],
        errors="ignore"
    )

    df = df[
        pd.to_numeric(
            df["f1-score"],
            errors="coerce"
        ).notna()
    ]

    df = df.sort_values(
        "f1-score",
        ascending=False
    )

    plt.figure(figsize=(12, 7))

    plt.bar(
        df.index,
        df["f1-score"]
    )

    plt.xticks(
        rotation=70,
        ha="right"
    )

    plt.ylabel("F1 Score")

    plt.title(
        "Per-Genre Test F1 Scores"
    )

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "per_genre_test_f1.png",
        dpi=300
    )

    plt.close()


if __name__ == "__main__":

    plot_dev_vs_test()

    plot_per_genre()

    print("All evaluation visualizations generated.")