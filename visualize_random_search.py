"""
Visualize Random Search experiment results.

Input:
    mcts/outputs/search_results/random_search_results.json

Output:
    final_research_outputs/random_search/search_visualizations/

Generated:
    1. random_search_progress.png
    2. random_search_runtime.png
    3. random_search_configuration_summary.csv
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent

RESULTS_FILE = (
    PROJECT_DIR
    / "mcts"
    / "outputs"
    / "search_results"
    / "random_search_results.json"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "final_research_outputs"
    / "random_search"
    / "search_visualizations"
)


# =========================================================
# 2. LOAD RANDOM SEARCH RESULTS
# =========================================================

def load_results():

    if not RESULTS_FILE.exists():

        raise FileNotFoundError(
            f"Random Search results not found:\n{RESULTS_FILE}"
        )

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    history = data.get("history", [])

    if not history:

        raise ValueError(
            "No evaluation history found in JSON."
        )

    df = pd.DataFrame(history)

    required_columns = [
        "evaluation_number",
        "macro_f1",
        "configuration_id",
        "configuration"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Missing required column: {column}"
            )

    df = df.sort_values(
        "evaluation_number"
    ).reset_index(drop=True)

    print("\nRandom Search results loaded.")
    print("Number of evaluations:", len(df))

    return data, df


# =========================================================
# 3. CREATE OUTPUT DIRECTORY
# =========================================================

def create_output_directory():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# 4. GENERATE SEARCH PROGRESS GRAPH
# =========================================================

def generate_progress_graph(df):

    print("\nGenerating Random Search progress graph...")

    df["best_so_far"] = df["macro_f1"].cummax()

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["evaluation_number"],
        df["macro_f1"],
        marker="o",
        linestyle="--",
        label="Individual evaluation"
    )

    plt.plot(
        df["evaluation_number"],
        df["best_so_far"],
        marker="s",
        linestyle="-",
        label="Best Macro F1 so far"
    )

    plt.xlabel("Evaluation Number")

    plt.ylabel("Development Macro F1")

    plt.title(
        "Random Search: Development Macro F1 Progress"
    )

    plt.xticks(
        df["evaluation_number"]
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "random_search_progress.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# =========================================================
# 5. GENERATE RUNTIME GRAPH
# =========================================================

def generate_runtime_graph(df):

    print("\nGenerating Random Search runtime graph...")

    if "details" not in df.columns:

        print(
            "Runtime details not available. "
            "Skipping runtime graph."
        )

        return

    runtime_values = []

    for details in df["details"]:

        if isinstance(details, dict):

            runtime_values.append(
                details.get("runtime_seconds", None)
            )

        else:

            runtime_values.append(None)

    runtime_df = df.copy()

    runtime_df["runtime_seconds"] = runtime_values

    runtime_df = runtime_df.dropna(
        subset=["runtime_seconds"]
    )

    if runtime_df.empty:

        print("No runtime values available.")

        return

    plt.figure(figsize=(10, 6))

    plt.bar(
        runtime_df["evaluation_number"],
        runtime_df["runtime_seconds"] / 60
    )

    plt.xlabel("Evaluation Number")

    plt.ylabel("Runtime (minutes)")

    plt.title(
        "Random Search: Runtime per Configuration"
    )

    plt.xticks(
        runtime_df["evaluation_number"]
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "random_search_runtime.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# =========================================================
# 6. EXPORT CONFIGURATION SUMMARY
# =========================================================

def export_configuration_summary(df):

    print("\nExporting configuration summary...")

    records = []

    for _, row in df.iterrows():

        configuration = row["configuration"]

        details = row.get("details", {})

        runtime = None

        if isinstance(details, dict):

            runtime = details.get(
                "runtime_seconds"
            )

        record = {

            "evaluation_number":
                row["evaluation_number"],

            "configuration_id":
                row["configuration_id"],

            "development_macro_f1":
                row["macro_f1"],

            "runtime_seconds":
                runtime

        }

        record.update(configuration)

        records.append(record)

    summary_df = pd.DataFrame(records)

    output_path = (
        OUTPUT_DIR
        / "random_search_configuration_summary.csv"
    )

    summary_df.to_csv(
        output_path,
        index=False
    )

    print("Saved:", output_path)


# =========================================================
# 7. PRINT BEST RANDOM SEARCH RESULT
# =========================================================

def print_best_result(data):

    best_result = data["best_result"]

    print("\n" + "=" * 55)
    print("RANDOM SEARCH BEST RESULT")
    print("=" * 55)

    print(
        "Best Evaluation:",
        best_result["evaluation_number"]
    )

    print(
        "Configuration ID:",
        best_result["configuration_id"]
    )

    print(
        "Development Macro F1:",
        f"{best_result['macro_f1']:.6f}"
    )

    print("\nBest Configuration:")

    for parameter, value in (
        best_result["configuration"].items()
    ):

        print(
            f"{parameter:25}: {value}"
        )

    print("=" * 55)


# =========================================================
# 8. MAIN
# =========================================================

def main():

    print("\n" + "=" * 55)

    print("RANDOM SEARCH VISUALIZATION")

    print("=" * 55)

    create_output_directory()

    data, df = load_results()

    generate_progress_graph(df)

    generate_runtime_graph(df)

    export_configuration_summary(df)

    print_best_result(data)

    print("\nVisualization completed.")

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":

    main()