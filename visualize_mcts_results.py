
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Your existing MCTS history file
HISTORY_FILE = (
    BASE_DIR
    / "mcts"
    / "outputs"
    / "search_results"
    / "mcts_history.csv"
)

# Output folder inside your project
OUTPUT_DIR = BASE_DIR / "final_research_outputs" / "mcts_visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nLoading MCTS experiment results...")

# ============================================================
# 2. LOAD MCTS HISTORY
# ============================================================

if not HISTORY_FILE.exists():
    raise FileNotFoundError(
        f"MCTS history file not found: {HISTORY_FILE}"
    )

df = pd.read_csv(HISTORY_FILE)

# Check required columns
required_columns = [
    "evaluation_number",
    "macro_f1",
    "runtime_seconds"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required column: {column}\n"
            f"Available columns: {list(df.columns)}"
        )

df = df.sort_values("evaluation_number").reset_index(drop=True)

# Calculate best score found up to each evaluation
df["best_so_far"] = df["macro_f1"].cummax()

print("\nMCTS Results Loaded")
print(df[required_columns].to_string(index=False))

# ============================================================
# 3. GRAPH 1: MCTS SEARCH PROGRESS
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["evaluation_number"],
    df["macro_f1"],
    marker="o",
    linewidth=1.8,
    label="Individual Configuration Macro F1"
)

plt.plot(
    df["evaluation_number"],
    df["best_so_far"],
    marker="s",
    linestyle="--",
    linewidth=2,
    label="Best-so-far Macro F1"
)

best_score = df["macro_f1"].max()

plt.axhline(
    y=best_score,
    linestyle=":",
    label=f"Best Macro F1 = {best_score:.4f}"
)

plt.xlabel("MCTS Evaluation Number")
plt.ylabel("Development Macro F1")

plt.title(
    "MCTS Search Progress Across 20 Evaluated Configurations"
)

plt.xticks(df["evaluation_number"])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

search_graph = OUTPUT_DIR / "mcts_search_progress.png"

plt.savefig(
    search_graph,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"\nSaved: {search_graph}")

# ============================================================
# 4. GRAPH 2: RUNTIME PER CONFIGURATION
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    df["evaluation_number"],
    df["runtime_seconds"] / 60
)

plt.xlabel("MCTS Evaluation Number")
plt.ylabel("Runtime (minutes)")

plt.title(
    "Runtime per MCTS Configuration Evaluation"
)

plt.xticks(df["evaluation_number"])
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

runtime_graph = OUTPUT_DIR / "mcts_configuration_runtime.png"

plt.savefig(
    runtime_graph,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"Saved: {runtime_graph}")

# ============================================================
# 5. GENERATE EXPERIMENT SUMMARY
# ============================================================

best_row = df.loc[df["macro_f1"].idxmax()]

summary = pd.DataFrame({
    "Metric": [
        "Number of evaluated configurations",
        "Best development Macro F1",
        "Best configuration evaluation number",
        "Mean development Macro F1",
        "Minimum development Macro F1",
        "Maximum development Macro F1",
        "Total evaluation runtime (hours)",
        "Mean runtime per evaluation (minutes)"
    ],

    "Value": [
        len(df),
        best_score,
        int(best_row["evaluation_number"]),
        df["macro_f1"].mean(),
        df["macro_f1"].min(),
        df["macro_f1"].max(),
        df["runtime_seconds"].sum() / 3600,
        df["runtime_seconds"].mean() / 60
    ]
})

summary_file = OUTPUT_DIR / "mcts_20_configuration_summary.csv"

summary.to_csv(summary_file, index=False)

print("\nMCTS EXPERIMENT SUMMARY")
print("=" * 60)
print(summary.to_string(index=False))

print("\nSaved:", summary_file)

# ============================================================
# 6. FINAL STATUS
# ============================================================

print("\n" + "=" * 60)
print("MCTS VISUALIZATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nAll outputs saved inside:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("1. mcts_search_progress.png")
print("2. mcts_configuration_runtime.png")
print("3. mcts_20_configuration_summary.csv")
