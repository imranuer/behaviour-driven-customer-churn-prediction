import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ============================================================
# ANN Grouped Bar Graph Generator
# For Chapter 4 ANN Hyperparameter Tuning
# Batch sizes used: 8, 16, 32 only
# ============================================================

def find_file(filename):
    possible_paths = [
        Path(filename),
        Path("clean_experiment_results") / filename,
        Path("experiment_results") / filename,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"{filename} not found. Put it in the same folder as this script "
        f"or inside clean_experiment_results folder."
    )


def to_percent(series):
    """Convert decimal metrics to percentage if needed."""
    if series.max() <= 1:
        return series * 100
    return series


# ============================================================
# Load ANN experiment results
# ============================================================
ann_file = find_file("ann_experiment_results.csv")
ann_df = pd.read_csv(ann_file)

# Standardize column names
ann_df.columns = ann_df.columns.str.strip().str.lower()

# Keep only batch size 8, 16, 32
ann_df = ann_df[ann_df["batch_size"].isin([8, 16, 32])].copy()

# Convert metrics to percentages if needed
metric_cols = ["accuracy", "precision", "recall", "f1_score"]
for col in metric_cols:
    if col in ann_df.columns:
        ann_df[col] = to_percent(ann_df[col])

# Create output folder
output_folder = Path("chapter4_ann_graphs")
output_folder.mkdir(exist_ok=True)


# ============================================================
# Function to generate grouped bar chart for one experiment
# ============================================================
def generate_experiment_graph(validation_split, experiment_title, file_name):
    df = ann_df[ann_df["validation_split"].astype(str) == validation_split].copy()

    if df.empty:
        print(f"No data found for validation split {validation_split}")
        return

    # Sort nicely
    df = df.sort_values(by=["batch_size", "learning_rate"], ascending=[True, False])

    # Create x-axis labels
    df["label"] = df.apply(
        lambda row: f'B{int(row["batch_size"])}\nLR {row["learning_rate"]}',
        axis=1
    )

    x = np.arange(len(df))
    width = 0.18

    plt.figure(figsize=(14, 7))

    plt.bar(x - 1.5 * width, df["accuracy"], width, label="Accuracy")
    plt.bar(x - 0.5 * width, df["precision"], width, label="Precision")
    plt.bar(x + 0.5 * width, df["recall"], width, label="Recall")
    plt.bar(x + 1.5 * width, df["f1_score"], width, label="F1-score")

    # Add value labels
    for i, metric in enumerate(["accuracy", "precision", "recall", "f1_score"]):
        offset = (-1.5 + i) * width
        for xi, yi in zip(x, df[metric]):
            plt.text(xi + offset, yi + 0.8, f"{yi:.2f}", ha="center", va="bottom", fontsize=8)

    plt.title(experiment_title, fontsize=14, fontweight="bold")
    plt.xlabel("Batch Size and Learning Rate")
    plt.ylabel("Performance (%)")
    plt.xticks(x, df["label"])
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_folder / file_name, dpi=300)
    plt.close()

    print(f"Generated: {file_name}")


# ============================================================
# Generate all 3 ANN experiment graphs
# ============================================================
generate_experiment_graph(
    validation_split="90/10",
    experiment_title="ANN Experiment 1: Validation Split 90/10",
    file_name="ann_experiment_1_90_10_grouped.png"
)

generate_experiment_graph(
    validation_split="80/20",
    experiment_title="ANN Experiment 2: Validation Split 80/20",
    file_name="ann_experiment_2_80_20_grouped.png"
)

generate_experiment_graph(
    validation_split="70/30",
    experiment_title="ANN Experiment 3: Validation Split 70/30",
    file_name="ann_experiment_3_70_30_grouped.png"
)

print("\nAll ANN grouped graphs generated successfully.")
print(f"Check folder: {output_folder.resolve()}")