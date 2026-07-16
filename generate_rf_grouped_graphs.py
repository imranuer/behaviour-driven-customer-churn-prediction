import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ============================================================
# Random Forest Grouped Bar Graph Generator
# For Chapter 4 Random Forest Hyperparameter Tuning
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
# Load Random Forest experiment results
# ============================================================
rf_file = find_file("rf_experiment_results.csv")
rf_df = pd.read_csv(rf_file)

# Standardize column names
rf_df.columns = rf_df.columns.str.strip().str.lower()

# Convert metrics to percentage if needed
metric_cols = ["accuracy", "precision", "recall", "f1_score"]

for col in metric_cols:
    if col in rf_df.columns:
        rf_df[col] = to_percent(rf_df[col])


# Create output folder
output_folder = Path("chapter4_rf_graphs")
output_folder.mkdir(exist_ok=True)


# ============================================================
# Function to generate grouped bar chart
# ============================================================
def generate_rf_graph(df, x_column, title, file_name):
    if df.empty:
        print(f"No data found for {title}")
        return

    df = df.sort_values(by=x_column).copy()

    labels = df[x_column].astype(str)
    x = np.arange(len(df))
    width = 0.18

    plt.figure(figsize=(12, 7))

    plt.bar(x - 1.5 * width, df["accuracy"], width, label="Accuracy")
    plt.bar(x - 0.5 * width, df["precision"], width, label="Precision")
    plt.bar(x + 0.5 * width, df["recall"], width, label="Recall")
    plt.bar(x + 1.5 * width, df["f1_score"], width, label="F1-score")

    # Add value labels
    metrics = ["accuracy", "precision", "recall", "f1_score"]

    for i, metric in enumerate(metrics):
        offset = (-1.5 + i) * width

        for xi, yi in zip(x, df[metric]):
            plt.text(
                xi + offset,
                yi + 0.8,
                f"{yi:.2f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(x_column)
    plt.ylabel("Performance (%)")
    plt.xticks(x, labels)
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_folder / file_name, dpi=300)
    plt.close()

    print(f"Generated: {file_name}")


# ============================================================
# Random Forest Experiment 1: n_estimators
# ============================================================
rf_exp1 = rf_df[rf_df["phase"] == "n_estimators"].copy()

generate_rf_graph(
    df=rf_exp1,
    x_column="n_estimators",
    title="Random Forest Experiment 1: n_estimators",
    file_name="rf_experiment_1_n_estimators_grouped.png"
)


# ============================================================
# Random Forest Experiment 2: max_depth
# ============================================================
rf_exp2 = rf_df[rf_df["phase"] == "max_depth"].copy()

generate_rf_graph(
    df=rf_exp2,
    x_column="max_depth",
    title="Random Forest Experiment 2: max_depth",
    file_name="rf_experiment_2_max_depth_grouped.png"
)


# ============================================================
# Random Forest Experiment 3: min_samples_split
# ============================================================
rf_exp3 = rf_df[rf_df["phase"] == "min_samples_split"].copy()

generate_rf_graph(
    df=rf_exp3,
    x_column="min_samples_split",
    title="Random Forest Experiment 3: min_samples_split",
    file_name="rf_experiment_3_min_samples_split_grouped.png"
)


print("\nAll Random Forest grouped graphs generated successfully.")
print(f"Check folder: {output_folder.resolve()}")