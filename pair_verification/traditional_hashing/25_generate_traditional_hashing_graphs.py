"""
25_generate_traditional_hashing_graphs.py

Generate four publication-ready graphs from the CSV files created by
24_transformation_analysis.py.

Expected folder structure:
traditional_hashing/
    25_generate_traditional_hashing_graphs.py
    results/
        transformation_original_vs_transformed.csv
        transformation_transformed_pairs.csv
        transformation_pair_composition_metrics.csv

Run:
    python 25_generate_traditional_hashing_graphs.py

Dependencies:
    pandas, matplotlib, numpy
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "graphs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_FILE = RESULTS_DIR / "transformation_original_vs_transformed.csv"
TRANSFORMED_FILE = RESULTS_DIR / "transformation_transformed_pairs.csv"
COMPOSITION_FILE = RESULTS_DIR / "transformation_pair_composition_metrics.csv"

ALGORITHMS = ["phash", "dhash", "mhash"]
ALGORITHM_LABELS = {
    "phash": "pHash",
    "dhash": "dHash",
    "mhash": "mHash",
}


# ---------------------------------------------------------------------
# VALIDATION AND HELPERS
# ---------------------------------------------------------------------
def require_columns(df, columns, filename):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def save_plot(filename):
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


def pair_parts(pair_name):
    parts = [part.strip() for part in str(pair_name).split(" | ", maxsplit=1)]
    if len(parts) != 2:
        raise ValueError(
            f"Unexpected transformation_pair value: {pair_name!r}. "
            "Expected format 'transformation A | transformation B'."
        )
    return parts[0], parts[1]


def make_symmetric_matrix(series):
    """Convert a Series indexed by 'A | B' into a symmetric A-by-B matrix."""
    labels = set()
    parsed = {}

    for pair_name, value in series.items():
        first, second = pair_parts(pair_name)
        labels.update([first, second])
        parsed[(first, second)] = value
        parsed[(second, first)] = value

    labels = sorted(labels, key=str.lower)
    matrix = pd.DataFrame(np.nan, index=labels, columns=labels, dtype=float)

    for (first, second), value in parsed.items():
        matrix.loc[first, second] = value

    return matrix


# ---------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------
for file_path in [ORIGINAL_FILE, TRANSFORMED_FILE, COMPOSITION_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Cannot find {file_path}\n"
            "Place this script in the traditional_hashing folder and make "
            "sure the three CSV files are inside its results folder."
        )

original = pd.read_csv(ORIGINAL_FILE)
transformed = pd.read_csv(TRANSFORMED_FILE)
composition = pd.read_csv(COMPOSITION_FILE)

require_columns(
    original,
    ["transformation", "algorithm", "mean_similarity", "false_rejection_rate"],
    ORIGINAL_FILE.name,
)
require_columns(
    transformed,
    ["transformation_pair", "algorithm", "mean_similarity", "false_rejection_rate"],
    TRANSFORMED_FILE.name,
)
require_columns(
    composition,
    ["transformation_pair", "algorithm", "f1", "positive_count", "negative_count"],
    COMPOSITION_FILE.name,
)

for df, filename in [
    (original, ORIGINAL_FILE.name),
    (transformed, TRANSFORMED_FILE.name),
    (composition, COMPOSITION_FILE.name),
]:
    df["algorithm"] = df["algorithm"].astype(str).str.lower()
    unknown = sorted(set(df["algorithm"]) - set(ALGORITHMS))
    if unknown:
        raise ValueError(f"Unexpected algorithm names in {filename}: {unknown}")

print("Loaded transformation analysis CSV files.")
print(f"Original-vs-transformed rows: {len(original)}")
print(f"Transformed-vs-transformed rows: {len(transformed)}")
print(f"Composition-metric rows: {len(composition)}")


# ---------------------------------------------------------------------
# GRAPH 1: FALSE REJECTION RATE BY TRANSFORMATION
# ---------------------------------------------------------------------
frr_table = original.pivot(
    index="transformation",
    columns="algorithm",
    values="false_rejection_rate",
).reindex(columns=ALGORITHMS)

# Sort transformations by average FRR across the three algorithms.
frr_table["average"] = frr_table.mean(axis=1)
frr_table = frr_table.sort_values("average", ascending=False).drop(columns="average")

ax = frr_table.rename(columns=ALGORITHM_LABELS).plot(
    kind="bar",
    figsize=(15, 7),
    width=0.82,
)
ax.set_title("False Rejection Rate: Original vs AI-Transformed Images")
ax.set_xlabel("AI transformation")
ax.set_ylabel("False rejection rate")
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.tick_params(axis="x", rotation=55)
ax.legend(title="Hash algorithm")
ax.grid(axis="y", alpha=0.25)
save_plot("01_original_vs_transformed_frr.png")


# ---------------------------------------------------------------------
# GRAPH 2: MEAN SIMILARITY BY TRANSFORMATION
# ---------------------------------------------------------------------
similarity_table = original.pivot(
    index="transformation",
    columns="algorithm",
    values="mean_similarity",
).reindex(columns=ALGORITHMS)

similarity_table["average"] = similarity_table.mean(axis=1)
similarity_table = similarity_table.sort_values(
    "average", ascending=True
).drop(columns="average")

ax = similarity_table.rename(columns=ALGORITHM_LABELS).plot(
    kind="bar",
    figsize=(15, 7),
    width=0.82,
)
ax.set_title("Mean Hash Similarity: Original vs AI-Transformed Images")
ax.set_xlabel("AI transformation")
ax.set_ylabel("Mean similarity (0–1)")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=55)
ax.legend(title="Hash algorithm")
ax.grid(axis="y", alpha=0.25)
save_plot("02_original_vs_transformed_mean_similarity.png")


# ---------------------------------------------------------------------
# GRAPH 3: TRANSFORMED-VS-TRANSFORMED FALSE REJECTION HEATMAP
# ---------------------------------------------------------------------
# Average FRR across pHash, dHash and mHash for each transformation pair.
mean_pair_frr = transformed.groupby("transformation_pair")[
    "false_rejection_rate"
].mean()

frr_matrix = make_symmetric_matrix(mean_pair_frr)

fig, ax = plt.subplots(figsize=(14, 11))
image = ax.imshow(frr_matrix.values, aspect="auto", vmin=0, vmax=1)
ax.set_title(
    "Transformed-vs-Transformed False Rejection Rate\n"
    "Mean across pHash, dHash and mHash"
)
ax.set_xlabel("Transformation")
ax.set_ylabel("Transformation")
ax.set_xticks(range(len(frr_matrix.columns)))
ax.set_xticklabels(frr_matrix.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(frr_matrix.index)))
ax.set_yticklabels(frr_matrix.index, fontsize=8)
fig.colorbar(image, ax=ax, label="Mean false rejection rate")
save_plot("03_transformed_pair_frr_heatmap.png")


# ---------------------------------------------------------------------
# GRAPH 4: F1-SCORE BY TRANSFORMATION COMBINATION
# ---------------------------------------------------------------------
# Exclude groups that contain only one class; such groups cannot provide
# a meaningful full verification F1 comparison.
valid_composition = composition[
    (composition["positive_count"] > 0)
    & (composition["negative_count"] > 0)
].copy()

mean_pair_f1 = valid_composition.groupby("transformation_pair")["f1"].mean()
f1_matrix = make_symmetric_matrix(mean_pair_f1)

fig, ax = plt.subplots(figsize=(14, 11))
image = ax.imshow(f1_matrix.values, aspect="auto", vmin=0, vmax=1)
ax.set_title(
    "Verification F1 by Transformation Combination\n"
    "Mean across hash algorithms; blank cells have no valid two-class result"
)
ax.set_xlabel("Transformation")
ax.set_ylabel("Transformation")
ax.set_xticks(range(len(f1_matrix.columns)))
ax.set_xticklabels(f1_matrix.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(f1_matrix.index)))
ax.set_yticklabels(f1_matrix.index, fontsize=8)
fig.colorbar(image, ax=ax, label="Mean F1-score")
save_plot("04_transformation_composition_f1_heatmap.png")


# ---------------------------------------------------------------------
# PRINT SUMMARY STATISTICS AND SAVE NOTES
# ---------------------------------------------------------------------
notes_path = OUTPUT_DIR / "graph_notes.txt"

with open(notes_path, "w", encoding="utf-8") as file:
    file.write("TRADITIONAL PERCEPTUAL HASHING — GRAPH NOTES\n")
    file.write("=" * 55 + "\n\n")
    file.write("All plots use the uploaded/generated test-set CSV results.\n")
    file.write("The first two graphs use original-vs-transformed positive pairs.\n")
    file.write(
        "The third graph averages transformed-vs-transformed false rejection "
        "rates across the three hash algorithms.\n"
    )
    file.write(
        "The fourth graph averages F1 across algorithms for each transformation "
        "combination. Groups without both labels are excluded.\n\n"
    )

    file.write("Mean original-vs-transformed FRR by algorithm:\n")
    file.write(
        original.groupby("algorithm")["false_rejection_rate"]
        .mean()
        .reindex(ALGORITHMS)
        .to_string()
    )
    file.write("\n\nMean transformed-vs-transformed FRR by algorithm:\n")
    file.write(
        transformed.groupby("algorithm")["false_rejection_rate"]
        .mean()
        .reindex(ALGORITHMS)
        .to_string()
    )
    file.write("\n\n")

    hardest = (
        original.groupby("transformation")["false_rejection_rate"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    file.write("Five highest average original-vs-transformed FRR transformations:\n")
    file.write(hardest.to_string())
    file.write("\n")

print("\nAverage false rejection rate — original vs transformed:")
print(
    original.groupby("algorithm")["false_rejection_rate"]
    .mean()
    .reindex(ALGORITHMS)
    .to_string()
)

print("\nAverage false rejection rate — transformed vs transformed:")
print(
    transformed.groupby("algorithm")["false_rejection_rate"]
    .mean()
    .reindex(ALGORITHMS)
    .to_string()
)

print("\nAll graphs generated successfully.")
print(f"Output folder: {OUTPUT_DIR}")
print(f"Notes: {notes_path}")
