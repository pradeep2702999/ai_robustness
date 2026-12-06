import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(r"C:\Users\prade\ai_robust")

INPUT_FILE = BASE_DIR / "master_dinov2_results.csv"

OUTPUT_TRANSFORMATION = BASE_DIR / "transformation_summary.csv"
OUTPUT_STRENGTH = BASE_DIR / "strength_summary.csv"
OUTPUT_LOWEST = BASE_DIR / "lowest_10_pairs.csv"
OUTPUT_HIGHEST = BASE_DIR / "highest_10_pairs.csv"
OUTPUT_IMAGE_IMPACT = BASE_DIR / "image_impact_summary.csv"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading results...")

df = pd.read_csv(INPUT_FILE)

print(f"Total rows: {len(df)}")
print()

print("Columns:")
print(df.columns.tolist())
print()

# Make sure similarity is numeric
df["similarity"] = pd.to_numeric(df["similarity"], errors="coerce")

print("Missing similarity values:", df["similarity"].isna().sum())
print()


# --------------------------------------------------
# 1. OVERALL STATISTICS
# --------------------------------------------------

print("=" * 60)
print("1. OVERALL STATISTICS")
print("=" * 60)

overall = {
    "Number of comparisons": len(df),
    "Number of unique images": df["image_id"].nunique(),
    "Number of transformation conditions": df["condition"].nunique(),
    "Mean similarity": df["similarity"].mean(),
    "Median similarity": df["similarity"].median(),
    "Standard deviation": df["similarity"].std(),
    "Minimum similarity": df["similarity"].min(),
    "Maximum similarity": df["similarity"].max(),
}

for key, value in overall.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

print()


# --------------------------------------------------
# 2. TRANSFORMATION-WISE SUMMARY
# --------------------------------------------------

print("=" * 60)
print("2. TRANSFORMATION-WISE SUMMARY")
print("=" * 60)

transformation_summary = (
    df.groupby(["transformation", "strength"])
    ["similarity"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max"
    )
    .reset_index()
)

# Sort by mean similarity
transformation_summary = transformation_summary.sort_values(
    "mean", ascending=False
)

print(transformation_summary.to_string(index=False))

print()

transformation_summary.to_csv(
    OUTPUT_TRANSFORMATION,
    index=False
)

print(f"Saved: {OUTPUT_TRANSFORMATION}")
print()


# --------------------------------------------------
# 3. STRENGTH-WISE SUMMARY
# --------------------------------------------------

print("=" * 60)
print("3. STRENGTH-WISE SUMMARY")
print("=" * 60)

strength_summary = (
    df.groupby("strength")
    ["similarity"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max"
    )
    .reset_index()
)

strength_summary = strength_summary.sort_values(
    "mean", ascending=False
)

print(strength_summary.to_string(index=False))

print()

strength_summary.to_csv(
    OUTPUT_STRENGTH,
    index=False
)

print(f"Saved: {OUTPUT_STRENGTH}")
print()


# --------------------------------------------------
# 4. LOWEST 10 SIMILARITY PAIRS
# --------------------------------------------------

print("=" * 60)
print("4. 10 MOST AFFECTED PAIRS")
print("=" * 60)

lowest_10 = (
    df.sort_values("similarity", ascending=True)
    .head(10)
)

print(
    lowest_10[
        [
            "image_id",
            "transformation",
            "strength",
            "similarity",
            "transformed_file"
        ]
    ].to_string(index=False)
)

lowest_10.to_csv(
    OUTPUT_LOWEST,
    index=False
)

print()
print(f"Saved: {OUTPUT_LOWEST}")
print()


# --------------------------------------------------
# 5. HIGHEST 10 SIMILARITY PAIRS
# --------------------------------------------------

print("=" * 60)
print("5. 10 MOST ROBUST PAIRS")
print("=" * 60)

highest_10 = (
    df.sort_values("similarity", ascending=False)
    .head(10)
)

print(
    highest_10[
        [
            "image_id",
            "transformation",
            "strength",
            "similarity",
            "transformed_file"
        ]
    ].to_string(index=False)
)

highest_10.to_csv(
    OUTPUT_HIGHEST,
    index=False
)

print()
print(f"Saved: {OUTPUT_HIGHEST}")
print()


# --------------------------------------------------
# 6. PER-IMAGE IMPACT
# --------------------------------------------------

print("=" * 60)
print("6. PER-IMAGE IMPACT")
print("=" * 60)

image_impact = (
    df.groupby("image_id")["similarity"]
    .agg(
        mean_similarity="mean",
        median_similarity="median",
        minimum_similarity="min",
        maximum_similarity="max",
        std_similarity="std",
        number_of_transformations="count"
    )
    .reset_index()
)

# Lowest mean = images most affected overall
image_impact = image_impact.sort_values(
    "mean_similarity",
    ascending=True
)

print("\n10 images most affected overall:")
print(
    image_impact.head(10).to_string(index=False)
)

print("\n10 images most robust overall:")
print(
    image_impact.tail(10)
    .sort_values("mean_similarity", ascending=False)
    .to_string(index=False)
)

image_impact.to_csv(
    OUTPUT_IMAGE_IMPACT,
    index=False
)

print()
print(f"Saved: {OUTPUT_IMAGE_IMPACT}")
print()


# --------------------------------------------------
# 7. SIMILARITY DISTRIBUTION
# --------------------------------------------------

print("=" * 60)
print("7. SIMILARITY DISTRIBUTION")
print("=" * 60)

bins = [-1, 0, 0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 0.95, 1.0]

labels = [
    "<0",
    "0-0.1",
    "0.1-0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.7",
    "0.7-0.8",
    "0.8-0.9",
    "0.9-0.95",
    "0.95-1.0"
]

distribution = pd.cut(
    df["similarity"],
    bins=bins,
    labels=labels,
    include_lowest=True
).value_counts(sort=False)

distribution_percentage = (
    distribution / len(df) * 100
)

print(
    pd.DataFrame({
        "count": distribution,
        "percentage": distribution_percentage.round(2)
    })
)

print()


# --------------------------------------------------
# FINISHED
# --------------------------------------------------

print("=" * 60)
print("TASK 6 ANALYSIS COMPLETE")
print("=" * 60)

print("\nGenerated files:")
print("1.", OUTPUT_TRANSFORMATION)
print("2.", OUTPUT_STRENGTH)
print("3.", OUTPUT_LOWEST)
print("4.", OUTPUT_HIGHEST)
print("5.", OUTPUT_IMAGE_IMPACT)