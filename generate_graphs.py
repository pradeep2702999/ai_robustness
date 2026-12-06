import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\prade\ai_robust"

INPUT_CSV = os.path.join(BASE_DIR, "master_dinov2_results.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "analysis_graphs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_CSV)

print("Loaded:", len(df), "rows")
print("Columns:", list(df.columns))

# Make sure similarity is numeric
df["similarity"] = pd.to_numeric(df["similarity"], errors="coerce")

# ============================================================
# ORDERING
# ============================================================

condition_order = [
    "AIDeblurring_mild",
    "AIDeblurring_medium",
    "AIDeblurring_strong",

    "AIDenoising_sigma15",
    "AIDenoising_sigma25",
    "AIDenoising_sigma50",

    "AIInpainting_mild",
    "AIInpainting_medium",
    "AIInpainting_strong",

    "AIOutpainting_mild",
    "AIOutpainting_medium",
    "AIOutpainting_strong",

    "AI_SuperResolution_mild",
    "AI_SuperResolution_medium",
    "AI_SuperResolution_strong",

    "DiffusionImg2Img_0.2",
    "DiffusionImg2Img_0.4",
    "DiffusionImg2Img_0.6",
]

# ============================================================
# 1. TRANSFORMATION ROBUSTNESS BAR CHART
# ============================================================

summary = (
    df.groupby(["transformation", "condition"], as_index=False)
      .agg(
          mean_similarity=("similarity", "mean"),
          std_similarity=("similarity", "std")
      )
)

# Keep desired order
condition_rank = {x: i for i, x in enumerate(condition_order)}
summary["rank"] = summary["condition"].map(condition_rank)
summary = summary.sort_values("rank")

plt.figure(figsize=(14, 7))

bars = plt.bar(
    range(len(summary)),
    summary["mean_similarity"],
    yerr=summary["std_similarity"],
    capsize=3
)

plt.xticks(
    range(len(summary)),
    summary["condition"],
    rotation=60,
    ha="right"
)

plt.ylabel("Mean Cosine Similarity")
plt.xlabel("Transformation Condition")
plt.title("DINOv2 Robustness Across AI Transformations")

plt.ylim(-0.1, 1.05)
plt.grid(axis="y", alpha=0.25)

# Add mean values above bars
for i, value in enumerate(summary["mean_similarity"]):
    plt.text(
        i,
        value + 0.015,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=8,
        rotation=90
    )

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "01_transformation_robustness.png"
)

plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", path)


# ============================================================
# 2. SEVERITY CURVES
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# ------------------------------------------------------------
# Deblurring
# ------------------------------------------------------------

ax = axes[0, 0]

deb = (
    df[df["transformation"] == "AIDeblurring"]
    .groupby("strength")["similarity"]
    .agg(["mean", "std"])
)

order = ["mild", "medium", "strong"]
deb = deb.reindex(order)

x = np.arange(len(deb))

ax.errorbar(
    x,
    deb["mean"],
    yerr=deb["std"],
    marker="o",
    capsize=4
)

ax.set_xticks(x)
ax.set_xticklabels(order)
ax.set_title("AI Deblurring")
ax.set_ylabel("Mean Cosine Similarity")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.25)


# ------------------------------------------------------------
# Denoising
# ------------------------------------------------------------

ax = axes[0, 1]

den = (
    df[df["transformation"] == "AIDenoising"]
    .groupby("strength")["similarity"]
    .agg(["mean", "std"])
)

den_order = ["sigma15", "sigma25", "sigma50"]
den = den.reindex(den_order)

sigma_values = [15, 25, 50]

ax.errorbar(
    sigma_values,
    den["mean"],
    yerr=den["std"],
    marker="o",
    capsize=4
)

ax.set_xticks(sigma_values)
ax.set_title("AI Denoising")
ax.set_xlabel("Noise Sigma")
ax.set_ylabel("Mean Cosine Similarity")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.25)


# ------------------------------------------------------------
# Inpainting
# ------------------------------------------------------------

ax = axes[0, 2]

inp = (
    df[df["transformation"] == "AIInpainting"]
    .groupby("strength")["similarity"]
    .agg(["mean", "std"])
)

inp = inp.reindex(["mild", "medium", "strong"])

x = np.arange(len(inp))

ax.errorbar(
    x,
    inp["mean"],
    yerr=inp["std"],
    marker="o",
    capsize=4
)

ax.set_xticks(x)
ax.set_xticklabels(["mild", "medium", "strong"])
ax.set_title("AI Inpainting")
ax.set_ylabel("Mean Cosine Similarity")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.25)


# ------------------------------------------------------------
# Outpainting
# ------------------------------------------------------------

ax = axes[1, 0]

out = (
    df[df["transformation"] == "AIOutpainting"]
    .groupby("strength")["similarity"]
    .agg(["mean", "std"])
)

out = out.reindex(["mild", "medium", "strong"])

x = np.arange(len(out))

ax.errorbar(
    x,
    out["mean"],
    yerr=out["std"],
    marker="o",
    capsize=4
)

ax.set_xticks(x)
ax.set_xticklabels(["mild", "medium", "strong"])
ax.set_title("AI Outpainting")
ax.set_ylabel("Mean Cosine Similarity")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.25)


# ------------------------------------------------------------
# Super Resolution
# ------------------------------------------------------------

ax = axes[1, 1]

sr = (
    df[df["transformation"] == "AI_SuperResolution"]
    .groupby("strength")["similarity"]
    .agg(["mean", "std"])
)

sr = sr.reindex(["mild", "medium", "strong"])

x = np.arange(len(sr))

ax.errorbar(
    x,
    sr["mean"],
    yerr=sr["std"],
    marker="o",
    capsize=4
)

ax.set_xticks(x)
ax.set_xticklabels(["mild", "medium", "strong"])
ax.set_title("AI Super-Resolution")
ax.set_ylabel("Mean Cosine Similarity")
ax.set_ylim(0.98, 1.01)
ax.grid(alpha=0.25)


# ------------------------------------------------------------
# Diffusion
# ------------------------------------------------------------

ax = axes[1, 2]

diff = (
    df[df["transformation"] == "DiffusionImg2Img"]
    .groupby("strength")["similarity"]
    .agg(["mean", "std"])
)

diff_order = ["0.2", "0.4", "0.6"]
diff = diff.reindex(diff_order)

strength_values = [0.2, 0.4, 0.6]

ax.errorbar(
    strength_values,
    diff["mean"],
    yerr=diff["std"],
    marker="o",
    capsize=4
)

ax.set_xticks(strength_values)
ax.set_title("Diffusion Image-to-Image")
ax.set_xlabel("Diffusion Strength")
ax.set_ylabel("Mean Cosine Similarity")
ax.set_ylim(-0.1, 1.0)
ax.grid(alpha=0.25)


fig.suptitle(
    "DINOv2 Similarity vs Transformation Severity",
    fontsize=16
)

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "02_severity_curves.png"
)

plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", path)


# ============================================================
# 3. SIMILARITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(12, 7))

plt.hist(
    df["similarity"].dropna(),
    bins=40,
    edgecolor="black"
)

mean_value = df["similarity"].mean()
median_value = df["similarity"].median()

plt.axvline(
    mean_value,
    linestyle="--",
    linewidth=2,
    label=f"Mean = {mean_value:.3f}"
)

plt.axvline(
    median_value,
    linestyle=":",
    linewidth=2,
    label=f"Median = {median_value:.3f}"
)

plt.xlabel("Cosine Similarity")
plt.ylabel("Number of Image Pairs")

plt.title(
    "Distribution of DINOv2 Cosine Similarities\n"
    "Original vs AI-Transformed Images"
)

plt.legend()
plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "03_similarity_distribution.png"
)

plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", path)


# ============================================================
# 4. IMAGE × TRANSFORMATION HEATMAP
# ============================================================

pivot = df.pivot_table(
    index="image_id",
    columns="condition",
    values="similarity",
    aggfunc="mean"
)

# Reorder columns
existing_conditions = [
    c for c in condition_order
    if c in pivot.columns
]

pivot = pivot[existing_conditions]

# Sort image IDs numerically if possible
try:
    pivot.index = pivot.index.astype(int)
    pivot = pivot.sort_index()
except Exception:
    pivot = pivot.sort_index()

plt.figure(figsize=(18, 18))

sns.heatmap(
    pivot,
    cmap="viridis",
    vmin=-0.1,
    vmax=1.0,
    xticklabels=True,
    yticklabels=True,
    cbar_kws={"label": "Cosine Similarity"}
)

plt.xlabel("Transformation Condition")
plt.ylabel("Image ID")

plt.title(
    "DINOv2 Robustness Heatmap: "
    "100 Images × 18 Transformation Conditions"
)

plt.xticks(rotation=70)

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "04_image_transformation_heatmap.png"
)

plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", path)


# ============================================================
# 5. OPTIONAL: BOXPLOT
# ============================================================

plt.figure(figsize=(15, 8))

box_data = []

labels = []

for condition in condition_order:
    values = df.loc[
        df["condition"] == condition,
        "similarity"
    ].dropna()

    if len(values) > 0:
        box_data.append(values)
        labels.append(condition)

plt.boxplot(
    box_data,
    labels=labels,
    showfliers=False
)

plt.xticks(rotation=60, ha="right")

plt.ylabel("Cosine Similarity")
plt.xlabel("Transformation Condition")

plt.title(
    "Distribution of DINOv2 Similarity by Transformation"
)

plt.ylim(-0.1, 1.05)
plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "05_similarity_boxplot.png"
)

plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", path)


# ============================================================
# DONE
# ============================================================

print("\n======================================")
print("GRAPH GENERATION COMPLETE")
print("======================================")
print("Output folder:")
print(OUTPUT_DIR)
print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)