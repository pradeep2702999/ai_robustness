
"""
FYP EXPERIMENT:
Fine-Grained Threshold Analysis of Residual Adapter

Purpose:
Identify the optimal similarity threshold between
0.25 and 0.35 using the original validation dataset.

Selection criterion: Maximum validation F1-score.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "results" /
    "residual_adapter_threshold_search" /
    "validation_pair_scores.csv"
)

OUTPUT_DIR = (
    ROOT / "results" /
    "residual_adapter_fine_threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD VALIDATION PAIR SCORES
# ==================================================

print("\nLoading validation pair scores...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "ground_truth",
    "similarity"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

y_true = df["ground_truth"].to_numpy(dtype=int)
similarities = df["similarity"].to_numpy(dtype=float)

print("Total validation pairs:", len(df))
print("Positive pairs:", np.sum(y_true == 1))
print("Negative pairs:", np.sum(y_true == 0))

# ==================================================
# 3. DEFINE FINE-GRAINED THRESHOLDS
# ==================================================

thresholds = np.round(
    np.arange(0.25, 0.351, 0.01),
    2
)

# ==================================================
# 4. EVALUATE EACH THRESHOLD
# ==================================================

results = []

for threshold in thresholds:

    y_pred = (
        similarities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y_true, y_pred
    )

    precision = precision_score(
        y_true, y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1_Score": f1,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    })

results_df = pd.DataFrame(results)

# ==================================================
# 5. IDENTIFY BEST THRESHOLD
# ==================================================

best_index = results_df["F1_Score"].idxmax()

best_result = results_df.loc[best_index]

best_threshold = best_result["Threshold"]

print("\n" + "=" * 65)
print("FINE-GRAINED THRESHOLD ANALYSIS RESULTS")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 65)
print("OPTIMAL VALIDATION THRESHOLD")
print("=" * 65)

print(f"Best Threshold : {best_threshold:.2f}")
print(f"Accuracy       : {best_result['Accuracy']:.4f}")
print(f"Precision      : {best_result['Precision']:.4f}")
print(f"Recall         : {best_result['Recall']:.4f}")
print(f"F1-score       : {best_result['F1_Score']:.4f}")
print(f"Specificity    : {best_result['Specificity']:.4f}")

# ==================================================
# 6. SAVE DETAILED RESULTS
# ==================================================

results_df.to_csv(
    OUTPUT_DIR / "fine_threshold_results.csv",
    index=False
)

pd.DataFrame([best_result]).to_csv(
    OUTPUT_DIR / "optimal_threshold_summary.csv",
    index=False
)

# ==================================================
# 7. GRAPH 1: F1-SCORE VS THRESHOLD
# ==================================================

plt.figure(figsize=(11, 6))

plt.plot(
    thresholds,
    results_df["F1_Score"],
    marker="o",
    linewidth=2,
    markersize=7,
    label="Validation F1-score"
)

plt.scatter(
    best_threshold,
    best_result["F1_Score"],
    s=130,
    marker="*",
    label=f"Best threshold = {best_threshold:.2f}"
)

plt.annotate(
    f"Best = {best_threshold:.2f}\n"
    f"F1 = {best_result['F1_Score']:.4f}",
    xy=(best_threshold, best_result["F1_Score"]),
    xytext=(10, -35),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->"}
)

plt.title(
    "Residual Adapter: Fine-Grained Threshold Optimization",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Similarity Threshold")
plt.ylabel("F1-score")

plt.xticks(thresholds)
plt.ylim(0, 1.05)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fine_threshold_f1_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 8. GRAPH 2: ALL PERFORMANCE METRICS
# ==================================================

plt.figure(figsize=(12, 7))

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score"
]

for metric in metrics:

    plt.plot(
        thresholds,
        results_df[metric],
        marker="o",
        linewidth=2,
        label=metric.replace("_", " ")
    )

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected threshold = {best_threshold:.2f}"
)

plt.title(
    "Residual Adapter: Performance Metrics Across Thresholds",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Similarity Threshold")
plt.ylabel("Performance Score")

plt.xticks(thresholds)
plt.ylim(0, 1.05)

plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fine_threshold_all_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 9. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Selected threshold:", best_threshold)

print("\nFiles generated:")

print("1. fine_threshold_results.csv")
print("2. optimal_threshold_summary.csv")
print("3. fine_threshold_f1_graph.png")
print("4. fine_threshold_all_metrics.png")

print("\nOutput directory:")
print(OUTPUT_DIR)
