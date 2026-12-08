
"""
FYP: Residual Adapter Threshold Refinement

Experiment:
Compare thresholds from 0.320 to 0.330
with an interval of 0.001.

Selection criterion:
Highest validation F1-score.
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

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

INPUT_CSV = (
    ROOT / "results" /
    "residual_adapter_threshold_search" /
    "validation_pair_scores.csv"
)

OUTPUT_DIR = (
    ROOT / "results" /
    "residual_adapter_refinement"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD VALIDATION SCORES
# --------------------------------------------------

data = pd.read_csv(INPUT_CSV)

# Support either column naming convention
label_column = (
    "ground_truth"
    if "ground_truth" in data.columns
    else "label"
)

score_column = (
    "similarity"
    if "similarity" in data.columns
    else "similarity_score"
)

if label_column not in data.columns:
    raise ValueError("Ground-truth label column not found.")

if score_column not in data.columns:
    raise ValueError("Similarity score column not found.")

y_true = data[label_column].to_numpy(dtype=int)
scores = data[score_column].to_numpy(dtype=float)

if not np.isfinite(scores).all():
    raise ValueError("Similarity scores contain invalid values.")

# --------------------------------------------------
# 3. THRESHOLD RANGE
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.320, 0.331, 0.001),
    3
)

# --------------------------------------------------
# 4. PERFORMANCE EVALUATION
# --------------------------------------------------

records = []

for threshold in thresholds:

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    records.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),
        "F1_Score": f1_score(
            y_true, predictions,
            zero_division=0
        ),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    })

results = pd.DataFrame(records)

# --------------------------------------------------
# 5. RANK RESULTS
# --------------------------------------------------

results = results.sort_values(
    by=["F1_Score", "Accuracy"],
    ascending=False
).reset_index(drop=True)

best = results.iloc[0]

print("\n==========================================")
print("RESIDUAL ADAPTER THRESHOLD REFINEMENT")
print("==========================================")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBEST VALIDATION RESULT")
print("------------------------------------------")
print(f"Threshold : {best['Threshold']:.3f}")
print(f"Accuracy  : {best['Accuracy']:.4f}")
print(f"Precision : {best['Precision']:.4f}")
print(f"Recall    : {best['Recall']:.4f}")
print(f"F1-score  : {best['F1_Score']:.4f}")

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "threshold_refinement_results.csv",
    index=False
)

pd.DataFrame([best]).to_csv(
    OUTPUT_DIR / "best_threshold_result.csv",
    index=False
)

# --------------------------------------------------
# 7. PLOT F1-SCORE
# --------------------------------------------------

plot_data = results.sort_values("Threshold")

plt.figure(figsize=(10, 6))

plt.plot(
    plot_data["Threshold"],
    plot_data["F1_Score"],
    marker="o",
    linewidth=2
)

plt.scatter(
    best["Threshold"],
    best["F1_Score"],
    marker="*",
    s=180,
    label=f"Best = {best['Threshold']:.3f}"
)

plt.title(
    "Residual Adapter: Fine-Grained Threshold Analysis"
)

plt.xlabel("Similarity Threshold")
plt.ylabel("Validation F1-score")

plt.xticks(thresholds, rotation=45)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "threshold_refinement_f1.png",
    dpi=300
)

plt.show()

print("\nExperiment completed.")
print("Results saved in:", OUTPUT_DIR)
