
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

# =====================================================
# 1. PATHS AND SETTINGS
# =====================================================

ROOT = Path(__file__).resolve().parent

VALIDATION_FILE = ROOT / "data" / "validation_pairs.csv"

EMBEDDING_FILE = (
    ROOT / "results" / "multilayer_dinov2"
    / "multilayer_embeddings.npz"
)

CHECKPOINT_FILE = (
    ROOT / "results" / "residual_adapter_diffusion"
    / "best_residual_adapter.pt"
)

OUTPUT_DIR = (
    ROOT / "results" / "residual_adapter_threshold_search"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

THRESHOLDS = np.round(
    np.arange(0.1, 1.01, 0.1), 1
)

# =====================================================
# 2. RESIDUAL ADAPTER ARCHITECTURE
# Same architecture as training script
# =====================================================

class ResidualAdapter(nn.Module):

    def __init__(self, dim=768, bottleneck=128, dropout=0.10):
        super().__init__()

        self.down = nn.Linear(dim, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)

        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):

        delta = self.up(
            self.dropout(
                F.gelu(self.norm(self.down(x)))
            )
        )

        return F.normalize(x + delta, p=2, dim=1)


# =====================================================
# 3. LOAD TRAINED CHECKPOINT
# =====================================================

print("Loading trained Residual Adapter...")

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=DEVICE,
    weights_only=False
)

model = ResidualAdapter(
    dim=checkpoint["input_dim"],
    bottleneck=checkpoint["bottleneck"]
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Checkpoint loaded successfully.")
print("Best training epoch:", checkpoint["best_epoch"])
print("Previously selected threshold:",
      checkpoint["validation_threshold"])

# =====================================================
# 4. LOAD CACHED DINOV2 EMBEDDINGS
# =====================================================

print("\nLoading DINOv2 Layer-12 embeddings...")

archive = np.load(
    EMBEDDING_FILE,
    allow_pickle=True
)

embeddings = {}

for key in archive.files:

    if key.startswith("L12::"):

        image_path = key[len("L12::"):]

        embeddings[image_path] = np.asarray(
            archive[key],
            dtype=np.float32
        )

if not embeddings:
    raise ValueError("No Layer-12 embeddings found.")

print("Loaded embeddings:", len(embeddings))

# =====================================================
# 5. LOAD VALIDATION PAIRS AND GROUND TRUTH
# =====================================================

print("\nLoading validation pairs...")

df = pd.read_csv(VALIDATION_FILE)

required_columns = [
    "image1",
    "image2",
    "source_id1",
    "source_id2",
    "label"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Labels must be binary: 0 or 1.")

missing_images = (
    set(df["image1"]) | set(df["image2"])
) - set(embeddings)

if missing_images:
    raise ValueError(
        f"{len(missing_images)} images are missing "
        "from the embedding archive."
    )

# Ground-truth labels
y_true = df["label"].to_numpy(dtype=int)

# Retrieve corresponding image embeddings
x1 = np.stack([
    embeddings[path] for path in df["image1"]
]).astype(np.float32)

x2 = np.stack([
    embeddings[path] for path in df["image2"]
]).astype(np.float32)

# Normalize embeddings exactly as during training
x1 /= np.maximum(
    np.linalg.norm(x1, axis=1, keepdims=True),
    1e-12
)

x2 /= np.maximum(
    np.linalg.norm(x2, axis=1, keepdims=True),
    1e-12
)

print("Validation pairs:", len(df))
print("Positive pairs:", np.sum(y_true == 1))
print("Negative pairs:", np.sum(y_true == 0))

# =====================================================
# 6. GENERATE MODEL SIMILARITY SCORES
# =====================================================

print("\nCalculating Residual Adapter similarity scores...")

similarities = []

with torch.no_grad():

    for start in range(0, len(y_true), 1024):

        end = start + 1024

        a = torch.from_numpy(
            x1[start:end]
        ).to(DEVICE)

        b = torch.from_numpy(
            x2[start:end]
        ).to(DEVICE)

        za = model(a)
        zb = model(b)

        scores = (za * zb).sum(dim=1)

        similarities.extend(
            scores.cpu().numpy()
        )

similarities = np.asarray(
    similarities,
    dtype=np.float64
)

print("Similarity scores generated.")
print("Minimum similarity:", similarities.min())
print("Maximum similarity:", similarities.max())

# =====================================================
# 7. EVALUATE ALL REQUESTED THRESHOLDS
# =====================================================

results = []

for threshold in THRESHOLDS:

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

        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,

        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    })

results_df = pd.DataFrame(results)

# =====================================================
# 8. SELECT BEST THRESHOLD BY VALIDATION F1
# =====================================================

best_index = results_df["f1_score"].idxmax()

best_result = results_df.loc[best_index]

best_threshold = float(
    best_result["threshold"]
)

print("\n======================================")
print("THRESHOLD SEARCH RESULTS")
print("======================================")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n======================================")
print("BEST VALIDATION THRESHOLD")
print("======================================")

print("Best threshold:", best_threshold)
print("Best F1-score:", best_result["f1_score"])
print("Accuracy:", best_result["accuracy"])
print("Precision:", best_result["precision"])
print("Recall:", best_result["recall"])

# =====================================================
# 9. ROC-AUC (THRESHOLD INDEPENDENT)
# =====================================================

auc = roc_auc_score(
    y_true,
    similarities
)

print("Validation ROC-AUC:", auc)

# =====================================================
# 10. SAVE THRESHOLD RESULTS
# =====================================================

results_file = (
    OUTPUT_DIR / "threshold_comparison.csv"
)

results_df.to_csv(
    results_file,
    index=False
)

# Save validation pair scores and ground truth
pair_results = df.copy()

pair_results["ground_truth"] = y_true
pair_results["similarity"] = similarities

pair_results["prediction_at_best_threshold"] = (
    similarities >= best_threshold
).astype(int)

pair_results.to_csv(
    OUTPUT_DIR / "validation_pair_scores.csv",
    index=False
)

# Save best threshold separately
pd.DataFrame([{
    "best_threshold": best_threshold,
    "validation_f1": best_result["f1_score"],
    "validation_accuracy": best_result["accuracy"],
    "validation_precision": best_result["precision"],
    "validation_recall": best_result["recall"],
    "validation_roc_auc": auc
}]).to_csv(
    OUTPUT_DIR / "best_threshold.csv",
    index=False
)

# =====================================================
# 11. GENERATE THRESHOLD VS F1 GRAPH
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["threshold"],
    results_df["f1_score"],
    marker="o",
    linewidth=2,
    label="F1-score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Best threshold = {best_threshold:.1f}"
)

plt.xlabel("Similarity Threshold")
plt.ylabel("F1-score")

plt.title(
    "Residual Adapter: Validation F1 vs Threshold"
)

plt.xticks(THRESHOLDS)
plt.ylim(0, 1.05)

plt.grid(
    linestyle="--",
    alpha=0.4
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "threshold_vs_f1.png",
    dpi=300
)

plt.close()

# =====================================================
# 12. GENERATE ALL METRICS GRAPH
# =====================================================

plt.figure(figsize=(11, 7))

for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]:

    plt.plot(
        results_df["threshold"],
        results_df[metric],
        marker="o",
        label=metric.replace("_", " ").title()
    )

plt.xlabel("Similarity Threshold")
plt.ylabel("Metric Score")

plt.title(
    "Residual Adapter: Evaluation Metrics Across Thresholds"
)

plt.xticks(THRESHOLDS)
plt.ylim(0, 1.05)

plt.grid(
    linestyle="--",
    alpha=0.4
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "all_metrics_vs_threshold.png",
    dpi=300
)

plt.close()

# =====================================================
# 13. FINISHED
# =====================================================

print("\n======================================")
print("EXPERIMENT COMPLETED")
print("======================================")

print("Best threshold:", best_threshold)

print("Results saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- threshold_comparison.csv")
print("- validation_pair_scores.csv")
print("- best_threshold.csv")
print("- threshold_vs_f1.png")
print("- all_metrics_vs_threshold.png")
