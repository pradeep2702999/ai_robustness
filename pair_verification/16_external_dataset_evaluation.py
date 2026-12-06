"""
External evaluation of three DINOv2-based pair-verification models.

Run from:
    C:\\Users\\prade\\ai_robust\\pair_verification

Expected external pair CSV:
    ..\\external_dataset\\external_evaluation\\external_test_pairs.csv

Expected checkpoints:
    results\\residual_adapter_diffusion\\best_residual_adapter.pt
    results\\partial_finetune_dinov2_block12\\best_checkpoint.pt

This script does NOT train models or select thresholds from external labels.
It uses thresholds selected on the original validation set:
    Frozen DINOv2 baseline: 0.107962
    Block-12 fine-tuning:   0.4343217
    Residual adapter:       loaded from its checkpoint

All external images are encoded once. Layer-12 normalized CLS features are
used for the frozen baseline and residual adapter. The partially fine-tuned
model uses its trained backbone and projection head.
"""

from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path(__file__).resolve().parent
PROJECT_PARENT = ROOT.parent
EXTERNAL_ROOT = PROJECT_PARENT / "external_dataset"
PAIR_CSV = EXTERNAL_ROOT / "external_evaluation" / "external_test_pairs.csv"

RESIDUAL_CHECKPOINT = (
    ROOT / "results" / "residual_adapter_diffusion" / "best_residual_adapter.pt"
)
BLOCK12_CHECKPOINT = (
    ROOT / "results" / "partial_finetune_dinov2_block12" / "best_checkpoint.pt"
)
OUTPUT_DIR = ROOT / "results" / "external_dataset_evaluation"

MODEL_NAME = "facebook/dinov2-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
SEED = 42

# Validation-only thresholds from the uploaded original experiment files.
BASELINE_THRESHOLD = 0.107962
BLOCK12_THRESHOLD = 0.4343217


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_external_path(value):
    """Resolve paths written relative to external_dataset or as absolute paths."""
    p = Path(str(value))
    candidates = [
        p,
        EXTERNAL_ROOT / p,
        PROJECT_PARENT / p,
        ROOT / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve image path: {value}\n"
        f"Tried: " + "; ".join(str(x) for x in candidates)
    )


def load_pair_table():
    if not PAIR_CSV.exists():
        raise FileNotFoundError(f"External pair CSV not found: {PAIR_CSV}")

    df = pd.read_csv(PAIR_CSV)
    required = {
        "pair_id", "image1_path", "image2_path", "label",
        "source_id1", "source_id2", "pair_type"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"External CSV is missing columns: {sorted(missing)}")

    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1.")

    positive = df[df.label == 1]
    negative = df[df.label == 0]
    if not (positive.source_id1 == positive.source_id2).all():
        raise ValueError("Positive pair identity check failed.")
    if not (negative.source_id1 != negative.source_id2).all():
        raise ValueError("Negative pair identity check failed.")
    if len(positive) != len(negative):
        raise ValueError("Expected a balanced external evaluation table.")

    df["resolved_image1"] = df["image1_path"].map(
        lambda x: str(resolve_external_path(x))
    )
    df["resolved_image2"] = df["image2_path"].map(
        lambda x: str(resolve_external_path(x))
    )

    print(f"Loaded {len(df):,} external pairs.")
    print(f"Positive: {len(positive):,}; negative: {len(negative):,}")
    print(f"Unique source IDs: {len(set(df.source_id1) | set(df.source_id2)):,}")
    return df


class ResidualAdapter(nn.Module):
    def __init__(self, dim=768, bottleneck=128, dropout=0.10):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)

    def forward(self, x):
        delta = self.up(self.dropout(F.gelu(self.norm(self.down(x)))))
        return F.normalize(x + delta, p=2, dim=1)


class PairProjectionHead(nn.Module):
    def __init__(self, dim=768, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


def safe_torch_load(path):
    # Checkpoints are local project artifacts created by the user's own scripts.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_models():
    if not RESIDUAL_CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing residual checkpoint: {RESIDUAL_CHECKPOINT}")
    if not BLOCK12_CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing Block-12 checkpoint: {BLOCK12_CHECKPOINT}")

    residual_ckpt = safe_torch_load(RESIDUAL_CHECKPOINT)
    residual_dim = int(residual_ckpt.get("input_dim", 768))
    bottleneck = int(residual_ckpt.get("bottleneck", 128))
    residual = ResidualAdapter(
        dim=residual_dim, bottleneck=bottleneck, dropout=0.10
    ).to(DEVICE)
    residual.load_state_dict(residual_ckpt["model_state_dict"])
    residual.eval()

    block_ckpt = safe_torch_load(BLOCK12_CHECKPOINT)
    model_name = block_ckpt.get("model_name", MODEL_NAME)
    if model_name != MODEL_NAME:
        raise ValueError(
            f"Checkpoint model is {model_name}, expected {MODEL_NAME}."
        )

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    backbone = AutoModel.from_pretrained(MODEL_NAME)
    backbone.load_state_dict(block_ckpt["backbone_state_dict"])
    backbone = backbone.to(DEVICE).eval()

    head = PairProjectionHead().to(DEVICE)
    head.load_state_dict(block_ckpt["head_state_dict"])
    head.eval()

    # Load original frozen DINOv2 weights separately for the baseline/adapter.
    frozen_backbone = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

    return processor, frozen_backbone, residual, backbone, head


def collect_unique_image_paths(df):
    paths = sorted(set(df.resolved_image1) | set(df.resolved_image2))
    return paths


def extract_embeddings(image_paths, processor, frozen_backbone,
                       tuned_backbone, tuned_head):
    """
    Return:
      frozen_l12: normalized Layer-12 CLS vectors from pretrained frozen DINOv2
      tuned_vectors: normalized output of fine-tuned Block-12 backbone + head
    """
    frozen_l12 = {}
    tuned_vectors = {}
    start_time = time.time()

    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start:start + BATCH_SIZE]
        images = []
        for path in batch_paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))

        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(DEVICE)

        with torch.inference_mode():
            frozen_outputs = frozen_backbone(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            )
            # hidden_states[12] is output of transformer block 12.
            frozen_cls = frozen_outputs.hidden_states[12][:, 0, :]
            frozen_cls = F.normalize(frozen_cls, p=2, dim=1)

            tuned_outputs = tuned_backbone(
                pixel_values=pixel_values,
                return_dict=True,
            )
            tuned_cls = tuned_outputs.last_hidden_state[:, 0, :]
            tuned_vectors_batch = tuned_head(tuned_cls)

        frozen_np = frozen_cls.cpu().numpy().astype(np.float32)
        tuned_np = tuned_vectors_batch.cpu().numpy().astype(np.float32)

        for path, frozen_vec, tuned_vec in zip(
            batch_paths, frozen_np, tuned_np
        ):
            frozen_l12[path] = frozen_vec
            tuned_vectors[path] = tuned_vec

        done = min(start + len(batch_paths), len(image_paths))
        print(
            f"Encoded {done:,}/{len(image_paths):,} images "
            f"({(time.time() - start_time) / 60:.1f} min)",
            flush=True,
        )

    return frozen_l12, tuned_vectors


def pair_similarities(df, embeddings):
    a = np.stack([embeddings[p] for p in df.resolved_image1])
    b = np.stack([embeddings[p] for p in df.resolved_image2])
    return np.sum(a * b, axis=1).astype(np.float64)


def evaluate_one(name, y, scores, threshold):
    predictions = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, predictions, labels=[0, 1])
    return {
        "model": name,
        "pairs": int(len(y)),
        "threshold_from_original_validation": float(threshold),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }, predictions, cm


def main():
    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("External pair CSV:", PAIR_CSV)
    print("Loading pair table...")
    df = load_pair_table()

    print("\nLoading models...")
    processor, frozen_backbone, residual, tuned_backbone, tuned_head = load_models()

    image_paths = collect_unique_image_paths(df)
    print(f"\nUnique external image files to encode: {len(image_paths):,}")

    frozen_l12, tuned_vectors = extract_embeddings(
        image_paths, processor, frozen_backbone, tuned_backbone, tuned_head
    )

    # Frozen DINOv2 baseline: cosine similarity of normalized Layer-12 CLS.
    baseline_scores = pair_similarities(df, frozen_l12)

    # Residual adapter: same frozen Layer-12 vectors, transformed by adapter.
    residual_embeddings = {}
    with torch.inference_mode():
        paths = list(frozen_l12.keys())
        for start in range(0, len(paths), 1024):
            batch_paths = paths[start:start + 1024]
            batch = torch.from_numpy(
                np.stack([frozen_l12[p] for p in batch_paths])
            ).to(DEVICE)
            adapted = residual(batch).cpu().numpy().astype(np.float32)
            for path, vector in zip(batch_paths, adapted):
                residual_embeddings[path] = vector
    residual_scores = pair_similarities(df, residual_embeddings)

    # Partial fine-tuning: trained backbone + projection head.
    block12_scores = pair_similarities(df, tuned_vectors)

    y = df.label.to_numpy(dtype=int)

    # Read the adapter's validation threshold from its checkpoint.
    residual_threshold = float(
        safe_torch_load(RESIDUAL_CHECKPOINT)["validation_threshold"]
    )

    model_results = []
    score_records = df.copy()

    evaluations = [
        ("Frozen_DINOv2_baseline", baseline_scores, BASELINE_THRESHOLD),
        ("Residual_adapter", residual_scores, residual_threshold),
        ("Block12_finetuned", block12_scores, BLOCK12_THRESHOLD),
    ]

    for name, scores, threshold in evaluations:
        metrics, predictions, cm = evaluate_one(name, y, scores, threshold)
        model_results.append(metrics)

        safe_name = name.lower()
        score_records[f"{safe_name}_similarity"] = scores
        score_records[f"{safe_name}_prediction"] = predictions

        pd.DataFrame(
            cm,
            index=["actual_negative", "actual_positive"],
            columns=["predicted_negative", "predicted_positive"],
        ).to_csv(OUTPUT_DIR / f"{safe_name}_confusion_matrix.csv")

        report = classification_report(
            y, predictions, labels=[0, 1],
            target_names=["different_source", "same_source"],
            zero_division=0,
            output_dict=True,
        )
        with open(OUTPUT_DIR / f"{safe_name}_classification_report.json", "w") as f:
            json.dump(report, f, indent=2)

        print(f"\n{name}")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

    results_df = pd.DataFrame(model_results)
    results_df.to_csv(OUTPUT_DIR / "external_model_comparison.csv", index=False)
    score_records.to_csv(OUTPUT_DIR / "external_pair_predictions.csv", index=False)

    # Save the actual validation thresholds used for auditability.
    pd.DataFrame([
        {"model": "Frozen_DINOv2_baseline",
         "threshold": BASELINE_THRESHOLD,
         "source": "results/baseline_threshold.csv"},
        {"model": "Residual_adapter",
         "threshold": residual_threshold,
         "source": "checkpoint validation_threshold"},
        {"model": "Block12_finetuned",
         "threshold": BLOCK12_THRESHOLD,
         "source": "results/partial_finetune_dinov2_block12/validation_selection.csv"},
    ]).to_csv(OUTPUT_DIR / "thresholds_used.csv", index=False)

    np.savez_compressed(
        OUTPUT_DIR / "external_image_embeddings.npz",
        **{f"frozen::{p}": v for p, v in frozen_l12.items()},
        **{f"block12::{p}": v for p, v in tuned_vectors.items()},
    )

    print("\n========== EXTERNAL EVALUATION COMPLETE ==========")
    print(results_df.to_string(index=False))
    print("\nSaved outputs to:", OUTPUT_DIR)
    print("No model training or external threshold selection was performed.")


if __name__ == "__main__":
    main()
