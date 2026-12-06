r"""
Experiment 6: Regularised, diffusion-aware residual metric adapter on DINOv2 Layer-12.

Run from:
    C:\Users\prade\ai_robust\pair_verification

Command:
    python 11_train_residual_adapter.py

Inputs:
    data/train_pairs.csv
    data/validation_pairs.csv
    data/test_pairs.csv
    results/multilayer_dinov2/multilayer_embeddings.npz

The DINOv2 backbone remains frozen. This script trains only a small residual adapter
on cached Layer-12 features. It uses balanced pair batches, extra weight for positive
pairs containing diffusion 0.4/0.6, and extra weight for hard negative pairs.

Validation AUC controls early stopping. The classification threshold is selected
using validation F1 only. The test set is evaluated once after model selection.
"""

from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EMBEDDING_FILE = RESULTS_DIR / "multilayer_dinov2" / "multilayer_embeddings.npz"
OUTPUT_DIR = RESULTS_DIR / "residual_adapter_diffusion"

TRAIN_FILE = DATA_DIR / "train_pairs.csv"
VAL_FILE = DATA_DIR / "validation_pairs.csv"
TEST_FILE = DATA_DIR / "test_pairs.csv"

SEED = 42
BATCH_SIZE = 512
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-3
BOTTLENECK = 128
DROPOUT = 0.10

# Pair objective: positives should be similar; negatives should remain separated.
POSITIVE_MARGIN = 0.70
NEGATIVE_MARGIN = 0.25
RESIDUAL_REGULARISATION = 0.05

# Additional emphasis for positive pairs involving stronger diffusion variants.
DIFFUSION_PAIR_WEIGHTS = {"0.4": 2.0, "0.6": 3.0}
HARD_NEGATIVE_MULTIPLIER = 1.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def transformation_weight(t1, t2, label):
    if int(label) != 1:
        return 1.0
    text = f"{t1} {t2}".lower()
    if "diffusionimg2img_0.6" in text:
        return DIFFUSION_PAIR_WEIGHTS["0.6"]
    if "diffusionimg2img_0.4" in text:
        return DIFFUSION_PAIR_WEIGHTS["0.4"]
    return 1.0


def load_embeddings():
    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(
            f"Embedding archive not found: {EMBEDDING_FILE}\n"
            "Check that 10_multilayer_dinov2.py saved multilayer_embeddings.npz "
            "inside results/multilayer_dinov2/."
        )
    archive = np.load(EMBEDDING_FILE, allow_pickle=True)
    embeddings = {}
    for key in archive.files:
        if key.startswith("L12::"):
            embeddings[key[len("L12::"):]] = np.asarray(archive[key], dtype=np.float32)
    if not embeddings:
        raise ValueError("No L12:: vectors found in the embedding archive.")
    return embeddings


def load_pair_file(path, embeddings, split_name):
    df = pd.read_csv(path)
    required = {
        "image1", "image2", "source_id1", "source_id2",
        "transformation1", "transformation2", "label",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    absent = (set(df["image1"]) | set(df["image2"])) - set(embeddings)
    if absent:
        example = list(absent)[:5]
        raise KeyError(
            f"{split_name}: {len(absent)} image paths are missing from Layer-12 "
            f"embeddings. Examples: {example}"
        )

    x1 = np.stack([embeddings[p] for p in df["image1"]]).astype(np.float32)
    x2 = np.stack([embeddings[p] for p in df["image2"]]).astype(np.float32)
    x1 /= np.maximum(np.linalg.norm(x1, axis=1, keepdims=True), 1e-12)
    x2 /= np.maximum(np.linalg.norm(x2, axis=1, keepdims=True), 1e-12)

    y = df["label"].to_numpy(dtype=np.float32)
    weights = np.array([
        transformation_weight(a, b, label)
        for a, b, label in zip(df["transformation1"], df["transformation2"], y)
    ], dtype=np.float32)

    # Hard negatives are selected using the frozen baseline similarity, not
    # the learned model's test scores. This is train-only pair mining.
    baseline_sim = np.sum(x1 * x2, axis=1)
    if split_name == "train":
        negative = np.where(y == 0)[0]
        if len(negative):
            cutoff = np.quantile(baseline_sim[negative], 0.70)
            hard = (y == 0) & (baseline_sim >= cutoff)
            weights[hard] *= HARD_NEGATIVE_MULTIPLIER

    return {
        "df": df,
        "x1": torch.from_numpy(x1),
        "x2": torch.from_numpy(x2),
        "y": torch.from_numpy(y),
        "weights": torch.from_numpy(weights),
        "baseline_sim": baseline_sim,
    }


class ResidualAdapter(nn.Module):
    def __init__(self, dim=768, bottleneck=128, dropout=0.10):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)
        # Start as the identity map so training begins close to DINOv2.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        delta = self.up(self.dropout(F.gelu(self.norm(self.down(x)))))
        return F.normalize(x + delta, p=2, dim=1), delta


def pair_scores(model, data, batch_size=1024):
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(data["y"]), batch_size):
            end = start + batch_size
            a = data["x1"][start:end].to(DEVICE)
            b = data["x2"][start:end].to(DEVICE)
            za, _ = model(a)
            zb, _ = model(b)
            scores.extend((za * zb).sum(dim=1).cpu().numpy())
    return np.asarray(scores, dtype=np.float64)


def choose_threshold(y, scores):
    candidates = np.unique(scores)
    if len(candidates) > 2000:
        candidates = np.quantile(scores, np.linspace(0, 1, 2001))
    best = (-1.0, 0.5)
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best[0]:
            best = (f1, float(threshold))
    return best[1], best[0]


def calculate_metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "pairs": len(y),
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
    }


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE}")
    embeddings = load_embeddings()
    print(f"Loaded {len(embeddings)} Layer-12 embeddings.")

    train = load_pair_file(TRAIN_FILE, embeddings, "train")
    val = load_pair_file(VAL_FILE, embeddings, "validation")
    test = load_pair_file(TEST_FILE, embeddings, "test")

    dim = train["x1"].shape[1]
    if dim != 768:
        raise ValueError(f"Expected 768-D Layer-12 features, got {dim}.")

    model = ResidualAdapter(dim, BOTTLENECK, DROPOUT).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    y_train = train["y"].numpy()
    positive_idx = np.where(y_train == 1)[0]
    negative_idx = np.where(y_train == 0)[0]
    if not len(positive_idx) or not len(negative_idx):
        raise ValueError("Training data must contain both positive and negative pairs.")

    history = []
    best_auc = -1.0
    best_epoch = 0
    best_state = None
    stale = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = np.random.permutation(len(y_train))
        epoch_losses = []

        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            a = train["x1"][idx].to(DEVICE)
            b = train["x2"][idx].to(DEVICE)
            y = train["y"][idx].to(DEVICE)
            pair_w = train["weights"][idx].to(DEVICE)

            za, da = model(a)
            zb, db = model(b)
            sim = (za * zb).sum(dim=1)

            pos_loss = F.relu(POSITIVE_MARGIN - sim).pow(2)
            neg_loss = F.relu(sim - NEGATIVE_MARGIN).pow(2)
            metric_loss = torch.where(y > 0.5, pos_loss, neg_loss)
            residual_penalty = da.pow(2).mean(dim=1) + db.pow(2).mean(dim=1)
            loss = (
                (metric_loss * pair_w).mean()
                + RESIDUAL_REGULARISATION * residual_penalty.mean()
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        val_scores = pair_scores(model, val)
        val_auc = roc_auc_score(val["y"].numpy(), val_scores)
        val_threshold, val_f1 = choose_threshold(val["y"].numpy(), val_scores)
        mean_loss = float(np.mean(epoch_losses))
        history.append({
            "epoch": epoch,
            "train_loss": mean_loss,
            "validation_auc": val_auc,
            "validation_f1_at_selected_threshold": val_f1,
            "validation_threshold": val_threshold,
        })
        print(
            f"Epoch {epoch:02d} | loss={mean_loss:.5f} | "
            f"val_auc={val_auc:.5f} | val_f1={val_f1:.5f}"
        )

        # AUC is threshold-independent and is the primary checkpoint criterion.
        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    val_scores = pair_scores(model, val)
    threshold, val_f1 = choose_threshold(val["y"].numpy(), val_scores)
    test_scores = pair_scores(model, test)
    test_metrics = calculate_metrics(test["y"].numpy(), test_scores, threshold)

    # Save model, history, selected threshold, and full test pair scores.
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": dim,
        "bottleneck": BOTTLENECK,
        "best_epoch": best_epoch,
        "validation_threshold": threshold,
        "validation_auc": best_auc,
    }, OUTPUT_DIR / "best_residual_adapter.pt")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame([{
        "best_epoch": best_epoch,
        "validation_auc": best_auc,
        "validation_threshold": threshold,
        "validation_f1": val_f1,
    }]).to_csv(OUTPUT_DIR / "validation_selection.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

    result = test["df"].copy()
    result["similarity"] = test_scores
    result["prediction"] = (test_scores >= threshold).astype(int)
    result.to_csv(OUTPUT_DIR / "test_pair_scores.csv", index=False)

    print("\nFinal test metrics (threshold selected on validation):")
    for key, value in test_metrics.items():
        print(f"{key}: {value}")
    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
