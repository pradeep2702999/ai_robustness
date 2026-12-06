"""
Phase 3: Diffusion-aware Siamese projection-head training on cached DINOv2 embeddings.

Run from:
  C:\\Users\\prade\\ai_robust\\pair_verification

Expected inputs:
  data/train_pairs.csv
  data/validation_pairs.csv
  data/test_pairs.csv
  results/dinov2_embeddings.npz

Model:
  Frozen cached DINOv2 embeddings (768-D)
  Shared projection head: 768 -> 512 -> 256
  L2-normalized output embeddings
  Contrastive loss with cosine distance

Training-only weighting:
  Positive pair involving DiffusionImg2Img_0.4: weight 2.0
  Positive pair involving DiffusionImg2Img_0.6: weight 3.0
  Other positive pairs (including 0.2): weight 1.0
  Negative-pair loss remains unweighted.

Validation:
  Unweighted validation loss for early stopping.
  Select threshold by maximum validation F1.
  Apply that threshold unchanged to test data.

Outputs:
  results/siamese_diffusion_aware/
    best_siamese_projection.pt
    training_history.csv
    validation_threshold.csv
    validation_metrics.csv
    test_metrics.csv
    test_pair_scores.csv
    test_transformation_metrics.csv

This is a first controlled experiment. It does not fine-tune the DINOv2
backbone and does not use test data for training, mining, or threshold choice.
"""

from pathlib import Path
import copy
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# Resolve paths relative to this script's directory.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "siamese_diffusion_aware"
EMBEDDING_FILE = RESULTS_DIR / "dinov2_embeddings.npz"

TRAIN_FILE = DATA_DIR / "train_pairs.csv"
VALIDATION_FILE = DATA_DIR / "validation_pairs.csv"
TEST_FILE = DATA_DIR / "test_pairs.csv"

SEED = 42
BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
MARGIN = 0.5
PATIENCE = 5
NUM_WORKERS = 0

# Positive-pair importance weights. If both 0.4 and 0.6 appear in a pair,
# the larger weight is used.
DIFFUSION_WEIGHTS = {
    "0.4": 2.0,
    "0.6": 3.0,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_files():
    required = [TRAIN_FILE, VALIDATION_FILE, TEST_FILE, EMBEDDING_FILE]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required input files:\n" + "\n".join(missing))


def load_embedding_cache(path):
    print(f"Loading cached embeddings: {path}")
    archive = np.load(path)
    embeddings = {}
    for key in archive.files:
        vector = np.asarray(archive[key], dtype=np.float32)
        if vector.shape != (768,):
            raise ValueError(f"Expected 768-D embedding for {key}; got {vector.shape}")
        # Normalize cached feature vectors before projection.
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        embeddings[key.replace("\\", "/")] = vector
    archive.close()
    print(f"Loaded {len(embeddings):,} embeddings.")
    return embeddings


def load_pairs(path, split_name, embedding_cache):
    df = pd.read_csv(path)
    required_cols = {
        "image1", "image2", "transformation1", "transformation2", "label"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    df = df.copy()
    df["image1"] = df["image1"].astype(str).str.replace("\\", "/", regex=False)
    df["image2"] = df["image2"].astype(str).str.replace("\\", "/", regex=False)
    df["transformation1"] = df["transformation1"].fillna("unknown").astype(str)
    df["transformation2"] = df["transformation2"].fillna("unknown").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{split_name}: labels must be 0 or 1.")

    missing_paths = sorted(
        (set(df["image1"]) | set(df["image2"])) - set(embedding_cache)
    )
    if missing_paths:
        raise KeyError(
            f"{split_name}: {len(missing_paths)} image paths have no cached embedding. "
            f"Examples: {missing_paths[:5]}"
        )

    print(
        f"{split_name}: {len(df):,} pairs | "
        f"positive={(df['label'] == 1).sum():,} | "
        f"negative={(df['label'] == 0).sum():,}"
    )
    return df


def pair_weight(row):
    """Apply extra weight only to positive pairs involving diffusion 0.4/0.6."""
    if int(row["label"]) != 1:
        return 1.0

    names = (row["transformation1"], row["transformation2"])
    weight = 1.0
    for name in names:
        for strength, value in DIFFUSION_WEIGHTS.items():
            token = f"DiffusionImg2Img_{strength}"
            if token.lower() in str(name).lower():
                weight = max(weight, value)
    return weight


class PairDataset(Dataset):
    def __init__(self, df, embedding_cache, apply_diffusion_weights=False):
        self.df = df.reset_index(drop=True)
        self.cache = embedding_cache
        self.apply_diffusion_weights = apply_diffusion_weights

        self.x1 = np.stack([self.cache[p] for p in self.df["image1"]])
        self.x2 = np.stack([self.cache[p] for p in self.df["image2"]])
        self.labels = self.df["label"].to_numpy(dtype=np.float32)

        if apply_diffusion_weights:
            self.weights = self.df.apply(pair_weight, axis=1).to_numpy(dtype=np.float32)
        else:
            self.weights = np.ones(len(self.df), dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.x1[idx]),
            torch.from_numpy(self.x2[idx]),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.tensor(self.weights[idx], dtype=torch.float32),
        )


class ProjectionHead(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, output_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.network(x), p=2, dim=1)


def contrastive_loss(z1, z2, labels, positive_weights=None, margin=0.5):
    similarity = F.cosine_similarity(z1, z2, dim=1)
    distance = 1.0 - similarity

    positive_loss = labels * distance.pow(2)
    negative_loss = (1.0 - labels) * F.relu(margin - distance).pow(2)

    if positive_weights is not None:
        positive_loss = positive_weights * positive_loss

    # Mean over examples. Negative loss is never upweighted.
    return (positive_loss + negative_loss).mean()


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_items = 0
    all_labels = []
    all_scores = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x1, x2, labels, weights in loader:
            x1 = x1.to(DEVICE)
            x2 = x2.to(DEVICE)
            labels = labels.to(DEVICE)
            weights = weights.to(DEVICE)

            z1 = model(x1)
            z2 = model(x2)
            loss = contrastive_loss(
                z1, z2, labels,
                positive_weights=weights if training else None,
                margin=MARGIN,
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = len(labels)
            total_loss += loss.item() * batch_size
            total_items += batch_size

            similarities = F.cosine_similarity(z1, z2, dim=1)
            all_labels.append(labels.detach().cpu().numpy())
            all_scores.append(similarities.detach().cpu().numpy())

    y = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    return total_loss / max(total_items, 1), y, scores


def select_threshold(y, scores):
    candidates = np.unique(scores)
    if len(candidates) > 5000:
        candidates = np.quantile(candidates, np.linspace(0, 1, 5000))

    best_threshold = float(candidates[0])
    best_f1 = -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        current_f1 = f1_score(y, pred, zero_division=0)
        if current_f1 > best_f1:
            best_f1 = float(current_f1)
            best_threshold = float(threshold)
    return best_threshold, best_f1


def metrics_for_subset(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "pairs": int(len(y)),
        "positive_pairs": int((y == 1).sum()),
        "negative_pairs": int((y == 0).sum()),
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan,
    }


def save_split_scores(df, y, scores, path):
    output = df.copy()
    output["siamese_similarity"] = scores
    output.to_csv(path, index=False)


def transformation_metrics(df, scores, threshold):
    work = df.copy()
    work["_score"] = scores
    rows = []

    def add_group(name, subset):
        if len(subset) == 0 or subset["label"].nunique() < 2:
            return
        result = metrics_for_subset(
            subset["label"].to_numpy(),
            subset["_score"].to_numpy(),
            threshold,
        )
        result["group"] = name
        rows.append(result)

    add_group("OVERALL", work)

    categories = sorted(
        set(work["transformation1"].unique()) |
        set(work["transformation2"].unique())
    )
    for category in categories:
        mask = (
            work["transformation1"].str.contains(str(category), case=False, regex=False)
            | work["transformation2"].str.contains(str(category), case=False, regex=False)
        )
        add_group(str(category), work[mask])

    diffusion_mask = (
        work["transformation1"].str.contains("DiffusionImg2Img", case=False, regex=False)
        | work["transformation2"].str.contains("DiffusionImg2Img", case=False, regex=False)
    )
    add_group("ALL_DIFFUSION_INVOLVED", work[diffusion_mask])

    return pd.DataFrame(rows)


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validate_files()

    print(f"Device: {DEVICE}")
    print("Loading embeddings and pair files...")
    cache = load_embedding_cache(EMBEDDING_FILE)

    train_df = load_pairs(TRAIN_FILE, "train", cache)
    val_df = load_pairs(VALIDATION_FILE, "validation", cache)
    test_df = load_pairs(TEST_FILE, "test", cache)

    train_dataset = PairDataset(train_df, cache, apply_diffusion_weights=True)
    val_dataset = PairDataset(val_df, cache, apply_diffusion_weights=False)
    test_dataset = PairDataset(test_df, cache, apply_diffusion_weights=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )

    # Print actual weighting distribution for auditability.
    weight_counts = pd.Series(train_dataset.weights).value_counts().sort_index()
    print("\nTraining positive-pair weighting counts:")
    print(weight_counts.to_string())
    print("Negative pairs retain weight 1.0.")

    model = ProjectionHead().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    print("\nStarting Siamese projection-head training...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, _, _ = run_epoch(model, train_loader, optimizer)
        val_loss, _, _ = run_epoch(model, val_loader)

        history.append({
            "epoch": epoch,
            "train_weighted_loss": train_loss,
            "validation_unweighted_loss": val_loss,
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train weighted loss={train_loss:.6f} | "
            f"validation loss={val_loss:.6f}"
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    checkpoint_path = OUTPUT_DIR / "best_siamese_projection.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": 768,
        "hidden_dim": 512,
        "output_dim": 256,
        "margin": MARGIN,
        "diffusion_weights": DIFFUSION_WEIGHTS,
        "seed": SEED,
        "best_validation_loss": best_val_loss,
    }, checkpoint_path)

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    # Validation threshold selection only.
    _, val_y, val_scores = run_epoch(model, val_loader)
    threshold, val_best_f1 = select_threshold(val_y, val_scores)
    val_metrics = metrics_for_subset(val_y, val_scores, threshold)

    pd.DataFrame([{
        "threshold_selected_on_validation": threshold,
        "validation_best_f1": val_best_f1,
        "validation_roc_auc": val_metrics["roc_auc"],
        "selection_method": "maximum validation F1",
    }]).to_csv(OUTPUT_DIR / "validation_threshold.csv", index=False)

    pd.DataFrame([val_metrics]).to_csv(
        OUTPUT_DIR / "validation_metrics.csv", index=False
    )

    # One final test evaluation with the fixed validation-selected threshold.
    _, test_y, test_scores = run_epoch(model, test_loader)
    test_metrics = metrics_for_subset(test_y, test_scores, threshold)
    pd.DataFrame([test_metrics]).to_csv(
        OUTPUT_DIR / "test_metrics.csv", index=False
    )

    save_split_scores(
        test_df, test_y, test_scores,
        OUTPUT_DIR / "test_pair_scores.csv"
    )

    per_transform = transformation_metrics(test_df, test_scores, threshold)
    per_transform.to_csv(
        OUTPUT_DIR / "test_transformation_metrics.csv", index=False
    )

    print("\n" + "=" * 68)
    print("SIAMESE MODEL RESULTS")
    print("=" * 68)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Validation F1 at selected threshold: {val_best_f1:.4f}")
    print("\nTEST METRICS:")
    for key, value in test_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nTEST TRANSFORMATION METRICS:")
    print(per_transform.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nTraining complete. Outputs saved to:\n{OUTPUT_DIR}")
    print("Compare these results with the original DINOv2 baseline on the same test pairs.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
