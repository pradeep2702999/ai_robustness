"""
Phase 4 / Experiment 2:
Regularised supervised contrastive learning on frozen DINOv2 embeddings.

Run from pair_verification:
    python 09_train_supervised_contrastive.py

Inputs:
    data/train_pairs.csv
    data/validation_pairs.csv
    data/test_pairs.csv
    results/dinov2_embeddings.npz

Method:
- Reconstruct unique image-to-identity mappings from pair CSV endpoints.
- Train only on identities in train_pairs.csv.
- Each training batch contains P identities x K images per identity.
- Images are sampled with extra probability for DiffusionImg2Img_0.4 and _0.6.
- Supervised contrastive loss pulls same-identity embeddings together.
- Anchor loss is weighted for diffusion 0.4 and 0.6.
- Projection head includes dropout and weight decay.
- Validation identities are used for early stopping and threshold selection.
- Test identities are used only for final evaluation.

Outputs:
    results/supcon_diffusion_aware/
        best_supcon_projection.pt
        training_history.csv
        validation_threshold.csv
        validation_metrics.csv
        test_metrics.csv
        test_pair_scores.csv
        test_transformation_metrics.csv
        validation_identity_loss.txt

This script does not fine-tune DINOv2 and does not use test data for training.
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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "supcon_diffusion_aware"
EMBEDDING_FILE = RESULTS_DIR / "dinov2_embeddings.npz"

TRAIN_FILE = DATA_DIR / "train_pairs.csv"
VALIDATION_FILE = DATA_DIR / "validation_pairs.csv"
TEST_FILE = DATA_DIR / "test_pairs.csv"

SEED = 42
INPUT_DIM = 768
HIDDEN_DIM = 512
OUTPUT_DIM = 256
DROPOUT = 0.20
TEMPERATURE = 0.07
BATCH_IDENTITIES = 14
IMAGES_PER_IDENTITY = 4
STEPS_PER_EPOCH = 20
MAX_EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5
NUM_WORKERS = 0

# Used for both within-identity image sampling and anchor-loss importance.
DIFFUSION_WEIGHTS = {"0.4": 2.0, "0.6": 3.0}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_embedding_cache():
    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(f"Missing embeddings: {EMBEDDING_FILE}")
    archive = np.load(EMBEDDING_FILE)
    cache = {}
    for key in archive.files:
        vector = np.asarray(archive[key], dtype=np.float32)
        if vector.shape != (INPUT_DIM,):
            raise ValueError(f"{key}: expected shape ({INPUT_DIM},), got {vector.shape}")
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        cache[key.replace("\\", "/")] = vector
    archive.close()
    print(f"Loaded {len(cache):,} cached DINOv2 embeddings.")
    return cache


def read_pair_csv(path, split_name, cache):
    if not path.exists():
        raise FileNotFoundError(f"Missing pair file: {path}")
    df = pd.read_csv(path)
    required = {
        "image1", "image2", "source_id1", "source_id2",
        "transformation1", "transformation2", "label"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")

    df = df.copy()
    for col in ["image1", "image2"]:
        df[col] = df[col].astype(str).str.replace("\\", "/", regex=False)
    for col in ["transformation1", "transformation2"]:
        df[col] = df[col].fillna("unknown").astype(str)
    df["source_id1"] = df["source_id1"].astype(str)
    df["source_id2"] = df["source_id2"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{split_name}: labels must be 0/1.")

    missing_images = sorted(
        (set(df["image1"]) | set(df["image2"])) - set(cache)
    )
    if missing_images:
        raise KeyError(
            f"{split_name}: {len(missing_images)} paths missing from embedding cache; "
            f"examples: {missing_images[:5]}"
        )

    print(
        f"{split_name}: {len(df):,} pairs, "
        f"{df['source_id1'].nunique()} source IDs in source_id1"
    )
    return df


def build_image_records(df, split_name):
    """Create one row per image and ensure each image maps to one identity."""
    records = {}
    for row in df.itertuples(index=False):
        endpoints = [
            (row.image1, row.source_id1, row.transformation1),
            (row.image2, row.source_id2, row.transformation2),
        ]
        for image_path, source_id, transformation in endpoints:
            if image_path in records and records[image_path]["identity"] != source_id:
                raise ValueError(
                    f"{split_name}: image {image_path} maps to multiple identities."
                )
            records[image_path] = {
                "path": image_path,
                "identity": source_id,
                "transformation": transformation,
            }
    return pd.DataFrame(records.values())


def verify_identity_separation(train_records, val_records, test_records):
    train_ids = set(train_records["identity"])
    val_ids = set(val_records["identity"])
    test_ids = set(test_records["identity"])

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Identity leakage detected between train/validation/test.")
    print(
        "Identity separation verified: "
        f"train={len(train_ids)}, validation={len(val_ids)}, test={len(test_ids)}"
    )


def diffusion_weight(transformation):
    name = str(transformation).lower()
    for strength, weight in DIFFUSION_WEIGHTS.items():
        if f"diffusionimg2img_{strength}" in name:
            return weight
    return 1.0


def make_identity_groups(records, cache):
    groups = {}
    for identity, group in records.groupby("identity"):
        paths = group["path"].tolist()
        vectors = np.stack([cache[p] for p in paths])
        transformations = group["transformation"].tolist()
        weights = np.asarray(
            [diffusion_weight(t) for t in transformations], dtype=np.float64
        )
        groups[str(identity)] = {
            "paths": paths,
            "vectors": vectors,
            "transformations": transformations,
            "sampling_weights": weights / weights.sum(),
            "anchor_weights": np.asarray(
                [diffusion_weight(t) for t in transformations], dtype=np.float32
            ),
        }
    return groups


def sample_training_batch(groups, identity_count, images_per_identity):
    identities = random.sample(list(groups.keys()), identity_count)
    vectors, labels, anchor_weights = [], [], []

    for identity in identities:
        group = groups[identity]
        n = len(group["paths"])
        if n < images_per_identity:
            raise ValueError(
                f"Identity {identity} has only {n} images; "
                f"need {images_per_identity}."
            )
        indices = np.random.choice(
            n, size=images_per_identity, replace=False,
            p=group["sampling_weights"]
        )
        vectors.extend(group["vectors"][indices])
        labels.extend([identity] * images_per_identity)
        anchor_weights.extend(group["anchor_weights"][indices])

    x = torch.tensor(np.stack(vectors), dtype=torch.float32, device=DEVICE)
    identity_labels = labels
    weights = torch.tensor(anchor_weights, dtype=torch.float32, device=DEVICE)
    return x, identity_labels, weights


class ProjectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM),
        )

    def forward(self, x):
        return F.normalize(self.network(x), p=2, dim=1)


def supervised_contrastive_loss(features, identity_labels, anchor_weights=None):
    """
    Supervised contrastive objective.
    Each anchor uses all other same-identity samples in its batch as positives.
    """
    batch_size = features.shape[0]
    if batch_size < 2:
        raise ValueError("SupCon batch must contain at least two samples.")

    logits = torch.matmul(features, features.T) / TEMPERATURE
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    labels = torch.tensor(
        [hash(x) for x in identity_labels],
        dtype=torch.long,
        device=features.device
    )
    positive_mask = labels.unsqueeze(0).eq(labels.unsqueeze(1)).float()

    self_mask = torch.ones_like(positive_mask)
    self_mask.fill_diagonal_(0)
    positive_mask = positive_mask * self_mask

    exp_logits = torch.exp(logits) * self_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

    positive_counts = positive_mask.sum(dim=1)
    valid = positive_counts > 0
    per_anchor = -(
        (positive_mask * log_prob).sum(dim=1) /
        positive_counts.clamp_min(1.0)
    )

    if not torch.any(valid):
        raise ValueError("No positive pairs in SupCon batch.")

    if anchor_weights is None:
        weights = torch.ones_like(per_anchor)
    else:
        weights = anchor_weights

    weights = weights * valid.float()
    return (per_anchor * weights).sum() / weights.sum().clamp_min(1e-12)


def validation_supcon_loss(model, groups):
    """Evaluate all validation images together, without diffusion reweighting."""
    model.eval()
    vectors = []
    identities = []
    with torch.no_grad():
        for identity, group in groups.items():
            vectors.append(group["vectors"])
            identities.extend([identity] * len(group["vectors"]))
        x = torch.tensor(
            np.concatenate(vectors), dtype=torch.float32, device=DEVICE
        )
        z = model(x)
        loss = supervised_contrastive_loss(z, identities, anchor_weights=None)
    return float(loss.item())


def encode_paths(model, paths, cache, batch_size=512):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            x = torch.tensor(
                np.stack([cache[p] for p in batch_paths]),
                dtype=torch.float32,
                device=DEVICE
            )
            outputs.append(model(x).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def build_encoded_lookup(model, all_records, cache):
    paths = all_records["path"].tolist()
    vectors = encode_paths(model, paths, cache)
    return {path: vectors[i] for i, path in enumerate(paths)}


def pair_scores(df, encoded):
    z1 = np.stack([encoded[p] for p in df["image1"]])
    z2 = np.stack([encoded[p] for p in df["image2"]])
    return np.sum(z1 * z2, axis=1)


def select_threshold(labels, scores):
    candidates = np.unique(scores)
    if len(candidates) > 5000:
        candidates = np.quantile(scores, np.linspace(0, 1, 5000))
    best_threshold, best_f1 = float(candidates[0]), -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        score = f1_score(labels, pred, zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return best_threshold, best_f1


def calculate_metrics(labels, scores, threshold):
    predictions = (scores >= threshold).astype(int)
    return {
        "pairs": int(len(labels)),
        "positive_pairs": int((labels == 1).sum()),
        "negative_pairs": int((labels == 0).sum()),
        "threshold": float(threshold),
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": (
            roc_auc_score(labels, scores)
            if len(np.unique(labels)) == 2 else np.nan
        ),
    }


def transformation_metrics(df, scores, threshold):
    work = df.copy()
    work["_score"] = scores
    rows = []

    def add(name, subset):
        if len(subset) and subset["label"].nunique() == 2:
            result = calculate_metrics(
                subset["label"].to_numpy(),
                subset["_score"].to_numpy(),
                threshold
            )
            result["group"] = name
            rows.append(result)

    add("OVERALL", work)

    categories = sorted(
        set(work["transformation1"].unique()) |
        set(work["transformation2"].unique())
    )
    for category in categories:
        mask = (
            work["transformation1"].str.contains(str(category), case=False, regex=False)
            | work["transformation2"].str.contains(str(category), case=False, regex=False)
        )
        add(str(category), work[mask])

    diffusion_mask = (
        work["transformation1"].str.contains("DiffusionImg2Img", case=False, regex=False)
        | work["transformation2"].str.contains("DiffusionImg2Img", case=False, regex=False)
    )
    add("ALL_DIFFUSION_INVOLVED", work[diffusion_mask])
    return pd.DataFrame(rows)


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not all(p.exists() for p in [TRAIN_FILE, VALIDATION_FILE, TEST_FILE]):
        raise FileNotFoundError("One or more pair CSV files are missing.")

    print(f"Device: {DEVICE}")
    cache = load_embedding_cache()

    train_pairs = read_pair_csv(TRAIN_FILE, "train", cache)
    val_pairs = read_pair_csv(VALIDATION_FILE, "validation", cache)
    test_pairs = read_pair_csv(TEST_FILE, "test", cache)

    train_records = build_image_records(train_pairs, "train")
    val_records = build_image_records(val_pairs, "validation")
    test_records = build_image_records(test_pairs, "test")
    verify_identity_separation(train_records, val_records, test_records)

    train_groups = make_identity_groups(train_records, cache)
    val_groups = make_identity_groups(val_records, cache)

    if len(train_groups) < BATCH_IDENTITIES:
        raise ValueError(
            f"Need at least {BATCH_IDENTITIES} train identities; got {len(train_groups)}."
        )

    model = ProjectionHead().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    history = []
    best_val = float("inf")
    best_state = None
    patience_counter = 0

    print("\nTraining configuration:")
    print(f"  identities per batch: {BATCH_IDENTITIES}")
    print(f"  images per identity: {IMAGES_PER_IDENTITY}")
    print(f"  batches per epoch: {STEPS_PER_EPOCH}")
    print(f"  temperature: {TEMPERATURE}")
    print(f"  dropout: {DROPOUT}")
    print(f"  diffusion weights: {DIFFUSION_WEIGHTS}")

    print("\nStarting supervised contrastive training...")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running = []

        for step in range(STEPS_PER_EPOCH):
            x, identity_labels, anchor_weights = sample_training_batch(
                train_groups, BATCH_IDENTITIES, IMAGES_PER_IDENTITY
            )
            optimizer.zero_grad(set_to_none=True)
            z = model(x)
            loss = supervised_contrastive_loss(
                z, identity_labels, anchor_weights=anchor_weights
            )
            loss.backward()
            optimizer.step()
            running.append(float(loss.item()))

        train_loss = float(np.mean(running))
        val_loss = validation_supcon_loss(model, val_groups)
        history.append({
            "epoch": epoch,
            "train_supcon_loss": train_loss,
            "validation_supcon_loss": val_loss,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train SupCon loss={train_loss:.6f} | "
            f"validation SupCon loss={val_loss:.6f}"
        )

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"Early stopping after epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()

    checkpoint = OUTPUT_DIR / "best_supcon_projection.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "output_dim": OUTPUT_DIM,
        "dropout": DROPOUT,
        "temperature": TEMPERATURE,
        "diffusion_weights": DIFFUSION_WEIGHTS,
        "seed": SEED,
        "best_validation_supcon_loss": best_val,
    }, checkpoint)

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv", index=False
    )
    (OUTPUT_DIR / "validation_identity_loss.txt").write_text(
        f"Best validation supervised contrastive loss: {best_val:.8f}\n",
        encoding="utf-8"
    )

    # Encode validation and test images using the selected checkpoint.
    val_encoded = build_encoded_lookup(model, val_records, cache)
    test_encoded = build_encoded_lookup(model, test_records, cache)

    val_scores = pair_scores(val_pairs, val_encoded)
    val_labels = val_pairs["label"].to_numpy()
    threshold, val_f1 = select_threshold(val_labels, val_scores)
    val_metrics = calculate_metrics(val_labels, val_scores, threshold)

    pd.DataFrame([{
        "threshold_selected_on_validation": threshold,
        "validation_best_f1": val_f1,
        "validation_roc_auc": val_metrics["roc_auc"],
        "selection_method": "maximum validation F1",
    }]).to_csv(OUTPUT_DIR / "validation_threshold.csv", index=False)
    pd.DataFrame([val_metrics]).to_csv(
        OUTPUT_DIR / "validation_metrics.csv", index=False
    )

    # Final test evaluation only after model and threshold are fixed.
    test_scores = pair_scores(test_pairs, test_encoded)
    test_labels = test_pairs["label"].to_numpy()
    test_metrics = calculate_metrics(test_labels, test_scores, threshold)
    pd.DataFrame([test_metrics]).to_csv(
        OUTPUT_DIR / "test_metrics.csv", index=False
    )

    test_output = test_pairs.copy()
    test_output["supcon_similarity"] = test_scores
    test_output.to_csv(OUTPUT_DIR / "test_pair_scores.csv", index=False)

    by_transform = transformation_metrics(test_pairs, test_scores, threshold)
    by_transform.to_csv(
        OUTPUT_DIR / "test_transformation_metrics.csv", index=False
    )

    print("\n" + "=" * 68)
    print("SUPERVISED CONTRASTIVE MODEL RESULTS")
    print("=" * 68)
    print(f"Best validation SupCon loss: {best_val:.6f}")
    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Validation F1 at selected threshold: {val_f1:.4f}")
    print("\nTEST METRICS:")
    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    print("\nTEST TRANSFORMATION METRICS:")
    print(by_transform.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCompleted. Results saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
