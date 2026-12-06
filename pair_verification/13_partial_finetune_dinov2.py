"""Experiment 7: Partial fine-tuning of the final DINOv2-Base transformer block.

Run from pair_verification:
    python 13_partial_finetune_dinov2.py

Uses the existing identity-separated pair CSVs. It loads images during training
because the backbone weights are updated; cached embeddings cannot be reused.
Blocks 1-11 and patch embeddings are frozen. Block 12, final LayerNorm, and a
small projection head are trainable.

The validation set selects the checkpoint and F1 threshold. The test set is
scored once after model selection. No test labels are used for training/tuning.
"""
from pathlib import Path
import copy
import random
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

ImageFile.LOAD_TRUNCATED_IMAGES = False
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results" / "partial_finetune_dinov2_block12"
TRAIN_FILE = DATA_DIR / "train_pairs.csv"
VAL_FILE = DATA_DIR / "validation_pairs.csv"
TEST_FILE = DATA_DIR / "test_pairs.csv"
MODEL_NAME = "facebook/dinov2-base"

SEED = 42
PAIR_BATCH_SIZE = 2       # 2 pairs = 4 images per forward pass on CPU
MAX_EPOCHS = 3            # initial smoke experiment; increase only after it works
PATIENCE = 2
BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-2
POSITIVE_MARGIN = 0.70
NEGATIVE_MARGIN = 0.25
GRAD_CLIP = 1.0
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_image_path(path_string):
    p = Path(str(path_string))
    if p.exists():
        return p
    # CSV paths may be relative to the project root (parent of pair_verification).
    candidate = ROOT.parent / p
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Cannot find image: {path_string}")


def load_pairs(path, split):
    if not path.exists():
        raise FileNotFoundError(f"Missing pair file: {path}")
    df = pd.read_csv(path)
    required = {"image1", "image2", "source_id1", "source_id2",
                "transformation1", "transformation2", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    for col in ("image1", "image2"):
        df[col] = df[col].astype(str).str.replace("\\", "/", regex=False)
    for col in ("source_id1", "source_id2"):
        df[col] = df[col].astype(str).str.strip().str.lstrip("0")
    for col in ("transformation1", "transformation2"):
        df[col] = df[col].fillna("unknown").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(df.label.unique()).issubset({0, 1}):
        raise ValueError(f"{split}: labels must be 0/1")
    # Verify source identities do not cross splits (also checked globally in main).
    return df


def verify_identity_splits(frames):
    ids = {name: set(df.source_id1) | set(df.source_id2)
           for name, df in frames.items()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = ids[a] & ids[b]
            if overlap:
                raise ValueError(f"Identity leakage between {a} and {b}: {sorted(overlap)[:5]}")
    print("Identity separation verified across train/validation/test.")


def load_image(path):
    with Image.open(resolve_image_path(path)) as im:
        return im.convert("RGB")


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


def make_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    backbone = AutoModel.from_pretrained(MODEL_NAME)
    # Freeze everything first.
    for p in backbone.parameters():
        p.requires_grad = False
    # Hugging Face Dinov2Model uses encoder.layer as its transformer block list.
    if not hasattr(backbone, "encoder") or not hasattr(backbone.encoder, "layer"):
        raise RuntimeError("Unexpected Hugging Face DINOv2 architecture: encoder.layer not found.")
    if len(backbone.encoder.layer) != 12:
        raise RuntimeError(f"Expected 12 DINOv2 blocks, found {len(backbone.encoder.layer)}.")
    for p in backbone.encoder.layer[-1].parameters():
        p.requires_grad = True
    # DINOv2 applies this final LayerNorm to the encoder output.
    if hasattr(backbone, "layernorm"):
        for p in backbone.layernorm.parameters():
            p.requires_grad = True
    head = PairProjectionHead().to(DEVICE)
    return processor, backbone.to(DEVICE), head


def set_train_modes(backbone, head):
    # Keep frozen modules in eval mode; activate dropout only in trainable components.
    backbone.eval()
    backbone.encoder.layer[-1].train()
    if hasattr(backbone, "layernorm"):
        backbone.layernorm.train()
    head.train()


def encode_images(images, processor, backbone, head):
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DEVICE)
    outputs = backbone(pixel_values=pixel_values, return_dict=True)
    cls = outputs.last_hidden_state[:, 0, :]
    return head(cls)


def pair_similarity(z):
    half = z.shape[0] // 2
    return (z[:half] * z[half:]).sum(dim=1)


def load_batch(df, indices):
    images_a, images_b, labels = [], [], []
    rows = df.iloc[indices]
    for row in rows.itertuples(index=False):
        images_a.append(load_image(row.image1))
        images_b.append(load_image(row.image2))
        labels.append(int(row.label))
    # Concatenate A then B so pair order is deterministic for pair_similarity.
    return images_a + images_b, torch.tensor(labels, dtype=torch.float32, device=DEVICE)


def pair_scores(df, processor, backbone, head, batch_size=4):
    backbone.eval(); head.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            part = df.iloc[start:end]
            a, b = [], []
            for row in part.itertuples(index=False):
                a.append(load_image(row.image1))
                b.append(load_image(row.image2))
            z = encode_images(a + b, processor, backbone, head)
            scores.extend(pair_similarity(z).cpu().numpy().tolist())
            if end % 500 < batch_size or end == len(df):
                print(f"  Scored {end:,}/{len(df):,} pairs", flush=True)
    return np.asarray(scores, dtype=np.float64)


def choose_threshold(y, scores):
    candidates = np.unique(scores)
    if len(candidates) > 2000:
        candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 2000)))
    best_f1, best_t = -1.0, float(candidates[0])
    for t in candidates:
        f1 = f1_score(y, scores >= t, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = float(f1), float(t)
    return best_t, best_f1


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "pairs": len(y), "threshold": threshold,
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
    if DEVICE.type == "cpu":
        print("CPU-only run: this will be slow. Begin with the 3-epoch test configuration.")

    frames = {
        "train": load_pairs(TRAIN_FILE, "train"),
        "validation": load_pairs(VAL_FILE, "validation"),
        "test": load_pairs(TEST_FILE, "test"),
    }
    verify_identity_splits(frames)
    train_df, val_df, test_df = frames["train"], frames["validation"], frames["test"]
    print(f"Pairs: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")

    processor, backbone, head = make_model()
    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    print(f"Trainable backbone parameters: {sum(p.numel() for p in backbone_params):,}")
    print(f"Trainable head parameters: {sum(p.numel() for p in head_params):,}")

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": BACKBONE_LR},
        {"params": head_params, "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)

    y_train = train_df.label.to_numpy(dtype=np.float32)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training pairs must contain both labels.")
    history, best_state, best_auc, best_epoch, stale = [], None, -1.0, 0, 0
    rng = np.random.default_rng(SEED)
    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        set_train_modes(backbone, head)
        order = rng.permutation(len(train_df))
        epoch_losses = []
        for start in range(0, len(order), PAIR_BATCH_SIZE):
            indices = order[start:start + PAIR_BATCH_SIZE]
            if len(indices) == 0:
                continue
            images, labels = load_batch(train_df, indices)
            z = encode_images(images, processor, backbone, head)
            sims = pair_similarity(z)
            pos_loss = F.relu(POSITIVE_MARGIN - sims).pow(2)
            neg_loss = F.relu(sims - NEGATIVE_MARGIN).pow(2)
            loss_each = torch.where(labels > 0.5, pos_loss, neg_loss)
            loss = loss_each.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + head_params, GRAD_CLIP)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

            if (start // PAIR_BATCH_SIZE + 1) % 500 == 0:
                print(f"  epoch {epoch}: processed {min(start + len(indices), len(order)):,}/{len(order):,} pairs")

        val_scores = pair_scores(val_df, processor, backbone, head, batch_size=4)
        val_y = val_df.label.to_numpy()
        val_auc = roc_auc_score(val_y, val_scores)
        val_threshold, val_f1 = choose_threshold(val_y, val_scores)
        mean_loss = float(np.mean(epoch_losses))
        history.append({"epoch": epoch, "train_loss": mean_loss,
                        "validation_auc": val_auc,
                        "validation_f1_at_selected_threshold": val_f1,
                        "validation_threshold": val_threshold})
        print(f"Epoch {epoch}/{MAX_EPOCHS} | loss={mean_loss:.5f} | val_auc={val_auc:.5f} | val_f1={val_f1:.5f} | elapsed={(time.time()-start_time)/60:.1f} min")

        if val_auc > best_auc + 1e-4:
            best_auc, best_epoch = val_auc, epoch
            best_state = {
                "backbone": copy.deepcopy(backbone.state_dict()),
                "head": copy.deepcopy(head.state_dict()),
            }
            stale = 0
            torch.save({"backbone_state_dict": best_state["backbone"],
                        "head_state_dict": best_state["head"],
                        "model_name": MODEL_NAME, "best_epoch": best_epoch,
                        "validation_auc": best_auc}, OUTPUT_DIR / "best_checkpoint.pt")
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"Early stopping. Best epoch: {best_epoch} (validation AUC={best_auc:.5f}).")
                break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was selected.")
    backbone.load_state_dict(best_state["backbone"])
    head.load_state_dict(best_state["head"])

    # Select threshold on validation only, then evaluate test exactly once.
    val_scores = pair_scores(val_df, processor, backbone, head, batch_size=4)
    threshold, val_f1 = choose_threshold(val_df.label.to_numpy(), val_scores)
    test_scores = pair_scores(test_df, processor, backbone, head, batch_size=4)
    test_metrics = metrics(test_df.label.to_numpy(), test_scores, threshold)

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame([{"best_epoch": best_epoch, "validation_auc": best_auc,
                   "validation_threshold": threshold, "validation_f1": val_f1}]
                 ).to_csv(OUTPUT_DIR / "validation_selection.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)
    result = test_df.copy()
    result["similarity"] = test_scores
    result["prediction"] = (test_scores >= threshold).astype(int)
    result.to_csv(OUTPUT_DIR / "test_pair_scores.csv", index=False)
    print("\nFinal test metrics (threshold selected using validation only):")
    for k, v in test_metrics.items():
        print(f"{k}: {v}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
