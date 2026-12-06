"""
Phase 5: Frozen multi-layer DINOv2 feature comparison.

Run from pair_verification:
    python 10_multilayer_dinov2.py

Compares CLS-token features from DINOv2 transformer layers 4, 8, and 12.
Also evaluates a concatenation of the three individually L2-normalized features.
No model training or test-set threshold tuning is performed.

Inputs:
    data/train_pairs.csv
    data/validation_pairs.csv
    data/test_pairs.csv

Outputs:
    results/multilayer_dinov2/
        multilayer_embeddings.npz
        validation_pair_scores_<representation>.csv
        test_pair_scores_<representation>.csv
        validation_thresholds.csv
        test_metrics.csv
        test_transformation_metrics.csv
"""

from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "multilayer_dinov2"

TRAIN_FILE = DATA_DIR / "train_pairs.csv"
VALIDATION_FILE = DATA_DIR / "validation_pairs.csv"
TEST_FILE = DATA_DIR / "test_pairs.csv"

MODEL_NAME = "facebook/dinov2-base"
LAYERS = (4, 8, 12)  # Hugging Face hidden_states: 1..12 are transformer blocks
BATCH_SIZE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pair_files():
    frames = {}
    for split, path in [
        ("train", TRAIN_FILE),
        ("validation", VALIDATION_FILE),
        ("test", TEST_FILE),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_csv(path)
        required = {
            "image1", "image2", "source_id1", "source_id2",
            "transformation1", "transformation2", "label"
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
        for col in ("image1", "image2"):
            df[col] = df[col].astype(str).str.replace("\\", "/", regex=False)
        for col in ("transformation1", "transformation2"):
            df[col] = df[col].fillna("unknown").astype(str)
        for col in ("source_id1", "source_id2"):
            df[col] = df[col].astype(str)
        df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
        if not set(df["label"].unique()).issubset({0, 1}):
            raise ValueError(f"{split}: labels must be 0/1")
        frames[split] = df

    # Identity separation is rechecked before any model evaluation.
    ids = {}
    for split, df in frames.items():
        ids[split] = set(df["source_id1"]) | set(df["source_id2"])
    if ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]:
        raise ValueError("Identity leakage detected across splits.")
    print("Identity separation verified.")
    return frames


def collect_unique_images(frames):
    records = {}
    for split, df in frames.items():
        for row in df.itertuples(index=False):
            for path, identity, transformation in (
                (row.image1, row.source_id1, row.transformation1),
                (row.image2, row.source_id2, row.transformation2),
            ):
                if path in records and records[path][0] != identity:
                    raise ValueError(f"Image maps to multiple identities: {path}")
                records[path] = (identity, transformation)
    return sorted(records)


def resolve_image_path(path_string):
    path = Path(path_string)
    if path.exists():
        return path
    # Pair CSVs normally contain absolute paths. This fallback supports
    # paths stored relative to the project root.
    project_root = ROOT.parent
    candidate = project_root / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Cannot find image: {path_string}\n"
        "Check the image paths recorded in the pair CSV files."
    )


def extract_features(image_paths):
    print(f"Loading {MODEL_NAME} on {DEVICE}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    features = {layer: {} for layer in LAYERS}
    start = time.time()

    for start_idx in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start_idx:start_idx + BATCH_SIZE]
        images = []
        for p in batch_paths:
            with Image.open(resolve_image_path(p)) as img:
                images.append(img.convert("RGB"))

        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)

        if outputs.hidden_states is None:
            raise RuntimeError("Model did not return hidden_states.")
        for layer in LAYERS:
            # hidden_states[0] is embedding output; [1..12] are block outputs.
            cls = outputs.hidden_states[layer][:, 0, :]
            cls = F.normalize(cls, p=2, dim=1).cpu().numpy().astype(np.float32)
            for p, vector in zip(batch_paths, cls):
                features[layer][p] = vector

        done = min(start_idx + len(batch_paths), len(image_paths))
        if done % 100 < BATCH_SIZE or done == len(image_paths):
            elapsed = time.time() - start
            print(f"Extracted {done:,}/{len(image_paths):,} images ({elapsed/60:.1f} min)")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return features


def build_representations(layer_features, image_paths):
    reps = {}
    for layer in LAYERS:
        reps[f"layer_{layer}"] = layer_features[layer]

    # Equal contribution from layers 4, 8, and 12. Each layer is normalized
    # before concatenation so no layer dominates merely due to vector scale.
    reps["concat_4_8_12"] = {
        p: np.concatenate([layer_features[layer][p] for layer in LAYERS]).astype(np.float32)
        for p in image_paths
    }
    return reps


def pair_scores(df, embeddings):
    e1 = np.stack([embeddings[p] for p in df["image1"]])
    e2 = np.stack([embeddings[p] for p in df["image2"]])
    scores = np.sum(e1 * e2, axis=1)
    out = df.copy()
    out["similarity"] = scores
    return out


def best_f1_threshold(df):
    y = df["label"].to_numpy()
    scores = df["similarity"].to_numpy()
    candidates = np.unique(scores)
    if len(candidates) > 5000:
        candidates = np.unique(np.quantile(candidates, np.linspace(0, 1, 5000)))
    best_t, best_f1 = float(candidates[0]), -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        value = f1_score(y, pred, zero_division=0)
        if value > best_f1:
            best_t, best_f1 = float(threshold), float(value)
    return best_t, best_f1


def calculate_metrics(df, threshold):
    y = df["label"].to_numpy()
    scores = df["similarity"].to_numpy()
    pred = (scores >= threshold).astype(int)
    return {
        "pairs": len(df),
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan,
    }


def transformation_metrics(df, threshold, representation):
    rows = []
    categories = sorted(set(df["transformation1"]) | set(df["transformation2"]))
    categories = [
        c for c in categories
        if c.lower() not in {"original", "none", "unknown", "nan", ""}
    ]
    for category in categories:
        mask = (
            df["transformation1"].str.contains(category, case=False, regex=False)
            | df["transformation2"].str.contains(category, case=False, regex=False)
        )
        subset = df[mask]
        if len(subset) and subset["label"].nunique() == 2:
            row = calculate_metrics(subset, threshold)
            row["representation"] = representation
            row["group"] = category
            rows.append(row)

    diffusion_mask = (
        df["transformation1"].str.contains("DiffusionImg2Img", case=False, regex=False)
        | df["transformation2"].str.contains("DiffusionImg2Img", case=False, regex=False)
    )
    subset = df[diffusion_mask]
    if len(subset) and subset["label"].nunique() == 2:
        row = calculate_metrics(subset, threshold)
        row["representation"] = representation
        row["group"] = "ALL_DIFFUSION_INVOLVED"
        rows.append(row)
    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_pair_files()
    image_paths = collect_unique_images(frames)
    print(f"Unique images required by pair splits: {len(image_paths):,}")

    layer_features = extract_features(image_paths)
    representations = build_representations(layer_features, image_paths)

    # Save all layer embeddings in one compressed archive.
    archive = {}
    for layer in LAYERS:
        for path, vector in layer_features[layer].items():
            archive[f"L{layer}::{path}"] = vector
    np.savez_compressed(OUTPUT_DIR / "multilayer_embeddings.npz", **archive)
    print("Saved multilayer_embeddings.npz")

    threshold_rows, overall_rows, subgroup_rows = [], [], []
    for name, embeddings in representations.items():
        val_scores = pair_scores(frames["validation"], embeddings)
        test_scores = pair_scores(frames["test"], embeddings)

        threshold, val_f1 = best_f1_threshold(val_scores)
        val_scores.to_csv(OUTPUT_DIR / f"validation_pair_scores_{name}.csv", index=False)
        test_scores.to_csv(OUTPUT_DIR / f"test_pair_scores_{name}.csv", index=False)

        threshold_rows.append({
            "representation": name,
            "validation_threshold": threshold,
            "validation_f1": val_f1,
        })
        overall = calculate_metrics(test_scores, threshold)
        overall["representation"] = name
        overall_rows.append(overall)
        subgroup_rows.extend(transformation_metrics(test_scores, threshold, name))

        print(
            f"{name}: threshold={threshold:.6f}, "
            f"test AUC={overall['roc_auc']:.4f}, "
            f"F1={overall['f1']:.4f}, accuracy={overall['accuracy']:.4f}"
        )

    pd.DataFrame(threshold_rows).to_csv(OUTPUT_DIR / "validation_thresholds.csv", index=False)
    pd.DataFrame(overall_rows).to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(
        OUTPUT_DIR / "test_transformation_metrics.csv", index=False
    )

    print("\nCompleted. Thresholds were selected on validation only.")
    print(f"Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
