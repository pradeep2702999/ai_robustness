
from pathlib import Path
import pandas as pd
import numpy as np
import torch

from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT / "pair_verification" / "data"
RESULT_DIR = PROJECT / "pair_verification" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "facebook/dinov2-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CACHE_PATH = RESULT_DIR / "dinov2_embeddings.npz"

print("Device:", DEVICE)
print("Project:", PROJECT)

# ============================================================
# LOAD OR EXTRACT DINOV2 EMBEDDINGS
# ============================================================

embedding_cache = {}

if CACHE_PATH.exists():

    print("\nExisting DINOv2 embedding cache found.")
    print("Loading:", CACHE_PATH)

    archive = np.load(CACHE_PATH, allow_pickle=True)

    embedding_cache = {
        key: archive[key].astype(np.float32)
        for key in archive.files
    }

    print("Loaded embeddings:", len(embedding_cache))

else:

    print("\nNo embedding cache found. Extracting embeddings...")

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()

    print("DINOv2 loaded successfully.")

    manifest = pd.read_csv(
        DATA_DIR / "image_manifest.csv",
        dtype={"source_id": str}
    )

    @torch.inference_mode()
    def extract_embedding(image_path):

        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        # DINOv2 CLS-token representation
        embedding = outputs.last_hidden_state[:, 0, :]

        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding.squeeze(0).cpu().numpy()

    for row in tqdm(
        manifest.itertuples(index=False),
        total=len(manifest),
        desc="Extracting embeddings"
    ):

        image_path = PROJECT / row.relative_path

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        embedding_cache[row.relative_path] = (
            extract_embedding(image_path)
        )

    np.savez_compressed(
        CACHE_PATH,
        **embedding_cache
    )

    print("Embeddings saved:", CACHE_PATH)

# ============================================================
# EVALUATE IMAGE PAIRS
# ============================================================

def evaluate_pairs(split_name):

    pairs_path = DATA_DIR / f"{split_name}_pairs.csv"

    pairs = pd.read_csv(
        pairs_path,
        dtype={
            "source_id1": str,
            "source_id2": str
        }
    )

    required_columns = [
        "image1",
        "image2",
        "label"
    ]

    for column in required_columns:
        if column not in pairs.columns:
            raise ValueError(
                f"Missing column '{column}' in {pairs_path}"
            )

    scores = []

    for row in tqdm(
        pairs.itertuples(index=False),
        total=len(pairs),
        desc=f"Evaluating {split_name} pairs"
    ):

        if row.image1 not in embedding_cache:
            raise KeyError(
                f"Missing embedding: {row.image1}"
            )

        if row.image2 not in embedding_cache:
            raise KeyError(
                f"Missing embedding: {row.image2}"
            )

        emb1 = embedding_cache[row.image1]
        emb2 = embedding_cache[row.image2]

        similarity = float(np.dot(emb1, emb2))

        scores.append(similarity)

    pairs["similarity"] = scores

    output_path = (
        RESULT_DIR / f"{split_name}_baseline_scores.csv"
    )

    pairs.to_csv(output_path, index=False)

    print(f"\n{split_name.upper()} scores saved:")
    print(output_path)

    return pairs


train_results = evaluate_pairs("train")
val_results = evaluate_pairs("validation")
test_results = evaluate_pairs("test")

# ============================================================
# SELECT OPTIMAL THRESHOLD USING VALIDATION ONLY
# ============================================================

y_val = val_results["label"].to_numpy(dtype=int)
s_val = val_results["similarity"].to_numpy(dtype=float)

fpr, tpr, thresholds = roc_curve(
    y_val,
    s_val
)

validation_auc = roc_auc_score(
    y_val,
    s_val
)

f1_values = []

for threshold in thresholds:

    predictions = (
        s_val >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1_values.append(score)

best_index = int(np.argmax(f1_values))

best_threshold = float(
    thresholds[best_index]
)

best_validation_f1 = float(
    f1_values[best_index]
)

print("\n========== VALIDATION RESULTS ==========")

print(
    "Validation ROC-AUC:",
    round(validation_auc, 4)
)

print(
    "Best threshold:",
    round(best_threshold, 6)
)

print(
    "Best validation F1:",
    round(best_validation_f1, 4)
)

# Save validation threshold
threshold_df = pd.DataFrame([{
    "threshold": best_threshold,
    "validation_auc": validation_auc,
    "validation_f1": best_validation_f1,
    "selection_metric": "maximum_validation_f1"
}])

threshold_df.to_csv(
    RESULT_DIR / "baseline_threshold.csv",
    index=False
)

# ============================================================
# FINAL TEST EVALUATION
# ============================================================

y_test = test_results["label"].to_numpy(dtype=int)

s_test = test_results["similarity"].to_numpy(dtype=float)

# Use validation-selected threshold.
predictions = (
    s_test >= best_threshold
).astype(int)

# Add predictions to the original test-pair dataframe.
test_results["prediction"] = predictions

# Save individual pair scores and predictions.
pair_output_path = (
    RESULT_DIR / "test_pair_scores.csv"
)

test_results.to_csv(
    pair_output_path,
    index=False
)

print("\nTest pair scores saved:")
print(pair_output_path)

# Calculate test metrics.
test_metrics = {
    "pairs": len(y_test),
    "threshold": best_threshold,

    "accuracy": accuracy_score(
        y_test,
        predictions
    ),

    "precision": precision_score(
        y_test,
        predictions,
        zero_division=0
    ),

    "recall": recall_score(
        y_test,
        predictions,
        zero_division=0
    ),

    "f1": f1_score(
        y_test,
        predictions,
        zero_division=0
    ),

    "auc": roc_auc_score(
        y_test,
        s_test
    )
}

# Save final test metrics.
pd.DataFrame([test_metrics]).to_csv(
    RESULT_DIR / "baseline_test_metrics.csv",
    index=False
)

# ============================================================
# CONFUSION MATRIX COUNTS
# ============================================================

true_positive = int(
    np.sum((y_test == 1) & (predictions == 1))
)

true_negative = int(
    np.sum((y_test == 0) & (predictions == 0))
)

false_positive = int(
    np.sum((y_test == 0) & (predictions == 1))
)

false_negative = int(
    np.sum((y_test == 1) & (predictions == 0))
)

confusion_results = pd.DataFrame([{
    "true_positive": true_positive,
    "true_negative": true_negative,
    "false_positive": false_positive,
    "false_negative": false_negative
}])

confusion_results.to_csv(
    RESULT_DIR / "baseline_confusion_matrix.csv",
    index=False
)

# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n========== FINAL BASELINE TEST RESULTS ==========")

for key, value in test_metrics.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.6f}")

    else:
        print(f"{key}: {value}")

print("\n========== CONFUSION MATRIX ==========")

print("True Positives:", true_positive)
print("True Negatives:", true_negative)
print("False Positives:", false_positive)
print("False Negatives:", false_negative)

print("\n========== OUTPUT FILES ==========")

print("Embedding cache:")
print(CACHE_PATH)

print("\nTest pair scores:")
print(pair_output_path)

print("\nTest metrics:")
print(RESULT_DIR / "baseline_test_metrics.csv")

print("\nValidation threshold:")
print(RESULT_DIR / "baseline_threshold.csv")

print("\nConfusion matrix:")
print(RESULT_DIR / "baseline_confusion_matrix.csv")

print("\nBASELINE EVALUATION COMPLETED SUCCESSFULLY.")
