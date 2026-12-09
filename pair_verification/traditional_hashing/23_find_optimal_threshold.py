"""
23_find_optimal_threshold.py

Select one threshold per traditional hashing algorithm using VALIDATION
pairs only, then evaluate the fixed thresholds on TEST pairs.

Selection criterion matches the existing DINOv2 baseline:
    maximum validation F1.

Higher normalized similarity means "same source identity" (label 1).

Expected input files, created by 22_evaluate_hashes.py:
    results/validation_hash_scores.csv
    results/test_hash_scores.csv

Outputs:
    results/hash_thresholds.csv
    results/hash_validation_metrics.csv
    results/hash_test_metrics.csv
    results/hash_test_predictions.csv
    results/hash_test_confusion_matrices.csv

Dependencies:
    pip install pandas numpy scikit-learn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent
RESULT_DIR = MODULE_DIR / "results"

VALIDATION_PATH = RESULT_DIR / "validation_hash_scores.csv"
TEST_PATH = RESULT_DIR / "test_hash_scores.csv"

ALGORITHMS = ("phash", "dhash", "mhash")


# ============================================================
# HELPERS
# ============================================================

def load_scores(path: Path, split_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{split_name} score file not found: {path}\n"
            "Run 22_evaluate_hashes.py first."
        )

    df = pd.read_csv(path)

    required = {"label"}
    required.update(f"{name}_similarity" for name in ALGORITHMS)

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    if df["label"].isna().any():
        raise ValueError(f"{path.name} contains missing labels.")

    y = df["label"].to_numpy(dtype=int)
    if not set(np.unique(y)).issubset({0, 1}) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{path.name} must contain both labels 0 and 1.")

    for algorithm in ALGORITHMS:
        col = f"{algorithm}_similarity"
        if df[col].isna().any():
            raise ValueError(f"{path.name} contains missing values in {col}.")
        values = df[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name} contains non-finite values in {col}.")
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{col} values must be between 0 and 1.")

    print(f"Loaded {split_name} pairs:", len(df))
    print(df["label"].value_counts().sort_index().to_string())
    return df


def calculate_metrics(y_true: np.ndarray,
                      scores: np.ndarray,
                      threshold: float) -> dict:
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    far = fp / (fp + tn) if (fp + tn) else 0.0
    frr = fn / (fn + tp) if (fn + tp) else 0.0

    return {
        "pairs": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            y_true, predictions, zero_division=0
        )),
        "auc": float(roc_auc_score(y_true, scores)),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "far": float(far),
        "frr": float(frr),
    }


def select_threshold(y_true: np.ndarray,
                     scores: np.ndarray) -> tuple[float, float]:
    """
    Select threshold maximizing F1 on validation data only.

    If multiple thresholds have exactly the same F1, choose the one with
    the smallest absolute FAR-FRR difference; if still tied, choose the
    higher threshold. This tie-break is deterministic.
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)

    candidates = []
    for threshold in thresholds:
        predictions = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, predictions, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()

        far = fp / (fp + tn) if (fp + tn) else 0.0
        frr = fn / (fn + tp) if (fn + tp) else 0.0

        candidates.append((float(f1), -abs(far - frr),
                           float(threshold)))

    # Maximize F1, then minimize |FAR-FRR|, then prefer higher threshold.
    best_f1, _, best_threshold = max(candidates)
    return best_threshold, best_f1


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("========== HASH OPTIMAL THRESHOLD SELECTION ==========")
    print("Project:", PROJECT)
    print("Selection criterion: maximum validation F1")
    print("Test data will only be used for final evaluation.")

    validation = load_scores(VALIDATION_PATH, "validation")
    test = load_scores(TEST_PATH, "test")

    y_val = validation["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)

    threshold_rows = []
    validation_metric_rows = []
    test_metric_rows = []
    prediction_frames = []
    confusion_rows = []

    for algorithm in ALGORITHMS:
        print(f"\n========== {algorithm.upper()} ==========")

        score_column = f"{algorithm}_similarity"
        val_scores = validation[score_column].to_numpy(dtype=float)
        test_scores = test[score_column].to_numpy(dtype=float)

        threshold, selected_val_f1 = select_threshold(y_val, val_scores)

        val_metrics = calculate_metrics(y_val, val_scores, threshold)
        test_metrics = calculate_metrics(y_test, test_scores, threshold)

        threshold_rows.append({
            "algorithm": algorithm,
            "threshold": threshold,
            "validation_f1_at_selected_threshold": selected_val_f1,
            "selection_metric": "maximum_validation_f1",
            "hash_bits": 64,
        })

        validation_metric_rows.append({
            "algorithm": algorithm,
            **val_metrics,
        })

        test_metric_rows.append({
            "algorithm": algorithm,
            **test_metrics,
        })

        predictions = (test_scores >= threshold).astype(int)

        # Preserve the original test-pair columns and append each algorithm's
        # predictions. The same pair order is used for all algorithms.
        prediction_frames.append(pd.DataFrame({
            "algorithm": algorithm,
            "label": y_test,
            "similarity": test_scores,
            "threshold": threshold,
            "prediction": predictions,
        }))

        confusion_rows.append({
            "algorithm": algorithm,
            "true_positive": test_metrics["true_positive"],
            "true_negative": test_metrics["true_negative"],
            "false_positive": test_metrics["false_positive"],
            "false_negative": test_metrics["false_negative"],
        })

        print("Selected validation threshold:", f"{threshold:.6f}")
        print("Validation F1:", f"{val_metrics['f1']:.4f}")
        print("Test accuracy:", f"{test_metrics['accuracy']:.4f}")
        print("Test precision:", f"{test_metrics['precision']:.4f}")
        print("Test recall:", f"{test_metrics['recall']:.4f}")
        print("Test F1:", f"{test_metrics['f1']:.4f}")
        print("Test ROC-AUC:", f"{test_metrics['auc']:.4f}")
        print("Test FAR:", f"{test_metrics['far']:.4f}")
        print("Test FRR:", f"{test_metrics['frr']:.4f}")

    thresholds_df = pd.DataFrame(threshold_rows)
    validation_metrics_df = pd.DataFrame(validation_metric_rows)
    test_metrics_df = pd.DataFrame(test_metric_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    confusion_df = pd.DataFrame(confusion_rows)

    outputs = {
        "hash_thresholds.csv": thresholds_df,
        "hash_validation_metrics.csv": validation_metrics_df,
        "hash_test_metrics.csv": test_metrics_df,
        "hash_test_predictions.csv": predictions_df,
        "hash_test_confusion_matrices.csv": confusion_df,
    }

    for filename, frame in outputs.items():
        output_path = RESULT_DIR / filename
        frame.to_csv(output_path, index=False)
        print("Saved:", output_path)

    print("\n========== FINAL TEST COMPARISON ==========")
    display_columns = [
        "algorithm", "threshold", "accuracy", "precision", "recall",
        "f1", "auc", "far", "frr"
    ]
    print(test_metrics_df[display_columns].to_string(index=False))
    print("\nTHRESHOLD SELECTION AND TEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
