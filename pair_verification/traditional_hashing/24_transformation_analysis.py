"""
24_transformation_analysis.py

Analyse traditional perceptual-hash robustness by transformation type.

Inputs (created by scripts 22 and 23):
    results/test_hash_scores.csv
    results/hash_thresholds.csv

Outputs:
    results/transformation_original_vs_transformed.csv
    results/transformation_transformed_pairs.csv
    results/transformation_pair_composition_metrics.csv
    results/transformation_analysis_summary.txt

The validation-selected global thresholds are applied unchanged to every
transformation group. This avoids tuning a separate threshold on the test set.
"""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "pair_verification" / "traditional_hashing" / "results"

SCORE_FILE = RESULTS / "test_hash_scores.csv"
THRESHOLD_FILE = RESULTS / "hash_thresholds.csv"

ALGORITHMS = ["phash", "dhash", "mhash"]
ORIGINAL_NAMES = {"original", "original_image", "source", "none", "no_transformation"}


def normalise_name(value):
    if pd.isna(value):
        return "unknown"
    return str(value).strip()


def is_original(value):
    name = normalise_name(value).lower()
    return name in ORIGINAL_NAMES or name.startswith("original")


def find_column(df, candidates, description):
    for name in candidates:
        if name in df.columns:
            return name
    raise ValueError(
        f"Could not identify {description}. Tried {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def load_thresholds(path):
    df = pd.read_csv(path)
    algorithm_col = find_column(
        df, ["algorithm", "hash_algorithm", "method"], "algorithm column in threshold file"
    )
    threshold_col = find_column(
        df, ["threshold", "optimal_threshold", "best_threshold", "selected_threshold"],
        "threshold column in threshold file"
    )

    thresholds = {}
    for _, row in df.iterrows():
        algorithm = str(row[algorithm_col]).strip().lower()
        if algorithm in ALGORITHMS:
            thresholds[algorithm] = float(row[threshold_col])

    missing = sorted(set(ALGORITHMS) - set(thresholds))
    if missing:
        raise ValueError(f"Missing thresholds for: {missing}. Found: {thresholds}")
    return thresholds


def metrics_for_group(group, algorithm, threshold):
    y_true = group["label"].astype(int).to_numpy()
    scores = group[algorithm].astype(float).to_numpy()
    y_pred = (scores >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(group) if len(group) else 0.0
    far = fp / (fp + tn) if fp + tn else np.nan
    frr = fn / (fn + tp) if fn + tp else np.nan

    positive_scores = scores[y_true == 1]
    negative_scores = scores[y_true == 0]

    return {
        "algorithm": algorithm,
        "threshold": threshold,
        "pair_count": len(group),
        "positive_count": int((y_true == 1).sum()),
        "negative_count": int((y_true == 0).sum()),
        "positive_mean_similarity": float(positive_scores.mean()) if len(positive_scores) else np.nan,
        "negative_mean_similarity": float(negative_scores.mean()) if len(negative_scores) else np.nan,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far": far,
        "frr": frr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def unordered_pair(a, b):
    # Keep transformation-pair labels deterministic and order-independent.
    return " | ".join(sorted([normalise_name(a), normalise_name(b)], key=str.lower))


def main():
    if not SCORE_FILE.exists():
        raise FileNotFoundError(f"Missing input: {SCORE_FILE}")
    if not THRESHOLD_FILE.exists():
        raise FileNotFoundError(f"Missing input: {THRESHOLD_FILE}")

    df = pd.read_csv(SCORE_FILE)
    for required in ["label", "transformation1", "transformation2"]:
        if required not in df.columns:
            raise ValueError(
                f"Required column '{required}' not found in {SCORE_FILE.name}. "
                f"Available columns: {list(df.columns)}"
            )

    # Script 22 stores similarity columns as phash_similarity,
    # dhash_similarity and mhash_similarity. Rename them internally to the
    # short algorithm names used throughout this analysis.
    for algorithm in ALGORITHMS:
        similarity_column = f"{algorithm}_similarity"
        if algorithm in df.columns:
            continue
        elif similarity_column in df.columns:
            df = df.rename(columns={similarity_column: algorithm})
        else:
            raise ValueError(
                f"Missing similarity column '{similarity_column}' "
                f"(or '{algorithm}') in {SCORE_FILE.name}. "
                f"Available columns: {list(df.columns)}"
            )

    df["label"] = df["label"].astype(int)
    df["transformation1"] = df["transformation1"].map(normalise_name)
    df["transformation2"] = df["transformation2"].map(normalise_name)

    thresholds = load_thresholds(THRESHOLD_FILE)
    print("Validation-selected thresholds (kept fixed for test analysis):")
    for algorithm, threshold in thresholds.items():
        print(f"  {algorithm}: {threshold:.6f}")

    # A) Positive original-vs-transformed pairs, grouped by the transformed side.
    positive = df[df["label"] == 1].copy()
    original_mask_1 = positive["transformation1"].map(is_original)
    original_mask_2 = positive["transformation2"].map(is_original)
    original_vs_transformed = positive[original_mask_1 ^ original_mask_2].copy()

    original_vs_transformed["transformation"] = np.where(
        original_vs_transformed["transformation1"].map(is_original),
        original_vs_transformed["transformation2"],
        original_vs_transformed["transformation1"],
    )

    rows = []
    for transformation, group in original_vs_transformed.groupby("transformation"):
        for algorithm in ALGORITHMS:
            threshold = thresholds[algorithm]
            scores = group[algorithm].astype(float)
            rejected = scores < threshold
            rows.append({
                "transformation": transformation,
                "algorithm": algorithm,
                "threshold": threshold,
                "pair_count": len(group),
                "mean_similarity": float(scores.mean()),
                "median_similarity": float(scores.median()),
                "std_similarity": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                "false_rejections": int(rejected.sum()),
                "false_rejection_rate": float(rejected.mean()),
                "accepted_rate": float((~rejected).mean()),
            })
    original_table = pd.DataFrame(rows)
    original_path = RESULTS / "transformation_original_vs_transformed.csv"
    original_table.to_csv(original_path, index=False)

    # B) Positive transformed-vs-transformed pairs, grouped by unordered pair.
    transformed = positive[
        (~positive["transformation1"].map(is_original))
        & (~positive["transformation2"].map(is_original))
    ].copy()
    transformed["transformation_pair"] = transformed.apply(
        lambda row: unordered_pair(row["transformation1"], row["transformation2"]), axis=1
    )

    rows = []
    for pair_name, group in transformed.groupby("transformation_pair"):
        for algorithm in ALGORITHMS:
            threshold = thresholds[algorithm]
            scores = group[algorithm].astype(float)
            rejected = scores < threshold
            rows.append({
                "transformation_pair": pair_name,
                "algorithm": algorithm,
                "threshold": threshold,
                "pair_count": len(group),
                "mean_similarity": float(scores.mean()),
                "median_similarity": float(scores.median()),
                "false_rejections": int(rejected.sum()),
                "false_rejection_rate": float(rejected.mean()),
                "accepted_rate": float((~rejected).mean()),
            })
    transformed_table = pd.DataFrame(rows)
    transformed_path = RESULTS / "transformation_transformed_pairs.csv"
    transformed_table.to_csv(transformed_path, index=False)

    # C) Full verification metrics for each unordered transformation composition.
    # Each row includes positive and negative examples with that composition.
    all_pairs = df.copy()
    all_pairs["transformation_pair"] = all_pairs.apply(
        lambda row: unordered_pair(row["transformation1"], row["transformation2"]), axis=1
    )
    rows = []
    for pair_name, group in all_pairs.groupby("transformation_pair"):
        for algorithm in ALGORITHMS:
            # Metrics need both classes; otherwise FAR or FRR is undefined.
            result = metrics_for_group(group, algorithm, thresholds[algorithm])
            result["transformation_pair"] = pair_name
            rows.append(result)
    composition_table = pd.DataFrame(rows)
    composition_path = RESULTS / "transformation_pair_composition_metrics.csv"
    composition_table.to_csv(composition_path, index=False)

    summary_path = RESULTS / "transformation_analysis_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("TRADITIONAL HASHING — TRANSFORMATION-WISE TEST ANALYSIS\n")
        f.write("=" * 64 + "\n\n")
        f.write("Thresholds were selected on validation data and applied unchanged to test data.\n")
        f.write("Original-vs-transformed results include positive pairs with exactly one original image.\n")
        f.write("Transformed-vs-transformed results include positive pairs where neither image is original.\n")
        f.write("Composition metrics group all test pairs by their unordered transformation combination.\n\n")
        f.write("INPUT COUNTS\n")
        f.write(f"Test pairs: {len(df)}\n")
        f.write(f"Positive pairs: {(df['label'] == 1).sum()}\n")
        f.write(f"Negative pairs: {(df['label'] == 0).sum()}\n")
        f.write(f"Original-vs-transformed positive pairs: {len(original_vs_transformed)}\n")
        f.write(f"Transformed-vs-transformed positive pairs: {len(transformed)}\n\n")
        f.write("GLOBAL VALIDATION-SELECTED THRESHOLDS\n")
        for algorithm, threshold in thresholds.items():
            f.write(f"{algorithm}: {threshold:.6f}\n")
        f.write("\nOUTPUT FILES\n")
        for path in [original_path, transformed_path, composition_path]:
            f.write(f"{path.name}\n")

    print("\nAnalysis complete.")
    print(f"Original-vs-transformed positive pairs: {len(original_vs_transformed)}")
    print(f"Transformed-vs-transformed positive pairs: {len(transformed)}")
    print(f"Transformation groups (original-vs-transformed): {original_table['transformation'].nunique() if not original_table.empty else 0}")
    print(f"Transformation-pair groups (transformed-vs-transformed): {transformed_table['transformation_pair'].nunique() if not transformed_table.empty else 0}")
    print("\nSaved:")
    print(f"  {original_path}")
    print(f"  {transformed_path}")
    print(f"  {composition_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
