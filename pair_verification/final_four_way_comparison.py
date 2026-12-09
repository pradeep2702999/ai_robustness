"""
FINAL FOUR-WAY IMAGE-SOURCE VERIFICATION COMPARISON

Approaches:
  1. Traditional hashing average = arithmetic mean of pHash, dHash, mHash metrics
  2. Pretrained DINOv2 baseline
  3. DINOv2 + Residual Adapter
  4. DINOv2 partial fine-tuning (layer 12)

Run from:
  C:\\Users\\prade\\ai_robust\\pair_verification

IMPORTANT:
- Thresholds below are validation-selected values supplied by the user.
- Confirm that Residual Adapter threshold 0.326 belongs to the exact model
  that produced the Residual Adapter test scores.
- This script does NOT tune thresholds on test data.
- Review the CONFIG paths and score-column overrides if auto-discovery
  cannot identify your exact CSV files.
"""

from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

# =============================== CONFIG ===============================

PROJECT = Path(".")
RESULTS = PROJECT / "results"
OUTPUT_DIR = RESULTS / "four_way_comparison"

# Thresholds selected using validation data.
DINOV2_THRESHOLD = 0.10796218365430832
RESIDUAL_ADAPTER_THRESHOLD = 0.326
PARTIAL_FINETUNE_THRESHOLD = 0.1618365931389308

TRADITIONAL_THRESHOLDS = {
    "pHash": 0.656250,
    "dHash": 0.656250,
    "mHash": 0.734375,
}

# Set a path explicitly if automatic discovery chooses the wrong file.
# Examples:
# DINOV2_TEST_CSV = RESULTS / "test_pair_scores.csv"
# RESIDUAL_TEST_CSV = RESULTS / "residual_adapter_diffusion" / "test_pair_scores.csv"
# PARTIAL_TEST_CSV = RESULTS / "multilayer_dinov2" / "test_pair_scores.csv"
DINOV2_TEST_CSV = Path(
    "results/test_baseline_scores.csv"
)

RESIDUAL_TEST_CSV = None

PARTIAL_TEST_CSV = Path(
    "results/partial_finetune_dinov2_block12/test_pair_scores.csv"
)

TRADITIONAL_TEST_CSV = Path(
    "traditional_hashing/results/test_hash_scores.csv"
)

# Set a score-column name explicitly if needed; otherwise auto-detection runs.
DINOV2_SCORE_COLUMN = None
RESIDUAL_SCORE_COLUMN = None
PARTIAL_SCORE_COLUMN = None

# For partial fine-tuning, the intended representation is layer_12.
# If the test CSV has separate score columns per representation, set the
# column name here, e.g. "layer_12" or "layer_12_similarity".
PARTIAL_LAYER12_SCORE_COLUMN = None

# Common label and pair-column alternatives are detected automatically.
LABEL_CANDIDATES = [
    "label", "same_source", "is_match", "ground_truth", "target",
    "same", "is_same", "match"
]
IMAGE1_CANDIDATES = [
    "image1", "image1_path", "image_a", "path1", "img1",
    "image_1", "source_image", "anchor_path"
]
IMAGE2_CANDIDATES = [
    "image2", "image2_path", "image_b", "path2", "img2",
    "image_2", "target_image", "candidate_path"
]
SCORE_CANDIDATES = [
    "similarity", "cosine_similarity", "similarity_score", "score",
    "prediction_score", "baseline_similarity", "adapter_similarity",
    "pair_similarity", "cosine_sim"
]

# Traditional hashing result file created by the earlier hashing pipeline.
TRADITIONAL_FILENAME_CANDIDATES = [
    "test_hash_scores.csv", "test_hashing_scores.csv"
]

# Search hints for each deep model.
DINOV2_HINTS = ["baseline", "dinov2"]
RESIDUAL_HINTS = ["residual_adapter", "adapter"]
PARTIAL_HINTS = ["multilayer_dinov2", "partial_finetune", "partial_fine_tune"]

# ======================================================================


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def choose_column(df, explicit, candidates, description, required=True):
    if explicit:
        if explicit not in df.columns:
            raise ValueError(
                f"{description} column '{explicit}' not found. "
                f"Available columns: {list(df.columns)}"
            )
        return explicit

    lookup = {norm(c): c for c in df.columns}
    for candidate in candidates:
        if norm(candidate) in lookup:
            return lookup[norm(candidate)]

    if required:
        raise ValueError(
            f"Cannot identify {description} column.\n"
            f"Available columns: {list(df.columns)}\n"
            f"Set the relevant *_SCORE_COLUMN or update candidate lists "
            f"near the top of this script."
        )
    return None


def find_pair_columns(df):
    c1 = choose_column(df, None, IMAGE1_CANDIDATES, "image-1", required=False)
    c2 = choose_column(df, None, IMAGE2_CANDIDATES, "image-2", required=False)
    return c1, c2


def discover_csv(explicit_path, required_name, hints, description):
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"{description} CSV not found: {p}")
        return p

    all_csv = list(RESULTS.rglob("*.csv"))
    # First prefer exact expected filename(s) within relevant model folders.
    preferred_names = [required_name] if isinstance(required_name, str) else required_name
    candidates = [
        p for p in all_csv
        if p.name.lower() in [n.lower() for n in preferred_names]
        and any(h in str(p).lower() for h in hints)
    ]

    # Fallback: score/pair/test-like CSV in a relevant folder.
    if not candidates:
        candidates = [
            p for p in all_csv
            if any(h in str(p).lower() for h in hints)
            and any(word in p.name.lower() for word in ["test", "pair", "score"])
            and "threshold" not in p.name.lower()
            and "metric" not in p.name.lower()
        ]

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"Could not auto-find {description} CSV under {RESULTS.resolve()}.\n"
            f"Set its explicit path in CONFIG at the top of this script."
        )

    listing = "\n".join(f"  {i+1}. {p}" for i, p in enumerate(candidates))
    raise RuntimeError(
        f"Multiple possible {description} CSV files were found:\n{listing}\n"
        f"Set the correct explicit path in CONFIG."
    )


def load_frame(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        raise RuntimeError(f"Could not read CSV {path}: {e}")


def labels_from(df, source):
    col = choose_column(df, None, LABEL_CANDIDATES, f"{source} label")
    y = pd.to_numeric(df[col], errors="coerce")
    if y.isna().any():
        raise ValueError(f"{source}: label column '{col}' contains missing/non-numeric values.")
    y = y.astype(int).to_numpy()
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{source}: labels must be binary 0/1. Found {np.unique(y)}")
    return y, col


def pair_keys(df):
    c1, c2 = find_pair_columns(df)
    if not c1 or not c2:
        return None
    a = df[c1].astype(str).str.replace("\\", "/", regex=False)
    b = df[c2].astype(str).str.replace("\\", "/", regex=False)
    # Pair order is preserved because image A/B roles can matter in some datasets.
    return (a + " || " + b).to_numpy()


def get_scores(df, explicit_col, source, preferred=None):
    candidates = []
    if preferred:
        candidates.extend(preferred)
    candidates.extend(SCORE_CANDIDATES)
    col = choose_column(df, explicit_col, candidates, f"{source} similarity-score")
    scores = pd.to_numeric(df[col], errors="coerce")
    if scores.isna().any():
        bad = int(scores.isna().sum())
        raise ValueError(f"{source}: score column '{col}' has {bad} missing/non-numeric values.")
    return scores.to_numpy(dtype=float), col


def compute_metrics(y, scores, threshold):
    if len(y) != len(scores):
        raise ValueError("Label and score lengths differ.")
    if len(np.unique(y)) != 2:
        raise ValueError("ROC-AUC requires both positive and negative test labels.")

    pred = (scores >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
        "far": fp / (fp + tn) if (fp + tn) else 0.0,
        "frr": fn / (fn + tp) if (fn + tp) else 0.0,
        "threshold": float(threshold),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "n_test_pairs": int(len(y)),
    }


def validate_alignment(reference_df, reference_y, other_df, other_y, name):
    if len(reference_y) != len(other_y):
        warnings.warn(
            f"{name}: pair count {len(other_y)} differs from traditional "
            f"test pair count {len(reference_y)}."
        )
        return

    ref_keys = pair_keys(reference_df)
    other_keys = pair_keys(other_df)
    if ref_keys is not None and other_keys is not None:
        if not np.array_equal(ref_keys, other_keys):
            # Also test unordered pair orientation before warning.
            ref_unordered = np.sort(np.vstack([
                np.array([x.split(" || ", 1)[0] for x in ref_keys]),
                np.array([x.split(" || ", 1)[1] for x in ref_keys])
            ]), axis=0)
            oth_unordered = np.sort(np.vstack([
                np.array([x.split(" || ", 1)[0] for x in other_keys]),
                np.array([x.split(" || ", 1)[1] for x in other_keys])
            ]), axis=0)
            if not np.array_equal(ref_unordered, oth_unordered):
                warnings.warn(f"{name}: test pair identities do not match traditional test pairs.")
            else:
                warnings.warn(f"{name}: test pair order/orientation differs; check pair alignment.")
    elif not np.array_equal(reference_y, other_y):
        warnings.warn(
            f"{name}: labels are not in the same order as traditional scores, "
            "and pair identifiers were unavailable. Verify pair alignment manually."
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    traditional_path = discover_csv(
        TRADITIONAL_TEST_CSV, TRADITIONAL_FILENAME_CANDIDATES,
        ["traditional_hashing", "hashing"], "traditional hashing"
    )
    dinov2_path = discover_csv(
        DINOV2_TEST_CSV, ["test_pair_scores.csv", "test_baseline_scores.csv",
                          "test_baseline_scores.csv", "test_pair_baseline_scores.csv"],
        DINOV2_HINTS, "DINOv2 baseline"
    )
    residual_path = discover_csv(
        RESIDUAL_TEST_CSV, ["test_pair_scores.csv", "test_scores.csv",
                            "test_pair_scores_adapter.csv"],
        RESIDUAL_HINTS, "Residual Adapter"
    )
    partial_path = discover_csv(
        PARTIAL_TEST_CSV, ["test_pair_scores.csv", "test_scores.csv",
                           "test_multilayer_scores.csv", "test_layer_scores.csv"],
        PARTIAL_HINTS, "partial fine-tuning (layer 12)"
    )

    print("\nSelected input files:")
    print("Traditional:", traditional_path)
    print("DINOv2:     ", dinov2_path)
    print("Adapter:    ", residual_path)
    print("Partial FT: ", partial_path)

    trad = load_frame(traditional_path)
    y_trad, _ = labels_from(trad, "Traditional hashing")

    # Evaluate all three hash methods using their own validation-selected thresholds.
    trad_rows = []
    for method, colname in [
        ("pHash", "phash_similarity"),
        ("dHash", "dhash_similarity"),
        ("mHash", "mhash_similarity"),
    ]:
        col = choose_column(trad, colname, [colname], f"{method} similarity")
        s = pd.to_numeric(trad[col], errors="coerce")
        if s.isna().any():
            raise ValueError(f"Traditional {method} scores contain missing values.")
        m = compute_metrics(y_trad, s.to_numpy(), TRADITIONAL_THRESHOLDS[method])
        trad_rows.append({"approach": method, **m})

    trad_individual = pd.DataFrame(trad_rows)
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "far", "frr"]

    # Arithmetic mean of the three individual hashing metrics.
    traditional_average = trad_individual[metric_names].mean()
    rows = [{
        "approach": "Traditional hashing (average)",
        **traditional_average.to_dict(),
        "threshold": np.nan,
        "TP": np.nan, "TN": np.nan, "FP": np.nan, "FN": np.nan,
        "n_test_pairs": len(trad),
    }]

    model_specs = [
        ("DINOv2 baseline", dinov2_path, DINOV2_SCORE_COLUMN,
         DINOV2_THRESHOLD, None),
        ("DINOv2 + Residual Adapter", residual_path, RESIDUAL_SCORE_COLUMN,
         RESIDUAL_ADAPTER_THRESHOLD, None),
        ("DINOv2 partial fine-tuning (layer 12)", partial_path,
         PARTIAL_LAYER12_SCORE_COLUMN or PARTIAL_SCORE_COLUMN,
         PARTIAL_FINETUNE_THRESHOLD,
         ["layer_12_similarity", "layer12_similarity", "layer_12", "layer12"]),
    ]

    model_details = []
    for name, path, explicit_score_col, threshold, preferred in model_specs:
        df = load_frame(path)
        y, _ = labels_from(df, name)
        scores, score_col = get_scores(df, explicit_score_col, name, preferred)
        validate_alignment(trad, y_trad, df, y, name)
        m = compute_metrics(y, scores, threshold)
        rows.append({"approach": name, **m})
        model_details.append((name, df, y, scores, score_col, threshold))

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "four_way_comparison_metrics.csv", index=False)
    trad_individual.to_csv(
        OUTPUT_DIR / "traditional_individual_hash_metrics.csv", index=False
    )

    # Percentages for presentation; thresholds and confusion counts remain raw.
    percent_df = results[["approach"] + metric_names].copy()
    percent_df[metric_names] = percent_df[metric_names] * 100
    percent_df.to_csv(
        OUTPUT_DIR / "four_way_comparison_percentages.csv", index=False
    )

    # Save a transparent input/threshold audit.
    audit = [
        {"approach": "Traditional hashing", "file": str(traditional_path),
         "threshold": "pHash=.656250; dHash=.656250; mHash=.734375"},
        {"approach": "DINOv2 baseline", "file": str(dinov2_path),
         "threshold": DINOV2_THRESHOLD},
        {"approach": "DINOv2 + Residual Adapter", "file": str(residual_path),
         "threshold": RESIDUAL_ADAPTER_THRESHOLD},
        {"approach": "DINOv2 partial fine-tuning layer 12", "file": str(partial_path),
         "threshold": PARTIAL_FINETUNE_THRESHOLD},
    ]
    pd.DataFrame(audit).to_csv(OUTPUT_DIR / "comparison_input_audit.csv", index=False)

    # Individual metric graphs.
    titles = {
        "accuracy": "Accuracy (%)",
        "precision": "Precision (%)",
        "recall": "Recall (%)",
        "f1": "F1-score (%)",
        "roc_auc": "ROC-AUC (%)",
        "far": "False Acceptance Rate (FAR, %)",
        "frr": "False Rejection Rate (FRR, %)",
    }

    for metric, title in titles.items():
        fig, ax = plt.subplots(figsize=(11, 6))
        vals = results[metric].to_numpy(dtype=float) * 100
        bars = ax.bar(results["approach"], vals)
        ax.set_title(title + " — four-way comparison")
        ax.set_ylabel("Percentage")
        ax.set_ylim(0, max(100, np.nanmax(vals) * 1.15))
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.2f}%", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{metric}_comparison.png", dpi=300)
        plt.close(fig)

    # Combined chart for the five higher-is-better metrics.
    higher = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    plot_df = results.set_index("approach")[higher] * 100
    ax = plot_df.plot(kind="bar", figsize=(13, 7))
    ax.set_title("Four-way verification comparison")
    ax.set_ylabel("Percentage")
    ax.set_ylim(0, 100)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "combined_performance_comparison.png", dpi=300)
    plt.close()

    print("\n================ FOUR-WAY COMPARISON (%) ================")
    print(percent_df.round(2).to_string(index=False))
    print("\nTraditional hashing individual results:")
    print(trad_individual[["approach"] + metric_names].assign(
        **{c: trad_individual[c] * 100 for c in metric_names}
    ).round(2).to_string(index=False))

    print(f"\nSaved outputs to: {OUTPUT_DIR.resolve()}")
    print("\nINTERPRETATION NOTES:")
    print("- Traditional average is the arithmetic mean of pHash, dHash and mHash metrics.")
    print("- Deep-model ROC-AUC is calculated from raw similarity scores.")
    print("- FAR and FRR are calculated using the fixed thresholds above.")
    print("- Confirm that the Residual Adapter threshold 0.326 belongs to the exact")
    print("  model/test-score run being evaluated and was selected on validation data.")
    print("- Review comparison_input_audit.csv and any alignment warnings before reporting.")


if __name__ == "__main__":
    main()
