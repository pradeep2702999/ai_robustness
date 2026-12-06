"""
14_analyze_all_transformations.py

Compare three DINOv2-based models on all 18 transformation settings.

Run from:
    C:\\Users\\prade\\ai_robust\\pair_verification

Expected files:
    results/test_pair_scores.csv
    results/residual_adapter_diffusion/test_pair_scores.csv
    results/partial_finetune_dinov2_block12/test_pair_scores.csv

Important:
A pair is assigned to a transformation subset if either image endpoint
has that transformation. Consequently, subsets can overlap.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "results" / "all_transformation_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Frozen DINOv2": ROOT / "results" / "test_pair_scores.csv",
    "Residual adapter": (
        ROOT / "results" / "residual_adapter_diffusion"
        / "test_pair_scores.csv"
    ),
    "Block 12 fine-tuned": (
        ROOT / "results" / "partial_finetune_dinov2_block12"
        / "test_pair_scores.csv"
    ),
}

TRANSFORMATIONS = [
    "AI_SuperResolution_mild",
    "AI_SuperResolution_medium",
    "AI_SuperResolution_strong",
    "AIDeblurring_mild",
    "AIDeblurring_medium",
    "AIDeblurring_strong",
    "AIDenoising_sigma15",
    "AIDenoising_sigma25",
    "AIDenoising_sigma50",
    "AIInpainting_mild",
    "AIInpainting_medium",
    "AIInpainting_strong",
    "AIOutpainting_mild",
    "AIOutpainting_medium",
    "AIOutpainting_strong",
    "DiffusionImg2Img_0.2",
    "DiffusionImg2Img_0.4",
    "DiffusionImg2Img_0.6",
]

REQUIRED_COLUMNS = {
    "transformation1",
    "transformation2",
    "label",
    "similarity",
    "prediction",
}


# ---------------------------------------------------------------------
# 2. LOAD MODEL SCORE FILES
# ---------------------------------------------------------------------

def load_model_scores(model_name, csv_path):
    """Load and validate one model's test-pair score CSV."""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"\nMissing CSV for {model_name}:\n{csv_path}\n"
            "Check that the file exists at the expected location."
        )

    df = pd.read_csv(csv_path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"\n{csv_path.name} is missing required columns: "
            f"{sorted(missing_columns)}\n"
            f"Columns found: {list(df.columns)}"
        )

    # If a split column exists, keep only test rows.
    if "split" in df.columns:
        df = df[
            df["split"].astype(str).str.strip().str.lower() == "test"
        ].copy()

    # Convert data types.
    df["label"] = pd.to_numeric(
        df["label"], errors="raise"
    ).astype(int)

    df["prediction"] = pd.to_numeric(
        df["prediction"], errors="raise"
    ).astype(int)

    df["similarity"] = pd.to_numeric(
        df["similarity"], errors="raise"
    )

    # Normalize missing transformation labels.
    df["transformation1"] = (
        df["transformation1"].fillna("").astype(str).str.strip()
    )
    df["transformation2"] = (
        df["transformation2"].fillna("").astype(str).str.strip()
    )

    # Check label and prediction values.
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{model_name}: labels must be 0 or 1.")

    if not set(df["prediction"].unique()).issubset({0, 1}):
        raise ValueError(f"{model_name}: predictions must be 0 or 1.")

    print(f"Loaded {model_name}: {len(df):,} test pairs")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# 3. VERIFY THAT ALL MODELS USE THE SAME TEST PAIRS
# ---------------------------------------------------------------------

def validate_pair_alignment(model_data):
    """
    Ensure models are evaluated on the same pairs in the same order.
    This prevents accidental comparisons between different test samples.
    """

    model_names = list(model_data.keys())
    reference_name = model_names[0]
    reference = model_data[reference_name]

    alignment_columns = [
        "label",
        "transformation1",
        "transformation2",
    ]

    # Compare image paths too, if present in every file.
    possible_path_columns = ["image1", "image2", "image1_path", "image2_path"]

    for col in possible_path_columns:
        if all(col in model_data[name].columns for name in model_names):
            alignment_columns.append(col)

    for model_name in model_names[1:]:
        current = model_data[model_name]

        if len(current) != len(reference):
            raise ValueError(
                f"Pair-count mismatch: {reference_name} has "
                f"{len(reference)} rows, but {model_name} has "
                f"{len(current)} rows."
            )

        for col in alignment_columns:
            reference_values = (
                reference[col].fillna("").astype(str).reset_index(drop=True)
            )
            current_values = (
                current[col].fillna("").astype(str).reset_index(drop=True)
            )

            if not reference_values.equals(current_values):
                raise ValueError(
                    f"\nTest-pair alignment mismatch in '{col}' between "
                    f"{reference_name} and {model_name}.\n"
                    "Do not compare these files until the rows are aligned."
                )

    print("Test-pair alignment verified across all three models.")


# ---------------------------------------------------------------------
# 4. CALCULATE METRICS
# ---------------------------------------------------------------------

def calculate_metrics(subset):
    """Calculate classification metrics for one transformation subset."""

    if subset.empty:
        return None

    y_true = subset["label"].to_numpy()
    y_pred = subset["prediction"].to_numpy()
    y_score = subset["similarity"].to_numpy()

    # ROC-AUC requires both positive and negative examples.
    if len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, y_score)
    else:
        auc = np.nan

    return {
        "pairs": len(subset),
        "positive_pairs": int(np.sum(y_true == 1)),
        "negative_pairs": int(np.sum(y_true == 0)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": auc,
    }


# ---------------------------------------------------------------------
# 5. TRANSFORMATION-WISE EVALUATION
# ---------------------------------------------------------------------

def calculate_all_transformation_results(model_data):
    rows = []

    for transformation in TRANSFORMATIONS:
        for model_name, df in model_data.items():

            # Include a pair if either endpoint has this transformation.
            subset = df[
                (df["transformation1"] == transformation)
                | (df["transformation2"] == transformation)
            ]

            metrics = calculate_metrics(subset)

            if metrics is None:
                print(
                    f"WARNING: no test pairs found for {transformation}"
                )
                continue

            rows.append({
                "transformation": transformation,
                "model": model_name,
                **metrics,
            })

    results = pd.DataFrame(rows)

    if results.empty:
        raise ValueError("No transformation results were generated.")

    # Confirm expected transformation coverage.
    found = set(results["transformation"].unique())
    missing = set(TRANSFORMATIONS) - found

    if missing:
        print("\nWARNING: missing transformations:")
        for name in sorted(missing):
            print("  -", name)

    return results


# ---------------------------------------------------------------------
# 6. SAVE METRIC TABLES
# ---------------------------------------------------------------------

def save_metric_tables(results):
    results.to_csv(
        OUTPUT_DIR / "transformation_wise_metrics.csv",
        index=False
    )

    metrics_to_save = [
        "pairs",
        "positive_pairs",
        "negative_pairs",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]

    for metric in metrics_to_save:
        wide_table = results.pivot(
            index="transformation",
            columns="model",
            values=metric,
        )

        wide_table = wide_table.reindex(TRANSFORMATIONS)

        wide_table.to_csv(
            OUTPUT_DIR / f"{metric}_comparison_table.csv"
        )


# ---------------------------------------------------------------------
# 7. RELIABLE BEST-MODEL TABLE
# ---------------------------------------------------------------------

def create_best_model_table(results):
    """
    Find the best model by F1 and ROC-AUC separately for each
    transformation. The loop guarantees one output row per group.
    """

    best_rows = []

    for transformation, group in results.groupby(
        "transformation", sort=False
    ):
        # Select best F1 model.
        best_f1_row = group.loc[group["f1"].idxmax()]

        # Select best AUC model, ignoring NaN AUC values.
        valid_auc = group.dropna(subset=["roc_auc"])

        if not valid_auc.empty:
            best_auc_row = valid_auc.loc[
                valid_auc["roc_auc"].idxmax()
            ]
            best_auc_model = best_auc_row["model"]
            best_auc_value = best_auc_row["roc_auc"]
        else:
            best_auc_model = "Not available"
            best_auc_value = np.nan

        best_rows.append({
            "transformation": transformation,
            "best_f1_model": best_f1_row["model"],
            "best_f1": best_f1_row["f1"],
            "best_auc_model": best_auc_model,
            "best_auc": best_auc_value,
        })

    best = pd.DataFrame(best_rows)

    # Enforce one row for each of the 18 expected transformations.
    best = (
        best.drop_duplicates(subset=["transformation"], keep="first")
        .set_index("transformation")
        .reindex(TRANSFORMATIONS)
        .reset_index()
    )

    best.to_csv(
        OUTPUT_DIR / "best_model_by_transformation.csv",
        index=False
    )

    print("\nBest model by transformation:")
    print(best.to_string(index=False))

    if len(best) != len(TRANSFORMATIONS):
        raise AssertionError(
            f"Expected {len(TRANSFORMATIONS)} transformations, "
            f"but generated {len(best)} rows."
        )

    if best["transformation"].duplicated().any():
        raise AssertionError(
            "Duplicate transformation names found in best-model table."
        )

    print(
        f"\nVerified: exactly {len(best)} unique transformation rows."
    )

    return best


# ---------------------------------------------------------------------
# 8. PLOT F1 AND ROC-AUC COMPARISONS
# ---------------------------------------------------------------------

def plot_metric_comparison(results, metric, title, filename):
    model_order = list(MODEL_FILES.keys())

    x = np.arange(len(TRANSFORMATIONS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(18, 8))

    for model_index, model_name in enumerate(model_order):
        model_rows = (
            results[results["model"] == model_name]
            .set_index("transformation")
            .reindex(TRANSFORMATIONS)
        )

        values = model_rows[metric].to_numpy(dtype=float)

        ax.bar(
            x + (model_index - 1) * width,
            values,
            width,
            label=model_name,
        )

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Transformation setting", fontsize=12)
    ax.set_ylabel(metric.replace("_", " ").upper(), fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(
        TRANSFORMATIONS,
        rotation=55,
        ha="right",
        fontsize=9,
    )

    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="best")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print(f"Saved graph: {OUTPUT_DIR / filename}")


# ---------------------------------------------------------------------
# 9. PRINT RESULTS
# ---------------------------------------------------------------------

def print_summary(results):
    for metric in ["f1", "roc_auc"]:
        print(f"\n{metric.upper()} comparison:")

        table = results.pivot(
            index="transformation",
            columns="model",
            values=metric,
        )

        table = table.reindex(TRANSFORMATIONS)

        print(table.round(4).to_string())

    print("\nPair counts by transformation:")
    counts = (
        results[results["model"] == list(MODEL_FILES.keys())[0]]
        [["transformation", "pairs", "positive_pairs", "negative_pairs"]]
        .set_index("transformation")
        .reindex(TRANSFORMATIONS)
    )
    print(counts.to_string())


# ---------------------------------------------------------------------
# 10. MAIN
# ---------------------------------------------------------------------

def main():
    print("=" * 72)
    print("TRANSFORMATION-WISE DINOv2 MODEL COMPARISON")
    print("=" * 72)

    # Load all three models.
    model_data = {
        model_name: load_model_scores(model_name, csv_path)
        for model_name, csv_path in MODEL_FILES.items()
    }

    # Ensure same test pairs are compared.
    validate_pair_alignment(model_data)

    # Calculate transformation-wise metrics.
    results = calculate_all_transformation_results(model_data)

    # Save metric tables.
    save_metric_tables(results)

    # Generate reliable best-model table.
    best = create_best_model_table(results)

    # Generate graphs.
    plot_metric_comparison(
        results,
        metric="f1",
        title="F1-score Comparison Across 18 Transformations",
        filename="f1_all_transformations.png",
    )

    plot_metric_comparison(
        results,
        metric="roc_auc",
        title="ROC-AUC Comparison Across 18 Transformations",
        filename="roc_auc_all_transformations.png",
    )

    # Print tables in terminal.
    print_summary(results)

    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETED")
    print("=" * 72)
    print(f"Unique transformations: {best['transformation'].nunique()}")
    print(f"Models compared: {len(MODEL_FILES)}")
    print(f"Output folder:\n{OUTPUT_DIR}")

    print(
        "\nMethodological note: transformation subsets overlap. "
        "A pair is included in a transformation subset if either endpoint "
        "has that transformation. Do not treat the 18 subsets as "
        "independent test sets or add their pair counts together."
    )


if __name__ == "__main__":
    main()
