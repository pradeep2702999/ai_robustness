"""
Identity-aware paired bootstrap comparison:
Original DINOv2 baseline vs diffusion-aware residual adapter.

Run from:
    C:\\Users\\prade\\ai_robust\\pair_verification

Command:
    python 12_identity_aware_bootstrap.py

Inputs:
    results/test_pair_scores.csv
    results/residual_adapter_diffusion/test_pair_scores.csv

The two files must describe the same test pairs. Source IDs are normalized
so that numeric strings such as "082", "82", and "82.0" are treated equally.

Bootstrap method:
    Resample source identities with replacement.
    Positive (same-identity) pair weight = multiplicity of that identity.
    Negative (different-identity) pair weight = product of endpoint
    identity multiplicities.
    Apply the exact same weights to both models in every replicate.

F1 uses each model's saved predictions, which were generated using its
own validation-selected threshold. ROC-AUC uses the saved similarity scores.

Caution:
    There are only 15 test identities. Cluster bootstrap intervals may be
    unstable with so few clusters. Interpret them cautiously.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

BASELINE_FILE = ROOT / "results" / "test_pair_scores.csv"
ADAPTER_FILE = (
    ROOT
    / "results"
    / "residual_adapter_diffusion"
    / "test_pair_scores.csv"
)

OUTPUT_DIR = ROOT / "results" / "identity_bootstrap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 2000
SEED = 42
CONFIDENCE_LEVEL = 0.95

REQUIRED_COLUMNS = {
    "image1",
    "image2",
    "source_id1",
    "source_id2",
    "label",
    "similarity",
    "prediction",
}


# ============================================================
# SOURCE ID NORMALIZATION
# ============================================================

def normalize_id(value):
    """
    Normalize IDs without changing meaningful alphanumeric IDs.

    Examples:
        "082"   -> "82"
        "005"   -> "5"
        "82.0"  -> "82"
        "abc01" -> "abc01"
    """
    if pd.isna(value):
        raise ValueError("A source ID is missing.")

    value = str(value).strip()

    if not value:
        raise ValueError("An empty source ID was found.")

    # Integer-form numeric strings, including leading zeros.
    if re.fullmatch(r"[+-]?\d+", value):
        return str(int(value))

    # Numeric strings that were serialized as floats, e.g. "82.0".
    if re.fullmatch(r"[+-]?\d+\.0+", value):
        return str(int(float(value)))

    return value


# ============================================================
# LOAD AND VALIDATE CSV FILES
# ============================================================

def load_csv(path, model_name):
    if not path.exists():
        raise FileNotFoundError(
            f"\nCould not find the {model_name} CSV:\n{path}\n"
            "Check the file path and filename."
        )

    df = pd.read_csv(path, dtype=str)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{model_name} CSV is missing columns: {sorted(missing)}"
        )

    # Normalize source IDs before pair alignment checks.
    df["source_id1"] = df["source_id1"].apply(normalize_id)
    df["source_id2"] = df["source_id2"].apply(normalize_id)

    # Normalize image paths as trimmed strings.
    for column in ["image1", "image2"]:
        df[column] = df[column].astype(str).str.strip()

    # Convert numerical columns and check for invalid values.
    for column in ["label", "prediction", "similarity"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError(
            f"{model_name} CSV contains missing required values."
        )

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{model_name}: label values must be 0 or 1.")

    if not set(df["prediction"].unique()).issubset({0, 1}):
        raise ValueError(f"{model_name}: prediction values must be 0 or 1.")

    if df["label"].nunique() != 2:
        raise ValueError(
            f"{model_name}: both positive and negative labels are required."
        )

    if not np.isfinite(df["similarity"].to_numpy(dtype=float)).all():
        raise ValueError(
            f"{model_name}: similarity contains non-finite values."
        )

    df["label"] = df["label"].astype(int)
    df["prediction"] = df["prediction"].astype(int)
    df["similarity"] = df["similarity"].astype(float)

    # Verify that positive pairs really have the same identity and
    # negative pairs have different identities.
    same_identity = (
        df["source_id1"].to_numpy()
        == df["source_id2"].to_numpy()
    )
    labels = df["label"].to_numpy()

    inconsistent = (
        ((labels == 1) & (~same_identity))
        | ((labels == 0) & same_identity)
    )

    if np.any(inconsistent):
        examples = np.where(inconsistent)[0][:10].tolist()
        raise ValueError(
            f"{model_name}: labels conflict with source IDs at rows "
            f"{examples}. Check the pair CSV construction."
        )

    return df


def validate_pair_alignment(baseline, adapter):
    if len(baseline) != len(adapter):
        raise ValueError(
            f"Different pair counts: baseline={len(baseline)}, "
            f"adapter={len(adapter)}"
        )

    columns = [
        "image1",
        "image2",
        "source_id1",
        "source_id2",
        "label",
    ]

    for column in columns:
        left = baseline[column].astype(str).to_numpy()
        right = adapter[column].astype(str).to_numpy()

        if not np.array_equal(left, right):
            mismatch = np.where(left != right)[0][:10].tolist()

            print(f"\nAlignment mismatch in column: {column}")
            for index in mismatch[:5]:
                print(
                    f"Row {index}: baseline={left[index]!r}, "
                    f"adapter={right[index]!r}"
                )

            raise ValueError(
                f"Pair alignment failed for '{column}'. "
                f"First mismatched rows: {mismatch}"
            )

    print(
        "Pair alignment verified: same images, identities, labels "
        "and row order."
    )


# ============================================================
# IDENTITY-AWARE PAIR WEIGHTS
# ============================================================

def make_identity_weights(df, multiplicities):
    """
    Create a bootstrap weight for each pair.

    Positive pair:
        weight = multiplicity of its single source identity

    Negative pair:
        weight = multiplicity(identity 1) *
                 multiplicity(identity 2)
    """
    id1 = df["source_id1"].to_numpy(dtype=str)
    id2 = df["source_id2"].to_numpy(dtype=str)

    m1 = np.array(
        [multiplicities.get(identity, 0) for identity in id1],
        dtype=np.float64,
    )
    m2 = np.array(
        [multiplicities.get(identity, 0) for identity in id2],
        dtype=np.float64,
    )

    same_identity = id1 == id2

    return np.where(
        same_identity,
        m1,
        m1 * m2,
    )


# ============================================================
# METRIC CALCULATION
# ============================================================

def weighted_metrics(df, weights):
    valid = weights > 0

    if not np.any(valid):
        return None

    y = df["label"].to_numpy(dtype=int)[valid]
    predictions = df["prediction"].to_numpy(dtype=int)[valid]
    scores = df["similarity"].to_numpy(dtype=float)[valid]
    sample_weights = weights[valid]

    if len(np.unique(y)) < 2:
        return None

    return {
        "accuracy": accuracy_score(
            y, predictions, sample_weight=sample_weights
        ),
        "precision": precision_score(
            y,
            predictions,
            sample_weight=sample_weights,
            zero_division=0,
        ),
        "recall": recall_score(
            y,
            predictions,
            sample_weight=sample_weights,
            zero_division=0,
        ),
        "f1": f1_score(
            y,
            predictions,
            sample_weight=sample_weights,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y,
            scores,
            sample_weight=sample_weights,
        ),
    }


def ordinary_metrics(df):
    y = df["label"].to_numpy(dtype=int)
    predictions = df["prediction"].to_numpy(dtype=int)
    scores = df["similarity"].to_numpy(dtype=float)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, scores),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("Loading baseline and adapter test scores...")

    baseline = load_csv(BASELINE_FILE, "Baseline")
    adapter = load_csv(ADAPTER_FILE, "Residual adapter")

    validate_pair_alignment(baseline, adapter)

    identities = sorted(
        set(baseline["source_id1"])
        | set(baseline["source_id2"])
    )

    n_identities = len(identities)
    n_pairs = len(baseline)

    print(f"Test pairs: {n_pairs}")
    print(f"Unique source identities: {n_identities}")
    print(f"Requested bootstrap replicates: {N_BOOTSTRAPS}")

    if n_identities < 5:
        raise ValueError(
            "Fewer than five identities were found. "
            "Check the source ID columns."
        )

    # Original observed metrics on the complete test set.
    baseline_point = ordinary_metrics(baseline)
    adapter_point = ordinary_metrics(adapter)

    point_rows = []

    for metric in baseline_point:
        point_rows.append({
            "metric": metric,
            "baseline": baseline_point[metric],
            "adapter": adapter_point[metric],
            "adapter_minus_baseline": (
                adapter_point[metric] - baseline_point[metric]
            ),
        })

    pd.DataFrame(point_rows).to_csv(
        OUTPUT_DIR / "observed_test_metrics.csv",
        index=False,
    )

    # Bootstrap paired comparisons.
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]

    rng = np.random.default_rng(SEED)
    bootstrap_rows = []

    completed = 0
    attempts = 0
    max_attempts = N_BOOTSTRAPS * 20

    while completed < N_BOOTSTRAPS and attempts < max_attempts:
        attempts += 1

        # Sample identities with replacement.
        sampled_ids = rng.choice(
            identities,
            size=n_identities,
            replace=True,
        )

        sampled_unique, counts = np.unique(
            sampled_ids,
            return_counts=True,
        )

        multiplicities = {
            str(identity): int(count)
            for identity, count in zip(sampled_unique, counts)
        }

        # Same pair weights are used for both models.
        pair_weights = make_identity_weights(
            baseline,
            multiplicities,
        )

        baseline_result = weighted_metrics(
            baseline,
            pair_weights,
        )
        adapter_result = weighted_metrics(
            adapter,
            pair_weights,
        )

        # Skip resamples containing only one label class.
        if baseline_result is None or adapter_result is None:
            continue

        completed += 1

        result_row = {"bootstrap": completed}

        for metric in metric_names:
            baseline_value = float(baseline_result[metric])
            adapter_value = float(adapter_result[metric])

            result_row[f"baseline_{metric}"] = baseline_value
            result_row[f"adapter_{metric}"] = adapter_value
            result_row[f"delta_{metric}"] = (
                adapter_value - baseline_value
            )

        result_row["identities_in_resample"] = len(sampled_unique)
        bootstrap_rows.append(result_row)

        if completed % 200 == 0:
            print(
                f"Completed {completed}/{N_BOOTSTRAPS} "
                "valid bootstrap resamples"
            )

    if completed < N_BOOTSTRAPS:
        raise RuntimeError(
            f"Could complete only {completed} valid resamples "
            f"after {attempts} attempts."
        )

    bootstrap_df = pd.DataFrame(bootstrap_rows)

    bootstrap_df.to_csv(
        OUTPUT_DIR / "bootstrap_replicates.csv",
        index=False,
    )

    # ========================================================
    # CONFIDENCE INTERVALS
    # ========================================================

    alpha = 1.0 - CONFIDENCE_LEVEL
    lower_quantile = alpha / 2.0
    upper_quantile = 1.0 - alpha / 2.0

    summary_rows = []

    for metric in metric_names:

        # Baseline interval.
        baseline_values = bootstrap_df[
            f"baseline_{metric}"
        ].to_numpy()

        summary_rows.append({
            "comparison": "baseline",
            "metric": metric,
            "observed_value": baseline_point[metric],
            "ci_lower": np.quantile(
                baseline_values, lower_quantile
            ),
            "ci_upper": np.quantile(
                baseline_values, upper_quantile
            ),
            "confidence_level": CONFIDENCE_LEVEL,
        })

        # Adapter interval.
        adapter_values = bootstrap_df[
            f"adapter_{metric}"
        ].to_numpy()

        summary_rows.append({
            "comparison": "adapter",
            "metric": metric,
            "observed_value": adapter_point[metric],
            "ci_lower": np.quantile(
                adapter_values, lower_quantile
            ),
            "ci_upper": np.quantile(
                adapter_values, upper_quantile
            ),
            "confidence_level": CONFIDENCE_LEVEL,
        })

        # Paired difference interval.
        delta_values = bootstrap_df[
            f"delta_{metric}"
        ].to_numpy()

        delta_lower = float(
            np.quantile(delta_values, lower_quantile)
        )
        delta_upper = float(
            np.quantile(delta_values, upper_quantile)
        )

        probability_delta_le_zero = float(
            np.mean(delta_values <= 0)
        )

        approximate_two_sided_tail = min(
            1.0,
            2.0 * min(
                np.mean(delta_values <= 0),
                np.mean(delta_values >= 0),
            ),
        )

        summary_rows.append({
            "comparison": "adapter_minus_baseline",
            "metric": metric,
            "observed_value": (
                adapter_point[metric] - baseline_point[metric]
            ),
            "ci_lower": delta_lower,
            "ci_upper": delta_upper,
            "confidence_level": CONFIDENCE_LEVEL,
            "bootstrap_probability_delta_le_zero": (
                probability_delta_le_zero
            ),
            "approx_two_sided_bootstrap_tail": (
                approximate_two_sided_tail
            ),
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        OUTPUT_DIR / "bootstrap_confidence_intervals.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\n========== OBSERVED TEST METRICS ==========")

    print(
        pd.DataFrame(point_rows).to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\n========== IDENTITY-AWARE BOOTSTRAP ==========")
    print(f"Valid replicates: {completed}")
    print(f"Test identities: {n_identities}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")

    delta_summary = summary_df[
        summary_df["comparison"] == "adapter_minus_baseline"
    ]

    print("\nAdapter minus baseline:")

    for _, row in delta_summary.iterrows():
        print(
            f"{row['metric']:>10}: "
            f"delta={row['observed_value']:+.5f}, "
            f"95% CI=[{row['ci_lower']:+.5f}, "
            f"{row['ci_upper']:+.5f}]"
        )

    print("\n========== OUTPUT FILES ==========")
    print(
        "Observed metrics:",
        OUTPUT_DIR / "observed_test_metrics.csv",
    )
    print("Confidence intervals:", summary_path)
    print(
        "Bootstrap replicates:",
        OUTPUT_DIR / "bootstrap_replicates.csv",
    )

    print(
        "\nCAUTION: Only "
        f"{n_identities} test identities are available. "
        "Interpret these cluster-bootstrap intervals cautiously."
    )


if __name__ == "__main__":
    main()
