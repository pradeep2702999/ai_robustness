"""
15_identity_bootstrap_diffusion.py

Identity-aware bootstrap comparison for diffusion subsets:
  DiffusionImg2Img_0.2
  DiffusionImg2Img_0.4
  DiffusionImg2Img_0.6
  All diffusion

Compares:
  Frozen DINOv2
  Residual adapter
  Block 12 fine-tuned

Run from:
  C:\\Users\\prade\\ai_robust\\pair_verification

Uses each model's saved test predictions (thresholds selected on validation).
No model retraining is performed.

Bootstrap method:
  - Resample the 15 test source identities with replacement.
  - Positive pair weight = multiplicity of its source identity.
  - Negative pair weight = product of endpoint identity multiplicities.
  - Compute weighted metrics for each bootstrap replicate.

This is an identity-cluster bootstrap approximation. Pair subsets overlap,
so results should be interpreted as uncertainty estimates, not as proof
of causality or universal generalization.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "diffusion_identity_bootstrap"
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

DIFFUSION_GROUPS = {
    "Diffusion 0.2": {"DiffusionImg2Img_0.2"},
    "Diffusion 0.4": {"DiffusionImg2Img_0.4"},
    "Diffusion 0.6": {"DiffusionImg2Img_0.6"},
    "All diffusion": {
        "DiffusionImg2Img_0.2",
        "DiffusionImg2Img_0.4",
        "DiffusionImg2Img_0.6",
    },
}

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

REQUIRED = {
    "source_id1", "source_id2",
    "transformation1", "transformation2",
    "label", "similarity", "prediction",
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def normalize_identity(value):
    """Normalize IDs such as '082', 82, and '82' to the same string."""
    if pd.isna(value):
        return ""
    value = str(value).strip()
    if re.fullmatch(r"\d+(\.0)?", value):
        return str(int(float(value)))
    return value


def load_scores(model_name, path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {model_name} score file:\n{path}"
        )

    df = pd.read_csv(path)

    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} missing required columns: {sorted(missing)}"
        )

    if "split" in df.columns:
        df = df[
            df["split"].astype(str).str.lower().eq("test")
        ].copy()

    for col in ["source_id1", "source_id2"]:
        df[col] = df[col].map(normalize_identity)

    for col in ["label", "prediction"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    df["similarity"] = pd.to_numeric(
        df["similarity"], errors="raise"
    )

    df["transformation1"] = df["transformation1"].fillna("").astype(str)
    df["transformation2"] = df["transformation2"].fillna("").astype(str)

    return df.reset_index(drop=True)


def verify_alignment(model_data):
    names = list(model_data)
    reference_name = names[0]
    reference = model_data[reference_name]

    columns = [
        "image1", "image2", "source_id1", "source_id2",
        "transformation1", "transformation2", "label",
    ]

    for name in names[1:]:
        current = model_data[name]

        if len(current) != len(reference):
            raise ValueError(
                f"Row count mismatch: {reference_name}={len(reference)}, "
                f"{name}={len(current)}"
            )

        for col in columns:
            if col in reference.columns and col in current.columns:
                a = reference[col].fillna("").astype(str).reset_index(drop=True)
                b = current[col].fillna("").astype(str).reset_index(drop=True)
                if not a.equals(b):
                    raise ValueError(
                        f"Test rows are not aligned: {name}, column {col}"
                    )

    print("Verified: all models have matching test pairs and identities.")


def select_group(df, transformation_names):
    mask = (
        df["transformation1"].isin(transformation_names)
        | df["transformation2"].isin(transformation_names)
    )
    return df.loc[mask].copy().reset_index(drop=True)


def metric_values(y_true, y_pred, y_score, weights):
    """Weighted metrics; return NaN AUC if only one class remains."""
    total_weight = weights.sum()
    if total_weight <= 0:
        return None

    result = {
        "accuracy": accuracy_score(
            y_true, y_pred, sample_weight=weights
        ),
        "precision": precision_score(
            y_true, y_pred, sample_weight=weights, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, sample_weight=weights, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, sample_weight=weights, zero_division=0
        ),
    }

    if len(np.unique(y_true[weights > 0])) == 2:
        result["roc_auc"] = roc_auc_score(
            y_true, y_score, sample_weight=weights
        )
    else:
        result["roc_auc"] = np.nan

    return result


def identity_pair_weights(df, multiplicity):
    """
    Generate bootstrap weights:
      positive: m(identity)
      negative: m(identity1) * m(identity2)
    """
    ids1 = df["source_id1"].tolist()
    ids2 = df["source_id2"].tolist()
    labels = df["label"].to_numpy()

    weights = np.zeros(len(df), dtype=float)

    for i, (id1, id2, label) in enumerate(zip(ids1, ids2, labels)):
        m1 = multiplicity.get(id1, 0)
        m2 = multiplicity.get(id2, 0)

        if label == 1:
            # A positive pair should refer to one source identity.
            weights[i] = m1
        else:
            weights[i] = m1 * m2

    return weights


def observed_metrics(df):
    y = df["label"].to_numpy()
    pred = df["prediction"].to_numpy()
    score = df["similarity"].to_numpy()
    weights = np.ones(len(df), dtype=float)
    return metric_values(y, pred, score, weights)


# ---------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------

def run_bootstrap(model_data):
    rng = np.random.default_rng(RANDOM_SEED)

    all_test_ids = sorted(
        set(model_data["Frozen DINOv2"]["source_id1"])
        | set(model_data["Frozen DINOv2"]["source_id2"])
    )
    n_ids = len(all_test_ids)

    print(f"Unique test identities: {n_ids}")
    if n_ids < 2:
        raise ValueError("Not enough unique identities for bootstrap.")

    # Same sampled identity multiplicities are used for all models/groups.
    replicate_rows = []
    observed_rows = []

    for group_name, transformations in DIFFUSION_GROUPS.items():
        group_frames = {
            model: select_group(df, transformations)
            for model, df in model_data.items()
        }

        # Observed metrics using the full, unweighted test subset.
        for model_name, subset in group_frames.items():
            metrics = observed_metrics(subset)
            observed_rows.append({
                "group": group_name,
                "model": model_name,
                "pairs": len(subset),
                **metrics,
            })

        # Pre-extract arrays for speed.
        arrays = {}
        for model_name, subset in group_frames.items():
            arrays[model_name] = {
                "df": subset,
                "y": subset["label"].to_numpy(),
                "pred": subset["prediction"].to_numpy(),
                "score": subset["similarity"].to_numpy(),
            }

        for b in range(N_BOOTSTRAPS):
            sampled = rng.choice(
                all_test_ids, size=n_ids, replace=True
            )
            multiplicity = {
                identity: int(np.sum(sampled == identity))
                for identity in all_test_ids
            }

            for model_name, arr in arrays.items():
                subset = arr["df"]
                weights = identity_pair_weights(subset, multiplicity)

                # Skip replicate if no pairs have positive bootstrap weight.
                if weights.sum() <= 0:
                    continue

                metrics = metric_values(
                    arr["y"], arr["pred"], arr["score"], weights
                )
                if metrics is None:
                    continue

                replicate_rows.append({
                    "replicate": b,
                    "group": group_name,
                    "model": model_name,
                    **metrics,
                })

            if (b + 1) % 500 == 0:
                print(
                    f"{group_name}: completed "
                    f"{b + 1}/{N_BOOTSTRAPS} bootstrap replicates"
                )

    observed = pd.DataFrame(observed_rows)
    replicates = pd.DataFrame(replicate_rows)

    observed.to_csv(
        OUTPUT_DIR / "observed_diffusion_metrics.csv", index=False
    )
    replicates.to_csv(
        OUTPUT_DIR / "bootstrap_replicates.csv", index=False
    )

    return observed, replicates


# ---------------------------------------------------------------------
# Confidence intervals and paired model differences
# ---------------------------------------------------------------------

def summarize_model_intervals(replicates):
    alpha = 1.0 - CONFIDENCE_LEVEL
    rows = []

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    for (group, model), group_df in replicates.groupby(["group", "model"]):
        for metric in metrics:
            values = group_df[metric].dropna().to_numpy()
            if len(values) == 0:
                continue

            rows.append({
                "group": group,
                "model": model,
                "metric": metric,
                "bootstrap_mean": float(np.mean(values)),
                "ci_lower": float(np.quantile(values, alpha / 2)),
                "ci_upper": float(np.quantile(values, 1 - alpha / 2)),
                "valid_replicates": len(values),
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(
        OUTPUT_DIR / "model_metric_confidence_intervals.csv",
        index=False
    )
    return summary


def summarize_paired_differences(replicates):
    """
    Calculate paired bootstrap differences using identical replicate IDs.
    Main comparisons are Adapter - Baseline and Fine-tuned - Baseline.
    """
    comparisons = [
        ("Residual adapter", "Frozen DINOv2"),
        ("Block 12 fine-tuned", "Frozen DINOv2"),
        ("Block 12 fine-tuned", "Residual adapter"),
    ]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    alpha = 1.0 - CONFIDENCE_LEVEL

    rows = []

    for group in DIFFUSION_GROUPS:
        for model_a, model_b in comparisons:
            for metric in metrics:
                a = replicates[
                    (replicates["group"] == group)
                    & (replicates["model"] == model_a)
                ][["replicate", metric]].rename(
                    columns={metric: "a"}
                )

                b = replicates[
                    (replicates["group"] == group)
                    & (replicates["model"] == model_b)
                ][["replicate", metric]].rename(
                    columns={metric: "b"}
                )

                paired = a.merge(b, on="replicate", how="inner").dropna()
                if paired.empty:
                    continue

                delta = paired["a"].to_numpy() - paired["b"].to_numpy()

                rows.append({
                    "group": group,
                    "comparison": f"{model_a} minus {model_b}",
                    "metric": metric,
                    "observed_bootstrap_mean_difference": float(np.mean(delta)),
                    "ci_lower": float(np.quantile(delta, alpha / 2)),
                    "ci_upper": float(np.quantile(delta, 1 - alpha / 2)),
                    "valid_replicates": len(delta),
                    "ci_excludes_zero": bool(
                        np.quantile(delta, alpha / 2) > 0
                        or np.quantile(delta, 1 - alpha / 2) < 0
                    ),
                })

    differences = pd.DataFrame(rows)
    differences.to_csv(
        OUTPUT_DIR / "paired_model_difference_confidence_intervals.csv",
        index=False
    )
    return differences


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    print("=" * 72)
    print("IDENTITY-AWARE BOOTSTRAP: DIFFUSION ROBUSTNESS")
    print("=" * 72)

    model_data = {
        name: load_scores(name, path)
        for name, path in MODEL_FILES.items()
    }

    verify_alignment(model_data)

    observed, replicates = run_bootstrap(model_data)

    intervals = summarize_model_intervals(replicates)
    differences = summarize_paired_differences(replicates)

    print("\nOBSERVED DIFFUSION METRICS")
    print(
        observed[
            ["group", "model", "pairs", "f1", "roc_auc"]
        ].round(4).to_string(index=False)
    )

    print("\nPAIRED BOOTSTRAP DIFFERENCES")
    print(
        differences[
            [
                "group", "comparison", "metric",
                "ci_lower", "ci_upper", "ci_excludes_zero"
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nSaved outputs to:\n{OUTPUT_DIR}")
    print(
        "\nInterpretation: a 95% confidence interval for a paired "
        "difference that includes zero does not establish a clear "
        "difference at the 5% level. With only 15 test identities, "
        "intervals may be wide and bootstrap estimates are uncertain."
    )


if __name__ == "__main__":
    main()
