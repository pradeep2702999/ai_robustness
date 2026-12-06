"""
Phase 2: Diffusion diagnostic analysis for DINOv2 pair-verification scores.

Inputs:
  pair_verification/results/validation_baseline_scores.csv
  pair_verification/results/test_baseline_scores.csv

Outputs:
  pair_verification/results/diffusion_diagnostics/
    diffusion_score_summary.csv
    diffusion_pair_counts.csv
    validation_diffusion_score_distributions.png
    test_diffusion_score_distributions.png
    test_diffusion_boxplot.png
    diffusion_pair_type_counts.csv

A pair is included in a diffusion-strength subgroup if either endpoint's
transformation name contains that exact DiffusionImg2Img strength.

Subgroups can overlap: for example, a pair containing diffusion 0.2 and
diffusion 0.4 appears in both relevant groups. This is a diagnostic view,
not a set of mutually exclusive test partitions.

All plots use raw cosine similarity scores. No threshold is selected or
changed by this script.
"""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "diffusion_diagnostics"

INPUTS = {
    "validation": RESULTS / "validation_baseline_scores.csv",
    "test": RESULTS / "test_baseline_scores.csv",
}

LABEL_CANDIDATES = ["label", "labels", "ground_truth", "target", "y_true"]
SCORE_CANDIDATES = [
    "similarity", "similarity_score", "cosine_similarity",
    "cosine_sim", "score", "baseline_score", "prediction_score"
]
T1_CANDIDATES = ["transformation1", "transform1", "image1_transformation"]
T2_CANDIDATES = ["transformation2", "transform2", "image2_transformation"]


def find_column(df, candidates, description):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(
        f"Cannot find {description} column. Available columns: {list(df.columns)}"
    )


def load_data(path, split):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)
    label_col = find_column(df, LABEL_CANDIDATES, "label")
    score_col = find_column(df, SCORE_CANDIDATES, "similarity score")
    t1_col = find_column(df, T1_CANDIDATES, "transformation1")
    t2_col = find_column(df, T2_CANDIDATES, "transformation2")

    out = pd.DataFrame({
        "label": pd.to_numeric(df[label_col], errors="coerce"),
        "score": pd.to_numeric(df[score_col], errors="coerce"),
        "t1": df[t1_col].fillna("unknown").astype(str),
        "t2": df[t2_col].fillna("unknown").astype(str),
    }).dropna(subset=["label", "score"])

    out["label"] = out["label"].astype(int)
    if not set(out["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{split}: labels must be 0/1.")
    print(f"{split}: loaded {len(out):,} rows")
    return out


def strength_mask(df, strength):
    token = f"DiffusionImg2Img_{strength}"
    return (
        df["t1"].str.contains(token, case=False, regex=False)
        | df["t2"].str.contains(token, case=False, regex=False)
    )


def summarize_scores(df, split, group):
    pos = df.loc[df["label"] == 1, "score"].to_numpy()
    neg = df.loc[df["label"] == 0, "score"].to_numpy()

    if len(pos) == 0 or len(neg) == 0:
        return None

    # Histogram-based overlap coefficient, using shared bins and normalized
    # densities. 0 means no histogram overlap; 1 means identical histograms.
    combined = np.concatenate([pos, neg])
    edges = np.histogram_bin_edges(combined, bins=40)
    p_hist, _ = np.histogram(pos, bins=edges, density=True)
    n_hist, _ = np.histogram(neg, bins=edges, density=True)
    widths = np.diff(edges)
    overlap = float(np.sum(np.minimum(p_hist, n_hist) * widths))

    return {
        "split": split,
        "group": group,
        "total_pairs": int(len(df)),
        "positive_pairs": int(len(pos)),
        "negative_pairs": int(len(neg)),
        "positive_mean": float(np.mean(pos)),
        "positive_median": float(np.median(pos)),
        "positive_std": float(np.std(pos, ddof=1)) if len(pos) > 1 else 0.0,
        "positive_p10": float(np.quantile(pos, 0.10)),
        "positive_p90": float(np.quantile(pos, 0.90)),
        "negative_mean": float(np.mean(neg)),
        "negative_median": float(np.median(neg)),
        "negative_std": float(np.std(neg, ddof=1)) if len(neg) > 1 else 0.0,
        "negative_p10": float(np.quantile(neg, 0.10)),
        "negative_p90": float(np.quantile(neg, 0.90)),
        "mean_score_gap_pos_minus_neg": float(np.mean(pos) - np.mean(neg)),
        "histogram_overlap_coefficient": overlap,
    }


def pair_type_label(row):
    a, b = row["t1"], row["t2"]
    a_diff = "DiffusionImg2Img" in a
    b_diff = "DiffusionImg2Img" in b
    if a_diff and b_diff:
        return "diffusion_vs_diffusion"
    if a_diff or b_diff:
        return "diffusion_vs_other"
    return "other_vs_other"


def plot_distributions(df, split, strengths):
    fig, axes = plt.subplots(len(strengths), 1, figsize=(10, 4 * len(strengths)))
    if len(strengths) == 1:
        axes = [axes]

    for ax, strength in zip(axes, strengths):
        subset = df[strength_mask(df, strength)]
        pos = subset.loc[subset["label"] == 1, "score"]
        neg = subset.loc[subset["label"] == 0, "score"]

        if len(pos) == 0 or len(neg) == 0:
            ax.set_title(f"Diffusion {strength}: insufficient pair classes")
            continue

        bins = np.linspace(
            min(subset["score"].min(), -1.0),
            max(subset["score"].max(), 1.0),
            45
        )
        ax.hist(pos, bins=bins, density=True, alpha=0.55, label="Positive: same identity")
        ax.hist(neg, bins=bins, density=True, alpha=0.55, label="Negative: different identities")
        ax.set_title(f"{split.title()} — DiffusionImg2Img {strength}")
        ax.set_xlabel("DINOv2 cosine similarity")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(f"{split.title()} diffusion positive/negative score distributions", y=1.01)
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{split}_diffusion_score_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(df):
    strengths = ["0.2", "0.4", "0.6"]
    data = []
    labels = []
    for strength in strengths:
        subset = df[strength_mask(df, strength)]
        for label, class_name in [(1, "Positive"), (0, "Negative")]:
            scores = subset.loc[subset["label"] == label, "score"].to_numpy()
            if len(scores):
                data.append(scores)
                labels.append(f"{strength}\n{class_name}")

    if not data:
        return

    plt.figure(figsize=(10, 6))
    plt.boxplot(data, tick_labels=labels, showfliers=False)
    plt.ylabel("DINOv2 cosine similarity")
    plt.title("Test score distributions by diffusion strength and pair label")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUTPUT / "test_diffusion_boxplot.png", dpi=300)
    plt.close()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    strengths = ["0.2", "0.4", "0.6"]
    all_summary = []
    all_counts = []
    test_for_plot = None

    for split, path in INPUTS.items():
        df = load_data(path, split)
        if split == "test":
            test_for_plot = df.copy()

        for strength in strengths:
            subset = df[strength_mask(df, strength)].copy()
            row = summarize_scores(subset, split, f"DiffusionImg2Img_{strength}")
            if row:
                all_summary.append(row)
            all_counts.append({
                "split": split,
                "strength": strength,
                "total_pairs": len(subset),
                "positive_pairs": int((subset["label"] == 1).sum()),
                "negative_pairs": int((subset["label"] == 0).sum()),
            })

        # Aggregate all diffusion-involved pairs.
        all_diff_mask = (
            df["t1"].str.contains("DiffusionImg2Img", case=False, regex=False)
            | df["t2"].str.contains("DiffusionImg2Img", case=False, regex=False)
        )
        agg = df[all_diff_mask]
        row = summarize_scores(agg, split, "ALL_DIFFUSION_INVOLVED")
        if row:
            all_summary.append(row)

        plot_distributions(df, split, strengths)

        typed = df[all_diff_mask].copy()
        typed["pair_type"] = typed.apply(pair_type_label, axis=1)
        counts = (
            typed.groupby(["label", "pair_type"])
            .size()
            .rename("pairs")
            .reset_index()
        )
        counts.insert(0, "split", split)
        all_counts.extend(counts.to_dict("records"))

    summary = pd.DataFrame(all_summary)
    summary.to_csv(OUTPUT / "diffusion_score_summary.csv", index=False)

    pd.DataFrame(all_counts).to_csv(OUTPUT / "diffusion_pair_counts.csv", index=False)

    if test_for_plot is not None:
        plot_boxplot(test_for_plot)

    print("\nDIFFUSION SCORE SUMMARY")
    display_cols = [
        "split", "group", "total_pairs", "positive_pairs", "negative_pairs",
        "positive_mean", "negative_mean", "mean_score_gap_pos_minus_neg",
        "histogram_overlap_coefficient"
    ]
    print(summary[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nCompleted. Files saved in:\n{OUTPUT}")
    print("\nInterpretation reminder:")
    print("- Lower positive scores suggest same-identity pairs are becoming less similar.")
    print("- Higher negative scores suggest different-identity pairs are becoming more similar.")
    print("- Greater histogram overlap indicates more difficulty separating the two classes.")
    print("- Overlap coefficient is a descriptive histogram estimate, not a formal inferential statistic.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
