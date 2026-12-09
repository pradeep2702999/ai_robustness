"""
26_plot_transformation_verification_metrics.py

Creates accuracy, precision, recall, F1, FAR and FRR graphs for each
transformation, plus the mean across all transformations.

Place this file in:
    pair_verification/traditional_hashing/

Required input:
    results/transformation_pair_composition_metrics.csv

Run:
    python 26_plot_transformation_verification_metrics.py

Install:
    pip install pandas numpy matplotlib
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "transformation_metric_graphs"
OUTPUT.mkdir(parents=True, exist_ok=True)

INPUT = RESULTS / "transformation_pair_composition_metrics.csv"
ALGORITHMS = ["phash", "dhash", "mhash"]
DISPLAY = {"phash": "pHash", "dhash": "dHash", "mhash": "mHash"}
METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "far": "False Acceptance Rate (FAR)",
    "frr": "False Rejection Rate (FRR)",
}


def split_pair(value):
    parts = [part.strip() for part in str(value).split(" | ", 1)]
    if len(parts) != 2:
        raise ValueError(f"Unexpected transformation pair: {value}")
    return parts


def calculate_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / total if total else np.nan,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far": fp / (fp + tn) if fp + tn else np.nan,
        "frr": fn / (fn + tp) if fn + tp else np.nan,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "pair_count": int(total),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input CSV: {INPUT}")

    df = pd.read_csv(INPUT)
    required = {
        "algorithm", "transformation_pair", "tp", "tn", "fp", "fn",
        "positive_count", "negative_count"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

    df["algorithm"] = df["algorithm"].astype(str).str.lower()
    unknown = set(df["algorithm"]) - set(ALGORITHMS)
    if unknown:
        raise ValueError(f"Unexpected algorithms: {sorted(unknown)}")

    df[["transform_a", "transform_b"]] = df["transformation_pair"].apply(
        lambda x: pd.Series(split_pair(x))
    )
    transformations = sorted(
        set(df["transform_a"]).union(set(df["transform_b"])),
        key=str.lower
    )

    # Per-transformation metrics: include every pair composition in which
    # that transformation appears on either image. Sum confusion counts
    # first, then calculate metrics from those summed counts.
    result_rows = []
    for algorithm in ALGORITHMS:
        alg_df = df[df["algorithm"] == algorithm]
        transform_metrics = {}

        for transform in transformations:
            group = alg_df[
                (alg_df["transform_a"] == transform)
                | (alg_df["transform_b"] == transform)
            ]
            tp = int(group["tp"].sum())
            tn = int(group["tn"].sum())
            fp = int(group["fp"].sum())
            fn = int(group["fn"].sum())
            values = calculate_metrics(tp, tn, fp, fn)
            transform_metrics[transform] = values
            result_rows.append({
                "transformation": transform,
                "algorithm": algorithm,
                **values
            })

        # Macro average: equal weight for each transformation.
        avg_values = {}
        for metric in METRICS:
            metric_values = [
                values[metric] for values in transform_metrics.values()
                if pd.notna(values[metric])
            ]
            avg_values[metric] = (
                float(np.mean(metric_values)) if metric_values else np.nan
            )
        result_rows.append({
            "transformation": "AVERAGE (all transformations)",
            "algorithm": algorithm,
            **avg_values,
            "tp": np.nan, "tn": np.nan, "fp": np.nan, "fn": np.nan,
            "pair_count": np.nan,
        })

    summary = pd.DataFrame(result_rows)
    summary.to_csv(OUTPUT / "transformation_metrics_by_algorithm.csv", index=False)

    # Consistent transformation ordering across all six charts.
    order = (
        summary[summary["transformation"] != "AVERAGE (all transformations)"]
        .groupby("transformation")["f1"].mean()
        .sort_values(ascending=False).index.tolist()
    )
    order.append("AVERAGE (all transformations)")

    # One chart per metric; each bar group compares the three hashes.
    for metric, metric_title in METRICS.items():
        table = summary.pivot_table(
            index="transformation", columns="algorithm",
            values=metric, aggfunc="first"
        ).reindex(index=order, columns=ALGORITHMS)

        ax = table.rename(columns=DISPLAY).plot(
            kind="bar", figsize=(17, 7), width=0.82
        )
        ax.set_title(f"{metric_title} by Transformation — Traditional Hashing")
        ax.set_xlabel("Transformation (last group = mean across transformations)")
        ax.set_ylabel(metric_title)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: f"{value:.0%}")
        )
        ax.tick_params(axis="x", rotation=55)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="Algorithm")
        plt.tight_layout()
        filename = f"{metric}_by_transformation.png"
        plt.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {OUTPUT / filename}")

    # Compact chart containing only the macro-average rows.
    average = summary[
        summary["transformation"] == "AVERAGE (all transformations)"
    ].set_index("algorithm").reindex(ALGORITHMS)
    ax = average[list(METRICS)].rename(columns=METRICS).rename(
        index=DISPLAY
    ).plot(kind="bar", figsize=(12, 6), width=0.8)
    ax.set_title("Mean Verification Metrics Across All Transformations")
    ax.set_xlabel("Hash algorithm")
    ax.set_ylabel("Mean metric value")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(OUTPUT / "average_metrics_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nMacro-average metrics across transformations:")
    print(average[list(METRICS)].round(4).to_string())
    print(f"\nSummary CSV: {OUTPUT / 'transformation_metrics_by_algorithm.csv'}")
    print(f"Graphs saved in: {OUTPUT}")


if __name__ == "__main__":
    main()
