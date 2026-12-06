"""Phase 1: transformation-wise analysis of DINOv2 pair-verification results."""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent  # pair_verification/
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "transformation_analysis"
VALIDATION_FILE = RESULTS / "validation_baseline_scores.csv"
TEST_FILE = RESULTS / "test_baseline_scores.csv"
LABEL_CANDIDATES = ["label", "labels", "ground_truth", "target", "y_true"]
SCORE_CANDIDATES = ["similarity", "similarity_score", "cosine_similarity", "cosine_sim", "score", "baseline_score", "prediction_score"]
T1_CANDIDATES = ["transformation1", "transform1", "image1_transformation"]
T2_CANDIDATES = ["transformation2", "transform2", "image2_transformation"]

def find_column(df, candidates, description):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    raise ValueError(f"Cannot identify {description} column. Available columns: {list(df.columns)}. Add its name to the candidate list at the top of this script.")

def load_scores(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Save this script inside pair_verification/ and check that the baseline CSV exists in pair_verification/results/.")
    df = pd.read_csv(path)
    label_col = find_column(df, LABEL_CANDIDATES, "label")
    score_col = find_column(df, SCORE_CANDIDATES, "similarity score")
    t1_col = find_column(df, T1_CANDIDATES, "transformation1")
    t2_col = find_column(df, T2_CANDIDATES, "transformation2")
    out = df.copy()
    out["_label"] = pd.to_numeric(out[label_col], errors="coerce")
    out["_score"] = pd.to_numeric(out[score_col], errors="coerce")
    out["_t1"] = out[t1_col].fillna("unknown").astype(str)
    out["_t2"] = out[t2_col].fillna("unknown").astype(str)
    out = out.dropna(subset=["_label", "_score"])
    out["_label"] = out["_label"].astype(int)
    if not set(out["_label"].unique()).issubset({0, 1}):
        raise ValueError("Pair labels must be 0 or 1.")
    print(f"\nLoaded {path.name}: {len(out):,} pairs; labels={out['_label'].value_counts().to_dict()}")
    print(f"Detected columns: label={label_col}, score={score_col}, transformations={t1_col}/{t2_col}")
    return out

def choose_global_threshold(df):
    y, scores = df["_label"].to_numpy(), df["_score"].to_numpy()
    candidates = np.unique(scores)
    if len(candidates) > 5000:
        candidates = np.unique(np.quantile(candidates, np.linspace(0, 1, 5000)))
    best_threshold, best_f1 = float(candidates[0]), -1.0
    for threshold in candidates:
        value = f1_score(y, (scores >= threshold).astype(int), zero_division=0)
        if value > best_f1:
            best_threshold, best_f1 = float(threshold), float(value)
    return best_threshold, best_f1

def metrics(df, threshold, group):
    y, scores = df["_label"].to_numpy(), df["_score"].to_numpy()
    pred = (scores >= threshold).astype(int)
    return {
        "group": group, "pairs": len(df), "positive_pairs": int((y == 1).sum()),
        "negative_pairs": int((y == 0).sum()), "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan,
        "mean_positive_score": float(scores[y == 1].mean()) if np.any(y == 1) else np.nan,
        "mean_negative_score": float(scores[y == 0].mean()) if np.any(y == 0) else np.nan,
    }

def analyse_split(df, threshold, split_name):
    rows = [metrics(df, threshold, "OVERALL")]
    categories = sorted(set(df["_t1"].unique()) | set(df["_t2"].unique()))
    categories = [c for c in categories if c.lower() not in {"original", "none", "unknown", "nan", ""}]
    for category in categories:
        mask = df["_t1"].str.contains(category, case=False, regex=False) | df["_t2"].str.contains(category, case=False, regex=False)
        subset = df[mask]
        if len(subset) and subset["_label"].nunique() == 2:
            rows.append(metrics(subset, threshold, category))
    diffusion_mask = df["_t1"].str.contains("DiffusionImg2Img", case=False, regex=False) | df["_t2"].str.contains("DiffusionImg2Img", case=False, regex=False)
    diffusion = df[diffusion_mask]
    if len(diffusion) and diffusion["_label"].nunique() == 2:
        rows.append(metrics(diffusion, threshold, "ALL_DIFFUSION_INVOLVED"))
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / f"{split_name}_transformation_metrics.csv", index=False)
    return result

def diffusion_strength(name):
    match = re.search(r"DiffusionImg2Img[_-]?([0-9]+(?:\.[0-9]+)?)", name, re.I)
    return float(match.group(1)) if match else None

def create_plots(test_metrics):
    plot_df = test_metrics[~test_metrics["group"].isin(["OVERALL", "ALL_DIFFUSION_INVOLVED"])].dropna(subset=["roc_auc"]).sort_values("roc_auc")
    if not plot_df.empty:
        plt.figure(figsize=(12, max(6, len(plot_df) * 0.35)))
        plt.barh(plot_df["group"], plot_df["roc_auc"])
        plt.xlabel("ROC-AUC"); plt.ylabel("Transformation-involved pair subset")
        plt.title("DINOv2 Test ROC-AUC by Transformation")
        plt.xlim(0, 1); plt.tight_layout()
        plt.savefig(OUTPUT / "transformation_auc.png", dpi=300); plt.close()
    diffusion = test_metrics[test_metrics["group"].str.contains("DiffusionImg2Img", case=False, regex=False)].copy()
    diffusion["strength"] = diffusion["group"].apply(diffusion_strength)
    diffusion = diffusion.dropna(subset=["strength"]).sort_values("strength")
    diffusion.to_csv(OUTPUT / "diffusion_comparison.csv", index=False)
    for metric, filename, title in [("roc_auc", "diffusion_strength_auc.png", "Test ROC-AUC vs Diffusion Strength"), ("f1", "diffusion_strength_f1.png", "Test F1 vs Diffusion Strength")]:
        if not diffusion.empty:
            plt.figure(figsize=(7, 5)); plt.plot(diffusion["strength"], diffusion[metric], marker="o")
            plt.xlabel("Diffusion Img2Img strength"); plt.ylabel(metric.upper()); plt.title(title)
            plt.xticks(diffusion["strength"].unique()); plt.ylim(0, 1); plt.grid(True, alpha=0.3)
            plt.tight_layout(); plt.savefig(OUTPUT / filename, dpi=300); plt.close()

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    val = load_scores(VALIDATION_FILE)
    test = load_scores(TEST_FILE)
    threshold, val_f1 = choose_global_threshold(val)
    pd.DataFrame([{"threshold_selected_on_validation": threshold, "validation_global_f1": val_f1, "selection_method": "maximum validation F1"}]).to_csv(OUTPUT / "validation_threshold.csv", index=False)
    print(f"\nGlobal threshold selected on validation: {threshold:.6f} (validation F1={val_f1:.4f})")
    val_metrics = analyse_split(val, threshold, "validation")
    test_metrics = analyse_split(test, threshold, "test")
    create_plots(test_metrics)
    columns = ["group", "pairs", "positive_pairs", "negative_pairs", "roc_auc", "accuracy", "precision", "recall", "f1", "mean_positive_score", "mean_negative_score"]
    print("\nTEST RESULTS — same validation-selected global threshold")
    print(test_metrics[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nFinished. Results saved to: {OUTPUT}")

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
