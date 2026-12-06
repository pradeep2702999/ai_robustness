
import os
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# 1. OUTPUT DIRECTORY
# =====================================================

OUTPUT_DIR = "results/final_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# 2. ORIGINAL DATASET RESULTS
# =====================================================

original = {
    "Frozen DINOv2": {
        "Accuracy": 0.902144,
        "Precision": 0.911776,
        "Recall": 0.890448,
        "F1-score": 0.900986,
        "ROC-AUC": 0.960584
    },

    "Residual Adapter": {
        "Accuracy": 0.907212,
        "Precision": 0.892522,
        "Recall": 0.925926,
        "F1-score": 0.908917,
        "ROC-AUC": 0.965553
    },

    "Block-12 Fine-tuned": {
        "Accuracy": 0.904873,
        "Precision": 0.964653,
        "Recall": 0.840546,
        "F1-score": 0.898333,
        "ROC-AUC": 0.945123
    }
}

# =====================================================
# 3. EXTERNAL DATASET RESULTS
# =====================================================

external = {
    "Frozen DINOv2": {
        "Accuracy": 0.744088,
        "Precision": 0.662177,
        "Recall": 0.996622,
        "F1-score": 0.795684,
        "ROC-AUC": 0.978877
    },

    "Residual Adapter": {
        "Accuracy": 0.916385,
        "Precision": 0.870677,
        "Recall": 0.978041,
        "F1-score": 0.921241,
        "ROC-AUC": 0.986475
    },

    "Block-12 Fine-tuned": {
        "Accuracy": 0.890203,
        "Precision": 0.871383,
        "Recall": 0.915541,
        "F1-score": 0.892916,
        "ROC-AUC": 0.965743
    }
}

# =====================================================
# 4. GRAPH GENERATION FUNCTION
# =====================================================

def generate_graph(data, title, filename):

    models = list(data.keys())
    metrics = list(next(iter(data.values())).keys())

    x = np.arange(len(metrics))
    width = 0.24

    fig, ax = plt.subplots(figsize=(13, 7))

    for i, model in enumerate(models):

        values = [
            data[model][metric]
            for metric in metrics
        ]

        positions = x + (i - 1) * width

        bars = ax.bar(
            positions,
            values,
            width,
            label=model
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8
        )

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel(
        "Evaluation Metrics",
        fontsize=12
    )

    ax.set_ylabel(
        "Score",
        fontsize=12
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)

    ax.set_ylim(0, 1.12)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Generated:", output_path)


# =====================================================
# 5. GENERATE ORIGINAL DATASET GRAPH
# =====================================================

generate_graph(
    original,
    "Original Dataset - Model Performance Comparison",
    "original_dataset_performance.png"
)

# =====================================================
# 6. GENERATE EXTERNAL DATASET GRAPH
# =====================================================

generate_graph(
    external,
    "External ReEdit-Bench - Model Performance Comparison",
    "external_dataset_performance.png"
)

# =====================================================
# 7. COMBINED TWO-PANEL GRAPH
# =====================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 7),
    sharey=True
)

datasets = [
    (original, "Original Dataset"),
    (external, "External ReEdit-Bench")
]

metrics = list(next(iter(original.values())).keys())
models = list(original.keys())

x = np.arange(len(metrics))
width = 0.24

for ax, (dataset, dataset_title) in zip(axes, datasets):

    for i, model in enumerate(models):

        values = [
            dataset[model][metric]
            for metric in metrics
        ]

        positions = x + (i - 1) * width

        ax.bar(
            positions,
            values,
            width,
            label=model
        )

    ax.set_title(
        dataset_title,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        metrics,
        rotation=15
    )

    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

axes[0].set_ylabel("Performance Score", fontsize=12)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    bbox_to_anchor=(0.5, -0.02)
)

fig.suptitle(
    "Model Performance: Original vs External Dataset",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0.08, 1, 0.94])

combined_path = os.path.join(
    OUTPUT_DIR,
    "original_vs_external_comparison.png"
)

plt.savefig(
    combined_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAll graphs generated successfully!")
print("Output folder:", OUTPUT_DIR)
