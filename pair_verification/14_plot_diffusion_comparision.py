
import matplotlib.pyplot as plt
import numpy as np
import os

# Output directory
OUTPUT_DIR = "results/diffusion_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Diffusion strengths
diffusion = ["0.2", "0.4", "0.6", "All Diffusion"]

# F1-score results
f1_baseline = [0.9244, 0.7135, 0.3689, 0.7014]
f1_adapter = [0.8913, 0.7464, 0.6190, 0.7566]
f1_finetuned = [0.9070, 0.5347, 0.3179, 0.6294]

# ROC-AUC results
auc_baseline = [0.9706, 0.7686, 0.6526, 0.8159]
auc_adapter = [0.9632, 0.8028, 0.6813, 0.8294]
auc_finetuned = [0.9667, 0.7774, 0.6289, 0.8035]


def plot_comparison(metric_name, baseline, adapter, finetuned):

    x = np.arange(len(diffusion))
    width = 0.24

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(
        x - width,
        baseline,
        width,
        label="Frozen DINOv2 Baseline"
    )

    bars2 = ax.bar(
        x,
        adapter,
        width,
        label="Residual Adapter"
    )

    bars3 = ax.bar(
        x + width,
        finetuned,
        width,
        label="Block 12 Fine-tuned"
    )

    # Add values above each bar
    ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars3, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xlabel("Diffusion Strength", fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(
        f"{metric_name} Comparison Across Diffusion Strengths",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(diffusion)

    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    # Save high-resolution graph
    filename = metric_name.lower().replace("-", "_")
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"{filename}_comparison.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# Generate F1 comparison
plot_comparison(
    "F1-Score",
    f1_baseline,
    f1_adapter,
    f1_finetuned
)

# Generate ROC-AUC comparison
plot_comparison(
    "ROC-AUC",
    auc_baseline,
    auc_adapter,
    auc_finetuned
)

print("Both comparison graphs generated successfully.")
print("Saved in:", OUTPUT_DIR)
