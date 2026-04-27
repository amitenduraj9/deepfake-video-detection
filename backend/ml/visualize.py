# ============================================================
# ml/visualize.py
# Visualization: Confusion Matrix, ROC Curve, Cross-Dataset
# ============================================================

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    auc,
    confusion_matrix,
    classification_report
)

# ── Results folder ───────────────────────────────────────────
RESULTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "results"
)


# ============================================================
# 1. Confusion Matrix
# ============================================================
def plot_confusion_matrix(
    y_true     : list,
    y_pred     : list,
    labels     : list = ["Real", "Fake"],
    title      : str  = "Confusion Matrix",
    save_name  : str  = "confusion_matrix.png"
) -> str:
    """
    Plots and saves a styled confusion matrix.

    Args:
        y_true    : ground truth labels [0=Real, 1=Fake]
        y_pred    : predicted labels
        labels    : class names
        title     : plot title
        save_name : output filename

    Returns:
        saved file path
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    # Compute percentages
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    # Draw heatmap
    sns.heatmap(
        cm,
        annot    = False,
        fmt      = "d",
        cmap     = "Blues",
        ax       = ax,
        linewidths = 1,
        linecolor  = "white",
        cbar     = False,
    )

    # Custom annotations with count + percentage
    for i in range(len(labels)):
        for j in range(len(labels)):
            count = cm[i, j]
            pct   = cm_pct[i, j]
            color = "white" if cm[i, j] > cm.max() / 2 else "#333"
            ax.text(
                j + 0.5, i + 0.4,
                f"{count}",
                ha="center", va="center",
                fontsize=22, fontweight="bold", color=color
            )
            ax.text(
                j + 0.5, i + 0.65,
                f"({pct:.1f}%)",
                ha="center", va="center",
                fontsize=12, color=color
            )

    # Labels
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_yticklabels(labels, fontsize=13, rotation=0)
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label",      fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=16)

    # Stats box
    tn, fp, fn, tp = cm.ravel()
    accuracy  = (tp + tn) / (tp + tn + fp + fn) * 100
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)

    stats_text = (
        f"Accuracy : {accuracy:.1f}%\n"
        f"Precision: {precision:.1f}%\n"
        f"Recall   : {recall:.1f}%\n"
        f"F1 Score : {f1:.1f}%"
    )
    ax.text(
        1.02, 0.5, stats_text,
        transform   = ax.transAxes,
        fontsize    = 11,
        va          = "center",
        ha          = "left",
        fontfamily  = "monospace",
        bbox        = dict(
            boxstyle = "round,pad=0.5",
            facecolor= "#e8f4f8",
            edgecolor= "#aac"
        )
    )

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    print(f"[VISUALIZE] Confusion matrix saved → {save_path}")
    return save_path


# ============================================================
# 2. ROC Curve + AUC
# ============================================================
def plot_roc_curve(
    y_true      : list,
    y_scores    : list,
    dataset_name: str = "Test Set",
    save_name   : str = "roc_curve.png"
) -> dict:
    """
    Plots ROC curve and computes AUC score.

    Args:
        y_true      : ground truth labels [0, 1]
        y_scores    : predicted probabilities for Fake class
        dataset_name: label for the curve
        save_name   : output filename

    Returns:
        {"auc": float, "save_path": str}
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc_score = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    # ── ROC curve ────────────────────────────────────────────
    ax.plot(
        fpr, tpr,
        color     = "#534AB7",
        linewidth = 2.5,
        label     = f"{dataset_name} (AUC = {auc_score:.4f})"
    )

    # ── Random classifier baseline ───────────────────────────
    ax.plot(
        [0, 1], [0, 1],
        color     = "#aaa",
        linewidth = 1.5,
        linestyle = "--",
        label     = "Random Classifier (AUC = 0.50)"
    )

    # ── Shade area under curve ────────────────────────────────
    ax.fill_between(fpr, tpr, alpha=0.08, color="#534AB7")

    # ── Find best threshold (closest to top-left) ─────────────
    best_idx = np.argmax(tpr - fpr)
    best_thr = thresholds[best_idx]
    ax.scatter(
        fpr[best_idx], tpr[best_idx],
        color = "#e74c3c",
        s     = 100,
        zorder= 5,
        label = f"Best threshold = {best_thr:.2f}"
    )

    # ── Styling ───────────────────────────────────────────────
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title("ROC Curve — Deepfake Detection",
                 fontsize=15, fontweight="bold", pad=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3, linestyle="--")

    # AUC interpretation box
    if   auc_score >= 0.90: interp = "Excellent"
    elif auc_score >= 0.80: interp = "Good"
    elif auc_score >= 0.70: interp = "Fair"
    else:                   interp = "Poor"

    ax.text(
        0.98, 0.08,
        f"AUC = {auc_score:.4f}\n({interp})",
        transform   = ax.transAxes,
        fontsize    = 12,
        ha          = "right",
        va          = "bottom",
        fontfamily  = "monospace",
        bbox        = dict(
            boxstyle  = "round,pad=0.4",
            facecolor = "#eef",
            edgecolor = "#aac"
        )
    )

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    print(f"[VISUALIZE] ROC curve saved → {save_path}")
    print(f"[VISUALIZE] AUC Score = {auc_score:.4f} ({interp})")

    return {"auc": round(auc_score, 4), "save_path": save_path}


# ============================================================
# 3. Training History Plot
# ============================================================
def plot_training_history(
    log_csv_path: str,
    save_name   : str = "training_history.png"
) -> str:
    """
    Plots train/val loss and accuracy from training log CSV.

    Args:
        log_csv_path: path to training_log.csv
        save_name   : output filename
    """
    import pandas as pd
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(log_csv_path):
        print(f"[VISUALIZE] Log file not found: {log_csv_path}")
        return None

    df = pd.read_csv(log_csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#f8f9fa")

    colors = {
        "train": "#534AB7",
        "val"  : "#1D9E75"
    }

    # ── Loss plot ─────────────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor("#f8f9fa")
    ax1.plot(
        df["epoch"], df["train_loss"],
        color=colors["train"], linewidth=2,
        marker="o", markersize=4, label="Train Loss"
    )
    ax1.plot(
        df["epoch"], df["val_loss"],
        color=colors["val"], linewidth=2,
        marker="o", markersize=4, label="Val Loss"
    )
    ax1.set_title("Loss per Epoch",
                  fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss",  fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle="--")

    # ── Accuracy plot ─────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#f8f9fa")
    ax2.plot(
        df["epoch"], df["train_accuracy"],
        color=colors["train"], linewidth=2,
        marker="o", markersize=4, label="Train Accuracy"
    )
    ax2.plot(
        df["epoch"], df["val_accuracy"],
        color=colors["val"], linewidth=2,
        marker="o", markersize=4, label="Val Accuracy"
    )
    ax2.set_title("Accuracy per Epoch",
                  fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch",    fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle="--")

    plt.suptitle("Training History — Deepfake Detector",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    save_path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    print(f"[VISUALIZE] Training history saved → {save_path}")
    return save_path


# ============================================================
# 4. Cross-Dataset Evaluation Bar Chart
# ============================================================
def plot_cross_dataset_results(
    results  : dict,
    save_name: str = "cross_dataset_eval.png"
) -> str:
    """
    Plots cross-dataset evaluation results as grouped bar chart.

    Args:
        results: {
            "FF++ → FF++"  : {"accuracy":85, "f1":83, "auc":0.91},
            "FF++ → CelebDF": {"accuracy":71, "f1":69, "auc":0.78},
            ...
        }
        save_name: output filename
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    scenarios = list(results.keys())
    metrics   = ["accuracy", "f1", "auc_pct"]

    # Extract values
    accuracy_vals = [results[s]["accuracy"] for s in scenarios]
    f1_vals       = [results[s]["f1"]       for s in scenarios]
    auc_vals      = [results[s].get("auc", 0) * 100 for s in scenarios]

    x     = np.arange(len(scenarios))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    # ── Grouped bars ──────────────────────────────────────────
    b1 = ax.bar(x - width, accuracy_vals, width,
                label="Accuracy (%)", color="#534AB7", alpha=0.9)
    b2 = ax.bar(x,          f1_vals,       width,
                label="F1 Score (%)",  color="#1D9E75", alpha=0.9)
    b3 = ax.bar(x + width,  auc_vals,      width,
                label="AUC (%)",       color="#E85D4A", alpha=0.9)

    # ── Value labels on bars ──────────────────────────────────
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold"
            )

    # ── Styling ───────────────────────────────────────────────
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title(
        "Cross-Dataset Evaluation\n"
        "(Train → Test scenario)",
        fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.axhline(y=50, color="#aaa", linestyle="--",
               linewidth=1, label="Random baseline")

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    print(f"[VISUALIZE] Cross-dataset results saved → {save_path}")
    return save_path