# ============================================================
# ml/test_evaluate.py
# Tests all evaluation metrics + visualizations
# Run: python -m ml.test_evaluate (from backend/)
# ============================================================

import os
import sys
import torch
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ml.model    import DeepfakeDetector
from ml.visualize import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_cross_dataset_results,
    plot_training_history,
)
from ml.evaluate import cross_dataset_evaluate


def generate_dummy_predictions(n=200):
    """
    Generates dummy predictions for testing visualizations.
    Simulates a model that is ~75% accurate.
    """
    np.random.seed(42)

    # Ground truth: 50% real, 50% fake
    y_true = [0] * (n // 2) + [1] * (n // 2)

    # Predictions: 75% correct
    y_pred = []
    y_scores = []  # fake probability scores

    for label in y_true:
        correct = np.random.random() < 0.75
        pred    = label if correct else (1 - label)
        score   = np.random.uniform(0.6, 0.95) if pred == 1 \
                  else np.random.uniform(0.05, 0.4)
        y_pred.append(pred)
        y_scores.append(score)

    return y_true, y_pred, y_scores


def test_confusion_matrix():
    print("\n" + "="*50)
    print("TEST 1: Confusion Matrix")
    print("="*50)

    y_true, y_pred, _ = generate_dummy_predictions(200)

    path = plot_confusion_matrix(
        y_true = y_true,
        y_pred = y_pred,
        title  = "Deepfake Detection — Confusion Matrix"
    )

    print(f"✅ Saved to: {path}\n")


def test_roc_curve():
    print("\n" + "="*50)
    print("TEST 2: ROC Curve + AUC")
    print("="*50)

    y_true, _, y_scores = generate_dummy_predictions(200)

    result = plot_roc_curve(
        y_true       = y_true,
        y_scores     = y_scores,
        dataset_name = "Test Set"
    )

    print(f"✅ AUC = {result['auc']}")
    print(f"✅ Saved to: {result['save_path']}\n")


def test_cross_dataset_chart():
    print("\n" + "="*50)
    print("TEST 3: Cross-Dataset Bar Chart")
    print("="*50)

    # Simulate cross-dataset results
    results = {
        "FF++ → FF++"    : {"accuracy": 87.5, "f1": 85.2, "auc": 0.93},
        "FF++ → CelebDF" : {"accuracy": 71.3, "f1": 68.9, "auc": 0.77},
        "CelebDF → FF++" : {"accuracy": 68.1, "f1": 65.4, "auc": 0.74},
        "Combined → Both": {"accuracy": 82.6, "f1": 80.1, "auc": 0.89},
    }

    path = plot_cross_dataset_results(results)
    print(f"✅ Saved to: {path}\n")


def test_training_history():
    print("\n" + "="*50)
    print("TEST 4: Training History Plot")
    print("="*50)

    # Create dummy log CSV for testing
    import pandas as pd
    import os

    log_dir  = os.path.join(
        os.path.dirname(__file__), "..", "..", "logs"
    )
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "training_log.csv")

    # Simulate improving training
    epochs = list(range(1, 11))
    data   = {
        "epoch"         : epochs,
        "train_loss"    : [0.69 - i*0.04 for i in range(10)],
        "val_loss"      : [0.67 - i*0.03 for i in range(10)],
        "train_accuracy": [52 + i*3.5    for i in range(10)],
        "val_accuracy"  : [54 + i*2.8    for i in range(10)],
    }

    pd.DataFrame(data).to_csv(log_path, index=False)
    path = plot_training_history(log_path)
    print(f"✅ Saved to: {path}\n")


# ── Run all tests ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🧪 Running Evaluation Tests...")

    test_confusion_matrix()
    test_roc_curve()
    test_cross_dataset_chart()
    test_training_history()

    print("="*50)
    print("✅ All evaluation tests passed!")
    print(f"📂 Results saved in: results/")
    print("="*50 + "\n")