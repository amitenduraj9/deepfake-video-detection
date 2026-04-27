# ============================================================
# ml/evaluate.py
# Evaluation metrics for deepfake detection model
# ============================================================

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(
    model      : torch.nn.Module,
    dataloader : torch.utils.data.DataLoader,
    criterion  : torch.nn.Module,
    device     : str = "cpu"
) -> dict:
    """
    Runs model on entire dataloader and computes metrics.

    Args:
        model      : DeepfakeDetector instance
        dataloader : val or test DataLoader
        criterion  : loss function
        device     : 'cpu' or 'cuda'

    Returns:
        {
          "loss"     : float,
          "accuracy" : float,
          "precision": float,
          "recall"   : float,
          "f1"       : float,
          "confusion_matrix": list
        }
    """

    model.eval()

    all_preds  = []
    all_labels = []
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, labels in dataloader:

            # Move to device
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            logits = model(images)
            loss   = criterion(logits, labels)

            # Predictions
            probs  = torch.softmax(logits, dim=1)
            preds  = torch.argmax(probs, dim=1)

            # Collect
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_loss += loss.item()
            num_batches += 1

    # ── Compute metrics ──────────────────────────────────────
    avg_loss  = total_loss / max(num_batches, 1)
    accuracy  = accuracy_score(all_labels, all_preds)
    precision = precision_score(
        all_labels, all_preds,
        average="binary", zero_division=0
    )
    recall = recall_score(
        all_labels, all_preds,
        average="binary", zero_division=0
    )
    f1 = f1_score(
        all_labels, all_preds,
        average="binary", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds).tolist()

    return {
        "loss"            : round(avg_loss,  4),
        "accuracy"        : round(accuracy * 100, 2),
        "precision"       : round(precision * 100, 2),
        "recall"          : round(recall * 100, 2),
        "f1"              : round(f1 * 100, 2),
        "confusion_matrix": cm,
        "predictions"     : all_preds,
        "ground_truth"    : all_labels,
    }


def print_metrics(metrics: dict, phase: str = "Validation"):
    """Prints metrics in a clean readable format."""
    print(f"\n{'─'*40}")
    print(f"  {phase} Results")
    print(f"{'─'*40}")
    print(f"  Loss      : {metrics['loss']}")
    print(f"  Accuracy  : {metrics['accuracy']}%")
    print(f"  Precision : {metrics['precision']}%")
    print(f"  Recall    : {metrics['recall']}%")
    print(f"  F1 Score  : {metrics['f1']}%")
    print(f"{'─'*40}")

    # Confusion matrix
    cm = metrics["confusion_matrix"]
    if cm:
        print(f"\n  Confusion Matrix:")
        print(f"              Pred:Real  Pred:Fake")
        print(f"  True:Real  [{cm[0][0]:^9} {cm[0][1]:^9}]")
        print(f"  True:Fake  [{cm[1][0]:^9} {cm[1][1]:^9}]")
    print()

    # ============================================================
# Cross-Dataset Evaluation
# ============================================================
def cross_dataset_evaluate(
    model         : torch.nn.Module,
    train_dataset : str,
    test_dataset  : str,
    device        : str = "cpu",
    batch_size    : int = 16
) -> dict:
    """
    Evaluates model trained on one dataset, tested on another.
    Tests generalization across different deepfake types.

    Args:
        model        : trained DeepfakeDetector
        train_dataset: name of dataset used for training
        test_dataset : name of dataset to test on
        device       : cpu or cuda
        batch_size   : batch size for evaluation

    Returns:
        dict with all metrics
    """
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

    from ml.dataset_loader import (
        scan_dataset_folder, DeepfakeDataset,
        get_dataloaders, DATA_DIR
    )
    from ml.augmentation import get_val_transforms
    from torch.utils.data import DataLoader

    print(f"\n[CROSS-EVAL] Train: {train_dataset} → "
          f"Test: {test_dataset}")

    # Load test dataset
    test_folder = os.path.join(DATA_DIR, test_dataset)
    if not os.path.exists(test_folder):
        print(f"[CROSS-EVAL] Dataset not found: {test_folder}")
        return {}

    paths, labels = scan_dataset_folder(test_folder)

    test_ds = DeepfakeDataset(
        paths, labels,
        transform    = get_val_transforms(),
        dataset_name = f"CrossEval-{test_dataset}"
    )

    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = 0
    )

    criterion = torch.nn.CrossEntropyLoss()
    metrics   = evaluate_model(model, test_loader, criterion, device)

    print_metrics(
        metrics,
        phase=f"Cross-Eval ({train_dataset} → {test_dataset})"
    )

    return metrics