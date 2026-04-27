# ============================================================
# ml/train.py
# Full training pipeline for Deepfake Detection
# Run: python -m ml.train (from backend/ folder)
# ============================================================

import os
import sys
import time
import csv
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Add backend/ to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ml.model         import DeepfakeDetector, load_model
from ml.dataset_loader import build_combined_dataset, get_dataloaders
from ml.evaluate      import evaluate_model, print_metrics


# ============================================================
# Training Config — Edit these settings
# ============================================================
CONFIG = {
    # Dataset
    "dataset_names" : ["faceforensics", "celebdf"],
    "max_per_class" : None,      # None = use all images
    "val_split"     : 0.2,
    "test_split"    : 0.1,

    # Training
    "epochs"        : 20,        # total training epochs
    "batch_size"    : 16,        # reduce to 8 if RAM issues
    "learning_rate" : 1e-4,      # AdamW learning rate
    "weight_decay"  : 1e-4,      # L2 regularization
    "num_workers"   : 0,         # 0 = safe on Windows

    # Model
    "device"        : "cuda" if torch.cuda.is_available() else "cpu",
    "pretrained"    : True,

    # Paths
    "checkpoint_dir": os.path.join(
        os.path.dirname(__file__), "..", "..", "checkpoints"
    ),
    "log_dir"       : os.path.join(
        os.path.dirname(__file__), "..", "..", "logs"
    ),
    "best_model_name": "best_model.pth",

    # Early stopping
    "patience"      : 5,         # stop if no improvement for 5 epochs
}


# ============================================================
# Main Training Function
# ============================================================
def train():
    print("\n" + "="*60)
    print("  🚀 Deepfake Detection — Training Started")
    print("="*60)
    print(f"  Device     : {CONFIG['device']}")
    print(f"  Epochs     : {CONFIG['epochs']}")
    print(f"  Batch size : {CONFIG['batch_size']}")
    print(f"  LR         : {CONFIG['learning_rate']}")
    print("="*60 + "\n")

    # ── Setup folders ─────────────────────────────────────────
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CONFIG["log_dir"],        exist_ok=True)

    device = CONFIG["device"]

    # ── Load datasets ─────────────────────────────────────────
    print("[TRAIN] Loading datasets...")
    datasets = build_combined_dataset(
        dataset_names = CONFIG["dataset_names"],
        val_split     = CONFIG["val_split"],
        test_split    = CONFIG["test_split"],
        max_per_class = CONFIG["max_per_class"],
    )

    loaders = get_dataloaders(
        datasets    = datasets,
        batch_size  = CONFIG["batch_size"],
        num_workers = CONFIG["num_workers"],
        balanced    = True,
    )

    # ── Build model ───────────────────────────────────────────
    print("\n[TRAIN] Building model...")
    model = DeepfakeDetector(pretrained=CONFIG["pretrained"])
    model = model.to(device)

    # ── Loss + Optimizer + Scheduler ─────────────────────────
    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr           = CONFIG["learning_rate"],
        weight_decay = CONFIG["weight_decay"],
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max = CONFIG["epochs"],
        eta_min = 1e-6
    )

    # ── Training state ────────────────────────────────────────
    best_f1        = 0.0
    best_epoch     = 0
    patience_count = 0
    log_rows       = []

    best_model_path = os.path.join(
        CONFIG["checkpoint_dir"],
        CONFIG["best_model_name"]
    )

    # ============================================================
    # Training Loop
    # ============================================================
    for epoch in range(1, CONFIG["epochs"] + 1):

        epoch_start = time.time()
        print(f"\n{'='*60}")
        print(f"  Epoch {epoch}/{CONFIG['epochs']}  "
              f"| LR: {scheduler.get_last_lr()[0]:.2e}")
        print(f"{'='*60}")

        # ── Training phase ────────────────────────────────────
        model.train()

        train_loss   = 0.0
        train_correct = 0
        train_total  = 0

        progress = tqdm(
            loaders["train"],
            desc    = f"  Training",
            ncols   = 70,
            leave   = True
        )

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            logits = model(images)
            loss   = criterion(logits, labels)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track metrics
            preds         = torch.argmax(logits, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += labels.size(0)
            train_loss    += loss.item()

            # Update progress bar
            progress.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc" : f"{100*train_correct/train_total:.1f}%"
            })

        # ── Compute train metrics ─────────────────────────────
        avg_train_loss = train_loss / len(loaders["train"])
        train_accuracy = 100 * train_correct / train_total

        print(f"\n  Train Loss    : {avg_train_loss:.4f}")
        print(f"  Train Accuracy: {train_accuracy:.2f}%")

        # ── Validation phase ──────────────────────────────────
        print("\n  Running validation...")
        val_metrics = evaluate_model(
            model, loaders["val"], criterion, device
        )
        print_metrics(val_metrics, phase="Validation")

        # ── Scheduler step ────────────────────────────────────
        scheduler.step()

        # ── Save best model ───────────────────────────────────
        current_f1 = val_metrics["f1"]

        if current_f1 > best_f1:
            best_f1    = current_f1
            best_epoch = epoch
            patience_count = 0

            torch.save(model.state_dict(), best_model_path)
            print(f"  ✅ Best model saved! "
                  f"F1={best_f1:.2f}% (Epoch {best_epoch})")
        else:
            patience_count += 1
            print(f"  ⏳ No improvement. "
                  f"Patience: {patience_count}/{CONFIG['patience']}")

        # ── Log this epoch ────────────────────────────────────
        epoch_time = time.time() - epoch_start
        log_rows.append({
            "epoch"          : epoch,
            "train_loss"     : round(avg_train_loss, 4),
            "train_accuracy" : round(train_accuracy, 2),
            "val_loss"       : val_metrics["loss"],
            "val_accuracy"   : val_metrics["accuracy"],
            "val_precision"  : val_metrics["precision"],
            "val_recall"     : val_metrics["recall"],
            "val_f1"         : val_metrics["f1"],
            "epoch_time_s"   : round(epoch_time, 1),
        })

        _save_log(log_rows)

        # ── Early stopping ────────────────────────────────────
        if patience_count >= CONFIG["patience"]:
            print(f"\n⚠️  Early stopping! "
                  f"No improvement for {CONFIG['patience']} epochs.")
            break

    # ============================================================
    # Training Complete
    # ============================================================
    print("\n" + "="*60)
    print("  ✅ Training Complete!")
    print(f"  Best F1    : {best_f1:.2f}%")
    print(f"  Best Epoch : {best_epoch}")
    print(f"  Model saved: {best_model_path}")
    print("="*60)

    # ── Final test evaluation ─────────────────────────────────
    print("\n[TRAIN] Running final test evaluation...")
    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )
    test_metrics = evaluate_model(
        model, loaders["test"], criterion, device
    )
    print_metrics(test_metrics, phase="Final Test")

    return best_model_path


# ============================================================
# Log Saver
# ============================================================
def _save_log(rows: list):
    """Saves training log to CSV file."""
    log_path = os.path.join(CONFIG["log_dir"], "training_log.csv")

    with open(log_path, "w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


# ============================================================
# Entry Point
# ============================================================
if __name__ == "__main__":
    train()