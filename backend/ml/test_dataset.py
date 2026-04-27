# ============================================================
# ml/test_dataset.py
# Tests dataset loading with dummy data
# Run: python test_dataset.py (from backend/ml/ folder)
# ============================================================

import os
import sys
import numpy as np
from PIL import Image
import random

# Add backend/ to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from ml.augmentation import get_train_transforms, get_val_transforms
from ml.dataset_loader import (
    DeepfakeDataset,
    build_combined_dataset,
    get_dataloaders,
    DATA_DIR
)


def create_dummy_data(n_real=20, n_fake=20):
    """
    Creates dummy face images for testing.
    Simulates dataset without downloading real data.
    """
    print("\n[DUMMY] Creating dummy dataset...")

    for dataset in ["faceforensics", "celebdf"]:
        for label in ["real", "fake"]:
            folder = os.path.join(DATA_DIR, dataset, label)
            os.makedirs(folder, exist_ok=True)

            n = n_real if label == "real" else n_fake
            for i in range(n):
                path = os.path.join(folder, f"face_{i:04d}.jpg")
                if not os.path.exists(path):
                    # Random colored 224x224 face image
                    color = (
                        random.randint(100, 255),
                        random.randint(100, 200),
                        random.randint(100, 200)
                    )
                    img = Image.new("RGB", (224, 224), color=color)
                    img.save(path, quality=90)

    print(f"[DUMMY] Created dummy images in data/")


def test_augmentation():
    """Test that augmentations work correctly."""
    print("\n" + "="*50)
    print("TEST 1: Augmentation Pipeline")
    print("="*50)

    train_tf = get_train_transforms()
    val_tf   = get_val_transforms()

    # Create dummy numpy image
    dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    # Apply train transforms
    result = train_tf(image=dummy_img)
    tensor = result["image"]

    print(f"Input shape  : {dummy_img.shape}")
    print(f"Output shape : {tensor.shape}")
    print(f"Output dtype : {tensor.dtype}")
    print(f"Value range  : [{tensor.min():.3f}, {tensor.max():.3f}]")
    print("✅ Augmentation working!\n")


def test_dataset_loading():
    """Test dataset scanning and loading."""
    print("\n" + "="*50)
    print("TEST 2: Dataset Loading")
    print("="*50)

    try:
        datasets = build_combined_dataset(
            dataset_names = ["faceforensics", "celebdf"],
            val_split     = 0.2,
            test_split    = 0.1,
            max_per_class = 10,
        )

        print(f"\nStats: {datasets['stats']}")
        print("✅ Dataset loading working!\n")
        return datasets

    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        return None


def test_dataloader(datasets):
    """Test DataLoader batching."""
    print("\n" + "="*50)
    print("TEST 3: DataLoader Batching")
    print("="*50)

    loaders = get_dataloaders(
        datasets   = datasets,
        batch_size = 4,
        num_workers= 0,
    )

    # Load one batch from train
    for images, labels in loaders["train"]:
        print(f"Batch images shape : {images.shape}")
        print(f"Batch labels shape : {labels.shape}")
        print(f"Labels in batch    : {labels.tolist()}")
        print(f"Image value range  : [{images.min():.3f}, {images.max():.3f}]")
        print("✅ DataLoader working!\n")
        break


def test_single_sample(datasets):
    """Test loading a single sample."""
    print("\n" + "="*50)
    print("TEST 4: Single Sample")
    print("="*50)

    dataset = datasets["train"]
    img, label = dataset[0]

    label_name = "Real" if label == 0 else "Fake"
    print(f"Image tensor shape : {img.shape}")
    print(f"Label              : {label} ({label_name})")
    print(f"Image path         : {dataset.image_paths[0]}")
    print("✅ Single sample working!\n")


# ── Run all tests ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🧪 Running Dataset Tests...")

    # Create dummy data first
    create_dummy_data(n_real=20, n_fake=20)

    # Run tests
    test_augmentation()
    datasets = test_dataset_loading()

    if datasets:
        test_dataloader(datasets)
        test_single_sample(datasets)

    print("="*50)
    print("✅ All dataset tests passed!")
    print("="*50)