# ============================================================
# ml/dataset_loader.py
# PyTorch Dataset for FaceForensics++ and Celeb-DF
# Supports balanced sampling + augmentation
# ============================================================

import os
import random
import numpy as np
from PIL import Image
from pathlib import Path
from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from ml.augmentation import get_train_transforms, get_val_transforms

# ── Labels ──────────────────────────────────────────────────
LABEL_REAL = 0
LABEL_FAKE = 1

# ── Supported image formats ──────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ── Dataset root ─────────────────────────────────────────────
DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data"
)


# ============================================================
# DeepfakeDataset Class
# ============================================================
class DeepfakeDataset(Dataset):
    """
    Unified dataset for FaceForensics++ and Celeb-DF.

    Folder structure expected:
        data/
        ├── faceforensics/
        │   ├── real/   ← real face images
        │   └── fake/   ← fake face images
        └── celebdf/
            ├── real/
            └── fake/

    Args:
        image_paths : list of image file paths
        labels      : list of labels (0=Real, 1=Fake)
        transform   : albumentations transform pipeline
        dataset_name: name for logging
    """

    def __init__(
        self,
        image_paths : List[str],
        labels      : List[int],
        transform   = None,
        dataset_name: str = "deepfake"
    ):
        self.image_paths  = image_paths
        self.labels       = labels
        self.transform    = transform
        self.dataset_name = dataset_name

        assert len(image_paths) == len(labels), \
            "image_paths and labels must have same length"

        print(f"[DATASET] {dataset_name} loaded:")
        print(f"  Total samples : {len(self.image_paths)}")
        print(f"  Real images   : {labels.count(LABEL_REAL)}")
        print(f"  Fake images   : {labels.count(LABEL_FAKE)}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Returns (image_tensor, label) for given index.
        Handles corrupt images gracefully.
        """
        img_path = self.image_paths[idx]
        label    = self.labels[idx]

        try:
            # Load image as numpy array (albumentations needs numpy)
            img = Image.open(img_path).convert("RGB")
            img_np = np.array(img)

            # Apply augmentation
            if self.transform:
                augmented = self.transform(image=img_np)
                img_tensor = augmented["image"]
            else:
                img_tensor = torch.from_numpy(
                    img_np.transpose(2, 0, 1)
                ).float() / 255.0

            return img_tensor, label

        except Exception as e:
            print(f"[DATASET] Error loading {img_path}: {e}")
            # Return blank image on error
            return torch.zeros(3, 224, 224), label


# ============================================================
# Dataset Builder Functions
# ============================================================
def scan_dataset_folder(folder_path: str) -> Tuple[List, List]:
    """
    Scans a dataset folder for real/ and fake/ subfolders.
    Returns (image_paths, labels).

    Args:
        folder_path: path to dataset (e.g. data/faceforensics/)
    """
    image_paths = []
    labels      = []

    real_dir = os.path.join(folder_path, "real")
    fake_dir = os.path.join(folder_path, "fake")

    # ── Scan real images ─────────────────────────────────────
    if os.path.exists(real_dir):
        real_images = _get_image_files(real_dir)
        image_paths.extend(real_images)
        labels.extend([LABEL_REAL] * len(real_images))
        print(f"[SCAN] Real images found: {len(real_images)}")
    else:
        print(f"[SCAN] Warning: real/ folder not found at {real_dir}")

    # ── Scan fake images ─────────────────────────────────────
    if os.path.exists(fake_dir):
        fake_images = _get_image_files(fake_dir)
        image_paths.extend(fake_images)
        labels.extend([LABEL_FAKE] * len(fake_images))
        print(f"[SCAN] Fake images found: {len(fake_images)}")
    else:
        print(f"[SCAN] Warning: fake/ folder not found at {fake_dir}")

    return image_paths, labels


def build_combined_dataset(
    dataset_names : List[str] = ["faceforensics", "celebdf"],
    val_split     : float = 0.2,
    test_split    : float = 0.1,
    max_per_class : Optional[int] = None,
    random_seed   : int = 42
) -> dict:
    """
    Builds train/val/test splits from multiple datasets.

    Args:
        dataset_names : list of dataset folder names in data/
        val_split     : fraction for validation (default 20%)
        test_split    : fraction for test (default 10%)
        max_per_class : limit images per class (None = use all)
        random_seed   : for reproducibility

    Returns:
        {
          "train": DeepfakeDataset,
          "val"  : DeepfakeDataset,
          "test" : DeepfakeDataset,
          "stats": dict
        }
    """
    all_paths  = []
    all_labels = []

    # ── Collect from all datasets ─────────────────────────────
    for name in dataset_names:
        folder = os.path.join(DATA_DIR, name)
        if not os.path.exists(folder):
            print(f"[BUILD] Skipping '{name}' — folder not found")
            continue

        print(f"\n[BUILD] Scanning dataset: {name}")
        paths, labels = scan_dataset_folder(folder)
        all_paths.extend(paths)
        all_labels.extend(labels)

    if not all_paths:
        raise ValueError(
            f"No images found! Check data/ folder structure.\n"
            f"Expected: data/faceforensics/real/ and data/faceforensics/fake/"
        )

    # ── Balance dataset ───────────────────────────────────────
    all_paths, all_labels = _balance_dataset(
        all_paths, all_labels, max_per_class, random_seed
    )

    # ── Train / Val / Test split ──────────────────────────────
    # First split off test set
    train_val_paths, test_paths, train_val_labels, test_labels = \
        train_test_split(
            all_paths, all_labels,
            test_size   = test_split,
            stratify    = all_labels,
            random_state= random_seed
        )

    # Then split train into train + val
    train_paths, val_paths, train_labels, val_labels = \
        train_test_split(
            train_val_paths, train_val_labels,
            test_size   = val_split / (1 - test_split),
            stratify    = train_val_labels,
            random_state= random_seed
        )

    # ── Build dataset objects ─────────────────────────────────
    train_dataset = DeepfakeDataset(
        train_paths, train_labels,
        transform    = get_train_transforms(),
        dataset_name = "Train"
    )
    val_dataset = DeepfakeDataset(
        val_paths, val_labels,
        transform    = get_val_transforms(),
        dataset_name = "Validation"
    )
    test_dataset = DeepfakeDataset(
        test_paths, test_labels,
        transform    = get_val_transforms(),
        dataset_name = "Test"
    )

    stats = {
        "total"      : len(all_paths),
        "train"      : len(train_paths),
        "val"        : len(val_paths),
        "test"       : len(test_paths),
        "real_count" : all_labels.count(LABEL_REAL),
        "fake_count" : all_labels.count(LABEL_FAKE),
    }

    print(f"\n[BUILD] Dataset splits:")
    print(f"  Train : {stats['train']} images")
    print(f"  Val   : {stats['val']} images")
    print(f"  Test  : {stats['test']} images")

    return {
        "train": train_dataset,
        "val"  : val_dataset,
        "test" : test_dataset,
        "stats": stats,
    }


# ============================================================
# DataLoader Builder
# ============================================================
def get_dataloaders(
    datasets   : dict,
    batch_size : int = 32,
    num_workers: int = 0,        # 0 = main process (safe on Windows)
    balanced   : bool = True     # use weighted sampler for balance
) -> dict:
    """
    Wraps datasets in PyTorch DataLoaders.

    Args:
        datasets   : output of build_combined_dataset()
        batch_size : images per batch
        num_workers: parallel workers (0 = safe on Windows)
        balanced   : use WeightedRandomSampler for class balance

    Returns:
        {"train": DataLoader, "val": DataLoader, "test": DataLoader}
    """

    # ── Weighted sampler for balanced training ────────────────
    train_sampler = None
    shuffle_train = True

    if balanced:
        train_sampler = _get_weighted_sampler(
            datasets["train"].labels
        )
        shuffle_train = False   # sampler handles shuffling

    train_loader = DataLoader(
        datasets["train"],
        batch_size  = batch_size,
        sampler     = train_sampler,
        shuffle     = shuffle_train,
        num_workers = num_workers,
        pin_memory  = False,
    )

    val_loader = DataLoader(
        datasets["val"],
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = False,
    )

    test_loader = DataLoader(
        datasets["test"],
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = False,
    )

    print(f"\n[LOADER] DataLoaders ready:")
    print(f"  Batch size    : {batch_size}")
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val batches   : {len(val_loader)}")
    print(f"  Test batches  : {len(test_loader)}")

    return {
        "train": train_loader,
        "val"  : val_loader,
        "test" : test_loader,
    }


# ============================================================
# Private Helper Functions
# ============================================================
def _get_image_files(folder: str) -> List[str]:
    """Returns all image file paths in a folder."""
    files = []
    for f in sorted(os.listdir(folder)):
        if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
            files.append(os.path.join(folder, f))
    return files


def _balance_dataset(
    paths  : List[str],
    labels : List[int],
    max_per_class: Optional[int],
    seed   : int
) -> Tuple[List, List]:
    """
    Balances real vs fake by:
    1. Limiting to max_per_class if set
    2. Downsampling majority class
    """
    random.seed(seed)

    real_idx = [i for i, l in enumerate(labels) if l == LABEL_REAL]
    fake_idx = [i for i, l in enumerate(labels) if l == LABEL_FAKE]

    # Apply max_per_class limit
    if max_per_class:
        real_idx = real_idx[:max_per_class]
        fake_idx = fake_idx[:max_per_class]

    # Downsample majority class
    min_count = min(len(real_idx), len(fake_idx))
    real_idx  = random.sample(real_idx, min_count)
    fake_idx  = random.sample(fake_idx, min_count)

    # Combine and shuffle
    all_idx = real_idx + fake_idx
    random.shuffle(all_idx)

    balanced_paths  = [paths[i]  for i in all_idx]
    balanced_labels = [labels[i] for i in all_idx]

    print(f"\n[BALANCE] After balancing:")
    print(f"  Real: {min_count}  Fake: {min_count}  Total: {len(balanced_paths)}")

    return balanced_paths, balanced_labels


def _get_weighted_sampler(labels: List[int]) -> WeightedRandomSampler:
    """
    Creates a WeightedRandomSampler so each batch has
    equal real and fake samples regardless of dataset imbalance.
    """
    class_counts  = [labels.count(0), labels.count(1)]
    class_weights = [1.0 / c if c > 0 else 0 for c in class_counts]
    sample_weights = [class_weights[l] for l in labels]

    return WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True
    )