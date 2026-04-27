# ============================================================
# ml/augmentation.py
# Data augmentation pipeline for deepfake detection training
# Simulates real-world video compression artifacts
# ============================================================

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

# ── Image size ───────────────────────────────────────────────
IMG_SIZE = 224

# ============================================================
# Training Augmentations
# Heavy augmentation to prevent overfitting
# ============================================================
def get_train_transforms() -> A.Compose:
    """
    Returns augmentation pipeline for training.
    Simulates:
      - JPEG compression artifacts (common in deepfakes)
      - Gaussian blur (face smoothing artifacts)
      - Gaussian noise (encoding noise)
      - Brightness/contrast variation
      - Horizontal flip (mirror faces)
    """
    return A.Compose([

        # ── Resize to model input size ────────────────────
        A.Resize(IMG_SIZE, IMG_SIZE),

        # ── Horizontal flip (50% chance) ─────────────────
        A.HorizontalFlip(p=0.5),

        # ── Brightness + Contrast variation ──────────────
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),

        # ── Gaussian Blur (face smoothing artifact) ───────
        A.GaussianBlur(
            blur_limit=(3, 7),
            p=0.3
        ),

        # ── Gaussian Noise (encoding noise) ──────────────
        A.GaussNoise(
            var_limit=(10.0, 50.0),
            p=0.3
        ),

        # ── JPEG Compression Artifacts ────────────────────
        # Deepfakes often have compression artifacts
        A.ImageCompression(
            quality_lower=60,
            quality_upper=100,
            p=0.5
        ),

        # ── Hue + Saturation shift ────────────────────────
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3
        ),

        # ── Random crop + resize ──────────────────────────
        A.RandomResizedCrop(
            height=IMG_SIZE,
            width=IMG_SIZE,
            scale=(0.85, 1.0),
            p=0.3
        ),

        # ── Normalize (ImageNet stats) ────────────────────
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),

        # ── Convert to PyTorch tensor ─────────────────────
        ToTensorV2(),
    ])


# ============================================================
# Validation Augmentations
# Minimal — only resize + normalize (no randomness)
# ============================================================
def get_val_transforms() -> A.Compose:
    """
    Returns transform pipeline for validation/testing.
    No random augmentation — just resize and normalize.
    """
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


# ============================================================
# Inference Transform (for API use)
# ============================================================
def get_inference_transform() -> A.Compose:
    """
    Returns transform for single image inference.
    Used when predicting on uploaded videos.
    """
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])