# ============================================================
# ml/model.py
# Deepfake Detection Model using EfficientNet-B0 backbone
# Binary classifier: Real (0) vs Fake (1)
# ============================================================

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os


# ── Config ──────────────────────────────────────────────────
MODEL_INPUT_SIZE = 224        # EfficientNet expects 224x224
NUM_CLASSES      = 2          # Real=0, Fake=1
DROPOUT_RATE     = 0.4        # prevent overfitting
LABELS           = {0: "Real", 1: "Fake"}


# ── Image Preprocessing Transform ───────────────────────────
# Same normalization EfficientNet was pretrained with
preprocess_transform = transforms.Compose([
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # ImageNet mean
        std =[0.229, 0.224, 0.225]    # ImageNet std
    )
])


# ============================================================
# DeepfakeDetector Class
# ============================================================
class DeepfakeDetector(nn.Module):
    """
    EfficientNet-B0 pretrained backbone +
    custom classification head for deepfake detection.

    Architecture:
        EfficientNet-B0 (pretrained on ImageNet)
            ↓
        AdaptiveAvgPool2d (built into backbone)
            ↓
        Dropout(0.4)
            ↓
        Linear(1280 → 512)
            ↓
        ReLU + Dropout(0.3)
            ↓
        Linear(512 → 2)
            ↓
        Output: [Real_score, Fake_score]
    """

    def __init__(self, pretrained: bool = True):
        super(DeepfakeDetector, self).__init__()

        # ── Load EfficientNet-B0 backbone ────────────────────
        print("[MODEL] Loading EfficientNet-B0 backbone...")

        weights = (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained else None
        )
        efficientnet = models.efficientnet_b0(weights=weights)

        # ── Extract feature extractor (remove original head) ─
        # efficientnet.features = convolutional layers
        # efficientnet.avgpool  = global average pooling
        self.backbone = nn.Sequential(
            efficientnet.features,   # conv layers
            efficientnet.avgpool,    # global avg pool → [B, 1280, 1, 1]
        )

        # ── Flatten layer ────────────────────────────────────
        self.flatten = nn.Flatten()  # [B, 1280, 1, 1] → [B, 1280]

        # ── Custom classification head ───────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(1280, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, NUM_CLASSES)
            # No softmax here — CrossEntropyLoss handles it
        )

        print("[MODEL] DeepfakeDetector ready ✅")
        print(f"[MODEL] Input: {MODEL_INPUT_SIZE}x{MODEL_INPUT_SIZE} RGB")
        print(f"[MODEL] Output: {NUM_CLASSES} classes {list(LABELS.values())}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            x: image tensor [Batch, 3, 224, 224]

        Returns:
            logits tensor [Batch, 2]
            (raw scores — apply softmax for probabilities)
        """
        features = self.backbone(x)   # [B, 1280, 1, 1]
        flat      = self.flatten(features)  # [B, 1280]
        logits    = self.classifier(flat)   # [B, 2]
        return logits


# ============================================================
# Helper: Predict single image
# ============================================================
def predict_image(
    model     : DeepfakeDetector,
    image_path: str,
    device    : str = "cpu"
) -> dict:
    """
    Runs inference on a single face image.

    Args:
        model      : loaded DeepfakeDetector instance
        image_path : path to 224x224 face jpg
        device     : 'cpu' or 'cuda'

    Returns:
        {
          "label"      : "Real" or "Fake",
          "confidence" : float (0.0 - 1.0),
          "real_prob"  : float,
          "fake_prob"  : float,
          "image_path" : str
        }
    """
    model.eval()  # set to evaluation mode

    # Load + preprocess image
    img = Image.open(image_path).convert("RGB")
    tensor = preprocess_transform(img).unsqueeze(0)  # add batch dim
    tensor = tensor.to(device)

    # Run forward pass
    with torch.no_grad():
        logits = model(tensor)               # [1, 2]
        probs  = torch.softmax(logits, dim=1) # convert to probabilities
        pred   = torch.argmax(probs, dim=1).item()  # 0=Real, 1=Fake
        confidence = probs[0][pred].item()

    return {
        "label"      : LABELS[pred],
        "confidence" : round(confidence * 100, 2),
        "real_prob"  : round(probs[0][0].item() * 100, 2),
        "fake_prob"  : round(probs[0][1].item() * 100, 2),
        "image_path" : image_path,
    }


# ============================================================
# Helper: Load model from checkpoint
# ============================================================
def load_model(
    checkpoint_path: str = None,
    device         : str = "cpu"
) -> DeepfakeDetector:
    """
    Creates and returns a DeepfakeDetector model.
    Loads weights from checkpoint if provided.

    Args:
        checkpoint_path : path to .pth file (optional)
        device          : 'cpu' or 'cuda'

    Returns:
        DeepfakeDetector instance
    """
    model = DeepfakeDetector(pretrained=True)
    model = model.to(device)

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[MODEL] Loading weights from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print("[MODEL] Weights loaded successfully ✅")
    else:
        print("[MODEL] Using pretrained ImageNet weights (not fine-tuned yet)")

    model.eval()
    return model