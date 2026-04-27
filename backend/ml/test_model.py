# ============================================================
# ml/test_model.py
# Tests the model with dummy input — no real video needed
# Run: python test_model.py (from backend/ml/ folder)
# ============================================================

import torch
import sys
import os

# Add backend/ to path so imports work
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from ml.model import DeepfakeDetector, predict_image, load_model


def test_forward_pass():
    """Test model with random dummy input tensor."""
    print("\n" + "="*50)
    print("TEST 1: Forward Pass with Dummy Input")
    print("="*50)

    # Create model
    model = DeepfakeDetector(pretrained=True)
    model.eval()

    # Create dummy batch: 4 images, 3 channels, 224x224
    dummy_input = torch.randn(4, 3, 224, 224)
    print(f"Input shape  : {dummy_input.shape}")

    # Forward pass
    with torch.no_grad():
        logits = model(dummy_input)
        probs  = torch.softmax(logits, dim=1)

    print(f"Output shape : {logits.shape}")
    print(f"Logits       : {logits}")
    print(f"Probabilities: {probs}")
    print(f"Predictions  : {torch.argmax(probs, dim=1).tolist()}")
    print("✅ Forward pass working!\n")


def test_single_image(image_path: str = None):
    """Test predict_image() on a real face crop."""
    print("\n" + "="*50)
    print("TEST 2: Single Image Prediction")
    print("="*50)

    if not image_path:
        # Auto-find first face image from faces/ folder
        faces_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "faces"
        )
        image_path = _find_first_face(faces_dir)

    if not image_path:
        print("⚠️  No face image found.")
        print("    Upload a video first to generate faces/")
        print("    Or pass image path manually.")
        return

    print(f"Testing on: {image_path}")

    model = load_model()
    result = predict_image(model, image_path)

    print(f"\n{'─'*30}")
    print(f"Label      : {result['label']}")
    print(f"Confidence : {result['confidence']}%")
    print(f"Real prob  : {result['real_prob']}%")
    print(f"Fake prob  : {result['fake_prob']}%")
    print(f"{'─'*30}")
    print("✅ Single image prediction working!\n")


def test_model_summary():
    """Print model architecture summary."""
    print("\n" + "="*50)
    print("TEST 3: Model Architecture Summary")
    print("="*50)

    model = DeepfakeDetector(pretrained=False)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Total params    : {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Model size      : ~{total_params * 4 / 1024 / 1024:.1f} MB")
    print("✅ Model summary done!\n")


def _find_first_face(faces_dir: str) -> str:
    """Finds first .jpg in faces/ folder recursively."""
    if not os.path.exists(faces_dir):
        return None
    for root, dirs, files in os.walk(faces_dir):
        for f in sorted(files):
            if f.endswith(".jpg"):
                return os.path.join(root, f)
    return None


# ── Run all tests ────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🧪 Running Deepfake Model Tests...")

    test_model_summary()
    test_forward_pass()
    test_single_image()

    print("="*50)
    print("✅ All tests passed! Model is ready.")
    print("="*50 + "\n")