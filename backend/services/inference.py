# ============================================================
# services/inference.py
# Deepfake inference on extracted face images
# ============================================================

import os
import sys
import torch
import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ml.model import load_model

# ── Config ───────────────────────────────────────────────────
CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "checkpoints", "best_model.pth"
)
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
LABELS   = {0: "REAL", 1: "FAKE"}

# ── Load model once ───────────────────────────────────────────
print("[INFERENCE] Loading model...")
_model = load_model(
    checkpoint_path = CHECKPOINT_PATH
                      if os.path.exists(CHECKPOINT_PATH) else None,
    device          = DEVICE
)
_model.eval()
print(f"[INFERENCE] Model ready on {DEVICE} ✅")


def _preprocess(image_path: str) -> torch.Tensor:
    """Load and preprocess face image → tensor [1,3,224,224]"""
    img  = Image.open(image_path).convert("RGB")
    img  = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr  = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    arr  = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
    return tensor.unsqueeze(0)


def run_inference(face_paths: list) -> dict:
    """
    Run model on list of face images.
    Returns verdict, confidence, per-frame results.
    """
    if not face_paths:
        return {
            "verdict": "UNKNOWN",
            "confidence": 0.0,
            "real_probability": 0.0,
            "fake_probability": 0.0,
            "faces_analyzed": 0,
            "real_votes": 0,
            "fake_votes": 0,
            "frame_results": [],
            "method": "none"
        }

    real_probs = []
    fake_probs = []
    frame_results = []

    print(f"[INFERENCE] Analyzing {len(face_paths)} faces...")

    for i, path in enumerate(face_paths):
        try:
            tensor = _preprocess(path).to(DEVICE)

            with torch.no_grad():
                logits = _model(tensor)
                probs  = torch.softmax(logits, dim=1)[0]

            rp = probs[0].item()
            fp = probs[1].item()

            real_probs.append(rp)
            fake_probs.append(fp)

            pred = "FAKE" if fp > rp else "REAL"
            frame_results.append({
                "face"      : os.path.basename(path),
                "real_prob" : round(rp * 100, 2),
                "fake_prob" : round(fp * 100, 2),
                "prediction": pred
            })

            print(f"[INFERENCE] {i+1}/{len(face_paths)} "
                  f"Real={rp*100:.1f}% Fake={fp*100:.1f}%")

        except Exception as e:
            print(f"[INFERENCE] Error: {e}")
            continue

    if not real_probs:
        return {
            "verdict": "UNKNOWN",
            "confidence": 0.0,
            "real_probability": 0.0,
            "fake_probability": 0.0,
            "faces_analyzed": 0,
            "real_votes": 0,
            "fake_votes": 0,
            "frame_results": [],
            "method": "failed"
        }

    # ── Aggregate ─────────────────────────────────────────────
    avg_real = float(np.mean(real_probs))
    avg_fake = float(np.mean(fake_probs))
    verdict  = "FAKE" if avg_fake > avg_real else "REAL"
    conf     = max(avg_real, avg_fake) * 100

    real_votes = sum(1 for r in frame_results if r["prediction"] == "REAL")
    fake_votes = sum(1 for r in frame_results if r["prediction"] == "FAKE")

    print(f"[INFERENCE] Result → {verdict} ({conf:.1f}%)")

    return {
        "verdict"          : verdict,
        "confidence"       : round(conf, 2),
        "real_probability" : round(avg_real * 100, 2),
        "fake_probability" : round(avg_fake * 100, 2),
        "faces_analyzed"   : len(frame_results),
        "real_votes"       : real_votes,
        "fake_votes"       : fake_votes,
        "frame_results"    : frame_results,
        "method"           : "average_probability + majority_vote"
    }