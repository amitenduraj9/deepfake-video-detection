
import os
import cv2
import uuid
import numpy as np
from PIL import Image

# MTCNN from facenet-pytorch — no GPU needed
from facenet_pytorch import MTCNN

# ── Config ──────────────────────────────────────────────────
FACE_SIZE    = 224          # resize all faces to 224x224
MIN_FACE_PX  = 40           # ignore faces smaller than 40px
FACE_DIR     = os.path.join(
    os.path.dirname(__file__), "..", "..", "faces"
)

# ── Init MTCNN once (reused across calls) ───────────────────
# keep_all=True  → detect ALL faces per frame (not just largest)
# device='cpu'   → no GPU required
_mtcnn = MTCNN(
    keep_all       = True,
    device         = "cpu",
    min_face_size  = MIN_FACE_PX,
    thresholds     = [0.6, 0.7, 0.7],   # P/R/O net confidence
    post_process   = False,
)


def detect_faces(frames_dir: str, video_id: str) -> dict:
    """
    Reads every frame from frames_dir, detects faces,
    crops + resizes them to FACE_SIZE x FACE_SIZE, and
    saves them inside faces/<video_id>/.

    Args:
        frames_dir : path to the folder of extracted frames
        video_id   : same video_id used in preprocessing

    Returns:
        {
          "video_id"        : str,
          "output_dir"      : str,
          "frames_processed": int,
          "faces_found"     : int,
          "face_paths"      : [str, ...]
        }
    """

    # 1. Validate frames folder
    if not os.path.exists(frames_dir):
        raise FileNotFoundError(f"Frames folder not found: {frames_dir}")

    # 2. Collect all frame files (sorted)
    frame_files = sorted([
        f for f in os.listdir(frames_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if not frame_files:
        raise ValueError(f"No frames found in: {frames_dir}")

    print(f"[FACE DETECT] Processing {len(frame_files)} frames "
          f"from {frames_dir}")

    # 3. Create output folder: faces/<video_id>/
    output_dir = os.path.join(FACE_DIR, video_id)
    os.makedirs(output_dir, exist_ok=True)

    # 4. Process each frame
    face_paths        = []
    frames_processed  = 0
    frames_with_faces = 0

    for frame_file in frame_files:
        frame_path = os.path.join(frames_dir, frame_file)
        frame_stem = os.path.splitext(frame_file)[0]  # e.g. "frame_0001"

        try:
            # Load frame as PIL Image (MTCNN needs PIL RGB)
            pil_img = Image.open(frame_path).convert("RGB")

            # Detect faces — returns boxes, probs
            boxes, probs = _mtcnn.detect(pil_img)

            frames_processed += 1

            # No face found in this frame
            if boxes is None:
                print(f"[FACE DETECT] {frame_file} → no face found")
                continue

            frames_with_faces += 1
            print(f"[FACE DETECT] {frame_file} → "
                  f"{len(boxes)} face(s) detected")

            # 5. Crop each detected face
            img_np = np.array(pil_img)   # convert to numpy for OpenCV crop

            for face_idx, (box, prob) in enumerate(zip(boxes, probs), start=1):

                # Skip low confidence detections
                if prob is None or prob < 0.85:
                    continue

                # Get bounding box (x1,y1,x2,y2) — clamp to image bounds
                x1, y1, x2, y2 = _clamp_box(box, pil_img.width, pil_img.height)

                # Skip if box is too small
                if (x2 - x1) < MIN_FACE_PX or (y2 - y1) < MIN_FACE_PX:
                    continue

                # Crop face from numpy array
                face_crop = img_np[y1:y2, x1:x2]

                # Resize to 224x224
                face_resized = cv2.resize(
                    face_crop,
                    (FACE_SIZE, FACE_SIZE),
                    interpolation=cv2.INTER_LINEAR
                )

                # Convert RGB → BGR for cv2.imwrite
                face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)

                # Save: frame_0001_face_01.jpg
                filename  = f"{frame_stem}_face_{face_idx:02d}.jpg"
                save_path = os.path.join(output_dir, filename)
                cv2.imwrite(save_path, face_bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                face_paths.append(save_path)
                print(f"[FACE DETECT] Saved → {filename} "
                      f"(conf={prob:.2f})")

        except Exception as e:
            print(f"[FACE DETECT] Error on {frame_file}: {e}")
            continue

    print(f"[FACE DETECT] Done — "
          f"{len(face_paths)} faces saved to {output_dir}")

    return {
        "video_id"         : video_id,
        "output_dir"       : output_dir,
        "frames_processed" : frames_processed,
        "frames_with_faces": frames_with_faces,
        "faces_found"      : len(face_paths),
        "face_paths"       : face_paths,
    }


def _clamp_box(box, img_w: int, img_h: int):
    """
    Converts MTCNN float box [x1,y1,x2,y2] to
    integer pixel coords clamped within image bounds.
    """
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(img_w, int(box[2]))
    y2 = min(img_h, int(box[3]))
    return x1, y1, x2, y2