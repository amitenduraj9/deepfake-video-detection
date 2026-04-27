# ============================================================
# services/preprocessing.py
# Extracts frames from uploaded video using OpenCV
# ============================================================

import cv2
import os
import uuid
from datetime import datetime


# ── Config ──────────────────────────────────────────────────
MAX_FRAMES   = 30     # never extract more than this
FRAMES_PER_S = 1      # extract 1 frame per second of video
FRAME_DIR    = os.path.join(
    os.path.dirname(__file__), "..", "..", "frames"
)


def extract_frames(video_path: str) -> dict:
    """
    Opens a video file, extracts up to MAX_FRAMES frames
    at a rate of FRAMES_PER_S per second, saves them as
    JPEGs inside frames/<video_id>/, and returns a summary.

    Returns:
        {
          "video_id":    str,
          "output_dir":  str,
          "frame_count": int,
          "fps":         float,
          "duration_s":  float,
          "frames":      [str, ...]   # list of saved paths
        }
    """

    # 1. Validate the video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # 2. Open with OpenCV
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    # 3. Read video metadata
    fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0   # frames per second
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps                   # total seconds

    print(f"[PREPROCESS] FPS={fps:.1f}  "
          f"Total frames={total_frames}  "
          f"Duration={duration_s:.1f}s")

    # 4. Calculate which frame indices to extract
    #    e.g. for a 10s video at 30fps → extract frames 0, 30, 60 ... (1/sec)
    interval   = max(1, int(fps / FRAMES_PER_S))      # frames between extracts
    indices    = list(range(0, total_frames, interval))[:MAX_FRAMES]

    print(f"[PREPROCESS] Extracting {len(indices)} frames "
          f"(interval={interval}, max={MAX_FRAMES})")

    # 5. Create output directory: frames/<video_id>/
    video_id   = _make_video_id()
    output_dir = os.path.join(FRAME_DIR, video_id)
    os.makedirs(output_dir, exist_ok=True)

    # 6. Extract and save frames
    saved_paths = []
    for seq_num, frame_idx in enumerate(indices, start=1):

        # Seek to exact frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            print(f"[PREPROCESS] Warning: could not read frame {frame_idx}")
            continue

        # Build filename: frame_0001.jpg, frame_0002.jpg ...
        filename  = f"frame_{seq_num:04d}.jpg"
        save_path = os.path.join(output_dir, filename)

        # Save as JPEG (quality 90)
        cv2.imwrite(save_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved_paths.append(save_path)

    cap.release()

    print(f"[PREPROCESS] Done — {len(saved_paths)} frames saved to {output_dir}")

    return {
        "video_id":    video_id,
        "output_dir":  output_dir,
        "frame_count": len(saved_paths),
        "fps":         round(fps, 2),
        "duration_s":  round(duration_s, 2),
        "frames":      saved_paths,
    }


def _make_video_id() -> str:
    """Generates a unique video ID: 20240420_143022_a1b2c3d4"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id  = str(uuid.uuid4())[:8]
    return f"{timestamp}_{short_id}"