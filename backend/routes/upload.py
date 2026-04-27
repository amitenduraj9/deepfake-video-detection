# ============================================================
# routes/upload.py — Upload + Preprocessing + Face Detection
# ============================================================

from fastapi import APIRouter, UploadFile, File, HTTPException
from utils.file_handler import save_upload_file
from services.preprocessing import extract_frames
from services.face_detection import detect_faces
import os
from utils.preprocess import extract_frames
from utils.face_detect import detect_faces


router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@router.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    """
    Full pipeline:
    1. Validate + save video
    2. Extract frames
    3. Detect + crop faces
    4. Return full summary
    """

    # ── Step 1: Validate ─────────────────────────────────────
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{ext}'. "
                   f"Allowed: {ALLOWED_EXTENSIONS}"
        )

    contents = await file.read()
    if len(contents) > 500 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File too large. Maximum size is 500 MB."
        )

    # ── Step 2: Save video ───────────────────────────────────
    saved_path = await save_upload_file(filename, contents)
    print(f"\n{'='*50}")
    print(f"[PIPELINE] Starting for: {filename}")
    print(f"{'='*50}")

    # ── Step 3: Extract frames ───────────────────────────────
    frame_info = None
    face_info  = None

    try:
        frame_info = extract_frames(saved_path)
        print(f"[PIPELINE] Frames extracted: "
              f"{frame_info['frame_count']}")
    except Exception as e:
        print(f"[PIPELINE ERROR] Frame extraction: {e}")

    # ── Step 4: Detect faces ─────────────────────────────────
    if frame_info:
        try:
            face_info = detect_faces(
                frames_dir = frame_info["output_dir"],
                video_id   = frame_info["video_id"]
            )
            print(f"[PIPELINE] Faces found: "
                  f"{face_info['faces_found']}")
        except Exception as e:
            print(f"[PIPELINE ERROR] Face detection: {e}")

    print(f"[PIPELINE] Complete ✅")
    print(f"{'='*50}\n")

    # ── Step 5: Build response ───────────────────────────────
    response = {
        "success"   : True,
        "message"   : "Video processed successfully ✅",
        "filename"  : filename,
        "saved_path": saved_path,
        "size_mb"   : round(len(contents) / (1024 * 1024), 2),
    }

    if frame_info:
        response["preprocessing"] = {
            "video_id"   : frame_info["video_id"],
            "frame_count": frame_info["frame_count"],
            "fps"        : frame_info["fps"],
            "duration_s" : frame_info["duration_s"],
            "output_dir" : frame_info["output_dir"],
        }

    if face_info:
        response["face_detection"] = {
            "faces_found"      : face_info["faces_found"],
            "frames_processed" : face_info["frames_processed"],
            "frames_with_faces": face_info["frames_with_faces"],
            "output_dir"       : face_info["output_dir"],
        }
    elif frame_info:
        response["face_detection"] = {
            "error": "Face detection failed — check server logs"
        }

    return response