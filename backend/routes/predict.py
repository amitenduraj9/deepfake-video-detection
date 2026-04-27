# ============================================================
# routes/predict.py
# /api/predict endpoint
# ============================================================

from fastapi import APIRouter, UploadFile, File, HTTPException
from utils.file_handler import save_upload_file
from services.preprocessing import extract_frames
from services.face_detection import detect_faces
from services.inference import run_inference
import os

router = APIRouter()

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@router.post("/predict")
async def predict_video(file: UploadFile = File(...)):
    """
    Full pipeline:
    1. Save video
    2. Extract frames
    3. Detect faces
    4. Run inference
    5. Return verdict
    """

    # Validate
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Invalid file type: {ext}")

    contents = await file.read()
    if len(contents) > 500 * 1024 * 1024:
        raise HTTPException(400, "File too large. Max 500MB.")

    print(f"\n{'='*50}")
    print(f"[PREDICT] {file.filename}")
    print(f"{'='*50}")

    # Save
    saved = await save_upload_file(file.filename, contents)
    size  = round(len(contents) / (1024*1024), 2)

    # Frames
    try:
        frames = extract_frames(saved)
    except Exception as e:
        raise HTTPException(500, f"Frame extraction failed: {e}")

    # Faces
    try:
        faces = detect_faces(
            frames_dir = frames["output_dir"],
            video_id   = frames["video_id"]
        )
    except Exception as e:
        raise HTTPException(500, f"Face detection failed: {e}")

    # No faces found
    if faces["faces_found"] == 0:
        return {
            "success" : False,
            "filename": file.filename,
            "verdict" : "UNKNOWN",
            "message" : "No faces detected in video"
        }

    # Inference
    result = run_inference(faces["face_paths"])

    print(f"[PREDICT] Done → {result['verdict']} ({result['confidence']}%)")
    print(f"{'='*50}\n")

    return {
        "success"          : True,
        "filename"         : file.filename,
        "size_mb"          : size,
        "verdict"          : result["verdict"],
        "confidence"       : result["confidence"],
        "real_probability" : result["real_probability"],
        "fake_probability" : result["fake_probability"],
        "pipeline": {
            "frames_extracted": frames["frame_count"],
            "faces_detected"  : faces["faces_found"],
            "faces_analyzed"  : result["faces_analyzed"],
            "duration_s"      : frames["duration_s"],
            "fps"             : frames["fps"],
        },
        "voting": {
            "real_votes": result["real_votes"],
            "fake_votes": result["fake_votes"],
            "method"    : result["method"],
        },
        "frame_results": result["frame_results"]
    }