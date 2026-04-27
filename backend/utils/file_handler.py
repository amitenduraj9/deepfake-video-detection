# ============================================================
# utils/file_handler.py — File saving utility
# ============================================================

import os
import uuid
import aiofiles
from datetime import datetime

# ✅ Uploads folder is at the project root level
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "uploads")

async def save_upload_file(original_filename: str, contents: bytes) -> str:
    """
    Saves uploaded video file with a unique name to avoid conflicts.
    Returns the saved file path.
    """

    # Create uploads/ folder if it doesn't exist
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    # Generate unique filename: timestamp + uuid + original name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(original_filename)[1].lower()
    unique_filename = f"{timestamp}_{unique_id}{ext}"

    # Full path to save
    save_path = os.path.join(UPLOAD_DIR, unique_filename)

    # Write file asynchronously
    async with aiofiles.open(save_path, "wb") as f:
        await f.write(contents)

    print(f"[FILE SAVED] → {save_path}")
    return save_path