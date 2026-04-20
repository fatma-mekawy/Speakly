"""
Voice-to-Text API Server
------------------------
A lightweight FastAPI application that exposes a single POST /transcribe endpoint.

Run:
    pip install fastapi uvicorn python-multipart faster-whisper
    uvicorn server:app --reload --port 8000

Then open:  http://localhost:8000
"""

import os
import shutil
import tempfile
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List

from voice import transcribe_audio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Voice-to-Text API",
    description="Transcribe audio files to text using faster-whisper (Whisper on CPU).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Response schema ────────────────────────────────────────────────────────────
class Segment(BaseModel):
    start: float
    end: float
    text: str

class TranscribeResponse(BaseModel):
    text: str
    language: str
    confidence: float
    segments: List[Segment]

# ── Allowed audio MIME types ───────────────────────────────────────────────────
ALLOWED_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",       # mp3
    "audio/mp4",        # m4a
    "audio/ogg",
    "audio/webm",       # browser MediaRecorder default
    "video/webm",       # some browsers tag audio/webm as video/webm
    "application/octet-stream",  # fallback when browser omits type
}

# ── Routes ─────────────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/", include_in_schema=False)
def root():
    return FileResponse("frontend/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "message": "Voice-to-Text API is running"}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(file: UploadFile = File(...)):
    """
    Upload an audio file and receive its transcription.

    Accepted formats: wav, mp3, m4a, ogg, webm
    """
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported audio type: '{file.content_type}'. "
                f"Accepted: wav, mp3, m4a, ogg, webm."
            ),
        )

    # Save to a temp file so faster-whisper can read it
    suffix = os.path.splitext(file.filename or "audio")[1] or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        result = transcribe_audio(tmp_path)

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return TranscribeResponse(**result)


# ── Global error handler ───────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_handler(request, exc):
    logger.error(f"Unhandled error: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
