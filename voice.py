"""
Voice-to-Text Transcription Module
------------------------------------
Uses faster-whisper (CTranslate2-based Whisper) to transcribe audio files.

- Runs entirely on CPU (no GPU required)
- Lazy-loads the model on first use to avoid blocking startup
- Supports: wav, mp3, m4a, ogg

Model sizes (trade-off between speed and accuracy):
    tiny  ~75 MB   — fastest, good for simple speech
    base  ~145 MB  — recommended balance
    small ~465 MB  — more accurate, slower

Install dependency:
    pip install faster-whisper
"""

import logging

logger = logging.getLogger(__name__)

# ── Model configuration ────────────────────────────────────────────────────────
MODEL_SIZE = "base"   # Change to "tiny" for lower RAM, "small" for better accuracy
_model = None         # Lazy singleton


def _get_model():
    """Load and cache the Whisper model (loaded once on first call)."""
    global _model
    if _model is None:
        try:
            from faster_whisper import WhisperModel
            logger.info(f"Loading faster-whisper model: '{MODEL_SIZE}' ...")
            _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
            logger.info("Whisper model ready.")
        except ImportError:
            raise RuntimeError(
                "faster-whisper is not installed.\n"
                "Run:  pip install faster-whisper"
            )
    return _model


def transcribe_audio(audio_path: str) -> dict:
    """
    Transcribe an audio file to text.

    Args:
        audio_path (str): Absolute or relative path to the audio file.

    Returns:
        dict with keys:
            - text       (str)   : Full transcribed text
            - language   (str)   : Detected language code (e.g. "en")
            - confidence (float) : Language detection probability (0–1)
            - segments   (list)  : List of {start, end, text} dicts per segment

    Raises:
        FileNotFoundError : if the audio file does not exist
        ValueError        : if no speech is detected
        RuntimeError      : if faster-whisper is not installed
    """
    import os
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_model()
    raw_segments, info = model.transcribe(audio_path, beam_size=5)

    logger.info(
        f"Detected language: {info.language} "
        f"(confidence={info.language_probability:.2f})"
    )

    segments = []
    for seg in raw_segments:
        segments.append({
            "start": round(seg.start, 2),
            "end":   round(seg.end,   2),
            "text":  seg.text.strip(),
        })

    full_text = " ".join(s["text"] for s in segments).strip()

    if not full_text:
        raise ValueError("No speech detected in the audio file.")

    return {
        "text":       full_text,
        "language":   info.language,
        "confidence": round(info.language_probability, 4),
        "segments":   segments,
    }
