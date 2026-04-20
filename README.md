# 🎙️ Voice-to-Text Module

A standalone voice transcription module extracted from the original project.
Powered by **faster-whisper** (Whisper running on CPU — no GPU needed).

---

## 📁 Project Structure

```
voice_to_text/
├── voice.py          ← Core transcription module (use this anywhere)
├── server.py         ← FastAPI server with /transcribe endpoint
├── frontend/
│   └── index.html    ← Browser UI to record or upload audio
└── requirements.txt
```

---

## ⚙️ Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the server
uvicorn server:app --reload --port 8000

# 3. Open the browser UI
# Navigate to: http://localhost:8000
```

---

## 🔌 API

### `POST /transcribe`

Upload an audio file and receive the transcription.

**Request:** `multipart/form-data` with a field named `file`

**Accepted formats:** `wav`, `mp3`, `m4a`, `ogg`, `webm`

**Response:**
```json
{
  "text": "Hello, this is a test.",
  "language": "en",
  "confidence": 0.9987,
  "segments": [
    { "start": 0.0, "end": 2.3, "text": "Hello, this is a test." }
  ]
}
```

---

## 🐍 Using `voice.py` Directly

```python
from voice import transcribe_audio

result = transcribe_audio("path/to/audio.wav")

print(result["text"])        # Full transcript
print(result["language"])    # e.g. "en"
print(result["confidence"])  # e.g. 0.9987
print(result["segments"])    # List of {start, end, text}
```

---

## 🧠 Model Sizes

Change `MODEL_SIZE` in `voice.py` to trade speed vs. accuracy:

| Size   | Disk    | Speed  | Accuracy |
|--------|---------|--------|----------|
| tiny   | ~75 MB  | Fast   | Basic    |
| base   | ~145 MB | Good   | Good ✅  |
| small  | ~465 MB | Slower | Better   |
