---
title: Class Quality Assessor
sdk: docker
app_port: 7860
---

# Class Quality Assessor

AI-powered assessment prototype for evaluating online 8x8 children's class recordings as **Poor**, **Average**, **Good**, or **Excellent**, with timestamped evidence and specific observations.

## Architecture

1. **Ingest & Validation (`classscore/ingest.py`)**: Accepts `.mp4`/`.mkv`/`.mov`/`.webm` uploads or direct HTTPS / Google Drive links (with SSRF and size-limit checks), plus optional `.vtt` transcripts.
2. **Privacy & Transcription (`classscore/transcript.py`)**: Pseudonymizes speaker labels (`TUTOR`, `S1`, `S2`, ...) and redacts speaker name parts inside cue text. Falls back to local `faster-whisper` (`small`, `int8`) when no `.vtt` is supplied.
3. **Deterministic Signal Extraction (`features_text.py`, `features_audio.py`, `features_video.py`)**:
   - **Text**: tutor talk share, student turns, name addressing, questions/10 min, opening greetings/intros, closing recap/homework/goodbye, praise, and technical complaints.
   - **Audio**: 16 kHz mono chunked loudness (dBFS), variation, silence ratio, long silences, and clipping.
   - **Video**: 20s-interval FFmpeg frame sampling, face detection, brightness, blur, black/frozen frame ratios, and optional Gaussian face blurring.
4. **AI Judge & Verification (`judge.py`, `scoring.py`)**: Runs a structured JSON rubric judge (`JUDGE_RUNS=3` in parallel, supporting **Google Gemini Free Tier** or **Anthropic Claude**, or a local rule-based fallback when `ALLOW_EXTERNAL_AI=false`). Python verifies every cited cue/frame ID against its own copy, computes the weighted score, and assigns confidence.

## Run Locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Run tests and linter:

```bash
ruff check .
pytest -q
```

## Free Hosting on Hugging Face Spaces (Docker)

1. Create a new Space at `https://huggingface.co/new-space` using the **Docker** SDK and **CPU basic (16 GB RAM, Free)** hardware.
2. Push this repository (without `data/`, `.env`, or any recordings).
3. In **Space Settings → Variables and secrets**, set:
   - `ALLOW_EXTERNAL_AI=true`
   - `JUDGE_PROVIDER=gemini` (or `anthropic`)
   - `GEMINI_API_KEY=<your_google_ai_studio_key>` (as a **Secret**)
   - `APP_USERNAME` and `APP_PASSWORD` (as **Secrets** to gate access)
   - `SEND_FRAMES=false` (set `true` only if sending face-blurred frames is permitted)
