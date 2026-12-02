"""End-to-end assessment pipeline with caching, parallel signal extraction, and temp cleanup."""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from classscore import PIPELINE_VERSION
from classscore.cache import DiskCache, make_cache_key
from classscore.config import Settings, load_rubric
from classscore.features_audio import extract_audio_signals
from classscore.features_text import extract_text_signals
from classscore.features_video import SelectedFrame, extract_video_signals, prepare_redacted_frames
from classscore.ingest import download_video_from_url, sha256_file, validate_video_path, validate_vtt_path
from classscore.judge import run_judge
from classscore.media import extract_audio_wav, extract_sampled_frames, probe_media
from classscore.report import to_json_dict
from classscore.scoring import AssessmentResult, verify_and_score
from classscore.transcript import (
    TranscriptResult,
    format_transcript_for_judge,
    parse_vtt_file,
    pseudonymize_transcript,
    transcribe_audio_fallback,
)

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, str], None]


def assess_recording(
    video_path: Path | str | None = None,
    video_url: str | None = None,
    vtt_path: Path | str | None = None,
    settings: Settings | None = None,
    use_cache: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run the full class quality assessment pipeline and return a JSON-serializable report dict."""
    t0 = time.perf_counter()
    cfg = settings or Settings.from_env()
    rubric = load_rubric(cfg.rubric_path)
    cache = DiskCache(cfg.cache_dir, ttl_days=cfg.cache_ttl_days)

    def _progress(frac: float, msg: str) -> None:
        if progress_cb:
            progress_cb(frac, msg)

    with tempfile.TemporaryDirectory(prefix="classscore_") as tmp_str:
        tmp_dir = Path(tmp_str)
        _progress(0.05, "Validating inputs...")

        if video_path:
            v_path = validate_video_path(video_path, max_upload_mb=cfg.max_upload_mb)
        elif video_url and video_url.strip():
            _progress(0.08, "Downloading recording from link...")
            v_path = download_video_from_url(video_url, tmp_dir / "download", max_upload_mb=cfg.max_upload_mb)
        else:
            raise ValueError("Please provide a video file or a recording link.")

        t_path = validate_vtt_path(vtt_path)

        video_hash = sha256_file(v_path)
        vtt_hash = sha256_file(t_path) if t_path else "none"
        cache_key = make_cache_key(
            {
                "pipeline_version": PIPELINE_VERSION,
                "video_sha256": video_hash,
                "vtt_sha256": vtt_hash,
                "rubric": rubric,
                "allow_external_ai": cfg.allow_external_ai,
                "send_frames": cfg.send_frames,
                "judge_provider": cfg.judge_provider,
                "judge_model": cfg.gemini_model if cfg.judge_provider == "gemini" else cfg.judge_model,
                "judge_runs": cfg.judge_runs,
                "whisper_model": cfg.whisper_model,
            }
        )

        if use_cache:
            cached = cache.get(cache_key)
            if cached is not None:
                logger.info("Cache hit for key %s", cache_key[:12])
                cached["from_cache"] = True
                _progress(1.0, "Loaded cached assessment.")
                return cached

        _progress(0.15, "Probing media streams...")
        media_info = probe_media(v_path)
        if not media_info.has_video and not media_info.has_audio:
            raise ValueError("Unreadable media file: neither video nor audio stream found.")

        stage_warnings: list[str] = []
        audio_wav = tmp_dir / "audio.wav"
        audio_ok = False
        if media_info.has_audio:
            _progress(0.25, "Extracting audio...")
            try:
                extract_audio_wav(v_path, audio_wav)
                audio_ok = True
            except Exception as exc:
                logger.warning("Audio extraction failed: %s", type(exc).__name__)
                stage_warnings.append("Audio extraction failed; audio signals unavailable.")
        else:
            stage_warnings.append("No audio stream detected in recording.")

        _progress(0.38, "Preparing transcript...")
        if t_path is not None:
            raw_transcript = parse_vtt_file(t_path)
            transcript = pseudonymize_transcript(raw_transcript)
        elif audio_ok:
            _progress(0.42, "Transcribing audio with Whisper...")
            try:
                transcript = transcribe_audio_fallback(audio_wav, model_size=cfg.whisper_model)
            except Exception as exc:
                logger.warning("Whisper transcription failed: %s", type(exc).__name__)
                stage_warnings.append("Local transcription failed; transcript unavailable.")
                transcript = TranscriptResult(cues=[], has_speaker_labels=False, source="none")
        else:
            transcript = TranscriptResult(cues=[], has_speaker_labels=False, source="none")

        _progress(0.55, "Extracting transcript, audio, and video signals...")
        sampled_frames: list[tuple[float, Path]] = []
        video_signals: dict[str, Any] = {"available": False}
        audio_signals: dict[str, Any] = {"available": False}
        text_signals: dict[str, Any] = {"available": False}

        def _do_text() -> dict[str, Any]:
            return extract_text_signals(transcript, video_duration_sec=media_info.duration_sec)

        def _do_audio() -> dict[str, Any]:
            if not audio_ok:
                return {"available": False, "error": "Audio unavailable."}
            return extract_audio_signals(audio_wav, cues=transcript.cues)

        def _do_video() -> tuple[list[tuple[float, Path]], dict[str, Any]]:
            if not media_info.has_video or media_info.duration_sec <= 0:
                return [], {"available": False, "error": "Video stream unavailable."}
            frames = extract_sampled_frames(v_path, media_info.duration_sec, tmp_dir / "frames")
            sigs = extract_video_signals(frames)
            return frames, sigs

        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_text = pool.submit(_do_text)
            fut_audio = pool.submit(_do_audio)
            fut_video = pool.submit(_do_video)

            text_signals = fut_text.result()
            try:
                audio_signals = fut_audio.result()
            except Exception as exc:
                logger.warning("Audio signal extraction failed: %s", type(exc).__name__)
                stage_warnings.append("Audio analysis failed; continuing with reduced confidence.")
            try:
                sampled_frames, video_signals = fut_video.result()
            except Exception as exc:
                logger.warning("Video signal extraction failed: %s", type(exc).__name__)
                stage_warnings.append("Video analysis failed; continuing with reduced confidence.")

        signals = {
            "media": {
                "duration_sec": round(media_info.duration_sec, 2),
                "has_video": media_info.has_video,
                "has_audio": media_info.has_audio,
            },
            "text": text_signals,
            "audio": audio_signals,
            "video": video_signals,
        }

        selected_frames: list[SelectedFrame] = []
        if cfg.allow_external_ai and cfg.send_frames and sampled_frames:
            _progress(0.72, "Preparing face-blurred frames...")
            selected_frames = prepare_redacted_frames(sampled_frames)

        _progress(0.80, "Running assessment judge...")
        transcript_for_judge = format_transcript_for_judge(transcript) if transcript.cues else ""
        batch = run_judge(
            settings=cfg,
            rubric=rubric,
            signals=signals,
            transcript_text=transcript_for_judge,
            has_speaker_labels=transcript.has_speaker_labels,
            frames=selected_frames,
        )
        batch.warnings = stage_warnings + batch.warnings

        _progress(0.92, "Verifying evidence and scoring...")
        result: AssessmentResult = verify_and_score(
            batch=batch,
            rubric=rubric,
            cues=transcript.cues,
            frames=selected_frames,
            signals=signals,
        )
        result.processing_sec = round(time.perf_counter() - t0, 2)

        payload = to_json_dict(result)
        payload["from_cache"] = False

        if use_cache and (not cfg.allow_external_ai or not batch.used_fallback):
            cache.set(cache_key, payload)

        logger.info(
            "Assessed recording in %.2fs | label=%s score=%.1f mode=%s",
            result.processing_sec,
            result.label,
            result.score,
            result.mode,
        )
        _progress(1.0, "Done.")
        return payload
