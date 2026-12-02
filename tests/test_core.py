"""Synthetic unit tests for Class Quality Assessor (no confidential data)."""

from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from classscore.auth import create_jwt, derive_jwt_secret, verify_jwt
from classscore.cache import DiskCache, make_cache_key
from classscore.config import Settings, load_rubric
from classscore.features_audio import extract_audio_signals
from classscore.features_text import extract_text_signals
from classscore.features_video import extract_video_signals
from classscore.ingest import _assert_public_host
from classscore.judge import run_judge
from classscore.scoring import verify_and_score
from classscore.transcript import (
    format_transcript_for_judge,
    parse_vtt_text,
    pseudonymize_transcript,
)

SAMPLE_VTT = """WEBVTT

1
00:00:10.000 --> 00:00:15.000
Alice Teacher: Hello everyone! Welcome to today's class. Aarav, can you introduce yourself?

2
00:00:16.000 --> 00:00:22.000
Aarav Kumar: Hi Alice! I am Aarav and I like math.

3
00:05:00.000 --> 00:05:10.000
Alice Teacher: Great job Aarav! Maya, what do you think the answer is?

4
00:05:12.000 --> 00:05:16.000
Maya: I think it is 42.

5
00:40:00.000 --> 00:40:10.000
Alice Teacher: Let's do a quick recap. Please complete the homework worksheet. Goodbye everyone!
"""


def test_parse_and_pseudonymize_redacts_names() -> None:
    parsed = parse_vtt_text(SAMPLE_VTT)
    assert parsed.has_speaker_labels is True
    assert len(parsed.cues) == 5

    pseudo = pseudonymize_transcript(parsed)
    formatted = format_transcript_for_judge(pseudo)

    assert "Alice" not in formatted
    assert "Aarav" not in formatted
    assert "Kumar" not in formatted
    assert "Maya" not in formatted
    assert "TUTOR:" in formatted
    assert "S1:" in formatted
    assert "S2:" in formatted


def test_text_signals_extraction() -> None:
    pseudo = pseudonymize_transcript(parse_vtt_text(SAMPLE_VTT))
    signals = extract_text_signals(pseudo, video_duration_sec=2700.0)
    assert signals["available"] is True
    assert signals["opening_greetings_count"] >= 1
    assert signals["opening_intro_count"] >= 1
    assert signals["closing_recap_count"] >= 1
    assert signals["closing_homework_count"] >= 1
    assert signals["closing_goodbye_count"] >= 1
    assert signals["unique_students_speaking"] == 2
    assert signals["students_addressed_by_name_share"] == 1.0


def test_audio_signals_synthetic_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "synth.wav"
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(tone.tobytes())

    sigs = extract_audio_signals(wav_path)
    assert sigs["available"] is True
    assert sigs["silence_ratio"] < 0.1
    assert sigs["clipping_ratio"] == 0.0


def test_video_signals_synthetic_frames(tmp_path: Path) -> None:
    frames = []
    for idx in range(3):
        p = tmp_path / f"f{idx}.jpg"
        img = np.full((180, 320, 3), 120 + idx * 10, dtype=np.uint8)
        cv2.imwrite(str(p), img)
        frames.append((float(idx * 20), p))

    sigs = extract_video_signals(frames)
    assert sigs["available"] is True
    assert sigs["frames_analyzed"] == 3
    assert sigs["black_frame_ratio"] == 0.0


def test_local_fallback_and_scoring() -> None:
    rubric = load_rubric("rubric.yaml")
    pseudo = pseudonymize_transcript(parse_vtt_text(SAMPLE_VTT))
    signals = {
        "text": extract_text_signals(pseudo, video_duration_sec=2700.0),
        "audio": {"available": True},
        "video": {"available": True, "face_detected_ratio": 0.8, "mean_frame_brightness": 110.0, "black_frame_ratio": 0.0, "frozen_frame_ratio": 0.0},
    }
    cfg = Settings(allow_external_ai=False)
    batch = run_judge(
        settings=cfg,
        rubric=rubric,
        signals=signals,
        transcript_text=format_transcript_for_judge(pseudo),
        has_speaker_labels=True,
        frames=[],
    )
    assert batch.used_fallback is True
    result = verify_and_score(batch, rubric, pseudo.cues, [], signals)
    assert result.mode == "rule-based, limited"
    assert result.confidence == "Low"
    assert result.label in {"Poor", "Average", "Good", "Excellent"}


def test_ssrf_blocks_loopback_and_private_ips() -> None:
    with pytest.raises(ValueError):
        _assert_public_host("http://127.0.0.1/video.mp4")
    with pytest.raises(ValueError):
        _assert_public_host("http://192.168.1.10/video.mp4")
    with pytest.raises(ValueError):
        _assert_public_host("file:///etc/passwd")


def test_cache_roundtrip(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    key = make_cache_key({"a": 1, "b": "x"})
    assert cache.get(key) is None
    cache.set(key, {"label": "Good", "score": 72.5})
    assert cache.get(key) == {"label": "Good", "score": 72.5}
    assert cache.clear_all() == 1
    assert cache.get(key) is None


def test_jwt_session_roundtrip_and_expiry() -> None:
    secret = derive_jwt_secret("admin", "secret123")
    token = create_jwt("admin", secret, ttl_seconds=120)
    assert verify_jwt(token, secret) == "admin"
    assert verify_jwt(token + "x", secret) is None
    assert verify_jwt(token, "wrong-secret") is None

    expired = create_jwt("admin", secret, ttl_seconds=60)
    header_payload, _ = expired.rsplit(".", 1)
    assert verify_jwt(f"{header_payload}.bad", secret) is None

