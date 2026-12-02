"""Audio signal extraction using chunked NumPy over 16 kHz mono WAV."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

from classscore.transcript import Cue


def extract_audio_signals(wav_path: Path | str, cues: list[Cue] | None = None) -> dict[str, Any]:
    """Compute loudness, silence, clipping, and tutor-segment liveliness hints."""
    path = Path(wav_path)
    if not path.is_file():
        return {"available": False, "error": "Audio file not found."}

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        if sr <= 0 or n_frames <= 0:
            return {"available": False, "error": "Empty audio stream."}

        win_samples = max(1, int(sr * 0.5))  # 0.5s windows
        chunk_frames = win_samples * 120  # 60s chunks

        rms_db_list: list[float] = []
        clipped_samples = 0
        total_samples = 0

        while True:
            raw = wf.readframes(chunk_frames)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)

            total_samples += len(samples)
            clipped_samples += int(np.sum(np.abs(samples) >= 0.99))

            n_wins = len(samples) // win_samples
            if n_wins > 0:
                trimmed = samples[: n_wins * win_samples].reshape(n_wins, win_samples)
                rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
                db = 20.0 * np.log10(rms + 1e-9)
                rms_db_list.extend(db.tolist())

    if not rms_db_list:
        return {"available": False, "error": "Audio too short for windowing."}

    db_arr = np.array(rms_db_list, dtype=np.float32)
    silence_mask = db_arr < -45.0
    silence_ratio = float(np.mean(silence_mask))

    # Count continuous silences >= 5.0 seconds (10 windows of 0.5s)
    long_silences = 0
    run = 0
    for is_silent in silence_mask:
        if is_silent:
            run += 1
        else:
            if run >= 10:
                long_silences += 1
            run = 0
    if run >= 10:
        long_silences += 1

    active_db = db_arr[~silence_mask]
    mean_active_db = float(np.mean(active_db)) if len(active_db) > 0 else float(np.mean(db_arr))
    std_active_db = float(np.std(active_db)) if len(active_db) > 1 else 0.0

    # Tutor-segment loudness variation hint using cue timestamps (0.5s index)
    tutor_db_values: list[float] = []
    if cues:
        for cue in cues:
            if cue.speaker == "TUTOR":
                i0 = max(0, int(cue.start_sec * 2))
                i1 = min(len(db_arr), max(i0 + 1, int(cue.end_sec * 2)))
                seg = db_arr[i0:i1]
                active_seg = seg[seg >= -45.0]
                if len(active_seg) > 0:
                    tutor_db_values.extend(active_seg.tolist())

    tutor_loudness_std = float(np.std(tutor_db_values)) if len(tutor_db_values) > 1 else None

    return {
        "available": True,
        "duration_sec": round(total_samples / float(sr), 2),
        "mean_active_dbfs": round(mean_active_db, 2),
        "loudness_std_db": round(std_active_db, 2),
        "silence_ratio": round(silence_ratio, 3),
        "long_silence_count": long_silences,
        "clipping_ratio": round(clipped_samples / max(total_samples, 1), 6),
        "tutor_loudness_std_db": round(tutor_loudness_std, 2) if tutor_loudness_std is not None else None,
        "note": "Audio metrics are acoustic hints only; they do not capture emotional warmth directly.",
    }
