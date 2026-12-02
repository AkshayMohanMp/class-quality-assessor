"""FFmpeg media probing, audio extraction, and parallel frame sampling."""

from __future__ import annotations

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg

_DURATION_RE = re.compile(r"Duration:\s*(\d{2}):(\d{2}):(\d{2})\.(\d{2})")
_VIDEO_RE = re.compile(r"Stream\s+#\d+:\d+.*Video:")
_AUDIO_RE = re.compile(r"Stream\s+#\d+:\d+.*Audio:")


@dataclass(frozen=True)
class MediaInfo:
    """Basic media metadata probed via FFmpeg."""

    duration_sec: float
    has_video: bool
    has_audio: bool


def _ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_media(video_path: Path | str, timeout_sec: int = 30) -> MediaInfo:
    """Probe duration and presence of video/audio streams using FFmpeg."""
    cmd = [_ffmpeg_exe(), "-hide_banner", "-i", str(video_path)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    stderr = proc.stderr or ""
    dur_match = _DURATION_RE.search(stderr)
    duration_sec = 0.0
    if dur_match:
        h, m, s, cs = map(int, dur_match.groups())
        duration_sec = h * 3600 + m * 60 + s + cs / 100.0

    return MediaInfo(
        duration_sec=duration_sec,
        has_video=bool(_VIDEO_RE.search(stderr)),
        has_audio=bool(_AUDIO_RE.search(stderr)),
    )


def extract_audio_wav(video_path: Path | str, out_wav: Path | str, timeout_sec: int = 300) -> Path:
    """Extract 16 kHz mono 16-bit PCM WAV audio for analysis and Whisper."""
    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg_exe(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"FFmpeg audio extraction failed (code {proc.returncode}).")
    return out_path


def extract_single_frame(
    video_path: Path | str,
    timestamp_sec: float,
    out_jpg: Path | str,
    width: int = 1280,
    timeout_sec: int = 45,
) -> Path | None:
    """Seek and extract a single JPEG frame at timestamp_sec."""
    out_path = Path(out_jpg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg_exe(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, timestamp_sec):.2f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-1",
        "-q:v",
        "4",
        str(out_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
        return out_path
    return None


def extract_sampled_frames(
    video_path: Path | str,
    duration_sec: float,
    out_dir: Path | str,
    interval_sec: float = 20.0,
    max_workers: int = 2,
    max_frames: int = 36,
    width: int = 640,
) -> list[tuple[float, Path]]:
    """Extract representative frames across the recording without overloading low-CPU hosts."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if duration_sec <= 0:
        return []

    effective_interval = max(interval_sec, duration_sec / float(max(1, max_frames)))
    timestamps: list[float] = []
    t = min(2.0, duration_sec * 0.1)
    while t < duration_sec and len(timestamps) < max_frames:
        timestamps.append(round(t, 2))
        t += effective_interval

    results: list[tuple[float, Path]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                extract_single_frame,
                video_path,
                ts,
                out_root / f"frame_{idx:04d}.jpg",
                width=width,
            ): ts
            for idx, ts in enumerate(timestamps)
        }
        for fut in as_completed(future_map):
            ts = future_map[fut]
            path = fut.result()
            if path is not None:
                results.append((ts, path))

    results.sort(key=lambda item: item[0])
    return results
