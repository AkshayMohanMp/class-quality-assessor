"""Video frame analysis (face detection, brightness, blur, black/frozen frames) and privacy blurring."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classscore.transcript import format_mmss

_DEFAULT_YUNET_PATH = Path("./models/face_detection_yunet_2023mar.onnx")


@dataclass(frozen=True)
class SelectedFrame:
    """Representative frame prepared for optional AI judge inspection."""

    frame_id: str
    timestamp_sec: float
    timestamp_label: str
    base64_jpeg: str


class _FaceDetector:
    """Uses OpenCV YuNet if available, falling back to Haar Cascade."""

    def __init__(self, yunet_path: Path = _DEFAULT_YUNET_PATH) -> None:
        self.yunet_path = yunet_path
        self._yunet = None
        self._haar = None
        if yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            self._yunet = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.6, 0.3, 5000)
        else:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.is_file():
                self._haar = cv2.CascadeClassifier(str(cascade_path))

    @property
    def backend_name(self) -> str:
        if self._yunet is not None:
            return "yunet"
        if self._haar is not None:
            return "haar_cascade"
        return "none"

    def detect(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = bgr.shape[:2]
        if self._yunet is not None:
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(bgr)
            if faces is None:
                return []
            boxes: list[tuple[int, int, int, int]] = []
            for row in faces:
                x, y, fw, fh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                if fw > 0 and fh > 0:
                    boxes.append((max(0, x), max(0, y), min(fw, w - x), min(fh, h - y)))
            return boxes

        if self._haar is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
            return [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in rects]

        return []


def extract_video_signals(
    sampled_frames: list[tuple[float, Path]],
    yunet_path: Path = _DEFAULT_YUNET_PATH,
) -> dict[str, Any]:
    """Compute brightness, blur, black/frozen ratios, and face detection signals."""
    if not sampled_frames:
        return {"available": False, "frames_analyzed": 0, "error": "No frames extracted."}

    detector = _FaceDetector(yunet_path=yunet_path)
    brightness_vals: list[float] = []
    face_brightness_vals: list[float] = []
    blur_vals: list[float] = []
    black_count = 0
    frozen_count = 0
    face_detected_frames = 0
    prev_small: np.ndarray | None = None

    for _, frame_path in sampled_frames:
        bgr = cv2.imread(str(frame_path))
        if bgr is None:
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_bright = float(np.mean(gray))
        brightness_vals.append(mean_bright)
        if mean_bright < 12.0:
            black_count += 1

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_vals.append(blur_score)

        small = cv2.resize(gray, (160, 90))
        if prev_small is not None:
            diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
            if diff < 1.5:
                frozen_count += 1
        prev_small = small

        faces = detector.detect(bgr)
        if faces:
            face_detected_frames += 1
            for x, y, fw, fh in faces:
                roi = gray[y : y + fh, x : x + fw]
                if roi.size > 0:
                    face_brightness_vals.append(float(np.mean(roi)))

    n = len(brightness_vals)
    if n == 0:
        return {"available": False, "frames_analyzed": 0, "error": "No readable frames."}

    return {
        "available": True,
        "frames_analyzed": n,
        "face_detector": detector.backend_name,
        "face_detected_ratio": round(face_detected_frames / n, 3),
        "mean_frame_brightness": round(float(np.mean(brightness_vals)), 1),
        "mean_face_brightness": round(float(np.mean(face_brightness_vals)), 1) if face_brightness_vals else None,
        "mean_blur_variance": round(float(np.mean(blur_vals)), 1),
        "black_frame_ratio": round(black_count / n, 3),
        "frozen_frame_ratio": round(frozen_count / max(n - 1, 1), 3),
        "note": "Face not detected does not prove the camera was off (occlusions or small thumbnails can miss).",
    }


def _pick_indices(n: int) -> list[int]:
    """Select 3 opening, 6 middle, and 3 closing frame indices (up to 12 unique)."""
    if n <= 12:
        return list(range(n))
    opening_end = max(3, int(n * 0.15))
    closing_start = min(n - 3, int(n * 0.85))
    opening = np.linspace(0, opening_end - 1, 3, dtype=int).tolist()
    middle = np.linspace(opening_end, max(opening_end, closing_start - 1), 6, dtype=int).tolist()
    closing = np.linspace(closing_start, n - 1, 3, dtype=int).tolist()
    seen: set[int] = set()
    ordered: list[int] = []
    for idx in opening + middle + closing:
        if idx not in seen:
            seen.add(idx)
            ordered.append(int(idx))
    return ordered


def prepare_redacted_frames(
    sampled_frames: list[tuple[float, Path]],
    yunet_path: Path = _DEFAULT_YUNET_PATH,
) -> list[SelectedFrame]:
    """Select up to 12 frames, blur detected faces, and encode as base64 JPEGs."""
    if not sampled_frames:
        return []

    detector = _FaceDetector(yunet_path=yunet_path)
    indices = _pick_indices(len(sampled_frames))
    selected: list[SelectedFrame] = []

    for out_idx, src_idx in enumerate(indices, start=1):
        ts, path = sampled_frames[src_idx]
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        for x, y, fw, fh in detector.detect(bgr):
            roi = bgr[y : y + fh, x : x + fw]
            if roi.size > 0:
                k = max(15, (min(fw, fh) // 3) | 1)
                bgr[y : y + fh, x : x + fw] = cv2.GaussianBlur(roi, (k, k), 0)

        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            selected.append(
                SelectedFrame(
                    frame_id=f"F{out_idx:02d}",
                    timestamp_sec=ts,
                    timestamp_label=format_mmss(ts),
                    base64_jpeg=base64.b64encode(buf.tobytes()).decode("ascii"),
                )
            )
    return selected
