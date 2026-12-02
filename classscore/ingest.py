"""Input ingestion, validation, safe URL download, and dataset pairing."""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_BATCH_RE = re.compile(r"\b(B\d{3})\b", re.IGNORECASE)
_ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
_ALLOWED_VTT_EXTS = {".vtt"}


@dataclass(frozen=True)
class DatasetSample:
    """A paired recording and optional transcript from a dataset folder."""

    folder_label: str
    sample_id: str
    video_path: Path
    vtt_path: Path | None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def validate_video_path(path: Path | str, max_upload_mb: int = 1024) -> Path:
    """Validate that a video file exists, has an allowed extension, and is within size limits."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")
    if p.suffix.lower() not in _ALLOWED_VIDEO_EXTS:
        raise ValueError(f"Unsupported video format '{p.suffix}'. Allowed: {sorted(_ALLOWED_VIDEO_EXTS)}")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb == 0:
        raise ValueError("Uploaded video file is empty.")
    if size_mb > max_upload_mb:
        raise ValueError(f"Video size ({size_mb:.1f} MB) exceeds limit ({max_upload_mb} MB).")
    return p


def validate_vtt_path(path: Path | str | None, max_mb: int = 20) -> Path | None:
    """Validate an optional WebVTT transcript file."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Transcript file not found: {p}")
    if p.suffix.lower() not in _ALLOWED_VTT_EXTS:
        raise ValueError(f"Unsupported transcript format '{p.suffix}'. Expected .vtt")
    if p.stat().st_size > max_mb * 1024 * 1024:
        raise ValueError(f"Transcript file exceeds {max_mb} MB limit.")
    return p


def _assert_public_host(url: str) -> None:
    """Reject non-HTTP(S) schemes and private/loopback/link-local/reserved IP addresses."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http:// and https:// URLs are allowed.")
    host = parsed.hostname
    if not host:
        raise ValueError("URL must include a valid hostname.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host '{host}': {exc}") from exc

    for info in infos:
        ip_str = info[4][0].split("%")[0]
        ip = ipaddress.ip_address(ip_str)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"Blocked non-public IP address resolved for host '{host}'.")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _assert_public_host(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_video_from_url(url: str, dest_dir: Path, max_upload_mb: int = 1024) -> Path:
    """Download a video from a direct HTTP(S) or Google Drive URL with SSRF & size checks."""
    url = url.strip()
    _assert_public_host(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = max_upload_mb * 1024 * 1024

    parsed = urllib.parse.urlparse(url)
    if "drive.google.com" in (parsed.hostname or "").lower():
        import gdown

        out_path = dest_dir / "downloaded_recording.mp4"
        result = gdown.download(url, str(out_path), quiet=True, fuzzy=True)
        if not result or not out_path.is_file():
            raise ValueError("Failed to download file from Google Drive link.")
        return validate_video_path(out_path, max_upload_mb=max_upload_mb)

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": "ClassQualityAssessor/1.0"})
    out_path = dest_dir / "downloaded_recording.mp4"

    downloaded = 0
    with opener.open(req, timeout=60) as resp:
        content_len = resp.headers.get("Content-Length")
        if content_len and int(content_len) > max_bytes:
            raise ValueError(f"Remote file exceeds {max_upload_mb} MB limit.")
        with out_path.open("wb") as f:
            while chunk := resp.read(1024 * 1024):
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise ValueError(f"Download aborted: exceeded {max_upload_mb} MB limit.")
                f.write(chunk)

    return validate_video_path(out_path, max_upload_mb=max_upload_mb)


def _match_key(filename: str, folder_name: str) -> str:
    m = _BATCH_RE.search(filename)
    if m:
        return m.group(1).upper()
    lower = filename.lower()
    if folder_name.lower() == "demo":
        if "english" in lower:
            return "DEMO_ENGLISH"
        if "malayalam" in lower:
            return "DEMO_MALAYALAM"
    return Path(filename).stem.lower()


def discover_dataset(data_dir: Path | str) -> list[DatasetSample]:
    """Pair video and VTT files within each subfolder of data_dir."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    samples: list[DatasetSample] = []
    for subdir in sorted(p for p in root.iterdir() if p.is_dir()):
        videos: dict[str, Path] = {}
        vtts: dict[str, Path] = {}
        for item in sorted(subdir.iterdir()):
            if not item.is_file():
                continue
            ext = item.suffix.lower()
            key = _match_key(item.name, subdir.name)
            if ext in _ALLOWED_VIDEO_EXTS:
                videos[key] = item
            elif ext in _ALLOWED_VTT_EXTS:
                vtts[key] = item

        for key, video_path in sorted(videos.items()):
            samples.append(
                DatasetSample(
                    folder_label=subdir.name,
                    sample_id=f"{subdir.name}/{key}",
                    video_path=video_path,
                    vtt_path=vtts.get(key),
                )
            )
    return samples
