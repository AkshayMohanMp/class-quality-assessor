"""Application configuration and rubric loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    allow_external_ai: bool = False
    send_frames: bool = False
    allow_unredacted_transcript: bool = False
    judge_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    anthropic_api_key: str = ""
    judge_model: str = "claude-opus-5-5"
    judge_effort: str = "high"
    judge_runs: int = 3
    whisper_model: str = "small"
    data_dir: Path = Path("./data")
    cache_dir: Path = Path("./.cache")
    rubric_path: Path = Path("./rubric.yaml")
    max_upload_mb: int = 1024
    app_username: str = ""
    app_password: str = ""
    cache_ttl_days: int = 7

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            allow_external_ai=_env_bool("ALLOW_EXTERNAL_AI", False),
            send_frames=_env_bool("SEND_FRAMES", False),
            allow_unredacted_transcript=_env_bool("ALLOW_UNREDACTED_TRANSCRIPT", False),
            judge_provider=os.getenv("JUDGE_PROVIDER", "gemini").strip().lower(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip(),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
            judge_model=os.getenv("JUDGE_MODEL", "claude-opus-5-5").strip(),
            judge_effort=os.getenv("JUDGE_EFFORT", "high").strip(),
            judge_runs=max(1, _env_int("JUDGE_RUNS", 3)),
            whisper_model=os.getenv("WHISPER_MODEL", "small").strip(),
            data_dir=Path(os.getenv("DATA_DIR", "./data")),
            cache_dir=Path(os.getenv("CACHE_DIR", "./.cache")),
            rubric_path=Path(os.getenv("RUBRIC_PATH", "./rubric.yaml")),
            max_upload_mb=max(1, _env_int("MAX_UPLOAD_MB", 1024)),
            app_username=os.getenv("APP_USERNAME", "").strip(),
            app_password=os.getenv("APP_PASSWORD", "").strip(),
            cache_ttl_days=max(1, _env_int("CACHE_TTL_DAYS", 7)),
        )


def load_rubric(path: Path | str = Path("./rubric.yaml")) -> dict[str, Any]:
    """Load and validate the rubric YAML configuration."""
    rubric_path = Path(path)
    with rubric_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "criteria" not in data or "thresholds" not in data:
        raise ValueError(f"Invalid rubric file: {rubric_path}")
    return data
