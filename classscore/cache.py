"""Content-addressed disk cache with TTL expiry and clear helper."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any


def make_cache_key(parts: dict[str, Any]) -> str:
    """Build deterministic SHA-256 cache key from JSON-serializable parts."""
    payload = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class DiskCache:
    """Simple JSON disk cache with TTL expiration."""

    def __init__(self, cache_dir: Path | str, ttl_days: int = 7) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_seconds = ttl_days * 86400
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.is_file():
            return None
        age = time.time() - path.stat().st_mtime
        if age > self.ttl_seconds:
            path.unlink(missing_ok=True)
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        path = self._entry_path(key)
        path.write_text(json.dumps(value, indent=2), encoding="utf-8")

    def purge_expired(self) -> int:
        now = time.time()
        removed = 0
        for p in self.cache_dir.glob("*.json"):
            if (now - p.stat().st_mtime) > self.ttl_seconds:
                p.unlink(missing_ok=True)
                removed += 1
        return removed

    def clear_all(self) -> int:
        count = len(list(self.cache_dir.glob("*.json")))
        shutil.rmtree(self.cache_dir, ignore_errors=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return count
