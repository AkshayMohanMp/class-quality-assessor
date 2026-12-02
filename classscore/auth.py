"""Lightweight HMAC-SHA256 JWT helpers for session persistence."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def derive_jwt_secret(username: str, password: str, custom_secret: str = "", boot_id: str = "") -> str:
    """Derive a signing secret from configured credentials and current server boot ID."""
    raw = f"{custom_secret or f'cqa:{username}:{password}'}:{boot_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_jwt(username: str, secret: str, ttl_seconds: int = 3600) -> str:
    """Create a signed HS256 JWT with issued-at and expiration claims."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": username, "iat": now, "exp": now + max(60, ttl_seconds)}
    h_enc = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_enc = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_enc}.{p_enc}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_enc}.{p_enc}.{_b64url_encode(sig)}"


def verify_jwt(token: str, secret: str) -> str | None:
    """Verify HS256 JWT signature and expiration; return subject username or None."""
    if not token or token.count(".") != 2:
        return None
    try:
        h_enc, p_enc, s_enc = token.split(".")
        signing_input = f"{h_enc}.{p_enc}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(s_enc)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        payload = json.loads(_b64url_decode(p_enc).decode("utf-8"))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        sub = payload.get("sub")
        return str(sub) if sub else None
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
