"""Content-addressing helpers used for deterministic, idempotent ingestion."""

from __future__ import annotations

import hashlib

_SEPARATOR = "\x1f"


def content_hash(data: str | bytes) -> str:
    """Return the SHA-256 hex digest of text (UTF-8 encoded) or bytes."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def stable_id(prefix: str, *parts: str, length: int = 24) -> str:
    """Build a deterministic identifier from a prefix and content parts.

    The same inputs always produce the same id, which makes ingestion
    idempotent: re-processing an unchanged document reuses its rows.
    """
    if not prefix:
        raise ValueError("prefix must not be empty")
    digest = content_hash(_SEPARATOR.join(parts))[:length]
    return f"{prefix}_{digest}"
