"""Collection lookup helpers."""

from __future__ import annotations

import sqlite3


def lookup_collection_id(conn: sqlite3.Connection, name: str) -> str | None:
    """Resolve a collection name to its id, or None when it does not exist."""
    row = conn.execute("SELECT id FROM collections WHERE name = ?", (name,)).fetchone()
    return str(row["id"]) if row is not None else None
