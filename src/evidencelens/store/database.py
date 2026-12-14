"""SQLite connection lifecycle.

SQLite is the single source of truth: documents, sections, units, the FTS5
lexical index, embeddings and traces. Vector search runs in-process over
embeddings stored here.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from evidencelens.errors import StoreError
from evidencelens.store.migrations import apply_migrations, current_version


class Database:
    """A handle to one EvidenceLens SQLite database file."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        """Filesystem location of the database."""
        return self._path

    @property
    def index_dir(self) -> Path:
        """Directory for derived index artifacts (ANN, caches)."""
        return self._path.parent / "indexes"

    def exists(self) -> bool:
        """Whether the database file is present."""
        return self._path.exists()

    def connect(self) -> sqlite3.Connection:
        """Open a configured connection. Caller is responsible for closing."""
        if not self._path.parent.exists():
            raise StoreError(f"data directory does not exist: {self._path.parent}")
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        """Transactional connection scope: commit on success, roll back on error."""
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> int:
        """Create the data directory if needed and apply pending migrations."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self.session() as conn:
            return apply_migrations(conn)

    def schema_version(self) -> int:
        """Current schema version (0 when the database does not exist)."""
        if not self.exists():
            return 0
        with self.session() as conn:
            return current_version(conn)

    def backup(self, destination: Path) -> Path:
        """Write a consistent snapshot using SQLite's online backup API."""
        if not self.exists():
            raise StoreError(f"database does not exist: {self._path}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise StoreError(f"backup destination already exists: {destination}")
        source = sqlite3.connect(self._path)
        try:
            target = sqlite3.connect(destination)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        return destination
