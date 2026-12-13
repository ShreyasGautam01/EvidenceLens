"""Versioned schema migrations.

Migrations are append-only: never edit an applied migration, add a new one.
Each migration is a single SQL script applied atomically enough for a local
single-writer database; the applied version is recorded in
``schema_migrations``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from evidencelens.errors import MigrationError


@dataclass(frozen=True)
class Migration:
    """One numbered schema change."""

    version: int
    description: str
    sql: str


_V1_SQL = """
CREATE TABLE collections (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE documents (
    id            TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    source_uri    TEXT NOT NULL,
    format        TEXT NOT NULL,
    title         TEXT,
    content_hash  TEXT NOT NULL,
    size_bytes    INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    ingested_at   TEXT NOT NULL,
    UNIQUE (collection_id, content_hash)
);

CREATE INDEX idx_documents_collection ON documents(collection_id);

CREATE TABLE sections (
    id          TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id   TEXT REFERENCES sections(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL,
    level       INTEGER NOT NULL,
    title       TEXT,
    path        TEXT NOT NULL,
    char_start  INTEGER NOT NULL,
    char_end    INTEGER NOT NULL,
    page_start  INTEGER,
    page_end    INTEGER
);

CREATE INDEX idx_sections_document ON sections(document_id);
CREATE INDEX idx_sections_parent ON sections(parent_id);

CREATE TABLE units (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_id      TEXT REFERENCES sections(id) ON DELETE SET NULL,
    ordinal         INTEGER NOT NULL,
    kind            TEXT NOT NULL DEFAULT 'text',
    text            TEXT NOT NULL,
    breadcrumb      TEXT NOT NULL DEFAULT '',
    char_start      INTEGER NOT NULL,
    char_end        INTEGER NOT NULL,
    page_start      INTEGER,
    page_end        INTEGER,
    token_count     INTEGER,
    embedding       BLOB,
    embedding_model TEXT,
    created_at      TEXT NOT NULL
);

CREATE INDEX idx_units_document ON units(document_id);
CREATE INDEX idx_units_section ON units(section_id);

-- Lexical index over the same rows as `units` (external content), so it can
-- never drift from the source of truth.
CREATE VIRTUAL TABLE units_fts USING fts5(
    text,
    breadcrumb,
    content='units',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER units_ai AFTER INSERT ON units BEGIN
    INSERT INTO units_fts(rowid, text, breadcrumb)
    VALUES (new.rowid, new.text, new.breadcrumb);
END;

CREATE TRIGGER units_ad AFTER DELETE ON units BEGIN
    INSERT INTO units_fts(units_fts, rowid, text, breadcrumb)
    VALUES ('delete', old.rowid, old.text, old.breadcrumb);
END;

CREATE TRIGGER units_au AFTER UPDATE ON units BEGIN
    INSERT INTO units_fts(units_fts, rowid, text, breadcrumb)
    VALUES ('delete', old.rowid, old.text, old.breadcrumb);
    INSERT INTO units_fts(rowid, text, breadcrumb)
    VALUES (new.rowid, new.text, new.breadcrumb);
END;

CREATE TABLE traces (
    id          TEXT PRIMARY KEY,
    question    TEXT NOT NULL,
    status      TEXT NOT NULL,
    answer      TEXT,
    trace_json  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    duration_ms INTEGER
);

CREATE INDEX idx_traces_created ON traces(created_at);
"""

_V2_SQL = """
-- The normalized full text every span refers to. Stored so citations can
-- always be reconstructed as exact substrings.
ALTER TABLE documents ADD COLUMN content TEXT;
"""

_V3_SQL = """
-- Opt-in cache of LLM responses, keyed by model + prompt + sampling params.
CREATE TABLE llm_cache (
    key        TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    response   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "core document model, FTS index and traces", _V1_SQL),
    Migration(2, "store normalized document text", _V2_SQL),
    Migration(3, "cache LLM responses", _V3_SQL),
)

LATEST_SCHEMA_VERSION = MIGRATIONS[-1].version if MIGRATIONS else 0


def _validate_registry() -> None:
    versions = [migration.version for migration in MIGRATIONS]
    if versions != list(range(1, len(MIGRATIONS) + 1)):
        raise MigrationError(f"migration versions must be consecutive from 1, got {versions}")


_validate_registry()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def current_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied migration version (0 for an empty schema)."""
    if not _table_exists(conn, "schema_migrations"):
        return 0
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
    ).fetchone()
    return int(row["version"]) if row is not None else 0


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply all pending migrations and return the resulting schema version."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY,"
        " description TEXT NOT NULL,"
        " applied_at TEXT NOT NULL)"
    )
    applied = current_version(conn)
    for migration in MIGRATIONS:
        if migration.version <= applied:
            continue
        try:
            conn.executescript(migration.sql)
            conn.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (migration.version, migration.description, _utc_now_iso()),
            )
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise MigrationError(
                f"migration {migration.version} ({migration.description}) failed: {exc}"
            ) from exc
    return current_version(conn)
