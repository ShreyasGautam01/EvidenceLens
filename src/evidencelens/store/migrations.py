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
from evidencelens.utils.hashing import content_hash


@dataclass(frozen=True)
class Migration:
    """One numbered schema change."""

    version: int
    description: str
    sql: str

    @property
    def checksum(self) -> str:
        """Content hash used to detect edits to applied migrations."""
        return content_hash(self.sql)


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

_V4_SQL = """
-- One row per embedding configuration. Units belong to exactly one
-- generation; only the active generation is queried.
CREATE TABLE index_generations (
    id              TEXT PRIMARY KEY,
    config_hash     TEXT NOT NULL UNIQUE,
    embedding_model TEXT NOT NULL,
    model_revision  TEXT,
    dimension       INTEGER,
    normalization   TEXT NOT NULL DEFAULT 'l2',
    created_at      TEXT NOT NULL,
    is_active       INTEGER NOT NULL DEFAULT 0
);

ALTER TABLE units ADD COLUMN generation_id TEXT REFERENCES index_generations(id);

CREATE INDEX idx_units_generation ON units(generation_id);

-- Rows that predate generation tracking are grouped into one legacy
-- generation. Its config hash cannot be recomputed, so the first run must
-- rebuild before dense retrieval is trusted.
INSERT INTO index_generations
    (id, config_hash, embedding_model, normalization, created_at, is_active)
SELECT 'gen_legacy', 'legacy', COALESCE(MAX(embedding_model), 'unknown'), 'l2',
       '1970-01-01T00:00:00+00:00', 1
FROM units
WHERE embedding IS NOT NULL
HAVING COUNT(*) > 0;

UPDATE units SET generation_id = 'gen_legacy' WHERE embedding IS NOT NULL;
"""

_V5_SQL = """
-- Precise page provenance: character offset -> source page.
ALTER TABLE documents ADD COLUMN page_map_json TEXT;

-- Parser blocks are persisted so chunking can distinguish tables, code and
-- text instead of flattening everything into prose.
CREATE TABLE blocks (
    id          TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_id  TEXT REFERENCES sections(id) ON DELETE SET NULL,
    ordinal     INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    char_start  INTEGER NOT NULL,
    char_end    INTEGER NOT NULL,
    page_start  INTEGER,
    page_end    INTEGER
);

CREATE INDEX idx_blocks_document ON blocks(document_id);
CREATE INDEX idx_blocks_section ON blocks(section_id);
"""

_V6_SQL = """
CREATE TABLE conversations (
    id         TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE conversation_turns (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question        TEXT NOT NULL,
    answer          TEXT,
    trace_id        TEXT,
    created_at      TEXT NOT NULL
);

CREATE INDEX idx_turns_conversation ON conversation_turns(conversation_id, created_at);
"""

_V7_SQL = """
-- Secondary lexical index for CJK text. unicode61 treats an unsegmented CJK
-- run as one token, so only prefix matches work; trigram supports arbitrary
-- substrings. Queries containing CJK are fused across both indexes.
CREATE VIRTUAL TABLE units_fts_trigram USING fts5(
    text,
    breadcrumb,
    content='units',
    content_rowid='rowid',
    tokenize='trigram'
);

CREATE TRIGGER units_tri_ai AFTER INSERT ON units BEGIN
    INSERT INTO units_fts_trigram(rowid, text, breadcrumb)
    VALUES (new.rowid, new.text, new.breadcrumb);
END;

CREATE TRIGGER units_tri_ad AFTER DELETE ON units BEGIN
    INSERT INTO units_fts_trigram(units_fts_trigram, rowid, text, breadcrumb)
    VALUES ('delete', old.rowid, old.text, old.breadcrumb);
END;

CREATE TRIGGER units_tri_au AFTER UPDATE ON units BEGIN
    INSERT INTO units_fts_trigram(units_fts_trigram, rowid, text, breadcrumb)
    VALUES ('delete', old.rowid, old.text, old.breadcrumb);
    INSERT INTO units_fts_trigram(rowid, text, breadcrumb)
    VALUES (new.rowid, new.text, new.breadcrumb);
END;

INSERT INTO units_fts_trigram(units_fts_trigram) VALUES('rebuild');
"""

_V8_SQL = """
-- Cheap ANN-artifact freshness: bumped whenever units of a generation are
-- written, so loading an artifact never needs to scan the units table.
ALTER TABLE index_generations ADD COLUMN units_revision INTEGER NOT NULL DEFAULT 0;
"""

_V9_SQL = """
-- Durable background work (ingest/index). SQLite-backed on purpose: one
-- writer, at-least-once semantics, no extra infrastructure.
CREATE TABLE jobs (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    attempts     INTEGER NOT NULL DEFAULT 0,
    error        TEXT,
    created_at   TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT
);

CREATE INDEX idx_jobs_status ON jobs(status, created_at);
"""

MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "core document model, FTS index and traces", _V1_SQL),
    Migration(2, "store normalized document text", _V2_SQL),
    Migration(3, "cache LLM responses", _V3_SQL),
    Migration(4, "embedding index generations", _V4_SQL),
    Migration(5, "page maps and persisted blocks", _V5_SQL),
    Migration(6, "conversations and turns", _V6_SQL),
    Migration(7, "trigram lexical index for CJK", _V7_SQL),
    Migration(8, "ANN freshness revision", _V8_SQL),
    Migration(9, "background jobs", _V9_SQL),
)

LATEST_SCHEMA_VERSION = MIGRATIONS[-1].version if MIGRATIONS else 0


def _validate_registry() -> None:
    versions = [migration.version for migration in MIGRATIONS]
    if versions != list(range(1, len(MIGRATIONS) + 1)):
        raise MigrationError(f"migration versions must be consecutive from 1, got {versions}")


_validate_registry()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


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


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY,"
        " description TEXT NOT NULL,"
        " checksum TEXT,"
        " applied_at TEXT NOT NULL)"
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(schema_migrations)")}
    if "checksum" not in columns:
        # Upgrade databases created before checksums existed.
        conn.execute("ALTER TABLE schema_migrations ADD COLUMN checksum TEXT")


def _verify_applied(conn: sqlite3.Connection, migrations: tuple[Migration, ...]) -> None:
    registry = {migration.version: migration for migration in migrations}
    rows = conn.execute(
        "SELECT version, checksum FROM schema_migrations ORDER BY version"
    ).fetchall()
    for row in rows:
        version = int(row["version"])
        migration = registry.get(version)
        if migration is None:
            raise MigrationError(
                f"database contains migration {version}, which this build does not know"
            )
        stored = row["checksum"]
        if stored is None:
            # Backfill for databases migrated before checksums were recorded.
            conn.execute(
                "UPDATE schema_migrations SET checksum = ? WHERE version = ?",
                (migration.checksum, version),
            )
        elif str(stored) != migration.checksum:
            raise MigrationError(f"migration {version} was modified after it was applied")


def apply_migrations(
    conn: sqlite3.Connection, migrations: tuple[Migration, ...] = MIGRATIONS
) -> int:
    """Apply pending migrations atomically and return the schema version.

    Each migration and its version record run inside one explicit
    transaction, so a failure cannot leave a half-applied schema. Applied
    migrations are checksummed and verified on every run.
    """
    _ensure_migrations_table(conn)
    _verify_applied(conn, migrations)
    applied = current_version(conn)

    for migration in migrations:
        if migration.version <= applied:
            continue
        script = (
            "BEGIN IMMEDIATE;\n"
            f"{migration.sql}\n"
            "INSERT INTO schema_migrations (version, description, checksum, applied_at)"
            f" VALUES ({migration.version}, {_sql_literal(migration.description)},"
            f" {_sql_literal(migration.checksum)}, {_sql_literal(_utc_now_iso())});\n"
            "COMMIT;"
        )
        try:
            conn.executescript(script)
        except sqlite3.Error as exc:
            if conn.in_transaction:
                conn.rollback()
            raise MigrationError(
                f"migration {migration.version} ({migration.description}) failed: {exc}"
            ) from exc

    return current_version(conn)
