"""Tests for the SQLite store, migrations and the FTS index."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from evidencelens.store import LATEST_SCHEMA_VERSION, Database


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    return Database(tmp_path / "data" / "evidencelens.db")


def _seed(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO collections (id, name, created_at) VALUES ('c1', 'test', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO documents"
        " (id, collection_id, source_uri, format, content_hash, ingested_at)"
        " VALUES ('d1', 'c1', 'file:///a.pdf', 'pdf', 'h1', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO units"
        " (id, document_id, ordinal, text, breadcrumb, char_start, char_end, created_at)"
        " VALUES ('u1', 'd1', 0, 'neural retrieval improves grounding', 'Intro', 0, 10,"
        " '2026-01-01')"
    )


def _fts_match(conn: sqlite3.Connection, term: str) -> list[sqlite3.Row]:
    return conn.execute("SELECT rowid FROM units_fts WHERE units_fts MATCH ?", (term,)).fetchall()


def test_schema_version_of_missing_database(database: Database) -> None:
    assert database.schema_version() == 0


def test_initialize_creates_schema(database: Database) -> None:
    assert database.initialize() == LATEST_SCHEMA_VERSION
    with database.session() as conn:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    assert {
        "collections",
        "documents",
        "sections",
        "units",
        "units_fts",
        "units_fts_trigram",
        "traces",
        "llm_cache",
        "index_generations",
        "schema_migrations",
    } <= tables


def test_initialize_is_idempotent(database: Database) -> None:
    database.initialize()
    assert database.initialize() == LATEST_SCHEMA_VERSION
    with database.session() as conn:
        applied = conn.execute("SELECT COUNT(*) AS n FROM schema_migrations").fetchone()
    assert applied["n"] == len(range(1, LATEST_SCHEMA_VERSION + 1))


def test_fts_index_tracks_unit_insert_update_delete(database: Database) -> None:
    database.initialize()
    with database.session() as conn:
        _seed(conn)

    with database.session() as conn:
        assert len(_fts_match(conn, "neural")) == 1
        conn.execute("UPDATE units SET text = 'lexical search works' WHERE id = 'u1'")

    with database.session() as conn:
        assert _fts_match(conn, "neural") == []
        assert len(_fts_match(conn, "lexical")) == 1
        conn.execute("DELETE FROM units WHERE id = 'u1'")

    with database.session() as conn:
        assert _fts_match(conn, "lexical") == []


def test_trigram_index_tracks_units(database: Database) -> None:
    database.initialize()
    with database.session() as conn:
        _seed(conn)

    def matches(conn: sqlite3.Connection, term: str) -> list[sqlite3.Row]:
        return conn.execute(
            "SELECT rowid FROM units_fts_trigram WHERE units_fts_trigram MATCH ?",
            (f'"{term}"',),
        ).fetchall()

    with database.session() as conn:
        assert len(matches(conn, "neural")) == 1
        conn.execute("UPDATE units SET text = 'lexical search works' WHERE id = 'u1'")

    with database.session() as conn:
        assert matches(conn, "neural") == []
        assert len(matches(conn, "lexical")) == 1
        conn.execute("DELETE FROM units WHERE id = 'u1'")

    with database.session() as conn:
        assert matches(conn, "lexical") == []


def test_foreign_keys_are_enforced(database: Database) -> None:
    database.initialize()
    with pytest.raises(sqlite3.IntegrityError), database.session() as conn:
        conn.execute(
            "INSERT INTO documents"
            " (id, collection_id, source_uri, format, content_hash, ingested_at)"
            " VALUES ('d1', 'missing', 'file:///a.pdf', 'pdf', 'h1', '2026-01-01')"
        )


def test_connect_requires_data_directory(tmp_path: Path) -> None:
    from evidencelens.errors import StoreError

    database = Database(tmp_path / "absent" / "evidencelens.db")
    with pytest.raises(StoreError):
        database.connect()


def test_backup_roundtrip(database: Database, tmp_path: Path) -> None:
    database.initialize()
    with database.session() as conn:
        conn.execute(
            "INSERT INTO collections (id, name, created_at) VALUES ('c1', 'kept', '2026-01-01')"
        )

    backup_path = database.backup(tmp_path / "backup" / "snapshot.db")

    restored = Database(backup_path)
    assert restored.schema_version() == LATEST_SCHEMA_VERSION
    with restored.session() as conn:
        names = [row["name"] for row in conn.execute("SELECT name FROM collections")]
    assert names == ["kept"]


def test_backup_requires_existing_database_and_free_destination(
    database: Database, tmp_path: Path
) -> None:
    from evidencelens.errors import StoreError

    with pytest.raises(StoreError):
        database.backup(tmp_path / "none.db")

    database.initialize()
    destination = tmp_path / "exists.db"
    destination.write_text("occupied", encoding="utf-8")
    with pytest.raises(StoreError):
        database.backup(destination)
