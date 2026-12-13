"""Tests for atomic, checksummed schema migrations."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.errors import MigrationError
from evidencelens.store.database import Database
from evidencelens.store.migrations import (
    MIGRATIONS,
    Migration,
    apply_migrations,
    current_version,
)


def _database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.path.parent.mkdir(parents=True)
    return database


def test_failed_migration_is_rolled_back(tmp_path: Path) -> None:
    database = _database(tmp_path)
    broken = (Migration(1, "broken", "CREATE TABLE ok (id INTEGER); THIS IS NOT SQL;"),)
    with database.session() as conn:
        with pytest.raises(MigrationError):
            apply_migrations(conn, broken)
        leftover = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'ok'").fetchone()
        assert leftover is None
        assert current_version(conn) == 0


def test_earlier_migrations_remain_applied(tmp_path: Path) -> None:
    database = _database(tmp_path)
    good_then_bad = (MIGRATIONS[0], Migration(2, "bad", "THIS IS NOT SQL;"))
    with database.session() as conn:
        with pytest.raises(MigrationError):
            apply_migrations(conn, good_then_bad)
        assert current_version(conn) == 1


def test_modified_applied_migration_is_rejected(tmp_path: Path) -> None:
    database = _database(tmp_path)
    tampered = tuple(
        Migration(migration.version, migration.description, migration.sql + "\n-- tampered")
        if migration.version == 2
        else migration
        for migration in MIGRATIONS
    )
    with database.session() as conn:
        apply_migrations(conn)
        with pytest.raises(MigrationError):
            apply_migrations(conn, tampered)


def test_checksum_is_backfilled_for_legacy_rows(tmp_path: Path) -> None:
    database = _database(tmp_path)
    with database.session() as conn:
        apply_migrations(conn, MIGRATIONS[:3])
        conn.execute("UPDATE schema_migrations SET checksum = NULL")

    with database.session() as conn:
        assert apply_migrations(conn) == len(MIGRATIONS)
        checksums = [row[0] for row in conn.execute("SELECT checksum FROM schema_migrations")]
    assert all(checksums)


def test_idempotent_reapply(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.initialize()
    assert database.initialize() == len(MIGRATIONS)
