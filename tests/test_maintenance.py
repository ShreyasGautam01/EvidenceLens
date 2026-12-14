"""Tests for retention and pruning."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evidencelens.store.database import Database
from evidencelens.store.maintenance import prune


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def _insert_trace(database: Database, trace_id: str, created_at: str) -> None:
    with database.session() as conn:
        conn.execute(
            "INSERT INTO traces (id, question, status, trace_json, created_at)"
            " VALUES (?, 'q', 'succeeded', '{}', ?)",
            (trace_id, created_at),
        )


def _insert_cache(database: Database, key: str, created_at: str) -> None:
    with database.session() as conn:
        conn.execute(
            "INSERT INTO llm_cache (key, model, response, created_at) VALUES (?, 'm', 'r', ?)",
            (key, created_at),
        )


def test_prune_removes_only_old_rows(database: Database) -> None:
    now = datetime(2026, 12, 14, tzinfo=UTC)
    old = (now - timedelta(days=60)).isoformat()
    recent = (now - timedelta(days=1)).isoformat()
    _insert_trace(database, "trc_old", old)
    _insert_trace(database, "trc_new", recent)
    _insert_cache(database, "old", old)
    _insert_cache(database, "new", recent)

    result = prune(database, traces_days=30, cache_days=30, now=now)

    assert result.traces == 1
    assert result.cache_entries == 1
    with database.session() as conn:
        traces = {row["id"] for row in conn.execute("SELECT id FROM traces")}
        cache = {row["key"] for row in conn.execute("SELECT key FROM llm_cache")}
    assert traces == {"trc_new"}
    assert cache == {"new"}


def test_prune_requires_a_window(database: Database) -> None:
    with pytest.raises(ValueError):
        prune(database)


def test_prune_one_dimension_only(database: Database) -> None:
    now = datetime(2026, 12, 14, tzinfo=UTC)
    old = (now - timedelta(days=60)).isoformat()
    _insert_trace(database, "trc_old", old)
    _insert_cache(database, "old", old)

    result = prune(database, traces_days=30, now=now)

    assert result.traces == 1
    assert result.cache_entries == 0
    with database.session() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM llm_cache").fetchone()["n"] == 1
