"""Tests for selective neighbor expansion."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.retrieve.expansion import expand_context
from evidencelens.retrieve.fusion import RetrievedUnit
from evidencelens.store.database import Database


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    with database.session() as conn:
        conn.execute(
            "INSERT INTO collections (id, name, created_at) VALUES ('c1', 'default', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO documents (id, collection_id, source_uri, format,"
            " content_hash, ingested_at)"
            " VALUES ('d1', 'c1', 'file:///a.md', 'markdown', 'h', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO sections (id, document_id, ordinal, level, path,"
            " char_start, char_end) VALUES ('s1', 'd1', 0, 1, 'Doc', 0, 100)"
        )
        for ordinal, text in enumerate(
            ["alpha topic", "retrieval fusion details", "unrelated gamma"]
        ):
            conn.execute(
                "INSERT INTO units (id, document_id, section_id, ordinal, text,"
                " breadcrumb, char_start, char_end, created_at)"
                " VALUES (?, 'd1', 's1', ?, ?, 'Doc', ?, ?, '2026-01-01')",
                (f"u{ordinal}", ordinal, text, ordinal * 10, ordinal * 10 + len(text)),
            )
    return database


def _unit(unit_id: str = "u0", text: str = "alpha topic") -> RetrievedUnit:
    return RetrievedUnit(
        unit_id=unit_id,
        document_id="d1",
        text=text,
        breadcrumb="Doc",
        char_start=0,
        char_end=11,
        page_start=None,
        page_end=None,
        fused_score=1.0,
        ranks={},
    )


def test_expands_adjacent_relevant_neighbor(database: Database) -> None:
    result = expand_context(database, [_unit()], "retrieval fusion", max_expansions=1)
    assert result.expanded == ("u1",)
    assert [unit.unit_id for unit in result.units] == ["u0", "u1"]
    assert result.units[1].expanded_from == "u0"


def test_does_not_expand_irrelevant_neighbor(database: Database) -> None:
    result = expand_context(database, [_unit()], "nothing matches", max_expansions=1)
    assert result.expanded == ()
    assert len(result.units) == 1


def test_budget_limits_expansions(database: Database) -> None:
    result = expand_context(
        database, [_unit()], "retrieval fusion", max_expansions=2, budget_tokens=1
    )
    assert result.expanded == ()


def test_already_selected_units_are_not_duplicated(database: Database) -> None:
    result = expand_context(
        database,
        [_unit(), _unit("u1", "retrieval fusion details")],
        "retrieval fusion",
        max_expansions=1,
    )
    assert result.expanded == ()
