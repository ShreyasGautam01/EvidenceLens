"""End-to-end ingestion against a temporary database."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.errors import IngestionError
from evidencelens.ingest.service import Ingestor
from evidencelens.store.database import Database


def _database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def test_ingest_persists_document_and_sections(tmp_path: Path) -> None:
    source = tmp_path / "paper.md"
    source.write_text("# Title\n\nHello world.\n\n## Sub\n\nMore.\n", encoding="utf-8")
    database = _database(tmp_path)

    result = Ingestor(database).ingest_path(source)

    assert not result.skipped
    assert result.sections >= 3
    with database.session() as conn:
        document = conn.execute(
            "SELECT * FROM documents WHERE id = ?", (result.document_id,)
        ).fetchone()
        assert document is not None
        assert document["title"] == "Title"
        assert document["content"].startswith("Title")
        sections = conn.execute(
            "SELECT * FROM sections WHERE document_id = ?", (result.document_id,)
        ).fetchall()
    assert len(sections) == result.sections
    content_length = len(document["content"])
    for section in sections:
        assert 0 <= section["char_start"] <= section["char_end"] <= content_length


def test_reingest_unchanged_is_skipped(tmp_path: Path) -> None:
    source = tmp_path / "paper.md"
    source.write_text("# Title\n\nBody.\n", encoding="utf-8")
    database = _database(tmp_path)
    ingestor = Ingestor(database)

    first = ingestor.ingest_path(source)
    second = ingestor.ingest_path(source)

    assert second.skipped
    assert second.document_id == first.document_id
    with database.session() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()
    assert count["n"] == 1


def test_changed_source_replaces_previous_version(tmp_path: Path) -> None:
    source = tmp_path / "paper.md"
    source.write_text("# Title\n\nOriginal body.\n", encoding="utf-8")
    database = _database(tmp_path)
    ingestor = Ingestor(database)
    first = ingestor.ingest_path(source)

    source.write_text("# Title\n\nChanged body.\n", encoding="utf-8")
    second = ingestor.ingest_path(source)

    assert second.document_id != first.document_id
    with database.session() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()
        old = conn.execute("SELECT id FROM documents WHERE id = ?", (first.document_id,)).fetchone()
    assert count["n"] == 1
    assert old is None


def test_unsupported_format_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "notes.xyz"
    source.write_text("content", encoding="utf-8")
    database = _database(tmp_path)
    with pytest.raises(IngestionError):
        Ingestor(database).ingest_path(source)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    database = _database(tmp_path)
    with pytest.raises(IngestionError):
        Ingestor(database).ingest_path(tmp_path / "absent.md")


def test_size_limit_is_enforced(tmp_path: Path) -> None:
    source = tmp_path / "paper.md"
    source.write_text("# Title\n\nSome content.\n", encoding="utf-8")
    with pytest.raises(IngestionError, match="file too large"):
        Ingestor(_database(tmp_path)).ingest_path(source, max_bytes=4)


def test_empty_document_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "empty.md"
    source.write_text("   \n\n\t\n", encoding="utf-8")
    with pytest.raises(IngestionError, match="no extractable text"):
        Ingestor(_database(tmp_path)).ingest_path(source)


def test_ingest_persists_blocks_and_page_map(tmp_path: Path) -> None:
    source = tmp_path / "paper.md"
    source.write_text("# Title\n\nBody paragraph.\n\n## Sub\n\nMore.\n", encoding="utf-8")
    database = _database(tmp_path)

    result = Ingestor(database).ingest_path(source)

    assert result.blocks > 0
    with database.session() as conn:
        document = conn.execute(
            "SELECT page_map_json FROM documents WHERE id = ?", (result.document_id,)
        ).fetchone()
        blocks = conn.execute(
            "SELECT COUNT(*) AS n FROM blocks WHERE document_id = ?", (result.document_id,)
        ).fetchone()
    assert document["page_map_json"] == "[]"
    assert blocks["n"] == result.blocks
