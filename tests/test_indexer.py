"""Tests for the indexing service."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.errors import IndexingError
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor, IngestResult
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = [
    "retrieval",
    "lexical",
    "dense",
    "reranking",
    "evidence",
    "hybrid",
    "signals",
    "precision",
]

DOCUMENT = """# Retrieval

Hybrid retrieval fuses lexical and dense signals.

## Reranking

Reranking improves precision of retrieved evidence.
"""


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def _ingest(database: Database, text: str = DOCUMENT) -> IngestResult:
    source = database.path.parent / "paper.md"
    source.write_text(text, encoding="utf-8")
    return Ingestor(database).ingest_path(source)


def _embedder() -> BagOfWordsEmbedder:
    return BagOfWordsEmbedder(VOCABULARY)


def test_index_creates_units_with_embeddings(database: Database) -> None:
    ingested = _ingest(database)
    result = Indexer(database, _embedder(), target_tokens=64).index_document(ingested.document_id)
    assert result.units > 0
    assert result.embedded == result.units
    assert result.reused == 0
    with database.session() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM units WHERE embedding IS NOT NULL").fetchone()
    assert row["n"] == result.units


def test_reindex_reuses_embeddings(database: Database) -> None:
    ingested = _ingest(database)
    first = Indexer(database, _embedder(), target_tokens=64).index_document(ingested.document_id)
    second = Indexer(database, _embedder(), target_tokens=64).index_document(ingested.document_id)
    assert second.embedded == 0
    assert second.reused == first.units
    assert second.units == first.units


def test_index_without_embedder_leaves_vectors_null(database: Database) -> None:
    ingested = _ingest(database)
    result = Indexer(database, None, target_tokens=64).index_document(ingested.document_id)
    assert result.embedded == 0
    with database.session() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM units WHERE embedding IS NULL").fetchone()
    assert row["n"] == result.units


def test_changed_document_replaces_units(database: Database) -> None:
    ingested = _ingest(database)
    indexer = Indexer(database, _embedder(), target_tokens=64)
    indexer.index_document(ingested.document_id)

    changed = _ingest(database, "# Retrieval\n\nCompletely different content.\n")
    assert changed.document_id != ingested.document_id
    indexer.index_document(changed.document_id)

    with database.session() as conn:
        old_units = conn.execute(
            "SELECT COUNT(*) AS n FROM units WHERE document_id = ?", (ingested.document_id,)
        ).fetchone()
        new_units = conn.execute(
            "SELECT COUNT(*) AS n FROM units WHERE document_id = ?", (changed.document_id,)
        ).fetchone()
    assert old_units["n"] == 0
    assert new_units["n"] > 0


def test_missing_document_raises(database: Database) -> None:
    with pytest.raises(IndexingError):
        Indexer(database).index_document("doc_missing")


def test_wrong_vector_count_is_rejected(database: Database) -> None:
    ingested = _ingest(database)

    class BrokenEmbedder(BagOfWordsEmbedder):
        def embed(self, texts):
            return super().embed(texts)[:-1] if len(texts) > 1 else []

    with pytest.raises(IndexingError):
        Indexer(database, BrokenEmbedder(VOCABULARY), target_tokens=64).index_document(
            ingested.document_id
        )
