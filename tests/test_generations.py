"""Tests for embedding index generations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evidencelens.errors import IndexingError, RetrievalError
from evidencelens.index.generations import active_generation, collect_garbage
from evidencelens.index.indexer import Indexer
from evidencelens.index.search import search_dense, search_lexical
from evidencelens.ingest.service import Ingestor
from evidencelens.store.database import Database
from evidencelens.store.migrations import MIGRATIONS, apply_migrations
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = ["retrieval", "fusion", "evidence", "signals"]
DOCUMENT = "# Retrieval\n\nRetrieval fusion combines signals.\n"


class AlternateEmbedder(BagOfWordsEmbedder):
    @property
    def model_name(self) -> str:
        return "test/alternate"


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def _ingest(database: Database, text: str = DOCUMENT, name: str = "doc.md"):
    source = database.path.parent / name
    source.write_text(text, encoding="utf-8")
    return Ingestor(database).ingest_path(source)


def test_first_index_creates_active_generation(database: Database) -> None:
    ingested = _ingest(database)
    result = Indexer(database, BagOfWordsEmbedder(VOCABULARY)).index_document(ingested.document_id)
    assert result.generation_id is not None
    with database.session() as conn:
        generation = active_generation(conn)
    assert generation is not None
    assert generation.id == result.generation_id


def test_changed_model_requires_rebuild(database: Database) -> None:
    ingested = _ingest(database)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY)).index_document(ingested.document_id)
    with pytest.raises(IndexingError):
        Indexer(database, AlternateEmbedder(VOCABULARY)).index_document(ingested.document_id)


def test_dense_search_rejects_mismatched_query_model(database: Database) -> None:
    ingested = _ingest(database)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY)).index_document(ingested.document_id)
    with pytest.raises(RetrievalError):
        search_dense(database, AlternateEmbedder(VOCABULARY), "retrieval")


def test_rebuild_switches_generation(database: Database) -> None:
    ingested = _ingest(database)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY)).index_document(ingested.document_id)

    alternate = AlternateEmbedder(VOCABULARY)
    results = Indexer(database, alternate).index_all(rebuild=True)

    assert results
    with database.session() as conn:
        generation = active_generation(conn)
        count = conn.execute("SELECT COUNT(*) AS n FROM units").fetchone()
    assert generation is not None
    assert generation.config_hash == alternate.config.config_hash()
    assert count["n"] == results[0].units
    assert search_dense(database, alternate, "retrieval")


def test_failed_rebuild_keeps_previous_generation_active(database: Database) -> None:
    ingested = _ingest(database)
    first_embedder = BagOfWordsEmbedder(VOCABULARY)
    Indexer(database, first_embedder).index_document(ingested.document_id)
    with database.session() as conn:
        before = active_generation(conn)
    assert before is not None

    class FailingEmbedder(AlternateEmbedder):
        def embed(self, texts):
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError):
        Indexer(database, FailingEmbedder(VOCABULARY)).index_all(rebuild=True)

    with database.session() as conn:
        after = active_generation(conn)
    assert after is not None
    assert after.id == before.id
    assert search_dense(database, first_embedder, "retrieval")


def test_legacy_generation_requires_rebuild(tmp_path: Path) -> None:
    database = Database(tmp_path / "legacy" / "evidencelens.db")
    database.path.parent.mkdir(parents=True)
    with database.session() as conn:
        apply_migrations(conn, MIGRATIONS[:3])
        conn.execute(
            "INSERT INTO collections (id, name, created_at) VALUES ('c1', 'default', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO documents (id, collection_id, source_uri, format, content_hash,"
            " ingested_at, content) VALUES ('d1', 'c1', 'file:///a.md', 'markdown',"
            " 'h1', '2026-01-01', '# R\n\ntext')"
        )
        conn.execute(
            "INSERT INTO units (id, document_id, ordinal, text, breadcrumb, char_start,"
            " char_end, embedding, embedding_model, created_at)"
            " VALUES ('u1', 'd1', 0, 'text', 'R', 0, 4, ?, 'test/bag-of-words', '2026-01-01')",
            (np.asarray([1.0], dtype=np.float32).tobytes(),),
        )

    with database.session() as conn:
        apply_migrations(conn)
        generation = active_generation(conn)
    assert generation is not None
    assert generation.config_hash == "legacy"

    with pytest.raises(RetrievalError):
        search_dense(database, BagOfWordsEmbedder(VOCABULARY), "text")


def test_lexical_only_units_stay_searchable_after_embedding_one_document(
    database: Database,
) -> None:
    first = _ingest(database, "# Alpha\n\nalpha retrieval text\n", "alpha.md")
    second = _ingest(database, "# Beta\n\nbeta fusion text\n", "beta.md")
    Indexer(database, None, target_tokens=16).index_document(first.document_id)
    Indexer(database, None, target_tokens=16).index_document(second.document_id)

    # Indexing a single document with embeddings creates a generation; units
    # from the lexical-only index must not disappear from lexical search.
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=16).index_document(
        first.document_id
    )

    assert search_lexical(database, "alpha", 5)
    assert search_lexical(database, "beta", 5)


def test_collect_garbage_removes_inactive_units_and_artifacts(database: Database) -> None:
    ingested = _ingest(database)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY)).index_document(ingested.document_id)
    with database.session() as conn:
        first = active_generation(conn)
    assert first is not None

    stale_dir = database.index_dir / first.id
    stale_dir.mkdir(parents=True)
    (stale_dir / "stale.bin").write_text("x", encoding="utf-8")

    Indexer(database, AlternateEmbedder(VOCABULARY)).index_all(rebuild=True)

    # Re-create an orphan unit in the old generation to exercise unit cleanup.
    with database.session() as conn:
        document_id = conn.execute("SELECT id FROM documents LIMIT 1").fetchone()["id"]
        conn.execute(
            "INSERT INTO units (id, document_id, ordinal, text, breadcrumb,"
            " char_start, char_end, created_at, generation_id)"
            " VALUES ('orphan_unit', ?, 999, 'orphan', 'Doc', 0, 5, '2026-01-01', ?)",
            (document_id, first.id),
        )

    result = collect_garbage(database)

    assert result.removed_units == 1
    assert result.removed_artifacts == 1
    assert not stale_dir.exists()
