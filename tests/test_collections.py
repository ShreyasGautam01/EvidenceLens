"""Tests for collection-scoped retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.index.indexer import Indexer
from evidencelens.index.search import search_dense, search_lexical
from evidencelens.ingest.service import Ingestor
from evidencelens.store.collections import lookup_collection_id
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = ["shared", "retrieval", "term", "alpha", "beta", "evidence"]

DOC_ALPHA = "# Alpha\n\nShared retrieval term about alpha evidence.\n"
DOC_BETA = "# Beta\n\nShared retrieval term about beta evidence.\n"


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def _ingest(database: Database, name: str, collection: str) -> str:
    source = database.path.parent / f"{name}.md"
    source.write_text(DOC_ALPHA if name == "alpha" else DOC_BETA, encoding="utf-8")
    return Ingestor(database, collection=collection).ingest_path(source).document_id


def test_collection_filter_isolates_lexical_and_dense(database: Database) -> None:
    alpha_doc = _ingest(database, "alpha", "alpha")
    _ingest(database, "beta", "beta")
    embedder = BagOfWordsEmbedder(VOCABULARY)
    Indexer(database, embedder, target_tokens=32).index_all()

    with database.session() as conn:
        alpha_id = lookup_collection_id(conn, "alpha")
        beta_id = lookup_collection_id(conn, "beta")
    assert alpha_id is not None and beta_id is not None

    lexical = search_lexical(database, "shared retrieval", limit=10, collection_id=alpha_id)
    assert lexical
    assert {hit.document_id for hit in lexical} == {alpha_doc}

    dense = search_dense(database, embedder, "shared retrieval", limit=10, collection_id=alpha_id)
    assert dense
    assert {hit.document_id for hit in dense} == {alpha_doc}

    unfiltered = search_lexical(database, "shared retrieval", limit=10)
    assert len({hit.document_id for hit in unfiltered}) == 2


def test_unknown_collection_has_no_id(database: Database) -> None:
    with database.session() as conn:
        assert lookup_collection_id(conn, "missing") is None
