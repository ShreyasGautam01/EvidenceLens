"""Tests for lexical and dense unit search."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.index.indexer import Indexer
from evidencelens.index.search import search_dense, search_lexical
from evidencelens.ingest.service import Ingestor
from evidencelens.retrieve import HybridRetriever
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder, KeywordReranker

VOCABULARY = [
    "retrieval",
    "lexical",
    "dense",
    "reranking",
    "evidence",
    "hybrid",
    "signals",
    "precision",
    "vectors",
    "search",
]

DOCUMENT = """# Retrieval

Hybrid retrieval fuses lexical and dense signals.

## Reranking

Reranking improves precision of retrieved evidence.

## Vectors

Dense vectors enable semantic search.
"""


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "paper.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=64).index_document(
        ingested.document_id
    )
    return database


def test_lexical_search_finds_term(database: Database) -> None:
    hits = search_lexical(database, "reranking", limit=3)
    assert hits
    assert "reranking" in hits[0].text.lower()


def test_lexical_search_handles_special_characters(database: Database) -> None:
    hits = search_lexical(database, "what is (retrieval)?", limit=3)
    assert hits
    assert all(hit.unit_id for hit in hits)


def test_lexical_search_with_no_terms_returns_empty(database: Database) -> None:
    assert search_lexical(database, "?!", limit=3) == []


def test_dense_search_ranks_matching_chunk_first(database: Database) -> None:
    hits = search_dense(
        database, BagOfWordsEmbedder(VOCABULARY), "dense vectors semantic search", limit=3
    )
    assert hits
    assert "dense vectors" in hits[0].text.lower()


def test_dense_search_without_embeddings_returns_empty(tmp_path: Path) -> None:
    database = Database(tmp_path / "empty" / "evidencelens.db")
    database.initialize()
    hits = search_dense(database, BagOfWordsEmbedder(VOCABULARY), "retrieval", limit=3)
    assert hits == []


def test_hits_carry_exact_spans(database: Database) -> None:
    hits = search_lexical(database, "precision", limit=1)
    assert hits
    with database.session() as conn:
        document = conn.execute(
            "SELECT content FROM documents WHERE id = ?", (hits[0].document_id,)
        ).fetchone()
    assert document["content"][hits[0].char_start : hits[0].char_end] == hits[0].text


def test_lexical_search_handles_non_latin_terms(tmp_path: Path) -> None:
    database = Database(tmp_path / "unicode" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "unicode.md"
    source.write_text(
        "# Note\n\nمرحبا بالعالم and café\n",  # noqa: RUF001 - intentional non-Latin text
        encoding="utf-8",
    )
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, None, target_tokens=32).index_document(ingested.document_id)

    assert search_lexical(database, "مرحبا", limit=5)
    assert search_lexical(database, "café", limit=5)


def test_lexical_search_matches_cjk_prefix(tmp_path: Path) -> None:
    database = Database(tmp_path / "cjk" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "cjk.md"
    source.write_text("# 标题\n\n中文检索测试。\n", encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, None, target_tokens=32).index_document(ingested.document_id)

    assert search_lexical(database, "中文检索", limit=5)


def test_lexical_search_matches_cjk_mid_run(tmp_path: Path) -> None:
    database = Database(tmp_path / "cjk" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "cjk.md"
    source.write_text(
        "# 标题\n\n本文档讨论了研究结果。关于主题07的方法，我们进一步分析了实验结果。\n",  # noqa: RUF001
        encoding="utf-8",
    )
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, None, target_tokens=32).index_document(ingested.document_id)

    # "主题07" sits in the middle of the unicode61 token "关于主题07的方法".
    assert search_lexical(database, "主题07", limit=5)
    # A two-character CJK term cannot use the trigram index; documented limit.
    assert search_lexical(database, "主题", limit=5) == []


def test_reranker_receives_breadcrumb_context(database: Database) -> None:
    reranker = KeywordReranker()
    retriever = HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY), reranker)
    retriever.retrieve("dense vectors", limit=3)
    assert reranker.calls
    _, documents = reranker.calls[0]
    assert any(document.startswith("Retrieval > Vectors\n") for document in documents)


def test_reranker_can_receive_text_only(database: Database) -> None:
    reranker = KeywordReranker()
    retriever = HybridRetriever(
        database,
        BagOfWordsEmbedder(VOCABULARY),
        reranker,
        rerank_include_breadcrumb=False,
    )
    retriever.retrieve("dense vectors", limit=3)
    _, documents = reranker.calls[0]
    assert all(not document.startswith("Retrieval >") for document in documents)
