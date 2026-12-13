"""Tests for the ablation runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.evaluate import (
    EvalDataset,
    EvalQuestion,
    RetrievalConfig,
    run_ablation,
)
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder, KeywordReranker

VOCABULARY = [
    "retrieval",
    "lexical",
    "dense",
    "hybrid",
    "signals",
    "reciprocal",
    "rank",
    "fusion",
    "cross",
    "encoder",
    "reranks",
    "candidates",
]

DOCUMENT = """# Retrieval

Hybrid retrieval fuses lexical and dense signals with Reciprocal Rank Fusion.

## Reranking

A cross encoder reranks candidates.
"""


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "doc.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=32).index_document(
        ingested.document_id
    )
    return database


def _dataset() -> EvalDataset:
    return EvalDataset(
        name="mini",
        questions=(
            EvalQuestion(
                id="q1",
                question="How are rankings fused?",
                expected_phrases=["Reciprocal Rank Fusion"],
            ),
            EvalQuestion(
                id="q2",
                question="What reranks candidates?",
                expected_phrases=["cross encoder"],
            ),
        ),
    )


def test_report_structure_and_metric_ranges(database: Database) -> None:
    report = run_ablation(
        database,
        _dataset(),
        BagOfWordsEmbedder(VOCABULARY),
        configs=(
            RetrievalConfig("lexical", mode="lexical"),
            RetrievalConfig("dense", mode="dense"),
            RetrievalConfig("hybrid", mode="hybrid"),
        ),
        reranker=KeywordReranker(),
        k=5,
    )
    assert report.dataset_name == "mini"
    assert len(report.results) == 3
    for result in report.results:
        assert 0.0 <= result.recall <= 1.0
        assert 0.0 <= result.ndcg <= 1.0
        assert 0.0 <= result.mrr <= 1.0
        assert len(result.questions) == 2
    assert "| config |" in report.to_markdown()
    assert '"results"' in report.to_json()


def test_rerank_config_requires_reranker(database: Database) -> None:
    with pytest.raises(ValueError):
        run_ablation(
            database,
            _dataset(),
            BagOfWordsEmbedder(VOCABULARY),
            configs=(RetrievalConfig("h+r", rerank=True),),
        )


def test_metrics_are_deterministic(database: Database) -> None:
    configs = (RetrievalConfig("hybrid", mode="hybrid"),)
    first = run_ablation(database, _dataset(), BagOfWordsEmbedder(VOCABULARY), configs=configs, k=5)
    second = run_ablation(
        database, _dataset(), BagOfWordsEmbedder(VOCABULARY), configs=configs, k=5
    )
    assert [(r.recall, r.ndcg, r.mrr) for r in first.results] == [
        (r.recall, r.ndcg, r.mrr) for r in second.results
    ]
    assert first.dataset_hash == second.dataset_hash
