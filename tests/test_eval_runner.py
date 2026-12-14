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
        for value in (
            result.recall,
            result.precision,
            result.ndcg,
            result.mrr,
            result.diversity,
            result.source_coverage,
        ):
            assert 0.0 <= value <= 1.0
        assert len(result.questions) == 2
        assert result.evaluated == 2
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


# Six near-identical paragraphs plus one distinct but still relevant passage:
# plain top-k is all redundancy, so MMR must change the selection.
REDUNDANT_DOCUMENT = (
    "# Retrieval\n\n"
    + "\n\n".join("Retrieval retrieval retrieval combines signals." for _ in range(6))
    + "\n\n## Distinct\n\n"
    "Retrieval is one input; verification checks evidence before answering.\n"
)


def test_mmr_changes_selection_and_increases_diversity(tmp_path: Path) -> None:
    database = Database(tmp_path / "redundant" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "redundant.md"
    source.write_text(REDUNDANT_DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=16).index_document(
        ingested.document_id
    )

    dataset = EvalDataset(
        name="redundant",
        questions=(
            EvalQuestion(id="q1", question="retrieval evidence", expected_phrases=["retrieval"]),
        ),
    )
    report = run_ablation(
        database,
        dataset,
        BagOfWordsEmbedder(VOCABULARY),
        configs=(
            RetrievalConfig("rerank", mode="hybrid", rerank=True),
            RetrievalConfig("rerank+mmr", mode="hybrid", rerank=True, mmr=True),
        ),
        reranker=KeywordReranker(),
        k=3,
    )
    plain, with_mmr = report.results
    assert plain.questions[0].retrieved != with_mmr.questions[0].retrieved
    assert with_mmr.questions[0].diversity > plain.questions[0].diversity


def test_unanswerable_only_dataset_reports_no_evaluation(database: Database) -> None:
    dataset = EvalDataset(
        name="unanswerable",
        questions=(EvalQuestion(id="q1", question="no such thing?", answerable=False),),
    )
    report = run_ablation(
        database,
        dataset,
        BagOfWordsEmbedder(VOCABULARY),
        configs=(RetrievalConfig("lexical", mode="lexical"),),
    )
    result = report.results[0]
    assert result.evaluated == 0
    assert result.questions == ()
    assert "n/a" in report.to_markdown()
