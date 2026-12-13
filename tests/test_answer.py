"""Tests for the answer orchestration service."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.answer import AnswerService
from evidencelens.errors import GenerationError
from evidencelens.generate.llm import Message
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.retrieve import HybridRetriever
from evidencelens.store.database import Database
from evidencelens.tracing import load_trace
from tests.fakes import BagOfWordsEmbedder, KeywordReranker, ScriptedLLM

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
    source = tmp_path / "paper.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=64).index_document(
        ingested.document_id
    )
    return database


def _service(database: Database, llm: ScriptedLLM) -> AnswerService:
    retriever = HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY), KeywordReranker())
    return AnswerService(database, retriever, llm, context_budget_tokens=1000)


def test_answers_with_citations_and_full_trace(database: Database) -> None:
    llm = ScriptedLLM(["Hybrid retrieval fuses signals [E1]."])
    result = _service(database, llm).answer("What does hybrid retrieval do?", top_k=4)

    assert result.status.value == "succeeded"
    assert result.citations == ("E1",)
    assert result.evidence
    assert len(llm.calls) == 1

    trace = load_trace(database, result.trace_id)
    assert trace is not None
    assert [stage.name for stage in trace.stages] == [
        "plan",
        "retrieval",
        "context",
        "generation",
        "citation_check",
    ]
    assert trace.answer == "Hybrid retrieval fuses signals [E1]."


def test_comparative_question_searches_both_topics(database: Database) -> None:
    llm = ScriptedLLM(
        ["Hybrid retrieval fuses signals [E1], while reranking improves precision [E2]."]
    )
    result = _service(database, llm).answer("compare hybrid retrieval and reranking", top_k=4)

    assert result.status.value == "succeeded"
    trace = load_trace(database, result.trace_id)
    assert trace is not None
    plan = trace.stages[0]
    assert plan.data["type"] == "comparative"
    assert plan.data["sub_queries"] == ["hybrid retrieval", "reranking"]
    retrieval = trace.stages[1]
    assert len(retrieval.data["sub_queries"]) == 2
    assert retrieval.data["mmr"] is True


def test_abstains_without_evidence_and_skips_llm(tmp_path: Path) -> None:
    database = Database(tmp_path / "empty" / "evidencelens.db")
    database.initialize()
    llm = ScriptedLLM([])
    retriever = HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY))

    result = AnswerService(database, retriever, llm).answer("anything")

    assert result.status.value == "abstained"
    assert llm.calls == []


def test_llm_failure_records_failed_trace(database: Database) -> None:
    class FailingLLM:
        @property
        def model_name(self) -> str:
            return "test/fail"

        def complete(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            max_tokens: int = 1024,
        ) -> str:
            raise GenerationError("boom")

    service = AnswerService(
        database,
        HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY)),
        FailingLLM(),
    )
    with pytest.raises(GenerationError):
        service.answer("What is hybrid retrieval?")

    with database.session() as conn:
        statuses = [row["status"] for row in conn.execute("SELECT status FROM traces")]
    assert statuses == ["failed"]
