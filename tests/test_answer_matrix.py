"""Tests for the answer-evaluation matrix."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.answer import AnswerResult
from evidencelens.evaluate import (
    AnswerConfig,
    EvalDataset,
    EvalQuestion,
    EvidenceLabel,
    evaluate_answer_matrix,
)
from evidencelens.evaluate.answers import AnswerJudge, JudgeVerdict
from evidencelens.generate.context import Evidence
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.models.trace import TraceStatus
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = ["retrieval", "fusion", "evidence", "signals"]
DOCUMENT = "# Retrieval\n\nRetrieval fusion combines signals with evidence.\n"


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


class FixedJudge(AnswerJudge):
    def score(self, question: EvalQuestion, answer: str, *, abstained: bool) -> JudgeVerdict:
        return JudgeVerdict(0 if abstained else 3, "fixed")


class StubAnswerer:
    def __init__(self, result: AnswerResult) -> None:
        self._result = result

    def answer(self, question: str, *, top_k: int = 8) -> AnswerResult:
        return self._result


def _dataset() -> EvalDataset:
    return EvalDataset(
        name="matrix",
        questions=(
            EvalQuestion(
                id="q1",
                question="What combines signals?",
                expected_evidence=(EvidenceLabel(quote="Retrieval fusion combines signals"),),
            ),
        ),
    )


def _answered(database: Database) -> AnswerResult:
    with database.session() as conn:
        unit = conn.execute("SELECT id FROM units LIMIT 1").fetchone()["id"]
    return AnswerResult(
        answer="Retrieval fusion combines signals [E1].",
        trace_id="trc_test",
        status=TraceStatus.SUCCEEDED,
        evidence=(
            Evidence(
                id="E1",
                unit_id=unit,
                text="Retrieval fusion combines signals.",
                breadcrumb="Retrieval",
                page_start=None,
                page_end=None,
                score=1.0,
            ),
        ),
        citations=("E1",),
    )


def _abstained() -> AnswerResult:
    return AnswerResult(
        answer="insufficient",
        trace_id="trc_test",
        status=TraceStatus.ABSTAINED,
        evidence=(),
        citations=(),
    )


def test_matrix_runs_each_config(database: Database) -> None:
    answered = _answered(database)
    configs = (AnswerConfig("good"), AnswerConfig("cautious"))

    def factory(config: AnswerConfig) -> StubAnswerer:
        return StubAnswerer(answered if config.name == "good" else _abstained())

    report = evaluate_answer_matrix(
        database,
        _dataset(),
        factory,
        FixedJudge(),
        configs=configs,
        llm_model="test/llm",
        judge_model="test/judge",
    )

    assert [result.config.name for result in report.results] == ["good", "cautious"]
    assert report.results[0].report.coverage == 1.0
    assert report.results[1].report.coverage == 0.0

    markdown = report.to_markdown()
    assert "good" in markdown
    assert "cautious" in markdown
    assert "test/llm" in markdown
    assert "test/judge" in markdown
