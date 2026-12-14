"""Tests for answer-level evaluation and selective risk."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.answer import ABSTENTION_MESSAGE, AnswerResult
from evidencelens.evaluate import EvalDataset, EvalQuestion, EvidenceLabel, evaluate_answers
from evidencelens.evaluate.answers import AnswerJudge, JudgeVerdict
from evidencelens.generate.context import Evidence
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.models.trace import TraceStatus
from evidencelens.store.database import Database
from evidencelens.verify import Claim, ClaimAssessment, SupportTier, Verdict, VerificationReport
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = ["retrieval", "fusion", "evidence", "signals", "verification"]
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
    def __init__(self, verdicts: dict[str, JudgeVerdict]) -> None:
        self._verdicts = verdicts

    def score(self, question: EvalQuestion, answer: str, *, abstained: bool) -> JudgeVerdict:
        return self._verdicts.get(question.id, JudgeVerdict(0))


class StubAnswerer:
    def __init__(self, results: dict[str, AnswerResult]) -> None:
        self._results = results

    def answer(self, question: str, *, top_k: int = 8) -> AnswerResult:
        return self._results[question]


def _verification(tier: SupportTier) -> VerificationReport:
    return VerificationReport(
        assessments=(ClaimAssessment(Claim("claim", ("E1",)), Verdict.SUPPORTED, 0.9),),
        support_ratio=1.0,
        support_tier=tier,
        conflicts=(),
        attribution_errors=(),
        abstain=False,
    )


def _answered(unit_id: str, tier: SupportTier = SupportTier.HIGH) -> AnswerResult:
    return AnswerResult(
        answer="Retrieval fusion combines signals [E1].",
        trace_id="trc_test",
        status=TraceStatus.SUCCEEDED,
        evidence=(
            Evidence(
                id="E1",
                unit_id=unit_id,
                text="Retrieval fusion combines signals.",
                breadcrumb="Retrieval",
                page_start=None,
                page_end=None,
                score=1.0,
            ),
        ),
        citations=("E1",),
        verification=_verification(tier),
    )


def _abstained() -> AnswerResult:
    return AnswerResult(
        answer=ABSTENTION_MESSAGE,
        trace_id="trc_test",
        status=TraceStatus.ABSTAINED,
        evidence=(),
        citations=(),
    )


def _dataset() -> EvalDataset:
    return EvalDataset(
        name="answers",
        questions=(
            EvalQuestion(
                id="q1",
                question="What does retrieval fusion combine?",
                expected_evidence=(EvidenceLabel(quote="Retrieval fusion combines signals"),),
            ),
            EvalQuestion(
                id="q2",
                question="What is the airspeed of an unladen swallow?",
                answerable=False,
            ),
        ),
    )


def test_answered_and_correct_abstention(database: Database) -> None:
    resolved = database
    with resolved.session() as conn:
        gold_unit = conn.execute("SELECT id FROM units LIMIT 1").fetchone()["id"]

    dataset = _dataset()
    answerer = StubAnswerer(
        {
            dataset.questions[0].question: _answered(gold_unit),
            dataset.questions[1].question: _abstained(),
        }
    )
    judge = FixedJudge({"q1": JudgeVerdict(3, "correct")})

    report = evaluate_answers(database, dataset, answerer, judge)

    assert report.mean_correctness == 3.0
    assert report.citation_precision == 1.0
    assert report.citation_recall == 1.0
    assert report.citation_f1 == 1.0
    assert report.abstention_precision == 1.0
    assert report.abstention_recall == 1.0
    assert report.coverage == 0.5
    assert report.risk == 0.0
    assert report.aurc == 0.0
    assert report.tier_risk["high"] == (0.5, 0.0)


def test_false_abstention_and_confident_error(database: Database) -> None:
    dataset = _dataset()
    answerer = StubAnswerer(
        {
            dataset.questions[0].question: _abstained(),
            dataset.questions[1].question: _answered("unit_x", SupportTier.LOW),
        }
    )
    judge = FixedJudge({"q1": JudgeVerdict(0, "no answer"), "q2": JudgeVerdict(0, "wrong")})

    report = evaluate_answers(database, dataset, answerer, judge)

    assert report.abstention_precision == 0.0
    assert report.abstention_recall == 0.0
    assert report.coverage == 0.5
    assert report.risk == 1.0
    assert report.aurc == 0.5


def test_abstention_metrics_are_not_applicable_without_unanswerable_questions(
    database: Database,
) -> None:
    with database.session() as conn:
        gold_unit = conn.execute("SELECT id FROM units LIMIT 1").fetchone()["id"]

    dataset = EvalDataset(
        name="answerable-only",
        questions=(
            EvalQuestion(
                id="q1",
                question="What does retrieval fusion combine?",
                expected_evidence=(EvidenceLabel(quote="Retrieval fusion combines signals"),),
            ),
        ),
    )
    answerer = StubAnswerer({dataset.questions[0].question: _answered(gold_unit)})
    judge = FixedJudge({"q1": JudgeVerdict(3, "correct")})

    report = evaluate_answers(database, dataset, answerer, judge)

    assert report.abstention_precision is None
    assert report.abstention_recall is None
    assert "n/a" in report.to_markdown()
