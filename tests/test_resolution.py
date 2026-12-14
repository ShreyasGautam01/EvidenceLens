"""Tests for resolving dataset labels onto index units."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.errors import EvaluationError
from evidencelens.evaluate.dataset import EvalDataset, EvalQuestion, EvidenceLabel
from evidencelens.evaluate.resolution import resolve_question, validate_dataset_against_corpus
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = ["retrieval", "fusion", "evidence", "verification", "claims", "signals"]
DOCUMENT = (
    "# Retrieval\n\nRetrieval fusion combines signals.\n\n"
    "## Verification\n\nEvidence verification checks claims.\n"
)


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "paper.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=32).index_document(
        ingested.document_id
    )
    return database


def test_quote_resolves_to_overlapping_units(database: Database) -> None:
    question = EvalQuestion(
        id="q1",
        question="?",
        expected_evidence=(
            EvidenceLabel(quote="Evidence verification checks claims", relevance=3),
        ),
    )
    resolved = resolve_question(database, question)
    assert resolved.grades
    assert max(resolved.grades.values()) == 3
    with database.session() as conn:
        for unit_id in resolved.grades:
            row = conn.execute("SELECT text FROM units WHERE id = ?", (unit_id,)).fetchone()
            lowered = row["text"].lower()
            assert "verification" in lowered or "evidence" in lowered


def test_missing_quote_fails(database: Database) -> None:
    question = EvalQuestion(
        id="q1",
        question="?",
        expected_evidence=(EvidenceLabel(quote="not present anywhere"),),
    )
    with pytest.raises(EvaluationError):
        resolve_question(database, question)


def test_source_uri_filter(database: Database) -> None:
    matching = EvalQuestion(
        id="q1",
        question="?",
        expected_evidence=(EvidenceLabel(quote="Retrieval fusion", source_uri="paper.md"),),
    )
    assert resolve_question(database, matching).grades

    mismatching = EvalQuestion(
        id="q2",
        question="?",
        expected_evidence=(EvidenceLabel(quote="Retrieval fusion", source_uri="other.md"),),
    )
    with pytest.raises(EvaluationError):
        resolve_question(database, mismatching)


def test_phrase_fallback(database: Database) -> None:
    question = EvalQuestion(id="q1", question="?", expected_phrases=("Retrieval fusion",))
    assert resolve_question(database, question).grades


def test_quote_tolerates_line_wrapping(tmp_path: Path) -> None:
    database = Database(tmp_path / "wrapped" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "wrapped.md"
    source.write_text(
        "# Wrapped\n\nEvidence verification checks\nclaims carefully.\n", encoding="utf-8"
    )
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=64).index_document(
        ingested.document_id
    )
    question = EvalQuestion(
        id="q1",
        question="?",
        expected_evidence=(EvidenceLabel(quote="checks claims carefully"),),
    )
    assert resolve_question(database, question).grades


def test_lexical_only_index_resolves(tmp_path: Path) -> None:
    database = Database(tmp_path / "lexical" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "paper.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, None, target_tokens=32).index_document(ingested.document_id)

    question = EvalQuestion(id="q1", question="?", expected_phrases=("Retrieval fusion",))
    assert resolve_question(database, question).grades


def test_validate_dataset_against_corpus(database: Database) -> None:
    dataset = EvalDataset(
        name="valid",
        questions=(
            EvalQuestion(
                id="q1",
                question="?",
                expected_evidence=(EvidenceLabel(quote="Retrieval fusion"),),
            ),
        ),
    )
    assert validate_dataset_against_corpus(database, dataset) == []


def test_validation_collects_all_problems(database: Database) -> None:
    dataset = EvalDataset(
        name="invalid",
        questions=(
            EvalQuestion(
                id="q1",
                question="?",
                expected_evidence=(EvidenceLabel(quote="missing one"),),
            ),
            EvalQuestion(id="q2", question="?", expected_phrases=("missing two",)),
        ),
    )
    issues = validate_dataset_against_corpus(database, dataset)
    assert [issue.question_id for issue in issues] == ["q1", "q2"]
