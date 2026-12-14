"""Resolve dataset evidence labels to unit ids of the active generation.

Quotes are located in the stored normalized document text and mapped to
every indexed unit that overlaps the quote's character span. This keeps
gold labels stable while unit ids change across re-indexing.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from evidencelens.errors import EvaluationError
from evidencelens.evaluate.dataset import EvalDataset, EvalQuestion
from evidencelens.index.generations import active_generation
from evidencelens.store.database import Database


@dataclass(frozen=True)
class LabelIssue:
    """A dataset label that cannot be resolved against the local corpus."""

    question_id: str
    problem: str


@dataclass(frozen=True)
class ResolvedQuestion:
    """Gold relevance grades mapped onto concrete unit ids."""

    question: EvalQuestion
    grades: dict[str, int]
    document_ids: frozenset[str]


def resolve_question(database: Database, question: EvalQuestion) -> ResolvedQuestion:
    """Resolve one question's labels against the active index generation."""
    with database.session() as conn:
        generation = active_generation(conn)
        # A lexical-only index has no embedding generation; there is only
        # one set of units, so labels resolve against all of them.
        generation_id = generation.id if generation is not None else None

        documents = conn.execute("SELECT id, source_uri, content FROM documents").fetchall()
        grades: dict[str, int] = {}
        document_ids: set[str] = set()

        for label in question.expected_evidence:
            document = _find_document(documents, label.source_uri, label.quote, question.id)
            document_id = str(document["id"])
            content = str(document["content"] or "")
            start = _find_quote(content, label.quote)
            if start < 0:  # pragma: no cover - _find_document already checked
                raise EvaluationError(f"question {question.id}: quote not found: {label.quote!r}")
            document_ids.add(document_id)
            _grade_span(
                conn,
                generation_id=generation_id,
                document_id=document_id,
                start=start,
                end=start + len(label.quote),
                relevance=label.relevance,
                grades=grades,
                question_id=question.id,
            )

        for phrase in question.expected_phrases:
            rows = conn.execute(
                "SELECT id FROM units WHERE (? IS NULL OR generation_id = ?) AND text LIKE ?",
                (generation_id, generation_id, f"%{phrase}%"),
            ).fetchall()
            if not rows:
                raise EvaluationError(
                    f"question {question.id}: phrase not found in any unit: {phrase!r}"
                )
            for row in rows:
                unit_id = str(row["id"])
                grades[unit_id] = max(grades.get(unit_id, 0), 2)

        for document_id in question.relevant_document_ids:
            rows = conn.execute(
                "SELECT id FROM units WHERE (? IS NULL OR generation_id = ?) AND document_id = ?",
                (generation_id, generation_id, document_id),
            ).fetchall()
            if not rows:
                raise EvaluationError(
                    f"question {question.id}: document has no indexed units: {document_id}"
                )
            document_ids.add(document_id)
            for row in rows:
                unit_id = str(row["id"])
                grades[unit_id] = max(grades.get(unit_id, 0), 2)

    return ResolvedQuestion(question=question, grades=grades, document_ids=frozenset(document_ids))


def _find_document(
    documents: Sequence[sqlite3.Row],
    source_uri: str | None,
    quote: str,
    question_id: str,
) -> sqlite3.Row:
    candidates = list(documents)
    if source_uri is not None:
        target = _normalize_uri(source_uri)
        candidates = [
            document
            for document in candidates
            if _normalize_uri(str(document["source_uri"])).endswith(target)
        ]
        if not candidates:
            raise EvaluationError(f"question {question_id}: source not found: {source_uri}")
    for document in candidates:
        if _find_quote(str(document["content"] or ""), quote) >= 0:
            return document
    raise EvaluationError(f"question {question_id}: quote not found in any document: {quote!r}")


def _find_quote(content: str, quote: str) -> int:
    """Locate a quote exactly, tolerating line wrapping and whitespace runs."""
    direct = content.find(quote)
    if direct >= 0:
        return direct
    pattern = re.compile(r"\s+".join(re.escape(part) for part in quote.split()))
    match = pattern.search(content)
    return match.start() if match is not None else -1


def _normalize_uri(value: str) -> str:
    return value.replace("\\", "/").lower()


def _grade_span(
    conn: sqlite3.Connection,
    *,
    generation_id: str | None,
    document_id: str,
    start: int,
    end: int,
    relevance: int,
    grades: dict[str, int],
    question_id: str,
) -> None:
    rows = conn.execute(
        "SELECT id FROM units WHERE (? IS NULL OR generation_id = ?) AND document_id = ?"
        " AND char_end > ? AND char_start < ?",
        (generation_id, generation_id, document_id, start, end),
    ).fetchall()
    if not rows:
        raise EvaluationError(f"question {question_id}: no indexed units overlap the labeled quote")
    for row in rows:
        unit_id = str(row["id"])
        grades[unit_id] = max(grades.get(unit_id, 0), relevance)


def validate_dataset_against_corpus(database: Database, dataset: EvalDataset) -> list[LabelIssue]:
    """Resolve every label without raising, collecting all problems."""
    issues: list[LabelIssue] = []
    for question in dataset.questions:
        has_labels = bool(
            question.expected_evidence
            or question.expected_phrases
            or question.relevant_document_ids
        )
        if not has_labels:
            continue
        try:
            resolved = resolve_question(database, question)
        except EvaluationError as exc:
            issues.append(LabelIssue(question.id, str(exc)))
            continue
        if not resolved.grades and question.answerable:
            issues.append(LabelIssue(question.id, "labels matched no indexed units"))
    return issues
