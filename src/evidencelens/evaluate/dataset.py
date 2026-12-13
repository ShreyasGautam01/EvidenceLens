"""Evaluation datasets: gold questions for retrieval and answering.

A question marks its relevant material either by document id or by
expected phrases. Phrases are stable across re-indexing (unit ids are
content-addressed and change when documents change), so they are the
recommended way to label evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from evidencelens.errors import EvaluationError
from evidencelens.utils.hashing import content_hash


@dataclass(frozen=True)
class EvalQuestion:
    """One gold question."""

    id: str
    question: str
    relevant_document_ids: tuple[str, ...] = ()
    expected_phrases: tuple[str, ...] = ()
    reference_answer: str | None = None
    answerable: bool = True


@dataclass(frozen=True)
class EvalDataset:
    """A named collection of gold questions."""

    name: str
    questions: tuple[EvalQuestion, ...]


class _QuestionModel(BaseModel):
    id: str
    question: str
    relevant_document_ids: list[str] = Field(default_factory=list)
    expected_phrases: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    answerable: bool = True


class _DatasetModel(BaseModel):
    name: str
    questions: list[_QuestionModel]


def load_dataset(path: Path) -> EvalDataset:
    """Load and validate a JSON dataset file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvaluationError(f"cannot read dataset '{path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid JSON in dataset '{path}': {exc}") from exc

    try:
        model = _DatasetModel.model_validate(payload)
    except ValidationError as exc:
        raise EvaluationError(f"invalid dataset '{path}': {exc}") from exc

    if not model.questions:
        raise EvaluationError(f"dataset '{path}' has no questions")

    return EvalDataset(
        name=model.name,
        questions=tuple(
            EvalQuestion(
                id=question.id,
                question=question.question,
                relevant_document_ids=tuple(question.relevant_document_ids),
                expected_phrases=tuple(question.expected_phrases),
                reference_answer=question.reference_answer,
                answerable=question.answerable,
            )
            for question in model.questions
        ),
    )


def dataset_hash(dataset: EvalDataset) -> str:
    """Content hash of a dataset, for reproducible reports."""
    canonical = json.dumps(
        {
            "name": dataset.name,
            "questions": [
                {
                    "id": question.id,
                    "question": question.question,
                    "relevant_document_ids": list(question.relevant_document_ids),
                    "expected_phrases": list(question.expected_phrases),
                    "reference_answer": question.reference_answer,
                    "answerable": question.answerable,
                }
                for question in dataset.questions
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return content_hash(canonical)
