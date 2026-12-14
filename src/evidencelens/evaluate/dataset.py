"""Evaluation datasets: gold questions with stable evidence labels.

Evidence is labeled by exact quote (and optionally source URI) rather than
by unit id. Unit ids are content-addressed and change whenever documents
change; quotes survive re-indexing and are resolved against the active
generation at evaluation time. Relevance is graded 0-3.

Schema v1 datasets (phrase/document-id labels, no evidence quotes) remain
loadable for backwards compatibility; their labels are coarser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, model_validator

from evidencelens.errors import EvaluationError
from evidencelens.utils.hashing import content_hash

SPLITS = ("dev", "heldout", "test")


@dataclass(frozen=True)
class EvidenceLabel:
    """A graded relevance judgement anchored to an exact quote."""

    quote: str
    relevance: int = 2
    source_uri: str | None = None


@dataclass(frozen=True)
class EvalQuestion:
    """One gold question."""

    id: str
    question: str
    type: str = "lookup"
    answerable: bool = True
    expected_evidence: tuple[EvidenceLabel, ...] = ()
    required_aspects: tuple[str, ...] = ()
    reference_answer: str | None = None
    relevant_document_ids: tuple[str, ...] = ()
    expected_phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalDataset:
    """A named collection of gold questions."""

    name: str
    questions: tuple[EvalQuestion, ...]
    split: str = "dev"
    schema_version: int = 2


@dataclass(frozen=True)
class DatasetStats:
    """Composition summary used to judge whether a dataset can decide anything."""

    questions: int
    answerable: int
    unanswerable: int
    evidence_labels: int
    questions_with_aspects: int
    average_aspects: float
    by_type: dict[str, int]
    duplicate_quotes: int


def dataset_stats(dataset: EvalDataset) -> DatasetStats:
    """Summarize a dataset's coverage and label density."""
    by_type: dict[str, int] = {}
    labels = 0
    aspects = 0
    quotes: list[str] = []
    for question in dataset.questions:
        by_type[question.type] = by_type.get(question.type, 0) + 1
        labels += len(question.expected_evidence)
        aspects += len(question.required_aspects)
        quotes.extend(label.quote for label in question.expected_evidence)
    answerable = sum(1 for question in dataset.questions if question.answerable)
    count = len(dataset.questions)
    return DatasetStats(
        questions=count,
        answerable=answerable,
        unanswerable=count - answerable,
        evidence_labels=labels,
        questions_with_aspects=sum(1 for q in dataset.questions if q.required_aspects),
        average_aspects=aspects / count if count else 0.0,
        by_type=dict(sorted(by_type.items())),
        duplicate_quotes=len(quotes) - len(set(quotes)),
    )


class _EvidenceModel(BaseModel):
    quote: str = Field(min_length=1)
    relevance: int = Field(default=2, ge=0, le=3)
    source_uri: str | None = None


class _QuestionModel(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    type: str = "lookup"
    answerable: bool = True
    expected_evidence: list[_EvidenceModel] = Field(default_factory=list)
    required_aspects: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    relevant_document_ids: list[str] = Field(default_factory=list)
    expected_phrases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_labels_for_answerable(self) -> _QuestionModel:
        if self.answerable and not (
            self.expected_evidence or self.expected_phrases or self.relevant_document_ids
        ):
            raise ValueError(
                "answerable questions need at least one evidence label"
                " (expected_evidence, expected_phrases or relevant_document_ids)"
            )
        return self


class _DatasetModel(BaseModel):
    schema_version: int = 1
    name: str = Field(min_length=1)
    split: str = "dev"
    questions: list[_QuestionModel]

    @model_validator(mode="after")
    def _validate(self) -> _DatasetModel:
        if self.schema_version not in (1, 2):
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        ids = [question.id for question in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question ids must be unique")
        return self


def load_dataset(path: Path) -> EvalDataset:
    """Load and validate a JSON dataset file (schema v1 or v2)."""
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
        split=model.split,
        schema_version=model.schema_version,
        questions=tuple(
            EvalQuestion(
                id=question.id,
                question=question.question,
                type=question.type,
                answerable=question.answerable,
                expected_evidence=tuple(
                    EvidenceLabel(
                        quote=label.quote,
                        relevance=label.relevance,
                        source_uri=label.source_uri,
                    )
                    for label in question.expected_evidence
                ),
                required_aspects=tuple(question.required_aspects),
                reference_answer=question.reference_answer,
                relevant_document_ids=tuple(question.relevant_document_ids),
                expected_phrases=tuple(question.expected_phrases),
            )
            for question in model.questions
        ),
    )


def dataset_hash(dataset: EvalDataset) -> str:
    """Content hash of a dataset, for reproducible reports."""
    canonical = json.dumps(
        {
            "name": dataset.name,
            "split": dataset.split,
            "schema_version": dataset.schema_version,
            "questions": [
                {
                    "id": question.id,
                    "question": question.question,
                    "type": question.type,
                    "answerable": question.answerable,
                    "expected_evidence": [
                        {
                            "quote": label.quote,
                            "relevance": label.relevance,
                            "source_uri": label.source_uri,
                        }
                        for label in question.expected_evidence
                    ],
                    "required_aspects": list(question.required_aspects),
                    "reference_answer": question.reference_answer,
                    "relevant_document_ids": list(question.relevant_document_ids),
                    "expected_phrases": list(question.expected_phrases),
                }
                for question in dataset.questions
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return content_hash(canonical)
