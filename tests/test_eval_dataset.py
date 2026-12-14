"""Tests for evaluation dataset loading and hashing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evidencelens.errors import EvaluationError
from evidencelens.evaluate.dataset import dataset_hash, dataset_stats, load_dataset


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _payload(question: str = "How are rankings fused?") -> dict[str, Any]:
    return {
        "name": "demo",
        "questions": [
            {
                "id": "q1",
                "question": question,
                "expected_phrases": ["Reciprocal Rank Fusion"],
            }
        ],
    }


def test_load_dataset(tmp_path: Path) -> None:
    dataset = load_dataset(_write(tmp_path, _payload()))
    assert dataset.name == "demo"
    assert dataset.questions[0].expected_phrases == ("Reciprocal Rank Fusion",)
    assert dataset.questions[0].answerable is True


def test_hash_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    first = load_dataset(_write(tmp_path, _payload()))
    assert dataset_hash(first) == dataset_hash(first)
    second = load_dataset(_write(tmp_path, _payload("Different question?")))
    assert dataset_hash(first) != dataset_hash(second)


def test_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvaluationError):
        load_dataset(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        load_dataset(tmp_path / "absent.json")


def test_empty_questions(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        load_dataset(_write(tmp_path, {"name": "x", "questions": []}))


def test_schema_validation(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        load_dataset(_write(tmp_path, {"name": "x", "questions": [{"question": "no id"}]}))


def test_v2_evidence_labels(tmp_path: Path) -> None:
    payload = {
        "schema_version": 2,
        "name": "v2",
        "split": "heldout",
        "questions": [
            {
                "id": "q1",
                "question": "Which model?",
                "type": "comparative",
                "expected_evidence": [
                    {
                        "quote": "Model A reached 95%",
                        "relevance": 3,
                        "source_uri": "a.md",
                    }
                ],
                "required_aspects": ["recall"],
                "reference_answer": "Model A",
            }
        ],
    }
    dataset = load_dataset(_write(tmp_path, payload))
    assert dataset.schema_version == 2
    assert dataset.split == "heldout"
    label = dataset.questions[0].expected_evidence[0]
    assert label.quote == "Model A reached 95%"
    assert label.relevance == 3
    assert label.source_uri == "a.md"


def test_answerable_question_requires_a_label(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        load_dataset(
            _write(
                tmp_path,
                {
                    "schema_version": 2,
                    "name": "x",
                    "questions": [{"id": "q1", "question": "unlabeled?"}],
                },
            )
        )


def test_unanswerable_question_needs_no_label(tmp_path: Path) -> None:
    dataset = load_dataset(
        _write(
            tmp_path,
            {
                "name": "x",
                "questions": [{"id": "q1", "question": "no such thing?", "answerable": False}],
            },
        )
    )
    assert dataset.questions[0].answerable is False


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        load_dataset(
            _write(
                tmp_path,
                {
                    "name": "x",
                    "questions": [
                        {"id": "q1", "question": "a", "expected_phrases": ["a"]},
                        {"id": "q1", "question": "b", "expected_phrases": ["b"]},
                    ],
                },
            )
        )


def test_invalid_split_and_relevance_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        load_dataset(
            _write(
                tmp_path,
                {
                    "name": "x",
                    "split": "training",
                    "questions": [{"id": "q1", "question": "a", "expected_phrases": ["a"]}],
                },
            )
        )
    with pytest.raises(EvaluationError):
        load_dataset(
            _write(
                tmp_path,
                {
                    "schema_version": 2,
                    "name": "x",
                    "questions": [
                        {
                            "id": "q1",
                            "question": "a",
                            "expected_evidence": [{"quote": "a", "relevance": 9}],
                        }
                    ],
                },
            )
        )


def test_dataset_stats(tmp_path: Path) -> None:
    payload = {
        "schema_version": 2,
        "name": "stats",
        "questions": [
            {
                "id": "q1",
                "question": "a",
                "type": "lookup",
                "expected_evidence": [{"quote": "x"}, {"quote": "x"}],
            },
            {"id": "q2", "question": "b", "type": "comparative", "answerable": False},
        ],
    }
    stats = dataset_stats(load_dataset(_write(tmp_path, payload)))
    assert stats.questions == 2
    assert stats.answerable == 1
    assert stats.unanswerable == 1
    assert stats.evidence_labels == 2
    assert stats.duplicate_quotes == 1
    assert stats.by_type == {"comparative": 1, "lookup": 1}
