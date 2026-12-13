"""Tests for evaluation dataset loading and hashing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evidencelens.errors import EvaluationError
from evidencelens.evaluate.dataset import dataset_hash, load_dataset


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
