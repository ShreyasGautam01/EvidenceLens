"""Tests for retrieval metrics."""

from __future__ import annotations

import math

import pytest

from evidencelens.evaluate.metrics import (
    mean,
    ndcg_at_k,
    ndcg_from_gains,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k() -> None:
    assert recall_at_k({"a", "b"}, ["a", "c", "b"], 2) == 0.5
    assert recall_at_k({"a"}, ["a"], 10) == 1.0
    assert recall_at_k(set(), ["a"], 10) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank({"b"}, ["a", "b"]) == 0.5
    assert reciprocal_rank({"z"}, ["a", "b"]) == 0.0
    assert reciprocal_rank({"a"}, ["a"]) == 1.0


def test_ndcg_perfect_ranking_is_one() -> None:
    assert ndcg_at_k({"a", "b"}, ["a", "b"], 10) == pytest.approx(1.0)


def test_ndcg_penalizes_late_relevant_items() -> None:
    early = ndcg_at_k({"a"}, ["a", "x"], 10)
    late = ndcg_at_k({"a"}, ["x", "a"], 10)
    assert early > late


def test_ndcg_uses_ideal_count():
    # One relevant hit at rank 1, but two aspects were expected.
    expected = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k({"a"}, ["a"], 10, ideal_count=2) == pytest.approx(expected)


def test_ndcg_never_exceeds_one():
    assert ndcg_at_k({"a", "b"}, ["a", "b"], 10, ideal_count=1) == pytest.approx(1.0)


def test_ndcg_from_gains() -> None:
    assert ndcg_from_gains([1.0, 0.0], 10, ideal_count=1) == pytest.approx(1.0)
    assert ndcg_from_gains([0.0, 1.0], 10, ideal_count=1) == pytest.approx(1.0 / math.log2(3))
    assert ndcg_from_gains([0.0], 10, ideal_count=0) == 0.0


def test_mean() -> None:
    assert mean([1.0, 0.0]) == 0.5
    assert mean([]) == 0.0
