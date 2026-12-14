"""Tests for retrieval metrics."""

from __future__ import annotations

import pytest

from evidencelens.evaluate.metrics import (
    aurc,
    bootstrap_ci,
    f1_score,
    graded_ndcg_at_k,
    mean,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    risk_coverage_curve,
    source_coverage,
)


def test_recall_at_k() -> None:
    assert recall_at_k({"a", "b"}, ["a", "c", "b"], 2) == 0.5
    assert recall_at_k({"a"}, ["a"], 10) == 1.0
    assert recall_at_k(set(), ["a"], 10) == 0.0


def test_precision_at_k() -> None:
    assert precision_at_k({"a"}, ["a", "b"], 2) == 0.5
    assert precision_at_k({"a"}, [], 5) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank({"b"}, ["a", "b"]) == 0.5
    assert reciprocal_rank({"z"}, ["a", "b"]) == 0.0
    assert reciprocal_rank({"a"}, ["a"]) == 1.0


def test_graded_ndcg() -> None:
    grades = {"a": 3, "b": 1}
    assert graded_ndcg_at_k(grades, ["a", "b"], 10) == pytest.approx(1.0)
    assert graded_ndcg_at_k(grades, ["b", "a"], 10) < 1.0
    assert graded_ndcg_at_k(grades, ["x"], 10) == 0.0
    assert graded_ndcg_at_k({}, ["a"], 10) == 0.0


def test_graded_ndcg_respects_k() -> None:
    grades = {"a": 3, "b": 2}
    assert graded_ndcg_at_k(grades, ["a", "b"], 1) == pytest.approx(1.0)


def test_source_coverage() -> None:
    assert source_coverage({"d1", "d2"}, ["d1", "d3"]) == 0.5
    assert source_coverage(set(), ["d1"]) == 1.0
    assert source_coverage({"d1"}, ["d3", "d1"], k=1) == 0.0


def test_mean() -> None:
    assert mean([1.0, 0.0]) == 0.5
    assert mean([]) == 0.0


def test_f1_score() -> None:
    assert f1_score(1.0, 1.0) == 1.0
    assert f1_score(0.5, 0.5) == 0.5
    assert f1_score(0.0, 0.0) == 0.0


def test_risk_coverage_curve() -> None:
    points = risk_coverage_curve([0.9, 0.5, 0.1], [False, True, False])
    assert points[0] == (0.0, 0.0)
    assert points[1] == pytest.approx((1 / 3, 0.0))
    assert points[2] == pytest.approx((2 / 3, 0.5))
    assert points[3] == pytest.approx((1.0, 1 / 3))
    assert risk_coverage_curve([], []) == []


def test_aurc_rewards_good_ordering() -> None:
    confidences = [0.9, 0.8, 0.2, 0.1]
    good = [False, False, True, True]
    bad = [True, True, False, False]
    assert aurc(confidences, good) < aurc(confidences, bad)
    assert aurc([], []) == 0.0


def test_bootstrap_ci_is_deterministic_and_contains_mean() -> None:
    values = [0.0, 0.5, 1.0, 0.5, 0.75]
    low, high = bootstrap_ci(values)
    assert (low, high) == bootstrap_ci(values)
    assert low <= mean(values) <= high
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([0.4]) == (0.4, 0.4)
