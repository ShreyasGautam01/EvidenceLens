"""Retrieval metrics.

Metrics take a collection of relevant item ids (or a mapping of graded
relevance) and the ranked list of retrieved ids. They return 0.0 for empty
overlap and 1.0 for a perfect result.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np


def recall_at_k(relevant: Collection[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of relevant items found in the top k."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(set(retrieved[:k]) & relevant_set) / len(relevant_set)


def precision_at_k(relevant: Collection[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of the top k that is relevant."""
    top = retrieved[:k]
    if not top:
        return 0.0
    return len(set(top) & set(relevant)) / len(top)


def graded_ndcg_at_k(grades: Mapping[str, int], retrieved: Sequence[str], k: int) -> float:
    """nDCG@k with exponential gains ``2**grade - 1`` and ideal ranking from gold."""
    if not grades:
        return 0.0

    def gain(grade: int) -> float:
        return float(2**grade - 1)

    dcg = sum(
        gain(grades.get(item, 0)) / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(
        gain(grade) / math.log2(rank + 1) for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / idcg if idcg else 0.0


def reciprocal_rank(relevant: Collection[str], retrieved: Sequence[str]) -> float:
    """1 / rank of the first relevant item, or 0.0."""
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def source_coverage(
    gold_document_ids: Collection[str], retrieved_document_ids: Sequence[str], k: int | None = None
) -> float:
    """Fraction of gold documents represented in the retrieved results."""
    gold = set(gold_document_ids)
    if not gold:
        return 1.0
    top = retrieved_document_ids if k is None else retrieved_document_ids[:k]
    return len(set(top) & gold) / len(gold)


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def risk_coverage_curve(
    confidences: Sequence[float], errors: Sequence[bool]
) -> list[tuple[float, float]]:
    """Risk at each coverage level, selecting by descending confidence.

    Returns ``(coverage, risk)`` points anchored at ``(0, 0)`` and ending at
    full coverage.
    """
    if not confidences or len(confidences) != len(errors):
        return []
    order = sorted(range(len(confidences)), key=lambda index: confidences[index], reverse=True)
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    cumulative_errors = 0
    for position, index in enumerate(order, start=1):
        cumulative_errors += 1 if errors[index] else 0
        points.append((position / len(order), cumulative_errors / position))
    return points


def aurc(confidences: Sequence[float], errors: Sequence[bool]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    points = risk_coverage_curve(confidences, errors)
    if len(points) < 2:
        return 0.0
    area = 0.0
    for (start_coverage, start_risk), (end_coverage, end_risk) in itertools.pairwise(points):
        area += (end_coverage - start_coverage) * (start_risk + end_risk) / 2
    return area


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean.

    A fixed seed keeps reports reproducible. With fewer than two values the
    interval collapses to the value itself.
    """
    if not values:
        return (0.0, 0.0)
    if len(values) < 2:
        value = values[0]
        return (value, value)

    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(array, size=(resamples, len(array)), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return (float(low), float(high))
