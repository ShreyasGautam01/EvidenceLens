"""Retrieval metrics.

Metrics take a collection of relevant item ids (or a mapping of graded
relevance) and the ranked list of retrieved ids. They return 0.0 for empty
overlap and 1.0 for a perfect result.
"""

from __future__ import annotations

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
