"""Retrieval metrics.

All metrics take a collection of relevant item ids and the ranked list of
retrieved ids. They return 0.0 for empty overlap and 1.0 when everything
relevant is found (for recall) or perfectly ranked (nDCG, MRR).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence


def recall_at_k(relevant: Collection[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of relevant items found in the top k."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(set(retrieved[:k]) & relevant_set) / len(relevant_set)


def ndcg_at_k(
    relevant: Collection[str],
    retrieved: Sequence[str],
    k: int,
    *,
    ideal_count: int | None = None,
) -> float:
    """Binary-gain nDCG@k.

    ``ideal_count`` overrides the number of ideal hits when the full set of
    relevant items is not enumerable (for example when relevance is judged
    against expected aspects rather than known ids). At most ``ideal_count``
    relevant hits contribute to the DCG, so the score never exceeds 1.0.
    """
    relevant_set = set(relevant)
    ideals = min(ideal_count if ideal_count is not None else len(relevant_set), k)

    dcg = 0.0
    counted = 0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant_set and counted < ideals:
            dcg += 1.0 / math.log2(rank + 1)
            counted += 1

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideals + 1))
    return dcg / idcg if idcg else 0.0


def ndcg_from_gains(gains: Sequence[float], k: int, *, ideal_count: int) -> float:
    """nDCG@k from per-rank gains, with an ideal ranking of ``ideal_count``."""
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1))
    ideals = min(ideal_count, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideals + 1))
    return dcg / idcg if idcg else 0.0


def reciprocal_rank(relevant: Collection[str], retrieved: Sequence[str]) -> float:
    """1 / rank of the first relevant item, or 0.0."""
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0
