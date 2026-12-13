"""Maximal Marginal Relevance for retrieval diversity.

MMR trades relevance against redundancy: after picking the best candidate,
each next pick maximizes ``lambda * relevance - (1 - lambda) * similarity``
to already selected items.

Similarity defaults to token-set Jaccard overlap, which is free and needs no
model call. It is a proxy for semantic redundancy, not a replacement for
embedding-based MMR; the choice is deliberately measurable in ablations.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from evidencelens.retrieve.fusion import RetrievedUnit

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def jaccard_similarity(left: str, right: str) -> float:
    """Token-set Jaccard overlap in [0, 1]."""
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def mmr_select(
    units: Sequence[RetrievedUnit],
    limit: int,
    *,
    lambda_: float = 0.5,
    similarity: Callable[[str, str], float] = jaccard_similarity,
) -> list[RetrievedUnit]:
    """Select up to ``limit`` diverse units, preserving relevance."""
    if limit <= 0:
        return []
    if limit >= len(units):
        return list(units)

    scores = [unit.score for unit in units]
    low, high = min(scores), max(scores)

    def relevance(unit: RetrievedUnit) -> float:
        if high == low:
            return 1.0
        return (unit.score - low) / (high - low)

    selected: list[RetrievedUnit] = []
    remaining = list(units)
    while remaining and len(selected) < limit:
        best: RetrievedUnit | None = None
        best_value = float("-inf")
        for unit in remaining:
            redundancy = max(
                (similarity(unit.text, chosen.text) for chosen in selected), default=0.0
            )
            value = lambda_ * relevance(unit) - (1 - lambda_) * redundancy
            if value > best_value:
                best, best_value = unit, value
        if best is None:  # pragma: no cover - remaining is non-empty
            break
        selected.append(best)
        remaining.remove(best)
    return selected
