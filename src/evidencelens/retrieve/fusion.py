"""Reciprocal Rank Fusion for combining retrieval rankings.

RRF needs no score calibration between retrievers: it only uses ranks,
which makes it robust when BM25 and cosine scores live on incomparable
scales.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from evidencelens.index.search import SearchHit


@dataclass(frozen=True)
class RetrievedUnit:
    """A candidate unit after fusion (and optionally reranking)."""

    unit_id: str
    document_id: str
    text: str
    breadcrumb: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    fused_score: float
    ranks: dict[str, int] = field(default_factory=dict)
    rerank_score: float | None = None
    expanded_from: str | None = None

    @property
    def score(self) -> float:
        """Final ordering score: rerank score when available."""
        return self.rerank_score if self.rerank_score is not None else self.fused_score


def fuse_hits(rankings: Mapping[str, Sequence[SearchHit]], *, k: int = 60) -> list[RetrievedUnit]:
    """Fuse named rankings with RRF, preserving the best hit data per unit."""
    hits: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}

    for name, ranking in rankings.items():
        for rank, hit in enumerate(ranking, start=1):
            hits.setdefault(hit.unit_id, hit)
            scores[hit.unit_id] = scores.get(hit.unit_id, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(hit.unit_id, {})[name] = rank

    fused = [
        RetrievedUnit(
            unit_id=unit_id,
            document_id=hit.document_id,
            text=hit.text,
            breadcrumb=hit.breadcrumb,
            char_start=hit.char_start,
            char_end=hit.char_end,
            page_start=hit.page_start,
            page_end=hit.page_end,
            fused_score=scores[unit_id],
            ranks=ranks.get(unit_id, {}),
        )
        for unit_id, hit in hits.items()
    ]
    fused.sort(key=lambda unit: unit.fused_score, reverse=True)
    return fused


def merge_units(groups: Sequence[Sequence[RetrievedUnit]]) -> list[RetrievedUnit]:
    """Interleave ranked groups, keeping the best-scoring occurrence per unit.

    Round-robin interleaving keeps evidence from each sub-query represented
    instead of letting one query monopolize the context.
    """
    if not groups:
        return []
    merged: dict[str, RetrievedUnit] = {}
    order: list[str] = []
    longest = max((len(group) for group in groups), default=0)
    for position in range(longest):
        for group in groups:
            if position >= len(group):
                continue
            unit = group[position]
            existing = merged.get(unit.unit_id)
            if existing is None:
                merged[unit.unit_id] = unit
                order.append(unit.unit_id)
            elif unit.score > existing.score:
                merged[unit.unit_id] = unit
    return [merged[unit_id] for unit_id in order]
