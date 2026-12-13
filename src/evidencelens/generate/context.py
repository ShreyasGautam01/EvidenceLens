"""Evidence selection and context budgeting.

Retrieval returns candidates; context assembly decides what the model
actually sees. Selection de-duplicates near-identical text, preserves
relevance order and enforces a token budget so context is useful rather
than merely large.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from evidencelens.index.chunker import estimate_tokens
from evidencelens.retrieve.fusion import RetrievedUnit
from evidencelens.utils.hashing import content_hash

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Evidence:
    """One selected piece of evidence with its prompt-facing id."""

    id: str
    unit_id: str
    text: str
    breadcrumb: str
    page_start: int | None
    page_end: int | None
    score: float


def assemble_evidence(
    units: Sequence[RetrievedUnit], *, budget_tokens: int = 3000
) -> list[Evidence]:
    """Select de-duplicated evidence in score order within a token budget."""
    seen: set[str] = set()
    selected: list[Evidence] = []
    used = 0

    for unit in sorted(units, key=lambda candidate: candidate.score, reverse=True):
        key = content_hash(_WHITESPACE.sub(" ", unit.text.strip().lower()))
        if key in seen:
            continue
        cost = estimate_tokens(unit.breadcrumb) + estimate_tokens(unit.text) + 8
        if selected and used + cost > budget_tokens:
            continue
        seen.add(key)
        selected.append(
            Evidence(
                id=f"E{len(selected) + 1}",
                unit_id=unit.unit_id,
                text=unit.text,
                breadcrumb=unit.breadcrumb,
                page_start=unit.page_start,
                page_end=unit.page_end,
                score=unit.score,
            )
        )
        used += cost

    return selected
