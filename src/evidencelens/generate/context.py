"""Evidence selection and context budgeting.

Retrieval returns candidates; context assembly decides what the model
actually sees. Selection de-duplicates near-identical text, respects the
caller's ordering (which encodes relevance, diversity or expansion
decisions) and enforces a token budget so context is useful rather than
merely large.

The budget is a target, not a hard guarantee: the first selected item is
always kept so a question is never left with an empty context, and the
caller can detect that case by comparing the returned cost with the budget.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from evidencelens.generate.tokens import ApproximateTokenCounter, TokenCounter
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
    document_id: str | None = None


def evidence_cost(item: Evidence, counter: TokenCounter) -> int:
    """Estimated prompt cost of one evidence block."""
    return counter.count(item.breadcrumb) + counter.count(item.text) + 8


def assemble_evidence(
    units: Sequence[RetrievedUnit],
    *,
    budget_tokens: int = 3000,
    counter: TokenCounter | None = None,
    preserve_order: bool = False,
) -> list[Evidence]:
    """Select de-duplicated evidence within a token budget."""
    token_counter = counter if counter is not None else ApproximateTokenCounter()
    ordered = (
        list(units)
        if preserve_order
        else sorted(units, key=lambda candidate: candidate.score, reverse=True)
    )

    seen: set[str] = set()
    selected: list[Evidence] = []
    used = 0

    for unit in ordered:
        key = content_hash(_WHITESPACE.sub(" ", unit.text.strip().lower()))
        if key in seen:
            continue
        candidate = Evidence(
            id=f"E{len(selected) + 1}",
            unit_id=unit.unit_id,
            text=unit.text,
            breadcrumb=unit.breadcrumb,
            page_start=unit.page_start,
            page_end=unit.page_end,
            score=unit.score,
            document_id=unit.document_id,
        )
        cost = evidence_cost(candidate, token_counter)
        if selected and used + cost > budget_tokens:
            continue
        seen.add(key)
        selected.append(candidate)
        used += cost

    return selected
