"""Query understanding: classify questions and split comparative ones.

These are deliberately transparent heuristics. They are the deterministic
baseline an LLM planner (or a learned classifier) must beat in evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

_CRITERIA = re.compile(
    r"^(?P<head>.+?)\s+(?:on|for|regarding|in terms of)\s+(?P<criteria>.+)$",
    re.IGNORECASE,
)
_COMPARISON_LEAD = re.compile(
    r"^(?:compare|comparing|contrast|difference(?:s)?\s+between)\s+", re.IGNORECASE
)
_COMPARISON_SPLIT = re.compile(r"\s+(?:and|with|vs\.?|versus)\s+", re.IGNORECASE)

_AGGREGATIVE_MARKERS = (
    "summarize",
    "summarise",
    "overview",
    "across all",
    "all documents",
    "main themes",
    "common themes",
    "overall",
    "how many documents",
    "corpus",
)

_MULTI_HOP_MARKERS = (
    " and then ",
    " after that",
    " based on that",
    " which of those",
    " relationship between",
    " both ",
    " respectively",
)

_FOLLOW_UP_MARKERS = ("previous", "earlier", "above", "the last answer", "that document")


class QueryType(StrEnum):
    """How a question should be routed."""

    LOOKUP = "lookup"
    COMPARATIVE = "comparative"
    MULTI_HOP = "multi_hop"
    AGGREGATIVE = "aggregative"
    FOLLOW_UP = "follow_up"


@dataclass(frozen=True)
class QueryPlan:
    """Classification plus the search queries derived from it."""

    type: QueryType
    sub_queries: tuple[str, ...]
    rationale: str = ""
    criteria: str | None = None


@dataclass(frozen=True)
class ComparisonSpec:
    """Two compared topics plus the shared criterion, when one is stated."""

    left: str
    right: str
    criteria: str | None = None


def parse_comparison(question: str) -> ComparisonSpec | None:
    """Extract compared topics and a shared criterion from a question.

    A comparison cue is required (compare/contrast/difference, "vs", or a
    stated criterion), so an ordinary "X and Y" question is not treated as a
    comparison. The original question is always kept as a retrieval query,
    so a mis-split topic can cost recall but cannot lose shared constraints.
    """
    normalized = question.strip().rstrip("?.! ")
    criteria: str | None = None
    head = normalized

    match = _CRITERIA.match(normalized)
    if match:
        head = match.group("head").strip()
        criteria = match.group("criteria").strip() or None

    lead = _COMPARISON_LEAD.match(head)
    has_lead = lead is not None
    if lead is not None:
        head = head[lead.end() :].strip()

    has_versus = bool(re.search(r"\s+(?:vs\.?|versus)\s+", head, re.IGNORECASE))
    if not (has_lead or has_versus or criteria is not None):
        return None

    parts = _COMPARISON_SPLIT.split(head, maxsplit=1)
    if len(parts) != 2:
        return None
    left, right = parts[0].strip(), parts[1].strip()
    if not left or not right or left.lower() == right.lower():
        return None
    return ComparisonSpec(left=left, right=right, criteria=criteria)


def split_comparison(question: str) -> tuple[str, str] | None:
    """Split 'compare X and Y' style questions into two topics."""
    spec = parse_comparison(question)
    if spec is None:
        return None
    return spec.left, spec.right


def classify_query(question: str) -> QueryType:
    """Classify a question by its structural signals."""
    lowered = question.lower()
    if split_comparison(question) is not None:
        return QueryType.COMPARATIVE
    if any(marker in lowered for marker in _AGGREGATIVE_MARKERS):
        return QueryType.AGGREGATIVE
    if any(marker in lowered for marker in _MULTI_HOP_MARKERS):
        return QueryType.MULTI_HOP
    if any(marker in lowered for marker in _FOLLOW_UP_MARKERS):
        return QueryType.FOLLOW_UP
    return QueryType.LOOKUP
