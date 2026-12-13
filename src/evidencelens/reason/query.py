"""Query understanding: classify questions and split comparative ones.

These are deliberately transparent heuristics. They are the deterministic
baseline an LLM planner (or a learned classifier) must beat in evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

_COMPARISON_PATTERNS = (
    re.compile(r"\bcompare\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+)", re.IGNORECASE),
    re.compile(r"\bdifference(?:s)?\s+between\s+(.+?)\s+and\s+(.+)", re.IGNORECASE),
    re.compile(r"^(.+?)\s+(?:vs\.?|versus)\s+(.+)$", re.IGNORECASE),
)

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


def split_comparison(question: str) -> tuple[str, str] | None:
    """Split 'compare X and Y' style questions into two topics."""
    normalized = question.strip().rstrip("?.! ")
    for pattern in _COMPARISON_PATTERNS:
        match = pattern.search(normalized)
        if match:
            left = _clean_topic(match.group(1))
            right = _clean_topic(match.group(2))
            if left and right and left.lower() != right.lower():
                return left, right
    return None


def _clean_topic(topic: str) -> str:
    return re.sub(r"\s+", " ", topic).strip(" ,;:.?!\"'")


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
