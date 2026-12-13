"""Citation marker parsing."""

from __future__ import annotations

import re
from collections.abc import Iterable

_CITATION = re.compile(r"\[E(\d+)\]")


def parse_citations(answer: str) -> list[str]:
    """Return unique evidence ids cited in an answer, in first-use order."""
    seen: list[str] = []
    for match in _CITATION.finditer(answer):
        citation = f"E{int(match.group(1))}"
        if citation not in seen:
            seen.append(citation)
    return seen


def unknown_citations(answer: str, evidence_ids: Iterable[str]) -> list[str]:
    """Citations that refer to evidence ids that were never provided."""
    known = set(evidence_ids)
    return [citation for citation in parse_citations(answer) if citation not in known]
