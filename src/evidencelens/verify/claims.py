"""Claim splitting.

Answers are decomposed into sentence- or bullet-sized claims, each keeping
the evidence markers it cites. This is a deterministic first pass; an
LLM-based decomposer can be evaluated later without changing the contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evidencelens.generate.citations import parse_citations

_CLAIM_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Claim:
    """One atomic-ish statement of an answer and the evidence it cites."""

    text: str
    citations: tuple[str, ...]


def split_claims(answer: str) -> tuple[Claim, ...]:
    """Split an answer into claims, preserving per-claim citations."""
    claims: list[Claim] = []
    for part in _CLAIM_BREAK.split(answer):
        text = part.strip()
        if not text:
            continue
        claims.append(Claim(text=text, citations=tuple(parse_citations(text))))
    return tuple(claims)
