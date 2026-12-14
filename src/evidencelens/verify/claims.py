"""Claim extraction.

Answers are decomposed into factual claims, each keeping the evidence
markers it cites. Heuristic extraction is the deterministic default; an
LLM extractor is opt-in and must prove itself against labeled claims.

Noise that is not a factual claim (greetings, headings, transition
sentences) is dropped or merged, so it cannot depress the support ratio.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from evidencelens.generate.citations import parse_citations
from evidencelens.generate.llm import LLM, Message

_CLAIM_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_MARKDOWN = re.compile(r"[*_`]+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")
_DISCOURSE = re.compile(
    r"^(?:based on (?:the )?(?:provided )?evidence|here (?:is|are)|in summary|"
    r"to summari[sz]e|overall|in conclusion|as (?:shown|described) (?:above|below)|"
    r"note that)\b[:\s,-]*",
    re.IGNORECASE,
)
_MIN_CONTENT_TOKENS = 4


@dataclass(frozen=True)
class Claim:
    """One atomic-ish statement of an answer and the evidence it cites."""

    text: str
    citations: tuple[str, ...]


class ClaimExtractor(Protocol):
    """Anything that can decompose an answer into claims."""

    def extract(self, answer: str) -> tuple[Claim, ...]: ...


def _content_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text)


class HeuristicClaimExtractor:
    """Deterministic sentence/bullet splitting with noise filtering."""

    def extract(self, answer: str) -> tuple[Claim, ...]:
        claims: list[Claim] = []
        pending = ""
        for part in _CLAIM_BREAK.split(answer):
            text = self._clean(part)
            if not text:
                continue
            text = self._strip_discourse(text)
            if not text:
                continue
            if pending:
                text = f"{pending} {text}"
                pending = ""
            if len(_content_tokens(text)) < _MIN_CONTENT_TOKENS and not parse_citations(text):
                pending = text
                continue
            claims.append(Claim(text=text, citations=tuple(parse_citations(text))))
        if pending and claims:
            last = claims.pop()
            merged = f"{last.text} {pending}"
            claims.append(Claim(text=merged, citations=tuple(parse_citations(merged))))
        return tuple(claims)

    def _clean(self, part: str) -> str:
        text = _LIST_PREFIX.sub("", part.strip())
        text = _MARKDOWN.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

    def _strip_discourse(self, text: str) -> str:
        return _DISCOURSE.sub("", text).strip()


def split_claims(answer: str) -> tuple[Claim, ...]:
    """Backwards-compatible shorthand for heuristic extraction."""
    return HeuristicClaimExtractor().extract(answer)


_LLM_PROMPT = (
    "Extract the factual claims from the answer. Return JSON only: "
    '[{"text": "...", "citations": ["E1"]}]. Keep the citation markers that '
    "belong to each claim. Do not include greetings, headings or transition "
    "sentences with no factual content."
)


class LLMClaimExtractor:
    """Ask the model for atomic claims, falling back to heuristics."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def extract(self, answer: str) -> tuple[Claim, ...]:
        fallback = HeuristicClaimExtractor().extract(answer)
        try:
            response = self._llm.complete(
                [Message("system", _LLM_PROMPT), Message("user", answer)],
                max_tokens=400,
            )
        except Exception:
            return fallback
        return _parse_claims(response, fallback=fallback)


def _parse_claims(response: str, *, fallback: tuple[Claim, ...]) -> tuple[Claim, ...]:
    start = response.find("[")
    end = response.rfind("]")
    if start == -1 or end <= start:
        return fallback
    try:
        payload = json.loads(response[start : end + 1])
    except json.JSONDecodeError:
        return fallback
    if not isinstance(payload, list):
        return fallback

    claims: list[Claim] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        cleaned = text.strip()
        raw_citations = item.get("citations")
        citations = (
            tuple(citation for citation in raw_citations if isinstance(citation, str))
            if isinstance(raw_citations, list)
            else tuple(parse_citations(cleaned))
        )
        claims.append(Claim(text=cleaned, citations=citations))
    return tuple(claims) or fallback
