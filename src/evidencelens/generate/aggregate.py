"""Map-reduce synthesis for aggregative questions.

A single prompt over a handful of chunks cannot cover a whole collection.
The map step summarizes evidence per source while keeping ``[E#]`` markers;
the reduce step synthesizes those summaries and preserves citations that
point back to real evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evidencelens.generate.context import Evidence
from evidencelens.generate.llm import LLM, Message

_MAP_PROMPT = (
    "You summarize one source for a larger synthesis. Keep every [E#] "
    "citation marker exactly as it appears. Be concise and factual."
)
_REDUCE_PROMPT = (
    "You synthesize a corpus-wide answer from per-source summaries. "
    "Distinguish agreement, disagreement and gaps. Keep [E#] citations."
)


@dataclass(frozen=True)
class SourceSummary:
    """One map-step result."""

    document_id: str
    evidence_ids: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class AggregativeResult:
    """Final synthesis plus the intermediate summaries."""

    answer: str
    summaries: tuple[SourceSummary, ...]


class AggregativeSynthesizer:
    """Map over source groups, then reduce into one cited answer."""

    def __init__(self, llm: LLM, *, max_groups: int = 6) -> None:
        self._llm = llm
        self._max_groups = max_groups

    def synthesize(self, question: str, evidence: Sequence[Evidence]) -> AggregativeResult:
        groups: dict[str, list[Evidence]] = {}
        for item in evidence:
            groups.setdefault(item.document_id or "unknown", []).append(item)
        selected = list(groups.items())[: self._max_groups]

        summaries: list[SourceSummary] = []
        for document_id, items in selected:
            block = "\n".join(f"[{item.id}] {item.text}" for item in items)
            summary = self._llm.complete(
                [
                    Message("system", _MAP_PROMPT),
                    Message(
                        "user",
                        f"Question: {question}\nSource: {document_id}\nEvidence:\n{block}",
                    ),
                ],
                max_tokens=250,
            )
            summaries.append(
                SourceSummary(
                    document_id=document_id,
                    evidence_ids=tuple(item.id for item in items),
                    summary=summary,
                )
            )

        combined = "\n\n".join(
            f"Source {index + 1} ({summary.document_id}):\n{summary.summary}"
            for index, summary in enumerate(summaries)
        )
        answer = self._llm.complete(
            [
                Message("system", _REDUCE_PROMPT),
                Message(
                    "user",
                    f"Question: {question}\n\nPer-source summaries:\n{combined}\n\n"
                    "Write the final synthesis with [E#] citations.",
                ),
            ],
            max_tokens=600,
        )
        return AggregativeResult(answer=answer, summaries=tuple(summaries))
