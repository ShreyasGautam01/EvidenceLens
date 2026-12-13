"""Dependent multi-hop retrieval.

Decomposition alone (multi-query) retrieves every sub-question from its
original wording. A dependent hop feeds the finding of earlier hops into
the query of later ones, so the second step can refer to what the first
step discovered.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evidencelens.generate.llm import LLM, Message
from evidencelens.retrieve.fusion import RetrievedUnit, merge_units
from evidencelens.retrieve.retriever import HybridRetriever

_FINDING_PROMPT = (
    "You extract the one finding needed to continue a multi-step search. "
    "Given the original question, a sub-question and retrieved passages, "
    "reply with one short sentence. Reply NONE if the passages add nothing."
)


@dataclass(frozen=True)
class Hop:
    """One retrieval step in a multi-hop chain."""

    step: int
    query: str
    depends_on: tuple[int, ...]
    units: int
    finding: str | None


@dataclass(frozen=True)
class HopResult:
    """Merged evidence plus the record of every hop."""

    units: tuple[RetrievedUnit, ...]
    hops: tuple[Hop, ...]


class MultiHopExecutor:
    """Runs sub-queries sequentially, feeding earlier findings forward."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        *,
        max_hops: int = 3,
        units_per_hop: int = 4,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._max_hops = max_hops
        self._units_per_hop = units_per_hop

    def run(
        self,
        question: str,
        sub_queries: Sequence[str],
        *,
        candidate_k: int = 50,
        collection_id: str | None = None,
    ) -> HopResult:
        planned = list(dict.fromkeys(sub_queries))[: self._max_hops]
        findings: list[str] = []
        groups: list[list[RetrievedUnit]] = []
        hops: list[Hop] = []

        for step, sub_query in enumerate(planned):
            query = sub_query
            if findings:
                query = f"{sub_query}\nKnown so far: {' '.join(findings)}"
            units = self._retriever.retrieve(
                query,
                candidate_k=candidate_k,
                limit=self._units_per_hop,
                collection_id=collection_id,
            )
            groups.append(units)

            finding: str | None = None
            if step < len(planned) - 1 and units:
                finding = self._extract_finding(question, sub_query, units)
                if finding:
                    findings.append(finding)
            hops.append(
                Hop(
                    step=step,
                    query=query,
                    depends_on=tuple(range(step)),
                    units=len(units),
                    finding=finding,
                )
            )

        return HopResult(units=tuple(merge_units(groups)), hops=tuple(hops))

    def _extract_finding(
        self, question: str, sub_query: str, units: Sequence[RetrievedUnit]
    ) -> str | None:
        passages = "\n".join(f"- {unit.text[:400]}" for unit in units[:3])
        prompt = f"Original question: {question}\nSub-question: {sub_query}\nPassages:\n{passages}"
        try:
            response = self._llm.complete(
                [Message("system", _FINDING_PROMPT), Message("user", prompt)],
                max_tokens=120,
            )
        except Exception:  # a failed extraction must not abort retrieval
            return None
        text = response.strip()
        if not text or text.upper().startswith("NONE"):
            return None
        return text
