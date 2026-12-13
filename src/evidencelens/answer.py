"""Answer orchestration: retrieve, assemble, generate and trace."""

from __future__ import annotations

from dataclasses import dataclass

from evidencelens.generate.citations import parse_citations, unknown_citations
from evidencelens.generate.context import Evidence, assemble_evidence
from evidencelens.generate.llm import LLM
from evidencelens.generate.prompts import build_messages
from evidencelens.models.trace import TraceStatus
from evidencelens.retrieve.retriever import HybridRetriever
from evidencelens.store.database import Database
from evidencelens.tracing import TraceRecorder

ABSTENTION_MESSAGE = (
    "I could not find enough evidence in the indexed documents to answer this question."
)


@dataclass(frozen=True)
class AnswerResult:
    """A grounded answer plus everything needed to inspect it."""

    answer: str
    trace_id: str
    status: TraceStatus
    evidence: tuple[Evidence, ...]
    citations: tuple[str, ...]


class AnswerService:
    """End-to-end question answering over the indexed corpus."""

    def __init__(
        self,
        database: Database,
        retriever: HybridRetriever,
        llm: LLM,
        *,
        context_budget_tokens: int = 3000,
        candidate_k: int = 50,
    ) -> None:
        self._database = database
        self._retriever = retriever
        self._llm = llm
        self._context_budget = context_budget_tokens
        self._candidate_k = candidate_k

    def answer(self, question: str, *, top_k: int = 8) -> AnswerResult:
        """Answer one question, persisting an inspectable trace."""
        recorder = TraceRecorder(self._database, question)
        try:
            with recorder.stage("retrieval") as data:
                units = self._retriever.retrieve(
                    question, candidate_k=self._candidate_k, limit=top_k
                )
                data["units"] = len(units)
                data["top"] = [
                    {
                        "unit_id": unit.unit_id,
                        "score": round(unit.score, 4),
                        "ranks": unit.ranks,
                    }
                    for unit in units[:10]
                ]

            with recorder.stage("context") as data:
                evidence = assemble_evidence(units, budget_tokens=self._context_budget)
                data["evidence"] = [item.id for item in evidence]
                data["unit_ids"] = [item.unit_id for item in evidence]

            if not evidence:
                trace_id = recorder.finish(answer=ABSTENTION_MESSAGE, status=TraceStatus.ABSTAINED)
                return AnswerResult(
                    answer=ABSTENTION_MESSAGE,
                    trace_id=trace_id,
                    status=TraceStatus.ABSTAINED,
                    evidence=(),
                    citations=(),
                )

            with recorder.stage("generation") as data:
                messages = build_messages(question, evidence)
                answer = self._llm.complete(messages)
                data["model"] = self._llm.model_name

            with recorder.stage("citation_check") as data:
                citations = parse_citations(answer)
                unknown = unknown_citations(answer, [item.id for item in evidence])
                data["citations"] = citations
                data["unknown"] = unknown
        except Exception:
            recorder.finish(answer=None, status=TraceStatus.FAILED)
            raise

        trace_id = recorder.finish(answer=answer)
        return AnswerResult(
            answer=answer,
            trace_id=trace_id,
            status=TraceStatus.SUCCEEDED,
            evidence=tuple(evidence),
            citations=tuple(citations),
        )
