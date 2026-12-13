"""Answer orchestration: plan, retrieve, assemble, generate and trace."""

from __future__ import annotations

from dataclasses import dataclass

from evidencelens.generate.citations import parse_citations, unknown_citations
from evidencelens.generate.context import Evidence, assemble_evidence
from evidencelens.generate.llm import LLM
from evidencelens.generate.prompts import build_messages
from evidencelens.models.trace import TraceStatus
from evidencelens.reason.planner import HeuristicPlanner, QueryPlanner
from evidencelens.reason.query import QueryType
from evidencelens.retrieve.fusion import merge_units
from evidencelens.retrieve.mmr import mmr_select
from evidencelens.retrieve.retriever import HybridRetriever
from evidencelens.store.database import Database
from evidencelens.tracing import TraceRecorder

ABSTENTION_MESSAGE = (
    "I could not find enough evidence in the indexed documents to answer this question."
)

_DIVERSITY_TYPES = (QueryType.COMPARATIVE, QueryType.AGGREGATIVE)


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
        planner: QueryPlanner | None = None,
        use_mmr: bool = True,
        context_budget_tokens: int = 3000,
        candidate_k: int = 50,
    ) -> None:
        self._database = database
        self._retriever = retriever
        self._llm = llm
        self._planner = planner if planner is not None else HeuristicPlanner()
        self._use_mmr = use_mmr
        self._context_budget = context_budget_tokens
        self._candidate_k = candidate_k

    def answer(self, question: str, *, top_k: int = 8) -> AnswerResult:
        """Answer one question, persisting an inspectable trace."""
        recorder = TraceRecorder(self._database, question)
        try:
            with recorder.stage("plan") as data:
                plan = self._planner.plan(question)
                data["type"] = plan.type.value
                data["sub_queries"] = list(plan.sub_queries)
                data["rationale"] = plan.rationale

            with recorder.stage("retrieval") as data:
                groups = [
                    self._retriever.retrieve(sub_query, candidate_k=self._candidate_k, limit=top_k)
                    for sub_query in plan.sub_queries
                ]
                merged = merge_units(groups)
                diverse = self._use_mmr and plan.type in _DIVERSITY_TYPES
                if diverse:
                    merged = mmr_select(merged, limit=max(top_k, 1))
                data["sub_queries"] = [
                    {"query": sub_query, "units": len(group)}
                    for sub_query, group in zip(plan.sub_queries, groups, strict=True)
                ]
                data["merged"] = len(merged)
                data["mmr"] = diverse
                data["top"] = [
                    {
                        "unit_id": unit.unit_id,
                        "score": round(unit.score, 4),
                        "ranks": unit.ranks,
                    }
                    for unit in merged[:10]
                ]

            with recorder.stage("context") as data:
                evidence = assemble_evidence(merged, budget_tokens=self._context_budget)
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
                messages = build_messages(question, evidence, task=plan.type.value)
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
