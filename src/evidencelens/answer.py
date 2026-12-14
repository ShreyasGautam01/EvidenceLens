"""Answer orchestration: plan, retrieve, assemble, generate, verify and trace."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from evidencelens import __version__
from evidencelens.errors import ConversationError
from evidencelens.generate.aggregate import AggregativeSynthesizer
from evidencelens.generate.citations import parse_citations, unknown_citations
from evidencelens.generate.context import Evidence, assemble_evidence, evidence_cost
from evidencelens.generate.llm import LLM
from evidencelens.generate.prompts import build_messages
from evidencelens.generate.tokens import ApproximateTokenCounter, TokenCounter
from evidencelens.index.generations import active_generation
from evidencelens.models.trace import TraceStatus
from evidencelens.reason.conversation import (
    ConversationStore,
    HeuristicRewriter,
    QueryRewriter,
)
from evidencelens.reason.multihop import MultiHopExecutor
from evidencelens.reason.planner import HeuristicPlanner, QueryPlanner
from evidencelens.reason.query import QueryType
from evidencelens.retrieve.expansion import expand_context
from evidencelens.retrieve.fusion import merge_units
from evidencelens.retrieve.mmr import mmr_select
from evidencelens.retrieve.retriever import HybridRetriever
from evidencelens.store.database import Database
from evidencelens.tracing import TraceRecorder
from evidencelens.verify.claims import ClaimExtractor, HeuristicClaimExtractor
from evidencelens.verify.policy import (
    VerificationMode,
    VerificationPolicy,
    VerificationReport,
    build_report,
)
from evidencelens.verify.support import ClaimVerifier, LLMClaimVerifier

ABSTENTION_MESSAGE = (
    "I could not find enough evidence in the indexed documents to answer this question."
)
UNVERIFIED_NOTE = "\n\nNote: some claims could not be verified against the cited evidence."
INVALID_CITATION_NOTE = "\n\nNote: some citations refer to evidence that was not provided."

_DIVERSITY_TYPES = (QueryType.COMPARATIVE, QueryType.AGGREGATIVE)


@dataclass(frozen=True)
class AnswerResult:
    """A grounded answer plus everything needed to inspect it."""

    answer: str
    trace_id: str
    status: TraceStatus
    evidence: tuple[Evidence, ...]
    citations: tuple[str, ...]
    verification: VerificationReport | None = None
    invalid_citations: tuple[str, ...] = ()


class AnswerService:
    """End-to-end question answering over the indexed corpus."""

    def __init__(
        self,
        database: Database,
        retriever: HybridRetriever,
        llm: LLM,
        *,
        planner: QueryPlanner | None = None,
        verifier: ClaimVerifier | None = None,
        rewriter: QueryRewriter | None = None,
        claim_extractor: ClaimExtractor | None = None,
        verification: VerificationMode = VerificationMode.BASIC,
        min_support_ratio: float = 0.6,
        use_mmr: bool = True,
        expand_context: bool = True,
        max_expansions: int = 2,
        expansion_budget_tokens: int = 400,
        token_counter: TokenCounter | None = None,
        multi_hop: bool = True,
        max_hops: int = 3,
        map_reduce: bool = True,
        context_budget_tokens: int = 3000,
        candidate_k: int = 50,
    ) -> None:
        self._database = database
        self._retriever = retriever
        self._llm = llm
        self._planner = planner if planner is not None else HeuristicPlanner()
        self._verifier = verifier
        self._rewriter = rewriter if rewriter is not None else HeuristicRewriter()
        self._claim_extractor = (
            claim_extractor if claim_extractor is not None else HeuristicClaimExtractor()
        )
        self._verification = verification
        self._policy = VerificationPolicy(mode=verification, min_support_ratio=min_support_ratio)
        self._use_mmr = use_mmr
        self._expand_context = expand_context
        self._max_expansions = max_expansions
        self._expansion_budget = expansion_budget_tokens
        self._token_counter = token_counter or ApproximateTokenCounter()
        self._multi_hop = multi_hop
        self._max_hops = max_hops
        self._map_reduce = map_reduce
        self._context_budget = context_budget_tokens
        self._candidate_k = candidate_k

    def _manifest(self) -> dict[str, object]:
        """Reproducibility manifest recorded at the start of every trace."""
        with self._database.session() as conn:
            generation = active_generation(conn)
        return {
            "trace_schema": 1,
            "package_version": __version__,
            "llm_model": self._llm.model_name,
            "embedding_model": self._retriever.embedding_model,
            "reranker_model": self._retriever.reranker_model,
            "index_generation": generation.id if generation is not None else None,
            "index_config_hash": generation.config_hash if generation is not None else None,
            "planner": type(self._planner).__name__,
            "verification": self._verification.value,
            "mmr": self._use_mmr,
            "expansion": self._expand_context,
            "multi_hop": self._multi_hop,
            "max_hops": self._max_hops,
            "map_reduce": self._map_reduce,
            "token_counter": self._token_counter.name,
            "context_budget": self._context_budget,
            "candidate_k": self._candidate_k,
            "prompt_version": "1",
        }

    def answer(
        self,
        question: str,
        *,
        top_k: int = 8,
        collection_id: str | None = None,
        conversation_id: str | None = None,
    ) -> AnswerResult:
        """Answer one question, persisting an inspectable trace."""
        recorder = TraceRecorder(self._database, question)
        conversation: ConversationStore | None = None
        effective_question = question
        try:
            recorder.set_manifest(self._manifest())
            if conversation_id is not None:
                conversation = ConversationStore(self._database)
                if not conversation.exists(conversation_id):
                    raise ConversationError(f"conversation not found: {conversation_id}")
                effective_question = self._rewriter.rewrite(
                    question, conversation.history(conversation_id)
                )

            with recorder.stage("plan") as data:
                plan = self._planner.plan(effective_question)
                data["question"] = question
                data["effective_question"] = effective_question
                data["type"] = plan.type.value
                data["sub_queries"] = list(plan.sub_queries)
                data["rationale"] = plan.rationale

            with recorder.stage("retrieval") as data:
                if plan.type is QueryType.MULTI_HOP and self._multi_hop:
                    hop_result = MultiHopExecutor(
                        self._retriever, self._llm, max_hops=self._max_hops
                    ).run(
                        effective_question,
                        plan.sub_queries,
                        candidate_k=self._candidate_k,
                        collection_id=collection_id,
                    )
                    merged = list(hop_result.units)
                    data["strategy"] = "multi_hop"
                    data["hops"] = [asdict(hop) for hop in hop_result.hops]
                else:
                    groups = [
                        self._retriever.retrieve(
                            sub_query,
                            candidate_k=self._candidate_k,
                            limit=top_k,
                            collection_id=collection_id,
                        )
                        for sub_query in plan.sub_queries
                    ]
                    merged = merge_units(groups)
                    data["strategy"] = "single_pass"
                    data["sub_queries"] = [
                        {"query": sub_query, "units": len(group)}
                        for sub_query, group in zip(plan.sub_queries, groups, strict=True)
                    ]
                diverse = self._use_mmr and plan.type in _DIVERSITY_TYPES
                if diverse:
                    merged = mmr_select(merged, limit=max(top_k, 1))
                data["merged"] = len(merged)
                data["mmr"] = diverse
                data["collection_id"] = collection_id
                data["top"] = [
                    {
                        "unit_id": unit.unit_id,
                        "score": round(unit.score, 4),
                        "ranks": unit.ranks,
                    }
                    for unit in merged[:10]
                ]

            if self._expand_context and merged:
                with recorder.stage("expansion") as data:
                    expansion = expand_context(
                        self._database,
                        merged,
                        effective_question,
                        max_expansions=self._max_expansions,
                        budget_tokens=self._expansion_budget,
                    )
                    merged = list(expansion.units)
                    data["expanded"] = list(expansion.expanded)

            with recorder.stage("context") as data:
                evidence = assemble_evidence(
                    merged,
                    budget_tokens=self._context_budget,
                    counter=self._token_counter,
                    preserve_order=True,
                )
                used = sum(evidence_cost(item, self._token_counter) for item in evidence)
                data["evidence"] = [item.id for item in evidence]
                data["unit_ids"] = [item.unit_id for item in evidence]
                data["token_counter"] = self._token_counter.name
                data["budget"] = self._context_budget
                data["used_tokens"] = used
                data["budget_overflow"] = used > self._context_budget

            if not evidence:
                trace_id = recorder.finish(answer=ABSTENTION_MESSAGE, status=TraceStatus.ABSTAINED)
                if conversation is not None and conversation_id is not None:
                    conversation.append(conversation_id, question, ABSTENTION_MESSAGE, trace_id)
                return AnswerResult(
                    answer=ABSTENTION_MESSAGE,
                    trace_id=trace_id,
                    status=TraceStatus.ABSTAINED,
                    evidence=(),
                    citations=(),
                )

            with recorder.stage("generation") as data:
                if plan.type is QueryType.AGGREGATIVE and self._map_reduce:
                    aggregative = AggregativeSynthesizer(self._llm).synthesize(
                        effective_question, evidence
                    )
                    answer = aggregative.answer
                    data["strategy"] = "map_reduce"
                    data["summaries"] = [
                        {
                            "document_id": summary.document_id,
                            "evidence_ids": list(summary.evidence_ids),
                            "summary": summary.summary,
                        }
                        for summary in aggregative.summaries
                    ]
                else:
                    messages = build_messages(effective_question, evidence, task=plan.type.value)
                    answer = self._llm.complete(messages)
                    data["strategy"] = "single_pass"
                data["model"] = self._llm.model_name
                data["answer"] = answer

            with recorder.stage("citation_check") as data:
                citations = parse_citations(answer)
                unknown = unknown_citations(answer, [item.id for item in evidence])
                data["citations"] = citations
                data["unknown"] = unknown

            status = TraceStatus.SUCCEEDED
            notes: list[str] = []
            report: VerificationReport | None = None

            if self._verification is not VerificationMode.OFF:
                with recorder.stage("verification") as data:
                    verifier = self._verifier or LLMClaimVerifier(
                        self._llm,
                        check_conflicts=self._verification is VerificationMode.STRICT,
                    )
                    claims = self._claim_extractor.extract(answer)
                    assessments = verifier.verify(claims, {item.id: item for item in evidence})
                    report = build_report(assessments, self._policy)
                    data["claims"] = len(claims)
                    data["supported"] = report.supported
                    data["contradicted"] = report.contradicted
                    data["unsupported"] = report.unsupported
                    data["support_ratio"] = round(report.support_ratio, 4)
                    data["support_tier"] = report.support_tier.value
                    data["conflicts"] = list(report.conflicts)
                    data["attribution_errors"] = list(report.attribution_errors)
                    data["abstain"] = report.abstain
                    data["verdicts"] = [
                        {
                            "claim": item.claim.text[:160],
                            "verdict": item.verdict.value,
                            "confidence": round(item.confidence, 3),
                            "cited": list(item.claim.citations),
                            "invalid_citations": list(item.invalid_citations),
                            "independent_support": list(item.independent_support),
                        }
                        for item in assessments
                    ]
                    if report.abstain:
                        status = TraceStatus.ABSTAINED
                    elif self._verification is VerificationMode.BASIC and (
                        report.support_ratio < self._policy.min_support_ratio
                        or report.conflicts
                        or report.attribution_errors
                    ):
                        notes.append(UNVERIFIED_NOTE)

            if unknown:
                if self._verification is VerificationMode.STRICT:
                    status = TraceStatus.ABSTAINED
                else:
                    notes.append(INVALID_CITATION_NOTE)

            final_answer = (
                ABSTENTION_MESSAGE if status is TraceStatus.ABSTAINED else answer + "".join(notes)
            )
        except Exception:
            recorder.finish(answer=None, status=TraceStatus.FAILED)
            raise

        trace_id = recorder.finish(answer=final_answer, status=status)
        if conversation is not None and conversation_id is not None:
            conversation.append(conversation_id, question, final_answer, trace_id)
        return AnswerResult(
            answer=final_answer,
            trace_id=trace_id,
            status=status,
            evidence=tuple(evidence),
            citations=tuple(citations),
            verification=report,
            invalid_citations=tuple(unknown),
        )
