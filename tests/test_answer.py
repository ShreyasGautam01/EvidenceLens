"""Tests for the answer orchestration service."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.answer import AnswerService
from evidencelens.errors import ConversationError, GenerationError
from evidencelens.generate.llm import Message
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.reason import ConversationStore
from evidencelens.retrieve import HybridRetriever
from evidencelens.store.database import Database
from evidencelens.tracing import load_trace
from evidencelens.verify import VerificationMode
from tests.fakes import BagOfWordsEmbedder, KeywordReranker, ScriptedLLM

VOCABULARY = [
    "retrieval",
    "lexical",
    "dense",
    "reranking",
    "evidence",
    "hybrid",
    "signals",
    "precision",
]

DOCUMENT = """# Retrieval

Hybrid retrieval fuses lexical and dense signals.

## Reranking

Reranking improves precision of retrieved evidence.
"""


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "paper.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=64).index_document(
        ingested.document_id
    )
    return database


def _service(database: Database, llm: ScriptedLLM) -> AnswerService:
    retriever = HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY), KeywordReranker())
    return AnswerService(
        database,
        retriever,
        llm,
        verification=VerificationMode.OFF,
        context_budget_tokens=1000,
    )


def test_answers_with_citations_and_full_trace(database: Database) -> None:
    llm = ScriptedLLM(["Hybrid retrieval fuses signals [E1]."])
    result = _service(database, llm).answer("What does hybrid retrieval do?", top_k=4)

    assert result.status.value == "succeeded"
    assert result.citations == ("E1",)
    assert result.evidence
    assert len(llm.calls) == 1

    trace = load_trace(database, result.trace_id)
    assert trace is not None
    assert [stage.name for stage in trace.stages] == [
        "manifest",
        "plan",
        "retrieval",
        "expansion",
        "context",
        "generation",
        "citation_check",
    ]
    assert trace.answer == "Hybrid retrieval fuses signals [E1]."
    manifest = trace.stages[0].data
    assert manifest["trace_schema"] == 1
    assert manifest["llm_model"] == "test/scripted"
    assert manifest["index_generation"] is not None
    assert manifest["prompt_version"] == "1"


def test_comparative_question_searches_both_topics(database: Database) -> None:
    llm = ScriptedLLM(
        ["Hybrid retrieval fuses signals [E1], while reranking improves precision [E2]."]
    )
    result = _service(database, llm).answer("compare hybrid retrieval and reranking", top_k=4)

    assert result.status.value == "succeeded"
    trace = load_trace(database, result.trace_id)
    assert trace is not None
    plan = trace.stages[1]
    assert plan.data["type"] == "comparative"
    assert plan.data["sub_queries"][0] == "compare hybrid retrieval and reranking"
    assert "hybrid retrieval" in plan.data["sub_queries"]
    assert "reranking" in plan.data["sub_queries"]
    retrieval = trace.stages[2]
    assert len(retrieval.data["sub_queries"]) == 3
    assert retrieval.data["mmr"] is True


def test_abstains_without_evidence_and_skips_llm(tmp_path: Path) -> None:
    database = Database(tmp_path / "empty" / "evidencelens.db")
    database.initialize()
    llm = ScriptedLLM([])
    retriever = HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY))

    result = AnswerService(database, retriever, llm).answer("anything")

    assert result.status.value == "abstained"
    assert llm.calls == []


def test_llm_failure_records_failed_trace(database: Database) -> None:
    class FailingLLM:
        @property
        def model_name(self) -> str:
            return "test/fail"

        def complete(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            max_tokens: int = 1024,
        ) -> str:
            raise GenerationError("boom")

    service = AnswerService(
        database,
        HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY)),
        FailingLLM(),
    )
    with pytest.raises(GenerationError):
        service.answer("What is hybrid retrieval?")

    with database.session() as conn:
        statuses = [row["status"] for row in conn.execute("SELECT status FROM traces")]
    assert statuses == ["failed"]


def _verifying_service(
    database: Database,
    llm: ScriptedLLM,
    mode: VerificationMode = VerificationMode.STRICT,
) -> AnswerService:
    retriever = HybridRetriever(database, BagOfWordsEmbedder(VOCABULARY), KeywordReranker())
    return AnswerService(
        database,
        retriever,
        llm,
        verification=mode,
        context_budget_tokens=1000,
    )


def _verdict(verdict: str, confidence: float = 0.9) -> str:
    return (
        f'[{{"claim_index": 0, "checks": [{{"evidence_id": "E1",'
        f' "verdict": "{verdict}", "confidence": {confidence},'
        f' "quote": "Hybrid retrieval fuses"}}]}}]'
    )


def test_verification_records_supported_claims(database: Database) -> None:
    llm = ScriptedLLM(["Hybrid retrieval fuses signals [E1].", _verdict("supported", 0.9)])
    result = _verifying_service(database, llm, VerificationMode.BASIC).answer(
        "What does hybrid retrieval do?"
    )
    assert result.verification is not None
    assert result.verification.supported == 1
    assert result.verification.support_tier.value == "high"
    assert result.status.value == "succeeded"
    assert "Note:" not in result.answer


def test_strict_mode_abstains_on_unsupported_claims(database: Database) -> None:
    llm = ScriptedLLM(["An unverifiable claim [E1].", _verdict("unsupported", 0.2)])
    result = _verifying_service(database, llm, VerificationMode.STRICT).answer(
        "What does hybrid retrieval do?"
    )
    assert result.status.value == "abstained"
    assert result.answer.startswith("I could not find")

    trace = load_trace(database, result.trace_id)
    assert trace is not None
    stage = trace.stages[-1]
    assert stage.name == "verification"
    assert stage.data["abstain"] is True


def test_basic_mode_annotates_low_support(database: Database) -> None:
    llm = ScriptedLLM(["An unverifiable claim [E1].", _verdict("unsupported", 0.2)])
    result = _verifying_service(database, llm, VerificationMode.BASIC).answer(
        "What does hybrid retrieval do?"
    )
    assert result.status.value == "succeeded"
    assert result.answer.endswith(
        "Note: some claims could not be verified against the cited evidence."
    )
    assert result.verification is not None
    assert result.verification.support_tier.value == "low"


def test_verifier_failure_marks_claims_unsupported(database: Database) -> None:
    llm = ScriptedLLM(["Hybrid retrieval fuses signals [E1]."])
    result = _verifying_service(database, llm, VerificationMode.BASIC).answer(
        "What does hybrid retrieval do?"
    )
    assert result.verification is not None
    assert result.verification.supported == 0
    assert result.status.value == "succeeded"


def test_invalid_citation_is_flagged(database: Database) -> None:
    llm = ScriptedLLM(["Hybrid retrieval fuses signals [E999]."])
    result = _service(database, llm).answer("What does hybrid retrieval do?")
    assert result.invalid_citations == ("E999",)
    assert "citations refer to evidence that was not provided" in result.answer


def test_multi_hop_question_uses_hop_strategy(database: Database) -> None:
    llm = ScriptedLLM(["Hybrid retrieval fuses signals [E1]."])
    result = _service(database, llm).answer(
        "What does hybrid retrieval do and then how is reranking evaluated?"
    )
    trace = load_trace(database, result.trace_id)
    assert trace is not None
    retrieval = trace.stages[2]
    assert retrieval.data["strategy"] == "multi_hop"


def test_aggregative_question_uses_map_reduce(database: Database) -> None:
    llm = ScriptedLLM(["source summary [E1]", "final synthesis [E1]"])
    result = _service(database, llm).answer("Summarize the main themes of the corpus")
    trace = load_trace(database, result.trace_id)
    assert trace is not None
    generation = next(stage for stage in trace.stages if stage.name == "generation")
    assert generation.data["strategy"] == "map_reduce"
    assert len(generation.data["summaries"]) == 1
    assert result.answer == "final synthesis [E1]"


def test_conversation_rewrites_follow_up(database: Database) -> None:
    store = ConversationStore(database)
    conversation_id = store.create()
    llm = ScriptedLLM(
        ["Hybrid retrieval fuses signals [E1].", "Reranking improves precision [E1]."]
    )
    service = _service(database, llm)

    service.answer("What does hybrid retrieval do?", conversation_id=conversation_id)
    second = service.answer("what about the second one?", conversation_id=conversation_id)

    trace = load_trace(database, second.trace_id)
    assert trace is not None
    plan = trace.stages[1]
    assert plan.data["effective_question"].startswith("what about the second one?")
    assert "Previous question: What does hybrid retrieval do?" in plan.data["effective_question"]

    history = store.history(conversation_id)
    assert [turn.question for turn in history] == [
        "What does hybrid retrieval do?",
        "what about the second one?",
    ]


def test_unknown_conversation_fails(database: Database) -> None:
    with pytest.raises(ConversationError):
        _service(database, ScriptedLLM([])).answer("question", conversation_id="conv_missing")
