"""Tests for dependent multi-hop retrieval."""

from __future__ import annotations

from evidencelens.reason.multihop import MultiHopExecutor
from evidencelens.retrieve.fusion import RetrievedUnit
from tests.fakes import ScriptedLLM


class RecordingRetriever:
    """Retriever double that records every query it receives."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(
        self,
        query: str,
        *,
        candidate_k: int = 50,
        limit: int = 10,
        collection_id: str | None = None,
    ) -> list[RetrievedUnit]:
        self.queries.append(query)
        return [
            RetrievedUnit(
                unit_id=f"u{len(self.queries)}",
                document_id="d",
                text=f"passage for {query}",
                breadcrumb="Doc",
                char_start=0,
                char_end=1,
                page_start=None,
                page_end=None,
                fused_score=1.0,
                ranks={},
            )
        ]


def test_findings_feed_later_queries() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM(["The dataset is CIFAR-10."])
    result = MultiHopExecutor(retriever, llm, max_hops=3, units_per_hop=2).run(  # type: ignore[arg-type]
        "Which dataset was used by the best method?",
        ("find the best method", "find its dataset"),
    )

    assert len(result.hops) == 2
    assert result.hops[0].finding == "The dataset is CIFAR-10."
    assert retriever.queries[0] == "find the best method"
    assert "Known so far" in retriever.queries[1]
    assert "The dataset is CIFAR-10." in retriever.queries[1]
    assert len(llm.calls) == 1  # no finding extraction after the last hop
    assert result.units


def test_max_hops_is_enforced() -> None:
    retriever = RecordingRetriever()
    result = MultiHopExecutor(retriever, ScriptedLLM(["f1", "f2"]), max_hops=2).run(  # type: ignore[arg-type]
        "q", ("a", "b", "c")
    )
    assert len(result.hops) == 2
    assert len(retriever.queries) == 2


def test_none_finding_is_not_carried() -> None:
    retriever = RecordingRetriever()
    MultiHopExecutor(retriever, ScriptedLLM(["NONE"])).run("q", ("a", "b"))  # type: ignore[arg-type]
    assert "Known so far" not in retriever.queries[1]


def test_finding_failure_is_tolerated() -> None:
    retriever = RecordingRetriever()
    result = MultiHopExecutor(retriever, ScriptedLLM([])).run("q", ("a", "b"))  # type: ignore[arg-type]
    assert result.hops[0].finding is None
    assert len(result.hops) == 2
