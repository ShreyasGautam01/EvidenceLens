"""Tests for map-reduce synthesis."""

from __future__ import annotations

from evidencelens.generate.aggregate import AggregativeSynthesizer
from evidencelens.generate.context import Evidence
from tests.fakes import ScriptedLLM


def _evidence(evidence_id: str, document_id: str | None, text: str) -> Evidence:
    return Evidence(
        id=evidence_id,
        unit_id=f"u-{evidence_id}",
        text=text,
        breadcrumb="Doc",
        page_start=None,
        page_end=None,
        score=1.0,
        document_id=document_id,
    )


def test_map_reduce_over_source_groups() -> None:
    llm = ScriptedLLM(
        ["source one summary [E1]", "source two summary [E2]", "final synthesis [E1][E2]"]
    )
    result = AggregativeSynthesizer(llm).synthesize(
        "what are the themes?",
        [_evidence("E1", "d1", "alpha"), _evidence("E2", "d2", "beta")],
    )
    assert [summary.document_id for summary in result.summaries] == ["d1", "d2"]
    assert result.answer == "final synthesis [E1][E2]"
    assert len(llm.calls) == 3


def test_max_groups_caps_map_calls() -> None:
    llm = ScriptedLLM(["s1", "s2", "final"])
    result = AggregativeSynthesizer(llm, max_groups=2).synthesize(
        "q",
        [
            _evidence("E1", "d1", "a"),
            _evidence("E2", "d2", "b"),
            _evidence("E3", "d3", "c"),
        ],
    )
    assert len(result.summaries) == 2
    assert len(llm.calls) == 3


def test_missing_document_id_groups_together() -> None:
    llm = ScriptedLLM(["s", "final"])
    result = AggregativeSynthesizer(llm).synthesize(
        "q",
        [_evidence("E1", None, "a"), _evidence("E2", None, "b")],
    )
    assert len(result.summaries) == 1
    assert result.summaries[0].document_id == "unknown"
