"""Tests for evidence selection and context budgeting."""

from __future__ import annotations

from evidencelens.generate.context import assemble_evidence
from evidencelens.retrieve.fusion import RetrievedUnit


def _unit(unit_id: str, text: str, score: float, breadcrumb: str = "Doc") -> RetrievedUnit:
    return RetrievedUnit(
        unit_id=unit_id,
        document_id="doc",
        text=text,
        breadcrumb=breadcrumb,
        char_start=0,
        char_end=len(text),
        page_start=1,
        page_end=1,
        fused_score=score,
        ranks={},
    )


def test_orders_by_score_and_assigns_ids() -> None:
    evidence = assemble_evidence([_unit("u1", "low", 0.1), _unit("u2", "high", 0.9)])
    assert [item.unit_id for item in evidence] == ["u2", "u1"]
    assert [item.id for item in evidence] == ["E1", "E2"]


def test_deduplicates_equivalent_text() -> None:
    evidence = assemble_evidence([_unit("u1", "same text", 0.9), _unit("u2", "Same   text", 0.8)])
    assert len(evidence) == 1
    assert evidence[0].unit_id == "u1"


def test_respects_budget_but_keeps_first_item() -> None:
    long_text = "word " * 500
    evidence = assemble_evidence(
        [_unit("u1", long_text, 0.9), _unit("u2", "small", 0.8)], budget_tokens=10
    )
    assert len(evidence) == 1
    assert evidence[0].unit_id == "u1"


def test_skips_oversized_items_when_budget_remains() -> None:
    long_text = "word " * 300
    evidence = assemble_evidence(
        [_unit("u1", "tiny", 0.9), _unit("u2", long_text, 0.8), _unit("u3", "also tiny", 0.7)],
        budget_tokens=40,
    )
    assert [item.unit_id for item in evidence] == ["u1", "u3"]


def test_preserve_order_keeps_input_order() -> None:
    evidence = assemble_evidence(
        [_unit("u1", "low", 0.1), _unit("u2", "high", 0.9)], preserve_order=True
    )
    assert [item.unit_id for item in evidence] == ["u1", "u2"]


def test_custom_token_counter_limits_selection() -> None:
    class FixedCounter:
        name = "fixed-100"

        def count(self, text: str) -> int:
            return 100

    evidence = assemble_evidence(
        [_unit("u1", "a", 0.9), _unit("u2", "b", 0.8)],
        budget_tokens=150,
        counter=FixedCounter(),
    )
    # The first item is always kept (documented soft-budget policy); the
    # second cannot fit.
    assert [item.unit_id for item in evidence] == ["u1"]
