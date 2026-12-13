"""Tests for MMR diversity selection."""

from __future__ import annotations

from evidencelens.retrieve.fusion import RetrievedUnit
from evidencelens.retrieve.mmr import jaccard_similarity, mmr_select


def _unit(unit_id: str, text: str, score: float) -> RetrievedUnit:
    return RetrievedUnit(
        unit_id=unit_id,
        document_id="doc",
        text=text,
        breadcrumb="breadcrumb",
        char_start=0,
        char_end=len(text),
        page_start=None,
        page_end=None,
        fused_score=score,
        ranks={},
    )


def test_jaccard_similarity() -> None:
    assert jaccard_similarity("a b", "a b") == 1.0
    assert jaccard_similarity("a", "b") == 0.0
    assert jaccard_similarity("", "a") == 0.0
    assert jaccard_similarity("a b", "b c") == 1 / 3


def test_mmr_prefers_diverse_candidate() -> None:
    units = [
        _unit("u1", "dense retrieval improves precision", 1.0),
        _unit("u2", "dense retrieval improves precision", 0.9),
        _unit("u3", "citations ground answers in sources", 0.5),
    ]
    selected = mmr_select(units, 2, lambda_=0.5)
    assert [unit.unit_id for unit in selected] == ["u1", "u3"]


def test_mmr_returns_all_when_limit_exceeds_candidates() -> None:
    units = [_unit("u1", "a", 1.0), _unit("u2", "b", 0.5)]
    assert mmr_select(units, 5) == units


def test_mmr_zero_limit() -> None:
    assert mmr_select([_unit("u1", "a", 1.0)], 0) == []
