"""Tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from evidencelens.index.search import SearchHit
from evidencelens.retrieve.fusion import fuse_hits


def _hit(unit_id: str) -> SearchHit:
    return SearchHit(
        unit_id=unit_id,
        document_id="doc",
        text=unit_id,
        breadcrumb="breadcrumb",
        score=1.0,
        char_start=0,
        char_end=1,
        page_start=None,
        page_end=None,
    )


def test_combines_rankings_by_reciprocal_rank() -> None:
    fused = fuse_hits({"lexical": [_hit("a"), _hit("b")], "dense": [_hit("b"), _hit("c")]})
    assert [unit.unit_id for unit in fused] == ["b", "a", "c"]
    best = fused[0]
    assert best.ranks == {"lexical": 2, "dense": 1}
    assert best.fused_score == pytest.approx(1 / 62 + 1 / 61)


def test_empty_rankings() -> None:
    assert fuse_hits({}) == []
    assert fuse_hits({"lexical": []}) == []


def test_k_parameter_dampens_scores() -> None:
    default = fuse_hits({"lexical": [_hit("a")]})[0].fused_score
    wide = fuse_hits({"lexical": [_hit("a")]}, k=1000)[0].fused_score
    assert default > wide
