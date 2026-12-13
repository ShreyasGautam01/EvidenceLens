"""Tests for citation parsing."""

from __future__ import annotations

from evidencelens.generate.citations import parse_citations, unknown_citations


def test_parse_unique_citations_in_first_use_order() -> None:
    assert parse_citations("A [E2]. B [E1]. C [E2].") == ["E2", "E1"]


def test_parse_handles_multi_digit_ids() -> None:
    assert parse_citations("see [E10] and [E2]") == ["E10", "E2"]


def test_no_citations() -> None:
    assert parse_citations("plain answer") == []


def test_unknown_citations() -> None:
    assert unknown_citations("x [E1] y [E3]", ["E1", "E2"]) == ["E3"]
