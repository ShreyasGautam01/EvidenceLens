"""Tests for claim splitting."""

from __future__ import annotations

from evidencelens.verify.claims import split_claims


def test_splits_sentences_and_keeps_citations() -> None:
    claims = split_claims("First claim [E1]. Second claim [E2]!")
    assert [claim.text for claim in claims] == ["First claim [E1].", "Second claim [E2]!"]
    assert claims[0].citations == ("E1",)
    assert claims[1].citations == ("E2",)


def test_splits_bullets() -> None:
    claims = split_claims("- one [E1]\n- two [E2]\n")
    assert len(claims) == 2


def test_empty_answer_has_no_claims() -> None:
    assert split_claims("  \n ") == ()


def test_claim_without_citation() -> None:
    claims = split_claims("A transition sentence.")
    assert claims[0].citations == ()
