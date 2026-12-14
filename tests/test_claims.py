"""Tests for claim extraction."""

from __future__ import annotations

from evidencelens.verify.claims import LLMClaimExtractor, split_claims
from tests.fakes import ScriptedLLM


def test_splits_sentences_and_keeps_citations() -> None:
    claims = split_claims("First claim [E1]. Second claim [E2]!")
    assert [claim.text for claim in claims] == ["First claim [E1].", "Second claim [E2]!"]
    assert claims[0].citations == ("E1",)
    assert claims[1].citations == ("E2",)


def test_splits_bullets() -> None:
    claims = split_claims("- one claim about retrieval [E1]\n- two claims about fusion [E2]\n")
    assert len(claims) == 2


def test_empty_answer_has_no_claims() -> None:
    assert split_claims("  \n ") == ()


def test_long_uncited_claim_is_kept() -> None:
    claims = split_claims("Hybrid retrieval improves precision significantly.")
    assert len(claims) == 1
    assert claims[0].citations == ()


def test_short_uncited_fragment_is_dropped() -> None:
    assert split_claims("A transition sentence.") == ()


def test_discourse_preamble_is_removed() -> None:
    claims = split_claims("Based on the provided evidence, hybrid retrieval is best [E1].")
    assert claims[0].text == "hybrid retrieval is best [E1]."
    assert claims[0].citations == ("E1",)


def test_markdown_is_stripped() -> None:
    claims = split_claims("**Hybrid retrieval** improves `precision` substantially.")
    assert "**" not in claims[0].text
    assert "`" not in claims[0].text


def test_short_fragment_merges_forward() -> None:
    claims = split_claims("Yes. Hybrid retrieval improves precision [E1].")
    assert len(claims) == 1
    assert claims[0].text.startswith("Yes. Hybrid retrieval")
    assert claims[0].citations == ("E1",)


def test_llm_extractor_parses_json() -> None:
    llm = ScriptedLLM(
        ['[{"text": "Hybrid retrieval improves precision [E1].", "citations": ["E1"]}]']
    )
    claims = LLMClaimExtractor(llm).extract("Hybrid retrieval improves precision [E1].")
    assert claims[0].text == "Hybrid retrieval improves precision [E1]."
    assert claims[0].citations == ("E1",)


def test_llm_extractor_falls_back_on_garbage() -> None:
    answer = "Hybrid retrieval improves precision significantly."
    claims = LLMClaimExtractor(ScriptedLLM(["not json"])).extract(answer)
    assert claims == split_claims(answer)
