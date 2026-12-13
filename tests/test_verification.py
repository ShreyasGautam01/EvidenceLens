"""Tests for claim support checking and verification policy."""

from __future__ import annotations

from evidencelens.generate.context import Evidence
from evidencelens.verify import (
    Claim,
    ClaimAssessment,
    Confidence,
    LLMClaimVerifier,
    Verdict,
    VerificationMode,
    VerificationPolicy,
    build_report,
)
from tests.fakes import ScriptedLLM


def _evidence() -> dict[str, Evidence]:
    return {
        "E1": Evidence(
            id="E1",
            unit_id="u1",
            text="Hybrid retrieval fuses signals.",
            breadcrumb="Doc",
            page_start=None,
            page_end=None,
            score=1.0,
        )
    }


def _claim(text: str = "Hybrid retrieval fuses signals [E1].") -> Claim:
    return Claim(text=text, citations=("E1",))


def test_llm_verifier_parses_supported_verdict() -> None:
    llm = ScriptedLLM(
        ['[{"claim_index": 0, "verdict": "supported", "confidence": 0.9, "rationale": "E1"}]']
    )
    assessments = LLMClaimVerifier(llm).verify([_claim()], _evidence())
    assert assessments[0].verdict is Verdict.SUPPORTED
    assert assessments[0].confidence == 0.9


def test_missing_verdict_defaults_to_unsupported() -> None:
    llm = ScriptedLLM(['[{"claim_index": 5, "verdict": "supported", "confidence": 1.0}]'])
    assessments = LLMClaimVerifier(llm).verify([_claim()], _evidence())
    assert assessments[0].verdict is Verdict.UNSUPPORTED


def test_malformed_json_defaults_to_unsupported() -> None:
    llm = ScriptedLLM(["not json"])
    assessments = LLMClaimVerifier(llm).verify([_claim()], _evidence())
    assert assessments[0].verdict is Verdict.UNSUPPORTED


def test_invalid_verdict_name_defaults_to_unsupported() -> None:
    llm = ScriptedLLM(['[{"claim_index": 0, "verdict": "maybe", "confidence": 0.5}]'])
    assessments = LLMClaimVerifier(llm).verify([_claim()], _evidence())
    assert assessments[0].verdict is Verdict.UNSUPPORTED


def test_report_confidence_and_strict_abstention() -> None:
    assessments = [
        ClaimAssessment(_claim("a"), Verdict.SUPPORTED, 0.9),
        ClaimAssessment(_claim("b"), Verdict.UNSUPPORTED, 0.1),
    ]
    report = build_report(
        assessments,
        VerificationPolicy(mode=VerificationMode.STRICT, min_support_ratio=0.6),
    )
    assert report.support_ratio == 0.5
    assert report.confidence is Confidence.LOW
    assert report.abstain is True


def test_high_confidence_without_conflicts() -> None:
    assessments = [
        ClaimAssessment(_claim(str(index)), Verdict.SUPPORTED, 0.9) for index in range(4)
    ]
    report = build_report(assessments, VerificationPolicy())
    assert report.confidence is Confidence.HIGH
    assert report.abstain is False


def test_contradiction_forces_strict_abstention() -> None:
    assessment = ClaimAssessment(_claim("wrong"), Verdict.CONTRADICTED, 0.9)
    report = build_report([assessment], VerificationPolicy(mode=VerificationMode.STRICT))
    assert report.conflicts == ("wrong",)
    assert report.abstain is True


def test_basic_mode_never_abstains() -> None:
    assessment = ClaimAssessment(_claim("wrong"), Verdict.CONTRADICTED, 0.9)
    report = build_report([assessment], VerificationPolicy(mode=VerificationMode.BASIC))
    assert report.abstain is False


def test_empty_assessments_are_fully_supported() -> None:
    report = build_report([], VerificationPolicy())
    assert report.support_ratio == 1.0
