"""Tests for claim support checking and verification policy."""

from __future__ import annotations

import json

from evidencelens.generate.context import Evidence
from evidencelens.verify import (
    Claim,
    ClaimAssessment,
    LLMClaimVerifier,
    SupportTier,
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
            text="Model A reached 85% recall.",
            breadcrumb="Results",
            page_start=1,
            page_end=1,
            score=1.0,
        ),
        "E2": Evidence(
            id="E2",
            unit_id="u2",
            text="Model B reached 95% recall.",
            breadcrumb="Results",
            page_start=1,
            page_end=1,
            score=0.9,
        ),
    }


def _claim(text: str = "Model A achieved 95% recall [E1].") -> Claim:
    return Claim(text=text, citations=("E1",))


def _verdict_response(
    verdict: str = "supported",
    confidence: float = 0.9,
    *,
    evidence_id: str = "E1",
    independent: tuple[str, ...] = (),
    quote: str = "Model A reached 85% recall",
) -> str:
    return json.dumps(
        [
            {
                "claim_index": 0,
                "checks": [
                    {
                        "evidence_id": evidence_id,
                        "verdict": verdict,
                        "confidence": confidence,
                        "quote": quote,
                        "rationale": "test",
                    }
                ],
                "independent_support": list(independent),
                "contradictions": [],
            }
        ]
    )


def test_cited_evidence_must_support_the_claim() -> None:
    # E1 says 85% but the claim says 95%; E2 says 95% but is not cited.
    llm = ScriptedLLM([_verdict_response("unsupported", 0.2, independent=("E2",))])
    assessment = LLMClaimVerifier(llm).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.UNSUPPORTED
    assert assessment.attribution_error


def test_contradicted_cited_evidence() -> None:
    llm = ScriptedLLM([_verdict_response("contradicted", 0.8)])
    assessment = LLMClaimVerifier(llm).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.CONTRADICTED


def test_verdict_for_non_cited_evidence_is_ignored() -> None:
    response = (
        '[{"claim_index": 0, "checks": [{"evidence_id": "E2",'
        ' "verdict": "supported", "confidence": 1.0}]}]'
    )
    assessment = LLMClaimVerifier(ScriptedLLM([response])).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.UNSUPPORTED
    assert assessment.checks == ()


def test_unknown_citation_is_invalid() -> None:
    assessment = LLMClaimVerifier(ScriptedLLM([_verdict_response()])).verify(
        [Claim("Claim [E999].", ("E999",))], _evidence()
    )[0]
    assert assessment.verdict is Verdict.UNSUPPORTED
    assert assessment.invalid_citations == ("E999",)


def test_claim_without_citation_is_unsupported() -> None:
    assessment = LLMClaimVerifier(ScriptedLLM([_verdict_response()])).verify(
        [Claim("A factual claim.", ())], _evidence()
    )[0]
    assert assessment.verdict is Verdict.UNSUPPORTED


def test_malformed_json_defaults_to_unsupported() -> None:
    assessment = LLMClaimVerifier(ScriptedLLM(["not json"])).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.UNSUPPORTED


def test_verifier_error_defaults_to_unsupported() -> None:
    assessment = LLMClaimVerifier(ScriptedLLM([])).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.UNSUPPORTED


def test_report_tier_and_strict_abstention() -> None:
    assessments = [
        ClaimAssessment(_claim("a"), Verdict.SUPPORTED, 0.9),
        ClaimAssessment(_claim("b"), Verdict.UNSUPPORTED, 0.1),
    ]
    report = build_report(
        assessments,
        VerificationPolicy(mode=VerificationMode.STRICT, min_support_ratio=0.6),
    )
    assert report.support_ratio == 0.5
    assert report.support_tier is SupportTier.LOW
    assert report.abstain is True


def test_high_tier_without_conflicts() -> None:
    assessments = [
        ClaimAssessment(_claim(str(index)), Verdict.SUPPORTED, 0.9) for index in range(4)
    ]
    report = build_report(assessments, VerificationPolicy())
    assert report.support_tier is SupportTier.HIGH
    assert report.abstain is False


def test_contradiction_forces_strict_abstention() -> None:
    assessment = ClaimAssessment(_claim("wrong"), Verdict.CONTRADICTED, 0.9)
    report = build_report([assessment], VerificationPolicy(mode=VerificationMode.STRICT))
    assert report.conflicts == ("wrong",)
    assert report.abstain is True


def test_attribution_error_forces_strict_abstention() -> None:
    assessment = ClaimAssessment(
        _claim("misattributed"),
        Verdict.UNSUPPORTED,
        0.4,
        independent_support=("E2",),
    )
    report = build_report([assessment], VerificationPolicy(mode=VerificationMode.STRICT))
    assert report.attribution_errors == ("misattributed",)
    assert report.abstain is True


def test_basic_mode_never_abstains() -> None:
    assessment = ClaimAssessment(_claim("wrong"), Verdict.CONTRADICTED, 0.9)
    report = build_report([assessment], VerificationPolicy(mode=VerificationMode.BASIC))
    assert report.abstain is False


def test_empty_assessments_are_fully_supported() -> None:
    report = build_report([], VerificationPolicy())
    assert report.support_ratio == 1.0


def test_supported_without_quote_is_discarded() -> None:
    llm = ScriptedLLM([_verdict_response("supported", quote="")])
    assessment = LLMClaimVerifier(llm).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.UNSUPPORTED


def test_fabricated_quote_is_discarded() -> None:
    llm = ScriptedLLM([_verdict_response("supported", quote="Model A reached 99% recall")])
    assessment = LLMClaimVerifier(llm).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.UNSUPPORTED


def test_verbatim_quote_is_accepted() -> None:
    llm = ScriptedLLM([_verdict_response("supported", quote="Model A reached 85% recall")])
    assessment = LLMClaimVerifier(llm).verify([_claim()], _evidence())[0]
    assert assessment.verdict is Verdict.SUPPORTED
