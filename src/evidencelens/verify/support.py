"""Claim-evidence support checking.

A verifier judges each claim against the evidence it actually cites. The
LLM verifier batches all claims of one answer into a single call and
parses the result defensively: anything missing or malformed is treated
as *unsupported*, never as supported by accident.

A claim citing ``E1`` can therefore never be approved by ``E2``. Non-cited
evidence is used only to diagnose attribution errors (the claim is true of
another passage but not of the one it cites).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol

from evidencelens.generate.context import Evidence
from evidencelens.generate.llm import LLM, Message
from evidencelens.verify.claims import Claim

_VERIFIER_PROMPT = (
    "You are a citation auditor. For each numbered claim, judge ONLY the evidence "
    "it cites. Verdicts: 'supported' (the cited evidence entails the claim), "
    "'contradicted' (the cited evidence explicitly asserts the OPPOSITE of the "
    "claim - not merely a different aspect, and not silence), 'unsupported' (the "
    "cited evidence does not establish it, including when it is silent or about a "
    "different operation). A claim with no citation cannot be supported. Every "
    "supported or contradicted verdict MUST include 'quote': an exact substring of "
    "the cited evidence that justifies the verdict; verdicts without a verbatim "
    "quote are discarded. Optionally list non-cited evidence that independently "
    "supports or contradicts the claim. Return JSON only: "
    '[{"claim_index": 0, "checks": [{"evidence_id": "E1", "verdict": '
    '"supported|contradicted|unsupported", "confidence": 0.0, "quote": "...", '
    '"rationale": "..."}], "independent_support": [], "contradictions": []}]'
)


class Verdict(StrEnum):
    """Outcome of checking one claim."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class EvidenceCheck:
    """The verifier's judgement of one cited evidence passage."""

    evidence_id: str
    verdict: Verdict
    confidence: float = 0.0
    rationale: str = ""
    quote: str = ""


@dataclass(frozen=True)
class ClaimAssessment:
    """Aggregated verdict for one claim."""

    claim: Claim
    verdict: Verdict
    confidence: float = 0.0
    checks: tuple[EvidenceCheck, ...] = ()
    invalid_citations: tuple[str, ...] = ()
    independent_support: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()

    @property
    def attribution_error(self) -> bool:
        """The claim is not supported by its citations but is by other evidence."""
        return self.verdict is not Verdict.SUPPORTED and bool(self.independent_support)


class ClaimVerifier(Protocol):
    """Anything that can assess claims against evidence."""

    def verify(
        self, claims: Sequence[Claim], evidence: Mapping[str, Evidence]
    ) -> list[ClaimAssessment]: ...


@dataclass(frozen=True)
class _ParsedAssessment:
    checks: tuple[EvidenceCheck, ...]
    independent_support: tuple[str, ...]
    contradictions: tuple[str, ...]


def _format_other_evidence(evidence: Mapping[str, Evidence], cited: set[str]) -> str:
    lines = [
        f"[{evidence_id}] {item.text}"
        for evidence_id, item in evidence.items()
        if evidence_id not in cited
    ]
    return "\n".join(lines)


class LLMClaimVerifier:
    """Batch claim verification through the configured language model."""

    def __init__(self, llm: LLM, *, check_conflicts: bool = False) -> None:
        self._llm = llm
        self._check_conflicts = check_conflicts

    def verify(
        self, claims: Sequence[Claim], evidence: Mapping[str, Evidence]
    ) -> list[ClaimAssessment]:
        if not claims:
            return []

        cited_ids = {citation for claim in claims for citation in claim.citations}
        sections: list[str] = []
        for index, claim in enumerate(claims):
            valid = [citation for citation in claim.citations if citation in evidence]
            lines = [f"Claim {index}: {claim.text}"]
            if valid:
                lines.append("  Cited evidence:")
                for evidence_id in valid:
                    lines.append(f"  [{evidence_id}] {evidence[evidence_id].text}")
            else:
                lines.append("  Cited evidence: none")
            sections.append("\n".join(lines))

        user = "Claims and their cited evidence:\n\n" + "\n\n".join(sections)
        if self._check_conflicts:
            others = _format_other_evidence(evidence, cited_ids)
            if others:
                user += f"\n\nOther available evidence (non-cited, for diagnosis only):\n{others}"
        user += "\n\nReturn the JSON array described in the system prompt."

        try:
            response = self._llm.complete(
                [Message("system", _VERIFIER_PROMPT), Message("user", user)],
                max_tokens=1200,
            )
        except Exception:  # verification failure must not mask the answer
            return [ClaimAssessment(claim, Verdict.UNSUPPORTED, 0.0) for claim in claims]

        parsed = _parse_assessments(response)
        assessments: list[ClaimAssessment] = []
        for index, claim in enumerate(claims):
            assessments.append(_aggregate(claim, parsed.get(index), evidence))
        return assessments


def _aggregate(
    claim: Claim,
    parsed: _ParsedAssessment | None,
    evidence: Mapping[str, Evidence],
) -> ClaimAssessment:
    invalid = tuple(citation for citation in claim.citations if citation not in evidence)
    checks = tuple(
        _with_verified_quote(check, evidence)
        for check in (parsed.checks if parsed is not None else ())
        if check.evidence_id in claim.citations and check.evidence_id in evidence
    )

    if invalid or not claim.citations or not checks:
        verdict = Verdict.UNSUPPORTED
        confidence = 0.0
    elif any(check.verdict is Verdict.CONTRADICTED for check in checks):
        verdict = Verdict.CONTRADICTED
        confidence = min(
            check.confidence for check in checks if check.verdict is Verdict.CONTRADICTED
        )
    elif any(check.verdict is Verdict.SUPPORTED for check in checks):
        supported = [check for check in checks if check.verdict is Verdict.SUPPORTED]
        verdict = Verdict.SUPPORTED
        confidence = sum(check.confidence for check in supported) / len(supported)
    else:
        verdict = Verdict.UNSUPPORTED
        confidence = sum(check.confidence for check in checks) / len(checks)

    independent = tuple(
        evidence_id
        for evidence_id in (parsed.independent_support if parsed is not None else ())
        if evidence_id in evidence and evidence_id not in claim.citations
    )
    contradictions = tuple(
        evidence_id
        for evidence_id in (parsed.contradictions if parsed is not None else ())
        if evidence_id in evidence and evidence_id not in claim.citations
    )
    return ClaimAssessment(
        claim=claim,
        verdict=verdict,
        confidence=confidence,
        checks=checks,
        invalid_citations=invalid,
        independent_support=independent,
        contradictions=contradictions,
    )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _with_verified_quote(check: EvidenceCheck, evidence: Mapping[str, Evidence]) -> EvidenceCheck:
    """Discard a supported/contradicted verdict whose quote is not verbatim."""
    if check.verdict is Verdict.UNSUPPORTED:
        return check
    quote = check.quote.strip()
    source = evidence.get(check.evidence_id)
    if not quote or source is None or _normalize(quote) not in _normalize(source.text):
        return replace(
            check,
            verdict=Verdict.UNSUPPORTED,
            rationale="unverified quote: verdict discarded",
        )
    return check


def _string_list(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _parse_assessments(response: str) -> dict[int, _ParsedAssessment]:
    """Parse the verifier's JSON array, ignoring anything malformed."""
    start = response.find("[")
    end = response.rfind("]")
    if start == -1 or end <= start:
        return {}
    try:
        payload = json.loads(response[start : end + 1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, list):
        return {}

    result: dict[int, _ParsedAssessment] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        index = item.get("claim_index")
        if not isinstance(index, int):
            continue

        checks: list[EvidenceCheck] = []
        raw_checks = item.get("checks")
        if isinstance(raw_checks, list):
            for raw in raw_checks:
                if not isinstance(raw, dict):
                    continue
                evidence_id = raw.get("evidence_id")
                raw_verdict = raw.get("verdict")
                if not isinstance(evidence_id, str) or not isinstance(raw_verdict, str):
                    continue
                try:
                    verdict = Verdict(raw_verdict.lower())
                except ValueError:
                    continue
                raw_confidence = raw.get("confidence", 0.0)
                confidence = (
                    max(0.0, min(1.0, float(raw_confidence)))
                    if isinstance(raw_confidence, (int, float))
                    else 0.0
                )
                rationale = raw.get("rationale")
                quote = raw.get("quote")
                checks.append(
                    EvidenceCheck(
                        evidence_id=evidence_id,
                        verdict=verdict,
                        confidence=confidence,
                        rationale=rationale if isinstance(rationale, str) else "",
                        quote=quote if isinstance(quote, str) else "",
                    )
                )

        result[index] = _ParsedAssessment(
            checks=tuple(checks),
            independent_support=_string_list(item.get("independent_support")),
            contradictions=_string_list(item.get("contradictions")),
        )
    return result
