"""Claim-evidence support checking.

A verifier judges each claim against the evidence it cites. The LLM
verifier batches all claims of one answer into a single call and parses the
result defensively: anything missing or malformed is treated as
*unsupported*, never as supported by accident.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from evidencelens.generate.context import Evidence
from evidencelens.generate.llm import LLM, Message
from evidencelens.verify.claims import Claim

_VERIFIER_PROMPT = (
    "You check whether answer claims are supported by evidence. For each "
    "numbered claim decide: 'supported' (the evidence entails it), "
    "'contradicted' (the evidence states the opposite) or 'unsupported' (the "
    "evidence does not establish it). Judge only against the evidence provided; "
    "a claim with no citation cannot be supported. Return JSON only: "
    '[{"claim_index": 0, "verdict": "supported|contradicted|unsupported", '
    '"confidence": 0.0, "rationale": "..."}]'
)


class Verdict(StrEnum):
    """Outcome of checking one claim."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class ClaimAssessment:
    """Verdict for one claim."""

    claim: Claim
    verdict: Verdict
    confidence: float = 0.0
    rationale: str = ""


class ClaimVerifier(Protocol):
    """Anything that can assess claims against evidence."""

    def verify(
        self, claims: Sequence[Claim], evidence: Mapping[str, Evidence]
    ) -> list[ClaimAssessment]: ...


def _format_evidence(evidence: Mapping[str, Evidence]) -> str:
    lines: list[str] = []
    for evidence_id, item in evidence.items():
        lines.append(f"[{evidence_id}] {item.text}")
    return "\n".join(lines)


class LLMClaimVerifier:
    """Batch claim verification through the configured language model."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def verify(
        self, claims: Sequence[Claim], evidence: Mapping[str, Evidence]
    ) -> list[ClaimAssessment]:
        if not claims:
            return []

        numbered = "\n".join(f"{index}. {claim.text}" for index, claim in enumerate(claims))
        user = (
            f"Claims:\n{numbered}\n\nEvidence:\n{_format_evidence(evidence)}\n\n"
            "Return the JSON array described in the system prompt."
        )
        try:
            response = self._llm.complete(
                [Message("system", _VERIFIER_PROMPT), Message("user", user)],
                max_tokens=1000,
            )
        except Exception as exc:  # verification failure must not mask the answer
            return [
                ClaimAssessment(claim, Verdict.UNSUPPORTED, 0.0, f"verifier error: {exc}")
                for claim in claims
            ]

        parsed = _parse_assessments(response)
        assessments: list[ClaimAssessment] = []
        for index, claim in enumerate(claims):
            item = parsed.get(index)
            if item is None:
                assessments.append(
                    ClaimAssessment(claim, Verdict.UNSUPPORTED, 0.0, "no verdict returned")
                )
                continue
            verdict, confidence, rationale = item
            assessments.append(ClaimAssessment(claim, verdict, confidence, rationale))
        return assessments


def _parse_assessments(
    response: str,
) -> dict[int, tuple[Verdict, float, str]]:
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

    result: dict[int, tuple[Verdict, float, str]] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        index = item.get("claim_index")
        verdict = item.get("verdict")
        if not isinstance(index, int) or not isinstance(verdict, str):
            continue
        try:
            parsed_verdict = Verdict(verdict.lower())
        except ValueError:
            continue
        raw_confidence = item.get("confidence", 0.0)
        confidence = (
            max(0.0, min(1.0, float(raw_confidence)))
            if isinstance(raw_confidence, (int, float))
            else 0.0
        )
        rationale = item.get("rationale")
        result[index] = (
            parsed_verdict,
            confidence,
            rationale if isinstance(rationale, str) else "",
        )
    return result
