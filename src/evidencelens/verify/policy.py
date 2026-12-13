"""Verification policy: support ratio, confidence and abstention.

Modes:

- ``off``    - no verification call; the answer is returned as generated.
- ``basic``  - verify and annotate; unverified answers are returned with a
               warning and low confidence.
- ``strict`` - verify and abstain when the support ratio is too low or any
               claim is contradicted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from evidencelens.verify.support import ClaimAssessment, Verdict


class VerificationMode(StrEnum):
    """How aggressively verification affects the returned answer."""

    OFF = "off"
    BASIC = "basic"
    STRICT = "strict"


class Confidence(StrEnum):
    """Ordinal confidence derived from evidence support, not model self-report."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class VerificationPolicy:
    """Thresholds for confidence and abstention."""

    mode: VerificationMode = VerificationMode.BASIC
    min_support_ratio: float = 0.6
    high_confidence_ratio: float = 0.8


@dataclass(frozen=True)
class VerificationReport:
    """Aggregate outcome of verifying one answer."""

    assessments: tuple[ClaimAssessment, ...]
    support_ratio: float
    confidence: Confidence
    conflicts: tuple[str, ...]
    abstain: bool

    @property
    def supported(self) -> int:
        return sum(1 for item in self.assessments if item.verdict is Verdict.SUPPORTED)

    @property
    def contradicted(self) -> int:
        return sum(1 for item in self.assessments if item.verdict is Verdict.CONTRADICTED)

    @property
    def unsupported(self) -> int:
        return sum(1 for item in self.assessments if item.verdict is Verdict.UNSUPPORTED)


def build_report(
    assessments: Sequence[ClaimAssessment], policy: VerificationPolicy
) -> VerificationReport:
    """Summarize assessments under a policy."""
    total = len(assessments)
    supported = sum(1 for item in assessments if item.verdict is Verdict.SUPPORTED)
    ratio = supported / total if total else 1.0
    conflicts = tuple(
        item.claim.text for item in assessments if item.verdict is Verdict.CONTRADICTED
    )

    if ratio >= policy.high_confidence_ratio and not conflicts:
        confidence = Confidence.HIGH
    elif ratio >= policy.min_support_ratio:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW

    abstain = policy.mode is VerificationMode.STRICT and (
        ratio < policy.min_support_ratio or bool(conflicts)
    )
    return VerificationReport(
        assessments=tuple(assessments),
        support_ratio=ratio,
        confidence=confidence,
        conflicts=conflicts,
        abstain=abstain,
    )
