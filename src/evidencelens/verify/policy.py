"""Verification policy: support ratio, support tier and abstention.

Modes:

- ``off``    - no verification call; the answer is returned as generated
               (a deterministic citation-id check still runs).
- ``basic``  - verify and annotate; low-support answers are returned with a
               warning and a low support tier.
- ``strict`` - verify and abstain when the support ratio is too low, a claim
               is contradicted, or a claim is attributable to the wrong source.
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


class SupportTier(StrEnum):
    """Ordinal evidence-support tier.

    This is deliberately not called confidence: it is a bucketed summary of
    measured claim support, not a calibrated probability.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class VerificationPolicy:
    """Thresholds for the support tier and abstention."""

    mode: VerificationMode = VerificationMode.BASIC
    min_support_ratio: float = 0.6
    high_support_ratio: float = 0.8


@dataclass(frozen=True)
class VerificationReport:
    """Aggregate outcome of verifying one answer."""

    assessments: tuple[ClaimAssessment, ...]
    support_ratio: float
    support_tier: SupportTier
    conflicts: tuple[str, ...]
    attribution_errors: tuple[str, ...]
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
    attribution_errors = tuple(item.claim.text for item in assessments if item.attribution_error)

    if ratio >= policy.high_support_ratio and not conflicts:
        support_tier = SupportTier.HIGH
    elif ratio >= policy.min_support_ratio:
        support_tier = SupportTier.MEDIUM
    else:
        support_tier = SupportTier.LOW

    abstain = policy.mode is VerificationMode.STRICT and (
        ratio < policy.min_support_ratio or bool(conflicts) or bool(attribution_errors)
    )
    return VerificationReport(
        assessments=tuple(assessments),
        support_ratio=ratio,
        support_tier=support_tier,
        conflicts=conflicts,
        attribution_errors=attribution_errors,
        abstain=abstain,
    )
