"""Evidence verification: claims, support checking and abstention policy."""

from evidencelens.verify.claims import Claim, split_claims
from evidencelens.verify.policy import (
    SupportTier,
    VerificationMode,
    VerificationPolicy,
    VerificationReport,
    build_report,
)
from evidencelens.verify.support import (
    ClaimAssessment,
    ClaimVerifier,
    EvidenceCheck,
    LLMClaimVerifier,
    Verdict,
)

__all__ = [
    "Claim",
    "ClaimAssessment",
    "ClaimVerifier",
    "EvidenceCheck",
    "LLMClaimVerifier",
    "SupportTier",
    "Verdict",
    "VerificationMode",
    "VerificationPolicy",
    "VerificationReport",
    "build_report",
    "split_claims",
]
