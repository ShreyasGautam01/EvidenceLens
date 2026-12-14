"""Claim-level evaluation of the verifier.

Retrieval metrics measure finding evidence; these metrics measure whether
the verifier labels claims correctly against a human-labeled set. Each
labeled answer carries its evidence and the claims with their expected
verdicts, so the same file can be replayed against any verifier.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from evidencelens.errors import EvaluationError
from evidencelens.generate.context import Evidence
from evidencelens.verify.claims import Claim
from evidencelens.verify.support import ClaimVerifier, Verdict


@dataclass(frozen=True)
class LabeledClaim:
    """A claim with its human-assigned verdict."""

    text: str
    citations: tuple[str, ...]
    label: Verdict


@dataclass(frozen=True)
class LabeledAnswer:
    """One answer with its evidence and labeled claims."""

    id: str
    evidence: tuple[Evidence, ...]
    answer: str
    claims: tuple[LabeledClaim, ...]


@dataclass(frozen=True)
class ClaimDataset:
    """A set of labeled answers for verifier evaluation."""

    name: str
    answers: tuple[LabeledAnswer, ...]


class _EvidenceModel(BaseModel):
    id: str
    text: str
    breadcrumb: str = ""
    page_start: int | None = None
    page_end: int | None = None


class _ClaimModel(BaseModel):
    text: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    label: str


class _AnswerModel(BaseModel):
    id: str
    evidence: list[_EvidenceModel]
    answer: str = ""
    claims: list[_ClaimModel]


class _DatasetModel(BaseModel):
    schema_version: int = 1
    name: str
    answers: list[_AnswerModel]


def load_claim_dataset(path: Path) -> ClaimDataset:
    """Load and validate a claim-evaluation dataset."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvaluationError(f"cannot read claim dataset '{path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid JSON in claim dataset '{path}': {exc}") from exc

    try:
        model = _DatasetModel.model_validate(payload)
    except ValidationError as exc:
        raise EvaluationError(f"invalid claim dataset '{path}': {exc}") from exc

    if not model.answers:
        raise EvaluationError(f"claim dataset '{path}' has no answers")

    seen: set[str] = set()
    answers: list[LabeledAnswer] = []
    for answer in model.answers:
        if answer.id in seen:
            raise EvaluationError(f"duplicate answer id: {answer.id}")
        seen.add(answer.id)
        evidence_ids = {item.id for item in answer.evidence}
        claims: list[LabeledClaim] = []
        for claim in answer.claims:
            try:
                label = Verdict(claim.label.lower())
            except ValueError:
                raise EvaluationError(
                    f"answer {answer.id}: invalid claim label {claim.label!r}"
                ) from None
            unknown = [citation for citation in claim.citations if citation not in evidence_ids]
            if unknown:
                raise EvaluationError(f"answer {answer.id}: claim cites unknown evidence {unknown}")
            claims.append(
                LabeledClaim(
                    text=claim.text,
                    citations=tuple(claim.citations),
                    label=label,
                )
            )
        answers.append(
            LabeledAnswer(
                id=answer.id,
                evidence=tuple(
                    Evidence(
                        id=item.id,
                        unit_id=item.id,
                        text=item.text,
                        breadcrumb=item.breadcrumb,
                        page_start=item.page_start,
                        page_end=item.page_end,
                        score=0.0,
                    )
                    for item in answer.evidence
                ),
                answer=answer.answer,
                claims=tuple(claims),
            )
        )
    return ClaimDataset(name=model.name, answers=tuple(answers))


@dataclass(frozen=True)
class ClaimScore:
    """One claim's expected and predicted verdict."""

    answer_id: str
    text: str
    expected: Verdict
    predicted: Verdict


@dataclass(frozen=True)
class ClaimEvalReport:
    """Verifier accuracy summary."""

    scores: tuple[ClaimScore, ...]
    accuracy: float
    macro_f1: float
    per_verdict_f1: dict[str, float]
    confusion: dict[str, dict[str, int]]

    def to_markdown(self) -> str:
        lines = [
            "# Claim verification evaluation",
            "",
            f"- claims: {len(self.scores)}",
            f"- accuracy: {self.accuracy:.3f}",
            f"- macro F1: {self.macro_f1:.3f}",
            "",
            "| verdict | F1 |",
            "|---|---|",
        ]
        lines.extend(
            f"| {verdict} | {value:.3f} |" for verdict, value in self.per_verdict_f1.items()
        )
        lines.extend(
            [
                "",
                "| expected \\ predicted | supported | contradicted | unsupported |",
                "|---|---|---|---|",
            ]
        )
        for expected in Verdict:
            row = self.confusion.get(expected.value, {})
            lines.append(
                f"| {expected.value} | {row.get('supported', 0)}"
                f" | {row.get('contradicted', 0)} | {row.get('unsupported', 0)} |"
            )
        return "\n".join(lines) + "\n"


def _f1(scores: list[ClaimScore], verdict: Verdict) -> float:
    true_positive = sum(
        1 for score in scores if score.expected is verdict and score.predicted is verdict
    )
    false_positive = sum(
        1 for score in scores if score.expected is not verdict and score.predicted is verdict
    )
    false_negative = sum(
        1 for score in scores if score.expected is verdict and score.predicted is not verdict
    )
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_verifier(dataset: ClaimDataset, verifier: ClaimVerifier) -> ClaimEvalReport:
    """Run a verifier over every labeled claim and report accuracy/F1."""
    scores: list[ClaimScore] = []
    for answer in dataset.answers:
        evidence = {item.id: item for item in answer.evidence}
        claims = tuple(Claim(text=claim.text, citations=claim.citations) for claim in answer.claims)
        assessments = verifier.verify(claims, evidence)
        if len(assessments) != len(claims):
            raise EvaluationError(
                f"verifier returned {len(assessments)} assessments for {len(claims)} claims"
            )
        for labeled, assessment in zip(answer.claims, assessments, strict=True):
            scores.append(
                ClaimScore(
                    answer_id=answer.id,
                    text=labeled.text,
                    expected=labeled.label,
                    predicted=assessment.verdict,
                )
            )

    per_verdict = {verdict.value: _f1(scores, verdict) for verdict in Verdict}
    confusion = {
        expected.value: {predicted.value: 0 for predicted in Verdict} for expected in Verdict
    }
    for score in scores:
        confusion[score.expected.value][score.predicted.value] += 1

    return ClaimEvalReport(
        scores=tuple(scores),
        accuracy=(
            sum(1 for score in scores if score.expected is score.predicted) / len(scores)
            if scores
            else 0.0
        ),
        macro_f1=sum(per_verdict.values()) / len(per_verdict),
        per_verdict_f1=per_verdict,
        confusion=confusion,
    )
