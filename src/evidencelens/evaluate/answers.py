"""Answer-level evaluation: correctness, citation quality, abstention, risk.

Retrieval metrics say whether the right passage was found. These metrics
say whether the resulting answer was correct, whether its citations point
at the gold evidence, whether it abstained when it should, and how much
risk remains at a given answer coverage (selective risk).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from evidencelens.answer import AnswerResult
from evidencelens.evaluate.dataset import EvalDataset, EvalQuestion
from evidencelens.evaluate.metrics import aurc, f1_score, mean
from evidencelens.evaluate.resolution import ResolvedQuestion, resolve_question
from evidencelens.generate.llm import LLM, Message
from evidencelens.models.trace import TraceStatus
from evidencelens.store.database import Database
from evidencelens.verify.policy import VerificationMode

_JUDGE_PROMPT = (
    "You grade answers to research questions. Return JSON only: "
    '{"correctness": 0, "rationale": "..."} where correctness is an integer: '
    "3 = fully correct and complete, 2 = correct but incomplete, "
    "1 = partially correct or vague, 0 = wrong, unsupported or evasive. "
    "Judge against the reference answer and required aspects when provided; "
    "otherwise judge whether the answer correctly addresses the question."
)


@dataclass(frozen=True)
class JudgeVerdict:
    """A judge's grade for one answer."""

    correctness: int
    rationale: str = ""


class AnswerJudge(Protocol):
    """Anything that can grade an answer."""

    def score(self, question: EvalQuestion, answer: str, *, abstained: bool) -> JudgeVerdict: ...


class Answerer(Protocol):
    """The subset of AnswerService used by evaluation."""

    def answer(self, question: str, *, top_k: int = 8) -> AnswerResult: ...


def _parse_verdict(response: str) -> JudgeVerdict:
    start = response.find("{")
    end = response.rfind("}")
    if start == -1 or end <= start:
        return JudgeVerdict(0, "unparseable judge response")
    try:
        payload = json.loads(response[start : end + 1])
    except json.JSONDecodeError:
        return JudgeVerdict(0, "unparseable judge response")
    if not isinstance(payload, dict):
        return JudgeVerdict(0, "unparseable judge response")
    raw = payload.get("correctness")
    score = raw if isinstance(raw, int) and 0 <= raw <= 3 else 0
    rationale = payload.get("rationale")
    return JudgeVerdict(score, rationale if isinstance(rationale, str) else "")


class LLMJudge:
    """Grade answers with a language model.

    Unanswerable questions are graded deterministically on abstention: the
    judge must not reward a confident answer to something the corpus cannot
    answer.
    """

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def score(self, question: EvalQuestion, answer: str, *, abstained: bool) -> JudgeVerdict:
        if not question.answerable:
            return JudgeVerdict(3 if abstained else 0, "unanswerable question")
        aspects = "\n".join(f"- {aspect}" for aspect in question.required_aspects) or "(none)"
        user = (
            f"Question: {question.question}\n"
            f"Reference answer: {question.reference_answer or '(none)'}\n"
            f"Required aspects:\n{aspects}\n"
            f"Candidate answer: {answer}"
        )
        try:
            response = self._llm.complete(
                [Message("system", _JUDGE_PROMPT), Message("user", user)],
                max_tokens=300,
            )
        except Exception:
            return JudgeVerdict(0, "judge failed")
        return _parse_verdict(response)


@dataclass(frozen=True)
class AnswerScore:
    """Per-question answer metrics."""

    question_id: str
    answerable: bool
    correctness: int
    citation_precision: float
    citation_recall: float
    abstained: bool
    support_ratio: float | None
    support_tier: str | None
    latency_ms: int


@dataclass(frozen=True)
class AnswerReport:
    """Aggregate answer metrics, including risk at a given coverage."""

    scores: tuple[AnswerScore, ...]
    mean_correctness: float
    citation_precision: float
    citation_recall: float
    citation_f1: float
    abstention_precision: float | None
    abstention_recall: float | None
    coverage: float
    risk: float
    aurc: float
    tier_risk: dict[str, tuple[float, float]]

    def to_markdown(self) -> str:
        lines = [
            "# Answer evaluation",
            "",
            "| metric | value |",
            "|---|---|",
            f"| mean correctness | {self.mean_correctness:.3f} |",
            f"| citation precision | {self.citation_precision:.3f} |",
            f"| citation recall | {self.citation_recall:.3f} |",
            f"| citation F1 | {self.citation_f1:.3f} |",
            f"| abstention precision | {_format_optional(self.abstention_precision)} |",
            f"| abstention recall | {_format_optional(self.abstention_recall)} |",
            f"| coverage | {self.coverage:.3f} |",
            f"| risk (at coverage) | {self.risk:.3f} |",
            f"| AURC | {self.aurc:.3f} |",
            "",
            "| support tier | coverage | risk |",
            "|---|---|---|",
        ]
        lines.extend(
            f"| {tier} | {coverage:.3f} | {risk:.3f} |"
            for tier, (coverage, risk) in self.tier_risk.items()
        )
        return "\n".join(lines) + "\n"


def _citation_scores(result: AnswerResult, resolved: ResolvedQuestion) -> tuple[float, float]:
    evidence_by_id = {item.id: item.unit_id for item in result.evidence}
    cited_units = [
        evidence_by_id[citation] for citation in result.citations if citation in evidence_by_id
    ]
    total_cited = len(result.citations)
    relevant_cited = sum(1 for unit in cited_units if unit in resolved.grades)
    precision = relevant_cited / total_cited if total_cited else 1.0
    gold = set(resolved.grades)
    recall = len(set(cited_units) & gold) / len(gold) if gold else 1.0
    return precision, recall


def evaluate_answers(
    database: Database,
    dataset: EvalDataset,
    answerer: Answerer,
    judge: AnswerJudge,
    *,
    top_k: int = 8,
) -> AnswerReport:
    """Run the answerer over a dataset and aggregate answer-level metrics."""
    scores: list[AnswerScore] = []
    for question in dataset.questions:
        resolved = resolve_question(database, question)
        started = time.perf_counter()
        result = answerer.answer(question.question, top_k=top_k)
        latency_ms = int((time.perf_counter() - started) * 1000)

        abstained = result.status is TraceStatus.ABSTAINED
        verdict = judge.score(question, result.answer, abstained=abstained)
        precision, recall = _citation_scores(result, resolved)
        verification = result.verification
        scores.append(
            AnswerScore(
                question_id=question.id,
                answerable=question.answerable,
                correctness=verdict.correctness,
                citation_precision=precision,
                citation_recall=recall,
                abstained=abstained,
                support_ratio=verification.support_ratio if verification else None,
                support_tier=verification.support_tier.value if verification else None,
                latency_ms=latency_ms,
            )
        )
    return _summarize(scores)


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _summarize(scores: list[AnswerScore]) -> AnswerReport:
    answered = [score for score in scores if not score.abstained]
    abstained = [score for score in scores if score.abstained]
    unanswerable = [score for score in scores if not score.answerable]
    answerable = [score for score in scores if score.answerable]
    correct_abstentions = [score for score in abstained if not score.answerable]
    errors = [score for score in answered if score.correctness < 2]

    tiers: dict[str, tuple[float, float]] = {}
    for tier in ("high", "medium", "low", "none"):
        tier_scores = [score for score in answered if (score.support_tier or "none") == tier]
        if not tier_scores:
            continue
        tier_errors = sum(1 for score in tier_scores if score.correctness < 2)
        tiers[tier] = (
            len(tier_scores) / len(scores) if scores else 0.0,
            tier_errors / len(tier_scores),
        )

    citation_precision = mean([score.citation_precision for score in answerable])
    citation_recall = mean([score.citation_recall for score in answerable])
    # AURC over answered questions: given that we answer, how well does the
    # support signal order risk? Abstention is summarized by coverage.
    answered_confidences = [
        score.support_ratio if score.support_ratio is not None else 0.0 for score in answered
    ]
    answered_errors = [score.correctness < 2 for score in answered]

    return AnswerReport(
        scores=tuple(scores),
        # Correctness is averaged over answerable questions only; unanswerable
        # questions are measured by abstention precision/recall instead.
        mean_correctness=mean([float(score.correctness) for score in answerable]),
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        citation_f1=f1_score(citation_precision, citation_recall),
        abstention_precision=(len(correct_abstentions) / len(abstained) if abstained else None),
        abstention_recall=(len(correct_abstentions) / len(unanswerable) if unanswerable else None),
        coverage=len(answered) / len(scores) if scores else 0.0,
        risk=len(errors) / len(answered) if answered else 0.0,
        aurc=aurc(answered_confidences, answered_errors),
        tier_risk=tiers,
    )


@dataclass(frozen=True)
class AnswerConfig:
    """One answer-pipeline configuration under test."""

    name: str
    planner: str = "heuristic"
    verification: VerificationMode = VerificationMode.BASIC
    mmr: bool = True
    expand: bool = True
    multi_hop: bool = True
    map_reduce: bool = True


ANSWER_CONFIGS: dict[str, AnswerConfig] = {
    "baseline": AnswerConfig("baseline"),
    "no-verify": AnswerConfig("no-verify", verification=VerificationMode.OFF),
    "strict": AnswerConfig("strict", verification=VerificationMode.STRICT),
    "no-expand": AnswerConfig("no-expand", expand=False),
    "no-mmr": AnswerConfig("no-mmr", mmr=False),
    "llm-planner": AnswerConfig("llm-planner", planner="llm"),
}


@dataclass(frozen=True)
class AnswerConfigResult:
    """One configuration and its answer report."""

    config: AnswerConfig
    report: AnswerReport


@dataclass(frozen=True)
class AnswerMatrixReport:
    """Answer-level comparison across pipeline configurations."""

    dataset_name: str
    split: str
    llm_model: str
    judge_model: str
    top_k: int
    results: tuple[AnswerConfigResult, ...]

    def to_markdown(self) -> str:
        lines = [
            f"# Answer evaluation: {self.dataset_name} ({self.split})",
            "",
            f"- LLM: `{self.llm_model}`",
            f"- judge: `{self.judge_model}`",
            f"- top-k: {self.top_k}",
            "",
            "| config | correctness | citation P | citation R | abstention P"
            " | abstention R | coverage | risk |",
            "|---|---|---|---|---|---|---|---|",
        ]
        lines.extend(
            f"| {result.config.name} | {result.report.mean_correctness:.3f}"
            f" | {result.report.citation_precision:.3f}"
            f" | {result.report.citation_recall:.3f}"
            f" | {_format_optional(result.report.abstention_precision)}"
            f" | {_format_optional(result.report.abstention_recall)}"
            f" | {result.report.coverage:.3f} | {result.report.risk:.3f} |"
            for result in self.results
        )
        return "\n".join(lines) + "\n"


def evaluate_answer_matrix(
    database: Database,
    dataset: EvalDataset,
    answerer_factory: Callable[[AnswerConfig], Answerer],
    judge: AnswerJudge,
    *,
    configs: Sequence[AnswerConfig],
    top_k: int = 8,
    llm_model: str = "unknown",
    judge_model: str = "unknown",
) -> AnswerMatrixReport:
    """Run every configuration and aggregate their answer reports."""
    results: list[AnswerConfigResult] = []
    for config in configs:
        report = evaluate_answers(database, dataset, answerer_factory(config), judge, top_k=top_k)
        results.append(AnswerConfigResult(config=config, report=report))
    return AnswerMatrixReport(
        dataset_name=dataset.name,
        split=dataset.split,
        llm_model=llm_model,
        judge_model=judge_model,
        top_k=top_k,
        results=tuple(results),
    )
