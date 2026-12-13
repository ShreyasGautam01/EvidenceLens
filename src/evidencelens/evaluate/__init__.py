"""Evaluation: gold datasets, metrics, ablations and answer-level reports."""

from evidencelens.evaluate.answers import (
    AnswerJudge,
    AnswerReport,
    AnswerScore,
    JudgeVerdict,
    LLMJudge,
    evaluate_answers,
)
from evidencelens.evaluate.dataset import (
    EvalDataset,
    EvalQuestion,
    EvidenceLabel,
    dataset_hash,
    load_dataset,
)
from evidencelens.evaluate.metrics import (
    graded_ndcg_at_k,
    mean,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    source_coverage,
)
from evidencelens.evaluate.resolution import ResolvedQuestion, resolve_question
from evidencelens.evaluate.runner import (
    DEFAULT_CONFIGS,
    AblationReport,
    ConfigResult,
    QuestionScore,
    RetrievalConfig,
    run_ablation,
)

__all__ = [
    "DEFAULT_CONFIGS",
    "AblationReport",
    "AnswerJudge",
    "AnswerReport",
    "AnswerScore",
    "ConfigResult",
    "EvalDataset",
    "EvalQuestion",
    "EvidenceLabel",
    "JudgeVerdict",
    "LLMJudge",
    "QuestionScore",
    "ResolvedQuestion",
    "RetrievalConfig",
    "dataset_hash",
    "evaluate_answers",
    "graded_ndcg_at_k",
    "load_dataset",
    "mean",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "resolve_question",
    "run_ablation",
    "source_coverage",
]
