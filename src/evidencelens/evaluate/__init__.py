"""Evaluation: gold datasets, retrieval metrics and reproducible ablations."""

from evidencelens.evaluate.dataset import EvalDataset, EvalQuestion, dataset_hash, load_dataset
from evidencelens.evaluate.metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank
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
    "ConfigResult",
    "EvalDataset",
    "EvalQuestion",
    "QuestionScore",
    "RetrievalConfig",
    "dataset_hash",
    "load_dataset",
    "mean",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_ablation",
]
