"""Ablation runner: compare retrieval configurations over a gold dataset.

Every report records the dataset hash, split, model names and git revision
so a result can be reproduced or compared later.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from evidencelens.evaluate.dataset import EvalDataset, dataset_hash
from evidencelens.evaluate.metrics import (
    bootstrap_ci,
    graded_ndcg_at_k,
    mean,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    source_coverage,
)
from evidencelens.evaluate.resolution import resolve_question
from evidencelens.index.embedding import Embedder
from evidencelens.index.search import search_dense, search_lexical
from evidencelens.retrieve.mmr import jaccard_similarity, mmr_select
from evidencelens.retrieve.rerank import Reranker
from evidencelens.retrieve.retriever import HybridRetriever
from evidencelens.store.database import Database


@dataclass(frozen=True)
class RetrievalConfig:
    """One retrieval strategy under test."""

    name: str
    mode: str = "hybrid"
    rerank: bool = False
    rerank_context: bool = True
    mmr: bool = False
    mmr_lambda: float = 0.5


DEFAULT_CONFIGS: tuple[RetrievalConfig, ...] = (
    RetrievalConfig("lexical", mode="lexical"),
    RetrievalConfig("dense", mode="dense"),
    RetrievalConfig("hybrid", mode="hybrid"),
    RetrievalConfig("hybrid+rerank", mode="hybrid", rerank=True),
    RetrievalConfig("hybrid+rerank+mmr", mode="hybrid", rerank=True, mmr=True),
)


@dataclass(frozen=True)
class RankedHit:
    """Minimal uniform view over lexical, dense and fused hits."""

    unit_id: str
    document_id: str
    text: str


@dataclass(frozen=True)
class QuestionScore:
    """Metrics for one question under one configuration."""

    question_id: str
    recall: float
    precision: float
    ndcg: float
    reciprocal_rank: float
    diversity: float
    source_coverage: float
    retrieved: tuple[str, ...]


@dataclass(frozen=True)
class ConfigResult:
    """Aggregated metrics for one configuration."""

    config: RetrievalConfig
    recall: float
    precision: float
    ndcg: float
    mrr: float
    diversity: float
    source_coverage: float
    recall_ci: tuple[float, float]
    ndcg_ci: tuple[float, float]
    evaluated: int
    questions: tuple[QuestionScore, ...]


def _format_metric(value: float, evaluated: int) -> str:
    return f"{value:.3f}" if evaluated else "n/a"


@dataclass(frozen=True)
class AblationReport:
    """Complete, reproducible record of one ablation run."""

    dataset_name: str
    dataset_hash: str
    split: str
    k: int
    embedding_model: str
    reranker_model: str | None
    git_sha: str
    created_at: str
    results: tuple[ConfigResult, ...]

    def to_markdown(self) -> str:
        lines = [
            f"# Ablation report: {self.dataset_name} ({self.split})",
            "",
            f"- dataset hash: `{self.dataset_hash}`",
            f"- k: {self.k}",
            f"- embedding model: `{self.embedding_model}`",
            f"- reranker model: `{self.reranker_model or 'none'}`",
            f"- git: `{self.git_sha}`",
            f"- created: {self.created_at}",
            "",
            "| config | recall@k [95% CI] | precision@k | nDCG@k [95% CI]"
            " | MRR | diversity | source cov. |",
            "|---|---|---|---|---|---|---|",
        ]
        lines.extend(
            f"| {result.config.name}"
            f" | {_format_metric(result.recall, result.evaluated)}"
            f" [{result.recall_ci[0]:.3f}, {result.recall_ci[1]:.3f}]"
            f" | {_format_metric(result.precision, result.evaluated)}"
            f" | {_format_metric(result.ndcg, result.evaluated)}"
            f" [{result.ndcg_ci[0]:.3f}, {result.ndcg_ci[1]:.3f}]"
            f" | {_format_metric(result.mrr, result.evaluated)}"
            f" | {_format_metric(result.diversity, result.evaluated)}"
            f" | {_format_metric(result.source_coverage, result.evaluated)} |"
            for result in self.results
        )
        return "\n".join(lines) + "\n"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def _git_sha() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _diversity(hits: Sequence[RankedHit]) -> float:
    """1 - mean pairwise Jaccard similarity (1.0 when there is nothing to compare)."""
    if len(hits) < 2:
        return 1.0
    total = 0.0
    pairs = 0
    for left in range(len(hits)):
        for right in range(left + 1, len(hits)):
            total += jaccard_similarity(hits[left].text, hits[right].text)
            pairs += 1
    return 1.0 - total / pairs


def _retrieve(
    database: Database,
    embedder: Embedder,
    question: str,
    config: RetrievalConfig,
    *,
    reranker: Reranker | None,
    k: int,
    candidate_k: int,
) -> list[RankedHit]:
    if config.mode == "lexical":
        return [
            RankedHit(hit.unit_id, hit.document_id, hit.text)
            for hit in search_lexical(database, question, limit=k)
        ]
    if config.mode == "dense":
        return [
            RankedHit(hit.unit_id, hit.document_id, hit.text)
            for hit in search_dense(database, embedder, question, limit=k)
        ]
    if config.mode == "hybrid":
        retriever = HybridRetriever(
            database,
            embedder,
            reranker if config.rerank else None,
            rerank_include_breadcrumb=config.rerank_context,
        )
        # Retrieve the full pool first: MMR can only diversify a candidate
        # set larger than the final result.
        pool = retriever.retrieve(question, candidate_k=candidate_k, limit=candidate_k)
        if config.mmr:
            pool = mmr_select(pool, limit=k, lambda_=config.mmr_lambda)
        return [RankedHit(unit.unit_id, unit.document_id, unit.text) for unit in pool[:k]]
    raise ValueError(f"unknown retrieval mode: {config.mode}")


def run_ablation(
    database: Database,
    dataset: EvalDataset,
    embedder: Embedder,
    *,
    configs: Sequence[RetrievalConfig] = DEFAULT_CONFIGS,
    reranker: Reranker | None = None,
    k: int = 10,
    candidate_k: int = 50,
) -> AblationReport:
    """Evaluate each configuration over the dataset's answerable questions."""
    if any(config.rerank for config in configs) and reranker is None:
        raise ValueError("a reranker is required for configs with rerank=True")

    results: list[ConfigResult] = []
    for config in configs:
        recalls: list[float] = []
        precisions: list[float] = []
        ndcgs: list[float] = []
        rrs: list[float] = []
        diversities: list[float] = []
        coverages: list[float] = []
        question_scores: list[QuestionScore] = []

        for question in dataset.questions:
            resolved = resolve_question(database, question)
            if not resolved.grades:
                continue

            hits = _retrieve(
                database,
                embedder,
                question.question,
                config,
                reranker=reranker,
                k=k,
                candidate_k=candidate_k,
            )
            ids = [hit.unit_id for hit in hits]
            relevant = set(resolved.grades)

            recall = recall_at_k(relevant, ids, k)
            precision = precision_at_k(relevant, ids, k)
            ndcg = graded_ndcg_at_k(resolved.grades, ids, k)
            rr = reciprocal_rank(relevant, ids)
            diversity = _diversity(hits[:k])
            coverage = source_coverage(resolved.document_ids, [hit.document_id for hit in hits], k)

            recalls.append(recall)
            precisions.append(precision)
            ndcgs.append(ndcg)
            rrs.append(rr)
            diversities.append(diversity)
            coverages.append(coverage)
            question_scores.append(
                QuestionScore(
                    question_id=question.id,
                    recall=recall,
                    precision=precision,
                    ndcg=ndcg,
                    reciprocal_rank=rr,
                    diversity=diversity,
                    source_coverage=coverage,
                    retrieved=tuple(ids),
                )
            )

        results.append(
            ConfigResult(
                config=config,
                recall=mean(recalls),
                precision=mean(precisions),
                ndcg=mean(ndcgs),
                mrr=mean(rrs),
                diversity=mean(diversities),
                source_coverage=mean(coverages),
                recall_ci=bootstrap_ci(recalls),
                ndcg_ci=bootstrap_ci(ndcgs),
                evaluated=len(question_scores),
                questions=tuple(question_scores),
            )
        )

    return AblationReport(
        dataset_name=dataset.name,
        dataset_hash=dataset_hash(dataset),
        split=dataset.split,
        k=k,
        embedding_model=embedder.model_name,
        reranker_model=reranker.model_name if reranker is not None else None,
        git_sha=_git_sha(),
        created_at=datetime.now(UTC).isoformat(),
        results=tuple(results),
    )
