"""Ablation runner: compare retrieval configurations over a gold dataset.

Every report records the dataset hash, model names and git revision so a
result can be reproduced or compared later.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from evidencelens.evaluate.dataset import EvalDataset, EvalQuestion, dataset_hash
from evidencelens.evaluate.metrics import mean, ndcg_from_gains, reciprocal_rank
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
    ndcg: float
    reciprocal_rank: float
    diversity: float
    retrieved: tuple[str, ...]


@dataclass(frozen=True)
class ConfigResult:
    """Aggregated metrics for one configuration."""

    config: RetrievalConfig
    recall: float
    ndcg: float
    mrr: float
    diversity: float
    questions: tuple[QuestionScore, ...]


@dataclass(frozen=True)
class AblationReport:
    """Complete, reproducible record of one ablation run."""

    dataset_name: str
    dataset_hash: str
    k: int
    embedding_model: str
    reranker_model: str | None
    git_sha: str
    created_at: str
    results: tuple[ConfigResult, ...]

    def to_markdown(self) -> str:
        lines = [
            f"# Ablation report: {self.dataset_name}",
            "",
            f"- dataset hash: `{self.dataset_hash}`",
            f"- k: {self.k}",
            f"- embedding model: `{self.embedding_model}`",
            f"- reranker model: `{self.reranker_model or 'none'}`",
            f"- git: `{self.git_sha}`",
            f"- created: {self.created_at}",
            "",
            "| config | recall@k | nDCG@k | MRR |",
            "|---|---|---|---|",
        ]
        lines.extend(
            f"| {result.config.name} | {result.recall:.3f} | {result.ndcg:.3f} | {result.mrr:.3f} |"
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


def _aspects(question: EvalQuestion) -> set[str]:
    return {f"doc:{item}" for item in question.relevant_document_ids} | {
        f"phrase:{item}" for item in question.expected_phrases
    }


def _covered(question: EvalQuestion, hits: Sequence[RankedHit]) -> set[str]:
    covered: set[str] = set()
    for hit in hits:
        if hit.document_id in question.relevant_document_ids:
            covered.add(f"doc:{hit.document_id}")
        lowered = hit.text.lower()
        for phrase in question.expected_phrases:
            if phrase.lower() in lowered:
                covered.add(f"phrase:{phrase}")
    return covered


def _is_relevant(question: EvalQuestion, hit: RankedHit) -> bool:
    if hit.document_id in question.relevant_document_ids:
        return True
    lowered = hit.text.lower()
    return any(phrase.lower() in lowered for phrase in question.expected_phrases)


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
        retriever = HybridRetriever(database, embedder, reranker if config.rerank else None)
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
    """Evaluate each configuration over the dataset's retrieval questions."""
    if any(config.rerank for config in configs) and reranker is None:
        raise ValueError("a reranker is required for configs with rerank=True")

    results: list[ConfigResult] = []
    for config in configs:
        recalls: list[float] = []
        ndcgs: list[float] = []
        rrs: list[float] = []
        diversities: list[float] = []
        question_scores: list[QuestionScore] = []

        for question in dataset.questions:
            aspects = _aspects(question)
            if not aspects:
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
            covered = _covered(question, hits[:k])
            recall = len(covered) / len(aspects)

            # nDCG over aspect coverage: a hit gains only when it reveals an
            # aspect not already covered higher in the ranking. This keeps the
            # score in [0, 1] even when several hits support the same aspect.
            cumulative: set[str] = set()
            gains: list[float] = []
            for hit in hits:
                newly = _covered(question, [hit]) - cumulative
                cumulative.update(newly)
                gains.append(1.0 if newly else 0.0)
            ndcg = ndcg_from_gains(gains, k, ideal_count=len(aspects))

            relevant_ids = {hit.unit_id for hit in hits if _is_relevant(question, hit)}
            ids = [hit.unit_id for hit in hits]
            rr = reciprocal_rank(relevant_ids, ids)
            diversity = _diversity(hits[:k])

            recalls.append(recall)
            ndcgs.append(ndcg)
            rrs.append(rr)
            diversities.append(diversity)
            question_scores.append(
                QuestionScore(
                    question_id=question.id,
                    recall=recall,
                    ndcg=ndcg,
                    reciprocal_rank=rr,
                    diversity=diversity,
                    retrieved=tuple(ids),
                )
            )

        results.append(
            ConfigResult(
                config=config,
                recall=mean(recalls),
                ndcg=mean(ndcgs),
                mrr=mean(rrs),
                diversity=mean(diversities),
                questions=tuple(question_scores),
            )
        )

    return AblationReport(
        dataset_name=dataset.name,
        dataset_hash=dataset_hash(dataset),
        k=k,
        embedding_model=embedder.model_name,
        reranker_model=reranker.model_name if reranker is not None else None,
        git_sha=_git_sha(),
        created_at=datetime.now(UTC).isoformat(),
        results=tuple(results),
    )
