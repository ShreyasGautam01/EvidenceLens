"""Hybrid retrieval: dense + lexical candidates, RRF fusion, reranking."""

from __future__ import annotations

from dataclasses import replace

from evidencelens.index.embedding import Embedder
from evidencelens.index.search import search_dense, search_lexical
from evidencelens.retrieve.fusion import RetrievedUnit, fuse_hits
from evidencelens.retrieve.rerank import Reranker
from evidencelens.store.database import Database


def rerank_text(unit: RetrievedUnit, *, include_breadcrumb: bool = True) -> str:
    """Text shown to the cross-encoder.

    The breadcrumb carries the document and section context a short passage
    often needs ("93% improvement" means little without the experiment name).
    """
    if include_breadcrumb and unit.breadcrumb:
        return f"{unit.breadcrumb}\n{unit.text}"
    return unit.text


class HybridRetriever:
    """Two-stage retriever: recall-oriented fusion, then precision rerank."""

    def __init__(
        self,
        database: Database,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        rrf_k: int = 60,
        rerank_include_breadcrumb: bool = True,
    ) -> None:
        self._database = database
        self._embedder = embedder
        self._reranker = reranker
        self._rrf_k = rrf_k
        self._rerank_include_breadcrumb = rerank_include_breadcrumb

    @property
    def embedding_model(self) -> str:
        return self._embedder.model_name

    @property
    def reranker_model(self) -> str | None:
        return self._reranker.model_name if self._reranker is not None else None

    def retrieve(
        self,
        query: str,
        *,
        candidate_k: int = 50,
        limit: int = 10,
        collection_id: str | None = None,
    ) -> list[RetrievedUnit]:
        """Return the best units for a query, best first."""
        lexical = search_lexical(
            self._database, query, limit=candidate_k, collection_id=collection_id
        )
        dense = search_dense(
            self._database,
            self._embedder,
            query,
            limit=candidate_k,
            collection_id=collection_id,
        )
        fused = fuse_hits({"lexical": lexical, "dense": dense}, k=self._rrf_k)
        if not fused:
            return []

        if self._reranker is None:
            return fused[:limit]

        candidates = fused[:candidate_k]
        scores = self._reranker.rerank(
            query,
            [
                rerank_text(unit, include_breadcrumb=self._rerank_include_breadcrumb)
                for unit in candidates
            ],
        )
        reranked = [
            replace(unit, rerank_score=score)
            for unit, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda unit: unit.rerank_score or 0.0, reverse=True)
        return reranked[:limit]
