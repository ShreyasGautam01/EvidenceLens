"""Retrieval: candidate generation, fusion, diversity and reranking."""

from evidencelens.retrieve.fusion import RetrievedUnit, fuse_hits, merge_units
from evidencelens.retrieve.mmr import jaccard_similarity, mmr_select
from evidencelens.retrieve.rerank import CrossEncoderReranker, Reranker
from evidencelens.retrieve.retriever import HybridRetriever

__all__ = [
    "CrossEncoderReranker",
    "HybridRetriever",
    "Reranker",
    "RetrievedUnit",
    "fuse_hits",
    "jaccard_similarity",
    "merge_units",
    "mmr_select",
]
