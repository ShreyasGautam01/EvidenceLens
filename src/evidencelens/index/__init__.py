"""Indexing and retrieval over ingested documents."""

from evidencelens.index.chunker import Chunk, chunk_document, estimate_tokens
from evidencelens.index.embedding import Embedder, EmbeddingConfig, FastEmbedEmbedder
from evidencelens.index.indexer import Indexer, IndexResult, embedding_text
from evidencelens.index.search import SearchHit, search_dense, search_lexical

__all__ = [
    "Chunk",
    "Embedder",
    "EmbeddingConfig",
    "FastEmbedEmbedder",
    "IndexResult",
    "Indexer",
    "SearchHit",
    "chunk_document",
    "embedding_text",
    "estimate_tokens",
    "search_dense",
    "search_lexical",
]
