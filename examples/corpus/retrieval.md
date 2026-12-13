# Retrieval

EvidenceLens combines lexical BM25 search with dense embedding search and fuses the
rankings using Reciprocal Rank Fusion. A cross-encoder reranks the fused candidates.

## Fusion

Reciprocal Rank Fusion needs no score calibration between retrievers.

## Reranking

The cross encoder scores query and passage together.
