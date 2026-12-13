# Benchmarks

Environment: Windows, Python 3.12.13, SQLite 3.53.1, CPU-only ONNX runtime.
Embedding model: `BAAI/bge-small-en-v1.5` (384 dimensions).

Reproduce with:

```powershell
uv run python scripts/benchmark.py --documents 100 --sections 40 --queries 30
```

Corpus: synthetic Markdown documents, 30 queries per run. Each run builds a fresh
database, so the numbers include cold index construction.

## Throughput and latency by corpus size

| Units | Ingest | Index (embed) | Lexical p50 / p95 | Query embedding p50 / p95 | Dense p50 / p95 (incl. embedding) |
|---|---|---|---|---|---|
| 1025 | 0.48 s | 24.19 s | 22.2 / 35.1 ms | 22.6 / 42.9 ms | 48.2 / 74.2 ms |
| 2050 | 1.06 s | 51.69 s | 38.1 / 55.2 ms | 21.2 / 34.9 ms | 83.4 / 114.8 ms |
| 4100 | 2.51 s | 107.91 s | 65.3 / 80.6 ms | 18.2 / 27.9 ms | 125.7 / 160.8 ms |

## Interpretation

- **Query embedding is roughly constant** (~20 ms). The remaining dense-search time
  is the exact vector scan, which grows linearly: approximately 26 → 62 → 108 ms for
  1k → 2k → 4k units.
- **Extrapolation**: the scan alone would cost roughly 2.6 s per dense query at 100k
  units. Exact search therefore remains the default until a corpus exceeds ~50k units
  or dense p95 exceeds 500 ms. An ANN implementation then has to be compared against
  this exact baseline for recall loss (see
  [ADR-0003](decisions/0003-exact-vector-search.md)).
- **Embedding dominates indexing** (~38 units/s on CPU). Incremental re-indexing
  reuses embeddings for unchanged units, so growing a corpus costs only new content.
- **Lexical search** also grows with the corpus (FTS5 ranking plus the join and
  generation filter), but stays well below dense search at these sizes.
- Numbers are machine-specific. They exist to make scaling behavior visible and to
  give future optimizations a baseline to beat.
