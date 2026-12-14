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

Real-text corpus, `scripts/benchmark.py`:

| Units | Ingest | Index (embed) | Lexical p50 / p95 | Query embedding p50 / p95 | Dense p50 / p95 (incl. embedding) |
|---|---|---|---|---|---|
| 1025 | 0.48 s | 24.19 s | 22.2 / 35.1 ms | 22.6 / 42.9 ms | 48.2 / 74.2 ms |
| 2050 | 1.06 s | 51.69 s | 38.1 / 55.2 ms | 21.2 / 34.9 ms | 83.4 / 114.8 ms |
| 4100 | 2.51 s | 107.91 s | 65.3 / 80.6 ms | 18.2 / 27.9 ms | 125.7 / 160.8 ms |

Synthetic-vector probe, `scripts/scale_probe.py` (random normalized vectors inserted
directly; query embedding is real and included). Exact scan vs HNSW candidates
(`efSearch=1024`) with exact rescoring:

| Units | Exact p50 / p95 | ANN p50 / p95 | Recall@10 | Database | ANN artifact |
|---|---|---|---|---|---|
| 10,000 | 108.9 / 153.8 ms | 16.2 / 19.8 ms | 1.000 | 21.7 MB | 17.4 MB |
| 50,000 | 497.0 / 551.9 ms | 22.4 / 26.9 ms | 0.990 | 107.9 MB | 86.9 MB |
| 100,000 | 814.5 / 876.6 ms | 26.7 / 30.7 ms | 0.925 | 215.9 MB | 173.9 MB |

Real-text corpus (120 synthetic Markdown documents embedded with the real model,
4920 units), `scripts/scale_probe.py --real`:

| Units | Exact p50 / p95 | ANN p50 / p95 | Recall@10 | ANN artifact |
|---|---|---|---|---|
| 4920 | 202.5 / 246.8 ms | 46.0 / 79.3 ms | 0.990 | 8.6 MB |

Absolute exact timings vary 20-40% between runs (OS cache, machine load); the
within-run ANN/exact ratio is the meaningful number.

## Interpretation

- **Query embedding is roughly constant** (~20 ms). The rest of exact dense search is
  a linear scan; ANN replaces it with a graph search plus exact rescoring.
- **ANN is a 30-40x speedup at 50k-100k units** with 92.5-100% recall@10. Recall here
  is measured on deliberately worst-case random vectors; real embeddings cluster and
  are expected to be at least as HNSW-friendly, but that has not been measured.
- **Exact rescoring is essential.** Pure HNSW top-10 recall collapsed at scale
  (0.46 at 100k); ANN is used to generate candidates and the final ranking is computed
  exactly from their stored vectors.
- **Collection-filtered queries use the exact path**, because the ANN artifact cannot
  apply a metadata filter.
- **Embedding dominates indexing** (~38 units/s on CPU). Incremental re-indexing
  reuses embeddings for unchanged units, so growing a corpus costs only new content.
- **Lexical search** also grows with the corpus (FTS5 ranking plus the join and
  generation filter), but stays well below dense search at these sizes.
- Numbers are machine-specific. They exist to make scaling behavior visible and to
  give future optimizations a baseline to beat.
