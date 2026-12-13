# Benchmarks

Environment: Windows, Python 3.12.13, SQLite 3.53.1, CPU-only ONNX runtime.
Embedding model: `BAAI/bge-small-en-v1.5` (384 dimensions).

Reproduce with:

```powershell
uv run python scripts/benchmark.py --documents 50 --sections 40 --queries 30
```

Corpus: 50 synthetic Markdown documents, **2050 retrieval units**, 30 queries.

| Stage | Result |
|---|---|
| Ingest 50 documents | 0.93 s |
| Index 2050 units (embed + store) | 53.25 s (~38 units/s) |
| Lexical search p50 / p95 | 32.7 ms / 42.5 ms |
| Dense search p50 / p95 | 75.8 ms / 104.3 ms |

## Interpretation

- **Embedding dominates indexing.** The ONNX model runs on CPU at roughly 38
  units/s. Incremental re-indexing reuses embeddings for unchanged units, so
  growing a corpus costs only the new content.
- **Dense search is exact brute force**, O(N) over all unit embeddings loaded from
  SQLite. At 2k units it is ~76 ms; the `VectorIndex` port exists so an ANN index
  (FAISS or sqlite-vec) can replace it at 10^5+ units, measured against this exact
  baseline.
- **Lexical search overhead is mostly fixed** (FTS5 tokenization and BM25), so it
  scales sublinearly with corpus size.
- Numbers are indicative and machine-specific. They exist to make scaling behavior
  visible and to give future optimizations a baseline to beat.
