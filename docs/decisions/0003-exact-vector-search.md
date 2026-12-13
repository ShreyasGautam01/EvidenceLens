# ADR-0003: Exact vector search until the scaling evidence says otherwise

- **Status**: accepted
- **Context**: Dense retrieval originally scanned every stored embedding in Python.
  The alternative (FAISS, sqlite-vec, HNSW) adds dependencies and recall loss that
  must be measured, not assumed.
- **Decision**: Keep exact cosine search as the default and correctness baseline.
  Introduce a `VectorIndex` port with an `ExactNumpyIndex` implementation so an ANN
  backend is a configuration change. Adopt ANN only when a corpus exceeds ~50k units
  or dense p95 exceeds 500 ms, and only after comparing it against exact search on
  recall@k and latency.
- **Consequences**: At 4100 units dense search is ~126 ms p50 (including ~20 ms of
  query embedding), which is acceptable for local interactive use. The measured
  scaling curve is in [benchmarks.md](../benchmarks.md). ANN work is deferred with
  evidence rather than skipped.
