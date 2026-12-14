# ADR-0003: Exact vector search until the scaling evidence says otherwise

- **Status**: accepted; amended 2026-12-14 (ANN adopted after measurement)
- **Context**: Dense retrieval originally scanned every stored embedding in Python.
  The alternative (FAISS, sqlite-vec, HNSW) adds dependencies and recall loss that
  must be measured, not assumed.
- **Decision**: Keep exact cosine search as the default and correctness baseline.
  Introduce a `VectorIndex` port with an `ExactNumpyIndex` implementation so an ANN
  backend is a configuration change. Adopt ANN only when a corpus exceeds ~50k units
  or dense p95 exceeds 500 ms, and only after comparing it against exact search on
  recall@k and latency.
- **Decision (2026-12-14, revised by measurement)**: the scaling study crossed the
  trigger. HNSW candidate generation with exact rescoring now backs dense search when
  an artifact exists: 16-27 ms vs 109-815 ms exact at 10k-100k units, with recall@10 of
  1.00/0.99/0.925 on random vectors. Artifacts are generation-scoped and validated by
  a unit revision counter; filtered queries still use exact search. See
  [benchmarks.md](../benchmarks.md) and the Wave 5 experiment log.
- **Consequences**: Exact search remains the correctness baseline and the fallback
  (no artifact, collection-filtered queries, embedding mismatch). ANN artifacts add
  disk usage and must be rebuilt when units change; the unit revision counter makes
  stale artifacts unusable. Recall on random vectors is 0.925 at 100k units; recall on
  real embeddings still needs verification.
