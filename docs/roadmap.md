# Roadmap

Completed: **M0 Foundation**, **M1 Ingestion**, **M2 Indexing**, **M3 Baseline QA**,
**M4 Advanced Retrieval**, **M5 Verification**, **M6 Evaluation Lab**, **M7 Interfaces**,
**M8 Hardening**.

| Milestone | Scope | Exit criteria |
|---|---|---|
| **M0 Foundation** | uv project, config, logging, domain models, SQLite store + migrations, FTS5, CLI (`doctor`, `db`), CI, tests, docs | lint, mypy and tests green; `evidencelens doctor` works; CI passes |
| **M1 Ingestion** | PDF/Markdown/text parsers, normalization, section tree, char spans, content hashing | Fixture documents parse into a stable tree; span-reconstruction invariant tested |
| **M2 Indexing** | Structure-aware chunker, breadcrumb context, embedding pipeline, incremental re-index | Idempotent re-index; retrieval smoke tests on a fixture corpus |
| **M3 Baseline QA** | Hybrid retrieval + RRF + rerank, context assembly, cited generation, trace recording, `ask`/`trace` CLI | End-to-end cited answers with inspectable traces |
| **M4 Advanced retrieval** | Query classification, multi-hop decomposition, comparative/aggregative routes, section summaries, MMR | Per-query-type evaluations improve over M3 |
| **M5 Verification** | Claim splitting, claim-evidence support, conflict detection, abstention policy, confidence | Support rate and abstention metrics improve; strict mode documented |
| **M6 Evaluation lab** | Gold datasets, metric suite, ablation runner, reports | Reproducible experiment report with component ablations |
| **M7 Interfaces** | FastAPI service and trace inspector UI | Browse corpus, ask questions and inspect a full trace in the UI |
| **M8 Hardening** | Caching, profiling, packaging, documentation, benchmark write-up | Release-quality install and documented benchmarks |

Progress is reported after each milestone; `main` always passes CI.
