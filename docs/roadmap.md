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

## Post-release remediation

Driven by an external architecture review. Work is gated on measured evidence.

| Phase | Scope | Status |
|---|---|---|
| R1 Correctness | provider profiles, citation-scoped verification, MMR ablation, embedding generations, collection filters, atomic migrations, untrusted-evidence prompts | complete |
| R2 Evaluation | v2 datasets, stable label resolution, graded metrics with CIs, answer/abstention/selective-risk reports | complete |
| R3 Evidence quality | page maps, persisted blocks and table units, selective expansion, reranker context, token accounting | complete |
| R4 Query reasoning | dependent multi-hop, aggregative map-reduce, conversation state, comparative criteria | complete |
| R5 Document intelligence | committed PDF fixtures, layout improvements, format honesty | complete |
| R6 Product/ops | API safeguards, trace manifest, scaling study and ANN port | complete |

## Improvement waves (post-remediation)

| Wave | Scope | Status |
|---|---|---|
| I1 Evaluation tooling | stats, corpus validation, held-out guard, answer matrix, claim-level evaluation, expanded demo set | tooling complete; expert-labeled 100-question set pending |
| I2 Verification accuracy | claim extraction, verifier prompt, NLI decision | claim extraction + quote-grounded verdicts complete; NLI decision pending |
| I3 Multilingual retrieval | CJK tokenizer spike and decision | trigram index adopted and fused; 2-char terms and emoji remain limited |
| I4 Document intelligence | multi-column PDF, table-aware answering | multi-column reading order complete; table-aware answering pending |
| I5 Scale and ops | synthetic-vector scaling, ANN decision | ANN implemented and measured; real-embedding recall 0.990 at ~5k units, 100k unverified |
