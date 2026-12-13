# Architecture

EvidenceLens is a local-first, evidence-centric knowledge intelligence system over
private document collections. This document describes the architecture that the
milestones build towards; M0 implements the foundation.

## Design goals

- Answers grounded in retrieved evidence, with claim-level citations.
- Full inspectability: every query persists what was retrieved, selected and verified.
- Local-first storage; pluggable LLM providers.
- Evaluation-driven adoption of RAG techniques.

## Layered design

```
CLI / FastAPI
   └── services: ingest · index · retrieve · reason · generate · verify · evaluate
         └── ports: Parser · Embedder · Reranker · LLM · VectorIndex · Store
               └── adapters: pypdf/pdfplumber · fastembed (ONNX) · cross-encoder
                             · OpenAI-compatible/Anthropic/Ollama · NumPy/FAISS · SQLite
```

Services depend on narrow ports; adapters are replaceable. This keeps model choices
experimental rather than architectural.

## Data model

```
Collection → Document → Section (tree) → Block → Unit (retrievable leaf, char span)
Query → QueryTrace → Stage → Evidence → Answer → Claim → Citation → Unit(span)
```

- **Document**: one source file, content-hashed for idempotent re-ingestion, plus a
  page map from character offsets to source pages.
- **Section**: heading-tree node with a path/breadcrumb and page range.
- **Block**: a normalized parser block (heading, paragraph, table, code) persisted
  with its span, section and pages so chunking can distinguish structure.
- **Unit**: the retrieval leaf. Small enough to embed precisely, linked to its parent
  section so context can be expanded at generation time. Every unit keeps an exact
  character span into the normalized source text, so citations are substrings, never
  regenerated quotes.
- **QueryTrace**: the persisted record of one question: plan, stages, timings,
  candidates, reranking, expansions, selected evidence, token accounting, claims,
  verification verdicts and answer.

## Storage

A single SQLite database is the source of truth:

- relational tables for the document tree, traces and embeddings,
- **FTS5** for lexical (BM25) retrieval over units,
- embeddings as blobs for in-process vector search.

Exact NumPy vector search is the baseline; ANN indexes (FAISS/sqlite-vec) are an
optimization added only when a corpus size study justifies them, measured against the
exact baseline.

## Retrieval pipeline (target)

1. **Query understanding** - classify the question (lookup, multi-hop, comparative,
   aggregative, follow-up, unanswerable) and build a retrieval plan.
2. **Candidate generation** - hybrid retrieval: BM25 + dense embeddings, fused with
   Reciprocal Rank Fusion, with metadata filters.
3. **Reranking** - cross-encoder over the fused top-N (breadcrumb + passage by
   default), then diversity (MMR) when the question type benefits.
4. **Selective expansion** - adjacent units of the same section are added only when
   they share query terms, within a small budget, and each expansion is traced.
5. **Context assembly** - budgeted with an explicit token counter, de-duplicated,
   order-preserving evidence with stable evidence ids and exact spans.
6. **Grounded generation** - answer with mandatory `[E#]` citations.
7. **Verification** - split into atomic claims, check entailment against *cited*
   evidence only, diagnose attribution errors, abstain under policy.

Verification modes: `basic` annotates low-support answers and reports confidence,
`strict` abstains on low support or any contradiction, `off` skips the extra model
call. Confidence is derived from measured support, never from the model's own
self-report.

Advanced strategies (query decomposition, dependent multi-hop retrieval, map-reduce
synthesis for aggregative questions, comparative plans that preserve shared criteria,
conversation-aware follow-up rewriting, hierarchical summaries) are introduced per
milestone and kept only if ablations show improvement.

## Query strategies

| Plan type | Retrieval | Generation |
|---|---|---|
| lookup | one hybrid pass | direct answer |
| comparative | original question + per-topic queries with the shared criterion; MMR | compare sides |
| multi-hop | sequential hops; earlier findings are injected into later queries | step-by-step synthesis |
| aggregative | broad retrieval; MMR | map per source, then reduce |
| follow-up | previous turns are used to rewrite the question | direct answer |

Every strategy records its plan and intermediate steps in the trace. Retrieval
expansions, hop findings, map summaries and rewrites are all inspectable.

## Conversations

Conversation turns live in SQLite (`conversations`, `conversation_turns`). A follow-up
is rewritten into a standalone query by a `QueryRewriter` (deterministic by default,
LLM-backed optionally) before planning, so retrieval never depends on unresolved
pronouns. The original and rewritten questions are both stored in the trace.

## Extensibility points

- Parsers for PDF, Markdown and text today; HTML and DOCX are planned and
  intentionally absent from the format enum until implemented.
- Embedding and reranking models.
- LLM providers via an OpenAI-compatible interface.
- Vector index implementations.
- Evaluation datasets and metric suites.

## Interfaces

- **CLI** (`evidencelens`): ingest, index, search, ask, trace inspection, evaluation.
- **HTTP API** (`evidencelens serve`): FastAPI with injectable dependencies. Endpoints
  cover health, documents, search, ask, and traces. The single-page trace inspector is
  served from the package, has no build step, and makes no external requests.

Answers are always accompanied by a trace id, so anything shown in a UI can be
reconstructed and audited from the stored trace.

## Evaluation

The evaluation lab (`evidencelens/evaluate`) compares retrieval configurations on a
gold dataset and produces reproducible JSON/Markdown reports. Each report records the
dataset content hash, embedding and reranker models, git revision and timestamp.

- **Dataset labels**: `relevant_document_ids` or `expected_phrases`. Phrases are stable
  across re-indexing because unit ids change with content.
- **Retrieval metrics**: recall@k over expected aspects, aspect-aware nDCG@k (capped at
  1.0), and MRR.
- **Configurations**: lexical, dense, hybrid, hybrid+rerank, hybrid+rerank+MMR.
- **Reproducibility**: identical corpus, dataset and models produce identical metrics.

The same harness is the gate for every future RAG mechanism: a technique is kept only
when it improves a measured metric without unacceptable cost.
