# EvidenceLens

Local-first, evidence-centric research intelligence over private document collections.

EvidenceLens turns a set of documents into an interrogable knowledge environment where
every answer is traceable to the evidence it was built from. It is not a RAG chatbot:
retrieval, evidence selection, grounding and verification are first-class, inspectable
stages, and each of them is measured rather than assumed.

## Principles

1. **Evidence over fluency** - every claim is cited or explicitly marked uncertain.
2. **Inspectability by default** - each query produces a trace of what happened and why.
3. **Local-first and private** - documents and indexes stay on disk; only configured
   LLM calls leave the machine.
4. **Evaluation-driven** - a retrieval or reasoning component is adopted only when an
   ablation shows it earns its complexity.
5. **Incremental** - corpora grow; indexing is deterministic and idempotent.

## Status

All milestones **M0-M8** are implemented: project scaffold, configuration, domain
models, SQLite store with versioned migrations and an FTS5 index, CLI, CI,
structure-aware ingestion for PDF, Markdown and plain text, retrieval units with local
embeddings, BM25 and exact vector search, hybrid retrieval with RRF and cross-encoder
reranking, budgeted evidence assembly, grounded generation with citations, persisted
query traces, query classification and planning, multi-query retrieval, comparative
topic splitting, MMR diversity, claim-level verification with confidence and abstention
policies, a reproducible retrieval-ablation harness, a local FastAPI service with a
trace-inspector UI, an opt-in LLM cache, and documented benchmarks.

Post-release hardening (**R1-R6**) is also complete: provider capability profiles,
citation-scoped verification with support tiers, generation-safe embedding indexes,
collection scoping, atomic checksummed migrations, untrusted-evidence prompt
boundaries, evaluation schema v2 with stable quote labels and graded metrics with
bootstrap CIs, answer/abstention/selective-risk reporting, precise page provenance,
persisted blocks with table/code units, selective context expansion, explicit token
accounting, dependent multi-hop retrieval, map-reduce synthesis for aggregative
questions, conversation state with follow-up rewriting, comparative plans that keep
the original question and shared criteria, real PDF fixtures, honest format support,
optional API bearer-token protection, a trace reproducibility manifest, a vector-index
port and a documented scaling study. See [docs/roadmap.md](docs/roadmap.md).

## Requirements

- Python 3.12 (managed by [uv](https://docs.astral.sh/uv/))
- No external services for the foundation; generation later needs an
  OpenAI-compatible LLM endpoint (local or hosted)

## Quickstart

```powershell
uv sync
uv run evidencelens doctor
uv run evidencelens db init
uv run evidencelens db status
```

`doctor` checks the Python version, SQLite/FTS5 support, data-directory writability,
database schema state and configured models without mutating anything.

## CLI

```
evidencelens version           # print the version
evidencelens doctor            # environment and configuration diagnostics
evidencelens db init           # create the data directory and apply migrations
evidencelens db status         # show the current schema version
evidencelens add FILE...       # ingest PDF/Markdown/text documents
evidencelens docs list         # list ingested documents
evidencelens docs show ID      # show a document's section tree
evidencelens index [ID...]     # chunk + embed documents (--no-embeddings for lexical only)
evidencelens search QUERY      # search units (--mode lexical|dense, --limit N)
evidencelens ask QUESTION      # grounded, cited answer (--planner, --no-mmr, --verification)
evidencelens trace list        # recent query traces
evidencelens trace show ID     # every stage of one trace
evidencelens eval run DATASET  # retrieval ablation with reproducible reports
evidencelens eval validate D  # validate a gold dataset (--corpus resolves labels)
evidencelens eval stats D     # dataset composition and label density
evidencelens eval answers D   # answer matrix: correctness, citations, abstention, risk
evidencelens eval claims D    # verifier accuracy on labeled claims
evidencelens serve            # local API + trace inspector at http://127.0.0.1:8000
```

`serve --host 0.0.0.0` requires `--token` (or `EVIDENCELENS_API_TOKEN`); the API then
requires `Authorization: Bearer <token>`. The inspector UI has a field for it.

`ask` verifies its own claims by default (`--verification basic`). Use
`--verification strict` to abstain when claims are unsupported or contradicted, or
`--verification off` to skip the extra model call. `--min-support` sets the support
ratio threshold.

`ask` needs an LLM endpoint: set `EVIDENCELENS_LLM_API_KEY` for a hosted
OpenAI-compatible API, or `EVIDENCELENS_LLM_BASE_URL` for a local server (Ollama,
vLLM, LM Studio). Ingestion, indexing and search work fully offline.

The first `index` run downloads the embedding model (BGE-small by default, ~130 MB)
from Hugging Face and caches it locally. `--no-embeddings` builds a lexical-only index
without any model download.

Global options (before the command): `--data-dir PATH`, `--log-level LEVEL`,
`--json-logs`.

## Configuration

Settings are read with the following precedence (highest first):

1. explicit arguments,
2. environment variables (`EVIDENCELENS_*`),
3. `.env`,
4. `evidencelens.toml`,
5. defaults.

See [.env.example](.env.example) and [evidencelens.example.toml](evidencelens.example.toml).
API keys are never logged, persisted or committed.

## Project layout

```
src/evidencelens/
  cli.py            command-line interface
  config.py         settings and precedence rules
  errors.py         exception hierarchy
  logging.py        human and JSON log output
  ingest/           parsers, normalization, section trees, ingestion service
  index/            chunking, embeddings, indexing service, lexical/dense search
  retrieve/         hybrid retrieval, RRF fusion, MMR diversity, reranking
  reason/           query classification and planning
  verify/           claim splitting, support checking, confidence and abstention
  evaluate/         gold datasets, retrieval metrics, ablation runner
  generate/         LLM port, evidence context, prompts, citations
  api/              FastAPI service and the trace-inspector UI
  answer.py         end-to-end answer orchestration
  tracing.py        persisted, stage-by-stage query traces
  models/           domain models (document tree, query traces)
  store/            SQLite lifecycle, migrations, FTS5 index
  utils/            hashing and deterministic ids
tests/              unit and integration tests
examples/           small corpus, gold dataset and end-to-end walkthrough
docs/               architecture and roadmap
```

## Development

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

CI runs the same checks on every push to `main` and on pull requests.

## Documentation

- [Deployment](docs/deployment.md)
- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Evaluation](docs/evaluation.md)
- [Benchmarks](docs/benchmarks.md)
- [Experiment log](docs/experiments/2026-12-14-edge-case-sweep.md)
- [Wave 1 evaluation results](docs/experiments/2026-12-14-wave1-evaluation.md)
- [Examples](examples/README.md)
