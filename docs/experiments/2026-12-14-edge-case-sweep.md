# Edge-case sweep - 2026-12-14

Revision under test: `8d2a082` plus the fixes described below.
Environment: Windows, Python 3.12.13, SQLite 3.53.1, CPU ONNX runtime.
Live LLM: Gemini (`gemini-3.5-flash-lite`) through the OpenAI-compatible endpoint.
Everything below is reproducible with the referenced tests or the benchmark script;
the probe scripts were ad-hoc and are summarized here rather than committed.

## Method

1. Probe suspicious areas with throwaway scripts against a temporary database.
2. Confirm each anomaly with a minimal reproduction.
3. Fix real defects and add a regression test.
4. Re-run the probe and the full suite.
5. Record what was fixed, what remains, and what it implies for the roadmap.

Result: **8 defects or reporting flaws fixed**, several limitations documented, and
the full suite grew from 244 to **253 passing tests**.

## Defects found and fixed

| ID | Area | Input | Observed before | Expected | Fix |
|---|---|---|---|---|---|
| EXP-01 | Ingestion | Markdown file with a UTF-8 BOM | `\ufeff# Title` parsed as a paragraph; the heading was lost | Heading at level 1 | Read text files as `utf-8-sig`; normalization strips BOM. Test: `test_utf8_bom_does_not_break_headings` |
| EXP-02 | Chunking | 5000-character unbroken token, target 32 | One chunk of **1250 tokens** | Every chunk within budget | Character-level last-resort split. Test: `test_unbroken_token_is_split_to_budget` |
| EXP-03 | Retrieval | Lexical-only index, then one document re-indexed with embeddings | The other document disappeared from lexical search | Lexical search keeps pre-generation units | Lexical filter includes `generation_id IS NULL`. Test: `test_lexical_only_units_stay_searchable_after_embedding_one_document` |
| EXP-04 | Retrieval | Query `مرحبا` or `café` | **0 hits** - the query tokenizer kept only ASCII | Match the indexed text | Unicode-aware `\w+` tokenization. Test: `test_lexical_search_handles_non_latin_terms` |
| EXP-05 | Ingestion | Setext heading (`Title` + `=====`) | Paragraph; section structure lost | Heading level 1 | Setext heading support. Test: `test_setext_headings` |
| EXP-06 | Ingestion | Empty or whitespace-only file | Silently ingested as an empty document | Clear error | `IngestionError: no extractable text` (also covers image-only PDFs). Test: `test_empty_document_is_rejected` |
| EXP-07 | Evaluation | Dataset with no answerable questions | Report showed `recall=0.000`, indistinguishable from total failure | Explicit "not evaluated" | `evaluated` count; reports render `n/a`. Test: `test_unanswerable_only_dataset_reports_no_evaluation` |
| EXP-08 | Evaluation | Answer report without unanswerable questions | `abstention precision/recall = 0.000` | Not applicable | `None` rendered as `n/a`. Test: `test_abstention_metrics_are_not_applicable_without_unanswerable_questions` |

Additionally, CJK queries now use FTS5 prefix matching (`"中文检索"*`), which lets a
query match the beginning of an unsegmented CJK run. Test:
`test_lexical_search_matches_cjk_prefix`.

## Edge-case results

### Ingestion and document model

| Case | Result | Verdict |
|---|---|---|
| Empty / whitespace-only file | `IngestionError` | Fixed (EXP-06) |
| CRLF line endings | 3 blocks, spans exact | Pass |
| Invalid UTF-8 binary with `.md` suffix | `IngestionError` | Pass |
| Duplicate content from two paths | Same document id, second ingest `skipped=True` | Pass (dedupe by design) |
| Nested headings with skipped levels (h1 -> h3 -> h2) | 4 sections; h2 re-parented to h1 | Pass |
| Lists, blockquotes, indented code | 3 blocks, text preserved | Pass |
| Markdown table | Atomic `TABLE` unit | Pass |
| Fenced code | `CODE` unit, indentation preserved | Pass |
| 195k-character document | 834 chunks, full coverage, no gaps | Pass |
| Unicode document (CJK, emoji, Arabic) | Span reconstruction exact | Pass |

### Retrieval

| Query | Result | Notes |
|---|---|---|
| `retrieval` | 1 hit | Pass |
| `مرحبا` | 2 hits | Fixed (EXP-04) |
| `café` | hit | Fixed (EXP-04) |
| `中文检索` | hit (prefix) | Improved; mid-run matching still limited |
| `🚀` | 0 hits | Known limitation: FTS5 drops emoji |
| `!!!`, empty string | 0 hits, no error | Pass |
| `'; DROP TABLE units; --` | 0 hits, no error, units intact | Pass (parameterized SQL) |
| `OR AND NOT NEAR(` | 0 hits, no error | Pass (query sanitized) |
| `alpha OR beta` | 1 hit | Treated as literal terms, not operators |

### API

| Case | Status | Verdict |
|---|---|---|
| `POST /api/search` with empty query | 422 | Pass |
| `POST /api/ask` with `top_k=100` | 422 | Pass |
| `POST /api/ask` without question | 422 | Pass |
| `GET /api/traces/trc_shared` (two matches) | 409 | Pass |
| `GET /api/traces/trc_nope` | 404 | Pass |
| Missing database | 503 | Pass |
| Bearer token required / wrong / correct | 401 / 401 / 200 | Pass |

### Evaluation

| Case | Result | Verdict |
|---|---|---|
| Gold quote absent from every document | `EvaluationError: quote not found` | Pass (fails loudly) |
| Dataset with only unanswerable questions | `evaluated=0`, metrics `n/a` | Fixed (EXP-07) |

### Live LLM runs (Gemini)

| Case | Result |
|---|---|
| Grounded lookup with verification | Cited answer `[E1]`, `[E3]`; 2/2 claims supported; tier **high** |
| Multi-hop with LLM planner | Planner produced 2 sub-queries; hop 1 finding injected into hop 2 query |
| Aggregative map-reduce | Cited synthesis across 3 source groups |
| Conversation follow-up | "what about the cross encoder?" resolved in the same conversation |
| Unanswerable question, `--verification strict` | **Abstained** (0/1 supported, tier low) |
| Low-support multi-hop answer, strict | **Abstained** (2/5 supported, tier low) |
| Missing conversation id | `error: conversation not found`, exit 1 |
| Repeated question with `--cache` | Cache row unchanged; second call was a hit |

Answer-level evaluation on the four-question demo set: correctness **3.000**,
citation precision/recall **1.000**, coverage **1.000**, risk **0.000**.
*This is a demonstration set, not evidence about general RAG quality.*

## Open issues and follow-ups

| ID | Priority | Issue | Direction |
|---|---|---|---|
| SWEEP-01 | P1 | CJK has no word segmentation; only prefix matches work | Evaluate FTS5 trigram tokenizer or a CJK segmenter in a second index; measure recall |
| SWEEP-02 | P1 | Claim splitting counts conversational preambles ("Based on the evidence:") as claims, dragging support ratio down | Skip non-factual/boilerplate spans or use an LLM claim decomposer; measure verifier accuracy on labeled claims |
| SWEEP-03 | P1 | Gold set is a 4-question demo; answer metrics are saturated and not meaningful | Build the 100-question expert-labeled set from `docs/evaluation.md` |
| SWEEP-04 | P2 | Emoji and other symbol-only queries have no lexical representation | Accept as a limitation or add a normalized symbol stream |
| SWEEP-05 | P2 | Multi-column PDF reading order is still heuristic | Column clustering with committed multi-column fixtures |
| SWEEP-06 | P2 | Console output of non-Latin text fails with plain `print` on cp1252 terminals (Rich output is fine) | Set UTF-8 console handling in scripts; document |
| SWEEP-07 | P2 | `starlette` deprecation warning for `httpx` in TestClient | Track `httpx2` migration when stable |
| SWEEP-08 | P2 | Exact dense search is linear; ANN deferred | Revisit above ~50k units or 500 ms p95 (ADR-0003) |

## Implications for planning

1. **Correctness fixes were cheap and high-value.** Four of the eight defects (BOM,
   long token, null generation, non-Latin tokenizer) would have silently degraded real
   user documents. This supports running adversarial-input sweeps before adding more
   RAG mechanisms.
2. **Evaluation edge cases were reporting bugs, not metric bugs.** They made "nothing
   evaluated" look like "everything failed", which would have poisoned later
   comparisons.
3. **The verifier is the weakest live component.** Its abstention policy works, but
   claim segmentation inflates the unsupported count. That is now a measurable target
   (SWEEP-02) rather than a vague concern.
4. **Multilingual retrieval needs an explicit tokenizer decision** (SWEEP-01), not
   more query-string patches.
