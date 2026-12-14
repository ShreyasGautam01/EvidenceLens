# Wave 3 multilingual retrieval results - 2026-12-14

## Spike

Synthetic corpus: 30 Chinese documents, each a paragraph with punctuation and a unique
mid-sentence marker (`主题NN`). Question: the marker. Metric: recall@10 of the source
document.

| backend | recall@10 | query p50 |
|---|---|---|
| unicode61 + CJK prefix (previous) | **0.000** | 1.5 ms |
| FTS5 trigram | **1.000** | 1.5 ms |
| RRF fusion of both | **1.000** | ~0 ms |

Index size on this corpus: unicode61 40,960 bytes, trigram 16,384 bytes (corpus is small
and repetitive; the trigram index is expected to grow relatively more on larger
corpora).

Nuance: a query that is a *prefix* of a unicode61 token (`关于主题07`) is still served
by unicode61 (1 hit). Trigram is not strictly better; it covers the complementary case.

## Decision

Adopt trigram as a **routed secondary index**, fused with unicode61 by RRF whenever the
query contains CJK terms of at least 3 characters. This meets the pre-declared rule
(>=20 point recall improvement, <=2x index size, <=20 ms latency).

## Implementation

- Migration 7 adds `units_fts_trigram` (external content over `units`) with
  insert/update/delete triggers and a rebuild for existing rows.
- `search_lexical` queries both indexes for CJK queries and fuses rankings by RRF
  (`k=60`); non-CJK queries use only unicode61.
- Collection and generation filters apply to both backends.

## Remaining limitations

- Two-character CJK terms cannot use trigram and usually return nothing.
- Emoji and other symbols are not represented in either lexical index.
- The trigram index doubles FTS write cost; measured size on real corpora should be
  re-checked before large-corpus deployment.

## Tests

2 new tests: mid-run CJK matching, trigram trigger synchronization. 275 total.
