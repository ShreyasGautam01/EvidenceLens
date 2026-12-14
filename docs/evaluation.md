# Evaluation

EvidenceLens separates four questions that are easy to conflate:

1. **Retrieval**: was the right passage found?
2. **Answer**: was the resulting answer correct and complete?
3. **Grounding**: do its citations actually support its claims?
4. **Risk**: when it chooses to answer, how often is it wrong? (selective risk)

This document defines the dataset format, metric formulas, the experiment protocol and
the reproducibility contract.

## 1. Dataset format (schema v2)

```json
{
  "schema_version": 2,
  "name": "ml-papers-dev",
  "split": "dev",
  "questions": [
    {
      "id": "Q001",
      "question": "Which model performs best under distribution shift?",
      "type": "comparative",
      "answerable": true,
      "expected_evidence": [
        {
          "quote": "Model A reached 95% recall on the shifted set",
          "relevance": 3,
          "source_uri": "papers/model-a.pdf"
        }
      ],
      "required_aspects": ["model performance", "distribution-shift conditions"],
      "reference_answer": "Model A, with 95% recall."
    }
  ]
}
```

- `expected_evidence[].quote` is an exact quote from the document (whitespace runs and
  line wrapping are tolerated).
- `relevance` is graded `0..3` (`3` = directly answers, `2` = supports, `1` = related).
- `source_uri` is optional and matched as a normalized path suffix.
- `answerable: false` questions need no labels and exercise abstention.
- `required_aspects` are used by the answer judge and aspect coverage.
- `reference_answer` is optional but strongly recommended for answer evaluation.

Schema v1 datasets (`expected_phrases`, `relevant_document_ids`, no quotes) remain
loadable. Their labels are converted to relevance grade 2 and are explicitly coarser.

## 2. Label resolution

At evaluation time (`evaluate/resolution.py`):

1. Each quote is located in the stored normalized document text. Matching is exact
   first, then whitespace-insensitive (a quote may span wrapped lines).
2. The gold character span is mapped to **every unit of the active generation that
   overlaps it**. A unit's grade is the maximum grade of the labels it overlaps.
3. A label that cannot be resolved is an **error**, never a silent zero: a typo in a
   quote or an unindexed document must fail loudly.
4. Lexical-only indexes have no embedding generation; labels resolve against all units.

Because unit ids change when documents change, labels are never stored as unit ids.

## 3. Splits and anti-overfitting

- `dev` is for tuning retrieval, chunking and prompting.
- `heldout` is touched only for release claims.
- `test` is reserved for external or later evaluation.
- Reports always state the split, and every metric is also reported per question type.

Tuning repeatedly against one set overfits the architecture to the benchmark; the
split discipline is part of the method, not paperwork.

## 4. Retrieval metrics

For a question with gold graded units `G` and retrieved ranked ids `R@k`:

| Metric | Definition |
|---|---|
| Recall@k | `|R@k ∩ G| / |G|` |
| Precision@k | `|R@k ∩ G| / k` |
| nDCG@k | `DCG@k / IDCG@k`, gain `2^rel - 1`, discount `log2(rank + 1)` |
| MRR | `1 / rank` of the first relevant unit |
| Source coverage | fraction of gold documents represented in `R@k` |
| Diversity | `1 - mean pairwise Jaccard` over returned texts |

All means come with a **95% percentile bootstrap CI** (1000 resamples, fixed seed 0),
so a two-point difference on a small set is not mistaken for an improvement.

## 5. Answer metrics

`evidencelens eval answers DATASET` runs the full answer pipeline and grades:

- **Correctness (0-3)**: LLM judge against the reference answer and required aspects.
  Unanswerable questions are graded deterministically: `3` for abstaining, `0` otherwise.
  The judge prompt is versioned, cached and spot-checked by humans.
- **Citation precision**: cited evidence that is gold-relevant / all cited evidence.
  Invalid citation ids count against precision.
- **Citation recall**: gold aspects cited / all gold aspects.
- **Abstention precision/recall**: correct abstentions over all abstentions, and over
  all unanswerable questions.
- **Coverage**: answered questions / all questions.
- **Risk**: incorrect answered questions / answered questions.
- **Selective risk by support tier**: `(coverage, risk)` for each tier. An answerer that
  covers 100% at high risk is worse than one that covers 80% at low risk.

The judge is a proxy, not ground truth. Reports label its scores as judge-derived, and a
human audit sample is expected before drawing conclusions.

## 6. Ablation protocol

1. Register each configuration by name (`lexical`, `dense`, `hybrid`, `hybrid+rerank`,
   `hybrid+rerank+mmr`, ...) and hash its full settings into the report.
2. Give every configuration the **same candidate pool** before any truncation or
   diversification; otherwise the comparison is invalid.
3. Pre-register the primary metric and the decision threshold before running.
4. Adopt a change only when the primary metric improves beyond the CI half-width and
   cost does not regress beyond the agreed budget.
5. Keep the JSON report (`--output`) for audit; Markdown is for reading.

## 7. Reproducibility contract

Every report and trace must record:

- package version and git SHA,
- dataset hash and split,
- `k`, `candidate_k`, RRF `k`, MMR lambda, context budget, token counter identity,
- embedding model and **index generation** (config hash + dimension),
- reranker model, planner, verification mode,
- seed(s), cache hit/miss counts and token usage when available.

If an answer changes, the manifest must be sufficient to attribute the change to a
specific component.

## 8. Authoring guide

- Prefer short, specific, verbatim quotes that uniquely identify the passage.
- Grade `3` only when the passage alone answers the question; `2` when it supports the
  answer; `1` when it is context.
- Include hard negatives, unanswerable questions, multi-document questions,
  contradictory sources, numerical/table questions and comparative questions.
- Validate with `evidencelens eval validate DATASET`; resolution errors surface on the
  first `eval run`.

## 9. Commands

| Command | What it does |
|---|---|
| `eval stats DATASET` | Dataset composition, label density, duplicate quotes |
| `eval validate DATASET [--corpus]` | Schema validation; `--corpus` resolves every quote against the local index |
| `eval run DATASET --configs ...` | Retrieval ablation with CIs; `--output` writes JSON + Markdown |
| `eval answers DATASET --configs ...` | Answer-level matrix (baseline, no-verify, strict, no-expand, no-mmr, llm-planner) |
| `eval claims DATASET` | Verifier accuracy, macro F1 and confusion matrix on labeled claims |

`eval run` and `eval answers` refuse a `heldout` dataset unless `--allow-heldout` is
passed, so held-out questions cannot be used for tuning by accident.

## 10. Answer-evaluation matrix

`eval answers` runs each named `AnswerConfig` (planner, verification mode, MMR,
expansion, multi-hop, map-reduce) over the dataset and reports correctness, citation
precision/recall, abstention precision/recall, coverage and risk per config. Reports
record the LLM and judge model names. `--limit N` bounds cost while iterating.

## 11. Claim-level evaluation

```json
{
  "name": "claim-support-dev",
  "answers": [{
    "id": "A1",
    "evidence": [{"id": "E1", "text": "..."}],
    "answer": "...",
    "claims": [{"text": "...", "citations": ["E1"], "label": "supported"}]
  }]
}
```

Labels are `supported`, `contradicted` or `unsupported`. The loader rejects unknown
labels, citations to evidence that is not in the answer, and duplicate answer ids.
The report gives accuracy, per-verdict F1, macro F1 and a confusion matrix. This is
the metric that decides whether a verifier change is an improvement.

## 12. Known limitations

- No inter-annotator agreement study yet.
- The LLM judge is uncalibrated; agreement with humans is sampled, not proven.
- The example corpus is a demonstration set, not evidence for architecture claims.
- Answer evaluation currently requires a configured LLM; retrieval evaluation does not.
