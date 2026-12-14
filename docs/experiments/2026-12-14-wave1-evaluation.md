# Wave 1 evaluation results - 2026-12-14

Follow-up to the [edge-case sweep](2026-12-14-edge-case-sweep.md). This records the
first run of the evaluation tooling built to make later RAG decisions defensible.

Environment: Windows, Python 3.12.13, BGE-small embeddings, Gemini
(`gemini-3.5-flash-lite`) for generation/verification.

## Expanded demo dataset

`examples/eval/questions.json`, now 9 questions over the 4-document example corpus:

- 4 lookup, 1 comparative, 1 multi-hop, 1 aggregative, 1 table, 1 unanswerable
- 11 graded evidence labels, 8 questions with required aspects
- every quote resolves against the corpus (`eval validate --corpus`)

## Retrieval ablation

`eval run examples/eval/questions.json --configs lexical,dense,hybrid`, k=10,
candidate pool 50.

| config | recall@10 | precision@10 | nDCG@10 | MRR | diversity | source coverage |
|---|---|---|---|---|---|---|
| lexical | 0.958 | 0.253 | 0.925 | 0.938 | 0.924 | 1.000 |
| dense | 1.000 | 0.139 | 0.794 | 0.708 | 0.962 | 1.000 |
| hybrid | 1.000 | 0.139 | 0.926 | 0.938 | 0.962 | 1.000 |

Interpretation: dense retrieval maximizes recall but ranks worse on this corpus;
hybrid keeps dense recall and lexical ranking quality. With nine questions and huge
bootstrap intervals, this demonstrates that the harness now *differentiates*
configurations - it is not evidence of general RAG quality.

## Claim-level verifier evaluation (live)

`eval claims examples/eval/claims.json` against the real model:

| metric | value |
|---|---|
| claims | 2 |
| accuracy | 0.500 |
| macro F1 | 0.333 |
| F1 supported | 1.000 |
| F1 contradicted | 0.000 |
| F1 unsupported | 0.000 |

Observation: the verifier accepted the one deliberately unsupported claim
(a misstatement about what the cited passage says). This independently confirms the
earlier finding that verifier accuracy is the weakest live component and makes it a
measurable target rather than a vague concern.

## Tooling added in this wave

| Command / API | Purpose |
|---|---|
| `eval stats DATASET` | composition: types, answerable/unanswerable, label density, duplicates |
| `eval validate DATASET --corpus` | resolve every quote against the indexed corpus |
| `--allow-heldout` guard | refuses held-out runs unless explicitly allowed |
| `eval answers --configs ...` | answer-level matrix: baseline, no-verify, strict, no-expand, no-mmr, llm-planner |
| `eval claims DATASET` | verifier accuracy, macro F1 and confusion matrix on labeled claims |

## Open items

- The 100-question expert-labeled set is still the main gap; the demo set is for
  plumbing only.
- Judge-human agreement is not measured yet (needs a human-reviewed sample).
- The verifier accepted a bad claim; prompt and claim-extraction improvements are the
  next quality work.
