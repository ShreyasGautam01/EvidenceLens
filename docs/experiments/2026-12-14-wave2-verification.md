# Wave 2 verification results - 2026-12-14

Changes: claim-extraction port (heuristic + LLM), Markdown/discourse cleanup, and
quote-grounded verdicts (a supported/contradicted check without a verbatim quote from
the cited evidence is downgraded to unsupported).

Environment: Windows, Python 3.12.13, Gemini (`gemini-3.5-flash-lite`).

## Live multi-hop question (before vs. after)

Question: *"Which section explains score calibration, and then what does the reranking
section say happens to the fused candidates?"* - LLM planner, strict verification,
same 4-document corpus.

| | claims | supported | support ratio | tier | outcome |
|---|---|---|---|---|---|
| before | 5 | 2 | 0.40 | low | **abstained** |
| after | 2 | 2 | 1.00 | high | **answered** |

The change is attributable to claim extraction: the conversational preamble
("Based on the provided evidence:") and bullet scaffolding no longer count as
unsupported claims. The answer content itself is unchanged in substance.

## Live claim-level evaluation

`eval claims examples/eval/claims.json` (2 claims):

| metric | before | after |
|---|---|---|
| accuracy | 0.500 | 0.500 |
| macro F1 | 0.333 | 0.333 |
| F1 supported | 1.000 | 1.000 |
| F1 unsupported | 0.000 | 0.000 |

Inspection: the one error is claim *"The cross encoder embeds query and passage
separately [E2]"* labeled `unsupported` but predicted `contradicted`. The cited
passage says the cross encoder *scores* query and passage together; it does not assert
the negation of the claim. Tightening the rubric in the prompt (explicit opposite, not
silence or a different aspect) did not change the model's label.

Decision: **stop tuning on two claims.** The honest conclusion is that the verifier
over-commits to contradiction, and settling it needs a larger labeled set with
annotation guidelines and agreement, plus a comparison against an NLI verifier.

## Unit-level evidence

- 9 new tests: preamble removal, Markdown stripping, short-fragment merging,
  LLM-extractor parsing/fallback, missing-quote downgrade, fabricated-quote downgrade,
  verbatim-quote acceptance.
- 273 tests total, ruff and mypy clean.

## Follow-ups

- Build the 150-200 claim labeled set before further verifier changes.
- Evaluate an NLI verifier behind the existing `ClaimVerifier` port.
- The judge/verifier is still the same LLM as the generator; independence is a
  measured comparison, not an assumption.
