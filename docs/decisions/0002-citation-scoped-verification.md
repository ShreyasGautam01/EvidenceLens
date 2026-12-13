# ADR-0002: Citation-scoped claim verification

- **Status**: accepted
- **Context**: A verifier that sees all evidence can approve a claim citing `E1`
  because `E2` supports it. That is a support check, not a citation check, and it
  hides misattribution, which is one of the most damaging grounding failures.
- **Decision**: Each claim is judged only against the evidence it cites. Unknown or
  missing citations are `unsupported`, never silently supported. Non-cited evidence is
  used only to diagnose attribution errors (`independent_support`, `contradictions`).
  The aggregate verdict is `contradicted` if any cited passage contradicts, `supported`
  if at least one supports and none contradict, otherwise `unsupported`. The ordinal
  summary is called a **support tier**, not confidence.
- **Consequences**: More precise grounding at the cost of marking uncited transitional
  sentences unsupported. Strict mode abstains on low support or attribution errors.
  An NLI verifier can be evaluated behind the same port; same-model self-critique is a
  default, not an architectural assumption.
