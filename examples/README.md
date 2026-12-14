# Examples

A tiny corpus and gold dataset for trying the pipeline end to end.

```powershell
uv run evidencelens --data-dir .demo db init
uv run evidencelens --data-dir .demo add examples/corpus/*.md
uv run evidencelens --data-dir .demo index
uv run evidencelens --data-dir .demo eval validate examples/eval/questions.json --corpus
uv run evidencelens --data-dir .demo eval stats examples/eval/questions.json
uv run evidencelens --data-dir .demo eval run examples/eval/questions.json --output .demo/eval
uv run evidencelens --data-dir .demo eval answers examples/eval/questions.json --configs baseline --limit 2
uv run evidencelens --data-dir .demo eval claims examples/eval/claims.json
```

The first `index` downloads the embedding model (~130 MB). Dataset questions label
relevant material with `expected_phrases`, which stay stable across re-indexing;
`relevant_document_ids` is also supported when document ids are known.

To answer with a language model as well:

```powershell
$env:EVIDENCELENS_LLM_API_KEY = "..."      # or EVIDENCELENS_LLM_BASE_URL for a local server
uv run evidencelens --data-dir .demo ask "How does fusion avoid score calibration?"
uv run evidencelens --data-dir .demo trace list
uv run evidencelens --data-dir .demo trace show <trace-id>
```
