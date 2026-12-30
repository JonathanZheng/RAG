# Retrieval variants

Use an override extending `configs/docs.yaml`. For example, save this in
`configs/experiments/` to search short windows and return Markdown sections.

```yaml
extends: ../docs.yaml
ingest:
  chunker: {name: parent_sections, size: 400, overlap: 60}
retrieve:
  retriever: {name: small_to_big, k: 5}
```

Each section scores once by its best window. For hierarchical search use
`chunker: {name: document}` and `retriever: {name: hierarchical, n: 3, k: 5}`.
It embeds each document's section opening lines together, selects n documents
and ranks their sections. Long heading lists can hit the embedder's input limit.

Optional lists, in execution order:

- `ingest.enrichers`: `{name: contextual}` prefixes search texts using the
  full document and excerpt. `{name: hypothetical_questions}` adds one
  searchable question per chunk. Each makes one model call per chunk on
  every build. Indexing calls appear once in the first question trace.
- `retrieve.transforms`: `{name: rewrite}` replaces the query.
  `{name: multi_query, n: 3}` adds alternatives and needs
  `fusion: {name: rrf}`. Put `{name: hyde}` last to embed a hypothetical
  answer as a passage. It requires dense search.
- `retrieve.postprocessors` operate on the top k. For a local single-logit
  BERT pair classifier, put self-contained `model.onnx` and `tokenizer.json`
  in `downloads/reranker/`. Set `name: cross_encoder` with `model_hash` and
  `tokenizer_hash` from trusted SHA-256 pins. Both are checked before parsing.
  The pair limit is 512 tokens.
- `{name: temporal, as_of: "2025-01-01", half_life_days: 30}` adds a bonus
  starting at one and halving every 30 days using ISO `date` metadata.
  Undated chunks get no bonus. `{name: diversity, n: 1}` caps hits per document.
- Put `{name: compression, n: 2}` last to retain up to two sentences per
  result by distinct question word overlap, in source order. Retrieval
  metrics use the uncompressed ranking.
