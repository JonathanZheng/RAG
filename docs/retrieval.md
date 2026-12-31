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
  every build. Indexing calls appear once in the separate `indexing_trace`, including on failure.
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

## Local reranker

Tested with [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)
at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Copy
`onnx/model.onnx` and `tokenizer.json` from that revision into
`downloads/reranker/` using their basenames. A local smoke test ranked
the passage naming Paris above an unrelated weather passage for a question
about the capital of France.

```yaml
retrieve:
  postprocessors:
    - name: cross_encoder
      model_hash: 5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a
      tokenizer_hash: d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66
```

## Retrieval recipes

In `configs/experiments/`, `advanced.yaml` rewrites the question and reranks
with the pinned cross encoder above. The original question goes to generation.

- `corrective.yaml` grades passages, drops irrelevant ones and retries locally
  with a new query. The last round only grades.
- `self_rag.yaml` imitates Self RAG with a draft and a prompted judge that
  requests missing evidence or returns DONE.
- `flare.yaml` uses the search request form. The writer stops at an uncertain
  fact with [SEARCH] and revises its draft after retrieval. A [live probe](findings.md#2026-12-31-utc--architecture-pilot) confirmed joint token
  probability and prefix completion support. This recipe still uses explicit requests.
- `adaptive.yaml` routes by intent to no search, one search (also the fallback)
  or the Self RAG loop.

`max_steps` bounds planning rounds after initial retrieval. Each round uses
one model call (two for Self RAG) before any schema retries or configured
query transforms. Repeated queries stop the loop. The configured generator
answers from the collected passages. Retrieval metrics describe the first
search, with zero hits for skipped searches.
