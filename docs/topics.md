# Topic boundaries and answer context

Example override in `configs/experiments/`:

```yaml
extends: ../base.yaml
ingest:
  chunker: {name: semantic, size: 800}
generate:
  context_format: {name: toon}
```

The three chunkers cap chunks at `size` characters (default 800), without
overlap. They split long units as needed and preserve the original spans.

- `semantic` splits when adjacent sentence or line embeddings have cosine
  similarity below 0.5. It uses the search encoder or local BGE for keyword search.
- `agentic` asks the run model for topic starts in each document with multiple
  units. Calls count toward indexing usage and happen before index cache lookup.
- `adaptive` uses fixed chunking for documents that fit and agentic otherwise.

The default `plain` keeps JSON. `toon` uses Token Oriented Object Notation
for answer prompts, with minimally quoted strings, counted passage arrays and a table
of source IDs and text for grounded answers.

The run's `cache` object and comparison report show cached input tokens divided
by total input tokens (zero for no input), and estimated USD saved against
all misses at peak prices. Both include indexing and judging. Automatic prefix
hits come from provider usage, independently of the local index cache.
