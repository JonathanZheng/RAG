# Local vector search

Set `index.store` to `{name: chroma}` with cosine similarity. Hierarchical retrieval requires
the memory store for both heading and section searches. Add
`--with chromadb==1.5.9` to the usual `uv run` command. The adapter rebuilds
an ephemeral HNSW collection from the cached rows on load or after edits.
Only row numbers and embeddings enter Chroma. Telemetry is disabled.
Normal generation can still send retrieved text to the provider.

Use a private working directory with owner-only permissions. This single-user
experiment has no per-document authorization. Keep separate users and
restricted corpora in separate accounts and filter access before ingestion.
Treat embeddings, IDs, cached text and run traces as sensitive. Keep them
local and delete them when finished. Backup, encryption and sandboxing are
out of scope.

## Synthetic search

```sh
uv run --locked --with chromadb==1.5.9 --with faiss-cpu==1.16.1 python3 scripts/store_benchmark.py
```

One local pass used 4,000 unit vectors and 200 independent queries in 64
dimensions (seed 32). After one warmup per store, timing covers search
and ID collection, excluding build and training. Recall is the mean fraction
of the exact top five recovered.

| Search | Mean ms/query | Recall@5 |
|---|---:|---:|
| Memory flat cosine | 6.303 | 1.000 |
| Chroma HNSW defaults | 0.764 | 0.978 |
| FAISS IVF Flat, 8 of 64 lists | 0.014 | 0.465 |

HNSW followed graph neighbors and missed few hits. IVF searched only
selected clusters and missed over half. These timings include implementation
overhead. Memory stacks rows and sorts all hits each time, Chroma goes through
its client and IVF uses a direct single-threaded library call. This measures
the local implementations on random vectors. Documentation question latency
and evidence recall remain unmeasured.
