# RAG

A plug and play RAG playground for learning the concepts in [Awesome-RAG](https://github.com/Danielskry/Awesome-RAG).

Read the [design document](docs/design.md).

### Model clients

Use `register_models(registry)` from `ragkit.core.models` to register both
clients. For offline work, pass scripted replies to `FakeClient([reply])`.
For live work set `DEEPSEEK_API_KEY` in the environment. Create one
`SpendingLimit(usd="0.50")` per run and pass it as `limit=` to every
`DeepSeekClient` in that run, including judges. The limit is required even when
constructing clients through the registry. Recreating a limit resets it. Limits are in
memory and do not span processes.

Each call must fit at the full Flash context size, uncached, plus the
configured maximum output at peak prices. This requires about $0.32 of
headroom with the default output length, even for a short prompt. Parallel calls need
a larger limit to cover all in-flight reservations. Only function tools
are supported. Failed requests with uncertain charges keep their reservation. Successful calls release the
excess over peak cost using actual cache hits. This keeps the guard
conservative across rate changes during a request.

`Usage.cost` is comparable peak USD. `Usage.billed_cost` estimates USD at
the response creation timestamp using the [DeepSeek schedule](https://api-docs.deepseek.com/quick_start/pricing/)
and the Chinese public holiday calendar. JSON mode includes the requested
schema in the prompt. The client validates against JSON Schema draft 2020-12
and retries invalid output once. Each attempt needs its own reservation.
A successful retry reports usage for both attempts.

See [evaluation data](docs/datasets.md) for downloads, splits and question review.

### Run the baselines

Prepare the [evaluation data](docs/datasets.md) and set `DEEPSEEK_API_KEY`
and `LIMIT_USD` in your environment. Each command starts a separate spending
limit as described above. Only the retrieval run needs the following files.
The adapter checks both SHA-256 digests before loading them as data.

```sh
mkdir -p downloads
base=https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
curl -fL "$base/tokenizer.json" -o downloads/tokenizer.json
curl -fL "$base/onnx/model.onnx" -o downloads/model.onnx
uv run --locked ragkit configs/base.yaml --limit-usd "$LIMIT_USD"
uv run --locked ragkit configs/no_retrieval.yaml --limit-usd "$LIMIT_USD"
```

Both configs select the same small HotpotQA dev split. The naive pipeline
uses 800-character windows with 120 characters of overlap and supplies the
five highest cosine matches to the generator. BGE truncates at 512 tokens.
Each command prints the path to a private `runs/<id>/run.json`. It contains the
resolved config, revision, UTC date, indexing time and per-question steps.
Read `retrieve.outputs.ranked` before any compression, `generate.outputs.reply`
for reasoning and model fingerprint, and `answer.outputs.answer` for the
final answer. Totals sum step usage and exclude indexing. Scores are reserved
for evaluation. Keep runs local because they include prompts and corpus text.

The CLI checks required headroom before loading the dataset. Each call
needs the full reservation available even for a short question. Allow
additional headroom for prior calls. The
[reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/encoding)
describes local prompt formatting. The hosted API does not guarantee a
smaller bound on framing, so the client keeps the full context reservation.
If a question fails, the run file records `complete: false` and keeps
the traces and totals of completed questions before propagating the error.
Successful runs record `complete: true`.

### Search experiments

Start from `configs/base.yaml`. Vector search uses raw BGE embeddings with
`index.similarity` set to `cosine`, `dot` or `euclidean` (negative distance).
For masked mean pooling with all-MiniLM-L6-v2, set `index.embedder` to
`{name: minilm_l6_v2}`. The adapter checks both files against pinned SHA-256
digests before loading and truncates at 256 tokens.

```sh
mkdir -p downloads/minilm
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$base/tokenizer.json" -o downloads/minilm/tokenizer.json
curl -fL "$base/onnx/model.onnx" -o downloads/minilm/model.onnx
```

Under `configs/experiments/`:

- `keyword.yaml` runs BM25 without embeddings. Set the similarity to `jaccard` for word set overlap.
- `hybrid.yaml` combines vector and BM25 rankings using reciprocal rank fusion.
- `rag_fusion.yaml` makes an additional model call to generate alternative queries. It fuses their rankings with the original query using the sum of 1 / (60 + rank) per chunk. The generator receives the original question.

Indexes in `.cache/index/` contain corpus text. Keep them private and remove
the directory to force rebuilding. Search metrics share the same stored
features. Changes to the corpus, ingest settings, chunks or store invalidate
both indexes. Changing the embedding model invalidates only the vector index.
