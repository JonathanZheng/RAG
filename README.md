<h1 align="center">RAG</h1>

<p align="center">A plug-and-play RAG playground for exploring the concepts in <a href="https://github.com/Danielskry/Awesome-RAG">Awesome-RAG</a>.</p>

<p align="center">
  <a href="docs/design.md"><img height="20" alt="Documentation" src="https://img.shields.io/badge/Documentation-2563eb?style=for-the-badge"></a>
  <a href="LICENSE"><img height="20" alt="MIT license" src="https://img.shields.io/github/license/JonathanZheng/RAG?style=for-the-badge"></a>
  <a href="https://github.com/JonathanZheng/RAG/commits/main/"><img height="20" alt="Last commit on main" src="https://img.shields.io/github/last-commit/JonathanZheng/RAG/main?style=for-the-badge"></a>
  <a href="https://github.com/JonathanZheng/RAG/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush"><img height="20" alt="CI status on main" src="https://img.shields.io/github/actions/workflow/status/JonathanZheng/RAG/ci.yml?branch=main&amp;event=push&amp;style=for-the-badge"></a>
</p>

Read the [design document](docs/design.md) and [experiment findings](docs/findings.md).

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
final answer. Totals sum step usage and exclude indexing. Add `--score` to evaluate answers and retrieval. Keep runs local because they include prompts and corpus text.

The CLI checks required headroom before loading the dataset. Each call
needs the full reservation available even for a short question. Allow
additional headroom for prior calls. The
[reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/encoding)
describes local prompt formatting. The hosted API does not guarantee a
smaller bound on framing, so the client keeps the full context reservation.
If a question fails, the run file records `complete: false` and keeps
the traces and totals of completed questions before propagating the error.
Successful runs record `complete: true`.

### Switch variants

Replace the YAML path in the baseline command. For example, use
`configs/experiments/keyword.yaml` for BM25 or
`configs/experiments/hybrid.yaml` for vector search plus BM25. Both
inherit the dataset and generator from `../base.yaml` via `extends`.
Hybrid needs the baseline BGE files. Keyword clears the embedder with
`null`. Both still use the hosted generator when you run the baseline command.

With dependencies installed, preview the switch from the repository root
without loading data or calling a model. Expect vector, keyword, then hybrid.

```sh
uv run --offline --locked python3 - <<'PY'
from pathlib import Path
from ragkit.cli import registry
from ragkit.core.config import load_config

for name in ("base", "experiments/keyword", "experiments/hybrid"):
    config = load_config(Path(f"configs/{name}.yaml"), registry())
    print(name, config["retrieve"]["retriever"]["name"])
PY
```

To try a different top k, create a sibling YAML file in
`configs/experiments/` with these contents and pass its path to the same
command in [Run the baselines](#run-the-baselines).

```yaml
extends: hybrid.yaml
retrieve:
  retriever: {name: hybrid, k: 10}
```

See [hardware and relative cost estimates](docs/variant-costs.md) for
proposed variants that do not yet have configs.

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

### Score and compare

Scoring makes one reference-only judge call per question in both pipelines.
When passages are available, a separate call grades groundedness and
utilisation without the reference. Both share the run limit and retry policy. Use the paths printed by the two commands
in the report command. For documentation, substitute `configs/docs.yaml`
and `configs/docs_no_retrieval.yaml`.

```sh
FIRST_RUN=$(uv run --locked ragkit configs/base.yaml --score --limit-usd "$LIMIT_USD")
SECOND_RUN=$(uv run --locked ragkit configs/no_retrieval.yaml --score --limit-usd "$LIMIT_USD")
uv run --locked python3 -m ragkit.eval.report "$FIRST_RUN" "$SECOND_RUN"
```

The offline report accepts one or more complete runs with matching questions,
dataset and model and judge settings. It averages available scores, shows
unavailable metrics as n/a, and sums tokens, peak and estimated billed USD
and step seconds (including judging). Indexing time is separate.
The report shows median and p95 pipeline times. Each later run is compared
with the first by question ID, using only scores present in both runs for
each metric. Mean differences include a 95% percentile interval from 2,000
seeded bootstrap samples of paired differences. Share the adjacent
`manifest.json` for run metadata without prompts, replies or traces.

The trace contract for [baseline scores](docs/results/baseline.md) is as follows.

* `retrieve.inputs.query` and `retrieve.inputs.k` describe the search.
  `retrieve.outputs.ranked` holds ordered Scored records after ranking and
  before compression. Recall counts unique surviving non-whitespace gold
  characters in original coordinates. A span is found at half coverage.
  MRR uses the first such rank, all_found requires every span, and nDCG
  discounts newly found spans against a greedy ordering of indexed chunks.
* `answer.inputs.query` and `answer.inputs.passages` record the question and
  actual evidence given to the generator. `answer.outputs.answer` holds the
  final Answer. Exact match and HotpotQA token F1 ignore case, ASCII
  punctuation, English articles and extra whitespace.
* `generate` and `judge` store `inputs.messages` and `outputs.reply`.
  The [judge](src/ragkit/judge/llm.py) grades documentation correctness and
  both datasets' completeness against the reference. With passages it also
  grades support for claims (groundedness) and use of relevant evidence
  (utilisation). Each score ranges from zero to one.

### Grounding and judge agreement

Use `configs/experiments/grounded.yaml` to require retrieved chunk IDs.
The generator abstains on missing or unknown citations or when the LLM
does not fully support the draft from the cited passages alone. Confidence
is the draft's grounding score (zero without valid citations), not a
calibrated probability. Compare against `configs/base.yaml` with `--score`
on both runs and check correctness alongside groundedness.

Each cited passage must also support a claim independently. Display only
the validated `cited_chunk_ids` as references. Common inline citation
markers cause abstention. Confidence can still be 1 on an abstention
when the pooled evidence supports the draft but a citation is irrelevant.

#### Local AnyJev setup

In a fresh Python 3.12 environment with vLLM support, use a new empty
model directory. This allowlist excludes repository code and pickle
weights. Leave remote code disabled (the default for both loaders).
Run the two servers in separate shells with the same working directory
and environment after downloading the pinned snapshot.

```sh
python3 -m pip install 'anyjev[client]==0.3.0' 'vllm==0.29.0'
hf download morriszjm/Tacit-1.7B --revision 1cb46fff0ffeefc4965455185074be5c62adccf7 \
  --local-dir ./tacit --include model.safetensors config.json generation_config.json \
  tokenizer.json tokenizer_config.json merges.txt vocab.json chat_template.jinja

HF_HUB_OFFLINE=1 vllm serve ./tacit --host 127.0.0.1 --port 8000 --load-format safetensors
HF_HUB_OFFLINE=1 python3 -m anyjev.serve --model ./tacit --host 127.0.0.1 --port 8100 \
  --upstream http://127.0.0.1:8000/v1
```

Append `--anyjev=Tacit-1.7B@1cb46fff0ffeefc4965455185074be5c62adccf7/anyjev-0.3.0/vllm-0.29.0/defaults/adaptive-off`
to both runs. Update the declaration for any setup changes. The gateway
does not attest to its setup. Bare `--anyjev` records unknown, so avoid
comparing such runs. The usual model still generates and grades answers,
including a separate relevance check when passages exist. Each question
records the local yes probability under `anyjev_*` and binary agreement
under `agreement_*` (LLM score 1 means yes). The report averages these
indicators. Agreement with hand ratings requires a separate measurement.

### Offline response evaluation

Use a complete scored run. The first command reports means over answers with
a completeness judgment, skipping blocked rows. No model or corpus download
is needed after installation.

```sh
uv run python3 -m ragkit.eval.responses runs/<id>/run.json
uv run python3 -m ragkit.eval.responses runs/<id>/run.json --export runs/ratings.csv
uv run python3 -m ragkit.eval.responses runs/<id>/run.json --ratings runs/ratings.csv
```

The report compares saved exact match and judge completeness with RapidFuzz
normalized Levenshtein similarity on raw strings (the edit distance baseline
used for a Ragas-style non-LLM comparison). This measures wording, not factual
accuracy. On lowercased whitespace tokens it also reports sentence BLEU
(up to four grams limited by answer length, NLTK smoothing method 1),
ROUGE-L F1 and NLTK METEOR with stemming and no WordNet synonyms.
Empty answers or references score zero on these three measures.

For a direct comparison with Ragas, install the optional package for this
command only. It scores raw strings with ExactMatch and NonLLMStringSimilarity
and prints one JSON report per input run in argument order. The first run
may download packages. Scoring uses no model or embedding service.

```sh
RAGAS_DO_NOT_TRACK=true uv run --with ragas==0.4.4 python3 -m ragkit.eval.compare_ragas runs/<id>/run.json
```

Export selects up to 25 answers with a fixed seed and hides judge scores.
Keep the CSV private. Treat all text as data and import columns as text.
Fill only `complete` with 1 if the answer covers all requested information
in the reference, allowing equivalent wording, or 0 otherwise. Leave unsure
rows blank. Import against the same run to see the rated count and fraction
agreeing with the judge (only a score of 1 counts as yes).

### Retrieval experiments

To switch variants, replace `configs/base.yaml` in the scored command above
with `configs/experiments/corrective.yaml` for corrective dense search or
`configs/experiments/corrective_hybrid.yaml` for corrective BM25 and vector
fusion. Both default to HotpotQA. To run either on Kubernetes, add
`dataset: {name: docs, split: dev, small: true}` to a copy alongside the
original and compare with `configs/docs.yaml`. See the [paired results](docs/findings.md).

- `graph.yaml` expands top hits by one hop through shared capitalized words, a heuristic for names.
- `tree.yaml` uses Kubernetes Markdown for a two-level PageIndex approximation. The model selects documents, then sibling sections by heading. A page without headings is a single leaf. If every selected page has one leaf, the document ranking is final.
- `a_rag.yaml` shows previews from keyword and semantic searches. Compression applies to previews. Only explicit chunk reads supply full passages to the answer.

### Run events and local stores

At save time, `events.jsonl` beside each run lists component usage in trace
order and completion status. Match a step by question ID and zero-based
position in `run.json` (null ID for indexing). The report above shows mean
pipeline wall time before judging and mean question usage including judging,
excluding indexing, for new runs. Pass one file for a summary or two for A/B.
Keep scoring enabled for both or neither.

See [local vector search](docs/results/stores.md) for Chroma setup, privacy
and synthetic latency and recall.
