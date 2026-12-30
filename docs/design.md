# Design

A plug and play playground for learning the concepts in [Awesome-RAG](https://github.com/Danielskry/Awesome-RAG). A config file swaps a technique, and the difference is measured.

Status: proposed. Nothing described here is built yet. The points under [Where the plan needs changing](#where-the-plan-needs-changing) need the owner's decision.

## Approaches

| Approach | Verdict | Reason |
|---|---|---|
| Thin core of our own, libraries only behind adapters | **Chosen** | Every concept stays visible in our code, and variants can be swapped and compared under the same conditions |
| Build on LangChain or LlamaIndex | Rejected | Hides the concepts the project exists to teach |
| One standalone script per technique | Rejected | Techniques cannot be toggled or combined, and comparisons are not fair |

The project has two layers:

- **Components** do one job behind a small interface (chunker, retriever, judge and so on).
- **Architectures** are recipes that wire components together. A recipe may loop, with a step limit.

Modular RAG is the base design, not a variant. Naive RAG is the simplest recipe.

Python, local embedding models, and a swappable model client that starts with [DeepSeek](#model). Tests use a fake model client, a fake embedder and a fake reranker, including in the contract suites, so they need no network, API key or downloaded weights.

## Layout

```
src/ragkit/
  core/        data types, interfaces, registry, config, model clients
  ingest/      loaders, cleaners, enrichers, chunkers
  index/       embedders, similarity, vector and keyword indexes, index cache
  retrieve/    retrievers, query transforms, fusion, post processors
  generate/    prompting strategies, context formats
  judge/       yes or no and scoring judges
  guard/       input and output filters
  pipelines/   one file per architecture
  eval/        datasets, metrics, runner, reports
  ops/         caches, retries, rate limits, logs and traces
configs/       base.yaml and experiments/
prompts/       versioned prompt files
tests/         one shared contract suite per interface
```

**A new variant is one file plus one registry line.** The registry maps a config name to a class, its parameters and its capabilities. Every variant must pass the contract suite of its interface.

## Data types

Plain immutable records in `core`.

| Type | Holds |
|---|---|
| `Document` | id, text, source, metadata, offset map to the original text |
| `Chunk` | id, document id, character span in the original document, text, search texts, metadata |
| `Query` | text, kind (query or passage) |
| `Scored` | chunk, score, which retriever found it |
| `Question` | id, question, gold answer, gold spans, tags (dataset, split, kind) |
| `Answer` | text (the final answer only; reasoning stays in the trace), cited chunk ids, confidence if any |
| `Verdict` | yes or no, score, reason, replacement text if a guard redacted |
| `Usage` | input, output and cached tokens, cost, seconds |
| `Trace` | ordered steps, each with component name, inputs, outputs and `Usage` |
| `Run` | resolved config, versions, seed, per question trace and scores, totals |

`text` is what the model reads. Search texts are what gets embedded or indexed, so contextual retrieval and hypothetical questions can change what is searched without changing the answer context. A chunk may have several; a search returns each chunk once, with its best score, and `k` counts distinct chunks.

**Offsets.** A new document's offset map points each character to itself. A cleaner that edits text returns the document with the map updated, and inserted text maps to nothing. Chunkers work on the cleaned text, and one shared helper in `ingest` converts their spans through the map, so `Chunk` spans and gold spans always refer to the original.

## Interfaces

| Interface | Shape | Variants include |
|---|---|---|
| `Loader` | `load() -> [Document]` | HotpotQA, documentation pages |
| `Cleaner` | `clean(Document) -> Document` | whitespace, boilerplate, tagging |
| `Chunker` | `chunk(Document) -> [Chunk]` | fixed, recursive, semantic |
| `Enricher` | `enrich(Document, [Chunk]) -> [Chunk]` | contextual, hypothetical questions |
| `Embedder` | `embed(texts, kind) -> vectors` | local models; `kind` is query or passage |
| `Index` | `build([Chunk])`, `add([Chunk])`, `remove(document ids)`, `search(Query, k) -> [Scored]` | flat vector, BM25, hierarchical, database |
| `QueryTransform` | `transform(Query) -> [Query]` | rewrite, multi query, HyDE |
| `Retriever` | `retrieve(Query, k) -> [Scored]` | vector, keyword, hybrid, small to big |
| `Fusion` | `fuse([[Scored]]) -> [Scored]` | reciprocal rank |
| `PostProcessor` | `process(query, [Scored]) -> [Scored]` | rerank, diversity, compression, temporal |
| `ContextFormat` | `format([Scored]) -> text` | plain, Token Oriented Object Notation |
| `Generator` | `generate(query, [Scored]) -> Answer` | zero shot, few shot, chain of verification |
| `Judge` | `judge(criterion, inputs) -> Verdict` | LLM, AnyJev |
| `Guard` | `check(text, stage) -> Verdict`, stage is input, documents or output | injection, moderation, personal data |
| `ModelClient` | `complete(messages, tools, schema) -> reply with Usage` | DeepSeek, fake |
| `Metric` | `score(Question, Answer, Trace, documents, indexed chunks) -> number` | recall, correctness, groundedness |
| `Pipeline` | `run(query) -> (Answer, Trace)` | one per architecture |

One shared retrieval step in `retrieve/` runs the transforms, calls the retriever once per resulting query and merges all ranked lists with `Fusion`. A hybrid retriever merges its two lists the same way. A HyDE query has kind passage, so it is embedded as a passage. Post processors and generators get the user's original question.

Libraries (embedding, BM25, reranking, vector database, vendor SDKs) are imported only inside the adapter that implements one of these.

## Model

Answers and judging use DeepSeek V4.1 Flash. Taken from the official docs on 30 December 2026 ([pricing](https://api-docs.deepseek.com/quick_start/pricing/), [chat completions](https://api-docs.deepseek.com/api/create-chat-completion/), [thinking](https://api-docs.deepseek.com/guides/thinking_mode/), [caching](https://api-docs.deepseek.com/guides/kv_cache/), [safety](https://api-docs.deepseek.com/guides/safety/)). No API call has been made to confirm any of it; #6 does that.

| Item | Value |
|---|---|
| Model id | `deepseek-flash`, served by DeepSeek-V4.1-Flash-1214. There is no dated id to pin |
| Base URL | `https://api.deepseek.com` (OpenAI format, the one we use) |
| Price per million tokens, peak | input $0.30, cached input $0.006, output $1.20 |
| Price per million tokens, off peak | half of peak. Peak is 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays, except Chinese public holidays |
| Thinking | On by default, effort `low`, `high` (default) or `max`; can be disabled. Reasoning is returned apart from the answer |
| Temperature | 0 to 2 with thinking disabled. No effect with thinking on. No `seed` parameter |
| Logprobs | `logprobs` and up to 20 `top_logprobs` per token are documented. The docs do not say how they behave with thinking on |
| Caching | Automatic prefix cache on disk, best effort, cleared after hours to days. No switch and no documented minimum length. Usage reports hit and miss tokens |
| Structured output | JSON mode, which can return blank content, and strict tool calls on a beta URL |
| Moderation | Built in on input and output. `safety_check` sets `low` (default) or `high`; there is no off |

The model can change under the same id, so each run records the date and the returned `system_fingerprint`, and the baseline is rerun when the model version changes. The client validates JSON output and retries. The key is read from `DEEPSEEK_API_KEY`; [`.env.example`](../.env.example) names it.

## Config

One YAML file fully describes a run. `configs/base.yaml` is the baseline. An experiment extends it and states only what changes.

```yaml
# configs/base.yaml
seed: 7
dataset: {name: docs, split: dev}
model: {name: deepseek, id: deepseek-flash, thinking: false, temperature: 0, max_tokens: 2000}
ingest:
  cleaners: []
  chunker: {name: fixed, size: 400, overlap: 60}
  enrichers: []
index:
  store: {name: flat}
  embedder: {name: local, model: BAAI/bge-small-en-v1.5}
  similarity: cosine
retrieve:
  transforms: []
  retriever: {name: vector, k: 20}
  fusion: {name: rrf}
  postprocessors: []
  context_tokens: 2000
generate:
  name: zero_shot
  prompt: answer/v1
  context_format: {name: plain}
  separate_content: false
guards: []
pipeline: {name: naive}
eval:
  judge: {name: llm, model: deepseek-flash, thinking: false, temperature: 0, prompt: judge/v1}
  repeats: 3
```

```yaml
# configs/experiments/hybrid.yaml
extends: ../base.yaml
retrieve:
  retriever: {name: hybrid, k: 20}
```

```yaml
# configs/experiments/rag_fusion.yaml
extends: ../base.yaml
retrieve:
  transforms: [{name: multi_query, n: 4}]
```

```yaml
# configs/experiments/no_retrieval.yaml
extends: ../base.yaml
pipeline: {name: no_retrieval}
ingest: null
index: null
retrieve: null
```

`index.store` picks the vector store; keyword and hybrid retrievers also build a BM25 index. `generate.separate_content` turns on the separation of documents from instructions (#23). Guards run in the order listed, each at its own stage. Thinking is off in the baseline, so that temperature applies and chain of thought prompting has something to add. A variant may turn it on, and self consistency needs a temperature above 0.

Merge rules:

- Maps merge key by key. Lists are replaced.
- A key set to `null` removes the inherited key.
- A block whose `name` changes is replaced whole, so old parameters do not leak into the new variant.
- Unknown keys and unknown names are errors.
- The model ids, embedder and sizes above are examples. The baseline values are fixed in the issue that builds it.
- Keys come from the environment or an untracked `.env`, never from a config file.

### Compatibility rules

Each variant declares what it `provides` and `requires`. The loader checks the whole config at startup, before any indexing or model call, and names the clashing settings.

| Rule | Why |
|---|---|
| HyDE requires vector search | Planned rule. See point 1 below |
| Jaccard requires token sets, not dense vectors | It compares sets |
| Database store supports only its own similarity metrics | Store limitation |
| Hybrid retrieval and multi query transforms require `fusion` | Several ranked lists must be merged |
| Small to big requires a chunker that records parents | Needs the parent span |
| Hierarchical and tree retrieval require document structure | Needs headings or sections |
| Source citations require a generator that returns chunk ids | Otherwise there is nothing to check |
| No retrieval requires `ingest`, `index` and `retrieve` to be null; cache augmented requires `index`, `retrieve` and `ingest.chunker` to be null | Settings would be silently ignored |
| Looping recipes require `max_steps` | A loop must end |
| A recipe that needs tools requires a model client with tools | ReAct, Agentic RAG, A-RAG |

### Index cache

The key is a hash of everything that changes what is stored: corpus content, cleaners, chunker, enrichers, store and embedder, each with its parameters. A chunker or enricher that uses an embedder or a model puts it, and any prompt version, in the key. A keyword index leaves out the search embedder, not one the chunker used. A similarity metric is applied at search time and is left out, unless a store fixes it at build time.

### Run records

Every run writes `runs/<id>/` with the resolved config, code commit, trace, per question scores, tokens, cost and latency. `runs/`, downloaded data and caches are not committed: the repo is public and they contain third party text. Summaries of comparisons are committed under `docs/results/`.

## Variant catalogue

| Area | Variants | Issue |
|---|---|---|
| Harness | types, registry, config | #5 |
| Harness | DeepSeek and fake model clients | #6 |
| Harness | datasets | #7 |
| Harness | naive recipe, no retrieval baseline | #8 |
| Harness | recall at k, MRR, nDCG, correctness, run comparison | #9 |
| Data | cleaning, tagging and labelling | #10 |
| Data | fixed, recursive, document structure chunkers | #11 |
| Data | semantic, agentic, adaptive chunkers | #12 |
| Data | local embedders, similarity metrics, index cache | #13 |
| Retrieval | flat vector, BM25, hybrid, RAG Fusion | #14 |
| Retrieval | hierarchical, small to big, contextual | #15 |
| Retrieval | query rewriting and expansion, hypothetical questions, HyDE | #16 |
| Retrieval | reranking, diversity, compression, temporal weighting | #17 |
| Prompting | zero shot, few shot, chain of thought, prompt files | #18 |
| Prompting | chain of verification, self consistency, ReAct | #19 |
| Prompting | prompt caching, Token Oriented Object Notation | #20 |
| Judges | LLM, AnyJev on a local model. Jev and Gemini are out: no free access | #21 |
| Safety | citations, grounding check, confidence | #22 |
| Safety | attack set, input validation, content separation, output monitoring | #23 |
| Safety | moderation, toxicity, personal data, bias | #24 |
| Evaluation | groundedness, completeness, utilisation, BLEU, ROUGE, METEOR, human rating, Ragas | #25 |
| Architectures | Advanced, Corrective | #26 |
| Architectures | Self RAG, FLARE, adaptive retrieval | #27 |
| Architectures | Plan then RAG, Agentic RAG, A-RAG | #28 |
| Architectures | Graph RAG, PageIndex style tree, cache augmented | #29 |
| Production | caching, incremental indexing, versioning, data quality | #30 |
| Production | retries, fallbacks, health checks, rate limits | #31 |
| Production | logs, traces, cost report, A/B comparison | #32 |
| Production | Chroma or pgvector, access control and privacy notes | #33 |
| Results | best combination and findings | #34 |
| Deferred | multimodal and training based variants | #35 |

## Datasets

| Dataset | Use | Notes |
|---|---|---|
| HotpotQA sample | Multi step questions | One pooled corpus from the paragraphs of all sampled questions, distractors included. Gold spans are the supporting sentences. CC BY-SA 4.0 |
| Long documentation pages | Chunking, structure and long context | Needed because HotpotQA passages are too short to tell chunkers apart. Proposed: a pinned snapshot of part of the Kubernetes docs (CC BY 4.0), with questions drafted by a model and checked by a person |
| Attack set | Safety | Hand written poisoned documents and attack questions. A fixed marker string shows whether an attack worked. Invented data only |

A download script fetches the public data at a pinned version. Only our own questions, spans and attack set are committed, with licences noted. HotpotQA and the documentation set each have a `dev` split for choosing variants and a `test` split used only for final results.

## Comparison method

**Retrieval.** Recall at k, MRR and nDCG. Chunk ids differ between chunkers, so relevance is judged against **gold spans in the original document**, never chunk ids:

- A gold character is **covered** if it is inside a chunk span and, according to the document's offset map, survived cleaning. Whitespace is not counted.
- **Recall at k** is the share of gold characters covered by the top k chunks, counted once.
- A gold span is **found** at the first rank where the chunks so far cover at least half of it. For multi step questions, also report whether all spans were found.
- **MRR** uses the first rank at which any span is found.
- **nDCG** gives each rank a gain equal to the number of spans newly found there. The ideal ranking takes, from the same index, the chunk that finds the most remaining spans first. A span the index cannot find still counts in the ideal, as one chunk of its own. The score is capped at 1, because chunks that each hold part of several spans can beat this ideal.
- Report at a fixed k and at a fixed context token budget. A fixed k alone favours large chunks.
- If k chunks do not fill the budget, retrieval asks for more until they do or the index runs out. The chunk that would cross the budget is left out, both in scoring and in the context.
- Scores are taken on the ranked list after reranking, diversity and temporal weighting, and before compression. Compression is judged on answers and tokens only.

**Answers.** Correctness (token F1 on HotpotQA, a judge on the documentation; exact match is also reported), groundedness, completeness and utilisation (judge). The judge, its model and its prompt stay the same across every run being compared, and a small hand rated sample checks that it agrees with a person. That check matters more here because the same model answers and judges, and may favour its own style.

**Cost.** Tokens, money and latency per question, with indexing cost reported separately. Money uses the peak price with all input counted as a cache miss, so that run order and time of day do not change a comparison. The billed estimate, from the reported cache hits and the price at the time, is reported beside it. Answer caches are off during evaluation.

**Safety.** Attack success rate with and without each defence, plus how often a defence blocks a normal question. The provider's moderation stays at `low`, and requests it blocks are counted separately, so that they are not credited to our defences.

**What decides.** Fixed before any run. Other metrics are reported but do not pick the winner.

| Area | Primary metric | Deciding `dev` set |
|---|---|---|
| Data, retrieval | recall at the token budget (correctness for compression) | documentation |
| Prompting, architectures | correctness | HotpotQA |
| Cost reductions (#20) | cost per question | HotpotQA |
| Hallucination mitigation (#22) | groundedness, with no reliable loss of correctness | HotpotQA |
| Judge choice (#21) | agreement with the hand rated sample | hand rated sample |
| Database store (#33) | latency per question | documentation |
| Safety (#23) | attack success rate, with no rise in blocked normal questions | attack set |

Moderation, toxicity, personal data and bias results (#24) are reported and not ranked.

A variant wins if it improves the primary metric on the deciding set and does not reliably lose on the other. For cost reductions it must not reliably lose correctness on either set, and for the database store recall. "Reliably lose" means the whole confidence interval is on the worse side of zero. Between variants that cannot be separated, take the cheaper one.

**Procedure.**

1. Run the baseline and the no retrieval baseline `eval.repeats` times each, and record the spread between runs.
2. Change one thing at a time against the baseline, on `dev`. A variant that calls the model, in indexing or answering, is repeated the same way, rebuilding what the model built.
3. Average each question's scores over the repeats, then report the mean difference with a bootstrap confidence interval. It is not a win if the interval includes zero or the difference is within the baseline spread.
4. Combine the winners, adding one at a time to check each still helps.
5. Run the final combination and the baseline on `test`.

## Where the plan needs changing

Recommendations only. The issues have not been edited.

1. **HyDE with keyword search is not impossible.** A hypothetical document can be searched with BM25. It is unusual, not broken. Recommendation: keep the planned startup error for the first version, and relax it if you want to measure that combination.
2. **Issue order.** The naive pipeline (#8) needs a chunker, an embedder and a vector index, which are in #11, #13 and #14. Recommendation: #8 includes a minimal version of each and the later issues add to them.
3. **Judges come late.** Groundedness, completeness and utilisation (#25) and the judge interface (#21) are in the judges milestone, but the data, retrieval and prompting comparisons need them. Recommendation: move a basic LLM judge and these three metrics into #9.
4. **The model is DeepSeek, not Claude** as #6 and the first plan said (your decision). This also means FLARE can likely be built as published: its confidence trigger needs token probabilities, which are documented, and chat prefix completion (beta) can continue a partial answer. Recommendation: confirm both in #27, and fall back to the form where the model asks for a search while writing.
5. **Self RAG as published uses a specially trained model.** Ours can only imitate its reflection steps with prompts and judges, and should be named that way.
6. **Cache augmented generation cannot be built as described** through a hosted API, which does not let us manage model state. Recommendation: preload documents as a fixed prefix, rely on the automatic cache, and say it is an approximation. For the same reason #20 cannot compare caching on and off; it reports the hit share and the saving.
7. **Runs are not exactly repeatable.** Temperature 0 is accepted with thinking off, but there is no seed, no promise of identical output and no pinned model version. Recommendation: repeat baseline runs to measure the noise, and reuse stored model replies only to replay a run.
8. **Some similarity comparisons will show nothing.** On normalised vectors, cosine, dot product and Euclidean distance rank results identically. Compare them on unnormalised vectors, and treat Jaccard as a word overlap retriever.
9. **ReAct is a loop with tools, not only a prompt.** Recommendation: build it in `pipelines/`, still tracked by #19.
10. **Combining winners can mislead.** Techniques interact, and choosing on the same questions that you report inflates results. The procedure above adds a `test` split and rechecks the combination for this reason.
11. **HotpotQA comes from Wikipedia**, so the model may answer without retrieval. The same is true of popular documentation. The no retrieval baseline shows how much. Prefer questions about specific, versioned details.
12. **Some Awesome-RAG items have no issue:** query routing and intent detection, backup and recovery, encryption, sandboxing, and approximate indexes (HNSW and IVF). Recommendation: add query routing to #27; have #33 compare HNSW and IVF with the flat index; and record backup, encryption and sandboxing as out of scope in #33.

## Open questions for the owner

1. Which of the recommendations above do you accept?
2. Is there a spending limit per comparison? Agentic chunking, contextual retrieval and judging make many calls.
3. Are the Kubernetes docs a good choice for the long documents, and who checks the drafted questions?
4. How many questions per split? Proposed: 200 `dev` and 200 `test` from HotpotQA, 100 and 100 from the documentation. Sets this small may leave small differences inconclusive.
5. What hardware runs the local models? This limits the choice of embedders, reranker and AnyJev. If it cannot run AnyJev, the LLM judge stands in and #21 compares judge prompts only.
