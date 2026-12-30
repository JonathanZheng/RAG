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
