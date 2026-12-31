# Local service controls

The CLI rejects blank document IDs, duplicate IDs and blank source text before
chunking. A document version hashes the complete source record. Exact index
snapshots live in `.cache/index`. A hard link in `.cache/latest` tracks the
last snapshot per indexing configuration, including the passage model revision
and enrichment prompt versions. On a corpus change, the index reuses vectors
or keyword counts by exact search text, then writes rows in current chunk order.
Cleaning, chunking and enrichment still run. Clear both directories to start fresh.

For interactive use, pass the full prompt including retrieved evidence to
`AnswerCache` from `ragkit.ops.service`:

```python
answers = AnswerCache(client, model_version="flash-v1", prompt_version=1)
reply = answers.answer(messages)
```

Use one instance per user and model configuration. Recreate it when the model
or prompt changes. It keeps up to 128 successful plain answers in memory.
Hits report zero new usage. Transient outages return an uncached abstention
with finish reason `unavailable`. Evaluation never uses this wrapper.

Clients sharing a SpendingLimit serialize up to 32 outstanding attempts in
arrival order, spacing starts by at least 0.1 seconds. Transport failures and
HTTP 408, 429, 500, 502, 503 and 504 allow one retry per schema attempt.
Each attempt needs a fresh reservation. Unknown charges remain reserved.
Three consecutive transient failures pause calls for 30 seconds. The next
queued call tests recovery. `client.healthy()` checks local key presence,
spending headroom and circuit state without contacting the provider.
