# Baseline comparison

One pass on the [small dev subsets](../datasets.md), 50 questions per dataset,
on 2026-12-30 UTC. Scored at `a644826` using the [four configs](../../configs)
and `--score`. Both generation and judging used DeepSeek Flash with thinking
off, temperature zero, a 256-token output limit and returned fingerprint
`73542ed2c8053d571c85d712aa4ac397`. The naive pipeline used the top five BGE
cosine hits from fixed 800-character windows with 120 characters of overlap.

| Mean | Docs naive | Docs without retrieval | HotpotQA naive | HotpotQA without retrieval |
| --- | ---: | ---: | ---: | ---: |
| Correctness | 0.9760 | 0.8600 | 0.3981 | 0.1925 |
| Exact match | 0.0800 | 0.0200 | 0.2400 | 0.0600 |
| Completeness | 0.9640 | 0.8560 | 0.9040 | 0.6840 |
| Groundedness | 0.9640 | n/a | 0.8640 | n/a |
| Utilisation | 0.9520 | n/a | 0.8500 | n/a |
| Recall at 5 | 0.8450 | n/a | 0.8437 | n/a |
| MRR at 5 | 0.6700 | n/a | 0.9517 | n/a |
| nDCG at 5 | 0.7233 | n/a | 0.8233 | n/a |
| All spans found | 0.8800 | n/a | 0.7400 | n/a |

Retrieval improved mean documentation correctness by 0.116 and HotpotQA
token F1 by 0.206. The judge scored documentation correctness, so compare
within each dataset. The same model generated and judged answers, without
human calibration. One documentation answer without retrieval reached the
output limit and was scored as returned. These are descriptive results at a
fixed k, with no repeats or significance tests.

| Run total | Docs naive | Docs without retrieval | HotpotQA naive | HotpotQA without retrieval |
| --- | ---: | ---: | ---: | ---: |
| Input tokens | 131135 | 14595 | 74805 | 12610 |
| Cached tokens | 512 | 1152 | 0 | 256 |
| Output tokens | 2718 | 3056 | 2187 | 1866 |
| Peak USD | 0.042452 | 0.007707 | 0.025066 | 0.005947 |
| Estimated billed USD | 0.021226 | 0.003854 | 0.012533 | 0.002973 |
| Step seconds | 58.69 | 47.19 | 59.06 | 43.69 |

Step totals include retrieval and recorded generation and judge calls.
Replay used stored replies and local embeddings, so indexing is excluded.
Four identical reference judgments were reused across pipelines and count
once in each run's standalone cost. The earlier combined rubric confounded
the comparison. These results use `llm/v2`, with identical reference-only
grading conditions verified for all 100 pairs and separate passage grading.
