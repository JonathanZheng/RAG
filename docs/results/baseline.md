# Baseline comparison

One pass on the [small dev subsets](../datasets.md), 50 questions per dataset,
on 2026-12-30 UTC. Scored at `3404ecd` using the [four configs](../../configs)
and `--score`. Both generation and judging used DeepSeek Flash with thinking
off, temperature zero, a 256-token output limit and returned fingerprint
`73542ed2c8053d571c85d712aa4ac397`. The naive pipeline used the top five BGE
cosine hits from fixed 800-character windows with 120 characters of overlap.

| Mean | Docs naive | Docs without retrieval | HotpotQA naive | HotpotQA without retrieval |
| --- | ---: | ---: | ---: | ---: |
| Correctness | 0.9760 | 0.8600 | 0.3981 | 0.1925 |
| Exact match | 0.0800 | 0.0200 | 0.2400 | 0.0600 |
| Completeness | 0.9740 | 0.8560 | 0.8800 | 0.6840 |
| Groundedness | 0.9580 | n/a | 0.8680 | n/a |
| Utilisation | 0.9540 | n/a | 0.8560 | n/a |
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
| Input tokens | 124087 | 14595 | 67613 | 12610 |
| Cached tokens | 6144 | 1152 | 0 | 256 |
| Output tokens | 2709 | 3056 | 2172 | 1866 |
| Peak USD | 0.038671 | 0.007707 | 0.022890 | 0.005947 |
| Estimated billed USD | 0.019335 | 0.003854 | 0.011445 | 0.002973 |
| Step seconds | 43.98 | 47.19 | 42.22 | 43.69 |
| Initial indexing seconds | 24.97 | 0 | 166.33 | 0 |

Step totals include retrieval and the recorded answer and judge calls.
Scoring replayed stored replies and local embeddings. Initial indexing times
come from the original corpus builds. Pilot replies were included once.
