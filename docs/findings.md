# Experiment findings

Add every later comparison here with its date, revision, configs, sample,
scores, usage, interpretation and limitations.

## 2026-12-30 UTC | Retrieval baseline

At `a644826`, DeepSeek Flash answered the same 50 dev questions per dataset
with and without retrieval. Config names below refer to YAML files in
[configs](../configs). Tokens and estimated billed USD include judging.

| Dataset | Config | Correctness | Exact match | Input / output tokens | USD |
| --- | --- | ---: | ---: | ---: | ---: |
| Kubernetes docs | docs | 0.9760 | 0.08 | 131135 / 2718 | 0.021226 |
| Kubernetes docs | docs_no_retrieval | 0.8600 | 0.02 | 14595 / 3056 | 0.003854 |
| HotpotQA | base | 0.3981 | 0.24 | 74805 / 2187 | 0.012533 |
| HotpotQA | no_retrieval | 0.1925 | 0.06 | 12610 / 1866 | 0.002973 |

Retrieval raised judged documentation correctness by 0.116 and HotpotQA
token F1 by 0.206, at higher input cost. Exact match missed 44 retrieved
documentation answers the judge rated fully correct. One answer without
retrieval hit the output limit. Excluding that pair leaves a 0.098 gap on
the other 49 documentation questions.

These [single runs](results/baseline.md) used the same model to answer and
judge. Before selecting variants, check agreement with human ratings, repeat
the runs and compare at a fixed context token count alongside fixed k.

## 2026-12-30 UTC | Cleaning, chunking, embeddings and search

At `b37a5a2`, the [naive recipe](results/baseline.md) reproduced all four
retrieval means on both small dev sets (50 Kubernetes docs questions and
50 HotpotQA questions). Each row changes one component from that recipe.
The baseline uses uncleaned text, fixed 800-character windows with 120
characters of overlap, BGE small English v1.5 and flat cosine search.

- Cleaners ran separately. Boilerplate removed lines matching `---`,
  `<!--more-->` or `content_type: concept`. Metadata added the tag `dev`
  and a source label naming the dataset. It left all top-five texts unchanged.
- Recursive kept the same window parameters and preferred natural boundaries.
  Headings used entire Markdown sections, including a separate preamble.
  A document without headings stays whole. Embeddings see only the first
  512 BGE tokens, even when retrieval returns a longer section.
- MiniLM L6 v2 used its own pooling, query format and 256-token limit.
  Dot product and Euclidean used the same raw BGE vectors as cosine.
  Jaccard compared word sets. BM25 used the keyword index.
- Hybrid fused BM25 and cosine. RAG Fusion fused the original cosine search
  with three DeepSeek Flash rewrites. Both used reciprocal rank fusion
  with constant 60 and five candidates per list.

Recall measures gold character coverage. All found requires at least half
of each gold span. Intervals are paired percentile bootstraps of the mean
difference from BGE cosine within each table and dataset (10,000 resamples
of 50 questions, NumPy seed 0). They describe question sampling only, with
no adjustment for testing many variants.

### First five hits

| Dataset | Variant | Recall | MRR | nDCG | All found | Recall change, 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Docs | BGE cosine | 0.8450 | 0.6700 | 0.7233 | 0.8800 | ref |
| Docs | Whitespace | 0.8668 | 0.7457 | 0.7741 | 0.8600 | [-0.077, +0.122] |
| Docs | Boilerplate | 0.8095 | 0.6750 | 0.7063 | 0.8000 | [-0.111, +0.037] |
| Docs | Metadata | 0.8450 | 0.6700 | 0.7233 | 0.8800 | [+0.000, +0.000] |
| Docs | Recursive | 0.8160 | 0.6207 | 0.6705 | 0.8200 | [-0.134, +0.077] |
| Docs | Headings | 0.9600 | 0.8217 | 0.8569 | 0.9600 | [+0.023, +0.216] |
| Docs | MiniLM | 0.7855 | 0.6457 | 0.6894 | 0.8200 | [-0.166, +0.046] |
| Docs | Dot product | 0.8401 | 0.6757 | 0.7271 | 0.8800 | [-0.015, +0.000] |
| Docs | Euclidean | 0.8450 | 0.6700 | 0.7233 | 0.8800 | [+0.000, +0.000] |
| Docs | Jaccard | 0.6071 | 0.4050 | 0.4576 | 0.6200 | [-0.376, -0.102] |
| Docs | BM25 | 0.7799 | 0.6890 | 0.7168 | 0.8000 | [-0.172, +0.037] |
| Docs | Hybrid | 0.8388 | 0.7540 | 0.7854 | 0.8800 | [-0.078, +0.067] |
| Docs | RAG Fusion | 0.8028 | 0.6450 | 0.6934 | 0.8400 | [-0.108, +0.016] |
| HotpotQA | BGE cosine | 0.8437 | 0.9517 | 0.8233 | 0.7400 | ref |
| HotpotQA | Whitespace | 0.8437 | 0.9517 | 0.8233 | 0.7400 | [+0.000, +0.000] |
| HotpotQA | Boilerplate | 0.8437 | 0.9517 | 0.8233 | 0.7400 | [+0.000, +0.000] |
| HotpotQA | Metadata | 0.8437 | 0.9517 | 0.8233 | 0.7400 | [+0.000, +0.000] |
| HotpotQA | Recursive | 0.8437 | 0.9517 | 0.8233 | 0.7400 | [+0.000, +0.000] |
| HotpotQA | Headings | 0.8265 | 0.9650 | 0.8183 | 0.7000 | [-0.061, +0.027] |
| HotpotQA | MiniLM | 0.7580 | 0.8807 | 0.7294 | 0.5400 | [-0.158, -0.010] |
| HotpotQA | Dot product | 0.8400 | 0.9517 | 0.8239 | 0.7400 | [-0.037, +0.026] |
| HotpotQA | Euclidean | 0.8328 | 0.9617 | 0.8242 | 0.7200 | [-0.033, +0.000] |
| HotpotQA | Jaccard | 0.4433 | 0.5007 | 0.3966 | 0.2000 | [-0.511, -0.292] |
| HotpotQA | BM25 | 0.6719 | 0.7997 | 0.6335 | 0.4400 | [-0.278, -0.069] |
| HotpotQA | Hybrid | 0.8538 | 0.9000 | 0.7913 | 0.7600 | [-0.046, +0.068] |
| HotpotQA | RAG Fusion | 0.8805 | 0.9567 | 0.8405 | 0.7800 | [-0.015, +0.097] |

### Chunking at 1,000 context tokens

Count each passage with the pinned BGE tokenizer, without special tokens,
padding or truncation. Take the longest ranked prefix that fits, continuing
past five if possible. Stop before the first overflow, even if that leaves
no hits. This measures passage text only and approximates generator tokens.

| Dataset | Variant | Recall | MRR | nDCG | All found | Recall change, 95% CI | Mean hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | BGE cosine | 0.8351 | 0.6700 | 0.7233 | 0.8800 | ref | 4.28 |
| Docs | Recursive | 0.8257 | 0.6190 | 0.6690 | 0.8200 | [-0.123, +0.104] | 5.44 |
| Docs | Headings | 0.8800 | 0.7933 | 0.8157 | 0.8800 | [-0.065, +0.156] | 3.04 |
| HotpotQA | BGE cosine | 0.9341 | 0.9517 | 0.8578 | 0.9000 | ref | 9.54 |
| HotpotQA | Recursive | 0.9341 | 0.9517 | 0.8575 | 0.9000 | [+0.000, +0.000] | 9.50 |
| HotpotQA | Headings | 0.8905 | 0.9650 | 0.8432 | 0.8200 | [-0.089, -0.009] | 8.70 |

Heading sections raised docs recall by 0.1150 at five hits. At equal token
limits the difference fell to 0.0449 and its interval included zero.
HotpotQA recall fell by 0.0436 under the same limit. Recursive splitting
fit more docs passages without a clear recall gain. The choice of cutoff
changes how much evidence the generator can see.

Jaccard lost recall on both sets. BM25 and MiniLM also lost recall on
HotpotQA. The three dense similarity measures stayed within 0.011 recall
of each other on both sets. Hybrid moved the first relevant docs hit up
on average, with little change in recall.

For the answer check, replay the stored baseline and independently repeat
generation and judging once with the original Flash settings. Mean docs
correctness stayed at 0.9760. HotpotQA token F1 moved from 0.3981 to 0.4099.
This small sample gives only a rough noise estimate. Screen variants by
whether the five-hit recall interval excludes zero, then score answers
at five hits on that dataset only. Reuse exact message matches outside
the repeat. The resulting scores share some replies with the baseline.

### Answer checks at five hits

| Dataset | Variant | Correctness | Change | 95% CI | Exact match | Completeness | Groundedness | Utilisation |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Docs | BGE cosine | 0.9760 | +0.0000 | ref | 0.0800 | 0.9640 | 0.9640 | 0.9520 |
| Docs | Headings | 1.0000 | +0.0240 | [+0.000, +0.062] | 0.0800 | 1.0000 | 1.0000 | 1.0000 |
| Docs | Jaccard | 0.9360 | -0.0400 | [-0.110, +0.010] | 0.0600 | 0.9300 | 0.8360 | 0.8020 |
| Docs | Repeat | 0.9760 | +0.0000 | [+0.000, +0.000] | 0.0400 | 0.9640 | 0.9660 | 0.9600 |
| HotpotQA | BGE cosine | 0.3981 | +0.0000 | ref | 0.2400 | 0.9040 | 0.8640 | 0.8500 |
| HotpotQA | MiniLM | 0.3193 | -0.0788 | [-0.146, -0.022] | 0.1600 | 0.8080 | 0.8500 | 0.8100 |
| HotpotQA | Jaccard | 0.3355 | -0.0626 | [-0.165, +0.037] | 0.2000 | 0.7760 | 0.6760 | 0.5440 |
| HotpotQA | BM25 | 0.3603 | -0.0378 | [-0.115, +0.036] | 0.2200 | 0.8700 | 0.7640 | 0.7180 |
| HotpotQA | Repeat | 0.4099 | +0.0118 | [-0.019, +0.058] | 0.2600 | 0.8740 | 0.8700 | 0.8580 |

MiniLM lowered HotpotQA F1 by 0.0788. The other answer intervals include
zero, even the perfect docs score for headings. All new calls returned
the baseline fingerprint and stopped normally.

### New model usage

| Dataset | Variant | Calls | Input | Output | Cached | Peak USD | Estimated billed USD | Call seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | Repeat | 150 | 131317 | 2805 | 512 | 0.042611 | 0.021305 | 62.84 |
| HotpotQA | Repeat | 150 | 74809 | 2180 | 0 | 0.025059 | 0.012529 | 59.67 |
| Docs | RAG Fusion | 50 | 6090 | 2098 | 0 | 0.004345 | 0.002172 | 27.12 |
| HotpotQA | RAG Fusion | 50 | 6686 | 2182 | 0 | 0.004624 | 0.002312 | 27.02 |
| HotpotQA | MiniLM | 130 | 70394 | 2221 | 3200 | 0.022843 | 0.011421 | 55.45 |
| HotpotQA | BM25 | 130 | 72748 | 2174 | 3840 | 0.023304 | 0.011652 | 56.66 |
| HotpotQA | Jaccard | 131 | 49918 | 1995 | 1664 | 0.01688 | 0.00844 | 56.54 |
| Docs | Jaccard | 142 | 124591 | 2759 | 512 | 0.040538 | 0.020269 | 58.93 |
| Docs | Headings | 134 | 183793 | 2652 | 768 | 0.058095 | 0.029047 | 56.6 |

Usage sums new calls only, including judges. RAG Fusion rows cover query
generation. Cached tokens are provider hits within input. Call seconds
sum request durations and exclude indexing and local search. Stored replies
add no new calls, so these totals cannot estimate full cold runs.

These are exploratory comparisons. The same model generated and judged
answers, with no human calibration. The repeat covers the retrieved baseline
only. Variant answers and query rewrites have one pass each. Before choosing
a configuration, check judge agreement against human ratings and repeat
the full comparison, including the no-retrieval control.
