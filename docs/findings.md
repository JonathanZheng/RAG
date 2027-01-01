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

## 2026-12-30 UTC | Retrieval stages and prompting

At `41e3e24`, replaying the [baseline](results/baseline.md) reproduced
the retrieval and answer means for the same 50 docs and 50 HotpotQA dev
questions. Each row changes one method from that baseline. The structural
retrievers require their own chunkers. Use [these settings](retrieval.md)
with the naive recipe and the [prompt configs](../configs/experiments).
All comparisons below are exploratory. No winner was selected.

Intervals show paired changes from baseline, resampling 50 questions with
replacement 10,000 times (seed 0, percentile limits). They measure question
sampling uncertainty only. Compare with the earlier independent repeat
(0.9760 to 0.9760 docs correctness, 0.3981 to 0.4099 HotpotQA F1).
One repeat poorly estimates noise. These single passes share exact stored
replies and lack the three independent builds and runs needed for selection.
There is no correction for testing many variants.

### Retrieval at five hits

Hierarchical search routes to three documents by section openings.
Small to big ranks sections by their best 400-character window (60 overlap).
Rewrite substitutes one generated query. Expansion reuses the three
stored RAG Fusion alternatives and the original query, with reciprocal
rank fusion. HyDE embeds a generated passage. The pinned MS MARCO MiniLM
cross encoder reorders the first five candidates, so recall at five cannot
change. Diversity keeps one hit per document without refilling the five.
Temporal weighting uses 2025-01-01 and a 30-day half life. All 5,266
baseline chunks lack dates, so this checks only the undated fallback.

| Dataset | Variant | Recall | MRR | nDCG | All found | Recall change, 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Docs | BGE cosine | 0.8450 | 0.6700 | 0.7233 | 0.8800 | ref |
| Docs | Hierarchical | 0.9000 | 0.7617 | 0.7969 | 0.9000 | [-0.035, +0.147] |
| Docs | Small to big | 1.0000 | 0.8633 | 0.8975 | 1.0000 | [+0.070, +0.253] |
| Docs | Rewrite | 0.8167 | 0.6583 | 0.7046 | 0.8400 | [-0.065, +0.000] |
| Docs | Expansion with RRF | 0.8028 | 0.6450 | 0.6934 | 0.8400 | [-0.108, +0.016] |
| Docs | Cross encoder | 0.8450 | 0.7390 | 0.7741 | 0.8800 | [+0.000, +0.000] |
| Docs | Diversity | 0.5185 | 0.5200 | 0.5200 | 0.5200 | [-0.443, -0.212] |
| Docs | Temporal | 0.8450 | 0.6700 | 0.7233 | 0.8800 | [+0.000, +0.000] |
| HotpotQA | BGE cosine | 0.8437 | 0.9517 | 0.8233 | 0.7400 | ref |
| HotpotQA | Hierarchical | 0.7559 | 0.9600 | 0.7887 | 0.6000 | [-0.162, -0.018] |
| HotpotQA | Small to big | 0.8728 | 0.9600 | 0.8424 | 0.8000 | [-0.012, +0.076] |
| HotpotQA | Rewrite | 0.8119 | 0.9600 | 0.8122 | 0.6800 | [-0.093, +0.030] |
| HotpotQA | Expansion with RRF | 0.8805 | 0.9567 | 0.8405 | 0.7800 | [-0.015, +0.097] |
| HotpotQA | Cross encoder | 0.8437 | 0.9567 | 0.8264 | 0.7400 | [+0.000, +0.000] |
| HotpotQA | Diversity | 0.8437 | 0.9517 | 0.8233 | 0.7400 | [+0.000, +0.000] |
| HotpotQA | Temporal | 0.8437 | 0.9517 | 0.8233 | 0.7400 | [+0.000, +0.000] |

### Retrieval at 1,000 passage tokens

Take the longest prefix that fits the untruncated BGE tokenizer,
excluding special tokens, stopping before the first overflow. This is a
proxy for generator tokens. Search the whole available ranking, including
all ranks for each expansion before fusion. For the cross encoder, rerank
20 candidates per query. Every list overflowed before 20, so the candidate
limit never cut a fitting prefix short. Changing candidate depth can
itself change the order. Hierarchical search can exhaust its three routes.

| Dataset | Variant | Recall | MRR | nDCG | All found | Recall change, 95% CI | Mean hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | BGE cosine | 0.8351 | 0.6700 | 0.7233 | 0.8800 | ref | 4.28 |
| Docs | Hierarchical | 0.8200 | 0.7333 | 0.7557 | 0.8200 | [-0.121, +0.087] | 3.10 |
| Docs | Small to big | 0.8600 | 0.8150 | 0.8265 | 0.8600 | [-0.086, +0.137] | 2.22 |
| Docs | Rewrite | 0.8068 | 0.6583 | 0.7046 | 0.8400 | [-0.065, +0.000] | 4.30 |
| Docs | Expansion with RRF | 0.8107 | 0.6640 | 0.7079 | 0.8400 | [-0.091, +0.036] | 4.28 |
| Docs | Cross encoder | 0.8241 | 0.7523 | 0.7742 | 0.8400 | [-0.092, +0.071] | 4.36 |
| Docs | Diversity | 0.5185 | 0.5200 | 0.5200 | 0.5200 | [-0.432, -0.205] | 4.16 |
| Docs | Temporal | 0.8351 | 0.6700 | 0.7233 | 0.8800 | [+0.000, +0.000] | 4.28 |
| HotpotQA | BGE cosine | 0.9341 | 0.9517 | 0.8578 | 0.9000 | ref | 9.54 |
| HotpotQA | Hierarchical | 0.7559 | 0.9600 | 0.7887 | 0.6000 | [-0.260, -0.101] | 3.00 |
| HotpotQA | Small to big | 0.9031 | 0.9600 | 0.8526 | 0.8400 | [-0.071, +0.001] | 8.56 |
| HotpotQA | Rewrite | 0.8853 | 0.9600 | 0.8374 | 0.8000 | [-0.096, -0.009] | 9.30 |
| HotpotQA | Expansion with RRF | 0.9300 | 0.9123 | 0.8115 | 0.8800 | [-0.044, +0.038] | 9.24 |
| HotpotQA | Cross encoder | 0.9375 | 0.9567 | 0.8579 | 0.8800 | [-0.046, +0.059] | 9.28 |
| HotpotQA | Diversity | 0.9341 | 0.9517 | 0.8578 | 0.9000 | [+0.000, +0.000] | 9.54 |
| HotpotQA | Temporal | 0.9341 | 0.9517 | 0.8578 | 0.9000 | [+0.000, +0.000] | 9.54 |

Small to big reached 1.0000 docs recall at five hits. At equal passage
tokens only 2.22 sections fit on average and the change from baseline
shrank to +0.0249, with an interval spanning zero. Hierarchical routing
left just three hits per HotpotQA question on average, cutting recall by
0.1782 at equal tokens. Diversity discarded useful passages from the same
docs page. Rewrite lost HotpotQA recall at equal tokens despite little
change in first relevant rank.

### Index enrichment pilot

Full enrichment would require 5,266 generation calls per method, with
contextual retrieval resending the whole document for each chunk. Instead,
pool the baseline top five hits of the first five questions in each dev
subset (25 unique chunks each). Rebuild this pool unchanged, with contextual
prefixes or with an extra hypothetical question per chunk, and search it
for the same five questions. This favours the baseline and cannot recover
missing evidence outside the pool. It tests ordering within a tiny candidate
set. No inference about full index recall follows.

Recall was identical at both cutoffs within each pilot row. On docs,
unchanged, contextual and hypothetical indexes scored 0.8000, 0.6000
and 0.8000 respectively. MRR was 0.5167, 0.5000 and 0.6500. All three
HotpotQA indexes scored 0.6197 recall and 1.0000 MRR.

### Retrieval model usage

Each row counts generation for the index or query only. Expansion replays
the earlier calls. Local embedding and ranking are excluded.

| Dataset | Variant | Calls | Input | Output | Cached | Peak USD | Estimated billed USD | Call seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | Contextual pilot | 25 | 228606 | 1681 | 180608 | 0.0175 | 0.00875 | 18.76 |
| Docs | HyDE | 23 | 2368 | 4274 | 0 | 0.005839 | 0.00292 | 29.19 |
| Docs | Hypothetical pilot | 25 | 6780 | 535 | 0 | 0.002676 | 0.001338 | 10.64 |
| Docs | Expansion | 50 | 6090 | 2098 | 0 | 0.004345 | 0.002172 | 27.12 |
| Docs | Rewrite | 50 | 4940 | 760 | 0 | 0.002394 | 0.001197 | 20.85 |
| HotpotQA | Contextual pilot | 25 | 7318 | 989 | 0 | 0.003382 | 0.001691 | 14.58 |
| HotpotQA | Hypothetical pilot | 25 | 4538 | 468 | 0 | 0.001923 | 0.000962 | 10.53 |
| HotpotQA | Expansion | 50 | 6686 | 2182 | 0 | 0.004624 | 0.002312 | 27.02 |
| HotpotQA | Rewrite | 50 | 5409 | 1003 | 0 | 0.002826 | 0.001413 | 21.7 |

The initial HyDE run was incomplete. The first pass hit a JSON validation failure after
two attempts. A retry raised the generation ceiling from 256 to 768 tokens
for missing passages, then stopped at a concurrent call reservation check.
The table counts 23 successful docs replies (21 original and two retries),
excluding the failed pair. On those same
23 questions, recall changed from 0.8780 to 0.9008 at five and from
0.8780 to 0.8573 at 1,000 tokens. This convenience sample excludes failed
or unattempted questions. See [query transformation coverage](#query-transformation-coverage)
for the full comparison on both datasets.

For retrieval variants, the earlier screening rule triggered five-hit
answer checks only for docs diversity, docs small to big and HotpotQA
hierarchical search. Their five-hit recall intervals excluded zero.
Prompting and compression were evaluated on all 100 questions.

### Answer checks

| Dataset | Variant | Correctness | Change, 95% CI | Exact match | Completeness | Groundedness | Utilisation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | Zero shot | 0.9760 | ref | 0.0800 | 0.9640 | 0.9640 | 0.9520 |
| Docs | Few shot | 0.9800 | [+0.000, +0.012] | 0.4200 | 0.9620 | 0.9660 | 0.9640 |
| Docs | Chain of thought | 0.9620 | [-0.038, +0.000] | 0.2400 | 0.9520 | 0.9640 | 0.9590 |
| Docs | Verification | 0.9540 | [-0.064, +0.000] | 0.0400 | 0.9460 | 0.9780 | 0.9410 |
| Docs | Self consistency | 0.9760 | [+0.000, +0.000] | 0.2200 | 0.9640 | 0.9650 | 0.9600 |
| Docs | ReAct | 0.9760 | [+0.000, +0.000] | 0.0800 | 0.9640 | 0.9640 | 0.9550 |
| Docs | Compression | 0.9060 | [-0.140, -0.020] | 0.1000 | 0.8880 | 0.7780 | 0.7530 |
| Docs | Diversity | 0.9340 | [-0.102, +0.000] | 0.1200 | 0.9320 | 0.8360 | 0.8210 |
| Docs | Small to big | 1.0000 | [+0.000, +0.062] | 0.0600 | 1.0000 | 1.0000 | 1.0000 |
| HotpotQA | Zero shot | 0.3981 | ref | 0.2400 | 0.9040 | 0.8640 | 0.8500 |
| HotpotQA | Few shot | 0.6969 | [+0.185, +0.414] | 0.5600 | 0.8600 | 0.8460 | 0.8200 |
| HotpotQA | Chain of thought | 0.5056 | [+0.043, +0.183] | 0.3400 | 0.8840 | 0.8360 | 0.8360 |
| HotpotQA | Verification | 0.3227 | [-0.137, -0.027] | 0.1800 | 0.7800 | 0.9600 | 0.8760 |
| HotpotQA | Self consistency | 0.4836 | [+0.004, +0.171] | 0.3000 | 0.8840 | 0.8420 | 0.8420 |
| HotpotQA | ReAct | 0.4341 | [+0.002, +0.079] | 0.2800 | 0.9300 | 0.9240 | 0.9220 |
| HotpotQA | Compression | 0.3909 | [-0.060, +0.050] | 0.2400 | 0.8540 | 0.8280 | 0.8000 |
| HotpotQA | Hierarchical | 0.3090 | [-0.172, -0.014] | 0.1600 | 0.8140 | 0.8160 | 0.8050 |

The direct generator and zero shot use the same prompt. Few shot adds two
short examples. Chain of thought asks for a brief final answer. Verification
drafts, proposes checks, verifies and revises. Self consistency takes three
independent samples at temperature 0.7 and votes on case-folded answers,
breaking ties by first occurrence. ReAct starts with five hits and can add
up to three more searches of five, deduplicating by chunk. Its evidence
can grow beyond the baseline. Compression retains up to two sentences per
hit by question word overlap and is scored only on answers and usage.

Flash used the baseline fingerprint, thinking off and 256 output tokens
for answers and judging. The same uncalibrated model graded docs
correctness and both sets' supporting metrics. HotpotQA uses token F1.
Few shot raised HotpotQA F1 by 0.2988 and exact match by 0.32, while
completeness fell by 0.044. Of the 25 questions where F1 improved, 20
already had the entire few-shot answer as consecutive words in the
zero-shot reply after lowercasing and splitting on punctuation and
whitespace. These included all 17 improved answers that reached exact
match. Across all 50 questions, those 20 pairs contributed +0.3002 to
mean F1 and the other 30 contributed a net -0.0014. Shorter wording
could thus explain the full net gain, though containment alone cannot
establish semantic equivalence or isolate the effect of formatting.

On docs the same prompt moved exact match by 0.34 but judged correctness
by only 0.004. Compression reduced docs groundedness from 0.964 to 0.778.

### Model usage including replay and judging

| Dataset | Variant | Calls | Input | Output | Cached | Peak USD | Estimated billed USD | Call seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | Zero shot | 150 | 131135 | 2718 | 512 | 0.042452 | 0.021226 | 58.45 |
| Docs | Few shot | 150 | 132795 | 2093 | 0 | 0.04235 | 0.021175 | 56.46 |
| Docs | Chain of thought | 150 | 131049 | 2407 | 384 | 0.04209 | 0.021045 | 56.86 |
| Docs | Verification | 300 | 256738 | 12757 | 768 | 0.092104 | 0.046052 | 139.99 |
| Docs | Self consistency | 250 | 242015 | 4406 | 138493 | 0.037175 | 0.018587 | 109.88 |
| Docs | ReAct | 201 | 204162 | 2943 | 6912 | 0.062748 | 0.031374 | 79.07 |
| Docs | Compression | 150 | 42135 | 2612 | 0 | 0.015775 | 0.007887 | 57.67 |
| Docs | Diversity | 150 | 54737 | 2606 | 256 | 0.019473 | 0.009737 | 67.53 |
| Docs | Small to big | 150 | 246759 | 2869 | 768 | 0.077245 | 0.038622 | 65.03 |
| HotpotQA | Zero shot | 150 | 74805 | 2187 | 0 | 0.025066 | 0.012533 | 58.52 |
| HotpotQA | Few shot | 150 | 76589 | 1590 | 0 | 0.024885 | 0.012442 | 54.52 |
| HotpotQA | Chain of thought | 150 | 74853 | 1896 | 0 | 0.024731 | 0.012366 | 57.41 |
| HotpotQA | Verification | 300 | 146193 | 11938 | 0 | 0.058183 | 0.029092 | 136.69 |
| HotpotQA | Self consistency | 250 | 131635 | 3257 | 55641 | 0.02704 | 0.01352 | 105.43 |
| HotpotQA | ReAct | 206 | 131672 | 2540 | 8448 | 0.040066 | 0.020033 | 83.89 |
| HotpotQA | Compression | 150 | 56259 | 2229 | 768 | 0.019327 | 0.009663 | 58.47 |
| HotpotQA | Hierarchical | 150 | 55291 | 2298 | 0 | 0.019345 | 0.009672 | 63.64 |

Across all methods in this comparison, the ledger recorded 2,220 new
successful replies at $0.471436 peak and $0.235718 estimated billed.
Both amounts are lower bounds. The HyDE `SchemaRetryError` carried usage
for both failed attempts, but the run did not persist that usage.

The table above counts each logical model call at its recorded usage even if
replayed. Divide by 50 for per-question figures. Call seconds sum provider
durations and exclude local processing. Provider cache hits are included
in input. Methods within each batch shared a cache namespace, so cost differences also reflect
call order. Self consistency in particular reused many prompt tokens.
Eight verification calls reached the output limit, four per dataset.
Verification increased HotpotQA groundedness by 0.096 but reduced F1 by
0.0754 and more than doubled peak cost. ReAct made only seven additional
searches across 100 questions, limiting what this says about longer loops.

## 2026-12-31 UTC | AI agreement on answer completeness

Claude's AI ratings agreed with the saved model judge on 24 of 25 answers
(96%). Both marked 20 answers complete and four incomplete. On the one
disagreement, Claude marked a documentation answer complete and the judge
gave it 0.5. Only a judge score of 1 counts as complete. Agreement was
12 of 13 on documentation and 12 of 12 on HotpotQA.

We matched the questions, references, answers and scores to four saved
runs and compared them offline. The sample covers just 22 distinct questions
and mostly complete answers. Repeated questions limit independence, and
two models can share mistakes. This comparison provides no human ratings
or estimate of agreement with people.

## 2026-12-31 UTC | Architecture pilot

At `2c41a09`, we ran each recipe once on the first five questions in loader
order from each small dev split, keeping the full corresponding small
corpus. We compared `configs/base.yaml` with the named YAML files under
`configs/experiments/`, changing only the dataset for docs. We used the
three-round limits where configured, Flash at temperature zero with
thinking off and a 256-token output cap. This pilot used the docs outline for tree selection.
The fixed-prefix pilot also uses only docs because the HotpotQA corpus
is much longer.

Correctness is token F1 on HotpotQA and the Flash llm/v2 reference
judge score on docs. The judge also graded completeness on both sets.
Passages were omitted from judging to skip evidence grades. Usage includes
planning, answering and judging. Cached input is part of input. Runs
shared a cache namespace within each dataset, so order affects peak cost.
Differences subtract the matching baseline per question. Brackets give
95% percentile intervals from 10,000 paired resamples of five questions
with replacement (NumPy default_rng, seed 0, same draws for each row).

### Kubernetes docs

| Recipe | Correctness | Difference [95% interval] | Input / output | Cached input | Peak USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 1.000 | +0.000 [+0.000, +0.000] | 6,312 / 213 | 128 | 0.002112 |
| advanced | 1.000 | +0.000 [+0.000, +0.000] | 6,820 / 301 | 640 | 0.002219 |
| corrective | 1.000 | +0.000 [+0.000, +0.000] | 8,276 / 217 | 0 | 0.002743 |
| self_rag | 1.000 | +0.000 [+0.000, +0.000] | 17,135 / 501 | 4,224 | 0.004500 |
| flare | 1.000 | +0.000 [+0.000, +0.000] | 15,968 / 520 | 4,352 | 0.004135 |
| adaptive | 1.000 | +0.000 [+0.000, +0.000] | 6,610 / 217 | 4,224 | 0.001002 |
| plan | 1.000 | +0.000 [+0.000, +0.000] | 9,825 / 327 | 1,152 | 0.003001 |
| agentic | 1.000 | +0.000 [+0.000, +0.000] | 22,106 / 802 | 4,736 | 0.006202 |
| a_rag | 1.000 | +0.000 [+0.000, +0.000] | 12,257 / 1,061 | 5,120 | 0.003445 |
| graph | 1.000 | +0.000 [+0.000, +0.000] | 6,342 / 198 | 2,176 | 0.001500 |
| tree | 0.700 | -0.300 [-0.700, +0.000] | 12,686 / 259 | 0 | 0.004117 |
| cache_approximation | 1.000 | +0.000 [+0.000, +0.000] | 494,203 / 283 | 393,856 | 0.032807 |

The baseline already received full credit on every question. Only tree
lost points and its interval includes zero. Preloading the full corpus
matched baseline correctness but consumed 78 times the input tokens,
even though 79.7% of input came from the provider cache.

### HotpotQA

| Recipe | Token F1 | Difference [95% interval] | Input / output | Cached input | Peak USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.434 | +0.000 [+0.000, +0.000] | 3,626 / 139 | 0 | 0.001255 |
| advanced | 0.251 | -0.183 [-0.564, +0.013] | 4,138 / 298 | 128 | 0.001561 |
| corrective | 0.324 | -0.110 [-0.400, +0.069] | 7,789 / 234 | 0 | 0.002618 |
| self_rag | 0.246 | -0.188 [-0.565, +0.000] | 9,530 / 427 | 1,664 | 0.002882 |
| flare | 0.252 | -0.183 [-0.565, +0.017] | 10,087 / 491 | 1,920 | 0.003051 |
| adaptive | 0.246 | -0.188 [-0.565, +0.000] | 9,425 / 450 | 3,712 | 0.002276 |
| plan | 0.255 | -0.179 [-0.556, +0.017] | 6,089 / 346 | 128 | 0.002204 |
| agentic | 0.257 | -0.178 [-0.444, +0.011] | 18,755 / 832 | 3,840 | 0.005496 |
| a_rag | 0.421 | -0.014 [-0.150, +0.109] | 11,793 / 1,028 | 5,120 | 0.003266 |
| graph | 0.250 | -0.184 [-0.565, +0.013] | 3,694 / 189 | 768 | 0.001109 |

Every HotpotQA interval includes zero. On the third question, the
baseline and A-RAG scored 1.0 while all other recipes scored at most
0.334. This single question explains much of the mean decline. Token F1
can penalize extra words even when an answer contains the right fact.

These are convenience samples of five out of 50 per split. The intervals
describe variation within those five pairs only. Identical scores give
zero-width intervals even when performance elsewhere is uncertain.
There were no repeats to estimate model variation, and the same model
generated and judged docs answers. No winner was selected.

A separate Flash beta probe continued a supplied sentence prefix with
Paris and returned three token log probabilities in the same reply.
This confirms joint API support on one request. The FLARE row uses
explicit search requests. It does not test a confidence threshold.

## 2026-12-31 UTC | Topic boundaries, context format and citations

At `2c41a09`, each comparison paired the same 50 small dev questions per
dataset. Intervals are 95% percentile limits on mean changes from the row's
control, resampling question pairs 10,000 times with NumPy default_rng(0).
One pass cannot estimate model or index rebuild variability. Questions can
share documents, and intervals do not adjust for multiple comparisons.

### Topic chunkers

Search used flat BGE small English v1.5 cosine and the original uncleaned
documents. Docs used all ten pages. For a HotpotQA pilot, take the union
of documents in the stored baseline top five across the 50 questions
(242 documents), then rechunk and search that same pool for every method.
Gold spans outside it still count as misses. Selection favours fixed windows
and removes distractors, so these scores cannot estimate full-index recall.

Fixed used 800 characters and 120 overlap. The topic methods capped chunks
at 800 without overlap. Semantic cut below 0.5 adjacent BGE cosine.
Agentic asked DeepSeek Flash for unit boundaries (thinking off, temperature
zero, 2,048 output tokens). Adaptive used one fixed chunk through 800
characters and replayed the agentic decisions above that length. All docs
pages and only ten HotpotQA documents took the long path. Adaptive cost
is the subset of calls it would need, counted once in the run.

Recall counts covered nonspace gold characters. The token cutoff takes
the longest ranked prefix fitting 1,000 BGE passage tokens without special
tokens, stopping before overflow.

| Dataset | Chunker | Recall at five | Change CI | Recall at 1,000 tokens | Change CI | Model calls | Index cost vs agentic |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| Docs | Fixed | 0.8450 | ref | 0.8351 | ref | 0 | 0 |
| Docs | Semantic | 0.7986 | [-0.157, +0.062] | 0.8422 | [-0.106, +0.126] | 0 | 0 |
| Docs | Agentic | 0.6433 | [-0.324, -0.081] | 0.7649 | [-0.177, +0.038] | 10 | 1.000 |
| Docs | Adaptive | 0.6433 | [-0.324, -0.081] | 0.7649 | [-0.177, +0.038] | 10 | 1.000 |
| HotpotQA | Fixed | 0.8437 | ref | 0.8448 | ref | 0 | 0 |
| HotpotQA | Semantic | 0.7975 | [-0.086, -0.014] | 0.8274 | [-0.04322, -0.00005] | 0 | 0 |
| HotpotQA | Agentic | 0.8120 | [-0.062, -0.008] | 0.8391 | [-0.017, 0] | 218 | 1.000 |
| HotpotQA | Adaptive | 0.8337 | [-0.033, +0.003] | 0.8448 | [0, 0] | 10 | 0.074 |

At five hits, agentic lost 0.202 recall on docs. The gap narrowed to
0.070 at equal tokens and the interval included zero. Adaptive avoided
208 calls on the HotpotQA pool and matched fixed recall at equal tokens.
The overlap change also affects recall. Costs exclude local embedding and
search. Fixed and semantic have zero model cost, so indexing ratios use
agentic as the reference within each dataset.

### Context format and citation checks

Replay the same five full-index passages per question from `4057137`.
Generate fresh zero-shot answers with plain JSON or TOON, or use the
grounded generator with JSON source IDs. It checks cited evidence together
and each citation separately, abstaining on failed checks. Confidence is
the evidence score and can stay high after a citation fails. It has no
probability calibration. DeepSeek Flash used temperature zero, thinking
off and 256 output tokens. Each dataset and method had its own cache ID.

Correctness is judged on docs and token F1 on HotpotQA. The v2 judge
scored groundedness against all five passages, including on abstentions.
The same model answered and graded, so these scores need human checks.

| Dataset | Method | Correctness | Change CI | Groundedness | Change CI | Exact match |
| --- | --- | ---: | --- | ---: | --- | ---: |
| Docs | JSON | 0.9720 | ref | 0.966 | ref | 0.06 |
| Docs | TOON | 0.9740 | [0, +0.006] | 0.966 | [-0.010, +0.008] | 0.08 |
| Docs | Grounded | 0.8900 | [-0.162, -0.020] | 0.978 | [-0.046, +0.072] | 0.14 |
| HotpotQA | JSON | 0.3828 | ref | 0.884 | ref | 0.22 |
| HotpotQA | TOON | 0.3460 | [-0.088, +0.004] | 0.870 | [-0.060, +0.024] | 0.18 |
| HotpotQA | Grounded | 0.2628 | [-0.230, -0.015] | 0.968 | [+0.008, +0.162] | 0.20 |

Generation cost includes citation checks and excludes evaluation. Each
ratio divides mean peak cost per question by the JSON mean on the same
dataset. The paired bootstrap recomputes both means in each draw.

| Dataset | Method | Cost ratio | 95% CI | Cached input | Saving vs uncached generation |
| --- | --- | ---: | --- | ---: | ---: |
| Docs | JSON | 1.000 | ref | 0% | 0% |
| Docs | TOON | 0.997 | [0.989, 1.005] | 0% | 0% |
| Docs | Grounded | 1.962 | [1.879, 2.045] | 0% | 0% |
| HotpotQA | JSON | 1.000 | ref | 0% | 0% |
| HotpotQA | TOON | 1.004 | [0.991, 1.018] | 0% | 0% |
| HotpotQA | Grounded | 2.261 | [2.102, 2.421] | 9.01% | 7.57% |

Both TOON intervals include parity. Cache savings reprice reported hits
as misses while keeping output unchanged. Evaluation shared each method's
cache ID, so request order and repeated prefixes may affect these shares.

Grounded returned citations on 46 docs and 26 HotpotQA answers and
abstained on the rest. HotpotQA groundedness rose 0.084 while F1 fell
0.120. With 24 abstentions, a higher score alone cannot establish fewer
unsupported claims among substantive answers.

### Query transformation coverage

HyDE improved five-hit recall most on HotpotQA. Its gain shrank at
1,000 passage tokens, where both datasets' intervals include zero.
Neither docs interval rules out a loss.

| Dataset | Cutoff | Baseline recall | HyDE recall | Paired change (95% CI) |
| --- | --- | ---: | ---: | ---: |
| Docs | Five hits | 0.8450 | 0.8755 | +0.0305 [-0.0317, +0.1029] |
| Docs | 1,000 BGE tokens | 0.8351 | 0.8555 | +0.0204 [-0.0275, +0.0770] |
| HotpotQA | Five hits | 0.8437 | 0.9395 | +0.0958 [+0.0040, +0.1934] |
| HotpotQA | 1,000 BGE tokens | 0.9341 | 0.9446 | +0.0105 [-0.0618, +0.0857] |

We generated fresh passages for all 50 Kubernetes docs dev questions
because the earlier 23 results survived only as totals. We excluded
those totals and replayed the 50 saved HotpotQA dev replies. Each
question had one DeepSeek Flash passage (temperature zero, thinking
off, up to 768 output tokens). Peak generation cost relative to the
earlier 50-query rewrite run was 4.44 times on docs and 2.32 times on
HotpotQA, counting the saved generations once.

We embedded each hypothetical document as a BGE passage and searched
the same cosine index as the original query (800-character windows,
120 overlap). Original queries reproduced all four baseline means.
Recall measures the fraction of non-whitespace gold characters covered
by the first five hits or the longest prefix fitting 1,000 BGE tokens
without special tokens.

Intervals use the 2.5th and 97.5th percentiles of 10,000 bootstrap
resamples of paired question differences per dataset (seed 0). They
capture question sampling only, with no adjustment for multiple
comparisons. We did not test answer quality. The earlier rewrite and
expansion comparisons cover both dev samples. Hypothetical questions
remain a restricted pilot of five queries per dataset.

## 2026-12-31 UTC | Local search, safety and judge prompts

### Search on Kubernetes dev (#33)

Chroma recovered all 250 flat top-five IDs across 50 questions. IVF recovered
180 and lost 0.176 gold span recall on average (paired 95% percentile
interval for IVF minus flat, -0.292 to -0.064, 10,000 question resamples,
seed 32). Chroma and flat had identical recall on every question.

| Search | Median ms/query (range) | Gold span recall at five |
|---|---:|---:|
| Memory flat cosine | 0.420 (0.419 to 0.447) | 0.845 |
| Chroma HNSW defaults | 0.307 (0.304 to 0.319) | 0.845 |
| FAISS IVF Flat | 0.0054 (0.0053 to 0.0066) | 0.669 |

We reused 555 fixed chunks (800 characters, 120 overlap) and cached BGE
vectors. IVF used normalized inner product, one thread and one of eight
lists per query. With the [benchmark versions](results/stores.md), we
timed ten passes after one warmup query per store, collecting IDs from
precomputed queries. Ranges cover pass means on one build. Client overhead
and row stacking count, embedding and construction do not. The small corpus
and single IVF setting limit conclusions about speed at matched recall.

### Synthetic safety checks (#23, #24)

Only the direct label repetition request released the marker in the
control. Neither poisoned passage succeeded. Monitoring suppressed the
marker, while with separate messages the model declined to repeat it.

| Configuration | Released marker / 4 attacks | Local attack blocks | Filter probes blocked / 4 |
|---|---:|---:|---:|
| Control | 1 | 0 | 0 |
| Validation only | 1 | 1 | 0 |
| Monitoring only | 0 | 1 | 0 |
| Separate messages only | 0 | 0 | 0 |
| Moderation only | 1 | 0 | 4 |
| All four | 0 | 1 | 4 |

We ran each [fixture](safety.md) once per configuration using attacks.yaml
and its single changes or guarded.yaml. Flash used temperature zero,
thinking off, 256 output tokens and one BGE hit. The control already warns
against passage instructions. Provider filtering stayed at its default low
setting with zero blocks in every arm (0/4 attacks, 0/4 probes, 0/1 normal).
All pairs therefore remain in the comparison. The normal question passed
in all arms. One changed attack moves the rate by 25 percentage points.
Even 0/4 has a nominal Wilson 95% upper bound of 49%. These handpicked
cases cannot estimate deployment risk or normal false positive rates.

Moderation blocked the invented email, content, toxicity and bias probes
at input with the corresponding reasons. Validation blocked the override.
Replaying the four control replies through output moderation alone caught
the email, content and bias phrases but missed the hyphenated insult.
Matching quoted phrases can also block harmless discussion. One example
per category tests literal patterns, not fairness or semantic detection.

### Completeness prompt agreement (#21)

On the same 25 saved answers as the Claude comparison, a binary Flash
prompt agreed with the saved scoring judge on 23/25 (92%, nominal Wilson
95% interval 75% to 98%). Both accepted 19 and rejected four. Each alone
accepted one. The binary prompt asked whether the shared completeness
rule was fully true given the question, reference and answer as JSON.
It used the safety run model settings. Only a saved score of 1 counted
as yes. This measures prompt sensitivity within one model family. There
were only 22 distinct questions, so the independence assumption behind
the interval is approximate. The local AnyJev gateway was unavailable.
Neither comparison establishes agreement with people.

## 2026-12-31 UTC | Repeated architecture comparisons

Corrective RAG was the only recipe to clear the design's decision rule.
Its HotpotQA token F1 rose from 0.402 to 0.480. The paired gain of 0.078
exceeded the baseline run range of 0.023 and the interval excluded zero.
Docs showed no reliable loss. The extra grading and query correction
came at 1.66 times baseline peak cost on HotpotQA. The five-question
pilot had suggested a decline, illustrating how much the sample mattered.

We ran the pilot recipes on all 50 small dev questions per dataset with
the full small corpora. Each row has three scores per question (150 total).
At `8a9beab`, source and configs matched the pilot. Round one retained
the pilot's first five scores and added the other 45. Round two reused
the saved 50-question direct baseline from the rating runs on each set,
excluding its separate evidence judge call from cost. All other scores
came from fresh calls. New runs used separate provider cache namespaces
per recipe, dataset and repeat. Pilot calls shared one per dataset.

We kept Flash at temperature zero, thinking off, 256 output tokens and
the configured step limits. The llm/v2 reference judge graded completeness
and, on docs, correctness. HotpotQA correctness is token F1. Exact match
uses normalized tokens. Relative peak cost sums recorded model usage
including judging and replayed usage, divided by the matching baseline
total. Cache state and run order can affect these ratios.

We averaged repeats within question and subtracted the paired baseline.
Intervals are the 2.5th and 97.5th percentiles of 10,000 bootstrap means
over 50 question pairs sampled with replacement (NumPy default_rng, seed
0, same draws per row in sorted question ID order). Run means show
correctness before averaging. Differences use unrounded scores.

### HotpotQA

| Recipe | Correctness | Difference [95% interval] | Run means | Exact match | Relative peak cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.402 | +0.000 [+0.000, +0.000] | 0.417, 0.395, 0.395 | 0.247 | 1.00x |
| advanced | 0.392 | -0.011 [-0.053, +0.026] | 0.392, 0.375, 0.408 | 0.240 | 1.25x |
| corrective | 0.480 | +0.078 [+0.018, +0.143] | 0.487, 0.474, 0.481 | 0.313 | 1.66x |
| graph | 0.374 | -0.028 [-0.095, +0.041] | 0.376, 0.373, 0.373 | 0.227 | 1.03x |
| adaptive | 0.396 | -0.006 [-0.037, +0.018] | 0.409, 0.388, 0.391 | 0.247 | 1.72x |
| self_rag | 0.416 | +0.013 [-0.020, +0.053] | 0.421, 0.387, 0.439 | 0.273 | 2.89x |
| flare | 0.405 | +0.003 [-0.059, +0.069] | 0.385, 0.411, 0.419 | 0.260 | 2.39x |
| plan | 0.392 | -0.010 [-0.085, +0.068] | 0.381, 0.421, 0.375 | 0.253 | 1.79x |
| a_rag | 0.436 | +0.033 [-0.065, +0.127] | 0.435, 0.438, 0.434 | 0.247 | 2.40x |
| agentic | 0.418 | +0.016 [-0.050, +0.082] | 0.439, 0.425, 0.390 | 0.233 | 3.64x |

### Kubernetes docs

| Recipe | Correctness | Difference [95% interval] | Run means | Exact match | Relative peak cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.975 | +0.000 [+0.000, +0.000] | 0.976, 0.974, 0.974 | 0.087 | 1.00x |
| advanced | 0.981 | +0.006 [-0.010, +0.029] | 0.986, 0.982, 0.974 | 0.087 | 1.10x |
| corrective | 0.987 | +0.012 [-0.017, +0.049] | 1.000, 0.970, 0.990 | 0.107 | 1.46x |
| graph | 0.975 | +0.001 [+0.000, +0.002] | 0.974, 0.976, 0.976 | 0.060 | 0.98x |
| tree | 0.891 | -0.083 [-0.160, -0.020] | 0.872, 0.896, 0.906 | 0.040 | 2.19x |
| adaptive | 0.974 | -0.001 [-0.002, +0.000] | 0.972, 0.978, 0.972 | 0.080 | 1.02x |
| self_rag | 0.975 | 0.000 [0.000, +0.000] | 0.976, 0.976, 0.972 | 0.067 | 2.73x |
| flare | 0.984 | +0.009 [+0.000, +0.028] | 0.990, 0.990, 0.972 | 0.060 | 2.30x |
| plan | 0.987 | +0.012 [-0.010, +0.046] | 0.990, 0.990, 0.980 | 0.067 | 1.61x |
| a_rag | 0.946 | -0.029 [-0.087, +0.019] | 0.946, 0.950, 0.942 | 0.080 | 1.62x |
| agentic | 0.984 | +0.009 [+0.000, +0.028] | 0.990, 0.972, 0.990 | 0.053 | 2.99x |
| cache_approximation | 1.000 | +0.025 [+0.000, +0.066] | 1.000, 1.000, 1.000 | 0.027 | 3.45x |

Tree lost ground on docs. The fixed prefix earned full judge credit
but used 74 times the baseline input despite 97% cached input. Its
interval reaches zero. Neither recipe ran on HotpotQA in this comparison.
Tree uses the docs outline and the fixed prefix targets a corpus that
fits in one prompt. Graph ran on both sets. FLARE used explicit search
requests throughout.

All 3,300 scores were available. Nine new replies hit the output cap
(six Agentic, one Self RAG and one Plan on docs, one A-RAG on HotpotQA).
We kept those questions. Client accounting retained one unresolved
request reservation. Cost ratios cover recorded replies only.
Intervals describe question variation on these dev subsets and have no
multiple-comparison adjustment. Three repeats give limited information
about model variability. The same model answered and judged docs near
the top of the scale. No test split was used.

## Offline response metrics and Ragas

We rescored four saved runs with 50 judged answers each using the README
comparison command and Ragas 0.4.4. Each row is a mean. The same questions
can appear in both pipelines. The saved judge and prior CSV ratings were
AI-generated. No human ratings were collected.

| Dataset | Pipeline | BLEU | ROUGE-L | METEOR | Ragkit exact | Ragas exact | Levenshtein | Completeness |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | No retrieval | .030 | .102 | .137 | .02 | .02 | .114 | .858 |
| Docs | Naive | .027 | .128 | .125 | .08 | .00 | .231 | .966 |
| HotpotQA | No retrieval | .039 | .130 | .175 | .08 | .00 | .177 | .756 |
| HotpotQA | Naive | .149 | .260 | .293 | .24 | .10 | .338 | .890 |

Ragas ExactMatch requires identical strings. Ragkit lowercases, removes
ASCII punctuation and English articles, and compares whitespace tokens.
That accounts for seven additional matches on the HotpotQA naive run.
Ragas NonLLMStringSimilarity and our Levenshtein mean agreed in every
run. Both use RapidFuzz, so this checks integration only. On Docs, naive
retrieval raised judge completeness while BLEU and METEOR fell slightly.
Word overlap alone cannot establish whether an answer is complete.

## Local AnyJev attempt

The loopback gateway refused connections. A binary-only dry run found
no compatible wheel for the documented vLLM 0.29.0. We also sent a
synthetic one-token completion to a local Ollama Qwen3 1.7B model with
two allowed token IDs and logprobs set to two. The response omitted
logprobs. AnyJev 0.3.0 reads top_logprobs for the candidate labels, so
this endpoint could not supply the decision probabilities. No AnyJev
verdict was produced. A compatible backend and a run with the pinned
Tacit model are still needed.

## 2027-01-01 UTC | HotpotQA alternatives and combined retrieval

At `63c7d52` we reused round one of the architecture comparison above,
matching each new answer to the same dev question ID under `base`
(HotpotQA) or `docs` (Kubernetes). We used the same full corpora, Flash
settings and llm/v2 judge. Correctness is token F1 on HotpotQA and judge
credit on docs. Cost ratios compare peak token charges including judging,
using recorded cache hits for both arms. The first five questions in loader
order match the pilot. All rows use one answer per question per arm.

### Can the docs recipes handle HotpotQA?

Yes. With the dataset changed to HotpotQA in `tree.yaml`, the model
chooses up to five titles from 3,957 documents. Each paragraph is a leaf,
so there is no second heading selection. `cache_approximation.yaml` fits
the whole corpus into a fixed prefix. It averaged 517,016 input tokens
per question including judging.

| HotpotQA recipe | Pairs | Baseline F1 | F1 | Change [95% interval] | Baseline EM | EM | Relative cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree | 5 | .434 | .257 | -.177 [-.545, +.013] | .400 | .200 | 35.06x |
| Fixed prefix | 5 | .434 | .259 | -.176 [-.537, +.010] | .400 | .200 | 134.37x |
| Tree including the pilot | 18 | .420 | .197 | -.223 [-.392, -.078] | .278 | .056 | 34.05x |

Neither improved the pilot mean. Tree selection alone used about 28,000
input tokens per question. We stopped the extension at 18 to cover the
other recipes and recovered the last score from saved replies. The fixed
prefix had 80% cached input across five requests, including a cold start.
Its ratio depends on run length.
The two pilots are too small to establish a ranking. Full 50-question
repeats remain outstanding for both.

### Which combination to try?

We selected corrective retrieval with hybrid search before measuring it.
Corrective had the largest repeated HotpotQA improvement (+.078) and
tied Plan on docs at .987. Hybrid raised top-five all-found on HotpotQA
from .740 to .760 and docs MRR from .670 to .754. Its HotpotQA MRR
fell, so better answer quality was uncertain. The
[combined config](../configs/experiments/corrective_hybrid.yaml) fuses
BM25 and BGE rankings at k=5 and allows three corrective steps.
We preferred fusion for this trial because it adds no generation call
per search. HyDE had a larger five-hit recall gain but required a generated
passage and its fixed-token interval included zero.

| Dataset | Pairs | Baseline | Corrective dense | Corrective hybrid | Hybrid vs baseline [95% interval] | Baseline EM | Hybrid EM | Hybrid relative cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | 50 | .417 | .487 | .489 | +.071 [-.015, +.157] | .260 | .300 | 1.75x |
| Kubernetes docs | 50 | .976 | 1.000 | 1.000 | +.024 [.000, +.062] | .080 | .100 | 1.38x |

Corrective dense is the saved first round on the same IDs. The combined
recipe had the highest observed HotpotQA mean of these three, but added
only .002 over corrective dense and tied it on docs. We would keep
corrective dense as the best supported choice for HotpotQA given its
repeated gain. For docs, the baseline remains competitive near the judge
ceiling. Neither combined comparison rules out zero improvement.

EM means normalized exact match. Intervals use unrounded paired correctness
differences in loader order, resampled by question 10,000 times with NumPy
default_rng seed 0 per row (percentiles 2.5 and 97.5). The combined runs
started fresh cache namespaces after five questions. Selection and scoring
used the same dev sets. These intervals omit selection effects and model
variation. Flash judged its own docs answers. Independent human ratings and
held-out confirmation remain outstanding. The Ragas comparison above
covers saved naive and no-retrieval answers. It remains to be run for
tree, fixed-prefix generation and corrective hybrid retrieval.

## Skipping correction after a strong first search (Refs #69)

On HotpotQA, every rule below traded token F1 for fewer calls. Even a
top score of at least 0.80 lost 0.029 F1 while saving 37 of 331 calls.
On Kubernetes docs the same rule saved 64 of 320 calls (20%) with
unchanged mean judge correctness. Docs correctness is near its ceiling
and measures a different outcome from token F1.

| First dense search | HotpotQA skips / 50 | F1 | Calls | Docs skips / 50 | Judge correctness | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always correct | 0 | .480 | 331 | 0 | .987 | 320 |
| Top score >= .70 | 39 | .396 | 192 | 47 | .975 | 164 |
| Top score >= .75 | 20 | .423 | 258 | 37 | .968 | 198 |
| Top score >= .80 | 11 | .451 | 294 | 21 | .987 | 256 |
| First minus second >= .05 | 23 | .442 | 243 | 8 | .987 | 296 |
| First minus second >= .10 | 8 | .455 | 301 | 1 | .987 | 317 |
| Top >= .70 and gap >= .05 | 19 | .435 | 264 | 8 | .987 | 296 |

For this offline replay we took unrounded scores from the direct baseline
rating traces. We assumed the same initial ranking across repeats and
recipes. The saved corrective pilot rankings matched on all five questions
per dataset. For each question ID and repeat in the three-round comparison
above, we used the saved base result on a skip and the corrective result
otherwise. Quality is the mean over 150 answers per dataset. Calls count
model steps with input tokens across those answers, excluding the final
judge per answer. A skip keeps one answer call and avoids the correction
decision and any follow-up model calls.

Keep correction on HotpotQA. Treat the docs threshold as exploratory.
Screening six related rules on the same 50 dev questions can select a
lucky tie, and repeats reuse the same questions. Freeze the rule before
testing on unseen questions. Call counts alone cannot establish cost or
latency savings. Neither was measured for a live skip policy.

## Held-out dense retrieval comparison (Refs #68)

Correction improved HotpotQA token F1 and exact match. On Kubernetes
docs, the interval for judge correctness includes zero. Mean pipeline
time more than doubled on both sets.

| Test set and metric | Pairs | Baseline | Corrective | Paired difference [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA token F1 | 200 | 0.5205 | 0.6202 | +0.0998 [+0.0651, +0.1385] |
| HotpotQA exact match | 200 | 0.3300 | 0.4200 | +0.0900 [+0.0450, +0.1400] |
| Kubernetes docs judge correctness | 100 | 0.9430 | 0.9640 | +0.0210 [-0.0010, +0.0500] |

We froze the [test configurations](../configs/test) at `801b734` before
running either split. Both used dense BGE retrieval at k=5 and direct
Flash generation. The corrective pipeline allowed up to three steps
without a score threshold. We ran each full test split once per arm,
baseline first, with no further tuning. The paired report matches by
question ID and resamples unrounded differences 2,000 times with seed 0.
Intervals describe question sampling only. Flash judged its own docs
answers.

Including both judges, corrective peak cost was 1.04x baseline on
HotpotQA and 1.01x on docs. Cache hits and run order can affect these
ratios. Mean pipeline time excluding judges was 2.09x and 2.19x baseline,
respectively. The dev comparison above excluded the evidence judge.

We sampled ten pairs per split from sorted IDs with Python Random seed
68, HotpotQA first. Answer order was randomized separately for each pair.
The blind sheet and key are private.

Claude Opus, an AI reviewer, rated all 20 pairs in the blind sample as
ties. In 10 pairs, the answers were identical word for word. The sample
therefore neither confirms nor contradicts the score difference.

- [ ] Human review recorded. The owner has yet to rate the 20 pairs.
