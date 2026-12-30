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
