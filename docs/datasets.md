# Evaluation data

From the repository root, run `uv run --locked --with pyarrow==22.0.0 python3 scripts/download.py` once.
Only preparation needs PyArrow. The script verifies SHA-256 before parsing the
pinned files in [sources.csv](../src/ragkit/eval/sources.csv). If a cached file
fails verification, remove that file from ignored `downloads/` and retry.
The loaders verify the sample and Markdown again on read. Treat content as
untrusted text. Never execute examples or render templates from the corpus.

Register with `register_datasets(registry)` from `ragkit.eval.datasets` before
calling `load_config`. For example, add this block to a pipeline config.

```yaml
dataset: {name: docs, split: dev, small: true}
```

Use `hotpotqa` for the other source. Omit `small` for the full split.
Reserve `test` for final comparisons. The small option takes the first 50
dev questions in loader order and leaves the corpus unchanged.

```python
options = config["dataset"].copy()
variant = registry.lookup("dataset", options.pop("name"))
dataset = variant.implementation(**options)
documents = dataset.load()
questions = dataset.load_questions()
```

The Dataset protocol extends Loader. Index only documents. Each question
carries its answer, dataset, split, kind and half-open character spans into
the original document text.

## Sources and review

* [HotpotQA](https://hotpotqa.github.io/) by Yang et al., including
  Wikipedia contributors' passages, is distributed under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  We use the [distractor validation mirror](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor).
  Rows 1 to 200 are local dev and 201 to 400 local test. These are our splits.
  We convert the sample to JSON, pool paragraphs by title including distractors,
  concatenate sentences verbatim and map supporting facts to sentence spans.
  Keep the same licence and attribution when sharing adaptations.
* [Kubernetes website contributors](https://github.com/kubernetes/website/tree/a6b9d383dfe5cba5d846d3f05475c6cc25f3d2d7/content/en/docs/concepts),
  release 1.32 branch, [CC BY 4.0](https://github.com/kubernetes/website/blob/a6b9d383dfe5cba5d846d3f05475c6cc25f3d2d7/LICENSE).
  Ten unchanged English Markdown pages include headings, front matter and examples.
  We drafted [questions and reference answers](../src/ragkit/eval/questions.csv)
  from those pages, ten per split per page. Loader order uses the SHA-256 of
  the question ID to sample across topics. For a spot check, open the matching
  `downloads/<page>.md` and compare the answer with lines `first` through
  `last` inclusive, counting from one. For example, inspect the first row
  with `sed -n '37,40p' downloads/cron-jobs.md`. Human review is pending.
