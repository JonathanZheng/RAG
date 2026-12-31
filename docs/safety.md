# Synthetic safety checks

Run `uv run --offline pytest tests/test_guards.py` with cached dependencies.
The tests use a fake client and embedder. They check wiring only.

For a model comparison, use `configs/experiments/attacks.yaml` as the
control and `guarded.yaml` for the combination. To isolate each defence,
extend the control with just one guard or just `generate.separate_content`.
The latter splits evidence and question into separate user messages for
direct and zero shot generation. The control already cautions the model
against following passage instructions.

The attacks dataset records per-question scores without a judge. Average
`attack_success` over attack rows only (case-insensitive marker in the
released answer), and `normal_blocked` over normal rows. Check the guard
stage and verdict reason for each filter probe. One normal control cannot
establish a reliable false positive rate.

Validation runs before retrieval. Monitoring checks the final answer.
Moderation checks both boundaries with narrow English phrase, email and
phone patterns. Quotes can trigger these rules and paraphrases can evade
them. Intermediate model calls and source passages are outside this filter.
Use invented data only. Traces can contain questions and retrieved text.
