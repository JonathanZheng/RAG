# MEMORY.md

Durable facts, one per line. Put details in `memory/` and point to them from here.

- The GitHub repo is JonathanZheng/RAG and its default branch is `main`.
- `CLAUDE.md` is a symlink to `AGENTS.md`, so edit `AGENTS.md`.
- Every task has a GitHub issue in a milestone.
- Dense cache keys include the pinned model and tokenizer hashes, truncation length and passage version. Bump the version when preprocessing or pooling changes.
- Snapshot completed model steps even when a question fails. Incomplete runs use those steps to total usage.
- During generation, filtered verification replies must reach Baseline block accounting so it redacts drafts and retains usage.
- Blocked traces can copy generated searches into transforms, later retrieval steps and answer passages. Redact those copies while keeping first-search metrics and usage.
- TOON requires lowercase Unicode escapes for backspace and form feed. JSON short escapes for these controls are invalid in TOON.
- A Plan rewrite can contain generated text before the first retrieval. Check filtering before parsing transform JSON and redact all recorded model replies on a block.
- A response body can time out after HTTP 200. Keep transport failures distinct from malformed JSON and reset the transient streak on permanent errors.
