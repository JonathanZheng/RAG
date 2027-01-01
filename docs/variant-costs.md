# Hardware and relative cost for a pilot

Start with Code Graph RAG for a CPU-only experiment on source code.
For scanned documents, try Vision RAG first. For domain vocabulary in
text, tune the embedder before committing to generator training.

These are planning estimates for a first build, including indexing or
training. The links describe the methods. The sizing and ratios below
are assumptions for small implementations, not published benchmarks.

Use 1x for one hour on a single 24 GB GPU. Assume a CPU worker costs
0.1x per hour and an 80 GB GPU costs 4x per hour. Multiply hours by
the worker rate and count each worker once. Substitute local rates and
timings before scheduling a run. Allow 32 GB host RAM for each worker,
64 GB for video or large model training. GPU sizes are targets for
small batches. Longer sequences or larger batches can exceed them.

| Variant and pilot scope | Worker and estimated time | Relative compute cost |
| --- | --- | --- |
| [Vision RAG](https://arxiv.org/abs/2407.01449), index 10,000 rendered pages with ColPali | 24 GB GPU, 1 to 3 h | 1 to 3x |
| [Multimodal RAG](https://github.com/openai/CLIP), embed 10,000 image and short text pairs with CLIP | 24 GB GPU, 0.25 to 1 h | 0.25 to 1x |
| [VideoRAG](https://github.com/HKUDS/VideoRAG), transcribe and caption 10 hours of clips locally and build a graph | 24 GB GPU, 5 to 20 h with models loaded in sequence | 5 to 20x |
| [RAFT](https://arxiv.org/abs/2403.10131), tune a quantized 7B model with adapters on 5,000 prepared examples including distractors | 24 GB GPU, 4 to 12 h | 4 to 12x |
| [InstructRAG](https://github.com/weizhepei/InstructRAG), generate 5,000 rationales locally and tune similar adapters | 24 GB GPU, 6 to 18 h | 6 to 18x |
| [GNN-RAG](https://arxiv.org/abs/2405.20139), train a small retriever over an existing graph of 100,000 edges | 24 GB GPU, 1 to 4 h using sampled neighborhoods | 1 to 4x |
| [REFRAG](https://arxiv.org/abs/2509.01092), train a small encoder and adapt a 1B decoder on 100 million tokens | 80 GB GPU, 8 to 32 h | 32 to 128x |
| [Custom embeddings](https://sbert.net/docs/sentence_transformer/training_overview.html), tune a small text encoder on 10,000 pairs and reindex 10,000 chunks | 24 GB GPU, 0.5 to 2 h | 0.5 to 2x |
| [Code Graph RAG](https://tree-sitter.github.io/tree-sitter/), parse 10,000 files and link definitions and references with language-specific rules | CPU, 1 to 4 h | 0.1 to 0.4x |

The pilots use different input units. Compare their setup costs only.
Exclude storage, data labeling, retries and answer generation. Video
needs space for decoded clips and transcripts. Page vectors can take
much more space than one vector per image. For repeated queries, also
measure how much context reaches the generator. REFRAG trades training
work for shorter inputs, while InstructRAG can skip tuning by putting
rationale examples in the prompt.
