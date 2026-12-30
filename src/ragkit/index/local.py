from pathlib import Path

import numpy as np

from ragkit.core.interfaces import Embedder
from ragkit.core.types import Chunk, Kind, Query, Scored
from ragkit.eval.datasets import verify


class BGE:
    """BAAI/bge-small-en-v1.5, pinned to the files in the setup instructions."""

    def __init__(self):
        from onnxruntime import InferenceSession
        from tokenizers import Tokenizer

        tokenizer = Path("downloads/tokenizer.json").read_bytes()
        weights = Path("downloads/model.onnx").read_bytes()
        verify(
            tokenizer,
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            "tokenizer.json",
        )
        verify(
            weights,
            "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            "model.onnx",
        )
        self.tokenizer = Tokenizer.from_str(tokenizer.decode())
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=512)
        self.model = InferenceSession(weights, providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str], kind: Kind) -> list[list[float]]:
        prefix = (
            "Represent this sentence for searching relevant passages: "
            if kind == "query"
            else ""
        )
        vectors = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch(
                [prefix + t for t in texts[start : start + 16]]
            )
            inputs = {
                "input_ids": np.array([t.ids for t in batch]),
                "attention_mask": np.array([t.attention_mask for t in batch]),
                "token_type_ids": np.array([t.type_ids for t in batch]),
            }
            vectors.extend(self.model.run(None, inputs)[0][:, 0, :].tolist())
        return vectors


def cosine(vectors, query):
    return (
        vectors
        @ query
        / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)).clip(min=1e-12)
    )


class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.rows = []

    def build(self, chunks: list[Chunk]):
        self.rows.clear()
        self.add(chunks)

    def add(self, chunks: list[Chunk]):
        for start in range(0, len(chunks), 128):
            pairs = [
                (chunk, text)
                for chunk in chunks[start : start + 128]
                for text in chunk.search_texts
            ]
            vectors = self.embedder.embed([text for _, text in pairs], "passage")
            self.rows.extend(
                (chunk, np.asarray(vector, dtype=np.float32))
                for (chunk, _), vector in zip(pairs, vectors, strict=True)
            )

    def remove(self, document_ids: list[str]):
        self.rows = [
            row for row in self.rows if row[0].span.document_id not in document_ids
        ]

    def search(self, query: Query, k: int) -> list[Scored]:
        if not self.rows:
            return []
        (vector,) = self.embedder.embed([query.text], query.kind)
        scores = cosine(
            np.stack([v for _, v in self.rows]), np.asarray(vector, dtype=np.float32)
        )
        best = {}
        for (chunk, _), score in zip(self.rows, scores, strict=True):
            if chunk.id not in best or score > best[chunk.id].score:
                best[chunk.id] = Scored(chunk, float(score), "vector")
        return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]
