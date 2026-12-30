from pathlib import Path

import numpy as np

from ragkit.core.interfaces import Embedder
from ragkit.core.types import Chunk, Kind, Query, Scored
from ragkit.eval.datasets import verify

from .rows import Rows


class LocalEncoder:
    length = 512

    def __init__(self):
        from onnxruntime import InferenceSession
        from tokenizers import Tokenizer

        tokenizer = (self.directory / "tokenizer.json").read_bytes()
        weights = (self.directory / "model.onnx").read_bytes()
        verify(tokenizer, self.tokenizer_hash, "tokenizer.json")
        verify(weights, self.model_hash, "model.onnx")
        self.tokenizer = Tokenizer.from_str(tokenizer.decode())
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=self.length)
        self.model = InferenceSession(weights, providers=["CPUExecutionProvider"])


class BGE(LocalEncoder):
    """BAAI/bge-small-en-v1.5, pinned to the files in the setup instructions."""

    directory = Path("downloads")
    tokenizer_hash = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
    model_hash = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
    length = 512
    passage_version = "cls-v1"  # Bump for passage preprocessing or pooling changes.
    instruction = "Represent this sentence for searching relevant passages: "

    @property
    def passage_revision(self):
        return self.model_hash, self.tokenizer_hash, self.length, self.passage_version

    def embed(self, texts: list[str], kind: Kind) -> list[list[float]]:
        prefix = self.instruction if kind == "query" else ""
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
            vectors.extend(
                self.pool(
                    self.model.run(None, inputs)[0], inputs["attention_mask"]
                ).tolist()
            )
        return vectors

    def pool(self, hidden, mask):
        return hidden[:, 0, :]


class MiniLM(BGE):
    directory = Path("downloads/minilm")
    tokenizer_hash = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
    model_hash = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
    length = 256
    passage_version = "masked-mean-v1"
    instruction = ""

    def pool(self, hidden, mask):
        weights = mask[:, :, None]
        return (hidden * weights).sum(axis=1) / weights.sum(axis=1).clip(min=1)


def dot(vectors, query):
    return vectors @ query


def euclidean(vectors, query):
    return -np.linalg.norm(vectors - query, axis=1)


def cosine(vectors, query):
    return (
        vectors
        @ query
        / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)).clip(min=1e-12)
    )


class VectorIndex(Rows):
    name = "vector"

    def __init__(self, embedder: Embedder, similarity=cosine):
        super().__init__()
        self.embedder = embedder
        self.similarity = similarity

    def serialize(self, vector):
        return vector.tolist()

    def restore(self, vector):
        return np.asarray(vector, dtype=np.float32)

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

    def search(self, query: Query, k: int) -> list[Scored]:
        if not self.rows:
            return []
        (vector,) = self.embedder.embed([query.text], query.kind)
        scores = self.similarity(
            np.stack([v for _, v in self.rows]), np.asarray(vector, dtype=np.float32)
        )
        return self.rank(scores, k)
