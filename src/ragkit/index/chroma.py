from uuid import uuid4

from ragkit.core.types import Scored
from ragkit.index.local import VectorIndex, cosine


class ChromaIndex(VectorIndex):
    """Keep text in Rows and put only vectors and row numbers in local Chroma."""

    def __init__(self, embedder, similarity=cosine, *, client=None):
        if similarity is not cosine:
            raise ValueError("Chroma requires cosine")
        super().__init__(embedder, similarity)
        if client is None:
            import chromadb
            from chromadb.config import Settings

            client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        self.client = client
        self.collection = None

    def _rebuild(self):
        if self.collection is not None:
            self.client.delete_collection(self.collection.name)
        self.collection = self.client.create_collection(
            uuid4().hex,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        for start in range(0, len(self.rows), 1024):
            rows = self.rows[start : start + 1024]
            self.collection.add(
                ids=[str(start + i) for i in range(len(rows))],
                embeddings=[v.tolist() for _, v in rows],
            )

    def add(self, chunks):
        super().add(chunks)
        self._rebuild()

    def remove(self, document_ids):
        super().remove(document_ids)
        self._rebuild()

    def load(self, path):
        super().load(path)
        self._rebuild()

    def search(self, query, k):
        if not self.rows or k <= 0:
            return []
        (vector,) = self.embedder.embed([query.text], query.kind)
        count = min(k, len(self.rows))
        while True:
            result = self.collection.query(
                query_embeddings=[list(map(float, vector))],
                n_results=count,
                include=["distances"],
            )
            hits = {}
            for key, distance in zip(
                result["ids"][0], result["distances"][0], strict=True
            ):
                chunk = self.rows[int(key)][0]
                hits.setdefault(chunk.id, Scored(chunk, 1 - distance, self.name))
                if len(hits) == k:
                    break
            if len(hits) == k or count == len(self.rows):
                return list(hits.values())
            count = min(count * 2, len(self.rows))
