import json
from collections import Counter

from ragkit.core.types import Query, Scored
from ragkit.judge.llm import JudgeFiltered


class RRF:
    def fuse(self, rankings):
        scores = Counter()
        chunks = {}
        for ranking in rankings:
            for rank, hit in enumerate(ranking, 1):
                chunks[hit.chunk.id] = hit.chunk
                scores[hit.chunk.id] += 1 / (60 + rank)
        return [
            Scored(chunks[key], score, "rrf") for key, score in scores.most_common()
        ]


class MultiQuery:
    def __init__(self, client, n):
        self.client = client
        self.n = n

    def transform(self, query):
        schema = {
            "type": "object",
            "required": ["queries"],
            "properties": {
                "queries": {
                    "type": "array",
                    "minItems": self.n,
                    "maxItems": self.n,
                    "uniqueItems": True,
                    "items": {"type": "string", "pattern": r"\S"},
                }
            },
        }
        reply = self.client.complete(
            [
                {
                    "role": "system",
                    "content": f"Write {self.n} alternative search queries for the question. Return JSON.",
                },
                {"role": "user", "content": query.text},
            ],
            [],
            schema,
        )
        if reply.finish_reason == "content_filter":
            raise JudgeFiltered("Filtered retrieval response")
        return [
            query,
            *(Query(text.strip()) for text in json.loads(reply.text)["queries"]),
        ]


class Hybrid:
    def __init__(self, vector, keyword, fusion):
        self.vector = vector
        self.keyword = keyword
        self.fusion = fusion

    def retrieve(self, query, k):
        return self.fusion.fuse(
            [self.vector.search(query, k), self.keyword.search(query, k)]
        )[:k]


class Transformed:
    def __init__(self, retriever, transforms, fusion):
        self.retriever = retriever
        self.transforms = transforms
        self.fusion = fusion

    def retrieve(self, query, k):
        queries = [query]
        for transform in self.transforms:
            queries = list(
                dict.fromkeys(
                    q for original in queries for q in transform.transform(original)
                )
            )
        if self.fusion is None:
            (single,) = queries
            return self.retriever.retrieve(single, k)
        return self.fusion.fuse([self.retriever.retrieve(q, k) for q in queries])[:k]
