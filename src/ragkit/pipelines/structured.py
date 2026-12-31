from collections import defaultdict

from ragkit.core.types import Scored
from ragkit.generate.prompting import messages
from ragkit.judge.llm import JudgeFiltered
from ragkit.pipelines.baseline import Baseline


class Graph:
    """Expand dense seeds one hop through shared proper names."""

    def __init__(self, search, chunks):
        self.search = search
        self.nodes = defaultdict(list)
        for chunk in chunks:
            for name in self.names(chunk):
                self.nodes[name].append(chunk)

    @staticmethod
    def names(chunk):
        return sorted(
            {
                word
                for word in chunk.text.split()
                if len(word) > 3 and word.istitle() and word.isalpha()
            }
        )

    def retrieve(self, query, k):
        seeds = self.search.retrieve(query, k)
        hits = {s.chunk.id: s for s in seeds[: (k + 1) // 2]}
        for seed in list(hits.values()):
            for name in self.names(seed.chunk):
                for chunk in self.nodes[name]:
                    if len(hits) >= k:
                        return list(hits.values())
                    hits.setdefault(chunk.id, Scored(chunk, seed.score, "graph"))
        for seed in seeds:
            hits.setdefault(seed.chunk.id, seed)
        return list(hits.values())[:k]


class Tree:
    def __init__(self, recorder, documents, chunks):
        self.recorder = recorder
        self.documents = documents
        self.sections = defaultdict(list)
        for chunk in chunks:
            self.sections[chunk.span.document_id].append(chunk)

    def choose(self, query, labels, k):
        if len(labels) <= 1:
            return range(len(labels))
        reply = self.recorder.complete(
            messages("tree", query, [], labels=labels, limit=k), [], None
        )
        if reply.finish_reason == "content_filter":
            raise JudgeFiltered("Filtered outline selection")
        indices = dict.fromkeys(
            int(i)
            for i in reply.text.split()
            if i.isdecimal() and len(i) < 10 and int(i) < len(labels)
        )
        return list(indices)[:k]

    def retrieve(self, query, k):
        ids = list(self.sections)
        selected = self.choose(query, [self.documents[i].source for i in ids], k)
        leaves = [c for i in selected for c in self.sections[ids[i]]]
        # Headingless pages are leaves. Keep their document order without reranking.
        picks = range(len(leaves))
        if len(leaves) > len(selected):
            picks = self.choose(
                query, [c.text.splitlines()[0][:160] for c in leaves], k
            )
        return [
            Scored(leaves[i], 1 / (rank + 1), "tree") for rank, i in enumerate(picks)
        ]


class CacheApproximation(Baseline):
    def __init__(self, *args, prefix_hits, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefix_hits = prefix_hits

    def retrieve(self, query, steps):
        return self.prefix_hits
