from ragkit.core.interfaces import Index
from ragkit.core.types import Query, Scored


class VectorRetriever:
    def __init__(self, index: Index):
        self.index = index

    def retrieve(self, query: Query, k: int) -> list[Scored]:
        return self.index.search(query, k)
